// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`).
// Painterly Pass 1A: Raw Multi-Cue Structure Tensor & Detail Edge Map (`@workgroup_size(8, 8, 1)`).
// Combines log-HDR luminance/chroma Sobel + world-normal crease gradient + depth/instance silhouettes.
// Outputs `paint_tensor_raw` (Rgba16Float):
//   .x = J_xx  (horizontal structure energy)
//   .y = J_yy  (vertical structure energy)
//   .z = J_xy  (cross structure energy)
//   .w = raw_detail in [0, 1] (combined color + normal crease + depth/instance silhouette edge)

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct PainterlyUniform {
    brush_a: vec4<f32>,
    brush_b: vec4<f32>,
    brush_c: vec4<f32>,
    flow_a: vec4<f32>,
    flow_b: vec4<f32>,
    impasto_a: vec4<f32>,
    impasto_b: vec4<f32>,
    ink_a: vec4<f32>,
    ink_b: vec4<f32>,
    frame_col: vec4<f32>,
    history_a: vec4<f32>,
    relief_point: vec4<f32>,
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
    medium_params: vec4<f32>,
    anime_a: vec4<f32>,
    anime_b: vec4<f32>,
    seed_tiles: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(2) var scene_hdr: texture_2d<f32>;
@group(0) @binding(3) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(4) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(5) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(6) var out_tensor_raw: texture_storage_2d<rgba16float, write>;

fn load_log_color(px: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let p = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    let c = max(textureLoad(scene_hdr, p, 0).rgb, vec3<f32>(0.0));
    // Compress extreme emissive spikes so bright streetlamps don't dominate neighboring gradients
    let compressed = c / (vec3<f32>(1.0) + c * 0.25);
    return log2(vec3<f32>(1.0) + compressed * 4.0);
}

fn load_depth(px: vec2<i32>, dims: vec2<i32>) -> f32 {
    let p = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(gbuf_depth, p, 0).r;
}

fn load_normal(px: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let p = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    return decode_octahedral_normal(textureLoad(gbuf_normal, p, 0).xy);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let ipx = vec2<i32>(gid.xy);
    if (ipx.x >= dims.x || ipx.y >= dims.y) {
        return;
    }

    let c00 = load_log_color(ipx + vec2<i32>(-1, -1), dims);
    let c10 = load_log_color(ipx + vec2<i32>( 0, -1), dims);
    let c20 = load_log_color(ipx + vec2<i32>( 1, -1), dims);
    let c01 = load_log_color(ipx + vec2<i32>(-1,  0), dims);
    let c21 = load_log_color(ipx + vec2<i32>( 1,  0), dims);
    let c02 = load_log_color(ipx + vec2<i32>(-1,  1), dims);
    let c12 = load_log_color(ipx + vec2<i32>( 0,  1), dims);
    let c22 = load_log_color(ipx + vec2<i32>( 1,  1), dims);

    let sx = (-c00 + c20 - 2.0 * c01 + 2.0 * c21 - c02 + c22) * 0.25;
    let sy = (-c00 - 2.0 * c10 - c20 + c02 + 2.0 * c12 + c22) * 0.25;

    var jxx = dot(sx, sx);
    var jyy = dot(sy, sy);
    var jxy = dot(sx, sy);

    // Fuse world-normal gradients so smooth architectural planes & sculpted creases steer strokes cleanly
    let d_c = load_depth(ipx, dims);
    let is_bg = d_c <= 1e-4 || d_c >= 50000.0;
    var depth_edge = 0.0;
    var normal_edge = 0.0;
    var inst_edge = 0.0;

    if (!is_bg) {
        let n_c = load_normal(ipx, dims);
        let n_l = load_normal(ipx + vec2<i32>(-1,  0), dims);
        let n_r = load_normal(ipx + vec2<i32>( 1,  0), dims);
        let n_u = load_normal(ipx + vec2<i32>( 0, -1), dims);
        let n_d = load_normal(ipx + vec2<i32>( 0,  1), dims);

        let nsx = (n_r - n_l) * 0.5;
        let nsy = (n_d - n_u) * 0.5;
        jxx = jxx + dot(nsx, nsx) * 0.65;
        jyy = jyy + dot(nsy, nsy) * 0.65;
        jxy = jxy + dot(nsx, nsy) * 0.65;

        let min_ndot = min(
            min(dot(n_c, n_l), dot(n_c, n_r)),
            min(dot(n_c, n_u), dot(n_c, n_d))
        );
        normal_edge = smoothstep(0.86, 0.45, min_ndot);

        let d_l = load_depth(ipx + vec2<i32>(-1,  0), dims);
        let d_r = load_depth(ipx + vec2<i32>( 1,  0), dims);
        let d_u = load_depth(ipx + vec2<i32>( 0, -1), dims);
        let d_d = load_depth(ipx + vec2<i32>( 0,  1), dims);
        let denom = max(d_c, 0.20);
        let max_dd = max(max(abs(d_c - d_l), abs(d_c - d_r)), max(abs(d_c - d_u), abs(d_c - d_d)));
        depth_edge = clamp((max_dd / denom) * 4.5, 0.0, 1.0);

        let i_c = textureLoad(gbuf_instance, ipx, 0).r;
        let i_l = textureLoad(gbuf_instance, clamp(ipx + vec2<i32>(-1,  0), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        let i_r = textureLoad(gbuf_instance, clamp(ipx + vec2<i32>( 1,  0), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        let i_u = textureLoad(gbuf_instance, clamp(ipx + vec2<i32>( 0, -1), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        let i_d = textureLoad(gbuf_instance, clamp(ipx + vec2<i32>( 0,  1), vec2<i32>(0), dims - vec2<i32>(1)), 0).r;
        if (i_c != i_l || i_c != i_r || i_c != i_u || i_c != i_d) {
            inst_edge = 0.75;
        }
    }

    let color_edge = clamp(sqrt(max(jxx + jyy, 0.0)) * 0.95, 0.0, 1.0);
    let raw_detail = clamp(max(max(color_edge, normal_edge * 0.85), max(depth_edge, inst_edge)), 0.0, 1.0);

    // Clamp tensor energy for clean Rgba16Float precision before separable Gaussian blur
    textureStore(
        out_tensor_raw,
        ipx,
        vec4<f32>(min(jxx, 64.0), min(jyy, 64.0), clamp(jxy, -64.0, 64.0), raw_detail)
    );
}
