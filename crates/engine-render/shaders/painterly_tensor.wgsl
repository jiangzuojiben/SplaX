// Painterly Pass 1: Structure Tensor & Depth/Detail Adaptive Brush Scaling (`@workgroup_size(8, 8, 1)`).
// Outputs `paint_tensor` (Rgba16Float):
//   .x = cos(2 * theta) * confidence  (double-angle axial edge tangent, flip-free)
//   .y = sin(2 * theta) * confidence
//   .z = detail_edge in [0, 1]        (combined color gradient + depth discontinuity)
//   .w = adaptive_size_factor         (clamped in [min_size_mult, max_size_mult])

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>, // x = is_ortho, y = near, z = far, w = pixel_snap
};

struct PainterlyUniform {
    brush_a: vec4<f32>,   // x=brush_size, y=brush_length, z=brush_thinness, w=brush_roundness
    brush_b: vec4<f32>,   // x=brush_bend, y=brush_softness, z=bristle_density, w=grain_strength
    brush_c: vec4<f32>,   // x=streak_length, y=edge_paint_load, z=paint_opacity, w=saturation_boost
    flow_a: vec4<f32>,    // x=hue_variation, y=value_variation, z=flow_align_strength, w=depth_influence
    flow_b: vec4<f32>,    // x=detail_influence, y=min_size_mult, z=max_size_mult, w=depth_adaptive_enabled
    impasto_a: vec4<f32>, // x=relief_strength, y=impasto_specular, z=paper_strength, w=paper_scale
    impasto_b: vec4<f32>, // x=light_offset_x, y=light_offset_y, z=light_height, w=frame_margin_px
    ink_a: vec4<f32>,     // xyz=ink_outline_color_linear, w=ink_outline_opacity
    ink_b: vec4<f32>,     // x=ink_outline_thickness, y=ink_outline_handmade, z=flags, w=0.0
    frame_col: vec4<f32>, // xyz=frame_color_linear, w=0.0
    history_a: vec4<f32>, // x=history_retention, y=motion_repaint_thresh, z=mixbox_blend, w=relief_light_mode
    relief_point: vec4<f32>, // x=point_u, y=point_v, z=history_valid, w=camera_reproject
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(2) var scene_hdr: texture_2d<f32>;
@group(0) @binding(3) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(4) var out_tensor: texture_storage_2d<rgba16float, write>;

fn load_log_color(px: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let p = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    let c = max(textureLoad(scene_hdr, p, 0).rgb, vec3<f32>(0.0));
    return log2(vec3<f32>(1.0) + c * 4.0);
}

fn load_depth(px: vec2<i32>, dims: vec2<i32>) -> f32 {
    let p = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(gbuf_depth, p, 0).r;
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let ipx = vec2<i32>(gid.xy);
    if (ipx.x >= dims.x || ipx.y >= dims.y) {
        return;
    }

    // Adaptive Sobel stride (2..4px) matching Maxime Heckel's multi-pixel structure tensor window
    let min_dim = f32(min(dims.x, dims.y));
    let stride = clamp(i32(round(min_dim / 260.0)), 1, 4);

    let c00 = load_log_color(ipx + vec2<i32>(-stride, -stride), dims);
    let c10 = load_log_color(ipx + vec2<i32>(      0, -stride), dims);
    let c20 = load_log_color(ipx + vec2<i32>( stride, -stride), dims);
    let c01 = load_log_color(ipx + vec2<i32>(-stride,       0), dims);
    let c21 = load_log_color(ipx + vec2<i32>( stride,       0), dims);
    let c02 = load_log_color(ipx + vec2<i32>(-stride,  stride), dims);
    let c12 = load_log_color(ipx + vec2<i32>(      0,  stride), dims);
    let c22 = load_log_color(ipx + vec2<i32>( stride,  stride), dims);

    let sx = (-c00 + c20 - 2.0 * c01 + 2.0 * c21 - c02 + c22) * 0.25;
    let sy = (-c00 - 2.0 * c10 - c20 + c02 + 2.0 * c12 + c22) * 0.25;

    let jxx = dot(sx, sx);
    let jyy = dot(sy, sy);
    let jxy = dot(sx, sy);

    let trace = jxx + jyy;
    let diff = jxx - jyy;
    let aniso = sqrt(diff * diff + 4.0 * jxy * jxy);
    let conf = clamp(aniso / (trace + 0.02), 0.0, 1.0);

    // Edge tangent = gradient angle + pi/2; in double-angle space: 2*(theta_g + pi/2) = 2*theta_g + pi -> negate (diff, 2*jxy)
    let len2 = max(aniso, 1e-5);
    let cos2t = (-diff / len2) * conf;
    let sin2t = (-2.0 * jxy / len2) * conf;

    // 4-neighbor relative depth discontinuity for silhouette-aware detail mask
    let d_c = load_depth(ipx, dims);
    let d_l = load_depth(ipx + vec2<i32>(-stride, 0), dims);
    let d_r = load_depth(ipx + vec2<i32>( stride, 0), dims);
    let d_u = load_depth(ipx + vec2<i32>(0, -stride), dims);
    let d_d = load_depth(ipx + vec2<i32>(0,  stride), dims);

    let is_bg = d_c <= 1e-4 || d_c >= 900.0;
    let denom = max(d_c, 0.25);
    let depth_diff = max(
        max(abs(d_c - d_l), abs(d_c - d_r)),
        max(abs(d_c - d_u), abs(d_c - d_d))
    );
    let depth_edge = select(clamp((depth_diff / denom) * 3.5, 0.0, 1.0), 0.0, is_bg);
    let color_edge = clamp(sqrt(trace) * 1.15, 0.0, 1.0);
    let detail = clamp(max(color_edge, depth_edge), 0.0, 1.0);

    var size_factor = 1.0;
    if (paint_u.flow_b.w > 0.5) {
        let near_p = max(cam.params.y, 0.05);
        let depth_span = clamp(cam.params.z * 0.22, 10.0, 32.0);
        let depth_t = select(clamp((d_c - near_p) / depth_span, 0.0, 1.0), 1.0, is_bg);
        let depth_inf = paint_u.flow_a.w;
        let detail_inf = paint_u.flow_b.x;
        let min_m = paint_u.flow_b.y;
        let max_m = paint_u.flow_b.z;

        let t = clamp(0.45 + depth_t * depth_inf * 0.55 - detail * detail_inf * 0.65, 0.0, 1.0);
        size_factor = mix(min_m, max_m, t);
    }

    textureStore(out_tensor, ipx, vec4<f32>(cos2t, sin2t, detail, size_factor));
}
