// Painterly Pass 1B: Depth-Aware Separable Gaussian Smoothing of Structure Tensor (ETF).
// Entry 1 `cs_blur_h`: `paint_tensor_raw` -> `paint_tensor_tmp` (horizontal 9-tap bilateral Gaussian).
// Entry 2 `cs_blur_v`: `paint_tensor_tmp` -> `paint_tensor` (vertical 9-tap bilateral Gaussian + eigen-tangent):
//   .x = cos(2 * theta) * confidence  (smooth double-angle axial edge tangent, flip-free)
//   .y = sin(2 * theta) * confidence
//   .z = detail_edge in [0, 1]        (crisp local + smoothed silhouette/crease/color detail)
//   .w = adaptive_size_factor         (smaller on high-detail/edges, broader on flat low-gradient planes)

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
@group(0) @binding(2) var in_tensor: texture_2d<f32>;
@group(0) @binding(3) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(4) var out_tensor: texture_storage_2d<rgba16float, write>;

const GAUSS_W = array<f32, 5>(0.227027, 0.194595, 0.121622, 0.054054, 0.016216);

fn depth_weight(d_c: f32, d_n: f32) -> f32 {
    let c_bg = d_c <= 1e-4 || d_c >= 50000.0;
    let n_bg = d_n <= 1e-4 || d_n >= 50000.0;
    if (c_bg != n_bg) {
        return 0.0;
    }
    if (c_bg) {
        return 1.0;
    }
    let rel = abs(d_c - d_n) / max(min(d_c, d_n), 0.20);
    return exp(-rel * 10.0);
}

fn blur_1d(ipx: vec2<i32>, dims: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let d_c = textureLoad(gbuf_depth, ipx, 0).r;
    let t_c = textureLoad(in_tensor, ipx, 0);
    var acc_j = t_c.xyz * GAUSS_W[0];
    var acc_d = t_c.w * GAUSS_W[0];
    var sum_w = GAUSS_W[0];
    var peak_d = t_c.w;

    for (var k = 1; k <= 4; k = k + 1) {
        let gw = GAUSS_W[k];
        let p_pos = clamp(ipx + axis * (k * 2), vec2<i32>(0), dims - vec2<i32>(1));
        let p_neg = clamp(ipx - axis * (k * 2), vec2<i32>(0), dims - vec2<i32>(1));

        let w_pos = gw * depth_weight(d_c, textureLoad(gbuf_depth, p_pos, 0).r);
        let t_pos = textureLoad(in_tensor, p_pos, 0);
        acc_j = acc_j + t_pos.xyz * w_pos;
        acc_d = acc_d + t_pos.w * w_pos;
        sum_w = sum_w + w_pos;
        if (k == 1 && w_pos > 0.02) {
            peak_d = max(peak_d, t_pos.w * 0.85);
        }

        let w_neg = gw * depth_weight(d_c, textureLoad(gbuf_depth, p_neg, 0).r);
        let t_neg = textureLoad(in_tensor, p_neg, 0);
        acc_j = acc_j + t_neg.xyz * w_neg;
        acc_d = acc_d + t_neg.w * w_neg;
        sum_w = sum_w + w_neg;
        if (k == 1 && w_neg > 0.02) {
            peak_d = max(peak_d, t_neg.w * 0.85);
        }
    }

    let inv_w = 1.0 / max(sum_w, 1e-4);
    let smooth_d = acc_d * inv_w;
    // Preserve crisp local detail peaks while smoothing noisy micro-textures
    let detail_out = clamp(max(smooth_d, peak_d * 0.72), 0.0, 1.0);
    return vec4<f32>(acc_j * inv_w, detail_out);
}

@compute @workgroup_size(8, 8, 1)
fn cs_blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(in_tensor));
    let ipx = vec2<i32>(gid.xy);
    if (ipx.x >= dims.x || ipx.y >= dims.y) {
        return;
    }
    let res = blur_1d(ipx, dims, vec2<i32>(1, 0));
    textureStore(out_tensor, ipx, res);
}

@compute @workgroup_size(8, 8, 1)
fn cs_blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(in_tensor));
    let ipx = vec2<i32>(gid.xy);
    if (ipx.x >= dims.x || ipx.y >= dims.y) {
        return;
    }

    let sm = blur_1d(ipx, dims, vec2<i32>(0, 1));
    let jxx = sm.x;
    let jyy = sm.y;
    let jxy = sm.z;
    let detail = sm.w;

    let trace = jxx + jyy;
    let diff = jxx - jyy;
    let aniso = sqrt(diff * diff + 4.0 * jxy * jxy);
    // Anisotropy coherence confidence in [0, 1]
    let conf = clamp(aniso / (trace + 0.012), 0.0, 1.0);

    // Edge tangent = gradient angle + pi/2 -> negate (diff, 2*jxy) in double-angle space
    let len2 = max(aniso, 1e-5);
    let cos2t = (-diff / len2) * conf;
    let sin2t = (-2.0 * jxy / len2) * conf;

    var size_factor = 1.0;
    if (paint_u.flow_b.w > 0.5) {
        let d_c = textureLoad(gbuf_depth, ipx, 0).r;
        let is_bg = d_c <= 1e-4 || d_c >= 50000.0;
        let near_p = max(cam.params.y, 0.05);
        let depth_span = clamp(cam.params.z * 0.25, 14.0, 48.0);
        let depth_t = select(clamp((d_c - near_p) / depth_span, 0.0, 1.0), 1.0, is_bg);

        let depth_inf = paint_u.flow_a.w;
        let detail_inf = paint_u.flow_b.x;
        let min_m = paint_u.flow_b.y;
        let max_m = paint_u.flow_b.z;

        // Arcane/Fortiche size discipline:
        // High detail (windows, lanterns, silhouettes, creases) ALWAYS shrinks strongly toward `min_m`.
        // Far atmospheric broadening ONLY applies to low-detail broad planes (sky/distant walls), never mid-ground details!
        let flat_mask = 1.0 - smoothstep(0.18, 0.55, detail);
        let broad_bias = 0.62 - detail * detail_inf * 0.85 + depth_t * depth_inf * 0.35 * flat_mask;
        size_factor = mix(min_m, max_m, clamp(broad_bias, 0.0, 1.0));
    }

    textureStore(out_tensor, ipx, vec4<f32>(cos2t, sin2t, detail, size_factor));
}
