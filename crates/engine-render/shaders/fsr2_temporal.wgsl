// FSR 2-Style Temporal Accumulation + Upscaling Pass -> full-res Rgba16Float.
// Combines jitter-compensated 3x3 render-res Lanczos2 reconstruction with
// compressed-space Catmull-Rom reprojection, closest-depth velocity dilation,
// analytical sky velocity, ray-to-AABB YCoCg variance clipping, and reactive attenuation.

struct UpscalerUniform {
    dims: vec4<f32>,       // xy = render_w, render_h; zw = target_w, target_h
    params: vec4<f32>,     // x = taa_blend, y = variance_gamma, z = reactive_weight, w = rcas_sharpness
    jitter_uv: vec4<f32>,  // xy = cur_jitter_uv, zw = prev_jitter_uv
    flags: vec4<u32>,      // x = history_valid, y = upscaler_mode, z = rcas_enabled, w = frame_index
    sky_reproj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> up_u: UpscalerUniform;
@group(0) @binding(1) var scene_hdr: texture_2d<f32>;
@group(0) @binding(2) var history_hdr: texture_2d<f32>;
@group(0) @binding(3) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn max3(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

fn hdr_compress(c: vec3<f32>) -> vec3<f32> {
    let p = max(c, vec3<f32>(0.0));
    return p / (1.0 + max3(p));
}

fn hdr_decompress(c: vec3<f32>) -> vec3<f32> {
    let p = clamp(c, vec3<f32>(0.0), vec3<f32>(0.9995));
    return p / max(1.0 - max3(p), 1e-4);
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    let co = c.r - c.b;
    let t = c.b + co * 0.5;
    let cg = c.g - t;
    let y = t + cg * 0.5;
    return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let t = c.x - c.z * 0.5;
    let g = c.z + t;
    let b = t - c.y * 0.5;
    let r = b + c.y;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn clip_to_aabb(aabb_min: vec3<f32>, aabb_max: vec3<f32>, hist_y: vec3<f32>) -> vec3<f32> {
    let center = 0.5 * (aabb_min + aabb_max);
    let extents = max(0.5 * (aabb_max - aabb_min), vec3<f32>(1e-5));
    let offset = hist_y - center;
    let ts = abs(offset / extents);
    let max_t = max(ts.x, max(ts.y, ts.z));
    if (max_t > 1.0) {
        return center + offset / max_t;
    }
    return hist_y;
}

fn lanczos2_1d(x: f32) -> f32 {
    let ax = abs(x);
    if (ax >= 2.0) {
        return 0.0;
    }
    if (ax < 1e-4) {
        return 1.0;
    }
    let pi_x = 3.14159265 * ax;
    return (sin(pi_x) / pi_x) * (sin(pi_x * 0.5) / (pi_x * 0.5));
}

fn sample_history_bicubic_comp(uv: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let tex_pos = uv * dims;
    let center_pos = floor(tex_pos - 0.5) + 0.5;
    let f = tex_pos - center_pos;
    let f2 = f * f;
    let f3 = f * f2;

    let w0 = -0.5 * f3 + f2 - 0.5 * f;
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
    let w3 = 0.5 * f3 - 0.5 * f2;

    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1e-4));

    let inv = 1.0 / dims;
    let tc0 = clamp((center_pos - 1.0) * inv, vec2<f32>(0.0), vec2<f32>(1.0));
    let tc12 = clamp((center_pos + offset12) * inv, vec2<f32>(0.0), vec2<f32>(1.0));
    let tc3 = clamp((center_pos + 2.0) * inv, vec2<f32>(0.0), vec2<f32>(1.0));

    let s_a = hdr_compress(textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(tc12.x, tc0.y), 0.0).rgb);
    let s_b = hdr_compress(textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(tc0.x, tc12.y), 0.0).rgb);
    let s_c = hdr_compress(textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(tc12.x, tc12.y), 0.0).rgb);
    let s_d = hdr_compress(textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(tc3.x, tc12.y), 0.0).rgb);
    let s_e = hdr_compress(textureSampleLevel(history_hdr, linear_sampler, vec2<f32>(tc12.x, tc3.y), 0.0).rgb);

    let wx = w12.x;
    let wy = w12.y;
    let sum_w = wx * w0.y + w0.x * wy + wx * wy + w3.x * wy + wx * w3.y;
    let accum = s_a * (wx * w0.y)
        + s_b * (w0.x * wy)
        + s_c * (wx * wy)
        + s_d * (w3.x * wy)
        + s_e * (wx * w3.y);
    return clamp(accum / max(sum_w, 1e-4), vec3<f32>(0.0), vec3<f32>(0.9995));
}

fn eval_sky_velocity(uv: vec2<f32>) -> vec2<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let pclip = up_u.sky_reproj * vec4<f32>(ndc.x, ndc.y, 0.999, 1.0);
    if (abs(pclip.w) <= 1e-5) {
        return vec2<f32>(0.0);
    }
    let pndc = pclip.xy / pclip.w;
    let puv = vec2<f32>(pndc.x * 0.5 + 0.5, 0.5 - pndc.y * 0.5);
    return uv - puv;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sdims = vec2<i32>(textureDimensions(scene_hdr, 0));
    let fdims = vec2<f32>(sdims);
    let ddims = vec2<i32>(textureDimensions(gbuf_depth, 0));
    let dfdims = vec2<f32>(ddims);

    // Jitter-compensated render-res sample position (+jitter matches camera.rs jitter_ndc sign)
    let cur_jitter_uv = up_u.jitter_uv.xy;
    let cur_jitter_px = cur_jitter_uv * fdims;
    let src_coord = in.uv * fdims - vec2<f32>(0.5) + cur_jitter_px;
    let base_px = clamp(vec2<i32>(round(src_coord)), vec2<i32>(0), sdims - vec2<i32>(1));
    let dpx = clamp(vec2<i32>(round(in.uv * dfdims - vec2<f32>(0.5) + cur_jitter_uv * dfdims)), vec2<i32>(0), ddims - vec2<i32>(1));

    var cur_sum = vec3<f32>(0.0);
    var w_sum = 0.0;
    var min_c = vec3<f32>(1e9);
    var max_c = vec3<f32>(-1e9);
    var sum_y = vec3<f32>(0.0);
    var sum_y2 = vec3<f32>(0.0);
    var min_y = vec3<f32>(1e9);
    var max_y = vec3<f32>(-1e9);
    var best_d = 1e9;
    var best_vpx = dpx;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let np = clamp(base_px + vec2<i32>(dx, dy), vec2<i32>(0), sdims - vec2<i32>(1));
            let c_comp = hdr_compress(textureLoad(scene_hdr, np, 0).rgb);
            min_c = min(min_c, c_comp);
            max_c = max(max_c, c_comp);

            let ycocg = rgb_to_ycocg(c_comp);
            sum_y = sum_y + ycocg;
            sum_y2 = sum_y2 + ycocg * ycocg;
            min_y = min(min_y, ycocg);
            max_y = max(max_y, ycocg);

            let delta = vec2<f32>(np) - src_coord;
            let wt = lanczos2_1d(delta.x) * lanczos2_1d(delta.y);
            cur_sum = cur_sum + c_comp * wt;
            w_sum = w_sum + wt;

            let ndp = clamp(dpx + vec2<i32>(dx, dy), vec2<i32>(0), ddims - vec2<i32>(1));
            let d = textureLoad(gbuf_depth, ndp, 0).r;
            if (d < best_d) {
                best_d = d;
                best_vpx = ndp;
            }
        }
    }

    let cur_comp = clamp(cur_sum / max(w_sum, 1e-4), min_c, max_c);
    let cur_y = rgb_to_ycocg(cur_comp);
    let out_alpha = textureSampleLevel(scene_hdr, linear_sampler, clamp(in.uv + cur_jitter_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).a;

    if (up_u.flags.x == 0u) {
        return vec4<f32>(hdr_decompress(cur_comp), out_alpha);
    }

    var vel = textureLoad(gbuf_velocity, best_vpx, 0).xy;
    if (best_d >= 900.0) {
        vel = eval_sky_velocity(in.uv);
    }
    let prev_uv = in.uv - vel;
    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        return vec4<f32>(hdr_decompress(cur_comp), out_alpha);
    }

    let hdims = vec2<f32>(textureDimensions(history_hdr, 0));
    let hist_comp = sample_history_bicubic_comp(prev_uv, hdims);
    let hist_y = rgb_to_ycocg(hist_comp);

    let mean_y = sum_y / 9.0;
    let var_y = max(sum_y2 / 9.0 - mean_y * mean_y, vec3<f32>(0.0));
    let std_y = sqrt(var_y);
    let gamma = up_u.params.y;
    let aabb_min = max(min_y, mean_y - std_y * gamma);
    let aabb_max = min(max_y, mean_y + std_y * gamma);
    let clipped_y = clip_to_aabb(aabb_min, aabb_max, hist_y);

    let speed_px = length(vel * hdims);
    let contrast = clamp(abs(cur_y.x - mean_y.x) * 4.0, 0.0, 1.0);
    let reactive = clamp((speed_px * 0.12 + contrast * 0.35) * up_u.params.z, 0.0, 0.85);
    let hist_weight = clamp(up_u.params.x * (1.0 - reactive), 0.0, 0.96);

    let blended_y = mix(cur_y, clipped_y, hist_weight);
    return vec4<f32>(hdr_decompress(ycocg_to_rgb(blended_y)), out_alpha);
}
