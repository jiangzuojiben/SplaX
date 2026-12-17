// FSR 2-Style Temporal Accumulation + Super-Resolution Pass -> MRT:
//   @location(0) Rgba16Float : Full-res upscaled HDR color
//   @location(1) Rg16Float   : Persistent temporal state (.x = accum_count [0..32], .y = luma_lock [0..1])
// Key anti-flicker guarantees:
//   1. Unjittered anchor 3x3 AABB (never jumps by integer render pixels when Halton jitter crosses 0.5)
//   2. Sub-pixel distance-weighted sample injection (far render samples do not overwrite converged history)
//   3. Karis luminance-weighted variance clipping + anti-overshoot 5-tap Catmull-Rom history
//   4. Luma Instability Lock + motion/disocclusion-only reactive attenuation (zero static edge flicker)

struct UpscalerUniform {
    dims: vec4<f32>,       // xy = render_w, render_h; zw = target_w, target_h
    params: vec4<f32>,     // x = taa_blend, y = variance_gamma, z = reactive_weight, w = rcas_sharpness
    jitter_uv: vec4<f32>,  // xy = cur_jitter_uv, zw = prev_jitter_uv
    flags: vec4<u32>,      // x = history_valid, y = upscaler_mode, z = rcas_enabled, w = frame_index
    sky_reproj: mat4x4<f32>,
    cam_params: vec4<f32>, // x = near, y = far, z = is_ortho, w = static_cam (0|1)
};

@group(0) @binding(0) var<uniform> up_u: UpscalerUniform;
@group(0) @binding(1) var scene_hdr: texture_2d<f32>;
@group(0) @binding(2) var history_hdr: texture_2d<f32>;
@group(0) @binding(3) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var history_state: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) state: vec2<f32>,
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
    let s_min = min(min(s_a, s_b), min(s_c, min(s_d, s_e)));
    let s_max = max(max(s_a, s_b), max(s_c, max(s_d, s_e)));
    return clamp(accum / max(sum_w, 1e-4), s_min, min(s_max, vec3<f32>(0.9995)));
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
fn fs_main(in: VsOut) -> FsOut {
    var out: FsOut;
    let sdims = vec2<i32>(textureDimensions(scene_hdr, 0));
    let fdims = vec2<f32>(sdims);
    let ddims = vec2<i32>(textureDimensions(gbuf_depth, 0));
    let dfdims = vec2<f32>(ddims);
    let hdims = vec2<f32>(textureDimensions(history_hdr, 0));

    // Fixed unjittered anchor prevents 3x3 AABB & closest-depth dilation from jumping by
    // integer render pixels whenever Halton jitter crosses 0.5!
    let unjit_src_coord = in.uv * fdims - vec2<f32>(0.5);
    let anchor_px = clamp(vec2<i32>(round(unjit_src_coord)), vec2<i32>(0), sdims - vec2<i32>(1));
    let anchor_dpx = clamp(vec2<i32>(round(in.uv * dfdims - vec2<f32>(0.5))), vec2<i32>(0), ddims - vec2<i32>(1));

    // Jitter-compensated render-res target sample position (+jitter matches camera.rs jitter_ndc sign)
    let cur_jitter_uv = up_u.jitter_uv.xy;
    let cur_jitter_px = cur_jitter_uv * fdims;
    let jit_src_coord = unjit_src_coord + cur_jitter_px;
    let upscale_ratio = hdims / max(fdims, vec2<f32>(1.0));

    var cur_sum = vec3<f32>(0.0);
    var w_sum = 0.0;
    var min_c = vec3<f32>(1e9);
    var max_c = vec3<f32>(-1e9);
    var sum_y = vec3<f32>(0.0);
    var sum_y2 = vec3<f32>(0.0);
    var sum_kw = 0.0;
    var min_y = vec3<f32>(1e9);
    var max_y = vec3<f32>(-1e9);
    var best_d = 1e9;
    var best_vpx = anchor_dpx;
    var min_out_dist_sq = 1e9;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let np = clamp(anchor_px + vec2<i32>(dx, dy), vec2<i32>(0), sdims - vec2<i32>(1));
            let c_comp = hdr_compress(textureLoad(scene_hdr, np, 0).rgb);
            min_c = min(min_c, c_comp);
            max_c = max(max_c, c_comp);

            let ycocg = rgb_to_ycocg(c_comp);
            let kw = 1.0 / (1.0 + max(ycocg.x, 0.0));
            sum_y = sum_y + ycocg * kw;
            sum_y2 = sum_y2 + (ycocg * ycocg) * kw;
            sum_kw = sum_kw + kw;
            min_y = min(min_y, ycocg);
            max_y = max(max_y, ycocg);

            let delta = vec2<f32>(np) - jit_src_coord;
            let out_delta = delta * upscale_ratio;
            min_out_dist_sq = min(min_out_dist_sq, dot(out_delta, out_delta));

            let wt = max(lanczos2_1d(delta.x) * lanczos2_1d(delta.y), 0.0);
            cur_sum = cur_sum + c_comp * wt;
            w_sum = w_sum + wt;

            let ndp = clamp(anchor_dpx + vec2<i32>(dx, dy), vec2<i32>(0), ddims - vec2<i32>(1));
            let d = textureLoad(gbuf_depth, ndp, 0).r;
            if (d < best_d) {
                best_d = d;
                best_vpx = ndp;
            }
        }
    }

    let cur_comp = select(
        hdr_compress(textureSampleLevel(scene_hdr, linear_sampler, clamp(in.uv + cur_jitter_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb),
        clamp(cur_sum / max(w_sum, 1e-4), min_c, max_c),
        w_sum > 1e-4
    );
    let cur_y = rgb_to_ycocg(cur_comp);
    let out_alpha = textureSampleLevel(scene_hdr, linear_sampler, clamp(in.uv + cur_jitter_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).a;

    if (up_u.flags.x == 0u) {
        out.color = vec4<f32>(hdr_decompress(cur_comp), out_alpha);
        out.state = vec2<f32>(1.0, 0.0);
        return out;
    }

    var vel = textureLoad(gbuf_velocity, best_vpx, 0).xy;
    if (best_d >= 50000.0) {
        vel = eval_sky_velocity(in.uv);
    }
    let prev_uv = in.uv - vel;
    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        out.color = vec4<f32>(hdr_decompress(cur_comp), out_alpha);
        out.state = vec2<f32>(1.0, 0.0);
        return out;
    }

    let stochastic_on = (up_u.flags.z & 2u) != 0u;
    let max_accum = select(32.0, 48.0, stochastic_on);

    let hist_comp = sample_history_bicubic_comp(prev_uv, hdims);
    let hist_y = rgb_to_ycocg(hist_comp);
    let prev_state = textureSampleLevel(history_state, linear_sampler, prev_uv, 0.0).xy;
    let prev_accum = clamp(prev_state.x, 0.0, max_accum);
    let prev_lock = clamp(prev_state.y, 0.0, 1.0);

    let inv_kw = 1.0 / max(sum_kw, 1e-4);
    let mean_y = sum_y * inv_kw;
    let var_y = max(sum_y2 * inv_kw - mean_y * mean_y, vec3<f32>(0.0));
    let std_y = sqrt(var_y);

    let speed_px = length(vel * hdims);
    let is_static_cam = up_u.cam_params.w > 0.5;
    let is_static_px = speed_px < 0.15;

    let gamma = up_u.params.y;
    let base_min = max(min_y, mean_y - std_y * gamma);
    let base_max = min(max_y, mean_y + std_y * gamma);
    let base_clipped = clip_to_aabb(base_min, base_max, hist_y);
    let clip_dist = length(hist_y - base_clipped);

    // Sub-pixel proximity weight: render samples landing close to this output pixel contribute
    // strongly; far samples contribute gently so already super-resolved history stays crisp & stable.
    let sample_prox = exp(-1.15 * min_out_dist_sq);

    // Motion & disocclusion detection (no static high-contrast reactive penalty!)
    let motion_gate = smoothstep(0.15, 1.25, speed_px);
    let disocc = clamp(clip_dist * 4.5 * motion_gate, 0.0, 0.85);
    let accum_inc = mix(0.35, 1.0, sample_prox);
    let next_accum = clamp(prev_accum * (1.0 - disocc) + accum_inc, 1.0, max_accum);

    // Persistent Luma Instability Lock: stabilizes thin high-frequency 3DGS geometry across
    // upscaled Halton phases, unlocking immediately on motion/disocclusion to avoid ghosting.
    let edge_activity = smoothstep(0.015, 0.12, std_y.x);
    let lock_gain = select(0.0, (0.08 + 0.06 * edge_activity) * mix(0.5, 1.0, sample_prox), is_static_px && prev_accum >= 2.5);
    let lock_decay = clamp(speed_px * 0.35 + disocc * 1.2, 0.0, 1.0);
    let next_lock = clamp(prev_lock * (1.0 - lock_decay) + lock_gain, 0.0, 1.0);

    let lock_boost = next_lock * select(0.65, 1.0, is_static_cam);
    var gamma_eff = mix(gamma, max(gamma * 1.9, 2.6), lock_boost);
    if (stochastic_on) {
        let stoch_still = 1.0 - motion_gate;
        gamma_eff = max(gamma_eff, mix(gamma, 2.40, stoch_still));
    }
    let lock_margin = max(vec3<f32>(0.045, 0.025, 0.025), std_y * 0.80) * lock_boost;
    let aabb_min = max(min_y - lock_margin, mean_y - std_y * gamma_eff);
    let aabb_max = min(max_y + lock_margin, mean_y + std_y * gamma_eff);
    var clipped_y = clip_to_aabb(aabb_min, aabb_max, hist_y);
    // Soft-clip protection for converged static thin edges at low render_scale (e.g. 0.5x):
    // prevents single Halton phases that miss a sub-pixel bar from slicing converged history.
    if (is_static_cam && is_static_px && prev_accum >= 4.0) {
        clipped_y = mix(clipped_y, hist_y, 0.65 * lock_boost);
    }

    let motion_reactive = clamp(speed_px * 0.11 * up_u.params.z, 0.0, 0.72);
    let reactive = max(motion_reactive, disocc * clamp(up_u.params.z + 0.35, 0.35, 1.0));

    let conv_w = 1.0 - (1.0 / next_accum);
    let max_hist_w = select(0.97, 0.978, stochastic_on);
    let steady_w = clamp(mix(up_u.params.x, max(up_u.params.x, select(0.96, 0.976, stochastic_on)), lock_boost), 0.05, max_hist_w);
    let base_hist_w = clamp(min(conv_w, steady_w) * (1.0 - reactive), 0.0, max_hist_w);

    // Modulate current-sample injection by sub-pixel proximity once past initial warmup/disocclusion
    let prox_scale = select(1.0, mix(0.28, 1.0, sample_prox), prev_accum >= 2.0 && disocc < 0.2);
    let cur_w = (1.0 - base_hist_w) * prox_scale;
    let hist_weight = clamp(1.0 - cur_w, 0.0, 0.985);

    let blended_y = mix(cur_y, clipped_y, hist_weight);
    out.color = vec4<f32>(hdr_decompress(ycocg_to_rgb(blended_y)), out_alpha);
    out.state = vec2<f32>(next_accum, next_lock);
    return out;
}
