// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`).
// Half-Resolution Spatiotemporal Shadow Denoiser (SVGF / AMD FFX Shadow Denoiser inspired):
//   - Entry 1: `cs_rt_dir_shadow_temporal`
//       Reprojects previous frame's half-res shadow history via closest-depth `gbuf_velocity`,
//       validates disocclusion with Depth + Normal + InstanceID hash, applies 3x3 spatial mean/variance
//       neighborhood clamping to prevent ghosting, and tracks effective sample count `hist_len` [1..16].
//   - Entry 2: `cs_rt_dir_shadow_atrous`
//       Penumbra-distance & variance-guided 3x3 edge-avoiding À-Trous wavelet filter (steps 1, 2, 4).
//       Preserves razor-sharp contact shadows (small `hit_dist`) and smooths wide penumbras cleanly.
//
// Channel Layout (`Rgba16Float` @ W/2 x H/2):
//   .r = visibility [0..1]
//   .g = variance [0..1]
//   .b = effective history length `hist_len` [1..16]
//   .a = normalized hit distance `norm_hit_dist` [0..1]

struct RtShadowUniform {
    sun_dir_tan: vec4<f32>,   // xyz = normalized sun_dir, w = tan_half_sun_angle
    dims: vec4<f32>,          // x = trace_w, y = trace_h, z = full_w, w = full_h
    params_a: vec4<f32>,      // x = splat_scale, y = inv_splat_scale_sq, z = shadow_normal_bias, w = max_trace_dist
    counts_flags: vec4<u32>,  // x = spp, y = frame_index, z = bvh_node_count, w = flags
    denoise_params: vec4<f32>,// x = atrous_step, y = temporal_blend_min, z = depth_sigma, w = normal_power
    jitter_params: vec4<f32>, // x = jitter_delta_x_px, y = jitter_delta_y_px, z = jitter_active, w = unused
    bias_params: vec4<f32>,   // x = shadow_bias (depth_bias), y = shadow_alpha_cutoff, z = 0, w = 0
};

// Shared Group 0 layout across both entry points (strictly <= 7/16 sampled textures, 0 storage buffers)
@group(0) @binding(0) var<uniform> rt_u: RtShadowUniform;
@group(0) @binding(1) var raw_or_src_shadow: texture_2d<f32>;
@group(0) @binding(2) var prev_shadow_hist: texture_2d<f32>;
@group(0) @binding(3) var prev_geom_tex: texture_2d<f32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(6) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(7) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(8) var out_shadow: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var out_geom: texture_storage_2d<rgba16float, write>;

const QUADRANT_OFFSETS = array<vec2<i32>, 4>(
    vec2<i32>(0, 0),
    vec2<i32>(1, 1),
    vec2<i32>(1, 0),
    vec2<i32>(0, 1)
);

fn hash_inst_f16(inst_raw: u32) -> f32 {
    let id = inst_raw & 0x3FFFFFFFu;
    return f32(id & 1023u) * (1.0 / 1024.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_dir_shadow_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(rt_u.dims.x), i32(rt_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let full_dims = vec2<i32>(i32(rt_u.dims.z), i32(rt_u.dims.w));
    let is_full_res = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let flags = rt_u.counts_flags.w;
    let history_valid = (flags & 2u) != 0u;
    let is_crisp = (flags & 8u) != 0u;
    let quad_phase = select(0u, (flags >> 4u) & 3u, history_valid);
    let q_off = QUADRANT_OFFSETS[quad_phase];
    let full_px = select(
        clamp(hpx * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1)),
        hpx,
        is_full_res
    );

    let cur_raw = textureLoad(raw_or_src_shadow, hpx, 0);
    let cur_vis = clamp(cur_raw.r, 0.0, 1.0);
    let cur_hit = clamp(cur_raw.g, 0.0, 1.0);
    let cur_spp = select(clamp(cur_raw.a, 1.0, 8.0), 1.0, cur_raw.a < 0.75);
    let cur_depth = textureLoad(gbuf_depth, full_px, 0).r;
    let cur_oct_n = textureLoad(gbuf_normal, full_px, 0).xy;
    let cur_n = decode_octahedral_normal(cur_oct_n);
    let cur_inst = textureLoad(gbuf_instance, full_px, 0).r & 0x3FFFFFFFu;
    let cur_inst_h = hash_inst_f16(cur_inst);

    // Store current geometry guide for next frame's disocclusion validation
    textureStore(out_geom, hpx, vec4<f32>(cur_depth, cur_oct_n.x, cur_oct_n.y, cur_inst_h));

    if (cur_raw.a < 0.5 || cur_depth >= 50000.0) {
        textureStore(out_shadow, hpx, vec4<f32>(1.0, 0.0, 1.0, 1.0));
        return;
    }

    // Deterministic hard shadows (`crisp_pixel_snapped` or `pcss_light_size == 0`) have zero ray variance -> bypass temporal blend completely (0.000 jitter!)
    let is_hard_shadow = is_crisp || rt_u.sun_dir_tan.w <= 1e-5;
    if (is_hard_shadow) {
        textureStore(out_shadow, hpx, vec4<f32>(cur_vis, 0.0, 1.0, cur_hit));
        return;
    }

    // 5x5 spatial moments of current raw visibility (reduces 1-spp Bernoulli variance collapse on distant penumbras)
    var m1 = 0.0;
    var m2 = 0.0;
    var w_sum = 0.0;
    let d_sig = max(cur_depth * 0.05, 0.08);
    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let np = clamp(hpx + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
            let s = textureLoad(raw_or_src_shadow, np, 0);
            if (s.a < 0.5) {
                continue;
            }
            let d_diff = abs(s.b - cur_depth) / d_sig;
            let dist2 = f32(dx * dx + dy * dy);
            let w = exp(-d_diff * d_diff - dist2 * 0.12);
            m1 = m1 + s.r * w;
            m2 = m2 + s.r * s.r * w;
            w_sum = w_sum + w;
        }
    }
    let inv_w = 1.0 / max(w_sum, 1e-4);
    let mean_v = m1 * inv_w;
    let spatial_var = max(m2 * inv_w - mean_v * mean_v, 0.0);
    let spatial_std = sqrt(spatial_var);

    if (!history_valid) {
        textureStore(out_shadow, hpx, vec4<f32>(cur_vis, spatial_var, cur_spp, cur_hit));
        return;
    }

    // Exact velocity lookup (direct 1x at full-res, closest-depth 2x2 dilation at half-res)
    var best_vpx = full_px;
    if (!is_full_res) {
        var best_d = 1e30;
        let base_fpx = hpx * 2;
        for (var dy = 0; dy < 2; dy = dy + 1) {
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let cpx = clamp(base_fpx + vec2<i32>(dx, dy), vec2<i32>(0), full_dims - vec2<i32>(1));
                let cd = textureLoad(gbuf_depth, cpx, 0).r;
                if (cd < best_d) {
                    best_d = cd;
                    best_vpx = cpx;
                }
            }
        }
    }
    let vel = textureLoad(gbuf_velocity, best_vpx, 0).xy;
    let full_dims_f = vec2<f32>(full_dims);
    // Exact full-res pixel reprojection with TAA/FSR2 Halton jitter delta compensation (zero odd-dim drift!)
    let cur_full_px_f = vec2<f32>(full_px) + vec2<f32>(0.5);
    let prev_full_px_f = cur_full_px_f - vel * full_dims_f - rt_u.jitter_params.xy;

    if (prev_full_px_f.x < 0.0 || prev_full_px_f.x >= full_dims_f.x ||
        prev_full_px_f.y < 0.0 || prev_full_px_f.y >= full_dims_f.y) {
        textureStore(out_shadow, hpx, vec4<f32>(cur_vis, spatial_var, cur_spp, cur_hit));
        return;
    }

    // Manual 2x2 bilinear history gather with per-tap Depth + Normal + InstanceID disocclusion test
    let fcoord = select(
        (prev_full_px_f - vec2<f32>(0.5) - vec2<f32>(q_off)) * 0.5,
        prev_full_px_f - vec2<f32>(0.5),
        is_full_res
    );
    let base_p = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(base_p), vec2<f32>(0.0), vec2<f32>(1.0));
    let jitter_active = rt_u.jitter_params.z > 0.5;
    let depth_thresh = max(cur_depth * select(0.05, 0.08, jitter_active), select(0.08, 0.12, jitter_active));
    let norm_thresh = select(0.85, 0.72, jitter_active);

    var acc_hist = vec4<f32>(0.0);
    var acc_hw = 0.0;
    for (var dy = 0; dy < 2; dy = dy + 1) {
        let wy = select(1.0 - frac.y, frac.y, dy != 0);
        for (var dx = 0; dx < 2; dx = dx + 1) {
            let wx = select(1.0 - frac.x, frac.x, dx != 0);
            let ppx = clamp(base_p + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
            let pg = textureLoad(prev_geom_tex, ppx, 0);
            if (pg.x >= 50000.0) {
                continue;
            }
            let d_ok = abs(pg.x - cur_depth) <= depth_thresh;
            let pn = decode_octahedral_normal(pg.yz);
            let n_ok = dot(pn, cur_n) >= norm_thresh;
            let inst_ok = abs(pg.w - cur_inst_h) < (0.5 / 1024.0);
            if (d_ok && n_ok && inst_ok) {
                let bw = wx * wy;
                acc_hist = acc_hist + textureLoad(prev_shadow_hist, ppx, 0) * bw;
                acc_hw = acc_hw + bw;
            }
        }
    }

    let shadows_dynamic = (flags & (1u << 12u)) != 0u;
    let speed = length(vel * full_dims_f);

    if (acc_hw < 1e-4 && jitter_active && speed < 0.05) {
        // Under static-camera TAA/FSR2 Halton jitter, 1px silhouettes can miss the 2x2 bilinear footprint
        // by a half-res texel; check 4 axial neighbors before falling back to disocclusion reset.
        let offs = array<vec2<i32>, 4>(
            vec2<i32>(-1, 0),
            vec2<i32>(1, 0),
            vec2<i32>(0, -1),
            vec2<i32>(0, 1)
        );
        for (var k = 0; k < 4; k = k + 1) {
            let ppx = clamp(hpx + offs[k], vec2<i32>(0), half_dims - vec2<i32>(1));
            let pg = textureLoad(prev_geom_tex, ppx, 0);
            if (pg.x >= 50000.0) {
                continue;
            }
            let d_ok = abs(pg.x - cur_depth) <= depth_thresh;
            let pn = decode_octahedral_normal(pg.yz);
            let n_ok = dot(pn, cur_n) >= norm_thresh;
            let inst_ok = abs(pg.w - cur_inst_h) < (0.5 / 1024.0);
            if (d_ok && n_ok && inst_ok) {
                acc_hist = acc_hist + textureLoad(prev_shadow_hist, ppx, 0);
                acc_hw = acc_hw + 1.0;
            }
        }
    }

    if (acc_hw < 1e-4) {
        // Use depth-weighted 5x5 spatial mean on 1-spp disocclusion reset; preserve crisp multi-spp adaptive burst!
        let init_v = select(cur_vis, mean_v, w_sum > 1.5 && cur_spp < 3.0);
        textureStore(out_shadow, hpx, vec4<f32>(init_v, spatial_var, cur_spp, cur_hit));
        return;
    }

    let hist = acc_hist / acc_hw;
    let min_alpha = clamp(rt_u.denoise_params.y, 0.01, 0.35);
    // Global sun rotation passes `temporal_blend_min = 0.08`; local dynamic casters under a stationary
    // sun pass `0.015` and only activate short dynamic history on pixels with motion or local shadow divergence,
    // keeping distant stationary sunlit penumbrae locked at 64-frame history with zero shimmer.
    let global_sun_dynamic = shadows_dynamic && (min_alpha >= 0.05);
    let mean_delta = abs(mean_v - hist.r);
    let hit_changed = (hist.a > 0.01 || cur_hit > 0.01)
        && abs(cur_hit - hist.a) > max(0.35, 0.25 * max(cur_hit, hist.a))
        && (mean_v < 0.95 || hist.r < 0.95);
    let local_shadow_dynamic = global_sun_dynamic || (shadows_dynamic && (
        speed >= 0.05
        || mean_delta > max(0.14, 1.35 * spatial_std)
        || hit_changed
    ));
    let is_stationary_static = (!local_shadow_dynamic) && (speed < 0.05);
    let max_len = select(select(24.0, 12.0, local_shadow_dynamic), 64.0, is_stationary_static);
    let prev_len = clamp(hist.b, 0.0, max_len);
    let new_len = min(prev_len + cur_spp, max_len);

    // On stationary pixels with static shadow casters and stationary sun, geometry passed disocclusion validation
    // and true visibility is invariant across frames: avoid collapsing converged history onto 1-spp streaks!
    // When moving camera or when dynamic casters / sun angle changed locally, apply sample-count-aware 5x5 variance clamping.
    var clamped_hist_v = hist.r;
    if (!is_stationary_static) {
        let mc_std_floor = max(0.06, 0.35 / sqrt(max(w_sum, 1.0)));
        let hist_std_term = select(sqrt(max(hist.g, 0.0)) * 0.5, 0.0, local_shadow_dynamic);
        let eff_std = max(spatial_std, max(hist_std_term, mc_std_floor));
        let cam_gamma = mix(2.2, 1.15, clamp(speed * 0.25, 0.0, 1.0));
        let clamp_gamma = select(cam_gamma, min(cam_gamma, 1.45), local_shadow_dynamic);
        let v_lo = clamp(mean_v - clamp_gamma * eff_std, 0.0, 1.0);
        let v_hi = clamp(mean_v + clamp_gamma * eff_std, 0.0, 1.0);
        clamped_hist_v = clamp(hist.r, v_lo, v_hi);
    }

    let dyn_min_alpha = max(min_alpha, 0.08);
    let eff_min_alpha = select(min_alpha, min(dyn_min_alpha * sqrt(cur_spp), 0.35), local_shadow_dynamic);
    let alpha = clamp(max(cur_spp / new_len, eff_min_alpha), 0.01, 0.75);
    let out_v = mix(clamped_hist_v, cur_vis, alpha);
    let out_hit = mix(hist.a, cur_hit, alpha);
    let diff = cur_vis - out_v;
    let out_var = mix(hist.g, max(spatial_var, diff * diff), max(alpha, 0.12));

    textureStore(out_shadow, hpx, vec4<f32>(out_v, clamp(out_var, 0.0, 1.0), new_len, out_hit));
}

// 3x3 À-Trous spatial wavelet kernel weights: [1/4, 1/8, 1/16]
fn atrous_weight(dx: i32, dy: i32) -> f32 {
    let adx = abs(dx);
    let ady = abs(dy);
    if (adx == 0 && ady == 0) {
        return 0.25;
    }
    if (adx == 0 || ady == 0) {
        return 0.125;
    }
    return 0.0625;
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_dir_shadow_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(rt_u.dims.x), i32(rt_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let full_dims = vec2<i32>(i32(rt_u.dims.z), i32(rt_u.dims.w));
    let is_full_res = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let flags = rt_u.counts_flags.w;
    let history_valid = (flags & 2u) != 0u;
    let is_crisp = (flags & 8u) != 0u;
    let debug_spp_heatmap = (flags & (1u << 18u)) != 0u;
    let quad_phase = select(0u, (flags >> 4u) & 3u, history_valid);
    let q_off = QUADRANT_OFFSETS[quad_phase];
    let center = textureLoad(raw_or_src_shadow, hpx, 0);

    // Deterministic hard shadow mode or SPP heatmap debug view: pass through untouched
    if (debug_spp_heatmap || is_crisp || rt_u.sun_dir_tan.w <= 1e-5) {
        textureStore(out_shadow, hpx, center);
        return;
    }

    let full_px = select(
        clamp(hpx * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1)),
        hpx,
        is_full_res
    );
    let c_depth = textureLoad(gbuf_depth, full_px, 0).r;
    if (c_depth >= 50000.0) {
        textureStore(out_shadow, hpx, center);
        return;
    }

    let c_n = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    let c_inst = textureLoad(gbuf_instance, full_px, 0).r & 0x3FFFFFFFu;

    // Continuous penumbra-aware spatial kernel modulation (fixed integer step eliminates frame-to-frame step popping!)
    let eff_step = max(i32(round(rt_u.denoise_params.x)), 1);
    let world_hit = center.a * max(rt_u.params_a.w, 12.0);
    let penumbra_scale = clamp(world_hit * max(rt_u.sun_dir_tan.w * 18.0, 0.45) * 1.5, 0.35, 1.0);
    let pen_inv_sig2 = 1.0 / max(penumbra_scale * penumbra_scale * 28.0, 2.5);

    let depth_sigma = max(c_depth * clamp(rt_u.denoise_params.z, 0.01, 0.15), 0.05);
    let normal_pow = clamp(rt_u.denoise_params.w, 8.0, 64.0);
    // Variance-guided edge stopping (tightens when converged, widens when noisy)
    let std_v = sqrt(max(center.g, 0.0));
    let var_sigma = max(std_v * 2.2 + 0.08 / sqrt(max(center.b, 1.0)), 0.06);

    var sum_v = center.r * 0.25;
    var sum_var = center.g * (0.25 * 0.25);
    var sum_hit = center.a * 0.25;
    var sum_w = 0.25;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let npx = clamp(hpx + vec2<i32>(dx * eff_step, dy * eff_step), vec2<i32>(0), half_dims - vec2<i32>(1));
            let nfpx = select(
                clamp(npx * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1)),
                npx,
                is_full_res
            );
            let nd = textureLoad(gbuf_depth, nfpx, 0).r;
            if (nd >= 50000.0) {
                continue;
            }
            let nn = decode_octahedral_normal(textureLoad(gbuf_normal, nfpx, 0).xy);
            let ninst = textureLoad(gbuf_instance, nfpx, 0).r & 0x3FFFFFFFu;

            let s = textureLoad(raw_or_src_shadow, npx, 0);
            let dist2 = f32((dx * dx + dy * dy) * (eff_step * eff_step));
            let w_pen = exp(-dist2 * pen_inv_sig2);
            let w_k = atrous_weight(dx, dy) * w_pen;
            let d_diff = abs(nd - c_depth) / depth_sigma;
            let w_d = exp(-d_diff * d_diff);
            let w_n = pow(max(dot(c_n, nn), 0.0), normal_pow);
            let w_inst = select(0.08, 1.0, ninst == c_inst);
            let v_diff = abs(s.r - center.r) / var_sigma;
            let w_v = exp(-v_diff * v_diff);

            let w = w_k * w_d * w_n * w_inst * w_v;
            sum_v = sum_v + s.r * w;
            sum_var = sum_var + s.g * (w * w);
            sum_hit = sum_hit + s.a * w;
            sum_w = sum_w + w;
        }
    }

    let inv_w = 1.0 / max(sum_w, 1e-4);
    let out_v = clamp(sum_v * inv_w, 0.0, 1.0);
    let out_var = clamp(sum_var * inv_w * inv_w, 0.0, 1.0);
    let out_hit = clamp(sum_hit * inv_w, 0.0, 1.0);
    textureStore(out_shadow, hpx, vec4<f32>(out_v, out_var, center.b, out_hit));
}
