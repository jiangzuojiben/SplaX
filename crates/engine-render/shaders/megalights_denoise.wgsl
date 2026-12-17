// Prepended with `common/pbr_brdf.wgsl`.
// UE5 MegaLights Pass 4: Dual-Channel (Demodulated Diffuse + Specular) Half-Res Spatiotemporal Denoiser.
// - Entry 1 (`cs_megalights_temporal`):
//     Closest-depth 2x2 `gbuf_velocity` reprojection + Depth/Normal/InstanceID disocclusion check
//     + 3x3 luminance variance neighborhood clamping (roughness-adaptive for specular to prevent reflection ghosting!).
// - Entry 2 (`cs_megalights_atrous`):
//     2-pass edge-avoiding 3x3 À-Trous wavelet filter for Diffuse + Specular simultaneously.
//     Preserves crisp contact shadows & glossy reflections (tightens specular filter on low roughness).
// - Strictly 0 Storage Buffers, 9/16 Sampled Textures, 3/4 Storage Textures (100% WebGPU Core compliant).

struct MegaLightsUniform {
    dims: vec4<f32>,
    params_a: vec4<f32>,
    counts_flags: vec4<u32>,
    denoise_params: vec4<f32>,
    jitter_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ml_u: MegaLightsUniform;
@group(0) @binding(1) var src_diff: texture_2d<f32>;
@group(0) @binding(2) var src_spec: texture_2d<f32>;
@group(0) @binding(3) var prev_diff_hist: texture_2d<f32>;
@group(0) @binding(4) var prev_spec_hist: texture_2d<f32>;
@group(0) @binding(5) var prev_geom_tex: texture_2d<f32>;
@group(0) @binding(6) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(7) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(8) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(9) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(10) var out_diff: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var out_spec: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var out_geom: texture_storage_2d<rgba16float, write>;

const ML_QUADRANT_OFFSETS = array<vec2<i32>, 4>(
    vec2<i32>(0, 0),
    vec2<i32>(1, 1),
    vec2<i32>(1, 0),
    vec2<i32>(0, 1)
);

fn ml_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn ml_hash_inst_f16(inst_raw: u32) -> f32 {
    let id = inst_raw & 0x3FFFFFFFu;
    return f32(id & 1023u) * (1.0 / 1024.0);
}

fn ml_atrous_w(dx: i32, dy: i32) -> f32 {
    let adx = abs(dx);
    let ady = abs(dy);
    if (adx == 0 && ady == 0) { return 0.25; }
    if (adx == 0 || ady == 0) { return 0.125; }
    return 0.0625;
}

@compute @workgroup_size(8, 8, 1)
fn cs_megalights_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(ml_u.dims.x), i32(ml_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let full_dims = vec2<i32>(i32(ml_u.dims.z), i32(ml_u.dims.w));
    let is_full_res = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let flags = ml_u.counts_flags.w;
    let hist_valid = (flags & 2u) != 0u;
    let quad_phase = select(0u, (flags >> 4u) & 3u, hist_valid);
    let q_off = ML_QUADRANT_OFFSETS[quad_phase];
    let full_px = select(
        clamp(hpx * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1)),
        hpx,
        is_full_res
    );

    let cur_diff = textureLoad(src_diff, hpx, 0);
    let cur_spec = textureLoad(src_spec, hpx, 0);
    let cur_depth = textureLoad(gbuf_depth, full_px, 0).r;
    let cur_oct_n = textureLoad(gbuf_normal, full_px, 0).xy;
    let cur_n = decode_octahedral_normal(cur_oct_n);
    let cur_inst = textureLoad(gbuf_instance, full_px, 0).r & 0x3FFFFFFFu;
    let cur_inst_h = ml_hash_inst_f16(cur_inst);

    textureStore(out_geom, hpx, vec4<f32>(cur_depth, cur_oct_n.x, cur_oct_n.y, cur_inst_h));

    if (cur_depth >= 50000.0) {
        textureStore(out_diff, hpx, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_spec, hpx, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    // 3x3 spatial moments for anti-ghosting neighborhood clamping
    var dm1 = vec3<f32>(0.0);
    var dm2 = vec3<f32>(0.0);
    var sm1 = vec3<f32>(0.0);
    var sm2 = vec3<f32>(0.0);
    var w_sum = 0.0;
    let d_sig = max(cur_depth * 0.05, 0.08);

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let np = clamp(hpx + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
            let nfpx = clamp(np * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1));
            let nd = textureLoad(gbuf_depth, nfpx, 0).r;
            if (nd >= 50000.0) {
                continue;
            }
            let d_diff = abs(nd - cur_depth) / d_sig;
            let w = exp(-d_diff * d_diff);
            let sd = textureLoad(src_diff, np, 0).rgb;
            let ss = textureLoad(src_spec, np, 0).rgb;
            dm1 = dm1 + sd * w;
            dm2 = dm2 + (sd * sd) * w;
            sm1 = sm1 + ss * w;
            sm2 = sm2 + (ss * ss) * w;
            w_sum = w_sum + w;
        }
    }
    let inv_w = 1.0 / max(w_sum, 1e-4);
    let d_mean = dm1 * inv_w;
    let d_std = sqrt(max(dm2 * inv_w - d_mean * d_mean, vec3<f32>(0.0)));
    let s_mean = sm1 * inv_w;
    let s_std = sqrt(max(sm2 * inv_w - s_mean * s_mean, vec3<f32>(0.0)));

    if (!hist_valid) {
        textureStore(out_diff, hpx, vec4<f32>(cur_diff.rgb, 1.0));
        textureStore(out_spec, hpx, vec4<f32>(cur_spec.rgb, cur_spec.a));
        return;
    }

    // Exact velocity lookup (direct 1x at full-res, closest-depth 2x2 dilation at half-res)
    var best_vel = textureLoad(gbuf_velocity, full_px, 0).xy;
    if (!is_full_res) {
        var best_d = cur_depth;
        for (var dy = 0; dy < 2; dy = dy + 1) {
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let fp = clamp(hpx * 2 + vec2<i32>(dx, dy), vec2<i32>(0), full_dims - vec2<i32>(1));
                let dd = textureLoad(gbuf_depth, fp, 0).r;
                if (dd < best_d) {
                    best_d = dd;
                    best_vel = textureLoad(gbuf_velocity, fp, 0).xy;
                }
            }
        }
    }

    let full_dims_f = vec2<f32>(full_dims);
    // Exact full-res pixel reprojection (FIXED: subtract velocity + TAA/FSR2 Halton jitter delta!)
    let prev_full_px_f = (vec2<f32>(full_px) + vec2<f32>(0.5)) - best_vel * full_dims_f - ml_u.jitter_params.xy;
    if (prev_full_px_f.x < 0.0 || prev_full_px_f.x >= full_dims_f.x ||
        prev_full_px_f.y < 0.0 || prev_full_px_f.y >= full_dims_f.y) {
        textureStore(out_diff, hpx, vec4<f32>(cur_diff.rgb, 1.0));
        textureStore(out_spec, hpx, vec4<f32>(cur_spec.rgb, cur_spec.a));
        return;
    }

    // 2x2 bilateral history tap with Depth + Normal + InstanceID disocclusion check
    let fcoord = select(
        (prev_full_px_f - vec2<f32>(0.5) - vec2<f32>(q_off)) * 0.5,
        prev_full_px_f - vec2<f32>(0.5),
        is_full_res
    );
    let base = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));

    var hist_d = vec4<f32>(0.0);
    var hist_s = vec3<f32>(0.0);
    var hw_sum = 0.0;
    let jitter_active = ml_u.jitter_params.z > 0.5;
    let disocc_d_tol = max(cur_depth * select(0.06, 0.09, jitter_active), select(0.12, 0.16, jitter_active));
    let norm_thresh = select(0.85, 0.72, jitter_active);

    for (var dy = 0; dy < 2; dy = dy + 1) {
        let wy = select(1.0 - frac.y, frac.y, dy != 0);
        for (var dx = 0; dx < 2; dx = dx + 1) {
            let wx = select(1.0 - frac.x, frac.x, dx != 0);
            let hp = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
            let pg = textureLoad(prev_geom_tex, hp, 0);
            if (pg.r >= 50000.0 || abs(pg.r - cur_depth) > disocc_d_tol) {
                continue;
            }
            let pn = decode_octahedral_normal(pg.gb);
            if (dot(pn, cur_n) < norm_thresh) {
                continue;
            }
            let inst_ok = select(0.10, 1.0, abs(pg.a - cur_inst_h) < 0.0005);
            let w = wx * wy * inst_ok;
            hist_d = hist_d + textureLoad(prev_diff_hist, hp, 0) * w;
            hist_s = hist_s + textureLoad(prev_spec_hist, hp, 0).rgb * w;
            hw_sum = hw_sum + w;
        }
    }

    if (hw_sum < 0.05) {
        textureStore(out_diff, hpx, vec4<f32>(cur_diff.rgb, 1.0));
        textureStore(out_spec, hpx, vec4<f32>(cur_spec.rgb, cur_spec.a));
        return;
    }

    hist_d = hist_d / hw_sum;
    hist_s = hist_s / hw_sum;

    let new_len = min(hist_d.a + 1.0, 20.0);
    let min_alpha = clamp(ml_u.denoise_params.y, 0.04, 0.35);
    let alpha_d = max(1.0 / new_len, min_alpha);
    // Roughness-adaptive specular temporal weight: smooth mirrors respond fast (zero reflection lag!)
    let rough = clamp(cur_spec.a, 0.04, 1.0);
    let alpha_s = max(alpha_d, mix(0.45, min_alpha, smoothstep(0.05, 0.45, rough)));

    let clamp_g = mix(2.2, 1.35, clamp((new_len - 1.0) / 8.0, 0.0, 1.0));
    let d_lo = max(d_mean - d_std * clamp_g - vec3<f32>(0.02), vec3<f32>(0.0));
    let d_hi = d_mean + d_std * clamp_g + vec3<f32>(0.04);
    let clamped_d = clamp(hist_d.rgb, d_lo, d_hi);

    let s_lo = max(s_mean - s_std * clamp_g - vec3<f32>(0.02), vec3<f32>(0.0));
    let s_hi = s_mean + s_std * clamp_g + vec3<f32>(0.04);
    let clamped_s = clamp(hist_s, s_lo, s_hi);

    let out_d = mix(clamped_d, cur_diff.rgb, alpha_d);
    let out_s = mix(clamped_s, cur_spec.rgb, alpha_s);

    textureStore(out_diff, hpx, vec4<f32>(out_d, new_len));
    textureStore(out_spec, hpx, vec4<f32>(out_s, rough));
}

@compute @workgroup_size(8, 8, 1)
fn cs_megalights_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(ml_u.dims.x), i32(ml_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let full_dims = vec2<i32>(i32(ml_u.dims.z), i32(ml_u.dims.w));
    let is_full_res = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let flags = ml_u.counts_flags.w;
    let hist_valid = (flags & 2u) != 0u;
    let is_crisp = (flags & 4u) != 0u;
    let quad_phase = select(0u, (flags >> 4u) & 3u, hist_valid);
    let q_off = ML_QUADRANT_OFFSETS[quad_phase];

    let c_diff = textureLoad(src_diff, hpx, 0);
    let c_spec = textureLoad(src_spec, hpx, 0);

    if (is_crisp) {
        textureStore(out_diff, hpx, c_diff);
        textureStore(out_spec, hpx, c_spec);
        return;
    }

    let full_px = select(
        clamp(hpx * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1)),
        hpx,
        is_full_res
    );
    let c_depth = textureLoad(gbuf_depth, full_px, 0).r;
    if (c_depth >= 50000.0) {
        textureStore(out_diff, hpx, c_diff);
        textureStore(out_spec, hpx, c_spec);
        return;
    }

    let c_n = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    let c_inst = textureLoad(gbuf_instance, full_px, 0).r & 0x3FFFFFFFu;
    let step_i = max(i32(round(ml_u.denoise_params.x)), 1);
    let depth_sigma = max(c_depth * clamp(ml_u.denoise_params.z, 0.01, 0.15), 0.05);
    let normal_pow = clamp(ml_u.denoise_params.w, 8.0, 64.0);
    let c_rough = clamp(c_spec.a, 0.04, 1.0);
    let c_dlum = ml_luma(c_diff.rgb);
    let c_slum = ml_luma(c_spec.rgb);
    let d_lum_sig = max(c_dlum * 0.65 + 0.15, 0.12);
    let s_lum_sig = max(c_slum * 0.55 + 0.12, 0.10);
    // Sharp mirrors skip wide spatial specular blur to preserve razor-crisp reflections
    let spec_blur_scale = smoothstep(0.06, 0.30, c_rough);

    var sum_d = c_diff.rgb * 0.25;
    var sum_wd = 0.25;
    var sum_s = c_spec.rgb * 0.25;
    var sum_ws = 0.25;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let npx = clamp(hpx + vec2<i32>(dx * step_i, dy * step_i), vec2<i32>(0), half_dims - vec2<i32>(1));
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

            let w_k = ml_atrous_w(dx, dy);
            let d_diff = abs(nd - c_depth) / depth_sigma;
            let w_d = exp(-d_diff * d_diff);
            let w_n = pow(max(dot(c_n, nn), 0.0), normal_pow);
            let w_inst = select(0.08, 1.0, ninst == c_inst);
            let w_geom = w_k * w_d * w_n * w_inst;

            let ndiff = textureLoad(src_diff, npx, 0).rgb;
            let nspec = textureLoad(src_spec, npx, 0);

            let dl_diff = abs(ml_luma(ndiff) - c_dlum) / d_lum_sig;
            let wd = w_geom * exp(-dl_diff * dl_diff);
            sum_d = sum_d + ndiff * wd;
            sum_wd = sum_wd + wd;

            if (spec_blur_scale > 0.02) {
                let r_diff = abs(nspec.a - c_rough) / 0.15;
                let sl_diff = abs(ml_luma(nspec.rgb) - c_slum) / s_lum_sig;
                let ws = w_geom * spec_blur_scale * exp(-r_diff * r_diff - sl_diff * sl_diff);
                sum_s = sum_s + nspec.rgb * ws;
                sum_ws = sum_ws + ws;
            }
        }
    }

    textureStore(out_diff, hpx, vec4<f32>(sum_d / max(sum_wd, 1e-4), c_diff.a));
    textureStore(out_spec, hpx, vec4<f32>(sum_s / max(sum_ws, 1e-4), c_spec.a));
}
