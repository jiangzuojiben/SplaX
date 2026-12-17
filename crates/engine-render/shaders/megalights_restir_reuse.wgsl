// Prepended with `common/pbr_brdf.wgsl` + `common/light_eval.wgsl` + `common/ltc_area.wgsl`.
// P2: MegaLights ReSTIR DI Spatiotemporal Reservoir Reuse (Bitterli et al., SIGGRAPH 2020).
// - `cs_megalights_restir_temporal`: Velocity-reprojected temporal reservoir reuse (`M <= 20` cap)
//   with depth/normal disocclusion checks and exact target-PDF re-evaluation.
// - `cs_megalights_restir_spatial`: 1-pass 4-neighbor blue-noise disk spatial reservoir reuse
//   with depth/normal similarity checks, unbiased canonical MIS normalization, and direct slot-0
//   writeback into `light_samples` (leaving deterministic low-light pixels 100% untouched!).
// - Strictly 6/8 Storage Buffers, 6/16 Sampled Textures (100% WebGPU Core Limits::default() compliant).

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct GpuLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_type_flags: vec4<f32>,
    spot_params: vec4<f32>,
};

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>,
    gi_weights: vec4<f32>,
    gi_flags: vec4<u32>,
    cluster_dims: vec4<u32>,
    surfel_bounds: vec4<f32>,
    sky_sh: array<vec4<f32>, 7>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    debug_flags: vec4<u32>,
    debug_params: vec4<f32>,
    pcss_params: vec4<f32>,
    dir_cookie_right: vec4<f32>,
    dir_cookie_up: vec4<f32>,
    dir_cookie_offset: vec4<f32>,
    dir_shadow_depth_scale: vec4<f32>,
    surfel_cascades: array<vec4<f32>, 4>,
    surfel_prev_cascades: array<vec4<f32>, 4>,
    surfel_meta: vec4<u32>,
    rc_gi_params: vec4<f32>,
};

struct MegaLightsUniform {
    dims: vec4<f32>,
    params_a: vec4<f32>,
    counts_flags: vec4<u32>, // w bit12 = restir_di_enabled
    denoise_params: vec4<f32>,
    jitter_params: vec4<f32>,
};

struct LightSampleGpu {
    packed_meta: u32,
    ris_weight: f32,
    ray_dist: f32,
    hit_dist: f32,
    sample_pos: vec3<f32>,
    sample_uv_packed: u32,
};

// 48-byte ReSTIR DI reservoir per half-res pixel
struct DiReservoirGpu {
    sample_pos_dist: vec4<f32>, // [sample_pos.xyz, ray_dist]
    weights_pdf: vec4<f32>,     // [w_sum, W_weight, target_pdf, m_count]
    meta_uv: vec4<u32>,         // [packed_meta, sample_uv_packed, flags (bit0=stochastic_eligible), pad]
};

// 3 UBOs, 6/8 SB, 6/16 Tex
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<uniform> ml_u: MegaLightsUniform;
@group(0) @binding(3) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(4) var<storage, read> area_lights: array<GpuAreaLight>;
@group(0) @binding(5) var<storage, read> res_in_a: array<DiReservoirGpu>;
@group(0) @binding(6) var<storage, read> res_in_b: array<DiReservoirGpu>;
@group(0) @binding(7) var<storage, read_write> res_out: array<DiReservoirGpu>;
@group(0) @binding(8) var<storage, read_write> light_samples: array<LightSampleGpu>;
@group(0) @binding(9) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(10) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(11) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(12) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(13) var prev_geom: texture_2d<f32>;
@group(0) @binding(14) var blue_noise: texture_2d<f32>;

const RESTIR_MAX_M: f32 = 20.0;

fn rs_reconstruct_world(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let ndc_x = (uv.x * 2.0 - 1.0) - jit_ndc.x;
    let ndc_y = (1.0 - uv.y * 2.0) - jit_ndc.y;
    var view_p: vec3<f32>;
    if (is_ortho) {
        view_p = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -linear_depth);
    } else {
        view_p = vec3<f32>((ndc_x * 0.5 * vw / fx) * linear_depth, (ndc_y * 0.5 * vh / fy) * linear_depth, -linear_depth);
    }
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t = cam.view[3].xyz;
    return transpose(r) * (view_p - t);
}

fn rs_hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rs_rand01(seed: u32) -> f32 {
    return f32(rs_hash_u32(seed) & 0x00FFFFFFu) / 16777216.0;
}

// Re-evaluate exact perceptual target PDF `p_hat(light | world_pos, n)` matching `megalights_sample.wgsl`
fn rs_eval_target_pdf(packed_meta: u32, world_pos: vec3<f32>, n: vec3<f32>, needs_backface: bool) -> f32 {
    if ((packed_meta & (1u << 13u)) == 0u) {
        return 0.0;
    }
    let l_idx = packed_meta & 0xFFFu;
    let is_area = (packed_meta & (1u << 12u)) != 0u;
    if (is_area) {
        if (l_idx >= arrayLength(&area_lights)) {
            return 0.0;
        }
        let al = area_lights[l_idx];
        if (al.pos_inv_radius.w <= 0.0) {
            return 0.0;
        }
        let rep = eval_area_light_rep_point(al, world_pos);
        if (rep.window_atten * rep.barn_atten <= 1e-5) {
            return 0.0;
        }
        let packed = bitcast<u32>(al.normal_packed.w);
        let shape = packed & 0xFu;
        let hw = al.right_half_w.w;
        let hh = al.up_half_h.w;
        let tube_r = al.area_params.x;
        let eff_area = select(
            select(4.0 * hw * hh, PI * hw * hh, shape == AREA_SHAPE_DISK),
            4.0 * hw * tube_r + PI * tube_r * tube_r,
            shape == AREA_SHAPE_TUBE
        );
        let solid_est = clamp((eff_area * max(rep.facing, 0.08)) / max(rep.dist * rep.dist + eff_area * 0.25, 0.08), 0.0, 3.0);
        let nol_est = select(clamp(dot(n, rep.dir) + 0.20, 0.05, 1.0), 0.5, needs_backface);
        let lum = dot(al.color_intensity.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * rep.window_atten * solid_est * nol_est * PI;
        return log2(1.0 + max(lum, 0.0));
    }

    if (l_idx >= arrayLength(&lights)) {
        return 0.0;
    }
    let l = lights[l_idx];
    let inv_r = l.pos_inv_radius.w;
    if (inv_r <= 0.0) {
        return 0.0;
    }
    let to_l = l.pos_inv_radius.xyz - world_pos;
    let dist_sq = dot(to_l, to_l);
    if (dist_sq * inv_r * inv_r >= 1.0) {
        return 0.0;
    }
    let source_r = l.color_intensity.w;
    if (!needs_backface && dot(n, to_l) <= -source_r) {
        return 0.0;
    }
    let dist = sqrt(max(dist_sq, 1e-6));
    let l_dir = to_l / dist;
    let packed = bitcast<u32>(l.dir_type_flags.w);
    let kind = packed & 0xFu;
    var spot_atten = 1.0;
    if (kind == 1u) {
        let cos_theta = dot(-l_dir, l.dir_type_flags.xyz);
        let spot_t = clamp((cos_theta - l.spot_params.x) * l.spot_params.y, 0.0, 1.0);
        spot_atten = spot_t * spot_t;
        if (spot_atten <= 1e-5) {
            return 0.0;
        }
    }
    let atten = eval_local_light_attenuation(dist_sq, inv_r, source_r, l.spot_params.z, l.spot_params.w > 0.5) * spot_atten;
    if (atten <= 1e-5) {
        return 0.0;
    }
    let nol_est = select(clamp(dot(n, l_dir) + 0.15, 0.05, 1.0), 0.5, needs_backface);
    let lum = dot(l.color_intensity.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * atten * nol_est * PI;
    return log2(1.0 + max(lum, 0.0));
}

fn rs_empty_reservoir() -> DiReservoirGpu {
    return DiReservoirGpu(vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u));
}

@compute @workgroup_size(8, 8, 1)
fn cs_megalights_restir_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(ml_u.dims.x), i32(ml_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }
    let pix_idx = u32(hpx.y * half_dims.x + hpx.x);
    let cur_r = res_in_a[pix_idx];

    let flags = ml_u.counts_flags.w;
    let hist_valid = (flags & 2u) != 0u;
    let restir_on = (flags & (1u << 12u)) != 0u;
    if (!restir_on || !hist_valid || (cur_r.meta_uv.z & 1u) == 0u) {
        res_out[pix_idx] = cur_r;
        return;
    }

    let full_dims = vec2<i32>(i32(ml_u.dims.z), i32(ml_u.dims.w));
    let is_full = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let full_px = select(clamp(hpx * 2, vec2<i32>(0), full_dims - vec2<i32>(1)), hpx, is_full);
    let depth = textureLoad(gbuf_depth, full_px, 0).r;
    if (depth >= 50000.0) {
        res_out[pix_idx] = rs_empty_reservoir();
        return;
    }

    let full_dims_f = vec2<f32>(full_dims);
    let vel = textureLoad(gbuf_velocity, full_px, 0).xy;
    let prev_fpx = (vec2<f32>(full_px) + vec2<f32>(0.5)) - vel * full_dims_f - ml_u.jitter_params.xy;
    if (prev_fpx.x < 0.0 || prev_fpx.x >= full_dims_f.x || prev_fpx.y < 0.0 || prev_fpx.y >= full_dims_f.y) {
        res_out[pix_idx] = cur_r;
        return;
    }
    let prev_hcoord = select((prev_fpx - vec2<f32>(0.5)) * 0.5, prev_fpx - vec2<f32>(0.5), is_full);
    let ppx = clamp(vec2<i32>(round(prev_hcoord)), vec2<i32>(0), half_dims - vec2<i32>(1));
    let prev_idx = u32(ppx.y * half_dims.x + ppx.x);
    let prev_r = res_in_b[prev_idx];
    if ((prev_r.meta_uv.z & 1u) == 0u || prev_r.weights_pdf.w <= 0.0) {
        res_out[pix_idx] = cur_r;
        return;
    }

    // Disocclusion check against previous half-res geometric buffer
    let pg = textureLoad(prev_geom, ppx, 0);
    let n_cur = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    let n_prev = decode_octahedral_normal(pg.yz);
    let d_rel = abs(depth - pg.x) / max(depth, 0.25);
    if (pg.x >= 50000.0 || d_rel > 0.08 || dot(n_cur, n_prev) < 0.85) {
        res_out[pix_idx] = cur_r;
        return;
    }

    let pbr_u = textureLoad(gbuf_pbr, full_px, 0);
    let shading_model = pbr_u.a & 0xFu;
    let needs_backface = (shading_model == SHADING_SUBSURFACE) || (shading_model == SHADING_TWOSIDED_FOLIAGE);
    let px_uv = (vec2<f32>(full_px) + vec2<f32>(0.5)) / full_dims_f;
    let world_pos = rs_reconstruct_world(px_uv, depth);

    let p_hat_prev = rs_eval_target_pdf(prev_r.meta_uv.x, world_pos, n_cur, needs_backface);
    if (p_hat_prev <= 1e-6) {
        res_out[pix_idx] = cur_r;
        return;
    }

    // Combine current candidate + clamped previous temporal reservoir (`M <= RESTIR_MAX_M`)
    let cur_m = max(cur_r.weights_pdf.w, 1.0);
    let prev_m = min(prev_r.weights_pdf.w, RESTIR_MAX_M);
    let w_cur = max(cur_r.weights_pdf.z * cur_r.weights_pdf.y * cur_m, 0.0);
    let w_prev = max(p_hat_prev * prev_r.weights_pdf.y * prev_m, 0.0);
    let w_sum = w_cur + w_prev;
    let total_m = min(cur_m + prev_m, RESTIR_MAX_M + 1.0);

    let seed = pix_idx ^ (ml_u.counts_flags.y * 0x9E3779B9u) ^ 0xA3C59AC3u;
    var out_r = cur_r;
    if (w_sum > 1e-7) {
        if (rs_rand01(seed) * w_sum < w_prev) {
            out_r.sample_pos_dist = vec4<f32>(
                prev_r.sample_pos_dist.xyz,
                length(prev_r.sample_pos_dist.xyz - world_pos)
            );
            out_r.meta_uv = prev_r.meta_uv;
            out_r.weights_pdf.z = p_hat_prev;
        }
        let sel_p = max(out_r.weights_pdf.z, 1e-6);
        out_r.weights_pdf.x = w_sum;
        out_r.weights_pdf.y = min(w_sum / (sel_p * total_m), 64.0);
        out_r.weights_pdf.w = min(total_m, RESTIR_MAX_M);
    }
    res_out[pix_idx] = out_r;
}

@compute @workgroup_size(8, 8, 1)
fn cs_megalights_restir_spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(ml_u.dims.x), i32(ml_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }
    let pix_idx = u32(hpx.y * half_dims.x + hpx.x);
    let center_r = res_in_a[pix_idx];

    let flags = ml_u.counts_flags.w;
    let restir_on = (flags & (1u << 12u)) != 0u;
    if (!restir_on || (center_r.meta_uv.z & 1u) == 0u) {
        res_out[pix_idx] = center_r;
        return;
    }

    let full_dims = vec2<i32>(i32(ml_u.dims.z), i32(ml_u.dims.w));
    let full_dims_f = vec2<f32>(full_dims);
    let is_full = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let full_px = select(clamp(hpx * 2, vec2<i32>(0), full_dims - vec2<i32>(1)), hpx, is_full);
    let depth = textureLoad(gbuf_depth, full_px, 0).r;
    if (depth >= 50000.0) {
        res_out[pix_idx] = rs_empty_reservoir();
        return;
    }

    let n_c = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    let pbr_u = textureLoad(gbuf_pbr, full_px, 0);
    let shading_model = pbr_u.a & 0xFu;
    let needs_backface = (shading_model == SHADING_SUBSURFACE) || (shading_model == SHADING_TWOSIDED_FOLIAGE);
    let px_uv = (vec2<f32>(full_px) + vec2<f32>(0.5)) / full_dims_f;
    let world_pos = rs_reconstruct_world(px_uv, depth);

    var comb_pos = center_r.sample_pos_dist.xyz;
    var comb_meta = center_r.meta_uv;
    var comb_p = max(center_r.weights_pdf.z, 0.0);
    let center_m = max(center_r.weights_pdf.w, 1.0);
    var w_sum = max(comb_p * center_r.weights_pdf.y * center_m, 0.0);
    var m_sum = center_m;

    // 4-neighbor blue-noise rotated disk spatial search (radius = 10 half-res px)
    let bn = textureLoad(blue_noise, hpx & vec2<i32>(63), 0).r;
    let base_ang = (bn + fract(f32(ml_u.counts_flags.y) * 0.754877666)) * 6.283185307;
    let seed_base = pix_idx ^ (ml_u.counts_flags.y * 0x85EBCA6Bu);
    var valid_nb_idx: array<u32, 4>;
    var valid_nb_m: array<f32, 4>;
    var valid_nb_cnt = 0u;

    for (var i = 0u; i < 4u; i = i + 1u) {
        let ang = base_ang + f32(i) * 1.5707963;
        let rad = mix(3.5, 10.5, rs_rand01(seed_base + i * 17u));
        let off = vec2<i32>(i32(round(cos(ang) * rad)), i32(round(sin(ang) * rad)));
        let npx = clamp(hpx + off, vec2<i32>(0), half_dims - vec2<i32>(1));
        if (all(npx == hpx)) {
            continue;
        }
        let n_full = select(clamp(npx * 2, vec2<i32>(0), full_dims - vec2<i32>(1)), npx, is_full);
        let nd = textureLoad(gbuf_depth, n_full, 0).r;
        if (nd >= 50000.0 || abs(depth - nd) / max(depth, 0.25) > 0.08) {
            continue;
        }
        let nn = decode_octahedral_normal(textureLoad(gbuf_normal, n_full, 0).xy);
        if (dot(n_c, nn) < 0.85) {
            continue;
        }
        let n_idx = u32(npx.y * half_dims.x + npx.x);
        let nr = res_in_a[n_idx];
        if ((nr.meta_uv.z & 1u) == 0u || nr.weights_pdf.w <= 0.0) {
            continue;
        }
        let nm = min(nr.weights_pdf.w, RESTIR_MAX_M);
        let np_at_c = rs_eval_target_pdf(nr.meta_uv.x, world_pos, n_c, needs_backface);
        if (np_at_c <= 1e-6) {
            continue;
        }
        let wn = max(np_at_c * nr.weights_pdf.y * nm, 0.0);
        w_sum = w_sum + wn;
        m_sum = m_sum + nm;
        if (w_sum > 1e-7 && rs_rand01(seed_base + i * 97u + 31u) * w_sum < wn) {
            comb_pos = nr.sample_pos_dist.xyz;
            comb_meta = nr.meta_uv;
            comb_p = np_at_c;
        }
        valid_nb_idx[valid_nb_cnt] = n_idx;
        valid_nb_m[valid_nb_cnt] = nm;
        valid_nb_cnt = valid_nb_cnt + 1u;
    }

    // Unbiased visibility-free MIS denominator Z: sum M_j of neighbors that could have generated the chosen light
    var z_denom = center_m;
    for (var j = 0u; j < valid_nb_cnt; j = j + 1u) {
        let nb_idx = valid_nb_idx[j];
        let nb_x = i32(nb_idx % u32(half_dims.x));
        let nb_y = i32(nb_idx / u32(half_dims.x));
        let nb_full = select(clamp(vec2<i32>(nb_x, nb_y) * 2, vec2<i32>(0), full_dims - vec2<i32>(1)), vec2<i32>(nb_x, nb_y), is_full);
        let nb_d = textureLoad(gbuf_depth, nb_full, 0).r;
        let nb_n = decode_octahedral_normal(textureLoad(gbuf_normal, nb_full, 0).xy);
        let nb_uv = (vec2<f32>(nb_full) + vec2<f32>(0.5)) / full_dims_f;
        let nb_wp = rs_reconstruct_world(nb_uv, nb_d);
        if (rs_eval_target_pdf(comb_meta.x, nb_wp, nb_n, needs_backface) > 1e-6) {
            z_denom = z_denom + valid_nb_m[j];
        }
    }

    var final_w = 0.0;
    if (comb_p > 1e-6 && z_denom > 0.0) {
        final_w = min(w_sum / (comb_p * z_denom), 64.0);
    }
    let ray_dist = length(comb_pos - world_pos);
    let out_r = DiReservoirGpu(
        vec4<f32>(comb_pos, ray_dist),
        vec4<f32>(w_sum, final_w, comb_p, min(center_m, RESTIR_MAX_M)),
        comb_meta
    );
    res_out[pix_idx] = out_r;

    // Upgrade slot 0 of `light_samples` with the unbiased ReSTIR DI sample (normalized by 1/k_spp)!
    let k_spp = clamp(ml_u.counts_flags.x, 1u, 8u);
    let out_base = pix_idx * k_spp;
    if (final_w > 0.0 && (comb_meta.x & (1u << 13u)) != 0u) {
        light_samples[out_base] = LightSampleGpu(
            comb_meta.x,
            final_w / f32(k_spp),
            ray_dist,
            0.0,
            comb_pos,
            comb_meta.y
        );
    }
}
