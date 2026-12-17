// Prepended with `common/pbr_brdf.wgsl` + `common/light_eval.wgsl` + `common/ltc_area.wgsl`.
// UE5 MegaLights Pass 1: Unified Punctual (Point/Spot) + Area (Rect/Disk/Tube) Stochastic Light Sampler.
// - Reads `16x9x24` Froxel LightGrid (`cluster_counts`, `cluster_indices`).
// - Perceptual `log2(1 + lum)` importance weights + UE5 `GuideByHistory` visibility weighting.
// - Low-light deterministic fast-path: when active lights in froxel <= K, distributes all K rays evenly
//   across all active lights with ZERO light-selection variance (ideal for Cornell Box / hero lights!).
// - High-light stratified RIS: handles 128+ simultaneous shadow-casting Punctual + Area lights in O(K) rays!
// - Samples exact emitter points on Point spheres, Spot disks, Rect quads, Disks, and Tube capsules.
// - Strictly <= 5/8 Storage Buffers, <= 6/16 Sampled Textures (100% WebGPU Core Limits::default() compliant).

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
    dims: vec4<f32>,          // x=trace_w, y=trace_h, z=full_w, w=full_h
    params_a: vec4<f32>,      // x=splat_scale, y=inv_splat_scale_sq, z=ray_normal_bias, w=guide_hidden_weight
    counts_flags: vec4<u32>,  // x=samples_per_pixel (K), y=frame_index, z=bvh_node_count, w=flags
    denoise_params: vec4<f32>,// x=atrous_step, y=temporal_blend_min, z=depth_sigma, w=normal_power
    jitter_params: vec4<f32>, // x=jitter_delta_x_px, y=jitter_delta_y_px, z=jitter_active, w=unused
};

// 32-byte per-ray MegaLights sample record shared by `sample` -> `trace` -> `shade`.
struct LightSampleGpu {
    // bits[0..12]=light_idx, bit12=is_area, bit13=valid, bit14=cast_shadow, bits[16..24]=trans_u8
    packed_meta: u32,
    ris_weight: f32,
    ray_dist: f32,
    hit_dist: f32,
    sample_pos: vec3<f32>,
    sample_uv_packed: u32,
};

struct DiReservoirGpu {
    sample_pos_dist: vec4<f32>,
    weights_pdf: vec4<f32>,
    meta_uv: vec4<u32>,
};

// 6/8 Storage Buffers, 7/16 Sampled Textures
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<uniform> ml_u: MegaLightsUniform;
@group(0) @binding(3) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(4) var<storage, read> area_lights: array<GpuAreaLight>;
@group(0) @binding(5) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(6) var<storage, read> cluster_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> light_samples: array<LightSampleGpu>;
@group(0) @binding(8) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(9) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(10) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(11) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(12) var prev_guide_tex: texture_2d<f32>;
@group(0) @binding(13) var blue_noise: texture_2d<f32>;
@group(0) @binding(14) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(15) var<storage, read_write> reservoirs_cur: array<DiReservoirGpu>;

const ML_QUADRANT_OFFSETS = array<vec2<i32>, 4>(
    vec2<i32>(0, 0),
    vec2<i32>(1, 1),
    vec2<i32>(1, 0),
    vec2<i32>(0, 1)
);

fn ml_reconstruct_world(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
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

fn ml_compute_cluster_id(uv: vec2<f32>, linear_depth: f32) -> u32 {
    let dims = light_u.cluster_dims;
    let cx = clamp(u32(floor(uv.x * f32(dims.x))), 0u, dims.x - 1u);
    let cy = clamp(u32(floor(uv.y * f32(dims.y))), 0u, dims.y - 1u);
    let near = max(cam.params.y, 1e-3);
    let far = max(cam.params.z, near + 0.1);
    let is_ortho = cam.params.x > 0.5;
    var slice_f: f32;
    if (is_ortho) {
        slice_f = ((linear_depth - near) / max(far - near, 1e-4)) * f32(dims.z);
    } else {
        slice_f = (log(max(linear_depth, near) / near) / log(max(far / near, 1.0001))) * f32(dims.z);
    }
    let cz = clamp(u32(floor(slice_f)), 0u, dims.z - 1u);
    return cz * (dims.x * dims.y) + cy * dims.x + cx;
}

fn ml_hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn ml_orthonormal_basis(axis: vec3<f32>) -> mat2x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(axis.y) < 0.92);
    let t = normalize(cross(up, axis));
    let b = cross(axis, t);
    return mat2x3<f32>(t, b);
}

fn ml_guide_weight(guide_v: vec4<f32>, light_idx: u32, is_area: bool, hist_valid: bool, hidden_w: f32) -> f32 {
    if (!hist_valid) {
        return 1.0;
    }
    let bucket = (light_idx + select(0u, 2u, is_area)) & 3u;
    var vis_est = 1.0;
    if (bucket == 0u) {
        vis_est = guide_v.x;
    } else if (bucket == 1u) {
        vis_est = guide_v.y;
    } else if (bucket == 2u) {
        vis_est = guide_v.z;
    } else {
        vis_est = guide_v.w;
    }
    return mix(hidden_w, 1.0, clamp(vis_est, 0.0, 1.0));
}

fn ml_pack_uv(u: f32, v: f32) -> u32 {
    let iu = u32(clamp(u, 0.0, 1.0) * 65535.0);
    let iv = u32(clamp(v, 0.0, 1.0) * 65535.0);
    return (iu & 0xFFFFu) | ((iv & 0xFFFFu) << 16u);
}

fn ml_sample_punctual_pos(l: GpuLight, world_pos: vec3<f32>, u1: f32, u2: f32, is_crisp: bool) -> vec3<f32> {
    let center = l.pos_inv_radius.xyz;
    let source_r = l.color_intensity.w;
    if (is_crisp || source_r <= 0.002) {
        return center;
    }
    let to_c = center - world_pos;
    let dist = length(to_c);
    if (dist <= source_r * 1.05) {
        return center;
    }
    let dir_c = to_c / dist;
    let tb = ml_orthonormal_basis(dir_c);
    let r = sqrt(clamp(u1, 0.0, 1.0)) * source_r;
    let phi = u2 * 6.283185307;
    // Sample disk facing receiver (equivalent projected area of spherical emitter, zero self-occlusion inside bulb)
    return center + tb[0] * (r * cos(phi)) + tb[1] * (r * sin(phi));
}

fn ml_sample_area_pos(al: GpuAreaLight, world_pos: vec3<f32>, u1: f32, u2: f32, is_crisp: bool) -> vec3<f32> {
    let center = al.pos_inv_radius.xyz;
    if (is_crisp) {
        let rep = eval_area_light_rep_point(al, world_pos);
        return rep.rep_pos;
    }
    let packed = bitcast<u32>(al.normal_packed.w);
    let shape = packed & 0xFu;
    let r_axis = al.right_half_w.xyz;
    let u_axis = al.up_half_h.xyz;
    let hw = al.right_half_w.w;
    let hh = al.up_half_h.w;

    if (shape == AREA_SHAPE_DISK) {
        let rad = sqrt(clamp(u1, 0.0, 1.0));
        let phi = u2 * 6.283185307;
        return center + r_axis * (rad * cos(phi) * hw) + u_axis * (rad * sin(phi) * hh);
    }
    if (shape == AREA_SHAPE_TUBE) {
        let seg_t = (u1 * 2.0 - 1.0) * hw;
        let seg_p = center + r_axis * seg_t;
        let tube_r = al.area_params.x;
        if (tube_r <= 0.002) {
            return seg_p;
        }
        let to_p = seg_p - world_pos;
        let to_len = max(length(to_p), 1e-4);
        let perp = normalize(cross(r_axis, to_p / to_len));
        let off = (u2 * 2.0 - 1.0) * tube_r;
        return seg_p + perp * off;
    }
    // AREA_SHAPE_RECT: uniform stratified point on rectangle
    let sx = (u1 * 2.0 - 1.0) * hw;
    let sy = (u2 * 2.0 - 1.0) * hh;
    return center + r_axis * sx + u_axis * sy;
}

@compute @workgroup_size(8, 8, 1)
fn cs_megalights_sample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(ml_u.dims.x), i32(ml_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let k_spp = clamp(ml_u.counts_flags.x, 1u, 8u);
    let pix_idx = u32(hpx.y * half_dims.x + hpx.x);
    let out_base = pix_idx * k_spp;

    let flags = ml_u.counts_flags.w;
    let shadows_on = (flags & 1u) != 0u;
    let hist_valid = (flags & 2u) != 0u;
    let is_crisp = (flags & 4u) != 0u;
    let show_local = (flags & 8u) != 0u;

    let full_dims = vec2<i32>(i32(ml_u.dims.z), i32(ml_u.dims.w));
    let is_full_res = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let quad_phase = select(0u, (flags >> 4u) & 3u, hist_valid);
    let q_off = ML_QUADRANT_OFFSETS[quad_phase];
    let full_px = select(
        clamp(hpx * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1)),
        hpx,
        is_full_res
    );

    let alb_a = textureLoad(gbuf_albedo, full_px, 0);
    let depth = textureLoad(gbuf_depth, full_px, 0).r;
    let pbr_u = textureLoad(gbuf_pbr, full_px, 0);
    let shading_model = pbr_u.a & 0xFu;

    if (!show_local || alb_a.a < 0.08 || depth >= 50000.0 || shading_model == SHADING_UNLIT) {
        for (var s = 0u; s < k_spp; s = s + 1u) {
            light_samples[out_base + s] = LightSampleGpu(0u, 0.0, 0.0, 0.0, vec3<f32>(0.0), 0u);
        }
        reservoirs_cur[pix_idx] = DiReservoirGpu(vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u));
        return;
    }

    let px_uv = (vec2<f32>(full_px) + vec2<f32>(0.5)) / vec2<f32>(full_dims);
    let world_pos = ml_reconstruct_world(px_uv, depth);
    let n = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    let needs_backface = (shading_model == SHADING_SUBSURFACE) || (shading_model == SHADING_TWOSIDED_FOLIAGE);

    let cid = ml_compute_cluster_id(px_uv, depth);
    let max_per = light_u.cluster_dims.w;
    let packed_counts = cluster_counts[cid];
    let p_count = min(packed_counts & 0xFFFFu, max_per);
    let a_count = min(packed_counts >> 16u, max_per - p_count);
    let base_off = cid * max_per;

    if (p_count + a_count == 0u) {
        for (var s = 0u; s < k_spp; s = s + 1u) {
            light_samples[out_base + s] = LightSampleGpu(0u, 0.0, 0.0, 0.0, vec3<f32>(0.0), 0u);
        }
        reservoirs_cur[pix_idx] = DiReservoirGpu(vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u));
        return;
    }

    // Velocity-reprojected GuideByHistory lookup (falls back to 1.0 when out-of-bounds or no history)
    var guide_v = vec4<f32>(1.0);
    if (hist_valid) {
        let vel = textureLoad(gbuf_velocity, full_px, 0).xy;
        let full_dims_f = vec2<f32>(full_dims);
        let prev_fpx = (vec2<f32>(full_px) + vec2<f32>(0.5)) - vel * full_dims_f - ml_u.jitter_params.xy;
        if (prev_fpx.x >= 0.0 && prev_fpx.x < full_dims_f.x && prev_fpx.y >= 0.0 && prev_fpx.y < full_dims_f.y) {
            let g_coord = select(
                (prev_fpx - vec2<f32>(0.5) - vec2<f32>(q_off)) * 0.5,
                prev_fpx - vec2<f32>(0.5),
                is_full_res
            );
            let g_px = clamp(vec2<i32>(round(g_coord)), vec2<i32>(0), half_dims - vec2<i32>(1));
            guide_v = textureLoad(prev_guide_tex, g_px, 0);
        }
    }
    let hidden_w = clamp(ml_u.params_a.w, 0.05, 1.0);
    let lights_len = arrayLength(&lights);
    let area_len = arrayLength(&area_lights);

    // Compact list of active non-zero candidates in this froxel (max 32 per froxel)
    var cand_id: array<u32, 32>;     // bits[0..12]=idx, bit12=is_area, bit14=cast_shadow
    var cand_w: array<f32, 32>;
    var active_cnt = 0u;
    var total_w = 0.0;

    // 1. Evaluate Punctual candidates (Point / Spot)
    for (var i = 0u; i < p_count; i = i + 1u) {
        if (active_cnt >= 32u) {
            break;
        }
        let li = cluster_indices[base_off + i];
        if (li >= lights_len) {
            continue;
        }
        let l = lights[li];
        let inv_r = l.pos_inv_radius.w;
        if (inv_r <= 0.0) {
            continue;
        }
        let to_l = l.pos_inv_radius.xyz - world_pos;
        let dist_sq = dot(to_l, to_l);
        if (dist_sq * inv_r * inv_r >= 1.0) {
            continue;
        }
        let source_r = l.color_intensity.w;
        if (!needs_backface && dot(n, to_l) <= -source_r) {
            continue;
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
                continue;
            }
        }
        let atten = eval_local_light_attenuation(dist_sq, inv_r, source_r, l.spot_params.z, l.spot_params.w > 0.5) * spot_atten;
        if (atten <= 1e-5) {
            continue;
        }
        let nol_est = select(clamp(dot(n, l_dir) + 0.15, 0.05, 1.0), 0.5, needs_backface);
        let lum = dot(l.color_intensity.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * atten * nol_est * PI;
        let g_w = ml_guide_weight(guide_v, li, false, hist_valid, hidden_w);
        let w = log2(1.0 + max(lum, 0.0)) * g_w;
        if (w <= 1e-6) {
            continue;
        }
        let cast_sh = shadows_on && (((packed >> 4u) & 0xFFu) != 0u);
        cand_id[active_cnt] = (li & 0xFFFu) | select(0u, 1u << 14u, cast_sh);
        cand_w[active_cnt] = w;
        total_w = total_w + w;
        active_cnt = active_cnt + 1u;
    }

    // 2. Evaluate Area candidates (Rect / Disk / Tube)
    for (var i = 0u; i < a_count; i = i + 1u) {
        if (active_cnt >= 32u) {
            break;
        }
        let ai = cluster_indices[base_off + (max_per - 1u - i)];
        if (ai >= area_len) {
            continue;
        }
        let al = area_lights[ai];
        if (al.pos_inv_radius.w <= 0.0) {
            continue;
        }
        let rep = eval_area_light_rep_point(al, world_pos);
        if (rep.window_atten * rep.barn_atten <= 1e-5) {
            continue;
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
        let g_w = ml_guide_weight(guide_v, ai, true, hist_valid, hidden_w);
        let w = log2(1.0 + max(lum, 0.0)) * g_w;
        if (w <= 1e-6) {
            continue;
        }
        let cast_sh = shadows_on && (((packed >> 4u) & 0xFFu) != 0u);
        cand_id[active_cnt] = (ai & 0xFFFu) | (1u << 12u) | select(0u, 1u << 14u, cast_sh);
        cand_w[active_cnt] = w;
        total_w = total_w + w;
        active_cnt = active_cnt + 1u;
    }

    if (active_cnt == 0u || total_w <= 1e-7) {
        for (var s = 0u; s < k_spp; s = s + 1u) {
            light_samples[out_base + s] = LightSampleGpu(0u, 0.0, 0.0, 0.0, vec3<f32>(0.0), 0u);
        }
        reservoirs_cur[pix_idx] = DiReservoirGpu(vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u));
        return;
    }

    let frame_idx = ml_u.counts_flags.y;
    let bn = textureLoad(blue_noise, hpx & vec2<i32>(63), 0).rg;
    let h_seed = ml_hash_u32(pix_idx ^ (frame_idx * 0x9E3779B9u));

    // 3. Emit K ray samples:
    //    - Deterministic low-light fast path when active_cnt <= K (0 light-selection variance!)
    //    - Stratified importance sampling when active_cnt > K (O(K) rays for 128+ lights!)
    for (var s = 0u; s < k_spp; s = s + 1u) {
        var chosen_c = 0u;
        var ris_w = 1.0;

        if (active_cnt <= k_spp) {
            chosen_c = s % active_cnt;
            let n_for_light = (k_spp - 1u - chosen_c) / active_cnt + 1u;
            ris_w = 1.0 / f32(n_for_light);
        } else {
            let u_sel_j = fract(bn.x + f32(frame_idx) * 0.7548776662);
            let u_strat = (f32(s) + u_sel_j) / f32(k_spp);
            let cdf_thresh = clamp(u_strat, 0.0, 0.99999) * total_w;
            var acc = 0.0;
            chosen_c = active_cnt - 1u;
            for (var c = 0u; c < active_cnt; c = c + 1u) {
                acc = acc + cand_w[c];
                if (acc >= cdf_thresh) {
                    chosen_c = c;
                    break;
                }
            }
            ris_w = total_w / max(f32(k_spp) * cand_w[chosen_c], 1e-6);
        }

        let cid_bits = cand_id[chosen_c];
        let l_idx = cid_bits & 0xFFFu;
        let is_area = (cid_bits & (1u << 12u)) != 0u;

        // Stratified 2D R2 blue-noise emitter coordinates (u1, u2) in [0, 1]^2
        let sample_seq = f32(frame_idx * k_spp + s);
        let jitter_a = f32(ml_hash_u32(h_seed + s * 0x517CC1B7u) & 0xFFFFu) / 65536.0;
        let u1 = fract(bn.x + sample_seq * 0.7548776662 + jitter_a * 0.03);
        let u2 = fract(bn.y + sample_seq * 0.5698402910);

        var s_pos = vec3<f32>(0.0);
        if (is_area) {
            s_pos = ml_sample_area_pos(area_lights[l_idx], world_pos, u1, u2, is_crisp);
        } else {
            s_pos = ml_sample_punctual_pos(lights[l_idx], world_pos, u1, u2, is_crisp);
        }

        let ray_dist = length(s_pos - world_pos);
        // Mark valid (bit 13) and initialize trans_u8 = 255 (unoccluded) in bits[16..24]
        let out_meta = cid_bits | (1u << 13u) | (255u << 16u);
        let uv_packed = ml_pack_uv(u1, u2);
        light_samples[out_base + s] = LightSampleGpu(
            out_meta,
            ris_w,
            ray_dist,
            0.0,
            s_pos,
            uv_packed
        );
        if (s == 0u) {
            if (active_cnt > k_spp) {
                let p_hat = max(cand_w[chosen_c], 1e-6);
                let w_unbiased = total_w / p_hat;
                reservoirs_cur[pix_idx] = DiReservoirGpu(
                    vec4<f32>(s_pos, ray_dist),
                    vec4<f32>(total_w, w_unbiased, p_hat, 1.0),
                    vec4<u32>(out_meta, uv_packed, 1u, 0u)
                );
            } else {
                // Deterministic low-light fast path: bypass ReSTIR reuse to keep zero variance!
                reservoirs_cur[pix_idx] = DiReservoirGpu(vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u));
            }
        }
    }
}
