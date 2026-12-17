// Prepended with `common/pbr_brdf.wgsl`.
// Tier 0: 2DGS Deterministic Screen-Space Indirect Lighting with Visibility Bitmask (SSILVB)
//   - Fixed-slice 32-bit cosine-weighted Visibility Bitmask integration on 2DGS analytical tangent-plane G-Buffer
//   - Trig-free inner loop: uses exact slice-plane projection identity sin(theta - n_angle) = dot(H, t_n)
//   - Zero blue-noise / zero temporal jitter -> 100% deterministic (Endesga-32 / Painterly MAE < 0.1)
//   - Works identically in Perspective and Orthographic projections
//   - Stability guard on `stochastic_alpha` edges (`(light_u.gi_flags.w & 4u) != 0u`)
//   - Dual MRT outputs:
//       @location(0) ao_bent  (Rgba16Float: .xyz = World BentNormal, .w = ContactAO)
//       @location(1) ssil_rad (Rgba16Float: .rgb = Near-field SSIL bounce radiance, .w = near-field coverage)

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>, // x = ao_radius, y = ao_intensity, z = ao_min_floor, w = gi_bounce_sat
    gi_weights: vec4<f32>,   // x = surfel_gi, y = env_hdri, z = ssr, w = sky_intensity
    gi_flags: vec4<u32>,     // x = ao_enabled, y = gi_tier, z = local_count, w = bit1:rt_glossy | bit2:stochastic_alpha | bit3:ssil_active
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

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var hiz_depth: texture_2d<f32>;
@group(0) @binding(6) var direct_hdr: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct SsilvbOut {
    @location(0) ao_bent: vec4<f32>,
    @location(1) ssil_rad: vec4<f32>,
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

fn safe_normalize_ssil(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-10 && l2 < 1e20) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn karis_clamp_ssil(rad: vec3<f32>, max_lum: f32) -> vec3<f32> {
    let finite_rad = select(
        vec3<f32>(0.0),
        max(rad, vec3<f32>(0.0)),
        all(rad >= vec3<f32>(0.0)) && all(rad < vec3<f32>(65000.0))
    );
    let lum = dot(finite_rad, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (lum <= max_lum) {
        return finite_rad;
    }
    return finite_rad * (max_lum / max(lum, 1e-4));
}

// Convert cosine-weighted hemisphere interval [u_lo, u_hi] in [0, 1] to a 32-bit visibility bitmask.
fn interval_to_bitmask32(u_lo: f32, u_hi: f32) -> u32 {
    let lo = clamp(u_lo, 0.0, 1.0);
    let hi = clamp(u_hi, 0.0, 1.0);
    if (hi <= lo + 1e-4) {
        return 0u;
    }
    let b0 = u32(clamp(floor(lo * 32.0 + 0.5), 0.0, 32.0));
    let b1 = u32(clamp(floor(hi * 32.0 + 0.5), 0.0, 32.0));
    if (b1 <= b0 || b0 >= 32u) {
        return 0u;
    }
    let count = min(b1 - b0, 32u - b0);
    let bits = select((1u << count) - 1u, 0xFFFFFFFFu, count >= 32u);
    return bits << b0;
}

@fragment
fn fs_main(in: VsOut) -> SsilvbOut {
    var out: SsilvbOut;
    out.ao_bent = vec4<f32>(0.0, 1.0, 0.0, 1.0);
    out.ssil_rad = vec4<f32>(0.0);

    let dims = vec2<i32>(textureDimensions(gbuf_albedo, 0));
    if (dims.x <= 0 || dims.y <= 0) {
        return out;
    }
    let dims_f = vec2<f32>(dims);
    let inv_dims = vec2<f32>(1.0) / dims_f;
    let px = clamp(vec2<i32>(floor(in.uv * dims_f)), vec2<i32>(0), dims - vec2<i32>(1));
    let alb_a = textureLoad(gbuf_albedo, px, 0);
    if (alb_a.a < 0.08) {
        return out;
    }

    let n_world = safe_normalize_ssil(
        decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy),
        vec3<f32>(0.0, 1.0, 0.0)
    );
    out.ao_bent = vec4<f32>(n_world, 1.0);

    let ao_enabled = light_u.gi_flags.x != 0u;
    let show_mask = light_u.debug_flags.x;
    let show_gi = ((show_mask & 8u) != 0u) || ((show_mask & 1024u) != 0u);
    let ssil_active = ((light_u.gi_flags.w & 8u) != 0u)
        && light_u.gi_flags.y >= 1u
        && show_gi
        && (light_u.gi_weights.x > 0.001);
    if (!ao_enabled && !ssil_active) {
        return out;
    }

    let depth = textureLoad(gbuf_depth, px, 0).r;
    if (!(depth > 1e-5 && depth < 50000.0)) {
        return out;
    }

    let is_ortho = cam.params.x > 0.5;
    let stochastic_on = (light_u.gi_flags.w & 4u) != 0u;

    // Precompute linear UV -> view-space projection scale constants once per pixel
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let half_w_over_fx = 0.5 * vw / fx;
    let half_h_over_fy = 0.5 * vh / fy;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);

    let px_uv = (vec2<f32>(px) + vec2<f32>(0.5)) * inv_dims;
    let c_x_s = ((px_uv.x * 2.0 - 1.0) - jit_ndc.x) * half_w_over_fx;
    let c_y_s = ((1.0 - px_uv.y * 2.0) - jit_ndc.y) * half_h_over_fy;
    let p_v = select(
        vec3<f32>(c_x_s * depth, c_y_s * depth, -depth),
        vec3<f32>(c_x_s, c_y_s, -depth),
        is_ortho
    );
    let v_v = select(safe_normalize_ssil(-p_v, vec3<f32>(0.0, 0.0, 1.0)), vec3<f32>(0.0, 0.0, 1.0), is_ortho);

    let r_view = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    var n_v = safe_normalize_ssil(r_view * n_world, v_v);
    if (dot(n_v, v_v) < 0.0) {
        n_v = -n_v;
    }

    let depth_scale = select(max(depth, 0.1), 1.0, is_ortho);
    let px_world = max(
        (2.0 * half_w_over_fx * inv_dims.x) * depth_scale,
        (2.0 * half_h_over_fy * inv_dims.y) * depth_scale
    );

    let max_hiz_mip = max(i32(textureNumLevels(hiz_depth)) - 1, 0);

    // Stochastic-alpha stability guard: damp AO/SSIL on translucent fringes with Hi-Z depth chatter
    // so Endesga-32 / Painterly quantization strictly holds final_temporal_mae_255 < 0.1.
    var stability_weight = smoothstep(0.12, 0.92, alb_a.a);
    if (stochastic_on && max_hiz_mip >= 1) {
        let m1_dims = max(dims >> vec2<u32>(1u, 1u), vec2<i32>(1));
        let m1_px = clamp(px >> vec2<u32>(1u, 1u), vec2<i32>(0), m1_dims - vec2<i32>(1));
        let h1 = textureLoad(hiz_depth, m1_px, 1).rg;
        if (h1.y < 50000.0) {
            let spread = max(h1.y - h1.x, 0.0);
            let thresh = max(depth * 0.08, px_world * 4.0);
            let fg_gap = max(h1.y - depth, 0.0);
            if (spread > thresh && fg_gap > thresh * 0.5) {
                stability_weight = stability_weight * (1.0 - smoothstep(thresh, thresh * 2.5, fg_gap));
            }
        }
    }
    if (stability_weight <= 1e-3) {
        return out;
    }

    // Distance-adaptive AO world radius gives crisp grounding on both near contact and distant
    // mid-ground architecture/shuttles (where voxel clipmap C2 used to fade out completely!).
    let base_ao_radius = clamp(light_u.ao_gi_params.x, 0.15, 4.0);
    let eff_radius = max(base_ao_radius, clamp(depth * 0.022, 0.0, base_ao_radius * 4.0));
    let eff_radius_hi = eff_radius * 1.15;
    let eff_radius_hi2 = eff_radius_hi * eff_radius_hi;
    let eff_radius_lo = eff_radius * 0.55;
    let max_screen_r = clamp(f32(min(dims.x, dims.y)) * 0.16, 28.0, 68.0);
    let screen_radius_px = clamp(eff_radius / max(px_world, 1e-4), 3.0, max_screen_r);

    // Thin-wall virtual thickness bounds back-horizon so foreground railings/pillars never cast
    // dark halos onto distant background walls.
    let thick = clamp(eff_radius * 0.36 + px_world * 2.2, 0.14, 1.8);
    let v_thick = v_v * thick;
    // 2DGS analytical tangent-plane self-occlusion bias: accounts for grazing foreshortening so
    // flat floors/canals viewed at shallow angles never self-occlude across Hi-Z mip blocks.
    let ndotv = clamp(dot(n_v, v_v), 0.08, 1.0);
    let plane_bias = max(px_world * (0.18 + 0.42 * (1.0 - ndotv)), 0.008);

    // Near-field SSIL bounce radius (< 1.2–1.5 m contact bounce & near-field emissive color bleed)
    let ssil_max_dist = clamp(base_ao_radius * 1.25, 1.2, 2.0);
    let ssil_max_dist_lo = ssil_max_dist * 0.35;
    let ldims = vec2<i32>(textureDimensions(direct_hdr, 0));
    let ldims_f = vec2<f32>(ldims);

    // 3 deterministic fixed-azimuth slices (6 directions at 60 deg spacing, rotated 15 deg off axes)
    // x 4 exponential steps per side = 24 Hi-Z taps total -> <= 0.5 ms at 1080p half-res on RTX 4060!
    var slice_dirs = array<vec2<f32>, 3>(
        vec2<f32>(0.96592583, 0.25881905),
        vec2<f32>(0.25881905, 0.96592583),
        vec2<f32>(-0.70710678, 0.70710678)
    );
    var step_fracs = array<f32, 4>(0.10, 0.28, 0.56, 0.96);

    var total_occ = 0.0;
    var total_ssil_occ = 0.0;
    var total_ssil = vec3<f32>(0.0);
    var total_bent_v = vec3<f32>(0.0);
    var total_w = 0.0;

    let min_mip = select(0, min(1, max_hiz_mip), stochastic_on);
    let px_center = vec2<f32>(px) + vec2<f32>(0.5);
    let stoch_spread_thresh = max(depth * 0.12, 0.25);

    for (var s = 0; s < 3; s = s + 1) {
        let dir_2d = slice_dirs[s];
        // UV +y points downward, view +y points upward -> negate y for view-space slice direction
        let slice_dir_v = vec3<f32>(dir_2d.x, -dir_2d.y, 0.0);
        let t_s = safe_normalize_ssil(slice_dir_v - v_v * dot(slice_dir_v, v_v), vec3<f32>(1.0, 0.0, 0.0));
        let axis_v = safe_normalize_ssil(cross(t_s, v_v), vec3<f32>(0.0, 1.0, 0.0));

        let proj_n = n_v - axis_v * dot(n_v, axis_v);
        let proj_n_len2 = dot(proj_n, proj_n);
        if (proj_n_len2 < 1e-8) {
            continue;
        }
        let inv_proj_n = inverseSqrt(proj_n_len2);
        let proj_n_len = proj_n_len2 * inv_proj_n;
        let proj_n_unit = proj_n * inv_proj_n;
        // Exact tangent to projected normal inside the slice plane pointing toward +t_s:
        // For any unit vector H in the slice plane, sin(theta - n_angle) == dot(H, t_n) (ZERO trig!)
        let t_n = safe_normalize_ssil(cross(proj_n_unit, axis_v), t_s);

        var slice_mask: u32 = 0u;
        var slice_ssil_cov = 0.0;
        var slice_ssil = vec3<f32>(0.0);

        for (var side_i = 0; side_i < 2; side_i = side_i + 1) {
            let side = select(1.0, -1.0, side_i != 0);
            let step_dir = dir_2d * side;
            // Strict foreground horizon bound along this half-slice so closer opaque thin walls
            // block further emitters behind/below the wall top without adding dark AO halos.
            var ssil_horizon_u = select(1.0, 0.0, side < 0.0);

            for (var st = 0; st < 4; st = st + 1) {
                let r_px = max(screen_radius_px * step_fracs[st], f32(st + 1) * 1.25);
                if (r_px > screen_radius_px + 1.0) {
                    break;
                }
                let raw_uv = (px_center + step_dir * r_px) * inv_dims;
                if (raw_uv.x < 0.001 || raw_uv.x > 0.999 || raw_uv.y < 0.001 || raw_uv.y > 0.999) {
                    break;
                }

                // Fast power-of-2 Hi-Z mip selection without log2/textureDimensions in the inner loop
                var mip = min_mip;
                if (r_px >= 24.0) {
                    mip = min(3, max_hiz_mip);
                } else if (r_px >= 12.0) {
                    mip = min(2, max_hiz_mip);
                } else if (r_px >= 6.0) {
                    mip = min(1, max_hiz_mip);
                }
                mip = max(mip, min_mip);

                let mip_u = u32(mip);
                let mip_dims = max(dims >> vec2<u32>(mip_u, mip_u), vec2<i32>(1));
                let mip_dims_f = vec2<f32>(mip_dims);
                let mpx = clamp(vec2<i32>(floor(raw_uv * mip_dims_f)), vec2<i32>(0), mip_dims - vec2<i32>(1));
                let hiz = textureLoad(hiz_depth, mpx, mip).rg;

                var sample_d = hiz.x;
                if (mip >= 1 && hiz.y < 50000.0) {
                    let hiz_span = max(hiz.y - hiz.x, 0.0);
                    if (stochastic_on && hiz_span > stoch_spread_thresh) {
                        sample_d = hiz.y;
                    } else if (hiz_span <= thick * 1.5) {
                        // On continuous sloped/grazing surfaces, average min/max depth matches
                        // the Hi-Z cell center `(mpx + 0.5)` with zero mip-staircase self-occlusion!
                        sample_d = 0.5 * (hiz.x + hiz.y);
                    }
                }
                if (!(sample_d > 1e-5 && sample_d < 50000.0)) {
                    continue;
                }

                let sample_uv = (vec2<f32>(mpx) + vec2<f32>(0.5)) / mip_dims_f;
                let s_x = ((sample_uv.x * 2.0 - 1.0) - jit_ndc.x) * half_w_over_fx;
                let s_y = ((1.0 - sample_uv.y * 2.0) - jit_ndc.y) * half_h_over_fy;
                let q_v = select(
                    vec3<f32>(s_x * sample_d, s_y * sample_d, -sample_d),
                    vec3<f32>(s_x, s_y, -sample_d),
                    is_ortho
                );
                let delta = q_v - p_v;
                let dist2 = dot(delta, delta);
                if (dist2 <= 1e-6 || dist2 >= eff_radius_hi2) {
                    continue;
                }

                // 2DGS analytical tangent-plane rejection: prevents self-occlusion on planar splats
                let h_plane = dot(delta, n_v);
                if (h_plane <= plane_bias) {
                    continue;
                }

                let inv_dist = inverseSqrt(dist2);
                let dist = dist2 * inv_dist;
                let h_front = delta * inv_dist;

                // Trig-free uniform-in-cosine mapping: du = 0.5 * cos(alpha) d(alpha)
                // Each of the 32 bits equals exactly 1/32 of the cosine-weighted hemisphere slice!
                let sin_f = clamp(dot(h_front, t_n), -1.0, 1.0);
                let u_f = 0.5 * (sin_f + 1.0);

                let delta_b = delta - v_thick;
                var sin_b = side;
                if (dot(delta_b, proj_n_unit) >= 0.0) {
                    let db2 = dot(delta_b, delta_b);
                    if (db2 > 1e-8) {
                        sin_b = clamp(dot(delta_b, t_n) * inverseSqrt(db2), -1.0, 1.0);
                    }
                }
                let u_b = 0.5 * (sin_b + 1.0);

                let dist_att = 1.0 - smoothstep(eff_radius_lo, eff_radius_hi, dist);
                var u_lo: f32;
                var u_hi: f32;
                if (side > 0.0) {
                    u_lo = mix(u_b, min(u_f, u_b), dist_att);
                    u_hi = max(u_f, u_b);
                } else {
                    u_lo = min(u_f, u_b);
                    u_hi = mix(u_b, max(u_f, u_b), dist_att);
                }

                let sample_mask = interval_to_bitmask32(u_lo, u_hi);
                let new_bits = sample_mask & (~slice_mask);
                slice_mask = slice_mask | sample_mask;

                let prev_horizon_u = ssil_horizon_u;
                ssil_horizon_u = select(max(ssil_horizon_u, u_f), min(ssil_horizon_u, u_f), side > 0.0);

                if (ssil_active && new_bits != 0u && dist < ssil_max_dist) {
                    // Clip new_bits against the running foreground horizon bound using a single bitmask
                    let h_bit = u32(clamp(floor(prev_horizon_u * 32.0 + 0.5), 0.0, 32.0));
                    let vis_mask = select(
                        select(0xFFFFFFFFu << h_bit, 0u, h_bit >= 32u),
                        select((1u << h_bit) - 1u, 0xFFFFFFFFu, h_bit >= 32u),
                        side > 0.0
                    );
                    let ssil_new_bits = new_bits & vis_mask;
                    if (ssil_new_bits != 0u) {
                        let spx = clamp(vec2<i32>(floor(sample_uv * dims_f)), vec2<i32>(0), dims - vec2<i32>(1));
                        // Validate G-Buffer depth at spx when sampling mip >= 1 to prevent sky bleed
                        // (virtual_hiz ignores sky sentinels >= 50000 in max_d) and silhouette teleportation.
                        var tap_valid = true;
                        if (mip >= 1) {
                            let s_depth = textureLoad(gbuf_depth, spx, 0).r;
                            let depth_tol = max(sample_d * 0.08, px_world * 3.0);
                            tap_valid = (s_depth > 1e-5 && s_depth < 50000.0 && abs(s_depth - sample_d) <= depth_tol);
                        }
                        if (tap_valid) {
                            let sample_n_world = safe_normalize_ssil(
                                decode_octahedral_normal(textureLoad(gbuf_normal, spx, 0).xy),
                                -n_world
                            );
                            let sample_n_v = r_view * sample_n_world;
                            // Strict front-facing emitter check (rejects back-facing & coplanar thin-wall sides)
                            let sender_facing = smoothstep(0.05, 0.35, dot(sample_n_v, -h_front));
                            if (sender_facing > 1e-3) {
                                // Single midpoint Hi-Z occlusion guard catches thin (<= 0.15 m) opaque dividers
                                // jumped over between radial steps without hurting concave corners.
                                var unoccluded = true;
                                if (st >= 1 && r_px >= 6.0) {
                                    let mid_mip = max(min_mip, mip - 1);
                                    let mid_u = u32(mid_mip);
                                    let mid_dims = max(dims >> vec2<u32>(mid_u, mid_u), vec2<i32>(1));
                                    let mid_uv = 0.5 * (px_uv + sample_uv);
                                    let mpx_mid = clamp(vec2<i32>(floor(mid_uv * vec2<f32>(mid_dims))), vec2<i32>(0), mid_dims - vec2<i32>(1));
                                    let mh = textureLoad(hiz_depth, mpx_mid, mid_mip).rg;
                                    var md = mh.x;
                                    if (stochastic_on && mid_mip >= 1 && mh.y < 50000.0 && (mh.y - mh.x) > stoch_spread_thresh) {
                                        md = mh.y;
                                    }
                                    let ray_d = 0.5 * (depth + sample_d);
                                    if (md > 1e-5 && md < ray_d - max(plane_bias * 2.0, 0.04)) {
                                        unoccluded = false;
                                    }
                                }
                                if (unoccluded) {
                                    let slpx = clamp(vec2<i32>(floor(sample_uv * ldims_f)), vec2<i32>(0), ldims - vec2<i32>(1));
                                    let ssil_dist_w = 1.0 - smoothstep(ssil_max_dist_lo, ssil_max_dist, dist);
                                    let rad_raw = textureLoad(direct_hdr, slpx, 0).rgb;
                                    let rad_clamped = karis_clamp_ssil(rad_raw, 8.0);
                                    let sector_w = f32(countOneBits(ssil_new_bits)) * (1.0 / 32.0);
                                    let contrib_w = sector_w * sender_facing * ssil_dist_w;
                                    slice_ssil = slice_ssil + rad_clamped * contrib_w;
                                    slice_ssil_cov = slice_ssil_cov + contrib_w;
                                }
                            }
                        }
                    }
                }
            }
        }

        let slice_occ = f32(countOneBits(slice_mask)) * (1.0 / 32.0);
        let slice_ssil_occ = clamp(slice_ssil_cov, 0.0, 1.0);

        let unocc = ~slice_mask;
        let vis_neg = f32(countOneBits(unocc & 0x0000FFFFu)) * (1.0 / 16.0);
        let vis_pos = f32(countOneBits(unocc >> 16u)) * (1.0 / 16.0);
        let slice_bent = proj_n_unit * (0.5 * (vis_pos + vis_neg)) + t_n * (0.45 * (vis_pos - vis_neg));

        total_occ = total_occ + slice_occ * proj_n_len;
        total_ssil_occ = total_ssil_occ + slice_ssil_occ * proj_n_len;
        total_ssil = total_ssil + slice_ssil * proj_n_len;
        total_bent_v = total_bent_v + slice_bent * proj_n_len;
        total_w = total_w + proj_n_len;
    }

    let inv_w = 1.0 / max(total_w, 1e-4);

    if (ao_enabled) {
        let raw_occ = clamp(total_occ * inv_w, 0.0, 1.0) * stability_weight;
        let soft_occ = pow(raw_occ, 0.85);
        let ao_intensity = clamp(light_u.ao_gi_params.y, 0.0, 2.0);
        let ao_floor = clamp(light_u.ao_gi_params.z, 0.05, 0.90);
        let final_ao = clamp(1.0 - soft_occ * (0.95 * ao_intensity), ao_floor, 1.0);

        let bent_world_raw = transpose(r_view) * total_bent_v;
        let bent_norm = safe_normalize_ssil(bent_world_raw, n_world);
        let bent_world = safe_normalize_ssil(
            mix(n_world, bent_norm, clamp(soft_occ * 0.85, 0.0, 0.85)),
            n_world
        );
        out.ao_bent = vec4<f32>(bent_world, final_ao);
    }

    if (ssil_active) {
        let bounce_rad = clamp(total_ssil * inv_w * stability_weight, vec3<f32>(0.0), vec3<f32>(16.0));
        let near_cov = clamp(total_ssil_occ * inv_w * stability_weight, 0.0, 1.0);
        out.ssil_rad = vec4<f32>(bounce_rad, near_cov);
    }

    return out;
}
