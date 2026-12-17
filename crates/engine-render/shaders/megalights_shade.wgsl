// Prepended with `common/pbr_brdf.wgsl` + `common/light_eval.wgsl` + `common/ltc_area.wgsl` + `common/volume_shadow.wgsl`.
// UE5 MegaLights Pass 3: Demodulated Direct Shading (Unified Punctual UE5 BRDF + Area LTC + MBOIT VolShadows).
// - Evaluates traced samples with exact UE5 PBR (Point/Spot + Gobo + MRP) and Analytic LTC (Rect/Disk/Tube + Barn Doors + Textures).
// - Outputs DEMODULATED half-res `out_diff_raw` (irradiance) and `out_spec_raw` (specular / env_brdf_approx) so
//   full-resolution albedo & normal detail stay razor-sharp after denoising and bilateral upsampling!
// - Updates 4-bucket visibility guide (`out_guide_cur`) for next frame's UE5 `GuideByHistory` importance sampling.
// - Strictly 5/8 Storage Buffers, 10/16 Sampled Textures, 3/4 Storage Textures (100% WebGPU Core compliant).

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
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
    counts_flags: vec4<u32>,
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

// Group 0: 5 Uniforms + 5/8 Storage Buffers
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
@group(0) @binding(3) var<uniform> ml_u: MegaLightsUniform;
@group(0) @binding(4) var<uniform> vol_u: VolumePassUniform;
@group(0) @binding(5) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(6) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(7) var<storage, read> area_lights: array<GpuAreaLight>;
@group(0) @binding(8) var<storage, read> light_samples: array<LightSampleGpu>;
@group(0) @binding(9) var<storage, read> vol_shadow_slots: array<VolShadowSlotGpu>;

// Group 1: 10/16 Sampled Textures + 1 Sampler + 3/4 Storage Textures
@group(1) @binding(0) var gbuf_albedo: texture_2d<f32>;
@group(1) @binding(1) var gbuf_normal: texture_2d<f32>;
@group(1) @binding(2) var gbuf_depth: texture_2d<f32>;
@group(1) @binding(3) var gbuf_pbr: texture_2d<u32>;
@group(1) @binding(4) var gbuf_mat_kind: texture_2d<u32>;
@group(1) @binding(5) var ltc_lut: texture_2d_array<f32>;
@group(1) @binding(6) var light_tex_array: texture_2d_array<f32>;
@group(1) @binding(7) var vol_shadow_m0_atlas: texture_2d<f32>;
@group(1) @binding(8) var vol_shadow_m14_atlas: texture_2d<f32>;
@group(1) @binding(9) var prev_guide_tex: texture_2d<f32>;
@group(1) @binding(10) var linear_sampler: sampler;
@group(1) @binding(11) var out_diff_raw: texture_storage_2d<rgba16float, write>;
@group(1) @binding(12) var out_spec_raw: texture_storage_2d<rgba16float, write>;
@group(1) @binding(13) var out_guide_cur: texture_storage_2d<rgba16float, write>;
@group(1) @binding(14) var gbuf_velocity: texture_2d<f32>;

const ML_QUADRANT_OFFSETS = array<vec2<i32>, 4>(
    vec2<i32>(0, 0),
    vec2<i32>(1, 1),
    vec2<i32>(1, 0),
    vec2<i32>(0, 1)
);

fn ml_reconstruct_world_shade(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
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

fn ml_compute_view_dir(world_pos: vec3<f32>) -> vec3<f32> {
    if (cam.params.x > 0.5) {
        return normalize(vec3<f32>(cam.view[0].z, cam.view[1].z, cam.view[2].z));
    }
    return normalize(cam.eye_time.xyz - world_pos);
}

fn ml_sample_vol_shadow(vol_slot: u32, world_pos: vec3<f32>) -> f32 {
    if (vol_slot >= 15u || (vol_u.counts.z & 4u) == 0u) {
        return 1.0;
    }
    let slot_count = arrayLength(&vol_shadow_slots);
    if (vol_slot >= slot_count) {
        return 1.0;
    }
    let sl = vol_shadow_slots[vol_slot];
    if (sl.slot_meta.z == 0u) {
        return 1.0;
    }
    var uv = vec2<f32>(0.0);
    var depth01 = 0.0;
    if (sl.slot_meta.y == 2u) {
        let dvec = world_pos - sl.light_pos_range.xyz;
        let dist = length(dvec);
        let range = max(sl.light_pos_range.w, 0.1);
        if (dist >= range || dist < 1e-4) {
            return 1.0;
        }
        uv = vol_oct_encode(dvec / dist);
        depth01 = clamp(dist / range, 0.0, 1.0);
    } else {
        let clip = sl.view_proj * vec4<f32>(world_pos, 1.0);
        if (abs(clip.w) < 1e-5) {
            return 1.0;
        }
        let ndc = clip.xyz / clip.w;
        uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x <= 0.005 || uv.x >= 0.995 || uv.y <= 0.005 || uv.y >= 0.995 || ndc.z <= 0.0 || ndc.z >= 1.0) {
            return 1.0;
        }
        depth01 = clamp(ndc.z, 0.0, 1.0);
    }
    let pad = 0.5 / max(f32(sl.slot_meta.w), 16.0);
    let atlas_uv = sl.atlas_rect.xy + clamp(uv, vec2<f32>(pad), vec2<f32>(1.0 - pad)) * sl.atlas_rect.zw;
    let m0 = textureSampleLevel(vol_shadow_m0_atlas, linear_sampler, atlas_uv, 0.0);
    if (m0.r < 1e-4 || depth01 <= m0.g) {
        return 1.0;
    }
    if (depth01 >= m0.b) {
        return exp(-m0.r);
    }
    let m14 = textureSampleLevel(vol_shadow_m14_atlas, linear_sampler, atlas_uv, 0.0);
    return vol_reconstruct_mboit_transmittance(m0, m14, depth01);
}

@compute @workgroup_size(8, 8, 1)
fn cs_megalights_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(ml_u.dims.x), i32(ml_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let k_spp = clamp(ml_u.counts_flags.x, 1u, 8u);
    let pix_idx = u32(hpx.y * half_dims.x + hpx.x);
    let out_base = pix_idx * k_spp;

    let flags = ml_u.counts_flags.w;
    let hist_valid = (flags & 2u) != 0u;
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
    var prev_guide = vec4<f32>(1.0);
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
            prev_guide = textureLoad(prev_guide_tex, g_px, 0);
        }
    }
    if (alb_a.a < 0.08 || depth >= 50000.0) {
        textureStore(out_diff_raw, hpx, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        textureStore(out_spec_raw, hpx, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        textureStore(out_guide_cur, hpx, vec4<f32>(1.0));
        return;
    }

    let pbr_u = textureLoad(gbuf_pbr, full_px, 0);
    let mat_kind = textureLoad(gbuf_mat_kind, full_px, 0).xy;
    let debug_mode = style.counts_debug.z;
    let ovr_mask = light_u.debug_flags.y;
    let is_clay = debug_mode == 17u;
    let is_lighting_only = debug_mode == 29u;
    let is_detail_lighting = debug_mode == 30u;
    let force_neutral_albedo = is_detail_lighting || ((ovr_mask & 1u) != 0u);

    var albedo = alb_a.rgb / max(alb_a.a, 0.12);
    if (is_clay) {
        albedo = vec3<f32>(0.55);
    } else if (is_lighting_only) {
        albedo = vec3<f32>(0.50);
    } else if (force_neutral_albedo) {
        albedo = vec3<f32>(0.18);
    }

    let n = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    var rough = select(f32(pbr_u.r) / 255.0, 0.72, is_clay || is_lighting_only);
    var metal = select(f32(pbr_u.g) / 255.0, 0.0, is_clay || is_lighting_only);
    if ((ovr_mask & 2u) != 0u) {
        rough = light_u.debug_params.y;
    }
    if ((ovr_mask & 4u) != 0u) {
        metal = light_u.debug_params.z;
    }
    let ao = f32(pbr_u.b) / 255.0;
    let raw_sm = pbr_u.a & 0xFu;
    let shading_model = select(raw_sm, SHADING_DEFAULT_LIT, is_clay || is_lighting_only || is_detail_lighting);
    if (shading_model == SHADING_UNLIT) {
        textureStore(out_diff_raw, hpx, vec4<f32>(0.0));
        textureStore(out_spec_raw, hpx, vec4<f32>(0.0));
        textureStore(out_guide_cur, hpx, prev_guide);
        return;
    }

    let mat_len = arrayLength(&materials);
    let mat_id = select(0u, mat_kind.x, mat_kind.x < mat_len);
    var mat = materials[mat_id];
    if (mat_kind.x == MAT_ID_NEUTRAL_SURFACE) {
        mat = neutral_default_material();
    }

    let px_uv = (vec2<f32>(full_px) + vec2<f32>(0.5)) / vec2<f32>(full_dims);
    let world_pos = ml_reconstruct_world_shade(px_uv, depth);
    let v = ml_compute_view_dir(world_pos);
    let r_vec = reflect(-v, n);

    let surf = build_surface_pbr(albedo, rough, metal, ao, shading_model, mat);
    let view_cache = prepare_surface_view_cache(surf, n, v);

    // Lazily hoist LTC surface cache only if at least one Area Light sample is present
    var has_area_sample = false;
    for (var s = 0u; s < k_spp; s = s + 1u) {
        let sm = light_samples[out_base + s].packed_meta;
        if ((sm & (1u << 13u)) != 0u && (sm & (1u << 12u)) != 0u) {
            has_area_sample = true;
            break;
        }
    }
    var ltc_cache: LtcSurfaceCache;
    var cc_ltc_cache: LtcSurfaceCache;
    if (has_area_sample) {
        ltc_cache = prepare_ltc_surface_cache(
            ltc_lut,
            linear_sampler,
            n,
            v,
            surf.roughness,
            surf.f0,
            surf.f90,
            view_cache.NoV
        );
        cc_ltc_cache = ltc_cache;
        if (shading_model == SHADING_CLEAR_COAT) {
            cc_ltc_cache = prepare_ltc_surface_cache_with_basis(
                ltc_lut,
                linear_sampler,
                ltc_cache.w2t,
                surf.clear_coat_roughness,
                vec3<f32>(0.04),
                1.0,
                view_cache.NoV
            );
        }
    }

    var direct_diff = vec3<f32>(0.0);
    var direct_spec = vec3<f32>(0.0);
    var guide_sum = vec4<f32>(0.0);
    var guide_cnt = vec4<f32>(0.0);
    var hit_dist_acc = 0.0;
    var hit_cnt = 0.0;
    let lights_len = arrayLength(&lights);
    let area_len = arrayLength(&area_lights);

    for (var s = 0u; s < k_spp; s = s + 1u) {
        let samp = light_samples[out_base + s];
        let s_meta = samp.packed_meta;
        if ((s_meta & (1u << 13u)) == 0u || samp.ris_weight <= 0.0) {
            continue;
        }
        let l_idx = s_meta & 0xFFFu;
        let is_area = (s_meta & (1u << 12u)) != 0u;
        let rt_vis = f32((s_meta >> 16u) & 0xFFu) * (1.0 / 255.0);

        // Track 4-bucket visibility guide for next frame's `GuideByHistory`
        let bucket = (l_idx + select(0u, 2u, is_area)) & 3u;
        if (bucket == 0u) { guide_sum.x = guide_sum.x + rt_vis; guide_cnt.x = guide_cnt.x + 1.0; }
        else if (bucket == 1u) { guide_sum.y = guide_sum.y + rt_vis; guide_cnt.y = guide_cnt.y + 1.0; }
        else if (bucket == 2u) { guide_sum.z = guide_sum.z + rt_vis; guide_cnt.z = guide_cnt.z + 1.0; }
        else { guide_sum.w = guide_sum.w + rt_vis; guide_cnt.w = guide_cnt.w + 1.0; }

        if (samp.hit_dist > 0.0) {
            hit_dist_acc = hit_dist_acc + samp.hit_dist;
            hit_cnt = hit_cnt + 1.0;
        }
        if (rt_vis <= 1e-4) {
            continue;
        }

        if (!is_area) {
            if (l_idx >= lights_len) {
                continue;
            }
            let l = lights[l_idx];
            let inv_r = l.pos_inv_radius.w;
            let to_light = l.pos_inv_radius.xyz - world_pos;
            let dist_sq = dot(to_light, to_light);
            let inv_dist = inverseSqrt(max(dist_sq, 1e-6));
            let dist = dist_sq * inv_dist;
            let l_vec = to_light * inv_dist;
            let source_r = l.color_intensity.w;
            let packed = bitcast<u32>(l.dir_type_flags.w);
            let kind = packed & 0xFu;

            var spot_atten = 1.0;
            var gobo_tint = vec3<f32>(1.0);
            if (kind == 1u) {
                let cos_theta = dot(-l_vec, l.dir_type_flags.xyz);
                let spot_t = clamp((cos_theta - l.spot_params.x) * l.spot_params.y, 0.0, 1.0);
                spot_atten = spot_t * spot_t;
                if (spot_atten <= 1e-5) {
                    continue;
                }
                gobo_tint = eval_spot_gobo(
                    light_tex_array,
                    linear_sampler,
                    l.dir_type_flags.xyz,
                    -l_vec,
                    l.spot_params.x,
                    packed,
                    0.0
                );
            }
            let atten = eval_local_light_attenuation(
                dist_sq,
                inv_r,
                source_r,
                l.spot_params.z,
                l.spot_params.w > 0.5
            ) * spot_atten;
            let vol_slot = (packed >> 12u) & 0xFu;
            let l_vis = rt_vis * ml_sample_vol_shadow(vol_slot, world_pos);
            if (atten * l_vis <= 1e-5) {
                continue;
            }

            var l_spec = l_vec;
            var spec_a2_light = 0.0;
            if (source_r > 0.001) {
                let proj = max(dot(to_light, r_vec), 0.0);
                let c2r = proj * r_vec - to_light;
                let c2r_len_sq = dot(c2r, c2r);
                let closest_pt = to_light + c2r * clamp(source_r * inverseSqrt(max(c2r_len_sq, 1e-8)), 0.0, 1.0);
                let cp_len_sq = dot(closest_pt, closest_pt);
                if (cp_len_sq > 1e-8) {
                    l_spec = closest_pt * inverseSqrt(cp_len_sq);
                }
                let sin_alpha = clamp(source_r / max(dist, source_r + 0.01), 0.0, 0.999);
                spec_a2_light = 0.25 * sin_alpha * sin_alpha;
            }

            let bxdf = eval_ue5_direct_bxdf_cached(surf, view_cache, n, v, l_vec, l_spec, spec_a2_light);
            let w_rad = (l.color_intensity.rgb * gobo_tint * PI) * (atten * l_vis * samp.ris_weight);
            direct_diff = direct_diff + (bxdf.diffuse + bxdf.transmission) * w_rad;
            direct_spec = direct_spec + bxdf.specular * w_rad;
        } else {
            if (l_idx >= area_len) {
                continue;
            }
            let al = area_lights[l_idx];
            let rep = eval_area_light_rep_point(al, world_pos);
            if (rep.window_atten * rep.barn_atten <= 1e-5) {
                continue;
            }
            let ltc = eval_ltc_area_light_cached(
                ltc_lut,
                light_tex_array,
                linear_sampler,
                al,
                world_pos,
                ltc_cache,
                rep.barn_atten,
                true
            );
            let packed = bitcast<u32>(al.normal_packed.w);
            let vol_slot = (packed >> 12u) & 0xFu;
            let a_vis = rt_vis * ml_sample_vol_shadow(vol_slot, world_pos);
            if (a_vis <= 1e-4) {
                continue;
            }

            let a_rad = (al.color_intensity.rgb * PI) * (rep.window_atten * a_vis * samp.ris_weight);
            var diff_term = surf.diffuse_color * ltc.diff_tex_rgb * (view_cache.energy_diff_preserve * ltc.diffuse_ff);
            var spec_term = ltc.spec_fresnel * ltc.spec_tex_rgb * (view_cache.energy_w_ms * ltc.specular_ff);

            if (shading_model == SHADING_CLEAR_COAT) {
                let cc = clamp(surf.clear_coat, 0.0, 1.0);
                let cc_ltc = eval_ltc_area_light_cached(
                    ltc_lut,
                    light_tex_array,
                    linear_sampler,
                    al,
                    world_pos,
                    cc_ltc_cache,
                    rep.barn_atten,
                    false
                );
                let coat_atten = 1.0 - cc * clamp(cc_ltc.spec_fresnel.x, 0.0, 1.0);
                diff_term = diff_term * coat_atten;
                spec_term = spec_term * (coat_atten * coat_atten) + cc_ltc.spec_fresnel * cc_ltc.spec_tex_rgb * (cc_ltc.specular_ff * cc);
            } else if (shading_model == SHADING_SUBSURFACE) {
                let opacity = clamp(surf.subsurface_opacity, 0.0, 1.0);
                let wrapped = pow(clamp((dot(n, rep.dir) + 0.5) / 1.5, 0.0, 1.0), 1.5) * (2.5 / 1.5);
                let rep_atten = rep.facing / max(rep.dist * rep.dist + al.area_params.w * al.area_params.w, 0.0625);
                diff_term = diff_term + surf.subsurface_color * ltc.diff_tex_rgb * (surf.ao * mix(1.0, wrapped, opacity) * (0.5 * INV_PI) * rep_atten);
            } else if (shading_model == SHADING_TWOSIDED_FOLIAGE) {
                let wrap_nol = clamp((-dot(n, rep.dir) + 0.5) / 2.25, 0.0, 1.0);
                let rep_atten = rep.facing / max(rep.dist * rep.dist + al.area_params.w * al.area_params.w, 0.0625);
                diff_term = diff_term + surf.subsurface_color * ltc.diff_tex_rgb * (wrap_nol * 0.30 * surf.subsurface_opacity * rep_atten);
            }

            direct_diff = direct_diff + diff_term * a_rad;
            direct_spec = direct_spec + spec_term * a_rad;
        }
    }

    // UE5 MegaLights Lighting Demodulation:
    // Divide out high-frequency surface albedo & Fresnel reflectance before half-res denoising,
    // then remodulate at full resolution in `deferred_pbr.wgsl`!
    let diff_mod = max(surf.diffuse_color * view_cache.energy_diff_preserve, vec3<f32>(0.02));
    let spec_mod = max(env_brdf_approx(surf.f0, surf.roughness, view_cache.NoV) * view_cache.energy_w_ms, vec3<f32>(0.02));
    let demod_diff = min(max(direct_diff, vec3<f32>(0.0)) / diff_mod, vec3<f32>(64.0));
    let demod_spec = min(max(direct_spec, vec3<f32>(0.0)) / spec_mod, vec3<f32>(64.0));

    let norm_hit = select(1.0, clamp((hit_dist_acc / hit_cnt) / 12.0, 0.0, 1.0), hit_cnt > 0.5);
    textureStore(out_diff_raw, hpx, vec4<f32>(demod_diff, norm_hit));
    textureStore(out_spec_raw, hpx, vec4<f32>(demod_spec, surf.roughness));

    // Smoothly EMA-update visibility guide per bucket for next frame's `GuideByHistory`
    var next_guide = prev_guide;
    if (guide_cnt.x > 0.5) { next_guide.x = mix(prev_guide.x, guide_sum.x / guide_cnt.x, 0.25); }
    if (guide_cnt.y > 0.5) { next_guide.y = mix(prev_guide.y, guide_sum.y / guide_cnt.y, 0.25); }
    if (guide_cnt.z > 0.5) { next_guide.z = mix(prev_guide.z, guide_sum.z / guide_cnt.z, 0.25); }
    if (guide_cnt.w > 0.5) { next_guide.w = mix(prev_guide.w, guide_sum.w / guide_cnt.w, 0.25); }
    textureStore(out_guide_cur, hpx, clamp(next_guide, vec4<f32>(0.0), vec4<f32>(1.0)));
}
