// Prepended with `common/pbr_brdf.wgsl` + `common/volume_shadow.wgsl` + `common/volume_sample.wgsl` + `common/vol_splat_math.wgsl`.
// Track B Native Volumetric Gaussian Per-Splat Shading Pass (`@workgroup_size(256)`):
// - Runs ONCE per visible VolumetricMedia splat (eliminating redundant per-fragment light loops!)
// - Evaluates: Sun CSM + 4-Moment MBOIT Volumetric Shadow + 16x9x16 Clustered Local Lights (with Spot/Omni MBOIT!)
//   + Dual-Lobe Henyey-Greenstein + Multi-Scatter Octave + 32^3 Surfel GI + Sky L2 SH + Planck Blackbody + Global Froxel Fog
// - Updates `projected[splat_idx]` IN-PLACE (8/8 storage buffers, ZERO extra GPU buffer allocation!).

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

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

struct DualDrawIndirectArgs {
    opaque: DrawIndirectArgs,
    vol: DrawIndirectArgs,
};

// Group 0: 5 Uniforms + 8/8 Storage Buffers (strictly <= wgpu Limits::default()!)
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<uniform> vol_u: VolumePassUniform;
@group(0) @binding(3) var<uniform> vol_splat_u: VolSplatUniform;
@group(0) @binding(4) var<storage, read_write> projected: array<ProjectedSplat>;
@group(0) @binding(5) var<storage, read> sort_vals: array<u32>;
@group(0) @binding(6) var<storage, read> draw_indirect: DualDrawIndirectArgs;
@group(0) @binding(7) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(8) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(9) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(10) var<storage, read> cluster_indices: array<u32>;
@group(0) @binding(11) var<storage, read> vol_shadow_slots: array<VolShadowSlotGpu>;
@group(0) @binding(12) var<uniform> area_lights: array<GpuAreaLight, 128>;

// Group 1: 4/16 Sampled Textures + 1 Sampler
@group(1) @binding(0) var surfel_vol: texture_3d<f32>;
@group(1) @binding(1) var vol_shadow_m0_atlas: texture_2d<f32>;
@group(1) @binding(2) var vol_shadow_m14_atlas: texture_2d<f32>;
@group(1) @binding(3) var volfog_integrated_3d: texture_3d<f32>;
@group(1) @binding(5) var linear_sampler: sampler;

// Unified Sky L2 SH + Surfel L1 GI evaluation: single `sample_surfel_l1_fog` at mip 1.5 (6 fetches vs 18!)
fn eval_vol_splat_indirect_gi(world_pos: vec3<f32>) -> vec3<f32> {
    let want_sky = (light_u.debug_flags.x & 4u) != 0u && light_u.sky_zenith.w > 1e-4;
    let want_gi = light_u.gi_flags.y != 0u && (light_u.debug_flags.x & 8u) != 0u;
    if (!want_sky && !want_gi) {
        return vec3<f32>(0.0);
    }
    let l1_gi = sample_surfel_l1_fog(surfel_vol, linear_sampler, world_pos, 1.5, light_u.surfel_cascades);
    var total = vec3<f32>(0.0);
    if (want_sky) {
        let sky_dc = max(vec3<f32>(light_u.sky_sh[0].w, light_u.sky_sh[1].w, light_u.sky_sh[2].w), vec3<f32>(0.0));
        total = total + sky_dc * clamp(1.0 - l1_gi.sky_occ, 0.0, 1.0);
    }
    if (want_gi) {
        total = total + l1_gi.irrad_dc * light_u.gi_weights.x;
    }
    return total;
}

fn cluster_index_for_vs(uv: vec2<f32>, lin_z: f32) -> u32 {
    let nx = light_u.cluster_dims.x;
    let ny = light_u.cluster_dims.y;
    let nz = light_u.cluster_dims.z;
    let cx = min(u32(clamp(uv.x, 0.0, 0.9999) * f32(nx)), nx - 1u);
    let cy = min(u32(clamp(uv.y, 0.0, 0.9999) * f32(ny)), ny - 1u);
    let near_p = max(cam.params.y, 1e-3);
    let far_p = max(cam.params.z, near_p + 0.1);
    var cz_f: f32;
    if (cam.params.x > 0.5) {
        cz_f = clamp((lin_z - near_p) / (far_p - near_p), 0.0, 0.9999) * f32(nz);
    } else {
        cz_f = clamp(log(max(lin_z, near_p) / near_p) / log(far_p / near_p), 0.0, 0.9999) * f32(nz);
    }
    let cz = min(u32(cz_f), nz - 1u);
    return (cz * ny + cy) * nx + cx;
}

// 6-step anisotropic Surfel Clipmap voxel-cone directional shadow (0 extra storage buffers!).
fn sample_dir_voxel_shadow_vs(world_pos: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    if ((light_u.shadow_flags.x & 2u) == 0u) {
        return 1.0;
    }
    let local_vox = surfel_local_voxel_size(world_pos, light_u.surfel_cascades);
    let tan_half = 0.22;
    let max_dist = local_vox * 18.0;
    var dist = local_vox * 1.25;
    var occ = 0.0;

    for (var step_i = 0; step_i < 6; step_i = step_i + 1) {
        if (occ > 0.96 || dist >= max_dist) {
            break;
        }
        let diam = max(2.0 * dist * tan_half, local_vox);
        let dt = min(clamp(diam * 0.85, local_vox * 0.9, max_dist * 0.35), max_dist - dist);
        if (dt <= 1e-4) {
            break;
        }
        let sp = world_pos + sun_dir * (dist + 0.5 * dt);
        let s = sample_surfel_smooth_aniso(
            surfel_vol,
            linear_sampler,
            sp,
            -sun_dir,
            diam,
            light_u.surfel_cascades
        );
        let raw_a = clamp(s.a, 0.0, 0.99);
        let step_occ = 1.0 - pow(max(1.0 - raw_a, 1e-4), 1.15 * (dt / max(diam, local_vox)));
        occ = occ + (1.0 - occ) * step_occ;
        dist = dist + dt;
    }
    return clamp(1.0 - smoothstep(0.05, 0.92, occ), 0.0, 1.0);
}

// O(1) direct MBOIT Volumetric Shadow lookup by packed `vol_slot` (0..13)
fn sample_mboit_vol_shadow_slot_direct_vs(vol_slot: u32, world_pos: vec3<f32>) -> f32 {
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

// O(1) fast-path Sun MBOIT Volumetric Shadow lookup (Sun Ortho slot is always index 0 with meta.x == 0xFFFFu)
fn sample_mboit_sun_vol_shadow_vs(world_pos: vec3<f32>) -> f32 {
    if ((vol_u.counts.z & 4u) == 0u || arrayLength(&vol_shadow_slots) == 0u) {
        return 1.0;
    }
    let sl = vol_shadow_slots[0u];
    if (sl.slot_meta.z == 0u || sl.slot_meta.x != 0xFFFFu) {
        return 1.0;
    }
    return sample_mboit_vol_shadow_slot_direct_vs(0u, world_pos);
}

@compute @workgroup_size(256)
fn cs_vol_splat_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let op_count = select(draw_indirect.opaque.instance_count, vol_splat_u.counts.x, vol_splat_u.counts.z != 0u);
    let vol_count = select(draw_indirect.vol.instance_count, vol_splat_u.counts.y, vol_splat_u.counts.z != 0u);
    let i = gid.x;
    if (i >= vol_count) {
        return;
    }
    let sort_slot = op_count + i;
    if (sort_slot >= arrayLength(&sort_vals)) {
        return;
    }
    let splat_idx = sort_vals[sort_slot];
    if (splat_idx >= arrayLength(&projected)) {
        return;
    }

    var p = projected[splat_idx];
    if (p.center_depth_radius.w <= 0.0) {
        return;
    }

    let world_pos = p.normal_meta.xyz;
    let view_pos = (cam.view * vec4<f32>(world_pos, 1.0)).xyz;
    let lin_z = max(-view_pos.z, 0.05);
    let uv = clamp(p.center_depth_radius.xy / max(cam.viewport_focal.xy, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));

    let mat_len = arrayLength(&materials);
    let mat_id = select(0u, p.entity_meta.y, p.entity_meta.y < mat_len);
    let mat = materials[mat_id];
    let shading_model = unpack_material_shading_model(mat) & 0xFu;

    let packed_meta = bitcast<u32>(p.normal_meta.w);
    let per_absorb = f32(packed_meta & 0xFFu) / 255.0;
    let per_g_u8 = (packed_meta >> 8u) & 0xFFu;
    let temp_norm = p.color_ramp.w;

    // Resolve optical parameters from MaterialGpu (when VolumetricMedia) or clean defaults (when bit-15 standalone)
    var absorb_scale = 1.0;
    var g_fwd = 0.58;
    var g_back = -0.22;
    var lobe_blend = 0.72;
    var multi_scatter = 0.55;
    var bb_temp_k = 0.0;
    var bb_int = 0.0;
    var stylize_mode = 0u;
    var receive_shadows = true;
    var emissive = mat.emissive_sss.rgb;

    if (shading_model == SHADING_VOLUMETRIC_MEDIA) {
        absorb_scale = clamp(mat.pbr_params.x, 0.05, 8.0);
        g_fwd = clamp(mat.pbr_params.y, -0.92, 0.92);
        g_back = clamp(mat.pbr_params.z, -0.92, 0.92);
        lobe_blend = clamp(mat.pbr_params.w, 0.0, 1.0);
        bb_int = max(mat.emissive_sss.w, 0.0);
        let ext3 = mat.packed_ext.w;
        bb_temp_k = f32(ext3 & 0xFFFFu);
        multi_scatter = f32((ext3 >> 16u) & 0xFFu) / 255.0;
        let vflags = (ext3 >> 24u) & 0xFFu;
        stylize_mode = vflags & 0x3u;
        receive_shadows = (vflags & 8u) != 0u;
    } else if (temp_norm > 0.02) {
        // Standalone bit-15 thermal splat without explicit VolumetricMedia MaterialComp
        bb_temp_k = 2600.0;
        bb_int = 1.2;
    }
    if (per_g_u8 != 128u) {
        g_fwd = clamp(((f32(per_g_u8) / 255.0) * 2.0 - 1.0) * 0.92, -0.92, 0.92);
    }

    let phase = vec4<f32>(g_fwd, g_back, lobe_blend, multi_scatter);
    let albedo = clamp(p.color_ramp.rgb * (1.0 - per_absorb * 0.55), vec3<f32>(0.02), vec3<f32>(1.0));
    let rd = select(
        normalize(world_pos - cam.eye_time.xyz),
        normalize(vec3<f32>(-cam.view[0].z, -cam.view[1].z, -cam.view[2].z)),
        cam.params.x > 0.5
    );

    var in_scatter = vec3<f32>(0.0);
    var sun_dir_w = vec3<f32>(0.4, 0.85, 0.35);
    let local_count = light_u.gi_flags.z;

    // 1. Directional Sun Light (CSM Opaque Shadow + 4-Moment MBOIT VolShadow + Dual-Lobe HG + Multi-Scatter)
    if (local_count < arrayLength(&lights)) {
        let sun_l = lights[local_count];
        if (sun_l.color_intensity.w > 1e-4) {
            sun_dir_w = normalize(sun_l.dir_type_flags.xyz);
            let cos_t = dot(rd, sun_dir_w);
            let p1 = vol_eval_dual_lobe_phase(cos_t, phase);
            let p2 = mix(p1, 1.0 / (4.0 * VOL_PI), 0.65);
            var vis = 1.0;
            if (receive_shadows) {
                vis = sample_dir_voxel_shadow_vs(world_pos, sun_dir_w) * sample_mboit_sun_vol_shadow_vs(world_pos);
            }
            let energy = vis * p1 + pow(max(vis, 0.0), 0.35) * p2 * (multi_scatter * 0.65);
            in_scatter = in_scatter + sun_l.color_intensity.rgb * energy;
        }
    }

    // 2. Clustered Local Lights (Point / Spot) + Area Lights (Rect / Disk / Tube) in 16x9x24 Froxel Grid
    let area_count = min(light_u.shadow_flags.w, 128u);
    if (local_count > 0u || area_count > 0u) {
        let c_idx = cluster_index_for_vs(uv, lin_z);
        let max_per = light_u.cluster_dims.w;
        let packed_c = cluster_counts[c_idx];
        let p_count = min(packed_c & 0xFFFFu, max_per);
        let a_count = min(packed_c >> 16u, max_per - p_count);
        let base_off = c_idx * max_per;

        for (var k = 0u; k < p_count; k = k + 1u) {
            let li = cluster_indices[base_off + k];
            if (li >= local_count) {
                continue;
            }
            let l = lights[li];
            let to_l = l.pos_inv_radius.xyz - world_pos;
            let dist_sq = dot(to_l, to_l);
            let inv_r = l.pos_inv_radius.w;
            if (dist_sq * inv_r * inv_r >= 1.0) {
                continue;
            }
            let dist = sqrt(max(dist_sq, 1e-4));
            let l_dir = to_l / dist;
            var atten = eval_local_light_attenuation(
                dist_sq,
                inv_r,
                l.color_intensity.w,
                l.spot_params.z,
                l.spot_params.w > 0.5
            );

            let packed_lt = bitcast<u32>(l.dir_type_flags.w);
            let l_kind = packed_lt & 0xFu;
            if (l_kind == 1u) {
                atten = atten * eval_spot_cone_attenuation(l_dir, l.dir_type_flags.xyz, l.spot_params.x, l.spot_params.y);
            }
            if (atten <= 1e-4) {
                continue;
            }
            var vis_l = 1.0;
            let vol_slot = (packed_lt >> 12u) & 0xFu;
            if (receive_shadows && vol_slot < 15u) {
                vis_l = sample_mboit_vol_shadow_slot_direct_vs(vol_slot, world_pos);
            }
            let cos_tl = dot(rd, l_dir);
            let p_l = mix(vol_eval_dual_lobe_phase(cos_tl, phase), 1.0 / (4.0 * VOL_PI), multi_scatter * 0.45);
            in_scatter = in_scatter + (l.color_intensity.rgb * VOL_PI) * (atten * vis_l * p_l);
        }

        if (a_count > 0u) {
            for (var k = 0u; k < a_count; k = k + 1u) {
                let ai = cluster_indices[base_off + (max_per - 1u - k)];
                if (ai >= area_count) {
                    continue;
                }
                let al = area_lights[ai];
                if (al.pos_inv_radius.w <= 0.0) {
                    continue;
                }
                let rep = eval_area_light_rep_point(al, world_pos);
                if (rep.window_atten <= 1e-5 || rep.facing <= 1e-4) {
                    continue;
                }
                let packed_a = bitcast<u32>(al.normal_packed.w);
                let shape = packed_a & 0xFu;
                let hw = al.right_half_w.w;
                let hh = al.up_half_h.w;
                let tube_r = al.area_params.x;
                var eff_area = 4.0 * hw * hh;
                if (shape == AREA_SHAPE_DISK) {
                    eff_area = VOL_PI * hw * hh;
                } else if (shape == AREA_SHAPE_TUBE) {
                    eff_area = 4.0 * hw * tube_r + VOL_PI * tube_r * tube_r;
                }
                let solid_atten = clamp((eff_area * rep.facing) / max(rep.dist * rep.dist + eff_area * 0.25, 0.08), 0.0, 2.0) * rep.window_atten;
                let cos_tl = dot(rd, rep.dir);
                let p_l = mix(vol_eval_dual_lobe_phase(cos_tl, phase), 1.0 / (4.0 * VOL_PI), multi_scatter * 0.45);
                in_scatter = in_scatter + (al.color_intensity.rgb * VOL_PI) * (solid_atten * p_l);
            }
        }
    }

    // 3. Unified Indirect GI: single 6-face L1 Surfel fetch + Sky L2 SH
    let indirect = eval_vol_splat_indirect_gi(world_pos) * vol_u.params_b.x;
    in_scatter = in_scatter + indirect;

    // 4. Physical Planck Blackbody + Emissive
    var bb_rad = vec3<f32>(0.0);
    if (bb_int > 1e-4 && bb_temp_k > 700.0) {
        let t_fac = select(1.0, temp_norm, temp_norm > 0.005);
        let eff_k = bb_temp_k * (0.45 + 0.55 * t_fac);
        if (eff_k > 750.0) {
            let bb_ramp = smoothstep(750.0, 950.0, eff_k);
            bb_rad = vol_eval_blackbody_rgb(eff_k) * bb_int * t_fac * bb_ramp;
        }
    }

    // Single-scattering albedo modulated by absorption (soot lowers scattering while raising extinction)
    let scatter_albedo = albedo / max(0.5 + 0.5 * absorb_scale, 0.5);
    var rad_total = scatter_albedo * in_scatter + emissive + bb_rad;

    // 5. Global Froxel Volumetric Fog Aerial Perspective (when enabled)
    var fog_t = 1.0;
    if ((vol_u.counts.z & 16u) != 0u) {
        let near_p = max(cam.params.y, 0.05);
        let eff_near = max(near_p, vol_u.start_params.x);
        if (lin_z > eff_near) {
            let fog_max_d = max(vol_u.params_b.y, eff_near + 0.5);
            var z_norm: f32;
            if (cam.params.x > 0.5) {
                z_norm = clamp((lin_z - eff_near) / max(fog_max_d - eff_near, 0.5), 0.0, 1.0);
            } else {
                z_norm = clamp(log(max(lin_z, eff_near) / eff_near) / log(fog_max_d / eff_near), 0.0, 1.0);
            }
            let fog_sample = textureSampleLevel(volfog_integrated_3d, linear_sampler, vec3<f32>(uv, z_norm), 0.0);
            fog_t = clamp(fog_sample.a, 0.0, 1.0);
            rad_total = rad_total * fog_t + fog_sample.rgb * (1.0 - fog_t) * 0.25;
        }
    }

    // View-space sun direction for cheap 3-op intra-splat sculptural self-shading in fragment pass
    let w_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let sun_v = normalize(w_rot * sun_dir_w);

    // Effective extinction scaled by absorption and global vol_splat_density_scale
    let eff_sigma = clamp(p.conic_opacity.w * max(absorb_scale, 0.2) * vol_splat_u.params.x, 0.0, 64.0);

    // Write shaded HDR radiance & view_pos IN-PLACE back to `projected[splat_idx]`!
    p.conic_opacity.w = eff_sigma;
    p.color_ramp = vec4<f32>(max(rad_total, vec3<f32>(0.0)), fog_t);
    p.normal_meta = vec4<f32>(view_pos.x, view_pos.y, view_pos.z, p.normal_meta.w);
    p.entity_meta.z = pack_vol_sun_meta(sun_v, stylize_mode, multi_scatter);
    projected[splat_idx] = p;
}
