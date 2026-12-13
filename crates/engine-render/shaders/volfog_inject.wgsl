// Prepended with `common/volume_shadow.wgsl` + `common/volume_sample.wgsl` + `common/world_rc.wgsl`.
// Phase 4 Global 80x45x64 Froxel Volumetric Fog Injection Pass (`@workgroup_size(8, 8, 4)`):
// - Perspective Log-Z / Orthographic Linear-Z dual-projection froxel world reconstruction
// - Height exponential falloff + animated 3D FBM wisp modulation
// - Full Direct Sun scattering sampled against BOTH opaque 3DGS CSM Shadows AND Phase 3 4-Moment MBOIT VolShadows (God-Rays!)
// - Full Clustered Local Light scattering (Point / Spot / Rect) + local volumetric shadows
// - Indirect GI from Sky L2 SH + 32^3 Surfel Radiance Volume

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

struct VolFogUniform {
    scatter_density: vec4<f32>, // xyz = linear scattering_color, w = base_density
    height_aniso: vec4<f32>,    // x = height_falloff, y = base_height, z = anisotropy, w = max_distance
    noise_time: vec4<f32>,      // x = noise_strength, y = ambient_intensity, z = time, w = near_plane
    dims_flags: vec4<u32>,      // x = 80, y = 45, z = 64, w = flags (bit0=on, bit1=ortho, bit2=vol_shadows, bit3=csm)
    start_params: vec4<f32>,    // x = start_distance, y = start_fade_distance, zw = 0
};

// Group 0: Uniforms + 6/8 Storage Buffers
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> fog_u: VolFogUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
@group(0) @binding(3) var<uniform> vol_u: VolumePassUniform;
@group(0) @binding(4) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(5) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(6) var<storage, read> cluster_indices: array<u32>;
@group(0) @binding(7) var<storage, read> vol_shadow_slots: array<VolShadowSlotGpu>;
@group(0) @binding(8) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(9) var<storage, read> area_lights: array<GpuAreaLight>;
@group(0) @binding(10) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;

// Group 1: 7/16 Sampled Textures + 1 Sampler + 1/4 Storage Texture
@group(1) @binding(2) var surfel_vol: texture_3d<f32>;
@group(1) @binding(3) var vol_shadow_m0_atlas: texture_2d<f32>;
@group(1) @binding(4) var vol_shadow_m14_atlas: texture_2d<f32>;
@group(1) @binding(5) var linear_sampler: sampler;
@group(1) @binding(6) var out_scatter_3d: texture_storage_3d<rgba16float, write>;
@group(1) @binding(7) var dir_cookie_tex: texture_2d<f32>;
@group(1) @binding(8) var wrc_c1_sh: texture_3d<f32>;
@group(1) @binding(9) var wrc_far_sh: texture_3d<f32>;
@group(1) @binding(10) var light_tex_array: texture_2d_array<f32>;

fn eval_dir_cookie_fog(world_pos: vec3<f32>) -> vec3<f32> {
    if (light_u.pcss_params.w < 0.5) {
        return vec3<f32>(1.0);
    }
    let raw_u = dot(world_pos, light_u.dir_cookie_right.xyz) * light_u.dir_cookie_right.w + light_u.dir_cookie_offset.x;
    let raw_v = dot(world_pos, light_u.dir_cookie_up.xyz) * light_u.dir_cookie_up.w + light_u.dir_cookie_offset.y;
    let cuv = fract(vec2<f32>(raw_u, raw_v));
    let tex_rgb = textureSampleLevel(dir_cookie_tex, linear_sampler, cuv, 0.0).rgb;
    return mix(vec3<f32>(1.0), tex_rgb, clamp(light_u.dir_cookie_offset.z, 0.0, 1.0));
}

fn fog_slice_depth(slice_frac: f32, near_p: f32, max_d: f32, is_ortho: bool) -> f32 {
    if (is_ortho) {
        return mix(near_p, max_d, slice_frac);
    }
    return near_p * pow(max(max_d / near_p, 1.01), slice_frac);
}

fn fog_reconstruct_world(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let is_ortho = cam.params.x > 0.5;

    var vx: f32;
    var vy: f32;
    if (is_ortho) {
        vx = ndc_x * (0.5 * vw / fx);
        vy = ndc_y * (0.5 * vh / fy);
    } else {
        vx = (ndc_x * 0.5 * vw / fx) * linear_depth;
        vy = (ndc_y * 0.5 * vh / fy) * linear_depth;
    }
    let view_p = vec3<f32>(vx, vy, -linear_depth);
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t = cam.view[3].xyz;
    return transpose(r) * (view_p - t);
}

fn fog_sample_dir_bvh_shadow(world_pos: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    if ((fog_u.dims_flags.w & 8u) == 0u || (light_u.shadow_flags.x & 2u) == 0u) {
        return 1.0;
    }
    let node_count = u32(max(light_u.dir_shadow_splits.x, 0.0));
    if (node_count == 0u) {
        return 1.0;
    }
    let inv_rd = safe_inv_dir(sun_dir);
    let t_max = 128.0;

    var stack: array<u32, 32>;
    var sp = 0u;
    let root = bvh_nodes[0u];
    let root_hit = ray_aabb_slab(world_pos, inv_rd, root.aabb_min, root.aabb_max, 0.02, t_max);
    if (root_hit.x <= root_hit.y) {
        stack[0u] = 0u;
        sp = 1u;
    }

    var trans = 1.0;
    while (sp > 0u) {
        sp = sp - 1u;
        let idx = stack[sp];
        if (idx >= node_count) {
            continue;
        }
        let node = bvh_nodes[idx];
        let is_leaf = (node.node_meta & 0x80000000u) != 0u;
        if (is_leaf) {
            let hit = ray_aabb_slab(world_pos, inv_rd, node.aabb_min, node.aabb_max, 0.02, t_max);
            if (hit.x <= hit.y) {
                let max_op = f32(node.node_meta & 0xFFu) / 255.0;
                trans = trans * (1.0 - clamp(max_op * 1.05, 0.0, 1.0));
                if (trans < 0.03) {
                    return 0.0;
                }
            }
        } else {
            let left_idx = node.left_or_cluster;
            let right_idx = left_idx + 1u;
            var hit_l = vec2<f32>(1.0, 0.0);
            var hit_r = vec2<f32>(1.0, 0.0);
            if (left_idx < node_count) {
                let nl = bvh_nodes[left_idx];
                hit_l = ray_aabb_slab(world_pos, inv_rd, nl.aabb_min, nl.aabb_max, 0.02, t_max);
            }
            if (right_idx < node_count) {
                let nr = bvh_nodes[right_idx];
                hit_r = ray_aabb_slab(world_pos, inv_rd, nr.aabb_min, nr.aabb_max, 0.02, t_max);
            }
            let ok_l = hit_l.x <= hit_l.y;
            let ok_r = hit_r.x <= hit_r.y;
            if (ok_l && ok_r) {
                if (hit_l.x < hit_r.x) {
                    if (sp + 1u < 32u) { stack[sp] = right_idx; sp = sp + 1u; }
                    if (sp + 1u < 32u) { stack[sp] = left_idx; sp = sp + 1u; }
                } else {
                    if (sp + 1u < 32u) { stack[sp] = left_idx; sp = sp + 1u; }
                    if (sp + 1u < 32u) { stack[sp] = right_idx; sp = sp + 1u; }
                }
            } else if (ok_l && sp + 1u < 32u) {
                stack[sp] = left_idx; sp = sp + 1u;
            } else if (ok_r && sp + 1u < 32u) {
                stack[sp] = right_idx; sp = sp + 1u;
            }
        }
    }
    return clamp(trans, 0.0, 1.0);
}

fn fog_sample_vol_shadow_slot_direct(vol_slot: u32, world_pos: vec3<f32>) -> f32 {
    if (vol_slot >= 15u || (fog_u.dims_flags.w & 4u) == 0u || (vol_u.counts.z & 4u) == 0u) {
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

// O(1) fast-path Sun Volumetric Shadow lookup (Sun Ortho slot is always at slot 0 with meta.x == 0xFFFFu)
fn fog_sample_sun_vol_shadow(world_pos: vec3<f32>) -> f32 {
    if ((fog_u.dims_flags.w & 4u) == 0u || (vol_u.counts.z & 4u) == 0u || arrayLength(&vol_shadow_slots) == 0u) {
        return 1.0;
    }
    let sl = vol_shadow_slots[0u];
    if (sl.slot_meta.z == 0u || sl.slot_meta.x != 0xFFFFu) {
        return 1.0;
    }
    return fog_sample_vol_shadow_slot_direct(0u, world_pos);
}

fn fog_sample_vol_shadow(light_idx: u32, world_pos: vec3<f32>) -> f32 {
    if ((fog_u.dims_flags.w & 4u) == 0u || (vol_u.counts.z & 4u) == 0u) {
        return 1.0;
    }
    let slot_count = arrayLength(&vol_shadow_slots);
    for (var i = 0u; i < min(slot_count, 14u); i = i + 1u) {
        let sl = vol_shadow_slots[i];
        if (sl.slot_meta.z == 0u || sl.slot_meta.x != light_idx) {
            continue;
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
                continue;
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
    return 1.0;
}

fn fog_cluster_id(uv: vec2<f32>, linear_depth: f32) -> u32 {
    let nx = light_u.cluster_dims.x;
    let ny = light_u.cluster_dims.y;
    let nz = light_u.cluster_dims.z;
    let cx = min(u32(clamp(uv.x, 0.0, 0.9999) * f32(nx)), nx - 1u);
    let cy = min(u32(clamp(uv.y, 0.0, 0.9999) * f32(ny)), ny - 1u);
    let near_p = max(cam.params.y, 1e-3);
    let far_p = max(cam.params.z, near_p + 0.1);
    var cz_f: f32;
    if (cam.params.x > 0.5) {
        cz_f = clamp((linear_depth - near_p) / (far_p - near_p), 0.0, 0.9999) * f32(nz);
    } else {
        cz_f = clamp(log(max(linear_depth, near_p) / near_p) / log(far_p / near_p), 0.0, 0.9999) * f32(nz);
    }
    let cz = min(u32(cz_f), nz - 1u);
    return (cz * ny + cy) * nx + cx;
}

@compute @workgroup_size(8, 8, 4)
fn cs_volfog_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fdims = fog_u.dims_flags.xyz;
    if (gid.x >= fdims.x || gid.y >= fdims.y || gid.z >= fdims.z) {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(fdims.xy);
    let slice_frac = (f32(gid.z) + 0.5) / f32(fdims.z);
    let near_p = max(fog_u.noise_time.w, 0.05);
    let eff_near = max(near_p, fog_u.start_params.x);
    let max_d = max(fog_u.height_aniso.w, eff_near + 0.5);
    let is_ortho = (fog_u.dims_flags.w & 2u) != 0u;
    let lin_z = fog_slice_depth(slice_frac, eff_near, max_d, is_ortho);

    let wpos = fog_reconstruct_world(uv, lin_z);
    let base_density = max(fog_u.scatter_density.w, 0.0);
    let height_falloff = max(fog_u.height_aniso.x, 0.0);
    let base_height = fog_u.height_aniso.y;
    let aniso = clamp(fog_u.height_aniso.z, -0.85, 0.85);
    let noise_strength = clamp(fog_u.noise_time.x, 0.0, 1.0);
    let ambient_int = max(fog_u.noise_time.y, 0.0);
    let time = fog_u.noise_time.z;

    let h_atten = exp(-max(wpos.y - base_height, 0.0) * height_falloff);
    var noise_mod = 1.0;
    if (noise_strength > 1e-3) {
        let n = vol_fbm3(wpos * 0.35 + vec3<f32>(time * 0.14, -time * 0.04, time * 0.09), 2u);
        noise_mod = mix(1.0, 0.40 + 1.15 * n, noise_strength);
    }
    var fade_mod = 1.0;
    let fade_dist = fog_u.start_params.y;
    if (fade_dist > 1e-4) {
        fade_mod = smoothstep(eff_near, eff_near + fade_dist, lin_z);
    }
    let density = base_density * h_atten * noise_mod * fade_mod;
    if (density <= 1e-5) {
        textureStore(out_scatter_3d, vec3<i32>(gid), vec4<f32>(0.0));
        return;
    }

    // View ray from camera toward froxel center
    var rd: vec3<f32>;
    if (is_ortho) {
        rd = normalize(vec3<f32>(-cam.view[0].z, -cam.view[1].z, -cam.view[2].z));
    } else {
        rd = normalize(wpos - cam.eye_time.xyz);
    }

    var in_light = vec3<f32>(0.0);
    let local_count = light_u.gi_flags.z;

    // 1. Directional Sun + Opaque CSM Shadow + Phase 3 4-Moment MBOIT Volumetric Shadow (God-Rays!)
    if (local_count < arrayLength(&lights)) {
        let sun_l = lights[local_count];
        if (sun_l.color_intensity.w > 1e-4) {
            let sun_dir = normalize(sun_l.dir_type_flags.xyz);
            let cos_t = dot(rd, sun_dir);
            let phase = vol_eval_hg(cos_t, aniso);
            let csm_vis = fog_sample_dir_bvh_shadow(wpos, sun_dir);
            let vol_vis = fog_sample_sun_vol_shadow(wpos);
            let cookie_tint = eval_dir_cookie_fog(wpos);
            in_light = in_light + sun_l.color_intensity.rgb * cookie_tint * (csm_vis * vol_vis * phase);
        }
    }

    // 2. Clustered Local Lights (Point / Spot) + Area Lights (Rect / Disk / Tube) + Local Volumetric Shadows
    let area_count = light_u.shadow_flags.w;
    if (local_count > 0u || area_count > 0u) {
        let cid = fog_cluster_id(uv, lin_z);
        let max_per = light_u.cluster_dims.w;
        let packed_c = cluster_counts[cid];
        let p_count = min(packed_c & 0xFFFFu, max_per);
        let a_count = min(packed_c >> 16u, max_per - p_count);
        let base_off = cid * max_per;

        for (var k = 0u; k < p_count; k = k + 1u) {
            let li = cluster_indices[base_off + k];
            if (li >= local_count) {
                continue;
            }
            let l = lights[li];
            let to_l = l.pos_inv_radius.xyz - wpos;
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

            let packed = bitcast<u32>(l.dir_type_flags.w);
            let l_kind = packed & 0xFu;
            var gobo_tint = vec3<f32>(1.0);
            if (l_kind == 1u) {
                atten = atten * eval_spot_cone_attenuation(l_dir, l.dir_type_flags.xyz, l.spot_params.x, l.spot_params.y);
                if (atten > 1e-5) {
                    gobo_tint = eval_spot_gobo(light_tex_array, linear_sampler, l.dir_type_flags.xyz, -l_dir, l.spot_params.x, packed, 1.5);
                }
            }
            if (atten <= 1e-5 || dot(gobo_tint, gobo_tint) <= 1e-7) {
                continue;
            }
            let vol_slot = (packed >> 12u) & 0xFu;
            let l_vis = fog_sample_vol_shadow_slot_direct(vol_slot, wpos);
            let phase = vol_eval_hg(dot(rd, l_dir), aniso);
            in_light = in_light + (l.color_intensity.rgb * gobo_tint * VOL_PI) * (atten * l_vis * phase);
        }

        if (a_count > 0u) {
            let area_len = arrayLength(&area_lights);
            for (var k = 0u; k < a_count; k = k + 1u) {
                let ai = cluster_indices[base_off + (max_per - 1u - k)];
                if (ai >= area_len) {
                    continue;
                }
                let al = area_lights[ai];
                if (al.pos_inv_radius.w <= 0.0) {
                    continue;
                }
                let rep = eval_area_light_rep_point(al, wpos);
                if (rep.window_atten <= 1e-5 || rep.facing <= 1e-4) {
                    continue;
                }
                let packed = bitcast<u32>(al.normal_packed.w);
                let shape = packed & 0xFu;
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
                let vol_slot = (packed >> 12u) & 0xFu;
                let l_vis = fog_sample_vol_shadow_slot_direct(vol_slot, wpos);
                let phase = vol_eval_hg(dot(rd, rep.dir), aniso);
                let tex_rgb = eval_area_light_coarse_tex(light_tex_array, linear_sampler, al, rep.rep_pos, 5.0);
                in_light = in_light + (al.color_intensity.rgb * tex_rgb * VOL_PI) * (solid_atten * l_vis * phase);
            }
        }
    }

    // 3. Ambient Sky L2 SH (DC) + Directional L1 Surfel GI (skip 6-fetch `sample_surfel_l1_fog` when RC coverage >= 0.99!)
    let show_sky = (light_u.debug_flags.x & 4u) != 0u;
    let show_vct = (light_u.debug_flags.x & 8u) != 0u;
    var sky_amb = vec3<f32>(0.0);
    if (show_sky && light_u.sky_zenith.w > 1e-4) {
        sky_amb = max(vec3<f32>(light_u.sky_sh[0].w, light_u.sky_sh[1].w, light_u.sky_sh[2].w), vec3<f32>(0.0));
    }

    let wrc_active = (wrc_u.screen_meta.w & 1u) != 0u;
    let far_valid = (wrc_u.screen_meta.w & 2u) != 0u && wrc_u.far_bounds.w > 1e-4;
    let near_cov = select(0.0, wrc_bounds_coverage(wpos, wrc_u.bounds), wrc_active);
    let far_cov = select(0.0, wrc_bounds_coverage_margin(wpos, wrc_u.far_bounds, 0.04), wrc_active && far_valid);
    let total_rc_cov = max(near_cov, far_cov);
    let use_rc = total_rc_cov > 0.05 && light_u.gi_flags.y >= 2u;

    var eff_sky_occ = 0.0;
    var eff_irrad_dc = vec3<f32>(0.0);
    var eff_dom_dir = vec3<f32>(0.0, 1.0, 0.0);

    // Skip expensive 6-face 3D surfel fetch whenever World RC completely covers this froxel (`total_rc_cov >= 0.99`)
    if (!(use_rc && total_rc_cov >= 0.99) && (show_sky || (show_vct && light_u.gi_flags.y >= 1u))) {
        let l1_gi = sample_surfel_l1_fog(surfel_vol, linear_sampler, wpos, 1.5, light_u.surfel_cascades);
        eff_sky_occ = clamp(l1_gi.sky_occ, 0.0, 1.0);
        eff_irrad_dc = l1_gi.irrad_dc * light_u.gi_weights.x;
        eff_dom_dir = l1_gi.dom_dir;
    }

    if (use_rc) {
        var rc_sh = GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        if (near_cov >= 0.99) {
            rc_sh = sample_wrc_c1_sh(wrc_c1_sh, linear_sampler, wpos, wrc_u.bounds);
        } else if (near_cov > 1e-4 && far_cov > 1e-4) {
            let n_sh = sample_wrc_c1_sh(wrc_c1_sh, linear_sampler, wpos, wrc_u.bounds);
            let f_sh = sample_wrc_c1_sh(wrc_far_sh, linear_sampler, wpos, wrc_u.far_bounds);
            rc_sh = mix_geomerics_l1(f_sh, n_sh, near_cov);
        } else if (far_cov > 1e-4) {
            rc_sh = sample_wrc_c1_sh(wrc_far_sh, linear_sampler, wpos, wrc_u.far_bounds);
        } else {
            rc_sh = sample_wrc_c1_sh(wrc_c1_sh, linear_sampler, wpos, wrc_u.bounds);
        }
        let rc_dom = rc_sh.sh1.xyz * 0.2126 + rc_sh.sh2.xyz * 0.7152 + rc_sh.sh3.xyz * 0.0722;
        let rc_dir = select(eff_dom_dir, normalize(rc_dom), dot(rc_dom, rc_dom) > 1e-6);
        let rc_occ = clamp(1.0 - rc_sh.sh0.w, 0.0, 1.0);
        if (total_rc_cov >= 0.99) {
            eff_sky_occ = rc_occ;
            eff_irrad_dc = rc_sh.sh0.rgb;
            eff_dom_dir = rc_dir;
        } else {
            eff_sky_occ = mix(eff_sky_occ, rc_occ, total_rc_cov);
            eff_irrad_dc = mix(eff_irrad_dc, rc_sh.sh0.rgb, total_rc_cov);
            eff_dom_dir = normalize(mix(eff_dom_dir, rc_dir, total_rc_cov));
        }
    }

    sky_amb = sky_amb * (1.0 - eff_sky_occ);
    var surfel_gi = vec3<f32>(0.0);
    if (show_vct && light_u.gi_flags.y >= 1u) {
        let phase_gi = vol_eval_hg(dot(rd, eff_dom_dir), aniso * 0.5);
        surfel_gi = eff_irrad_dc * mix(0.65, 1.35 * phase_gi * 4.0, clamp(length(eff_dom_dir), 0.0, 1.0));
    }
    in_light = in_light + (sky_amb + surfel_gi) * ambient_int;

    let scatter_rgb = in_light * fog_u.scatter_density.rgb * density;
    textureStore(out_scatter_3d, vec3<i32>(gid), vec4<f32>(scatter_rgb, density));
}
