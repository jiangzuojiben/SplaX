// Prepended with `common/volume_shadow.wgsl` + `common/volume_sample.wgsl`.
// Phase 3 Smolder 4-Moment MBOIT Volumetric Shadow Map Generator (`@workgroup_size(8, 8, 1)`):
// - Dispatched with `(max_slot_res / 8, max_slot_res / 8, slot_count)` so `gid.z == slot_idx`!
// - Supports Directional Sun Ortho (`proj_kind = 0`), Spot Perspective (`proj_kind = 1`),
//   and Single-Pass Omni Point Octahedral (`proj_kind = 2`, Smolder Slide 45)!
// - Writes 2 filterable Rgba16Float atlas textures (1024x512):
//     * `out_m0`:  (b0 = total optical depth, min_z, max_z, 1.0)
//     * `out_m14`: (b1, b2, b3, b4) normalized depth power moments for hardware-bilinear MBOIT!

@group(0) @binding(0) var<uniform> vol_u: VolumePassUniform;
@group(0) @binding(1) var<storage, read> volumes: array<VolumeInstanceGpu>;
@group(0) @binding(2) var<storage, read> vol_sparse_u32: array<u32>;
@group(0) @binding(3) var<storage, read> vol_shadow_slots: array<VolShadowSlotGpu>;
@group(0) @binding(4) var sim_density_3d: texture_3d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var out_m0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var out_m14: texture_storage_2d<rgba16float, write>;
// Phase C: Track B Volumetric Gaussian pre-accumulated MBOIT moments (1024x512, hardware Add/Min)
@group(0) @binding(8) var splat_shadow_m14: texture_2d<f32>;
@group(0) @binding(9) var splat_shadow_b0: texture_2d<f32>;
@group(0) @binding(10) var splat_shadow_zb: texture_2d<f32>;

fn unpack_shadow_nibble(base_word: u32, li: u32) -> f32 {
    let w = vol_sparse_u32[base_word + (li >> 3u)];
    return f32((w >> ((li & 7u) * 4u)) & 0xFu) / 15.0;
}

// Fast nearest-filtered sparse density lookup for shadow raymarching (smoothly filtered in moment space!)
fn sample_shadow_density_local(vol: VolumeInstanceGpu, lp: vec3<f32>, time: f32) -> f32 {
    if (any(abs(lp) > vec3<f32>(0.5))) {
        return 0.0;
    }
    let kind = vol.meta_flags.x;
    if (kind == VOL_SOURCE_PROCEDURAL) {
        return vol_sample_procedural(vol, lp, time).x;
    }
    if (kind == VOL_SOURCE_SPARSE_BRICK) {
        if (vol.meta_flags.w == 0u) {
            return 0.0;
        }
        let uvw = clamp(lp + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
        let vdims = vec3<f32>(f32(vol.grid_dims_a.x), f32(vol.grid_dims_a.y), f32(vol.grid_dims_a.z));
        let fcoord = clamp(uvw * vdims - vec3<f32>(0.5), vec3<f32>(0.0), vdims - vec3<f32>(1.0));
        let icoord = vec3<u32>(floor(fcoord));
        let frac = fcoord - vec3<f32>(icoord);

        let bdims = vol.grid_dims_b.xyz;
        let bcoord = min(icoord >> vec3<u32>(2u), bdims - vec3<u32>(1u));
        let ind_i = vol.sparse_offsets.y + (bcoord.z * bdims.y + bcoord.y) * bdims.x + bcoord.x;
        let brick_idx = vol_sparse_u32[ind_i];
        if (brick_idx == VOL_EMPTY_BRICK) {
            return 0.0;
        }
        let lcoord = icoord & vec3<u32>(3u);
        let d_mm = vol_sparse_u32[vol.sparse_offsets.w + brick_idx * 2u];
        let d_min = f32(d_mm & 0xFFFFu) / 65535.0;
        let d_max = f32((d_mm >> 16u) & 0xFFFFu) / 65535.0;
        let d_base = vol.grid_dims_a.w + brick_idx * 16u;
        let li000 = (lcoord.z * 5u + lcoord.y) * 5u + lcoord.x;
        let d000 = unpack_shadow_nibble(d_base, li000);
        let d100 = unpack_shadow_nibble(d_base, li000 + 1u);
        let d010 = unpack_shadow_nibble(d_base, li000 + 5u);
        let d110 = unpack_shadow_nibble(d_base, li000 + 6u);
        let d001 = unpack_shadow_nibble(d_base, li000 + 25u);
        let d101 = unpack_shadow_nibble(d_base, li000 + 26u);
        let d011 = unpack_shadow_nibble(d_base, li000 + 30u);
        let d111 = unpack_shadow_nibble(d_base, li000 + 31u);
        let d_q = mix(
            mix(mix(d000, d100, frac.x), mix(d010, d110, frac.x), frac.y),
            mix(mix(d001, d101, frac.x), mix(d011, d111, frac.x), frac.y),
            frac.z
        );
        return mix(d_min, d_max, d_q);
    }
    // DynamicSim 3D atlas (Phase 5)
    let slot = f32(min(vol.meta_flags.y, 3u));
    let uvw_local = clamp(lp + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let atlas_z = (slot + clamp(uvw_local.z, 0.015, 0.985)) * 0.25;
    return max(textureSampleLevel(sim_density_3d, linear_sampler, vec3<f32>(uvw_local.x, uvw_local.y, atlas_z), 0.0).r, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_volume_shadow_gen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot_idx = gid.z;
    if (slot_idx >= arrayLength(&vol_shadow_slots)) {
        return;
    }
    let sl = vol_shadow_slots[slot_idx];
    if (sl.slot_meta.z == 0u) {
        return;
    }
    let res = sl.slot_meta.w;
    if (gid.x >= res || gid.y >= res) {
        return;
    }

    let atlas_dims = vec2<f32>(textureDimensions(out_m0));
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f32(res);
    let atlas_px = vec2<i32>(floor((sl.atlas_rect.xy + uv * sl.atlas_rect.zw) * atlas_dims));

    let proj_kind = sl.slot_meta.y;
    var ro: vec3<f32>;
    var rd: vec3<f32>;
    var ray_len: f32;

    if (proj_kind == 2u) {
        // Single-Pass Omni Point Octahedral projection (Smolder Slide 45)
        ro = sl.light_pos_range.xyz;
        rd = vol_oct_decode(uv);
        ray_len = max(sl.light_pos_range.w, 0.2);
    } else {
        // Directional Ortho (`0`) or Spot Perspective (`1`)
        let ndc_x = uv.x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv.y * 2.0;
        let p_near4 = sl.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
        let p_far4 = sl.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
        let p_near = p_near4.xyz / max(abs(p_near4.w), 1e-5);
        let p_far = p_far4.xyz / max(abs(p_far4.w), 1e-5);
        let delta = p_far - p_near;
        ray_len = max(length(delta), 1e-3);
        ro = p_near;
        rd = delta / ray_len;
    }

    let vol_count = min(vol_u.counts.x, 32u);
    let time = vol_u.params_a.y;

    var b0 = 0.0;
    var m1 = 0.0;
    var m2 = 0.0;
    var m3 = 0.0;
    var m4 = 0.0;
    var min_z = 1.0;
    var max_z = 0.0;

    // Seed with Track B Volumetric Gaussian pre-accumulated analytical Gaussian moments (bit 5 = VOL_SPLAT_SHADOWS)!
    if ((vol_u.counts.z & 32u) != 0u) {
        let sb0 = textureLoad(splat_shadow_b0, atlas_px, 0).r;
        if (sb0 > 1e-4) {
            let sm14 = textureLoad(splat_shadow_m14, atlas_px, 0);
            let szb = textureLoad(splat_shadow_zb, atlas_px, 0);
            b0 = sb0;
            m1 = sm14.x;
            m2 = sm14.y;
            m3 = sm14.z;
            m4 = sm14.w;
            min_z = clamp(szb.x, 0.0, 1.0);
            max_z = clamp(1.0 - szb.y, min_z, 1.0);
        }
    }

    for (var vi = 0u; vi < vol_count; vi = vi + 1u) {
        let vol = volumes[vi];
        // Bit 0 of upper flags = VOL_FLAG_CAST_SHADOW
        if (((vol.meta_flags.z >> 16u) & 1u) == 0u || vol.albedo_density.w <= 1e-4) {
            continue;
        }
        let l_ro = (vol.world_to_local * vec4<f32>(ro, 1.0)).xyz;
        let l_rd = (vol.world_to_local * vec4<f32>(rd, 0.0)).xyz;
        let hit = vol_ray_unit_box(l_ro, l_rd, ray_len);
        if (hit.y <= hit.x + 1e-4) {
            continue;
        }

        let steps = 20u;
        let dt = (hit.y - hit.x) / f32(steps);
        let sigma_mul = vol.albedo_density.w * max(vol.emissive_absorb.w, 0.25);

        for (var s = 0u; s < steps; s = s + 1u) {
            let t = hit.x + (f32(s) + 0.5) * dt;
            let lp = l_ro + l_rd * t;
            let raw_d = sample_shadow_density_local(vol, lp, time);
            if (raw_d <= 1e-4) {
                continue;
            }
            let d_tau = raw_d * sigma_mul * dt;
            var z01: f32;
            if (proj_kind == 1u) {
                // Exact perspective NDC Z for Spot lights so it matches receiver clip.z/clip.w
                let wpos = ro + rd * t;
                let clip = sl.view_proj * vec4<f32>(wpos, 1.0);
                z01 = clamp(clip.z / max(abs(clip.w), 1e-5), 0.0, 1.0);
            } else {
                // Linear depth in [0, 1] for Ortho & Omni Octahedral
                z01 = clamp(t / ray_len, 0.0, 1.0);
            }
            let z2 = z01 * z01;
            b0 = b0 + d_tau;
            m1 = m1 + d_tau * z01;
            m2 = m2 + d_tau * z2;
            m3 = m3 + d_tau * z2 * z01;
            m4 = m4 + d_tau * z2 * z2;
            min_z = min(min_z, z01);
            max_z = max(max_z, z01);
        }
    }

    if (b0 > 1e-4) {
        let inv_b0 = 1.0 / b0;
        textureStore(out_m0, atlas_px, vec4<f32>(min(b0, 32.0), min_z, max_z, 1.0));
        textureStore(
            out_m14,
            atlas_px,
            vec4<f32>(m1 * inv_b0, m2 * inv_b0, m3 * inv_b0, m4 * inv_b0)
        );
    } else {
        textureStore(out_m0, atlas_px, vec4<f32>(0.0, 1.0, 0.0, 0.0));
        textureStore(out_m14, atlas_px, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    }
}
