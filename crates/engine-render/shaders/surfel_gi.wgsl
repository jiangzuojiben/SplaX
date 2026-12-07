// Prepended with `common/pbr_brdf.wgsl` (provides `MaterialGpu`, `PI`, `INV_PI`, etc.).
// D2 — 3DGS Surfel-Injected Radiance Volume (32^3 x 4 mips Rgba16Float)
// Streams active splats (including dynamic MPM particles!) into a fixed-point atomic accumulation
// grid, resolves multi-bounce radiance + voxel density into mip 0, and builds 16^3 -> 8^3 -> 4^3 mips.

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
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
    surfel_bounds: vec4<f32>, // xyz = grid_min, w = grid_size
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
};

struct GpuLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_type_flags: vec4<f32>,
    spot_params: vec4<f32>,
};

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>,
    tint_material: vec4<f32>,
};

const SURFEL_DIM: u32 = 32u;
const SURFEL_VOXELS: u32 = 32768u;
const FIXED_SCALE: f32 = 256.0;

@group(0) @binding(0) var<uniform> style: StyleUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(5) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(6) var<storage, read_write> surfel_accum: array<atomic<u32>>;
@group(0) @binding(7) var dir_shadow_map: texture_depth_2d;
@group(0) @binding(8) var shadow_cmp_sampler: sampler_comparison;
@group(0) @binding(9) var surfel_vol_prev: texture_3d<f32>;
@group(0) @binding(10) var linear_sampler: sampler;
@group(0) @binding(11) var surfel_vol_dst: texture_storage_3d<rgba16float, write>;
@group(0) @binding(12) var<storage, read> lights: array<GpuLight>;

fn srgb_scalar_to_lin(s: f32) -> f32 {
    if (s <= 0.04045) {
        return s / 12.92;
    }
    return pow((s + 0.055) / 1.055, 2.4);
}

fn unpack_snorm8_gi(byte_val: u32) -> f32 {
    let signed_val = i32(byte_val << 24u) >> 24;
    return clamp(f32(signed_val) / 127.0, -1.0, 1.0);
}

fn eval_sky_sh_diffuse_gi(n: vec3<f32>) -> vec3<f32> {
    let n4 = vec4<f32>(n, 1.0);
    var rgb = vec3<f32>(
        dot(light_u.sky_sh[0], n4),
        dot(light_u.sky_sh[1], n4),
        dot(light_u.sky_sh[2], n4)
    );
    let vb = n.xyzz * n.yzzx;
    rgb = rgb + vec3<f32>(
        dot(light_u.sky_sh[3], vb),
        dot(light_u.sky_sh[4], vb),
        dot(light_u.sky_sh[5], vb)
    );
    let vc = n.x * n.x - n.y * n.y;
    rgb = rgb + light_u.sky_sh[6].rgb * vc;
    return max(rgb, vec3<f32>(0.0));
}

fn sample_dir_shadow_surfel(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    if (light_u.shadow_flags.x == 0u) {
        return 1.0;
    }
    let biased = world_pos + normal * max(light_u.shadow_params.y * 2.0, 0.03);
    let clip0 = light_u.dir_shadow_vp[0] * vec4<f32>(biased, 1.0);
    let ndc0 = clip0.xyz / max(abs(clip0.w), 1e-5);
    let uv0 = vec2<f32>(ndc0.x * 0.5 + 0.5, 0.5 - ndc0.y * 0.5);
    if (uv0.x >= 0.02 && uv0.x <= 0.98 && uv0.y >= 0.02 && uv0.y <= 0.98 && ndc0.z >= 0.0 && ndc0.z <= 1.0) {
        let atlas_uv = vec2<f32>(uv0.x * 0.5, uv0.y);
        return textureSampleCompareLevel(
            dir_shadow_map,
            shadow_cmp_sampler,
            atlas_uv,
            clamp(ndc0.z - light_u.shadow_params.x * 1.5, 0.0, 1.0)
        );
    }
    if (light_u.shadow_flags.z > 1u) {
        let clip1 = light_u.dir_shadow_vp[1] * vec4<f32>(biased, 1.0);
        let ndc1 = clip1.xyz / max(abs(clip1.w), 1e-5);
        let uv1 = vec2<f32>(ndc1.x * 0.5 + 0.5, 0.5 - ndc1.y * 0.5);
        if (uv1.x >= 0.02 && uv1.x <= 0.98 && uv1.y >= 0.02 && uv1.y <= 0.98 && ndc1.z >= 0.0 && ndc1.z <= 1.0) {
            let atlas_uv = vec2<f32>(0.5 + uv1.x * 0.5, uv1.y);
            return textureSampleCompareLevel(
                dir_shadow_map,
                shadow_cmp_sampler,
                atlas_uv,
                clamp(ndc1.z - light_u.shadow_params.x * 2.0, 0.0, 1.0)
            );
        }
    }
    return 1.0;
}

@compute @workgroup_size(64)
fn cs_surfel_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= SURFEL_VOXELS * 4u) {
        return;
    }
    atomicStore(&surfel_accum[idx], 0u);
}

@compute @workgroup_size(256)
fn cs_surfel_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total_n = style.counts_debug.x;
    if (idx >= total_n) {
        return;
    }

    let s = raw_splats[idx];
    let inst_idx = splat_instance_ids[idx];
    let inst = instances[inst_idx];
    let inst_flags = inst.entity_id_flags.z;
    if ((inst_flags & 1u) == 0u) {
        return;
    }

    var meta_bits = bitcast<u32>(s.cov1_kind.w);
    var mat_id = inst.entity_id_flags.w;
    if ((inst_flags & 16u) != 0u) {
        let local_slot = ((meta_bits >> 19u) & 0x1Fu) | (((meta_bits >> 26u) & 0x3Fu) << 5u);
        mat_id = mat_id + local_slot;
    }
    let mat_len = arrayLength(&materials);
    if (mat_id >= mat_len) {
        mat_id = 0u;
    }
    let mat = materials[mat_id];
    let mat_flags = (mat.packed_ext.x >> 30u) & 0x3u;
    let mat_ext_flags = (mat.packed_ext.z >> 16u) & 0xFFFFu;
    let override_meta = (mat_ext_flags & 1u) != 0u;
    let mat_tint_override = (mat_flags & 2u) != 0u;

    var opacity = s.pos_density.w;
    if ((inst_flags & 8u) != 0u) {
        opacity = clamp(opacity * inst.tint_material.w, 0.0, 1.0);
    } else if (override_meta) {
        opacity = clamp(mat.base_color_opacity.w, 0.0, 1.0);
    }
    if (opacity < 0.08) {
        return;
    }

    let is_world_live = (inst_flags & 2u) != 0u;
    var world_pos = s.pos_density.xyz;
    let a_mat = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    if (!is_world_live) {
        world_pos = (inst.model * vec4<f32>(world_pos, 1.0)).xyz;
    }
    let na_bits = bitcast<u32>(s.anim_extra.w);
    let anim_mode = (na_bits >> 24u) & 0xFFu;
    if (style.counts_debug.w != 0u && anim_mode != 0u) {
        world_pos = evaluate_splat_animation(world_pos, s.anim_extra, anim_mode, light_u.dir_cookie_offset.w);
    }

    let grid_min = light_u.surfel_bounds.xyz;
    let grid_size = max(light_u.surfel_bounds.w, 1.0);
    let uvw = (world_pos - grid_min) / grid_size;
    if (any(uvw < vec3<f32>(0.0)) || any(uvw >= vec3<f32>(1.0))) {
        return;
    }

    // World normal
    var n = vec3<f32>(
        unpack_snorm8_gi(na_bits & 0xFFu),
        unpack_snorm8_gi((na_bits >> 8u) & 0xFFu),
        unpack_snorm8_gi((na_bits >> 16u) & 0xFFu)
    );
    if (dot(n, n) < 1e-4) {
        n = vec3<f32>(0.0, 1.0, 0.0);
    } else {
        n = normalize(n);
    }
    if (!is_world_live) {
        let c0 = cross(a_mat[1], a_mat[2]);
        let c1 = cross(a_mat[2], a_mat[0]);
        let c2 = cross(a_mat[0], a_mat[1]);
        let wn = mat3x3<f32>(c0, c1, c2) * n;
        if (dot(wn, wn) > 1e-10) {
            n = normalize(wn);
        }
    }

    // Linear base color
    let col_bits = bitcast<u32>(s.cov0_color.w);
    var albedo = vec3<f32>(
        srgb_scalar_to_lin(f32(col_bits & 0xFFu) / 255.0),
        srgb_scalar_to_lin(f32((col_bits >> 8u) & 0xFFu) / 255.0),
        srgb_scalar_to_lin(f32((col_bits >> 16u) & 0xFFu) / 255.0)
    );
    if ((inst_flags & 4u) != 0u) {
        albedo = inst.tint_material.rgb;
    } else if (mat_tint_override) {
        albedo = mat.base_color_opacity.rgb;
    }

    let metallic = clamp(mat.pbr_params.x, 0.0, 1.0);
    let diffuse_albedo = albedo * (1.0 - metallic);
    let emissive = mat.emissive_sss.xyz;

    // Direct sun + local lights bounce + sky ambient + previous-frame secondary multi-bounce!
    let sun_dir = normalize(style.sun_relight.xyz);
    let nol = max(dot(n, sun_dir), 0.0);
    let shadow_vis = sample_dir_shadow_surfel(world_pos, n);
    let sun_rad = style.sun_color.rgb * style.sun_color.w * PI;
    var direct_bounce = diffuse_albedo * INV_PI * sun_rad * nol * shadow_vis;

    let local_bounce_n = min(light_u.gi_flags.z, min(8u, arrayLength(&lights)));
    for (var li = 0u; li < local_bounce_n; li = li + 1u) {
        let l = lights[li];
        let inv_r = l.pos_inv_radius.w;
        if (inv_r <= 0.0) {
            continue;
        }
        let packed = bitcast<u32>(l.dir_type_flags.w);
        let kind = packed & 0xFu;
        let to_l = l.pos_inv_radius.xyz - world_pos;
        let dist_sq = dot(to_l, to_l);
        if (dist_sq * inv_r * inv_r >= 1.0) {
            continue;
        }
        let dist = sqrt(max(dist_sq, 1e-6));
        let l_dir = to_l / dist;
        let l_nol = max(dot(n, l_dir), 0.0);
        if (l_nol <= 1e-4) {
            continue;
        }
        var atten = eval_local_light_attenuation(
            dist_sq,
            inv_r,
            l.color_intensity.w,
            l.spot_params.z,
            l.spot_params.w > 0.5
        );
        if (kind == 1u) {
            atten = atten * eval_spot_cone_attenuation(l_dir, l.dir_type_flags.xyz, l.spot_params.x, l.spot_params.y);
        } else if (kind == 2u) {
            atten = atten * eval_rect_light_facing(l_dir, l.dir_type_flags.xyz);
        }
        if (atten > 1e-5) {
            direct_bounce = direct_bounce + diffuse_albedo * l.color_intensity.rgb * (atten * l_nol);
        }
    }

    // Sample previous frame's coarser radiance mip along normal for stable multi-bounce GI
    let bounce_uvw = clamp(uvw + n * (1.5 / f32(SURFEL_DIM)), vec3<f32>(0.02), vec3<f32>(0.98));
    let prev_rad = textureSampleLevel(surfel_vol_prev, linear_sampler, bounce_uvw, 1.0).rgb;
    let sky_bounce = eval_sky_sh_diffuse_gi(n);
    let multi_bounce = diffuse_albedo * (prev_rad * 0.55 + sky_bounce);

    // Optional saturation boost for vivid pixel-art bounce light
    var surfel_rad = max(direct_bounce + multi_bounce + emissive, vec3<f32>(0.0));
    let lum = dot(surfel_rad, vec3<f32>(0.2126, 0.7152, 0.0722));
    surfel_rad = max(mix(vec3<f32>(lum), surfel_rad, light_u.ao_gi_params.w), vec3<f32>(0.0));
    surfel_rad = min(surfel_rad, vec3<f32>(12.0));

    let vcoord = clamp(vec3<u32>(floor(uvw * f32(SURFEL_DIM))), vec3<u32>(0u), vec3<u32>(SURFEL_DIM - 1u));
    let flat_id = (vcoord.z * SURFEL_DIM * SURFEL_DIM + vcoord.y * SURFEL_DIM + vcoord.x) * 4u;

    let w = clamp(opacity, 0.1, 1.0);
    let qr = u32(clamp(surfel_rad.r * w * FIXED_SCALE, 0.0, 65535.0));
    let qg = u32(clamp(surfel_rad.g * w * FIXED_SCALE, 0.0, 65535.0));
    let qb = u32(clamp(surfel_rad.b * w * FIXED_SCALE, 0.0, 65535.0));
    let qw = u32(clamp(w * FIXED_SCALE, 1.0, 65535.0));

    atomicAdd(&surfel_accum[flat_id + 0u], qr);
    atomicAdd(&surfel_accum[flat_id + 1u], qg);
    atomicAdd(&surfel_accum[flat_id + 2u], qb);
    atomicAdd(&surfel_accum[flat_id + 3u], qw);
}

@compute @workgroup_size(4, 4, 4)
fn cs_surfel_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= vec3<u32>(SURFEL_DIM))) {
        return;
    }
    let flat_id = (gid.z * SURFEL_DIM * SURFEL_DIM + gid.y * SURFEL_DIM + gid.x) * 4u;
    let qr = f32(atomicLoad(&surfel_accum[flat_id + 0u]));
    let qg = f32(atomicLoad(&surfel_accum[flat_id + 1u]));
    let qb = f32(atomicLoad(&surfel_accum[flat_id + 2u]));
    let qw = f32(atomicLoad(&surfel_accum[flat_id + 3u]));

    let prev = textureLoad(surfel_vol_prev, vec3<i32>(gid), 0);
    let first_frame = light_u.sky_ground.w < 1.5;

    var cur_rad = vec3<f32>(0.0);
    var cur_den = 0.0;
    if (qw > 0.5) {
        cur_rad = vec3<f32>(qr, qg, qb) / qw;
        // 3-4 splats in a voxel saturates opacity/density cleanly for VCT & Voxel AO
        cur_den = clamp((qw / FIXED_SCALE) * 0.28, 0.0, 1.0);
    }

    let rad_alpha = select(0.42, 1.0, first_frame);
    let den_alpha = select(0.75, 1.0, first_frame);
    let out_rad = mix(prev.rgb, cur_rad, rad_alpha);
    let out_den = mix(prev.a, cur_den, den_alpha);

    textureStore(surfel_vol_dst, vec3<i32>(gid), vec4<f32>(out_rad, out_den));
}

@compute @workgroup_size(4, 4, 4)
fn cs_surfel_mipgen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(surfel_vol_dst);
    if (any(gid >= dst_dims)) {
        return;
    }
    let src_dims = vec3<i32>(textureDimensions(surfel_vol_prev, 0));
    let base = vec3<i32>(gid) * 2;
    var sum_rad = vec3<f32>(0.0);
    var sum_den = 0.0;
    var sum_w = 0.0;

    for (var dz = 0; dz < 2; dz = dz + 1) {
        for (var dy = 0; dy < 2; dy = dy + 1) {
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let p = clamp(base + vec3<i32>(dx, dy, dz), vec3<i32>(0), src_dims - vec3<i32>(1));
                let s = textureLoad(surfel_vol_prev, p, 0);
                // Density-weighted radiance average avoids bleeding empty black voxels into lit surfels
                sum_rad = sum_rad + s.rgb * s.a;
                sum_w = sum_w + s.a;
                sum_den = sum_den + s.a;
            }
        }
    }

    let avg_den = clamp(sum_den * 0.22, 0.0, 1.0);
    let avg_rad = select(vec3<f32>(0.0), sum_rad / max(sum_w, 1e-4), sum_w > 1e-4);
    textureStore(surfel_vol_dst, vec3<i32>(gid), vec4<f32>(avg_rad, avg_den));
}
