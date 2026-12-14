// Prepended with `common/pbr_brdf.wgsl` + `common/surfel_clipmap.wgsl` + `common/world_rc.wgsl`.
// M1 — 3-Cascade x 32^3 x 6-Face Anisotropic Clipmap Surfel Radiance Volume
// Stored in a single 96x64x96 x 4 mips Rgba16Float 3D texture (premultiplied radiance*opacity, opacity).
// 100% deterministic (zero frame jitter), 2x2 tangent-plane splat footprint (zero thin-wall normal bleed),
// wide anisotropic hemisphere multi-bounce + true enclosed sky visibility (zero indoor sky leak).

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
const SURFEL_CASCADES: u32 = 4u;
const SURFEL_FACES: u32 = 6u;
const SURFEL_VOXELS_PER_FACE: u32 = 32768u;
const SURFEL_U32S_PER_CASCADE: u32 = SURFEL_FACES * SURFEL_VOXELS_PER_FACE * 4u; // 786432
const SURFEL_TOTAL_DIRECTED: u32 = 786432u;
const FIXED_SCALE: f32 = 256.0;

@group(0) @binding(0) var<uniform> style: StyleUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(5) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(6) var<storage, read_write> surfel_accum: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;
@group(0) @binding(9) var surfel_vol_prev: texture_3d<f32>;
@group(0) @binding(10) var linear_sampler: sampler;
@group(0) @binding(11) var surfel_vol_dst: texture_storage_3d<rgba16float, write>;
@group(0) @binding(12) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(13) var wrc_c1_sh_prev: texture_3d<f32>;
@group(0) @binding(14) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(15) var wrc_far_sh_prev: texture_3d<f32>;
@group(0) @binding(16) var<storage, read> area_lights: array<GpuAreaLight>;
@group(0) @binding(17) var light_tex_array: texture_2d_array<f32>;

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

fn unpack_oct12_normal_gi(bits: u32) -> vec3<f32> {
    let qx = clamp((f32(bits & 0xFFFu) - 2047.0) * (1.0 / 2047.0), -1.0, 1.0);
    let qy = clamp((f32((bits >> 12u) & 0xFFFu) - 2047.0) * (1.0 / 2047.0), -1.0, 1.0);
    var vx = qx;
    var vy = qy;
    let vz = 1.0 - abs(vx) - abs(vy);
    if (vz < 0.0) {
        let fx = (1.0 - abs(vy)) * select(-1.0, 1.0, vx >= 0.0);
        let fy = (1.0 - abs(vx)) * select(-1.0, 1.0, vy >= 0.0);
        vx = fx;
        vy = fy;
    }
    let n = vec3<f32>(vx, vy, vz);
    return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-6);
}

fn surfel_hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn eval_sky_sh_diffuse_gi(n: vec3<f32>) -> vec3<f32> {
    if ((light_u.debug_flags.x & 4u) == 0u || light_u.sky_zenith.w <= 1e-4) {
        return vec3<f32>(0.0);
    }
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

fn sample_dir_shadow_surfel(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    if ((light_u.shadow_flags.x & 2u) == 0u) {
        return 1.0;
    }
    let node_count = u32(max(light_u.dir_shadow_splits.x, 0.0));
    if (node_count == 0u) {
        return 1.0;
    }
    let local_vox = surfel_local_voxel_size(world_pos, light_u.surfel_cascades);
    let ro = world_pos + normal * max(local_vox * 0.55, 0.05);
    let inv_rd = safe_inv_dir(sun_dir);
    let t_max = 96.0;

    var stack: array<u32, 32>;
    var sp = 0u;
    let root = bvh_nodes[0u];
    let root_hit = ray_aabb_slab(ro, inv_rd, root.aabb_min, root.aabb_max, 0.0, t_max);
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
            let hit = ray_aabb_slab(ro, inv_rd, node.aabb_min, node.aabb_max, 0.0, t_max);
            // Skip self-containing cluster AABB (`hit.x <= 1e-3`) so walls do not self-occlude bounce GI
            if (hit.x <= hit.y && hit.x > 0.02) {
                let max_op = f32(node.node_meta & 0xFFu) / 255.0;
                trans = trans * (1.0 - clamp(max_op * 1.05, 0.0, 1.0));
                if (trans < 0.04) {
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
                hit_l = ray_aabb_slab(ro, inv_rd, nl.aabb_min, nl.aabb_max, 0.0, t_max);
            }
            if (right_idx < node_count) {
                let nr = bvh_nodes[right_idx];
                hit_r = ray_aabb_slab(ro, inv_rd, nr.aabb_min, nr.aabb_max, 0.0, t_max);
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

fn eval_single_local_light_surfel(l: GpuLight, world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let inv_r = l.pos_inv_radius.w;
    if (inv_r <= 0.0) {
        return vec3<f32>(0.0);
    }
    let packed = bitcast<u32>(l.dir_type_flags.w);
    let kind = packed & 0xFu;
    let to_l = l.pos_inv_radius.xyz - world_pos;
    let dist_sq = dot(to_l, to_l);
    if (dist_sq * inv_r * inv_r >= 1.0) {
        return vec3<f32>(0.0);
    }
    let dist = sqrt(max(dist_sq, 1e-6));
    let l_dir = to_l / dist;
    let l_nol = max(dot(n, l_dir), 0.0);
    if (l_nol <= 1e-4) {
        return vec3<f32>(0.0);
    }
    var atten = eval_local_light_attenuation(
        dist_sq,
        inv_r,
        l.color_intensity.w,
        l.spot_params.z,
        l.spot_params.w > 0.5
    );
    var gobo_tint = vec3<f32>(1.0);
    if (kind == 1u) {
        atten = atten * eval_spot_cone_attenuation(l_dir, l.dir_type_flags.xyz, l.spot_params.x, l.spot_params.y);
        if (atten > 1e-5) {
            gobo_tint = eval_spot_gobo(light_tex_array, linear_sampler, l.dir_type_flags.xyz, -l_dir, l.spot_params.x, packed, 4.0);
        }
    }
    if (atten <= 1e-5) {
        return vec3<f32>(0.0);
    }
    return l.color_intensity.rgb * gobo_tint * (atten * l_nol);
}

fn eval_single_area_light_surfel(al: GpuAreaLight, world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (al.pos_inv_radius.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let rep = eval_area_light_rep_point(al, world_pos);
    if (rep.window_atten <= 1e-5 || rep.facing <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let l_nol = max(dot(n, rep.dir), 0.0);
    if (l_nol <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let packed = bitcast<u32>(al.normal_packed.w);
    let shape = packed & 0xFu;
    let hw = al.right_half_w.w;
    let hh = al.up_half_h.w;
    let tube_r = al.area_params.x;
    var eff_area = 4.0 * hw * hh;
    if (shape == AREA_SHAPE_DISK) {
        eff_area = PI * hw * hh;
    } else if (shape == AREA_SHAPE_TUBE) {
        eff_area = 4.0 * hw * tube_r + PI * tube_r * tube_r;
    }
    let solid_factor = clamp((eff_area * rep.facing) / max(rep.dist * rep.dist + eff_area * 0.25, 0.08), 0.0, 2.0);
    let tex_rgb = eval_area_light_coarse_tex(light_tex_array, linear_sampler, al, rep.rep_pos, 6.0);
    return al.color_intensity.rgb * tex_rgb * (solid_factor * rep.window_atten * l_nol);
}

@compute @workgroup_size(64, 1, 1)
fn cs_surfel_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < SURFEL_TOTAL_DIRECTED * 4u) {
        atomicStore(&surfel_accum[idx], 0u);
    }
}

// Cascade-masked clear entry point (requires `@binding(1) light_u` + `@binding(6) surfel_accum`):
// Skips inactive cascades in `light_u.surfel_meta.z` so 1-cascade updates touch 25% of memory!
@compute @workgroup_size(64, 1, 1)
fn cs_surfel_clear_masked(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= SURFEL_TOTAL_DIRECTED * 4u) {
        return;
    }
    let cascade = idx / SURFEL_U32S_PER_CASCADE;
    if ((light_u.surfel_meta.z & (1u << cascade)) == 0u) {
        return;
    }
    atomicStore(&surfel_accum[idx], 0u);
}

fn accum_surfel_face(
    cascade: u32,
    face: u32,
    t_u: vec3<i32>,
    t_v: vec3<i32>,
    base_plane: vec3<i32>,
    frac_uv: vec2<f32>,
    qr_base: f32,
    qg_base: f32,
    qb_base: f32,
    qw_base: f32,
    face_w: f32,
) {
    let fw = face_w;
    if (fw < 0.02) {
        return;
    }
    let prefix = (cascade * SURFEL_FACES + face) * SURFEL_VOXELS_PER_FACE;
    for (var dv = 0; dv < 2; dv = dv + 1) {
        let wv = select(1.0 - frac_uv.y, frac_uv.y, dv != 0);
        for (var du = 0; du < 2; du = du + 1) {
            let wu = select(1.0 - frac_uv.x, frac_uv.x, du != 0);
            let tap_w = wu * wv * fw;
            if (tap_w < 0.02) {
                continue;
            }
            let vc = clamp(
                base_plane + t_u * du + t_v * dv,
                vec3<i32>(0),
                vec3<i32>(i32(SURFEL_DIM) - 1)
            );
            let flat_id = (prefix + u32(vc.z) * 1024u + u32(vc.y) * 32u + u32(vc.x)) * 4u;
            let qr = u32(clamp(qr_base * tap_w, 0.0, 65535.0));
            let qg = u32(clamp(qg_base * tap_w, 0.0, 65535.0));
            let qb = u32(clamp(qb_base * tap_w, 0.0, 65535.0));
            let qw = u32(clamp(qw_base * tap_w, 1.0, 65535.0));
            atomicAdd(&surfel_accum[flat_id + 0u], qr);
            atomicAdd(&surfel_accum[flat_id + 1u], qg);
            atomicAdd(&surfel_accum[flat_id + 2u], qb);
            atomicAdd(&surfel_accum[flat_id + 3u], qw);
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_surfel_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = arrayLength(&raw_splats);
    let stride = max(light_u.surfel_meta.x, 1u);
    let idx = gid.x * stride;
    if (idx >= total) {
        return;
    }

    let inst_idx = splat_instance_ids[idx];
    if (inst_idx >= arrayLength(&instances)) {
        return;
    }
    let inst = instances[inst_idx];
    let inst_flags = inst.entity_id_flags.z;
    // Skip inactive instances (`flags & 1 == 0`) or volumetric media (`flags & 32 != 0`)
    if ((inst_flags & 1u) == 0u || (inst_flags & 32u) != 0u) {
        return;
    }

    let s = raw_splats[idx];
    let is_vol_splat = (bitcast<u32>(s.cov1_kind.w) & SPLAT_KIND_VOLUMETRIC_MEDIA_BIT) != 0u;
    if (is_vol_splat) {
        return;
    }

    let mat_len = arrayLength(&materials);
    let mat_id = select(0u, inst.entity_id_flags.w, inst.entity_id_flags.w < mat_len);
    let mat = materials[mat_id];
    let sm = unpack_material_shading_model(mat);
    if (sm == SHADING_VOLUMETRIC_MEDIA) {
        return;
    }

    let mat_flags = (mat.packed_ext.x >> 30u) & 3u;
    let mat_tint_override = (mat_flags & 2u) != 0u;

    let opacity = select(s.pos_density.w, mat.base_color_opacity.w, mat_tint_override);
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
    if ((style.counts_debug.w & 1u) != 0u && anim_mode != 0u) {
        world_pos = evaluate_splat_animation(world_pos, s.anim_extra, anim_mode, light_u.dir_cookie_offset.w);
    }

    var n: vec3<f32>;
    if ((inst_flags & 256u) != 0u) {
        n = unpack_oct12_normal_gi(na_bits);
    } else {
        n = vec3<f32>(
            unpack_snorm8_gi(na_bits & 0xFFu),
            unpack_snorm8_gi((na_bits >> 8u) & 0xFFu),
            unpack_snorm8_gi((na_bits >> 16u) & 0xFFu)
        );
        if (dot(n, n) < 1e-4) {
            n = vec3<f32>(0.0, 1.0, 0.0);
        } else {
            n = normalize(n);
        }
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

    // Early-out before shadow/RIS/bounce shading if this splat hits no cascade scheduled for update this frame.
    let update_mask = light_u.surfel_meta.z;
    var hit_active_cascade = false;
    for (var c_chk = 0u; c_chk < SURFEL_CASCADES; c_chk = c_chk + 1u) {
        if ((update_mask & (1u << c_chk)) == 0u) {
            continue;
        }
        let cb_chk = light_u.surfel_cascades[c_chk];
        let uvw_chk = (world_pos - cb_chk.xyz) / max(cb_chk.w, 1.0);
        if (all(uvw_chk >= vec3<f32>(0.0)) && all(uvw_chk < vec3<f32>(1.0))) {
            hit_active_cascade = true;
            break;
        }
    }
    if (!hit_active_cascade) {
        return;
    }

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
    let raw_diffuse_albedo = albedo * (1.0 - metallic);
    // UE-inspired energy-safe DiffuseColorBoost strictly clamped < 0.90 to keep 60-frame bounce contractive
    let diff_boost = clamp(light_u.rc_gi_params.y, 0.5, 2.0);
    let max_c = max(raw_diffuse_albedo.r, max(raw_diffuse_albedo.g, raw_diffuse_albedo.b));
    var diffuse_albedo = raw_diffuse_albedo;
    if (max_c > 1e-4 && abs(diff_boost - 1.0) > 1e-3) {
        let boosted = pow(clamp(max_c, 0.0, 1.0), 1.0 / diff_boost);
        diffuse_albedo = raw_diffuse_albedo * (boosted / max_c);
    }
    let bounce_albedo = min(diffuse_albedo, vec3<f32>(0.88));
    let emissive = mat.emissive_sss.xyz;

    // 1. Direct Sun + Coarse Cluster-BVH Shadow
    let sun_dir = normalize(style.sun_relight.xyz);
    let nol = max(dot(n, sun_dir), 0.0);
    let shadow_vis = sample_dir_shadow_surfel(world_pos, n, sun_dir);
    let sun_rad = style.sun_color.rgb * style.sun_color.w * PI;
    var direct_bounce = diffuse_albedo * INV_PI * sun_rad * nol * shadow_vis;

    // 2. Local lights: exact if <= 8, else deterministic 8-candidate spatial RIS (0 temporal jitter!)
    let local_count = min(light_u.gi_flags.z, arrayLength(&lights));
    if (local_count <= 8u) {
        for (var li = 0u; li < local_count; li = li + 1u) {
            direct_bounce = direct_bounce + diffuse_albedo * eval_single_local_light_surfel(lights[li], world_pos, n);
        }
    } else {
        var h = surfel_hash_u32(idx ^ 0x9E3779B9u);
        let cand_n = 8u;
        var res_rad = vec3<f32>(0.0);
        var res_p = 0.0;
        var w_sum = 0.0;
        let inv_pdf = f32(local_count);
        for (var k = 0u; k < cand_n; k = k + 1u) {
            h = surfel_hash_u32(h + k * 0x517CC1B7u);
            let li = h % local_count;
            let l_rad = eval_single_local_light_surfel(lights[li], world_pos, n);
            let lum_l = dot(l_rad, vec3<f32>(0.2126, 0.7152, 0.0722));
            let target_p = log2(max(lum_l, 0.0) + 1.0);
            let ris_w = target_p * inv_pdf;
            w_sum = w_sum + ris_w;
            let u_rand = f32(surfel_hash_u32(h ^ 0x1234567u) & 0xFFFFu) / 65536.0;
            if (ris_w > 0.0 && u_rand * w_sum <= ris_w) {
                res_rad = l_rad;
                res_p = target_p;
            }
        }
        if (res_p > 1e-5) {
            let final_w = w_sum / (f32(cand_n) * res_p);
            direct_bounce = direct_bounce + diffuse_albedo * res_rad * min(final_w, 8.0);
        }
    }

    // 2B. Area Lights (Rect / Disk / Tube) -> Surfel GI direct bounce
    let area_count = min(light_u.shadow_flags.w, arrayLength(&area_lights));
    if (area_count <= 8u) {
        for (var ai = 0u; ai < area_count; ai = ai + 1u) {
            direct_bounce = direct_bounce + diffuse_albedo * eval_single_area_light_surfel(area_lights[ai], world_pos, n);
        }
    } else {
        var ha = surfel_hash_u32(idx ^ 0x85EBCA6Bu);
        let cand_a = 8u;
        var res_a = vec3<f32>(0.0);
        var res_pa = 0.0;
        var w_suma = 0.0;
        let inv_pdf_a = f32(area_count);
        for (var k = 0u; k < cand_a; k = k + 1u) {
            ha = surfel_hash_u32(ha + k * 0xC2B2AE35u);
            let ai = ha % area_count;
            let a_rad = eval_single_area_light_surfel(area_lights[ai], world_pos, n);
            let lum_a = dot(a_rad, vec3<f32>(0.2126, 0.7152, 0.0722));
            let tp = log2(max(lum_a, 0.0) + 1.0);
            let rw = tp * inv_pdf_a;
            w_suma = w_suma + rw;
            let ur = f32(surfel_hash_u32(ha ^ 0x7654321u) & 0xFFFFu) / 65536.0;
            if (rw > 0.0 && ur * w_suma <= rw) {
                res_a = a_rad;
                res_pa = tp;
            }
        }
        if (res_pa > 1e-5) {
            let fw = w_suma / (f32(cand_a) * res_pa);
            direct_bounce = direct_bounce + diffuse_albedo * res_a * min(fw, 8.0);
        }
    }

    // 3. Multi-Bounce + Occluded Sky Visibility:
    //    Prefer O(1) Geomerics L1 SH lookup from previous frame World RC `C1` when valid & inside bounds,
    //    blending cleanly to upgraded 3-cone VCT outside `wrc_u.prev_bounds` or on reset frames.
    let has_prev_vol = light_u.surfel_meta.y == 0u;
    var indirect_in = vec3<f32>(0.0);
    if (has_prev_vol) {
        let c0_vox = surfel_voxel_size(0u, light_u.surfel_cascades);
        let rc_cov = select(0.0, wrc_bounds_coverage(world_pos, wrc_u.prev_bounds), wrc_u.cascade_meta.w != 0u);
        var rc_in = vec3<f32>(0.0);
        if (rc_cov > 0.05) {
            let s1_prev = max(wrc_u.prev_bounds.w / f32(WRC_C1_DIM), 1e-4);
            let sh_pos = world_pos + n * max(c0_vox * 0.65, 0.15 * s1_prev);
            let grid_f = (sh_pos - wrc_u.prev_bounds.xyz) / s1_prev - vec3<f32>(0.5);
            let base = vec3<i32>(floor(grid_f));
            let frac = clamp(grid_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
            let ray_o = world_pos + n * (c0_vox * 0.50);
            let dim_i = i32(WRC_C1_DIM);

            var acc_sh0 = vec4<f32>(0.0);
            var acc_sh1 = vec4<f32>(0.0);
            var acc_sh2 = vec4<f32>(0.0);
            var acc_sh3 = vec4<f32>(0.0);
            var w_sum = 0.0;

            for (var dz = 0; dz < 2; dz = dz + 1) {
                let wz = select(1.0 - frac.z, frac.z, dz != 0);
                for (var dy = 0; dy < 2; dy = dy + 1) {
                    let wy = select(1.0 - frac.y, frac.y, dy != 0);
                    for (var dx = 0; dx < 2; dx = dx + 1) {
                        let wx = select(1.0 - frac.x, frac.x, dx != 0);
                        let trilin_w = wx * wy * wz;
                        if (trilin_w <= 1e-5) {
                            continue;
                        }
                        let uc = clamp(base + vec3<i32>(dx, dy, dz), vec3<i32>(0), vec3<i32>(dim_i - 1));
                        let corner_pos = wrc_u.prev_bounds.xyz + (vec3<f32>(uc) + vec3<f32>(0.5)) * s1_prev;
                        if (dot(corner_pos - world_pos, n) <= 0.02 * s1_prev) {
                            continue;
                        }
                        let delta = corner_pos - ray_o;
                        let dlen = length(delta);
                        var vis = 1.0;
                        if (dlen > 1e-4) {
                            let udir = delta / dlen;
                            let p_a = ray_o + delta * 0.35;
                            let p_b = ray_o + delta * 0.72;
                            var wall_a = sample_surfel_fast_aniso(surfel_vol_prev, linear_sampler, p_a, -udir, c0_vox, light_u.surfel_prev_cascades).a;
                            wall_a = max(wall_a, sample_surfel_fast_aniso(surfel_vol_prev, linear_sampler, p_b, -udir, c0_vox, light_u.surfel_prev_cascades).a);
                            if (dlen * 0.72 > c0_vox * 1.15) {
                                wall_a = max(wall_a, sample_surfel_fast_aniso(surfel_vol_prev, linear_sampler, p_b, udir, c0_vox, light_u.surfel_prev_cascades).a);
                            }
                            vis = smoothstep(0.42, 0.10, clamp(wall_a, 0.0, 1.0));
                        }
                        let pw = trilin_w * vis;
                        if (pw > 1e-5) {
                            acc_sh0 = acc_sh0 + textureLoad(wrc_c1_sh_prev, vec3<i32>(uc.x, uc.y, uc.z), 0) * pw;
                            acc_sh1 = acc_sh1 + textureLoad(wrc_c1_sh_prev, vec3<i32>(dim_i + uc.x, uc.y, uc.z), 0) * pw;
                            acc_sh2 = acc_sh2 + textureLoad(wrc_c1_sh_prev, vec3<i32>(2 * dim_i + uc.x, uc.y, uc.z), 0) * pw;
                            acc_sh3 = acc_sh3 + textureLoad(wrc_c1_sh_prev, vec3<i32>(3 * dim_i + uc.x, uc.y, uc.z), 0) * pw;
                            w_sum = w_sum + pw;
                        }
                    }
                }
            }

            if (w_sum > 1e-4) {
                let inv_w = 1.0 / w_sum;
                let sh = GeomericsL1(acc_sh0 * inv_w, acc_sh1 * inv_w, acc_sh2 * inv_w, acc_sh3 * inv_w);
                let rc_feedback_scale = 0.72 / max(light_u.gi_weights.x, 1.0);
                rc_in = eval_geomerics_l1(sh, n).rgb * rc_feedback_scale;
            }
        }
        var outer_in = vec3<f32>(0.0);
        if (rc_cov < 0.99) {
            let far_valid = (wrc_u.screen_meta.w & 2u) != 0u
                && wrc_u.far_meta.z == 0u
                && wrc_u.far_bounds.w > 1e-4;
            let far_cov = select(0.0, wrc_bounds_coverage_margin(world_pos, wrc_u.far_bounds, 0.04), far_valid);
            if (far_cov > 0.50) {
                let far_sh = sample_wrc_sh_front_hemisphere(
                    wrc_far_sh_prev,
                    linear_sampler,
                    world_pos,
                    n,
                    wrc_u.far_bounds,
                    WRC_FAR_DIM
                );
                let rc_feedback_scale = 0.72 / max(light_u.gi_weights.x, 1.0);
                outer_in = eval_geomerics_l1(far_sh, n).rgb * rc_feedback_scale;
            } else {
                let local_prev_vox = surfel_local_voxel_size(world_pos, light_u.surfel_prev_cascades);
                let prev_c0_vox = surfel_voxel_size(0u, light_u.surfel_prev_cascades);
                let prev_coarse_t = clamp((local_prev_vox / max(prev_c0_vox, 1e-4) - 1.0) * 0.5, 0.0, 1.0);
                let max_b_dist = max(light_u.surfel_prev_cascades[3].w * 0.45, 12.0);
                let up_b = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
                let t_b = normalize(cross(up_b, n));
                let b_origin = world_pos + n * (local_prev_vox * mix(0.65, 0.95, prev_coarse_t));
                let b_start = local_prev_vox * mix(0.60, 0.85, prev_coarse_t);

                let c_main = trace_aniso_surfel_cone(
                    surfel_vol_prev,
                    linear_sampler,
                    b_origin,
                    n,
                    b_start,
                    max_b_dist,
                    0.68,
                    12,
                    light_u.surfel_prev_cascades
                );
                let d_side_a = normalize(n * 0.65 + t_b * 0.76);
                let d_side_b = normalize(n * 0.65 - t_b * 0.76);
                let s_a = trace_aniso_surfel_cone(
                    surfel_vol_prev,
                    linear_sampler,
                    b_origin,
                    d_side_a,
                    b_start,
                    max_b_dist * 0.90,
                    0.72,
                    10,
                    light_u.surfel_prev_cascades
                );
                let s_b = trace_aniso_surfel_cone(
                    surfel_vol_prev,
                    linear_sampler,
                    b_origin,
                    d_side_b,
                    b_start,
                    max_b_dist * 0.90,
                    0.72,
                    10,
                    light_u.surfel_prev_cascades
                );

                let bounce_vct = c_main.rgb * 0.44 + (s_a.rgb + s_b.rgb) * 0.28;
                let avg_occ = clamp(c_main.a * 0.44 + (s_a.a + s_b.a) * 0.28, 0.0, 1.0);
                let sky_vis = clamp(1.0 - clamp(avg_occ / 0.90, 0.0, 1.0), 0.0, 1.0);
                outer_in = bounce_vct + eval_sky_sh_diffuse_gi(n) * sky_vis;
            }
        }
        indirect_in = mix(outer_in, rc_in, rc_cov);
    }

    var surfel_rad = max(direct_bounce + bounce_albedo * indirect_in + emissive, vec3<f32>(0.0));
    let lum = dot(surfel_rad, vec3<f32>(0.2126, 0.7152, 0.0722));
    surfel_rad = max(mix(vec3<f32>(lum), surfel_rad, light_u.ao_gi_params.w), vec3<f32>(0.0));
    surfel_rad = select(vec3<f32>(0.0), surfel_rad, surfel_rad == surfel_rad);
    let final_lum = dot(surfel_rad, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (final_lum > 12.0) {
        surfel_rad = surfel_rad * (12.0 / final_lum);
    }

    // 4. Directional weights (n^2 on matching +-X, +-Y, +-Z faces) + 2x2 tangent-plane splat footprint
    let nw_raw = n * n;
    let w_axes = nw_raw / max(nw_raw.x + nw_raw.y + nw_raw.z, 1e-5);
    let fx = select(1u, 0u, n.x >= 0.0);
    let fy = select(3u, 2u, n.y >= 0.0);
    let fz = select(5u, 4u, n.z >= 0.0);

    let base_w = clamp(opacity, 0.1, 1.0) * f32(min(stride, 16u)) * FIXED_SCALE;
    let qr_base = surfel_rad.r * base_w;
    let qg_base = surfel_rad.g * base_w;
    let qb_base = surfel_rad.b * base_w;
    let qw_base = base_w;
    let abs_n = abs(n);

    for (var c = 0u; c < SURFEL_CASCADES; c = c + 1u) {
        if ((update_mask & (1u << c)) == 0u) {
            continue;
        }
        let cb = light_u.surfel_cascades[c];
        let uvw = (world_pos - cb.xyz) / max(cb.w, 1.0);
        if (any(uvw < vec3<f32>(0.0)) || any(uvw >= vec3<f32>(1.0))) {
            continue;
        }
        let fcoord = clamp(uvw * f32(SURFEL_DIM), vec3<f32>(0.0), vec3<f32>(f32(SURFEL_DIM) - 0.001));
        var t_u = vec3<i32>(1, 0, 0);
        var t_v = vec3<i32>(0, 0, 1);
        var frac_uv = vec2<f32>(0.5, 0.5);
        var base_plane = vec3<i32>(floor(fcoord));
        if (abs_n.x >= abs_n.y && abs_n.x >= abs_n.z) {
            t_u = vec3<i32>(0, 1, 0);
            t_v = vec3<i32>(0, 0, 1);
            let fy_b = clamp(i32(floor(fcoord.y - 0.5)), 0, i32(SURFEL_DIM) - 2);
            let fz_b = clamp(i32(floor(fcoord.z - 0.5)), 0, i32(SURFEL_DIM) - 2);
            base_plane = vec3<i32>(base_plane.x, fy_b, fz_b);
            frac_uv = clamp(vec2<f32>(fcoord.y - 0.5 - f32(fy_b), fcoord.z - 0.5 - f32(fz_b)), vec2<f32>(0.0), vec2<f32>(1.0));
        } else if (abs_n.y >= abs_n.x && abs_n.y >= abs_n.z) {
            t_u = vec3<i32>(1, 0, 0);
            t_v = vec3<i32>(0, 0, 1);
            let fx_b = clamp(i32(floor(fcoord.x - 0.5)), 0, i32(SURFEL_DIM) - 2);
            let fz_b = clamp(i32(floor(fcoord.z - 0.5)), 0, i32(SURFEL_DIM) - 2);
            base_plane = vec3<i32>(fx_b, base_plane.y, fz_b);
            frac_uv = clamp(vec2<f32>(fcoord.x - 0.5 - f32(fx_b), fcoord.z - 0.5 - f32(fz_b)), vec2<f32>(0.0), vec2<f32>(1.0));
        } else {
            t_u = vec3<i32>(1, 0, 0);
            t_v = vec3<i32>(0, 1, 0);
            let fx_b = clamp(i32(floor(fcoord.x - 0.5)), 0, i32(SURFEL_DIM) - 2);
            let fy_b = clamp(i32(floor(fcoord.y - 0.5)), 0, i32(SURFEL_DIM) - 2);
            base_plane = vec3<i32>(fx_b, fy_b, base_plane.z);
            frac_uv = clamp(vec2<f32>(fcoord.x - 0.5 - f32(fx_b), fcoord.y - 0.5 - f32(fy_b)), vec2<f32>(0.0), vec2<f32>(1.0));
        }

        accum_surfel_face(c, fx, t_u, t_v, base_plane, frac_uv, qr_base, qg_base, qb_base, qw_base, w_axes.x);
        accum_surfel_face(c, fy, t_u, t_v, base_plane, frac_uv, qr_base, qg_base, qb_base, qw_base, w_axes.y);
        accum_surfel_face(c, fz, t_u, t_v, base_plane, frac_uv, qr_base, qg_base, qb_base, qw_base, w_axes.z);
    }
}

@compute @workgroup_size(4, 4, 4)
fn cs_surfel_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Workgroup-uniform cascade mask early-out BEFORE coordinate math (skips 75% of voxels on 1-cascade frames!)
    let cascade = gid.z / SURFEL_DIM;
    if (cascade >= SURFEL_CASCADES || (light_u.surfel_meta.z & (1u << cascade)) == 0u) {
        return;
    }
    if (gid.x >= SURFEL_DIM * 3u || gid.y >= SURFEL_DIM * 2u) {
        return;
    }
    let col = gid.x / SURFEL_DIM;
    let row = gid.y / SURFEL_DIM;
    let face = row * 3u + col;
    let vx = gid.x % SURFEL_DIM;
    let vy = gid.y % SURFEL_DIM;
    let vz = gid.z % SURFEL_DIM;

    let flat_id = ((cascade * SURFEL_FACES + face) * SURFEL_VOXELS_PER_FACE + vz * 1024u + vy * 32u + vx) * 4u;
    let qr = f32(atomicLoad(&surfel_accum[flat_id + 0u]));
    let qg = f32(atomicLoad(&surfel_accum[flat_id + 1u]));
    let qb = f32(atomicLoad(&surfel_accum[flat_id + 2u]));
    let qw = f32(atomicLoad(&surfel_accum[flat_id + 3u]));

    let reset = light_u.surfel_meta.y != 0u;
    let cb_cur = light_u.surfel_cascades[cascade];
    let cb_prev = light_u.surfel_prev_cascades[cascade];
    let wp = cb_cur.xyz + (vec3<f32>(f32(vx), f32(vy), f32(vz)) + vec3<f32>(0.5)) * (max(cb_cur.w, 1.0) / f32(SURFEL_DIM));
    let prev_uvw = (wp - cb_prev.xyz) / max(cb_prev.w, 1.0);
    var p_samp = vec4<f32>(0.0);
    var prev_rad = vec3<f32>(0.0);
    var prev_den = 0.0;
    var has_prev = !reset && all(prev_uvw >= vec3<f32>(0.01)) && all(prev_uvw <= vec3<f32>(0.99));
    let same_bounds = !reset && all(abs(cb_cur - cb_prev) < vec4<f32>(1e-5));
    if (same_bounds) {
        has_prev = true;
        p_samp = textureLoad(surfel_vol_prev, vec3<i32>(gid), 0);
        prev_den = clamp(p_samp.a, 0.0, 1.0);
        prev_rad = select(vec3<f32>(0.0), p_samp.rgb / max(prev_den, 1e-4), prev_den > 1e-4);
    } else if (has_prev) {
        let p_atlas = surfel_face_atlas_uvw(prev_uvw, face, cascade, 0.0);
        p_samp = textureSampleLevel(surfel_vol_prev, linear_sampler, p_atlas, 0.0);
        prev_den = clamp(p_samp.a, 0.0, 1.0);
        prev_rad = select(vec3<f32>(0.0), p_samp.rgb / max(prev_den, 1e-4), prev_den > 1e-4);
    }

    var cur_rad = vec3<f32>(0.0);
    var cur_den = 0.0;
    if (qw > 0.5) {
        cur_rad = vec3<f32>(qr, qg, qb) / qw;
        // `base_w` in `cs_surfel_inject` already scales by `min(stride, 16u)`, so only apply residual stride > 16
        // and gently normalize macro (>1m) cascade voxels so stray trim/back-face splats never saturate C2.
        let stride_u = max(light_u.surfel_meta.x, 1u);
        let stride_rem = f32(stride_u) / f32(min(stride_u, 16u));
        let vc = surfel_voxel_size(cascade, light_u.surfel_cascades);
        let macro_norm = clamp(1.0 / max(vc, 1.0), 0.35, 1.0);
        cur_den = clamp((qw / FIXED_SCALE) * 2.2 * stride_rem * macro_norm, 0.0, 1.0);
    }

    let rad_alpha = select(select(0.85, 1.0, prev_den < 0.02), 1.0, !has_prev);
    let den_alpha = select(0.85, 1.0, !has_prev);
    let out_rad = clamp(mix(prev_rad, cur_rad, rad_alpha), vec3<f32>(0.0), vec3<f32>(12.0));
    let out_den = clamp(mix(prev_den, cur_den, den_alpha), 0.0, 1.0);

    // Deadband locks converged texels to exact previous Rgba16Float bits to eliminate 1-ULP feedback chatter
    let rad_eps = max(prev_rad * 0.005, vec3<f32>(0.002));
    let lock_prev = has_prev && all(abs(cur_rad - prev_rad) <= rad_eps) && (abs(cur_den - prev_den) <= 0.003);
    let out_val = select(vec4<f32>(out_rad * out_den, out_den), p_samp, lock_prev);

    // Store premultiplied `(radiance * density, density)` for exact hardware trilinear filtering
    textureStore(surfel_vol_dst, vec3<i32>(gid), out_val);
}

// Directional front-to-back opacity compositing per face & cascade so coarse mips never leak behind thin walls
@compute @workgroup_size(4, 4, 4)
fn cs_surfel_mipgen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(surfel_vol_dst);
    if (any(gid >= dst_dims)) {
        return;
    }
    let tile_w = max(dst_dims.x / 3u, 1u);
    let col = gid.x / tile_w;
    let row = gid.y / tile_w;
    let face = row * 3u + col;
    let axis = face / 2u; // 0=X, 1=Y, 2=Z
    let forward_pos = (face % 2u) == 0u; // 0,2,4 face +axis -> front sample is index 1

    let cascade = gid.z / tile_w;
    if ((light_u.surfel_meta.z & (1u << cascade)) == 0u) {
        return;
    }
    let src_tile = tile_w * 2u;
    let src_min = vec3<i32>(i32(col * src_tile), i32(row * src_tile), i32(cascade * src_tile));
    let src_max = src_min + vec3<i32>(i32(src_tile) - 1);
    let base = vec3<i32>(gid) * 2;

    var step_dir = vec3<i32>(0, 0, 1);
    var u_dir = vec3<i32>(1, 0, 0);
    var v_dir = vec3<i32>(0, 1, 0);
    if (axis == 0u) {
        step_dir = vec3<i32>(1, 0, 0);
        u_dir = vec3<i32>(0, 1, 0);
        v_dir = vec3<i32>(0, 0, 1);
    } else if (axis == 1u) {
        step_dir = vec3<i32>(0, 1, 0);
        u_dir = vec3<i32>(1, 0, 0);
        v_dir = vec3<i32>(0, 0, 1);
    }

    let front_off = select(vec3<i32>(0), step_dir, forward_pos);
    let back_off = select(step_dir, vec3<i32>(0), forward_pos);

    var acc_rad = vec3<f32>(0.0);
    var acc_den = 0.0;
    for (var dv = 0; dv < 2; dv = dv + 1) {
        for (var du = 0; du < 2; du = du + 1) {
            let uv_off = u_dir * du + v_dir * dv;
            let p_front = clamp(base + uv_off + front_off, src_min, src_max);
            let p_back = clamp(base + uv_off + back_off, src_min, src_max);
            let sf = max(textureLoad(surfel_vol_prev, p_front, 0), vec4<f32>(0.0));
            let sb = max(textureLoad(surfel_vol_prev, p_back, 0), vec4<f32>(0.0));
            // Premultiplied front-to-back composite
            let c_rad = sf.rgb + (1.0 - clamp(sf.a, 0.0, 1.0)) * sb.rgb;
            let c_den = sf.a + (1.0 - clamp(sf.a, 0.0, 1.0)) * sb.a;
            acc_rad = acc_rad + c_rad;
            acc_den = acc_den + c_den;
        }
    }

    textureStore(surfel_vol_dst, vec3<i32>(gid), vec4<f32>(acc_rad * 0.25, clamp(acc_den * 0.25, 0.0, 1.0)));
}
