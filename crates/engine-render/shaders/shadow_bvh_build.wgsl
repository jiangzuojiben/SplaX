// Prepended with `common/pbr_brdf.wgsl` + `common/splat_anim.wgsl` + `common/ray_gaussian.wgsl`.
// GPU Compute 8-Splat Sub-Cluster Micro-BVH & Option 2B `BucketSurfel8B` Card Builder:
//   - `cs_subcluster_build`: 1 workgroup (256 threads) per <= 256-splat `SplatClusterGpu` via 2D dispatch
//     (`wg_id.x + wg_id.y * 65535u`, supporting >65,535 clusters cleanly under WebGPU Core limits).
//     1. Computes 18-bit 3D isotropic local Morton code `(pos - p_min) / max_ext` per active splat.
//     2. Runs in-workgroup 256-element Bitonic Sort in 1 KB LDS (zero `raw_splats` mutation; preserves `CLUSTER_FLAG_BOUNDARY_ORDERED`!).
//     3. Writes 256 x u8 sorted local indices into `sub_perm` (64 u32 words / cluster).
//     4. Reduces 32 tight 8-splat leaf buckets + 4 coarse 64-splat macro-groups into `sub_buckets` (288B / cluster)
//        AND bakes 36 x 8B `BucketSurfel8B` cards into `sub_surfel_cards` (288B / cluster) for zero-`raw_splats` GI probes.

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

struct SplatClusterGpu {
    aabb_min: vec3<f32>,
    max_scale: f32,
    aabb_max: vec3<f32>,
    instance_idx: u32,
    first_splat: u32,
    count_opacity_flags: u32,
    lod_error_packed: u32,
    lod_budget: f32,
    parent_sphere: vec4<f32>,
};

struct SubClusterBuildUniform {
    // x = cluster_count, y = total_splats, z = flags (bit0=anim_enabled, bit1=dirty_list), w = footprint_override
    counts_flags: vec4<u32>,
    // x = splat_scale, y = alpha_cutoff, z = sim_time, w = 0
    params: vec4<f32>,
};

// Strictly 8/8 WebGPU Core Storage Buffers!
@group(0) @binding(0) var<uniform> cfg: SubClusterBuildUniform;
@group(0) @binding(1) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(5) var<storage, read_write> sub_buckets: array<QuantizedAabb8B>;
@group(0) @binding(6) var<storage, read_write> sub_perm: array<u32>;
@group(0) @binding(7) var<storage, read> dirty_clusters: array<u32>;
@group(0) @binding(8) var<storage, read_write> sub_surfel_cards: array<BucketSurfel8B>;

// Workgroup LDS: 10,752 bytes total (strictly <= 16,384 B WebGPU Core `maxComputeWorkgroupStorageSize`!)
var<workgroup> wg_keys: array<u32, 256>;               // 1,024 B
var<workgroup> wg_bmin: array<vec3<f32>, 256>;         // 4,096 B
var<workgroup> wg_bmax: array<vec3<f32>, 256>;         // 4,096 B
var<workgroup> wg_op_valid: array<u32, 256>;           // 1,024 B [valid:1 | op_q4:4 | is_disc:1]
var<workgroup> wg_leaf_q: array<QuantizedAabb8B, 32>;  //   256 B
var<workgroup> wg_leaf_surf: array<BucketSurfel8B, 32>;//   256 B

fn expand_bits_6(v_in: u32) -> u32 {
    var v = v_in & 0x3Fu;
    v = (v | (v << 8u)) & 0x0300F00Fu;
    v = (v | (v << 4u)) & 0x030C30C3u;
    v = (v | (v << 2u)) & 0x09249249u;
    return v;
}

fn morton_3d_18(p_norm: vec3<f32>) -> u32 {
    let q = clamp(vec3<u32>(floor(clamp(p_norm, vec3<f32>(0.0), vec3<f32>(0.9999)) * 64.0)), vec3<u32>(0u), vec3<u32>(63u));
    return expand_bits_6(q.x) | (expand_bits_6(q.y) << 1u) | (expand_bits_6(q.z) << 2u);
}

fn unpack_snorm8_bvh(b: u32) -> f32 {
    return clamp(f32(i32(b << 24u) >> 24) / 127.0, -1.0, 1.0);
}

fn unpack_splat_normal_bvh(anim_w: f32, inst_flags: u32) -> vec3<f32> {
    let bits = bitcast<u32>(anim_w);
    if ((inst_flags & INSTANCE_FLAG_OCT12_NORMALS) != 0u) {
        let qx = clamp((f32(bits & 0xFFFu) - 2047.0) * (1.0 / 2047.0), -1.0, 1.0);
        let qy = clamp((f32((bits >> 12u) & 0xFFFu) - 2047.0) * (1.0 / 2047.0), -1.0, 1.0);
        var vx = qx;
        var vy = qy;
        let vz = 1.0 - abs(vx) - abs(vy);
        if (vz < 0.0) {
            vx = (1.0 - abs(vy)) * select(-1.0, 1.0, qx >= 0.0);
            vy = (1.0 - abs(qx)) * select(-1.0, 1.0, qy >= 0.0);
        }
        let n = vec3<f32>(vx, vy, vz);
        let len2 = dot(n, n);
        return select(vec3<f32>(0.0, 1.0, 0.0), n * inverseSqrt(len2), len2 > 1e-6);
    }
    let n = vec3<f32>(
        unpack_snorm8_bvh(bits & 0xFFu),
        unpack_snorm8_bvh((bits >> 8u) & 0xFFu),
        unpack_snorm8_bvh((bits >> 16u) & 0xFFu)
    );
    let len2 = dot(n, n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n * inverseSqrt(len2), len2 > 1e-4);
}

fn unpack_splat_albedo_lin_bvh(packed_f: f32) -> vec3<f32> {
    let bits = bitcast<u32>(packed_f);
    return vec3<f32>(
        pbr_srgb_to_linear_u8(bits & 0xFFu),
        pbr_srgb_to_linear_u8((bits >> 8u) & 0xFFu),
        pbr_srgb_to_linear_u8((bits >> 16u) & 0xFFu)
    );
}

fn pack_quantized_aabb(
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    p_min: vec3<f32>,
    inv_p_ext: vec3<f32>,
    count_u4: u32,
    max_op_q4: u32,
    flags: u32
) -> QuantizedAabb8B {
    if (count_u4 == 0u) {
        return QuantizedAabb8B(0u, 0u);
    }
    let nmin = clamp((bmin - p_min) * inv_p_ext, vec3<f32>(0.0), vec3<f32>(1.0));
    let nmax = clamp((bmax - p_min) * inv_p_ext, vec3<f32>(0.0), vec3<f32>(1.0));
    let qmin = vec3<u32>(clamp(floor(nmin * 255.0), vec3<f32>(0.0), vec3<f32>(255.0)));
    let qmax = vec3<u32>(clamp(ceil(nmax * 255.0), vec3<f32>(0.0), vec3<f32>(255.0)));
    let w0 = (qmin.x & 0xFFu)
        | ((qmin.y & 0xFFu) << 8u)
        | ((qmin.z & 0xFFu) << 16u)
        | ((qmax.x & 0xFFu) << 24u);
    let meta_byte = (count_u4 & 0xFu) | ((max_op_q4 & 0xFu) << 4u);
    let w1 = (qmax.y & 0xFFu)
        | ((qmax.z & 0xFFu) << 8u)
        | (meta_byte << 16u)
        | ((flags & 0xFFu) << 24u);
    return QuantizedAabb8B(w0, w1);
}

@compute @workgroup_size(256, 1, 1)
fn cs_subcluster_build(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let dispatch_idx = wg_id.x + wg_id.y * 65535u;
    if (dispatch_idx >= cfg.counts_flags.x) {
        return;
    }
    let is_dirty_list = (cfg.counts_flags.z & 2u) != 0u;
    let cid = select(dispatch_idx, dirty_clusters[dispatch_idx], is_dirty_list);
    if (cid >= arrayLength(&clusters)) {
        return;
    }
    let lid = lid_v.x;
    let c = clusters[cid];
    let blas_cid = resolve_cluster_blas_id(c.count_opacity_flags, c.lod_budget, cid);
    let count = min(c.count_opacity_flags & 0x1FFu, 256u);
    let s_mult = max(cfg.params.x, 0.2);
    let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * c.max_scale;
    let p_min = c.aabb_min - vec3<f32>(extra_pad);
    let p_max = c.aabb_max + vec3<f32>(extra_pad);
    let p_ext = max(p_max - p_min, vec3<f32>(1e-4));
    let inv_p_ext = vec3<f32>(1.0) / p_ext;
    // Isotropic uniform extent for Morton sorting so 64-splat macro-groups stay cubical!
    let max_ext_uniform = max(max(p_ext.x, p_ext.y), p_ext.z);
    let inv_iso_ext = 1.0 / max_ext_uniform;

    let inst_len = arrayLength(&instances);
    let inst_valid = c.instance_idx < inst_len;
    let inst = instances[select(0u, c.instance_idx, inst_valid)];
    let inst_flags = inst.entity_id_flags.z;
    // Decoupled Shadow vs GI gating: exclude only volumetric media OR instances excluded from BOTH Shadow & GI!
    let no_shadow = (inst_flags & INSTANCE_FLAG_NO_SHADOW) != 0u;
    let no_gi = (inst_flags & INSTANCE_FLAG_NO_GI) != 0u;
    let inst_excluded = (inst_flags & INSTANCE_FLAG_VOLUMETRIC_MEDIA) != 0u || (no_shadow && no_gi);
    let mat_len = arrayLength(&materials);

    var sort_key = 0xFFFFFFFFu;
    var s_bmin = vec3<f32>(1e30);
    var s_bmax = vec3<f32>(-1e30);
    var op_valid = 0u;

    let s_idx = c.first_splat + lid;
    if (lid < count && s_idx < cfg.counts_flags.y && !inst_excluded) {
        let s = raw_splats[s_idx];
        let meta_bits = bitcast<u32>(s.cov1_kind.w);
        var mat_id = inst.entity_id_flags.w;
        if ((inst_flags & INSTANCE_FLAG_PER_SPLAT_MAT) != 0u) {
            let local_slot = ((meta_bits >> 19u) & 0x1Fu) | (((meta_bits >> 26u) & 0x3Fu) << 5u);
            mat_id = mat_id + local_slot;
        }
        if (mat_id >= mat_len) {
            mat_id = 0u;
        }
        let mat = materials[mat_id];
        let mat_ext_flags = (mat.packed_ext.z >> 16u) & 0xFFFFu;
        let override_meta = (mat_ext_flags & 1u) != 0u;
        let shading_model = unpack_material_shading_model(mat) & 0xFu;

        let is_vol = (meta_bits & SPLAT_KIND_VOLUMETRIC_MEDIA_BIT) != 0u
            || shading_model == SHADING_VOLUMETRIC_MEDIA;

        var opacity = s.pos_density.w;
        if ((inst_flags & 8u) != 0u) {
            opacity = clamp(opacity * inst.tint_material.w, 0.0, 1.0);
        } else if (override_meta) {
            opacity = clamp(mat.base_color_opacity.w, 0.0, 1.0);
        }

        let trace_c = max(s.cov0_color.x + s.cov1_kind.x + s.cov1_kind.z, 0.0);
        let alpha_min = max(cfg.params.y * 0.25, 0.02);
        if (!is_vol && opacity >= alpha_min && trace_c > 1e-10) {
            var pos = s.pos_density.xyz;
            if ((cfg.counts_flags.z & 1u) != 0u) {
                let anim_mode = (bitcast<u32>(s.anim_extra.w) >> 24u) & 0xFFu;
                if (anim_mode != 0u && anim_mode < 64u) {
                    let is_world_live = (inst_flags & 2u) != 0u;
                    if (is_world_live) {
                        pos = evaluate_splat_animation(pos, s.anim_extra, anim_mode, cfg.params.z);
                    } else if (inst_valid) {
                        let w_base = (inst.model * vec4<f32>(pos, 1.0)).xyz;
                        let w_anim = evaluate_splat_animation(w_base, s.anim_extra, anim_mode, cfg.params.z);
                        let xf = transform_ray_to_instance_local(inst.model, w_anim, vec3<f32>(0.0));
                        if (xf.valid) {
                            pos = xf.origin;
                        }
                    }
                }
            }
            // Tight conservative per-axis 2.8-sigma radius: sqrt(cov_ii) * 2.8 * s_mult (exact Gaussian ellipsoid bound!)
            let rx = sqrt(max(s.cov0_color.x, 0.0)) * 2.8 * s_mult;
            let ry = sqrt(max(s.cov1_kind.x, 0.0)) * 2.8 * s_mult;
            let rz = sqrt(max(s.cov1_kind.z, 0.0)) * 2.8 * s_mult;
            let rad3 = max(vec3<f32>(rx, ry, rz), vec3<f32>(1e-4));
            s_bmin = pos - rad3;
            s_bmax = pos + rad3;

            let m18 = morton_3d_18((pos - p_min) * inv_iso_ext);
            sort_key = (m18 << 8u) | (lid & 0xFFu);

            var fp_u = (meta_bits >> 16u) & 7u;
            if (override_meta) {
                fp_u = (mat.packed_ext.y >> 16u) & 7u;
            }
            if (cfg.counts_flags.w > 0u) {
                fp_u = (cfg.counts_flags.w - 1u) & 7u;
            }
            let is_disc = select(0u, 1u, fp_u == 1u);
            let op_q4 = clamp(u32(ceil(opacity * 15.0)), 1u, 15u);
            op_valid = 1u | (op_q4 << 1u) | (is_disc << 5u);
        }
    }

    wg_keys[lid] = sort_key;
    wg_bmin[lid] = s_bmin;
    wg_bmax[lid] = s_bmax;
    wg_op_valid[lid] = op_valid;
    workgroupBarrier();

    // On-chip 256-element Bitonic Sort (strictly uniform barriers across all 256 threads)
    for (var k = 2u; k <= 256u; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            let ixj = lid ^ j;
            if (ixj > lid) {
                let a = wg_keys[lid];
                let b = wg_keys[ixj];
                let ascending = (lid & k) == 0u;
                if ((ascending && a > b) || (!ascending && a < b)) {
                    wg_keys[lid] = b;
                    wg_keys[ixj] = a;
                }
            }
            workgroupBarrier();
        }
    }

    // 1. Pack 256 sorted local u8 indices into 64 u32 words (`sub_perm`)
    if (lid < SUB_CLUSTER_PERM_WORDS) {
        let base = lid * 4u;
        let k0 = wg_keys[base + 0u];
        let k1 = wg_keys[base + 1u];
        let k2 = wg_keys[base + 2u];
        let k3 = wg_keys[base + 3u];
        let i0 = select(k0 & 0xFFu, 0xFFu, k0 == 0xFFFFFFFFu);
        let i1 = select(k1 & 0xFFu, 0xFFu, k1 == 0xFFFFFFFFu);
        let i2 = select(k2 & 0xFFu, 0xFFu, k2 == 0xFFFFFFFFu);
        let i3 = select(k3 & 0xFFu, 0xFFu, k3 == 0xFFFFFFFFu);
        sub_perm[blas_cid * SUB_CLUSTER_PERM_WORDS + lid] = i0 | (i1 << 8u) | (i2 << 16u) | (i3 << 24u);
    }

    // 2. Reduce 32 tight 8-splat leaf buckets + pre-baked `BucketSurfel8B` cards (threads 0..32)
    if (lid < 32u) {
        let b_start = lid * 8u;
        var lmin = vec3<f32>(1e30);
        var lmax = vec3<f32>(-1e30);
        var valid_cnt = 0u;
        var max_op = 0u;
        var all_disc = 1u;
        var any_disc = 0u;
        var any_emissive = 0u;
        var sum_rad = vec3<f32>(0.0);
        var sum_norm = vec3<f32>(0.0);
        var sum_w = 0.0;
        var sum_area = 0.0;

        for (var s = 0u; s < 8u; s = s + 1u) {
            let k = wg_keys[b_start + s];
            if (k == 0xFFFFFFFFu) {
                continue;
            }
            let src = k & 0xFFu;
            let ov = wg_op_valid[src];
            if ((ov & 1u) != 0u) {
                lmin = min(lmin, wg_bmin[src]);
                lmax = max(lmax, wg_bmax[src]);
                valid_cnt = valid_cnt + 1u;
                max_op = max(max_op, (ov >> 1u) & 0xFu);
                let is_d = (ov >> 5u) & 1u;
                all_disc = all_disc & is_d;
                any_disc = any_disc | is_d;

                let sp_idx = c.first_splat + src;
                if (sp_idx < cfg.counts_flags.y) {
                    let sp = raw_splats[sp_idx];
                    let mb = bitcast<u32>(sp.cov1_kind.w);
                    var mid = inst.entity_id_flags.w;
                    if ((inst_flags & INSTANCE_FLAG_PER_SPLAT_MAT) != 0u) {
                        mid = mid + (((mb >> 19u) & 0x1Fu) | (((mb >> 26u) & 0x3Fu) << 5u));
                    }
                    if (mid >= mat_len) {
                        mid = 0u;
                    }
                    let mat = materials[mid];
                    let mat_flags = (mat.packed_ext.x >> 30u) & 3u;
                    let mat_tint_override = (mat_flags & 2u) != 0u;
                    let mat_ext_flags = (mat.packed_ext.z >> 16u) & 0xFFFFu;
                    let override_meta = (mat_ext_flags & 1u) != 0u;

                    var op = sp.pos_density.w;
                    if ((inst_flags & 8u) != 0u) {
                        op = clamp(op * inst.tint_material.w, 0.0, 1.0);
                    } else if (override_meta) {
                        op = clamp(mat.base_color_opacity.w, 0.0, 1.0);
                    } else {
                        op = clamp(op, 0.0, 1.0);
                    }

                    // Ellipsoid 1.6-sigma effective cross-sectional area (matches alpha >= 0.35 hit contour!)
                    let rx = sqrt(max(sp.cov0_color.x, 0.0)) * 1.6 * s_mult;
                    let ry = sqrt(max(sp.cov1_kind.x, 0.0)) * 1.6 * s_mult;
                    let rz = sqrt(max(sp.cov1_kind.z, 0.0)) * 1.6 * s_mult;
                    let eff_area = 1.04719755 * (rx * ry + ry * rz + rz * rx); // (pi/3) * (rx*ry + ry*rz + rz*rx)
                    let w = max(eff_area * op, 1e-5);
                    sum_area = sum_area + eff_area * op;

                    // Linear albedo from `cov0_color.w` (also serves as verified average base albedo for GStex!)
                    // Matches `project_splats.wgsl` & `rt_glossy_trace.wgsl`: only `TINT_OVERRIDE` (bit 2) or
                    // `mat_tint_override` overrides albedo; `MAT_OVERRIDE` (bit 3) only scales opacity.
                    var alb = unpack_splat_albedo_lin_bvh(sp.cov0_color.w);
                    if ((inst_flags & 4u) != 0u) {
                        alb = max(inst.tint_material.rgb, vec3<f32>(0.0));
                    } else if (mat_tint_override) {
                        alb = max(mat.base_color_opacity.rgb, vec3<f32>(0.0));
                    }
                    let mat_e = max(mat.emissive_sss.xyz, vec3<f32>(0.0));
                    if (dot(mat_e, mat_e) > 1e-5) {
                        any_emissive = 1u;
                    }
                    let card_rad = min(alb, vec3<f32>(0.95)) + mat_e;
                    let sn = unpack_splat_normal_bvh(sp.anim_extra.w, inst_flags);
                    sum_rad = sum_rad + card_rad * w;
                    sum_norm = sum_norm + sn * w;
                    sum_w = sum_w + w;
                }
            }
        }
        let b_flags = (all_disc & 1u) | ((any_disc & 1u) << 1u) | ((any_emissive & 1u) << 2u);
        let qb = pack_quantized_aabb(lmin, lmax, p_min, inv_p_ext, valid_cnt, max_op, b_flags);
        wg_leaf_q[lid] = qb;
        sub_buckets[blas_cid * SUB_CLUSTER_BUCKET_STRIDE + 4u + lid] = qb;

        var surf = BucketSurfel8B(0u, 0u);
        if (valid_cnt > 0u && sum_w > 1e-7) {
            let lcenter = 0.5 * (lmin + lmax);
            let lext = max(lmax - lmin, vec3<f32>(1e-4));
            let box_half_diag = max(length(0.5 * lext), 1e-4);
            // Tight bounding sphere around 1.8-sigma splat cores inside this bucket.
            // Reuses LDS `wg_bmin`/`wg_bmax` (`pos +/- 2.8*sigma*s_mult`) so animated splats use their
            // exact animated center AND zero extra `raw_splats` VRAM reads are incurred!
            var max_sph_r = 0.0;
            for (var s = 0u; s < 8u; s = s + 1u) {
                let k = wg_keys[b_start + s];
                if (k == 0xFFFFFFFFu) {
                    continue;
                }
                let src = k & 0xFFu;
                if ((wg_op_valid[src] & 1u) == 0u) {
                    continue;
                }
                let sp_pos = 0.5 * (wg_bmin[src] + wg_bmax[src]);
                let sp_rad3 = 0.5 * (wg_bmax[src] - wg_bmin[src]);
                let r_core = max(max(sp_rad3.x, sp_rad3.y), sp_rad3.z) * (1.8 / 2.8);
                max_sph_r = max(max_sph_r, length(sp_pos - lcenter) + r_core);
            }
            // Cauchy mean projected area of AABB = 0.5 * (xy + yz + zx)
            let box_proj_area = max(0.5 * (lext.x * lext.y + lext.y * lext.z + lext.z * lext.x), 1e-5);
            let fill = clamp(1.0 - exp(-sum_area / box_proj_area), 0.05, 0.99);
            let sph_ratio = clamp(max_sph_r / box_half_diag, 0.15, 1.0);
            let fill_u8 = u32(round(fill * 255.0)) & 0xFFu;
            let sph_u8 = u32(round(sph_ratio * 255.0)) & 0xFFu;
            surf = BucketSurfel8B(
                pack_rgb9e5(sum_rad / sum_w),
                oct_encode_u16(sum_norm) | (fill_u8 << 16u) | (sph_u8 << 24u)
            );
        }
        wg_leaf_surf[lid] = surf;
        sub_surfel_cards[blas_cid * SUB_CLUSTER_BUCKET_STRIDE + 4u + lid] = surf;
    }
    workgroupBarrier();

    // 3. Reduce 4 coarse 64-splat macro-groups + macro `BucketSurfel8B` (threads 0..4)
    if (lid < 4u) {
        let g_start = lid * 8u;
        var qmin_x = 255u;
        var qmin_y = 255u;
        var qmin_z = 255u;
        var qmax_x = 0u;
        var qmax_y = 0u;
        var qmax_z = 0u;
        var active_buckets = 0u;
        var max_op = 0u;
        var macro_emissive = 0u;
        var m_rad = vec3<f32>(0.0);
        var m_norm = vec3<f32>(0.0);
        var m_w = 0.0;
        var m_sub_area = 0.0;

        for (var b = 0u; b < 8u; b = b + 1u) {
            let lq = wg_leaf_q[g_start + b];
            let lcnt = (lq.max_yz_meta >> 16u) & 0xFu;
            if (lcnt > 0u) {
                qmin_x = min(qmin_x, lq.min_xyz_max_x & 0xFFu);
                qmin_y = min(qmin_y, (lq.min_xyz_max_x >> 8u) & 0xFFu);
                qmin_z = min(qmin_z, (lq.min_xyz_max_x >> 16u) & 0xFFu);
                qmax_x = max(qmax_x, (lq.min_xyz_max_x >> 24u) & 0xFFu);
                qmax_y = max(qmax_y, lq.max_yz_meta & 0xFFu);
                qmax_z = max(qmax_z, (lq.max_yz_meta >> 8u) & 0xFFu);
                active_buckets = active_buckets + 1u;
                max_op = max(max_op, (lq.max_yz_meta >> 20u) & 0xFu);
                macro_emissive = macro_emissive | ((lq.max_yz_meta >> 26u) & 1u);

                let ls = wg_leaf_surf[g_start + b];
                let lfill = f32((ls.oct16_fill_sph >> 16u) & 0xFFu) * (1.0 / 255.0);
                let lmin_d = decode_quantized_aabb_min(lq, p_min, p_ext);
                let lmax_d = decode_quantized_aabb_max(lq, p_min, p_ext);
                let le = max(lmax_d - lmin_d, vec3<f32>(1e-4));
                let l_area = 0.5 * (le.x * le.y + le.y * le.z + le.z * le.x) * lfill;
                let bw = max(l_area, 1e-5);
                m_rad = m_rad + unpack_rgb9e5(ls.rgb9e5_rad) * bw;
                m_norm = m_norm + oct_decode_u16(ls.oct16_fill_sph) * bw;
                m_w = m_w + bw;
                m_sub_area = m_sub_area + l_area;
            }
        }
        var mg = QuantizedAabb8B(0u, 0u);
        var msurf = BucketSurfel8B(0u, 0u);
        if (active_buckets > 0u) {
            let w0 = qmin_x | (qmin_y << 8u) | (qmin_z << 16u) | (qmax_x << 24u);
            let meta_byte = (active_buckets & 0xFu) | ((max_op & 0xFu) << 4u);
            let m_flags = (macro_emissive & 1u) << 2u;
            let w1 = qmax_y | (qmax_z << 8u) | (meta_byte << 16u) | (m_flags << 24u);
            mg = QuantizedAabb8B(w0, w1);

            let gmin_d = decode_quantized_aabb_min(mg, p_min, p_ext);
            let gmax_d = decode_quantized_aabb_max(mg, p_min, p_ext);
            let ge = max(gmax_d - gmin_d, vec3<f32>(1e-4));
            let g_proj = max(0.5 * (ge.x * ge.y + ge.y * ge.z + ge.z * ge.x), 1e-5);
            let mfill = clamp(1.0 - exp(-m_sub_area / g_proj), 0.08, 0.99);
            let mfill_u8 = u32(round(mfill * 255.0)) & 0xFFu;
            msurf = BucketSurfel8B(
                pack_rgb9e5(m_rad / max(m_w, 1e-6)),
                oct_encode_u16(m_norm) | (mfill_u8 << 16u) | (230u << 24u)
            );
        }
        sub_buckets[blas_cid * SUB_CLUSTER_BUCKET_STRIDE + lid] = mg;
        sub_surfel_cards[blas_cid * SUB_CLUSTER_BUCKET_STRIDE + lid] = msurf;
    }
}
