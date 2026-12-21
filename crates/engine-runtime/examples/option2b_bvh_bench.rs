//! Option 2B Divergent 8-Splat BVH Probe-Ray & Spatial-Splitting Micro-Benchmark.
//!
//! Runs against a real scene (default `D:\Dev\SplaXProject-lunar-port\game\scenes\lunar_ring_port.ron`),
//! audits why current Cluster-BVH leaves overlap (`avg_overlap ≈ 59`), and measures real GPU
//! hardware timestamps (`TIMESTAMP_QUERY`) on:
//!   1. BVH topology & overlap across 5 strategies:
//!        - `C0_Baseline_256`: current 256-splat `SplatClusterGpu` TLAS
//!        - `C1_TightBounds_256`: same 256-splat leaves tightened to GPU `sub_buckets` union
//!        - `C2_KdSplit_256`: top-down longest-world-axis median KD-split into `<= 256`-splat leaves
//!        - `C3_KdSplit_256_Macro64`: `C2_KdSplit_256` with 64-splat macro-group TLAS leaves
//!        - `C5_KdSplit_64`: top-down KD-split directly into `<= 64`-splat leaves
//!   2. Existing `rt_dir_shadow_trace` (`960x540`) and `rt_glossy_trace` (`960x540`) speedup AND
//!      exact visual parity (`AvgVis` / `HitRate`) across all 5 strategies.
//!   3. Option 2B divergent & direction-grouped World RC probe rays (`32k`, `64k`, `128k` rays/frame)
//!      across cascade intervals (`C0 0.5..8m`, `C1 4..24m`, `C2 16..64m`, `C3 48..256m`), comparing:
//!        - Exact 8-splat `intersect_gaussian_adjugate`
//!        - Raw 8-splat AABB first-hit proxy (demonstrates 2.2x over-occlusion artifact)
//!        - True Option 2B pre-baked `BucketSurfel8B` (8B/bucket, ZERO `raw_splats`/`sub_perm` reads!)
//!          with tight bounding-sphere rejection + Cauchy areal fill-factor transmittance accumulation
//!        - Tier 2 Far Field 64-splat macro `BucketSurfel8B` transmittance proxy
//!        - Both surface-hemisphere probes and 3D-clipmap full-sphere octahedral probes.

use bytemuck::{Pod, Zeroable};
use engine_gpu::context::GpuContext;
use engine_gpu::splat_pool::{
    CLUSTER_FLAG_BOUNDARY_ORDERED, CLUSTER_FLAG_DYNAMIC, CLUSTER_FLAG_HAS_VOL,
    CLUSTER_FLAG_OPAQUE_ONLY, CLUSTER_FLAG_SUBDIVIDED, GpuInstance, INSTANCE_FLAG_ACTIVE,
    INSTANCE_FLAG_NO_SHADOW, INSTANCE_FLAG_VOLUMETRIC_MEDIA, INSTANCE_FLAG_WORLD_SPACE_LIVE,
    SplatClusterGpu,
};
use engine_render::shadow_bvh::{
    QuantizedAabb8B, SUB_CLUSTER_BUCKET_STRIDE, SUB_CLUSTER_PERM_WORDS, ShadowBvhNodeGpu,
    SubClusterBuildUniform,
};
use engine_runtime::host::EngineHost;
use engine_splat::types::SplatGpu;
use engine_vfs::ProjectContext;
use glam::{Mat4, Vec3};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

const PBR_COMMON_WGSL: &str =
    include_str!("../../engine-render/shaders/common/pbr_brdf.wgsl");
const SPLAT_ANIM_COMMON_WGSL: &str =
    include_str!("../../engine-render/shaders/common/splat_anim.wgsl");
const RAY_GAUSSIAN_COMMON_WGSL: &str =
    include_str!("../../engine-render/shaders/common/ray_gaussian.wgsl");

const SAH_BINS: usize = 8;
const MAX_WG_X: u32 = 65535;

/// Isolated Option 2B `cs_subcluster_build` prototype with:
/// - 2D workgroup dispatch (`wg_id.x + wg_id.y * MAX_WG_X`, supports >65,535 clusters)
/// - Isotropic uniform Morton scaling `(pos - p_min) / max_ext` (fixes anisotropic macro-group bloat)
/// - Pre-baked 8-byte `BucketSurfel8B` cards (`rgb9e5` albedo+emissive, `oct16` normal, Cauchy `fill_u8`,
///   tight `sphere_r_u8`) at `@binding(8)` (`8/8 SB`, `10.75 KB <= 16 KB` LDS — 100% WebGPU Core compliant!)
const SUBCLUSTER_SURFEL_BUILD_WGSL: &str = r#"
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
    sphere_radius_unused_err: u32,
    lod_budget: f32,
    parent_sphere: vec4<f32>,
};

struct SubClusterBuildUniform {
    // x = cluster_count, y = total_splats, z = anim_enabled, w = footprint_override
    counts_flags: vec4<u32>,
    // x = splat_scale, y = alpha_cutoff, z = sim_time, w = 0
    params: vec4<f32>,
};

// 8-byte pre-baked surfel card per 8-splat bucket (32) and 64-splat macro-group (4) = 288 B / cluster.
struct BucketSurfel8B {
    // Shared-exponent HDR linear RGB9E5 (albedo + emissive boost)
    rgb9e5_rad: u32,
    // bits[0..8]=oct_x, bits[8..16]=oct_y, bits[16..24]=fill_u8, bits[24..32]=sphere_ratio_u8
    oct16_fill_sph: u32,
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

// Workgroup LDS: 10,752 bytes total (strictly <= 16,384 B WebGPU Core limit!)
var<workgroup> wg_keys: array<u32, 256>;           // 1,024 B
var<workgroup> wg_bmin: array<vec3<f32>, 256>;     // 4,096 B
var<workgroup> wg_bmax: array<vec3<f32>, 256>;     // 4,096 B
var<workgroup> wg_op_valid: array<u32, 256>;       // 1,024 B
var<workgroup> wg_leaf_q: array<QuantizedAabb8B, 32>; // 256 B
var<workgroup> wg_leaf_surf: array<BucketSurfel8B, 32>; // 256 B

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

fn pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let rgb = clamp(rgb_in, vec3<f32>(0.0), vec3<f32>(65408.0));
    let max_c = max(max(rgb.r, rgb.g), rgb.b);
    if (max_c <= 1e-7) {
        return 0u;
    }
    let exp_shared = clamp(i32(floor(log2(max_c))) + 16, 0, 31);
    let denom = exp2(f32(exp_shared - 15 - 9));
    let rm = min(u32(floor(rgb.r / denom + 0.5)), 511u);
    let gm = min(u32(floor(rgb.g / denom + 0.5)), 511u);
    let bm = min(u32(floor(rgb.b / denom + 0.5)), 511u);
    return rm | (gm << 9u) | (bm << 18u) | (u32(exp_shared) << 27u);
}

fn unpack_rgb9e5(bits: u32) -> vec3<f32> {
    let exp_shared = i32((bits >> 27u) & 0x1Fu);
    let scale = exp2(f32(exp_shared - 15 - 9));
    let r = f32(bits & 0x1FFu);
    let g = f32((bits >> 9u) & 0x1FFu);
    let b = f32((bits >> 18u) & 0x1FFu);
    return vec3<f32>(r, g, b) * scale;
}

fn oct_encode_u16(n_in: vec3<f32>) -> u32 {
    let len2 = dot(n_in, n_in);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in * inverseSqrt(len2), len2 > 1e-6);
    var p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    let uv = clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let ox = u32(round(uv.x * 255.0)) & 0xFFu;
    let oy = u32(round(uv.y * 255.0)) & 0xFFu;
    return ox | (oy << 8u);
}

fn oct_decode_u16(bits: u32) -> vec3<f32> {
    let uv = vec2<f32>(f32(bits & 0xFFu), f32((bits >> 8u) & 0xFFu)) * (1.0 / 255.0);
    let f = uv * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn unpack_srgb_rgb_b(packed_f: f32) -> vec3<f32> {
    let bits = bitcast<u32>(packed_f);
    let sr = f32(bits & 0xFFu) * (1.0 / 255.0);
    let sg = f32((bits >> 8u) & 0xFFu) * (1.0 / 255.0);
    let sb = f32((bits >> 16u) & 0xFFu) * (1.0 / 255.0);
    return vec3<f32>(sr * sr, sg * sg, sb * sb);
}

fn unpack_snorm8_b(b: u32) -> f32 {
    return clamp(f32(i32(b << 24u) >> 24) / 127.0, -1.0, 1.0);
}

fn unpack_splat_normal_b(anim_w: f32, inst_flags: u32) -> vec3<f32> {
    let bits = bitcast<u32>(anim_w);
    if ((inst_flags & 256u) != 0u) {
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
        return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-6);
    }
    let n = vec3<f32>(
        unpack_snorm8_b(bits & 0xFFu),
        unpack_snorm8_b((bits >> 8u) & 0xFFu),
        unpack_snorm8_b((bits >> 16u) & 0xFFu)
    );
    return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-4);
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
    let count = min(c.count_opacity_flags & 0x1FFu, 256u);
    let s_mult = max(cfg.params.x, 0.2);
    let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * c.max_scale;
    let p_min = c.aabb_min - vec3<f32>(extra_pad);
    let p_max = c.aabb_max + vec3<f32>(extra_pad);
    let p_ext = max(p_max - p_min, vec3<f32>(1e-4));
    let inv_p_ext = vec3<f32>(1.0) / p_ext;
    // Isotropic uniform extent for Morton sorting so macro-groups stay cubical!
    let max_ext_uniform = max(max(p_ext.x, p_ext.y), p_ext.z);
    let inv_iso_ext = 1.0 / max_ext_uniform;

    let inst_len = arrayLength(&instances);
    let inst_valid = c.instance_idx < inst_len;
    let inst = instances[select(0u, c.instance_idx, inst_valid)];
    let inst_flags = inst.entity_id_flags.z;
    let inst_vol = (inst_flags & (INSTANCE_FLAG_VOLUMETRIC_MEDIA | INSTANCE_FLAG_NO_SHADOW)) != 0u;
    let mat_len = arrayLength(&materials);

    var sort_key = 0xFFFFFFFFu;
    var s_bmin = vec3<f32>(1e30);
    var s_bmax = vec3<f32>(-1e30);
    var op_valid = 0u;

    let s_idx = c.first_splat + lid;
    if (lid < count && s_idx < cfg.counts_flags.y && !inst_vol) {
        let s = raw_splats[s_idx];
        let meta_bits = bitcast<u32>(s.cov1_kind.w);
        var mat_id = inst.entity_id_flags.w;
        if ((inst_flags & 16u) != 0u) {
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
        sub_perm[cid * SUB_CLUSTER_PERM_WORDS + lid] = i0 | (i1 << 8u) | (i2 << 16u) | (i3 << 24u);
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
        var sum_rad = vec3<f32>(0.0);
        var sum_norm = vec3<f32>(0.0);
        var sum_w = 0.0;
        var sum_area = 0.0;

        for (var s = 0u; s < 8u; s = s + 1u) {
            let k = wg_keys[b_start + s];
            if (k == 0xFFFFFFFFu) { continue; }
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
                    // Ellipsoid 1.6-sigma effective cross-sectional area (matches alpha>=0.35 hit contour!)
                    let rx = sqrt(max(sp.cov0_color.x, 0.0)) * 1.6 * s_mult;
                    let ry = sqrt(max(sp.cov1_kind.x, 0.0)) * 1.6 * s_mult;
                    let rz = sqrt(max(sp.cov1_kind.z, 0.0)) * 1.6 * s_mult;
                    let eff_area = 1.04719755 * (rx * ry + ry * rz + rz * rx); // (pi/3) * (rx*ry + ry*rz + rz*rx)
                    let op = clamp(sp.pos_density.w, 0.0, 1.0);
                    let w = max(eff_area * op, 1e-5);
                    sum_area = sum_area + eff_area * op;

                    var alb = unpack_srgb_rgb_b(sp.cov0_color.w);
                    if ((inst_flags & 8u) != 0u) {
                        alb = alb * inst.tint_material.rgb;
                    }
                    let mb = bitcast<u32>(sp.cov1_kind.w);
                    var mid = inst.entity_id_flags.w;
                    if ((inst_flags & 16u) != 0u) {
                        mid = mid + (((mb >> 19u) & 0x1Fu) | (((mb >> 26u) & 0x3Fu) << 5u));
                    }
                    if (mid < mat_len) {
                        let mat_e = materials[mid].emissive_sss.xyz;
                        alb = alb + mat_e;
                    }
                    var sn = unpack_splat_normal_b(sp.anim_extra.w, inst_flags);
                    sum_rad = sum_rad + alb * w;
                    sum_norm = sum_norm + sn * w;
                    sum_w = sum_w + w;
                }
            }
        }
        let b_flags = (all_disc & 1u) | ((any_disc & 1u) << 1u);
        let qb = pack_quantized_aabb(lmin, lmax, p_min, inv_p_ext, valid_cnt, max_op, b_flags);
        wg_leaf_q[lid] = qb;
        sub_buckets[cid * SUB_CLUSTER_BUCKET_STRIDE + 4u + lid] = qb;

        var surf = BucketSurfel8B(0u, 0u);
        if (valid_cnt > 0u && sum_w > 1e-7) {
            let lcenter = 0.5 * (lmin + lmax);
            let lext = max(lmax - lmin, vec3<f32>(1e-4));
            let box_half_diag = max(length(0.5 * lext), 1e-4);
            // Compute tight bounding sphere around the 1.8-sigma splat cores inside this bucket
            var max_sph_r = 0.0;
            for (var s = 0u; s < 8u; s = s + 1u) {
                let k = wg_keys[b_start + s];
                if (k == 0xFFFFFFFFu) { continue; }
                let src = k & 0xFFu;
                if ((wg_op_valid[src] & 1u) == 0u) { continue; }
                let sp_idx = c.first_splat + src;
                if (sp_idx < cfg.counts_flags.y) {
                    let sp = raw_splats[sp_idx];
                    let r_core = sqrt(max(max(sp.cov0_color.x, sp.cov1_kind.x), sp.cov1_kind.z)) * 1.8 * s_mult;
                    max_sph_r = max(max_sph_r, length(sp.pos_density.xyz - lcenter) + r_core);
                }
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
        sub_surfel_cards[cid * SUB_CLUSTER_BUCKET_STRIDE + 4u + lid] = surf;
    }
    workgroupBarrier();

    // 3. Reduce 4 coarse 64-splat macro-groups + macro `BucketSurfel8B` (threads 0..4)
    if (lid < 4u) {
        let g_start = lid * 8u;
        var qmin_x = 255u; var qmin_y = 255u; var qmin_z = 255u;
        var qmax_x = 0u;   var qmax_y = 0u;   var qmax_z = 0u;
        var active_buckets = 0u;
        var max_op = 0u;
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
            let w1 = qmax_y | (qmax_z << 8u) | (meta_byte << 16u);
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
        sub_buckets[cid * SUB_CLUSTER_BUCKET_STRIDE + lid] = mg;
        sub_surfel_cards[cid * SUB_CLUSTER_BUCKET_STRIDE + lid] = msurf;
    }
}
"#;

/// Exact-splat & raw-AABB benchmark compute shader:
/// - `cs_primary_gbuf`: synthesizes visible 960x540 surface hits from real camera view
/// - `cs_probe_trace`: Exact 8-splat adjugate OR raw AABB proxy probe tracer
/// - `cs_shadow_bench`: production-equivalent `rt_dir_shadow_trace` traversal
/// - `cs_glossy_bench`: production-equivalent `rt_glossy_trace` traversal
///
/// Unified `out_buf[idx]` output convention for `time_compute_pass`:
///   - `x` = radiance / shadow_vis / glossy_t (anti-DCE payload)
///   - `y` = hit_flag / effective_occlusion `[0..1]` (averaged over all active elements)
///   - `z` = nodes_visited
///   - `w` = splats_tested
const BENCH_WGSL: &str = r#"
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
    sphere_radius_unused_err: u32,
    lod_budget: f32,
    parent_sphere: vec4<f32>,
};

struct SurfaceHit {
    pos_depth: vec4<f32>,  // xyz = world_pos, w = linear depth (0 = miss/sky)
    norm_rough: vec4<f32>, // xyz = world normal, w = roughness [0..1]
};

struct BenchUniform {
    cam_eye_fov: vec4<f32>,     // xyz = eye, w = tan_half_fov_y
    cam_fwd_aspect: vec4<f32>,  // xyz = forward, w = aspect
    cam_right_pad: vec4<f32>,   // xyz = right, w = splat_scale
    cam_up_invs2: vec4<f32>,    // xyz = up, w = inv_splat_scale_sq
    sun_dir_tmax: vec4<f32>,    // xyz = sun_dir, w = t_max
    dims_counts: vec4<u32>,     // x = width_or_raycount, y = height_or_rays_per_probe, z = bvh_node_count, w = mode_flags
    extra_params: vec4<u32>,    // x = t_min_mm, y = max_steps, z = frame_seed, w = valid_surface_count
};

@group(0) @binding(0) var<uniform> u: BenchUniform;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;
@group(0) @binding(2) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(3) var<storage, read> sub_buckets: array<QuantizedAabb8B>;
@group(0) @binding(4) var<storage, read> sub_perm: array<u32>;
@group(0) @binding(5) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(6) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(7) var<storage, read_write> surfaces: array<SurfaceHit>;
@group(0) @binding(8) var<storage, read_write> out_buf: array<vec4<f32>>;

fn hash_u32(v_in: u32) -> u32 {
    var v = v_in;
    v = (v ^ 61u) ^ (v >> 16u);
    v = v + (v << 3u);
    v = v ^ (v >> 4u);
    v = v * 0x27d4eb2du;
    v = v ^ (v >> 15u);
    return v;
}

fn rand_f32(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

fn unpack_srgb_rgb(packed_f: f32) -> vec3<f32> {
    let bits = bitcast<u32>(packed_f);
    let sr = f32(bits & 0xFFu) * (1.0 / 255.0);
    let sg = f32((bits >> 8u) & 0xFFu) * (1.0 / 255.0);
    let sb = f32((bits >> 16u) & 0xFFu) * (1.0 / 255.0);
    return vec3<f32>(sr * sr, sg * sg, sb * sb);
}

fn unpack_snorm8(b: u32) -> f32 {
    return clamp(f32(i32(b << 24u) >> 24) / 127.0, -1.0, 1.0);
}

fn unpack_splat_normal(anim_w: f32, inst_flags: u32) -> vec3<f32> {
    let bits = bitcast<u32>(anim_w);
    if ((inst_flags & 256u) != 0u) {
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
        return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-6);
    }
    let n = vec3<f32>(
        unpack_snorm8(bits & 0xFFu),
        unpack_snorm8((bits >> 8u) & 0xFFu),
        unpack_snorm8((bits >> 16u) & 0xFFu)
    );
    return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-4);
}

fn oct_decode_dir(uv: vec2<f32>) -> vec3<f32> {
    let f = uv * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn sample_cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(clamp(u1, 0.0, 0.9999));
    let phi = 6.283185307 * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - u1, 0.0));
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * x + b * y + n * z);
}

fn sample_ggx_vndf(v_local: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let a = clamp(alpha, 0.002, 1.0);
    let vh = normalize(vec3<f32>(a * v_local.x, a * v_local.y, max(v_local.z, 1e-4)));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(max(lensq, 1e-8)), lensq > 1e-7);
    let t2 = cross(vh, t1);
    let r = sqrt(clamp(u1, 0.0, 0.9999));
    let phi = 6.283185307 * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0)) * vh;
    return normalize(vec3<f32>(a * nh.x, a * nh.y, max(nh.z, 1e-4)));
}

struct ClosestHit {
    t: f32,
    splat_idx: u32,
    inst_idx: u32,
    hit: bool,
    nodes_visited: u32,
    splats_tested: u32,
};

fn ray_aabb_slab_raw(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin3 = min(t0, t1);
    let tmax3 = max(t0, t1);
    let tn = max(max(tmin3.x, tmin3.y), tmin3.z);
    let tf = min(min(tmax3.x, tmax3.y), tmax3.z);
    return vec2<f32>(tn, tf);
}

fn trace_closest_hit(
    ray_o: vec3<f32>,
    ray_d: vec3<f32>,
    t_min: f32,
    t_max_in: f32,
    max_steps: u32,
    alpha_thresh: f32,
    proxy_mode: u32
) -> ClosestHit {
    var res = ClosestHit(t_max_in, 0xFFFFFFFFu, 0u, false, 0u, 0u);
    let node_count = u.dims_counts.z;
    if (node_count == 0u) {
        return res;
    }
    let inv_d = safe_inv_dir(ray_d);
    let root_hit = ray_aabb_slab(ray_o, inv_d, bvh_nodes[0u].aabb_min, bvh_nodes[0u].aabb_max, t_min, res.t);
    if (root_hit.x > root_hit.y) {
        return res;
    }

    let s_mult = max(u.cam_right_pad.w, 0.2);
    let inv_s2 = u.cam_up_invs2.w;
    let inst_len = arrayLength(&instances);
    let splat_len = arrayLength(&raw_splats);

    var cached_inst = 0xFFFFFFFFu;
    var loc_o = ray_o;
    var loc_d = ray_d;
    var loc_inv_d = inv_d;
    var loc_valid = true;

    var stack: array<u32, 32>;
    var sp = 1u;
    stack[0u] = 0u;
    var steps = 0u;

    while (sp > 0u && steps < max_steps) {
        steps = steps + 1u;
        sp = sp - 1u;
        let ni = stack[sp];
        let node = bvh_nodes[ni];
        res.nodes_visited = res.nodes_visited + 1u;

        let nhit = ray_aabb_slab(ray_o, inv_d, node.aabb_min, node.aabb_max, t_min, res.t);
        if (nhit.x > nhit.y) {
            continue;
        }
        if ((node.node_meta & 0x80000000u) == 0u) {
            let l_idx = node.left_or_cluster;
            let r_idx = l_idx + 1u;
            let lh = ray_aabb_slab(ray_o, inv_d, bvh_nodes[l_idx].aabb_min, bvh_nodes[l_idx].aabb_max, t_min, res.t);
            let rh = ray_aabb_slab(ray_o, inv_d, bvh_nodes[r_idx].aabb_min, bvh_nodes[r_idx].aabb_max, t_min, res.t);
            let l_ok = lh.x <= lh.y;
            let r_ok = rh.x <= rh.y;
            if (l_ok && r_ok) {
                if (lh.x < rh.x) {
                    if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
                    if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
                } else {
                    if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
                    if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
                }
            } else if (l_ok) {
                if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
            } else if (r_ok) {
                if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
            }
            continue;
        }

        let cid = node.left_or_cluster;
        let c = clusters[cid];
        let inst_idx = c.instance_idx;
        if (inst_idx >= inst_len) { continue; }
        let is_world_live = (node.node_meta & (1u << 8u)) != 0u;
        let b_start = (node.node_meta >> 16u) & 0x3Fu;
        let b_count_raw = (node.node_meta >> 22u) & 0x3Fu;
        let b_count = select(b_count_raw, 32u, b_count_raw == 0u);

        if (proxy_mode == 2u && b_count <= 8u) {
            let raw_h = ray_aabb_slab_raw(ray_o, inv_d, node.aabb_min, node.aabb_max);
            if (raw_h.x <= raw_h.y && raw_h.x > t_min && raw_h.x < res.t) {
                let p_base = cid * SUB_CLUSTER_PERM_WORDS;
                let loc = sub_perm[p_base + b_start * 2u] & 0xFFu;
                if (loc != 0xFFu) {
                    let s_idx = c.first_splat + loc;
                    if (s_idx < splat_len) {
                        res.t = raw_h.x;
                        res.splat_idx = s_idx;
                        res.inst_idx = inst_idx;
                        res.hit = true;
                    }
                }
            }
            continue;
        }

        if (is_world_live) {
            if (cached_inst != 0xFFFFFFFEu) {
                cached_inst = 0xFFFFFFFEu;
                loc_o = ray_o; loc_d = ray_d; loc_inv_d = inv_d; loc_valid = true;
            }
        } else if (cached_inst != inst_idx) {
            cached_inst = inst_idx;
            let inst = instances[inst_idx];
            let xf = transform_ray_to_instance_local(inst.model, ray_o, ray_d);
            loc_valid = xf.valid;
            if (loc_valid) {
                loc_o = xf.origin; loc_d = xf.dir; loc_inv_d = safe_inv_dir(loc_d);
            }
        }
        if (!loc_valid) { continue; }

        let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * c.max_scale;
        let p_min = c.aabb_min - vec3<f32>(extra_pad);
        let p_max = c.aabb_max + vec3<f32>(extra_pad);
        let p_ext = max(p_max - p_min, vec3<f32>(1e-4));
        let b_base = cid * SUB_CLUSTER_BUCKET_STRIDE;
        let p_base = cid * SUB_CLUSTER_PERM_WORDS;

        if (b_count == 1u) {
            let lq = sub_buckets[b_base + 4u + b_start];
            let lcnt = quantized_aabb_count(lq);
            if (lcnt > 0u) {
                let lmin = decode_quantized_aabb_min(lq, p_min, p_ext);
                let lmax = decode_quantized_aabb_max(lq, p_min, p_ext);
                if (proxy_mode == 1u) {
                    let raw_bh = ray_aabb_slab_raw(loc_o, loc_inv_d, lmin, lmax);
                    if (raw_bh.x <= raw_bh.y && raw_bh.x > t_min && raw_bh.x < res.t) {
                        let loc = sub_perm[p_base + b_start * 2u] & 0xFFu;
                        if (loc != 0xFFu && c.first_splat + loc < splat_len) {
                            res.t = raw_bh.x; res.splat_idx = c.first_splat + loc; res.inst_idx = inst_idx; res.hit = true;
                        }
                    }
                    continue;
                }
                let lbh = ray_aabb_slab(loc_o, loc_inv_d, lmin, lmax, t_min, res.t);
                if (lbh.x <= lbh.y) {
                    let all_disc = ((lq.max_yz_meta >> 24u) & 1u) != 0u;
                    let pw0 = sub_perm[p_base + b_start * 2u];
                    let pw1 = sub_perm[p_base + b_start * 2u + 1u];
                    for (var s = 0u; s < lcnt; s = s + 1u) {
                        let word = select(pw0, pw1, s >= 4u);
                        let loc = (word >> ((s & 3u) * 8u)) & 0xFFu;
                        if (loc == 0xFFu) { continue; }
                        let s_idx = c.first_splat + loc;
                        if (s_idx >= splat_len) { continue; }
                        res.splats_tested = res.splats_tested + 1u;
                        let sp_g = raw_splats[s_idx];
                        let h = intersect_gaussian_adjugate(
                            loc_o, loc_d, sp_g.pos_density.xyz,
                            sp_g.cov0_color.xyz, sp_g.cov1_kind.xyz,
                            sp_g.pos_density.w, inv_s2, all_disc, t_min, res.t
                        );
                        if (h.alpha >= alpha_thresh && h.t < res.t) {
                            res.t = h.t; res.splat_idx = s_idx; res.inst_idx = inst_idx; res.hit = true;
                        }
                    }
                }
            }
        } else {
            let g_first = b_start / 8u;
            let g_end = min((b_start + b_count + 7u) / 8u, 4u);
            for (var g = g_first; g < g_end; g = g + 1u) {
                let mg = sub_buckets[b_base + g];
                if (quantized_aabb_count(mg) == 0u) { continue; }
                let gmin = decode_quantized_aabb_min(mg, p_min, p_ext);
                let gmax = decode_quantized_aabb_max(mg, p_min, p_ext);
                if (proxy_mode == 2u) {
                    let raw_gh = ray_aabb_slab_raw(loc_o, loc_inv_d, gmin, gmax);
                    if (raw_gh.x <= raw_gh.y && raw_gh.x > t_min && raw_gh.x < res.t) {
                        let loc = sub_perm[p_base + g * 16u] & 0xFFu;
                        if (loc != 0xFFu && c.first_splat + loc < splat_len) {
                            res.t = raw_gh.x; res.splat_idx = c.first_splat + loc; res.inst_idx = inst_idx; res.hit = true;
                        }
                    }
                    continue;
                }
                let gh = ray_aabb_slab(loc_o, loc_inv_d, gmin, gmax, t_min, res.t);
                if (gh.x > gh.y) { continue; }

                let b_lo = max(g * 8u, b_start);
                let b_hi = min(g * 8u + 8u, b_start + b_count);
                for (var b_idx = b_lo; b_idx < b_hi; b_idx = b_idx + 1u) {
                    let lq = sub_buckets[b_base + 4u + b_idx];
                    let lcnt = quantized_aabb_count(lq);
                    if (lcnt == 0u) { continue; }
                    let lmin = decode_quantized_aabb_min(lq, p_min, p_ext);
                    let lmax = decode_quantized_aabb_max(lq, p_min, p_ext);
                    if (proxy_mode == 1u) {
                        let raw_bh = ray_aabb_slab_raw(loc_o, loc_inv_d, lmin, lmax);
                        if (raw_bh.x <= raw_bh.y && raw_bh.x > t_min && raw_bh.x < res.t) {
                            let loc = sub_perm[p_base + b_idx * 2u] & 0xFFu;
                            if (loc != 0xFFu && c.first_splat + loc < splat_len) {
                                res.t = raw_bh.x; res.splat_idx = c.first_splat + loc; res.inst_idx = inst_idx; res.hit = true;
                            }
                        }
                        continue;
                    }
                    let lbh = ray_aabb_slab(loc_o, loc_inv_d, lmin, lmax, t_min, res.t);
                    if (lbh.x > lbh.y) { continue; }

                    let all_disc = ((lq.max_yz_meta >> 24u) & 1u) != 0u;
                    let pw0 = sub_perm[p_base + b_idx * 2u];
                    let pw1 = sub_perm[p_base + b_idx * 2u + 1u];
                    for (var s = 0u; s < lcnt; s = s + 1u) {
                        let word = select(pw0, pw1, s >= 4u);
                        let loc = (word >> ((s & 3u) * 8u)) & 0xFFu;
                        if (loc == 0xFFu) { continue; }
                        let s_idx = c.first_splat + loc;
                        if (s_idx >= splat_len) { continue; }
                        res.splats_tested = res.splats_tested + 1u;
                        let sp_g = raw_splats[s_idx];
                        let h = intersect_gaussian_adjugate(
                            loc_o, loc_d, sp_g.pos_density.xyz,
                            sp_g.cov0_color.xyz, sp_g.cov1_kind.xyz,
                            sp_g.pos_density.w, inv_s2, all_disc, t_min, res.t
                        );
                        if (h.alpha >= alpha_thresh && h.t < res.t) {
                            res.t = h.t; res.splat_idx = s_idx; res.inst_idx = inst_idx; res.hit = true;
                        }
                    }
                }
            }
        }
    }
    return res;
}

@compute @workgroup_size(8, 8, 1)
fn cs_primary_gbuf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_counts.x;
    let h = u.dims_counts.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let idx = gid.y * w + gid.x;
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let tan_half = u.cam_eye_fov.w;
    let aspect = u.cam_fwd_aspect.w;
    let ray_o = u.cam_eye_fov.xyz;
    let ray_d = normalize(
        u.cam_fwd_aspect.xyz
        + u.cam_right_pad.xyz * (ndc_x * tan_half * aspect)
        + u.cam_up_invs2.xyz * (ndc_y * tan_half)
    );
    let hit = trace_closest_hit(ray_o, ray_d, 0.1, 1500.0, 256u, 0.35, 0u);
    if (!hit.hit) {
        surfaces[idx] = SurfaceHit(vec4<f32>(0.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 1.0));
        return;
    }
    let sp = raw_splats[hit.splat_idx];
    let inst = instances[hit.inst_idx];
    let iflags = inst.entity_id_flags.z;
    var n = unpack_splat_normal(sp.anim_extra.w, iflags);
    if ((iflags & 2u) == 0u) {
        let m3 = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
        let wn = m3 * n;
        n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn), dot(wn, wn) > 1e-6);
    }
    if (dot(n, -ray_d) < 0.0) { n = -n; }
    let wp = ray_o + ray_d * hit.t;
    let depth = dot(wp - ray_o, u.cam_fwd_aspect.xyz);
    let rough = 0.08 + 0.85 * rand_f32(idx * 747796405u + 2891336453u);
    surfaces[idx] = SurfaceHit(vec4<f32>(wp, max(depth, 0.1)), vec4<f32>(n, rough));
}

// mode_flags:
//   bit 0: 0 = warp-divergent (rays/probe adjacent in warp), 1 = direction-grouped (same oct dir across 64 probes)
//   bits [1..3]: proxy_mode (0 = exact 8-splat adjugate, 1 = raw 8-splat AABB proxy, 2 = raw 64-splat macro AABB proxy)
//   bit 3: 0 = surface-hemisphere probe, 1 = 3D clipmap full-sphere probe
@compute @workgroup_size(64, 1, 1)
fn cs_probe_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ray_idx = gid.x;
    let total_rays = u.dims_counts.x;
    if (ray_idx >= total_rays) { return; }
    let rays_per_probe = max(u.dims_counts.y, 1u);
    let mode_flags = u.dims_counts.w;
    let dir_grouped = (mode_flags & 1u) != 0u;
    let proxy_mode = (mode_flags >> 1u) & 3u;
    let full_sphere = (mode_flags & 8u) != 0u;
    let valid_surf_n = max(u.extra_params.w, 1u);
    let max_steps = max(u.extra_params.y, 64u);
    let t_min = max(f32(u.extra_params.x) * 0.001, 0.05);
    let t_max = u.sun_dir_tmax.w;

    var probe_id: u32;
    var dir_slot: u32;
    if (dir_grouped) {
        let num_probes = max(total_rays / rays_per_probe, 1u);
        dir_slot = ray_idx / num_probes;
        probe_id = ray_idx % num_probes;
    } else {
        probe_id = ray_idx / rays_per_probe;
        dir_slot = ray_idx % rays_per_probe;
    }

    let surf_idx = (probe_id * 97u + u.extra_params.z * 13u) % valid_surf_n;
    let sh = surfaces[surf_idx];
    let n = sh.norm_rough.xyz;
    let origin = sh.pos_depth.xyz + n * select(0.12, 0.60, full_sphere);

    var ray_d: vec3<f32>;
    if (dir_grouped || full_sphere) {
        let oct_dim = select(4u, 8u, rays_per_probe > 16u);
        let ox = dir_slot % oct_dim;
        let oy = (dir_slot / oct_dim) % oct_dim;
        let uv = (vec2<f32>(f32(ox), f32(oy)) + vec2<f32>(0.5)) / f32(oct_dim);
        ray_d = oct_decode_dir(uv);
        if (!full_sphere && dot(ray_d, n) < 0.0) {
            ray_d = -ray_d;
        }
    } else {
        let s0 = ray_idx * 1664525u + u.extra_params.z * 1013904223u;
        let u1 = rand_f32(s0);
        let u2 = rand_f32(s0 ^ 0x9E3779B9u);
        ray_d = sample_cosine_hemisphere(n, u1, u2);
    }

    let hit = trace_closest_hit(origin, ray_d, t_min, t_max, max_steps, 0.35, proxy_mode);
    var rad = vec3<f32>(0.18, 0.24, 0.36);
    var hit_flag = 0.0;
    if (hit.hit) {
        let hs = raw_splats[hit.splat_idx];
        let hinst = instances[hit.inst_idx];
        let hflags = hinst.entity_id_flags.z;
        var alb = unpack_srgb_rgb(hs.cov0_color.w);
        if ((hflags & 8u) != 0u) { alb = alb * hinst.tint_material.rgb; }
        var hn = unpack_splat_normal(hs.anim_extra.w, hflags);
        if ((hflags & 2u) == 0u) {
            let m3 = mat3x3<f32>(hinst.model[0].xyz, hinst.model[1].xyz, hinst.model[2].xyz);
            let wn = m3 * hn;
            hn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn), dot(wn, wn) > 1e-6);
        }
        let ndl = max(dot(hn, normalize(u.sun_dir_tmax.xyz)), 0.0);
        rad = alb * (ndl * 2.5 + 0.18);
        hit_flag = 1.0;
    }
    out_buf[ray_idx] = vec4<f32>(rad.x + rad.y + rad.z, hit_flag, f32(hit.nodes_visited), f32(hit.splats_tested));
}

@compute @workgroup_size(8, 8, 1)
fn cs_shadow_bench(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_counts.x;
    let h = u.dims_counts.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let idx = gid.y * w + gid.x;
    let sh = surfaces[idx];
    if (sh.pos_depth.w <= 0.0) {
        out_buf[idx] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        return;
    }
    let world_pos = sh.pos_depth.xyz;
    let n_world = sh.norm_rough.xyz;
    let sun_dir = normalize(u.sun_dir_tmax.xyz);
    if (dot(n_world, sun_dir) <= 0.0) {
        out_buf[idx] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        return;
    }

    let ray_o = world_pos + n_world * 0.06;
    let ray_d = sun_dir;
    let t_min = 0.04;
    let t_max = u.sun_dir_tmax.w;
    let inv_d = safe_inv_dir(ray_d);
    if (u.dims_counts.z == 0u) {
        out_buf[idx] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        return;
    }
    let root_hit = ray_aabb_slab(ray_o, inv_d, bvh_nodes[0u].aabb_min, bvh_nodes[0u].aabb_max, t_min, t_max);
    if (root_hit.x > root_hit.y) {
        out_buf[idx] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        return;
    }

    let s_mult = max(u.cam_right_pad.w, 0.2);
    let inv_s2 = u.cam_up_invs2.w;
    let alpha_cutoff = 0.25;
    let min_op_q4 = u32(floor(alpha_cutoff * 15.0));
    let inst_len = arrayLength(&instances);
    let splat_len = arrayLength(&raw_splats);

    var trans = 1.0;
    var nodes_v = 0u;
    var splats_t = 0u;

    var cached_inst = 0xFFFFFFFFu;
    var loc_o = ray_o; var loc_d = ray_d; var loc_inv_d = inv_d; var loc_valid = true;

    var stack: array<u32, 32>;
    var sp = 1i;
    stack[0] = 0u;

    while (sp > 0) {
        sp = sp - 1;
        let ni = stack[sp];
        let node = bvh_nodes[ni];
        nodes_v = nodes_v + 1u;
        if ((node.node_meta & 0x80000000u) == 0u) {
            let l_idx = node.left_or_cluster;
            let r_idx = l_idx + 1u;
            let hl = ray_aabb_slab(ray_o, inv_d, bvh_nodes[l_idx].aabb_min, bvh_nodes[l_idx].aabb_max, t_min, t_max);
            let hr = ray_aabb_slab(ray_o, inv_d, bvh_nodes[r_idx].aabb_min, bvh_nodes[r_idx].aabb_max, t_min, t_max);
            let ok_l = hl.x <= hl.y;
            let ok_r = hr.x <= hr.y;
            if (ok_l && ok_r) {
                if (hl.x <= hr.x) {
                    if (sp < 30) { stack[sp] = r_idx; stack[sp + 1] = l_idx; sp = sp + 2; }
                } else {
                    if (sp < 30) { stack[sp] = l_idx; stack[sp + 1] = r_idx; sp = sp + 2; }
                }
            } else if (ok_l) {
                if (sp < 31) { stack[sp] = l_idx; sp = sp + 1; }
            } else if (ok_r) {
                if (sp < 31) { stack[sp] = r_idx; sp = sp + 1; }
            }
            continue;
        }

        let cid = node.left_or_cluster;
        let cl = clusters[cid];
        let inst_idx = cl.instance_idx;
        if (inst_idx >= inst_len) { continue; }
        let is_world_live = (node.node_meta & (1u << 8u)) != 0u;
        if (is_world_live) {
            if (cached_inst != 0xFFFFFFFEu) {
                cached_inst = 0xFFFFFFFEu;
                loc_o = ray_o; loc_d = ray_d; loc_inv_d = inv_d; loc_valid = true;
            }
        } else if (cached_inst != inst_idx) {
            cached_inst = inst_idx;
            let inst = instances[inst_idx];
            let xf = transform_ray_to_instance_local(inst.model, ray_o, ray_d);
            loc_valid = xf.valid;
            if (loc_valid) { loc_o = xf.origin; loc_d = xf.dir; loc_inv_d = safe_inv_dir(loc_d); }
        }
        if (!loc_valid) { continue; }

        let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * cl.max_scale;
        let p_min = cl.aabb_min - vec3<f32>(extra_pad);
        let p_max = cl.aabb_max + vec3<f32>(extra_pad);
        let p_ext = max(p_max - p_min, vec3<f32>(1e-4));
        let cl_hit = ray_aabb_slab(loc_o, loc_inv_d, p_min, p_max, t_min, t_max);
        if (cl_hit.x > cl_hit.y) { continue; }

        let b_start = (node.node_meta >> 16u) & 0x3Fu;
        let b_count_raw = (node.node_meta >> 22u) & 0x3Fu;
        let b_count = select(b_count_raw, 32u, b_count_raw == 0u);
        let b_base = cid * SUB_CLUSTER_BUCKET_STRIDE;
        let p_base = cid * SUB_CLUSTER_PERM_WORDS;

        let g_first = b_start / 8u;
        let g_end = min((b_start + b_count + 7u) / 8u, 4u);
        for (var g = g_first; g < g_end; g = g + 1u) {
            let mg = sub_buckets[b_base + g];
            if (quantized_aabb_count(mg) == 0u || ((mg.max_yz_meta >> 20u) & 0xFu) < min_op_q4) { continue; }
            let mg_min = decode_quantized_aabb_min(mg, p_min, p_ext);
            let mg_max = decode_quantized_aabb_max(mg, p_min, p_ext);
            let mgh = ray_aabb_slab(loc_o, loc_inv_d, mg_min, mg_max, t_min, t_max);
            if (mgh.x > mgh.y) { continue; }
            let b_lo = max(g * 8u, b_start);
            let b_hi = min(g * 8u + 8u, b_start + b_count);
            for (var b_idx = b_lo; b_idx < b_hi; b_idx = b_idx + 1u) {
                let qb = sub_buckets[b_base + 4u + b_idx];
                let b_cnt = quantized_aabb_count(qb);
                if (b_cnt == 0u || ((qb.max_yz_meta >> 20u) & 0xFu) < min_op_q4) { continue; }
                let b_min = decode_quantized_aabb_min(qb, p_min, p_ext);
                let b_max = decode_quantized_aabb_max(qb, p_min, p_ext);
                let bh = ray_aabb_slab(loc_o, loc_inv_d, b_min, b_max, t_min, t_max);
                if (bh.x > bh.y) { continue; }
                let all_disc = ((qb.max_yz_meta >> 24u) & 1u) != 0u;
                let pw0 = sub_perm[p_base + b_idx * 2u];
                let pw1 = sub_perm[p_base + b_idx * 2u + 1u];
                for (var s = 0u; s < b_cnt; s = s + 1u) {
                    let word = select(pw0, pw1, s >= 4u);
                    let loc = (word >> ((s & 3u) * 8u)) & 0xFFu;
                    if (loc == 0xFFu) { continue; }
                    let s_idx = cl.first_splat + loc;
                    if (s_idx >= splat_len) { continue; }
                    splats_t = splats_t + 1u;
                    let sp_g = raw_splats[s_idx];
                    let h = intersect_gaussian_adjugate(
                        loc_o, loc_d, sp_g.pos_density.xyz,
                        sp_g.cov0_color.xyz, sp_g.cov1_kind.xyz,
                        sp_g.pos_density.w, inv_s2, all_disc, t_min, t_max
                    );
                    if (h.alpha >= alpha_cutoff) {
                        trans = trans * (1.0 - h.alpha);
                        if (trans < 0.02) {
                            out_buf[idx] = vec4<f32>(0.0, 1.0, f32(nodes_v), f32(splats_t));
                            return;
                        }
                    }
                }
            }
        }
    }
    out_buf[idx] = vec4<f32>(trans, 1.0 - trans, f32(nodes_v), f32(splats_t));
}

@compute @workgroup_size(8, 8, 1)
fn cs_glossy_bench(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_counts.x;
    let h = u.dims_counts.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let idx = gid.y * w + gid.x;
    let sh = surfaces[idx];
    if (sh.pos_depth.w <= 0.0) {
        out_buf[idx] = vec4<f32>(0.0);
        return;
    }
    let rough = sh.norm_rough.w;
    if (rough >= 0.55) {
        out_buf[idx] = vec4<f32>(0.0);
        return;
    }
    let world_pos = sh.pos_depth.xyz;
    let n = sh.norm_rough.xyz;
    let v_dir = normalize(u.cam_eye_fov.xyz - world_pos);
    let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
    let tan_x = normalize(cross(up_ref, n));
    let tan_y = cross(n, tan_x);
    let v_local = vec3<f32>(dot(v_dir, tan_x), dot(v_dir, tan_y), max(dot(v_dir, n), 0.01));
    let u1 = rand_f32(idx * 1664525u + u.extra_params.z);
    let u2 = rand_f32((idx ^ 0x9E3779B9u) * 1664525u + u.extra_params.z);
    let h_local = sample_ggx_vndf(v_local, rough * rough, u1 * 0.72, u2);
    let h_world = normalize(tan_x * h_local.x + tan_y * h_local.y + n * h_local.z);
    var r_dir = reflect(-v_dir, h_world);
    if (dot(r_dir, n) < 0.04) {
        r_dir = normalize(r_dir + n * (0.04 - dot(r_dir, n)));
    }
    let t_min = max(0.035, sh.pos_depth.w * 0.004);
    let ray_o = world_pos + n * max(0.025, sh.pos_depth.w * 0.003);
    let hit = trace_closest_hit(ray_o, r_dir, t_min, u.sun_dir_tmax.w, 96u, 0.35, 0u);
    // Unified out_buf: x = hit.t, y = hit_flag, z = nodes_visited, w = splats_tested
    out_buf[idx] = vec4<f32>(hit.t, select(0.0, 1.0, hit.hit), f32(hit.nodes_visited), f32(hit.splats_tested));
}
"#;

/// Dedicated Option 2B `BucketSurfel8B` Probe Tracer Shader — ZERO `raw_splats`, ZERO `sub_perm`, ZERO `materials`!
/// Demonstrates exact Option 2B Tier 1 (8-splat bucket surfel + sphere + fill-factor transmittance) and
/// Tier 2 Far Field (64-splat macro surfel transmittance) with only 5 read-only scene storage buffers (`7/8 SB` total).
const SURFEL_PROBE_WGSL: &str = r#"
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
    sphere_radius_unused_err: u32,
    lod_budget: f32,
    parent_sphere: vec4<f32>,
};

struct BucketSurfel8B {
    rgb9e5_rad: u32,
    oct16_fill_sph: u32,
};

struct SurfaceHit {
    pos_depth: vec4<f32>,
    norm_rough: vec4<f32>,
};

struct BenchUniform {
    cam_eye_fov: vec4<f32>,
    cam_fwd_aspect: vec4<f32>,
    cam_right_pad: vec4<f32>,
    cam_up_invs2: vec4<f32>,
    sun_dir_tmax: vec4<f32>,
    dims_counts: vec4<u32>,
    extra_params: vec4<u32>,
};

// Strictly NO raw_splats, NO sub_perm, NO materials! (7/8 SB total including bench I/O)
@group(0) @binding(0) var<uniform> u: BenchUniform;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;
@group(0) @binding(2) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(3) var<storage, read> sub_buckets: array<QuantizedAabb8B>;
@group(0) @binding(4) var<storage, read> sub_surfel_cards: array<BucketSurfel8B>;
@group(0) @binding(5) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(6) var<storage, read> surfaces: array<SurfaceHit>;
@group(0) @binding(7) var<storage, read_write> out_buf: array<vec4<f32>>;

fn hash_u32_s(v_in: u32) -> u32 {
    var v = v_in;
    v = (v ^ 61u) ^ (v >> 16u);
    v = v + (v << 3u);
    v = v ^ (v >> 4u);
    v = v * 0x27d4eb2du;
    v = v ^ (v >> 15u);
    return v;
}

fn rand_f32_s(seed: u32) -> f32 {
    return f32(hash_u32_s(seed) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

fn oct_decode_dir_s(uv: vec2<f32>) -> vec3<f32> {
    let f = uv * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn sample_cosine_hemisphere_s(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(clamp(u1, 0.0, 0.9999));
    let phi = 6.283185307 * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - u1, 0.0));
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * x + b * y + n * z);
}

fn unpack_rgb9e5_s(bits: u32) -> vec3<f32> {
    let exp_shared = i32((bits >> 27u) & 0x1Fu);
    let scale = exp2(f32(exp_shared - 15 - 9));
    return vec3<f32>(f32(bits & 0x1FFu), f32((bits >> 9u) & 0x1FFu), f32((bits >> 18u) & 0x1FFu)) * scale;
}

fn oct_decode_u16_s(bits: u32) -> vec3<f32> {
    let uv = vec2<f32>(f32(bits & 0xFFu), f32((bits >> 8u) & 0xFFu)) * (1.0 / 255.0);
    return oct_decode_dir_s(uv);
}

fn ray_aabb_slab_raw_s(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin3 = min(t0, t1);
    let tmax3 = max(t0, t1);
    return vec2<f32>(max(max(tmin3.x, tmin3.y), tmin3.z), min(min(tmax3.x, tmax3.y), tmax3.z));
}

// Fast ray-sphere intersection test in instance-local space (rejects inflated AABB corners!).
// Returns nearest valid t in (t_min, t_max), or -1.0 on miss.
fn ray_sphere_hit_t(ro: vec3<f32>, rd: vec3<f32>, center: vec3<f32>, radius: f32, t_min: f32, t_max: f32) -> f32 {
    let oc = ro - center;
    let a = max(dot(rd, rd), 1e-8);
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - a * c;
    if (disc < 0.0) {
        return -1.0;
    }
    let sd = sqrt(disc);
    let t0 = (-b - sd) / a;
    if (t0 > t_min && t0 < t_max) {
        return t0;
    }
    let t1 = (-b + sd) / a;
    // Only count entry if ray starts outside sphere or crosses midpoint past t_min
    let t_mid = -b / a;
    if (t1 > t_min && t_mid > t_min && t_mid < t_max) {
        return t_mid;
    }
    return -1.0;
}

// mode_flags:
//   bit 0: 0 = warp-divergent, 1 = direction-grouped
//   bit 1: 0 = 8-splat BucketSurfel8B (Tier 1), 1 = 64-splat Macro BucketSurfel8B (Tier 2 Far Field)
//   bit 3: 0 = surface-hemisphere probe, 1 = 3D-clipmap full-sphere probe
@compute @workgroup_size(64, 1, 1)
fn cs_probe_surfel_proxy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ray_idx = gid.x;
    let total_rays = u.dims_counts.x;
    if (ray_idx >= total_rays) { return; }

    let rays_per_probe = max(u.dims_counts.y, 1u);
    let mode_flags = u.dims_counts.w;
    let dir_grouped = (mode_flags & 1u) != 0u;
    let macro_mode = (mode_flags & 2u) != 0u;
    let full_sphere = (mode_flags & 8u) != 0u;
    let valid_surf_n = max(u.extra_params.w, 1u);
    let max_steps = max(u.extra_params.y, 64u);
    let t_min = max(f32(u.extra_params.x) * 0.001, 0.05);
    let t_max_in = u.sun_dir_tmax.w;

    var probe_id: u32;
    var dir_slot: u32;
    if (dir_grouped) {
        let num_probes = max(total_rays / rays_per_probe, 1u);
        dir_slot = ray_idx / num_probes;
        probe_id = ray_idx % num_probes;
    } else {
        probe_id = ray_idx / rays_per_probe;
        dir_slot = ray_idx % rays_per_probe;
    }

    let surf_idx = (probe_id * 97u + u.extra_params.z * 13u) % valid_surf_n;
    let sh = surfaces[surf_idx];
    let n = sh.norm_rough.xyz;
    let ray_o = sh.pos_depth.xyz + n * select(0.12, 0.60, full_sphere);

    var ray_d: vec3<f32>;
    if (dir_grouped || full_sphere) {
        let oct_dim = select(4u, 8u, rays_per_probe > 16u);
        let ox = dir_slot % oct_dim;
        let oy = (dir_slot / oct_dim) % oct_dim;
        let uv = (vec2<f32>(f32(ox), f32(oy)) + vec2<f32>(0.5)) / f32(oct_dim);
        ray_d = oct_decode_dir_s(uv);
        if (!full_sphere && dot(ray_d, n) < 0.0) {
            ray_d = -ray_d;
        }
    } else {
        let s0 = ray_idx * 1664525u + u.extra_params.z * 1013904223u;
        let u1 = rand_f32_s(s0);
        let u2 = rand_f32_s(s0 ^ 0x9E3779B9u);
        ray_d = sample_cosine_hemisphere_s(n, u1, u2);
    }

    let node_count = u.dims_counts.z;
    let sun_dir = normalize(u.sun_dir_tmax.xyz);
    var rad_acc = vec3<f32>(0.0);
    var trans = 1.0;
    var t_cur = t_max_in;
    var nodes_v = 0u;
    var buckets_t = 0u;

    if (node_count > 0u) {
        let inv_d = safe_inv_dir(ray_d);
        let root_hit = ray_aabb_slab(ray_o, inv_d, bvh_nodes[0u].aabb_min, bvh_nodes[0u].aabb_max, t_min, t_cur);
        if (root_hit.x <= root_hit.y) {
            let s_mult = max(u.cam_right_pad.w, 0.2);
            let inst_len = arrayLength(&instances);

            var cached_inst = 0xFFFFFFFFu;
            var loc_o = ray_o; var loc_d = ray_d; var loc_inv_d = inv_d; var loc_valid = true;
            var cached_m3 = mat3x3<f32>(
                vec3<f32>(1.0, 0.0, 0.0),
                vec3<f32>(0.0, 1.0, 0.0),
                vec3<f32>(0.0, 0.0, 1.0)
            );

            var stack: array<u32, 32>;
            var sp = 1u;
            stack[0u] = 0u;
            var steps = 0u;

            while (sp > 0u && steps < max_steps && trans > 0.08) {
                steps = steps + 1u;
                sp = sp - 1u;
                let ni = stack[sp];
                let node = bvh_nodes[ni];
                nodes_v = nodes_v + 1u;

                let nhit = ray_aabb_slab(ray_o, inv_d, node.aabb_min, node.aabb_max, t_min, t_cur);
                if (nhit.x > nhit.y) { continue; }

                if ((node.node_meta & 0x80000000u) == 0u) {
                    let l_idx = node.left_or_cluster;
                    let r_idx = l_idx + 1u;
                    let lh = ray_aabb_slab(ray_o, inv_d, bvh_nodes[l_idx].aabb_min, bvh_nodes[l_idx].aabb_max, t_min, t_cur);
                    let rh = ray_aabb_slab(ray_o, inv_d, bvh_nodes[r_idx].aabb_min, bvh_nodes[r_idx].aabb_max, t_min, t_cur);
                    let l_ok = lh.x <= lh.y;
                    let r_ok = rh.x <= rh.y;
                    if (l_ok && r_ok) {
                        if (lh.x < rh.x) {
                            if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
                            if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
                        } else {
                            if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
                            if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
                        }
                    } else if (l_ok) {
                        if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
                    } else if (r_ok) {
                        if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
                    }
                    continue;
                }

                let cid = node.left_or_cluster;
                let c = clusters[cid];
                let inst_idx = c.instance_idx;
                if (inst_idx >= inst_len) { continue; }
                let is_world_live = (node.node_meta & (1u << 8u)) != 0u;
                let b_start = (node.node_meta >> 16u) & 0x3Fu;
                let b_count_raw = (node.node_meta >> 22u) & 0x3Fu;
                let b_count = select(b_count_raw, 32u, b_count_raw == 0u);
                let b_base = cid * SUB_CLUSTER_BUCKET_STRIDE;

                // Fast Tier 2 macro-leaf path when TLAS leaf is already a 64-splat macro-group
                if (macro_mode && b_count <= 8u) {
                    let g = b_start / 8u;
                    let surf = sub_surfel_cards[b_base + g];
                    let fill = f32((surf.oct16_fill_sph >> 16u) & 0xFFu) * (1.0 / 255.0);
                    if (fill > 0.01) {
                        let raw_h = ray_aabb_slab_raw_s(ray_o, inv_d, node.aabb_min, node.aabb_max);
                        if (raw_h.x <= raw_h.y && raw_h.x > t_min && raw_h.x < t_cur) {
                            buckets_t = buckets_t + 1u;
                            let alb = unpack_rgb9e5_s(surf.rgb9e5_rad);
                            var wn = oct_decode_u16_s(surf.oct16_fill_sph);
                            if (!is_world_live) {
                                let inst = instances[inst_idx];
                                let m3 = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
                                wn = normalize(m3 * wn);
                            }
                            let ndl = max(dot(wn, sun_dir), 0.0);
                            let s_rad = alb * (ndl * 2.5 + 0.18);
                            rad_acc = rad_acc + trans * fill * s_rad;
                            trans = trans * (1.0 - fill);
                            if (trans <= 0.08) { t_cur = min(t_cur, raw_h.x); }
                        }
                    }
                    continue;
                }

                if (is_world_live) {
                    if (cached_inst != 0xFFFFFFFEu) {
                        cached_inst = 0xFFFFFFFEu;
                        loc_o = ray_o; loc_d = ray_d; loc_inv_d = inv_d; loc_valid = true;
                        cached_m3 = mat3x3<f32>(
                            vec3<f32>(1.0, 0.0, 0.0),
                            vec3<f32>(0.0, 1.0, 0.0),
                            vec3<f32>(0.0, 0.0, 1.0)
                        );
                    }
                } else if (cached_inst != inst_idx) {
                    cached_inst = inst_idx;
                    let inst = instances[inst_idx];
                    let xf = transform_ray_to_instance_local(inst.model, ray_o, ray_d);
                    loc_valid = xf.valid;
                    if (loc_valid) {
                        loc_o = xf.origin; loc_d = xf.dir; loc_inv_d = safe_inv_dir(loc_d);
                        cached_m3 = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
                    }
                }
                if (!loc_valid) { continue; }

                let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * c.max_scale;
                let p_min = c.aabb_min - vec3<f32>(extra_pad);
                let p_max = c.aabb_max + vec3<f32>(extra_pad);
                let p_ext = max(p_max - p_min, vec3<f32>(1e-4));

                let g_first = b_start / 8u;
                let g_end = min((b_start + b_count + 7u) / 8u, 4u);
                for (var g = g_first; g < g_end; g = g + 1u) {
                    if (trans <= 0.08) { break; }
                    let mg = sub_buckets[b_base + g];
                    if (quantized_aabb_count(mg) == 0u) { continue; }
                    let gmin = decode_quantized_aabb_min(mg, p_min, p_ext);
                    let gmax = decode_quantized_aabb_max(mg, p_min, p_ext);

                    if (macro_mode) {
                        let raw_gh = ray_aabb_slab_raw_s(loc_o, loc_inv_d, gmin, gmax);
                        if (raw_gh.x <= raw_gh.y && raw_gh.x > t_min && raw_gh.x < t_cur) {
                            let surf = sub_surfel_cards[b_base + g];
                            let fill = f32((surf.oct16_fill_sph >> 16u) & 0xFFu) * (1.0 / 255.0);
                            if (fill > 0.01) {
                                buckets_t = buckets_t + 1u;
                                let alb = unpack_rgb9e5_s(surf.rgb9e5_rad);
                                let wn = normalize(cached_m3 * oct_decode_u16_s(surf.oct16_fill_sph));
                                let ndl = max(dot(wn, sun_dir), 0.0);
                                rad_acc = rad_acc + trans * fill * (alb * (ndl * 2.5 + 0.18));
                                trans = trans * (1.0 - fill);
                                if (trans <= 0.08) { t_cur = min(t_cur, raw_gh.x); }
                            }
                        }
                        continue;
                    }

                    let gh = ray_aabb_slab(loc_o, loc_inv_d, gmin, gmax, t_min, t_cur);
                    if (gh.x > gh.y) { continue; }

                    let b_lo = max(g * 8u, b_start);
                    let b_hi = min(g * 8u + 8u, b_start + b_count);
                    for (var b_idx = b_lo; b_idx < b_hi; b_idx = b_idx + 1u) {
                        if (trans <= 0.08) { break; }
                        let lq = sub_buckets[b_base + 4u + b_idx];
                        if (quantized_aabb_count(lq) == 0u) { continue; }
                        let lmin = decode_quantized_aabb_min(lq, p_min, p_ext);
                        let lmax = decode_quantized_aabb_max(lq, p_min, p_ext);
                        let raw_bh = ray_aabb_slab_raw_s(loc_o, loc_inv_d, lmin, lmax);
                        if (raw_bh.x > raw_bh.y || raw_bh.y <= t_min || raw_bh.x >= t_cur) { continue; }

                        let surf = sub_surfel_cards[b_base + 4u + b_idx];
                        let fill = f32((surf.oct16_fill_sph >> 16u) & 0xFFu) * (1.0 / 255.0);
                        let sph_ratio = f32((surf.oct16_fill_sph >> 24u) & 0xFFu) * (1.0 / 255.0);
                        if (fill <= 0.01) { continue; }

                        let lcenter = 0.5 * (lmin + lmax);
                        let sph_r = length(0.5 * (lmax - lmin)) * sph_ratio;
                        let st = ray_sphere_hit_t(loc_o, loc_d, lcenter, sph_r, t_min, t_cur);
                        if (st < 0.0) { continue; }

                        buckets_t = buckets_t + 1u;
                        let alb = unpack_rgb9e5_s(surf.rgb9e5_rad);
                        let wn = normalize(cached_m3 * oct_decode_u16_s(surf.oct16_fill_sph));
                        let ndl = max(dot(wn, sun_dir), 0.0);
                        rad_acc = rad_acc + trans * fill * (alb * (ndl * 2.5 + 0.18));
                        trans = trans * (1.0 - fill);
                        if (trans <= 0.08) { t_cur = min(t_cur, st); }
                    }
                }
            }
        }
    }

    let sky = vec3<f32>(0.18, 0.24, 0.36);
    let final_rad = rad_acc + trans * sky;
    // x = radiance sum, y = effective occlusion (1 - trans, apples-to-apples with exact hit rate!), z = nodes, w = surfel hits
    out_buf[ray_idx] = vec4<f32>(
        final_rad.x + final_rad.y + final_rad.z,
        1.0 - trans,
        f32(nodes_v),
        f32(buckets_t)
    );
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct SurfaceHit {
    pos_depth: [f32; 4],
    norm_rough: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct BenchUniform {
    cam_eye_fov: [f32; 4],
    cam_fwd_aspect: [f32; 4],
    cam_right_pad: [f32; 4],
    cam_up_invs2: [f32; 4],
    sun_dir_tmax: [f32; 4],
    dims_counts: [u32; 4],
    extra_params: [u32; 4],
}

#[derive(Copy, Clone)]
struct LeafPrim {
    aabb_min: Vec3,
    aabb_max: Vec3,
    centroid: Vec3,
    cluster_idx: u32,
    meta: u32,
}

#[inline]
fn pack_leaf_meta_range(max_op_u8: u32, flags: u32, b_start: u32, b_count: u32) -> u32 {
    0x8000_0000u32
        | (max_op_u8 & 0xFF)
        | ((flags & 0xFF) << 8)
        | ((b_start & 0x3F) << 16)
        | ((b_count & 0x3F) << 22)
}

#[inline]
fn transform_aabb_arvo(model: &[[f32; 4]; 4], bmin: Vec3, bmax: Vec3) -> (Vec3, Vec3) {
    let m = Mat4::from_cols_array_2d(model);
    let mut out_min = m.w_axis.truncate();
    let mut out_max = out_min;
    let cols = [m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate()];
    let lo = [bmin.x, bmin.y, bmin.z];
    let hi = [bmax.x, bmax.y, bmax.z];
    for k in 0..3 {
        let a = cols[k] * lo[k];
        let b = cols[k] * hi[k];
        out_min += a.min(b);
        out_max += a.max(b);
    }
    (out_min, out_max)
}

#[inline]
fn aabb_half_area(bmin: Vec3, bmax: Vec3) -> f32 {
    let e = (bmax - bmin).max(Vec3::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

#[inline]
fn decode_q_aabb(q: QuantizedAabb8B, p_min: Vec3, p_ext: Vec3) -> (Vec3, Vec3, u32) {
    let cnt = (q.max_yz_meta >> 16) & 0xF;
    let qmin = Vec3::new(
        (q.min_xyz_max_x & 0xFF) as f32,
        ((q.min_xyz_max_x >> 8) & 0xFF) as f32,
        ((q.min_xyz_max_x >> 16) & 0xFF) as f32,
    );
    let qmax = Vec3::new(
        ((q.min_xyz_max_x >> 24) & 0xFF) as f32,
        (q.max_yz_meta & 0xFF) as f32,
        ((q.max_yz_meta >> 8) & 0xFF) as f32,
    );
    let scale = p_ext * (1.0 / 255.0);
    (p_min + qmin * scale, p_min + qmax * scale, cnt)
}

fn build_sah_tlas_from_prims(mut prims: Vec<LeafPrim>) -> Vec<ShadowBvhNodeGpu> {
    if prims.is_empty() {
        return Vec::new();
    }
    let n = prims.len();
    let mut nodes: Vec<ShadowBvhNodeGpu> = Vec::with_capacity(n * 2);
    nodes.push(ShadowBvhNodeGpu::default());

    struct Task {
        node_idx: usize,
        start: usize,
        end: usize,
    }
    let mut stack = Vec::with_capacity(64);
    stack.push(Task { node_idx: 0, start: 0, end: n });

    while let Some(task) = stack.pop() {
        let slice = &mut prims[task.start..task.end];
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for p in slice.iter() {
            bmin = bmin.min(p.aabb_min);
            bmax = bmax.max(p.aabb_max);
            cmin = cmin.min(p.centroid);
            cmax = cmax.max(p.centroid);
        }
        if slice.len() == 1 {
            let p = slice[0];
            nodes[task.node_idx] = ShadowBvhNodeGpu {
                aabb_min: p.aabb_min.to_array(),
                left_or_cluster: p.cluster_idx,
                aabb_max: p.aabb_max.to_array(),
                meta: p.meta,
            };
            continue;
        }
        let cext = cmax - cmin;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;
        let mut found_split = false;

        for axis in 0..3 {
            let extent = cext[axis];
            if extent <= 1e-5 { continue; }
            let inv_ext = (SAH_BINS as f32) / extent;
            let mut bin_min = [Vec3::splat(f32::INFINITY); SAH_BINS];
            let mut bin_max = [Vec3::splat(f32::NEG_INFINITY); SAH_BINS];
            let mut bin_cnt = [0u32; SAH_BINS];
            for p in slice.iter() {
                let b = (((p.centroid[axis] - cmin[axis]) * inv_ext) as usize).min(SAH_BINS - 1);
                bin_cnt[b] += 1;
                bin_min[b] = bin_min[b].min(p.aabb_min);
                bin_max[b] = bin_max[b].max(p.aabb_max);
            }
            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_cnt = [0u32; SAH_BINS - 1];
            let mut cur_min = Vec3::splat(f32::INFINITY);
            let mut cur_max = Vec3::splat(f32::NEG_INFINITY);
            let mut cur_cnt = 0u32;
            for i in 0..(SAH_BINS - 1) {
                if bin_cnt[i] > 0 {
                    cur_min = cur_min.min(bin_min[i]);
                    cur_max = cur_max.max(bin_max[i]);
                    cur_cnt += bin_cnt[i];
                }
                left_cnt[i] = cur_cnt;
                left_area[i] = if cur_cnt > 0 { aabb_half_area(cur_min, cur_max) } else { 0.0 };
            }
            cur_min = Vec3::splat(f32::INFINITY);
            cur_max = Vec3::splat(f32::NEG_INFINITY);
            cur_cnt = 0;
            for i in (0..(SAH_BINS - 1)).rev() {
                let r = i + 1;
                if bin_cnt[r] > 0 {
                    cur_min = cur_min.min(bin_min[r]);
                    cur_max = cur_max.max(bin_max[r]);
                    cur_cnt += bin_cnt[r];
                }
                if left_cnt[i] > 0 && cur_cnt > 0 {
                    let right_area = aabb_half_area(cur_min, cur_max);
                    let cost = left_area[i] * (left_cnt[i] as f32) + right_area * (cur_cnt as f32);
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_split_pos = cmin[axis] + extent * ((i + 1) as f32 / SAH_BINS as f32);
                        found_split = true;
                    }
                }
            }
        }

        let mut mid_rel = slice.len() / 2;
        if found_split {
            let mut i = 0usize;
            let mut j = slice.len();
            while i < j {
                if slice[i].centroid[best_axis] < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    slice.swap(i, j);
                }
            }
            if i > 0 && i < slice.len() {
                mid_rel = i;
            }
        }
        let mid = task.start + mid_rel;
        let left_idx = nodes.len();
        nodes.push(ShadowBvhNodeGpu::default());
        nodes.push(ShadowBvhNodeGpu::default());
        nodes[task.node_idx] = ShadowBvhNodeGpu {
            aabb_min: bmin.to_array(),
            left_or_cluster: left_idx as u32,
            aabb_max: bmax.to_array(),
            meta: 0,
        };
        stack.push(Task { node_idx: left_idx + 1, start: mid, end: task.end });
        stack.push(Task { node_idx: left_idx, start: task.start, end: mid });
    }
    nodes
}

#[derive(Copy, Clone, Debug)]
enum TlasStrategy {
    Baseline256,
    TightBounds256,
    MacroSplit64,
}

fn build_prims_for_strategy(
    clusters: &[SplatClusterGpu],
    instances: &[GpuInstance],
    sub_buckets: &[QuantizedAabb8B],
    splat_scale: f32,
    strategy: TlasStrategy,
) -> Vec<LeafPrim> {
    let s_mult = splat_scale.max(0.2);
    let extra_scale = (s_mult - 1.0).max(0.0);
    let mut prims = Vec::with_capacity(clusters.len() * 2);

    for (cid, c) in clusters.iter().enumerate() {
        let count = c.count();
        if count == 0 { continue; }
        let cflags = c.flags();
        if (cflags & CLUSTER_FLAG_SUBDIVIDED) != 0 { continue; }
        let Some(inst) = instances.get(c.instance_idx as usize) else { continue; };
        let inst_flags = inst.entity_id_flags[2];
        if (inst_flags & INSTANCE_FLAG_ACTIVE) == 0
            || (inst_flags & (INSTANCE_FLAG_VOLUMETRIC_MEDIA | INSTANCE_FLAG_NO_SHADOW)) != 0
        {
            continue;
        }
        if (cflags & CLUSTER_FLAG_HAS_VOL) != 0
            && (cflags & CLUSTER_FLAG_OPAQUE_ONLY) == 0
            && c.max_opacity_u8() == 0
        {
            continue;
        }

        let pad = Vec3::splat(extra_scale * 3.0 * c.max_scale.max(0.0));
        let p_min = Vec3::from(c.aabb_min) - pad;
        let p_max = Vec3::from(c.aabb_max) + pad;
        if !p_min.is_finite() || !p_max.is_finite() || p_min.x > p_max.x { continue; }
        let p_ext = (p_max - p_min).max(Vec3::splat(1e-4));

        let is_world_live = (inst_flags & INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0;
        let to_world = |lmin: Vec3, lmax: Vec3| -> (Vec3, Vec3) {
            if is_world_live { (lmin, lmax) } else { transform_aabb_arvo(&inst.model, lmin, lmax) }
        };

        let mut leaf_flags = 0u32;
        if is_world_live { leaf_flags |= 1 << 0; }
        if (cflags & CLUSTER_FLAG_DYNAMIC) != 0 { leaf_flags |= 1 << 1; }
        if (cflags & CLUSTER_FLAG_OPAQUE_ONLY) != 0 { leaf_flags |= 1 << 2; }

        let b_base = cid * (SUB_CLUSTER_BUCKET_STRIDE as usize);
        match strategy {
            TlasStrategy::Baseline256 => {
                let (wmin, wmax) = to_world(p_min, p_max);
                if wmin.is_finite() && wmax.is_finite() {
                    prims.push(LeafPrim {
                        aabb_min: wmin,
                        aabb_max: wmax,
                        centroid: (wmin + wmax) * 0.5,
                        cluster_idx: cid as u32,
                        meta: pack_leaf_meta_range(c.max_opacity_u8(), leaf_flags, 0, 32),
                    });
                }
            }
            TlasStrategy::TightBounds256 => {
                let mut umin = Vec3::splat(f32::INFINITY);
                let mut umax = Vec3::splat(f32::NEG_INFINITY);
                let mut any = false;
                for g in 0..4usize {
                    let (gmin, gmax, cnt) = decode_q_aabb(sub_buckets[b_base + g], p_min, p_ext);
                    if cnt > 0 {
                        umin = umin.min(gmin);
                        umax = umax.max(gmax);
                        any = true;
                    }
                }
                if !any { continue; }
                let (wmin, wmax) = to_world(umin, umax);
                if wmin.is_finite() && wmax.is_finite() {
                    prims.push(LeafPrim {
                        aabb_min: wmin,
                        aabb_max: wmax,
                        centroid: (wmin + wmax) * 0.5,
                        cluster_idx: cid as u32,
                        meta: pack_leaf_meta_range(c.max_opacity_u8(), leaf_flags, 0, 32),
                    });
                }
            }
            TlasStrategy::MacroSplit64 => {
                for g in 0..4usize {
                    let (gmin, gmax, cnt) = decode_q_aabb(sub_buckets[b_base + g], p_min, p_ext);
                    if cnt == 0 { continue; }
                    let (wmin, wmax) = to_world(gmin, gmax);
                    if wmin.is_finite() && wmax.is_finite() {
                        prims.push(LeafPrim {
                            aabb_min: wmin,
                            aabb_max: wmax,
                            centroid: (wmin + wmax) * 0.5,
                            cluster_idx: cid as u32,
                            meta: pack_leaf_meta_range(
                                c.max_opacity_u8(),
                                leaf_flags,
                                (g * 8) as u32,
                                8,
                            ),
                        });
                    }
                }
            }
        }
    }
    prims
}

struct OverlapStats {
    leaf_count: usize,
    p50: f32,
    p75: f32,
    p95: f32,
    max: f32,
    avg_overlap: f32,
    max_overlap: usize,
}

fn compute_overlap_stats(prims: &[LeafPrim]) -> OverlapStats {
    let mut max_axes: Vec<f32> = prims
        .iter()
        .map(|p| (p.aabb_max - p.aabb_min).max_element())
        .collect();
    max_axes.sort_by(|a, b| a.total_cmp(b));
    let pct = |q: f32| -> f32 {
        if max_axes.is_empty() { return 0.0; }
        let idx = ((max_axes.len() - 1) as f32 * q).round() as usize;
        max_axes[idx.min(max_axes.len() - 1)]
    };

    let mut order: Vec<usize> = (0..prims.len()).collect();
    order.sort_by(|&a, &b| prims[a].aabb_min.x.total_cmp(&prims[b].aabb_min.x));
    let mut overlap = vec![0usize; prims.len()];
    for (i, &a) in order.iter().enumerate() {
        let amin = prims[a].aabb_min;
        let amax = prims[a].aabb_max;
        for &b in &order[(i + 1)..] {
            let bmin = prims[b].aabb_min;
            if bmin.x > amax.x { break; }
            let bmax = prims[b].aabb_max;
            if amin.y <= bmax.y && amax.y >= bmin.y && amin.z <= bmax.z && amax.z >= bmin.z {
                overlap[a] += 1;
                overlap[b] += 1;
            }
        }
    }
    let avg_overlap = if overlap.is_empty() {
        0.0
    } else {
        overlap.iter().sum::<usize>() as f32 / overlap.len() as f32
    };
    OverlapStats {
        leaf_count: prims.len(),
        p50: pct(0.50),
        p75: pct(0.75),
        p95: pct(0.95),
        max: max_axes.last().copied().unwrap_or(0.0),
        avg_overlap,
        max_overlap: overlap.iter().copied().max().unwrap_or(0),
    }
}

/// Top-down longest-world-axis median KD-split clustering into spatially disjoint `<= max_leaf` clusters,
/// preserving `CLUSTER_FLAG_DYNAMIC`, `CLUSTER_FLAG_HAS_VOL`, and `CLUSTER_FLAG_OPAQUE_ONLY`.
fn kd_recluster_active_splats(
    raw_splats: &[SplatGpu],
    clusters: &[SplatClusterGpu],
    instances: &[GpuInstance],
    max_leaf: usize,
) -> (Vec<SplatGpu>, Vec<SplatClusterGpu>) {
    let mut by_inst: Vec<(Vec<SplatGpu>, bool)> = vec![(Vec::new(), false); instances.len()];
    for c in clusters {
        let count = c.count() as usize;
        if count == 0 || (c.flags() & CLUSTER_FLAG_SUBDIVIDED) != 0 { continue; }
        let iid = c.instance_idx as usize;
        let Some(inst) = instances.get(iid) else { continue; };
        let iflags = inst.entity_id_flags[2];
        if (iflags & INSTANCE_FLAG_ACTIVE) == 0
            || (iflags & (INSTANCE_FLAG_VOLUMETRIC_MEDIA | INSTANCE_FLAG_NO_SHADOW)) != 0
        {
            continue;
        }
        let s0 = c.first_splat as usize;
        let s1 = (s0 + count).min(raw_splats.len());
        if s0 < s1 {
            by_inst[iid].0.extend_from_slice(&raw_splats[s0..s1]);
            by_inst[iid].1 |= (c.flags() & CLUSTER_FLAG_DYNAMIC) != 0;
        }
    }

    let mut out_splats: Vec<SplatGpu> = Vec::with_capacity(raw_splats.len());
    let mut out_clusters: Vec<SplatClusterGpu> =
        Vec::with_capacity(clusters.len() * (256 / max_leaf.max(1)));

    for (iid, (mut list, inst_dyn)) in by_inst.into_iter().enumerate() {
        if list.is_empty() { continue; }
        let inst = &instances[iid];
        let is_wl = (inst.entity_id_flags[2] & INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0;
        let m = Mat4::from_cols_array_2d(&inst.model);
        let axis_scale = if is_wl {
            Vec3::ONE
        } else {
            Vec3::new(
                m.x_axis.truncate().length().max(1e-4),
                m.y_axis.truncate().length().max(1e-4),
                m.z_axis.truncate().length().max(1e-4),
            )
        };

        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(0, list.len())];
        while let Some((lo, hi)) = stack.pop() {
            let len = hi - lo;
            if len <= max_leaf {
                ranges.push((lo, hi));
                continue;
            }
            let slice = &mut list[lo..hi];
            let mut pmin = Vec3::splat(f32::INFINITY);
            let mut pmax = Vec3::splat(f32::NEG_INFINITY);
            for s in slice.iter() {
                let p = Vec3::new(s.pos_density[0], s.pos_density[1], s.pos_density[2]);
                if p.is_finite() {
                    pmin = pmin.min(p);
                    pmax = pmax.max(p);
                }
            }
            let wext = (pmax - pmin) * axis_scale;
            let axis = if wext.x >= wext.y && wext.x >= wext.z {
                0usize
            } else if wext.y >= wext.z {
                1usize
            } else {
                2usize
            };
            let mid = len / 2;
            slice.select_nth_unstable_by(mid, |a, b| {
                a.pos_density[axis].total_cmp(&b.pos_density[axis])
            });
            stack.push((lo + mid, hi));
            stack.push((lo, lo + mid));
        }

        let first_inst_splat = out_splats.len() as u32;
        out_splats.extend_from_slice(&list);

        for (lo, hi) in ranges {
            let chunk = &list[lo..hi];
            let len = chunk.len();
            let mut cmin = Vec3::splat(f32::INFINITY);
            let mut cmax = Vec3::splat(f32::NEG_INFINITY);
            let mut max_scale = 0.0f32;
            let mut max_op = 0.0f32;
            let mut all_opaque = true;
            let mut any_vol = false;
            for s in chunk {
                let p = Vec3::new(s.pos_density[0], s.pos_density[1], s.pos_density[2]);
                let rx = s.cov0_color[0].max(0.0).sqrt() * 2.8;
                let ry = s.cov1_kind[0].max(0.0).sqrt() * 2.8;
                let rz = s.cov1_kind[2].max(0.0).sqrt() * 2.8;
                let rad = Vec3::new(rx, ry, rz).max(Vec3::splat(1e-4));
                if p.is_finite() {
                    cmin = cmin.min(p - rad);
                    cmax = cmax.max(p + rad);
                }
                let s_rad = (s.cov0_color[0] + s.cov1_kind[0] + s.cov1_kind[2]).max(0.0).sqrt();
                max_scale = max_scale.max(s_rad);
                let op = s.pos_density[3].clamp(0.0, 1.0);
                max_op = max_op.max(op);
                if op < 0.90 { all_opaque = false; }
                if s.is_volumetric_media() { any_vol = true; all_opaque = false; }
            }
            let mut flags = 0u32;
            if inst_dyn { flags |= CLUSTER_FLAG_DYNAMIC; }
            if any_vol { flags |= CLUSTER_FLAG_HAS_VOL; }
            if all_opaque { flags |= CLUSTER_FLAG_OPAQUE_ONLY; }
            let half = (cmax - cmin) * 0.5;
            let ctr = (cmin + cmax) * 0.5;
            out_clusters.push(SplatClusterGpu {
                aabb_min: cmin.to_array(),
                max_scale,
                aabb_max: cmax.to_array(),
                instance_idx: iid as u32,
                first_splat: first_inst_splat + lo as u32,
                count_opacity_flags: SplatClusterGpu::pack_meta(
                    len as u32,
                    (max_op * 255.0).round().clamp(0.0, 255.0) as u32,
                    flags,
                ),
                lod_error_packed: engine_gpu::splat_pool::LOD_ERROR_PACKED_LEAF_ROOT,
                lod_budget: len as f32,
                parent_sphere: [ctr.x, ctr.y, ctr.z, half.length()],
            });
        }
    }
    (out_splats, out_clusters)
}

fn wait_for_gpu(device: &wgpu::Device, queue: &wgpu::Queue) {
    let done = Arc::new(AtomicBool::new(false));
    let flag = done.clone();
    queue.on_submitted_work_done(move || flag.store(true, Ordering::Release));
    while !done.load(Ordering::Acquire) {
        device.poll(wgpu::Maintain::Wait);
    }
}

fn readback_buffer<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    count: usize,
) -> Vec<T> {
    if count == 0 {
        return Vec::new();
    }
    let bytes = (count * std::mem::size_of::<T>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_readback_staging"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bench_readback_enc"),
    });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
    queue.submit(Some(enc.finish()));
    let slice = staging.slice(..bytes);
    let done = Arc::new(AtomicBool::new(false));
    let flag = done.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        res.expect("map_async readback");
        flag.store(true, Ordering::Release);
    });
    while !done.load(Ordering::Acquire) {
        device.poll(wgpu::Maintain::Wait);
    }
    let data = slice.get_mapped_range();
    let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

struct SubClusterBuffers {
    buckets_buf: wgpu::Buffer,
    perm_buf: wgpu::Buffer,
    surfel_cards_buf: wgpu::Buffer,
    buckets_cpu: Vec<QuantizedAabb8B>,
}

struct SubClusterBuildArgs<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    bgl: &'a wgpu::BindGroupLayout,
    splats_buf: &'a wgpu::Buffer,
    clusters_buf: &'a wgpu::Buffer,
    instances_buf: &'a wgpu::Buffer,
    materials_buf: &'a wgpu::Buffer,
    cluster_count: u32,
    total_splats: u32,
    splat_scale: f32,
}

fn run_subcluster_build(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    args: &SubClusterBuildArgs<'_>,
) -> SubClusterBuffers {
    let n_cl = args.cluster_count.max(1);
    let bucket_count = (n_cl as usize) * (SUB_CLUSTER_BUCKET_STRIDE as usize);
    let perm_words = (n_cl as usize) * (SUB_CLUSTER_PERM_WORDS as usize);

    let buckets_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_sub_buckets"),
        size: (bucket_count * std::mem::size_of::<QuantizedAabb8B>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let perm_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_sub_perm"),
        size: (perm_words * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let surfel_cards_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_sub_surfel_cards"),
        size: (bucket_count * 8) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dirty_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_dirty_dummy"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let u_val = SubClusterBuildUniform {
        counts_flags: [args.cluster_count, args.total_splats, 0, 0],
        params: [args.splat_scale, 0.25, 0.0, 0.0],
    };
    let u_buf = wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("bench_subcluster_u"),
            contents: bytemuck::bytes_of(&u_val),
            usage: wgpu::BufferUsages::UNIFORM,
        },
    );
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bench_subcluster_bg"),
        layout: args.bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: args.splats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: args.clusters_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: args.instances_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: args.materials_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buckets_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: perm_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: dirty_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: surfel_cards_buf.as_entire_binding() },
        ],
    });
    let wg_x = n_cl.min(MAX_WG_X);
    let wg_y = n_cl.div_ceil(MAX_WG_X);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("bench_subcluster_enc"),
    });
    {
        let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bench_cs_subcluster_build"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(args.pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    queue.submit(Some(enc.finish()));
    wait_for_gpu(device, queue);
    let buckets_cpu: Vec<QuantizedAabb8B> = readback_buffer(device, queue, &buckets_buf, bucket_count);
    SubClusterBuffers { buckets_buf, perm_buf, surfel_cards_buf, buckets_cpu }
}

struct TimedResult {
    avg_ms: f32,
    p50_ms: f32,
    avg_payload_x: f32,
    hit_or_occ_rate: f32,
    avg_nodes: f32,
    avg_splats: f32,
}

struct TimePassArgs<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    bg: &'a wgpu::BindGroup,
    u_buf: &'a wgpu::Buffer,
    u_base: BenchUniform,
    dispatch: [u32; 3],
    out_buf: &'a wgpu::Buffer,
    sample_out_len: usize,
    warmup: usize,
    iters: usize,
}

fn time_compute_pass(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    args: &TimePassArgs<'_>,
) -> TimedResult {
    let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let ts_period_ns = queue.get_timestamp_period() as f64;
    let qs = has_ts.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("bench_ts_qs"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_ts_resolve"),
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    for w in 0..args.warmup {
        let mut ub = args.u_base;
        ub.extra_params[2] = w as u32;
        queue.write_buffer(args.u_buf, 0, bytemuck::bytes_of(&ub));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bench_warmup_pass"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bench_warmup"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(args.pipeline);
            cpass.set_bind_group(0, args.bg, &[]);
            cpass.dispatch_workgroups(args.dispatch[0], args.dispatch[1], args.dispatch[2]);
        }
        queue.submit(Some(enc.finish()));
    }
    wait_for_gpu(device, queue);

    let mut samples_ms = Vec::with_capacity(args.iters);
    for it in 0..args.iters {
        let mut ub = args.u_base;
        ub.extra_params[2] = (args.warmup + it) as u32;
        queue.write_buffer(args.u_buf, 0, bytemuck::bytes_of(&ub));
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bench_timed_pass"),
        });
        {
            let ts_writes = qs.as_ref().map(|q| wgpu::ComputePassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bench_timed"),
                timestamp_writes: ts_writes,
            });
            cpass.set_pipeline(args.pipeline);
            cpass.set_bind_group(0, args.bg, &[]);
            cpass.dispatch_workgroups(args.dispatch[0], args.dispatch[1], args.dispatch[2]);
        }
        if let Some(ref q) = qs {
            enc.resolve_query_set(q, 0..2, &resolve_buf, 0);
        }
        queue.submit(Some(enc.finish()));
        wait_for_gpu(device, queue);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms = if qs.is_some() {
            let ticks: Vec<u64> = readback_buffer(device, queue, &resolve_buf, 2);
            if ticks.len() == 2 && ticks[1] >= ticks[0] {
                ((ticks[1] - ticks[0]) as f64 * ts_period_ns / 1_000_000.0) as f32
            } else {
                wall_ms as f32
            }
        } else {
            wall_ms as f32
        };
        samples_ms.push(ms);
    }

    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = samples_ms.iter().sum::<f32>() / samples_ms.len().max(1) as f32;
    let p50_ms = samples_ms[samples_ms.len() / 2];

    // Full-buffer unbiased readback across ALL pixels / ALL rays!
    let out_data: Vec<[f32; 4]> = readback_buffer(device, queue, args.out_buf, args.sample_out_len);
    let mut sum_x = 0.0f64;
    let mut hits = 0.0f64;
    let mut nodes = 0.0f64;
    let mut splats = 0.0f64;
    let mut active = 0usize;
    for v in &out_data {
        sum_x += v[0] as f64;
        if v[2] > 0.0 {
            active += 1;
        }
        hits += v[1] as f64;
        nodes += v[2] as f64;
        splats += v[3] as f64;
    }
    let total_n = out_data.len().max(1) as f64;
    let active_n = active.max(1) as f64;
    TimedResult {
        avg_ms,
        p50_ms,
        avg_payload_x: (sum_x / total_n) as f32,
        hit_or_occ_rate: (hits / total_n) as f32,
        avg_nodes: (nodes / active_n) as f32,
        avg_splats: (splats / active_n) as f32,
    }
}

struct InstDiag {
    clusters: usize,
    wmin: Vec3,
    wmax: Vec3,
    max_srad: f32,
    splats: usize,
    iscale: f32,
    max_cl_posext: f32,
}

fn resolve_project_dir(raw: PathBuf) -> PathBuf {
    if raw.join("splax.project.ron").is_file() {
        return raw;
    }
    let nested = raw.join("game");
    if nested.join("splax.project.ron").is_file() {
        return nested;
    }
    raw
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut project_dir = PathBuf::from(r"D:\Dev\SplaXProject-lunar-port\game");
    let mut scene_path = PathBuf::from(r"D:\Dev\SplaXProject-lunar-port\game\scenes\lunar_ring_port.ron");
    let mut iters = 15usize;
    let mut audit_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--project" => {
                if let Some(v) = args.get(i + 1) {
                    project_dir = PathBuf::from(v);
                    i += 1;
                }
            }
            "--scene" => {
                if let Some(v) = args.get(i + 1) {
                    scene_path = PathBuf::from(v);
                    i += 1;
                }
            }
            "--iters" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    iters = v;
                    i += 1;
                }
            }
            "--audit-only" => {
                audit_only = true;
            }
            _ => {}
        }
        i += 1;
    }
    project_dir = resolve_project_dir(project_dir);

    let gpu = GpuContext::new_headless().expect("headless GPU init");
    let info = gpu.adapter.get_info();
    let has_ts = gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    println!("=== Option 2B Divergent 8-Splat BVH Probe-Ray & Spatial-Splitting Benchmark ===");
    println!(
        "Adapter: {} ({:?}, {:?}) | TIMESTAMP_QUERY={}",
        info.name, info.device_type, info.backend, has_ts
    );
    println!("Project: {} | Scene: {}", project_dir.display(), scene_path.display());

    let output_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let project = ProjectContext::open_dir(&project_dir).expect("open project dir");
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        output_format,
        1920,
        1080,
        project,
        Some(Path::new(&scene_path)),
    );
    host.enter_play();

    let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench_dummy_out"),
        size: wgpu::Extent3d { width: 1920, height: 1080, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: output_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut stream_frames = 0usize;
    let mut post_warmup = 0usize;
    while stream_frames < 500 {
        let active = host.spxg_stream_stats().active && !host.spxg_stream_stats().complete;
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 1920, 1080);
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("warmup_enc"),
        });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &out_view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Poll);
        if active {
            stream_frames += 1;
            std::thread::sleep(std::time::Duration::from_millis(2));
        } else {
            post_warmup += 1;
            if post_warmup >= 8 { break; }
        }
    }
    wait_for_gpu(&gpu.device, &gpu.queue);

    let splat_count = host.pool.splat_count;
    assert!(
        splat_count > 0,
        "Scene loaded 0 splats — verify --project points to the directory containing splax.project.ron"
    );
    let clusters_cpu = host.pool.clusters_cpu.clone();
    let instances_cpu = host.pool.instances_cpu.clone();
    let splat_scale = host.state.settings.splat_scale.max(0.2);
    let sun_dir = host.state.settings.sun_direction().normalize_or_zero();
    let (cam_fwd, cam_right, cam_up) = host.state.camera.basis();
    let cam_eye = host.state.camera.eye_position();
    let tan_half_fov = (host.state.camera.fov_y_deg.to_radians() * 0.5).tan();

    println!(
        "Loaded: splats={} clusters={} instances={} splat_scale={:.2} stream_frames={}",
        splat_count, clusters_cpu.len(), instances_cpu.len(), splat_scale, stream_frames
    );
    println!(
        "Camera eye=({:.2}, {:.2}, {:.2}) fwd=({:.2}, {:.2}, {:.2}) | Sun=({:.2}, {:.2}, {:.2})",
        cam_eye.x, cam_eye.y, cam_eye.z, cam_fwd.x, cam_fwd.y, cam_fwd.z,
        sun_dir.x, sun_dir.y, sun_dir.z
    );

    // Compile Option 2B `cs_subcluster_build` with isotropic Morton + `BucketSurfel8B` (8/8 SB, 10.75 KB LDS!)
    let subcluster_src = format!(
        "{PBR_COMMON_WGSL}\n{SPLAT_ANIM_COMMON_WGSL}\n{RAY_GAUSSIAN_COMMON_WGSL}\n{SUBCLUSTER_SURFEL_BUILD_WGSL}"
    );
    let subcluster_mod = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bench_subcluster_surfel_mod"),
        source: wgpu::ShaderSource::Wgsl(subcluster_src.into()),
    });
    let subcluster_bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bench_subcluster_surfel_bgl"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, false),
            storage_entry(6, false),
            storage_entry(7, true),
            storage_entry(8, false),
        ],
    });
    let subcluster_pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bench_subcluster_surfel_pl"),
        bind_group_layouts: &[&subcluster_bgl],
        push_constant_ranges: &[],
    });
    let subcluster_pipe = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("bench_cs_subcluster_build"),
        layout: Some(&subcluster_pl),
        module: &subcluster_mod,
        entry_point: Some("cs_subcluster_build"),
        compilation_options: Default::default(),
        cache: None,
    });

    // Compile exact-splat benchmark pipelines
    let bench_src = format!("{RAY_GAUSSIAN_COMMON_WGSL}\n{BENCH_WGSL}");
    let bench_mod = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("option2b_bench_mod"),
        source: wgpu::ShaderSource::Wgsl(bench_src.into()),
    });
    let bench_bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("option2b_bench_bgl"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, true),
            storage_entry(7, false),
            storage_entry(8, false),
        ],
    });
    let bench_pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("option2b_bench_pl"),
        bind_group_layouts: &[&bench_bgl],
        push_constant_ranges: &[],
    });
    let mk_pipe = |ep: &str| {
        gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(ep),
            layout: Some(&bench_pl),
            module: &bench_mod,
            entry_point: Some(ep),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let primary_pipe = mk_pipe("cs_primary_gbuf");
    let probe_pipe = mk_pipe("cs_probe_trace");
    let shadow_pipe = mk_pipe("cs_shadow_bench");
    let glossy_pipe = mk_pipe("cs_glossy_bench");

    // Compile dedicated Option 2B `BucketSurfel8B` probe pipeline (NO raw_splats, NO sub_perm, NO materials!)
    let surfel_probe_src = format!("{RAY_GAUSSIAN_COMMON_WGSL}\n{SURFEL_PROBE_WGSL}");
    let surfel_probe_mod = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("option2b_surfel_probe_mod"),
        source: wgpu::ShaderSource::Wgsl(surfel_probe_src.into()),
    });
    let surfel_probe_bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("option2b_surfel_probe_bgl"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, true),
            storage_entry(7, false),
        ],
    });
    let surfel_probe_pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("option2b_surfel_probe_pl"),
        bind_group_layouts: &[&surfel_probe_bgl],
        push_constant_ranges: &[],
    });
    let surfel_probe_pipe = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_probe_surfel_proxy"),
        layout: Some(&surfel_probe_pl),
        module: &surfel_probe_mod,
        entry_point: Some("cs_probe_surfel_proxy"),
        compilation_options: Default::default(),
        cache: None,
    });

    // Step 1: Run Option 2B `cs_subcluster_build` on current production pool
    let orig_sub = run_subcluster_build(
        &gpu.device,
        &gpu.queue,
        &SubClusterBuildArgs {
            pipeline: &subcluster_pipe,
            bgl: &subcluster_bgl,
            splats_buf: host.pool.active_splats_buf(),
            clusters_buf: &host.pool.clusters_buf,
            instances_buf: &host.pool.instances_buf,
            materials_buf: &host.pool.materials_buf,
            cluster_count: clusters_cpu.len() as u32,
            total_splats: splat_count,
            splat_scale,
        },
    );

    // Cluster & splat-level root-cause audit
    println!("\n--- Cluster Overlap Root-Cause Audit ---");
    let raw_splats_cpu: Vec<SplatGpu> =
        readback_buffer(&gpu.device, &gpu.queue, host.pool.active_splats_buf(), splat_count as usize);

    let mut boundary_ordered_cnt = 0usize;
    let mut active_leaf_cnt = 0usize;
    let mut bloat_ratios: Vec<f32> = Vec::new();
    let mut rad_hist = [0usize; 7];
    let mut total_active_splats = 0usize;
    let mut per_inst_diag: std::collections::HashMap<u32, InstDiag> = std::collections::HashMap::new();

    for (cid, c) in clusters_cpu.iter().enumerate() {
        let cnt = c.count() as usize;
        if cnt == 0 || (c.flags() & CLUSTER_FLAG_SUBDIVIDED) != 0 { continue; }
        let Some(inst) = instances_cpu.get(c.instance_idx as usize) else { continue; };
        let iflags = inst.entity_id_flags[2];
        if (iflags & INSTANCE_FLAG_ACTIVE) == 0
            || (iflags & (INSTANCE_FLAG_VOLUMETRIC_MEDIA | INSTANCE_FLAG_NO_SHADOW)) != 0
        {
            continue;
        }
        active_leaf_cnt += 1;
        if (c.flags() & CLUSTER_FLAG_BOUNDARY_ORDERED) != 0 {
            boundary_ordered_cnt += 1;
        }
        let p_min = Vec3::from(c.aabb_min);
        let p_max = Vec3::from(c.aabb_max);
        let p_ext = (p_max - p_min).max(Vec3::splat(1e-4));
        let b_base = cid * (SUB_CLUSTER_BUCKET_STRIDE as usize);
        let mut umin = Vec3::splat(f32::INFINITY);
        let mut umax = Vec3::splat(f32::NEG_INFINITY);
        for g in 0..4usize {
            let (gmin, gmax, gcnt) = decode_q_aabb(orig_sub.buckets_cpu[b_base + g], p_min, p_ext);
            if gcnt > 0 { umin = umin.min(gmin); umax = umax.max(gmax); }
        }
        if umin.x.is_finite() {
            bloat_ratios.push(p_ext.max_element() / (umax - umin).max_element().max(1e-4));
        }

        let m = Mat4::from_cols_array_2d(&inst.model);
        let is_wl = (iflags & INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0;
        let inst_scale = if is_wl {
            1.0
        } else {
            m.x_axis.truncate().length().max(m.y_axis.truncate().length()).max(m.z_axis.truncate().length())
        };
        let s0 = c.first_splat as usize;
        let s1 = (s0 + cnt).min(raw_splats_cpu.len());
        let mut pos_min = Vec3::splat(f32::INFINITY);
        let mut pos_max = Vec3::splat(f32::NEG_INFINITY);
        let mut cl_max_rad = 0.0f32;
        for s in &raw_splats_cpu[s0..s1] {
            let p = Vec3::new(s.pos_density[0], s.pos_density[1], s.pos_density[2]);
            let wp = if is_wl { p } else { m.transform_point3(p) };
            pos_min = pos_min.min(wp);
            pos_max = pos_max.max(wp);
            let rx = s.cov0_color[0].max(0.0).sqrt() * 2.8 * inst_scale;
            let ry = s.cov1_kind[0].max(0.0).sqrt() * 2.8 * inst_scale;
            let rz = s.cov1_kind[2].max(0.0).sqrt() * 2.8 * inst_scale;
            let wrad = rx.max(ry).max(rz);
            cl_max_rad = cl_max_rad.max(wrad);
            total_active_splats += 1;
            let bin = if wrad < 0.1 { 0 } else if wrad < 0.5 { 1 } else if wrad < 2.0 { 2 }
                else if wrad < 5.0 { 3 } else if wrad < 15.0 { 4 } else if wrad < 50.0 { 5 } else { 6 };
            rad_hist[bin] += 1;
        }
        let pos_ext = (pos_max - pos_min).max_element();
        let entry = per_inst_diag.entry(c.instance_idx).or_insert(InstDiag {
            clusters: 0,
            wmin: Vec3::splat(f32::INFINITY),
            wmax: Vec3::splat(f32::NEG_INFINITY),
            max_srad: 0.0,
            splats: 0,
            iscale: inst_scale,
            max_cl_posext: 0.0,
        });
        entry.clusters += 1;
        entry.wmin = entry.wmin.min(pos_min);
        entry.wmax = entry.wmax.max(pos_max);
        entry.max_srad = entry.max_srad.max(cl_max_rad);
        entry.splats += cnt;
        entry.max_cl_posext = entry.max_cl_posext.max(pos_ext);
    }
    bloat_ratios.sort_by(|a, b| a.total_cmp(b));
    let bloat_p50 = bloat_ratios.get(bloat_ratios.len() / 2).copied().unwrap_or(1.0);
    let bloat_p95 = bloat_ratios.get((bloat_ratios.len() * 95) / 100).copied().unwrap_or(1.0);
    println!(
        "Active leaf clusters: {} | BOUNDARY_ORDERED: {} ({:.1}%) | AABB bloat P50={:.2}x P95={:.2}x",
        active_leaf_cnt,
        boundary_ordered_cnt,
        100.0 * boundary_ordered_cnt as f32 / active_leaf_cnt.max(1) as f32,
        bloat_p50,
        bloat_p95
    );
    println!(
        "Active splats ({}) world 2.8-sigma radius histogram: <0.1m={} 0.1-0.5m={} 0.5-2m={} 2-5m={} 5-15m={} 15-50m={} >50m={}",
        total_active_splats, rad_hist[0], rad_hist[1], rad_hist[2], rad_hist[3], rad_hist[4], rad_hist[5], rad_hist[6]
    );
    let mut inst_top: Vec<(u32, &InstDiag)> = per_inst_diag.iter().map(|(&k, v)| (k, v)).collect();
    inst_top.sort_by(|a, b| b.1.max_cl_posext.total_cmp(&a.1.max_cl_posext));
    for (iid, d) in inst_top.iter().take(6) {
        let e_lo = instances_cpu[*iid as usize].entity_id_flags[0] as u64;
        let e_hi = instances_cpu[*iid as usize].entity_id_flags[1] as u64;
        let name = host.active_world()
            .get_comp::<engine_ecs::components::Name>(engine_ecs::EntityId(e_lo | (e_hi << 32)))
            .map(|n| n.0.clone()).unwrap_or_else(|| "?".to_string());
        let iext = d.wmax - d.wmin;
        println!(
            "  inst={:<4} {:<24} splats={:<6} cl={:<4} scale={:.2} ext=({:.1},{:.1},{:.1})m max_cl_spread={:.1}m max_r={:.2}m",
            iid, name, d.splats, d.clusters, d.iscale, iext.x, iext.y, iext.z, d.max_cl_posext, d.max_srad
        );
    }
    if audit_only {
        return;
    }

    // Step 2: Build KD-split cluster sets (KD256 & KD64) + GPU sub_buckets & BucketSurfel8B
    let build_kd_set = |max_leaf: usize, label: &str| {
        let t0 = Instant::now();
        let (sp_cpu, cl_cpu) =
            kd_recluster_active_splats(&raw_splats_cpu, &clusters_cpu, &instances_cpu, max_leaf);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        println!(
            "KD-split ({label}) done in {ms:.1} ms: {} splats -> {} disjoint clusters",
            sp_cpu.len(),
            cl_cpu.len()
        );
        let sp_buf = wgpu::util::DeviceExt::create_buffer_init(
            &gpu.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&sp_cpu),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let cl_buf = wgpu::util::DeviceExt::create_buffer_init(
            &gpu.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(&cl_cpu),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        let sub = run_subcluster_build(
            &gpu.device,
            &gpu.queue,
            &SubClusterBuildArgs {
                pipeline: &subcluster_pipe,
                bgl: &subcluster_bgl,
                splats_buf: &sp_buf,
                clusters_buf: &cl_buf,
                instances_buf: &host.pool.instances_buf,
                materials_buf: &host.pool.materials_buf,
                cluster_count: cl_cpu.len() as u32,
                total_splats: sp_cpu.len() as u32,
                splat_scale,
            },
        );
        (sp_buf, cl_buf, cl_cpu, sub)
    };
    let (kd256_sp_buf, kd256_cl_buf, kd256_cl_cpu, kd256_sub) = build_kd_set(256, "KD256");
    let (kd64_sp_buf, kd64_cl_buf, kd64_cl_cpu, kd64_sub) = build_kd_set(64, "KD64");

    // Step 3: Synthesize 960x540 visible surfaces from exact camera view
    let trace_w = 960u32;
    let trace_h = 540u32;
    let num_pixels = (trace_w * trace_h) as usize;
    let surfaces_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_surfaces"),
        size: (num_pixels * std::mem::size_of::<SurfaceHit>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_out"),
        size: (num_pixels.max(131072) * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let u_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_u"),
        size: std::mem::size_of::<BenchUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let c0_prims = build_prims_for_strategy(
        &clusters_cpu,
        &instances_cpu,
        &orig_sub.buckets_cpu,
        splat_scale,
        TlasStrategy::Baseline256,
    );
    let c0_nodes = build_sah_tlas_from_prims(c0_prims);
    let c0_nodes_buf = wgpu::util::DeviceExt::create_buffer_init(
        &gpu.device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("bench_c0_nodes"),
            contents: bytemuck::cast_slice(&c0_nodes),
            usage: wgpu::BufferUsages::STORAGE,
        },
    );
    let primary_u = BenchUniform {
        cam_eye_fov: [cam_eye.x, cam_eye.y, cam_eye.z, tan_half_fov],
        cam_fwd_aspect: [cam_fwd.x, cam_fwd.y, cam_fwd.z, 1920.0 / 1080.0],
        cam_right_pad: [cam_right.x, cam_right.y, cam_right.z, splat_scale],
        cam_up_invs2: [cam_up.x, cam_up.y, cam_up.z, 1.0 / (splat_scale * splat_scale)],
        sun_dir_tmax: [sun_dir.x, sun_dir.y, sun_dir.z, 192.0],
        dims_counts: [trace_w, trace_h, c0_nodes.len() as u32, 0],
        extra_params: [num_pixels as u32, 256, 0, num_pixels as u32],
    };
    gpu.queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&primary_u));
    let primary_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bench_primary_bg"),
        layout: &bench_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: c0_nodes_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: host.pool.clusters_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: orig_sub.buckets_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: orig_sub.perm_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: host.pool.active_splats_buf().as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: host.pool.instances_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: surfaces_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: out_buf.as_entire_binding() },
        ],
    });
    {
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("primary_gbuf_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_primary_gbuf"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&primary_pipe);
            cpass.set_bind_group(0, &primary_bg, &[]);
            cpass.dispatch_workgroups(trace_w.div_ceil(8), trace_h.div_ceil(8), 1);
        }
        gpu.queue.submit(Some(enc.finish()));
        wait_for_gpu(&gpu.device, &gpu.queue);
    }

    let surf_cpu: Vec<SurfaceHit> = readback_buffer(&gpu.device, &gpu.queue, &surfaces_buf, num_pixels);
    let valid_surfs: Vec<SurfaceHit> = surf_cpu.iter().copied().filter(|s| s.pos_depth[3] > 0.0).collect();
    let fg_pct = 100.0 * valid_surfs.len() as f32 / num_pixels as f32;
    let glossy_cnt = valid_surfs.iter().filter(|s| s.norm_rough[3] < 0.55).count();
    println!(
        "\nSynthesized 960x540 camera G-Buffer: foreground={}/{} ({:.1}%), glossy(<0.55)={} ({:.1}%)",
        valid_surfs.len(), num_pixels, fg_pct, glossy_cnt, 100.0 * glossy_cnt as f32 / num_pixels as f32
    );
    let probe_surfs_buf = wgpu::util::DeviceExt::create_buffer_init(
        &gpu.device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("bench_probe_surfs"),
            contents: bytemuck::cast_slice(if valid_surfs.is_empty() { &surf_cpu[..1] } else { &valid_surfs }),
            usage: wgpu::BufferUsages::STORAGE,
        },
    );
    let valid_surf_count = valid_surfs.len().max(1) as u32;

    #[derive(Copy, Clone)]
    enum PoolKind { Orig, Kd256, Kd64 }
    struct ConfigSpec<'a> {
        name: &'a str,
        pool: PoolKind,
        strategy: TlasStrategy,
    }
    let configs = [
        ConfigSpec { name: "C0_Baseline_256",        pool: PoolKind::Orig,  strategy: TlasStrategy::Baseline256 },
        ConfigSpec { name: "C1_TightBounds_256",     pool: PoolKind::Orig,  strategy: TlasStrategy::TightBounds256 },
        ConfigSpec { name: "C2_KdSplit_256",         pool: PoolKind::Kd256, strategy: TlasStrategy::TightBounds256 },
        ConfigSpec { name: "C3_KdSplit_256_Macro64", pool: PoolKind::Kd256, strategy: TlasStrategy::MacroSplit64 },
        ConfigSpec { name: "C5_KdSplit_64",          pool: PoolKind::Kd64,  strategy: TlasStrategy::TightBounds256 },
    ];

    println!("\n=========================================================================================================");
    println!("PART 1: BVH Topology & Overlap Comparison (lunar_ring_port.ron, 3.33M splats, Isotropic Sub-Morton)");
    println!("=========================================================================================================");
    println!(
        "{:<26} {:>7} {:>8} {:>7} {:>7} {:>7} {:>8} {:>9} {:>8} {:>8}",
        "Config", "Leaves", "Nodes", "BuildMs", "P50(m)", "P75(m)", "P95(m)", "Max(m)", "AvgOv", "MaxOv"
    );
    println!("{}", "-".repeat(105));

    struct BuiltConfig {
        name: String,
        pool: PoolKind,
        nodes_buf: wgpu::Buffer,
        node_count: u32,
        stats: OverlapStats,
        build_ms: f32,
    }
    let mut built_configs: Vec<BuiltConfig> = Vec::new();
    for cfg in &configs {
        let (cl, sb) = match cfg.pool {
            PoolKind::Orig  => (&clusters_cpu, &orig_sub.buckets_cpu),
            PoolKind::Kd256 => (&kd256_cl_cpu, &kd256_sub.buckets_cpu),
            PoolKind::Kd64  => (&kd64_cl_cpu,  &kd64_sub.buckets_cpu),
        };
        let t0 = Instant::now();
        let prims = build_prims_for_strategy(cl, &instances_cpu, sb, splat_scale, cfg.strategy);
        let stats = compute_overlap_stats(&prims);
        let nodes = build_sah_tlas_from_prims(prims);
        let build_ms = t0.elapsed().as_secs_f32() * 1000.0;
        println!(
            "{:<26} {:>7} {:>8} {:>7.2} {:>7.2} {:>7.2} {:>8.2} {:>9.2} {:>8.2} {:>8}",
            cfg.name, stats.leaf_count, nodes.len(), build_ms,
            stats.p50, stats.p75, stats.p95, stats.max, stats.avg_overlap, stats.max_overlap
        );
        let nodes_buf = wgpu::util::DeviceExt::create_buffer_init(
            &gpu.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some(cfg.name),
                contents: bytemuck::cast_slice(&nodes),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        built_configs.push(BuiltConfig {
            name: cfg.name.to_string(),
            pool: cfg.pool,
            nodes_buf,
            node_count: nodes.len() as u32,
            stats,
            build_ms,
        });
    }

    println!("\n=========================================================================================================");
    println!("PART 2: Existing rt_dir_shadow & rt_glossy (960x540, FULL-SCREEN unbiased readback + parity check)");
    println!("=========================================================================================================");
    println!(
        "{:<26} | {:>9} {:>7} {:>7} {:>7} | {:>9} {:>7} {:>7} {:>7}",
        "Config", "Shad(ms)", "AvgVis", "Nodes", "Splats", "Glos(ms)", "Hit%", "Nodes", "Splats"
    );
    println!("{}", "-".repeat(106));

    let make_exact_bg = |bc: &BuiltConfig, surf_b: &wgpu::Buffer| {
        let (cl_b, sub, raw_b) = match bc.pool {
            PoolKind::Orig  => (&host.pool.clusters_buf, &orig_sub, host.pool.active_splats_buf()),
            PoolKind::Kd256 => (&kd256_cl_buf, &kd256_sub, &kd256_sp_buf),
            PoolKind::Kd64  => (&kd64_cl_buf,  &kd64_sub,  &kd64_sp_buf),
        };
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&bc.name),
            layout: &bench_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bc.nodes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cl_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: sub.buckets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: sub.perm_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: raw_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: host.pool.instances_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: surf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: out_buf.as_entire_binding() },
            ],
        })
    };

    let make_surfel_bg = |bc: &BuiltConfig, surf_b: &wgpu::Buffer| {
        let (cl_b, sub) = match bc.pool {
            PoolKind::Orig  => (&host.pool.clusters_buf, &orig_sub),
            PoolKind::Kd256 => (&kd256_cl_buf, &kd256_sub),
            PoolKind::Kd64  => (&kd64_cl_buf,  &kd64_sub),
        };
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&bc.name),
            layout: &surfel_probe_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bc.nodes_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cl_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: sub.buckets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: sub.surfel_cards_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: host.pool.instances_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: surf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: out_buf.as_entire_binding() },
            ],
        })
    };

    for bc in &built_configs {
        let bg = make_exact_bg(bc, &surfaces_buf);
        let mut sh_u = primary_u;
        sh_u.dims_counts = [trace_w, trace_h, bc.node_count, 0];
        sh_u.sun_dir_tmax[3] = 192.0;
        let sh_res = time_compute_pass(
            &gpu.device,
            &gpu.queue,
            &TimePassArgs {
                pipeline: &shadow_pipe,
                bg: &bg,
                u_buf: &u_buf,
                u_base: sh_u,
                dispatch: [trace_w.div_ceil(8), trace_h.div_ceil(8), 1],
                out_buf: &out_buf,
                sample_out_len: num_pixels,
                warmup: 3,
                iters,
            },
        );

        let mut gl_u = primary_u;
        gl_u.dims_counts = [trace_w, trace_h, bc.node_count, 0];
        gl_u.sun_dir_tmax[3] = 128.0;
        let gl_res = time_compute_pass(
            &gpu.device,
            &gpu.queue,
            &TimePassArgs {
                pipeline: &glossy_pipe,
                bg: &bg,
                u_buf: &u_buf,
                u_base: gl_u,
                dispatch: [trace_w.div_ceil(8), trace_h.div_ceil(8), 1],
                out_buf: &out_buf,
                sample_out_len: num_pixels,
                warmup: 3,
                iters,
            },
        );

        println!(
            "{:<26} | {:>6.3} ms {:>6.3} {:>7.1} {:>7.1} | {:>6.3} ms {:>6.1}% {:>7.1} {:>7.1}",
            bc.name,
            sh_res.avg_ms, sh_res.avg_payload_x, sh_res.avg_nodes, sh_res.avg_splats,
            gl_res.avg_ms, gl_res.hit_or_occ_rate * 100.0, gl_res.avg_nodes, gl_res.avg_splats
        );
    }

    println!("\n=========================================================================================================");
    println!("PART 3: Option 2B Probe-Ray Micro-Benchmark (max_steps=256, Gate <= 1.0 - 1.5 ms, FULL readback)");
    println!("  - `exact`: per-splat adjugate ground truth");
    println!("  - `aabb8`: raw 8-splat AABB first-hit (over-occludes 2.2x)");
    println!("  - `surf8`: Option 2B BucketSurfel8B (ZERO raw_splats/sub_perm! Sphere + Cauchy Fill Transmittance)");
    println!("  - `mac64`: Tier 2 Far Field 64-splat Macro BucketSurfel8B (ZERO raw_splats/sub_perm!)");
    println!("=========================================================================================================");

    #[derive(Copy, Clone)]
    enum ProbeKind { ExactOrAabb, SurfelProxy }
    struct ProbeCase<'a> {
        label: &'a str,
        kind: ProbeKind,
        rays: u32,
        rays_per_probe: u32,
        t_min_mm: u32,
        t_max: f32,
        mode_flags: u32,
        max_steps: u32,
    }
    let probe_cases = [
        // Ground-truth Exact 8-splat Adjugate (divergent + direction-grouped)
        ProbeCase { label: "C0_exact_32k_8m",      kind: ProbeKind::ExactOrAabb, rays: 32768,  rays_per_probe: 16, t_min_mm: 500,   t_max: 8.0,   mode_flags: 0, max_steps: 256 },
        ProbeCase { label: "C0_exact_32k_dirgrp",  kind: ProbeKind::ExactOrAabb, rays: 32768,  rays_per_probe: 16, t_min_mm: 500,   t_max: 8.0,   mode_flags: 1, max_steps: 256 },
        ProbeCase { label: "C1_exact_32k_4_24m",   kind: ProbeKind::ExactOrAabb, rays: 32768,  rays_per_probe: 16, t_min_mm: 4000,  t_max: 24.0,  mode_flags: 0, max_steps: 256 },
        // Raw AABB first-hit reference (shows 2.2x over-occlusion vs exact)
        ProbeCase { label: "C0_aabb8_32k_0.5_8m",  kind: ProbeKind::ExactOrAabb, rays: 32768,  rays_per_probe: 16, t_min_mm: 500,   t_max: 8.0,   mode_flags: 2, max_steps: 256 },
        // True Option 2B BucketSurfel8B (ZERO raw_splats/sub_perm! Sphere + Fill-Factor Transmittance)
        ProbeCase { label: "C0_surf8_32k_0.5_8m",  kind: ProbeKind::SurfelProxy, rays: 32768,  rays_per_probe: 16, t_min_mm: 500,   t_max: 8.0,   mode_flags: 0, max_steps: 256 },
        ProbeCase { label: "C0_surf8_32k_dirgrp",  kind: ProbeKind::SurfelProxy, rays: 32768,  rays_per_probe: 16, t_min_mm: 500,   t_max: 8.0,   mode_flags: 1, max_steps: 256 },
        ProbeCase { label: "C0_surf8_32k_3dgrid",  kind: ProbeKind::SurfelProxy, rays: 32768,  rays_per_probe: 16, t_min_mm: 500,   t_max: 8.0,   mode_flags: 9, max_steps: 256 },
        ProbeCase { label: "C0_surf8_64k_0.5_8m",  kind: ProbeKind::SurfelProxy, rays: 65536,  rays_per_probe: 16, t_min_mm: 500,   t_max: 8.0,   mode_flags: 0, max_steps: 256 },
        ProbeCase { label: "C1_surf8_32k_4_24m",   kind: ProbeKind::SurfelProxy, rays: 32768,  rays_per_probe: 16, t_min_mm: 4000,  t_max: 24.0,  mode_flags: 0, max_steps: 256 },
        ProbeCase { label: "C1_surf8_64k_4_24m",   kind: ProbeKind::SurfelProxy, rays: 65536,  rays_per_probe: 16, t_min_mm: 4000,  t_max: 24.0,  mode_flags: 0, max_steps: 256 },
        ProbeCase { label: "C2_surf8_32k_16_64m",  kind: ProbeKind::SurfelProxy, rays: 32768,  rays_per_probe: 32, t_min_mm: 16000, t_max: 64.0,  mode_flags: 0, max_steps: 256 },
        ProbeCase { label: "All_surf8_128k_24m",   kind: ProbeKind::SurfelProxy, rays: 131072, rays_per_probe: 16, t_min_mm: 500,   t_max: 24.0,  mode_flags: 0, max_steps: 256 },
        // Tier 2 Far Field 64-Splat Macro BucketSurfel8B Transmittance (ZERO raw_splats/sub_perm!)
        ProbeCase { label: "C2_mac64_32k_16_64m",  kind: ProbeKind::SurfelProxy, rays: 32768,  rays_per_probe: 32, t_min_mm: 16000, t_max: 64.0,  mode_flags: 2, max_steps: 256 },
        ProbeCase { label: "C3_mac64_32k_48_256",  kind: ProbeKind::SurfelProxy, rays: 32768,  rays_per_probe: 64, t_min_mm: 48000, t_max: 256.0, mode_flags: 2, max_steps: 256 },
        ProbeCase { label: "C3_mac64_64k_48_256",  kind: ProbeKind::SurfelProxy, rays: 65536,  rays_per_probe: 64, t_min_mm: 48000, t_max: 256.0, mode_flags: 2, max_steps: 256 },
        ProbeCase { label: "All_mac64_128k_256m",  kind: ProbeKind::SurfelProxy, rays: 131072, rays_per_probe: 64, t_min_mm: 500,   t_max: 256.0, mode_flags: 2, max_steps: 256 },
    ];

    for bc in &built_configs {
        println!(
            "\n--- {} (leaves={}, avg_ov={:.2}, build={:.2}ms) ---",
            bc.name, bc.stats.leaf_count, bc.stats.avg_overlap, bc.build_ms
        );
        println!(
            "  {:<21} {:>9} {:>9} {:>8} {:>8} {:>9} {:>9}",
            "ProbeCase", "Avg(ms)", "P50(ms)", "Hit/Occ", "Nodes", "Tests/Ray", "Gate"
        );
        let exact_bg = make_exact_bg(bc, &probe_surfs_buf);
        let surfel_bg = make_surfel_bg(bc, &probe_surfs_buf);
        for pc in &probe_cases {
            let mut pu = primary_u;
            pu.sun_dir_tmax[3] = pc.t_max;
            pu.dims_counts = [pc.rays, pc.rays_per_probe, bc.node_count, pc.mode_flags];
            pu.extra_params = [pc.t_min_mm, pc.max_steps, 0, valid_surf_count];
            let (pipe, bg) = match pc.kind {
                ProbeKind::ExactOrAabb => (&probe_pipe, &exact_bg),
                ProbeKind::SurfelProxy => (&surfel_probe_pipe, &surfel_bg),
            };
            let r = time_compute_pass(
                &gpu.device,
                &gpu.queue,
                &TimePassArgs {
                    pipeline: pipe,
                    bg,
                    u_buf: &u_buf,
                    u_base: pu,
                    dispatch: [pc.rays.div_ceil(64), 1, 1],
                    out_buf: &out_buf,
                    sample_out_len: pc.rays as usize,
                    warmup: 3,
                    iters,
                },
            );
            let gate = if r.avg_ms <= 1.0 {
                "PASS<=1"
            } else if r.avg_ms <= 1.5 {
                "PASS<=1.5"
            } else {
                "FAIL"
            };
            println!(
                "  {:<21} {:>7.3}ms {:>7.3}ms {:>7.1}% {:>8.1} {:>9.1} {:>9}",
                pc.label,
                r.avg_ms,
                r.p50_ms,
                r.hit_or_occ_rate * 100.0,
                r.avg_nodes,
                r.avg_splats,
                gate
            );
        }
    }
}
