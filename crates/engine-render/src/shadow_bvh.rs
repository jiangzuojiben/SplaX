//! Compute 8-Splat Sub-Cluster BVH & Half-Resolution Spatiotemporal Ray-Gaussian Shadow System.
//!
//! Architecture:
//! - TLAS (`ShadowBvhNodeGpu`, 32B): Fast CPU SAH-Binned BVH2 over active 256-splat `SplatClusterGpu`.
//! - Micro-Tree (`QuantizedAabb8B`, 8B x 36 = 288B/cluster): Built on GPU via `cs_subcluster_build`
//!   using an on-chip 256-thread Bitonic Morton sort (`sub_perm`, 256B/cluster) so even
//!   `CLUSTER_FLAG_BOUNDARY_ORDERED` SPXG v2 clusters yield razor-tight 8-splat leaf AABBs.
//! - Half-Resolution (`W/2 x H/2`) Ray-Gaussian Soft Shadow Tracer + Temporal Reprojection
//!   + Penumbra-Aware À-Trous Wavelet Denoiser (strictly <= 6/8 SB, <= 7/16 Tex WebGPU Core compliant).

use bytemuck::{Pod, Zeroable};
use engine_gpu::splat_pool::{
    CLUSTER_FLAG_DYNAMIC, CLUSTER_FLAG_HAS_VOL, CLUSTER_FLAG_OPAQUE_ONLY,
    CLUSTER_FLAG_SHARED_BLAS, CLUSTER_FLAG_SUBDIVIDED, GpuInstance, INSTANCE_FLAG_ACTIVE,
    INSTANCE_FLAG_NO_GI, INSTANCE_FLAG_NO_SHADOW, INSTANCE_FLAG_VOLUMETRIC_MEDIA,
    INSTANCE_FLAG_WORLD_SPACE_LIVE, SplatClusterGpu,
};
use glam::{Mat4, Vec3};

use crate::graph::PhysicalId;

pub const SUB_CLUSTER_BUCKET_STRIDE: u32 = 36;
pub const SUB_CLUSTER_PERM_WORDS: u32 = 64;
/// WebGPU Core `maxComputeWorkgroupsPerDimension` limit (`65,535`) for 2D `cs_subcluster_build` dispatch.
pub const SUB_CLUSTER_MAX_WG_X: u32 = 65_535;
const SAH_BINS: usize = 16;

/// Leaf flags packed into `ShadowBvhNodeGpu::meta` bits `[8..16]` (exact match with `common/ray_gaussian.wgsl`).
pub const BVH_LEAF_FLAG_WORLD_LIVE: u32 = 1 << 0;
pub const BVH_LEAF_FLAG_DYNAMIC: u32 = 1 << 1;
pub const BVH_LEAF_FLAG_OPAQUE_ONLY: u32 = 1 << 2;
pub const BVH_LEAF_FLAG_NO_SHADOW: u32 = 1 << 3;
pub const BVH_LEAF_FLAG_NO_GI: u32 = 1 << 4;

/// 32-byte world-space TLAS BVH2 node (exact match with `common/ray_gaussian.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ShadowBvhNodeGpu {
    pub aabb_min: [f32; 3],
    /// Internal node: left child index (`right = left + 1`). Leaf node: `cluster_idx`.
    pub left_or_cluster: u32,
    pub aabb_max: [f32; 3],
    /// bit 31 = `is_leaf`
    /// bits 0..8 = `max_opacity_u8`
    /// bits 8..16 = flags (bit0 = world_live, bit1 = dynamic, bit2 = opaque_only)
    /// bits 16..31 = `splat_count`
    pub meta: u32,
}

impl ShadowBvhNodeGpu {
    #[inline]
    pub fn pack_leaf_meta(max_op_u8: u32, flags: u32, splat_count: u32) -> u32 {
        0x8000_0000u32
            | (max_op_u8 & 0xFF)
            | ((flags & 0xFF) << 8)
            | ((splat_count & 0x7FFF) << 16)
    }

    #[inline]
    pub fn is_leaf(&self) -> bool {
        (self.meta & 0x8000_0000u32) != 0
    }
}

/// 8-byte conservative quantized AABB relative to parent `SplatClusterGpu` bounds.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct QuantizedAabb8B {
    pub min_xyz_max_x: u32,
    pub max_yz_meta: u32,
}

/// Option 2B 8-byte pre-baked surfel card per 8-splat leaf bucket (32) and 64-splat macro-group (4)
/// (`36 * 8 = 288 B / cluster`, exact match with `common/ray_gaussian.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BucketSurfel8B {
    /// Shared-exponent HDR linear RGB9E5 (`linear_albedo + emissive`).
    pub rgb9e5_rad: u32,
    /// `bits[0..8]=oct_x, bits[8..16]=oct_y (instance-local normal), bits[16..24]=fill_u8, bits[24..32]=sphere_ratio_u8`.
    pub oct16_fill_sph: u32,
}

impl BucketSurfel8B {
    #[inline]
    pub fn unpack_rgb9e5(&self) -> [f32; 3] {
        if self.rgb9e5_rad == 0 {
            return [0.0; 3];
        }
        let exp_shared = ((self.rgb9e5_rad >> 27) & 0x1F) as i32;
        let scale = 2.0f32.powi(exp_shared - 15 - 9);
        let r = (self.rgb9e5_rad & 0x1FF) as f32;
        let g = ((self.rgb9e5_rad >> 9) & 0x1FF) as f32;
        let b = ((self.rgb9e5_rad >> 18) & 0x1FF) as f32;
        [r * scale, g * scale, b * scale]
    }

    #[inline]
    pub fn fill_factor(&self) -> f32 {
        ((self.oct16_fill_sph >> 16) & 0xFF) as f32 / 255.0
    }

    #[inline]
    pub fn sphere_ratio(&self) -> f32 {
        ((self.oct16_fill_sph >> 24) & 0xFF) as f32 / 255.0
    }
}

/// Compute WebGPU Core compliant 2D workgroup dispatch `(wg_x, wg_y)` for `cs_subcluster_build`
/// (`wg_x <= 65,535`, matching `wg_id.x + wg_id.y * 65535u` in `shadow_bvh_build.wgsl`).
#[inline]
pub fn subcluster_dispatch_2d(workgroups: u32) -> (u32, u32) {
    let n = workgroups.max(1);
    (n.min(SUB_CLUSTER_MAX_WG_X), n.div_ceil(SUB_CLUSTER_MAX_WG_X))
}

/// Summary overlap & leaf-extent diagnostics over the live TLAS BVH leaves.
#[derive(Copy, Clone, Debug, Default)]
pub struct TlasLeafStats {
    pub leaf_count: usize,
    pub p50_axis: f32,
    pub p75_axis: f32,
    pub p95_axis: f32,
    pub max_axis: f32,
    pub avg_overlap: f32,
    pub max_overlap: usize,
}

/// Structured result from `ShadowBvhSystem::prepare_bvh` separating GPU micro-BVH rebuilds,
/// full static topology rebuilds, shadow-caster changes (`!NO_SHADOW`), and GI dynamic-caster
/// changes (`!NO_GI`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BvhPrepareResult {
    /// True if GPU `cs_subcluster_build` must be dispatched this frame.
    pub need_subcluster_build: bool,
    /// True if a full TLAS / static geometry topology rebuild occurred (pool gen, static ver, or topology change).
    pub static_topology_changed: bool,
    /// True if at least one dynamic cluster WITHOUT `INSTANCE_FLAG_NO_SHADOW` was updated (or full rebuild ran).
    pub shadow_casters_changed: bool,
    /// True if at least one dynamic cluster WITHOUT `INSTANCE_FLAG_NO_GI` was updated (or full rebuild ran).
    pub gi_dynamic_casters_changed: bool,
}

#[inline]
fn instance_excluded_from_bvh(inst_flags: u32) -> bool {
    if (inst_flags & INSTANCE_FLAG_ACTIVE) == 0 {
        return true;
    }
    if (inst_flags & INSTANCE_FLAG_VOLUMETRIC_MEDIA) != 0 {
        return true;
    }
    // Decoupled Shadow vs GI gating: only exclude when excluded from BOTH Shadow AND GI
    // (e.g. celestial/skybox backdrops). Non-shadow-casting GI contributors (e.g. water/emissive)
    // remain in the shared BVH with `BVH_LEAF_FLAG_NO_SHADOW` so shadow tracers skip them in O(1).
    let no_shadow = (inst_flags & INSTANCE_FLAG_NO_SHADOW) != 0;
    let no_gi = (inst_flags & INSTANCE_FLAG_NO_GI) != 0;
    no_shadow && no_gi
}

#[inline]
fn pack_instance_leaf_flags(inst_flags: u32, cflags: u32) -> u32 {
    let mut leaf_flags = 0u32;
    if (inst_flags & INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0 {
        leaf_flags |= BVH_LEAF_FLAG_WORLD_LIVE;
    }
    if (cflags & CLUSTER_FLAG_DYNAMIC) != 0 {
        leaf_flags |= BVH_LEAF_FLAG_DYNAMIC;
    }
    if (cflags & CLUSTER_FLAG_OPAQUE_ONLY) != 0 {
        leaf_flags |= BVH_LEAF_FLAG_OPAQUE_ONLY;
    }
    if (inst_flags & INSTANCE_FLAG_NO_SHADOW) != 0 {
        leaf_flags |= BVH_LEAF_FLAG_NO_SHADOW;
    }
    if (inst_flags & INSTANCE_FLAG_NO_GI) != 0 {
        leaf_flags |= BVH_LEAF_FLAG_NO_GI;
    }
    leaf_flags
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SubClusterBuildUniform {
    /// `[cluster_count, total_splats, anim_enabled, footprint_override]`
    pub counts_flags: [u32; 4],
    /// `[splat_scale, alpha_cutoff, sim_time, 0.0]`
    pub params: [f32; 4],
}

/// Pixel-count threshold below which directional RT shadows run at native 1x full resolution.
/// Benchmarks at 382x213..640x360 show near-zero wall-clock cost vs half-res (filling underutilized GPU SMs)
/// while eliminating all 2x2 half-res quadrant flicker, odd-dimension drift, and 1px silhouette popping.
pub const FULL_RES_SHADOW_PIXEL_THRESHOLD: u64 = 640 * 360;

/// 112-byte uniform driving `rt_shadow_trace.wgsl` and `rt_shadow_denoise.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RtShadowUniform {
    /// `xyz` = normalized `sun_dir`, `w` = `tan_half_sun_angle` (0.0 for deterministic hard shadow).
    pub sun_dir_tan: [f32; 4],
    /// `[trace_w, trace_h, full_w, full_h]`
    pub dims: [f32; 4],
    /// `[splat_scale, inv_splat_scale_sq, shadow_normal_bias, max_trace_dist]`
    pub params_a: [f32; 4],
    /// `[spp, frame_index, bvh_node_count, flags]`
    /// `flags`: bit0=shadows_enabled, bit1=history_valid, bit2=hiz_pretrace, bit3=is_deterministic_hard,
    ///          bits[4..6]=quadrant_phase (fixed 0), bits[8..11]=footprint_override,
    ///          bit11=animate_enabled, bit12=shadows_dynamic,
    ///          bit13=adaptive_rays_enabled, bits[14..18]=max_adaptive_spp (1..=8),
    ///          bit18=debug_spp_heatmap
    pub counts_flags: [u32; 4],
    /// `[atrous_step, temporal_blend_min, depth_sigma, normal_power]`
    pub denoise_params: [f32; 4],
    /// `[jitter_delta_x_px, jitter_delta_y_px, jitter_active, 0.0]`
    pub jitter_params: [f32; 4],
    /// `[shadow_bias (depth_bias), shadow_alpha_cutoff, 0.0, 0.0]`
    pub bias_params: [f32; 4],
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

/// Build a world-space SAH-Binned BVH2 TLAS over all active shadow-casting `SplatClusterGpu` entries.
pub fn build_cluster_tlas_sah(
    clusters: &[SplatClusterGpu],
    instances: &[GpuInstance],
    splat_scale: f32,
) -> Vec<ShadowBvhNodeGpu> {
    build_cluster_tlas_sah_with_topology(clusters, instances, splat_scale).0
}

/// P2: Build SAH-Binned BVH2 TLAS together with parent pointers (`u32::MAX` for root) and
/// `cluster_to_leaf` index map (`u32::MAX` if culled/inactive) for O(D log N) incremental dynamic refit.
pub fn build_cluster_tlas_sah_with_topology(
    clusters: &[SplatClusterGpu],
    instances: &[GpuInstance],
    splat_scale: f32,
) -> (Vec<ShadowBvhNodeGpu>, Vec<u32>, Vec<u32>) {
    let nodes = build_cluster_tlas_sah_inner(clusters, instances, splat_scale);
    let mut parents = vec![u32::MAX; nodes.len()];
    let mut cluster_to_leaf = vec![u32::MAX; clusters.len()];
    for (ni, node) in nodes.iter().enumerate() {
        if node.is_leaf() {
            let cid = node.left_or_cluster as usize;
            if cid < cluster_to_leaf.len() {
                cluster_to_leaf[cid] = ni as u32;
            }
        } else {
            let l = node.left_or_cluster as usize;
            let r = l + 1;
            if l < parents.len() {
                parents[l] = ni as u32;
            }
            if r < parents.len() {
                parents[r] = ni as u32;
            }
        }
    }
    (nodes, parents, cluster_to_leaf)
}

/// P2: O(D log N) Bottom-Up TLAS AABB refit for moving/deforming dynamic clusters without full SAH rebuild.
/// Returns `false` if any dirty cluster changed active/culled topology (caller should fall back to full SAH build).
pub fn refit_cluster_tlas_bottom_up(
    nodes: &mut [ShadowBvhNodeGpu],
    parents: &[u32],
    cluster_to_leaf: &[u32],
    dirty_clusters: &[u32],
    clusters: &[SplatClusterGpu],
    instances: &[GpuInstance],
    splat_scale: f32,
) -> bool {
    let s_mult = splat_scale.max(0.2);
    let extra_scale = (s_mult - 1.0).max(0.0);

    for &cid_u32 in dirty_clusters {
        let cid = cid_u32 as usize;
        let Some(c) = clusters.get(cid) else {
            return false;
        };
        let Some(&leaf_idx_u32) = cluster_to_leaf.get(cid) else {
            return false;
        };
        if leaf_idx_u32 == u32::MAX || (leaf_idx_u32 as usize) >= nodes.len() {
            return false;
        }
        let count = c.count();
        let cflags = c.flags();
        if count == 0 || (cflags & CLUSTER_FLAG_SUBDIVIDED) != 0 {
            return false;
        }
        let Some(inst) = instances.get(c.instance_idx as usize) else {
            return false;
        };
        let inst_flags = inst.entity_id_flags[2];
        if instance_excluded_from_bvh(inst_flags) {
            return false;
        }
        let pad = Vec3::splat(extra_scale * 3.0 * c.max_scale.max(0.0));
        let lmin = Vec3::from(c.aabb_min) - pad;
        let lmax = Vec3::from(c.aabb_max) + pad;
        if !lmin.is_finite() || !lmax.is_finite() || lmin.x > lmax.x {
            return false;
        }
        let is_world_live = (inst_flags & INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0;
        let (wmin, wmax) = if is_world_live {
            (lmin, lmax)
        } else {
            transform_aabb_arvo(&inst.model, lmin, lmax)
        };
        if !wmin.is_finite() || !wmax.is_finite() {
            return false;
        }

        let leaf_flags = pack_instance_leaf_flags(inst_flags, cflags);
        let leaf_idx = leaf_idx_u32 as usize;
        nodes[leaf_idx].aabb_min = wmin.to_array();
        nodes[leaf_idx].aabb_max = wmax.to_array();
        nodes[leaf_idx].meta = ShadowBvhNodeGpu::pack_leaf_meta(c.max_opacity_u8(), leaf_flags, count);

        // Propagate tightened/expanded bounds up to the root
        let mut cur = parents[leaf_idx];
        while cur != u32::MAX {
            let p_idx = cur as usize;
            let l_idx = nodes[p_idx].left_or_cluster as usize;
            let r_idx = l_idx + 1;
            let nmin = Vec3::from(nodes[l_idx].aabb_min).min(Vec3::from(nodes[r_idx].aabb_min));
            let nmax = Vec3::from(nodes[l_idx].aabb_max).max(Vec3::from(nodes[r_idx].aabb_max));
            let new_min = nmin.to_array();
            let new_max = nmax.to_array();
            if nodes[p_idx].aabb_min == new_min && nodes[p_idx].aabb_max == new_max {
                break;
            }
            nodes[p_idx].aabb_min = new_min;
            nodes[p_idx].aabb_max = new_max;
            cur = parents[p_idx];
        }
    }
    true
}

fn build_cluster_tlas_sah_inner(
    clusters: &[SplatClusterGpu],
    instances: &[GpuInstance],
    splat_scale: f32,
) -> Vec<ShadowBvhNodeGpu> {
    let s_mult = splat_scale.max(0.2);
    let extra_scale = (s_mult - 1.0).max(0.0);

    let mut prims: Vec<LeafPrim> = Vec::with_capacity(clusters.len());
    for (cid, c) in clusters.iter().enumerate() {
        let count = c.count();
        if count == 0 {
            continue;
        }
        let cflags = c.flags();
        if (cflags & CLUSTER_FLAG_SUBDIVIDED) != 0 {
            continue;
        }
        let inst_idx = c.instance_idx as usize;
        let Some(inst) = instances.get(inst_idx) else {
            continue;
        };
        let inst_flags = inst.entity_id_flags[2];
        if instance_excluded_from_bvh(inst_flags) {
            continue;
        }
        if (cflags & CLUSTER_FLAG_HAS_VOL) != 0 && (cflags & CLUSTER_FLAG_OPAQUE_ONLY) == 0 && c.max_opacity_u8() == 0 {
            continue;
        }

        let pad = Vec3::splat(extra_scale * 3.0 * c.max_scale.max(0.0));
        let lmin = Vec3::from(c.aabb_min) - pad;
        let lmax = Vec3::from(c.aabb_max) + pad;
        if !lmin.is_finite() || !lmax.is_finite() || lmin.x > lmax.x {
            continue;
        }

        let is_world_live = (inst_flags & INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0;
        let (wmin, wmax) = if is_world_live {
            (lmin, lmax)
        } else {
            transform_aabb_arvo(&inst.model, lmin, lmax)
        };
        if !wmin.is_finite() || !wmax.is_finite() {
            continue;
        }

        let leaf_flags = pack_instance_leaf_flags(inst_flags, cflags);

        prims.push(LeafPrim {
            aabb_min: wmin,
            aabb_max: wmax,
            centroid: (wmin + wmax) * 0.5,
            cluster_idx: cid as u32,
            meta: ShadowBvhNodeGpu::pack_leaf_meta(c.max_opacity_u8(), leaf_flags, count),
        });
    }

    if prims.is_empty() {
        return Vec::new();
    }

    let n = prims.len();
    let mut nodes: Vec<ShadowBvhNodeGpu> = Vec::with_capacity(n * 2);
    nodes.push(ShadowBvhNodeGpu::default());

    struct BuildTask {
        node_idx: usize,
        start: usize,
        end: usize,
    }

    let mut stack = Vec::with_capacity(64);
    stack.push(BuildTask {
        node_idx: 0,
        start: 0,
        end: n,
    });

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

        // 8-bin SAH split across all 3 axes
        let cext = cmax - cmin;
        let mut best_cost = f32::INFINITY;
        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;
        let mut found_split = false;

        for axis in 0..3 {
            let extent = cext[axis];
            if extent <= 1e-5 {
                continue;
            }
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
                left_area[i] = if cur_cnt > 0 {
                    aabb_half_area(cur_min, cur_max)
                } else {
                    0.0
                };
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
        } else {
            // Degenerate coincident centroids: separate small/tight leaves from large overlapping leaves
            // by surface half-area (then min-corner) so rays prune tight leaves before bloated containers.
            slice.sort_unstable_by(|a, b| {
                aabb_half_area(a.aabb_min, a.aabb_max)
                    .total_cmp(&aabb_half_area(b.aabb_min, b.aabb_max))
                    .then_with(|| a.aabb_min.x.total_cmp(&b.aabb_min.x))
            });
        }

        let mid = task.start + mid_rel;
        let left_idx = nodes.len();
        nodes.push(ShadowBvhNodeGpu::default());
        nodes.push(ShadowBvhNodeGpu::default());

        nodes[task.node_idx] = ShadowBvhNodeGpu {
            aabb_min: bmin.to_array(),
            left_or_cluster: left_idx as u32,
            aabb_max: bmax.to_array(),
            meta: 0, // internal node
        };

        // Push right then left so left is built first (cache-friendly DFS layout)
        stack.push(BuildTask {
            node_idx: left_idx + 1,
            start: mid,
            end: task.end,
        });
        stack.push(BuildTask {
            node_idx: left_idx,
            start: task.start,
            end: mid,
        });
    }

    nodes
}

fn create_half_rgba16f(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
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

fn tex_2d_unfilterable_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn tex_2d_uint_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex_rgba16f_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

/// Pack `RtShadowUniform::counts_flags[3]` bitmask shared by `rt_shadow_trace.wgsl` and `rt_shadow_denoise.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn pack_dir_shadow_flags(
    shadows_enabled: bool,
    hist_valid: bool,
    hiz_pretrace: bool,
    hard_mode: bool,
    quad_phase: u32,
    footprint_override: u32,
    animate_enabled: bool,
    shadows_dynamic: bool,
    adaptive_rays: bool,
    base_spp: u32,
    max_adaptive_spp: u32,
    debug_spp_heatmap: bool,
) -> u32 {
    let mut flags = 0u32;
    if shadows_enabled {
        flags |= 1 << 0;
    }
    if hist_valid {
        flags |= 1 << 1;
    }
    if hiz_pretrace {
        flags |= 1 << 2;
    }
    if hard_mode {
        flags |= 1 << 3;
    }
    flags |= (quad_phase & 3) << 4;
    flags |= (footprint_override & 7) << 8;
    if animate_enabled {
        flags |= 1 << 11;
    }
    if shadows_dynamic {
        flags |= 1 << 12;
    }
    let eff_adaptive = adaptive_rays && !hard_mode;
    if eff_adaptive {
        flags |= 1 << 13;
    }
    let eff_max_spp = if hard_mode {
        1
    } else if eff_adaptive {
        max_adaptive_spp.clamp(base_spp.max(1), 8)
    } else {
        base_spp.clamp(1, 8)
    };
    flags |= (eff_max_spp & 0xF) << 14;
    if debug_spp_heatmap {
        flags |= 1 << 18;
    }
    flags
}

/// Option A SPP selection policy:
/// - Crisp mode: always 1 spp (sharp zero-radius sun ray).
/// - Temporal history valid (including cinematics warmup frame >= 1): 1 spp temporal accumulation.
/// - First frame / history invalidated (realtime): 4 spp burst.
/// - Offline single frame (`render shot` / `debug-sheet`): 8 spp clean burst.
pub fn select_dir_shadow_spp(
    is_crisp: bool,
    hist_valid: bool,
    is_offline_single_frame: bool,
) -> u32 {
    if is_crisp || hist_valid {
        1
    } else if is_offline_single_frame {
        8
    } else {
        4
    }
}

/// Per-viewport half-resolution RT directional shadow & spatiotemporal denoiser target set.
pub struct ShadowViewTargets {
    pub half_w: u32,
    pub half_h: u32,
    pub target_gen: u64,
    pub raw_tex: wgpu::Texture,
    pub raw_view: wgpu::TextureView,
    pub hist_tex: [wgpu::Texture; 2],
    pub hist_view: [wgpu::TextureView; 2],
    pub atrous_tmp_tex: wgpu::Texture,
    pub atrous_tmp_view: wgpu::TextureView,
    pub geom_tex: [wgpu::Texture; 2],
    pub geom_view: [wgpu::TextureView; 2],
    pub output_pid: PhysicalId,
    pub last_quad_offset: [u32; 2],
    pub last_max_trace_dist: f32,
    pub last_params_sig: u64,
    pub last_sun_dir: Vec3,
    pub history_valid: bool,
    pub ping: usize,
    pub frame_counter: u32,
}

impl ShadowViewTargets {
    pub fn new(device: &wgpu::Device) -> Self {
        let (raw_tex, raw_view) = create_half_rgba16f(device, "rt_shadow_raw", 64, 64);
        let (h0, h0v) = create_half_rgba16f(device, "rt_shadow_hist_0", 64, 64);
        let (h1, h1v) = create_half_rgba16f(device, "rt_shadow_hist_1", 64, 64);
        let (at_tex, at_view) = create_half_rgba16f(device, "rt_shadow_atrous_tmp", 64, 64);
        let (g0, g0v) = create_half_rgba16f(device, "rt_shadow_geom_0", 64, 64);
        let (g1, g1v) = create_half_rgba16f(device, "rt_shadow_geom_1", 64, 64);
        Self {
            half_w: 64,
            half_h: 64,
            target_gen: 1,
            raw_tex,
            raw_view,
            hist_tex: [h0, h1],
            hist_view: [h0v, h1v],
            atrous_tmp_tex: at_tex,
            atrous_tmp_view: at_view,
            geom_tex: [g0, g1],
            geom_view: [g0v, g1v],
            output_pid: PhysicalId::next(),
            last_quad_offset: [0, 0],
            last_max_trace_dist: 64.0,
            last_params_sig: 0,
            last_sun_dir: Vec3::ZERO,
            history_valid: false,
            ping: 0,
            frame_counter: 0,
        }
    }

    pub fn invalidate_history(&mut self) {
        self.history_valid = false;
    }

    pub fn ensure_trace_res(
        &mut self,
        device: &wgpu::Device,
        full_w: u32,
        full_h: u32,
        force_full_res: bool,
    ) {
        let pixels = (full_w.max(1) as u64) * (full_h.max(1) as u64);
        let use_full = force_full_res || pixels <= FULL_RES_SHADOW_PIXEL_THRESHOLD;
        let hw = if use_full {
            full_w.max(1)
        } else {
            full_w.div_ceil(2).max(1)
        };
        let hh = if use_full {
            full_h.max(1)
        } else {
            full_h.div_ceil(2).max(1)
        };
        if hw == self.half_w && hh == self.half_h {
            return;
        }
        let (raw_tex, raw_view) = create_half_rgba16f(device, "rt_shadow_raw", hw, hh);
        let (h0, h0v) = create_half_rgba16f(device, "rt_shadow_hist_0", hw, hh);
        let (h1, h1v) = create_half_rgba16f(device, "rt_shadow_hist_1", hw, hh);
        let (at_tex, at_view) = create_half_rgba16f(device, "rt_shadow_atrous_tmp", hw, hh);
        let (g0, g0v) = create_half_rgba16f(device, "rt_shadow_geom_0", hw, hh);
        let (g1, g1v) = create_half_rgba16f(device, "rt_shadow_geom_1", hw, hh);
        self.raw_tex = raw_tex;
        self.raw_view = raw_view;
        self.hist_tex = [h0, h1];
        self.hist_view = [h0v, h1v];
        self.atrous_tmp_tex = at_tex;
        self.atrous_tmp_view = at_view;
        self.geom_tex = [g0, g1];
        self.geom_view = [g0v, g1v];
        self.half_w = hw;
        self.half_h = hh;
        self.output_pid = PhysicalId::next();
        self.target_gen = self.target_gen.wrapping_add(1).max(1);
        self.history_valid = false;
    }

    pub fn last_quad_phase(&self) -> u32 {
        self.frame_counter.wrapping_sub(1) & 3
    }

    pub fn active_dir_shadow_view(&self) -> &wgpu::TextureView {
        &self.atrous_tmp_view
    }

    pub fn active_dir_shadow_pid(&self) -> PhysicalId {
        self.output_pid
    }
}

/// Persistent world-shared GPU resources & compute pipelines for 8-Splat Cluster-BVH + Half-Res RT Directional Soft Shadows.
pub struct ShadowBvhSystem {
    pub subcluster_bgl: wgpu::BindGroupLayout,
    pub subcluster_pipeline: wgpu::ComputePipeline,

    pub trace_bgl: wgpu::BindGroupLayout,
    pub trace_pipeline: wgpu::ComputePipeline,

    pub denoise_bgl: wgpu::BindGroupLayout,
    pub temporal_pipeline: wgpu::ComputePipeline,
    pub atrous_pipeline: wgpu::ComputePipeline,

    pub subcluster_u_buf: wgpu::Buffer,
    pub rt_u_buf: wgpu::Buffer,
    pub atrous_u_bufs: [wgpu::Buffer; 3],

    pub bvh_nodes_buf: wgpu::Buffer,
    pub bvh_nodes_cap: u32,
    pub bvh_node_count: u32,
    pub bvh_nodes_pid: PhysicalId,
    pub bvh_nodes_gen: u64,

    pub sub_buckets_buf: wgpu::Buffer,
    pub sub_perm_buf: wgpu::Buffer,
    /// Option 2B: Pre-baked 8-byte `BucketSurfel8B` cards (`36 x 8B = 288 B / cluster`, `@binding(8)`).
    pub sub_surfel_cards_buf: wgpu::Buffer,
    pub sub_cluster_cap: u32,
    pub sub_buffers_gen: u64,
    /// P2: Dirty dynamic cluster index list for incremental O(D) GPU subcluster micro-BVH refit.
    pub dirty_clusters_buf: wgpu::Buffer,
    pub dirty_clusters_cap: u32,
    pub dirty_clusters_pid: PhysicalId,
    pub dirty_clusters_gen: u64,
    pub subcluster_dispatch_count: u32,
    tlas_nodes: Vec<ShadowBvhNodeGpu>,
    tlas_parents: Vec<u32>,
    cluster_to_leaf: Vec<u32>,
    last_static_topo_sig: u64,
    last_raw_dynamic_ver: u64,

    pub sub_buckets_pid: PhysicalId,
    pub sub_perm_pid: PhysicalId,
    pub sub_surfel_cards_pid: PhysicalId,
    pub subcluster_layout_key: crate::graph::LayoutKey,
    pub trace_layout_key: crate::graph::LayoutKey,
    pub denoise_layout_key: crate::graph::LayoutKey,

    // World BVH cache signatures
    pub last_tlas_sig: u64,
    pub last_subcluster_sig: u64,
}

impl ShadowBvhSystem {
    pub fn new(
        device: &wgpu::Device,
        subcluster_wgsl: &str,
        trace_wgsl: &str,
        denoise_wgsl: &str,
    ) -> Self {
        let subcluster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow_bvh_build_wgsl"),
            source: wgpu::ShaderSource::Wgsl(subcluster_wgsl.into()),
        });
        let subcluster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_subcluster_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, true),
                storage_entry(8, false), // sub_surfel_cards (strictly 8/8 WebGPU Core SB!)
            ],
        });
        let subcluster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_subcluster_layout"),
            bind_group_layouts: &[&subcluster_bgl],
            push_constant_ranges: &[],
        });
        let subcluster_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_subcluster_build"),
            layout: Some(&subcluster_layout),
            module: &subcluster_shader,
            entry_point: Some("cs_subcluster_build"),
            compilation_options: Default::default(),
            cache: None,
        });

        let trace_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_shadow_trace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(trace_wgsl.into()),
        });
        let trace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_shadow_trace_bgl"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                tex_2d_unfilterable_entry(8),
                tex_2d_unfilterable_entry(9),
                tex_2d_unfilterable_entry(10),
                tex_2d_unfilterable_entry(11),
                tex_2d_unfilterable_entry(12),
                storage_tex_rgba16f_entry(13),
                tex_2d_unfilterable_entry(14), // prev_shadow_hist
                tex_2d_unfilterable_entry(15), // prev_geom_tex
                tex_2d_unfilterable_entry(16), // gbuf_velocity
                tex_2d_uint_entry(17),         // gbuf_instance
            ],
        });
        let trace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_shadow_trace_layout"),
            bind_group_layouts: &[&trace_bgl],
            push_constant_ranges: &[],
        });
        let trace_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_rt_dir_shadow_trace"),
            layout: Some(&trace_layout),
            module: &trace_shader,
            entry_point: Some("cs_rt_dir_shadow_trace"),
            compilation_options: Default::default(),
            cache: None,
        });

        let denoise_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_shadow_denoise_wgsl"),
            source: wgpu::ShaderSource::Wgsl(denoise_wgsl.into()),
        });
        let denoise_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt_shadow_denoise_bgl"),
            entries: &[
                uniform_entry(0),
                tex_2d_unfilterable_entry(1),
                tex_2d_unfilterable_entry(2),
                tex_2d_unfilterable_entry(3),
                tex_2d_unfilterable_entry(4),
                tex_2d_unfilterable_entry(5),
                tex_2d_unfilterable_entry(6),
                tex_2d_uint_entry(7),
                storage_tex_rgba16f_entry(8),
                storage_tex_rgba16f_entry(9),
            ],
        });
        let denoise_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt_shadow_denoise_layout"),
            bind_group_layouts: &[&denoise_bgl],
            push_constant_ranges: &[],
        });
        let temporal_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_rt_dir_shadow_temporal"),
            layout: Some(&denoise_layout),
            module: &denoise_shader,
            entry_point: Some("cs_rt_dir_shadow_temporal"),
            compilation_options: Default::default(),
            cache: None,
        });
        let atrous_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_rt_dir_shadow_atrous"),
            layout: Some(&denoise_layout),
            module: &denoise_shader,
            entry_point: Some("cs_rt_dir_shadow_atrous"),
            compilation_options: Default::default(),
            cache: None,
        });

        let subcluster_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_subcluster_u"),
            size: std::mem::size_of::<SubClusterBuildUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rt_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt_shadow_u"),
            size: std::mem::size_of::<RtShadowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let atrous_u_bufs = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("rt_shadow_atrous_u_{i}")),
                size: std::mem::size_of::<RtShadowUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let init_nodes = 64u32;
        let bvh_nodes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_bvh_nodes"),
            size: (init_nodes as u64) * (std::mem::size_of::<ShadowBvhNodeGpu>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init_clusters = 64u32;
        let sub_buckets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_sub_buckets"),
            size: (init_clusters as u64)
                * (SUB_CLUSTER_BUCKET_STRIDE as u64)
                * (std::mem::size_of::<QuantizedAabb8B>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sub_perm_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_sub_perm"),
            size: (init_clusters as u64) * (SUB_CLUSTER_PERM_WORDS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sub_surfel_cards_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_sub_surfel_cards"),
            size: (init_clusters as u64)
                * (SUB_CLUSTER_BUCKET_STRIDE as u64)
                * (std::mem::size_of::<BucketSurfel8B>() as u64),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dirty_clusters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_dirty_clusters"),
            size: (init_clusters as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            subcluster_bgl,
            subcluster_pipeline,
            trace_bgl,
            trace_pipeline,
            denoise_bgl,
            temporal_pipeline,
            atrous_pipeline,
            subcluster_u_buf,
            rt_u_buf,
            atrous_u_bufs,
            bvh_nodes_buf,
            bvh_nodes_cap: init_nodes,
            bvh_node_count: 0,
            bvh_nodes_pid: PhysicalId::next(),
            bvh_nodes_gen: 1,
            sub_buckets_buf,
            sub_perm_buf,
            sub_surfel_cards_buf,
            sub_cluster_cap: init_clusters,
            sub_buffers_gen: 1,
            dirty_clusters_buf,
            dirty_clusters_cap: init_clusters,
            dirty_clusters_pid: PhysicalId::next(),
            dirty_clusters_gen: 1,
            subcluster_dispatch_count: 0,
            tlas_nodes: Vec::new(),
            tlas_parents: Vec::new(),
            cluster_to_leaf: Vec::new(),
            last_static_topo_sig: 0,
            last_raw_dynamic_ver: 0,
            sub_buckets_pid: PhysicalId::next(),
            sub_perm_pid: PhysicalId::next(),
            sub_surfel_cards_pid: PhysicalId::next(),
            subcluster_layout_key: crate::graph::LayoutKey::next(),
            trace_layout_key: crate::graph::LayoutKey::next(),
            denoise_layout_key: crate::graph::LayoutKey::next(),
            last_tlas_sig: 0,
            last_subcluster_sig: 0,
        }
    }

    pub fn ensure_subcluster_capacity(&mut self, device: &wgpu::Device, cluster_count: u32) {
        let needed = cluster_count.max(64);
        if needed <= self.sub_cluster_cap {
            return;
        }
        let cap = needed.next_power_of_two();
        self.sub_buckets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_sub_buckets"),
            size: (cap as u64)
                * (SUB_CLUSTER_BUCKET_STRIDE as u64)
                * (std::mem::size_of::<QuantizedAabb8B>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.sub_perm_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_sub_perm"),
            size: (cap as u64) * (SUB_CLUSTER_PERM_WORDS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.sub_surfel_cards_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow_sub_surfel_cards"),
            size: (cap as u64)
                * (SUB_CLUSTER_BUCKET_STRIDE as u64)
                * (std::mem::size_of::<BucketSurfel8B>() as u64),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.sub_cluster_cap = cap;
        self.sub_buffers_gen = self.sub_buffers_gen.wrapping_add(1).max(1);
        self.last_subcluster_sig = 0; // force rebuild into new buffers
    }

    /// Update TLAS BVH on CPU when scene clusters/transforms/scale changed, and return structured
    /// rebuild/shadow/GI classification for `cs_subcluster_build`, shadow denoising, and GI invalidation.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_bvh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        clusters: &[SplatClusterGpu],
        instances: &[GpuInstance],
        pool_gen: u64,
        static_ver: u64,
        dynamic_ver: u64,
        raw_dynamic_ver: u64,
        instance_dynamic_vers: &[u64],
        dirty_dynamic_all_ver: u64,
        splat_scale: f32,
        alpha_cutoff: f32,
        footprint_override: u32,
        total_splats: u32,
        anim_enabled: bool,
        sim_time: f32,
    ) -> BvhPrepareResult {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let cluster_count = clusters.len() as u32;
        // Detect instanced shared-BLAS clusters (`CLUSTER_FLAG_SHARED_BLAS`) so `sub_buckets` /
        // `sub_perm` / `sub_surfel_cards` allocate and build ONLY unique BLAS micro-trees (e.g. 94 instead of 9,400!).
        let mut any_shared_blas = false;
        let mut max_blas_id = 0u32;
        for (cid, c) in clusters.iter().enumerate() {
            if (c.flags() & CLUSTER_FLAG_SHARED_BLAS) != 0 {
                any_shared_blas = true;
                max_blas_id = max_blas_id.max(c.lod_budget.to_bits());
            } else {
                max_blas_id = max_blas_id.max(cid as u32);
            }
        }
        let subcluster_slot_count = if cluster_count == 0 {
            0
        } else if any_shared_blas {
            max_blas_id.saturating_add(1)
        } else {
            cluster_count
        };
        self.ensure_subcluster_capacity(device, subcluster_slot_count);

        let mut static_th = DefaultHasher::new();
        pool_gen.hash(&mut static_th);
        static_ver.hash(&mut static_th);
        cluster_count.hash(&mut static_th);
        splat_scale.to_bits().hash(&mut static_th);
        alpha_cutoff.to_bits().hash(&mut static_th);
        footprint_override.hash(&mut static_th);
        let static_topo_sig = static_th.finish();

        let mut th = DefaultHasher::new();
        static_topo_sig.hash(&mut th);
        dynamic_ver.hash(&mut th);
        let tlas_sig = th.finish();

        // P2: Fast O(D log N) incremental dynamic refit when static topology is unchanged & only dynamic clusters moved!
        let mut used_incremental_refit = false;
        let mut no_bvh_dirty_changes = false;
        let mut static_topology_changed = false;
        let mut shadow_casters_changed = false;
        let mut gi_dynamic_casters_changed = false;
        let mut dirty_list: Vec<u32> = Vec::new();
        if tlas_sig != self.last_tlas_sig {
            if static_topo_sig == self.last_static_topo_sig
                && !self.tlas_nodes.is_empty()
                && self.cluster_to_leaf.len() == clusters.len()
            {
                let prev_raw_dyn = self.last_raw_dynamic_ver;
                let use_per_inst_filter = !anim_enabled
                    && !instance_dynamic_vers.is_empty()
                    && dirty_dynamic_all_ver <= prev_raw_dyn
                    && raw_dynamic_ver > prev_raw_dyn;
                let mut dynamic_topo_changed = false;
                for (cid, c) in clusters.iter().enumerate() {
                    if (c.flags() & CLUSTER_FLAG_DYNAMIC) != 0
                        && (c.flags() & CLUSTER_FLAG_SUBDIVIDED) == 0
                        && c.count() > 0
                    {
                        let inst_flags = instances
                            .get(c.instance_idx as usize)
                            .map(|i| i.entity_id_flags[2])
                            .unwrap_or(0);
                        let excluded = instance_excluded_from_bvh(inst_flags);
                        let has_leaf = self.cluster_to_leaf[cid] != u32::MAX;
                        if excluded {
                            if has_leaf {
                                dynamic_topo_changed = true;
                                break;
                            }
                            continue;
                        }
                        if !has_leaf {
                            dynamic_topo_changed = true;
                            break;
                        }
                        let inst_dirty = !use_per_inst_filter
                            || instance_dynamic_vers
                                .get(c.instance_idx as usize)
                                .copied()
                                .unwrap_or(0)
                                > prev_raw_dyn;
                        if !inst_dirty {
                            continue;
                        }
                        if (inst_flags & INSTANCE_FLAG_NO_SHADOW) == 0 {
                            shadow_casters_changed = true;
                        }
                        if (inst_flags & INSTANCE_FLAG_NO_GI) == 0 {
                            gi_dynamic_casters_changed = true;
                        }
                        dirty_list.push(cid as u32);
                    }
                }
                if !dynamic_topo_changed && dirty_list.is_empty() {
                    // Only BVH-excluded dynamic clusters (e.g. volumetric smoke or NO_SHADOW|NO_GI backdrop)
                    // or already-clean dynamic instances existed.
                    used_incremental_refit = true;
                    no_bvh_dirty_changes = true;
                } else if !dynamic_topo_changed
                    && dirty_list.len() * 4 < clusters.len().max(1)
                    && refit_cluster_tlas_bottom_up(
                        &mut self.tlas_nodes,
                        &self.tlas_parents,
                        &self.cluster_to_leaf,
                        &dirty_list,
                        clusters,
                        instances,
                        splat_scale,
                    )
                {
                    queue.write_buffer(&self.bvh_nodes_buf, 0, bytemuck::cast_slice(&self.tlas_nodes));
                    used_incremental_refit = true;
                }
            }

            if !used_incremental_refit {
                let (nodes, parents, c2l) =
                    build_cluster_tlas_sah_with_topology(clusters, instances, splat_scale);
                self.bvh_node_count = nodes.len() as u32;
                if !nodes.is_empty() {
                    if self.bvh_node_count > self.bvh_nodes_cap {
                        let cap = self.bvh_node_count.next_power_of_two().max(64);
                        self.bvh_nodes_buf = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("shadow_bvh_nodes"),
                            size: (cap as u64) * (std::mem::size_of::<ShadowBvhNodeGpu>() as u64),
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        self.bvh_nodes_cap = cap;
                        self.bvh_nodes_gen = self.bvh_nodes_gen.wrapping_add(1).max(1);
                    }
                    queue.write_buffer(&self.bvh_nodes_buf, 0, bytemuck::cast_slice(&nodes));
                }
                self.tlas_nodes = nodes;
                self.tlas_parents = parents;
                self.cluster_to_leaf = c2l;
                static_topology_changed = true;
                self.last_static_topo_sig = static_topo_sig;
            }
            self.last_tlas_sig = tlas_sig;
            self.last_raw_dynamic_ver = raw_dynamic_ver;
        }

        let sub_sig = tlas_sig;
        if no_bvh_dirty_changes && self.last_subcluster_sig != 0 {
            self.last_subcluster_sig = sub_sig;
            return BvhPrepareResult {
                need_subcluster_build: false,
                static_topology_changed,
                shadow_casters_changed,
                gi_dynamic_casters_changed,
            };
        }
        let need_subcluster_build = cluster_count > 0 && sub_sig != self.last_subcluster_sig;
        if need_subcluster_build {
            let mut build_list: Option<Vec<u32>> = None;
            if used_incremental_refit && !dirty_list.is_empty() && self.last_subcluster_sig != 0 {
                if any_shared_blas {
                    let mut seen = std::collections::HashSet::with_capacity(dirty_list.len());
                    let deduped: Vec<u32> = dirty_list
                        .iter()
                        .copied()
                        .filter(|&cid| {
                            let c = &clusters[cid as usize];
                            let bid = if (c.flags() & CLUSTER_FLAG_SHARED_BLAS) != 0 {
                                c.lod_budget.to_bits()
                            } else {
                                cid
                            };
                            seen.insert(bid)
                        })
                        .collect();
                    build_list = Some(deduped);
                } else {
                    build_list = Some(dirty_list);
                }
            } else if any_shared_blas {
                let mut seen = vec![false; subcluster_slot_count as usize];
                let mut canonical = Vec::with_capacity(subcluster_slot_count as usize);
                for (cid, c) in clusters.iter().enumerate() {
                    if c.count() == 0 || (c.flags() & CLUSTER_FLAG_SUBDIVIDED) != 0 {
                        continue;
                    }
                    let bid = if (c.flags() & CLUSTER_FLAG_SHARED_BLAS) != 0 {
                        c.lod_budget.to_bits() as usize
                    } else {
                        cid
                    };
                    if bid < seen.len() && !seen[bid] {
                        seen[bid] = true;
                        canonical.push(cid as u32);
                    }
                }
                build_list = Some(canonical);
            }

            if let Some(list) = build_list {
                let needed_dirty = list.len() as u32;
                if needed_dirty == 0 {
                    self.subcluster_dispatch_count = 0;
                    self.last_subcluster_sig = sub_sig;
                    return BvhPrepareResult {
                        need_subcluster_build: false,
                        static_topology_changed,
                        shadow_casters_changed,
                        gi_dynamic_casters_changed,
                    };
                }
                if needed_dirty > self.dirty_clusters_cap {
                    let cap = needed_dirty.next_power_of_two().max(64);
                    self.dirty_clusters_buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("shadow_dirty_clusters"),
                        size: (cap as u64) * 4,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    self.dirty_clusters_cap = cap;
                    self.dirty_clusters_gen = self.dirty_clusters_gen.wrapping_add(1).max(1);
                }
                queue.write_buffer(&self.dirty_clusters_buf, 0, bytemuck::cast_slice(&list));
                let u = SubClusterBuildUniform {
                    counts_flags: [
                        needed_dirty,
                        total_splats,
                        (if anim_enabled { 1 } else { 0 }) | 2, // bit 1 = explicit cluster list
                        footprint_override,
                    ],
                    params: [splat_scale, alpha_cutoff, sim_time, 0.0],
                };
                queue.write_buffer(&self.subcluster_u_buf, 0, bytemuck::bytes_of(&u));
                self.subcluster_dispatch_count = needed_dirty;
            } else {
                let u = SubClusterBuildUniform {
                    counts_flags: [
                        cluster_count,
                        total_splats,
                        if anim_enabled { 1 } else { 0 },
                        footprint_override,
                    ],
                    params: [splat_scale, alpha_cutoff, sim_time, 0.0],
                };
                queue.write_buffer(&self.subcluster_u_buf, 0, bytemuck::bytes_of(&u));
                self.subcluster_dispatch_count = cluster_count;
            }
            self.last_subcluster_sig = sub_sig;
        }

        BvhPrepareResult {
            need_subcluster_build,
            static_topology_changed,
            shadow_casters_changed,
            gi_dynamic_casters_changed,
        }
    }

    /// Prepare `RtShadowUniform` for the current viewport and advance that viewport's ping-pong / temporal state.
    /// Returns `(cur_slot, prev_slot, is_deterministic_hard)` where `view.atrous_tmp_view` will hold the final output.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_dir_shadow_frame(
        &self,
        view: &mut ShadowViewTargets,
        queue: &wgpu::Queue,
        full_w: u32,
        full_h: u32,
        sun_dir: Vec3,
        sun_tan_half: f32,
        splat_scale: f32,
        shadow_normal_bias: f32,
        shadow_bias: f32,
        shadow_alpha_cutoff: f32,
        max_trace_dist: f32,
        shadows_enabled: bool,
        is_deterministic_hard: bool,
        footprint_override: u32,
        allow_temporal_history: bool,
        is_offline_single_frame: bool,
        hiz_pretrace: bool,
        animate_enabled: bool,
        shadows_dynamic: bool,
        adaptive_rays: bool,
        max_realtime_adaptive_spp: u32,
        debug_spp_heatmap: bool,
        params_sig: u64,
        jitter_delta_px: [f32; 2],
        jitter_active: bool,
    ) -> (usize, usize, bool) {
        let sun_n = sun_dir.normalize_or_zero();
        let sun_n = if sun_n.length_squared() > 1e-4 {
            sun_n
        } else {
            Vec3::new(0.4, 0.8, 0.4).normalize()
        };

        let eff_tan_half = if is_deterministic_hard || sun_tan_half <= 1e-5 {
            0.0
        } else {
            sun_tan_half.max(0.0)
        };
        let hard_mode = is_deterministic_hard || eff_tan_half <= 1e-5;

        let sun_dot = view.last_sun_dir.dot(sun_n);
        // Smooth slow sun rotations (< ~1.5 deg/frame, e.g. time-of-day or slider drag) keep temporal
        // history alive but activate anti-ghosting clamping via `eff_shadows_dynamic`.
        let sun_moved = view.history_valid && sun_dot < 0.9999995;

        // Reset temporal history on sun angle jump (> ~1.5 deg), shadow param change, or disabled temporal history
        if !allow_temporal_history
            || sun_dot < 0.9996
            || view.last_params_sig != params_sig
        {
            view.history_valid = false;
        }
        view.last_sun_dir = sun_n;
        view.last_params_sig = params_sig;

        let hist_valid = view.history_valid && allow_temporal_history;
        let eff_shadows_dynamic = shadows_dynamic || (sun_moved && hist_valid);
        let spp = select_dir_shadow_spp(hard_mode, hist_valid, is_offline_single_frame);
        let max_adaptive_spp = if hist_valid {
            max_realtime_adaptive_spp.clamp(spp, 8)
        } else {
            spp
        };

        // Fixed quadrant (0, 0) eliminates 4-frame cross-quadrant temporal disocclusion & period-4 flicker
        let quad_phase = 0u32;
        let flags = pack_dir_shadow_flags(
            shadows_enabled,
            hist_valid,
            hiz_pretrace,
            hard_mode,
            quad_phase,
            footprint_override,
            animate_enabled,
            eff_shadows_dynamic,
            adaptive_rays,
            spp,
            max_adaptive_spp,
            debug_spp_heatmap,
        );

        let max_d = max_trace_dist.max(12.0);
        view.last_quad_offset = [0, 0];
        view.last_max_trace_dist = max_d;

        let s_mult = splat_scale.max(0.2);
        let eff_normal_bias = shadow_normal_bias.clamp(0.0, 10.0);
        let eff_depth_bias = shadow_bias.clamp(0.0, 5.0);
        let eff_alpha_cutoff = shadow_alpha_cutoff.clamp(0.02, 0.99);
        // Keep global `temporal_blend_min = 0.08` only when the sun itself rotated (global shadow shift).
        // For local dynamic casters under a stationary sun, pass `0.015` and let `rt_shadow_denoise.wgsl`
        // promote only pixels with motion or local visibility/hit divergence to fast dynamic history (0.08 / 12f).
        let temporal_blend_min = if sun_moved && hist_valid { 0.08 } else { 0.015 };

        let base_u = RtShadowUniform {
            sun_dir_tan: [sun_n.x, sun_n.y, sun_n.z, eff_tan_half],
            dims: [
                view.half_w as f32,
                view.half_h as f32,
                full_w.max(1) as f32,
                full_h.max(1) as f32,
            ],
            params_a: [
                s_mult,
                1.0 / (s_mult * s_mult),
                eff_normal_bias,
                max_d,
            ],
            counts_flags: [spp, view.frame_counter, self.bvh_node_count, flags],
            denoise_params: [1.0, temporal_blend_min, 0.04, 32.0],
            jitter_params: [
                jitter_delta_px[0],
                jitter_delta_px[1],
                if jitter_active { 1.0 } else { 0.0 },
                0.0,
            ],
            bias_params: [eff_depth_bias, eff_alpha_cutoff, 0.0, 0.0],
        };
        queue.write_buffer(&self.rt_u_buf, 0, bytemuck::bytes_of(&base_u));

        // 3 À-Trous step uniforms (steps 1, 2, 4)
        let steps = [1.0f32, 2.0, 4.0];
        for (i, &step) in steps.iter().enumerate() {
            let mut au = base_u;
            au.denoise_params[0] = step;
            queue.write_buffer(&self.atrous_u_bufs[i], 0, bytemuck::bytes_of(&au));
        }

        let prev_slot = view.ping;
        let cur_slot = 1 - view.ping;
        view.ping = cur_slot;
        view.history_valid = allow_temporal_history;
        view.frame_counter = view.frame_counter.wrapping_add(1);
        (cur_slot, prev_slot, hard_mode)
    }

    /// Compute exact sweep-and-prune overlap & leaf-extent statistics over all live TLAS leaves.
    pub fn tlas_leaf_stats(&self) -> TlasLeafStats {
        let mut leaf_aabbs: Vec<([f32; 3], [f32; 3])> = Vec::new();
        let mut max_axes: Vec<f32> = Vec::new();
        for node in &self.tlas_nodes {
            if !node.is_leaf() {
                continue;
            }
            let ext_x = (node.aabb_max[0] - node.aabb_min[0]).max(0.0);
            let ext_y = (node.aabb_max[1] - node.aabb_min[1]).max(0.0);
            let ext_z = (node.aabb_max[2] - node.aabb_min[2]).max(0.0);
            max_axes.push(ext_x.max(ext_y).max(ext_z));
            leaf_aabbs.push((node.aabb_min, node.aabb_max));
        }
        if leaf_aabbs.is_empty() {
            return TlasLeafStats::default();
        }
        max_axes.sort_by(|a, b| a.total_cmp(b));
        let pct = |q: f32| -> f32 {
            let idx = ((max_axes.len() - 1) as f32 * q).round() as usize;
            max_axes[idx.min(max_axes.len() - 1)]
        };
        let mut order: Vec<usize> = (0..leaf_aabbs.len()).collect();
        order.sort_by(|&a, &b| leaf_aabbs[a].0[0].total_cmp(&leaf_aabbs[b].0[0]));
        let mut overlap = vec![0usize; leaf_aabbs.len()];
        for (i, &a) in order.iter().enumerate() {
            let (amin, amax) = leaf_aabbs[a];
            for &b in &order[(i + 1)..] {
                let (bmin, bmax) = leaf_aabbs[b];
                if bmin[0] > amax[0] {
                    break;
                }
                if amin[1] <= bmax[1]
                    && amax[1] >= bmin[1]
                    && amin[2] <= bmax[2]
                    && amax[2] >= bmin[2]
                {
                    overlap[a] += 1;
                    overlap[b] += 1;
                }
            }
        }
        let avg_overlap = overlap.iter().sum::<usize>() as f32 / overlap.len() as f32;
        TlasLeafStats {
            leaf_count: leaf_aabbs.len(),
            p50_axis: pct(0.50),
            p75_axis: pct(0.75),
            p95_axis: pct(0.95),
            max_axis: max_axes.last().copied().unwrap_or(0.0),
            avg_overlap,
            max_overlap: overlap.iter().copied().max().unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3;

    /// Exact Rust mirror of WGSL `intersect_gaussian_adjugate` for analytical verification.
    fn intersect_gaussian_adjugate_cpu(
        ro: Vec3,
        rd: Vec3,
        mu: Vec3,
        cov0: Vec3,
        cov1: Vec3,
        opacity: f32,
        inv_scale_sq: f32,
        is_hard_disc: bool,
    ) -> Option<(f32, f32)> {
        let p = ro - mu;
        let (xx, xy, xz) = (cov0.x, cov0.y, cov0.z);
        let (yy, yz, zz) = (cov1.x, cov1.y, cov1.z);

        let a00 = yy * zz - yz * yz;
        let a01 = xz * yz - xy * zz;
        let a02 = xy * yz - xz * yy;
        let a11 = xx * zz - xz * xz;
        let a12 = xy * xz - xx * yz;
        let a22 = xx * yy - xy * xy;

        let ad = Vec3::new(
            a00 * rd.x + a01 * rd.y + a02 * rd.z,
            a01 * rd.x + a11 * rd.y + a12 * rd.z,
            a02 * rd.x + a12 * rd.y + a22 * rd.z,
        );
        let denom = rd.dot(ad);
        if denom <= 1e-14 {
            return None;
        }
        let t = -p.dot(ad) / denom;
        if t <= 1e-4 {
            return None;
        }
        let w = p.cross(rd);
        let sw = Vec3::new(
            xx * w.x + xy * w.y + xz * w.z,
            xy * w.x + yy * w.y + yz * w.z,
            xz * w.x + yz * w.y + zz * w.z,
        );
        let m2 = (w.dot(sw) / denom).max(0.0) * inv_scale_sq;
        if is_hard_disc {
            if m2 > 2.51 {
                return None;
            }
            Some((t, opacity))
        } else {
            if m2 > 7.6 {
                return None;
            }
            Some((t, opacity * (-0.5 * m2).exp()))
        }
    }

    #[test]
    fn gpu_struct_sizes_match_wgsl_layout() {
        assert_eq!(std::mem::size_of::<ShadowBvhNodeGpu>(), 32);
        assert_eq!(std::mem::size_of::<QuantizedAabb8B>(), 8);
        assert_eq!(std::mem::size_of::<BucketSurfel8B>(), 8);
        assert_eq!(std::mem::size_of::<SubClusterBuildUniform>(), 32);
        assert_eq!(std::mem::size_of::<RtShadowUniform>(), 112);
    }

    #[test]
    fn subcluster_2d_dispatch_handles_over_65535_clusters() {
        assert_eq!(subcluster_dispatch_2d(0), (1, 1));
        assert_eq!(subcluster_dispatch_2d(1), (1, 1));
        assert_eq!(subcluster_dispatch_2d(65_535), (65_535, 1));
        assert_eq!(subcluster_dispatch_2d(65_536), (65_535, 2));
        assert_eq!(subcluster_dispatch_2d(131_071), (65_535, 3));
        let (x, y) = subcluster_dispatch_2d(200_000);
        assert!(x <= SUB_CLUSTER_MAX_WG_X && y <= SUB_CLUSTER_MAX_WG_X);
        assert!(u64::from(x) * u64::from(y) >= 200_000);
    }

    #[test]
    fn decoupled_no_shadow_and_no_gi_flags_in_tlas() {
        let instances = vec![
            // 0: Normal (Shadow + GI)
            GpuInstance {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                entity_id_flags: [1, 0, INSTANCE_FLAG_ACTIVE, 0],
                tint_material: [1.0; 4],
            },
            // 1: Water / GI-only (NO_SHADOW, contributes GI!) -> MUST stay in BVH with NO_SHADOW bit!
            GpuInstance {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                entity_id_flags: [2, 0, INSTANCE_FLAG_ACTIVE | INSTANCE_FLAG_NO_SHADOW, 0],
                tint_material: [1.0; 4],
            },
            // 2: Shadow-only (NO_GI, casts shadow) -> MUST stay in BVH with NO_GI bit!
            GpuInstance {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                entity_id_flags: [3, 0, INSTANCE_FLAG_ACTIVE | INSTANCE_FLAG_NO_GI, 0],
                tint_material: [1.0; 4],
            },
            // 3: Skybox / Backdrop (NO_SHADOW | NO_GI) -> MUST be excluded from BVH!
            GpuInstance {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                entity_id_flags: [
                    4,
                    0,
                    INSTANCE_FLAG_ACTIVE | INSTANCE_FLAG_NO_SHADOW | INSTANCE_FLAG_NO_GI,
                    0,
                ],
                tint_material: [1.0; 4],
            },
        ];
        let clusters: Vec<SplatClusterGpu> = (0..4u32)
            .map(|i| SplatClusterGpu {
                aabb_min: [i as f32 * 4.0, 0.0, 0.0],
                max_scale: 0.1,
                aabb_max: [i as f32 * 4.0 + 1.0, 1.0, 1.0],
                instance_idx: i,
                first_splat: i * 64,
                count_opacity_flags: SplatClusterGpu::pack_meta(64, 255, 0),
                lod_error_packed: engine_gpu::splat_pool::LOD_ERROR_PACKED_LEAF_ROOT,
                lod_budget: 64.0,
                parent_sphere: [i as f32 * 4.0 + 0.5, 0.5, 0.5, 0.9],
            })
            .collect();
        let nodes = build_cluster_tlas_sah(&clusters, &instances, 1.0);
        let leaves: Vec<&ShadowBvhNodeGpu> = nodes.iter().filter(|n| n.is_leaf()).collect();
        assert_eq!(leaves.len(), 3, "only NO_SHADOW|NO_GI backdrop must be excluded");

        let find_leaf = |cid: u32| leaves.iter().find(|n| n.left_or_cluster == cid).copied();
        let l0 = find_leaf(0).expect("normal leaf");
        let l1 = find_leaf(1).expect("NO_SHADOW GI leaf");
        let l2 = find_leaf(2).expect("NO_GI shadow leaf");
        assert!(find_leaf(3).is_none(), "NO_SHADOW|NO_GI leaf must be excluded");

        assert_eq!((l0.meta >> 8) & (BVH_LEAF_FLAG_NO_SHADOW | BVH_LEAF_FLAG_NO_GI), 0);
        assert_ne!((l1.meta >> 8) & BVH_LEAF_FLAG_NO_SHADOW, 0);
        assert_eq!((l1.meta >> 8) & BVH_LEAF_FLAG_NO_GI, 0);
        assert_eq!((l2.meta >> 8) & BVH_LEAF_FLAG_NO_SHADOW, 0);
        assert_ne!((l2.meta >> 8) & BVH_LEAF_FLAG_NO_GI, 0);
    }

    #[test]
    fn incremental_refit_handles_no_shadow_gi_and_excluded_dynamic_clusters() {
        let gpu = engine_gpu::context::GpuContext::new_headless().expect("headless gpu");
        let subcluster_wgsl = format!(
            "{}\n{}\n{}\n{}",
            include_str!("../shaders/common/pbr_brdf.wgsl"),
            include_str!("../shaders/common/splat_anim.wgsl"),
            include_str!("../shaders/common/ray_gaussian.wgsl"),
            include_str!("../shaders/shadow_bvh_build.wgsl"),
        );
        let trace_wgsl = format!(
            "{}\n{}\n{}\n{}\n{}",
            include_str!("../shaders/common/pbr_brdf.wgsl"),
            include_str!("../shaders/common/splat_anim.wgsl"),
            include_str!("../shaders/common/hiz_trace.wgsl"),
            include_str!("../shaders/common/ray_gaussian.wgsl"),
            include_str!("../shaders/rt_shadow_trace.wgsl"),
        );
        let denoise_wgsl = format!(
            "{}\n{}",
            include_str!("../shaders/common/pbr_brdf.wgsl"),
            include_str!("../shaders/rt_shadow_denoise.wgsl"),
        );
        let mut sys = ShadowBvhSystem::new(&gpu.device, &subcluster_wgsl, &trace_wgsl, &denoise_wgsl);

        // 6 static clusters + 1 dynamic NO_SHADOW GI cluster (water) + 1 dynamic VOLUMETRIC_MEDIA cluster (excluded)
        let mut instances: Vec<GpuInstance> = (0..6u32)
            .map(|i| GpuInstance {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                entity_id_flags: [i + 1, 0, INSTANCE_FLAG_ACTIVE, 0],
                tint_material: [1.0; 4],
            })
            .collect();
        instances.push(GpuInstance {
            model: Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)).to_cols_array_2d(),
            entity_id_flags: [10, 0, INSTANCE_FLAG_ACTIVE | INSTANCE_FLAG_NO_SHADOW, 0],
            tint_material: [1.0; 4],
        });
        instances.push(GpuInstance {
            model: Mat4::from_translation(Vec3::new(5.0, 1.0, 0.0)).to_cols_array_2d(),
            entity_id_flags: [11, 0, INSTANCE_FLAG_ACTIVE | INSTANCE_FLAG_VOLUMETRIC_MEDIA, 0],
            tint_material: [1.0; 4],
        });
        let clusters: Vec<SplatClusterGpu> = (0..8u32)
            .map(|i| {
                let flags = if i >= 6 { CLUSTER_FLAG_DYNAMIC } else { 0 };
                SplatClusterGpu {
                    aabb_min: [i as f32 * 3.0, 0.0, 0.0],
                    max_scale: 0.1,
                    aabb_max: [i as f32 * 3.0 + 1.0, 1.0, 1.0],
                    instance_idx: i,
                    first_splat: i * 32,
                    count_opacity_flags: SplatClusterGpu::pack_meta(32, 255, flags),
                    lod_error_packed: engine_gpu::splat_pool::LOD_ERROR_PACKED_LEAF_ROOT,
                    lod_budget: 32.0,
                    parent_sphere: [i as f32 * 3.0 + 0.5, 0.5, 0.5, 0.9],
                }
            })
            .collect();

        // Initial full build
        let res0 = sys.prepare_bvh(
            &gpu.device,
            &gpu.queue,
            &clusters,
            &instances,
            1,
            1,
            1,
            1,
            &[],
            0,
            1.0,
            0.25,
            0,
            256,
            false,
            0.0,
        );
        assert!(res0.need_subcluster_build);
        assert!(res0.static_topology_changed);
        assert_eq!(sys.subcluster_dispatch_count, 8, "initial build dispatches all 8 clusters");
        assert_eq!(sys.tlas_leaf_stats().leaf_count, 7, "volumetric cluster must be excluded from TLAS");

        // Move BOTH the dynamic NO_SHADOW GI cluster AND the dynamic VOLUMETRIC_MEDIA cluster:
        // must take O(D log N) incremental refit (dispatching ONLY the 1 BVH-resident dynamic cluster)!
        instances[6].model = Mat4::from_translation(Vec3::new(0.0, 2.5, 0.0)).to_cols_array_2d();
        instances[7].model = Mat4::from_translation(Vec3::new(5.0, 4.0, 0.0)).to_cols_array_2d();
        let res1 = sys.prepare_bvh(
            &gpu.device,
            &gpu.queue,
            &clusters,
            &instances,
            1,
            1,
            2,
            2,
            &[],
            0,
            1.0,
            0.25,
            0,
            256,
            false,
            0.0,
        );
        assert!(res1.need_subcluster_build);
        assert!(!res1.static_topology_changed, "incremental dynamic refit must NOT flag static topology rebuild");
        assert!(!res1.shadow_casters_changed, "NO_SHADOW dynamic cluster must NOT flag shadow_casters_changed");
        assert!(res1.gi_dynamic_casters_changed, "GI-contributing dynamic cluster must flag gi_dynamic_casters_changed");
        assert_eq!(
            sys.subcluster_dispatch_count, 1,
            "excluded dynamic volumetric cluster must NOT abort incremental dirty-list refit"
        );
        let leaf6 = sys.tlas_nodes[sys.cluster_to_leaf[6] as usize];
        assert!((leaf6.aabb_min[1] - 2.5).abs() < 1e-4, "NO_SHADOW dynamic leaf must refit bounds");
        assert_ne!((leaf6.meta >> 8) & BVH_LEAF_FLAG_NO_SHADOW, 0);
    }

    #[test]
    fn prepare_bvh_separates_no_gi_character_from_gi_dynamic_casters_per_instance() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let subcluster_wgsl = format!(
            "{}\n{}\n{}\n{}",
            include_str!("../shaders/common/pbr_brdf.wgsl"),
            include_str!("../shaders/common/splat_anim.wgsl"),
            include_str!("../shaders/common/ray_gaussian.wgsl"),
            include_str!("../shaders/shadow_bvh_build.wgsl"),
        );
        let trace_wgsl = format!(
            "{}\n{}\n{}\n{}\n{}",
            include_str!("../shaders/common/pbr_brdf.wgsl"),
            include_str!("../shaders/common/splat_anim.wgsl"),
            include_str!("../shaders/common/hiz_trace.wgsl"),
            include_str!("../shaders/common/ray_gaussian.wgsl"),
            include_str!("../shaders/rt_shadow_trace.wgsl"),
        );
        let denoise_wgsl = format!(
            "{}\n{}",
            include_str!("../shaders/common/pbr_brdf.wgsl"),
            include_str!("../shaders/rt_shadow_denoise.wgsl"),
        );
        let mut sys = ShadowBvhSystem::new(&gpu.device, &subcluster_wgsl, &trace_wgsl, &denoise_wgsl);
        // 0..5: static architecture
        // 6: skinned character (NO_GI, casts shadows)
        // 7: moving dynamic door (casts GI + shadows)
        let mut instances: Vec<GpuInstance> = (0..6u32)
            .map(|i| GpuInstance {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                entity_id_flags: [i + 1, 0, INSTANCE_FLAG_ACTIVE, 0],
                tint_material: [1.0; 4],
            })
            .collect();
        instances.push(GpuInstance {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            entity_id_flags: [7, 0, INSTANCE_FLAG_ACTIVE | INSTANCE_FLAG_NO_GI, 0],
            tint_material: [1.0; 4],
        });
        instances.push(GpuInstance {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            entity_id_flags: [8, 0, INSTANCE_FLAG_ACTIVE, 0],
            tint_material: [1.0; 4],
        });
        let clusters: Vec<SplatClusterGpu> = (0..8u32)
            .map(|i| {
                let flags = if i >= 6 { CLUSTER_FLAG_DYNAMIC } else { 0 };
                SplatClusterGpu {
                    aabb_min: [i as f32 * 3.0, 0.0, 0.0],
                    max_scale: 0.1,
                    aabb_max: [i as f32 * 3.0 + 1.0, 1.0, 1.0],
                    instance_idx: i,
                    first_splat: i * 32,
                    count_opacity_flags: SplatClusterGpu::pack_meta(32, 255, flags),
                    lod_error_packed: engine_gpu::splat_pool::LOD_ERROR_PACKED_LEAF_ROOT,
                    lod_budget: 32.0,
                    parent_sphere: [i as f32 * 3.0 + 0.5, 0.5, 0.5, 0.9],
                }
            })
            .collect();

        let mut inst_vers = vec![0u64; 8];
        let r0 = sys.prepare_bvh(
            &gpu.device, &gpu.queue, &clusters, &instances, 1, 1, 1, 1, &inst_vers, 0,
            1.0, 0.25, 0, 256, false, 0.0,
        );
        assert!(r0.static_topology_changed);

        // Only the NO_GI skinned character (idx 6) breathes -> shadow caster changed, GI dynamic caster did NOT!
        inst_vers[6] = 2;
        let r1 = sys.prepare_bvh(
            &gpu.device, &gpu.queue, &clusters, &instances, 1, 1, 2, 2, &inst_vers, 0,
            1.0, 0.25, 0, 256, false, 0.0,
        );
        assert!(r1.need_subcluster_build);
        assert!(!r1.static_topology_changed);
        assert!(r1.shadow_casters_changed, "character casts direct shadows");
        assert!(!r1.gi_dynamic_casters_changed, "NO_GI character breathing must NOT wake GI");
        assert_eq!(sys.subcluster_dispatch_count, 1, "only dirty character cluster should refit");

        // Now the moving door (idx 7) moves -> GI dynamic caster changed, still NOT static_topology_changed!
        inst_vers[7] = 3;
        let r2 = sys.prepare_bvh(
            &gpu.device, &gpu.queue, &clusters, &instances, 1, 1, 3, 3, &inst_vers, 0,
            1.0, 0.25, 0, 256, false, 0.0,
        );
        assert!(r2.need_subcluster_build);
        assert!(!r2.static_topology_changed);
        assert!(r2.shadow_casters_changed);
        assert!(r2.gi_dynamic_casters_changed);
        assert_eq!(sys.subcluster_dispatch_count, 1, "only dirty door cluster should refit");
    }

    #[test]
    fn adjugate_ray_gaussian_exact_on_zero_thickness_2d_disk() {
        // Zero-thickness flat 2D disk in XY plane at z = 5.0 (sigma_z = 0 => det(Sigma) == 0!)
        // Semi-axes a = 2.0 along X, b = 1.0 along Y -> cov = diag(4.0, 1.0, 0.0)
        let mu = Vec3::new(0.0, 0.0, 5.0);
        let cov0 = Vec3::new(4.0, 0.0, 0.0);
        let cov1 = Vec3::new(1.0, 0.0, 0.0);

        // Angled ray hitting (x = 1.0, y = 0.5, z = 5.0) -> exact M^2 = 1^2/4 + 0.5^2/1 = 0.5
        let hit_pt = Vec3::new(1.0, 0.5, 5.0);
        let ro = Vec3::new(-1.0, -0.5, 1.0);
        let rd = (hit_pt - ro).normalize();
        let expected_t = (hit_pt - ro).length();

        let (t, alpha) =
            intersect_gaussian_adjugate_cpu(ro, rd, mu, cov0, cov1, 1.0, 1.0, false).unwrap();
        assert!((t - expected_t).abs() < 1e-4, "t={t}, expected={expected_t}");
        let expected_alpha = (-0.5f32 * 0.5).exp();
        assert!(
            (alpha - expected_alpha).abs() < 1e-4,
            "alpha={alpha}, expected={expected_alpha}"
        );

        // Exact HardDisc cutoff test at M^2 = 2.6 (outside) vs M^2 = 2.0 (inside)
        let outside = intersect_gaussian_adjugate_cpu(
            Vec3::new(3.5, 0.0, 0.0),
            Vec3::Z,
            mu,
            cov0,
            cov1,
            0.9,
            1.0,
            true,
        );
        assert!(outside.is_none());
        let inside = intersect_gaussian_adjugate_cpu(
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::Z,
            mu,
            cov0,
            cov1,
            0.9,
            1.0,
            true,
        );
        assert!((inside.unwrap().1 - 0.9).abs() < 1e-5);
    }

    #[test]
    fn adjugate_ray_gaussian_matches_inverse_covariance_on_rotated_3d_ellipsoid() {
        let rot = Mat3::from_rotation_y(0.7) * Mat3::from_rotation_x(-0.4);
        let scales = Vec3::new(0.8, 0.3, 1.5);
        let s2 = Mat3::from_diagonal(scales * scales);
        let sigma = rot * s2 * rot.transpose();
        let inv_sigma = sigma.inverse();

        let mu = Vec3::new(1.2, -0.5, 4.0);
        let ro = Vec3::new(0.9, -0.3, 0.0);
        let rd = Vec3::new(0.1, -0.05, 1.0).normalize();

        let denom_ref = rd.dot(inv_sigma * rd);
        let t_ref = (mu - ro).dot(inv_sigma * rd) / denom_ref;
        let v_ref = (ro + rd * t_ref) - mu;
        let m2_ref = v_ref.dot(inv_sigma * v_ref);
        let alpha_ref = 0.85 * (-0.5 * m2_ref).exp();

        let cov0 = Vec3::new(sigma.x_axis.x, sigma.x_axis.y, sigma.x_axis.z);
        let cov1 = Vec3::new(sigma.y_axis.y, sigma.y_axis.z, sigma.z_axis.z);
        let (t, alpha) =
            intersect_gaussian_adjugate_cpu(ro, rd, mu, cov0, cov1, 0.85, 1.0, false).unwrap();
        assert!((t - t_ref).abs() < 1e-4, "t={t} vs {t_ref}");
        assert!((alpha - alpha_ref).abs() < 1e-4, "alpha={alpha} vs {alpha_ref}");
    }

    #[test]
    fn sah_tlas_encloses_all_active_clusters_and_skips_inactive_or_subdivided() {
        let mut instances = vec![
            GpuInstance {
                model: Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)).to_cols_array_2d(),
                entity_id_flags: [1, 0, INSTANCE_FLAG_ACTIVE, 0],
                tint_material: [1.0; 4],
            },
            GpuInstance {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                entity_id_flags: [2, 0, 0, 0], // inactive
                tint_material: [1.0; 4],
            },
        ];
        // Add a non-uniform scaled active instance
        instances.push(GpuInstance {
            model: Mat4::from_scale_rotation_translation(
                Vec3::new(2.0, 0.5, 3.0),
                glam::Quat::from_rotation_y(0.5),
                Vec3::new(-5.0, 2.0, 1.0),
            )
            .to_cols_array_2d(),
            entity_id_flags: [3, 0, INSTANCE_FLAG_ACTIVE, 0],
            tint_material: [1.0; 4],
        });

        let mut clusters = Vec::new();
        for i in 0..64u32 {
            let x = (i % 8) as f32 - 4.0;
            let z = (i / 8) as f32 - 4.0;
            let inst_idx = if i == 10 {
                1 // inactive
            } else if i % 3 == 0 {
                2
            } else {
                0
            };
            let flags = if i == 20 { CLUSTER_FLAG_SUBDIVIDED } else { 0 };
            clusters.push(SplatClusterGpu {
                aabb_min: [x - 0.5, -0.5, z - 0.5],
                max_scale: 0.1,
                aabb_max: [x + 0.5, 0.5, z + 0.5],
                instance_idx: inst_idx,
                first_splat: i * 256,
                count_opacity_flags: SplatClusterGpu::pack_meta(256, 255, flags),
                lod_error_packed: engine_gpu::splat_pool::LOD_ERROR_PACKED_LEAF_ROOT,
                lod_budget: 256.0,
                parent_sphere: [0.0, 0.0, 0.0, 0.9],
            });
        }

        let nodes = build_cluster_tlas_sah(&clusters, &instances, 1.0);
        assert!(!nodes.is_empty());

        // Verify leaf count == 62 (64 - 1 inactive - 1 subdivided) and parent AABB enclosure
        let mut leaf_count = 0usize;
        for node in &nodes {
            if node.is_leaf() {
                leaf_count += 1;
                assert_ne!(node.left_or_cluster, 10);
                assert_ne!(node.left_or_cluster, 20);
            } else {
                let l = &nodes[node.left_or_cluster as usize];
                let r = &nodes[(node.left_or_cluster + 1) as usize];
                for k in 0..3 {
                    assert!(node.aabb_min[k] <= l.aabb_min[k] + 1e-4);
                    assert!(node.aabb_min[k] <= r.aabb_min[k] + 1e-4);
                    assert!(node.aabb_max[k] >= l.aabb_max[k] - 1e-4);
                    assert!(node.aabb_max[k] >= r.aabb_max[k] - 1e-4);
                }
            }
        }
        assert_eq!(leaf_count, 62);
    }

    #[test]
    fn option_a_spp_policy_matches_realtime_offline_and_warmup() {
        // Realtime first frame -> 4 spp
        assert_eq!(select_dir_shadow_spp(false, false, false), 4);
        // Offline single frame -> 8 spp
        assert_eq!(select_dir_shadow_spp(false, false, true), 8);
        // Temporal history valid (realtime frame 1+ or cinematics warmup frame 1+) -> 1 spp
        assert_eq!(select_dir_shadow_spp(false, true, false), 1);
        assert_eq!(select_dir_shadow_spp(false, true, true), 1);
        // Crisp mode -> always 1 spp
        assert_eq!(select_dir_shadow_spp(true, false, true), 1);
        assert_eq!(select_dir_shadow_spp(true, false, false), 1);
    }

    #[test]
    fn adaptive_flags_packing_and_hard_shadow_override() {
        // Realtime soft shadow with adaptive rays enabled (1 spp base -> 4 spp max boost)
        let f_rt = pack_dir_shadow_flags(true, true, false, false, 0, 0, false, false, true, 1, 4, false);
        assert_ne!(f_rt & (1 << 13), 0, "adaptive bit 13 must be set");
        assert_eq!((f_rt >> 14) & 0xF, 4, "max_adaptive_spp must encode 4");
        assert_eq!(f_rt & (1 << 18), 0, "debug heatmap bit 18 must be off");

        // Offline burst soft shadow with adaptive tile early-out + SPP heatmap debug enabled
        let f_off = pack_dir_shadow_flags(true, false, false, false, 0, 0, false, false, true, 8, 8, true);
        assert_ne!(f_off & (1 << 13), 0);
        assert_eq!((f_off >> 14) & 0xF, 8);
        assert_ne!(f_off & (1 << 18), 0);

        // Hard shadow mode forces adaptive bit off and max_adaptive_spp == 1
        let f_hard = pack_dir_shadow_flags(true, true, false, true, 0, 0, false, false, true, 1, 4, false);
        assert_eq!(f_hard & (1 << 13), 0, "hard shadow must force adaptive off");
        assert_eq!((f_hard >> 14) & 0xF, 1, "hard shadow must clamp max spp to 1");

        // Adaptive disabled clamps max_adaptive_spp to base_spp
        let f_no_ad = pack_dir_shadow_flags(true, true, false, false, 0, 0, false, false, false, 1, 4, false);
        assert_eq!(f_no_ad & (1 << 13), 0);
        assert_eq!((f_no_ad >> 14) & 0xF, 1);
    }

    #[test]
    fn incremental_tlas_refit_matches_full_rebuild_bounds_for_dynamic_clusters() {
        let mut instances = vec![
            GpuInstance {
                model: Mat4::IDENTITY.to_cols_array_2d(),
                entity_id_flags: [1, 0, INSTANCE_FLAG_ACTIVE, 0],
                tint_material: [1.0; 4],
            },
            GpuInstance {
                model: Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)).to_cols_array_2d(),
                entity_id_flags: [2, 0, INSTANCE_FLAG_ACTIVE, 0],
                tint_material: [1.0; 4],
            },
        ];
        let mut clusters = Vec::new();
        for i in 0..32u32 {
            let is_dyn = i == 3 || i == 27;
            let flags = if is_dyn { CLUSTER_FLAG_DYNAMIC } else { 0 };
            clusters.push(SplatClusterGpu {
                aabb_min: [(i as f32) * 2.0 - 0.5, -0.5, -0.5],
                max_scale: 0.1,
                aabb_max: [(i as f32) * 2.0 + 0.5, 0.5, 0.5],
                instance_idx: if is_dyn { 1 } else { 0 },
                first_splat: i * 256,
                count_opacity_flags: SplatClusterGpu::pack_meta(256, 255, flags),
                lod_error_packed: engine_gpu::splat_pool::LOD_ERROR_PACKED_LEAF_ROOT,
                lod_budget: 256.0,
                parent_sphere: [0.0, 0.0, 0.0, 0.9],
            });
        }
        let (mut nodes, parents, c2l) =
            build_cluster_tlas_sah_with_topology(&clusters, &instances, 1.0);

        // Move dynamic instance by +15m on Y and +8m on Z
        instances[1].model = Mat4::from_translation(Vec3::new(0.0, 16.0, 8.0)).to_cols_array_2d();
        let ok = refit_cluster_tlas_bottom_up(
            &mut nodes,
            &parents,
            &c2l,
            &[3, 27],
            &clusters,
            &instances,
            1.0,
        );
        assert!(ok, "incremental refit must succeed for active dynamic clusters");

        let full = build_cluster_tlas_sah(&clusters, &instances, 1.0);
        // Root AABB of refitted tree must match full SAH rebuild root AABB identically!
        for k in 0..3 {
            assert!(
                (nodes[0].aabb_min[k] - full[0].aabb_min[k]).abs() < 1e-4,
                "root min[{k}] mismatch: {} vs {}",
                nodes[0].aabb_min[k],
                full[0].aabb_min[k]
            );
            assert!(
                (nodes[0].aabb_max[k] - full[0].aabb_max[k]).abs() < 1e-4,
                "root max[{k}] mismatch: {} vs {}",
                nodes[0].aabb_max[k],
                full[0].aabb_max[k]
            );
        }
        // Every parent in refitted tree must conservatively enclose both children
        for node in &nodes {
            if !node.is_leaf() {
                let l = &nodes[node.left_or_cluster as usize];
                let r = &nodes[(node.left_or_cluster + 1) as usize];
                for k in 0..3 {
                    assert!(node.aabb_min[k] <= l.aabb_min[k] + 1e-4);
                    assert!(node.aabb_min[k] <= r.aabb_min[k] + 1e-4);
                    assert!(node.aabb_max[k] >= l.aabb_max[k] - 1e-4);
                    assert!(node.aabb_max[k] >= r.aabb_max[k] - 1e-4);
                }
            }
        }
    }
}
