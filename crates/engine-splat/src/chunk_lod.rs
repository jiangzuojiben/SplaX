//! Boundary-Aware 256-Splat Chunk LOD Hierarchy & Moment-Matched Coarsening (M5).
//!
//! Designed for SplaX's GPU-Driven cluster architecture (`CLUSTER_SIZE = 256`) and
//! `SPXG v2` coarse-first progressive streaming:
//! 1. Sorts splats along a 3D Morton Z-order curve for tight spatial chunks.
//! 2. Scores every splat inside each 256-splat chunk by **boundary-aware importance**
//!    (`hull extremity + normal crease variance + color contrast + area`) and orders the
//!    chunk by descending importance so GPU continuous prefix LOD (`0..K`) preserves
//!    silhouettes and sharp edges first.
//! 3. Builds a bottom-up 4-way Chunk LOD hierarchy (`LOD 0 -> LOD max`) preserving top ~40%
//!    silhouette/boundary splats verbatim and merging interior splats with exact
//!    **Moment-Matched Gaussian Mixture** (`mu`, `Sigma + dp*dp^T`, energy-conserving `alpha`).

use crate::types::{
    SplatGpu, SplatPbrData, compute_bounds, morton_code_3d, pack_normal_oct12_raw_anim,
    pack_normal_raw_anim, pack_rgb_ramp, unpack_normal_anim, unpack_normal_oct12_anim,
    unpack_rgb_ramp,
};
use glam::Vec3;

/// Fixed chunk capacity matching `engine_gpu::splat_pool::CLUSTER_SIZE`.
pub const CHUNK_LOD_SIZE: usize = 256;

/// Configuration for building a boundary-aware Chunk LOD tree.
#[derive(Clone, Copy, Debug)]
pub struct ChunkLodConfig {
    /// Fanout per parent chunk (4-way merges up to 4×256 = 1,024 splats into 256).
    pub fanout: usize,
    /// Maximum number of coarsening levels above LOD 0 (e.g. 2 -> up to 16x reduction, 3 -> 64x).
    pub max_levels: u8,
    /// Stop coarsening once top-level chunk count is `<= ceil(leaf_chunks * target_coarse_ratio)`.
    pub target_coarse_ratio: f32,
    /// Fraction of each coarsened parent chunk reserved verbatim for highest-importance boundary splats.
    pub boundary_preserve_ratio: f32,
    /// Minimum leaf chunk count required before building coarser parent levels.
    pub min_chunks_for_hierarchy: usize,
    /// P0: When true, input splats encode normals as 12+12-bit octahedral (`pack_normal_oct12_raw_anim`).
    pub oct12_normals: bool,
    /// P0: Toksvig normal-variance roughness inflation factor when coarsening LODs (default `0.5`).
    pub toksvig_strength: f32,
}

impl Default for ChunkLodConfig {
    fn default() -> Self {
        Self {
            fanout: 4,
            max_levels: 2,
            target_coarse_ratio: 0.065,
            boundary_preserve_ratio: 0.40,
            min_chunks_for_hierarchy: 4,
            oct12_normals: false,
            toksvig_strength: 0.5,
        }
    }
}

/// Metadata for a single 256-splat chunk node in the coarse-to-fine LOD hierarchy.
#[derive(Clone, Copy, Debug)]
pub struct ChunkLodNode {
    /// `0` = finest full-detail leaf chunk, `1..=max_lod` = coarsened parent chunks.
    pub lod_level: u8,
    /// Index of parent chunk in `ChunkLodTree::chunks` (`u32::MAX` for coarsest root chunks).
    pub parent_chunk: u32,
    /// First child chunk index in `ChunkLodTree::chunks` (`u32::MAX` for LOD 0 leaves).
    pub first_child: u32,
    /// Number of child chunks (`0` for LOD 0 leaves).
    pub child_count: u16,
    /// Conservative local-space AABB minimum (inflated by 3-sigma splat radius & enclosing all children).
    pub aabb_min: [f32; 3],
    /// Conservative local-space AABB maximum (inflated by 3-sigma splat radius & enclosing all children).
    pub aabb_max: [f32; 3],
    /// Offset into `ChunkLodTree::splats`.
    pub splat_offset: u32,
    /// Number of splats in this chunk (`1..=256`).
    pub splat_count: u16,
    /// Number of leading high-importance boundary/silhouette splats in this chunk.
    pub boundary_count: u16,
    /// Monotonic local-space geometric+radiometric approximation error relative to LOD 0 leaves
    /// (`0.0` for LOD 0 leaves; strictly `parent.self_error > max(child.self_error)`).
    pub self_error: f32,
    /// Parent chunk's `self_error` (`f32::INFINITY` for coarsest root chunks).
    pub parent_error: f32,
    /// Parent chunk's conservative bounding sphere `[cx, cy, cz, radius]` for crack-free GPU Tree Cut
    /// (equals own sphere for coarsest root chunks).
    pub parent_sphere: [f32; 4],
}

/// Complete coarse-to-fine Chunk LOD tree ready for `SPXG v2` serialization or progressive GPU upload.
#[derive(Clone, Debug)]
pub struct ChunkLodTree {
    /// All chunks ordered **coarse-to-fine**:
    /// - `[0..coarse_chunk_count]`: coarsest root LOD (`lod_level == max_lod`)
    /// - `[leaf_chunk_start..leaf_chunk_start + leaf_chunk_count]`: finest `LOD 0` leaves
    pub chunks: Vec<ChunkLodNode>,
    /// All splats concatenated in exact `chunks` order (`[0..coarse_splat_count]` is the coarse root).
    pub splats: Vec<SplatGpu>,
    /// P0: Optional per-splat continuous PBR sideband words in exact `chunks` order (empty when absent,
    /// otherwise `pbr_packed.len() == splats.len()`, with Toksvig roughness inflation on coarsened LODs).
    pub pbr_packed: Vec<u32>,
    /// Original input splat indices for every LOD 0 leaf splat in exact leaf order (length == `leaf_splat_count`).
    pub leaf_source_indices: Vec<u32>,
    pub max_lod: u8,
    pub coarse_chunk_count: u32,
    pub coarse_splat_count: u32,
    pub leaf_chunk_start: u32,
    pub leaf_chunk_count: u32,
    pub leaf_splat_count: u32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Compute conservative per-axis 3-sigma AABB for a chunk of splats.
/// Uses exact per-axis Gaussian ellipsoid support radii (`3 * sqrt(cov_ii)`) instead of
/// isotropic `3 * sqrt(trace)`, eliminating up to `sqrt(3)` AABB bloat on flat 2DGS surfels.
pub fn compute_chunk_aabb_3sigma(splats: &[SplatGpu]) -> ([f32; 3], [f32; 3]) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for s in splats {
        let p = [s.pos_density[0], s.pos_density[1], s.pos_density[2]];
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            continue;
        }
        let inflate = [
            (3.0 * s.cov0_color[0].max(0.0).sqrt()).max(1e-3),
            (3.0 * s.cov1_kind[0].max(0.0).sqrt()).max(1e-3),
            (3.0 * s.cov1_kind[2].max(0.0).sqrt()).max(1e-3),
        ];
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k] - inflate[k]);
            bmax[k] = bmax[k].max(p[k] + inflate[k]);
        }
    }
    if !bmin[0].is_finite() {
        ([0.0; 3], [0.0; 3])
    } else {
        (bmin, bmax)
    }
}

/// Partition `splats` top-down along the longest weighted world axis (`extent * axis_scale`)
/// into `max_leaf`-aligned spatially disjoint leaf chunks in DFS order.
///
/// Returns `(order, ranges)` where:
/// - `order` is an exact permutation of `0..splats.len() as u32`;
/// - `ranges` has `ceil(splats.len() / max_leaf)` contiguous `(lo, hi)` slices of `order`,
///   each with `1 <= hi - lo <= max_leaf` (and every non-final slice has exact length `max_leaf`).
///
/// Using `max_leaf`-aligned median cuts (`left_chunks = num_chunks / 2; mid = left_chunks * max_leaf`)
/// achieves the full spatial-disjointness of KD-split while keeping cluster count minimal (`ceil(N/256)`)
/// and keeping DFS sibling leaves contiguous for 4-way bottom-up LOD coarsening.
pub fn kd_split_indices_by_axis(
    splats: &[SplatGpu],
    axis_scale: Vec3,
    max_leaf: usize,
) -> (Vec<u32>, Vec<(usize, usize)>) {
    let n = splats.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let leaf_cap = max_leaf.max(1);
    let safe_scale = Vec3::new(
        if axis_scale.x.is_finite() && axis_scale.x > 1e-6 { axis_scale.x } else { 1.0 },
        if axis_scale.y.is_finite() && axis_scale.y > 1e-6 { axis_scale.y } else { 1.0 },
        if axis_scale.z.is_finite() && axis_scale.z > 1e-6 { axis_scale.z } else { 1.0 },
    );

    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n.div_ceil(leaf_cap));
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
    stack.push((0, n));

    while let Some((lo, hi)) = stack.pop() {
        let len = hi - lo;
        if len <= leaf_cap {
            ranges.push((lo, hi));
            continue;
        }
        let slice = &mut order[lo..hi];
        let mut pmin = Vec3::splat(f32::INFINITY);
        let mut pmax = Vec3::splat(f32::NEG_INFINITY);
        for &idx in slice.iter() {
            let s = &splats[idx as usize];
            let p = Vec3::new(s.pos_density[0], s.pos_density[1], s.pos_density[2]);
            if p.is_finite() {
                pmin = pmin.min(p);
                pmax = pmax.max(p);
            }
        }
        let wext = if pmin.x.is_finite() {
            (pmax - pmin) * safe_scale
        } else {
            Vec3::X
        };
        let axis = if wext.x >= wext.y && wext.x >= wext.z {
            0usize
        } else if wext.y >= wext.z {
            1usize
        } else {
            2usize
        };
        let num_chunks = len.div_ceil(leaf_cap);
        let left_chunks = (num_chunks / 2).max(1);
        let mid = (left_chunks * leaf_cap).min(len - 1);
        slice.select_nth_unstable_by(mid, |&a, &b| {
            let va = splats[a as usize].pos_density[axis];
            let vb = splats[b as usize].pos_density[axis];
            let fa = if va.is_finite() { va } else { 0.0 };
            let fb = if vb.is_finite() { vb } else { 0.0 };
            fa.total_cmp(&fb).then_with(|| a.cmp(&b))
        });
        // Push right first so left pops first (spatially contiguous DFS leaf ordering).
        stack.push((lo + mid, hi));
        stack.push((lo, lo + mid));
    }
    (order, ranges)
}

#[inline]
fn union_aabb(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    (
        [
            a_min[0].min(b_min[0]),
            a_min[1].min(b_min[1]),
            a_min[2].min(b_min[2]),
        ],
        [
            a_max[0].max(b_max[0]),
            a_max[1].max(b_max[1]),
            a_max[2].max(b_max[2]),
        ],
    )
}

/// Compute per-splat boundary-aware importance in `[0, 1]` and sort the chunk in-place by
/// descending importance (deterministic tie-break on original index).
///
/// Returns `(ordered_scores, boundary_count)` where `ordered_scores[i]` corresponds to `chunk[i]`
/// after sorting.
pub fn sort_chunk_by_boundary_importance(chunk: &mut [SplatGpu]) -> (Vec<f32>, u16) {
    let n = chunk.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    if n == 1 {
        return (vec![1.0], 1);
    }

    let mut pos_sum = Vec3::ZERO;
    let mut nrm_sum = Vec3::ZERO;
    let mut rgb_sum = Vec3::ZERO;
    let mut pmin = Vec3::splat(f32::INFINITY);
    let mut pmax = Vec3::splat(f32::NEG_INFINITY);
    let mut max_area = 1e-6f32;

    let mut areas = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    let mut rgbs = Vec::with_capacity(n);

    for s in chunk.iter() {
        let p = s.position();
        let pf = if p.is_finite() { p } else { Vec3::ZERO };
        pos_sum += pf;
        pmin = pmin.min(pf);
        pmax = pmax.max(pf);

        let (nrm, _) = unpack_normal_anim(s.anim_extra[3]);
        let nf = if nrm.is_finite() && nrm.length_squared() > 1e-6 {
            nrm.normalize()
        } else {
            Vec3::Y
        };
        nrm_sum += nf;
        normals.push(nf);

        let (rgb_u8, _) = unpack_rgb_ramp(s.cov0_color[3]);
        let cf = Vec3::new(
            rgb_u8[0] as f32 / 255.0,
            rgb_u8[1] as f32 / 255.0,
            rgb_u8[2] as f32 / 255.0,
        );
        rgb_sum += cf;
        rgbs.push(cf);

        let trace = (s.cov0_color[0] + s.cov1_kind[0] + s.cov1_kind[2]).max(0.0);
        let area = trace.sqrt() * s.pos_density[3].clamp(0.0, 1.0);
        max_area = max_area.max(area);
        areas.push(area);
    }

    let inv_n = 1.0 / (n as f32);
    let centroid = pos_sum * inv_n;
    let mean_nrm = if nrm_sum.length_squared() > 1e-6 {
        nrm_sum.normalize()
    } else {
        Vec3::Y
    };
    let mean_rgb = rgb_sum * inv_n;
    let half_ext = ((pmax - pmin) * 0.5).max(Vec3::splat(1e-5));
    let inv_half = Vec3::new(1.0 / half_ext.x, 1.0 / half_ext.y, 1.0 / half_ext.z);
    let box_center = (pmin + pmax) * 0.5;

    let mut max_radial = 1e-5f32;
    let mut radials = Vec::with_capacity(n);
    for s in chunk.iter() {
        let p = s.position();
        let pf = if p.is_finite() { p } else { centroid };
        let r = (pf - centroid).length();
        max_radial = max_radial.max(r);
        radials.push(r);
    }

    // Also identify directional hull extremes along 14 fixed directions (6 cardinal + 8 diagonal)
    // so outer silhouette vertices are guaranteed maximum hull score!
    const DIRS: [Vec3; 14] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(0.57735, 0.57735, 0.57735),
        Vec3::new(-0.57735, 0.57735, 0.57735),
        Vec3::new(0.57735, -0.57735, 0.57735),
        Vec3::new(-0.57735, -0.57735, 0.57735),
        Vec3::new(0.57735, 0.57735, -0.57735),
        Vec3::new(-0.57735, 0.57735, -0.57735),
        Vec3::new(0.57735, -0.57735, -0.57735),
        Vec3::new(-0.57735, -0.57735, -0.57735),
    ];
    let mut is_extreme = vec![false; n];
    for dir in DIRS {
        let mut best_idx = 0usize;
        let mut best_dot = f32::NEG_INFINITY;
        for (i, s) in chunk.iter().enumerate() {
            let p = s.position();
            if p.is_finite() {
                let d = p.dot(dir);
                if d > best_dot {
                    best_dot = d;
                    best_idx = i;
                }
            }
        }
        is_extreme[best_idx] = true;
    }

    let mut keyed: Vec<(f32, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let p = chunk[i].position();
        let pf = if p.is_finite() { p } else { box_center };
        // Chebyshev distance to chunk AABB faces in [0, 1]: 1.0 = sits right on outer shell!
        let norm_box = ((pf - box_center).abs() * inv_half).min(Vec3::ONE);
        let face_prox = norm_box.x.max(norm_box.y).max(norm_box.z);
        let radial_prox = (radials[i] / max_radial).clamp(0.0, 1.0);
        let hull_score = if is_extreme[i] {
            1.0
        } else {
            (0.65 * face_prox + 0.35 * radial_prox).clamp(0.0, 1.0)
        };

        let normal_score = (0.5 * (1.0 - normals[i].dot(mean_nrm).clamp(-1.0, 1.0))).clamp(0.0, 1.0);
        let color_score = ((rgbs[i] - mean_rgb).length() / 1.7320508).clamp(0.0, 1.0);
        let area_score = (areas[i] / max_area).clamp(0.0, 1.0);

        let importance =
            0.45 * hull_score + 0.30 * normal_score + 0.15 * color_score + 0.10 * area_score;
        keyed.push((importance, i));
    }

    // Sort descending by importance; deterministic ascending tie-break on original index.
    keyed.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    });

    let orig: Vec<SplatGpu> = chunk.to_vec();
    let mut scores = Vec::with_capacity(n);
    let mut boundary_count = 0usize;
    for (dst, &(score, src_idx)) in keyed.iter().enumerate() {
        chunk[dst] = orig[src_idx];
        scores.push(score);
        if score >= 0.45 {
            boundary_count += 1;
        }
    }
    let boundary_clamped = boundary_count.clamp(1, n.min(104)) as u16;
    (scores, boundary_clamped)
}

/// Variant of `sort_chunk_by_boundary_importance` that also permutes `src_indices` and optional `pbr` in lockstep.
pub fn sort_chunk_by_boundary_importance_indexed(
    chunk: &mut [SplatGpu],
    src_indices: &mut [u32],
    mut pbr: Option<&mut [u32]>,
    oct12_normals: bool,
) -> (Vec<f32>, u16) {
    let n = chunk.len();
    if n <= 1 {
        return (vec![1.0; n], n as u16);
    }
    let orig: Vec<SplatGpu> = chunk.to_vec();
    let orig_idx: Vec<u32> = src_indices.to_vec();
    let orig_pbr: Option<Vec<u32>> = pbr.as_deref().map(|s| s.to_vec());
    let mut pos_sum = Vec3::ZERO;
    let mut nrm_sum = Vec3::ZERO;
    let mut rgb_sum = Vec3::ZERO;
    let mut pmin = Vec3::splat(f32::INFINITY);
    let mut pmax = Vec3::splat(f32::NEG_INFINITY);
    let mut normals = Vec::with_capacity(n);
    let mut rgbs = Vec::with_capacity(n);
    let mut areas = Vec::with_capacity(n);
    let mut max_area = 1e-6f32;
    for s in chunk.iter() {
        let p = s.position();
        let pf = if p.is_finite() { p } else { Vec3::ZERO };
        pos_sum += pf;
        pmin = pmin.min(pf);
        pmax = pmax.max(pf);
        let (nrm, _) = if oct12_normals {
            unpack_normal_oct12_anim(s.anim_extra[3])
        } else {
            unpack_normal_anim(s.anim_extra[3])
        };
        let nf = if nrm.is_finite() && nrm.length_squared() > 1e-6 { nrm.normalize() } else { Vec3::Y };
        nrm_sum += nf;
        normals.push(nf);
        let (rgb_u8, _) = unpack_rgb_ramp(s.cov0_color[3]);
        let cf = Vec3::new(rgb_u8[0] as f32 / 255.0, rgb_u8[1] as f32 / 255.0, rgb_u8[2] as f32 / 255.0);
        rgb_sum += cf;
        rgbs.push(cf);
        let trace = (s.cov0_color[0] + s.cov1_kind[0] + s.cov1_kind[2]).max(0.0);
        let area = trace.sqrt() * s.pos_density[3].clamp(0.0, 1.0);
        max_area = max_area.max(area);
        areas.push(area);
    }
    let inv_n = 1.0 / (n as f32);
    let centroid = pos_sum * inv_n;
    let mean_nrm = if nrm_sum.length_squared() > 1e-6 { nrm_sum.normalize() } else { Vec3::Y };
    let mean_rgb = rgb_sum * inv_n;
    let half_ext = ((pmax - pmin) * 0.5).max(Vec3::splat(1e-5));
    let inv_half = Vec3::new(1.0 / half_ext.x, 1.0 / half_ext.y, 1.0 / half_ext.z);
    let box_center = (pmin + pmax) * 0.5;
    let mut max_radial = 1e-5f32;
    let mut radials = Vec::with_capacity(n);
    for s in chunk.iter() {
        let p = s.position();
        let pf = if p.is_finite() { p } else { centroid };
        let r = (pf - centroid).length();
        max_radial = max_radial.max(r);
        radials.push(r);
    }
    const DIRS: [Vec3; 14] = [
        Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z,
        Vec3::new(0.57735, 0.57735, 0.57735), Vec3::new(-0.57735, 0.57735, 0.57735),
        Vec3::new(0.57735, -0.57735, 0.57735), Vec3::new(-0.57735, -0.57735, 0.57735),
        Vec3::new(0.57735, 0.57735, -0.57735), Vec3::new(-0.57735, 0.57735, -0.57735),
        Vec3::new(0.57735, -0.57735, -0.57735), Vec3::new(-0.57735, -0.57735, -0.57735),
    ];
    let mut is_extreme = vec![false; n];
    for dir in DIRS {
        let mut best_idx = 0usize;
        let mut best_dot = f32::NEG_INFINITY;
        for (i, s) in chunk.iter().enumerate() {
            let p = s.position();
            if p.is_finite() {
                let d = p.dot(dir);
                if d > best_dot {
                    best_dot = d;
                    best_idx = i;
                }
            }
        }
        is_extreme[best_idx] = true;
    }
    let mut keyed: Vec<(f32, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let p = chunk[i].position();
        let pf = if p.is_finite() { p } else { box_center };
        let norm_box = ((pf - box_center).abs() * inv_half).min(Vec3::ONE);
        let face_prox = norm_box.x.max(norm_box.y).max(norm_box.z);
        let radial_prox = (radials[i] / max_radial).clamp(0.0, 1.0);
        let hull_score = if is_extreme[i] { 1.0 } else { (0.65 * face_prox + 0.35 * radial_prox).clamp(0.0, 1.0) };
        let normal_score = (0.5 * (1.0 - normals[i].dot(mean_nrm).clamp(-1.0, 1.0))).clamp(0.0, 1.0);
        let color_score = ((rgbs[i] - mean_rgb).length() / 1.7320508).clamp(0.0, 1.0);
        let area_score = (areas[i] / max_area).clamp(0.0, 1.0);
        let importance = 0.45 * hull_score + 0.30 * normal_score + 0.15 * color_score + 0.10 * area_score;
        keyed.push((importance, i));
    }
    keyed.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut scores = Vec::with_capacity(n);
    let mut boundary_count = 0usize;
    for (dst, &(score, src_i)) in keyed.iter().enumerate() {
        chunk[dst] = orig[src_i];
        if dst < src_indices.len() && src_i < orig_idx.len() {
            src_indices[dst] = orig_idx[src_i];
        }
        if let (Some(dst_pbr), Some(src_pbr)) = (pbr.as_deref_mut(), orig_pbr.as_deref()) {
            if dst < dst_pbr.len() && src_i < src_pbr.len() {
                dst_pbr[dst] = src_pbr[src_i];
            }
        }
        scores.push(score);
        if score >= 0.45 {
            boundary_count += 1;
        }
    }
    (scores, boundary_count.clamp(1, n.min(104)) as u16)
}

/// Moment-Matched Gaussian Mixture Merge of a small cluster of splats into 1 representative splat.
///
/// Conserves first & second spatial moments (`mu`, `Sigma = sum w_i (Sigma_i + dp_i dp_i^T) / W`),
/// total opacity (`alpha = 1 - prod(1 - alpha_i)`), weighted RGB albedo, and weighted surface normal.
pub fn moment_match_merge(group: &[SplatGpu]) -> SplatGpu {
    moment_match_merge_with_pbr(group, None, false, 0.5).0
}

/// P0: Extended Moment-Matched Gaussian Mixture Merge supporting `oct12_normals` and
/// Toksvig normal-variance roughness inflation over continuous per-splat PBR sideband words.
pub fn moment_match_merge_with_pbr(
    group: &[SplatGpu],
    pbr_group: Option<&[u32]>,
    oct12_normals: bool,
    toksvig_strength: f32,
) -> (SplatGpu, u32) {
    debug_assert!(!group.is_empty());
    if group.len() == 1 {
        let pbr_w = pbr_group.and_then(|p| p.first().copied()).unwrap_or(0);
        return (group[0], pbr_w);
    }

    let mut w_sum = 0.0f64;
    let mut mu = [0.0f64; 3];
    let mut rgb_acc = [0.0f64; 3];
    let mut nrm_acc = [0.0f64; 3];
    let mut transmittance = 1.0f64;

    let mut pbr_w_sum = 0.0f64;
    let mut rough_sq_acc = 0.0f64;
    let mut metal_acc = 0.0f64;
    let mut ao_acc = 0.0f64;

    let mut dom_idx = 0usize;
    let mut dom_w = -1.0f64;

    let mut weights = Vec::with_capacity(group.len());
    for (i, s) in group.iter().enumerate() {
        let op = (s.pos_density[3] as f64).clamp(0.0, 1.0);
        let trace = ((s.cov0_color[0] + s.cov1_kind[0] + s.cov1_kind[2]) as f64).max(1e-8);
        let w = (op * trace.sqrt()).max(1e-7);
        weights.push(w);
        w_sum += w;

        if w > dom_w {
            dom_w = w;
            dom_idx = i;
        }

        let p = s.position();
        if p.is_finite() {
            mu[0] += w * p.x as f64;
            mu[1] += w * p.y as f64;
            mu[2] += w * p.z as f64;
        }

        let (rgb, _) = unpack_rgb_ramp(s.cov0_color[3]);
        rgb_acc[0] += w * rgb[0] as f64;
        rgb_acc[1] += w * rgb[1] as f64;
        rgb_acc[2] += w * rgb[2] as f64;

        let (nrm, _) = if oct12_normals {
            unpack_normal_oct12_anim(s.anim_extra[3])
        } else {
            unpack_normal_anim(s.anim_extra[3])
        };
        if nrm.is_finite() {
            nrm_acc[0] += w * nrm.x as f64;
            nrm_acc[1] += w * nrm.y as f64;
            nrm_acc[2] += w * nrm.z as f64;
        }

        if let Some(pbr_slice) = pbr_group {
            if let Some(&pw) = pbr_slice.get(i) {
                let (r, m, a, valid, _) = SplatPbrData::unpack(pw);
                if valid {
                    rough_sq_acc += w * (r as f64) * (r as f64);
                    metal_acc += w * (m as f64);
                    ao_acc += w * (a as f64);
                    pbr_w_sum += w;
                }
            }
        }

        transmittance *= (1.0 - op).clamp(0.0, 1.0);
    }

    let inv_w = if w_sum > 1e-12 { 1.0 / w_sum } else { 1.0 };
    mu[0] *= inv_w;
    mu[1] *= inv_w;
    mu[2] *= inv_w;

    // Law of total variance: Sigma = (1/W) * sum_i w_i * (Sigma_i + (p_i - mu)(p_i - mu)^T)
    let mut c00 = 0.0f64;
    let mut c01 = 0.0f64;
    let mut c02 = 0.0f64;
    let mut c11 = 0.0f64;
    let mut c12 = 0.0f64;
    let mut c22 = 0.0f64;

    for (i, s) in group.iter().enumerate() {
        let w = weights[i];
        let p = s.position();
        let dx = if p.x.is_finite() { p.x as f64 - mu[0] } else { 0.0 };
        let dy = if p.y.is_finite() { p.y as f64 - mu[1] } else { 0.0 };
        let dz = if p.z.is_finite() { p.z as f64 - mu[2] } else { 0.0 };
        let cov = s.cov3d();
        c00 += w * ((cov[0] as f64).max(1e-8) + dx * dx);
        c01 += w * (cov[1] as f64 + dx * dy);
        c02 += w * (cov[2] as f64 + dx * dz);
        c11 += w * ((cov[3] as f64).max(1e-8) + dy * dy);
        c12 += w * (cov[4] as f64 + dy * dz);
        c22 += w * ((cov[5] as f64).max(1e-8) + dz * dz);
    }

    c00 = (c00 * inv_w).max(1e-7);
    c01 *= inv_w;
    c02 *= inv_w;
    c11 = (c11 * inv_w).max(1e-7);
    c12 *= inv_w;
    c22 = (c22 * inv_w).max(1e-7);

    // Slight diagonal regularization guarantees strict positive-definiteness even under float32 rounding.
    let reg = 1e-7 * (c00 + c11 + c22).max(1.0);
    c00 += reg;
    c11 += reg;
    c22 += reg;

    let dom = group[dom_idx];
    let (_, dom_ramp) = unpack_rgb_ramp(dom.cov0_color[3]);
    let merged_rgb = [
        (rgb_acc[0] * inv_w).round().clamp(0.0, 255.0) as u8,
        (rgb_acc[1] * inv_w).round().clamp(0.0, 255.0) as u8,
        (rgb_acc[2] * inv_w).round().clamp(0.0, 255.0) as u8,
    ];
    let merged_op = (1.0 - transmittance).clamp(0.02, 1.0) as f32;

    let mean_n_vec = Vec3::new(
        (nrm_acc[0] * inv_w) as f32,
        (nrm_acc[1] * inv_w) as f32,
        (nrm_acc[2] * inv_w) as f32,
    );
    let mean_normal_len = mean_n_vec.length().clamp(0.05, 1.0);
    let anim_w = if dom.is_volumetric_media() {
        dom.anim_extra[3]
    } else {
        let (_, dom_anim) = if oct12_normals {
            unpack_normal_oct12_anim(dom.anim_extra[3])
        } else {
            unpack_normal_anim(dom.anim_extra[3])
        };
        let n_unit = if mean_n_vec.length_squared() > 1e-6 {
            mean_n_vec.normalize()
        } else {
            Vec3::Y
        };
        if oct12_normals {
            pack_normal_oct12_raw_anim(n_unit, dom_anim)
        } else {
            pack_normal_raw_anim(n_unit, dom_anim)
        }
    };

    let merged_pbr = if pbr_w_sum > 1e-12 {
        let inv_pw = 1.0 / pbr_w_sum;
        let avg_rough = (rough_sq_acc * inv_pw).clamp(0.04 * 0.04, 1.0).sqrt() as f32;
        let toksvig_r = SplatPbrData::toksvig_roughness(avg_rough, mean_normal_len, toksvig_strength);
        let avg_metal = (metal_acc * inv_pw).clamp(0.0, 1.0) as f32;
        let avg_ao = (ao_acc * inv_pw).clamp(0.0, 1.0) as f32;
        SplatPbrData::pack(toksvig_r, avg_metal, avg_ao, mean_normal_len)
    } else {
        0
    };

    (
        SplatGpu {
            pos_density: [mu[0] as f32, mu[1] as f32, mu[2] as f32, merged_op],
            cov0_color: [
                c00 as f32,
                c01 as f32,
                c02 as f32,
                pack_rgb_ramp(merged_rgb, dom_ramp),
            ],
            cov1_kind: [c11 as f32, c12 as f32, c22 as f32, dom.cov1_kind[3]],
            anim_extra: [
                dom.anim_extra[0],
                dom.anim_extra[1],
                dom.anim_extra[2],
                anim_w,
            ],
        },
        merged_pbr,
    )
}

/// Coarsen a group of up to `fanout` boundary-ordered child chunks into a single `<= target_splats`
/// parent chunk, preserving outer silhouette/boundary splats verbatim and moment-matching interior splats.
/// Returns `(splats, pbr_packed, scores, boundary_count, merge_error)`.
fn coarsen_child_chunks(
    children: &[(&[SplatGpu], &[u32], &[f32])],
    preserve_ratio: f32,
    has_pbr: bool,
    oct12_normals: bool,
    toksvig_strength: f32,
    target_splats: usize,
) -> (Vec<SplatGpu>, Vec<u32>, Vec<f32>, u16, f32) {
    let total_in: usize = children.iter().map(|(s, _, _)| s.len()).sum();
    if total_in == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), 0, 0.0);
    }
    let target_len = target_splats.clamp(32, CHUNK_LOD_SIZE);
    if total_in <= target_len {
        let mut combined = Vec::with_capacity(total_in);
        let mut combined_pbr = Vec::with_capacity(if has_pbr { total_in } else { 0 });
        for &(s, pbr, _) in children {
            combined.extend_from_slice(s);
            if has_pbr {
                combined_pbr.extend_from_slice(pbr);
            }
        }
        let mut dummy_idx = Vec::new();
        let (scores, bcnt) = sort_chunk_by_boundary_importance_indexed(
            &mut combined,
            &mut dummy_idx,
            if has_pbr { Some(combined_pbr.as_mut_slice()) } else { None },
            oct12_normals,
        );
        return (combined, combined_pbr, scores, bcnt, 1e-4);
    }

    let min_side = 8usize.min(target_len / 2);
    let preserve_budget = ((target_len as f32) * preserve_ratio.clamp(0.15, 0.70)).round() as usize;
    let preserve_budget = preserve_budget.clamp(min_side, target_len.saturating_sub(min_side));
    let merge_budget = target_len - preserve_budget;

    // Gather all child splats with their local boundary importance score.
    let mut ranked: Vec<(f32, usize, SplatGpu, u32)> = Vec::with_capacity(total_in);
    let mut seq = 0usize;
    for &(splats, pbr, scores) in children {
        for (i, &s) in splats.iter().enumerate() {
            let sc = scores.get(i).copied().unwrap_or(0.5);
            let pw = if has_pbr { pbr.get(i).copied().unwrap_or(0) } else { 0 };
            ranked.push((sc, seq, s, pw));
            seq += 1;
        }
    }
    // Sort descending by importance to pick the top boundary splats verbatim.
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut out = Vec::with_capacity(target_len);
    let mut out_pbr = Vec::with_capacity(if has_pbr { target_len } else { 0 });
    for item in ranked.iter().take(preserve_budget) {
        out.push(item.2);
        if has_pbr {
            out_pbr.push(item.3);
        }
    }

    // Remaining interior splats -> spatial Morton sort within parent AABB -> moment-matched merge!
    let mut interior: Vec<(SplatGpu, u32)> = ranked
        .into_iter()
        .skip(preserve_budget)
        .map(|(_, _, s, pw)| (s, pw))
        .collect();
    if interior.len() <= merge_budget {
        for (s, pw) in interior {
            out.push(s);
            if has_pbr {
                out_pbr.push(pw);
            }
        }
    } else {
        // Local 3D Morton sort so merged micro-clusters are spatially compact!
        let int_splats: Vec<SplatGpu> = interior.iter().map(|(s, _)| *s).collect();
        let (bmin, bmax) = compute_bounds(&int_splats);
        let ext = (bmax - bmin).max(Vec3::splat(1e-5));
        let inv = Vec3::new(1023.0 / ext.x, 1023.0 / ext.y, 1023.0 / ext.z);
        let mut keyed: Vec<(u32, usize)> = interior
            .iter()
            .enumerate()
            .map(|(i, (s, _))| {
                let p = s.position();
                let qx = if p.x.is_finite() { ((p.x - bmin.x) * inv.x).clamp(0.0, 1023.0) as u32 } else { 0 };
                let qy = if p.y.is_finite() { ((p.y - bmin.y) * inv.y).clamp(0.0, 1023.0) as u32 } else { 0 };
                let qz = if p.z.is_finite() { ((p.z - bmin.z) * inv.z).clamp(0.0, 1023.0) as u32 } else { 0 };
                (morton_code_3d(qx, qy, qz), i)
            })
            .collect();
        keyed.sort_unstable_by_key(|&(code, i)| (code, i));
        let sorted_interior: Vec<(SplatGpu, u32)> = keyed.into_iter().map(|(_, i)| interior[i]).collect();
        interior = sorted_interior;
        let sorted_splats: Vec<SplatGpu> = interior.iter().map(|(s, _)| *s).collect();
        let sorted_pbr: Vec<u32> = if has_pbr {
            interior.iter().map(|(_, pw)| *pw).collect()
        } else {
            Vec::new()
        };

        let n_int = interior.len();
        let mut merge_errors = Vec::with_capacity(merge_budget);
        for b in 0..merge_budget {
            let start = (b * n_int) / merge_budget;
            let end = ((b + 1) * n_int) / merge_budget;
            if start < end {
                let slice_in = &sorted_splats[start..end];
                let pbr_slice = if has_pbr { Some(&sorted_pbr[start..end]) } else { None };
                let (mut m_splat, mut m_pbr) = moment_match_merge_with_pbr(
                    slice_in,
                    pbr_slice,
                    oct12_normals,
                    toksvig_strength,
                );
                // Morton order can jump across empty space (e.g. opposite sides of
                // a courtyard). A moment match across that gap produces a long
                // opaque streak. Allow up to 3x the RMS child radius per level,
                // otherwise keep an actual surface sample and its matching PBR.
                let trace = |s: &SplatGpu| {
                    (s.cov0_color[0] + s.cov1_kind[0] + s.cov1_kind[2]).max(0.0)
                };
                let avg_tr = slice_in.iter().map(trace).sum::<f32>() / slice_in.len() as f32;
                if trace(&m_splat) > 9.0 * avg_tr.max(1e-7) {
                    let center = m_splat.position();
                    let nearest = |i: usize| slice_in[i].position().distance_squared(center);
                    let mut best = 0;
                    for i in 1..slice_in.len() {
                        if nearest(i) < nearest(best) {
                            best = i;
                        }
                    }
                    m_splat = slice_in[best];
                    m_pbr = pbr_slice.map_or(0, |words| words[best]);
                }
                // Include all children in the error even when the merge was rejected.
                let m_pos = m_splat.position();
                let (m_rgb, _) = unpack_rgb_ramp(m_splat.cov0_color[3]);
                let m_tr = trace(&m_splat);
                let mut max_disp = 0.0f32;
                let mut max_col_d = 0.0f32;
                for s in slice_in {
                    let dp = (s.position() - m_pos).length();
                    if dp.is_finite() {
                        max_disp = max_disp.max(dp);
                    }
                    let (rgb, _) = unpack_rgb_ramp(s.cov0_color[3]);
                    let dr = (rgb[0] as f32 - m_rgb[0] as f32) / 255.0;
                    let dg = (rgb[1] as f32 - m_rgb[1] as f32) / 255.0;
                    let db = (rgb[2] as f32 - m_rgb[2] as f32) / 255.0;
                    max_col_d = max_col_d.max((dr * dr + dg * dg + db * db).sqrt());
                }
                let var_growth = (m_tr - avg_tr).max(0.0).sqrt();
                let geom_err = max_disp.max(var_growth);
                let rad_err = 0.25 * max_col_d * m_tr.sqrt().max(geom_err);
                merge_errors.push(geom_err + rad_err);
                out.push(m_splat);
                if has_pbr {
                    out_pbr.push(m_pbr);
                }
            }
        }
        let merge_err = if merge_errors.is_empty() {
            1e-4
        } else {
            merge_errors.sort_unstable_by(|a, b| a.total_cmp(b));
            // 90th percentile guards against single outlier splats while remaining conservative.
            let idx = ((merge_errors.len() * 9) / 10).min(merge_errors.len() - 1);
            merge_errors[idx].max(1e-4)
        };
        let mut dummy_idx = Vec::new();
        let (scores, bcnt) = sort_chunk_by_boundary_importance_indexed(
            &mut out,
            &mut dummy_idx,
            if has_pbr { Some(out_pbr.as_mut_slice()) } else { None },
            oct12_normals,
        );
        return (out, out_pbr, scores, bcnt, merge_err);
    }

    let mut dummy_idx = Vec::new();
    let (scores, bcnt) = sort_chunk_by_boundary_importance_indexed(
        &mut out,
        &mut dummy_idx,
        if has_pbr { Some(out_pbr.as_mut_slice()) } else { None },
        oct12_normals,
    );
    (out, out_pbr, scores, bcnt, 1e-4)
}

#[derive(Clone)]
struct TempChunk {
    splats: Vec<SplatGpu>,
    pbr_packed: Vec<u32>,
    source_indices: Vec<u32>,
    scores: Vec<f32>,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    boundary_count: u16,
    self_error: f32,
    /// Indices in the immediately finer level (`level - 1`) that are children of this chunk.
    child_start_in_finer: usize,
    child_count: usize,
}

/// Build a full coarse-to-fine boundary-aware Chunk LOD tree from a slice of splats.
pub fn build_boundary_aware_chunk_lod(
    splats: &[SplatGpu],
    config: ChunkLodConfig,
) -> ChunkLodTree {
    build_boundary_aware_chunk_lod_with_pbr(splats.to_vec(), None, config)
}

/// Build a full coarse-to-fine boundary-aware Chunk LOD tree taking ownership of `splats`
/// (avoids an extra full-scene clone on 4M+ splat assets).
pub fn build_boundary_aware_chunk_lod_owned(
    splats: Vec<SplatGpu>,
    config: ChunkLodConfig,
) -> ChunkLodTree {
    build_boundary_aware_chunk_lod_with_pbr(splats, None, config)
}

/// P0: Build a coarse-to-fine boundary-aware Chunk LOD tree with optional continuous per-splat PBR
/// sideband words (applying Toksvig roughness inflation during moment-matched LOD coarsening).
pub fn build_boundary_aware_chunk_lod_with_pbr(
    splats: Vec<SplatGpu>,
    pbr_sideband: Option<&[u32]>,
    config: ChunkLodConfig,
) -> ChunkLodTree {
    if splats.is_empty() {
        return ChunkLodTree {
            chunks: Vec::new(),
            splats: Vec::new(),
            pbr_packed: Vec::new(),
            leaf_source_indices: Vec::new(),
            max_lod: 0,
            coarse_chunk_count: 0,
            coarse_splat_count: 0,
            leaf_chunk_start: 0,
            leaf_chunk_count: 0,
            leaf_splat_count: 0,
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        };
    }

    let has_pbr = pbr_sideband.is_some_and(|p| p.len() == splats.len());

    // 1. Top-down longest-axis median KD-split into spatially disjoint <= 256-splat leaf chunks,
    //    tracking original input indices for exact SH1-3, PBR, GStex & skin_weights permutation!
    //    Eliminates anisotropic Morton Z-curve jumps & elongated leaf bloat on thin/wide assets.
    let leaf_splat_count = splats.len() as u32;
    let (kd_order, kd_ranges) = kd_split_indices_by_axis(&splats, Vec3::ONE, CHUNK_LOD_SIZE);

    // 2. Build LOD 0 leaf chunks & boundary-sort each <= 256-splat chunk (parallel on native),
    //    preserving `CLUSTER_FLAG_BOUNDARY_ORDERED` prefix silhouette ordering.
    let raw_leaf_slices: Vec<(Vec<SplatGpu>, Vec<u32>, Vec<u32>)> = kd_ranges
        .into_iter()
        .map(|(lo, hi)| {
            let len = hi - lo;
            let mut cs = Vec::with_capacity(len);
            let mut cp = Vec::with_capacity(if has_pbr { len } else { 0 });
            let mut ci = Vec::with_capacity(len);
            for &src_idx in &kd_order[lo..hi] {
                cs.push(splats[src_idx as usize]);
                if has_pbr {
                    cp.push(pbr_sideband.unwrap()[src_idx as usize]);
                }
                ci.push(src_idx);
            }
            (cs, cp, ci)
        })
        .collect();
    drop(kd_order);
    drop(splats);

    let leaf_chunks: Vec<TempChunk> = build_leaf_chunks_parallel(raw_leaf_slices, config.oct12_normals);
    let leaf_chunk_count = leaf_chunks.len();

    // 3. Build bottom-up coarsened LOD levels (4-way moment-matched merge + silhouette preservation).
    let fanout = config.fanout.max(2);
    let target_coarse_chunks =
        ((leaf_chunk_count as f32) * config.target_coarse_ratio.clamp(0.01, 0.50)).ceil() as usize;
    let target_coarse_chunks = target_coarse_chunks.max(1);

    let mut levels: Vec<Vec<TempChunk>> = Vec::with_capacity((config.max_levels as usize) + 1);
    levels.push(leaf_chunks);

    if leaf_chunk_count >= config.min_chunks_for_hierarchy {
        let desired_root_splats =
            ((leaf_splat_count as f32) * config.target_coarse_ratio.clamp(0.01, 0.50)).ceil()
                as usize;
        for _lvl in 0..config.max_levels {
            let prev = levels.last().unwrap();
            if prev.len() <= target_coarse_chunks || prev.len() <= 1 {
                break;
            }
            let next_parent_count = prev.len().div_ceil(fanout);
            let target_parent_splats = if next_parent_count == 1 {
                desired_root_splats.clamp(32, CHUNK_LOD_SIZE)
            } else {
                CHUNK_LOD_SIZE
            };
            let next_level = coarsen_level_parallel(
                prev,
                fanout,
                config.boundary_preserve_ratio,
                has_pbr,
                config.oct12_normals,
                config.toksvig_strength,
                target_parent_splats,
            );
            if next_level.is_empty() || next_level.len() >= prev.len() {
                break;
            }
            levels.push(next_level);
        }
    }

    let max_lod = (levels.len() - 1) as u8;

    // 4. Flatten levels in COARSE-TO-FINE order (`max_lod` down to `0`) so the coarse root
    //    sits contiguously at `[0..coarse_chunk_count]` for 1-read instant first frames!
    let mut level_base_idx = vec![0usize; levels.len()];
    let mut running_chunks = 0usize;
    for lvl in (0..levels.len()).rev() {
        level_base_idx[lvl] = running_chunks;
        running_chunks += levels[lvl].len();
    }

    let total_splats: usize = levels
        .iter()
        .flat_map(|l| l.iter())
        .map(|c| c.splats.len())
        .sum();
    let mut flat_chunks = Vec::with_capacity(running_chunks);
    let mut flat_splats = Vec::with_capacity(total_splats);
    let mut flat_pbr = Vec::with_capacity(if has_pbr { total_splats } else { 0 });

    // Precompute parent index for each chunk in level `lvl` from `lvl + 1`.
    let mut parent_indices: Vec<Vec<u32>> = levels
        .iter()
        .map(|l| vec![u32::MAX; l.len()])
        .collect();
    for lvl in 1..levels.len() {
        let parent_base = level_base_idx[lvl];
        for (p_local, p_chunk) in levels[lvl].iter().enumerate() {
            let p_global = (parent_base + p_local) as u32;
            for c_local in p_chunk.child_start_in_finer..(p_chunk.child_start_in_finer + p_chunk.child_count) {
                parent_indices[lvl - 1][c_local] = p_global;
            }
        }
    }

    let mut global_min = [f32::INFINITY; 3];
    let mut global_max = [f32::NEG_INFINITY; 3];

    for lvl in (0..levels.len()).rev() {
        let child_base = if lvl > 0 { level_base_idx[lvl - 1] } else { 0 };
        for (local_idx, tc) in levels[lvl].iter().enumerate() {
            let splat_offset = flat_splats.len() as u32;
            flat_splats.extend_from_slice(&tc.splats);
            if has_pbr {
                flat_pbr.extend_from_slice(&tc.pbr_packed);
            }
            let (first_child, child_count) = if lvl > 0 && tc.child_count > 0 {
                ((child_base + tc.child_start_in_finer) as u32, tc.child_count as u16)
            } else {
                (u32::MAX, 0u16)
            };
            let (gmin, gmax) = union_aabb(global_min, global_max, tc.aabb_min, tc.aabb_max);
            global_min = gmin;
            global_max = gmax;

            flat_chunks.push(ChunkLodNode {
                lod_level: lvl as u8,
                parent_chunk: parent_indices[lvl][local_idx],
                first_child,
                child_count,
                aabb_min: tc.aabb_min,
                aabb_max: tc.aabb_max,
                splat_offset,
                splat_count: tc.splats.len() as u16,
                boundary_count: tc.boundary_count,
                self_error: tc.self_error,
                parent_error: f32::INFINITY,
                parent_sphere: aabb_to_sphere(tc.aabb_min, tc.aabb_max),
            });
        }
    }

    // Stamp exact parent_error & parent_sphere for crack-free GPU Cluster-Tree Cut.
    let parent_meta: Vec<(f32, [f32; 4])> = flat_chunks
        .iter()
        .map(|c| (c.self_error, aabb_to_sphere(c.aabb_min, c.aabb_max)))
        .collect();
    for node in &mut flat_chunks {
        if node.parent_chunk != u32::MAX {
            if let Some(&(p_err, p_sph)) = parent_meta.get(node.parent_chunk as usize) {
                node.parent_error = p_err;
                node.parent_sphere = p_sph;
            }
        }
    }

    if !global_min[0].is_finite() {
        global_min = [0.0; 3];
        global_max = [0.0; 3];
    }

    let coarse_chunk_count = levels[max_lod as usize].len() as u32;
    let coarse_splat_count: u32 = flat_chunks[..coarse_chunk_count as usize]
        .iter()
        .map(|c| c.splat_count as u32)
        .sum();
    let leaf_chunk_start = level_base_idx[0] as u32;

    let leaf_source_indices: Vec<u32> = levels[0]
        .iter()
        .flat_map(|c| c.source_indices.iter().copied())
        .collect();

    ChunkLodTree {
        chunks: flat_chunks,
        splats: flat_splats,
        pbr_packed: flat_pbr,
        leaf_source_indices,
        max_lod,
        coarse_chunk_count,
        coarse_splat_count,
        leaf_chunk_start,
        leaf_chunk_count: leaf_chunk_count as u32,
        leaf_splat_count,
        bounds_min: global_min,
        bounds_max: global_max,
    }
}

fn process_leaf_chunk(
    (mut splats, mut pbr_packed, mut source_indices): (Vec<SplatGpu>, Vec<u32>, Vec<u32>),
    oct12_normals: bool,
) -> TempChunk {
    let has_pbr = pbr_packed.len() == splats.len();
    let (scores, boundary_count) = sort_chunk_by_boundary_importance_indexed(
        &mut splats,
        &mut source_indices,
        if has_pbr { Some(pbr_packed.as_mut_slice()) } else { None },
        oct12_normals,
    );
    let (aabb_min, aabb_max) = compute_chunk_aabb_3sigma(&splats);
    TempChunk {
        splats,
        pbr_packed,
        source_indices,
        scores,
        aabb_min,
        aabb_max,
        boundary_count,
        self_error: 0.0,
        child_start_in_finer: 0,
        child_count: 0,
    }
}

#[inline]
pub fn aabb_to_sphere(aabb_min: [f32; 3], aabb_max: [f32; 3]) -> [f32; 4] {
    let cx = 0.5 * (aabb_min[0] + aabb_max[0]);
    let cy = 0.5 * (aabb_min[1] + aabb_max[1]);
    let cz = 0.5 * (aabb_min[2] + aabb_max[2]);
    let dx = (0.5 * (aabb_max[0] - aabb_min[0])).max(0.0);
    let dy = (0.5 * (aabb_max[1] - aabb_min[1])).max(0.0);
    let dz = (0.5 * (aabb_max[2] - aabb_min[2])).max(0.0);
    let r = (dx * dx + dy * dy + dz * dz).sqrt();
    [cx, cy, cz, r]
}

/// Pure-Rust reference evaluator for GPU lock-free Cluster-Tree Cut (`evaluate_tree_cut_reference`).
/// Selects node `i` iff `projected_error(parent) > err_thresh_px && projected_error(self) <= err_thresh_px`
/// (with LOD 0 leaves having `self_error == 0.0` and coarsest roots having `parent_error == INFINITY`).
/// Guarantees every leaf is covered by **exactly one** selected node (zero holes, zero double-draw).
pub fn evaluate_tree_cut_reference(
    tree: &ChunkLodTree,
    cam_pos: Vec3,
    focal_max: f32,
    near: f32,
    err_thresh_px: f32,
) -> Vec<usize> {
    let project_err = |sphere: [f32; 4], world_err: f32| -> f32 {
        if !world_err.is_finite() {
            return f32::INFINITY;
        }
        if world_err <= 0.0 {
            return 0.0;
        }
        let center = Vec3::new(sphere[0], sphere[1], sphere[2]);
        let d_min = ((center - cam_pos).length() - sphere[3]).max(near.max(1e-4));
        world_err * focal_max / d_min
    };
    let mut selected = Vec::new();
    for (idx, node) in tree.chunks.iter().enumerate() {
        let own_sph = aabb_to_sphere(node.aabb_min, node.aabb_max);
        let self_px = project_err(own_sph, node.self_error);
        let parent_px = project_err(node.parent_sphere, node.parent_error);
        if parent_px > err_thresh_px && self_px <= err_thresh_px {
            selected.push(idx);
        }
    }
    selected
}

fn build_leaf_chunks_parallel(
    raw_chunks: Vec<(Vec<SplatGpu>, Vec<u32>, Vec<u32>)>,
    oct12_normals: bool,
) -> Vec<TempChunk> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let n = raw_chunks.len();
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(8);
        if threads > 1 && n >= 32 {
            let chunk_per_thread = n.div_ceil(threads);
            let mut slots: Vec<Option<TempChunk>> = (0..n).map(|_| None).collect();
            let raw_ref = &raw_chunks;
            std::thread::scope(|s| {
                let mut offset = 0usize;
                for slice in slots.chunks_mut(chunk_per_thread) {
                    let start = offset;
                    offset += slice.len();
                    s.spawn(move || {
                        for (i, dst) in slice.iter_mut().enumerate() {
                            *dst = Some(process_leaf_chunk(raw_ref[start + i].clone(), oct12_normals));
                        }
                    });
                }
            });
            return slots.into_iter().map(|o| o.unwrap()).collect();
        }
    }
    raw_chunks
        .into_iter()
        .map(|item| process_leaf_chunk(item, oct12_normals))
        .collect()
}

fn build_parent_chunk(
    prev: &[TempChunk],
    start: usize,
    count: usize,
    preserve_ratio: f32,
    has_pbr: bool,
    oct12_normals: bool,
    toksvig_strength: f32,
    target_parent_splats: usize,
) -> TempChunk {
    let mut child_refs: Vec<(&[SplatGpu], &[u32], &[f32])> = Vec::with_capacity(count);
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut max_child_err = 0.0f32;
    for tc in &prev[start..start + count] {
        child_refs.push((tc.splats.as_slice(), tc.pbr_packed.as_slice(), tc.scores.as_slice()));
        let (u_min, u_max) = union_aabb(bmin, bmax, tc.aabb_min, tc.aabb_max);
        bmin = u_min;
        bmax = u_max;
        max_child_err = max_child_err.max(tc.self_error);
    }
    let (splats, pbr_packed, scores, boundary_count, merge_err) = coarsen_child_chunks(
        &child_refs,
        preserve_ratio,
        has_pbr,
        oct12_normals,
        toksvig_strength,
        target_parent_splats,
    );
    let (p_min, p_max) = compute_chunk_aabb_3sigma(&splats);
    // Parent AABB strictly encloses both its own 3-sigma splats AND all child AABBs!
    let (aabb_min, aabb_max) = union_aabb(bmin, bmax, p_min, p_max);
    // Enforce strict parent > max(child) monotonicity so GPU Tree Cut is always a valid partition.
    let self_error = (max_child_err * 1.15 + 1e-4).max(merge_err).max(1e-4);
    TempChunk {
        splats,
        pbr_packed,
        source_indices: Vec::new(),
        scores,
        aabb_min,
        aabb_max,
        boundary_count,
        self_error,
        child_start_in_finer: start,
        child_count: count,
    }
}

fn coarsen_level_parallel(
    prev: &[TempChunk],
    fanout: usize,
    preserve_ratio: f32,
    has_pbr: bool,
    oct12_normals: bool,
    toksvig_strength: f32,
    target_parent_splats: usize,
) -> Vec<TempChunk> {
    let parent_count = prev.len().div_ceil(fanout);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(8);
        if threads > 1 && parent_count >= 16 {
            let per_thread = parent_count.div_ceil(threads);
            let mut slots: Vec<Option<TempChunk>> = (0..parent_count).map(|_| None).collect();
            std::thread::scope(|s| {
                let mut p_off = 0usize;
                for slice in slots.chunks_mut(per_thread) {
                    let p_start = p_off;
                    p_off += slice.len();
                    s.spawn(move || {
                        for (i, dst) in slice.iter_mut().enumerate() {
                            let p_idx = p_start + i;
                            let c_start = p_idx * fanout;
                            let c_count = (prev.len() - c_start).min(fanout);
                            *dst = Some(build_parent_chunk(
                                prev,
                                c_start,
                                c_count,
                                preserve_ratio,
                                has_pbr,
                                oct12_normals,
                                toksvig_strength,
                                target_parent_splats,
                            ));
                        }
                    });
                }
            });
            return slots.into_iter().map(|o| o.unwrap()).collect();
        }
    }
    (0..parent_count)
        .map(|p_idx| {
            let c_start = p_idx * fanout;
            let c_count = (prev.len() - c_start).min(fanout);
            build_parent_chunk(
                prev,
                c_start,
                c_count,
                preserve_ratio,
                has_pbr,
                oct12_normals,
                toksvig_strength,
                target_parent_splats,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AnimMode, FootprintShape};

    fn make_splat(pos: Vec3, nrm: Vec3, rgb: [u8; 3], scale: f32, opacity: f32) -> SplatGpu {
        let s2 = scale * scale;
        SplatGpu::new(
            pos,
            opacity,
            [s2, 0.0, 0.0, s2, 0.0, s2],
            rgb,
            0,
            1,
            FootprintShape::HardDisc,
            0,
            nrm,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        )
    }

    #[test]
    fn boundary_importance_ranks_cube_shell_above_interior() {
        // 6x6x6 grid (216 splats): 152 outer-shell boundary splats + 64 interior splats.
        let mut splats = Vec::with_capacity(216);
        for z in 0..6 {
            for y in 0..6 {
                for x in 0..6 {
                    let is_shell = x == 0 || x == 5 || y == 0 || y == 5 || z == 0 || z == 5;
                    let p = Vec3::new(x as f32, y as f32, z as f32);
                    let n = if is_shell {
                        (p - Vec3::splat(2.5)).normalize_or_zero()
                    } else {
                        Vec3::Y
                    };
                    let rgb = if is_shell { [240, 80, 60] } else { [120, 120, 120] };
                    splats.push(make_splat(p, n, rgb, 0.25, 0.95));
                }
            }
        }
        let (_scores, bcnt) = sort_chunk_by_boundary_importance(&mut splats);
        assert!(bcnt >= 32, "expected substantial boundary count, got {bcnt}");

        // Top 100 splats must be overwhelmingly (>95%) outer-shell silhouette splats!
        let mut shell_in_top_100 = 0usize;
        for s in splats.iter().take(100) {
            let p = s.position();
            let is_shell = p.x <= 0.01
                || p.x >= 4.99
                || p.y <= 0.01
                || p.y >= 4.99
                || p.z <= 0.01
                || p.z >= 4.99;
            if is_shell {
                shell_in_top_100 += 1;
            }
        }
        assert!(
            shell_in_top_100 >= 95,
            "boundary-aware ordering must keep >=95% outer silhouette splats in prefix (got {shell_in_top_100}/100)"
        );
    }

    #[test]
    fn coarse_lod_does_not_bridge_disconnected_surfaces() {
        // After preserving 8 samples, a bucket of five straddles the gap.
        let mut splats = Vec::new();
        let mut words = Vec::new();
        for i in 0..128 {
            let (x, roughness) = if i < 62 { (0.0, 0.25) } else { (10.0, 0.8) };
            splats.push(make_splat(Vec3::X * x, Vec3::Y, [200, 100, 50], 0.02, 1.0));
            words.push(SplatPbrData::pack(roughness, 0.0, 1.0, 1.0));
        }
        let (parents, pbr, ..) = coarsen_child_chunks(
            &[(&splats, &words, &[0.0; 128])], 0.25, true, false, 0.5, 32,
        );
        assert_eq!(parents.len(), 32);
        assert_eq!(pbr.len(), parents.len());
        for (s, word) in parents.iter().zip(pbr) {
            let x = s.position().x;
            assert!(x.abs() < 0.001 || (x - 10.0).abs() < 0.001);
            assert!(s.cov0_color[0] < 0.001);
            let expected = if x < 5.0 { 0.25 } else { 0.8 };
            assert!((SplatPbrData::unpack(word).0 - expected).abs() < 0.01);
        }
    }

    #[test]
    fn moment_matched_merge_preserves_spd_covariance_and_energy() {
        let group = vec![
            make_splat(Vec3::new(-1.0, 0.0, 0.0), Vec3::Y, [200, 100, 50], 0.2, 0.5),
            make_splat(Vec3::new(1.0, 0.0, 0.0), Vec3::Y, [200, 100, 50], 0.2, 0.5),
            make_splat(Vec3::new(0.0, 0.5, 0.0), Vec3::Y, [200, 100, 50], 0.2, 0.5),
            make_splat(Vec3::new(0.0, -0.5, 0.0), Vec3::Y, [200, 100, 50], 0.2, 0.5),
        ];
        let m = moment_match_merge(&group);
        let p = m.position();
        assert!(p.length() < 1e-4, "symmetric mean should be near origin, got {p:?}");
        // Opacity = 1 - (0.5)^4 = 0.9375
        assert!(
            (m.pos_density[3] - 0.9375).abs() < 1e-4,
            "energy-conserving opacity should be 0.9375, got {}",
            m.pos_density[3]
        );
        // Covariance must be strictly positive-definite with c00 > c11 > c22
        let cov = m.cov3d();
        assert!(cov[0] > 0.5 && cov[3] > 0.1 && cov[5] > 0.03);
        let det = cov[0] * (cov[3] * cov[5] - cov[4] * cov[4])
            - cov[1] * (cov[1] * cov[5] - cov[4] * cov[2])
            + cov[2] * (cov[1] * cov[4] - cov[3] * cov[2]);
        assert!(det > 0.0 && det.is_finite(), "merged covariance must be SPD, det={det}");
    }

    #[test]
    fn chunk_lod_hierarchy_encloses_children_and_achieves_coarse_root() {
        // 8,192 splats (32 leaf chunks) -> 2 levels -> 2 coarse root chunks (~6.25% splats)!
        let mut splats = Vec::with_capacity(8192);
        for i in 0..8192u32 {
            let x = (i % 32) as f32 * 0.5;
            let y = ((i / 32) % 16) as f32 * 0.5;
            let z = (i / 512) as f32 * 0.5;
            splats.push(make_splat(Vec3::new(x, y, z), Vec3::Y, [180, 190, 210], 0.15, 0.92));
        }
        let tree = build_boundary_aware_chunk_lod(&splats, ChunkLodConfig::default());
        assert_eq!(tree.leaf_splat_count, 8192);
        assert_eq!(tree.leaf_chunk_count, 32);
        assert_eq!(tree.max_lod, 2);
        assert_eq!(tree.coarse_chunk_count, 2);
        assert!(
            tree.coarse_splat_count <= 512,
            "coarse root should be <=6.25% (<=512 splats), got {}",
            tree.coarse_splat_count
        );

        // Verify parent-child invariants & strict AABB enclosure across the entire tree!
        for (idx, node) in tree.chunks.iter().enumerate() {
            assert!(node.splat_count > 0 && node.splat_count as usize <= CHUNK_LOD_SIZE);
            if node.lod_level > 0 {
                assert!(node.child_count > 0);
                for c in 0..node.child_count as usize {
                    let child = &tree.chunks[node.first_child as usize + c];
                    assert_eq!(child.parent_chunk, idx as u32);
                    assert_eq!(child.lod_level + 1, node.lod_level);
                    for k in 0..3 {
                        assert!(
                            node.aabb_min[k] <= child.aabb_min[k] + 1e-5,
                            "parent min[{k}] must enclose child"
                        );
                        assert!(
                            node.aabb_max[k] >= child.aabb_max[k] - 1e-5,
                            "parent max[{k}] must enclose child"
                        );
                    }
                }
            } else {
                assert_eq!(node.child_count, 0);
                assert_eq!(node.first_child, u32::MAX);
            }
        }
    }

    #[test]
    fn chunk_lod_toksvig_roughness_inflation_monotonic() {
        let flat = vec![
            make_splat(Vec3::new(-0.1, 0.0, 0.0), Vec3::Y, [200, 200, 200], 0.1, 0.9),
            make_splat(Vec3::new(0.1, 0.0, 0.0), Vec3::Y, [200, 200, 200], 0.1, 0.9),
        ];
        let curved = vec![
            make_splat(Vec3::new(-0.1, 0.0, 0.0), Vec3::new(-0.6, 0.8, 0.0).normalize(), [200, 200, 200], 0.1, 0.9),
            make_splat(Vec3::new(0.1, 0.0, 0.0), Vec3::new(0.6, 0.8, 0.0).normalize(), [200, 200, 200], 0.1, 0.9),
        ];
        let pbr_in = [
            SplatPbrData::pack(0.12, 0.9, 1.0, 1.0),
            SplatPbrData::pack(0.12, 0.9, 1.0, 1.0),
        ];
        let (_, flat_pbr) = moment_match_merge_with_pbr(&flat, Some(&pbr_in), false, 0.5);
        let (_, curved_pbr) = moment_match_merge_with_pbr(&curved, Some(&pbr_in), false, 0.5);
        let (r_flat, m_flat, _, v_flat, _) = SplatPbrData::unpack(flat_pbr);
        let (r_curved, m_curved, _, v_curved, _) = SplatPbrData::unpack(curved_pbr);
        assert!(v_flat && v_curved);
        assert!((r_flat - 0.12).abs() < 0.015, "flat merge should keep ~0.12 roughness, got {r_flat}");
        assert!(r_curved > r_flat + 0.15, "curved normal variance must inflate Toksvig roughness: flat={r_flat}, curved={r_curved}");
        assert!((m_flat - 0.9).abs() < 0.02 && (m_curved - 0.9).abs() < 0.02);
    }

    #[test]
    fn kd_split_reduces_elongated_leaf_spread_and_preserves_boundary_order() {
        // Elongated 240m x 30m x 0m canal-like sheet (4,096 splats = 16 chunks of 256):
        // Old anisotropic Morton produced ~120m jumps; longest-axis KD-split must keep every leaf <= ~24m!
        let mut splats = Vec::with_capacity(4096);
        for iz in 0..128u32 {
            for ix in 0..32u32 {
                let x = (ix as f32 / 31.0) * 30.0;
                let z = (iz as f32 / 127.0) * 240.0;
                splats.push(make_splat(Vec3::new(x, 0.0, z), Vec3::Y, [60, 140, 200], 0.25, 0.95));
            }
        }
        let tree = build_boundary_aware_chunk_lod(&splats, ChunkLodConfig::default());
        assert_eq!(tree.leaf_splat_count, 4096);
        assert_eq!(tree.leaf_chunk_count, 16);

        // Verify exact bijective permutation in `leaf_source_indices`
        let mut seen = vec![false; 4096];
        for &src in &tree.leaf_source_indices {
            let i = src as usize;
            assert!(!seen[i], "duplicate source index {i}");
            seen[i] = true;
        }
        assert!(seen.iter().all(|&v| v));

        // Every leaf chunk must have compact world extent (<= 24m vs 120m under old Morton) and non-zero boundary_count
        let leaf_start = tree.leaf_chunk_start as usize;
        let leaf_end = leaf_start + tree.leaf_chunk_count as usize;
        let mut max_leaf_axis = 0.0f32;
        for c in &tree.chunks[leaf_start..leaf_end] {
            let ext = Vec3::from(c.aabb_max) - Vec3::from(c.aabb_min);
            max_leaf_axis = max_leaf_axis.max(ext.max_element());
            assert!(c.boundary_count > 0, "KD-split leaf must preserve boundary-ordered metadata");
        }
        assert!(
            max_leaf_axis < 33.0,
            "KD-split 240x30m sheet (16 leaves -> optimal 30x15m tiles + 3-sigma) must be < 33m (got {max_leaf_axis:.2}m)"
        );

        // Edge cases: empty, 1 splat, non-finite position, non-power-of-two (513 splats)
        let (empty_o, empty_r) = kd_split_indices_by_axis(&[], Vec3::ONE, 256);
        assert!(empty_o.is_empty() && empty_r.is_empty());

        let mut odd = splats[..513].to_vec();
        odd[7].pos_density[0] = f32::NAN;
        let (odd_o, odd_r) = kd_split_indices_by_axis(&odd, Vec3::new(1.0, 2.0, 0.5), 256);
        assert_eq!(odd_o.len(), 513);
        assert_eq!(odd_r.len(), 3); // ceil(513/256) = 3
        assert_eq!(odd_r[0], (0, 256));
        assert_eq!(odd_r[1], (256, 512));
        assert_eq!(odd_r[2], (512, 513));
    }

    #[test]
    fn small_asset_coarse_root_scales_proportionally_without_256_bloat() {
        for &n in &[1024usize, 2048usize] {
            let mut splats = Vec::with_capacity(n);
            for i in 0..n {
                let x = ((i % 16) as f32) * 0.25;
                let y = (((i / 16) % 16) as f32) * 0.25;
                let z = ((i / 256) as f32) * 0.25;
                splats.push(make_splat(Vec3::new(x, y, z), Vec3::Y, [180, 140, 120], 0.12, 0.92));
            }
            let tree = build_boundary_aware_chunk_lod(&splats, ChunkLodConfig::default());
            assert_eq!(tree.leaf_splat_count, n as u32);
            assert_eq!(tree.coarse_chunk_count, 1);
            let ratio = tree.coarse_splat_count as f32 / tree.leaf_splat_count as f32;
            assert!(
                ratio <= 0.08,
                "small asset ({n} splats) coarse root should be <=8% of leaves (got {} = {:.1}%)",
                tree.coarse_splat_count,
                ratio * 100.0
            );
            assert!(tree.coarse_splat_count >= 32);
        }
    }

    #[test]
    fn tree_cut_is_strictly_monotonic_and_crack_free_partition() {
        let mut splats = Vec::with_capacity(8192);
        for i in 0..8192u32 {
            let x = (i % 32) as f32 * 0.5;
            let y = ((i / 32) % 16) as f32 * 0.5;
            let z = (i / 512) as f32 * 0.5;
            splats.push(make_splat(Vec3::new(x, y, z), Vec3::Y, [180, 190, 210], 0.15, 0.92));
        }
        let tree = build_boundary_aware_chunk_lod(&splats, ChunkLodConfig::default());
        assert_eq!(tree.max_lod, 2);

        // 1. Strict monotonic parent > child error invariant
        for (idx, node) in tree.chunks.iter().enumerate() {
            if node.lod_level == 0 {
                assert_eq!(node.self_error, 0.0);
            } else {
                assert!(node.self_error > 0.0 && node.self_error.is_finite());
                for c in 0..node.child_count as usize {
                    let child = &tree.chunks[node.first_child as usize + c];
                    assert!(
                        node.self_error > child.self_error,
                        "parent {idx} error {} must be > child error {}",
                        node.self_error,
                        child.self_error
                    );
                    assert_eq!(child.parent_error, node.self_error);
                }
            }
            if node.parent_chunk == u32::MAX {
                assert!(node.parent_error.is_infinite());
            }
        }

        // 2. Across wide distances & thresholds, every LOD 0 leaf must be covered EXACTLY ONCE!
        let leaf_start = tree.leaf_chunk_start as usize;
        let leaf_end = leaf_start + tree.leaf_chunk_count as usize;
        for &dist in &[2.0f32, 12.0, 45.0, 120.0, 400.0, 2000.0] {
            let cam = Vec3::new(8.0, 4.0, 4.0 + dist);
            for &thresh in &[0.5f32, 1.5, 4.0, 16.0] {
                let cut = evaluate_tree_cut_reference(&tree, cam, 900.0, 0.1, thresh);
                assert!(!cut.is_empty());
                let mut leaf_hits = vec![0u32; tree.leaf_chunk_count as usize];
                for &sel in &cut {
                    let mut stack = vec![sel];
                    while let Some(n) = stack.pop() {
                        let node = &tree.chunks[n];
                        if node.lod_level == 0 {
                            leaf_hits[n - leaf_start] += 1;
                        } else {
                            for c in 0..node.child_count as usize {
                                stack.push(node.first_child as usize + c);
                            }
                        }
                    }
                }
                for (li, &hits) in leaf_hits.iter().enumerate() {
                    assert_eq!(
                        hits, 1,
                        "leaf {} hit {hits} times at dist={dist}, thresh={thresh} (must be 1: zero holes, zero double-draw)",
                        leaf_start + li
                    );
                }
                let _ = leaf_end;
            }
        }
        // Far distance should select coarse root (fewer clusters than leaves)
        let far_cut = evaluate_tree_cut_reference(&tree, Vec3::new(8.0, 4.0, 5000.0), 900.0, 0.1, 1.5);
        assert_eq!(far_cut.len(), tree.coarse_chunk_count as usize);
        // Very close distance should refine to leaves
        let near_cut = evaluate_tree_cut_reference(&tree, Vec3::new(8.0, 4.0, 4.0), 900.0, 0.1, 1.5);
        assert_eq!(near_cut.len(), tree.leaf_chunk_count as usize);
    }
}
