//! Compact CPU Bottom-Level Acceleration Structure (BLAS) for local-space `SplatGpu` raycasting.
//!
//! Designed for lazy, read-only (`OnceLock`) initialization on immutable `SplatAsset`s:
//! - 32-byte `SplatBvhNode` (2 nodes per 64B CPU cache line).
//! - SoA precomputed splat bounding spheres (`spheres: Vec<[f32; 4]>`, `indices: Vec<u32>`)
//!   avoiding 64B `SplatGpu` cache pollution and per-ray `cov_diag.sqrt()` in leaf tests.
//! - Zero-allocation stack-based Near-First traversal with exact equivalence to brute-force
//!   splat-sphere raycasting.

use crate::types::{SplatGpu, unpack_normal_anim};
use glam::Vec3;

/// Minimum splat count above which building a `SplatBlas` beats L1 linear scan.
pub const SPLAT_BLAS_MIN_LEN: usize = 128;

const LEAF_MAX_PRIMS: usize = 16;
const MAX_BVH_DEPTH: u8 = 32;
const TRAVERSAL_STACK_CAP: usize = 64;

/// 32-byte flat binary BVH node (2 nodes per 64-byte cache line).
#[derive(Clone, Copy, Debug)]
pub struct SplatBvhNode {
    pub aabb_min: [f32; 3],
    /// Internal node: left child index (`right = left + 1`). Leaf node: start index in `spheres`/`indices`.
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    /// `0` for internal nodes; `> 0` primitive count for leaf nodes.
    pub count: u32,
}

const _: () = assert!(std::mem::size_of::<SplatBvhNode>() == 32);

/// Result of an exact local-space splat-sphere raycast.
#[derive(Clone, Copy, Debug)]
pub struct SplatLocalHit {
    pub t: f32,
    pub position: Vec3,
    pub normal: Vec3,
    pub splat_index: u32,
}

/// Compact local-space BVH over visible `SplatGpu` bounding spheres.
#[derive(Clone, Debug, Default)]
pub struct SplatBlas {
    nodes: Vec<SplatBvhNode>,
    /// Precomputed `[cx, cy, cz, radius]` per visible splat in leaf-contiguous order.
    spheres: Vec<[f32; 4]>,
    /// Original index into `SplatAsset::splats` (touched only on a closer hit to decode normal).
    indices: Vec<u32>,
}

/// Compute the raycast bounding-sphere radius for a `SplatGpu`, matching `spatial.rs` semantics.
#[inline]
pub fn splat_raycast_radius(s: &SplatGpu) -> f32 {
    let cov_diag = s.cov0_color[0]
        .max(s.cov1_kind[0])
        .max(s.cov1_kind[2])
        .max(1e-4);
    (cov_diag.sqrt() * 2.0).clamp(0.03, 0.35)
}

#[inline]
fn decode_splat_normal(s: &SplatGpu, ray_dir: Vec3) -> Vec3 {
    let (sn, _) = unpack_normal_anim(s.anim_extra[3]);
    if sn.is_finite() && sn.length_squared() > 0.25 {
        sn.normalize()
    } else {
        -ray_dir
    }
}

#[inline]
fn ray_aabb_slab(
    origin: Vec3,
    dir: Vec3,
    inv_dir: Vec3,
    bmin: [f32; 3],
    bmax: [f32; 3],
    max_t: f32,
) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for a in 0..3 {
        let d = dir[a];
        if d.abs() < 1e-8 {
            if origin[a] < bmin[a] || origin[a] > bmax[a] {
                return None;
            }
        } else {
            let inv_d = inv_dir[a];
            let t1 = (bmin[a] - origin[a]) * inv_d;
            let t2 = (bmax[a] - origin[a]) * inv_d;
            let lo = t1.min(t2);
            let hi = t1.max(t2);
            tmin = tmin.max(lo);
            tmax = tmax.min(hi);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

#[inline]
fn safe_inv_dir(dir: Vec3) -> Vec3 {
    Vec3::new(
        if dir.x.abs() >= 1e-8 { 1.0 / dir.x } else { 0.0 },
        if dir.y.abs() >= 1e-8 { 1.0 / dir.y } else { 0.0 },
        if dir.z.abs() >= 1e-8 { 1.0 / dir.z } else { 0.0 },
    )
}

impl SplatBlas {
    /// Build a flat local-space BVH from `splats`. Skips invisible (`density <= 0.01`)
    /// and non-finite splats. Deterministic, iterative (no recursion stack overflow).
    pub fn build(splats: &[SplatGpu]) -> Self {
        let mut prims: Vec<([f32; 4], u32)> = Vec::with_capacity(splats.len());
        for (idx, s) in splats.iter().enumerate() {
            if s.pos_density[3] <= 0.01 {
                continue;
            }
            let p = s.position();
            if !p.is_finite() {
                continue;
            }
            let r = splat_raycast_radius(s);
            if !r.is_finite() {
                continue;
            }
            prims.push(([p.x, p.y, p.z, r], idx as u32));
        }

        if prims.is_empty() {
            return Self::default();
        }

        let est_nodes = (prims.len() / (LEAF_MAX_PRIMS / 2).max(1)).max(1) * 2;
        let mut nodes: Vec<SplatBvhNode> = Vec::with_capacity(est_nodes);
        nodes.push(SplatBvhNode {
            aabb_min: [0.0; 3],
            left_or_first: 0,
            aabb_max: [0.0; 3],
            count: prims.len() as u32,
        });

        let mut stack: Vec<(usize, usize, usize, u8)> = Vec::with_capacity(64);
        stack.push((0, 0, prims.len(), 0));

        while let Some((node_idx, start, end, depth)) = stack.pop() {
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            let mut cmin = Vec3::splat(f32::INFINITY);
            let mut cmax = Vec3::splat(f32::NEG_INFINITY);

            for &(sp, _) in &prims[start..end] {
                let c = Vec3::new(sp[0], sp[1], sp[2]);
                let rv = Vec3::splat(sp[3]);
                bmin = bmin.min(c - rv);
                bmax = bmax.max(c + rv);
                cmin = cmin.min(c);
                cmax = cmax.max(c);
            }

            let len = end - start;
            if len <= LEAF_MAX_PRIMS || depth >= MAX_BVH_DEPTH {
                nodes[node_idx] = SplatBvhNode {
                    aabb_min: bmin.to_array(),
                    left_or_first: start as u32,
                    aabb_max: bmax.to_array(),
                    count: len as u32,
                };
                continue;
            }

            let ext = cmax - cmin;
            let axis = if ext.x >= ext.y && ext.x >= ext.z {
                0usize
            } else if ext.y >= ext.z {
                1usize
            } else {
                2usize
            };

            let mut split = if ext[axis] > 1e-6 {
                let mid_val = 0.5 * (cmin[axis] + cmax[axis]);
                let mut i = start;
                let mut j = end;
                while i < j {
                    if prims[i].0[axis] < mid_val {
                        i += 1;
                    } else {
                        j -= 1;
                        prims.swap(i, j);
                    }
                }
                i
            } else {
                start
            };

            // Fallback to balanced median partition when spatial midpoint is degenerate.
            if split == start || split == end {
                let mid = start + len / 2;
                if ext[axis] > 1e-6 {
                    prims[start..end].select_nth_unstable_by(mid - start, |a, b| {
                        a.0[axis].total_cmp(&b.0[axis])
                    });
                }
                split = mid;
            }

            let left_idx = nodes.len();
            nodes.push(SplatBvhNode {
                aabb_min: [0.0; 3],
                left_or_first: 0,
                aabb_max: [0.0; 3],
                count: 0,
            });
            nodes.push(SplatBvhNode {
                aabb_min: [0.0; 3],
                left_or_first: 0,
                aabb_max: [0.0; 3],
                count: 0,
            });

            nodes[node_idx] = SplatBvhNode {
                aabb_min: bmin.to_array(),
                left_or_first: left_idx as u32,
                aabb_max: bmax.to_array(),
                count: 0,
            };

            stack.push((left_idx + 1, split, end, depth + 1));
            stack.push((left_idx, start, split, depth + 1));
        }

        let mut spheres = Vec::with_capacity(prims.len());
        let mut indices = Vec::with_capacity(prims.len());
        for (sp, idx) in prims {
            spheres.push(sp);
            indices.push(idx);
        }

        Self {
            nodes,
            spheres,
            indices,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn prim_count(&self) -> usize {
        self.spheres.len()
    }

    /// Root tight AABB enclosing all visible splat bounding spheres `[center - r, center + r]`.
    #[inline]
    pub fn root_bounds(&self) -> Option<(Vec3, Vec3)> {
        self.nodes
            .first()
            .map(|n| (Vec3::from(n.aabb_min), Vec3::from(n.aabb_max)))
    }

    /// Zero-allocation Near-First BVH raycast in local space against `splats`.
    /// `dir` MUST be normalized. Returns the closest splat-sphere intersection within `[0, max_t]`.
    pub fn raycast(
        &self,
        splats: &[SplatGpu],
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
    ) -> Option<SplatLocalHit> {
        if self.nodes.is_empty() || !origin.is_finite() || !dir.is_finite() || max_t < 0.0 {
            return None;
        }
        let inv_dir = safe_inv_dir(dir);
        let root = &self.nodes[0];
        let root_t = ray_aabb_slab(origin, dir, inv_dir, root.aabb_min, root.aabb_max, max_t)?;

        let mut best_t = max_t;
        let mut best_splat_idx: Option<u32> = None;

        let mut node_stack = [0u32; TRAVERSAL_STACK_CAP];
        let mut t_stack = [0.0f32; TRAVERSAL_STACK_CAP];
        node_stack[0] = 0;
        t_stack[0] = root_t;
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let node_t = t_stack[sp];
            if node_t > best_t {
                continue;
            }
            let node = self.nodes[node_stack[sp] as usize];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                for i in first..end {
                    let s = self.spheres[i];
                    let r = s[3];
                    let oc = Vec3::new(s[0] - origin.x, s[1] - origin.y, s[2] - origin.z);
                    let proj = oc.dot(dir);
                    if proj < -r || proj > best_t + r {
                        continue;
                    }
                    let perp2 = oc.length_squared() - proj * proj;
                    let r2 = r * r;
                    if perp2 <= r2 {
                        let t_hit = (proj - (r2 - perp2).max(0.0).sqrt()).max(0.0);
                        if t_hit < best_t {
                            best_t = t_hit;
                            best_splat_idx = Some(self.indices[i]);
                        }
                    }
                }
            } else {
                let left_idx = node.left_or_first as usize;
                let right_idx = left_idx + 1;
                let ln = &self.nodes[left_idx];
                let rn = &self.nodes[right_idx];
                let lt = ray_aabb_slab(origin, dir, inv_dir, ln.aabb_min, ln.aabb_max, best_t);
                let rt = ray_aabb_slab(origin, dir, inv_dir, rn.aabb_min, rn.aabb_max, best_t);

                match (lt, rt) {
                    (Some(tl), Some(tr)) => {
                        // Push farther child first so nearer child is popped immediately next.
                        if tl <= tr {
                            if sp < TRAVERSAL_STACK_CAP {
                                node_stack[sp] = right_idx as u32;
                                t_stack[sp] = tr;
                                sp += 1;
                            }
                            if sp < TRAVERSAL_STACK_CAP {
                                node_stack[sp] = left_idx as u32;
                                t_stack[sp] = tl;
                                sp += 1;
                            }
                        } else {
                            if sp < TRAVERSAL_STACK_CAP {
                                node_stack[sp] = left_idx as u32;
                                t_stack[sp] = tl;
                                sp += 1;
                            }
                            if sp < TRAVERSAL_STACK_CAP {
                                node_stack[sp] = right_idx as u32;
                                t_stack[sp] = tr;
                                sp += 1;
                            }
                        }
                    }
                    (Some(tl), None) => {
                        if sp < TRAVERSAL_STACK_CAP {
                            node_stack[sp] = left_idx as u32;
                            t_stack[sp] = tl;
                            sp += 1;
                        }
                    }
                    (None, Some(tr)) => {
                        if sp < TRAVERSAL_STACK_CAP {
                            node_stack[sp] = right_idx as u32;
                            t_stack[sp] = tr;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        let idx = best_splat_idx?;
        let s = splats.get(idx as usize)?;
        Some(SplatLocalHit {
            t: best_t,
            position: origin + dir * best_t,
            normal: decode_splat_normal(s, dir),
            splat_index: idx,
        })
    }
}

/// Direct linear local-space splat-sphere raycast for small splat clouds (`len <= SPLAT_BLAS_MIN_LEN`).
pub fn raycast_splats_linear(
    splats: &[SplatGpu],
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
) -> Option<SplatLocalHit> {
    if splats.is_empty() || !origin.is_finite() || !dir.is_finite() || max_t < 0.0 {
        return None;
    }
    let mut best_t = max_t;
    let mut best_idx: Option<u32> = None;

    for (idx, s) in splats.iter().enumerate() {
        if s.pos_density[3] <= 0.01 {
            continue;
        }
        let sp = s.position();
        if !sp.is_finite() {
            continue;
        }
        let r = splat_raycast_radius(s);
        let oc = sp - origin;
        let proj = oc.dot(dir);
        if proj < -r || proj > best_t + r {
            continue;
        }
        let perp2 = oc.length_squared() - proj * proj;
        let r2 = r * r;
        if perp2 <= r2 {
            let t_hit = (proj - (r2 - perp2).max(0.0).sqrt()).max(0.0);
            if t_hit < best_t {
                best_t = t_hit;
                best_idx = Some(idx as u32);
            }
        }
    }

    let idx = best_idx?;
    let s = &splats[idx as usize];
    Some(SplatLocalHit {
        t: best_t,
        position: origin + dir * best_t,
        normal: decode_splat_normal(s, dir),
        splat_index: idx,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AnimMode, FootprintShape, covariance_from_basis};

    fn make_splat(pos: Vec3, radius: f32, density: f32, normal: Vec3) -> SplatGpu {
        let sigma = radius * 0.5;
        let cov = covariance_from_basis(Vec3::X, Vec3::Z, Vec3::Y, sigma, sigma, sigma);
        SplatGpu::new(
            pos,
            density,
            cov,
            [200, 180, 160],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            normal,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        )
    }

    #[test]
    fn splat_blas_matches_linear_scan_across_dense_cloud_and_edge_cases() {
        let mut splats = Vec::with_capacity(1200);
        // Deterministic pseudo-random cloud spanning [-5, 5]^3 with varying radii & invisible entries
        let mut seed = 0xDEAD_BEEFu32;
        let mut next_f = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed & 0x00FF_FFFF) as f32 / 16_777_216.0
        };
        for i in 0..1024 {
            let pos = Vec3::new(
                (next_f() - 0.5) * 10.0,
                (next_f() - 0.5) * 10.0,
                (next_f() - 0.5) * 10.0,
            );
            let r = 0.04 + next_f() * 0.28;
            let density = if i % 11 == 0 { 0.005 } else { 0.9 };
            splats.push(make_splat(pos, r, density, Vec3::Y));
        }
        // Coincident cluster to stress degenerate-centroid median fallback
        for _ in 0..64 {
            splats.push(make_splat(Vec3::new(2.5, -1.0, 0.5), 0.12, 1.0, Vec3::X));
        }
        // Malformed NaN splat must be skipped without panicking
        let mut bad = make_splat(Vec3::ZERO, 0.1, 1.0, Vec3::Y);
        bad.pos_density[0] = f32::NAN;
        splats.push(bad);

        let blas = SplatBlas::build(&splats);
        assert!(blas.node_count() > 1);
        assert!(blas.prim_count() < splats.len());

        // Compare 200 diverse rays (including rays originating inside spheres and misses)
        for ray_i in 0..200 {
            let origin = if ray_i < 20 {
                // Start directly inside the coincident cluster
                Vec3::new(2.5, -1.0, 0.5)
            } else {
                Vec3::new(
                    (next_f() - 0.5) * 16.0,
                    (next_f() - 0.5) * 16.0,
                    (next_f() - 0.5) * 16.0,
                )
            };
            let target = Vec3::new(
                (next_f() - 0.5) * 8.0,
                (next_f() - 0.5) * 8.0,
                (next_f() - 0.5) * 8.0,
            );
            let dir = (target - origin).normalize_or_zero();
            if dir.length_squared() < 0.5 {
                continue;
            }
            let max_t = 30.0;
            let h_lin = raycast_splats_linear(&splats, origin, dir, max_t);
            let h_bvh = blas.raycast(&splats, origin, dir, max_t);
            match (h_lin, h_bvh) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    assert!(
                        (a.t - b.t).abs() < 1e-4,
                        "ray {ray_i}: linear t={} vs bvh t={}",
                        a.t,
                        b.t
                    );
                }
                (a, b) => panic!("ray {ray_i}: mismatch linear={a:?} vs bvh={b:?}"),
            }
        }
    }
}
