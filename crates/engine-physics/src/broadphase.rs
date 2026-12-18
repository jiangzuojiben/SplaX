//! Cache-friendly 3D Spatial Hash Broadphase (`O(N)` average pair detection with zero static-static work).

use crate::types::PhysicsShape;
use glam::{Mat3, Quat, Vec3};
use std::collections::HashMap;

/// Axis-aligned bounding box in world space.
#[derive(Copy, Clone, Debug, Default)]
pub struct Aabb3 {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb3 {
    #[inline]
    pub fn from_shape(pos: Vec3, rot: Quat, scale: Vec3, shape: PhysicsShape, margin: f32) -> Self {
        let s = scale.abs().max(Vec3::splat(0.05));
        let half = match shape {
            PhysicsShape::Sphere { radius } => Vec3::splat((radius * s.max_element()).max(0.05)),
            PhysicsShape::Box { half_extents } => {
                let h = Vec3::new(
                    (half_extents[0] * s.x).max(0.04),
                    (half_extents[1] * s.y).max(0.04),
                    (half_extents[2] * s.z).max(0.04),
                );
                let m = Mat3::from_quat(rot);
                Vec3::new(
                    m.x_axis.x.abs() * h.x + m.y_axis.x.abs() * h.y + m.z_axis.x.abs() * h.z,
                    m.x_axis.y.abs() * h.x + m.y_axis.y.abs() * h.y + m.z_axis.y.abs() * h.z,
                    m.x_axis.z.abs() * h.x + m.y_axis.z.abs() * h.y + m.z_axis.z.abs() * h.z,
                )
            }
            PhysicsShape::Capsule { radius, half_height }
            | PhysicsShape::Cylinder { radius, half_height } => {
                let r = (radius * s.x.max(s.z)).max(0.04);
                let hh = (half_height * s.y).max(0.04);
                let up = (rot * Vec3::Y).abs();
                up * hh + Vec3::splat(r)
            }
            PhysicsShape::Auto => Vec3::splat(0.5 * s.max_element()),
        } + Vec3::splat(margin.max(0.0));
        Self {
            min: pos - half,
            max: pos + half,
        }
    }

    #[inline]
    pub fn overlaps(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }
}

/// Reusable 3D spatial-hash grid for O(N) broadphase overlap detection.
#[derive(Clone, Debug)]
pub struct SpatialHashBroadphase {
    pub cell_size: f32,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
    seen_pairs: Vec<u64>,
}

impl Default for SpatialHashBroadphase {
    fn default() -> Self {
        Self::new(2.0)
    }
}

impl SpatialHashBroadphase {
    pub fn new(cell_size: f32) -> Self {
        Self {
            cell_size: cell_size.max(0.5),
            cells: HashMap::with_capacity(256),
            seen_pairs: Vec::with_capacity(512),
        }
    }

    /// Generate unique overlapping `(idx_a, idx_b)` pairs where at least one body is active dynamic.
    pub fn collect_pairs(
        &mut self,
        aabbs: &[Aabb3],
        is_dynamic: &[bool],
        is_sleeping: &[bool],
        out_pairs: &mut Vec<(usize, usize)>,
    ) {
        out_pairs.clear();
        self.seen_pairs.clear();
        for bucket in self.cells.values_mut() {
            bucket.clear();
        }
        let inv = 1.0 / self.cell_size;

        // Large static colliders (e.g. floor slabs > 64 cells) are tested directly against active dynamics
        let mut oversized_statics: Vec<usize> = Vec::new();

        for (i, aabb) in aabbs.iter().enumerate() {
            let min_c = (
                (aabb.min.x * inv).floor() as i32,
                (aabb.min.y * inv).floor() as i32,
                (aabb.min.z * inv).floor() as i32,
            );
            let max_c = (
                (aabb.max.x * inv).floor() as i32,
                (aabb.max.y * inv).floor() as i32,
                (aabb.max.z * inv).floor() as i32,
            );
            let span_x = (max_c.0 - min_c.0 + 1).max(1) as i64;
            let span_y = (max_c.1 - min_c.1 + 1).max(1) as i64;
            let span_z = (max_c.2 - min_c.2 + 1).max(1) as i64;
            if span_x * span_y * span_z > 64 && !is_dynamic[i] {
                oversized_statics.push(i);
                continue;
            }
            let cx0 = min_c.0;
            let cx1 = (min_c.0 + 7).min(max_c.0);
            let cy0 = min_c.1;
            let cy1 = (min_c.1 + 7).min(max_c.1);
            let cz0 = min_c.2;
            let cz1 = (min_c.2 + 7).min(max_c.2);
            for cx in cx0..=cx1 {
                for cy in cy0..=cy1 {
                    for cz in cz0..=cz1 {
                        self.cells.entry((cx, cy, cz)).or_default().push(i);
                    }
                }
            }
        }

        // Test cell buckets
        for bucket in self.cells.values() {
            let len = bucket.len();
            if len < 2 {
                continue;
            }
            for a_pos in 0..len {
                let ia = bucket[a_pos];
                for b_pos in (a_pos + 1)..len {
                    let ib = bucket[b_pos];
                    let active_a = is_dynamic[ia] && !is_sleeping[ia];
                    let active_b = is_dynamic[ib] && !is_sleeping[ib];
                    if !active_a && !active_b {
                        continue;
                    }
                    if !aabbs[ia].overlaps(&aabbs[ib]) {
                        continue;
                    }
                    let (lo, hi) = if ia < ib { (ia, ib) } else { (ib, ia) };
                    let key = ((lo as u64) << 32) | (hi as u64);
                    self.seen_pairs.push(key);
                }
            }
        }

        // Test oversized static slabs against active dynamics
        for &s_idx in &oversized_statics {
            for (d_idx, &dyn_flag) in is_dynamic.iter().enumerate() {
                if !dyn_flag || is_sleeping[d_idx] || d_idx == s_idx {
                    continue;
                }
                if aabbs[s_idx].overlaps(&aabbs[d_idx]) {
                    let (lo, hi) = if s_idx < d_idx {
                        (s_idx, d_idx)
                    } else {
                        (d_idx, s_idx)
                    };
                    self.seen_pairs.push(((lo as u64) << 32) | (hi as u64));
                }
            }
        }

        self.seen_pairs.sort_unstable();
        self.seen_pairs.dedup();
        out_pairs.reserve(self.seen_pairs.len());
        for &k in &self.seen_pairs {
            out_pairs.push(((k >> 32) as usize, (k & 0xFFFF_FFFF) as usize));
        }
    }
}
