//! Mesh-free 3-source unified collision & surface discovery world (`TerrainComp` +
//! `ProceduralSdfComp`/`CsgGroupComp` + `DestructibleVoxelComp` + `EnvironmentFieldComp`).
//!
//! Inspired by Ink Studio's direct analytic SDF/voxel collision without heavy triangle meshes:
//! - Pre-materializes `HeightfieldGrid` + inverse transforms on `TerrainCollider` so `bake_full`
//!   and 60 Hz KCC queries perform zero terrain regeneration or allocations.
//! - Uses world-space exact distances under arbitrary non-uniform scale for SDF, Voxel, and Terrain.
//! - Traces exact 3D Amanatides-Woo DDA along world vertical lines for tilted & thin voxel bridges.

use engine_chemistry::EnvironmentFieldGrid;
use engine_destruct::VoxelVolume;
use engine_splat::sdf::{
    CsgOp, SdfModifier, SdfShape, bounds_with_modifiers, eval_shape_with_modifiers,
    smooth_intersect, smooth_min, smooth_sub, world_to_local,
};
use engine_terrain::{HeightfieldGrid, TerrainComp};
use glam::{Mat4, Vec3};
use std::sync::Arc;

pub const MAX_SURFACES_PER_XZ: usize = 4;

#[inline]
pub(crate) fn safe_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SurfaceSource {
    Terrain,
    Sdf,
    DestructibleVoxel,
}

#[derive(Copy, Clone, Debug)]
pub struct ContactHit {
    /// Unit outward normal pointing from obstacle into free space (direction to push capsule).
    pub normal: Vec3,
    /// Positive world-space penetration depth (> 0 means overlapping).
    pub depth: f32,
    pub point: Vec3,
    pub entity_id: u64,
    pub source: SurfaceSource,
}

#[derive(Copy, Clone, Debug)]
pub struct GroundHit {
    pub y: f32,
    pub normal: Vec3,
    pub entity_id: u64,
    pub source: SurfaceSource,
}

#[derive(Copy, Clone, Debug)]
pub struct WalkableSurface {
    pub y: f32,
    pub normal: Vec3,
    pub clearance: f32,
    pub entity_id: u64,
    pub source: SurfaceSource,
}

#[derive(Copy, Clone, Debug)]
pub struct ChemHazardInfo {
    pub fire: f32,
    pub frost: f32,
    pub moisture: f32,
    pub charge: f32,
    pub oil: f32,
    /// Composite hazard danger score (`0.0` = safe, `>= 1.0` = severe hazard) for NavGrid cost weighting.
    pub hazard_score: f32,
    /// Movement speed multiplier (`0.45..=1.05`).
    pub speed_mult: f32,
    /// Ground friction/acceleration multiplier (`0.18` on thick ice -> `1.0` normal).
    pub friction_mult: f32,
}

impl Default for ChemHazardInfo {
    fn default() -> Self {
        Self {
            fire: 0.0,
            frost: 0.0,
            moisture: 0.0,
            charge: 0.0,
            oil: 0.0,
            hazard_score: 0.0,
            speed_mult: 1.0,
            friction_mult: 1.0,
        }
    }
}

/// Pre-materialized terrain collider (zero per-sample grid rebuilds or allocations!).
#[derive(Clone, Debug)]
pub struct TerrainCollider {
    pub entity_id: u64,
    pub global: Mat4,
    pub inv_global: Mat4,
    pub is_tilted: bool,
    pub grid: Arc<HeightfieldGrid>,
    pub world_aabb_min: Vec3,
    pub world_aabb_max: Vec3,
}

impl TerrainCollider {
    /// Construct a `TerrainCollider` sharing an existing `Arc<HeightfieldGrid>` (zero deep cloning).
    pub fn from_arc(entity_id: u64, global: Mat4, grid: Arc<HeightfieldGrid>) -> Option<Self> {
        if !global.is_finite() || global.determinant().abs() <= 1e-8 {
            return None;
        }
        let inv_global = global.inverse();
        let is_tilted = global.y_axis.x.abs() > 1e-4 || global.y_axis.z.abs() > 1e-4;
        let ox = grid.origin_x();
        let oz = grid.origin_z();
        let sx = grid.world_size_x();
        let sz = grid.world_size_z();
        let mut hmin = f32::INFINITY;
        let mut hmax = f32::NEG_INFINITY;
        for &h in &grid.heights {
            if h.is_finite() {
                hmin = hmin.min(h);
                hmax = hmax.max(h);
            }
        }
        if !hmin.is_finite() || !hmax.is_finite() {
            hmin = -1.0;
            hmax = 1.0;
        }
        let corners = [
            Vec3::new(ox, hmin, oz),
            Vec3::new(ox + sx, hmin, oz),
            Vec3::new(ox, hmin, oz + sz),
            Vec3::new(ox + sx, hmin, oz + sz),
            Vec3::new(ox, hmax, oz),
            Vec3::new(ox + sx, hmax, oz),
            Vec3::new(ox, hmax, oz + sz),
            Vec3::new(ox + sx, hmax, oz + sz),
        ];
        let mut wmin = Vec3::splat(f32::INFINITY);
        let mut wmax = Vec3::splat(f32::NEG_INFINITY);
        for c in corners {
            let wp = global.transform_point3(c);
            if wp.is_finite() {
                wmin = wmin.min(wp);
                wmax = wmax.max(wp);
            }
        }
        if !wmin.is_finite() || !wmax.is_finite() {
            return None;
        }
        Some(Self {
            entity_id,
            global,
            inv_global,
            is_tilted,
            grid,
            world_aabb_min: wmin,
            world_aabb_max: wmax,
        })
    }

    pub fn from_comp(entity_id: u64, global: Mat4, terrain: &TerrainComp) -> Option<Self> {
        if !global.is_finite() || global.determinant().abs() <= 1e-8 {
            return None;
        }
        let grid = Arc::new(terrain.grid_cow().into_owned());
        Self::from_arc(entity_id, global, grid)
    }

    /// Fast zero-allocation world height & normal sample at `(wx, wz)`.
    /// Returns `None` if `(wx, wz)` lies strictly outside this terrain's XZ footprint (`> margin`).
    pub fn sample_height_normal(&self, wx: f32, wz: f32, margin: f32) -> Option<(f32, Vec3)> {
        if !wx.is_finite() || !wz.is_finite() {
            return None;
        }
        if wx < self.world_aabb_min.x - margin
            || wx > self.world_aabb_max.x + margin
            || wz < self.world_aabb_min.z - margin
            || wz > self.world_aabb_max.z + margin
        {
            return None;
        }
        if self.is_tilted {
            let hit = TerrainComp::raycast_with_grid(
                &self.grid,
                self.global,
                Vec3::new(wx, self.world_aabb_max.y + 4.0, wz),
                Vec3::NEG_Y,
                (self.world_aabb_max.y - self.world_aabb_min.y).abs() + 10.0,
            )?;
            let n = Vec3::from(hit.normal).normalize_or_zero();
            return Some((
                hit.position[1],
                if n.is_finite() && n.length_squared() > 0.25 { n } else { Vec3::Y },
            ));
        }
        let loc = self.inv_global.transform_point3(Vec3::new(wx, 0.0, wz));
        let ox = self.grid.origin_x();
        let oz = self.grid.origin_z();
        let max_x = ox + self.grid.world_size_x();
        let max_z = oz + self.grid.world_size_z();
        let cx = loc.x.clamp(ox, max_x);
        let cz = loc.z.clamp(oz, max_z);
        let h = self.grid.sample_height(cx, cz);
        let wp = self.global.transform_point3(Vec3::new(cx, h, cz));
        let edge_dist = (wx - wp.x).hypot(wz - wp.z);
        if edge_dist > margin {
            return None;
        }
        let ln = self.grid.sample_normal(cx, cz);
        let wn = self
            .inv_global
            .transpose()
            .transform_vector3(ln)
            .normalize_or_zero();
        Some((
            wp.y,
            if wn.is_finite() && wn.length_squared() > 0.25 { wn } else { Vec3::Y },
        ))
    }
}

#[derive(Clone, Debug)]
pub struct SdfColliderNode {
    pub entity_id: u64,
    pub shape: SdfShape,
    pub op: CsgOp,
    pub modifiers: Vec<SdfModifier>,
    pub pos: [f32; 3],
    pub rot_deg: [f32; 3],
    pub scale: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct SdfGroupCollider {
    /// Root owner entity ID (used for `ignore_root` self-collision skipping).
    pub root_entity_id: u64,
    /// Ordered CSG nodes (1 node for standalone SDF, N nodes for a `CsgGroupComp`).
    pub nodes: Vec<SdfColliderNode>,
    pub world_aabb_min: Vec3,
    pub world_aabb_max: Vec3,
}

impl SdfGroupCollider {
    pub fn from_nodes(root_entity_id: u64, nodes: Vec<SdfColliderNode>) -> Option<Self> {
        if nodes.is_empty() {
            return None;
        }
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut smooth_bulge = 0.0f32;
        for (i, n) in nodes.iter().enumerate() {
            // Node i == 0 is always the base solid regardless of its CsgOp; only skip cutters for i > 0!
            if i > 0 && matches!(n.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. }) {
                continue;
            }
            if let CsgOp::SmoothUnion { k } = n.op {
                if k.is_finite() {
                    smooth_bulge = smooth_bulge.max(k.clamp(0.0, 4.0) * 0.25);
                }
            }
            let ext = bounds_with_modifiers(&n.shape, &n.modifiers);
            let s = Vec3::from(n.scale).abs().max(Vec3::splat(1e-3));
            let c = Vec3::from(n.pos);
            let q = glam::Quat::from_euler(
                glam::EulerRot::YXZ,
                safe_f32(n.rot_deg[1], 0.0).to_radians(),
                safe_f32(n.rot_deg[0], 0.0).to_radians(),
                safe_f32(n.rot_deg[2], 0.0).to_radians(),
            );
            let rot_mat = glam::Mat3::from_quat(q);
            // Exact tight world AABB of the rotated & scaled OBB (`|R| * (ext * s)`)
            let he = ext * s;
            let world_he = Vec3::new(
                rot_mat.x_axis.x.abs() * he.x + rot_mat.y_axis.x.abs() * he.y + rot_mat.z_axis.x.abs() * he.z,
                rot_mat.x_axis.y.abs() * he.x + rot_mat.y_axis.y.abs() * he.y + rot_mat.z_axis.y.abs() * he.z,
                rot_mat.x_axis.z.abs() * he.x + rot_mat.y_axis.z.abs() * he.y + rot_mat.z_axis.z.abs() * he.z,
            ) + Vec3::splat(0.12);
            if c.is_finite() && world_he.is_finite() {
                bmin = bmin.min(c - world_he);
                bmax = bmax.max(c + world_he);
            }
        }
        if !bmin.is_finite() || !bmax.is_finite() {
            return None;
        }
        if smooth_bulge > 0.0 {
            bmin -= Vec3::splat(smooth_bulge);
            bmax += Vec3::splat(smooth_bulge);
        }
        Some(Self {
            root_entity_id,
            nodes,
            world_aabb_min: bmin,
            world_aabb_max: bmax,
        })
    }

    /// Evaluate one SDF node's signed distance in true world Euclidean units (exact even under
    /// extreme non-uniform scale like `[20, 0.5, 20]` by projecting onto the local iso-surface!).
    fn eval_node_world_distance(n: &SdfColliderNode, p: Vec3) -> f32 {
        let s = Vec3::new(
            safe_f32(n.scale[0], 1.0).abs().max(1e-4),
            safe_f32(n.scale[1], 1.0).abs().max(1e-4),
            safe_f32(n.scale[2], 1.0).abs().max(1e-4),
        );
        let min_s = s.x.min(s.y).min(s.z);
        let max_s = s.x.max(s.y).max(s.z);
        let (local, _) = world_to_local(p, Vec3::from(n.pos), n.rot_deg, [s.x, s.y, s.z]);
        let d_local = eval_shape_with_modifiers(&n.shape, &n.modifiers, local);
        if !d_local.is_finite() {
            return 1.0e6;
        }
        // Fast path for uniform scale (exact Euclidean directly)
        if (max_s - min_s) <= 1e-3 * max_s {
            return d_local * min_s;
        }
        // Non-uniform scale: project `local` along local gradient onto the local zero-isosurface,
        // then measure true world-space distance `|(local - surf_l) * s|`!
        let eps = 2e-3;
        let gx = eval_shape_with_modifiers(&n.shape, &n.modifiers, local + Vec3::X * eps)
            - eval_shape_with_modifiers(&n.shape, &n.modifiers, local - Vec3::X * eps);
        let gy = eval_shape_with_modifiers(&n.shape, &n.modifiers, local + Vec3::Y * eps)
            - eval_shape_with_modifiers(&n.shape, &n.modifiers, local - Vec3::Y * eps);
        let gz = eval_shape_with_modifiers(&n.shape, &n.modifiers, local + Vec3::Z * eps)
            - eval_shape_with_modifiers(&n.shape, &n.modifiers, local - Vec3::Z * eps);
        let g = Vec3::new(gx, gy, gz);
        let glen = g.length();
        if g.is_finite() && glen > 1e-5 {
            let ln = g / glen;
            // Local displacement to surface is `ln * d_local`; world displacement scales each local axis by `s`!
            let world_delta = (ln * d_local) * s;
            let wd = world_delta.length();
            if d_local < 0.0 { -wd } else { wd }
        } else {
            d_local * min_s
        }
    }

    /// Evaluate combined signed distance of this SDF/CSG group at world coordinate `p` in world units.
    pub fn eval_distance_raw(&self, p: Vec3) -> f32 {
        let mut dist = f32::INFINITY;
        for (i, n) in self.nodes.iter().enumerate() {
            let d = Self::eval_node_world_distance(n, p);
            if i == 0 {
                dist = d;
                continue;
            }
            match n.op {
                CsgOp::Union => dist = dist.min(d),
                CsgOp::Subtract => dist = dist.max(-d),
                CsgOp::Intersect => dist = dist.max(d),
                CsgOp::SmoothUnion { k } => dist = smooth_min(dist, d, k).0,
                CsgOp::SmoothSubtract { k } => dist = smooth_sub(dist, d, k),
                CsgOp::SmoothIntersect { k } => dist = smooth_intersect(dist, d, k).0,
            }
        }
        dist
    }

    /// Compute gradient-normalized world Euclidean distance & outward unit normal.
    pub fn eval_world_distance_and_normal(&self, p: Vec3) -> (f32, Vec3) {
        let d_world = self.eval_distance_raw(p);
        if !d_world.is_finite() {
            return (1.0e6, Vec3::Y);
        }
        let eps = 2e-3;
        let gx = (self.eval_distance_raw(p + Vec3::X * eps)
            - self.eval_distance_raw(p - Vec3::X * eps))
            / (2.0 * eps);
        let gy = (self.eval_distance_raw(p + Vec3::Y * eps)
            - self.eval_distance_raw(p - Vec3::Y * eps))
            / (2.0 * eps);
        let gz = (self.eval_distance_raw(p + Vec3::Z * eps)
            - self.eval_distance_raw(p - Vec3::Z * eps))
            / (2.0 * eps);
        let grad = Vec3::new(gx, gy, gz);
        let glen = grad.length();
        if grad.is_finite() && glen > 1e-4 {
            let n = grad / glen;
            // For Lipschitz-compressed modifiers (Twist/Bend/DisplaceNoise), normalizing when glen > 1.0
            // keeps distance conservative; for non-uniform scale `d_world` is already true world Euclidean!
            let d_corr = if glen > 1.05 { d_world / glen.min(10.0) } else { d_world };
            (d_corr, n)
        } else {
            (d_world, Vec3::Y)
        }
    }

    pub fn eval_normal(&self, p: Vec3) -> Vec3 {
        self.eval_world_distance_and_normal(p).1
    }

    #[inline]
    pub fn aabb_intersects_sphere(&self, p: Vec3, radius: f32) -> bool {
        p.x >= self.world_aabb_min.x - radius
            && p.x <= self.world_aabb_max.x + radius
            && p.y >= self.world_aabb_min.y - radius
            && p.y <= self.world_aabb_max.y + radius
            && p.z >= self.world_aabb_min.z - radius
            && p.z <= self.world_aabb_max.z + radius
    }

    #[inline]
    pub fn has_modifiers(&self) -> bool {
        self.nodes.iter().any(|n| !n.modifiers.is_empty())
    }
}

#[derive(Clone, Debug)]
pub struct VoxelCollider {
    pub entity_id: u64,
    pub global: Mat4,
    pub inv_global: Mat4,
    pub volume: Arc<VoxelVolume>,
    pub world_aabb_min: Vec3,
    pub world_aabb_max: Vec3,
}

impl VoxelCollider {
    /// Construct a `VoxelCollider` sharing an existing `Arc<VoxelVolume>` (zero deep cloning).
    pub fn from_arc(entity_id: u64, global: Mat4, volume: Arc<VoxelVolume>) -> Option<Self> {
        if !global.is_finite() || global.determinant().abs() <= 1e-8 {
            return None;
        }
        let (lmin, lmax) = volume.solid_local_bounds()?;
        let corners = [
            Vec3::new(lmin.x, lmin.y, lmin.z),
            Vec3::new(lmax.x, lmin.y, lmin.z),
            Vec3::new(lmin.x, lmax.y, lmin.z),
            Vec3::new(lmax.x, lmax.y, lmin.z),
            Vec3::new(lmin.x, lmin.y, lmax.z),
            Vec3::new(lmax.x, lmin.y, lmax.z),
            Vec3::new(lmin.x, lmax.y, lmax.z),
            Vec3::new(lmax.x, lmax.y, lmax.z),
        ];
        let mut wmin = Vec3::splat(f32::INFINITY);
        let mut wmax = Vec3::splat(f32::NEG_INFINITY);
        for c in corners {
            let wp = global.transform_point3(c);
            if wp.is_finite() {
                wmin = wmin.min(wp);
                wmax = wmax.max(wp);
            }
        }
        if !wmin.is_finite() || !wmax.is_finite() {
            return None;
        }
        Some(Self {
            entity_id,
            global,
            inv_global: global.inverse(),
            volume,
            world_aabb_min: wmin,
            world_aabb_max: wmax,
        })
    }

    pub fn new(entity_id: u64, global: Mat4, volume: VoxelVolume) -> Option<Self> {
        Self::from_arc(entity_id, global, Arc::new(volume))
    }

    #[inline]
    pub fn aabb_intersects_sphere(&self, p: Vec3, radius: f32) -> bool {
        p.x >= self.world_aabb_min.x - radius
            && p.x <= self.world_aabb_max.x + radius
            && p.y >= self.world_aabb_min.y - radius
            && p.y <= self.world_aabb_max.y + radius
            && p.z >= self.world_aabb_min.z - radius
            && p.z <= self.world_aabb_max.z + radius
    }
}

/// Snapshot of active static colliders + chemistry hazard grids used by KCC and NavGrid.
#[derive(Clone, Debug, Default)]
pub struct GameplayCollisionWorld {
    pub terrains: Vec<TerrainCollider>,
    pub sdf_groups: Vec<SdfGroupCollider>,
    pub voxels: Vec<VoxelCollider>,
    pub chem_grids: Vec<EnvironmentFieldGrid>,
}

impl GameplayCollisionWorld {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sample chemistry hazards at world `(wx, wz)` across all active `EnvironmentFieldGrid`s.
    pub fn sample_chem_hazard(&self, wx: f32, wz: f32) -> ChemHazardInfo {
        if !wx.is_finite() || !wz.is_finite() || self.chem_grids.is_empty() {
            return ChemHazardInfo::default();
        }
        let mut info = ChemHazardInfo::default();
        for g in &self.chem_grids {
            let s = g.sample_world(wx, wz);
            if !s.in_bounds {
                continue;
            }
            let c = s.cell;
            let heat_fire = ((c.temperature - 120.0) / 300.0).clamp(0.0, 1.0);
            info.fire = info.fire.max(c.burn.clamp(0.0, 1.0)).max(heat_fire);
            info.frost = info.frost.max(c.frost.clamp(0.0, 1.0));
            info.moisture = info.moisture.max(c.moisture.clamp(0.0, 1.0));
            info.charge = info.charge.max(c.charge.clamp(0.0, 1.0));
            info.oil = info.oil.max(c.oil.clamp(0.0, 1.0));
        }
        info.hazard_score =
            info.fire * 2.5 + info.charge * 1.8 + info.frost * 0.75 + info.oil * 0.35;
        let slow = (info.moisture * 0.25 + info.frost * 0.30).clamp(0.0, 0.50);
        info.speed_mult = (1.0 - slow).clamp(0.45, 1.05);
        info.friction_mult = if info.frost > 0.25 {
            (1.0 - info.frost * 0.80).clamp(0.18, 1.0)
        } else if info.oil > 0.35 {
            (1.0 - info.oil * 0.45).clamp(0.45, 1.0)
        } else {
            1.0
        };
        info
    }

    /// Compute the deepest penetration contact between a vertical capsule (`foot_pos` at bottom,
    /// `radius`, `height`) and the 3-source world (Terrain + SDF/CSG + DestructibleVoxel).
    pub fn capsule_penetration(
        &self,
        foot_pos: Vec3,
        radius: f32,
        height: f32,
        ignore_root: Option<u64>,
    ) -> Option<ContactHit> {
        if !foot_pos.is_finite() {
            return None;
        }
        let r = safe_f32(radius, 0.32).clamp(0.05, 4.0);
        let h = safe_f32(height, 1.35).clamp(r * 2.0, 12.0);
        let p0 = foot_pos + Vec3::Y * r;
        let p1 = foot_pos + Vec3::Y * (h - r);
        let cap_min = Vec3::new(foot_pos.x - r, foot_pos.y, foot_pos.z - r);
        let cap_max = Vec3::new(foot_pos.x + r, foot_pos.y + h, foot_pos.z + r);

        let mut best: Option<ContactHit> = None;
        let mut consider = |hit: ContactHit| {
            if hit.depth > 1e-5
                && hit.depth.is_finite()
                && hit.normal.is_finite()
                && hit.normal.length_squared() > 0.25
            {
                if best.as_ref().map(|b| hit.depth > b.depth).unwrap_or(true) {
                    best = Some(hit);
                }
            }
        };

        // 1. Pre-materialized Terrain heightfield collision (center + 4 perimeter points)
        for tc in &self.terrains {
            if Some(tc.entity_id) == ignore_root {
                continue;
            }
            if !aabb_overlaps(cap_min, cap_max, tc.world_aabb_min - Vec3::splat(0.1), tc.world_aabb_max + Vec3::splat(0.1)) {
                continue;
            }
            let offsets = [
                (0.0f32, 0.0f32),
                (r * 0.72, 0.0),
                (-r * 0.72, 0.0),
                (0.0, r * 0.72),
                (0.0, -r * 0.72),
            ];
            for (ox, oz) in offsets {
                let wx = foot_pos.x + ox;
                let wz = foot_pos.z + oz;
                let Some((th, tn)) = tc.sample_height_normal(wx, wz, 0.05) else {
                    continue;
                };
                let radial_sq = ox * ox + oz * oz;
                let cap_bottom_at_offset = p0.y - (r * r - radial_sq).max(0.0).sqrt();
                let pen = th - cap_bottom_at_offset;
                if pen > 1e-5 && pen < h + 2.0 {
                    consider(ContactHit {
                        normal: tn,
                        depth: pen * tn.y.clamp(0.35, 1.0),
                        point: Vec3::new(wx, th, wz),
                        entity_id: tc.entity_id,
                        source: SurfaceSource::Terrain,
                    });
                }
            }
        }

        // 2. Analytic SDF & CSG groups (gradient-normalized exact world Euclidean distance!)
        let spine_pts = [p0, p0.lerp(p1, 0.35), p0.lerp(p1, 0.70), p1];
        for grp in &self.sdf_groups {
            if Some(grp.root_entity_id) == ignore_root {
                continue;
            }
            if !aabb_overlaps(cap_min, cap_max, grp.world_aabb_min, grp.world_aabb_max) {
                continue;
            }
            let has_mods = grp.has_modifiers();
            let raw_reject = if has_mods { r * 10.0 } else { r };
            for &sp in &spine_pts {
                if !grp.aabb_intersects_sphere(sp, r) {
                    continue;
                }
                let d_raw = grp.eval_distance_raw(sp);
                if !d_raw.is_finite() || d_raw >= raw_reject {
                    continue;
                }
                let (d_euclid, n) = grp.eval_world_distance_and_normal(sp);
                if d_euclid.is_finite() && d_euclid < r {
                    let depth = r - d_euclid;
                    consider(ContactHit {
                        normal: n,
                        depth,
                        point: sp - n * d_euclid,
                        entity_id: grp.root_entity_id,
                        source: SurfaceSource::Sdf,
                    });
                }
            }
        }

        // 3. DestructibleVoxelComp solid voxel cells (world-space exact AABB vs capsule segment!)
        for vc in &self.voxels {
            if Some(vc.entity_id) == ignore_root {
                continue;
            }
            if !aabb_overlaps(cap_min, cap_max, vc.world_aabb_min, vc.world_aabb_max) {
                continue;
            }
            if let Some(hit) = capsule_vs_voxel_collider(vc, p0, p1, r) {
                consider(hit);
            }
        }

        best
    }

    /// Downward ground probe from `foot_pos` up to `max_dist` below feet (checks Terrain, SDF, Voxel).
    /// Accounts for capsule bottom hemisphere curvature on perimeter offsets so characters never
    /// float in mid-air above walkable slopes!
    pub fn ground_probe(
        &self,
        foot_pos: Vec3,
        radius: f32,
        max_dist: f32,
        ignore_root: Option<u64>,
    ) -> Option<GroundHit> {
        if !foot_pos.is_finite() {
            return None;
        }
        let r = safe_f32(radius, 0.32).clamp(0.05, 4.0);
        let dist = safe_f32(max_dist, 0.30).clamp(0.02, 10.0);
        let y_hi = foot_pos.y + 0.12;
        let y_lo = foot_pos.y - dist;

        let mut best: Option<GroundHit> = None;
        let mut consider = |hit: GroundHit| {
            if hit.y.is_finite()
                && hit.y <= y_hi
                && hit.y >= y_lo
                && hit.normal.is_finite()
                && hit.normal.y > 0.05
            {
                if best.as_ref().map(|b| hit.y > b.y).unwrap_or(true) {
                    best = Some(hit);
                }
            }
        };

        // 1. Pre-materialized Terrain
        for tc in &self.terrains {
            if Some(tc.entity_id) == ignore_root {
                continue;
            }
            if let Some((th, tn)) = tc.sample_height_normal(foot_pos.x, foot_pos.z, r * 0.85) {
                consider(GroundHit {
                    y: th,
                    normal: tn,
                    entity_id: tc.entity_id,
                    source: SurfaceSource::Terrain,
                });
            }
        }

        // 2. SDF / CSG vertical probe across capsule XZ footprint (subtracting hemisphere lift!)
        let probe_min = Vec3::new(foot_pos.x - r, y_lo - 0.1, foot_pos.z - r);
        let probe_max = Vec3::new(foot_pos.x + r, y_hi + r + 0.1, foot_pos.z + r);
        let sdf_offsets = [
            (0.0f32, 0.0f32),
            (r * 0.65, 0.0),
            (-r * 0.65, 0.0),
            (0.0, r * 0.65),
            (0.0, -r * 0.65),
        ];
        for grp in &self.sdf_groups {
            if Some(grp.root_entity_id) == ignore_root {
                continue;
            }
            if !aabb_overlaps(probe_min, probe_max, grp.world_aabb_min, grp.world_aabb_max) {
                continue;
            }
            let has_mods = grp.has_modifiers();
            for (ox, oz) in sdf_offsets {
                let px = foot_pos.x + ox;
                let pz = foot_pos.z + oz;
                if px < grp.world_aabb_min.x - 0.05
                    || px > grp.world_aabb_max.x + 0.05
                    || pz < grp.world_aabb_min.z - 0.05
                    || pz > grp.world_aabb_max.z + 0.05
                {
                    continue;
                }
                // Hemisphere rise at radial offset `(ox, oz)` relative to capsule bottom
                let lift = r - (r * r - ox * ox - oz * oz).max(0.0).sqrt();
                let start_y = y_hi + lift;
                let mut y = start_y;
                let mut hit_y: Option<f32> = None;
                for iter in 0..24 {
                    let p = Vec3::new(px, y, pz);
                    let d = if has_mods {
                        grp.eval_world_distance_and_normal(p).0
                    } else {
                        grp.eval_distance_raw(p)
                    };
                    if !d.is_finite() {
                        break;
                    }
                    // Reject probe if starting strictly buried inside a solid overhang/wall
                    if iter == 0 && d < -0.025 {
                        break;
                    }
                    if d <= 0.008 {
                        // First-order Newton polish to exact zero crossing
                        let refined = y - d;
                        hit_y = Some(refined);
                        break;
                    }
                    y -= d.max(0.015);
                    if y < y_lo + lift {
                        break;
                    }
                }
                if let Some(hy) = hit_y {
                    let n = grp.eval_normal(Vec3::new(px, hy, pz));
                    // Subtract hemisphere lift on slopes so perimeter doesn't float capsule above ramp;
                    // for horizontal flats (`n.y > 0.995`), exact ledge top `hy` supports the capsule edge!
                    let eff_y = if n.y < 0.995 { hy - lift } else { hy };
                    consider(GroundHit {
                        y: eff_y,
                        normal: n,
                        entity_id: grp.root_entity_id,
                        source: SurfaceSource::Sdf,
                    });
                }
            }
        }

        // 3. DestructibleVoxel exact 3D Amanatides-Woo DDA probe across capsule XZ footprint
        for vc in &self.voxels {
            if Some(vc.entity_id) == ignore_root {
                continue;
            }
            if !aabb_overlaps(probe_min, probe_max, vc.world_aabb_min, vc.world_aabb_max) {
                continue;
            }
            let offsets = [
                (0.0f32, 0.0f32),
                (r * 0.55, 0.0),
                (-r * 0.55, 0.0),
                (0.0, r * 0.55),
                (0.0, -r * 0.55),
            ];
            for (ox, oz) in offsets {
                let px = foot_pos.x + ox;
                let pz = foot_pos.z + oz;
                if px < vc.world_aabb_min.x - 0.05
                    || px > vc.world_aabb_max.x + 0.05
                    || pz < vc.world_aabb_min.z - 0.05
                    || pz > vc.world_aabb_max.z + 0.05
                {
                    continue;
                }
                let lift = r - (r * r - ox * ox - oz * oz).max(0.0).sqrt();
                if let Some((vy, vn)) = probe_voxel_ray_top(
                    vc,
                    px,
                    pz,
                    y_lo + lift,
                    y_hi + lift,
                ) {
                    let eff_y = if vn.y < 0.995 { vy - lift } else { vy };
                    consider(GroundHit {
                        y: eff_y,
                        normal: vn,
                        entity_id: vc.entity_id,
                        source: SurfaceSource::DestructibleVoxel,
                    });
                }
            }
        }

        best
    }

    /// Discover up to `MAX_SURFACES_PER_XZ` vertically separated walkable surfaces at `(wx, wz)`
    /// (handles multi-level overpasses, tilted voxel bridges, and multi-story watchtowers!).
    pub fn sample_walkable_surfaces_at_xz(
        &self,
        wx: f32,
        wz: f32,
        agent_radius: f32,
        agent_height: f32,
        max_slope_cos: f32,
        ignore_root: Option<u64>,
    ) -> Vec<WalkableSurface> {
        if !wx.is_finite() || !wz.is_finite() {
            return Vec::new();
        }
        let r = safe_f32(agent_radius, 0.35).clamp(0.08, 2.5);
        let h = safe_f32(agent_height, 1.35).clamp(r * 2.0, 8.0);
        let slope_cos = safe_f32(max_slope_cos, 0.707).clamp(0.1, 0.999);

        let mut candidates: Vec<(f32, Vec3, u64, SurfaceSource)> = Vec::new();

        // 1. Pre-materialized Terrain surface
        for tc in &self.terrains {
            if Some(tc.entity_id) == ignore_root {
                continue;
            }
            if let Some((th, tn)) = tc.sample_height_normal(wx, wz, 0.05) {
                if tn.y >= slope_cos {
                    candidates.push((th, tn, tc.entity_id, SurfaceSource::Terrain));
                }
            }
        }

        // 2. DestructibleVoxel multi-layer top faces via exact 3D Amanatides-Woo DDA along `(wx, *, wz)`!
        for vc in &self.voxels {
            if Some(vc.entity_id) == ignore_root {
                continue;
            }
            if wx < vc.world_aabb_min.x - 0.05
                || wx > vc.world_aabb_max.x + 0.05
                || wz < vc.world_aabb_min.z - 0.05
                || wz > vc.world_aabb_max.z + 0.05
            {
                continue;
            }
            collect_voxel_ray_surfaces(vc, wx, wz, slope_cos, &mut candidates);
        }

        // 3. SDF / CSG top surfaces via vertical scan + bisection inside each group's Y range
        for grp in &self.sdf_groups {
            if Some(grp.root_entity_id) == ignore_root {
                continue;
            }
            if wx < grp.world_aabb_min.x - 0.05
                || wx > grp.world_aabb_max.x + 0.05
                || wz < grp.world_aabb_min.z - 0.05
                || wz > grp.world_aabb_max.z + 0.05
            {
                continue;
            }
            let y_min = grp.world_aabb_min.y - 0.05;
            let y_max = grp.world_aabb_max.y + 0.10;
            let span = (y_max - y_min).max(0.05);
            let steps = ((span / 0.22).ceil() as usize).clamp(4, 64);
            let dy = span / steps as f32;
            let mut prev_y = y_max;
            let mut prev_d = grp.eval_distance_raw(Vec3::new(wx, prev_y, wz));
            for i in 1..=steps {
                let cur_y = y_max - dy * i as f32;
                let cur_d = grp.eval_distance_raw(Vec3::new(wx, cur_y, wz));
                if prev_d.is_finite() && cur_d.is_finite() && prev_d > 0.0 && cur_d <= 0.0 {
                    let mut lo = cur_y;
                    let mut hi = prev_y;
                    for _ in 0..6 {
                        let mid = 0.5 * (lo + hi);
                        if grp.eval_distance_raw(Vec3::new(wx, mid, wz)) <= 0.0 {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let hy = 0.5 * (lo + hi);
                    let n = grp.eval_normal(Vec3::new(wx, hy, wz));
                    if n.y >= slope_cos {
                        candidates.push((hy, n, grp.root_entity_id, SurfaceSource::Sdf));
                    }
                }
                prev_y = cur_y;
                prev_d = cur_d;
            }
        }

        // Sort ascending by height and deduplicate surfaces closer than 0.22m (keep highest)
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f32, Vec3, u64, SurfaceSource)> = Vec::new();
        for c in candidates {
            if let Some(last) = merged.last_mut() {
                if (c.0 - last.0).abs() < 0.22 {
                    if c.0 >= last.0 {
                        *last = c;
                    }
                    continue;
                }
            }
            merged.push(c);
        }

        // Filter by capsule headroom clearance: check if standing capsule slightly above `y` penetrates walls/ceilings!
        let mut out = Vec::new();
        for (y, normal, eid, src) in merged {
            let test_foot = Vec3::new(wx, y + 0.08, wz);
            let test_r = (r * 0.78).max(0.08);
            let test_h = (h - 0.12).max(test_r * 2.0 + 0.05);
            let blocked = self
                .capsule_penetration(test_foot, test_r, test_h, ignore_root)
                .is_some_and(|hit| hit.depth > 0.07);
            if !blocked {
                out.push(WalkableSurface {
                    y,
                    normal,
                    clearance: h,
                    entity_id: eid,
                    source: src,
                });
                if out.len() >= MAX_SURFACES_PER_XZ {
                    break;
                }
            }
        }
        out
    }

    /// 2.5D line-of-sight walkability check between world points `a` and `b` for path string-pulling.
    /// Enforces `max_slope_cos` at every sample so string-pulling never shortcuts across unwalkable cliffs!
    #[allow(clippy::too_many_arguments)]
    pub fn line_of_sight_25d(
        &self,
        a: Vec3,
        b: Vec3,
        radius: f32,
        height: f32,
        max_step: f32,
        max_drop: f32,
        max_slope_cos: f32,
        ignore_root: Option<u64>,
    ) -> bool {
        if !a.is_finite() || !b.is_finite() {
            return false;
        }
        let horiz_dist = (b.x - a.x).hypot(b.z - a.z);
        if horiz_dist < 1e-3 {
            return (b.y - a.y).abs() <= max_step.max(max_drop);
        }
        let step_len = (radius * 0.65).clamp(0.14, 0.45);
        let raw_samples = (horiz_dist / step_len).ceil() as usize;
        // Refuse overly long unchecked leaps rather than under-sampling through thin walls!
        if raw_samples > 128 {
            return false;
        }
        let samples = raw_samples.max(2);
        let slope_cos = safe_f32(max_slope_cos, 0.707).clamp(0.1, 0.999);
        let mut cur_y = a.y;
        let test_r = (radius * 0.80).max(0.08);
        let test_h = (height - 0.14).max(test_r * 2.0 + 0.05);
        for i in 1..=samples {
            let t = i as f32 / samples as f32;
            let wx = a.x + (b.x - a.x) * t;
            let wz = a.z + (b.z - a.z) * t;
            let Some(gh) = self.ground_probe(
                Vec3::new(wx, cur_y + max_step, wz),
                radius * 0.65,
                max_step + max_drop + 0.15,
                ignore_root,
            ) else {
                return false;
            };
            if gh.normal.y < slope_cos {
                return false;
            }
            let dy = gh.y - cur_y;
            if dy > max_step + 0.04 || dy < -(max_drop + 0.04) {
                return false;
            }
            let foot = Vec3::new(wx, gh.y + 0.08, wz);
            if self
                .capsule_penetration(foot, test_r, test_h, ignore_root)
                .is_some_and(|hit| hit.depth > 0.06)
            {
                return false;
            }
            cur_y = gh.y;
        }
        (cur_y - b.y).abs() <= max_step + 0.20
    }
}

#[inline]
fn aabb_overlaps(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> bool {
    a_min.x <= b_max.x
        && a_max.x >= b_min.x
        && a_min.y <= b_max.y
        && a_max.y >= b_min.y
        && a_min.z <= b_max.z
        && a_max.z >= b_min.z
}

fn closest_point_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom <= 1e-8 {
        return a;
    }
    let t = (p - a).dot(ab) / denom;
    a + ab * t.clamp(0.0, 1.0)
}

/// Exact world-space distance & normal between vertical capsule segment and solid voxel cells
/// (immune to non-uniform scale forcefield inflation!).
fn capsule_vs_voxel_collider(
    vc: &VoxelCollider,
    world_p0: Vec3,
    world_p1: Vec3,
    world_r: f32,
) -> Option<ContactHit> {
    let lp0 = vc.inv_global.transform_point3(world_p0);
    let lp1 = vc.inv_global.transform_point3(world_p1);
    if !lp0.is_finite() || !lp1.is_finite() {
        return None;
    }
    let sx = vc.global.x_axis.truncate().length().max(1e-3);
    let sy = vc.global.y_axis.truncate().length().max(1e-3);
    let sz = vc.global.z_axis.truncate().length().max(1e-3);
    // Per-axis local expansion prevents over-scanning and non-uniform scale inflation!
    let lr_axis = Vec3::new(world_r / sx, world_r / sy, world_r / sz);

    let vs = vc.volume.voxel_size;
    if !vs.is_finite() || vs <= 1e-4 {
        return None;
    }
    let lmin = lp0.min(lp1) - lr_axis;
    let lmax = lp0.max(lp1) + lr_axis;
    let hx = 0.5 * vc.volume.dims[0] as f32;
    let hz = 0.5 * vc.volume.dims[2] as f32;

    let rx0 = (lmin.x / vs + hx).floor() as i64;
    let rx1 = (lmax.x / vs + hx).floor() as i64;
    let ry0 = (lmin.y / vs).floor() as i64;
    let ry1 = (lmax.y / vs).floor() as i64;
    let rz0 = (lmin.z / vs + hz).floor() as i64;
    let rz1 = (lmax.z / vs + hz).floor() as i64;

    if rx1 < 0
        || ry1 < 0
        || rz1 < 0
        || rx0 >= vc.volume.dims[0] as i64
        || ry0 >= vc.volume.dims[1] as i64
        || rz0 >= vc.volume.dims[2] as i64
    {
        return None;
    }

    let ix0 = rx0.clamp(0, vc.volume.dims[0] as i64 - 1) as u32;
    let ix1 = rx1.clamp(0, vc.volume.dims[0] as i64 - 1) as u32;
    let iy0 = ry0.clamp(0, vc.volume.dims[1] as i64 - 1) as u32;
    let iy1 = ry1.clamp(0, vc.volume.dims[1] as i64 - 1) as u32;
    let iz0 = rz0.clamp(0, vc.volume.dims[2] as i64 - 1) as u32;
    let iz1 = rz1.clamp(0, vc.volume.dims[2] as i64 - 1) as u32;

    let half = Vec3::splat(0.5 * vs);
    let mut best: Option<ContactHit> = None;

    for iz in iz0..=iz1 {
        for iy in iy0..=iy1 {
            for ix in ix0..=ix1 {
                if !vc.volume.get(ix, iy, iz).is_solid() {
                    continue;
                }
                let center = vc.volume.voxel_center_local(ix, iy, iz);
                let bmin = center - half;
                let bmax = center + half;
                let mut seg_pt = closest_point_on_segment(lp0, lp1, center);
                let box_pt = seg_pt.clamp(bmin, bmax);
                seg_pt = closest_point_on_segment(lp0, lp1, box_pt);
                let box_pt = seg_pt.clamp(bmin, bmax);

                // Evaluate true world-space separation between closest voxel point & world capsule spine!
                let w_box = vc.global.transform_point3(box_pt);
                let w_seg = closest_point_on_segment(world_p0, world_p1, w_box);
                let w_diff = w_seg - w_box;
                let wd2 = w_diff.length_squared();
                if wd2 < world_r * world_r {
                    let (wn, world_depth) = if wd2 > 1e-8 {
                        let wd = wd2.sqrt();
                        (w_diff / wd, world_r - wd)
                    } else {
                        // Spine strictly inside voxel: push out along nearest local face transformed to world
                        let dx = (half.x - (seg_pt.x - center.x).abs()).max(0.0) * sx;
                        let dy = (half.y - (seg_pt.y - center.y).abs()).max(0.0) * sy;
                        let dz = (half.z - (seg_pt.z - center.z).abs()).max(0.0) * sz;
                        let (local_n, face_dist) = if dy <= dx && dy <= dz {
                            let s = if seg_pt.y >= center.y { 1.0 } else { -1.0 };
                            (Vec3::new(0.0, s, 0.0), dy)
                        } else if dx <= dz {
                            let s = if seg_pt.x >= center.x { 1.0 } else { -1.0 };
                            (Vec3::new(s, 0.0, 0.0), dx)
                        } else {
                            let s = if seg_pt.z >= center.z { 1.0 } else { -1.0 };
                            (Vec3::new(0.0, 0.0, s), dz)
                        };
                        let n = vc
                            .inv_global
                            .transpose()
                            .transform_vector3(local_n)
                            .normalize_or_zero();
                        let n = if n.is_finite() && n.length_squared() > 0.25 { n } else { Vec3::Y };
                        (n, world_r + face_dist)
                    };
                    if best.as_ref().map(|b| world_depth > b.depth).unwrap_or(true) {
                        best = Some(ContactHit {
                            normal: wn,
                            depth: world_depth,
                            point: w_box,
                            entity_id: vc.entity_id,
                            source: SurfaceSource::DestructibleVoxel,
                        });
                    }
                }
            }
        }
    }
    best
}

/// Exact 3D Amanatides-Woo DDA along the world vertical ray `(wx, y_hi, wz) -> (wx, y_lo, wz)`
/// through a potentially tilted/non-uniformly scaled `VoxelCollider`.
/// Calls `on_enter(world_y, world_normal)` whenever the downward ray enters a solid voxel from air.
fn trace_voxel_vertical_dda(
    vc: &VoxelCollider,
    wx: f32,
    wz: f32,
    y_lo: f32,
    y_hi: f32,
    mut on_enter: impl FnMut(f32, Vec3) -> bool,
) {
    let vs = vc.volume.voxel_size;
    if !vs.is_finite() || vs <= 1e-4 || y_hi <= y_lo {
        return;
    }
    let l0 = vc.inv_global.transform_point3(Vec3::new(wx, y_hi, wz));
    let l1 = vc.inv_global.transform_point3(Vec3::new(wx, y_lo, wz));
    if !l0.is_finite() || !l1.is_finite() {
        return;
    }
    // Convert to continuous voxel-index coordinates `[0..dims]`
    let hx = 0.5 * vc.volume.dims[0] as f32;
    let hz = 0.5 * vc.volume.dims[2] as f32;
    let g0 = Vec3::new(l0.x / vs + hx, l0.y / vs, l0.z / vs + hz);
    let g1 = Vec3::new(l1.x / vs + hx, l1.y / vs, l1.z / vs + hz);
    let dir = g1 - g0; // Parameterized by t in [0, 1]
    let dmax = Vec3::new(
        vc.volume.dims[0] as f32,
        vc.volume.dims[1] as f32,
        vc.volume.dims[2] as f32,
    );

    // Slab clip t in [0, 1] against grid bounds `[0, dims]`
    let mut t_enter = 0.0f32;
    let mut t_exit = 1.0f32;
    let mut enter_axis = 1i32; // default Y
    let mut enter_sign = 1.0f32;
    for ax in 0..3 {
        let o = g0[ax];
        let d = dir[ax];
        let hi_b = dmax[ax];
        if d.abs() < 1e-8 {
            if o < 0.0 || o > hi_b {
                return;
            }
        } else {
            let t1 = (0.0 - o) / d;
            let t2 = (hi_b - o) / d;
            let (tmin, tmax, sign) = if t1 <= t2 {
                (t1, t2, -1.0f32)
            } else {
                (t2, t1, 1.0f32)
            };
            if tmin > t_enter {
                t_enter = tmin;
                enter_axis = ax as i32;
                enter_sign = sign;
            }
            t_exit = t_exit.min(tmax);
            if t_enter > t_exit {
                return;
            }
        }
    }

    // Start DDA slightly past `t_enter` to land cleanly inside the first grid cell
    let t_start = (t_enter + 1e-5).min(t_exit);
    let start_g = g0 + dir * t_start;
    let mut ix = (start_g.x.floor() as i64).clamp(0, vc.volume.dims[0] as i64 - 1);
    let mut iy = (start_g.y.floor() as i64).clamp(0, vc.volume.dims[1] as i64 - 1);
    let mut iz = (start_g.z.floor() as i64).clamp(0, vc.volume.dims[2] as i64 - 1);

    let step_x: i64 = if dir.x > 0.0 { 1 } else if dir.x < 0.0 { -1 } else { 0 };
    let step_y: i64 = if dir.y > 0.0 { 1 } else if dir.y < 0.0 { -1 } else { 0 };
    let step_z: i64 = if dir.z > 0.0 { 1 } else if dir.z < 0.0 { -1 } else { 0 };

    let next_t = |coord: f32, idx: i64, d: f32, step: i64| -> (f32, f32) {
        if step == 0 || d.abs() < 1e-8 {
            (f32::INFINITY, f32::INFINITY)
        } else {
            let next_b = if step > 0 { (idx + 1) as f32 } else { idx as f32 };
            ((next_b - coord) / d, (1.0 / d.abs()))
        }
    };

    let (mut t_max_x, t_delta_x) = next_t(g0.x, ix, dir.x, step_x);
    let (mut t_max_y, t_delta_y) = next_t(g0.y, iy, dir.y, step_y);
    let (mut t_max_z, t_delta_z) = next_t(g0.z, iz, dir.z, step_z);

    let mut cur_t = t_enter;
    let mut prev_solid = false;
    let mut last_local_n = match enter_axis {
        0 => Vec3::new(enter_sign, 0.0, 0.0),
        1 => Vec3::new(0.0, enter_sign, 0.0),
        _ => Vec3::new(0.0, 0.0, enter_sign),
    };

    let max_steps = (vc.volume.dims[0] + vc.volume.dims[1] + vc.volume.dims[2] + 4) as usize;
    for _ in 0..max_steps {
        if ix < 0
            || iy < 0
            || iz < 0
            || ix >= vc.volume.dims[0] as i64
            || iy >= vc.volume.dims[1] as i64
            || iz >= vc.volume.dims[2] as i64
        {
            break;
        }
        let solid = vc.volume.get(ix as u32, iy as u32, iz as u32).is_solid();
        if solid && !prev_solid {
            // Only emit if we entered from outside the grid (t_enter > 0) OR from an air cell inside the grid
            let entered_from_air = cur_t > 0.0 || {
                // Check if ray started at y_hi right on top of solid or buried inside
                let above_y = iy - step_y;
                above_y < 0
                    || above_y >= vc.volume.dims[1] as i64
                    || !vc.volume.get(ix as u32, above_y as u32, iz as u32).is_solid()
            };
            if entered_from_air {
                let wy = y_hi + (y_lo - y_hi) * cur_t.clamp(0.0, 1.0);
                let wn = vc
                    .inv_global
                    .transpose()
                    .transform_vector3(last_local_n)
                    .normalize_or_zero();
                let wn = if wn.is_finite() && wn.length_squared() > 0.25 { wn } else { Vec3::Y };
                if !on_enter(wy, wn) {
                    break;
                }
            }
        }
        prev_solid = solid;

        if t_max_x <= t_max_y && t_max_x <= t_max_z {
            cur_t = t_max_x;
            t_max_x += t_delta_x;
            ix += step_x;
            last_local_n = Vec3::new(-(step_x as f32), 0.0, 0.0);
        } else if t_max_y <= t_max_z {
            cur_t = t_max_y;
            t_max_y += t_delta_y;
            iy += step_y;
            last_local_n = Vec3::new(0.0, -(step_y as f32), 0.0);
        } else {
            cur_t = t_max_z;
            t_max_z += t_delta_z;
            iz += step_z;
            last_local_n = Vec3::new(0.0, 0.0, -(step_z as f32));
        }
        if cur_t > t_exit + 1e-4 {
            break;
        }
    }
}

fn probe_voxel_ray_top(
    vc: &VoxelCollider,
    wx: f32,
    wz: f32,
    y_lo: f32,
    y_hi: f32,
) -> Option<(f32, Vec3)> {
    let mut hit = None;
    trace_voxel_vertical_dda(vc, wx, wz, y_lo, y_hi, |wy, wn| {
        if wy <= y_hi && wy >= y_lo && wn.y > 0.05 {
            hit = Some((wy, wn));
            return false; // First top crossing going downward is the highest!
        }
        true
    });
    hit
}

fn collect_voxel_ray_surfaces(
    vc: &VoxelCollider,
    wx: f32,
    wz: f32,
    slope_cos: f32,
    out: &mut Vec<(f32, Vec3, u64, SurfaceSource)>,
) {
    let y_lo = vc.world_aabb_min.y - 0.1;
    let y_hi = vc.world_aabb_max.y + 0.1;
    trace_voxel_vertical_dda(vc, wx, wz, y_lo, y_hi, |wy, wn| {
        if wy.is_finite() && wn.y >= slope_cos {
            out.push((wy, wn, vc.entity_id, SurfaceSource::DestructibleVoxel));
        }
        true
    });
}
