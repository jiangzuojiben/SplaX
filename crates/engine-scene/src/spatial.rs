use crate::scene_doc::{collect_world_solids, resolve_entity_local_asset};
use engine_assets::asset_server::AssetServer;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    EffectiveActive, EntityId, GlobalTransform, Name, SplatAssetRefComp,
};
use engine_ecs::world::GameWorld;
use engine_splat::sdf::{
    CsgOp, bounds_with_modifiers, eval_shape_with_modifiers, smooth_intersect, smooth_min,
    smooth_sub, world_to_local,
};
use engine_splat::proc_generators::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, VegetationComp,
};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_splat::types::{WorldBuffer, unpack_kind_footprint, unpack_normal_anim};
use engine_terrain::{HeightfieldGrid, TerrainComp};
use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SdfEvalResult {
    pub pos: [f32; 3],
    pub distance: f32,
    pub normal: [f32; 3],
    pub nearest_entity_id: Option<EntityId>,
    pub nearest_entity_name: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RaycastHit {
    pub hit: bool,
    pub distance: f32,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub entity_id: Option<EntityId>,
    pub entity_name: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AabbQueryResult {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub splat_count: usize,
    pub centroid: [f32; 3],
    pub kind_counts: BTreeMap<u16, usize>,
}

fn eval_solids_raw(
    solids: &[(EntityId, String, engine_splat::scene_script::SolidNode)],
    p: Vec3,
) -> (f32, Option<usize>) {
    let mut dist = f32::INFINITY;
    let mut best = None;

    for (i, (_, _, node)) in solids.iter().enumerate() {
        let (local, min_s) = world_to_local(p, Vec3::from(node.pos), node.rot_deg, node.scale);
        let d = eval_shape_with_modifiers(&node.shape, &node.modifiers, local) * min_s;
        if i == 0 {
            dist = d;
            best = Some(0);
            continue;
        }
        match node.op {
            CsgOp::Union => {
                if d < dist {
                    dist = d;
                    best = Some(i);
                }
            }
            CsgOp::Subtract => {
                let neg = -d;
                if neg > dist {
                    dist = neg;
                }
            }
            CsgOp::Intersect => {
                if d > dist {
                    dist = d;
                    best = Some(i);
                }
            }
            CsgOp::SmoothUnion { k } => {
                let (sd, t) = smooth_min(dist, d, k);
                dist = sd;
                if t > 0.5 {
                    best = Some(i);
                }
            }
            CsgOp::SmoothSubtract { k } => {
                dist = smooth_sub(dist, d, k);
            }
            CsgOp::SmoothIntersect { k } => {
                let (sd, t) = smooth_intersect(dist, d, k);
                dist = sd;
                if t > 0.5 {
                    best = Some(i);
                }
            }
        }
    }

    (dist, best)
}

fn estimate_normal_raw(
    solids: &[(EntityId, String, engine_splat::scene_script::SolidNode)],
    pos: Vec3,
) -> Vec3 {
    let eps = 1e-3;
    let nx = eval_solids_raw(solids, pos + Vec3::X * eps).0
        - eval_solids_raw(solids, pos - Vec3::X * eps).0;
    let ny = eval_solids_raw(solids, pos + Vec3::Y * eps).0
        - eval_solids_raw(solids, pos - Vec3::Y * eps).0;
    let nz = eval_solids_raw(solids, pos + Vec3::Z * eps).0
        - eval_solids_raw(solids, pos - Vec3::Z * eps).0;
    let n = Vec3::new(nx, ny, nz).normalize_or_zero();
    if n.length_squared() > 1e-4 { n } else { Vec3::Y }
}

/// Evaluate exact scene SDF distance & normal at world coordinate `pos`
/// (jointly checking both `ProceduralSdfComp` solids and `TerrainComp` heightfields).
pub fn eval_world_sdf(world: &GameWorld, pos: Vec3) -> SdfEvalResult {
    if !pos.is_finite() {
        return SdfEvalResult {
            pos: [0.0; 3],
            distance: 1.0e6,
            normal: [0.0, 1.0, 0.0],
            nearest_entity_id: None,
            nearest_entity_name: None,
        };
    }
    let solids = if world
        .ecs
        .query::<&engine_splat::ProceduralSdfComp>()
        .iter()
        .next()
        .is_some()
    {
        collect_world_solids(world)
    } else {
        Vec::new()
    };
    let mut best_dist = 1.0e6f32;
    let mut best_normal = Vec3::Y;
    let mut best_id: Option<EntityId> = None;
    let mut best_name: Option<String> = None;

    if !solids.is_empty() {
        let (dist, idx) = eval_solids_raw(&solids, pos);
        best_dist = dist;
        best_normal = estimate_normal_raw(&solids, pos);
        if let Some(i) = idx {
            best_id = Some(solids[i].0);
            best_name = Some(solids[i].1.clone());
        }
    }

    // Evaluate active TerrainComp entities via sparse hecs archetype query (sorted by EntityId)
    let mut terrain_q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp, Option<&Name>)>();
    let mut terrains: Vec<(EntityId, Mat4, &TerrainComp, Option<&Name>)> = terrain_q
        .iter()
        .filter_map(|(_, (&id, &eff, &gt, tc, nm))| eff.0.then_some((id, gt.0, tc, nm)))
        .collect();
    terrains.sort_unstable_by_key(|(id, _, _, _)| id.0);
    for (id, global, tc, nm) in terrains {
        let sample = tc.sample_world(global, pos.x, pos.z);
        let n = Vec3::from(sample.normal);
        let horiz = (pos.x - sample.pos[0]).hypot(pos.z - sample.pos[2]);
        let signed_d = if horiz > 1e-4 {
            // Point lies outside the finite terrain XZ footprint: positive Euclidean distance to border!
            horiz.hypot((pos.y - sample.height).max(0.0))
        } else {
            (pos.y - sample.height) * n.y.max(0.25)
        };
        if signed_d.abs() < best_dist.abs() || best_id.is_none() {
            best_dist = signed_d;
            best_normal = n;
            best_id = Some(id);
            best_name = nm
                .map(|n| n.0.clone())
                .or_else(|| Some(format!("Terrain_{}", id.0)));
        }
    }

    SdfEvalResult {
        pos: pos.to_array(),
        distance: best_dist,
        normal: best_normal.to_array(),
        nearest_entity_id: best_id,
        nearest_entity_name: best_name,
    }
}

#[inline]
fn aabb_distance_sq(p: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let clamped = p.clamp(bmin, bmax);
    p.distance_squared(clamped)
}

/// Precomputed per-solid acceleration data (world AABB + inverse transform) stored alongside `WorldSpatialCache::solids`.
#[derive(Copy, Clone, Debug)]
pub struct CachedSolidSpatial {
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub pos: Vec3,
    pub inv_quat: Quat,
    pub inv_scale: Vec3,
    pub min_scale: f32,
    /// `max_scale / min_scale`: bounds worst-case world-to-SDF distance shrinkage under non-uniform scale.
    pub scale_ratio: f32,
    pub smooth_k: f32,
}

impl CachedSolidSpatial {
    fn from_node(node: &engine_splat::scene_script::SolidNode) -> Self {
        let pos = Vec3::from(node.pos);
        let rx = if node.rot_deg[0].is_finite() {
            node.rot_deg[0].to_radians()
        } else {
            0.0
        };
        let ry = if node.rot_deg[1].is_finite() {
            node.rot_deg[1].to_radians()
        } else {
            0.0
        };
        let rz = if node.rot_deg[2].is_finite() {
            node.rot_deg[2].to_radians()
        } else {
            0.0
        };
        let q = Quat::from_euler(EulerRot::YXZ, ry, rx, rz);
        let inv_quat = q.inverse();
        let s = Vec3::from(node.scale).max(Vec3::splat(1e-4));
        let min_scale = s.x.min(s.y.min(s.z));
        let max_scale = s.x.max(s.y.max(s.z));
        let inv_scale = Vec3::ONE / s;
        let scale_ratio = (max_scale / min_scale).max(1.0);
        let smooth_k = match node.op {
            CsgOp::SmoothUnion { k }
            | CsgOp::SmoothSubtract { k }
            | CsgOp::SmoothIntersect { k } => {
                if k.is_finite() {
                    k.clamp(0.0, 4.0)
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };

        let ext =
            bounds_with_modifiers(&node.shape, &node.modifiers).max(node.shape.local_half_extents());
        let rot_mat = Mat3::from_quat(q);
        let he = ext * s;
        let world_he = Vec3::new(
            rot_mat.x_axis.x.abs() * he.x
                + rot_mat.y_axis.x.abs() * he.y
                + rot_mat.z_axis.x.abs() * he.z,
            rot_mat.x_axis.y.abs() * he.x
                + rot_mat.y_axis.y.abs() * he.y
                + rot_mat.z_axis.y.abs() * he.z,
            rot_mat.x_axis.z.abs() * he.x
                + rot_mat.y_axis.z.abs() * he.y
                + rot_mat.z_axis.z.abs() * he.z,
        ) + Vec3::splat(0.05);
        let (aabb_min, aabb_max) = if pos.is_finite() && world_he.is_finite() {
            (pos - world_he, pos + world_he)
        } else {
            (Vec3::splat(-1.0e6), Vec3::splat(1.0e6))
        };

        Self {
            aabb_min,
            aabb_max,
            pos,
            inv_quat,
            inv_scale,
            min_scale,
            scale_ratio,
            smooth_k,
        }
    }

    #[inline]
    fn eval_node(&self, node: &engine_splat::scene_script::SolidNode, p: Vec3) -> f32 {
        let local = (self.inv_quat * (p - self.pos)) * self.inv_scale;
        eval_shape_with_modifiers(&node.shape, &node.modifiers, local) * self.min_scale
    }
}

/// Pre-materialized active terrain entry cached inside `WorldSpatialCache` for zero-alloc per-particle probes.
#[derive(Clone, Debug)]
pub struct CachedTerrainSpatial {
    pub entity_id: EntityId,
    pub global: Mat4,
    pub inv_global: Mat4,
    pub inv_transpose: Mat4,
    pub is_tilted: bool,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub grid: Arc<HeightfieldGrid>,
}

impl CachedTerrainSpatial {
    fn from_comp(entity_id: EntityId, global: Mat4, tc: &TerrainComp) -> Self {
        let (m, inv) = if global.is_finite() && global.determinant().abs() > 1e-8 {
            (global, global.inverse())
        } else {
            (Mat4::IDENTITY, Mat4::IDENTITY)
        };
        let inv_transpose = inv.transpose();
        let is_tilted = m.y_axis.x.abs() > 1e-4 || m.y_axis.z.abs() > 1e-4;
        let grid = Arc::new(tc.grid_cow().into_owned());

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
            let wp = m.transform_point3(c);
            if wp.is_finite() {
                wmin = wmin.min(wp);
                wmax = wmax.max(wp);
            }
        }
        if !wmin.is_finite() || !wmax.is_finite() {
            wmin = Vec3::splat(-1.0e6);
            wmax = Vec3::splat(1.0e6);
        }

        Self {
            entity_id,
            global: m,
            inv_global: inv,
            inv_transpose,
            is_tilted,
            aabb_min: wmin,
            aabb_max: wmax,
            grid,
        }
    }

    /// Zero-allocation signed distance & outward normal to this finite terrain heightfield.
    #[inline]
    fn sample_signed_distance_and_normal(&self, pos: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
        if pos.x < self.aabb_min.x - max_dist
            || pos.x > self.aabb_max.x + max_dist
            || pos.z < self.aabb_min.z - max_dist
            || pos.z > self.aabb_max.z + max_dist
            || pos.y > self.aabb_max.y + max_dist * 4.0
        {
            return None;
        }

        let (wp, wn) = if self.is_tilted {
            if let Some(hit) = TerrainComp::raycast_with_grid(
                &self.grid,
                self.global,
                Vec3::new(pos.x, self.aabb_max.y + 4.0, pos.z),
                Vec3::NEG_Y,
                (self.aabb_max.y - self.aabb_min.y).abs() + 10.0,
            ) {
                (Vec3::from(hit.position), Vec3::from(hit.normal))
            } else {
                let loc = self.inv_global.transform_point3(Vec3::new(pos.x, 0.0, pos.z));
                let cx = loc
                    .x
                    .clamp(self.grid.origin_x(), self.grid.origin_x() + self.grid.world_size_x());
                let cz = loc
                    .z
                    .clamp(self.grid.origin_z(), self.grid.origin_z() + self.grid.world_size_z());
                let h = self.grid.sample_height(cx, cz);
                let ln = self.grid.sample_normal(cx, cz);
                let p = self.global.transform_point3(Vec3::new(cx, h, cz));
                let wn0 = self.inv_transpose.transform_vector3(ln).normalize_or_zero();
                let n = if wn0.is_finite() && wn0.length_squared() > 0.25 {
                    wn0
                } else {
                    Vec3::Y
                };
                (p, n)
            }
        } else {
            let loc = self.inv_global.transform_point3(Vec3::new(pos.x, 0.0, pos.z));
            let ox = self.grid.origin_x();
            let oz = self.grid.origin_z();
            let cx = loc.x.clamp(ox, ox + self.grid.world_size_x());
            let cz = loc.z.clamp(oz, oz + self.grid.world_size_z());
            let h = self.grid.sample_height(cx, cz);
            let ln = self.grid.sample_normal(cx, cz);
            let p = self.global.transform_point3(Vec3::new(cx, h, cz));
            let wn0 = self.inv_transpose.transform_vector3(ln).normalize_or_zero();
            let n = if wn0.is_finite() && wn0.length_squared() > 0.25 {
                wn0
            } else {
                Vec3::Y
            };
            (p, n)
        };

        let horiz = (pos.x - wp.x).hypot(pos.z - wp.z);
        let signed_d = if horiz > 1e-4 {
            horiz.hypot((pos.y - wp.y).max(0.0))
        } else {
            (pos.y - wp.y) * wn.y.max(0.25)
        };
        Some((signed_d, wn))
    }
}

/// Per-frame cached world SDF solids & terrains so VFX particle collision & SpringArm probes
/// avoid redundant ECS traversal, `collect_world_solids`, terrain grid lookups, and per-probe allocations.
pub struct WorldSpatialCache {
    pub solids: Vec<(EntityId, String, engine_splat::scene_script::SolidNode)>,
    pub solid_spatial: Vec<CachedSolidSpatial>,
    pub has_non_union_csg: bool,
    pub solids_union_aabb_min: Vec3,
    pub solids_union_aabb_max: Vec3,
    pub solids_max_scale_ratio: f32,
    pub terrains: Vec<CachedTerrainSpatial>,
}

impl WorldSpatialCache {
    pub fn build(world: &GameWorld) -> Self {
        let has_any_sdf = world
            .ecs
            .query::<&engine_splat::ProceduralSdfComp>()
            .iter()
            .next()
            .is_some();
        let solids = if has_any_sdf {
            collect_world_solids(world)
        } else {
            Vec::new()
        };

        let mut solid_spatial = Vec::with_capacity(solids.len());
        let mut has_non_union_csg = false;
        let mut umin = Vec3::splat(f32::INFINITY);
        let mut umax = Vec3::splat(f32::NEG_INFINITY);
        let mut max_ratio = 1.0f32;
        for (i, (_, _, node)) in solids.iter().enumerate() {
            if i > 0
                && matches!(
                    node.op,
                    CsgOp::Subtract
                        | CsgOp::Intersect
                        | CsgOp::SmoothSubtract { .. }
                        | CsgOp::SmoothIntersect { .. }
                )
            {
                has_non_union_csg = true;
            }
            let cs = CachedSolidSpatial::from_node(node);
            if i == 0
                || !matches!(
                    node.op,
                    CsgOp::Subtract | CsgOp::SmoothSubtract { .. }
                )
            {
                let pad = Vec3::splat(cs.smooth_k);
                umin = umin.min(cs.aabb_min - pad);
                umax = umax.max(cs.aabb_max + pad);
                max_ratio = max_ratio.max(cs.scale_ratio);
            }
            solid_spatial.push(cs);
        }

        let mut terrains: Vec<CachedTerrainSpatial> = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, &gt, tc))| {
                eff.0.then(|| CachedTerrainSpatial::from_comp(id, gt.0, tc))
            })
            .collect();
        terrains.sort_unstable_by_key(|t| t.entity_id.0);

        Self {
            solids,
            solid_spatial,
            has_non_union_csg,
            solids_union_aabb_min: umin,
            solids_union_aabb_max: umax,
            solids_max_scale_ratio: max_ratio,
            terrains,
        }
    }

    #[inline]
    fn eval_solids_fast(&self, p: Vec3, cull_limit: f32) -> f32 {
        if self.solids.is_empty() {
            return f32::INFINITY;
        }
        if !self.has_non_union_csg {
            let mut dist = f32::INFINITY;
            for ((_, _, node), cs) in self.solids.iter().zip(self.solid_spatial.iter()) {
                let effective_limit = dist.min(cull_limit) + cs.smooth_k;
                if effective_limit.is_finite() {
                    let world_margin = effective_limit.max(0.0) * cs.scale_ratio;
                    if aabb_distance_sq(p, cs.aabb_min, cs.aabb_max) > world_margin * world_margin {
                        continue;
                    }
                }
                let d = cs.eval_node(node, p);
                if !dist.is_finite() {
                    dist = d;
                } else {
                    match node.op {
                        CsgOp::SmoothUnion { k } => {
                            let (sd, _) = smooth_min(dist, d, k);
                            dist = sd;
                        }
                        _ => {
                            if d < dist {
                                dist = d;
                            }
                        }
                    }
                }
            }
            return dist;
        }

        // Non-union CSG present: union AABB early-out, then exact precomputed-transform CSG evaluation
        if cull_limit.is_finite() && self.solids_union_aabb_min.is_finite() {
            let margin = cull_limit.max(0.0) * self.solids_max_scale_ratio;
            if aabb_distance_sq(p, self.solids_union_aabb_min, self.solids_union_aabb_max)
                > margin * margin
            {
                return f32::INFINITY;
            }
        }

        let mut dist = f32::INFINITY;
        for (i, ((_, _, node), cs)) in self.solids.iter().zip(self.solid_spatial.iter()).enumerate()
        {
            let d = cs.eval_node(node, p);
            if i == 0 {
                dist = d;
                continue;
            }
            match node.op {
                CsgOp::Union => {
                    if d < dist {
                        dist = d;
                    }
                }
                CsgOp::Subtract => {
                    let neg = -d;
                    if neg > dist {
                        dist = neg;
                    }
                }
                CsgOp::Intersect => {
                    if d > dist {
                        dist = d;
                    }
                }
                CsgOp::SmoothUnion { k } => {
                    let (sd, _) = smooth_min(dist, d, k);
                    dist = sd;
                }
                CsgOp::SmoothSubtract { k } => {
                    dist = smooth_sub(dist, d, k);
                }
                CsgOp::SmoothIntersect { k } => {
                    let (sd, _) = smooth_intersect(dist, d, k);
                    dist = sd;
                }
            }
        }
        dist
    }

    #[inline]
    fn estimate_solid_normal_fast(&self, pos: Vec3, max_dist: f32) -> Vec3 {
        let eps = 1e-3;
        let limit = max_dist + 4.0 * eps;
        let nx =
            self.eval_solids_fast(pos + Vec3::X * eps, limit) - self.eval_solids_fast(pos - Vec3::X * eps, limit);
        let ny =
            self.eval_solids_fast(pos + Vec3::Y * eps, limit) - self.eval_solids_fast(pos - Vec3::Y * eps, limit);
        let nz =
            self.eval_solids_fast(pos + Vec3::Z * eps, limit) - self.eval_solids_fast(pos - Vec3::Z * eps, limit);
        let n = Vec3::new(nx, ny, nz).normalize_or_zero();
        if n.is_finite() && n.length_squared() > 1e-4 {
            n
        } else {
            Vec3::Y
        }
    }

    /// Zero-allocation SDF + Terrain proximity probe returning `Some((signed_distance, outward_normal))`
    /// only when the closest surface lies within `max_dist`.
    /// AABB-culls solids and terrains, and defers finite-difference normal estimation until `best_dist < max_dist`.
    pub fn probe_sdf_and_normal(&self, pos: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
        if !pos.is_finite() || !max_dist.is_finite() || max_dist <= 0.0 {
            return None;
        }
        if self.solids.is_empty() && self.terrains.is_empty() {
            return None;
        }

        let mut best_dist = f32::INFINITY;
        let mut has_hit = false;
        let mut terrain_normal: Option<Vec3> = None;

        if !self.solids.is_empty() {
            let sd = self.eval_solids_fast(pos, max_dist);
            if sd < max_dist {
                best_dist = sd;
                has_hit = true;
            }
        }

        for t in &self.terrains {
            let Some((signed_d, wn)) = t.sample_signed_distance_and_normal(pos, max_dist) else {
                continue;
            };
            if signed_d < max_dist && (!has_hit || signed_d.abs() < best_dist.abs()) {
                best_dist = signed_d;
                has_hit = true;
                terrain_normal = Some(wn);
            }
        }

        if !has_hit || best_dist >= max_dist {
            return None;
        }

        let n = match terrain_normal {
            Some(tn) => {
                let norm = tn.normalize_or_zero();
                if norm.is_finite() && norm.length_squared() > 1e-5 {
                    norm
                } else {
                    Vec3::Y
                }
            }
            None => self.estimate_solid_normal_fast(pos, max_dist),
        };
        Some((best_dist, n))
    }

    /// Analytic raycast against all cached active `TerrainComp` heightfields (zero ECS traversal).
    pub fn raycast_terrains(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<f32> {
        if self.terrains.is_empty()
            || !origin.is_finite()
            || !dir.is_finite()
            || !max_dist.is_finite()
            || max_dist <= 0.0
        {
            return None;
        }
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        let mut best: Option<f32> = None;
        let mut limit = max_dist;
        for t in &self.terrains {
            if ray_aabb_hit(origin, dir, t.aabb_min, t.aabb_max, limit).is_none() {
                continue;
            }
            if let Some(hit) = TerrainComp::raycast_with_grid(&t.grid, t.global, origin, dir, limit) {
                limit = hit.distance;
                best = Some(hit.distance);
            }
        }
        best
    }

    /// Sphere-trace / swept-radius raycast against cached SDF solids (zero per-ray ECS traversal).
    /// Excludes `ignore_entity` (e.g. the SpringArm's follow/look-at character) so the arm never self-clips!
    pub fn raycast_solids_with_radius(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        ignore_entity: Option<EntityId>,
    ) -> Option<f32> {
        let mut ignore_set = std::collections::HashSet::new();
        if let Some(id) = ignore_entity {
            ignore_set.insert(id);
        }
        self.raycast_solids_with_radius_ignoring(origin, dir, max_dist, probe_radius, &ignore_set)
    }

    #[inline]
    fn eval_solids_ignoring(
        &self,
        p: Vec3,
        ignore_entities: &std::collections::HashSet<EntityId>,
    ) -> f32 {
        let mut best_d = f32::INFINITY;
        for ((eid, _, node), cs) in self.solids.iter().zip(self.solid_spatial.iter()) {
            if ignore_entities.contains(eid) {
                continue;
            }
            if matches!(node.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. }) {
                continue;
            }
            if best_d.is_finite() {
                let world_margin = best_d.max(0.0) * cs.scale_ratio;
                if aabb_distance_sq(p, cs.aabb_min, cs.aabb_max) > world_margin * world_margin {
                    continue;
                }
            }
            let d = cs.eval_node(node, p);
            best_d = best_d.min(d);
        }
        best_d
    }

    /// Sphere-swept SDF raycast ignoring an entire entity subtree (e.g. player character + all child limbs/props).
    pub fn raycast_solids_with_radius_ignoring(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        ignore_entities: &std::collections::HashSet<EntityId>,
    ) -> Option<f32> {
        if self.solids.is_empty()
            || !origin.is_finite()
            || !dir.is_finite()
            || !max_dist.is_finite()
            || max_dist <= 0.0
        {
            return None;
        }
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        let r = probe_radius.clamp(0.0, 2.0);
        let mut t = 0.08f32;
        for _ in 0..220 {
            if t > max_dist {
                break;
            }
            let p = origin + dir * t;
            let best_d = self.eval_solids_ignoring(p, ignore_entities);
            if !best_d.is_finite() {
                return None;
            }
            let cleared = best_d - r;
            if cleared < 0.004 {
                return Some(t);
            }
            // Adaptive minimum step prevents grazing-wall ray exhaustion & frame-to-frame pop flicker.
            t += cleared.max(0.014 + t * 0.003);
        }
        None
    }

    /// Multi-ray Genshin-style SpringArm surface probe against SDF solids and heightfield terrains.
    ///
    /// Casts a center sphere-sweep plus 4 subtle camera-frustum corner whiskers so grazing thin edges,
    /// walls, or ground slopes never flicker hit/miss between frames, and returns the **surface contact
    /// distance** (so the caller subtracting `probe_radius` gets exact single-margin clearance without
    /// double-subtraction). Also avoids false `t=0` slams when standing beside a wall while looking away.
    pub fn probe_spring_arm_surface_ignoring(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        ignore_entities: &std::collections::HashSet<EntityId>,
    ) -> Option<f32> {
        if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist <= 0.05 {
            return None;
        }
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        let r = probe_radius.clamp(0.04, 1.5);

        // Build orthonormal camera-arm frame for 4 frustum-corner whisker offsets
        let up_ref = if dir.y.abs() > 0.94 { Vec3::X } else { Vec3::Y };
        let right = dir.cross(up_ref).normalize_or_zero();
        let up = right.cross(dir).normalize_or_zero();

        let march_sdf_surface = |ray_origin: Vec3, ray_dir: Vec3, ray_max: f32, sweep_r: f32| -> Option<f32> {
            if self.solids.is_empty() || ray_max <= 0.05 {
                return None;
            }
            let start_t = (sweep_r * 0.55).clamp(0.10, 0.24);
            let mut t = start_t;
            for iter in 0..220 {
                if t > ray_max {
                    break;
                }
                let p = ray_origin + ray_dir * t;
                let best_d = self.eval_solids_ignoring(p, ignore_entities);
                if !best_d.is_finite() {
                    return None;
                }
                let cleared = best_d - sweep_r;
                if cleared < 0.004 {
                    // Ignore glancing side-wall proximity right at the pivot if ray is actively moving AWAY from surface
                    if iter == 0 && best_d > -0.02 {
                        let next_d = self.eval_solids_ignoring(p + ray_dir * 0.06, ignore_entities);
                        if next_d > best_d + 0.015 {
                            t += 0.06;
                            continue;
                        }
                    }
                    // Equivalent surface distance so caller subtracting `probe_radius` lands cleanly at `t`
                    return Some((t + sweep_r).min(ray_max));
                }
                t += cleared.max(0.014 + t * 0.003);
            }
            None
        };

        let mut best: Option<f32> = None;
        let center_sweep_r = (r * 0.72).clamp(0.04, 1.0);
        if let Some(hit) = march_sdf_surface(origin, dir, max_dist, center_sweep_r) {
            best = Some(hit);
        }
        if let Some(thit) = self.raycast_terrains(origin, dir, best.unwrap_or(max_dist)) {
            best = Some(best.map(|b| b.min(thit)).unwrap_or(thit));
        }

        // 4 subtle frustum-corner whiskers converging gently from pivot toward eye near-plane corners
        let whisker_w = r * 0.62;
        let whisker_h = r * 0.46;
        let whisker_sweep_r = (r * 0.42).clamp(0.03, 0.75);
        let whisker_offsets = [
            right * whisker_w + up * whisker_h,
            -right * whisker_w + up * whisker_h,
            right * whisker_w - up * whisker_h,
            -right * whisker_w - up * whisker_h,
        ];
        for off in whisker_offsets {
            let cur_lim = best.unwrap_or(max_dist);
            if cur_lim <= 0.2 {
                break;
            }
            // Start near pivot (small offset) and fan smoothly toward near-plane corner at `cur_lim`
            let w_origin = origin + off * 0.28;
            let w_end = origin + dir * cur_lim + off;
            let w_vec = w_end - w_origin;
            let w_len = w_vec.length();
            if w_len <= 0.1 {
                continue;
            }
            let w_dir = w_vec / w_len;
            if let Some(wh) = march_sdf_surface(w_origin, w_dir, w_len, whisker_sweep_r) {
                // Project whisker hit back along main arm axis for consistent distance comparison
                let proj_d = (w_origin + w_dir * wh - origin).dot(dir).max(0.08);
                best = Some(best.map(|b| b.min(proj_d)).unwrap_or(proj_d));
            }
        }
        // Extra lower terrain whisker so low-angle ground grazing detects hills cleanly before eye clips
        if !self.terrains.is_empty() {
            let cur_lim = best.unwrap_or(max_dist);
            let low_end = origin + dir * cur_lim - up * (r * 0.55);
            let low_vec = low_end - origin;
            let low_len = low_vec.length();
            if low_len > 0.1 {
                let low_dir = low_vec / low_len;
                if let Some(th) = self.raycast_terrains(origin, low_dir, low_len) {
                    let proj_d = (low_dir * th).dot(dir).max(0.08);
                    best = Some(best.map(|b| b.min(proj_d)).unwrap_or(proj_d));
                }
            }
        }

        best
    }
}

/// Collect `root` and all recursive descendant `EntityId`s in `world` (cycle-safe).
pub fn collect_entity_subtree_ids(world: &GameWorld, root: EntityId) -> HashSet<EntityId> {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        for child in world.children_of(id) {
            if !visited.contains(&child) {
                stack.push(child);
            }
        }
    }
    visited
}

/// World-space union AABB `(min, max)` across `root` and all active descendants in `world`.
/// Falls back to a small bounding box around `root`'s world position when no renderable geometry is found.
pub fn compute_entity_subtree_world_aabb(
    world: &GameWorld,
    assets: &mut AssetServer,
    root: EntityId,
    default_res: f32,
) -> Option<(Vec3, Vec3)> {
    let ids = collect_entity_subtree_ids(world, root);
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut found = false;
    for id in ids {
        if !world.is_effective_active(id) {
            continue;
        }
        if let Some((lo, hi, _)) =
            crate::layout_solver::compute_entity_world_aabb(world, assets, id, default_res)
        {
            bmin = bmin.min(lo);
            bmax = bmax.max(hi);
            found = true;
        }
    }
    if found && bmin.is_finite() && bmax.is_finite() {
        Some((bmin, bmax))
    } else {
        None
    }
}

/// Analytic raycast against BOTH the scene's SDF solids and `TerrainComp` heightfields (zero GPU required).
pub fn raycast_world_sdf(
    world: &GameWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> RaycastHit {
    let empty = HashSet::new();
    raycast_world_sdf_excluding(world, origin, dir, max_dist, &empty)
}

/// Analytic raycast against SDF solids, `TerrainComp`, and `DestructibleVoxelComp`,
/// skipping any entity listed in `excluded` (useful for snapping/dropping a selected entity onto other surfaces).
pub fn raycast_world_sdf_excluding(
    world: &GameWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    excluded: &HashSet<EntityId>,
) -> RaycastHit {
    if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist <= 0.0 {
        return RaycastHit {
            hit: false,
            distance: max_dist.max(0.0),
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            entity_id: None,
            entity_name: None,
        };
    }
    let dir = dir.normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return RaycastHit {
            hit: false,
            distance: max_dist,
            position: origin.to_array(),
            normal: [0.0, 1.0, 0.0],
            entity_id: None,
            entity_name: None,
        };
    }

    let mut best_hit: Option<RaycastHit> = None;

    // 1. Sphere-trace SDF solids (skipping excluded entity ids)
    let solids = if world
        .ecs
        .query::<&engine_splat::ProceduralSdfComp>()
        .iter()
        .next()
        .is_some()
    {
        let mut s = collect_world_solids(world);
        if !excluded.is_empty() {
            s.retain(|(id, _, _)| !excluded.contains(id));
        }
        s
    } else {
        Vec::new()
    };
    if !solids.is_empty() {
        let mut t = 0.0f32;
        for _ in 0..192 {
            let p = origin + dir * t;
            let (d, idx) = eval_solids_raw(&solids, p);
            if d < 0.002 {
                let normal = estimate_normal_raw(&solids, p);
                let (entity_id, entity_name) = idx
                    .map(|i| (Some(solids[i].0), Some(solids[i].1.clone())))
                    .unwrap_or((None, None));
                best_hit = Some(RaycastHit {
                    hit: true,
                    distance: t,
                    position: p.to_array(),
                    normal: normal.to_array(),
                    entity_id,
                    entity_name,
                });
                break;
            }
            t += d.max(0.004);
            if t > max_dist {
                break;
            }
        }
    }

    // 2. Analytic raycast against active TerrainComp entities (keeping closest hit!)
    let mut limit = best_hit.as_ref().map(|h| h.distance).unwrap_or(max_dist);
    let mut terrain_q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp, Option<&Name>)>();
    let mut terrains: Vec<(EntityId, Mat4, &TerrainComp, Option<&Name>)> = terrain_q
        .iter()
        .filter_map(|(_, (&id, &eff, &gt, tc, nm))| {
            (eff.0 && !excluded.contains(&id)).then_some((id, gt.0, tc, nm))
        })
        .collect();
    terrains.sort_unstable_by_key(|(id, _, _, _)| id.0);
    for (id, global, tc, nm) in terrains {
        if let Some(thit) = tc.raycast_world(global, origin, dir, limit) {
            let is_closer = best_hit
                .as_ref()
                .map(|b| thit.distance < b.distance)
                .unwrap_or(true);
            if is_closer {
                limit = thit.distance;
                let name = nm
                    .map(|n| n.0.clone())
                    .or_else(|| Some(format!("Terrain_{}", id.0)));
                best_hit = Some(RaycastHit {
                    hit: true,
                    distance: thit.distance,
                    position: thit.position,
                    normal: thit.normal,
                    entity_id: Some(id),
                    entity_name: name,
                });
            }
        }
    }

    // 3. Exact 3D DDA raycast against active DestructibleVoxelComp entities
    let mut voxel_q = world.ecs.query::<(
        &EntityId,
        &EffectiveActive,
        &GlobalTransform,
        &DestructibleVoxelComp,
        Option<&Name>,
    )>();
    let mut voxels: Vec<(EntityId, Mat4, &DestructibleVoxelComp, Option<&Name>)> = voxel_q
        .iter()
        .filter_map(|(_, (&id, &eff, &gt, dv, nm))| {
            (eff.0 && !excluded.contains(&id)).then_some((id, gt.0, dv, nm))
        })
        .collect();
    voxels.sort_unstable_by_key(|(id, _, _, _)| id.0);
    for (id, global, dv, nm) in voxels {
        if !global.is_finite() || global.determinant().abs() <= 1e-8 {
            continue;
        }
        let inv = global.inverse();
        let lo = inv.transform_point3(origin);
        let ld_unnorm = inv.transform_vector3(dir);
        let scale_f = ld_unnorm.length();
        if !scale_f.is_finite() || scale_f < 1e-6 {
            continue;
        }
        let ld = ld_unnorm / scale_f;
        let vol = dv.volume_cow();
        if let Some(vhit) = vol.raycast_local(lo, ld, limit * scale_f) {
            let wp = global.transform_point3(Vec3::from(vhit.position));
            let dist = wp.distance(origin);
            if dist <= limit {
                let wn0 = inv
                    .transpose()
                    .transform_vector3(Vec3::from(vhit.normal))
                    .normalize_or_zero();
                let wn = if wn0.is_finite() && wn0.length_squared() > 0.25 {
                    wn0
                } else {
                    Vec3::Y
                };
                limit = dist;
                let name = nm
                    .map(|n| n.0.clone())
                    .or_else(|| Some(format!("Voxel_{}", id.0)));
                best_hit = Some(RaycastHit {
                    hit: true,
                    distance: dist,
                    position: wp.to_array(),
                    normal: wn.to_array(),
                    entity_id: Some(id),
                    entity_name: name,
                });
            }
        }
    }

    best_hit.unwrap_or(RaycastHit {
        hit: false,
        distance: max_dist,
        position: (origin + dir * max_dist).to_array(),
        normal: [0.0, 1.0, 0.0],
        entity_id: None,
        entity_name: None,
    })
}

/// Ray-AABB slab test returning `Some(t_near)` if the ray intersects `[bmin, bmax]` within `[0, max_t]`.
fn ray_aabb_hit(origin: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3, max_t: f32) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    for a in 0..3 {
        let d = dir[a];
        if d.abs() < 1e-8 {
            if origin[a] < bmin[a] || origin[a] > bmax[a] {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (bmin[a] - origin[a]) * inv_d;
            let mut t2 = (bmax[a] - origin[a]) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

/// Full raycast across SDF solids, `TerrainComp`, `DestructibleVoxelComp`, PLUS cached local splat
/// clouds of `SpriteExtrudeComp` and `SplatAssetRefComp` entities (used by viewport Splat Paint
/// brushing, decal projection, and headless CLI/RPC spatial queries).
pub fn raycast_world_with_assets(
    world: &GameWorld,
    assets: &mut AssetServer,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> RaycastHit {
    let empty = HashSet::new();
    raycast_world_with_assets_excluding(world, assets, origin, dir, max_dist, &empty)
}

/// Full spatial raycast skipping all entity IDs in `excluded` (used by Studio `Ctrl+W` ray placement
/// and `End` ground snapping so the moved entity does not intersect itself).
pub fn raycast_world_with_assets_excluding(
    world: &GameWorld,
    assets: &mut AssetServer,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    excluded: &HashSet<EntityId>,
) -> RaycastHit {
    let mut best = raycast_world_sdf_excluding(world, origin, dir, max_dist, excluded);
    if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist <= 0.0 {
        return best;
    }
    let dir = dir.normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return best;
    }
    let mut limit = if best.hit { best.distance } else { max_dist };
    let default_res = world.meta.default_res.clamp(0.035, 0.45);

    for &id in world.entity_ids() {
        if excluded.contains(&id) || !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let is_splat_cloud = world.ecs.get::<&SpriteExtrudeComp>(e).is_ok()
            || world.ecs.get::<&SplatAssetRefComp>(e).is_ok()
            || world.ecs.get::<&VegetationComp>(e).is_ok()
            || world.ecs.get::<&GeoFormComp>(e).is_ok()
            || world.ecs.get::<&ArchBuildComp>(e).is_ok()
            || world.ecs.get::<&CableAndClothComp>(e).is_ok();
        if !is_splat_cloud {
            continue;
        }
        let Some((aid, global, _, _)) = resolve_entity_local_asset(world, id, assets, default_res)
        else {
            continue;
        };
        if !global.is_finite() || global.determinant().abs() <= 1e-8 {
            continue;
        }
        let Some(asset) = assets.get(aid) else {
            continue;
        };
        if asset.splats.is_empty() {
            continue;
        }
        let inv = global.inverse();
        let lo = inv.transform_point3(origin);
        let ld_unnorm = inv.transform_vector3(dir);
        let scale_f = ld_unnorm.length();
        if !scale_f.is_finite() || scale_f < 1e-6 {
            continue;
        }
        let ld = ld_unnorm / scale_f;
        let local_limit = limit * scale_f;
        let pad = Vec3::splat(0.18);
        if ray_aabb_hit(lo, ld, asset.bounds_min - pad, asset.bounds_max + pad, local_limit)
            .is_none()
        {
            continue;
        }

        // Nearest splat-sphere intersection in local space
        let mut best_local_t = local_limit;
        let mut best_local_pos = Vec3::ZERO;
        let mut best_local_n = Vec3::Y;
        let mut found_any = false;
        for s in &asset.splats {
            if s.pos_density[3] <= 0.01 {
                continue;
            }
            let sp = s.position();
            let cov_diag = s.cov0_color[0]
                .max(s.cov1_kind[0])
                .max(s.cov1_kind[2])
                .max(1e-4);
            let r = (cov_diag.sqrt() * 2.0).clamp(0.03, 0.35);
            let oc = sp - lo;
            let proj = oc.dot(ld);
            if proj < -r || proj > best_local_t + r {
                continue;
            }
            let perp2 = oc.length_squared() - proj * proj;
            let r2 = r * r;
            if perp2 <= r2 {
                let t_hit = (proj - (r2 - perp2).sqrt()).max(0.0);
                if t_hit < best_local_t {
                    best_local_t = t_hit;
                    best_local_pos = lo + ld * t_hit;
                    let (sn, _) = unpack_normal_anim(s.anim_extra[3]);
                    best_local_n = if sn.length_squared() > 0.25 {
                        sn.normalize()
                    } else {
                        -ld
                    };
                    found_any = true;
                }
            }
        }

        if found_any {
            let wp = global.transform_point3(best_local_pos);
            let dist = wp.distance(origin);
            if dist <= limit {
                let wn0 = inv
                    .transpose()
                    .transform_vector3(best_local_n)
                    .normalize_or_zero();
                let wn = if wn0.is_finite() && wn0.length_squared() > 0.25 {
                    wn0
                } else {
                    -dir
                };
                limit = dist;
                let name = world
                    .ecs
                    .get::<&Name>(e)
                    .ok()
                    .map(|nm| nm.0.clone())
                    .or_else(|| Some(format!("Entity_{}", id.0)));
                best = RaycastHit {
                    hit: true,
                    distance: dist,
                    position: wp.to_array(),
                    normal: wn.to_array(),
                    entity_id: Some(id),
                    entity_name: name,
                };
            }
        }
    }

    best
}

/// Spatial AABB query over baked splats returning count, centroid, and `kind_id` histogram.
pub fn query_splats_aabb(world_buf: &WorldBuffer, min: Vec3, max: Vec3) -> AabbQueryResult {
    let bmin = min.min(max);
    let bmax = min.max(max);
    let mut count = 0usize;
    let mut sum = Vec3::ZERO;
    let mut kind_counts: BTreeMap<u16, usize> = BTreeMap::new();

    for s in &world_buf.splats {
        let p = s.position();
        if p.x >= bmin.x
            && p.x <= bmax.x
            && p.y >= bmin.y
            && p.y <= bmax.y
            && p.z >= bmin.z
            && p.z <= bmax.z
        {
            count += 1;
            sum += p;
            let (kind, _, _) = unpack_kind_footprint(s.cov1_kind[3]);
            *kind_counts.entry(kind).or_insert(0) += 1;
        }
    }

    let centroid = if count > 0 {
        (sum / count as f32).to_array()
    } else {
        ((bmin + bmax) * 0.5).to_array()
    };

    AabbQueryResult {
        min: bmin.to_array(),
        max: bmax.to_array(),
        splat_count: count,
        centroid,
        kind_counts,
    }
}

/// Instanced world-space AABB query over local-space splats + GPU instances & materials
/// (respecting Active, model matrix, and GPU-side `MaterialGpu` overrides).
pub fn query_splats_aabb_instanced(
    splats: &[engine_splat::types::SplatGpu],
    instances: &[engine_splat::types::GpuInstance],
    splat_instance_ids: &[u32],
    materials: &[engine_splat::types::MaterialGpu],
    min: Vec3,
    max: Vec3,
) -> AabbQueryResult {
    let bmin = min.min(max);
    let bmax = min.max(max);
    let mut count = 0usize;
    let mut sum = Vec3::ZERO;
    let mut kind_counts: BTreeMap<u16, usize> = BTreeMap::new();

    for (idx, s) in splats.iter().enumerate() {
        let mut opacity = s.pos_density[3];
        let mut p = s.position();
        let (mut kind, _, _) = unpack_kind_footprint(s.cov1_kind[3]);
        if let Some(&inst_idx) = splat_instance_ids.get(idx) {
            if inst_idx == u32::MAX {
                continue;
            }
            if let Some(inst) = instances.get(inst_idx as usize) {
                if !inst.is_active() {
                    continue;
                }
                let mut mat_id = inst.material_id();
                if (inst.entity_id_flags[2] & engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT) != 0
                {
                    mat_id += engine_splat::types::unpack_local_mat_slot(s.cov1_kind[3]) as u32;
                }
                if let Some(mat) = materials.get(mat_id as usize).or_else(|| materials.first()) {
                    let ext_flags = (mat.packed_ext[2] >> 16) & 0xFFFF;
                    if (ext_flags & engine_splat::types::MAT_EXT_OVERRIDE_META) != 0 {
                        kind = (mat.packed_ext[2] & 0xFFFF) as u16;
                        if (inst.entity_id_flags[2]
                            & engine_splat::types::INSTANCE_FLAG_MAT_OVERRIDE)
                            == 0
                        {
                            opacity = mat.base_color_opacity[3].clamp(0.0, 1.0);
                        }
                    }
                }
                if (inst.entity_id_flags[2] & engine_splat::types::INSTANCE_FLAG_MAT_OVERRIDE) != 0
                {
                    opacity = (opacity * inst.tint_material[3]).clamp(0.0, 1.0);
                }
                if !inst.is_world_space_live() {
                    let m = glam::Mat4::from_cols_array_2d(&inst.model);
                    p = m.transform_point3(p);
                }
            }
        }
        if opacity <= 0.001 {
            continue;
        }
        if p.x >= bmin.x
            && p.x <= bmax.x
            && p.y >= bmin.y
            && p.y <= bmax.y
            && p.z >= bmin.z
            && p.z <= bmax.z
        {
            count += 1;
            sum += p;
            *kind_counts.entry(kind).or_insert(0) += 1;
        }
    }

    let centroid = if count > 0 {
        (sum / count as f32).to_array()
    } else {
        ((bmin + bmax) * 0.5).to_array()
    };

    AabbQueryResult {
        min: bmin.to_array(),
        max: bmax.to_array(),
        splat_count: count,
        centroid,
        kind_counts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ink_studio::import_scene_script;
    use engine_splat::baker::preset_floating_island;
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};

    #[test]
    fn raycast_hits_floating_island_center() {
        crate::plugins::ensure_builtin_components_registered();
        let world = import_scene_script(&preset_floating_island());
        let hit = raycast_world_sdf(&world, Vec3::new(0.0, 6.0, 0.0), Vec3::NEG_Y, 20.0);
        assert!(hit.hit);
        assert!(hit.entity_id.is_some());
    }

    #[test]
    fn parented_sdf_solid_raycasts_at_world_global_transform() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::sdf::SdfShape;

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let parent = world.spawn_blueprint(EntityBlueprint {
            name: "Mount".into(),
            transform: Transform {
                pos: [5.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let child = world.spawn_blueprint(
            EntityBlueprint {
                name: "MountedOrb".into(),
                transform: Transform {
                    pos: [0.0, 2.0, 0.0],
                    ..Default::default()
                },
                parent: Some(parent),
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.5 },
                    ..Default::default()
                },
            )
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [255, 255, 255],
                    outline_group_id: 7,
                    ..Default::default()
                },
            ),
        );

        let hit = raycast_world_sdf(&world, Vec3::new(5.0, 5.0, 0.0), Vec3::NEG_Y, 10.0);
        assert!(hit.hit, "Ray at parent+child world pos (5,2,0) must hit");
        assert_eq!(hit.entity_id, Some(child));

        world
            .patch_entity(
                parent,
                engine_ecs::world::EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        let miss = raycast_world_sdf(&world, Vec3::new(5.0, 5.0, 0.0), Vec3::NEG_Y, 10.0);
        assert!(!miss.hit, "Inactive parent must exclude child from SDF raycast");
        let wb = crate::scene_doc::bake_world(&world, Some(0.15));
        assert!(wb.splats.is_empty(), "Inactive parent must exclude child from baked splats");
    }

    #[test]
    fn eval_world_sdf_respects_finite_terrain_xz_bounds() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::sdf::SdfShape;
        use engine_terrain::{TerrainComp, TerrainGenConfig};

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        world.spawn_blueprint(
            EntityBlueprint {
                name: "PatchTerrain".into(),
                ..Default::default()
            }
            .with_comp(
                "terrain",
                &TerrainComp::new(TerrainGenConfig {
                    grid_x: 17,
                    grid_z: 17,
                    chunk_size: 16,
                    cell_size: 0.25,
                    amplitude: 0.0,
                    terrace_steps: None,
                    water_level: None,
                    ..Default::default()
                }),
            ),
        );
        let sphere_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "FarSphere".into(),
                transform: Transform {
                    pos: [12.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.5 },
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let ev = eval_world_sdf(&world, Vec3::new(10.0, 0.0, 0.0));
        assert_eq!(
            ev.nearest_entity_id,
            Some(sphere_id),
            "Finite terrain must NOT hijack SDF queries outside its XZ footprint, got {ev:?}"
        );
        assert!((ev.distance - 1.5).abs() < 0.05);
    }

    #[test]
    fn raycast_excluding_skips_selected_entity_and_hits_floor_below() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::sdf::SdfShape;

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let floor_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "FloorBox".into(),
                transform: Transform {
                    pos: [0.0, -0.5, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [5.0, 0.5, 5.0],
                    },
                    ..Default::default()
                },
            ),
        );
        let crate_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "FloatingCrate".into(),
                transform: Transform {
                    pos: [0.0, 2.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [0.5, 0.5, 0.5],
                    },
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        // Without exclusion, downward ray hits the floating crate at Y = 2.5
        let hit_all = raycast_world_sdf(&world, Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 20.0);
        assert!(hit_all.hit);
        assert_eq!(hit_all.entity_id, Some(crate_id));
        assert!((hit_all.position[1] - 2.5).abs() < 0.03);

        // Excluding the floating crate skips it and hits the floor top at Y = 0.0
        let mut excl = HashSet::new();
        excl.insert(crate_id);
        let hit_floor =
            raycast_world_sdf_excluding(&world, Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 20.0, &excl);
        assert!(hit_floor.hit);
        assert_eq!(hit_floor.entity_id, Some(floor_id));
        assert!((hit_floor.position[1] - 0.0).abs() < 0.03);
    }
}
