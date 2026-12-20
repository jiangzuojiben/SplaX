use crate::scene_doc::{collect_world_solids, resolve_entity_local_asset};
use engine_assets::asset_server::AssetServer;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    Children, ClothSheetComp, ColliderLayerComp, EffectiveActive, EntityId, GlobalTransform,
    MpmBodyComp, Name, ParticleVolumeComp, SplatAssetRefComp, Tags,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::{CharacterControllerComp, TriggerVolumeComp};
use engine_splat::baker::{DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES};
use engine_splat::components::{PixelMaterialComp, ShadingModel};
use engine_splat::sdf::{
    CsgOp, bounds_with_modifiers, eval_shape_with_modifiers, smooth_intersect, smooth_min,
    smooth_sub, world_to_local,
};
use engine_splat::proc_generators::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, VegetationComp,
};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_splat::types::{WorldBuffer, unpack_kind_footprint};
use engine_terrain::{HeightfieldGrid, TerrainComp};
use engine_vfx::VfxEmitterComp;
use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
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

/// Zero-allocation exclusion filter for spatial raycasts & sphere sweeps.
/// Supports O(1) DFS Euler-tour subtree ranges (`DfsRange` / `DfsRanges`), single-entity,
/// small slices, and `&HashSet<EntityId>` compatibility.
#[derive(Clone, Copy, Debug, Default)]
pub enum EntityExcludeFilter<'a> {
    #[default]
    None,
    Single(EntityId),
    DfsRange {
        tin: u32,
        tout: u32,
    },
    DfsRanges(&'a [(u32, u32)]),
    Slice(&'a [EntityId]),
    Set(&'a HashSet<EntityId>),
}

impl<'a> EntityExcludeFilter<'a> {
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::None => true,
            Self::Single(_) => false,
            Self::DfsRange { tin, tout } => tin >= tout,
            Self::DfsRanges(ranges) => ranges.is_empty(),
            Self::Slice(ids) => ids.is_empty(),
            Self::Set(set) => set.is_empty(),
        }
    }

    #[inline]
    pub fn excludes(&self, id: EntityId, dfs_in: u32) -> bool {
        match self {
            Self::None => false,
            Self::Single(excl) => id == *excl,
            Self::DfsRange { tin, tout } => dfs_in != u32::MAX && dfs_in >= *tin && dfs_in < *tout,
            Self::DfsRanges(ranges) => {
                dfs_in != u32::MAX
                    && ranges
                        .iter()
                        .any(|&(tin, tout)| dfs_in >= tin && dfs_in < tout)
            }
            Self::Slice(ids) => ids.contains(&id),
            Self::Set(set) => !set.is_empty() && set.contains(&id),
        }
    }

    /// Build a zero-allocation O(1) `DfsRange` filter for `root`'s subtree when `world` has an
    /// up-to-date hierarchy cache, falling back safely to a live cycle-safe `&Children` DFS into
    /// `fallback_ids` if hierarchy topology has not been rebuilt yet.
    pub fn from_subtree(
        world: &GameWorld,
        root: EntityId,
        fallback_ids: &'a mut Vec<EntityId>,
    ) -> Self {
        if let Some((tin, tout)) = world.subtree_dfs_range(root) {
            return Self::DfsRange { tin, tout };
        }
        collect_entity_subtree_ids_vec(world, root, fallback_ids);
        if fallback_ids.is_empty() {
            Self::None
        } else {
            Self::Slice(fallback_ids.as_slice())
        }
    }
}

fn eval_solids_raw(
    solids: &[(EntityId, String, engine_splat::scene_script::SolidNode)],
    p: Vec3,
) -> (f32, Option<usize>) {
    let mut dist = f32::INFINITY;
    let mut best = None;
    let mut has_positive = false;

    for (i, (_, _, node)) in solids.iter().enumerate() {
        let is_sub_or_isect = matches!(
            node.op,
            CsgOp::Subtract
                | CsgOp::SmoothSubtract { .. }
                | CsgOp::Intersect
                | CsgOp::SmoothIntersect { .. }
        );
        if !has_positive && is_sub_or_isect {
            continue;
        }
        let (local, min_s) = world_to_local(p, Vec3::from(node.pos), node.rot_deg, node.scale);
        let d = eval_shape_with_modifiers(&node.shape, &node.modifiers, local) * min_s;
        if !has_positive {
            dist = d;
            best = Some(i);
            has_positive = true;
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
    /// Pre-order DFS entry timestamp from `GameWorld` (`u32::MAX` if unavailable) for O(1) subtree exclusion.
    pub dfs_in: u32,
}

impl CachedSolidSpatial {
    fn from_node(node: &engine_splat::scene_script::SolidNode, dfs_in: u32) -> Self {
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
            dfs_in,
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
    pub dfs_in: u32,
    pub global: Mat4,
    pub inv_global: Mat4,
    pub inv_transpose: Mat4,
    pub is_tilted: bool,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub grid: Arc<HeightfieldGrid>,
    /// Structural fingerprint of `TerrainComp` enabling zero-copy `Arc<HeightfieldGrid>` reuse on cache rebuilds.
    pub fingerprint: u64,
    /// Precomputed camera-probe layer mask (`ColliderLayerComp` bitmask with ancestor non-solid veto).
    pub camera_layer_bits: u32,
}

impl CachedTerrainSpatial {
    fn from_comp_reusing(
        entity_id: EntityId,
        dfs_in: u32,
        global: Mat4,
        tc: &TerrainComp,
        camera_layer_bits: u32,
        prev_grid: Option<(u64, &Arc<HeightfieldGrid>)>,
    ) -> Self {
        let (m, inv) = if global.is_finite() && global.determinant().abs() > 1e-8 {
            (global, global.inverse())
        } else {
            (Mat4::IDENTITY, Mat4::IDENTITY)
        };
        let inv_transpose = inv.transpose();
        let is_tilted = m.y_axis.x.abs() > 1e-4 || m.y_axis.z.abs() > 1e-4;
        let fingerprint = tc.structural_fingerprint();
        let grid = match prev_grid {
            Some((prev_fp, arc)) if prev_fp == fingerprint => Arc::clone(arc),
            _ => Arc::new(tc.grid_cow().into_owned()),
        };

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
            dfs_in,
            global: m,
            inv_global: inv,
            inv_transpose,
            is_tilted,
            aabb_min: wmin,
            aabb_max: wmax,
            grid,
            fingerprint,
            camera_layer_bits,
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

/// Resolve the effective camera-occlusion `ColliderLayerComp::layer_bits` for `id`:
/// 1. Ancestor non-solid veto (up to 64 hops): if self or any ancestor has `ColliderLayerComp(!solid || trigger_only)`
///    or an inherent non-solid engine component (`TriggerVolumeComp`, `VfxEmitterComp`, `ParticleVolumeComp`,
///    `ClothSheetComp`, `PixelMaterialComp { shading_model: VolumetricMedia }`), returns `0` (never blocks camera).
/// 2. Otherwise returns the nearest explicit `ColliderLayerComp::layer_bits` walking up from self,
///    defaulting to `0x0000_0001` (`ColliderLayerComp::default().layer_bits`) when absent.
///
/// Used ONLY by camera occlusion probes (leaves VFX/physics shared spatial queries untouched).
pub fn resolve_camera_effective_layer_bits(world: &GameWorld, id: EntityId) -> u32 {
    let mut nearest_bits: Option<u32> = None;
    let mut cur = Some(id);
    for _ in 0..64 {
        let Some(cid) = cur else {
            break;
        };
        if let Some(e) = world.hecs_entity(cid) {
            if let Ok(col) = world.ecs.get::<&ColliderLayerComp>(e) {
                if !col.solid || col.trigger_only {
                    return 0;
                }
                if nearest_bits.is_none() {
                    nearest_bits = Some(col.layer_bits);
                }
            }
            if world.ecs.get::<&TriggerVolumeComp>(e).is_ok()
                || world.ecs.get::<&VfxEmitterComp>(e).is_ok()
                || world.ecs.get::<&ParticleVolumeComp>(e).is_ok()
                || world.ecs.get::<&ClothSheetComp>(e).is_ok()
                || world
                    .ecs
                    .get::<&PixelMaterialComp>(e)
                    .ok()
                    .is_some_and(|m| m.shading_model == ShadingModel::VolumetricMedia)
            {
                return 0;
            }
        }
        cur = world.parent_of(cid);
    }
    nearest_bits.unwrap_or(0x0000_0001)
}

#[inline]
fn is_dynamic_solid_entity(world: &GameWorld, id: EntityId) -> bool {
    let mut cur = Some(id);
    for _ in 0..64 {
        let Some(cid) = cur else {
            break;
        };
        if let Some(e) = world.hecs_entity(cid) {
            if world.ecs.get::<&CharacterControllerComp>(e).is_ok()
                || world.ecs.get::<&MpmBodyComp>(e).is_ok()
            {
                return true;
            }
        }
        cur = world.parent_of(cid);
    }
    false
}

/// Detailed hit returned by `WorldSpatialCache::sphere_cast_detailed`.
#[derive(Clone, Debug)]
pub struct SpatialSweepHit {
    pub entity_id: EntityId,
    pub pos: Vec3,
    pub normal: Vec3,
    pub distance: f32,
}

/// Per-frame cached world SDF solids & terrains so VFX particle collision & spatial probes
/// avoid redundant ECS traversal, `collect_world_solids`, terrain grid lookups, and per-probe allocations.
#[derive(Clone)]
pub struct WorldSpatialCache {
    pub solids: Vec<(EntityId, String, engine_splat::scene_script::SolidNode)>,
    pub solid_spatial: Vec<CachedSolidSpatial>,
    /// Per-solid effective camera layer bits (parallel to `solids`; used ONLY by camera occlusion probes).
    pub solid_camera_layer_bits: Vec<u32>,
    /// Indices into `solids` belonging to dynamic entities (`CharacterControllerComp`/`MpmBodyComp`)
    /// so lightweight per-tick refreshes can update dynamic candidates without rebuilding terrains.
    pub dynamic_solid_indices: Vec<usize>,
    pub has_non_union_csg: bool,
    pub solids_union_aabb_min: Vec3,
    pub solids_union_aabb_max: Vec3,
    pub solids_max_scale_ratio: f32,
    pub terrains: Vec<CachedTerrainSpatial>,
    /// Entity tags indexed by `EntityId` (used for tag-based spatial query exclusion).
    pub entity_tags: HashMap<EntityId, Vec<String>>,
    /// Active parent -> children adjacency (used for subtree-based spatial query exclusion).
    pub children_map: HashMap<EntityId, Vec<EntityId>>,
}

impl WorldSpatialCache {
    pub fn build(world: &GameWorld) -> Self {
        Self::build_reusing(world, None)
    }

    /// Build a `WorldSpatialCache`, reusing unchanged `Arc<HeightfieldGrid>` allocations from `prev`.
    pub fn build_reusing(world: &GameWorld, prev: Option<&WorldSpatialCache>) -> Self {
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
        let mut solid_camera_layer_bits = Vec::with_capacity(solids.len());
        let mut dynamic_solid_indices = Vec::new();
        let mut has_non_union_csg = false;
        let mut umin = Vec3::splat(f32::INFINITY);
        let mut umax = Vec3::splat(f32::NEG_INFINITY);
        let mut max_ratio = 1.0f32;
        for (i, (eid, _, node)) in solids.iter().enumerate() {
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
            let dfs_in = world.entity_dfs_in(*eid).unwrap_or(u32::MAX);
            let cs = CachedSolidSpatial::from_node(node, dfs_in);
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
            solid_camera_layer_bits.push(resolve_camera_effective_layer_bits(world, *eid));
            if is_dynamic_solid_entity(world, *eid) {
                dynamic_solid_indices.push(i);
            }
        }

        let mut terrains: Vec<CachedTerrainSpatial> = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, &gt, tc))| {
                if !eff.0 {
                    return None;
                }
                let dfs_in = world.entity_dfs_in(id).unwrap_or(u32::MAX);
                let layer_bits = resolve_camera_effective_layer_bits(world, id);
                let prev_grid = prev.and_then(|p| {
                    p.terrains
                        .iter()
                        .find(|t| t.entity_id == id)
                        .map(|t| (t.fingerprint, &t.grid))
                });
                Some(CachedTerrainSpatial::from_comp_reusing(
                    id,
                    dfs_in,
                    gt.0,
                    tc,
                    layer_bits,
                    prev_grid,
                ))
            })
            .collect();
        terrains.sort_unstable_by_key(|t| t.entity_id.0);

        let mut entity_tags: HashMap<EntityId, Vec<String>> = HashMap::new();
        for (_, (&id, tags)) in world.ecs.query::<(&EntityId, &Tags)>().iter() {
            if !tags.0.is_empty() {
                entity_tags.insert(id, tags.0.clone());
            }
        }
        let mut children_map: HashMap<EntityId, Vec<EntityId>> = HashMap::new();
        for &id in world.entity_ids() {
            let children = world.children_of(id);
            if !children.is_empty() {
                children_map.insert(id, children);
            }
        }

        Self {
            solids,
            solid_spatial,
            solid_camera_layer_bits,
            dynamic_solid_indices,
            has_non_union_csg,
            solids_union_aabb_min: umin,
            solids_union_aabb_max: umax,
            solids_max_scale_ratio: max_ratio,
            terrains,
            entity_tags,
            children_map,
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
        self.raycast_terrains_filter(origin, dir, max_dist, &EntityExcludeFilter::None)
    }

    /// Analytic terrain raycast honoring an `EntityExcludeFilter` (O(1) subtree / single / set skip).
    pub fn raycast_terrains_filter(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        filter: &EntityExcludeFilter<'_>,
    ) -> Option<f32> {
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
            if filter.excludes(t.entity_id, t.dfs_in) {
                continue;
            }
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

    /// Sphere-trace / swept-radius raycast against cached SDF solids (zero per-ray ECS traversal,
    /// zero heap allocation). Excludes `ignore_entity` so a SpringArm never self-clips.
    pub fn raycast_solids_with_radius(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        ignore_entity: Option<EntityId>,
    ) -> Option<f32> {
        let filter = match ignore_entity {
            Some(id) => EntityExcludeFilter::Single(id),
            None => EntityExcludeFilter::None,
        };
        self.raycast_solids_with_radius_filter(origin, dir, max_dist, probe_radius, &filter)
    }

    /// Sphere-swept SDF raycast ignoring an entire entity set (e.g. player character + child limbs/props).
    pub fn raycast_solids_with_radius_ignoring(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        ignore_entities: &HashSet<EntityId>,
    ) -> Option<f32> {
        let filter = if ignore_entities.is_empty() {
            EntityExcludeFilter::None
        } else {
            EntityExcludeFilter::Set(ignore_entities)
        };
        self.raycast_solids_with_radius_filter(origin, dir, max_dist, probe_radius, &filter)
    }

    /// Sphere-swept SDF raycast honoring a zero-allocation `EntityExcludeFilter` (including O(1)
    /// `DfsRange` subtree exclusion) with broad-phase inflated ray-corridor pre-culling.
    pub fn raycast_solids_with_radius_filter(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        filter: &EntityExcludeFilter<'_>,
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

        // Broad-phase pre-filter: run exclusion + conservative ray-corridor AABB culling ONCE
        // before the 128-step march (eliminates 128x inner-loop filter checks and off-ray solids).
        let mut stack_cands = [0usize; 64];
        let mut stack_len = 0usize;
        let mut heap_cands: Vec<usize> = Vec::new();
        let mut t_start = max_dist;
        let mut t_end = 0.0f32;

        for (idx, ((eid, _, node), cs)) in self.solids.iter().zip(self.solid_spatial.iter()).enumerate()
        {
            if filter.excludes(*eid, cs.dfs_in) {
                continue;
            }
            if matches!(node.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. }) {
                continue;
            }
            // Account for non-uniform scale shrinkage (`d = local * min_scale`) so corridor culling is strictly conservative.
            let pad = Vec3::splat((r + 0.01) * cs.scale_ratio + cs.smooth_k + 0.02);
            let Some((tn, tf)) =
                ray_aabb_hit_interval(origin, dir, cs.aabb_min - pad, cs.aabb_max + pad, max_dist)
            else {
                continue;
            };
            t_start = t_start.min(tn);
            t_end = t_end.max(tf);
            if heap_cands.is_empty() && stack_len < stack_cands.len() {
                stack_cands[stack_len] = idx;
                stack_len += 1;
            } else {
                if heap_cands.is_empty() {
                    heap_cands.reserve(stack_len + 16);
                    heap_cands.extend_from_slice(&stack_cands[..stack_len]);
                }
                heap_cands.push(idx);
            }
        }

        let cands: &[usize] = if !heap_cands.is_empty() {
            &heap_cands
        } else {
            &stack_cands[..stack_len]
        };
        if cands.is_empty() {
            return None;
        }

        let mut t = t_start.max(0.08);
        let t_limit = t_end.min(max_dist);
        for _ in 0..128 {
            if t > t_limit {
                break;
            }
            let p = origin + dir * t;
            let mut best_d = f32::INFINITY;
            for &idx in cands {
                let (_, _, ref node) = self.solids[idx];
                let cs = &self.solid_spatial[idx];
                if best_d.is_finite() {
                    let world_margin = best_d.max(0.0) * cs.scale_ratio;
                    if aabb_distance_sq(p, cs.aabb_min, cs.aabb_max) > world_margin * world_margin {
                        continue;
                    }
                }
                let d = cs.eval_node(node, p);
                best_d = best_d.min(d);
            }
            if !best_d.is_finite() {
                return None;
            }
            let cleared = best_d - r;
            if cleared < 0.004 {
                return Some(t);
            }
            t += cleared.max(0.02);
        }
        None
    }

    /// Expand explicit entity IDs, recursive subtrees, and tag matches (plus tagged entities' subtrees)
    /// into a cycle-safe exclusion set for spatial ray/sphere queries.
    pub fn expand_exclusions(
        &self,
        ignore_entities: &[EntityId],
        ignore_subtrees: &[EntityId],
        ignore_tags: &[String],
    ) -> HashSet<EntityId> {
        let mut excluded = HashSet::new();
        for &id in ignore_entities {
            excluded.insert(id);
        }
        let mut stack: Vec<EntityId> = ignore_subtrees.to_vec();
        if !ignore_tags.is_empty() {
            for (&id, tags) in &self.entity_tags {
                if tags.iter().any(|t| ignore_tags.iter().any(|q| q == t)) {
                    stack.push(id);
                }
            }
        }
        while let Some(id) = stack.pop() {
            if !excluded.insert(id) {
                continue;
            }
            if let Some(children) = self.children_map.get(&id) {
                for &child in children {
                    if !excluded.contains(&child) {
                        stack.push(child);
                    }
                }
            }
        }
        excluded
    }

    fn sphere_cast_solids_detailed(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        ignore: &HashSet<EntityId>,
    ) -> Option<SpatialSweepHit> {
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
        let mut t = if r > 1e-4 { 0.04f32 } else { 0.01f32 };
        for _ in 0..128 {
            if t > max_dist {
                break;
            }
            let p = origin + dir * t;
            let mut best_d = f32::INFINITY;
            let mut best_idx: Option<usize> = None;
            for (idx, ((eid, _, node), cs)) in
                self.solids.iter().zip(self.solid_spatial.iter()).enumerate()
            {
                if ignore.contains(eid) {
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
                if d < best_d {
                    best_d = d;
                    best_idx = Some(idx);
                }
            }
            if !best_d.is_finite() {
                return None;
            }
            let cleared = best_d - r;
            if cleared < 0.004 {
                let idx = best_idx?;
                let (eid, _, node) = &self.solids[idx];
                let cs = &self.solid_spatial[idx];
                let eps = 0.005f32;
                let gx = cs.eval_node(node, p + Vec3::X * eps)
                    - cs.eval_node(node, p - Vec3::X * eps);
                let gy = cs.eval_node(node, p + Vec3::Y * eps)
                    - cs.eval_node(node, p - Vec3::Y * eps);
                let gz = cs.eval_node(node, p + Vec3::Z * eps)
                    - cs.eval_node(node, p - Vec3::Z * eps);
                let mut normal = Vec3::new(gx, gy, gz).normalize_or_zero();
                if !normal.is_finite() || normal.length_squared() < 0.25 {
                    normal = -dir;
                }
                let contact_pos = if r > 1e-4 { p - normal * r } else { p };
                return Some(SpatialSweepHit {
                    entity_id: *eid,
                    pos: contact_pos,
                    normal,
                    distance: t,
                });
            }
            t += cleared.max(0.02);
        }
        None
    }

    /// Unified raycast (`probe_radius == 0`) or sphere-cast (`probe_radius > 0`) against cached SDF solids
    /// and `TerrainComp` heightfields, skipping every entity in `ignore`.
    pub fn sphere_cast_detailed(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        ignore: &HashSet<EntityId>,
    ) -> Option<SpatialSweepHit> {
        if !origin.is_finite()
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
        let r = if probe_radius.is_finite() {
            probe_radius.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let mut best = self.sphere_cast_solids_detailed(origin, dir, max_dist, r, ignore);
        let mut limit = best.as_ref().map(|h| h.distance).unwrap_or(max_dist);

        for t_entry in &self.terrains {
            if ignore.contains(&t_entry.entity_id) {
                continue;
            }
            let pad = Vec3::splat(r + 0.05);
            if ray_aabb_hit(origin, dir, t_entry.aabb_min - pad, t_entry.aabb_max + pad, limit)
                .is_none()
            {
                continue;
            }
            if r <= 1e-4 {
                if let Some(hit) =
                    TerrainComp::raycast_with_grid(&t_entry.grid, t_entry.global, origin, dir, limit)
                {
                    limit = hit.distance;
                    best = Some(SpatialSweepHit {
                        entity_id: t_entry.entity_id,
                        pos: Vec3::from(hit.position),
                        normal: Vec3::from(hit.normal).normalize_or_zero(),
                        distance: hit.distance,
                    });
                }
            } else {
                // Sphere-trace against terrain heightfield signed distance so grazing sweeps stay above ground.
                let mut dist = 0.04f32;
                for _ in 0..96 {
                    if dist > limit {
                        break;
                    }
                    let p = origin + dir * dist;
                    if let Some((sd, n)) =
                        t_entry.sample_signed_distance_and_normal(p, limit + r + 1.0)
                    {
                        let cleared = sd - r;
                        if cleared < 0.004 {
                            limit = dist;
                            let normal = if n.is_finite() && n.length_squared() > 0.25 {
                                n.normalize()
                            } else {
                                Vec3::Y
                            };
                            best = Some(SpatialSweepHit {
                                entity_id: t_entry.entity_id,
                                pos: p - normal * r,
                                normal,
                                distance: dist,
                            });
                            break;
                        }
                        dist += cleared.max(0.03);
                    } else {
                        dist += 0.25;
                    }
                }
            }
        }
        best
    }

    /// Lightweight in-place refresh of dynamic solid transforms (entities with `CharacterControllerComp`
    /// or `MpmBodyComp`) without rebuilding static solids or heightfield terrains.
    pub fn refresh_dynamic_solids(&mut self, world: &GameWorld) {
        if self.dynamic_solid_indices.is_empty() {
            return;
        }
        for &idx in &self.dynamic_solid_indices {
            let Some((eid, _, node)) = self.solids.get_mut(idx) else {
                continue;
            };
            let Some(e) = world.hecs_entity(*eid) else {
                continue;
            };
            if let Ok(gt) = world.ecs.get::<&GlobalTransform>(e) {
                if gt.0.is_finite() && gt.0.determinant().abs() > 1e-8 {
                    let (scale, rot, pos) = gt.0.to_scale_rotation_translation();
                    let (ry, rx, rz) = rot.to_euler(EulerRot::YXZ);
                    node.pos = pos.to_array();
                    node.rot_deg = [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()];
                    node.scale = scale.to_array();
                    let dfs_in = world.entity_dfs_in(*eid).unwrap_or(u32::MAX);
                    self.solid_spatial[idx] = CachedSolidSpatial::from_node(node, dfs_in);
                }
            }
            self.solid_camera_layer_bits[idx] = resolve_camera_effective_layer_bits(world, *eid);
        }
    }

    #[inline]
    fn eval_single_camera_solid(&self, idx: usize, p: Vec3) -> f32 {
        self.solid_spatial[idx].eval_node(&self.solids[idx].2, p)
    }

    #[inline]
    fn eval_camera_solids_filtered(
        &self,
        p: Vec3,
        collision_mask: u32,
        ignore_entities: &HashSet<EntityId>,
        exempt_solid_idx: Option<usize>,
    ) -> (f32, Option<usize>) {
        let mut best_d = f32::INFINITY;
        let mut best_idx: Option<usize> = None;
        for (idx, (((eid, _, node), cs), &layer_bits)) in self
            .solids
            .iter()
            .zip(self.solid_spatial.iter())
            .zip(self.solid_camera_layer_bits.iter())
            .enumerate()
        {
            if Some(idx) == exempt_solid_idx {
                continue;
            }
            if (layer_bits & collision_mask) == 0 || ignore_entities.contains(eid) {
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
            if d < best_d {
                best_d = d;
                best_idx = Some(idx);
            }
        }
        (best_d, best_idx)
    }

    #[inline]
    fn estimate_single_solid_normal(&self, idx: usize, p: Vec3) -> Vec3 {
        let eps = 1e-3;
        let nx = self.eval_single_camera_solid(idx, p + Vec3::X * eps)
            - self.eval_single_camera_solid(idx, p - Vec3::X * eps);
        let ny = self.eval_single_camera_solid(idx, p + Vec3::Y * eps)
            - self.eval_single_camera_solid(idx, p - Vec3::Y * eps);
        let nz = self.eval_single_camera_solid(idx, p + Vec3::Z * eps)
            - self.eval_single_camera_solid(idx, p - Vec3::Z * eps);
        Vec3::new(nx, ny, nz).normalize_or_zero()
    }

    #[inline]
    fn eval_camera_terrains_filtered(
        &self,
        p: Vec3,
        max_check: f32,
        collision_mask: u32,
        ignore_entities: &HashSet<EntityId>,
        exempt_terrain_idx: Option<usize>,
    ) -> (f32, Option<(usize, Vec3)>) {
        let mut best_d = f32::INFINITY;
        let mut best_info: Option<(usize, Vec3)> = None;
        for (tidx, t) in self.terrains.iter().enumerate() {
            if Some(tidx) == exempt_terrain_idx {
                continue;
            }
            if (t.camera_layer_bits & collision_mask) == 0 || ignore_entities.contains(&t.entity_id)
            {
                continue;
            }
            if let Some((sd, wn)) = t.sample_signed_distance_and_normal(p, max_check) {
                if sd < best_d {
                    best_d = sd;
                    best_info = Some((tidx, wn));
                }
            }
        }
        (best_d, best_info)
    }

    /// Conservative multi-ray camera occlusion sweep returning the **earliest safe sphere-center distance**
    /// along `dir` in `[0.0, max_dist]` (caller MUST NOT subtract `probe_radius` again).
    pub fn probe_spring_arm_safe_center_dist(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        probe_radius: f32,
        collision_mask: u32,
        ignore_entities: &HashSet<EntityId>,
    ) -> Option<f32> {
        if !origin.is_finite()
            || !dir.is_finite()
            || !max_dist.is_finite()
            || max_dist <= 0.0
            || collision_mask == 0
        {
            return None;
        }
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        if self.solids.is_empty() && self.terrains.is_empty() {
            return None;
        }
        let r = probe_radius.clamp(0.03, 1.5);

        let up_ref = if dir.y.abs() > 0.94 { Vec3::X } else { Vec3::Y };
        let right = dir.cross(up_ref).normalize_or_zero();
        let up = right.cross(dir).normalize_or_zero();

        const MAX_SWEEP_STEPS: usize = 4096;
        const CLEAR_EPS: f32 = 0.004;

        let sweep_ray = |ray_origin: Vec3, ray_dir: Vec3, ray_max: f32, sweep_r: f32| -> Option<f32> {
            if ray_max <= 0.0 {
                return None;
            }
            let min_step = (sweep_r * 0.25).clamp(0.005, 0.05);
            let micro_probe = (sweep_r * 0.25).min(0.005);
            let terrain_query_pad = (sweep_r + 4.0).max(6.0);

            let eval_all = |p: Vec3, ex_s: Option<usize>, ex_t: Option<usize>| -> f32 {
                let (sd, _) =
                    self.eval_camera_solids_filtered(p, collision_mask, ignore_entities, ex_s);
                let (td, _) = self.eval_camera_terrains_filtered(
                    p,
                    terrain_query_pad,
                    collision_mask,
                    ignore_entities,
                    ex_t,
                );
                sd.min(td)
            };

            let mut exempt_solid: Option<(usize, f32)> = None;
            let mut exempt_terrain: Option<(usize, f32)> = None;
            {
                let (sd0, sidx0) =
                    self.eval_camera_solids_filtered(ray_origin, collision_mask, ignore_entities, None);
                if let Some(si) = sidx0 {
                    if sd0 - sweep_r <= CLEAR_EPS && sd0 >= 0.0 {
                        let n = self.estimate_single_solid_normal(si, ray_origin);
                        if n.length_squared() > 0.25 && ray_dir.dot(n) > 0.25 {
                            let d_micro =
                                self.eval_single_camera_solid(si, ray_origin + ray_dir * micro_probe);
                            if d_micro > sd0 + 0.001 {
                                exempt_solid = Some((si, sd0));
                            }
                        }
                    }
                }
                let (td0, tinfo0) = self.eval_camera_terrains_filtered(
                    ray_origin,
                    terrain_query_pad,
                    collision_mask,
                    ignore_entities,
                    None,
                );
                if let Some((ti, wn)) = tinfo0 {
                    if td0 - sweep_r <= CLEAR_EPS && td0 >= 0.0 && ray_dir.dot(wn) > 0.25 {
                        if let Some((d_micro, _)) = self.terrains[ti]
                            .sample_signed_distance_and_normal(
                                ray_origin + ray_dir * micro_probe,
                                terrain_query_pad,
                            )
                        {
                            if d_micro > td0 + 0.001 {
                                exempt_terrain = Some((ti, td0));
                            }
                        }
                    }
                }
            }

            let mut t = 0.0f32;
            let mut prev_safe_t = 0.0f32;
            let mut had_safe_point = false;

            for _ in 0..MAX_SWEEP_STEPS {
                let p = ray_origin + ray_dir * t;

                if let Some((si, prev_ex_d)) = exempt_solid {
                    if t > 0.0 {
                        let cur_d = self.eval_single_camera_solid(si, p);
                        if cur_d >= sweep_r + 0.02 || cur_d <= prev_ex_d + 1e-4 {
                            exempt_solid = None;
                        } else {
                            exempt_solid = Some((si, cur_d));
                        }
                    }
                }
                if let Some((ti, prev_ex_d)) = exempt_terrain {
                    if t > 0.0 {
                        let cur_opt = self.terrains[ti]
                            .sample_signed_distance_and_normal(p, terrain_query_pad)
                            .map(|(d, _)| d);
                        match cur_opt {
                            Some(cur_d)
                                if cur_d < sweep_r + 0.02 && cur_d > prev_ex_d + 1e-4 =>
                            {
                                exempt_terrain = Some((ti, cur_d));
                            }
                            _ => {
                                exempt_terrain = None;
                            }
                        }
                    }
                }

                let ex_s = exempt_solid.map(|(i, _)| i);
                let ex_t = exempt_terrain.map(|(i, _)| i);
                let best_d = eval_all(p, ex_s, ex_t);
                if !best_d.is_finite() {
                    return None;
                }
                let cleared = best_d - sweep_r;
                if cleared <= CLEAR_EPS {
                    if !had_safe_point {
                        return Some(0.0);
                    }
                    let mut lo = prev_safe_t;
                    let mut hi = t;
                    for _ in 0..5 {
                        let mid = 0.5 * (lo + hi);
                        let pm = ray_origin + ray_dir * mid;
                        let dm = eval_all(pm, ex_s, ex_t) - sweep_r;
                        if dm <= CLEAR_EPS {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    return Some(lo.max(0.0));
                }

                prev_safe_t = t;
                had_safe_point = true;
                if t >= ray_max {
                    return None;
                }
                let step = cleared.max(min_step);
                t = (t + step).min(ray_max);
            }

            Some(prev_safe_t.max(0.0))
        };

        let mut best: Option<f32> = sweep_ray(origin, dir, max_dist, r);

        let whisker_w = r * 1.15;
        let whisker_h = r * 0.70;
        let whisker_r = (r * 0.45).clamp(0.03, 0.75);
        let whisker_offsets = [
            right * whisker_w + up * whisker_h,
            -right * whisker_w + up * whisker_h,
            right * whisker_w - up * whisker_h,
            -right * whisker_w - up * whisker_h,
        ];
        for off in whisker_offsets {
            let cur_lim = best.unwrap_or(max_dist);
            if cur_lim <= 0.01 {
                break;
            }
            let w_origin = origin + off * 0.25;
            let w_end = origin + dir * cur_lim + off;
            let w_vec = w_end - w_origin;
            let w_len = w_vec.length();
            if w_len <= 1e-4 {
                continue;
            }
            let w_dir = w_vec / w_len;
            if let Some(wh) = sweep_ray(w_origin, w_dir, w_len, whisker_r) {
                let proj_d = (w_origin + w_dir * wh - origin).dot(dir).clamp(0.0, cur_lim);
                best = Some(best.map(|b| b.min(proj_d)).unwrap_or(proj_d));
            }
        }

        if !self.terrains.is_empty() {
            let cur_lim = best.unwrap_or(max_dist);
            if cur_lim > 0.01 {
                let low_end = origin + dir * cur_lim - up * (r * 0.55);
                let low_vec = low_end - origin;
                let low_len = low_vec.length();
                if low_len > 1e-4 {
                    let low_dir = low_vec / low_len;
                    if let Some(lh) = sweep_ray(origin, low_dir, low_len, (r * 0.65).clamp(0.03, 1.0))
                    {
                        let proj_d = (low_dir * lh).dot(dir).clamp(0.0, cur_lim);
                        best = Some(best.map(|b| b.min(proj_d)).unwrap_or(proj_d));
                    }
                }
            }
        }

        best
    }
}

/// Live cycle-safe `&Children` DFS fallback used only when `GameWorld` hierarchy cache is stale.
fn collect_entity_subtree_ids_vec(world: &GameWorld, root: EntityId, out: &mut Vec<EntityId>) {
    out.clear();
    if world.hecs_entity(root).is_none() {
        return;
    }
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        out.push(id);
        if let Ok(ch) = world.ecs.get::<&Children>(e) {
            // Push in reverse so pop order preserves natural child order
            for &child in ch.0.iter().rev() {
                if !visited.contains(&child) && world.hecs_entity(child).is_some() {
                    stack.push(child);
                }
            }
        }
    }
}

/// Append `root` and all live recursive descendant `EntityId`s in `world` into `out` (cycle-safe).
/// Uses the O(1) pre-order `GameWorld::subtree_slice` when available (zero `&Children` lookups).
pub fn collect_entity_subtree_ids_into(
    world: &GameWorld,
    root: EntityId,
    out: &mut HashSet<EntityId>,
) {
    if let Some(slice) = world.subtree_slice(root) {
        out.reserve(slice.len());
        out.extend(slice.iter().copied());
        return;
    }
    if world.hecs_entity(root).is_none() {
        return;
    }
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !out.insert(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(ch) = world.ecs.get::<&Children>(e) {
            for &child in &ch.0 {
                if !out.contains(&child) && world.hecs_entity(child).is_some() {
                    stack.push(child);
                }
            }
        }
    }
}

/// Collect `root` and all live recursive descendant `EntityId`s in `world` (cycle-safe).
/// Returns an empty set if `root` does not exist in `world`.
pub fn collect_entity_subtree_ids(world: &GameWorld, root: EntityId) -> HashSet<EntityId> {
    let mut visited = HashSet::new();
    collect_entity_subtree_ids_into(world, root, &mut visited);
    visited
}

/// World-space union AABB `(min, max)` across `root` and all active descendants in `world`.
/// Returns `None` when `root` does not exist or no active renderable geometry is found in the subtree.
pub fn compute_entity_subtree_world_aabb(
    world: &GameWorld,
    assets: &mut AssetServer,
    root: EntityId,
    default_res: f32,
) -> Option<(Vec3, Vec3)> {
    let mut fallback_ids = Vec::new();
    let ids: &[EntityId] = if let Some(slice) = world.subtree_slice(root) {
        slice
    } else {
        collect_entity_subtree_ids_vec(world, root, &mut fallback_ids);
        &fallback_ids
    };
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut found = false;
    for &id in ids {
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

/// Analytic raycast against SDF solids, `TerrainComp` heightfields, and `DestructibleVoxelComp` (zero GPU required).
pub fn raycast_world_sdf(
    world: &GameWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> RaycastHit {
    raycast_world_sdf_filter(world, origin, dir, max_dist, &EntityExcludeFilter::None)
}

/// Analytic raycast against SDF solids, `TerrainComp`, and `DestructibleVoxelComp`,
/// skipping any entity listed in `excluded`.
pub fn raycast_world_sdf_excluding(
    world: &GameWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    excluded: &HashSet<EntityId>,
) -> RaycastHit {
    let filter = if excluded.is_empty() {
        EntityExcludeFilter::None
    } else {
        EntityExcludeFilter::Set(excluded)
    };
    raycast_world_sdf_filter(world, origin, dir, max_dist, &filter)
}

/// Analytic raycast against SDF solids, `TerrainComp`, and `DestructibleVoxelComp`,
/// honoring a zero-allocation `EntityExcludeFilter` (including O(1) `DfsRange` subtree exclusion).
pub fn raycast_world_sdf_filter(
    world: &GameWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    filter: &EntityExcludeFilter<'_>,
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

    // 1. Sphere-trace SDF solids with broad-phase corridor / union-AABB culling
    let mut solids = if world
        .ecs
        .query::<&engine_splat::ProceduralSdfComp>()
        .iter()
        .next()
        .is_some()
    {
        let mut s = collect_world_solids(world);
        if !filter.is_empty() {
            s.retain(|(id, _, _)| !filter.excludes(*id, world.entity_dfs_in(*id).unwrap_or(u32::MAX)));
        }
        s
    } else {
        Vec::new()
    };

    if !solids.is_empty() {
        let mut has_non_union = false;
        let mut has_positive = false;
        let mut union_min = Vec3::splat(f32::INFINITY);
        let mut union_max = Vec3::splat(f32::NEG_INFINITY);
        let mut max_pad = 0.04f32;
        let mut spatial_bounds: Vec<CachedSolidSpatial> = Vec::with_capacity(solids.len());

        for (_, _, node) in &solids {
            let is_non_union = matches!(
                node.op,
                CsgOp::Subtract
                    | CsgOp::Intersect
                    | CsgOp::SmoothSubtract { .. }
                    | CsgOp::SmoothIntersect { .. }
            );
            if is_non_union {
                has_non_union = true;
            }
            let cs = CachedSolidSpatial::from_node(node, u32::MAX);
            if !matches!(node.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. })
                && (!is_non_union || has_positive)
            {
                if !is_non_union {
                    has_positive = true;
                }
                let pad = 0.02 * cs.scale_ratio + cs.smooth_k + 0.02;
                max_pad = max_pad.max(pad);
                union_min = union_min.min(cs.aabb_min - Vec3::splat(pad));
                union_max = union_max.max(cs.aabb_max + Vec3::splat(pad));
            }
            spatial_bounds.push(cs);
        }

        let march_window = if !has_positive || !union_min.is_finite() || !union_max.is_finite() {
            None
        } else if !has_non_union {
            // Pure union / smooth-union: keep only solids intersecting the inflated ray corridor.
            let mut t_start = max_dist;
            let mut t_end = 0.0f32;
            let mut keep_idx = 0usize;
            for i in 0..solids.len() {
                let cs = &spatial_bounds[i];
                let pad = Vec3::splat(0.02 * cs.scale_ratio + cs.smooth_k + 0.02);
                if let Some((tn, tf)) =
                    ray_aabb_hit_interval(origin, dir, cs.aabb_min - pad, cs.aabb_max + pad, max_dist)
                {
                    t_start = t_start.min(tn);
                    t_end = t_end.max(tf);
                    if keep_idx != i {
                        solids.swap(keep_idx, i);
                    }
                    keep_idx += 1;
                }
            }
            solids.truncate(keep_idx);
            if solids.is_empty() {
                None
            } else {
                Some((t_start.max(0.0), t_end.min(max_dist)))
            }
        } else {
            ray_aabb_hit_interval(
                origin,
                dir,
                union_min - Vec3::splat(max_pad),
                union_max + Vec3::splat(max_pad),
                max_dist,
            )
        };

        if let Some((t_start, t_end)) = march_window {
            let mut t = t_start;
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
                if t > t_end {
                    break;
                }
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
            let keep = eff.0
                && !filter.excludes(id, world.entity_dfs_in(id).unwrap_or(u32::MAX));
            keep.then_some((id, gt.0, tc, nm))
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
            let keep = eff.0
                && !filter.excludes(id, world.entity_dfs_in(id).unwrap_or(u32::MAX));
            keep.then_some((id, gt.0, dv, nm))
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

/// Ray-AABB slab test returning `Some((t_near, t_far))` clamped to `[0, max_t]`.
#[inline]
fn ray_aabb_hit_interval(
    origin: Vec3,
    dir: Vec3,
    bmin: Vec3,
    bmax: Vec3,
    max_t: f32,
) -> Option<(f32, f32)> {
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
    Some((tmin, tmax))
}

/// Ray-AABB slab test returning `Some(t_near)` if the ray intersects `[bmin, bmax]` within `[0, max_t]`.
#[inline]
fn ray_aabb_hit(origin: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3, max_t: f32) -> Option<f32> {
    ray_aabb_hit_interval(origin, dir, bmin, bmax, max_t).map(|(tmin, _)| tmin)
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
    raycast_world_with_assets_filter(
        world,
        assets,
        origin,
        dir,
        max_dist,
        &EntityExcludeFilter::None,
    )
}

/// Full spatial raycast skipping all entity IDs in `excluded` (used by Studio `Ctrl+W` ray placement,
/// `End` ground snapping, and gameplay/ability casts so the actor does not intersect itself).
pub fn raycast_world_with_assets_excluding(
    world: &GameWorld,
    assets: &mut AssetServer,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    excluded: &HashSet<EntityId>,
) -> RaycastHit {
    let filter = if excluded.is_empty() {
        EntityExcludeFilter::None
    } else {
        EntityExcludeFilter::Set(excluded)
    };
    raycast_world_with_assets_filter(world, assets, origin, dir, max_dist, &filter)
}

/// Full spatial raycast honoring a zero-allocation `EntityExcludeFilter` (including O(1) `DfsRange`),
/// using Front-to-Back broad-phase sorting and lazy per-asset `SplatBlas` BVH traversal.
pub fn raycast_world_with_assets_filter(
    world: &GameWorld,
    assets: &mut AssetServer,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    filter: &EntityExcludeFilter<'_>,
) -> RaycastHit {
    let mut best = raycast_world_sdf_filter(world, origin, dir, max_dist, filter);
    if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist <= 0.0 {
        return best;
    }
    let dir = dir.normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return best;
    }
    let mut limit = if best.hit { best.distance } else { max_dist };
    let default_res = world
        .meta
        .default_res
        .clamp(DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES);

    struct AssetRayCandidate {
        world_t_near: f32,
        id: EntityId,
        e: engine_ecs::hecs::Entity,
        aid: engine_core::render_settings::AssetId,
        global: Mat4,
        inv: Mat4,
        lo: Vec3,
        ld: Vec3,
        scale_f: f32,
    }

    // Broad-phase pass: filter & compute Ray-AABB entry distances in local space.
    // Pad by 0.36 to strictly enclose maximum splat raycast sphere radius (0.35).
    let pad = Vec3::splat(0.36);
    let mut candidates: Vec<AssetRayCandidate> = Vec::new();
    for &id in world.entity_ids() {
        if filter.excludes(id, world.entity_dfs_in(id).unwrap_or(u32::MAX))
            || !world.is_effective_active(id)
        {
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
        let Some(local_t_near) =
            ray_aabb_hit(lo, ld, asset.bounds_min - pad, asset.bounds_max + pad, local_limit)
        else {
            continue;
        };
        let world_t_near = local_t_near / scale_f;
        candidates.push(AssetRayCandidate {
            world_t_near,
            id,
            e,
            aid,
            global,
            inv,
            lo,
            ld,
            scale_f,
        });
    }

    // Front-to-Back narrow-phase traversal: tightening `limit` immediately prunes farther assets.
    candidates.sort_unstable_by(|a, b| {
        a.world_t_near
            .total_cmp(&b.world_t_near)
            .then_with(|| a.id.0.cmp(&b.id.0))
    });

    for cand in candidates {
        if cand.world_t_near > limit {
            break;
        }
        let Some(asset) = assets.get(cand.aid) else {
            continue;
        };
        let local_limit = limit * cand.scale_f;
        let Some(lhit) = asset.raycast_local(cand.lo, cand.ld, local_limit) else {
            continue;
        };
        let wp = cand.global.transform_point3(lhit.position);
        let dist = wp.distance(origin);
        if dist <= limit {
            let wn0 = cand
                .inv
                .transpose()
                .transform_vector3(lhit.normal)
                .normalize_or_zero();
            let wn = if wn0.is_finite() && wn0.length_squared() > 0.25 {
                wn0
            } else {
                -dir
            };
            limit = dist;
            let name = world
                .ecs
                .get::<&Name>(cand.e)
                .ok()
                .map(|nm| nm.0.clone())
                .or_else(|| Some(format!("Entity_{}", cand.id.0)));
            best = RaycastHit {
                hit: true,
                distance: dist,
                position: wp.to_array(),
                normal: wn.to_array(),
                entity_id: Some(cand.id),
                entity_name: name,
            };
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
    fn collect_subtree_ids_is_cycle_safe_and_handles_despawned_roots() {
        use engine_ecs::components::Parent;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let root = world.spawn_blueprint(EntityBlueprint {
            name: "Root".into(),
            ..Default::default()
        });
        let child = world.spawn_blueprint(EntityBlueprint {
            name: "Child".into(),
            parent: Some(root),
            ..Default::default()
        });
        let grandchild = world.spawn_blueprint(EntityBlueprint {
            name: "Grandchild".into(),
            parent: Some(child),
            ..Default::default()
        });
        let sibling = world.spawn_blueprint(EntityBlueprint {
            name: "Other".into(),
            ..Default::default()
        });

        let ids = collect_entity_subtree_ids(&world, root);
        assert_eq!(ids.len(), 3);
        assert!(ids.contains(&root) && ids.contains(&child) && ids.contains(&grandchild));
        assert!(!ids.contains(&sibling));

        // Despawned / unknown root returns empty set
        world.despawn(grandchild);
        assert!(collect_entity_subtree_ids(&world, grandchild).is_empty());
        assert!(collect_entity_subtree_ids(&world, EntityId(424_242)).is_empty());

        // Cycle safety even under mutated mutual Parent cycle + live Children fallback
        let hecs_root = world.hecs_entity(root).unwrap();
        let _ = world.ecs.insert_one(hecs_root, Parent(child));
        world.rebuild_children_and_transforms();
        let cyc_ids = collect_entity_subtree_ids(&world, root);
        assert!(!cyc_ids.is_empty() && cyc_ids.len() <= 2);
    }

    #[test]
    fn compute_subtree_world_aabb_merges_children_skips_inactive_and_covers_voxels() {
        use engine_destruct::{DestructibleVoxelComp, VoxelRecipe};
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::sdf::SdfShape;

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();

        let empty_root = world.spawn_blueprint(EntityBlueprint {
            name: "EmptyOnly".into(),
            ..Default::default()
        });
        assert!(compute_entity_subtree_world_aabb(&world, &mut assets, empty_root, 0.1).is_none());

        let root = world.spawn_blueprint(EntityBlueprint {
            name: "PropRoot".into(),
            transform: Transform {
                pos: [1.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let _active_child = world.spawn_blueprint(
            EntityBlueprint {
                name: "LeftBlock".into(),
                parent: Some(root),
                transform: Transform {
                    pos: [-1.0, 0.5, 0.0],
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
        let _inactive_child = world.spawn_blueprint(
            EntityBlueprint {
                name: "HiddenFar".into(),
                active: false,
                parent: Some(root),
                transform: Transform {
                    pos: [50.0, 50.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 1.0 },
                    ..Default::default()
                },
            ),
        );
        let _voxel_child = world.spawn_blueprint(
            EntityBlueprint {
                name: "VoxelPillar".into(),
                parent: Some(root),
                transform: Transform {
                    pos: [2.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "destructible_voxel",
                &DestructibleVoxelComp::new(
                    VoxelRecipe::StoneWall {
                        width: 4,
                        height: 8,
                        depth: 4,
                        arch_opening: false,
                    },
                    0.25,
                ),
            ),
        );
        world.rebuild_children_and_transforms();

        let (lo, hi) = compute_entity_subtree_world_aabb(&world, &mut assets, root, 0.1)
            .expect("subtree with SDF + DestructibleVoxel must produce union AABB");
        // LeftBlock sits around X = 0.0 (±0.5), VoxelPillar around X = 3.0 (±0.5, Y up to 2.0), HiddenFar ignored
        assert!(lo.x <= -0.35 && hi.x >= 3.35, "lo={lo:?}, hi={hi:?}");
        assert!(hi.x < 10.0, "inactive child at X=51 must be excluded, hi={hi:?}");
        assert!(hi.y >= 1.8, "voxel pillar height must be included, hi={hi:?}");
    }

    #[test]
    fn raycast_excluding_skips_subtree_and_prevents_csg_subtract_promotion() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::sdf::{CsgOp, SdfShape};

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());

        // First solid is the floating crate, followed immediately by a Subtract cavity!
        // Excluding the first solid must NOT promote the Subtract node into a positive solid.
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
        let _carve_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "MidAirSubtract".into(),
                transform: Transform {
                    pos: [0.0, 1.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.45 },
                    op: CsgOp::Subtract,
                    ..Default::default()
                },
            ),
        );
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
        world.rebuild_children_and_transforms();

        let hit_all = raycast_world_sdf(&world, Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 20.0);
        assert!(hit_all.hit);
        assert_eq!(hit_all.entity_id, Some(crate_id));
        assert!((hit_all.position[1] - 2.5).abs() < 0.04);

        // Excluding crate_id must skip crate_id AND NOT hit MidAirSubtract at Y=1.45, landing cleanly on FloorBox at Y=0.0
        let mut excl = HashSet::new();
        excl.insert(crate_id);
        let hit_floor =
            raycast_world_sdf_excluding(&world, Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 20.0, &excl);
        assert!(hit_floor.hit);
        assert_eq!(hit_floor.entity_id, Some(floor_id));
        assert!(
            (hit_floor.position[1] - 0.0).abs() < 0.04,
            "expected floor hit at Y=0.0, got {:?}",
            hit_floor
        );
    }

    #[test]
    fn raycast_world_with_assets_excluding_hits_blas_and_skips_excluded_asset() {
        use engine_ecs::components::{SplatAssetRefComp, Transform};
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::types::{AnimMode, FootprintShape, SplatGpu, covariance_from_basis};

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();

        // Build a > 128 splat cloud asset to exercise lazy SplatBlas BVH + Front-to-Back sorting
        let mut cloud = Vec::with_capacity(256);
        let cov = covariance_from_basis(Vec3::X, Vec3::Z, Vec3::Y, 0.06, 0.06, 0.06);
        for ix in 0..16 {
            for iz in 0..16 {
                let p = Vec3::new(
                    (ix as f32 - 7.5) * 0.1,
                    0.0,
                    (iz as f32 - 7.5) * 0.1,
                );
                cloud.push(SplatGpu::new(
                    p,
                    1.0,
                    cov,
                    [200, 180, 160],
                    0,
                    1,
                    FootprintShape::HardDisc,
                    0,
                    Vec3::Y,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
            }
        }
        let aid = assets.insert_raw("DensePlate", None, cloud);

        let near_plate = world.spawn_blueprint(
            EntityBlueprint {
                name: "NearPlate".into(),
                transform: Transform {
                    pos: [0.0, 3.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "splat_asset",
                &SplatAssetRefComp {
                    asset: aid,
                    ..Default::default()
                },
            ),
        );
        let far_plate = world.spawn_blueprint(
            EntityBlueprint {
                name: "FarPlate".into(),
                transform: Transform {
                    pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "splat_asset",
                &SplatAssetRefComp {
                    asset: aid,
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let hit_near = raycast_world_with_assets(
            &world,
            &mut assets,
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::NEG_Y,
            20.0,
        );
        assert!(hit_near.hit);
        assert_eq!(hit_near.entity_id, Some(near_plate));
        assert!((hit_near.position[1] - 3.0).abs() < 0.2);

        let mut excl = HashSet::new();
        excl.insert(near_plate);
        let hit_far = raycast_world_with_assets_excluding(
            &world,
            &mut assets,
            Vec3::new(0.0, 6.0, 0.0),
            Vec3::NEG_Y,
            20.0,
            &excl,
        );
        assert!(hit_far.hit);
        assert_eq!(hit_far.entity_id, Some(far_plate));
        assert!((hit_far.position[1] - 0.0).abs() < 0.2);
    }

    #[test]
    fn spatial_cache_spring_arm_ignores_character_subtree_via_set_and_dfs_range() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::sdf::SdfShape;

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());

        let player_root = world.spawn_blueprint(EntityBlueprint {
            name: "PlayerRoot".into(),
            transform: Transform {
                pos: [0.0, 1.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let _head = world.spawn_blueprint(
            EntityBlueprint {
                name: "Head".into(),
                parent: Some(player_root),
                transform: Transform {
                    pos: [0.0, 0.0, 1.2],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.4 },
                    ..Default::default()
                },
            ),
        );
        let _wall = world.spawn_blueprint(
            EntityBlueprint {
                name: "BackWall".into(),
                transform: Transform {
                    pos: [0.0, 1.0, 5.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [4.0, 3.0, 0.5],
                    },
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let cache = WorldSpatialCache::build(&world);
        let origin = Vec3::new(0.0, 1.0, 0.0);
        let dir = Vec3::Z;

        // Ignoring only player_root (single entity) still self-clips on child Head near Z ~ 0.6..0.8
        let hit_self = cache
            .raycast_solids_with_radius(origin, dir, 10.0, 0.15, Some(player_root))
            .expect("should clip child head when only root is ignored");
        assert!(hit_self < 1.2, "expected self-clip near Head, got {hit_self}");

        // Ignoring full subtree via HashSet skips Head and hits BackWall front face (Z = 4.5 - 0.15 = 4.35)
        let excl_set = collect_entity_subtree_ids(&world, player_root);
        let hit_wall_set = cache
            .raycast_solids_with_radius_ignoring(origin, dir, 10.0, 0.15, &excl_set)
            .expect("should hit back wall when subtree is excluded");
        assert!(
            (hit_wall_set - 4.35).abs() < 0.1,
            "expected BackWall hit ~4.35, got {hit_wall_set}"
        );

        // Zero-allocation O(1) DfsRange filter produces the exact same result!
        let (tin, tout) = world.subtree_dfs_range(player_root).unwrap();
        let hit_wall_dfs = cache
            .raycast_solids_with_radius_filter(
                origin,
                dir,
                10.0,
                0.15,
                &EntityExcludeFilter::DfsRange { tin, tout },
            )
            .expect("DfsRange filter must hit back wall");
        assert!((hit_wall_dfs - hit_wall_set).abs() < 1e-4);
    }

    #[test]
    fn sphere_cast_ignores_subtree_and_tags_and_hits_wall_behind() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::sdf::SdfShape;

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let player_root = world.spawn_blueprint(
            EntityBlueprint {
                name: "PlayerRoot".into(),
                transform: Transform {
                    pos: [0.0, 1.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.4 },
                    ..Default::default()
                },
            ),
        );
        let player_pack = world.spawn_blueprint(
            EntityBlueprint {
                name: "PlayerBackpack".into(),
                parent: Some(player_root),
                transform: Transform {
                    pos: [0.0, 0.0, 0.7],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [0.3, 0.3, 0.3],
                    },
                    ..Default::default()
                },
            ),
        );
        let foliage_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "FoliageBush".into(),
                tags: vec!["camera_ignore".into(), "foliage".into()],
                transform: Transform {
                    pos: [0.0, 1.0, 2.0],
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
        let wall_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "StoneWall".into(),
                transform: Transform {
                    pos: [0.0, 1.0, 4.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [2.0, 2.0, 0.5],
                    },
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let sub = collect_entity_subtree_ids(&world, player_root);
        assert!(sub.contains(&player_root));
        assert!(sub.contains(&player_pack));
        assert!(!sub.contains(&wall_id));

        let cache = WorldSpatialCache::build(&world);
        let ignore = cache.expand_exclusions(&[], &[player_root], &["camera_ignore".into()]);
        assert!(ignore.contains(&player_root));
        assert!(ignore.contains(&player_pack));
        assert!(ignore.contains(&foliage_id));
        assert!(!ignore.contains(&wall_id));

        let hit = cache
            .sphere_cast_detailed(
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::Z,
                8.0,
                0.25,
                &ignore,
            )
            .expect("must hit StoneWall behind ignored subtree & foliage");
        assert_eq!(hit.entity_id, wall_id);
        assert!(
            (hit.distance - 3.25).abs() < 0.08,
            "expected sphere hit ~3.25, got {}",
            hit.distance
        );
        assert!(hit.normal.z < -0.9, "wall normal must point -Z, got {:?}", hit.normal);
    }

    #[test]
    fn req07_spring_arm_probe_thin_walls_whiskers_exemption_and_layer_mask() {
        use engine_ecs::components::{ColliderLayerComp, Transform};
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_gameplay::TriggerVolumeComp;
        use engine_splat::sdf::SdfShape;
        use engine_terrain::{TerrainComp, TerrainGenConfig};
        use engine_vfx::VfxEmitterComp;

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());

        world.spawn_blueprint(
            EntityBlueprint {
                name: "ThinWall5m".into(),
                transform: Transform {
                    pos: [0.0, 1.5, 5.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [2.0, 2.0, 0.02],
                    },
                    ..Default::default()
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "ThinWall35m".into(),
                transform: Transform {
                    pos: [35.0, 1.5, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [0.02, 2.0, 2.0],
                    },
                    ..Default::default()
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "UltraCloseThinWall".into(),
                transform: Transform {
                    pos: [10.0, 1.5, 0.010],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [1.0, 1.0, 0.005],
                    },
                    ..Default::default()
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "WhiskerPillar".into(),
                transform: Transform {
                    pos: [0.28, 1.5, -3.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [0.10, 2.0, 0.10],
                    },
                    ..Default::default()
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "GrazingFloor".into(),
                transform: Transform {
                    pos: [-10.0, -0.5, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [4.0, 0.5, 4.0],
                    },
                    ..Default::default()
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "AdjacentWall".into(),
                transform: Transform {
                    pos: [-10.0, 1.5, 1.5],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [2.0, 2.0, 0.1],
                    },
                    ..Default::default()
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "TriggerWall".into(),
                transform: Transform {
                    pos: [0.0, 1.5, 2.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [1.0, 1.0, 0.1],
                    },
                    ..Default::default()
                },
            )
            .with_comp("trigger_volume", &TriggerVolumeComp::default()),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "VfxWall".into(),
                transform: Transform {
                    pos: [0.0, 1.5, 2.5],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [1.0, 1.0, 0.1],
                    },
                    ..Default::default()
                },
            )
            .with_comp("vfx_emitter", &VfxEmitterComp::default()),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Layer4Wall".into(),
                transform: Transform {
                    pos: [0.0, 1.5, 3.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [1.0, 1.0, 0.1],
                    },
                    ..Default::default()
                },
            )
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    layer_bits: 0x4,
                    solid: true,
                    trigger_only: false,
                    ..Default::default()
                },
            ),
        );
        let ghost_parent = world.spawn_blueprint(
            EntityBlueprint {
                name: "GhostParent".into(),
                transform: Transform {
                    pos: [0.0, 1.5, 3.5],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    layer_bits: 0x1,
                    solid: false,
                    trigger_only: false,
                    ..Default::default()
                },
            ),
        );
        let ghost_child = world.spawn_blueprint(
            EntityBlueprint {
                name: "GhostChild".into(),
                parent: Some(ghost_parent),
                transform: Transform::default(),
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [1.0, 1.0, 0.1],
                    },
                    ..Default::default()
                },
            )
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    layer_bits: 0x1,
                    solid: true,
                    trigger_only: false,
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        assert_eq!(resolve_camera_effective_layer_bits(&world, ghost_child), 0);
        let cache = WorldSpatialCache::build(&world);
        let empty = HashSet::new();

        let hit5 = cache
            .probe_spring_arm_safe_center_dist(
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::Z,
                6.0,
                0.15,
                0x1,
                &empty,
            )
            .expect("6m arm must hit 5m thin wall");
        assert!(hit5 > 4.5 && hit5 < 5.0, "got {hit5}");

        let hit_l4 = cache
            .probe_spring_arm_safe_center_dist(
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::Z,
                6.0,
                0.15,
                0x4,
                &empty,
            )
            .expect("Mask 0x4 must hit Layer4Wall");
        assert!(hit_l4 > 2.5 && hit_l4 < 3.0, "got {hit_l4}");

        let hit35 = cache
            .probe_spring_arm_safe_center_dist(
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::X,
                40.0,
                0.15,
                0x1,
                &empty,
            )
            .expect("40m arm must detect 35m thin wall or safe prefix");
        assert!(hit35 <= 35.0, "got {hit35}");

        let hit_ultra = cache
            .probe_spring_arm_safe_center_dist(
                Vec3::new(10.0, 1.5, 0.0),
                Vec3::Z,
                3.0,
                0.04,
                0x1,
                &empty,
            )
            .expect("1cm thin wall right in front of origin must NOT be exempted");
        assert!(hit_ultra <= 0.02, "got {hit_ultra}");

        let hit_whisker = cache
            .probe_spring_arm_safe_center_dist(
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::NEG_Z,
                5.0,
                0.15,
                0x1,
                &empty,
            )
            .expect("Corner whisker must detect off-center pillar");
        assert!(hit_whisker > 2.4 && hit_whisker < 3.0, "got {hit_whisker}");

        let dir_up_fwd = Vec3::new(0.0, 0.35, 1.0).normalize();
        let hit_adj = cache
            .probe_spring_arm_safe_center_dist(
                Vec3::new(-10.0, 0.05, 0.0),
                dir_up_fwd,
                4.0,
                0.15,
                0x1,
                &empty,
            )
            .expect("Leaving floor must still catch adjacent side wall");
        assert!(hit_adj > 0.8 && hit_adj < 1.6, "got {hit_adj}");

        let mut tworld = GameWorld::new(SceneMeta::default());
        tworld.spawn_blueprint(
            EntityBlueprint {
                name: "Layer2Terrain".into(),
                ..Default::default()
            }
            .with_comp(
                "terrain",
                &TerrainComp::new(TerrainGenConfig {
                    grid_x: 17,
                    grid_z: 17,
                    chunk_size: 16,
                    cell_size: 0.5,
                    amplitude: 0.0,
                    ..Default::default()
                }),
            )
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    layer_bits: 0x2,
                    solid: true,
                    trigger_only: false,
                    ..Default::default()
                },
            ),
        );
        tworld.rebuild_children_and_transforms();
        let c1 = WorldSpatialCache::build(&tworld);
        let c2 = WorldSpatialCache::build_reusing(&tworld, Some(&c1));
        assert!(Arc::ptr_eq(&c1.terrains[0].grid, &c2.terrains[0].grid));
        assert!(c2
            .probe_spring_arm_safe_center_dist(
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::NEG_Y,
                2.0,
                0.1,
                0x1,
                &empty
            )
            .is_none());
        assert!(c2
            .probe_spring_arm_safe_center_dist(
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::NEG_Y,
                2.0,
                0.1,
                0x2,
                &empty
            )
            .is_some());
    }
}
