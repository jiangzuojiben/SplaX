use crate::scene_doc::{collect_world_solids, resolve_entity_local_asset};
use engine_assets::asset_server::AssetServer;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{EntityId, GlobalTransform, Name, SplatAssetRefComp};
use engine_ecs::world::GameWorld;
use engine_splat::sdf::{
    CsgOp, eval_shape_with_modifiers, smooth_intersect, smooth_min, smooth_sub, world_to_local,
};
use engine_splat::proc_generators::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, VegetationComp,
};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_splat::types::{WorldBuffer, unpack_kind_footprint, unpack_normal_anim};
use engine_terrain::TerrainComp;
use glam::{Mat4, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
    let solids = collect_world_solids(world);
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

    // Evaluate active TerrainComp entities
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(tc) = world.ecs.get::<&TerrainComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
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
            best_name = world
                .ecs
                .get::<&Name>(e)
                .ok()
                .map(|nm| nm.0.clone())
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

/// Per-frame cached world SDF solids so SpringArm / multiple probes avoid redundant `collect_world_solids`.
pub struct WorldSpatialCache {
    pub solids: Vec<(EntityId, String, engine_splat::scene_script::SolidNode)>,
}

impl WorldSpatialCache {
    pub fn build(world: &GameWorld) -> Self {
        Self {
            solids: collect_world_solids(world),
        }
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
        for _ in 0..128 {
            if t > max_dist {
                break;
            }
            let p = origin + dir * t;
            let mut best_d = f32::INFINITY;
            for (eid, _, node) in &self.solids {
                if ignore_entity == Some(*eid) {
                    continue;
                }
                if matches!(node.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. }) {
                    continue;
                }
                let (local, min_s) = world_to_local(p, Vec3::from(node.pos), node.rot_deg, node.scale);
                let d = eval_shape_with_modifiers(&node.shape, &node.modifiers, local) * min_s;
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
}

/// Analytic raycast against BOTH the scene's SDF solids and `TerrainComp` heightfields (zero GPU required).
pub fn raycast_world_sdf(
    world: &GameWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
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

    // 1. Sphere-trace SDF solids
    let solids = collect_world_solids(world);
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
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(tc) = world.ecs.get::<&TerrainComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        if let Some(thit) = tc.raycast_world(global, origin, dir, limit) {
            let is_closer = best_hit
                .as_ref()
                .map(|b| thit.distance < b.distance)
                .unwrap_or(true);
            if is_closer {
                limit = thit.distance;
                let name = world
                    .ecs
                    .get::<&Name>(e)
                    .ok()
                    .map(|nm| nm.0.clone())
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
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(dv) = world.ecs.get::<&DestructibleVoxelComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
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
                let name = world
                    .ecs
                    .get::<&Name>(e)
                    .ok()
                    .map(|nm| nm.0.clone())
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
    let mut best = raycast_world_sdf(world, origin, dir, max_dist);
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
        if !world.is_effective_active(id) {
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
}
