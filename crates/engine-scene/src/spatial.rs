use crate::scene_doc::collect_world_solids;
use engine_ecs::components::EntityId;
use engine_ecs::world::GameWorld;
use engine_splat::sdf::{CsgOp, smooth_min, smooth_sub, world_to_local};
use engine_splat::types::{WorldBuffer, unpack_kind_footprint};
use glam::Vec3;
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
        let d = node.shape.distance(local) * min_s;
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

/// Evaluate exact scene SDF distance & normal at world coordinate `pos`.
pub fn eval_world_sdf(world: &GameWorld, pos: Vec3) -> SdfEvalResult {
    let solids = collect_world_solids(world);
    if solids.is_empty() || !pos.is_finite() {
        return SdfEvalResult {
            pos: pos.to_array(),
            distance: 1.0e6,
            normal: [0.0, 1.0, 0.0],
            nearest_entity_id: None,
            nearest_entity_name: None,
        };
    }

    let (dist, idx) = eval_solids_raw(&solids, pos);
    let normal = estimate_normal_raw(&solids, pos);

    let (nearest_entity_id, nearest_entity_name) = idx
        .map(|i| (Some(solids[i].0), Some(solids[i].1.clone())))
        .unwrap_or((None, None));

    SdfEvalResult {
        pos: pos.to_array(),
        distance: dist,
        normal: normal.to_array(),
        nearest_entity_id,
        nearest_entity_name,
    }
}

/// Analytic sphere-tracing raycast against the scene's SDF solids (zero GPU required).
pub fn raycast_world_sdf(
    world: &GameWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> RaycastHit {
    let solids = collect_world_solids(world);
    if solids.is_empty() || !origin.is_finite() || !dir.is_finite() {
        return RaycastHit {
            hit: false,
            distance: max_dist,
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

    let mut t = 0.0f32;
    for _ in 0..192 {
        let p = origin + dir * t;
        let (d, idx) = eval_solids_raw(&solids, p);
        if d < 0.002 {
            let normal = estimate_normal_raw(&solids, p);
            let (entity_id, entity_name) = idx
                .map(|i| (Some(solids[i].0), Some(solids[i].1.clone())))
                .unwrap_or((None, None));
            return RaycastHit {
                hit: true,
                distance: t,
                position: p.to_array(),
                normal: normal.to_array(),
                entity_id,
                entity_name,
            };
        }
        t += d.max(0.004);
        if t > max_dist {
            break;
        }
    }

    RaycastHit {
        hit: false,
        distance: max_dist,
        position: (origin + dir * max_dist).to_array(),
        normal: [0.0, 1.0, 0.0],
        entity_id: None,
        entity_name: None,
    }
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
    use crate::scene_doc::builtin_world_by_name;

    #[test]
    fn raycast_hits_floating_island_center() {
        let world = builtin_world_by_name("floating_island").unwrap();
        let hit = raycast_world_sdf(&world, Vec3::new(0.0, 6.0, 0.0), Vec3::NEG_Y, 20.0);
        assert!(hit.hit);
        assert!(hit.entity_id.is_some());
    }

    #[test]
    fn parented_sdf_solid_raycasts_at_world_global_transform() {
        use engine_ecs::components::{PixelMaterialComp, ProceduralSdfComp, Transform};
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_splat::sdf::SdfShape;

        let mut world = GameWorld::new(SceneMeta::default());
        let parent = world.spawn_blueprint(EntityBlueprint {
            name: "Mount".into(),
            transform: Transform {
                pos: [5.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let child = world.spawn_blueprint(EntityBlueprint {
            name: "MountedOrb".into(),
            transform: Transform {
                pos: [0.0, 2.0, 0.0],
                ..Default::default()
            },
            parent: Some(parent),
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.5 },
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [255, 255, 255],
                outline_group_id: 7,
                ..Default::default()
            }),
            ..Default::default()
        });

        let hit = raycast_world_sdf(&world, Vec3::new(5.0, 5.0, 0.0), Vec3::NEG_Y, 10.0);
        assert!(hit.hit, "Ray at parent+child world pos (5,2,0) must hit");
        assert_eq!(hit.entity_id, Some(child));

        // Disabling parent cascades and removes child from both SDF raycast and baked world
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
}
