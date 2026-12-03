use engine_chemistry::EnvironmentFieldComp;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    ClothSheetComp, ColliderLayerComp, CsgGroupComp, EntityId, GlobalTransform, MpmBodyComp,
    ParticleVolumeComp, Tags,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::{
    CharacterControllerComp, GameplayCollisionWorld, NavAgentComp, SdfColliderNode,
    SdfGroupCollider, TerrainCollider, TriggerVolumeComp, VoxelCollider,
};
use engine_splat::components::ProceduralSdfComp;
use engine_terrain::TerrainComp;
use glam::{EulerRot, Mat4, Vec3};
use std::collections::HashSet;

fn mat4_to_sdf_node(
    entity_id: u64,
    global: Mat4,
    sdf: &ProceduralSdfComp,
) -> SdfColliderNode {
    let (scale, rot, pos) = if global.is_finite() && global.determinant().abs() > 1e-8 {
        global.to_scale_rotation_translation()
    } else {
        (Vec3::ONE, glam::Quat::IDENTITY, Vec3::ZERO)
    };
    let (ry, rx, rz) = rot.to_euler(EulerRot::YXZ);
    SdfColliderNode {
        entity_id,
        shape: sdf.shape.clone(),
        op: sdf.op,
        modifiers: sdf.modifiers.clone(),
        pos: pos.to_array(),
        rot_deg: [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()],
        scale: scale.to_array(),
    }
}

/// Build a unified 3-source `GameplayCollisionWorld` (Terrain + Static SDF/CSG + Destructible Voxels)
/// plus active `EnvironmentFieldGrid`s from any ECS `GameWorld`.
///
/// Honors explicit `ColliderLayerComp` (`!solid || trigger_only`) AND excludes dynamic characters,
/// nav agents, trigger volumes, MPM bodies, particle volumes, cloth sheets, and legacy non-solid tags.
pub fn build_gameplay_collision_world(world: &GameWorld) -> GameplayCollisionWorld {
    let mut cw = GameplayCollisionWorld::new();

    let mut excluded_roots: HashSet<EntityId> = HashSet::new();
    for &id in world.entity_ids() {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let explicit_non_solid = world
            .ecs
            .get::<&ColliderLayerComp>(e)
            .ok()
            .map(|c| !c.solid || c.trigger_only)
            .unwrap_or(false);
        let is_dynamic_or_non_solid = explicit_non_solid
            || world.ecs.get::<&CharacterControllerComp>(e).is_ok()
            || world.ecs.get::<&NavAgentComp>(e).is_ok()
            || world.ecs.get::<&TriggerVolumeComp>(e).is_ok()
            || world.ecs.get::<&MpmBodyComp>(e).is_ok()
            || world.ecs.get::<&ParticleVolumeComp>(e).is_ok()
            || world.ecs.get::<&ClothSheetComp>(e).is_ok()
            || world
                .ecs
                .get::<&Tags>(e)
                .ok()
                .map(|t| {
                    t.0.iter().any(|tag| {
                        tag.eq_ignore_ascii_case("trigger_marker")
                            || tag.eq_ignore_ascii_case("non_solid")
                            || tag.eq_ignore_ascii_case("cue_vfx")
                    })
                })
                .unwrap_or(false);
        if is_dynamic_or_non_solid {
            excluded_roots.insert(id);
        }
    }

    let mut excluded: HashSet<EntityId> = excluded_roots.clone();
    if !excluded_roots.is_empty() {
        for &id in world.entity_ids() {
            if excluded.contains(&id) {
                continue;
            }
            let mut cur = world.parent_of(id);
            for _ in 0..64 {
                let Some(p) = cur else {
                    break;
                };
                if excluded_roots.contains(&p) {
                    excluded.insert(id);
                    break;
                }
                cur = world.parent_of(p);
            }
        }
    }

    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };

        if let Ok(ef) = world.ecs.get::<&EnvironmentFieldComp>(e) {
            if ef.enabled {
                if let Some(ref grid) = ef.runtime_grid {
                    cw.chem_grids.push(grid.clone());
                } else {
                    let mut copy = (*ef).clone();
                    cw.chem_grids.push(copy.ensure_grid().clone());
                }
            }
        }

        if excluded.contains(&id) {
            continue;
        }

        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);

        if let Ok(tc) = world.ecs.get::<&TerrainComp>(e) {
            if let Some(tcol) = TerrainCollider::from_comp(id.0, global, &tc) {
                cw.terrains.push(tcol);
            }
        }

        if let Ok(dv) = world.ecs.get::<&DestructibleVoxelComp>(e) {
            let vol = dv.volume_cow().into_owned();
            if vol.solid_count() > 0 {
                if let Some(vc) = VoxelCollider::new(id.0, global, vol) {
                    cw.voxels.push(vc);
                }
            }
        }

        if world.ecs.get::<&CsgGroupComp>(e).is_ok() {
            let mut nodes = Vec::new();
            let mut child_ids = world.children_of(id);
            child_ids.sort_by_key(|c| c.0);
            for cid in child_ids {
                if !world.is_effective_active(cid) || excluded.contains(&cid) {
                    continue;
                }
                let Some(ce) = world.hecs_entity(cid) else {
                    continue;
                };
                if let Ok(sdf) = world.ecs.get::<&ProceduralSdfComp>(ce) {
                    let cg = world
                        .ecs
                        .get::<&GlobalTransform>(ce)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    nodes.push(mat4_to_sdf_node(cid.0, cg, &sdf));
                }
            }
            if let Some(grp) = SdfGroupCollider::from_nodes(id.0, nodes) {
                cw.sdf_groups.push(grp);
            }
            continue;
        }

        if !world.has_csg_group_parent(id) {
            if let Ok(sdf) = world.ecs.get::<&ProceduralSdfComp>(e) {
                if let Some(grp) =
                    SdfGroupCollider::from_nodes(id.0, vec![mat4_to_sdf_node(id.0, global, &sdf)])
                {
                    cw.sdf_groups.push(grp);
                }
            }
        }
    }

    cw
}
