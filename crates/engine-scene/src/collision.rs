use engine_chemistry::EnvironmentFieldComp;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    ClothSheetComp, ColliderLayerComp, CsgGroupComp, EffectiveActive, EntityId, GlobalTransform,
    MpmBodyComp, ParticleVolumeComp, Tags,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::{
    CharacterControllerComp, GameplayCollisionWorld, NavAgentComp, SdfColliderNode,
    SdfGroupCollider, TerrainCollider, TriggerVolumeComp, VoxelCollider,
};
use engine_splat::components::ProceduralSdfComp;
use engine_terrain::TerrainComp;
use glam::{EulerRot, Mat4, Vec3};
use std::sync::Arc;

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

#[inline]
fn is_entity_self_excluded(world: &GameWorld, e: engine_ecs::hecs::Entity) -> bool {
    let explicit_non_solid = world
        .ecs
        .get::<&ColliderLayerComp>(e)
        .ok()
        .map(|c| !c.solid || c.trigger_only)
        .unwrap_or(false);
    explicit_non_solid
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
            .unwrap_or(false)
}

#[inline]
fn is_excluded_in_hierarchy(world: &GameWorld, id: EntityId, e: engine_ecs::hecs::Entity) -> bool {
    if is_entity_self_excluded(world, e) {
        return true;
    }
    let mut cur = world.parent_of(id);
    for _ in 0..64 {
        let Some(pid) = cur else {
            break;
        };
        if let Some(pe) = world.hecs_entity(pid) {
            if is_entity_self_excluded(world, pe) {
                return true;
            }
        }
        cur = world.parent_of(pid);
    }
    false
}

/// Build a unified 3-source `GameplayCollisionWorld` (Terrain + Static SDF/CSG + Destructible Voxels)
/// plus active `EnvironmentFieldGrid`s from any ECS `GameWorld`.
///
/// Uses sparse `hecs` archetype queries (touching only actual collider/terrain/voxel/chemistry entities)
/// instead of full-world `entity_ids()` scans, while honoring explicit `ColliderLayerComp`
/// (`!solid || trigger_only`) and excluding dynamic characters, nav agents, trigger volumes,
/// MPM bodies, particle volumes, cloth sheets, and legacy non-solid tags (plus their descendants).
pub fn build_gameplay_collision_world(world: &GameWorld) -> GameplayCollisionWorld {
    let mut cw = GameplayCollisionWorld::new();

    // 1. Active chemistry environment fields (sorted by EntityId for determinism)
    {
        let mut chem_q = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &EnvironmentFieldComp)>();
        let mut chem_entries: Vec<(u64, &EnvironmentFieldComp)> = chem_q
            .iter()
            .filter_map(|(_, (&id, &eff, ef))| (eff.0 && ef.enabled).then_some((id.0, ef)))
            .collect();
        chem_entries.sort_unstable_by_key(|&(id, _)| id);
        for (_, ef) in chem_entries {
            if let Some(ref grid) = ef.runtime_grid {
                cw.chem_grids.push(grid.clone());
            } else {
                let mut copy = ef.clone();
                cw.chem_grids.push(copy.ensure_grid().clone());
            }
        }
    }

    // 2. Active solid terrains via sparse hecs query + Arc grid sharing
    {
        let mut terrain_q = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp)>();
        let mut terrain_entries: Vec<(EntityId, Mat4, &TerrainComp)> = terrain_q
            .iter()
            .filter_map(|(e, (&id, &eff, &gt, tc))| {
                (eff.0 && !is_excluded_in_hierarchy(world, id, e)).then_some((id, gt.0, tc))
            })
            .collect();
        terrain_entries.sort_unstable_by_key(|(id, _, _)| id.0);
        for (id, global, tc) in terrain_entries {
            if !global.is_finite() || global.determinant().abs() <= 1e-8 {
                continue;
            }
            let grid = Arc::new(tc.grid_cow().into_owned());
            if let Some(tcol) = TerrainCollider::from_arc(id.0, global, grid) {
                cw.terrains.push(tcol);
            }
        }
    }

    // 3. Active destructible voxels via sparse hecs query + Arc volume sharing
    {
        let mut voxel_q = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &DestructibleVoxelComp)>();
        let mut voxel_entries: Vec<(EntityId, Mat4, &DestructibleVoxelComp)> = voxel_q
            .iter()
            .filter_map(|(e, (&id, &eff, &gt, dv))| {
                (eff.0 && !is_excluded_in_hierarchy(world, id, e)).then_some((id, gt.0, dv))
            })
            .collect();
        voxel_entries.sort_unstable_by_key(|(id, _, _)| id.0);
        for (id, global, dv) in voxel_entries {
            if !global.is_finite() || global.determinant().abs() <= 1e-8 {
                continue;
            }
            let vol_cow = dv.volume_cow();
            if vol_cow.solid_count() > 0 {
                let vol_arc = Arc::new(vol_cow.into_owned());
                if let Some(vc) = VoxelCollider::from_arc(id.0, global, vol_arc) {
                    cw.voxels.push(vc);
                }
            }
        }
    }

    // 4. Active CSG groups via sparse hecs query
    let mut csg_group_ids: Vec<EntityId> = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &CsgGroupComp)>()
        .iter()
        .filter_map(|(e, (&id, &eff, _))| {
            (eff.0 && !is_excluded_in_hierarchy(world, id, e)).then_some(id)
        })
        .collect();
    csg_group_ids.sort_unstable_by_key(|id| id.0);
    for id in csg_group_ids {
        let mut nodes = Vec::new();
        let mut child_ids = world.children_of(id);
        child_ids.sort_unstable_by_key(|c| c.0);
        for cid in child_ids {
            if !world.is_effective_active(cid) {
                continue;
            }
            let Some(ce) = world.hecs_entity(cid) else {
                continue;
            };
            if is_entity_self_excluded(world, ce) {
                continue;
            }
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
    }

    // 5. Active standalone ProceduralSdfComp entities (not inside a CsgGroupComp)
    {
        let mut sdf_q = world.ecs.query::<(
            &EntityId,
            &EffectiveActive,
            &GlobalTransform,
            &ProceduralSdfComp,
            Option<&CsgGroupComp>,
        )>();
        let mut sdf_entries: Vec<(EntityId, Mat4, &ProceduralSdfComp)> = sdf_q
            .iter()
            .filter_map(|(e, (&id, &eff, &gt, sdf, csg_self))| {
                (eff.0
                    && csg_self.is_none()
                    && !world.has_csg_group_parent(id)
                    && !is_excluded_in_hierarchy(world, id, e))
                .then_some((id, gt.0, sdf))
            })
            .collect();
        sdf_entries.sort_unstable_by_key(|(id, _, _)| id.0);
        for (id, global, sdf) in sdf_entries {
            if let Some(grp) =
                SdfGroupCollider::from_nodes(id.0, vec![mat4_to_sdf_node(id.0, global, sdf)])
            {
                cw.sdf_groups.push(grp);
            }
        }
    }

    // Keep SDF groups deterministically ordered by root_entity_id across CSG + standalone entries
    cw.sdf_groups.sort_unstable_by_key(|g| g.root_entity_id);

    cw
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::components::Transform;
    use engine_ecs::world::{EntityBlueprint, SceneMeta};
    use engine_splat::sdf::{CsgOp, SdfShape};

    fn unit_box_sdf() -> ProceduralSdfComp {
        ProceduralSdfComp {
            shape: SdfShape::Box {
                half_extents: [0.5, 0.5, 0.5],
            },
            op: CsgOp::Union,
            ..Default::default()
        }
    }

    #[test]
    fn build_gameplay_collision_world_filters_collider_layers_and_inactive_ancestors() {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());

        // 1. Explicit solid SDF -> included
        let solid_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "SolidBlock".into(),
                transform: Transform {
                    pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("sdf", &unit_box_sdf())
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    solid: true,
                    trigger_only: false,
                    ..Default::default()
                },
            ),
        );

        // 2. Explicit non-solid SDF (`solid: false`) AND its child -> both excluded
        let non_solid_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "NonSolidProp".into(),
                transform: Transform {
                    pos: [2.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("sdf", &unit_box_sdf())
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    solid: false,
                    trigger_only: false,
                    ..Default::default()
                },
            ),
        );
        let non_solid_child_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "NonSolidChild".into(),
                parent: Some(non_solid_id),
                transform: Transform {
                    pos: [0.0, 1.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("sdf", &unit_box_sdf()),
        );

        // 3. Trigger-only SDF (`solid: true, trigger_only: true`) -> excluded
        let trigger_only_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "TriggerOnlyZone".into(),
                transform: Transform {
                    pos: [-2.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("sdf", &unit_box_sdf())
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    solid: true,
                    trigger_only: true,
                    ..Default::default()
                },
            ),
        );

        // 4. Inactive ancestor -> active child with solid SDF must be excluded
        let inactive_root = world.spawn_blueprint(EntityBlueprint {
            name: "InactiveRoot".into(),
            active: false,
            ..Default::default()
        });
        let inactive_child_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "ActiveChildOfInactive".into(),
                active: true,
                parent: Some(inactive_root),
                transform: Transform {
                    pos: [0.0, 0.0, 3.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("sdf", &unit_box_sdf())
            .with_comp("collider_layer", &ColliderLayerComp::default()),
        );

        // 5. CSG group with one solid child and one trigger-only child -> only solid child included
        let csg_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "CsgGroup".into(),
                ..Default::default()
            }
            .with_comp("csg_group", &CsgGroupComp::default()),
        );
        let csg_solid_child = world.spawn_blueprint(
            EntityBlueprint {
                name: "CsgSolidChild".into(),
                parent: Some(csg_id),
                ..Default::default()
            }
            .with_comp("sdf", &unit_box_sdf()),
        );
        let _csg_trigger_child = world.spawn_blueprint(
            EntityBlueprint {
                name: "CsgTriggerChild".into(),
                parent: Some(csg_id),
                ..Default::default()
            }
            .with_comp("sdf", &unit_box_sdf())
            .with_comp(
                "collider_layer",
                &ColliderLayerComp {
                    solid: true,
                    trigger_only: true,
                    ..Default::default()
                },
            ),
        );

        let cw = build_gameplay_collision_world(&world);
        let ids: Vec<u64> = cw.sdf_groups.iter().map(|g| g.root_entity_id).collect();
        assert!(ids.contains(&solid_id.0), "SolidBlock must be included");
        assert!(ids.contains(&csg_id.0), "CsgGroup must be included");
        assert!(!ids.contains(&non_solid_id.0), "NonSolidProp must be excluded");
        assert!(
            !ids.contains(&non_solid_child_id.0),
            "Child of NonSolidProp must be excluded"
        );
        assert!(
            !ids.contains(&trigger_only_id.0),
            "TriggerOnlyZone must be excluded"
        );
        assert!(
            !ids.contains(&inactive_child_id.0),
            "Child of InactiveRoot must be excluded"
        );

        let csg_grp = cw
            .sdf_groups
            .iter()
            .find(|g| g.root_entity_id == csg_id.0)
            .unwrap();
        assert_eq!(csg_grp.nodes.len(), 1);
        assert_eq!(csg_grp.nodes[0].entity_id, csg_solid_child.0);
    }
}
