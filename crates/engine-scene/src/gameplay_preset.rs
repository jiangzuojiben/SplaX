use engine_anim::{
    AnimClip, AnimParamValue, AnimState, AnimStateMachine, AnimTransition, BoneDef, BoneTrack,
    CompareOp, Easing, Keyframe, SkeletonRig, TransitionCondition,
};
use engine_chemistry::{EnvironmentFieldComp, EnvironmentFieldConfig};
use engine_core::camera::ProjectionMode;
use engine_core::render_settings::FootprintShape;
use engine_destruct::{DestructibleVoxelComp, VoxelRecipe};
use engine_ecs::components::{
    AbilitySystemComp, AnimPlayerComp, CameraComp, CharacterControllerComp, ClothSheetComp,
    CsgGroupComp, DirectionalLightComp, EntityId, GlobalTransform, MpmBodyComp, NavAgentComp,
    NavGridComp, ParticleVolumeComp, PixelMaterialComp, PointLightComp, ProceduralSdfComp,
    ScriptComp, SkeletonComp, SkyLightComp, Tags, TerrainComp, Transform, TriggerVolumeComp,
};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gameplay::{
    CharacterControlMode, GameplayCollisionWorld, NavGoal, OffMeshLink, SdfColliderNode,
    SdfGroupCollider, TerrainCollider, TriggerShape, VoxelCollider,
};
use engine_gas::GameplayTag;
use engine_splat::sdf::{CsgOp, SdfShape};
use glam::{EulerRot, Mat4, Vec3};
use std::collections::{BTreeMap, HashSet};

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
/// Automatically excludes dynamic characters, nav agents, trigger volumes, MPM bodies, particle volumes,
/// cloth sheets, `"trigger_marker"` / `"non_solid"` / `"cue_vfx"` entities, and all of their descendants
/// so hero/NPC visuals and trigger rings never block character movement or NavGrid baking!
pub fn build_gameplay_collision_world(world: &GameWorld) -> GameplayCollisionWorld {
    let mut cw = GameplayCollisionWorld::new();

    // 1. Collect excluded roots (characters, nav agents, trigger volumes, non-solid markers, MPM/VFX)
    let mut excluded_roots: HashSet<EntityId> = HashSet::new();
    for &id in world.entity_ids() {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let is_dynamic_or_non_solid = world.ecs.get::<&CharacterControllerComp>(e).is_ok()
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

    // Expand exclusions to all descendants of excluded roots (hop-bounded against malformed Parent cycles!)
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

    // 2. Collect CSG groups, standalone static SDFs, Terrains, Destructible Voxels, and Chemistry grids
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };

        // Chemistry fields (never excluded)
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

        // Terrain heightfields (pre-materialized once per build)
        if let Ok(tc) = world.ecs.get::<&TerrainComp>(e) {
            if let Some(tcol) = TerrainCollider::from_comp(id.0, global, &tc) {
                cw.terrains.push(tcol);
            }
        }

        // Destructible Voxels
        if let Ok(dv) = world.ecs.get::<&DestructibleVoxelComp>(e) {
            let vol = dv.volume_cow().into_owned();
            if vol.solid_count() > 0 {
                if let Some(vc) = VoxelCollider::new(id.0, global, vol) {
                    cw.voxels.push(vc);
                }
            }
        }

        // CSG Groups
        if world.ecs.get::<&CsgGroupComp>(e).is_ok() {
            let mut nodes = Vec::new();
            let mut child_ids = world.children_of(id).to_vec();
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

        // Standalone static SDF (not a child of a CSG group)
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

fn build_biped_anim_player(name_prefix: &str) -> (SkeletonComp, AnimPlayerComp) {
    let rig = SkeletonRig {
        name: format!("{name_prefix}_Rig"),
        bones: vec![
            BoneDef {
                name: "Root".into(),
                parent: None,
                rest_pos: [0.0, 0.0, 0.0],
                rest_rot_deg: [0.0; 3],
                rest_scale: [1.0; 3],
                bound_entity_name: None,
                spring: None,
            },
            BoneDef {
                name: "Torso".into(),
                parent: Some(0),
                rest_pos: [0.0, 0.62, 0.0],
                rest_rot_deg: [0.0; 3],
                rest_scale: [1.0; 3],
                bound_entity_name: None,
                spring: None,
            },
        ],
        sockets: vec![],
        weight_zones: vec![],
    };

    let idle_clip = AnimClip {
        name: "Idle".into(),
        duration: 0.90,
        looping: true,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Torso".into(),
            keyframes: vec![
                Keyframe::pos(0.0, [0.0, 0.62, 0.0], Easing::EaseInOut),
                Keyframe::pos(0.45, [0.0, 0.66, 0.0], Easing::EaseInOut),
                Keyframe::pos(0.90, [0.0, 0.62, 0.0], Easing::Linear),
            ],
        }],
        notifies: vec![],
    };
    let run_clip = AnimClip {
        name: "Run".into(),
        duration: 0.48,
        looping: true,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Torso".into(),
            keyframes: vec![
                Keyframe::pos(0.0, [0.0, 0.60, 0.0], Easing::EaseOut),
                Keyframe::pos(0.12, [0.0, 0.69, 0.0], Easing::EaseIn),
                Keyframe::pos(0.24, [0.0, 0.60, 0.0], Easing::EaseOut),
                Keyframe::pos(0.36, [0.0, 0.69, 0.0], Easing::EaseIn),
                Keyframe::pos(0.48, [0.0, 0.60, 0.0], Easing::Linear),
            ],
        }],
        notifies: vec![],
    };
    let jump_clip = AnimClip {
        name: "Jump".into(),
        duration: 0.40,
        looping: false,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Torso".into(),
            keyframes: vec![
                Keyframe::pos(0.0, [0.0, 0.64, 0.0], Easing::EaseOut),
                Keyframe::pos(0.20, [0.0, 0.74, 0.0], Easing::EaseInOut),
                Keyframe::pos(0.40, [0.0, 0.64, 0.0], Easing::Linear),
            ],
        }],
        notifies: vec![],
    };

    let sm = AnimStateMachine {
        entry_state: "Idle".into(),
        states: vec![
            AnimState {
                name: "Idle".into(),
                clip_name: "Idle".into(),
                speed: 1.0,
                looping: Some(true),
            },
            AnimState {
                name: "Run".into(),
                clip_name: "Run".into(),
                speed: 1.0,
                looping: Some(true),
            },
            AnimState {
                name: "Jump".into(),
                clip_name: "Jump".into(),
                speed: 1.0,
                looping: Some(false),
            },
        ],
        transitions: vec![
            AnimTransition {
                from_state: "Idle".into(),
                to_state: "Run".into(),
                crossfade_duration: 0.08,
                priority: 1,
                conditions: vec![TransitionCondition::Float {
                    param: "Speed".into(),
                    op: CompareOp::Greater,
                    value: 0.15,
                }],
            },
            AnimTransition {
                from_state: "Run".into(),
                to_state: "Idle".into(),
                crossfade_duration: 0.08,
                priority: 1,
                conditions: vec![TransitionCondition::Float {
                    param: "Speed".into(),
                    op: CompareOp::LessEq,
                    value: 0.15,
                }],
            },
            AnimTransition {
                from_state: "*".into(),
                to_state: "Jump".into(),
                crossfade_duration: 0.06,
                priority: 5,
                conditions: vec![TransitionCondition::Bool {
                    param: "Grounded".into(),
                    expected: false,
                }],
            },
            AnimTransition {
                from_state: "Jump".into(),
                to_state: "Idle".into(),
                crossfade_duration: 0.08,
                priority: 4,
                conditions: vec![TransitionCondition::Bool {
                    param: "Grounded".into(),
                    expected: true,
                }],
            },
        ],
        initial_params: BTreeMap::from([
            ("Speed".into(), AnimParamValue::Float(0.0)),
            ("Grounded".into(), AnimParamValue::Bool(true)),
            ("VerticalVel".into(), AnimParamValue::Float(0.0)),
            ("Moving".into(), AnimParamValue::Bool(false)),
        ]),
    };

    let skel = SkeletonComp {
        rig,
        skinned: false,
        ..Default::default()
    };
    let ap = AnimPlayerComp {
        clips: vec![idle_clip, run_clip, jump_clip],
        state_machine: Some(sm),
        quantize_fps: Some(12.0),
        ..Default::default()
    };
    (skel, ap)
}

/// Built-in Ink Studio-inspired Standard Gameplay Arena preset (`gameplay_arena`):
/// - 3-source world collision: Static Stone Courtyard + Climbable Steps + Raised Watchtower +
///   `DestructibleVoxelComp` Wooden Bridge spanning a ravine + South Stone Causeway +
///   `EnvironmentFieldComp` Chemistry Field
/// - `PlayerKnight`: `CharacterControllerComp` (`PlayerInput` WASD + Space + Shift), GAS `MoveSpeed`,
///   and automatic `AnimPlayerComp` (`Idle`/`Run`/`Jump`) parameter sync
/// - `PatrolGuard`: `NavAgentComp` (`Patrol`) + `CharacterControllerComp` (`NavAgent`) crossing the
///   destructible Wooden Bridge and dynamically rerouting via the South Causeway when blasted!
/// - `ChaserGolem`: `NavAgentComp` (`FollowEntity` -> `PlayerKnight`) with RVO local crowd avoidance
/// - `ArenaNavGrid`: 2.5D layered `NavGridComp` with `OffMeshLink` jump pad and live chemistry hazard costs
/// - 3 pure Luau-callback `TriggerVolumeComp` zones (`HealShrineTrigger`, `TrapZoneTrigger`, `GateSensorTrigger`)
pub fn preset_gameplay_arena() -> GameWorld {
    let mut world = GameWorld::new(SceneMeta {
        name: "Ink Gameplay Arena (KCC + Triggers + 2.5D NavGrid)".to_string(),
        default_res: 0.11,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.07, 0.10, 0.18],
    });

    // 1. West Courtyard Floor (top at y = 0.0, X in [-5.5, -1.2], Z in [-4.2, 4.2])
    world.spawn_blueprint(EntityBlueprint {
        name: "WestCourtyardFloor".into(),
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [-3.35, -0.35, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [2.15, 0.35, 4.2],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.13),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.18,
        }),
        material: Some(PixelMaterialComp {
            color: [90, 108, 136],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 1,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 2. East Keep Floor (top at y = 0.0, X in [1.2, 5.5], Z in [-4.2, 4.2])
    world.spawn_blueprint(EntityBlueprint {
        name: "EastKeepFloor".into(),
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [3.35, -0.35, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [2.15, 0.35, 4.2],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.13),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.18,
        }),
        material: Some(PixelMaterialComp {
            color: [104, 114, 138],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 2,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 3. South Stone Causeway (alternate intact crossing at Z = 3.1, top at y = 0.0)
    world.spawn_blueprint(EntityBlueprint {
        name: "SouthCauseway".into(),
        tags: vec!["static".into(), "floor".into(), "bridge".into()],
        transform: Transform {
            pos: [0.0, -0.35, 3.1],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [1.35, 0.35, 0.95],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.12),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.16,
        }),
        material: Some(PixelMaterialComp {
            color: [122, 130, 148],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.07,
            outline_group_id: 3,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 4. Climbable Shrine Steps (Step1: y=0.24, Step2: y=0.48, ShrinePlatform: y=0.72)
    for (idx, (name, pos, half_ext, col)) in [
        (
            "ShrineStep1",
            [-3.9, 0.12, -1.75],
            [1.15, 0.12, 0.42],
            [114, 132, 152],
        ),
        (
            "ShrineStep2",
            [-3.9, 0.24, -2.40],
            [1.15, 0.24, 0.42],
            [126, 146, 164],
        ),
        (
            "ElevatedShrinePlatform",
            [-3.9, 0.36, -3.35],
            [1.35, 0.36, 0.80],
            [86, 146, 128],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        world.spawn_blueprint(EntityBlueprint {
            name: name.into(),
            tags: vec!["static".into(), "steps".into()],
            transform: Transform {
                pos,
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: half_ext,
                    radius: 0.03,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.11),
                splat_scale: 0.92,
                anisotropy: 0.22,
                jitter: 0.14,
            }),
            material: Some(PixelMaterialComp {
                color: col,
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                color_noise: 0.06,
                outline_group_id: 4 + idx as u16,
                ..Default::default()
            }),
            ..Default::default()
        });
    }

    // 5. Destructible Voxel Wooden Bridge spanning the center ravine (X in [-1.44, 1.44], deck top at Y = 0.0!)
    let bridge_comp = DestructibleVoxelComp::new(
        VoxelRecipe::WoodenBridge {
            length: 18,
            width: 10,
            thickness: 2,
            pillar_height: 2,
        },
        0.16,
    );
    world.spawn_blueprint(EntityBlueprint {
        name: "WoodenBridge".into(),
        tags: vec!["destructible".into(), "bridge".into()],
        transform: Transform {
            pos: [0.0, -0.64, 0.20],
            ..Default::default()
        },
        destructible_voxel: Some(bridge_comp),
        material: Some(PixelMaterialComp {
            color: [168, 112, 68],
            ramp_id: 4,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.10,
            outline_group_id: 10,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 6. Raised East Watchtower Deck (top at y = 1.40, reached via OffMeshLink jump pad!)
    world.spawn_blueprint(EntityBlueprint {
        name: "WatchtowerDeck".into(),
        tags: vec!["static".into(), "tower".into()],
        transform: Transform {
            pos: [4.2, 0.70, -2.8],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.95, 0.70, 0.95],
                radius: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.11),
            splat_scale: 0.92,
            anisotropy: 0.24,
            jitter: 0.16,
        }),
        material: Some(PixelMaterialComp {
            color: [130, 120, 152],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.07,
            outline_group_id: 11,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 7. Tactical Stone Cover Pillar on East Keep
    world.spawn_blueprint(EntityBlueprint {
        name: "StonePillar".into(),
        tags: vec!["static".into(), "cover".into()],
        transform: Transform {
            pos: [2.2, 0.65, -0.95],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Cylinder {
                radius: 0.42,
                half_height: 0.65,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.10),
            splat_scale: 0.92,
            anisotropy: 0.24,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [138, 146, 162],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.07,
            outline_group_id: 12,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 8. Crystal Gate Barrier (opened/deactivated by Luau `GateSensorTrigger`!)
    world.spawn_blueprint(EntityBlueprint {
        name: "CrystalGate".into(),
        tags: vec!["gate".into(), "crystal".into()],
        transform: Transform {
            pos: [3.85, 0.90, 0.20],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.22, 0.90, 1.05],
                radius: 0.06,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.10),
            splat_scale: 0.90,
            anisotropy: 0.30,
            jitter: 0.15,
        }),
        material: Some(PixelMaterialComp {
            color: [56, 224, 248],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.96,
            color_noise: 0.05,
            outline_group_id: 13,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 9. Persistent Environment Chemistry Field (for Fire Trap + AI hazard avoidance!)
    let mut chem_comp = EnvironmentFieldComp::new(EnvironmentFieldConfig {
        grid_x: 32,
        grid_z: 32,
        cell_size: 0.40,
        auto_center: true,
        fire_spread_rate: 1.2,
        ecology_regrowth_rate: 0.02,
        ..Default::default()
    });
    chem_comp.seed_from_scene_terrain = false;
    {
        let grid = chem_comp.ensure_grid();
        // Pre-seed flammable dry brush / oil around TrapZoneTrigger [2.2, 0.2] so fire ignites richly
        for iz in 0..grid.grid_z() {
            for ix in 0..grid.grid_x() {
                let [wx, wz] = grid.cell_to_world(ix, iz);
                let dist_trap = (wx - 2.2).hypot(wz - 0.2);
                if dist_trap < 1.35 {
                    let i = (iz * grid.grid_x() + ix) as usize;
                    grid.cells[i].fuel = 0.85;
                    grid.cells[i].oil = 0.35;
                    grid.cells[i].moisture = 0.05;
                }
            }
        }
        chem_comp.commit_overrides_from_grid();
    }
    world.spawn_blueprint(EntityBlueprint {
        name: "ArenaChemistryField".into(),
        tags: vec!["chemistry".into(), "field".into()],
        environment_field: Some(chem_comp),
        ..Default::default()
    });

    // 10. PlayerKnight (KCC PlayerInput + GAS Health/MoveSpeed + AnimPlayerComp)
    let mut player_asc = AbilitySystemComp::combat_starter(120.0, 100.0, 24.0);
    player_asc.attributes.set_base("Health", 80.0); // Starts slightly injured so HealShrine demonstrably heals!
    player_asc.attributes.set_base("MaxHealth", 120.0);
    player_asc.attributes.set_base("MoveSpeed", 1.0);
    player_asc.initial_tags.push(GameplayTag::new("Faction.Player"));
    let (player_skel, player_anim) = build_biped_anim_player("PlayerKnight");
    let player_id = world.spawn_blueprint(EntityBlueprint {
        name: "PlayerKnight".into(),
        tags: vec!["player".into(), "hero".into(), "character".into()],
        transform: Transform {
            pos: [-3.2, 0.0, 0.20],
            rot_deg: [0.0, 90.0, 0.0],
            scale: [1.0; 3],
        },
        character_controller: Some(CharacterControllerComp {
            radius: 0.30,
            height: 1.32,
            move_speed: 4.8,
            sprint_multiplier: 1.45,
            step_height: 0.42,
            max_slope_deg: 46.0,
            control_mode: CharacterControlMode::PlayerInput,
            auto_drive_anim: true,
            ..Default::default()
        }),
        ability_system: Some(player_asc),
        skeleton: Some(player_skel),
        anim_player: Some(player_anim),
        ..Default::default()
    });
    // PlayerKnight child visuals (body + helmet + cobalt cape + golden shield, feet at local y = 0)
    world.spawn_blueprint(EntityBlueprint {
        name: "PlayerKnightBody".into(),
        tags: vec!["player_visual".into()],
        parent: Some(player_id),
        transform: Transform {
            pos: [0.0, 0.56, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.24,
                half_height: 0.32,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.085),
            splat_scale: 0.92,
            anisotropy: 0.26,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [56, 152, 248],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 20,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "PlayerKnightHelm".into(),
        tags: vec!["player_visual".into()],
        parent: Some(player_id),
        transform: Transform {
            pos: [0.0, 1.12, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.22 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.08),
            splat_scale: 0.92,
            anisotropy: 0.24,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [236, 242, 252],
            ramp_id: 0,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.04,
            outline_group_id: 21,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "PlayerKnightShield".into(),
        tags: vec!["player_visual".into()],
        parent: Some(player_id),
        transform: Transform {
            pos: [0.28, 0.64, 0.18],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.07, 0.22, 0.16],
                radius: 0.03,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.08),
            splat_scale: 0.90,
            anisotropy: 0.22,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [252, 200, 62],
            ramp_id: 6,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.05,
            outline_group_id: 22,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 11. PatrolGuard (NavAgent Patrol across the WoodenBridge + KCC NavAgent + AnimPlayer)
    let (guard_skel, guard_anim) = build_biped_anim_player("PatrolGuard");
    let guard_id = world.spawn_blueprint(EntityBlueprint {
        name: "PatrolGuard".into(),
        tags: vec!["npc".into(), "guard".into(), "character".into()],
        transform: Transform {
            pos: [-2.0, 0.0, 0.20],
            rot_deg: [0.0, 90.0, 0.0],
            scale: [1.0; 3],
        },
        character_controller: Some(CharacterControllerComp {
            radius: 0.28,
            height: 1.28,
            move_speed: 3.4,
            step_height: 0.42,
            control_mode: CharacterControlMode::NavAgent,
            auto_drive_anim: true,
            ..Default::default()
        }),
        nav_agent: Some(NavAgentComp {
            goal: NavGoal::Patrol {
                waypoints: vec![[-2.0, 0.0, 0.20], [2.4, 0.0, 1.55]],
                loop_patrol: true,
                wait_seconds: 0.35,
            },
            stopping_distance: 0.40,
            repath_interval: 0.35,
            avoidance_strength: 1.0,
            avoidance_radius: 0.45,
            avoid_hazards: true,
            ..Default::default()
        }),
        skeleton: Some(guard_skel),
        anim_player: Some(guard_anim),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "PatrolGuardBody".into(),
        tags: vec!["npc_visual".into()],
        parent: Some(guard_id),
        transform: Transform {
            pos: [0.0, 0.54, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.23,
                half_height: 0.31,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.085),
            splat_scale: 0.92,
            anisotropy: 0.26,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [228, 68, 76],
            ramp_id: 7,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 24,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "PatrolGuardHelm".into(),
        tags: vec!["npc_visual".into()],
        parent: Some(guard_id),
        transform: Transform {
            pos: [0.0, 1.08, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.20 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.08),
            splat_scale: 0.92,
            anisotropy: 0.24,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [250, 186, 68],
            ramp_id: 6,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.05,
            outline_group_id: 25,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 12. ChaserGolem (NavAgent FollowEntity -> PlayerKnight + RVO local crowd avoidance)
    let golem_id = world.spawn_blueprint(EntityBlueprint {
        name: "ChaserGolem".into(),
        tags: vec!["npc".into(), "enemy".into(), "character".into()],
        transform: Transform {
            pos: [3.2, 0.0, 2.75],
            rot_deg: [0.0, -90.0, 0.0],
            scale: [1.0; 3],
        },
        character_controller: Some(CharacterControllerComp {
            radius: 0.34,
            height: 1.40,
            move_speed: 2.6,
            step_height: 0.42,
            control_mode: CharacterControlMode::NavAgent,
            auto_drive_anim: false,
            ..Default::default()
        }),
        nav_agent: Some(NavAgentComp {
            goal: NavGoal::FollowEntity {
                target_entity: player_id.0,
                repath_distance: 0.65,
            },
            stopping_distance: 1.25,
            repath_interval: 0.45,
            avoidance_strength: 1.0,
            avoidance_radius: 0.55,
            avoid_hazards: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "ChaserGolemTorso".into(),
        tags: vec!["npc_visual".into()],
        parent: Some(golem_id),
        transform: Transform {
            pos: [0.0, 0.68, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.34, 0.46, 0.28],
                radius: 0.08,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.92,
            anisotropy: 0.28,
            jitter: 0.16,
        }),
        material: Some(PixelMaterialComp {
            color: [118, 178, 92],
            ramp_id: 1,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.10,
            outline_group_id: 26,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 13. ArenaNavGrid (2.5D layered navigation + Watchtower OffMeshLink jump pad)
    world.spawn_blueprint(EntityBlueprint {
        name: "ArenaNavGrid".into(),
        tags: vec!["nav".into(), "navgrid".into()],
        nav_grid: Some(NavGridComp {
            bounds_min: [-5.6, -4.4],
            bounds_max: [5.6, 4.4],
            cell_size: 0.35,
            agent_radius: 0.28,
            agent_height: 1.28,
            max_step_height: 0.45,
            max_drop_height: 1.50,
            max_slope_deg: 46.0,
            hazard_cost_weight: 8.0,
            auto_bake_on_play: true,
            off_mesh_links: vec![OffMeshLink {
                start: [2.85, 0.0, -2.8],
                end: [4.2, 1.40, -2.8],
                bidirectional: true,
                cost_mult: 1.3,
            }],
            ..Default::default()
        }),
        ..Default::default()
    });

    // 14. Pure-Luau Trigger #1: HealShrineTrigger (Sphere on ElevatedShrinePlatform)
    let heal_id = world.spawn_blueprint(EntityBlueprint {
        name: "HealShrineTrigger".into(),
        tags: vec!["trigger".into(), "shrine".into()],
        transform: Transform {
            pos: [-3.9, 0.72, -3.35],
            ..Default::default()
        },
        trigger_volume: Some(TriggerVolumeComp {
            shape: TriggerShape::Sphere { radius: 0.95 },
            filter_tags: vec!["player".into()],
            cooldown: 0.45,
            ..Default::default()
        }),
        script: Some(ScriptComp {
            script_path: "behaviors/heal_shrine".into(),
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "HealShrineCrystal".into(),
        tags: vec!["trigger_marker".into()],
        parent: Some(heal_id),
        transform: Transform {
            pos: [0.0, 0.48, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Torus {
                major_radius: 0.42,
                minor_radius: 0.09,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.90,
            anisotropy: 0.25,
            jitter: 0.10,
        }),
        material: Some(PixelMaterialComp {
            color: [68, 242, 152],
            ramp_id: 1,
            footprint: FootprintShape::HardDisc,
            opacity: 0.96,
            color_noise: 0.04,
            outline_group_id: 30,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 15. Pure-Luau Trigger #2: TrapZoneTrigger (Box near East Bridge Landing -> ignites Fire!)
    let trap_id = world.spawn_blueprint(EntityBlueprint {
        name: "TrapZoneTrigger".into(),
        tags: vec!["trigger".into(), "trap".into()],
        transform: Transform {
            pos: [2.2, 0.45, 0.20],
            ..Default::default()
        },
        trigger_volume: Some(TriggerVolumeComp {
            shape: TriggerShape::Box {
                half_extents: [0.85, 0.65, 0.85],
            },
            filter_tags: vec!["player".into()],
            cooldown: 0.90,
            ..Default::default()
        }),
        script: Some(ScriptComp {
            script_path: "behaviors/fire_trap".into(),
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "TrapRunePlate".into(),
        tags: vec!["trigger_marker".into()],
        parent: Some(trap_id),
        transform: Transform {
            pos: [0.0, -0.40, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Cylinder {
                radius: 0.62,
                half_height: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.90,
            anisotropy: 0.22,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [248, 124, 48],
            ramp_id: 7,
            footprint: FootprintShape::HardDisc,
            opacity: 0.96,
            color_noise: 0.06,
            outline_group_id: 31,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 16. Pure-Luau Trigger #3: GateSensorTrigger (Cylinder -> opens CrystalGate!)
    let gate_trig_id = world.spawn_blueprint(EntityBlueprint {
        name: "GateSensorTrigger".into(),
        tags: vec!["trigger".into(), "sensor".into()],
        transform: Transform {
            pos: [2.4, 0.45, -2.0],
            ..Default::default()
        },
        trigger_volume: Some(TriggerVolumeComp {
            shape: TriggerShape::Cylinder {
                radius: 0.85,
                half_height: 0.65,
            },
            filter_tags: vec!["player".into()],
            ..Default::default()
        }),
        script: Some(ScriptComp {
            script_path: "behaviors/gate_sensor".into(),
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "GateSensorPad".into(),
        tags: vec!["trigger_marker".into()],
        parent: Some(gate_trig_id),
        transform: Transform {
            pos: [0.0, -0.40, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Cylinder {
                radius: 0.58,
                half_height: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.90,
            anisotropy: 0.22,
            jitter: 0.10,
        }),
        material: Some(PixelMaterialComp {
            color: [72, 214, 252],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.96,
            color_noise: 0.04,
            outline_group_id: 32,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 17. Crisp Studio Lighting + Primary Isometric Camera
    world.spawn_blueprint(EntityBlueprint {
        name: "StudioSun".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [7.0, 10.0, 5.5],
            rot_deg: [-46.0, 38.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.95, 0.86],
            intensity: 1.25,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "ShrineEmeraldLight".into(),
        tags: vec!["light".into()],
        transform: Transform {
            pos: [-3.9, 1.8, -3.35],
            ..Default::default()
        },
        point_light: Some(PointLightComp {
            color: [0.35, 1.0, 0.65],
            intensity: 2.2,
            radius: 4.5,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "CrystalGateLight".into(),
        tags: vec!["light".into()],
        transform: Transform {
            pos: [3.6, 1.7, 0.20],
            ..Default::default()
        },
        point_light: Some(PointLightComp {
            color: [0.32, 0.88, 1.0],
            intensity: 2.0,
            radius: 4.2,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "ArenaSkyLight".into(),
        tags: vec!["light".into(), "sky".into()],
        sky_light: Some(SkyLightComp {
            zenith_color: [0.46, 0.62, 0.92],
            horizon_color: [0.34, 0.44, 0.64],
            ground_color: [0.18, 0.20, 0.28],
            intensity: 0.42,
            ..Default::default()
        }),
        ..Default::default()
    });
    world.spawn_blueprint(EntityBlueprint {
        name: "MainCamera".into(),
        tags: vec!["camera".into(), "main".into()],
        transform: Transform {
            pos: [9.2, 10.6, 9.5],
            rot_deg: [-38.5, 42.0, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: ProjectionMode::Orthographic,
            fov_y_deg: 38.0,
            ortho_half_height: 5.9,
            near: 0.1,
            far: 120.0,
            focus_distance: 15.6,
            is_primary: true,
        }),
        ..Default::default()
    });

    world.rebuild_children_and_transforms();
    world
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene_doc::SceneDoc;
    use engine_ecs::components::NavGridComp;

    #[test]
    fn gameplay_arena_ron_roundtrips_and_navgrid_bakes_cleanly() {
        let world = preset_gameplay_arena();
        let doc = SceneDoc::from_world(&world);
        let ron_text =
            ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default()).expect("RON ser");
        let parsed: SceneDoc = ron::from_str(&ron_text).expect("RON parse");
        assert_eq!(parsed.entities.len(), doc.entities.len());

        let rt = parsed.to_world();
        let cw = build_gameplay_collision_world(&rt);
        assert!(cw.sdf_groups.len() >= 6);
        assert_eq!(cw.voxels.len(), 1, "WoodenBridge voxel collider");
        assert_eq!(cw.chem_grids.len(), 1, "ArenaChemistryField");

        // Bake ArenaNavGrid and verify path from West Courtyard across WoodenBridge to East Keep!
        let nav_id = rt
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                rt.hecs_entity(id)
                    .and_then(|e| rt.ecs.get::<&NavGridComp>(e).ok())
                    .is_some()
            })
            .expect("ArenaNavGrid");
        let mut nav: NavGridComp = (*rt
            .ecs
            .get::<&NavGridComp>(rt.hecs_entity(nav_id).unwrap())
            .unwrap())
        .clone();
        nav.bake_full(&cw);
        assert!(
            nav.runtime.walkable_span_count > 100,
            "ArenaNavGrid must bake rich walkable spans (got {})",
            nav.runtime.walkable_span_count
        );

        let res = nav.find_path(
            &cw,
            Vec3::new(-2.0, 0.0, 0.2),
            Vec3::new(2.4, 0.0, 0.2),
            true,
        );
        assert!(res.found, "Path across WoodenBridge must succeed");
        assert!(res.waypoints.len() >= 2);
        // Path should cross the WoodenBridge (z near 0.2) rather than detouring down to SouthCauseway (z = 3.1)!
        assert!(
            res.waypoints.iter().all(|p| p[2] < 2.2),
            "Intact WoodenBridge path should stay north of SouthCauseway, got {:?}",
            res.waypoints
        );
    }
}
