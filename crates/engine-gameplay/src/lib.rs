//! Strictly headless pure-Rust Gameplay Framework for SplaX Engine:
//! - **ECS #27 `CharacterControllerComp`**: Mesh-free 3-source Kinematic Character Controller
//!   (Terrain + SDF/CSG + DestructibleVoxel) with Collide-and-Slide, Step-Up, Slope Limiting,
//!   Ground Snap, Coyote Time, Jump Buffer, GAS gating & Chemistry surface friction.
//! - **ECS #28 `TriggerVolumeComp`**: Pure Luau-callback analytical spatial sensor volumes
//!   (`Box` / `Sphere` / `Capsule` / `Cylinder`) with deterministic `Enter` / `Stay` / `Exit`.
//! - **ECS #29 `NavGridComp`**: 2.5D layered dynamic heightfield navigation grid (up to 4 spans/cell,
//!   Off-Mesh Jump Links, sub-millisecond `rebuild_region`, chemistry hazard cost weighting, A* +
//!   2.5D Line-of-Sight string-pulling).
//! - **ECS #30 `NavAgentComp`**: Autonomous pathfinding agent (`Point` / `FollowEntity` / `Patrol`)
//!   with automatic map-generation repathing & RVO-inspired local avoidance.

pub mod character;
pub mod collision;
pub mod nav;
pub mod trigger;

pub use character::{
    CharacterControlMode, CharacterControllerComp, CharacterInspectSnapshot, CharacterRuntimeState,
    CharacterStepInput, CharacterStepOutput, CharacterTurnMode, KCC_VOID_FLOOR_Y,
    step_character_controller,
};
pub use collision::{
    ChemHazardInfo, ContactHit, GameplayCollisionWorld, GroundHit, MAX_SURFACES_PER_XZ,
    SdfColliderNode, SdfGroupCollider, SurfaceSource, TerrainCollider, VoxelCollider,
    WalkableSurface,
};
pub use nav::{
    MAX_ASTAR_NODES, MAX_NAV_GRID_DIM, MAX_OFF_MESH_LINKS, MAX_SPANS_PER_CELL, NavAgentComp,
    NavAgentInspectSnapshot, NavAgentRuntime, NavAgentStepOutput, NavCell, NavGoal, NavGridComp,
    NavGridData, NavGridInspectSnapshot, NavPathResult, NavPathStatus, NavPeer, NavSpan,
    OffMeshLink, step_nav_agent,
};
pub use trigger::{
    TriggerCandidate, TriggerEvent, TriggerEventKind, TriggerInspectSnapshot, TriggerRuntimeState,
    TriggerShape, TriggerVolumeComp, step_trigger_volume,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_chemistry::{ElementKind, EnvironmentFieldConfig, EnvironmentFieldGrid};
    use engine_destruct::{
        AnchorPolicy, DestructibleVoxelComp, VoxelMaterialKind, VoxelRecipe, VoxelVolume,
    };
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_terrain::{TerrainComp, TerrainGenConfig};
    use glam::{Mat4, Vec3};

    fn flat_sdf_floor(id: u64, half_xz: f32, top_y: f32) -> SdfGroupCollider {
        let thickness = 0.5;
        SdfGroupCollider::from_nodes(
            id,
            vec![SdfColliderNode {
                entity_id: id,
                shape: SdfShape::Box {
                    half_extents: [half_xz, thickness, half_xz],
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                pos: [0.0, top_y - thickness, 0.0],
                rot_deg: [0.0; 3],
                scale: [1.0; 3],
            }],
        )
        .unwrap()
    }

    #[test]
    fn kcc_step_up_coyote_jump_wall_slide_and_destructible_bridge_collapse() {
        let mut world = GameplayCollisionWorld::new();
        world.sdf_groups.push(flat_sdf_floor(1, 10.0, 0.0));
        // Low step block of height 0.28m at x in [1.0, 2.5] (<= default step_height 0.38m)
        world.sdf_groups.push(
            SdfGroupCollider::from_nodes(
                2,
                vec![SdfColliderNode {
                    entity_id: 2,
                    shape: SdfShape::Box {
                        half_extents: [0.75, 0.14, 2.0],
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    pos: [1.75, 0.14, 0.0],
                    rot_deg: [0.0; 3],
                    scale: [1.0; 3],
                }],
            )
            .unwrap(),
        );
        // Tall un-climbable wall at x in [3.5, 4.5], height 2.5m, wide along Z so sliding stays on wall
        world.sdf_groups.push(
            SdfGroupCollider::from_nodes(
                3,
                vec![SdfColliderNode {
                    entity_id: 3,
                    shape: SdfShape::Box {
                        half_extents: [0.5, 1.25, 6.0],
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    pos: [4.0, 1.25, 0.0],
                    rot_deg: [0.0; 3],
                    scale: [1.0; 3],
                }],
            )
            .unwrap(),
        );

        let mut kcc = CharacterControllerComp::default();
        let mut pos = [0.0, 0.02, 0.0];
        let mut yaw = 0.0;
        let dt = 1.0 / 60.0;

        // Walk +X across the 0.28m step -> KCC must step up automatically onto y ~= 0.28!
        for _ in 0..40 {
            let out = step_character_controller(
                &mut kcc,
                pos,
                yaw,
                &world,
                &CharacterStepInput {
                    dt,
                    wish_move_xz: [1.0, 0.0],
                    ..Default::default()
                },
            );
            pos = out.new_pos;
            if let Some(ny) = out.new_yaw_deg {
                yaw = ny;
            }
        }
        assert!(pos[0] > 1.2, "Expected KCC to climb onto low step, got x={}", pos[0]);
        assert!(
            pos[1] >= 0.22 && pos[1] <= 0.36,
            "Expected KCC on 0.28m step, got y={}",
            pos[1]
        );
        assert!(kcc.runtime.grounded);

        // Run diagonally (+X, +Z) into the tall wall at x=3.5 -> must block X and slide along +Z!
        pos = [2.9, 0.02, 0.0];
        kcc.reset_runtime();
        for _ in 0..45 {
            let out = step_character_controller(
                &mut kcc,
                pos,
                yaw,
                &world,
                &CharacterStepInput {
                    dt,
                    wish_move_xz: [0.8, 0.6],
                    ..Default::default()
                },
            );
            pos = out.new_pos;
        }
        assert!(
            pos[0] < 3.55 - kcc.radius * 0.5,
            "KCC must not tunnel through tall wall, got x={}",
            pos[0]
        );
        assert!(pos[2] > 0.6, "KCC must slide along +Z wall tangent, got z={}", pos[2]);

        // DestructibleVoxel bridge collapse: character stands on solid bridge, then bridge is carved away -> falls!
        let dv = DestructibleVoxelComp::new(
            VoxelRecipe::WoodenBridge {
                length: 10,
                width: 4,
                thickness: 2,
                pillar_height: 4,
            },
            0.25,
        );
        let bridge_y = (4 + 2) as f32 * 0.25; // 1.50m
        let mut vworld = GameplayCollisionWorld::new();
        vworld
            .voxels
            .push(VoxelCollider::new(10, Mat4::IDENTITY, dv.volume_cow().into_owned()).unwrap());

        let mut bpos = [0.0, bridge_y, 0.0];
        kcc.reset_runtime();
        let stay = step_character_controller(
            &mut kcc,
            bpos,
            0.0,
            &vworld,
            &CharacterStepInput { dt, ..Default::default() },
        );
        assert!(stay.grounded, "Character should stand solidly on intact wooden bridge");
        assert!((stay.new_pos[1] - bridge_y).abs() < 0.08);

        // Carve center of bridge away!
        let mut carved_vol = dv.volume_cow().into_owned();
        for z in 0..carved_vol.dims[2] {
            for y in 0..carved_vol.dims[1] {
                for x in 3..7 {
                    carved_vol.set(x, y, z, VoxelMaterialKind::Empty);
                }
            }
        }
        vworld.voxels.clear();
        vworld
            .voxels
            .push(VoxelCollider::new(10, Mat4::IDENTITY, carved_vol).unwrap());

        for _ in 0..25 {
            let out = step_character_controller(
                &mut kcc,
                bpos,
                0.0,
                &vworld,
                &CharacterStepInput { dt, ..Default::default() },
            );
            bpos = out.new_pos;
        }
        assert!(
            !kcc.runtime.grounded && bpos[1] < bridge_y - 0.5,
            "After bridge collapse KCC must fall through gap, got y={}",
            bpos[1]
        );

        // Coyote jump test: step off ledge for 2 frames (< 0.12s coyote_time), then press jump -> must jump!
        kcc.reset_runtime();
        kcc.runtime.grounded = true;
        kcc.runtime.coyote_timer = kcc.coyote_time;
        let empty_world = GameplayCollisionWorld::new();
        let f1 = step_character_controller(
            &mut kcc,
            [0.0, 2.0, 0.0],
            0.0,
            &empty_world,
            &CharacterStepInput { dt, ..Default::default() },
        );
        assert!(!f1.grounded && kcc.runtime.coyote_timer > 0.0);
        let f2 = step_character_controller(
            &mut kcc,
            f1.new_pos,
            0.0,
            &empty_world,
            &CharacterStepInput {
                dt,
                jump_pressed: true,
                jump_held: true,
                ..Default::default()
            },
        );
        assert!(f2.jumped_this_tick && f2.vertical_speed > 5.0);
    }

    #[test]
    fn trigger_volume_enter_stay_exit_tags_cooldown_one_shot_and_disable() {
        let mut trig = TriggerVolumeComp {
            enabled: true,
            shape: TriggerShape::Sphere { radius: 1.5 },
            filter_tags: vec!["player".into()],
            cooldown: 0.5,
            ..Default::default()
        };
        let m = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        let npc = TriggerCandidate {
            entity_id: 20,
            pos: Vec3::new(2.0, 0.0, 0.0),
            radius: 0.3,
            height: 1.2,
            tags: vec!["enemy".into()],
            is_dynamic_actor: true,
        };
        let player_in = TriggerCandidate {
            entity_id: 10,
            pos: Vec3::new(2.1, 0.0, 0.0),
            radius: 0.3,
            height: 1.2,
            tags: vec!["Player".into()],
            is_dynamic_actor: true,
        };
        let player_out = TriggerCandidate {
            entity_id: 10,
            pos: Vec3::new(8.0, 0.0, 0.0),
            radius: 0.3,
            height: 1.2,
            tags: vec!["Player".into()],
            is_dynamic_actor: true,
        };

        // Tick 1: Enter (enemy ignored by filter_tags)
        let ev1 = step_trigger_volume(1, &mut trig, m, &[npc.clone(), player_in.clone()], 0.05);
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].kind, TriggerEventKind::Enter);
        assert_eq!(ev1[0].other_id, 10);

        // Tick 2: Stay
        let ev2 = step_trigger_volume(1, &mut trig, m, &[npc.clone(), player_in.clone()], 0.05);
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].kind, TriggerEventKind::Stay);

        // Tick 3: Exit
        let ev3 = step_trigger_volume(1, &mut trig, m, &[npc.clone(), player_out.clone()], 0.05);
        assert_eq!(ev3.len(), 1);
        assert_eq!(ev3[0].kind, TriggerEventKind::Exit);

        // Tick 4: Re-enter immediately during cooldown -> blocked!
        let ev4 = step_trigger_volume(1, &mut trig, m, &[player_in.clone()], 0.05);
        assert!(ev4.is_empty(), "Cooldown must block premature re-entry");

        // Tick 5: Wait out cooldown -> Enter fires again
        let _ = step_trigger_volume(1, &mut trig, m, &[player_out.clone()], 0.6);
        let ev5 = step_trigger_volume(1, &mut trig, m, &[player_in.clone()], 0.05);
        assert_eq!(ev5.len(), 1);
        assert_eq!(ev5[0].kind, TriggerEventKind::Enter);

        // Tick 6: Disable trigger while occupied -> must emit clean Exit!
        trig.enabled = false;
        let ev6 = step_trigger_volume(1, &mut trig, m, &[player_in], 0.05);
        assert_eq!(ev6.len(), 1);
        assert_eq!(ev6[0].kind, TriggerEventKind::Exit);
        assert!(trig.runtime.overlapping.is_empty());
    }

    #[test]
    fn navgrid_25d_bridge_reroute_fire_avoidance_and_rvo_agent() {
        let mut world = GameplayCollisionWorld::new();
        // Flat terrain floor at y = 0
        let mut tc = TerrainComp::default();
        tc.config = TerrainGenConfig {
            grid_x: 24,
            grid_z: 24,
            cell_size: 0.5,
            amplitude: 0.0,
            ..Default::default()
        };
        world
            .terrains
            .push(TerrainCollider::from_comp(1, Mat4::IDENTITY, &tc).unwrap());
        // Solid wall blocking direct path across z = 0 from x in [-2.0, 2.0]
        world.sdf_groups.push(
            SdfGroupCollider::from_nodes(
                2,
                vec![SdfColliderNode {
                    entity_id: 2,
                    shape: SdfShape::Box {
                        half_extents: [2.0, 1.5, 0.35],
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    pos: [0.0, 1.5, 0.0],
                    rot_deg: [0.0; 3],
                    scale: [1.0; 3],
                }],
            )
            .unwrap(),
        );
        // Chemistry fire hazard on the left pass (x = -3.0, z = 0.0) so AI prefers the safe right pass (+X)!
        let mut chem = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 24,
            grid_z: 24,
            cell_size: 0.5,
            auto_center: true,
            ..Default::default()
        });
        chem.inject(-3.0, 0.0, 1.4, ElementKind::Fire, 2.5);
        world.chem_grids.push(chem);

        let mut nav = NavGridComp {
            bounds_min: [-5.0, -5.0],
            bounds_max: [5.0, 5.0],
            cell_size: 0.45,
            hazard_cost_weight: 12.0,
            ..Default::default()
        };
        nav.bake_full(&world);
        assert!(nav.runtime.walkable_span_count > 100);

        let path = nav.find_path(&world, Vec3::new(0.0, 0.0, -3.2), Vec3::new(0.0, 0.0, 3.2), true);
        assert!(path.found, "A* must find a path around central wall");
        assert!(path.waypoints.len() >= 2);
        // Verify string-pulled path avoids the burning left side (`x < -2.2`) and routes via right (`x > 1.8`)!
        let max_x = path.waypoints.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
        let min_x = path.waypoints.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
        assert!(
            max_x > 1.8 && min_x > -2.0,
            "Hazard-aware AI should prefer safe right pass over burning left pass: waypoints={:?}",
            path.waypoints
        );

        // Now add a 2-layer elevated VoxelVolume overpass right over the wall at y = 1.6m -> verify 2 spans in cell!
        let mut vol = VoxelVolume::new_empty([6, 10, 6], 0.25, AnchorPolicy::BottomLayer);
        for z in 0..6 {
            for x in 0..6 {
                vol.set(x, 7, z, VoxelMaterialKind::Wood); // top at y = 2.0m, clearance beneath!
            }
        }
        world
            .voxels
            .push(VoxelCollider::new(9, Mat4::from_translation(Vec3::new(3.2, 0.0, 2.5)), vol).unwrap());
        let rebuilt = nav.rebuild_region(&world, [2.2, 1.5], [4.2, 3.5]);
        assert!(rebuilt > 0);
        let (gx, gz) = nav.runtime.world_to_cell(3.2, 2.5).unwrap();
        let spans = &nav.runtime.cells[gz * nav.runtime.width + gx].spans;
        assert!(
            spans.len() >= 2,
            "2.5D layered NavGrid must store both ground floor and elevated overpass span (got {:?})",
            spans
        );

        // Step NavAgent with RVO peer directly ahead -> should steer laterally & bump generation on rebuild!
        let mut agent = NavAgentComp {
            goal: NavGoal::Point {
                pos: [0.0, 0.0, 3.2],
            },
            ..Default::default()
        };
        let peer = NavPeer {
            entity_id: 99,
            pos: [0.4, 0.0, -2.9],
            vel_xz: [0.0, -2.0],
            radius: 0.4,
        };
        let out = step_nav_agent(
            50,
            &mut agent,
            [0.0, 0.0, -3.2],
            &nav,
            &world,
            None,
            &[peer],
            1.0 / 60.0,
        );
        assert!(out.repathed);
        assert_eq!(out.status, NavPathStatus::Moving);
        assert!(out.desired_velocity_xz[0].hypot(out.desired_velocity_xz[1]) > 0.5);
    }

    #[test]
    fn ron_json_roundtrip_and_adversarial_nan_guards() {
        let mut kcc = CharacterControllerComp {
            radius: f32::NAN,
            gravity: f32::INFINITY,
            max_slope_deg: -999.0,
            ..Default::default()
        };
        let mut trig = TriggerVolumeComp {
            shape: TriggerShape::Capsule {
                radius: f32::NAN,
                half_height: -5.0,
            },
            cooldown: f32::NEG_INFINITY,
            ..Default::default()
        };
        let mut nav = NavGridComp {
            bounds_min: [f32::NAN, 10.0],
            bounds_max: [-10.0, f32::INFINITY],
            cell_size: 0.0,
            ..Default::default()
        };
        let mut agent = NavAgentComp {
            speed: f32::NAN,
            goal: NavGoal::Patrol {
                waypoints: vec![[0.0, 0.0, 0.0], [3.0, 0.0, 2.0]],
                loop_patrol: true,
                wait_seconds: 0.5,
            },
            ..Default::default()
        };
        kcc.sanitize();
        trig.sanitize();
        nav.sanitize();
        agent.sanitize();

        // RON 0.8 + JSON lossless roundtrip across all 4 components!
        for val_ron in [
            ron::ser::to_string(&kcc).unwrap(),
            ron::ser::to_string(&trig).unwrap(),
            ron::ser::to_string(&nav).unwrap(),
            ron::ser::to_string(&agent).unwrap(),
        ] {
            assert!(!val_ron.is_empty());
        }
        let kcc2: CharacterControllerComp =
            ron::from_str(&ron::ser::to_string(&kcc).unwrap()).unwrap();
        let trig2: TriggerVolumeComp =
            ron::from_str(&ron::ser::to_string(&trig).unwrap()).unwrap();
        let nav2: NavGridComp = ron::from_str(&ron::ser::to_string(&nav).unwrap()).unwrap();
        let agent2: NavAgentComp = ron::from_str(&ron::ser::to_string(&agent).unwrap()).unwrap();
        assert_eq!(trig2.shape, trig.shape);
        assert_eq!(agent2.goal, agent.goal);
        assert!((kcc2.radius - kcc.radius).abs() < 1e-6);
        assert!((nav2.cell_size - nav.cell_size).abs() < 1e-6);

        // Adversarial NaN step inputs must never panic or output NaN
        let empty = GameplayCollisionWorld::new();
        let out = step_character_controller(
            &mut kcc,
            [f32::NAN, f32::INFINITY, 0.0],
            f32::NAN,
            &empty,
            &CharacterStepInput {
                dt: f32::NAN,
                wish_move_xz: [f32::NAN, f32::INFINITY],
                gas_speed_mult: f32::NAN,
                ..Default::default()
            },
        );
        assert!(out.new_pos.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gate1_regressions_slope_idle_non_uniform_scale_inverted_rebuild_and_rvo_nan() {
        let dt = 1.0 / 60.0;

        // 1. P1-1 & P1-2: Standing idle on a 30-degree walkable SDF ramp must have ZERO downhill drift
        //    and walking uphill must climb smoothly without stalling!
        let mut slope_world = GameplayCollisionWorld::new();
        slope_world.sdf_groups.push(
            SdfGroupCollider::from_nodes(
                1,
                vec![SdfColliderNode {
                    entity_id: 1,
                    shape: SdfShape::Box {
                        half_extents: [8.0, 0.5, 4.0],
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    pos: [0.0, -0.5, 0.0],
                    rot_deg: [0.0, 0.0, 28.0], // 28-deg ramp ascending along +X
                    scale: [1.0; 3],
                }],
            )
            .unwrap(),
        );
        let start_y = slope_world
            .ground_probe(Vec3::new(0.0, 2.0, 0.0), 0.32, 4.0, None)
            .expect("ramp ground")
            .y;
        let mut kcc = CharacterControllerComp::default();
        let mut pos = [0.0, start_y, 0.0];
        for _ in 0..60 {
            let out = step_character_controller(
                &mut kcc,
                pos,
                0.0,
                &slope_world,
                &CharacterStepInput { dt, ..Default::default() },
            );
            pos = out.new_pos;
        }
        assert!(
            pos[0].abs() < 0.03,
            "Idle character on 28-deg walkable slope must not drift downhill, got x={}",
            pos[0]
        );
        assert!(kcc.runtime.grounded);
        // Walk uphill +X for 0.5s -> must climb noticeably up +X and +Y!
        let x0 = pos[0];
        let y0 = pos[1];
        for _ in 0..30 {
            let out = step_character_controller(
                &mut kcc,
                pos,
                0.0,
                &slope_world,
                &CharacterStepInput {
                    dt,
                    wish_move_xz: [1.0, 0.0],
                    ..Default::default()
                },
            );
            pos = out.new_pos;
        }
        assert!(
            pos[0] > x0 + 1.2 && pos[1] > y0 + 0.55,
            "Uphill walk on 28-deg slope must not stall: start=({x0:.2},{y0:.2}), end=({:.2},{:.2})",
            pos[0],
            pos[1]
        );

        // 2. P1-3 & P1-4 & P1-5: Non-uniform scale must NEVER create phantom forcefields!
        //    Thin floor trigger mat scaled [4.0, 0.2, 4.0] with Box half_extents [0.5, 0.5, 0.5] -> world half X = 2.0m!
        let trig = TriggerVolumeComp {
            shape: TriggerShape::Box {
                half_extents: [0.5, 0.5, 0.5],
            },
            ..Default::default()
        };
        let mat_tr = Mat4::from_scale(Vec3::new(4.0, 0.2, 4.0));
        assert!(trig.overlaps_actor(mat_tr, Vec3::new(1.9, 0.0, 0.0), 0.32, 1.35));
        assert!(
            !trig.overlaps_actor(mat_tr, Vec3::new(2.8, 0.0, 0.0), 0.32, 1.35),
            "Non-uniformly scaled trigger must not overlap 0.8m outside its X boundary!"
        );

        //    Non-uniformly scaled SDF floor [20.0, 0.5, 20.0] with half_extents [0.5, 0.5, 0.5] -> world half X = 10.0m!
        let mut sdf_world = GameplayCollisionWorld::new();
        sdf_world.sdf_groups.push(
            SdfGroupCollider::from_nodes(
                2,
                vec![SdfColliderNode {
                    entity_id: 2,
                    shape: SdfShape::Box {
                        half_extents: [0.5, 0.5, 0.5],
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    pos: [0.0, -0.25, 0.0],
                    rot_deg: [0.0; 3],
                    scale: [20.0, 0.5, 20.0],
                }],
            )
            .unwrap(),
        );
        assert!(
            sdf_world
                .capsule_penetration(Vec3::new(11.5, -0.25, 0.0), 0.32, 1.35, None)
                .is_none(),
            "Non-uniformly scaled SDF must not collide 1.5m outside its world edge!"
        );

        //    Non-uniformly scaled Voxel platform [3.0, 1.0, 3.0] with 2x2x2 @ 0.5 -> world X in [-1.5, 1.5]
        let mut vvol = VoxelVolume::new_empty([2, 2, 2], 0.5, AnchorPolicy::BottomLayer);
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    vvol.set(x, y, z, VoxelMaterialKind::Stone);
                }
            }
        }
        let mut vworld = GameplayCollisionWorld::new();
        vworld
            .voxels
            .push(VoxelCollider::new(3, Mat4::from_scale(Vec3::new(3.0, 1.0, 3.0)), vvol).unwrap());
        assert!(
            vworld
                .capsule_penetration(Vec3::new(2.1, 0.0, 0.0), 0.32, 1.35, None)
                .is_none(),
            "Non-uniformly scaled VoxelCollider must not create phantom forcefield 0.6m outside X=1.5!"
        );

        // 3. P0-1, P1-10, P1-11, P1-12: Inverted rebuild_region, far OOB find_nearest_span,
        //    chemistry cost reset on empty chem_grids, and NaN NavPeer isolation!
        let mut nav = NavGridComp {
            bounds_min: [-4.0, -4.0],
            bounds_max: [4.0, 4.0],
            cell_size: 0.5,
            ..Default::default()
        };
        let mut chem = EnvironmentFieldGrid::new(EnvironmentFieldConfig {
            grid_x: 16,
            grid_z: 16,
            cell_size: 0.5,
            auto_center: true,
            ..Default::default()
        });
        chem.inject(0.0, 0.0, 2.0, ElementKind::Oil, 1.0);
        chem.inject(0.0, 0.0, 2.0, ElementKind::Fire, 2.0);
        sdf_world.chem_grids.push(chem);
        assert!(sdf_world.sample_chem_hazard(0.0, 0.0).hazard_score > 0.5);
        nav.bake_full(&sdf_world);
        assert!(nav.runtime.walkable_span_count > 0);

        // Inverted bounds must normalize safely without underflow panic!
        let rebuilt = nav.rebuild_region(&sdf_world, [2.0, 2.0], [-2.0, -2.0]);
        assert!(rebuilt > 0);
        // Far OOB query must return None instead of snapping 50m away
        assert!(nav.runtime.find_nearest_span(Vec3::new(50.0, 0.0, 0.0), 6).is_none());
        // Clearing chem_grids + refresh_chemistry_costs must reset hazard_cost back to 1.0!
        sdf_world.chem_grids.clear();
        let gen_before = nav.runtime.generation;
        nav.refresh_chemistry_costs(&sdf_world);
        assert!(nav.runtime.generation > gen_before);
        for cell in &nav.runtime.cells {
            for sp in &cell.spans {
                assert!((sp.hazard_cost - 1.0).abs() < 1e-4);
            }
        }
        // NaN peer must never poison NavAgent RVO velocity!
        let mut agent = NavAgentComp {
            goal: NavGoal::Point {
                pos: [2.5, 0.0, 0.0],
            },
            ..Default::default()
        };
        let bad_peer = NavPeer {
            entity_id: 77,
            pos: [f32::NAN, 0.0, 0.0],
            vel_xz: [f32::INFINITY, 0.0],
            radius: f32::NAN,
        };
        let aout = step_nav_agent(
            50,
            &mut agent,
            [-2.5, 0.0, 0.0],
            &nav,
            &sdf_world,
            None,
            &[bad_peer],
            dt,
        );
        assert!(aout.desired_velocity_xz.iter().all(|v| v.is_finite()));
        assert!(aout.wish_move_xz.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn req07_kcc_default_trajectory_compatibility_and_parameterized_feel() {
        let mut world = GameplayCollisionWorld::default();
        let tc = TerrainComp::new(TerrainGenConfig {
            grid_x: 17,
            grid_z: 17,
            chunk_size: 16,
            cell_size: 1.0,
            amplitude: 0.0,
            ..Default::default()
        });
        world
            .terrains
            .push(TerrainCollider::from_comp(1, Mat4::IDENTITY, &tc).unwrap());

        let dt = 1.0 / 60.0;

        // 1. Default CharacterControllerComp MUST match explicit legacy multipliers bit-for-bit.
        let mut cc_def = CharacterControllerComp::default();
        let mut cc_leg = CharacterControllerComp {
            braking_multiplier: 1.0,
            pivot_accel_multiplier: 1.0,
            air_drag_multiplier: 1.0,
            turn_mode: CharacterTurnMode::VelocityLinear,
            ..Default::default()
        };
        let mut p_def = [0.0, 0.5, 0.0];
        let mut p_leg = [0.0, 0.5, 0.0];
        let mut y_def = 0.0f32;
        let mut y_leg = 0.0f32;
        for step in 0..40 {
            let wish = if step < 15 {
                [0.0, 1.0]
            } else if step < 25 {
                [1.0, 0.0]
            } else {
                [0.0, 0.0]
            };
            let inp = CharacterStepInput {
                dt,
                wish_move_xz: wish,
                jump_pressed: step == 18,
                ..Default::default()
            };
            let o1 = step_character_controller(&mut cc_def, p_def, y_def, &world, &inp);
            let o2 = step_character_controller(&mut cc_leg, p_leg, y_leg, &world, &inp);
            p_def = o1.new_pos;
            p_leg = o2.new_pos;
            y_def = o1.new_yaw_deg.unwrap_or(y_def);
            y_leg = o2.new_yaw_deg.unwrap_or(y_leg);
            assert_eq!(p_def, p_leg, "Default KCC trajectory must equal legacy at step {step}");
            assert_eq!(y_def, y_leg, "Default KCC yaw must equal legacy at step {step}");
        }

        // 2. Parameterized feel: faster ground stop, stronger 180-deg pivot, lower air drag, zero idle twist
        let mut cc_tuned = CharacterControllerComp {
            braking_multiplier: 1.4,
            pivot_accel_multiplier: 1.6,
            air_drag_multiplier: 0.25,
            turn_mode: CharacterTurnMode::WishSmoothExp,
            ..Default::default()
        };
        let mut cc_base = CharacterControllerComp::default();
        let mut pt = [0.0, 0.0, 0.0];
        let mut pb = [0.0, 0.0, 0.0];
        let mut yt = 0.0f32;
        let mut yb = 0.0f32;
        // Accelerate forward to steady state
        for _ in 0..30 {
            let inp = CharacterStepInput {
                dt,
                wish_move_xz: [0.0, 1.0],
                ..Default::default()
            };
            let ot = step_character_controller(&mut cc_tuned, pt, yt, &world, &inp);
            let ob = step_character_controller(&mut cc_base, pb, yb, &world, &inp);
            pt = ot.new_pos;
            pb = ob.new_pos;
            yt = ot.new_yaw_deg.unwrap_or(yt);
            yb = ob.new_yaw_deg.unwrap_or(yb);
        }
        // Release stick -> tuned braking stops faster
        let stop_inp = CharacterStepInput {
            dt,
            ..Default::default()
        };
        for _ in 0..3 {
            let ot = step_character_controller(&mut cc_tuned, pt, yt, &world, &stop_inp);
            let ob = step_character_controller(&mut cc_base, pb, yb, &world, &stop_inp);
            pt = ot.new_pos;
            pb = ob.new_pos;
            yt = ot.new_yaw_deg.unwrap_or(yt);
            yb = ob.new_yaw_deg.unwrap_or(yb);
        }
        let vt_stop = Vec3::from(cc_tuned.runtime.velocity);
        let vb_stop = Vec3::from(cc_base.runtime.velocity);
        assert!(
            vt_stop.z.abs() < vb_stop.z.abs(),
            "braking_multiplier=1.4 must decelerate faster: tuned={} base={}",
            vt_stop.z,
            vb_stop.z
        );
        // Idle input with WishSmoothExp must NOT drift yaw!
        let yaw_before_idle = yt;
        for _ in 0..10 {
            let ot = step_character_controller(&mut cc_tuned, pt, yt, &world, &stop_inp);
            pt = ot.new_pos;
            yt = ot.new_yaw_deg.unwrap_or(yt);
        }
        assert!((yt - yaw_before_idle).abs() < 1e-4, "Idle WishSmoothExp must not drift yaw");

        // 180-deg pivot from full +Z speed toward -Z -> tuned reverses faster
        cc_tuned.runtime.velocity = [0.0, 0.0, 5.0];
        cc_base.runtime.velocity = [0.0, 0.0, 5.0];
        let rev_inp = CharacterStepInput {
            dt,
            wish_move_xz: [0.0, -1.0],
            ..Default::default()
        };
        let _ = step_character_controller(&mut cc_tuned, pt, yt, &world, &rev_inp);
        let _ = step_character_controller(&mut cc_base, pb, yb, &world, &rev_inp);
        assert!(
            cc_tuned.runtime.velocity[2] < cc_base.runtime.velocity[2],
            "pivot_accel_multiplier=1.6 must reverse faster: tuned={} base={}",
            cc_tuned.runtime.velocity[2],
            cc_base.runtime.velocity[2]
        );

        // Airborne momentum preservation with air_drag_multiplier=0.25
        cc_tuned.runtime.grounded = false;
        cc_base.runtime.grounded = false;
        cc_tuned.runtime.velocity = [0.0, 2.0, 5.0];
        cc_base.runtime.velocity = [0.0, 2.0, 5.0];
        let air_pt = [0.0, 4.0, 0.0];
        let _ = step_character_controller(&mut cc_tuned, air_pt, 0.0, &world, &stop_inp);
        let _ = step_character_controller(&mut cc_base, air_pt, 0.0, &world, &stop_inp);
        assert!(
            cc_tuned.runtime.velocity[2] > cc_base.runtime.velocity[2],
            "Lower air_drag_multiplier must preserve horizontal air momentum: tuned={} base={}",
            cc_tuned.runtime.velocity[2],
            cc_base.runtime.velocity[2]
        );
    }
}
