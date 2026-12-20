//! Self-contained Viewport Level-Design Tool Rail & `Shift+WASD` Free-Fly Subsystem.
//!
//! Exposed to `shell.rs` via a single thin façade (`ViewportToolsPlugin`) so editor shell
//! integration stays minimal (~20 lines) and core engine crates remain untouched except for
//! read-only spatial queries in `engine-scene`.

pub mod fly_camera;
pub mod icons_local;
pub mod overlay;
pub mod placement;
pub mod rail_ui;

use crate::gizmos::GizmoSystem;
use egui::{Rect, Ui};
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_ecs::components::EntityId;
use engine_runtime::host::EngineHost;

pub use fly_camera::{
    FLY_SPEED_DEFAULT, FLY_SPEED_MAX, FLY_SPEED_MIN, FlyCameraInteraction, FlyCameraState,
    camera_fly_translate, camera_fps_look, interact_and_draw_fly_camera,
};
pub use placement::{LevelToolMode, LevelToolsState, SurfaceHit};
pub use rail_ui::RailFrameOut;

/// Unified frame output returned to `shell.rs` from `ViewportToolsPlugin::draw_and_interact`.
#[derive(Default)]
pub struct ViewportToolsFrameOut {
    pub consumed_pointer: bool,
    pub consumed_click: bool,
    pub consumed_rmb_look: bool,
    pub consumed_scroll: bool,
    pub active_fly: bool,
    pub request_select_gizmo_tab: bool,
    pub suppress_spawn_auto_select: bool,
    pub status_message: Option<String>,
}

/// Single façade owned by `EditorShell` combining the floating level-design tool rail
/// and the `Shift+WASD` free-fly preview camera.
#[derive(Clone, Debug, Default)]
pub struct ViewportToolsPlugin {
    pub level_tools: LevelToolsState,
    pub fly_cam: FlyCameraState,
}

impl ViewportToolsPlugin {
    pub fn is_modal_active(&self) -> bool {
        self.level_tools.is_modal_active()
    }

    pub fn cancel_modal(&mut self) {
        self.level_tools.cancel_mode();
    }

    /// Consume `Esc` if a viewport placement modal is active. Returns `true` if consumed.
    pub fn handle_escape(&mut self) -> bool {
        if self.level_tools.is_modal_active() {
            self.level_tools.cancel_mode();
            true
        } else {
            false
        }
    }

    /// Reset transient placement modals and fly velocity (called on scene load, Play entry,
    /// or switching into another viewport brush tab).
    pub fn reset_transient(&mut self) {
        self.level_tools.cancel_mode();
        self.fly_cam.reset_motion();
    }

    /// Draw the floating level-design rail, process placement hotkeys / `RayPlace` / `RayStamp`,
    /// and update `Shift+WASD` free-fly camera navigation.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_and_interact(
        &mut self,
        ui: &mut Ui,
        viewport_rect: Rect,
        viewport_resp: &egui::Response,
        eff_cam: &OrbitCamera,
        virt_size: (u32, u32),
        host: &mut EngineHost,
        selected_entity: Option<EntityId>,
        previewing_game_cam: bool,
        gizmos: &mut GizmoSystem,
        commands_out: &mut Vec<(EngineCommand, Option<String>)>,
    ) -> ViewportToolsFrameOut {
        let mut out = ViewportToolsFrameOut::default();
        let is_playing = host.mode.is_playing();

        if !previewing_game_cam && !is_playing {
            let rail = rail_ui::draw_and_interact_level_rail(
                ui,
                viewport_rect,
                viewport_resp,
                eff_cam,
                virt_size,
                host,
                selected_entity,
                gizmos,
                &mut self.level_tools,
                commands_out,
            );
            out.consumed_pointer = rail.consumed_pointer;
            out.consumed_click = rail.consumed_click;
            out.request_select_gizmo_tab = rail.request_select_gizmo_tab;
            out.suppress_spawn_auto_select = rail.suppress_spawn_auto_select;
            out.status_message = rail.status_message;
        } else {
            self.level_tools.cancel_mode();
        }

        let fly = interact_and_draw_fly_camera(
            ui,
            viewport_rect,
            viewport_resp,
            &mut host.state.camera,
            &mut self.fly_cam,
            !is_playing && !previewing_game_cam,
        );
        out.consumed_rmb_look = fly.consumed_rmb_look;
        out.consumed_scroll = fly.consumed_scroll;
        out.active_fly = fly.active_fly;

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::viewport_tools::placement::{
        build_surface_aligned_quat, clone_entity_to_hit, drop_entity_to_floor,
        level_entity_rotation, normalize_deg, reset_entity_scale, rot_deg_from_quat,
        rotate_entity_yaw, safe_rotation_from_mat4, scale_entity_factor, snap_val,
        world_to_local_transform,
    };
    use engine_assets::asset_server::AssetServer;
    use engine_command::bus::{CommandBus, EngineState};
    use engine_command::command::CommandSource;
    use engine_ecs::components::Transform;
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::spatial::compute_entity_subtree_world_aabb;
    use engine_splat::ProceduralSdfComp;
    use engine_splat::sdf::SdfShape;
    use glam::{EulerRot, Mat4, Quat, Vec3};

    fn make_box_bp(name: &str, pos: [f32; 3], half: [f32; 3], parent: Option<EntityId>) -> EntityBlueprint {
        EntityBlueprint {
            name: name.into(),
            parent,
            transform: Transform {
                pos,
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box { half_extents: half },
                ..Default::default()
            },
        )
    }

    #[test]
    fn surface_normal_alignment_maps_up_axis_to_slope_normal() {
        let slope_n = Vec3::new(0.35, 0.90, -0.25).normalize();
        let q = build_surface_aligned_quat(slope_n, 60.0, true, 0.0, 0.0);
        let aligned_up = q * Vec3::Y;
        assert!(
            (aligned_up - slope_n).length() < 1e-4,
            "Expected aligned up {aligned_up:?} to match slope normal {slope_n:?}"
        );
        let deg = rot_deg_from_quat(q);
        let q_rt = Quat::from_euler(
            EulerRot::YXZ,
            deg[1].to_radians(),
            deg[0].to_radians(),
            deg[2].to_radians(),
        );
        let up_rt = q_rt * Vec3::Y;
        assert!(
            (up_rt - slope_n).length() < 1e-3,
            "Euler round-trip up {up_rt:?} drifted from {slope_n:?}"
        );
    }

    #[test]
    fn normalize_deg_snap_and_degenerate_parent_mat_are_safe() {
        assert!((normalize_deg(225.0) - (-135.0)).abs() < 1e-4);
        assert!((normalize_deg(-180.0) - 180.0).abs() < 1e-4);
        assert!((snap_val(1.37, 0.25) - 1.25).abs() < 1e-5);
        assert!((snap_val(1.38, 0.25) - 1.50).abs() < 1e-5);

        // Zero / mirrored / sheared parent matrices must never panic
        assert_eq!(safe_rotation_from_mat4(Mat4::ZERO), Quat::IDENTITY);
        let mirrored = Mat4::from_scale(Vec3::new(-1.0, 2.0, 1.0));
        let q = safe_rotation_from_mat4(mirrored);
        assert!(q.is_finite());
        let tf = world_to_local_transform(Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY, [1.0; 3], mirrored);
        assert!(Vec3::from(tf.pos).is_finite());
        let tf_zero = world_to_local_transform(Vec3::new(1.0, 2.0, 3.0), Quat::IDENTITY, [1.0; 3], Mat4::ZERO);
        assert_eq!(tf_zero.pos, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn ground_anchored_scale_preserves_world_bottom_for_root_and_rotated_child() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();

        // Parent rotated 90° around X and scaled 2x so parent local +Y != world +Y
        let parent = world.spawn_blueprint(EntityBlueprint {
            name: "RotatedParent".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                rot_deg: [90.0, 0.0, 0.0],
                scale: [2.0, 2.0, 2.0],
            },
            ..Default::default()
        });
        let child = world.spawn_blueprint(make_box_bp("ChildProp", [0.0, 0.0, -1.0], [0.5, 0.5, 0.5], Some(parent)));
        world.rebuild_children_and_transforms();

        let (bmin_before, _) =
            compute_entity_subtree_world_aabb(&world, &mut assets, child, 0.1).unwrap();

        let mut cmds = Vec::new();
        scale_entity_factor(&world, &mut assets, child, 1.5, true, &mut cmds);
        assert_eq!(cmds.len(), 1);
        let EngineCommand::PatchEntity { id, patch } = cmds.pop().unwrap().0 else {
            panic!("expected PatchEntity");
        };
        world.patch_entity(id, patch).unwrap();
        world.rebuild_children_and_transforms();

        let (bmin_after, _) =
            compute_entity_subtree_world_aabb(&world, &mut assets, child, 0.1).unwrap();
        assert!(
            (bmin_after.y - bmin_before.y).abs() < 0.02,
            "World bottom must stay pinned under rotated/scaled parent: before={}, after={}",
            bmin_before.y,
            bmin_after.y
        );

        // Reset scale with keep_bottom must also preserve world bottom
        reset_entity_scale(&world, &mut assets, child, true, &mut cmds);
        let EngineCommand::PatchEntity { id, patch } = cmds.pop().unwrap().0 else {
            panic!("expected PatchEntity");
        };
        world.patch_entity(id, patch).unwrap();
        world.rebuild_children_and_transforms();
        let (bmin_reset, _) =
            compute_entity_subtree_world_aabb(&world, &mut assets, child, 0.1).unwrap();
        assert!(
            (bmin_reset.y - bmin_before.y).abs() < 0.02,
            "Reset scale must keep world bottom pinned: before={}, reset={}",
            bmin_before.y,
            bmin_reset.y
        );
    }

    #[test]
    fn command_bus_undo_redo_and_failed_command_rollback_stay_consistent() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut state = EngineState::from_world(GameWorld::new(SceneMeta::default()));
        let mut bus = CommandBus::new();

        let _floor = state
            .world
            .spawn_blueprint(make_box_bp("Floor", [0.0, -0.5, 0.0], [10.0, 0.5, 10.0], None));
        let prop = state
            .world
            .spawn_blueprint(make_box_bp("Crate", [0.0, 4.0, 0.0], [0.5, 0.5, 0.5], None));
        state.world.rebuild_children_and_transforms();

        let orig_tf = *state
            .world
            .ecs
            .get::<&Transform>(state.world.hecs_entity(prop).unwrap())
            .unwrap();

        // 1. Drop to floor (`End`) via CommandBus
        let lt = LevelToolsState::default();
        let mut cmds = Vec::new();
        drop_entity_to_floor(&state.world, &mut state.assets, prop, &lt, &mut cmds);
        for (cmd, ck) in cmds.drain(..) {
            bus.execute(&mut state, CommandSource::Ui, cmd, ck.as_deref())
                .expect("drop command succeeds");
        }
        let dropped_tf = *state
            .world
            .ecs
            .get::<&Transform>(state.world.hecs_entity(prop).unwrap())
            .unwrap();
        assert!(
            (dropped_tf.pos[1] - 0.5).abs() < 0.05,
            "Box half-height 0.5 dropped onto Y=0 floor should rest at Y=0.5, got {}",
            dropped_tf.pos[1]
        );

        // 2. Yaw rotate + level upright via CommandBus
        rotate_entity_yaw(&state.world, prop, 45.0, &mut cmds);
        for (cmd, ck) in cmds.drain(..) {
            bus.execute(&mut state, CommandSource::Ui, cmd, ck.as_deref())
                .expect("rotate command succeeds");
        }
        let rot_tf = *state
            .world
            .ecs
            .get::<&Transform>(state.world.hecs_entity(prop).unwrap())
            .unwrap();
        assert!((rot_tf.rot_deg[1] - 45.0).abs() < 1e-3);

        // 3. Failed command targeting nonexistent entity must not corrupt Undo history
        let invalid_res = bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: EntityId(999_999),
                patch: Default::default(),
            },
            None,
        );
        assert!(invalid_res.is_err());

        // 4. Undo twice restores original pre-drop Transform exactly; Redo restores dropped+rotated state
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        let after_undo1 = *state
            .world
            .ecs
            .get::<&Transform>(state.world.hecs_entity(prop).unwrap())
            .unwrap();
        assert!((after_undo1.rot_deg[1] - 0.0).abs() < 1e-3);
        assert!((after_undo1.pos[1] - dropped_tf.pos[1]).abs() < 1e-3);

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        let after_undo2 = *state
            .world
            .ecs
            .get::<&Transform>(state.world.hecs_entity(prop).unwrap())
            .unwrap();
        assert!((after_undo2.pos[1] - orig_tf.pos[1]).abs() < 1e-4);

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Redo { steps: 2 }, None)
            .unwrap();
        let after_redo = *state
            .world
            .ecs
            .get::<&Transform>(state.world.hecs_entity(prop).unwrap())
            .unwrap();
        assert!((after_redo.rot_deg[1] - 45.0).abs() < 1e-3);
        assert!((after_redo.pos[1] - dropped_tf.pos[1]).abs() < 1e-3);

        // 5. Level upright with reset_yaw
        level_entity_rotation(&state.world, prop, true, &mut cmds);
        for (cmd, ck) in cmds.drain(..) {
            bus.execute(&mut state, CommandSource::Ui, cmd, ck.as_deref())
                .unwrap();
        }
        let leveled_tf = *state
            .world
            .ecs
            .get::<&Transform>(state.world.hecs_entity(prop).unwrap())
            .unwrap();
        assert_eq!(leveled_tf.rot_deg, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn ray_stamp_locked_source_avoids_copy_copy_and_compounding_scale() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();
        let rock = world.spawn_blueprint(make_box_bp("Rock", [0.0, 0.5, 0.0], [0.5, 0.5, 0.5], None));
        world.rebuild_children_and_transforms();

        let mut st = LevelToolsState::default();
        st.enter_ray_stamp(Some(rock));
        assert_eq!(st.stamp_source_entity, Some(rock));

        let hit = SurfaceHit {
            pos: Vec3::new(2.0, 0.0, 0.0),
            normal: Vec3::Y,
            distance: 5.0,
            hit_entity: None,
            is_ground_fallback: true,
        };
        let mut cmds = Vec::new();
        for expected_idx in 1..=3u32 {
            let src = st.stamp_source_entity.unwrap();
            let serial = st.next_stamp_serial();
            clone_entity_to_hit(&world, &mut assets, src, hit, &mut st, None, true, Some(serial), &mut cmds);
            let EngineCommand::SpawnEntity { blueprint } = cmds.pop().unwrap().0 else {
                panic!("expected SpawnEntity");
            };
            assert_eq!(blueprint.name, format!("Rock_{expected_idx:02}"));
            // Scale jitter must remain bounded around the original Rock scale (1.0 ± 15%), never compounding
            assert!(
                (0.84..=1.16).contains(&blueprint.transform.scale[0]),
                "Stamp scale drifted outside ±15% of original source: {:?}",
                blueprint.transform.scale
            );
        }
    }

    #[test]
    fn fly_camera_and_plugin_lifecycle_behave_smoothly() {
        let mut plugin = ViewportToolsPlugin::default();
        plugin.level_tools.enter_ray_place();
        assert!(plugin.is_modal_active());
        assert!(plugin.handle_escape());
        assert!(!plugin.is_modal_active());
        assert!(!plugin.handle_escape());

        let fly = &mut plugin.fly_cam;
        assert!((fly.speed - FLY_SPEED_DEFAULT).abs() < 1e-4);

        let before = fly.speed;
        fly.adjust_speed_by_scroll(64.0);
        assert!(fly.speed > before, "scrolling up must increase fly speed");

        for _ in 0..40 {
            fly.adjust_speed_by_scroll(128.0);
        }
        assert!((fly.speed - FLY_SPEED_MAX).abs() < 1e-4);

        for _ in 0..80 {
            fly.adjust_speed_by_scroll(-128.0);
        }
        assert!((fly.speed - FLY_SPEED_MIN).abs() < 1e-4);

        fly.speed = 10.0;
        let mut cam = OrbitCamera::new_isometric();
        cam.set_perspective_preset();
        let eye0 = cam.eye_position();
        camera_fps_look(&mut cam, 20.0, -10.0);
        assert!(
            (cam.eye_position() - eye0).length() < 1e-4,
            "fps_look must pivot in place around eye position"
        );

        let eye1 = cam.eye_position();
        let (fwd, _, _) = cam.basis();
        for _ in 0..15 {
            assert!(fly.step_kinematics(&mut cam, Vec3::new(0.0, 0.0, 1.0), 0.016));
        }
        let disp = cam.eye_position() - eye1;
        assert!(
            disp.dot(fwd) > 0.5,
            "holding W must fly forward along camera forward vector; disp={disp:?}"
        );

        plugin.reset_transient();
        assert_eq!(plugin.fly_cam.velocity, Vec3::ZERO);
        assert!(!plugin.is_modal_active());
    }
}
