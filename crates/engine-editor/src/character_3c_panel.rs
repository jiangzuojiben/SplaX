//! Dockable Character 3C Workbench (`EditorTab::Character3CTool`).
//!
//! Pure L4 `engine-editor` implementation with zero modifications to L0–L3 engine crates
//! and zero coupling to `engine-element` or `engine-physics`:
//! - Editor-side live 3C telemetry (`Character3CTelemetryTracker`) sampling `host.play_world`
//!   for jump height, horizontal jump span, airtime, and peak horizontal speed.
//! - Real-time Locomotion, dual-parameter Jump & Level Metrics (`Target Jump Height H` +
//!   `Target Time to Apex T_apex` -> `gravity` & `jump_speed`), Camera & SpringArm tuning,
//!   and shared project bookmarks from `res://data/character_3c_presets.ron`.
//! - Safe Play-mode rollback by default (`persist_to_edit = false`): Play tweaks mutate only
//!   `play_world` unless `Save to Scene` is enabled or `Apply to Edit` is clicked, which commits
//!   through `CommandBus` (`EngineCommand::PatchEntity`) with full Undo/Redo support.

use crate::i18n::{t, tf};
use crate::project_3c_config::{
    CameraPresetDef, LocomotionPresetDef, PROJECT_3C_CONFIG_URI, Project3CConfig,
    Project3CConfigStore,
};
use crate::theme;
use egui::{Color32, RichText, Slider, Vec2};
use engine_cinematics::{CameraAimMode, CameraBodyMode, VirtualCameraComp};
use engine_command::command::{EngineCommand, SimControl};
use engine_ecs::components::{EntityId, Name, Transform};
use engine_ecs::world::EntityPatch;
use engine_gameplay::{CharacterControlMode, CharacterControllerComp};
use engine_input::PlayerInputComp;
use engine_runtime::host::EngineHost;
use std::collections::{HashMap, HashSet};

/// Minimum / maximum bounds for the designer-facing jump inverse solver sliders.
pub const TARGET_JUMP_HEIGHT_MIN: f32 = 0.25;
pub const TARGET_JUMP_HEIGHT_MAX: f32 = 6.0;
pub const TARGET_APEX_TIME_MIN: f32 = 0.15;
pub const TARGET_APEX_TIME_MAX: f32 = 1.20;

/// Solve `(gravity, jump_speed)` from `(target_height, target_apex_time)` using standard
/// constant-acceleration jump kinematics:
/// - `gravity = 2 * H / T_apex^2`
/// - `jump_speed = 2 * H / T_apex`
///
/// Results are clamped to `CharacterControllerComp::sanitize()` bounds (`gravity in [1.0, 120.0]`,
/// `jump_speed in [0.0, 40.0]`) so `H` and `T_apex` stay well-behaved across extreme inputs.
pub fn solve_jump_kinematics(target_height: f32, target_apex_time: f32) -> (f32, f32) {
    let h = if target_height.is_finite() {
        target_height.clamp(TARGET_JUMP_HEIGHT_MIN, TARGET_JUMP_HEIGHT_MAX)
    } else {
        1.4
    };
    let t = if target_apex_time.is_finite() {
        target_apex_time.clamp(TARGET_APEX_TIME_MIN, TARGET_APEX_TIME_MAX)
    } else {
        0.36
    };
    let g = (2.0 * h / (t * t)).clamp(1.0, 120.0);
    let v0 = (2.0 * h / t).clamp(0.0, 40.0);
    (g, v0)
}

/// Measured runtime telemetry for one character entity tracked by the editor during Play mode.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CharacterTelemetryReadout {
    pub last_jump_height: f32,
    pub last_jump_distance: f32,
    pub last_air_time: f32,
    pub peak_horizontal_speed: f32,
    pub air_tracking_active: bool,
}

#[derive(Clone, Debug, Default)]
struct EntityTelemetryState {
    initialized: bool,
    last_step_count: u64,
    prev_pos: [f32; 3],
    prev_vy: f32,
    prev_grounded: bool,
    air_tracking_active: bool,
    air_start_pos: [f32; 3],
    air_peak_y: f32,
    cur_air_time: f32,
    last_jump_height: f32,
    last_jump_distance: f32,
    last_air_time: f32,
    peak_horizontal_speed: f32,
}

impl EntityTelemetryState {
    fn readout(&self) -> CharacterTelemetryReadout {
        CharacterTelemetryReadout {
            last_jump_height: self.last_jump_height,
            last_jump_distance: self.last_jump_distance,
            last_air_time: self.last_air_time,
            peak_horizontal_speed: self.peak_horizontal_speed,
            air_tracking_active: self.air_tracking_active,
        }
    }

    fn reset_metrics(&mut self, reinit_pose: bool) {
        self.air_tracking_active = false;
        self.air_start_pos = [0.0; 3];
        self.air_peak_y = 0.0;
        self.cur_air_time = 0.0;
        self.last_jump_height = 0.0;
        self.last_jump_distance = 0.0;
        self.last_air_time = 0.0;
        self.peak_horizontal_speed = 0.0;
        if reinit_pose {
            self.initialized = false;
        }
    }
}

/// Pure editor-side 3C telemetry tracker sampling `host.play_world` without modifying L0–L3 crates.
#[derive(Clone, Debug, Default)]
pub struct Character3CTelemetryTracker {
    was_playing: bool,
    entries: HashMap<EntityId, EntityTelemetryState>,
}

impl Character3CTelemetryTracker {
    /// Sample all characters from `host.play_world` once per editor frame.
    /// Automatically clears all transient metrics when Play stops or the world resets.
    pub fn sample_from_host(&mut self, host: &EngineHost, frame_dt_sec: f32) {
        if !host.mode.is_playing() {
            if self.was_playing || !self.entries.is_empty() {
                self.clear();
            }
            self.was_playing = false;
            return;
        }
        let Some(ref pw) = host.play_world else {
            self.clear();
            self.was_playing = false;
            return;
        };
        self.was_playing = true;

        let mut seen = HashSet::new();
        for (_, (&id, tr, cc)) in pw
            .ecs
            .query::<(&EntityId, &Transform, &CharacterControllerComp)>()
            .iter()
        {
            seen.insert(id);
            self.record_sample(
                id,
                tr.pos,
                cc.runtime.velocity,
                cc.runtime.grounded,
                cc.runtime.step_count,
                frame_dt_sec,
            );
        }
        self.entries.retain(|id, _| seen.contains(id));
    }

    /// Record one sample for `id`. Exposed for deterministic headless unit tests.
    pub fn record_sample(
        &mut self,
        id: EntityId,
        pos: [f32; 3],
        vel: [f32; 3],
        grounded: bool,
        step_count: u64,
        frame_dt_sec: f32,
    ) {
        if !pos.iter().all(|v| v.is_finite()) || !vel.iter().all(|v| v.is_finite()) {
            return;
        }
        let horiz_speed = vel[0].hypot(vel[2]);
        let st = self.entries.entry(id).or_default();

        if !st.initialized || step_count < st.last_step_count {
            st.reset_metrics(false);
            st.initialized = true;
            st.last_step_count = step_count;
            st.prev_pos = pos;
            st.prev_vy = vel[1];
            st.prev_grounded = grounded;
            st.peak_horizontal_speed = horiz_speed;
            return;
        }

        // Simulation paused or duplicate UI pass within the same KCC step: never inflate airtime.
        if step_count == st.last_step_count {
            return;
        }

        let step_delta = (step_count - st.last_step_count) as f32;
        let eff_dt = if frame_dt_sec.is_finite() && frame_dt_sec > 0.0 {
            frame_dt_sec.clamp(1e-4, 0.25)
        } else {
            (step_delta / 60.0).clamp(1e-4, 0.25)
        };

        // Guard against external teleports (Luau `ctx.char.teleport`, CLI, or bookmark jumps)
        // producing bogus horizontal span or jump height spikes.
        let dx = pos[0] - st.prev_pos[0];
        let dy = pos[1] - st.prev_pos[1];
        let dz = pos[2] - st.prev_pos[2];
        let horiz_disp = dx.hypot(dz);
        let max_plausible_horiz = horiz_speed.max(40.0) * eff_dt + 3.0;
        let max_plausible_vert = vel[1].abs().max(45.0) * eff_dt + 3.0;
        if horiz_disp > max_plausible_horiz || dy.abs() > max_plausible_vert {
            st.air_tracking_active = false;
            st.cur_air_time = 0.0;
            st.prev_pos = pos;
            st.prev_vy = vel[1];
            st.prev_grounded = grounded;
            st.last_step_count = step_count;
            return;
        }

        st.peak_horizontal_speed = st.peak_horizontal_speed.max(horiz_speed);

        // Detect an active jump takeoff (ground jump or coyote-time jump while airborne).
        // Pure walk-off ledges have `vel[1] <= 0.0` and intentionally do NOT overwrite `last_jump_*`.
        let takeoff_detected =
            !grounded && vel[1] > 0.25 && (st.prev_grounded || vel[1] > st.prev_vy + 1.5);

        if takeoff_detected {
            st.air_tracking_active = true;
            st.air_start_pos = st.prev_pos;
            st.air_peak_y = pos[1].max(st.prev_pos[1]);
            st.cur_air_time = eff_dt;
            st.last_jump_height = (st.air_peak_y - st.air_start_pos[1]).max(0.0);
            st.last_jump_distance =
                (pos[0] - st.air_start_pos[0]).hypot(pos[2] - st.air_start_pos[2]);
            st.last_air_time = st.cur_air_time;
        } else if st.air_tracking_active {
            st.air_peak_y = st.air_peak_y.max(pos[1]);
            st.cur_air_time += eff_dt;
            st.last_jump_height = (st.air_peak_y - st.air_start_pos[1]).max(0.0);
            st.last_jump_distance =
                (pos[0] - st.air_start_pos[0]).hypot(pos[2] - st.air_start_pos[2]);
            st.last_air_time = st.cur_air_time;
            if grounded {
                st.air_tracking_active = false;
            }
        }

        st.prev_pos = pos;
        st.prev_vy = vel[1];
        st.prev_grounded = grounded;
        st.last_step_count = step_count;
    }

    pub fn readout(&self, id: EntityId) -> CharacterTelemetryReadout {
        self.entries
            .get(&id)
            .map(EntityTelemetryState::readout)
            .unwrap_or_default()
    }

    pub fn reset_entity_metrics(&mut self, id: EntityId, reinit_pose: bool) {
        if let Some(st) = self.entries.get_mut(&id) {
            st.reset_metrics(reinit_pose);
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Character3CSubTab {
    #[default]
    Locomotion,
    JumpMetrics,
    Camera,
    Bookmarks,
}

/// Persistent UI state for Studio's Character 3C Workbench panel.
#[derive(Clone, Debug, Default)]
pub struct Character3CPanelState {
    pub sub_tab: Character3CSubTab,
    pub pinned_character: Option<EntityId>,
    /// Default `false`: Play-mode tweaks affect only `play_world` and roll back cleanly on Stop.
    /// When enabled, tweaks also persist to Edit world (`state.world`) via `CommandBus`.
    pub persist_to_edit: bool,
    pub telemetry: Character3CTelemetryTracker,
}

impl Character3CPanelState {
    pub fn reset_for_scene_change(&mut self) {
        self.pinned_character = None;
        self.telemetry.clear();
    }
}

/// Deferred actions emitted by `draw_character_3c_panel` and executed by `EditorShell`.
#[derive(Clone, Debug, Default)]
pub struct Character3CActions {
    pub patch_cc: Option<(EntityId, CharacterControllerComp, bool)>,
    pub patch_vcam: Option<(EntityId, VirtualCameraComp, bool)>,
    /// Explicit one-click Play -> Edit sync (committed through `CommandBus` with Undo/Redo).
    pub apply_to_edit: Option<(EntityId, CharacterControllerComp, Option<(EntityId, VirtualCameraComp)>)>,
    pub reset_metrics: Option<EntityId>,
    pub teleport: Option<(EntityId, [f32; 3])>,
    pub select_entity: Option<EntityId>,
    pub start_play: bool,
    pub reload_config: bool,
}

// ── Pure L4 World Inspection & Live-Patch Helpers (zero L0–L3 changes) ────────

/// List all entities in the active world that carry a `CharacterControllerComp` (sorted by ID).
pub fn list_character_entities(host: &EngineHost) -> Vec<(EntityId, String)> {
    let world = host.active_world();
    let mut out: Vec<(EntityId, String)> = world
        .ecs
        .query::<(&EntityId, &Name, &CharacterControllerComp)>()
        .iter()
        .map(|(_, (&id, name, _))| (id, name.0.clone()))
        .collect();
    out.sort_by_key(|(id, _)| id.0);
    out
}

/// Resolve the active target character entity:
/// prefers `preferred` if it carries `CharacterControllerComp`, else first character with
/// `PlayerInputComp`, else first character entity by ID.
pub fn resolve_active_character_entity(
    host: &EngineHost,
    preferred: Option<EntityId>,
) -> Option<EntityId> {
    let world = host.active_world();
    if let Some(pid) = preferred {
        if let Some(e) = world.hecs_entity(pid) {
            if world.ecs.get::<&CharacterControllerComp>(e).is_ok() {
                return Some(pid);
            }
        }
    }
    let mut chars: Vec<(EntityId, bool)> = world
        .ecs
        .query::<(&EntityId, &CharacterControllerComp)>()
        .iter()
        .map(|(e, (&id, _))| {
            let has_input = world.ecs.get::<&PlayerInputComp>(e).is_ok();
            (id, has_input)
        })
        .collect();
    chars.sort_by_key(|(id, _)| id.0);
    chars
        .iter()
        .find(|(_, has_input)| *has_input)
        .or_else(|| chars.first())
        .map(|(id, _)| *id)
}

/// Clone a character's `CharacterControllerComp` from the active world (Play or Edit).
pub fn read_character_controller(
    host: &EngineHost,
    id: EntityId,
) -> Option<CharacterControllerComp> {
    let world = host.active_world();
    let e = world.hecs_entity(id)?;
    Some((*world.ecs.get::<&CharacterControllerComp>(e).ok()?).clone())
}

/// Return `(current_pos, current_yaw_deg, edit_spawn_pos)` for `id`.
pub fn read_character_pos_yaw_spawn(
    host: &EngineHost,
    id: EntityId,
) -> Option<([f32; 3], f32, [f32; 3])> {
    let world = host.active_world();
    let e = world.hecs_entity(id)?;
    let tr = *world.ecs.get::<&Transform>(e).ok()?;
    let edit_pos = host
        .state
        .world
        .hecs_entity(id)
        .and_then(|ee| host.state.world.ecs.get::<&Transform>(ee).ok().map(|t| t.pos))
        .unwrap_or(tr.pos);
    Some((tr.pos, tr.rot_deg[1], edit_pos))
}

/// Find the highest-priority `VirtualCameraComp` targeting `character_id`, falling back to the
/// currently active virtual camera in `CameraBrainRuntime` or the highest-priority enabled vcam.
pub fn find_virtual_camera_for_character(
    host: &EngineHost,
    character_id: EntityId,
) -> Option<(EntityId, String, VirtualCameraComp)> {
    let world = host.active_world();
    let mut targeted: Option<(i32, EntityId, String, VirtualCameraComp)> = None;
    let mut best_any: Option<(i32, EntityId, String, VirtualCameraComp)> = None;

    for (_, (&id, name, vc)) in world
        .ecs
        .query::<(&EntityId, &Name, &VirtualCameraComp)>()
        .iter()
    {
        let body_matches = matches!(
            vc.body,
            CameraBodyMode::FollowTarget { target_entity, .. } if target_entity == character_id.0
        );
        let aim_matches = matches!(
            vc.aim,
            CameraAimMode::LookAtTarget { target_entity, .. } if target_entity == character_id.0
        );
        if body_matches || aim_matches {
            let better = match &targeted {
                None => true,
                Some((bp, bid, _, _)) => vc.priority > *bp || (vc.priority == *bp && id.0 < bid.0),
            };
            if better {
                targeted = Some((vc.priority, id, name.0.clone(), vc.clone()));
            }
        }
        if vc.enabled {
            let better = match &best_any {
                None => true,
                Some((bp, bid, _, _)) => vc.priority > *bp || (vc.priority == *bp && id.0 < bid.0),
            };
            if better {
                best_any = Some((vc.priority, id, name.0.clone(), vc.clone()));
            }
        }
    }

    if let Some((_, id, name, vc)) = targeted {
        return Some((id, name, vc));
    }

    if let Some(active_raw) = host.camera_brain.active_vcam {
        let active_id = EntityId(active_raw);
        if let Some(e) = world.hecs_entity(active_id) {
            if let Ok(vc) = world.ecs.get::<&VirtualCameraComp>(e) {
                let name = world
                    .entity_summary(active_id)
                    .map(|s| s.name)
                    .unwrap_or_else(|| format!("Camera #{}", active_id.0));
                return Some((active_id, name, (*vc).clone()));
            }
        }
    }

    best_any.map(|(_, id, name, vc)| (id, name, vc))
}

/// Apply live `CharacterControllerComp` edits inside `play_world` while preserving runtime motion.
pub fn patch_play_world_character(
    host: &mut EngineHost,
    id: EntityId,
    mut cc: CharacterControllerComp,
) {
    cc.sanitize();
    if let Some(ref mut pw) = host.play_world {
        if let Some(e) = pw.hecs_entity(id) {
            if let Ok(mut comp) = pw.ecs.get::<&mut CharacterControllerComp>(e) {
                let preserved_runtime = comp.runtime.clone();
                *comp = cc;
                comp.runtime = preserved_runtime;
            }
        }
    }
}

/// Apply live `VirtualCameraComp` edits inside `play_world`.
pub fn patch_play_world_vcam(
    host: &mut EngineHost,
    cam_id: EntityId,
    mut vc: VirtualCameraComp,
) {
    vc.sanitize();
    if let Some(ref mut pw) = host.play_world {
        if let Some(e) = pw.hecs_entity(cam_id) {
            if let Ok(mut comp) = pw.ecs.get::<&mut VirtualCameraComp>(e) {
                *comp = vc;
            }
        }
    }
}

/// Build an Undoable `EngineCommand::PatchEntity` for `CharacterControllerComp`.
pub fn build_patch_cc_command(id: EntityId, mut cc: CharacterControllerComp) -> EngineCommand {
    cc.sanitize();
    cc.reset_runtime();
    EngineCommand::PatchEntity {
        id,
        patch: EntityPatch::default().with_set("character_controller", &cc),
    }
}

/// Build an Undoable `EngineCommand::PatchEntity` for `VirtualCameraComp`.
pub fn build_patch_vcam_command(cam_id: EntityId, mut vc: VirtualCameraComp) -> EngineCommand {
    vc.sanitize();
    EngineCommand::PatchEntity {
        id: cam_id,
        patch: EntityPatch::default().with_set("virtual_camera", &vc),
    }
}

/// Dispatch all deferred `Character3CActions` from `EditorShell::apply_output` using only
/// existing L4-accessible `EngineHost` surfaces (`play_world` + `CommandBus`).
pub fn dispatch_character_3c_actions(
    actions: Character3CActions,
    host: &mut EngineHost,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    state: &mut Character3CPanelState,
    config_store: &mut Project3CConfigStore,
    selected_entity: &mut Option<EntityId>,
) {
    if actions.reload_config {
        config_store.reload(host);
    }
    if let Some(sel_id) = actions.select_entity {
        *selected_entity = Some(sel_id);
    }
    if actions.start_play && !host.mode.is_playing() {
        let _ = host.execute_command(
            device,
            queue,
            engine_command::command::CommandSource::Ui,
            EngineCommand::SetSimControl {
                control: SimControl::Play,
            },
            None,
        );
    }
    if let Some((cid, cc, persist)) = actions.patch_cc {
        if host.mode.is_playing() {
            patch_play_world_character(host, cid, cc.clone());
        }
        if (!host.mode.is_playing() || persist) && host.state.world.hecs_entity(cid).is_some() {
            let coalesce = format!("char_3c_cc_{}", cid.0);
            let _ = host.execute_command(
                device,
                queue,
                engine_command::command::CommandSource::Ui,
                build_patch_cc_command(cid, cc),
                Some(&coalesce),
            );
        }
    }
    if let Some((cam_id, vc, persist)) = actions.patch_vcam {
        if host.mode.is_playing() {
            patch_play_world_vcam(host, cam_id, vc.clone());
        }
        if (!host.mode.is_playing() || persist) && host.state.world.hecs_entity(cam_id).is_some() {
            let coalesce = format!("char_3c_vcam_{}", cam_id.0);
            let _ = host.execute_command(
                device,
                queue,
                engine_command::command::CommandSource::Ui,
                build_patch_vcam_command(cam_id, vc),
                Some(&coalesce),
            );
        }
    }
    if let Some((cid, cc, cam_opt)) = actions.apply_to_edit {
        let mut cmds = Vec::new();
        if host.state.world.hecs_entity(cid).is_some() {
            cmds.push(build_patch_cc_command(cid, cc));
        }
        if let Some((cam_id, vc)) = cam_opt {
            if host.state.world.hecs_entity(cam_id).is_some() {
                cmds.push(build_patch_vcam_command(cam_id, vc));
            }
        }
        if !cmds.is_empty() {
            match host.execute_batch(
                device,
                queue,
                engine_command::command::CommandSource::Ui,
                "Apply Character 3C to Edit Scene",
                cmds,
            ) {
                Ok(_) => {
                    host.status_message =
                        format!("Applied 3C tuning for Entity #{} to Edit scene", cid.0);
                }
                Err(err) => {
                    host.status_message = format!("Failed to apply 3C tuning to Edit: {err}");
                }
            }
        }
    }
    if let Some(cid) = actions.reset_metrics {
        state.telemetry.reset_entity_metrics(cid, false);
    }
    if let Some((cid, pos)) = actions.teleport {
        if host.mode.is_playing() {
            let _ = host.execute_command(
                device,
                queue,
                engine_command::command::CommandSource::Ui,
                EngineCommand::CharTeleport {
                    entity: cid,
                    pos,
                    edit_persistent: false,
                },
                None,
            );
            state.telemetry.reset_entity_metrics(cid, true);
        }
    }
}

fn control_mode_label(mode: CharacterControlMode) -> &'static str {
    match mode {
        CharacterControlMode::PlayerInput => {
            t("char_3c.control_mode.player_input") /* Player Input (WASD/Space) */
        }
        CharacterControlMode::NavAgent => t("char_3c.control_mode.nav_agent") /* NavAgent (AI) */,
        CharacterControlMode::ScriptOnly => {
            t("char_3c.control_mode.script_only") /* Script Only (Luau) */
        }
    }
}

/// Draw the dockable `Character 3C Tool` workbench panel.
pub fn draw_character_3c_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    state: &mut Character3CPanelState,
    config_store: &mut Project3CConfigStore,
    selected_entity: Option<EntityId>,
    actions: &mut Character3CActions,
) {
    config_store.ensure_loaded(host);
    let is_playing = host.mode.is_playing();
    let characters = list_character_entities(host);

    if characters.is_empty() {
        ui.add_space(12.0);
        ui.vertical_centered(|ui| {
            ui.label(
                RichText::new(t("char_3c.no_character_found") /* No entity with CharacterControllerComp found in this scene. */)
                    .color(theme::TEXT_MUTED)
                    .size(12.0),
            );
        });
        return;
    }

    // Resolve active target character (pinned if still valid -> selected if character -> primary player).
    let preferred = state
        .pinned_character
        .filter(|pid| characters.iter().any(|(id, _)| id == pid))
        .or(selected_entity);
    let Some(char_id) = resolve_active_character_entity(host, preferred) else {
        return;
    };
    state.pinned_character = Some(char_id);

    let char_name = characters
        .iter()
        .find(|(id, _)| *id == char_id)
        .map(|(_, n)| n.as_str())
        .unwrap_or("Character");

    let Some(mut cc) = read_character_controller(host, char_id) else {
        return;
    };
    let snap = cc.inspect_snapshot();
    let metrics = state.telemetry.readout(char_id);
    let pos_yaw = read_character_pos_yaw_spawn(host, char_id);
    let linked_cam = find_virtual_camera_for_character(host, char_id);

    // ── Header Bar: Target Character, Save to Scene, Play / Apply / Reset ──
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        ui.label(
            RichText::new(t("char_3c.character_label") /* Character: */)
                .size(11.0)
                .strong()
                .color(theme::TEXT_SECONDARY),
        );
        egui::ComboBox::from_id_salt("char_3c_target_picker")
            .width(150.0)
            .selected_text(format!("{} (#{})", char_name, char_id.0))
            .show_ui(ui, |ui| {
                for (cid, cname) in &characters {
                    let lbl = format!("{} (#{})", cname, cid.0);
                    if ui
                        .selectable_label(state.pinned_character == Some(*cid), lbl)
                        .clicked()
                    {
                        state.pinned_character = Some(*cid);
                        actions.select_entity = Some(*cid);
                    }
                }
            });

        if ui.small_button(t("common.select") /* Select */).clicked() {
            actions.select_entity = Some(char_id);
        }

        ui.checkbox(
            &mut state.persist_to_edit,
            t("char_3c.save_to_scene") /* Save to Scene */,
        )
        .on_hover_text(
            t("char_3c.save_to_scene_tip") /* Off by default: Play tweaks mutate only Play world and roll back on Stop.\nEnable to mirror Play tweaks into the Edit scene via Undoable CommandBus. */,
        );

        if !is_playing {
            if ui
                .button(
                    RichText::new(t("char_3c.play_test") /* Play Test */)
                        .color(theme::PLAY_GREEN)
                        .strong(),
                )
                .clicked()
            {
                actions.start_play = true;
            }
        } else {
            if !state.persist_to_edit
                && ui
                    .small_button(
                        RichText::new(t("char_3c.apply_to_edit") /* Apply to Edit */)
                            .color(theme::ACCENT_BLUE),
                    )
                    .on_hover_text(
                        t("char_3c.apply_to_edit_tip") /* Commit current Play-mode 3C character & linked camera parameters to the Edit scene (Undoable) */,
                    )
                    .clicked()
            {
                let cam_pair = linked_cam.as_ref().map(|(id, _, vc)| (*id, vc.clone()));
                actions.apply_to_edit = Some((char_id, cc.clone(), cam_pair));
            }
            if let Some((_, _, spawn_pos)) = pos_yaw {
                if ui
                    .small_button(t("char_3c.reset_spawn") /* Reset Spawn */)
                    .clicked()
                {
                    actions.teleport = Some((char_id, spawn_pos));
                }
            }
            if ui
                .small_button(t("char_3c.clear_metrics") /* Clear Metrics */)
                .clicked()
            {
                actions.reset_metrics = Some(char_id);
            }
        }
    });

    // Live telemetry summary badge strip
    ui.horizontal_wrapped(|ui| {
        let mode_badge = if is_playing {
            if snap.grounded {
                (t("char_3c.badge.grounded") /* GROUNDED */, theme::PLAY_GREEN)
            } else {
                (t("char_3c.badge.airborne") /* AIRBORNE */, theme::PAUSE_AMBER)
            }
        } else {
            (t("char_3c.badge.edit_mode") /* EDIT MODE */, theme::TEXT_MUTED)
        };
        ui.label(
            RichText::new(mode_badge.0)
                .size(10.5)
                .strong()
                .color(mode_badge.1),
        );
        ui.label(
            RichText::new(tf(
                "char_3c.telemetry_strip",
                &[
                    ("spd", &format!("{:.2}", snap.horizontal_speed)),
                    ("vy", &format!("{:+.2}", snap.velocity[1])),
                    ("h", &format!("{:.2}", metrics.last_jump_height)),
                    ("d", &format!("{:.2}", metrics.last_jump_distance)),
                ],
            ) /* Spd {spd} m/s | Vy {vy} | Last Jump H:{h}m D:{d}m */)
            .size(10.5)
            .monospace()
            .color(theme::TEXT_SECONDARY),
        );
    });

    ui.separator();

    // ── Sub-Tab Strip (pure 3C: Locomotion, Jump & Metrics, Camera & Rig, Bookmarks) ──
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut state.sub_tab,
            Character3CSubTab::Locomotion,
            t("char_3c.tab.locomotion") /* Locomotion */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            Character3CSubTab::JumpMetrics,
            t("char_3c.tab.jump_metrics") /* Jump & Metrics */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            Character3CSubTab::Camera,
            t("char_3c.tab.camera_rig") /* Camera & Rig */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            Character3CSubTab::Bookmarks,
            t("char_3c.tab.bookmarks") /* Bookmarks */,
        );
    });
    ui.separator();

    let persist = state.persist_to_edit;
    let mut cc_changed = false;

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| match state.sub_tab {
            Character3CSubTab::Locomotion => {
                draw_locomotion_tab(
                    ui,
                    &mut cc,
                    &config_store.config.locomotion_presets,
                    &mut cc_changed,
                );
            }
            Character3CSubTab::JumpMetrics => {
                draw_jump_metrics_tab(
                    ui,
                    char_id,
                    &mut cc,
                    &snap,
                    &metrics,
                    pos_yaw,
                    is_playing,
                    &mut cc_changed,
                    actions,
                );
            }
            Character3CSubTab::Camera => {
                draw_camera_tab(
                    ui,
                    host,
                    char_id,
                    linked_cam,
                    &config_store.config.camera_presets,
                    persist,
                    actions,
                );
            }
            Character3CSubTab::Bookmarks => {
                draw_bookmarks_tab(
                    ui,
                    host,
                    char_id,
                    pos_yaw,
                    is_playing,
                    &config_store.config,
                    config_store.config_error.as_deref(),
                    actions,
                );
            }
        });

    if cc_changed {
        cc.sanitize();
        actions.patch_cc = Some((char_id, cc, persist));
    }
}

fn draw_locomotion_tab(
    ui: &mut egui::Ui,
    cc: &mut CharacterControllerComp,
    project_presets: &[LocomotionPresetDef],
    changed: &mut bool,
) {
    // ── 1-Click Feel Presets (Project-defined first, then generic engine archetypes) ──
    ui.label(
        RichText::new(t("char_3c.loco.presets_header") /* 3C Movement Presets */)
            .strong()
            .size(11.5)
            .color(theme::ACCENT_BLUE),
    );
    ui.horizontal_wrapped(|ui| {
        for preset in project_presets {
            let mut resp = ui.small_button(
                RichText::new(&preset.name)
                    .color(Color32::from_rgb(138, 224, 255))
                    .strong(),
            );
            if !preset.description.is_empty() {
                resp = resp.on_hover_text(&preset.description);
            }
            if resp.clicked() {
                preset.apply_to(cc);
                *changed = true;
            }
        }
        if ui
            .small_button(t("char_3c.preset.agile_balanced") /* Agile Balanced */)
            .on_hover_text(t("char_3c.preset.agile_balanced_tip") /* Balanced walk (4.6 m/s) & responsive sprint (8.05 m/s) */)
            .clicked()
        {
            cc.move_speed = 4.6;
            cc.sprint_multiplier = 1.75;
            cc.acceleration = 48.0;
            cc.air_control = 0.45;
            cc.turn_speed_deg = 720.0;
            cc.jump_speed = 8.4;
            cc.gravity = 21.5;
            cc.max_slope_deg = 50.0;
            cc.step_height = 0.42;
            cc.ground_snap_dist = 0.28;
            cc.coyote_time = 0.14;
            cc.jump_buffer_time = 0.14;
            *changed = true;
        }
        if ui
            .small_button(t("char_3c.preset.action_exploration") /* Action Exploration */)
            .clicked()
        {
            cc.move_speed = 4.8;
            cc.sprint_multiplier = 1.65;
            cc.acceleration = 42.0;
            cc.air_control = 0.38;
            cc.turn_speed_deg = 680.0;
            cc.jump_speed = 8.0;
            cc.gravity = 22.0;
            cc.max_slope_deg = 48.0;
            cc.step_height = 0.40;
            cc.ground_snap_dist = 0.26;
            cc.coyote_time = 0.12;
            cc.jump_buffer_time = 0.12;
            *changed = true;
        }
        if ui
            .small_button(t("char_3c.preset.airy_adventure") /* Airy Adventure */)
            .clicked()
        {
            cc.move_speed = 5.2;
            cc.sprint_multiplier = 1.80;
            cc.acceleration = 36.0;
            cc.air_control = 0.62;
            cc.turn_speed_deg = 580.0;
            cc.jump_speed = 9.2;
            cc.gravity = 19.5;
            cc.max_slope_deg = 54.0;
            cc.step_height = 0.46;
            cc.ground_snap_dist = 0.30;
            cc.coyote_time = 0.16;
            cc.jump_buffer_time = 0.16;
            *changed = true;
        }
        if ui
            .small_button(t("char_3c.preset.tight_platformer") /* Tight Platformer */)
            .clicked()
        {
            cc.move_speed = 4.5;
            cc.sprint_multiplier = 1.48;
            cc.acceleration = 72.0;
            cc.air_control = 0.75;
            cc.turn_speed_deg = 960.0;
            cc.jump_speed = 9.4;
            cc.gravity = 26.5;
            cc.max_slope_deg = 46.0;
            cc.step_height = 0.36;
            cc.ground_snap_dist = 0.24;
            cc.coyote_time = 0.15;
            cc.jump_buffer_time = 0.15;
            *changed = true;
        }
    });

    ui.add_space(6.0);
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.loco.speed_header") /* Speed, Acceleration & Turning */).strong(),
    )
    .id_salt("char_3c_speed_hdr")
    .default_open(true)
    .show(ui, |ui| {
        egui::Grid::new("char_3c_speed_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .show(ui, |ui| {
                ui.label(t("common.enabled") /* Enabled */);
                *changed |= ui.checkbox(&mut cc.enabled, "").changed();
                ui.end_row();

                ui.label(t("char_3c.loco.control_mode") /* Control Mode */);
                egui::ComboBox::from_id_salt("char_3c_ctrl_mode")
                    .selected_text(control_mode_label(cc.control_mode))
                    .show_ui(ui, |ui| {
                        for m in CharacterControlMode::ALL {
                            if ui
                                .selectable_label(cc.control_mode == m, control_mode_label(m))
                                .clicked()
                            {
                                cc.control_mode = m;
                                *changed = true;
                            }
                        }
                    });
                ui.end_row();

                ui.label(t("char_3c.loco.walk_speed") /* Walk Speed (m/s) */);
                *changed |= ui
                    .add(Slider::new(&mut cc.move_speed, 0.5..=16.0).suffix(" m/s"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.loco.sprint_multiplier") /* Sprint Multiplier */);
                ui.horizontal(|ui| {
                    *changed |= ui
                        .add(Slider::new(&mut cc.sprint_multiplier, 1.0..=3.2).suffix("x"))
                        .changed();
                    ui.label(
                        RichText::new(format!("({:.2} m/s)", cc.move_speed * cc.sprint_multiplier))
                            .size(10.5)
                            .monospace()
                            .color(theme::ACCENT_BLUE),
                    );
                });
                ui.end_row();

                ui.label(t("char_3c.loco.ground_accel") /* Ground Accel */);
                *changed |= ui
                    .add(Slider::new(&mut cc.acceleration, 4.0..=120.0).suffix(" m/s²"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.loco.air_control") /* Air Control */);
                *changed |= ui.add(Slider::new(&mut cc.air_control, 0.0..=1.0)).changed();
                ui.end_row();

                ui.label(t("char_3c.loco.turn_speed") /* Turn Speed */);
                *changed |= ui
                    .add(Slider::new(&mut cc.turn_speed_deg, 60.0..=1800.0).suffix(" °/s"))
                    .changed();
                ui.end_row();
            });
    });

    ui.add_space(4.0);
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.loco.terrain_header") /* Slopes, Steps & Capsule Metrics */)
            .strong(),
    )
    .id_salt("char_3c_terrain_hdr")
    .default_open(true)
    .show(ui, |ui| {
        egui::Grid::new("char_3c_terrain_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .show(ui, |ui| {
                ui.label(t("char_3c.loco.max_slope") /* Max Walkable Slope */);
                *changed |= ui
                    .add(Slider::new(&mut cc.max_slope_deg, 15.0..=75.0).suffix(" °"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.loco.step_up_height") /* Auto Step-Up Height */);
                *changed |= ui
                    .add(Slider::new(&mut cc.step_height, 0.0..=1.0).suffix(" m"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.loco.downhill_snap") /* Downhill Snap Dist */);
                *changed |= ui
                    .add(Slider::new(&mut cc.ground_snap_dist, 0.0..=1.0).suffix(" m"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.loco.capsule_radius") /* Capsule Radius */);
                *changed |= ui
                    .add(Slider::new(&mut cc.radius, 0.12..=1.2).suffix(" m"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.loco.capsule_height") /* Capsule Height */);
                let min_h = (cc.radius * 2.0 + 0.06).max(0.4);
                *changed |= ui
                    .add(Slider::new(&mut cc.height, min_h..=3.2).suffix(" m"))
                    .changed();
                ui.end_row();
            });
        ui.label(
            RichText::new(tf(
                "char_3c.loco.doorway_clearance",
                &[
                    ("w", &format!("{:.2}", cc.radius * 2.0)),
                    ("h", &format!("{:.2}", cc.height)),
                ],
            ) /* Min doorway clearance: width > {w} m, headroom > {h} m */)
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
    });

    ui.add_space(4.0);
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.loco.integration_header") /* Integration & Simulation Flags */)
            .strong(),
    )
    .id_salt("char_3c_integration_hdr")
    .default_open(false)
    .show(ui, |ui| {
        *changed |= ui
            .checkbox(
                &mut cc.auto_drive_anim,
                t("char_3c.loco.auto_drive_anim") /* Auto-drive AnimPlayer parameters */,
            )
            .changed();
        *changed |= ui
            .checkbox(
                &mut cc.interact_chemistry,
                t("char_3c.loco.interact_chemistry") /* React to ground chemistry field hazards */,
            )
            .changed();
        *changed |= ui
            .checkbox(
                &mut cc.emit_terrain_trails,
                t("char_3c.loco.emit_terrain_trails") /* Emit terrain footprint trails */,
            )
            .changed();
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_jump_metrics_tab(
    ui: &mut egui::Ui,
    char_id: EntityId,
    cc: &mut CharacterControllerComp,
    snap: &engine_gameplay::CharacterInspectSnapshot,
    metrics: &CharacterTelemetryReadout,
    pos_yaw: Option<([f32; 3], f32, [f32; 3])>,
    is_playing: bool,
    changed: &mut bool,
    actions: &mut Character3CActions,
) {
    let g = cc.gravity.max(0.1);
    let theory_h = (cc.jump_speed * cc.jump_speed) / (2.0 * g);
    let theory_t_apex = cc.jump_speed / g;
    let theory_air = 2.0 * theory_t_apex;
    let walk_span = cc.move_speed * theory_air;
    let sprint_span = cc.move_speed * cc.sprint_multiplier * theory_air;

    // ── Jump Dynamics + Dual-Parameter Inverse Solver (H, T_apex) -> (g, v0) ──
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.jump.kinematics_header") /* Jump Kinematics & Inverse Solver */)
            .strong(),
    )
    .id_salt("char_3c_jump_hdr")
    .default_open(true)
    .show(ui, |ui| {
        egui::Grid::new("char_3c_jump_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .show(ui, |ui| {
                let mut target_h =
                    theory_h.clamp(TARGET_JUMP_HEIGHT_MIN, TARGET_JUMP_HEIGHT_MAX);
                let mut target_t_apex =
                    theory_t_apex.clamp(TARGET_APEX_TIME_MIN, TARGET_APEX_TIME_MAX);

                ui.label(
                    RichText::new(t("char_3c.jump.target_height") /* Target Jump Height (H) */)
                        .color(theme::ACCENT_BLUE)
                        .strong(),
                );
                let h_changed = ui
                    .add(
                        Slider::new(
                            &mut target_h,
                            TARGET_JUMP_HEIGHT_MIN..=TARGET_JUMP_HEIGHT_MAX,
                        )
                        .suffix(" m"),
                    )
                    .on_hover_text(
                        t("char_3c.jump.target_height_tip") /* Jointly solves gravity = 2H / T_apex² and jump_speed = 2H / T_apex */,
                    )
                    .changed();
                ui.end_row();

                ui.label(
                    RichText::new(t("char_3c.jump.time_to_apex") /* Time to Apex (T_apex) */)
                        .color(theme::ACCENT_BLUE)
                        .strong(),
                );
                let t_changed = ui
                    .add(
                        Slider::new(
                            &mut target_t_apex,
                            TARGET_APEX_TIME_MIN..=TARGET_APEX_TIME_MAX,
                        )
                        .suffix(" s"),
                    )
                    .on_hover_text(
                        t("char_3c.jump.time_to_apex_tip") /* Rise duration to peak height; jointly solves gravity & jump_speed while preserving H */,
                    )
                    .changed();
                ui.end_row();

                if h_changed || t_changed {
                    let (new_g, new_v0) = solve_jump_kinematics(target_h, target_t_apex);
                    cc.gravity = new_g;
                    cc.jump_speed = new_v0;
                    *changed = true;
                }

                ui.label(t("char_3c.jump.jump_speed") /* Jump Speed (v0) */);
                *changed |= ui
                    .add(Slider::new(&mut cc.jump_speed, 0.0..=24.0).suffix(" m/s"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.jump.gravity") /* Gravity (g) */);
                *changed |= ui
                    .add(Slider::new(&mut cc.gravity, 2.0..=60.0).suffix(" m/s²"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.jump.coyote_time") /* Coyote Time */);
                *changed |= ui
                    .add(Slider::new(&mut cc.coyote_time, 0.0..=0.45).suffix(" s"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.jump.jump_buffer") /* Jump Buffer */);
                *changed |= ui
                    .add(Slider::new(&mut cc.jump_buffer_time, 0.0..=0.45).suffix(" s"))
                    .changed();
                ui.end_row();
            });
    });

    ui.add_space(6.0);
    // ── Theoretical Level Metrics Card ──
    egui::Frame::group(ui.style())
        .fill(theme::BG_CARD)
        .show(ui, |ui| {
            ui.label(
                RichText::new(t("char_3c.jump.theory_header") /* Theoretical Level Design Metrics */)
                    .strong()
                    .color(theme::ACCENT_BLUE),
            );
            ui.add_space(3.0);
            egui::Grid::new("char_3c_theory_grid")
                .num_columns(2)
                .spacing([14.0, 4.0])
                .show(ui, |ui| {
                    ui.label(t("char_3c.jump.max_jump_height") /* Max Jump Height (v0²/2g) */);
                    ui.label(RichText::new(format!("{:.2} m", theory_h)).monospace().strong());
                    ui.end_row();

                    ui.label(t("char_3c.jump.rise_airtime") /* Rise / Full Airtime */);
                    ui.label(
                        RichText::new(format!("{:.2} s / {:.2} s", theory_t_apex, theory_air))
                            .monospace()
                            .strong(),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.jump.walk_span") /* Walk Jump Horizontal Span */);
                    ui.label(RichText::new(format!("{:.2} m", walk_span)).monospace().strong());
                    ui.end_row();

                    ui.label(t("char_3c.jump.sprint_span") /* Sprint Jump Horizontal Span */);
                    ui.label(
                        RichText::new(format!("{:.2} m", sprint_span))
                            .monospace()
                            .strong()
                            .color(theme::PLAY_GREEN),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.jump.step_slope") /* Step-Up / Max Slope */);
                    ui.label(
                        RichText::new(format!("{:.2} m / {:.0}°", cc.step_height, cc.max_slope_deg))
                            .monospace(),
                    );
                    ui.end_row();
                });
        });

    ui.add_space(6.0);
    // ── Live Measured Play Telemetry Card ──
    egui::Frame::group(ui.style())
        .fill(theme::BG_CARD)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(t("char_3c.jump.measured_header") /* Measured Runtime Telemetry (Editor) */)
                        .strong()
                        .color(if is_playing {
                            theme::PLAY_GREEN
                        } else {
                            theme::TEXT_MUTED
                        }),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button(t("char_3c.clear_metrics") /* Clear Metrics */)
                        .clicked()
                    {
                        actions.reset_metrics = Some(char_id);
                    }
                });
            });
            ui.add_space(3.0);
            egui::Grid::new("char_3c_live_grid")
                .num_columns(2)
                .spacing([14.0, 4.0])
                .show(ui, |ui| {
                    if let Some((p, yaw, _)) = pos_yaw {
                        ui.label(t("char_3c.jump.pos_yaw") /* Position / Yaw */);
                        ui.label(
                            RichText::new(format!(
                                "({:.2}, {:.2}, {:.2})  {:.0}°",
                                p[0], p[1], p[2], yaw
                            ))
                            .monospace(),
                        );
                        ui.end_row();
                    }
                    ui.label(t("char_3c.jump.horiz_peak_speed") /* Horiz / Peak Speed */);
                    ui.label(
                        RichText::new(tf(
                            "char_3c.jump.horiz_peak_val",
                            &[
                                ("cur", &format!("{:.2}", snap.horizontal_speed)),
                                ("peak", &format!("{:.2}", metrics.peak_horizontal_speed)),
                            ],
                        ) /* {cur} m/s  (Peak {peak} m/s) */)
                        .monospace(),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.jump.last_jump_height") /* Last Measured Jump Height */);
                    ui.label(
                        RichText::new(format!("{:.2} m", metrics.last_jump_height))
                            .monospace()
                            .strong()
                            .color(Color32::from_rgb(130, 224, 255)),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.jump.last_jump_span") /* Last Measured Jump Span */);
                    ui.label(
                        RichText::new(format!("{:.2} m", metrics.last_jump_distance))
                            .monospace()
                            .strong()
                            .color(Color32::from_rgb(130, 255, 178)),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.jump.last_jump_airtime") /* Last Jump Airtime */);
                    ui.label(RichText::new(format!("{:.2} s", metrics.last_air_time)).monospace());
                    ui.end_row();

                    ui.label(t("char_3c.jump.coyote_buffer_timers") /* Coyote / Buffer Timers */);
                    ui.label(
                        RichText::new(format!(
                            "{:.0} ms / {:.0} ms",
                            snap.coyote_timer * 1000.0,
                            snap.jump_buffer_timer * 1000.0
                        ))
                        .monospace(),
                    );
                    ui.end_row();
                });
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_camera_tab(
    ui: &mut egui::Ui,
    host: &EngineHost,
    char_id: EntityId,
    linked_cam: Option<(EntityId, String, VirtualCameraComp)>,
    project_cam_presets: &[CameraPresetDef],
    persist: bool,
    actions: &mut Character3CActions,
) {
    let Some((cam_id, cam_name, mut vc)) = linked_cam else {
        ui.label(
            RichText::new(t("char_3c.cam.no_vcam") /* No VirtualCameraComp found in scene. */)
                .color(theme::TEXT_MUTED),
        );
        return;
    };

    let mut cam_changed = false;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(tf(
                "char_3c.cam.linked_camera",
                &[("name", &cam_name), ("id", &cam_id.0)],
            ) /* Linked Camera: {name} (#{id}) */)
            .strong()
            .color(theme::ACCENT_BLUE),
        );
        if ui.small_button(t("common.select") /* Select */).clicked() {
            actions.select_entity = Some(cam_id);
        }
    });

    if let Some(ref pose) = host.camera_brain.current_pose {
        let eye = glam::Vec3::from_array(pose.eye);
        let tgt = glam::Vec3::from_array(pose.target);
        let eff_dist = eye.distance(tgt);
        let body_label = match vc.body {
            CameraBodyMode::Fixed => t("inspector.virtual_camera.body_fixed") /* Fixed */,
            CameraBodyMode::FollowTarget { .. } => {
                t("inspector.virtual_camera.body_follow_target") /* FollowTarget */
            }
            CameraBodyMode::DollyOnSpline { .. } => {
                t("inspector.virtual_camera.body_dolly_on_spline") /* DollyOnSpline */
            }
            CameraBodyMode::External => {
                t("inspector.virtual_camera.body_external_script") /* External (Script) */
            }
        };
        ui.label(
            RichText::new(tf(
                "char_3c.cam.live_summary",
                &[
                    ("dist", &format!("{:.2}", eff_dist)),
                    ("fov", &format!("{:.1}", pose.fov_y_deg)),
                    ("body", &body_label),
                ],
            ) /* Live Dist: {dist}m | FOV: {fov}° | Body: {body} */)
            .size(10.5)
            .monospace()
            .color(theme::TEXT_SECONDARY),
        );
    }

    // ── Camera 1-Click Presets (Project-defined first, then generic follow rigs) ──
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        for preset in project_cam_presets {
            let mut resp = ui.small_button(
                RichText::new(&preset.name)
                    .color(Color32::from_rgb(138, 224, 255))
                    .strong(),
            );
            if !preset.description.is_empty() {
                resp = resp.on_hover_text(&preset.description);
            }
            if resp.clicked() {
                preset.apply_to_vcam(char_id.0, &mut vc);
                cam_changed = true;
            }
        }
        if ui
            .small_button(t("char_3c.cam.preset_close_follow") /* Close 3C Follow */)
            .clicked()
        {
            apply_follow_rig_preset(char_id.0, &mut vc, 46.0, [0.0, 2.2, 4.4], [0.0, 0.9, 0.0]);
            cam_changed = true;
        }
        if ui
            .small_button(t("char_3c.cam.preset_adventure_wide") /* Adventure Wide */)
            .clicked()
        {
            apply_follow_rig_preset(char_id.0, &mut vc, 43.0, [0.0, 3.6, 6.8], [0.0, 0.85, 0.0]);
            cam_changed = true;
        }
        if ui
            .small_button(t("char_3c.cam.preset_over_shoulder") /* Over-Shoulder */)
            .clicked()
        {
            apply_follow_rig_preset(char_id.0, &mut vc, 42.0, [0.62, 1.7, 3.4], [0.0, 0.96, 0.0]);
            cam_changed = true;
        }
    });

    ui.add_space(4.0);
    // ── Lens ──
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.cam.lens_header") /* Lens & Framing */).strong(),
    )
    .id_salt("char_3c_cam_lens_hdr")
    .default_open(true)
    .show(ui, |ui| {
        egui::Grid::new("char_3c_cam_lens_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .show(ui, |ui| {
                ui.label(t("char_3c.cam.fov_deg") /* FOV (°) */);
                cam_changed |= ui
                    .add(Slider::new(&mut vc.lens.fov_y_deg, 22.0..=95.0).suffix(" °"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.cam.roll_deg") /* Roll (°) */);
                cam_changed |= ui
                    .add(Slider::new(&mut vc.lens.roll_deg, -25.0..=25.0).suffix(" °"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.cam.near_far_clip") /* Near / Far Clip */);
                ui.horizontal(|ui| {
                    cam_changed |= ui
                        .add(
                            egui::DragValue::new(&mut vc.lens.near)
                                .speed(0.02)
                                .range(0.02..=5.0)
                                .prefix("N:"),
                        )
                        .changed();
                    cam_changed |= ui
                        .add(
                            egui::DragValue::new(&mut vc.lens.far)
                                .speed(2.0)
                                .range(20.0..=1000.0)
                                .prefix("F:"),
                        )
                        .changed();
                });
                ui.end_row();
            });
    });

    // ── Follow Body Parameters ──
    if let CameraBodyMode::FollowTarget {
        ref mut offset,
        ref mut damping,
        ref mut world_space_offset,
        ..
    } = vc.body
    {
        ui.add_space(4.0);
        egui::CollapsingHeader::new(
            RichText::new(t("char_3c.cam.follow_header") /* Follow Body & Damping */).strong(),
        )
        .id_salt("char_3c_cam_follow_hdr")
        .default_open(true)
        .show(ui, |ui| {
            egui::Grid::new("char_3c_cam_follow_grid")
                .num_columns(2)
                .spacing([8.0, 5.0])
                .show(ui, |ui| {
                    ui.label(t("char_3c.cam.follow_offset") /* Follow Offset (X,Y,Z) */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut offset[0]).speed(0.05).prefix("X:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut offset[1]).speed(0.05).prefix("Y:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut offset[2]).speed(0.05).prefix("Z:"))
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.follow_damping") /* Follow Damping (X,Y,Z) */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(&mut damping[0])
                                    .speed(0.2)
                                    .range(0.0..=30.0)
                                    .prefix("X:"),
                            )
                            .changed();
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(&mut damping[1])
                                    .speed(0.2)
                                    .range(0.0..=30.0)
                                    .prefix("Y:"),
                            )
                            .changed();
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(&mut damping[2])
                                    .speed(0.2)
                                    .range(0.0..=30.0)
                                    .prefix("Z:"),
                            )
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.world_space_offset") /* World-Space Offset */);
                    cam_changed |= ui.checkbox(world_space_offset, "").changed();
                    ui.end_row();
                });
        });
    }

    // ── Aim & Cinemachine Dead/Soft Zone Framing ──
    if let CameraAimMode::LookAtTarget {
        ref mut offset,
        ref mut dead_zone,
        ref mut soft_zone,
        ref mut damping,
        ..
    } = vc.aim
    {
        ui.add_space(4.0);
        egui::CollapsingHeader::new(
            RichText::new(t("char_3c.cam.aim_header") /* LookAt Aim & Framing Zones */).strong(),
        )
        .id_salt("char_3c_cam_aim_hdr")
        .default_open(true)
        .show(ui, |ui| {
            egui::Grid::new("char_3c_cam_aim_grid")
                .num_columns(2)
                .spacing([8.0, 5.0])
                .show(ui, |ui| {
                    ui.label(t("char_3c.cam.pivot_offset") /* Pivot Offset (X,Y,Z) */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut offset[0]).speed(0.02).prefix("X:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut offset[1]).speed(0.02).prefix("Y:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut offset[2]).speed(0.02).prefix("Z:"))
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.dead_zone") /* Dead Zone (X,Y) */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(&mut dead_zone[0])
                                    .speed(0.01)
                                    .range(0.0..=0.8)
                                    .prefix("X:"),
                            )
                            .changed();
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(&mut dead_zone[1])
                                    .speed(0.01)
                                    .range(0.0..=0.8)
                                    .prefix("Y:"),
                            )
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.soft_zone") /* Soft Zone (X,Y) */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(&mut soft_zone[0])
                                    .speed(0.01)
                                    .range(0.0..=0.95)
                                    .prefix("X:"),
                            )
                            .changed();
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(&mut soft_zone[1])
                                    .speed(0.01)
                                    .range(0.0..=0.95)
                                    .prefix("Y:"),
                            )
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.aim_damping") /* Aim Damping */);
                    cam_changed |= ui.add(Slider::new(damping, 0.0..=30.0)).changed();
                    ui.end_row();
                });
        });
    }

    if cam_changed {
        vc.sanitize();
        actions.patch_vcam = Some((cam_id, vc, persist));
    }
}

fn apply_follow_rig_preset(
    char_id: u64,
    vc: &mut VirtualCameraComp,
    fov_y_deg: f32,
    follow_offset: [f32; 3],
    aim_offset: [f32; 3],
) {
    vc.lens.fov_y_deg = fov_y_deg;
    vc.body = CameraBodyMode::FollowTarget {
        target_entity: char_id,
        offset: follow_offset,
        damping: [8.0, 8.0, 8.0],
        world_space_offset: true,
    };
    vc.aim = CameraAimMode::LookAtTarget {
        target_entity: char_id,
        offset: aim_offset,
        dead_zone: [0.06, 0.06],
        soft_zone: [0.30, 0.30],
        damping: 10.0,
    };
}

#[allow(clippy::too_many_arguments)]
fn draw_bookmarks_tab(
    ui: &mut egui::Ui,
    host: &EngineHost,
    char_id: EntityId,
    pos_yaw: Option<([f32; 3], f32, [f32; 3])>,
    is_playing: bool,
    project_config: &Project3CConfig,
    config_error: Option<&str>,
    actions: &mut Character3CActions,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(t("char_3c.bm.header") /* Scene Teleport Bookmarks */)
                .strong()
                .color(theme::ACCENT_BLUE),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button(t("char_3c.bm.reload_config") /* Reload Config */)
                .on_hover_text(PROJECT_3C_CONFIG_URI)
                .clicked()
            {
                actions.reload_config = true;
            }
        });
    });
    ui.label(
        RichText::new(t("char_3c.bm.desc") /* Jump directly to spawn or project-defined test bookmarks in Play mode. */)
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );
    if let Some(err) = config_error {
        ui.add_space(4.0);
        ui.label(RichText::new(err).size(10.5).color(theme::ERROR_RED));
    }
    ui.add_space(6.0);

    let spawn_pos = pos_yaw.map(|(_, _, sp)| sp).unwrap_or([0.0, 0.05, 0.0]);
    let bookmarks = project_config.bookmarks_for_scene(&host.current_scene_uri);

    ui.add_enabled_ui(is_playing, |ui| {
        if ui
            .button(tf(
                "char_3c.bm.spawn_point_btn",
                &[
                    ("x", &format!("{:.1}", spawn_pos[0])),
                    ("y", &format!("{:.1}", spawn_pos[1])),
                    ("z", &format!("{:.1}", spawn_pos[2])),
                ],
            ) /* [spawn] Scene Spawn Point  ({x}, {y}, {z}) */)
            .clicked()
        {
            actions.teleport = Some((char_id, spawn_pos));
        }
        for bm in &bookmarks {
            if ui
                .button(format!(
                    "[{}] {}  ({:.1}, {:.1}, {:.1})",
                    bm.key, bm.label, bm.pos[0], bm.pos[1], bm.pos[2]
                ))
                .clicked()
            {
                actions.teleport = Some((char_id, bm.pos));
            }
        }
    });

    if bookmarks.is_empty() {
        ui.add_space(6.0);
        ui.label(
            RichText::new(tf(
                "char_3c.bm.empty_hint",
                &[("uri", &PROJECT_3C_CONFIG_URI)],
            ) /* No project bookmarks defined for this scene. Add entries in {uri} to enable 1-click teleports and shared GM tpZone completion. */)
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
    }

    if !is_playing {
        ui.add_space(6.0);
        if ui
            .button(
                RichText::new(t("char_3c.play_test") /* Play Test */)
                    .color(theme::PLAY_GREEN)
                    .strong(),
            )
            .clicked()
        {
            actions.start_play = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_jump_inverse_solver_roundtrips_height_and_apex_time() {
        let (g, v0) = solve_jump_kinematics(2.0, 0.40);
        assert!((g - 25.0).abs() < 1e-4, "g={g}");
        assert!((v0 - 10.0).abs() < 1e-4, "v0={v0}");
        let h_back = (v0 * v0) / (2.0 * g);
        let t_back = v0 / g;
        assert!((h_back - 2.0).abs() < 1e-4);
        assert!((t_back - 0.40).abs() < 1e-4);

        // Extreme / NaN inputs stay finite and within KCC bounds
        let (g_nan, v_nan) = solve_jump_kinematics(f32::NAN, f32::INFINITY);
        assert!(g_nan.is_finite() && (1.0..=120.0).contains(&g_nan));
        assert!(v_nan.is_finite() && (0.0..=40.0).contains(&v_nan));
    }

    #[test]
    fn telemetry_tracks_jump_arc_coyote_ignores_walkoff_pause_and_teleport() {
        let mut tracker = Character3CTelemetryTracker::default();
        let id = EntityId(42);
        let dt = 1.0 / 60.0;
        let g = 25.0_f32;
        let v0 = 10.0_f32; // H = 2.0m, T_air = 0.8s
        let vx = 5.0_f32; // Sprint span = 4.0m

        // Initial grounded frame
        tracker.record_sample(id, [0.0, 0.0, 0.0], [vx, 0.0, 0.0], true, 1, dt);
        assert_eq!(tracker.readout(id).last_jump_height, 0.0);

        // Simulate parabolic arc until landing (~49 Euler ticks for H = 2.0m, T_air = 0.8s)
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        let mut vy = v0;
        let mut step = 1u64;
        let mut landed = false;
        for _ in 0..60 {
            step += 1;
            x += vx * dt;
            y += vy * dt;
            vy -= g * dt;
            if y <= 0.0 {
                y = 0.0;
                vy = 0.0;
                landed = true;
            }
            tracker.record_sample(id, [x, y, 0.0], [vx, vy, 0.0], landed, step, dt);
            if landed {
                break;
            }
        }
        assert!(landed, "parabolic jump test must land within 60 ticks");

        let r = tracker.readout(id);
        assert!(!r.air_tracking_active);
        assert!((r.last_jump_height - 2.0).abs() < 0.12, "H={}", r.last_jump_height);
        assert!((r.last_jump_distance - 4.0).abs() < 0.15, "D={}", r.last_jump_distance);
        assert!((r.last_air_time - 0.80).abs() < 0.04, "T={}", r.last_air_time);
        assert!((r.peak_horizontal_speed - vx).abs() < 1e-4);

        // Duplicate sample at identical step_count (paused) must NOT change metrics
        let before_pause = tracker.readout(id);
        tracker.record_sample(id, [x, y, 0.0], [vx, 0.0, 0.0], true, step, 0.25);
        assert_eq!(tracker.readout(id), before_pause);

        // Pure walk-off drop (vy <= 0 without takeoff) must NOT wipe last_jump_height
        step += 1;
        tracker.record_sample(id, [x + 0.1, -0.05, 0.0], [vx, -0.5, 0.0], false, step, dt);
        step += 1;
        tracker.record_sample(id, [x + 0.2, -0.20, 0.0], [vx, -1.2, 0.0], false, step, dt);
        assert!((tracker.readout(id).last_jump_height - r.last_jump_height).abs() < 1e-5);

        // Coyote-time jump mid-fall resets takeoff origin cleanly
        step += 1;
        tracker.record_sample(id, [x + 0.3, -0.05, 0.0], [vx, 9.0, 0.0], false, step, dt);
        assert!(tracker.readout(id).air_tracking_active);

        // External teleport mid-air aborts tracking without injecting a giant jump-distance spike
        step += 1;
        tracker.record_sample(id, [100.0, 10.0, -80.0], [0.0, 0.0, 0.0], false, step, dt);
        let after_tp = tracker.readout(id);
        assert!(!after_tp.air_tracking_active);
        assert!(after_tp.last_jump_distance < 2.0, "D={}", after_tp.last_jump_distance);

        // Manual reset zeroes all telemetry
        tracker.reset_entity_metrics(id, false);
        assert_eq!(tracker.readout(id), CharacterTelemetryReadout::default());
    }

    #[test]
    fn default_panel_state_keeps_persist_to_edit_disabled_for_clean_stop_rollback() {
        let state = Character3CPanelState::default();
        assert!(!state.persist_to_edit);
    }
}
