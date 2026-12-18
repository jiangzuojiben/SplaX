//! Dockable Character 3C Tuner Tool (`EditorTab::Character3CTool`):
//! Dedicated real-time 3C workbench for any character entity (`CharacterControllerComp`),
//! systematically configuring Locomotion, Jump & Level Metrics (with target-height inverse solver
//! and live runtime telemetry), Camera & SpringArm, Element Brush, and project-defined scene
//! teleport bookmarks loaded from `res://data/character_3c_presets.ron`.

use crate::element_debug_panel::{elem_color32, elem_short_label};
use crate::i18n::{t, tf};
use crate::theme;
use egui::{Color32, RichText, Slider, Vec2};
use engine_cinematics::{CameraBodyMode, SpringArmConfig, VirtualCameraComp};
use engine_ecs::components::EntityId;
use engine_element::{ElementBrushComp, ElementType};
use engine_gameplay::{CharacterControlMode, CharacterControllerComp};
use engine_runtime::host::EngineHost;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Project-relative VFS path for optional project-owned 3C presets and teleport bookmarks.
pub const PROJECT_3C_CONFIG_URI: &str = "res://data/character_3c_presets.ron";

fn default_cam_speed_zoom() -> f32 {
    0.85
}
fn default_cam_speed_fov() -> f32 {
    4.5
}

/// Data-driven locomotion preset defined inside a game project's `res://data/character_3c_presets.ron`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocomotionPresetDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub move_speed: f32,
    pub sprint_multiplier: f32,
    pub acceleration: f32,
    pub air_control: f32,
    pub turn_speed_deg: f32,
    pub jump_speed: f32,
    pub gravity: f32,
    pub max_slope_deg: f32,
    pub step_height: f32,
    pub ground_snap_dist: f32,
    pub coyote_time: f32,
    pub jump_buffer_time: f32,
}

/// Data-driven camera preset defined inside a game project's `res://data/character_3c_presets.ron`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraPresetDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub fov_y_deg: f32,
    pub pivot_offset: [f32; 3],
    pub distance: f32,
    pub min_distance: f32,
    pub max_distance: f32,
    pub pitch_deg: f32,
    #[serde(default)]
    pub shoulder_offset: f32,
    #[serde(default = "default_cam_speed_zoom")]
    pub speed_zoom_out: f32,
    #[serde(default = "default_cam_speed_fov")]
    pub speed_fov_boost: f32,
    #[serde(default)]
    pub dead_zone_size: Option<[f32; 3]>,
    #[serde(default)]
    pub lookahead_time: Option<f32>,
}

/// Project-owned scene teleport bookmark used by both the Character 3C Bookmarks tab and GM `tpZone`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeleportBookmarkDef {
    /// Short GM command key (e.g. `"A"`, `"plaza"`, `"boss"`) for `tpZone <key>` / `tpBookmark <key>`.
    pub key: String,
    /// Human-readable label shown in the editor UI and GM autocomplete description.
    pub label: String,
    /// Target world position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Optional scene filename or URI substring filter (e.g. `"test_gym.ron"`).
    /// `None` makes the bookmark available in every scene of the project.
    #[serde(default)]
    pub scene: Option<String>,
}

/// Optional project-owned 3C configuration file (`res://data/character_3c_presets.ron`).
/// Keeps game-specific character feel presets and level teleport coordinates strictly inside
/// the game project rather than hardcoded in the engine.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Project3CConfig {
    #[serde(default)]
    pub locomotion_presets: Vec<LocomotionPresetDef>,
    #[serde(default)]
    pub camera_presets: Vec<CameraPresetDef>,
    #[serde(default)]
    pub bookmarks: Vec<TeleportBookmarkDef>,
}

impl Project3CConfig {
    pub fn from_ron_str(src: &str) -> Result<Self, String> {
        ron::from_str(src).map_err(|e| format!("Failed to parse {PROJECT_3C_CONFIG_URI}: {e}"))
    }

    /// Filter bookmarks matching the active scene URI (case-insensitive suffix/filename match).
    pub fn bookmarks_for_scene(&self, scene_uri: &str) -> Vec<TeleportBookmarkDef> {
        let cur = scene_uri.replace('\\', "/").to_ascii_lowercase();
        let cur_file = cur.rsplit('/').next().unwrap_or(&cur);
        self.bookmarks
            .iter()
            .filter(|b| match b.scene.as_deref() {
                None => true,
                Some(filter) => {
                    let f = filter.trim().replace('\\', "/").to_ascii_lowercase();
                    f.is_empty() || cur == f || cur.ends_with(&f) || cur_file == f
                }
            })
            .cloned()
            .collect()
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Character3CSubTab {
    #[default]
    Locomotion,
    JumpMetrics,
    Camera,
    Brush,
    Bookmarks,
}

/// Persistent UI state for Studio's Character 3C Tuner panel.
#[derive(Clone, Debug)]
pub struct Character3CPanelState {
    pub sub_tab: Character3CSubTab,
    pub pinned_character: Option<EntityId>,
    /// When true, Play-mode tweaks are written back to Edit world so edits survive Stop.
    pub persist_to_edit: bool,
    /// Project-owned 3C presets & scene teleport bookmarks loaded from `res://data/character_3c_presets.ron`.
    pub project_config: Project3CConfig,
    loaded_project_root: Option<PathBuf>,
    config_loaded: bool,
    pub config_error: Option<String>,
}

impl Default for Character3CPanelState {
    fn default() -> Self {
        Self {
            sub_tab: Character3CSubTab::Locomotion,
            pinned_character: None,
            persist_to_edit: true,
            project_config: Project3CConfig::default(),
            loaded_project_root: None,
            config_loaded: false,
            config_error: None,
        }
    }
}

impl Character3CPanelState {
    /// Ensure `res://data/character_3c_presets.ron` is loaded for the currently open project.
    pub fn ensure_project_config_loaded(&mut self, host: &EngineHost) {
        let cur_root = host.project.vfs.project_root().map(|p| p.to_path_buf());
        if !self.config_loaded || self.loaded_project_root != cur_root {
            self.reload_project_config(host);
        }
    }

    /// Force reload `res://data/character_3c_presets.ron` from the active project's VFS.
    pub fn reload_project_config(&mut self, host: &EngineHost) {
        self.loaded_project_root = host.project.vfs.project_root().map(|p| p.to_path_buf());
        self.config_loaded = true;
        match host.project.vfs.read_res_string(PROJECT_3C_CONFIG_URI) {
            Ok(src) => match Project3CConfig::from_ron_str(&src) {
                Ok(cfg) => {
                    self.project_config = cfg;
                    self.config_error = None;
                }
                Err(err) => {
                    self.project_config = Project3CConfig::default();
                    self.config_error = Some(err);
                }
            },
            Err(_) => {
                // Optional config file: absence is completely valid for projects without custom presets.
                self.project_config = Project3CConfig::default();
                self.config_error = None;
            }
        }
    }

    /// Return bookmarks applicable to the host's currently loaded scene.
    pub fn active_bookmarks(&self, host: &EngineHost) -> Vec<TeleportBookmarkDef> {
        self.project_config
            .bookmarks_for_scene(&host.current_scene_uri)
    }
}

/// Deferred live-edit actions emitted by `draw_character_3c_panel` and executed by `EditorShell`.
#[derive(Clone, Debug, Default)]
pub struct Character3CActions {
    pub patch_cc: Option<(EntityId, CharacterControllerComp, bool)>,
    pub patch_vcam: Option<(EntityId, VirtualCameraComp, bool)>,
    pub patch_brush: Option<(EntityId, ElementBrushComp, bool)>,
    pub reset_metrics: Option<EntityId>,
    pub teleport: Option<(EntityId, [f32; 3])>,
    pub select_entity: Option<EntityId>,
    pub start_play: bool,
    pub clear_camera_trail: bool,
}

fn control_mode_label(mode: CharacterControlMode) -> &'static str {
    match mode {
        CharacterControlMode::PlayerInput => t("char_3c.mode.player_input") /* Player Input (WASD/Space) */,
        CharacterControlMode::NavAgent => t("char_3c.mode.nav_agent") /* NavAgent (AI) */,
        CharacterControlMode::ScriptOnly => t("char_3c.mode.script_only") /* Script Only (Luau) */,
    }
}

/// Draw the dockable `角色 3C 调校` (`Character 3C Tool`) panel.
pub fn draw_character_3c_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    state: &mut Character3CPanelState,
    selected_entity: Option<EntityId>,
    show_camera_debug: &mut bool,
    actions: &mut Character3CActions,
) {
    state.ensure_project_config_loaded(host);
    let is_playing = host.mode.is_playing();
    let characters = host.character_entities();

    if characters.is_empty() {
        ui.add_space(12.0);
        ui.vertical_centered(|ui| {
            ui.label(
                RichText::new(t("char_3c.no_character") /* No entity with CharacterControllerComp found in this scene. */)
                    .color(theme::TEXT_MUTED)
                    .size(12.0),
            );
        });
        return;
    }

    // Resolve active target character (pinned if still valid -> selected if character -> primary player character).
    let preferred = state
        .pinned_character
        .filter(|pid| characters.iter().any(|(id, _)| id == pid))
        .or(selected_entity);
    let Some(char_id) = host.active_character_entity_id(preferred) else {
        return;
    };
    state.pinned_character = Some(char_id);

    let char_name = characters
        .iter()
        .find(|(id, _)| *id == char_id)
        .map(|(_, n)| n.as_str())
        .unwrap_or("Character");

    let Some(mut cc) = host.character_controller_comp(char_id) else {
        return;
    };
    let snap = cc.inspect_snapshot();
    let pos_yaw = host.character_pos_yaw(char_id);
    let linked_cam = host.virtual_camera_for_character(char_id);
    let brush_opt = host.element_brush_comp(char_id);

    // ── Header Bar: Target Character, Persist Toggle, Play / Reset ──
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        ui.label(
            RichText::new(t("char_3c.target_lbl") /* Character: */)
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

        if ui
            .small_button(t("char_3c.select_btn") /* Select */)
            .clicked()
        {
            actions.select_entity = Some(char_id);
        }

        ui.checkbox(
            &mut state.persist_to_edit,
            t("char_3c.persist_toggle") /* Save to Scene */,
        )
        .on_hover_text(
            t("char_3c.persist_tip") /* Keep Play-mode 3C parameter tweaks in the Edit scene after stopping Play */,
        );

        if !is_playing {
            if ui
                .button(
                    RichText::new(t("char_3c.enter_play") /* Play Test */)
                        .color(theme::PLAY_GREEN)
                        .strong(),
                )
                .clicked()
            {
                actions.start_play = true;
            }
        } else {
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
                (t("char_3c.state_grounded") /* GROUNDED */, theme::PLAY_GREEN)
            } else {
                (t("char_3c.state_airborne") /* AIRBORNE */, theme::PAUSE_AMBER)
            }
        } else {
            (t("char_3c.state_edit") /* EDIT MODE */, theme::TEXT_MUTED)
        };
        ui.label(
            RichText::new(mode_badge.0)
                .size(10.5)
                .strong()
                .color(mode_badge.1),
        );
        let spd = format!("{:.2}", snap.horizontal_speed);
        let vy = format!("{:+.2}", snap.velocity[1]);
        let jh = format!("{:.2}", snap.last_jump_height);
        let jd = format!("{:.2}", snap.last_jump_distance);
        ui.label(
            RichText::new(tf(
                "char_3c.live_banner",
                &[("spd", &spd), ("vy", &vy), ("jh", &jh), ("jd", &jd)],
            ) /* Spd {spd} m/s | Vy {vy} | Last Jump H:{jh}m D:{jd}m */)
            .size(10.5)
            .monospace()
            .color(theme::TEXT_SECONDARY),
        );
    });

    ui.separator();

    // ── Sub-Tab Strip ──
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
            t("char_3c.tab.camera") /* Camera & Rig */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            Character3CSubTab::Brush,
            t("char_3c.tab.brush") /* Brush & Dip */,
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
    let mut request_reload_cfg = false;

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| match state.sub_tab {
            Character3CSubTab::Locomotion => {
                draw_locomotion_tab(
                    ui,
                    &mut cc,
                    &state.project_config.locomotion_presets,
                    &mut cc_changed,
                );
            }
            Character3CSubTab::JumpMetrics => {
                draw_jump_metrics_tab(
                    ui,
                    char_id,
                    &mut cc,
                    &snap,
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
                    &state.project_config.camera_presets,
                    show_camera_debug,
                    persist,
                    actions,
                );
            }
            Character3CSubTab::Brush => {
                draw_brush_tab(ui, char_id, brush_opt, persist, actions);
            }
            Character3CSubTab::Bookmarks => {
                draw_bookmarks_tab(
                    ui,
                    host,
                    char_id,
                    pos_yaw,
                    is_playing,
                    &state.project_config,
                    state.config_error.as_deref(),
                    &mut request_reload_cfg,
                    actions,
                );
            }
        });

    if request_reload_cfg {
        state.reload_project_config(host);
    }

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
        RichText::new(t("char_3c.presets_heading") /* 3C Movement Presets */)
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
                cc.move_speed = preset.move_speed;
                cc.sprint_multiplier = preset.sprint_multiplier;
                cc.acceleration = preset.acceleration;
                cc.air_control = preset.air_control;
                cc.turn_speed_deg = preset.turn_speed_deg;
                cc.jump_speed = preset.jump_speed;
                cc.gravity = preset.gravity;
                cc.max_slope_deg = preset.max_slope_deg;
                cc.step_height = preset.step_height;
                cc.ground_snap_dist = preset.ground_snap_dist;
                cc.coyote_time = preset.coyote_time;
                cc.jump_buffer_time = preset.jump_buffer_time;
                *changed = true;
            }
        }
        if ui
            .small_button(t("char_3c.preset.agile") /* Agile Balanced */)
            .on_hover_text(t("char_3c.preset.agile_tip") /* Balanced walk (4.6 m/s) & responsive sprint (8.05 m/s) */)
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
            .small_button(t("char_3c.preset.exploration") /* Action Exploration */)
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
            .small_button(t("char_3c.preset.airy") /* Airy Adventure */)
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
            .small_button(t("char_3c.preset.platformer") /* Tight Platformer */)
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
        RichText::new(t("char_3c.sec.speed_turn") /* Speed, Acceleration & Turning */).strong(),
    )
    .default_open(true)
    .show(ui, |ui| {
        egui::Grid::new("char_3c_speed_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .show(ui, |ui| {
                ui.label(t("char_3c.enabled") /* Enabled */);
                *changed |= ui.checkbox(&mut cc.enabled, "").changed();
                ui.end_row();

                ui.label(t("char_3c.control_mode") /* Control Mode */);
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

                ui.label(t("char_3c.move_speed") /* Walk Speed (m/s) */);
                *changed |= ui
                    .add(Slider::new(&mut cc.move_speed, 0.5..=16.0).suffix(" m/s"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.sprint_mult") /* Sprint Multiplier */);
                ui.horizontal(|ui| {
                    *changed |= ui
                        .add(Slider::new(&mut cc.sprint_multiplier, 1.0..=3.2).suffix("x"))
                        .changed();
                    let sprint_v = format!("{:.2}", cc.move_speed * cc.sprint_multiplier);
                    ui.label(
                        RichText::new(tf("char_3c.sprint_computed", &[("v", &sprint_v)]) /* ({v} m/s) */)
                            .size(10.5)
                            .monospace()
                            .color(theme::ACCENT_BLUE),
                    );
                });
                ui.end_row();

                ui.label(t("char_3c.acceleration") /* Ground Accel */);
                *changed |= ui
                    .add(Slider::new(&mut cc.acceleration, 4.0..=120.0).suffix(" m/s²"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.air_control") /* Air Control */);
                *changed |= ui.add(Slider::new(&mut cc.air_control, 0.0..=1.0)).changed();
                ui.end_row();

                ui.label(t("char_3c.turn_speed") /* Turn Speed */);
                *changed |= ui
                    .add(Slider::new(&mut cc.turn_speed_deg, 60.0..=1800.0).suffix(" °/s"))
                    .changed();
                ui.end_row();
            });
    });

    ui.add_space(4.0);
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.sec.terrain_capsule") /* Slopes, Steps & Capsule Metrics */).strong(),
    )
    .default_open(true)
    .show(ui, |ui| {
        egui::Grid::new("char_3c_terrain_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .show(ui, |ui| {
                ui.label(t("char_3c.max_slope") /* Max Walkable Slope */);
                *changed |= ui
                    .add(Slider::new(&mut cc.max_slope_deg, 15.0..=75.0).suffix(" °"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.step_height") /* Auto Step-Up Height */);
                *changed |= ui
                    .add(Slider::new(&mut cc.step_height, 0.0..=1.0).suffix(" m"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.ground_snap") /* Downhill Snap Dist */);
                *changed |= ui
                    .add(Slider::new(&mut cc.ground_snap_dist, 0.0..=1.0).suffix(" m"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.capsule_radius") /* Capsule Radius */);
                *changed |= ui
                    .add(Slider::new(&mut cc.radius, 0.12..=1.2).suffix(" m"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.capsule_height") /* Capsule Height */);
                let min_h = (cc.radius * 2.0 + 0.06).max(0.4);
                *changed |= ui
                    .add(Slider::new(&mut cc.height, min_h..=3.2).suffix(" m"))
                    .changed();
                ui.end_row();
            });
        let diam = format!("{:.2}", cc.radius * 2.0);
        let h_str = format!("{:.2}", cc.height);
        ui.label(
            RichText::new(tf("char_3c.clearance_hint", &[("w", &diam), ("h", &h_str)]) /* Min doorway clearance: width > {w} m, headroom > {h} m */)
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
    });

    ui.add_space(4.0);
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.sec.flags") /* Integration & Simulation Flags */).strong(),
    )
    .default_open(false)
    .show(ui, |ui| {
        *changed |= ui
            .checkbox(
                &mut cc.auto_drive_anim,
                t("char_3c.flag_auto_anim") /* Auto-drive AnimPlayer parameters */,
            )
            .changed();
        *changed |= ui
            .checkbox(
                &mut cc.interact_chemistry,
                t("char_3c.flag_chemistry") /* React to elemental / chemistry ground hazards */,
            )
            .changed();
        *changed |= ui
            .checkbox(
                &mut cc.emit_terrain_trails,
                t("char_3c.flag_trails") /* Emit snow/terrain footprint trails */,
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
    pos_yaw: Option<([f32; 3], f32, [f32; 3])>,
    is_playing: bool,
    changed: &mut bool,
    actions: &mut Character3CActions,
) {
    let g = cc.gravity.max(0.1);
    let theory_h = (cc.jump_speed * cc.jump_speed) / (2.0 * g);
    let theory_air = (2.0 * cc.jump_speed) / g;
    let walk_span = cc.move_speed * theory_air;
    let sprint_span = cc.move_speed * cc.sprint_multiplier * theory_air;

    // ── Jump Dynamics + Inverse Target Height Solver ──
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.sec.jump_tuning") /* Jump Kinematics & Forgiveness */).strong(),
    )
    .default_open(true)
    .show(ui, |ui| {
        egui::Grid::new("char_3c_jump_grid")
            .num_columns(2)
            .spacing([8.0, 5.0])
            .show(ui, |ui| {
                // Designer-friendly Target Jump Height inverse solver!
                ui.label(
                    RichText::new(t("char_3c.target_jump_height") /* Target Jump Height (H) */)
                        .color(theme::ACCENT_BLUE)
                        .strong(),
                );
                let mut target_h = theory_h.clamp(0.1, 10.0);
                if ui
                    .add(Slider::new(&mut target_h, 0.25..=6.0).suffix(" m"))
                    .on_hover_text(t("char_3c.target_jump_height_tip") /* Auto-solves jump_speed = sqrt(2 * gravity * H) */)
                    .changed()
                {
                    cc.jump_speed = (2.0 * g * target_h).sqrt().clamp(0.0, 40.0);
                    *changed = true;
                }
                ui.end_row();

                ui.label(t("char_3c.jump_speed") /* Jump Speed (v0) */);
                *changed |= ui
                    .add(Slider::new(&mut cc.jump_speed, 0.0..=24.0).suffix(" m/s"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.gravity") /* Gravity (g) */);
                *changed |= ui
                    .add(Slider::new(&mut cc.gravity, 2.0..=60.0).suffix(" m/s²"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.coyote_time") /* Coyote Time */);
                *changed |= ui
                    .add(Slider::new(&mut cc.coyote_time, 0.0..=0.45).suffix(" s"))
                    .changed();
                ui.end_row();

                ui.label(t("char_3c.jump_buffer") /* Jump Buffer */);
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
                RichText::new(t("char_3c.metrics_theory_title") /* Theoretical Level Design Metrics */)
                    .strong()
                    .color(theme::ACCENT_BLUE),
            );
            ui.add_space(3.0);
            egui::Grid::new("char_3c_theory_grid")
                .num_columns(2)
                .spacing([14.0, 4.0])
                .show(ui, |ui| {
                    ui.label(t("char_3c.metric.max_height") /* Max Jump Height (v0²/2g) */);
                    ui.label(RichText::new(format!("{:.2} m", theory_h)).monospace().strong());
                    ui.end_row();

                    ui.label(t("char_3c.metric.air_time") /* Full Airtime (2v0/g) */);
                    ui.label(RichText::new(format!("{:.2} s", theory_air)).monospace().strong());
                    ui.end_row();

                    ui.label(t("char_3c.metric.walk_span") /* Walk Jump Horizontal Span */);
                    ui.label(RichText::new(format!("{:.2} m", walk_span)).monospace().strong());
                    ui.end_row();

                    ui.label(t("char_3c.metric.sprint_span") /* Sprint Jump Horizontal Span */);
                    ui.label(
                        RichText::new(format!("{:.2} m", sprint_span))
                            .monospace()
                            .strong()
                            .color(theme::PLAY_GREEN),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.metric.step_slope") /* Step-Up / Max Slope */);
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
                    RichText::new(t("char_3c.metrics_live_title") /* Measured Runtime Telemetry */)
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
                        ui.label(t("char_3c.live.pos_yaw") /* Position / Yaw */);
                        ui.label(
                            RichText::new(format!(
                                "({:.2}, {:.2}, {:.2})  {:.0}°",
                                p[0], p[1], p[2], yaw
                            ))
                            .monospace(),
                        );
                        ui.end_row();
                    }
                    ui.label(t("char_3c.live.speed") /* Horiz / Peak Speed */);
                    ui.label(
                        RichText::new(format!(
                            "{:.2} m/s  (Peak {:.2} m/s)",
                            snap.horizontal_speed, snap.peak_horizontal_speed
                        ))
                        .monospace(),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.live.last_jump_h") /* Last Measured Jump Height */);
                    ui.label(
                        RichText::new(format!("{:.2} m", snap.last_jump_height))
                            .monospace()
                            .strong()
                            .color(Color32::from_rgb(130, 224, 255)),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.live.last_jump_d") /* Last Measured Jump Span */);
                    ui.label(
                        RichText::new(format!("{:.2} m", snap.last_jump_distance))
                            .monospace()
                            .strong()
                            .color(Color32::from_rgb(130, 255, 178)),
                    );
                    ui.end_row();

                    ui.label(t("char_3c.live.last_air") /* Last Airtime */);
                    ui.label(RichText::new(format!("{:.2} s", snap.last_air_time)).monospace());
                    ui.end_row();

                    ui.label(t("char_3c.live.timers") /* Coyote / Buffer Timers */);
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
    show_camera_debug: &mut bool,
    persist: bool,
    actions: &mut Character3CActions,
) {
    let Some((cam_id, cam_name, mut vc)) = linked_cam else {
        ui.label(
            RichText::new(t("char_3c.cam.none") /* No VirtualCameraComp found in scene. */)
                .color(theme::TEXT_MUTED),
        );
        return;
    };

    let mut cam_changed = false;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(tf("char_3c.cam.linked", &[("name", &cam_name)]) /* Linked Camera: {name} */)
                .strong()
                .color(theme::ACCENT_BLUE),
        );
        if ui
            .small_button(t("char_3c.select_btn") /* Select */)
            .clicked()
        {
            actions.select_entity = Some(cam_id);
        }
        ui.checkbox(
            show_camera_debug,
            t("char_3c.cam.show_guides") /* Cinemachine Guides */,
        );
        if ui
            .small_button(t("char_3c.cam.clear_trail") /* Clear Trail */)
            .clicked()
        {
            actions.clear_camera_trail = true;
        }
    });

    if let Some(tele) = host.active_camera_telemetry() {
        let clip_str = if tele.spring_arm_clipped {
            t("char_3c.cam.spring_clipped") /* CLIPPED */
        } else {
            t("char_3c.cam.spring_clear") /* CLEAR */
        };
        let dist_str = format!("{:.2}", tele.effective_distance);
        let fov_str = format!("{:.1}", tele.effective_fov_deg);
        ui.label(
            RichText::new(tf(
                "char_3c.cam.telemetry_line",
                &[("dist", &dist_str), ("fov", &fov_str), ("clip", &clip_str)],
            ) /* Live Dist: {dist}m | FOV: {fov}° | SpringArm: {clip} */)
            .size(10.5)
            .monospace()
            .color(if tele.spring_arm_clipped {
                theme::PAUSE_AMBER
            } else {
                theme::TEXT_SECONDARY
            }),
        );
    }

    // ── Camera 1-Click Presets (Project-defined first, then generic engine rigs) ──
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
                let mut body = CameraBodyMode::third_person_genshin(char_id.0);
                if let CameraBodyMode::ThirdPersonOrbit {
                    ref mut pivot_offset,
                    ref mut distance,
                    ref mut min_distance,
                    ref mut max_distance,
                    ref mut pitch_deg,
                    ref mut shoulder_offset,
                    ref mut speed_zoom_out,
                    ref mut speed_fov_boost,
                    ref mut dead_zone_size,
                    ref mut lookahead_time,
                    ..
                } = body
                {
                    *pivot_offset = preset.pivot_offset;
                    *distance = preset.distance;
                    *min_distance = preset.min_distance;
                    *max_distance = preset.max_distance;
                    *pitch_deg = preset.pitch_deg;
                    *shoulder_offset = preset.shoulder_offset;
                    *speed_zoom_out = preset.speed_zoom_out;
                    *speed_fov_boost = preset.speed_fov_boost;
                    if let Some(dz) = preset.dead_zone_size {
                        *dead_zone_size = dz;
                    }
                    if let Some(la) = preset.lookahead_time {
                        *lookahead_time = la;
                    }
                }
                vc.body = body;
                vc.lens.fov_y_deg = preset.fov_y_deg;
                cam_changed = true;
            }
        }
        if ui
            .small_button(t("char_3c.cam.preset_free_look") /* Free-Look Orbit */)
            .clicked()
        {
            vc.body = CameraBodyMode::third_person_genshin(char_id.0);
            vc.lens.fov_y_deg = 45.0;
            cam_changed = true;
        }
        if ui
            .small_button(t("char_3c.cam.preset_close_3c") /* Close 3C */)
            .clicked()
        {
            let mut body = CameraBodyMode::third_person_genshin(char_id.0);
            if let CameraBodyMode::ThirdPersonOrbit {
                ref mut pivot_offset,
                ref mut distance,
                ref mut min_distance,
                ref mut max_distance,
                ref mut pitch_deg,
                ref mut speed_zoom_out,
                ref mut speed_fov_boost,
                ..
            } = body
            {
                *pivot_offset = [0.0, 0.88, 0.0];
                *distance = 4.6;
                *min_distance = 1.8;
                *max_distance = 12.0;
                *pitch_deg = 15.0;
                *speed_zoom_out = 0.85;
                *speed_fov_boost = 4.5;
            }
            vc.body = body;
            vc.lens.fov_y_deg = 46.0;
            cam_changed = true;
        }
        if ui
            .small_button(t("char_3c.cam.preset_airy") /* Airy Follow */)
            .clicked()
        {
            vc.body = CameraBodyMode::third_person_short_hike(char_id.0);
            vc.lens.fov_y_deg = 43.0;
            cam_changed = true;
        }
        if ui
            .small_button(t("char_3c.cam.preset_ots") /* Over-Shoulder Aim */)
            .clicked()
        {
            let mut body = CameraBodyMode::third_person_genshin(char_id.0);
            if let CameraBodyMode::ThirdPersonOrbit {
                ref mut pivot_offset,
                ref mut distance,
                ref mut pitch_deg,
                ref mut shoulder_offset,
                ref mut dead_zone_size,
                ref mut lookahead_time,
                ..
            } = body
            {
                *pivot_offset = [0.0, 0.96, 0.0];
                *distance = 3.8;
                *pitch_deg = 10.0;
                *shoulder_offset = 0.62;
                *dead_zone_size = [0.02, 0.08, 0.02];
                *lookahead_time = 0.06;
            }
            vc.body = body;
            vc.lens.fov_y_deg = 42.0;
            cam_changed = true;
        }
    });

    ui.add_space(4.0);
    // ── Lens ──
    egui::CollapsingHeader::new(RichText::new(t("char_3c.cam.sec_lens") /* Lens & Framing */).strong())
        .default_open(true)
        .show(ui, |ui| {
            egui::Grid::new("char_3c_cam_lens_grid")
                .num_columns(2)
                .spacing([8.0, 5.0])
                .show(ui, |ui| {
                    ui.label(t("char_3c.cam.fov") /* FOV (°) */);
                    cam_changed |= ui
                        .add(Slider::new(&mut vc.lens.fov_y_deg, 22.0..=95.0).suffix(" °"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.roll") /* Roll (°) */);
                    cam_changed |= ui
                        .add(Slider::new(&mut vc.lens.roll_deg, -25.0..=25.0).suffix(" °"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.near_far") /* Near / Far Clip */);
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

    if let CameraBodyMode::ThirdPersonOrbit {
        ref mut pivot_offset,
        ref mut yaw_deg,
        ref mut pitch_deg,
        ref mut distance,
        ref mut min_distance,
        ref mut max_distance,
        ref mut min_pitch_deg,
        ref mut max_pitch_deg,
        ref mut mouse_sensitivity,
        ref mut zoom_speed,
        ref mut follow_damping,
        ref mut shoulder_offset,
        ref mut orbit_requires_rmb,
        ref mut damping_xyz,
        ref mut dead_zone_size,
        ref mut soft_zone_size,
        ref mut lookahead_time,
        ref mut lookahead_smoothing,
        ref mut lookahead_ignore_y,
        ref mut rig_top_scale,
        ref mut rig_bottom_scale,
        ref mut speed_zoom_out,
        ref mut speed_fov_boost,
        ref mut elevation_pull_back,
        ref mut auto_align_strength,
        ..
    } = vc.body
    {
        ui.add_space(4.0);
        egui::CollapsingHeader::new(
            RichText::new(t("char_3c.cam.sec_orbit") /* Orbit, Distance & Controls */).strong(),
        )
        .default_open(true)
        .show(ui, |ui| {
            egui::Grid::new("char_3c_cam_orbit_grid")
                .num_columns(2)
                .spacing([8.0, 5.0])
                .show(ui, |ui| {
                    ui.label(t("char_3c.cam.distance") /* Base Distance */);
                    cam_changed |= ui
                        .add(Slider::new(distance, 1.2..=24.0).suffix(" m"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.dist_range") /* Min / Max Distance */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(min_distance)
                                    .speed(0.1)
                                    .range(0.6..=15.0)
                                    .prefix("Min:"),
                            )
                            .changed();
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(max_distance)
                                    .speed(0.2)
                                    .range(2.0..=45.0)
                                    .prefix("Max:"),
                            )
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.pitch") /* Pitch Angle */);
                    cam_changed |= ui
                        .add(Slider::new(pitch_deg, -45.0..=82.0).suffix(" °"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.pitch_range") /* Min / Max Pitch */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(min_pitch_deg)
                                    .speed(1.0)
                                    .range(-75.0..=30.0)
                                    .prefix("Min:"),
                            )
                            .changed();
                        cam_changed |= ui
                            .add(
                                egui::DragValue::new(max_pitch_deg)
                                    .speed(1.0)
                                    .range(10.0..=86.0)
                                    .prefix("Max:"),
                            )
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.yaw") /* Initial Yaw */);
                    cam_changed |= ui
                        .add(Slider::new(yaw_deg, -180.0..=360.0).suffix(" °"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.pivot_offset") /* Pivot Offset (X,Y,Z) */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut pivot_offset[0]).speed(0.02).prefix("X:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut pivot_offset[1]).speed(0.02).prefix("Y:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut pivot_offset[2]).speed(0.02).prefix("Z:"))
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.shoulder") /* Shoulder Offset */);
                    cam_changed |= ui
                        .add(Slider::new(shoulder_offset, -1.5..=1.5).suffix(" m"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.mouse_sens") /* Mouse Sensitivity */);
                    cam_changed |= ui
                        .add(Slider::new(mouse_sensitivity, 0.04..=0.80))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.zoom_speed") /* Scroll Zoom Speed */);
                    cam_changed |= ui.add(Slider::new(zoom_speed, 0.1..=2.5)).changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.require_rmb") /* Require RMB to Orbit */);
                    cam_changed |= ui.checkbox(orbit_requires_rmb, "").changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.auto_align") /* Auto-Align Strength */);
                    cam_changed |= ui
                        .add(Slider::new(auto_align_strength, 0.0..=5.0))
                        .changed();
                    ui.end_row();
                });
        });

        ui.add_space(4.0);
        egui::CollapsingHeader::new(
            RichText::new(t("char_3c.cam.sec_cinemachine") /* Cinemachine Damping, Zones & Lookahead */).strong(),
        )
        .default_open(false)
        .show(ui, |ui| {
            egui::Grid::new("char_3c_cam_cm_grid")
                .num_columns(2)
                .spacing([8.0, 5.0])
                .show(ui, |ui| {
                    ui.label(t("char_3c.cam.follow_damping") /* Follow Damping Scale */);
                    cam_changed |= ui.add(Slider::new(follow_damping, 0.0..=25.0)).changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.damping_xyz") /* Per-Axis Damping */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut damping_xyz[0]).speed(0.2).range(0.0..=30.0).prefix("X:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut damping_xyz[1]).speed(0.2).range(0.0..=30.0).prefix("Y:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut damping_xyz[2]).speed(0.2).range(0.0..=30.0).prefix("Z:"))
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.dead_zone") /* Dead Zone (m) */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut dead_zone_size[0]).speed(0.02).range(0.0..=3.0).prefix("X:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut dead_zone_size[1]).speed(0.02).range(0.0..=3.0).prefix("Y:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut dead_zone_size[2]).speed(0.02).range(0.0..=3.0).prefix("Z:"))
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.soft_zone") /* Soft Zone (m) */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut soft_zone_size[0]).speed(0.04).range(0.0..=5.0).prefix("X:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut soft_zone_size[1]).speed(0.04).range(0.0..=5.0).prefix("Y:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(&mut soft_zone_size[2]).speed(0.04).range(0.0..=5.0).prefix("Z:"))
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.lookahead_time") /* Lookahead Time */);
                    cam_changed |= ui
                        .add(Slider::new(lookahead_time, 0.0..=1.2).suffix(" s"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.lookahead_smooth") /* Lookahead Smooth */);
                    cam_changed |= ui
                        .add(Slider::new(lookahead_smoothing, 0.5..=20.0))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.lookahead_ignore_y") /* Ignore Vertical Vel */);
                    cam_changed |= ui.checkbox(lookahead_ignore_y, "").changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.rig_scales") /* Bottom / Top Rig Scale */);
                    ui.horizontal(|ui| {
                        cam_changed |= ui
                            .add(egui::DragValue::new(rig_bottom_scale).speed(0.02).range(0.45..=1.8).prefix("Bot:"))
                            .changed();
                        cam_changed |= ui
                            .add(egui::DragValue::new(rig_top_scale).speed(0.02).range(0.6..=2.2).prefix("Top:"))
                            .changed();
                    });
                    ui.end_row();

                    ui.label(t("char_3c.cam.speed_zoom") /* Sprint Zoom Out */);
                    cam_changed |= ui
                        .add(Slider::new(speed_zoom_out, 0.0..=4.0).suffix(" m"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.speed_fov") /* Sprint FOV Boost */);
                    cam_changed |= ui
                        .add(Slider::new(speed_fov_boost, 0.0..=15.0).suffix(" °"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.elev_pullback") /* Elevation Pull-Back */);
                    cam_changed |= ui
                        .add(Slider::new(elevation_pull_back, 0.0..=1.2))
                        .changed();
                    ui.end_row();
                });
        });
    }

    // ── SpringArm Anti-Clipping ──
    ui.add_space(4.0);
    egui::CollapsingHeader::new(
        RichText::new(t("char_3c.cam.sec_spring_arm") /* SpringArm Obstacle Avoidance */).strong(),
    )
    .default_open(true)
    .show(ui, |ui| {
        let mut has_arm = vc.spring_arm.is_some();
        if ui
            .checkbox(&mut has_arm, t("char_3c.cam.spring_attached") /* Enable SpringArm Component */)
            .changed()
        {
            vc.spring_arm = if has_arm {
                Some(SpringArmConfig::default())
            } else {
                None
            };
            cam_changed = true;
        }
        if let Some(ref mut arm) = vc.spring_arm {
            egui::Grid::new("char_3c_spring_grid")
                .num_columns(2)
                .spacing([8.0, 5.0])
                .show(ui, |ui| {
                    ui.label(t("char_3c.enabled") /* Enabled */);
                    cam_changed |= ui.checkbox(&mut arm.enabled, "").changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.probe_radius") /* Probe Radius */);
                    cam_changed |= ui
                        .add(Slider::new(&mut arm.probe_radius, 0.05..=0.8).suffix(" m"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.min_dist") /* Min Pull-In Dist */);
                    cam_changed |= ui
                        .add(Slider::new(&mut arm.min_dist, 0.3..=3.0).suffix(" m"))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.pull_in_speed") /* Pull-In Speed */);
                    cam_changed |= ui
                        .add(Slider::new(&mut arm.pull_in_speed, 5.0..=80.0))
                        .changed();
                    ui.end_row();

                    ui.label(t("char_3c.cam.return_speed") /* Return Speed */);
                    cam_changed |= ui
                        .add(Slider::new(&mut arm.return_speed, 1.0..=25.0))
                        .changed();
                    ui.end_row();
                });
        }
    });

    if cam_changed {
        vc.sanitize();
        actions.patch_vcam = Some((cam_id, vc, persist));
    }
}

fn draw_brush_tab(
    ui: &mut egui::Ui,
    char_id: EntityId,
    brush_opt: Option<ElementBrushComp>,
    persist: bool,
    actions: &mut Character3CActions,
) {
    let Some(mut brush) = brush_opt else {
        ui.label(
            RichText::new(t("char_3c.brush.none") /* This character has no ElementBrushComp attached. */)
                .color(theme::TEXT_MUTED),
        );
        return;
    };

    let mut changed = false;

    ui.label(
        RichText::new(t("char_3c.brush.quick_element") /* Quick Dip Element */)
            .strong()
            .color(theme::ACCENT_BLUE),
    );
    ui.horizontal_wrapped(|ui| {
        let is_empty = brush.dipped_element == ElementType::Default;
        if ui
            .selectable_label(is_empty, t("char_3c.brush.empty") /* Empty */)
            .clicked()
        {
            brush.dipped_element = ElementType::Default;
            brush.charge = 0.0;
            changed = true;
        }
        for &elem in &[
            ElementType::Earth,
            ElementType::Water,
            ElementType::Fire,
            ElementType::Ice,
            ElementType::Wind,
            ElementType::Lightning,
            ElementType::Grass,
        ] {
            let selected = brush.dipped_element == elem;
            let col = elem_color32(elem);
            let txt = RichText::new(elem_short_label(elem))
                .color(if selected { Color32::WHITE } else { col })
                .strong();
            if ui.selectable_label(selected, txt).clicked() {
                brush.dipped_element = elem;
                brush.charge = brush.max_charge;
                changed = true;
            }
        }
    });

    ui.horizontal(|ui| {
        if ui
            .small_button(t("char_3c.brush.refill") /* Refill Full */)
            .clicked()
        {
            brush.charge = brush.max_charge;
            changed = true;
        }
        if ui
            .small_button(t("char_3c.brush.clear") /* Clear Brush */)
            .clicked()
        {
            brush.dipped_element = ElementType::Default;
            brush.charge = 0.0;
            changed = true;
        }
        let casts_left = if brush.cast_cost > 0.0 {
            (brush.charge / brush.cast_cost).floor() as i32
        } else {
            99
        };
        ui.label(
            RichText::new(tf("char_3c.brush.casts_left", &[("n", &casts_left)]) /* Casts left: {n} */)
                .monospace()
                .color(theme::TEXT_SECONDARY),
        );
    });

    ui.add_space(6.0);
    egui::Grid::new("char_3c_brush_grid")
        .num_columns(2)
        .spacing([8.0, 5.0])
        .show(ui, |ui| {
            ui.label(t("char_3c.brush.charge") /* Charge / Max */);
            ui.horizontal(|ui| {
                let max_c = brush.max_charge.max(1.0);
                changed |= ui.add(Slider::new(&mut brush.charge, 0.0..=max_c)).changed();
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut brush.max_charge)
                            .speed(2.0)
                            .range(10.0..=500.0)
                            .prefix("Max:"),
                    )
                    .changed();
            });
            ui.end_row();

            ui.label(t("char_3c.brush.cast_cost") /* Cast Cost */);
            changed |= ui.add(Slider::new(&mut brush.cast_cost, 1.0..=50.0)).changed();
            ui.end_row();

            ui.label(t("char_3c.brush.dip_range") /* Dip Range (m) */);
            changed |= ui
                .add(Slider::new(&mut brush.dip_range, 1.5..=20.0).suffix(" m"))
                .changed();
            ui.end_row();

            ui.label(t("char_3c.brush.cooldown") /* Cast Cooldown */);
            changed |= ui
                .add(Slider::new(&mut brush.cast_cooldown_sec, 0.05..=1.5).suffix(" s"))
                .changed();
            ui.end_row();

            ui.label(t("char_3c.brush.cast_speed") /* Projectile Speed */);
            changed |= ui
                .add(Slider::new(&mut brush.cast_speed, 4.0..=36.0).suffix(" m/s"))
                .changed();
            ui.end_row();

            ui.label(t("char_3c.brush.cast_gravity") /* Projectile Gravity */);
            changed |= ui
                .add(Slider::new(&mut brush.cast_gravity, 0.0..=30.0).suffix(" m/s²"))
                .changed();
            ui.end_row();

            let mut count_i32 = brush.projectile_count as i32;
            ui.label(t("char_3c.brush.proj_count") /* Burst Count */);
            if ui.add(Slider::new(&mut count_i32, 1..=12)).changed() {
                brush.projectile_count = count_i32.clamp(1, 12) as u8;
                changed = true;
            }
            ui.end_row();

            ui.label(t("char_3c.brush.proj_spread") /* Spread Angle */);
            changed |= ui
                .add(Slider::new(&mut brush.projectile_spread_deg, 0.0..=35.0).suffix(" °"))
                .changed();
            ui.end_row();

            ui.label(t("char_3c.brush.proj_radius") /* Splat Radius */);
            changed |= ui
                .add(Slider::new(&mut brush.projectile_radius, 0.08..=0.75).suffix(" m"))
                .changed();
            ui.end_row();

            ui.label(t("char_3c.brush.allow_default") /* Allow Dipping Default */);
            changed |= ui.checkbox(&mut brush.allow_dip_default, "").changed();
            ui.end_row();
        });

    if changed {
        brush.sanitize();
        actions.patch_brush = Some((char_id, brush, persist));
    }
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
    request_reload_cfg: &mut bool,
    actions: &mut Character3CActions,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(t("char_3c.bookmarks.heading") /* Scene Teleport Bookmarks */)
                .strong()
                .color(theme::ACCENT_BLUE),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button(t("char_3c.bookmarks.reload") /* Reload Config */)
                .on_hover_text(PROJECT_3C_CONFIG_URI)
                .clicked()
            {
                *request_reload_cfg = true;
            }
        });
    });
    ui.label(
        RichText::new(t("char_3c.bookmarks.hint") /* Jump directly to spawn or project-defined test bookmarks in Play mode. */)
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
            .button(format!(
                "[spawn] {}  ({:.1}, {:.1}, {:.1})",
                t("char_3c.bookmarks.spawn") /* Scene Spawn Point */,
                spawn_pos[0],
                spawn_pos[1],
                spawn_pos[2]
            ))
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
            RichText::new(t("char_3c.bookmarks.empty") /* No project bookmarks defined for this scene. Add entries in res://data/character_3c_presets.ron to enable 1-click teleports and GM tpZone completion. */)
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
    }

    if !is_playing {
        ui.add_space(6.0);
        if ui
            .button(
                RichText::new(t("char_3c.enter_play") /* Play Test */)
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
    fn project_3c_config_parses_ron_and_filters_bookmarks_by_scene() {
        let src = r#"(
            locomotion_presets: [
                (
                    name: "Custom Agile",
                    description: "Project preset",
                    move_speed: 4.8,
                    sprint_multiplier: 1.7,
                    acceleration: 50.0,
                    air_control: 0.5,
                    turn_speed_deg: 720.0,
                    jump_speed: 8.6,
                    gravity: 21.0,
                    max_slope_deg: 50.0,
                    step_height: 0.42,
                    ground_snap_dist: 0.28,
                    coyote_time: 0.14,
                    jump_buffer_time: 0.14,
                ),
            ],
            camera_presets: [
                (
                    name: "Close Cam",
                    fov_y_deg: 46.0,
                    pivot_offset: (0.0, 0.9, 0.0),
                    distance: 4.5,
                    min_distance: 1.8,
                    max_distance: 12.0,
                    pitch_deg: 15.0,
                ),
            ],
            bookmarks: [
                (key: "A", label: "Jump Tower", pos: (-10.0, 0.1, 8.0), scene: Some("gym.ron")),
                (key: "global", label: "Global Origin", pos: (0.0, 0.1, 0.0), scene: None),
                (key: "arena", label: "Arena", pos: (2.0, 0.1, -3.0), scene: Some("playground.ron")),
            ],
        )"#;
        let cfg = Project3CConfig::from_ron_str(src).expect("valid character_3c_presets.ron");
        assert_eq!(cfg.locomotion_presets.len(), 1);
        assert_eq!(cfg.camera_presets.len(), 1);
        let gym_bm = cfg.bookmarks_for_scene("res://scenes/gym.ron");
        assert_eq!(gym_bm.len(), 2);
        assert!(gym_bm.iter().any(|b| b.key == "A"));
        assert!(gym_bm.iter().any(|b| b.key == "global"));
        assert!(!gym_bm.iter().any(|b| b.key == "arena"));
    }
}
