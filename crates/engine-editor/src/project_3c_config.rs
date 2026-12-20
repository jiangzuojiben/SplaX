//! Project-owned Character 3C presets and scene teleport bookmarks loaded from
//! `res://data/character_3c_presets.ron`.
//!
//! Kept strictly UI-free (zero `egui`, zero `engine-element`, zero `engine-physics`) so both
//! the Character 3C Workbench (`character_3c_panel.rs`) and future tools such as the Runtime GM
//! Console (REQ-16 `tpZone` / `tpBookmark`) can share one single source of truth without
//! cross-panel coupling.

pub use crate::bookmarks::{PROJECT_3C_CONFIG_URI, TeleportBookmarkDef};
use engine_cinematics::{CameraAimMode, CameraBodyMode, VirtualCameraComp};
use engine_gameplay::CharacterControllerComp;
use engine_runtime::host::EngineHost;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

fn default_cam_speed_zoom() -> f32 {
    0.85
}
fn default_cam_speed_fov() -> f32 {
    4.5
}

/// Data-driven locomotion preset defined inside a game project's `res://data/character_3c_presets.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

impl LocomotionPresetDef {
    /// Apply this preset to `cc` and clamp/sanitize all numeric fields.
    pub fn apply_to(&self, cc: &mut CharacterControllerComp) {
        cc.move_speed = self.move_speed;
        cc.sprint_multiplier = self.sprint_multiplier;
        cc.acceleration = self.acceleration;
        cc.air_control = self.air_control;
        cc.turn_speed_deg = self.turn_speed_deg;
        cc.jump_speed = self.jump_speed;
        cc.gravity = self.gravity;
        cc.max_slope_deg = self.max_slope_deg;
        cc.step_height = self.step_height;
        cc.ground_snap_dist = self.ground_snap_dist;
        cc.coyote_time = self.coyote_time;
        cc.jump_buffer_time = self.jump_buffer_time;
        cc.sanitize();
    }
}

/// Data-driven camera preset defined inside a game project's `res://data/character_3c_presets.ron`.
///
/// Retains the full forward-compatible schema (including orbit/speed-zoom fields) so project files
/// work seamlessly with both `FollowTarget` + `LookAtTarget` on `master` and future orbit rigs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

impl CameraPresetDef {
    /// Apply this preset to a `VirtualCameraComp` targeting `char_id`, mapping polar
    /// `(distance, pitch_deg, shoulder_offset, pivot_offset)` onto `FollowTarget` + `LookAtTarget`
    /// while preserving existing damping / soft-zone preferences where applicable.
    pub fn apply_to_vcam(&self, char_id: u64, vc: &mut VirtualCameraComp) {
        let dist = if self.distance.is_finite() {
            self.distance.clamp(0.5, 60.0)
        } else {
            5.5
        };
        let pitch_rad = if self.pitch_deg.is_finite() {
            self.pitch_deg.clamp(-75.0, 82.0).to_radians()
        } else {
            20.0_f32.to_radians()
        };
        let shoulder = if self.shoulder_offset.is_finite() {
            self.shoulder_offset.clamp(-3.0, 3.0)
        } else {
            0.0
        };
        let pivot = [
            if self.pivot_offset[0].is_finite() {
                self.pivot_offset[0]
            } else {
                0.0
            },
            if self.pivot_offset[1].is_finite() {
                self.pivot_offset[1]
            } else {
                0.85
            },
            if self.pivot_offset[2].is_finite() {
                self.pivot_offset[2]
            } else {
                0.0
            },
        ];

        let horiz = dist * pitch_rad.cos();
        let vert = dist * pitch_rad.sin();
        let follow_offset = [pivot[0] + shoulder, pivot[1] + vert, pivot[2] + horiz];

        let (prev_damping, prev_world_space) = match vc.body {
            CameraBodyMode::FollowTarget {
                damping,
                world_space_offset,
                ..
            } => (damping, world_space_offset),
            _ => ([8.0, 8.0, 8.0], true),
        };
        vc.body = CameraBodyMode::FollowTarget {
            target_entity: char_id,
            offset: follow_offset,
            damping: prev_damping,
            world_space_offset: prev_world_space,
        };

        let (prev_dz, prev_sz, prev_aim_damp) = match vc.aim {
            CameraAimMode::LookAtTarget {
                dead_zone,
                soft_zone,
                damping,
                ..
            } => (dead_zone, soft_zone, damping),
            _ => ([0.08, 0.08], [0.35, 0.35], 10.0),
        };
        let dead_zone = self
            .dead_zone_size
            .map(|dz| [dz[0].clamp(0.0, 0.8), dz[1].clamp(0.0, 0.8)])
            .unwrap_or(prev_dz);
        let soft_zone = [prev_sz[0].max(dead_zone[0]), prev_sz[1].max(dead_zone[1])];
        vc.aim = CameraAimMode::LookAtTarget {
            target_entity: char_id,
            offset: pivot,
            dead_zone,
            soft_zone,
            damping: prev_aim_damp,
        };

        vc.lens.fov_y_deg = self.fov_y_deg;
        vc.sanitize();
    }
}

/// Optional project-owned 3C configuration file (`res://data/character_3c_presets.ron`).
/// Keeps game-specific character feel presets and level teleport coordinates strictly inside
/// the game project rather than hardcoded in the engine.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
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
        crate::bookmarks::bookmarks_for_scene(&self.bookmarks, scene_uri)
    }
}

/// Shared editor cache for `res://data/character_3c_presets.ron`, owned once by `EditorShell`.
#[derive(Clone, Debug, Default)]
pub struct Project3CConfigStore {
    pub config: Project3CConfig,
    loaded_project_root: Option<PathBuf>,
    loaded: bool,
    pub config_error: Option<String>,
}

impl Project3CConfigStore {
    /// Ensure `res://data/character_3c_presets.ron` is loaded for the currently open project.
    pub fn ensure_loaded(&mut self, host: &EngineHost) {
        let cur_root = host.project.vfs.project_root().map(|p| p.to_path_buf());
        if !self.loaded || self.loaded_project_root != cur_root {
            self.reload(host);
        }
    }

    /// Force reload `res://data/character_3c_presets.ron` from the active project's VFS.
    pub fn reload(&mut self, host: &EngineHost) {
        self.loaded_project_root = host.project.vfs.project_root().map(|p| p.to_path_buf());
        self.loaded = true;
        match host.project.vfs.read_res_string(PROJECT_3C_CONFIG_URI) {
            Ok(src) => match Project3CConfig::from_ron_str(&src) {
                Ok(cfg) => {
                    self.config = cfg;
                    self.config_error = None;
                }
                Err(err) => {
                    self.config = Project3CConfig::default();
                    self.config_error = Some(err);
                }
            },
            Err(_) => {
                // Optional config file: absence is completely valid for projects without custom presets.
                self.config = Project3CConfig::default();
                self.config_error = None;
            }
        }
    }

    /// Return bookmarks applicable to the host's currently loaded scene.
    pub fn active_bookmarks(&self, host: &EngineHost) -> Vec<TeleportBookmarkDef> {
        self.config.bookmarks_for_scene(&host.current_scene_uri)
    }

    /// Invalidate cached load state so the next frame reloads from VFS.
    pub fn invalidate(&mut self) {
        self.loaded = false;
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
                (key: "A", label: "Jump Tower", pos: (-10.0, 0.1, 8.0), scene: Some("GYM.RON")),
                (key: "sub", label: "Subfolder Match", pos: (1.0, 0.2, 3.0), scene: Some("scenes\\gym.ron")),
                (key: "global", label: "Global Origin", pos: (0.0, 0.1, 0.0), scene: None),
                (key: "arena", label: "Arena", pos: (2.0, 0.1, -3.0), scene: Some("playground.ron")),
            ],
        )"#;
        let cfg = Project3CConfig::from_ron_str(src).expect("valid character_3c_presets.ron");
        assert_eq!(cfg.locomotion_presets.len(), 1);
        assert_eq!(cfg.camera_presets.len(), 1);
        assert!((cfg.camera_presets[0].speed_zoom_out - 0.85).abs() < 1e-6);
        assert!((cfg.camera_presets[0].speed_fov_boost - 4.5).abs() < 1e-6);

        let gym_bm = cfg.bookmarks_for_scene("res://scenes/gym.ron");
        assert_eq!(gym_bm.len(), 3);
        assert!(gym_bm.iter().any(|b| b.key == "A"));
        assert!(gym_bm.iter().any(|b| b.key == "sub"));
        assert!(gym_bm.iter().any(|b| b.key == "global"));
        assert!(!gym_bm.iter().any(|b| b.key == "arena"));
    }

    #[test]
    fn project_3c_config_rejects_malformed_ron_without_panicking() {
        let err = Project3CConfig::from_ron_str("(bookmarks: [invalid").unwrap_err();
        assert!(err.contains(PROJECT_3C_CONFIG_URI));
    }

    #[test]
    fn presets_apply_and_sanitize_nan_safely() {
        let loco = LocomotionPresetDef {
            name: "Bad".into(),
            description: String::new(),
            move_speed: f32::NAN,
            sprint_multiplier: 99.0,
            acceleration: -5.0,
            air_control: 2.0,
            turn_speed_deg: 720.0,
            jump_speed: 8.5,
            gravity: 22.0,
            max_slope_deg: 50.0,
            step_height: 0.4,
            ground_snap_dist: 0.25,
            coyote_time: 0.12,
            jump_buffer_time: 0.12,
        };
        let mut cc = CharacterControllerComp::default();
        loco.apply_to(&mut cc);
        assert!(cc.move_speed.is_finite());
        assert!(cc.sprint_multiplier <= 4.0);
        assert!(cc.acceleration >= 1.0);
        assert!(cc.air_control <= 1.0);

        let cam = CameraPresetDef {
            name: "Over Shoulder".into(),
            description: String::new(),
            fov_y_deg: 44.0,
            pivot_offset: [0.0, 1.0, 0.0],
            distance: 4.0,
            min_distance: 1.5,
            max_distance: 10.0,
            pitch_deg: 30.0,
            shoulder_offset: 0.6,
            speed_zoom_out: 0.85,
            speed_fov_boost: 4.5,
            dead_zone_size: Some([0.04, 0.06, 0.04]),
            lookahead_time: Some(0.1),
        };
        let mut vc = VirtualCameraComp::default();
        cam.apply_to_vcam(7, &mut vc);
        assert!((vc.lens.fov_y_deg - 44.0).abs() < 1e-5);
        match vc.body {
            CameraBodyMode::FollowTarget {
                target_entity,
                offset,
                ..
            } => {
                assert_eq!(target_entity, 7);
                assert!((offset[0] - 0.6).abs() < 1e-4);
                assert!((offset[1] - 3.0).abs() < 1e-4); // 1.0 + 4.0 * sin(30deg)
            }
            other => panic!("Expected FollowTarget, got {other:?}"),
        }
        match vc.aim {
            CameraAimMode::LookAtTarget {
                target_entity,
                offset,
                dead_zone,
                ..
            } => {
                assert_eq!(target_entity, 7);
                assert_eq!(offset, [0.0, 1.0, 0.0]);
                assert_eq!(dead_zone, [0.04, 0.06]);
            }
            other => panic!("Expected LookAtTarget, got {other:?}"),
        }
    }
}
