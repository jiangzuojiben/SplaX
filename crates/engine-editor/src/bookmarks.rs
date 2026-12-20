//! Shared project teleport bookmarks (`TeleportBookmarkDef`) for Runtime GM `tpZone`
//! and future REQ-08 Character 3C Tuner integration.
//!
//! Kept strictly inside `engine-editor` so core engine crates (L0–L3) stay untouched.

use engine_vfs::Vfs;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Primary project-relative VFS path shared with REQ-08 (`character_3c_presets.ron`).
pub const PROJECT_3C_CONFIG_URI: &str = "res://data/character_3c_presets.ron";
/// Optional standalone bookmark config fallback when a project has no 3C preset file.
pub const PROJECT_BOOKMARKS_URI: &str = "res://data/teleport_bookmarks.ron";

/// Project-owned scene teleport bookmark shared between GM `tpZone` and editor tools.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TeleportBookmarkDef {
    /// Short GM command key (e.g. `"A"`, `"plaza"`, `"boss"`) for `tpZone <key>`.
    pub key: String,
    /// Human-readable label shown in autocomplete descriptions and editor UI.
    pub label: String,
    /// Target world position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Optional facing yaw in degrees.
    #[serde(default)]
    pub yaw_deg: Option<f32>,
    /// Optional scene filename or URI substring filter (e.g. `"test_gym.ron"`).
    /// `None` makes the bookmark available in every scene of the project.
    #[serde(default)]
    pub scene: Option<String>,
}

impl TeleportBookmarkDef {
    /// Returns true if all coordinates are finite and `key` is non-empty.
    pub fn is_valid(&self) -> bool {
        !self.key.trim().is_empty() && self.pos.iter().all(|v| v.is_finite())
    }

    /// Returns true if this bookmark applies to `scene_uri` (case-insensitive filename/suffix match).
    pub fn matches_scene(&self, scene_uri: &str) -> bool {
        let Some(ref filter) = self.scene else {
            return true;
        };
        let filter_norm = filter.trim().replace('\\', "/").to_ascii_lowercase();
        if filter_norm.is_empty() {
            return true;
        }
        let uri_norm = scene_uri.trim().replace('\\', "/").to_ascii_lowercase();
        if uri_norm.is_empty() {
            return false;
        }
        uri_norm == filter_norm
            || uri_norm.ends_with(&format!("/{filter_norm}"))
            || uri_norm.ends_with(&filter_norm)
            || uri_norm.contains(&filter_norm)
    }
}

/// Partial RON/JSON envelope that extracts only `bookmarks`, ignoring unknown REQ-08 fields
/// such as `locomotion_presets` and `camera_presets`.
#[derive(Clone, Debug, Default, Deserialize)]
struct BookmarkFileEnvelope {
    #[serde(default)]
    bookmarks: Vec<TeleportBookmarkDef>,
}

/// Parse bookmarks from a RON (or JSON fallback) document string.
/// Unknown top-level fields (e.g. `locomotion_presets`, `camera_presets`) are safely ignored.
pub fn parse_bookmarks_str(src: &str) -> Result<Vec<TeleportBookmarkDef>, String> {
    let env = ron::from_str::<BookmarkFileEnvelope>(src)
        .or_else(|ron_err| {
            serde_json::from_str::<BookmarkFileEnvelope>(src)
                .map_err(|json_err| format!("RON: {ron_err}; JSON: {json_err}"))
        })?;
    Ok(env
        .bookmarks
        .into_iter()
        .filter(TeleportBookmarkDef::is_valid)
        .collect())
}

/// Filter a slice of bookmarks for the active `scene_uri`.
pub fn bookmarks_for_scene(
    bookmarks: &[TeleportBookmarkDef],
    scene_uri: &str,
) -> Vec<TeleportBookmarkDef> {
    bookmarks
        .iter()
        .filter(|b| b.is_valid() && b.matches_scene(scene_uri))
        .cloned()
        .collect()
}

/// Cached per-project bookmark loader for Studio panels and GM Console.
#[derive(Clone, Debug, Default)]
pub struct ProjectBookmarkCache {
    pub bookmarks: Vec<TeleportBookmarkDef>,
    loaded_project_root: Option<PathBuf>,
    loaded: bool,
    pub last_error: Option<String>,
}

impl ProjectBookmarkCache {
    /// Ensure bookmarks are loaded for the active project's VFS root.
    pub fn ensure_loaded(&mut self, vfs: &dyn Vfs) {
        let cur_root = vfs.project_root().map(|p| p.to_path_buf());
        if !self.loaded || self.loaded_project_root != cur_root {
            self.reload(vfs);
        }
    }

    /// Force reload bookmarks from `res://data/character_3c_presets.ron` or fallback
    /// `res://data/teleport_bookmarks.ron`. Missing files are valid and yield an empty list.
    pub fn reload(&mut self, vfs: &dyn Vfs) {
        self.loaded_project_root = vfs.project_root().map(|p| p.to_path_buf());
        self.loaded = true;
        self.last_error = None;

        for uri in [PROJECT_3C_CONFIG_URI, PROJECT_BOOKMARKS_URI] {
            if let Ok(src) = vfs.read_res_string(uri) {
                match parse_bookmarks_str(&src) {
                    Ok(list) => {
                        self.bookmarks = list;
                        self.last_error = None;
                    }
                    Err(err) => {
                        self.bookmarks.clear();
                        self.last_error = Some(format!("Failed to parse {uri}: {err}"));
                    }
                }
                return;
            }
        }
        self.bookmarks.clear();
    }

    /// Return bookmarks applicable to the currently active scene URI.
    pub fn active_for_scene(&self, scene_uri: &str) -> Vec<TeleportBookmarkDef> {
        bookmarks_for_scene(&self.bookmarks, scene_uri)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_character_3c_presets_envelope_ignoring_unknown_fields_and_filters_by_scene() {
        let src = r#"(
            locomotion_presets: [
                (name: "Crisp", move_speed: 6.0, jump_speed: 10.0),
            ],
            camera_presets: [
                (name: "Default", fov_y_deg: 55.0),
            ],
            bookmarks: [
                (key: "plaza", label: "Central Plaza", pos: (4.0, 0.2, -3.0), scene: Some("gym.ron")),
                (key: "global", label: "Global Origin", pos: (0.0, 1.0, 0.0)),
                (key: "arena", label: "Boss Arena", pos: (20.0, 0.0, 10.0), scene: Some("arena.ron")),
                (key: "bad_empty", label: "Empty", pos: (1.0, 2.0, 3.0)),
            ],
        )"#;

        let list = parse_bookmarks_str(src).expect("should parse RON ignoring extra fields");
        assert_eq!(list.len(), 4);

        let gym = bookmarks_for_scene(&list, "res://scenes/gym.ron");
        assert!(gym.iter().any(|b| b.key == "plaza"));
        assert!(gym.iter().any(|b| b.key == "global"));
        assert!(!gym.iter().any(|b| b.key == "arena"));
    }

    #[test]
    fn malformed_ron_returns_error_without_panic_and_non_finite_filtered() {
        assert!(parse_bookmarks_str("((( not valid ron").is_err());

        let bm = TeleportBookmarkDef {
            key: "nan_spot".into(),
            label: "Bad".into(),
            pos: [f32::NAN, 0.0, 0.0],
            yaw_deg: None,
            scene: None,
        };
        assert!(!bm.is_valid());
        assert!(bookmarks_for_scene(&[bm], "res://scenes/a.ron").is_empty());
    }
}
