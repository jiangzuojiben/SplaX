//! Portable Film DI Show Look Presets (`.splax/memory/color_looks/<id>.look.json`).
//!
//! Captures `ColorManagementSettings` (Working Space, Tonemapper, Film Curve, White Balance,
//! 4-Band Color Wheels, External `.cube` LUT URI/intensity/domain) plus optional optical
//! finishing `PostProcessSettings` (Halation/Bloom, Vignette, CA, Film Grain, Dither, DoF).
//! Applying a Show Look emits a SINGLE `SetRenderSettings` patch containing ONLY `color`
//! (and optional `post`), so it executes cleanly under `CapabilityScope::GradingAuthor`
//! without ever touching geometry or 3D lights!

use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_render_config::render_settings::{
    ColorManagementSettings, PostProcessSettings, RenderSettings,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

fn unix_now_secs() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
}

/// Reusable Show Look grading preset stored under `.splax/memory/color_looks/<id>.look.json`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ShowLookPreset {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub created_at_secs: u64,
    pub color: ColorManagementSettings,
    #[serde(default)]
    pub finishing_post: PostProcessSettings,
    #[serde(default = "default_true")]
    pub include_optical_finishing: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exported_cube_path: Option<String>,
}

fn default_true() -> bool {
    true
}

pub fn color_looks_dir(workspace_root: &Path) -> PathBuf {
    workspace_root
        .join(".splax")
        .join("memory")
        .join("color_looks")
}

fn sanitize_look_id(raw: &str) -> String {
    let s: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "show_look".to_string()
    } else {
        s
    }
}

/// Extract a portable `ShowLookPreset` from the scene's active `RenderSettings`.
pub fn extract_color_look_from_settings(
    settings: &RenderSettings,
    id: impl Into<String>,
    name: impl Into<String>,
    description: impl Into<String>,
    include_optical_finishing: bool,
    exported_cube_path: Option<String>,
    tags: Vec<String>,
) -> ShowLookPreset {
    ShowLookPreset {
        id: sanitize_look_id(&id.into()),
        name: name.into(),
        description: description.into(),
        tags,
        created_at_secs: unix_now_secs(),
        color: settings.color.clone(),
        finishing_post: settings.post.clone(),
        include_optical_finishing,
        exported_cube_path,
    }
}

/// Build a single `EngineCommand::SetRenderSettings` (100% compliant with `GradingAuthor`)
/// that applies `preset.color` (and optionally `preset.finishing_post`) without touching
/// geometry, 3D lights, sun, fog, or stylization settings.
pub fn build_apply_color_look_command(preset: &ShowLookPreset) -> EngineCommand {
    let patch = RenderSettingsPatch {
        color: Some(preset.color.clone()),
        post: if preset.include_optical_finishing {
            Some(preset.finishing_post.clone())
        } else {
            None
        },
        ..Default::default()
    };
    EngineCommand::SetRenderSettings { patch }
}

pub fn save_color_look(
    workspace_root: &Path,
    preset: &ShowLookPreset,
) -> Result<PathBuf, String> {
    let dir = color_looks_dir(workspace_root);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating color_looks dir '{}': {e}", dir.display()))?;
    let safe = sanitize_look_id(&preset.id);
    let path = dir.join(format!("{safe}.look.json"));
    let json = serde_json::to_string_pretty(preset)
        .map_err(|e| format!("Failed serializing ShowLookPreset: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("Failed writing '{}': {e}", path.display()))?;
    Ok(path)
}

pub fn load_color_look(workspace_root: &Path, id: &str) -> Result<ShowLookPreset, String> {
    let safe = sanitize_look_id(id);
    let path = color_looks_dir(workspace_root).join(format!("{safe}.look.json"));
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("Failed reading ShowLookPreset '{}': {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("Failed parsing ShowLookPreset '{}': {e}", path.display()))
}

pub fn list_color_looks(workspace_root: &Path) -> Vec<ShowLookPreset> {
    let dir = color_looks_dir(workspace_root);
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let is_look = p
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.ends_with(".look.json"))
            .unwrap_or(false);
        if !is_look {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(&p) {
            if let Ok(look) = serde_json::from_str::<ShowLookPreset>(&text) {
                out.push(look);
            }
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}
