//! Reusable Film-Pipeline Master Light Rig Presets (`.splax/memory/light_rigs/<id>.lightrig.json`).
//!
//! Enables Pixar / Houdini Solaris Master-to-Shot lighting propagation:
//! extracts all non-Lookdev Light entities + `RenderSettings` (Exposure, ACES/AgX ToneMap,
//! 32^3 Color Grading LUT, Volumetric Fog, GI, Bloom) into a portable JSON rig, and applies
//! it onto any target scene inside ONE undoable `CommandBus` transaction without touching geometry.

use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_command::{is_lighting_entity_in_world, is_lookdev_probe_in_world};
use engine_render_config::render_settings::RenderSettings;
use engine_ecs::world::{EntityBlueprint, GameWorld};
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

/// Portable Master Light Rig preset capturing lights + exposure/grading/fog/GI settings.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MasterLightRigPreset {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub created_at_secs: u64,
    /// Pure lighting entities (excludes temporary Lookdev probes and modeled geometry).
    pub lights: Vec<EntityBlueprint>,
    /// Authoritative look/grading/exposure/fog settings snapshot.
    pub render_settings: RenderSettings,
}

pub fn light_rigs_dir(workspace_root: &Path) -> PathBuf {
    workspace_root
        .join(".splax")
        .join("memory")
        .join("light_rigs")
}

fn sanitize_rig_id(raw: &str) -> String {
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
        "master_rig".to_string()
    } else {
        s
    }
}

/// Extract all pure Light entities (excluding Lookdev calibration spheres) + `RenderSettings`
/// from `world` into a portable `MasterLightRigPreset`.
pub fn extract_light_rig_from_world(
    world: &GameWorld,
    settings: &RenderSettings,
    id: impl Into<String>,
    name: impl Into<String>,
    description: impl Into<String>,
    tags: Vec<String>,
) -> MasterLightRigPreset {
    let mut lights = Vec::new();
    for &eid in world.entity_ids() {
        if is_lighting_entity_in_world(world, eid) && !is_lookdev_probe_in_world(world, eid) {
            if let Some(mut bp) = world.export_blueprint(eid) {
                // Decouple rig lights from source-scene entity parent IDs so rigs port cleanly across shots
                bp.parent = None;
                lights.push(bp);
            }
        }
    }
    MasterLightRigPreset {
        id: sanitize_rig_id(&id.into()),
        name: name.into(),
        description: description.into(),
        tags,
        created_at_secs: unix_now_secs(),
        lights,
        render_settings: settings.clone(),
    }
}

/// Build an atomic list of `EngineCommand`s (valid under `CapabilityScope::LightingAuthor`!)
/// that replaces existing scene Light entities with `preset.lights` and applies `preset.render_settings`
/// while keeping 100% of modeled geometry untouched.
pub fn build_apply_light_rig_commands(
    world: &GameWorld,
    preset: &MasterLightRigPreset,
) -> Vec<EngineCommand> {
    let mut cmds = Vec::new();
    // 1. Remove existing non-probe light entities
    for &eid in world.entity_ids() {
        if is_lighting_entity_in_world(world, eid) && !is_lookdev_probe_in_world(world, eid) {
            cmds.push(EngineCommand::DeleteEntity { id: eid });
        }
    }
    // 2. Spawn master rig lights
    for bp in &preset.lights {
        cmds.push(EngineCommand::SpawnEntity {
            blueprint: bp.clone(),
        });
    }
    // 3. Apply Lighting / Exposure / Color Management / Volumetric Fog / Sun / Ambient settings
    let s = &preset.render_settings;
    let patch = RenderSettingsPatch {
        sun_azimuth_deg: Some(s.sun_azimuth_deg),
        sun_elevation_deg: Some(s.sun_elevation_deg),
        sun_color_srgb: Some(s.sun_color_srgb),
        sun_intensity: Some(s.sun_intensity),
        relight_strength: Some(s.relight_strength),
        ambient_strength: Some(s.ambient_strength),
        background_srgb: Some(s.background_srgb),
        lighting: Some(s.lighting.clone()),
        color: Some(s.color.clone()),
        post: Some(s.post.clone()),
        volumetric_fog: Some(s.volumetric_fog.clone()),
        ..Default::default()
    };
    cmds.push(EngineCommand::SetRenderSettings { patch });
    cmds
}

pub fn save_light_rig(
    workspace_root: &Path,
    preset: &MasterLightRigPreset,
) -> Result<PathBuf, String> {
    let dir = light_rigs_dir(workspace_root);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating light_rigs dir '{}': {e}", dir.display()))?;
    let safe = sanitize_rig_id(&preset.id);
    let path = dir.join(format!("{safe}.lightrig.json"));
    let json = serde_json::to_string_pretty(preset)
        .map_err(|e| format!("Failed serializing MasterLightRigPreset: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("Failed writing '{}': {e}", path.display()))?;
    Ok(path)
}

pub fn load_light_rig(workspace_root: &Path, id: &str) -> Result<MasterLightRigPreset, String> {
    let safe = sanitize_rig_id(id);
    let path = light_rigs_dir(workspace_root).join(format!("{safe}.lightrig.json"));
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("Light rig preset '{safe}' not found ('{}'): {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("Failed parsing light rig '{}': {e}", path.display()))
}

pub fn list_light_rigs(workspace_root: &Path) -> Vec<MasterLightRigPreset> {
    let dir = light_rigs_dir(workspace_root);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if !name.ends_with(".lightrig.json") {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(&p) {
            if let Ok(rig) = serde_json::from_str::<MasterLightRigPreset>(&text) {
                out.push(rig);
            }
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}
