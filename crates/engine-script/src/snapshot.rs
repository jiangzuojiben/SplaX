//! Target-independent scripting snapshots, backend descriptors, and safe module path normalization.

use engine_vfs::InputActionMap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path};

/// Active script execution backend compiled into `engine-script`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptBackendKind {
    /// Native / Mobile vendored C++20 Luau VM (`mlua` + `luau0-src`).
    MluaNative,
    /// WebAssembly browser bridge targeting official `luau_vm.wasm` sidecar (with JS shim fallback).
    WebLuauSidecar,
    /// Headless no-op fallback when scripting is disabled.
    Null,
}

/// Per-player read-only snapshot of Enhanced Input states pushed into `LuauRuntime` each tick.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlayerInputSnapshot {
    pub player_index: u8,
    pub active_scheme: String,
    pub active_contexts: Vec<engine_input::ActiveContextEntry>,
    pub actions: BTreeMap<String, engine_input::ActionRuntimeState>,
    pub prompts: HashMap<String, String>,
}

/// Complete tick snapshot of `EnhancedInputEngine` exposed to Luau `ctx.input.*`, `on_action`, and GAS.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EnhancedInputSnapshot {
    pub players: Vec<PlayerInputSnapshot>,
    pub frame_events: Vec<engine_input::ActionEvent>,
    pub rebind_state: engine_input::RebindListenState,
}

impl EnhancedInputSnapshot {
    pub fn from_engine(eng: &engine_input::EnhancedInputEngine) -> Self {
        let mut players = Vec::with_capacity(eng.players.len());
        let action_count = eng.asset.actions.len();
        for p in &eng.players {
            let mut prompts = HashMap::with_capacity(action_count);
            for act in eng.asset.actions.keys() {
                prompts.insert(act.clone(), p.binding_display(&eng.asset, act));
            }
            players.push(PlayerInputSnapshot {
                player_index: p.player_index,
                active_scheme: p.active_scheme.clone(),
                active_contexts: p.active_contexts.clone(),
                actions: p.actions.clone(),
                prompts,
            });
        }
        Self {
            players,
            frame_events: eng.frame_events.clone(),
            rebind_state: eng.rebind_state.clone(),
        }
    }

    pub fn player(&self, idx: u8) -> Option<&PlayerInputSnapshot> {
        self.players.get(idx as usize).or_else(|| self.players.first())
    }

    pub fn player_mut(&mut self, idx: u8) -> Option<&mut PlayerInputSnapshot> {
        let len = self.players.len();
        if len == 0 {
            return None;
        }
        let i = (idx as usize).min(len - 1);
        Some(&mut self.players[i])
    }
}

/// Live per-frame input, camera, viewport, UI-click & scene snapshot pushed by `EngineHost`
/// into `LuauRuntime` so `ctx.input.*`, `ctx.camera.*`, `ctx.ui.was_clicked`, and `ctx.scene.current`
/// stay synchronized across both Native `mlua` and Web Luau Sidecar runtimes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScriptRuntimeSnapshot {
    pub keys_just_released: HashSet<String>,
    pub mouse_pos: [f32; 2],
    pub mouse_delta: [f32; 2],
    pub mouse_wheel: f32,
    pub mouse_pressed: [bool; 3],
    pub mouse_just_pressed: [bool; 3],
    pub input_actions: InputActionMap,
    pub enhanced_input: EnhancedInputSnapshot,
    pub cvar_snapshot: HashMap<String, String>,
    pub profiler_stats: engine_debug::ProfilerStats,
    pub camera_eye: [f32; 3],
    pub camera_target: [f32; 3],
    pub camera_fov_deg: f32,
    pub viewport_size: [u32; 2],
    pub clicked_ui_nodes: Vec<String>,
    pub current_scene_uri: String,
    #[serde(default)]
    pub recent_element_reactions: Vec<engine_element::ReactionEventRecord>,
}

impl Default for ScriptRuntimeSnapshot {
    fn default() -> Self {
        Self {
            keys_just_released: HashSet::new(),
            mouse_pos: [0.0, 0.0],
            mouse_delta: [0.0, 0.0],
            mouse_wheel: 0.0,
            mouse_pressed: [false; 3],
            mouse_just_pressed: [false; 3],
            input_actions: InputActionMap::default(),
            enhanced_input: EnhancedInputSnapshot::default(),
            cvar_snapshot: HashMap::new(),
            profiler_stats: engine_debug::ProfilerStats::default(),
            camera_eye: [0.0, 2.0, 6.0],
            camera_target: [0.0, 0.0, 0.0],
            camera_fov_deg: 45.0,
            viewport_size: [640, 360],
            clicked_ui_nodes: Vec::new(),
            current_scene_uri: String::new(),
            recent_element_reactions: Vec::new(),
        }
    }
}

/// Normalize & validate a Luau module path (`"behaviors/player.luau"` -> `"behaviors/player"`),
/// rejecting `..` traversal, NUL bytes, absolute paths, or Windows drive prefixes.
pub fn normalize_module_name(raw: &str) -> Result<String, String> {
    if raw.contains('\0') {
        return Err("Null byte forbidden in script module path".to_string());
    }
    let trimmed = raw.trim().replace('\\', "/");
    let lower = trimmed.to_ascii_lowercase();
    let stripped = if lower.ends_with(".luau") {
        &trimmed[..trimmed.len() - 5]
    } else if lower.ends_with(".lua") {
        &trimmed[..trimmed.len() - 4]
    } else {
        &trimmed
    };
    if stripped.is_empty() {
        return Err("Empty Luau module path".to_string());
    }
    let path = Path::new(stripped);
    if path.is_absolute() {
        return Err(format!("Absolute script paths are forbidden: '{raw}'"));
    }
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(os) => {
                let s = os.to_string_lossy();
                if s.contains(':') {
                    return Err(format!("Invalid script module segment: '{raw}'"));
                }
                parts.push(s.into_owned());
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Path traversal forbidden in script module: '{raw}'"));
            }
        }
    }
    if parts.is_empty() {
        return Err(format!("Invalid script module path: '{raw}'"));
    }
    Ok(parts.join("/"))
}
