//! WebAssembly Luau Sidecar Runtime (`#[cfg(not(feature = "mlua-native"))]`).
//!
//! Bridges `EngineHost` on `wasm32-unknown-unknown` to the browser's official `luau_vm.wasm`
//! sidecar (registered at `globalThis.__splaxLuauBridge` by `luau_bridge.js`), exchanging
//! compact JSON frame snapshots & `ScriptStepOutput` command lists in a single WASM↔JS call per tick.

use crate::commands::{
    MAX_POSE_BATCH_BONES, ScriptAudioAction, ScriptBusEvent, ScriptCameraAction,
    ScriptContactAction, ScriptLogEntry, ScriptLogLevel, ScriptSceneAction, ScriptSequenceAction,
    ScriptStepOutput, ScriptVfxAction, ScriptWindAction,
};
use crate::snapshot::{ScriptBackendKind, ScriptRuntimeSnapshot, normalize_module_name};
use engine_anim::{AnimPlayerComp, BonePoseOverride, PoseOverrideMode, SkeletonComp};
use engine_ecs::components::{EntityId, Name, ScriptComp, Tags, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_gameplay::TriggerEvent;
use engine_gas::{
    EffectApplyResult, GameplayCueEvent, GameplayEffectDef, GameplayEvent, GameplayTag,
};
use engine_vfs::Vfs;
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

const MAX_WEB_PENDING_EVENTS_PER_TICK: usize = 128;
const MAX_WEB_PENDING_EVENTS_QUEUE: usize = 256;
const DEFAULT_WEB_MEMORY_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_WEB_INTERRUPT_LIMIT: u64 = 200_000;
const DEFAULT_WEB_MAX_STEP_MS: u32 = 50;

fn parse_pose_mode_strict(mode: Option<&str>) -> Option<PoseOverrideMode> {
    match mode {
        None => Some(PoseOverrideMode::Replace),
        Some(s) => match s.trim().to_ascii_lowercase().as_str() {
            "replace" | "override" => Some(PoseOverrideMode::Replace),
            "additive" | "add" => Some(PoseOverrideMode::Additive),
            _ => None,
        },
    }
}

#[derive(Serialize)]
struct SidecarBoneDto {
    name: String,
    pos: [f32; 3],
    rot_deg: [f32; 3],
    forward: [f32; 3],
    up: [f32; 3],
}

#[derive(Serialize)]
struct SidecarEntityDto {
    id: u64,
    active: bool,
    name: String,
    tags: Vec<String>,
    children: Vec<u64>,
    pos: [f32; 3],
    rot_deg: [f32; 3],
    scale: [f32; 3],
    script_path: Option<String>,
    params: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    surface_material: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skeleton_bones: Option<Vec<SidecarBoneDto>>,
}

#[derive(Serialize)]
struct SidecarTickPayload<'a> {
    phase: &'a str,
    dt: f32,
    sim_time: f32,
    keys_pressed: &'a HashSet<String>,
    keys_just_pressed: &'a HashSet<String>,
    snapshot: &'a ScriptRuntimeSnapshot,
    autoloads: &'a [String],
    entities: Vec<SidecarEntityDto>,
    extra: serde_json::Value,
}

#[derive(Deserialize, Default)]
struct SidecarCommandResult {
    #[serde(default)]
    logs: Vec<SidecarLogDto>,
    /// Parsed per-command so one malformed command or unknown `op` never drops valid sibling commands!
    #[serde(default)]
    commands: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct SidecarLogDto {
    #[serde(default)]
    level: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    message: String,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum SidecarCmdDto {
    SetPos { entity: u64, pos: [f32; 3] },
    Translate { entity: u64, delta: [f32; 3] },
    SetRot { entity: u64, rot_deg: [f32; 3] },
    SetScale { entity: u64, scale: [f32; 3] },
    SetUiText { node_id: String, text: String },
    SetUiProgress { node_id: String, value: f32 },
    SetUiVisible { node_id: String, visible: bool },
    SpawnPrefab { uri: String, pos: Option<[f32; 3]>, name: Option<String> },
    LoadScene { uri: String },
    ReloadScene,
    BusEmit { topic: String, payload: serde_json::Value },
    AudioPlay { event: String, entity: Option<u64> },
    VfxSpawn { recipe: String, pos: [f32; 3], normal: Option<[f32; 3]> },
    CameraShake { amplitude: f32, duration: f32, frequency: Option<f32> },
    CameraSetPose { entity: Option<u64>, pos: [f32; 3], rot_deg: Option<[f32; 3]> },
    CameraLookAt { entity: Option<u64>, target: [f32; 3] },
    CameraSetFov { entity: Option<u64>, fov_deg: f32 },
    CameraSetVirtualPose {
        entity: u64,
        eye: [f32; 3],
        target: [f32; 3],
        #[serde(default)]
        fov_y_deg: Option<f32>,
        #[serde(default)]
        roll_deg: Option<f32>,
    },
    CameraSetMoveBasisYaw {
        #[serde(default)]
        yaw_deg: Option<f32>,
    },
    SetCursorLocked { locked: bool },
    ArmCursorCaptureOnNextClick { armed: bool },
    SequencePlay { entity: u64 },
    SequenceStop { entity: u64 },
    DestroyEntity { entity: u64 },
    WindImpulse { pos: [f32; 3], dir: [f32; 3], strength: f32, radius: f32 },
    WindTarget { target: Option<[f32; 3]> },
    AnimPlay { entity: u64, clip: String, #[serde(default)] looping: bool },
    AnimSetParam { entity: u64, param: String, value: f32 },
    AnimSetBonePose {
        entity: u64,
        bone: String,
        #[serde(default)]
        pos: Option<[f32; 3]>,
        #[serde(default)]
        rot_deg: Option<[f32; 3]>,
        #[serde(default)]
        scale: Option<[f32; 3]>,
        #[serde(default)]
        mode: Option<String>,
        #[serde(default)]
        weight: Option<f32>,
    },
    AnimSetPoseBatch {
        entity: u64,
        entries: Vec<SidecarBonePoseEntryDto>,
    },
    AnimClearBonePose {
        entity: u64,
        #[serde(default)]
        bone: Option<String>,
    },
    AnimSetAimTarget {
        entity: u64,
        aim_name: String,
        target_world: [f32; 3],
        #[serde(default)]
        weight: Option<f32>,
        #[serde(default)]
        enabled: Option<bool>,
    },
    AnimSetIkTarget {
        entity: u64,
        ik_name: String,
        target_world: [f32; 3],
        #[serde(default)]
        weight: Option<f32>,
        #[serde(default)]
        enabled: Option<bool>,
    },
    AnimSetQuantizeFps {
        entity: u64,
        #[serde(default)]
        fps: Option<f32>,
    },
    AnimSquashStretch {
        entity: u64,
        scale_y: f32,
        #[serde(default)]
        duration: Option<f32>,
    },
    ContactEmit {
        event: engine_contact::ContactEvent,
    },
    ContactMountMatrix {
        layer: String,
        #[serde(default)]
        uri: Option<String>,
        #[serde(default)]
        asset: Option<engine_contact::ContactMatrixAsset>,
        #[serde(default)]
        priority: Option<i32>,
    },
    ContactUnmountMatrix {
        layer: String,
    },
    ContactSetRule {
        layer: String,
        rule: engine_contact::ContactRule,
        #[serde(default)]
        priority: Option<i32>,
    },
    ContactSetSurfaceParent {
        layer: String,
        child: String,
        parent: String,
        #[serde(default)]
        priority: Option<i32>,
    },
    #[serde(alias = "render_mount_graph")]
    RenderLoadGraph { uri: String },
    RenderSetEnabled { name: String, enabled: bool },
    RenderSetParam { graph: String, buffer: String, values: Vec<f32> },
    RenderApplyLightingPreset { uri_or_json: String },
    RenderSetLodBias { bias: f32 },
    RenderSetForcedLod { #[serde(default)] level: Option<u8> },
    RenderSetHlodEnabled { enabled: bool },
    SetGroupActive { tag: String, active: bool },
    TextureCreate { name: String, width: u32, height: u32, format: String },
    TextureDrawTextGrid {
        name: String,
        cols: u32,
        rows: u32,
        #[serde(default)]
        text: String,
        #[serde(default)]
        lines: Vec<String>,
        #[serde(default)]
        fg: [u8; 4],
        #[serde(default)]
        bg: [u8; 4],
    },
    SplatUpdateRange {
        entity: u64,
        offset: u32,
        splats: Vec<serde_json::Value>,
    },
    SplatSetActiveCount {
        entity: u64,
        count: u32,
    },
}

#[derive(Deserialize)]
struct SidecarBonePoseEntryDto {
    bone: String,
    #[serde(default)]
    pos: Option<[f32; 3]>,
    #[serde(default)]
    rot_deg: Option<[f32; 3]>,
    #[serde(default)]
    scale: Option<[f32; 3]>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    weight: Option<f32>,
}

/// Web-portable `LuauRuntime` backed by the browser `luau_vm.wasm` sidecar (Option 1A).
pub struct LuauRuntime {
    pub scripts_root: PathBuf,
    vfs: Option<Arc<dyn Vfs>>,
    scripts_dir_rel: String,
    rng_seed: u64,
    hot_reload_enabled: bool,
    inline_modules: HashMap<String, String>,
    registered_in_sidecar: HashSet<String>,
    cue_handler_modules: Vec<String>,
    autoload_modules: Vec<String>,
    initialized_entities: HashSet<EntityId>,
    runtime_snapshot: ScriptRuntimeSnapshot,
    contact_registry: Option<Arc<engine_contact::ContactMatrixRegistry>>,
    last_synced_contact_version: u64,
    audio_backend_label: String,
    audio_bus_peaks_db: HashMap<String, f32>,
    pending_events: Vec<GameplayEvent>,
    next_audio_playing_id: u32,
    memory_limit_bytes: Cell<usize>,
    interrupt_limit: Cell<u64>,
    max_step_ms: Cell<u32>,
    pub logs: Vec<ScriptLogEntry>,
}

impl LuauRuntime {
    pub fn new(scripts_root: impl Into<PathBuf>) -> Result<Self, String> {
        Ok(Self {
            scripts_root: scripts_root.into(),
            vfs: None,
            scripts_dir_rel: "scripts".to_string(),
            rng_seed: 1337,
            hot_reload_enabled: false,
            inline_modules: HashMap::new(),
            registered_in_sidecar: HashSet::new(),
            cue_handler_modules: Vec::new(),
            autoload_modules: Vec::new(),
            initialized_entities: HashSet::new(),
            runtime_snapshot: ScriptRuntimeSnapshot::default(),
            contact_registry: None,
            last_synced_contact_version: u64::MAX,
            audio_backend_label: "WebAudio".to_string(),
            audio_bus_peaks_db: HashMap::new(),
            pending_events: Vec::new(),
            next_audio_playing_id: 1,
            memory_limit_bytes: Cell::new(DEFAULT_WEB_MEMORY_LIMIT_BYTES),
            interrupt_limit: Cell::new(DEFAULT_WEB_INTERRUPT_LIMIT),
            max_step_ms: Cell::new(DEFAULT_WEB_MAX_STEP_MS),
            logs: Vec::new(),
        })
    }

    pub fn backend_kind(&self) -> ScriptBackendKind {
        #[cfg(all(target_arch = "wasm32", feature = "web-luau-sidecar"))]
        {
            ScriptBackendKind::WebLuauSidecar
        }
        #[cfg(not(all(target_arch = "wasm32", feature = "web-luau-sidecar")))]
        {
            ScriptBackendKind::Null
        }
    }

    pub fn set_scripts_root(&mut self, new_root: PathBuf) {
        self.scripts_root = new_root;
        self.registered_in_sidecar.clear();
    }

    pub fn set_vfs(&mut self, vfs: Option<Arc<dyn Vfs>>, scripts_dir_rel: impl Into<String>) {
        let rel = scripts_dir_rel.into().trim_matches('/').to_string();
        self.vfs = vfs;
        self.scripts_dir_rel = if rel.is_empty() {
            "scripts".to_string()
        } else {
            rel
        };
        self.registered_in_sidecar.clear();
    }

    pub fn set_hot_reload_enabled(&mut self, enabled: bool) {
        self.hot_reload_enabled = enabled;
    }

    pub fn set_memory_limit_bytes(&self, bytes: usize) {
        self.memory_limit_bytes
            .set(bytes.clamp(64 * 1024, 256 * 1024 * 1024));
    }

    pub fn set_rng_seed(&mut self, seed: u64) {
        self.rng_seed = seed;
    }

    pub fn clear_inline_modules(&mut self) {
        self.inline_modules.clear();
        self.registered_in_sidecar.clear();
    }

    pub fn clear_cue_handler_modules(&mut self) {
        self.cue_handler_modules.clear();
    }

    pub fn set_runtime_snapshot(&mut self, snapshot: ScriptRuntimeSnapshot) {
        self.runtime_snapshot = snapshot;
    }

    pub fn set_autoload_modules(&mut self, modules: &[String]) {
        self.autoload_modules.clear();
        for m in modules {
            if let Ok(norm) = normalize_module_name(m) {
                if !self.autoload_modules.contains(&norm) {
                    self.autoload_modules.push(norm);
                }
            }
        }
    }

    pub fn autoload_modules(&self) -> &[String] {
        &self.autoload_modules
    }

    pub fn set_audio_telemetry(
        &mut self,
        backend_label: impl Into<String>,
        bus_peaks_db: HashMap<String, f32>,
    ) {
        self.audio_backend_label = backend_label.into();
        self.audio_bus_peaks_db = bus_peaks_db;
    }

    pub fn set_spatial_query_factory(&mut self, _factory: Option<crate::spatial::SpatialQueryFactory>) {}

    pub fn set_interrupt_limit(&self, limit: u64) {
        self.interrupt_limit.set(limit.clamp(1_000, 10_000_000));
    }

    pub fn register_inline_module(
        &mut self,
        module_name: impl Into<String>,
        source: impl Into<String>,
    ) {
        if let Ok(norm) = normalize_module_name(&module_name.into()) {
            let src = source.into();
            self.inline_modules.insert(norm.clone(), src.clone());
            self.push_module_to_sidecar(&norm, &src);
        }
    }

    pub fn register_cue_handler_module(&mut self, module_name: impl Into<String>) {
        if let Ok(norm) = normalize_module_name(&module_name.into()) {
            if !self.cue_handler_modules.contains(&norm) {
                self.cue_handler_modules.push(norm);
            }
        }
    }

    pub fn check_syntax(&self, source: &str, chunk_name: &str) -> Result<(), String> {
        #[cfg(all(target_arch = "wasm32", feature = "web-luau-sidecar"))]
        {
            if let Some(err) = Self::call_sidecar_check_syntax(source, chunk_name) {
                return Err(err);
            }
        }
        crate::aot_js::transpile_luau_module_to_js(chunk_name, source).map(|_| ())
    }

    pub fn reset_for_play(&mut self) {
        self.reset_for_play_with_seed(self.rng_seed);
    }

    pub fn reset_for_play_with_seed(&mut self, seed: u64) {
        self.rng_seed = seed;
        self.initialized_entities.clear();
        self.pending_events.clear();
        self.registered_in_sidecar.clear();
        self.next_audio_playing_id = 1;
        self.call_sidecar_reset(false, seed);
    }

    pub fn reset_for_scene_transition(&mut self) {
        self.initialized_entities.clear();
        self.pending_events.clear();
        self.call_sidecar_reset(true, self.rng_seed);
    }

    pub fn reload_all(&mut self) -> Result<usize, String> {
        let count = self.registered_in_sidecar.len();
        self.registered_in_sidecar.clear();
        Ok(count)
    }

    pub fn reload_module(&mut self, module_name: &str) -> Result<(), String> {
        let norm = normalize_module_name(module_name)?;
        self.registered_in_sidecar.remove(&norm);
        Ok(())
    }

    pub fn poll_hot_reload(&mut self) -> Vec<String> {
        Vec::new()
    }

    pub fn poll_hot_reload_now(&mut self) -> Vec<String> {
        Vec::new()
    }

    pub fn running_task_count(&self) -> usize {
        0
    }

    pub fn send_gameplay_event(&mut self, event: GameplayEvent) {
        if self.pending_events.len() >= MAX_WEB_PENDING_EVENTS_QUEUE {
            let overflow = self.pending_events.len() + 1 - MAX_WEB_PENDING_EVENTS_QUEUE;
            self.pending_events.drain(0..overflow);
            if self.logs.len() < 16 {
                self.push_log(
                    ScriptLogLevel::Warn,
                    "web_sidecar",
                    format!("Web pending gameplay event queue reached cap ({MAX_WEB_PENDING_EVENTS_QUEUE}); dropped oldest {overflow} event(s)"),
                );
            }
        }
        self.pending_events.push(event);
    }

    pub fn pending_event_count(&self) -> usize {
        self.pending_events.len()
    }

    pub fn logs(&self) -> &[ScriptLogEntry] {
        &self.logs
    }

    pub fn push_log(&mut self, level: ScriptLogLevel, source: impl Into<String>, message: String) {
        let src = source.into();
        let hub_level = match level {
            ScriptLogLevel::Info => engine_debug::LogLevel::Info,
            ScriptLogLevel::Warn => engine_debug::LogLevel::Warn,
            ScriptLogLevel::Error => engine_debug::LogLevel::Error,
        };
        engine_debug::global_log_hub().push_structured(
            hub_level,
            engine_debug::LogCategory::Script,
            None,
            src.clone(),
            message.clone(),
            None,
            None,
            None,
        );
        if self.logs.len() >= 256 {
            self.logs.remove(0);
        }
        self.logs.push(ScriptLogEntry {
            level,
            source: src,
            message,
        });
    }

    pub fn apply_effect_with_custom_calc(
        &mut self,
        world: &mut GameWorld,
        source: EntityId,
        target: EntityId,
        def: GameplayEffectDef,
        set_by_caller: BTreeMap<String, f32>,
    ) -> Result<EffectApplyResult, String> {
        let source_attrs = world
            .get_comp::<engine_gas::AbilitySystemComp>(source)
            .map(|a| a.attributes.clone());
        let te = world
            .hecs_entity(target)
            .ok_or_else(|| format!("Target entity #{} not found", target.0))?;
        let mut asc = world
            .ecs
            .get::<&mut engine_gas::AbilitySystemComp>(te)
            .map_err(|_| format!("Target entity #{} has no AbilitySystemComp", target.0))?;
        Ok(asc.apply_effect(
            def,
            source.0,
            target.0,
            source_attrs.as_ref(),
            set_by_caller,
            &[],
        ))
    }

    pub fn try_activate_ability(
        &mut self,
        world: &mut GameWorld,
        owner: EntityId,
        ability_id: &str,
        _target: Option<EntityId>,
        _sim_time: f32,
    ) -> Result<(u64, ScriptStepOutput), String> {
        let oe = world
            .hecs_entity(owner)
            .ok_or_else(|| format!("Owner entity #{} not found", owner.0))?;
        let mut asc = world
            .ecs
            .get::<&mut engine_gas::AbilitySystemComp>(oe)
            .map_err(|_| format!("Owner entity #{} has no AbilitySystemComp", owner.0))?;
        let (handle, _) = asc.begin_ability_activation(ability_id, _target.map(|t| t.0))?;
        let _ = asc.commit_ability(ability_id, owner.0);
        let _ = asc.end_ability(handle);
        Ok((handle, ScriptStepOutput::default()))
    }

    pub fn cancel_handles(
        &mut self,
        _world: &mut GameWorld,
        _owner: EntityId,
        _handles: &[u64],
        _sim_time: f32,
    ) -> ScriptStepOutput {
        ScriptStepOutput::default()
    }

    pub fn cancel_abilities_with_tags(
        &mut self,
        _world: &mut GameWorld,
        _owner: EntityId,
        _tags: &[GameplayTag],
        _sim_time: f32,
    ) -> (usize, ScriptStepOutput) {
        (0, ScriptStepOutput::default())
    }

    fn resolve_module_source(&self, norm: &str) -> Option<String> {
        if let Some(src) = self.inline_modules.get(norm) {
            return Some(src.clone());
        }
        if let Some(vfs) = &self.vfs {
            for ext in ["luau", "lua"] {
                let uri = format!("res://{}/{norm}.{ext}", self.scripts_dir_rel);
                if let Ok(txt) = vfs.read_res_string(&uri) {
                    return Some(txt);
                }
            }
        }
        None
    }

    fn ensure_modules_synced(&mut self, world: &GameWorld) {
        let mut needed: Vec<String> = self.autoload_modules.clone();
        for &id in world.entity_ids() {
            if let Some(sc) = world.get_comp::<ScriptComp>(id) {
                if sc.enabled && !sc.script_path.trim().is_empty() {
                    if let Ok(norm) = normalize_module_name(&sc.script_path) {
                        if !needed.contains(&norm) {
                            needed.push(norm);
                        }
                    }
                }
            }
        }
        for norm in needed {
            if !self.registered_in_sidecar.contains(&norm) {
                if let Some(src) = self.resolve_module_source(&norm) {
                    self.push_module_to_sidecar(&norm, &src);
                    self.registered_in_sidecar.insert(norm);
                }
            }
        }
    }

    fn collect_entities(&self, world: &GameWorld) -> Vec<SidecarEntityDto> {
        world
            .entity_ids()
            .iter()
            .copied()
            .map(|id| {
                let active = world.is_effective_active(id);
                let tf = world
                    .get_comp::<Transform>(id)
                    .map(|r| (*r).clone())
                    .unwrap_or_default();
                let sc = world.get_comp::<ScriptComp>(id);
                let (script_path, params) = match sc {
                    Some(s) if s.enabled && !s.script_path.trim().is_empty() => (
                        normalize_module_name(&s.script_path).ok(),
                        serde_json::to_value(&s.params).unwrap_or(serde_json::Value::Null),
                    ),
                    _ => (None, serde_json::Value::Null),
                };
                let name = world
                    .get_comp::<Name>(id)
                    .map(|n| n.0.clone())
                    .unwrap_or_default();
                let tags = world
                    .get_comp::<Tags>(id)
                    .map(|t| t.0.clone())
                    .unwrap_or_default();
                let children: Vec<u64> = world.children_of(id).into_iter().map(|c| c.0).collect();
                let world_pos = world
                    .get_comp::<engine_ecs::components::GlobalTransform>(id)
                    .map(|g| g.0.transform_point3(glam::Vec3::ZERO).to_array())
                    .unwrap_or(tf.pos);
                let surface_material = world
                    .hecs_entity(id)
                    .and_then(|e| {
                        if let Ok(sm) = world.ecs.get::<&engine_contact::SurfaceMaterialComp>(e) {
                            let s = sm.material.trim();
                            if !s.is_empty() {
                                return Some(s.to_ascii_lowercase());
                            }
                        }
                        if let Ok(pm) = world.ecs.get::<&engine_splat::PixelMaterialComp>(e) {
                            if let Some(ref s) = pm.surface_material {
                                let t = s.trim();
                                if !t.is_empty() {
                                    return Some(t.to_ascii_lowercase());
                                }
                            }
                            if let Some((thr, surf)) = self
                                .contact_registry
                                .as_deref()
                                .and_then(|reg| reg.metallic_fallback())
                            {
                                if pm.metallic >= thr {
                                    return Some(surf.to_string());
                                }
                            }
                        }
                        None
                    });
                let skeleton_bones = world
                    .hecs_entity(id)
                    .and_then(|e| {
                        let sk = world.ecs.get::<&SkeletonComp>(e).ok()?;
                        if sk.rig.bones.is_empty() {
                            return None;
                        }
                        let rest_world;
                        let world_mats = if sk.world_bones.len() == sk.rig.bones.len() {
                            sk.world_bones.as_slice()
                        } else {
                            rest_world = sk.rig.compute_bind_and_inverse_bind().0;
                            rest_world.as_slice()
                        };
                        let mut out = Vec::with_capacity(sk.rig.bones.len());
                        for (idx, bone) in sk.rig.bones.iter().enumerate() {
                            let m = world_mats.get(idx).copied().unwrap_or(glam::Mat4::IDENTITY);
                            let pos = m.transform_point3(glam::Vec3::ZERO).to_array();
                            let rot_q = if m.determinant().abs() > 1e-8 && m.is_finite() {
                                let (_s, q, _t) = m.to_scale_rotation_translation();
                                if q.is_finite() && q.length_squared() > 1e-8 {
                                    q.normalize()
                                } else {
                                    glam::Quat::IDENTITY
                                }
                            } else {
                                glam::Quat::IDENTITY
                            };
                            let (yaw, pitch, roll) = rot_q.to_euler(glam::EulerRot::YXZ);
                            out.push(SidecarBoneDto {
                                name: bone.name.clone(),
                                pos,
                                rot_deg: [pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees()],
                                forward: (rot_q * -glam::Vec3::Z).normalize_or_zero().to_array(),
                                up: (rot_q * glam::Vec3::Y).normalize_or_zero().to_array(),
                            });
                        }
                        Some(out)
                    });
                SidecarEntityDto {
                    id: id.0,
                    active,
                    name,
                    tags,
                    children,
                    pos: world_pos,
                    rot_deg: tf.rot_deg,
                    scale: tf.scale,
                    script_path,
                    params,
                    surface_material,
                    skeleton_bones,
                }
            })
            .collect()
    }

    pub fn set_spring_arm_probe_provider(
        &mut self,
        _provider: Option<Arc<dyn crate::snapshot::SpringArmProbeProvider>>,
    ) {
    }

    pub fn clear_spring_arm_probe_provider(&mut self) {}

    pub fn set_contact_registry(&mut self, reg: Option<Arc<engine_contact::ContactMatrixRegistry>>) {
        self.contact_registry = reg;
    }

    fn build_step_extra(&mut self, include_events: bool) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert(
            "limits".into(),
            serde_json::json!({
                "memory_limit_bytes": self.memory_limit_bytes.get(),
                "interrupt_limit": self.interrupt_limit.get(),
                "max_step_ms": self.max_step_ms.get(),
            }),
        );
        if let Some(ref reg) = self.contact_registry {
            let ver = reg.version();
            if ver != self.last_synced_contact_version {
                self.last_synced_contact_version = ver;
                map.insert("contact_matrix_version".into(), serde_json::json!(ver));
                map.insert(
                    "contact_layers".into(),
                    serde_json::to_value(reg.snapshot_layers()).unwrap_or(serde_json::Value::Null),
                );
            }
        }
        if include_events && !self.pending_events.is_empty() {
            let take_n = self.pending_events.len().min(MAX_WEB_PENDING_EVENTS_PER_TICK);
            let drained: Vec<GameplayEvent> = self.pending_events.drain(0..take_n).collect();
            let ev_dtos: Vec<serde_json::Value> = drained
                .into_iter()
                .map(|ev| {
                    serde_json::json!({
                        "tag": ev.tag.0,
                        "instigator": ev.instigator,
                        "target": ev.target,
                        "magnitude": ev.magnitude,
                        "payload": ev.payload,
                    })
                })
                .collect();
            map.insert("gameplay_events".into(), serde_json::Value::Array(ev_dtos));
        }
        serde_json::Value::Object(map)
    }

    /// Parse a sidecar JSON envelope and apply commands one-by-one so one malformed command
    /// only emits an error log without discarding valid sibling commands.
    pub fn apply_sidecar_json(&mut self, world: &mut GameWorld, json_out: &str) -> ScriptStepOutput {
        match serde_json::from_str::<SidecarCommandResult>(json_out) {
            Ok(res) => self.apply_sidecar_result(world, res),
            Err(err) => {
                let mut out = ScriptStepOutput::default();
                let msg = format!("Web sidecar envelope parse error: {err}");
                self.push_log(ScriptLogLevel::Error, "web_sidecar", msg.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: "web_sidecar".into(),
                    message: msg,
                });
                out
            }
        }
    }

    fn apply_sidecar_result(
        &mut self,
        world: &mut GameWorld,
        res: SidecarCommandResult,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        for l in res.logs {
            let level = match l.level.to_ascii_lowercase().as_str() {
                "warn" | "warning" => ScriptLogLevel::Warn,
                "error" | "err" => ScriptLogLevel::Error,
                _ => ScriptLogLevel::Info,
            };
            self.push_log(level, l.source.clone(), l.message.clone());
            out.logs.push(ScriptLogEntry {
                level,
                source: l.source,
                message: l.message,
            });
        }
        let all_finite3 = |v: &[f32; 3]| v.iter().all(|x| x.is_finite());
        for (cmd_idx, raw_cmd) in res.commands.into_iter().enumerate() {
            let cmd_src = raw_cmd
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("web_sidecar")
                .to_string();
            let cmd: SidecarCmdDto = match serde_json::from_value(raw_cmd) {
                Ok(c) => c,
                Err(err) => {
                    let msg = format!("Rejected malformed command #{cmd_idx}: {err}");
                    self.push_log(ScriptLogLevel::Error, cmd_src.clone(), msg.clone());
                    out.logs.push(ScriptLogEntry {
                        level: ScriptLogLevel::Error,
                        source: cmd_src,
                        message: msg,
                    });
                    continue;
                }
            };
            match cmd {
                SidecarCmdDto::SetPos { entity, pos } => {
                    let eid = EntityId(entity);
                    if let Some(mut tf) = world.get_comp_mut::<Transform>(eid) {
                        tf.pos = pos;
                        out.dirty_instances.push(eid);
                    }
                }
                SidecarCmdDto::Translate { entity, delta } => {
                    let eid = EntityId(entity);
                    if let Some(mut tf) = world.get_comp_mut::<Transform>(eid) {
                        tf.pos[0] += delta[0];
                        tf.pos[1] += delta[1];
                        tf.pos[2] += delta[2];
                        out.dirty_instances.push(eid);
                    }
                }
                SidecarCmdDto::SetRot { entity, rot_deg } => {
                    let eid = EntityId(entity);
                    if let Some(mut tf) = world.get_comp_mut::<Transform>(eid) {
                        tf.rot_deg = rot_deg;
                        out.dirty_instances.push(eid);
                    }
                }
                SidecarCmdDto::SetScale { entity, scale } => {
                    let eid = EntityId(entity);
                    if let Some(mut tf) = world.get_comp_mut::<Transform>(eid) {
                        tf.scale = scale;
                        out.dirty_instances.push(eid);
                    }
                }
                SidecarCmdDto::SetUiText { node_id, text } => {
                    let ids: Vec<EntityId> = world.entity_ids().to_vec();
                    for id in ids {
                        if let Some(mut canvas) = world.get_comp_mut::<engine_ui::UiCanvasComp>(id)
                        {
                            if let Some(node) = canvas.root.find_mut(&node_id) {
                                node.text = text.clone();
                                out.ui_changed = true;
                            }
                        }
                    }
                }
                SidecarCmdDto::SetUiProgress { node_id, value } => {
                    let ids: Vec<EntityId> = world.entity_ids().to_vec();
                    for id in ids {
                        if let Some(mut canvas) = world.get_comp_mut::<engine_ui::UiCanvasComp>(id)
                        {
                            if let Some(node) = canvas.root.find_mut(&node_id) {
                                node.value = value.clamp(0.0, 1.0);
                                out.ui_changed = true;
                            }
                        }
                    }
                }
                SidecarCmdDto::SetUiVisible { node_id, visible } => {
                    let ids: Vec<EntityId> = world.entity_ids().to_vec();
                    for id in ids {
                        if let Some(mut canvas) = world.get_comp_mut::<engine_ui::UiCanvasComp>(id)
                        {
                            if let Some(node) = canvas.root.find_mut(&node_id) {
                                node.visible = visible;
                                out.ui_changed = true;
                            }
                        }
                    }
                }
                SidecarCmdDto::SpawnPrefab { uri, pos, name } => {
                    if let Some(vfs) = &self.vfs {
                        if let Ok(txt) = vfs.read_res_string(&uri) {
                            if let Ok(mut bp) = ron::from_str::<EntityBlueprint>(&txt) {
                                if let Some(p) = pos {
                                    bp.transform.pos = p;
                                }
                                if let Some(n) = name {
                                    bp.name = n;
                                }
                                let spawned = world.spawn_blueprint(bp);
                                out.dirty_instances.push(spawned);
                                out.structure_changed = true;
                            }
                        }
                    }
                }
                SidecarCmdDto::LoadScene { uri } => {
                    out.scene_actions.push(ScriptSceneAction::Load { uri });
                }
                SidecarCmdDto::ReloadScene => {
                    out.scene_actions.push(ScriptSceneAction::Reload);
                }
                SidecarCmdDto::BusEmit { topic, payload } => {
                    out.bus_events.push(ScriptBusEvent { topic, payload });
                }
                SidecarCmdDto::AudioPlay { event, entity } => {
                    let pid = self.next_audio_playing_id;
                    self.next_audio_playing_id = self.next_audio_playing_id.wrapping_add(1).max(1);
                    out.audio_actions.push(ScriptAudioAction::PostEvent {
                        event,
                        entity: entity.map(EntityId),
                        pos: None,
                        assigned_playing_id: pid,
                    });
                }
                SidecarCmdDto::VfxSpawn {
                    recipe,
                    pos,
                    normal,
                } => {
                    out.vfx_actions.push(ScriptVfxAction::Spawn {
                        recipe,
                        pos,
                        normal: normal.unwrap_or([0.0, 1.0, 0.0]),
                        scale: 1.0,
                    });
                }
                SidecarCmdDto::CameraShake {
                    amplitude,
                    duration,
                    frequency,
                } => {
                    out.camera_actions.push(ScriptCameraAction::Shake {
                        amplitude,
                        duration,
                        frequency: frequency.unwrap_or(24.0),
                    });
                }
                SidecarCmdDto::CameraSetPose {
                    entity,
                    pos,
                    rot_deg,
                } => {
                    if !all_finite3(&pos) || rot_deg.is_some_and(|r| !all_finite3(&r)) {
                        let msg = format!("Rejected non-finite CameraSetPose #{cmd_idx}");
                        self.push_log(ScriptLogLevel::Error, cmd_src.clone(), msg.clone());
                        out.logs.push(ScriptLogEntry {
                            level: ScriptLogLevel::Error,
                            source: cmd_src,
                            message: msg,
                        });
                        continue;
                    }
                    out.camera_actions.push(ScriptCameraAction::SetPose {
                        entity: entity.map(EntityId),
                        pos,
                        rot_deg,
                    });
                }
                SidecarCmdDto::CameraLookAt { entity, target } => {
                    if !all_finite3(&target) {
                        let msg = format!("Rejected non-finite CameraLookAt #{cmd_idx}");
                        self.push_log(ScriptLogLevel::Error, cmd_src.clone(), msg.clone());
                        out.logs.push(ScriptLogEntry {
                            level: ScriptLogLevel::Error,
                            source: cmd_src,
                            message: msg,
                        });
                        continue;
                    }
                    out.camera_actions.push(ScriptCameraAction::LookAt {
                        entity: entity.map(EntityId),
                        target,
                    });
                }
                SidecarCmdDto::CameraSetFov { entity, fov_deg } => {
                    if !fov_deg.is_finite() {
                        let msg = format!("Rejected non-finite CameraSetFov #{cmd_idx}");
                        self.push_log(ScriptLogLevel::Error, cmd_src.clone(), msg.clone());
                        out.logs.push(ScriptLogEntry {
                            level: ScriptLogLevel::Error,
                            source: cmd_src,
                            message: msg,
                        });
                        continue;
                    }
                    out.camera_actions.push(ScriptCameraAction::SetFov {
                        entity: entity.map(EntityId),
                        fov_deg: fov_deg.clamp(10.0, 140.0),
                    });
                }
                SidecarCmdDto::CameraSetVirtualPose {
                    entity,
                    eye,
                    target,
                    fov_y_deg,
                    roll_deg,
                } => {
                    if !all_finite3(&eye) || !all_finite3(&target) {
                        let msg = format!("Rejected non-finite CameraSetVirtualPose #{cmd_idx}");
                        self.push_log(ScriptLogLevel::Error, cmd_src.clone(), msg.clone());
                        out.logs.push(ScriptLogEntry {
                            level: ScriptLogLevel::Error,
                            source: cmd_src,
                            message: msg,
                        });
                        continue;
                    }
                    out.camera_actions.push(ScriptCameraAction::SetVirtualPose {
                        entity: EntityId(entity),
                        eye,
                        target,
                        fov_y_deg: fov_y_deg.filter(|v| v.is_finite()).map(|v| v.clamp(10.0, 140.0)),
                        roll_deg: roll_deg.filter(|v| v.is_finite()).map(|v| v.clamp(-180.0, 180.0)),
                    });
                }
                SidecarCmdDto::CameraSetMoveBasisYaw { yaw_deg } => {
                    out.camera_actions.push(ScriptCameraAction::SetMoveBasisYaw {
                        yaw_deg: yaw_deg.filter(|v| v.is_finite()),
                    });
                }
                SidecarCmdDto::SetCursorLocked { locked } => {
                    out.cursor_locked = Some(locked);
                }
                SidecarCmdDto::ArmCursorCaptureOnNextClick { armed } => {
                    out.cursor_relock_on_next_click = Some(armed);
                }
                SidecarCmdDto::SequencePlay { entity } => {
                    out.sequence_actions.push(ScriptSequenceAction::Play {
                        entity: EntityId(entity),
                    });
                }
                SidecarCmdDto::SequenceStop { entity } => {
                    out.sequence_actions.push(ScriptSequenceAction::Stop {
                        entity: EntityId(entity),
                    });
                }
                SidecarCmdDto::DestroyEntity { entity } => {
                    let eid = EntityId(entity);
                    if world.despawn(eid).is_some() {
                        out.dirty_instances.push(eid);
                        out.structure_changed = true;
                    }
                }
                SidecarCmdDto::WindImpulse {
                    pos,
                    dir,
                    strength,
                    radius,
                } => {
                    out.wind_actions.push(ScriptWindAction::AddImpulse {
                        pos,
                        dir,
                        strength,
                        radius,
                        ttl: 0.35,
                    });
                }
                SidecarCmdDto::WindTarget { target } => {
                    out.wind_actions.push(ScriptWindAction::SetGuidingTarget {
                        target,
                        weight: 1.0,
                    });
                }
                SidecarCmdDto::AnimPlay {
                    entity,
                    clip,
                    looping,
                } => {
                    let _ = looping;
                    let eid = EntityId(entity);
                    if let Some(e) = world.hecs_entity(eid) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            let _ = ap.play(&clip, 0.15);
                        }
                    }
                }
                SidecarCmdDto::AnimSetParam {
                    entity,
                    param,
                    value,
                } => {
                    let eid = EntityId(entity);
                    if let Some(e) = world.hecs_entity(eid) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            ap.set_float(param, value);
                        }
                    }
                }
                SidecarCmdDto::AnimSetBonePose {
                    entity,
                    bone,
                    pos,
                    rot_deg,
                    scale,
                    mode,
                    weight,
                } => {
                    let mode_opt = parse_pose_mode_strict(mode.as_deref());
                    let valid = mode_opt.is_some()
                        && pos.as_ref().is_none_or(&all_finite3)
                        && rot_deg.as_ref().is_none_or(&all_finite3)
                        && scale.as_ref().is_none_or(&all_finite3)
                        && weight.is_none_or(|w| w.is_finite());
                    if let (true, Some(mode_enum)) = (valid, mode_opt) {
                        let eid = EntityId(entity);
                        if let Some(e) = world.hecs_entity(eid) {
                            if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                                sk.set_bone_pose_override_by_name(
                                    &bone,
                                    BonePoseOverride {
                                        pos: pos.map(glam::Vec3::from),
                                        rot: rot_deg.map(|d| {
                                            glam::Quat::from_euler(
                                                glam::EulerRot::YXZ,
                                                d[1].to_radians(),
                                                d[0].to_radians(),
                                                d[2].to_radians(),
                                            )
                                        }),
                                        scale: scale.map(glam::Vec3::from),
                                        mode: mode_enum,
                                        weight: weight.unwrap_or(1.0).clamp(0.0, 1.0),
                                    },
                                );
                            }
                        }
                    }
                }
                SidecarCmdDto::AnimSetPoseBatch { entity, entries } => {
                    let all_valid = entries.len() <= MAX_POSE_BATCH_BONES
                        && entries.iter().all(|en| {
                            !en.bone.trim().is_empty()
                                && parse_pose_mode_strict(en.mode.as_deref()).is_some()
                                && en.pos.as_ref().is_none_or(&all_finite3)
                                && en.rot_deg.as_ref().is_none_or(&all_finite3)
                                && en.scale.as_ref().is_none_or(&all_finite3)
                                && en.weight.is_none_or(|w| w.is_finite())
                        });
                    if all_valid {
                        let eid = EntityId(entity);
                        if let Some(e) = world.hecs_entity(eid) {
                            if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                                for en in entries {
                                    let Some(mode_enum) =
                                        parse_pose_mode_strict(en.mode.as_deref())
                                    else {
                                        continue;
                                    };
                                    sk.set_bone_pose_override_by_name(
                                        &en.bone,
                                        BonePoseOverride {
                                            pos: en.pos.map(glam::Vec3::from),
                                            rot: en.rot_deg.map(|d| {
                                                glam::Quat::from_euler(
                                                    glam::EulerRot::YXZ,
                                                    d[1].to_radians(),
                                                    d[0].to_radians(),
                                                    d[2].to_radians(),
                                                )
                                            }),
                                            scale: en.scale.map(glam::Vec3::from),
                                            mode: mode_enum,
                                            weight: en.weight.unwrap_or(1.0).clamp(0.0, 1.0),
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                SidecarCmdDto::AnimClearBonePose { entity, bone } => {
                    let eid = EntityId(entity);
                    if let Some(e) = world.hecs_entity(eid) {
                        if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                            match bone {
                                Some(name) => {
                                    if let Some(idx) = sk.resolve_bone_index(&name) {
                                        sk.clear_bone_pose_override(Some(idx));
                                    }
                                }
                                None => sk.clear_bone_pose_override(None),
                            }
                        }
                    }
                }
                SidecarCmdDto::AnimSetAimTarget {
                    entity,
                    aim_name,
                    target_world,
                    weight,
                    enabled,
                } => {
                    if all_finite3(&target_world) {
                        let eid = EntityId(entity);
                        if let Some(e) = world.hecs_entity(eid) {
                            if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                                if let Some(aim) = sk
                                    .aim_constraints
                                    .iter_mut()
                                    .find(|a| a.name.eq_ignore_ascii_case(&aim_name))
                                {
                                    aim.target_world = target_world;
                                    if let Some(w) = weight.filter(|w| w.is_finite()) {
                                        aim.weight = w.clamp(0.0, 1.0);
                                    }
                                    if let Some(en) = enabled {
                                        aim.enabled = en;
                                    }
                                    sk.pose_dirty = true;
                                }
                            }
                        }
                    }
                }
                SidecarCmdDto::AnimSetIkTarget {
                    entity,
                    ik_name,
                    target_world,
                    weight,
                    enabled,
                } => {
                    if all_finite3(&target_world) {
                        let eid = EntityId(entity);
                        if let Some(e) = world.hecs_entity(eid) {
                            if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                                if let Some(ik) = sk
                                    .ik_targets
                                    .iter_mut()
                                    .find(|t| t.name.eq_ignore_ascii_case(&ik_name))
                                {
                                    ik.target_world = target_world;
                                    if let Some(w) = weight.filter(|w| w.is_finite()) {
                                        ik.weight = w.clamp(0.0, 1.0);
                                    }
                                    if let Some(en) = enabled {
                                        ik.enabled = en;
                                    }
                                    sk.pose_dirty = true;
                                }
                            }
                        }
                    }
                }
                SidecarCmdDto::AnimSetQuantizeFps { entity, fps } => {
                    let clean_fps = fps
                        .filter(|f| f.is_finite() && *f >= 1.0)
                        .map(|f| f.clamp(1.0, 240.0));
                    let eid = EntityId(entity);
                    if let Some(e) = world.hecs_entity(eid) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            ap.quantize_fps = clean_fps;
                        }
                        if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                            sk.quantize_fps = clean_fps;
                            sk.pose_dirty = true;
                        }
                    }
                }
                SidecarCmdDto::AnimSquashStretch {
                    entity,
                    scale_y,
                    duration,
                } => {
                    let sy = if scale_y.is_finite() {
                        scale_y.clamp(0.35, 2.2)
                    } else {
                        0.75
                    };
                    let dur = duration
                        .filter(|d| d.is_finite())
                        .unwrap_or(0.22)
                        .clamp(0.02, 2.0);
                    let eid = EntityId(entity);
                    if let Some(e) = world.hecs_entity(eid) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            ap.trigger_squash_stretch(sy, dur);
                        }
                        if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                            sk.trigger_squash_stretch(sy, dur);
                        }
                    }
                }
                SidecarCmdDto::ContactEmit { event } => {
                    out.contact_actions
                        .push(ScriptContactAction::Emit { event, chain_depth: 0 });
                }
                SidecarCmdDto::ContactMountMatrix {
                    layer,
                    uri,
                    asset,
                    priority,
                } => {
                    let prio = priority.unwrap_or(engine_contact::PRIORITY_RUNTIME);
                    if let Some(asset) = asset {
                        out.contact_actions
                            .push(ScriptContactAction::MountMatrixAsset {
                                layer,
                                asset,
                                priority: prio,
                            });
                    } else if let Some(uri) = uri {
                        out.contact_actions
                            .push(ScriptContactAction::MountMatrixUri {
                                layer,
                                uri,
                                priority: prio,
                            });
                    }
                }
                SidecarCmdDto::ContactUnmountMatrix { layer } => {
                    out.contact_actions
                        .push(ScriptContactAction::UnmountMatrix { layer });
                }
                SidecarCmdDto::ContactSetRule {
                    layer,
                    rule,
                    priority,
                } => {
                    out.contact_actions.push(ScriptContactAction::SetRule {
                        layer,
                        rule,
                        priority: priority.unwrap_or(engine_contact::PRIORITY_RUNTIME),
                    });
                }
                SidecarCmdDto::ContactSetSurfaceParent {
                    layer,
                    child,
                    parent,
                    priority,
                } => {
                    out.contact_actions
                        .push(ScriptContactAction::SetSurfaceParent {
                            layer,
                            child,
                            parent,
                            priority: priority.unwrap_or(engine_contact::PRIORITY_RUNTIME),
                        });
                }
                SidecarCmdDto::RenderLoadGraph { uri } => {
                    out.render_cmds
                        .push(crate::commands::ScriptRenderExtCmd::LoadGraph { uri });
                }
                SidecarCmdDto::RenderSetEnabled { name, enabled } => {
                    out.render_cmds.push(
                        crate::commands::ScriptRenderExtCmd::SetGraphEnabled { name, enabled },
                    );
                }
                SidecarCmdDto::RenderSetParam {
                    graph,
                    buffer,
                    values,
                } => {
                    out.render_cmds.push(
                        crate::commands::ScriptRenderExtCmd::SetParamFloats {
                            graph,
                            buffer,
                            values,
                        },
                    );
                }
                SidecarCmdDto::RenderApplyLightingPreset { uri_or_json } => {
                    out.render_cmds.push(
                        crate::commands::ScriptRenderExtCmd::ApplyLightingPreset { uri_or_json },
                    );
                }
                SidecarCmdDto::RenderSetLodBias { bias } => {
                    if bias.is_finite() {
                        out.render_cmds.push(
                            crate::commands::ScriptRenderExtCmd::SetLodBias {
                                bias: bias.clamp(0.1, 4.0),
                            },
                        );
                    }
                }
                SidecarCmdDto::RenderSetForcedLod { level } => {
                    out.render_cmds.push(
                        crate::commands::ScriptRenderExtCmd::SetForcedLod {
                            level: level.map(|v| v.min(6)),
                        },
                    );
                }
                SidecarCmdDto::RenderSetHlodEnabled { enabled } => {
                    out.render_cmds.push(
                        crate::commands::ScriptRenderExtCmd::SetHlodEnabled { enabled },
                    );
                }
                SidecarCmdDto::SetGroupActive { tag, active } => {
                    let matching: Vec<EntityId> = world
                        .entity_ids()
                        .iter()
                        .copied()
                        .filter(|&id| {
                            world
                                .hecs_entity(id)
                                .and_then(|e| {
                                    world
                                        .ecs
                                        .get::<&engine_ecs::components::Tags>(e)
                                        .ok()
                                        .map(|t| t.0.iter().any(|x| x == &tag))
                                })
                                .unwrap_or(false)
                        })
                        .collect();
                    for id in matching {
                        if let Some(e) = world.hecs_entity(id) {
                            let _ = world.ecs.insert_one(e, engine_ecs::components::Active(active));
                            out.dirty_instances.push(id);
                        }
                    }
                    world.rebuild_children_and_transforms();
                }
                SidecarCmdDto::TextureCreate {
                    name,
                    width,
                    height,
                    format,
                } => {
                    out.texture_cmds
                        .push(crate::commands::ScriptTextureCmd::Create {
                            name,
                            width,
                            height,
                            format,
                        });
                }
                SidecarCmdDto::TextureDrawTextGrid {
                    name,
                    cols,
                    rows,
                    text,
                    lines,
                    fg,
                    bg,
                } => {
                    let joined = if !text.is_empty() {
                        text
                    } else {
                        lines.join("\n")
                    };
                    out.texture_cmds
                        .push(crate::commands::ScriptTextureCmd::DrawTextGrid {
                            name,
                            cols,
                            rows,
                            text: joined,
                            fg,
                            bg,
                        });
                }
                SidecarCmdDto::SplatUpdateRange {
                    entity,
                    offset,
                    splats,
                } => {
                    let mut dtos = Vec::new();
                    for v in splats {
                        let arr3 = |key: &str, def: [f32; 3]| -> [f32; 3] {
                            v.get(key)
                                .and_then(|a| a.as_array())
                                .map(|a| {
                                    [
                                        a.first().and_then(|x| x.as_f64()).unwrap_or(def[0] as f64) as f32,
                                        a.get(1).and_then(|x| x.as_f64()).unwrap_or(def[1] as f64) as f32,
                                        a.get(2).and_then(|x| x.as_f64()).unwrap_or(def[2] as f64) as f32,
                                    ]
                                })
                                .unwrap_or(def)
                        };
                        let col = v
                            .get("color")
                            .and_then(|a| a.as_array())
                            .map(|a| {
                                [
                                    a.first().and_then(|x| x.as_u64()).unwrap_or(255) as u8,
                                    a.get(1).and_then(|x| x.as_u64()).unwrap_or(255) as u8,
                                    a.get(2).and_then(|x| x.as_u64()).unwrap_or(255) as u8,
                                ]
                            })
                            .unwrap_or([255, 255, 255]);
                        let rot = v.get("rot").and_then(|a| a.as_array()).and_then(|a| {
                            if a.len() >= 4 {
                                Some([
                                    a[0].as_f64()? as f32,
                                    a[1].as_f64()? as f32,
                                    a[2].as_f64()? as f32,
                                    a[3].as_f64()? as f32,
                                ])
                            } else {
                                None
                            }
                        });
                        dtos.push(crate::commands::DynamicSplatPointDto {
                            pos: arr3("pos", [0.0, 0.0, 0.0]),
                            scale: arr3("scale", [0.06, 0.06, 0.06]),
                            rot,
                            color: col,
                            opacity: v.get("opacity").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                            normal: arr3("normal", [0.0, 1.0, 0.0]),
                            footprint: v.get("footprint").and_then(|x| x.as_u64()).map(|n| n as u32),
                            outline_group_id: v
                                .get("outline_group_id")
                                .and_then(|x| x.as_u64())
                                .map(|n| n as u32),
                            ramp_id: v.get("ramp_id").and_then(|x| x.as_u64()).map(|n| n as u32),
                            mat_slot: v
                                .get("mat_slot")
                                .and_then(|x| x.as_u64())
                                .map(|n| n.min(2047) as u16),
                        });
                    }
                    if !dtos.is_empty() {
                        out.splat_patches.push(crate::commands::ScriptSplatPatchCmd {
                            entity: EntityId(entity),
                            offset,
                            splats: dtos,
                        });
                    }
                }
                SidecarCmdDto::SplatSetActiveCount { entity, count } => {
                    out.splat_active_counts.push(
                        crate::commands::ScriptSplatActiveCountCmd {
                            entity: EntityId(entity),
                            count,
                        },
                    );
                }
            }
        }
        if out.structure_changed || !out.dirty_instances.is_empty() {
            world.rebuild_children_and_transforms();
        }
        out
    }

    pub fn step_tick(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> ScriptStepOutput {
        self.ensure_modules_synced(world);
        let entities = self.collect_entities(world);
        for e in &entities {
            if e.active && e.script_path.is_some() {
                self.initialized_entities.insert(EntityId(e.id));
            }
        }
        let extra = self.build_step_extra(true);
        let payload = SidecarTickPayload {
            phase: "physics_tick",
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            snapshot: &self.runtime_snapshot,
            autoloads: &self.autoload_modules,
            entities,
            extra,
        };
        if let Some(res) = self.invoke_sidecar_step(&payload) {
            self.apply_sidecar_result(world, res)
        } else {
            ScriptStepOutput::default()
        }
    }

    pub fn step_frame(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> ScriptStepOutput {
        self.ensure_modules_synced(world);
        let entities = self.collect_entities(world);
        let extra = self.build_step_extra(false);
        let payload = SidecarTickPayload {
            phase: "frame",
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            snapshot: &self.runtime_snapshot,
            autoloads: &self.autoload_modules,
            entities,
            extra,
        };
        if let Some(res) = self.invoke_sidecar_step(&payload) {
            self.apply_sidecar_result(world, res)
        } else {
            ScriptStepOutput::default()
        }
    }

    pub fn step_late_frame(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> ScriptStepOutput {
        self.ensure_modules_synced(world);
        let entities = self.collect_entities(world);
        let extra = self.build_step_extra(false);
        let payload = SidecarTickPayload {
            phase: "late_frame",
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            snapshot: &self.runtime_snapshot,
            autoloads: &self.autoload_modules,
            entities,
            extra,
        };
        if let Some(res) = self.invoke_sidecar_step(&payload) {
            self.apply_sidecar_result(world, res)
        } else {
            ScriptStepOutput::default()
        }
    }

    pub fn dispatch_gameplay_cue(
        &mut self,
        world: &mut GameWorld,
        cue: GameplayCueEvent,
        sim_time: f32,
    ) -> ScriptStepOutput {
        if self.cue_handler_modules.is_empty() {
            return ScriptStepOutput::default();
        }
        self.ensure_modules_synced(world);
        for norm in self.cue_handler_modules.clone() {
            if !self.registered_in_sidecar.contains(&norm) {
                if let Some(src) = self.resolve_module_source(&norm) {
                    self.push_module_to_sidecar(&norm, &src);
                    self.registered_in_sidecar.insert(norm);
                }
            }
        }
        let entities = self.collect_entities(world);
        let empty = HashSet::new();
        let mut extra = self.build_step_extra(false);
        if let Some(obj) = extra.as_object_mut() {
            obj.insert(
                "cue_handlers".into(),
                serde_json::json!(self.cue_handler_modules),
            );
            // N03: Preserve exact Native `GameplayCueEvent` field names (`cue_tag`, `source_entity`, `target_entity`, ...).
            obj.insert(
                "cue".into(),
                serde_json::to_value(&cue).unwrap_or(serde_json::Value::Null),
            );
        }
        let payload = SidecarTickPayload {
            phase: "gameplay_cue",
            dt: 0.0,
            sim_time,
            keys_pressed: &empty,
            keys_just_pressed: &empty,
            snapshot: &self.runtime_snapshot,
            autoloads: &self.autoload_modules,
            entities,
            extra,
        };
        if let Some(res) = self.invoke_sidecar_step(&payload) {
            self.apply_sidecar_result(world, res)
        } else {
            ScriptStepOutput::default()
        }
    }

    pub fn dispatch_trigger_events(
        &mut self,
        world: &mut GameWorld,
        events: &[TriggerEvent],
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> ScriptStepOutput {
        if events.is_empty() {
            return ScriptStepOutput::default();
        }
        self.ensure_modules_synced(world);
        let entities = self.collect_entities(world);
        let mut extra = self.build_step_extra(false);
        if let Some(obj) = extra.as_object_mut() {
            let trig_dtos: Vec<serde_json::Value> = events
                .iter()
                .map(|ev| {
                    serde_json::json!({
                        "kind": format!("{:?}", ev.kind).to_ascii_lowercase(),
                        "trigger_entity": ev.trigger_id,
                        "other_entity": ev.other_id,
                        "dt": ev.dt,
                    })
                })
                .collect();
            obj.insert("trigger_events".into(), serde_json::Value::Array(trig_dtos));
        }
        let payload = SidecarTickPayload {
            phase: "trigger_events",
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            snapshot: &self.runtime_snapshot,
            autoloads: &self.autoload_modules,
            entities,
            extra,
        };
        if let Some(res) = self.invoke_sidecar_step(&payload) {
            self.apply_sidecar_result(world, res)
        } else {
            ScriptStepOutput::default()
        }
    }

    pub fn notify_play_stop(&mut self, _world: &mut GameWorld, _sim_time: f32) -> ScriptStepOutput {
        self.initialized_entities.clear();
        ScriptStepOutput::default()
    }

    pub fn notify_scene_changing(
        &mut self,
        _world: &mut GameWorld,
        _next_uri: &str,
        _sim_time: f32,
    ) -> ScriptStepOutput {
        ScriptStepOutput::default()
    }

    pub fn notify_scene_loaded(
        &mut self,
        world: &mut GameWorld,
        scene_uri: &str,
        sim_time: f32,
    ) -> ScriptStepOutput {
        self.ensure_modules_synced(world);
        let empty = HashSet::new();
        let entities = self.collect_entities(world);
        let payload = SidecarTickPayload {
            phase: "scene_loaded",
            dt: 0.0,
            sim_time,
            keys_pressed: &empty,
            keys_just_pressed: &empty,
            snapshot: &self.runtime_snapshot,
            autoloads: &self.autoload_modules,
            entities,
            extra: serde_json::json!({ "scene_uri": scene_uri }),
        };
        if let Some(res) = self.invoke_sidecar_step(&payload) {
            self.apply_sidecar_result(world, res)
        } else {
            ScriptStepOutput::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_bus_event(
        &mut self,
        world: &mut GameWorld,
        topic: &str,
        payload_val: &serde_json::Value,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
        depth: usize,
    ) {
        if depth >= 6 {
            return;
        }
        let entities = self.collect_entities(world);
        let payload = SidecarTickPayload {
            phase: "bus_event",
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            snapshot: &self.runtime_snapshot,
            autoloads: &self.autoload_modules,
            entities,
            extra: serde_json::json!({ "topic": topic, "payload": payload_val }),
        };
        if let Some(res) = self.invoke_sidecar_step(&payload) {
            let sub = self.apply_sidecar_result(world, res);
            out.extend_from(sub);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn invoke_module_function(
        &mut self,
        _world: &mut GameWorld,
        _module_name: &str,
        _func_name: &str,
        _args: &serde_json::Value,
        _sim_time: f32,
        _keys_pressed: &HashSet<String>,
        _keys_just_pressed: &HashSet<String>,
        _out: &mut ScriptStepOutput,
    ) -> Result<serde_json::Value, String> {
        Ok(serde_json::Value::Null)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_inline_snippet(
        &mut self,
        _world: &mut GameWorld,
        _source: &str,
        _sim_time: f32,
        _keys_pressed: &HashSet<String>,
        _keys_just_pressed: &HashSet<String>,
        _out: &mut ScriptStepOutput,
    ) -> Result<serde_json::Value, String> {
        Ok(serde_json::Value::Null)
    }

    #[cfg(all(target_arch = "wasm32", feature = "web-luau-sidecar"))]
    fn push_module_to_sidecar(&self, name: &str, source: &str) {
        use wasm_bindgen::{JsCast, JsValue};
        let global = js_sys::global();
        let Ok(bridge) = js_sys::Reflect::get(&global, &JsValue::from_str("__splaxLuauBridge"))
        else {
            return;
        };
        if bridge.is_undefined() || bridge.is_null() {
            return;
        }
        if let Ok(func) = js_sys::Reflect::get(&bridge, &JsValue::from_str("registerModule")) {
            if let Some(f) = func.dyn_ref::<js_sys::Function>() {
                let _ = f.call2(&bridge, &JsValue::from_str(name), &JsValue::from_str(source));
            }
        }
    }

    #[cfg(not(all(target_arch = "wasm32", feature = "web-luau-sidecar")))]
    fn push_module_to_sidecar(&self, _name: &str, _source: &str) {}

    #[cfg(all(target_arch = "wasm32", feature = "web-luau-sidecar"))]
    fn call_sidecar_reset(&self, keep_autoloads: bool, seed: u64) {
        use wasm_bindgen::{JsCast, JsValue};
        let global = js_sys::global();
        let Ok(bridge) = js_sys::Reflect::get(&global, &JsValue::from_str("__splaxLuauBridge"))
        else {
            return;
        };
        if bridge.is_undefined() || bridge.is_null() {
            return;
        }
        if let Ok(func) = js_sys::Reflect::get(&bridge, &JsValue::from_str("reset")) {
            if let Some(f) = func.dyn_ref::<js_sys::Function>() {
                let _ = f.call2(
                    &bridge,
                    &JsValue::from_bool(keep_autoloads),
                    &JsValue::from_f64((seed & 0x7FFF_FFFF) as f64),
                );
            }
        }
    }

    #[cfg(not(all(target_arch = "wasm32", feature = "web-luau-sidecar")))]
    fn call_sidecar_reset(&self, _keep_autoloads: bool, _seed: u64) {}

    #[cfg(all(target_arch = "wasm32", feature = "web-luau-sidecar"))]
    fn call_sidecar_check_syntax(source: &str, chunk_name: &str) -> Option<String> {
        use wasm_bindgen::{JsCast, JsValue};
        let global = js_sys::global();
        let bridge =
            js_sys::Reflect::get(&global, &JsValue::from_str("__splaxLuauBridge")).ok()?;
        if bridge.is_undefined() || bridge.is_null() {
            return None;
        }
        let func = js_sys::Reflect::get(&bridge, &JsValue::from_str("checkSyntax")).ok()?;
        let f = func.dyn_ref::<js_sys::Function>()?;
        let res = f
            .call2(&bridge, &JsValue::from_str(source), &JsValue::from_str(chunk_name))
            .ok()?;
        res.as_string().filter(|s| !s.is_empty())
    }

    #[cfg(all(target_arch = "wasm32", feature = "web-luau-sidecar"))]
    fn invoke_sidecar_step(&self, payload: &SidecarTickPayload<'_>) -> Option<SidecarCommandResult> {
        use wasm_bindgen::{JsCast, JsValue};
        let global = js_sys::global();
        let bridge =
            js_sys::Reflect::get(&global, &JsValue::from_str("__splaxLuauBridge")).ok()?;
        if bridge.is_undefined() || bridge.is_null() {
            return None;
        }
        let func = js_sys::Reflect::get(&bridge, &JsValue::from_str("stepJson")).ok()?;
        let f = func.dyn_ref::<js_sys::Function>()?;
        let json_in = serde_json::to_string(payload).ok()?;
        let js_out = f.call1(&bridge, &JsValue::from_str(&json_in)).ok()?;
        let json_out = js_out.as_string()?;
        serde_json::from_str::<SidecarCommandResult>(&json_out).ok()
    }

    #[cfg(not(all(target_arch = "wasm32", feature = "web-luau-sidecar")))]
    fn invoke_sidecar_step(
        &self,
        _payload: &SidecarTickPayload<'_>,
    ) -> Option<SidecarCommandResult> {
        None
    }
}

#[cfg(all(test, not(feature = "mlua-native"), feature = "web-luau-sidecar"))]
mod web_sidecar_tests {
    use super::*;
    use engine_ecs::world::SceneMeta;

    #[test]
    fn req07_web_sidecar_per_command_dto_isolation_and_validation() {
        let mut rt = LuauRuntime::new("scripts").expect("web sidecar runtime");
        let mut world = GameWorld::new(SceneMeta::default());
        let raw_json = r#"{
            "commands": [
                {
                    "op": "camera_set_virtual_pose",
                    "entity": 42,
                    "eye": [0.0, 2.0, 5.0],
                    "target": [0.0, 1.5, 0.0],
                    "fov_y_deg": 65.0
                },
                {
                    "op": "camera_set_virtual_pose",
                    "entity": 42,
                    "eye": [0.0, 2.0],
                    "target": [0.0, 1.5, 0.0]
                },
                {
                    "op": "totally_unknown_cmd",
                    "foo": 123
                },
                {
                    "op": "arm_cursor_capture_on_next_click",
                    "armed": true
                }
            ],
            "logs": []
        }"#;
        let out = rt.apply_sidecar_json(&mut world, raw_json);
        assert_eq!(
            out.camera_actions.len(),
            1,
            "Valid command A must survive malformed sibling commands: {:?}",
            out.camera_actions
        );
        assert_eq!(out.cursor_relock_on_next_click, Some(true));
        let err_logs: Vec<_> = out
            .logs
            .iter()
            .filter(|l| l.level == ScriptLogLevel::Error)
            .collect();
        assert!(
            err_logs.len() >= 2,
            "Expected isolated error logs for malformed vector & unknown op, got {:?}",
            out.logs
        );
    }

    #[test]
    fn web_sidecar_h04_h05_m08_bounded_events_syntax_limits_and_strict_pose_mode() {
        let mut rt = LuauRuntime::new("scripts").expect("web sidecar runtime");
        let mut world = GameWorld::new(SceneMeta::default());

        // H05: syntax check & limit propagation
        assert!(rt.check_syntax("local M = {}\nreturn M", "ok").is_ok());
        assert!(rt.check_syntax("if true then", "bad").is_err());
        rt.set_memory_limit_bytes(16 * 1024 * 1024);
        rt.set_interrupt_limit(12_345);
        let extra0 = rt.build_step_extra(false);
        assert_eq!(extra0["limits"]["interrupt_limit"], 12_345);
        assert_eq!(extra0["limits"]["memory_limit_bytes"], 16 * 1024 * 1024);

        // H04: 1,000 queued events remain strictly bounded <= 256 and drain <= 128 per tick
        for i in 0..1_000u64 {
            rt.send_gameplay_event(GameplayEvent {
                tag: GameplayTag::new("contact.dispatched"),
                instigator: i,
                target: 0,
                magnitude: 1.0,
                payload: serde_json::json!({ "idx": i }),
            });
            assert!(rt.pending_event_count() <= MAX_WEB_PENDING_EVENTS_QUEUE);
        }
        let ex1 = rt.build_step_extra(true);
        let batch1 = ex1["gameplay_events"].as_array().expect("events drained");
        assert_eq!(batch1.len(), MAX_WEB_PENDING_EVENTS_PER_TICK);
        let ex2 = rt.build_step_extra(true);
        let batch2 = ex2["gameplay_events"].as_array().expect("events drained 2");
        assert_eq!(batch2.len(), MAX_WEB_PENDING_EVENTS_PER_TICK);
        assert_eq!(rt.pending_event_count(), 0);

        // M08: Unknown pose mode rejects single and entire pose batch atomically
        let rig_id = world.spawn_blueprint(EntityBlueprint {
            name: "Rig".into(),
            ..Default::default()
        });
        if let Some(he) = world.hecs_entity(rig_id) {
            let mut sk = SkeletonComp::default();
            sk.rig.bones.push(engine_anim::BoneDef {
                name: "Arm".into(),
                parent: None,
                rest_pos: [0.0; 3],
                rest_rot_deg: [0.0; 3],
                rest_scale: [1.0; 3],
                ..Default::default()
            });
            sk.pose_overrides.resize(1, None);
            let _ = world.ecs.insert_one(he, sk);
        }
        let bad_batch = serde_json::json!({
            "commands": [
                {
                    "op": "anim_set_pose_batch",
                    "entity": rig_id.0,
                    "entries": [
                        { "bone": "Arm", "pos": [1.0, 2.0, 3.0], "mode": "replace" },
                        { "bone": "Arm", "pos": [4.0, 5.0, 6.0], "mode": "bogus_mode" }
                    ]
                }
            ],
            "logs": []
        })
        .to_string();
        let _ = rt.apply_sidecar_json(&mut world, &bad_batch);
        let sk_after_bad = world.get_comp::<SkeletonComp>(rig_id).unwrap();
        assert!(
            sk_after_bad.pose_overrides[0].is_none(),
            "M08: invalid mode in batch must atomically reject entire batch"
        );
    }
}
