use crate::commands::{ScriptCommand, ScriptLogEntry, ScriptLogLevel, ScriptStepOutput};
use crate::gas_bridge::{
    BRIDGE_FEAT_ALL, BRIDGE_FEAT_AUDIO, BRIDGE_FEAT_DEBUG, BRIDGE_FEAT_GAS, BRIDGE_FEAT_INPUT,
    BRIDGE_FEAT_SCENE, BRIDGE_FEAT_SPATIAL, BRIDGE_FEAT_UI, BRIDGE_FEAT_WORLD, FrameBridge,
    build_script_context, scan_source_bridge_features,
};
use crate::reloader::ScriptHotReloader;
pub use crate::snapshot::{ScriptBackendKind, ScriptRuntimeSnapshot, normalize_module_name};
use crate::spatial::SpatialQueryFactory;
use crate::tasks::{
    RunningAbilityTask, TASK_API_BOOTSTRAP_LUAU, TaskWaitCondition, parse_wait_condition,
};
use engine_anim::{AnimPlayerComp, BoneSocketComp, SkeletonComp};
use engine_chemistry::EnvironmentFieldComp;
use engine_core::time::{Duration, Instant};
use engine_ecs::components::{
    Active, CustomDataComp, DirectionalLightComp, EffectiveActive, EntityId, PointLightComp,
    RectLightComp, ScriptComp, ScriptValue, SpotLightComp, Tags, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_gameplay::{
    CharacterControllerComp, NavAgentComp, NavGoal, TriggerEvent, TriggerEventKind,
};
use engine_gas::{
    AbilitySystemComp, AttributeSet, EffectApplyResult, GameplayCueEvent, GameplayEffectDef,
    GameplayEvent, GameplayTag, ModifierMagnitude,
};
use engine_pcg::PcgWorldComp;
use engine_splat::PixelMaterialComp;
use engine_splat::sprite_extrude::{BuiltInSprite, SpriteExtrudeComp};
use engine_terrain::TerrainComp;
use engine_ui::UiCanvasComp;
use engine_vfs::Vfs;
use mlua::{Function, Lua, LuaSerdeExt, RegistryKey, Table, Thread, ThreadStatus, Value, VmState};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const DEFAULT_INTERRUPT_LIMIT: u64 = 250_000;
const DEFAULT_MEMORY_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const HOT_RELOAD_POLL_INTERVAL: Duration = Duration::from_millis(250);
const MAX_CONSOLE_LOGS: usize = 256;
const MAX_COMMAND_FLUSH_DEPTH: usize = 6;

const HOOK_ON_ENTER_TREE: u32 = 1 << 0;
const HOOK_ON_READY: u32 = 1 << 1;
const HOOK_ON_INIT: u32 = 1 << 2;
const HOOK_ON_FRAME: u32 = 1 << 3;
const HOOK_ON_PHYSICS_TICK: u32 = 1 << 4;
const HOOK_ON_TICK: u32 = 1 << 5;
const HOOK_ON_EVENT: u32 = 1 << 6;
const HOOK_ON_INPUT: u32 = 1 << 7;
const HOOK_ON_UNHANDLED_INPUT: u32 = 1 << 8;
const HOOK_ON_ACTION: u32 = 1 << 9;
const HOOK_ON_TRIGGER_ENTER: u32 = 1 << 10;
const HOOK_ON_TRIGGER_STAY: u32 = 1 << 11;
const HOOK_ON_TRIGGER_EXIT: u32 = 1 << 12;
const HOOK_ON_RELOAD: u32 = 1 << 13;
const HOOK_ON_CUE: u32 = 1 << 14;
const HOOK_ON_EXIT_TREE: u32 = 1 << 15;
const HOOK_ON_DESTROY: u32 = 1 << 16;
const HOOK_ON_ACTIVATE: u32 = 1 << 17;
const HOOK_ON_END: u32 = 1 << 18;
const HOOK_ON_LATE_FRAME: u32 = 1 << 19;

fn compute_module_hooks_mask(tbl: &Table) -> u32 {
    const CHECKS: [(&str, u32); 20] = [
        ("on_enter_tree", HOOK_ON_ENTER_TREE),
        ("on_ready", HOOK_ON_READY),
        ("on_init", HOOK_ON_INIT),
        ("on_frame", HOOK_ON_FRAME),
        ("on_late_frame", HOOK_ON_LATE_FRAME),
        ("on_physics_tick", HOOK_ON_PHYSICS_TICK),
        ("on_tick", HOOK_ON_TICK),
        ("on_event", HOOK_ON_EVENT),
        ("on_input", HOOK_ON_INPUT),
        ("on_unhandled_input", HOOK_ON_UNHANDLED_INPUT),
        ("on_action", HOOK_ON_ACTION),
        ("on_trigger_enter", HOOK_ON_TRIGGER_ENTER),
        ("on_trigger_stay", HOOK_ON_TRIGGER_STAY),
        ("on_trigger_exit", HOOK_ON_TRIGGER_EXIT),
        ("on_reload", HOOK_ON_RELOAD),
        ("on_cue", HOOK_ON_CUE),
        ("on_exit_tree", HOOK_ON_EXIT_TREE),
        ("on_destroy", HOOK_ON_DESTROY),
        ("on_activate", HOOK_ON_ACTIVATE),
        ("on_end", HOOK_ON_END),
    ];
    let mut mask = 0u32;
    for (name, bit) in CHECKS {
        if tbl.get::<Function>(name).is_ok() {
            mask |= bit;
        }
    }
    mask
}

#[inline]
fn hook_name_to_bit(hook_name: &str) -> u32 {
    match hook_name {
        "on_enter_tree" => HOOK_ON_ENTER_TREE,
        "on_ready" => HOOK_ON_READY,
        "on_init" => HOOK_ON_INIT,
        "on_frame" => HOOK_ON_FRAME,
        "on_late_frame" => HOOK_ON_LATE_FRAME,
        "on_physics_tick" => HOOK_ON_PHYSICS_TICK,
        "on_tick" => HOOK_ON_TICK,
        "on_event" => HOOK_ON_EVENT,
        "on_input" => HOOK_ON_INPUT,
        "on_unhandled_input" => HOOK_ON_UNHANDLED_INPUT,
        "on_action" => HOOK_ON_ACTION,
        "on_trigger_enter" => HOOK_ON_TRIGGER_ENTER,
        "on_trigger_stay" => HOOK_ON_TRIGGER_STAY,
        "on_trigger_exit" => HOOK_ON_TRIGGER_EXIT,
        "on_reload" => HOOK_ON_RELOAD,
        "on_cue" => HOOK_ON_CUE,
        "on_exit_tree" => HOOK_ON_EXIT_TREE,
        "on_destroy" => HOOK_ON_DESTROY,
        "on_activate" => HOOK_ON_ACTIVATE,
        "on_end" => HOOK_ON_END,
        _ => 0,
    }
}

/// Returns `true` if any command in `cmds` mutates `GameWorld` or runtime state visible
/// to subsequent scripts on the same tick (requiring a fresh `FrameBridge` snapshot).
#[inline]
fn commands_mutate_world(cmds: &[ScriptCommand]) -> bool {
    cmds.iter().any(|cmd| {
        !matches!(
            cmd,
            ScriptCommand::ApplyImpulse { .. }
                | ScriptCommand::TerrainAddTrail { .. }
                | ScriptCommand::DestructBlast { .. }
                | ScriptCommand::AudioPostEvent { .. }
                | ScriptCommand::AudioPlayFile { .. }
                | ScriptCommand::AudioStopEntity { .. }
                | ScriptCommand::AudioStopPlaying { .. }
                | ScriptCommand::AudioStopAll
                | ScriptCommand::AudioSetRtpc { .. }
                | ScriptCommand::AudioSetSwitch { .. }
                | ScriptCommand::AudioSetState { .. }
                | ScriptCommand::AudioPostTrigger { .. }
                | ScriptCommand::AudioLoadBank { .. }
                | ScriptCommand::AudioSetBus { .. }
                | ScriptCommand::AddFluidImpulse { .. }
                | ScriptCommand::InputAction(_)
                | ScriptCommand::DebugAction(_)
                | ScriptCommand::VfxAction(_)
                | ScriptCommand::ContactAction(_)
                | ScriptCommand::WindAction(_)
                | ScriptCommand::WaterAction(_)
                | ScriptCommand::SequenceAction(_)
                | ScriptCommand::RenderExt(_)
                | ScriptCommand::Texture(_)
                | ScriptCommand::SplatPatch(_)
                | ScriptCommand::SplatSetActiveCount(_)
                | ScriptCommand::PaintStampDecal(_)
                | ScriptCommand::CameraAction(_)
                | ScriptCommand::SceneAction(_)
                | ScriptCommand::SetCursorLocked(_)
                | ScriptCommand::ArmCursorCaptureOnNextClick(_)
        )
    })
}

/// Collect ONLY active, enabled `ScriptComp` entities using a sparse `hecs` archetype query
/// (avoiding O(N) full-world entity scans 5x/frame), sorted deterministically by `EntityId`.
fn collect_active_script_entities(world: &GameWorld) -> Vec<(EntityId, ScriptComp)> {
    let mut out = Vec::new();
    for (_, (&id, ea, sc)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &ScriptComp)>()
        .iter()
    {
        if ea.0 && sc.enabled && !sc.script_path.trim().is_empty() {
            out.push((id, sc.clone()));
        }
    }
    out.sort_unstable_by_key(|(id, _)| id.0);
    out
}

/// Collect ONLY active `AbilitySystemComp` entity IDs using a sparse `hecs` query,
/// sorted deterministically by `EntityId`.
fn collect_active_asc_ids(world: &GameWorld) -> Vec<EntityId> {
    let mut out = Vec::new();
    for (_, (&id, ea, _)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &AbilitySystemComp)>()
        .iter()
    {
        if ea.0 {
            out.push(id);
        }
    }
    out.sort_unstable_by_key(|id| id.0);
    out
}

struct ActiveTimer {
    id: u64,
    owner: EntityId,
    remaining: f32,
    interval: Option<f32>,
    callback_key: RegistryKey,
}

struct BusListener {
    handle: u64,
    topic: String,
    callback_key: RegistryKey,
    persistent: bool,
}

#[derive(Clone, Debug)]
struct ActiveColorFlash {
    saved_color: [u8; 3],
    saved_ramp: u8,
    remaining: f32,
}

/// Sandboxed Luau VM + Unreal GAS Coroutine AbilityTask Runtime + Godot-style Lifecycle/Autoloads + Hot-Reloader.
/// Strictly headless (zero `wgpu`, zero `egui`), reset deterministically on `Edit <-> Play <-> Stop`.
pub struct LuauRuntime {
    lua: Lua,
    pub scripts_root: PathBuf,
    vfs: Option<Arc<dyn Vfs>>,
    scripts_dir_rel: String,
    rng_seed: u64,
    last_hot_reload_poll: Instant,
    hot_reload_enabled: bool,
    inline_modules: HashMap<String, String>,
    loaded_modules: HashMap<String, RegistryKey>,
    /// Per-module cached hook presence bitmask (`HOOK_ON_*`) computed once at load time.
    loaded_module_hooks: HashMap<String, u32>,
    /// Per-module cached `FrameBridge` subsystem feature bitmask (`BRIDGE_FEAT_*`) scanned at load time.
    loaded_module_features: HashMap<String, u32>,
    /// Negative cache of failed/missing modules (cleared on hot-reload / cache reset) to avoid
    /// repeating disk/VFS probes and spamming 1,500+ error logs per frame.
    failed_modules: HashMap<String, String>,
    failed_modules_logged: HashSet<String>,
    task_factory_key: RegistryKey,
    game_state_key: RegistryKey,
    entity_states: HashMap<EntityId, RegistryKey>,
    autoload_modules: Vec<String>,
    autoload_states: HashMap<String, RegistryKey>,
    autoload_initialized: HashSet<String>,
    active_timers: Vec<ActiveTimer>,
    bus_listeners: Vec<BusListener>,
    next_audio_playing_id: u32,
    next_timer_id: u64,
    next_bus_handle: u64,
    is_autoload_context: bool,
    runtime_snapshot: ScriptRuntimeSnapshot,
    spatial_query_factory: Option<SpatialQueryFactory>,
    spring_arm_probe_provider: Option<Arc<dyn crate::snapshot::SpringArmProbeProvider>>,
    contact_registry: Option<Arc<engine_contact::ContactMatrixRegistry>>,
    initialized_entities: HashSet<EntityId>,
    running_tasks: Vec<RunningAbilityTask>,
    pending_events: Vec<GameplayEvent>,
    pending_cues: Vec<GameplayCueEvent>,
    cue_handler_modules: Vec<String>,
    active_flashes: HashMap<EntityId, ActiveColorFlash>,
    timed_despawns: Vec<(EntityId, f32)>,
    pub reloader: ScriptHotReloader,
    interrupt_counter: Arc<AtomicU64>,
    interrupt_limit: Arc<AtomicU64>,
    pub logs: Vec<ScriptLogEntry>,
    pub audio_backend_label: String,
    pub audio_bus_peaks_db: HashMap<String, f32>,
}

impl LuauRuntime {
    pub fn new(scripts_root: impl Into<PathBuf>) -> Result<Self, String> {
        let scripts_root = scripts_root.into();
        let lua = Lua::new();

        // Install safepoint execution budget watchdog (guards against infinite loops in scripts)
        let interrupt_counter = Arc::new(AtomicU64::new(0));
        let interrupt_limit = Arc::new(AtomicU64::new(DEFAULT_INTERRUPT_LIMIT));
        let ctr_clone = interrupt_counter.clone();
        let lim_clone = interrupt_limit.clone();
        lua.set_interrupt(move |_lua| {
            let count = ctr_clone.fetch_add(1, Ordering::Relaxed) + 1;
            let limit = lim_clone.load(Ordering::Relaxed);
            if limit > 0 && count > limit {
                return Err(mlua::Error::runtime(format!(
                    "Luau execution budget exceeded ({limit} safepoints — possible infinite loop)"
                )));
            }
            Ok(VmState::Continue)
        });

        // Strip unsafe or sandbox-escaping globals before locking the Luau sandbox
        {
            let globals = lua.globals();
            for unsafe_name in [
                "dofile",
                "loadfile",
                "load",
                "loadstring",
                "getfenv",
                "setfenv",
                "collectgarbage",
                "io",
                "os",
                "package",
                "debug",
            ] {
                let _ = globals.set(unsafe_name, Value::Nil);
            }
        }

        // Bootstrap pure-Luau coroutine yield bridge before sandboxing
        let task_factory: Function = lua
            .load(TASK_API_BOOTSTRAP_LUAU)
            .set_name("@splax_task_bootstrap")
            .eval()
            .map_err(|e| format!("Failed to bootstrap Luau task API: {e}"))?;
        let task_factory_key = lua
            .create_registry_value(task_factory)
            .map_err(|e| e.to_string())?;

        // Bind safe restricted `require()` BEFORE locking Luau sandbox once
        install_safe_require(&lua, &scripts_root)?;

        // Cap Luau heap allocation to prevent runaway script OOM in closed-source games
        let _ = lua.set_memory_limit(DEFAULT_MEMORY_LIMIT_BYTES);

        // Enable Luau native sandbox (read-only globals, safe isolated chunk environments)
        lua.sandbox(true)
            .map_err(|e| format!("Failed to enable Luau sandbox: {e}"))?;

        let _ = lua.load("math.randomseed(1337)").exec();

        let game_state_tbl = lua.create_table().map_err(|e| e.to_string())?;
        let game_state_key = lua
            .create_registry_value(game_state_tbl)
            .map_err(|e| e.to_string())?;

        let reloader = ScriptHotReloader::new(&scripts_root);
        Ok(Self {
            lua,
            scripts_root,
            vfs: None,
            scripts_dir_rel: "scripts".to_string(),
            rng_seed: 1337,
            last_hot_reload_poll: Instant::now() - HOT_RELOAD_POLL_INTERVAL,
            hot_reload_enabled: true,
            inline_modules: HashMap::new(),
            loaded_modules: HashMap::new(),
            loaded_module_hooks: HashMap::new(),
            loaded_module_features: HashMap::new(),
            failed_modules: HashMap::new(),
            failed_modules_logged: HashSet::new(),
            task_factory_key,
            game_state_key,
            entity_states: HashMap::new(),
            autoload_modules: Vec::new(),
            autoload_states: HashMap::new(),
            autoload_initialized: HashSet::new(),
            active_timers: Vec::new(),
            bus_listeners: Vec::new(),
            next_audio_playing_id: 1,
            next_timer_id: 1,
            next_bus_handle: 1,
            is_autoload_context: false,
            runtime_snapshot: ScriptRuntimeSnapshot::default(),
            spatial_query_factory: None,
            spring_arm_probe_provider: None,
            contact_registry: None,
            initialized_entities: HashSet::new(),
            running_tasks: Vec::new(),
            pending_events: Vec::new(),
            pending_cues: Vec::new(),
            cue_handler_modules: Vec::new(),
            active_flashes: HashMap::new(),
            timed_despawns: Vec::new(),
            reloader,
            interrupt_counter,
            interrupt_limit,
            logs: Vec::new(),
            audio_backend_label: "Native + Wwise Emulation".to_string(),
            audio_bus_peaks_db: HashMap::new(),
        })
    }

    /// Re-root both entry-module lookup AND sandboxed `require()` onto a new scripts directory.
    pub fn backend_kind(&self) -> ScriptBackendKind {
        ScriptBackendKind::MluaNative
    }

    pub fn set_scripts_root(&mut self, new_root: PathBuf) {
        self.scripts_root = new_root.clone();
        self.reloader = ScriptHotReloader::new(&new_root);
        if let Some(reg) = self.lua.app_data_ref::<RefCell<RequireState>>() {
            reg.borrow_mut().scripts_root = new_root;
        }
        self.clear_module_caches();
    }

    /// Bind a `Vfs` (Dev `DirVfs` or Shipping `SplaxPakVfs`) so both entry scripts and `require()`
    /// load transparently from project archives without hitting raw filesystem paths.
    pub fn set_vfs(&mut self, vfs: Option<Arc<dyn Vfs>>, scripts_dir_rel: impl Into<String>) {
        let rel = scripts_dir_rel.into().trim_matches('/').to_string();
        let shipping = vfs.as_ref().map(|v| v.is_shipping()).unwrap_or(false);
        self.hot_reload_enabled = !shipping;
        self.vfs = vfs.clone();
        self.scripts_dir_rel = if rel.is_empty() {
            "scripts".to_string()
        } else {
            rel.clone()
        };
        if let Some(reg) = self.lua.app_data_ref::<RefCell<RequireState>>() {
            let mut st = reg.borrow_mut();
            st.vfs = vfs;
            st.scripts_dir_rel = self.scripts_dir_rel.clone();
        }
        self.clear_module_caches();
    }

    pub fn set_hot_reload_enabled(&mut self, enabled: bool) {
        self.hot_reload_enabled = enabled;
    }

    pub fn set_memory_limit_bytes(&self, bytes: usize) {
        let _ = self.lua.set_memory_limit(bytes.max(4 * 1024 * 1024));
    }

    pub fn set_rng_seed(&mut self, seed: u64) {
        self.rng_seed = seed;
        let _ = self
            .lua
            .load(format!("math.randomseed({})", seed & 0x7FFF_FFFF))
            .exec();
    }

    pub fn clear_inline_modules(&mut self) {
        self.inline_modules.clear();
        if let Some(reg) = self.lua.app_data_ref::<RefCell<RequireState>>() {
            reg.borrow_mut().inline_modules.clear();
        }
        self.clear_module_caches();
    }

    pub fn clear_cue_handler_modules(&mut self) {
        self.cue_handler_modules.clear();
    }

    /// Update live per-tick input, camera, viewport, UI-click & scene snapshot.
    pub fn set_runtime_snapshot(&mut self, snapshot: ScriptRuntimeSnapshot) {
        self.runtime_snapshot = snapshot;
    }

    /// Inject a dependency-inverted read-only spatial probe provider (L3 -> L2.5) for `ctx.world.probe_spring_arm`.
    pub fn set_spring_arm_probe_provider(
        &mut self,
        provider: Option<Arc<dyn crate::snapshot::SpringArmProbeProvider>>,
    ) {
        self.spring_arm_probe_provider = provider;
    }

    pub fn clear_spring_arm_probe_provider(&mut self) {
        self.spring_arm_probe_provider = None;
    }

    /// Inject a shared read-only snapshot of the active `ContactMatrixRegistry` (zero serde cost!).
    pub fn set_contact_registry(&mut self, reg: Option<Arc<engine_contact::ContactMatrixRegistry>>) {
        self.contact_registry = reg;
    }

    /// Configure Godot-style Project Autoload Singletons (from `splax.project.ron` `scripts.autoloads`).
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

    /// Refresh read-only audio telemetry mirrored to Luau `ctx.audio.backend_kind()` / `get_bus_peak_db()`.
    pub fn set_audio_telemetry(
        &mut self,
        backend_label: impl Into<String>,
        bus_peaks_db: HashMap<String, f32>,
    ) {
        self.audio_backend_label = backend_label.into();
        self.audio_bus_peaks_db = bus_peaks_db;
    }

    fn ensure_entity_state(&mut self, owner: EntityId) -> mlua::Result<Table> {
        if let Some(key) = self.entity_states.get(&owner) {
            return self.lua.registry_value::<Table>(key);
        }
        let tbl = self.lua.create_table()?;
        let key = self.lua.create_registry_value(tbl.clone())?;
        self.entity_states.insert(owner, key);
        Ok(tbl)
    }

    fn ensure_autoload_state(&mut self, mod_name: &str) -> mlua::Result<Table> {
        if let Some(key) = self.autoload_states.get(mod_name) {
            return self.lua.registry_value::<Table>(key);
        }
        let tbl = self.lua.create_table()?;
        let key = self.lua.create_registry_value(tbl.clone())?;
        self.autoload_states.insert(mod_name.to_string(), key);
        Ok(tbl)
    }

    fn game_state_table(&self) -> mlua::Result<Table> {
        self.lua.registry_value::<Table>(&self.game_state_key)
    }

    fn required_bridge_features(&self) -> u32 {
        self.lua
            .app_data_ref::<RefCell<RequireState>>()
            .map(|r| r.borrow().required_features)
            .unwrap_or(0)
    }

    fn module_features(&self, module_name: &str) -> u32 {
        let req = self.required_bridge_features();
        if let Some(&f) = self.loaded_module_features.get(module_name) {
            return f | req;
        }
        if let Ok(norm) = normalize_module_name(module_name) {
            if let Some(&f) = self.loaded_module_features.get(&norm) {
                return f | req;
            }
        }
        BRIDGE_FEAT_ALL
    }

    fn report_module_load_error_once(
        &mut self,
        module_path: &str,
        err: String,
        out: &mut ScriptStepOutput,
    ) {
        let key = normalize_module_name(module_path).unwrap_or_else(|_| module_path.to_string());
        if self.failed_modules_logged.insert(key) {
            self.push_log(ScriptLogLevel::Error, module_path, err.clone());
            out.logs.push(ScriptLogEntry {
                level: ScriptLogLevel::Error,
                source: module_path.to_string(),
                message: err,
            });
        }
    }

    fn make_frame_bridge(
        &self,
        world: &GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> FrameBridge {
        self.make_frame_bridge_filtered(
            world,
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            BRIDGE_FEAT_ALL,
        )
    }

    fn make_frame_bridge_filtered(
        &self,
        world: &GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        features: u32,
    ) -> FrameBridge {
        let mut bridge = FrameBridge::from_world_filtered(
            world,
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            features,
        );
        if (features & BRIDGE_FEAT_AUDIO) != 0 {
            bridge.audio_backend_label = self.audio_backend_label.clone();
            bridge.audio_bus_peaks_db = self.audio_bus_peaks_db.clone();
        }
        bridge.mouse_pos = self.runtime_snapshot.mouse_pos;
        bridge.mouse_delta = self.runtime_snapshot.mouse_delta;
        bridge.mouse_wheel = self.runtime_snapshot.mouse_wheel;
        bridge.mouse_pressed = self.runtime_snapshot.mouse_pressed;
        bridge.mouse_just_pressed = self.runtime_snapshot.mouse_just_pressed;
        bridge.cursor_locked = self.runtime_snapshot.cursor_locked;
        bridge.cursor_capture_clicked = self.runtime_snapshot.cursor_capture_clicked;
        if (features & BRIDGE_FEAT_SPATIAL) != 0 {
            if let Some(ref factory) = self.spatial_query_factory {
                bridge.spatial_query = Some((factory)(world));
            }
        }
        if (features & BRIDGE_FEAT_INPUT) != 0 {
            bridge.keys_just_released = self.runtime_snapshot.keys_just_released.clone();
            bridge.input_actions = self.runtime_snapshot.input_actions.clone();
            bridge.enhanced_input = self.runtime_snapshot.enhanced_input.clone();
        }
        if (features & BRIDGE_FEAT_DEBUG) != 0 {
            bridge.cvar_snapshot = self.runtime_snapshot.cvar_snapshot.clone();
            bridge.profiler_stats = self.runtime_snapshot.profiler_stats.clone();
        }
        bridge.camera_eye = self.runtime_snapshot.camera_eye;
        bridge.camera_target = self.runtime_snapshot.camera_target;
        bridge.camera_fov_deg = self.runtime_snapshot.camera_fov_deg;
        bridge.camera_forward_xz = self.runtime_snapshot.camera_forward_xz;
        bridge.camera_right_xz = self.runtime_snapshot.camera_right_xz;
        if (features & crate::gas_bridge::BRIDGE_FEAT_SPRING_PROBE) != 0 {
            bridge.spring_arm_probe = self.spring_arm_probe_provider.clone();
        }
        if (features & crate::gas_bridge::BRIDGE_FEAT_CONTACT) != 0 {
            bridge.contact_registry = self.contact_registry.clone();
        }
        bridge.viewport_size = self.runtime_snapshot.viewport_size;
        if (features & BRIDGE_FEAT_UI) != 0 {
            bridge.clicked_ui_nodes = self.runtime_snapshot.clicked_ui_nodes.clone();
        }
        if (features & BRIDGE_FEAT_SCENE) != 0 {
            bridge.current_scene_uri = self.runtime_snapshot.current_scene_uri.clone();
        }
        bridge.vfs = self.vfs.clone();
        bridge.next_audio_playing_id = self.next_audio_playing_id;
        bridge.next_timer_id = self.next_timer_id;
        bridge.next_bus_handle = self.next_bus_handle;
        bridge.is_autoload_context = self.is_autoload_context;
        if (features & BRIDGE_FEAT_WORLD) != 0 {
            for (&eid, fl) in &self.active_flashes {
                bridge.colors.insert(eid, (fl.saved_color, fl.saved_ramp));
            }
        }
        bridge
    }

    /// Register an `engine-runtime`-provided spatial query factory (e.g. `WorldSpatialCache`)
    /// so `ctx.world.raycast` and `ctx.world.sphere_cast` run analytic SDF + Terrain sweeps with
    /// subtree & tag exclusions without coupling `engine-script` to `engine-scene`.
    pub fn set_spatial_query_factory(&mut self, factory: Option<SpatialQueryFactory>) {
        self.spatial_query_factory = factory;
    }

    pub fn set_interrupt_limit(&self, limit: u64) {
        self.interrupt_limit.store(limit, Ordering::Relaxed);
    }

    fn reset_interrupt_budget(&self) {
        self.interrupt_counter.store(0, Ordering::Relaxed);
    }

    /// Register an in-memory Luau module (used by unit tests & built-in presets; disk files under
    /// `scripts/` always override inline modules for live hot-reload!).
    pub fn register_inline_module(
        &mut self,
        module_name: impl Into<String>,
        source: impl Into<String>,
    ) {
        let Ok(norm) = normalize_module_name(&module_name.into()) else {
            return;
        };
        let src = source.into();
        self.inline_modules.insert(norm.clone(), src.clone());
        if let Some(reg) = self.lua.app_data_ref::<RefCell<RequireState>>() {
            let mut st = reg.borrow_mut();
            st.inline_modules.insert(norm, src);
        }
        // Invalidate all cached entry modules so any caller holding a `require()` upvalue refreshes cleanly
        self.clear_module_caches();
    }

    pub fn register_cue_handler_module(&mut self, module_name: impl Into<String>) {
        if let Ok(norm) = normalize_module_name(&module_name.into()) {
            if !self.cue_handler_modules.contains(&norm) {
                self.cue_handler_modules.push(norm);
            }
        }
    }

    /// Compile-check a Luau source string without executing it (used by `splax script check`).
    pub fn check_syntax(&self, source: &str, chunk_name: &str) -> Result<(), String> {
        self.reset_interrupt_budget();
        self.lua
            .load(source)
            .set_name(format!("@{chunk_name}"))
            .into_function()
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn clear_module_caches(&mut self) {
        for (_, key) in self.loaded_modules.drain() {
            let _ = self.lua.remove_registry_value(key);
        }
        self.loaded_module_hooks.clear();
        self.loaded_module_features.clear();
        self.failed_modules.clear();
        self.failed_modules_logged.clear();
        if let Some(reg) = self.lua.app_data_ref::<RefCell<RequireState>>() {
            let mut st = reg.borrow_mut();
            for (_, key) in st.require_cache.drain() {
                let _ = self.lua.remove_registry_value(key);
            }
            st.loading_stack.clear();
            st.required_features = 0;
        }
    }

    /// Reset all transient Play-mode runtime state (coroutines, initialized entities, queues, module cache)
    /// and re-seed deterministic Luau RNG (`math.randomseed`).
    pub fn reset_for_play(&mut self) {
        let seed = self.rng_seed;
        self.reset_for_play_with_seed(seed);
    }

    pub fn reset_for_play_with_seed(&mut self, seed: u64) {
        self.rng_seed = seed;
        for task in self.running_tasks.drain(..) {
            let _ = self.lua.remove_registry_value(task.thread_key);
        }
        for (_, key) in self.entity_states.drain() {
            let _ = self.lua.remove_registry_value(key);
        }
        for (_, key) in self.autoload_states.drain() {
            let _ = self.lua.remove_registry_value(key);
        }
        for t in self.active_timers.drain(..) {
            let _ = self.lua.remove_registry_value(t.callback_key);
        }
        for l in self.bus_listeners.drain(..) {
            let _ = self.lua.remove_registry_value(l.callback_key);
        }
        if let Ok(fresh_gs) = self.lua.create_table() {
            if let Ok(fresh_key) = self.lua.create_registry_value(fresh_gs) {
                let old = std::mem::replace(&mut self.game_state_key, fresh_key);
                let _ = self.lua.remove_registry_value(old);
            }
        }
        self.clear_module_caches();
        self.initialized_entities.clear();
        self.autoload_initialized.clear();
        self.pending_events.clear();
        self.pending_cues.clear();
        self.active_flashes.clear();
        self.timed_despawns.clear();
        self.next_audio_playing_id = 1;
        let _ = self
            .lua
            .load(format!("math.randomseed({})", seed & 0x7FFF_FFFF))
            .exec();
        if self.hot_reload_enabled {
            self.reloader.seed_mtimes();
        }
    }

    /// Reset per-scene entity state during `ctx.scene.load(...)` while PRESERVING `ctx.game_state`,
    /// Project Autoload Singletons (`autoload_states`), and persistent Autoload `ctx.bus` listeners!
    pub fn reset_for_scene_transition(&mut self) {
        for task in self.running_tasks.drain(..) {
            let _ = self.lua.remove_registry_value(task.thread_key);
        }
        for (_, key) in self.entity_states.drain() {
            let _ = self.lua.remove_registry_value(key);
        }
        for t in self.active_timers.drain(..) {
            let _ = self.lua.remove_registry_value(t.callback_key);
        }
        let mut kept_listeners = Vec::new();
        for l in self.bus_listeners.drain(..) {
            if l.persistent {
                kept_listeners.push(l);
            } else {
                let _ = self.lua.remove_registry_value(l.callback_key);
            }
        }
        self.bus_listeners = kept_listeners;
        self.initialized_entities.clear();
        self.pending_events.clear();
        self.pending_cues.clear();
        self.active_flashes.clear();
        self.timed_despawns.clear();
    }

    /// Clear cached module tables & require cache so subsequent ticks/abilities reload updated `.luau` files cleanly.
    pub fn reload_all(&mut self) -> Result<usize, String> {
        let count = self.loaded_modules.len();
        self.clear_module_caches();
        self.initialized_entities.clear();
        self.reloader.seed_mtimes();
        self.push_log(
            ScriptLogLevel::Info,
            "HotReload",
            format!("Reloaded Luau script cache ({count} cached module(s) cleared)"),
        );
        Ok(count)
    }

    /// Hot-reload a changed module (whether an entry script/ability or a `require()`d helper module):
    /// invalidates ALL cached module tables & `require()` caches so dependent callers drop stale upvalues,
    /// and syntax-checks the modified module immediately (without assuming helpers return a Table).
    pub fn reload_module(&mut self, module_name: &str) -> Result<(), String> {
        let norm = normalize_module_name(module_name)?;
        let source = self.resolve_module_source(&norm)?;
        self.check_syntax(&source, &norm)?;
        // Invalidate all cached entry modules and require() caches so dependent callers reload fresh upvalues!
        self.clear_module_caches();
        self.push_log(
            ScriptLogLevel::Info,
            "HotReload",
            format!("Hot-reloaded module '{norm}' (dependent caches invalidated)"),
        );
        Ok(())
    }

    /// Poll `scripts_root` for modified `.luau` files and hot-reload them automatically (throttled
    /// to 250ms and completely disabled in shipping `.splaxpak` mode).
    pub fn poll_hot_reload(&mut self) -> Vec<String> {
        if !self.hot_reload_enabled {
            return Vec::new();
        }
        let now = Instant::now();
        if now.duration_since(self.last_hot_reload_poll) < HOT_RELOAD_POLL_INTERVAL {
            return Vec::new();
        }
        self.last_hot_reload_poll = now;
        self.poll_hot_reload_now()
    }

    /// Force an immediate unthrottled hot-reload scan (used by explicit `splax script reload` & tests).
    pub fn poll_hot_reload_now(&mut self) -> Vec<String> {
        if !self.hot_reload_enabled {
            return Vec::new();
        }
        let changed = self.reloader.poll_changed_modules();
        let mut reloaded = Vec::new();
        for mod_name in changed {
            match self.reload_module(&mod_name) {
                Ok(()) => reloaded.push(mod_name),
                Err(err) => {
                    self.push_log(
                        ScriptLogLevel::Error,
                        &mod_name,
                        format!("Hot-reload failed: {err}"),
                    );
                }
            }
        }
        reloaded
    }

    pub fn running_task_count(&self) -> usize {
        self.running_tasks.len()
    }

    pub fn send_gameplay_event(&mut self, event: GameplayEvent) {
        self.pending_events.push(event);
    }

    pub fn push_log(&mut self, level: ScriptLogLevel, source: impl Into<String>, message: String) {
        let src = source.into();
        let hub_level = match level {
            ScriptLogLevel::Info => engine_debug::LogLevel::Info,
            ScriptLogLevel::Warn => engine_debug::LogLevel::Warn,
            ScriptLogLevel::Error => engine_debug::LogLevel::Error,
        };
        let cat = if src.starts_with("Ability.") || src.contains("abilities/") {
            engine_debug::LogCategory::Gas
        } else {
            engine_debug::LogCategory::Script
        };
        engine_debug::global_log_hub().push_structured(
            hub_level,
            cat,
            None,
            src.clone(),
            message.clone(),
            None,
            None,
            None,
        );
        self.logs.push(ScriptLogEntry {
            level,
            source: src,
            message,
        });
        if self.logs.len() > MAX_CONSOLE_LOGS {
            let excess = self.logs.len() - MAX_CONSOLE_LOGS;
            self.logs.drain(0..excess);
        }
    }

    fn resolve_module_source(&self, norm_name: &str) -> Result<String, String> {
        if let Some(ref vfs) = self.vfs {
            if let Some(src) = read_script_from_vfs(vfs.as_ref(), &self.scripts_dir_rel, norm_name) {
                return Ok(src);
            }
        }
        if let Some(src) = read_script_file(&self.scripts_root, norm_name) {
            return Ok(src);
        }
        if let Some(src) = self.inline_modules.get(norm_name) {
            return Ok(src.clone());
        }
        Err(format!(
            "Luau module '{norm_name}' not found under '{}' or inline registry",
            self.scripts_root.display()
        ))
    }

    /// Ensure `module_name` is loaded (or negative-cached on error) and return its cached
    /// `(hooks_mask, features_mask)` without fetching the Lua `Table` from the registry.
    fn ensure_module_meta(&mut self, module_name: &str) -> Result<(u32, u32), String> {
        // Zero-alloc fast path when `module_name` is already normalized.
        if let Some(&hooks) = self.loaded_module_hooks.get(module_name) {
            let feats = self
                .loaded_module_features
                .get(module_name)
                .copied()
                .unwrap_or(BRIDGE_FEAT_ALL);
            return Ok((hooks, feats | self.required_bridge_features()));
        }
        if let Some(err) = self.failed_modules.get(module_name) {
            return Err(err.clone());
        }
        let norm = normalize_module_name(module_name)?;
        if let Some(&hooks) = self.loaded_module_hooks.get(&norm) {
            let feats = self
                .loaded_module_features
                .get(&norm)
                .copied()
                .unwrap_or(BRIDGE_FEAT_ALL);
            return Ok((hooks, feats | self.required_bridge_features()));
        }
        if let Some(err) = self.failed_modules.get(&norm) {
            return Err(err.clone());
        }
        let (_, hooks, feats) = self.load_module_meta_norm(norm)?;
        Ok((hooks, feats | self.required_bridge_features()))
    }

    fn load_module_meta(&mut self, module_name: &str) -> Result<(Table, u32, u32), String> {
        if let Some(key) = self.loaded_modules.get(module_name) {
            let tbl = self
                .lua
                .registry_value::<Table>(key)
                .map_err(|e| format!("Cached module '{module_name}' error: {e}"))?;
            let hooks = self
                .loaded_module_hooks
                .get(module_name)
                .copied()
                .unwrap_or(u32::MAX);
            let feats = self
                .loaded_module_features
                .get(module_name)
                .copied()
                .unwrap_or(BRIDGE_FEAT_ALL);
            return Ok((tbl, hooks, feats | self.required_bridge_features()));
        }
        if let Some(err) = self.failed_modules.get(module_name) {
            return Err(err.clone());
        }
        let norm = normalize_module_name(module_name)?;
        if let Some(key) = self.loaded_modules.get(&norm) {
            let tbl = self
                .lua
                .registry_value::<Table>(key)
                .map_err(|e| format!("Cached module '{norm}' error: {e}"))?;
            let hooks = self
                .loaded_module_hooks
                .get(&norm)
                .copied()
                .unwrap_or(u32::MAX);
            let feats = self
                .loaded_module_features
                .get(&norm)
                .copied()
                .unwrap_or(BRIDGE_FEAT_ALL);
            return Ok((tbl, hooks, feats | self.required_bridge_features()));
        }
        if let Some(err) = self.failed_modules.get(&norm) {
            return Err(err.clone());
        }
        let (tbl, hooks, feats) = self.load_module_meta_norm(norm)?;
        Ok((tbl, hooks, feats | self.required_bridge_features()))
    }

    fn load_module_meta_norm(&mut self, norm: String) -> Result<(Table, u32, u32), String> {
        let source = match self.resolve_module_source(&norm) {
            Ok(s) => s,
            Err(err) => {
                self.failed_modules.insert(norm, err.clone());
                return Err(err);
            }
        };
        let feats = scan_source_bridge_features(&source);
        self.reset_interrupt_budget();
        let val: Value = match self
            .lua
            .load(&source)
            .set_name(format!("@{norm}"))
            .eval()
        {
            Ok(v) => v,
            Err(e) => {
                let err = format!("Failed to load Luau module '{norm}': {e}");
                self.failed_modules.insert(norm, err.clone());
                return Err(err);
            }
        };
        let Value::Table(tbl) = val else {
            let err = format!("Luau module '{norm}' must return a table");
            self.failed_modules.insert(norm, err.clone());
            return Err(err);
        };
        let hooks = compute_module_hooks_mask(&tbl);
        let key = self
            .lua
            .create_registry_value(tbl.clone())
            .map_err(|e| e.to_string())?;
        self.loaded_module_hooks.insert(norm.clone(), hooks);
        self.loaded_module_features.insert(norm.clone(), feats);
        self.loaded_modules.insert(norm, key);
        Ok((tbl, hooks, feats))
    }

    fn load_module_table(&mut self, module_name: &str) -> Result<Table, String> {
        self.load_module_meta(module_name).map(|(tbl, _, _)| tbl)
    }

    /// Evaluate a Luau `ExecutionCalculation` function (`"module:func"` or `"calcs/damage:calc_slam"`)
    /// for a `ModifierMagnitude::CustomCalc` modifier.
    pub fn eval_custom_calc(
        &mut self,
        fn_spec: &str,
        source_attrs: Option<&AttributeSet>,
        target_attrs: &AttributeSet,
        set_by_caller: &BTreeMap<String, f32>,
    ) -> Result<f32, String> {
        let (mod_part, fn_name) = fn_spec
            .split_once(':')
            .unwrap_or(("calcs/custom_calcs", fn_spec));
        let tbl = self.load_module_table(mod_part)?;
        let func: Function = tbl
            .get(fn_name)
            .map_err(|e| format!("CustomCalc function '{fn_spec}' not found: {e}"))?;

        let src_tbl = self.lua.create_table().map_err(|e| e.to_string())?;
        if let Some(sa) = source_attrs {
            for (k, v) in &sa.attributes {
                let _ = src_tbl.set(k.as_str(), v.current);
            }
        }
        let dst_tbl = self.lua.create_table().map_err(|e| e.to_string())?;
        for (k, v) in &target_attrs.attributes {
            let _ = dst_tbl.set(k.as_str(), v.current);
        }
        let sbc_tbl = self.lua.create_table().map_err(|e| e.to_string())?;
        for (k, v) in set_by_caller {
            let _ = sbc_tbl.set(k.as_str(), *v);
        }

        self.reset_interrupt_budget();
        let val: f32 = func
            .call((src_tbl, dst_tbl, sbc_tbl))
            .map_err(|e| format!("CustomCalc '{fn_spec}' runtime error: {e}"))?;
        if !val.is_finite() {
            return Err(format!("CustomCalc '{fn_spec}' returned non-finite value"));
        }
        Ok(val)
    }

    /// Apply a `GameplayEffectDef` onto `target`, evaluating any `CustomCalc` modifiers in Luau first.
    pub fn apply_effect_with_custom_calc(
        &mut self,
        world: &mut GameWorld,
        source: EntityId,
        target: EntityId,
        def: GameplayEffectDef,
        set_by_caller: BTreeMap<String, f32>,
    ) -> Result<EffectApplyResult, String> {
        let source_attrs = world.hecs_entity(source).and_then(|e| {
            world.ecs.get::<&mut AbilitySystemComp>(e).ok().map(|mut a| {
                a.ensure_runtime_init();
                a.attributes.clone()
            })
        });
        let target_attrs = world
            .hecs_entity(target)
            .and_then(|e| {
                world.ecs.get::<&mut AbilitySystemComp>(e).ok().map(|mut a| {
                    a.ensure_runtime_init();
                    a.attributes.clone()
                })
            })
            .ok_or_else(|| format!("Target entity #{} has no AbilitySystemComp", target.0))?;

        let mut custom_overrides: Vec<Option<f32>> = Vec::with_capacity(def.modifiers.len());
        for m in &def.modifiers {
            if let ModifierMagnitude::CustomCalc {
                function_name,
                fallback,
            } = &m.magnitude
            {
                match self.eval_custom_calc(
                    function_name,
                    source_attrs.as_ref(),
                    &target_attrs,
                    &set_by_caller,
                ) {
                    Ok(v) => custom_overrides.push(Some(v)),
                    Err(err) => {
                        self.push_log(ScriptLogLevel::Error, function_name, err);
                        custom_overrides.push(Some(*fallback));
                    }
                }
            } else {
                custom_overrides.push(None);
            }
        }

        let te = world
            .hecs_entity(target)
            .ok_or_else(|| format!("Target entity #{} not found", target.0))?;
        let res = {
            let mut asc = world
                .ecs
                .get::<&mut AbilitySystemComp>(te)
                .map_err(|_| format!("Target entity #{} has no AbilitySystemComp", target.0))?;
            asc.apply_effect(
                def,
                source.0,
                target.0,
                source_attrs.as_ref(),
                set_by_caller,
                &custom_overrides,
            )
        };
        if res.applied {
            self.pending_cues.extend(res.cues.clone());
        }
        Ok(res)
    }

    /// Try to activate a granted `GameplayAbility` on `owner`, launching its Luau coroutine if a
    /// `script_module` is configured (or committing immediately for pure-data abilities).
    pub fn try_activate_ability(
        &mut self,
        world: &mut GameWorld,
        owner: EntityId,
        ability_id: &str,
        target: Option<EntityId>,
        sim_time: f32,
    ) -> Result<(u64, ScriptStepOutput), String> {
        let mut out = ScriptStepOutput::default();
        let handle = self.activate_ability_inner(
            world,
            owner,
            ability_id,
            target,
            1.0 / 60.0,
            sim_time,
            &HashSet::new(),
            &HashSet::new(),
            &mut out,
            0,
        )?;
        Ok((handle, out))
    }

    /// Cancel specific already-ended ASC ability handles on `owner`, dropping their Luau coroutines
    /// and running `on_end(ctx, true)` cleanup.
    pub fn cancel_handles(
        &mut self,
        world: &mut GameWorld,
        owner: EntityId,
        handles: &[u64],
        sim_time: f32,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        if handles.is_empty() {
            return out;
        }
        let pairs: Vec<(EntityId, u64)> = handles.iter().map(|&h| (owner, h)).collect();
        self.cancel_task_handles(
            world,
            &pairs,
            1.0 / 60.0,
            sim_time,
            &HashSet::new(),
            &HashSet::new(),
            &mut out,
            0,
        );
        out
    }

    /// Cancel all active abilities on `owner` whose `ability_tags` match `tags`, dropping their Luau
    /// coroutines and running `on_end(ctx, true)` cleanup. Returns `(cancelled_count, side_effects)`.
    pub fn cancel_abilities_with_tags(
        &mut self,
        world: &mut GameWorld,
        owner: EntityId,
        tags: &[GameplayTag],
        sim_time: f32,
    ) -> (usize, ScriptStepOutput) {
        let cancelled: Vec<(EntityId, u64)> = world
            .hecs_entity(owner)
            .and_then(|e| {
                world
                    .ecs
                    .get::<&mut AbilitySystemComp>(e)
                    .ok()
                    .map(|mut asc| {
                        asc.cancel_abilities_with_tags(tags)
                            .into_iter()
                            .map(|h| (owner, h))
                            .collect()
                    })
            })
            .unwrap_or_default();
        let count = cancelled.len();
        let mut out = ScriptStepOutput::default();
        self.cancel_task_handles(
            world,
            &cancelled,
            1.0 / 60.0,
            sim_time,
            &HashSet::new(),
            &HashSet::new(),
            &mut out,
            0,
        );
        (count, out)
    }

    /// Advance Luau scripting & GAS by one fixed simulation tick (`dt` seconds).
    pub fn step_tick(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        if !dt.is_finite() || dt <= 0.0 {
            return out;
        }

        // 0. Poll disk hot-reloader (firing Godot-style `on_reload(ctx, self)` preserving state) & advance VFX timers
        let reloaded_mods = self.poll_hot_reload();
        if !reloaded_mods.is_empty() {
            let reloaded_set: HashSet<String> = reloaded_mods.into_iter().collect();
            let active_scripts = collect_active_script_entities(world);
            let mut reload_bridge: Option<FrameBridge> = None;
            for (eid, sc) in active_scripts {
                if !self.initialized_entities.contains(&eid) {
                    continue;
                }
                let norm = normalize_module_name(&sc.script_path).unwrap_or_default();
                if reloaded_set.contains(&norm) || !reloaded_set.is_empty() {
                    let cmds = self.invoke_script_hook_with_bridge(
                        world,
                        eid,
                        &sc.script_path,
                        "on_reload",
                        &sc.params,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        None,
                        &mut out,
                        &mut reload_bridge,
                        0,
                    );
                    if !cmds.is_empty() {
                        if commands_mutate_world(&cmds) {
                            reload_bridge = None;
                        }
                        self.flush_commands(
                            world,
                            cmds,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            &mut out,
                            0,
                        );
                    }
                }
            }
        }
        self.tick_vfx_timers(world, dt, &mut out);

        // 0b. Ensure & tick Project Autoload Singletons (`splax.project.ron` `scripts.autoloads`)
        self.step_autoloads(world, dt, sim_time, keys_pressed, keys_just_pressed, &mut out);

        // 0c. Advance general `ctx.timer` timers (`after` / `every`)
        self.tick_script_timers(world, dt, sim_time, keys_pressed, keys_just_pressed, &mut out);

        // 0d. Dispatch Godot-style `on_input` / `on_unhandled_input` AND Enhanced Input `on_action` callbacks
        self.dispatch_enhanced_action_events(world, dt, sim_time, keys_pressed, keys_just_pressed, &mut out);
        self.dispatch_input_events(world, dt, sim_time, keys_pressed, keys_just_pressed, &mut out);

        // 1. Ensure runtime init on all active AbilitySystemComp entities & tick their GEs/timers
        let active_asc_ids = collect_active_asc_ids(world);
        let mut newly_cancelled: Vec<(EntityId, u64)> = Vec::new();
        for &id in &active_asc_ids {
            let Some(e) = world.hecs_entity(id) else {
                continue;
            };
            if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                asc.ensure_runtime_init();
                let cues = asc.tick(dt, id.0);
                self.pending_cues.extend(cues);
                for h in asc.cancel_newly_blocked_abilities() {
                    newly_cancelled.push((id, h));
                }
            }
        }
        if !newly_cancelled.is_empty() {
            self.cancel_task_handles(
                world,
                &newly_cancelled,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                &mut out,
                0,
            );
        }

        // 2. Input-key & Enhanced Input Action triggered GameplayAbilities (`AbilityDef.input_key` / `input_action`)
        if !active_asc_ids.is_empty()
            && (!keys_just_pressed.is_empty()
                || !self.runtime_snapshot.enhanced_input.players.is_empty())
        {
            let mut to_activate: Vec<(EntityId, String)> = Vec::new();
            for &id in &active_asc_ids {
                if !world.is_effective_active(id) {
                    continue;
                }
                let Some(e) = world.hecs_entity(id) else {
                    continue;
                };
                let player_idx = world
                    .ecs
                    .get::<&engine_input::PlayerInputComp>(e)
                    .map(|p| p.player_index)
                    .unwrap_or(0);
                if let Ok(asc) = world.ecs.get::<&AbilitySystemComp>(e) {
                    for spec in &asc.granted_abilities {
                        let mut matched = false;
                        if let Some(ref act_name) = spec.def.input_action {
                            let req_ev = spec
                                .def
                                .input_trigger
                                .as_deref()
                                .and_then(engine_input::TriggerEvent::parse)
                                .unwrap_or(engine_input::TriggerEvent::Triggered);
                            if let Some(p_snap) =
                                self.runtime_snapshot.enhanced_input.player(player_idx)
                            {
                                if let Some(st) = p_snap.actions.get(act_name) {
                                    matched = match req_ev {
                                        engine_input::TriggerEvent::Started => st.started,
                                        engine_input::TriggerEvent::Ongoing => st.ongoing,
                                        engine_input::TriggerEvent::Triggered => st.triggered,
                                        engine_input::TriggerEvent::Completed => st.completed,
                                        engine_input::TriggerEvent::Canceled => st.canceled,
                                        engine_input::TriggerEvent::None => false,
                                    };
                                }
                            }
                        }
                        if !matched {
                            if let Some(ref key) = spec.def.input_key {
                                if keys_just_pressed.contains(&key.to_ascii_lowercase()) {
                                    matched = true;
                                }
                            }
                        }
                        if matched {
                            to_activate.push((id, spec.def.id.clone()));
                        }
                    }
                }
            }
            for (eid, ab_id) in to_activate {
                if let Err(reason) = self.activate_ability_inner(
                    world,
                    eid,
                    &ab_id,
                    None,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                    0,
                ) {
                    self.push_log(
                        ScriptLogLevel::Info,
                        &ab_id,
                        format!("Cannot activate on #{}: {reason}", eid.0),
                    );
                }
            }
        }

        // 3. Init any newly active `ScriptComp` entities (`on_enter_tree` / `on_ready` / `on_init`)
        let initial_scripts = collect_active_script_entities(world);
        for (id, _) in &initial_scripts {
            if !self.initialized_entities.contains(id) {
                self.ensure_script_initialized(
                    world,
                    *id,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                );
            }
        }

        // 4. Advance & resume suspended coroutine `AbilityTask`s
        let events_snapshot = std::mem::take(&mut self.pending_events);
        self.resume_ready_tasks(
            world,
            &events_snapshot,
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            &mut out,
        );

        // 5. Dispatch `GameplayEvent`s to `ScriptComp.on_event(ctx, tag, magnitude, payload)`
        if !events_snapshot.is_empty() {
            for ev in &events_snapshot {
                let target_id = EntityId(ev.target);
                if !world.is_effective_active(target_id) {
                    continue;
                }
                self.ensure_script_initialized(
                    world,
                    target_id,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                );
                let Some(e) = world.hecs_entity(target_id) else {
                    continue;
                };
                let sc_opt = world.ecs.get::<&ScriptComp>(e).ok().map(|s| (*s).clone());
                if let Some(sc) = sc_opt {
                    if sc.enabled && !sc.script_path.trim().is_empty() {
                        let cmds = self.invoke_script_hook(
                            world,
                            target_id,
                            &sc.script_path,
                            "on_event",
                            &sc.params,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            Some(ev),
                            &mut out,
                        );
                        self.flush_commands(
                            world,
                            cmds,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            &mut out,
                            0,
                        );
                    }
                }
            }
        }

        // 6. Tick all active `ScriptComp` entities (`on_physics_tick(ctx, self, dt)` + legacy `on_tick(ctx, dt)`)
        //    Queries ONLY active `ScriptComp` entities, skips modules without tick hooks via bitmask,
        //    and reuses a single `FrameBridge` snapshot across read-only / non-world-mutating hooks!
        let tick_scripts = collect_active_script_entities(world);
        if !tick_scripts.is_empty() {
            // Ensure any mid-tick spawned script entities are initialized first.
            for (id, _) in &tick_scripts {
                if !self.initialized_entities.contains(id) {
                    self.ensure_script_initialized(
                        world,
                        *id,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        &mut out,
                    );
                }
            }
            // Pre-resolve cached hook bitmasks & compute the union of needed FrameBridge subsystems.
            let mut runnable: Vec<(EntityId, ScriptComp, u32)> = Vec::new();
            let mut union_features = 0u32;
            for (id, sc) in tick_scripts {
                match self.ensure_module_meta(&sc.script_path) {
                    Ok((hooks, feats)) => {
                        if (hooks & (HOOK_ON_PHYSICS_TICK | HOOK_ON_TICK)) != 0 {
                            union_features |= feats;
                            runnable.push((id, sc, hooks));
                        }
                    }
                    Err(err) => {
                        self.report_module_load_error_once(&sc.script_path, err, &mut out);
                    }
                }
            }
            let mut shared_bridge: Option<FrameBridge> = None;
            for (id, sc, hooks) in runnable {
                if shared_bridge.is_none() && !world.is_effective_active(id) {
                    continue;
                }
                if (hooks & HOOK_ON_PHYSICS_TICK) != 0 {
                    let phys_cmds = self.invoke_script_hook_with_bridge(
                        world,
                        id,
                        &sc.script_path,
                        "on_physics_tick",
                        &sc.params,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        None,
                        &mut out,
                        &mut shared_bridge,
                        union_features,
                    );
                    if !phys_cmds.is_empty() {
                        if commands_mutate_world(&phys_cmds) {
                            shared_bridge = None;
                        }
                        self.flush_commands(
                            world,
                            phys_cmds,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            &mut out,
                            0,
                        );
                    }
                }
                if (hooks & HOOK_ON_TICK) != 0 {
                    if shared_bridge.is_none() && !world.is_effective_active(id) {
                        continue;
                    }
                    let cmds = self.invoke_script_hook_with_bridge(
                        world,
                        id,
                        &sc.script_path,
                        "on_tick",
                        &sc.params,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        None,
                        &mut out,
                        &mut shared_bridge,
                        union_features,
                    );
                    if !cmds.is_empty() {
                        if commands_mutate_world(&cmds) {
                            shared_bridge = None;
                        }
                        self.flush_commands(
                            world,
                            cmds,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            &mut out,
                            0,
                        );
                    }
                }
            }
        }

        // 7. Dispatch queued `GameplayCueEvent`s to registered Luau Cue handler modules AND Autoload `on_gameplay_cue`
        let cues_batch = std::mem::take(&mut self.pending_cues);
        if !cues_batch.is_empty() {
            out.cues.extend(cues_batch.iter().cloned());
            let handlers = self.cue_handler_modules.clone();
            for cue in &cues_batch {
                for mod_name in &handlers {
                    let cmds = self.invoke_cue_handler(
                        world,
                        mod_name,
                        cue,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        &mut out,
                    );
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        &mut out,
                        0,
                    );
                }
                if !self.autoload_modules.is_empty() {
                    let cue_json = serde_json::json!({
                        "tag": cue.cue_tag.0,
                        "source": cue.source_entity,
                        "target": cue.target_entity,
                        "magnitude": cue.magnitude,
                        "pos": cue.position,
                    });
                    self.notify_autoload_hook(
                        world,
                        "on_gameplay_cue",
                        &cue_json,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        &mut out,
                    );
                }
            }
        }

        out
    }

    /// Advance active hit-flash material timers & auto-expiring VFX entity TTLs.
    fn tick_vfx_timers(&mut self, world: &mut GameWorld, dt: f32, out: &mut ScriptStepOutput) {
        if !self.active_flashes.is_empty() {
            let mut expired: Vec<(EntityId, [u8; 3], u8)> = Vec::new();
            for (&eid, fl) in &mut self.active_flashes {
                fl.remaining -= dt;
                if fl.remaining <= 1e-5 {
                    expired.push((eid, fl.saved_color, fl.saved_ramp));
                }
            }
            for (eid, color, ramp) in expired {
                self.active_flashes.remove(&eid);
                if let Some(e) = world.hecs_entity(eid) {
                    if let Ok(mut mat) = world.ecs.get::<&mut PixelMaterialComp>(e) {
                        mat.color = color;
                        mat.ramp_id = ramp;
                        out.dirty_instances.push(eid);
                    }
                }
            }
        }
        if !self.timed_despawns.is_empty() {
            let mut expired_ids: Vec<EntityId> = Vec::new();
            self.timed_despawns.retain_mut(|(eid, rem)| {
                *rem -= dt;
                if *rem <= 1e-5 {
                    expired_ids.push(*eid);
                    false
                } else {
                    true
                }
            });
            for eid in expired_ids {
                self.active_flashes.remove(&eid);
                if world.despawn(eid).is_some() {
                    self.initialized_entities.remove(&eid);
                    out.structure_changed = true;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_script_initialized(
        &mut self,
        world: &mut GameWorld,
        id: EntityId,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) {
        if !world.is_effective_active(id) || self.initialized_entities.contains(&id) {
            return;
        }
        let Some(e) = world.hecs_entity(id) else {
            return;
        };
        let script_opt = world.ecs.get::<&ScriptComp>(e).ok().map(|s| (*s).clone());
        if let Some(sc) = script_opt {
            if sc.enabled && !sc.script_path.trim().is_empty() {
                self.initialized_entities.insert(id);
                let hooks = match self.ensure_module_meta(&sc.script_path) {
                    Ok((h, _)) => h,
                    Err(err) => {
                        self.report_module_load_error_once(&sc.script_path, err, out);
                        return;
                    }
                };
                if (hooks & (HOOK_ON_ENTER_TREE | HOOK_ON_READY | HOOK_ON_INIT)) == 0 {
                    return;
                }
                // Godot-style tree entry -> ready (fallback to legacy `on_init`)
                let mut init_bridge: Option<FrameBridge> = None;
                for (hook, bit) in [
                    ("on_enter_tree", HOOK_ON_ENTER_TREE),
                    ("on_ready", HOOK_ON_READY),
                    ("on_init", HOOK_ON_INIT),
                ] {
                    if (hooks & bit) == 0 {
                        continue;
                    }
                    let cmds = self.invoke_script_hook_with_bridge(
                        world,
                        id,
                        &sc.script_path,
                        hook,
                        &sc.params,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        None,
                        out,
                        &mut init_bridge,
                        0,
                    );
                    if !cmds.is_empty() {
                        if commands_mutate_world(&cmds) {
                            init_bridge = None;
                        }
                        self.flush_commands(
                            world,
                            cmds,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            out,
                            0,
                        );
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn activate_ability_inner(
        &mut self,
        world: &mut GameWorld,
        owner: EntityId,
        ability_id: &str,
        target: Option<EntityId>,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
        depth: usize,
    ) -> Result<u64, String> {
        if depth >= MAX_COMMAND_FLUSH_DEPTH {
            return Err("Max nested ability activation depth exceeded".to_string());
        }
        let e = world
            .hecs_entity(owner)
            .ok_or_else(|| format!("Owner entity #{} not found", owner.0))?;
        let (handle, cancelled, script_module) = {
            let mut asc = world
                .ecs
                .get::<&mut AbilitySystemComp>(e)
                .map_err(|_| format!("Entity #{} has no AbilitySystemComp", owner.0))?;
            let mod_path = asc
                .find_ability(ability_id)
                .and_then(|s| s.def.script_module.clone());
            let (h, canc) = asc.begin_ability_activation(ability_id, target.map(|t| t.0))?;
            let tagged_canc: Vec<(EntityId, u64)> = canc.into_iter().map(|ch| (owner, ch)).collect();
            (h, tagged_canc, mod_path)
        };

        if !cancelled.is_empty() {
            self.cancel_task_handles(
                world,
                &cancelled,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                out,
                depth + 1,
            );
        }

        let Some(mod_path) = script_module else {
            // Pure data-driven ability (no Luau script): commit & end immediately
            if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                let cues = asc.commit_ability(ability_id, owner.0)?;
                self.pending_cues.extend(cues);
                asc.end_ability(handle);
            }
            return Ok(handle);
        };

        let tbl = match self.load_module_table(&mod_path) {
            Ok(t) => t,
            Err(err) => {
                if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                    asc.end_ability(handle);
                }
                self.push_log(ScriptLogLevel::Error, &mod_path, err.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: mod_path,
                    message: err.clone(),
                });
                return Err(err);
            }
        };

        let Ok(on_activate) = tbl.get::<Function>("on_activate") else {
            if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                asc.end_ability(handle);
            }
            return Err(format!("Ability module '{mod_path}' missing 'on_activate(ctx)'"));
        };

        // Fetch task_factory BEFORE installing FrameBridge so no early `?` can leak app_data or ASC handle!
        let task_factory: Function = match self.lua.registry_value(&self.task_factory_key) {
            Ok(f) => f,
            Err(err) => {
                if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                    asc.end_ability(handle);
                }
                return Err(err.to_string());
            }
        };

        let ab_features = self.module_features(&mod_path) | BRIDGE_FEAT_GAS;
        let bridge = self.make_frame_bridge_filtered(
            world,
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            ab_features,
        );
        self.lua.set_app_data(RefCell::new(bridge));

        let ctx_res = build_script_context(
            &self.lua,
            owner,
            target,
            Some(ability_id),
            ability_id,
            &BTreeMap::new(),
            Some(&task_factory),
        );

        let thread_res = ctx_res.and_then(|ctx| {
            let thread = self.lua.create_thread(on_activate)?;
            self.reset_interrupt_budget();
            let yielded: Value = thread.resume(ctx)?;
            Ok((thread, yielded))
        });

        let (cmds, logs) = self.take_bridge_outputs();
        self.record_logs(&logs, out);

        match thread_res {
            Ok((thread, yielded)) => {
                let still_suspended = thread.status() == ThreadStatus::Resumable;
                if still_suspended {
                    let wait = parse_wait_condition(&yielded, owner)
                        .unwrap_or(TaskWaitCondition::NextTick);
                    let thread_key = match self.lua.create_registry_value(thread) {
                        Ok(k) => k,
                        Err(err) => {
                            if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                                asc.end_ability(handle);
                            }
                            return Err(err.to_string());
                        }
                    };
                    self.running_tasks.push(RunningAbilityTask {
                        handle,
                        owner,
                        ability_id: ability_id.to_string(),
                        module_path: mod_path.clone(),
                        target,
                        thread_key,
                        wait,
                    });
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        depth + 1,
                    );
                } else {
                    // Flush `on_activate` commands BEFORE `on_end` so causal order & state are preserved!
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        depth + 1,
                    );
                    self.finish_ability_end(
                        world,
                        owner,
                        handle,
                        ability_id,
                        &mod_path,
                        target,
                        false,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        depth + 1,
                    );
                }
                Ok(handle)
            }
            Err(err) => {
                let msg = format!("Ability '{ability_id}' error: {err}");
                self.push_log(ScriptLogLevel::Error, ability_id, msg.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: ability_id.to_string(),
                    message: msg.clone(),
                });
                self.flush_commands(
                    world,
                    cmds,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    out,
                    depth + 1,
                );
                self.finish_ability_end(
                    world,
                    owner,
                    handle,
                    ability_id,
                    &mod_path,
                    target,
                    true,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    out,
                    depth + 1,
                );
                Err(msg)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resume_ready_tasks(
        &mut self,
        world: &mut GameWorld,
        events: &[GameplayEvent],
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) {
        // Snapshot existing `(owner, handle)` pairs so mid-tick cancellations never shift/skip indices
        // and mid-tick spawned abilities are NEVER double-ticked in the same frame!
        let snapshot: Vec<(EntityId, u64)> = self
            .running_tasks
            .iter()
            .map(|t| (t.owner, t.handle))
            .collect();

        for (snap_owner, snap_handle) in snapshot {
            let Some(pos) = self
                .running_tasks
                .iter()
                .position(|t| t.owner == snap_owner && t.handle == snap_handle)
            else {
                // Already cancelled/removed by an earlier task in this tick
                continue;
            };

            // If owner despawned or became inactive, cleanly end ASC ability + drop coroutine RegistryKey
            if world.hecs_entity(snap_owner).is_none() || !world.is_effective_active(snap_owner) {
                let task = self.running_tasks.remove(pos);
                let _ = self.lua.remove_registry_value(task.thread_key);
                self.finish_ability_end(
                    world,
                    task.owner,
                    task.handle,
                    &task.ability_id,
                    &task.module_path,
                    task.target,
                    true,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    out,
                    0,
                );
                continue;
            }

            let mut resume_event: Option<GameplayEvent> = None;
            let ready = match &mut self.running_tasks[pos].wait {
                TaskWaitCondition::Delay { remaining } => {
                    *remaining -= dt;
                    *remaining <= 1e-5
                }
                TaskWaitCondition::NextTick => true,
                TaskWaitCondition::Event { tag } => {
                    if let Some(ev) = events
                        .iter()
                        .find(|ev| ev.target == snap_owner.0 && ev.tag.matches(tag))
                    {
                        resume_event = Some(ev.clone());
                        true
                    } else {
                        false
                    }
                }
                TaskWaitCondition::TagAdded { target, tag } => world
                    .hecs_entity(*target)
                    .and_then(|e| world.ecs.get::<&AbilitySystemComp>(e).ok().map(|a| a.has_tag(tag)))
                    .unwrap_or(false),
                TaskWaitCondition::TagRemoved { target, tag } => !world
                    .hecs_entity(*target)
                    .and_then(|e| world.ecs.get::<&AbilitySystemComp>(e).ok().map(|a| a.has_tag(tag)))
                    .unwrap_or(false),
            };

            if !ready {
                continue;
            }

            let mut task = self.running_tasks.remove(pos);
            let ab_features = self.module_features(&task.module_path) | BRIDGE_FEAT_GAS;
            let mut bridge = self.make_frame_bridge_filtered(
                world,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                ab_features,
            );
            bridge.set_invocation_context(
                task.owner,
                task.target,
                Some(&task.ability_id),
                &task.ability_id,
            );
            self.lua.set_app_data(RefCell::new(bridge));

            let resume_res: mlua::Result<(ThreadStatus, Value)> = (|| {
                let thread: Thread = self.lua.registry_value(&task.thread_key)?;
                let arg = match resume_event {
                    Some(ev) => {
                        let tbl = self.lua.create_table()?;
                        tbl.set("tag", ev.tag.0.as_str())?;
                        tbl.set("instigator", ev.instigator)?;
                        tbl.set("target", ev.target)?;
                        tbl.set("magnitude", ev.magnitude)?;
                        let payload_val = if ev.payload.is_null() {
                            Value::Nil
                        } else {
                            self.lua.to_value(&ev.payload)?
                        };
                        tbl.set("payload", payload_val)?;
                        Value::Table(tbl)
                    }
                    None => Value::Nil,
                };
                self.reset_interrupt_budget();
                let yielded: Value = thread.resume(arg)?;
                Ok((thread.status(), yielded))
            })();

            let (cmds, logs) = self.take_bridge_outputs();
            self.record_logs(&logs, out);

            match resume_res {
                Ok((ThreadStatus::Resumable, yielded)) => {
                    task.wait = parse_wait_condition(&yielded, task.owner)
                        .unwrap_or(TaskWaitCondition::NextTick);
                    self.running_tasks.push(task);
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        0,
                    );
                }
                Ok((_, _)) => {
                    let _ = self.lua.remove_registry_value(task.thread_key);
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        0,
                    );
                    self.finish_ability_end(
                        world,
                        task.owner,
                        task.handle,
                        &task.ability_id,
                        &task.module_path,
                        task.target,
                        false,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        1,
                    );
                }
                Err(err) => {
                    let _ = self.lua.remove_registry_value(task.thread_key);
                    let msg = format!("Ability '{}' coroutine error: {err}", task.ability_id);
                    self.push_log(ScriptLogLevel::Error, &task.ability_id, msg.clone());
                    out.logs.push(ScriptLogEntry {
                        level: ScriptLogLevel::Error,
                        source: task.ability_id.clone(),
                        message: msg,
                    });
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        0,
                    );
                    self.finish_ability_end(
                        world,
                        task.owner,
                        task.handle,
                        &task.ability_id,
                        &task.module_path,
                        task.target,
                        true,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        1,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cancel_task_handles(
        &mut self,
        world: &mut GameWorld,
        owner_handles: &[(EntityId, u64)],
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
        depth: usize,
    ) {
        if owner_handles.is_empty() {
            return;
        }
        // Extract ALL matching tasks first so re-entrant `on_end` callbacks cannot shift/skip indices!
        let mut extracted = Vec::new();
        let mut i = 0;
        while i < self.running_tasks.len() {
            let key = (self.running_tasks[i].owner, self.running_tasks[i].handle);
            if owner_handles.contains(&key) {
                extracted.push(self.running_tasks.remove(i));
            } else {
                i += 1;
            }
        }
        for task in extracted {
            let _ = self.lua.remove_registry_value(task.thread_key);
            self.finish_ability_end(
                world,
                task.owner,
                task.handle,
                &task.ability_id,
                &task.module_path,
                task.target,
                true,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                out,
                depth,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_ability_end(
        &mut self,
        world: &mut GameWorld,
        owner: EntityId,
        handle: u64,
        ability_id: &str,
        module_path: &str,
        target: Option<EntityId>,
        cancelled: bool,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
        depth: usize,
    ) {
        if let Some(e) = world.hecs_entity(owner) {
            if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                asc.end_ability(handle);
            }
        }
        if depth >= MAX_COMMAND_FLUSH_DEPTH {
            return;
        }
        if let Ok((tbl, hooks, feats)) = self.load_module_meta(module_path) {
            if (hooks & HOOK_ON_END) != 0 {
                if let Ok(on_end) = tbl.get::<Function>("on_end") {
                    let bridge = self.make_frame_bridge_filtered(
                        world,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        feats | BRIDGE_FEAT_GAS,
                    );
                    self.lua.set_app_data(RefCell::new(bridge));
                    if let Ok(ctx) = build_script_context(
                        &self.lua,
                        owner,
                        target,
                        Some(ability_id),
                        ability_id,
                        &BTreeMap::new(),
                        None,
                    ) {
                        self.reset_interrupt_budget();
                        if let Err(err) = on_end.call::<()>((ctx, cancelled)) {
                            let msg = format!("Ability '{ability_id}' on_end error: {err}");
                            self.push_log(ScriptLogLevel::Error, ability_id, msg.clone());
                            out.logs.push(ScriptLogEntry {
                                level: ScriptLogLevel::Error,
                                source: ability_id.to_string(),
                                message: msg,
                            });
                        }
                    }
                    let (cmds, logs) = self.take_bridge_outputs();
                    self.record_logs(&logs, out);
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        depth + 1,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_script_hook(
        &mut self,
        world: &GameWorld,
        owner: EntityId,
        module_path: &str,
        hook_name: &str,
        params: &BTreeMap<String, ScriptValue>,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        event_opt: Option<&GameplayEvent>,
        out: &mut ScriptStepOutput,
    ) -> Vec<ScriptCommand> {
        let mut scratch: Option<FrameBridge> = None;
        self.invoke_script_hook_with_bridge(
            world,
            owner,
            module_path,
            hook_name,
            params,
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            event_opt,
            out,
            &mut scratch,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_script_hook_with_bridge(
        &mut self,
        world: &GameWorld,
        owner: EntityId,
        module_path: &str,
        hook_name: &str,
        params: &BTreeMap<String, ScriptValue>,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        event_opt: Option<&GameplayEvent>,
        out: &mut ScriptStepOutput,
        reusable_bridge: &mut Option<FrameBridge>,
        extra_features: u32,
    ) -> Vec<ScriptCommand> {
        let (tbl, hooks_mask, mod_features) = match self.load_module_meta(module_path) {
            Ok(v) => v,
            Err(err) => {
                self.report_module_load_error_once(module_path, err, out);
                return Vec::new();
            }
        };
        let bit = hook_name_to_bit(hook_name);
        if bit != 0 && (hooks_mask & bit) == 0 {
            return Vec::new();
        }
        let Ok(func) = tbl.get::<Function>(hook_name) else {
            return Vec::new();
        };

        let needed_features = mod_features | extra_features;
        let bridge = match reusable_bridge.take() {
            Some(mut b) if (b.loaded_features & needed_features) == needed_features => {
                b.dt = dt;
                b.sim_time = sim_time;
                b.next_audio_playing_id = self.next_audio_playing_id;
                b.next_timer_id = self.next_timer_id;
                b.next_bus_handle = self.next_bus_handle;
                b.is_autoload_context = self.is_autoload_context;
                b.active_profile_scopes.clear();
                b
            }
            _ => self.make_frame_bridge_filtered(
                world,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                needed_features,
            ),
        };
        self.lua.set_app_data(RefCell::new(bridge));
        let self_tbl = self.ensure_entity_state(owner).ok();
        let game_tbl = self.game_state_table().ok();

        let call_res: mlua::Result<()> = (|| {
            let ctx = build_script_context(
                &self.lua,
                owner,
                None,
                None,
                module_path,
                params,
                None,
            )?;
            if let Some(ref st) = self_tbl {
                let _ = ctx.set("self_state", st.clone());
            }
            if let Some(ref gs) = game_tbl {
                let _ = ctx.set("game_state", gs.clone());
            }
            self.reset_interrupt_budget();
            if let Some(ev) = event_opt {
                let payload_val = if ev.payload.is_null() {
                    Value::Nil
                } else {
                    self.lua.to_value(&ev.payload)?
                };
                func.call::<()>((ctx, ev.tag.0.as_str(), ev.magnitude, payload_val))?;
            } else if hook_name == "on_tick" {
                func.call::<()>((ctx, dt))?;
            } else if hook_name == "on_physics_tick"
                || hook_name == "on_frame"
                || hook_name == "on_late_frame"
            {
                let st = self_tbl.unwrap_or(self.lua.create_table()?);
                func.call::<()>((ctx, st, dt))?;
            } else {
                let st = self_tbl.unwrap_or(self.lua.create_table()?);
                func.call::<()>((ctx, st))?;
            }
            Ok(())
        })();

        let (bridge_back, cmds, logs) = self.take_bridge_and_outputs();
        self.record_logs(&logs, out);

        if let Err(err) = call_res {
            let msg = format!("{module_path}.{hook_name} error: {err}");
            self.push_log(ScriptLogLevel::Error, module_path, msg.clone());
            out.logs.push(ScriptLogEntry {
                level: ScriptLogLevel::Error,
                source: module_path.to_string(),
                message: msg,
            });
        }
        if !commands_mutate_world(&cmds) {
            *reusable_bridge = bridge_back;
        }
        cmds
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_cue_handler(
        &mut self,
        world: &GameWorld,
        module_path: &str,
        cue: &GameplayCueEvent,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) -> Vec<ScriptCommand> {
        let Ok((tbl, hooks, feats)) = self.load_module_meta(module_path) else {
            return Vec::new();
        };
        if (hooks & HOOK_ON_CUE) == 0 {
            return Vec::new();
        }
        let Ok(func) = tbl.get::<Function>("on_cue") else {
            return Vec::new();
        };

        let bridge = self.make_frame_bridge_filtered(
            world,
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            feats,
        );
        self.lua.set_app_data(RefCell::new(bridge));

        let call_res: mlua::Result<()> = (|| {
            let ctx = build_script_context(
                &self.lua,
                EntityId(cue.source_entity),
                Some(EntityId(cue.target_entity)),
                None,
                module_path,
                &BTreeMap::new(),
                None,
            )?;
            let cue_val = self.lua.to_value(cue)?;
            self.reset_interrupt_budget();
            func.call::<()>((ctx, cue_val))?;
            Ok(())
        })();

        let (cmds, logs) = self.take_bridge_outputs();
        self.record_logs(&logs, out);
        if let Err(err) = call_res {
            let msg = format!("Cue handler '{module_path}' error: {err}");
            self.push_log(ScriptLogLevel::Error, module_path, msg.clone());
            out.logs.push(ScriptLogEntry {
                level: ScriptLogLevel::Error,
                source: module_path.to_string(),
                message: msg,
            });
        }
        cmds
    }

    /// Immediately dispatch a single `GameplayCueEvent` (e.g. triggered by an `AnimNotifyEvent`
    /// during `AnimationStage`) to all registered Luau cue handler modules and flush resulting commands.
    pub fn dispatch_gameplay_cue(
        &mut self,
        world: &mut GameWorld,
        cue: GameplayCueEvent,
        sim_time: f32,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        out.cues.push(cue.clone());
        let empty_keys = HashSet::new();
        let handlers = self.cue_handler_modules.clone();
        for module_path in handlers {
            let cmds = self.invoke_cue_handler(
                world,
                &module_path,
                &cue,
                0.0,
                sim_time,
                &empty_keys,
                &empty_keys,
                &mut out,
            );
            self.flush_commands(
                world,
                cmds,
                0.0,
                sim_time,
                &empty_keys,
                &empty_keys,
                &mut out,
                0,
            );
        }
        out
    }

    /// Dispatch spatial `TriggerEvent`s (`Enter`, `Stay`, `Exit`) to Luau `ScriptComp` callbacks
    /// (`on_trigger_enter`, `on_trigger_stay`, `on_trigger_exit`) on BOTH the trigger entity and
    /// the entering/exiting entity (when present & enabled), flushing all emitted `ScriptCommand`s!
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_trigger_events(
        &mut self,
        world: &mut GameWorld,
        events: &[TriggerEvent],
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        if events.is_empty() {
            return out;
        }
        for ev in events {
            let trigger_id = EntityId(ev.trigger_id);
            let other_id = EntityId(ev.other_id);
            let hook_name = match ev.kind {
                TriggerEventKind::Enter => "on_trigger_enter",
                TriggerEventKind::Stay => "on_trigger_stay",
                TriggerEventKind::Exit => "on_trigger_exit",
            };
            let allow_inactive = matches!(ev.kind, TriggerEventKind::Exit);

            // 1. Trigger entity's own ScriptComp: on_trigger_*(ctx, other_id, trigger_id[, stay_dt])
            let mut targets: Vec<(EntityId, EntityId, u64)> =
                vec![(trigger_id, other_id, other_id.0)];
            // 2. Entering/exiting entity's ScriptComp (if distinct): on_trigger_*(ctx, trigger_id, trigger_id[, stay_dt])
            if other_id != trigger_id {
                targets.push((other_id, trigger_id, trigger_id.0));
            }

            for (script_owner, ctx_target, counterparty_u64) in targets {
                if !allow_inactive && !world.is_effective_active(script_owner) {
                    continue;
                }
                let Some(e) = world.hecs_entity(script_owner) else {
                    continue;
                };
                if world.is_effective_active(script_owner) {
                    self.ensure_script_initialized(
                        world,
                        script_owner,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        &mut out,
                    );
                }
                let sc_opt = world.ecs.get::<&ScriptComp>(e).ok().map(|s| (*s).clone());
                let Some(sc) = sc_opt else {
                    continue;
                };
                if !sc.enabled || sc.script_path.trim().is_empty() {
                    continue;
                }
                let cmds = self.invoke_trigger_hook(
                    world,
                    script_owner,
                    ctx_target,
                    &sc.script_path,
                    hook_name,
                    &sc.params,
                    counterparty_u64,
                    trigger_id.0,
                    ev.kind,
                    ev.dt,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                );
                self.flush_commands(
                    world,
                    cmds,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                    0,
                );
            }
        }
        // Drain any GameplayCueEvents emitted during trigger callbacks on the same tick!
        let cues_batch = std::mem::take(&mut self.pending_cues);
        if !cues_batch.is_empty() {
            out.cues.extend(cues_batch.iter().cloned());
            let handlers = self.cue_handler_modules.clone();
            for cue in &cues_batch {
                for mod_name in &handlers {
                    let cmds = self.invoke_cue_handler(
                        world,
                        mod_name,
                        cue,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        &mut out,
                    );
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        &mut out,
                        0,
                    );
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_trigger_hook(
        &mut self,
        world: &GameWorld,
        owner: EntityId,
        target: EntityId,
        module_path: &str,
        hook_name: &str,
        params: &BTreeMap<String, ScriptValue>,
        counterparty_id: u64,
        trigger_id: u64,
        kind: TriggerEventKind,
        stay_dt: f32,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) -> Vec<ScriptCommand> {
        let (tbl, hooks, feats) = match self.load_module_meta(module_path) {
            Ok(v) => v,
            Err(err) => {
                self.report_module_load_error_once(module_path, err, out);
                return Vec::new();
            }
        };
        let bit = hook_name_to_bit(hook_name);
        if bit != 0 && (hooks & bit) == 0 {
            return Vec::new();
        }
        let Ok(func) = tbl.get::<Function>(hook_name) else {
            return Vec::new();
        };

        let bridge = self.make_frame_bridge_filtered(
            world,
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            feats,
        );
        self.lua.set_app_data(RefCell::new(bridge));

        let call_res: mlua::Result<()> = (|| {
            let ctx = build_script_context(
                &self.lua,
                owner,
                Some(target),
                None,
                module_path,
                params,
                None,
            )?;
            self.reset_interrupt_budget();
            if matches!(kind, TriggerEventKind::Stay) {
                func.call::<()>((ctx, counterparty_id, trigger_id, stay_dt))?;
            } else {
                func.call::<()>((ctx, counterparty_id, trigger_id))?;
            }
            Ok(())
        })();

        let (cmds, logs) = self.take_bridge_outputs();
        self.record_logs(&logs, out);

        if let Err(err) = call_res {
            let msg = format!("{module_path}.{hook_name} error: {err}");
            self.push_log(ScriptLogLevel::Error, module_path, msg.clone());
            out.logs.push(ScriptLogEntry {
                level: ScriptLogLevel::Error,
                source: module_path.to_string(),
                message: msg,
            });
        }
        cmds
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_commands(
        &mut self,
        world: &mut GameWorld,
        cmds: Vec<ScriptCommand>,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
        depth: usize,
    ) {
        if cmds.is_empty() {
            return;
        }
        if depth >= MAX_COMMAND_FLUSH_DEPTH {
            let msg = format!(
                "Command flush depth cap ({MAX_COMMAND_FLUSH_DEPTH}) reached; dropped {} queued command(s)",
                cmds.len()
            );
            self.push_log(ScriptLogLevel::Warn, "ScriptRuntime", msg.clone());
            out.logs.push(ScriptLogEntry {
                level: ScriptLogLevel::Warn,
                source: "ScriptRuntime".to_string(),
                message: msg,
            });
            return;
        }
        let mut transform_dirty = false;
        for cmd in cmds {
            match cmd {
                ScriptCommand::SetPosition { entity, pos } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut tr) = world.ecs.get::<&mut Transform>(e) {
                            tr.pos = pos;
                            transform_dirty = true;
                            out.dirty_instances.push(entity);
                        }
                    }
                }
                ScriptCommand::Translate { entity, delta } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut tr) = world.ecs.get::<&mut Transform>(e) {
                            tr.pos[0] += delta[0];
                            tr.pos[1] += delta[1];
                            tr.pos[2] += delta[2];
                            transform_dirty = true;
                            out.dirty_instances.push(entity);
                        }
                    }
                }
                ScriptCommand::SetTransform { entity, transform } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        let _ = world.ecs.insert_one(e, transform);
                        transform_dirty = true;
                        out.dirty_instances.push(entity);
                    }
                }
                ScriptCommand::SetActive { entity, active } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        let _ = world.ecs.insert_one(e, Active(active));
                        transform_dirty = true;
                        out.dirty_instances.push(entity);
                    }
                }
                ScriptCommand::SetGroupActive { tag, active } => {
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
                                        .get::<&Tags>(e)
                                        .ok()
                                        .map(|t| t.0.iter().any(|x| x == &tag))
                                })
                                .unwrap_or(false)
                        })
                        .collect();
                    for id in matching {
                        if let Some(e) = world.hecs_entity(id) {
                            let _ = world.ecs.insert_one(e, Active(active));
                            transform_dirty = true;
                            out.dirty_instances.push(id);
                        }
                    }
                }
                ScriptCommand::SetMaterialColor {
                    entity,
                    color,
                    ramp_id,
                } => {
                    if let Some(fl) = self.active_flashes.get_mut(&entity) {
                        // Preserve active hit-flash while updating the logical color to restore afterward!
                        fl.saved_color = color;
                        if let Some(r) = ramp_id {
                            fl.saved_ramp = r;
                        }
                    } else if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut mat) = world.ecs.get::<&mut PixelMaterialComp>(e) {
                            mat.color = color;
                            if let Some(r) = ramp_id {
                                mat.ramp_id = r;
                            }
                            out.dirty_instances.push(entity);
                        }
                    }
                }
                ScriptCommand::FlashMaterialColor {
                    entity,
                    color,
                    ramp_id,
                    duration,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut mat) = world.ecs.get::<&mut PixelMaterialComp>(e) {
                            let dur = if duration.is_finite() {
                                duration.clamp(0.016, 10.0)
                            } else {
                                0.12
                            };
                            if let Some(fl) = self.active_flashes.get_mut(&entity) {
                                fl.remaining = fl.remaining.max(dur);
                            } else {
                                self.active_flashes.insert(
                                    entity,
                                    ActiveColorFlash {
                                        saved_color: mat.color,
                                        saved_ramp: mat.ramp_id,
                                        remaining: dur,
                                    },
                                );
                            }
                            mat.color = color;
                            if let Some(r) = ramp_id {
                                mat.ramp_id = r;
                            }
                            out.dirty_instances.push(entity);
                        }
                    }
                }
                ScriptCommand::SetMaterialEmissive {
                    entity,
                    intensity,
                    color,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut mat) = world.ecs.get::<&mut PixelMaterialComp>(e) {
                            if let Some(i) = intensity {
                                mat.emissive_intensity = i.max(0.0);
                            }
                            if let Some(c) = color {
                                mat.emissive_color = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
                            }
                            out.dirty_instances.push(entity);
                        }
                    }
                }
                ScriptCommand::SetLight {
                    entity,
                    intensity,
                    color,
                    enabled,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        let mut touched = false;
                        if let Ok(mut dl) = world.ecs.get::<&mut DirectionalLightComp>(e) {
                            if let Some(i) = intensity {
                                dl.intensity = i.max(0.0);
                            }
                            if let Some(c) = color {
                                dl.color = c;
                            }
                            if let Some(en) = enabled {
                                dl.enabled = en;
                            }
                            touched = true;
                        }
                        if let Ok(mut pl) = world.ecs.get::<&mut PointLightComp>(e) {
                            if let Some(i) = intensity {
                                pl.intensity = i.max(0.0);
                            }
                            if let Some(c) = color {
                                pl.color = c;
                            }
                            if let Some(en) = enabled {
                                pl.enabled = en;
                            }
                            touched = true;
                        }
                        if let Ok(mut sl) = world.ecs.get::<&mut SpotLightComp>(e) {
                            if let Some(i) = intensity {
                                sl.intensity = i.max(0.0);
                            }
                            if let Some(c) = color {
                                sl.color = c;
                            }
                            if let Some(en) = enabled {
                                sl.enabled = en;
                            }
                            touched = true;
                        }
                        if let Ok(mut rl) = world.ecs.get::<&mut RectLightComp>(e) {
                            if let Some(i) = intensity {
                                rl.intensity = i.max(0.0);
                            }
                            if let Some(c) = color {
                                rl.color = c;
                            }
                            if let Some(en) = enabled {
                                rl.enabled = en;
                            }
                            touched = true;
                        }
                        if touched {
                            out.dirty_instances.push(entity);
                        }
                    }
                }
                ScriptCommand::SpawnBlueprint { blueprint, ttl } => {
                    let has_vol = blueprint.has_comp("volume");
                    let spawned = world.spawn_blueprint(blueprint);
                    if let Some(sec) = ttl {
                        if sec.is_finite() && sec > 0.0 {
                            self.timed_despawns.push((spawned, sec));
                        }
                    }
                    out.structure_changed = true;
                    if has_vol {
                        out.volumes_changed = true;
                    }
                }
                ScriptCommand::DespawnEntity { entity } => {
                    // Immediately drop any suspended coroutines owned by the despawned entity
                    let owned_handles: Vec<(EntityId, u64)> = self
                        .running_tasks
                        .iter()
                        .filter(|t| t.owner == entity)
                        .map(|t| (t.owner, t.handle))
                        .collect();
                    for (ow, h) in owned_handles {
                        if let Some(pos) = self
                            .running_tasks
                            .iter()
                            .position(|t| t.owner == ow && t.handle == h)
                        {
                            let task = self.running_tasks.remove(pos);
                            let _ = self.lua.remove_registry_value(task.thread_key);
                        }
                    }
                    // Fire Godot-style `on_exit_tree` / `on_destroy` before despawning
                    if self.initialized_entities.contains(&entity) {
                        if let Some(sc) = world
                            .hecs_entity(entity)
                            .and_then(|e| world.ecs.get::<&ScriptComp>(e).ok().map(|s| (*s).clone()))
                        {
                            if sc.enabled && !sc.script_path.trim().is_empty() {
                                for hook in ["on_exit_tree", "on_destroy"] {
                                    let _ = self.invoke_script_hook(
                                        world,
                                        entity,
                                        &sc.script_path,
                                        hook,
                                        &sc.params,
                                        dt,
                                        sim_time,
                                        keys_pressed,
                                        keys_just_pressed,
                                        None,
                                        out,
                                    );
                                }
                            }
                        }
                    }
                    self.active_flashes.remove(&entity);
                    self.timed_despawns.retain(|(id, _)| *id != entity);
                    if let Some(key) = self.entity_states.remove(&entity) {
                        let _ = self.lua.remove_registry_value(key);
                    }
                    if world.despawn(entity).is_some() {
                        self.initialized_entities.remove(&entity);
                        out.structure_changed = true;
                    }
                }
                ScriptCommand::ApplyImpulse {
                    pos,
                    impulse,
                    radius,
                } => {
                    out.impulses.push((pos, impulse, radius));
                }
                ScriptCommand::CommitAbility { entity, ability_id } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                            match asc.commit_ability(&ability_id, entity.0) {
                                Ok(cues) => self.pending_cues.extend(cues),
                                Err(err) => {
                                    let msg = format!(
                                        "CommitAbility '{ability_id}' on #{} failed during flush: {err}",
                                        entity.0
                                    );
                                    self.push_log(ScriptLogLevel::Warn, &ability_id, msg.clone());
                                    out.logs.push(ScriptLogEntry {
                                        level: ScriptLogLevel::Warn,
                                        source: ability_id,
                                        message: msg,
                                    });
                                }
                            }
                        }
                    }
                }
                ScriptCommand::ApplyGameplayEffect {
                    source,
                    target,
                    def,
                    set_by_caller,
                } => {
                    let _ = self.apply_effect_with_custom_calc(
                        world,
                        source,
                        target,
                        def,
                        set_by_caller,
                    );
                    let cancelled: Vec<(EntityId, u64)> = world
                        .hecs_entity(target)
                        .and_then(|e| {
                            world
                                .ecs
                                .get::<&mut AbilitySystemComp>(e)
                                .ok()
                                .map(|mut asc| {
                                    asc.cancel_newly_blocked_abilities()
                                        .into_iter()
                                        .map(|h| (target, h))
                                        .collect()
                                })
                        })
                        .unwrap_or_default();
                    if !cancelled.is_empty() {
                        if transform_dirty {
                            world.rebuild_children_and_transforms();
                            transform_dirty = false;
                        }
                        self.cancel_task_handles(
                            world,
                            &cancelled,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            out,
                            depth + 1,
                        );
                    }
                }
                ScriptCommand::TryActivateAbility {
                    entity,
                    ability_id,
                    target,
                } => {
                    if transform_dirty {
                        world.rebuild_children_and_transforms();
                        transform_dirty = false;
                    }
                    let _ = self.activate_ability_inner(
                        world,
                        entity,
                        &ability_id,
                        target,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        depth + 1,
                    );
                }
                ScriptCommand::CancelAbilitiesWithTags { entity, tags } => {
                    let cancelled: Vec<(EntityId, u64)> = world
                        .hecs_entity(entity)
                        .and_then(|e| {
                            world
                                .ecs
                                .get::<&mut AbilitySystemComp>(e)
                                .ok()
                                .map(|mut asc| {
                                    asc.cancel_abilities_with_tags(&tags)
                                        .into_iter()
                                        .map(|h| (entity, h))
                                        .collect()
                                })
                        })
                        .unwrap_or_default();
                    if !cancelled.is_empty() {
                        if transform_dirty {
                            world.rebuild_children_and_transforms();
                            transform_dirty = false;
                        }
                        self.cancel_task_handles(
                            world,
                            &cancelled,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            out,
                            depth + 1,
                        );
                    }
                }
                ScriptCommand::AddLooseTag { entity, tag } => {
                    let cancelled: Vec<(EntityId, u64)> = world
                        .hecs_entity(entity)
                        .and_then(|e| {
                            world
                                .ecs
                                .get::<&mut AbilitySystemComp>(e)
                                .ok()
                                .map(|mut asc| {
                                    asc.add_loose_tag(&tag);
                                    asc.cancel_newly_blocked_abilities()
                                        .into_iter()
                                        .map(|h| (entity, h))
                                        .collect()
                                })
                        })
                        .unwrap_or_default();
                    if !cancelled.is_empty() {
                        if transform_dirty {
                            world.rebuild_children_and_transforms();
                            transform_dirty = false;
                        }
                        self.cancel_task_handles(
                            world,
                            &cancelled,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            out,
                            depth + 1,
                        );
                    }
                }
                ScriptCommand::RemoveLooseTag { entity, tag } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                            asc.remove_loose_tag(&tag);
                        }
                    }
                }
                ScriptCommand::SendGameplayEvent { event } => {
                    self.pending_events.push(event);
                }
                ScriptCommand::EmitGameplayCue { cue } => {
                    self.pending_cues.push(cue);
                }
                ScriptCommand::AnimPlay {
                    entity,
                    clip_or_state,
                    crossfade,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            if let Err(err) = ap.play(&clip_or_state, crossfade) {
                                let msg = format!("ctx.anim.play('{clip_or_state}') on #{} failed: {err}", entity.0);
                                self.push_log(ScriptLogLevel::Warn, "anim", msg.clone());
                                out.logs.push(ScriptLogEntry {
                                    level: ScriptLogLevel::Warn,
                                    source: "anim".to_string(),
                                    message: msg,
                                });
                            }
                        }
                    }
                }
                ScriptCommand::AnimPlayLayer {
                    entity,
                    layer_name,
                    clip_name,
                    mask,
                    mode,
                    blend_in,
                    blend_out,
                    looping,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            if let Err(err) = ap.play_layer(
                                &layer_name,
                                &clip_name,
                                mask,
                                mode,
                                blend_in,
                                blend_out,
                                looping,
                            ) {
                                let msg = format!("ctx.anim.play_layer('{layer_name}', '{clip_name}') on #{} failed: {err}", entity.0);
                                self.push_log(ScriptLogLevel::Warn, "anim", msg.clone());
                                out.logs.push(ScriptLogEntry {
                                    level: ScriptLogLevel::Warn,
                                    source: "anim".to_string(),
                                    message: msg,
                                });
                            }
                        }
                    }
                }
                ScriptCommand::AnimStopLayer { entity, layer_name } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            ap.stop_layer(&layer_name);
                        }
                    }
                }
                ScriptCommand::AnimSetParam {
                    entity,
                    param,
                    value,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            match value {
                                engine_anim::AnimParamValue::Float(v) => ap.set_float(param, v),
                                engine_anim::AnimParamValue::Bool(v) => ap.set_bool(param, v),
                                engine_anim::AnimParamValue::Int(v) => ap.set_int(param, v),
                                engine_anim::AnimParamValue::Trigger(true) => ap.set_trigger(param),
                                engine_anim::AnimParamValue::Trigger(false) => {
                                    ap.ensure_runtime_init();
                                    ap.params.insert(param, engine_anim::AnimParamValue::Trigger(false));
                                }
                            }
                        }
                    }
                }
                ScriptCommand::AnimSetIkTarget {
                    entity,
                    ik_name,
                    target_world,
                    weight,
                    enabled,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                            if let Some(ik) = sk
                                .ik_targets
                                .iter_mut()
                                .find(|t| t.name.eq_ignore_ascii_case(&ik_name))
                            {
                                ik.target_world = target_world;
                                if let Some(w) = weight {
                                    ik.weight = w;
                                }
                                if let Some(en) = enabled {
                                    ik.enabled = en;
                                }
                                sk.pose_dirty = true;
                            }
                        }
                    }
                }
                ScriptCommand::AnimSetAimTarget {
                    entity,
                    aim_name,
                    target_world,
                    weight,
                    enabled,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                            if let Some(aim) = sk
                                .aim_constraints
                                .iter_mut()
                                .find(|a| a.name.eq_ignore_ascii_case(&aim_name))
                            {
                                aim.target_world = target_world;
                                if let Some(w) = weight {
                                    aim.weight = w;
                                }
                                if let Some(en) = enabled {
                                    aim.enabled = en;
                                }
                                sk.pose_dirty = true;
                            }
                        }
                    }
                }
                ScriptCommand::AnimSetBonePose {
                    entity,
                    bone,
                    pos,
                    rot_deg,
                    scale,
                    mode,
                    weight,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                            sk.set_bone_pose_override_by_name(
                                &bone,
                                engine_anim::BonePoseOverride {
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
                                    mode,
                                    weight,
                                },
                            );
                        }
                    }
                }
                ScriptCommand::AnimSetPoseBatch { entity, entries } => {
                    if entries.len() <= crate::commands::MAX_POSE_BATCH_BONES {
                        if let Some(e) = world.hecs_entity(entity) {
                            if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                                for entry in entries {
                                    sk.set_bone_pose_override_by_name(
                                        &entry.bone,
                                        engine_anim::BonePoseOverride {
                                            pos: entry.pos.map(glam::Vec3::from),
                                            rot: entry.rot_deg.map(|d| {
                                                glam::Quat::from_euler(
                                                    glam::EulerRot::YXZ,
                                                    d[1].to_radians(),
                                                    d[0].to_radians(),
                                                    d[2].to_radians(),
                                                )
                                            }),
                                            scale: entry.scale.map(glam::Vec3::from),
                                            mode: entry.mode,
                                            weight: entry.weight,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                ScriptCommand::AnimClearBonePose { entity, bone } => {
                    if let Some(e) = world.hecs_entity(entity) {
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
                ScriptCommand::AnimSetQuantizeFps { entity, fps } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            ap.quantize_fps = fps;
                        }
                        if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                            sk.quantize_fps = fps;
                            sk.pose_dirty = true;
                        }
                    }
                }
                ScriptCommand::AnimSquashStretch {
                    entity,
                    scale_y,
                    duration,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                            ap.trigger_squash_stretch(scale_y, duration);
                        }
                        if let Ok(mut sk) = world.ecs.get::<&mut SkeletonComp>(e) {
                            sk.trigger_squash_stretch(scale_y, duration);
                        }
                    }
                }
                ScriptCommand::TerrainStampCrater {
                    x,
                    z,
                    radius,
                    depth,
                } => {
                    if x.is_finite()
                        && z.is_finite()
                        && radius.is_finite()
                        && radius > 0.0
                        && depth.is_finite()
                        && depth > 0.0
                    {
                        // Apply crater directly onto `world` (Play snapshot!) so same-tick
                        // `on_tick` / sibling scripts / subsequent ticks observe the crater!
                        if stamp_world_terrain_crater_cpu(world, x, z, radius, depth) {
                            out.terrain_craters.push(([x, z], radius, depth));
                        }
                    }
                }
                ScriptCommand::TerrainAddTrail {
                    x,
                    z,
                    channel,
                    radius,
                    strength,
                } => {
                    out.terrain_trails.push(([x, z], channel, radius, strength));
                }
                ScriptCommand::ChemInject {
                    x,
                    z,
                    radius,
                    element,
                    strength,
                } => {
                    if x.is_finite()
                        && z.is_finite()
                        && radius.is_finite()
                        && radius > 0.0
                        && strength.is_finite()
                        && strength > 0.0
                    {
                        // Apply immediately onto `play_world` so same-tick sibling scripts see it!
                        for &eid in world.entity_ids() {
                            if !world.is_effective_active(eid) {
                                continue;
                            }
                            if let Some(e) = world.hecs_entity(eid) {
                                if let Ok(mut ef) = world
                                    .ecs
                                    .get::<&mut EnvironmentFieldComp>(e)
                                {
                                    ef.ensure_grid().inject(x, z, radius, element, strength);
                                    ef.dirty_texture = true;
                                    break;
                                }
                            }
                        }
                        out.chem_injects.push(([x, z], radius, element, strength));
                    }
                }
                ScriptCommand::DestructBlast {
                    entity,
                    pos,
                    radius,
                    power,
                } => {
                    if pos.iter().all(|v| v.is_finite())
                        && radius.is_finite()
                        && radius > 0.0
                        && power.is_finite()
                        && power > 0.0
                    {
                        out.destruct_blasts.push((entity, pos, radius, power));
                    }
                }
                ScriptCommand::CharMove {
                    entity,
                    wish_xz,
                    jump,
                    sprint,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut cc) = world.ecs.get::<&mut CharacterControllerComp>(e) {
                            cc.runtime.scripted_wish_xz = wish_xz;
                            if jump {
                                cc.runtime.scripted_jump = true;
                            }
                            cc.runtime.scripted_sprint = sprint;
                        }
                    }
                }
                ScriptCommand::CharTeleport { entity, pos } => {
                    if pos.iter().all(|v| v.is_finite()) {
                        if let Some(e) = world.hecs_entity(entity) {
                            if let Ok(mut tr) = world.ecs.get::<&mut Transform>(e) {
                                tr.pos = pos;
                                transform_dirty = true;
                                out.dirty_instances.push(entity);
                            }
                            if let Ok(mut cc) = world.ecs.get::<&mut CharacterControllerComp>(e) {
                                cc.runtime.velocity = [0.0; 3];
                                cc.runtime.grounded = false;
                                cc.runtime.coyote_timer = 0.0;
                                cc.runtime.jump_buffer_timer = 0.0;
                            }
                        }
                    }
                }
                ScriptCommand::NavSetPoint { entity, pos } => {
                    if pos.iter().all(|v| v.is_finite()) {
                        if let Some(e) = world.hecs_entity(entity) {
                            if let Ok(mut na) = world.ecs.get::<&mut NavAgentComp>(e) {
                                na.goal = NavGoal::Point { pos };
                                na.runtime.repath_timer = 0.0;
                                na.runtime.last_goal_pos = None;
                            }
                        }
                    }
                }
                ScriptCommand::NavFollowEntity {
                    entity,
                    target,
                    repath_distance,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut na) = world.ecs.get::<&mut NavAgentComp>(e) {
                            na.goal = NavGoal::FollowEntity {
                                target_entity: target.0,
                                repath_distance,
                            };
                            na.runtime.repath_timer = 0.0;
                            na.runtime.last_goal_pos = None;
                        }
                    }
                }
                ScriptCommand::NavSetPatrol {
                    entity,
                    waypoints,
                    loop_patrol,
                    wait_seconds,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut na) = world.ecs.get::<&mut NavAgentComp>(e) {
                            na.goal = NavGoal::Patrol {
                                waypoints,
                                loop_patrol,
                                wait_seconds,
                            };
                            na.runtime.patrol_index = 0;
                            na.runtime.patrol_wait_timer = 0.0;
                            na.runtime.repath_timer = 0.0;
                            na.runtime.last_goal_pos = None;
                        }
                    }
                }
                ScriptCommand::NavStop { entity } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut na) = world.ecs.get::<&mut NavAgentComp>(e) {
                            na.goal = NavGoal::Idle;
                            na.reset_runtime();
                        }
                    }
                }
                ScriptCommand::SetRotation { entity, rot_deg } => {
                    if rot_deg.iter().all(|v| v.is_finite()) {
                        if let Some(e) = world.hecs_entity(entity) {
                            if let Ok(mut tr) = world.ecs.get::<&mut Transform>(e) {
                                tr.rot_deg = rot_deg;
                                transform_dirty = true;
                                out.dirty_instances.push(entity);
                            }
                        }
                    }
                }
                ScriptCommand::SetScale { entity, scale } => {
                    if scale.iter().all(|v| v.is_finite() && *v > 1e-4) {
                        if let Some(e) = world.hecs_entity(entity) {
                            if let Ok(mut tr) = world.ecs.get::<&mut Transform>(e) {
                                tr.scale = scale;
                                transform_dirty = true;
                                out.dirty_instances.push(entity);
                            }
                        }
                    }
                }
                ScriptCommand::AddTag { entity, tag } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        let mut tags = world
                            .ecs
                            .get::<&Tags>(e)
                            .map(|t| t.0.clone())
                            .unwrap_or_default();
                        if !tags.iter().any(|t| t == &tag) {
                            tags.push(tag);
                            let _ = world.ecs.insert_one(e, Tags(tags));
                        }
                    }
                }
                ScriptCommand::RemoveTag { entity, tag } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut tags) = world.ecs.get::<&mut Tags>(e) {
                            tags.0.retain(|t| t != &tag);
                        }
                    }
                }
                ScriptCommand::SetParent { entity, parent } => {
                    let _ = world.patch_entity(
                        entity,
                        engine_ecs::world::EntityPatch {
                            parent: Some(parent),
                            ..Default::default()
                        },
                    );
                    transform_dirty = true;
                    out.dirty_instances.push(entity);
                }
                ScriptCommand::SetCustomData { entity, key, value } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        let mut cd = world
                            .ecs
                            .get::<&CustomDataComp>(e)
                            .map(|c| (*c).clone())
                            .unwrap_or_default();
                        if let Some(v) = value {
                            cd.values.insert(key, v);
                        } else {
                            cd.values.remove(&key);
                        }
                        let _ = world.ecs.insert_one(e, cd);
                    }
                }
                ScriptCommand::SpawnPrefab {
                    uri,
                    pos,
                    rot_deg,
                    scale,
                    name,
                    ttl,
                } => {
                    // Strictly enforce project VFS sandboxing when a Vfs is mounted (no raw fs escape!).
                    let text_opt = if let Some(ref vfs) = self.vfs {
                        vfs.read_res_string(&uri).ok()
                    } else {
                        let safe_rel = uri.trim_start_matches("res://").trim_start_matches('/');
                        let path = self.scripts_root.parent().unwrap_or(&self.scripts_root).join(safe_rel);
                        if !safe_rel.contains("..") && path.is_file() {
                            std::fs::read_to_string(&path).ok()
                        } else {
                            None
                        }
                    };
                    if let Some(text) = text_opt {
                        let bp_res: Result<EntityBlueprint, String> =
                            serde_json::from_str::<EntityBlueprint>(&text)
                                .or_else(|_| ron::from_str::<EntityBlueprint>(&text))
                                .map_err(|e| format!("Failed to parse prefab '{uri}': {e}"));
                        match bp_res {
                            Ok(mut bp) => {
                                bp.id = None;
                                if let Some(p) = pos {
                                    bp.transform.pos = p;
                                }
                                if let Some(r) = rot_deg {
                                    bp.transform.rot_deg = r;
                                }
                                if let Some(s) = scale {
                                    bp.transform.scale = s;
                                }
                                if let Some(n) = name {
                                    bp.name = n;
                                }
                                let spawned_id = world.spawn_blueprint(bp);
                                if let Some(t) = ttl {
                                    self.timed_despawns.push((spawned_id, t));
                                }
                                transform_dirty = true;
                                out.structure_changed = true;
                            }
                            Err(err) => {
                                self.push_log(ScriptLogLevel::Error, "SpawnPrefab", err.clone());
                                out.logs.push(ScriptLogEntry {
                                    level: ScriptLogLevel::Error,
                                    source: "SpawnPrefab".into(),
                                    message: err,
                                });
                            }
                        }
                    } else {
                        let msg = format!("Prefab not found: '{uri}'");
                        self.push_log(ScriptLogLevel::Warn, "SpawnPrefab", msg.clone());
                        out.logs.push(ScriptLogEntry {
                            level: ScriptLogLevel::Warn,
                            source: "SpawnPrefab".into(),
                            message: msg,
                        });
                    }
                }
                ScriptCommand::GrantAbility { entity, ability } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                            asc.grant_ability(ability);
                        }
                    }
                }
                ScriptCommand::RevokeAbility { entity, ability_id } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                            asc.granted_abilities.retain(|a| a.def.id != ability_id);
                        }
                    }
                }
                ScriptCommand::SetBaseAttr { entity, attr, value } => {
                    if value.is_finite() {
                        if let Some(e) = world.hecs_entity(entity) {
                            if let Ok(mut asc) = world.ecs.get::<&mut AbilitySystemComp>(e) {
                                asc.attributes.set_base(&attr, value);
                                asc.mark_dirty();
                            }
                        }
                    }
                }
                ScriptCommand::AnimAttachSocket {
                    entity,
                    target_skeleton,
                    socket_name,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        let sock = BoneSocketComp {
                            skeleton_entity: Some(target_skeleton.0),
                            socket_name,
                            ..Default::default()
                        };
                        let _ = world.ecs.insert_one(e, sock);
                        transform_dirty = true;
                        out.dirty_instances.push(entity);
                    }
                }
                ScriptCommand::AnimDetachSocket { entity } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        let _ = world.ecs.remove_one::<BoneSocketComp>(e);
                        transform_dirty = true;
                        out.dirty_instances.push(entity);
                    }
                }
                ScriptCommand::PaintStampDecal(act) => {
                    out.paint_actions.push(act);
                }
                ScriptCommand::SpriteSetFrame { entity, frame_index } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut sp) = world.ecs.get::<&mut SpriteExtrudeComp>(e) {
                            let variants = [
                                BuiltInSprite::Sword,
                                BuiltInSprite::Shield,
                                BuiltInSprite::Potion,
                                BuiltInSprite::Heart,
                                BuiltInSprite::Key,
                                BuiltInSprite::Crystal,
                            ];
                            sp.builtin_sprite = variants[(frame_index as usize) % variants.len()];
                            out.structure_changed = true;
                        }
                    }
                }
                ScriptCommand::PcgCompile { entity } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut pcg) = world.ecs.get::<&mut PcgWorldComp>(e) {
                            pcg.recipe.seed = pcg.recipe.seed.wrapping_add(0);
                            out.structure_changed = true;
                        }
                    }
                }
                ScriptCommand::CameraAction(act) => {
                    out.camera_actions.push(act);
                }
                ScriptCommand::SceneAction(act) => {
                    out.scene_actions.push(act);
                }
                ScriptCommand::SetCursorLocked(locked) => {
                    out.cursor_locked = Some(locked);
                }
                ScriptCommand::ArmCursorCaptureOnNextClick(armed) => {
                    out.cursor_relock_on_next_click = Some(armed);
                }
                ScriptCommand::UiSetText {
                    canvas_entity,
                    node_id,
                    text,
                } => {
                    if mutate_ui_canvas(world, canvas_entity, |c| {
                        if let Some(n) = c.find_mut(&node_id) {
                            n.text = text.clone();
                            return true;
                        }
                        false
                    }) {
                        out.ui_changed = true;
                    }
                }
                ScriptCommand::UiSetVisible {
                    canvas_entity,
                    node_id,
                    visible,
                } => {
                    if mutate_ui_canvas(world, canvas_entity, |c| {
                        if let Some(n) = c.find_mut(&node_id) {
                            n.visible = visible;
                            return true;
                        }
                        false
                    }) {
                        out.ui_changed = true;
                    }
                }
                ScriptCommand::UiSetProgress {
                    canvas_entity,
                    node_id,
                    value,
                } => {
                    if mutate_ui_canvas(world, canvas_entity, |c| {
                        if let Some(n) = c.find_mut(&node_id) {
                            n.value = value.clamp(0.0, 1.0);
                            return true;
                        }
                        false
                    }) {
                        out.ui_changed = true;
                    }
                }
                ScriptCommand::UiSetColor {
                    canvas_entity,
                    node_id,
                    bg_color,
                    text_color,
                    fill_color,
                } => {
                    if mutate_ui_canvas(world, canvas_entity, |c| {
                        if let Some(n) = c.find_mut(&node_id) {
                            if let Some(bg) = bg_color {
                                n.bg_color = bg;
                            }
                            if let Some(tc) = text_color {
                                n.text_color = tc;
                            }
                            if let Some(fc) = fill_color {
                                n.fill_color = fc;
                            }
                            return true;
                        }
                        false
                    }) {
                        out.ui_changed = true;
                    }
                }
                ScriptCommand::UiCreateNode {
                    canvas_entity,
                    parent_id,
                    node,
                } => {
                    if mutate_ui_canvas(world, canvas_entity, |c| {
                        c.insert_child(parent_id.as_deref(), node.clone())
                    }) {
                        out.ui_changed = true;
                    }
                }
                ScriptCommand::UiRemoveNode {
                    canvas_entity,
                    node_id,
                } => {
                    if mutate_ui_canvas(world, canvas_entity, |c| c.remove_node(&node_id)) {
                        out.ui_changed = true;
                    }
                }
                ScriptCommand::BusEmit(ev) => {
                    out.bus_events.push(ev.clone());
                    self.dispatch_bus_event(
                        world,
                        &ev.topic,
                        &ev.payload,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        depth + 1,
                    );
                }
                ScriptCommand::AudioPostEvent {
                    event,
                    entity,
                    pos,
                    assigned_playing_id,
                } => {
                    out.audio_actions.push(crate::commands::ScriptAudioAction::PostEvent {
                        event,
                        entity,
                        pos,
                        assigned_playing_id,
                    });
                }
                ScriptCommand::AudioPlayFile {
                    path,
                    entity,
                    pos,
                    volume,
                    looping,
                    assigned_playing_id,
                } => {
                    out.audio_actions.push(crate::commands::ScriptAudioAction::PlayFile {
                        path,
                        entity,
                        pos,
                        volume,
                        looping,
                        assigned_playing_id,
                    });
                }
                ScriptCommand::AudioStopEntity { entity } => {
                    out.audio_actions
                        .push(crate::commands::ScriptAudioAction::StopEntity { entity });
                }
                ScriptCommand::AudioStopPlaying {
                    playing_id,
                    transition_ms,
                } => {
                    out.audio_actions.push(crate::commands::ScriptAudioAction::StopPlaying {
                        playing_id,
                        transition_ms,
                    });
                }
                ScriptCommand::AudioStopAll => {
                    out.audio_actions
                        .push(crate::commands::ScriptAudioAction::StopAll);
                }
                ScriptCommand::AudioSetRtpc {
                    name,
                    value,
                    entity,
                } => {
                    out.audio_actions.push(crate::commands::ScriptAudioAction::SetRtpc {
                        name,
                        value,
                        entity,
                    });
                }
                ScriptCommand::AudioSetSwitch {
                    group,
                    state,
                    entity,
                } => {
                    out.audio_actions.push(crate::commands::ScriptAudioAction::SetSwitch {
                        group,
                        state,
                        entity,
                    });
                }
                ScriptCommand::AudioSetState { group, state } => {
                    out.audio_actions
                        .push(crate::commands::ScriptAudioAction::SetState { group, state });
                }
                ScriptCommand::AudioPostTrigger { trigger, entity } => {
                    out.audio_actions.push(crate::commands::ScriptAudioAction::PostTrigger {
                        trigger,
                        entity,
                    });
                }
                ScriptCommand::AudioLoadBank { bank } => {
                    out.audio_actions
                        .push(crate::commands::ScriptAudioAction::LoadBank { bank });
                }
                ScriptCommand::AudioSetBus {
                    bus,
                    volume_db,
                    mute,
                    solo,
                    bypass_fx,
                } => {
                    out.audio_actions.push(crate::commands::ScriptAudioAction::SetBus {
                        bus,
                        volume_db,
                        mute,
                        solo,
                        bypass_fx,
                    });
                }
                ScriptCommand::SetVolumeDensity {
                    entity,
                    density_scale,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut vc) = world.ecs.get::<&mut engine_volume::VolumeComp>(e) {
                            vc.density_scale = density_scale.clamp(0.0, 20.0);
                            out.volumes_changed = true;
                        }
                    }
                }
                ScriptCommand::SetVolumeEmissive {
                    entity,
                    color,
                    intensity,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut vc) = world.ecs.get::<&mut engine_volume::VolumeComp>(e) {
                            vc.emissive_color = color;
                            vc.emissive_intensity = intensity.clamp(0.0, 50.0);
                            out.volumes_changed = true;
                        }
                    }
                }
                ScriptCommand::SetVolumeBlackbody {
                    entity,
                    temp_k,
                    intensity,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut vc) = world.ecs.get::<&mut engine_volume::VolumeComp>(e) {
                            vc.blackbody_temp_k = temp_k.clamp(0.0, 12000.0);
                            vc.blackbody_intensity = intensity.clamp(0.0, 50.0);
                            out.volumes_changed = true;
                        }
                    }
                }
                ScriptCommand::AddFluidImpulse {
                    pos,
                    dir,
                    radius,
                    strength,
                } => {
                    out.fluid_impulses.push((pos, dir, radius, strength));
                }
                ScriptCommand::InputAction(act) => {
                    out.input_actions.push(act);
                }
                ScriptCommand::DebugAction(act) => {
                    out.debug_actions.push(act);
                }
                ScriptCommand::SplineSetPoint {
                    entity,
                    index,
                    pos,
                    radius,
                    width,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut sp) = world.ecs.get::<&mut engine_curve::SplineComp>(e) {
                            if let Some(pt) = sp.spline.points.get_mut(index) {
                                pt.pos = pos;
                                if let Some(r) = radius {
                                    pt.radius = r;
                                }
                                if let Some(w) = width {
                                    pt.width = w;
                                }
                                sp.sanitize();
                                out.structure_changed = true;
                            }
                        }
                    }
                }
                ScriptCommand::SplineAddPoint {
                    entity,
                    pos,
                    radius,
                    width,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut sp) = world.ecs.get::<&mut engine_curve::SplineComp>(e) {
                            if sp.spline.points.len() < engine_curve::MAX_SPLINE_POINTS {
                                sp.spline.points.push(
                                    engine_curve::ControlPoint::at(pos)
                                        .with_radius(radius)
                                        .with_width(width),
                                );
                                sp.sanitize();
                                out.structure_changed = true;
                            }
                        }
                    }
                }
                ScriptCommand::SplineSetFollower {
                    entity,
                    speed,
                    distance,
                    enabled,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut fol) = world.ecs.get::<&mut engine_curve::SplineFollowerComp>(e) {
                            if let Some(s) = speed {
                                fol.speed = s;
                            }
                            if let Some(d) = distance {
                                fol.runtime.initialized = true;
                                fol.runtime.current_distance = d.max(0.0);
                                fol.runtime.finished = false;
                            }
                            if let Some(en) = enabled {
                                fol.enabled = en;
                            }
                            fol.sanitize();
                        }
                    }
                }
                ScriptCommand::VfxAction(act) => {
                    out.vfx_actions.push(act);
                }
                ScriptCommand::ContactAction(act) => {
                    out.contact_actions.push(act);
                }
                ScriptCommand::WindAction(act) => {
                    out.wind_actions.push(act);
                }
                ScriptCommand::WaterAction(act) => {
                    out.water_actions.push(act);
                }
                ScriptCommand::SequenceAction(act) => {
                    out.sequence_actions.push(act);
                }
                ScriptCommand::RenderExt(cmd) => {
                    out.render_cmds.push(cmd);
                }
                ScriptCommand::Texture(cmd) => {
                    out.texture_cmds.push(cmd);
                }
                ScriptCommand::SplatPatch(cmd) => {
                    out.splat_patches.push(cmd);
                }
                ScriptCommand::SplatSetActiveCount(cmd) => {
                    out.splat_active_counts.push(cmd);
                }
            }
        }
        if transform_dirty {
            world.rebuild_children_and_transforms();
        }
    }

    fn take_bridge_outputs(&mut self) -> (Vec<ScriptCommand>, Vec<ScriptLogEntry>) {
        let (_, cmds, logs) = self.take_bridge_and_outputs();
        (cmds, logs)
    }

    fn take_bridge_and_outputs(
        &mut self,
    ) -> (Option<FrameBridge>, Vec<ScriptCommand>, Vec<ScriptLogEntry>) {
        let Some(rc) = self.lua.remove_app_data::<RefCell<FrameBridge>>() else {
            return (None, Vec::new(), Vec::new());
        };
        let mut br = rc.into_inner();
        self.next_audio_playing_id = br.next_audio_playing_id;
        self.next_timer_id = br.next_timer_id;
        self.next_bus_handle = br.next_bus_handle;
        for (id, owner, remaining, interval, callback_key) in br.new_timers.drain(..) {
            self.active_timers.push(ActiveTimer {
                id,
                owner,
                remaining,
                interval,
                callback_key,
            });
        }
        if !br.cancelled_timers.is_empty() {
            let cancelled = std::mem::take(&mut br.cancelled_timers);
            let mut kept = Vec::with_capacity(self.active_timers.len());
            for t in self.active_timers.drain(..) {
                if cancelled.contains(&t.id) {
                    let _ = self.lua.remove_registry_value(t.callback_key);
                } else {
                    kept.push(t);
                }
            }
            self.active_timers = kept;
        }
        for (handle, topic, callback_key, persistent) in br.new_bus_listeners.drain(..) {
            self.bus_listeners.push(BusListener {
                handle,
                topic,
                callback_key,
                persistent,
            });
        }
        if !br.removed_bus_listeners.is_empty() {
            let removed = std::mem::take(&mut br.removed_bus_listeners);
            let mut kept = Vec::with_capacity(self.bus_listeners.len());
            for l in self.bus_listeners.drain(..) {
                if removed.contains(&l.handle) {
                    let _ = self.lua.remove_registry_value(l.callback_key);
                } else {
                    kept.push(l);
                }
            }
            self.bus_listeners = kept;
        }
        let cmds = std::mem::take(&mut br.commands);
        let logs = std::mem::take(&mut br.logs);
        (Some(br), cmds, logs)
    }

    /// Run Godot-style `on_frame(ctx, self, dt)` per render frame on active `ScriptComp` entities.
    /// Queries ONLY active `ScriptComp` entities via sparse `hecs` query, skips immediately when no
    /// active module defines `on_frame`, and reuses a single `FrameBridge` snapshot across read-only hooks!
    pub fn step_frame(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        if !dt.is_finite() || dt <= 0.0 {
            return out;
        }
        let active_scripts = collect_active_script_entities(world);
        if active_scripts.is_empty() {
            return out;
        }
        let mut frame_runners: Vec<(EntityId, ScriptComp)> = Vec::new();
        let mut union_features = 0u32;
        for (id, sc) in active_scripts {
            match self.ensure_module_meta(&sc.script_path) {
                Ok((hooks, feats)) => {
                    if (hooks & HOOK_ON_FRAME) != 0 {
                        union_features |= feats;
                        frame_runners.push((id, sc));
                    }
                }
                Err(err) => {
                    self.report_module_load_error_once(&sc.script_path, err, &mut out);
                }
            }
        }
        if frame_runners.is_empty() {
            return out;
        }
        let mut shared_bridge: Option<FrameBridge> = None;
        for (id, sc) in frame_runners {
            // Guarantee `on_ready` runs before the very first `on_frame`, and re-check entity liveness
            // in case `on_ready` disabled or despawned itself!
            if !self.initialized_entities.contains(&id) {
                self.ensure_script_initialized(
                    world,
                    id,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                );
                shared_bridge = None;
            }
            if world.hecs_entity(id).is_none() || !world.is_effective_active(id) {
                continue;
            }
            let cmds = self.invoke_script_hook_with_bridge(
                world,
                id,
                &sc.script_path,
                "on_frame",
                &sc.params,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                None,
                &mut out,
                &mut shared_bridge,
                union_features,
            );
            if !cmds.is_empty() {
                if commands_mutate_world(&cmds) {
                    shared_bridge = None;
                }
                self.flush_commands(
                    world,
                    cmds,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                    0,
                );
            }
        }
        out
    }

    /// Run post-physics / post-animation, pre-render `on_late_frame(ctx, self, dt)` on active
    /// `ScriptComp` entities (and autoloads). Ideal for logic-layer cameras reading final post-KCC
    /// transforms, performing `ctx.world.sphere_cast`, and pushing `ctx.camera.set_virtual_pose`
    /// with zero 1-frame lag before `CameraBrain::step` evaluates.
    pub fn step_late_frame(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        if !dt.is_finite() || dt < 0.0 {
            return out;
        }
        let active_scripts = collect_active_script_entities(world);
        if active_scripts.is_empty() && self.autoload_modules.is_empty() {
            return out;
        }
        let mut late_runners: Vec<(EntityId, ScriptComp, u32)> = Vec::new();
        let mut union_features = 0u32;
        for (id, sc) in active_scripts {
            match self.ensure_module_meta(&sc.script_path) {
                Ok((hooks, feats)) => {
                    if (hooks & HOOK_ON_LATE_FRAME) != 0 {
                        union_features |= feats;
                        late_runners.push((id, sc, hooks));
                    }
                }
                Err(err) => {
                    self.report_module_load_error_once(&sc.script_path, err, &mut out);
                }
            }
        }
        let mut late_autoloads: Vec<String> = Vec::new();
        for m in self.autoload_modules.clone() {
            if let Ok((hooks, feats)) = self.ensure_module_meta(&m) {
                if (hooks & HOOK_ON_LATE_FRAME) != 0 {
                    union_features |= feats;
                    late_autoloads.push(m);
                }
            }
        }
        if late_runners.is_empty() && late_autoloads.is_empty() {
            return out;
        }

        let mut shared_bridge: Option<FrameBridge> = None;

        // 1. Autoload singletons implementing `on_late_frame`
        let empty_params = BTreeMap::new();
        for mod_name in late_autoloads {
            let Ok((tbl, _, feats)) = self.load_module_meta(&mod_name) else {
                continue;
            };
            let Ok(func) = tbl.get::<Function>("on_late_frame") else {
                continue;
            };
            self.is_autoload_context = true;
            let bridge = self.make_frame_bridge_filtered(
                world,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                feats,
            );
            self.lua.set_app_data(RefCell::new(bridge));
            let self_tbl = self.ensure_autoload_state(&mod_name).ok();
            let game_tbl = self.game_state_table().ok();
            let call_res: mlua::Result<()> = (|| {
                let ctx = build_script_context(
                    &self.lua,
                    EntityId(0),
                    None,
                    None,
                    &mod_name,
                    &empty_params,
                    None,
                )?;
                if let Some(ref st) = self_tbl {
                    let _ = ctx.set("self_state", st.clone());
                }
                if let Some(ref gs) = game_tbl {
                    let _ = ctx.set("game_state", gs.clone());
                }
                let st = self_tbl.unwrap_or(self.lua.create_table()?);
                self.reset_interrupt_budget();
                func.call::<()>((ctx, st, dt))?;
                Ok(())
            })();
            self.is_autoload_context = false;
            let (cmds, logs) = self.take_bridge_outputs();
            self.record_logs(&logs, &mut out);
            if let Err(err) = call_res {
                let msg = format!("Autoload {mod_name}.on_late_frame error: {err}");
                self.push_log(ScriptLogLevel::Error, &mod_name, msg.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: mod_name.clone(),
                    message: msg,
                });
            }
            if !cmds.is_empty() {
                if commands_mutate_world(&cmds) {
                    shared_bridge = None;
                }
                self.flush_commands(
                    world,
                    cmds,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                    0,
                );
            }
        }

        // 2. Active entity scripts implementing `on_late_frame`
        for (id, sc, hooks) in late_runners {
            if shared_bridge.is_none() && !world.is_effective_active(id) {
                continue;
            }
            // Ensure first-frame entities initialize cleanly even if `step_late_frame` fires before the first fixed tick.
            if !self.initialized_entities.contains(&id) {
                self.initialized_entities.insert(id);
                for (init_bit, init_hook) in [
                    (HOOK_ON_ENTER_TREE, "on_enter_tree"),
                    (HOOK_ON_READY, "on_ready"),
                    (HOOK_ON_INIT, "on_init"),
                ] {
                    if (hooks & init_bit) != 0 {
                        let icmds = self.invoke_script_hook_with_bridge(
                            world,
                            id,
                            &sc.script_path,
                            init_hook,
                            &sc.params,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            None,
                            &mut out,
                            &mut shared_bridge,
                            union_features,
                        );
                        if !icmds.is_empty() {
                            if commands_mutate_world(&icmds) {
                                shared_bridge = None;
                            }
                            self.flush_commands(
                                world,
                                icmds,
                                dt,
                                sim_time,
                                keys_pressed,
                                keys_just_pressed,
                                &mut out,
                                0,
                            );
                        }
                    }
                }
            }

            let cmds = self.invoke_script_hook_with_bridge(
                world,
                id,
                &sc.script_path,
                "on_late_frame",
                &sc.params,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                None,
                &mut out,
                &mut shared_bridge,
                union_features,
            );
            if !cmds.is_empty() {
                if commands_mutate_world(&cmds) {
                    shared_bridge = None;
                }
                self.flush_commands(
                    world,
                    cmds,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    &mut out,
                    0,
                );
            }
        }
        out
    }

    /// Notify all initialized entities with Godot-style `on_exit_tree` & `on_destroy` (e.g., on Stop or scene unload).
    pub fn notify_play_stop(&mut self, world: &mut GameWorld, sim_time: f32) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        let ids: Vec<EntityId> = self.initialized_entities.iter().copied().collect();
        let empty = HashSet::new();
        for id in ids {
            let sc_opt = world
                .hecs_entity(id)
                .and_then(|e| world.ecs.get::<&ScriptComp>(e).ok().map(|s| (*s).clone()));
            if let Some(sc) = sc_opt {
                if sc.enabled && !sc.script_path.trim().is_empty() {
                    for hook in ["on_exit_tree", "on_destroy"] {
                        let cmds = self.invoke_script_hook(
                            world,
                            id,
                            &sc.script_path,
                            hook,
                            &sc.params,
                            0.0,
                            sim_time,
                            &empty,
                            &empty,
                            None,
                            &mut out,
                        );
                        self.flush_commands(world, cmds, 0.0, sim_time, &empty, &empty, &mut out, 0);
                    }
                }
            }
        }
        out
    }

    /// Notify Project Autoload Singletons that a scene transition is about to begin (`on_scene_changing`).
    pub fn notify_scene_changing(
        &mut self,
        world: &mut GameWorld,
        next_uri: &str,
        sim_time: f32,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        let empty = HashSet::new();
        self.notify_autoload_hook(
            world,
            "on_scene_changing",
            &serde_json::Value::String(next_uri.to_string()),
            0.0,
            sim_time,
            &empty,
            &empty,
            &mut out,
        );
        out
    }

    /// Notify Project Autoload Singletons that a new scene has loaded (`on_scene_loaded`).
    pub fn notify_scene_loaded(
        &mut self,
        world: &mut GameWorld,
        scene_uri: &str,
        sim_time: f32,
    ) -> ScriptStepOutput {
        let mut out = ScriptStepOutput::default();
        let empty = HashSet::new();
        self.notify_autoload_hook(
            world,
            "on_scene_loaded",
            &serde_json::Value::String(scene_uri.to_string()),
            0.0,
            sim_time,
            &empty,
            &empty,
            &mut out,
        );
        out
    }

    /// Public entry to fire any Autoload hook (`on_audio_cue`, `on_chemistry_reaction`, `on_destruct_fracture`, etc.).
    #[allow(clippy::too_many_arguments)]
    pub fn notify_autoload_hook(
        &mut self,
        world: &mut GameWorld,
        hook_name: &str,
        arg: &serde_json::Value,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) {
        let mods = self.autoload_modules.clone();
        if mods.is_empty() {
            return;
        }
        let empty_params = BTreeMap::new();
        for mod_name in mods {
            let Ok((tbl, _, feats)) = self.load_module_meta(&mod_name) else {
                continue;
            };
            let Ok(func) = tbl.get::<Function>(hook_name) else {
                continue;
            };
            self.is_autoload_context = true;
            let bridge = self.make_frame_bridge_filtered(
                world,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                feats,
            );
            self.lua.set_app_data(RefCell::new(bridge));
            let self_tbl = self.ensure_autoload_state(&mod_name).ok();
            let game_tbl = self.game_state_table().ok();
            let call_res: mlua::Result<()> = (|| {
                let ctx = build_script_context(
                    &self.lua,
                    EntityId(0),
                    None,
                    None,
                    &mod_name,
                    &empty_params,
                    None,
                )?;
                if let Some(ref st) = self_tbl {
                    let _ = ctx.set("self_state", st.clone());
                }
                if let Some(ref gs) = game_tbl {
                    let _ = ctx.set("game_state", gs.clone());
                }
                let st = self_tbl.unwrap_or(self.lua.create_table()?);
                let arg_val = self.lua.to_value(arg)?;
                self.reset_interrupt_budget();
                func.call::<()>((ctx, st, arg_val))?;
                Ok(())
            })();
            self.is_autoload_context = false;
            let (cmds, logs) = self.take_bridge_outputs();
            self.record_logs(&logs, out);
            if let Err(err) = call_res {
                let msg = format!("Autoload {mod_name}.{hook_name} error: {err}");
                self.push_log(ScriptLogLevel::Error, &mod_name, msg.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: mod_name.clone(),
                    message: msg,
                });
            }
            self.flush_commands(world, cmds, dt, sim_time, keys_pressed, keys_just_pressed, out, 0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_autoloads(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) {
        let mods = self.autoload_modules.clone();
        if mods.is_empty() {
            return;
        }
        let empty_params = BTreeMap::new();
        for mod_name in mods {
            let (tbl, hooks, feats) = match self.load_module_meta(&mod_name) {
                Ok(v) => v,
                Err(err) => {
                    if self.autoload_initialized.insert(mod_name.clone()) {
                        self.report_module_load_error_once(&mod_name, err, out);
                    }
                    continue;
                }
            };
            if self.autoload_initialized.insert(mod_name.clone()) {
                for (init_hook, bit) in [("on_ready", HOOK_ON_READY), ("on_init", HOOK_ON_INIT)] {
                    if (hooks & bit) == 0 {
                        continue;
                    }
                    if let Ok(func) = tbl.get::<Function>(init_hook) {
                        self.is_autoload_context = true;
                        let bridge = self.make_frame_bridge_filtered(
                            world,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            feats,
                        );
                        self.lua.set_app_data(RefCell::new(bridge));
                        let self_tbl = self.ensure_autoload_state(&mod_name).ok();
                        let game_tbl = self.game_state_table().ok();
                        let call_res: mlua::Result<()> = (|| {
                            let ctx = build_script_context(
                                &self.lua,
                                EntityId(0),
                                None,
                                None,
                                &mod_name,
                                &empty_params,
                                None,
                            )?;
                            if let Some(ref st) = self_tbl {
                                let _ = ctx.set("self_state", st.clone());
                            }
                            if let Some(ref gs) = game_tbl {
                                let _ = ctx.set("game_state", gs.clone());
                            }
                            let st = self_tbl.unwrap_or(self.lua.create_table()?);
                            self.reset_interrupt_budget();
                            func.call::<()>((ctx, st))?;
                            Ok(())
                        })();
                        self.is_autoload_context = false;
                        let (cmds, logs) = self.take_bridge_outputs();
                        self.record_logs(&logs, out);
                        if let Err(err) = call_res {
                            let msg = format!("Autoload {mod_name}.{init_hook} error: {err}");
                            self.push_log(ScriptLogLevel::Error, &mod_name, msg.clone());
                            out.logs.push(ScriptLogEntry {
                                level: ScriptLogLevel::Error,
                                source: mod_name.clone(),
                                message: msg,
                            });
                        }
                        self.flush_commands(
                            world,
                            cmds,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            out,
                            0,
                        );
                    }
                }
            }
            for (tick_hook, bit) in [
                ("on_physics_tick", HOOK_ON_PHYSICS_TICK),
                ("on_tick", HOOK_ON_TICK),
            ] {
                if (hooks & bit) == 0 {
                    continue;
                }
                if let Ok(func) = tbl.get::<Function>(tick_hook) {
                    self.is_autoload_context = true;
                    let bridge = self.make_frame_bridge_filtered(
                        world,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        feats,
                    );
                    self.lua.set_app_data(RefCell::new(bridge));
                    let self_tbl = self.ensure_autoload_state(&mod_name).ok();
                    let game_tbl = self.game_state_table().ok();
                    let call_res: mlua::Result<()> = (|| {
                        let ctx = build_script_context(
                            &self.lua,
                            EntityId(0),
                            None,
                            None,
                            &mod_name,
                            &empty_params,
                            None,
                        )?;
                        if let Some(ref st) = self_tbl {
                            let _ = ctx.set("self_state", st.clone());
                        }
                        if let Some(ref gs) = game_tbl {
                            let _ = ctx.set("game_state", gs.clone());
                        }
                        self.reset_interrupt_budget();
                        if tick_hook == "on_physics_tick" {
                            let st = self_tbl.unwrap_or(self.lua.create_table()?);
                            func.call::<()>((ctx, st, dt))?;
                        } else {
                            func.call::<()>((ctx, dt))?;
                        }
                        Ok(())
                    })();
                    self.is_autoload_context = false;
                    let (cmds, logs) = self.take_bridge_outputs();
                    self.record_logs(&logs, out);
                    if let Err(err) = call_res {
                        let msg = format!("Autoload {mod_name}.{tick_hook} error: {err}");
                        self.push_log(ScriptLogLevel::Error, &mod_name, msg.clone());
                        out.logs.push(ScriptLogEntry {
                            level: ScriptLogLevel::Error,
                            source: mod_name.clone(),
                            message: msg,
                        });
                    }
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        0,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tick_script_timers(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) {
        if self.active_timers.is_empty() {
            return;
        }
        let mut fired: Vec<(EntityId, Function)> = Vec::new();
        let mut remaining_timers = Vec::with_capacity(self.active_timers.len());
        for mut t in self.active_timers.drain(..) {
            t.remaining -= dt;
            if t.remaining <= 1e-5 {
                if let Ok(func) = self.lua.registry_value::<Function>(&t.callback_key) {
                    fired.push((t.owner, func));
                }
                if let Some(iv) = t.interval {
                    t.remaining = iv;
                    remaining_timers.push(t);
                } else {
                    let _ = self.lua.remove_registry_value(t.callback_key);
                }
            } else {
                remaining_timers.push(t);
            }
        }
        self.active_timers = remaining_timers;

        let empty_params = BTreeMap::new();
        for (owner, func) in fired {
            let bridge =
                self.make_frame_bridge(world, dt, sim_time, keys_pressed, keys_just_pressed);
            self.lua.set_app_data(RefCell::new(bridge));
            let self_tbl = if owner.0 != 0 {
                self.ensure_entity_state(owner).ok()
            } else {
                None
            };
            let game_tbl = self.game_state_table().ok();
            let call_res: mlua::Result<()> = (|| {
                let ctx = build_script_context(
                    &self.lua,
                    owner,
                    None,
                    None,
                    "ctx.timer",
                    &empty_params,
                    None,
                )?;
                if let Some(ref st) = self_tbl {
                    let _ = ctx.set("self_state", st.clone());
                }
                if let Some(ref gs) = game_tbl {
                    let _ = ctx.set("game_state", gs.clone());
                }
                self.reset_interrupt_budget();
                func.call::<()>(ctx)?;
                Ok(())
            })();
            let (cmds, logs) = self.take_bridge_outputs();
            self.record_logs(&logs, out);
            if let Err(err) = call_res {
                let msg = format!("ctx.timer callback error: {err}");
                self.push_log(ScriptLogLevel::Error, "ctx.timer", msg.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: "ctx.timer".into(),
                    message: msg,
                });
            }
            self.flush_commands(world, cmds, dt, sim_time, keys_pressed, keys_just_pressed, out, 0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_bus_event(
        &mut self,
        world: &mut GameWorld,
        topic: &str,
        payload: &serde_json::Value,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
        depth: usize,
    ) {
        if depth >= MAX_COMMAND_FLUSH_DEPTH || self.bus_listeners.is_empty() {
            return;
        }
        let funcs: Vec<Function> = self
            .bus_listeners
            .iter()
            .filter(|l| l.topic == topic || l.topic == "*")
            .filter_map(|l| self.lua.registry_value::<Function>(&l.callback_key).ok())
            .collect();
        if funcs.is_empty() {
            return;
        }
        let empty_params = BTreeMap::new();
        for func in funcs {
            let bridge =
                self.make_frame_bridge(world, dt, sim_time, keys_pressed, keys_just_pressed);
            self.lua.set_app_data(RefCell::new(bridge));
            let game_tbl = self.game_state_table().ok();
            let call_res: mlua::Result<()> = (|| {
                let ctx = build_script_context(
                    &self.lua,
                    EntityId(0),
                    None,
                    None,
                    "ctx.bus",
                    &empty_params,
                    None,
                )?;
                if let Some(ref gs) = game_tbl {
                    let _ = ctx.set("game_state", gs.clone());
                }
                let val = self.lua.to_value(payload)?;
                self.reset_interrupt_budget();
                func.call::<()>((val, ctx))?;
                Ok(())
            })();
            let (cmds, logs) = self.take_bridge_outputs();
            self.record_logs(&logs, out);
            if let Err(err) = call_res {
                let msg = format!("ctx.bus('{topic}') listener error: {err}");
                self.push_log(ScriptLogLevel::Error, "ctx.bus", msg.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: "ctx.bus".into(),
                    message: msg,
                });
            }
            self.flush_commands(
                world,
                cmds,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                out,
                depth,
            );
        }
    }

    /// Invoke a named function on a Luau module (`M[func_name](ctx, args)`) inside the sandbox
    /// and flush any emitted commands into `world` and `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn invoke_module_function(
        &mut self,
        world: &mut GameWorld,
        module_name: &str,
        func_name: &str,
        args: &serde_json::Value,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) -> Result<serde_json::Value, String> {
        let mod_tbl = self
            .load_module_table(module_name)
            .map_err(|e| format!("Failed to load module '{module_name}': {e}"))?;
        let func: Function = mod_tbl
            .get(func_name)
            .map_err(|_| format!("Module '{module_name}' has no function '{func_name}'"))?;
        let empty_params = BTreeMap::new();
        let bridge = self.make_frame_bridge(world, 0.0, sim_time, keys_pressed, keys_just_pressed);
        self.lua.set_app_data(RefCell::new(bridge));
        let game_tbl = self.game_state_table().ok();
        let call_res: mlua::Result<serde_json::Value> = (|| {
            let ctx = build_script_context(
                &self.lua,
                EntityId(0),
                None,
                None,
                module_name,
                &empty_params,
                None,
            )?;
            if let Some(ref gs) = game_tbl {
                let _ = ctx.set("game_state", gs.clone());
            }
            let arg_val = self.lua.to_value(args)?;
            self.reset_interrupt_budget();
            let ret: Value = func.call((ctx, arg_val))?;
            Ok(serde_json::to_value(&ret).unwrap_or(serde_json::Value::Null))
        })();
        let (cmds, logs) = self.take_bridge_outputs();
        self.record_logs(&logs, out);
        self.flush_commands(
            world,
            cmds,
            0.0,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            out,
            0,
        );
        call_res.map_err(|e| format!("Luau error in {module_name}.{func_name}: {e}"))
    }

    /// Evaluate a sandboxed inline Luau snippet receiving `(ctx)` and flush emitted commands.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_inline_snippet(
        &mut self,
        world: &mut GameWorld,
        source: &str,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) -> Result<serde_json::Value, String> {
        let wrapped = format!("return function(ctx)\n{source}\nend");
        let empty_params = BTreeMap::new();
        let bridge = self.make_frame_bridge(world, 0.0, sim_time, keys_pressed, keys_just_pressed);
        self.lua.set_app_data(RefCell::new(bridge));
        let game_tbl = self.game_state_table().ok();
        let call_res: mlua::Result<serde_json::Value> = (|| {
            let chunk_fn: Function = self
                .lua
                .load(&wrapped)
                .set_name("@__rpc_inline_eval")
                .eval()?;
            let ctx = build_script_context(
                &self.lua,
                EntityId(0),
                None,
                None,
                "__rpc_inline_eval",
                &empty_params,
                None,
            )?;
            if let Some(ref gs) = game_tbl {
                let _ = ctx.set("game_state", gs.clone());
            }
            self.reset_interrupt_budget();
            let ret: Value = chunk_fn.call(ctx)?;
            Ok(serde_json::to_value(&ret).unwrap_or(serde_json::Value::Null))
        })();
        let (cmds, logs) = self.take_bridge_outputs();
        self.record_logs(&logs, out);
        self.flush_commands(
            world,
            cmds,
            0.0,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            out,
            0,
        );
        call_res.map_err(|e| format!("Luau inline eval error: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_enhanced_action_events(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) {
        let events = self.runtime_snapshot.enhanced_input.frame_events.clone();
        if events.is_empty() {
            return;
        }
        let active_scripts = collect_active_script_entities(world);
        if active_scripts.is_empty() {
            return;
        }
        let mut action_scripts: Vec<(EntityId, u8, ScriptComp)> = Vec::new();
        let mut union_features = BRIDGE_FEAT_INPUT;
        for (id, sc) in active_scripts {
            let Ok((hooks, feats)) = self.ensure_module_meta(&sc.script_path) else {
                continue;
            };
            if (hooks & HOOK_ON_ACTION) == 0 {
                continue;
            }
            let player_idx = world
                .hecs_entity(id)
                .and_then(|e| {
                    world
                        .ecs
                        .get::<&engine_input::PlayerInputComp>(e)
                        .ok()
                        .map(|pi| pi.player_index)
                })
                .unwrap_or(0);
            union_features |= feats;
            action_scripts.push((id, player_idx, sc));
        }
        if action_scripts.is_empty() {
            return;
        }
        let mut shared_bridge: Option<FrameBridge> = None;
        for ev in events {
            let mut handled = false;
            for (id, player_idx, sc) in &action_scripts {
                if handled {
                    break;
                }
                if *player_idx != ev.player_index {
                    continue;
                }
                if shared_bridge.is_none() && !world.is_effective_active(*id) {
                    continue;
                }
                let Ok((tbl, _, feats)) = self.load_module_meta(&sc.script_path) else {
                    continue;
                };
                let Ok(func) = tbl.get::<Function>("on_action") else {
                    continue;
                };
                let needed = feats | union_features;
                let bridge = match shared_bridge.take() {
                    Some(mut b) if (b.loaded_features & needed) == needed => {
                        b.dt = dt;
                        b.sim_time = sim_time;
                        b.next_audio_playing_id = self.next_audio_playing_id;
                        b.next_timer_id = self.next_timer_id;
                        b.next_bus_handle = self.next_bus_handle;
                        b.is_autoload_context = self.is_autoload_context;
                        b.active_profile_scopes.clear();
                        b
                    }
                    _ => self.make_frame_bridge_filtered(
                        world,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        needed,
                    ),
                };
                self.lua.set_app_data(RefCell::new(bridge));
                let self_tbl = self.ensure_entity_state(*id).ok();
                let game_tbl = self.game_state_table().ok();
                let call_res: mlua::Result<bool> = (|| {
                    let ctx = build_script_context(
                        &self.lua,
                        *id,
                        None,
                        None,
                        &sc.script_path,
                        &sc.params,
                        None,
                    )?;
                    if let Some(ref st) = self_tbl {
                        let _ = ctx.set("self_state", st.clone());
                    }
                    if let Some(ref gs) = game_tbl {
                        let _ = ctx.set("game_state", gs.clone());
                    }
                    let ev_tbl = self.lua.create_table()?;
                    ev_tbl.set("player_index", ev.player_index)?;
                    ev_tbl.set("action", ev.action.as_str())?;
                    ev_tbl.set("event", ev.event.as_str())?;
                    ev_tbl.set("value", ev.value.as_axis1d())?;
                    let v2 = self.lua.create_table()?;
                    let a2 = ev.value.as_axis2d();
                    v2.set(1, a2[0])?;
                    v2.set(2, a2[1])?;
                    ev_tbl.set("vec2", v2)?;
                    let v3 = self.lua.create_table()?;
                    let a3 = ev.value.as_axis3d();
                    v3.set(1, a3[0])?;
                    v3.set(2, a3[1])?;
                    v3.set(3, a3[2])?;
                    ev_tbl.set("vec3", v3)?;
                    ev_tbl.set("elapsed_ongoing", ev.elapsed_ongoing_sec)?;
                    ev_tbl.set("elapsed_triggered", ev.elapsed_triggered_sec)?;
                    let st = self_tbl.unwrap_or(self.lua.create_table()?);
                    self.reset_interrupt_budget();
                    let ret: Value = func.call((ctx, st, ev_tbl))?;
                    Ok(matches!(ret, Value::Boolean(true)))
                })();
                let (bridge_back, cmds, logs) = self.take_bridge_and_outputs();
                self.record_logs(&logs, out);
                if let Ok(true) = call_res {
                    handled = true;
                }
                if !commands_mutate_world(&cmds) {
                    shared_bridge = bridge_back;
                }
                if !cmds.is_empty() {
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        0,
                    );
                }
            }
        }
    }

    fn dispatch_input_events(
        &mut self,
        world: &mut GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        out: &mut ScriptStepOutput,
    ) {
        if keys_just_pressed.is_empty() && self.runtime_snapshot.keys_just_released.is_empty() {
            return;
        }
        let active_scripts = collect_active_script_entities(world);
        if active_scripts.is_empty() {
            return;
        }
        let mut input_scripts: Vec<(EntityId, ScriptComp, u32)> = Vec::new();
        let mut union_features = BRIDGE_FEAT_INPUT;
        for (id, sc) in active_scripts {
            let Ok((hooks, feats)) = self.ensure_module_meta(&sc.script_path) else {
                continue;
            };
            if (hooks & (HOOK_ON_INPUT | HOOK_ON_UNHANDLED_INPUT)) != 0 {
                union_features |= feats;
                input_scripts.push((id, sc, hooks));
            }
        }
        if input_scripts.is_empty() {
            return;
        }
        let mut events: Vec<(&'static str, String)> = Vec::new();
        for k in keys_just_pressed {
            let kind = if k.starts_with("mouse_") {
                "mouse_down"
            } else {
                "key_down"
            };
            events.push((kind, k.clone()));
        }
        for k in &self.runtime_snapshot.keys_just_released {
            let kind = if k.starts_with("mouse_") {
                "mouse_up"
            } else {
                "key_up"
            };
            events.push((kind, k.clone()));
        }
        let mut shared_bridge: Option<FrameBridge> = None;
        for (kind, key) in events {
            let mut handled = false;
            // Pass 1: Godot-style `on_input` across all active entities (stops when consumed)
            for (id, sc, hooks) in &input_scripts {
                if handled {
                    break;
                }
                if (hooks & HOOK_ON_INPUT) == 0 {
                    continue;
                }
                if shared_bridge.is_none() && !world.is_effective_active(*id) {
                    continue;
                }
                let Ok((tbl, _, feats)) = self.load_module_meta(&sc.script_path) else {
                    continue;
                };
                let Ok(func) = tbl.get::<Function>("on_input") else {
                    continue;
                };
                let needed = feats | union_features;
                let bridge = match shared_bridge.take() {
                    Some(mut b) if (b.loaded_features & needed) == needed => {
                        b.dt = dt;
                        b.sim_time = sim_time;
                        b.next_audio_playing_id = self.next_audio_playing_id;
                        b.next_timer_id = self.next_timer_id;
                        b.next_bus_handle = self.next_bus_handle;
                        b.is_autoload_context = self.is_autoload_context;
                        b.active_profile_scopes.clear();
                        b
                    }
                    _ => self.make_frame_bridge_filtered(
                        world,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        needed,
                    ),
                };
                self.lua.set_app_data(RefCell::new(bridge));
                let self_tbl = self.ensure_entity_state(*id).ok();
                let game_tbl = self.game_state_table().ok();
                let mpos = self.runtime_snapshot.mouse_pos;
                let call_res: mlua::Result<bool> = (|| {
                    let ctx = build_script_context(
                        &self.lua,
                        *id,
                        None,
                        None,
                        &sc.script_path,
                        &sc.params,
                        None,
                    )?;
                    if let Some(ref st) = self_tbl {
                        let _ = ctx.set("self_state", st.clone());
                    }
                    if let Some(ref gs) = game_tbl {
                        let _ = ctx.set("game_state", gs.clone());
                    }
                    let ev_tbl = self.lua.create_table()?;
                    ev_tbl.set("kind", kind)?;
                    ev_tbl.set("key", key.as_str())?;
                    let mp = self.lua.create_table()?;
                    mp.set(1, mpos[0])?;
                    mp.set(2, mpos[1])?;
                    ev_tbl.set("mouse_pos", mp)?;
                    let st = self_tbl.unwrap_or(self.lua.create_table()?);
                    self.reset_interrupt_budget();
                    let ret: Value = func.call((ctx, st, ev_tbl))?;
                    Ok(matches!(ret, Value::Boolean(true)))
                })();
                let (bridge_back, cmds, logs) = self.take_bridge_and_outputs();
                self.record_logs(&logs, out);
                if let Ok(true) = call_res {
                    handled = true;
                }
                if !commands_mutate_world(&cmds) {
                    shared_bridge = bridge_back;
                }
                if !cmds.is_empty() {
                    self.flush_commands(
                        world,
                        cmds,
                        dt,
                        sim_time,
                        keys_pressed,
                        keys_just_pressed,
                        out,
                        0,
                    );
                }
            }
            // Pass 2: Godot-style `on_unhandled_input` ONLY if no entity consumed the event in Pass 1
            if !handled {
                for (id, sc, hooks) in &input_scripts {
                    if (hooks & HOOK_ON_UNHANDLED_INPUT) == 0 {
                        continue;
                    }
                    if shared_bridge.is_none() && !world.is_effective_active(*id) {
                        continue;
                    }
                    let Ok((tbl, _, feats)) = self.load_module_meta(&sc.script_path) else {
                        continue;
                    };
                    let Ok(func) = tbl.get::<Function>("on_unhandled_input") else {
                        continue;
                    };
                    let needed = feats | union_features;
                    let bridge = match shared_bridge.take() {
                        Some(mut b) if (b.loaded_features & needed) == needed => {
                            b.dt = dt;
                            b.sim_time = sim_time;
                            b.next_audio_playing_id = self.next_audio_playing_id;
                            b.next_timer_id = self.next_timer_id;
                            b.next_bus_handle = self.next_bus_handle;
                            b.is_autoload_context = self.is_autoload_context;
                            b.active_profile_scopes.clear();
                            b
                        }
                        _ => self.make_frame_bridge_filtered(
                            world,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            needed,
                        ),
                    };
                    self.lua.set_app_data(RefCell::new(bridge));
                    let self_tbl = self.ensure_entity_state(*id).ok();
                    let game_tbl = self.game_state_table().ok();
                    let mpos = self.runtime_snapshot.mouse_pos;
                    let _ = (|| -> mlua::Result<()> {
                        let ctx = build_script_context(
                            &self.lua,
                            *id,
                            None,
                            None,
                            &sc.script_path,
                            &sc.params,
                            None,
                        )?;
                        if let Some(ref st) = self_tbl {
                            let _ = ctx.set("self_state", st.clone());
                        }
                        if let Some(ref gs) = game_tbl {
                            let _ = ctx.set("game_state", gs.clone());
                        }
                        let ev_tbl = self.lua.create_table()?;
                        ev_tbl.set("kind", kind)?;
                        ev_tbl.set("key", key.as_str())?;
                        let mp = self.lua.create_table()?;
                        mp.set(1, mpos[0])?;
                        mp.set(2, mpos[1])?;
                        ev_tbl.set("mouse_pos", mp)?;
                        let st = self_tbl.unwrap_or(self.lua.create_table()?);
                        self.reset_interrupt_budget();
                        func.call::<()>((ctx, st, ev_tbl))?;
                        Ok(())
                    })();
                    let (bridge_back, cmds, logs) = self.take_bridge_and_outputs();
                    self.record_logs(&logs, out);
                    if !commands_mutate_world(&cmds) {
                        shared_bridge = bridge_back;
                    }
                    if !cmds.is_empty() {
                        self.flush_commands(
                            world,
                            cmds,
                            dt,
                            sim_time,
                            keys_pressed,
                            keys_just_pressed,
                            out,
                            0,
                        );
                    }
                }
            }
        }
    }

    fn record_logs(&mut self, logs: &[ScriptLogEntry], out: &mut ScriptStepOutput) {
        for l in logs {
            self.push_log(l.level, l.source.clone(), l.message.clone());
            out.logs.push(l.clone());
        }
    }
}

fn mutate_ui_canvas<F>(
    world: &mut GameWorld,
    canvas_entity: Option<EntityId>,
    mut f: F,
) -> bool
where
    F: FnMut(&mut UiCanvasComp) -> bool,
{
    if let Some(cid) = canvas_entity {
        if let Some(e) = world.hecs_entity(cid) {
            if let Ok(mut uc) = world.ecs.get::<&mut UiCanvasComp>(e) {
                return f(&mut uc);
            }
        }
        return false;
    }
    let ids: Vec<EntityId> = world.entity_ids().to_vec();
    for id in ids {
        if let Some(e) = world.hecs_entity(id) {
            if let Ok(mut uc) = world.ecs.get::<&mut UiCanvasComp>(e) {
                if f(&mut uc) {
                    return true;
                }
            }
        }
    }
    false
}

struct RequireState {
    scripts_root: PathBuf,
    vfs: Option<Arc<dyn Vfs>>,
    scripts_dir_rel: String,
    inline_modules: HashMap<String, String>,
    require_cache: HashMap<String, RegistryKey>,
    /// Stack of `(module_name, is_dir_init)` so `require("./bar")` inside `foo/init.luau` resolves to `foo/bar`.
    loading_stack: Vec<(String, bool)>,
    /// Union of `BRIDGE_FEAT_*` scanned from all `require()`d helper modules since last cache clear.
    required_features: u32,
}

impl Default for RequireState {
    fn default() -> Self {
        Self {
            scripts_root: PathBuf::from("scripts"),
            vfs: None,
            scripts_dir_rel: "scripts".to_string(),
            inline_modules: HashMap::new(),
            require_cache: HashMap::new(),
            loading_stack: Vec::new(),
            required_features: 0,
        }
    }
}

/// Bind restricted `require(module_name)` BEFORE locking the Luau sandbox, with cycle detection,
/// mutable `scripts_root` / `Vfs` re-rooting, relative `./` / `../` resolution, `init.luau` support,
/// per-runtime require caching, and canonical path containment.
fn install_safe_require(lua: &Lua, scripts_root: &Path) -> Result<(), String> {
    lua.set_app_data(RefCell::new(RequireState {
        scripts_root: scripts_root.to_path_buf(),
        ..Default::default()
    }));

    let req_fn = lua
        .create_function(move |lua, mod_name: String| -> mlua::Result<Value> {
            let caller_entry = lua
                .app_data_ref::<RefCell<RequireState>>()
                .and_then(|r| r.borrow().loading_stack.last().cloned());
            let norm = resolve_require_module_name(
                &mod_name,
                caller_entry.as_ref().map(|(s, is_init)| (s.as_str(), *is_init)),
            )
            .map_err(mlua::Error::runtime)?;

            // Check cache & circular require guard, and snapshot current root/VFS
            let (root, vfs, scripts_dir_rel) = {
                let Some(reg) = lua.app_data_ref::<RefCell<RequireState>>() else {
                    return Err(mlua::Error::runtime("Require registry unavailable"));
                };
                let st = reg.borrow();
                if let Some(key) = st.require_cache.get(&norm) {
                    return lua.registry_value::<Value>(key);
                }
                if st.loading_stack.iter().any(|(m, _)| m == &norm) {
                    return Err(mlua::Error::runtime(format!(
                        "Circular require detected involving '{norm}'"
                    )));
                }
                (
                    st.scripts_root.clone(),
                    st.vfs.clone(),
                    st.scripts_dir_rel.clone(),
                )
            };

            // Resolve VFS first (shipping/project), then disk file, then inline registry
            let source_res: mlua::Result<(String, bool)> = if let Some(pair) = vfs
                .as_ref()
                .and_then(|v| read_script_from_vfs_with_kind(v.as_ref(), &scripts_dir_rel, &norm))
            {
                Ok(pair)
            } else if let Some(pair) = read_script_file_with_kind(&root, &norm) {
                Ok(pair)
            } else if let Some(reg) = lua.app_data_ref::<RefCell<RequireState>>() {
                reg.borrow()
                    .inline_modules
                    .get(&norm)
                    .cloned()
                    .map(|src| (src, false))
                    .ok_or_else(|| {
                        mlua::Error::runtime(format!("Luau module '{norm}' not found"))
                    })
            } else {
                Err(mlua::Error::runtime(format!(
                    "Luau module '{norm}' not found"
                )))
            };

            let eval_res = match source_res {
                Ok((src, is_dir_init)) => {
                    let req_feats = scan_source_bridge_features(&src);
                    if let Some(reg) = lua.app_data_ref::<RefCell<RequireState>>() {
                        let mut st = reg.borrow_mut();
                        st.required_features |= req_feats;
                        st.loading_stack.push((norm.clone(), is_dir_init));
                    }
                    let r = lua.load(&src).set_name(format!("@{norm}")).eval::<Value>();
                    if let Some(reg) = lua.app_data_ref::<RefCell<RequireState>>() {
                        let mut st = reg.borrow_mut();
                        st.loading_stack.pop();
                        if let Ok(ref val) = r {
                            if let Ok(key) = lua.create_registry_value(val.clone()) {
                                st.require_cache.insert(norm, key);
                            }
                        }
                    }
                    r
                }
                Err(e) => Err(e),
            };
            eval_res
        })
        .map_err(|e| e.to_string())?;

    lua.globals()
        .set("require", req_fn)
        .map_err(|e| e.to_string())
}

fn resolve_require_module_name(raw: &str, caller: Option<(&str, bool)>) -> Result<String, String> {
    let trimmed = raw.trim().replace('\\', "/");
    if trimmed.starts_with("./") || trimmed.starts_with("../") {
        let mut base_parts: Vec<String> = caller
            .map(|(c, is_dir_init)| {
                let mut segs: Vec<String> = c.split('/').map(|s| s.to_string()).collect();
                if !is_dir_init && !segs.is_empty() {
                    segs.pop();
                }
                segs
            })
            .unwrap_or_default();
        let lower = trimmed.to_ascii_lowercase();
        let stripped = if lower.ends_with(".luau") {
            &trimmed[..trimmed.len() - 5]
        } else if lower.ends_with(".lua") {
            &trimmed[..trimmed.len() - 4]
        } else {
            &trimmed
        };
        for seg in stripped.split('/') {
            match seg {
                "" | "." => {}
                ".." => {
                    if base_parts.pop().is_none() {
                        return Err(format!(
                            "Relative require escapes scripts root: '{raw}'"
                        ));
                    }
                }
                other => {
                    if other.contains(':') || other.contains('\0') {
                        return Err(format!("Invalid script module segment: '{raw}'"));
                    }
                    base_parts.push(other.to_string());
                }
            }
        }
        if base_parts.is_empty() {
            return Err(format!("Invalid relative script module path: '{raw}'"));
        }
        return Ok(base_parts.join("/"));
    }
    normalize_module_name(raw)
}

// `normalize_module_name` is defined in `crate::snapshot` and re-exported at top of this module.

fn read_script_from_vfs(vfs: &dyn Vfs, scripts_dir_rel: &str, norm_name: &str) -> Option<String> {
    read_script_from_vfs_with_kind(vfs, scripts_dir_rel, norm_name).map(|(s, _)| s)
}

fn read_script_from_vfs_with_kind(
    vfs: &dyn Vfs,
    scripts_dir_rel: &str,
    norm_name: &str,
) -> Option<(String, bool)> {
    let prefix = scripts_dir_rel.trim_matches('/');
    let candidates = [
        (format!("{prefix}/{norm_name}.luau"), false),
        (format!("{prefix}/{norm_name}.lua"), false),
        (format!("{prefix}/{norm_name}/init.luau"), true),
        (format!("{prefix}/{norm_name}/init.lua"), true),
        (format!("{norm_name}.luau"), false),
        (format!("{norm_name}/init.luau"), true),
    ];
    for (uri, is_dir_init) in candidates {
        if vfs.exists_res(&uri) {
            if let Ok(src) = vfs.read_res_string(&uri) {
                return Some((src, is_dir_init));
            }
        }
    }
    None
}

fn read_script_file(root: &Path, norm_name: &str) -> Option<String> {
    read_script_file_with_kind(root, norm_name).map(|(s, _)| s)
}

fn read_script_file_with_kind(root: &Path, norm_name: &str) -> Option<(String, bool)> {
    let canon_root = std::fs::canonicalize(root).ok()?;
    for (candidate, is_dir_init) in [
        (root.join(format!("{norm_name}.luau")), false),
        (root.join(format!("{norm_name}.lua")), false),
        (root.join(norm_name).join("init.luau"), true),
        (root.join(norm_name).join("init.lua"), true),
    ] {
        if candidate.is_file() {
            let canon_file = std::fs::canonicalize(&candidate).ok()?;
            if canon_file.starts_with(&canon_root) {
                return std::fs::read_to_string(&canon_file)
                    .ok()
                    .map(|s| (s, is_dir_init));
            }
        }
    }
    None
}

/// Apply a Play-mode crater directly onto the matching `TerrainComp` in `world` (`play_world`)
/// so all subsequent callbacks/scripts/ticks in the same step observe the updated heightfield.
fn stamp_world_terrain_crater_cpu(
    world: &mut GameWorld,
    world_x: f32,
    world_z: f32,
    radius: f32,
    depth: f32,
) -> bool {
    use engine_ecs::components::GlobalTransform;
    use glam::{Mat4, Vec3};

    let mut best: Option<(EntityId, f32, f32, Mat4)> = None;
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(tc) = world.ecs.get::<&TerrainComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let s = tc.sample_world(global, world_x, world_z);
        let horiz = (world_x - s.pos[0]).hypot(world_z - s.pos[2]);
        if horiz <= 1e-3 {
            best = Some((id, horiz, s.pos[1], global));
            break;
        }
        if best.map(|(_, d, _, _)| horiz < d).unwrap_or(true) {
            best = Some((id, horiz, s.pos[1], global));
        }
    }
    let Some((tid, _, surface_y, global)) = best else {
        return false;
    };
    let Some(e) = world.hecs_entity(tid) else {
        return false;
    };
    let inv = if global.is_finite() && global.determinant().abs() > 1e-8 {
        global.inverse()
    } else {
        Mat4::IDENTITY
    };
    let lp = inv.transform_point3(Vec3::new(world_x, surface_y, world_z));
    let sx = global.x_axis.truncate().length().max(1e-3);
    let sy = global.y_axis.truncate().length().max(1e-3);
    let sz = global.z_axis.truncate().length().max(1e-3);
    if let Ok(mut tc) = world.ecs.get::<&mut TerrainComp>(e) {
        tc.stamp_crater_local(lp.x, lp.z, radius / ((sx + sz) * 0.5), depth / sy);
        return true;
    }
    false
}

#[cfg(test)]
mod terrain_bridge_tests {
    use super::*;
    use engine_ecs::components::ScriptComp;
    use engine_ecs::world::{EntityBlueprint, SceneMeta};
    use engine_terrain::{TerrainComp, TerrainGenConfig, TrailChannel};

    #[test]
    fn luau_terrain_api_queries_and_emits_crater_and_trail() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut tc = TerrainComp::new(TerrainGenConfig {
            grid_x: 17,
            grid_z: 17,
            chunk_size: 16,
            cell_size: 0.25,
            amplitude: 0.0,
            terrace_steps: None,
            water_level: Some(-0.5),
            ..Default::default()
        });
        tc.flow_overrides.insert(8 * 17 + 8, [1.5, -0.5]);
        tc.ensure_grid();

        engine_scene::plugins::ensure_builtin_components_registered();
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Valley".into(),
                ..Default::default()
            }
            .with_comp("terrain", &tc),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "CraterAgent".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "inline/terrain_test".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let mut rt = LuauRuntime::new("scripts").expect("rt");
        rt.register_inline_module(
            "inline/terrain_test",
            r#"
            return {
                on_init = function(ctx)
                    local h0 = ctx.terrain.get_height(0.0, 0.0)
                    local n = ctx.terrain.get_normal(0.0, 0.0)
                    local b = ctx.terrain.get_biome(0.0, 0.0)
                    local uw = ctx.terrain.is_underwater(0.0, 0.0)
                    local fl = ctx.terrain.get_flow(0.0, 0.0)
                    assert(h0 ~= nil, "height must not be nil")
                    assert(n ~= nil and n.y > 0.9, "normal.y must point up")
                    assert(b ~= nil and #b > 0, "biome must exist")
                    assert(uw == false, "above water level")
                    assert(fl.x > 1.0, "flow.x must reflect override")
                    ctx.terrain.stamp_crater(0.0, 0.0, 1.0, 0.6)
                    local h1 = ctx.terrain.get_height(0.0, 0.0)
                    assert(h1 < h0 - 0.2, "same-tick get_height must reflect crater")
                    ctx.terrain.add_trail(0.5, -0.5, "ripple", 0.7, 1.2)
                end
            }
            "#,
        );

        let keys = HashSet::new();
        let out = rt.step_tick(&mut world, 1.0 / 60.0, 1.0 / 60.0, &keys, &keys);
        assert!(
            out.logs.iter().all(|l| l.level != ScriptLogLevel::Error),
            "Luau script errors: {:?}",
            out.logs
        );
        assert_eq!(out.terrain_craters.len(), 1);
        assert!((out.terrain_craters[0].1 - 1.0).abs() < 1e-4);
        assert_eq!(out.terrain_trails.len(), 1);
        assert_eq!(out.terrain_trails[0].1, TrailChannel::Ripple);
    }

    #[test]
    fn luau_terrain_crater_visible_same_tick_on_tick_and_sibling_script_and_nan_noops() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut tc = TerrainComp::new(TerrainGenConfig {
            grid_x: 17,
            grid_z: 17,
            chunk_size: 16,
            cell_size: 0.25,
            amplitude: 0.0,
            terrace_steps: None,
            water_level: None,
            ..Default::default()
        });
        tc.ensure_grid();

        engine_scene::plugins::ensure_builtin_components_registered();
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Flat".into(),
                ..Default::default()
            }
            .with_comp("terrain", &tc),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "CraterMaker".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "inline/crater_maker".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Observer".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "inline/crater_observer".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let mut rt = LuauRuntime::new("scripts").expect("rt");
        rt.register_inline_module(
            "inline/crater_maker",
            r#"
            return {
                on_init = function(ctx)
                    local nan = 0/0
                    assert(ctx.terrain.get_height(nan, 0.0) == nil, "NaN query must return nil")
                    -- Non-finite / non-positive mutations must safely no-op!
                    ctx.terrain.stamp_crater(nan, 0.0, 1.0, 0.8)
                    ctx.terrain.stamp_crater(0.0, 0.0, -1.0, 0.8)
                    ctx.terrain.add_trail(nan, 0.0, "print", 0.5, 1.0)
                    ctx.terrain.stamp_crater(0.0, 0.0, 1.0, 0.6)
                end,
                on_tick = function(ctx, dt)
                    local h = ctx.terrain.get_height(0.0, 0.0)
                    assert(h ~= nil and h < -0.25, "Same-tick on_tick must observe on_init crater, got " .. tostring(h))
                end
            }
            "#,
        );
        rt.register_inline_module(
            "inline/crater_observer",
            r#"
            return {
                on_tick = function(ctx, dt)
                    local h = ctx.terrain.get_height(0.0, 0.0)
                    assert(h ~= nil and h < -0.25, "Sibling script must observe crater in same tick, got " .. tostring(h))
                end
            }
            "#,
        );

        let keys = HashSet::new();
        let out = rt.step_tick(&mut world, 1.0 / 60.0, 1.0 / 60.0, &keys, &keys);
        assert!(
            out.logs.iter().all(|l| l.level != ScriptLogLevel::Error),
            "Luau errors: {:?}",
            out.logs
        );
        assert_eq!(out.terrain_craters.len(), 1, "NaN & negative-radius craters must be dropped");
        assert!(out.terrain_trails.is_empty(), "NaN trail must be dropped");
    }

    #[test]
    fn luau_living_world_chem_destruct_pcg_bridge_same_tick_and_nan_guards() {
        use engine_chemistry::{EnvironmentFieldComp, EnvironmentFieldConfig};
        use engine_destruct::{DestructibleVoxelComp, VoxelRecipe};
        use engine_ecs::components::{ScriptComp, Transform};
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_pcg::{PcgWorldComp, PcgWorldRecipe};

        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        world.spawn_blueprint(
            EntityBlueprint {
                name: "PcgRoot".into(),
                ..EntityBlueprint::default()
            }
            .with_comp(
                "pcg_world",
                &PcgWorldComp {
                    recipe: PcgWorldRecipe::living_valley_default(),
                    ..PcgWorldComp::default()
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "ChemField".into(),
                ..EntityBlueprint::default()
            }
            .with_comp(
                "environment_field",
                &EnvironmentFieldComp::new(EnvironmentFieldConfig {
                    grid_x: 16,
                    grid_z: 16,
                    cell_size: 1.0,
                    ..Default::default()
                }),
            ),
        );
        let tower_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "Watchtower".into(),
                transform: Transform::default(),
                ..EntityBlueprint::default()
            }
            .with_comp(
                "destructible_voxel",
                &DestructibleVoxelComp::new(
                    VoxelRecipe::Watchtower {
                        width: 8,
                        height: 12,
                        depth: 8,
                    },
                    0.25,
                ),
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Caster".into(),
                ..EntityBlueprint::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "inline/living_world_caster".into(),
                    enabled: true,
                    params: Default::default(),
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let mut rt = LuauRuntime::new("scripts").expect("rt");
        rt.register_inline_module(
            "inline/living_world_caster",
            &format!(
                r#"
                return {{
                    on_init = function(ctx)
                        local nan = 0/0
                        local seed = ctx.pcg.get_seed()
                        assert(seed ~= nil and seed > 0, "pcg seed missing")
                        local integ = ctx.destruct.get_integrity({tid})
                        local rem = ctx.destruct.remaining_voxels({tid})
                        assert(integ ~= nil and integ > 0.99 and rem ~= nil and rem > 100, "destruct snapshot missing")
                        -- NaN / invalid calls must safely no-op
                        ctx.chem.inject(nan, 0.0, "fire", 2.0, 1.0)
                        ctx.destruct.blast({{ x = nan, y = 0.0, z = 0.0 }}, 2.0, 6.0)
                        -- Valid inject + named-field table blast
                        ctx.chem.inject(0.0, 0.0, "fire", 2.0, 1.0)
                        ctx.destruct.blast({{ x = 1.5, y = 0.5, z = -1.0 }}, 1.8, 7.0, {tid})
                    end,
                    on_tick = function(ctx, dt)
                        local s = ctx.chem.sample(0.0, 0.0)
                        local t = ctx.chem.get_temp(0.0, 0.0)
                        assert(s ~= nil and s.cell ~= nil and s.cell.temperature > 100.0 and t ~= nil and t > 100.0, "same-tick chem sample must see fire inject")
                    end
                }}
                "#,
                tid = tower_id.0
            ),
        );

        let keys = HashSet::new();
        let out = rt.step_tick(&mut world, 1.0 / 60.0, 1.0 / 60.0, &keys, &keys);
        assert!(
            out.logs.iter().all(|l| l.level != ScriptLogLevel::Error),
            "Luau errors: {:?}",
            out.logs
        );
        assert_eq!(out.chem_injects.len(), 1, "NaN chem inject must be dropped");
        assert_eq!(out.destruct_blasts.len(), 1, "NaN destruct blast must be dropped");
        assert_eq!(out.destruct_blasts[0].0, Some(tower_id));
        assert_eq!(out.destruct_blasts[0].1, [1.5, 0.5, -1.0]);
    }

    #[test]
    fn luau_gameplay_trigger_callbacks_and_char_nav_api() {
        use engine_ecs::components::{ScriptComp, Transform};
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_gameplay::{
            CharacterControllerComp, NavAgentComp, NavGoal, TriggerEvent, TriggerEventKind,
            TriggerVolumeComp,
        };

        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let hero_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "Hero".into(),
                transform: Transform {
                    pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..EntityBlueprint::default()
            }
            .with_comp("character_controller", &CharacterControllerComp::default())
            .with_comp("nav_agent", &NavAgentComp::default()),
        );
        let trig_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "Zone".into(),
                transform: Transform {
                    pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..EntityBlueprint::default()
            }
            .with_comp("trigger_volume", &TriggerVolumeComp::default())
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "inline/trig_zone".into(),
                    enabled: true,
                    params: Default::default(),
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let mut rt = LuauRuntime::new("scripts").expect("rt");
        rt.register_inline_module(
            "inline/trig_zone",
            r#"
            return {
                on_trigger_enter = function(ctx, other_id, trigger_id)
                    assert(trigger_id == ctx.owner, "trigger_id must equal ctx.owner")
                    local cs = ctx.char.state(other_id)
                    assert(cs ~= nil, "ctx.char.state must return table")
                    local ns = ctx.nav.state(other_id)
                    assert(ns ~= nil and ns.status == "idle", "ctx.nav.state must return idle")
                    ctx.char.move(other_id, 1.0, 0.0, true, true)
                    ctx.nav.set_point(other_id, { 4.0, 0.0, 2.0 })
                    ctx.log("ENTER:" .. tostring(other_id))
                end,
                on_trigger_stay = function(ctx, other_id, trigger_id, stay_dt)
                    assert(stay_dt > 0.0, "stay_dt must be positive")
                    ctx.log("STAY:" .. tostring(other_id))
                end,
                on_trigger_exit = function(ctx, other_id, trigger_id)
                    ctx.nav.stop(other_id)
                    ctx.char.teleport(other_id, { -2.0, 0.0, 0.0 })
                    ctx.log("EXIT:" .. tostring(other_id))
                end,
            }
            "#,
        );

        let keys = HashSet::new();
        let out_enter = rt.dispatch_trigger_events(
            &mut world,
            &[TriggerEvent {
                trigger_id: trig_id.0,
                other_id: hero_id.0,
                kind: TriggerEventKind::Enter,
                dt: 1.0 / 60.0,
            }],
            1.0 / 60.0,
            0.1,
            &keys,
            &keys,
        );
        assert!(out_enter.logs.iter().all(|l| l.level != ScriptLogLevel::Error));
        assert!(out_enter.logs.iter().any(|l| l.message == format!("ENTER:{}", hero_id.0)));
        {
            let he = world.hecs_entity(hero_id).unwrap();
            let cc = world.ecs.get::<&CharacterControllerComp>(he).unwrap();
            assert_eq!(cc.runtime.scripted_wish_xz, [1.0, 0.0]);
            assert!(cc.runtime.scripted_jump && cc.runtime.scripted_sprint);
            let na = world.ecs.get::<&NavAgentComp>(he).unwrap();
            assert!(matches!(na.goal, NavGoal::Point { pos } if pos == [4.0, 0.0, 2.0]));
        }

        let out_stay = rt.dispatch_trigger_events(
            &mut world,
            &[TriggerEvent {
                trigger_id: trig_id.0,
                other_id: hero_id.0,
                kind: TriggerEventKind::Stay,
                dt: 1.0 / 60.0,
            }],
            1.0 / 60.0,
            0.12,
            &keys,
            &keys,
        );
        assert!(out_stay.logs.iter().any(|l| l.message == format!("STAY:{}", hero_id.0)));

        let out_exit = rt.dispatch_trigger_events(
            &mut world,
            &[TriggerEvent {
                trigger_id: trig_id.0,
                other_id: hero_id.0,
                kind: TriggerEventKind::Exit,
                dt: 1.0 / 60.0,
            }],
            1.0 / 60.0,
            0.2,
            &keys,
            &keys,
        );
        assert!(out_exit.logs.iter().any(|l| l.message == format!("EXIT:{}", hero_id.0)));
        {
            let he = world.hecs_entity(hero_id).unwrap();
            let tr = world.ecs.get::<&Transform>(he).unwrap();
            assert_eq!(tr.pos, [-2.0, 0.0, 0.0]);
            let na = world.ecs.get::<&NavAgentComp>(he).unwrap();
            assert!(matches!(na.goal, NavGoal::Idle));
        }
    }

    #[test]
    fn luau_probe_custom_destruct_material_info() {
        use engine_destruct::{
            AnchorPolicy, DestructibleVoxelComp, VoxelMaterialDef, VoxelMaterialKind, VoxelPalette,
            VoxelRecipe, VoxelVolume,
        };
        use engine_ecs::components::{ScriptComp, Transform};
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};

        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());

        let mut pal = VoxelPalette::default();
        let mut c4 =
            VoxelMaterialDef::from_rgb_and_kind("C4Block", [245, 200, 30], VoxelMaterialKind::Explosive);
        c4.hardness = 0.75;
        c4.explosive_radius = 4.2;
        c4.meltable = true;
        pal.set(42, c4);

        let mut vol = VoxelVolume::new_empty([4, 4, 4], 0.25, AnchorPolicy::BottomLayer);
        vol.palette = pal.clone();
        vol.set_id(1, 1, 1, 42);
        let probe_pt = vol.voxel_center_local(1, 1, 1);

        let dv = DestructibleVoxelComp::new(VoxelRecipe::from_volume_compressed(&vol), 0.25)
            .with_palette(pal);
        let vox_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "CustomC4".into(),
                transform: Transform::default(),
                ..EntityBlueprint::default()
            }
            .with_comp("destructible_voxel", &dv),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Prober".into(),
                ..EntityBlueprint::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "inline/probe_custom_voxel".into(),
                    enabled: true,
                    params: Default::default(),
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let mut rt = LuauRuntime::new("scripts").expect("rt");
        rt.register_inline_module(
            "inline/probe_custom_voxel",
            &format!(
                r#"
                return {{
                    on_init = function(ctx)
                        local p = {{ {}, {}, {} }}
                        local kind = ctx.destruct.probe_material({}, p)
                        local info = ctx.destruct.probe_material_info({}, p)
                        assert(kind == "Explosive", "expected base_kind Explosive, got " .. tostring(kind))
                        assert(info ~= nil, "expected info table")
                        assert(info.id == 42, "expected slot 42")
                        assert(info.name == "C4Block", "expected C4Block")
                        assert(info.base_kind == "Explosive")
                        assert(info.color[1] == 245 and info.color[2] == 200 and info.color[3] == 30)
                        assert(math.abs(info.hardness - 0.75) < 0.001)
                        assert(math.abs(info.explosive_radius - 4.2) < 0.001)
                        assert(info.meltable == true)
                        ctx.log("PROBE_OK:" .. info.name .. ":" .. tostring(info.id))
                    end
                }}
                "#,
                probe_pt.x, probe_pt.y, probe_pt.z, vox_id.0, vox_id.0
            ),
        );

        let keys = HashSet::new();
        let out = rt.step_tick(&mut world, 1.0 / 60.0, 0.016, &keys, &keys);
        assert!(
            out.logs.iter().any(|l| l.message == "PROBE_OK:C4Block:42"),
            "Expected PROBE_OK log, got: {:?}",
            out.logs
        );
    }

    #[test]
    fn spawn_particle_burst_and_char_move_support_canonical_and_shorthand_signatures() {
        use engine_gameplay::CharacterControllerComp;

        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::default();
        let hero_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "Hero".into(),
                ..EntityBlueprint::default()
            }
            .with_comp("character_controller", &CharacterControllerComp::default())
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "inline/sig_parity".into(),
                    enabled: true,
                    params: Default::default(),
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let mut rt = LuauRuntime::new("scripts").expect("rt");
        rt.register_inline_module(
            "inline/sig_parity",
            r#"
            return {
                on_ready = function(ctx)
                    -- 6-arg canonical + 4-arg shorthand spawn_particle_burst
                    ctx.world.spawn_particle_burst("SixArgPuff", { 1.0, 2.0, 3.0 }, { 255, 180, 90 }, 16, 0.5, 0.25)
                    ctx.world.spawn_particle_burst({ -1.0, 1.0, 0.0 }, { 120, 220, 255 }, 12, 0.20)
                    -- 4-arg Vec2 shorthand char.move
                    ctx.char.move(ctx.owner, { 0.5, -0.25 }, true, false)
                    local st = ctx.char.state(ctx.owner)
                    assert(st ~= nil and type(st.grounded) == "boolean", "ctx.char.state must return CharacterState")
                    ctx.log("SIG_PARITY_OK")
                end
            }
            "#,
        );

        let keys = HashSet::new();
        let out = rt.step_tick(&mut world, 1.0 / 60.0, 0.016, &keys, &keys);
        assert!(
            out.logs.iter().all(|l| l.level != ScriptLogLevel::Error),
            "Unexpected script errors: {:?}",
            out.logs
        );
        assert!(
            out.logs.iter().any(|l| l.message == "SIG_PARITY_OK"),
            "Missing SIG_PARITY_OK log: {:?}",
            out.logs
        );
        assert!(
            out.structure_changed,
            "spawn_particle_burst must spawn particle entities"
        );
        let he = world.hecs_entity(hero_id).unwrap();
        let cc = world.ecs.get::<&CharacterControllerComp>(he).unwrap();
        assert!((cc.runtime.scripted_wish_xz[0] - 0.5).abs() < 1e-4);
        assert!((cc.runtime.scripted_wish_xz[1] + 0.25).abs() < 1e-4);
        assert!(cc.runtime.scripted_jump && !cc.runtime.scripted_sprint);
    }
}
