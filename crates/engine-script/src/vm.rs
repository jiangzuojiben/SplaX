use crate::commands::{ScriptCommand, ScriptLogEntry, ScriptLogLevel, ScriptStepOutput};
use crate::gas_bridge::{FrameBridge, build_script_context};
use crate::reloader::ScriptHotReloader;
use crate::tasks::{
    RunningAbilityTask, TASK_API_BOOTSTRAP_LUAU, TaskWaitCondition, parse_wait_condition,
};
use engine_ecs::components::{
    AbilitySystemComp, Active, CharacterControllerComp, EntityId, NavAgentComp, PixelMaterialComp,
    ScriptComp, ScriptValue, Transform,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::{NavGoal, TriggerEvent, TriggerEventKind};
use engine_gas::{
    AttributeSet, EffectApplyResult, GameplayCueEvent, GameplayEffectDef, GameplayEvent,
    GameplayTag, ModifierMagnitude,
};
use mlua::{Function, Lua, LuaSerdeExt, RegistryKey, Table, Thread, ThreadStatus, Value, VmState};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const DEFAULT_INTERRUPT_LIMIT: u64 = 250_000;
const MAX_CONSOLE_LOGS: usize = 256;
const MAX_COMMAND_FLUSH_DEPTH: usize = 6;

#[derive(Clone, Debug)]
struct ActiveColorFlash {
    saved_color: [u8; 3],
    saved_ramp: u8,
    remaining: f32,
}

/// Sandboxed Luau VM + Unreal GAS Coroutine AbilityTask Runtime + Hot-Reloader.
/// Strictly headless (zero `wgpu`, zero `egui`), reset deterministically on `Edit <-> Play <-> Stop`.
pub struct LuauRuntime {
    lua: Lua,
    pub scripts_root: PathBuf,
    inline_modules: HashMap<String, String>,
    loaded_modules: HashMap<String, RegistryKey>,
    task_factory_key: RegistryKey,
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
            .set_name("@claw_task_bootstrap")
            .eval()
            .map_err(|e| format!("Failed to bootstrap Luau task API: {e}"))?;
        let task_factory_key = lua
            .create_registry_value(task_factory)
            .map_err(|e| e.to_string())?;

        // Bind safe restricted `require()` BEFORE locking Luau sandbox once
        install_safe_require(&lua, &scripts_root)?;

        // Enable Luau native sandbox (read-only globals, safe isolated chunk environments)
        lua.sandbox(true)
            .map_err(|e| format!("Failed to enable Luau sandbox: {e}"))?;

        let reloader = ScriptHotReloader::new(&scripts_root);
        Ok(Self {
            lua,
            scripts_root,
            inline_modules: HashMap::new(),
            loaded_modules: HashMap::new(),
            task_factory_key,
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

    /// Refresh read-only audio telemetry mirrored to Luau `ctx.audio.backend_kind()` / `get_bus_peak_db()`.
    pub fn set_audio_telemetry(
        &mut self,
        backend_label: impl Into<String>,
        bus_peaks_db: HashMap<String, f32>,
    ) {
        self.audio_backend_label = backend_label.into();
        self.audio_bus_peaks_db = bus_peaks_db;
    }

    fn make_frame_bridge(
        &self,
        world: &GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> FrameBridge {
        let mut bridge = FrameBridge::from_world(world, dt, sim_time, keys_pressed, keys_just_pressed);
        bridge.audio_backend_label = self.audio_backend_label.clone();
        bridge.audio_bus_peaks_db = self.audio_bus_peaks_db.clone();
        for (&eid, fl) in &self.active_flashes {
            bridge.colors.insert(eid, (fl.saved_color, fl.saved_ramp));
        }
        bridge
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

    /// Compile-check a Luau source string without executing it (used by `claw script check`).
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
        if let Some(reg) = self.lua.app_data_ref::<RefCell<RequireState>>() {
            let mut st = reg.borrow_mut();
            for (_, key) in st.require_cache.drain() {
                let _ = self.lua.remove_registry_value(key);
            }
            st.loading_stack.clear();
        }
    }

    /// Reset all transient Play-mode runtime state (coroutines, initialized entities, queues, module cache).
    pub fn reset_for_play(&mut self) {
        for task in self.running_tasks.drain(..) {
            let _ = self.lua.remove_registry_value(task.thread_key);
        }
        self.clear_module_caches();
        self.initialized_entities.clear();
        self.pending_events.clear();
        self.pending_cues.clear();
        self.active_flashes.clear();
        self.timed_despawns.clear();
        self.reloader.seed_mtimes();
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

    /// Poll `scripts_root` for modified `.luau` files and hot-reload them automatically.
    pub fn poll_hot_reload(&mut self) -> Vec<String> {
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
        self.logs.push(ScriptLogEntry {
            level,
            source: source.into(),
            message,
        });
        if self.logs.len() > MAX_CONSOLE_LOGS {
            let excess = self.logs.len() - MAX_CONSOLE_LOGS;
            self.logs.drain(0..excess);
        }
    }

    fn resolve_module_source(&self, norm_name: &str) -> Result<String, String> {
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

    fn load_module_table(&mut self, module_name: &str) -> Result<Table, String> {
        let norm = normalize_module_name(module_name)?;
        if let Some(key) = self.loaded_modules.get(&norm) {
            return self
                .lua
                .registry_value::<Table>(key)
                .map_err(|e| format!("Cached module '{norm}' error: {e}"));
        }
        let source = self.resolve_module_source(&norm)?;
        self.reset_interrupt_budget();
        let val: Value = self
            .lua
            .load(&source)
            .set_name(format!("@{norm}"))
            .eval()
            .map_err(|e| format!("Failed to load Luau module '{norm}': {e}"))?;
        let Value::Table(tbl) = val else {
            return Err(format!("Luau module '{norm}' must return a table"));
        };
        let key = self
            .lua
            .create_registry_value(tbl.clone())
            .map_err(|e| e.to_string())?;
        self.loaded_modules.insert(norm, key);
        Ok(tbl)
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

        // 0. Poll disk hot-reloader & advance timed VFX despawns / material hit flashes
        let _ = self.poll_hot_reload();
        self.tick_vfx_timers(world, dt, &mut out);

        // 1. Ensure runtime init on all active AbilitySystemComp entities & tick their GEs/timers
        let entity_ids: Vec<EntityId> = world.entity_ids().to_vec();
        let mut newly_cancelled: Vec<(EntityId, u64)> = Vec::new();
        for &id in &entity_ids {
            if !world.is_effective_active(id) {
                continue;
            }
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

        // 2. Input-key triggered GameplayAbilities (`AbilityDef.input_key`)
        if !keys_just_pressed.is_empty() {
            let mut to_activate: Vec<(EntityId, String)> = Vec::new();
            for &id in &entity_ids {
                if !world.is_effective_active(id) {
                    continue;
                }
                let Some(e) = world.hecs_entity(id) else {
                    continue;
                };
                if let Ok(asc) = world.ecs.get::<&AbilitySystemComp>(e) {
                    for spec in &asc.granted_abilities {
                        if let Some(ref key) = spec.def.input_key {
                            if keys_just_pressed.contains(&key.to_ascii_lowercase()) {
                                to_activate.push((id, spec.def.id.clone()));
                            }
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

        // 3. Init any newly active `ScriptComp` entities (`on_init`)
        for &id in &entity_ids {
            self.ensure_script_initialized(
                world,
                id,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                &mut out,
            );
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

        // 6. Tick all active `ScriptComp` entities (`on_tick(ctx, dt)`), ensuring mid-tick spawned entities run `on_init` first!
        let current_ids: Vec<EntityId> = world.entity_ids().to_vec();
        for &id in &current_ids {
            if !world.is_effective_active(id) {
                continue;
            }
            self.ensure_script_initialized(
                world,
                id,
                dt,
                sim_time,
                keys_pressed,
                keys_just_pressed,
                &mut out,
            );
            let Some(e) = world.hecs_entity(id) else {
                continue;
            };
            let sc_opt = world.ecs.get::<&ScriptComp>(e).ok().map(|s| (*s).clone());
            if let Some(sc) = sc_opt {
                if sc.enabled && !sc.script_path.trim().is_empty() {
                    let cmds = self.invoke_script_hook(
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

        // 7. Dispatch queued `GameplayCueEvent`s to registered Luau Cue handler modules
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
                let cmds = self.invoke_script_hook(
                    world,
                    id,
                    &sc.script_path,
                    "on_init",
                    &sc.params,
                    dt,
                    sim_time,
                    keys_pressed,
                    keys_just_pressed,
                    None,
                    out,
                );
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

        let bridge = self.make_frame_bridge(world, dt, sim_time, keys_pressed, keys_just_pressed);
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
            let bridge = self.make_frame_bridge(world, dt, sim_time, keys_pressed, keys_just_pressed);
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
        if let Ok(tbl) = self.load_module_table(module_path) {
            if let Ok(on_end) = tbl.get::<Function>("on_end") {
                let bridge =
                    self.make_frame_bridge(world, dt, sim_time, keys_pressed, keys_just_pressed);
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
        let tbl = match self.load_module_table(module_path) {
            Ok(t) => t,
            Err(err) => {
                self.push_log(ScriptLogLevel::Error, module_path, err.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: module_path.to_string(),
                    message: err,
                });
                return Vec::new();
            }
        };
        let Ok(func) = tbl.get::<Function>(hook_name) else {
            return Vec::new();
        };

        let bridge = self.make_frame_bridge(world, dt, sim_time, keys_pressed, keys_just_pressed);
        self.lua.set_app_data(RefCell::new(bridge));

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
            } else {
                func.call::<()>(ctx)?;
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
        let Ok(tbl) = self.load_module_table(module_path) else {
            return Vec::new();
        };
        let Ok(func) = tbl.get::<Function>("on_cue") else {
            return Vec::new();
        };

        let bridge = self.make_frame_bridge(world, dt, sim_time, keys_pressed, keys_just_pressed);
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
        let tbl = match self.load_module_table(module_path) {
            Ok(t) => t,
            Err(err) => {
                self.push_log(ScriptLogLevel::Error, module_path, err.clone());
                out.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Error,
                    source: module_path.to_string(),
                    message: err,
                });
                return Vec::new();
            }
        };
        let Ok(func) = tbl.get::<Function>(hook_name) else {
            return Vec::new();
        };

        let bridge = self.make_frame_bridge(world, dt, sim_time, keys_pressed, keys_just_pressed);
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
                ScriptCommand::SpawnBlueprint { blueprint, ttl } => {
                    let spawned = world.spawn_blueprint(blueprint);
                    if let Some(sec) = ttl {
                        if sec.is_finite() && sec > 0.0 {
                            self.timed_despawns.push((spawned, sec));
                        }
                    }
                    out.structure_changed = true;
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
                    self.active_flashes.remove(&entity);
                    self.timed_despawns.retain(|(id, _)| *id != entity);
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
                        if let Ok(mut ap) = world.ecs.get::<&mut engine_ecs::components::AnimPlayerComp>(e) {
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
                        if let Ok(mut ap) = world.ecs.get::<&mut engine_ecs::components::AnimPlayerComp>(e) {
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
                        if let Ok(mut ap) = world.ecs.get::<&mut engine_ecs::components::AnimPlayerComp>(e) {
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
                        if let Ok(mut ap) = world.ecs.get::<&mut engine_ecs::components::AnimPlayerComp>(e) {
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
                        if let Ok(mut sk) = world.ecs.get::<&mut engine_ecs::components::SkeletonComp>(e) {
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
                            }
                        }
                    }
                }
                ScriptCommand::AnimSetQuantizeFps { entity, fps } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut ap) = world.ecs.get::<&mut engine_ecs::components::AnimPlayerComp>(e) {
                            ap.quantize_fps = fps;
                        }
                    }
                }
                ScriptCommand::AnimSquashStretch {
                    entity,
                    scale_y,
                    duration,
                } => {
                    if let Some(e) = world.hecs_entity(entity) {
                        if let Ok(mut ap) = world.ecs.get::<&mut engine_ecs::components::AnimPlayerComp>(e) {
                            ap.trigger_squash_stretch(scale_y, duration);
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
                                    .get::<&mut engine_ecs::components::EnvironmentFieldComp>(e)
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
                ScriptCommand::AudioPostEvent { event, entity, pos } => {
                    out.audio_actions.push(crate::commands::ScriptAudioAction::PostEvent {
                        event,
                        entity,
                        pos,
                    });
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
            }
        }
        if transform_dirty {
            world.rebuild_children_and_transforms();
        }
    }

    fn take_bridge_outputs(&self) -> (Vec<ScriptCommand>, Vec<ScriptLogEntry>) {
        self.lua
            .remove_app_data::<RefCell<FrameBridge>>()
            .map(|rc| {
                let br = rc.into_inner();
                (br.commands, br.logs)
            })
            .unwrap_or_default()
    }

    fn record_logs(&mut self, logs: &[ScriptLogEntry], out: &mut ScriptStepOutput) {
        for l in logs {
            self.push_log(l.level, l.source.clone(), l.message.clone());
            out.logs.push(l.clone());
        }
    }
}

#[derive(Default)]
struct RequireState {
    inline_modules: HashMap<String, String>,
    require_cache: HashMap<String, RegistryKey>,
    loading_stack: Vec<String>,
}

/// Bind restricted `require(module_name)` BEFORE locking the Luau sandbox, with cycle detection,
/// per-runtime require caching (invalidated cleanly on hot-reload), and canonical path containment.
fn install_safe_require(lua: &Lua, scripts_root: &Path) -> Result<(), String> {
    let root = scripts_root.to_path_buf();
    lua.set_app_data(RefCell::new(RequireState::default()));

    let req_fn = lua
        .create_function(move |lua, mod_name: String| -> mlua::Result<Value> {
            let norm = normalize_module_name(&mod_name).map_err(mlua::Error::runtime)?;

            // Check cache & circular require guard
            {
                let Some(reg) = lua.app_data_ref::<RefCell<RequireState>>() else {
                    return Err(mlua::Error::runtime("Require registry unavailable"));
                };
                let mut st = reg.borrow_mut();
                if let Some(key) = st.require_cache.get(&norm) {
                    return lua.registry_value::<Value>(key);
                }
                if st.loading_stack.iter().any(|m| m == &norm) {
                    return Err(mlua::Error::runtime(format!(
                        "Circular require detected involving '{norm}'"
                    )));
                }
                st.loading_stack.push(norm.clone());
            }

            // Resolve disk file first, then inline registry
            let source_res = if let Some(src) = read_script_file(&root, &norm) {
                Ok(src)
            } else if let Some(reg) = lua.app_data_ref::<RefCell<RequireState>>() {
                reg.borrow()
                    .inline_modules
                    .get(&norm)
                    .cloned()
                    .ok_or_else(|| {
                        mlua::Error::runtime(format!("Luau module '{norm}' not found"))
                    })
            } else {
                Err(mlua::Error::runtime(format!(
                    "Luau module '{norm}' not found"
                )))
            };

            let eval_res = source_res
                .and_then(|src| lua.load(&src).set_name(format!("@{norm}")).eval::<Value>());

            // Always pop loading_stack (even on error!) and cache on success
            if let Some(reg) = lua.app_data_ref::<RefCell<RequireState>>() {
                let mut st = reg.borrow_mut();
                st.loading_stack.pop();
                if let Ok(ref val) = eval_res {
                    if let Ok(key) = lua.create_registry_value(val.clone()) {
                        st.require_cache.insert(norm, key);
                    }
                }
            }
            eval_res
        })
        .map_err(|e| e.to_string())?;

    lua.globals()
        .set("require", req_fn)
        .map_err(|e| e.to_string())
}

/// Normalize & validate a Luau module name, rejecting null bytes, path traversal (`..`),
/// absolute paths, or Windows drive prefixes, with case-insensitive `.luau`/`.lua` stripping.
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

fn read_script_file(root: &Path, norm_name: &str) -> Option<String> {
    let canon_root = std::fs::canonicalize(root).ok()?;
    for ext in ["luau", "lua"] {
        let candidate = root.join(format!("{norm_name}.{ext}"));
        if candidate.is_file() {
            let canon_file = std::fs::canonicalize(&candidate).ok()?;
            if canon_file.starts_with(&canon_root) {
                return std::fs::read_to_string(&canon_file).ok();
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
    use engine_ecs::components::{GlobalTransform, TerrainComp};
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

        world.spawn_blueprint(EntityBlueprint {
            name: "Valley".into(),
            terrain: Some(tc),
            ..Default::default()
        });
        world.spawn_blueprint(EntityBlueprint {
            name: "CraterAgent".into(),
            script: Some(ScriptComp {
                script_path: "inline/terrain_test".into(),
                enabled: true,
                params: BTreeMap::new(),
            }),
            ..Default::default()
        });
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

        world.spawn_blueprint(EntityBlueprint {
            name: "Flat".into(),
            terrain: Some(tc),
            ..Default::default()
        });
        world.spawn_blueprint(EntityBlueprint {
            name: "CraterMaker".into(),
            script: Some(ScriptComp {
                script_path: "inline/crater_maker".into(),
                enabled: true,
                params: BTreeMap::new(),
            }),
            ..Default::default()
        });
        world.spawn_blueprint(EntityBlueprint {
            name: "Observer".into(),
            script: Some(ScriptComp {
                script_path: "inline/crater_observer".into(),
                enabled: true,
                params: BTreeMap::new(),
            }),
            ..Default::default()
        });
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
        use engine_ecs::components::{PcgWorldComp, ScriptComp, Transform};
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_pcg::PcgWorldRecipe;

        let mut world = GameWorld::new(SceneMeta::default());
        world.spawn_blueprint(EntityBlueprint {
            name: "PcgRoot".into(),
            pcg_world: Some(PcgWorldComp {
                recipe: PcgWorldRecipe::living_valley_default(),
                ..PcgWorldComp::default()
            }),
            ..EntityBlueprint::default()
        });
        world.spawn_blueprint(EntityBlueprint {
            name: "ChemField".into(),
            environment_field: Some(EnvironmentFieldComp::new(EnvironmentFieldConfig {
                grid_x: 16,
                grid_z: 16,
                cell_size: 1.0,
                ..Default::default()
            })),
            ..EntityBlueprint::default()
        });
        let tower_id = world.spawn_blueprint(EntityBlueprint {
            name: "Watchtower".into(),
            transform: Transform::default(),
            destructible_voxel: Some(DestructibleVoxelComp::new(
                VoxelRecipe::Watchtower {
                    width: 8,
                    height: 12,
                    depth: 8,
                },
                0.25,
            )),
            ..EntityBlueprint::default()
        });
        world.spawn_blueprint(EntityBlueprint {
            name: "Caster".into(),
            script: Some(ScriptComp {
                script_path: "inline/living_world_caster".into(),
                enabled: true,
                params: Default::default(),
            }),
            ..EntityBlueprint::default()
        });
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
        use engine_ecs::components::{
            CharacterControllerComp, NavAgentComp, ScriptComp, Transform, TriggerVolumeComp,
        };
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_gameplay::{NavGoal, TriggerEvent, TriggerEventKind};

        let mut world = GameWorld::new(SceneMeta::default());
        let hero_id = world.spawn_blueprint(EntityBlueprint {
            name: "Hero".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            character_controller: Some(CharacterControllerComp::default()),
            nav_agent: Some(NavAgentComp::default()),
            ..EntityBlueprint::default()
        });
        let trig_id = world.spawn_blueprint(EntityBlueprint {
            name: "Zone".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            trigger_volume: Some(TriggerVolumeComp::default()),
            script: Some(ScriptComp {
                script_path: "inline/trig_zone".into(),
                enabled: true,
                params: Default::default(),
            }),
            ..EntityBlueprint::default()
        });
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
}
