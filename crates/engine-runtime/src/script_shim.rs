//! Compile-time Scripting Facade (`feature = "scripting"` vs pure script-free engine builds).
//!
//! - With `feature = "scripting"` (default / `mlua-native` / `web-luau-sidecar`):
//!   zero-cost re-export of `engine_script::*`.
//! - With `--no-default-features` (zero `engine-script`, zero `mlua` in the Cargo graph!):
//!   ultra-lightweight no-op facade keeping `EngineHost` and all native Rust systems 100% functional
//!   without pulling in any scripting VM or script crate.

#[cfg(feature = "scripting")]
pub use engine_script::*;

#[cfg(not(feature = "scripting"))]
mod null_backend {
    use engine_chemistry::ElementKind;
    use engine_ecs::components::EntityId;
    use engine_ecs::world::GameWorld;
    use engine_gameplay::TriggerEvent;
    use engine_gas::{
        EffectApplyResult, GameplayCueEvent, GameplayEffectDef, GameplayEvent, GameplayTag,
    };
    use engine_terrain::TrailChannel;
    use engine_vfs::{InputActionMap, Vfs};
    use serde::{Deserialize, Serialize};
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::path::PathBuf;
    use std::sync::Arc;

    #[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ScriptLogLevel {
        Info,
        Warn,
        Error,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct ScriptLogEntry {
        pub level: ScriptLogLevel,
        pub source: String,
        pub message: String,
    }

    #[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ScriptBackendKind {
        Null,
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    pub struct EnhancedInputSnapshot;

    impl EnhancedInputSnapshot {
        pub fn from_engine(_eng: &engine_input::EnhancedInputEngine) -> Self {
            Self
        }
    }

    pub const MAX_SPRING_ARM_PROBES_PER_FRAME: u32 = 16;

    pub trait SpringArmProbeProvider: Send + Sync {
        fn try_consume_frame_quota(&self) -> Option<bool> {
            None
        }

        fn probe_spring_arm(
            &self,
            origin: [f32; 3],
            dir: [f32; 3],
            max_dist: f32,
            probe_radius: f32,
            collision_mask: u32,
            ignore_entities: &[u64],
        ) -> Option<f32>;
    }

    #[derive(Clone, Debug, Default)]
    pub struct ScriptRuntimeSnapshot {
        pub keys_just_released: HashSet<String>,
        pub mouse_pos: [f32; 2],
        pub mouse_delta: [f32; 2],
        pub mouse_wheel: f32,
        pub mouse_pressed: [bool; 3],
        pub mouse_just_pressed: [bool; 3],
        pub cursor_locked: bool,
        pub cursor_capture_clicked: bool,
        pub input_actions: InputActionMap,
        pub enhanced_input: EnhancedInputSnapshot,
        pub cvar_snapshot: HashMap<String, String>,
        pub profiler_stats: engine_debug::ProfilerStats,
        pub camera_eye: [f32; 3],
        pub camera_target: [f32; 3],
        pub camera_fov_deg: f32,
        pub camera_forward_xz: [f32; 2],
        pub camera_right_xz: [f32; 2],
        pub viewport_size: [u32; 2],
        pub clicked_ui_nodes: Vec<String>,
        pub current_scene_uri: String,
        pub contact_matrix_version: u64,
    }

    #[derive(Clone, Debug)]
    pub enum ScriptCameraAction {
        SetPose { entity: Option<EntityId>, pos: [f32; 3], rot_deg: Option<[f32; 3]> },
        LookAt { entity: Option<EntityId>, target: [f32; 3] },
        SetFov { entity: Option<EntityId>, fov_deg: f32 },
        SetActive { entity: EntityId },
        Shake { amplitude: f32, duration: f32, frequency: f32 },
        SetVirtualPriority { entity: EntityId, priority: i32 },
        BlendTo { entity: EntityId, duration: f32, easing: String },
        AddTrauma { amount: f32 },
        SetDolly { entity: EntityId, path_t: f32 },
        SetVirtualPose {
            entity: EntityId,
            eye: [f32; 3],
            target: [f32; 3],
            fov_y_deg: Option<f32>,
            roll_deg: Option<f32>,
        },
        SetMoveBasisYaw {
            yaw_deg: Option<f32>,
        },
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    pub struct SpatialCastFilter {
        #[serde(default)]
        pub ignore_entities: Vec<EntityId>,
        #[serde(default)]
        pub ignore_subtrees: Vec<EntityId>,
        #[serde(default)]
        pub ignore_tags: Vec<String>,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct SpatialCastHit {
        pub entity: Option<EntityId>,
        pub pos: [f32; 3],
        pub normal: [f32; 3],
        pub distance: f32,
    }

    pub trait SpatialQueryProvider: Send + Sync {
        fn raycast(
            &self,
            origin: [f32; 3],
            dir: [f32; 3],
            max_dist: f32,
            filter: &SpatialCastFilter,
        ) -> Option<SpatialCastHit>;

        fn sphere_cast(
            &self,
            origin: [f32; 3],
            dir: [f32; 3],
            max_dist: f32,
            radius: f32,
            filter: &SpatialCastFilter,
        ) -> Option<SpatialCastHit>;
    }

    pub type SpatialQueryFactory =
        Arc<dyn Fn(&GameWorld) -> Arc<dyn SpatialQueryProvider> + Send + Sync>;

    #[derive(Clone, Debug)]
    pub enum ScriptSequenceAction {
        Play { entity: EntityId },
        Pause { entity: EntityId },
        Stop { entity: EntityId },
        Seek { entity: EntityId, time: f32 },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptSceneAction {
        Load { uri: String },
        Reload,
    }

    #[derive(Clone, Debug)]
    pub struct ScriptPaintAction {
        pub entity: EntityId,
        pub world_pos: [f32; 3],
        pub radius: f32,
        pub color: [u8; 3],
        pub roughness: Option<f32>,
        pub metallic: Option<f32>,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct ScriptBusEvent {
        pub topic: String,
        pub payload: serde_json::Value,
    }

    #[derive(Clone, Debug)]
    pub enum ScriptWindAction {
        SetGlobal { direction: [f32; 3], speed: f32 },
        SetGuidingTarget { target: Option<[f32; 3]>, weight: f32 },
        AddImpulse { pos: [f32; 3], dir: [f32; 3], strength: f32, radius: f32, ttl: f32 },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptWaterAction {
        InjectWave { x: f32, z: f32, radius: f32, amplitude: f32, dir_xz: Option<[f32; 2]> },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptVfxAction {
        Spawn { recipe: String, pos: [f32; 3], normal: [f32; 3], scale: f32 },
        Stop { handle: u64 },
        SetRibbonEmitting { entity: EntityId, emitting: bool },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptContactAction {
        Emit {
            event: engine_contact::ContactEvent,
            chain_depth: u8,
        },
        MountMatrixUri {
            layer: String,
            uri: String,
            priority: i32,
        },
        MountMatrixAsset {
            layer: String,
            asset: engine_contact::ContactMatrixAsset,
            priority: i32,
        },
        UnmountMatrix {
            layer: String,
        },
        SetRule {
            layer: String,
            rule: engine_contact::ContactRule,
            priority: i32,
        },
        SetSurfaceParent {
            layer: String,
            child: String,
            parent: String,
            priority: i32,
        },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptDebugAction {
        Draw {
            primitive: engine_debug::DebugPrimitive,
            color: [u8; 4],
            category: engine_debug::DebugDrawCategory,
            duration_sec: f32,
            thickness: f32,
        },
        ClearDraw,
        CVarSet { name: String, value: String },
        ConsoleExec { line: String },
        ProfileScope { name: String, duration_us: u64 },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptInputAction {
        AddContext { player_index: u8, context: String, priority: i32 },
        RemoveContext { player_index: u8, context: String },
        ClearContexts { player_index: u8 },
        ConsumeBuffered { player_index: u8, action: String },
        BeginRebind { player_index: u8, context: String, action: String, mapping_index: usize, timeout_sec: f32 },
        CancelRebind,
        SaveOverrides { player_index: u8 },
        ResetOverrides { player_index: u8 },
        PlayRumble { player_index: u8, low_freq: f32, high_freq: f32, duration_sec: f32 },
        StopRumble { player_index: u8 },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptAudioAction {
        PostEvent { event: String, entity: Option<EntityId>, pos: Option<[f32; 3]>, assigned_playing_id: u32 },
        PlayFile { path: String, entity: Option<EntityId>, pos: Option<[f32; 3]>, volume: f32, looping: bool, assigned_playing_id: u32 },
        StopPlaying { playing_id: u32, transition_ms: i32 },
        StopEntity { entity: EntityId },
        StopAll,
        SetRtpc { name: String, value: f32, entity: Option<EntityId> },
        SetSwitch { group: String, state: String, entity: EntityId },
        SetState { group: String, state: String },
        PostTrigger { trigger: String, entity: Option<EntityId> },
        LoadBank { bank: String },
        SetBus { bus: String, volume_db: Option<f32>, mute: Option<bool>, solo: Option<bool>, bypass_fx: Option<bool> },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptRenderExtCmd {
        LoadGraph { uri: String },
        SetGraphEnabled { name: String, enabled: bool },
        SetParamFloats { graph: String, buffer: String, values: Vec<f32> },
        ApplyLightingPreset { uri_or_json: String },
        SetLodBias { bias: f32 },
        SetForcedLod { level: Option<u8> },
        SetHlodEnabled { enabled: bool },
    }

    #[derive(Clone, Debug)]
    pub enum ScriptTextureCmd {
        Create { name: String, width: u32, height: u32, format: String },
        UploadRgba8 { name: String, width: u32, height: u32, srgb: bool, bytes: Vec<u8> },
        DrawTextGrid { name: String, cols: u32, rows: u32, text: String, fg: [u8; 4], bg: [u8; 4] },
    }

    #[derive(Clone, Debug)]
    pub struct DynamicSplatPointDto {
        pub pos: [f32; 3],
        pub scale: [f32; 3],
        pub rot: Option<[f32; 4]>,
        pub color: [u8; 3],
        pub opacity: f32,
        pub normal: [f32; 3],
        pub footprint: Option<u32>,
        pub outline_group_id: Option<u32>,
        pub ramp_id: Option<u32>,
        pub mat_slot: Option<u16>,
    }

    #[derive(Clone, Debug)]
    pub struct ScriptSplatPatchCmd {
        pub entity: EntityId,
        pub offset: u32,
        pub splats: Vec<DynamicSplatPointDto>,
    }

    #[derive(Clone, Debug)]
    pub struct ScriptSplatActiveCountCmd {
        pub entity: EntityId,
        pub count: u32,
    }

    #[derive(Clone, Debug, Default)]
    pub struct ScriptStepOutput {
        pub impulses: Vec<([f32; 3], [f32; 3], f32)>,
        pub fluid_impulses: Vec<([f32; 3], [f32; 3], f32, f32)>,
        pub cues: Vec<GameplayCueEvent>,
        pub dirty_instances: Vec<EntityId>,
        pub structure_changed: bool,
        pub terrain_craters: Vec<([f32; 2], f32, f32)>,
        pub terrain_trails: Vec<([f32; 2], TrailChannel, f32, f32)>,
        pub chem_injects: Vec<([f32; 2], f32, ElementKind, f32)>,
        pub destruct_blasts: Vec<(Option<EntityId>, [f32; 3], f32, f32)>,
        pub paint_actions: Vec<ScriptPaintAction>,
        pub audio_actions: Vec<ScriptAudioAction>,
        pub input_actions: Vec<ScriptInputAction>,
        pub debug_actions: Vec<ScriptDebugAction>,
        pub vfx_actions: Vec<ScriptVfxAction>,
        pub contact_actions: Vec<ScriptContactAction>,
        pub wind_actions: Vec<ScriptWindAction>,
        pub water_actions: Vec<ScriptWaterAction>,
        pub camera_actions: Vec<ScriptCameraAction>,
        pub sequence_actions: Vec<ScriptSequenceAction>,
        pub scene_actions: Vec<ScriptSceneAction>,
        pub bus_events: Vec<ScriptBusEvent>,
        pub cursor_locked: Option<bool>,
        pub cursor_relock_on_next_click: Option<bool>,
        pub ui_changed: bool,
        pub volumes_changed: bool,
        pub render_cmds: Vec<ScriptRenderExtCmd>,
        pub texture_cmds: Vec<ScriptTextureCmd>,
        pub splat_patches: Vec<ScriptSplatPatchCmd>,
        pub splat_active_counts: Vec<ScriptSplatActiveCountCmd>,
        pub logs: Vec<ScriptLogEntry>,
    }

    impl ScriptStepOutput {
        pub fn extend_from(&mut self, other: ScriptStepOutput) {
            self.impulses.extend(other.impulses);
            self.fluid_impulses.extend(other.fluid_impulses);
            self.cues.extend(other.cues);
            self.dirty_instances.extend(other.dirty_instances);
            self.structure_changed |= other.structure_changed;
            self.terrain_craters.extend(other.terrain_craters);
            self.terrain_trails.extend(other.terrain_trails);
            self.chem_injects.extend(other.chem_injects);
            self.destruct_blasts.extend(other.destruct_blasts);
            self.paint_actions.extend(other.paint_actions);
            self.audio_actions.extend(other.audio_actions);
            self.input_actions.extend(other.input_actions);
            self.debug_actions.extend(other.debug_actions);
            self.vfx_actions.extend(other.vfx_actions);
            self.contact_actions.extend(other.contact_actions);
            self.wind_actions.extend(other.wind_actions);
            self.water_actions.extend(other.water_actions);
            self.camera_actions.extend(other.camera_actions);
            self.sequence_actions.extend(other.sequence_actions);
            self.scene_actions.extend(other.scene_actions);
            self.bus_events.extend(other.bus_events);
            if other.cursor_locked.is_some() {
                self.cursor_locked = other.cursor_locked;
            }
            if other.cursor_relock_on_next_click.is_some() {
                self.cursor_relock_on_next_click = other.cursor_relock_on_next_click;
            }
            self.ui_changed |= other.ui_changed;
            self.volumes_changed |= other.volumes_changed;
            self.render_cmds.extend(other.render_cmds);
            self.texture_cmds.extend(other.texture_cmds);
            self.splat_patches.extend(other.splat_patches);
            self.splat_active_counts.extend(other.splat_active_counts);
            self.logs.extend(other.logs);
        }
    }

    /// Zero-dependency null scripting host compiled when `feature = "scripting"` is disabled.
    pub struct LuauRuntime {
        pub scripts_root: PathBuf,
        pub logs: Vec<ScriptLogEntry>,
        autoload_modules: Vec<String>,
    }

    impl LuauRuntime {
        pub fn new(scripts_root: impl Into<PathBuf>) -> Result<Self, String> {
            Ok(Self {
                scripts_root: scripts_root.into(),
                logs: Vec::new(),
                autoload_modules: Vec::new(),
            })
        }
        pub fn backend_kind(&self) -> ScriptBackendKind { ScriptBackendKind::Null }
        pub fn set_scripts_root(&mut self, new_root: PathBuf) { self.scripts_root = new_root; }
        pub fn set_vfs(&mut self, _vfs: Option<Arc<dyn Vfs>>, _scripts_dir_rel: impl Into<String>) {}
        pub fn set_hot_reload_enabled(&mut self, _enabled: bool) {}
        pub fn set_memory_limit_bytes(&self, _bytes: usize) {}
        pub fn set_rng_seed(&mut self, _seed: u64) {}
        pub fn clear_inline_modules(&mut self) {}
        pub fn clear_cue_handler_modules(&mut self) {}
        pub fn set_runtime_snapshot(&mut self, _snapshot: ScriptRuntimeSnapshot) {}
        pub fn set_contact_registry(&mut self, _reg: Option<Arc<engine_contact::ContactMatrixRegistry>>) {}
        pub fn set_spring_arm_probe_provider(
            &mut self,
            _provider: Option<Arc<dyn SpringArmProbeProvider>>,
        ) {
        }
        pub fn clear_spring_arm_probe_provider(&mut self) {}
        pub fn set_autoload_modules(&mut self, modules: &[String]) { self.autoload_modules = modules.to_vec(); }
        pub fn autoload_modules(&self) -> &[String] { &self.autoload_modules }
        pub fn set_audio_telemetry(&mut self, _backend_label: impl Into<String>, _bus_peaks_db: HashMap<String, f32>) {}
        pub fn set_spatial_query_factory(&mut self, _factory: Option<SpatialQueryFactory>) {}
        pub fn set_interrupt_limit(&self, _limit: u64) {}
        pub fn register_inline_module(&mut self, _module_name: impl Into<String>, _source: impl Into<String>) {}
        pub fn register_cue_handler_module(&mut self, _module_name: impl Into<String>) {}
        pub fn check_syntax(&self, _source: &str, _chunk_name: &str) -> Result<(), String> {
            Err("Scripting feature is disabled in this engine build".into())
        }
        pub fn reset_for_play(&mut self) {}
        pub fn reset_for_play_with_seed(&mut self, _seed: u64) {}
        pub fn reset_for_scene_transition(&mut self) {}
        pub fn reload_all(&mut self) -> Result<usize, String> { Ok(0) }
        pub fn reload_module(&mut self, _module_name: &str) -> Result<(), String> { Ok(()) }
        pub fn poll_hot_reload(&mut self) -> Vec<String> { Vec::new() }
        pub fn poll_hot_reload_now(&mut self) -> Vec<String> { Vec::new() }
        pub fn running_task_count(&self) -> usize { 0 }
        pub fn send_gameplay_event(&mut self, _event: GameplayEvent) {}
        pub fn logs(&self) -> &[ScriptLogEntry] { &self.logs }
        pub fn push_log(&mut self, level: ScriptLogLevel, source: impl Into<String>, message: String) {
            self.logs.push(ScriptLogEntry { level, source: source.into(), message });
        }
        pub fn step_tick(
            &mut self,
            _world: &mut GameWorld,
            _dt: f32,
            _sim_time: f32,
            _keys_pressed: &HashSet<String>,
            _keys_just_pressed: &HashSet<String>,
        ) -> ScriptStepOutput {
            ScriptStepOutput::default()
        }
        pub fn step_frame(
            &mut self,
            _world: &mut GameWorld,
            _dt: f32,
            _sim_time: f32,
            _keys_pressed: &HashSet<String>,
            _keys_just_pressed: &HashSet<String>,
        ) -> ScriptStepOutput {
            ScriptStepOutput::default()
        }
        pub fn step_late_frame(
            &mut self,
            _world: &mut GameWorld,
            _dt: f32,
            _sim_time: f32,
            _keys_pressed: &HashSet<String>,
            _keys_just_pressed: &HashSet<String>,
        ) -> ScriptStepOutput {
            ScriptStepOutput::default()
        }
        pub fn dispatch_gameplay_cue(
            &mut self,
            _world: &mut GameWorld,
            _cue: GameplayCueEvent,
            _sim_time: f32,
        ) -> ScriptStepOutput {
            ScriptStepOutput::default()
        }
        pub fn dispatch_trigger_events(
            &mut self,
            _world: &mut GameWorld,
            _events: &[TriggerEvent],
            _dt: f32,
            _sim_time: f32,
            _keys_pressed: &HashSet<String>,
            _keys_just_pressed: &HashSet<String>,
        ) -> ScriptStepOutput {
            ScriptStepOutput::default()
        }
        pub fn notify_play_stop(&mut self, _world: &mut GameWorld, _sim_time: f32) -> ScriptStepOutput {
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
            _world: &mut GameWorld,
            _scene_uri: &str,
            _sim_time: f32,
        ) -> ScriptStepOutput {
            ScriptStepOutput::default()
        }
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_bus_event(
            &mut self,
            _world: &mut GameWorld,
            _topic: &str,
            _payload: &serde_json::Value,
            _dt: f32,
            _sim_time: f32,
            _keys_pressed: &HashSet<String>,
            _keys_just_pressed: &HashSet<String>,
            _out: &mut ScriptStepOutput,
            _depth: usize,
        ) {}
        pub fn try_activate_ability(
            &mut self,
            world: &mut GameWorld,
            owner: EntityId,
            ability_id: &str,
            target: Option<EntityId>,
            _sim_time: f32,
        ) -> Result<(u64, ScriptStepOutput), String> {
            let oe = world
                .hecs_entity(owner)
                .ok_or_else(|| format!("Owner entity #{} not found", owner.0))?;
            let mut asc = world
                .ecs
                .get::<&mut engine_gas::AbilitySystemComp>(oe)
                .map_err(|_| format!("Owner entity #{} has no AbilitySystemComp", owner.0))?;
            let (handle, _) = asc.begin_ability_activation(ability_id, target.map(|t| t.0))?;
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
            Err("Scripting feature is disabled in this engine build".into())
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
            Err("Scripting feature is disabled in this engine build".into())
        }
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct PtcLimits {
        pub memory_limit_bytes: usize,
        pub instruction_budget: usize,
        pub max_spawns: usize,
    }

    impl Default for PtcLimits {
        fn default() -> Self {
            Self {
                memory_limit_bytes: 16 * 1024 * 1024,
                instruction_budget: 500_000,
                max_spawns: 256,
            }
        }
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    pub struct PtcRunOutput {
        pub return_value: serde_json::Value,
        pub logs: Vec<String>,
        pub ops_executed: usize,
        pub spawned_ids: Vec<u64>,
        pub patched_ids: Vec<u64>,
        pub deleted_ids: Vec<u64>,
        pub instructions_used: usize,
    }

    #[allow(dead_code)]
    pub trait AuthoringPtcHost {
        fn state_graph(&mut self) -> Result<serde_json::Value, String>;
        fn entities(&mut self, tag: Option<String>) -> Result<serde_json::Value, String>;
        fn get_entity(&mut self, id_or_name: serde_json::Value) -> Result<serde_json::Value, String>;
        fn describe(&mut self, kind: String, name: String) -> Result<serde_json::Value, String>;
        fn verify(&mut self, checks: Option<String>) -> Result<serde_json::Value, String>;
        fn spawn(&mut self, blueprint: serde_json::Value) -> Result<u64, String>;
        fn patch(&mut self, id: u64, patch: serde_json::Value, merge_components: bool) -> Result<serde_json::Value, String>;
        fn delete(&mut self, id: u64) -> Result<bool, String>;
        fn layout_solve(&mut self, constraints: serde_json::Value, iterations: Option<usize>) -> Result<serde_json::Value, String>;
        fn set_camera(&mut self, patch: serde_json::Value) -> Result<bool, String>;
        fn set_render_settings(&mut self, patch: serde_json::Value) -> Result<bool, String>;
    }

    pub fn run_authoring_ptc(
        _script: &str,
        _host: &mut dyn AuthoringPtcHost,
        _limits: PtcLimits,
    ) -> Result<PtcRunOutput, String> {
        let diag = engine_ecs::validation::AgentDiagnostic::new(
            "PTC_UNAVAILABLE",
            "splax_ptc_luau",
            "Sandboxed Luau Authoring PTC is disabled in zero-scripting builds.",
            Vec::new(),
            "Enable feature `scripting` (`mlua-native`) or use `splax_exec_batch`.",
        );
        Err(diag.to_tagged_string())
    }
}

#[cfg(not(feature = "scripting"))]
pub use null_backend::*;
