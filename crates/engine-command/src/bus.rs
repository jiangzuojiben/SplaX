use crate::command::*;
use engine_anim::{AnimParamValue, AnimPlayerComp, BoneMask, LayerBlendMode, SkeletonComp};
use engine_assets::asset_server::AssetServer;
use engine_audio::{AudioBankComp, AudioListenerComp, AudioRoomComp, AudioSourceComp};
use engine_chemistry::{ElementKind, EnvironmentFieldComp, step_environment_field};
use engine_core::camera::OrbitCamera;
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_core::palette::{PalettePreset, builtin_palettes};
use engine_render_config::render_settings::RenderSettings;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    CameraComp, ClothSheetComp, DirectionalLightComp, EntityId, GlobalTransform,
    ParticleVolumeComp, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gameplay::{
    CharacterControllerComp, NavAgentComp, NavGridComp, NavGoal, TriggerVolumeComp,
};
use engine_gas::{AbilitySystemComp, GameplayEffectDef, GameplayEvent, GameplayTag};
use engine_pcg::PcgWorldComp;
use engine_scene::collision::build_gameplay_collision_world;
use engine_scene::scene_doc::{SceneDoc, bake_world_with_assets, spawn_compiled_world_plan};
use engine_scene::spatial::{
    eval_world_sdf, query_splats_aabb, raycast_world_sdf, raycast_world_with_assets,
};
use engine_splat::baker::{DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES};
use engine_splat::paint::SplatPaintLayerComp;
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_splat::types::WorldBuffer;
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::{TerrainComp, TrailChannel};
use glam::{Mat4, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Pluggable preset loader injected by Studio/CLI/tests so the closed-source `engine-command`
/// core NEVER links `engine-samples` directly!
pub type PresetLoaderFn = Arc<dyn Fn(&str) -> Option<GameWorld> + Send + Sync>;

/// Pending simulation/physics/GAS/script command forwarded to `engine-runtime`.
#[derive(Clone, Debug)]
pub enum RuntimeHook {
    SetSimControl(SimControl),
    StepSim { frames: u32, dt: Option<f32> },
    ApplyImpulse { pos: [f32; 3], impulse: [f32; 3], radius: f32 },
    GasActivateAbility {
        entity: EntityId,
        ability_id: String,
        target: Option<EntityId>,
    },
    GasCancelAbilities {
        entity: EntityId,
        tags: Vec<GameplayTag>,
    },
    GasApplyEffect {
        source: EntityId,
        target: EntityId,
        effect: GameplayEffectDef,
        set_by_caller: BTreeMap<String, f32>,
    },
    GasAddTag {
        entity: EntityId,
        tag: GameplayTag,
    },
    GasRemoveTag {
        entity: EntityId,
        tag: GameplayTag,
    },
    GasSendEvent {
        event: GameplayEvent,
    },
    ScriptReload {
        module: Option<String>,
    },
    AnimPlay {
        entity: EntityId,
        clip_or_state: String,
        crossfade: f32,
    },
    AnimPlayLayer {
        entity: EntityId,
        layer_name: String,
        clip_name: String,
        mask: Option<BoneMask>,
        mode: Option<LayerBlendMode>,
        blend_in: f32,
        blend_out: f32,
        looping: bool,
    },
    AnimSetParam {
        entity: EntityId,
        param: String,
        value: AnimParamValue,
    },
    AnimScrub {
        entity: EntityId,
        clip_or_state: Option<String>,
        time: f32,
    },
    TerrainAddTrail {
        pos_xz: [f32; 2],
        channel: TrailChannel,
        radius: f32,
        strength: f32,
    },
    ChemistryInject {
        entity: Option<EntityId>,
        pos_xz: [f32; 2],
        radius: f32,
        element: ElementKind,
        strength: f32,
    },
    ChemistryStep {
        steps: u32,
        dt: Option<f32>,
    },
    DestructBlast {
        entity: Option<EntityId>,
        world_center: [f32; 3],
        radius: f32,
        power: f32,
    },
    NavBake {
        entity: Option<EntityId>,
    },
    NavSetGoal {
        entity: EntityId,
        goal: NavGoal,
    },
    CharMove {
        entity: EntityId,
        wish_xz: [f32; 2],
        jump: bool,
        sprint: bool,
        duration: f32,
    },
    CharTeleport {
        entity: EntityId,
        pos: [f32; 3],
    },
    AudioPostEvent {
        event: String,
        entity: Option<EntityId>,
        pos: Option<[f32; 3]>,
    },
    AudioStopAll,
    AudioSetRtpc {
        name: String,
        value: f32,
        entity: Option<EntityId>,
    },
    AudioSetSwitch {
        group: String,
        state: String,
        entity: EntityId,
    },
    AudioSetState {
        group: String,
        state: String,
    },
    AudioLoadBank {
        bank: String,
    },
    AudioUnloadBank {
        bank: String,
    },
    AudioBusSet {
        bus: String,
        volume_db: Option<f32>,
        mute: Option<bool>,
        solo: Option<bool>,
        bypass_fx: Option<bool>,
    },
    AudioSwitchBackend {
        backend: engine_audio::AudioBackendKind,
    },
}

/// Authoritative engine document state mutated exclusively through `CommandBus`.
/// Does NOT eagerly bake splats on mutations — emits fine-grained `DirtySet` consumed by `EngineSchedule`.
pub struct EngineState {
    pub world: GameWorld,
    pub assets: AssetServer,
    /// On-demand world-space buffer for headless offline CLI (`ensure_baked_world`); NEVER eagerly baked by `CommandBus`!
    pub baked_world: WorldBuffer,
    pub baked_world_stale: bool,
    /// Fast-access scene bounds & splat count kept fresh by `EngineSchedule` (or `ensure_baked_world`).
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub splat_count_hint: usize,
    /// Accumulated fine-grained dirty state awaiting reconciliation by `EngineSchedule`.
    pub dirty: DirtySet,
    pub camera: OrbitCamera,
    pub settings: RenderSettings,
    pub palettes: Vec<PalettePreset>,
    pub selected_palette: usize,
    pub bake_resolution: f32,
    pub pending_runtime_hooks: Vec<RuntimeHook>,
}

impl EngineState {
    /// Creates a clean, game-agnostic default `EngineState` with a starter SunLight and MainCamera.
    /// Does NOT link or load showcase presets from `engine-samples`.
    pub fn new_default() -> Self {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        world.spawn_blueprint(
            EntityBlueprint {
                name: "SunLight".into(),
                tags: vec!["light".into(), "sun".into()],
                transform: Transform {
                    pos: [4.0, 8.0, 4.0],
                    rot_deg: [-54.0, 38.0, 0.0],
                    scale: [1.0; 3],
                },
                ..Default::default()
            }
            .with_comp("directional_light", &DirectionalLightComp::default()),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "MainCamera".into(),
                tags: vec!["camera".into(), "main".into()],
                transform: Transform {
                    pos: [6.0, 6.0, 6.0],
                    rot_deg: [-35.264, 45.0, 0.0],
                    scale: [1.0; 3],
                },
                ..Default::default()
            }
            .with_comp(
                "camera",
                &CameraComp {
                    is_primary: true,
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();
        Self::from_world(world)
    }

    pub fn from_world(world: GameWorld) -> Self {
        Self::from_world_and_assets(world, AssetServer::new())
    }

    pub fn from_world_and_assets(world: GameWorld, assets: AssetServer) -> Self {
        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        let bake_resolution = world.meta.default_res;
        settings.background_srgb = world.meta.background;

        let selected_palette = world
            .meta
            .default_palette
            .as_deref()
            .and_then(|n| palettes.iter().position(|p| p.name.eq_ignore_ascii_case(n)))
            .unwrap_or(0);

        let (bounds_min, bounds_max) = estimate_world_bounds_fast(&world, &assets);
        let mut baked_world = WorldBuffer::from_splats(world.meta.name.clone(), Vec::new());
        baked_world.bounds_min = bounds_min;
        baked_world.bounds_max = bounds_max;
        baked_world.background = world.meta.background;
        baked_world.default_palette = world.meta.default_palette.clone();

        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(
            (bounds_min + bounds_max) * 0.5,
            ((bounds_max - bounds_min).length() * 0.5).max(0.5),
        );

        let mut dirty = DirtySet::default();
        dirty.mark_full_rebuild();
        dirty.flags |= DirtyFlags::UPDATE_PALETTE | DirtyFlags::FRAME_CAMERA;

        Self {
            world,
            assets,
            baked_world,
            baked_world_stale: true,
            bounds_min,
            bounds_max,
            splat_count_hint: 0,
            dirty,
            camera,
            settings,
            palettes,
            selected_palette,
            bake_resolution,
            pending_runtime_hooks: Vec::new(),
        }
    }

    pub fn active_palette(&self) -> &PalettePreset {
        &self.palettes[self.selected_palette]
    }

    pub fn scene_center(&self) -> Vec3 {
        (self.bounds_min + self.bounds_max) * 0.5
    }

    pub fn scene_radius(&self) -> f32 {
        ((self.bounds_max - self.bounds_min).length() * 0.5).max(0.5)
    }

    pub fn set_scene_metrics(&mut self, bounds_min: Vec3, bounds_max: Vec3, splat_count: usize) {
        self.bounds_min = bounds_min;
        self.bounds_max = bounds_max;
        self.splat_count_hint = splat_count;
        self.baked_world.bounds_min = bounds_min;
        self.baked_world.bounds_max = bounds_max;
    }

    /// Lazily bake world-space `WorldBuffer` on demand (used ONLY by offline headless CLI commands).
    pub fn ensure_baked_world(&mut self) -> &WorldBuffer {
        if self.baked_world_stale {
            self.rebake_now();
        }
        &self.baked_world
    }

    pub fn rebake_now(&mut self) {
        self.baked_world =
            bake_world_with_assets(&self.world, &mut self.assets, Some(self.bake_resolution));
        self.bounds_min = self.baked_world.bounds_min;
        self.bounds_max = self.baked_world.bounds_max;
        self.splat_count_hint = self.baked_world.splats.len();
        self.baked_world_stale = false;
    }

    fn capture_undo_snapshot(&self) -> StateSnapshot {
        StateSnapshot {
            doc: SceneDoc::from_world(&self.world),
            camera: self.camera.clone(),
            settings: self.settings.clone(),
            selected_palette: self.selected_palette,
            bake_resolution: self.bake_resolution,
            palettes: self.palettes.clone(),
        }
    }

    /// Restores document state with ZERO synchronous CPU baking; emits full-rebuild dirty flags for `EngineSchedule`.
    fn restore_undo_snapshot(&mut self, snap: &StateSnapshot) -> DirtyFlags {
        self.world = snap.doc.to_world();
        self.camera = snap.camera.clone();
        self.settings = snap.settings.clone();
        self.palettes = snap.palettes.clone();
        self.selected_palette = snap.selected_palette.min(self.palettes.len().saturating_sub(1));
        self.bake_resolution = snap.bake_resolution;
        self.baked_world_stale = true;
        let (bmin, bmax) = estimate_world_bounds_fast(&self.world, &self.assets);
        self.set_scene_metrics(bmin, bmax, self.splat_count_hint);
        let flags = DirtyFlags::UPLOAD_WORLD
            | DirtyFlags::UPDATE_PALETTE
            | DirtyFlags::VIRTUAL_SIZE
            | DirtyFlags::REBUILD_MPM;
        self.dirty.mark_full_rebuild();
        self.dirty.flags |= flags;
        flags
    }
}

/// Fast O(entities) analytic world AABB estimate (ZERO CPU voxel baking) used before first GPU sync.
/// Honors cached `AssetServer` local bounds for `SplatAssetRefComp` and skips subtractive CSG solids.
fn estimate_world_bounds_fast(world: &GameWorld, assets: &AssetServer) -> (Vec3, Vec3) {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&engine_ecs::components::GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(glam::Mat4::IDENTITY);
        if let Ok(aref) = world.ecs.get::<&engine_ecs::components::SplatAssetRefComp>(e) {
            let cached = aref
                .source_uri
                .as_deref()
                .and_then(|u| assets.get_by_uri(u))
                .or_else(|| assets.get(aref.asset));
            let (lmin, lmax) = cached
                .map(|a| (a.bounds_min, a.bounds_max))
                .unwrap_or((Vec3::splat(-1.0), Vec3::splat(1.0)));
            for &x in &[lmin.x, lmax.x] {
                for &y in &[lmin.y, lmax.y] {
                    for &z in &[lmin.z, lmax.z] {
                        let p = global.transform_point3(Vec3::new(x, y, z));
                        bmin = bmin.min(p);
                        bmax = bmax.max(p);
                    }
                }
            }
            continue;
        }
        let center = global.transform_point3(Vec3::ZERO);
        let ext = if let Ok(sdf) = world.ecs.get::<&ProceduralSdfComp>(e) {
            if matches!(
                sdf.op,
                engine_splat::sdf::CsgOp::Subtract | engine_splat::sdf::CsgOp::SmoothSubtract { .. }
            ) {
                continue;
            }
            let s = Vec3::new(
                global.x_axis.truncate().length(),
                global.y_axis.truncate().length(),
                global.z_axis.truncate().length(),
            )
            .max(Vec3::splat(0.05));
            engine_splat::sdf::bounds_with_modifiers(&sdf.shape, &sdf.modifiers) * s
        } else if let Ok(se) = world.ecs.get::<&SpriteExtrudeComp>(e) {
            let ps = se.pixel_size.clamp(0.01, 1.0);
            let lmin = Vec3::new(-ps * 8.0, 0.0, -ps * 3.0);
            let lmax = Vec3::new(ps * 8.0, ps * 16.0, ps * 3.0);
            for &x in &[lmin.x, lmax.x] {
                for &y in &[lmin.y, lmax.y] {
                    for &z in &[lmin.z, lmax.z] {
                        let p = global.transform_point3(Vec3::new(x, y, z));
                        bmin = bmin.min(p);
                        bmax = bmax.max(p);
                    }
                }
            }
            continue;
        } else if let Ok(pv) = world.ecs.get::<&ParticleVolumeComp>(e) {
            Vec3::from(pv.half_extents).abs().max(Vec3::splat(0.1))
        } else if let Ok(cl) = world.ecs.get::<&ClothSheetComp>(e) {
            let w = (cl.cols.max(2) as f32) * cl.spacing * 0.5;
            let h = (cl.rows.max(2) as f32) * cl.spacing * 0.5;
            Vec3::new(w, h, 0.2)
        } else if let Ok(tc) = world.ecs.get::<&TerrainComp>(e) {
            let (lmin, lmax) = if let Some(ref g) = tc.cached_grid {
                g.local_bounds()
            } else {
                let c = tc.config.sanitized();
                let hx = 0.5 * (c.grid_x.saturating_sub(1) as f32) * c.cell_size;
                let hz = 0.5 * (c.grid_z.saturating_sub(1) as f32) * c.cell_size;
                let amp = c.amplitude.max(0.5);
                (Vec3::new(-hx, -amp, -hz), Vec3::new(hx, amp, hz))
            };
            for &x in &[lmin.x, lmax.x] {
                for &y in &[lmin.y, lmax.y] {
                    for &z in &[lmin.z, lmax.z] {
                        let p = global.transform_point3(Vec3::new(x, y, z));
                        bmin = bmin.min(p);
                        bmax = bmax.max(p);
                    }
                }
            }
            continue;
        } else if let Ok(dv) = world.ecs.get::<&DestructibleVoxelComp>(e) {
            let (lmin, lmax) = dv.volume_cow().local_bounds();
            for &x in &[lmin.x, lmax.x] {
                for &y in &[lmin.y, lmax.y] {
                    for &z in &[lmin.z, lmax.z] {
                        let p = global.transform_point3(Vec3::new(x, y, z));
                        bmin = bmin.min(p);
                        bmax = bmax.max(p);
                    }
                }
            }
            continue;
        } else {
            continue;
        };
        bmin = bmin.min(center - ext);
        bmax = bmax.max(center + ext);
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        (Vec3::splat(-1.0), Vec3::splat(1.0))
    } else {
        (bmin, bmax)
    }
}

#[derive(Clone)]
struct StateSnapshot {
    doc: SceneDoc,
    camera: OrbitCamera,
    settings: RenderSettings,
    selected_palette: usize,
    bake_resolution: f32,
    palettes: Vec<PalettePreset>,
}

struct UndoRecord {
    id: u64,
    source: CommandSource,
    label: String,
    coalesce_key: Option<String>,
    before_rev: u64,
    after_rev: u64,
    before: StateSnapshot,
    after: StateSnapshot,
}

/// Unified transactional Command Bus powering both `egui` UI edits and Agent CLI/RPC batches.
pub struct CommandBus {
    undo_stack: Vec<UndoRecord>,
    redo_stack: Vec<UndoRecord>,
    checkpoints: HashMap<String, StateSnapshot>,
    log_entries: Vec<HistoryEntryInfo>,
    next_id: u64,
    current_revision: u64,
    next_revision: u64,
    max_history: usize,
    preset_loader: Option<PresetLoaderFn>,
}

impl Default for CommandBus {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandBus {
    pub fn new() -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            checkpoints: HashMap::new(),
            log_entries: Vec::new(),
            next_id: 1,
            current_revision: 0,
            next_revision: 1,
            max_history: 128,
            preset_loader: None,
        }
    }

    pub fn with_preset_loader(mut self, loader: PresetLoaderFn) -> Self {
        self.preset_loader = Some(loader);
        self
    }

    pub fn set_preset_loader(&mut self, loader: Option<PresetLoaderFn>) {
        self.preset_loader = loader;
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Monotonic document state revision for unsaved-change tracking (Godot 4 `UndoRedo::get_version` model).
    /// Undo/Redo restores the exact prior/next state revision; coalesced edits, post-undo branches,
    /// and bounded history eviction never cause false-clean or false-dirty collisions.
    pub fn document_revision(&self) -> u64 {
        self.current_revision
    }

    /// Break coalescing on the top undo record (e.g., at a Save boundary) so subsequent
    /// slider/gizmo edits push a fresh undo entry rather than merging across the save point.
    pub fn break_coalescing(&mut self) {
        if let Some(top) = self.undo_stack.last_mut() {
            top.coalesce_key = None;
        }
    }

    pub fn recent_log(&self) -> &[HistoryEntryInfo] {
        &self.log_entries
    }

    pub fn has_checkpoint(&self, name: &str) -> bool {
        self.checkpoints.contains_key(name)
    }

    pub fn checkpoint_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.checkpoints.keys().cloned().collect();
        names.sort();
        names
    }

    /// Execute a single command with optional `coalesce_key` (merges rapid egui slider drags into 1 undo entry).
    pub fn execute(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        cmd: EngineCommand,
        coalesce_key: Option<&str>,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        let policy = if source == CommandSource::Ui {
            crate::tool_registry::ExecutionPolicy::lenient_ui()
        } else {
            crate::tool_registry::ExecutionPolicy::default()
        };
        self.execute_with_policy(state, source, cmd, coalesce_key, &policy)
    }

    /// Execute a single typed command under an explicit `ExecutionPolicy` (CapabilityScope, human locks, Strict validation, dry_run).
    pub fn execute_with_policy(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        cmd: EngineCommand,
        coalesce_key: Option<&str>,
        policy: &crate::tool_registry::ExecutionPolicy,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        let label = command_label(&cmd);
        self.execute_batch_internal(state, source, label, vec![cmd], coalesce_key, policy)
    }

    /// Execute multiple commands as ONE atomic undoable transaction (ideal for multi-step Agent edits).
    pub fn execute_batch(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        label: impl Into<String>,
        cmds: Vec<EngineCommand>,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        let policy = if source == CommandSource::Ui {
            crate::tool_registry::ExecutionPolicy::lenient_ui()
        } else {
            crate::tool_registry::ExecutionPolicy::default()
        };
        self.execute_batch_with_policy(state, source, label, cmds, &policy)
    }

    /// Execute multiple commands atomically under an explicit `ExecutionPolicy` (supports `dry_run`, locks & capability fence).
    pub fn execute_batch_with_policy(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        label: impl Into<String>,
        cmds: Vec<EngineCommand>,
        policy: &crate::tool_registry::ExecutionPolicy,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        self.execute_batch_internal(state, source, label.into(), cmds, None, policy)
    }

    /// Run an arbitrary multi-step authoring closure (e.g. Sandboxed Luau PTC) inside ONE atomic
    /// undoable snapshot transaction. On error OR `dry_run == true`, restores exact pre-state.
    pub fn run_atomic_transaction<T, F>(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        label: impl Into<String>,
        dry_run: bool,
        f: F,
    ) -> Result<(T, DirtyFlags), String>
    where
        F: FnOnce(&mut EngineState) -> Result<(T, DirtySet), String>,
    {
        let label = label.into();
        let before = state.capture_undo_snapshot();
        let hooks_len = state.pending_runtime_hooks.len();
        let dirty_before = state.dirty.clone();
        let stale_before = state.baked_world_stale;
        let bmin_before = state.bounds_min;
        let bmax_before = state.bounds_max;
        let splat_hint_before = state.splat_count_hint;

        match f(state) {
            Err(err) => {
                state.pending_runtime_hooks.truncate(hooks_len);
                let _ = state.restore_undo_snapshot(&before);
                state.dirty = dirty_before;
                state.baked_world_stale = stale_before;
                state.set_scene_metrics(bmin_before, bmax_before, splat_hint_before);
                Err(err)
            }
            Ok((value, tx_dirty)) => {
                if dry_run {
                    state.pending_runtime_hooks.truncate(hooks_len);
                    let _ = state.restore_undo_snapshot(&before);
                    state.dirty = dirty_before;
                    state.baked_world_stale = stale_before;
                    state.set_scene_metrics(bmin_before, bmax_before, splat_hint_before);
                    return Ok((value, DirtyFlags::NONE));
                }
                let scene_changed = tx_dirty.needs_asset_sync() || tx_dirty.needs_instance_sync();
                if scene_changed {
                    state.baked_world_stale = true;
                    for &eid in state.world.entity_ids() {
                        if let Some(e) = state.world.hecs_entity(eid) {
                            if let Ok(mut ng) = state.world.ecs.get::<&mut NavGridComp>(e) {
                                ng.reset_runtime();
                            }
                        }
                    }
                }
                state.dirty.merge(&tx_dirty);
                let total_dirty = tx_dirty.flags;
                let id = self.alloc_id();
                if !total_dirty.is_empty() || scene_changed {
                    let after = state.capture_undo_snapshot();
                    self.push_undo(UndoRecord {
                        id,
                        source,
                        label,
                        coalesce_key: None,
                        before_rev: 0,
                        after_rev: 0,
                        before,
                        after,
                    });
                } else {
                    self.push_log(id, source, label, false);
                }
                Ok((value, total_dirty))
            }
        }
    }

    fn execute_batch_internal(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        label: String,
        cmds: Vec<EngineCommand>,
        coalesce_key: Option<&str>,
        policy: &crate::tool_registry::ExecutionPolicy,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        // Pre-flight CapabilityScope & Human Entity Lock enforcement (single enforcement point!)
        for (idx, cmd) in cmds.iter().enumerate() {
            let mode = cmd.access_mode();
            if !policy.scope.allows(mode) {
                let diag = engine_ecs::validation::AgentDiagnostic::new(
                    "SCOPE_DENIED",
                    format!("commands[{idx}]"),
                    format!(
                        "Command '{}' requires access mode {:?}, which is denied by active CapabilityScope {:?}.",
                        command_label(cmd),
                        mode,
                        policy.scope
                    ),
                    Vec::new(),
                    "Switch Agent Harness scope or execute read-only inspection tools instead.",
                );
                return Err(diag.to_tagged_string());
            }
            if policy.scope == crate::tool_registry::CapabilityScope::GradingAuthor {
                if let Err(diag) = crate::tool_registry::check_command_allowed_in_grading_scope(
                    cmd,
                    &format!("commands[{idx}]"),
                ) {
                    return Err(diag.to_tagged_string());
                }
            }
            if policy.scope == crate::tool_registry::CapabilityScope::LightingAuthor {
                if let Err(diag) = crate::tool_registry::check_command_allowed_in_lighting_scope(
                    &state.world,
                    cmd,
                    &format!("commands[{idx}]"),
                ) {
                    return Err(diag.to_tagged_string());
                }
            }
            if !policy.allow_locked_override && !policy.locked_entities.is_empty() {
                for eid in cmd.mutated_entity_ids() {
                    if policy.locked_entities.contains(&eid) {
                        let diag = engine_ecs::validation::AgentDiagnostic::new(
                            "ENTITY_LOCKED",
                            format!("commands[{idx}].entity.{eid}"),
                            format!(
                                "Entity #{eid} is human-locked in the active Harness session. Refusing '{}'.",
                                command_label(cmd)
                            ),
                            Vec::new(),
                            "Respect human locks or ask the human director to unlock the entity in Studio -> Agent Harness.",
                        );
                        return Err(diag.to_tagged_string());
                    }
                }
            }
        }

        // Handle history meta-commands directly when invoked standalone
        if cmds.len() == 1 && !policy.dry_run {
            match &cmds[0] {
                EngineCommand::Undo { steps } => {
                    return self.perform_undo(state, source, (*steps).max(1));
                }
                EngineCommand::Redo { steps } => {
                    return self.perform_redo(state, source, (*steps).max(1));
                }
                EngineCommand::Checkpoint { name } => {
                    let id = self.alloc_id();
                    self.checkpoints
                        .insert(name.clone(), state.capture_undo_snapshot());
                    self.push_log(id, source, format!("Checkpoint '{name}'"), false);
                    return Ok((
                        CommandReceipt {
                            command_id: id,
                            source,
                            label: format!("Checkpoint '{name}'"),
                            dirty_bits: 0,
                            affected_entity: None,
                            message: format!("Saved checkpoint '{name}'"),
                        },
                        DirtyFlags::NONE,
                    ));
                }
                EngineCommand::Rollback { name } => {
                    let snap = self
                        .checkpoints
                        .get(name)
                        .cloned()
                        .ok_or_else(|| format!("Checkpoint '{name}' not found"))?;
                    let before = state.capture_undo_snapshot();
                    let dirty = state.restore_undo_snapshot(&snap);
                    let after = state.capture_undo_snapshot();
                    let id = self.alloc_id();
                    self.push_undo(UndoRecord {
                        id,
                        source,
                        label: format!("Rollback '{name}'"),
                        coalesce_key: None,
                        before_rev: 0,
                        after_rev: 0,
                        before,
                        after,
                    });
                    return Ok((
                        CommandReceipt {
                            command_id: id,
                            source,
                            label: format!("Rollback '{name}'"),
                            dirty_bits: dirty.bits(),
                            affected_entity: None,
                            message: format!("Rolled back to checkpoint '{name}'"),
                        },
                        dirty,
                    ));
                }
                _ => {}
            }
        }

        // Skip redundant `before` SceneDoc snapshot when coalescing into the top undo record
        // (the coalesced record retains its original pre-drag `before` snapshot; rollback on a
        // rare single-command error restores `top.after`).
        let can_coalesce_with_top = !policy.dry_run
            && cmds.len() == 1
            && coalesce_key.is_some_and(|ck| {
                self.redo_stack.is_empty()
                    && self
                        .undo_stack
                        .last()
                        .is_some_and(|top| top.coalesce_key.as_deref() == Some(ck) && top.source == source)
            });
        let before = if can_coalesce_with_top {
            None
        } else {
            Some(state.capture_undo_snapshot())
        };
        let hooks_len = state.pending_runtime_hooks.len();
        let dirty_before = state.dirty.clone();
        let stale_before = state.baked_world_stale;
        let bmin_before = state.bounds_min;
        let bmax_before = state.bounds_max;
        let splat_hint_before = state.splat_count_hint;
        let mut batch_dirty = DirtySet::default();
        let mut last_entity: Option<EntityId> = None;
        let mut mutates_state = false;

        let cmd_count = cmds.len();
        for cmd in cmds {
            match apply_single_command(state, cmd, self.preset_loader.as_deref(), policy.validation) {
                Ok((dirty, ent, undoable)) => {
                    batch_dirty.flags |= dirty;
                    if dirty.contains(DirtyFlags::REBAKE_SDF) {
                        batch_dirty.flags |= DirtyFlags::UPLOAD_WORLD | DirtyFlags::REBUILD_MPM;
                        batch_dirty.full_asset_rebuild = true;
                        batch_dirty.physics_dirty = true;
                        if let Some(eid) = ent {
                            batch_dirty.dirty_assets.insert(eid.0);
                        }
                    } else if dirty.contains(DirtyFlags::SYNC_INSTANCES) {
                        if let Some(eid) = ent {
                            batch_dirty.dirty_instances.insert(eid.0);
                        }
                    }
                    if ent.is_some() {
                        last_entity = ent;
                    }
                    mutates_state |= undoable;
                }
                Err(err) => {
                    // Atomic rollback on batch failure (preserving exact GPU bounds, stale bit, hooks & dirty set)
                    state.pending_runtime_hooks.truncate(hooks_len);
                    if let Some(ref snap) = before {
                        let _ = state.restore_undo_snapshot(snap);
                    } else if let Some(top) = self.undo_stack.last() {
                        let _ = state.restore_undo_snapshot(&top.after);
                    }
                    state.dirty = dirty_before;
                    state.baked_world_stale = stale_before;
                    state.set_scene_metrics(bmin_before, bmax_before, splat_hint_before);
                    return Err(err);
                }
            }
        }

        if policy.dry_run {
            let preview_dirty = batch_dirty.flags;
            state.pending_runtime_hooks.truncate(hooks_len);
            if let Some(ref snap) = before {
                let _ = state.restore_undo_snapshot(snap);
            }
            state.dirty = dirty_before;
            state.baked_world_stale = stale_before;
            state.set_scene_metrics(bmin_before, bmax_before, splat_hint_before);
            let id = self.alloc_id();
            return Ok((
                CommandReceipt {
                    command_id: id,
                    source,
                    label: format!("DryRun: {label}"),
                    dirty_bits: preview_dirty.bits(),
                    affected_entity: last_entity,
                    message: format!("DRY-RUN OK: {label} ({cmd_count} command(s) validated; zero side effects)"),
                },
                DirtyFlags::NONE,
            ));
        }

        let scene_changed = batch_dirty.needs_asset_sync() || batch_dirty.needs_instance_sync();
        if scene_changed {
            state.baked_world_stale = true;
            // Invalidate any cached Edit-mode NavGridComp runtime so Edit queries never serve stale geometry!
            for &eid in state.world.entity_ids() {
                if let Some(e) = state.world.hecs_entity(eid) {
                    if let Ok(mut ng) = state.world.ecs.get::<&mut NavGridComp>(e) {
                        ng.reset_runtime();
                    }
                }
            }
        }
        state.dirty.merge(&batch_dirty);

        let total_dirty = batch_dirty.flags;
        if total_dirty.contains(DirtyFlags::FRAME_CAMERA) {
            if scene_changed {
                let (bmin, bmax) = estimate_world_bounds_fast(&state.world, &state.assets);
                state.set_scene_metrics(bmin, bmax, state.splat_count_hint);
            }
            state
                .camera
                .frame_bounds(state.scene_center(), state.scene_radius());
        }

        let id = self.alloc_id();
        if mutates_state {
            let after = state.capture_undo_snapshot();
            // Only coalesce if redo_stack is empty so post-Undo edits properly start a new branch
            if let Some(ck) = coalesce_key {
                if self.redo_stack.is_empty() {
                    let can_merge = self.undo_stack.last().is_some_and(|top| {
                        top.coalesce_key.as_deref() == Some(ck) && top.source == source
                    });
                    if can_merge {
                        let next_rev = self.alloc_revision();
                        let top = self.undo_stack.last_mut().expect("checked non-empty");
                        top.after = after;
                        top.after_rev = next_rev;
                        top.label = label.clone();
                        self.current_revision = next_rev;
                        return Ok((
                            CommandReceipt {
                                command_id: top.id,
                                source,
                                label: label.clone(),
                                dirty_bits: total_dirty.bits(),
                                affected_entity: last_entity,
                                message: format!("OK: {label}"),
                            },
                            total_dirty,
                        ));
                    }
                }
            }
            let before = before.unwrap_or_else(|| {
                self.undo_stack
                    .last()
                    .map(|top| top.after.clone())
                    .unwrap_or_else(|| after.clone())
            });
            self.push_undo(UndoRecord {
                id,
                source,
                label: label.clone(),
                coalesce_key: coalesce_key.map(|s| s.to_string()),
                before_rev: 0,
                after_rev: 0,
                before,
                after,
            });
        } else {
            self.push_log(id, source, label.clone(), false);
        }

        Ok((
            CommandReceipt {
                command_id: id,
                source,
                label: label.clone(),
                dirty_bits: total_dirty.bits(),
                affected_entity: last_entity,
                message: format!("OK: {label}"),
            },
            total_dirty,
        ))
    }

    fn perform_undo(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        steps: usize,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        let mut dirty = DirtyFlags::NONE;
        let mut undone = 0usize;
        for _ in 0..steps {
            if let Some(rec) = self.undo_stack.pop() {
                dirty |= state.restore_undo_snapshot(&rec.before);
                self.current_revision = rec.before_rev;
                self.redo_stack.push(rec);
                undone += 1;
            } else {
                break;
            }
        }
        if undone == 0 {
            return Err("Nothing to undo".to_string());
        }
        let id = self.alloc_id();
        let label = format!("Undo ({undone})");
        self.push_log(id, source, label.clone(), false);
        Ok((
            CommandReceipt {
                command_id: id,
                source,
                label,
                dirty_bits: dirty.bits(),
                affected_entity: None,
                message: format!("Undid {undone} transaction(s)"),
            },
            dirty,
        ))
    }

    fn perform_redo(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        steps: usize,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        let mut dirty = DirtyFlags::NONE;
        let mut redone = 0usize;
        for _ in 0..steps {
            if let Some(rec) = self.redo_stack.pop() {
                dirty |= state.restore_undo_snapshot(&rec.after);
                self.current_revision = rec.after_rev;
                self.undo_stack.push(rec);
                redone += 1;
            } else {
                break;
            }
        }
        if redone == 0 {
            return Err("Nothing to redo".to_string());
        }
        let id = self.alloc_id();
        let label = format!("Redo ({redone})");
        self.push_log(id, source, label.clone(), false);
        Ok((
            CommandReceipt {
                command_id: id,
                source,
                label,
                dirty_bits: dirty.bits(),
                affected_entity: None,
                message: format!("Redid {redone} transaction(s)"),
            },
            dirty,
        ))
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn alloc_revision(&mut self) -> u64 {
        let rev = self.next_revision;
        self.next_revision = self.next_revision.saturating_add(1);
        rev
    }

    fn push_undo(&mut self, mut rec: UndoRecord) {
        self.redo_stack.clear();
        rec.before_rev = self.current_revision;
        rec.after_rev = self.alloc_revision();
        self.current_revision = rec.after_rev;
        self.push_log(rec.id, rec.source, rec.label.clone(), true);
        self.undo_stack.push(rec);
        if self.undo_stack.len() > self.max_history {
            self.undo_stack.remove(0);
        }
    }

    fn push_log(&mut self, id: u64, source: CommandSource, label: String, undoable: bool) {
        self.log_entries.push(HistoryEntryInfo {
            id,
            source,
            label,
            undoable,
        });
        if self.log_entries.len() > 256 {
            self.log_entries.remove(0);
        }
    }

    /// Execute any CPU-side `EngineQuery` (returns structured JSON value).
    pub fn query_cpu(&self, state: &EngineState, q: EngineQuery) -> Result<serde_json::Value, String> {
        match q {
            EngineQuery::SceneInspect => Ok(serde_json::json!({
                "meta": state.world.meta,
                "entity_count": state.world.entity_count(),
                "entities": state.world.list_entities(None),
                "splat_count": state.splat_count_hint,
                "bounds_min": state.bounds_min.to_array(),
                "bounds_max": state.bounds_max.to_array(),
                "bake_resolution": state.bake_resolution,
                "palette": state.active_palette().name,
            })),
            EngineQuery::EntityList { tag } => {
                let list = state.world.list_entities(tag.as_deref());
                serde_json::to_value(list).map_err(|e| e.to_string())
            }
            EngineQuery::EntityGet { id } => {
                let bp = state
                    .world
                    .export_blueprint(id)
                    .ok_or_else(|| format!("Entity {} not found", id.0))?;
                serde_json::to_value(bp).map_err(|e| e.to_string())
            }
            EngineQuery::SdfEval { pos } => {
                let res = eval_world_sdf(&state.world, Vec3::from(pos));
                serde_json::to_value(res).map_err(|e| e.to_string())
            }
            EngineQuery::Raycast {
                origin,
                dir,
                max_dist,
            } => {
                let has_splat_clouds = state.world.entity_ids().iter().any(|&id| {
                    state.world.is_effective_active(id)
                        && state
                            .world
                            .hecs_entity(id)
                            .map(|e| {
                                state.world.ecs.get::<&SpriteExtrudeComp>(e).is_ok()
                                    || state
                                        .world
                                        .ecs
                                        .get::<&engine_ecs::components::SplatAssetRefComp>(e)
                                        .is_ok()
                            })
                            .unwrap_or(false)
                });
                let hit = if has_splat_clouds {
                    let mut tmp_assets = AssetServer::new();
                    let (base_dir, byte_source) = state.assets.clone_source_config();
                    tmp_assets.set_base_dir(base_dir);
                    tmp_assets.set_byte_source(byte_source);
                    raycast_world_with_assets(
                        &state.world,
                        &mut tmp_assets,
                        Vec3::from(origin),
                        Vec3::from(dir),
                        max_dist.max(0.1),
                    )
                } else {
                    raycast_world_sdf(
                        &state.world,
                        Vec3::from(origin),
                        Vec3::from(dir),
                        max_dist.max(0.1),
                    )
                };
                serde_json::to_value(hit).map_err(|e| e.to_string())
            }
            EngineQuery::VolumeTransmittanceRay { from, to } => {
                let (transmittance, optical_depth, hit_entity) =
                    engine_scene::volume_query::raycast_world_volume_transmittance(
                        &state.world,
                        Vec3::from(from),
                        Vec3::from(to),
                    );
                Ok(serde_json::json!({
                    "transmittance": transmittance,
                    "optical_depth": optical_depth,
                    "blocked": transmittance < 0.25,
                    "hit_entity": hit_entity.map(|e| e.0),
                }))
            }
            EngineQuery::AabbQuery { min, max } => {
                if state.baked_world_stale {
                    let wb = engine_scene::scene_doc::bake_world(
                        &state.world,
                        Some(state.bake_resolution),
                    );
                    let res = query_splats_aabb(&wb, Vec3::from(min), Vec3::from(max));
                    serde_json::to_value(res).map_err(|e| e.to_string())
                } else {
                    let res =
                        query_splats_aabb(&state.baked_world, Vec3::from(min), Vec3::from(max));
                    serde_json::to_value(res).map_err(|e| e.to_string())
                }
            }
            EngineQuery::CameraGet => serde_json::to_value(&state.camera).map_err(|e| e.to_string()),
            EngineQuery::StyleGet => {
                serde_json::to_value(&state.settings).map_err(|e| e.to_string())
            }
            EngineQuery::PaletteList => {
                let names: Vec<serde_json::Value> = state
                    .palettes
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        serde_json::json!({
                            "index": i,
                            "name": p.name,
                            "colors": p.colors.len(),
                            "bypass": p.bypass,
                            "active": i == state.selected_palette,
                        })
                    })
                    .collect();
                Ok(serde_json::Value::Array(names))
            }
            EngineQuery::HistoryList => {
                Ok(serde_json::json!({
                    "can_undo": self.can_undo(),
                    "can_redo": self.can_redo(),
                    "undo_depth": self.undo_stack.len(),
                    "redo_depth": self.redo_stack.len(),
                    "checkpoints": self.checkpoints.keys().collect::<Vec<_>>(),
                    "recent": self.log_entries,
                }))
            }
            EngineQuery::SchemaDump { target } => crate::schema::try_dump_schema(&target),
            EngineQuery::PickPixel { .. } => {
                Err("PickPixel requires GPU renderer context".to_string())
            }
            EngineQuery::RuntimeMetrics => Ok(serde_json::json!({
                "splats": state.splat_count_hint,
                "entities": state.world.entity_count(),
                "pixel_scale": state.settings.pixel_scale,
            })),
            EngineQuery::GasInspect { entity } => {
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let asc = state
                    .world
                    .ecs
                    .get::<&AbilitySystemComp>(e)
                    .map_err(|_| format!("Entity {} has no AbilitySystemComp", entity.0))?;
                serde_json::to_value(asc.inspect_snapshot()).map_err(|e| e.to_string())
            }
            EngineQuery::AnimInspect { entity } => {
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let ap = state
                    .world
                    .ecs
                    .get::<&AnimPlayerComp>(e)
                    .map_err(|_| format!("Entity {} has no AnimPlayerComp", entity.0))?;
                let sk = state
                    .world
                    .ecs
                    .get::<&SkeletonComp>(e)
                    .ok()
                    .map(|s| (*s).clone());
                serde_json::to_value(ap.inspect_snapshot(sk.as_ref())).map_err(|e| e.to_string())
            }
            EngineQuery::TerrainInspect { entity } => {
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let tc = state
                    .world
                    .ecs
                    .get::<&TerrainComp>(e)
                    .map_err(|_| format!("Entity {} has no TerrainComp", entity.0))?;
                serde_json::to_value(tc.inspect_snapshot()).map_err(|e| e.to_string())
            }
            EngineQuery::SplineInspect { entity } => {
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let sp = state
                    .world
                    .ecs
                    .get::<&engine_curve::SplineComp>(e)
                    .map_err(|_| format!("Entity {} has no SplineComp", entity.0))?;
                let lut = sp.lut_readonly();
                Ok(serde_json::json!({
                    "entity_id": entity.0,
                    "kind": sp.spline.kind,
                    "closed": sp.spline.closed,
                    "frame_mode": sp.spline.frame_mode,
                    "control_point_count": sp.spline.points.len(),
                    "lut_sample_count": lut.samples.len(),
                    "total_length": lut.total_length,
                    "bounds_min": lut.bounds_min.to_array(),
                    "bounds_max": lut.bounds_max.to_array(),
                    "points": sp.spline.points,
                }))
            }
            EngineQuery::SplineSample {
                entity,
                t,
                normalized,
            } => {
                if !t.is_finite() {
                    return Err("SplineSample `t` must be finite".into());
                }
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let global = state
                    .world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(glam::Mat4::IDENTITY);
                let sp = state
                    .world
                    .ecs
                    .get::<&engine_curve::SplineComp>(e)
                    .map_err(|_| format!("Entity {} has no SplineComp", entity.0))?;
                let lut = sp.lut_readonly();
                let local_sample = if normalized {
                    lut.sample_normalized(t)
                } else {
                    lut.sample_by_distance(t)
                };
                let world_sample = local_sample.transform_world(global);
                Ok(serde_json::json!({
                    "entity_id": entity.0,
                    "total_length": lut.total_length,
                    "local": local_sample,
                    "world": world_sample,
                    "rot_deg": world_sample.euler_deg(),
                }))
            }
            EngineQuery::SplineClosestPoint { entity, world_pos } => {
                if !world_pos.iter().all(|v| v.is_finite()) {
                    return Err("SplineClosestPoint `world_pos` must be finite".into());
                }
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let global = state
                    .world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(glam::Mat4::IDENTITY);
                let inv = global.inverse();
                let local_q = inv.transform_point3(glam::Vec3::from(world_pos));
                let sp = state
                    .world
                    .ecs
                    .get::<&engine_curve::SplineComp>(e)
                    .map_err(|_| format!("Entity {} has no SplineComp", entity.0))?;
                let lut = sp.lut_readonly();
                let cp = lut.closest_point(local_q);
                let world_sp = cp.sample.transform_world(global);
                let world_d = glam::Vec3::from(world_pos).distance(world_sp.pos_vec());
                Ok(serde_json::json!({
                    "entity_id": entity.0,
                    "pos": world_sp.pos,
                    "distance": cp.distance,
                    "t": cp.t,
                    "world_dist": world_d,
                    "sample": world_sp,
                }))
            }
            EngineQuery::TerrainSample { entity, x, z } => {
                let tid = match entity {
                    Some(id) => id,
                    None => find_terrain_entity_at(&state.world, x, z)
                        .ok_or_else(|| "No active TerrainComp entity in scene".to_string())?,
                };
                let e = state
                    .world
                    .hecs_entity(tid)
                    .ok_or_else(|| format!("Entity {} not found", tid.0))?;
                let tc = state
                    .world
                    .ecs
                    .get::<&TerrainComp>(e)
                    .map_err(|_| format!("Entity {} has no TerrainComp", tid.0))?;
                let global = state
                    .world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                serde_json::to_value(tc.sample_world(global, x, z)).map_err(|e| e.to_string())
            }
            EngineQuery::PcgInspect { entity } => {
                let pid = match entity {
                    Some(id) => id,
                    None => state
                        .world
                        .entity_ids()
                        .iter()
                        .copied()
                        .find(|&id| {
                            state
                                .world
                                .hecs_entity(id)
                                .map(|e| state.world.ecs.get::<&PcgWorldComp>(e).is_ok())
                                .unwrap_or(false)
                        })
                        .ok_or_else(|| "No PcgWorldComp entity in scene".to_string())?,
                };
                let e = state
                    .world
                    .hecs_entity(pid)
                    .ok_or_else(|| format!("Entity {} not found", pid.0))?;
                let pcg = state
                    .world
                    .ecs
                    .get::<&PcgWorldComp>(e)
                    .map_err(|_| format!("Entity {} has no PcgWorldComp", pid.0))?;
                let plan = engine_pcg::compile_world_recipe(&pcg.recipe);
                serde_json::to_value(engine_pcg::inspect_compiled_plan(&plan))
                    .map_err(|e| e.to_string())
            }
            EngineQuery::ChemistryInspect { entity } => {
                let cid = match entity {
                    Some(id) => id,
                    None => find_chemistry_entity(&state.world)
                        .ok_or_else(|| "No EnvironmentFieldComp entity in scene".to_string())?,
                };
                let e = state
                    .world
                    .hecs_entity(cid)
                    .ok_or_else(|| format!("Entity {} not found", cid.0))?;
                let ef = state
                    .world
                    .ecs
                    .get::<&EnvironmentFieldComp>(e)
                    .map_err(|_| format!("Entity {} has no EnvironmentFieldComp", cid.0))?;
                serde_json::to_value(ef.inspect_snapshot()).map_err(|e| e.to_string())
            }
            EngineQuery::ChemistrySample { entity, x, z } => {
                if !x.is_finite() || !z.is_finite() {
                    return Err("ChemistrySample coordinates x and z must be finite".to_string());
                }
                let cid = match entity {
                    Some(id) => id,
                    None => find_chemistry_entity(&state.world)
                        .ok_or_else(|| "No EnvironmentFieldComp entity in scene".to_string())?,
                };
                let e = state
                    .world
                    .hecs_entity(cid)
                    .ok_or_else(|| format!("Entity {} not found", cid.0))?;
                let ef = state
                    .world
                    .ecs
                    .get::<&EnvironmentFieldComp>(e)
                    .map_err(|_| format!("Entity {} has no EnvironmentFieldComp", cid.0))?;
                let sample = if let Some(ref g) = ef.runtime_grid {
                    g.sample_world(x, z)
                } else {
                    let mut tmp = (*ef).clone();
                    tmp.ensure_grid().sample_world(x, z)
                };
                serde_json::to_value(sample).map_err(|e| e.to_string())
            }
            EngineQuery::DestructInspect { entity } => {
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let dv = state
                    .world
                    .ecs
                    .get::<&DestructibleVoxelComp>(e)
                    .map_err(|_| format!("Entity {} has no DestructibleVoxelComp", entity.0))?;
                serde_json::to_value(dv.inspect_snapshot()).map_err(|e| e.to_string())
            }
            EngineQuery::NavInspect { entity } => {
                let nid = match entity {
                    Some(id) => id,
                    None => find_nav_grid_entity(&state.world)
                        .ok_or_else(|| "No NavGridComp entity in scene".to_string())?,
                };
                let e = state
                    .world
                    .hecs_entity(nid)
                    .ok_or_else(|| format!("Entity {} not found", nid.0))?;
                if let Ok(ng) = state.world.ecs.get::<&NavGridComp>(e) {
                    let mut snap = ng.inspect_snapshot();
                    if snap.width == 0 || snap.depth == 0 {
                        let cw = build_gameplay_collision_world(&state.world);
                        let mut tmp = (*ng).clone();
                        tmp.bake_full(&cw);
                        snap = tmp.inspect_snapshot();
                    }
                    return Ok(serde_json::json!({
                        "entity": nid.0,
                        "kind": "nav_grid",
                        "snapshot": snap,
                    }));
                }
                if let Ok(na) = state.world.ecs.get::<&NavAgentComp>(e) {
                    return Ok(serde_json::json!({
                        "entity": nid.0,
                        "kind": "nav_agent",
                        "goal": na.goal,
                        "snapshot": na.inspect_snapshot(),
                    }));
                }
                Err(format!("Entity {} has neither NavGridComp nor NavAgentComp", nid.0))
            }
            EngineQuery::NavFindPath {
                entity,
                from,
                to,
                avoid_hazards,
            } => {
                if !from.iter().all(|v| v.is_finite()) || !to.iter().all(|v| v.is_finite()) {
                    return Err("NavFindPath from/to coordinates must be finite".to_string());
                }
                let nid = match entity {
                    Some(id) => id,
                    None => find_nav_grid_entity(&state.world)
                        .ok_or_else(|| "No NavGridComp entity in scene".to_string())?,
                };
                let e = state
                    .world
                    .hecs_entity(nid)
                    .ok_or_else(|| format!("Entity {} not found", nid.0))?;
                let ng = state
                    .world
                    .ecs
                    .get::<&NavGridComp>(e)
                    .map_err(|_| format!("Entity {} has no NavGridComp", nid.0))?;
                let cw = build_gameplay_collision_world(&state.world);
                let res = if ng.runtime.width > 0 && ng.runtime.depth > 0 {
                    ng.find_path(&cw, Vec3::from(from), Vec3::from(to), avoid_hazards)
                } else {
                    let mut tmp = (*ng).clone();
                    tmp.bake_full(&cw);
                    tmp.find_path(&cw, Vec3::from(from), Vec3::from(to), avoid_hazards)
                };
                serde_json::to_value(res).map_err(|e| e.to_string())
            }
            EngineQuery::CharInspect { entity } => {
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let cc = state
                    .world
                    .ecs
                    .get::<&CharacterControllerComp>(e)
                    .map_err(|_| format!("Entity {} has no CharacterControllerComp", entity.0))?;
                let pos = state
                    .world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0.transform_point3(Vec3::ZERO).to_array())
                    .unwrap_or([0.0; 3]);
                Ok(serde_json::json!({
                    "entity": entity.0,
                    "pos": pos,
                    "enabled": cc.enabled,
                    "control_mode": cc.control_mode,
                    "snapshot": cc.inspect_snapshot(),
                }))
            }
            EngineQuery::TriggerInspect { entity } => {
                if let Some(tid) = entity {
                    let e = state
                        .world
                        .hecs_entity(tid)
                        .ok_or_else(|| format!("Entity {} not found", tid.0))?;
                    let tv = state
                        .world
                        .ecs
                        .get::<&TriggerVolumeComp>(e)
                        .map_err(|_| format!("Entity {} has no TriggerVolumeComp", tid.0))?;
                    Ok(serde_json::json!({
                        "entity": tid.0,
                        "enabled": tv.enabled,
                        "shape": tv.shape,
                        "filter_tags": tv.filter_tags,
                        "snapshot": tv.inspect_snapshot(),
                    }))
                } else {
                    let mut list = Vec::new();
                    for &id in state.world.entity_ids() {
                        if let Some(e) = state.world.hecs_entity(id) {
                            if let Ok(tv) = state.world.ecs.get::<&TriggerVolumeComp>(e) {
                                let name = state
                                    .world
                                    .entity_summary(id)
                                    .map(|s| s.name)
                                    .unwrap_or_default();
                                list.push(serde_json::json!({
                                    "entity": id.0,
                                    "name": name,
                                    "enabled": tv.enabled,
                                    "shape": tv.shape,
                                    "filter_tags": tv.filter_tags,
                                    "snapshot": tv.inspect_snapshot(),
                                }));
                            }
                        }
                    }
                    Ok(serde_json::Value::Array(list))
                }
            }
            EngineQuery::AudioInspect => {
                // Offline headless fallback returns scene audio component summary (live EngineHost returns full AudioTelemetrySnapshot)
                let mut sources = 0usize;
                let mut rooms = 0usize;
                let mut listeners = 0usize;
                let mut bank_info = None;
                for &id in state.world.entity_ids() {
                    if let Some(e) = state.world.hecs_entity(id) {
                        if state.world.ecs.get::<&AudioSourceComp>(e).is_ok() {
                            sources += 1;
                        }
                        if state.world.ecs.get::<&AudioRoomComp>(e).is_ok() {
                            rooms += 1;
                        }
                        if state.world.ecs.get::<&AudioListenerComp>(e).is_ok() {
                            listeners += 1;
                        }
                        if bank_info.is_none() {
                            if let Ok(b) = state.world.ecs.get::<&AudioBankComp>(e) {
                                bank_info = Some(serde_json::json!({
                                    "backend_preference": b.backend_preference,
                                    "soundbanks_root": b.soundbanks_root,
                                    "preload_banks": b.preload_banks,
                                    "bus_count": b.bus_layout.buses.len(),
                                    "event_map_count": b.event_map.len(),
                                }));
                            }
                        }
                    }
                }
                Ok(serde_json::json!({
                    "mode": "offline_scene",
                    "listeners": listeners,
                    "sources": sources,
                    "rooms": rooms,
                    "bank": bank_info,
                }))
            }
            EngineQuery::AudioParseWwiseManifest { path } => {
                let m = engine_audio::WwiseManifest::load_from_path(std::path::Path::new(&path))?;
                serde_json::to_value(m).map_err(|e| e.to_string())
            }
            EngineQuery::ScriptLogs { .. } => Ok(serde_json::json!([])),
        }
    }
}

fn apply_single_command(
    state: &mut EngineState,
    cmd: EngineCommand,
    preset_loader: Option<&(dyn Fn(&str) -> Option<GameWorld> + Send + Sync)>,
    validation: engine_ecs::validation::ValidationMode,
) -> Result<(DirtyFlags, Option<EntityId>, bool), String> {
    match cmd {
        EngineCommand::LoadPreset { name } => {
            let loader = preset_loader.ok_or_else(|| {
                format!(
                    "Preset '{name}' cannot be loaded because no sample preset pack is registered in this runtime"
                )
            })?;
            let world = loader(&name).ok_or_else(|| format!("Unknown preset '{name}'"))?;
            state.bake_resolution = world.meta.default_res;
            state.settings.background_srgb = world.meta.background;
            if let Some(ref p) = world.meta.default_palette {
                if let Some(idx) = state
                    .palettes
                    .iter()
                    .position(|x| x.name.eq_ignore_ascii_case(p))
                {
                    state.selected_palette = idx;
                }
            }
            state.world = world;
            Ok((
                DirtyFlags::REBAKE_SDF | DirtyFlags::UPDATE_PALETTE | DirtyFlags::FRAME_CAMERA,
                None,
                true,
            ))
        }
        EngineCommand::LoadSceneDoc { doc, reframe } => {
            state.bake_resolution = doc.meta.default_res;
            state.settings.background_srgb = doc.meta.background;
            if let Some(ref p) = doc.meta.default_palette {
                if let Some(idx) = state
                    .palettes
                    .iter()
                    .position(|x| x.name.eq_ignore_ascii_case(p))
                {
                    state.selected_palette = idx;
                }
            }
            state.world = doc.to_world();
            let mut dirty = DirtyFlags::REBAKE_SDF | DirtyFlags::UPDATE_PALETTE;
            if reframe {
                dirty |= DirtyFlags::FRAME_CAMERA;
            }
            Ok((dirty, None, true))
        }
        EngineCommand::SpawnEntity { blueprint } => {
            let id = state
                .world
                .try_spawn_blueprint(blueprint, validation)
                .map_err(|d| d.to_tagged_string())?;
            let is_pure_non_geom = is_pure_light_or_camera_leaf(&state.world, id);
            let dirty = if is_pure_non_geom {
                DirtyFlags::TRANSFORMS
            } else {
                DirtyFlags::REBAKE_SDF
            };
            Ok((dirty, Some(id), true))
        }
        EngineCommand::PatchEntity { id, patch } => {
            let was_csg_child = state.world.has_csg_group_parent(id);
            let is_external = state
                .world
                .hecs_entity(id)
                .map(|e| {
                    state
                        .world
                        .ecs
                        .get::<&engine_ecs::components::SplatAssetRefComp>(e)
                        .is_ok()
                })
                .unwrap_or(false);
            let has_active_paint = state
                .world
                .hecs_entity(id)
                .map(|e| {
                    state
                        .world
                        .ecs
                        .get::<&SplatPaintLayerComp>(e)
                        .ok()
                        .map(|l| l.has_active_paint())
                        .unwrap_or(false)
                })
                .unwrap_or(false);
            let is_pure_light_or_cam = is_pure_light_or_camera_leaf(&state.world, id);
            let prev_mat = state.world.hecs_entity(id).and_then(|e| {
                state
                    .world
                    .ecs
                    .get::<&PixelMaterialComp>(e)
                    .ok()
                    .map(|m| (*m).clone())
            });
            let patch_material = if patch.merge_components {
                match (patch.components.get("material"), &prev_mat) {
                    (Some(Some(val)), Some(old_m)) => {
                        let mut merged = serde_json::to_value(old_m).unwrap_or_default();
                        engine_ecs::validation::apply_merge_patch(&mut merged, val);
                        Some(serde_json::from_value::<PixelMaterialComp>(merged).ok())
                    }
                    _ => patch.get_patch::<PixelMaterialComp>("material"),
                }
            } else {
                patch.get_patch::<PixelMaterialComp>("material")
            };
            let external_painted_meta_changed = is_external
                && has_active_paint
                && match (&patch_material, &prev_mat) {
                    (Some(Some(new_m)), Some(old_m)) => {
                        new_m.color != old_m.color
                            || new_m.tint_override != old_m.tint_override
                            || new_m.ramp_id != old_m.ramp_id
                            || new_m.footprint != old_m.footprint
                            || new_m.outline_group_id != old_m.outline_group_id
                            || (new_m.opacity - old_m.opacity).abs() > 1e-6
                    }
                    (Some(Some(_)), None) | (Some(None), Some(_)) => true,
                    _ => false,
                };
            let mat_only_gpu_update = if external_painted_meta_changed {
                false
            } else {
                match (&patch_material, &prev_mat) {
                    (Some(Some(new_m)), Some(old_m)) => {
                        !new_m.requires_cpu_rebake(old_m, is_external)
                    }
                    (Some(Some(_)), None) => is_external,
                    (Some(None), _) => is_external,
                    (None, _) => false,
                }
            };
            let material_needs_rebake =
                patch.has_component_key("material") && !mat_only_gpu_update;
            let non_mat_transform_or_parent = patch.transform.is_some()
                || patch.active.is_some()
                || patch.parent.is_some();
            let prev_skel = state.world.hecs_entity(id).and_then(|e| {
                state
                    .world
                    .ecs
                    .get::<&SkeletonComp>(e)
                    .ok()
                    .map(|s| (*s).clone())
            });
            let patch_skeleton = patch.get_patch::<SkeletonComp>("skeleton");
            let skeleton_needs_rebake = match (&patch_skeleton, &prev_skel) {
                (Some(Some(new_s)), Some(old_s)) => {
                    new_s.skinned != old_s.skinned
                        || (new_s.skinned
                            && (new_s.rig.weight_zones != old_s.rig.weight_zones
                                || new_s.rig.bones.len() != old_s.rig.bones.len()
                                || new_s.rig.bones.iter().zip(old_s.rig.bones.iter()).any(|(a, b)| {
                                    a.name != b.name
                                        || a.parent != b.parent
                                        || a.rest_pos != b.rest_pos
                                        || a.rest_rot_deg != b.rest_rot_deg
                                        || a.rest_scale != b.rest_scale
                                })))
                }
                (Some(Some(new_s)), None) => new_s.skinned,
                (Some(None), Some(old_s)) => old_s.skinned,
                _ => false,
            };
            // Open-ECS dynamic classification via ComponentRegistry metadata!
            let other_geom_or_phys_changed = patch.components.keys().any(|key| {
                if key == "material" || key == "skeleton" {
                    return false;
                }
                state
                    .world
                    .registry
                    .get(key)
                    .map(|c| c.meta().triggers_asset_rebuild)
                    .unwrap_or(false)
            });
            let geometry_or_physics_changed =
                other_geom_or_phys_changed || material_needs_rebake || skeleton_needs_rebake;
            let render_instance_changed =
                non_mat_transform_or_parent || mat_only_gpu_update;
            let volume_changed = patch.has_component_key("volume");
            let any_light_or_cam_changed = patch.components.keys().any(|k| {
                matches!(
                    k.as_str(),
                    "directional_light"
                        | "point_light"
                        | "spot_light"
                        | "rect_light"
                        | "sky_light"
                        | "camera"
                        | "volume"
                )
            });
            let skeleton_only_non_spatial = match (&patch_skeleton, &prev_skel) {
                (Some(Some(new_s)), Some(old_s)) => {
                    !skeleton_needs_rebake
                        && new_s.skin_mode == old_s.skin_mode
                        && new_s.quantize_fps == old_s.quantize_fps
                        && new_s.rig.bones == old_s.rig.bones
                        && new_s.rig.sockets == old_s.rig.sockets
                        && new_s.ik_targets == old_s.ik_targets
                        && new_s.aim_constraints == old_s.aim_constraints
                }
                _ => false,
            };
            let spatial_rig_or_socket_changed = patch.has_component_key("bone_socket")
                || (patch.has_component_key("skeleton")
                    && !skeleton_needs_rebake
                    && !skeleton_only_non_spatial);
            let any_non_spatial_comp = patch.components.keys().any(|k| {
                if k == "material" || k == "skeleton" || k == "bone_socket" || k == "volume" {
                    return false;
                }
                !matches!(
                    k.as_str(),
                    "directional_light"
                        | "point_light"
                        | "spot_light"
                        | "rect_light"
                        | "sky_light"
                        | "camera"
                ) && !state
                    .world
                    .registry
                    .get(k)
                    .map(|c| c.meta().triggers_asset_rebuild)
                    .unwrap_or(false)
            });
            let non_spatial_gameplay_only_patch = !geometry_or_physics_changed
                && !render_instance_changed
                && !any_light_or_cam_changed
                && !spatial_rig_or_socket_changed
                && (any_non_spatial_comp || skeleton_only_non_spatial);
            state
                .world
                .try_patch_entity_with_mode(id, patch, validation)
                .map_err(|d| d.to_tagged_string())?;
            let is_csg_child = state.world.has_csg_group_parent(id);
            let dirty = if non_spatial_gameplay_only_patch {
                // Pure GAS / Script / AnimPlayer authoring edit: ZERO rebake, ZERO GPU upload, ZERO MPM reset!
                DirtyFlags::NONE
            } else if !geometry_or_physics_changed
                && spatial_rig_or_socket_changed
                && !render_instance_changed
                && !any_light_or_cam_changed
            {
                // Spatial Skeleton (non-rebake) / BoneSocket attachment edit: refresh transforms & instances, ZERO CPU rebake!
                if !was_csg_child && !is_csg_child {
                    DirtyFlags::TRANSFORMS | DirtyFlags::SYNC_INSTANCES
                } else {
                    DirtyFlags::TRANSFORMS
                }
            } else if !geometry_or_physics_changed
                && is_pure_light_or_cam
                && !was_csg_child
                && !is_csg_child
            {
                // Pure Light / Camera / Volume entity edits: HierarchyStage + O(1) Volume sync (zero rebake, zero MPM reset!)
                if volume_changed {
                    DirtyFlags::TRANSFORMS | DirtyFlags::VOLUMES
                } else {
                    DirtyFlags::TRANSFORMS
                }
            } else if !geometry_or_physics_changed
                && mat_only_gpu_update
                && !non_mat_transform_or_parent
            {
                // Pure GPU material update (even on CSG children!): O(1) 64B MaterialGpu write, zero CPU rebake!
                DirtyFlags::MATERIALS | DirtyFlags::SYNC_INSTANCES
            } else if !geometry_or_physics_changed && !was_csg_child && !is_csg_child {
                let mut f = DirtyFlags::SYNC_INSTANCES | DirtyFlags::TRANSFORMS;
                if mat_only_gpu_update {
                    f |= DirtyFlags::MATERIALS;
                }
                f
            } else {
                DirtyFlags::REBAKE_SDF
            };
            Ok((dirty, Some(id), true))
        }
        EngineCommand::DeleteEntity { id } => {
            let is_pure_non_geom = is_pure_light_or_camera_leaf(&state.world, id);
            state
                .world
                .despawn(id)
                .ok_or_else(|| format!("Entity {} not found", id.0))?;
            let dirty = if is_pure_non_geom {
                DirtyFlags::TRANSFORMS
            } else {
                DirtyFlags::REBAKE_SDF
            };
            Ok((dirty, Some(id), true))
        }
        EngineCommand::RebakeSdf { resolution } => {
            state.bake_resolution = resolution.clamp(DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES);
            Ok((DirtyFlags::REBAKE_SDF, None, true))
        }
        EngineCommand::SetCamera { patch } => {
            patch.apply_to(&mut state.camera);
            Ok((DirtyFlags::NONE, None, true))
        }
        EngineCommand::SetCameraPreset { preset } => {
            match preset {
                CameraPreset::Isometric => state.camera.set_isometric_preset(),
                CameraPreset::Perspective => state.camera.set_perspective_preset(),
                CameraPreset::Front => {
                    state.camera.yaw = 0.0;
                    state.camera.pitch = 0.1;
                }
                CameraPreset::Top => {
                    state.camera.yaw = 0.0;
                    state.camera.pitch = 1.45;
                }
                CameraPreset::Side => {
                    state.camera.yaw = std::f32::consts::FRAC_PI_2;
                    state.camera.pitch = 0.1;
                }
            }
            Ok((DirtyFlags::NONE, None, true))
        }
        EngineCommand::FrameCamera => Ok((DirtyFlags::FRAME_CAMERA, None, false)),
        EngineCommand::SetRenderSettings { patch } => {
            let dirty = patch.apply_to(&mut state.settings);
            Ok((dirty, None, true))
        }
        EngineCommand::SelectPalette { name } => {
            let idx = state
                .palettes
                .iter()
                .position(|p| p.name.eq_ignore_ascii_case(&name))
                .or_else(|| name.parse::<usize>().ok().filter(|&i| i < state.palettes.len()))
                .ok_or_else(|| format!("Palette '{name}' not found"))?;
            state.selected_palette = idx;
            Ok((DirtyFlags::UPDATE_PALETTE, None, true))
        }
        EngineCommand::SetPaletteSwatch { index, rgb } => {
            let pal = &mut state.palettes[state.selected_palette];
            if index >= pal.colors.len() {
                return Err(format!("Swatch index {index} out of range"));
            }
            pal.colors[index] = rgb;
            Ok((DirtyFlags::UPDATE_PALETTE, None, true))
        }
        EngineCommand::SetSimControl { control } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::SetSimControl(control));
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::StepSim { frames, dt } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::StepSim { frames, dt });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::ApplyImpulse {
            pos,
            impulse,
            radius,
        } => {
            state.pending_runtime_hooks.push(RuntimeHook::ApplyImpulse {
                pos,
                impulse,
                radius,
            });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::GasActivateAbility {
            entity,
            ability_id,
            target,
        } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::GasActivateAbility {
                    entity,
                    ability_id,
                    target,
                });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::GasCancelAbilities { entity, tags } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::GasCancelAbilities { entity, tags });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::GasApplyEffect {
            source,
            target,
            effect,
            set_by_caller,
        } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::GasApplyEffect {
                    source,
                    target,
                    effect,
                    set_by_caller,
                });
            Ok((DirtyFlags::NONE, Some(target), false))
        }
        EngineCommand::GasAddTag { entity, tag } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::GasAddTag { entity, tag });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::GasRemoveTag { entity, tag } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::GasRemoveTag { entity, tag });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::GasSendEvent { event } => {
            let tid = EntityId(event.target);
            state
                .pending_runtime_hooks
                .push(RuntimeHook::GasSendEvent { event });
            Ok((DirtyFlags::NONE, Some(tid), false))
        }
        EngineCommand::ScriptReload { module } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::ScriptReload { module });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::AnimPlay {
            entity,
            clip_or_state,
            crossfade,
        } => {
            state.pending_runtime_hooks.push(RuntimeHook::AnimPlay {
                entity,
                clip_or_state,
                crossfade,
            });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::AnimPlayLayer {
            entity,
            layer_name,
            clip_name,
            mask,
            mode,
            blend_in,
            blend_out,
            looping,
        } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::AnimPlayLayer {
                    entity,
                    layer_name,
                    clip_name,
                    mask,
                    mode,
                    blend_in,
                    blend_out,
                    looping,
                });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::AnimSetParam {
            entity,
            param,
            value,
        } => {
            state.pending_runtime_hooks.push(RuntimeHook::AnimSetParam {
                entity,
                param,
                value,
            });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::AnimScrub {
            entity,
            clip_or_state,
            time,
        } => {
            state.pending_runtime_hooks.push(RuntimeHook::AnimScrub {
                entity,
                clip_or_state,
                time,
            });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::TerrainGenerate { entity, config } => {
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut tc = state
                    .world
                    .ecs
                    .get::<&mut TerrainComp>(e)
                    .map_err(|_| format!("Entity {} has no TerrainComp", entity.0))?;
                tc.regenerate(config);
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::TerrainBrushStroke { entity, op } => {
            if !op.center_xz[0].is_finite()
                || !op.center_xz[1].is_finite()
                || !op.radius.is_finite()
                || op.radius <= 0.0
                || !op.strength.is_finite()
                || op.strength <= 0.0
                || !op.terrace_step.is_finite()
                || op.terrace_step <= 0.0
                || !op.flow_vec[0].is_finite()
                || !op.flow_vec[1].is_finite()
                || op.target_height.is_some_and(|h| !h.is_finite())
            {
                return Err(
                    "Invalid TerrainBrushStroke parameters (must be finite with radius > 0, strength > 0, terrace_step > 0)"
                        .to_string(),
                );
            }
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut tc = state
                    .world
                    .ecs
                    .get::<&mut TerrainComp>(e)
                    .map_err(|_| format!("Entity {} has no TerrainComp", entity.0))?;
                tc.apply_brush_local(&op);
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::TerrainAddSpline { entity, spline } => {
            if spline.points_xz.len() < 2
                || spline
                    .points_xz
                    .iter()
                    .any(|p| !p[0].is_finite() || !p[1].is_finite())
                || !spline.width.is_finite()
                || spline.width <= 0.0
                || !spline.falloff.is_finite()
                || spline.falloff < 0.0
                || !spline.depth.is_finite()
                || !spline.flow_speed.is_finite()
                || spline.flow_speed < 0.0
            {
                return Err(
                    "Invalid TerrainAddSpline parameters (requires >= 2 finite points, width > 0, falloff >= 0, flow_speed >= 0)"
                        .to_string(),
                );
            }
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut tc = state
                    .world
                    .ecs
                    .get::<&mut TerrainComp>(e)
                    .map_err(|_| format!("Entity {} has no TerrainComp", entity.0))?;
                tc.splines.push(spline);
                tc.reset_runtime_state();
                tc.ensure_grid();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::SplineSetPoints {
            entity,
            mut points,
            closed,
        } => {
            if points.len() < 2 || points.len() > engine_curve::MAX_SPLINE_POINTS {
                return Err(format!(
                    "SplineSetPoints requires 2..={} points (got {})",
                    engine_curve::MAX_SPLINE_POINTS,
                    points.len()
                ));
            }
            for p in &mut points {
                p.sanitize();
            }
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut sp = state
                    .world
                    .ecs
                    .get::<&mut engine_curve::SplineComp>(e)
                    .map_err(|_| format!("Entity {} has no SplineComp", entity.0))?;
                sp.spline.points = points;
                if let Some(c) = closed {
                    sp.spline.closed = c;
                }
                sp.sanitize();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::SplineAddPoint {
            entity,
            mut point,
            index,
        } => {
            point.sanitize();
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut sp = state
                    .world
                    .ecs
                    .get::<&mut engine_curve::SplineComp>(e)
                    .map_err(|_| format!("Entity {} has no SplineComp", entity.0))?;
                if sp.spline.points.len() >= engine_curve::MAX_SPLINE_POINTS {
                    return Err("Spline reached MAX_SPLINE_POINTS".into());
                }
                let idx = index.unwrap_or(sp.spline.points.len()).min(sp.spline.points.len());
                sp.spline.points.insert(idx, point);
                sp.sanitize();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::SplineMovePoint {
            entity,
            index,
            pos,
            handle_in,
            handle_out,
            radius,
            width,
            bank_deg,
        } => {
            if !pos.iter().all(|v| v.is_finite()) {
                return Err("SplineMovePoint `pos` must be finite".into());
            }
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut sp = state
                    .world
                    .ecs
                    .get::<&mut engine_curve::SplineComp>(e)
                    .map_err(|_| format!("Entity {} has no SplineComp", entity.0))?;
                let pt = sp
                    .spline
                    .points
                    .get_mut(index)
                    .ok_or_else(|| format!("Spline point index {index} out of range"))?;
                pt.pos = pos;
                if let Some(hi) = handle_in {
                    pt.handle_in = hi;
                }
                if let Some(ho) = handle_out {
                    pt.handle_out = ho;
                }
                if let Some(r) = radius {
                    pt.radius = r;
                }
                if let Some(w) = width {
                    pt.width = w;
                }
                if let Some(b) = bank_deg {
                    pt.bank_deg = b;
                }
                sp.sanitize();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::SplineRemovePoint { entity, index } => {
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut sp = state
                    .world
                    .ecs
                    .get::<&mut engine_curve::SplineComp>(e)
                    .map_err(|_| format!("Entity {} has no SplineComp", entity.0))?;
                if sp.spline.points.len() <= 2 {
                    return Err("Spline must keep at least 2 control points".into());
                }
                if index >= sp.spline.points.len() {
                    return Err(format!("Spline point index {index} out of range"));
                }
                sp.spline.points.remove(index);
                sp.sanitize();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::SplineApplyToTerrain {
            spline_entity,
            terrain_entity,
            kind,
            depth,
            falloff,
            biome_id,
            flow_speed,
        } => {
            let se = state
                .world
                .hecs_entity(spline_entity)
                .ok_or_else(|| format!("Spline entity {} not found", spline_entity.0))?;
            let te = state
                .world
                .hecs_entity(terrain_entity)
                .ok_or_else(|| format!("Terrain entity {} not found", terrain_entity.0))?;
            let s_global = state
                .world
                .ecs
                .get::<&GlobalTransform>(se)
                .map(|g| g.0)
                .unwrap_or(glam::Mat4::IDENTITY);
            let t_global = state
                .world
                .ecs
                .get::<&GlobalTransform>(te)
                .map(|g| g.0)
                .unwrap_or(glam::Mat4::IDENTITY);
            let s_to_t = t_global.inverse() * s_global;
            let mut local_spline = state
                .world
                .ecs
                .get::<&engine_curve::SplineComp>(se)
                .map_err(|_| format!("Entity {} has no SplineComp", spline_entity.0))?
                .spline
                .clone();
            for p in &mut local_spline.points {
                p.pos = s_to_t.transform_point3(glam::Vec3::from(p.pos)).to_array();
                p.handle_in = s_to_t.transform_vector3(glam::Vec3::from(p.handle_in)).to_array();
                p.handle_out = s_to_t.transform_vector3(glam::Vec3::from(p.handle_out)).to_array();
            }
            local_spline.sanitize();
            let pts_xz: Vec<[f32; 2]> = local_spline
                .points
                .iter()
                .map(|p| [p.pos[0], p.pos[2]])
                .collect();
            let avg_w = if local_spline.points.is_empty() {
                1.0
            } else {
                local_spline.points.iter().map(|p| p.width * 0.5).sum::<f32>()
                    / local_spline.points.len() as f32
            };
            let default_biome = match kind {
                engine_terrain::TerrainSplineKind::Road => 1,
                engine_terrain::TerrainSplineKind::River => 5,
                engine_terrain::TerrainSplineKind::Ridge => 2,
            };
            let ts = engine_terrain::TerrainSpline {
                name: format!("Spline_{}", spline_entity.0),
                kind,
                points_xz: pts_xz,
                spline3d: Some(local_spline),
                width: avg_w.clamp(0.1, 12.0),
                falloff: falloff.clamp(0.05, 16.0),
                depth: depth.clamp(-10.0, 10.0),
                biome_id: biome_id.unwrap_or(default_biome),
                flow_speed: flow_speed.unwrap_or(if kind == engine_terrain::TerrainSplineKind::River { 1.8 } else { 0.0 }),
            };
            {
                let mut tc = state
                    .world
                    .ecs
                    .get::<&mut TerrainComp>(te)
                    .map_err(|_| format!("Entity {} has no TerrainComp", terrain_entity.0))?;
                tc.splines.push(ts);
                tc.reset_runtime_state();
                tc.ensure_grid();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(terrain_entity), true))
        }
        EngineCommand::TerrainReclassifyBiomes { entity } => {
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut tc = state
                    .world
                    .ecs
                    .get::<&mut TerrainComp>(e)
                    .map_err(|_| format!("Entity {} has no TerrainComp", entity.0))?;
                tc.reclassify_biomes();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::TerrainAddTrail {
            pos_xz,
            channel,
            radius,
            strength,
        } => {
            if !pos_xz[0].is_finite()
                || !pos_xz[1].is_finite()
                || !radius.is_finite()
                || radius <= 0.0
                || !strength.is_finite()
                || strength <= 0.0
            {
                return Err(
                    "Invalid TerrainAddTrail parameters (pos_xz must be finite, radius > 0, strength > 0)"
                        .to_string(),
                );
            }
            state
                .pending_runtime_hooks
                .push(RuntimeHook::TerrainAddTrail {
                    pos_xz,
                    channel,
                    radius,
                    strength,
                });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::PcgCompileWorld {
            recipe,
            seed_chemistry,
            replace_world,
        } => {
            let clean = recipe.sanitized();
            let plan = engine_pcg::compile_world_recipe(&clean);
            if replace_world {
                let mut new_world = GameWorld::new(engine_ecs::world::SceneMeta {
                    name: clean.name.clone(),
                    default_res: 0.12,
                    default_palette: Some("Endesga-32".into()),
                    background: [0.16, 0.25, 0.40],
                });
                let _ = new_world.spawn_blueprint(
                    EntityBlueprint {
                        name: "PcgController".into(),
                        tags: vec!["pcg".into()],
                        ..Default::default()
                    }
                    .with_comp(
                        "pcg_world",
                        &PcgWorldComp {
                            recipe: clean,
                            auto_compile_on_load: false,
                            last_compiled_hash: plan.recipe_hash,
                        },
                    ),
                );
                let rec = spawn_compiled_world_plan(&mut new_world, &plan, seed_chemistry);
                new_world.spawn_blueprint(
                    EntityBlueprint {
                        name: "SunLight".into(),
                        tags: vec!["light".into(), "sun".into()],
                        transform: Transform {
                            pos: [6.0, 9.0, 4.5],
                            rot_deg: [-44.0, 36.0, 0.0],
                            scale: [1.0; 3],
                        },
                        ..Default::default()
                    }
                    .with_comp("directional_light", &DirectionalLightComp::default()),
                );
                new_world.spawn_blueprint(
                    EntityBlueprint {
                        name: "MainCamera".into(),
                        tags: vec!["camera".into(), "main".into()],
                        transform: Transform {
                            pos: [10.8, 9.8, 11.4],
                            rot_deg: [-35.0, 43.0, 0.0],
                            scale: [1.0; 3],
                        },
                        ..Default::default()
                    }
                    .with_comp(
                        "camera",
                        &CameraComp {
                            projection: engine_core::camera::ProjectionMode::Orthographic,
                            fov_y_deg: 40.0,
                            ortho_half_height: 6.5,
                            near: 0.1,
                            far: 140.0,
                            focus_distance: 16.0,
                            is_primary: true,
                            ..Default::default()
                        },
                    ),
                );
                new_world.rebuild_children_and_transforms();
                state.world = new_world;
                Ok((
                    DirtyFlags::REBAKE_SDF | DirtyFlags::FRAME_CAMERA,
                    Some(rec.terrain_id),
                    true,
                ))
            } else {
                let rec = spawn_compiled_world_plan(&mut state.world, &plan, seed_chemistry);
                Ok((DirtyFlags::REBAKE_SDF, Some(rec.terrain_id), true))
            }
        }
        EngineCommand::ChemistryInject {
            entity,
            pos_xz,
            radius,
            element,
            strength,
            edit_persistent,
        } => {
            if !pos_xz[0].is_finite()
                || !pos_xz[1].is_finite()
                || !radius.is_finite()
                || radius <= 0.0
                || !strength.is_finite()
                || strength <= 0.0
            {
                return Err(
                    "Invalid ChemistryInject parameters (pos_xz finite, radius > 0, strength > 0)"
                        .to_string(),
                );
            }
            if edit_persistent {
                let cid = match entity {
                    Some(id) => id,
                    None => find_chemistry_entity(&state.world)
                        .ok_or_else(|| "No EnvironmentFieldComp entity in scene".to_string())?,
                };
                let e = state
                    .world
                    .hecs_entity(cid)
                    .ok_or_else(|| format!("Entity {} not found", cid.0))?;
                {
                    let mut ef = state
                        .world
                        .ecs
                        .get::<&mut EnvironmentFieldComp>(e)
                        .map_err(|_| format!("Entity {} has no EnvironmentFieldComp", cid.0))?;
                    let grid = ef.ensure_grid();
                    grid.inject(pos_xz[0], pos_xz[1], radius, element, strength);
                    ef.commit_overrides_from_grid();
                    ef.dirty_texture = true;
                }
                Ok((DirtyFlags::TRANSFORMS, Some(cid), true))
            } else {
                state
                    .pending_runtime_hooks
                    .push(RuntimeHook::ChemistryInject {
                        entity,
                        pos_xz,
                        radius,
                        element,
                        strength,
                    });
                Ok((DirtyFlags::NONE, entity, false))
            }
        }
        EngineCommand::ChemistryStep {
            steps,
            dt,
            edit_persistent,
        } => {
            if steps == 0 || steps > 2000 {
                return Err(format!("ChemistryStep steps must be in 1..=2000 (got {steps})"));
            }
            if let Some(d) = dt {
                if !d.is_finite() || d <= 0.0 || d > 1.0 {
                    return Err(format!("ChemistryStep dt must be finite in (0, 1] (got {d})"));
                }
            }
            if edit_persistent {
                let cid = find_chemistry_entity(&state.world)
                    .ok_or_else(|| "No EnvironmentFieldComp entity in scene".to_string())?;
                let e = state
                    .world
                    .hecs_entity(cid)
                    .ok_or_else(|| format!("Entity {} not found", cid.0))?;
                let step_dt = dt.unwrap_or(1.0 / 30.0);
                {
                    let mut ef = state
                        .world
                        .ecs
                        .get::<&mut EnvironmentFieldComp>(e)
                        .map_err(|_| format!("Entity {} has no EnvironmentFieldComp", cid.0))?;
                    let grid = ef.ensure_grid();
                    for _ in 0..steps {
                        let _ = step_environment_field(grid, step_dt);
                    }
                    ef.commit_overrides_from_grid();
                    ef.dirty_texture = true;
                }
                Ok((DirtyFlags::TRANSFORMS, Some(cid), true))
            } else {
                state
                    .pending_runtime_hooks
                    .push(RuntimeHook::ChemistryStep { steps, dt });
                Ok((DirtyFlags::NONE, None, false))
            }
        }
        EngineCommand::DestructCarve {
            entity,
            world_center,
            radius,
            power,
        } => {
            if !world_center.iter().all(|v| v.is_finite())
                || !radius.is_finite()
                || radius <= 0.0
                || !power.is_finite()
                || power <= 0.0
            {
                return Err(
                    "Invalid DestructCarve parameters (finite center, radius > 0, power > 0)"
                        .to_string(),
                );
            }
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let global = state
                .world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            let inv = if global.is_finite() && global.determinant().abs() > 1e-8 {
                global.inverse()
            } else {
                Mat4::IDENTITY
            };
            let local_c = inv.transform_point3(Vec3::from(world_center));
            let avg_scale = ((global.x_axis.truncate().length()
                + global.y_axis.truncate().length()
                + global.z_axis.truncate().length())
                / 3.0)
                .max(1e-3);
            let local_r = radius / avg_scale;
            {
                let mut dv = state
                    .world
                    .ecs
                    .get::<&mut DestructibleVoxelComp>(e)
                    .map_err(|_| format!("Entity {} has no DestructibleVoxelComp", entity.0))?;
                let _ = dv.carve_sphere(local_c, local_r, power);
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::DestructBlast {
            entity,
            world_center,
            radius,
            power,
            edit_persistent,
        } => {
            if !world_center.iter().all(|v| v.is_finite())
                || !radius.is_finite()
                || radius <= 0.0
                || !power.is_finite()
                || power <= 0.0
            {
                return Err(
                    "Invalid DestructBlast parameters (finite center, radius > 0, power > 0)"
                        .to_string(),
                );
            }
            if edit_persistent {
                let targets: Vec<EntityId> = match entity {
                    Some(id) => {
                        let e = state
                            .world
                            .hecs_entity(id)
                            .ok_or_else(|| format!("Entity {} not found", id.0))?;
                        if state.world.ecs.get::<&DestructibleVoxelComp>(e).is_err() {
                            return Err(format!(
                                "Entity {} has no DestructibleVoxelComp",
                                id.0
                            ));
                        }
                        vec![id]
                    }
                    None => state
                        .world
                        .entity_ids()
                        .iter()
                        .copied()
                        .filter(|&id| {
                            state.world.is_effective_active(id)
                                && state
                                    .world
                                    .hecs_entity(id)
                                    .map(|e| {
                                        state.world.ecs.get::<&DestructibleVoxelComp>(e).is_ok()
                                    })
                                    .unwrap_or(false)
                        })
                        .collect(),
                };
                if targets.is_empty() {
                    return Err("No active DestructibleVoxelComp entity found".to_string());
                }
                let mut affected = None;
                for tid in targets {
                    let Some(e) = state.world.hecs_entity(tid) else {
                        continue;
                    };
                    let global = state
                        .world
                        .ecs
                        .get::<&GlobalTransform>(e)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    let inv = if global.is_finite() && global.determinant().abs() > 1e-8 {
                        global.inverse()
                    } else {
                        Mat4::IDENTITY
                    };
                    let local_c = inv.transform_point3(Vec3::from(world_center));
                    let avg_scale = ((global.x_axis.truncate().length()
                        + global.y_axis.truncate().length()
                        + global.z_axis.truncate().length())
                        / 3.0)
                        .max(1e-3);
                    let local_r = radius / avg_scale;
                    if let Ok(mut dv) = state.world.ecs.get::<&mut DestructibleVoxelComp>(e) {
                        let res = dv.carve_sphere(local_c, local_r, power);
                        if res.removed_count > 0 {
                            affected = Some(tid);
                        }
                    }
                }
                Ok((DirtyFlags::REBAKE_SDF, affected.or(entity), true))
            } else {
                state.pending_runtime_hooks.push(RuntimeHook::DestructBlast {
                    entity,
                    world_center,
                    radius,
                    power,
                });
                Ok((DirtyFlags::NONE, entity, false))
            }
        }
        EngineCommand::DestructReset { entity } => {
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            {
                let mut dv = state
                    .world
                    .ecs
                    .get::<&mut DestructibleVoxelComp>(e)
                    .map_err(|_| format!("Entity {} has no DestructibleVoxelComp", entity.0))?;
                dv.reset_damage();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::SplatPaintStroke { entity, op } => {
            validate_paint_op(&op)?;
            let target = resolve_paint_owner(&state.world, entity);
            let e = state
                .world
                .hecs_entity(target)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            if let Ok(mut layer) = state.world.ecs.get::<&mut SplatPaintLayerComp>(e) {
                layer.enabled = true;
                layer.push_op(op);
            } else {
                let mut layer = SplatPaintLayerComp::default();
                layer.push_op(op);
                let _ = state.world.ecs.insert_one(e, layer);
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(target), true))
        }
        EngineCommand::SplatPaintClear { entity } => {
            let target = resolve_paint_owner(&state.world, entity);
            let e = state
                .world
                .hecs_entity(target)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            if let Ok(mut layer) = state.world.ecs.get::<&mut SplatPaintLayerComp>(e) {
                layer.ops.clear();
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(target), true))
        }
        EngineCommand::SplatPaintSetPalette { entity, palette } => {
            validate_paint_palette(&palette)?;
            let target = resolve_paint_owner(&state.world, entity);
            let e = state
                .world
                .hecs_entity(target)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let clamped: Vec<_> = palette
                .into_iter()
                .take(engine_splat::paint::MAX_PAINT_PALETTE)
                .collect();
            if let Ok(mut layer) = state.world.ecs.get::<&mut SplatPaintLayerComp>(e) {
                layer.palette = clamped;
            } else {
                let mut layer = SplatPaintLayerComp::default();
                layer.palette = clamped;
                let _ = state.world.ecs.insert_one(e, layer);
            }
            Ok((DirtyFlags::REBAKE_SDF, Some(target), true))
        }
        EngineCommand::SpriteExtrudeToDestructible { entity } => {
            let e = state
                .world
                .hecs_entity(entity)
                .ok_or_else(|| format!("Entity {} not found", entity.0))?;
            let se = state
                .world
                .ecs
                .get::<&SpriteExtrudeComp>(e)
                .map(|c| (*c).clone())
                .map_err(|_| format!("Entity {} has no SpriteExtrudeComp", entity.0))?;
            let dv = engine_assets::sprite_extrude::sprite_extrude_to_destructible(&se, None)?;
            let _ = state.world.ecs.remove_one::<SpriteExtrudeComp>(e);
            let _ = state.world.ecs.insert_one(e, dv);
            Ok((DirtyFlags::REBAKE_SDF, Some(entity), true))
        }
        EngineCommand::NavBake {
            entity,
            edit_persistent,
        } => {
            if edit_persistent {
                let nid = match entity {
                    Some(id) => id,
                    None => find_nav_grid_entity(&state.world)
                        .ok_or_else(|| "No NavGridComp entity in scene".to_string())?,
                };
                let e = state
                    .world
                    .hecs_entity(nid)
                    .ok_or_else(|| format!("Entity {} not found", nid.0))?;
                let cw = build_gameplay_collision_world(&state.world);
                {
                    let mut ng = state
                        .world
                        .ecs
                        .get::<&mut NavGridComp>(e)
                        .map_err(|_| format!("Entity {} has no NavGridComp", nid.0))?;
                    ng.bake_full(&cw);
                }
                Ok((DirtyFlags::NONE, Some(nid), false))
            } else {
                state
                    .pending_runtime_hooks
                    .push(RuntimeHook::NavBake { entity });
                Ok((DirtyFlags::NONE, entity, false))
            }
        }
        EngineCommand::NavSetGoal {
            entity,
            goal,
            edit_persistent,
        } => {
            validate_nav_goal(&goal)?;
            if edit_persistent {
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                let mut na = state
                    .world
                    .ecs
                    .get::<&mut NavAgentComp>(e)
                    .map_err(|_| format!("Entity {} has no NavAgentComp", entity.0))?;
                na.goal = goal;
                na.reset_runtime();
                Ok((DirtyFlags::NONE, Some(entity), true))
            } else {
                state
                    .pending_runtime_hooks
                    .push(RuntimeHook::NavSetGoal { entity, goal });
                Ok((DirtyFlags::NONE, Some(entity), false))
            }
        }
        EngineCommand::CharMove {
            entity,
            wish_xz,
            jump,
            sprint,
            duration,
        } => {
            if !wish_xz.iter().all(|v| v.is_finite()) {
                return Err("CharMove wish_xz must be finite".to_string());
            }
            let dur = match duration {
                Some(d) => {
                    if !d.is_finite() || d < 0.0 || d > 60.0 {
                        return Err("CharMove duration must be finite in [0, 60]".to_string());
                    }
                    d
                }
                None => 0.0,
            };
            state.pending_runtime_hooks.push(RuntimeHook::CharMove {
                entity,
                wish_xz: [wish_xz[0].clamp(-1.0, 1.0), wish_xz[1].clamp(-1.0, 1.0)],
                jump,
                sprint,
                duration: dur,
            });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::CharTeleport {
            entity,
            pos,
            edit_persistent,
        } => {
            if !pos.iter().all(|v| v.is_finite()) {
                return Err("CharTeleport pos must be finite".to_string());
            }
            if edit_persistent {
                let e = state
                    .world
                    .hecs_entity(entity)
                    .ok_or_else(|| format!("Entity {} not found", entity.0))?;
                if let Ok(mut tr) = state.world.ecs.get::<&mut Transform>(e) {
                    tr.pos = pos;
                } else {
                    return Err(format!("Entity {} has no Transform", entity.0));
                }
                if let Ok(mut cc) = state.world.ecs.get::<&mut CharacterControllerComp>(e) {
                    cc.reset_runtime();
                }
                state.world.rebuild_children_and_transforms();
                Ok((
                    DirtyFlags::TRANSFORMS | DirtyFlags::SYNC_INSTANCES,
                    Some(entity),
                    true,
                ))
            } else {
                state
                    .pending_runtime_hooks
                    .push(RuntimeHook::CharTeleport { entity, pos });
                Ok((DirtyFlags::NONE, Some(entity), false))
            }
        }
        EngineCommand::AudioPostEvent { event, entity, pos } => {
            if event.trim().is_empty() {
                return Err("AudioPostEvent event name cannot be empty".to_string());
            }
            if let Some(p) = pos {
                if !p.iter().all(|v| v.is_finite()) {
                    return Err("AudioPostEvent pos must be finite".to_string());
                }
            }
            state
                .pending_runtime_hooks
                .push(RuntimeHook::AudioPostEvent { event, entity, pos });
            Ok((DirtyFlags::NONE, entity, false))
        }
        EngineCommand::AudioStopAll => {
            state.pending_runtime_hooks.push(RuntimeHook::AudioStopAll);
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::AudioSetRtpc {
            name,
            value,
            entity,
        } => {
            if name.trim().is_empty() || !value.is_finite() {
                return Err("AudioSetRtpc requires non-empty name and finite value".to_string());
            }
            state.pending_runtime_hooks.push(RuntimeHook::AudioSetRtpc {
                name,
                value,
                entity,
            });
            Ok((DirtyFlags::NONE, entity, false))
        }
        EngineCommand::AudioSetSwitch {
            group,
            state: sw_state,
            entity,
        } => {
            if group.trim().is_empty() || sw_state.trim().is_empty() {
                return Err("AudioSetSwitch requires non-empty group and state".to_string());
            }
            state
                .pending_runtime_hooks
                .push(RuntimeHook::AudioSetSwitch {
                    group,
                    state: sw_state,
                    entity,
                });
            Ok((DirtyFlags::NONE, Some(entity), false))
        }
        EngineCommand::AudioSetState {
            group,
            state: st_val,
        } => {
            if group.trim().is_empty() || st_val.trim().is_empty() {
                return Err("AudioSetState requires non-empty group and state".to_string());
            }
            state.pending_runtime_hooks.push(RuntimeHook::AudioSetState {
                group,
                state: st_val,
            });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::AudioLoadBank { bank } => {
            if bank.trim().is_empty() {
                return Err("AudioLoadBank bank name cannot be empty".to_string());
            }
            state
                .pending_runtime_hooks
                .push(RuntimeHook::AudioLoadBank { bank });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::AudioUnloadBank { bank } => {
            if bank.trim().is_empty() {
                return Err("AudioUnloadBank bank name cannot be empty".to_string());
            }
            state
                .pending_runtime_hooks
                .push(RuntimeHook::AudioUnloadBank { bank });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::AudioBusSet {
            bus,
            volume_db,
            mute,
            solo,
            bypass_fx,
        } => {
            if bus.trim().is_empty() {
                return Err("AudioBusSet bus name cannot be empty".to_string());
            }
            if volume_db.is_some_and(|v| !v.is_finite()) {
                return Err("AudioBusSet volume_db must be finite".to_string());
            }
            state.pending_runtime_hooks.push(RuntimeHook::AudioBusSet {
                bus,
                volume_db,
                mute,
                solo,
                bypass_fx,
            });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::AudioSwitchBackend { backend } => {
            state
                .pending_runtime_hooks
                .push(RuntimeHook::AudioSwitchBackend { backend });
            Ok((DirtyFlags::NONE, None, false))
        }
        EngineCommand::Undo { .. }
        | EngineCommand::Redo { .. }
        | EngineCommand::Checkpoint { .. }
        | EngineCommand::Rollback { .. } => {
            Err("History meta-commands cannot be nested inside a multi-command batch".to_string())
        }
    }
}

fn resolve_paint_owner(world: &GameWorld, entity: EntityId) -> EntityId {
    if world.has_csg_group_parent(entity) {
        if let Some(pid) = world.parent_of(entity) {
            return pid;
        }
    }
    entity
}

fn find_nav_grid_entity(world: &GameWorld) -> Option<EntityId> {
    world.entity_ids().iter().copied().find(|&id| {
        world.is_effective_active(id)
            && world
                .hecs_entity(id)
                .map(|e| world.ecs.get::<&NavGridComp>(e).is_ok())
                .unwrap_or(false)
    })
}

fn validate_nav_goal(goal: &NavGoal) -> Result<(), String> {
    match goal {
        NavGoal::Idle => Ok(()),
        NavGoal::Point { pos } => {
            if !pos.iter().all(|v| v.is_finite()) {
                return Err("NavGoal::Point pos must be finite".to_string());
            }
            Ok(())
        }
        NavGoal::FollowEntity {
            repath_distance, ..
        } => {
            if !repath_distance.is_finite() || *repath_distance <= 0.0 {
                return Err("NavGoal::FollowEntity repath_distance must be finite and > 0".to_string());
            }
            Ok(())
        }
        NavGoal::Patrol {
            waypoints,
            wait_seconds,
            ..
        } => {
            const MAX_PATROL_WAYPOINTS: usize = 256;
            if waypoints.len() > MAX_PATROL_WAYPOINTS {
                return Err(format!(
                    "NavGoal::Patrol exceeds maximum {MAX_PATROL_WAYPOINTS} waypoints (got {})",
                    waypoints.len()
                ));
            }
            if !wait_seconds.is_finite() || *wait_seconds < 0.0 {
                return Err("NavGoal::Patrol wait_seconds must be finite and >= 0".to_string());
            }
            for (i, wp) in waypoints.iter().enumerate() {
                if !wp.iter().all(|v| v.is_finite()) {
                    return Err(format!("NavGoal::Patrol waypoint[{i}] must be finite"));
                }
            }
            Ok(())
        }
        NavGoal::FollowSpline { lookahead_dist, .. } => {
            if !lookahead_dist.is_finite() || *lookahead_dist <= 0.0 {
                return Err("NavGoal::FollowSpline lookahead_dist must be finite and > 0".to_string());
            }
            Ok(())
        }
    }
}

fn validate_paint_palette(palette: &[engine_splat::paint::PaintMaterialPreset]) -> Result<(), String> {
    if palette.len() > engine_splat::paint::MAX_PAINT_PALETTE {
        return Err(format!(
            "Paint palette exceeds maximum {} slots (got {})",
            engine_splat::paint::MAX_PAINT_PALETTE,
            palette.len()
        ));
    }
    for (i, p) in palette.iter().enumerate() {
        let vals = [
            p.metallic,
            p.roughness,
            p.specular,
            p.emissive_intensity,
            p.emissive_color[0],
            p.emissive_color[1],
            p.emissive_color[2],
            p.clearcoat,
            p.clearcoat_roughness,
            p.subsurface_opacity,
        ];
        if !vals.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "PaintMaterialPreset[{i}] '{}' contains non-finite float values",
                p.name
            ));
        }
    }
    Ok(())
}

fn validate_paint_op(op: &engine_splat::paint::PaintOp) -> Result<(), String> {
    use engine_splat::paint::{MAX_PAINT_DABS_PER_STROKE, PaintOp};
    match op {
        PaintOp::Stroke { dabs, style } => {
            if dabs.is_empty() {
                return Err("PaintOp::Stroke requires at least 1 dab".to_string());
            }
            if dabs.len() > MAX_PAINT_DABS_PER_STROKE {
                return Err(format!(
                    "PaintOp::Stroke exceeds maximum {MAX_PAINT_DABS_PER_STROKE} dabs (got {})",
                    dabs.len()
                ));
            }
            if !style.opacity.is_finite()
                || style.opacity < 0.0
                || !style.hardness.is_finite()
                || !style.normal_cone_cos.is_finite()
            {
                return Err(
                    "Invalid PaintStrokeStyle parameters (must be finite, opacity >= 0)".to_string(),
                );
            }
            for dab in dabs {
                if !dab.pos.iter().all(|v| v.is_finite())
                    || !dab.normal.iter().all(|v| v.is_finite())
                    || !dab.radius.is_finite()
                    || dab.radius <= 0.0
                {
                    return Err(
                        "Invalid PaintDab parameters (finite pos/normal, radius > 0)".to_string(),
                    );
                }
            }
            Ok(())
        }
        PaintOp::ProjectionDecal {
            origin,
            right,
            up,
            forward,
            half_extents,
            normal_fade_cos,
            source_uri,
            builtin_stamp,
            opacity,
            ..
        } => {
            if !origin.iter().all(|v| v.is_finite())
                || !right.iter().all(|v| v.is_finite())
                || !up.iter().all(|v| v.is_finite())
                || !forward.iter().all(|v| v.is_finite())
                || Vec3::from(*right).length_squared() < 1e-6
                || Vec3::from(*up).length_squared() < 1e-6
                || Vec3::from(*forward).length_squared() < 1e-6
                || !half_extents.iter().all(|v| v.is_finite() && *v > 0.0)
                || !normal_fade_cos.is_finite()
                || !opacity.is_finite()
                || *opacity < 0.0
            {
                return Err(
                    "Invalid ProjectionDecal parameters (non-zero finite axes, half_extents > 0, opacity >= 0)"
                        .to_string(),
                );
            }
            let has_non_blank_uri = source_uri
                .as_deref()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            if !has_non_blank_uri && builtin_stamp.is_none() {
                return Err(
                    "ProjectionDecal requires either a non-empty source_uri or builtin_stamp"
                        .to_string(),
                );
            }
            Ok(())
        }
        PaintOp::SurfaceCoat {
            axis,
            min_dot,
            max_dot,
            min_y,
            max_y,
            opacity,
            noise_strength,
            ..
        } => {
            if !axis.iter().all(|v| v.is_finite())
                || Vec3::from(*axis).length_squared() < 1e-6
                || !min_dot.is_finite()
                || !max_dot.is_finite()
                || min_dot > max_dot
                || !opacity.is_finite()
                || *opacity < 0.0
                || !noise_strength.is_finite()
                || min_y.is_some_and(|v| !v.is_finite())
                || max_y.is_some_and(|v| !v.is_finite())
            {
                return Err(
                    "Invalid SurfaceCoat parameters (non-zero finite axis, min_dot <= max_dot, finite floats)"
                        .to_string(),
                );
            }
            Ok(())
        }
        PaintOp::ProceduralPattern {
            scale,
            opacity,
            anisotropy_boost,
            ..
        } => {
            if !scale.is_finite() || *scale <= 0.0 || !opacity.is_finite() || !anisotropy_boost.is_finite() {
                return Err("Invalid ProceduralPattern parameters".to_string());
            }
            Ok(())
        }
        PaintOp::FlowDirection {
            dabs,
            stroke_dir,
            anisotropy,
            strength,
        } => {
            if dabs.is_empty()
                || !stroke_dir.iter().all(|v| v.is_finite())
                || !anisotropy.is_finite()
                || !strength.is_finite()
            {
                return Err("Invalid FlowDirection parameters".to_string());
            }
            Ok(())
        }
        PaintOp::CropSlice {
            aabb_min,
            aabb_max,
            plane_origin,
            plane_normal,
            ..
        } => {
            if !aabb_min.iter().all(|v| v.is_finite())
                || !aabb_max.iter().all(|v| v.is_finite())
                || !plane_origin.iter().all(|v| v.is_finite())
                || !plane_normal.iter().all(|v| v.is_finite())
            {
                return Err("Invalid CropSlice parameters".to_string());
            }
            Ok(())
        }
        PaintOp::SculptDisplace {
            center,
            radius,
            delta,
            strength,
            ..
        } => {
            if !center.iter().all(|v| v.is_finite())
                || !delta.iter().all(|v| v.is_finite())
                || !radius.is_finite()
                || *radius <= 0.0
                || !strength.is_finite()
            {
                return Err("Invalid SculptDisplace parameters".to_string());
            }
            Ok(())
        }
    }
}

fn is_pure_light_or_camera_leaf(world: &GameWorld, id: EntityId) -> bool {
    world
        .hecs_entity(id)
        .map(|e| {
            let has_geom_or_phys = world
                .registry
                .iter()
                .any(|c| c.meta().triggers_asset_rebuild && c.has(&world.ecs, e));
            !has_geom_or_phys && world.children_of(id).is_empty()
        })
        .unwrap_or(false)
}

fn command_label(cmd: &EngineCommand) -> String {
    match cmd {
        EngineCommand::LoadPreset { name } => format!("Load Preset '{name}'"),
        EngineCommand::LoadSceneDoc { doc, .. } => format!("Load Scene '{}'", doc.meta.name),
        EngineCommand::SpawnEntity { blueprint } => format!("Spawn '{}'", blueprint.name),
        EngineCommand::PatchEntity { id, patch } => {
            if let Some(act) = patch.active {
                format!("Set Active({act}) on #{}", id.0)
            } else if let Some(comp_key) = patch.components.keys().next() {
                let pretty: String = comp_key
                    .split('_')
                    .map(|part| {
                        let mut chars = part.chars();
                        match chars.next() {
                            Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str()),
                            None => String::new(),
                        }
                    })
                    .collect();
                format!("Edit {pretty} on #{}", id.0)
            } else if patch.transform.is_some() {
                format!("Transform Entity #{}", id.0)
            } else {
                format!("Patch Entity #{}", id.0)
            }
        }
        EngineCommand::DeleteEntity { id } => format!("Delete Entity #{}", id.0),
        EngineCommand::RebakeSdf { resolution } => format!("Rebake SDF (res={resolution:.3})"),
        EngineCommand::SetCamera { .. } => "Set Camera".to_string(),
        EngineCommand::SetCameraPreset { preset } => format!("Camera Preset {preset:?}"),
        EngineCommand::FrameCamera => "Frame Camera".to_string(),
        EngineCommand::SetRenderSettings { .. } => "Update Render Style".to_string(),
        EngineCommand::SelectPalette { name } => format!("Select Palette '{name}'"),
        EngineCommand::SetPaletteSwatch { index, .. } => format!("Edit Swatch #{index}"),
        EngineCommand::SetSimControl { control } => format!("Sim {control:?}"),
        EngineCommand::StepSim { frames, .. } => format!("Step Sim ({frames}f)"),
        EngineCommand::ApplyImpulse { .. } => "Apply Physics Impulse".to_string(),
        EngineCommand::GasActivateAbility {
            entity, ability_id, ..
        } => format!("GAS Activate '{ability_id}' on #{}", entity.0),
        EngineCommand::GasCancelAbilities { entity, .. } => {
            format!("GAS Cancel Abilities on #{}", entity.0)
        }
        EngineCommand::GasApplyEffect { target, effect, .. } => {
            format!("GAS Apply '{}' -> #{}", effect.id, target.0)
        }
        EngineCommand::GasAddTag { entity, tag } => {
            format!("GAS +Tag '{}' on #{}", tag.0, entity.0)
        }
        EngineCommand::GasRemoveTag { entity, tag } => {
            format!("GAS -Tag '{}' on #{}", tag.0, entity.0)
        }
        EngineCommand::GasSendEvent { event } => {
            format!("GAS Event '{}' -> #{}", event.tag.0, event.target)
        }
        EngineCommand::ScriptReload { module } => match module {
            Some(m) => format!("Script Reload '{m}'"),
            None => "Script Reload All".to_string(),
        },
        EngineCommand::AnimPlay {
            entity,
            clip_or_state,
            ..
        } => format!("Anim Play '{clip_or_state}' on #{}", entity.0),
        EngineCommand::AnimPlayLayer {
            entity,
            layer_name,
            clip_name,
            ..
        } => format!("Anim Layer '{layer_name}'='{clip_name}' on #{}", entity.0),
        EngineCommand::AnimSetParam { entity, param, .. } => {
            format!("Anim Param '{param}' on #{}", entity.0)
        }
        EngineCommand::AnimScrub { entity, time, .. } => {
            format!("Anim Scrub t={time:.3}s on #{}", entity.0)
        }
        EngineCommand::TerrainGenerate { entity, .. } => {
            format!("Generate Terrain #{}", entity.0)
        }
        EngineCommand::TerrainBrushStroke { entity, op } => {
            format!("Terrain {:?} #{}", op.kind, entity.0)
        }
        EngineCommand::TerrainAddSpline { entity, spline } => {
            format!("Add Terrain {:?} '{}' #{}", spline.kind, spline.name, entity.0)
        }
        EngineCommand::SplineSetPoints { entity, points, .. } => {
            format!("Set Spline Points ({}) #{}", points.len(), entity.0)
        }
        EngineCommand::SplineAddPoint { entity, .. } => {
            format!("Add Spline Point #{}", entity.0)
        }
        EngineCommand::SplineMovePoint { entity, index, .. } => {
            format!("Move Spline Point[{index}] #{}", entity.0)
        }
        EngineCommand::SplineRemovePoint { entity, index } => {
            format!("Remove Spline Point[{index}] #{}", entity.0)
        }
        EngineCommand::SplineApplyToTerrain {
            spline_entity,
            terrain_entity,
            kind,
            ..
        } => {
            format!(
                "Apply Spline #{} ({kind:?}) -> Terrain #{}",
                spline_entity.0, terrain_entity.0
            )
        }
        EngineCommand::TerrainReclassifyBiomes { entity } => {
            format!("Reclassify Terrain Biomes #{}", entity.0)
        }
        EngineCommand::TerrainAddTrail { channel, .. } => {
            format!("Terrain Trail {channel:?}")
        }
        EngineCommand::PcgCompileWorld { recipe, .. } => {
            format!("PCG Compile '{}' (seed={})", recipe.name, recipe.seed)
        }
        EngineCommand::ChemistryInject { element, .. } => {
            format!("Chemistry Inject {element:?}")
        }
        EngineCommand::ChemistryStep { steps, .. } => {
            format!("Chemistry Step ({steps}x)")
        }
        EngineCommand::DestructCarve { entity, .. } => {
            format!("Destruct Carve #{}", entity.0)
        }
        EngineCommand::DestructBlast { entity, .. } => match entity {
            Some(id) => format!("Destruct Blast #{}", id.0),
            None => "Destruct Blast (Area)".to_string(),
        },
        EngineCommand::DestructReset { entity } => {
            format!("Destruct Reset #{}", entity.0)
        }
        EngineCommand::SplatPaintStroke { entity, op } => match op {
            engine_splat::paint::PaintOp::Stroke { .. } => {
                format!("Paint Stroke on #{}", entity.0)
            }
            engine_splat::paint::PaintOp::ProjectionDecal { .. } => {
                format!("Project Decal on #{}", entity.0)
            }
            engine_splat::paint::PaintOp::SurfaceCoat { .. } => {
                format!("Surface Coat on #{}", entity.0)
            }
            engine_splat::paint::PaintOp::ProceduralPattern { preset, .. } => {
                format!("Surface Pattern ({}) on #{}", preset.label(), entity.0)
            }
            engine_splat::paint::PaintOp::FlowDirection { .. } => {
                format!("Flow Brush on #{}", entity.0)
            }
            engine_splat::paint::PaintOp::CropSlice { .. } => {
                format!("Crop/Slice on #{}", entity.0)
            }
            engine_splat::paint::PaintOp::SculptDisplace { kind, .. } => {
                format!("Splat Sculpt ({kind:?}) on #{}", entity.0)
            }
        },
        EngineCommand::SplatPaintClear { entity } => {
            format!("Clear Paint on #{}", entity.0)
        }
        EngineCommand::SplatPaintSetPalette { entity, .. } => {
            format!("Set Paint Palette on #{}", entity.0)
        }
        EngineCommand::SpriteExtrudeToDestructible { entity } => {
            format!("Sprite -> Destructible #{}", entity.0)
        }
        EngineCommand::NavBake { entity, .. } => match entity {
            Some(id) => format!("Bake NavGrid #{}", id.0),
            None => "Bake NavGrid".to_string(),
        },
        EngineCommand::NavSetGoal { entity, .. } => format!("Nav Set Goal #{}", entity.0),
        EngineCommand::CharMove { entity, .. } => format!("Char Move #{}", entity.0),
        EngineCommand::CharTeleport { entity, .. } => format!("Char Teleport #{}", entity.0),
        EngineCommand::AudioPostEvent { event, .. } => format!("Audio Event '{event}'"),
        EngineCommand::AudioStopAll => "Audio Stop All".to_string(),
        EngineCommand::AudioSetRtpc { name, value, .. } => format!("Audio RTPC '{name}'={value:.2}"),
        EngineCommand::AudioSetSwitch { group, state, .. } => {
            format!("Audio Switch '{group}'='{state}'")
        }
        EngineCommand::AudioSetState { group, state } => format!("Audio State '{group}'='{state}'"),
        EngineCommand::AudioLoadBank { bank } => format!("Audio Load Bank '{bank}'"),
        EngineCommand::AudioUnloadBank { bank } => format!("Audio Unload Bank '{bank}'"),
        EngineCommand::AudioBusSet { bus, .. } => format!("Audio Bus '{bus}'"),
        EngineCommand::AudioSwitchBackend { backend } => format!("Audio Backend {backend:?}"),
        EngineCommand::Undo { .. } => "Undo".to_string(),
        EngineCommand::Redo { .. } => "Redo".to_string(),
        EngineCommand::Checkpoint { name } => format!("Checkpoint '{name}'"),
        EngineCommand::Rollback { name } => format!("Rollback '{name}'"),
    }
}

fn find_chemistry_entity(world: &GameWorld) -> Option<EntityId> {
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        if let Some(e) = world.hecs_entity(id) {
            if world.ecs.get::<&EnvironmentFieldComp>(e).is_ok() {
                return Some(id);
            }
        }
    }
    None
}

fn find_terrain_entity_at(world: &GameWorld, world_x: f32, world_z: f32) -> Option<EntityId> {
    let mut best: Option<(EntityId, f32)> = None;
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
            return Some(id);
        }
        if best.map(|(_, d)| horiz < d).unwrap_or(true) {
            best = Some((id, horiz));
        }
    }
    best.map(|(id, _)| id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_render_config::render_settings::FootprintShape;
    use engine_ecs::components::Transform;
    use engine_ecs::world::EntityBlueprint;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};

    #[test]
    fn command_bus_undo_redo_checkpoint_and_batch_atomicity() {
        let mut state = EngineState::new_default();
        let initial_count = state.world.entity_count();
        let mut bus = CommandBus::new();

        // Checkpoint baseline
        bus.execute(
            &mut state,
            CommandSource::Cli,
            EngineCommand::Checkpoint {
                name: "base".into(),
            },
            None,
        )
        .unwrap();

        // Spawn a new entity using orthogonal components
        let bp = EntityBlueprint {
            name: "AgentOrb".into(),
            tags: vec!["agent_created".into()],
            transform: Transform {
                pos: [0.0, 2.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.4 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.85,
                anisotropy: 0.25,
                jitter: 0.2,
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [255, 80, 120],
                ramp_id: 5,
                footprint: FootprintShape::Diamond,
                opacity: 0.98,
                color_noise: 0.05,
                outline_group_id: 42,
                ..Default::default()
            },
        );
        let (receipt, dirty) = bus
            .execute(
                &mut state,
                CommandSource::Rpc,
                EngineCommand::SpawnEntity { blueprint: bp },
                None,
            )
            .unwrap();
        assert!(dirty.contains(DirtyFlags::UPLOAD_WORLD));
        assert!(receipt.affected_entity.is_some());
        assert_eq!(state.world.entity_count(), initial_count + 1);

        // Undo restores exact count
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        assert_eq!(state.world.entity_count(), initial_count);

        // Redo restores spawned entity
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Redo { steps: 1 },
            None,
        )
        .unwrap();
        assert_eq!(state.world.entity_count(), initial_count + 1);

        // Rollback to checkpoint restores baseline
        bus.execute(
            &mut state,
            CommandSource::Cli,
            EngineCommand::Rollback {
                name: "base".into(),
            },
            None,
        )
        .unwrap();
        assert_eq!(state.world.entity_count(), initial_count);

        // Slider coalescing merges repeated drags into 1 undo entry
        let depth_before = bus.undo_stack.len();
        for s in [1.1, 1.2, 1.3, 1.4] {
            bus.execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        splat_scale: Some(s),
                        ..Default::default()
                    },
                },
                Some("slider:splat_scale"),
            )
            .unwrap();
        }
        assert_eq!(bus.undo_stack.len(), depth_before + 1);
        assert!((state.settings.splat_scale - 1.4).abs() < 1e-5);

        // Undo coalesced slider, then drag again -> must clear redo_stack & push a fresh branch
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert!(bus.can_redo());
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    splat_scale: Some(1.9),
                    ..Default::default()
                },
            },
            Some("slider:splat_scale"),
        )
        .unwrap();
        assert!(!bus.can_redo(), "Post-undo coalesced edit must clear redo_stack");

        // Failing batch must atomically roll back BOTH state AND pending_runtime_hooks
        let hooks_before = state.pending_runtime_hooks.len();
        let failed = bus.execute_batch(
            &mut state,
            CommandSource::Rpc,
            "failing_batch",
            vec![
                EngineCommand::ApplyImpulse {
                    pos: [0.0, 1.0, 0.0],
                    impulse: [0.0, 5.0, 0.0],
                    radius: 1.0,
                },
                EngineCommand::DeleteEntity { id: EntityId(999_999) },
            ],
        );
        assert!(failed.is_err());
        assert_eq!(state.pending_runtime_hooks.len(), hooks_before);
    }

    #[test]
    fn patch_active_and_add_remove_component_undo_redo_roundtrip() {
        use engine_ecs::components::{ForceFieldComp, ForceFieldKind};
        use engine_ecs::world::EntityPatch;

        let mut state = EngineState::from_world(
            engine_samples::builtin_world_by_name("floating_island").unwrap(),
        );
        // Stage C: EngineState does NOT eagerly bake splats!
        assert_eq!(state.assets.bake_count(), 0);
        let splats_before = state.ensure_baked_world().splats.len();
        let bakes_before = state.assets.bake_count();
        assert!(splats_before > 1000 && bakes_before > 0);
        state.dirty.clear();

        let mut bus = CommandBus::new();
        let target_id = state.world.entity_ids()[0];

        // Disable root CSG group -> fine-grained dirty_instances only (zero CPU re-bake!), active == false
        let (_receipt, dirty) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: target_id,
                    patch: EntityPatch {
                        active: Some(false),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
        assert!(!state.world.is_effective_active(target_id));
        assert!(dirty.contains(DirtyFlags::SYNC_INSTANCES));
        assert!(!dirty.contains(DirtyFlags::REBAKE_SDF));
        assert!(state.dirty.dirty_instances.contains(&target_id.0));
        assert!(!state.dirty.needs_asset_sync());
        assert_eq!(state.assets.bake_count(), bakes_before);
        let active_splats_after = engine_scene::scene_doc::bake_world_with_assets(
            &state.world,
            &mut state.assets,
            Some(state.bake_resolution),
        )
        .splats
        .len();
        assert!(active_splats_after < splats_before);
        assert_eq!(state.assets.bake_count(), bakes_before);

        // Add ForceField component -> CommandBus emits DirtySet without synchronous baking!
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: target_id,
                patch: EntityPatch::default().with_set(
                    "force_field",
                    &ForceFieldComp {
                        kind: ForceFieldKind::Wind,
                        strength: 6.0,
                        radius: 4.0,
                        direction: [1.0, 0.0, 0.0],
                        enabled: true,
                    },
                ),
            },
            None,
        )
        .unwrap();
        assert!(
            state
                .world
                .export_blueprint(target_id)
                .unwrap()
                .get_comp::<ForceFieldComp>("force_field")
                .is_some()
        );
        assert!(state.dirty.needs_asset_sync());
        assert_eq!(state.assets.bake_count(), bakes_before);

        // Undo 2 steps -> ForceField removed & node re-activated, still 0 CPU rebakes (hits AssetServer cache!)
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 2 }, None)
            .unwrap();
        assert!(state.world.is_effective_active(target_id));
        assert!(
            state
                .world
                .export_blueprint(target_id)
                .unwrap()
                .get_comp::<ForceFieldComp>("force_field")
                .is_none()
        );
        assert_eq!(state.ensure_baked_world().splats.len(), splats_before);
        assert_eq!(state.assets.bake_count(), bakes_before);
    }

    #[test]
    fn patching_ability_system_or_script_triggers_zero_rebake_and_zero_instance_sync() {
        use engine_anim::{AnimPlayerComp, BoneSocketComp, SkeletonComp};
        use engine_ecs::components::ScriptComp;
        use engine_ecs::world::EntityPatch;
        use engine_gas::AbilitySystemComp;

        let mut state = EngineState::from_world(
            engine_samples::builtin_world_by_name("floating_island").unwrap(),
        );
        let mut bus = CommandBus::new();
        state.dirty.clear();

        // 1. Patch a CSG-child SDF entity with non-spatial GAS, Script, and AnimPlayer -> DirtyFlags::NONE!
        let csg_child_id = state.world.entity_ids()[1];
        assert!(state.world.has_csg_group_parent(csg_child_id));
        let (_r, dirty) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: csg_child_id,
                    patch: EntityPatch::default()
                        .with_set(
                            "ability_system",
                            &AbilitySystemComp::combat_starter(100.0, 50.0, 15.0),
                        )
                        .with_set("script", &ScriptComp::default())
                        .with_set("anim_player", &AnimPlayerComp::default()),
                },
                None,
            )
            .unwrap();
        assert_eq!(dirty, DirtyFlags::NONE);
        assert!(state.dirty.is_empty());
        assert_eq!(state.assets.bake_count(), 0);

        // 2. Patch a non-CSG entity with spatial BoneSocket or non-skinned Skeleton -> TRANSFORMS | SYNC_INSTANCES (ZERO rebake!)
        let root_id = state.world.entity_ids()[0];
        assert!(!state.world.has_csg_group_parent(root_id));
        let (r_sock, dirty_sock) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: root_id,
                    patch: EntityPatch::default().with_set("bone_socket", &BoneSocketComp::default()),
                },
                None,
            )
            .unwrap();
        assert_eq!(dirty_sock, DirtyFlags::TRANSFORMS | DirtyFlags::SYNC_INSTANCES);
        assert!(!dirty_sock.contains(DirtyFlags::REBAKE_SDF));
        assert_eq!(r_sock.label, format!("Edit BoneSocket on #{}", root_id.0));
        assert_eq!(state.assets.bake_count(), 0);

        // 3. Toggling Skeleton.skinned = true triggers REBAKE_SDF (for skin weight baking),
        //    while editing only spring/IK on an already-skinned Skeleton does NOT rebake!
        let mut skinned_skel = SkeletonComp {
            skinned: true,
            ..Default::default()
        };
        let (_r_sk, dirty_sk) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: root_id,
                    patch: EntityPatch::default().with_set("skeleton", &skinned_skel),
                },
                None,
            )
            .unwrap();
        assert!(dirty_sk.contains(DirtyFlags::REBAKE_SDF));

        state.dirty.clear();
        skinned_skel.ik_targets.push(engine_anim::TwoBoneIkTarget {
            name: "IK".into(),
            root_bone: "A".into(),
            mid_bone: "B".into(),
            end_bone: "C".into(),
            target_world: [0.0, 1.0, 0.0],
            pole_world: None,
            weight: 1.0,
            enabled: true,
        });
        let (_r_ik, dirty_ik) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: root_id,
                    patch: EntityPatch::default().with_set("skeleton", &skinned_skel),
                },
                None,
            )
            .unwrap();
        assert_eq!(dirty_ik, DirtyFlags::TRANSFORMS | DirtyFlags::SYNC_INSTANCES);
        assert!(!dirty_ik.contains(DirtyFlags::REBAKE_SDF));
    }

    #[test]
    fn terrain_entity_spawn_move_patch_and_delete_emit_exact_dirty_flags() {
        use engine_ecs::components::Transform;
        use engine_ecs::world::{EntityBlueprint, EntityPatch};
        use engine_terrain::TerrainComp;

        let mut state = EngineState::new_default();
        let mut bus = CommandBus::default();

        // 1. Spawn TerrainComp -> MUST emit REBAKE_SDF (not misclassified as pure light/camera leaf!)
        let (r_spawn, dirty_spawn) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "TestValley".into(),
                        ..Default::default()
                    }
                    .with_comp("terrain", &TerrainComp::default()),
                },
                None,
            )
            .unwrap();
        let tid = r_spawn.affected_entity.expect("terrain entity id");
        assert!(
            dirty_spawn.contains(DirtyFlags::REBAKE_SDF),
            "Spawning TerrainComp must emit REBAKE_SDF, got {dirty_spawn:?}"
        );

        // 2. Transform / Active move on TerrainComp -> SYNC_INSTANCES | TRANSFORMS (ZERO rebake!)
        let (_r_tr, dirty_tr) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: tid,
                    patch: EntityPatch {
                        transform: Some(Transform {
                            pos: [2.0, 0.0, -1.0],
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
        assert_eq!(dirty_tr, DirtyFlags::TRANSFORMS | DirtyFlags::SYNC_INSTANCES);

        // 3. Patching TerrainComp itself -> REBAKE_SDF + proper label
        let (r_tc, dirty_tc) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: tid,
                    patch: EntityPatch::default().with_set("terrain", &TerrainComp::default()),
                },
                None,
            )
            .unwrap();
        assert!(dirty_tc.contains(DirtyFlags::REBAKE_SDF));
        assert_eq!(r_tc.label, format!("Edit Terrain on #{}", tid.0));

        // 4. Deleting TerrainComp -> MUST emit REBAKE_SDF to purge GPU splats
        let (_r_del, dirty_del) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::DeleteEntity { id: tid },
                None,
            )
            .unwrap();
        assert!(dirty_del.contains(DirtyFlags::REBAKE_SDF));
    }

    #[test]
    fn terrain_commands_brush_undo_coalesce_and_sample_query() {
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        use engine_terrain::{
            TerrainBrushKind, TerrainBrushOp, TerrainComp, TerrainGenConfig, TerrainSpline,
            TerrainSplineKind,
        };

        engine_scene::plugins::ensure_builtin_components_registered();
        let mut state = EngineState::from_world(GameWorld::new(SceneMeta::default()));
        let mut bus = CommandBus::new();
        let (r_sp, _) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "BrushTestTerrain".into(),
                        ..Default::default()
                    }
                    .with_comp(
                        "terrain",
                        &TerrainComp::new(TerrainGenConfig {
                            grid_x: 17,
                            grid_z: 17,
                            chunk_size: 16,
                            cell_size: 0.25,
                            amplitude: 0.0,
                            terrace_steps: None,
                            water_level: None,
                            ..Default::default()
                        }),
                    ),
                },
                None,
            )
            .unwrap();
        let tid = r_sp.affected_entity.unwrap();
        let h0 = bus
            .query_cpu(
                &state,
                EngineQuery::TerrainSample {
                    entity: Some(tid),
                    x: 0.0,
                    z: 0.0,
                },
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();

        // 3 consecutive coalesced brush strokes -> MUST collapse into ONE Undo entry!
        for _ in 0..3 {
            let (_, dirty) = bus
                .execute(
                    &mut state,
                    CommandSource::Ui,
                    EngineCommand::TerrainBrushStroke {
                        entity: tid,
                        op: TerrainBrushOp {
                            kind: TerrainBrushKind::Raise,
                            center_xz: [0.0, 0.0],
                            radius: 1.0,
                            strength: 0.3,
                            ..Default::default()
                        },
                    },
                    Some("stroke_1"),
                )
                .unwrap();
            assert!(dirty.contains(DirtyFlags::REBAKE_SDF));
        }
        let h_raised = bus
            .query_cpu(
                &state,
                EngineQuery::TerrainSample {
                    entity: None,
                    x: 0.0,
                    z: 0.0,
                },
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();
        assert!(h_raised > h0 + 0.6, "h0={h0}, h_raised={h_raised}");

        // Single Undo restores exact pre-stroke height!
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        let h_undone = bus
            .query_cpu(
                &state,
                EngineQuery::TerrainSample {
                    entity: Some(tid),
                    x: 0.0,
                    z: 0.0,
                },
            )
            .unwrap()["height"]
            .as_f64()
            .unwrap();
        assert!(
            (h_undone - h0).abs() < 1e-4,
            "1 coalesced Undo must restore exact original height: h0={h0}, undone={h_undone}"
        );

        // Add river spline + verify TerrainInspect reports spline_count == 1
        bus.execute(
            &mut state,
            CommandSource::Cli,
            EngineCommand::TerrainAddSpline {
                entity: tid,
                spline: TerrainSpline {
                    name: "TestRiver".into(),
                    kind: TerrainSplineKind::River,
                    points_xz: vec![[-1.5, 0.0], [0.0, 0.0], [1.5, 0.0]],
                    spline3d: None,
                    width: 0.8,
                    falloff: 0.5,
                    depth: 0.5,
                    biome_id: 3,
                    flow_speed: 2.0,
                },
            },
            None,
        )
        .unwrap();
        let summary = bus
            .query_cpu(&state, EngineQuery::TerrainInspect { entity: tid })
            .unwrap();
        assert_eq!(summary["spline_count"].as_u64(), Some(1));

        // Boundary validation rejects NaN / non-positive parameters cleanly without polluting undo stack
        assert!(
            bus.execute(
                &mut state,
                CommandSource::Rpc,
                EngineCommand::TerrainBrushStroke {
                    entity: tid,
                    op: TerrainBrushOp {
                        kind: TerrainBrushKind::Raise,
                        center_xz: [f32::NAN, 0.0],
                        radius: 1.0,
                        strength: 0.3,
                        ..Default::default()
                    },
                },
                None,
            )
            .is_err()
        );
        assert!(
            bus.execute(
                &mut state,
                CommandSource::Rpc,
                EngineCommand::TerrainAddSpline {
                    entity: tid,
                    spline: TerrainSpline {
                        name: "BadSpline".into(),
                        kind: TerrainSplineKind::River,
                        points_xz: vec![[0.0, 0.0]],
                        spline3d: None,
                        width: 0.8,
                        falloff: 0.5,
                        depth: 0.5,
                        biome_id: 5,
                        flow_speed: 2.0,
                    },
                },
                None,
            )
            .is_err()
        );
        assert!(
            bus.execute(
                &mut state,
                CommandSource::Rpc,
                EngineCommand::TerrainAddTrail {
                    pos_xz: [0.0, 0.0],
                    channel: engine_terrain::TrailChannel::Print,
                    radius: -0.5,
                    strength: 1.0,
                },
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn living_world_commands_undo_redo_queries_and_voxel_bounds() {
        let mut state = EngineState::new_default();
        let mut bus = CommandBus::new();

        // 1. PcgCompileWorld -> spawns terrain, chemistry, and destructibles with Undo support
        let recipe = engine_pcg::PcgWorldRecipe::living_valley_default();
        bus.execute(
            &mut state,
            CommandSource::Cli,
            EngineCommand::PcgCompileWorld {
                recipe,
                seed_chemistry: true,
                replace_world: true,
            },
            None,
        )
        .expect("pcg compile");

        let pcg_q = bus
            .query_cpu(&state, EngineQuery::PcgInspect { entity: None })
            .expect("pcg inspect");
        assert!(pcg_q["seed"].as_u64().is_some());

        let chem_q = bus
            .query_cpu(&state, EngineQuery::ChemistryInspect { entity: None })
            .expect("chem inspect");
        assert!(chem_q["grid_x"].as_u64().unwrap_or(0) >= 8);

        // 2. Edit-persistent chemistry inject & step + sample
        bus.execute(
            &mut state,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [0.0, 0.0],
                radius: 2.0,
                element: engine_chemistry::ElementKind::Fire,
                strength: 1.0,
                edit_persistent: true,
            },
            None,
        )
        .expect("chem inject edit");
        let sample = bus
            .query_cpu(
                &state,
                EngineQuery::ChemistrySample {
                    entity: None,
                    x: 0.0,
                    z: 0.0,
                },
            )
            .expect("chem sample");
        assert!(sample["cell"]["temperature"].as_f64().unwrap_or(0.0) > 100.0);

        // 3. Destruct carve + undo + reset
        let tower_id = state
            .world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name.contains("Watchtower") || e.name.contains("Tower"))
            .expect("Watchtower")
            .id;
        let before_solids = bus
            .query_cpu(&state, EngineQuery::DestructInspect { entity: tower_id })
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        let tower_pos = state
            .world
            .ecs
            .get::<&GlobalTransform>(state.world.hecs_entity(tower_id).unwrap())
            .unwrap()
            .0
            .w_axis
            .truncate();
        bus.execute(
            &mut state,
            CommandSource::Cli,
            EngineCommand::DestructCarve {
                entity: tower_id,
                world_center: [tower_pos.x, tower_pos.y + 0.5, tower_pos.z],
                radius: 0.9,
                power: 8.0,
            },
            None,
        )
        .expect("destruct carve");
        let after_solids = bus
            .query_cpu(&state, EngineQuery::DestructInspect { entity: tower_id })
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        assert!(after_solids < before_solids);
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .expect("undo carve");
        let undone_solids = bus
            .query_cpu(&state, EngineQuery::DestructInspect { entity: tower_id })
            .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap();
        assert_eq!(undone_solids, before_solids);

        // 4. Schema targets for pcg / chemistry / destruct
        for t in ["pcg", "chemistry", "destruct"] {
            let s = bus
                .query_cpu(&state, EngineQuery::SchemaDump { target: t.into() })
                .unwrap();
            assert!(s.is_object(), "schema target '{t}' must return JSON object");
        }
    }

    #[test]
    fn audio_commands_validation_labels_and_zero_rebake_patches() {
        use engine_audio::{
            AudioBackendKind, AudioBankComp, AudioListenerComp, AudioRoomComp, AudioSourceComp,
        };
        use engine_ecs::world::EntityPatch;

        let mut state = EngineState::new_default();
        let mut bus = CommandBus::new();
        let eid = state.world.entity_ids()[0];

        // Patching all 4 audio components must be zero-rebake (DirtyFlags::NONE) with clear labels!
        for (patch, expected_prefix) in [
            (
                EntityPatch::default().with_set("audio_listener", &AudioListenerComp::default()),
                "Edit AudioListener",
            ),
            (
                EntityPatch::default().with_set("audio_source", &AudioSourceComp::default()),
                "Edit AudioSource",
            ),
            (
                EntityPatch::default().with_set("audio_room", &AudioRoomComp::default()),
                "Edit AudioRoom",
            ),
            (
                EntityPatch::default().with_set("audio_bank", &AudioBankComp::default()),
                "Edit AudioBank",
            ),
        ] {
            let (receipt, dirty) = bus
                .execute(
                    &mut state,
                    CommandSource::Ui,
                    EngineCommand::PatchEntity { id: eid, patch },
                    None,
                )
                .expect("patch audio comp");
            assert_eq!(dirty, DirtyFlags::NONE);
            assert!(receipt.label.starts_with(expected_prefix), "got {}", receipt.label);
        }

        // All 9 Audio runtime commands validate bad inputs & emit RuntimeHooks cleanly
        assert!(
            bus.execute(
                &mut state,
                CommandSource::Cli,
                EngineCommand::AudioPostEvent {
                    event: "".into(),
                    entity: None,
                    pos: None,
                },
                None,
            )
            .is_err()
        );
        assert!(
            bus.execute(
                &mut state,
                CommandSource::Cli,
                EngineCommand::AudioSetRtpc {
                    name: "Speed".into(),
                    value: f32::NAN,
                    entity: None,
                },
                None,
            )
            .is_err()
        );
        assert!(
            bus.execute(
                &mut state,
                CommandSource::Cli,
                EngineCommand::AudioBusSet {
                    bus: "SFX".into(),
                    volume_db: Some(f32::INFINITY),
                    mute: None,
                    solo: None,
                    bypass_fx: None,
                },
                None,
            )
            .is_err()
        );

        let before_hooks = state.pending_runtime_hooks.len();
        for cmd in [
            EngineCommand::AudioPostEvent {
                event: "Play_Bell_Toll".into(),
                entity: Some(eid),
                pos: Some([1.0, 0.0, 0.0]),
            },
            EngineCommand::AudioStopAll,
            EngineCommand::AudioSetRtpc {
                name: "FireIntensity".into(),
                value: 0.75,
                entity: None,
            },
            EngineCommand::AudioSetSwitch {
                group: "Surface".into(),
                state: "Stone".into(),
                entity: eid,
            },
            EngineCommand::AudioSetState {
                group: "Environment".into(),
                state: "Cathedral".into(),
            },
            EngineCommand::AudioLoadBank {
                bank: "Main.bnk".into(),
            },
            EngineCommand::AudioUnloadBank {
                bank: "Main.bnk".into(),
            },
            EngineCommand::AudioBusSet {
                bus: "SFX".into(),
                volume_db: Some(-3.0),
                mute: Some(false),
                solo: Some(false),
                bypass_fx: Some(false),
            },
            EngineCommand::AudioSwitchBackend {
                backend: AudioBackendKind::Auto,
            },
        ] {
            let (_rec, dirty) = bus
                .execute(&mut state, CommandSource::Cli, cmd, None)
                .expect("valid audio command");
            assert_eq!(dirty, DirtyFlags::NONE);
        }
        assert_eq!(state.pending_runtime_hooks.len(), before_hooks + 9);

        let q = bus.query_cpu(&state, EngineQuery::AudioInspect).unwrap();
        assert_eq!(q["listeners"].as_u64(), Some(1));
        assert_eq!(q["sources"].as_u64(), Some(1));
        assert_eq!(q["rooms"].as_u64(), Some(1));
    }

    #[test]
    fn spline_splat_paint_nav_char_teleport_and_select_palette_undo_redo() {
        use engine_curve::{ControlPoint, CurveKind, Spline3D, SplineComp};
        use engine_splat::paint::{PaintDab, PaintMaterialPreset, PaintOp, PaintStrokeStyle};
        use engine_splat::sdf::{CsgOp, SdfShape};

        let mut state = EngineState::new_default();
        let mut bus = CommandBus::new();

        // 1. SplineAddPoint & SplineMovePoint Undo/Redo
        let base_spline = Spline3D::from_points(
            CurveKind::CatmullRom,
            false,
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        );
        let (r_sp, _) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "TestSpline".into(),
                        ..Default::default()
                    }
                    .with_comp("spline", &SplineComp::from_spline(base_spline)),
                },
                None,
            )
            .unwrap();
        let spline_id = r_sp.affected_entity.unwrap();

        let (_, dirty_add) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SplineAddPoint {
                    entity: spline_id,
                    point: ControlPoint::at([4.0, 1.0, 0.0]),
                    index: None,
                },
                None,
            )
            .unwrap();
        assert!(dirty_add.contains(DirtyFlags::REBAKE_SDF));
        assert_eq!(
            state
                .world
                .get_comp::<SplineComp>(spline_id)
                .unwrap()
                .spline
                .points
                .len(),
            3
        );

        let (_, dirty_move) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SplineMovePoint {
                    entity: spline_id,
                    index: 2,
                    pos: [5.0, 2.5, -1.0],
                    handle_in: None,
                    handle_out: None,
                    radius: Some(0.4),
                    width: None,
                    bank_deg: Some(15.0),
                },
                None,
            )
            .unwrap();
        assert!(dirty_move.contains(DirtyFlags::REBAKE_SDF));
        {
            let sp = state.world.get_comp::<SplineComp>(spline_id).unwrap();
            assert_eq!(sp.spline.points[2].pos, [5.0, 2.5, -1.0]);
            assert!((sp.spline.points[2].radius - 0.4).abs() < 1e-5);
            assert!((sp.spline.points[2].bank_deg - 15.0).abs() < 1e-5);
        }

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            state
                .world
                .get_comp::<SplineComp>(spline_id)
                .unwrap()
                .spline
                .points[2]
                .pos,
            [4.0, 1.0, 0.0]
        );
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            state
                .world
                .get_comp::<SplineComp>(spline_id)
                .unwrap()
                .spline
                .points
                .len(),
            2
        );
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Redo { steps: 2 }, None)
            .unwrap();
        assert_eq!(
            state
                .world
                .get_comp::<SplineComp>(spline_id)
                .unwrap()
                .spline
                .points[2]
                .pos,
            [5.0, 2.5, -1.0]
        );

        // 2. SplatPaintSetPalette / SplatPaintStroke / SplatPaintClear Undo/Redo
        let (r_sdf, _) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "PaintTarget".into(),
                        ..Default::default()
                    }
                    .with_comp(
                        "sdf",
                        &ProceduralSdfComp {
                            shape: SdfShape::Sphere { radius: 0.6 },
                            op: CsgOp::Union,
                            ..Default::default()
                        },
                    ),
                },
                None,
            )
            .unwrap();
        let paint_id = r_sdf.affected_entity.unwrap();

        let custom_palette = PaintMaterialPreset::default_palette()
            .into_iter()
            .take(2)
            .collect::<Vec<_>>();
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SplatPaintSetPalette {
                entity: paint_id,
                palette: custom_palette,
            },
            None,
        )
        .unwrap();
        assert_eq!(
            state
                .world
                .get_comp::<SplatPaintLayerComp>(paint_id)
                .unwrap()
                .palette
                .len(),
            2
        );

        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SplatPaintStroke {
                entity: paint_id,
                op: PaintOp::Stroke {
                    dabs: vec![PaintDab {
                        pos: [0.0, 0.5, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        radius: 0.35,
                    }],
                    style: PaintStrokeStyle::default(),
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(
            state
                .world
                .get_comp::<SplatPaintLayerComp>(paint_id)
                .unwrap()
                .ops
                .len(),
            1
        );

        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SplatPaintClear { entity: paint_id },
            None,
        )
        .unwrap();
        assert!(
            state
                .world
                .get_comp::<SplatPaintLayerComp>(paint_id)
                .unwrap()
                .ops
                .is_empty()
        );

        // Undo Clear -> stroke returns; Redo Clear -> cleared; Undo x2 -> stroke removed; Redo -> stroke back
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            state
                .world
                .get_comp::<SplatPaintLayerComp>(paint_id)
                .unwrap()
                .ops
                .len(),
            1
        );
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Redo { steps: 1 }, None)
            .unwrap();
        assert!(
            state
                .world
                .get_comp::<SplatPaintLayerComp>(paint_id)
                .unwrap()
                .ops
                .is_empty()
        );
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 2 }, None)
            .unwrap();
        assert!(
            state
                .world
                .get_comp::<SplatPaintLayerComp>(paint_id)
                .unwrap()
                .ops
                .is_empty()
        );
        assert_eq!(
            state
                .world
                .get_comp::<SplatPaintLayerComp>(paint_id)
                .unwrap()
                .palette
                .len(),
            2
        );

        // 3. NavSetGoal (edit_persistent: true) Undo/Redo
        let (r_nav, _) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "PatrolBot".into(),
                        ..Default::default()
                    }
                    .with_comp("nav_agent", &NavAgentComp::default()),
                },
                None,
            )
            .unwrap();
        let nav_id = r_nav.affected_entity.unwrap();
        let goal = NavGoal::Point {
            pos: [3.5, 0.0, -2.5],
        };
        bus.execute(
            &mut state,
            CommandSource::Cli,
            EngineCommand::NavSetGoal {
                entity: nav_id,
                goal: goal.clone(),
                edit_persistent: true,
            },
            None,
        )
        .unwrap();
        assert_eq!(state.world.get_comp::<NavAgentComp>(nav_id).unwrap().goal, goal);
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            state.world.get_comp::<NavAgentComp>(nav_id).unwrap().goal,
            NavGoal::Idle
        );
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Redo { steps: 1 }, None)
            .unwrap();
        assert_eq!(state.world.get_comp::<NavAgentComp>(nav_id).unwrap().goal, goal);

        // 4. CharTeleport (edit_persistent: true) Undo/Redo
        let (r_char, _) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "HeroChar".into(),
                        transform: Transform {
                            pos: [1.0, 0.0, 1.0],
                            ..Default::default()
                        },
                        ..Default::default()
                    }
                    .with_comp("character_controller", &CharacterControllerComp::default()),
                },
                None,
            )
            .unwrap();
        let char_id = r_char.affected_entity.unwrap();
        let (_, dirty_tp) = bus
            .execute(
                &mut state,
                CommandSource::Cli,
                EngineCommand::CharTeleport {
                    entity: char_id,
                    pos: [6.0, 1.25, -4.0],
                    edit_persistent: true,
                },
                None,
            )
            .unwrap();
        assert_eq!(dirty_tp, DirtyFlags::TRANSFORMS | DirtyFlags::SYNC_INSTANCES);
        assert_eq!(
            state.world.get_comp::<Transform>(char_id).unwrap().pos,
            [6.0, 1.25, -4.0]
        );
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            state.world.get_comp::<Transform>(char_id).unwrap().pos,
            [1.0, 0.0, 1.0]
        );
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Redo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            state.world.get_comp::<Transform>(char_id).unwrap().pos,
            [6.0, 1.25, -4.0]
        );

        // 5. SelectPalette Undo/Redo
        let initial_pal = state.active_palette().name.clone();
        assert_ne!(initial_pal, "PICO-8");
        let (_, dirty_pal) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SelectPalette {
                    name: "PICO-8".into(),
                },
                None,
            )
            .unwrap();
        assert_eq!(dirty_pal, DirtyFlags::UPDATE_PALETTE);
        assert_eq!(state.active_palette().name, "PICO-8");
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(state.active_palette().name, initial_pal);
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Redo { steps: 1 }, None)
            .unwrap();
        assert_eq!(state.active_palette().name, "PICO-8");
    }

    #[test]
    fn document_revision_tracks_undo_redo_coalesce_eviction_and_non_persistent_cmds() {
        let mut state = EngineState::new_default();
        let mut bus = CommandBus::new();

        // 1. Initial clean revision & non-persistent / dry-run / failed commands keep revision untouched
        let rev0 = bus.document_revision();
        assert_eq!(rev0, 0);

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::FrameCamera, None)
            .unwrap();
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Checkpoint {
                name: "init".into(),
            },
            None,
        )
        .unwrap();
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SetSimControl {
                control: SimControl::Play,
            },
            None,
        )
        .unwrap();
        let mut dry_policy = crate::tool_registry::ExecutionPolicy::default();
        dry_policy.dry_run = true;
        bus.execute_with_policy(
            &mut state,
            CommandSource::Agent,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    splat_scale: Some(2.0),
                    ..Default::default()
                },
            },
            None,
            &dry_policy,
        )
        .unwrap();
        assert!(
            bus.execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::DeleteEntity {
                    id: EntityId(999_999),
                },
                None,
            )
            .is_err()
        );
        assert_eq!(
            bus.document_revision(),
            rev0,
            "non-undoable, dry_run, and failed commands must not change document_revision"
        );

        // 2. Undo/Redo exact revision restoration + post-undo branch non-collision
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    splat_scale: Some(1.5),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        let rev1 = bus.document_revision();
        assert_ne!(rev1, rev0);

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(bus.document_revision(), rev0, "Undo must restore exact pre-edit revision");

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Redo { steps: 1 }, None)
            .unwrap();
        assert_eq!(bus.document_revision(), rev1, "Redo must restore exact post-edit revision");

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    splat_scale: Some(1.8),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        let rev_branch = bus.document_revision();
        assert_ne!(rev_branch, rev0);
        assert_ne!(rev_branch, rev1, "post-undo branch must never collide with discarded revision");

        // 3. Coalesced edit after a save checkpoint MUST mark document dirty (no false clean!)
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    splat_scale: Some(1.1),
                    ..Default::default()
                },
            },
            Some("slider:splat_scale"),
        )
        .unwrap();
        let saved_mid_drag = bus.document_revision();
        let depth_before_coalesce = bus.undo_stack.len();

        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    splat_scale: Some(1.6),
                    ..Default::default()
                },
            },
            Some("slider:splat_scale"),
        )
        .unwrap();
        assert_eq!(
            bus.undo_stack.len(),
            depth_before_coalesce,
            "coalesced drag still collapses into 1 undo record"
        );
        assert_ne!(
            bus.document_revision(),
            saved_mid_drag,
            "post-save coalesced edit must bump document_revision"
        );
        // Undoing past the mid-drag save restores rev_branch (not saved_mid_drag)
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(bus.document_revision(), rev_branch);
        assert_ne!(bus.document_revision(), saved_mid_drag);

        // 4. break_coalescing at a save boundary starts a fresh undo entry so Undo returns to saved state
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    splat_scale: Some(1.25),
                    ..Default::default()
                },
            },
            Some("slider:splat_scale"),
        )
        .unwrap();
        let saved_clean = bus.document_revision();
        bus.break_coalescing();
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    splat_scale: Some(1.75),
                    ..Default::default()
                },
            },
            Some("slider:splat_scale"),
        )
        .unwrap();
        assert_ne!(bus.document_revision(), saved_clean);
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            bus.document_revision(),
            saved_clean,
            "Undo after break_coalescing must return directly to the saved revision"
        );
        assert!((state.settings.splat_scale - 1.25).abs() < 1e-5);

        // 5. Rollback & run_atomic_transaction update revision on commit, preserve on dry_run/error
        let rev_before_rb = bus.document_revision();
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Rollback {
                name: "init".into(),
            },
            None,
        )
        .unwrap();
        assert_ne!(bus.document_revision(), rev_before_rb);
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(bus.document_revision(), rev_before_rb);

        let _ = bus.run_atomic_transaction(
            &mut state,
            CommandSource::Ptc,
            "tx_dry",
            true,
            |s| {
                s.settings.splat_scale = 2.5;
                let mut d = DirtySet::default();
                d.flags |= DirtyFlags::VIRTUAL_SIZE;
                Ok(((), d))
            },
        );
        assert_eq!(bus.document_revision(), rev_before_rb);
        let _ = bus.run_atomic_transaction::<(), _>(
            &mut state,
            CommandSource::Ptc,
            "tx_err",
            false,
            |s| {
                s.settings.splat_scale = 2.5;
                Err("boom".into())
            },
        );
        assert_eq!(bus.document_revision(), rev_before_rb);
        bus.run_atomic_transaction(
            &mut state,
            CommandSource::Ptc,
            "tx_ok",
            false,
            |s| {
                s.settings.splat_scale = 2.2;
                let mut d = DirtySet::default();
                d.flags |= DirtyFlags::VIRTUAL_SIZE;
                Ok(((), d))
            },
        )
        .unwrap();
        assert_ne!(bus.document_revision(), rev_before_rb);

        // 6. Bounded history eviction (> max_history = 128) causes neither false-dirty nor false-clean
        let mut bus2 = CommandBus::new();
        let mut state2 = EngineState::new_default();
        let initial_rev = bus2.document_revision();
        let mut saved_at_128 = 0u64;
        for i in 1..=135u32 {
            bus2.execute(
                &mut state2,
                CommandSource::Ui,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        splat_scale: Some(0.5 + (i as f32) * 0.01),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
            if i == 128 {
                saved_at_128 = bus2.document_revision();
            }
        }
        assert_eq!(bus2.undo_stack.len(), 128);
        // Undo 7 steps from 135 -> back to exact state 128 (even though oldest 7 records were evicted!)
        bus2.execute(&mut state2, CommandSource::Ui, EngineCommand::Undo { steps: 7 }, None)
            .unwrap();
        assert_eq!(
            bus2.document_revision(),
            saved_at_128,
            "undoing back to saved state after eviction must NOT report false dirty"
        );
        // Undo all remaining entries -> stops at post-edit-#7 state, NOT initial_rev (0)!
        bus2.execute(
            &mut state2,
            CommandSource::Ui,
            EngineCommand::Undo { steps: 200 },
            None,
        )
        .unwrap();
        assert!(!bus2.can_undo());
        assert_ne!(
            bus2.document_revision(),
            initial_rev,
            "exhausting evicted undo_stack must NOT report false clean against initial state"
        );
    }

    #[test]
    fn req04_skin_mode_switch_undo_redo_skips_splat_rebake() {
        let mut state = EngineState::new_default();
        let mut bus = CommandBus::new();

        let skel_lbs = engine_anim::SkeletonComp {
            rig: engine_anim::SkeletonRig {
                name: "TestRig".into(),
                bones: vec![engine_anim::BoneDef {
                    name: "Root".into(),
                    parent: None,
                    rest_pos: [0.0; 3],
                    rest_rot_deg: [0.0; 3],
                    rest_scale: [1.0; 3],
                    bound_entity_name: None,
                    spring: None,
                }],
                sockets: Vec::new(),
                weight_zones: Vec::new(),
            },
            skinned: true,
            skin_mode: engine_anim::SkinMode::Lbs,
            ..Default::default()
        };

        let (res, _) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "SkinnedPup".into(),
                        ..Default::default()
                    }
                    .with_comp("skeleton", &skel_lbs),
                },
                None,
            )
            .unwrap();
        let eid = res.affected_entity.unwrap();

        let mut skel_dqs = skel_lbs.clone();
        skel_dqs.skin_mode = engine_anim::SkinMode::Dqs;
        let mut patch = engine_ecs::world::EntityPatch::default();
        patch.components.insert(
            "skeleton".into(),
            Some(serde_json::to_value(&skel_dqs).unwrap()),
        );

        let (_, dirty) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity { id: eid, patch },
                None,
            )
            .unwrap();
        assert_eq!(
            dirty,
            DirtyFlags::TRANSFORMS | DirtyFlags::SYNC_INSTANCES,
            "Switching skin_mode must only refresh transforms/instances (ZERO splat rebake), got {dirty:?}"
        );
        assert_eq!(
            state
                .world
                .get_comp::<engine_anim::SkeletonComp>(eid)
                .unwrap()
                .skin_mode,
            engine_anim::SkinMode::Dqs
        );

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            state
                .world
                .get_comp::<engine_anim::SkeletonComp>(eid)
                .unwrap()
                .skin_mode,
            engine_anim::SkinMode::Lbs
        );

        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Redo { steps: 1 }, None)
            .unwrap();
        assert_eq!(
            state
                .world
                .get_comp::<engine_anim::SkeletonComp>(eid)
                .unwrap()
                .skin_mode,
            engine_anim::SkinMode::Dqs
        );
    }
}
