use crate::command::*;
use engine_assets::asset_server::AssetServer;
use engine_core::camera::OrbitCamera;
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_core::palette::{PalettePreset, builtin_palettes};
use engine_core::render_settings::RenderSettings;
use engine_ecs::components::{AbilitySystemComp, EntityId};
use engine_ecs::world::GameWorld;
use engine_gas::{GameplayEffectDef, GameplayEvent, GameplayTag};
use engine_scene::scene_doc::{SceneDoc, bake_world_with_assets, builtin_world_by_name};
use engine_scene::spatial::{eval_world_sdf, query_splats_aabb, raycast_world_sdf};
use engine_splat::types::WorldBuffer;
use glam::Vec3;
use std::collections::{BTreeMap, HashMap};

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
    pub fn new_default() -> Self {
        let world = builtin_world_by_name("floating_island").expect("default preset");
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
        let ext = if let Ok(sdf) = world.ecs.get::<&engine_ecs::components::ProceduralSdfComp>(e) {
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
            sdf.shape.local_half_extents() * s
        } else if let Ok(pv) = world.ecs.get::<&engine_ecs::components::ParticleVolumeComp>(e) {
            Vec3::from(pv.half_extents).abs().max(Vec3::splat(0.1))
        } else if let Ok(cl) = world.ecs.get::<&engine_ecs::components::ClothSheetComp>(e) {
            let w = (cl.cols.max(2) as f32) * cl.spacing * 0.5;
            let h = (cl.rows.max(2) as f32) * cl.spacing * 0.5;
            Vec3::new(w, h, 0.2)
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
    max_history: usize,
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
            max_history: 128,
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn recent_log(&self) -> &[HistoryEntryInfo] {
        &self.log_entries
    }

    /// Execute a single command with optional `coalesce_key` (merges rapid egui slider drags into 1 undo entry).
    pub fn execute(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        cmd: EngineCommand,
        coalesce_key: Option<&str>,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        let label = command_label(&cmd);
        self.execute_batch_internal(state, source, label, vec![cmd], coalesce_key)
    }

    /// Execute multiple commands as ONE atomic undoable transaction (ideal for multi-step Agent edits).
    pub fn execute_batch(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        label: impl Into<String>,
        cmds: Vec<EngineCommand>,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        self.execute_batch_internal(state, source, label.into(), cmds, None)
    }

    fn execute_batch_internal(
        &mut self,
        state: &mut EngineState,
        source: CommandSource,
        label: String,
        cmds: Vec<EngineCommand>,
        coalesce_key: Option<&str>,
    ) -> Result<(CommandReceipt, DirtyFlags), String> {
        // Handle history meta-commands directly when invoked standalone
        if cmds.len() == 1 {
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

        let before = state.capture_undo_snapshot();
        let hooks_len = state.pending_runtime_hooks.len();
        let dirty_before = state.dirty.clone();
        let stale_before = state.baked_world_stale;
        let bmin_before = state.bounds_min;
        let bmax_before = state.bounds_max;
        let splat_hint_before = state.splat_count_hint;
        let mut batch_dirty = DirtySet::default();
        let mut last_entity: Option<EntityId> = None;
        let mut mutates_state = false;

        for cmd in cmds {
            match apply_single_command(state, cmd) {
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
                    let _ = state.restore_undo_snapshot(&before);
                    state.dirty = dirty_before;
                    state.baked_world_stale = stale_before;
                    state.set_scene_metrics(bmin_before, bmax_before, splat_hint_before);
                    return Err(err);
                }
            }
        }

        let scene_changed = batch_dirty.needs_asset_sync() || batch_dirty.needs_instance_sync();
        if scene_changed {
            state.baked_world_stale = true;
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
                    if let Some(top) = self.undo_stack.last_mut() {
                        if top.coalesce_key.as_deref() == Some(ck) && top.source == source {
                            top.after = after;
                            top.label = label.clone();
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
            }
            self.push_undo(UndoRecord {
                id,
                source,
                label: label.clone(),
                coalesce_key: coalesce_key.map(|s| s.to_string()),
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

    fn push_undo(&mut self, rec: UndoRecord) {
        self.redo_stack.clear();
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
                let hit = raycast_world_sdf(
                    &state.world,
                    Vec3::from(origin),
                    Vec3::from(dir),
                    max_dist.max(0.1),
                );
                serde_json::to_value(hit).map_err(|e| e.to_string())
            }
            EngineQuery::VolumeTransmittanceRay { from, to } => {
                let (transmittance, optical_depth, hit_entity) = state
                    .world
                    .raycast_volume_transmittance(Vec3::from(from), Vec3::from(to));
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
            EngineQuery::SchemaDump { target } => Ok(crate::schema::dump_schema(&target)),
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
            EngineQuery::ScriptLogs { .. } => Ok(serde_json::json!([])),
        }
    }
}

fn apply_single_command(
    state: &mut EngineState,
    cmd: EngineCommand,
) -> Result<(DirtyFlags, Option<EntityId>, bool), String> {
    match cmd {
        EngineCommand::LoadPreset { name } => {
            let world = builtin_world_by_name(&name)
                .ok_or_else(|| format!("Unknown preset '{name}'"))?;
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
            let id = state.world.spawn_blueprint(blueprint);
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
            let is_pure_light_or_cam = is_pure_light_or_camera_leaf(&state.world, id);
            let prev_mat = state.world.hecs_entity(id).and_then(|e| {
                state
                    .world
                    .ecs
                    .get::<&engine_ecs::components::PixelMaterialComp>(e)
                    .ok()
                    .map(|m| (*m).clone())
            });
            let mat_only_gpu_update = match (&patch.material, &prev_mat) {
                (Some(Some(new_m)), Some(old_m)) => !new_m.requires_cpu_rebake(old_m, is_external),
                (Some(Some(_)), None) => is_external,
                (Some(None), _) => is_external,
                (None, _) => false,
            };
            let material_needs_rebake = patch.material.is_some() && !mat_only_gpu_update;
            let non_mat_transform_or_parent = patch.transform.is_some()
                || patch.active.is_some()
                || patch.parent.is_some();
            let geometry_or_physics_changed = patch.splat_asset.is_some()
                || patch.sdf.is_some()
                || patch.csg_group.is_some()
                || patch.particle_volume.is_some()
                || patch.cloth.is_some()
                || patch.anim.is_some()
                || patch.mpm_body.is_some()
                || patch.force_field.is_some()
                || material_needs_rebake;
            let render_instance_changed =
                non_mat_transform_or_parent || mat_only_gpu_update;
            let any_light_or_cam_changed = patch.directional_light.is_some()
                || patch.point_light.is_some()
                || patch.spot_light.is_some()
                || patch.rect_light.is_some()
                || patch.sky_light.is_some()
                || patch.camera.is_some()
                || patch.volume.is_some();
            let volume_changed = patch.volume.is_some();
            let gameplay_only_patch = !geometry_or_physics_changed
                && !render_instance_changed
                && !any_light_or_cam_changed
                && (patch.ability_system.is_some() || patch.script.is_some());
            state.world.patch_entity(id, patch)?;
            let is_csg_child = state.world.has_csg_group_parent(id);
            let dirty = if gameplay_only_patch {
                // Pure AbilitySystem / Script edit: ZERO rebake, ZERO GPU upload, ZERO MPM reset!
                DirtyFlags::NONE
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
            state.bake_resolution = resolution.clamp(0.035, 0.45);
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
        EngineCommand::Undo { .. }
        | EngineCommand::Redo { .. }
        | EngineCommand::Checkpoint { .. }
        | EngineCommand::Rollback { .. } => {
            Err("History meta-commands cannot be nested inside a multi-command batch".to_string())
        }
    }
}

fn is_pure_light_or_camera_leaf(world: &GameWorld, id: EntityId) -> bool {
    world
        .hecs_entity(id)
        .map(|e| {
            let has_geom_or_phys = world
                .ecs
                .get::<&engine_ecs::components::ProceduralSdfComp>(e)
                .is_ok()
                || world
                    .ecs
                    .get::<&engine_ecs::components::SplatAssetRefComp>(e)
                    .is_ok()
                || world
                    .ecs
                    .get::<&engine_ecs::components::CsgGroupComp>(e)
                    .is_ok()
                || world
                    .ecs
                    .get::<&engine_ecs::components::ParticleVolumeComp>(e)
                    .is_ok()
                || world
                    .ecs
                    .get::<&engine_ecs::components::ClothSheetComp>(e)
                    .is_ok()
                || world
                    .ecs
                    .get::<&engine_ecs::components::MpmBodyComp>(e)
                    .is_ok()
                || world
                    .ecs
                    .get::<&engine_ecs::components::ForceFieldComp>(e)
                    .is_ok();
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
            } else if patch.sdf.is_some() {
                format!("Edit ProceduralSdf on #{}", id.0)
            } else if patch.csg_group.is_some() {
                format!("Edit CsgGroup on #{}", id.0)
            } else if patch.splat_asset.is_some() {
                format!("Edit SplatAsset on #{}", id.0)
            } else if patch.particle_volume.is_some() {
                format!("Edit ParticleVolume on #{}", id.0)
            } else if patch.material.is_some() {
                format!("Edit PixelMaterial on #{}", id.0)
            } else if patch.anim.is_some() {
                format!("Edit ProceduralAnim on #{}", id.0)
            } else if patch.mpm_body.is_some() {
                format!("Edit MpmBody on #{}", id.0)
            } else if patch.cloth.is_some() {
                format!("Edit ClothSheet on #{}", id.0)
            } else if patch.force_field.is_some() {
                format!("Edit ForceField on #{}", id.0)
            } else if patch.directional_light.is_some() {
                format!("Edit DirectionalLight on #{}", id.0)
            } else if patch.point_light.is_some() {
                format!("Edit PointLight on #{}", id.0)
            } else if patch.spot_light.is_some() {
                format!("Edit SpotLight on #{}", id.0)
            } else if patch.rect_light.is_some() {
                format!("Edit RectLight on #{}", id.0)
            } else if patch.sky_light.is_some() {
                format!("Edit SkyLight on #{}", id.0)
            } else if patch.camera.is_some() {
                format!("Edit Camera on #{}", id.0)
            } else if patch.ability_system.is_some() {
                format!("Edit AbilitySystem on #{}", id.0)
            } else if patch.script.is_some() {
                format!("Edit Script on #{}", id.0)
            } else if patch.volume.is_some() {
                format!("Edit Volume on #{}", id.0)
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
        EngineCommand::Undo { .. } => "Undo".to_string(),
        EngineCommand::Redo { .. } => "Redo".to_string(),
        EngineCommand::Checkpoint { name } => format!("Checkpoint '{name}'"),
        EngineCommand::Rollback { name } => format!("Rollback '{name}'"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::render_settings::FootprintShape;
    use engine_ecs::components::{PixelMaterialComp, ProceduralSdfComp, Transform};
    use engine_ecs::world::EntityBlueprint;
    use engine_splat::sdf::{CsgOp, SdfShape};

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
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.4 },
                op: CsgOp::Union,
                res_override: None,
                splat_scale: 0.85,
                anisotropy: 0.25,
                jitter: 0.2,
            }),
            material: Some(PixelMaterialComp {
                color: [255, 80, 120],
                ramp_id: 5,
                footprint: FootprintShape::Diamond,
                opacity: 0.98,
                color_noise: 0.05,
                outline_group_id: 42,
                ..Default::default()
            }),
            ..Default::default()
        };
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

        let mut state = EngineState::new_default();
        // Stage C: EngineState::new_default() does NOT eagerly bake splats!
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
                patch: EntityPatch {
                    force_field: Some(Some(ForceFieldComp {
                        kind: ForceFieldKind::Wind,
                        strength: 6.0,
                        radius: 4.0,
                        direction: [1.0, 0.0, 0.0],
                        enabled: true,
                    })),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert!(state.world.export_blueprint(target_id).unwrap().force_field.is_some());
        assert!(state.dirty.needs_asset_sync());
        assert_eq!(state.assets.bake_count(), bakes_before);

        // Undo 2 steps -> ForceField removed & node re-activated, still 0 CPU rebakes (hits AssetServer cache!)
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 2 }, None)
            .unwrap();
        assert!(state.world.is_effective_active(target_id));
        assert!(state.world.export_blueprint(target_id).unwrap().force_field.is_none());
        assert_eq!(state.ensure_baked_world().splats.len(), splats_before);
        assert_eq!(state.assets.bake_count(), bakes_before);
    }

    #[test]
    fn patching_ability_system_or_script_triggers_zero_rebake_and_zero_instance_sync() {
        use engine_ecs::components::{AbilitySystemComp, ScriptComp};
        use engine_ecs::world::EntityPatch;

        let mut state = EngineState::new_default();
        let mut bus = CommandBus::new();
        state.dirty.clear();

        // Patch a CSG-child SDF entity with AbilitySystemComp & ScriptComp -> DirtyFlags::NONE!
        let csg_child_id = state.world.entity_ids()[1];
        assert!(state.world.has_csg_group_parent(csg_child_id));
        let (_r, dirty) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: csg_child_id,
                    patch: EntityPatch {
                        ability_system: Some(Some(AbilitySystemComp::combat_starter(
                            100.0, 50.0, 15.0,
                        ))),
                        script: Some(Some(ScriptComp::default())),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
        assert_eq!(dirty, DirtyFlags::NONE);
        assert!(state.dirty.is_empty());
        assert_eq!(state.assets.bake_count(), 0);
    }
}
