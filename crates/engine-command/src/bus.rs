use crate::command::*;
use engine_core::camera::OrbitCamera;
use engine_core::dirty::DirtyFlags;
use engine_core::palette::{PalettePreset, builtin_palettes};
use engine_ecs::components::EntityId;
use engine_ecs::world::GameWorld;
use engine_render::settings::RenderSettings;
use engine_scene::scene_doc::{SceneDoc, bake_world, builtin_world_by_name};
use engine_scene::spatial::{eval_world_sdf, query_splats_aabb, raycast_world_sdf};
use engine_splat::types::WorldBuffer;
use glam::Vec3;
use std::collections::HashMap;

/// Pending simulation/physics command forwarded to `engine-runtime` / `engine-physics-mpm`.
#[derive(Clone, Debug)]
pub enum RuntimeHook {
    SetSimControl(SimControl),
    StepSim { frames: u32, dt: Option<f32> },
    ApplyImpulse { pos: [f32; 3], impulse: [f32; 3], radius: f32 },
}

/// Authoritative engine document state mutated exclusively through `CommandBus`.
pub struct EngineState {
    pub world: GameWorld,
    pub baked_world: WorldBuffer,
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

        let baked_world = bake_world(&world, Some(bake_resolution));
        let mut camera = OrbitCamera::new_isometric();
        camera.frame_bounds(baked_world.center(), baked_world.radius());

        Self {
            world,
            baked_world,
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

    pub fn rebake_now(&mut self) {
        self.baked_world = bake_world(&self.world, Some(self.bake_resolution));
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

    fn restore_undo_snapshot(&mut self, snap: &StateSnapshot) -> DirtyFlags {
        self.world = snap.doc.to_world();
        self.camera = snap.camera.clone();
        self.settings = snap.settings.clone();
        self.palettes = snap.palettes.clone();
        self.selected_palette = snap.selected_palette.min(self.palettes.len().saturating_sub(1));
        self.bake_resolution = snap.bake_resolution;
        self.rebake_now();
        DirtyFlags::UPLOAD_WORLD | DirtyFlags::UPDATE_PALETTE | DirtyFlags::VIRTUAL_SIZE | DirtyFlags::REBUILD_MPM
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
        let mut total_dirty = DirtyFlags::NONE;
        let mut last_entity: Option<EntityId> = None;
        let mut mutates_state = false;

        for cmd in cmds {
            match apply_single_command(state, cmd) {
                Ok((dirty, ent, undoable)) => {
                    total_dirty |= dirty;
                    if ent.is_some() {
                        last_entity = ent;
                    }
                    mutates_state |= undoable;
                }
                Err(err) => {
                    // Atomic rollback on batch failure (including any queued runtime/physics hooks)
                    state.pending_runtime_hooks.truncate(hooks_len);
                    let _ = state.restore_undo_snapshot(&before);
                    return Err(err);
                }
            }
        }

        if total_dirty.contains(DirtyFlags::REBAKE_SDF) {
            state.rebake_now();
            total_dirty |= DirtyFlags::UPLOAD_WORLD | DirtyFlags::REBUILD_MPM;
        }
        if total_dirty.contains(DirtyFlags::FRAME_CAMERA) {
            state
                .camera
                .frame_bounds(state.baked_world.center(), state.baked_world.radius());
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
                "splat_count": state.baked_world.splats.len(),
                "bounds_min": state.baked_world.bounds_min.to_array(),
                "bounds_max": state.baked_world.bounds_max.to_array(),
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
            EngineQuery::AabbQuery { min, max } => {
                let res = query_splats_aabb(&state.baked_world, Vec3::from(min), Vec3::from(max));
                serde_json::to_value(res).map_err(|e| e.to_string())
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
                "splats": state.baked_world.splats.len(),
                "entities": state.world.entity_count(),
                "pixel_scale": state.settings.pixel_scale,
            })),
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
            Ok((DirtyFlags::REBAKE_SDF, Some(id), true))
        }
        EngineCommand::PatchEntity { id, patch } => {
            state.world.patch_entity(id, patch)?;
            Ok((DirtyFlags::REBAKE_SDF, Some(id), true))
        }
        EngineCommand::DeleteEntity { id } => {
            state
                .world
                .despawn(id)
                .ok_or_else(|| format!("Entity {} not found", id.0))?;
            Ok((DirtyFlags::REBAKE_SDF, Some(id), true))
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
        EngineCommand::Undo { .. }
        | EngineCommand::Redo { .. }
        | EngineCommand::Checkpoint { .. }
        | EngineCommand::Rollback { .. } => {
            Err("History meta-commands cannot be nested inside a multi-command batch".to_string())
        }
    }
}

fn command_label(cmd: &EngineCommand) -> String {
    match cmd {
        EngineCommand::LoadPreset { name } => format!("Load Preset '{name}'"),
        EngineCommand::LoadSceneDoc { doc, .. } => format!("Load Scene '{}'", doc.meta.name),
        EngineCommand::SpawnEntity { blueprint } => format!("Spawn '{}'", blueprint.name),
        EngineCommand::PatchEntity { id, patch } => {
            if let Some(act) = patch.active {
                format!("Set Active({act}) on #{}", id.0)
            } else if patch.solid.is_some() {
                format!("Edit SdfSolid on #{}", id.0)
            } else if patch.emitter.is_some() {
                format!("Edit Emitter on #{}", id.0)
            } else if patch.mpm_body.is_some() {
                format!("Edit MpmBody on #{}", id.0)
            } else if patch.cloth.is_some() {
                format!("Edit ClothSheet on #{}", id.0)
            } else if patch.force_field.is_some() {
                format!("Edit ForceField on #{}", id.0)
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
        EngineCommand::Undo { .. } => "Undo".to_string(),
        EngineCommand::Redo { .. } => "Redo".to_string(),
        EngineCommand::Checkpoint { name } => format!("Checkpoint '{name}'"),
        EngineCommand::Rollback { name } => format!("Rollback '{name}'"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::components::Transform;
    use engine_ecs::world::EntityBlueprint;
    use engine_splat::scene_script::SolidNode;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::types::{AnimMode, FootprintShape};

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

        // Spawn a new entity
        let bp = EntityBlueprint {
            id: None,
            name: "AgentOrb".into(),
            active: true,
            tags: vec!["agent_created".into()],
            transform: Transform {
                pos: [0.0, 2.5, 0.0],
                ..Default::default()
            },
            parent: None,
            solid: Some(SolidNode {
                name: "AgentOrb".into(),
                shape: SdfShape::Sphere { radius: 0.4 },
                op: CsgOp::Union,
                pos: [0.0, 2.5, 0.0],
                rot_deg: [0.0; 3],
                scale: [1.0; 3],
                color: [255, 80, 120],
                ramp_id: 5,
                kind_id: 42,
                footprint: FootprintShape::Diamond,
                density: 0.98,
                anisotropy: 0.25,
                splat_scale: 0.85,
                jitter: 0.2,
                color_noise: 0.05,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
            }),
            emitter: None,
            mpm_body: None,
            cloth: None,
            force_field: None,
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
        let mut bus = CommandBus::new();
        let target_id = state.world.entity_ids()[0];
        let splats_before = state.baked_world.splats.len();

        // Disable node -> splat count drops, active == false
        bus.execute(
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
        assert!(state.baked_world.splats.len() < splats_before);

        // Add ForceField component -> present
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

        // Undo 2 steps -> ForceField removed & node re-activated with original splats
        bus.execute(&mut state, CommandSource::Ui, EngineCommand::Undo { steps: 2 }, None)
            .unwrap();
        assert!(state.world.is_effective_active(target_id));
        assert!(state.world.export_blueprint(target_id).unwrap().force_field.is_none());
        assert_eq!(state.baked_world.splats.len(), splats_before);
    }
}
