use crate::ipc::PendingRpc;
use crate::schedule::EngineSchedule;
use engine_assets::asset_server::AssetServer;
use engine_assets::hot_reload::SceneHotReloader;
use engine_command::bus::{CommandBus, EngineState};
use engine_command::command::{CommandReceipt, CommandSource, EngineCommand, EngineQuery};
use engine_core::camera::OrbitCamera;
use engine_core::clock::FixedTimestep;
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_core::input::InputState;
use engine_core::render_settings::RenderSettings;
use engine_ecs::components::{
    AbilitySystemComp, DirectionalLightComp, EntityId, GlobalTransform, PixelMaterialComp,
    SplatAssetRefComp,
};
use engine_ecs::world::GameWorld;
use engine_gas::{GameplayEffectDef, GameplayEvent, GameplayTag};
use engine_gpu::splat_pool::{GpuInstance, GpuSplatPool, INSTANCE_FLAG_ACTIVE};
use engine_physics_mpm::solver::MpmSolver;
use engine_render::observability::{render_diagnostic_passes, render_turnaround_contact_sheet};
use engine_render::pipeline::SplatRenderer;
use engine_render::settings::DebugView;
use engine_scene::scene_doc::{
    SceneDoc, assemble_scene_instances, build_entity_gpu_instance_with_mat,
    build_entity_material_gpu, collect_scene_lighting_input, compute_instances_world_bounds,
    resolve_active_directional_light, resolve_effective_render_settings,
    resolve_entity_local_asset, resolve_picked_entity, resolve_primary_camera,
    world_from_external_splat_file,
};
use engine_scene::spatial::query_splats_aabb_instanced;
use engine_script::{LuauRuntime, ScriptLogLevel, ScriptStepOutput};
use engine_splat::types::SplatGpu;
use glam::{Mat4, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EngineMode {
    Edit,
    Play { paused: bool },
}

impl EngineMode {
    pub fn label(self) -> &'static str {
        match self {
            EngineMode::Edit => "EDIT",
            EngineMode::Play { paused: false } => "PLAY",
            EngineMode::Play { paused: true } => "PAUSED",
        }
    }

    pub fn is_playing(self) -> bool {
        matches!(self, EngineMode::Play { .. })
    }
}

/// Core runtime host shared identically by `claw-studio` (Editor), `claw-player` (Standalone),
/// and headless integration tests. Zero dependency on `winit` or `egui`.
pub struct EngineHost {
    pub state: EngineState,
    /// Cloned simulation world active only during Play mode; dropped on Stop for instant rollback.
    pub play_world: Option<GameWorld>,
    pub mode: EngineMode,
    pub bus: CommandBus,
    pub clock: FixedTimestep,
    pub pool: GpuSplatPool,
    pub mpm: MpmSolver,
    pub renderer: SplatRenderer,
    pub reloader: SceneHotReloader,
    /// Sandboxed Luau VM + Unreal GAS Coroutine AbilityTask runtime (Play mode only, clean rollback on Stop).
    pub scripts: LuauRuntime,
    /// Normalized keyboard input state fed by Studio/Player and exposed to Luau & GAS input bindings.
    pub input: InputState,
    /// Explicit 7-stage frame & reconciliation scheduler.
    pub schedule: EngineSchedule,
    /// Maps ECS `EntityId` -> slot index inside `pool.instances_buf` for O(1) zero-rebake updates.
    pub entity_to_instance: HashMap<EntityId, u32>,
    /// Maps ECS `EntityId` -> slot index inside `pool.materials_buf` for O(1) zero-rebake PBR/pixel updates.
    pub entity_to_material: HashMap<EntityId, u32>,
    /// Per-instance local-space AABBs matching `pool.instances_cpu` for O(instances) world-bounds refresh.
    instance_local_bounds: Vec<(Vec3, Vec3)>,
    /// Dedicated CPU mirror of `pool.rest_splats_buf` (decoupled from `state.baked_world` so
    /// failed `CommandBus::execute_batch` rollbacks can never corrupt the local-space GPU mirror).
    pool_splats_cpu: Vec<SplatGpu>,

    pub elapsed_anim: f32,
    pub fps_smooth: f32,
    pub frame_ms: f32,
    pub status_message: String,
    /// When true, renders using the active primary `CameraComp` entity instead of the free editor camera.
    pub preview_game_camera: bool,
    pub pending_rest_to_live_copy: bool,
    pub pending_mpm_reset: bool,
    pub pending_step_ticks: u32,
    pub pending_step_dt: Option<f32>,
    pending_sim_ticks: u32,
    pending_script_ticks: u32,
    pending_sim_dt: f32,
    play_world_visuals_dirty: bool,
    last_viewport_size: (u32, u32),
}

impl EngineHost {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        initial_scene: Option<&Path>,
    ) -> Self {
        let mut reloader = SceneHotReloader::new();
        let mut status_message = "Ready — Edit Mode".to_string();

        let state = if let Some(path) = initial_scene {
            match load_scene_into_state(path, &mut reloader) {
                Ok(st) => {
                    status_message = format!("Loaded {}", path.display());
                    st
                }
                Err(err) => {
                    log::error!("{err}");
                    status_message = err;
                    EngineState::new_default()
                }
            }
        } else {
            EngineState::new_default()
        };

        let pool = GpuSplatPool::new(device, 256);
        let mpm = MpmSolver::new(device);
        let vw = width.max(64);
        let vh = height.max(64);
        let renderer = SplatRenderer::new(
            device,
            queue,
            output_format,
            vw,
            vh,
            state.settings.pixel_scale,
            state.active_palette(),
            &state.settings,
        );

        let mut scripts =
            LuauRuntime::new(PathBuf::from("scripts")).expect("LuauRuntime initialization");
        scripts.register_cue_handler_module("cues/combat_cues");

        let mut host = Self {
            state,
            play_world: None,
            mode: EngineMode::Edit,
            bus: CommandBus::new(),
            clock: FixedTimestep::new(60.0),
            pool,
            mpm,
            renderer,
            reloader,
            scripts,
            input: InputState::new(),
            schedule: EngineSchedule::new(),
            entity_to_instance: HashMap::new(),
            entity_to_material: HashMap::new(),
            instance_local_bounds: Vec::new(),
            pool_splats_cpu: Vec::new(),
            elapsed_anim: 0.0,
            fps_smooth: 60.0,
            frame_ms: 16.6,
            status_message,
            preview_game_camera: false,
            pending_rest_to_live_copy: false,
            pending_mpm_reset: false,
            pending_step_ticks: 0,
            pending_step_dt: None,
            pending_sim_ticks: 0,
            pending_script_ticks: 0,
            pending_sim_dt: 1.0 / 60.0,
            play_world_visuals_dirty: false,
            last_viewport_size: (vw, vh),
        };
        // Execute initial sync stages ONCE — zero double-baking!
        let _ = host.run_sync_schedule(device, queue, None);
        host
    }

    pub(crate) fn last_viewport_size(&self) -> (u32, u32) {
        self.last_viewport_size
    }

    /// Run Command/Sync stages of `EngineSchedule` (`Command -> Hierarchy -> AssetSync -> InstanceSync`).
    pub fn run_sync_schedule(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        extra_dirty: Option<DirtySet>,
    ) -> Result<Option<String>, String> {
        let mut sched = std::mem::take(&mut self.schedule);
        let res = sched.run_sync_stages(self, device, queue, extra_dirty);
        self.schedule = sched;
        res
    }

    pub(crate) fn sync_world_to_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if MpmSolver::world_has_mpm(&self.state.world) {
            self.entity_to_material.clear();
            self.instance_local_bounds.clear();
            let wb = self.mpm.rebuild_from_world_with_assets(
                device,
                queue,
                &self.state.world,
                Some(&mut self.state.assets),
                Some(self.state.bake_resolution),
                &mut self.pool,
            );
            self.entity_to_instance = self
                .mpm
                .entity_to_instance()
                .cloned()
                .unwrap_or_default();
            self.state
                .set_scene_metrics(wb.bounds_min, wb.bounds_max, wb.splats.len());
            self.pool_splats_cpu = wb.splats;
        } else {
            self.mpm.clear();
            let assembled = assemble_scene_instances(
                &self.state.world,
                &mut self.state.assets,
                Some(self.state.bake_resolution),
            );
            self.pool.upload_rest_instanced(
                device,
                queue,
                &assembled.local_splats,
                &assembled.splat_instance_ids,
                &assembled.instances,
            );
            self.pool
                .upload_materials(device, queue, &assembled.materials);
            self.state.set_scene_metrics(
                assembled.bounds_min,
                assembled.bounds_max,
                assembled.local_splats.len(),
            );
            self.pool_splats_cpu = assembled.local_splats;
            self.instance_local_bounds = assembled.instance_local_bounds;
            self.entity_to_instance = assembled.entity_to_instance;
            self.entity_to_material = assembled.entity_to_material;
        }
        if self.mode.is_playing() {
            self.play_world = Some(clone_play_world_initialized(&self.state.world));
            self.scripts.reset_for_play();
            self.pending_rest_to_live_copy = true;
            self.pending_mpm_reset = true;
        }
    }

    /// O(1) GPU instance & material fast path: updates only changed 96B `GpuInstance` slots
    /// (Transform, Active) and 64B `MaterialGpu` slots (PBR, Emissive, ShadingModel, Footprint,
    /// Ramp, Outline Group) with ZERO CPU re-baking and ZERO splat buffer re-uploads!
    pub(crate) fn sync_instances_fast(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if MpmSolver::world_has_mpm(&self.state.world) || self.entity_to_instance.is_empty() {
            self.sync_world_to_gpu(device, queue);
            return;
        }
        for (&eid, &mat_slot) in &self.entity_to_material {
            if let Some(new_mat) = build_entity_material_gpu(&self.state.world, eid) {
                let changed = self
                    .pool
                    .materials_cpu
                    .get(mat_slot as usize)
                    .map(|cur| *cur != new_mat)
                    .unwrap_or(true);
                if changed {
                    self.pool.update_material_slot(queue, mat_slot, new_mat);
                }
            }
        }
        for (&eid, &inst_idx) in &self.entity_to_instance {
            let (mat_id, per_splat_mat) = self
                .pool
                .instances_cpu
                .get(inst_idx as usize)
                .map(|cur| {
                    (
                        cur.material_id(),
                        (cur.entity_id_flags[2] & engine_gpu::splat_pool::INSTANCE_FLAG_PER_SPLAT_MAT)
                            != 0,
                    )
                })
                .unwrap_or((0, false));
            if let Some(new_inst) =
                build_entity_gpu_instance_with_mat(&self.state.world, eid, mat_id, per_splat_mat)
            {
                let changed = self
                    .pool
                    .instances_cpu
                    .get(inst_idx as usize)
                    .map(|cur| *cur != new_inst)
                    .unwrap_or(true);
                if changed {
                    self.pool.update_single_instance(queue, inst_idx, new_inst);
                }
            }
        }
        let (bmin, bmax) =
            compute_instances_world_bounds(&self.pool.instances_cpu, &self.instance_local_bounds);
        self.state
            .set_scene_metrics(bmin, bmax, self.pool_splats_cpu.len());
        if self.mode.is_playing() {
            self.play_world = Some(clone_play_world_initialized(&self.state.world));
            self.scripts.reset_for_play();
        }
    }

    /// Sync only non-visual DirectionalLight / Camera entities (and their parent rig transforms)
    /// from `state.world` into `play_world` while preserving live GAS state, MPM particles,
    /// gameplay entity transforms, and Luau coroutines.
    pub(crate) fn sync_light_and_camera_to_play_world(&mut self) {
        use engine_ecs::components::{Active, CameraComp, Parent, Transform};
        use std::collections::HashSet;

        let Some(ref mut pw) = self.play_world else {
            self.play_world = Some(clone_play_world_initialized(&self.state.world));
            return;
        };

        let mut target_ids: HashSet<EntityId> = HashSet::new();
        for &eid in self.state.world.entity_ids() {
            let Some(src_e) = self.state.world.hecs_entity(eid) else {
                continue;
            };
            let is_light_or_cam = self
                .state
                .world
                .ecs
                .get::<&DirectionalLightComp>(src_e)
                .is_ok()
                || self.state.world.ecs.get::<&CameraComp>(src_e).is_ok()
                || pw
                    .hecs_entity(eid)
                    .map(|dst_e| {
                        pw.ecs.get::<&DirectionalLightComp>(dst_e).is_ok()
                            || pw.ecs.get::<&CameraComp>(dst_e).is_ok()
                    })
                    .unwrap_or(false);
            if is_light_or_cam {
                let mut cur = Some(eid);
                let mut depth = 0;
                while let Some(cid) = cur {
                    if depth > 32 || !target_ids.insert(cid) {
                        break;
                    }
                    depth += 1;
                    cur = self
                        .state
                        .world
                        .hecs_entity(cid)
                        .and_then(|ce| self.state.world.ecs.get::<&Parent>(ce).ok().map(|p| p.0));
                }
            }
        }

        for eid in target_ids {
            let (Some(src_e), Some(dst_e)) = (
                self.state.world.hecs_entity(eid),
                pw.hecs_entity(eid),
            ) else {
                continue;
            };
            if let Ok(tr) = self.state.world.ecs.get::<&Transform>(src_e) {
                let tr_val = *tr;
                let _ = pw.ecs.insert_one(dst_e, tr_val);
            }
            if let Ok(act) = self.state.world.ecs.get::<&Active>(src_e) {
                let act_val = *act;
                let _ = pw.ecs.insert_one(dst_e, act_val);
            }
            let src_light = self
                .state
                .world
                .ecs
                .get::<&DirectionalLightComp>(src_e)
                .ok()
                .map(|c| (*c).clone());
            match src_light {
                Some(l) => {
                    let _ = pw.ecs.insert_one(dst_e, l);
                }
                None => {
                    let _ = pw.ecs.remove_one::<DirectionalLightComp>(dst_e);
                }
            }
            let src_cam = self
                .state
                .world
                .ecs
                .get::<&CameraComp>(src_e)
                .ok()
                .map(|c| (*c).clone());
            match src_cam {
                Some(c) => {
                    let _ = pw.ecs.insert_one(dst_e, c);
                }
                None => {
                    let _ = pw.ecs.remove_one::<CameraComp>(dst_e);
                }
            }
        }
        pw.rebuild_children_and_transforms();
    }

    /// Returns active ECS world (`play_world` during Play, authoritative `state.world` during Edit).
    pub fn active_world(&self) -> &GameWorld {
        self.play_world.as_ref().unwrap_or(&self.state.world)
    }

    /// Find the first active enabled `DirectionalLightComp` entity and compute its world-space sun direction
    /// (pointing toward the sun = transformed local `+Z` axis).
    pub fn active_directional_light(&self) -> Option<(Vec3, DirectionalLightComp)> {
        resolve_active_directional_light(self.active_world())
    }

    /// Find the first active enabled `DirectionalLightComp` entity along with its ID and name
    /// (used by Studio UI to show active scene lighting status & jump-to-select).
    pub fn active_directional_light_entity(&self) -> Option<(EntityId, String, DirectionalLightComp)> {
        let world = self.active_world();
        let (id, _, light) =
            engine_scene::scene_doc::resolve_active_directional_light_with_id(world)?;
        let name = world
            .entity_summary(id)
            .map(|s| s.name)
            .unwrap_or_else(|| format!("Light_{}", id.0));
        Some((id, name, light))
    }

    /// Find the active primary `CameraComp` entity (falling back to any active `CameraComp`) and
    /// convert its `GlobalTransform` + projection parameters into an `OrbitCamera`.
    pub fn active_primary_camera(&self) -> Option<(OrbitCamera, EntityId)> {
        resolve_primary_camera(self.active_world(), &self.state.camera)
    }

    /// Copy the active primary `CameraComp` entity's viewpoint into `state.camera` (used by `claw-player` on startup).
    pub fn adopt_primary_camera(&mut self) -> bool {
        if let Some((cam, _)) = self.active_primary_camera() {
            self.state.camera = cam;
            true
        } else {
            false
        }
    }

    /// Compute effective frame `RenderSettings` with any active `DirectionalLightComp` entity applied live.
    pub fn effective_render_settings(&self) -> RenderSettings {
        resolve_effective_render_settings(self.active_world(), &self.state.settings)
    }

    /// Effective frame camera: returns the primary `CameraComp` when `preview_game_camera` is enabled,
    /// otherwise returns the free editor/runtime `state.camera`.
    pub fn effective_camera(&self) -> OrbitCamera {
        if self.preview_game_camera {
            if let Some((cam, _)) = self.active_primary_camera() {
                return cam;
            }
        }
        self.state.camera.clone()
    }

    pub fn enter_play(&mut self) {
        if self.mode.is_playing() {
            self.mode = EngineMode::Play { paused: false };
            return;
        }
        self.play_world = Some(clone_play_world_initialized(&self.state.world));
        self.scripts.reset_for_play();
        self.input.clear_all();
        self.play_world_visuals_dirty = false;
        self.clock.reset();
        self.pool.set_use_live(true);
        self.pending_rest_to_live_copy = true;
        self.pending_mpm_reset = true;
        self.pending_sim_ticks = 0;
        self.pending_script_ticks = 0;
        self.mode = EngineMode::Play { paused: false };
        self.status_message =
            "Entered Play Mode (Rest -> Live GPU snapshot + Luau/GAS + MPM active)".to_string();
    }

    pub fn pause_play(&mut self) {
        match self.mode {
            EngineMode::Play { paused } => {
                self.mode = EngineMode::Play { paused: !paused };
                self.status_message = if !paused {
                    "Simulation Paused (use Step to advance deterministically)".to_string()
                } else {
                    "Simulation Resumed".to_string()
                };
            }
            EngineMode::Edit => {
                self.enter_play();
                self.mode = EngineMode::Play { paused: true };
            }
        }
    }

    pub fn stop_play(&mut self) {
        self.play_world = None;
        self.scripts.reset_for_play();
        self.input.clear_all();
        if self.play_world_visuals_dirty {
            self.state.dirty.full_asset_rebuild = true;
            self.play_world_visuals_dirty = false;
        }
        self.pool.clear_live_overlay();
        self.pool_splats_cpu
            .truncate(self.pool.base_splat_count as usize);
        self.pool.set_use_live(false);
        self.mpm.clear_pending_impulse();
        self.renderer.reset_volume_sim();
        self.pending_rest_to_live_copy = false;
        self.pending_mpm_reset = false;
        self.pending_step_ticks = 0;
        self.pending_sim_ticks = 0;
        self.pending_script_ticks = 0;
        self.clock.reset();
        self.mode = EngineMode::Edit;
        self.status_message = "Stopped Play Mode — Restored Edit Snapshot".to_string();
    }

    pub fn step_sim(&mut self, frames: u32, dt: Option<f32>) {
        if !self.mode.is_playing() {
            self.enter_play();
            self.mode = EngineMode::Play { paused: true };
        }
        self.pending_step_ticks = self.pending_step_ticks.saturating_add(frames.max(1));
        self.pending_step_dt = dt;
    }

    pub fn load_file(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, path: &Path) -> Result<(), String> {
        if self.mode.is_playing() {
            self.stop_play();
        }
        let st = load_scene_into_state(path, &mut self.reloader)?;
        self.state = st;
        let _ = self.run_sync_schedule(device, queue, None);
        self.status_message = format!(
            "Loaded '{}' ({} splats, {} MPM particles)",
            self.state.world.meta.name,
            self.pool.splat_count,
            self.mpm.particle_count(),
        );
        Ok(())
    }

    /// Execute one command through `CommandBus` and immediately reconcile dirty GPU/runtime flags.
    pub fn execute_command(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: CommandSource,
        cmd: EngineCommand,
        coalesce_key: Option<&str>,
    ) -> Result<CommandReceipt, String> {
        let (mut receipt, dirty) = self
            .bus
            .execute(&mut self.state, source, cmd, coalesce_key)?;
        let hook_msg = self.reconcile_dirty(device, queue, dirty)?;
        if let Some(msg) = hook_msg {
            receipt.message = msg.clone();
            self.status_message = msg;
        } else {
            self.status_message = receipt.message.clone();
        }
        Ok(receipt)
    }

    pub fn execute_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: CommandSource,
        label: impl Into<String>,
        cmds: Vec<EngineCommand>,
    ) -> Result<CommandReceipt, String> {
        let (mut receipt, dirty) = self
            .bus
            .execute_batch(&mut self.state, source, label, cmds)?;
        let hook_msg = self.reconcile_dirty(device, queue, dirty)?;
        if let Some(msg) = hook_msg {
            receipt.message = msg.clone();
            self.status_message = msg;
        } else {
            self.status_message = receipt.message.clone();
        }
        Ok(receipt)
    }

    pub fn reconcile_dirty(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dirty: DirtyFlags,
    ) -> Result<Option<String>, String> {
        let extra = if dirty.is_empty() {
            None
        } else {
            Some(DirtySet::from_flags(dirty))
        };
        self.run_sync_schedule(device, queue, extra)
    }

    /// Poll RON/JSON hot-reloader and advance animation/simulation clocks for the current frame.
    pub fn tick_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
        viewport_w: u32,
        viewport_h: u32,
    ) -> u32 {
        let dt = dt.clamp(0.0001, 0.1);
        let inst_fps = 1.0 / dt;
        self.fps_smooth = self.fps_smooth * 0.9 + inst_fps * 0.1;
        self.frame_ms = 1000.0 / self.fps_smooth.max(1.0);

        if self.state.camera.auto_turntable {
            self.state.camera.yaw += dt * self.state.camera.turntable_speed;
        }

        // Poll RON/JSON hot-reloader (supports both modern orthogonal SceneDoc and legacy SceneScript!)
        if !self.mode.is_playing() {
            if let Some(changed_path) = self.reloader.poll_changed_path() {
                match SceneDoc::load_from_path(&changed_path) {
                    Ok(doc) => {
                        self.reloader.last_status = format!("Hot-reloaded '{}'", doc.meta.name);
                        let _ = self.execute_command(
                            device,
                            queue,
                            CommandSource::Cli,
                            EngineCommand::LoadSceneDoc {
                                doc,
                                reframe: false,
                            },
                            None,
                        );
                    }
                    Err(err) => {
                        log::warn!("Hot-reload error: {err}");
                        self.reloader.last_status = err.clone();
                        self.status_message = err;
                    }
                }
            }
        }

        let vw = viewport_w.max(64);
        let vh = viewport_h.max(64);
        self.last_viewport_size = (vw, vh);
        self.renderer
            .ensure_virtual_size(device, vw, vh, self.state.settings.pixel_scale);

        let (fixed_ticks, tick_dt) = match self.mode {
            EngineMode::Edit => {
                if self.state.settings.animate {
                    self.elapsed_anim += dt * self.state.settings.anim_speed;
                }
                (0, self.clock.fixed_dt)
            }
            EngineMode::Play { paused: false } => {
                let n = self.clock.accumulate(dt);
                self.elapsed_anim = self.clock.sim_time * self.state.settings.anim_speed;
                (n, self.clock.fixed_dt)
            }
            EngineMode::Play { paused: true } => {
                return self.promote_pending_step_ticks();
            }
        };

        self.pending_sim_ticks = self.pending_sim_ticks.saturating_add(fixed_ticks);
        self.pending_script_ticks = self.pending_script_ticks.saturating_add(fixed_ticks);
        self.pending_sim_dt = tick_dt;
        fixed_ticks
    }

    /// Promote queued `StepSim` ticks into `pending_sim_ticks` & `pending_script_ticks` and advance clock.
    fn promote_pending_step_ticks(&mut self) -> u32 {
        if self.pending_step_ticks == 0 {
            return 0;
        }
        let n = self.pending_step_ticks;
        self.pending_step_ticks = 0;
        let step_dt = self.pending_step_dt.take();
        let _ = self.clock.step_exact(n, step_dt);
        self.elapsed_anim = self.clock.sim_time * self.state.settings.anim_speed;
        self.pending_sim_ticks = self.pending_sim_ticks.saturating_add(n);
        self.pending_script_ticks = self.pending_script_ticks.saturating_add(n);
        self.pending_sim_dt = step_dt.unwrap_or(self.clock.fixed_dt);
        n
    }

    /// Stage 2 (`ScriptAndGasStage`): advance Luau scripts, GAS active effects/tags, and coroutine
    /// `AbilityTask`s by `pending_script_ticks`, feeding resulting impulses into `MpmSolver` BEFORE PhysicsStage.
    pub(crate) fn run_script_and_gas_ticks(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        self.promote_pending_step_ticks();
        if !self.mode.is_playing() || self.pending_script_ticks == 0 {
            self.pending_script_ticks = 0;
            return false;
        }
        let ticks = self.pending_script_ticks;
        self.pending_script_ticks = 0;
        let tick_dt = self.pending_sim_dt;
        let start_t = (self.clock.sim_time - (ticks as f32) * tick_dt).max(0.0);

        let mut merged_out = ScriptStepOutput::default();
        if let Some(mut pw) = self.play_world.take() {
            for t in 0..ticks {
                let step_time = start_t + ((t + 1) as f32) * tick_dt;
                let out = self.scripts.step_tick(
                    &mut pw,
                    tick_dt,
                    step_time,
                    &self.input.pressed,
                    &self.input.just_pressed,
                );
                // Consume edge triggers after the first fixed tick so 1 keypress fires once
                self.input.clear_edge_triggers();
                merged_out.impulses.extend(out.impulses);
                merged_out.fluid_impulses.extend(out.fluid_impulses);
                merged_out.cues.extend(out.cues);
                merged_out.dirty_instances.extend(out.dirty_instances);
                merged_out.structure_changed |= out.structure_changed;
                merged_out.volumes_changed |= out.volumes_changed;
                merged_out.logs.extend(out.logs);
            }
            self.play_world = Some(pw);
        }
        self.apply_play_world_script_output(device, queue, &merged_out);
        true
    }

    fn apply_play_world_script_output(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &ScriptStepOutput,
    ) {
        for &(pos, imp, rad) in &out.impulses {
            self.mpm.queue_impulse(pos, imp, rad);
        }
        for &(pos, dir, rad, strength) in &out.fluid_impulses {
            self.renderer.push_fluid_impulse(pos, dir, rad, strength);
        }
        if out.volumes_changed {
            self.state.dirty.flags.insert(DirtyFlags::VOLUMES);
        }
        if out.dirty_instances.is_empty() && !out.structure_changed {
            return;
        }
        let Some(ref pw) = self.play_world else {
            return;
        };
        self.play_world_visuals_dirty = true;

        if self.mpm.particle_count() > 0 {
            // 1. O(1) GPU instance updates for ALL base entities (static & MPM):
            //    supports hit-flash / shield tint overrides, Active visibility toggles,
            //    and delta-transform moves on static entities with ZERO MPM reset!
            for (&eid, &inst_idx) in &self.entity_to_instance {
                let active = pw.is_effective_active(eid);
                let mut new_inst = if !self.mpm.is_mpm_entity(eid) {
                    let cur_model = pw
                        .hecs_entity(eid)
                        .and_then(|e| pw.ecs.get::<&GlobalTransform>(e).ok().map(|g| g.0))
                        .unwrap_or(Mat4::IDENTITY);
                    let rest_model = self.mpm.static_rest_model(eid).unwrap_or(cur_model);
                    if !cur_model.abs_diff_eq(rest_model, 1e-4)
                        && rest_model.determinant().abs() > 1e-8
                    {
                        let delta = cur_model * rest_model.inverse();
                        GpuInstance::from_transform(eid.0, delta, active)
                    } else {
                        let mut inst = GpuInstance::identity_live(eid.0);
                        if !active {
                            inst.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                        }
                        inst
                    }
                } else {
                    let mut inst = GpuInstance::identity_live(eid.0);
                    if !active {
                        inst.entity_id_flags[2] &= !INSTANCE_FLAG_ACTIVE;
                    }
                    inst
                };

                if let Some(cur) = self.pool.instances_cpu.get(inst_idx as usize) {
                    new_inst.entity_id_flags[3] = cur.entity_id_flags[3];
                    new_inst.entity_id_flags[2] |=
                        cur.entity_id_flags[2] & engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT;
                }

                if let Some(m) = play_material_override(&self.state.world, pw, eid) {
                    new_inst = new_inst.with_tint_override(m.color, m.opacity_mult, true);
                }

                let changed = self
                    .pool
                    .instances_cpu
                    .get(inst_idx as usize)
                    .map(|cur| *cur != new_inst)
                    .unwrap_or(true);
                if changed {
                    self.pool.update_single_instance(queue, inst_idx, new_inst);
                }
            }

            // 2. Dynamic Play-mode overlay tail for runtime-spawned Pixel-GS VFX bursts / entities
            //    (appended at `[base_splat_count..]` in `live_splats_buf` with ZERO MPM reset!).
            let needs_overlay_sync = out.structure_changed
                || out
                    .dirty_instances
                    .iter()
                    .any(|id| !self.entity_to_instance.contains_key(id));
            if needs_overlay_sync {
                let res = self.state.bake_resolution.clamp(0.05, 0.35);
                let base_i = self.pool.base_instance_count;
                let mut overlay_splats: Vec<SplatGpu> = Vec::new();
                let mut overlay_inst_ids: Vec<u32> = Vec::new();
                let mut overlay_instances: Vec<GpuInstance> = Vec::new();
                let mut overlay_world_cpu: Vec<SplatGpu> = Vec::new();

                for &id in pw.entity_ids() {
                    if self.entity_to_instance.contains_key(&id) || !pw.is_effective_active(id) {
                        continue;
                    }
                    let Some((aid, model, ext_mat, is_external)) =
                        resolve_entity_local_asset(pw, id, &mut self.state.assets, res)
                    else {
                        continue;
                    };
                    let Some(asset) = self.state.assets.get(aid) else {
                        continue;
                    };
                    if asset.splats.is_empty() {
                        continue;
                    }
                    let inst_slot = base_i + overlay_instances.len() as u32;
                    let mut inst = GpuInstance::from_transform(id.0, model, true);
                    if is_external {
                        if let Some(ref m) = ext_mat {
                            inst = inst.with_tint_override(m.color, m.opacity, m.tint_override);
                        }
                    }
                    overlay_instances.push(inst);
                    let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
                    for &ls in &asset.splats {
                        overlay_splats.push(ls);
                        overlay_inst_ids.push(inst_slot);
                        overlay_world_cpu.push(if is_identity { ls } else { ls.transformed(model) });
                    }
                }

                self.pool.update_live_overlay(
                    device,
                    queue,
                    &overlay_splats,
                    &overlay_inst_ids,
                    &overlay_instances,
                );
                self.pool_splats_cpu
                    .truncate(self.pool.base_splat_count as usize);
                self.pool_splats_cpu.extend_from_slice(&overlay_world_cpu);
            }
            return;
        }

        // Non-MPM instanced scenes: update GPU instances directly from `play_world`!
        let any_csg_child = out
            .dirty_instances
            .iter()
            .any(|&eid| pw.has_csg_group_parent(eid));
        if out.structure_changed || any_csg_child || self.entity_to_instance.is_empty() {
            let assembled = assemble_scene_instances(
                pw,
                &mut self.state.assets,
                Some(self.state.bake_resolution),
            );
            self.pool.upload_rest_instanced(
                device,
                queue,
                &assembled.local_splats,
                &assembled.splat_instance_ids,
                &assembled.instances,
            );
            self.pool
                .upload_materials(device, queue, &assembled.materials);
            self.pool_splats_cpu = assembled.local_splats;
            self.instance_local_bounds = assembled.instance_local_bounds;
            self.entity_to_instance = assembled.entity_to_instance;
            self.entity_to_material = assembled.entity_to_material;
            self.pending_rest_to_live_copy = true;
        } else {
            // Mirror `sync_instances_fast`: diff ALL instanced entities so parent->child
            // transforms, active cascades, and live tint/flash overrides propagate in O(1)!
            for (&eid, &inst_idx) in &self.entity_to_instance {
                let (mat_id, per_splat_mat) = self
                    .pool
                    .instances_cpu
                    .get(inst_idx as usize)
                    .map(|cur| {
                        (
                            cur.entity_id_flags[3],
                            (cur.entity_id_flags[2]
                                & engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT)
                                != 0,
                        )
                    })
                    .unwrap_or((
                        self.entity_to_material.get(&eid).copied().unwrap_or(0),
                        false,
                    ));
                if let Some(mut new_inst) =
                    build_entity_gpu_instance_with_mat(pw, eid, mat_id, per_splat_mat)
                {
                    let is_external = pw
                        .hecs_entity(eid)
                        .map(|e| pw.ecs.get::<&SplatAssetRefComp>(e).is_ok())
                        .unwrap_or(false);
                    if !is_external {
                        if let Some(m) = play_material_override(&self.state.world, pw, eid) {
                            new_inst = new_inst.with_tint_override(m.color, m.opacity_mult, true);
                        }
                    }
                    let changed = self
                        .pool
                        .instances_cpu
                        .get(inst_idx as usize)
                        .map(|cur| *cur != new_inst)
                        .unwrap_or(true);
                    if changed {
                        self.pool.update_single_instance(queue, inst_idx, new_inst);
                    }
                }
            }
        }
    }

    fn ensure_play_world_for_gas(&mut self) {
        if !self.mode.is_playing() {
            self.enter_play();
            self.mode = EngineMode::Play { paused: true };
        }
    }

    pub(crate) fn handle_gas_activate_ability(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        ability_id: &str,
        target: Option<EntityId>,
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let sim_time = self.clock.sim_time;
        let res = if let Some(mut pw) = self.play_world.take() {
            let r = self
                .scripts
                .try_activate_ability(&mut pw, entity, ability_id, target, sim_time);
            self.play_world = Some(pw);
            r
        } else {
            Err("No active Play world".to_string())
        };
        match res {
            Ok((handle, out)) => {
                self.apply_play_world_script_output(device, queue, &out);
                let msg = format!(
                    "Activated '{ability_id}' on #{} (handle #{handle})",
                    entity.0
                );
                self.status_message = msg.clone();
                Ok(msg)
            }
            Err(err) => {
                self.scripts
                    .push_log(ScriptLogLevel::Warn, ability_id, err.clone());
                self.status_message = format!("GAS Activate failed: {err}");
                Err(err)
            }
        }
    }

    pub(crate) fn handle_gas_cancel_abilities(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        tags: &[GameplayTag],
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let sim_time = self.clock.sim_time;
        let (cnt, out) = if let Some(mut pw) = self.play_world.take() {
            let valid = pw
                .hecs_entity(entity)
                .map(|e| pw.ecs.get::<&AbilitySystemComp>(e).is_ok())
                .unwrap_or(false);
            if !valid {
                self.play_world = Some(pw);
                let err = format!("Entity #{} not found or has no AbilitySystemComp", entity.0);
                self.status_message = err.clone();
                return Err(err);
            }
            let r = self
                .scripts
                .cancel_abilities_with_tags(&mut pw, entity, tags, sim_time);
            self.play_world = Some(pw);
            r
        } else {
            return Err("No active Play world".to_string());
        };
        self.apply_play_world_script_output(device, queue, &out);
        let msg = format!("Cancelled {cnt} active ability(ies) on #{}", entity.0);
        self.status_message = msg.clone();
        Ok(msg)
    }

    pub(crate) fn handle_gas_apply_effect(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: EntityId,
        target: EntityId,
        effect: GameplayEffectDef,
        set_by_caller: BTreeMap<String, f32>,
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let eff_id = effect.id.clone();
        let sim_time = self.clock.sim_time;
        let mut cancel_out = ScriptStepOutput::default();
        let res = if let Some(mut pw) = self.play_world.take() {
            let r = self.scripts.apply_effect_with_custom_calc(
                &mut pw,
                source,
                target,
                effect,
                set_by_caller,
            );
            let canc_handles = pw
                .hecs_entity(target)
                .and_then(|e| {
                    pw.ecs
                        .get::<&mut AbilitySystemComp>(e)
                        .ok()
                        .map(|mut asc| asc.cancel_newly_blocked_abilities())
                })
                .unwrap_or_default();
            if !canc_handles.is_empty() {
                cancel_out = self
                    .scripts
                    .cancel_handles(&mut pw, target, &canc_handles, sim_time);
            }
            self.play_world = Some(pw);
            r
        } else {
            Err("No active Play world".to_string())
        };
        self.apply_play_world_script_output(device, queue, &cancel_out);
        match res {
            Ok(r) if r.applied => {
                let msg = format!("Applied GE '{eff_id}' -> #{} (stacks={})", target.0, r.stacks);
                self.status_message = msg.clone();
                Ok(msg)
            }
            Ok(r) => {
                let reason = r.reason.unwrap_or_else(|| "tag mismatch".into());
                let msg = format!("GE '{eff_id}' blocked: {reason}");
                self.status_message = msg.clone();
                Err(msg)
            }
            Err(err) => {
                self.status_message = format!("GE '{eff_id}' error: {err}");
                Err(err)
            }
        }
    }

    pub(crate) fn handle_gas_add_tag(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entity: EntityId,
        tag: &GameplayTag,
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let sim_time = self.clock.sim_time;
        let mut cancelled_count = 0usize;
        let mut cancel_out = ScriptStepOutput::default();
        if let Some(mut pw) = self.play_world.take() {
            let e = match pw.hecs_entity(entity) {
                Some(ent) => ent,
                None => {
                    self.play_world = Some(pw);
                    let err = format!("Entity #{} not found", entity.0);
                    self.status_message = err.clone();
                    return Err(err);
                }
            };
            let canc_opt = pw.ecs.get::<&mut AbilitySystemComp>(e).ok().map(|mut asc| {
                asc.add_loose_tag(tag);
                asc.cancel_newly_blocked_abilities()
            });
            let Some(canc) = canc_opt else {
                self.play_world = Some(pw);
                let err = format!("Entity #{} has no AbilitySystemComp", entity.0);
                self.status_message = err.clone();
                return Err(err);
            };
            cancelled_count = canc.len();
            if !canc.is_empty() {
                cancel_out = self.scripts.cancel_handles(&mut pw, entity, &canc, sim_time);
            }
            self.play_world = Some(pw);
        }
        self.apply_play_world_script_output(device, queue, &cancel_out);
        let msg = if cancelled_count > 0 {
            format!(
                "Added tag '{}' on #{} (interrupted {cancelled_count} ability)",
                tag.0, entity.0
            )
        } else {
            format!("Added tag '{}' on #{}", tag.0, entity.0)
        };
        self.status_message = msg.clone();
        Ok(msg)
    }

    pub(crate) fn handle_gas_remove_tag(
        &mut self,
        entity: EntityId,
        tag: &GameplayTag,
    ) -> Result<String, String> {
        self.ensure_play_world_for_gas();
        let Some(ref pw) = self.play_world else {
            return Err("No active Play world".to_string());
        };
        let e = pw
            .hecs_entity(entity)
            .ok_or_else(|| format!("Entity #{} not found", entity.0))?;
        let mut asc = pw
            .ecs
            .get::<&mut AbilitySystemComp>(e)
            .map_err(|_| format!("Entity #{} has no AbilitySystemComp", entity.0))?;
        asc.remove_loose_tag(tag);
        let msg = format!("Removed tag '{}' on #{}", tag.0, entity.0);
        self.status_message = msg.clone();
        Ok(msg)
    }

    pub(crate) fn handle_gas_send_event(&mut self, event: GameplayEvent) -> String {
        self.ensure_play_world_for_gas();
        let msg = format!("Queued GameplayEvent '{}' -> #{}", event.tag.0, event.target);
        self.status_message = msg.clone();
        self.scripts.send_gameplay_event(event);
        msg
    }

    pub(crate) fn handle_script_reload(&mut self, module: Option<&str>) -> Result<String, String> {
        let res = match module {
            Some(m) => self
                .scripts
                .reload_module(m)
                .map(|()| format!("Reloaded '{m}'")),
            None => self
                .scripts
                .reload_all()
                .map(|n| format!("Reloaded Luau script cache ({n} module(s))")),
        };
        match res {
            Ok(msg) => {
                self.status_message = msg.clone();
                Ok(msg)
            }
            Err(err) => {
                self.scripts
                    .push_log(ScriptLogLevel::Error, "ScriptReload", err.clone());
                self.status_message = format!("Script reload error: {err}");
                Err(err)
            }
        }
    }

    fn flush_pending_gpu_state(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.state.dirty.is_empty() || !self.state.pending_runtime_hooks.is_empty() {
            self.run_sync_stages_from_flush(device, queue);
        }
        if self.run_script_and_gas_ticks(device, queue) {
            self.schedule.metrics.script_gas_runs =
                self.schedule.metrics.script_gas_runs.saturating_add(1);
        }
        if self.pending_mpm_reset {
            self.mpm.reset_to_rest(queue);
            self.pending_mpm_reset = false;
        }
        if self.pending_rest_to_live_copy {
            let mut enc = device.create_command_encoder(&Default::default());
            self.pool.copy_rest_to_live(&mut enc);
            queue.submit(Some(enc.finish()));
            self.pending_rest_to_live_copy = false;
        }
        if self.mode.is_playing() && self.mpm.particle_count() > 0 && self.pending_sim_ticks > 0 {
            let ticks = self.pending_sim_ticks;
            self.pending_sim_ticks = 0;
            let tick_dt = self.pending_sim_dt;
            let debug_mode = self.state.settings.debug_view as u32;
            let start_t = (self.clock.sim_time - (ticks as f32) * tick_dt).max(0.0);
            for t in 0..ticks {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mpm_flush_step_tick"),
                });
                self.mpm.encode_step(
                    device,
                    queue,
                    &mut enc,
                    &self.pool,
                    1,
                    tick_dt,
                    start_t + (t as f32) * tick_dt,
                    debug_mode,
                );
                queue.submit(Some(enc.finish()));
            }
            self.schedule.metrics.physics_runs =
                self.schedule.metrics.physics_runs.saturating_add(1);
            device.poll(wgpu::Maintain::Wait);
        } else {
            self.pending_sim_ticks = 0;
        }
    }

    fn run_sync_stages_from_flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let _ = self.run_sync_schedule(device, queue, None);
    }

    /// Stage 6 (`PhysicsStage`): encode rest->live copy & unified WGSL MPM substeps.
    pub(crate) fn encode_physics_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) -> bool {
        self.promote_pending_step_ticks();
        if self.pending_mpm_reset {
            self.mpm.reset_to_rest(queue);
            self.pending_mpm_reset = false;
        }

        if self.mode.is_playing() && self.mpm.particle_count() > 0 {
            let ticks = self.pending_sim_ticks;
            self.pending_sim_ticks = 0;
            let tick_dt = self.pending_sim_dt;
            let debug_mode = self.state.settings.debug_view as u32;

            if ticks > 1 {
                let start_t = (self.clock.sim_time - (ticks as f32) * tick_dt).max(0.0);
                for t in 0..ticks {
                    let mut sub_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("mpm_step_tick"),
                    });
                    if t == 0 && self.pending_rest_to_live_copy {
                        self.pool.copy_rest_to_live(&mut sub_enc);
                        self.pending_rest_to_live_copy = false;
                    }
                    self.mpm.encode_step(
                        device,
                        queue,
                        &mut sub_enc,
                        &self.pool,
                        1,
                        tick_dt,
                        start_t + (t as f32) * tick_dt,
                        debug_mode,
                    );
                    queue.submit(Some(sub_enc.finish()));
                }
            } else {
                if self.pending_rest_to_live_copy {
                    self.pool.copy_rest_to_live(encoder);
                    self.pending_rest_to_live_copy = false;
                }
                self.mpm.encode_step(
                    device,
                    queue,
                    encoder,
                    &self.pool,
                    ticks,
                    tick_dt,
                    self.clock.sim_time,
                    debug_mode,
                );
            }
            return ticks > 0;
        }

        self.pending_sim_ticks = 0;
        if self.pending_rest_to_live_copy {
            self.pool.copy_rest_to_live(encoder);
            self.pending_rest_to_live_copy = false;
        }
        false
    }

    /// Collect live Point/Spot/Rect/Sky/Directional lighting + scene AABB and upload into `SplatRenderer`.
    fn sync_scene_lighting(&mut self, eff_settings: &RenderSettings) {
        let (bmin, bmax) = if !self.instance_local_bounds.is_empty() {
            compute_instances_world_bounds(&self.pool.instances_cpu, &self.instance_local_bounds)
        } else {
            (self.state.baked_world.bounds_min, self.state.baked_world.bounds_max)
        };
        let input = collect_scene_lighting_input(self.active_world(), bmin, bmax, eff_settings);
        self.renderer.set_scene_lighting(input);
        let elapsed = if self.mode.is_playing() {
            self.clock.sim_time as f32
        } else {
            self.elapsed_anim
        };
        let vol_input = if let Some(ref pw) = self.play_world {
            crate::volume_sync::collect_scene_volumes(
                pw,
                &mut self.state.assets,
                elapsed,
                eff_settings.volume.use_mip1,
            )
        } else {
            crate::volume_sync::collect_scene_volumes(
                &self.state.world,
                &mut self.state.assets,
                elapsed,
                eff_settings.volume.use_mip1,
            )
        };
        self.renderer.set_scene_volumes(vol_input);
    }

    /// Stage 6 (`RenderStage`): encode full RenderGraph WebGPU Pixel Gaussian Splat + UE5.9 PBR + GI pipeline.
    pub(crate) fn encode_render_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
        let eff_cam = self.effective_camera();
        let eff_settings = self.effective_render_settings();
        self.sync_scene_lighting(&eff_settings);
        self.renderer.encode_frame(
            device,
            queue,
            encoder,
            output_view,
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            self.elapsed_anim,
        );
    }

    /// Execute `EngineSchedule` Stages 5..6 (`PhysicsStage -> RenderStage`) into the shared CommandEncoder.
    pub fn encode_render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
        let mut sched = std::mem::take(&mut self.schedule);
        sched.run_gpu_frame_stages(self, device, queue, encoder, output_view);
        self.schedule = sched;
    }

    /// Drain incoming JSON-RPC 2.0 requests from `IpcServer` on the main loop (zero locks!).
    pub fn drain_rpc(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rx: &crossbeam_channel::Receiver<PendingRpc>,
        max_per_frame: usize,
    ) -> usize {
        let mut processed = 0;
        while processed < max_per_frame {
            let Ok(req) = rx.try_recv() else {
                break;
            };
            let res = self.handle_rpc(device, queue, &req.method, req.params);
            let _ = req.reply.send(res);
            processed += 1;
        }
        processed
    }

    pub fn handle_rpc(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, (i32, String)> {
        match method {
            "rpc.discover" => Ok(serde_json::json!({
                "protocol": "codeclaw-jsonrpc-2.0",
                "version": 1,
                "methods": [
                    "rpc.discover",
                    "engine.exec",
                    "engine.batch",
                    "engine.query",
                    "engine.render_shot",
                    "engine.render_turn",
                    "engine.render_passes",
                    "engine.physics_stats"
                ]
            })),
            "engine.physics_stats" => {
                self.flush_pending_gpu_state(device, queue);
                let stats = self.mpm.readback_stats(device, queue);
                serde_json::to_value(stats).map_err(|e| (-32603, e.to_string()))
            }
            "engine.exec" => {
                let cmd: EngineCommand = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid EngineCommand: {e}")))?;
                let receipt = self
                    .execute_command(device, queue, CommandSource::Rpc, cmd, None)
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.batch" => {
                #[derive(serde::Deserialize)]
                struct BatchReq {
                    label: String,
                    commands: Vec<EngineCommand>,
                }
                let batch: BatchReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid batch params: {e}")))?;
                let receipt = self
                    .execute_batch(device, queue, CommandSource::Rpc, batch.label, batch.commands)
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(receipt).map_err(|e| (-32603, e.to_string()))
            }
            "engine.query" => {
                let q: EngineQuery = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid EngineQuery: {e}")))?;
                match q {
                    EngineQuery::PickPixel { px } => {
                        let sc = self.state.settings.pixel_scale.max(1);
                        let pick =
                            self.renderer
                                .pick_virtual_pixel(device, queue, px[0] / sc, px[1] / sc);
                        let matched = if pick.hit {
                            resolve_picked_entity(self.active_world(), pick.entity_id, pick.kind_id)
                        } else {
                            None
                        };
                        Ok(serde_json::json!({
                            "pick": pick,
                            "matched_entity": matched,
                        }))
                    }
                    EngineQuery::AabbQuery { min, max } => {
                        self.flush_pending_gpu_state(device, queue);
                        let res = query_splats_aabb_instanced(
                            &self.pool_splats_cpu,
                            &self.pool.instances_cpu,
                            &self.pool.splat_instance_ids_cpu,
                            &self.pool.materials_cpu,
                            Vec3::from(min),
                            Vec3::from(max),
                        );
                        serde_json::to_value(res).map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::RuntimeMetrics => {
                        self.flush_pending_gpu_state(device, queue);
                        Ok(serde_json::json!({
                            "mode": self.mode.label(),
                            "fps": self.fps_smooth,
                            "frame_ms": self.frame_ms,
                            "sim_ticks": self.clock.tick_count,
                            "sim_time": self.clock.sim_time,
                            "splats": self.pool.splat_count,
                            "mpm_particles": self.mpm.particle_count(),
                            "mpm_rigid_bodies": self.mpm.rigid_body_count(),
                            "mpm_cloth_sheets": self.mpm.cloth_sheet_count(),
                            "entities": self.active_world().entity_count(),
                            "virtual_size": self.renderer.virtual_size(),
                            "pixel_scale": self.state.settings.pixel_scale,
                            "schedule": self.schedule.metrics,
                            "script_tasks": self.scripts.running_task_count(),
                            "script_logs": self.scripts.logs.len(),
                        }))
                    }
                    EngineQuery::GasInspect { entity } => {
                        self.flush_pending_gpu_state(device, queue);
                        let world = self.active_world();
                        let e = world
                            .hecs_entity(entity)
                            .ok_or_else(|| (-32000, format!("Entity {} not found", entity.0)))?;
                        let asc = world.ecs.get::<&AbilitySystemComp>(e).map_err(|_| {
                            (
                                -32000,
                                format!("Entity {} has no AbilitySystemComp", entity.0),
                            )
                        })?;
                        serde_json::to_value(asc.inspect_snapshot())
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    EngineQuery::ScriptLogs { limit } => {
                        self.flush_pending_gpu_state(device, queue);
                        let max = limit.unwrap_or(64).min(256);
                        let start = self.scripts.logs.len().saturating_sub(max);
                        serde_json::to_value(&self.scripts.logs[start..])
                            .map_err(|e| (-32603, e.to_string()))
                    }
                    other => self
                        .bus
                        .query_cpu(&self.state, other)
                        .map_err(|e| (-32000, e)),
                }
            }
            "engine.render_shot" => {
                #[derive(serde::Deserialize)]
                struct ShotReq {
                    out: PathBuf,
                    #[serde(default)]
                    scale: Option<u32>,
                    #[serde(default)]
                    pass: Option<DebugView>,
                }
                let req: ShotReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid render_shot params: {e}")))?;
                let old_view = self.state.settings.debug_view;
                if let Some(dv) = req.pass {
                    self.state.settings.debug_view = dv;
                }
                self.flush_pending_gpu_state(device, queue);
                let sc = req.scale.unwrap_or(self.state.settings.pixel_scale).clamp(1, 8);
                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let export_res = self.renderer.export_frame_png(
                    device,
                    queue,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    self.elapsed_anim,
                    sc,
                    &req.out,
                );
                self.schedule.metrics.render_runs =
                    self.schedule.metrics.render_runs.saturating_add(1);
                self.state.settings.debug_view = old_view;
                let (ew, eh) = export_res.map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "output": req.out.display().to_string(),
                    "width": ew,
                    "height": eh,
                }))
            }
            "engine.render_turn" => {
                self.flush_pending_gpu_state(device, queue);
                #[derive(serde::Deserialize)]
                struct TurnReq {
                    out: PathBuf,
                    #[serde(default = "def_8")]
                    angles: u32,
                    #[serde(default = "def_4")]
                    cols: u32,
                    #[serde(default = "def_360")]
                    tile_width: u32,
                    #[serde(default = "def_270")]
                    tile_height: u32,
                }
                fn def_8() -> u32 { 8 }
                fn def_4() -> u32 { 4 }
                fn def_360() -> u32 { 360 }
                fn def_270() -> u32 { 270 }
                let req: TurnReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid render_turn params: {e}")))?;
                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let (sw, sh) = render_turnaround_contact_sheet(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    req.angles,
                    req.cols,
                    req.tile_width,
                    req.tile_height,
                    self.elapsed_anim,
                    &req.out,
                )
                .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "output": req.out.display().to_string(),
                    "angles": req.angles,
                    "width": sw,
                    "height": sh,
                }))
            }
            "engine.render_passes" => {
                self.flush_pending_gpu_state(device, queue);
                #[derive(serde::Deserialize)]
                struct PassesReq {
                    out_dir: PathBuf,
                    #[serde(default = "def_640")]
                    width: u32,
                    #[serde(default = "def_400")]
                    height: u32,
                }
                fn def_640() -> u32 { 640 }
                fn def_400() -> u32 { 400 }
                let req: PassesReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid render_passes params: {e}")))?;
                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let files = render_diagnostic_passes(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    req.width,
                    req.height,
                    self.elapsed_anim,
                    &req.out_dir,
                )
                .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({ "files": files }))
            }
            _ => Err((-32601, format!("Method '{method}' not found"))),
        }
    }
}

fn load_scene_into_state(
    path: &Path,
    reloader: &mut SceneHotReloader,
) -> Result<EngineState, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "ron" || ext == "json" {
        let doc = SceneDoc::load_from_path(path)?;
        reloader.watch(path.to_path_buf());
        Ok(EngineState::from_world(doc.to_world()))
    } else {
        let mut assets = AssetServer::new();
        let world = world_from_external_splat_file(path, &mut assets)?;
        reloader.clear();
        Ok(EngineState::from_world_and_assets(world, assets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc::IpcServer;
    use engine_gpu::context::GpuContext;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn edit_play_rollback_and_rpc_dispatch_in_process() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            300,
            None,
        );

        let disc = host
            .handle_rpc(&gpu.device, &gpu.queue, "rpc.discover", serde_json::Value::Null)
            .unwrap();
        assert_eq!(disc["version"], 1);

        // Enter Play mode via RPC
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "set_sim_control", "control": "play" }),
        )
        .unwrap();
        assert_eq!(host.mode, EngineMode::Play { paused: false });
        assert!(host.pool.use_live);

        // Step deterministic frames while paused
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "set_sim_control", "control": "pause" }),
        )
        .unwrap();
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "step_sim", "frames": 5, "dt": null }),
        )
        .unwrap();
        let ticks = host.tick_frame(&gpu.device, &gpu.queue, 0.016, 480, 300);
        assert_eq!(ticks, 5);
        assert_eq!(host.clock.tick_count, 5);

        // Stop -> O(1) rollback back to Edit mode & rest buffer
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "set_sim_control", "control": "stop" }),
        )
        .unwrap();
        assert_eq!(host.mode, EngineMode::Edit);
        assert!(!host.pool.use_live);
        assert!(host.play_world.is_none());
        assert_eq!(host.clock.tick_count, 0);
    }

    #[test]
    fn live_ipc_jsonrpc_roundtrip_and_edit_play_rollback() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            300,
            None,
        );

        let server = match IpcServer::start("test-studio", "Floating Island", Arc::new(|| {}), false) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Skipping loopback TCP test (bind restricted): {e}");
                return;
            }
        };
        let endpoint = server.descriptor.endpoint.clone();
        let token = server.descriptor.token.clone();

        let client_handle = thread::spawn(move || -> Result<(), String> {
            let call = |method: &str, params: serde_json::Value| -> Result<serde_json::Value, String> {
                let body = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": method,
                    "params": params,
                });
                let resp = ureq::post(&endpoint)
                    .set("Authorization", &format!("Bearer {token}"))
                    .send_json(body)
                    .map_err(|e| format!("{e}"))?;
                resp.into_json().map_err(|e| format!("{e}"))
            };

            let disc = match call("rpc.discover", serde_json::Value::Null) {
                Ok(v) => v,
                Err(e) if e.contains("10013") || e.contains("PermissionDenied") => {
                    return Err("SANDBOX_LOOPBACK_DENIED".to_string());
                }
                Err(e) => return Err(e),
            };
            assert_eq!(disc["result"]["version"], 1);

            let play_resp = call(
                "engine.exec",
                serde_json::json!({ "type": "set_sim_control", "control": "play" }),
            )?;
            assert!(play_resp["result"]["command_id"].as_u64().is_some());

            let metrics = call(
                "engine.query",
                serde_json::json!({ "type": "runtime_metrics" }),
            )?;
            assert_eq!(metrics["result"]["mode"], "PLAY");

            let stop_resp = call(
                "engine.exec",
                serde_json::json!({ "type": "set_sim_control", "control": "stop" }),
            )?;
            assert!(stop_resp["result"]["command_id"].as_u64().is_some());

            let metrics2 = call(
                "engine.query",
                serde_json::json!({ "type": "runtime_metrics" }),
            )?;
            assert_eq!(metrics2["result"]["mode"], "EDIT");
            Ok(())
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !client_handle.is_finished() && std::time::Instant::now() < deadline {
            host.drain_rpc(&gpu.device, &gpu.queue, &server.rx, 8);
            thread::sleep(Duration::from_millis(5));
        }
        match client_handle.join().expect("client thread panic") {
            Ok(()) => {
                assert_eq!(host.mode, EngineMode::Edit);
                assert!(!host.pool.use_live);
            }
            Err(e) if e == "SANDBOX_LOOPBACK_DENIED" => {
                eprintln!("Loopback HTTP connect blocked by sandbox; re-run unsandboxed to verify TCP wire.");
            }
            Err(e) => panic!("Live IPC client failed: {e}"),
        }
    }

    #[test]
    fn mpm_playground_play_step_stats_and_rollback() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );

        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "load_preset", "name": "mpm_playground" }),
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 1500);
        assert_eq!(host.mpm.rigid_body_count(), 2);
        assert_eq!(host.mpm.cloth_sheet_count(), 1);

        // Enter play & step 8 frames through host encoder
        host.enter_play();
        host.pause_play();
        host.step_sim(8, Some(1.0 / 60.0));
        let ticks = host.tick_frame(&gpu.device, &gpu.queue, 0.016, 320, 200);
        assert_eq!(ticks, 8);

        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mpm_rt_dummy"),
            size: wgpu::Extent3d {
                width: 320,
                height: 200,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = dummy.create_view(&Default::default());
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
        gpu.queue.submit(Some(enc.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);

        let stats = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.physics_stats",
                serde_json::Value::Null,
            )
            .unwrap();
        assert_eq!(stats["nan_count"], 0);
        assert!(stats["avg_speed"].as_f64().unwrap() > 0.05);

        host.stop_play();
        assert_eq!(host.mode, EngineMode::Edit);
        assert!(!host.pool.use_live);

        // Regression test: back-to-back RPCs starting from Edit mode (ApplyImpulse -> StepSim -> physics_stats)
        // must preserve the impulse across deferred reset_to_rest and step synchronously without tick_frame().
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({
                "type": "apply_impulse",
                "pos": [0.0, 0.8, 0.0],
                "impulse": [0.0, 8.0, 0.0],
                "radius": 3.0
            }),
        )
        .unwrap();
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.exec",
            serde_json::json!({ "type": "step_sim", "frames": 4, "dt": null }),
        )
        .unwrap();
        let post_stats = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.physics_stats",
                serde_json::Value::Null,
            )
            .unwrap();
        assert_eq!(host.clock.tick_count, 4);
        assert_eq!(post_stats["nan_count"], 0);
        assert!(
            post_stats["max_speed"].as_f64().unwrap() > 2.5,
            "expected queued impulse to impart velocity across Edit->StepSim transition, got {:?}",
            post_stats
        );
    }

    #[test]
    fn gpu_instancing_exact_entity_pick_and_zero_rebake_transform_active() {
        use engine_ecs::components::{PixelMaterialComp, ProceduralSdfComp, Transform};
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};
        use engine_splat::sdf::{CsgOp, SdfShape};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );

        // Build a scene with 2 standalone spheres sharing the EXACT SAME procedural SDF & outline_group_id=1
        // so only exact 64-bit GPU EntityId picking can distinguish them!
        let mut world = GameWorld::new(SceneMeta {
            name: "InstancingTest".into(),
            default_res: 0.14,
            ..Default::default()
        });
        let sdf = ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.65 },
            op: CsgOp::Union,
            res_override: None,
            splat_scale: 1.0,
            anisotropy: 0.25,
            jitter: 0.0,
        };
        let mat = PixelMaterialComp {
            color: [230, 80, 70],
            outline_group_id: 1, // Deliberately identical kind_id!
            ..Default::default()
        };
        let id_left = world.spawn_blueprint(EntityBlueprint {
            name: "LeftSphere".into(),
            transform: Transform {
                pos: [-1.4, 0.0, 0.0],
                ..Default::default()
            },
            sdf: Some(sdf.clone()),
            material: Some(mat.clone()),
            ..Default::default()
        });
        let id_right = world.spawn_blueprint(EntityBlueprint {
            name: "RightSphere".into(),
            transform: Transform {
                pos: [1.4, 0.0, 0.0],
                ..Default::default()
            },
            sdf: Some(sdf),
            material: Some(mat),
            ..Default::default()
        });
        let doc = SceneDoc::from_world(&world);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc,
                reframe: false,
            },
            None,
        )
        .unwrap();

        // Point camera straight along -Z at origin (front view)
        host.state.camera.target = glam::Vec3::ZERO;
        host.state.camera.yaw = 0.0;
        host.state.camera.pitch = 0.0;
        host.state.camera.distance = 6.5;
        host.state.settings.pixel_scale = 2;
        host.tick_frame(&gpu.device, &gpu.queue, 0.016, 320, 240);

        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inst_test_rt"),
            size: wgpu::Extent3d {
                width: 320,
                height: 240,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = dummy.create_view(&Default::default());
        let render_once = |h: &mut EngineHost| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            h.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
            gpu.queue.submit(Some(enc.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        };

        render_once(&mut host);
        let (vw, vh) = host.renderer.virtual_size();
        // Project world positions of LeftSphere and RightSphere to virtual pixel coordinates
        let (uv_left, _) = host
            .state
            .camera
            .world_to_screen_uv(glam::Vec3::new(-1.4, 0.0, 0.0), vw, vh)
            .unwrap();
        let (uv_right, _) = host
            .state
            .camera
            .world_to_screen_uv(glam::Vec3::new(1.4, 0.0, 0.0), vw, vh)
            .unwrap();
        let pick_l = host.renderer.pick_virtual_pixel(
            &gpu.device,
            &gpu.queue,
            (uv_left.x * vw as f32) as u32,
            (uv_left.y * vh as f32) as u32,
        );
        let pick_r = host.renderer.pick_virtual_pixel(
            &gpu.device,
            &gpu.queue,
            (uv_right.x * vw as f32) as u32,
            (uv_right.y * vh as f32) as u32,
        );
        assert!(pick_l.hit, "LeftSphere should be hit");
        assert!(pick_r.hit, "RightSphere should be hit");
        assert_eq!(pick_l.entity_id, id_left.0, "exact EntityId pick for LeftSphere");
        assert_eq!(pick_r.entity_id, id_right.0, "exact EntityId pick for RightSphere");
        assert_ne!(pick_l.entity_id, pick_r.entity_id);

        // Now verify ZERO re-bake AND ZERO rest_splats_buf re-upload on Transform move + Active toggle!
        let bakes_before = host.state.assets.bake_count();
        let uploads_before = host.pool.splat_upload_count();
        let inst_writes_before = host.pool.instance_write_count();

        // 1. Move RightSphere to origin (0, 0, 0)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: id_right,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [0.0, 0.0, 0.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        // 2. Hide LeftSphere via Active = false
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: id_left,
                patch: EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();

        assert_eq!(
            host.state.assets.bake_count(),
            bakes_before,
            "Transform + Active edits must incur ZERO CPU SDF bakes"
        );
        assert_eq!(
            host.pool.splat_upload_count(),
            uploads_before,
            "Transform + Active edits must incur ZERO rest_splats_buf uploads"
        );
        assert!(
            host.pool.instance_write_count() >= inst_writes_before + 2,
            "Expected O(1) 96B GPU instance updates"
        );

        render_once(&mut host);
        // LeftSphere's old pixel must now be empty (culled on GPU!)
        let pick_l_after = host.renderer.pick_virtual_pixel(
            &gpu.device,
            &gpu.queue,
            (uv_left.x * vw as f32) as u32,
            (uv_left.y * vh as f32) as u32,
        );
        assert!(!pick_l_after.hit, "Inactive LeftSphere must be culled on GPU");

        // Center pixel must now hit RightSphere!
        let pick_center = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(pick_center.hit, "Moved RightSphere must be hit at center");
        assert_eq!(pick_center.entity_id, id_right.0);

        // 3. Re-enable LeftSphere (false -> true) — STILL zero rebakes and zero splat uploads!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: id_left,
                patch: EntityPatch {
                    active: Some(true),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(host.state.assets.bake_count(), bakes_before);
        assert_eq!(host.pool.splat_upload_count(), uploads_before);
        render_once(&mut host);
        let pick_l_restored = host.renderer.pick_virtual_pixel(
            &gpu.device,
            &gpu.queue,
            (uv_left.x * vw as f32) as u32,
            (uv_left.y * vh as f32) as u32,
        );
        assert!(pick_l_restored.hit, "Re-enabled LeftSphere must render again");
        assert_eq!(pick_l_restored.entity_id, id_left.0);
    }

    #[test]
    fn gpu_instancing_edge_cases_inactive_csg_small_scale_normals_and_batch_rollback() {
        use engine_core::render_settings::{AnimMode, FootprintShape};
        use engine_ecs::components::{
            CsgGroupComp, PixelMaterialComp, ProceduralSdfComp, SplatAssetRefComp, Transform,
        };
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};
        use engine_splat::sdf::{CsgOp, SdfShape};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.state.camera.target = Vec3::ZERO;
        host.state.camera.yaw = 0.0;
        host.state.camera.pitch = 0.0;
        host.state.camera.distance = 5.0;
        host.state.settings.pixel_scale = 2;
        host.tick_frame(&gpu.device, &gpu.queue, 0.016, 320, 240);

        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inst_edge_rt"),
            size: wgpu::Extent3d {
                width: 320,
                height: 240,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = dummy.create_view(&Default::default());
        let render_once = |h: &mut EngineHost| {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            h.encode_render_to_view(&gpu.device, &gpu.queue, &mut enc, &view);
            gpu.queue.submit(Some(enc.finish()));
            gpu.device.poll(wgpu::Maintain::Wait);
        };

        // 1. Inactive CsgGroupComp loaded inactive -> must survive full sync & appear on active=true with 0 rebakes!
        let mut world = GameWorld::new(SceneMeta {
            name: "EdgeCases".into(),
            default_res: 0.14,
            ..Default::default()
        });
        let group_id = world.spawn_blueprint(EntityBlueprint {
            name: "HiddenGroup".into(),
            active: false,
            csg_group: Some(CsgGroupComp { resolution: None }),
            ..Default::default()
        });
        let _child_id = world.spawn_blueprint(EntityBlueprint {
            name: "GroupBall".into(),
            parent: Some(group_id),
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.7 },
                op: CsgOp::Union,
                res_override: None,
                splat_scale: 1.0,
                anisotropy: 0.25,
                jitter: 0.0,
            }),
            material: Some(PixelMaterialComp {
                color: [90, 210, 140],
                outline_group_id: 3,
                ..Default::default()
            }),
            ..Default::default()
        });
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: false,
            },
            None,
        )
        .unwrap();
        let (vw, vh) = host.renderer.virtual_size();
        render_once(&mut host);
        let p_hidden = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(!p_hidden.hit, "Initially inactive CsgGroupComp must be culled");

        let bakes = host.state.assets.bake_count();
        let uploads = host.pool.splat_upload_count();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: group_id,
                patch: EntityPatch {
                    active: Some(true),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(host.state.assets.bake_count(), bakes);
        assert_eq!(host.pool.splat_upload_count(), uploads);
        render_once(&mut host);
        let p_shown = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(p_shown.hit, "Re-activated CsgGroupComp must appear!");
        assert_eq!(p_shown.entity_id, group_id.0);
        assert_eq!(p_shown.kind_id, 3);

        // 2. Stale bounds fix + Failed execute_batch rollback must NOT corrupt pool_splats_cpu / AabbQuery!
        host.execute_batch(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            "MoveAndFrame",
            vec![
                EngineCommand::PatchEntity {
                    id: group_id,
                    patch: EntityPatch {
                        transform: Some(Transform {
                            pos: [3.0, 0.0, 0.0],
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                },
                EngineCommand::FrameCamera,
            ],
        )
        .unwrap();
        assert!(
            (host.state.baked_world.center().x - 3.0).abs() < 0.25,
            "bounds_min/max must refresh on SYNC_INSTANCES"
        );
        assert!(
            (host.state.camera.target.x - 3.0).abs() < 0.25,
            "FrameCamera after SYNC_INSTANCES move must frame new location"
        );

        let fail_res = host.execute_batch(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            "WillRollback",
            vec![
                EngineCommand::PatchEntity {
                    id: group_id,
                    patch: EntityPatch {
                        transform: Some(Transform {
                            pos: [-5.0, 0.0, 0.0],
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                },
                EngineCommand::DeleteEntity {
                    id: EntityId(999_999),
                },
            ],
        );
        assert!(fail_res.is_err());
        let aabb = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::json!({
                    "type": "aabb_query",
                    "min": [2.0, -1.5, -1.5],
                    "max": [4.0, 1.5, 1.5]
                }),
            )
            .unwrap();
        assert!(
            aabb["splat_count"].as_u64().unwrap() > 10,
            "Failed execute_batch must not double-transform or corrupt pool_splats_cpu: {aabb:?}"
        );

        // 3. Small-scale (0.02) + reflection (-0.02 on X) GPU normal accuracy & external material override zero-rebake!
        let big_local = SplatGpu::new(
            Vec3::ZERO,
            1.0,
            [900.0, 0.0, 0.0, 900.0, 0.0, 900.0], // scaled by 0.02 -> radius ~0.6 in world space
            [200, 120, 80],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            Vec3::new(0.0, 0.0, 1.0), // Facing +Z (toward camera), NOT +Y!
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let aid = host.state.assets.insert_raw(
            "tiny_scale_asset",
            Some("virtual://tiny_scale.splat".into()),
            vec![big_local],
        );
        let mut w2 = GameWorld::new(SceneMeta::default());
        let ext_id = w2.spawn_blueprint(EntityBlueprint {
            name: "TinyScaledExt".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                rot_deg: [0.0; 3],
                scale: [-0.02, 0.02, 0.02], // Tiny uniform scale + X reflection
            },
            splat_asset: Some(SplatAssetRefComp {
                asset: aid,
                source_uri: Some("virtual://tiny_scale.splat".into()),
            }),
            ..Default::default()
        });
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&w2),
                reframe: false,
            },
            None,
        )
        .unwrap();
        host.state.camera.target = Vec3::ZERO;
        host.state.camera.yaw = 0.0;
        host.state.camera.pitch = 0.0;
        host.state.camera.distance = 4.0;
        render_once(&mut host);
        let p_tiny = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(p_tiny.hit, "Tiny scaled external splat must render");
        assert_eq!(p_tiny.entity_id, ext_id.0);
        assert!(
            p_tiny.world_normal[2] > 0.9 && p_tiny.world_normal[1].abs() < 0.2,
            "Small-scale normal must remain +Z instead of flattening to +Y: {:?}",
            p_tiny.world_normal
        );

        // Add/edit/remove PixelMaterialComp on external SplatAssetRefComp -> 0 rebakes & 0 splat uploads!
        let b2 = host.state.assets.bake_count();
        let u2 = host.pool.splat_upload_count();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: ext_id,
                patch: EntityPatch {
                    material: Some(Some(PixelMaterialComp {
                        color: [10, 240, 20],
                        outline_group_id: 9,
                        tint_override: true,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(host.state.assets.bake_count(), b2);
        assert_eq!(host.pool.splat_upload_count(), u2);
        render_once(&mut host);
        let p_mat = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert_eq!(p_mat.kind_id, 9, "GPU material override must update outline_group_id");
        let aabb_mat = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::json!({
                    "type": "aabb_query",
                    "min": [-1.0, -1.0, -1.0],
                    "max": [1.0, 1.0, 1.0]
                }),
            )
            .unwrap();
        assert_eq!(aabb_mat["kind_counts"]["9"], 1);
    }

    #[test]
    fn stage_c_schedule_zero_double_bake_and_mpm_asset_cache() {
        use engine_ecs::components::{MpmBodyComp, MpmMaterialKind, Transform};
        use engine_ecs::world::EntityPatch;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        // Initial construction runs AssetSyncStage ONCE (zero double-bake!)
        assert_eq!(host.schedule.metrics.asset_sync_runs, 1);
        assert_eq!(host.schedule.metrics.instance_sync_runs, 0);

        // Standalone entity Transform + Active edits run InstanceSyncStage ONLY (0 AssetSyncStage runs, 0 CPU bakes!)
        let root_id = host.state.world.entity_ids()[0];
        let bakes_0 = host.state.assets.bake_count();
        let asset_runs_0 = host.schedule.metrics.asset_sync_runs;
        let inst_runs_0 = host.schedule.metrics.instance_sync_runs;

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: root_id,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [0.5, 0.2, 0.0],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: root_id,
                patch: EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(host.state.assets.bake_count(), bakes_0);
        assert_eq!(host.schedule.metrics.asset_sync_runs, asset_runs_0);
        assert_eq!(host.schedule.metrics.instance_sync_runs, inst_runs_0 + 2);

        // Load MPM playground -> builds MPM ONCE via AssetServer (caching both surface & interior fill!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "mpm_playground".into(),
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 1500);
        let bakes_after_mpm = host.state.assets.bake_count();

        // Find the Elastic jelly sphere and move it -> MPM rebuilds via AssetServer cache with ZERO new SDF bakes!
        let elastic_id = host
            .state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                host.state
                    .world
                    .hecs_entity(id)
                    .and_then(|e| host.state.world.ecs.get::<&MpmBodyComp>(e).ok())
                    .map(|m| m.material == MpmMaterialKind::Elastic)
                    .unwrap_or(false)
            })
            .expect("elastic body in mpm_playground");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: elastic_id,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [-1.1, 1.8, 0.2],
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert_eq!(
            host.state.assets.bake_count(),
            bakes_after_mpm,
            "Moving MPM body must hit AssetServer cache for BOTH surface and interior particles (0 new bakes)!"
        );
    }

    #[test]
    fn stage_c_external_ply_splat_asset_with_mpm_elastic_falls_30_frames() {
        use engine_core::render_settings::{AnimMode, FootprintShape};
        use engine_ecs::components::{
            MpmBodyComp, MpmMaterialKind, PixelMaterialComp, SplatAssetRefComp, Transform,
        };
        use engine_ecs::world::{EntityBlueprint, SceneMeta};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );

        // Construct a synthetic external .ply-style 3x3x3 Gaussian cluster (27 splats)
        let mut cluster = Vec::new();
        for iz in -1..=1 {
            for iy in -1..=1 {
                for ix in -1..=1 {
                    cluster.push(SplatGpu::new(
                        Vec3::new(ix as f32 * 0.14, iy as f32 * 0.14, iz as f32 * 0.14),
                        1.0,
                        [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
                        [240, 90, 130],
                        0,
                        4,
                        FootprintShape::HardDisc,
                        0,
                        Vec3::Y,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                }
            }
        }
        let aid = host.state.assets.insert_raw(
            "imported_jelly_prop",
            Some("virtual://imported_jelly.ply".into()),
            cluster,
        );

        let mut world = GameWorld::new(SceneMeta {
            name: "ExternalPlyMpmTest".into(),
            default_res: 0.12,
            ..Default::default()
        });
        world.spawn_blueprint(EntityBlueprint {
            name: "ImportedPlyElastic".into(),
            transform: Transform {
                pos: [0.0, 2.2, 0.0],
                ..Default::default()
            },
            splat_asset: Some(SplatAssetRefComp {
                asset: aid,
                source_uri: Some("virtual://imported_jelly.ply".into()),
            }),
            material: Some(PixelMaterialComp {
                color: [240, 90, 130],
                outline_group_id: 4,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                youngs_modulus: 600.0,
                ..Default::default()
            }),
            ..Default::default()
        });

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: true,
            },
            None,
        )
        .unwrap();
        assert_eq!(host.mpm.particle_count(), 27);

        let initial_stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        let y_start = initial_stats.max_y;

        // Step 30 deterministic GPU MPM frames via EngineSchedule
        host.step_sim(30, Some(1.0 / 60.0));
        let stats_json = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.physics_stats",
                serde_json::Value::Null,
            )
            .unwrap();
        assert_eq!(stats_json["nan_count"], 0, "External .ply MPM must have 0 NaNs");
        let y_end = stats_json["max_y"].as_f64().unwrap() as f32;
        assert!(
            y_end < y_start - 0.35,
            "External .ply Elastic cluster must fall under gravity over 30 frames: y_start={y_start}, y_end={y_end}"
        );
        assert!(
            host.schedule.metrics.physics_runs >= 1,
            "RPC physics_stats flush must increment schedule.metrics.physics_runs"
        );
    }

    #[test]
    fn stage_c_standalone_frame_camera_and_failed_batch_preserve_exact_bounds() {
        use engine_core::render_settings::{AnimMode, FootprintShape};
        use engine_ecs::components::{SplatAssetRefComp, Transform};
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );

        // Large off-origin external splat asset spanning local [-5, 5]^3, placed at [4, 3, 0]
        let make_pt = |p: Vec3| {
            SplatGpu::new(
                p,
                1.0,
                [0.05, 0.0, 0.0, 0.05, 0.0, 0.05],
                [200, 180, 120],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )
        };
        let aid = host.state.assets.insert_raw(
            "large_ext_prop",
            Some("virtual://large_ext_prop.ply".into()),
            vec![make_pt(Vec3::splat(-5.0)), make_pt(Vec3::splat(5.0))],
        );

        let mut world = GameWorld::new(SceneMeta {
            name: "ExactBoundsTest".into(),
            ..Default::default()
        });
        let ext_id = world.spawn_blueprint(EntityBlueprint {
            name: "LargeProp".into(),
            transform: Transform {
                pos: [4.0, 3.0, 0.0],
                ..Default::default()
            },
            splat_asset: Some(SplatAssetRefComp {
                asset: aid,
                source_uri: Some("virtual://large_ext_prop.ply".into()),
            }),
            ..Default::default()
        });

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&world),
                reframe: true,
            },
            None,
        )
        .unwrap();
        let exact_bmin = host.state.bounds_min;
        let exact_bmax = host.state.bounds_max;
        assert!((exact_bmin - Vec3::new(-1.0, -2.0, -5.0)).length() < 1e-3);
        assert!((exact_bmax - Vec3::new(9.0, 8.0, 5.0)).length() < 1e-3);

        // 1. Standalone FrameCamera (e.g. pressing R) must preserve exact GPU bounds & frame [4, 3, 0]!
        host.state.camera.target = Vec3::new(-99.0, 0.0, 0.0);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::FrameCamera,
            None,
        )
        .unwrap();
        assert_eq!(host.state.bounds_min, exact_bmin);
        assert_eq!(host.state.bounds_max, exact_bmax);
        assert!(
            (host.state.camera.target - Vec3::new(4.0, 3.0, 0.0)).length() < 1e-3,
            "FrameCamera must frame exact external asset center, got {:?}",
            host.state.camera.target
        );

        // 2. Failing execute_batch must roll back without clobbering bounds_min/max or baked_world_stale!
        let stale_before = host.state.baked_world_stale;
        let err = host.execute_batch(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            "FailingBatch",
            vec![
                EngineCommand::PatchEntity {
                    id: ext_id,
                    patch: EntityPatch {
                        transform: Some(Transform {
                            pos: [50.0, 0.0, 0.0],
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                },
                EngineCommand::DeleteEntity {
                    id: EntityId(999_999),
                },
            ],
        );
        assert!(err.is_err());
        assert_eq!(host.state.bounds_min, exact_bmin);
        assert_eq!(host.state.bounds_max, exact_bmax);
        assert_eq!(host.state.baked_world_stale, stale_before);
    }

    #[test]
    fn stage_d_directional_light_and_primary_camera_zero_rebake_live_sync() {
        use engine_ecs::components::{CameraComp, DirectionalLightComp, Transform};
        use engine_ecs::world::EntityPatch;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "mpm_playground".into(),
            },
            None,
        )
        .unwrap();

        // Preset includes first-class SunLight & MainCamera entities
        let light_id = host
            .state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                host.state
                    .world
                    .hecs_entity(id)
                    .map(|e| host.state.world.ecs.get::<&DirectionalLightComp>(e).is_ok())
                    .unwrap_or(false)
            })
            .expect("SunLight entity in mpm_playground");
        let cam_id = host
            .state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                host.state
                    .world
                    .hecs_entity(id)
                    .map(|e| host.state.world.ecs.get::<&CameraComp>(e).is_ok())
                    .unwrap_or(false)
            })
            .expect("MainCamera entity in mpm_playground");

        let sun_before = host.effective_render_settings().sun_direction();
        let bakes_before = host.state.assets.bake_count();
        let asset_runs_before = host.schedule.metrics.asset_sync_runs;
        let inst_runs_before = host.schedule.metrics.instance_sync_runs;
        let uploads_before = host.pool.splat_upload_count();

        // Rotate SunLight in an MPM scene -> ZERO bakes, ZERO AssetSync, ZERO InstanceSync, ZERO splat uploads!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: light_id,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [2.8, 3.6, 2.2],
                        rot_deg: [-20.0, 120.0, 0.0],
                        scale: [1.0; 3],
                    }),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();

        let sun_after = host.effective_render_settings().sun_direction();
        assert!(
            (sun_before - sun_after).length() > 0.2,
            "Rotating DirectionalLightComp entity must steer effective sun_direction"
        );
        assert_eq!(host.state.assets.bake_count(), bakes_before);
        assert_eq!(host.schedule.metrics.asset_sync_runs, asset_runs_before);
        assert_eq!(host.schedule.metrics.instance_sync_runs, inst_runs_before);
        assert_eq!(host.pool.splat_upload_count(), uploads_before);

        // Primary CameraComp adoption & preview_game_camera toggle
        let (primary_cam, found_id) = host.active_primary_camera().expect("primary camera");
        assert_eq!(found_id, cam_id);
        let eye = primary_cam.eye_position();
        assert!(
            (eye - Vec3::new(6.4, 5.8, 6.4)).length() < 0.05,
            "CameraComp eye must match entity world position, got {eye:?}"
        );
        host.preview_game_camera = true;
        assert!((host.effective_camera().eye_position() - eye).length() < 1e-4);
        assert!(host.adopt_primary_camera());
        assert!((host.state.camera.eye_position() - eye).length() < 1e-4);

        // Play-mode live SunLight edits (rotation + tint + Active=false) must update effective_render_settings()
        // WITHOUT triggering CPU bakes or MPM resets!
        host.enter_play();
        host.pending_mpm_reset = false;
        host.pending_rest_to_live_copy = false;
        let sun_play_before = host.effective_render_settings().sun_direction();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: light_id,
                patch: EntityPatch {
                    transform: Some(Transform {
                        pos: [2.8, 3.6, 2.2],
                        rot_deg: [-60.0, -30.0, 0.0],
                        scale: [1.0; 3],
                    }),
                    directional_light: Some(Some(DirectionalLightComp {
                        color: [1.0, 0.72, 0.45],
                        intensity: 1.15,
                        ambient: 0.25,
                        enabled: true,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        let eff_play = host.effective_render_settings();
        assert!((eff_play.sun_direction() - sun_play_before).length() > 0.2);
        assert!((eff_play.sun_color_srgb[2] - 0.45).abs() < 1e-4);
        assert!(eff_play.to_uniform(1, 1).sun_color[2] < 0.25);
        assert!(!host.pending_mpm_reset, "Play-mode light edit must NOT reset MPM");
        assert_eq!(host.state.assets.bake_count(), bakes_before);

        // Disabling SunLight in Play mode falls back to base RenderSettings live
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: light_id,
                patch: EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert!(host.active_directional_light().is_none());
        assert_eq!(host.effective_render_settings().sun_color_srgb, [1.0, 1.0, 1.0]);
        assert!(!host.pending_mpm_reset);
        host.stop_play();

        // Top-down steep pitch (-90 deg) CameraComp -> OrbitCamera preserves exact eye_position & 45 deg yaw!
        use engine_ecs::world::{EntityBlueprint, SceneMeta};
        let mut w_cam = GameWorld::new(SceneMeta::default());
        let rig = w_cam.spawn_blueprint(EntityBlueprint {
            name: "Rig".into(),
            transform: Transform {
                pos: [1.0, 5.0, -2.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [2.0, 2.0, 2.0],
            },
            ..Default::default()
        });
        let _top_cam = w_cam.spawn_blueprint(EntityBlueprint {
            name: "TopDownCam".into(),
            parent: Some(rig),
            transform: Transform {
                pos: [0.5, 1.0, 0.0],
                rot_deg: [-90.0, 45.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                focus_distance: 10.0,
                is_primary: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        let expected_eye = Vec3::new(2.0, 7.0, -2.0);
        let (resolved_cam, _) = resolve_primary_camera(&w_cam, &host.state.camera).unwrap();
        assert!(
            (resolved_cam.eye_position() - expected_eye).length() < 1e-3,
            "Top-down clamped CameraComp must keep exact eye_position: got {:?}, expected {:?}",
            resolved_cam.eye_position(),
            expected_eye
        );
        assert!(
            (resolved_cam.yaw - std::f32::consts::FRAC_PI_4).abs() < 1e-3,
            "Top-down CameraComp must preserve 45 deg yaw, got {} rad",
            resolved_cam.yaw
        );

        // Non-uniformly scaled parent rig must never produce NaN or eye drift!
        let mut w_nu = GameWorld::new(SceneMeta::default());
        let nu_rig = w_nu.spawn_blueprint(EntityBlueprint {
            name: "NonUniformRig".into(),
            transform: Transform {
                pos: [1.0, 5.0, -2.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [2.0, 0.5, 3.0],
            },
            ..Default::default()
        });
        let _nu_cam = w_nu.spawn_blueprint(EntityBlueprint {
            name: "ChildCam".into(),
            parent: Some(nu_rig),
            transform: Transform {
                pos: [0.5, 2.0, 0.0],
                rot_deg: [-90.0, 45.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                focus_distance: 8.0,
                is_primary: true,
                ..Default::default()
            }),
            ..Default::default()
        });
        let expected_nu_eye = Vec3::new(2.0, 6.0, -2.0);
        let (resolved_nu, _) = resolve_primary_camera(&w_nu, &host.state.camera).unwrap();
        assert!(resolved_nu.yaw.is_finite() && resolved_nu.pitch.is_finite());
        assert!((resolved_nu.eye_position() - expected_nu_eye).length() < 1e-3);
    }

    #[test]
    fn phase3_luau_gas_ability_mpm_impulse_schedule_and_stop_rollback() {
        use engine_ecs::components::{
            AbilitySystemComp, MpmBodyComp, MpmMaterialKind, PixelMaterialComp, ProceduralSdfComp,
            Transform,
        };
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_gas::{
            AbilityDef, DurationPolicy, GameplayEffectDef, GameplayEffectModifier, GameplayTag,
            ModifierMagnitude, ModifierOp,
        };
        use engine_splat::sdf::SdfShape;

        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );

        // Register a Luau coroutine GAS ability that waits 0.1s, commits cost+CD, fires an MPM shockwave, and damages nearby targets
        host.scripts.register_inline_module(
            "abilities/p3_slam",
            r#"
            local A = {}
            function A.on_activate(ctx)
                ctx.task.wait_delay(0.10)
                if not ctx.commit_ability() then return end
                local p = ctx.world.get_pos(ctx.owner)
                ctx.physics.apply_impulse(p, { 0, 8.0, 0 }, 3.5)
                local hits = ctx.world.query_radius(p, 3.5, ctx.owner)
                for _, tid in ipairs(hits) do
                    ctx.gas.apply_effect(tid, {
                        id = "GE.P3Damage",
                        policy = "Instant",
                        modifiers = { { attr = "Health", op = "Add", value = -30.0 } },
                    })
                    ctx.gas.apply_effect(tid, {
                        id = "GE.P3Stun",
                        duration = 2.0,
                        granted_tags = { "State.Debuff.Stun" },
                    })
                end
            end
            return A
            "#,
        );

        let mut w = GameWorld::new(SceneMeta {
            name: "Phase3GasMpmTest".into(),
            default_res: 0.15,
            ..Default::default()
        });
        let mut hero_asc = AbilitySystemComp::combat_starter(100.0, 60.0, 20.0);
        hero_asc.grant_ability(AbilityDef {
            id: "Ability.P3Slam".into(),
            script_module: Some("abilities/p3_slam".into()),
            input_key: Some("1".into()),
            activation_blocked_tags: vec![GameplayTag::new("Cooldown.P3Slam")],
            cost_effect: Some(GameplayEffectDef {
                id: "GE.Cost".into(),
                duration_policy: DurationPolicy::Instant,
                modifiers: vec![GameplayEffectModifier {
                    attribute: "Mana".into(),
                    op: ModifierOp::Add,
                    magnitude: ModifierMagnitude::ScalableFloat { value: -25.0 },
                }],
                ..Default::default()
            }),
            cooldown_effect: Some(GameplayEffectDef {
                id: "GE.CD".into(),
                duration_policy: DurationPolicy::Duration(3.0),
                granted_tags: vec![GameplayTag::new("Cooldown.P3Slam")],
                ..Default::default()
            }),
            ..Default::default()
        });
        let hero = w.spawn_blueprint(EntityBlueprint {
            name: "Hero".into(),
            transform: Transform {
                pos: [0.0, 0.8, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.35 },
                ..Default::default()
            }),
            material: Some(PixelMaterialComp::default()),
            ability_system: Some(hero_asc),
            ..Default::default()
        });
        let jelly = w.spawn_blueprint(EntityBlueprint {
            name: "JellyTarget".into(),
            transform: Transform {
                pos: [1.0, 0.8, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.38 },
                ..Default::default()
            }),
            material: Some(PixelMaterialComp::default()),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                fill_interior: true,
                ..Default::default()
            }),
            ability_system: Some(AbilitySystemComp::combat_starter(100.0, 0.0, 0.0)),
            ..Default::default()
        });

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&w),
                reframe: true,
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 0);

        // Enter Play, activate via GasActivateAbility command, step 15 frames (0.25s > 0.10s delay!)
        host.enter_play();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.P3Slam".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        assert_eq!(host.scripts.running_task_count(), 1);

        host.step_sim(15, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        assert!(host.schedule.metrics.script_gas_runs > 0);
        assert!(host.schedule.metrics.physics_runs > 0);
        assert_eq!(host.scripts.running_task_count(), 0);

        // Verify GAS state via live RPC query `GasInspect`
        let hero_gas = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        let hero_mana = hero_gas["attributes"]["Mana"][0].as_f64().unwrap();
        assert!((hero_mana - 35.0).abs() < 1e-2, "Expected Mana 60->35, got {hero_mana}");

        let target_gas = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: jelly }).unwrap(),
            )
            .unwrap();
        let target_hp = target_gas["attributes"]["Health"][0].as_f64().unwrap();
        assert!((target_hp - 70.0).abs() < 1e-2, "Expected Target HP 100->70, got {target_hp}");

        // Verify MPM particles accelerated cleanly from the Luau shockwave with 0 NaN
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        assert!(
            stats.max_speed > 0.5,
            "MPM particles should accelerate from Luau shockwave, max_speed={}",
            stats.max_speed
        );

        // Stop Play -> full rollback of Play world, GAS attributes, tags, and Luau runtime!
        host.stop_play();
        let post_stop_hero = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        assert!(
            (post_stop_hero["attributes"]["Mana"][0].as_f64().unwrap() - 60.0).abs() < 1e-2,
            "Stop must restore Edit Mana=60"
        );
        let post_stop_target = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: jelly }).unwrap(),
            )
            .unwrap();
        assert!(
            (post_stop_target["attributes"]["Health"][0].as_f64().unwrap() - 100.0).abs() < 1e-2,
            "Stop must restore Edit Health=100"
        );
    }

    #[test]
    fn phase3_rpc_error_propagation_parent_child_script_sync_and_input_key_activation() {
        use engine_ecs::components::{
            AbilitySystemComp, PixelMaterialComp, ProceduralSdfComp, ScriptComp, Transform,
        };
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_gas::AbilityDef;
        use engine_splat::sdf::SdfShape;
        use std::collections::BTreeMap;

        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );

        host.scripts.register_inline_module(
            "behaviors/move_parent",
            r#"
            local B = {}
            function B.on_tick(ctx, dt)
                ctx.world.translate(ctx.owner, { 2.0 * dt, 0, 0 })
            end
            return B
            "#,
        );
        host.scripts.register_inline_module(
            "abilities/key_ping",
            r#"
            local A = {}
            function A.on_activate(ctx)
                ctx.log("key1_fired")
            end
            return A
            "#,
        );

        let mut w = GameWorld::new(SceneMeta {
            name: "ParentChildScriptTest".into(),
            default_res: 0.18,
            ..Default::default()
        });
        let mut asc = AbilitySystemComp::combat_starter(100.0, 50.0, 10.0);
        asc.grant_ability(AbilityDef {
            id: "Ability.KeyPing".into(),
            script_module: Some("abilities/key_ping".into()),
            input_key: Some("1".into()),
            ..Default::default()
        });
        let parent = w.spawn_blueprint(EntityBlueprint {
            name: "RigRoot".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            ability_system: Some(asc),
            script: Some(ScriptComp {
                script_path: "behaviors/move_parent".into(),
                enabled: true,
                params: BTreeMap::new(),
            }),
            ..Default::default()
        });
        let child = w.spawn_blueprint(EntityBlueprint {
            name: "ChildOrb".into(),
            parent: Some(parent),
            transform: Transform {
                pos: [0.5, 0.0, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.3 },
                ..Default::default()
            }),
            material: Some(PixelMaterialComp::default()),
            ..Default::default()
        });

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadSceneDoc {
                doc: SceneDoc::from_world(&w),
                reframe: true,
            },
            None,
        )
        .unwrap();

        let child_inst_idx = host.entity_to_instance[&child] as usize;
        let orig_x = host.pool.instances_cpu[child_inst_idx].model[3][0];
        assert!((orig_x - 0.5).abs() < 1e-4);

        // 1. RPC error propagation for failing GasActivateAbility & ScriptReload
        let bad_act = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::GasActivateAbility {
                entity: parent,
                ability_id: "Ability.DoesNotExist".into(),
                target: None,
            },
            None,
        );
        assert!(bad_act.is_err(), "Missing ability must propagate Err to RPC/CLI");

        let bad_reload = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::ScriptReload {
                module: Some("behaviors/nonexistent_file".into()),
            },
            None,
        );
        assert!(bad_reload.is_err(), "Missing module reload must propagate Err");

        // 2. InputState key press triggers input_key="1" ability + parent script moves child GPU instance!
        host.input.press_key("1");
        host.step_sim(1, Some(0.5));
        let logs = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::ScriptLogs { limit: Some(16) }).unwrap(),
            )
            .unwrap();
        assert!(
            logs.as_array()
                .unwrap()
                .iter()
                .any(|l| l["message"] == "key1_fired"),
            "ScriptLogs RPC must flush queued ticks and observe input_key='1' log: {logs}"
        );
        let moved_x = host.pool.instances_cpu[child_inst_idx].model[3][0];
        assert!(
            (moved_x - 1.5).abs() < 1e-3,
            "Parent script translate must propagate to Child GPU instance (0.5 + 1.0 = 1.5), got {moved_x}"
        );

        // 3. Batch [Stop, GasActivateAbility] restores Edit GPU visuals BEFORE re-entering Play!
        host.execute_batch(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            "stop_and_reactivate",
            vec![
                EngineCommand::SetSimControl {
                    control: engine_command::command::SimControl::Stop,
                },
                EngineCommand::GasActivateAbility {
                    entity: parent,
                    ability_id: "Ability.KeyPing".into(),
                    target: None,
                },
            ],
        )
        .unwrap();
        let restored_x = host.pool.instances_cpu[host.entity_to_instance[&child] as usize].model[3][0];
        assert!(
            (restored_x - 0.5).abs() < 1e-3,
            "Stop in batch must restore Edit GPU instance back to 0.5, got {restored_x}"
        );
    }

    #[test]
    fn phase4_gas_arena_preset_all_three_abilities_and_training_dummy_script() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            240,
            None,
        );
        // Point scripts_root to workspace `scripts/` directory so real on-disk `.luau` files execute!
        let ws_scripts = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scripts");
        host.scripts = LuauRuntime::new(&ws_scripts).expect("workspace LuauRuntime");
        host.scripts.register_cue_handler_module("cues/combat_cues");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "gas_arena".into(),
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 0);
        let hero = EntityId(2);
        let dummy = EntityId(3);

        host.enter_play();

        // 1. Cast Ability.ArcaneShield (instant commit -> +35 Armor, 1.25x MoveSpeed, State.Buff.Shielded)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.ArcaneShield".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        let hero_after_shield = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        let armor_cur = hero_after_shield["attributes"]["Armor"][1].as_f64().unwrap();
        assert!(
            (armor_cur - 45.0).abs() < 1e-2,
            "Expected Armor 10+35=45, got {armor_cur}"
        );

        // 2. Cast Ability.FireDot -> ignites TrainingDummy with stacking periodic GE.Burn (-6 immediate + ticks!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.FireDot".into(),
                target: Some(dummy),
            },
            None,
        )
        .unwrap();

        // 3. Cast Ability.GravitySlam (0.22s coroutine charge -> commits -25 Mana -> MPM shockwave + SlamDamage + Stun!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.GravitySlam".into(),
                target: None,
            },
            None,
        )
        .unwrap();

        // Double-casting Ability.GravitySlam while already channeling must be rejected!
        let double_cast_err = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.GravitySlam".into(),
                target: None,
            },
            None,
        );
        assert!(
            double_cast_err.is_err(),
            "Double-casting Ability.GravitySlam mid-channel must be blocked"
        );

        // Step 36 frames (0.60s > 0.22s slam delay + 0.50s burn tick!)
        host.step_sim(36, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let dummy_gas = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: dummy }).unwrap(),
            )
            .unwrap();
        let dummy_hp = dummy_gas["attributes"]["Health"][0].as_f64().unwrap();
        // Dummy started at 150 HP: Burn apply (-6) + Burn 0.5s tick (-6) + GravitySlam (-1.5*22 - 10 = -43) = 95 HP!
        assert!(
            dummy_hp < 105.0,
            "Expected TrainingDummy HP to drop from GravitySlam + FireDot, got {dummy_hp}"
        );
        let dummy_tags = dummy_gas["active_tags"].as_array().unwrap();
        assert!(
            dummy_tags.iter().any(|t| t[0] == "State.Debuff.Burn"),
            "TrainingDummy must have State.Debuff.Burn: {dummy_tags:?}"
        );
        assert!(
            dummy_tags.iter().any(|t| t[0] == "State.Debuff.Stun"),
            "TrainingDummy must have State.Debuff.Stun: {dummy_tags:?}"
        );

        // Verify Hero Mana (100 - 20 Shield - 15 Fire - 25 Slam = 40.0) & active cooldowns
        let hero_gas = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        let hero_mana = hero_gas["attributes"]["Mana"][0].as_f64().unwrap();
        assert!(
            (hero_mana - 40.0).abs() < 1e-2,
            "Expected Hero Mana 40.0, got {hero_mana}"
        );

        // Verify pure DirectionalLight edit during Play preserves live GAS state (no play_world wipe!)
        let sun_id = EntityId(7);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::PatchEntity {
                id: sun_id,
                patch: engine_ecs::world::EntityPatch {
                    directional_light: Some(Some(DirectionalLightComp {
                        intensity: 1.35,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        let hero_gas_after_light = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: hero }).unwrap(),
            )
            .unwrap();
        assert!(
            (hero_gas_after_light["attributes"]["Mana"][0].as_f64().unwrap() - 40.0).abs() < 1e-2,
            "DirectionalLight edit during Play must preserve live GAS Mana"
        );

        // Verify null-payload Event.Combat.Hit succeeds cleanly in TrainingDummy.on_event!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasSendEvent {
                event: engine_gas::GameplayEvent {
                    tag: engine_gas::GameplayTag::new("Event.Combat.Hit"),
                    instigator: hero.0,
                    target: dummy.0,
                    magnitude: 10.0,
                    payload: serde_json::Value::Null,
                },
            },
            None,
        )
        .unwrap();

        // Trigger TrainingDummy low-HP emergency self-repair (<45 HP -> +50 HP + Cooldown.DummyRegen)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasApplyEffect {
                source: hero,
                target: dummy,
                effect: engine_gas::GameplayEffectDef {
                    id: "GE.TestDropToLowHp".into(),
                    duration_policy: engine_gas::DurationPolicy::Instant,
                    modifiers: vec![engine_gas::GameplayEffectModifier {
                        attribute: "Health".into(),
                        op: engine_gas::ModifierOp::Add,
                        magnitude: engine_gas::ModifierMagnitude::ScalableFloat { value: -70.0 },
                    }],
                    ..Default::default()
                },
                set_by_caller: std::collections::BTreeMap::new(),
            },
            None,
        )
        .unwrap();
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let dummy_after_regen = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: dummy }).unwrap(),
            )
            .unwrap();
        assert!(
            dummy_after_regen["active_tags"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t[0] == "Cooldown.DummyRegen"),
            "TrainingDummy low-HP emergency self-repair must trigger Cooldown.DummyRegen"
        );

        // Verify cues/combat_cues.luau [Cue] logs & TrainingDummy lifecycle logs actually fired
        assert!(
            host.scripts
                .logs
                .iter()
                .any(|l| l.message.contains("[Cue] Shockwave impact")),
            "Expected combat_cues.luau shockwave cue log: {:?}",
            host.scripts.logs
        );
        assert!(
            host.scripts
                .logs
                .iter()
                .any(|l| l.message.contains("TrainingDummy #3 ready")),
            "Expected TrainingDummy on_init log"
        );
        assert!(
            host.scripts
                .logs
                .iter()
                .any(|l| l.message.contains("emergency self-repair")),
            "Expected TrainingDummy emergency self-repair log"
        );

        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        assert!(stats.max_speed > 0.5);

        // Verify zero Luau runtime errors in script logs!
        assert!(
            !host
                .scripts
                .logs
                .iter()
                .any(|l| l.level == ScriptLogLevel::Error),
            "Unexpected Luau errors in gas_arena: {:?}",
            host.scripts.logs
        );

        // Stop -> full rollback to Edit baseline (Hero Mana=100, Dummy Health=150)
        host.stop_play();
        let edit_dummy = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.query",
                serde_json::to_value(EngineQuery::GasInspect { entity: dummy }).unwrap(),
            )
            .unwrap();
        assert!((edit_dummy["attributes"]["Health"][0].as_f64().unwrap() - 150.0).abs() < 1e-2);
    }

    #[test]
    fn mpm_play_cue_particle_burst_overlay_hit_flash_and_stop_rollback() {
        use engine_gpu::splat_pool::{INSTANCE_FLAG_MAT_OVERRIDE, INSTANCE_FLAG_TINT_OVERRIDE};

        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            960,
            600,
            None,
        );
        let ws_scripts = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scripts");
        host.scripts = LuauRuntime::new(&ws_scripts).expect("workspace LuauRuntime");
        host.scripts.register_cue_handler_module("cues/combat_cues");

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "gas_arena".into(),
            },
            None,
        )
        .unwrap();
        assert!(host.mpm.particle_count() > 0);
        let base_splats = host.pool.base_splat_count;
        let hero = EntityId(2);
        let dummy = EntityId(3);
        let hero_slot = *host
            .entity_to_instance
            .get(&hero)
            .expect("HeroKnight must have GPU instance slot in MPM scene") as usize;
        let dummy_slot = *host
            .entity_to_instance
            .get(&dummy)
            .expect("TrainingDummy must have GPU instance slot in MPM scene") as usize;

        host.enter_play();

        let tmp_base = std::env::temp_dir().join("codeclaw_mpm_vfx_base.png");
        let tmp_vfx = std::env::var("CODECLAW_DUMP_VFX_PNG")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("codeclaw_mpm_vfx_burst.png"));
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": tmp_base, "scale": 3 }),
        )
        .unwrap();

        // 1. Cast ArcaneShield -> spawns persistent CueShieldAura_2 overlay & applies cyan tint override on HeroKnight!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.ArcaneShield".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        host.step_sim(2, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        assert!(
            host.pool.splat_count > base_splats,
            "CueShieldAura_2 must append Pixel-GS overlay splats in MPM scene: splat_count={} base={base_splats}",
            host.pool.splat_count
        );
        let hero_inst = host.pool.instances_cpu[hero_slot];
        assert_ne!(
            hero_inst.entity_id_flags[2] & (INSTANCE_FLAG_MAT_OVERRIDE | INSTANCE_FLAG_TINT_OVERRIDE),
            0,
            "HeroKnight must have GPU tint override active during ArcaneShield"
        );

        // 2. Cast GravitySlam -> step 15 frames (0.25s, right after 0.22s detonation, inside 0.14s white hit-flash!)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::GasActivateAbility {
                entity: hero,
                ability_id: "Ability.GravitySlam".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        host.step_sim(15, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let dummy_inst_flash = host.pool.instances_cpu[dummy_slot];
        assert_ne!(
            dummy_inst_flash.entity_id_flags[2] & INSTANCE_FLAG_TINT_OVERRIDE,
            0,
            "TrainingDummy must flash white via GPU tint override on Cue.Hit.Flash"
        );
        assert!(
            (dummy_inst_flash.tint_material[0] - 1.0).abs() < 1e-3
                && (dummy_inst_flash.tint_material[1] - 1.0).abs() < 1e-3
                && (dummy_inst_flash.tint_material[2] - 1.0).abs() < 1e-3,
            "Expected pure white [1,1,1] linear hit flash, got {:?}",
            dummy_inst_flash.tint_material
        );
        let burst_splat_count = host.pool.splat_count;
        assert!(
            burst_splat_count >= base_splats + 150,
            "Expected ShieldAura + Shockwave + HitSpark overlay splats (>= {}), got {burst_splat_count}",
            base_splats + 150
        );

        // Verify full GPU render pipeline renders the live MPM + VFX overlay + white hit flash visibly!
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": tmp_vfx, "scale": 3 }),
        )
        .unwrap();
        let diff = engine_render::observability::diff_png_files(&tmp_base, &tmp_vfx, None, 1.0, 100.0)
            .expect("diff_png_files");
        assert!(
            diff.changed_pixels > 500,
            "Expected visible Pixel-GS Cue VFX burst + hit-flash pixel delta (>500 px), got {}",
            diff.changed_pixels
        );
        let _ = std::fs::remove_file(&tmp_base);
        if std::env::var("CODECLAW_DUMP_VFX_PNG").is_err() {
            let _ = std::fs::remove_file(&tmp_vfx);
        }

        // Verify live MPM simulation kept running with ZERO reset & ZERO NaNs!
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        assert!(stats.max_speed > 0.5);

        // 3. Step 35 more frames (+0.58s) -> hit flash (0.14s) and shockwave/spark bursts (0.45s/0.25s) expire cleanly!
        host.step_sim(35, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        let dummy_inst_restored = host.pool.instances_cpu[dummy_slot];
        assert_eq!(
            dummy_inst_restored.entity_id_flags[2] & INSTANCE_FLAG_TINT_OVERRIDE,
            0,
            "TrainingDummy hit flash must expire and restore original un-overridden material"
        );
        assert!(
            host.pool.splat_count < burst_splat_count,
            "Auto-expiring TTL particle bursts must despawn and shrink overlay splat count ({} -> {})",
            burst_splat_count,
            host.pool.splat_count
        );

        // 4. Stop Play -> full GPU rollback to rest state (`base_splat_count`, zero lingering overrides)
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert_eq!(host.pool.splat_count, base_splats);
        assert_eq!(
            host.pool.instances_cpu[hero_slot].entity_id_flags[2] & INSTANCE_FLAG_TINT_OVERRIDE,
            0
        );
        assert!(
            !host
                .scripts
                .logs
                .iter()
                .any(|l| l.level == ScriptLogLevel::Error),
            "Zero Luau errors expected: {:?}",
            host.scripts.logs
        );
    }

    #[test]
    fn phase2_pbr_material_zero_rebake_and_all_shading_models_render() {
        use engine_core::render_settings::FootprintShape;
        use engine_ecs::components::{
            MaterialComp, MaterialPaletteMode, ProceduralSdfComp, ShadingModel, Transform,
        };
        use engine_ecs::world::{EntityBlueprint, EntityPatch, SceneMeta};
        use engine_gpu::context::GpuContext;
        use engine_splat::sdf::{CsgOp, SdfShape};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );

        let mut doc_world = GameWorld::new(SceneMeta {
            name: "PbrZeroRebakeTest".into(),
            default_res: 0.14,
            ..Default::default()
        });
        let sphere_id = doc_world.spawn_blueprint(EntityBlueprint {
            name: "PbrSphere".into(),
            transform: Transform::default(),
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.9 },
                op: CsgOp::Union,
                ..Default::default()
            }),
            material: Some(MaterialComp {
                color: [220, 140, 80],
                metallic: 0.1,
                roughness: 0.6,
                outline_group_id: 7,
                ..Default::default()
            }),
            ..Default::default()
        });
        let doc = SceneDoc::from_world(&doc_world);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::LoadSceneDoc { doc, reframe: true },
            None,
        )
        .expect("LoadSceneDoc should succeed");
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();

        let uploads_before = host.pool.splat_upload_count();
        let mat_writes_before = host.pool.material_write_count();

        // Cycle through all 6 UE 5.9 shading models + metallic/roughness/emissive/clearcoat/footprint
        // and verify ZERO CPU rebake & ZERO splat re-upload while rendering cleanly!
        for model in ShadingModel::ALL {
            let new_mat = MaterialComp {
                color: [220, 140, 80],
                metallic: if model == ShadingModel::DefaultLit { 0.9 } else { 0.15 },
                roughness: 0.25,
                specular: 0.65,
                ao: 0.9,
                emissive_color: [0.3, 0.15, 0.05],
                emissive_intensity: if model == ShadingModel::Unlit { 1.5 } else { 0.2 },
                shading_model: model,
                clear_coat: if model == ShadingModel::ClearCoat { 0.85 } else { 0.0 },
                clear_coat_roughness: 0.08,
                subsurface_color: [120, 240, 140],
                subsurface_opacity: 0.6,
                footprint: FootprintShape::Square,
                ramp_id: 2,
                outline_group_id: 7,
                palette_mode: MaterialPaletteMode::TrueColor,
                pixel_override: true,
                ..Default::default()
            };
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Ui,
                EngineCommand::PatchEntity {
                    id: sphere_id,
                    patch: EntityPatch {
                        material: Some(Some(new_mat)),
                        ..Default::default()
                    },
                },
                Some("pbr_test"),
            )
            .expect("PatchEntity material should succeed");
            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();

            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        }

        assert_eq!(
            host.pool.splat_upload_count(),
            uploads_before,
            "Editing PBR/pixel material fields must trigger ZERO splat re-uploads!"
        );
        assert!(
            host.pool.material_write_count() >= mat_writes_before + 6,
            "Each shading model update should write O(1) MaterialGpu slot"
        );
        // Switching to VolumetricMedia in loop must have flagged pool.has_vol_media() with zero re-uploads!
        assert!(host.pool.has_vol_media());

        // Restore surface DefaultLit before testing opaque G-Buffer RT5 picking!
        let restore_mat = MaterialComp {
            shading_model: ShadingModel::DefaultLit,
            outline_group_id: 7,
            ..Default::default()
        };
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity {
                id: sphere_id,
                patch: EntityPatch {
                    material: Some(Some(restore_mat)),
                    ..Default::default()
                },
            },
            Some("pbr_restore"),
        )
        .unwrap();
        host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
        let eff_cam = host.effective_camera();
        let eff_settings = host.effective_render_settings();
        let _ = host.renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &host.pool,
            &host.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            0.0,
            1,
        );

        // Exact 64-bit EntityId pick through RT5 (R32Uint instance_idx+1) must still resolve sphere_id!
        let (vw, vh) = host.renderer.virtual_size();
        let pick = host
            .renderer
            .pick_virtual_pixel(&gpu.device, &gpu.queue, vw / 2, vh / 2);
        assert!(pick.hit);
        assert_eq!(pick.entity_id, sphere_id.0);
        assert_eq!(pick.kind_id, 7);
    }

    #[test]
    fn phase5_pbr_hd2d_showcase_ron_loads_renders_all_presets_and_lights() {
        use engine_command::command::RenderSettingsPatch;
        use engine_core::render_settings::{StylizationPipelineMode, TonemapperKind};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let scene_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scenes")
            .join("pbr_hd2d_showcase.ron");
        assert!(
            scene_path.exists(),
            "Showcase scene must exist at {}",
            scene_path.display()
        );

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            300,
            Some(&scene_path),
        );
        assert_eq!(host.state.world.entity_count(), 15);
        assert_eq!(host.mpm.cloth_sheet_count(), 1);
        assert!(host.mpm.particle_count() > 300);

        let eff = host.effective_render_settings();
        let lighting = collect_scene_lighting_input(
            host.active_world(),
            host.state.baked_world.bounds_min,
            host.state.baked_world.bounds_max,
            &eff,
        );
        assert_eq!(
            lighting.local_lights.len(),
            3,
            "Showcase scene must contain Point + Spot + Rect local lights"
        );
        assert!(lighting.sky.procedural_atmosphere && lighting.sky.enabled);

        // Apply all 3 one-click style presets via CommandBus & render every mode cleanly
        for (preset, expected_mode, expected_tm) in [
            (
                "stylized_pbr_pixel",
                StylizationPipelineMode::StylizedHdrToPixel,
                TonemapperKind::PbrNeutral,
            ),
            (
                "hd2d_pbr",
                StylizationPipelineMode::Hd2dPbr,
                TonemapperKind::AcesFilmic,
            ),
            (
                "true_color_pbr",
                StylizationPipelineMode::Hd2dPbr,
                TonemapperKind::AcesFilmic,
            ),
        ] {
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some(preset.to_string()),
                        ..Default::default()
                    },
                },
                None,
            )
            .expect("SetRenderSettings preset should succeed");
            assert_eq!(host.state.settings.pipeline_mode, expected_mode);
            assert_eq!(host.state.settings.color.tonemapper, expected_tm);

            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            host.sync_scene_lighting(&eff_settings);
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        }

        // Undo reverts `true_color_pbr` back to `hd2d_pbr` (`pixel_scale = 2`)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        assert_eq!(host.state.settings.pixel_scale, 2);

        // Step 4 live MPM physics ticks & confirm 0 NaNs + live render succeeds
        host.enter_play();
        host.pause_play();
        host.step_sim(4, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0);
        host.stop_play();
    }

    #[test]
    fn phase6_smolder_showcase_and_gas_smoke_grenade_los_blocking() {
        use engine_command::command::{EngineQuery, RenderSettingsPatch};
        use engine_core::render_settings::{VolumeSettings, VolumetricFogSettings};
        use engine_gas::GameplayTag;

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let scene_path = root.join("scenes").join("smolder_volumetric_showcase.ron");
        assert!(
            scene_path.exists(),
            "Smolder volumetric showcase scene must exist at {}",
            scene_path.display()
        );

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            270,
            Some(&scene_path),
        );
        host.scripts = engine_script::LuauRuntime::new(root.join("scripts")).unwrap();
        assert_eq!(host.state.world.entity_count(), 15);
        assert!(
            host.state.world.volumetric_fog.as_ref().map(|f| f.enabled).unwrap_or(false),
            "Showcase scene must persist & load VolumetricFogSettings"
        );

        // 1. Verify RenderSettingsPatch volume & volumetric_fog + Undo/Redo roundtrip
        let mut custom_vol = VolumeSettings::default();
        custom_vol.step_scale = 1.45;
        let mut custom_fog = VolumetricFogSettings::default();
        custom_fog.enabled = true;
        custom_fog.density = 0.06;
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    volume: Some(custom_vol),
                    volumetric_fog: Some(custom_fog),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert!((host.state.settings.volume.step_scale - 1.45).abs() < 1e-4);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        assert!((host.state.settings.volume.step_scale - 1.0).abs() < 1e-4);

        // 2. Render showcase in all 3 style presets cleanly
        for preset in ["stylized_pbr_pixel", "hd2d_pbr", "true_color_pbr"] {
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some(preset.into()),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            host.sync_scene_lighting(&eff_settings);
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        }

        // 3. Verify 007-style stealth LOS query BEFORE smoke grenade (clear sightline -> T > 0.90)
        let guard_eye = [0.55, 1.05, -2.15];
        let hero_eye = [-0.55, 1.05, 1.95];
        let los_before = host
            .bus
            .query_cpu(
                &host.state,
                EngineQuery::VolumeTransmittanceRay {
                    from: guard_eye,
                    to: hero_eye,
                },
            )
            .unwrap();
        let t_before = los_before["transmittance"].as_f64().unwrap();
        assert!(
            t_before > 0.90,
            "Sightline between PatrolGuard and StealthHero must be clear before smoke grenade (T={t_before:.3})"
        );

        // 4. Enter Play Mode, activate GAS Ability.SmokeGrenade (scripts/abilities/smoke_grenade.luau)
        let hero_id = EntityId(10);
        host.enter_play();
        host.pause_play();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::GasActivateAbility {
                entity: hero_id,
                ability_id: "Ability.SmokeGrenade".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        host.step_sim(4, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        {
            let pw = host.play_world.as_ref().expect("play_world active");
            let (t_after, tau_after, hit_id) = pw.raycast_volume_transmittance(
                glam::Vec3::from(guard_eye),
                glam::Vec3::from(hero_eye),
            );
            assert!(
                t_after < 0.25 && hit_id.is_some(),
                "Smoke grenade must drop stealth LOS transmittance < 0.25 (T={t_after:.3}, tau={tau_after:.2}, hit={hit_id:?})"
            );
            let hero_e = pw.hecs_entity(hero_id).unwrap();
            let hero_asc = pw.ecs.get::<&AbilitySystemComp>(hero_e).unwrap();
            assert!(
                hero_asc.has_tag(&GameplayTag::new("Status.Concealed")),
                "smoke_grenade.luau must grant Status.Concealed when volumetric LOS transmittance < 0.25"
            );
        }

        // 5. Stop Play Mode cleanly rolls back spawned smoke & resets FluidSim!
        host.stop_play();
        assert_eq!(host.state.world.entity_count(), 15);
    }

    #[test]
    fn phase_d_dual_track_showcase_mpm_smoke_and_gaussian_cloud_comparison() {
        use engine_command::command::RenderSettingsPatch;
        use engine_core::render_settings::{DebugView, VolSplatBlendMode};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let scene_path = root.join("scenes").join("dual_track_volumetric_showcase.ron");
        assert!(scene_path.exists(), "missing {}", scene_path.display());

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            270,
            Some(&scene_path),
        );
        assert_eq!(host.state.world.entity_count(), 15);
        assert!(
            host.pool.has_vol_media(),
            "Dual-track showcase must register Track B VolumetricMedia Gaussian cloud & MPM Smoke"
        );
        assert!(
            host.mpm.particle_count() >= 350,
            "Expected MpmInject dust + direct MPM Smoke particles (got {})",
            host.mpm.particle_count()
        );

        // 1. Enter Play Mode and simulate 20 MPM frames -> zero NaNs, buoyant smoke moves
        host.enter_play();
        host.pause_play();
        host.step_sim(20, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0, "Dual-track MPM Smoke simulation must have 0 NaNs");
        assert!(stats.avg_speed > 0.05, "Wind + buoyancy must drive live MPM Smoke");

        // 2. Render across presets, blend modes, and diagnostic views cleanly
        let configs = [
            ("hd2d_pbr", VolSplatBlendMode::SortedAlpha, DebugView::Final),
            ("stylized_pbr_pixel", VolSplatBlendMode::Stochastic4Spp, DebugView::Final),
            ("stylized_pbr_pixel", VolSplatBlendMode::Stochastic1Spp, DebugView::Final),
            ("true_color_pbr", VolSplatBlendMode::SortedAlpha, DebugView::Final),
            ("hd2d_pbr", VolSplatBlendMode::SortedAlpha, DebugView::VolumeShadows),
            ("hd2d_pbr", VolSplatBlendMode::SortedAlpha, DebugView::VolSplatTransmittance),
        ];
        for (preset, blend, dv) in configs {
            let mut vcfg = host.state.settings.volume.clone();
            vcfg.vol_splat_blend_mode = blend;
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some(preset.into()),
                        debug_view: Some(dv),
                        volume: Some(vcfg),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            host.sync_scene_lighting(&eff_settings);
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                1.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        }

        // 3. Stop Play Mode cleanly rolls back MPM & world state
        host.stop_play();
        assert_eq!(host.state.world.entity_count(), 15);
    }
}

#[allow(dead_code)]
struct PlayMaterialOverride {
    color: [u8; 3],
    ramp_id: u8,
    footprint: engine_splat::types::FootprintShape,
    outline_group_id: u16,
    opacity_mult: f32,
}

/// Compare an entity's Play-mode `PixelMaterialComp` against its Edit rest baseline.
/// Returns `Some(...)` only when runtime scripts/cues altered its color/ramp/material so GPU
/// instancing can apply a zero-rebake, zero-MPM-reset `INSTANCE_FLAG_MAT_OVERRIDE | TINT_OVERRIDE`.
fn play_material_override(
    edit_world: &GameWorld,
    play_world: &GameWorld,
    id: EntityId,
) -> Option<PlayMaterialOverride> {
    let pe = play_world.hecs_entity(id)?;
    let pm = play_world.ecs.get::<&PixelMaterialComp>(pe).ok()?;
    let rest_mat = edit_world
        .hecs_entity(id)
        .and_then(|ee| edit_world.ecs.get::<&PixelMaterialComp>(ee).ok().map(|m| (*m).clone()));
    if let Some(rm) = rest_mat {
        if pm.color == rm.color
            && pm.ramp_id == rm.ramp_id
            && pm.footprint == rm.footprint
            && pm.outline_group_id == rm.outline_group_id
            && (pm.opacity - rm.opacity).abs() < 1e-4
        {
            return None;
        }
        let opacity_mult = if rm.opacity > 1e-4 {
            (pm.opacity / rm.opacity).clamp(0.0, 1.0)
        } else {
            1.0
        };
        Some(PlayMaterialOverride {
            color: pm.color,
            ramp_id: pm.ramp_id,
            footprint: pm.footprint,
            outline_group_id: pm.outline_group_id,
            opacity_mult,
        })
    } else {
        Some(PlayMaterialOverride {
            color: pm.color,
            ramp_id: pm.ramp_id,
            footprint: pm.footprint,
            outline_group_id: pm.outline_group_id,
            opacity_mult: 1.0,
        })
    }
}

/// Clone an Edit `GameWorld` into a Play snapshot with every `AbilitySystemComp` runtime-initialized.
pub(crate) fn clone_play_world_initialized(world: &GameWorld) -> GameWorld {
    let pw = world.clone_snapshot();
    for &id in pw.entity_ids() {
        if let Some(e) = pw.hecs_entity(id) {
            if let Ok(mut asc) = pw.ecs.get::<&mut AbilitySystemComp>(e) {
                asc.ensure_runtime_init();
            }
        }
    }
    pw
}
