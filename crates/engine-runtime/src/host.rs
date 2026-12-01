use crate::ipc::PendingRpc;
use crate::schedule::EngineSchedule;
use engine_assets::asset_server::AssetServer;
use engine_assets::hot_reload::SceneHotReloader;
use engine_command::bus::{CommandBus, EngineState};
use engine_command::command::{CommandReceipt, CommandSource, EngineCommand, EngineQuery};
use engine_core::camera::OrbitCamera;
use engine_core::clock::FixedTimestep;
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_core::render_settings::RenderSettings;
use engine_ecs::components::{DirectionalLightComp, EntityId};
use engine_ecs::world::GameWorld;
use engine_gpu::splat_pool::GpuSplatPool;
use engine_physics_mpm::solver::MpmSolver;
use engine_render::observability::{render_diagnostic_passes, render_turnaround_contact_sheet};
use engine_render::pipeline::SplatRenderer;
use engine_render::settings::DebugView;
use engine_scene::scene_doc::{
    SceneDoc, assemble_scene_instances, build_entity_gpu_instance_with_mat,
    build_entity_material_gpu, collect_scene_lighting_input, compute_instances_world_bounds,
    resolve_active_directional_light, resolve_effective_render_settings, resolve_picked_entity,
    resolve_primary_camera, world_from_external_splat_file,
};
use engine_scene::spatial::query_splats_aabb_instanced;
use engine_splat::types::SplatGpu;
use glam::Vec3;
use std::collections::HashMap;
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
    /// Explicit 6-stage frame & reconciliation scheduler (`Command -> Hierarchy -> AssetSync -> InstanceSync -> Physics -> Render`).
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
    pending_sim_dt: f32,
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
            pending_sim_dt: 1.0 / 60.0,
            last_viewport_size: (vw, vh),
        };
        // Execute initial 4-stage sync (Command -> Hierarchy -> AssetSync -> InstanceSync) ONCE — zero double-baking!
        host.run_sync_schedule(device, queue, None);
        host
    }

    pub(crate) fn last_viewport_size(&self) -> (u32, u32) {
        self.last_viewport_size
    }

    /// Run Stages 1..4 of `EngineSchedule` (`Command -> Hierarchy -> AssetSync -> InstanceSync`).
    pub fn run_sync_schedule(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        extra_dirty: Option<DirtySet>,
    ) {
        let mut sched = std::mem::take(&mut self.schedule);
        sched.run_sync_stages(self, device, queue, extra_dirty);
        self.schedule = sched;
    }

    pub(crate) fn sync_world_to_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if MpmSolver::world_has_mpm(&self.state.world) {
            self.entity_to_instance.clear();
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
            self.play_world = Some(self.state.world.clone_snapshot());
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
            self.play_world = Some(self.state.world.clone_snapshot());
        }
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
        self.play_world = Some(self.state.world.clone_snapshot());
        self.clock.reset();
        self.pool.set_use_live(true);
        self.pending_rest_to_live_copy = true;
        self.pending_mpm_reset = true;
        self.pending_sim_ticks = 0;
        self.mode = EngineMode::Play { paused: false };
        self.status_message = "Entered Play Mode (Rest -> Live GPU snapshot + MPM active)".to_string();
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
        self.pool.set_use_live(false);
        self.mpm.clear_pending_impulse();
        self.pending_rest_to_live_copy = false;
        self.pending_mpm_reset = false;
        self.pending_step_ticks = 0;
        self.pending_sim_ticks = 0;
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
        self.run_sync_schedule(device, queue, None);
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
        let (receipt, dirty) = self
            .bus
            .execute(&mut self.state, source, cmd, coalesce_key)?;
        self.reconcile_dirty(device, queue, dirty);
        self.status_message = receipt.message.clone();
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
        let (receipt, dirty) = self
            .bus
            .execute_batch(&mut self.state, source, label, cmds)?;
        self.reconcile_dirty(device, queue, dirty);
        self.status_message = receipt.message.clone();
        Ok(receipt)
    }

    pub fn reconcile_dirty(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dirty: DirtyFlags,
    ) {
        let extra = if dirty.is_empty() {
            None
        } else {
            Some(DirtySet::from_flags(dirty))
        };
        self.run_sync_schedule(device, queue, extra);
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
        self.pending_sim_dt = tick_dt;
        fixed_ticks
    }

    /// Promote queued `StepSim` ticks into `pending_sim_ticks` and advance the deterministic clock.
    /// Called both by `tick_frame()` and synchronously before RPC render/stats queries so
    /// back-to-back RPCs (`ApplyImpulse` -> `StepSim` -> `render_shot`/`physics_stats`) never race.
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
        self.pending_sim_dt = step_dt.unwrap_or(self.clock.fixed_dt);
        n
    }

    fn flush_pending_gpu_state(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.state.dirty.is_empty() || !self.state.pending_runtime_hooks.is_empty() {
            self.run_sync_schedule(device, queue, None);
        }
        self.promote_pending_step_ticks();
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
        }
    }

    /// Stage 5 (`PhysicsStage`): encode rest->live copy & unified WGSL MPM substeps.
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
                    EngineQuery::RuntimeMetrics => Ok(serde_json::json!({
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
                    })),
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
        host.run_sync_schedule(&gpu.device, &gpu.queue, None);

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
            host.run_sync_schedule(&gpu.device, &gpu.queue, None);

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

            host.run_sync_schedule(&gpu.device, &gpu.queue, None);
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
}
