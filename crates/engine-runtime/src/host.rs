use crate::ipc::PendingRpc;
use engine_assets::hot_reload::SceneHotReloader;
use engine_assets::loader::load_asset_from_path;
use engine_command::bus::{CommandBus, EngineState, RuntimeHook};
use engine_command::command::{
    CommandReceipt, CommandSource, EngineCommand, EngineQuery, SimControl,
};
use engine_core::clock::FixedTimestep;
use engine_core::dirty::DirtyFlags;
use engine_ecs::world::GameWorld;
use engine_gpu::splat_pool::GpuSplatPool;
use engine_physics_mpm::solver::MpmSolver;
use engine_render::observability::{render_diagnostic_passes, render_turnaround_contact_sheet};
use engine_render::pipeline::SplatRenderer;
use engine_render::settings::DebugView;
use engine_scene::scene_doc::SceneDoc;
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

    pub elapsed_anim: f32,
    pub fps_smooth: f32,
    pub frame_ms: f32,
    pub status_message: String,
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

        let mut state = if let Some(path) = initial_scene {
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

        let mut pool = GpuSplatPool::new(device, state.baked_world.splats.len());
        let mut mpm = MpmSolver::new(device);
        if MpmSolver::world_has_mpm(&state.world) {
            state.baked_world = mpm.rebuild_from_world(
                device,
                queue,
                &state.world,
                Some(state.bake_resolution),
                &mut pool,
            );
        } else {
            pool.upload_rest(device, queue, &state.baked_world.splats);
        }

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

        Self {
            state,
            play_world: None,
            mode: EngineMode::Edit,
            bus: CommandBus::new(),
            clock: FixedTimestep::new(60.0),
            pool,
            mpm,
            renderer,
            reloader,
            elapsed_anim: 0.0,
            fps_smooth: 60.0,
            frame_ms: 16.6,
            status_message,
            pending_rest_to_live_copy: false,
            pending_mpm_reset: false,
            pending_step_ticks: 0,
            pending_step_dt: None,
            pending_sim_ticks: 0,
            pending_sim_dt: 1.0 / 60.0,
            last_viewport_size: (vw, vh),
        }
    }

    fn sync_world_to_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if MpmSolver::world_has_mpm(&self.state.world) {
            self.state.baked_world = self.mpm.rebuild_from_world(
                device,
                queue,
                &self.state.world,
                Some(self.state.bake_resolution),
                &mut self.pool,
            );
        } else {
            self.mpm.clear();
            self.pool
                .upload_rest(device, queue, &self.state.baked_world.splats);
        }
        if self.mode.is_playing() {
            self.play_world = Some(self.state.world.clone_snapshot());
            self.pending_rest_to_live_copy = true;
            self.pending_mpm_reset = true;
        }
    }

    /// Returns active ECS world (`play_world` during Play, authoritative `state.world` during Edit).
    pub fn active_world(&self) -> &GameWorld {
        self.play_world.as_ref().unwrap_or(&self.state.world)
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
        self.sync_world_to_gpu(device, queue);
        self.renderer.update_palette(
            queue,
            self.state.active_palette(),
            self.state.settings.use_color_ramps,
        );
        self.status_message = format!(
            "Loaded '{}' ({} splats, {} MPM particles)",
            self.state.world.meta.name,
            self.state.baked_world.splats.len(),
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
        // Drain simulation control hooks emitted by CommandBus
        let hooks: Vec<RuntimeHook> = self.state.pending_runtime_hooks.drain(..).collect();
        for hook in hooks {
            match hook {
                RuntimeHook::SetSimControl(ctrl) => match ctrl {
                    SimControl::Play => self.enter_play(),
                    SimControl::Pause => self.pause_play(),
                    SimControl::Stop | SimControl::Edit => self.stop_play(),
                },
                RuntimeHook::StepSim { frames, dt } => self.step_sim(frames, dt),
                RuntimeHook::ApplyImpulse {
                    pos,
                    impulse,
                    radius,
                } => {
                    self.mpm.queue_impulse(pos, impulse, radius);
                }
            }
        }

        if dirty.intersects(DirtyFlags::UPLOAD_WORLD | DirtyFlags::REBUILD_MPM) {
            self.sync_world_to_gpu(device, queue);
        }
        if dirty.contains(DirtyFlags::UPDATE_PALETTE) {
            self.renderer.update_palette(
                queue,
                self.state.active_palette(),
                self.state.settings.use_color_ramps,
            );
        }
        if dirty.contains(DirtyFlags::VIRTUAL_SIZE) {
            let (vw, vh) = self.last_viewport_size;
            self.renderer.ensure_virtual_size(
                device,
                vw,
                vh,
                self.state.settings.pixel_scale,
            );
        }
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

        // Poll RON/JSON hot-reloader (in Edit mode only so active Play isn't clobbered)
        if !self.mode.is_playing() {
            if let Some(res) = self.reloader.poll() {
                match res {
                    Ok(script) => {
                        let doc = SceneDoc::from_scene_script(&script);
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
            device.poll(wgpu::Maintain::Wait);
        }
    }

    /// Encode GPU rest->live snapshot copy + unified WGSL MPM substeps + Splat rendering Passes 1..4
    /// in the same CommandEncoder (zero-copy between MPM physics and 3DGS rasterizer!).
    pub fn encode_render_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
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
                // Multi-tick StepSim: flush rest->live first, then advance sim_time per tick
                // so kinematic oscillating bodies move smoothly across every stepped frame.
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
                // Normal 60 FPS live Play (0 or 1 tick): zero-copy inside the SAME CommandEncoder!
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
        } else {
            self.pending_sim_ticks = 0;
            if self.pending_rest_to_live_copy {
                self.pool.copy_rest_to_live(encoder);
                self.pending_rest_to_live_copy = false;
            }
        }

        self.renderer.encode_frame(
            device,
            queue,
            encoder,
            output_view,
            &self.pool,
            &self.state.baked_world.splats,
            &self.state.camera,
            &self.state.settings,
            self.elapsed_anim,
        );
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
                            self.active_world().find_by_kind_id(pick.kind_id)
                        } else {
                            None
                        };
                        Ok(serde_json::json!({
                            "pick": pick,
                            "matched_entity": matched,
                        }))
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
                let (vw, vh) = self.renderer.virtual_size();
                let sc = req.scale.unwrap_or(self.state.settings.pixel_scale).clamp(1, 8);
                let dummy = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("rpc_shot_dummy"),
                    size: wgpu::Extent3d {
                        width: vw * sc,
                        height: vh * sc,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.renderer.output_format(),
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let view = dummy.create_view(&Default::default());
                let mut encoder = device.create_command_encoder(&Default::default());
                self.encode_render_to_view(device, queue, &mut encoder, &view);
                queue.submit(Some(encoder.finish()));
                device.poll(wgpu::Maintain::Wait);
                let export_res = self.renderer.export_png(device, queue, &req.out, sc);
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
                let (sw, sh) = render_turnaround_contact_sheet(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.state.baked_world.splats,
                    &self.state.camera,
                    &self.state.settings,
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
                let files = render_diagnostic_passes(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.state.baked_world.splats,
                    &self.state.camera,
                    &self.state.settings,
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
        let (wb, _) = load_asset_from_path(path, None)?;
        reloader.clear();
        let mut st = EngineState::new_default();
        st.world.meta.name = wb.name.clone();
        st.baked_world = wb;
        st.camera
            .frame_bounds(st.baked_world.center(), st.baked_world.radius());
        Ok(st)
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
}
