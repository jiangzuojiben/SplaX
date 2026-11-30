use crate::camera::OrbitCamera;
use crate::palette::{PalettePreset, builtin_palettes};
use crate::renderer::pipeline::SplatRenderer;
use crate::renderer::settings::RenderSettings;
use crate::renderer::ui::{BuiltinScene, UiState, draw_studio_ui};
use crate::splat::baker::{
    bake_scene_script, generate_stress_field, preset_floating_island, preset_footprint_showcase,
    preset_retro_monolith,
};
use crate::splat::loader::load_asset_from_path;
use crate::splat::scene_script::{SceneHotReloader, SceneScript};
use crate::splat::types::WorldBuffer;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct GpuAppState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    renderer: SplatRenderer,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    world: WorldBuffer,
    active_script: Option<SceneScript>,
    reloader: SceneHotReloader,
    camera: OrbitCamera,
    settings: RenderSettings,
    palettes: Vec<PalettePreset>,
    ui_state: UiState,

    // Input & timing state
    lmb_down: bool,
    rmb_down: bool,
    mmb_down: bool,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
    elapsed_anim: f32,
    fps_smooth: f32,
}

impl GpuAppState {
    fn new(window: Arc<Window>, initial_scene_path: Option<PathBuf>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("create_surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("No suitable WebGPU adapter found");

        log::info!("Using GPU adapter: {:?}", adapter.get_info());

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("pixel_gs_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
            },
            None,
        ))
        .expect("request_device");

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            caps.present_modes[0]
        };

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let palettes = builtin_palettes();
        let mut settings = RenderSettings::default();
        let mut ui_state = UiState::default();
        let mut reloader = SceneHotReloader::new();
        let mut camera = OrbitCamera::new_isometric();

        let (world, active_script) = if let Some(path) = initial_scene_path {
            match load_asset_from_path(&path, None) {
                Ok((wb, script)) => {
                    if let Some(ref s) = script {
                        ui_state.bake_resolution = s.default_res;
                        reloader.watch(path.clone());
                    }
                    ui_state.status_message = format!("Loaded {}", path.display());
                    (wb, script)
                }
                Err(err) => {
                    log::error!("{err}");
                    ui_state.status_message = err;
                    let s = preset_floating_island();
                    let wb = bake_scene_script(&s, None);
                    (wb, Some(s))
                }
            }
        } else {
            // Auto-watch local scenes/floating_island.ron if present, else bake built-in preset
            let default_script = preset_floating_island();
            let wb = bake_scene_script(&default_script, None);
            (wb, Some(default_script))
        };

        settings.background_srgb = world.background;
        if let Some(ref pal_name) = world.default_palette {
            if let Some(idx) = palettes.iter().position(|p| p.name.eq_ignore_ascii_case(pal_name)) {
                ui_state.selected_palette = idx;
            }
        }
        camera.frame_bounds(world.center(), world.radius());

        let renderer = SplatRenderer::new(
            &device,
            &queue,
            surface_format,
            surface_config.width,
            surface_config.height,
            settings.pixel_scale,
            &world,
            &palettes[ui_state.selected_palette],
            &settings,
        );

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);

        Self {
            window,
            surface,
            device,
            queue,
            surface_config,
            renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
            world,
            active_script,
            reloader,
            camera,
            settings,
            palettes,
            ui_state,
            lmb_down: false,
            rmb_down: false,
            mmb_down: false,
            last_cursor: None,
            last_frame: Instant::now(),
            elapsed_anim: 0.0,
            fps_smooth: 60.0,
        }
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.surface_config.width = new_size.width;
        self.surface_config.height = new_size.height;
        self.surface.configure(&self.device, &self.surface_config);
        self.renderer.ensure_virtual_size(
            &self.device,
            self.surface_config.width,
            self.surface_config.height,
            self.settings.pixel_scale,
        );
    }

    fn apply_world(&mut self, world: WorldBuffer, script: Option<SceneScript>, reframe: bool) {
        self.settings.background_srgb = world.background;
        if let Some(ref pal_name) = world.default_palette {
            if let Some(idx) = self
                .palettes
                .iter()
                .position(|p| p.name.eq_ignore_ascii_case(pal_name))
            {
                self.ui_state.selected_palette = idx;
                self.renderer.update_palette(
                    &self.queue,
                    &self.palettes[idx],
                    self.settings.use_color_ramps,
                );
            }
        }
        if reframe {
            self.camera.frame_bounds(world.center(), world.radius());
        }
        self.renderer.upload_world(&self.device, &self.queue, &world);
        self.ui_state.status_message = format!(
            "Loaded '{}' ({} splats)",
            world.name,
            world.splats.len()
        );
        self.world = world;
        self.active_script = script;
    }

    fn load_builtin(&mut self, preset: BuiltinScene) {
        self.reloader.clear();
        match preset {
            BuiltinScene::FloatingIsland => {
                let s = preset_floating_island();
                self.ui_state.bake_resolution = s.default_res;
                let wb = bake_scene_script(&s, None);
                self.apply_world(wb, Some(s), true);
            }
            BuiltinScene::RetroMonolith => {
                let s = preset_retro_monolith();
                self.ui_state.bake_resolution = s.default_res;
                let wb = bake_scene_script(&s, None);
                self.apply_world(wb, Some(s), true);
            }
            BuiltinScene::FootprintShowcase => {
                let s = preset_footprint_showcase();
                self.ui_state.bake_resolution = s.default_res;
                let wb = bake_scene_script(&s, None);
                self.apply_world(wb, Some(s), true);
            }
            BuiltinScene::StressField250k => {
                let wb = generate_stress_field(250_000);
                self.apply_world(wb, None, true);
            }
            BuiltinScene::StressField500k => {
                let wb = generate_stress_field(500_000);
                self.apply_world(wb, None, true);
            }
        }
    }

    fn load_file(&mut self, path: &Path) {
        match load_asset_from_path(path, None) {
            Ok((wb, script)) => {
                if let Some(ref s) = script {
                    self.ui_state.bake_resolution = s.default_res;
                    self.reloader.watch(path.to_path_buf());
                } else {
                    self.reloader.clear();
                }
                self.apply_world(wb, script, true);
            }
            Err(err) => {
                log::error!("{err}");
                self.ui_state.status_message = err;
            }
        }
    }

    fn handle_window_event(&mut self, event: &WindowEvent) -> bool {
        let egui_resp = self.egui_state.on_window_event(&self.window, event);
        if egui_resp.consumed {
            return false;
        }

        match event {
            WindowEvent::CloseRequested => return true,
            WindowEvent::Resized(new_size) => self.resize(*new_size),
            WindowEvent::DroppedFile(path) => self.load_file(path),
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = *state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.lmb_down = pressed,
                    MouseButton::Right => self.rmb_down = pressed,
                    MouseButton::Middle => self.mmb_down = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((lx, ly)) = self.last_cursor {
                    let dx = (position.x - lx) as f32;
                    let dy = (position.y - ly) as f32;
                    if !self.egui_ctx.wants_pointer_input() {
                        if self.lmb_down {
                            self.camera.orbit(dx, dy);
                        } else if self.rmb_down || self.mmb_down {
                            self.camera
                                .pan(dx, dy, self.surface_config.height.max(1) as f32);
                        }
                    }
                }
                self.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !self.egui_ctx.wants_pointer_input() {
                    let scroll = match delta {
                        MouseScrollDelta::LineDelta(_, y) => *y,
                        MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.02,
                    };
                    self.camera.zoom(scroll);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        physical_key: PhysicalKey::Code(code),
                        ..
                    },
                ..
            } => {
                if !self.egui_ctx.wants_keyboard_input() {
                    match code {
                        KeyCode::Space => self.settings.animate = !self.settings.animate,
                        KeyCode::KeyR => {
                            self.camera
                                .frame_bounds(self.world.center(), self.world.radius());
                        }
                        KeyCode::Digit1 => self.camera.set_isometric_preset(),
                        KeyCode::Digit2 => self.camera.set_perspective_preset(),
                        KeyCode::Tab => self.ui_state.show_inspector = !self.ui_state.show_inspector,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        false
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.1);
        self.last_frame = now;

        let inst_fps = 1.0 / dt;
        self.fps_smooth = self.fps_smooth * 0.9 + inst_fps * 0.1;
        self.ui_state.fps = self.fps_smooth;
        self.ui_state.frame_ms = 1000.0 / self.fps_smooth.max(1.0);

        if self.settings.animate {
            self.elapsed_anim += dt * self.settings.anim_speed;
        }
        if self.camera.auto_turntable {
            self.camera.yaw += dt * self.camera.turntable_speed;
        }

        // Poll RON/JSON scene script hot-reloader
        if let Some(reload_result) = self.reloader.poll() {
            match reload_result {
                Ok(script) => {
                    self.ui_state.bake_resolution = script.default_res;
                    let wb = bake_scene_script(&script, None);
                    self.apply_world(wb, Some(script), false);
                }
                Err(err) => {
                    log::warn!("Hot-reload error: {err}");
                    self.ui_state.status_message = err;
                }
            }
        }

        // Keep virtual canvas synchronized with pixel_scale & window size
        self.renderer.ensure_virtual_size(
            &self.device,
            self.surface_config.width,
            self.surface_config.height,
            self.settings.pixel_scale,
        );

        let output = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.surface_config);
                return;
            }
            Err(wgpu::SurfaceError::Timeout) => return,
            Err(e) => {
                log::error!("Surface acquire error: {e:?}");
                return;
            }
        };
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("main_frame_encoder"),
            });

        // Passes 1..4: Pixel Gaussian Splat pipeline
        self.renderer.encode_frame(
            &self.queue,
            &mut encoder,
            &swap_view,
            &self.camera,
            &self.settings,
            self.elapsed_anim,
        );

        // Pass 5: egui Studio UI Overlay
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let virt_size = self.renderer.virtual_size();
        let win_size = (self.surface_config.width, self.surface_config.height);
        let splat_count = self.renderer.splat_count();
        let has_sdf = self.active_script.is_some();
        let world_name = self.world.name.clone();

        let mut ui_actions = Default::default();
        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            ui_actions = draw_studio_ui(
                ctx,
                &mut self.ui_state,
                &mut self.settings,
                &mut self.camera,
                &mut self.palettes,
                &mut self.reloader,
                &world_name,
                has_sdf,
                splat_count,
                virt_size,
                win_size,
            );
        });

        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);
        let tris = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.egui_renderer
                .render(&mut rpass.forget_lifetime(), &tris, &screen_desc);
        }
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit(Some(encoder.finish()));
        output.present();

        // Handle UI actions after submitting the frame
        if ui_actions.palette_dirty {
            self.renderer.update_palette(
                &self.queue,
                &self.palettes[self.ui_state.selected_palette],
                self.settings.use_color_ramps,
            );
        }
        if ui_actions.frame_camera {
            self.camera
                .frame_bounds(self.world.center(), self.world.radius());
        }
        if let Some(preset) = ui_actions.select_builtin {
            self.load_builtin(preset);
        }
        if ui_actions.rebake_current_sdf {
            if let Some(script) = self.active_script.clone() {
                let wb = bake_scene_script(&script, Some(self.ui_state.bake_resolution));
                self.apply_world(wb, Some(script), false);
            }
        }
        if let Some(path) = ui_actions.open_asset_file {
            self.load_file(&path);
        }
        if let Some(path) = ui_actions.save_script_ron {
            if let Some(ref script) = self.active_script {
                match script.save_ron(&path) {
                    Ok(()) => {
                        self.reloader.watch(path.clone());
                        self.ui_state.status_message =
                            format!("Saved & watching {}", path.display());
                    }
                    Err(e) => self.ui_state.status_message = e,
                }
            }
        }
        if let Some(path) = ui_actions.save_script_json {
            if let Some(ref script) = self.active_script {
                match script.save_json(&path) {
                    Ok(()) => {
                        self.reloader.watch(path.clone());
                        self.ui_state.status_message =
                            format!("Saved & watching {}", path.display());
                    }
                    Err(e) => self.ui_state.status_message = e,
                }
            }
        }
        if let Some(path) = ui_actions.export_png_native {
            match self.renderer.export_png(&self.device, &self.queue, &path, 1) {
                Ok((w, h)) => {
                    self.ui_state.status_message =
                        format!("Exported 1:1 PNG ({w}x{h}) -> {}", path.display());
                }
                Err(e) => self.ui_state.status_message = e,
            }
        }
        if let Some(path) = ui_actions.export_png_upscaled {
            match self.renderer.export_png(
                &self.device,
                &self.queue,
                &path,
                self.settings.pixel_scale,
            ) {
                Ok((w, h)) => {
                    self.ui_state.status_message =
                        format!("Exported upscaled PNG ({w}x{h}) -> {}", path.display());
                }
                Err(e) => self.ui_state.status_message = e,
            }
        }
    }
}

pub struct PixelGsApp {
    initial_scene_path: Option<PathBuf>,
    state: Option<GpuAppState>,
}

impl PixelGsApp {
    pub fn new(initial_scene_path: Option<PathBuf>) -> Self {
        Self {
            initial_scene_path,
            state: None,
        }
    }
}

impl ApplicationHandler for PixelGsApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Pixel-GS Studio — WebGPU + egui Pixel Gaussian Splat Renderer")
            .with_inner_size(PhysicalSize::new(1280, 760));
        let window = Arc::new(event_loop.create_window(attrs).expect("create_window"));
        self.state = Some(GpuAppState::new(window, self.initial_scene_path.clone()));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if matches!(event, WindowEvent::RedrawRequested) {
            state.render_frame();
            return;
        }
        if state.handle_window_event(&event) {
            event_loop.exit();
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}
