mod splash;

use engine_command::command::{CommandSource, EngineCommand};
use engine_editor::i18n::{
    UiLanguage, current_language, init_language_from_disk, t, tf,
};
use engine_editor::shell::EditorShell;
use engine_editor::viewport::EditorViewport;
use engine_gpu::context::GpuContext;
use engine_runtime::host::{
    AnchorViewportPolicy, EngineHost, EngineMode, ExtractPolicy, ViewportId, ViewportRenderRequest,
};
use engine_runtime::ipc::IpcServer;
use splash::{
    SplashRenderer, SplashStage, centered_window_position, create_splash_window,
    load_studio_window_icon,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{
    DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

fn studio_window_title() -> &'static str {
    t("studio.window_title") /* SplaX Studio — Agent-Native Pixel Gaussian Splat Engine */
}
const STUDIO_DEFAULT_LOGICAL_WIDTH: f64 = 1440.0;
const STUDIO_DEFAULT_LOGICAL_HEIGHT: f64 = 860.0;
const SPLASH_MIN_DISPLAY_SECS: f32 = 0.25;

#[derive(Debug)]
enum AppEvent {
    RpcWakeup,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct StudioLaunchArgs {
    project_dir: Option<PathBuf>,
    initial_scene: Option<PathBuf>,
    no_splash: bool,
    show_help: bool,
    show_version: bool,
}

impl StudioLaunchArgs {
    fn parse() -> Self {
        let env_no_splash = std::env::var("SPLAX_NO_SPLASH")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Self::parse_from(std::env::args().skip(1), env_no_splash)
    }

    fn parse_from<I, S>(args: I, env_no_splash: bool) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut out = Self {
            no_splash: env_no_splash,
            ..Self::default()
        };
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_ref() {
                "--help" | "-h" => out.show_help = true,
                "--version" | "-V" => out.show_version = true,
                "--no-splash" => out.no_splash = true,
                "--project" | "-p" => {
                    if let Some(p) = iter.next() {
                        out.project_dir = Some(PathBuf::from(p.as_ref()));
                    }
                }
                "--scene" => {
                    if let Some(s) = iter.next() {
                        out.initial_scene = Some(PathBuf::from(s.as_ref()));
                    }
                }
                other if !other.starts_with('-') && out.initial_scene.is_none() => {
                    out.initial_scene = Some(PathBuf::from(other));
                }
                _ => {}
            }
        }
        out
    }
}

fn print_studio_usage() {
    println!(
        "SplaX Studio v{}\n\
         Usage: splax-studio [OPTIONS] [SCENE]\n\n\
         Options:\n\
         \x20 -p, --project <DIR>   Open the specified SplaX project directory\n\
         \x20     --scene <PATH>    Load the specified scene file on startup\n\
         \x20     --no-splash       Skip the startup splash screen (or set SPLAX_NO_SPLASH=1)\n\
         \x20 -h, --help            Show this help message and exit\n\
         \x20 -V, --version         Show version and exit",
        env!("CARGO_PKG_VERSION")
    );
}

struct StudioState {
    // Drop dependents before `window` and `gpu`.
    ipc: Option<IpcServer>,
    host: EngineHost,
    egui_renderer: egui_wgpu::Renderer,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    window: Arc<Window>,
    gpu: GpuContext,

    last_ipc_scene_name: String,
    last_language: UiLanguage,
    editor: EditorShell,
    scene_viewport: EditorViewport,
    runtime_viewport: EditorViewport,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,

    modifiers: ModifiersState,
    cursor_locked: bool,
    window_focused: bool,
    swallow_capture_release: Option<MouseButton>,
    needs_silent_cursor_resync: bool,
    last_viewport_rect_px: Option<[f32; 4]>,
    last_cursor_px: [f32; 2],
    last_frame: Instant,
}

impl StudioState {
    fn new(
        window: Arc<Window>,
        project_dir: Option<PathBuf>,
        initial_scene: Option<PathBuf>,
        proxy: EventLoopProxy<AppEvent>,
    ) -> Self {
        let size = sanitized_window_size(window.inner_size());
        let (gpu, surface, surface_config) =
            GpuContext::new_windowed(window.clone(), size.width, size.height)
                .expect("Failed to initialize windowed GPU context");

        let project = discover_project(project_dir.as_deref(), initial_scene.as_deref());
        let host = build_engine_host(&gpu, size, project, initial_scene.as_deref());
        let ipc = start_ipc(&host, proxy);
        Self::finish_from_parts(window, gpu, surface, surface_config, host, ipc)
    }

    fn finish_from_parts(
        window: Arc<Window>,
        gpu: GpuContext,
        surface: wgpu::Surface<'static>,
        surface_config: wgpu::SurfaceConfiguration,
        host: EngineHost,
        ipc: Option<IpcServer>,
    ) -> Self {
        let size = sanitized_window_size(window.inner_size());
        let endpoint = ipc
            .as_ref()
            .map(|s| s.descriptor.endpoint.clone())
            .unwrap_or_default();

        let last_language = init_language_from_disk(host.project.vfs.project_root());
        window.set_title(studio_window_title());
        let egui_ctx = egui::Context::default();
        engine_editor::fonts::install_default_fonts(&egui_ctx);
        engine_editor::theme::apply_ue5_theme(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let mut egui_renderer =
            egui_wgpu::Renderer::new(&gpu.device, surface_config.format, None, 1, false);
        let scene_viewport = EditorViewport::new(
            &gpu.device,
            &mut egui_renderer,
            size.width / 2,
            size.height / 2,
        );
        let runtime_viewport = EditorViewport::new(
            &gpu.device,
            &mut egui_renderer,
            (size.width / 2).max(1),
            (size.height / 2).max(1),
        );
        let mut editor = EditorShell::new(endpoint);
        editor.load_project_layout(host.project.vfs.project_root());

        let last_ipc_scene_name = host.state.world.meta.name.clone();
        Self {
            ipc,
            host,
            egui_renderer,
            surface,
            surface_config,
            window,
            gpu,
            last_ipc_scene_name,
            last_language,
            editor,
            scene_viewport,
            runtime_viewport,
            egui_ctx,
            egui_state,
            modifiers: ModifiersState::empty(),
            cursor_locked: false,
            window_focused: true,
            swallow_capture_release: None,
            needs_silent_cursor_resync: false,
            last_viewport_rect_px: None,
            last_cursor_px: [0.0, 0.0],
            last_frame: Instant::now(),
        }
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.surface_config.width = new_size.width;
        self.surface_config.height = new_size.height;
        self.surface.configure(&self.gpu.device, &self.surface_config);
    }

    fn sync_cursor_lock(&mut self, want_locked: bool) {
        let (play_w, play_h) = if self.editor.runtime_view.focused {
            (self.runtime_viewport.width, self.runtime_viewport.height)
        } else {
            (self.scene_viewport.width, self.scene_viewport.height)
        };
        if want_locked == self.cursor_locked {
            self.host.input.cursor_locked = self.cursor_locked;
            if self.cursor_locked {
                self.host
                    .input
                    .set_mouse_pos_silent(play_w as f32 * 0.5, play_h as f32 * 0.5);
            }
            return;
        }
        if want_locked {
            let grabbed = self
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            if grabbed {
                self.cursor_locked = true;
                self.host.input.cursor_locked = true;
                self.window.set_cursor_visible(false);
                self.host
                    .input
                    .set_mouse_pos_silent(play_w as f32 * 0.5, play_h as f32 * 0.5);
            } else {
                let _ = self.window.set_cursor_grab(CursorGrabMode::None);
                self.window.set_cursor_visible(true);
                self.cursor_locked = false;
                self.host.input.cursor_locked = false;
                self.editor.play_cursor_captured = false;
            }
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            self.window.set_cursor_visible(true);
            self.cursor_locked = false;
            self.host.input.cursor_locked = false;
            self.needs_silent_cursor_resync = true;
        }
    }

    fn cursor_in_play_viewport(&self) -> bool {
        let Some([x0, y0, x1, y1]) = self.last_viewport_rect_px else {
            return false;
        };
        let [cx, cy] = self.last_cursor_px;
        cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1
    }

    fn handle_event(&mut self, event: &WindowEvent) -> bool {
        // Paired release swallow for a consumed cursor-capture click (never reaches egui or gameplay).
        if let WindowEvent::MouseInput {
            state: ElementState::Released,
            button,
            ..
        } = event
        {
            if self.swallow_capture_release == Some(*button) {
                self.swallow_capture_release = None;
                return false;
            }
        }

        // Unified pre-tick Play input routing when OS cursor lock is engaged:
        // keep pointer events out of Studio egui chrome and route straight to `host.input`.
        if self.cursor_locked && self.host.mode.is_playing() {
            match event {
                WindowEvent::MouseInput { state, button, .. } => {
                    let pressed = *state == ElementState::Pressed;
                    match button {
                        MouseButton::Left => self.host.input.set_mouse_button(0, pressed),
                        MouseButton::Right => self.host.input.set_mouse_button(1, pressed),
                        MouseButton::Middle => self.host.input.set_mouse_button(2, pressed),
                        _ => {}
                    }
                    return false;
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let s = match delta {
                        MouseScrollDelta::LineDelta(_, y) => *y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.02,
                    };
                    self.host.input.add_mouse_wheel(s);
                    return false;
                }
                WindowEvent::CursorMoved { .. } => {
                    return false;
                }
                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            physical_key: PhysicalKey::Code(KeyCode::Escape),
                            state: ElementState::Pressed,
                            repeat: false,
                            ..
                        },
                    ..
                } => {
                    self.sync_cursor_lock(false);
                    self.editor.play_cursor_captured = false;
                    self.host.input.press_key("escape");
                    return false;
                }
                _ => {}
            }
        } else if matches!(self.host.mode, EngineMode::Play { paused: false }) {
            match event {
                WindowEvent::CursorMoved { position, .. } => {
                    self.last_cursor_px = [position.x as f32, position.y as f32];
                    if self.needs_silent_cursor_resync {
                        self.needs_silent_cursor_resync = false;
                        self.host
                            .input
                            .set_mouse_pos_silent(position.x as f32, position.y as f32);
                    } else if self.cursor_in_play_viewport() {
                        self.host
                            .input
                            .set_mouse_pos(position.x as f32, position.y as f32);
                    }
                }
                WindowEvent::MouseInput {
                    state: ElementState::Pressed,
                    button,
                    ..
                } => {
                    if self.window_focused
                        && !self.egui_ctx.wants_keyboard_input()
                        && self.cursor_in_play_viewport()
                        && (self.host.input.cursor_lock_requested
                            || self.host.input.cursor_relock_on_next_click)
                    {
                        self.host.input.cursor_relock_on_next_click = false;
                        self.swallow_capture_release = Some(*button);
                        self.editor.play_cursor_captured = true;
                        self.sync_cursor_lock(true);
                        if self.cursor_locked {
                            self.host.input.cursor_lock_requested = true;
                        }
                        self.host.input.record_cursor_capture_click();
                        return false;
                    }
                }
                _ => {}
            }
        } else if let WindowEvent::CursorMoved { position, .. } = event {
            self.last_cursor_px = [position.x as f32, position.y as f32];
        }

        let _ = self.egui_state.on_window_event(&self.window, event);
        match event {
            WindowEvent::CloseRequested => {
                self.sync_cursor_lock(false);
                let _ = self
                    .editor
                    .save_project_layout(self.host.project.vfs.project_root());
                return true;
            }
            WindowEvent::Resized(s) => self.resize(*s),
            WindowEvent::Focused(focused) => {
                self.window_focused = *focused;
                if !focused {
                    self.sync_cursor_lock(false);
                    self.editor.play_cursor_captured = false;
                    self.swallow_capture_release = None;
                    self.host.input.clear_transient_input();
                    self.host.input.cursor_relock_on_next_click = false;
                }
            }
            WindowEvent::ModifiersChanged(m) => self.modifiers = m.state(),
            WindowEvent::DroppedFile(path) => {
                let ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if ext == "ron" || ext == "json" {
                    if let Err(err) = self.host.load_file(&self.gpu.device, &self.gpu.queue, path) {
                        self.host.status_message = err;
                    } else {
                        self.editor.reset_scene_state();
                        if let Some(ref mut ipc) = self.ipc {
                            ipc.update_scene_name(&self.host.state.world.meta.name);
                        }
                    }
                } else if matches!(
                    ext.as_str(),
                    "glb" | "gltf" | "obj" | "stl" | "skp" | "vox" | "ply" | "spz" | "gsz"
                        | "splat" | "bin" | "spxg2" | "fbx"
                ) {
                    // Open interactive Import Dialog instead of wiping the active scene!
                    self.editor.open_import_dialog(path.clone());
                } else {
                    self.host.status_message = tf(
                        "studio.dropped_unsupported_file",
                        &[("path", &path.display())],
                    ) /* Dropped unsupported file '{path}' (drop .ron/.json to open scene, or 3D/3DGS model to import) */;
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
                if !self.egui_ctx.wants_keyboard_input()
                    && !self.host.mode.is_playing()
                    && !self.modifiers.control_key()
                    && *code == KeyCode::KeyR
                {
                    let _ = self.host.execute_command(
                        &self.gpu.device,
                        &self.gpu.queue,
                        CommandSource::Ui,
                        EngineCommand::FrameCamera,
                        None,
                    );
                }
            }
            _ => {}
        }
        false
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;

        // Drain live Agent/CLI JSON-RPC requests safely on the main thread
        if let Some(ref ipc) = self.ipc {
            self.host
                .drain_rpc(&self.gpu.device, &self.gpu.queue, &ipc.rx, 16);
        }

        // 1. Run egui_dock IDE layout FIRST so exact viewport visibility & desired sizes are known
        //    BEFORE rendering (zero black frames on resize or first RunTime open!).
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let mut editor_out = Default::default();
        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            editor_out = self.editor.draw(
                ctx,
                &mut self.host,
                &self.scene_viewport,
                &self.runtime_viewport,
            );
        });
        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);

        // Resize offscreen viewport textures BEFORE rendering (egui_renderer updates the same TextureId in place!)
        if let Some((w, h)) = editor_out.desired_viewport_size {
            self.scene_viewport
                .ensure_size(&self.gpu.device, &mut self.egui_renderer, w, h);
        }
        if let Some((w, h)) = editor_out.desired_runtime_size {
            self.runtime_viewport
                .ensure_size(&self.gpu.device, &mut self.egui_renderer, w, h);
        }

        // Gameplay / HUD dimensions follow RunTime when visible, else Scene
        let (gameplay_w, gameplay_h) = if editor_out.runtime_visible {
            (self.runtime_viewport.width, self.runtime_viewport.height)
        } else {
            (self.scene_viewport.width, self.scene_viewport.height)
        };

        let want_pre_lock = self.window_focused
            && matches!(self.host.mode, EngineMode::Play { paused: false })
            && self.editor.play_cursor_captured
            && self.host.input.cursor_lock_requested;
        self.sync_cursor_lock(want_pre_lock);
        let _ticks = self.host.tick_frame(
            &self.gpu.device,
            &self.gpu.queue,
            dt,
            gameplay_w,
            gameplay_h,
        );

        let output = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.gpu.device, &self.surface_config);
                return;
            }
            Err(_) => return,
        };
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Select recording source from scheduled visible viewports BEFORE extraction so recording
        // never captures an unrendered view or mismatches camera clipping planes!
        let scene_vis = editor_out.scene_visible;
        let runtime_vis = editor_out.runtime_visible;
        let capture_target: Option<ViewportId> = if self.host.mode.is_playing() && runtime_vis {
            Some(ViewportId::Runtime)
        } else if runtime_vis && !scene_vis {
            Some(ViewportId::Runtime)
        } else if scene_vis {
            Some(ViewportId::Primary)
        } else {
            None
        };

        // 2. Render visible 3D viewports via the 3-tier multi-viewport pipeline (anchor first!)
        if scene_vis || runtime_vis {
            let runtime_is_anchor =
                (self.host.mode.is_playing() && runtime_vis) || (runtime_vis && !scene_vis);
            let anchor_policy = if runtime_is_anchor {
                AnchorViewportPolicy::Runtime
            } else {
                AnchorViewportPolicy::Primary
            };
            let mut world_frame = self.host.begin_render_frame(
                &self.gpu.device,
                &self.gpu.queue,
                anchor_policy,
            );

            let scene_cam = self.host.editor_camera();
            let runtime_cam = self.host.play_camera();
            let scene_render_ui = !runtime_vis && self.host.mode.is_playing();
            let runtime_extract = if capture_target == Some(ViewportId::Runtime) {
                ExtractPolicy::FullDebugAndCapture
            } else {
                ExtractPolicy::None
            };

            let render_scene = |host: &mut EngineHost,
                                frame: &mut engine_runtime::host::WorldRenderFrame,
                                is_anchor: bool| {
                let mut enc = self.gpu.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("studio_scene_viewport_encoder"),
                    },
                );
                let req = ViewportRenderRequest {
                    id: ViewportId::Primary,
                    output_view: &self.scene_viewport.view,
                    output_w: self.scene_viewport.width,
                    output_h: self.scene_viewport.height,
                    output_format: EditorViewport::FORMAT,
                    target_generation: self.scene_viewport.generation,
                    camera: scene_cam.clone(),
                    is_gi_anchor: is_anchor,
                    allow_cluster_cull: is_anchor,
                    allow_custom_hooks: true,
                    extract_policy: ExtractPolicy::FullDebugAndCapture,
                    render_ui_overlay: scene_render_ui,
                    use_export_pipeline: false,
                    profile_gpu: is_anchor,
                };
                host.encode_viewport_render(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &mut enc,
                    frame,
                    &req,
                );
                self.gpu.queue.submit(Some(enc.finish()));
            };

            let render_runtime = |host: &mut EngineHost,
                                  frame: &mut engine_runtime::host::WorldRenderFrame,
                                  is_anchor: bool| {
                let mut enc = self.gpu.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("studio_runtime_viewport_encoder"),
                    },
                );
                let req = ViewportRenderRequest {
                    id: ViewportId::Runtime,
                    output_view: &self.runtime_viewport.view,
                    output_w: self.runtime_viewport.width,
                    output_h: self.runtime_viewport.height,
                    output_format: EditorViewport::FORMAT,
                    target_generation: self.runtime_viewport.generation,
                    camera: runtime_cam.clone(),
                    is_gi_anchor: is_anchor,
                    allow_cluster_cull: is_anchor,
                    allow_custom_hooks: true,
                    extract_policy: runtime_extract,
                    render_ui_overlay: true,
                    use_export_pipeline: false,
                    profile_gpu: is_anchor,
                };
                host.encode_viewport_render(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &mut enc,
                    frame,
                    &req,
                );
                self.gpu.queue.submit(Some(enc.finish()));
            };

            // Always encode Anchor FIRST so post-flip Option 2B WRC GI is published to the follower view
            if runtime_is_anchor {
                if runtime_vis {
                    render_runtime(&mut self.host, &mut world_frame, true);
                }
                if scene_vis {
                    render_scene(&mut self.host, &mut world_frame, false);
                }
            } else {
                if scene_vis {
                    render_scene(&mut self.host, &mut world_frame, true);
                }
                if runtime_vis {
                    render_runtime(&mut self.host, &mut world_frame, false);
                }
            }

            let mut end_enc = self.gpu.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some("studio_end_world_frame_encoder"),
                },
            );
            self.host.end_render_frame(&mut end_enc, world_frame);
            self.gpu.queue.submit(Some(end_enc.finish()));
        } else {
            // Zero-visible-viewport path: drain ticks & simulation cleanly without drawing
            self.host
                .step_frame_without_viewports(&self.gpu.device, &self.gpu.queue);
        }

        // 3. Composite egui_dock IDE onto swapchain
        let mut egui_encoder = self.gpu.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("studio_egui_composite_encoder"),
            },
        );
        let tris = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut egui_encoder,
            &tris,
            &screen_desc,
        );
        {
            let rpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_dock_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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

        self.gpu.queue.submit(Some(egui_encoder.finish()));
        self.host
            .post_render_capture_for(&self.gpu.device, &self.gpu.queue, capture_target);
        output.present();

        // 4. Apply CommandBus actions & RT5 Scene picking cleanly after present
        self.last_viewport_rect_px = editor_out.viewport_rect_px;
        let want_from_editor = editor_out.want_runtime_cursor_lock;
        let launch_harness = editor_out.launch_external_harness;
        self.editor
            .apply_output(&self.gpu.device, &self.gpu.queue, &mut self.host, editor_out);
        // Immediately sync cursor lock AFTER Stop/Pause/CommandBus execution so Play -> Edit
        // restores the OS cursor on the exact same frame with zero 1-frame delay!
        let still_unpaused_play = matches!(self.host.mode, EngineMode::Play { paused: false });
        if !still_unpaused_play {
            self.editor.play_cursor_captured = false;
        }
        self.sync_cursor_lock(
            self.window_focused
                && still_unpaused_play
                && want_from_editor
                && self.editor.play_cursor_captured
                && self.host.input.cursor_lock_requested,
        );
        if launch_harness {
            let pid = std::process::id().to_string();
            let proj_root = self.host.harness_workspace_root();
            match spawn_external_harness_window(&pid, &proj_root) {
                Ok(msg) => self.host.status_message = msg,
                Err(err) => self.host.status_message = err,
            }
        }
        let cur_lang = current_language();
        if cur_lang != self.last_language {
            self.last_language = cur_lang;
            self.window.set_title(studio_window_title());
        }
        if self.host.state.world.meta.name != self.last_ipc_scene_name {
            self.last_ipc_scene_name = self.host.state.world.meta.name.clone();
            if let Some(ref mut ipc) = self.ipc {
                ipc.update_scene_name(&self.last_ipc_scene_name);
            }
        }
        if let Some(ref mut ipc) = self.ipc {
            let cur_root = self
                .host
                .project
                .vfs
                .project_root()
                .map(|p| p.display().to_string());
            if ipc.descriptor.project_root != cur_root {
                ipc.set_project_root(cur_root);
            }
        }
    }
}

fn sanitized_window_size(size: PhysicalSize<u32>) -> PhysicalSize<u32> {
    if size.width == 0 || size.height == 0 {
        PhysicalSize::new(
            STUDIO_DEFAULT_LOGICAL_WIDTH as u32,
            STUDIO_DEFAULT_LOGICAL_HEIGHT as u32,
        )
    } else {
        size
    }
}

fn discover_project(
    project_dir: Option<&std::path::Path>,
    initial_scene: Option<&std::path::Path>,
) -> engine_vfs::ProjectContext {
    engine_vfs::ProjectContext::discover(project_dir.or(initial_scene)).unwrap_or_else(|_| {
        engine_vfs::ProjectContext::discover(None).expect("fallback project")
    })
}

fn build_engine_host(
    gpu: &GpuContext,
    size: PhysicalSize<u32>,
    project: engine_vfs::ProjectContext,
    initial_scene: Option<&std::path::Path>,
) -> EngineHost {
    let size = sanitized_window_size(size);
    // Studio renders 3D scene into EditorViewport::FORMAT (Rgba8UnormSrgb), composited by egui
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        EditorViewport::FORMAT,
        size.width,
        size.height,
        project,
        initial_scene,
    );
    host.enable_project_log_file("studio");
    host.install_sample_pack(
        &engine_samples::sample_builtin_scripts(),
        &["cues/combat_cues"],
        engine_samples::sample_audio_cue_routes(),
        Arc::new(engine_samples::builtin_world_by_name),
    );
    if initial_scene.is_none()
        && !host
            .project
            .vfs
            .exists_res(&host.project.manifest.startup_scene)
    {
        let _ = host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Ui,
            EngineCommand::LoadPreset {
                name: "floating_island".into(),
            },
            None,
        );
    }
    host
}

fn start_ipc(host: &EngineHost, proxy: EventLoopProxy<AppEvent>) -> Option<IpcServer> {
    let wake_fn = Arc::new(move || {
        let _ = proxy.send_event(AppEvent::RpcWakeup);
    });
    match IpcServer::start("studio", &host.state.world.meta.name, wake_fn, true) {
        Ok(mut s) => {
            s.set_project_root(
                host.project
                    .vfs
                    .project_root()
                    .map(|p| p.display().to_string()),
            );
            Some(s)
        }
        Err(e) => {
            log::warn!("IPC server unavailable: {e}");
            None
        }
    }
}

fn create_main_studio_window(event_loop: &ActiveEventLoop, visible: bool) -> Arc<Window> {
    let mut attrs = Window::default_attributes()
        .with_title(studio_window_title())
        .with_inner_size(LogicalSize::new(
            STUDIO_DEFAULT_LOGICAL_WIDTH,
            STUDIO_DEFAULT_LOGICAL_HEIGHT,
        ))
        .with_window_icon(load_studio_window_icon())
        .with_visible(visible);
    if let Some(pos) = centered_window_position(
        event_loop,
        STUDIO_DEFAULT_LOGICAL_WIDTH,
        STUDIO_DEFAULT_LOGICAL_HEIGHT,
    ) {
        attrs = attrs.with_position(pos);
    }
    Arc::new(event_loop.create_window(attrs).expect("create_window"))
}

/// Incremental staged initialization driver rendered behind the floating splash window.
///
/// Field declaration order guarantees `ipc`, `host`, `main_surface`, and `splash` always drop
/// before `main_window`, `gpu`, and `studio` (which holds `gpu` after `WorkspaceAndUi`).
struct SplashBootstrap {
    ipc: Option<IpcServer>,
    host: Option<EngineHost>,
    main_surface: Option<wgpu::Surface<'static>>,
    main_surface_config: Option<wgpu::SurfaceConfiguration>,
    splash: SplashRenderer,
    main_window: Option<Arc<Window>>,
    gpu: Option<GpuContext>,
    studio: Option<Box<StudioState>>,
    project: Option<engine_vfs::ProjectContext>,
    stage: SplashStage,
    frames_in_stage: u32,
    detail_override: Option<String>,
}

impl SplashBootstrap {
    fn gpu_ref(&self) -> &GpuContext {
        self.gpu
            .as_ref()
            .or_else(|| self.studio.as_ref().map(|s| &s.gpu))
            .expect("GpuContext must be owned by SplashBootstrap or staged StudioState")
    }

    fn main_window_id(&self) -> Option<WindowId> {
        self.main_window
            .as_ref()
            .map(|w| w.id())
            .or_else(|| self.studio.as_ref().map(|s| s.window.id()))
    }
}

enum StartupPhase {
    Uninitialized,
    Splash(Box<SplashBootstrap>),
    Running(Box<StudioState>),
}

struct StudioApp {
    project_dir: Option<PathBuf>,
    initial_scene: Option<PathBuf>,
    no_splash: bool,
    proxy: EventLoopProxy<AppEvent>,
    phase: StartupPhase,
}

impl StudioApp {
    fn advance_splash_stage(&mut self, event_loop: &ActiveEventLoop) {
        let StartupPhase::Splash(boot) = &mut self.phase else {
            return;
        };

        // Paint at least two frames per stage BEFORE running its synchronous work so the OS
        // compositor displays the updated status label and progress bar immediately.
        if boot.frames_in_stage < 2 && boot.stage != SplashStage::Ready {
            return;
        }

        match boot.stage {
            SplashStage::GpuAndWindow => {
                let main_win = create_main_studio_window(event_loop, false);
                let sz = sanitized_window_size(main_win.inner_size());
                let (surf, cfg) = boot
                    .gpu_ref()
                    .recreate_surface(main_win.clone(), sz.width, sz.height)
                    .expect("Failed to create Studio main surface");
                boot.main_window = Some(main_win);
                boot.main_surface = Some(surf);
                boot.main_surface_config = Some(cfg);
                boot.stage = SplashStage::ProjectAndVfs;
                boot.frames_in_stage = 0;
            }
            SplashStage::ProjectAndVfs => {
                let proj = discover_project(
                    self.project_dir.as_deref(),
                    self.initial_scene.as_deref(),
                );
                boot.project = Some(proj);
                boot.stage = SplashStage::RendererAndScene;
                boot.frames_in_stage = 0;
            }
            SplashStage::RendererAndScene => {
                let proj = boot.project.take().expect("project initialized");
                let sz = boot
                    .main_window
                    .as_ref()
                    .map(|w| sanitized_window_size(w.inner_size()))
                    .unwrap_or_else(|| {
                        PhysicalSize::new(
                            STUDIO_DEFAULT_LOGICAL_WIDTH as u32,
                            STUDIO_DEFAULT_LOGICAL_HEIGHT as u32,
                        )
                    });
                let host = build_engine_host(
                    boot.gpu_ref(),
                    sz,
                    proj,
                    self.initial_scene.as_deref(),
                );
                boot.detail_override = Some(tf(
                    "studio.splash.scene_ready_mounting_luau",
                    &[("name", &host.state.world.meta.name)],
                ) /* Scene ready: {name} — Mounting Luau VM & IPC... */);
                boot.host = Some(host);
                boot.stage = SplashStage::ScriptsAndIpc;
                boot.frames_in_stage = 0;
            }
            SplashStage::ScriptsAndIpc => {
                let host_ref = boot.host.as_ref().expect("host initialized");
                boot.ipc = start_ipc(host_ref, self.proxy.clone());
                boot.detail_override = None;
                boot.stage = SplashStage::WorkspaceAndUi;
                boot.frames_in_stage = 0;
            }
            SplashStage::WorkspaceAndUi => {
                let win = boot.main_window.take().expect("main window");
                let gpu = boot.gpu.take().expect("gpu context");
                let surf = boot.main_surface.take().expect("main surface");
                let cfg = boot.main_surface_config.take().expect("main surface config");
                let host = boot.host.take().expect("engine host");
                let ipc = boot.ipc.take();

                // Build Studio workspace & render targets while Splash stays visible (zero gap).
                let mut studio =
                    StudioState::finish_from_parts(win, gpu, surf, cfg, host, ipc);
                // Pre-render 2 warmup frames into the hidden main swapchain so Studio appears
                // with settled egui_dock viewport sizing and zero white/black flash.
                if studio.surface_config.width > 0 && studio.surface_config.height > 0 {
                    studio.render_frame();
                    studio.render_frame();
                }
                boot.studio = Some(Box::new(studio));
                boot.stage = SplashStage::Ready;
                boot.frames_in_stage = 0;
            }
            SplashStage::Ready => {
                let ready_to_reveal = boot.splash.displayed_progress() >= 0.992
                    && boot.splash.elapsed_secs() >= SPLASH_MIN_DISPLAY_SECS;
                if !ready_to_reveal {
                    return;
                }
                let old = std::mem::replace(&mut self.phase, StartupPhase::Uninitialized);
                if let StartupPhase::Splash(mut b) = old {
                    let studio = b.studio.take().expect("staged studio state");
                    studio.window.set_visible(true);
                    studio.window.focus_window();
                    // Explicitly drop splash (its surface & egui renderer) before entering Running.
                    drop(b);
                    studio.window.request_redraw();
                    self.phase = StartupPhase::Running(studio);
                }
            }
        }
    }
}

impl ApplicationHandler<AppEvent> for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if !matches!(self.phase, StartupPhase::Uninitialized) {
            return;
        }
        if self.no_splash {
            let window = create_main_studio_window(event_loop, true);
            let st = StudioState::new(
                window,
                self.project_dir.clone(),
                self.initial_scene.clone(),
                self.proxy.clone(),
            );
            self.phase = StartupPhase::Running(Box::new(st));
            return;
        }

        // Create borderless Splash window HIDDEN first, initialize wgpu + decode artwork +
        // present 2 warmup frames BEFORE revealing -> eliminates blank white-screen flash.
        let splash_win = create_splash_window(event_loop);
        let sz = splash_win.inner_size();
        let (gpu, splash_surface, splash_cfg) =
            GpuContext::new_windowed(splash_win.clone(), sz.width.max(1), sz.height.max(1))
                .expect("Failed to initialize splash GPU context");
        let mut splash = SplashRenderer::new(splash_win, &gpu, splash_surface, splash_cfg);
        splash.render_frame(&gpu, SplashStage::GpuAndWindow, None);
        splash.render_frame(&gpu, SplashStage::GpuAndWindow, None);
        splash.window.set_visible(true);
        splash.window.request_redraw();
        self.phase = StartupPhase::Splash(Box::new(SplashBootstrap {
            ipc: None,
            host: None,
            main_surface: None,
            main_surface_config: None,
            splash,
            main_window: None,
            gpu: Some(gpu),
            studio: None,
            project: None,
            stage: SplashStage::GpuAndWindow,
            frames_in_stage: 0,
            detail_override: None,
        }));
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: AppEvent) {
        if let StartupPhase::Running(ref st) = self.phase {
            st.window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        match &mut self.phase {
            StartupPhase::Uninitialized => {}
            StartupPhase::Splash(boot) => {
                if window_id == boot.splash.window.id() {
                    if matches!(event, WindowEvent::RedrawRequested) {
                        boot.frames_in_stage = boot.frames_in_stage.saturating_add(1);
                        let gpu = boot
                            .gpu
                            .as_ref()
                            .or_else(|| boot.studio.as_ref().map(|s| &s.gpu))
                            .expect("GpuContext available");
                        boot.splash.render_frame(
                            gpu,
                            boot.stage,
                            boot.detail_override.as_deref(),
                        );
                        self.advance_splash_stage(event_loop);
                        return;
                    }
                    let should_close = {
                        let gpu = boot
                            .gpu
                            .as_ref()
                            .or_else(|| boot.studio.as_ref().map(|s| &s.gpu))
                            .expect("GpuContext available");
                        boot.splash.handle_event(gpu, &event)
                    };
                    if should_close {
                        self.phase = StartupPhase::Uninitialized;
                        event_loop.exit();
                    }
                } else if boot.main_window_id() == Some(window_id) {
                    if let WindowEvent::Resized(new_sz) = event {
                        if new_sz.width > 0 && new_sz.height > 0 {
                            if let Some(studio) = boot.studio.as_mut() {
                                studio.resize(new_sz);
                            } else if let (Some(surf), Some(cfg), Some(gpu)) = (
                                boot.main_surface.as_mut(),
                                boot.main_surface_config.as_mut(),
                                boot.gpu.as_ref(),
                            ) {
                                cfg.width = new_sz.width;
                                cfg.height = new_sz.height;
                                surf.configure(&gpu.device, cfg);
                            }
                        }
                    }
                }
            }
            StartupPhase::Running(state) => {
                if window_id != state.window.id() {
                    return;
                }
                if matches!(event, WindowEvent::RedrawRequested) {
                    state.render_frame();
                    return;
                }
                if state.handle_event(&event) {
                    event_loop.exit();
                }
            }
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if let StartupPhase::Running(state) = &mut self.phase {
                if state.cursor_locked && state.host.mode.is_playing() {
                    state.host.input.add_mouse_delta(dx as f32, dy as f32);
                }
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        match &self.phase {
            StartupPhase::Uninitialized => {}
            StartupPhase::Splash(boot) => {
                boot.splash.window.request_redraw();
            }
            StartupPhase::Running(state) => {
                state.window.request_redraw();
            }
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        // Ensure Splash / Studio GPU surfaces and IPC shut down cleanly before the loop tears down.
        self.phase = StartupPhase::Uninitialized;
    }
}

fn spawn_external_harness_window(pid: &str, project_root: &std::path::Path) -> Result<String, String> {
    let exe_name = if cfg!(windows) {
        "splax-harness.exe"
    } else {
        "splax-harness"
    };
    let candidate = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(exe_name)))
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(exe_name));

    std::process::Command::new(&candidate)
        .arg("--attach")
        .arg(pid)
        .arg("--project")
        .arg(project_root)
        .spawn()
        .map(|child| {
            tf(
                "studio.launched_external_agent_harness",
                &[("child_pid", &child.id()), ("pid", &pid)],
            ) /* Launched external Agent Harness window (pid={child_pid}, attached to Studio PID {pid}) */
        })
        .map_err(|e| {
            tf(
                "studio.could_not_launch_harness",
                &[("path", &candidate.display()), ("e", &e)],
            ) /* Could not launch `{path}` ({e}). Build it first with `cargo build -p splax-harness`. */
        })
}

fn main() {
    let args = StudioLaunchArgs::parse();
    if args.show_help {
        print_studio_usage();
        return;
    }
    if args.show_version {
        println!("splax-studio {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    let _ = init_language_from_disk(args.project_dir.as_deref());
    let _ = engine_debug::init_global_logger(
        engine_debug::LogLevel::Info,
        true,
        engine_debug::LogLevel::Info,
    );
    let event_loop = EventLoop::<AppEvent>::with_user_event()
        .build()
        .expect("EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let proxy = event_loop.create_proxy();
    let mut app = StudioApp {
        project_dir: args.project_dir,
        initial_scene: args.initial_scene,
        no_splash: args.no_splash,
        proxy,
        phase: StartupPhase::Uninitialized,
    };
    event_loop.run_app(&mut app).expect("run_app");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_launch_args_parse_flags_and_env() {
        let a = StudioLaunchArgs::parse_from(
            ["--project", "my_proj", "--no-splash", "scenes/demo.ron"],
            false,
        );
        assert_eq!(a.project_dir, Some(PathBuf::from("my_proj")));
        assert_eq!(a.initial_scene, Some(PathBuf::from("scenes/demo.ron")));
        assert!(a.no_splash);
        assert!(!a.show_help);
        assert!(!a.show_version);

        let b = StudioLaunchArgs::parse_from(["-p", "dir", "--scene", "a.ron", "-h"], true);
        assert_eq!(b.project_dir, Some(PathBuf::from("dir")));
        assert_eq!(b.initial_scene, Some(PathBuf::from("a.ron")));
        assert!(b.no_splash);
        assert!(b.show_help);

        let c = StudioLaunchArgs::parse_from(["-V"], false);
        assert!(c.show_version);
        assert!(!c.no_splash);
    }

    #[test]
    fn sanitized_window_size_falls_back_on_zero_dimension() {
        assert_eq!(
            sanitized_window_size(PhysicalSize::new(0, 0)),
            PhysicalSize::new(1440, 860)
        );
        assert_eq!(
            sanitized_window_size(PhysicalSize::new(1920, 0)),
            PhysicalSize::new(1440, 860)
        );
        assert_eq!(
            sanitized_window_size(PhysicalSize::new(1280, 720)),
            PhysicalSize::new(1280, 720)
        );
    }
}
