#![cfg_attr(all(target_os = "windows", not(test)), windows_subsystem = "windows")]

mod splash;

use engine_command::command::{CommandSource, EngineCommand};
use engine_core::i18n::{UiLanguage, current_language, init_language_from_disk, t, tf};
use engine_editor::shell::EditorShell;
use engine_editor::viewport::EditorViewport;
use engine_gpu::context::GpuContext;
use engine_runtime::host::EngineHost;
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
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

#[derive(Debug)]
enum AppEvent {
    RpcWakeup,
}

struct StudioState {
    egui_renderer: egui_wgpu::Renderer,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    window: Arc<Window>,
    gpu: GpuContext,

    host: EngineHost,
    ipc: Option<IpcServer>,
    last_ipc_scene_name: String,
    last_window_title: String,
    last_language: UiLanguage,
    editor: EditorShell,
    scene_viewport: EditorViewport,
    runtime_viewport: EditorViewport,
    last_scene_visible: bool,
    last_runtime_visible: bool,
    cursor_locked: bool,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,

    last_frame: Instant,
}

impl StudioState {
    fn new(
        window: Arc<Window>,
        project_dir: Option<PathBuf>,
        initial_scene: Option<PathBuf>,
        proxy: EventLoopProxy<AppEvent>,
    ) -> Self {
        let size = window.inner_size();
        let (gpu, surface, surface_config) =
            GpuContext::new_windowed(window.clone(), size.width, size.height)
                .expect("Failed to initialize windowed GPU context");

        let project = discover_project(project_dir.as_deref(), initial_scene.as_deref());
        let host = build_engine_host(&gpu, size, project, initial_scene.as_deref());
        let ipc = start_ipc(&host, proxy);
        Self::finish_from_parts(
            window,
            gpu,
            surface,
            surface_config,
            host,
            ipc,
            initial_scene.as_deref(),
        )
    }

    fn finish_from_parts(
        window: Arc<Window>,
        gpu: GpuContext,
        surface: wgpu::Surface<'static>,
        surface_config: wgpu::SurfaceConfiguration,
        host: EngineHost,
        ipc: Option<IpcServer>,
        initial_scene: Option<&std::path::Path>,
    ) -> Self {
        let size = window.inner_size();
        let endpoint = ipc
            .as_ref()
            .map(|s| s.descriptor.endpoint.clone())
            .unwrap_or_default();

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
            size.width / 2,
            size.height / 2,
        );
        let mut editor = EditorShell::new(endpoint);
        editor.load_project_layout(host.project.vfs.project_root());
        editor.init_active_scene_from_host(&host, initial_scene);
        let last_language = init_language_from_disk(host.project.vfs.project_root());
        let initial_title = studio_window_title().to_string();
        window.set_title(&initial_title);

        let last_ipc_scene_name = host.state.world.meta.name.clone();
        Self {
            egui_renderer,
            surface,
            surface_config,
            window,
            gpu,
            host,
            ipc,
            last_ipc_scene_name,
            last_window_title: initial_title,
            last_language,
            editor,
            scene_viewport,
            runtime_viewport,
            last_scene_visible: true,
            last_runtime_visible: false,
            cursor_locked: false,
            egui_ctx,
            egui_state,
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
        if want_locked == self.cursor_locked {
            return;
        }
        self.cursor_locked = want_locked;
        self.window.set_cursor_visible(!want_locked);
        if want_locked {
            let _ = self
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined));
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
        }
    }

    fn handle_event(&mut self, event: &WindowEvent) -> bool {
        // Global Play-mode `~` (Backquote) toggle for the Runtime GM Command Console.
        // Uses PhysicalKey::Code(KeyCode::Backquote) so it works identically under both English & Chinese IME,
        // and whether free-look cursor lock is currently engaged or released!
        if let WindowEvent::KeyboardInput {
            event:
                KeyEvent {
                    physical_key: PhysicalKey::Code(KeyCode::Backquote),
                    state: ElementState::Pressed,
                    repeat: false,
                    ..
                },
            ..
        } = event
        {
            if self.host.mode.is_playing()
                && (self.editor.gm_console.open || !self.egui_ctx.wants_keyboard_input())
            {
                self.editor.gm_console.toggle();
                if self.editor.gm_console.open {
                    self.sync_cursor_lock(false);
                    self.editor.runtime_ui.cursor_captured = false;
                    self.host.input.clear_all();
                }
                return false;
            }
        }

        // When Play-mode free-look cursor lock is active, route mouse buttons & scroll wheel directly
        // to `host.input` and suppress pointer events to egui so in-game clicks never hit Studio chrome!
        if self.cursor_locked {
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
                            ..
                        },
                    ..
                } => {
                    self.sync_cursor_lock(false);
                    self.editor.runtime_ui.cursor_captured = false;
                }
                _ => {}
            }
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
            WindowEvent::Focused(false) => {
                self.sync_cursor_lock(false);
                self.editor.runtime_ui.cursor_captured = false;
                self.host.input.clear_all();
            }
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
                        if let Some(root) = self.host.project.vfs.project_root() {
                            if let Ok(rel) = path.strip_prefix(root) {
                                self.host.current_scene_uri =
                                    format!("res://{}", rel.to_string_lossy().replace('\\', "/"));
                            } else {
                                self.host.current_scene_uri.clear();
                            }
                        }
                        self.editor.mark_scene_clean(&self.host, Some(path.clone()));
                        self.editor.scene_list.dirty_rescan = true;
                        if let Some(ref mut ipc) = self.ipc {
                            ipc.update_scene_name(&self.host.state.world.meta.name);
                        }
                    }
                } else if ext == "skp" {
                    // Direct SketchUp (.skp) whitebox drag-and-drop into the active scene!
                    self.editor.open_whitebox_import_dialog(path.clone());
                } else if matches!(
                    ext.as_str(),
                    "glb" | "gltf" | "obj" | "stl" | "vox" | "ply" | "spz" | "gsz" | "splat"
                        | "bin" | "spxg2" | "fbx"
                ) {
                    // Open interactive Import Dialog instead of wiping the active scene!
                    self.editor.open_import_dialog(path.clone());
                } else {
                    let disp = path.display().to_string();
                    self.host.status_message = tf("studio.dropped_unsupported_file_disp_drop", &[("disp", &disp)]) /* Dropped unsupported file '{disp}' (drop .ron/.json to open scene, or .skp / 3D / 3DGS model to import) */;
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

        // 1. Run egui_dock IDE layout FIRST so we know THIS frame's exact Scene & RunTime visibility
        //    and pixel sizes BEFORE rendering 3D — guarantees ZERO black frames when switching to
        //    RunTime in Edit mode, splitting side-by-side, resizing, or starting/stopping Play!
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

        // Resize offscreen Scene & RunTime render targets BEFORE rendering 3D (keeps same TextureIds!)
        if let Some((w, h)) = editor_out.desired_viewport_size {
            self.scene_viewport
                .ensure_size(&self.gpu.device, &mut self.egui_renderer, w, h);
        }
        if let Some((w, h)) = editor_out.desired_runtime_viewport_size {
            self.runtime_viewport
                .ensure_size(&self.gpu.device, &mut self.egui_renderer, w, h);
        }
        let scene_vis = editor_out.scene_viewport_visible;
        let runtime_vis = editor_out.runtime_viewport_visible;
        self.last_scene_visible = scene_vis;
        self.last_runtime_visible = runtime_vis;

        let is_playing = self.host.mode.is_playing();
        self.sync_cursor_lock(is_playing && editor_out.want_runtime_cursor_lock);
        let primary_is_runtime = (is_playing && runtime_vis) || (!scene_vis && runtime_vis);
        let (primary_w, primary_h) = if primary_is_runtime {
            (self.runtime_viewport.width, self.runtime_viewport.height)
        } else {
            (self.scene_viewport.width, self.scene_viewport.height)
        };

        let _ticks = self.host.tick_frame(
            &self.gpu.device,
            &self.gpu.queue,
            dt,
            primary_w,
            primary_h,
        );
        // Flush pending simulation/KCC/CameraBrain steps BEFORE sampling `game_cam` so the rendered
        // camera pose is 100% frame-synchronous with this tick's character transform (zero 1-frame jitter!).
        self.host
            .flush_pending_gpu_state(&self.gpu.device, &self.gpu.queue);

        let dual_visible = scene_vis && runtime_vis;
        let scene_cam = self.host.scene_camera();
        let game_cam = self.host.game_camera();

        // 2. Render primary 3D viewport (RunTime Game View when playing or active alone; Scene View otherwise)
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("studio_frame_encoder"),
            });
        if primary_is_runtime {
            self.host.encode_render_to_view_with_camera(
                &self.gpu.device,
                &self.gpu.queue,
                &mut encoder,
                &self.runtime_viewport.view,
                game_cam.clone(),
                true,
            );
        } else if scene_vis {
            self.host.encode_render_to_view_with_camera(
                &self.gpu.device,
                &self.gpu.queue,
                &mut encoder,
                &self.scene_viewport.view,
                scene_cam.clone(),
                false,
            );
        }

        // 2b. When BOTH Scene & RunTime windows are docked side-by-side, submit primary pass first
        //     (prevents camera uniform aliasing) and render the secondary viewport cleanly at its exact size!
        if dual_visible {
            self.gpu.queue.submit(Some(encoder.finish()));
            let mut sec_encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("studio_secondary_viewport_encoder"),
                    });
            if primary_is_runtime {
                self.host.encode_secondary_render_to_view(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &mut sec_encoder,
                    &self.scene_viewport.view,
                    self.scene_viewport.width,
                    self.scene_viewport.height,
                    self.scene_viewport.generation,
                    &scene_cam,
                    false,
                );
            } else {
                self.host.encode_secondary_render_to_view(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &mut sec_encoder,
                    &self.runtime_viewport.view,
                    self.runtime_viewport.width,
                    self.runtime_viewport.height,
                    self.runtime_viewport.generation,
                    &game_cam,
                    true,
                );
            }
            self.gpu.queue.submit(Some(sec_encoder.finish()));
            encoder = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("studio_egui_composite_encoder"),
                });
        }

        // 3. Composite freshly-rendered Scene / RunTime textures & egui IDE chrome onto swapchain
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
            &mut encoder,
            &tris,
            &screen_desc,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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

        self.gpu.queue.submit(Some(encoder.finish()));
        self.host
            .post_render_capture(&self.gpu.device, &self.gpu.queue);
        output.present();

        // 4. Apply CommandBus actions cleanly after present
        let launch_harness = editor_out.launch_external_harness;
        self.editor
            .apply_output(&self.gpu.device, &self.gpu.queue, &mut self.host, editor_out);
        if launch_harness {
            let pid = std::process::id().to_string();
            let proj_root = self.host.harness_workspace_root();
            match spawn_external_harness_window(&pid, &proj_root) {
                Ok(msg) => self.host.status_message = msg,
                Err(err) => self.host.status_message = err,
            }
        }
        if self.host.state.world.meta.name != self.last_ipc_scene_name {
            self.last_ipc_scene_name = self.host.state.world.meta.name.clone();
            if let Some(ref mut ipc) = self.ipc {
                ipc.update_scene_name(&self.last_ipc_scene_name);
            }
        }
        let cur_lang = current_language();
        if cur_lang != self.last_language {
            self.last_language = cur_lang;
        }
        let desired_title = studio_window_title().to_string();
        if desired_title != self.last_window_title {
            self.last_window_title = desired_title;
            self.window.set_title(&self.last_window_title);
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
        .with_inner_size(LogicalSize::new(1440.0, 860.0))
        .with_window_icon(load_studio_window_icon())
        .with_visible(visible);
    if let Some(pos) = centered_window_position(event_loop, 1440.0, 860.0) {
        attrs = attrs.with_position(pos);
    }
    Arc::new(event_loop.create_window(attrs).expect("create_window"))
}

/// Incremental staged initialization driver rendered behind the floating splash window.
struct SplashBootstrap {
    splash: SplashRenderer,
    gpu: GpuContext,
    stage: SplashStage,
    frames_in_stage: u32,
    detail_override: Option<String>,
    main_window: Option<Arc<Window>>,
    main_surface: Option<wgpu::Surface<'static>>,
    main_surface_config: Option<wgpu::SurfaceConfiguration>,
    project: Option<engine_vfs::ProjectContext>,
    host: Option<EngineHost>,
    ipc: Option<IpcServer>,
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

        // Paint at least one frame on each stage BEFORE running its synchronous work
        // so Windows DWM shows the newly updated status label & progress bar immediately.
        if boot.frames_in_stage < 2 && boot.stage != SplashStage::Ready {
            return;
        }

        match boot.stage {
            SplashStage::GpuAndWindow => {
                let main_win = create_main_studio_window(event_loop, false);
                let sz = main_win.inner_size();
                let (surf, cfg) = boot
                    .gpu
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
                let _ = init_language_from_disk(proj.vfs.project_root());
                boot.project = Some(proj);
                boot.stage = SplashStage::RendererAndScene;
                boot.frames_in_stage = 0;
            }
            SplashStage::RendererAndScene => {
                let proj = boot.project.take().expect("project initialized");
                let sz = boot
                    .main_window
                    .as_ref()
                    .map(|w| w.inner_size())
                    .unwrap_or(PhysicalSize::new(1440, 860));
                let host = build_engine_host(
                    &boot.gpu,
                    sz,
                    proj,
                    self.initial_scene.as_deref(),
                );
                boot.detail_override = Some(tf(
                    "studio.splash.stage_scene_loaded",
                    &[("scene", &host.state.world.meta.name)],
                ) /* Scene ready: {scene} — Mounting Luau VM & IPC... */);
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
                boot.stage = SplashStage::Ready;
                boot.frames_in_stage = 0;
            }
            SplashStage::Ready => {
                // Allow smooth visual completion to 100% (~0.85s minimum polished display)
                let ready_to_reveal =
                    boot.splash.displayed_progress() >= 0.992 && boot.splash.elapsed_secs() >= 0.85;
                if !ready_to_reveal {
                    return;
                }
                let old = std::mem::replace(&mut self.phase, StartupPhase::Uninitialized);
                if let StartupPhase::Splash(b) = old {
                    let SplashBootstrap {
                        splash,
                        gpu,
                        main_window,
                        main_surface,
                        main_surface_config,
                        host,
                        ipc,
                        ..
                    } = *b;
                    let win = main_window.expect("main window");
                    let surf = main_surface.expect("main surface");
                    let cfg = main_surface_config.expect("main surface config");
                    let host = host.expect("engine host");
                    // Build Studio workspace & render targets while Splash is still visible (zero desktop gap)
                    let mut studio = StudioState::finish_from_parts(
                        win,
                        gpu,
                        surf,
                        cfg,
                        host,
                        ipc,
                        self.initial_scene.as_deref(),
                    );
                    // Pre-render 2 frames into the HIDDEN main Studio swapchain FIRST
                    // (frame 1 resolves egui_dock viewport sizes; frame 2 renders 3D scene at exact pixel size)
                    // so the Studio window appears with ZERO white/black flash!
                    studio.render_frame();
                    studio.render_frame();
                    studio.window.set_visible(true);
                    studio.window.focus_window();
                    drop(splash);
                    studio.window.request_redraw();
                    self.phase = StartupPhase::Running(Box::new(studio));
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
        // present 2 warmup frames into swapchain BEFORE revealing -> eliminates Windows white-screen flash!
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
            splash,
            gpu,
            stage: SplashStage::GpuAndWindow,
            frames_in_stage: 0,
            detail_override: None,
            main_window: None,
            main_surface: None,
            main_surface_config: None,
            project: None,
            host: None,
            ipc: None,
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
                        boot.splash.render_frame(
                            &boot.gpu,
                            boot.stage,
                            boot.detail_override.as_deref(),
                        );
                        self.advance_splash_stage(event_loop);
                        return;
                    }
                    if boot.splash.handle_event(&boot.gpu, &event) {
                        event_loop.exit();
                    }
                } else if boot
                    .main_window
                    .as_ref()
                    .is_some_and(|w| w.id() == window_id)
                {
                    if let WindowEvent::Resized(new_sz) = event {
                        if new_sz.width > 0 && new_sz.height > 0 {
                            if let (Some(surf), Some(cfg)) =
                                (boot.main_surface.as_mut(), boot.main_surface_config.as_mut())
                            {
                                cfg.width = new_sz.width;
                                cfg.height = new_sz.height;
                                surf.configure(&boot.gpu.device, cfg);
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
}

fn studio_window_title() -> &'static str {
    t("studio.splax_studio_agent_native_pixel") /* SplaX Studio */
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
            let cid = child.id();
            tf("studio.launched_external_agent_harness_window", &[("cid", &cid), ("pid", &pid)]) /* Launched external Agent Harness window (pid={cid}, attached to Studio PID {pid}) */
        })
        .map_err(|e| {
            let disp = candidate.display().to_string();
            tf("studio.could_not_launch_disp_e", &[("disp", &disp), ("e", &e)]) /* Could not launch `{disp}` ({e}). Build it first with `cargo build -p splax-harness`. */
        })
}

fn main() {
    let _ = engine_debug::init_global_logger(
        engine_debug::LogLevel::Info,
        true,
        engine_debug::LogLevel::Info,
    );
    let mut project_dir: Option<PathBuf> = None;
    let mut initial_scene: Option<PathBuf> = None;
    let mut no_splash = std::env::var("SPLAX_NO_SPLASH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--project" | "-p" => {
                if let Some(p) = args.next() {
                    project_dir = Some(PathBuf::from(p));
                }
            }
            "--scene" => {
                if let Some(s) = args.next() {
                    initial_scene = Some(PathBuf::from(s));
                }
            }
            "--no-splash" => {
                no_splash = true;
            }
            other if !other.starts_with('-') && initial_scene.is_none() => {
                initial_scene = Some(PathBuf::from(other));
            }
            _ => {}
        }
    }
    let _ = init_language_from_disk(project_dir.as_deref());
    let event_loop = EventLoop::<AppEvent>::with_user_event()
        .build()
        .expect("EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let proxy = event_loop.create_proxy();
    let mut app = StudioApp {
        project_dir,
        initial_scene,
        no_splash,
        proxy,
        phase: StartupPhase::Uninitialized,
    };
    event_loop.run_app(&mut app).expect("run_app");
}
