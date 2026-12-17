use engine_command::command::{CommandSource, EngineCommand};
use engine_core::i18n::{UiLanguage, current_language, init_language_from_disk, t, tf};
use engine_editor::shell::EditorShell;
use engine_editor::viewport::EditorViewport;
use engine_gpu::context::GpuContext;
use engine_runtime::host::EngineHost;
use engine_runtime::ipc::IpcServer;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

#[derive(Debug)]
enum AppEvent {
    RpcWakeup,
}

struct StudioState {
    window: Arc<Window>,
    gpu: GpuContext,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,

    host: EngineHost,
    ipc: Option<IpcServer>,
    last_ipc_scene_name: String,
    last_language: UiLanguage,
    editor: EditorShell,
    scene_viewport: EditorViewport,
    runtime_viewport: EditorViewport,
    last_scene_visible: bool,
    last_runtime_visible: bool,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    modifiers: ModifiersState,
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

        let project =
            engine_vfs::ProjectContext::discover(project_dir.as_deref().or(initial_scene.as_deref()))
                .unwrap_or_else(|_| {
                    engine_vfs::ProjectContext::discover(None).expect("fallback project")
                });
        // Studio renders 3D scene into EditorViewport::FORMAT (Rgba8UnormSrgb), composited by egui
        let mut host = EngineHost::new_with_project(
            &gpu.device,
            &gpu.queue,
            EditorViewport::FORMAT,
            size.width,
            size.height,
            project,
            initial_scene.as_deref(),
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

        let wake_fn = Arc::new(move || {
            let _ = proxy.send_event(AppEvent::RpcWakeup);
        });
        let ipc = match IpcServer::start("studio", &host.state.world.meta.name, wake_fn, true) {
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
        };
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
        let last_language = init_language_from_disk(host.project.vfs.project_root());
        window.set_title(studio_window_title());

        let last_ipc_scene_name = host.state.world.meta.name.clone();
        Self {
            window,
            gpu,
            surface,
            surface_config,
            host,
            ipc,
            last_ipc_scene_name,
            last_language,
            editor,
            scene_viewport,
            runtime_viewport,
            last_scene_visible: true,
            last_runtime_visible: false,
            egui_ctx,
            egui_state,
            egui_renderer,
            modifiers: ModifiersState::empty(),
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

    fn handle_event(&mut self, event: &WindowEvent) -> bool {
        let _ = self.egui_state.on_window_event(&self.window, event);
        match event {
            WindowEvent::CloseRequested => {
                let _ = self
                    .editor
                    .save_project_layout(self.host.project.vfs.project_root());
                return true;
            }
            WindowEvent::Resized(s) => self.resize(*s),
            WindowEvent::Focused(false) => self.host.input.clear_all(),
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
                        let cur_lang = current_language();
        if cur_lang != self.last_language {
            self.last_language = cur_lang;
            self.window.set_title(studio_window_title());
        }
        if let Some(ref mut ipc) = self.ipc {
                            ipc.update_scene_name(&self.host.state.world.meta.name);
                        }
                    }
                } else if matches!(
                    ext.as_str(),
                    "glb" | "gltf" | "obj" | "stl" | "vox" | "ply" | "spz" | "gsz" | "splat"
                        | "bin" | "spxg2" | "fbx"
                ) {
                    // Open interactive Import Dialog instead of wiping the active scene!
                    self.editor.open_import_dialog(path.clone());
                } else {
                    let disp = path.display().to_string();
                    self.host.status_message = tf("studio.dropped_unsupported_file_disp_drop", &[("disp", &disp)]) /* Dropped unsupported file '{disp}' (drop .ron/.json to open scene, or 3D/3DGS model to import) */;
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
            let cur_lang = current_language();
        if cur_lang != self.last_language {
            self.last_language = cur_lang;
            self.window.set_title(studio_window_title());
        }
        if let Some(ref mut ipc) = self.ipc {
                ipc.update_scene_name(&self.last_ipc_scene_name);
            }
        }
        let cur_lang = current_language();
        if cur_lang != self.last_language {
            self.last_language = cur_lang;
            self.window.set_title(studio_window_title());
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

struct StudioApp {
    project_dir: Option<PathBuf>,
    initial_scene: Option<PathBuf>,
    proxy: EventLoopProxy<AppEvent>,
    state: Option<StudioState>,
}

impl ApplicationHandler<AppEvent> for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(studio_window_title())
            .with_inner_size(PhysicalSize::new(1440, 860));
        let window = Arc::new(event_loop.create_window(attrs).expect("create_window"));
        self.state = Some(StudioState::new(
            window,
            self.project_dir.clone(),
            self.initial_scene.clone(),
            self.proxy.clone(),
        ));
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: AppEvent) {
        if let Some(ref st) = self.state {
            st.window.request_redraw();
        }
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
        if state.handle_event(&event) {
            event_loop.exit();
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref state) = self.state {
            state.window.request_redraw();
        }
    }
}

fn studio_window_title() -> &'static str {
    t("studio.splax_studio_agent_native_pixel") /* SplaX Studio — Agent-Native Pixel Gaussian Splat Engine */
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
        proxy,
        state: None,
    };
    event_loop.run_app(&mut app).expect("run_app");
}
