use engine_gpu::context::GpuContext;
use engine_runtime::host::EngineHost;
use engine_runtime::ipc::IpcServer;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[derive(Debug)]
enum PlayerEvent {
    RpcWakeup,
}

/// Standalone zero-editor game runtime binary (`claw-player`).
/// Starts immediately in Play mode, renders straight to the swapchain, and exposes live JSON-RPC IPC.
struct PlayerState {
    window: Arc<Window>,
    gpu: GpuContext,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    host: EngineHost,
    ipc: Option<IpcServer>,
    last_ipc_scene_name: String,

    lmb: bool,
    rmb: bool,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
}

impl PlayerState {
    fn new(
        window: Arc<Window>,
        initial_scene: Option<PathBuf>,
        proxy: EventLoopProxy<PlayerEvent>,
    ) -> Self {
        let size = window.inner_size();
        let (gpu, surface, surface_config) =
            GpuContext::new_windowed(window.clone(), size.width, size.height)
                .expect("windowed GPU init");

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            surface_config.format,
            surface_config.width,
            surface_config.height,
            initial_scene.as_deref(),
        );
        host.adopt_primary_camera();
        host.enter_play();

        let wake = Arc::new(move || {
            let _ = proxy.send_event(PlayerEvent::RpcWakeup);
        });
        let ipc = IpcServer::start("player", &host.state.world.meta.name, wake, true).ok();

        let last_ipc_scene_name = host.state.world.meta.name.clone();
        Self {
            window,
            gpu,
            surface,
            surface_config,
            host,
            ipc,
            last_ipc_scene_name,
            lmb: false,
            rmb: false,
            last_cursor: None,
            last_frame: Instant::now(),
        }
    }

    fn render_frame(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;

        if let Some(ref ipc) = self.ipc {
            self.host
                .drain_rpc(&self.gpu.device, &self.gpu.queue, &ipc.rx, 16);
        }
        if self.host.state.world.meta.name != self.last_ipc_scene_name {
            self.last_ipc_scene_name = self.host.state.world.meta.name.clone();
            if let Some(ref mut ipc) = self.ipc {
                ipc.update_scene_name(&self.last_ipc_scene_name);
            }
        }

        let _ = self.host.tick_frame(
            &self.gpu.device,
            &self.gpu.queue,
            dt,
            self.surface_config.width,
            self.surface_config.height,
        );

        let output = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.gpu.device, &self.surface_config);
                return;
            }
            Err(_) => return,
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.host
            .encode_render_to_view(&self.gpu.device, &self.gpu.queue, &mut encoder, &view);
        self.gpu.queue.submit(Some(encoder.finish()));
        output.present();
    }
}

struct PlayerApp {
    initial_scene: Option<PathBuf>,
    proxy: EventLoopProxy<PlayerEvent>,
    state: Option<PlayerState>,
}

impl ApplicationHandler<PlayerEvent> for PlayerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("CodeClaw Player — Standalone Runtime")
            .with_inner_size(PhysicalSize::new(1280, 720));
        let window = Arc::new(event_loop.create_window(attrs).expect("create_window"));
        self.state = Some(PlayerState::new(
            window,
            self.initial_scene.clone(),
            self.proxy.clone(),
        ));
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: PlayerEvent) {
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
        let Some(st) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(sz) if sz.width > 0 && sz.height > 0 => {
                st.surface_config.width = sz.width;
                st.surface_config.height = sz.height;
                st.surface.configure(&st.gpu.device, &st.surface_config);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let p = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => st.lmb = p,
                    MouseButton::Right => st.rmb = p,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((lx, ly)) = st.last_cursor {
                    let dx = (position.x - lx) as f32;
                    let dy = (position.y - ly) as f32;
                    if st.lmb {
                        st.host.state.camera.orbit(dx, dy);
                    } else if st.rmb {
                        st.host
                            .state
                            .camera
                            .pan(dx, dy, st.surface_config.height.max(1) as f32);
                    }
                }
                st.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let s = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.02,
                };
                st.host.state.camera.zoom(s);
            }
            WindowEvent::Focused(false) => {
                st.lmb = false;
                st.rmb = false;
                st.host.input.clear_all();
            }
            WindowEvent::KeyboardInput {
                event: KeyEvent {
                    physical_key,
                    state,
                    repeat,
                    ..
                },
                ..
            } => {
                if let Some(k) = physical_key_name(physical_key) {
                    match state {
                        ElementState::Pressed if !repeat => st.host.input.press_key(k),
                        ElementState::Released => st.host.input.release_key(k),
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => st.render_frame(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref st) = self.state {
            st.window.request_redraw();
        }
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let initial_scene = std::env::args().nth(1).map(PathBuf::from);
    let event_loop = EventLoop::<PlayerEvent>::with_user_event()
        .build()
        .expect("EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let proxy = event_loop.create_proxy();
    let mut app = PlayerApp {
        initial_scene,
        proxy,
        state: None,
    };
    event_loop.run_app(&mut app).expect("run_app");
}

fn physical_key_name(pk: PhysicalKey) -> Option<&'static str> {
    let PhysicalKey::Code(code) = pk else {
        return None;
    };
    Some(match code {
        KeyCode::Digit0 => "0",
        KeyCode::Digit1 => "1",
        KeyCode::Digit2 => "2",
        KeyCode::Digit3 => "3",
        KeyCode::Digit4 => "4",
        KeyCode::Digit5 => "5",
        KeyCode::Digit6 => "6",
        KeyCode::Digit7 => "7",
        KeyCode::Digit8 => "8",
        KeyCode::Digit9 => "9",
        KeyCode::KeyA => "a",
        KeyCode::KeyB => "b",
        KeyCode::KeyC => "c",
        KeyCode::KeyD => "d",
        KeyCode::KeyE => "e",
        KeyCode::KeyF => "f",
        KeyCode::KeyG => "g",
        KeyCode::KeyH => "h",
        KeyCode::KeyI => "i",
        KeyCode::KeyJ => "j",
        KeyCode::KeyK => "k",
        KeyCode::KeyL => "l",
        KeyCode::KeyM => "m",
        KeyCode::KeyN => "n",
        KeyCode::KeyO => "o",
        KeyCode::KeyP => "p",
        KeyCode::KeyQ => "q",
        KeyCode::KeyR => "r",
        KeyCode::KeyS => "s",
        KeyCode::KeyT => "t",
        KeyCode::KeyU => "u",
        KeyCode::KeyV => "v",
        KeyCode::KeyW => "w",
        KeyCode::KeyX => "x",
        KeyCode::KeyY => "y",
        KeyCode::KeyZ => "z",
        KeyCode::Space => "space",
        KeyCode::Enter => "enter",
        KeyCode::Escape => "escape",
        KeyCode::Tab => "tab",
        KeyCode::ShiftLeft | KeyCode::ShiftRight => "shift",
        KeyCode::ControlLeft | KeyCode::ControlRight => "ctrl",
        KeyCode::ArrowUp => "up",
        KeyCode::ArrowDown => "down",
        KeyCode::ArrowLeft => "left",
        KeyCode::ArrowRight => "right",
        _ => return None,
    })
}
