#![cfg_attr(
    all(target_os = "windows", not(test), not(debug_assertions)),
    windows_subsystem = "windows"
)]

use engine_gpu::context::GpuContext;
use engine_runtime::host::EngineHost;
use engine_runtime::ipc::IpcServer;
use engine_vfs::ProjectContext;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

#[derive(Debug)]
enum PlayerEvent {
    RpcWakeup,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct PlayerLaunchArgs {
    explicit_project_or_pak: Option<PathBuf>,
    explicit_scene: Option<PathBuf>,
    dev_ipc: bool,
    free_orbit_override: bool,
    attach_console: bool,
    show_help: bool,
    show_version: bool,
}

impl PlayerLaunchArgs {
    fn parse() -> Self {
        let env_console = std::env::var("SPLAX_CONSOLE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Self::parse_from(std::env::args().skip(1), env_console)
    }

    fn parse_from<I, S>(args: I, env_console: bool) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut out = Self {
            attach_console: env_console,
            ..Self::default()
        };
        let args: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--help" | "-h" => out.show_help = true,
                "--version" | "-V" => out.show_version = true,
                "--console" => out.attach_console = true,
                "--project" | "--pak" => {
                    if let Some(v) = args.get(i + 1) {
                        out.explicit_project_or_pak = Some(PathBuf::from(v));
                        i += 1;
                    }
                }
                "--scene" => {
                    if let Some(v) = args.get(i + 1) {
                        out.explicit_scene = Some(PathBuf::from(v));
                        i += 1;
                    }
                }
                "--dev-ipc" => out.dev_ipc = true,
                "--free-orbit" => out.free_orbit_override = true,
                other if !other.starts_with('-') => {
                    let p = PathBuf::from(other);
                    let is_pak = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(|e| e.eq_ignore_ascii_case("splaxpak"))
                        .unwrap_or(false);
                    if is_pak || p.is_dir() {
                        out.explicit_project_or_pak = Some(p);
                    } else {
                        out.explicit_scene = Some(p);
                    }
                }
                _ => {}
            }
            i += 1;
        }
        out
    }
}

fn print_player_usage() {
    println!(
        "SplaX Player v{}\n\
         Usage: splax-player [OPTIONS] [PROJECT_OR_PAK_OR_SCENE]\n\n\
         Options:\n\
         \x20     --project <DIR>   Open the specified project directory\n\
         \x20     --pak <FILE>      Boot from a packed .splaxpak archive\n\
         \x20     --scene <PATH>    Override the startup scene\n\
         \x20     --dev-ipc         Enable localhost JSON-RPC IPC server\n\
         \x20     --free-orbit      Enable free-orbit camera override\n\
         \x20     --console         Attach to parent console on Windows release builds\n\
         \x20 -h, --help            Show this help message and exit\n\
         \x20 -V, --version         Show version and exit",
        env!("CARGO_PKG_VERSION")
    );
}

#[cfg(all(target_os = "windows", not(test), not(debug_assertions)))]
fn attach_parent_console_if_needed() {
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
    const INVALID_HANDLE: isize = -1;

    unsafe extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
        fn GetStdHandle(n_std_handle: u32) -> isize;
    }

    // Preserve redirected pipe/file handles (e.g. CI or `splax-player --help > out.txt`).
    // SAFETY: GetStdHandle and AttachConsole are standard process-level Win32 kernel32 APIs.
    unsafe {
        let out_h = GetStdHandle(STD_OUTPUT_HANDLE);
        let err_h = GetStdHandle(STD_ERROR_HANDLE);
        let has_out = out_h != 0 && out_h != INVALID_HANDLE;
        let has_err = err_h != 0 && err_h != INVALID_HANDLE;
        if !has_out && !has_err {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

#[cfg(not(all(target_os = "windows", not(test), not(debug_assertions))))]
fn attach_parent_console_if_needed() {}

fn install_player_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let msg = format!("[{ts}] splax-player panic: {info}\n");
        log::error!("splax-player panic: {info}");
        let log_dir = ProjectContext::default_user_data_dir("SplaXPlayer").join("logs");
        if std::fs::create_dir_all(&log_dir).is_ok() {
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(log_dir.join("player-panic.log"))
            {
                let _ = f.write_all(msg.as_bytes());
                let _ = f.flush();
            }
        }
        prev(info);
    }));
}

/// Standalone closed-source shipping runtime binary (`splax-player`).
/// Zero `egui`, zero `engine-samples`, zero WAAPI HTTP client (`ureq`).
/// Discovers `game.splaxpak` / `splax.project.ron`, respects `WindowConfig` and `ShippingConfig`,
/// defaults to game `CameraComp`, and enters Play mode immediately.
struct PlayerState {
    // Drop dependents before `window` and `gpu`.
    ipc: Option<IpcServer>,
    host: EngineHost,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    window: Arc<Window>,
    gpu: GpuContext,
    last_ipc_scene_name: String,
    free_orbit_camera: bool,
    cursor_locked: bool,
    window_focused: bool,
    swallow_capture_release: Option<MouseButton>,
    needs_silent_cursor_resync: bool,

    lmb: bool,
    rmb: bool,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
}

impl PlayerState {
    fn new(
        window: Arc<Window>,
        project: ProjectContext,
        args: &PlayerLaunchArgs,
        proxy: EventLoopProxy<PlayerEvent>,
    ) -> Self {
        let size = window.inner_size();
        let (gpu, surface, surface_config) =
            GpuContext::new_windowed(window.clone(), size.width, size.height)
                .expect("windowed GPU init");

        let free_orbit_camera =
            args.free_orbit_override || project.manifest.shipping.free_orbit_camera;
        let ipc_enabled = args.dev_ipc || project.manifest.shipping.ipc_enabled;

        let mut host = EngineHost::new_with_project(
            &gpu.device,
            &gpu.queue,
            surface_config.format,
            surface_config.width,
            surface_config.height,
            project,
            args.explicit_scene.as_deref(),
        );
        host.enable_project_log_file("player");
        host.preview_game_camera = !free_orbit_camera;
        host.adopt_primary_camera();
        host.enter_play();

        let ipc = if ipc_enabled {
            let wake = Arc::new(move || {
                let _ = proxy.send_event(PlayerEvent::RpcWakeup);
            });
            IpcServer::start("player", &host.state.world.meta.name, wake, true)
                .ok()
                .map(|mut s| {
                    s.set_project_root(
                        host.project
                            .vfs
                            .project_root()
                            .map(|p| p.display().to_string()),
                    );
                    s
                })
        } else {
            None
        };

        let last_ipc_scene_name = host.state.world.meta.name.clone();
        Self {
            ipc,
            host,
            surface,
            surface_config,
            window,
            gpu,
            last_ipc_scene_name,
            free_orbit_camera,
            cursor_locked: false,
            window_focused: true,
            swallow_capture_release: None,
            needs_silent_cursor_resync: false,
            lmb: false,
            rmb: false,
            last_cursor: None,
            last_frame: Instant::now(),
        }
    }

    fn sync_cursor_lock(&mut self, want_locked: bool) {
        if want_locked == self.cursor_locked {
            self.host.input.cursor_locked = self.cursor_locked;
            if self.cursor_locked {
                self.host.input.set_mouse_pos_silent(
                    self.surface_config.width as f32 * 0.5,
                    self.surface_config.height as f32 * 0.5,
                );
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
                self.host.input.set_mouse_pos_silent(
                    self.surface_config.width as f32 * 0.5,
                    self.surface_config.height as f32 * 0.5,
                );
            } else {
                // Both Locked & Confined failed: keep cursor visible and effective state false!
                let _ = self.window.set_cursor_grab(CursorGrabMode::None);
                self.window.set_cursor_visible(true);
                self.cursor_locked = false;
                self.host.input.cursor_locked = false;
            }
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            self.window.set_cursor_visible(true);
            self.cursor_locked = false;
            self.host.input.cursor_locked = false;
            self.needs_silent_cursor_resync = true;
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

        // Sync effective OS cursor lock from logic-layer request BEFORE and AFTER tick_frame.
        let want_pre = !self.free_orbit_camera
            && self.window_focused
            && self.host.input.cursor_lock_requested;
        self.sync_cursor_lock(want_pre);

        let _ = self.host.tick_frame(
            &self.gpu.device,
            &self.gpu.queue,
            dt,
            self.surface_config.width,
            self.surface_config.height,
        );

        let want_post = !self.free_orbit_camera
            && self.window_focused
            && self.host.input.cursor_lock_requested;
        self.sync_cursor_lock(want_post);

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
        self.host
            .post_render_capture(&self.gpu.device, &self.gpu.queue);
        output.present();
    }
}

struct PlayerApp {
    args: PlayerLaunchArgs,
    project: Option<ProjectContext>,
    proxy: EventLoopProxy<PlayerEvent>,
    state: Option<PlayerState>,
}

impl ApplicationHandler<PlayerEvent> for PlayerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let project = self.project.take().unwrap_or_else(|| {
            ProjectContext::discover(
                self.args
                    .explicit_project_or_pak
                    .as_deref()
                    .or(self.args.explicit_scene.as_deref()),
            )
            .unwrap_or_else(|e| {
                log::warn!("Project discovery fallback: {e}");
                ProjectContext::open_dir(std::path::Path::new(".")).expect("cwd project")
            })
        });
        let win_cfg = &project.manifest.window;
        let mut attrs = Window::default_attributes()
            .with_title(if win_cfg.title.trim().is_empty() {
                "SplaX Player".to_string()
            } else {
                win_cfg.title.clone()
            })
            .with_inner_size(PhysicalSize::new(
                win_cfg.width.max(320),
                win_cfg.height.max(240),
            ))
            .with_resizable(win_cfg.resizable);
        if win_cfg.fullscreen {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }
        let window = Arc::new(event_loop.create_window(attrs).expect("create_window"));
        self.state = Some(PlayerState::new(
            window,
            project,
            &self.args,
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
            WindowEvent::CloseRequested => {
                st.sync_cursor_lock(false);
                event_loop.exit();
            }
            WindowEvent::Resized(sz) if sz.width > 0 && sz.height > 0 => {
                st.surface_config.width = sz.width;
                st.surface_config.height = sz.height;
                st.surface.configure(&st.gpu.device, &st.surface_config);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let p = state == ElementState::Pressed;
                // Paired swallow of release belonging to a consumed cursor-capture click!
                if !p && st.swallow_capture_release == Some(button) {
                    st.swallow_capture_release = None;
                    return;
                }
                if p
                    && !st.free_orbit_camera
                    && st.window_focused
                    && !st.cursor_locked
                    && st.host.input.cursor_relock_on_next_click
                {
                    st.host.input.cursor_relock_on_next_click = false;
                    st.swallow_capture_release = Some(button);
                    st.sync_cursor_lock(true);
                    if st.cursor_locked {
                        st.host.input.cursor_lock_requested = true;
                    }
                    st.host.input.record_cursor_capture_click();
                    return;
                }
                match button {
                    MouseButton::Left => {
                        st.lmb = p;
                        if p {
                            st.host.input.press_key("mouse_left");
                        } else {
                            st.host.input.release_key("mouse_left");
                        }
                    }
                    MouseButton::Right => {
                        st.rmb = p;
                        if p {
                            st.host.input.press_key("mouse_right");
                        } else {
                            st.host.input.release_key("mouse_right");
                        }
                    }
                    MouseButton::Middle => {
                        if p {
                            st.host.input.press_key("mouse_middle");
                        } else {
                            st.host.input.release_key("mouse_middle");
                        }
                    }
                    MouseButton::Back => {
                        st.host.enhanced_input.raw.set_mouse_button(3, p);
                    }
                    MouseButton::Forward => {
                        st.host.enhanced_input.raw.set_mouse_button(4, p);
                    }
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                // Only accumulate cursor-position deltas when unlocked; locked mode uses raw
                // `DeviceEvent::MouseMotion`, and the first absolute coordinate after unlock resets baseline silently.
                if !st.cursor_locked {
                    if st.needs_silent_cursor_resync {
                        st.needs_silent_cursor_resync = false;
                        st.host
                            .input
                            .set_mouse_pos_silent(position.x as f32, position.y as f32);
                    } else {
                        st.host
                            .input
                            .set_mouse_pos(position.x as f32, position.y as f32);
                    }
                }
                if st.free_orbit_camera {
                    if let Some((lx, ly)) = st.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        if st.lmb {
                            st.host.state.camera.orbit(dx, dy);
                        } else if st.rmb {
                            st.host.state.camera.pan(
                                dx,
                                dy,
                                st.surface_config.height.max(1) as f32,
                            );
                        }
                    }
                }
                st.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let s = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.02,
                };
                st.host.input.add_mouse_wheel(s);
                if st.free_orbit_camera {
                    st.host.state.camera.zoom(s);
                }
            }
            WindowEvent::Focused(focused) => {
                st.window_focused = focused;
                if !focused {
                    st.lmb = false;
                    st.rmb = false;
                    st.swallow_capture_release = None;
                    st.sync_cursor_lock(false);
                    st.host.input.clear_transient_input();
                    st.host.input.cursor_relock_on_next_click = false;
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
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

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if let Some(st) = self.state.as_mut() {
                if st.cursor_locked {
                    st.host.input.add_mouse_delta(dx as f32, dy as f32);
                }
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref st) = self.state {
            st.window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.state = None;
    }
}

fn main() {
    let args = PlayerLaunchArgs::parse();
    if args.show_help || args.show_version || args.attach_console {
        attach_parent_console_if_needed();
    }
    if args.show_help {
        print_player_usage();
        return;
    }
    if args.show_version {
        println!("splax-player {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    let _ = engine_debug::init_global_logger(
        engine_debug::LogLevel::Info,
        true,
        engine_debug::LogLevel::Info,
    );
    install_player_panic_hook();

    let project = ProjectContext::discover(
        args.explicit_project_or_pak
            .as_deref()
            .or(args.explicit_scene.as_deref()),
    )
    .ok();
    let event_loop = EventLoop::<PlayerEvent>::with_user_event()
        .build()
        .expect("EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let proxy = event_loop.create_proxy();
    let mut app = PlayerApp {
        args,
        project,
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
        KeyCode::Backspace => "backspace",
        KeyCode::ShiftLeft => "shift",
        KeyCode::ShiftRight => "shiftright",
        KeyCode::ControlLeft => "ctrl",
        KeyCode::ControlRight => "ctrlright",
        KeyCode::AltLeft => "alt",
        KeyCode::AltRight => "altright",
        KeyCode::F1 => "f1",
        KeyCode::F2 => "f2",
        KeyCode::F3 => "f3",
        KeyCode::F4 => "f4",
        KeyCode::F5 => "f5",
        KeyCode::F6 => "f6",
        KeyCode::F7 => "f7",
        KeyCode::F8 => "f8",
        KeyCode::F9 => "f9",
        KeyCode::F10 => "f10",
        KeyCode::F11 => "f11",
        KeyCode::F12 => "f12",
        KeyCode::ArrowUp => "up",
        KeyCode::ArrowDown => "down",
        KeyCode::ArrowLeft => "left",
        KeyCode::ArrowRight => "right",
        KeyCode::Home => "home",
        KeyCode::End => "end",
        KeyCode::PageUp => "pageup",
        KeyCode::PageDown => "pagedown",
        KeyCode::Insert => "insert",
        KeyCode::Delete => "delete",
        KeyCode::Minus => "minus",
        KeyCode::Equal => "equal",
        KeyCode::BracketLeft => "bracketleft",
        KeyCode::BracketRight => "bracketright",
        KeyCode::Semicolon => "semicolon",
        KeyCode::Quote => "quote",
        KeyCode::Backquote => "backquote",
        KeyCode::Comma => "comma",
        KeyCode::Period => "period",
        KeyCode::Slash => "slash",
        KeyCode::Numpad0 => "num0",
        KeyCode::Numpad1 => "num1",
        KeyCode::Numpad2 => "num2",
        KeyCode::Numpad3 => "num3",
        KeyCode::Numpad4 => "num4",
        KeyCode::Numpad5 => "num5",
        KeyCode::Numpad6 => "num6",
        KeyCode::Numpad7 => "num7",
        KeyCode::Numpad8 => "num8",
        KeyCode::Numpad9 => "num9",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn player_launch_args_parse_flags_and_help() {
        let a = PlayerLaunchArgs::parse_from(
            ["--pak", "game.splaxpak", "--dev-ipc", "--free-orbit", "--console"],
            false,
        );
        assert_eq!(a.explicit_project_or_pak, Some(PathBuf::from("game.splaxpak")));
        assert!(a.dev_ipc);
        assert!(a.free_orbit_override);
        assert!(a.attach_console);
        assert!(!a.show_help);

        let b = PlayerLaunchArgs::parse_from(["--scene", "scenes/test.ron", "-h"], true);
        assert_eq!(b.explicit_scene, Some(PathBuf::from("scenes/test.ron")));
        assert!(b.attach_console);
        assert!(b.show_help);

        let c = PlayerLaunchArgs::parse_from(["--version"], false);
        assert!(c.show_version);
    }
}
