//! `splax-player-mobile` — Closed-source Mobile runtime (`Android` Vulkan/Oboe + `iOS` Metal/CoreAudio).
//!
//! Shares 100% of `engine-runtime`, `engine-render`, `engine-audio`, `engine-input` (Touch + Virtual Stick),
//! and native `mlua` (`luau0-src` compiles natively for both Android NDK `c++_shared` and iOS Xcode `c++`).
//! Handles mobile `Event::Suspended` / `Event::Resumed` surface teardown & rebuild via `GpuContext::recreate_surface`.

use engine_core::platform::{PlatformKind, PlatformMetrics, RenderQualityTier, SafeAreaInsets};
use engine_core::time::Instant;
use engine_gpu::context::GpuContext;
use engine_input::TouchPhase;
use engine_runtime::host::EngineHost;
use engine_vfs::{FsUserStorage, ProjectContext, UserStorage};
use std::path::PathBuf;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// Boot configuration supplied by Android `GameActivity` or iOS SwiftUI Metal host.
#[derive(Clone, Debug)]
pub struct MobileLaunchConfig {
    pub pak_bytes: Vec<u8>,
    pub user_data_dir: PathBuf,
    pub safe_area: SafeAreaInsets,
    pub quality_tier: RenderQualityTier,
}

struct MobilePlayerApp {
    launch: Option<MobileLaunchConfig>,
    window: Option<Arc<Window>>,
    gpu: Option<GpuContext>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    host: Option<EngineHost>,
    last_frame: Instant,
}

impl MobilePlayerApp {
    fn new(launch: MobileLaunchConfig) -> Self {
        Self {
            launch: Some(launch),
            window: None,
            gpu: None,
            surface: None,
            surface_config: None,
            host: None,
            last_frame: Instant::now(),
        }
    }

    fn render_frame(&mut self) {
        let (Some(gpu), Some(surface), Some(cfg), Some(host)) = (
            self.gpu.as_ref(),
            self.surface.as_ref(),
            self.surface_config.as_ref(),
            self.host.as_mut(),
        ) else {
            return;
        };

        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0005, 0.1);
        self.last_frame = now;

        let _ = host.tick_frame(&gpu.device, &gpu.queue, dt, cfg.width, cfg.height);

        let frame = match surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                surface.configure(&gpu.device, cfg);
                return;
            }
            Err(_) => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("splax_mobile_frame_encoder"),
            });
        host.encode_render_to_view(&gpu.device, &gpu.queue, &mut encoder, &view);
        gpu.queue.submit(Some(encoder.finish()));
        frame.present();
    }
}

impl ApplicationHandler for MobilePlayerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes().with_title("SplaX Mobile");
        let Ok(win) = event_loop.create_window(attrs) else {
            log::error!("Mobile create_window failed");
            return;
        };
        let window = Arc::new(win);
        let size = window.inner_size();
        let scale_factor = window.scale_factor() as f32;

        // Rebuilding surface after Android/iOS background resume (preserves ECS & Luau state!)
        if let Some(gpu) = self.gpu.as_ref() {
            match gpu.recreate_surface(window.clone(), size.width, size.height) {
                Ok((surface, cfg)) => {
                    if let Some(host) = self.host.as_mut() {
                        host.resume_audio();
                    }
                    self.surface = Some(surface);
                    self.surface_config = Some(cfg);
                    self.window = Some(window);
                    return;
                }
                Err(e) => {
                    log::error!("Mobile recreate_surface failed: {e}");
                    return;
                }
            }
        }

        // First-time cold boot
        let Some(launch) = self.launch.take() else {
            return;
        };
        let storage: Arc<dyn UserStorage> = Arc::new(FsUserStorage::new(launch.user_data_dir));
        let project = match ProjectContext::from_pak_bytes(launch.pak_bytes, storage) {
            Ok(p) => p,
            Err(e) => {
                log::error!("Mobile .splaxpak boot failed: {e}");
                return;
            }
        };
        let (gpu, surface, cfg) =
            match GpuContext::new_windowed(window.clone(), size.width, size.height) {
                Ok(t) => t,
                Err(e) => {
                    log::error!("Mobile GPU init failed: {e}");
                    return;
                }
            };
        let mut host = EngineHost::new_with_project(
            &gpu.device,
            &gpu.queue,
            cfg.format,
            cfg.width,
            cfg.height,
            project,
            None,
        );
        host.set_platform_metrics(PlatformMetrics {
            platform: PlatformKind::current(),
            quality_tier: launch.quality_tier,
            scale_factor,
            safe_area: launch.safe_area,
            is_touch_primary: true,
            supports_pointer_lock: false,
        });
        host.preview_game_camera = true;
        host.adopt_primary_camera();
        host.enter_play();

        self.window = Some(window);
        self.gpu = Some(gpu);
        self.surface = Some(surface);
        self.surface_config = Some(cfg);
        self.host = Some(host);
        self.last_frame = Instant::now();
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Release native Android ANativeWindow / iOS CAMetalLayer surface cleanly while preserving world state
        self.surface = None;
        self.window = None;
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    if let (Some(gpu), Some(surface), Some(cfg)) = (
                        self.gpu.as_ref(),
                        self.surface.as_ref(),
                        self.surface_config.as_mut(),
                    ) {
                        cfg.width = size.width;
                        cfg.height = size.height;
                        surface.configure(&gpu.device, cfg);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            WindowEvent::Touch(touch) => {
                if let (Some(cfg), Some(host)) = (self.surface_config.as_ref(), self.host.as_mut())
                {
                    let w = cfg.width.max(1) as f32;
                    let h = cfg.height.max(1) as f32;
                    let phase = match touch.phase {
                        winit::event::TouchPhase::Started => TouchPhase::Started,
                        winit::event::TouchPhase::Moved => TouchPhase::Moved,
                        winit::event::TouchPhase::Ended => TouchPhase::Ended,
                        winit::event::TouchPhase::Cancelled => TouchPhase::Cancelled,
                    };
                    host.on_touch(
                        touch.id,
                        phase,
                        (touch.location.x as f32) / w,
                        (touch.location.y as f32) / h,
                    );
                }
            }
            WindowEvent::MouseInput { state, .. } if state == ElementState::Pressed => {
                if let Some(host) = self.host.as_mut() {
                    host.resume_audio();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

/// Shared mobile event-loop runner called by Android `android_main` or iOS `splax_ios_main`.
pub fn run_mobile_player(config: MobileLaunchConfig) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("Mobile EventLoop error: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = MobilePlayerApp::new(config);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Mobile run_app error: {e}"))
}

/// C-ABI entry point invoked by the iOS SwiftUI/UIKit Metal host (`SplaXHostApp.swift`).
#[unsafe(no_mangle)]
pub extern "C" fn splax_ios_start(
    pak_ptr: *const u8,
    pak_len: usize,
    user_dir_utf8: *const std::ffi::c_char,
) -> i32 {
    if pak_ptr.is_null() || pak_len == 0 {
        return -1;
    }
    let pak_bytes = unsafe { std::slice::from_raw_parts(pak_ptr, pak_len) }.to_vec();
    let user_data_dir = if !user_dir_utf8.is_null() {
        unsafe { std::ffi::CStr::from_ptr(user_dir_utf8) }
            .to_string_lossy()
            .into_owned()
            .into()
    } else {
        std::env::temp_dir().join("SplaXMobile")
    };
    let cfg = MobileLaunchConfig {
        pak_bytes,
        user_data_dir,
        safe_area: SafeAreaInsets::default(),
        quality_tier: RenderQualityTier::Mobile,
    };
    if run_mobile_player(cfg).is_ok() { 0 } else { -2 }
}
