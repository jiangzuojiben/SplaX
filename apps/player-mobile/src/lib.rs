//! `splax-player-mobile` — Closed-source Mobile runtime (`Android` Vulkan/Oboe + `iOS` Metal/CoreAudio).
//!
//! Shares 100% of `engine-runtime`, `engine-render`, `engine-audio`, `engine-input` (Touch + Virtual Stick),
//! and native `mlua` (`luau0-src` compiles natively for both Android NDK `c++_shared` and iOS Xcode `c++`).
//! Handles mobile `Event::Suspended` / `Event::Resumed` surface teardown & rebuild via `GpuContext::recreate_surface`.

use engine_core::platform::{PlatformKind, PlatformMetrics, RenderQualityTier, SafeAreaInsets};
use engine_core::time::Instant;
use engine_debug::{LogLevel, init_global_logger};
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

#[cfg(target_os = "android")]
#[link(name = "log")]
unsafe extern "C" {
    fn __android_log_write(
        prio: std::ffi::c_int,
        tag: *const std::ffi::c_char,
        text: *const std::ffi::c_char,
    ) -> std::ffi::c_int;
}

#[cfg(target_os = "android")]
fn android_logcat_sink(level: LogLevel, line: &str) {
    // Android log priority constants from <android/log.h>
    let prio: std::ffi::c_int = match level {
        LogLevel::Trace => 2, // ANDROID_LOG_VERBOSE
        LogLevel::Debug => 3, // ANDROID_LOG_DEBUG
        LogLevel::Info => 4,  // ANDROID_LOG_INFO
        LogLevel::Warn => 5,  // ANDROID_LOG_WARN
        LogLevel::Error => 6, // ANDROID_LOG_ERROR
    };
    let clean = line.replace('\0', " ");
    if let Ok(c_msg) = std::ffi::CString::new(clean) {
        unsafe {
            __android_log_write(prio, c"SplaXMobile".as_ptr(), c_msg.as_ptr());
        }
    }
}

fn init_mobile_logger() {
    init_global_logger(LogLevel::Info, true, LogLevel::Info);
    #[cfg(target_os = "android")]
    {
        engine_debug::global_log_hub().set_console_sink(Some(android_logcat_sink));
    }
}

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
    rendered_frames: u64,
    software_vulkan: bool,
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
            rendered_frames: 0,
            software_vulkan: false,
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
        let submission = gpu.queue.submit(Some(encoder.finish()));
        // A software Vulkan device can take seconds to JIT the first frame.
        // Don't hand the emulator compositor an unsignaled release fence while
        // it is still compiling. Hardware devices keep asynchronous present.
        if self.software_vulkan {
            gpu.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
        }
        frame.present();

        self.rendered_frames = self.rendered_frames.saturating_add(1);
        if self.rendered_frames == 1 || self.rendered_frames == 5 {
            log::info!(
                "SPLAX_MOBILE_FRAME_OK frames={} size={}x{} splats={} fps={:.1}",
                self.rendered_frames,
                cfg.width,
                cfg.height,
                host.pool.splat_count,
                host.fps_smooth
            );
        }
    }
}

impl MobilePlayerApp {
    fn attach_window(&mut self, window: Arc<Window>) {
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

        let adapter_info = gpu.adapter.get_info();
        self.software_vulkan = adapter_info.backend == wgpu::Backend::Vulkan
            && adapter_info.device_type == wgpu::DeviceType::Cpu;
        log::info!(
            "SPLAX_MOBILE_READY platform={:?} backend={:?} size={}x{} splats={} scene={}",
            PlatformKind::current(),
            adapter_info.backend,
            cfg.width,
            cfg.height,
            host.pool.splat_count,
            host.active_world().meta.name
        );

        self.window = Some(window);
        self.gpu = Some(gpu);
        self.surface = Some(surface);
        self.surface_config = Some(cfg);
        self.host = Some(host);
        self.last_frame = Instant::now();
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
        // Let GameActivity finish creating its surface and process initial focus
        // before cold shader compilation can block the Android looper.
        if cfg!(target_os = "android") && self.launch.is_some() && !window.has_focus() {
            self.window = Some(window);
            return;
        }
        self.attach_window(window);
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
            WindowEvent::Focused(true) if self.launch.is_some() => {
                if let Some(window) = self.window.take() {
                    self.attach_window(window);
                }
            }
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

/// Shared mobile event-loop runner called with an already-constructed `EventLoop`
/// (required on Android where `EventLoopBuilderExtAndroid::with_android_app` attaches `AndroidApp`).
pub fn run_mobile_player_with_loop(
    event_loop: EventLoop<()>,
    config: MobileLaunchConfig,
) -> Result<(), String> {
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = MobilePlayerApp::new(config);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Mobile run_app error: {e}"))
}

/// Shared mobile event-loop runner called by iOS `splax_ios_start` or desktop mobile harness.
pub fn run_mobile_player(config: MobileLaunchConfig) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("Mobile EventLoop error: {e}"))?;
    run_mobile_player_with_loop(event_loop, config)
}

/// Native Android `GameActivity` entry point invoked by `android-activity` (`extern "Rust"` ABI).
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub fn android_main(app: winit::platform::android::activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;

    init_mobile_logger();
    log::info!("SplaX Android android_main starting...");

    let pak_bytes = match app
        .asset_manager()
        .open(c"game.splaxpak")
        .and_then(|mut asset| asset.buffer().ok().map(|b| b.to_vec()))
    {
        Some(bytes) if !bytes.is_empty() => bytes,
        _ => {
            log::error!("SPLAX_MOBILE_ERROR missing APK asset: assets/game.splaxpak");
            return;
        }
    };

    let user_data_dir = app
        .internal_data_path()
        .unwrap_or_else(|| std::env::temp_dir().join("SplaXMobile"))
        .join("SplaXUser");

    let cfg = MobileLaunchConfig {
        pak_bytes,
        user_data_dir,
        safe_area: SafeAreaInsets::default(),
        quality_tier: RenderQualityTier::Mobile,
    };

    let event_loop = match EventLoop::builder().with_android_app(app).build() {
        Ok(el) => el,
        Err(e) => {
            log::error!("SPLAX_MOBILE_ERROR Android EventLoop build failed: {e}");
            return;
        }
    };

    if let Err(e) = run_mobile_player_with_loop(event_loop, cfg) {
        log::error!("SPLAX_MOBILE_ERROR Android player failed: {e}");
    }
}

/// C-ABI entry point invoked by the iOS Swift host (`SplaXHostApp.swift`).
#[unsafe(no_mangle)]
pub extern "C" fn splax_ios_start(
    pak_ptr: *const u8,
    pak_len: usize,
    user_dir_utf8: *const std::ffi::c_char,
) -> i32 {
    init_mobile_logger();
    log::info!("SplaX iOS starting with {pak_len} bytes");
    if pak_ptr.is_null() || pak_len == 0 {
        log::error!("SPLAX_MOBILE_ERROR null or empty .splaxpak passed to splax_ios_start");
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
    match run_mobile_player(cfg) {
        Ok(()) => 0,
        Err(err) => {
            log::error!("SPLAX_MOBILE_ERROR iOS player failed: {err}");
            -2
        }
    }
}
