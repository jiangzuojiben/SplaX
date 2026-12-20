//! Ultra-minimalist borderless startup Splash Screen for SplaX Studio.
//!
//! Showcases a real SplaX GPU pixel-art render of the iconic `Floating Pixel Island` scene
//! with zero borders and zero marketing clutter — displaying only the engine name, version,
//! active loading step, and a hairline bottom progress bar.

use egui::{Color32, Mesh, Rect, pos2, vec2};
use engine_editor::i18n::t;
use engine_gpu::context::GpuContext;
use std::sync::Arc;
use std::time::Instant;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowLevel};

/// Logical dimensions of the frameless splash window (clean 12:7 aspect matching the rendered key art).
pub const SPLASH_WIDTH: f64 = 720.0;
pub const SPLASH_HEIGHT: f64 = 420.0;

const SPLASH_ART_BYTES: &[u8] = include_bytes!("../assets/splash_art.jpg");
const APP_ICON_BYTES: &[u8] = include_bytes!("../assets/app_icon.png");

/// Decode the embedded splash artwork into `(width, height, rgba8)` bytes.
pub fn decode_splash_art_rgba() -> Option<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory(SPLASH_ART_BYTES).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    Some((w, h, img.into_raw()))
}

/// Decode the embedded Studio app icon into `(width, height, rgba8)` bytes.
pub fn decode_app_icon_rgba() -> Option<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory(APP_ICON_BYTES).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    Some((w, h, img.into_raw()))
}

/// Decode the embedded rounded `Floating Pixel Island` icon for taskbar & titlebar.
pub fn load_studio_window_icon() -> Option<winit::window::Icon> {
    let (w, h, rgba) = decode_app_icon_rgba()?;
    winit::window::Icon::from_rgba(rgba, w, h).ok()
}

/// Ordered real startup stages displayed during SplaX Studio initialization.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SplashStage {
    GpuAndWindow,
    ProjectAndVfs,
    RendererAndScene,
    ScriptsAndIpc,
    WorkspaceAndUi,
    Ready,
}

impl SplashStage {
    #[cfg(test)]
    pub const ALL: [SplashStage; 6] = [
        Self::GpuAndWindow,
        Self::ProjectAndVfs,
        Self::RendererAndScene,
        Self::ScriptsAndIpc,
        Self::WorkspaceAndUi,
        Self::Ready,
    ];

    pub fn target_progress(self) -> f32 {
        match self {
            Self::GpuAndWindow => 0.16,
            Self::ProjectAndVfs => 0.34,
            Self::RendererAndScene => 0.64,
            Self::ScriptsAndIpc => 0.82,
            Self::WorkspaceAndUi => 0.95,
            Self::Ready => 1.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::GpuAndWindow => t("studio.splash.gpu_and_window") /* Initializing WebGPU... */,
            Self::ProjectAndVfs => t("studio.splash.project_and_vfs") /* Loading project & VFS... */,
            Self::RendererAndScene => t("studio.splash.renderer_and_scene") /* Compiling pipelines & scene... */,
            Self::ScriptsAndIpc => t("studio.splash.scripts_and_ipc") /* Loading Luau VM & IPC... */,
            Self::WorkspaceAndUi => t("studio.splash.workspace_and_ui") /* Preparing workspace... */,
            Self::Ready => t("studio.splash.ready") /* Ready */,
        }
    }
}

/// Compute a centered physical window position on the primary monitor for a logical window size.
pub fn centered_window_position(
    event_loop: &ActiveEventLoop,
    logical_w: f64,
    logical_h: f64,
) -> Option<PhysicalPosition<i32>> {
    let monitor = event_loop
        .primary_monitor()
        .or_else(|| event_loop.available_monitors().next())?;
    let scale = monitor.scale_factor();
    let mon_pos = monitor.position();
    let mon_sz = monitor.size();
    let win_w = (logical_w * scale).round() as i32;
    let win_h = (logical_h * scale).round() as i32;
    let x = mon_pos.x + ((mon_sz.width as i32 - win_w) / 2).max(0);
    let y = mon_pos.y + ((mon_sz.height as i32 - win_h) / 2).max(0);
    Some(PhysicalPosition::new(x, y))
}

/// Create the borderless centered splash window **hidden** initially so Windows never paints
/// a blank white client background before the first wgpu splash frame has been presented.
pub fn create_splash_window(event_loop: &ActiveEventLoop) -> Arc<Window> {
    let mut attrs = Window::default_attributes()
        .with_title("SplaX Studio")
        .with_inner_size(LogicalSize::new(SPLASH_WIDTH, SPLASH_HEIGHT))
        .with_decorations(false)
        .with_resizable(false)
        .with_window_level(WindowLevel::AlwaysOnTop)
        .with_window_icon(load_studio_window_icon())
        .with_visible(false);
    if let Some(pos) = centered_window_position(event_loop, SPLASH_WIDTH, SPLASH_HEIGHT) {
        attrs = attrs.with_position(pos);
    }
    Arc::new(event_loop.create_window(attrs).expect("create splash window"))
}

/// Self-contained egui + wgpu renderer for the floating borderless splash screen window.
///
/// Field declaration order guarantees GPU resources (`egui_renderer`, `surface`) drop before `window`.
pub struct SplashRenderer {
    egui_renderer: egui_wgpu::Renderer,
    egui_state: egui_winit::State,
    egui_ctx: egui::Context,
    art_texture: Option<egui::TextureHandle>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    pub window: Arc<Window>,
    started_at: Instant,
    last_frame: Instant,
    displayed_progress: f32,
}

impl SplashRenderer {
    pub fn new(
        window: Arc<Window>,
        gpu: &GpuContext,
        surface: wgpu::Surface<'static>,
        surface_config: wgpu::SurfaceConfiguration,
    ) -> Self {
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
        let egui_renderer =
            egui_wgpu::Renderer::new(&gpu.device, surface_config.format, None, 1, false);

        let art_texture = load_embedded_splash_art(&egui_ctx);

        let now = Instant::now();
        Self {
            egui_renderer,
            egui_state,
            egui_ctx,
            art_texture,
            surface,
            surface_config,
            window,
            started_at: now,
            last_frame: now,
            displayed_progress: 0.06,
        }
    }

    pub fn resize(&mut self, gpu: &GpuContext, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.surface_config.width = new_size.width;
        self.surface_config.height = new_size.height;
        self.surface.configure(&gpu.device, &self.surface_config);
    }

    /// Returns `true` if the user requested closing/cancelling the splash screen.
    pub fn handle_event(&mut self, gpu: &GpuContext, event: &WindowEvent) -> bool {
        let _ = self.egui_state.on_window_event(&self.window, event);
        match event {
            WindowEvent::CloseRequested => return true,
            WindowEvent::Resized(sz) => self.resize(gpu, *sz),
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                let _ = self.window.drag_window();
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        physical_key: PhysicalKey::Code(KeyCode::Escape),
                        ..
                    },
                ..
            } => return true,
            _ => {}
        }
        false
    }

    pub fn displayed_progress(&self) -> f32 {
        self.displayed_progress
    }

    pub fn elapsed_secs(&self) -> f32 {
        self.started_at.elapsed().as_secs_f32()
    }

    /// Render one minimalist borderless splash frame showing `stage` & `detail_override`.
    pub fn render_frame(
        &mut self,
        gpu: &GpuContext,
        stage: SplashStage,
        detail_override: Option<&str>,
    ) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.001, 0.1);
        self.last_frame = now;

        let target = stage.target_progress();
        if target > self.displayed_progress {
            let speed = if stage == SplashStage::Ready { 9.0 } else { 3.5 };
            let step = ((target - self.displayed_progress) * (1.0 - (-dt * speed).exp()))
                .max(dt * 0.65);
            self.displayed_progress = (self.displayed_progress + step).min(target);
        }

        let output = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&gpu.device, &self.surface_config);
                return;
            }
            Err(_) => return,
        };
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let status_text = detail_override.unwrap_or_else(|| stage.label());
        let progress = self.displayed_progress;
        let art_tex = self.art_texture.clone();

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            draw_minimal_splash_ui(ctx, art_tex.as_ref(), progress, status_text);
        });
        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);

        let tris = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&gpu.device, &gpu.queue, *id, delta);
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("studio_splash_encoder"),
            });
        self.egui_renderer.update_buffers(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &tris,
            &screen_desc,
        );
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("studio_splash_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.016,
                            g: 0.094,
                            b: 0.227,
                            a: 1.0,
                        }),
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

        gpu.queue.submit(Some(encoder.finish()));
        output.present();
    }
}

fn load_embedded_splash_art(ctx: &egui::Context) -> Option<egui::TextureHandle> {
    let (w, h, rgba) = decode_splash_art_rgba()?;
    let color_image =
        egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
    Some(ctx.load_texture(
        "splax_splash_floating_island",
        color_image,
        egui::TextureOptions::LINEAR,
    ))
}

fn paint_h_gradient(painter: &egui::Painter, rect: Rect, left: Color32, right: Color32) {
    let mut mesh = Mesh::default();
    let base = mesh.vertices.len() as u32;
    mesh.colored_vertex(rect.left_top(), left);
    mesh.colored_vertex(rect.right_top(), right);
    mesh.colored_vertex(rect.right_bottom(), right);
    mesh.colored_vertex(rect.left_bottom(), left);
    mesh.add_triangle(base, base + 1, base + 2);
    mesh.add_triangle(base, base + 2, base + 3);
    painter.add(egui::Shape::mesh(mesh));
}

fn draw_minimal_splash_ui(
    ctx: &egui::Context,
    art_texture: Option<&egui::TextureHandle>,
    progress: f32,
    status_text: &str,
) {
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::from_rgb(4, 24, 58)))
        .show(ctx, |ui| {
            let rect = ui.max_rect();
            let painter = ui.painter_at(rect);

            // 1. Full-bleed Floating Island scene render (zero borders)
            if let Some(tex) = art_texture {
                let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
                painter.image(tex.id(), rect, uv, Color32::WHITE);
            }

            // 2. Minimalist brand & version (left quiet space — no boxes, no borders, no fluff)
            let left_x = rect.left() + 46.0;
            let title_y = rect.center().y - 44.0;
            painter.text(
                pos2(left_x, title_y),
                egui::Align2::LEFT_TOP,
                "SplaX",
                egui::FontId::proportional(40.0),
                Color32::WHITE,
            );
            painter.text(
                pos2(left_x + 2.0, title_y + 46.0),
                egui::Align2::LEFT_TOP,
                format!("v{}", env!("CARGO_PKG_VERSION")),
                egui::FontId::monospace(13.0),
                Color32::from_rgba_unmultiplied(150, 212, 248, 215),
            );

            // 3. Minimalist active loading item label + flush bottom-edge hairline progress bar
            painter.text(
                pos2(left_x, rect.bottom() - 22.0),
                egui::Align2::LEFT_BOTTOM,
                status_text,
                egui::FontId::proportional(11.5),
                Color32::from_rgba_unmultiplied(198, 216, 238, 220),
            );

            let bar_h = 3.0;
            let track_rect = Rect::from_min_max(
                pos2(rect.left(), rect.bottom() - bar_h),
                rect.right_bottom(),
            );
            painter.rect_filled(
                track_rect,
                0.0,
                Color32::from_rgba_unmultiplied(255, 255, 255, 24),
            );
            let fill_w = (rect.width() * progress.clamp(0.02, 1.0)).max(6.0);
            let fill_rect = Rect::from_min_size(track_rect.min, vec2(fill_w, bar_h));
            paint_h_gradient(
                &painter,
                fill_rect,
                Color32::from_rgb(56, 206, 245),
                Color32::from_rgb(138, 228, 255),
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splash_stage_progress_is_strictly_monotonic_and_bounded() {
        let mut prev = 0.0_f32;
        for stage in SplashStage::ALL {
            let p = stage.target_progress();
            assert!(p > prev && p <= 1.0, "stage {stage:?} progress {p} not monotonic");
            assert!(!stage.label().trim().is_empty());
            prev = p;
        }
        assert!((prev - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn embedded_splash_art_and_app_icon_decode_cleanly() {
        let (sw, sh, srgba) = decode_splash_art_rgba().expect("splash_art.jpg must decode");
        assert_eq!((sw, sh), (1440, 840));
        assert_eq!(srgba.len(), (sw * sh * 4) as usize);

        let (iw, ih, irgba) = decode_app_icon_rgba().expect("app_icon.png must decode");
        assert_eq!((iw, ih), (256, 256));
        assert_eq!(irgba.len(), (iw * ih * 4) as usize);

        assert!(load_studio_window_icon().is_some());
    }
}
