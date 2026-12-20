//! Unity Scene View style viewport free-fly camera preview
//! (`Shift + WASD/QE`, `Shift + Scroll` speed curve, `Shift + RMB` / `RMB + WASD` FPS look).
//!
//! Pure editor-side kinematics over `OrbitCamera`'s public fields — zero intrusion into `engine-core`.

use crate::icons::{self, IconKind};
use crate::i18n::{t, tf};
use crate::theme;
use egui::{Color32, CornerRadius, Rect, Stroke, Ui, Vec2, pos2, vec2};
use engine_core::camera::OrbitCamera;
use engine_core::time::Instant;
use glam::Vec3;
use std::time::Duration;

pub const FLY_SPEED_MIN: f32 = 0.25;
pub const FLY_SPEED_MAX: f32 = 120.0;
pub const FLY_SPEED_DEFAULT: f32 = 6.0;

/// Rotate camera in place around its current eye position (first-person look).
#[inline]
pub fn camera_fps_look(camera: &mut OrbitCamera, dx: f32, dy: f32) {
    let eye = camera.eye_position();
    camera.yaw -= dx * 0.0055;
    camera.pitch = (camera.pitch + dy * 0.0055).clamp(-1.50, 1.50);
    let (forward, _, _) = camera.basis();
    camera.target = eye + forward * camera.distance;
}

/// Translate camera eye and orbit target together in world space.
#[inline]
pub fn camera_fly_translate(camera: &mut OrbitCamera, delta: Vec3) {
    camera.target += delta;
}

/// Persistent state for Unity-style free-fly viewport preview (`Shift + WASD/QE`,
/// mouse wheel speed adjustment, and `Shift + RMB` / `RMB + WASD` FPS free-look).
#[derive(Clone, Debug)]
pub struct FlyCameraState {
    /// Base flythrough move speed in meters per second.
    pub speed: f32,
    /// Current smoothed world-space velocity (m/s).
    pub velocity: Vec3,
    /// True while movement keys (`WASD/QE`) are actively driving flythrough.
    pub flying_active: bool,
    /// True while an RMB drag has engaged Unity FPS free-look mode.
    pub rmb_fps_look_active: bool,
    last_step: Option<Instant>,
    hud_visible_until: Option<Instant>,
}

impl Default for FlyCameraState {
    fn default() -> Self {
        Self {
            speed: FLY_SPEED_DEFAULT,
            velocity: Vec3::ZERO,
            flying_active: false,
            rmb_fps_look_active: false,
            last_step: None,
            hud_visible_until: None,
        }
    }
}

impl FlyCameraState {
    pub fn reset_motion(&mut self) {
        self.velocity = Vec3::ZERO;
        self.flying_active = false;
        self.rmb_fps_look_active = false;
        self.last_step = None;
    }

    pub fn is_active(&self) -> bool {
        self.flying_active || self.rmb_fps_look_active
    }

    /// Logarithmic mouse-wheel speed adjustment matching Unity Scene View's Camera Speed curve.
    pub fn adjust_speed_by_scroll(&mut self, scroll_delta_y: f32) {
        if scroll_delta_y.abs() <= 1e-4 {
            return;
        }
        let steps = (scroll_delta_y / 32.0).clamp(-4.0, 4.0);
        let factor = 1.24_f32.powf(steps);
        self.speed = (self.speed * factor).clamp(FLY_SPEED_MIN, FLY_SPEED_MAX);
        self.hud_visible_until = Some(Instant::now() + Duration::from_millis(1600));
    }

    /// Normalized `[0, 1]` logarithmic speed gauge value for the HUD progress bar.
    pub fn speed_log_fraction(&self) -> f32 {
        let min_l = FLY_SPEED_MIN.ln();
        let max_l = FLY_SPEED_MAX.ln();
        ((self.speed.clamp(FLY_SPEED_MIN, FLY_SPEED_MAX).ln() - min_l) / (max_l - min_l))
            .clamp(0.0, 1.0)
    }

    /// Integrate smooth Unity-style flythrough acceleration & exponential damping onto `camera`.
    /// `move_local`: `x = +Right/-Left (D/A)`, `y = +WorldUp/-WorldDown (E/Q)`, `z = +Forward/-Back (W/S)`.
    /// Returns `true` if the camera moved this step (caller should request a repaint).
    pub fn step_kinematics(&mut self, camera: &mut OrbitCamera, move_local: Vec3, dt: f32) -> bool {
        let dt = dt.clamp(0.001, 0.05);
        let (forward, right, _) = camera.basis();
        let raw_dir = right * move_local.x + Vec3::Y * move_local.y + forward * move_local.z;
        let has_input = raw_dir.length_squared() > 1e-6;
        let target_vel = if has_input {
            raw_dir.normalize() * self.speed
        } else {
            Vec3::ZERO
        };

        let rate = if has_input { 16.0_f32 } else { 15.0_f32 };
        let alpha = 1.0 - (-dt * rate).exp();
        self.velocity = self.velocity.lerp(target_vel, alpha);

        if self.velocity.length_squared() > 1e-5 {
            camera_fly_translate(camera, self.velocity * dt);
            true
        } else {
            self.velocity = Vec3::ZERO;
            false
        }
    }
}

/// Output flags indicating which viewport pointer/scroll inputs were consumed by flythrough mode.
#[derive(Copy, Clone, Debug, Default)]
pub struct FlyCameraInteraction {
    pub consumed_rmb_look: bool,
    pub consumed_scroll: bool,
    pub active_fly: bool,
}

fn format_fly_speed(speed: f32) -> String {
    if speed < 1.0 {
        format!("{speed:.2}")
    } else if speed < 10.0 {
        format!("{speed:.1}")
    } else {
        format!("{speed:.0}")
    }
}

/// Process Unity-style viewport flythrough input (`Shift + WASD/QE`, `Shift + Scroll` speed,
/// `Shift + RMB` / `RMB + WASD` FPS free-look) and draw the translucent speed HUD pill.
pub fn interact_and_draw_fly_camera(
    ui: &mut Ui,
    viewport_rect: Rect,
    resp: &egui::Response,
    camera: &mut OrbitCamera,
    fly: &mut FlyCameraState,
    enabled: bool,
) -> FlyCameraInteraction {
    let mut out = FlyCameraInteraction::default();
    if !enabled || ui.ctx().wants_keyboard_input() {
        fly.reset_motion();
        return out;
    }

    let now = Instant::now();
    let dt = fly
        .last_step
        .map(|prev| prev.elapsed().as_secs_f32())
        .unwrap_or(1.0 / 60.0)
        .clamp(0.001, 0.05);
    fly.last_step = Some(now);

    let (shift, ctrl, alt, rmb_down, w, s, a, d, q, e, scroll_y) = ui.input(|i| {
        (
            i.modifiers.shift,
            i.modifiers.ctrl || i.modifiers.command,
            i.modifiers.alt,
            i.pointer.secondary_down(),
            i.key_down(egui::Key::W),
            i.key_down(egui::Key::S),
            i.key_down(egui::Key::A),
            i.key_down(egui::Key::D),
            i.key_down(egui::Key::Q),
            i.key_down(egui::Key::E),
            i.raw_scroll_delta.y,
        )
    });

    if !rmb_down {
        fly.rmb_fps_look_active = false;
    }

    let any_move_key = w || s || a || d || q || e;
    let viewport_hovered = resp.hovered() || ui.rect_contains_pointer(viewport_rect);
    let rmb_dragged = resp.dragged_by(egui::PointerButton::Secondary);

    // Primary trigger: hold Shift over the viewport (or while already flying / RMB-dragging)
    let shift_mode =
        shift && !ctrl && !alt && (viewport_hovered || fly.flying_active || rmb_dragged);
    // Secondary classic Unity trigger: hold RMB + press WASD/QE (or continue RMB look once engaged)
    let rmb_fly_mode = rmb_down
        && !ctrl
        && !alt
        && (rmb_dragged || viewport_hovered)
        && (any_move_key || fly.rmb_fps_look_active || shift);

    if rmb_fly_mode {
        fly.rmb_fps_look_active = true;
    }

    // 1. FPS Free-Look around camera eye when dragging RMB during Shift or Unity RMB fly mode
    if (shift_mode || fly.rmb_fps_look_active) && rmb_dragged {
        let delta = resp.drag_delta();
        if delta.length_sq() > 1e-6 {
            camera_fps_look(camera, delta.x, delta.y);
            ui.ctx().request_repaint();
        }
        fly.hud_visible_until = Some(now + Duration::from_millis(1400));
        out.consumed_rmb_look = true;
    }

    // 2. Mouse Scroll Wheel adjusts fly speed (and suppresses standard orbit zoom)
    if (shift_mode || fly.rmb_fps_look_active) && viewport_hovered {
        if scroll_y.abs() > 0.01 {
            fly.adjust_speed_by_scroll(scroll_y);
            ui.ctx().request_repaint();
        }
        out.consumed_scroll = true;
    }

    // 3. WASD / Q E smooth free-fly movement
    let move_local = if (shift_mode || rmb_fly_mode) && any_move_key {
        fly.flying_active = true;
        fly.hud_visible_until = Some(now + Duration::from_millis(1400));
        Vec3::new(
            (d as i32 - a as i32) as f32,
            (e as i32 - q as i32) as f32,
            (w as i32 - s as i32) as f32,
        )
    } else {
        fly.flying_active = false;
        Vec3::ZERO
    };

    let moved = fly.step_kinematics(camera, move_local, dt);
    if moved || fly.flying_active {
        ui.ctx().request_repaint();
    }
    out.active_fly = fly.flying_active || out.consumed_rmb_look;

    // 4. Translucent Unity-style Speed & Controls HUD Pill (bottom-center of viewport)
    let hud_alpha = if fly.flying_active || out.consumed_rmb_look {
        1.0_f32
    } else if let Some(until) = fly.hud_visible_until {
        if now < until {
            let rem = until.saturating_duration_since(now).as_secs_f32();
            ui.ctx().request_repaint();
            (rem / 0.35).clamp(0.0, 1.0)
        } else {
            fly.hud_visible_until = None;
            0.0
        }
    } else {
        0.0
    };

    if hud_alpha > 0.01 && viewport_rect.width() >= 220.0 && viewport_rect.height() >= 120.0 {
        let speed_str = format_fly_speed(fly.speed);
        let speed_label = tf("fly_cam.hud_speed", &[("speed", &speed_str)]) /* Fly Preview · {speed} m/s */;
        let hints_label = t("fly_cam.hud_hints") /* WASD Move · Q/E Up/Down · Wheel Speed · RMB Look */;
        let frac = fly.speed_log_fraction();

        let painter = ui.painter().with_clip_rect(viewport_rect);
        let font_title = egui::FontId::proportional(11.5);
        let font_hint = egui::FontId::proportional(10.0);
        let title_col = Color32::WHITE.gamma_multiply(hud_alpha);
        let hint_col = theme::TEXT_SECONDARY.gamma_multiply(hud_alpha);
        let title_galley = painter.layout_no_wrap(speed_label, font_title, title_col);
        let hint_galley = painter.layout_no_wrap(hints_label.to_string(), font_hint, hint_col);

        let bar_w = 64.0_f32;
        let row1_w = 14.0 + 6.0 + title_galley.size().x + 10.0 + bar_w;
        let content_w = row1_w.max(hint_galley.size().x);
        let pill_w = (content_w + 22.0).min(viewport_rect.width() - 24.0);
        let pill_h = 38.0_f32;
        let pill_rect = Rect::from_center_size(
            pos2(
                viewport_rect.center().x,
                viewport_rect.bottom() - pill_h * 0.5 - 12.0,
            ),
            vec2(pill_w, pill_h),
        );

        painter.rect_filled(
            pill_rect,
            CornerRadius::same(7),
            Color32::from_rgba_unmultiplied(18, 22, 30, (218.0 * hud_alpha) as u8),
        );
        painter.rect_stroke(
            pill_rect,
            CornerRadius::same(7),
            Stroke::new(1.0_f32, theme::ACCENT_BLUE.gamma_multiply(0.75 * hud_alpha)),
            egui::StrokeKind::Inside,
        );

        let top_y = pill_rect.top() + 12.0;
        let start_x = pill_rect.center().x - row1_w * 0.5;
        let icon_rect = Rect::from_center_size(pos2(start_x + 7.0, top_y), Vec2::splat(12.5));
        icons::paint_icon(
            &painter,
            icon_rect,
            IconKind::Camera,
            theme::ACCENT_BLUE.gamma_multiply(hud_alpha),
        );
        painter.galley(
            pos2(start_x + 20.0, top_y - title_galley.size().y * 0.5),
            title_galley,
            title_col,
        );

        let bar_rect = Rect::from_min_size(
            pos2(start_x + row1_w - bar_w, top_y - 2.5),
            vec2(bar_w, 5.0),
        );
        painter.rect_filled(
            bar_rect,
            CornerRadius::same(3),
            Color32::from_rgba_unmultiplied(255, 255, 255, (32.0 * hud_alpha) as u8),
        );
        let fill_w = (bar_rect.width() * frac).max(3.0);
        painter.rect_filled(
            Rect::from_min_size(bar_rect.min, vec2(fill_w, bar_rect.height())),
            CornerRadius::same(3),
            theme::ACCENT_BLUE.gamma_multiply(hud_alpha),
        );

        painter.galley(
            pos2(
                pill_rect.center().x - hint_galley.size().x * 0.5,
                pill_rect.bottom() - 13.0 - hint_galley.size().y * 0.5,
            ),
            hint_galley,
            hint_col,
        );
    }

    out
}
