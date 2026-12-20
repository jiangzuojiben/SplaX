//! Self-contained 3D raycast landing target preview overlay (landing ring, normal arrow,
//! crosshair spokes, and coordinate pill). Uses `OrbitCamera::build_uniform` directly so
//! `gizmos.rs` stays untouched.

use crate::viewport_tools::placement::SurfaceHit;
use egui::{Color32, CornerRadius, Painter, Pos2, Rect, Stroke, Ui, pos2, vec2};
use engine_core::camera::OrbitCamera;
use glam::{Mat4, Vec3, Vec4};

struct ViewportProjector {
    view: Mat4,
    view_proj: Mat4,
    near_half: f32,
    far: f32,
    rect: Rect,
}

impl ViewportProjector {
    fn new(camera: &OrbitCamera, rect: Rect, virt_w: u32, virt_h: u32) -> Self {
        let u = camera.build_uniform(virt_w.max(1), virt_h.max(1), 0.0);
        Self {
            view: Mat4::from_cols_array_2d(&u.view),
            view_proj: Mat4::from_cols_array_2d(&u.view_proj),
            near_half: camera.near * 0.5,
            far: camera.far,
            rect,
        }
    }

    #[inline]
    fn project(&self, world_pos: Vec3) -> Option<Pos2> {
        if !world_pos.is_finite() {
            return None;
        }
        let vpos = self.view * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        let depth = -vpos.z;
        if depth <= self.near_half || depth >= self.far {
            return None;
        }
        let clip = self.view_proj * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        if clip.w.abs() < 1e-5 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if !ndc.x.is_finite() || !ndc.y.is_finite() {
            return None;
        }
        let uv_x = ndc.x * 0.5 + 0.5;
        let uv_y = 0.5 - ndc.y * 0.5;
        Some(pos2(
            self.rect.min.x + uv_x * self.rect.width(),
            self.rect.min.y + uv_y * self.rect.height(),
        ))
    }

    fn line(&self, painter: &Painter, a: Vec3, b: Vec3, stroke: Stroke) {
        if let (Some(p0), Some(p1)) = (self.project(a), self.project(b)) {
            painter.line_segment([p0, p1], stroke);
        }
    }

    fn arrow(&self, painter: &Painter, a: Vec3, b: Vec3, color: Color32, width: f32) {
        if let (Some(p0), Some(p1)) = (self.project(a), self.project(b)) {
            painter.line_segment([p0, p1], Stroke::new(width, color));
            let dir = p1 - p0;
            let len = dir.length();
            if len > 4.0 {
                let d = dir / len;
                let perp = vec2(-d.y, d.x);
                let head = 6.0;
                let tip_a = p1 - d * head + perp * (head * 0.55);
                let tip_b = p1 - d * head - perp * (head * 0.55);
                painter.line_segment([p1, tip_a], Stroke::new(width, color));
                painter.line_segment([p1, tip_b], Stroke::new(width, color));
            }
        }
    }
}

/// Draw a crisp 3D-projected raycast landing ring, surface normal arrow, and coordinate pill.
pub fn draw_ray_target_preview(
    ui: &Ui,
    viewport_rect: Rect,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    hit: SurfaceHit,
    accent: Color32,
    badge_label: &str,
) {
    let painter = ui.painter_at(viewport_rect);
    let proj = ViewportProjector::new(camera, viewport_rect, virt_size.0.max(1), virt_size.1.max(1));
    let n = hit.normal.normalize_or_zero();
    let up = if n.is_finite() && n.length_squared() > 0.25 {
        n
    } else {
        Vec3::Y
    };
    let tangent_ref = if up.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let t_u = up.cross(tangent_ref).normalize_or_zero();
    let t_v = up.cross(t_u).normalize_or_zero();

    // Scale ring radius proportionally to distance from camera so it stays crisp at all zoom levels
    let radius = (hit.distance * 0.028).clamp(0.14, 1.4);
    let inner_r = radius * 0.35;
    let segs = 28usize;

    let mut outer_pts = Vec::with_capacity(segs + 1);
    let mut inner_pts = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let dir_plane = t_u * a.cos() + t_v * a.sin();
        if let Some(p) = proj.project(hit.pos + dir_plane * radius + up * 0.015) {
            outer_pts.push(p);
        }
        if let Some(p) = proj.project(hit.pos + dir_plane * inner_r + up * 0.015) {
            inner_pts.push(p);
        }
    }

    if outer_pts.len() >= 3 {
        painter.add(egui::Shape::line(outer_pts, Stroke::new(2.0_f32, accent)));
    }
    if inner_pts.len() >= 3 {
        painter.add(egui::Shape::line(
            inner_pts,
            Stroke::new(1.2_f32, accent.gamma_multiply(0.65)),
        ));
    }

    let norm_len = (radius * 1.45).clamp(0.25, 1.8);
    proj.arrow(&painter, hit.pos, hit.pos + up * norm_len, accent, 2.0);
    for (dir, s0, s1) in [
        (-t_u, 1.25, 0.55),
        (t_u, 0.55, 1.25),
        (-t_v, 1.25, 0.55),
        (t_v, 0.55, 1.25),
    ] {
        proj.line(
            &painter,
            hit.pos + dir * (radius * s0) + up * 0.015,
            hit.pos + dir * (radius * s1) + up * 0.015,
            Stroke::new(1.4_f32, accent.gamma_multiply(0.85)),
        );
    }

    if let Some(center_2d) = proj.project(hit.pos) {
        painter.circle_filled(center_2d, 3.2, Color32::WHITE);
        let text = format!(
            "{badge_label}  ({:.2}, {:.2}, {:.2})",
            hit.pos.x, hit.pos.y, hit.pos.z
        );
        let galley = painter.layout_no_wrap(text, egui::FontId::proportional(11.0), Color32::WHITE);
        let pad = vec2(7.0, 3.0);
        let pill_size = galley.size() + pad * 2.0;
        let pill_pos = pos2(
            (center_2d.x - pill_size.x * 0.5).clamp(
                viewport_rect.left() + 8.0,
                (viewport_rect.right() - pill_size.x - 52.0).max(viewport_rect.left() + 8.0),
            ),
            (center_2d.y - pill_size.y - 16.0).max(viewport_rect.top() + 8.0),
        );
        let pill_rect = Rect::from_min_size(pill_pos, pill_size);
        painter.rect_filled(
            pill_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(15, 19, 28, 225),
        );
        painter.rect_stroke(
            pill_rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, accent.gamma_multiply(0.85)),
            egui::StrokeKind::Inside,
        );
        painter.galley(pill_pos + pad, galley, Color32::WHITE);
    }
}
