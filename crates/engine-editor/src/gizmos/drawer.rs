//! Unity-inspired immediate-mode 3D Gizmo Drawer (`GizmoDrawer`) with matrix/color stacks,
//! view-space near-plane line clipping, and a complete 3D wireframe/translucent primitive set.

use engine_core::camera::OrbitCamera;
use glam::{Mat4, Vec3, Vec4};

/// Camera projection helper precomputed once per frame for all 3D->2D gizmo vertices.
pub(crate) struct Projector<'a> {
    view: Mat4,
    view_proj: Mat4,
    near_clip: f32,
    far: f32,
    rect: egui::Rect,
    _marker: std::marker::PhantomData<&'a OrbitCamera>,
}

impl<'a> Projector<'a> {
    pub(crate) fn new(
        camera: &'a OrbitCamera,
        rect: egui::Rect,
        virt_w: u32,
        virt_h: u32,
    ) -> Self {
        let u = camera.build_uniform(virt_w.max(1), virt_h.max(1), 0.0);
        Self {
            view: Mat4::from_cols_array_2d(&u.view),
            view_proj: Mat4::from_cols_array_2d(&u.view_proj),
            near_clip: (camera.near * 0.5).max(0.01),
            far: camera.far.max(1.0),
            rect,
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    fn view_depth(&self, world_pos: Vec3) -> f32 {
        let vpos = self.view * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        -vpos.z
    }

    #[inline]
    pub(crate) fn project(&self, world_pos: Vec3) -> Option<egui::Pos2> {
        if !world_pos.is_finite() {
            return None;
        }
        let depth = self.view_depth(world_pos);
        if depth <= self.near_clip || depth >= self.far {
            return None;
        }
        self.project_unchecked_depth(world_pos)
    }

    #[inline]
    fn project_unchecked_depth(&self, world_pos: Vec3) -> Option<egui::Pos2> {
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
        Some(egui::pos2(
            self.rect.min.x + uv_x * self.rect.width(),
            self.rect.min.y + uv_y * self.rect.height(),
        ))
    }

    /// Clip a world-space 3D line segment against the camera near plane so lines crossing
    /// behind the eye remain cleanly visible up to the viewport edge.
    pub(crate) fn clip_segment_near(&self, a: Vec3, b: Vec3) -> Option<(Vec3, Vec3)> {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        let da = self.view_depth(a);
        let db = self.view_depth(b);
        let eps = self.near_clip + 1e-4;
        if da <= eps && db <= eps {
            return None;
        }
        if da >= self.far && db >= self.far {
            return None;
        }
        let mut p0 = a;
        let mut p1 = b;
        if da <= eps {
            let denom = db - da;
            if denom.abs() < 1e-6 {
                return None;
            }
            let t = ((eps - da) / denom).clamp(0.0, 1.0);
            p0 = a.lerp(b, t);
        } else if db <= eps {
            let denom = da - db;
            if denom.abs() < 1e-6 {
                return None;
            }
            let t = ((eps - db) / denom).clamp(0.0, 1.0);
            p1 = b.lerp(a, t);
        }
        Some((p0, p1))
    }

    #[inline]
    pub(crate) fn line(
        &self,
        painter: &egui::Painter,
        a: Vec3,
        b: Vec3,
        stroke: egui::Stroke,
    ) {
        if let Some((ca, cb)) = self.clip_segment_near(a, b) {
            if let (Some(p0), Some(p1)) = (
                self.project_unchecked_depth(ca),
                self.project_unchecked_depth(cb),
            ) {
                painter.line_segment([p0, p1], stroke);
            }
        }
    }

    #[inline]
    pub(crate) fn arrow(
        &self,
        painter: &egui::Painter,
        a: Vec3,
        b: Vec3,
        color: egui::Color32,
        width: f32,
    ) {
        self.arrow_with_head(painter, a, b, color, width, 6.0);
    }

    #[inline]
    pub(crate) fn arrow_with_head(
        &self,
        painter: &egui::Painter,
        a: Vec3,
        b: Vec3,
        color: egui::Color32,
        width: f32,
        head_px: f32,
    ) {
        if let Some((ca, cb)) = self.clip_segment_near(a, b) {
            if let (Some(p0), Some(p1)) = (
                self.project_unchecked_depth(ca),
                self.project_unchecked_depth(cb),
            ) {
                draw_arrow_2d(painter, p0, p1, color, width, head_px);
            }
        }
    }
}

pub(crate) fn draw_arrow_2d(
    painter: &egui::Painter,
    from: egui::Pos2,
    to: egui::Pos2,
    color: egui::Color32,
    width: f32,
    head: f32,
) {
    let v = to - from;
    let len = v.length();
    if len < 2.0 {
        return;
    }
    let dir = v / len;
    let perp = egui::vec2(-dir.y, dir.x);
    let stroke = egui::Stroke::new(width, color);
    painter.line_segment([from, to], stroke);
    let base = to - dir * head;
    painter.line_segment([to, base + perp * (head * 0.45)], stroke);
    painter.line_segment([to, base - perp * (head * 0.45)], stroke);
}

/// Unity-inspired stateful immediate-mode 3D Gizmo Drawer.
///
/// Mirrors Unity's `Gizmos` static API in a safe, scoped, zero-allocation struct:
/// - `color` / `with_color`
/// - `matrix` / `with_matrix` (transforms local-space geometry to world space)
/// - `thickness` / `with_thickness`
/// - Complete wireframe, translucent solid, frustum, capsule, arc, icon, and label primitives.
pub struct GizmoDrawer<'a> {
    painter: egui::Painter,
    proj: Projector<'a>,
    color: egui::Color32,
    matrix: Mat4,
    thickness: f32,
    icon_scale: f32,
}

impl<'a> GizmoDrawer<'a> {
    pub fn new(
        ui: &egui::Ui,
        viewport_rect: egui::Rect,
        camera: &'a OrbitCamera,
        virt_size: (u32, u32),
        icon_scale: f32,
    ) -> Self {
        Self {
            painter: ui.painter_at(viewport_rect),
            proj: Projector::new(camera, viewport_rect, virt_size.0.max(1), virt_size.1.max(1)),
            color: egui::Color32::WHITE,
            matrix: Mat4::IDENTITY,
            thickness: 1.5,
            icon_scale: icon_scale.clamp(0.4, 2.5),
        }
    }

    #[inline]
    pub fn color(&self) -> egui::Color32 {
        self.color
    }

    #[inline]
    pub fn set_color(&mut self, color: egui::Color32) {
        self.color = color;
    }

    #[inline]
    pub fn matrix(&self) -> Mat4 {
        self.matrix
    }

    #[inline]
    pub fn set_matrix(&mut self, matrix: Mat4) {
        self.matrix = if matrix.is_finite() {
            matrix
        } else {
            Mat4::IDENTITY
        };
    }

    #[inline]
    pub fn thickness(&self) -> f32 {
        self.thickness
    }

    #[inline]
    pub fn set_thickness(&mut self, thickness: f32) {
        self.thickness = if thickness.is_finite() {
            thickness.clamp(0.5, 10.0)
        } else {
            1.5
        };
    }

    #[inline]
    pub fn icon_scale(&self) -> f32 {
        self.icon_scale
    }

    /// Temporarily override draw color for the duration of `f`.
    #[inline]
    pub fn with_color<R>(&mut self, color: egui::Color32, f: impl FnOnce(&mut Self) -> R) -> R {
        let prev = self.color;
        self.color = color;
        let out = f(self);
        self.color = prev;
        out
    }

    /// Temporarily override local-to-world transform matrix for the duration of `f`.
    #[inline]
    pub fn with_matrix<R>(&mut self, matrix: Mat4, f: impl FnOnce(&mut Self) -> R) -> R {
        let prev = self.matrix;
        self.set_matrix(matrix);
        let out = f(self);
        self.matrix = prev;
        out
    }

    /// Temporarily override stroke thickness for the duration of `f`.
    #[inline]
    pub fn with_thickness<R>(&mut self, thickness: f32, f: impl FnOnce(&mut Self) -> R) -> R {
        let prev = self.thickness;
        self.set_thickness(thickness);
        let out = f(self);
        self.thickness = prev;
        out
    }

    /// Temporarily override color and thickness together.
    #[inline]
    pub fn with_style<R>(
        &mut self,
        color: egui::Color32,
        thickness: f32,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let prev_col = self.color;
        let prev_w = self.thickness;
        self.color = color;
        self.set_thickness(thickness);
        let out = f(self);
        self.color = prev_col;
        self.thickness = prev_w;
        out
    }

    #[inline]
    pub fn painter(&self) -> &egui::Painter {
        &self.painter
    }

    #[inline]
    fn to_world(&self, local_pos: Vec3) -> Vec3 {
        if self.matrix == Mat4::IDENTITY {
            local_pos
        } else {
            self.matrix.transform_point3(local_pos)
        }
    }

    #[inline]
    fn stroke(&self) -> egui::Stroke {
        egui::Stroke::new(self.thickness, self.color)
    }

    /// Project a point in current `matrix` space into viewport coordinates.
    #[inline]
    pub fn project(&self, pos: Vec3) -> Option<egui::Pos2> {
        self.proj.project(self.to_world(pos))
    }

    /// Project a world-space point directly (ignoring `matrix`).
    #[inline]
    pub fn project_world(&self, world_pos: Vec3) -> Option<egui::Pos2> {
        self.proj.project(world_pos)
    }

    /// Draw a 3D line segment (`Gizmos.DrawLine`).
    #[inline]
    pub fn draw_line(&self, from: Vec3, to: Vec3) {
        self.proj
            .line(&self.painter, self.to_world(from), self.to_world(to), self.stroke());
    }

    /// Draw a connected polyline (`Gizmos.DrawLineStrip`).
    pub fn draw_line_strip(&self, points: &[Vec3], closed: bool) {
        if points.len() < 2 {
            return;
        }
        for win in points.windows(2) {
            self.draw_line(win[0], win[1]);
        }
        if closed && points.len() > 2 {
            self.draw_line(points[points.len() - 1], points[0]);
        }
    }

    /// Draw a ray from `origin` to `origin + direction` (`Gizmos.DrawRay`).
    #[inline]
    pub fn draw_ray(&self, origin: Vec3, direction: Vec3) {
        self.draw_line(origin, origin + direction);
    }

    /// Draw a directional 3D arrow with 2D arrowhead.
    #[inline]
    pub fn draw_arrow(&self, from: Vec3, to: Vec3) {
        self.proj.arrow(
            &self.painter,
            self.to_world(from),
            self.to_world(to),
            self.color,
            self.thickness,
        );
    }

    /// Draw a directional 3D arrow with custom pixel arrowhead size.
    #[inline]
    pub fn draw_arrow_sized(&self, from: Vec3, to: Vec3, head_px: f32) {
        self.proj.arrow_with_head(
            &self.painter,
            self.to_world(from),
            self.to_world(to),
            self.color,
            self.thickness,
            head_px,
        );
    }

    /// Draw an RGB XYZ coordinate triad at `origin` with arm length `size`.
    pub fn draw_axes(&mut self, origin: Vec3, size: f32, with_labels: bool) {
        if !origin.is_finite() || !size.is_finite() || size <= 1e-4 {
            return;
        }
        let s = size.clamp(0.05, 50.0);
        for (dir, col, lbl) in [
            (Vec3::X * s, egui::Color32::from_rgb(245, 85, 85), "+X"),
            (Vec3::Y * s, egui::Color32::from_rgb(95, 230, 120), "+Y"),
            (Vec3::Z * s, egui::Color32::from_rgb(95, 165, 255), "+Z"),
        ] {
            self.with_color(col, |g| {
                g.draw_arrow(origin, origin + dir);
                if with_labels {
                    if let Some(p) = g.project(origin + dir) {
                        g.painter.text(
                            p + egui::vec2(4.0, -4.0),
                            egui::Align2::LEFT_BOTTOM,
                            lbl,
                            egui::FontId::monospace(10.5),
                            col,
                        );
                    }
                }
            });
        }
    }

    /// Draw a wireframe box using half-extents around `center` in current `matrix` space.
    pub fn draw_wire_box(&self, center: Vec3, half_extents: Vec3) {
        if !center.is_finite() || !half_extents.is_finite() {
            return;
        }
        let he = half_extents.abs();
        let corners_local = [
            center + Vec3::new(-he.x, -he.y, -he.z),
            center + Vec3::new(he.x, -he.y, -he.z),
            center + Vec3::new(he.x, he.y, -he.z),
            center + Vec3::new(-he.x, he.y, -he.z),
            center + Vec3::new(-he.x, -he.y, he.z),
            center + Vec3::new(he.x, -he.y, he.z),
            center + Vec3::new(he.x, he.y, he.z),
            center + Vec3::new(-he.x, he.y, he.z),
        ];
        let mut pts = [Vec3::ZERO; 8];
        for i in 0..8 {
            pts[i] = self.to_world(corners_local[i]);
        }
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        let stroke = self.stroke();
        for (a, b) in edges {
            self.proj.line(&self.painter, pts[a], pts[b], stroke);
        }
    }

    /// Draw a wireframe cube with full `size` (`Gizmos.DrawWireCube`).
    #[inline]
    pub fn draw_wire_cube(&self, center: Vec3, size: Vec3) {
        self.draw_wire_box(center, size * 0.5);
    }

    /// Draw a translucent quad in current `matrix` space.
    pub fn draw_quad(&self, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, fill_alpha: u8) {
        let (Some(a), Some(b), Some(c), Some(d)) = (
            self.project(p0),
            self.project(p1),
            self.project(p2),
            self.project(p3),
        ) else {
            return;
        };
        let fill = egui::Color32::from_rgba_unmultiplied(
            self.color.r(),
            self.color.g(),
            self.color.b(),
            fill_alpha,
        );
        self.painter.add(egui::Shape::convex_polygon(
            vec![a, b, c, d],
            fill,
            egui::Stroke::NONE,
        ));
    }

    /// Draw a translucent solid cube (`Gizmos.DrawCube`) with wireframe edges.
    pub fn draw_cube(&self, center: Vec3, size: Vec3, fill_alpha: u8) {
        if !center.is_finite() || !size.is_finite() {
            return;
        }
        let he = (size * 0.5).abs();
        let c = [
            center + Vec3::new(-he.x, -he.y, -he.z),
            center + Vec3::new(he.x, -he.y, -he.z),
            center + Vec3::new(he.x, he.y, -he.z),
            center + Vec3::new(-he.x, he.y, -he.z),
            center + Vec3::new(-he.x, -he.y, he.z),
            center + Vec3::new(he.x, -he.y, he.z),
            center + Vec3::new(he.x, he.y, he.z),
            center + Vec3::new(-he.x, he.y, he.z),
        ];
        if fill_alpha > 0 {
            let faces = [
                (0, 1, 2, 3),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (2, 3, 7, 6),
                (1, 2, 6, 5),
                (0, 3, 7, 4),
            ];
            for (i0, i1, i2, i3) in faces {
                self.draw_quad(c[i0], c[i1], c[i2], c[i3], fill_alpha);
            }
        }
        self.draw_wire_box(center, he);
    }

    /// Draw a 3D wireframe circle in the plane spanned by `axis_u` and `axis_v`.
    pub fn draw_wire_circle(
        &self,
        center: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        radius: f32,
        segments: usize,
    ) {
        if !center.is_finite()
            || !axis_u.is_finite()
            || !axis_v.is_finite()
            || !radius.is_finite()
            || radius <= 1e-4
        {
            return;
        }
        let segs = segments.clamp(8, 64);
        let stroke = self.stroke();
        let mut prev = self.to_world(center + axis_u * radius);
        for i in 1..=segs {
            let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let cur = self.to_world(center + (axis_u * ang.cos() + axis_v * ang.sin()) * radius);
            self.proj.line(&self.painter, prev, cur, stroke);
            prev = cur;
        }
    }

    /// Draw a 3D wireframe circular arc starting at `start_rad` over `sweep_rad`.
    pub fn draw_wire_arc(
        &self,
        center: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        radius: f32,
        start_rad: f32,
        sweep_rad: f32,
        segments: usize,
    ) {
        if !center.is_finite()
            || !radius.is_finite()
            || radius <= 1e-4
            || !start_rad.is_finite()
            || !sweep_rad.is_finite()
        {
            return;
        }
        let segs = segments.clamp(4, 64);
        let stroke = self.stroke();
        let mut prev =
            self.to_world(center + (axis_u * start_rad.cos() + axis_v * start_rad.sin()) * radius);
        for i in 1..=segs {
            let a = start_rad + sweep_rad * (i as f32 / segs as f32);
            let cur = self.to_world(center + (axis_u * a.cos() + axis_v * a.sin()) * radius);
            self.proj.line(&self.painter, prev, cur, stroke);
            prev = cur;
        }
    }

    /// Draw a translucent filled 3D disc + outline ring.
    pub fn draw_disc(
        &self,
        center: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        radius: f32,
        segments: usize,
        fill_alpha: u8,
    ) {
        if !center.is_finite() || !radius.is_finite() || radius <= 1e-4 {
            return;
        }
        let segs = segments.clamp(8, 48);
        if fill_alpha > 0 {
            let mut pts = Vec::with_capacity(segs);
            let mut all_valid = true;
            for i in 0..segs {
                let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
                let lp = center + (axis_u * ang.cos() + axis_v * ang.sin()) * radius;
                if let Some(p2) = self.project(lp) {
                    pts.push(p2);
                } else {
                    all_valid = false;
                    break;
                }
            }
            if all_valid && pts.len() >= 3 {
                let fill = egui::Color32::from_rgba_unmultiplied(
                    self.color.r(),
                    self.color.g(),
                    self.color.b(),
                    fill_alpha,
                );
                self.painter
                    .add(egui::Shape::convex_polygon(pts, fill, egui::Stroke::NONE));
            }
        }
        self.draw_wire_circle(center, axis_u, axis_v, radius, segs);
    }

    /// Draw a 3-ring wireframe sphere (`Gizmos.DrawWireSphere`).
    pub fn draw_wire_sphere(&self, center: Vec3, radius: f32, segments: usize) {
        let r = if radius.is_finite() {
            radius.max(0.01)
        } else {
            return;
        };
        let segs = segments.clamp(8, 64);
        self.draw_wire_circle(center, Vec3::X, Vec3::Z, r, segs);
        self.draw_wire_circle(center, Vec3::X, Vec3::Y, r, segs);
        self.draw_wire_circle(center, Vec3::Y, Vec3::Z, r, segs);
    }

    /// Draw a translucent sphere proxy (`Gizmos.DrawSphere`) with equatorial wireframe rings.
    pub fn draw_sphere(&self, center: Vec3, radius: f32, fill_alpha: u8) {
        if !center.is_finite() || !radius.is_finite() || radius <= 1e-4 {
            return;
        }
        if fill_alpha > 0 {
            if let (Some(c2), Some(edge2)) = (
                self.project(center),
                self.project(center + Vec3::X * radius)
                    .or_else(|| self.project(center + Vec3::Y * radius)),
            ) {
                let r_px = (edge2 - c2).length().clamp(2.0, 240.0);
                let fill = egui::Color32::from_rgba_unmultiplied(
                    self.color.r(),
                    self.color.g(),
                    self.color.b(),
                    fill_alpha,
                );
                self.painter.circle_filled(c2, r_px, fill);
            }
        }
        self.draw_wire_sphere(center, radius, 20);
    }

    /// Draw a wireframe cylinder centered at `center` along local Y.
    pub fn draw_wire_cylinder(&self, center: Vec3, radius: f32, half_height: f32) {
        if !center.is_finite() || !radius.is_finite() || !half_height.is_finite() {
            return;
        }
        let r = radius.max(0.01);
        let hh = half_height.max(0.0);
        let top = center + Vec3::Y * hh;
        let bot = center - Vec3::Y * hh;
        self.draw_wire_circle(top, Vec3::X, Vec3::Z, r, 20);
        self.draw_wire_circle(bot, Vec3::X, Vec3::Z, r, 20);
        for dir in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
            self.draw_line(bot + dir * r, top + dir * r);
        }
    }

    /// Draw a wireframe capsule centered at `center` along local Y (hemisphere caps at `±half_height`).
    pub fn draw_wire_capsule(&self, center: Vec3, radius: f32, half_height: f32) {
        if !center.is_finite() || !radius.is_finite() || !half_height.is_finite() {
            return;
        }
        let r = radius.max(0.01);
        let hh = half_height.max(0.0);
        let top = center + Vec3::Y * hh;
        let bot = center - Vec3::Y * hh;
        self.draw_wire_circle(bot, Vec3::X, Vec3::Z, r, 20);
        if hh > 1e-3 {
            self.draw_wire_circle(top, Vec3::X, Vec3::Z, r, 20);
            for dir in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
                self.draw_line(bot + dir * r, top + dir * r);
            }
        }
        self.draw_wire_arc(top, Vec3::X, Vec3::Y, r, 0.0, std::f32::consts::PI, 10);
        self.draw_wire_arc(top, Vec3::Z, Vec3::Y, r, 0.0, std::f32::consts::PI, 10);
        self.draw_wire_arc(bot, Vec3::X, Vec3::NEG_Y, r, 0.0, std::f32::consts::PI, 10);
        self.draw_wire_arc(bot, Vec3::Z, Vec3::NEG_Y, r, 0.0, std::f32::consts::PI, 10);
    }

    /// Draw a camera perspective frustum along local `-Z` (`Gizmos.DrawFrustum`).
    pub fn draw_frustum(
        &self,
        center: Vec3,
        fov_y_deg: f32,
        max_range: f32,
        min_range: f32,
        aspect: f32,
    ) {
        if !center.is_finite()
            || !fov_y_deg.is_finite()
            || !max_range.is_finite()
            || !min_range.is_finite()
            || !aspect.is_finite()
        {
            return;
        }
        let near_d = min_range.clamp(0.01, 100.0);
        let far_d = max_range.max(near_d + 0.05);
        let asp = aspect.clamp(0.2, 5.0);
        let tan_half = (fov_y_deg.clamp(5.0, 150.0).to_radians() * 0.5).tan();
        let nh = near_d * tan_half;
        let fh = far_d * tan_half;
        let nw = nh * asp;
        let fw = fh * asp;

        let cn = [
            center + Vec3::new(-nw, -nh, -near_d),
            center + Vec3::new(nw, -nh, -near_d),
            center + Vec3::new(nw, nh, -near_d),
            center + Vec3::new(-nw, nh, -near_d),
        ];
        let cf = [
            center + Vec3::new(-fw, -fh, -far_d),
            center + Vec3::new(fw, -fh, -far_d),
            center + Vec3::new(fw, fh, -far_d),
            center + Vec3::new(-fw, fh, -far_d),
        ];
        for i in 0..4 {
            let j = (i + 1) % 4;
            self.draw_line(cn[i], cn[j]);
            self.draw_line(cf[i], cf[j]);
            self.draw_line(cn[i], cf[i]);
            self.draw_line(center, cn[i]);
        }
    }

    /// Draw a screen-space filled point marker at `pos` (scaled by `icon_scale`).
    pub fn draw_point(&self, pos: Vec3, radius_px: f32) {
        if let Some(p2) = self.project(pos) {
            self.painter
                .circle_filled(p2, radius_px * self.icon_scale, self.color);
        }
    }

    /// Draw a screen-space stroked circle marker at `pos` (scaled by `icon_scale`).
    pub fn draw_ring_2d(&self, pos: Vec3, radius_px: f32) {
        if let Some(p2) = self.project(pos) {
            self.painter
                .circle_stroke(p2, radius_px * self.icon_scale, self.stroke());
        }
    }

    /// Draw a screen-space diamond marker at `pos` (e.g. skeleton sockets / waypoints).
    pub fn draw_diamond_2d(&self, pos: Vec3, radius_px: f32, border_color: egui::Color32) {
        if let Some(p2) = self.project(pos) {
            let r = radius_px * self.icon_scale;
            let pts = vec![
                egui::pos2(p2.x, p2.y - r),
                egui::pos2(p2.x + r, p2.y),
                egui::pos2(p2.x, p2.y + r),
                egui::pos2(p2.x - r, p2.y),
            ];
            self.painter.add(egui::Shape::convex_polygon(
                pts,
                self.color,
                egui::Stroke::new(1.0, border_color),
            ));
        }
    }

    /// Draw a world-anchored text label (plain text, no pill background).
    pub fn draw_label(&self, pos: Vec3, text: &str, font_size: f32) {
        if let Some(p2) = self.project(pos) {
            self.painter.text(
                p2 + egui::vec2(0.0, -8.0),
                egui::Align2::CENTER_BOTTOM,
                text,
                egui::FontId::monospace(font_size),
                self.color,
            );
        }
    }

    /// Draw a world-anchored readable pill badge (used for `WorldText` & live KCC telemetry).
    pub fn draw_badge(&self, pos: Vec3, text: &str) {
        if let Some(p2) = self.project(pos) {
            let font = egui::FontId::monospace(10.5);
            let galley = self
                .painter
                .layout_no_wrap(text.to_string(), font, self.color);
            let bg_rect = egui::Rect::from_min_size(
                p2 + egui::vec2(-galley.size().x * 0.5 - 4.0, -galley.size().y - 6.0),
                galley.size() + egui::vec2(8.0, 4.0),
            );
            self.painter.rect_filled(
                bg_rect,
                3.0,
                egui::Color32::from_rgba_unmultiplied(14, 18, 26, 200),
            );
            self.painter
                .galley(bg_rect.min + egui::vec2(4.0, 2.0), galley, self.color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projector_near_plane_clips_segment_crossing_behind_camera() {
        let mut cam = OrbitCamera::new_isometric();
        cam.target = Vec3::ZERO;
        cam.distance = 5.0;
        cam.yaw = 0.0;
        cam.pitch = 0.0;
        cam.near = 0.2;
        cam.far = 100.0;
        cam.projection = engine_core::camera::ProjectionMode::Perspective;
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let proj = Projector::new(&cam, rect, 800, 600);
        let eye = cam.eye_position();
        let fwd = (cam.target - eye).normalize();

        // Segment going from behind camera to in front of camera should clip cleanly
        let behind = eye - fwd * 2.0;
        let in_front = eye + fwd * 4.0;
        assert!(proj.project(behind).is_none());
        assert!(proj.project(in_front).is_some());
        let clipped = proj.clip_segment_near(behind, in_front);
        assert!(clipped.is_some());
        let (ca, cb) = clipped.unwrap();
        assert!(proj.project_unchecked_depth(ca).is_some());
        assert!(proj.project_unchecked_depth(cb).is_some());

        // Segment completely behind camera returns None
        assert!(proj.clip_segment_near(behind, eye - fwd * 5.0).is_none());

        // Non-finite input never panics
        assert!(proj.clip_segment_near(Vec3::NAN, in_front).is_none());
    }
}
