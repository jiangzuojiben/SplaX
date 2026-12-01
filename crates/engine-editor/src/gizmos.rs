use engine_command::command::EngineCommand;
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_ecs::components::{
    ClothPinMode, ClothSheetComp, EntityId, ForceFieldComp, ForceFieldKind, GlobalTransform,
    MpmBodyComp, MpmMaterialKind, Parent, ParticleEmitterComp, SdfSolidComp, Transform,
};
use engine_ecs::world::{EntityPatch, GameWorld};
use engine_splat::sdf::CsgOp;
use glam::{Mat4, Vec3};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GizmoVisibility {
    Off,
    Selected,
    All,
}

impl GizmoVisibility {
    pub fn label(self) -> &'static str {
        match self {
            GizmoVisibility::Off => "Gizmos: Off",
            GizmoVisibility::Selected => "Gizmos: Selected",
            GizmoVisibility::All => "Gizmos: All",
        }
    }

    pub fn next(self) -> Self {
        match self {
            GizmoVisibility::Off => GizmoVisibility::Selected,
            GizmoVisibility::Selected => GizmoVisibility::All,
            GizmoVisibility::All => GizmoVisibility::Off,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GizmoDragState {
    pub entity_id: EntityId,
    pub axis_idx: usize,
    pub axis_world: Vec3,
    pub start_world_pos: Vec3,
    pub start_t: f32,
    pub base_transform: Transform,
    pub parent_inv: Mat4,
}

#[derive(Default)]
pub struct GizmoSystem {
    pub visibility: GizmoVisibility,
    pub drag: Option<GizmoDragState>,
}

impl Default for GizmoVisibility {
    fn default() -> Self {
        GizmoVisibility::All
    }
}

pub struct GizmoFrameResult {
    /// True when the gizmo is hovered or actively dragging, suppressing camera orbit/pick.
    pub consumed_pointer: bool,
}

impl GizmoSystem {
    /// Draw 3D->2D projected component visualizers and interactive XYZ Translate handles over the Viewport.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_and_interact(
        &mut self,
        ui: &mut egui::Ui,
        viewport_rect: egui::Rect,
        camera: &OrbitCamera,
        virt_size: (u32, u32),
        world: &GameWorld,
        selected: Option<EntityId>,
        allow_translate_drag: bool,
        commands_out: &mut Vec<(EngineCommand, Option<String>)>,
    ) -> GizmoFrameResult {
        if self.visibility == GizmoVisibility::Off {
            self.drag = None;
            return GizmoFrameResult {
                consumed_pointer: false,
            };
        }

        let painter = ui.painter_at(viewport_rect);
        let proj = Projector {
            camera,
            rect: viewport_rect,
            virt_w: virt_size.0.max(1),
            virt_h: virt_size.1.max(1),
        };

        // 1. Draw component visualizers for scene entities
        for &id in world.entity_ids() {
            let is_sel = selected == Some(id);
            let Some(e) = world.hecs_entity(id) else {
                continue;
            };
            let active = world.is_effective_active(id);
            let global = world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            let world_pos = global.transform_point3(Vec3::ZERO);

            // ForceFields: always visualized in `All` mode (or when selected) because they have no splats
            if let Ok(ff) = world.ecs.get::<&ForceFieldComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_force_field_gizmo(&painter, &proj, world_pos, &ff, is_sel, active);
                }
            }

            // Negative CSG cutters (Subtract / SmoothSubtract): visible wireframe in `All` mode or when selected
            if let Ok(solid) = world.ecs.get::<&SdfSolidComp>(e) {
                let is_sub = matches!(solid.0.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. });
                if is_sel || (self.visibility == GizmoVisibility::All && is_sub) {
                    let ext = solid.0.shape.local_half_extents();
                    let col = if !active {
                        egui::Color32::from_rgba_unmultiplied(140, 145, 160, 130)
                    } else if is_sub {
                        if is_sel {
                            egui::Color32::from_rgb(255, 85, 95)
                        } else {
                            egui::Color32::from_rgba_unmultiplied(255, 90, 100, 110)
                        }
                    } else {
                        egui::Color32::from_rgb(120, 225, 255)
                    };
                    let width = if is_sel { 1.6 } else { 1.0 };
                    draw_obb_wireframe(&painter, &proj, global, ext, col, width);
                }
            }

            // ParticleEmitter volume box (when selected, or faint in `All` mode)
            if let Ok(em) = world.ecs.get::<&ParticleEmitterComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    let col = if is_sel {
                        egui::Color32::from_rgb(80, 240, 255)
                    } else {
                        egui::Color32::from_rgba_unmultiplied(80, 220, 245, 85)
                    };
                    let tr_m = Mat4::from_translation(world_pos);
                    draw_obb_wireframe(
                        &painter,
                        &proj,
                        tr_m,
                        Vec3::from(em.0.half_extents),
                        col,
                        if is_sel { 1.5 } else { 1.0 },
                    );
                }
            }

            // ClothSheet border + pin markers
            if let Ok(cloth) = world.ecs.get::<&ClothSheetComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_cloth_gizmo(&painter, &proj, global, &cloth, is_sel);
                }
            }

            // MPM Body motion cues (initial velocity arrow + kinematic oscillation rail)
            if let Ok(mpm) = world.ecs.get::<&MpmBodyComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_mpm_gizmo(&painter, &proj, world_pos, &mpm, is_sel);
                }
            }
        }

        // 2. Interactive XYZ Translate Gizmo for the currently selected entity
        let mut consumed_pointer = false;
        if let Some(sel_id) = selected {
            if let Some(bp) = world.export_blueprint(sel_id) {
                if let Some(e) = world.hecs_entity(sel_id) {
                    let global = world
                        .ecs
                        .get::<&GlobalTransform>(e)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    let world_pos = global.transform_point3(Vec3::ZERO);

                    // Floating badge above entity
                    if let Some(p2) = proj.project(world_pos + Vec3::Y * 0.45) {
                        let status_tag = if !world.is_effective_active(sel_id) {
                            " [OFF]"
                        } else {
                            ""
                        };
                        painter.text(
                            p2 + egui::vec2(0.0, -10.0),
                            egui::Align2::CENTER_BOTTOM,
                            format!("#{} {}{}", sel_id.0, bp.name, status_tag),
                            egui::FontId::proportional(11.5),
                            egui::Color32::from_rgb(245, 248, 255),
                        );
                    }

                    let axis_len = match camera.projection {
                        ProjectionMode::Orthographic => {
                            (camera.ortho_half_height * 0.30).clamp(0.3, 3.0)
                        }
                        ProjectionMode::Perspective => {
                            ((world_pos - camera.eye_position()).length() * 0.16).clamp(0.3, 3.0)
                        }
                    };

                    let axes = [
                        (Vec3::X, egui::Color32::from_rgb(240, 82, 82), "X"),
                        (Vec3::Y, egui::Color32::from_rgb(82, 230, 120), "Y"),
                        (Vec3::Z, egui::Color32::from_rgb(88, 158, 255), "Z"),
                    ];

                    let pointer_pos = ui.input(|i| i.pointer.hover_pos());
                    let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
                    let primary_down = ui.input(|i| i.pointer.primary_down());

                    let mut hovered_axis: Option<usize> = None;
                    if allow_translate_drag {
                        if let (Some(pp), Some(o2)) = (pointer_pos, proj.project(world_pos)) {
                            if viewport_rect.contains(pp) {
                                let mut best_d = 12.0f32;
                                for (idx, (dir, _, _)) in axes.iter().enumerate() {
                                    if let Some(t2) = proj.project(world_pos + *dir * axis_len) {
                                        let d = dist_point_to_segment(pp, o2, t2);
                                        if d < best_d {
                                            best_d = d;
                                            hovered_axis = Some(idx);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Start drag on primary press over an axis handle
                    if allow_translate_drag && self.drag.is_none() && primary_pressed {
                        if let (Some(axis_idx), Some(pp)) = (hovered_axis, pointer_pos) {
                            let axis_world = axes[axis_idx].0;
                            let (ro, rd) = pointer_ray(camera, viewport_rect, pp);
                            if let Some(t0) = closest_param_on_axis(world_pos, axis_world, ro, rd) {
                                let parent_inv = world
                                    .ecs
                                    .get::<&Parent>(e)
                                    .ok()
                                    .and_then(|p| world.hecs_entity(p.0))
                                    .and_then(|pe| world.ecs.get::<&GlobalTransform>(pe).ok().map(|g| g.0))
                                    .map(|m| m.inverse())
                                    .unwrap_or(Mat4::IDENTITY);
                                self.drag = Some(GizmoDragState {
                                    entity_id: sel_id,
                                    axis_idx,
                                    axis_world,
                                    start_world_pos: world_pos,
                                    start_t: t0,
                                    base_transform: bp.transform,
                                    parent_inv,
                                });
                            }
                        }
                    }

                    // Continue active drag
                    let mut active_axis: Option<usize> = None;
                    if let Some(ref drag) = self.drag {
                        if !primary_down || !allow_translate_drag || drag.entity_id != sel_id {
                            self.drag = None;
                        } else {
                            active_axis = Some(drag.axis_idx);
                            consumed_pointer = true;
                            if let Some(pp) = ui.input(|i| i.pointer.interact_pos()) {
                                let (ro, rd) = pointer_ray(camera, viewport_rect, pp);
                                if let Some(cur_t) = closest_param_on_axis(
                                    drag.start_world_pos,
                                    drag.axis_world,
                                    ro,
                                    rd,
                                ) {
                                    let delta_world = drag.axis_world * (cur_t - drag.start_t);
                                    let delta_local = drag.parent_inv.transform_vector3(delta_world);
                                    let mut next_tr = drag.base_transform;
                                    next_tr.pos = (Vec3::from(drag.base_transform.pos) + delta_local)
                                        .to_array();
                                    commands_out.push((
                                        EngineCommand::PatchEntity {
                                            id: sel_id,
                                            patch: EntityPatch {
                                                transform: Some(next_tr),
                                                ..Default::default()
                                            },
                                        },
                                        Some(format!("gizmo_tr:{}", sel_id.0)),
                                    ));
                                }
                            }
                        }
                    } else if hovered_axis.is_some() {
                        consumed_pointer = true;
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                    }

                    if active_axis.is_some() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    }

                    // Render XYZ axis arrows
                    if let Some(o2) = proj.project(world_pos) {
                        for (idx, (dir, base_col, label)) in axes.iter().enumerate() {
                            let hi = active_axis == Some(idx) || hovered_axis == Some(idx);
                            let col = if hi {
                                egui::Color32::from_rgb(255, 235, 85)
                            } else {
                                *base_col
                            };
                            let stroke_w = if hi { 3.2 } else { 2.1 };
                            if let Some(t2) = proj.project(world_pos + *dir * axis_len) {
                                draw_arrow_2d(&painter, o2, t2, col, stroke_w, 7.5);
                                painter.text(
                                    t2 + (t2 - o2).normalized() * 10.0,
                                    egui::Align2::CENTER_CENTER,
                                    *label,
                                    egui::FontId::monospace(11.0),
                                    col,
                                );
                            }
                        }
                        painter.circle_filled(o2, 3.5, egui::Color32::WHITE);
                    }
                }
            }
        } else {
            self.drag = None;
        }

        GizmoFrameResult { consumed_pointer }
    }
}

// ─────────────────────────── Projection & Component Drawers ───────────────────────────

struct Projector<'a> {
    camera: &'a OrbitCamera,
    rect: egui::Rect,
    virt_w: u32,
    virt_h: u32,
}

impl Projector<'_> {
    fn project(&self, world_pos: Vec3) -> Option<egui::Pos2> {
        let (uv, _) = self
            .camera
            .world_to_screen_uv(world_pos, self.virt_w, self.virt_h)?;
        if !uv.x.is_finite() || !uv.y.is_finite() {
            return None;
        }
        Some(egui::pos2(
            self.rect.min.x + uv.x * self.rect.width(),
            self.rect.min.y + uv.y * self.rect.height(),
        ))
    }

    fn line(&self, painter: &egui::Painter, a: Vec3, b: Vec3, stroke: egui::Stroke) {
        if let (Some(p0), Some(p1)) = (self.project(a), self.project(b)) {
            painter.line_segment([p0, p1], stroke);
        }
    }

    fn arrow(&self, painter: &egui::Painter, a: Vec3, b: Vec3, color: egui::Color32, width: f32) {
        if let (Some(p0), Some(p1)) = (self.project(a), self.project(b)) {
            draw_arrow_2d(painter, p0, p1, color, width, 6.0);
        }
    }
}

fn draw_arrow_2d(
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

fn draw_obb_wireframe(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    ext: Vec3,
    color: egui::Color32,
    width: f32,
) {
    let corners_local = [
        Vec3::new(-ext.x, -ext.y, -ext.z),
        Vec3::new(ext.x, -ext.y, -ext.z),
        Vec3::new(ext.x, ext.y, -ext.z),
        Vec3::new(-ext.x, ext.y, -ext.z),
        Vec3::new(-ext.x, -ext.y, ext.z),
        Vec3::new(ext.x, -ext.y, ext.z),
        Vec3::new(ext.x, ext.y, ext.z),
        Vec3::new(-ext.x, ext.y, ext.z),
    ];
    let mut pts = [Vec3::ZERO; 8];
    for i in 0..8 {
        pts[i] = global.transform_point3(corners_local[i]);
    }
    let edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    let stroke = egui::Stroke::new(width, color);
    for (a, b) in edges {
        proj.line(painter, pts[a], pts[b], stroke);
    }
}

fn draw_circle_3d(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    center: Vec3,
    u: Vec3,
    v: Vec3,
    radius: f32,
    segments: usize,
    stroke: egui::Stroke,
) {
    let mut prev = center + u * radius;
    for i in 1..=segments {
        let ang = (i as f32 / segments as f32) * std::f32::consts::TAU;
        let cur = center + (u * ang.cos() + v * ang.sin()) * radius;
        proj.line(painter, prev, cur, stroke);
        prev = cur;
    }
}

fn draw_force_field_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    pos: Vec3,
    ff: &ForceFieldComp,
    selected: bool,
    entity_active: bool,
) {
    let alpha = if !entity_active || !ff.enabled {
        70
    } else if selected {
        235
    } else {
        130
    };
    let (r, g, b) = match ff.kind {
        ForceFieldKind::Wind => (80, 225, 255),
        ForceFieldKind::Vortex => (190, 120, 255),
        ForceFieldKind::RadialExplosion => (255, 155, 65),
        ForceFieldKind::GravityZone => (95, 235, 130),
    };
    let col = egui::Color32::from_rgba_unmultiplied(r, g, b, alpha);
    let ring_col = egui::Color32::from_rgba_unmultiplied(r, g, b, (alpha / 2).max(40));
    let rad = ff.radius.clamp(0.3, 6.0);
    let ring_stroke = egui::Stroke::new(if selected { 1.4 } else { 1.0 }, ring_col);

    // Influence sphere equator + meridians
    draw_circle_3d(painter, proj, pos, Vec3::X, Vec3::Z, rad, 24, ring_stroke);
    if selected {
        draw_circle_3d(painter, proj, pos, Vec3::X, Vec3::Y, rad, 24, ring_stroke);
        draw_circle_3d(painter, proj, pos, Vec3::Y, Vec3::Z, rad, 24, ring_stroke);
    }

    let arrow_len = (ff.strength.abs() * 0.08).clamp(0.45, 1.4);
    match ff.kind {
        ForceFieldKind::Wind | ForceFieldKind::GravityZone => {
            let dir = Vec3::from(ff.direction).normalize_or_zero();
            let dir = if dir.length_squared() > 0.1 { dir } else { Vec3::X };
            let up = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let side = dir.cross(up).normalize_or_zero();
            for off in [-0.28f32, 0.0, 0.28] {
                let start = pos - dir * (arrow_len * 0.45) + side * off;
                proj.arrow(painter, start, start + dir * arrow_len, col, 1.8);
            }
        }
        ForceFieldKind::Vortex => {
            draw_circle_3d(
                painter,
                proj,
                pos,
                Vec3::X,
                Vec3::Z,
                rad * 0.45,
                20,
                egui::Stroke::new(1.8, col),
            );
            proj.arrow(
                painter,
                pos + Vec3::new(rad * 0.45, 0.0, 0.0),
                pos + Vec3::new(rad * 0.45, 0.0, 0.45),
                col,
                1.8,
            );
        }
        ForceFieldKind::RadialExplosion => {
            for d in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
                proj.arrow(painter, pos, pos + d * arrow_len, col, 1.6);
            }
        }
    }

    if let Some(p2) = proj.project(pos) {
        painter.circle_filled(p2, 4.0, col);
        if !selected {
            painter.text(
                p2 + egui::vec2(0.0, -10.0),
                egui::Align2::CENTER_BOTTOM,
                format!("〰 {:?}", ff.kind),
                egui::FontId::proportional(10.5),
                col,
            );
        }
    }
}

fn draw_cloth_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    cloth: &ClothSheetComp,
    selected: bool,
) {
    let cols = cloth.cols.max(2);
    let rows = cloth.rows.max(2);
    let sp = cloth.spacing.max(0.04);
    let hw = (cols - 1) as f32 * sp * 0.5;
    let hh = (rows - 1) as f32 * sp * 0.5;

    if selected {
        let p0 = global.transform_point3(Vec3::new(-hw, hh, 0.0));
        let p1 = global.transform_point3(Vec3::new(hw, hh, 0.0));
        let p2 = global.transform_point3(Vec3::new(hw, -hh, 0.0));
        let p3 = global.transform_point3(Vec3::new(-hw, -hh, 0.0));
        let stroke = egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 130, 145));
        proj.line(painter, p0, p1, stroke);
        proj.line(painter, p1, p2, stroke);
        proj.line(painter, p2, p3, stroke);
        proj.line(painter, p3, p0, stroke);
    }

    // Highlight pinned vertices as bright yellow anchor dots
    let pin_col = if selected {
        egui::Color32::from_rgb(255, 225, 70)
    } else {
        egui::Color32::from_rgba_unmultiplied(255, 225, 70, 150)
    };
    for r in 0..rows {
        for c in 0..cols {
            let pinned = match cloth.pin_mode {
                ClothPinMode::None => false,
                ClothPinMode::TopEdge => r == 0,
                ClothPinMode::TopCorners => r == 0 && (c == 0 || c + 1 == cols),
                ClothPinMode::LeftEdge => c == 0,
            };
            if pinned {
                let local_p = Vec3::new(c as f32 * sp - hw, hh - r as f32 * sp, 0.0);
                if let Some(p2) = proj.project(global.transform_point3(local_p)) {
                    painter.circle_filled(p2, if selected { 3.2 } else { 2.2 }, pin_col);
                }
            }
        }
    }
}

fn draw_mpm_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    pos: Vec3,
    mpm: &MpmBodyComp,
    selected: bool,
) {
    let vel = Vec3::from(mpm.initial_velocity);
    if vel.length() > 0.05 && selected {
        proj.arrow(
            painter,
            pos,
            pos + vel * 0.45,
            egui::Color32::from_rgb(255, 220, 75),
            2.0,
        );
    }
    if mpm.material == MpmMaterialKind::KinematicRigid {
        let amp = Vec3::from(mpm.kinematic_osc_amp);
        if amp.length() > 0.05 {
            let col = if selected {
                egui::Color32::from_rgb(90, 235, 255)
            } else {
                egui::Color32::from_rgba_unmultiplied(90, 220, 245, 110)
            };
            proj.arrow(painter, pos, pos + amp, col, 1.8);
            proj.arrow(painter, pos, pos - amp, col, 1.8);
        }
    }
}

fn pointer_ray(camera: &OrbitCamera, rect: egui::Rect, pos: egui::Pos2) -> (Vec3, Vec3) {
    let u = (pos.x - rect.min.x) / rect.width().max(1.0);
    let v = (pos.y - rect.min.y) / rect.height().max(1.0);
    let aspect = rect.width().max(1.0) / rect.height().max(1.0);
    camera.screen_uv_ray(u, v, aspect)
}

/// Closest parameter `t` on 3D line `p0 + t * axis` to camera ray `ro + s * rd`.
fn closest_param_on_axis(p0: Vec3, axis: Vec3, ro: Vec3, rd: Vec3) -> Option<f32> {
    let a = axis.normalize_or_zero();
    let d = rd.normalize_or_zero();
    let w0 = p0 - ro;
    let b = a.dot(d);
    let denom = 1.0 - b * b;
    if denom.abs() < 1e-4 {
        return None;
    }
    let ad = a.dot(w0);
    let dd = d.dot(w0);
    Some((b * dd - ad) / denom)
}

fn dist_point_to_segment(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_sq();
    if len2 < 1e-4 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}
