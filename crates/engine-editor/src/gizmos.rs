use engine_anim::SkeletonComp;
use engine_command::command::EngineCommand;
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_ecs::components::{
    CameraComp, ClothPinMode, ClothSheetComp, DirectionalLightComp, EntityId, ForceFieldComp,
    ForceFieldKind, GlobalTransform, MpmBodyComp, MpmMaterialKind, Parent, ParticleVolumeComp,
    ProceduralSdfComp, SpriteExtrudeComp, Transform,
};
use engine_ecs::world::{EntityPatch, GameWorld};
use engine_splat::sdf::{CsgOp, bounds_with_modifiers};
use glam::{Mat4, Vec3};
use std::collections::HashMap;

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
        skip_camera_entity: Option<EntityId>,
        edit_preview_bones: &HashMap<EntityId, Vec<Mat4>>,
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
            if let Ok(sdf) = world.ecs.get::<&ProceduralSdfComp>(e) {
                let is_sub = matches!(sdf.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. });
                if is_sel || (self.visibility == GizmoVisibility::All && is_sub) {
                    let ext = bounds_with_modifiers(&sdf.shape, &sdf.modifiers);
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

            // 2D Pixel Art SpriteExtrudeComp wireframe bounds when selected (bottom at local y = 0)
            if is_sel {
                if let Ok(se) = world.ecs.get::<&SpriteExtrudeComp>(e) {
                    let ps = if se.pixel_size.is_finite() {
                        se.pixel_size.clamp(0.01, 1.0)
                    } else {
                        0.09
                    };
                    let depth_layers = match se.profile {
                        engine_splat::sprite_extrude::SpriteExtrudeProfile::Flat { depth_layers }
                        | engine_splat::sprite_extrude::SpriteExtrudeProfile::Beveled {
                            depth_layers,
                            ..
                        } => depth_layers.clamp(1, 32),
                        engine_splat::sprite_extrude::SpriteExtrudeProfile::Inflated {
                            max_depth_layers,
                            ..
                        }
                        | engine_splat::sprite_extrude::SpriteExtrudeProfile::Heightmap {
                            max_depth_layers,
                            ..
                        } => max_depth_layers.clamp(1, 32),
                    } as f32;
                    let ext = Vec3::new(ps * 8.0, ps * 8.0, ps * (depth_layers * 0.5).max(0.5));
                    let center_m = global * Mat4::from_translation(Vec3::new(0.0, ps * 8.0, 0.0));
                    let col = if active {
                        egui::Color32::from_rgb(255, 200, 95)
                    } else {
                        egui::Color32::from_rgba_unmultiplied(140, 145, 160, 130)
                    };
                    draw_obb_wireframe(&painter, &proj, center_m, ext, col, 1.5);
                }
            }

            // ParticleVolume box (when selected, or faint in `All` mode)
            if let Ok(pv) = world.ecs.get::<&ParticleVolumeComp>(e) {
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
                        Vec3::from(pv.half_extents),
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

            // DirectionalLightComp: golden sun disc + parallel light-travel rays along local -Z
            if let Ok(dl) = world.ecs.get::<&DirectionalLightComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_directional_light_gizmo(&painter, &proj, global, &dl, is_sel, active);
                }
            }

            // CameraComp: wireframe frustum pyramid (Perspective) or ortho view box along local -Z
            if let Ok(cc) = world.ecs.get::<&CameraComp>(e) {
                if skip_camera_entity != Some(id)
                    && (is_sel || self.visibility == GizmoVisibility::All)
                {
                    draw_camera_frustum_gizmo(&painter, &proj, global, &cc, is_sel, active);
                }
            }

            // SkeletonComp: 3D bone hierarchy lines, spring highlights, socket diamonds & IK crosshairs
            if let Ok(sk) = world.ecs.get::<&SkeletonComp>(e) {
                if sk.show_gizmos && (is_sel || self.visibility == GizmoVisibility::All) {
                    let preview_override = edit_preview_bones.get(&id).map(|v| v.as_slice());
                    draw_skeleton_gizmo(
                        &painter,
                        &proj,
                        global,
                        &sk,
                        preview_override,
                        is_sel,
                        active,
                    );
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
        if !world_pos.is_finite() {
            return None;
        }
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

fn draw_directional_light_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    light: &DirectionalLightComp,
    selected: bool,
    active: bool,
) {
    let origin = global.transform_point3(Vec3::ZERO);
    let ray_dir = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
    let ray_dir = if ray_dir.length_squared() > 1e-4 {
        ray_dir
    } else {
        Vec3::NEG_Y
    };
    let right = global.transform_vector3(Vec3::X).normalize_or_zero();
    let up = global.transform_vector3(Vec3::Y).normalize_or_zero();

    let alpha = if !active || !light.enabled {
        90
    } else if selected {
        255
    } else {
        175
    };
    let col = egui::Color32::from_rgba_unmultiplied(
        (light.color[0].clamp(0.25, 1.0) * 255.0).round() as u8,
        (light.color[1].clamp(0.25, 1.0) * 240.0).round() as u8,
        (light.color[2].clamp(0.15, 1.0) * 210.0).round() as u8,
        alpha,
    );
    let width = if selected { 2.0 } else { 1.2 };

    if let Some(c2) = proj.project(origin) {
        painter.circle_stroke(c2, if selected { 7.5 } else { 5.5 }, egui::Stroke::new(width, col));
    }
    let ray_len = 1.15;
    let ring_r = 0.24;
    proj.arrow(painter, origin, origin + ray_dir * ray_len, col, width);
    for i in 0..4 {
        let a = (i as f32) * std::f32::consts::FRAC_PI_2;
        let off = (right * a.cos() + up * a.sin()) * ring_r;
        proj.arrow(
            painter,
            origin + off,
            origin + off + ray_dir * (ray_len * 0.78),
            col,
            width * 0.8,
        );
    }
}

fn draw_camera_frustum_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    cam: &CameraComp,
    selected: bool,
    active: bool,
) {
    let alpha = if !active {
        80
    } else if selected {
        255
    } else {
        155
    };
    let col = if cam.is_primary {
        egui::Color32::from_rgba_unmultiplied(90, 235, 255, alpha)
    } else {
        egui::Color32::from_rgba_unmultiplied(185, 200, 225, alpha)
    };
    let width = if selected { 1.8 } else { 1.1 };

    let aspect = 16.0 / 10.0;
    let near_d = 0.28f32;
    let far_d = 1.35f32;
    let (nh, fh) = match cam.projection {
        ProjectionMode::Orthographic => {
            let h = (cam.ortho_half_height * 0.22).clamp(0.25, 0.9);
            (h, h)
        }
        ProjectionMode::Perspective => {
            let t = (cam.fov_y_deg.clamp(15.0, 100.0).to_radians() * 0.5).tan();
            (near_d * t, far_d * t)
        }
    };
    let nw = nh * aspect;
    let fw = fh * aspect;

    let origin = global.transform_point3(Vec3::ZERO);
    // Construct an orthonormal unscaled basis via Gram-Schmidt so non-unit / sheared parent scale never distorts the wireframe!
    let mut fwd = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
    if fwd.length_squared() < 1e-4 {
        fwd = Vec3::NEG_Z;
    }
    let mut up = global.transform_vector3(Vec3::Y).normalize_or_zero();
    let mut right = fwd.cross(up).normalize_or_zero();
    if right.length_squared() < 1e-4 {
        right = fwd.cross(Vec3::X).normalize_or_zero();
    }
    up = right.cross(fwd).normalize_or_zero();
    let unscaled = Mat4::from_cols(
        right.extend(0.0),
        up.extend(0.0),
        (-fwd).extend(0.0),
        origin.extend(1.0),
    );
    let corners_n = [
        unscaled.transform_point3(Vec3::new(-nw, -nh, -near_d)),
        unscaled.transform_point3(Vec3::new(nw, -nh, -near_d)),
        unscaled.transform_point3(Vec3::new(nw, nh, -near_d)),
        unscaled.transform_point3(Vec3::new(-nw, nh, -near_d)),
    ];
    let corners_f = [
        unscaled.transform_point3(Vec3::new(-fw, -fh, -far_d)),
        unscaled.transform_point3(Vec3::new(fw, -fh, -far_d)),
        unscaled.transform_point3(Vec3::new(fw, fh, -far_d)),
        unscaled.transform_point3(Vec3::new(-fw, fh, -far_d)),
    ];

    let stroke = egui::Stroke::new(width, col);
    let thin_stroke = egui::Stroke::new(width * 0.75, col);
    for i in 0..4 {
        let j = (i + 1) % 4;
        proj.line(painter, corners_n[i], corners_n[j], stroke);
        proj.line(painter, corners_f[i], corners_f[j], stroke);
        proj.line(painter, corners_n[i], corners_f[i], stroke);
        proj.line(painter, origin, corners_n[i], thin_stroke);
    }
    // Up-indicator triangle on top edge of far plane
    let top_l = unscaled.transform_point3(Vec3::new(-fw * 0.35, fh, -far_d));
    let top_r = unscaled.transform_point3(Vec3::new(fw * 0.35, fh, -far_d));
    let top_tip = unscaled.transform_point3(Vec3::new(0.0, fh + fh * 0.35, -far_d));
    proj.line(painter, top_l, top_tip, stroke);
    proj.line(painter, top_r, top_tip, stroke);
}

fn draw_skeleton_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    sk: &SkeletonComp,
    preview_bones: Option<&[Mat4]>,
    selected: bool,
    active: bool,
) {
    let bone_count = sk.rig.bones.len();
    if bone_count == 0 {
        return;
    }

    // Resolve world-space bone matrices without mutating ECS:
    // Priority: Edit scrub preview override -> live Play world_bones -> fresh rest-pose bind matrices.
    let owned_fallback;
    let world_bones: &[Mat4] = if let Some(pb) = preview_bones {
        if pb.len() == bone_count {
            pb
        } else {
            let mut tmp = sk.clone();
            tmp.refresh_rest_world_bones(global);
            owned_fallback = tmp.world_bones;
            &owned_fallback
        }
    } else if active && sk.world_bones.len() == bone_count && sk.runtime_initialized {
        &sk.world_bones
    } else {
        let mut tmp = sk.clone();
        tmp.refresh_rest_world_bones(global);
        owned_fallback = tmp.world_bones;
        &owned_fallback
    };

    let alpha = if !active {
        70
    } else if selected {
        245
    } else {
        145
    };
    let bone_col = if selected {
        egui::Color32::from_rgba_unmultiplied(90, 235, 255, alpha)
    } else {
        egui::Color32::from_rgba_unmultiplied(110, 195, 230, alpha)
    };
    let spring_col = egui::Color32::from_rgba_unmultiplied(235, 115, 255, alpha);
    let joint_col = if selected {
        egui::Color32::from_rgba_unmultiplied(255, 220, 85, alpha)
    } else {
        egui::Color32::from_rgba_unmultiplied(185, 225, 245, alpha)
    };
    let socket_col = egui::Color32::from_rgba_unmultiplied(95, 245, 145, alpha);
    let ik_col = egui::Color32::from_rgba_unmultiplied(255, 160, 65, alpha);

    // 1. Draw parent -> child bone segments
    for (i, bone) in sk.rig.bones.iter().enumerate() {
        let p_cur = world_bones[i].transform_point3(Vec3::ZERO);
        if let Some(pi) = bone.parent {
            if let Some(parent_mat) = world_bones.get(pi) {
                let p_par = parent_mat.transform_point3(Vec3::ZERO);
                let col = if bone.spring.is_some() {
                    spring_col
                } else {
                    bone_col
                };
                let width = if selected { 2.0 } else { 1.25 };
                proj.line(painter, p_par, p_cur, egui::Stroke::new(width, col));
            }
        }
        // Joint node dot
        if let Some(j2) = proj.project(p_cur) {
            let r = if bone.parent.is_none() {
                if selected { 4.8 } else { 3.5 }
            } else if selected {
                3.4
            } else {
                2.4
            };
            let fill = if bone.spring.is_some() {
                spring_col
            } else {
                joint_col
            };
            painter.circle_filled(j2, r, fill);
        }
    }

    // 2. Draw named sockets as green diamonds (+ label when selected)
    for sock in &sk.rig.sockets {
        if let Some(m) = sk.rig.resolve_bone_or_socket_world(&sock.name, world_bones) {
            let sp = m.transform_point3(Vec3::ZERO);
            if let Some(s2) = proj.project(sp) {
                let r = if selected { 5.0 } else { 3.5 };
                let pts = vec![
                    egui::pos2(s2.x, s2.y - r),
                    egui::pos2(s2.x + r, s2.y),
                    egui::pos2(s2.x, s2.y + r),
                    egui::pos2(s2.x - r, s2.y),
                ];
                painter.add(egui::Shape::convex_polygon(
                    pts,
                    socket_col,
                    egui::Stroke::new(1.0, egui::Color32::from_rgb(15, 25, 20)),
                ));
                if selected {
                    painter.text(
                        s2 + egui::vec2(6.0, -5.0),
                        egui::Align2::LEFT_CENTER,
                        &sock.name,
                        egui::FontId::proportional(10.0),
                        socket_col,
                    );
                }
            }
        }
    }

    // 3. Draw enabled Two-Bone IK target crosshairs (and optional pole vector guide)
    for ik in &sk.ik_targets {
        if !ik.enabled || !ik.weight.is_finite() || ik.weight <= 1e-4 {
            continue;
        }
        let target = Vec3::from(ik.target_world);
        if let Some(t2) = proj.project(target) {
            let r = 6.0;
            let stroke = egui::Stroke::new(1.6, ik_col);
            painter.line_segment([egui::pos2(t2.x - r, t2.y), egui::pos2(t2.x + r, t2.y)], stroke);
            painter.line_segment([egui::pos2(t2.x, t2.y - r), egui::pos2(t2.x, t2.y + r)], stroke);
            painter.circle_stroke(t2, r * 0.7, stroke);
            if selected {
                painter.text(
                    t2 + egui::vec2(7.0, -6.0),
                    egui::Align2::LEFT_CENTER,
                    format!("IK:{}", ik.name),
                    egui::FontId::proportional(10.0),
                    ik_col,
                );
            }
        }
        if let Some(pole) = ik.pole_world {
            let p3 = Vec3::from(pole);
            if let Some(p2) = proj.project(p3) {
                painter.circle_stroke(p2, 3.5, egui::Stroke::new(1.1, ik_col));
            }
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
