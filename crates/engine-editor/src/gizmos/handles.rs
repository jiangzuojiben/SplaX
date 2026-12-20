//! Interactive Edit-mode 3D Manipulation Handles (analogous to Unity's `Handles`):
//! Translate axes/planes, Rotate rings, Scale axes/uniform handle, snapping, and Spline knot drag.

use crate::gizmos::drawer::{Projector, draw_arrow_2d};
use crate::i18n::t;
use engine_command::command::EngineCommand;
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_ecs::components::{EntityId, GlobalTransform, Name, Parent, Transform};
use engine_ecs::world::{EntityPatch, GameWorld};
use glam::{Mat4, Vec3};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum GizmoMode {
    #[default]
    Translate,
    Rotate,
    Scale,
}

impl GizmoMode {
    pub fn label(self) -> &'static str {
        match self {
            GizmoMode::Translate => t("gizmo.mode.move_w") /* Move (W) */,
            GizmoMode::Rotate => t("gizmo.mode.rotate_e") /* Rotate (E) */,
            GizmoMode::Scale => t("gizmo.mode.scale_r") /* Scale (R) */,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum GizmoSpace {
    #[default]
    World,
    Local,
}

impl GizmoSpace {
    pub fn label(self) -> &'static str {
        match self {
            GizmoSpace::World => t("gizmo.space.world") /* World */,
            GizmoSpace::Local => t("gizmo.space.local") /* Local */,
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            GizmoSpace::World => GizmoSpace::Local,
            GizmoSpace::Local => GizmoSpace::World,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GizmoSnapSettings {
    pub enabled: bool,
    pub grid_step: f32,
    pub angle_step_deg: f32,
    pub scale_step: f32,
    pub surface_snap: bool,
}

impl Default for GizmoSnapSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            grid_step: 0.25,
            angle_step_deg: 15.0,
            scale_step: 0.1,
            surface_snap: false,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GizmoHandle {
    Axis(usize),       // 0=X, 1=Y, 2=Z
    Plane(usize),      // 0=YZ (normal X), 1=XZ (normal Y), 2=XY (normal Z)
    RotateRing(usize), // 0=X, 1=Y, 2=Z
    UniformScale,
}

#[derive(Clone, Debug)]
pub struct GizmoDragState {
    pub entity_id: EntityId,
    pub mode: GizmoMode,
    pub handle: GizmoHandle,
    pub axis_world: Vec3,
    pub plane_u: Vec3,
    pub plane_v: Vec3,
    pub start_world_pos: Vec3,
    pub start_t: f32,
    pub start_plane_hit: Vec3,
    pub start_angle: f32,
    pub current_delta_deg: f32,
    pub start_pointer: egui::Pos2,
    pub base_transform: Transform,
    pub parent_inv: Mat4,
    pub parent_rot: glam::Quat,
}

pub struct GizmoFrameResult {
    /// True when a transform or spline handle is hovered or actively dragging, suppressing camera orbit/pick.
    pub consumed_pointer: bool,
}

/// Draw and interact with W/E/R Transform handles and Spline knot handles for `selected`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn interact_and_draw_handles(
    mode: GizmoMode,
    space: GizmoSpace,
    snap: &GizmoSnapSettings,
    drag_slot: &mut Option<GizmoDragState>,
    spline_drag_slot: &mut Option<(EntityId, usize, Vec3, Mat4)>,
    ui: &mut egui::Ui,
    viewport_rect: egui::Rect,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    world: &GameWorld,
    selected: Option<EntityId>,
    allow_translate_drag: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> GizmoFrameResult {
    let painter = ui.painter_at(viewport_rect);
    let proj = Projector::new(camera, viewport_rect, virt_size.0.max(1), virt_size.1.max(1));
    let mut consumed_pointer = false;

    // 1. Interactive 3D Spline Control-Point Dragging when a SplineComp entity is selected
    if let Some(sel_id) = selected {
        if allow_translate_drag {
            if let Some(e) = world.hecs_entity(sel_id) {
                if let Ok(sp_ref) = world.ecs.get::<&engine_curve::SplineComp>(e) {
                    let global = world
                        .ecs
                        .get::<&GlobalTransform>(e)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    let inv_global = global.inverse();
                    let pointer_pos = ui.input(|i| i.pointer.hover_pos());
                    let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
                    let primary_down = ui.input(|i| i.pointer.primary_down());

                    let mut hovered_knot: Option<usize> = None;
                    if let Some(pp) = pointer_pos {
                        if viewport_rect.contains(pp) {
                            let mut best = 10.0f32;
                            for (idx, cp) in sp_ref.spline.points.iter().enumerate() {
                                let wp = global.transform_point3(Vec3::from(cp.pos));
                                if let Some(p2) = proj.project(wp) {
                                    let d = pp.distance(p2);
                                    if d < best {
                                        best = d;
                                        hovered_knot = Some(idx);
                                    }
                                }
                            }
                        }
                    }

                    if spline_drag_slot.is_none() && drag_slot.is_none() && primary_pressed {
                        if let Some(kidx) = hovered_knot {
                            let view_n =
                                (camera.eye_position() - camera.target).normalize_or(Vec3::Z);
                            *spline_drag_slot = Some((sel_id, kidx, view_n, inv_global));
                        }
                    }

                    if let Some((drag_eid, kidx, plane_n, inv_m)) = *spline_drag_slot {
                        if !primary_down || drag_eid != sel_id || kidx >= sp_ref.spline.points.len()
                        {
                            *spline_drag_slot = None;
                        } else {
                            consumed_pointer = true;
                            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                            if let Some(pp) = ui.input(|i| i.pointer.interact_pos()) {
                                let (ro, rd) = pointer_ray(camera, viewport_rect, pp);
                                let knot_world = global
                                    .transform_point3(Vec3::from(sp_ref.spline.points[kidx].pos));
                                if let Some(hit_w) = ray_intersect_plane(ro, rd, knot_world, plane_n)
                                {
                                    let mut next_sp = (*sp_ref).clone();
                                    let mut local_p = inv_m.transform_point3(hit_w);
                                    if snap.enabled && snap.grid_step > 1e-4 {
                                        let s = snap.grid_step;
                                        local_p = Vec3::new(
                                            (local_p.x / s).round() * s,
                                            (local_p.y / s).round() * s,
                                            (local_p.z / s).round() * s,
                                        );
                                    }
                                    next_sp.spline.points[kidx].pos = local_p.to_array();
                                    commands_out.push((
                                        EngineCommand::PatchEntity {
                                            id: sel_id,
                                            patch: EntityPatch::default()
                                                .with_set("spline", &next_sp),
                                        },
                                        Some(format!("spline_knot:{}:{kidx}", sel_id.0)),
                                    ));
                                }
                            }
                        }
                    } else if let Some(kidx) = hovered_knot {
                        consumed_pointer = true;
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                        let wp = global.transform_point3(Vec3::from(sp_ref.spline.points[kidx].pos));
                        if let Some(p2) = proj.project(wp) {
                            painter.circle_stroke(
                                p2,
                                8.0,
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(255, 235, 85)),
                            );
                        }
                    }
                } else {
                    *spline_drag_slot = None;
                }
            }
        }
    } else {
        *spline_drag_slot = None;
    }

    // 2. Interactive W/E/R Transform Handles
    if let Some(sel_id) = selected {
        if let Some(e) = world.hecs_entity(sel_id) {
            let entity_name = world
                .ecs
                .get::<&Name>(e)
                .map(|n| n.0.clone())
                .unwrap_or_else(|_| format!("Entity_{}", sel_id.0));
            let base_transform = world
                .ecs
                .get::<&Transform>(e)
                .map(|t| *t)
                .unwrap_or_default();
            let global = world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            let world_pos = global.transform_point3(Vec3::ZERO);

            let entity_rot_world = {
                let (_, r, _) = global.to_scale_rotation_translation();
                if r.is_finite() && r.length_squared() > 0.5 {
                    r.normalize()
                } else {
                    glam::Quat::IDENTITY
                }
            };
            let axis_basis = match space {
                GizmoSpace::World => glam::Quat::IDENTITY,
                GizmoSpace::Local => entity_rot_world,
            };

            // Floating badge above selected entity
            if let Some(p2) = proj.project(world_pos + Vec3::Y * 0.45) {
                let status_tag = if !world.is_effective_active(sel_id) {
                    " [OFF]"
                } else {
                    ""
                };
                painter.text(
                    p2 + egui::vec2(0.0, -10.0),
                    egui::Align2::CENTER_BOTTOM,
                    format!("#{} {}{}", sel_id.0, entity_name, status_tag),
                    egui::FontId::proportional(11.5),
                    egui::Color32::from_rgb(245, 248, 255),
                );
            }

            let axis_len = match camera.projection {
                ProjectionMode::Orthographic => (camera.ortho_half_height * 0.30).clamp(0.3, 3.0),
                ProjectionMode::Perspective => {
                    ((world_pos - camera.eye_position()).length() * 0.16).clamp(0.3, 3.0)
                }
            };

            let axes = [
                (axis_basis * Vec3::X, egui::Color32::from_rgb(240, 82, 82), "X"),
                (axis_basis * Vec3::Y, egui::Color32::from_rgb(82, 230, 120), "Y"),
                (axis_basis * Vec3::Z, egui::Color32::from_rgb(88, 158, 255), "Z"),
            ];
            let plane_defs = [
                (0usize, 1usize, 2usize, egui::Color32::from_rgb(240, 82, 82)),
                (1usize, 0usize, 2usize, egui::Color32::from_rgb(82, 230, 120)),
                (2usize, 0usize, 1usize, egui::Color32::from_rgb(88, 158, 255)),
            ];

            let pointer_pos = ui.input(|i| i.pointer.hover_pos());
            let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
            let primary_down = ui.input(|i| i.pointer.primary_down());
            let snap_active =
                snap.enabled || ui.input(|i| i.modifiers.ctrl || i.modifiers.command);

            let mut hovered_handle: Option<GizmoHandle> = None;
            if allow_translate_drag {
                if let (Some(pp), Some(o2)) = (pointer_pos, proj.project(world_pos)) {
                    if viewport_rect.contains(pp) {
                        match mode {
                            GizmoMode::Translate => {
                                let p_lo = axis_len * 0.24;
                                let p_hi = axis_len * 0.48;
                                for &(n_idx, u_idx, v_idx, _) in &plane_defs {
                                    let u_dir = axes[u_idx].0;
                                    let v_dir = axes[v_idx].0;
                                    let c3 = world_pos + (u_dir + v_dir) * ((p_lo + p_hi) * 0.5);
                                    if let Some(c2) = proj.project(c3) {
                                        if pp.distance(c2) < 11.0 {
                                            hovered_handle = Some(GizmoHandle::Plane(n_idx));
                                            break;
                                        }
                                    }
                                }
                                if hovered_handle.is_none() {
                                    let mut best_d = 12.0f32;
                                    for (idx, (dir, _, _)) in axes.iter().enumerate() {
                                        if let Some(t2) = proj.project(world_pos + *dir * axis_len)
                                        {
                                            let d = dist_point_to_segment(pp, o2, t2);
                                            if d < best_d {
                                                best_d = d;
                                                hovered_handle = Some(GizmoHandle::Axis(idx));
                                            }
                                        }
                                    }
                                }
                            }
                            GizmoMode::Rotate => {
                                let ring_r = axis_len * 0.88;
                                let mut best_d = 11.0f32;
                                for idx in 0..3 {
                                    let u_dir = axes[(idx + 1) % 3].0;
                                    let v_dir = axes[(idx + 2) % 3].0;
                                    let segs = 36usize;
                                    let mut prev: Option<egui::Pos2> = None;
                                    for s in 0..=segs {
                                        let a = s as f32 / segs as f32 * std::f32::consts::TAU;
                                        let p3 = world_pos
                                            + (u_dir * a.cos() + v_dir * a.sin()) * ring_r;
                                        let cur = proj.project(p3);
                                        if let (Some(a2), Some(b2)) = (prev, cur) {
                                            let d = dist_point_to_segment(pp, a2, b2);
                                            if d < best_d {
                                                best_d = d;
                                                hovered_handle =
                                                    Some(GizmoHandle::RotateRing(idx));
                                            }
                                        }
                                        prev = cur;
                                    }
                                }
                            }
                            GizmoMode::Scale => {
                                if pp.distance(o2) < 11.0 {
                                    hovered_handle = Some(GizmoHandle::UniformScale);
                                } else {
                                    let mut best_d = 12.0f32;
                                    for (idx, (dir, _, _)) in axes.iter().enumerate() {
                                        if let Some(t2) = proj.project(world_pos + *dir * axis_len)
                                        {
                                            let d = dist_point_to_segment(pp, o2, t2);
                                            if d < best_d {
                                                best_d = d;
                                                hovered_handle = Some(GizmoHandle::Axis(idx));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Start drag
            if allow_translate_drag && drag_slot.is_none() && primary_pressed {
                if let (Some(handle), Some(pp)) = (hovered_handle, pointer_pos) {
                    let (ro, rd) = pointer_ray(camera, viewport_rect, pp);
                    let parent_global = world
                        .ecs
                        .get::<&Parent>(e)
                        .ok()
                        .and_then(|p| world.hecs_entity(p.0))
                        .and_then(|pe| world.ecs.get::<&GlobalTransform>(pe).ok().map(|g| g.0))
                        .unwrap_or(Mat4::IDENTITY);
                    let parent_inv = parent_global.inverse();
                    let (_, parent_rot, _) = parent_global.to_scale_rotation_translation();
                    let parent_rot = if parent_rot.is_finite() && parent_rot.length_squared() > 0.5
                    {
                        parent_rot.normalize()
                    } else {
                        glam::Quat::IDENTITY
                    };

                    match handle {
                        GizmoHandle::Axis(idx) => {
                            let axis_world = axes[idx].0;
                            if let Some(t0) = closest_param_on_axis(world_pos, axis_world, ro, rd) {
                                *drag_slot = Some(GizmoDragState {
                                    entity_id: sel_id,
                                    mode,
                                    handle,
                                    axis_world,
                                    plane_u: Vec3::ZERO,
                                    plane_v: Vec3::ZERO,
                                    start_world_pos: world_pos,
                                    start_t: t0,
                                    start_plane_hit: world_pos,
                                    start_angle: 0.0,
                                    current_delta_deg: 0.0,
                                    start_pointer: pp,
                                    base_transform,
                                    parent_inv,
                                    parent_rot,
                                });
                            }
                        }
                        GizmoHandle::Plane(n_idx) => {
                            let (_, u_idx, v_idx, _) = plane_defs[n_idx];
                            let plane_n = axes[n_idx].0;
                            if let Some(hit0) = ray_intersect_plane(ro, rd, world_pos, plane_n) {
                                *drag_slot = Some(GizmoDragState {
                                    entity_id: sel_id,
                                    mode,
                                    handle,
                                    axis_world: plane_n,
                                    plane_u: axes[u_idx].0,
                                    plane_v: axes[v_idx].0,
                                    start_world_pos: world_pos,
                                    start_t: 0.0,
                                    start_plane_hit: hit0,
                                    start_angle: 0.0,
                                    current_delta_deg: 0.0,
                                    start_pointer: pp,
                                    base_transform,
                                    parent_inv,
                                    parent_rot,
                                });
                            }
                        }
                        GizmoHandle::RotateRing(idx) => {
                            let axis_world = axes[idx].0;
                            let u_dir = axes[(idx + 1) % 3].0;
                            let v_dir = axes[(idx + 2) % 3].0;
                            let start_angle = ray_intersect_plane(ro, rd, world_pos, axis_world)
                                .map(|hit| {
                                    let rel = hit - world_pos;
                                    rel.dot(v_dir).atan2(rel.dot(u_dir))
                                })
                                .unwrap_or(0.0);
                            *drag_slot = Some(GizmoDragState {
                                entity_id: sel_id,
                                mode: GizmoMode::Rotate,
                                handle,
                                axis_world,
                                plane_u: u_dir,
                                plane_v: v_dir,
                                start_world_pos: world_pos,
                                start_t: 0.0,
                                start_plane_hit: world_pos,
                                start_angle,
                                current_delta_deg: 0.0,
                                start_pointer: pp,
                                base_transform,
                                parent_inv,
                                parent_rot,
                            });
                        }
                        GizmoHandle::UniformScale => {
                            *drag_slot = Some(GizmoDragState {
                                entity_id: sel_id,
                                mode: GizmoMode::Scale,
                                handle,
                                axis_world: Vec3::ONE,
                                plane_u: Vec3::ZERO,
                                plane_v: Vec3::ZERO,
                                start_world_pos: world_pos,
                                start_t: 0.0,
                                start_plane_hit: world_pos,
                                start_angle: 0.0,
                                current_delta_deg: 0.0,
                                start_pointer: pp,
                                base_transform,
                                parent_inv,
                                parent_rot,
                            });
                        }
                    }
                }
            }

            // Continue active drag
            let mut active_handle: Option<GizmoHandle> = None;
            let mut active_drag_angle_info: Option<(usize, f32, f32)> = None;
            if let Some(ref mut drag) = *drag_slot {
                if !primary_down || !allow_translate_drag || drag.entity_id != sel_id {
                    *drag_slot = None;
                } else {
                    active_handle = Some(drag.handle);
                    consumed_pointer = true;
                    if let Some(pp) = ui.input(|i| i.pointer.interact_pos()) {
                        let (ro, rd) = pointer_ray(camera, viewport_rect, pp);
                        let mut next_tr = drag.base_transform;
                        let mut mutated = false;
                        match (drag.mode, drag.handle) {
                            (GizmoMode::Translate, GizmoHandle::Axis(_)) => {
                                if let Some(cur_t) = closest_param_on_axis(
                                    drag.start_world_pos,
                                    drag.axis_world,
                                    ro,
                                    rd,
                                ) {
                                    let mut delta_t = cur_t - drag.start_t;
                                    if snap_active && snap.grid_step > 1e-4 {
                                        delta_t =
                                            (delta_t / snap.grid_step).round() * snap.grid_step;
                                    }
                                    let delta_world = drag.axis_world * delta_t;
                                    let delta_local =
                                        drag.parent_inv.transform_vector3(delta_world);
                                    next_tr.pos = (Vec3::from(drag.base_transform.pos)
                                        + delta_local)
                                        .to_array();
                                    mutated = true;
                                }
                            }
                            (GizmoMode::Translate, GizmoHandle::Plane(_)) => {
                                if let Some(hit) = ray_intersect_plane(
                                    ro,
                                    rd,
                                    drag.start_world_pos,
                                    drag.axis_world,
                                ) {
                                    let mut delta_world = hit - drag.start_plane_hit;
                                    if snap_active && snap.grid_step > 1e-4 {
                                        let s = snap.grid_step;
                                        let du = (delta_world.dot(drag.plane_u) / s).round() * s;
                                        let dv = (delta_world.dot(drag.plane_v) / s).round() * s;
                                        delta_world = drag.plane_u * du + drag.plane_v * dv;
                                    }
                                    let delta_local =
                                        drag.parent_inv.transform_vector3(delta_world);
                                    next_tr.pos = (Vec3::from(drag.base_transform.pos)
                                        + delta_local)
                                        .to_array();
                                    mutated = true;
                                }
                            }
                            (GizmoMode::Rotate, GizmoHandle::RotateRing(idx)) => {
                                let mut delta_rad = if let Some(hit) = ray_intersect_plane(
                                    ro,
                                    rd,
                                    drag.start_world_pos,
                                    drag.axis_world,
                                ) {
                                    let rel = hit - drag.start_world_pos;
                                    let cur_angle = rel.dot(drag.plane_v).atan2(rel.dot(drag.plane_u));
                                    let mut d = cur_angle - drag.start_angle;
                                    while d > std::f32::consts::PI {
                                        d -= std::f32::consts::TAU;
                                    }
                                    while d < -std::f32::consts::PI {
                                        d += std::f32::consts::TAU;
                                    }
                                    d
                                } else {
                                    (pp.x - drag.start_pointer.x) * 0.012
                                };
                                if snap_active && snap.angle_step_deg > 1e-3 {
                                    let step_rad = snap.angle_step_deg.to_radians();
                                    delta_rad = (delta_rad / step_rad).round() * step_rad;
                                }
                                drag.current_delta_deg = delta_rad.to_degrees();
                                active_drag_angle_info = Some((idx, drag.start_angle, delta_rad));
                                let base_q = glam::Quat::from_euler(
                                    glam::EulerRot::YXZ,
                                    drag.base_transform.rot_deg[1].to_radians(),
                                    drag.base_transform.rot_deg[0].to_radians(),
                                    drag.base_transform.rot_deg[2].to_radians(),
                                );
                                let local_axis = (drag.parent_rot.inverse() * drag.axis_world)
                                    .normalize_or(Vec3::Y);
                                let new_q =
                                    (glam::Quat::from_axis_angle(local_axis, delta_rad) * base_q)
                                        .normalize();
                                let (ry, rx, rz) = new_q.to_euler(glam::EulerRot::YXZ);
                                next_tr.rot_deg =
                                    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()];
                                mutated = true;
                            }
                            (GizmoMode::Scale, GizmoHandle::Axis(idx)) => {
                                if let Some(cur_t) = closest_param_on_axis(
                                    drag.start_world_pos,
                                    drag.axis_world,
                                    ro,
                                    rd,
                                ) {
                                    let mut factor = (1.0
                                        + (cur_t - drag.start_t) / axis_len.max(0.25))
                                    .clamp(0.05, 25.0);
                                    if snap_active && snap.scale_step > 1e-4 {
                                        factor = (factor / snap.scale_step).round().max(1.0)
                                            * snap.scale_step;
                                    }
                                    next_tr.scale[idx] =
                                        (drag.base_transform.scale[idx] * factor).clamp(0.02, 100.0);
                                    mutated = true;
                                }
                            }
                            (GizmoMode::Scale, GizmoHandle::UniformScale) => {
                                let dx =
                                    (pp.x - drag.start_pointer.x) - (pp.y - drag.start_pointer.y);
                                let mut factor = (1.0 + dx * 0.006).clamp(0.05, 25.0);
                                if snap_active && snap.scale_step > 1e-4 {
                                    factor = (factor / snap.scale_step).round().max(1.0)
                                        * snap.scale_step;
                                }
                                for k in 0..3 {
                                    next_tr.scale[k] =
                                        (drag.base_transform.scale[k] * factor).clamp(0.02, 100.0);
                                }
                                mutated = true;
                            }
                            _ => {}
                        }
                        if mutated {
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
            } else if hovered_handle.is_some() {
                consumed_pointer = true;
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
            }

            if active_handle.is_some() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            }

            // Render active W/E/R gizmo handles
            if let Some(o2) = proj.project(world_pos) {
                match mode {
                    GizmoMode::Translate => {
                        let p_lo = axis_len * 0.24;
                        let p_hi = axis_len * 0.48;
                        for &(n_idx, u_idx, v_idx, base_col) in &plane_defs {
                            let u_dir = axes[u_idx].0;
                            let v_dir = axes[v_idx].0;
                            let h = GizmoHandle::Plane(n_idx);
                            let hi = active_handle == Some(h) || hovered_handle == Some(h);
                            if let (Some(a), Some(b), Some(c), Some(d)) = (
                                proj.project(world_pos + u_dir * p_lo + v_dir * p_lo),
                                proj.project(world_pos + u_dir * p_hi + v_dir * p_lo),
                                proj.project(world_pos + u_dir * p_hi + v_dir * p_hi),
                                proj.project(world_pos + u_dir * p_lo + v_dir * p_hi),
                            ) {
                                let fill = if hi {
                                    egui::Color32::from_rgba_unmultiplied(255, 235, 85, 130)
                                } else {
                                    egui::Color32::from_rgba_unmultiplied(
                                        base_col.r(),
                                        base_col.g(),
                                        base_col.b(),
                                        65,
                                    )
                                };
                                let stroke = egui::Stroke::new(
                                    if hi { 1.8 } else { 1.1 },
                                    if hi {
                                        egui::Color32::from_rgb(255, 235, 85)
                                    } else {
                                        base_col
                                    },
                                );
                                painter.add(egui::Shape::convex_polygon(
                                    vec![a, b, c, d],
                                    fill,
                                    stroke,
                                ));
                            }
                        }
                        for (idx, (dir, base_col, label)) in axes.iter().enumerate() {
                            let h = GizmoHandle::Axis(idx);
                            let hi = active_handle == Some(h) || hovered_handle == Some(h);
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
                    GizmoMode::Rotate => {
                        let ring_r = axis_len * 0.88;
                        for (idx, (_, base_col, _)) in axes.iter().enumerate() {
                            let h = GizmoHandle::RotateRing(idx);
                            let hi = active_handle == Some(h) || hovered_handle == Some(h);
                            let col = if hi {
                                egui::Color32::from_rgb(255, 235, 85)
                            } else {
                                *base_col
                            };
                            let stroke = egui::Stroke::new(if hi { 3.0 } else { 1.8 }, col);
                            let u_dir = axes[(idx + 1) % 3].0;
                            let v_dir = axes[(idx + 2) % 3].0;
                            let segs = 40usize;
                            let mut prev: Option<egui::Pos2> = None;
                            for s in 0..=segs {
                                let a = s as f32 / segs as f32 * std::f32::consts::TAU;
                                let p3 =
                                    world_pos + (u_dir * a.cos() + v_dir * a.sin()) * ring_r;
                                let cur = proj.project(p3);
                                if let (Some(a2), Some(b2)) = (prev, cur) {
                                    painter.line_segment([a2, b2], stroke);
                                }
                                prev = cur;
                            }
                            if let Some((a_idx, start_a, delta_rad)) = active_drag_angle_info {
                                if a_idx == idx && delta_rad.abs() > 1e-3 {
                                    let steps = 16usize;
                                    let mut pts = vec![o2];
                                    for k in 0..=steps {
                                        let a = start_a + delta_rad * (k as f32 / steps as f32);
                                        let p3 = world_pos
                                            + (u_dir * a.cos() + v_dir * a.sin()) * ring_r;
                                        if let Some(p2) = proj.project(p3) {
                                            pts.push(p2);
                                        }
                                    }
                                    if pts.len() >= 3 {
                                        painter.add(egui::Shape::line(
                                            pts,
                                            egui::Stroke::new(
                                                2.2,
                                                egui::Color32::from_rgb(255, 235, 85),
                                            ),
                                        ));
                                    }
                                    painter.text(
                                        o2 + egui::vec2(0.0, -24.0),
                                        egui::Align2::CENTER_BOTTOM,
                                        format!("{:+.1}°", delta_rad.to_degrees()),
                                        egui::FontId::monospace(12.0),
                                        egui::Color32::from_rgb(255, 235, 85),
                                    );
                                }
                            }
                        }
                        painter.circle_filled(o2, 3.0, egui::Color32::WHITE);
                    }
                    GizmoMode::Scale => {
                        for (idx, (dir, base_col, label)) in axes.iter().enumerate() {
                            let h = GizmoHandle::Axis(idx);
                            let hi = active_handle == Some(h) || hovered_handle == Some(h);
                            let col = if hi {
                                egui::Color32::from_rgb(255, 235, 85)
                            } else {
                                *base_col
                            };
                            let stroke_w = if hi { 3.2 } else { 2.1 };
                            if let Some(t2) = proj.project(world_pos + *dir * axis_len) {
                                painter.line_segment([o2, t2], egui::Stroke::new(stroke_w, col));
                                let box_r = if hi { 5.5 } else { 4.2 };
                                painter.rect_filled(
                                    egui::Rect::from_center_size(
                                        t2,
                                        egui::vec2(box_r * 2.0, box_r * 2.0),
                                    ),
                                    1.5,
                                    col,
                                );
                                painter.text(
                                    t2 + (t2 - o2).normalized() * 12.0,
                                    egui::Align2::CENTER_CENTER,
                                    *label,
                                    egui::FontId::monospace(11.0),
                                    col,
                                );
                            }
                        }
                        let uni_hi = active_handle == Some(GizmoHandle::UniformScale)
                            || hovered_handle == Some(GizmoHandle::UniformScale);
                        let uni_col = if uni_hi {
                            egui::Color32::from_rgb(255, 235, 85)
                        } else {
                            egui::Color32::WHITE
                        };
                        painter.rect_filled(
                            egui::Rect::from_center_size(o2, egui::vec2(10.0, 10.0)),
                            2.0,
                            uni_col,
                        );
                    }
                }
            }
        }
    } else {
        *drag_slot = None;
    }

    GizmoFrameResult { consumed_pointer }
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

/// Ray-plane intersection returning world hit point (`None` when nearly parallel or behind ray).
pub(crate) fn ray_intersect_plane(
    ro: Vec3,
    rd: Vec3,
    plane_origin: Vec3,
    plane_normal: Vec3,
) -> Option<Vec3> {
    let denom = rd.dot(plane_normal);
    if denom.abs() < 1e-4 {
        return None;
    }
    let t = (plane_origin - ro).dot(plane_normal) / denom;
    if t.is_finite() && t > 1e-4 {
        Some(ro + rd * t)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase4_gizmo_modes_space_snap_and_plane_intersection() {
        let mode = GizmoMode::default();
        let mut space = GizmoSpace::default();
        let snap = GizmoSnapSettings::default();
        assert_eq!(mode, GizmoMode::Translate);
        assert_eq!(space, GizmoSpace::World);
        space = space.toggle();
        assert_eq!(space, GizmoSpace::Local);
        assert!(snap.grid_step > 0.0 && snap.angle_step_deg > 0.0);

        let hit = ray_intersect_plane(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::ZERO,
            Vec3::Y,
        )
        .expect("vertical ray should hit XZ plane");
        assert!((hit - Vec3::ZERO).length() < 1e-4);
        assert!(ray_intersect_plane(Vec3::Y, Vec3::X, Vec3::ZERO, Vec3::Y).is_none());
    }
}
