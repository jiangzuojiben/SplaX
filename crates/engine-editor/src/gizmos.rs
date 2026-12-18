use crate::i18n::{t, tf};
use engine_anim::SkeletonComp;
use engine_audio::{AudioListenerComp, AudioRoomComp, AudioRoomShape, AudioSourceComp};
use engine_command::command::EngineCommand;
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_ecs::components::{
    AreaLightShape, CameraComp, ClothPinMode, ClothSheetComp, DirectionalLightComp, EntityId,
    ForceFieldComp, ForceFieldKind, GlobalTransform, MpmBodyComp, MpmMaterialKind, Name, Parent,
    ParticleVolumeComp, RectLightComp, Transform,
};
use engine_ecs::world::{EntityPatch, GameWorld};
use engine_gameplay::{
    CharacterControllerComp, NavAgentComp, NavGoal, NavGridComp, TriggerShape, TriggerVolumeComp,
};
use engine_splat::ProceduralSdfComp;
use engine_splat::sdf::{CsgOp, bounds_with_modifiers};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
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
            GizmoVisibility::Off => t("gizmo.gizmos_off") /* Gizmos: Off */,
            GizmoVisibility::Selected => t("gizmo.gizmos_selected") /* Gizmos: Selected */,
            GizmoVisibility::All => t("gizmo.gizmos_all") /* Gizmos: All */,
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
            GizmoMode::Translate => t("gizmo.move_w") /* Move (W) */,
            GizmoMode::Rotate => t("gizmo.rotate_e") /* Rotate (E) */,
            GizmoMode::Scale => t("gizmo.scale_r") /* Scale (R) */,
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
            GizmoSpace::World => t("gizmo.world") /* World */,
            GizmoSpace::Local => t("gizmo.local") /* Local */,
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

#[derive(Default)]
pub struct GizmoSystem {
    pub visibility: GizmoVisibility,
    pub mode: GizmoMode,
    pub space: GizmoSpace,
    pub snap: GizmoSnapSettings,
    pub drag: Option<GizmoDragState>,
    /// Active 3D Spline control-point drag: `(entity_id, point_index, plane_normal_world, entity_inv)`.
    pub spline_drag: Option<(EntityId, usize, Vec3, Mat4)>,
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
        let proj = Projector::new(camera, viewport_rect, virt_size.0.max(1), virt_size.1.max(1));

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

            // RectLightComp (Area Light): Rect + Barn Doors, Disk ellipse ring, or Tube capsule wireframe
            if let Ok(al) = world.ecs.get::<&RectLightComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_area_light_gizmo(&painter, &proj, global, &al, is_sel, active);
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

            // CharacterControllerComp: green capsule rings + vertical ribs + foot ring + forward yaw arrow
            if let Ok(kcc) = world.ecs.get::<&CharacterControllerComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_character_controller_gizmo(&painter, &proj, global, &kcc, is_sel, active);
                }
            }

            // TriggerVolumeComp: cyan/amber wireframe shape (pulses bright emerald when overlapping in Play!)
            if let Ok(tv) = world.ecs.get::<&TriggerVolumeComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_trigger_volume_gizmo(&painter, &proj, global, &tv, is_sel, active);
                }
            }

            // NavGridComp: walkable bounds + baked span markers (hazard-colored) + OffMeshLink jump arcs
            if let Ok(ng) = world.ecs.get::<&NavGridComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_nav_grid_gizmo(&painter, &proj, &ng, is_sel, active);
                }
            }

            // SplineComp: 3D arc-length curve + width ribbon + control point knobs & Bezier handles
            if let Ok(sp) = world.ecs.get::<&engine_curve::SplineComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_spline_gizmo(&painter, &proj, global, &sp, is_sel, active);
                }
            }

            // VirtualCameraComp: cyan frustum + SpringArm line + LookAt sightline
            if let Ok(vc) = world.ecs.get::<&engine_cinematics::VirtualCameraComp>(e) {
                if (is_sel || self.visibility == GizmoVisibility::All) && skip_camera_entity != Some(id) {
                    draw_virtual_camera_gizmo(&painter, &proj, world, global, &vc, is_sel, active);
                }
            }

            // NavAgentComp: live A* path polyline + Patrol waypoint circuit / Point goal marker
            if let Ok(na) = world.ecs.get::<&NavAgentComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_nav_agent_gizmo(&painter, &proj, world_pos, &na, is_sel, active);
                }
            }

            // AudioListenerComp: cyan directional listener diamond + forward indicator
            if let Ok(al) = world.ecs.get::<&AudioListenerComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_audio_listener_gizmo(&painter, &proj, global, &al, is_sel, active);
                }
            }

            // AudioSourceComp: attenuation rings + directivity cone + live obstruction tint
            if let Ok(asrc) = world.ecs.get::<&AudioSourceComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_audio_source_gizmo(&painter, &proj, global, &asrc, is_sel, active);
                }
            }

            // AudioRoomComp: purple reverb zone + golden/emerald Spatial Portal frame
            if let Ok(aroom) = world.ecs.get::<&AudioRoomComp>(e) {
                if is_sel || self.visibility == GizmoVisibility::All {
                    draw_audio_room_gizmo(&painter, &proj, global, &aroom, is_sel, active);
                }
            }
        }

        // 2. Interactive W/E/R Transform Gizmo (Translate + Planes / Rotate Rings / Scale + Uniform)
        //    + Interactive 3D Spline Control-Point Dragging when a SplineComp entity is selected!
        let mut consumed_pointer = false;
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

                        if self.spline_drag.is_none() && self.drag.is_none() && primary_pressed {
                            if let Some(kidx) = hovered_knot {
                                let view_n = (camera.eye_position() - camera.target).normalize_or(Vec3::Z);
                                self.spline_drag = Some((sel_id, kidx, view_n, inv_global));
                            }
                        }

                        if let Some((drag_eid, kidx, plane_n, inv_m)) = self.spline_drag {
                            if !primary_down || drag_eid != sel_id || kidx >= sp_ref.spline.points.len() {
                                self.spline_drag = None;
                            } else {
                                consumed_pointer = true;
                                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                                if let Some(pp) = ui.input(|i| i.pointer.interact_pos()) {
                                    let (ro, rd) = pointer_ray(camera, viewport_rect, pp);
                                    let knot_world = global.transform_point3(Vec3::from(sp_ref.spline.points[kidx].pos));
                                    if let Some(hit_w) = ray_intersect_plane(ro, rd, knot_world, plane_n) {
                                        let mut next_sp = (*sp_ref).clone();
                                        let mut local_p = inv_m.transform_point3(hit_w);
                                        if self.snap.enabled && self.snap.grid_step > 1e-4 {
                                            let s = self.snap.grid_step;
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
                                                patch: EntityPatch::default().with_set("spline", &next_sp),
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
                        self.spline_drag = None;
                    }
                }
            }
        } else {
            self.spline_drag = None;
        }
        if let Some(sel_id) = selected {
            if let Some(e) = world.hecs_entity(sel_id) {
                let entity_name = world
                    .ecs
                    .get::<&Name>(e)
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|_| {
                        tf("gizmo.entity_sel_id", &[("sel_id", &sel_id.0)]) /* Entity_{sel_id} */
                    });
                let base_transform = world
                    .ecs
                    .get::<&Transform>(e)
                    .map(|t| *t)
                    .unwrap_or_default();
                {
                    let global = world
                        .ecs
                        .get::<&GlobalTransform>(e)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    let world_pos = global.transform_point3(Vec3::ZERO);

                    // Compute basis axes for World or Local gizmo space
                    let entity_rot_world = {
                        let (_, r, _) = global.to_scale_rotation_translation();
                        if r.is_finite() && r.length_squared() > 0.5 {
                            r.normalize()
                        } else {
                            glam::Quat::IDENTITY
                        }
                    };
                    let axis_basis = match self.space {
                        GizmoSpace::World => glam::Quat::IDENTITY,
                        GizmoSpace::Local => entity_rot_world,
                    };

                    // Floating badge above entity
                    if let Some(p2) = proj.project(world_pos + Vec3::Y * 0.45) {
                        let status_tag = if !world.is_effective_active(sel_id) {
                            t("gizmo.off") /* [OFF] */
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
                        ProjectionMode::Orthographic => {
                            (camera.ortho_half_height * 0.30).clamp(0.3, 3.0)
                        }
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
                        (0usize, 1usize, 2usize, egui::Color32::from_rgb(240, 82, 82)),  // YZ plane (normal X)
                        (1usize, 0usize, 2usize, egui::Color32::from_rgb(82, 230, 120)), // XZ plane (normal Y)
                        (2usize, 0usize, 1usize, egui::Color32::from_rgb(88, 158, 255)), // XY plane (normal Z)
                    ];

                    let pointer_pos = ui.input(|i| i.pointer.hover_pos());
                    let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
                    let primary_down = ui.input(|i| i.pointer.primary_down());
                    let snap_active = self.snap.enabled || ui.input(|i| i.modifiers.ctrl || i.modifiers.command);

                    let mut hovered_handle: Option<GizmoHandle> = None;
                    if allow_translate_drag {
                        if let (Some(pp), Some(o2)) = (pointer_pos, proj.project(world_pos)) {
                            if viewport_rect.contains(pp) {
                                match self.mode {
                                    GizmoMode::Translate => {
                                        // Check planar handles first (inner offset quads)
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
                                        // Check XYZ axis arrows
                                        if hovered_handle.is_none() {
                                            let mut best_d = 12.0f32;
                                            for (idx, (dir, _, _)) in axes.iter().enumerate() {
                                                if let Some(t2) = proj.project(world_pos + *dir * axis_len) {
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
                                        for (idx, (n_dir, _, _)) in axes.iter().enumerate() {
                                            let u_dir = axes[(idx + 1) % 3].0;
                                            let v_dir = axes[(idx + 2) % 3].0;
                                            let segs = 36usize;
                                            let mut prev: Option<egui::Pos2> = None;
                                            for s in 0..=segs {
                                                let a = s as f32 / segs as f32 * std::f32::consts::TAU;
                                                let p3 = world_pos + (u_dir * a.cos() + v_dir * a.sin()) * ring_r;
                                                let cur = proj.project(p3);
                                                if let (Some(a2), Some(b2)) = (prev, cur) {
                                                    let d = dist_point_to_segment(pp, a2, b2);
                                                    if d < best_d {
                                                        best_d = d;
                                                        hovered_handle = Some(GizmoHandle::RotateRing(idx));
                                                    }
                                                }
                                                prev = cur;
                                            }
                                            let _ = n_dir;
                                        }
                                    }
                                    GizmoMode::Scale => {
                                        if pp.distance(o2) < 11.0 {
                                            hovered_handle = Some(GizmoHandle::UniformScale);
                                        } else {
                                            let mut best_d = 12.0f32;
                                            for (idx, (dir, _, _)) in axes.iter().enumerate() {
                                                if let Some(t2) = proj.project(world_pos + *dir * axis_len) {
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

                    // Start drag on primary press over any active gizmo handle
                    if allow_translate_drag && self.drag.is_none() && primary_pressed {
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
                            let parent_rot = if parent_rot.is_finite() && parent_rot.length_squared() > 0.5 {
                                parent_rot.normalize()
                            } else {
                                glam::Quat::IDENTITY
                            };

                            match handle {
                                GizmoHandle::Axis(idx) => {
                                    let axis_world = axes[idx].0;
                                    if let Some(t0) = closest_param_on_axis(world_pos, axis_world, ro, rd) {
                                        self.drag = Some(GizmoDragState {
                                            entity_id: sel_id,
                                            mode: self.mode,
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
                                        self.drag = Some(GizmoDragState {
                                            entity_id: sel_id,
                                            mode: self.mode,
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
                                    self.drag = Some(GizmoDragState {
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
                                    self.drag = Some(GizmoDragState {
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
                    if let Some(ref mut drag) = self.drag {
                        if !primary_down || !allow_translate_drag || drag.entity_id != sel_id {
                            self.drag = None;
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
                                            if snap_active && self.snap.grid_step > 1e-4 {
                                                delta_t = (delta_t / self.snap.grid_step).round() * self.snap.grid_step;
                                            }
                                            let delta_world = drag.axis_world * delta_t;
                                            let delta_local = drag.parent_inv.transform_vector3(delta_world);
                                            next_tr.pos = (Vec3::from(drag.base_transform.pos) + delta_local).to_array();
                                            mutated = true;
                                        }
                                    }
                                    (GizmoMode::Translate, GizmoHandle::Plane(_)) => {
                                        if let Some(hit) = ray_intersect_plane(ro, rd, drag.start_world_pos, drag.axis_world) {
                                            let mut delta_world = hit - drag.start_plane_hit;
                                            if snap_active && self.snap.grid_step > 1e-4 {
                                                let s = self.snap.grid_step;
                                                let du = (delta_world.dot(drag.plane_u) / s).round() * s;
                                                let dv = (delta_world.dot(drag.plane_v) / s).round() * s;
                                                delta_world = drag.plane_u * du + drag.plane_v * dv;
                                            }
                                            let delta_local = drag.parent_inv.transform_vector3(delta_world);
                                            next_tr.pos = (Vec3::from(drag.base_transform.pos) + delta_local).to_array();
                                            mutated = true;
                                        }
                                    }
                                    (GizmoMode::Rotate, GizmoHandle::RotateRing(idx)) => {
                                        let mut delta_rad = if let Some(hit) = ray_intersect_plane(ro, rd, drag.start_world_pos, drag.axis_world) {
                                            let rel = hit - drag.start_world_pos;
                                            let cur_angle = rel.dot(drag.plane_v).atan2(rel.dot(drag.plane_u));
                                            let mut d = cur_angle - drag.start_angle;
                                            while d > std::f32::consts::PI { d -= std::f32::consts::TAU; }
                                            while d < -std::f32::consts::PI { d += std::f32::consts::TAU; }
                                            d
                                        } else {
                                            (pp.x - drag.start_pointer.x) * 0.012
                                        };
                                        if snap_active && self.snap.angle_step_deg > 1e-3 {
                                            let step_rad = self.snap.angle_step_deg.to_radians();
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
                                        let local_axis = (drag.parent_rot.inverse() * drag.axis_world).normalize_or(Vec3::Y);
                                        let new_q = (glam::Quat::from_axis_angle(local_axis, delta_rad) * base_q).normalize();
                                        let (ry, rx, rz) = new_q.to_euler(glam::EulerRot::YXZ);
                                        next_tr.rot_deg = [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()];
                                        mutated = true;
                                    }
                                    (GizmoMode::Scale, GizmoHandle::Axis(idx)) => {
                                        if let Some(cur_t) = closest_param_on_axis(
                                            drag.start_world_pos,
                                            drag.axis_world,
                                            ro,
                                            rd,
                                        ) {
                                            let mut factor = (1.0 + (cur_t - drag.start_t) / axis_len.max(0.25)).clamp(0.05, 25.0);
                                            if snap_active && self.snap.scale_step > 1e-4 {
                                                factor = (factor / self.snap.scale_step).round().max(1.0) * self.snap.scale_step;
                                            }
                                            next_tr.scale[idx] = (drag.base_transform.scale[idx] * factor).clamp(0.02, 100.0);
                                            mutated = true;
                                        }
                                    }
                                    (GizmoMode::Scale, GizmoHandle::UniformScale) => {
                                        let dx = (pp.x - drag.start_pointer.x) - (pp.y - drag.start_pointer.y);
                                        let mut factor = (1.0 + dx * 0.006).clamp(0.05, 25.0);
                                        if snap_active && self.snap.scale_step > 1e-4 {
                                            factor = (factor / self.snap.scale_step).round().max(1.0) * self.snap.scale_step;
                                        }
                                        for k in 0..3 {
                                            next_tr.scale[k] = (drag.base_transform.scale[k] * factor).clamp(0.02, 100.0);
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
                        match self.mode {
                            GizmoMode::Translate => {
                                // Plane squares (XY, XZ, YZ)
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
                                            egui::Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), 65)
                                        };
                                        let stroke = egui::Stroke::new(
                                            if hi { 1.8 } else { 1.1 },
                                            if hi { egui::Color32::from_rgb(255, 235, 85) } else { base_col },
                                        );
                                        painter.add(egui::Shape::convex_polygon(vec![a, b, c, d], fill, stroke));
                                    }
                                }
                                // XYZ arrows
                                for (idx, (dir, base_col, label)) in axes.iter().enumerate() {
                                    let h = GizmoHandle::Axis(idx);
                                    let hi = active_handle == Some(h) || hovered_handle == Some(h);
                                    let col = if hi { egui::Color32::from_rgb(255, 235, 85) } else { *base_col };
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
                                    let col = if hi { egui::Color32::from_rgb(255, 235, 85) } else { *base_col };
                                    let stroke = egui::Stroke::new(if hi { 3.0 } else { 1.8 }, col);
                                    let u_dir = axes[(idx + 1) % 3].0;
                                    let v_dir = axes[(idx + 2) % 3].0;
                                    let segs = 40usize;
                                    let mut prev: Option<egui::Pos2> = None;
                                    for s in 0..=segs {
                                        let a = s as f32 / segs as f32 * std::f32::consts::TAU;
                                        let p3 = world_pos + (u_dir * a.cos() + v_dir * a.sin()) * ring_r;
                                        let cur = proj.project(p3);
                                        if let (Some(a2), Some(b2)) = (prev, cur) {
                                            painter.line_segment([a2, b2], stroke);
                                        }
                                        prev = cur;
                                    }
                                    // Draw swept angle wedge during active rotation
                                    if let Some((a_idx, start_a, delta_rad)) = active_drag_angle_info {
                                        if a_idx == idx && delta_rad.abs() > 1e-3 {
                                            let steps = 16usize;
                                            let mut pts = vec![o2];
                                            for k in 0..=steps {
                                                let a = start_a + delta_rad * (k as f32 / steps as f32);
                                                let p3 = world_pos + (u_dir * a.cos() + v_dir * a.sin()) * ring_r;
                                                if let Some(p2) = proj.project(p3) {
                                                    pts.push(p2);
                                                }
                                            }
                                            if pts.len() >= 3 {
                                                painter.add(egui::Shape::line(
                                                    pts,
                                                    egui::Stroke::new(2.2, egui::Color32::from_rgb(255, 235, 85)),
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
                                    let col = if hi { egui::Color32::from_rgb(255, 235, 85) } else { *base_col };
                                    let stroke_w = if hi { 3.2 } else { 2.1 };
                                    if let Some(t2) = proj.project(world_pos + *dir * axis_len) {
                                        painter.line_segment([o2, t2], egui::Stroke::new(stroke_w, col));
                                        let box_r = if hi { 5.5 } else { 4.2 };
                                        painter.rect_filled(
                                            egui::Rect::from_center_size(t2, egui::vec2(box_r * 2.0, box_r * 2.0)),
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
            }
        } else {
            self.drag = None;
        }

        GizmoFrameResult { consumed_pointer }
    }

    /// Render the Studio-only 3D Debug Draw queue (`engine_debug::DebugDrawQueue`)
    /// directly onto the `egui` viewport painter (keeps `splax-player` & offline PNGs 100% pure).
    pub fn draw_debug_draw_queue(
        &self,
        ui: &mut egui::Ui,
        viewport_rect: egui::Rect,
        camera: &OrbitCamera,
        virt_size: (u32, u32),
        queue: &engine_debug::DebugDrawQueue,
    ) {
        if !queue.enabled || queue.is_empty() {
            return;
        }
        let painter = ui.painter_at(viewport_rect);
        let proj = Projector::new(camera, viewport_rect, virt_size.0.max(1), virt_size.1.max(1));
        for item in queue.visible_items() {
            let [r, g, b, a] = item.color;
            let col = egui::Color32::from_rgba_unmultiplied(r, g, b, a);
            let width = if item.thickness.is_finite() {
                item.thickness.clamp(0.5, 10.0)
            } else {
                1.5
            };
            let stroke = egui::Stroke::new(width, col);
            match &item.primitive {
                engine_debug::DebugPrimitive::Line { start, end } => {
                    proj.line(&painter, Vec3::from(*start), Vec3::from(*end), stroke);
                }
                engine_debug::DebugPrimitive::Ray { origin, dir, length } => {
                    let o = Vec3::from(*origin);
                    let d = Vec3::from(*dir).normalize_or_zero();
                    let len = if length.is_finite() { length.max(0.0) } else { 1.0 };
                    proj.arrow(&painter, o, o + d * len, col, width);
                }
                engine_debug::DebugPrimitive::Arrow {
                    start,
                    end,
                    head_size,
                } => {
                    let a_pt = Vec3::from(*start);
                    let b_pt = Vec3::from(*end);
                    if let (Some(p0), Some(p1)) = (proj.project(a_pt), proj.project(b_pt)) {
                        let head_px = (head_size.clamp(0.05, 4.0) * 32.0).clamp(4.0, 24.0);
                        draw_arrow_2d(&painter, p0, p1, col, width, head_px);
                    }
                }
                engine_debug::DebugPrimitive::Box {
                    center,
                    half_extents,
                } => {
                    let m = Mat4::from_translation(Vec3::from(*center));
                    draw_obb_wireframe(&painter, &proj, m, Vec3::from(*half_extents), col, width);
                }
                engine_debug::DebugPrimitive::Sphere {
                    center,
                    radius,
                    segments,
                } => {
                    let c = Vec3::from(*center);
                    let rad = radius.max(0.01);
                    let segs = (*segments).clamp(8, 64) as usize;
                    draw_circle_3d(&painter, &proj, c, Vec3::X, Vec3::Z, rad, segs, stroke);
                    draw_circle_3d(&painter, &proj, c, Vec3::X, Vec3::Y, rad, segs, stroke);
                    draw_circle_3d(&painter, &proj, c, Vec3::Y, Vec3::Z, rad, segs, stroke);
                }
                engine_debug::DebugPrimitive::Capsule {
                    center,
                    radius,
                    half_height,
                } => {
                    let c = Vec3::from(*center);
                    let rad = radius.max(0.01);
                    let hh = half_height.max(0.0);
                    let top = c + Vec3::Y * hh;
                    let bot = c - Vec3::Y * hh;
                    draw_circle_3d(&painter, &proj, top, Vec3::X, Vec3::Z, rad, 20, stroke);
                    draw_circle_3d(&painter, &proj, bot, Vec3::X, Vec3::Z, rad, 20, stroke);
                    for dir in [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z] {
                        proj.line(&painter, bot + dir * rad, top + dir * rad, stroke);
                    }
                    // Top & bottom hemisphere arcs
                    draw_circle_3d(&painter, &proj, top, Vec3::X, Vec3::Y, rad, 16, stroke);
                    draw_circle_3d(&painter, &proj, bot, Vec3::Z, Vec3::Y, rad, 16, stroke);
                }
                engine_debug::DebugPrimitive::Axes { origin, size } => {
                    let o = Vec3::from(*origin);
                    let s = size.max(0.05);
                    proj.arrow(
                        &painter,
                        o,
                        o + Vec3::X * s,
                        egui::Color32::from_rgb(245, 85, 85),
                        width,
                    );
                    proj.arrow(
                        &painter,
                        o,
                        o + Vec3::Y * s,
                        egui::Color32::from_rgb(95, 230, 120),
                        width,
                    );
                    proj.arrow(
                        &painter,
                        o,
                        o + Vec3::Z * s,
                        egui::Color32::from_rgb(95, 165, 255),
                        width,
                    );
                }
                engine_debug::DebugPrimitive::WorldText { pos, text } => {
                    if let Some(p2) = proj.project(Vec3::from(*pos)) {
                        let font = egui::FontId::monospace(11.0);
                        let galley = painter.layout_no_wrap(text.clone(), font, col);
                        let bg_rect = egui::Rect::from_min_size(
                            p2 + egui::vec2(4.0, -galley.size().y * 0.5),
                            galley.size() + egui::vec2(6.0, 4.0),
                        );
                        painter.rect_filled(
                            bg_rect,
                            3.0,
                            egui::Color32::from_rgba_unmultiplied(15, 18, 24, 195),
                        );
                        painter.galley(bg_rect.min + egui::vec2(3.0, 2.0), galley, col);
                    }
                }
            }
        }
    }

    /// Render Unity Cinemachine + *A Short Hike* 3D camera trajectory gizmos directly inside
    /// the Scene viewport: 3-ring FreeLook orbit cage, vertical pitch-distance meridian curve,
    /// Dead/Soft Zone boxes, Lookahead vector, SpringArm ray + clip marker, camera frustum & trail.
    pub fn draw_cinemachine_scene_trajectory(
        &self,
        ui: &mut egui::Ui,
        viewport_rect: egui::Rect,
        scene_camera: &OrbitCamera,
        virt_size: (u32, u32),
        tele: &engine_cinematics::CameraDebugTelemetry,
        eye_trail: &[[f32; 3]],
    ) {
        let painter = ui.painter_at(viewport_rect);
        let proj = Projector::new(
            scene_camera,
            viewport_rect,
            virt_size.0.max(1),
            virt_size.1.max(1),
        );

        let raw_pivot = Vec3::from(tele.raw_pivot);
        let damped_pivot = Vec3::from(tele.damped_pivot);
        let aim_pivot = Vec3::from(tele.aim_pivot);
        let desired_eye = Vec3::from(tele.desired_eye);
        let final_eye = Vec3::from(tele.final_eye);
        let lookahead = Vec3::from(tele.lookahead_offset);

        // 1. Live camera eye trajectory ribbon (fading gold -> bright amber)
        if eye_trail.len() >= 2 {
            let n = eye_trail.len();
            for i in 1..n {
                let t = i as f32 / (n - 1) as f32;
                let a = (35.0 + 185.0 * t) as u8;
                let col = egui::Color32::from_rgba_unmultiplied(255, 200, 75, a);
                proj.line(
                    &painter,
                    Vec3::from(eye_trail[i - 1]),
                    Vec3::from(eye_trail[i]),
                    egui::Stroke::new(1.2_f32 + 1.0_f32 * t, col),
                );
            }
        }

        // 2. Third-Person 3-Ring Cinemachine FreeLook Orbit Cage + Pitch Meridian Curve
        if tele.is_third_person {
            let mid_pitch = 0.5 * (tele.min_pitch_deg + tele.max_pitch_deg);
            let rings = [
                (
                    tele.max_pitch_deg,
                    tele.base_distance * tele.rig_top_scale,
                    egui::Color32::from_rgba_unmultiplied(88, 224, 255, 130),
                ),
                (
                    mid_pitch,
                    tele.base_distance,
                    egui::Color32::from_rgba_unmultiplied(70, 155, 255, 165),
                ),
                (
                    tele.min_pitch_deg,
                    tele.base_distance * tele.rig_bottom_scale,
                    egui::Color32::from_rgba_unmultiplied(92, 236, 178, 125),
                ),
            ];
            let segs = 40;
            for (p_deg, dist, col) in rings {
                let p_rad = p_deg.clamp(-80.0, 85.0).to_radians();
                let ring_r = dist * p_rad.cos();
                let ring_y = aim_pivot.y + dist * p_rad.sin();
                let stroke = egui::Stroke::new(1.1_f32, col);
                let mut prev: Option<Vec3> = None;
                for s in 0..=segs {
                    let a = (s as f32 / segs as f32) * std::f32::consts::TAU;
                    let pt = Vec3::new(
                        aim_pivot.x - a.sin() * ring_r,
                        ring_y,
                        aim_pivot.z - a.cos() * ring_r,
                    );
                    if let Some(p0) = prev {
                        proj.line(&painter, p0, pt, stroke);
                    }
                    prev = Some(pt);
                }
            }

            // Vertical pitch-to-distance meridian curve along current yaw
            let yaw = tele.yaw_deg.to_radians();
            let meridian_stroke =
                egui::Stroke::new(1.8_f32, egui::Color32::from_rgba_unmultiplied(255, 214, 96, 210));
            let mut prev_m: Option<Vec3> = None;
            for s in 0..=20 {
                let u = s as f32 / 20.0;
                let p_deg = tele.min_pitch_deg + (tele.max_pitch_deg - tele.min_pitch_deg) * u;
                let rs = engine_cinematics::CameraBodyMode::eval_rig_distance_scale(
                    p_deg,
                    tele.min_pitch_deg,
                    tele.max_pitch_deg,
                    tele.rig_bottom_scale,
                    tele.rig_top_scale,
                );
                let d = tele.base_distance * rs + tele.dynamic_zoom;
                let pr = p_deg.clamp(-80.0, 85.0).to_radians();
                let arm = Vec3::new(-yaw.sin() * pr.cos(), pr.sin(), -yaw.cos() * pr.cos());
                let pt = aim_pivot + arm * d;
                if let Some(p0) = prev_m {
                    proj.line(&painter, p0, pt, meridian_stroke);
                }
                prev_m = Some(pt);
            }

            // 3. Dead Zone (cyan wireframe box) & Soft Zone (amber wireframe box) aligned to camera yaw
            let fwd_xz = Vec3::new(yaw.sin(), 0.0, yaw.cos());
            let right_xz = fwd_xz.cross(Vec3::Y).normalize_or_zero();
            let draw_oriented_box = |center: Vec3, half: [f32; 3], col: egui::Color32, w: f32| {
                let hx = right_xz * half[0];
                let hy = Vec3::Y * half[1];
                let hz = fwd_xz * half[2];
                let c = [
                    center - hx - hy - hz,
                    center + hx - hy - hz,
                    center + hx + hy - hz,
                    center - hx + hy - hz,
                    center - hx - hy + hz,
                    center + hx - hy + hz,
                    center + hx + hy + hz,
                    center - hx + hy + hz,
                ];
                let st = egui::Stroke::new(w, col);
                for (a, b) in [
                    (0, 1), (1, 2), (2, 3), (3, 0),
                    (4, 5), (5, 6), (6, 7), (7, 4),
                    (0, 4), (1, 5), (2, 6), (3, 7),
                ] {
                    proj.line(&painter, c[a], c[b], st);
                }
            };
            draw_oriented_box(
                damped_pivot,
                tele.dead_zone_size,
                egui::Color32::from_rgba_unmultiplied(64, 232, 255, 190),
                1.2_f32,
            );
            draw_oriented_box(
                damped_pivot,
                tele.soft_zone_size,
                egui::Color32::from_rgba_unmultiplied(255, 178, 66, 120),
                1.0_f32,
            );

            // 4. Lookahead target arrow (magenta)
            if lookahead.length_squared() > 0.002 {
                proj.arrow(
                    &painter,
                    raw_pivot,
                    raw_pivot + lookahead,
                    egui::Color32::from_rgb(245, 108, 224),
                    2.0_f32,
                );
            }
        }

        // 5. Boom Arm + SpringArm clip indicator
        let arm_col = if tele.spring_arm_clipped {
            egui::Color32::from_rgb(255, 176, 64)
        } else {
            egui::Color32::from_rgb(76, 224, 136)
        };
        proj.line(&painter, aim_pivot, final_eye, egui::Stroke::new(1.8_f32, arm_col));
        if tele.spring_arm_clipped {
            proj.line(
                &painter,
                final_eye,
                desired_eye,
                egui::Stroke::new(1.4_f32, egui::Color32::from_rgba_unmultiplied(255, 76, 86, 210)),
            );
            if let Some(p_clip) = proj.project(final_eye) {
                painter.circle_stroke(
                    p_clip,
                    6.0_f32,
                    egui::Stroke::new(1.8_f32, egui::Color32::from_rgb(255, 76, 86)),
                );
            }
        }

        // 6. Active Game Camera Frustum Pyramid at `final_eye`
        let look_dir = (aim_pivot - final_eye).normalize_or_zero();
        if look_dir.length_squared() > 0.25 {
            let right = look_dir.cross(Vec3::Y).normalize_or_zero();
            let up = right.cross(look_dir).normalize_or_zero();
            let depth = 1.15f32;
            let hh = (tele.effective_fov_deg.to_radians() * 0.5).tan() * depth;
            let hw = hh * 1.6;
            let fc = final_eye + look_dir * depth;
            let corners = [
                fc - right * hw - up * hh,
                fc + right * hw - up * hh,
                fc + right * hw + up * hh,
                fc - right * hw + up * hh,
            ];
            let f_stroke = egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(255, 232, 130));
            for i in 0..4 {
                proj.line(&painter, final_eye, corners[i], f_stroke);
                proj.line(&painter, corners[i], corners[(i + 1) % 4], f_stroke);
            }
        }
    }

    /// Render authentic Unity Cinemachine Game Window Guides (Dead Zone / Soft Zone / Target Reticle /
    /// Lookahead Marker / Live Telemetry HUD) directly inside the `RunTime` window.
    pub fn draw_cinemachine_runtime_guides(
        ui: &mut egui::Ui,
        display_rect: egui::Rect,
        game_cam: &OrbitCamera,
        tele: &engine_cinematics::CameraDebugTelemetry,
    ) {
        let painter = ui.painter_at(display_rect);
        let w = display_rect.width().max(1.0);
        let h = display_rect.height().max(1.0);
        let proj = Projector::new(game_cam, display_rect, w as u32, h as u32);

        if tele.is_third_person {
            // Compute screen-space half-extents of Dead Zone & Soft Zone at `effective_distance`
            let dist = tele.effective_distance.max(0.5);
            let half_h_world = (tele.effective_fov_deg.clamp(15.0, 120.0).to_radians() * 0.5).tan() * dist;
            let aspect = w / h;
            let half_w_world = half_h_world * aspect;

            let dz_nx = (tele.dead_zone_size[0] / half_w_world.max(0.1)).clamp(0.02, 0.45);
            let dz_ny = (tele.dead_zone_size[1] / half_h_world.max(0.1)).clamp(0.02, 0.45);
            let sz_nx = (tele.soft_zone_size[0] / half_w_world.max(0.1)).clamp(dz_nx + 0.03, 0.48);
            let sz_ny = (tele.soft_zone_size[1] / half_h_world.max(0.1)).clamp(dz_ny + 0.03, 0.48);

            let c = display_rect.center();
            let dz_rect = egui::Rect::from_center_size(c, egui::vec2(dz_nx * w * 2.0, dz_ny * h * 2.0));
            let sz_rect = egui::Rect::from_center_size(c, egui::vec2(sz_nx * w * 2.0, sz_ny * h * 2.0));

            // Unity Cinemachine translucent red/amber soft-zone border strips outside `sz_rect`
            let outside_tint = egui::Color32::from_rgba_unmultiplied(220, 68, 76, 32);
            painter.rect_filled(
                egui::Rect::from_min_max(display_rect.min, egui::pos2(display_rect.max.x, sz_rect.min.y)),
                0.0,
                outside_tint,
            );
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(display_rect.min.x, sz_rect.max.y), display_rect.max),
                0.0,
                outside_tint,
            );
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(display_rect.min.x, sz_rect.min.y), egui::pos2(sz_rect.min.x, sz_rect.max.y)),
                0.0,
                outside_tint,
            );
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(sz_rect.max.x, sz_rect.min.y), egui::pos2(display_rect.max.x, sz_rect.max.y)),
                0.0,
                outside_tint,
            );

            // Soft Zone frame (amber) & Dead Zone frame (cyan)
            painter.rect_stroke(
                sz_rect,
                0.0,
                egui::Stroke::new(1.2_f32, egui::Color32::from_rgba_unmultiplied(255, 168, 66, 175)),
                egui::StrokeKind::Inside,
            );
            painter.rect_stroke(
                dz_rect,
                0.0,
                egui::Stroke::new(1.4_f32, egui::Color32::from_rgba_unmultiplied(72, 232, 255, 210)),
                egui::StrokeKind::Inside,
            );

            // Project live raw target & lookahead point into RunTime screen space
            let raw_p = Vec3::from(tele.raw_pivot);
            let la_p = raw_p + Vec3::from(tele.lookahead_offset);
            if let Some(p_tgt) = proj.project(raw_p) {
                let dot_col = if tele.zone_violation <= 0.01 {
                    egui::Color32::from_rgb(76, 235, 138)
                } else if tele.zone_violation <= 1.0 {
                    egui::Color32::from_rgb(255, 198, 68)
                } else {
                    egui::Color32::from_rgb(255, 86, 92)
                };
                painter.circle_filled(p_tgt, 4.5_f32, dot_col);
                painter.circle_stroke(
                    p_tgt,
                    7.0_f32,
                    egui::Stroke::new(1.2_f32, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 190)),
                );
                if let Some(p_la) = proj.project(la_p) {
                    if p_tgt.distance(p_la) > 3.0 {
                        let la_col = egui::Color32::from_rgb(245, 110, 225);
                        painter.line_segment([p_tgt, p_la], egui::Stroke::new(1.6_f32, la_col));
                        painter.circle_stroke(p_la, 4.5_f32, egui::Stroke::new(1.5_f32, la_col));
                    }
                }
            }
        }

        // Top-left compact Cinemachine live telemetry card
        let card_rect = egui::Rect::from_min_size(
            egui::pos2(display_rect.left() + 10.0, display_rect.top() + 10.0),
            egui::vec2(316.0, 96.0),
        );
        painter.rect_filled(
            card_rect,
            egui::CornerRadius::same(6),
            egui::Color32::from_rgba_unmultiplied(12, 16, 24, 214),
        );
        painter.rect_stroke(
            card_rect,
            egui::CornerRadius::same(6),
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(72, 214, 255, 150)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            egui::pos2(card_rect.left() + 8.0, card_rect.top() + 13.0),
            egui::Align2::LEFT_CENTER,
            format!(
                "{} · {}",
                t("shell.runtime.guide_title") /* Cinemachine Telemetry */,
                tele.active_vcam_name
            ),
            egui::FontId::proportional(11.0),
            egui::Color32::from_rgb(86, 224, 255),
        );
        let la_mag = Vec3::from(tele.lookahead_offset).length();
        let zone_str = if tele.zone_violation <= 0.01 {
            t("shell.runtime.guide_zone_dead") /* DEAD */
        } else if tele.zone_violation <= 1.0 {
            t("shell.runtime.guide_zone_soft") /* SOFT */
        } else {
            t("shell.runtime.guide_zone_clamp") /* CLAMP */
        };
        let line1 = tf(
            "shell.runtime.guide_dist",
            &[
                ("eff", &format!("{:.2}", tele.effective_distance)),
                ("base", &format!("{:.1}", tele.base_distance)),
                ("rig", &format!("{:.2}", tele.rig_scale)),
                ("dyn", &format!("{:.2}", tele.dynamic_zoom)),
            ],
        ) /* Dist: {eff}m (Base {base} × Rig {rig} + Dyn {dyn}) */;
        let line2 = tf(
            "shell.runtime.guide_angles",
            &[
                ("yaw", &format!("{:.0}", tele.yaw_deg)),
                ("pitch", &format!("{:.1}", tele.pitch_deg)),
                ("fov", &format!("{:.1}", tele.effective_fov_deg)),
            ],
        ) /* Yaw {yaw}° · Pitch {pitch}° · FOV {fov}° */;
        let line3 = tf(
            "shell.runtime.guide_motion",
            &[
                ("spd", &format!("{:.1}", tele.target_speed)),
                ("la", &format!("{:.2}", la_mag)),
                ("zone", &zone_str),
            ],
        ) /* Spd {spd}m/s · Lead {la}m · Zone {zone} */;
        let line4 = if tele.spring_arm_clipped {
            tf(
                "shell.runtime.guide_spring_clip",
                &[("d", &format!("{:.2}", tele.spring_arm_distance))],
            ) /* SpringArm: CLIPPED ({d}m) */
        } else {
            tf(
                "shell.runtime.guide_spring_ok",
                &[("d", &format!("{:.2}", tele.spring_arm_distance))],
            ) /* SpringArm: Clear ({d}m) */
        };
        for (idx, (txt, col)) in [
            (line1, crate::theme::TEXT_PRIMARY),
            (line2, crate::theme::TEXT_SECONDARY),
            (line3, egui::Color32::from_rgb(235, 190, 255)),
            (
                line4,
                if tele.spring_arm_clipped {
                    egui::Color32::from_rgb(255, 112, 108)
                } else {
                    egui::Color32::from_rgb(96, 232, 148)
                },
            ),
        ]
        .into_iter()
        .enumerate()
        {
            painter.text(
                egui::pos2(card_rect.left() + 8.0, card_rect.top() + 31.0 + idx as f32 * 16.5),
                egui::Align2::LEFT_CENTER,
                txt,
                egui::FontId::monospace(10.0),
                col,
            );
        }
    }
}

// ─────────────────────────── Projection & Component Drawers ───────────────────────────

pub(crate) struct Projector<'a> {
    view: Mat4,
    view_proj: Mat4,
    near_half: f32,
    far: f32,
    rect: egui::Rect,
    _marker: std::marker::PhantomData<&'a OrbitCamera>,
}

impl<'a> Projector<'a> {
    /// Precompute `view` and `view_proj` ONCE per frame instead of rebuilding camera uniforms
    /// on every projected gizmo vertex!
    pub(crate) fn new(camera: &'a OrbitCamera, rect: egui::Rect, virt_w: u32, virt_h: u32) -> Self {
        let u = camera.build_uniform(virt_w.max(1), virt_h.max(1), 0.0);
        Self {
            view: Mat4::from_cols_array_2d(&u.view),
            view_proj: Mat4::from_cols_array_2d(&u.view_proj),
            near_half: camera.near * 0.5,
            far: camera.far,
            rect,
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    pub(crate) fn project(&self, world_pos: Vec3) -> Option<egui::Pos2> {
        if !world_pos.is_finite() {
            return None;
        }
        let vpos = self.view * glam::Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        let depth = -vpos.z;
        if depth <= self.near_half || depth >= self.far {
            return None;
        }
        let clip = self.view_proj * glam::Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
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

    pub(crate) fn line(&self, painter: &egui::Painter, a: Vec3, b: Vec3, stroke: egui::Stroke) {
        if let (Some(p0), Some(p1)) = (self.project(a), self.project(b)) {
            painter.line_segment([p0, p1], stroke);
        }
    }

    pub(crate) fn arrow(&self, painter: &egui::Painter, a: Vec3, b: Vec3, color: egui::Color32, width: f32) {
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
                force_field_kind_gizmo_label(ff.kind),
                egui::FontId::proportional(10.5),
                col,
            );
        }
    }
}

fn force_field_kind_gizmo_label(kind: ForceFieldKind) -> &'static str {
    match kind {
        ForceFieldKind::Wind => t("gizmo.wind") /* 〰 Wind */,
        ForceFieldKind::Vortex => t("gizmo.vortex") /* 〰 Vortex */,
        ForceFieldKind::RadialExplosion => t("gizmo.radialexplosion") /* 〰 RadialExplosion */,
        ForceFieldKind::GravityZone => t("gizmo.gravityzone") /* 〰 GravityZone */,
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

fn draw_area_light_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    light: &RectLightComp,
    selected: bool,
    active: bool,
) {
    let origin = global.transform_point3(Vec3::ZERO);
    let raw_n = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
    let normal = if raw_n.length_squared() > 1e-4 {
        raw_n
    } else {
        Vec3::NEG_Y
    };
    let raw_x = global.transform_vector3(Vec3::X);
    let raw_y = global.transform_vector3(Vec3::Y);
    let sx = raw_x.length().max(1e-4);
    let sy = raw_y.length().max(1e-4);
    let mut right = (raw_x / sx) - normal * (raw_x / sx).dot(normal);
    if right.length_squared() < 1e-6 {
        let up_h = if normal.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
        right = up_h.cross(normal);
    }
    let right = right.normalize_or_zero();
    let up = right.cross(normal).normalize_or_zero();

    let hw = (light.width * 0.5 * sx).max(0.025);
    let hh = (light.height * 0.5 * sy).max(0.025);
    let tr = (light.tube_radius * sy).clamp(0.01, 4.0);

    let alpha = if !active || !light.enabled {
        80
    } else if selected {
        255
    } else {
        175
    };
    let col = egui::Color32::from_rgba_unmultiplied(
        (light.color[0].clamp(0.35, 1.0) * 255.0).round() as u8,
        (light.color[1].clamp(0.35, 1.0) * 245.0).round() as u8,
        (light.color[2].clamp(0.35, 1.0) * 255.0).round() as u8,
        alpha,
    );
    let dim_col = egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), alpha / 2);
    let stroke = egui::Stroke::new(if selected { 2.0 } else { 1.25 }, col);
    let dim_stroke = egui::Stroke::new(if selected { 1.3 } else { 0.9 }, dim_col);

    match light.shape {
        AreaLightShape::Rect => {
            let c0 = origin - right * hw - up * hh;
            let c1 = origin + right * hw - up * hh;
            let c2 = origin + right * hw + up * hh;
            let c3 = origin - right * hw + up * hh;
            proj.line(painter, c0, c1, stroke);
            proj.line(painter, c1, c2, stroke);
            proj.line(painter, c2, c3, stroke);
            proj.line(painter, c3, c0, stroke);
            // Diagonal cross to show emitting surface
            proj.line(painter, c0, c2, dim_stroke);
            proj.line(painter, c1, c3, dim_stroke);

            let arrow_len = (hw.max(hh) * 0.85).clamp(0.35, 1.6);
            proj.arrow(painter, origin, origin + normal * arrow_len, col, stroke.width);
            if light.two_sided {
                proj.arrow(painter, origin, origin - normal * (arrow_len * 0.7), dim_col, dim_stroke.width);
            }

            // Barn door flaps
            if light.barn_door_length > 1e-3 && light.barn_door_angle_deg < 87.5 {
                let rad = light.barn_door_angle_deg.clamp(10.0, 88.0).to_radians();
                let (s, c) = rad.sin_cos();
                let bl = light.barn_door_length;
                let fwd = normal * (bl * c);
                let out_x = right * (bl * s);
                let out_y = up * (bl * s);
                // Right flap
                proj.line(painter, c1, c1 + fwd + out_x, dim_stroke);
                proj.line(painter, c2, c2 + fwd + out_x, dim_stroke);
                proj.line(painter, c1 + fwd + out_x, c2 + fwd + out_x, dim_stroke);
                // Left flap
                proj.line(painter, c0, c0 + fwd - out_x, dim_stroke);
                proj.line(painter, c3, c3 + fwd - out_x, dim_stroke);
                proj.line(painter, c0 + fwd - out_x, c3 + fwd - out_x, dim_stroke);
                // Top flap
                proj.line(painter, c2, c2 + fwd + out_y, dim_stroke);
                proj.line(painter, c3, c3 + fwd + out_y, dim_stroke);
                proj.line(painter, c2 + fwd + out_y, c3 + fwd + out_y, dim_stroke);
                // Bottom flap
                proj.line(painter, c0, c0 + fwd - out_y, dim_stroke);
                proj.line(painter, c1, c1 + fwd - out_y, dim_stroke);
                proj.line(painter, c0 + fwd - out_y, c1 + fwd - out_y, dim_stroke);
            }
        }
        AreaLightShape::Disk => {
            const SEGS: usize = 28;
            for i in 0..SEGS {
                let a0 = (i as f32 / SEGS as f32) * std::f32::consts::TAU;
                let a1 = ((i + 1) as f32 / SEGS as f32) * std::f32::consts::TAU;
                let p0 = origin + right * (a0.cos() * hw) + up * (a0.sin() * hh);
                let p1 = origin + right * (a1.cos() * hw) + up * (a1.sin() * hh);
                proj.line(painter, p0, p1, stroke);
            }
            let arrow_len = (hw.max(hh) * 0.85).clamp(0.35, 1.6);
            proj.arrow(painter, origin, origin + normal * arrow_len, col, stroke.width);
            if light.two_sided {
                proj.arrow(painter, origin, origin - normal * (arrow_len * 0.7), dim_col, dim_stroke.width);
            }
        }
        AreaLightShape::Tube => {
            let p_l = origin - right * hw;
            let p_r = origin + right * hw;
            const SEGS: usize = 16;
            for i in 0..SEGS {
                let a0 = (i as f32 / SEGS as f32) * std::f32::consts::TAU;
                let a1 = ((i + 1) as f32 / SEGS as f32) * std::f32::consts::TAU;
                let o0 = up * (a0.cos() * tr) + normal * (a0.sin() * tr);
                let o1 = up * (a1.cos() * tr) + normal * (a1.sin() * tr);
                proj.line(painter, p_l + o0, p_l + o1, stroke);
                proj.line(painter, p_r + o0, p_r + o1, stroke);
            }
            for dir_o in [up * tr, -up * tr, normal * tr, -normal * tr] {
                proj.line(painter, p_l + dir_o, p_r + dir_o, stroke);
            }
            proj.line(painter, p_l, p_r, dim_stroke);
        }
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

fn draw_character_controller_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    cc: &CharacterControllerComp,
    selected: bool,
    active: bool,
) {
    let foot = global.transform_point3(Vec3::ZERO);
    if !foot.is_finite() {
        return;
    }
    let r = if cc.radius.is_finite() {
        cc.radius.clamp(0.08, 4.0)
    } else {
        0.32
    };
    let h = if cc.height.is_finite() {
        cc.height.clamp(r * 2.0, 10.0)
    } else {
        (r * 2.0).max(1.35)
    };
    let alpha = if !active || !cc.enabled {
        70
    } else if selected {
        245
    } else {
        165
    };
    let col = if cc.runtime.step_count > 0 && !cc.runtime.grounded {
        egui::Color32::from_rgba_unmultiplied(255, 195, 72, alpha)
    } else {
        egui::Color32::from_rgba_unmultiplied(88, 242, 138, alpha)
    };
    let stroke = egui::Stroke::new(if selected { 1.7 } else { 1.15 }, col);

    let segs = 16usize;
    let draw_ring = |y_off: f32, rad: f32| {
        let mut prev: Option<Vec3> = None;
        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let p = foot + Vec3::new(rad * a.cos(), y_off, rad * a.sin());
            if let Some(p0) = prev {
                proj.line(painter, p0, p, stroke);
            }
            prev = Some(p);
        }
    };
    // Foot ground ring + lower hemisphere equator + upper hemisphere equator
    draw_ring(0.02, r * 0.85);
    draw_ring(r, r);
    draw_ring((h - r).max(r), r);
    // 4 vertical capsule ribs
    for i in 0..4 {
        let a = (i as f32) * std::f32::consts::FRAC_PI_2;
        let off = Vec3::new(r * a.cos(), 0.0, r * a.sin());
        proj.line(
            painter,
            foot + off + Vec3::Y * r,
            foot + off + Vec3::Y * (h - r).max(r),
            stroke,
        );
    }
    // Facing yaw arrow along local +Z
    let mut fwd = global.transform_vector3(Vec3::Z);
    fwd.y = 0.0;
    let fwd = if fwd.length_squared() > 1e-4 {
        fwd.normalize()
    } else {
        Vec3::Z
    };
    proj.arrow(
        painter,
        foot + Vec3::Y * (h * 0.5),
        foot + Vec3::Y * (h * 0.5) + fwd * (r + 0.55),
        col,
        if selected { 1.9 } else { 1.2 },
    );
}

fn draw_trigger_volume_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    tv: &TriggerVolumeComp,
    selected: bool,
    active: bool,
) {
    let triggered = !tv.runtime.overlapping.is_empty();
    let alpha = if !active || !tv.enabled {
        65
    } else if triggered {
        255
    } else if selected {
        235
    } else {
        155
    };
    let col = if triggered {
        egui::Color32::from_rgba_unmultiplied(92, 255, 162, alpha)
    } else if selected {
        egui::Color32::from_rgba_unmultiplied(78, 228, 255, alpha)
    } else {
        egui::Color32::from_rgba_unmultiplied(250, 186, 68, alpha)
    };
    let width = if triggered || selected { 1.75 } else { 1.1 };
    let stroke = egui::Stroke::new(width, col);

    let draw_local_ring = |y: f32, rad: f32, axis_mode: u8| {
        let segs = 20usize;
        let mut prev: Option<Vec3> = None;
        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let lp = match axis_mode {
                0 => Vec3::new(rad * a.cos(), y, rad * a.sin()), // XZ
                1 => Vec3::new(rad * a.cos(), rad * a.sin(), 0.0), // XY
                _ => Vec3::new(0.0, rad * a.sin(), rad * a.cos()), // YZ
            };
            let wp = global.transform_point3(lp);
            if let Some(p0) = prev {
                proj.line(painter, p0, wp, stroke);
            }
            prev = Some(wp);
        }
    };

    let draw_local_arc = |y_center: f32, rad: f32, plane: u8, top_half: bool| {
        let segs = 10usize;
        let mut prev: Option<Vec3> = None;
        let sign = if top_half { 1.0 } else { -1.0 };
        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * std::f32::consts::PI;
            let c = rad * a.cos();
            let s = sign * rad * a.sin();
            let lp = if plane == 0 {
                Vec3::new(c, y_center + s, 0.0)
            } else {
                Vec3::new(0.0, y_center + s, c)
            };
            let wp = global.transform_point3(lp);
            if let Some(p0) = prev {
                proj.line(painter, p0, wp, stroke);
            }
            prev = Some(wp);
        }
    };

    let safe_dim = |v: f32, def: f32, lo: f32, hi: f32| {
        if v.is_finite() {
            v.clamp(lo, hi)
        } else {
            def
        }
    };

    match tv.shape {
        TriggerShape::Box { .. } => {
            draw_obb_wireframe(painter, proj, global, tv.shape.local_half_extents(), col, width);
        }
        TriggerShape::Sphere { radius } => {
            let r = safe_dim(radius, 1.0, 0.05, 50.0);
            draw_local_ring(0.0, r, 0);
            draw_local_ring(0.0, r, 1);
            draw_local_ring(0.0, r, 2);
        }
        TriggerShape::Cylinder {
            radius,
            half_height,
        } => {
            let r = safe_dim(radius, 0.8, 0.05, 50.0);
            let hh = safe_dim(half_height, 0.8, 0.05, 50.0);
            draw_local_ring(-hh, r, 0);
            draw_local_ring(hh, r, 0);
            for i in 0..4 {
                let a = (i as f32) * std::f32::consts::FRAC_PI_2;
                let p0 = global.transform_point3(Vec3::new(r * a.cos(), -hh, r * a.sin()));
                let p1 = global.transform_point3(Vec3::new(r * a.cos(), hh, r * a.sin()));
                proj.line(painter, p0, p1, stroke);
            }
        }
        TriggerShape::Capsule {
            radius,
            half_height,
        } => {
            let r = safe_dim(radius, 0.6, 0.05, 50.0);
            let hh = safe_dim(half_height, 0.8, 0.0, 50.0);
            draw_local_ring(-hh, r, 0);
            if hh > 1e-3 {
                draw_local_ring(hh, r, 0);
                for i in 0..4 {
                    let a = (i as f32) * std::f32::consts::FRAC_PI_2;
                    let p0 = global.transform_point3(Vec3::new(r * a.cos(), -hh, r * a.sin()));
                    let p1 = global.transform_point3(Vec3::new(r * a.cos(), hh, r * a.sin()));
                    proj.line(painter, p0, p1, stroke);
                }
            }
            // Hemispherical top & bottom end-caps (`±(hh + r)` — renders a clean sphere when hh == 0!)
            draw_local_arc(hh, r, 0, true);
            draw_local_arc(hh, r, 1, true);
            draw_local_arc(-hh, r, 0, false);
            draw_local_arc(-hh, r, 1, false);
        }
    }
}

fn draw_nav_grid_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    ng: &NavGridComp,
    selected: bool,
    active: bool,
) {
    let alpha = if !active || !ng.enabled {
        55
    } else if selected {
        220
    } else {
        110
    };
    let bounds_col = egui::Color32::from_rgba_unmultiplied(72, 212, 245, alpha);
    let b_stroke = egui::Stroke::new(if selected { 1.5 } else { 0.9 }, bounds_col);
    if ng.bounds_min.iter().all(|v| v.is_finite()) && ng.bounds_max.iter().all(|v| v.is_finite()) {
        let x0 = ng.bounds_min[0].min(ng.bounds_max[0]);
        let x1 = ng.bounds_min[0].max(ng.bounds_max[0]);
        let z0 = ng.bounds_min[1].min(ng.bounds_max[1]);
        let z1 = ng.bounds_min[1].max(ng.bounds_max[1]);
        let corners = [
            Vec3::new(x0, 0.04, z0),
            Vec3::new(x1, 0.04, z0),
            Vec3::new(x1, 0.04, z1),
            Vec3::new(x0, 0.04, z1),
        ];
        for i in 0..4 {
            proj.line(painter, corners[i], corners[(i + 1) % 4], b_stroke);
        }
    }

    // Subsampled walkable span dots when baked (capped at ~400 dots so Viewport stays 60fps!)
    let w = ng.runtime.width;
    let d = ng.runtime.depth;
    if w > 0 && d > 0 && (selected || ng.runtime.walkable_span_count > 0) {
        let total = w.saturating_mul(d);
        let stride = (((total as f32) / 360.0).sqrt().ceil() as usize).max(1);
        let dot_r = if selected { 2.1 } else { 1.4 };
        for gz in (0..d).step_by(stride) {
            for gx in (0..w).step_by(stride) {
                let Some(cell) = ng.runtime.cells.get(gz * w + gx) else {
                    continue;
                };
                if cell.spans.is_empty() {
                    continue;
                }
                let [wx, wz] = ng.runtime.cell_center_xz(gx, gz);
                for sp in &cell.spans {
                    if let Some(p2) = proj.project(Vec3::new(wx, sp.y + 0.03, wz)) {
                        let col = if sp.hazard_cost > 3.0 {
                            egui::Color32::from_rgba_unmultiplied(255, 92, 62, alpha)
                        } else if sp.hazard_cost > 1.3 {
                            egui::Color32::from_rgba_unmultiplied(252, 190, 64, alpha)
                        } else {
                            egui::Color32::from_rgba_unmultiplied(72, 232, 180, alpha)
                        };
                        painter.circle_filled(p2, dot_r, col);
                    }
                }
            }
        }
    }

    // OffMeshLink jump arcs (golden parabola)
    let link_col = egui::Color32::from_rgba_unmultiplied(255, 214, 74, if selected { 245 } else { 165 });
    let link_stroke = egui::Stroke::new(if selected { 1.8 } else { 1.2 }, link_col);
    for link in &ng.off_mesh_links {
        let a = Vec3::from(link.start);
        let b = Vec3::from(link.end);
        let mut prev = a;
        for step in 1..=8 {
            let t = step as f32 / 8.0;
            let arc = 4.0 * t * (1.0 - t) * 0.65;
            let cur = a.lerp(b, t) + Vec3::Y * arc;
            proj.line(painter, prev, cur, link_stroke);
            prev = cur;
        }
    }
}

fn draw_nav_agent_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    world_pos: Vec3,
    na: &NavAgentComp,
    selected: bool,
    active: bool,
) {
    let alpha = if !active || !na.enabled {
        60
    } else if selected {
        245
    } else {
        165
    };

    // 1. Live A* path polyline (bright cyan)
    if !na.runtime.current_path.is_empty() {
        let path_col = egui::Color32::from_rgba_unmultiplied(52, 240, 255, alpha);
        let stroke = egui::Stroke::new(if selected { 2.2 } else { 1.4 }, path_col);
        let mut prev = world_pos + Vec3::Y * 0.14;
        for wp in na.runtime.current_path.iter().skip(na.runtime.waypoint_idx) {
            let p = Vec3::from(*wp) + Vec3::Y * 0.14;
            proj.line(painter, prev, p, stroke);
            if let Some(p2) = proj.project(p) {
                painter.circle_filled(p2, 2.6, path_col);
            }
            prev = p;
        }
    }

    // 2. Authored Patrol circuit or Point goal pin
    match &na.goal {
        NavGoal::Patrol {
            waypoints,
            loop_patrol,
            ..
        } if !waypoints.is_empty() => {
            let patrol_col = egui::Color32::from_rgba_unmultiplied(238, 122, 255, alpha);
            let pstroke = egui::Stroke::new(if selected { 1.6 } else { 1.0 }, patrol_col);
            for i in 0..waypoints.len() {
                let a = Vec3::from(waypoints[i]) + Vec3::Y * 0.10;
                if let Some(p2) = proj.project(a) {
                    painter.circle_stroke(p2, 4.0, pstroke);
                }
                if i + 1 < waypoints.len() {
                    let b = Vec3::from(waypoints[i + 1]) + Vec3::Y * 0.10;
                    proj.line(painter, a, b, pstroke);
                } else if *loop_patrol && waypoints.len() > 2 {
                    let b = Vec3::from(waypoints[0]) + Vec3::Y * 0.10;
                    proj.line(painter, a, b, pstroke);
                }
            }
        }
        NavGoal::Point { pos } => {
            let goal_col = egui::Color32::from_rgba_unmultiplied(255, 224, 72, alpha);
            let p = Vec3::from(*pos) + Vec3::Y * 0.12;
            if let Some(p2) = proj.project(p) {
                painter.circle_stroke(p2, 5.0, egui::Stroke::new(1.5, goal_col));
            }
        }
        _ => {}
    }
}

fn draw_wire_circle_3d(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    center: Vec3,
    axis_u: Vec3,
    axis_v: Vec3,
    radius: f32,
    segments: usize,
    stroke: egui::Stroke,
) {
    if !center.is_finite() || !radius.is_finite() || radius <= 1e-4 {
        return;
    }
    let segs = segments.clamp(8, 64);
    let mut prev = center + axis_u * radius;
    for i in 1..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let cur = center + (axis_u * ang.cos() + axis_v * ang.sin()) * radius;
        proj.line(painter, prev, cur, stroke);
        prev = cur;
    }
}

fn draw_audio_listener_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    al: &AudioListenerComp,
    selected: bool,
    active: bool,
) {
    if !global.is_finite() {
        return;
    }
    let origin = global.w_axis.truncate();
    let fwd = (-global.z_axis.truncate()).normalize_or_zero();
    let right = global.x_axis.truncate().normalize_or_zero();
    let up = global.y_axis.truncate().normalize_or_zero();
    let fwd = if fwd.length_squared() > 1e-6 { fwd } else { Vec3::NEG_Z };
    let right = if right.length_squared() > 1e-6 { right } else { Vec3::X };
    let up = if up.length_squared() > 1e-6 { up } else { Vec3::Y };

    let alpha = if !active || !al.enabled {
        70
    } else if selected {
        250
    } else {
        170
    };
    let col = egui::Color32::from_rgba_unmultiplied(64, 226, 255, alpha);
    let stroke = egui::Stroke::new(if selected { 2.0 } else { 1.3 }, col);

    // Compact head/ear ring + forward directional chevron
    draw_wire_circle_3d(painter, proj, origin, right, fwd, 0.28, 16, stroke);
    let tip = origin + fwd * 0.65;
    proj.line(painter, origin, tip, stroke);
    proj.line(painter, tip, tip - fwd * 0.16 + right * 0.12, stroke);
    proj.line(painter, tip, tip - fwd * 0.16 - right * 0.12, stroke);
    // Ear markers on +/-X
    for sgn in [-1.0f32, 1.0] {
        let ear = origin + right * (0.32 * sgn);
        proj.line(painter, ear - up * 0.12, ear + up * 0.12, stroke);
    }
}

fn draw_audio_source_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    asrc: &AudioSourceComp,
    selected: bool,
    active: bool,
) {
    if !global.is_finite() {
        return;
    }
    let origin = global.w_axis.truncate();
    if !origin.is_finite() {
        return;
    }
    let alpha = if !active || !asrc.enabled {
        65
    } else if selected {
        235
    } else {
        125
    };
    // Shift outer ring color from cyan toward amber-orange when obstructed/occluded in Play!
    let obs = if asrc.runtime.current_obstruction.is_finite() {
        asrc.runtime.current_obstruction
    } else {
        0.0
    };
    let occ = if asrc.runtime.current_occlusion.is_finite() {
        asrc.runtime.current_occlusion
    } else {
        0.0
    };
    let muffle = obs.max(occ).clamp(0.0, 1.0);
    let r = (78.0 + muffle * 175.0).round() as u8;
    let g = (224.0 - muffle * 90.0).round() as u8;
    let b = (255.0 - muffle * 200.0).round() as u8;
    let outer_col = egui::Color32::from_rgba_unmultiplied(r, g, b, alpha);
    let inner_col = egui::Color32::from_rgba_unmultiplied(88, 240, 162, alpha);

    // Center speaker diamond
    if let Some(p2) = proj.project(origin) {
        painter.circle_stroke(
            p2,
            if selected { 6.0 } else { 4.2 },
            egui::Stroke::new(1.5, inner_col),
        );
    }

    if asrc.is_3d {
        let min_d = if asrc.min_distance.is_finite() {
            asrc.min_distance.clamp(0.1, 500.0)
        } else {
            1.5
        };
        let max_d = if asrc.max_distance.is_finite() {
            asrc.max_distance.clamp(min_d + 0.1, 2_000.0)
        } else {
            (min_d + 0.1).max(16.0)
        };
        // Visually cap attenuation rings safely so outer ring never inverts inside inner ring
        let vis_min = min_d.min(31.5);
        let vis_max = max_d.min(32.0).max(vis_min + 0.25);
        let inner_stroke = egui::Stroke::new(if selected { 1.6 } else { 1.0 }, inner_col);
        draw_wire_circle_3d(painter, proj, origin, Vec3::X, Vec3::Z, vis_min, 24, inner_stroke);
        if selected {
            draw_wire_circle_3d(painter, proj, origin, Vec3::X, Vec3::Y, vis_min, 20, inner_stroke);
            let outer_stroke = egui::Stroke::new(1.2, outer_col);
            draw_wire_circle_3d(painter, proj, origin, Vec3::X, Vec3::Z, vis_max, 32, outer_stroke);
        }

        // Directivity cone rays when directional (< 359 deg)
        if asrc.cone_outer_deg.is_finite() && asrc.cone_outer_deg < 359.0 {
            let fwd = (-global.z_axis.truncate()).normalize_or_zero();
            let right = global.x_axis.truncate().normalize_or_zero();
            let up = global.y_axis.truncate().normalize_or_zero();
            let fwd = if fwd.length_squared() > 1e-6 { fwd } else { Vec3::NEG_Z };
            let right = if right.length_squared() > 1e-6 { right } else { Vec3::X };
            let up = if up.length_squared() > 1e-6 { up } else { Vec3::Y };
            let half_rad = (asrc.cone_outer_deg.clamp(5.0, 359.0) * 0.5).to_radians();
            let cone_len = min_d.clamp(1.0, 6.0);
            let ring_center = origin + fwd * (cone_len * half_rad.cos());
            let ring_r = cone_len * half_rad.sin();
            let cone_stroke = egui::Stroke::new(1.1, outer_col);
            draw_wire_circle_3d(painter, proj, ring_center, right, up, ring_r, 18, cone_stroke);
            for dir in [right, -right, up, -up] {
                proj.line(painter, origin, ring_center + dir * ring_r, cone_stroke);
            }
        }
    }
}

fn draw_audio_room_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    room: &AudioRoomComp,
    selected: bool,
    active: bool,
) {
    if !global.is_finite() {
        return;
    }
    let alpha = if !active || !room.enabled {
        55
    } else if selected {
        225
    } else {
        115
    };
    let room_col = egui::Color32::from_rgba_unmultiplied(186, 128, 255, alpha);
    let width = if selected { 1.8 } else { 1.1 };

    match room.shape {
        AudioRoomShape::Box { half_extents } => {
            if half_extents.iter().all(|v| v.is_finite() && *v > 0.0) {
                draw_obb_wireframe(
                    painter,
                    proj,
                    global,
                    Vec3::from(half_extents),
                    room_col,
                    width,
                );
            }
        }
        AudioRoomShape::Sphere { radius } => {
            if radius.is_finite() && radius > 0.05 {
                let origin = global.w_axis.truncate();
                let st = egui::Stroke::new(width, room_col);
                draw_wire_circle_3d(painter, proj, origin, Vec3::X, Vec3::Z, radius, 28, st);
                draw_wire_circle_3d(painter, proj, origin, Vec3::X, Vec3::Y, radius, 24, st);
                draw_wire_circle_3d(painter, proj, origin, Vec3::Z, Vec3::Y, radius, 24, st);
            }
        }
    }

    // Spatial Portal frame (bright emerald when open, amber-gold when closed)
    if room.portal_enabled
        && room.portal_local_offset.iter().all(|v| v.is_finite())
        && room.portal_half_extents.iter().all(|v| v.is_finite() && *v > 0.0)
    {
        let portal_m = global * Mat4::from_translation(Vec3::from(room.portal_local_offset));
        let opening = if room.runtime.synced_to_wwise {
            room.runtime.effective_portal_opening
        } else {
            room.portal_opening
        };
        let portal_col = if opening >= 0.5 {
            egui::Color32::from_rgba_unmultiplied(72, 242, 165, alpha.max(170))
        } else {
            egui::Color32::from_rgba_unmultiplied(255, 186, 68, alpha.max(170))
        };
        draw_obb_wireframe(
            painter,
            proj,
            portal_m,
            Vec3::from(room.portal_half_extents),
            portal_col,
            if selected { 2.2 } else { 1.5 },
        );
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

fn draw_spline_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    global: Mat4,
    sp: &engine_curve::SplineComp,
    selected: bool,
    active: bool,
) {
    if !global.is_finite() {
        return;
    }
    let lut = sp.lut_readonly();
    if lut.samples.len() < 2 {
        return;
    }
    let [r, g, b, a] = sp.gizmo_color;
    let alpha = if !active {
        65
    } else if selected {
        a.max(220)
    } else {
        (a / 2).max(110)
    };
    let curve_col = egui::Color32::from_rgba_unmultiplied(r, g, b, alpha);
    let curve_stroke = egui::Stroke::new(if selected { 2.2 } else { 1.3 }, curve_col);
    let ribbon_col = egui::Color32::from_rgba_unmultiplied(r, g, b, (alpha / 2).max(45));
    let ribbon_stroke = egui::Stroke::new(1.0, ribbon_col);

    for win in lut.samples.windows(2) {
        let a_ws = win[0].transform_world(global);
        let b_ws = win[1].transform_world(global);
        proj.line(painter, a_ws.pos_vec(), b_ws.pos_vec(), curve_stroke);
        if selected && sp.show_width_ribbon {
            let hw0 = a_ws.width * 0.5;
            let hw1 = b_ws.width * 0.5;
            proj.line(
                painter,
                a_ws.pos_vec() - a_ws.binormal_vec() * hw0,
                b_ws.pos_vec() - b_ws.binormal_vec() * hw1,
                ribbon_stroke,
            );
            proj.line(
                painter,
                a_ws.pos_vec() + a_ws.binormal_vec() * hw0,
                b_ws.pos_vec() + b_ws.binormal_vec() * hw1,
                ribbon_stroke,
            );
        }
    }

    if selected {
        let knob_col = egui::Color32::from_rgb(255, 224, 96);
        let handle_col = egui::Color32::from_rgba_unmultiplied(255, 165, 95, 190);
        let handle_stroke = egui::Stroke::new(1.1, handle_col);
        for pt in &sp.spline.points {
            let wp = global.transform_point3(Vec3::from(pt.pos));
            if let Some(p2) = proj.project(wp) {
                painter.circle_filled(p2, 4.2, knob_col);
                painter.circle_stroke(p2, 4.2, egui::Stroke::new(1.0, egui::Color32::BLACK));
            }
            if sp.spline.kind == engine_curve::CurveKind::CubicBezier {
                let hi = global.transform_point3(Vec3::from(pt.pos) + Vec3::from(pt.handle_in));
                let ho = global.transform_point3(Vec3::from(pt.pos) + Vec3::from(pt.handle_out));
                proj.line(painter, wp, hi, handle_stroke);
                proj.line(painter, wp, ho, handle_stroke);
                for h_pt in [hi, ho] {
                    if let Some(hp2) = proj.project(h_pt) {
                        painter.circle_filled(hp2, 2.8, handle_col);
                    }
                }
            }
        }
    }
}

fn draw_virtual_camera_gizmo(
    painter: &egui::Painter,
    proj: &Projector<'_>,
    world: &GameWorld,
    global: Mat4,
    vc: &engine_cinematics::VirtualCameraComp,
    selected: bool,
    active: bool,
) {
    let origin = global.transform_point3(Vec3::ZERO);
    let fwd = (-global.z_axis.truncate()).normalize_or_zero();
    let fwd = if fwd.length_squared() > 0.25 { fwd } else { Vec3::NEG_Z };
    let right = global.x_axis.truncate().normalize_or_zero();
    let up = global.y_axis.truncate().normalize_or_zero();

    let alpha = if !active || !vc.enabled {
        70
    } else if selected {
        245
    } else {
        165
    };
    let frustum_col = egui::Color32::from_rgba_unmultiplied(92, 224, 255, alpha);
    let stroke = egui::Stroke::new(if selected { 1.9 } else { 1.2 }, frustum_col);

    let depth = 1.25f32;
    let half_h = match vc.lens.projection {
        ProjectionMode::Perspective => (vc.lens.fov_y_deg.to_radians() * 0.5).tan() * depth,
        ProjectionMode::Orthographic => (vc.lens.ortho_half_height * 0.25).clamp(0.25, 1.5),
    };
    let half_w = half_h * 1.6;
    let fc = origin + fwd * depth;
    let c0 = fc - right * half_w + up * half_h;
    let c1 = fc + right * half_w + up * half_h;
    let c2 = fc + right * half_w - up * half_h;
    let c3 = fc - right * half_w - up * half_h;
    for corner in [c0, c1, c2, c3] {
        proj.line(painter, origin, corner, stroke);
    }
    proj.line(painter, c0, c1, stroke);
    proj.line(painter, c1, c2, stroke);
    proj.line(painter, c2, c3, stroke);
    proj.line(painter, c3, c0, stroke);

    if let engine_cinematics::CameraAimMode::LookAtTarget {
        target_entity,
        offset,
        ..
    } = &vc.aim
    {
        if let Some(te) = world.hecs_entity(EntityId(*target_entity)) {
            if let Ok(tg) = world.ecs.get::<&GlobalTransform>(te) {
                let target_pt = tg.0.transform_point3(Vec3::ZERO) + Vec3::from(*offset);
                let arm_col = if vc.spring_arm.as_ref().map(|s| s.enabled).unwrap_or(false) {
                    egui::Color32::from_rgba_unmultiplied(255, 195, 85, alpha)
                } else {
                    egui::Color32::from_rgba_unmultiplied(120, 240, 175, alpha)
                };
                proj.line(painter, origin, target_pt, egui::Stroke::new(1.3, arm_col));
            }
        }
    }
}

/// Ray-plane intersection returning world hit point (None when nearly parallel or behind ray).
fn ray_intersect_plane(ro: Vec3, rd: Vec3, plane_origin: Vec3, plane_normal: Vec3) -> Option<Vec3> {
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
        let mut sys = GizmoSystem::default();
        assert_eq!(sys.mode, GizmoMode::Translate);
        assert_eq!(sys.space, GizmoSpace::World);
        sys.space = sys.space.toggle();
        assert_eq!(sys.space, GizmoSpace::Local);
        assert!(sys.snap.grid_step > 0.0 && sys.snap.angle_step_deg > 0.0);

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
