//! Built-in `GizmoProvider` visualizers for all SplaX core engine components and `DebugDrawQueue`.
//!
//! Strictly decoupled from any legacy element/physics modules; uses only core ECS components
//! (`GlobalTransform` / `Transform`) and `GizmoDrawer`.

use crate::gizmos::drawer::GizmoDrawer;
use crate::gizmos::registry::{GizmoCategory, GizmoContext, GizmoProvider, GizmoRegistry};
use engine_anim::SkeletonComp;
use engine_audio::{AudioListenerComp, AudioRoomComp, AudioRoomShape, AudioSourceComp};
use engine_core::camera::ProjectionMode;
use engine_debug::{DebugDrawQueue, DebugPrimitive};
use engine_ecs::components::{
    AreaLightShape, CameraComp, ClothPinMode, ClothSheetComp, DirectionalLightComp, EntityId,
    ForceFieldComp, ForceFieldKind, GlobalTransform, MpmBodyComp, MpmMaterialKind,
    ParticleVolumeComp, PointLightComp, RectLightComp, SpotLightComp, Transform,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::{
    CharacterControllerComp, NavAgentComp, NavGoal, NavGridComp, TriggerShape, TriggerVolumeComp,
};
use engine_splat::ProceduralSdfComp;
use engine_splat::sdf::{CsgOp, bounds_with_modifiers};
use engine_splat::sprite_extrude::{SpriteExtrudeComp, SpriteExtrudeProfile};
use glam::{Mat4, Vec3};

/// Compute an entity's world-space origin using ECS `GlobalTransform` (falling back to `Transform::pos`).
/// Returns `None` if the entity no longer exists (despawned) or has non-finite coordinates.
pub fn entity_world_pos(world: &GameWorld, id: EntityId) -> Option<Vec3> {
    let e = world.hecs_entity(id)?;
    let pos = world
        .ecs
        .get::<&GlobalTransform>(e)
        .ok()
        .map(|g| g.0.transform_point3(Vec3::ZERO))
        .or_else(|| {
            world
                .ecs
                .get::<&Transform>(e)
                .ok()
                .map(|t| Vec3::from_array(t.pos))
        })?;
    pos.is_finite().then_some(pos)
}

#[inline]
fn entity_global(world: &GameWorld, id: EntityId) -> Mat4 {
    world
        .hecs_entity(id)
        .and_then(|e| {
            world
                .ecs
                .get::<&GlobalTransform>(e)
                .ok()
                .map(|g| g.0)
                .or_else(|| world.ecs.get::<&Transform>(e).ok().map(|t| t.to_mat4()))
        })
        .filter(|m| m.is_finite())
        .unwrap_or(Mat4::IDENTITY)
}

/// Register all SplaX built-in component & runtime `GizmoProvider`s.
pub fn register_builtin_providers(registry: &mut GizmoRegistry) {
    registry.register(Box::new(WorldAxesGizmo));
    registry.register(Box::new(LightsGizmo));
    registry.register(Box::new(CamerasGizmo));
    registry.register(Box::new(GameplayGizmo));
    registry.register(Box::new(TriggersGizmo));
    registry.register(Box::new(NavigationGizmo));
    registry.register(Box::new(AudioGizmo));
    registry.register(Box::new(PhysicsGizmo));
    registry.register(Box::new(SkeletonGizmo));
    registry.register(Box::new(SplinesGizmo));
    registry.register(Box::new(VolumesGizmo));
    registry.register(Box::new(UserDebugDrawGizmo));
}

// ─────────────────────────── 1. World Axes ───────────────────────────

struct WorldAxesGizmo;
impl GizmoProvider for WorldAxesGizmo {
    fn id(&self) -> &'static str {
        "builtin.world_axes"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::WorldAxes
    }
    fn label(&self) -> &'static str {
        "World Origin Axes"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        if !ctx.is_category_active(GizmoCategory::WorldAxes) {
            return;
        }
        g.with_thickness(2.0, |g| {
            g.draw_axes(Vec3::ZERO, 1.5, true);
        });
    }
}

// ─────────────────────────── 2. Lights (Directional / Point / Spot / Area) ───────────────────────────

struct LightsGizmo;
impl GizmoProvider for LightsGizmo {
    fn id(&self) -> &'static str {
        "builtin.lights"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Lights
    }
    fn label(&self) -> &'static str {
        "Lights"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, dl)) in ctx.world.ecs.query::<(&EntityId, &DirectionalLightComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Lights) else {
                continue;
            };
            let global = entity_global(ctx.world, id);
            draw_directional_light(g, global, dl, flags.is_selected(), flags.is_active());
        }

        for (_, (&id, pl)) in ctx.world.ecs.query::<(&EntityId, &PointLightComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Lights) else {
                continue;
            };
            let Some(pos) = entity_world_pos(ctx.world, id) else {
                continue;
            };
            draw_point_light(
                g,
                pos,
                pl,
                flags.is_selected(),
                flags.is_active(),
                flags.is_play_mode(),
            );
        }

        for (_, (&id, sl)) in ctx.world.ecs.query::<(&EntityId, &SpotLightComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Lights) else {
                continue;
            };
            let global = entity_global(ctx.world, id);
            draw_spot_light(g, global, sl, flags.is_selected(), flags.is_active());
        }

        for (_, (&id, al)) in ctx.world.ecs.query::<(&EntityId, &RectLightComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Lights) else {
                continue;
            };
            let global = entity_global(ctx.world, id);
            draw_area_light(g, global, al, flags.is_selected(), flags.is_active());
        }
    }
}

fn draw_directional_light(
    g: &mut GizmoDrawer<'_>,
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
    g.with_style(col, width, |g| {
        g.draw_ring_2d(origin, if selected { 7.5 } else { 5.5 });
        let ray_len = 1.15;
        let ring_r = 0.24;
        g.draw_arrow(origin, origin + ray_dir * ray_len);
        g.with_thickness(width * 0.8, |g| {
            for i in 0..4 {
                let a = (i as f32) * std::f32::consts::FRAC_PI_2;
                let off = (right * a.cos() + up * a.sin()) * ring_r;
                g.draw_arrow(origin + off, origin + off + ray_dir * (ray_len * 0.78));
            }
        });
    });
}

fn draw_point_light(
    g: &mut GizmoDrawer<'_>,
    pos: Vec3,
    pl: &PointLightComp,
    selected: bool,
    active: bool,
    play_mode: bool,
) {
    let alpha = if !active || !pl.enabled {
        70
    } else if selected {
        245
    } else {
        165
    };
    let col = egui::Color32::from_rgba_unmultiplied(
        (pl.color[0].clamp(0.35, 1.0) * 255.0).round() as u8,
        (pl.color[1].clamp(0.35, 1.0) * 235.0).round() as u8,
        (pl.color[2].clamp(0.2, 1.0) * 180.0).round() as u8,
        alpha,
    );
    let r = if pl.radius.is_finite() {
        pl.radius.clamp(0.3, 16.0)
    } else {
        4.0
    };
    g.with_style(col, if selected { 1.6 } else { 1.1 }, |g| {
        g.draw_ring_2d(pos, if selected { 6.5 } else { 5.0 });
        let ring_col =
            egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), (alpha / 2).max(55));
        g.with_style(ring_col, if selected { 1.3 } else { 1.0 }, |g| {
            g.draw_wire_circle(pos, Vec3::X, Vec3::Z, r, 24);
            if selected || play_mode {
                g.draw_wire_circle(pos, Vec3::X, Vec3::Y, r, 20);
                g.draw_wire_circle(pos, Vec3::Y, Vec3::Z, r, 20);
            }
        });
    });
}

fn draw_spot_light(
    g: &mut GizmoDrawer<'_>,
    global: Mat4,
    sl: &SpotLightComp,
    selected: bool,
    active: bool,
) {
    let origin = global.transform_point3(Vec3::ZERO);
    let fwd = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
    let fwd = if fwd.length_squared() > 1e-4 {
        fwd
    } else {
        Vec3::NEG_Y
    };
    let right = global.transform_vector3(Vec3::X).normalize_or_zero();
    let right = if right.length_squared() > 1e-4 {
        right
    } else {
        Vec3::X
    };
    let up = right.cross(fwd).normalize_or_zero();
    let alpha = if !active || !sl.enabled {
        70
    } else if selected {
        245
    } else {
        160
    };
    let col = egui::Color32::from_rgba_unmultiplied(
        (sl.color[0].clamp(0.35, 1.0) * 255.0).round() as u8,
        (sl.color[1].clamp(0.35, 1.0) * 240.0).round() as u8,
        (sl.color[2].clamp(0.25, 1.0) * 200.0).round() as u8,
        alpha,
    );
    let range = if sl.radius.is_finite() {
        sl.radius.clamp(0.5, 10.0)
    } else {
        4.0
    };
    let outer_rad = sl.outer_cone_deg.clamp(5.0, 85.0).to_radians();
    let ring_center = origin + fwd * (range * outer_rad.cos());
    let ring_r = range * outer_rad.sin();

    g.with_style(col, if selected { 1.7 } else { 1.1 }, |g| {
        g.draw_ring_2d(origin, if selected { 6.0 } else { 4.5 });
        g.draw_wire_circle(ring_center, right, up, ring_r, 24);
        for d in [right, -right, up, -up] {
            g.draw_line(origin, ring_center + d * ring_r);
        }
        if selected {
            let inner_rad = sl.inner_cone_deg.clamp(1.0, sl.outer_cone_deg.max(1.0)).to_radians();
            let in_c = origin + fwd * (range * inner_rad.cos());
            let in_r = range * inner_rad.sin();
            let dim = egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), alpha / 2);
            g.with_style(dim, 1.0, |g| {
                g.draw_wire_circle(in_c, right, up, in_r, 20);
            });
        }
    });
}

fn draw_area_light(
    g: &mut GizmoDrawer<'_>,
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
    let w = if selected { 2.0 } else { 1.25 };
    let dim_w = if selected { 1.3 } else { 0.9 };

    g.with_style(col, w, |g| match light.shape {
        AreaLightShape::Rect => {
            let c0 = origin - right * hw - up * hh;
            let c1 = origin + right * hw - up * hh;
            let c2 = origin + right * hw + up * hh;
            let c3 = origin - right * hw + up * hh;
            if selected {
                g.draw_quad(c0, c1, c2, c3, 28);
            }
            g.draw_line_strip(&[c0, c1, c2, c3], true);
            g.with_style(dim_col, dim_w, |g| {
                g.draw_line(c0, c2);
                g.draw_line(c1, c3);
            });
            let arrow_len = (hw.max(hh) * 0.85).clamp(0.35, 1.6);
            g.draw_arrow(origin, origin + normal * arrow_len);
            if light.two_sided {
                g.with_style(dim_col, dim_w, |g| {
                    g.draw_arrow(origin, origin - normal * (arrow_len * 0.7));
                });
            }
            if light.barn_door_length > 1e-3 && light.barn_door_angle_deg < 87.5 {
                let rad = light.barn_door_angle_deg.clamp(10.0, 88.0).to_radians();
                let (s, c) = rad.sin_cos();
                let bl = light.barn_door_length;
                let fwd = normal * (bl * c);
                let out_x = right * (bl * s);
                let out_y = up * (bl * s);
                g.with_style(dim_col, dim_w, |g| {
                    for (a, b, out) in [
                        (c1, c2, out_x),
                        (c0, c3, -out_x),
                        (c2, c3, out_y),
                        (c0, c1, -out_y),
                    ] {
                        g.draw_line(a, a + fwd + out);
                        g.draw_line(b, b + fwd + out);
                        g.draw_line(a + fwd + out, b + fwd + out);
                    }
                });
            }
        }
        AreaLightShape::Disk => {
            const SEGS: usize = 28;
            for i in 0..SEGS {
                let a0 = (i as f32 / SEGS as f32) * std::f32::consts::TAU;
                let a1 = ((i + 1) as f32 / SEGS as f32) * std::f32::consts::TAU;
                let p0 = origin + right * (a0.cos() * hw) + up * (a0.sin() * hh);
                let p1 = origin + right * (a1.cos() * hw) + up * (a1.sin() * hh);
                g.draw_line(p0, p1);
            }
            let arrow_len = (hw.max(hh) * 0.85).clamp(0.35, 1.6);
            g.draw_arrow(origin, origin + normal * arrow_len);
            if light.two_sided {
                g.with_style(dim_col, dim_w, |g| {
                    g.draw_arrow(origin, origin - normal * (arrow_len * 0.7));
                });
            }
        }
        AreaLightShape::Tube => {
            let p_l = origin - right * hw;
            let p_r = origin + right * hw;
            g.draw_wire_circle(p_l, up, normal, tr, 16);
            g.draw_wire_circle(p_r, up, normal, tr, 16);
            for dir_o in [up * tr, -up * tr, normal * tr, -normal * tr] {
                g.draw_line(p_l + dir_o, p_r + dir_o);
            }
            g.with_style(dim_col, dim_w, |g| {
                g.draw_line(p_l, p_r);
            });
        }
    });
}

// ─────────────────────────── 3. Cameras ───────────────────────────

struct CamerasGizmo;
impl GizmoProvider for CamerasGizmo {
    fn id(&self) -> &'static str {
        "builtin.cameras"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Cameras
    }
    fn label(&self) -> &'static str {
        "Cameras & Virtual Cameras"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, cc)) in ctx.world.ecs.query::<(&EntityId, &CameraComp)>().iter() {
            if ctx.skip_camera_entity == Some(id) {
                continue;
            }
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Cameras) else {
                continue;
            };
            let global = entity_global(ctx.world, id);
            draw_camera_frustum(g, global, cc, flags.is_selected(), flags.is_active());
        }

        for (_, (&id, vc)) in ctx
            .world
            .ecs
            .query::<(&EntityId, &engine_cinematics::VirtualCameraComp)>()
            .iter()
        {
            if ctx.skip_camera_entity == Some(id) {
                continue;
            }
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Cameras) else {
                continue;
            };
            let global = entity_global(ctx.world, id);
            draw_virtual_camera(g, ctx.world, global, vc, flags.is_selected(), flags.is_active());
        }
    }
}

fn draw_camera_frustum(
    g: &mut GizmoDrawer<'_>,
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

    let origin = global.transform_point3(Vec3::ZERO);
    let mut fwd = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
    if fwd.length_squared() < 1e-4 {
        fwd = Vec3::NEG_Z;
    }
    let up = global.transform_vector3(Vec3::Y).normalize_or_zero();
    let mut right = fwd.cross(up).normalize_or_zero();
    if right.length_squared() < 1e-4 {
        right = fwd.cross(Vec3::X).normalize_or_zero();
    }
    let up = right.cross(fwd).normalize_or_zero();
    let unscaled = Mat4::from_cols(
        right.extend(0.0),
        up.extend(0.0),
        (-fwd).extend(0.0),
        origin.extend(1.0),
    );

    let aspect = 16.0 / 10.0;
    let near_d = 0.28f32;
    let far_d = 1.35f32;

    g.with_matrix(unscaled, |g| {
        g.with_style(col, width, |g| match cam.projection {
            ProjectionMode::Perspective => {
                g.draw_frustum(Vec3::ZERO, cam.fov_y_deg.clamp(15.0, 100.0), far_d, near_d, aspect);
                let fh = far_d * (cam.fov_y_deg.clamp(15.0, 100.0).to_radians() * 0.5).tan();
                let fw = fh * aspect;
                g.draw_line(
                    Vec3::new(-fw * 0.35, fh, -far_d),
                    Vec3::new(0.0, fh + fh * 0.35, -far_d),
                );
                g.draw_line(
                    Vec3::new(fw * 0.35, fh, -far_d),
                    Vec3::new(0.0, fh + fh * 0.35, -far_d),
                );
            }
            ProjectionMode::Orthographic => {
                let h = (cam.ortho_half_height * 0.22).clamp(0.25, 0.9);
                let w = h * aspect;
                g.draw_wire_box(
                    Vec3::new(0.0, 0.0, -(near_d + far_d) * 0.5),
                    Vec3::new(w, h, (far_d - near_d) * 0.5),
                );
                g.draw_line(
                    Vec3::new(-w * 0.35, h, -far_d),
                    Vec3::new(0.0, h + h * 0.35, -far_d),
                );
                g.draw_line(
                    Vec3::new(w * 0.35, h, -far_d),
                    Vec3::new(0.0, h + h * 0.35, -far_d),
                );
            }
        });
    });
}

fn draw_virtual_camera(
    g: &mut GizmoDrawer<'_>,
    world: &GameWorld,
    global: Mat4,
    vc: &engine_cinematics::VirtualCameraComp,
    selected: bool,
    active: bool,
) {
    let origin = global.transform_point3(Vec3::ZERO);
    let fwd = (-global.z_axis.truncate()).normalize_or_zero();
    let fwd = if fwd.length_squared() > 0.25 {
        fwd
    } else {
        Vec3::NEG_Z
    };
    let right = global.x_axis.truncate().normalize_or_zero();
    let up = global.y_axis.truncate().normalize_or_zero();

    let alpha = if !active || !vc.enabled {
        70
    } else if selected {
        245
    } else {
        165
    };
    let frustum_col = match vc.body {
        engine_cinematics::CameraBodyMode::External => {
            egui::Color32::from_rgba_unmultiplied(110, 245, 210, alpha)
        }
        _ => egui::Color32::from_rgba_unmultiplied(92, 224, 255, alpha),
    };
    let depth = 1.25f32;
    let half_h = match vc.lens.projection {
        ProjectionMode::Perspective => (vc.lens.fov_y_deg.to_radians() * 0.5).tan() * depth,
        ProjectionMode::Orthographic => (vc.lens.ortho_half_height * 0.25).clamp(0.25, 1.5),
    };
    let half_w = half_h * 1.6;
    let fc = origin + fwd * depth;
    let corners = [
        fc - right * half_w + up * half_h,
        fc + right * half_w + up * half_h,
        fc + right * half_w - up * half_h,
        fc - right * half_w - up * half_h,
    ];
    let top_mid = (corners[0] + corners[1]) * 0.5;
    let tip = top_mid + up * (half_h * 0.35);
    let chev_l = top_mid - right * (half_w * 0.22);
    let chev_r = top_mid + right * (half_w * 0.22);
    g.with_style(frustum_col, if selected { 1.9 } else { 1.2 }, |g| {
        for c in corners {
            g.draw_line(origin, c);
        }
        g.draw_line_strip(&corners, true);
        // Up-direction chevron above top frustum edge so camera roll & orientation are clear
        g.draw_line(chev_l, tip);
        g.draw_line(tip, chev_r);
    });

    // Body-mode indicators (FollowTarget tether, DollyOnSpline link, External marker)
    match &vc.body {
        engine_cinematics::CameraBodyMode::Fixed => {}
        engine_cinematics::CameraBodyMode::FollowTarget { target_entity, .. } => {
            if let Some(tpos) = entity_world_pos(world, EntityId(*target_entity)) {
                let follow_col = egui::Color32::from_rgba_unmultiplied(255, 195, 85, alpha);
                g.with_style(follow_col, 1.3, |g| g.draw_line(origin, tpos));
            }
        }
        engine_cinematics::CameraBodyMode::DollyOnSpline { spline_entity, .. } => {
            if let Some(spos) = entity_world_pos(world, EntityId(*spline_entity)) {
                let rail_col = egui::Color32::from_rgba_unmultiplied(195, 130, 255, alpha);
                g.with_style(rail_col, 1.3, |g| g.draw_line(origin, spos));
            }
        }
        engine_cinematics::CameraBodyMode::External => {
            if let Some(sp) = g.project(origin) {
                g.painter().text(
                    sp + egui::vec2(8.0, -14.0),
                    egui::Align2::LEFT_CENTER,
                    "EXT",
                    egui::FontId::monospace(10.0),
                    frustum_col,
                );
            }
        }
    }

    if let engine_cinematics::CameraAimMode::LookAtTarget {
        target_entity,
        offset,
        ..
    } = &vc.aim
    {
        if let Some(target_base) = entity_world_pos(world, EntityId(*target_entity)) {
            let target_pt = target_base + Vec3::from(*offset);
            let aim_col = egui::Color32::from_rgba_unmultiplied(120, 240, 175, alpha);
            let cross = 0.16f32;
            g.with_style(aim_col, 1.3, |g| {
                g.draw_line(origin, target_pt);
            });
            g.with_style(aim_col, 1.2, |g| {
                g.draw_line(target_pt - Vec3::X * cross, target_pt + Vec3::X * cross);
                g.draw_line(target_pt - Vec3::Y * cross, target_pt + Vec3::Y * cross);
            });
        }
    }
}

// ─────────────────────────── 4. Gameplay / Character Controller (KCC) ───────────────────────────

struct GameplayGizmo;
impl GizmoProvider for GameplayGizmo {
    fn id(&self) -> &'static str {
        "builtin.gameplay_kcc"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Gameplay
    }
    fn label(&self) -> &'static str {
        "Character Controller (KCC)"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, cc)) in ctx
            .world
            .ecs
            .query::<(&EntityId, &CharacterControllerComp)>()
            .iter()
        {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Gameplay) else {
                continue;
            };
            let global = entity_global(ctx.world, id);
            draw_kcc(
                g,
                global,
                cc,
                flags.is_selected(),
                flags.is_active(),
                flags.is_play_mode(),
            );
        }
    }
}

fn draw_kcc(
    g: &mut GizmoDrawer<'_>,
    global: Mat4,
    cc: &CharacterControllerComp,
    selected: bool,
    active: bool,
    play_mode: bool,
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
    let snap = cc.inspect_snapshot();
    let airborne = cc.runtime.step_count > 0 && !snap.grounded;
    let alpha = if !active || !cc.enabled {
        70
    } else if selected || play_mode {
        240
    } else {
        165
    };
    let col = if airborne {
        egui::Color32::from_rgba_unmultiplied(255, 195, 72, alpha)
    } else {
        egui::Color32::from_rgba_unmultiplied(88, 242, 138, alpha)
    };
    let width = if selected || play_mode { 1.6 } else { 1.15 };

    g.with_style(col, width, |g| {
        // Foot ground ring + capsule
        g.draw_wire_circle(foot + Vec3::Y * 0.02, Vec3::X, Vec3::Z, r * 0.85, 16);
        let half_cyl = ((h - r * 2.0) * 0.5).max(0.0);
        g.draw_wire_capsule(foot + Vec3::Y * (h * 0.5), r, half_cyl);

        // Facing yaw arrow along local +Z
        let mut fwd = global.transform_vector3(Vec3::Z);
        fwd.y = 0.0;
        let fwd = if fwd.length_squared() > 1e-4 {
            fwd.normalize()
        } else {
            Vec3::Z
        };
        g.draw_arrow(
            foot + Vec3::Y * (h * 0.5),
            foot + Vec3::Y * (h * 0.5) + fwd * (r + 0.55),
        );

        // Play-mode live velocity vector + telemetry badge
        if play_mode {
            let vel = Vec3::from_array(snap.velocity);
            if vel.is_finite() && vel.length() > 0.12 {
                let v_start = foot + Vec3::Y * (h * 0.5);
                let v_end = v_start + vel * 0.28;
                g.with_style(egui::Color32::from_rgb(84, 224, 255), 2.2, |g| {
                    g.draw_arrow(v_start, v_end);
                });
            }
            let state_tag = if snap.grounded { "GND" } else { "AIR" };
            let lbl = format!(
                "KCC r={:.2} h={:.2} | v={:.1}m/s [{}]",
                r, h, snap.horizontal_speed, state_tag
            );
            g.draw_badge(foot + Vec3::Y * (h + 0.28), &lbl);
        }
    });
}

// ─────────────────────────── 5. Trigger Volumes ───────────────────────────

struct TriggersGizmo;
impl GizmoProvider for TriggersGizmo {
    fn id(&self) -> &'static str {
        "builtin.triggers"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Triggers
    }
    fn label(&self) -> &'static str {
        "Trigger Volumes"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, tv)) in ctx
            .world
            .ecs
            .query::<(&EntityId, &TriggerVolumeComp)>()
            .iter()
        {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Triggers) else {
                continue;
            };
            let global = entity_global(ctx.world, id);
            draw_trigger(g, global, tv, flags.is_selected(), flags.is_active());
        }
    }
}

fn draw_trigger(
    g: &mut GizmoDrawer<'_>,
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
    let safe_dim = |v: f32, def: f32, lo: f32, hi: f32| {
        if v.is_finite() { v.clamp(lo, hi) } else { def }
    };

    g.with_matrix(global, |g| {
        g.with_style(col, width, |g| match tv.shape {
            TriggerShape::Box { .. } => {
                let he = tv.shape.local_half_extents();
                if triggered || selected {
                    g.draw_cube(Vec3::ZERO, he * 2.0, if triggered { 36 } else { 22 });
                } else {
                    g.draw_wire_box(Vec3::ZERO, he);
                }
            }
            TriggerShape::Sphere { radius } => {
                let r = safe_dim(radius, 1.0, 0.05, 50.0);
                g.draw_wire_sphere(Vec3::ZERO, r, 20);
            }
            TriggerShape::Cylinder {
                radius,
                half_height,
            } => {
                let r = safe_dim(radius, 0.8, 0.05, 50.0);
                let hh = safe_dim(half_height, 0.8, 0.05, 50.0);
                g.draw_wire_cylinder(Vec3::ZERO, r, hh);
            }
            TriggerShape::Capsule {
                radius,
                half_height,
            } => {
                let r = safe_dim(radius, 0.6, 0.05, 50.0);
                let hh = safe_dim(half_height, 0.8, 0.0, 50.0);
                g.draw_wire_capsule(Vec3::ZERO, r, hh);
            }
        });
    });
}

// ─────────────────────────── 6. Navigation (NavGrid & NavAgent) ───────────────────────────

struct NavigationGizmo;
impl GizmoProvider for NavigationGizmo {
    fn id(&self) -> &'static str {
        "builtin.navigation"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Navigation
    }
    fn label(&self) -> &'static str {
        "Navigation (NavGrid & Agents)"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, ng)) in ctx.world.ecs.query::<(&EntityId, &NavGridComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Navigation) else {
                continue;
            };
            draw_nav_grid(g, ng, flags.is_selected(), flags.is_active());
        }

        for (_, (&id, na)) in ctx.world.ecs.query::<(&EntityId, &NavAgentComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Navigation) else {
                continue;
            };
            let Some(pos) = entity_world_pos(ctx.world, id) else {
                continue;
            };
            draw_nav_agent(g, pos, na, flags.is_selected(), flags.is_active());
        }
    }
}

fn draw_nav_grid(g: &mut GizmoDrawer<'_>, ng: &NavGridComp, selected: bool, active: bool) {
    let alpha = if !active || !ng.enabled {
        55
    } else if selected {
        220
    } else {
        110
    };
    let bounds_col = egui::Color32::from_rgba_unmultiplied(72, 212, 245, alpha);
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
        g.with_style(bounds_col, if selected { 1.5 } else { 0.9 }, |g| {
            g.draw_line_strip(&corners, true);
        });
    }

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
                    let col = if sp.hazard_cost > 3.0 {
                        egui::Color32::from_rgba_unmultiplied(255, 92, 62, alpha)
                    } else if sp.hazard_cost > 1.3 {
                        egui::Color32::from_rgba_unmultiplied(252, 190, 64, alpha)
                    } else {
                        egui::Color32::from_rgba_unmultiplied(72, 232, 180, alpha)
                    };
                    g.with_color(col, |g| {
                        g.draw_point(Vec3::new(wx, sp.y + 0.03, wz), dot_r);
                    });
                }
            }
        }
    }

    let link_col =
        egui::Color32::from_rgba_unmultiplied(255, 214, 74, if selected { 245 } else { 165 });
    g.with_style(link_col, if selected { 1.8 } else { 1.2 }, |g| {
        for link in &ng.off_mesh_links {
            let a = Vec3::from(link.start);
            let b = Vec3::from(link.end);
            let mut prev = a;
            for step in 1..=8 {
                let t = step as f32 / 8.0;
                let arc = 4.0 * t * (1.0 - t) * 0.65;
                let cur = a.lerp(b, t) + Vec3::Y * arc;
                g.draw_line(prev, cur);
                prev = cur;
            }
        }
    });
}

fn draw_nav_agent(
    g: &mut GizmoDrawer<'_>,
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

    if !na.runtime.current_path.is_empty() {
        let path_col = egui::Color32::from_rgba_unmultiplied(52, 240, 255, alpha);
        g.with_style(path_col, if selected { 2.2 } else { 1.4 }, |g| {
            let mut prev = world_pos + Vec3::Y * 0.14;
            for wp in na.runtime.current_path.iter().skip(na.runtime.waypoint_idx) {
                let p = Vec3::from(*wp) + Vec3::Y * 0.14;
                g.draw_line(prev, p);
                g.draw_point(p, 2.6);
                prev = p;
            }
        });
    }

    match &na.goal {
        NavGoal::Patrol {
            waypoints,
            loop_patrol,
            ..
        } if !waypoints.is_empty() => {
            let patrol_col = egui::Color32::from_rgba_unmultiplied(238, 122, 255, alpha);
            g.with_style(patrol_col, if selected { 1.6 } else { 1.0 }, |g| {
                for i in 0..waypoints.len() {
                    let a = Vec3::from(waypoints[i]) + Vec3::Y * 0.10;
                    g.draw_ring_2d(a, 4.0);
                    if i + 1 < waypoints.len() {
                        let b = Vec3::from(waypoints[i + 1]) + Vec3::Y * 0.10;
                        g.draw_line(a, b);
                    } else if *loop_patrol && waypoints.len() > 2 {
                        let b = Vec3::from(waypoints[0]) + Vec3::Y * 0.10;
                        g.draw_line(a, b);
                    }
                }
            });
        }
        NavGoal::Point { pos } => {
            let goal_col = egui::Color32::from_rgba_unmultiplied(255, 224, 72, alpha);
            g.with_style(goal_col, 1.5, |g| {
                g.draw_ring_2d(Vec3::from(*pos) + Vec3::Y * 0.12, 5.0);
            });
        }
        _ => {}
    }
}

// ─────────────────────────── 7. Audio ───────────────────────────

struct AudioGizmo;
impl GizmoProvider for AudioGizmo {
    fn id(&self) -> &'static str {
        "builtin.audio"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Audio
    }
    fn label(&self) -> &'static str {
        "Audio (Sources, Listeners & Rooms)"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, al)) in ctx.world.ecs.query::<(&EntityId, &AudioListenerComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Audio) else {
                continue;
            };
            draw_audio_listener(
                g,
                entity_global(ctx.world, id),
                al,
                flags.is_selected(),
                flags.is_active(),
            );
        }

        for (_, (&id, asrc)) in ctx.world.ecs.query::<(&EntityId, &AudioSourceComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Audio) else {
                continue;
            };
            draw_audio_source(
                g,
                entity_global(ctx.world, id),
                asrc,
                flags.is_selected(),
                flags.is_active(),
            );
        }

        for (_, (&id, room)) in ctx.world.ecs.query::<(&EntityId, &AudioRoomComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Audio) else {
                continue;
            };
            draw_audio_room(
                g,
                entity_global(ctx.world, id),
                room,
                flags.is_selected(),
                flags.is_active(),
            );
        }
    }
}

fn draw_audio_listener(
    g: &mut GizmoDrawer<'_>,
    global: Mat4,
    al: &AudioListenerComp,
    selected: bool,
    active: bool,
) {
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
    g.with_style(col, if selected { 2.0 } else { 1.3 }, |g| {
        g.draw_wire_circle(origin, right, fwd, 0.28, 16);
        let tip = origin + fwd * 0.65;
        g.draw_line(origin, tip);
        g.draw_line(tip, tip - fwd * 0.16 + right * 0.12);
        g.draw_line(tip, tip - fwd * 0.16 - right * 0.12);
        for sgn in [-1.0f32, 1.0] {
            let ear = origin + right * (0.32 * sgn);
            g.draw_line(ear - up * 0.12, ear + up * 0.12);
        }
    });
}

fn draw_audio_source(
    g: &mut GizmoDrawer<'_>,
    global: Mat4,
    asrc: &AudioSourceComp,
    selected: bool,
    active: bool,
) {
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
    let gr = (224.0 - muffle * 90.0).round() as u8;
    let b = (255.0 - muffle * 200.0).round() as u8;
    let outer_col = egui::Color32::from_rgba_unmultiplied(r, gr, b, alpha);
    let inner_col = egui::Color32::from_rgba_unmultiplied(88, 240, 162, alpha);

    g.with_style(inner_col, 1.5, |g| {
        g.draw_ring_2d(origin, if selected { 6.0 } else { 4.2 });
    });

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
        let vis_min = min_d.min(31.5);
        let vis_max = max_d.min(32.0).max(vis_min + 0.25);

        g.with_style(inner_col, if selected { 1.6 } else { 1.0 }, |g| {
            g.draw_wire_circle(origin, Vec3::X, Vec3::Z, vis_min, 24);
            if selected {
                g.draw_wire_circle(origin, Vec3::X, Vec3::Y, vis_min, 20);
            }
        });
        if selected {
            g.with_style(outer_col, 1.2, |g| {
                g.draw_wire_circle(origin, Vec3::X, Vec3::Z, vis_max, 32);
            });
        }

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
            g.with_style(outer_col, 1.1, |g| {
                g.draw_wire_circle(ring_center, right, up, ring_r, 18);
                for dir in [right, -right, up, -up] {
                    g.draw_line(origin, ring_center + dir * ring_r);
                }
            });
        }
    }
}

fn draw_audio_room(
    g: &mut GizmoDrawer<'_>,
    global: Mat4,
    room: &AudioRoomComp,
    selected: bool,
    active: bool,
) {
    let alpha = if !active || !room.enabled {
        55
    } else if selected {
        225
    } else {
        115
    };
    let room_col = egui::Color32::from_rgba_unmultiplied(186, 128, 255, alpha);
    let width = if selected { 1.8 } else { 1.1 };

    g.with_style(room_col, width, |g| match room.shape {
        AudioRoomShape::Box { half_extents } => {
            if half_extents.iter().all(|v| v.is_finite() && *v > 0.0) {
                g.with_matrix(global, |g| {
                    g.draw_wire_box(Vec3::ZERO, Vec3::from(half_extents));
                });
            }
        }
        AudioRoomShape::Sphere { radius } => {
            if radius.is_finite() && radius > 0.05 {
                let origin = global.w_axis.truncate();
                g.draw_wire_sphere(origin, radius, 26);
            }
        }
    });

    if room.portal_enabled
        && room.portal_local_offset.iter().all(|v| v.is_finite())
        && room
            .portal_half_extents
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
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
        g.with_matrix(portal_m, |g| {
            g.with_style(portal_col, if selected { 2.2 } else { 1.5 }, |g| {
                g.draw_wire_box(Vec3::ZERO, Vec3::from(room.portal_half_extents));
            });
        });
    }
}

// ─────────────────────────── 8. Physics (ForceField / Cloth / MPM) ───────────────────────────

struct PhysicsGizmo;
impl GizmoProvider for PhysicsGizmo {
    fn id(&self) -> &'static str {
        "builtin.physics"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Physics
    }
    fn label(&self) -> &'static str {
        "ForceFields, Cloth & MPM"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, ff)) in ctx.world.ecs.query::<(&EntityId, &ForceFieldComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Physics) else {
                continue;
            };
            let Some(pos) = entity_world_pos(ctx.world, id) else {
                continue;
            };
            draw_force_field(g, pos, ff, flags.is_selected(), flags.is_active());
        }

        for (_, (&id, cloth)) in ctx.world.ecs.query::<(&EntityId, &ClothSheetComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Physics) else {
                continue;
            };
            draw_cloth(g, entity_global(ctx.world, id), cloth, flags.is_selected());
        }

        for (_, (&id, mpm)) in ctx.world.ecs.query::<(&EntityId, &MpmBodyComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Physics) else {
                continue;
            };
            let Some(pos) = entity_world_pos(ctx.world, id) else {
                continue;
            };
            draw_mpm(g, pos, mpm, flags.is_selected());
        }
    }
}

fn draw_force_field(
    g: &mut GizmoDrawer<'_>,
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
    let (r, gr, b) = match ff.kind {
        ForceFieldKind::Wind => (80, 225, 255),
        ForceFieldKind::Vortex => (190, 120, 255),
        ForceFieldKind::RadialExplosion => (255, 155, 65),
        ForceFieldKind::GravityZone => (95, 235, 130),
    };
    let col = egui::Color32::from_rgba_unmultiplied(r, gr, b, alpha);
    let ring_col = egui::Color32::from_rgba_unmultiplied(r, gr, b, (alpha / 2).max(40));
    let rad = ff.radius.clamp(0.3, 6.0);

    g.with_style(ring_col, if selected { 1.4 } else { 1.0 }, |g| {
        g.draw_wire_circle(pos, Vec3::X, Vec3::Z, rad, 24);
        if selected {
            g.draw_wire_circle(pos, Vec3::X, Vec3::Y, rad, 24);
            g.draw_wire_circle(pos, Vec3::Y, Vec3::Z, rad, 24);
        }
    });

    let arrow_len = (ff.strength.abs() * 0.08).clamp(0.45, 1.4);
    g.with_style(col, 1.8, |g| match ff.kind {
        ForceFieldKind::Wind | ForceFieldKind::GravityZone => {
            let dir = Vec3::from(ff.direction).normalize_or_zero();
            let dir = if dir.length_squared() > 0.1 { dir } else { Vec3::X };
            let up = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let side = dir.cross(up).normalize_or_zero();
            for off in [-0.28f32, 0.0, 0.28] {
                let start = pos - dir * (arrow_len * 0.45) + side * off;
                g.draw_arrow(start, start + dir * arrow_len);
            }
        }
        ForceFieldKind::Vortex => {
            g.draw_wire_circle(pos, Vec3::X, Vec3::Z, rad * 0.45, 20);
            g.draw_arrow(
                pos + Vec3::new(rad * 0.45, 0.0, 0.0),
                pos + Vec3::new(rad * 0.45, 0.0, 0.45),
            );
        }
        ForceFieldKind::RadialExplosion => {
            g.with_thickness(1.6, |g| {
                for d in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
                    g.draw_arrow(pos, pos + d * arrow_len);
                }
            });
        }
    });

    g.with_color(col, |g| {
        g.draw_point(pos, 4.0);
        if !selected {
            g.draw_label(pos, &format!("~ {:?}", ff.kind), 10.5);
        }
    });
}

fn draw_cloth(g: &mut GizmoDrawer<'_>, global: Mat4, cloth: &ClothSheetComp, selected: bool) {
    let cols = cloth.cols.max(2);
    let rows = cloth.rows.max(2);
    let sp = cloth.spacing.max(0.04);
    let hw = (cols - 1) as f32 * sp * 0.5;
    let hh = (rows - 1) as f32 * sp * 0.5;

    g.with_matrix(global, |g| {
        if selected {
            g.with_style(egui::Color32::from_rgb(255, 130, 145), 1.5, |g| {
                g.draw_line_strip(
                    &[
                        Vec3::new(-hw, hh, 0.0),
                        Vec3::new(hw, hh, 0.0),
                        Vec3::new(hw, -hh, 0.0),
                        Vec3::new(-hw, -hh, 0.0),
                    ],
                    true,
                );
            });
        }
        let pin_col = if selected {
            egui::Color32::from_rgb(255, 225, 70)
        } else {
            egui::Color32::from_rgba_unmultiplied(255, 225, 70, 150)
        };
        g.with_color(pin_col, |g| {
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
                        g.draw_point(local_p, if selected { 3.2 } else { 2.2 });
                    }
                }
            }
        });
    });
}

fn draw_mpm(g: &mut GizmoDrawer<'_>, pos: Vec3, mpm: &MpmBodyComp, selected: bool) {
    let vel = Vec3::from(mpm.initial_velocity);
    if vel.length() > 0.05 && selected {
        g.with_style(egui::Color32::from_rgb(255, 220, 75), 2.0, |g| {
            g.draw_arrow(pos, pos + vel * 0.45);
        });
    }
    if mpm.material == MpmMaterialKind::KinematicRigid {
        let amp = Vec3::from(mpm.kinematic_osc_amp);
        if amp.length() > 0.05 {
            let col = if selected {
                egui::Color32::from_rgb(90, 235, 255)
            } else {
                egui::Color32::from_rgba_unmultiplied(90, 220, 245, 110)
            };
            g.with_style(col, 1.8, |g| {
                g.draw_arrow(pos, pos + amp);
                g.draw_arrow(pos, pos - amp);
            });
        }
    }
}

// ─────────────────────────── 9. Skeleton & IK ───────────────────────────

struct SkeletonGizmo;
impl GizmoProvider for SkeletonGizmo {
    fn id(&self) -> &'static str {
        "builtin.skeleton"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Skeleton
    }
    fn label(&self) -> &'static str {
        "Skeleton & IK"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, sk)) in ctx.world.ecs.query::<(&EntityId, &SkeletonComp)>().iter() {
            if !sk.show_gizmos {
                continue;
            }
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Skeleton) else {
                continue;
            };
            let global = entity_global(ctx.world, id);
            let preview = ctx.edit_preview_bones.get(&id).map(|v| v.as_slice());
            draw_skeleton(g, global, sk, preview, flags.is_selected(), flags.is_active());
        }
    }
}

fn draw_skeleton(
    g: &mut GizmoDrawer<'_>,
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
                g.with_style(col, if selected { 2.0 } else { 1.25 }, |g| {
                    g.draw_line(p_par, p_cur);
                });
            }
        }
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
        g.with_color(fill, |g| {
            g.draw_point(p_cur, r);
        });
    }

    for sock in &sk.rig.sockets {
        if let Some(m) = sk.rig.resolve_bone_or_socket_world(&sock.name, world_bones) {
            let sp = m.transform_point3(Vec3::ZERO);
            g.with_color(socket_col, |g| {
                g.draw_diamond_2d(
                    sp,
                    if selected { 5.0 } else { 3.5 },
                    egui::Color32::from_rgb(15, 25, 20),
                );
                if selected {
                    if let Some(s2) = g.project(sp) {
                        g.painter().text(
                            s2 + egui::vec2(6.0, -5.0),
                            egui::Align2::LEFT_CENTER,
                            &sock.name,
                            egui::FontId::proportional(10.0),
                            socket_col,
                        );
                    }
                }
            });
        }
    }

    for ik in &sk.ik_targets {
        if !ik.enabled || !ik.weight.is_finite() || ik.weight <= 1e-4 {
            continue;
        }
        let target = Vec3::from(ik.target_world);
        if let Some(t2) = g.project(target) {
            let r = 6.0 * g.icon_scale();
            let stroke = egui::Stroke::new(1.6, ik_col);
            g.painter()
                .line_segment([egui::pos2(t2.x - r, t2.y), egui::pos2(t2.x + r, t2.y)], stroke);
            g.painter()
                .line_segment([egui::pos2(t2.x, t2.y - r), egui::pos2(t2.x, t2.y + r)], stroke);
            g.painter().circle_stroke(t2, r * 0.7, stroke);
            if selected {
                g.painter().text(
                    t2 + egui::vec2(7.0, -6.0),
                    egui::Align2::LEFT_CENTER,
                    format!("IK:{}", ik.name),
                    egui::FontId::proportional(10.0),
                    ik_col,
                );
            }
        }
        if let Some(pole) = ik.pole_world {
            g.with_style(ik_col, 1.1, |g| {
                g.draw_ring_2d(Vec3::from(pole), 3.5);
            });
        }
    }
}

// ─────────────────────────── 10. Splines ───────────────────────────

struct SplinesGizmo;
impl GizmoProvider for SplinesGizmo {
    fn id(&self) -> &'static str {
        "builtin.splines"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Splines
    }
    fn label(&self) -> &'static str {
        "Splines"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for (_, (&id, sp)) in ctx
            .world
            .ecs
            .query::<(&EntityId, &engine_curve::SplineComp)>()
            .iter()
        {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Splines) else {
                continue;
            };
            draw_spline(
                g,
                entity_global(ctx.world, id),
                sp,
                flags.is_selected(),
                flags.is_active(),
            );
        }
    }
}

fn draw_spline(
    g: &mut GizmoDrawer<'_>,
    global: Mat4,
    sp: &engine_curve::SplineComp,
    selected: bool,
    active: bool,
) {
    let lut = sp.lut_readonly();
    if lut.samples.len() < 2 {
        return;
    }
    let [r, gr, b, a] = sp.gizmo_color;
    let alpha = if !active {
        65
    } else if selected {
        a.max(220)
    } else {
        (a / 2).max(110)
    };
    let curve_col = egui::Color32::from_rgba_unmultiplied(r, gr, b, alpha);
    let ribbon_col = egui::Color32::from_rgba_unmultiplied(r, gr, b, (alpha / 2).max(45));

    for win in lut.samples.windows(2) {
        let a_ws = win[0].transform_world(global);
        let b_ws = win[1].transform_world(global);
        g.with_style(curve_col, if selected { 2.2 } else { 1.3 }, |g| {
            g.draw_line(a_ws.pos_vec(), b_ws.pos_vec());
        });
        if selected && sp.show_width_ribbon {
            let hw0 = a_ws.width * 0.5;
            let hw1 = b_ws.width * 0.5;
            g.with_style(ribbon_col, 1.0, |g| {
                g.draw_line(
                    a_ws.pos_vec() - a_ws.binormal_vec() * hw0,
                    b_ws.pos_vec() - b_ws.binormal_vec() * hw1,
                );
                g.draw_line(
                    a_ws.pos_vec() + a_ws.binormal_vec() * hw0,
                    b_ws.pos_vec() + b_ws.binormal_vec() * hw1,
                );
            });
        }
    }

    if selected {
        let knob_col = egui::Color32::from_rgb(255, 224, 96);
        let handle_col = egui::Color32::from_rgba_unmultiplied(255, 165, 95, 190);
        g.with_matrix(global, |g| {
            for pt in &sp.spline.points {
                let lp = Vec3::from(pt.pos);
                g.with_color(knob_col, |g| {
                    g.draw_point(lp, 4.2);
                });
                g.with_style(egui::Color32::BLACK, 1.0, |g| {
                    g.draw_ring_2d(lp, 4.2);
                });
                if sp.spline.kind == engine_curve::CurveKind::CubicBezier {
                    let hi = lp + Vec3::from(pt.handle_in);
                    let ho = lp + Vec3::from(pt.handle_out);
                    g.with_style(handle_col, 1.1, |g| {
                        g.draw_line(lp, hi);
                        g.draw_line(lp, ho);
                        g.draw_point(hi, 2.8);
                        g.draw_point(ho, 2.8);
                    });
                }
            }
        });
    }
}

// ─────────────────────────── 11. Volumes & SDF Cutters ───────────────────────────

struct VolumesGizmo;
impl GizmoProvider for VolumesGizmo {
    fn id(&self) -> &'static str {
        "builtin.volumes"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::Volumes
    }
    fn label(&self) -> &'static str {
        "Volumes, SDF Cutters & Sprites"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        // Negative CSG cutters (or any selected ProceduralSdfComp)
        for (_, (&id, sdf)) in ctx.world.ecs.query::<(&EntityId, &ProceduralSdfComp)>().iter() {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Volumes) else {
                continue;
            };
            let is_sub = matches!(sdf.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. });
            if !flags.is_selected() && !is_sub {
                continue;
            }
            let ext = bounds_with_modifiers(&sdf.shape, &sdf.modifiers);
            let col = if !flags.is_active() {
                egui::Color32::from_rgba_unmultiplied(140, 145, 160, 130)
            } else if is_sub {
                if flags.is_selected() {
                    egui::Color32::from_rgb(255, 85, 95)
                } else {
                    egui::Color32::from_rgba_unmultiplied(255, 90, 100, 110)
                }
            } else {
                egui::Color32::from_rgb(120, 225, 255)
            };
            let global = entity_global(ctx.world, id);
            g.with_matrix(global, |g| {
                g.with_style(col, if flags.is_selected() { 1.6 } else { 1.0 }, |g| {
                    g.draw_wire_box(Vec3::ZERO, ext);
                });
            });
        }

        // Selected SpriteExtrudeComp bounds
        if let Some(sel_id) = ctx.selected {
            if let Some(flags) = ctx.entity_flags(sel_id, GizmoCategory::Volumes) {
                if let Some(e) = ctx.world.hecs_entity(sel_id) {
                    if let Ok(se) = ctx.world.ecs.get::<&SpriteExtrudeComp>(e) {
                        let ps = if se.pixel_size.is_finite() {
                            se.pixel_size.clamp(0.01, 1.0)
                        } else {
                            0.09
                        };
                        let depth_layers = match se.profile {
                            SpriteExtrudeProfile::Flat { depth_layers }
                            | SpriteExtrudeProfile::Beveled { depth_layers, .. } => {
                                depth_layers.clamp(1, 32)
                            }
                            SpriteExtrudeProfile::Inflated {
                                max_depth_layers, ..
                            }
                            | SpriteExtrudeProfile::Heightmap {
                                max_depth_layers, ..
                            } => max_depth_layers.clamp(1, 32),
                        } as f32;
                        let ext =
                            Vec3::new(ps * 8.0, ps * 8.0, ps * (depth_layers * 0.5).max(0.5));
                        let center_m = entity_global(ctx.world, sel_id)
                            * Mat4::from_translation(Vec3::new(0.0, ps * 8.0, 0.0));
                        let col = if flags.is_active() {
                            egui::Color32::from_rgb(255, 200, 95)
                        } else {
                            egui::Color32::from_rgba_unmultiplied(140, 145, 160, 130)
                        };
                        g.with_matrix(center_m, |g| {
                            g.with_style(col, 1.5, |g| {
                                g.draw_wire_box(Vec3::ZERO, ext);
                            });
                        });
                    }
                }
            }
        }

        // ParticleVolumeComp
        for (_, (&id, pv)) in ctx
            .world
            .ecs
            .query::<(&EntityId, &ParticleVolumeComp)>()
            .iter()
        {
            let Some(flags) = ctx.entity_flags(id, GizmoCategory::Volumes) else {
                continue;
            };
            let Some(pos) = entity_world_pos(ctx.world, id) else {
                continue;
            };
            let col = if flags.is_selected() {
                egui::Color32::from_rgb(80, 240, 255)
            } else {
                egui::Color32::from_rgba_unmultiplied(80, 220, 245, 85)
            };
            g.with_style(col, if flags.is_selected() { 1.5 } else { 1.0 }, |g| {
                g.draw_wire_box(pos, Vec3::from(pv.half_extents));
            });
        }
    }
}

// ─────────────────────────── 12. User / Script DebugDrawQueue ───────────────────────────

struct UserDebugDrawGizmo;
impl GizmoProvider for UserDebugDrawGizmo {
    fn id(&self) -> &'static str {
        "builtin.user_debug_draw"
    }
    fn category(&self) -> GizmoCategory {
        GizmoCategory::UserDebugDraw
    }
    fn label(&self) -> &'static str {
        "User DebugDraw (Luau & RPC)"
    }
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        let Some(queue) = ctx.debug_draw else {
            return;
        };
        if !ctx.is_category_active(GizmoCategory::UserDebugDraw) {
            return;
        }
        draw_debug_draw_queue_with_drawer(g, queue);
    }
}

/// Render an `engine_debug::DebugDrawQueue` through `GizmoDrawer`.
pub(crate) fn draw_debug_draw_queue_with_drawer(g: &mut GizmoDrawer<'_>, queue: &DebugDrawQueue) {
    if !queue.enabled || queue.is_empty() {
        return;
    }
    for item in queue.visible_items() {
        let [r, gr, b, a] = item.color;
        let col = egui::Color32::from_rgba_unmultiplied(r, gr, b, a);
        let width = if item.thickness.is_finite() {
            item.thickness.clamp(0.5, 10.0)
        } else {
            1.5
        };
        g.with_style(col, width, |g| match &item.primitive {
            DebugPrimitive::Line { start, end } => {
                g.draw_line(Vec3::from(*start), Vec3::from(*end));
            }
            DebugPrimitive::Ray {
                origin,
                dir,
                length,
            } => {
                let o = Vec3::from(*origin);
                let d = Vec3::from(*dir).normalize_or_zero();
                let len = if length.is_finite() {
                    length.max(0.0)
                } else {
                    1.0
                };
                g.draw_arrow(o, o + d * len);
            }
            DebugPrimitive::Arrow {
                start,
                end,
                head_size,
            } => {
                let head_px = (head_size.clamp(0.05, 4.0) * 32.0).clamp(4.0, 24.0);
                g.draw_arrow_sized(Vec3::from(*start), Vec3::from(*end), head_px);
            }
            DebugPrimitive::Box {
                center,
                half_extents,
            } => {
                g.draw_wire_box(Vec3::from(*center), Vec3::from(*half_extents));
            }
            DebugPrimitive::Sphere {
                center,
                radius,
                segments,
            } => {
                g.draw_wire_sphere(Vec3::from(*center), *radius, *segments as usize);
            }
            DebugPrimitive::Capsule {
                center,
                radius,
                half_height,
            } => {
                g.draw_wire_capsule(Vec3::from(*center), *radius, *half_height);
            }
            DebugPrimitive::Axes { origin, size } => {
                g.draw_axes(Vec3::from(*origin), *size, false);
            }
            DebugPrimitive::WorldText { pos, text } => {
                g.draw_badge(Vec3::from(*pos), text);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::components::Parent;
    use engine_ecs::world::{EntityBlueprint, SceneMeta};

    #[test]
    fn entity_world_pos_reads_global_transform_and_handles_despawn() {
        let mut world = GameWorld::new(SceneMeta {
            name: "gizmo_pos_test".into(),
            ..Default::default()
        });
        let parent = world.spawn_blueprint(EntityBlueprint {
            name: "Parent".into(),
            transform: Transform {
                pos: [10.0, 2.0, -4.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let child = world.spawn_blueprint(EntityBlueprint {
            name: "Child".into(),
            transform: Transform {
                pos: [1.5, 0.5, 2.0],
                ..Default::default()
            },
            ..Default::default()
        });
        if let Some(ce) = world.hecs_entity(child) {
            let _ = world.ecs.insert_one(ce, Parent(parent));
        }
        world.rebuild_children_and_transforms();

        let wp = entity_world_pos(&world, child).expect("child should have world pos");
        assert!((wp - Vec3::new(11.5, 2.5, -2.0)).length() < 1e-4);

        let _ = world.despawn(child);
        assert!(entity_world_pos(&world, child).is_none());
    }
}
