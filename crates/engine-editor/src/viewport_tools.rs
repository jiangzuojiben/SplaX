//! Floating right-side Viewport Level-Design Quick Tool Rail (`viewport_tools`)
//! & Screen-Raycast Placement / Surface-Snapping Engine for SplaX Studio.
//!
//! Designed as the extensible home for viewport level-design micro-tools:
//! - `Ctrl+W` screen-raycast snap placement of selected entity to cursor hit surface
//! - `Ctrl+Shift+W` clone & raycast-place selected entity to cursor hit surface
//! - `End` drop/snap selected entity flush onto the surface underneath
//! - Interactive `RayPlace` & `RayStamp` (brush-stamping selected entity or `Place Actors` template)
//! - Quick Yaw Rotate (`[` / `]`), Ground-Anchored Scale (`Ctrl+-` / `Ctrl+=`), Flip 180°,
//!   Level Upright, Randomize Yaw/Scale Variation, Grid Snap, and Surface Normal Alignment.

use crate::actor_catalog::{ActorTemplate, actor_catalog};
use crate::gizmos::{GizmoMode, GizmoSystem, GizmoVisibility, Projector};
use crate::i18n::{t, tf};
use crate::icons::{self, IconKind};
use crate::theme;
use egui::{Color32, CornerRadius, Pos2, Rect, Sense, Stroke, Ui, Vec2, pos2, vec2};
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_render_config::render_settings::{DebugCompareMode, DebugView};
use engine_core::time::Instant;
use engine_ecs::components::{EntityId, GlobalTransform, Name, Transform};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_runtime::host::EngineHost;
use engine_splat::PixelMaterialComp;
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::time::Duration;

/// Active interactive viewport placement mode toggled from the floating level-design rail.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LevelToolMode {
    #[default]
    None,
    /// Click anywhere in the 3D viewport to raycast-snap the selected entity onto the hit surface.
    RayPlace,
    /// Click anywhere in the 3D viewport to raycast-stamp a clone of the selected entity
    /// (or the active `Place Actors` template) onto the hit surface.
    RayStamp,
}

/// Persistent state for the floating right-edge Viewport Level-Design Quick Tool Rail.
#[derive(Clone, Debug)]
pub struct LevelToolsState {
    pub collapsed: bool,
    pub drawer_open: bool,
    pub active_mode: LevelToolMode,
    /// Align placed/snapped entities' local `+Y` axis to the hit surface normal while preserving Yaw.
    pub align_normal: bool,
    /// Vertical/normal embed offset (meters). Negative embeds slightly into terrain slopes; `0.0` is flush.
    pub surface_offset: f32,
    /// Quick Yaw rotation step in degrees (`15`, `30`, `45`, `90`).
    pub rot_step_deg: f32,
    /// Quick proportional scale step percentage (`10`, `15`, `25`, `50`).
    pub scale_step_pct: f32,
    /// Keep the entity's AABB bottom pinned while scaling up/down so props do not float or sink.
    pub keep_bottom_on_scale: bool,
    /// Randomize Yaw (`0..360°`) when running Randomize or stamping.
    pub random_yaw: bool,
    /// Uniform scale jitter fraction (`0.15` = ±15%) when running Randomize or stamping.
    pub random_scale_jitter: f32,
    /// Optional subtle organic pitch/roll tilt (degrees) when running Randomize or stamping.
    pub random_tilt_deg: f32,
    /// Automatically apply random yaw/scale variation on each `RayStamp` click.
    pub stamp_randomize: bool,
    /// Built-in template ID or project prefab URI bound as the active `RayStamp` brush.
    pub active_place_template_id: Option<String>,
    /// Active drag-and-drop `Place Actors` template ID currently dragged toward the 3D viewport.
    pub dragging_actor_template_id: Option<&'static str>,
    /// Internal deterministic xorshift64 PRNG state for natural variation.
    rng_state: u64,
}

impl Default for LevelToolsState {
    fn default() -> Self {
        Self {
            collapsed: false,
            drawer_open: false,
            active_mode: LevelToolMode::None,
            align_normal: false,
            surface_offset: 0.0,
            rot_step_deg: 45.0,
            scale_step_pct: 15.0,
            keep_bottom_on_scale: true,
            random_yaw: true,
            random_scale_jitter: 0.15,
            random_tilt_deg: 0.0,
            stamp_randomize: true,
            active_place_template_id: None,
            dragging_actor_template_id: None,
            rng_state: 0x51A7_9E37_79B9_7F4A,
        }
    }
}

impl LevelToolsState {
    #[inline]
    fn next_rand_01(&mut self) -> f32 {
        let mut x = if self.rng_state == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            self.rng_state
        };
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as u32) as f32 / ((1u32 << 24) as f32)
    }

    #[inline]
    fn rand_signed(&mut self) -> f32 {
        self.next_rand_01() * 2.0 - 1.0
    }

    pub fn is_modal_active(&self) -> bool {
        self.active_mode != LevelToolMode::None
    }

    pub fn cancel_mode(&mut self) {
        self.active_mode = LevelToolMode::None;
        self.dragging_actor_template_id = None;
    }

    pub fn set_stamp_template(&mut self, template_id: impl Into<String>) {
        self.active_place_template_id = Some(template_id.into());
        self.active_mode = LevelToolMode::RayStamp;
    }
}

/// Output returned by the viewport level-design rail & interactive raycast preview each frame.
#[derive(Default)]
pub struct LevelToolsFrameOut {
    pub spawn_prefab_at: Option<(String, Transform)>,
    /// True if pointer hovered/interacted with the floating rail, drawer, or an active ray mode.
    pub consumed_pointer: bool,
    /// True if an LMB click was consumed by `RayPlace`, `RayStamp`, or rail controls.
    pub consumed_click: bool,
    /// True if `Ctrl+D` / duplicate button was requested.
    pub request_duplicate: bool,
    /// Optional status feedback message to display in Studio's status bar.
    pub status_message: Option<String>,
}

/// Resolved world-space raycast surface target under a screen pointer.
#[derive(Copy, Clone, Debug)]
pub struct SurfaceHit {
    pub pos: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub hit_entity: Option<EntityId>,
    pub is_ground_fallback: bool,
}

/// Find a `Place Actors` template by its stable ASCII ID.
pub fn find_actor_template(id: &str) -> Option<&'static ActorTemplate> {
    actor_catalog().iter().find(|tmpl| tmpl.id == id)
}

/// Cast a ray from `camera` through `pointer_pos` inside `viewport_rect` against the Edit scene,
/// excluding `excluded_root` and all of its descendants. Falls back to horizontal plane `y = fallback_y`.
pub fn screen_ray_hit_surface(
    host: &mut EngineHost,
    camera: &OrbitCamera,
    viewport_rect: Rect,
    pointer_pos: Pos2,
    excluded_root: Option<EntityId>,
    fallback_y: f32,
) -> Option<SurfaceHit> {
    if !viewport_rect.is_positive() {
        return None;
    }
    let rel = pointer_pos - viewport_rect.min;
    let u = (rel.x / viewport_rect.width().max(1.0)).clamp(0.0, 1.0);
    let v = (rel.y / viewport_rect.height().max(1.0)).clamp(0.0, 1.0);
    let aspect = viewport_rect.width().max(1.0) / viewport_rect.height().max(1.0);
    let (ro, rd) = camera.screen_uv_ray(u, v, aspect);
    let rhit = host.raycast_edit_world_excluding(ro, rd, 250.0, excluded_root);
    if rhit.hit {
        let pos = Vec3::from(rhit.position);
        let n_raw = Vec3::from(rhit.normal).normalize_or_zero();
        let normal = if n_raw.is_finite() && n_raw.length_squared() > 0.25 {
            n_raw
        } else {
            Vec3::Y
        };
        if pos.is_finite() {
            return Some(SurfaceHit {
                pos,
                normal,
                distance: rhit.distance,
                hit_entity: rhit.entity_id,
                is_ground_fallback: false,
            });
        }
    }

    // Horizontal ground plane fallback (`y = fallback_y`, then `y = 0.0`)
    if rd.y.abs() > 1e-4 {
        let plane_y = if fallback_y.is_finite() { fallback_y } else { 0.0 };
        let dist = (plane_y - ro.y) / rd.y;
        if dist > 0.15 && dist < 220.0 {
            let pos = ro + rd * dist;
            if pos.is_finite() {
                return Some(SurfaceHit {
                    pos,
                    normal: Vec3::Y,
                    distance: dist,
                    hit_entity: None,
                    is_ground_fallback: true,
                });
            }
        }
    }
    None
}

#[inline]
fn normalize_deg(deg: f32) -> f32 {
    if !deg.is_finite() {
        return 0.0;
    }
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if a <= -180.0 {
        a += 360.0;
    }
    a
}

#[inline]
fn rot_deg_from_quat(q: Quat) -> [f32; 3] {
    let (ry, rx, rz) = q.normalize().to_euler(EulerRot::YXZ);
    [
        normalize_deg(rx.to_degrees()),
        normalize_deg(ry.to_degrees()),
        normalize_deg(rz.to_degrees()),
    ]
}

#[inline]
fn snap_val(val: f32, step: f32) -> f32 {
    if step > 1e-4 && val.is_finite() {
        (val / step).round() * step
    } else {
        val
    }
}

/// Compute entity's parent global transform matrix (or `Mat4::IDENTITY` for root entities).
fn parent_world_mat(host: &EngineHost, entity_id: EntityId) -> Mat4 {
    let world = &host.state.world;
    let Some(pid) = world.parent_of(entity_id) else {
        return Mat4::IDENTITY;
    };
    let Some(pe) = world.hecs_entity(pid) else {
        return Mat4::IDENTITY;
    };
    world
        .ecs
        .get::<&GlobalTransform>(pe)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY)
}

/// Compute entity's current local `Transform` and world-space `GlobalTransform`.
fn entity_transforms(host: &EngineHost, entity_id: EntityId) -> Option<(Transform, Mat4, Mat4)> {
    let world = &host.state.world;
    let e = world.hecs_entity(entity_id)?;
    let local = *world.ecs.get::<&Transform>(e).ok()?;
    let global = world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or_else(|_| local.to_mat4());
    let parent_m = parent_world_mat(host, entity_id);
    Some((local, global, parent_m))
}

/// Compute how far the entity's bounding-box bottom lies below its world origin (`>= 0` typically).
fn entity_bottom_clearance(host: &mut EngineHost, entity_id: EntityId, world_origin: Vec3) -> f32 {
    if let Some((bmin, _bmax)) = host.entity_subtree_world_aabb(entity_id) {
        let diff = world_origin.y - bmin.y;
        if diff.is_finite() {
            return diff.clamp(-20.0, 20.0);
        }
    }
    0.0
}

/// Build a world-space quaternion aligned to `surface_normal` while preserving `yaw_deg` (plus optional tilt).
fn build_surface_aligned_quat(
    surface_normal: Vec3,
    yaw_deg: f32,
    align_normal: bool,
    extra_pitch_deg: f32,
    extra_roll_deg: f32,
) -> Quat {
    let yaw_q = Quat::from_rotation_y(yaw_deg.to_radians());
    let base_q = if align_normal {
        let n = surface_normal.normalize_or_zero();
        if n.length_squared() > 0.25 {
            Quat::from_rotation_arc(Vec3::Y, n) * yaw_q
        } else {
            yaw_q
        }
    } else {
        yaw_q
    };
    if extra_pitch_deg.abs() > 1e-3 || extra_roll_deg.abs() > 1e-3 {
        base_q
            * Quat::from_euler(
                EulerRot::YXZ,
                0.0,
                extra_pitch_deg.to_radians(),
                extra_roll_deg.to_radians(),
            )
    } else {
        base_q
    }
}

/// Convert a desired world position + world rotation back to entity-local `Transform`,
/// keeping the provided local `scale`.
fn world_to_local_transform(
    world_pos: Vec3,
    world_rot: Quat,
    local_scale: [f32; 3],
    parent_mat: Mat4,
) -> Transform {
    if parent_mat == Mat4::IDENTITY || parent_mat.determinant().abs() <= 1e-8 {
        return Transform {
            pos: world_pos.to_array(),
            rot_deg: rot_deg_from_quat(world_rot),
            scale: local_scale,
        };
    }
    let parent_inv = parent_mat.inverse();
    let (_, parent_rot, _) = parent_mat.to_scale_rotation_translation();
    let local_pos = parent_inv.transform_point3(world_pos);
    let local_rot = parent_rot.inverse() * world_rot;
    Transform {
        pos: local_pos.to_array(),
        rot_deg: rot_deg_from_quat(local_rot),
        scale: local_scale,
    }
}

/// Compute a grounded `Transform` placing `entity_id` flush on `hit`.
pub fn compute_grounded_placement_transform(
    host: &mut EngineHost,
    entity_id: EntityId,
    hit: SurfaceHit,
    align_normal: bool,
    surface_offset: f32,
    grid_snap: Option<f32>,
) -> Option<Transform> {
    let (local, global, parent_mat) = entity_transforms(host, entity_id)?;
    let (_, cur_world_rot, world_origin) = global.to_scale_rotation_translation();
    let (cur_yaw_rad, _, _) = cur_world_rot.to_euler(EulerRot::YXZ);
    let clearance = entity_bottom_clearance(host, entity_id, world_origin);

    let mut target_surface = hit.pos;
    if let Some(step) = grid_snap {
        target_surface.x = snap_val(target_surface.x, step);
        target_surface.z = snap_val(target_surface.z, step);
    }

    let n = hit.normal.normalize_or_zero();
    let up_axis = if align_normal && n.length_squared() > 0.25 {
        n
    } else {
        Vec3::Y
    };
    let target_world_pos = target_surface + up_axis * (clearance + surface_offset);
    let target_world_rot = if align_normal {
        build_surface_aligned_quat(up_axis, cur_yaw_rad.to_degrees(), true, 0.0, 0.0)
    } else {
        cur_world_rot
    };

    Some(world_to_local_transform(
        target_world_pos,
        target_world_rot,
        local.scale,
        parent_mat,
    ))
}

/// Execute `Ctrl+W`: raycast from camera through `pointer_pos` and snap-place `entity_id` onto the hit surface.
pub fn raycast_snap_selected_to_cursor(
    host: &mut EngineHost,
    camera: &OrbitCamera,
    viewport_rect: Rect,
    pointer_pos: Pos2,
    entity_id: EntityId,
    state: &LevelToolsState,
    gizmos: &GizmoSystem,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (_, global, _) = entity_transforms(host, entity_id)?;
    let fallback_y = global.transform_point3(Vec3::ZERO).y.min(0.0);
    let hit = screen_ray_hit_surface(
        host,
        camera,
        viewport_rect,
        pointer_pos,
        Some(entity_id),
        fallback_y,
    )?;
    let grid_snap = gizmos.snap.enabled.then_some(gizmos.snap.grid_step);
    let next_tf = compute_grounded_placement_transform(
        host,
        entity_id,
        hit,
        state.align_normal,
        state.surface_offset,
        grid_snap,
    )?;
    commands_out.push((
        EngineCommand::PatchEntity {
            id: entity_id,
            patch: EntityPatch {
                transform: Some(next_tf),
                ..Default::default()
            },
        },
        None,
    ));
    let name = entity_display_name(host, entity_id);
    Some(
        tf(
            "level_tools.status_ray_snapped",
            &[
                ("name", &name),
                ("x", &format!("{:.2}", hit.pos.x)),
                ("y", &format!("{:.2}", hit.pos.y)),
                ("z", &format!("{:.2}", hit.pos.z)),
            ],
        ) /* Ray-snapped '{name}' to ({x}, {y}, {z}) */,
    )
}

/// Execute `Ctrl+Shift+W` or `RayStamp` click: clone `entity_id` and place it grounded onto `hit`.
pub fn clone_entity_to_hit(
    host: &mut EngineHost,
    entity_id: EntityId,
    hit: SurfaceHit,
    state: &mut LevelToolsState,
    gizmos: &GizmoSystem,
    apply_random: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let mut dup = host.state.world.export_blueprint(entity_id)?;
    let (_, global, parent_mat) = entity_transforms(host, entity_id)?;
    let (_, cur_world_rot, world_origin) = global.to_scale_rotation_translation();
    let (cur_yaw_rad, _, _) = cur_world_rot.to_euler(EulerRot::YXZ);
    let base_clearance = entity_bottom_clearance(host, entity_id, world_origin);

    let mut scale_mul = 1.0f32;
    let mut yaw_deg = cur_yaw_rad.to_degrees();
    let mut pitch_jitter = 0.0f32;
    let mut roll_jitter = 0.0f32;

    if apply_random {
        if state.random_yaw {
            yaw_deg = state.next_rand_01() * 360.0 - 180.0;
        }
        if state.random_scale_jitter > 1e-3 {
            scale_mul = (1.0 + state.rand_signed() * state.random_scale_jitter).clamp(0.25, 4.0);
        }
        if state.random_tilt_deg > 1e-3 {
            pitch_jitter = state.rand_signed() * state.random_tilt_deg;
            roll_jitter = state.rand_signed() * state.random_tilt_deg;
        }
    }

    let next_scale = [
        (dup.transform.scale[0] * scale_mul).clamp(0.02, 100.0),
        (dup.transform.scale[1] * scale_mul).clamp(0.02, 100.0),
        (dup.transform.scale[2] * scale_mul).clamp(0.02, 100.0),
    ];
    let clearance = base_clearance * scale_mul;

    let mut target_surface = hit.pos;
    if gizmos.snap.enabled {
        target_surface.x = snap_val(target_surface.x, gizmos.snap.grid_step);
        target_surface.z = snap_val(target_surface.z, gizmos.snap.grid_step);
    }

    let n = hit.normal.normalize_or_zero();
    let up_axis = if state.align_normal && n.length_squared() > 0.25 {
        n
    } else {
        Vec3::Y
    };
    let target_world_pos = target_surface + up_axis * (clearance + state.surface_offset);
    let target_world_rot = if state.align_normal || apply_random {
        build_surface_aligned_quat(up_axis, yaw_deg, state.align_normal, pitch_jitter, roll_jitter)
    } else {
        cur_world_rot
    };

    dup.id = None;
    dup.name = format!("{}_Copy", dup.name);
    dup.transform = world_to_local_transform(target_world_pos, target_world_rot, next_scale, parent_mat);
    if let Some(mut m) = dup.get_comp::<PixelMaterialComp>("material") {
        m.outline_group_id = (host.state.world.entity_count() as u16 + 15).min(60000);
        dup.set_comp("material", &m);
    }
    let spawned_name = dup.name.clone();
    commands_out.push((EngineCommand::SpawnEntity { blueprint: dup }, None));

    Some(
        tf(
            "level_tools.status_stamped_entity",
            &[
                ("name", &spawned_name),
                ("x", &format!("{:.2}", hit.pos.x)),
                ("y", &format!("{:.2}", hit.pos.y)),
                ("z", &format!("{:.2}", hit.pos.z)),
            ],
        ) /* Stamped '{name}' at ({x}, {y}, {z}) */,
    )
}

/// Estimate reasonable bottom-to-origin clearance for a freshly built `EntityBlueprint`
/// (before it has been spawned into ECS).
fn estimate_blueprint_bottom_clearance(bp: &EntityBlueprint) -> f32 {
    if let Some(sdf) = bp.get_comp::<engine_splat::ProceduralSdfComp>("sdf") {
        let ext = engine_splat::sdf::bounds_with_modifiers(&sdf.shape, &sdf.modifiers);
        let sy = bp.transform.scale[1].abs().max(0.01);
        return (ext.y * sy).clamp(0.0, 20.0);
    }
    if bp.transform.pos[1] > 0.01 && bp.transform.pos[1] < 6.0 {
        return bp.transform.pos[1];
    }
    0.0
}

/// Spawn a `Place Actors` template cleanly grounded onto `hit` (with optional normal align & random variation).
pub fn spawn_actor_template_at_hit(
    host: &EngineHost,
    template: &ActorTemplate,
    selected_entity: Option<EntityId>,
    hit: SurfaceHit,
    state: &mut LevelToolsState,
    gizmos: &GizmoSystem,
    apply_random: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> String {
    let entity_count = host.active_world().entity_count();
    let mut bp = (template.build)(entity_count, selected_entity);
    let base_clearance = estimate_blueprint_bottom_clearance(&bp);
    bp.transform = placement_at_hit(hit, state, gizmos, apply_random, bp.transform, base_clearance);

    let spawned_name = bp.name.clone();
    commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));

    tf(
        "level_tools.status_placed_actor",
        &[
            ("name", &spawned_name),
            ("x", &format!("{:.2}", hit.pos.x)),
            ("y", &format!("{:.2}", hit.pos.y)),
            ("z", &format!("{:.2}", hit.pos.z)),
        ],
    ) /* Placed '{name}' at ({x}, {y}, {z}) */
}

/// Project bundles are authored relative to their ground pivot, so use zero clearance.
pub(crate) fn placement_at_hit(
    hit: SurfaceHit,
    state: &mut LevelToolsState,
    gizmos: &GizmoSystem,
    apply_random: bool,
    base: Transform,
    base_clearance: f32,
) -> Transform {
    let mut scale_mul = 1.0f32;
    let mut yaw_deg = base.rot_deg[1];
    let mut pitch_jitter = 0.0f32;
    let mut roll_jitter = 0.0f32;

    if apply_random {
        if state.random_yaw {
            yaw_deg = state.next_rand_01() * 360.0 - 180.0;
        }
        if state.random_scale_jitter > 1e-3 {
            scale_mul = (1.0 + state.rand_signed() * state.random_scale_jitter).clamp(0.25, 4.0);
        }
        if state.random_tilt_deg > 1e-3 {
            pitch_jitter = state.rand_signed() * state.random_tilt_deg;
            roll_jitter = state.rand_signed() * state.random_tilt_deg;
        }
    }

    let next_scale = [
        (base.scale[0] * scale_mul).clamp(0.02, 100.0),
        (base.scale[1] * scale_mul).clamp(0.02, 100.0),
        (base.scale[2] * scale_mul).clamp(0.02, 100.0),
    ];
    let clearance = base_clearance * scale_mul;

    let mut target_surface = hit.pos;
    if gizmos.snap.enabled {
        target_surface.x = snap_val(target_surface.x, gizmos.snap.grid_step);
        target_surface.z = snap_val(target_surface.z, gizmos.snap.grid_step);
    }

    let n = hit.normal.normalize_or_zero();
    let up_axis = if state.align_normal && n.length_squared() > 0.25 {
        n
    } else {
        Vec3::Y
    };
    let target_pos = target_surface + up_axis * (clearance + state.surface_offset);
    let target_rot = build_surface_aligned_quat(
        up_axis,
        yaw_deg,
        state.align_normal,
        pitch_jitter,
        roll_jitter,
    );

    Transform {
        pos: target_pos.to_array(),
        rot_deg: rot_deg_from_quat(target_rot),
        scale: next_scale,
    }
}

pub(crate) fn focus_surface(host: &mut EngineHost) -> SurfaceHit {
    let tgt = host.state.camera.target;
    let ray_origin = Vec3::new(tgt.x, tgt.y + 40.0, tgt.z);
    let rhit = host.raycast_edit_world(ray_origin, Vec3::NEG_Y, 120.0);
    let n = Vec3::from(rhit.normal).normalize_or_zero();
    SurfaceHit {
        pos: if rhit.hit { Vec3::from(rhit.position) } else { Vec3::new(tgt.x, tgt.y.max(0.0), tgt.z) },
        normal: if rhit.hit && n.length_squared() > 0.25 { n } else { Vec3::Y },
        distance: rhit.distance,
        hit_entity: rhit.entity_id,
        is_ground_fallback: !rhit.hit,
    }
}

/// Spawn a `Place Actors` template smartly grounded near the active camera focus target
/// (skips repositioning for global/sky/terrain/camera/non-spatial actors).
pub fn spawn_actor_template_smart(
    host: &mut EngineHost,
    template: &ActorTemplate,
    selected_entity: Option<EntityId>,
    state: &LevelToolsState,
    gizmos: &GizmoSystem,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> String {
    let keep_default_pos = matches!(
        template.id,
        "dir_light"
            | "sky_light"
            | "terrain"
            | "water_ocean_fft"
            | "water_lake"
            | "water_river"
            | "wind_field"
            | "chem_field"
            | "pcg_world"
            | "nav_grid"
            | "ui_canvas"
            | "player_input"
            | "audio_listener"
            | "audio_bank"
            | "camera"
            | "virtual_camera"
            | "camera_brain"
            | "sequencer"
            | "csg_group"
    );
    let entity_count = host.active_world().entity_count();
    let mut bp = (template.build)(entity_count, selected_entity);
    let spawned_name = bp.name.clone();

    if !keep_default_pos {
        let hit = focus_surface(host);
        let (mut surf_pos, surf_n) = (hit.pos, hit.normal);
        if gizmos.snap.enabled {
            surf_pos.x = snap_val(surf_pos.x, gizmos.snap.grid_step);
            surf_pos.z = snap_val(surf_pos.z, gizmos.snap.grid_step);
        }
        let clearance = estimate_blueprint_bottom_clearance(&bp);
        let up_axis = if state.align_normal { surf_n } else { Vec3::Y };
        bp.transform.pos = (surf_pos + up_axis * (clearance + state.surface_offset)).to_array();
        if state.align_normal {
            let q = build_surface_aligned_quat(up_axis, bp.transform.rot_deg[1], true, 0.0, 0.0);
            bp.transform.rot_deg = rot_deg_from_quat(q);
        }
    }

    commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
    tf(
        "level_tools.status_spawned_smart",
        &[("name", &spawned_name)],
    ) /* Placed '{name}' grounded at viewport focus */
}

/// Drop `entity_id` straight down onto the nearest surface beneath it (`End` key).
pub fn drop_entity_to_floor(
    host: &mut EngineHost,
    entity_id: EntityId,
    state: &LevelToolsState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (_, global, _) = entity_transforms(host, entity_id)?;
    let world_origin = global.transform_point3(Vec3::ZERO);
    let (ray_x, ray_z, start_y, low_y) = if let Some((bmin, bmax)) = host.entity_subtree_world_aabb(entity_id) {
        (
            (bmin.x + bmax.x) * 0.5,
            (bmin.z + bmax.z) * 0.5,
            bmax.y + 0.08,
            bmin.y,
        )
    } else {
        (world_origin.x, world_origin.z, world_origin.y + 0.5, world_origin.y)
    };

    // 1. Cast downward from top of entity AABB (skipping self & descendants)
    let down = host.raycast_edit_world_excluding(
        Vec3::new(ray_x, start_y, ray_z),
        Vec3::NEG_Y,
        300.0,
        Some(entity_id),
    );
    let hit = if down.hit {
        let n = Vec3::from(down.normal).normalize_or_zero();
        SurfaceHit {
            pos: Vec3::new(world_origin.x, down.position[1], world_origin.z),
            normal: if n.length_squared() > 0.25 { n } else { Vec3::Y },
            distance: down.distance,
            hit_entity: down.entity_id,
            is_ground_fallback: false,
        }
    } else {
        // 2. If entity was buried below terrain, cast down from high above to bring it up onto surface
        let high = host.raycast_edit_world_excluding(
            Vec3::new(ray_x, low_y + 60.0, ray_z),
            Vec3::NEG_Y,
            120.0,
            Some(entity_id),
        );
        if high.hit {
            let n = Vec3::from(high.normal).normalize_or_zero();
            SurfaceHit {
                pos: Vec3::new(world_origin.x, high.position[1], world_origin.z),
                normal: if n.length_squared() > 0.25 { n } else { Vec3::Y },
                distance: high.distance,
                hit_entity: high.entity_id,
                is_ground_fallback: false,
            }
        } else {
            SurfaceHit {
                pos: Vec3::new(world_origin.x, 0.0, world_origin.z),
                normal: Vec3::Y,
                distance: world_origin.y.abs(),
                hit_entity: None,
                is_ground_fallback: true,
            }
        }
    };

    let next_tf = compute_grounded_placement_transform(
        host,
        entity_id,
        hit,
        state.align_normal,
        state.surface_offset,
        None,
    )?;
    commands_out.push((
        EngineCommand::PatchEntity {
            id: entity_id,
            patch: EntityPatch {
                transform: Some(next_tf),
                ..Default::default()
            },
        },
        None,
    ));
    let name = entity_display_name(host, entity_id);
    Some(
        tf(
            "level_tools.status_snapped_ground",
            &[("name", &name), ("y", &format!("{:.2}", hit.pos.y))],
        ) /* Snapped '{name}' to surface (Y = {y}) */,
    )
}

/// Rotate `entity_id` around Yaw by `delta_deg` degrees.
pub fn rotate_entity_yaw(
    host: &EngineHost,
    entity_id: EntityId,
    delta_deg: f32,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, _, _) = entity_transforms(host, entity_id)?;
    tf_local.rot_deg[1] = normalize_deg(tf_local.rot_deg[1] + delta_deg);
    commands_out.push((
        EngineCommand::PatchEntity {
            id: entity_id,
            patch: EntityPatch {
                transform: Some(tf_local),
                ..Default::default()
            },
        },
        None,
    ));
    let name = entity_display_name(host, entity_id);
    Some(
        tf(
            "level_tools.status_rotated_yaw",
            &[
                ("name", &name),
                ("deg", &format!("{:+.0}", delta_deg)),
                ("yaw", &format!("{:.0}", tf_local.rot_deg[1])),
            ],
        ) /* Rotated '{name}' by {deg}° (Yaw {yaw}°) */,
    )
}

/// Scale `entity_id` uniformly by `factor`, optionally keeping its AABB bottom pinned in place.
pub fn scale_entity_factor(
    host: &mut EngineHost,
    entity_id: EntityId,
    factor: f32,
    keep_bottom: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, global, _) = entity_transforms(host, entity_id)?;
    let world_origin = global.transform_point3(Vec3::ZERO);
    let clearance = if keep_bottom {
        entity_bottom_clearance(host, entity_id, world_origin)
    } else {
        0.0
    };
    let old_sy = tf_local.scale[1].max(1e-4);
    for axis in 0..3 {
        tf_local.scale[axis] = (tf_local.scale[axis] * factor).clamp(0.02, 100.0);
    }
    let actual_ratio = tf_local.scale[1] / old_sy;
    if keep_bottom && clearance.abs() > 1e-4 {
        tf_local.pos[1] += clearance * (actual_ratio - 1.0);
    }
    commands_out.push((
        EngineCommand::PatchEntity {
            id: entity_id,
            patch: EntityPatch {
                transform: Some(tf_local),
                ..Default::default()
            },
        },
        None,
    ));
    let name = entity_display_name(host, entity_id);
    Some(
        tf(
            "level_tools.status_scaled",
            &[("name", &name), ("s", &format!("{:.2}", tf_local.scale[0]))],
        ) /* Scaled '{name}' (scale = {s}) */,
    )
}

/// Reset Pitch & Roll to `0°` (keeping Yaw), or full Rotation `(0, 0, 0)` when `reset_yaw` is true.
pub fn level_entity_rotation(
    host: &EngineHost,
    entity_id: EntityId,
    reset_yaw: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, _, _) = entity_transforms(host, entity_id)?;
    tf_local.rot_deg[0] = 0.0;
    tf_local.rot_deg[2] = 0.0;
    if reset_yaw {
        tf_local.rot_deg[1] = 0.0;
    }
    commands_out.push((
        EngineCommand::PatchEntity {
            id: entity_id,
            patch: EntityPatch {
                transform: Some(tf_local),
                ..Default::default()
            },
        },
        None,
    ));
    let name = entity_display_name(host, entity_id);
    if reset_yaw {
        Some(tf("level_tools.status_reset_rot", &[("name", &name)]) /* Reset rotation on '{name}' */)
    } else {
        Some(tf("level_tools.status_leveled", &[("name", &name)]) /* Leveled '{name}' upright (Pitch/Roll = 0°) */)
    }
}

/// Reset local scale to `(1.0, 1.0, 1.0)` (keeping bottom pinned when `keep_bottom` is true).
pub fn reset_entity_scale(
    host: &mut EngineHost,
    entity_id: EntityId,
    keep_bottom: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, global, _) = entity_transforms(host, entity_id)?;
    let world_origin = global.transform_point3(Vec3::ZERO);
    let clearance = if keep_bottom {
        entity_bottom_clearance(host, entity_id, world_origin)
    } else {
        0.0
    };
    let old_sy = tf_local.scale[1].max(1e-4);
    tf_local.scale = [1.0, 1.0, 1.0];
    if keep_bottom && clearance.abs() > 1e-4 {
        tf_local.pos[1] += clearance * ((1.0 / old_sy) - 1.0);
    }
    commands_out.push((
        EngineCommand::PatchEntity {
            id: entity_id,
            patch: EntityPatch {
                transform: Some(tf_local),
                ..Default::default()
            },
        },
        None,
    ));
    let name = entity_display_name(host, entity_id);
    Some(tf("level_tools.status_reset_scale", &[("name", &name)]) /* Reset scale on '{name}' to 1.0 */)
}

/// Snap entity's current local position to the nearest `grid_step` increment.
pub fn snap_entity_to_grid(
    host: &EngineHost,
    entity_id: EntityId,
    grid_step: f32,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, _, _) = entity_transforms(host, entity_id)?;
    tf_local.pos[0] = snap_val(tf_local.pos[0], grid_step);
    tf_local.pos[1] = snap_val(tf_local.pos[1], grid_step);
    tf_local.pos[2] = snap_val(tf_local.pos[2], grid_step);
    commands_out.push((
        EngineCommand::PatchEntity {
            id: entity_id,
            patch: EntityPatch {
                transform: Some(tf_local),
                ..Default::default()
            },
        },
        None,
    ));
    let name = entity_display_name(host, entity_id);
    Some(
        tf(
            "level_tools.status_snapped_grid",
            &[("name", &name), ("step", &format!("{:.2}", grid_step))],
        ) /* Snapped '{name}' to {step}m grid */,
    )
}

/// Apply natural organic variation (random Yaw + uniform scale jitter + optional slight tilt) to `entity_id`.
pub fn randomize_entity_variation(
    host: &mut EngineHost,
    entity_id: EntityId,
    state: &mut LevelToolsState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, global, _) = entity_transforms(host, entity_id)?;
    let world_origin = global.transform_point3(Vec3::ZERO);
    let clearance = if state.keep_bottom_on_scale {
        entity_bottom_clearance(host, entity_id, world_origin)
    } else {
        0.0
    };
    if state.random_yaw {
        tf_local.rot_deg[1] = normalize_deg(state.next_rand_01() * 360.0 - 180.0);
    }
    if state.random_tilt_deg > 1e-3 {
        tf_local.rot_deg[0] = state.rand_signed() * state.random_tilt_deg;
        tf_local.rot_deg[2] = state.rand_signed() * state.random_tilt_deg;
    }
    if state.random_scale_jitter > 1e-3 {
        let mul = (1.0 + state.rand_signed() * state.random_scale_jitter).clamp(0.4, 2.5);
        let old_sy = tf_local.scale[1].max(1e-4);
        for axis in 0..3 {
            tf_local.scale[axis] = (tf_local.scale[axis] * mul).clamp(0.02, 100.0);
        }
        if state.keep_bottom_on_scale && clearance.abs() > 1e-4 {
            let ratio = tf_local.scale[1] / old_sy;
            tf_local.pos[1] += clearance * (ratio - 1.0);
        }
    }
    commands_out.push((
        EngineCommand::PatchEntity {
            id: entity_id,
            patch: EntityPatch {
                transform: Some(tf_local),
                ..Default::default()
            },
        },
        None,
    ));
    let name = entity_display_name(host, entity_id);
    Some(
        tf(
            "level_tools.status_randomized",
            &[
                ("name", &name),
                ("yaw", &format!("{:.0}", tf_local.rot_deg[1])),
                ("s", &format!("{:.2}", tf_local.scale[0])),
            ],
        ) /* Randomized '{name}' (Yaw {yaw}°, scale {s}) */,
    )
}

fn entity_display_name(host: &EngineHost, entity_id: EntityId) -> String {
    host.state
        .world
        .hecs_entity(entity_id)
        .and_then(|e| {
            host.state
                .world
                .ecs
                .get::<&Name>(e)
                .ok()
                .map(|n| n.0.clone())
        })
        .unwrap_or_else(|| format!("Entity_{}", entity_id.0))
}

/// Draw a crisp 3D-projected raycast landing ring, surface normal arrow, and coordinate pill.
fn draw_ray_target_preview(
    ui: &egui::Ui,
    viewport_rect: Rect,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    hit: SurfaceHit,
    accent: Color32,
    badge_label: &str,
) {
    let painter = ui.painter_at(viewport_rect);
    let proj = Projector::new(camera, viewport_rect, virt_size.0.max(1), virt_size.1.max(1));
    let n = hit.normal.normalize_or_zero();
    let up = if n.length_squared() > 0.25 { n } else { Vec3::Y };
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
        painter.add(egui::Shape::line(
            outer_pts,
            Stroke::new(2.0_f32, accent),
        ));
    }
    if inner_pts.len() >= 3 {
        painter.add(egui::Shape::line(
            inner_pts,
            Stroke::new(1.2_f32, accent.gamma_multiply(0.65)),
        ));
    }

    // Normal arrow + crosshair spokes
    let norm_len = (radius * 1.45).clamp(0.25, 1.8);
    proj.arrow(&painter, hit.pos, hit.pos + up * norm_len, accent, 2.0);
    proj.line(
        &painter,
        hit.pos - t_u * (radius * 1.25) + up * 0.015,
        hit.pos - t_u * (radius * 0.55) + up * 0.015,
        Stroke::new(1.4_f32, accent.gamma_multiply(0.85)),
    );
    proj.line(
        &painter,
        hit.pos + t_u * (radius * 0.55) + up * 0.015,
        hit.pos + t_u * (radius * 1.25) + up * 0.015,
        Stroke::new(1.4_f32, accent.gamma_multiply(0.85)),
    );
    proj.line(
        &painter,
        hit.pos - t_v * (radius * 1.25) + up * 0.015,
        hit.pos - t_v * (radius * 0.55) + up * 0.015,
        Stroke::new(1.4_f32, accent.gamma_multiply(0.85)),
    );
    proj.line(
        &painter,
        hit.pos + t_v * (radius * 0.55) + up * 0.015,
        hit.pos + t_v * (radius * 1.25) + up * 0.015,
        Stroke::new(1.4_f32, accent.gamma_multiply(0.85)),
    );

    if let Some(center_2d) = proj.project(hit.pos) {
        painter.circle_filled(center_2d, 3.2, Color32::WHITE);
        let text = format!(
            "{}  ({:.2}, {:.2}, {:.2})",
            badge_label, hit.pos.x, hit.pos.y, hit.pos.z
        );
        let galley = painter.layout_no_wrap(text, egui::FontId::proportional(11.0), Color32::WHITE);
        let pad = vec2(7.0, 3.0);
        let pill_size = galley.size() + pad * 2.0;
        let pill_pos = pos2(
            (center_2d.x - pill_size.x * 0.5)
                .clamp(viewport_rect.left() + 8.0, (viewport_rect.right() - pill_size.x - 52.0).max(viewport_rect.left() + 8.0)),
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

/// Compact square icon button tailored for the floating viewport tool rail.
fn rail_icon_button(
    ui: &mut Ui,
    kind: IconKind,
    active: bool,
    enabled: bool,
    accent: Color32,
    tooltip: &str,
) -> egui::Response {
    let size = Vec2::splat(26.0);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    if ui.is_rect_visible(rect) {
        let fill = if !enabled {
            Color32::from_rgba_unmultiplied(28, 32, 42, 120)
        } else if active {
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 62)
        } else if resp.hovered() {
            Color32::from_rgba_unmultiplied(54, 62, 80, 215)
        } else {
            Color32::from_rgba_unmultiplied(30, 35, 46, 175)
        };
        let stroke = if active && enabled {
            Stroke::new(1.2_f32, accent)
        } else if resp.hovered() && enabled {
            Stroke::new(1.0_f32, Color32::from_rgb(108, 122, 152))
        } else {
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(64, 72, 92, 130))
        };
        ui.painter()
            .rect(rect, CornerRadius::same(4), fill, stroke, egui::StrokeKind::Inside);

        let icon_col = if !enabled {
            Color32::from_rgb(95, 102, 118)
        } else if active {
            accent
        } else if resp.hovered() {
            Color32::WHITE
        } else {
            Color32::from_rgb(206, 214, 228)
        };
        icons::paint_icon(ui.painter(), rect.shrink(5.0), kind, icon_col);
    }
    resp.on_hover_text(tooltip)
}

fn draw_rail_divider(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(22.0, 5.0), Sense::hover());
    ui.painter().line_segment(
        [
            pos2(rect.left() + 2.0, rect.center().y),
            pos2(rect.right() - 2.0, rect.center().y),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(88, 98, 120, 140)),
    );
}

/// Render the floating top-right Viewport Level-Design Quick Tool Rail, its optional pop-out
/// settings drawer, and handle all interactive raycast placement (`Ctrl+W`, `Ctrl+Shift+W`,
/// `End`, `[` / `]`, `Ctrl+-` / `Ctrl+=`, `RayPlace`, `RayStamp`, and `Place Actors` drag-drop).
#[allow(clippy::too_many_arguments)]
pub fn draw_and_interact_level_tools(
    ui: &mut Ui,
    viewport_rect: Rect,
    viewport_resp: &egui::Response,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    host: &mut EngineHost,
    selected_entity: Option<EntityId>,
    gizmos: &mut GizmoSystem,
    state: &mut LevelToolsState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> LevelToolsFrameOut {
    let mut out = LevelToolsFrameOut::default();
    if host.mode.is_playing() || viewport_rect.width() < 160.0 || viewport_rect.height() < 160.0 {
        state.active_mode = LevelToolMode::None;
        state.dragging_actor_template_id = None;
        return out;
    }

    let has_sel = selected_entity.is_some();
    let wants_kb = ui.ctx().wants_keyboard_input();

    // ── 1. Calculate Top-Right Rail Anchor (avoids overlapping Split/Quad debug pills) ──
    let cmp = host.state.settings.debug_config.compare_mode;
    let has_top_right_debug_pill = (cmp == DebugCompareMode::SplitScreen
        && host.state.settings.debug_view != DebugView::Final)
        || cmp == DebugCompareMode::QuadOverview;
    let top_inset = if has_top_right_debug_pill { 38.0 } else { 10.0 };
    let right_inset = 10.0;

    let rail_w = if state.collapsed { 26.0 } else { 36.0 };
    let rail_max_h = (viewport_rect.height() - top_inset - 12.0).max(64.0);
    let rail_rect = Rect::from_min_size(
        pos2(
            viewport_rect.right() - right_inset - rail_w,
            viewport_rect.top() + top_inset,
        ),
        vec2(rail_w, rail_max_h),
    );

    // ── 2. Draw Floating Vertical Tool Rail ──
    let mut actual_rail_rect = rail_rect;
    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(rail_rect), |ui| {
        let frame_resp = egui::Frame::new()
            .fill(Color32::from_rgba_unmultiplied(18, 22, 30, 224))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(74, 86, 112, 190)))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(4, 5))
            .show(ui, |ui| {
                ui.set_max_width(rail_w - 8.0);
                ui.vertical_centered(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;

                    // Collapse / expand rail button
                    let collapse_tip = if state.collapsed {
                        t("level_tools.expand_rail") /* Expand Level-Design Tool Rail */
                    } else {
                        t("level_tools.collapse_rail") /* Collapse Level-Design Tool Rail */
                    };
                    let (cr, cresp) = ui.allocate_exact_size(vec2(18.0, 14.0), Sense::click());
                    if cresp.hovered() {
                        ui.painter().rect_filled(cr, CornerRadius::same(3), theme::BG_HOVER);
                    }
                    icons::paint_icon(
                        ui.painter(),
                        cr.shrink(1.5),
                        if state.collapsed {
                            IconKind::ChevronLeft
                        } else {
                            IconKind::ChevronRight
                        },
                        theme::TEXT_SECONDARY,
                    );
                    if cresp.on_hover_text(collapse_tip).clicked() {
                        state.collapsed = !state.collapsed;
                        if state.collapsed {
                            state.drawer_open = false;
                        }
                    }

                    if state.collapsed {
                        return;
                    }

                    draw_rail_divider(ui);

                    // ── Group 1: Raycast Placement & Stamp ──
                    let ray_place_on = state.active_mode == LevelToolMode::RayPlace;
                    let ray_tip = t("level_tools.ray_place_tip") /* Raycast Snap Place (Ctrl+W: snap to cursor now; click here to toggle continuous Ray-Place mode) */;
                    if rail_icon_button(
                        ui,
                        IconKind::RaySnap,
                        ray_place_on,
                        has_sel,
                        Color32::from_rgb(76, 196, 255),
                        ray_tip,
                    )
                    .clicked()
                    {
                        state.active_mode = if ray_place_on {
                            LevelToolMode::None
                        } else {
                            LevelToolMode::RayPlace
                        };
                    }

                    let stamp_on = state.active_mode == LevelToolMode::RayStamp;
                    let stamp_enabled = has_sel || state.active_place_template_id.is_some();
                    let stamp_tip = t("level_tools.ray_stamp_tip") /* Ray Stamp Brush — Left-click viewport to stamp clones of selected entity or active Place Actor template (Ctrl+Shift+W: instant clone to cursor) */;
                    if rail_icon_button(
                        ui,
                        IconKind::Stamp,
                        stamp_on,
                        stamp_enabled,
                        Color32::from_rgb(82, 224, 152),
                        stamp_tip,
                    )
                    .clicked()
                    {
                        state.active_mode = if stamp_on {
                            LevelToolMode::None
                        } else {
                            LevelToolMode::RayStamp
                        };
                    }

                    draw_rail_divider(ui);

                    // ── Group 2: Surface Snap & Alignment ──
                    let ground_tip = t("level_tools.snap_ground_tip") /* Snap to Surface / Drop to Floor (End) — places bottom flush on terrain or geometry underneath */;
                    if rail_icon_button(
                        ui,
                        IconKind::SnapGround,
                        false,
                        has_sel,
                        theme::ACCENT_BLUE,
                        ground_tip,
                    )
                    .clicked()
                    {
                        if let Some(eid) = selected_entity {
                            out.status_message =
                                drop_entity_to_floor(host, eid, state, commands_out);
                        }
                    }

                    let normal_tip = t("level_tools.align_normal_tip") /* Align to Surface Normal — tilt entity +Y to match slope normal when snapping or stamping */;
                    if rail_icon_button(
                        ui,
                        IconKind::NormalAlign,
                        state.align_normal,
                        true,
                        Color32::from_rgb(95, 210, 255),
                        normal_tip,
                    )
                    .clicked()
                    {
                        state.align_normal = !state.align_normal;
                    }

                    let snap_tip = tf(
                        "level_tools.grid_snap_tip",
                        &[("step", &format!("{:.2}", gizmos.snap.grid_step))],
                    ) /* Toggle Grid Snap ({step}m) — Shift+Click to snap selected entity to grid now */;
                    let snap_resp = rail_icon_button(
                        ui,
                        IconKind::Magnet,
                        gizmos.snap.enabled,
                        true,
                        theme::PAUSE_AMBER,
                        &snap_tip,
                    );
                    if snap_resp.clicked() {
                        let shift = ui.input(|i| i.modifiers.shift);
                        if shift {
                            if let Some(eid) = selected_entity {
                                out.status_message = snap_entity_to_grid(
                                    host,
                                    eid,
                                    gizmos.snap.grid_step,
                                    commands_out,
                                );
                            }
                        } else {
                            gizmos.snap.enabled = !gizmos.snap.enabled;
                        }
                    }

                    draw_rail_divider(ui);

                    // ── Group 3: Unity-Style Interactive Transform Gizmo Tools (Move / Rotate / Scale) + Level & Randomize ──
                    let move_active =
                        !state.is_modal_active() && gizmos.mode == GizmoMode::Translate;
                    let move_tip = t("level_tools.gizmo_move_tip") /* Move Tool (W) — drag XYZ arrows or planes directly on the selected object */;
                    if rail_icon_button(
                        ui,
                        IconKind::GizmoMove,
                        move_active,
                        true,
                        theme::ACCENT_BLUE,
                        move_tip,
                    )
                    .clicked()
                    {
                        state.active_mode = LevelToolMode::None;
                        gizmos.mode = GizmoMode::Translate;
                        if gizmos.visibility == GizmoVisibility::Off {
                            gizmos.visibility = GizmoVisibility::Selected;
                        }
                    }

                    let rotate_active =
                        !state.is_modal_active() && gizmos.mode == GizmoMode::Rotate;
                    let rotate_tip = t("level_tools.gizmo_rotate_tip") /* Rotate Tool (E) — drag XYZ rotation rings directly on the selected object */;
                    if rail_icon_button(
                        ui,
                        IconKind::GizmoRotate,
                        rotate_active,
                        true,
                        theme::ACCENT_BLUE,
                        rotate_tip,
                    )
                    .clicked()
                    {
                        state.active_mode = LevelToolMode::None;
                        gizmos.mode = GizmoMode::Rotate;
                        if gizmos.visibility == GizmoVisibility::Off {
                            gizmos.visibility = GizmoVisibility::Selected;
                        }
                    }

                    let scale_active =
                        !state.is_modal_active() && gizmos.mode == GizmoMode::Scale;
                    let scale_tip = t("level_tools.gizmo_scale_tip") /* Scale Tool (R) — drag XYZ axis handles or center cube directly on the selected object */;
                    if rail_icon_button(
                        ui,
                        IconKind::GizmoScale,
                        scale_active,
                        true,
                        theme::ACCENT_BLUE,
                        scale_tip,
                    )
                    .clicked()
                    {
                        state.active_mode = LevelToolMode::None;
                        gizmos.mode = GizmoMode::Scale;
                        if gizmos.visibility == GizmoVisibility::Off {
                            gizmos.visibility = GizmoVisibility::Selected;
                        }
                    }

                    let level_tip = t("level_tools.level_upright_tip") /* Level Upright (Pitch/Roll = 0°; Shift+Click resets full rotation) */;
                    if rail_icon_button(
                        ui,
                        IconKind::LevelUpright,
                        false,
                        has_sel,
                        theme::ACCENT_BLUE,
                        level_tip,
                    )
                    .clicked()
                    {
                        if let Some(eid) = selected_entity {
                            let shift = ui.input(|i| i.modifiers.shift);
                            out.status_message =
                                level_entity_rotation(host, eid, shift, commands_out);
                        }
                    }

                    let rand_tip = t("level_tools.randomize_tip") /* Randomize Natural Variation (Yaw + Scale Jitter) for organic props */;
                    if rail_icon_button(
                        ui,
                        IconKind::Randomize,
                        false,
                        has_sel,
                        Color32::from_rgb(198, 138, 255),
                        rand_tip,
                    )
                    .clicked()
                    {
                        if let Some(eid) = selected_entity {
                            out.status_message =
                                randomize_entity_variation(host, eid, state, commands_out);
                        }
                    }

                    draw_rail_divider(ui);

                    // ── Group 4: Duplicate & Tool Settings Drawer ──
                    let dup_tip = t("level_tools.duplicate_tip") /* Duplicate Selected Entity (Ctrl+D) */;
                    if rail_icon_button(
                        ui,
                        IconKind::Duplicate,
                        false,
                        has_sel,
                        theme::ACCENT_BLUE,
                        dup_tip,
                    )
                    .clicked()
                    {
                        out.request_duplicate = true;
                    }

                    let cfg_tip = t("level_tools.drawer_tip") /* Open / Close Level-Design Tool Options Drawer */;
                    if rail_icon_button(
                        ui,
                        IconKind::Settings,
                        state.drawer_open,
                        true,
                        theme::ACCENT_BLUE,
                        cfg_tip,
                    )
                    .clicked()
                    {
                        state.drawer_open = !state.drawer_open;
                    }
                });
            });
        actual_rail_rect = frame_resp.response.rect;
    });

    if ui.rect_contains_pointer(actual_rail_rect) {
        out.consumed_pointer = true;
        out.consumed_click = true;
    }

    // ── 3. Optional Pop-Out Tool Settings Drawer (to the left of the rail) ──
    let mut drawer_rect = Rect::NOTHING;
    if state.drawer_open && !state.collapsed {
        let dw = 224.0_f32.min((viewport_rect.width() - rail_w - 28.0).max(160.0));
        let dh = (viewport_rect.height() - top_inset - 14.0).max(160.0);
        let d_bounds = Rect::from_min_size(
            pos2(actual_rail_rect.left() - dw - 6.0, actual_rail_rect.top()),
            vec2(dw, dh),
        );
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(d_bounds), |ui| {
            let d_resp = egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(18, 22, 31, 236))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(78, 92, 120, 210)))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(dw - 16.0);
                    ui.horizontal(|ui| {
                        icons::draw_inline_icon(
                            ui,
                            13.0,
                            IconKind::RaySnap,
                            Color32::from_rgb(76, 196, 255),
                        );
                        ui.label(
                            egui::RichText::new(t("level_tools.drawer_title") /* Level-Design Tools */)
                                .strong()
                                .size(12.0),
                        );
                    });
                    ui.separator();

                    // Active Stamp Template Banner (if bound from Place Actors)
                    if let Some(tid) = state.active_place_template_id.as_deref() {
                        let tname = find_actor_template(tid)
                            .map(|tmpl| tmpl.display_label())
                            .unwrap_or_else(|| crate::prefab_library::prefab_name(tid));
                        let clear = ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(tf(
                                    "level_tools.brush_template",
                                    &[("name", &tname)],
                                ) /* Brush: {name} */)
                                .size(11.0)
                                .color(Color32::from_rgb(82, 224, 152)),
                            );
                            ui
                                .small_button(t("level_tools.clear_brush") /* Clear */)
                                .clicked()
                        }).inner;
                        if clear {
                            state.active_place_template_id = None;
                        }
                        ui.add_space(2.0);
                    }

                    // Rotation step selector
                    ui.label(
                        egui::RichText::new(t("level_tools.rot_step_label") /* Rotation Step */)
                            .size(10.5)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for deg in [15.0f32, 30.0, 45.0, 90.0] {
                            let active = (state.rot_step_deg - deg).abs() < 0.1;
                            if ui
                                .selectable_label(active, format!("{deg:.0}°"))
                                .clicked()
                            {
                                state.rot_step_deg = deg;
                            }
                        }
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new("180°").small(),
                            )
                            .on_hover_text(t("level_tools.flip_180_tip") /* Flip Selected 180° around Y */)
                            .clicked()
                        {
                            if let Some(eid) = selected_entity {
                                out.status_message =
                                    rotate_entity_yaw(host, eid, 180.0, commands_out);
                            }
                        }
                    });
                    ui.add_space(4.0);

                    // Scale step selector + Keep bottom grounded
                    ui.label(
                        egui::RichText::new(t("level_tools.scale_step_label") /* Scale Step */)
                            .size(10.5)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        for pct in [10.0f32, 15.0, 25.0, 50.0] {
                            let active = (state.scale_step_pct - pct).abs() < 0.1;
                            if ui
                                .selectable_label(active, format!("{pct:.0}%"))
                                .clicked()
                            {
                                state.scale_step_pct = pct;
                            }
                        }
                        if ui
                            .add_enabled(has_sel, egui::Button::new("1×").small())
                            .on_hover_text(t("level_tools.reset_scale_tip") /* Reset Scale to (1, 1, 1) */)
                            .clicked()
                        {
                            if let Some(eid) = selected_entity {
                                out.status_message = reset_entity_scale(
                                    host,
                                    eid,
                                    state.keep_bottom_on_scale,
                                    commands_out,
                                );
                            }
                        }
                    });
                    ui.checkbox(
                        &mut state.keep_bottom_on_scale,
                        t("level_tools.keep_bottom_on_scale") /* Anchor bottom when scaling */,
                    );
                    ui.add_space(4.0);

                    // Surface snapping offset & Grid step
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(t("level_tools.surface_offset") /* Surface Offset */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.surface_offset)
                                .speed(0.01)
                                .range(-0.5..=1.0)
                                .fixed_decimals(2)
                                .suffix(" m"),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        ui.label(
                            egui::RichText::new(t("level_tools.grid_step") /* Grid */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        for step in [0.1f32, 0.25, 0.5, 1.0] {
                            let active = (gizmos.snap.grid_step - step).abs() < 0.005;
                            if ui
                                .selectable_label(active, format!("{step}"))
                                .clicked()
                            {
                                gizmos.snap.grid_step = step;
                            }
                        }
                    });
                    ui.add_space(4.0);
                    ui.separator();

                    // Natural scatter / randomize settings
                    ui.label(
                        egui::RichText::new(t("level_tools.variation_header") /* Random / Stamp Variation */)
                            .size(10.5)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.checkbox(
                        &mut state.stamp_randomize,
                        t("level_tools.stamp_randomize") /* Auto-randomize on Stamp */,
                    );
                    ui.checkbox(
                        &mut state.random_yaw,
                        t("level_tools.random_yaw") /* Random Yaw (0°..360°) */,
                    );
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(t("level_tools.scale_jitter") /* Scale Jitter */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        let mut pct = state.random_scale_jitter * 100.0;
                        if ui
                            .add(
                                egui::DragValue::new(&mut pct)
                                    .speed(1.0)
                                    .range(0.0..=50.0)
                                    .fixed_decimals(0)
                                    .suffix("%"),
                            )
                            .changed()
                        {
                            state.random_scale_jitter = (pct * 0.01).clamp(0.0, 0.5);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(t("level_tools.tilt_jitter") /* Organic Tilt */)
                                .size(10.5)
                                .color(theme::TEXT_SECONDARY),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.random_tilt_deg)
                                .speed(0.5)
                                .range(0.0..=20.0)
                                .fixed_decimals(1)
                                .suffix("°"),
                        );
                    });

                    ui.add_space(4.0);
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new(t("level_tools.snap_grid_now") /* Snap Grid */).small(),
                            )
                            .clicked()
                        {
                            if let Some(eid) = selected_entity {
                                out.status_message = snap_entity_to_grid(
                                    host,
                                    eid,
                                    gizmos.snap.grid_step,
                                    commands_out,
                                );
                            }
                        }
                        if ui
                            .add_enabled(
                                has_sel,
                                egui::Button::new(t("level_tools.reset_rot_btn") /* Reset Rot */).small(),
                            )
                            .clicked()
                        {
                            if let Some(eid) = selected_entity {
                                out.status_message =
                                    level_entity_rotation(host, eid, true, commands_out);
                            }
                        }
                    });

                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new(t("level_tools.hotkeys_hint") /* Ctrl+W: Ray Snap · Ctrl+Shift+W: Ray Clone · End: Ground · [ / ]: Yaw */)
                            .size(9.5)
                            .color(theme::TEXT_MUTED),
                    );
                });
            drawer_rect = d_resp.response.rect;
        });
        if ui.rect_contains_pointer(drawer_rect) {
            out.consumed_pointer = true;
            out.consumed_click = true;
        }
    }

    // ── 4. Keyboard Shortcuts (`Ctrl+W`, `Ctrl+Shift+W`, `End`, `[` / `]`, `Ctrl+-` / `Ctrl+=`, `Esc`) ──
    if !wants_kb {
        let (
            ctrl_w,
            ctrl_shift_w,
            key_end,
            key_lbracket,
            key_rbracket,
            ctrl_minus,
            ctrl_plus,
            key_esc,
        ) = ui.ctx().input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            let no_mod = !ctrl && !i.modifiers.alt;
            (
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::W),
                ctrl && i.modifiers.shift && i.key_pressed(egui::Key::W),
                no_mod && i.key_pressed(egui::Key::End),
                no_mod && i.key_pressed(egui::Key::OpenBracket),
                no_mod && i.key_pressed(egui::Key::CloseBracket),
                ctrl && i.key_pressed(egui::Key::Minus),
                ctrl && (i.key_pressed(egui::Key::Equals) || i.key_pressed(egui::Key::Plus)),
                i.key_pressed(egui::Key::Escape),
            )
        });

        if key_esc && state.is_modal_active() {
            state.cancel_mode();
        }

        if let Some(eid) = selected_entity {
            if ctrl_w {
                let ptr = ui
                    .ctx()
                    .pointer_hover_pos()
                    .filter(|p| viewport_rect.contains(*p))
                    .unwrap_or_else(|| viewport_rect.center());
                out.status_message = raycast_snap_selected_to_cursor(
                    host,
                    camera,
                    viewport_rect,
                    ptr,
                    eid,
                    state,
                    gizmos,
                    commands_out,
                );
            } else if ctrl_shift_w {
                let ptr = ui
                    .ctx()
                    .pointer_hover_pos()
                    .filter(|p| viewport_rect.contains(*p))
                    .unwrap_or_else(|| viewport_rect.center());
                let (_, global, _) = entity_transforms(host, eid).unwrap_or((
                    Transform::default(),
                    Mat4::IDENTITY,
                    Mat4::IDENTITY,
                ));
                let fallback_y = global.transform_point3(Vec3::ZERO).y.min(0.0);
                if let Some(hit) = screen_ray_hit_surface(
                    host,
                    camera,
                    viewport_rect,
                    ptr,
                    Some(eid),
                    fallback_y,
                ) {
                    out.status_message = clone_entity_to_hit(
                        host,
                        eid,
                        hit,
                        state,
                        gizmos,
                        false,
                        commands_out,
                    );
                }
            } else if key_end {
                out.status_message = drop_entity_to_floor(host, eid, state, commands_out);
            } else if key_lbracket {
                out.status_message =
                    rotate_entity_yaw(host, eid, -state.rot_step_deg, commands_out);
            } else if key_rbracket {
                out.status_message =
                    rotate_entity_yaw(host, eid, state.rot_step_deg, commands_out);
            } else if ctrl_minus {
                let f = 1.0 / (1.0 + state.scale_step_pct * 0.01);
                out.status_message =
                    scale_entity_factor(host, eid, f, state.keep_bottom_on_scale, commands_out);
            } else if ctrl_plus {
                let f = 1.0 + state.scale_step_pct * 0.01;
                out.status_message =
                    scale_entity_factor(host, eid, f, state.keep_bottom_on_scale, commands_out);
            }
        }
    }

    // ── 5. Interactive `Place Actors` Drag-and-Drop Surface Raycast Placement ──
    if let Some(tmpl_id) = state.dragging_actor_template_id {
        let over_vp = ui.rect_contains_pointer(viewport_rect)
            && !ui.rect_contains_pointer(actual_rail_rect)
            && !ui.rect_contains_pointer(drawer_rect);
        if over_vp {
            if let (Some(tmpl), Some(ptr)) =
                (find_actor_template(tmpl_id), ui.ctx().pointer_interact_pos())
            {
                if let Some(hit) =
                    screen_ray_hit_surface(host, camera, viewport_rect, ptr, None, 0.0)
                {
                    let badge = tmpl.display_label();
                    draw_ray_target_preview(
                        ui,
                        viewport_rect,
                        camera,
                        virt_size,
                        hit,
                        Color32::from_rgb(82, 224, 152),
                        &badge,
                    );
                    if ui.input(|i| i.pointer.any_released()) {
                        out.status_message = Some(spawn_actor_template_at_hit(
                            host,
                            tmpl,
                            selected_entity,
                            hit,
                            state,
                            gizmos,
                            false,
                            commands_out,
                        ));
                        state.dragging_actor_template_id = None;
                        out.consumed_pointer = true;
                        out.consumed_click = true;
                    }
                }
            }
        }
        if ui.input(|i| i.pointer.any_released()) {
            state.dragging_actor_template_id = None;
        }
    }

    // ── 6. Interactive Continuous `RayPlace` / `RayStamp` Mode Overlay & Click Handling ──
    if state.is_modal_active() && !out.consumed_pointer {
        let pointer_in_vp = ui
            .ctx()
            .pointer_hover_pos()
            .filter(|p| viewport_rect.contains(*p));
        let rmb_clicked = viewport_resp.clicked_by(egui::PointerButton::Secondary);
        if rmb_clicked {
            state.active_mode = LevelToolMode::None;
            out.consumed_click = true;
        } else if let Some(ptr) = pointer_in_vp {
            let excluded = match state.active_mode {
                LevelToolMode::RayPlace => selected_entity,
                LevelToolMode::RayStamp => None,
                LevelToolMode::None => None,
            };
            let fallback_y = selected_entity
                .and_then(|eid| entity_transforms(host, eid))
                .map(|(_, g, _)| g.transform_point3(Vec3::ZERO).y.min(0.0))
                .unwrap_or(0.0);

            if let Some(hit) =
                screen_ray_hit_surface(host, camera, viewport_rect, ptr, excluded, fallback_y)
            {
                let (accent, badge) = match state.active_mode {
                    LevelToolMode::RayPlace => (
                        Color32::from_rgb(76, 196, 255),
                        t("level_tools.mode_ray_place_badge") /* Ray Snap (LMB / RMB exit) */,
                    ),
                    LevelToolMode::RayStamp => (
                        Color32::from_rgb(82, 224, 152),
                        t("level_tools.mode_ray_stamp_badge") /* Ray Stamp (LMB / RMB exit) */,
                    ),
                    LevelToolMode::None => (theme::ACCENT_BLUE, ""),
                };
                draw_ray_target_preview(
                    ui,
                    viewport_rect,
                    camera,
                    virt_size,
                    hit,
                    accent,
                    badge,
                );

                if viewport_resp.clicked_by(egui::PointerButton::Primary) {
                    out.consumed_click = true;
                    match state.active_mode {
                        LevelToolMode::RayPlace => {
                            if let Some(eid) = selected_entity {
                                let grid_snap =
                                    gizmos.snap.enabled.then_some(gizmos.snap.grid_step);
                                if let Some(next_tf) = compute_grounded_placement_transform(
                                    host,
                                    eid,
                                    hit,
                                    state.align_normal,
                                    state.surface_offset,
                                    grid_snap,
                                ) {
                                    commands_out.push((
                                        EngineCommand::PatchEntity {
                                            id: eid,
                                            patch: EntityPatch {
                                                transform: Some(next_tf),
                                                ..Default::default()
                                            },
                                        },
                                        None,
                                    ));
                                    let name = entity_display_name(host, eid);
                                    out.status_message = Some(
                                        tf(
                                            "level_tools.status_ray_snapped",
                                            &[
                                                ("name", &name),
                                                ("x", &format!("{:.2}", hit.pos.x)),
                                                ("y", &format!("{:.2}", hit.pos.y)),
                                                ("z", &format!("{:.2}", hit.pos.z)),
                                            ],
                                        ) /* Ray-snapped '{name}' to ({x}, {y}, {z}) */,
                                    );
                                }
                            }
                        }
                        LevelToolMode::RayStamp => {
                            let apply_rand = state.stamp_randomize;
                            if let Some(tid) = state.active_place_template_id.as_deref() {
                                if let Some(tmpl) = find_actor_template(tid) {
                                    out.status_message = Some(spawn_actor_template_at_hit(
                                        host,
                                        tmpl,
                                        selected_entity,
                                        hit,
                                        state,
                                        gizmos,
                                        apply_rand,
                                        commands_out,
                                    ));
                                } else if tid.starts_with("res://") {
                                    out.spawn_prefab_at = Some((
                                        tid.to_owned(),
                                        placement_at_hit(hit, state, gizmos, apply_rand, Transform::default(), 0.0),
                                    ));
                                }
                            } else if let Some(eid) = selected_entity {
                                out.status_message = clone_entity_to_hit(
                                    host,
                                    eid,
                                    hit,
                                    state,
                                    gizmos,
                                    apply_rand,
                                    commands_out,
                                );
                            }
                        }
                        LevelToolMode::None => {}
                    }
                }
            }
        }
    }

    out
}

// ============================================================================
// Unity Scene View Style Viewport Flythrough Preview (`Shift + WASD/QE` + Scroll Speed)
// ============================================================================

pub const FLY_SPEED_MIN: f32 = 0.25;
pub const FLY_SPEED_MAX: f32 = 120.0;
pub const FLY_SPEED_DEFAULT: f32 = 6.0;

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
            camera.fly_translate(self.velocity * dt);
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
    let shift_mode = shift && !ctrl && !alt && (viewport_hovered || fly.flying_active || rmb_dragged);
    // Secondary classic Unity trigger: hold RMB + press WASD/QE (or continue RMB look once engaged)
    let rmb_fly_mode =
        rmb_down && !ctrl && !alt && (rmb_dragged || viewport_hovered) && (any_move_key || fly.rmb_fps_look_active || shift);

    if rmb_fly_mode {
        fly.rmb_fps_look_active = true;
    }

    // 1. FPS Free-Look around camera eye when dragging RMB during Shift or Unity RMB fly mode
    if (shift_mode || fly.rmb_fps_look_active) && rmb_dragged {
        let delta = resp.drag_delta();
        if delta.length_sq() > 1e-6 {
            camera.fps_look(delta.x, delta.y);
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
        if shift_mode || fly.rmb_fps_look_active {
            out.consumed_scroll = true;
        }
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
            pos2(viewport_rect.center().x, viewport_rect.bottom() - pill_h * 0.5 - 12.0),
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
            Stroke::new(
                1.0_f32,
                theme::ACCENT_BLUE.gamma_multiply(0.75 * hud_alpha),
            ),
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

        // Mini logarithmic speed gauge bar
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

        // Second line: compact controls hint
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_normal_alignment_maps_up_axis_to_slope_normal() {
        let slope_n = Vec3::new(0.35, 0.90, -0.25).normalize();
        let q = build_surface_aligned_quat(slope_n, 60.0, true, 0.0, 0.0);
        let aligned_up = q * Vec3::Y;
        assert!(
            (aligned_up - slope_n).length() < 1e-4,
            "Expected aligned up {aligned_up:?} to match slope normal {slope_n:?}"
        );
        // Round-trip through YXZ euler degrees preserves aligned up axis
        let deg = rot_deg_from_quat(q);
        let q_rt = Quat::from_euler(
            EulerRot::YXZ,
            deg[1].to_radians(),
            deg[0].to_radians(),
            deg[2].to_radians(),
        );
        let up_rt = q_rt * Vec3::Y;
        assert!(
            (up_rt - slope_n).length() < 1e-3,
            "Euler round-trip up {up_rt:?} drifted from {slope_n:?}"
        );
    }

    #[test]
    fn normalize_deg_and_grid_snap_behave_cleanly() {
        assert!((normalize_deg(225.0) - (-135.0)).abs() < 1e-4);
        assert!((normalize_deg(-180.0) - 180.0).abs() < 1e-4);
        assert!((snap_val(1.37, 0.25) - 1.25).abs() < 1e-5);
        assert!((snap_val(1.38, 0.25) - 1.50).abs() < 1e-5);
    }

    #[test]
    fn level_tools_mode_and_rng_are_well_behaved() {
        let mut st = LevelToolsState::default();
        assert!(!st.is_modal_active());
        st.set_stamp_template("sdf_box");
        assert!(st.is_modal_active());
        assert_eq!(st.active_mode, LevelToolMode::RayStamp);
        assert_eq!(st.active_place_template_id.as_deref(), Some("sdf_box"));
        for _ in 0..32 {
            let v = st.next_rand_01();
            assert!((0.0..=1.0).contains(&v));
        }
        st.cancel_mode();
        assert!(!st.is_modal_active());
    }

    #[test]
    fn fly_camera_scroll_speed_and_wasd_kinematics_behave_smoothly() {
        let mut fly = FlyCameraState::default();
        assert!((fly.speed - FLY_SPEED_DEFAULT).abs() < 1e-4);

        let before = fly.speed;
        fly.adjust_speed_by_scroll(64.0);
        assert!(fly.speed > before, "scrolling up must increase fly speed");

        for _ in 0..40 {
            fly.adjust_speed_by_scroll(128.0);
        }
        assert!((fly.speed - FLY_SPEED_MAX).abs() < 1e-4);

        for _ in 0..80 {
            fly.adjust_speed_by_scroll(-128.0);
        }
        assert!((fly.speed - FLY_SPEED_MIN).abs() < 1e-4);

        fly.speed = 10.0;
        let mut cam = OrbitCamera::new_isometric();
        cam.set_perspective_preset();
        let eye0 = cam.eye_position();
        let (fwd, _, _) = cam.basis();
        for _ in 0..15 {
            assert!(fly.step_kinematics(&mut cam, Vec3::new(0.0, 0.0, 1.0), 0.016));
        }
        let disp = cam.eye_position() - eye0;
        assert!(
            disp.dot(fwd) > 0.5,
            "holding W must fly forward along camera forward vector; disp={disp:?}"
        );
        // Releasing keys smoothly damps back to rest
        for _ in 0..80 {
            fly.step_kinematics(&mut cam, Vec3::ZERO, 0.016);
        }
        assert!(fly.velocity.length() < 1e-3);
    }
}

