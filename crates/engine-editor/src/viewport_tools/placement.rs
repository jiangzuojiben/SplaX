//! Pure CPU level-design placement, surface-snapping, ground-anchored scaling,
//! and `EngineCommand` generation for SplaX Studio.
//!
//! Deliberately decoupled from `egui` and GPU resources so every transform and
//! `CommandBus` Undo/Redo path can be verified deterministically in unit tests.

use crate::actor_catalog::ActorTemplate;
use crate::i18n::tf;
use engine_assets::asset_server::AssetServer;
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EntityId, GlobalTransform, Name, Transform};
use engine_ecs::world::{EntityBlueprint, EntityPatch, GameWorld};
use engine_scene::spatial::{
    collect_entity_subtree_ids, compute_entity_subtree_world_aabb,
    raycast_world_with_assets_excluding,
};
use engine_splat::PixelMaterialComp;
use glam::{EulerRot, Mat3, Mat4, Quat, Vec3};
use std::collections::HashSet;

/// Active interactive viewport placement mode toggled from the floating level-design rail.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LevelToolMode {
    #[default]
    None,
    /// Click anywhere in the 3D viewport to raycast-snap the selected entity onto the hit surface.
    RayPlace,
    /// Click anywhere in the 3D viewport to raycast-stamp clones of the locked source entity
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
    /// Optional `Place Actors` template ID bound as the active `RayStamp` brush.
    pub active_place_template_id: Option<&'static str>,
    /// Locked source entity while `RayStamp` is active so consecutive stamps clone the original
    /// entity rather than cascading `_Copy_Copy` names or compounding scale jitter.
    pub stamp_source_entity: Option<EntityId>,
    /// Monotonic counter for clean sequential stamp naming (`Name_01`, `Name_02`, ...).
    stamp_serial: u32,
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
            stamp_source_entity: None,
            stamp_serial: 0,
            rng_state: 0x51A7_9E37_79B9_7F4A,
        }
    }
}

impl LevelToolsState {
    #[inline]
    pub fn next_rand_01(&mut self) -> f32 {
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
    pub fn rand_signed(&mut self) -> f32 {
        self.next_rand_01() * 2.0 - 1.0
    }

    pub fn is_modal_active(&self) -> bool {
        self.active_mode != LevelToolMode::None
    }

    pub fn cancel_mode(&mut self) {
        self.active_mode = LevelToolMode::None;
        self.stamp_source_entity = None;
        self.stamp_serial = 0;
    }

    pub fn enter_ray_place(&mut self) {
        self.active_mode = LevelToolMode::RayPlace;
        self.stamp_source_entity = None;
        self.stamp_serial = 0;
    }

    pub fn enter_ray_stamp(&mut self, selected_entity: Option<EntityId>) {
        self.active_mode = LevelToolMode::RayStamp;
        self.stamp_source_entity = if self.active_place_template_id.is_some() {
            None
        } else {
            selected_entity
        };
        self.stamp_serial = 0;
    }

    pub fn set_stamp_template(&mut self, template_id: &'static str) {
        self.active_place_template_id = Some(template_id);
        self.active_mode = LevelToolMode::RayStamp;
        self.stamp_source_entity = None;
        self.stamp_serial = 0;
    }

    pub fn next_stamp_serial(&mut self) -> u32 {
        self.stamp_serial = self.stamp_serial.saturating_add(1);
        self.stamp_serial
    }

    pub fn select_entity_stamp_source(&mut self, selected_entity: Option<EntityId>) {
        self.active_place_template_id = None;
        if self.active_mode == LevelToolMode::RayStamp {
            self.stamp_source_entity = selected_entity;
            self.stamp_serial = 0;
        }
    }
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
    crate::actor_catalog::find_actor_template(id)
}

/// Cast a ray from `camera` through normalized screen UV `(u, v)` (`aspect = width / height`)
/// against the Edit scene, excluding `excluded_root` and all of its descendants.
/// Falls back to horizontal plane `y = fallback_y`.
pub fn screen_uv_ray_hit_surface(
    world: &GameWorld,
    assets: &mut AssetServer,
    camera: &OrbitCamera,
    uv_x: f32,
    uv_y: f32,
    aspect: f32,
    excluded_root: Option<EntityId>,
    fallback_y: f32,
) -> Option<SurfaceHit> {
    let (ro, rd) = camera.screen_uv_ray(uv_x.clamp(0.0, 1.0), uv_y.clamp(0.0, 1.0), aspect.max(0.01));
    let excluded = excluded_root
        .map(|root| collect_entity_subtree_ids(world, root))
        .unwrap_or_default();
    let rhit = raycast_world_with_assets_excluding(world, assets, ro, rd, 250.0, &excluded);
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

    // Horizontal ground plane fallback (`y = fallback_y`, defaulting to `y = 0.0`)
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
pub fn normalize_deg(deg: f32) -> f32 {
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
pub fn rot_deg_from_quat(q: Quat) -> [f32; 3] {
    let qn = if q.is_finite() && q.length_squared() > 1e-8 {
        q.normalize()
    } else {
        Quat::IDENTITY
    };
    let (ry, rx, rz) = qn.to_euler(EulerRot::YXZ);
    [
        normalize_deg(rx.to_degrees()),
        normalize_deg(ry.to_degrees()),
        normalize_deg(rz.to_degrees()),
    ]
}

#[inline]
pub fn snap_val(val: f32, step: f32) -> f32 {
    if step > 1e-4 && val.is_finite() {
        (val / step).round() * step
    } else {
        val
    }
}

/// Safely extract an orthonormal world rotation quaternion from an arbitrary affine matrix
/// (never panics on mirrored/negative-scale/sheared/degenerate matrices).
pub fn safe_rotation_from_mat4(m: Mat4) -> Quat {
    if !m.is_finite() {
        return Quat::IDENTITY;
    }
    let mut x = m.x_axis.truncate();
    let mut y = m.y_axis.truncate();
    let mut z = m.z_axis.truncate();
    let lx = x.length();
    let ly = y.length();
    let lz = z.length();
    if lx < 1e-6 || ly < 1e-6 || lz < 1e-6 {
        return Quat::IDENTITY;
    }
    x /= lx;
    // Gram-Schmidt orthonormalization so sheared bases never break Quat::from_mat3
    y = (y - x * y.dot(x)).normalize_or_zero();
    if y.length_squared() < 0.25 {
        return Quat::IDENTITY;
    }
    z = x.cross(y).normalize_or_zero();
    if z.length_squared() < 0.25 {
        return Quat::IDENTITY;
    }
    let rot_m = Mat3::from_cols(x, y, z);
    let q = Quat::from_mat3(&rot_m);
    if q.is_finite() && q.length_squared() > 1e-8 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Compute entity's parent global transform matrix (or `Mat4::IDENTITY` for root entities).
pub fn parent_world_mat(world: &GameWorld, entity_id: EntityId) -> Mat4 {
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

/// Compute entity's current local `Transform`, world-space `GlobalTransform`, and parent world matrix.
pub fn entity_transforms(world: &GameWorld, entity_id: EntityId) -> Option<(Transform, Mat4, Mat4)> {
    let e = world.hecs_entity(entity_id)?;
    let local = *world.ecs.get::<&Transform>(e).ok()?;
    let global = world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or_else(|_| local.to_mat4());
    let parent_m = parent_world_mat(world, entity_id);
    Some((local, global, parent_m))
}

/// Compute how far the entity's bounding-box bottom lies below its world origin (`>= 0` typically).
pub fn entity_bottom_clearance(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_id: EntityId,
    world_origin: Vec3,
) -> f32 {
    let default_res = world.meta.default_res.clamp(0.035, 0.45);
    if let Some((bmin, _bmax)) =
        compute_entity_subtree_world_aabb(world, assets, entity_id, default_res)
    {
        let diff = world_origin.y - bmin.y;
        if diff.is_finite() {
            return diff.clamp(-20.0, 20.0);
        }
    }
    0.0
}

/// Build a world-space quaternion aligned to `surface_normal` while preserving `yaw_deg` (plus optional tilt).
pub fn build_surface_aligned_quat(
    surface_normal: Vec3,
    yaw_deg: f32,
    align_normal: bool,
    extra_pitch_deg: f32,
    extra_roll_deg: f32,
) -> Quat {
    let yaw_q = Quat::from_rotation_y(yaw_deg.to_radians());
    let base_q = if align_normal {
        let n = surface_normal.normalize_or_zero();
        if n.is_finite() && n.length_squared() > 0.25 {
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
/// keeping the provided local `scale`. Safe for degenerate/mirrored parent matrices.
pub fn world_to_local_transform(
    world_pos: Vec3,
    world_rot: Quat,
    local_scale: [f32; 3],
    parent_mat: Mat4,
) -> Transform {
    if parent_mat == Mat4::IDENTITY
        || !parent_mat.is_finite()
        || parent_mat.determinant().abs() <= 1e-8
    {
        return Transform {
            pos: world_pos.to_array(),
            rot_deg: rot_deg_from_quat(world_rot),
            scale: local_scale,
        };
    }
    let parent_inv = parent_mat.inverse();
    let parent_rot = safe_rotation_from_mat4(parent_mat);
    let local_pos = parent_inv.transform_point3(world_pos);
    let local_rot = parent_rot.inverse() * world_rot;
    Transform {
        pos: if local_pos.is_finite() {
            local_pos.to_array()
        } else {
            world_pos.to_array()
        },
        rot_deg: rot_deg_from_quat(local_rot),
        scale: local_scale,
    }
}

/// Apply a world-space position delta onto a local `Transform`, properly accounting for parent
/// rotation/scale so child entities stay pinned to the world ground plane.
fn apply_world_pos_offset_to_local(
    local_pos: [f32; 3],
    world_origin: Vec3,
    world_delta: Vec3,
    parent_mat: Mat4,
) -> [f32; 3] {
    if world_delta.length_squared() <= 1e-10 {
        return local_pos;
    }
    if parent_mat == Mat4::IDENTITY
        || !parent_mat.is_finite()
        || parent_mat.determinant().abs() <= 1e-8
    {
        return (Vec3::from(local_pos) + world_delta).to_array();
    }
    let target_world = world_origin + world_delta;
    let next_local = parent_mat.inverse().transform_point3(target_world);
    if next_local.is_finite() {
        next_local.to_array()
    } else {
        local_pos
    }
}

/// Compute a grounded `Transform` placing `entity_id` flush on `hit`.
pub fn compute_grounded_placement_transform(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_id: EntityId,
    hit: SurfaceHit,
    align_normal: bool,
    surface_offset: f32,
    grid_snap: Option<f32>,
) -> Option<Transform> {
    let (local, global, parent_mat) = entity_transforms(world, entity_id)?;
    let cur_world_rot = safe_rotation_from_mat4(global);
    let world_origin = global.transform_point3(Vec3::ZERO);
    let (cur_yaw_rad, _, _) = cur_world_rot.to_euler(EulerRot::YXZ);
    let clearance = entity_bottom_clearance(world, assets, entity_id, world_origin);

    let mut target_surface = hit.pos;
    if let Some(step) = grid_snap {
        target_surface.x = snap_val(target_surface.x, step);
        target_surface.z = snap_val(target_surface.z, step);
    }

    let n = hit.normal.normalize_or_zero();
    let up_axis = if align_normal && n.is_finite() && n.length_squared() > 0.25 {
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

/// Push an `EngineCommand::PatchEntity` snapping `entity_id` onto `hit`.
pub fn snap_entity_to_hit(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_id: EntityId,
    hit: SurfaceHit,
    state: &LevelToolsState,
    grid_snap: Option<f32>,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let next_tf = compute_grounded_placement_transform(
        world,
        assets,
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
    let name = entity_display_name(world, entity_id);
    Some(tf(
        "level_tools.status_ray_snapped",
        &[
            ("name", &name),
            ("x", &format!("{:.2}", hit.pos.x)),
            ("y", &format!("{:.2}", hit.pos.y)),
            ("z", &format!("{:.2}", hit.pos.z)),
        ],
    ) /* Ray-snapped '{name}' to ({x}, {y}, {z}) */)
}

/// Execute `Ctrl+Shift+W` or `RayStamp` click: clone `entity_id` and place it grounded onto `hit`.
/// When `serial` is `Some(k)`, uses clean sequential naming (`Name_01`, `Name_02`, ...) instead of
/// cascading `_Copy_Copy`.
#[allow(clippy::too_many_arguments)]
pub fn clone_entity_to_hit(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_id: EntityId,
    hit: SurfaceHit,
    state: &mut LevelToolsState,
    grid_snap: Option<f32>,
    apply_random: bool,
    serial: Option<u32>,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let mut dup = world.export_blueprint(entity_id)?;
    let (_, global, parent_mat) = entity_transforms(world, entity_id)?;
    let cur_world_rot = safe_rotation_from_mat4(global);
    let world_origin = global.transform_point3(Vec3::ZERO);
    let (cur_yaw_rad, _, _) = cur_world_rot.to_euler(EulerRot::YXZ);
    let base_clearance = entity_bottom_clearance(world, assets, entity_id, world_origin);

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
    if let Some(step) = grid_snap {
        target_surface.x = snap_val(target_surface.x, step);
        target_surface.z = snap_val(target_surface.z, step);
    }

    let n = hit.normal.normalize_or_zero();
    let up_axis = if state.align_normal && n.is_finite() && n.length_squared() > 0.25 {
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
    let base_name = dup.name.trim_end_matches("_Copy");
    dup.name = match serial {
        Some(idx) => format!("{base_name}_{idx:02}"),
        None => format!("{base_name}_Copy"),
    };
    dup.transform =
        world_to_local_transform(target_world_pos, target_world_rot, next_scale, parent_mat);
    if let Some(mut m) = dup.get_comp::<PixelMaterialComp>("material") {
        m.outline_group_id = (world.entity_count() as u16 + 15).min(60000);
        dup.set_comp("material", &m);
    }
    let spawned_name = dup.name.clone();
    commands_out.push((EngineCommand::SpawnEntity { blueprint: dup }, None));

    Some(tf(
        "level_tools.status_stamped_entity",
        &[
            ("name", &spawned_name),
            ("x", &format!("{:.2}", hit.pos.x)),
            ("y", &format!("{:.2}", hit.pos.y)),
            ("z", &format!("{:.2}", hit.pos.z)),
        ],
    ) /* Stamped '{name}' at ({x}, {y}, {z}) */)
}

/// Estimate reasonable bottom-to-origin clearance for a freshly built `EntityBlueprint`
/// (before it has been spawned into ECS).
pub fn estimate_blueprint_bottom_clearance(bp: &EntityBlueprint) -> f32 {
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
#[allow(clippy::too_many_arguments)]
pub fn spawn_actor_template_at_hit(
    world: &GameWorld,
    template: &ActorTemplate,
    selected_entity: Option<EntityId>,
    hit: SurfaceHit,
    state: &mut LevelToolsState,
    grid_snap: Option<f32>,
    apply_random: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> String {
    let entity_count = world.entity_count();
    let mut bp = (template.build)(entity_count, selected_entity);
    let base_clearance = estimate_blueprint_bottom_clearance(&bp);

    let mut scale_mul = 1.0f32;
    let mut yaw_deg = bp.transform.rot_deg[1];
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
        (bp.transform.scale[0] * scale_mul).clamp(0.02, 100.0),
        (bp.transform.scale[1] * scale_mul).clamp(0.02, 100.0),
        (bp.transform.scale[2] * scale_mul).clamp(0.02, 100.0),
    ];
    let clearance = base_clearance * scale_mul;

    let mut target_surface = hit.pos;
    if let Some(step) = grid_snap {
        target_surface.x = snap_val(target_surface.x, step);
        target_surface.z = snap_val(target_surface.z, step);
    }

    let n = hit.normal.normalize_or_zero();
    let up_axis = if state.align_normal && n.is_finite() && n.length_squared() > 0.25 {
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

    // Spawned template placed at a world hit has no parent offset drift
    bp.parent = None;
    bp.transform.pos = target_pos.to_array();
    bp.transform.rot_deg = rot_deg_from_quat(target_rot);
    bp.transform.scale = next_scale;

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

/// Drop `entity_id` straight down onto the nearest surface beneath it (`End` key).
pub fn drop_entity_to_floor(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_id: EntityId,
    state: &LevelToolsState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (_, global, _) = entity_transforms(world, entity_id)?;
    let world_origin = global.transform_point3(Vec3::ZERO);
    let default_res = world.meta.default_res.clamp(0.035, 0.45);
    let (ray_x, ray_z, start_y, low_y) =
        if let Some((bmin, bmax)) =
            compute_entity_subtree_world_aabb(world, assets, entity_id, default_res)
        {
            (
                (bmin.x + bmax.x) * 0.5,
                (bmin.z + bmax.z) * 0.5,
                bmax.y + 0.08,
                bmin.y,
            )
        } else {
            (
                world_origin.x,
                world_origin.z,
                world_origin.y + 0.5,
                world_origin.y,
            )
        };

    let excluded: HashSet<EntityId> = collect_entity_subtree_ids(world, entity_id);

    // 1. Cast downward from top of entity AABB (skipping self & descendants)
    let down = raycast_world_with_assets_excluding(
        world,
        assets,
        Vec3::new(ray_x, start_y, ray_z),
        Vec3::NEG_Y,
        300.0,
        &excluded,
    );
    let hit = if down.hit {
        let n = Vec3::from(down.normal).normalize_or_zero();
        SurfaceHit {
            pos: Vec3::new(world_origin.x, down.position[1], world_origin.z),
            normal: if n.is_finite() && n.length_squared() > 0.25 {
                n
            } else {
                Vec3::Y
            },
            distance: down.distance,
            hit_entity: down.entity_id,
            is_ground_fallback: false,
        }
    } else {
        // 2. If entity was buried below terrain, cast down from high above to lift it onto surface
        let high = raycast_world_with_assets_excluding(
            world,
            assets,
            Vec3::new(ray_x, low_y + 60.0, ray_z),
            Vec3::NEG_Y,
            120.0,
            &excluded,
        );
        if high.hit {
            let n = Vec3::from(high.normal).normalize_or_zero();
            SurfaceHit {
                pos: Vec3::new(world_origin.x, high.position[1], world_origin.z),
                normal: if n.is_finite() && n.length_squared() > 0.25 {
                    n
                } else {
                    Vec3::Y
                },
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
        world,
        assets,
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
    let name = entity_display_name(world, entity_id);
    Some(tf(
        "level_tools.status_snapped_ground",
        &[("name", &name), ("y", &format!("{:.2}", hit.pos.y))],
    ) /* Snapped '{name}' to surface (Y = {y}) */)
}

/// Rotate `entity_id` around local Yaw by `delta_deg` degrees.
pub fn rotate_entity_yaw(
    world: &GameWorld,
    entity_id: EntityId,
    delta_deg: f32,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, _, _) = entity_transforms(world, entity_id)?;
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
    let name = entity_display_name(world, entity_id);
    Some(tf(
        "level_tools.status_rotated_yaw",
        &[
            ("name", &name),
            ("deg", &format!("{delta_deg:+.0}")),
            ("yaw", &format!("{:.0}", tf_local.rot_deg[1])),
        ],
    ) /* Rotated '{name}' by {deg}° (Yaw {yaw}°) */)
}

/// Scale `entity_id` uniformly by `factor`, optionally keeping its world AABB bottom pinned in place
/// (correctly transforming the world-space vertical anchor offset back through any parent matrix).
pub fn scale_entity_factor(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_id: EntityId,
    factor: f32,
    keep_bottom: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, global, parent_mat) = entity_transforms(world, entity_id)?;
    let world_origin = global.transform_point3(Vec3::ZERO);
    let clearance = if keep_bottom {
        entity_bottom_clearance(world, assets, entity_id, world_origin)
    } else {
        0.0
    };
    let old_sy = tf_local.scale[1].max(1e-4);
    for axis in 0..3 {
        tf_local.scale[axis] = (tf_local.scale[axis] * factor).clamp(0.02, 100.0);
    }
    let actual_ratio = tf_local.scale[1] / old_sy;
    if keep_bottom && clearance.abs() > 1e-4 {
        let world_delta = Vec3::Y * (clearance * (actual_ratio - 1.0));
        tf_local.pos =
            apply_world_pos_offset_to_local(tf_local.pos, world_origin, world_delta, parent_mat);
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
    let name = entity_display_name(world, entity_id);
    Some(tf(
        "level_tools.status_scaled",
        &[("name", &name), ("s", &format!("{:.2}", tf_local.scale[0]))],
    ) /* Scaled '{name}' (scale = {s}) */)
}

/// Reset Pitch & Roll to `0°` (keeping Yaw), or full Rotation `(0, 0, 0)` when `reset_yaw` is true.
pub fn level_entity_rotation(
    world: &GameWorld,
    entity_id: EntityId,
    reset_yaw: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, _, _) = entity_transforms(world, entity_id)?;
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
    let name = entity_display_name(world, entity_id);
    if reset_yaw {
        Some(tf("level_tools.status_reset_rot", &[("name", &name)]) /* Reset rotation on '{name}' */)
    } else {
        Some(tf("level_tools.status_leveled", &[("name", &name)]) /* Leveled '{name}' upright (Pitch/Roll = 0°) */)
    }
}

/// Reset local scale to `(1.0, 1.0, 1.0)` (keeping world bottom pinned when `keep_bottom` is true).
pub fn reset_entity_scale(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_id: EntityId,
    keep_bottom: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, global, parent_mat) = entity_transforms(world, entity_id)?;
    let world_origin = global.transform_point3(Vec3::ZERO);
    let clearance = if keep_bottom {
        entity_bottom_clearance(world, assets, entity_id, world_origin)
    } else {
        0.0
    };
    let old_sy = tf_local.scale[1].max(1e-4);
    tf_local.scale = [1.0, 1.0, 1.0];
    if keep_bottom && clearance.abs() > 1e-4 {
        let world_delta = Vec3::Y * (clearance * ((1.0 / old_sy) - 1.0));
        tf_local.pos =
            apply_world_pos_offset_to_local(tf_local.pos, world_origin, world_delta, parent_mat);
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
    let name = entity_display_name(world, entity_id);
    Some(tf("level_tools.status_reset_scale", &[("name", &name)]) /* Reset scale on '{name}' to 1.0 */)
}

/// Snap entity's current local position to the nearest `grid_step` increment.
pub fn snap_entity_to_grid(
    world: &GameWorld,
    entity_id: EntityId,
    grid_step: f32,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, _, _) = entity_transforms(world, entity_id)?;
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
    let name = entity_display_name(world, entity_id);
    Some(tf(
        "level_tools.status_snapped_grid",
        &[("name", &name), ("step", &format!("{grid_step:.2}"))],
    ) /* Snapped '{name}' to {step}m grid */)
}

/// Apply natural organic variation (random Yaw + uniform scale jitter + optional slight tilt) to `entity_id`.
pub fn randomize_entity_variation(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_id: EntityId,
    state: &mut LevelToolsState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    let (mut tf_local, global, parent_mat) = entity_transforms(world, entity_id)?;
    let world_origin = global.transform_point3(Vec3::ZERO);
    let clearance = if state.keep_bottom_on_scale {
        entity_bottom_clearance(world, assets, entity_id, world_origin)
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
            let world_delta = Vec3::Y * (clearance * (ratio - 1.0));
            tf_local.pos = apply_world_pos_offset_to_local(
                tf_local.pos,
                world_origin,
                world_delta,
                parent_mat,
            );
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
    let name = entity_display_name(world, entity_id);
    Some(tf(
        "level_tools.status_randomized",
        &[
            ("name", &name),
            ("yaw", &format!("{:.0}", tf_local.rot_deg[1])),
            ("s", &format!("{:.2}", tf_local.scale[0])),
        ],
    ) /* Randomized '{name}' (Yaw {yaw}°, scale {s}) */)
}

pub fn entity_display_name(world: &GameWorld, entity_id: EntityId) -> String {
    world
        .hecs_entity(entity_id)
        .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
        .unwrap_or_else(|| format!("Entity_{}", entity_id.0))
}
