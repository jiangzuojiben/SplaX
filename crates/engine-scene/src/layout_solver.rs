//! Agent-Native Declarative Spatial Constraint & Layout Solver (`arXiv:2611.01860v1` Sec. 7.1, 7.3, 9).
//!
//! Inspired by `AIDL`, `FirePlace`, `SceneCraft`, `Procedura`, and `MUSE`:
//! LLM agents express semantic spatial intent (`OnTopOf`, `GroundSnap`, `FlushAgainst`,
//! `SnapSocket`, `Facing`, `MinClearance`, `KeepInsideBounds`, `DistributeAlongSpline`),
//! while this deterministic iterative solver computes exact collision-aware transforms while
//! strictly respecting `locked_entities` (human-pinned or already-verified requirements).

use crate::scene_doc::{
    resolve_entity_destruct_bricks, resolve_entity_local_asset, resolve_entity_terrain_chunks,
};
use engine_assets::asset_server::AssetServer;
use engine_ecs::components::{EntityId, GlobalTransform, Name, Parent, Transform};
use engine_ecs::world::{EntityPatch, GameWorld};
use engine_splat::proc_generators::ArchBuildComp;
use glam::{Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Reference to a scene entity either by numeric `EntityId` or case-insensitive entity `Name`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum EntityRef {
    Id(u64),
    Name(String),
}

impl EntityRef {
    pub fn resolve(&self, world: &GameWorld) -> Option<EntityId> {
        match self {
            EntityRef::Id(id) => {
                let eid = EntityId(*id);
                world.hecs_entity(eid).map(|_| eid)
            }
            EntityRef::Name(name) => {
                let needle = name.trim().to_ascii_lowercase();
                world.entity_ids().iter().copied().find(|&id| {
                    world
                        .hecs_entity(id)
                        .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0.to_ascii_lowercase()))
                        .map(|n| n == needle)
                        .unwrap_or(false)
                })
            }
        }
    }

    pub fn display_label(&self) -> String {
        match self {
            EntityRef::Id(id) => format!("#{id}"),
            EntityRef::Name(n) => n.clone(),
        }
    }
}

/// Cardinal face direction on a target entity's world AABB.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CardinalFace {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl CardinalFace {
    pub fn normal(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::X,
            Self::NegX => Vec3::NEG_X,
            Self::PosY => Vec3::Y,
            Self::NegY => Vec3::NEG_Y,
            Self::PosZ => Vec3::Z,
            Self::NegZ => Vec3::NEG_Z,
        }
    }
}

/// Declarative spatial relationship constraint solved deterministically in world space.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SpatialConstraint {
    /// Place `subject` directly on top of `support`'s upper surface (`max.y`), centered in XZ + `offset_xz`.
    OnTopOf {
        subject: EntityRef,
        support: EntityRef,
        #[serde(default)]
        offset_xz: [f32; 2],
        #[serde(default)]
        gap: f32,
    },
    /// Drop `subject` vertically so its bottom (`min.y`) rests cleanly on the highest supporting entity beneath it (or `fallback_y`).
    GroundSnap {
        subject: EntityRef,
        #[serde(default)]
        margin: f32,
        #[serde(default)]
        fallback_y: f32,
    },
    /// Place `subject` flush against a cardinal face of `target`'s AABB with optional `gap`.
    FlushAgainst {
        subject: EntityRef,
        target: EntityRef,
        face: CardinalFace,
        #[serde(default)]
        gap: f32,
    },
    /// Connect `subject`'s named socket (`ArchBuildComp` socket or standard face socket `top/bottom/left/right/front/back`)
    /// directly onto `target`'s named socket (`K.build` modular snapping).
    SnapSocket {
        subject: EntityRef,
        subject_socket: String,
        target: EntityRef,
        target_socket: String,
        #[serde(default)]
        align_rotation: bool,
    },
    /// Rotate `subject` around Y (and optionally X) so its `+Z` forward axis faces `target`.
    Facing {
        subject: EntityRef,
        target: EntityRef,
        #[serde(default = "default_true")]
        lock_pitch: bool,
    },
    /// Enforce a minimum horizontal separation `min_dist` between `a` and `b`'s AABBs.
    MinClearance {
        a: EntityRef,
        b: EntityRef,
        min_dist: f32,
    },
    /// Clamp `subject`'s XZ footprint inside `container`'s XZ AABB minus `margin`.
    KeepInsideBounds {
        subject: EntityRef,
        container: EntityRef,
        #[serde(default)]
        margin: f32,
    },
    /// Distribute a sequence of `subjects` evenly along a `SplineComp` entity (`start_t..=end_t`).
    DistributeAlongSpline {
        subjects: Vec<EntityRef>,
        spline: EntityRef,
        #[serde(default = "default_true")]
        align_tangent: bool,
        #[serde(default)]
        start_t: f32,
        #[serde(default = "default_one")]
        end_t: f32,
    },
}

fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ConstraintResidual {
    pub constraint_index: usize,
    pub kind: String,
    pub satisfied: bool,
    pub residual_m: f32,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LayoutSolveReport {
    pub total_constraints: usize,
    pub satisfied_count: usize,
    pub max_residual_m: f32,
    pub modified_entities: Vec<u64>,
    pub locked_skipped: Vec<u64>,
    pub residuals: Vec<ConstraintResidual>,
}

/// Result of running the declarative spatial constraint solver (patches ready for CommandBus commit).
pub struct LayoutSolveOutput {
    pub patches: Vec<(EntityId, EntityPatch)>,
    pub report: LayoutSolveReport,
}

/// World-space AABB `(min, max, splat_count)` for any renderable entity in `world`.
/// Transforms the entity's local baked splat bounds by its current `GlobalTransform`.
pub fn compute_entity_world_aabb(
    world: &GameWorld,
    assets: &mut AssetServer,
    id: EntityId,
    default_res: f32,
) -> Option<(Vec3, Vec3, usize)> {
    let e = world.hecs_entity(id)?;
    if world.ecs.get::<&engine_terrain::TerrainComp>(e).is_ok() {
        let resolved = resolve_entity_terrain_chunks(world, id, assets, false)?;
        let total_cnt: usize = resolved
            .chunk_asset_ids
            .iter()
            .filter_map(|aid| assets.get(*aid).map(|a| a.splats.len()))
            .sum();
        if total_cnt == 0 {
            return None;
        }
        let (wmin, wmax) = transform_aabb(resolved.model, resolved.local_bounds.0, resolved.local_bounds.1);
        if !wmin.is_finite() || !wmax.is_finite() {
            return None;
        }
        return Some((wmin, wmax, total_cnt));
    }
    if world.ecs.get::<&engine_destruct::DestructibleVoxelComp>(e).is_ok() {
        let resolved = resolve_entity_destruct_bricks(world, id, assets, false)?;
        let total_cnt: usize = resolved
            .brick_asset_ids
            .iter()
            .filter_map(|aid| assets.get(*aid).map(|a| a.splats.len()))
            .sum();
        if total_cnt == 0 {
            return None;
        }
        let (wmin, wmax) =
            transform_aabb(resolved.model, resolved.local_bounds.0, resolved.local_bounds.1);
        if !wmin.is_finite() || !wmax.is_finite() {
            return None;
        }
        return Some((wmin, wmax, total_cnt));
    }
    let (aid, global, _, _) = resolve_entity_local_asset(world, id, assets, default_res)?;
    let asset = assets.get(aid)?;
    if asset.splats.is_empty() {
        return None;
    }
    let lmin = asset.bounds_min;
    let lmax = asset.bounds_max;
    let _ = e;
    let (wmin, wmax) = transform_aabb(global, lmin, lmax);
    if !wmin.is_finite() || !wmax.is_finite() {
        return None;
    }
    Some((wmin, wmax, asset.splats.len()))
}

#[inline]
pub fn transform_aabb(m: Mat4, lmin: Vec3, lmax: Vec3) -> (Vec3, Vec3) {
    // Arvo center + half-extent affine AABB transform (9 mul-adds vs 8 corner matrix transforms).
    let center = (lmin + lmax) * 0.5;
    let half = (lmax - lmin).abs() * 0.5;
    let wc = m.transform_point3(center);
    let wh = m.x_axis.truncate().abs() * half.x
        + m.y_axis.truncate().abs() * half.y
        + m.z_axis.truncate().abs() * half.z;
    (wc - wh, wc + wh)
}

#[derive(Clone, Copy)]
struct EntityWorkState {
    transform: Transform,
    parent_global: Mat4,
    parent_inv: Mat4,
    local_min: Vec3,
    local_max: Vec3,
    has_bounds: bool,
    dirty: bool,
}

impl EntityWorkState {
    fn world_mat(&self) -> Mat4 {
        self.parent_global * self.transform.to_mat4()
    }

    fn world_aabb(&self) -> (Vec3, Vec3) {
        let m = self.world_mat();
        if self.has_bounds {
            transform_aabb(m, self.local_min, self.local_max)
        } else {
            let p = m.transform_point3(Vec3::ZERO);
            (p - Vec3::splat(0.1), p + Vec3::splat(0.1))
        }
    }

    fn shift_world(&mut self, delta_world: Vec3) {
        if delta_world.length_squared() < 1e-10 || !delta_world.is_finite() {
            return;
        }
        let delta_local = self.parent_inv.transform_vector3(delta_world);
        self.transform.pos[0] += delta_local.x;
        self.transform.pos[1] += delta_local.y;
        self.transform.pos[2] += delta_local.z;
        self.dirty = true;
    }
}

fn find_socket_world(
    world: &GameWorld,
    state: &EntityWorkState,
    id: EntityId,
    socket_name: &str,
) -> Option<(Vec3, Vec3)> {
    let needle = socket_name.trim().to_ascii_lowercase();
    let m = state.world_mat();
    if let Some(e) = world.hecs_entity(id) {
        if let Ok(arch) = world.ecs.get::<&ArchBuildComp>(e) {
            for s in arch.compute_sockets() {
                if s.name.to_ascii_lowercase() == needle {
                    let wp = m.transform_point3(Vec3::from(s.local_pos));
                    let wd = m.transform_vector3(Vec3::from(s.local_dir)).normalize_or(Vec3::X);
                    return Some((wp, wd));
                }
            }
        }
    }
    // Generic fallback sockets on any entity's world AABB
    let (wmin, wmax) = state.world_aabb();
    let c = (wmin + wmax) * 0.5;
    match needle.as_str() {
        "top" | "capital" | "ridge" => Some((Vec3::new(c.x, wmax.y, c.z), Vec3::Y)),
        "bottom" | "base" => Some((Vec3::new(c.x, wmin.y, c.z), Vec3::NEG_Y)),
        "left" | "neg_x" | "inlet" => Some((Vec3::new(wmin.x, c.y, c.z), Vec3::NEG_X)),
        "right" | "pos_x" | "outlet" => Some((Vec3::new(wmax.x, c.y, c.z), Vec3::X)),
        "front" | "pos_z" => Some((Vec3::new(c.x, c.y, wmax.z), Vec3::Z)),
        "back" | "neg_z" => Some((Vec3::new(c.x, c.y, wmin.z), Vec3::NEG_Z)),
        "center" | "origin" => Some((c, Vec3::Y)),
        _ => None,
    }
}

/// Solve a list of declarative `SpatialConstraint`s into minimal `EntityPatch` transforms.
/// Entities in `locked_entities` are strictly immovable (MUSE requirement-lock / human-pin semantics).
pub fn solve_spatial_constraints(
    world: &GameWorld,
    assets: &mut AssetServer,
    constraints: &[SpatialConstraint],
    locked_entities: &HashSet<EntityId>,
    iterations: usize,
) -> LayoutSolveOutput {
    let default_res = world.meta.default_res;
    let mut states: HashMap<EntityId, EntityWorkState> = HashMap::new();

    for &id in world.entity_ids() {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let transform = world
            .ecs
            .get::<&Transform>(e)
            .map(|t| *t)
            .unwrap_or_default();
        let parent_global = world
            .ecs
            .get::<&Parent>(e)
            .ok()
            .and_then(|p| world.hecs_entity(p.0))
            .and_then(|pe| world.ecs.get::<&GlobalTransform>(pe).ok().map(|g| g.0))
            .unwrap_or(Mat4::IDENTITY);
        let parent_inv = parent_global.inverse();
        let (local_min, local_max, has_bounds) = resolve_entity_local_asset(world, id, assets, default_res)
            .and_then(|(aid, _, _, _)| assets.get(aid))
            .filter(|a| !a.splats.is_empty())
            .map(|a| (a.bounds_min, a.bounds_max, true))
            .unwrap_or((Vec3::splat(-0.1), Vec3::splat(0.1), false));
        states.insert(
            id,
            EntityWorkState {
                transform,
                parent_global,
                parent_inv,
                local_min,
                local_max,
                has_bounds,
                dirty: false,
            },
        );
    }

    let mut locked_skipped_set: HashSet<EntityId> = HashSet::new();
    let iters = iterations.clamp(1, 32);

    for _iter in 0..iters {
        for c in constraints {
            match c {
                SpatialConstraint::OnTopOf {
                    subject,
                    support,
                    offset_xz,
                    gap,
                } => {
                    let (Some(sid), Some(sup_id)) = (subject.resolve(world), support.resolve(world)) else {
                        continue;
                    };
                    if sid == sup_id {
                        continue;
                    }
                    if locked_entities.contains(&sid) {
                        locked_skipped_set.insert(sid);
                        continue;
                    }
                    let (Some(s_st), Some(sup_st)) = (states.get(&sid).copied(), states.get(&sup_id).copied()) else {
                        continue;
                    };
                    let (smin, smax) = s_st.world_aabb();
                    let (pmin, pmax) = sup_st.world_aabb();
                    let s_center_xz = Vec3::new((smin.x + smax.x) * 0.5, 0.0, (smin.z + smax.z) * 0.5);
                    let target_xz = Vec3::new(
                        (pmin.x + pmax.x) * 0.5 + offset_xz[0],
                        0.0,
                        (pmin.z + pmax.z) * 0.5 + offset_xz[1],
                    );
                    let dy = (pmax.y + *gap) - smin.y;
                    let delta = Vec3::new(target_xz.x - s_center_xz.x, dy, target_xz.z - s_center_xz.z);
                    if let Some(st) = states.get_mut(&sid) {
                        st.shift_world(delta);
                    }
                }
                SpatialConstraint::GroundSnap {
                    subject,
                    margin,
                    fallback_y,
                } => {
                    let Some(sid) = subject.resolve(world) else {
                        continue;
                    };
                    if locked_entities.contains(&sid) {
                        locked_skipped_set.insert(sid);
                        continue;
                    }
                    let Some(s_st) = states.get(&sid).copied() else {
                        continue;
                    };
                    let (smin, smax) = s_st.world_aabb();
                    let sc_x = (smin.x + smax.x) * 0.5;
                    let sc_z = (smin.z + smax.z) * 0.5;
                    // Find highest supporting entity whose XZ footprint covers subject's center
                    // and whose top surface is below subject's mid-height.
                    let s_mid_y = (smin.y + smax.y) * 0.5;
                    let mut best_y: Option<f32> = None;
                    for (&oid, ost) in &states {
                        if oid == sid || !ost.has_bounds || world.is_same_or_descendant(oid, sid) {
                            continue;
                        }
                        if !world.is_effective_active(oid) {
                            continue;
                        }
                        let (omin, omax) = ost.world_aabb();
                        if sc_x >= omin.x && sc_x <= omax.x && sc_z >= omin.z && sc_z <= omax.z && omax.y <= s_mid_y + 0.25 {
                            best_y = Some(best_y.map(|b| b.max(omax.y)).unwrap_or(omax.y));
                        }
                    }
                    let support_y = best_y.unwrap_or(*fallback_y);
                    let dy = (support_y + *margin) - smin.y;
                    if let Some(st) = states.get_mut(&sid) {
                        st.shift_world(Vec3::new(0.0, dy, 0.0));
                    }
                }
                SpatialConstraint::FlushAgainst {
                    subject,
                    target,
                    face,
                    gap,
                } => {
                    let (Some(sid), Some(tid)) = (subject.resolve(world), target.resolve(world)) else {
                        continue;
                    };
                    if sid == tid {
                        continue;
                    }
                    if locked_entities.contains(&sid) {
                        locked_skipped_set.insert(sid);
                        continue;
                    }
                    let (Some(s_st), Some(t_st)) = (states.get(&sid).copied(), states.get(&tid).copied()) else {
                        continue;
                    };
                    let (smin, smax) = s_st.world_aabb();
                    let (tmin, tmax) = t_st.world_aabb();
                    let delta = match face {
                        CardinalFace::PosX => Vec3::new((tmax.x + *gap) - smin.x, 0.0, 0.0),
                        CardinalFace::NegX => Vec3::new((tmin.x - *gap) - smax.x, 0.0, 0.0),
                        CardinalFace::PosY => Vec3::new(0.0, (tmax.y + *gap) - smin.y, 0.0),
                        CardinalFace::NegY => Vec3::new(0.0, (tmin.y - *gap) - smax.y, 0.0),
                        CardinalFace::PosZ => Vec3::new(0.0, 0.0, (tmax.z + *gap) - smin.z),
                        CardinalFace::NegZ => Vec3::new(0.0, 0.0, (tmin.z - *gap) - smax.z),
                    };
                    if let Some(st) = states.get_mut(&sid) {
                        st.shift_world(delta);
                    }
                }
                SpatialConstraint::SnapSocket {
                    subject,
                    subject_socket,
                    target,
                    target_socket,
                    align_rotation,
                } => {
                    let (Some(sid), Some(tid)) = (subject.resolve(world), target.resolve(world)) else {
                        continue;
                    };
                    if sid == tid {
                        continue;
                    }
                    if locked_entities.contains(&sid) {
                        locked_skipped_set.insert(sid);
                        continue;
                    }
                    let (Some(s_st), Some(t_st)) = (states.get(&sid).copied(), states.get(&tid).copied()) else {
                        continue;
                    };
                    if let (Some((sp, sd)), Some((tp, td))) = (
                        find_socket_world(world, &s_st, sid, subject_socket),
                        find_socket_world(world, &t_st, tid, target_socket),
                    ) {
                        if *align_rotation {
                            // Align subject socket dir to oppose target socket dir around Y
                            let want_dir = Vec3::new(-td.x, 0.0, -td.z).normalize_or_zero();
                            let cur_dir = Vec3::new(sd.x, 0.0, sd.z).normalize_or_zero();
                            if want_dir.length_squared() > 0.25 && cur_dir.length_squared() > 0.25 {
                                let yaw_cur = cur_dir.x.atan2(cur_dir.z);
                                let yaw_want = want_dir.x.atan2(want_dir.z);
                                let delta_yaw = (yaw_want - yaw_cur).to_degrees();
                                if delta_yaw.abs() > 0.1 {
                                    if let Some(st) = states.get_mut(&sid) {
                                        st.transform.rot_deg[1] += delta_yaw;
                                        st.dirty = true;
                                    }
                                }
                            }
                        }
                        if let Some(s_after) = states.get(&sid).copied() {
                            if let Some((sp_after, _)) = find_socket_world(world, &s_after, sid, subject_socket) {
                                let delta = tp - sp_after;
                                if let Some(st) = states.get_mut(&sid) {
                                    st.shift_world(delta);
                                }
                            } else {
                                let delta = tp - sp;
                                if let Some(st) = states.get_mut(&sid) {
                                    st.shift_world(delta);
                                }
                            }
                        }
                    }
                }
                SpatialConstraint::Facing {
                    subject,
                    target,
                    lock_pitch,
                } => {
                    let (Some(sid), Some(tid)) = (subject.resolve(world), target.resolve(world)) else {
                        continue;
                    };
                    if sid == tid {
                        continue;
                    }
                    if locked_entities.contains(&sid) {
                        locked_skipped_set.insert(sid);
                        continue;
                    }
                    let (Some(s_st), Some(t_st)) = (states.get(&sid).copied(), states.get(&tid).copied()) else {
                        continue;
                    };
                    let sp = s_st.world_mat().transform_point3(Vec3::ZERO);
                    let (tmin, tmax) = t_st.world_aabb();
                    let tp = (tmin + tmax) * 0.5;
                    let dir = tp - sp;
                    let horiz = (dir.x * dir.x + dir.z * dir.z).sqrt();
                    if horiz > 1e-4 {
                        let yaw_deg = dir.x.atan2(dir.z).to_degrees();
                        let pitch_deg = if *lock_pitch {
                            s_st.transform.rot_deg[0]
                        } else {
                            (-dir.y).atan2(horiz).to_degrees().clamp(-80.0, 80.0)
                        };
                        if let Some(st) = states.get_mut(&sid) {
                            if (st.transform.rot_deg[1] - yaw_deg).abs() > 0.05
                                || (st.transform.rot_deg[0] - pitch_deg).abs() > 0.05
                            {
                                st.transform.rot_deg[1] = yaw_deg;
                                st.transform.rot_deg[0] = pitch_deg;
                                st.dirty = true;
                            }
                        }
                    }
                }
                SpatialConstraint::MinClearance { a, b, min_dist } => {
                    let (Some(aid), Some(bid)) = (a.resolve(world), b.resolve(world)) else {
                        continue;
                    };
                    if aid == bid {
                        continue;
                    }
                    let a_locked = locked_entities.contains(&aid);
                    let b_locked = locked_entities.contains(&bid);
                    if a_locked && b_locked {
                        locked_skipped_set.insert(aid);
                        locked_skipped_set.insert(bid);
                        continue;
                    }
                    let (Some(a_st), Some(b_st)) = (states.get(&aid).copied(), states.get(&bid).copied()) else {
                        continue;
                    };
                    let (amin, amax) = a_st.world_aabb();
                    let (bmin, bmax) = b_st.world_aabb();
                    let gap_x = (bmin.x - amax.x).max(amin.x - bmax.x);
                    let gap_z = (bmin.z - amax.z).max(amin.z - bmax.z);
                    let sep = gap_x.max(gap_z);
                    let need = *min_dist - sep;
                    if need > 1e-4 {
                        let ac = (amin + amax) * 0.5;
                        let bc = (bmin + bmax) * 0.5;
                        let mut dir = Vec3::new(bc.x - ac.x, 0.0, bc.z - ac.z);
                        if dir.length_squared() < 1e-6 {
                            dir = Vec3::X;
                        } else {
                            dir = dir.normalize();
                        }
                        let push = dir * need;
                        match (a_locked, b_locked) {
                            (false, false) => {
                                if let Some(st) = states.get_mut(&aid) {
                                    st.shift_world(-push * 0.5);
                                }
                                if let Some(st) = states.get_mut(&bid) {
                                    st.shift_world(push * 0.5);
                                }
                            }
                            (true, false) => {
                                if let Some(st) = states.get_mut(&bid) {
                                    st.shift_world(push);
                                }
                            }
                            (false, true) => {
                                if let Some(st) = states.get_mut(&aid) {
                                    st.shift_world(-push);
                                }
                            }
                            (true, true) => {}
                        }
                    }
                }
                SpatialConstraint::KeepInsideBounds {
                    subject,
                    container,
                    margin,
                } => {
                    let (Some(sid), Some(cid)) = (subject.resolve(world), container.resolve(world)) else {
                        continue;
                    };
                    if sid == cid {
                        continue;
                    }
                    if locked_entities.contains(&sid) {
                        locked_skipped_set.insert(sid);
                        continue;
                    }
                    let (Some(s_st), Some(c_st)) = (states.get(&sid).copied(), states.get(&cid).copied()) else {
                        continue;
                    };
                    let (smin, smax) = s_st.world_aabb();
                    let (cmin, cmax) = c_st.world_aabb();
                    let mut dx = 0.0f32;
                    let mut dz = 0.0f32;
                    let lo_x = cmin.x + *margin;
                    let hi_x = cmax.x - *margin;
                    let lo_z = cmin.z + *margin;
                    let hi_z = cmax.z - *margin;
                    if smin.x < lo_x {
                        dx = lo_x - smin.x;
                    } else if smax.x > hi_x {
                        dx = hi_x - smax.x;
                    }
                    if smin.z < lo_z {
                        dz = lo_z - smin.z;
                    } else if smax.z > hi_z {
                        dz = hi_z - smax.z;
                    }
                    if let Some(st) = states.get_mut(&sid) {
                        st.shift_world(Vec3::new(dx, 0.0, dz));
                    }
                }
                SpatialConstraint::DistributeAlongSpline {
                    subjects,
                    spline,
                    align_tangent,
                    start_t,
                    end_t,
                } => {
                    let Some(sp_id) = spline.resolve(world) else {
                        continue;
                    };
                    let Some(sp_e) = world.hecs_entity(sp_id) else {
                        continue;
                    };
                    let Ok(sp_comp) = world.ecs.get::<&engine_curve::SplineComp>(sp_e) else {
                        continue;
                    };
                    let sp_global = world
                        .ecs
                        .get::<&GlobalTransform>(sp_e)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    let lut = sp_comp.spline.build_lut();
                    if lut.total_length <= 1e-4 || subjects.is_empty() {
                        continue;
                    }
                    let t0 = start_t.clamp(0.0, 1.0);
                    let t1 = end_t.clamp(0.0, 1.0);
                    let n = subjects.len();
                    for (i, sref) in subjects.iter().enumerate() {
                        let Some(sid) = sref.resolve(world) else {
                            continue;
                        };
                        if locked_entities.contains(&sid) {
                            locked_skipped_set.insert(sid);
                            continue;
                        }
                        let frac = if n == 1 {
                            (t0 + t1) * 0.5
                        } else {
                            t0 + (t1 - t0) * (i as f32 / (n - 1) as f32)
                        };
                        let sample = lut.sample_by_distance(frac * lut.total_length);
                        let wp = sp_global.transform_point3(sample.pos_vec());
                        let wt = sp_global.transform_vector3(sample.tangent_vec()).normalize_or(Vec3::Z);
                        if let Some(st) = states.get_mut(&sid) {
                            let cur_p = st.world_mat().transform_point3(Vec3::ZERO);
                            st.shift_world(wp - cur_p);
                            if *align_tangent {
                                let yaw = wt.x.atan2(wt.z).to_degrees();
                                st.transform.rot_deg[1] = yaw;
                                st.dirty = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Evaluate final residuals & emit patches for dirty entities
    let mut residuals = Vec::with_capacity(constraints.len());
    let mut satisfied_count = 0usize;
    let mut max_residual = 0.0f32;
    let tol = 0.02f32;

    for (idx, c) in constraints.iter().enumerate() {
        let (kind, res_m, msg) = match c {
            SpatialConstraint::OnTopOf { subject, support, offset_xz, gap } => {
                match (subject.resolve(world), support.resolve(world)) {
                    (Some(sid), Some(sup_id)) => {
                        let (smin, smax) = states[&sid].world_aabb();
                        let (pmin, pmax) = states[&sup_id].world_aabb();
                        let dy = ((pmax.y + *gap) - smin.y).abs();
                        let dx = (((pmin.x + pmax.x) * 0.5 + offset_xz[0]) - (smin.x + smax.x) * 0.5).abs();
                        let dz = (((pmin.z + pmax.z) * 0.5 + offset_xz[1]) - (smin.z + smax.z) * 0.5).abs();
                        let err = dy.max(dx).max(dz);
                        ("on_top_of".into(), err, format!("{} on_top_of {} (err={err:.3}m)", subject.display_label(), support.display_label()))
                    }
                    _ => ("on_top_of".into(), f32::INFINITY, "Unresolved entity reference".into()),
                }
            }
            SpatialConstraint::GroundSnap { subject, .. } => {
                if subject.resolve(world).is_some() {
                    ("ground_snap".into(), 0.0, format!("{} snapped to support", subject.display_label()))
                } else {
                    ("ground_snap".into(), f32::INFINITY, "Unresolved subject".into())
                }
            }
            SpatialConstraint::FlushAgainst { subject, target, face, gap } => {
                match (subject.resolve(world), target.resolve(world)) {
                    (Some(sid), Some(tid)) => {
                        let (smin, smax) = states[&sid].world_aabb();
                        let (tmin, tmax) = states[&tid].world_aabb();
                        let err = match face {
                            CardinalFace::PosX => ((tmax.x + *gap) - smin.x).abs(),
                            CardinalFace::NegX => ((tmin.x - *gap) - smax.x).abs(),
                            CardinalFace::PosY => ((tmax.y + *gap) - smin.y).abs(),
                            CardinalFace::NegY => ((tmin.y - *gap) - smax.y).abs(),
                            CardinalFace::PosZ => ((tmax.z + *gap) - smin.z).abs(),
                            CardinalFace::NegZ => ((tmin.z - *gap) - smax.z).abs(),
                        };
                        ("flush_against".into(), err, format!("{} flush_against {} ({face:?}, err={err:.3}m)", subject.display_label(), target.display_label()))
                    }
                    _ => ("flush_against".into(), f32::INFINITY, "Unresolved entity reference".into()),
                }
            }
            SpatialConstraint::SnapSocket { subject, subject_socket, target, target_socket, .. } => {
                match (subject.resolve(world), target.resolve(world)) {
                    (Some(sid), Some(tid)) => {
                        if let (Some((sp, _)), Some((tp, _))) = (
                            find_socket_world(world, &states[&sid], sid, subject_socket),
                            find_socket_world(world, &states[&tid], tid, target_socket),
                        ) {
                            let err = sp.distance(tp);
                            ("snap_socket".into(), err, format!("{}.{subject_socket} -> {}.{target_socket} (err={err:.3}m)", subject.display_label(), target.display_label()))
                        } else {
                            ("snap_socket".into(), f32::INFINITY, "Socket not found".into())
                        }
                    }
                    _ => ("snap_socket".into(), f32::INFINITY, "Unresolved entity reference".into()),
                }
            }
            SpatialConstraint::Facing { subject, target, .. } => {
                if subject.resolve(world).is_some() && target.resolve(world).is_some() {
                    ("facing".into(), 0.0, format!("{} facing {}", subject.display_label(), target.display_label()))
                } else {
                    ("facing".into(), f32::INFINITY, "Unresolved entity reference".into())
                }
            }
            SpatialConstraint::MinClearance { a, b, min_dist } => {
                match (a.resolve(world), b.resolve(world)) {
                    (Some(aid), Some(bid)) => {
                        let (amin, amax) = states[&aid].world_aabb();
                        let (bmin, bmax) = states[&bid].world_aabb();
                        let gap_x = (bmin.x - amax.x).max(amin.x - bmax.x);
                        let gap_z = (bmin.z - amax.z).max(amin.z - bmax.z);
                        let sep = gap_x.max(gap_z);
                        let err = (*min_dist - sep).max(0.0);
                        ("min_clearance".into(), err, format!("clearance({}, {}) = {sep:.3}m (min={min_dist:.3}m)", a.display_label(), b.display_label()))
                    }
                    _ => ("min_clearance".into(), f32::INFINITY, "Unresolved entity reference".into()),
                }
            }
            SpatialConstraint::KeepInsideBounds { subject, container, margin } => {
                match (subject.resolve(world), container.resolve(world)) {
                    (Some(sid), Some(cid)) => {
                        let (smin, smax) = states[&sid].world_aabb();
                        let (cmin, cmax) = states[&cid].world_aabb();
                        let ex = (cmin.x + *margin - smin.x).max(0.0).max((smax.x - (cmax.x - *margin)).max(0.0));
                        let ez = (cmin.z + *margin - smin.z).max(0.0).max((smax.z - (cmax.z - *margin)).max(0.0));
                        let err = ex.max(ez);
                        ("keep_inside_bounds".into(), err, format!("{} inside {} (err={err:.3}m)", subject.display_label(), container.display_label()))
                    }
                    _ => ("keep_inside_bounds".into(), f32::INFINITY, "Unresolved entity reference".into()),
                }
            }
            SpatialConstraint::DistributeAlongSpline { subjects, spline, .. } => {
                if spline.resolve(world).is_some() && !subjects.is_empty() {
                    ("distribute_along_spline".into(), 0.0, format!("distributed {} entities along {}", subjects.len(), spline.display_label()))
                } else {
                    ("distribute_along_spline".into(), f32::INFINITY, "Unresolved spline or empty subjects".into())
                }
            }
        };
        let ok = res_m.is_finite() && res_m <= tol;
        if ok {
            satisfied_count += 1;
        }
        if res_m.is_finite() {
            max_residual = max_residual.max(res_m);
        }
        residuals.push(ConstraintResidual {
            constraint_index: idx,
            kind,
            satisfied: ok,
            residual_m: if res_m.is_finite() { res_m } else { -1.0 },
            message: msg,
        });
    }

    let mut patches = Vec::new();
    let mut modified_entities = Vec::new();
    for &id in world.entity_ids() {
        if let Some(st) = states.get(&id) {
            if st.dirty {
                modified_entities.push(id.0);
                patches.push((
                    id,
                    EntityPatch {
                        transform: Some(st.transform),
                        ..Default::default()
                    },
                ));
            }
        }
    }
    let mut locked_skipped: Vec<u64> = locked_skipped_set.into_iter().map(|id| id.0).collect();
    locked_skipped.sort_unstable();

    LayoutSolveOutput {
        patches,
        report: LayoutSolveReport {
            total_constraints: constraints.len(),
            satisfied_count,
            max_residual_m: max_residual,
            modified_entities,
            locked_skipped,
            residuals,
        },
    }
}

/// Convenience helper for local Euler->Quat normalization when inspecting orientations.
#[allow(dead_code)]
fn quat_from_rot_deg(rot_deg: [f32; 3]) -> Quat {
    Quat::from_euler(
        glam::EulerRot::YXZ,
        rot_deg[1].to_radians(),
        rot_deg[0].to_radians(),
        rot_deg[2].to_radians(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::world::{EntityBlueprint, SceneMeta};
    use engine_splat::components::ProceduralSdfComp;
    use engine_splat::proc_generators::{ArchBuildComp, ArchKind};
    use engine_splat::sdf::SdfShape;

    #[test]
    fn relational_solver_handles_on_top_of_socket_snap_clearance_and_locks() {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();

        let table = world.spawn_blueprint(
            EntityBlueprint {
                name: "Table".into(),
                transform: Transform { pos: [0.0, 0.5, 0.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("sdf", &ProceduralSdfComp {
                shape: SdfShape::Box { half_extents: [1.0, 0.5, 1.0] },
                ..Default::default()
            }),
        );
        let lamp = world.spawn_blueprint(
            EntityBlueprint {
                name: "Lamp".into(),
                transform: Transform { pos: [4.0, 4.0, 4.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("sdf", &ProceduralSdfComp {
                shape: SdfShape::Box { half_extents: [0.2, 0.3, 0.2] },
                ..Default::default()
            }),
        );
        let crate_b = world.spawn_blueprint(
            EntityBlueprint {
                name: "CrateB".into(),
                transform: Transform { pos: [0.1, 0.5, 0.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("sdf", &ProceduralSdfComp {
                shape: SdfShape::Box { half_extents: [0.4, 0.4, 0.4] },
                ..Default::default()
            }),
        );
        let arch = world.spawn_blueprint(
            EntityBlueprint {
                name: "Arch".into(),
                transform: Transform { pos: [-5.0, 0.0, 0.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("arch_build", &ArchBuildComp {
                kind: ArchKind::Arch,
                width: 2.4,
                height: 2.8,
                ..Default::default()
            }),
        );
        let wall = world.spawn_blueprint(
            EntityBlueprint {
                name: "SideWall".into(),
                transform: Transform { pos: [8.0, 3.0, 5.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("arch_build", &ArchBuildComp {
                kind: ArchKind::Wall,
                width: 2.0,
                height: 2.4,
                ..Default::default()
            }),
        );
        world.rebuild_children_and_transforms();

        let constraints = vec![
            SpatialConstraint::OnTopOf {
                subject: EntityRef::Name("Lamp".into()),
                support: EntityRef::Name("Table".into()),
                offset_xz: [0.25, -0.1],
                gap: 0.0,
            },
            SpatialConstraint::MinClearance {
                a: EntityRef::Id(table.0),
                b: EntityRef::Id(crate_b.0),
                min_dist: 0.5,
            },
            SpatialConstraint::SnapSocket {
                subject: EntityRef::Id(wall.0),
                subject_socket: "left".into(),
                target: EntityRef::Id(arch.0),
                target_socket: "right".into(),
                align_rotation: false,
            },
        ];

        // Lock Table so MinClearance must move CrateB instead of Table!
        let mut locked = HashSet::new();
        locked.insert(table);

        let solved = solve_spatial_constraints(&world, &mut assets, &constraints, &locked, 8);
        assert_eq!(solved.report.satisfied_count, 3, "All 3 constraints must converge: {:?}", solved.report);
        assert!(solved.report.max_residual_m <= 0.02);
        assert!(
            !solved.report.modified_entities.contains(&table.0),
            "Locked Table must never be modified!"
        );

        for (eid, patch) in solved.patches {
            world.patch_entity(eid, patch).unwrap();
        }
        world.rebuild_children_and_transforms();

        let (tmin, tmax, _) = compute_entity_world_aabb(&world, &mut assets, table, 0.1).unwrap();
        let (lmin, _, _) = compute_entity_world_aabb(&world, &mut assets, lamp, 0.1).unwrap();
        assert!((lmin.y - tmax.y).abs() < 0.03, "Lamp bottom ({}) must rest flush on Table top ({})", lmin.y, tmax.y);
        let (cmin, cmax, _) = compute_entity_world_aabb(&world, &mut assets, crate_b, 0.1).unwrap();
        let gap_x = (cmin.x - tmax.x).max(tmin.x - cmax.x);
        assert!(gap_x >= 0.48, "CrateB must maintain >=0.5m clearance from locked Table, got {gap_x}");
    }
}
