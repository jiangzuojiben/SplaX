use crate::ik::{
    AimConstraint, TwoBoneIkTarget, solve_aim_constraint_with_scratch,
    solve_two_bone_ik_with_scratch,
};
use crate::spring::{
    SpringBoneParams, SpringBoneRuntime, SquashStretchFx, step_spring_bones_with_scratch,
};
use glam::{EulerRot, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

fn default_scale_one() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_weight_one() -> f32 {
    1.0
}

fn default_falloff() -> f32 {
    0.35
}

/// Sanitize a scalar `f32` against NaN/Inf before clamping (since `f32::NAN.clamp(a, b)` returns `NaN`).
#[inline]
pub(crate) fn sanitize_clamp(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback.clamp(min, max)
    }
}

/// Sanitize a Vec3 against NaN/Inf.
#[inline]
pub(crate) fn sanitize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() { v } else { fallback }
}

/// Sanitize a Quat against NaN/Inf or zero-length degeneracy.
#[inline]
pub(crate) fn sanitize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-10 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Extract an orthonormal rotation quaternion safely from any 4x4 affine matrix, even under
/// non-uniform scale, shear (`SquashStretchFx`), or zero/negative determinant (never panics!).
#[inline]
pub fn extract_world_quat(m: Mat4) -> Quat {
    if !m.is_finite() {
        return Quat::IDENTITY;
    }
    let x = m.x_axis.truncate().normalize_or_zero();
    let y = m.y_axis.truncate().normalize_or_zero();
    let z = m.z_axis.truncate().normalize_or_zero();
    if x.length_squared() < 1e-6 || y.length_squared() < 1e-6 || z.length_squared() < 1e-6 {
        return Quat::IDENTITY;
    }
    let x_o = x;
    let y_o = (y - x_o * y.dot(x_o)).normalize_or_zero();
    if y_o.length_squared() < 1e-6 {
        return Quat::IDENTITY;
    }
    let z_o = x_o.cross(y_o).normalize_or_zero();
    if z_o.length_squared() < 1e-6 {
        return Quat::IDENTITY;
    }
    sanitize_quat(Quat::from_mat3(&glam::Mat3::from_cols(x_o, y_o, z_o)))
}

/// Convert SplaX canonical Euler degrees `[pitch_x, yaw_y, roll_z]` (`EulerRot::YXZ`) to `Quat`.
#[inline]
pub fn euler_deg_to_quat(rot_deg: [f32; 3]) -> Quat {
    let rx = if rot_deg[0].is_finite() { rot_deg[0] } else { 0.0 };
    let ry = if rot_deg[1].is_finite() { rot_deg[1] } else { 0.0 };
    let rz = if rot_deg[2].is_finite() { rot_deg[2] } else { 0.0 };
    sanitize_quat(Quat::from_euler(
        EulerRot::YXZ,
        ry.to_radians(),
        rx.to_radians(),
        rz.to_radians(),
    ))
}

/// Convert `Quat` back to SplaX canonical Euler degrees `[pitch_x, yaw_y, roll_z]` (`EulerRot::YXZ`).
#[inline]
pub fn quat_to_euler_deg(q: Quat) -> [f32; 3] {
    let qn = sanitize_quat(q);
    let (ry, rx, rz) = qn.to_euler(EulerRot::YXZ);
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

/// Evaluated local TRS pose of a single bone.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BonePose {
    pub pos: Vec3,
    pub rot: Quat,
    pub scale: Vec3,
}

impl Default for BonePose {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl BonePose {
    pub const IDENTITY: Self = Self {
        pos: Vec3::ZERO,
        rot: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    pub fn from_trs_deg(pos: [f32; 3], rot_deg: [f32; 3], scale: [f32; 3]) -> Self {
        Self {
            pos: sanitize_vec3(Vec3::from(pos), Vec3::ZERO),
            rot: euler_deg_to_quat(rot_deg),
            scale: sanitize_vec3(Vec3::from(scale), Vec3::ONE),
        }
    }

    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            sanitize_vec3(self.scale, Vec3::ONE),
            sanitize_quat(self.rot),
            sanitize_vec3(self.pos, Vec3::ZERO),
        )
    }

    /// Shortest-path TRS interpolation (hemisphere-aligned quaternion Slerp).
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let w = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        let q0 = sanitize_quat(self.rot);
        let mut q1 = sanitize_quat(other.rot);
        if q0.dot(q1) < 0.0 {
            q1 = -q1;
        }
        Self {
            pos: self.pos.lerp(other.pos, w),
            rot: sanitize_quat(q0.slerp(q1, w)),
            scale: self.scale.lerp(other.scale, w),
        }
    }
}

/// Single bone definition inside a `SkeletonRig` (aligned with Ink Studio `K.puppet` parts/bones).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoneDef {
    pub name: String,
    #[serde(default)]
    pub parent: Option<usize>,
    #[serde(default)]
    pub rest_pos: [f32; 3],
    #[serde(default)]
    pub rest_rot_deg: [f32; 3],
    #[serde(default = "default_scale_one")]
    pub rest_scale: [f32; 3],
    /// Optional child entity name bound directly to this bone (Articulated Multi-Part Puppet mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_entity_name: Option<String>,
    /// Optional second-order spring-damper parameters for secondary motion (capes, plumes, tails).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spring: Option<SpringBoneParams>,
}

impl Default for BoneDef {
    fn default() -> Self {
        Self {
            name: "Root".to_string(),
            parent: None,
            rest_pos: [0.0; 3],
            rest_rot_deg: [0.0; 3],
            rest_scale: [1.0; 3],
            bound_entity_name: None,
            spring: None,
        }
    }
}

impl BoneDef {
    pub fn rest_pose(&self) -> BonePose {
        BonePose::from_trs_deg(self.rest_pos, self.rest_rot_deg, self.rest_scale)
    }
}

/// Named attachment socket anchored to a bone (weapons, shields, VFX emitters, contact pins).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SocketDef {
    pub name: String,
    pub bone_name: String,
    #[serde(default)]
    pub local_pos: [f32; 3],
    #[serde(default)]
    pub local_rot_deg: [f32; 3],
    #[serde(default = "default_scale_one")]
    pub local_scale: [f32; 3],
}

impl SocketDef {
    pub fn local_mat4(&self) -> Mat4 {
        BonePose::from_trs_deg(self.local_pos, self.local_rot_deg, self.local_scale).to_mat4()
    }
}

/// Ink Studio `weightZones`-inspired capsule/sphere influence volume used during SDF/Splat baking
/// to automatically assign normalized 4-bone GPU skinning weights to continuous sculptures.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WeightZone {
    pub bone_name: String,
    /// Capsule start point in skeleton-local space.
    pub p0: [f32; 3],
    /// Capsule end point in skeleton-local space (equal to `p0` for a sphere zone).
    pub p1: [f32; 3],
    /// Core radius receiving full weight.
    pub radius: f32,
    /// Smooth falloff distance outside `radius`.
    #[serde(default = "default_falloff")]
    pub falloff: f32,
    /// Relative zone strength multiplier.
    #[serde(default = "default_weight_one")]
    pub weight: f32,
}

impl WeightZone {
    /// Evaluate smooth capsule falloff weight at `point` in skeleton-local space.
    pub fn evaluate_weight(&self, point: Vec3) -> f32 {
        let a = Vec3::from(self.p0);
        let b = Vec3::from(self.p1);
        let ab = b - a;
        let ab_len2 = ab.length_squared();
        let t = if ab_len2 > 1e-8 {
            ((point - a).dot(ab) / ab_len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let closest = a + ab * t;
        let dist = (point - closest).length();
        let r = self.radius.max(0.01);
        let f = self.falloff.max(0.01);
        let strength = self.weight.max(0.0);
        if dist <= r {
            strength
        } else {
            let u = ((dist - r) / f).clamp(0.0, 1.0);
            // Smoothstep falloff (C1 continuous, zero creases between neighboring limbs)
            let smooth = 1.0 - (u * u * (3.0 - 2.0 * u));
            strength * smooth
        }
    }
}

/// Complete hierarchical skeleton rig asset (pure data, zero GPU/ECS runtime pointers).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkeletonRig {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub bones: Vec<BoneDef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sockets: Vec<SocketDef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weight_zones: Vec<WeightZone>,
}

impl SkeletonRig {
    pub fn bone_index(&self, name: &str) -> Option<usize> {
        self.bones
            .iter()
            .position(|b| b.name.eq_ignore_ascii_case(name))
    }

    /// Returns true if `candidate` is a strict descendant of `ancestor` (cycle-safe).
    pub fn is_descendant(&self, candidate: usize, ancestor: usize) -> bool {
        if candidate >= self.bones.len() || ancestor >= self.bones.len() || candidate == ancestor {
            return false;
        }
        let mut cur = candidate;
        for _ in 0..self.bones.len() {
            let Some(p) = self.bones[cur].parent else {
                return false;
            };
            if p == ancestor {
                return true;
            }
            if p >= self.bones.len() || p == cur {
                return false;
            }
            cur = p;
        }
        false
    }

    pub fn rest_poses(&self) -> Vec<BonePose> {
        let mut out = Vec::with_capacity(self.bones.len());
        self.rest_poses_into(&mut out);
        out
    }

    pub fn rest_poses_into(&self, out: &mut Vec<BonePose>) {
        out.clear();
        out.extend(self.bones.iter().map(BoneDef::rest_pose));
    }

    /// Compute cycle-safe topological traversal order into a reusable `order` buffer
    /// so every parent evaluates strictly before its children.
    pub fn topological_order_into(&self, order: &mut Vec<usize>) {
        let n = self.bones.len();
        order.clear();
        order.reserve(n);

        fn visit(
            idx: usize,
            bones: &[BoneDef],
            visited: &mut [u8],
            order: &mut Vec<usize>,
        ) {
            if idx >= bones.len() || visited[idx] != 0 {
                return;
            }
            visited[idx] = 1;
            if let Some(p) = bones[idx].parent {
                if p < bones.len() && p != idx && visited[p] == 0 {
                    visit(p, bones, visited, order);
                }
            }
            visited[idx] = 2;
            order.push(idx);
        }

        if n <= 128 {
            let mut visited = [0u8; 128];
            for i in 0..n {
                if visited[i] == 0 {
                    visit(i, &self.bones, &mut visited[..n], order);
                }
            }
        } else {
            let mut visited = vec![0u8; n];
            for i in 0..n {
                if visited[i] == 0 {
                    visit(i, &self.bones, &mut visited, order);
                }
            }
        }
    }

    /// Compute cycle-safe topological traversal order so every parent evaluates strictly before its children.
    pub fn topological_order(&self) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.bones.len());
        self.topological_order_into(&mut order);
        order
    }

    /// Compute model-space bind matrices and their safe inverses for GPU skinning.
    pub fn compute_bind_and_inverse_bind(&self) -> (Vec<Mat4>, Vec<Mat4>) {
        let rest = self.rest_poses();
        let model = self.compute_model_matrices(&rest);
        let inv = model
            .iter()
            .map(|m| {
                if m.determinant().abs() > 1e-8 && m.is_finite() {
                    m.inverse()
                } else {
                    Mat4::IDENTITY
                }
            })
            .collect();
        (model, inv)
    }

    /// Forward kinematics in skeleton-local space using a precomputed `order`, writing into a reusable `out` buffer.
    pub fn compute_model_matrices_with_order_into(
        &self,
        local_poses: &[BonePose],
        order: &[usize],
        out: &mut Vec<Mat4>,
    ) {
        let n = self.bones.len();
        out.clear();
        out.resize(n, Mat4::IDENTITY);
        for &idx in order {
            if idx >= n {
                continue;
            }
            let local = local_poses
                .get(idx)
                .copied()
                .unwrap_or_else(|| self.bones[idx].rest_pose())
                .to_mat4();
            let parent_m = self.bones[idx]
                .parent
                .filter(|&p| p < n && p != idx)
                .map(|p| out[p])
                .unwrap_or(Mat4::IDENTITY);
            let combined = parent_m * local;
            out[idx] = if combined.is_finite() {
                combined
            } else {
                Mat4::IDENTITY
            };
        }
    }

    /// Forward kinematics in skeleton-local space writing into a reusable `out` buffer.
    pub fn compute_model_matrices_into(&self, local_poses: &[BonePose], out: &mut Vec<Mat4>) {
        let mut order = Vec::with_capacity(self.bones.len());
        self.topological_order_into(&mut order);
        self.compute_model_matrices_with_order_into(local_poses, &order, out);
    }

    /// Forward kinematics in skeleton-local space (`model_bones[i] = model_bones[parent] * local_poses[i]`).
    pub fn compute_model_matrices(&self, local_poses: &[BonePose]) -> Vec<Mat4> {
        let mut model = Vec::with_capacity(self.bones.len());
        self.compute_model_matrices_into(local_poses, &mut model);
        model
    }

    /// Compute world-space bone matrices and GPU skinning palette into reusable caller-owned buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_world_and_skin_matrices_with_order_into(
        &self,
        local_poses: &[BonePose],
        inv_bind: &[Mat4],
        root_world: Mat4,
        order: &[usize],
        model_scratch: &mut Vec<Mat4>,
        world_out: &mut Vec<Mat4>,
        skin_out: &mut Vec<Mat4>,
    ) {
        self.compute_model_matrices_with_order_into(local_poses, order, model_scratch);
        world_out.clear();
        world_out.reserve(model_scratch.len());
        skin_out.clear();
        skin_out.reserve(model_scratch.len());
        for (i, &m) in model_scratch.iter().enumerate() {
            let wm = root_world * m;
            world_out.push(if wm.is_finite() { wm } else { root_world });
            let ib = inv_bind.get(i).copied().unwrap_or(Mat4::IDENTITY);
            let sm = m * ib;
            skin_out.push(if sm.is_finite() { sm } else { Mat4::IDENTITY });
        }
    }

    /// Compute world-space bone matrices (`root_world * model[i]`) and GPU skinning palette
    /// (`model[i] * inv_bind[i]` in skeleton-local space so `GpuInstance.model` handles root world transform).
    pub fn compute_world_and_skin_matrices(
        &self,
        local_poses: &[BonePose],
        inv_bind: &[Mat4],
        root_world: Mat4,
    ) -> (Vec<Mat4>, Vec<Mat4>) {
        let mut model_scratch = Vec::with_capacity(self.bones.len());
        let mut world = Vec::with_capacity(self.bones.len());
        let mut skin = Vec::with_capacity(self.bones.len());
        let mut order = Vec::with_capacity(self.bones.len());
        self.topological_order_into(&mut order);
        self.compute_world_and_skin_matrices_with_order_into(
            local_poses,
            inv_bind,
            root_world,
            &order,
            &mut model_scratch,
            &mut world,
            &mut skin,
        );
        (world, skin)
    }

    /// Resolve a named socket (or bone name fallback) into a world-space transform matrix.
    pub fn resolve_bone_or_socket_world(
        &self,
        name: &str,
        world_bones: &[Mat4],
    ) -> Option<Mat4> {
        if let Some(sock) = self
            .sockets
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
        {
            let b_idx = self.bone_index(&sock.bone_name)?;
            let bw = *world_bones.get(b_idx)?;
            return Some(bw * sock.local_mat4());
        }
        let b_idx = self.bone_index(name)?;
        world_bones.get(b_idx).copied()
    }

    /// Compute normalized top-4 bone indices and weights for a local-space splat position using
    /// `weight_zones` (or nearest bone fallback if no zone covers the point).
    pub fn compute_skin_weights_for_point(&self, local_pos: Vec3) -> ([u16; 4], [f32; 4]) {
        let (bind_models, _) = self.compute_bind_and_inverse_bind();
        self.compute_skin_weights_for_point_with_bind(local_pos, &bind_models)
    }

    /// Batch version of `compute_skin_weights_for_point` that computes bind poses ONCE (O(splats + bones)).
    pub fn compute_skin_weights_batch(&self, points: &[Vec3]) -> Vec<([u16; 4], [f32; 4])> {
        let (bind_models, _) = self.compute_bind_and_inverse_bind();
        points
            .iter()
            .map(|&p| self.compute_skin_weights_for_point_with_bind(p, &bind_models))
            .collect()
    }

    fn compute_skin_weights_for_point_with_bind(
        &self,
        local_pos: Vec3,
        bind_models: &[Mat4],
    ) -> ([u16; 4], [f32; 4]) {
        if self.bones.is_empty() {
            return ([0; 4], [1.0, 0.0, 0.0, 0.0]);
        }
        let mut accum: HashMap<usize, f32> = HashMap::new();
        for zone in &self.weight_zones {
            let Some(b_idx) = self.bone_index(&zone.bone_name) else {
                continue;
            };
            let w = zone.evaluate_weight(local_pos);
            if w > 1e-5 {
                let entry = accum.entry(b_idx).or_insert(0.0);
                *entry = (*entry).max(w);
            }
        }

        if accum.is_empty() {
            let mut best_idx = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (i, m) in bind_models.iter().enumerate() {
                let bp = m.transform_point3(Vec3::ZERO);
                let d2 = bp.distance_squared(local_pos);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = i;
                }
            }
            return ([best_idx as u16, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
        }

        let mut ranked: Vec<(usize, f32)> = accum.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(4);

        let sum: f32 = ranked.iter().map(|(_, w)| *w).sum();
        let mut indices = [0u16; 4];
        let mut weights = [0.0f32; 4];
        if sum > 1e-6 {
            for (slot, &(b_idx, w)) in ranked.iter().enumerate() {
                indices[slot] = b_idx as u16;
                weights[slot] = w / sum;
            }
        } else {
            indices[0] = ranked[0].0 as u16;
            weights[0] = 1.0;
        }
        (indices, weights)
    }
}

/// GPU Splat skinning mathematical mode.
/// Serde defaults to `Lbs` when omitted in legacy scenes to preserve exact legacy appearance;
/// newly authored skinned rigs & glTF imports default to `Dqs` to eliminate 3DGS covariance collapse.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SkinMode {
    /// Classic Linear Blend Skinning (legacy scene default & fallback for sheared bones).
    #[default]
    Lbs,
    /// Dual Quaternion Skinning + independent scale blending (3DGS/2DGS twist-safe covariance & normals).
    Dqs,
}

impl SkinMode {
    #[inline]
    pub fn is_lbs(&self) -> bool {
        *self == Self::Lbs
    }
}

/// How a procedural `BonePoseOverride` combines with the base pose (`ClipPlayer` or `RestPose`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PoseOverrideMode {
    /// Blend/replace base local TRS with the procedural pose using `weight` in `[0, 1]`.
    #[default]
    Replace,
    /// Add local translation, compose local rotation, and multiply local scale onto base pose using `weight`.
    Additive,
}

/// Transient per-bone procedural pose override written by Rust or Luau `ctx.anim.set_bone_pose` / `set_pose_batch`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BonePoseOverride {
    pub pos: Option<Vec3>,
    pub rot: Option<Quat>,
    pub scale: Option<Vec3>,
    pub mode: PoseOverrideMode,
    pub weight: f32,
}

impl Default for BonePoseOverride {
    fn default() -> Self {
        Self {
            pos: None,
            rot: None,
            scale: None,
            mode: PoseOverrideMode::Replace,
            weight: 1.0,
        }
    }
}

/// First-class ECS component defining a character's hierarchical bone rig, IK/Aim constraints,
/// procedural pose overrides, and GPU skinning mode. Authoring state serializes cleanly while runtime matrices reset on Play/Stop.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SkeletonComp {
    pub rig: SkeletonRig,
    /// When `true`, this entity's splats deform continuously via `skin_splats.wgsl` using per-splat weights or `rig.weight_zones`.
    /// When `false`, child entities mapped via `BoneDef.bound_entity_name` / `BoneSocketComp` drive 96B `GpuInstance`s.
    #[serde(default)]
    pub skinned: bool,
    /// GPU splat skinning math mode (`lbs` for legacy scene compatibility, `dqs` recommended for 3DGS/2DGS).
    #[serde(default, skip_serializing_if = "SkinMode::is_lbs")]
    pub skin_mode: SkinMode,
    /// Optional fallback stepped pixel-art FPS quantization for procedural rigs without `AnimPlayerComp`.
    /// Priority when `AnimPlayerComp` is present: `clip.quantize_fps -> player.quantize_fps -> skeleton.quantize_fps`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantize_fps: Option<f32>,
    /// Whether to draw 3D bone, socket & IK gizmos for this skeleton in Studio Viewport.
    #[serde(default = "default_true")]
    pub show_gizmos: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ik_targets: Vec<TwoBoneIkTarget>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aim_constraints: Vec<AimConstraint>,
    /// Optional explicit per-bone inverse bind matrices imported from glTF 2.0 `skins[].inverseBindMatrices`
    /// (column-major 4x4). When empty, inverse bind poses are derived automatically from `rig.bones` rest poses.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub authored_inv_bind_poses: Vec<[f32; 16]>,

    // ── Transient runtime evaluation cache (stripped on serde, isolated in Play snapshots) ──
    #[serde(skip)]
    #[schemars(skip)]
    pub local_poses: Vec<BonePose>,
    #[serde(skip)]
    #[schemars(skip)]
    pub world_bones: Vec<Mat4>,
    #[serde(skip)]
    #[schemars(skip)]
    pub skin_matrices: Vec<Mat4>,
    #[serde(skip)]
    #[schemars(skip)]
    pub inv_bind_poses: Vec<Mat4>,
    #[serde(skip)]
    #[schemars(skip)]
    pub spring_states: Vec<SpringBoneRuntime>,
    #[serde(skip)]
    #[schemars(skip)]
    pub pose_overrides: Vec<Option<BonePoseOverride>>,
    #[serde(skip)]
    #[schemars(skip)]
    pub squash: Option<SquashStretchFx>,
    #[serde(skip)]
    #[schemars(skip)]
    pub pose_dirty: bool,
    #[serde(skip)]
    #[schemars(skip)]
    pub runtime_initialized: bool,
    #[serde(skip)]
    #[schemars(skip)]
    #[doc(hidden)]
    pub cached_topo_order: Vec<usize>,
    #[serde(skip)]
    #[schemars(skip)]
    #[doc(hidden)]
    pub cached_bone_lookup: HashMap<String, usize>,
    #[serde(skip)]
    #[schemars(skip)]
    #[doc(hidden)]
    pub model_scratch: Vec<Mat4>,
}

fn default_true() -> bool {
    true
}

impl Default for SkeletonComp {
    fn default() -> Self {
        Self {
            rig: SkeletonRig::default(),
            skinned: false,
            skin_mode: SkinMode::Lbs,
            quantize_fps: None,
            show_gizmos: true,
            ik_targets: Vec::new(),
            aim_constraints: Vec::new(),
            authored_inv_bind_poses: Vec::new(),
            local_poses: Vec::new(),
            world_bones: Vec::new(),
            skin_matrices: Vec::new(),
            inv_bind_poses: Vec::new(),
            spring_states: Vec::new(),
            pose_overrides: Vec::new(),
            squash: None,
            pose_dirty: false,
            runtime_initialized: false,
            cached_topo_order: Vec::new(),
            cached_bone_lookup: HashMap::new(),
            model_scratch: Vec::new(),
        }
    }
}

impl SkeletonComp {
    /// Construct a new GPU-skinned `SkeletonComp` configured with `SkinMode::Dqs`.
    pub fn new_skinned_dqs(rig: SkeletonRig) -> Self {
        Self {
            rig,
            skinned: true,
            skin_mode: SkinMode::Dqs,
            ..Default::default()
        }
    }

    /// Resolve a bone name case-insensitively in O(1) once runtime is initialized.
    pub fn resolve_bone_index(&self, name: &str) -> Option<usize> {
        if self.runtime_initialized && !self.cached_bone_lookup.is_empty() {
            let key = name.trim().to_ascii_lowercase();
            self.cached_bone_lookup.get(&key).copied()
        } else {
            self.rig.bone_index(name.trim())
        }
    }

    pub fn ensure_runtime_init(&mut self, root_world: Mat4) {
        let n = self.rig.bones.len();
        if self.runtime_initialized
            && self.local_poses.len() == n
            && self.inv_bind_poses.len() == n
            && self.world_bones.len() == n
            && self.skin_matrices.len() == n
            && self.spring_states.len() == n
            && self.pose_overrides.len() == n
            && self.cached_topo_order.len() == n
        {
            return;
        }
        self.rig.topological_order_into(&mut self.cached_topo_order);
        self.cached_bone_lookup.clear();
        self.cached_bone_lookup.reserve(n);
        for (i, b) in self.rig.bones.iter().enumerate() {
            self.cached_bone_lookup
                .entry(b.name.to_ascii_lowercase())
                .or_insert(i);
        }
        self.rig.rest_poses_into(&mut self.local_poses);
        let inv_bind = if self.authored_inv_bind_poses.len() == n {
            self.authored_inv_bind_poses
                .iter()
                .map(|cols| {
                    let m = Mat4::from_cols_array(cols);
                    if m.is_finite() { m } else { Mat4::IDENTITY }
                })
                .collect()
        } else {
            self.rig.compute_bind_and_inverse_bind().1
        };
        self.inv_bind_poses = inv_bind;
        self.rig.compute_world_and_skin_matrices_with_order_into(
            &self.local_poses,
            &self.inv_bind_poses,
            root_world,
            &self.cached_topo_order,
            &mut self.model_scratch,
            &mut self.world_bones,
            &mut self.skin_matrices,
        );
        self.spring_states = vec![SpringBoneRuntime::default(); n];
        if self.pose_overrides.len() != n {
            self.pose_overrides.resize(n, None);
        }
        self.runtime_initialized = true;
    }

    /// Write a procedural pose override for bone `bone_idx` and mark `pose_dirty = true`.
    pub fn set_bone_pose_override(&mut self, bone_idx: usize, mut ov: BonePoseOverride) -> bool {
        let n = self.rig.bones.len();
        if bone_idx >= n {
            return false;
        }
        if self.pose_overrides.len() != n {
            self.pose_overrides.resize(n, None);
        }
        ov.weight = sanitize_clamp(ov.weight, 0.0, 1.0, 1.0);
        ov.pos = ov.pos.filter(|v| v.is_finite());
        ov.rot = ov.rot.map(sanitize_quat);
        ov.scale = ov
            .scale
            .filter(|v| v.is_finite())
            .map(|v| Vec3::new(v.x.clamp(1e-3, 100.0), v.y.clamp(1e-3, 100.0), v.z.clamp(1e-3, 100.0)));
        self.pose_overrides[bone_idx] = Some(ov);
        self.pose_dirty = true;
        true
    }

    pub fn set_bone_pose_override_by_name(&mut self, name: &str, ov: BonePoseOverride) -> bool {
        let Some(idx) = self.resolve_bone_index(name) else {
            return false;
        };
        self.set_bone_pose_override(idx, ov)
    }

    /// Clear procedural pose override for one bone (`Some(idx)`) or all bones (`None`).
    pub fn clear_bone_pose_override(&mut self, bone_idx: Option<usize>) {
        match bone_idx {
            Some(idx) => {
                if let Some(slot) = self.pose_overrides.get_mut(idx) {
                    if slot.is_some() {
                        *slot = None;
                        self.pose_dirty = true;
                    }
                }
            }
            None => {
                if self.pose_overrides.iter().any(|o| o.is_some()) {
                    for slot in &mut self.pose_overrides {
                        *slot = None;
                    }
                    self.pose_dirty = true;
                }
            }
        }
    }

    pub fn trigger_squash_stretch(&mut self, scale_y: f32, duration: f32) {
        self.squash = Some(SquashStretchFx::new(scale_y, duration));
        self.pose_dirty = true;
    }

    /// Returns `true` when this skeleton has any active procedural overrides, squash, IK, Aim, or Spring bones.
    pub fn has_active_modifiers_or_overrides(&self) -> bool {
        self.pose_dirty
            || self.squash.is_some()
            || self.pose_overrides.iter().any(|o| o.is_some())
            || self.ik_targets.iter().any(|t| t.enabled && t.weight > 1e-4)
            || self
                .aim_constraints
                .iter()
                .any(|a| a.enabled && a.weight > 1e-4)
            || self.rig.bones.iter().any(|b| b.spring.is_some())
    }

    /// Merge transient `pose_overrides` into `local_poses` (Stage 1b of the unified Pose Pipeline).
    pub fn apply_pose_overrides(&mut self) {
        let n = self.local_poses.len().min(self.pose_overrides.len());
        for i in 0..n {
            let Some(ov) = self.pose_overrides[i] else {
                continue;
            };
            let w = sanitize_clamp(ov.weight, 0.0, 1.0, 1.0);
            if w <= 1e-5 {
                continue;
            }
            let base = &mut self.local_poses[i];
            match ov.mode {
                PoseOverrideMode::Replace => {
                    let target = BonePose {
                        pos: ov.pos.unwrap_or(base.pos),
                        rot: ov.rot.unwrap_or(base.rot),
                        scale: ov.scale.unwrap_or(base.scale),
                    };
                    *base = base.lerp(target, w);
                }
                PoseOverrideMode::Additive => {
                    if let Some(dp) = ov.pos {
                        base.pos = sanitize_vec3(base.pos + dp * w, base.pos);
                    }
                    if let Some(dr) = ov.rot {
                        let q_add = sanitize_quat(Quat::IDENTITY.slerp(sanitize_quat(dr), w));
                        base.rot = sanitize_quat(base.rot * q_add);
                    }
                    if let Some(ds) = ov.scale {
                        let s_mul = Vec3::ONE.lerp(ds, w);
                        base.scale = sanitize_vec3(base.scale * s_mul, base.scale);
                    }
                }
            }
        }
    }

    /// Unified Stage 2 Pose Modifiers & Forward Kinematics:
    /// Preserves exact legacy order (`SquashStretch -> TwoBoneIK -> AimConstraint -> SpringBone -> Final FK`).
    /// Separates time advancement (`advance_modifiers && dt > 0.0`) from deflection/squash replay (`dt == 0.0`),
    /// so paused frames, `on_frame` single-bone edits, and parent transforms preserve active spring & squash poses.
    pub fn evaluate_modifiers_and_fk(
        &mut self,
        root_world: Mat4,
        dt: f32,
        advance_modifiers: bool,
    ) {
        let eff_dt = if advance_modifiers && dt.is_finite() && dt > 0.0 {
            dt
        } else {
            0.0
        };

        // 1. Advance Squash & Stretch timer only when `eff_dt > 0.0`; replay whenever active!
        if eff_dt > 0.0 {
            if let Some(ref mut sq) = self.squash {
                sq.elapsed += eff_dt;
                if sq.is_finished() {
                    self.squash = None;
                }
            }
        }
        if let Some(ref sq) = self.squash {
            if let Some(root_pose) = self.local_poses.first_mut() {
                root_pose.scale *= sq.sample_scale();
            }
        }

        let SkeletonComp {
            rig,
            ik_targets,
            aim_constraints,
            inv_bind_poses,
            spring_states,
            local_poses,
            world_bones,
            skin_matrices,
            cached_topo_order,
            model_scratch,
            ..
        } = self;

        if cached_topo_order.len() != rig.bones.len() {
            rig.topological_order_into(cached_topo_order);
        }

        // 2. Two-Bone IK & Aim constraints in world space (post-squash so feet/hands stay pinned!)
        for ik in ik_targets.iter() {
            solve_two_bone_ik_with_scratch(
                rig,
                local_poses,
                root_world,
                ik,
                cached_topo_order,
                model_scratch,
            );
        }
        for aim in aim_constraints.iter() {
            solve_aim_constraint_with_scratch(
                rig,
                local_poses,
                root_world,
                aim,
                cached_topo_order,
                model_scratch,
            );
        }

        // 3. Second-order SpringBones: integrates physics when `eff_dt > 0.0`, replays stored deflection when `eff_dt == 0.0`!
        step_spring_bones_with_scratch(
            rig,
            local_poses,
            spring_states,
            root_world,
            eff_dt,
            cached_topo_order,
            model_scratch,
        );

        // 4. Final world & GPU skinning matrices in-place (zero Vec reallocations)
        rig.compute_world_and_skin_matrices_with_order_into(
            local_poses,
            inv_bind_poses,
            root_world,
            cached_topo_order,
            model_scratch,
            world_bones,
            skin_matrices,
        );
        self.pose_dirty = false;
    }

    /// Complete unified evaluation for procedural skeletons WITHOUT an `AnimPlayerComp`:
    /// `RestPose -> PoseOverrides -> Modifiers (Squash/IK/Aim/Spring) -> Final FK`.
    pub fn evaluate_procedural_pose(
        &mut self,
        root_world: Mat4,
        dt: f32,
        advance_modifiers: bool,
    ) {
        self.ensure_runtime_init(root_world);
        self.rig.rest_poses_into(&mut self.local_poses);
        self.apply_pose_overrides();
        self.evaluate_modifiers_and_fk(root_world, dt, advance_modifiers);
    }

    /// Recompute `world_bones` and `skin_matrices` from current `local_poses` for an updated `root_world`.
    pub fn refresh_world_bones(&mut self, root_world: Mat4) {
        self.ensure_runtime_init(root_world);
        self.rig.compute_world_and_skin_matrices_with_order_into(
            &self.local_poses,
            &self.inv_bind_poses,
            root_world,
            &self.cached_topo_order,
            &mut self.model_scratch,
            &mut self.world_bones,
            &mut self.skin_matrices,
        );
    }

    /// Recompute `world_bones` and `skin_matrices` strictly from bind/rest pose for `root_world` (Edit mode).
    pub fn refresh_rest_world_bones(&mut self, root_world: Mat4) {
        self.ensure_runtime_init(root_world);
        self.rig.rest_poses_into(&mut self.local_poses);
        self.rig.compute_world_and_skin_matrices_with_order_into(
            &self.local_poses,
            &self.inv_bind_poses,
            root_world,
            &self.cached_topo_order,
            &mut self.model_scratch,
            &mut self.world_bones,
            &mut self.skin_matrices,
        );
    }

    pub fn reset_runtime(&mut self) {
        self.local_poses.clear();
        self.world_bones.clear();
        self.skin_matrices.clear();
        self.inv_bind_poses.clear();
        self.spring_states.clear();
        self.pose_overrides.clear();
        self.squash = None;
        self.pose_dirty = false;
        self.cached_topo_order.clear();
        self.cached_bone_lookup.clear();
        self.model_scratch.clear();
        self.runtime_initialized = false;
    }
}

/// Attaches any prop, weapon, shield, or VFX emitter entity onto a named bone or socket of an ancestor
/// (or explicitly referenced) `SkeletonComp` entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoneSocketComp {
    /// Optional target skeleton `EntityId.0`; if `None`, walks ancestor `Parent` chain automatically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton_entity: Option<u64>,
    /// Target `SocketDef.name` or `BoneDef.name` on the skeleton.
    pub socket_name: String,
    #[serde(default)]
    pub local_pos: [f32; 3],
    #[serde(default)]
    pub local_rot_deg: [f32; 3],
    #[serde(default = "default_scale_one")]
    pub local_scale: [f32; 3],
}

impl Default for BoneSocketComp {
    fn default() -> Self {
        Self {
            skeleton_entity: None,
            socket_name: "RightHandSocket".to_string(),
            local_pos: [0.0; 3],
            local_rot_deg: [0.0; 3],
            local_scale: [1.0; 3],
        }
    }
}

impl BoneSocketComp {
    pub fn local_offset_mat4(&self) -> Mat4 {
        BonePose::from_trs_deg(self.local_pos, self.local_rot_deg, self.local_scale).to_mat4()
    }
}
