use crate::ik::{AimConstraint, TwoBoneIkTarget};
use crate::spring::{SpringBoneParams, SpringBoneRuntime};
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

/// First-class ECS component defining a character's hierarchical bone rig, IK/Aim constraints,
/// and GPU skinning mode. Authoring state serializes cleanly while runtime matrices reset on Play/Stop.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SkeletonComp {
    pub rig: SkeletonRig,
    /// When `true`, skin_splats.wgsl uses per-splat weights from the asset or falls back to rig weight zones.
    /// When `false`, child entities mapped via `BoneDef.bound_entity_name` / `BoneSocketComp` drive 96B `GpuInstance`s.
    #[serde(default)]
    pub skinned: bool,
    /// In play mode, use the local TRS of same-named descendants that mirror
    /// the bone hierarchy as the pose source when no AnimPlayer is attached.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pose_from_children: bool,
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
    pub runtime_initialized: bool,
    #[serde(skip)]
    #[schemars(skip)]
    #[doc(hidden)]
    pub cached_topo_order: Vec<usize>,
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
            pose_from_children: false,
            show_gizmos: true,
            ik_targets: Vec::new(),
            aim_constraints: Vec::new(),
            authored_inv_bind_poses: Vec::new(),
            local_poses: Vec::new(),
            world_bones: Vec::new(),
            skin_matrices: Vec::new(),
            inv_bind_poses: Vec::new(),
            spring_states: Vec::new(),
            runtime_initialized: false,
            cached_topo_order: Vec::new(),
            model_scratch: Vec::new(),
        }
    }
}

impl SkeletonComp {
    pub fn ensure_runtime_init(&mut self, root_world: Mat4) {
        let n = self.rig.bones.len();
        if self.runtime_initialized
            && self.local_poses.len() == n
            && self.inv_bind_poses.len() == n
            && self.world_bones.len() == n
            && self.skin_matrices.len() == n
            && self.spring_states.len() == n
            && self.cached_topo_order.len() == n
        {
            return;
        }
        self.rig.topological_order_into(&mut self.cached_topo_order);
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
        self.runtime_initialized = true;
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
        self.cached_topo_order.clear();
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
