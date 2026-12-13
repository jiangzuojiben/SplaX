use crate::skeleton::{
    BonePose, SkeletonRig, extract_world_quat, sanitize_clamp, sanitize_quat, sanitize_vec3,
};
use glam::{Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_one() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_aim_axis() -> [f32; 3] {
    [0.0, 0.0, 1.0]
}

fn default_up_axis() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_max_angle() -> f32 {
    75.0
}

/// Analytic Two-Bone IK target (foot grounding, hand reach/weapon contact — Ink Studio `pins`/`IK`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TwoBoneIkTarget {
    pub name: String,
    pub root_bone: String,
    pub mid_bone: String,
    pub end_bone: String,
    pub target_world: [f32; 3],
    /// Optional world-space bend pole hint (knee forward / elbow back).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole_world: Option<[f32; 3]>,
    #[serde(default = "default_one")]
    pub weight: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Single-bone look-at / aim constraint (head tracking, turret/arm aiming).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AimConstraint {
    pub name: String,
    pub bone_name: String,
    #[serde(default = "default_aim_axis")]
    pub aim_axis: [f32; 3],
    /// Reserved for roll/up-vector stabilization in future twist constraints.
    #[serde(default = "default_up_axis")]
    pub up_axis: [f32; 3],
    pub target_world: [f32; 3],
    #[serde(default = "default_max_angle")]
    pub max_angle_deg: f32,
    #[serde(default = "default_one")]
    pub weight: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn safe_rotation_arc(from: Vec3, to: Vec3, fallback_axis: Vec3) -> Quat {
    let f = from.normalize_or_zero();
    let t = to.normalize_or_zero();
    if f.length_squared() < 1e-6 || t.length_squared() < 1e-6 {
        return Quat::IDENTITY;
    }
    let dot = f.dot(t);
    if dot < -0.9999 {
        let axis = if fallback_axis.is_finite() && fallback_axis.length_squared() > 1e-6 {
            fallback_axis.normalize()
        } else {
            fallback_perp(f)
        };
        return sanitize_quat(Quat::from_axis_angle(axis, std::f32::consts::PI));
    }
    sanitize_quat(Quat::from_rotation_arc(f, t))
}

/// Apply an analytic Law-of-Cosines Two-Bone IK solver directly onto `local_poses`.
/// Guards non-finite targets, invalid bone chains, extreme bone length ratios, 180° flips,
/// and smoothly blends full IK against FK for partial `weight < 1.0`.
pub fn solve_two_bone_ik(
    rig: &SkeletonRig,
    local_poses: &mut [BonePose],
    root_world: Mat4,
    ik: &TwoBoneIkTarget,
) {
    let order = rig.topological_order();
    let mut scratch = Vec::with_capacity(rig.bones.len());
    solve_two_bone_ik_with_scratch(rig, local_poses, root_world, ik, &order, &mut scratch);
}

/// Zero-allocation variant of `solve_two_bone_ik` reusing precomputed `order` and `model_scratch`.
pub fn solve_two_bone_ik_with_scratch(
    rig: &SkeletonRig,
    local_poses: &mut [BonePose],
    root_world: Mat4,
    ik: &TwoBoneIkTarget,
    order: &[usize],
    model_scratch: &mut Vec<Mat4>,
) {
    if !ik.enabled || !ik.weight.is_finite() || ik.weight <= 1e-4 {
        return;
    }
    let target = Vec3::from(ik.target_world);
    if !target.is_finite() || !root_world.is_finite() {
        return;
    }
    let w = ik.weight.clamp(0.0, 1.0);
    let (Some(i_root), Some(i_mid), Some(i_end)) = (
        rig.bone_index(&ik.root_bone),
        rig.bone_index(&ik.mid_bone),
        rig.bone_index(&ik.end_bone),
    ) else {
        return;
    };
    if i_root >= local_poses.len() || i_mid >= local_poses.len() || i_end >= local_poses.len() {
        return;
    }
    if !rig.is_descendant(i_mid, i_root) || !rig.is_descendant(i_end, i_mid) {
        return;
    }

    rig.compute_model_matrices_with_order_into(local_poses, order, model_scratch);
    let w_root_init = root_world * model_scratch[i_root];
    let p_root = w_root_init.transform_point3(Vec3::ZERO);
    let p_mid = (root_world * model_scratch[i_mid]).transform_point3(Vec3::ZERO);
    let p_end = (root_world * model_scratch[i_end]).transform_point3(Vec3::ZERO);

    let v_upper = p_mid - p_root;
    let v_lower = p_end - p_mid;
    let l1 = v_upper.length();
    let l2 = v_lower.length();
    if l1 < 1e-4 || l2 < 1e-4 || !l1.is_finite() || !l2.is_finite() {
        return;
    }

    let to_target = target - p_root;
    let raw_dist = to_target.length();
    if raw_dist < 1e-5 {
        return;
    }
    let dir_t = to_target / raw_dist;
    let max_reach = (l1 + l2) * 0.999;
    let min_reach = ((l1 - l2).abs() + 1e-4).min(max_reach);
    let dist = raw_dist.clamp(min_reach, max_reach);

    // Law of cosines for angle at root between dir_t and desired upper bone direction
    let cos_root = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sin_root = (1.0 - cos_root * cos_root).max(0.0).sqrt();

    // Determine bend direction in the bend plane from pole hint (with collinear fallback)
    let pole_dir = if let Some(pole) = ik.pole_world {
        let pv = sanitize_vec3(Vec3::from(pole), p_mid) - p_root;
        let proj = pv - dir_t * pv.dot(dir_t);
        if proj.length_squared() > 1e-6 {
            proj.normalize()
        } else {
            fallback_perp(dir_t)
        }
    } else {
        let proj = v_upper - dir_t * v_upper.dot(dir_t);
        if proj.length_squared() > 1e-6 {
            proj.normalize()
        } else {
            fallback_perp(dir_t)
        }
    };
    let bend_normal = dir_t.cross(pole_dir).normalize_or_zero();

    let desired_upper_dir = (dir_t * cos_root + pole_dir * sin_root).normalize_or_zero();
    if desired_upper_dir.length_squared() < 1e-6 {
        return;
    }
    let cur_upper_dir = v_upper / l1;
    let delta_root_w = safe_rotation_arc(cur_upper_dir, desired_upper_dir, bend_normal);

    // Solve FULL IK first (w = 1.0) so mid-bone aims cleanly from the solved elbow, then blend both by `w`!
    let orig_root_rot = local_poses[i_root].rot;
    let orig_mid_rot = local_poses[i_mid].rot;

    let root_world_q = extract_world_quat(w_root_init);
    let root_local_delta = sanitize_quat(root_world_q.inverse() * delta_root_w * root_world_q);
    let solved_root_rot = sanitize_quat(orig_root_rot * root_local_delta);
    local_poses[i_root].rot = solved_root_rot;

    rig.compute_model_matrices_with_order_into(local_poses, order, model_scratch);
    let w_mid = root_world * model_scratch[i_mid];
    let w_end = root_world * model_scratch[i_end];
    let p_mid2 = w_mid.transform_point3(Vec3::ZERO);
    let p_end2 = w_end.transform_point3(Vec3::ZERO);

    let cur_lower = (p_end2 - p_mid2).normalize_or_zero();
    let des_lower = (target - p_mid2).normalize_or_zero();
    let solved_mid_rot = if cur_lower.length_squared() >= 1e-6 && des_lower.length_squared() >= 1e-6 {
        let delta_mid_w = safe_rotation_arc(cur_lower, des_lower, bend_normal);
        let mid_world_q = extract_world_quat(w_mid);
        let mid_local_delta = sanitize_quat(mid_world_q.inverse() * delta_mid_w * mid_world_q);
        sanitize_quat(orig_mid_rot * mid_local_delta)
    } else {
        orig_mid_rot
    };

    local_poses[i_root].rot = slerp_shortest(orig_root_rot, solved_root_rot, w);
    local_poses[i_mid].rot = slerp_shortest(orig_mid_rot, solved_mid_rot, w);
}

/// Apply a single-bone aim / look-at constraint with angular clamp and blend weight.
pub fn solve_aim_constraint(
    rig: &SkeletonRig,
    local_poses: &mut [BonePose],
    root_world: Mat4,
    aim: &AimConstraint,
) {
    let order = rig.topological_order();
    let mut scratch = Vec::with_capacity(rig.bones.len());
    solve_aim_constraint_with_scratch(rig, local_poses, root_world, aim, &order, &mut scratch);
}

/// Zero-allocation variant of `solve_aim_constraint` reusing precomputed `order` and `model_scratch`.
pub fn solve_aim_constraint_with_scratch(
    rig: &SkeletonRig,
    local_poses: &mut [BonePose],
    root_world: Mat4,
    aim: &AimConstraint,
    order: &[usize],
    model_scratch: &mut Vec<Mat4>,
) {
    if !aim.enabled || !aim.weight.is_finite() || aim.weight <= 1e-4 {
        return;
    }
    let target = Vec3::from(aim.target_world);
    if !target.is_finite() || !root_world.is_finite() {
        return;
    }
    let Some(b_idx) = rig.bone_index(&aim.bone_name) else {
        return;
    };
    if b_idx >= local_poses.len() {
        return;
    }
    let w = aim.weight.clamp(0.0, 1.0);
    rig.compute_model_matrices_with_order_into(local_poses, order, model_scratch);
    let bw = root_world * model_scratch[b_idx];
    let origin = bw.transform_point3(Vec3::ZERO);
    let des_dir = (target - origin).normalize_or_zero();
    if des_dir.length_squared() < 1e-6 {
        return;
    }
    let local_axis = Vec3::from(aim.aim_axis).normalize_or_zero();
    let local_axis = if local_axis.length_squared() > 1e-6 {
        local_axis
    } else {
        Vec3::Z
    };
    let bone_world_q = extract_world_quat(bw);
    let cur_dir = (bone_world_q * local_axis).normalize_or_zero();
    if cur_dir.length_squared() < 1e-6 {
        return;
    }
    let up_hint = bone_world_q * sanitize_vec3(Vec3::from(aim.up_axis), Vec3::Y);
    let mut delta_w = safe_rotation_arc(cur_dir, des_dir, up_hint);
    let (axis, angle) = delta_w.to_axis_angle();
    let max_rad = sanitize_clamp(aim.max_angle_deg, 0.0, 180.0, default_max_angle()).to_radians();
    if angle > max_rad && axis.is_finite() && axis.length_squared() > 1e-6 {
        delta_w = sanitize_quat(Quat::from_axis_angle(axis.normalize(), max_rad));
    }
    let local_delta = sanitize_quat(bone_world_q.inverse() * delta_w * bone_world_q);
    let new_rot = sanitize_quat(local_poses[b_idx].rot * local_delta);
    local_poses[b_idx].rot = slerp_shortest(local_poses[b_idx].rot, new_rot, w);
}

#[inline]
fn slerp_shortest(a: Quat, b: Quat, t: f32) -> Quat {
    let q0 = sanitize_quat(a);
    let mut q1 = sanitize_quat(b);
    if q0.dot(q1) < 0.0 {
        q1 = -q1;
    }
    sanitize_quat(q0.slerp(q1, t.clamp(0.0, 1.0)))
}

fn fallback_perp(v: Vec3) -> Vec3 {
    let ref_axis = if v.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    v.cross(ref_axis).normalize_or_zero()
}
