use crate::skeleton::{
    BonePose, SkeletonRig, extract_world_quat, sanitize_clamp, sanitize_quat, sanitize_vec3,
};
use glam::{Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_stiffness() -> f32 {
    120.0
}
fn default_damping() -> f32 {
    14.0
}
fn default_gravity() -> f32 {
    0.35
}
fn default_max_angle() -> f32 {
    45.0
}
fn default_tip_len() -> f32 {
    0.35
}

/// Second-order spring-damper parameters for secondary follow-through motion (capes, plumes, tails, hair).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpringBoneParams {
    #[serde(default = "default_stiffness")]
    pub stiffness: f32,
    #[serde(default = "default_damping")]
    pub damping: f32,
    /// Gravity sag influence (0..3).
    #[serde(default = "default_gravity")]
    pub gravity_weight: f32,
    /// Maximum angular deflection from keyed rest direction in degrees.
    #[serde(default = "default_max_angle")]
    pub max_angle_deg: f32,
    /// Virtual tip offset length along local `-Y` / bone tail for inertia tracking.
    #[serde(default = "default_tip_len")]
    pub tip_length: f32,
}

impl Default for SpringBoneParams {
    fn default() -> Self {
        Self {
            stiffness: default_stiffness(),
            damping: default_damping(),
            gravity_weight: default_gravity(),
            max_angle_deg: default_max_angle(),
            tip_length: default_tip_len(),
        }
    }
}

/// Transient per-bone spring state (reset cleanly on Play/Stop).
#[derive(Copy, Clone, Debug, Default)]
pub struct SpringBoneRuntime {
    pub tip_world_pos: Vec3,
    pub tip_vel: Vec3,
    pub initialized: bool,
}

/// Volume-preserving damped squash & stretch effect applied cleanly onto root bone (`Motion FX`).
#[derive(Copy, Clone, Debug)]
pub struct SquashStretchFx {
    pub initial_scale_y: f32,
    pub elapsed: f32,
    pub duration: f32,
}

impl SquashStretchFx {
    pub fn new(scale_y: f32, duration: f32) -> Self {
        Self {
            initial_scale_y: sanitize_clamp(scale_y, 0.35, 2.2, 1.0),
            elapsed: 0.0,
            duration: sanitize_clamp(duration, 0.03, 5.0, 0.22),
        }
    }

    /// Evaluate volume-preserving `[sx, sy, sz]` multiplier at current `elapsed`.
    pub fn sample_scale(&self) -> Vec3 {
        let u = sanitize_clamp(self.elapsed / self.duration.max(1e-4), 0.0, 1.0, 1.0);
        // Damped cosine bounce decaying cleanly to 1.0 at u == 1.0
        let envelope = (1.0 - u) * (1.0 - u);
        let bounce = (u * std::f32::consts::PI * 2.5).cos() * envelope;
        let sy = sanitize_clamp(1.0 + (self.initial_scale_y - 1.0) * bounce, 0.35, 2.2, 1.0);
        let sxz = sanitize_clamp(1.0 / sy.sqrt(), 0.45, 2.0, 1.0);
        Vec3::new(sxz, sy, sxz)
    }

    pub fn is_finished(&self) -> bool {
        self.elapsed >= self.duration
    }
}

/// Advance all bones that have `SpringBoneParams` using substepped semi-implicit Euler integration
/// with unconditionally stable implicit damping (`v_new = (v + a * dt) / (1 + c * dt)`) and
/// shear/mirror/zero-scale-safe orthonormal frame extraction.
pub fn step_spring_bones(
    rig: &SkeletonRig,
    local_poses: &mut [BonePose],
    spring_states: &mut [SpringBoneRuntime],
    root_world: Mat4,
    dt: f32,
) {
    if !dt.is_finite() || dt < 0.0 || !rig.bones.iter().any(|b| b.spring.is_some()) {
        return;
    }
    let order = rig.topological_order();
    let mut scratch = Vec::with_capacity(rig.bones.len());
    step_spring_bones_with_scratch(
        rig,
        local_poses,
        spring_states,
        root_world,
        dt,
        &order,
        &mut scratch,
    );
}

/// Zero-allocation, O(N) incremental topological spring-bone solver reusing `order` and `model_scratch`.
/// Separates time integration (`dt > 0.0`) from deflection replay (`dt == 0.0`):
/// when `dt == 0.0`, initialized springs replay their stored world tip deflection without advancing physics.
pub fn step_spring_bones_with_scratch(
    rig: &SkeletonRig,
    local_poses: &mut [BonePose],
    spring_states: &mut [SpringBoneRuntime],
    root_world: Mat4,
    dt: f32,
    order: &[usize],
    model_scratch: &mut Vec<Mat4>,
) {
    if !dt.is_finite() || dt < 0.0 || !rig.bones.iter().any(|b| b.spring.is_some()) {
        return;
    }
    let n = rig.bones.len();
    let integrate = dt > 0.0;
    let (substeps, sub_dt) = if integrate {
        let clamped_dt = dt.min(0.1);
        let steps = ((clamped_dt / (1.0 / 120.0)).ceil() as u32).clamp(1, 8);
        (steps, clamped_dt / steps as f32)
    } else {
        (0, 0.0)
    };

    model_scratch.clear();
    model_scratch.resize(n, Mat4::IDENTITY);

    for &idx in order {
        if idx >= n {
            continue;
        }
        let parent_m = rig.bones[idx]
            .parent
            .filter(|&p| p < n && p != idx)
            .map(|p| model_scratch[p])
            .unwrap_or(Mat4::IDENTITY);
        let local_m = local_poses
            .get(idx)
            .copied()
            .unwrap_or_else(|| rig.bones[idx].rest_pose())
            .to_mat4();
        let combined = parent_m * local_m;
        model_scratch[idx] = if combined.is_finite() {
            combined
        } else {
            Mat4::IDENTITY
        };

        let Some(sp) = rig.bones[idx].spring else {
            continue;
        };
        if idx >= local_poses.len() || idx >= spring_states.len() {
            continue;
        }
        let bw = root_world * model_scratch[idx];
        if !bw.is_finite() {
            continue;
        }
        let origin = bw.transform_point3(Vec3::ZERO);
        let local_tip_len = sanitize_clamp(sp.tip_length, 0.05, 4.0, default_tip_len());
        let rest_tip_world = bw.transform_point3(Vec3::new(0.0, -local_tip_len, 0.0));
        let rest_off = rest_tip_world - origin;
        let world_tip_len = rest_off.length();
        if !world_tip_len.is_finite() || world_tip_len < 1e-4 {
            continue;
        }
        let rest_dir = rest_off / world_tip_len;

        let st = &mut spring_states[idx];
        if !st.initialized || !st.tip_world_pos.is_finite() || !st.tip_vel.is_finite() {
            if integrate {
                st.tip_world_pos = rest_tip_world;
                st.tip_vel = Vec3::ZERO;
                st.initialized = true;
            }
            continue;
        }

        if integrate {
            let k = sanitize_clamp(sp.stiffness, 4.0, 800.0, default_stiffness());
            let c = sanitize_clamp(sp.damping, 0.5, 120.0, default_damping());
            let grav_w = sanitize_clamp(sp.gravity_weight, 0.0, 3.0, default_gravity());
            let g = Vec3::new(0.0, -9.8 * grav_w, 0.0);

            for _ in 0..substeps {
                let accel = (rest_tip_world - st.tip_world_pos) * k + g;
                // Unconditionally stable implicit damping: never flips sign regardless of `c * sub_dt`!
                st.tip_vel = (st.tip_vel + accel * sub_dt) / (1.0 + c * sub_dt);
                let speed = st.tip_vel.length();
                if speed > 30.0 {
                    st.tip_vel *= 30.0 / speed;
                }
                st.tip_world_pos += st.tip_vel * sub_dt;
                // Constrain tip distance to world-scaled bone length (zero phantom radial force under scale/squash!)
                let cur_off = sanitize_vec3(st.tip_world_pos - origin, rest_dir * world_tip_len);
                let cur_dir = cur_off.normalize_or_zero();
                if cur_dir.length_squared() > 1e-6 {
                    st.tip_world_pos = origin + cur_dir * world_tip_len;
                } else {
                    st.tip_world_pos = rest_tip_world;
                }
            }
        }

        let cur_dir = (st.tip_world_pos - origin).normalize_or_zero();
        if cur_dir.length_squared() < 1e-6 {
            continue;
        }
        let mut delta_w = sanitize_quat(Quat::from_rotation_arc(rest_dir, cur_dir));
        let (axis, angle) = delta_w.to_axis_angle();
        let max_rad = sanitize_clamp(sp.max_angle_deg, 1.0, 120.0, default_max_angle()).to_radians();
        if angle > max_rad && axis.is_finite() && axis.length_squared() > 1e-6 {
            delta_w = sanitize_quat(Quat::from_axis_angle(axis.normalize(), max_rad));
            if integrate {
                st.tip_world_pos =
                    origin + (delta_w * rest_dir).normalize_or_zero() * world_tip_len;
            }
        }

        // Convert world-space deflection to bone-local delta using shear/mirror-safe orthonormal frame
        let bwq = extract_world_quat(bw);
        let local_delta = sanitize_quat(bwq.inverse() * delta_w * bwq);
        local_poses[idx].rot = sanitize_quat(local_poses[idx].rot * local_delta);

        // Update model_scratch[idx] in-place so child spring bones see the updated parent transform!
        let updated = parent_m * local_poses[idx].to_mat4();
        model_scratch[idx] = if updated.is_finite() {
            updated
        } else {
            Mat4::IDENTITY
        };
    }
}
