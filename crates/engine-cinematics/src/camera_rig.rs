//! Cinemachine-style Virtual Camera Stack (`VirtualCameraComp`, `CameraBrainComp`, `CameraBrainRuntime`).
//! Supports priority arbitration, smooth Easing blend (pose/FOV/ortho/roll), damped follow,
//! Dolly-on-Spline rail, LookAt dead/soft-zone framing, externally driven poses (`CameraBodyMode::External`),
//! and multi-layer Trauma/Perlin shake.

use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_curve::{ArcLengthLut, Easing};
use glam::{Mat4, Vec2, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CameraLensDef {
    #[serde(default)]
    pub projection: ProjectionMode,
    #[serde(default = "default_fov")]
    pub fov_y_deg: f32,
    #[serde(default = "default_ortho_hh")]
    pub ortho_half_height: f32,
    #[serde(default = "default_near")]
    pub near: f32,
    #[serde(default = "default_far")]
    pub far: f32,
    #[serde(default)]
    pub roll_deg: f32,
    #[serde(default)]
    pub pixel_snap: bool,
}

fn default_fov() -> f32 {
    45.0
}
fn default_ortho_hh() -> f32 {
    3.5
}
fn default_near() -> f32 {
    0.1
}
fn default_far() -> f32 {
    120.0
}

impl Default for CameraLensDef {
    fn default() -> Self {
        Self {
            projection: ProjectionMode::Perspective,
            fov_y_deg: default_fov(),
            ortho_half_height: default_ortho_hh(),
            near: default_near(),
            far: default_far(),
            roll_deg: 0.0,
            pixel_snap: false,
        }
    }
}

impl CameraLensDef {
    pub fn sanitize(&mut self) {
        self.fov_y_deg = if self.fov_y_deg.is_finite() {
            self.fov_y_deg.clamp(10.0, 140.0)
        } else {
            default_fov()
        };
        self.ortho_half_height = if self.ortho_half_height.is_finite() {
            self.ortho_half_height.clamp(0.25, 100.0)
        } else {
            default_ortho_hh()
        };
        self.near = if self.near.is_finite() {
            self.near.clamp(0.01, 50.0)
        } else {
            default_near()
        };
        self.far = if self.far.is_finite() {
            self.far.clamp(self.near + 1.0, 2000.0)
        } else {
            default_far()
        };
        self.roll_deg = if self.roll_deg.is_finite() {
            self.roll_deg.clamp(-180.0, 180.0)
        } else {
            0.0
        };
    }
}

/// Camera body positioning behavior (external tagging for RON 0.8 + JSON compatibility).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum CameraBodyMode {
    #[default]
    Fixed,
    FollowTarget {
        target_entity: u64,
        #[serde(default = "default_follow_offset")]
        offset: [f32; 3],
        /// Exponential damping speed per axis (higher = tighter, 0 = instant).
        #[serde(default = "default_damping")]
        damping: [f32; 3],
        #[serde(default = "default_true")]
        world_space_offset: bool,
    },
    DollyOnSpline {
        spline_entity: u64,
        /// Normalized path coordinate `t in [0, 1]` when `auto_dolly_target` is `None`.
        #[serde(default)]
        path_t: f32,
        /// Optional entity to automatically project onto the closest point of the spline rail.
        #[serde(default)]
        auto_dolly_target: Option<u64>,
        #[serde(default = "default_dolly_damping")]
        damping: f32,
        #[serde(default)]
        apply_spline_bank: bool,
    },
    /// Pose (`eye`, `target`, optional FOV/roll) is supplied externally each frame (e.g. by Luau or native controller),
    /// while still participating in `CameraBrain` priority arbitration, Easing blends, Sequencer cuts, and Trauma shake.
    External,
}

fn default_follow_offset() -> [f32; 3] {
    [0.0, 2.8, 5.5]
}
fn default_damping() -> [f32; 3] {
    [8.0, 8.0, 8.0]
}
fn default_dolly_damping() -> f32 {
    6.0
}
fn default_true() -> bool {
    true
}

/// Camera aiming behavior (LookAt with Cinemachine dead-zone / soft-zone framing).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum CameraAimMode {
    #[default]
    SameAsTransform,
    LookAtTarget {
        target_entity: u64,
        #[serde(default = "default_aim_offset")]
        offset: [f32; 3],
        /// Normalized half-extents `[x, y]` around screen center where target can move freely without camera rotation.
        #[serde(default = "default_dead_zone")]
        dead_zone: [f32; 2],
        /// Normalized half-extents `[x, y]` where camera smoothly tracks target back inside dead-zone.
        #[serde(default = "default_soft_zone")]
        soft_zone: [f32; 2],
        #[serde(default = "default_aim_damping")]
        damping: f32,
    },
}

fn default_aim_offset() -> [f32; 3] {
    [0.0, 0.8, 0.0]
}
fn default_dead_zone() -> [f32; 2] {
    [0.08, 0.08]
}
fn default_soft_zone() -> [f32; 2] {
    [0.35, 0.35]
}
fn default_aim_damping() -> f32 {
    10.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CameraBlendDef {
    #[serde(default = "default_blend_dur")]
    pub duration: f32,
    #[serde(default = "default_blend_ease")]
    pub easing: Easing,
}

fn default_blend_dur() -> f32 {
    0.65
}
fn default_blend_ease() -> Easing {
    Easing::EaseInOut
}

impl Default for CameraBlendDef {
    fn default() -> Self {
        Self {
            duration: default_blend_dur(),
            easing: default_blend_ease(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CameraNoiseProfile {
    #[serde(default = "default_noise_amp")]
    pub amplitude_pos: f32,
    #[serde(default = "default_noise_roll")]
    pub amplitude_roll_deg: f32,
    #[serde(default = "default_noise_freq")]
    pub frequency_hz: f32,
}

fn default_noise_amp() -> f32 {
    0.16
}
fn default_noise_roll() -> f32 {
    2.4
}
fn default_noise_freq() -> f32 {
    14.0
}

impl Default for CameraNoiseProfile {
    fn default() -> Self {
        Self {
            amplitude_pos: default_noise_amp(),
            amplitude_roll_deg: default_noise_roll(),
            frequency_hz: default_noise_freq(),
        }
    }
}

/// ECS Component: Cinemachine-style Virtual Camera (`type_id = "virtual_camera"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VirtualCameraComp {
    #[serde(default = "default_priority")]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Reserved for future multi-player split-screen camera routing (`2B` single-viewport active today).
    #[serde(default)]
    pub player_index: u8,
    #[serde(default)]
    pub lens: CameraLensDef,
    #[serde(default)]
    pub body: CameraBodyMode,
    #[serde(default)]
    pub aim: CameraAimMode,
    #[serde(default)]
    pub blend_in: CameraBlendDef,
    #[serde(default)]
    pub noise: Option<CameraNoiseProfile>,
}

fn default_priority() -> i32 {
    10
}

impl Default for VirtualCameraComp {
    fn default() -> Self {
        Self {
            priority: default_priority(),
            enabled: true,
            player_index: 0,
            lens: CameraLensDef::default(),
            body: CameraBodyMode::Fixed,
            aim: CameraAimMode::SameAsTransform,
            blend_in: CameraBlendDef::default(),
            noise: None,
        }
    }
}

impl VirtualCameraComp {
    pub fn sanitize(&mut self) {
        self.lens.sanitize();
        self.blend_in.duration = if self.blend_in.duration.is_finite() {
            self.blend_in.duration.clamp(0.0, 20.0)
        } else {
            default_blend_dur()
        };
    }
}

/// ECS Component: Scene-level Camera Brain (`type_id = "camera_brain"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CameraBrainComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub default_blend: CameraBlendDef,
    #[serde(default = "default_trauma_decay")]
    pub trauma_decay: f32,
}

fn default_trauma_decay() -> f32 {
    1.65
}

impl Default for CameraBrainComp {
    fn default() -> Self {
        Self {
            enabled: true,
            default_blend: CameraBlendDef::default(),
            trauma_decay: default_trauma_decay(),
        }
    }
}

/// Externally supplied camera pose for `CameraBodyMode::External` virtual cameras
/// (e.g. written by Luau `ctx.camera.set_virtual_pose` or a native controller).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExternalCameraPose {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    #[serde(default)]
    pub fov_y_deg: Option<f32>,
    #[serde(default)]
    pub roll_deg: Option<f32>,
}

/// Generic camera pipeline telemetry exposed to runtime diagnostics, editor overlays, and tests.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CameraDebugTelemetry {
    pub active_vcam_id: Option<u64>,
    pub active_vcam_name: String,
    pub is_blending: bool,
    pub blend_progress: f32,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_y_deg: f32,
    pub roll_deg: f32,
    pub trauma: f32,
}

/// Fully evaluated camera pose ready to convert directly into `OrbitCamera`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedCameraPose {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_y_deg: f32,
    pub ortho_half_height: f32,
    pub near: f32,
    pub far: f32,
    pub roll_deg: f32,
    pub projection: ProjectionMode,
    pub pixel_snap: bool,
}

impl Default for ResolvedCameraPose {
    fn default() -> Self {
        Self {
            eye: [0.0, 3.0, 6.0],
            target: [0.0, 0.5, 0.0],
            fov_y_deg: 45.0,
            ortho_half_height: 3.5,
            near: 0.1,
            far: 120.0,
            roll_deg: 0.0,
            projection: ProjectionMode::Perspective,
            pixel_snap: false,
        }
    }
}

impl ResolvedCameraPose {
    pub fn from_orbit(cam: &OrbitCamera) -> Self {
        let eye = cam.eye_position();
        Self {
            eye: eye.to_array(),
            target: cam.target.to_array(),
            fov_y_deg: cam.fov_y_deg,
            ortho_half_height: cam.ortho_half_height,
            near: cam.near,
            far: cam.far,
            roll_deg: cam.roll_rad.to_degrees(),
            projection: cam.projection,
            pixel_snap: cam.pixel_snap,
        }
    }

    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let w = t.clamp(0.0, 1.0);
        let eye = Vec3::from(self.eye).lerp(Vec3::from(other.eye), w);
        let target = Vec3::from(self.target).lerp(Vec3::from(other.target), w);
        Self {
            eye: eye.to_array(),
            target: target.to_array(),
            fov_y_deg: self.fov_y_deg + (other.fov_y_deg - self.fov_y_deg) * w,
            ortho_half_height: self.ortho_half_height
                + (other.ortho_half_height - self.ortho_half_height) * w,
            near: self.near + (other.near - self.near) * w,
            far: self.far + (other.far - self.far) * w,
            roll_deg: self.roll_deg + (other.roll_deg - self.roll_deg) * w,
            projection: if w < 0.5 { self.projection } else { other.projection },
            pixel_snap: if w < 0.5 { self.pixel_snap } else { other.pixel_snap },
        }
    }

    /// Convert this resolved virtual camera pose into an `OrbitCamera` for `SplatRenderer`.
    pub fn to_orbit_camera(&self) -> OrbitCamera {
        let eye = Vec3::from(self.eye);
        let target = Vec3::from(self.target);
        let mut from_target = eye - target;
        let dist = from_target.length().max(0.1);
        from_target /= dist;
        let pitch = from_target.y.clamp(-0.999, 0.999).asin();
        let yaw = from_target.x.atan2(from_target.z);
        OrbitCamera {
            target,
            yaw,
            pitch,
            roll_rad: self.roll_deg.to_radians(),
            distance: dist,
            fov_y_deg: self.fov_y_deg.clamp(10.0, 140.0),
            ortho_half_height: self.ortho_half_height.clamp(0.25, 100.0),
            near: self.near.clamp(0.01, 50.0),
            far: self.far.clamp(self.near + 1.0, 2000.0),
            projection: self.projection,
            pixel_snap: self.pixel_snap,
            auto_turntable: false,
            turntable_speed: 0.0,
        }
    }
}

/// Read-only world context passed to `CameraBrainRuntime::step` by `engine-runtime`.
pub struct CameraWorldInput<'a> {
    pub entity_transforms: &'a HashMap<u64, Mat4>,
    /// Optional per-entity generation tokens (e.g. `hecs::Entity::to_bits()`) used to detect ECS ID reuse.
    pub entity_generations: &'a HashMap<u64, u64>,
    pub splines: &'a HashMap<u64, (Mat4, ArcLengthLut)>,
    pub virtual_cameras: &'a [(u64, String, VirtualCameraComp)],
    /// Externally supplied per-VCam poses for `CameraBodyMode::External` virtual cameras.
    pub external_poses: &'a HashMap<u64, ExternalCameraPose>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VirtualCameraSnapshot {
    pub entity_id: u64,
    pub name: String,
    pub priority: i32,
    pub enabled: bool,
    pub is_active: bool,
    pub player_index: u8,
    pub projection: ProjectionMode,
    pub fov_y_deg: f32,
    pub roll_deg: f32,
}

#[derive(Clone, Debug, Default)]
struct PerCamDampState {
    eye: Option<Vec3>,
    target: Option<Vec3>,
    dolly_t: Option<f32>,
    bound_body_target: Option<(u64, u64)>,
    bound_aim_target: Option<(u64, u64)>,
}

/// Active blend transition between two virtual cameras.
#[derive(Clone, Debug)]
struct ActiveBlend {
    from_pose: ResolvedCameraPose,
    elapsed: f32,
    duration: f32,
    easing: Easing,
}

/// Runtime Cinemachine Virtual Camera Brain owned by `EngineHost`.
#[derive(Clone, Debug, Default)]
pub struct CameraBrainRuntime {
    pub active_vcam: Option<u64>,
    /// Optional forced override set by `Sequencer` `CameraCutTrack` or `ctx.camera.blend_to` / CLI `splax cam blend`.
    pub forced_vcam: Option<u64>,
    pub current_pose: Option<ResolvedCameraPose>,
    pub last_telemetry: Option<CameraDebugTelemetry>,
    blend: Option<ActiveBlend>,
    per_cam: HashMap<u64, PerCamDampState>,
    /// Multi-layer trauma `[0, 1]` producing Perlin/sinusoidal pos + roll shake.
    pub trauma: f32,
    pub shake_time: f32,
    pub noise_profile: CameraNoiseProfile,
}

impl CameraBrainRuntime {
    pub fn reset(&mut self) {
        self.active_vcam = None;
        self.forced_vcam = None;
        self.current_pose = None;
        self.last_telemetry = None;
        self.blend = None;
        self.per_cam.clear();
        self.trauma = 0.0;
        self.shake_time = 0.0;
    }

    /// Clear any active/cached virtual camera pose and per-camera damping state
    /// (called when no `VirtualCameraComp` is active or `CameraBrainComp` is disabled).
    pub fn clear_active_pose(&mut self) {
        self.active_vcam = None;
        self.current_pose = None;
        self.last_telemetry = None;
        self.blend = None;
        self.per_cam.clear();
    }

    pub fn add_trauma(&mut self, amount: f32) {
        if amount.is_finite() && amount > 0.0 {
            self.trauma = (self.trauma + amount).clamp(0.0, 1.0);
        }
    }

    /// Force a smooth blend (or instant cut when `duration <= 0`) to a target virtual camera entity.
    pub fn request_blend(&mut self, target_entity: u64, duration: f32, easing: Easing) {
        if self.active_vcam != Some(target_entity) {
            if let Some(ref cur) = self.current_pose {
                if duration > 1e-4 {
                    self.blend = Some(ActiveBlend {
                        from_pose: cur.clone(),
                        elapsed: 0.0,
                        duration: duration.clamp(0.0, 20.0),
                        easing,
                    });
                } else {
                    self.blend = None;
                }
            }
            self.active_vcam = Some(target_entity);
        }
        self.forced_vcam = Some(target_entity);
    }

    pub fn clear_forced_vcam(&mut self) {
        self.forced_vcam = None;
    }

    pub fn is_blending(&self) -> bool {
        self.blend.is_some()
    }

    pub fn blend_progress(&self) -> f32 {
        match self.blend {
            Some(ref b) if b.duration > 1e-5 => (b.elapsed / b.duration).clamp(0.0, 1.0),
            _ => 1.0,
        }
    }

    /// Evaluate the active virtual camera stack by `dt` seconds.
    /// Returns `Some(ResolvedCameraPose)` if any virtual camera is active.
    pub fn step(
        &mut self,
        dt: f32,
        brain_cfg: &CameraBrainComp,
        world: &CameraWorldInput<'_>,
    ) -> Option<ResolvedCameraPose> {
        let dt = if dt.is_finite() && dt > 0.0 {
            dt.clamp(0.0, 0.25)
        } else {
            0.0
        };
        self.shake_time += dt;
        self.trauma = (self.trauma - brain_cfg.trauma_decay.max(0.1) * dt).max(0.0);

        if !brain_cfg.enabled || world.virtual_cameras.is_empty() {
            self.clear_active_pose();
            return None;
        }

        // Prune damping states belonging to despawned / removed VirtualCamera entities.
        self.per_cam.retain(|id, _| {
            world
                .virtual_cameras
                .iter()
                .any(|(vid, _, _)| vid == id)
        });

        // 1. Select highest-priority active virtual camera (or forced Sequencer/CLI camera)
        let Some(chosen) = if let Some(fid) = self.forced_vcam {
            world
                .virtual_cameras
                .iter()
                .find(|(id, _, _)| *id == fid)
        } else {
            None
        }
        .or_else(|| {
            world
                .virtual_cameras
                .iter()
                .filter(|(_, _, vc)| vc.enabled)
                .max_by(|a, b| a.2.priority.cmp(&b.2.priority).then_with(|| b.0.cmp(&a.0)))
        }) else {
            self.clear_active_pose();
            return None;
        };

        let (cam_id, cam_name, vcam) = chosen;
        if self.active_vcam != Some(*cam_id) {
            if let Some(ref cur) = self.current_pose {
                let dur = if vcam.blend_in.duration > 0.0 {
                    vcam.blend_in.duration
                } else {
                    brain_cfg.default_blend.duration
                };
                if dur > 1e-4 {
                    self.blend = Some(ActiveBlend {
                        from_pose: cur.clone(),
                        elapsed: 0.0,
                        duration: dur,
                        easing: vcam.blend_in.easing,
                    });
                } else {
                    self.blend = None;
                }
            }
            self.active_vcam = Some(*cam_id);
        }

        // 2. Evaluate target VirtualCamera pose (Body + Aim or External)
        let mut target_pose = self.eval_single_vcam(*cam_id, vcam, dt, world);

        // 3. Apply smooth ease blend from previous camera pose if transitioning
        if let Some(mut b) = self.blend.take() {
            b.elapsed += dt;
            let raw_t = if b.duration > 1e-5 {
                (b.elapsed / b.duration).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let w = b.easing.eval(raw_t);
            target_pose = b.from_pose.lerp(&target_pose, w);
            if raw_t < 1.0 {
                self.blend = Some(b);
            }
        }

        // 4. Apply multi-layer Trauma / Perlin-style shake (position + roll)
        let profile = vcam.noise.as_ref().unwrap_or(&self.noise_profile);
        if self.trauma > 1e-4 {
            let shake = self.trauma * self.trauma;
            let t = self.shake_time * profile.frequency_hz;
            let nx = (t * 1.13).sin() * 0.6 + (t * 2.71 + 1.4).sin() * 0.4;
            let ny = (t * 1.37 + 0.8).cos() * 0.6 + (t * 3.17).sin() * 0.4;
            let nz = (t * 0.91 + 2.1).sin() * 0.5 + (t * 2.23 + 0.5).cos() * 0.5;
            let nr = (t * 1.61 + 0.3).sin() * 0.65 + (t * 3.43).cos() * 0.35;
            let off = Vec3::new(nx, ny, nz) * (profile.amplitude_pos * shake);
            target_pose.eye = (Vec3::from(target_pose.eye) + off).to_array();
            target_pose.target = (Vec3::from(target_pose.target) + off * 0.55).to_array();
            target_pose.roll_deg += nr * profile.amplitude_roll_deg * shake;
        }

        self.last_telemetry = Some(CameraDebugTelemetry {
            active_vcam_id: Some(*cam_id),
            active_vcam_name: cam_name.clone(),
            is_blending: self.is_blending(),
            blend_progress: self.blend_progress(),
            eye: target_pose.eye,
            target: target_pose.target,
            fov_y_deg: target_pose.fov_y_deg,
            roll_deg: target_pose.roll_deg,
            trauma: self.trauma,
        });
        self.current_pose = Some(target_pose.clone());
        Some(target_pose)
    }

    fn eval_single_vcam(
        &mut self,
        cam_id: u64,
        vcam: &VirtualCameraComp,
        dt: f32,
        world: &CameraWorldInput<'_>,
    ) -> ResolvedCameraPose {
        let cam_mat = world
            .entity_transforms
            .get(&cam_id)
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        let cam_pos = cam_mat.transform_point3(Vec3::ZERO);
        let cam_fwd = (-cam_mat.z_axis.truncate()).normalize_or_zero();
        let cam_fwd = if cam_fwd.length_squared() > 0.25 {
            cam_fwd
        } else {
            Vec3::NEG_Z
        };

        let st = self.per_cam.entry(cam_id).or_default();

        // Fast-path: externally supplied pose (`CameraBodyMode::External`).
        if matches!(vcam.body, CameraBodyMode::External) {
            if let Some(ext) = world.external_poses.get(&cam_id) {
                let eye = Vec3::from(ext.eye);
                let target = Vec3::from(ext.target);
                if eye.is_finite() && target.is_finite() {
                    st.eye = Some(eye);
                    st.target = Some(target);
                    let fov_y_deg = ext
                        .fov_y_deg
                        .filter(|v| v.is_finite())
                        .unwrap_or(vcam.lens.fov_y_deg)
                        .clamp(10.0, 140.0);
                    let roll_deg = ext
                        .roll_deg
                        .filter(|v| v.is_finite())
                        .unwrap_or(vcam.lens.roll_deg)
                        .clamp(-180.0, 180.0);
                    return ResolvedCameraPose {
                        eye: eye.to_array(),
                        target: target.to_array(),
                        fov_y_deg,
                        ortho_half_height: vcam.lens.ortho_half_height,
                        near: vcam.lens.near,
                        far: vcam.lens.far,
                        roll_deg,
                        projection: vcam.lens.projection,
                        pixel_snap: vcam.lens.pixel_snap,
                    };
                }
            }
        }

        let mut extra_bank_deg = 0.0f32;

        // A. Body evaluation -> desired eye position
        let desired_eye = match &vcam.body {
            CameraBodyMode::Fixed | CameraBodyMode::External => cam_pos,
            CameraBodyMode::FollowTarget {
                target_entity,
                offset,
                damping,
                world_space_offset,
            } => {
                if let Some(&target_mat) = world.entity_transforms.get(target_entity) {
                    let generation = world
                        .entity_generations
                        .get(target_entity)
                        .copied()
                        .unwrap_or(0);
                    if st.bound_body_target != Some((*target_entity, generation)) {
                        st.eye = None;
                        st.bound_body_target = Some((*target_entity, generation));
                    }
                    let tpos = target_mat.transform_point3(Vec3::ZERO);
                    let off = Vec3::from(*offset);
                    let goal = if *world_space_offset {
                        tpos + off
                    } else {
                        target_mat.transform_point3(off)
                    };
                    if let Some(prev) = st.eye {
                        if dt > 0.0 {
                            Vec3::new(
                                damp_scalar(prev.x, goal.x, damping[0], dt),
                                damp_scalar(prev.y, goal.y, damping[1], dt),
                                damp_scalar(prev.z, goal.z, damping[2], dt),
                            )
                        } else {
                            goal
                        }
                    } else {
                        goal
                    }
                } else {
                    // Target despawned/missing: freeze last valid eye or fall back to VCam transform (never world origin).
                    st.eye.unwrap_or(cam_pos)
                }
            }
            CameraBodyMode::DollyOnSpline {
                spline_entity,
                path_t,
                auto_dolly_target,
                damping,
                apply_spline_bank,
            } => {
                if let Some((sp_mat, lut)) = world.splines.get(spline_entity) {
                    let goal_t = if let Some(tid) = auto_dolly_target {
                        if let Some(tm) = world.entity_transforms.get(tid) {
                            let wpos = tm.transform_point3(Vec3::ZERO);
                            let inv = if sp_mat.determinant().abs() > 1e-8 {
                                sp_mat.inverse()
                            } else {
                                Mat4::IDENTITY
                            };
                            lut.closest_point(inv.transform_point3(wpos)).t
                        } else {
                            st.dolly_t.unwrap_or(*path_t)
                        }
                    } else {
                        *path_t
                    }
                    .clamp(0.0, 1.0);
                    let cur_t = match st.dolly_t {
                        Some(pt) if dt > 0.0 && *damping > 0.0 => {
                            damp_scalar(pt, goal_t, *damping, dt)
                        }
                        _ => goal_t,
                    };
                    st.dolly_t = Some(cur_t);
                    let sample = lut.sample_normalized(cur_t).transform_world(*sp_mat);
                    if *apply_spline_bank {
                        extra_bank_deg = sample.bank_deg;
                    }
                    Vec3::from(sample.pos)
                } else {
                    st.eye.unwrap_or(cam_pos)
                }
            }
        };
        st.eye = Some(desired_eye);

        // B. Aim evaluation -> desired look-at target (with dead-zone / soft-zone)
        let desired_target = match &vcam.aim {
            CameraAimMode::SameAsTransform => desired_eye + cam_fwd * 6.0,
            CameraAimMode::LookAtTarget {
                target_entity,
                offset,
                dead_zone,
                soft_zone,
                damping,
            } => {
                if let Some(&target_mat) = world.entity_transforms.get(target_entity) {
                    let generation = world
                        .entity_generations
                        .get(target_entity)
                        .copied()
                        .unwrap_or(0);
                    if st.bound_aim_target != Some((*target_entity, generation)) {
                        st.target = None;
                        st.bound_aim_target = Some((*target_entity, generation));
                    }
                    let raw_goal = target_mat.transform_point3(Vec3::ZERO) + Vec3::from(*offset);
                    if let Some(prev_t) = st.target {
                        if dt > 0.0 {
                            // Compute angular offset in screen-like right/up plane relative to dead_zone / soft_zone
                            let to_prev = (prev_t - desired_eye).normalize_or_zero();
                            let dist = (raw_goal - desired_eye).length().max(0.25);
                            let right = to_prev.cross(Vec3::Y).normalize_or_zero();
                            let up = right.cross(to_prev).normalize_or_zero();
                            let delta = raw_goal - prev_t;
                            let half_h = (vcam.lens.fov_y_deg.to_radians() * 0.5).tan() * dist;
                            let norm = Vec2::new(
                                delta.dot(right) / half_h.max(0.2),
                                delta.dot(up) / half_h.max(0.2),
                            );
                            let dx =
                                soft_dead_zone_factor(norm.x.abs(), dead_zone[0], soft_zone[0]);
                            let dy =
                                soft_dead_zone_factor(norm.y.abs(), dead_zone[1], soft_zone[1]);
                            let factor = dx.max(dy);
                            if factor <= 1e-4 {
                                prev_t
                            } else {
                                let eff_damp = (*damping).max(0.1) * (0.35 + 1.65 * factor);
                                prev_t.lerp(raw_goal, 1.0 - (-eff_damp * dt).exp())
                            }
                        } else {
                            raw_goal
                        }
                    } else {
                        raw_goal
                    }
                } else {
                    // Target despawned/missing: freeze last valid target or look forward from VCam.
                    st.target.unwrap_or(desired_eye + cam_fwd * 6.0)
                }
            }
        };
        st.target = Some(desired_target);

        ResolvedCameraPose {
            eye: desired_eye.to_array(),
            target: desired_target.to_array(),
            fov_y_deg: vcam.lens.fov_y_deg,
            ortho_half_height: vcam.lens.ortho_half_height,
            near: vcam.lens.near,
            far: vcam.lens.far,
            roll_deg: vcam.lens.roll_deg + extra_bank_deg,
            projection: vcam.lens.projection,
            pixel_snap: vcam.lens.pixel_snap,
        }
    }
}

fn damp_scalar(current: f32, target: f32, speed: f32, dt: f32) -> f32 {
    if speed <= 0.0 || dt <= 0.0 {
        return target;
    }
    let alpha = 1.0 - (-speed * dt).exp();
    current + (target - current) * alpha
}

fn soft_dead_zone_factor(abs_norm: f32, dead: f32, soft: f32) -> f32 {
    let d = dead.clamp(0.0, 0.9);
    let s = soft.max(d + 0.01);
    if abs_norm <= d {
        0.0
    } else if abs_norm >= s {
        1.0
    } else {
        (abs_norm - d) / (s - d)
    }
}
