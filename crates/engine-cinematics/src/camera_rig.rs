//! Cinemachine-style Virtual Camera Stack (`VirtualCameraComp`, `CameraBrainComp`, `CameraBrainRuntime`).
//! Supports priority arbitration, smooth Easing blend (pose/FOV/ortho/roll), damped follow,
//! Dolly-on-Spline rail, LookAt dead/soft-zone framing, SpringArm SDF anti-clipping,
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
    /// Reusable Third-Person Orbit Follow Rig inspired by *A Short Hike* & Unity *Cinemachine*
    /// (Framing Transposer dead-zone/soft-zone + per-axis damping + velocity lookahead +
    /// 3-rig FreeLook pitch-to-distance trajectory + speed/elevation pull-back + SpringArm).
    ThirdPersonOrbit {
        target_entity: u64,
        /// World-space vertical/local offset from target's foot origin to the orbit pivot (e.g. `[0.0, 0.90, 0.0]`).
        #[serde(default = "default_tp_pivot_offset")]
        pivot_offset: [f32; 3],
        /// Horizontal orbit yaw in degrees (`0.0` = camera behind `-Z`, looking toward `+Z`).
        #[serde(default)]
        yaw_deg: f32,
        /// Vertical orbit pitch above horizontal in degrees (`26.0` = scenic *A Short Hike* framing).
        #[serde(default = "default_tp_pitch")]
        pitch_deg: f32,
        /// Base boom arm distance from pivot in meters (`8.5` = airy, readable third-person distance).
        #[serde(default = "default_tp_distance")]
        distance: f32,
        #[serde(default = "default_tp_min_distance")]
        min_distance: f32,
        #[serde(default = "default_tp_max_distance")]
        max_distance: f32,
        #[serde(default = "default_tp_min_pitch")]
        min_pitch_deg: f32,
        #[serde(default = "default_tp_max_pitch")]
        max_pitch_deg: f32,
        /// Degrees of orbit rotation per mouse pixel.
        #[serde(default = "default_tp_mouse_sens")]
        mouse_sensitivity: f32,
        /// Meters of zoom per mouse scroll wheel notch.
        #[serde(default = "default_tp_zoom_speed")]
        zoom_speed: f32,
        /// Legacy uniform follow damping multiplier (`0.0` = instant rigid lock, `>0` scales `damping_xyz`).
        #[serde(default = "default_tp_follow_damping")]
        follow_damping: f32,
        /// Horizontal right-shoulder framing offset in meters (`0.0` = centered like *A Short Hike*).
        #[serde(default)]
        shoulder_offset: f32,
        /// When cursor is unlocked, require holding right mouse button (RMB) to orbit so LMB stays free for gameplay actions.
        #[serde(default = "default_true")]
        orbit_requires_rmb: bool,
        /// Cinemachine Framing Transposer per-axis damping `[right, up, forward]` (soft vertical Y avoids hop sickness!).
        #[serde(default = "default_tp_damping_xyz")]
        damping_xyz: [f32; 3],
        /// Cinemachine Dead Zone half-extents `[x, y, z]` in meters where small target motion does not pull camera.
        #[serde(default = "default_tp_dead_zone")]
        dead_zone_size: [f32; 3],
        /// Cinemachine Soft Zone half-extents `[x, y, z]` in meters; target is softly clamped inside this box.
        #[serde(default = "default_tp_soft_zone")]
        soft_zone_size: [f32; 3],
        /// Cinemachine velocity Lookahead time in seconds (camera leads ahead in travel direction).
        #[serde(default = "default_tp_lookahead_time")]
        lookahead_time: f32,
        /// Lookahead exponential smoothing speed (higher = snappier lead, lower = silkier turns).
        #[serde(default = "default_tp_lookahead_smooth")]
        lookahead_smoothing: f32,
        /// Ignore vertical velocity when computing lookahead so jumps don't tilt the view.
        #[serde(default = "default_true")]
        lookahead_ignore_y: bool,
        /// Cinemachine FreeLook Top-Rig distance multiplier when pitched high (opens scenic vista like *A Short Hike*).
        #[serde(default = "default_tp_rig_top_scale")]
        rig_top_scale: f32,
        /// Cinemachine FreeLook Bottom-Rig distance multiplier when pitched low (intimate low-angle framing).
        #[serde(default = "default_tp_rig_bottom_scale")]
        rig_bottom_scale: f32,
        /// Extra boom pull-back meters when sprinting at high speed (*A Short Hike* dynamic breathing).
        #[serde(default = "default_tp_speed_zoom_out")]
        speed_zoom_out: f32,
        /// Extra FOV degrees added smoothly at top sprint speed.
        #[serde(default = "default_tp_speed_fov_boost")]
        speed_fov_boost: f32,
        /// Extra distance meters pulled back per meter of target elevation above ground (`y > 0`).
        #[serde(default = "default_tp_elevation_pull_back")]
        elevation_pull_back: f32,
        /// Optional gentle yaw auto-align behind character movement when RMB is not held (`0.0` = pure manual orbit).
        #[serde(default)]
        auto_align_strength: f32,
    },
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
fn default_tp_pivot_offset() -> [f32; 3] {
    [0.0, 0.85, 0.0]
}
fn default_tp_pitch() -> f32 {
    26.0
}
fn default_tp_distance() -> f32 {
    8.5
}
fn default_tp_min_distance() -> f32 {
    3.4
}
fn default_tp_max_distance() -> f32 {
    22.0
}
fn default_tp_min_pitch() -> f32 {
    -6.0
}
fn default_tp_max_pitch() -> f32 {
    66.0
}
fn default_tp_mouse_sens() -> f32 {
    0.24
}
fn default_tp_zoom_speed() -> f32 {
    0.75
}
fn default_tp_follow_damping() -> f32 {
    8.0
}
fn default_tp_damping_xyz() -> [f32; 3] {
    [6.5, 3.0, 6.5]
}
fn default_tp_dead_zone() -> [f32; 3] {
    [0.42, 0.50, 0.42]
}
fn default_tp_soft_zone() -> [f32; 3] {
    [1.65, 1.75, 1.65]
}
fn default_tp_lookahead_time() -> f32 {
    0.36
}
fn default_tp_lookahead_smooth() -> f32 {
    5.0
}
fn default_tp_rig_top_scale() -> f32 {
    1.26
}
fn default_tp_rig_bottom_scale() -> f32 {
    0.76
}
fn default_tp_speed_zoom_out() -> f32 {
    1.9
}
fn default_tp_speed_fov_boost() -> f32 {
    4.5
}
fn default_tp_elevation_pull_back() -> f32 {
    0.45
}

impl CameraBodyMode {
    /// Construct a spacious, scenic *A Short Hike* + Unity *Cinemachine* `ThirdPersonOrbit` rig.
    pub fn third_person_short_hike(target_entity: u64) -> Self {
        Self::ThirdPersonOrbit {
            target_entity,
            pivot_offset: default_tp_pivot_offset(),
            yaw_deg: 0.0,
            pitch_deg: default_tp_pitch(),
            distance: default_tp_distance(),
            min_distance: default_tp_min_distance(),
            max_distance: default_tp_max_distance(),
            min_pitch_deg: default_tp_min_pitch(),
            max_pitch_deg: default_tp_max_pitch(),
            mouse_sensitivity: default_tp_mouse_sens(),
            zoom_speed: default_tp_zoom_speed(),
            follow_damping: default_tp_follow_damping(),
            shoulder_offset: 0.0,
            orbit_requires_rmb: true,
            damping_xyz: default_tp_damping_xyz(),
            dead_zone_size: default_tp_dead_zone(),
            soft_zone_size: default_tp_soft_zone(),
            lookahead_time: default_tp_lookahead_time(),
            lookahead_smoothing: default_tp_lookahead_smooth(),
            lookahead_ignore_y: true,
            rig_top_scale: default_tp_rig_top_scale(),
            rig_bottom_scale: default_tp_rig_bottom_scale(),
            speed_zoom_out: default_tp_speed_zoom_out(),
            speed_fov_boost: default_tp_speed_fov_boost(),
            elevation_pull_back: default_tp_elevation_pull_back(),
            auto_align_strength: 0.0,
        }
    }

    /// Construct a *Genshin Impact*-inspired free mouse-follow action-adventure `ThirdPersonOrbit` rig:
    /// free mouse orbit (`orbit_requires_rmb: false`), tight horizontal tracking with soft vertical jump
    /// cushioning, smooth scroll zoom, subtle sprint breathing, and gentle non-fighting lateral auto-follow.
    pub fn third_person_genshin(target_entity: u64) -> Self {
        Self::ThirdPersonOrbit {
            target_entity,
            pivot_offset: [0.0, 1.18, 0.0],
            yaw_deg: 0.0,
            pitch_deg: 15.0,
            distance: 5.8,
            min_distance: 2.2,
            max_distance: 11.5,
            min_pitch_deg: -18.0,
            max_pitch_deg: 74.0,
            mouse_sensitivity: 0.18,
            zoom_speed: 0.65,
            follow_damping: 10.0,
            shoulder_offset: 0.0,
            orbit_requires_rmb: false,
            damping_xyz: [16.0, 5.5, 16.0],
            dead_zone_size: [0.04, 0.16, 0.04],
            soft_zone_size: [0.45, 0.72, 0.45],
            lookahead_time: 0.08,
            lookahead_smoothing: 6.5,
            lookahead_ignore_y: true,
            rig_top_scale: 1.16,
            rig_bottom_scale: 0.80,
            speed_zoom_out: 0.65,
            speed_fov_boost: 4.0,
            elevation_pull_back: 0.06,
            auto_align_strength: 1.35,
        }
    }

    /// Evaluate the 3-rig Cinemachine FreeLook pitch-to-distance multiplier (`Bottom -> Mid -> Top`).
    pub fn eval_rig_distance_scale(
        pitch_deg: f32,
        min_pitch_deg: f32,
        max_pitch_deg: f32,
        bot_scale: f32,
        top_scale: f32,
    ) -> f32 {
        let span = (max_pitch_deg - min_pitch_deg).max(1.0);
        let u = ((pitch_deg - min_pitch_deg) / span).clamp(0.0, 1.0);
        let omt = 1.0 - u;
        (omt * omt * bot_scale + 2.0 * omt * u * 1.0 + u * u * top_scale).clamp(0.45, 2.5)
    }
    /// Apply mouse orbit delta `(dx, dy)` in pixels and scroll wheel `wheel_delta` to `ThirdPersonOrbit`.
    pub fn apply_third_person_input(&mut self, dx: f32, dy: f32, wheel_delta: f32) -> bool {
        if let Self::ThirdPersonOrbit {
            yaw_deg,
            pitch_deg,
            distance,
            min_distance,
            max_distance,
            min_pitch_deg,
            max_pitch_deg,
            mouse_sensitivity,
            zoom_speed,
            ..
        } = self
        {
            let mut changed = false;
            if dx.is_finite() && dx.abs() > 1e-4 {
                *yaw_deg = (*yaw_deg - dx * *mouse_sensitivity).rem_euclid(360.0);
                changed = true;
            }
            if dy.is_finite() && dy.abs() > 1e-4 {
                let lo = (*min_pitch_deg).min(*max_pitch_deg).clamp(-80.0, 85.0);
                let hi = (*max_pitch_deg).max(lo + 1.0).clamp(-75.0, 88.0);
                *pitch_deg = (*pitch_deg + dy * *mouse_sensitivity).clamp(lo, hi);
                changed = true;
            }
            if wheel_delta.is_finite() && wheel_delta.abs() > 1e-4 {
                let lo_d = (*min_distance).clamp(0.4, 50.0);
                let hi_d = (*max_distance).max(lo_d + 0.1).clamp(0.5, 100.0);
                *distance = (*distance - wheel_delta * *zoom_speed).clamp(lo_d, hi_d);
                changed = true;
            }
            changed
        } else {
            false
        }
    }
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

/// SpringArm obstacle-avoidance configuration (fast pull-in, damped return).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpringArmConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_probe_radius")]
    pub probe_radius: f32,
    #[serde(default = "default_min_dist")]
    pub min_dist: f32,
    #[serde(default = "default_pull_in")]
    pub pull_in_speed: f32,
    #[serde(default = "default_return_speed")]
    pub return_speed: f32,
}

fn default_probe_radius() -> f32 {
    0.22
}
fn default_min_dist() -> f32 {
    0.65
}
fn default_pull_in() -> f32 {
    28.0
}
fn default_return_speed() -> f32 {
    5.5
}

impl Default for SpringArmConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            probe_radius: default_probe_radius(),
            min_dist: default_min_dist(),
            pull_in_speed: default_pull_in(),
            return_speed: default_return_speed(),
        }
    }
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
    pub spring_arm: Option<SpringArmConfig>,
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
            spring_arm: None,
            blend_in: CameraBlendDef::default(),
            noise: None,
        }
    }
}

impl VirtualCameraComp {
    pub fn sanitize(&mut self) {
        self.lens.sanitize();
        if let Some(ref mut sa) = self.spring_arm {
            sa.probe_radius = sa.probe_radius.clamp(0.05, 2.0);
            sa.min_dist = sa.min_dist.clamp(0.15, 20.0);
            sa.pull_in_speed = sa.pull_in_speed.clamp(1.0, 120.0);
            sa.return_speed = sa.return_speed.clamp(0.5, 60.0);
        }
        self.blend_in.duration = if self.blend_in.duration.is_finite() {
            self.blend_in.duration.clamp(0.0, 20.0)
        } else {
            default_blend_dur()
        };
        if let CameraBodyMode::ThirdPersonOrbit {
            yaw_deg,
            pitch_deg,
            distance,
            min_distance,
            max_distance,
            min_pitch_deg,
            max_pitch_deg,
            mouse_sensitivity,
            zoom_speed,
            follow_damping,
            shoulder_offset,
            damping_xyz,
            dead_zone_size,
            soft_zone_size,
            lookahead_time,
            lookahead_smoothing,
            rig_top_scale,
            rig_bottom_scale,
            speed_zoom_out,
            speed_fov_boost,
            elevation_pull_back,
            auto_align_strength,
            ..
        } = &mut self.body
        {
            *min_distance = if min_distance.is_finite() {
                min_distance.clamp(0.4, 50.0)
            } else {
                default_tp_min_distance()
            };
            *max_distance = if max_distance.is_finite() {
                max_distance.clamp(*min_distance + 0.1, 100.0)
            } else {
                default_tp_max_distance().max(*min_distance + 0.1)
            };
            *distance = if distance.is_finite() {
                distance.clamp(*min_distance, *max_distance)
            } else {
                default_tp_distance().clamp(*min_distance, *max_distance)
            };
            *min_pitch_deg = if min_pitch_deg.is_finite() {
                min_pitch_deg.clamp(-80.0, 80.0)
            } else {
                default_tp_min_pitch()
            };
            *max_pitch_deg = if max_pitch_deg.is_finite() {
                max_pitch_deg.clamp(*min_pitch_deg + 1.0, 88.0)
            } else {
                default_tp_max_pitch().max(*min_pitch_deg + 1.0)
            };
            *pitch_deg = if pitch_deg.is_finite() {
                pitch_deg.clamp(*min_pitch_deg, *max_pitch_deg)
            } else {
                default_tp_pitch().clamp(*min_pitch_deg, *max_pitch_deg)
            };
            *yaw_deg = if yaw_deg.is_finite() {
                yaw_deg.rem_euclid(360.0)
            } else {
                0.0
            };
            *mouse_sensitivity = if mouse_sensitivity.is_finite() {
                mouse_sensitivity.clamp(0.02, 4.0)
            } else {
                default_tp_mouse_sens()
            };
            *zoom_speed = if zoom_speed.is_finite() {
                zoom_speed.clamp(0.0, 5.0)
            } else {
                default_tp_zoom_speed()
            };
            *follow_damping = if follow_damping.is_finite() {
                follow_damping.clamp(0.0, 60.0)
            } else {
                default_tp_follow_damping()
            };
            *shoulder_offset = if shoulder_offset.is_finite() {
                shoulder_offset.clamp(-4.0, 4.0)
            } else {
                0.0
            };
            for i in 0..3 {
                damping_xyz[i] = if damping_xyz[i].is_finite() {
                    damping_xyz[i].clamp(0.0, 60.0)
                } else {
                    default_tp_damping_xyz()[i]
                };
                dead_zone_size[i] = if dead_zone_size[i].is_finite() {
                    dead_zone_size[i].clamp(0.0, 8.0)
                } else {
                    default_tp_dead_zone()[i]
                };
                soft_zone_size[i] = if soft_zone_size[i].is_finite() {
                    soft_zone_size[i].clamp(dead_zone_size[i] + 0.05, 16.0)
                } else {
                    default_tp_soft_zone()[i].max(dead_zone_size[i] + 0.05)
                };
            }
            *lookahead_time = if lookahead_time.is_finite() {
                lookahead_time.clamp(0.0, 2.5)
            } else {
                default_tp_lookahead_time()
            };
            *lookahead_smoothing = if lookahead_smoothing.is_finite() {
                lookahead_smoothing.clamp(0.5, 40.0)
            } else {
                default_tp_lookahead_smooth()
            };
            *rig_top_scale = if rig_top_scale.is_finite() {
                rig_top_scale.clamp(0.5, 2.5)
            } else {
                default_tp_rig_top_scale()
            };
            *rig_bottom_scale = if rig_bottom_scale.is_finite() {
                rig_bottom_scale.clamp(0.45, 2.0)
            } else {
                default_tp_rig_bottom_scale()
            };
            *speed_zoom_out = if speed_zoom_out.is_finite() {
                speed_zoom_out.clamp(0.0, 12.0)
            } else {
                default_tp_speed_zoom_out()
            };
            *speed_fov_boost = if speed_fov_boost.is_finite() {
                speed_fov_boost.clamp(0.0, 30.0)
            } else {
                default_tp_speed_fov_boost()
            };
            *elevation_pull_back = if elevation_pull_back.is_finite() {
                elevation_pull_back.clamp(0.0, 3.0)
            } else {
                default_tp_elevation_pull_back()
            };
            *auto_align_strength = if auto_align_strength.is_finite() {
                auto_align_strength.clamp(0.0, 6.0)
            } else {
                0.0
            };
        }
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
    /// True if SpringArm pulled the camera closer than desired to avoid clipping an obstacle.
    pub spring_arm_clipped: bool,
    pub spring_arm_distance: f32,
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
            spring_arm_clipped: false,
            spring_arm_distance: 6.5,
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
            spring_arm_clipped: false,
            spring_arm_distance: cam.distance,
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
            spring_arm_clipped: other.spring_arm_clipped,
            spring_arm_distance: eye.distance(target).max(0.05),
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
    pub splines: &'a HashMap<u64, (Mat4, ArcLengthLut)>,
    pub virtual_cameras: &'a [(u64, String, VirtualCameraComp)],
    /// Deterministic obstacle raycast `(origin, dir, max_dist, probe_radius, ignore_entity) -> Option<hit_dist>`.
    pub spring_arm_probe: &'a dyn Fn(Vec3, Vec3, f32, f32, Option<u64>) -> Option<f32>,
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

/// Live Cinemachine / *A Short Hike* telemetry snapshot emitted every frame for Studio 3D trajectory
/// gizmos, RunTime Game Window Guides (Dead Zone / Soft Zone / Lookahead), and live tuning overlays.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraDebugTelemetry {
    pub active_vcam_id: u64,
    pub active_vcam_name: String,
    pub is_third_person: bool,
    pub is_blending: bool,
    pub blend_progress: f32,
    pub raw_pivot: [f32; 3],
    pub damped_pivot: [f32; 3],
    pub lookahead_offset: [f32; 3],
    pub aim_pivot: [f32; 3],
    pub desired_eye: [f32; 3],
    pub final_eye: [f32; 3],
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub min_pitch_deg: f32,
    pub max_pitch_deg: f32,
    pub base_distance: f32,
    pub effective_distance: f32,
    pub effective_fov_deg: f32,
    pub rig_scale: f32,
    pub rig_top_scale: f32,
    pub rig_bottom_scale: f32,
    pub dynamic_zoom: f32,
    pub target_speed: f32,
    pub dead_zone_size: [f32; 3],
    pub soft_zone_size: [f32; 3],
    /// Normalized violation metric (`0.0` = strictly inside dead zone, `0..=1` = inside soft zone, `>1` = clamped).
    pub zone_violation: f32,
    pub spring_arm_clipped: bool,
    pub spring_arm_distance: f32,
}

#[derive(Clone, Debug, Default)]
struct PerCamDampState {
    eye: Option<Vec3>,
    target: Option<Vec3>,
    pivot: Option<Vec3>,
    last_raw_pivot: Option<Vec3>,
    smooth_velocity: Vec3,
    lookahead: Vec3,
    smooth_yaw_deg: Option<f32>,
    smooth_pitch_deg: Option<f32>,
    smooth_distance: Option<f32>,
    dynamic_zoom: f32,
    dynamic_fov: f32,
    spring_dist: Option<f32>,
    spring_hold_timer: f32,
    spring_return_vel: f32,
    spring_obstructed_active: bool,
    dolly_t: Option<f32>,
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
    /// Live Cinemachine telemetry from the most recent `step()` call (for Scene 3D gizmos & RunTime Guides).
    pub last_telemetry: Option<CameraDebugTelemetry>,
    /// Recent camera eye positions forming a live 3D trajectory ribbon in Scene debug mode.
    pub recent_eye_trail: Vec<[f32; 3]>,
    blend: Option<ActiveBlend>,
    per_cam: HashMap<u64, PerCamDampState>,
    /// Multi-layer trauma `[0, 1]` producing Perlin/sinusoidal pos + roll shake.
    pub trauma: f32,
    pub shake_time: f32,
    pub noise_profile: CameraNoiseProfile,
    /// Seconds elapsed since the user last moved the mouse to orbit the third-person camera
    /// (drives Genshin-style non-fighting auto-align grace delay).
    pub tp_mouse_idle_sec: f32,
}

impl CameraBrainRuntime {
    pub fn reset(&mut self) {
        self.active_vcam = None;
        self.forced_vcam = None;
        self.current_pose = None;
        self.last_telemetry = None;
        self.recent_eye_trail.clear();
        self.blend = None;
        self.per_cam.clear();
        self.trauma = 0.0;
        self.shake_time = 0.0;
        self.tp_mouse_idle_sec = 0.0;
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
            return None;
        }

        // 1. Select highest-priority active virtual camera (or forced Sequencer/CLI camera)
        let chosen = if let Some(fid) = self.forced_vcam {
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
        })?;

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

        // 2. Evaluate target VirtualCamera pose (Body + Aim + SpringArm) + live Cinemachine telemetry
        let (mut target_pose, mut telemetry) = self.eval_single_vcam(*cam_id, cam_name, vcam, dt, world);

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
            telemetry.is_blending = raw_t < 1.0;
            telemetry.blend_progress = raw_t;
            if raw_t < 1.0 {
                self.blend = Some(b);
            }
        } else {
            telemetry.is_blending = false;
            telemetry.blend_progress = 1.0;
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

        telemetry.final_eye = target_pose.eye;
        telemetry.effective_fov_deg = target_pose.fov_y_deg;
        if dt > 0.0 {
            let should_push = self
                .recent_eye_trail
                .last()
                .map(|p| Vec3::from(*p).distance_squared(Vec3::from(target_pose.eye)) > 0.025)
                .unwrap_or(true);
            if should_push {
                self.recent_eye_trail.push(target_pose.eye);
                if self.recent_eye_trail.len() > 96 {
                    let excess = self.recent_eye_trail.len() - 96;
                    self.recent_eye_trail.drain(0..excess);
                }
            }
        }
        self.last_telemetry = Some(telemetry);
        self.current_pose = Some(target_pose.clone());
        Some(target_pose)
    }

    fn eval_single_vcam(
        &mut self,
        cam_id: u64,
        cam_name: &str,
        vcam: &VirtualCameraComp,
        dt: f32,
        world: &CameraWorldInput<'_>,
    ) -> (ResolvedCameraPose, CameraDebugTelemetry) {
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
        let mut extra_bank_deg = 0.0f32;
        let mut extra_fov_deg = 0.0f32;
        let mut third_person_aim_pivot: Option<Vec3> = None;
        let mut third_person_raw_anchor: Option<Vec3> = None;
        let mut telemetry = CameraDebugTelemetry {
            active_vcam_id: cam_id,
            active_vcam_name: cam_name.to_string(),
            effective_fov_deg: vcam.lens.fov_y_deg,
            rig_scale: 1.0,
            rig_top_scale: 1.0,
            rig_bottom_scale: 1.0,
            ..Default::default()
        };

        // A. Body evaluation -> desired eye position
        let desired_eye = match &vcam.body {
            CameraBodyMode::Fixed => cam_pos,
            CameraBodyMode::FollowTarget {
                target_entity,
                offset,
                damping,
                world_space_offset,
            } => {
                let target_mat = world
                    .entity_transforms
                    .get(target_entity)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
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
                            *path_t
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
                    cam_pos
                }
            }
            CameraBodyMode::ThirdPersonOrbit {
                target_entity,
                pivot_offset,
                yaw_deg,
                pitch_deg,
                distance,
                min_distance,
                max_distance,
                min_pitch_deg,
                max_pitch_deg,
                follow_damping,
                shoulder_offset,
                damping_xyz,
                dead_zone_size,
                soft_zone_size,
                lookahead_time,
                lookahead_smoothing,
                lookahead_ignore_y,
                rig_top_scale,
                rig_bottom_scale,
                speed_zoom_out,
                speed_fov_boost,
                elevation_pull_back,
                ..
            } => {
                let target_mat = world
                    .entity_transforms
                    .get(target_entity)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
                let target_origin = target_mat.transform_point3(Vec3::ZERO);
                let raw_pivot = target_origin + Vec3::from(*pivot_offset);

                // 1. Target velocity estimation & Cinemachine Lookahead
                let inst_vel = match st.last_raw_pivot {
                    Some(prev_raw) if dt > 1e-4 => {
                        let v = (raw_pivot - prev_raw) / dt;
                        if v.length_squared() < 900.0 { v } else { Vec3::ZERO }
                    }
                    _ => Vec3::ZERO,
                };
                st.last_raw_pivot = Some(raw_pivot);
                if dt > 0.0 {
                    st.smooth_velocity = Vec3::new(
                        damp_scalar(st.smooth_velocity.x, inst_vel.x, 8.0, dt),
                        damp_scalar(st.smooth_velocity.y, inst_vel.y, 8.0, dt),
                        damp_scalar(st.smooth_velocity.z, inst_vel.z, 8.0, dt),
                    );
                } else {
                    st.smooth_velocity = Vec3::ZERO;
                }
                let vel_for_la = if *lookahead_ignore_y {
                    Vec3::new(st.smooth_velocity.x, 0.0, st.smooth_velocity.z)
                } else {
                    st.smooth_velocity
                };
                let mut desired_la = vel_for_la * lookahead_time.max(0.0);
                let la_len = desired_la.length();
                if la_len > 4.5 {
                    desired_la *= 4.5 / la_len;
                }
                if dt > 0.0 {
                    let la_spd = lookahead_smoothing.max(0.5);
                    st.lookahead = Vec3::new(
                        damp_scalar(st.lookahead.x, desired_la.x, la_spd, dt),
                        damp_scalar(st.lookahead.y, desired_la.y, la_spd, dt),
                        damp_scalar(st.lookahead.z, desired_la.z, la_spd, dt),
                    );
                } else {
                    st.lookahead = Vec3::ZERO;
                }

                // Smooth mouse orbit yaw/pitch micro-damping & silky scroll-wheel zoom (Genshin feel).
                // Snaps instantaneously when `dt == 0` or `follow_damping <= 0` (Edit preview / rigid tests).
                let target_yaw_deg = yaw_deg.rem_euclid(360.0);
                let target_pitch_deg = pitch_deg.clamp(-80.0, 85.0);
                let target_dist = *distance;
                let (eff_yaw_deg, eff_pitch_deg, eff_base_dist) = if dt > 0.0 && *follow_damping > 0.0 {
                    let sy = match st.smooth_yaw_deg {
                        Some(prev) => damp_angle_deg(prev, target_yaw_deg, 28.0, dt),
                        None => target_yaw_deg,
                    };
                    let sp = match st.smooth_pitch_deg {
                        Some(prev) => damp_scalar(prev, target_pitch_deg, 28.0, dt),
                        None => target_pitch_deg,
                    };
                    let sd = match st.smooth_distance {
                        Some(prev) => damp_scalar(prev, target_dist, 11.0, dt),
                        None => target_dist,
                    };
                    (sy, sp, sd)
                } else {
                    (target_yaw_deg, target_pitch_deg, target_dist)
                };
                st.smooth_yaw_deg = Some(eff_yaw_deg);
                st.smooth_pitch_deg = Some(eff_pitch_deg);
                st.smooth_distance = Some(eff_base_dist);

                let yaw = eff_yaw_deg.to_radians();
                let pitch = eff_pitch_deg.clamp(-80.0, 85.0).to_radians();
                let fwd_xz = Vec3::new(yaw.sin(), 0.0, yaw.cos());
                let cam_right = fwd_xz.cross(Vec3::Y).normalize_or_zero();

                // 2. Unity Cinemachine Framing Transposer: Dead Zone + Soft Zone + Per-Axis Damping
                let goal_pivot = raw_pivot + st.lookahead;
                let mut zone_violation = 0.0f32;
                let pivot = match st.pivot {
                    Some(prev) if dt > 0.0 && *follow_damping > 0.0 => {
                        let delta = goal_pivot - prev;
                        let local = [delta.dot(cam_right), delta.y, delta.dot(fwd_xz)];
                        let mut step_local = [0.0f32; 3];
                        for i in 0..3 {
                            let dz = dead_zone_size[i].max(0.0);
                            let sz = soft_zone_size[i].max(dz + 0.05);
                            let abs_e = local[i].abs();
                            let sign = local[i].signum();
                            if abs_e <= dz {
                                step_local[i] = 0.0;
                            } else {
                                let viol = (abs_e - dz) / (sz - dz);
                                zone_violation = zone_violation.max(viol);
                                // Excess beyond dead zone is damped smoothly; excess beyond soft zone is clamped
                                let excess_beyond_dz = abs_e - dz;
                                let damp_rate = if damping_xyz[i] > 0.0 {
                                    damping_xyz[i] * (*follow_damping / default_tp_follow_damping()).clamp(0.15, 4.0)
                                } else {
                                    *follow_damping
                                };
                                let eff_rate = damp_rate * (0.45 + 1.55 * viol.clamp(0.0, 1.5));
                                let damped_move =
                                    excess_beyond_dz * (1.0 - (-eff_rate * dt).exp());
                                let min_hard_move = (abs_e - sz).max(0.0);
                                step_local[i] = sign * damped_move.max(min_hard_move);
                            }
                        }
                        prev + cam_right * step_local[0]
                            + Vec3::Y * step_local[1]
                            + fwd_xz * step_local[2]
                    }
                    _ => goal_pivot,
                };
                st.pivot = Some(pivot);

                // 3. Cinemachine FreeLook 3-Rig Trajectory + Genshin Dynamic Speed & Low-Angle Pitch Lift
                let rig_scale = CameraBodyMode::eval_rig_distance_scale(
                    eff_pitch_deg,
                    *min_pitch_deg,
                    *max_pitch_deg,
                    *rig_bottom_scale,
                    *rig_top_scale,
                );
                let horiz_speed =
                    Vec3::new(st.smooth_velocity.x, 0.0, st.smooth_velocity.z).length();
                let speed_t = ((horiz_speed - 2.4) / 4.6).clamp(0.0, 1.0);
                let elev_bonus = target_origin.y.max(0.0) * elevation_pull_back.max(0.0);
                let target_dyn_zoom = speed_t * speed_zoom_out.max(0.0) + elev_bonus;
                let target_dyn_fov = speed_t * speed_fov_boost.max(0.0);
                if dt > 0.0 {
                    st.dynamic_zoom = damp_scalar(st.dynamic_zoom, target_dyn_zoom, 3.2, dt);
                    st.dynamic_fov = damp_scalar(st.dynamic_fov, target_dyn_fov, 3.6, dt);
                } else {
                    st.dynamic_zoom = elev_bonus;
                    st.dynamic_fov = 0.0;
                }
                extra_fov_deg = st.dynamic_fov;
                let eff_dist = (eff_base_dist * rig_scale + st.dynamic_zoom)
                    .clamp((*min_distance * 0.7).max(0.5), (*max_distance * 1.4).max(1.0));

                // Genshin low-angle ground-clearance lift: when pitching below horizon (< 0°) to look upward,
                // gently raise look pivot a few centimeters toward head so camera glides smoothly over ground.
                let low_pitch_lift = if *follow_damping > 0.0 && eff_pitch_deg < 0.0 {
                    (-eff_pitch_deg / 20.0).clamp(0.0, 1.0) * 0.24
                } else {
                    0.0
                };
                let aim_pivot = pivot + cam_right * *shoulder_offset + Vec3::Y * low_pitch_lift;
                third_person_aim_pivot = Some(aim_pivot);
                third_person_raw_anchor = Some(raw_pivot + Vec3::Y * low_pitch_lift);
                let arm_dir = Vec3::new(
                    -yaw.sin() * pitch.cos(),
                    pitch.sin(),
                    -yaw.cos() * pitch.cos(),
                );
                let eye = aim_pivot + arm_dir * eff_dist;

                telemetry.is_third_person = true;
                telemetry.raw_pivot = raw_pivot.to_array();
                telemetry.damped_pivot = pivot.to_array();
                telemetry.lookahead_offset = st.lookahead.to_array();
                telemetry.aim_pivot = aim_pivot.to_array();
                telemetry.desired_eye = eye.to_array();
                telemetry.yaw_deg = eff_yaw_deg;
                telemetry.pitch_deg = eff_pitch_deg;
                telemetry.min_pitch_deg = *min_pitch_deg;
                telemetry.max_pitch_deg = *max_pitch_deg;
                telemetry.base_distance = eff_base_dist;
                telemetry.effective_distance = eff_dist;
                telemetry.rig_scale = rig_scale;
                telemetry.rig_top_scale = *rig_top_scale;
                telemetry.rig_bottom_scale = *rig_bottom_scale;
                telemetry.dynamic_zoom = st.dynamic_zoom;
                telemetry.target_speed = horiz_speed;
                telemetry.dead_zone_size = *dead_zone_size;
                telemetry.soft_zone_size = *soft_zone_size;
                telemetry.zone_violation = zone_violation;

                eye
            }
        };
        st.eye = Some(desired_eye);

        // B. Aim evaluation -> desired look-at target (with dead-zone / soft-zone)
        let desired_target = match &vcam.aim {
            CameraAimMode::SameAsTransform => {
                third_person_aim_pivot.unwrap_or_else(|| desired_eye + cam_fwd * 6.0)
            }
            CameraAimMode::LookAtTarget {
                target_entity,
                offset,
                dead_zone,
                soft_zone,
                damping,
            } => {
                let target_mat = world
                    .entity_transforms
                    .get(target_entity)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY);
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
                        let dx = soft_dead_zone_factor(norm.x.abs(), dead_zone[0], soft_zone[0]);
                        let dy = soft_dead_zone_factor(norm.y.abs(), dead_zone[1], soft_zone[1]);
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
            }
        };
        st.target = Some(desired_target);

        // C. Genshin-Grade Anti-Jitter SpringArm (pivot clearance + hysteresis hold + smooth velocity-ramped recovery)
        let ignore_ent = match &vcam.aim {
            CameraAimMode::LookAtTarget { target_entity, .. } => Some(*target_entity),
            CameraAimMode::SameAsTransform => match &vcam.body {
                CameraBodyMode::FollowTarget { target_entity, .. }
                | CameraBodyMode::ThirdPersonOrbit { target_entity, .. } => Some(*target_entity),
                _ => None,
            },
        };
        let mut final_target = desired_target;
        let mut final_eye = desired_eye;
        let mut spring_clipped = false;
        let mut final_dist = (desired_eye - final_target).length().max(0.1);
        if let Some(ref sa) = vcam.spring_arm {
            if sa.enabled && final_dist > sa.min_dist {
                // 1. Pivot safety check: ensure shoulder_offset / lookahead never pushes SpringArm origin into a wall!
                if let Some(safe_anchor) = third_person_raw_anchor {
                    let offset_vec = final_target - safe_anchor;
                    let offset_len = offset_vec.length();
                    if offset_len > 0.08 {
                        let off_dir = offset_vec / offset_len;
                        if let Some(piv_hit) = (world.spring_arm_probe)(
                            safe_anchor,
                            off_dir,
                            offset_len,
                            (sa.probe_radius * 0.75).max(0.08),
                            ignore_ent,
                        ) {
                            let safe_off = (piv_hit - sa.probe_radius * 0.85).clamp(0.0, offset_len);
                            final_target = safe_anchor + off_dir * safe_off;
                        }
                    }
                }

                let arm_vec = desired_eye - final_target;
                let desired_arm_dist = arm_vec.length().max(0.1);
                let arm_dir = arm_vec / desired_arm_dist;
                let probe_hit = (world.spring_arm_probe)(
                    final_target,
                    arm_dir,
                    desired_arm_dist,
                    sa.probe_radius,
                    ignore_ent,
                );
                let target_dist = if let Some(hit_d) = probe_hit {
                    spring_clipped = true;
                    (hit_d - sa.probe_radius).clamp(sa.min_dist, desired_arm_dist)
                } else {
                    desired_arm_dist
                };

                let instant_mode = dt <= 0.0 || sa.return_speed >= 50.0;
                let cur_dist = match st.spring_dist {
                    Some(prev_d) if !instant_mode => {
                        let prev_clamped = prev_d.clamp(sa.min_dist, desired_arm_dist);
                        if spring_clipped && target_dist < prev_clamped {
                            let delta_in = prev_clamped - target_dist;
                            st.spring_obstructed_active = true;
                            st.spring_hold_timer = 0.24;
                            st.spring_return_vel = 0.0;
                            if delta_in < 0.045 {
                                // Micro-deadband absorbs tiny curved-surface / slope ripples cleanly
                                damp_scalar(prev_clamped, target_dist, 6.0, dt)
                            } else {
                                // Smooth fast pull-in with anti-clip ceiling so fast whips never enter walls
                                let pulled = damp_scalar(
                                    prev_clamped,
                                    target_dist,
                                    sa.pull_in_speed.clamp(10.0, 26.0),
                                    dt,
                                );
                                let max_clip_slack = (sa.probe_radius * 0.72).max(0.12);
                                pulled.min(target_dist + max_clip_slack)
                            }
                        } else if !st.spring_obstructed_active && !spring_clipped {
                            // Unobstructed scroll-wheel zoom or sprint breathing: track desired distance directly
                            st.spring_hold_timer = 0.0;
                            st.spring_return_vel = 0.0;
                            desired_arm_dist
                        } else {
                            // Currently recovering from obstruction (or wall moved slightly further):
                            // hold briefly to prevent grazing-corner hit/miss pumping, then smoothly ramp back out!
                            if spring_clipped {
                                // Still obstructed (wall slightly further away) -> refresh shorter hold & ease smoothly
                                st.spring_hold_timer = st.spring_hold_timer.max(0.10);
                            }
                            if st.spring_hold_timer > 0.0 {
                                st.spring_hold_timer = (st.spring_hold_timer - dt).max(0.0);
                                st.spring_return_vel = 0.0;
                                prev_clamped
                            } else {
                                let gap = (target_dist - prev_clamped).max(0.0);
                                if gap <= 0.015 {
                                    if !spring_clipped {
                                        st.spring_obstructed_active = false;
                                    }
                                    st.spring_return_vel = 0.0;
                                    target_dist
                                } else {
                                    let max_vel = (sa.return_speed * 0.90).clamp(2.2, 5.8);
                                    let desired_v =
                                        (gap * sa.return_speed.clamp(1.8, 6.0)).min(max_vel);
                                    st.spring_return_vel =
                                        damp_scalar(st.spring_return_vel, desired_v, 7.5, dt);
                                    let next_d =
                                        (prev_clamped + st.spring_return_vel * dt).min(target_dist);
                                    if !spring_clipped && (desired_arm_dist - next_d) <= 0.02 {
                                        st.spring_obstructed_active = false;
                                    }
                                    next_d
                                }
                            }
                        }
                    }
                    Some(prev_d) if dt > 0.0 => {
                        let speed = if target_dist < prev_d {
                            sa.pull_in_speed
                        } else {
                            sa.return_speed
                        };
                        damp_scalar(prev_d, target_dist, speed, dt)
                    }
                    _ => {
                        st.spring_obstructed_active = spring_clipped;
                        st.spring_hold_timer = if spring_clipped { 0.24 } else { 0.0 };
                        st.spring_return_vel = 0.0;
                        target_dist
                    }
                };
                st.spring_dist = Some(cur_dist);
                final_dist = cur_dist.clamp(sa.min_dist, desired_arm_dist);
                final_eye = final_target + arm_dir * final_dist;
            }
        }

        telemetry.spring_arm_clipped = spring_clipped;
        telemetry.spring_arm_distance = final_dist;
        telemetry.final_eye = final_eye.to_array();
        if !telemetry.is_third_person {
            telemetry.desired_eye = desired_eye.to_array();
            telemetry.aim_pivot = final_target.to_array();
            telemetry.damped_pivot = final_target.to_array();
            telemetry.raw_pivot = final_target.to_array();
            telemetry.effective_distance = final_dist;
            telemetry.base_distance = (desired_eye - final_target).length().max(0.1);
        }

        (
            ResolvedCameraPose {
                eye: final_eye.to_array(),
                target: final_target.to_array(),
                fov_y_deg: (vcam.lens.fov_y_deg + extra_fov_deg).clamp(10.0, 140.0),
                ortho_half_height: vcam.lens.ortho_half_height,
                near: vcam.lens.near,
                far: vcam.lens.far,
                roll_deg: vcam.lens.roll_deg + extra_bank_deg,
                projection: vcam.lens.projection,
                pixel_snap: vcam.lens.pixel_snap,
                spring_arm_clipped: spring_clipped,
                spring_arm_distance: final_dist,
            },
            telemetry,
        )
    }
}

fn damp_scalar(current: f32, target: f32, speed: f32, dt: f32) -> f32 {
    if speed <= 0.0 || dt <= 0.0 {
        return target;
    }
    let alpha = 1.0 - (-speed * dt).exp();
    current + (target - current) * alpha
}

fn damp_angle_deg(current_deg: f32, target_deg: f32, speed: f32, dt: f32) -> f32 {
    if speed <= 0.0 || dt <= 0.0 {
        return target_deg.rem_euclid(360.0);
    }
    let diff = (target_deg - current_deg + 540.0).rem_euclid(360.0) - 180.0;
    let alpha = 1.0 - (-speed * dt).exp();
    (current_deg + diff * alpha).rem_euclid(360.0)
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

#[cfg(test)]
mod third_person_tests {
    use super::*;

    #[test]
    fn third_person_orbit_places_camera_behind_target_and_clamps_input() {
        let mut body = CameraBodyMode::third_person_short_hike(7);
        if let CameraBodyMode::ThirdPersonOrbit {
            ref mut pivot_offset,
            ref mut yaw_deg,
            ref mut pitch_deg,
            ref mut distance,
            ref mut min_distance,
            ref mut max_distance,
            ref mut min_pitch_deg,
            ref mut max_pitch_deg,
            ref mut mouse_sensitivity,
            ref mut zoom_speed,
            ref mut follow_damping,
            ref mut rig_top_scale,
            ref mut rig_bottom_scale,
            ref mut elevation_pull_back,
            ..
        } = body
        {
            *pivot_offset = [0.0, 1.0, 0.0];
            *yaw_deg = 0.0;
            *pitch_deg = 20.0;
            *distance = 4.0;
            *min_distance = 2.0;
            *max_distance = 8.0;
            *min_pitch_deg = -15.0;
            *max_pitch_deg = 65.0;
            *mouse_sensitivity = 0.5;
            *zoom_speed = 0.5;
            *follow_damping = 0.0;
            *rig_top_scale = 1.0;
            *rig_bottom_scale = 1.0;
            *elevation_pull_back = 0.0;
        }
        let mut vcam = VirtualCameraComp {
            enabled: true,
            priority: 20,
            body,
            aim: CameraAimMode::SameAsTransform,
            spring_arm: Some(SpringArmConfig {
                enabled: true,
                probe_radius: 0.2,
                min_dist: 0.8,
                pull_in_speed: 100.0,
                return_speed: 100.0,
            }),
            ..Default::default()
        };

        // Orbit right + pitch up + zoom in past clamp bounds
        assert!(vcam.body.apply_third_person_input(100.0, 500.0, 100.0));
        match vcam.body {
            CameraBodyMode::ThirdPersonOrbit {
                yaw_deg,
                pitch_deg,
                distance,
                ..
            } => {
                // Dragging mouse right (+dx) rotates look direction clockwise toward screen-right (-X): (0 - 50) mod 360 = 310
                assert!((yaw_deg - 310.0).abs() < 1e-3);
                assert!((pitch_deg - 65.0).abs() < 1e-3);
                assert!((distance - 2.0).abs() < 1e-3);
            }
            _ => unreachable!(),
        }

        // Reset to clean behind-character angle and evaluate via CameraBrainRuntime
        if let CameraBodyMode::ThirdPersonOrbit {
            ref mut yaw_deg,
            ref mut pitch_deg,
            ref mut distance,
            ..
        } = vcam.body
        {
            *yaw_deg = 0.0;
            *pitch_deg = 0.0;
            *distance = 4.0;
        }
        let mut brain = CameraBrainRuntime::default();
        let brain_cfg = CameraBrainComp::default();
        let mut transforms = HashMap::new();
        transforms.insert(7u64, Mat4::from_translation(Vec3::new(1.0, 0.5, 2.0)));
        transforms.insert(99u64, Mat4::from_translation(Vec3::new(0.0, 2.0, -4.0)));
        let splines = HashMap::new();
        let vcams = vec![(99u64, "ThirdPersonCamera".to_string(), vcam)];
        let probed_ignore = std::cell::Cell::new(None);
        let probe_fn = |_origin: Vec3, _dir: Vec3, _max_d: f32, _r: f32, ignore: Option<u64>| {
            probed_ignore.set(ignore);
            None
        };
        let out = brain
            .step(
                1.0 / 60.0,
                &brain_cfg,
                &CameraWorldInput {
                    entity_transforms: &transforms,
                    splines: &splines,
                    virtual_cameras: &vcams,
                    spring_arm_probe: &probe_fn,
                },
            )
            .expect("ThirdPersonOrbit vcam must resolve a pose");
        // Target pivot is (1.0, 1.5, 2.0); at yaw=0, pitch=0, dist=4 -> eye at (1.0, 1.5, -2.0)
        assert!((out.target[0] - 1.0).abs() < 1e-3);
        assert!((out.target[1] - 1.5).abs() < 1e-3);
        assert!((out.target[2] - 2.0).abs() < 1e-3);
        assert!((out.eye[0] - 1.0).abs() < 1e-3);
        assert!((out.eye[1] - 1.5).abs() < 1e-3);
        assert!((out.eye[2] - (-2.0)).abs() < 1e-3);
        assert_eq!(
            probed_ignore.get(),
            Some(7),
            "SpringArm must ignore target character entity"
        );
    }

    #[test]
    fn cinemachine_dead_zone_lookahead_and_short_hike_rig_curve_work() {
        let mut vcam = VirtualCameraComp {
            enabled: true,
            priority: 20,
            body: CameraBodyMode::third_person_short_hike(10),
            aim: CameraAimMode::SameAsTransform,
            spring_arm: None,
            ..Default::default()
        };
        let mut brain = CameraBrainRuntime::default();
        let brain_cfg = CameraBrainComp::default();
        let splines = HashMap::new();
        let probe_fn = |_: Vec3, _: Vec3, _: f32, _: f32, _: Option<u64>| None;

        // 1. High pitch zooms out wider than low pitch (A Short Hike 3-rig trajectory!)
        if let CameraBodyMode::ThirdPersonOrbit { ref mut pitch_deg, .. } = vcam.body {
            *pitch_deg = 60.0;
        }
        let mut transforms = HashMap::new();
        transforms.insert(10u64, Mat4::from_translation(Vec3::ZERO));
        transforms.insert(99u64, Mat4::IDENTITY);
        let vcams_hi = vec![(99u64, "ShortHikeCam".to_string(), vcam.clone())];
        let pose_hi = brain
            .step(
                0.0,
                &brain_cfg,
                &CameraWorldInput {
                    entity_transforms: &transforms,
                    splines: &splines,
                    virtual_cameras: &vcams_hi,
                    spring_arm_probe: &probe_fn,
                },
            )
            .unwrap();
        let dist_hi = Vec3::from(pose_hi.eye).distance(Vec3::from(pose_hi.target));

        if let CameraBodyMode::ThirdPersonOrbit { ref mut pitch_deg, .. } = vcam.body {
            *pitch_deg = 2.0;
        }
        let vcams_lo = vec![(99u64, "ShortHikeCam".to_string(), vcam.clone())];
        let pose_lo = brain
            .step(
                0.0,
                &brain_cfg,
                &CameraWorldInput {
                    entity_transforms: &transforms,
                    splines: &splines,
                    virtual_cameras: &vcams_lo,
                    spring_arm_probe: &probe_fn,
                },
            )
            .unwrap();
        let dist_lo = Vec3::from(pose_lo.eye).distance(Vec3::from(pose_lo.target));
        assert!(
            dist_hi > dist_lo + 2.0,
            "High bird's-eye pitch ({dist_hi}) must pull back significantly wider than low angle ({dist_lo})"
        );

        // 2. Small hop inside Y dead_zone (0.25m < 0.50m) must NOT yank the damped pivot vertically!
        brain.reset();
        let vcams_mid = vec![(99u64, "ShortHikeCam".to_string(), vcam.clone())];
        let _ = brain.step(
            1.0 / 60.0,
            &brain_cfg,
            &CameraWorldInput {
                entity_transforms: &transforms,
                splines: &splines,
                virtual_cameras: &vcams_mid,
                spring_arm_probe: &probe_fn,
            },
        );
        let y0 = brain.last_telemetry.as_ref().unwrap().damped_pivot[1];
        transforms.insert(10u64, Mat4::from_translation(Vec3::new(0.0, 0.25, 0.0)));
        let _ = brain.step(
            1.0 / 60.0,
            &brain_cfg,
            &CameraWorldInput {
                entity_transforms: &transforms,
                splines: &splines,
                virtual_cameras: &vcams_mid,
                spring_arm_probe: &probe_fn,
            },
        );
        let y1 = brain.last_telemetry.as_ref().unwrap().damped_pivot[1];
        assert!(
            (y1 - y0).abs() < 1e-4,
            "Small Y hop inside dead zone must leave damped pivot calm (y0={y0}, y1={y1})"
        );

        // 3. Running forward triggers positive Z lookahead & populates live eye trail
        for step_i in 1..=30 {
            transforms.insert(
                10u64,
                Mat4::from_translation(Vec3::new(0.0, 0.0, step_i as f32 * 0.12)),
            );
            let _ = brain.step(
                1.0 / 60.0,
                &brain_cfg,
                &CameraWorldInput {
                    entity_transforms: &transforms,
                    splines: &splines,
                    virtual_cameras: &vcams_mid,
                    spring_arm_probe: &probe_fn,
                },
            );
        }
        let tele = brain.last_telemetry.as_ref().unwrap();
        assert!(
            tele.lookahead_offset[2] > 0.3,
            "Forward movement must produce positive Z lookahead (got {:?})",
            tele.lookahead_offset
        );
        assert!(
            !brain.recent_eye_trail.is_empty(),
            "CameraBrainRuntime must record live eye trajectory trail"
        );
    }

    #[test]
    fn genshin_spring_arm_eliminates_grazing_oscillation_and_recovers_smoothly() {
        let vcam = VirtualCameraComp {
            enabled: true,
            priority: 20,
            body: CameraBodyMode::third_person_genshin(10),
            aim: CameraAimMode::SameAsTransform,
            spring_arm: Some(SpringArmConfig {
                enabled: true,
                probe_radius: 0.25,
                min_dist: 1.2,
                pull_in_speed: 18.0,
                return_speed: 4.5,
            }),
            ..Default::default()
        };
        let mut brain = CameraBrainRuntime::default();
        let brain_cfg = CameraBrainComp::default();
        let mut transforms = HashMap::new();
        transforms.insert(10u64, Mat4::IDENTITY);
        transforms.insert(99u64, Mat4::IDENTITY);
        let splines = HashMap::new();
        let vcams = vec![(99u64, "GenshinCam".to_string(), vcam)];
        let dt = 1.0 / 60.0;

        // 1. Settle unobstructed at full distance (~5.8m)
        let clear_probe = |_: Vec3, _: Vec3, _: f32, _: f32, _: Option<u64>| None;
        let p_open = brain
            .step(
                dt,
                &brain_cfg,
                &CameraWorldInput {
                    entity_transforms: &transforms,
                    splines: &splines,
                    virtual_cameras: &vcams,
                    spring_arm_probe: &clear_probe,
                },
            )
            .unwrap();
        let full_dist = p_open.spring_arm_distance;
        assert!(full_dist > 4.5, "Expected open Genshin boom > 4.5m, got {full_dist}");

        // 2. Simulate severe grazing edge flicker (alternating Hit(2.25m) and None every frame for 30 frames!)
        let mut dists = Vec::new();
        for f in 0..30 {
            let hit = if f % 2 == 0 { Some(2.25f32) } else { None };
            let probe = |_: Vec3, _: Vec3, _: f32, _: f32, _: Option<u64>| hit;
            let p = brain
                .step(
                    dt,
                    &brain_cfg,
                    &CameraWorldInput {
                        entity_transforms: &transforms,
                        splines: &splines,
                        virtual_cameras: &vcams,
                        spring_arm_probe: &probe,
                    },
                )
                .unwrap();
            dists.push(p.spring_arm_distance);
        }
        // After the initial pull-in frames, flickering frames must NEVER pump back out!
        for w in dists[12..].windows(2) {
            let jump = (w[1] - w[0]).abs();
            assert!(
                jump < 0.02,
                "Grazing flicker must NOT oscillate camera distance (prev={}, next={}, jump={})",
                w[0],
                w[1],
                jump
            );
            assert!(
                w[1] <= 2.10,
                "SpringArm must stay safely inside obstacle clearance (~2.0m), got {}",
                w[1]
            );
        }

        // 3. Clear the obstacle completely -> verify brief hold period (~0.24s) then smooth velocity-capped pull-out!
        let d_start = *dists.last().unwrap();
        let mut max_step_out = 0.0f32;
        let mut prev_d = d_start;
        for f in 0..120 {
            let p = brain
                .step(
                    dt,
                    &brain_cfg,
                    &CameraWorldInput {
                        entity_transforms: &transforms,
                        splines: &splines,
                        virtual_cameras: &vcams,
                        spring_arm_probe: &clear_probe,
                    },
                )
                .unwrap();
            if f < 10 {
                // Inside the 0.24s hold window (~14 frames): zero sudden snap-out!
                assert!(
                    (p.spring_arm_distance - d_start).abs() < 0.01,
                    "Expected rock-steady hold during early clear frame {f}, got {} vs {}",
                    p.spring_arm_distance,
                    d_start
                );
            }
            let step_out = (p.spring_arm_distance - prev_d).max(0.0);
            max_step_out = max_step_out.max(step_out);
            prev_d = p.spring_arm_distance;
        }
        // Velocity capped smoothly (~4.05 m/s -> <= 0.09m per 60Hz tick) and cleanly reaches full_dist!
        assert!(
            max_step_out <= 0.11,
            "Recovery pull-out must be smoothly velocity-capped (max step {max_step_out}m/frame)"
        );
        assert!(
            (prev_d - full_dist).abs() < 0.08,
            "SpringArm must smoothly recover to full distance ({full_dist}), ended at {prev_d}"
        );
    }

    #[test]
    fn genshin_camera_smooth_yaw_wrap_and_scroll_zoom() {
        let mut body = CameraBodyMode::third_person_genshin(10);
        if let CameraBodyMode::ThirdPersonOrbit {
            orbit_requires_rmb,
            ref mut yaw_deg,
            ..
        } = body
        {
            assert!(
                !orbit_requires_rmb,
                "Genshin preset must enable free mouse-follow camera without holding RMB"
            );
            *yaw_deg = 355.0;
        }
        let mut vcam = VirtualCameraComp {
            enabled: true,
            priority: 20,
            body,
            aim: CameraAimMode::SameAsTransform,
            spring_arm: None,
            ..Default::default()
        };
        let mut brain = CameraBrainRuntime::default();
        let brain_cfg = CameraBrainComp::default();
        let mut transforms = HashMap::new();
        transforms.insert(10u64, Mat4::IDENTITY);
        transforms.insert(99u64, Mat4::IDENTITY);
        let splines = HashMap::new();
        let clear_probe = |_: Vec3, _: Vec3, _: f32, _: f32, _: Option<u64>| None;
        let dt = 1.0 / 60.0;

        // First frame initializes at 355°
        let vcams0 = vec![(99u64, "GenshinCam".to_string(), vcam.clone())];
        let _ = brain.step(
            dt,
            &brain_cfg,
            &CameraWorldInput {
                entity_transforms: &transforms,
                splines: &splines,
                virtual_cameras: &vcams0,
                spring_arm_probe: &clear_probe,
            },
        );

        // Rotate across 0° boundary to 5° and scroll wheel zoom in
        if let CameraBodyMode::ThirdPersonOrbit {
            ref mut yaw_deg,
            ref mut distance,
            ..
        } = vcam.body
        {
            *yaw_deg = 5.0;
            *distance = 3.2;
        }
        let vcams1 = vec![(99u64, "GenshinCam".to_string(), vcam)];
        let _ = brain.step(
            dt,
            &brain_cfg,
            &CameraWorldInput {
                entity_transforms: &transforms,
                splines: &splines,
                virtual_cameras: &vcams1,
                spring_arm_probe: &clear_probe,
            },
        );
        let t1 = brain.last_telemetry.as_ref().unwrap();
        // Shortest-angle wrap moves 355° -> ~358.7° (NEVER backward toward 180°!)
        assert!(
            t1.yaw_deg > 354.5 || t1.yaw_deg < 6.0,
            "Smooth yaw must take shortest path across 0° boundary, got {}",
            t1.yaw_deg
        );
        // Smooth scroll zoom moves partway from 5.8 -> 3.2 on first tick (not instant jump!)
        assert!(
            t1.base_distance < 5.7 && t1.base_distance > 3.5,
            "Scroll zoom must glide smoothly rather than snapping (got {})",
            t1.base_distance
        );
    }
}
