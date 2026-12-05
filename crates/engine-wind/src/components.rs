use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn default_true() -> bool {
    true
}
fn default_grid_dims() -> [u32; 3] {
    [32, 16, 32]
}
fn default_voxel_size() -> f32 {
    0.75
}
fn default_global_dir() -> [f32; 3] {
    [1.0, 0.0, 0.25]
}
fn default_global_speed() -> f32 {
    4.5
}
fn default_gust_strength() -> f32 {
    2.2
}
fn default_gust_frequency() -> f32 {
    0.55
}
fn default_gust_wavelength() -> f32 {
    9.0
}
fn default_turbulence_strength() -> f32 {
    1.1
}
fn default_turbulence_scale() -> f32 {
    0.45
}
fn default_guiding_weight() -> f32 {
    0.0
}
fn default_advection_rate() -> f32 {
    1.0
}
fn default_dissipation() -> f32 {
    0.965
}
fn default_vorticity() -> f32 {
    1.6
}
fn default_jacobi_iters() -> u32 {
    4
}
fn default_mpm_drag() -> f32 {
    1.85
}
fn default_vfx_drag() -> f32 {
    2.4
}
fn default_streak_count() -> u32 {
    16
}
fn default_streak_color() -> [u8; 3] {
    [224, 244, 255]
}

/// Wind solver execution mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum WindSolverMode {
    /// God-of-War style 3D Eulerian fluid volume around focus, smoothly blended to global analytical gusts at bounds.
    #[default]
    Hybrid3dFluid,
    /// Ultra-lightweight analytical-only evaluation (zero 3D fluid advection/projection passes).
    AnalyticalFast,
}

/// World-level unified 3D Wind Field configuration component.
/// Drives Pixel-GS foliage sway, MLS-MPM cloth/snow/smoke/sand, VFX particles & wind streaks,
/// Chemistry fire advection & thermal updrafts, Volumetric FluidSim, and spatial Audio RTPCs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WindFieldComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub solver_mode: WindSolverMode,
    #[serde(default = "default_grid_dims")]
    pub grid_dims: [u32; 3],
    #[serde(default = "default_voxel_size")]
    pub voxel_size: f32,
    #[serde(default = "default_true")]
    pub follow_focus: bool,
    #[serde(default = "default_global_dir")]
    pub global_direction: [f32; 3],
    #[serde(default = "default_global_speed")]
    pub global_speed: f32,
    #[serde(default = "default_gust_strength")]
    pub gust_strength: f32,
    #[serde(default = "default_gust_frequency")]
    pub gust_frequency: f32,
    #[serde(default = "default_gust_wavelength")]
    pub gust_wavelength: f32,
    #[serde(default = "default_turbulence_strength")]
    pub turbulence_strength: f32,
    #[serde(default = "default_turbulence_scale")]
    pub turbulence_scale: f32,
    /// Optional Ghost-of-Tsushima style Guiding Wind target point in world space.
    #[serde(default)]
    pub guiding_target: Option<[f32; 3]>,
    #[serde(default = "default_guiding_weight")]
    pub guiding_weight: f32,
    #[serde(default = "default_advection_rate")]
    pub advection_rate: f32,
    #[serde(default = "default_dissipation")]
    pub dissipation: f32,
    #[serde(default = "default_vorticity")]
    pub vorticity: f32,
    #[serde(default = "default_jacobi_iters")]
    pub jacobi_iterations: u32,
    #[serde(default = "default_mpm_drag")]
    pub mpm_drag_strength: f32,
    #[serde(default = "default_vfx_drag")]
    pub vfx_drag_strength: f32,
    #[serde(default = "default_true")]
    pub chemistry_coupling: bool,
    #[serde(default = "default_true")]
    pub audio_coupling: bool,
    #[serde(default = "default_true")]
    pub show_wind_streaks: bool,
    #[serde(default = "default_streak_count")]
    pub streak_count: u32,
    #[serde(default = "default_streak_color")]
    pub streak_color: [u8; 3],
    #[serde(default)]
    pub debug_draw_vectors: bool,
}

impl Default for WindFieldComp {
    fn default() -> Self {
        Self {
            enabled: true,
            solver_mode: WindSolverMode::Hybrid3dFluid,
            grid_dims: default_grid_dims(),
            voxel_size: default_voxel_size(),
            follow_focus: true,
            global_direction: default_global_dir(),
            global_speed: default_global_speed(),
            gust_strength: default_gust_strength(),
            gust_frequency: default_gust_frequency(),
            gust_wavelength: default_gust_wavelength(),
            turbulence_strength: default_turbulence_strength(),
            turbulence_scale: default_turbulence_scale(),
            guiding_target: None,
            guiding_weight: default_guiding_weight(),
            advection_rate: default_advection_rate(),
            dissipation: default_dissipation(),
            vorticity: default_vorticity(),
            jacobi_iterations: default_jacobi_iters(),
            mpm_drag_strength: default_mpm_drag(),
            vfx_drag_strength: default_vfx_drag(),
            chemistry_coupling: true,
            audio_coupling: true,
            show_wind_streaks: true,
            streak_count: default_streak_count(),
            streak_color: default_streak_color(),
            debug_draw_vectors: false,
        }
    }
}

impl WindFieldComp {
    pub fn calm_breeze() -> Self {
        Self {
            global_direction: [1.0, 0.0, 0.25],
            global_speed: 2.8,
            gust_strength: 1.2,
            gust_frequency: 0.35,
            turbulence_strength: 0.65,
            vorticity: 1.0,
            streak_count: 10,
            ..Default::default()
        }
    }

    pub fn storm_gale() -> Self {
        Self {
            global_direction: [1.0, -0.08, 0.35],
            global_speed: 11.5,
            gust_strength: 6.5,
            gust_frequency: 1.1,
            gust_wavelength: 6.5,
            turbulence_strength: 3.4,
            vorticity: 2.6,
            mpm_drag_strength: 2.8,
            vfx_drag_strength: 3.6,
            streak_count: 32,
            ..Default::default()
        }
    }

    pub fn tornado_vortex() -> Self {
        Self {
            global_direction: [0.6, 0.0, 0.8],
            global_speed: 3.5,
            gust_strength: 3.0,
            turbulence_strength: 2.8,
            vorticity: 3.5,
            jacobi_iterations: 6,
            streak_count: 28,
            ..Default::default()
        }
    }

    pub fn guiding_wind(target: [f32; 3]) -> Self {
        Self {
            global_direction: [0.8, 0.0, 0.6],
            global_speed: 6.0,
            gust_strength: 2.5,
            guiding_target: Some(target),
            guiding_weight: 0.85,
            show_wind_streaks: true,
            streak_count: 24,
            streak_color: [235, 250, 255],
            ..Default::default()
        }
    }

    pub fn sanitize(&mut self) {
        self.grid_dims = [
            self.grid_dims[0].clamp(8, 64),
            self.grid_dims[1].clamp(8, 32),
            self.grid_dims[2].clamp(8, 64),
        ];
        self.voxel_size = sanitize_f32(self.voxel_size, default_voxel_size()).clamp(0.2, 4.0);
        let dir = glam::Vec3::new(
            sanitize_f32(self.global_direction[0], 1.0),
            sanitize_f32(self.global_direction[1], 0.0),
            sanitize_f32(self.global_direction[2], 0.0),
        );
        let n = if dir.length_squared() > 1e-6 {
            dir.normalize()
        } else {
            glam::Vec3::X
        };
        self.global_direction = n.to_array();
        self.global_speed = sanitize_f32(self.global_speed, default_global_speed()).clamp(0.0, 40.0);
        self.gust_strength =
            sanitize_f32(self.gust_strength, default_gust_strength()).clamp(0.0, 30.0);
        self.gust_frequency =
            sanitize_f32(self.gust_frequency, default_gust_frequency()).clamp(0.0, 10.0);
        self.gust_wavelength =
            sanitize_f32(self.gust_wavelength, default_gust_wavelength()).clamp(1.0, 128.0);
        self.turbulence_strength =
            sanitize_f32(self.turbulence_strength, default_turbulence_strength()).clamp(0.0, 20.0);
        self.turbulence_scale =
            sanitize_f32(self.turbulence_scale, default_turbulence_scale()).clamp(0.05, 8.0);
        if let Some(ref mut t) = self.guiding_target {
            t[0] = sanitize_f32(t[0], 0.0);
            t[1] = sanitize_f32(t[1], 0.0);
            t[2] = sanitize_f32(t[2], 0.0);
        }
        self.guiding_weight =
            sanitize_f32(self.guiding_weight, default_guiding_weight()).clamp(0.0, 1.0);
        self.advection_rate =
            sanitize_f32(self.advection_rate, default_advection_rate()).clamp(0.0, 3.0);
        self.dissipation = sanitize_f32(self.dissipation, default_dissipation()).clamp(0.80, 0.999);
        self.vorticity = sanitize_f32(self.vorticity, default_vorticity()).clamp(0.0, 8.0);
        self.jacobi_iterations = self.jacobi_iterations.clamp(0, 12);
        self.mpm_drag_strength =
            sanitize_f32(self.mpm_drag_strength, default_mpm_drag()).clamp(0.0, 15.0);
        self.vfx_drag_strength =
            sanitize_f32(self.vfx_drag_strength, default_vfx_drag()).clamp(0.0, 15.0);
        self.streak_count = self.streak_count.clamp(0, 64);
    }

    pub fn sanitized(&self) -> Self {
        let mut c = self.clone();
        c.sanitize();
        c
    }

    pub fn reset_runtime_state(&mut self) {
        self.sanitize();
    }
}

/// Analytical wind motor types inspired by God of War (GDC 2019), BotW, and Ghost of Tsushima.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum WindMotorKind {
    #[default]
    Directional = 0,
    Omni = 1,
    Vortex = 2,
    Wake = 3,
    ThermalUpdraft = 4,
    SplineFlow = 5,
}

/// Spatial influence volume for a `WindMotorComp`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WindMotorShape {
    Sphere { radius: f32 },
    Box { half_extents: [f32; 3] },
    Cylinder { radius: f32, height: f32 },
    Capsule { radius: f32, half_height: f32 },
}

impl Default for WindMotorShape {
    fn default() -> Self {
        Self::Sphere { radius: 3.5 }
    }
}

impl WindMotorShape {
    pub fn bounding_radius(self) -> f32 {
        match self {
            Self::Sphere { radius } => radius.max(0.1),
            Self::Box { half_extents } => glam::Vec3::from(half_extents).length().max(0.1),
            Self::Cylinder { radius, height } => {
                (radius * radius + (0.5 * height) * (0.5 * height)).sqrt().max(0.1)
            }
            Self::Capsule {
                radius,
                half_height,
            } => (radius + half_height).max(0.1),
        }
    }

    pub fn sanitize(&mut self) {
        match self {
            Self::Sphere { radius } => {
                *radius = sanitize_f32(*radius, 3.5).clamp(0.15, 60.0);
            }
            Self::Box { half_extents } => {
                for v in half_extents.iter_mut() {
                    *v = sanitize_f32(*v, 2.0).clamp(0.15, 60.0);
                }
            }
            Self::Cylinder { radius, height } => {
                *radius = sanitize_f32(*radius, 2.5).clamp(0.15, 60.0);
                *height = sanitize_f32(*height, 6.0).clamp(0.2, 80.0);
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                *radius = sanitize_f32(*radius, 1.5).clamp(0.15, 40.0);
                *half_height = sanitize_f32(*half_height, 1.5).clamp(0.0, 40.0);
            }
        }
    }
}

fn default_motor_strength() -> f32 {
    10.0
}
fn default_motor_dir() -> [f32; 3] {
    [1.0, 0.0, 0.0]
}
fn default_falloff_exp() -> f32 {
    1.5
}
fn default_vortex_inward() -> f32 {
    0.25
}
fn default_vortex_updraft() -> f32 {
    0.35
}
fn default_turb_inject() -> f32 {
    0.6
}

/// Entity-attached analytical Wind Motor injected into the unified 3D Wind Field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WindMotorComp {
    #[serde(default)]
    pub kind: WindMotorKind,
    #[serde(default)]
    pub shape: WindMotorShape,
    #[serde(default = "default_motor_strength")]
    pub strength: f32,
    #[serde(default = "default_motor_dir")]
    pub direction: [f32; 3],
    #[serde(default = "default_falloff_exp")]
    pub falloff_exp: f32,
    /// Vortex radial suction (`>0` pulls inward toward eye, `<0` pushes outward).
    #[serde(default = "default_vortex_inward")]
    pub vortex_inward_pull: f32,
    /// Vortex upward lift component along axis.
    #[serde(default = "default_vortex_updraft")]
    pub vortex_updraft: f32,
    /// Additional high-frequency turbulence injected into the 3D wind field `w` channel.
    #[serde(default = "default_turb_inject")]
    pub turbulence_inject: f32,
    #[serde(default)]
    pub pulse_freq: f32,
    #[serde(default)]
    pub pulse_amp: f32,
    /// When true (especially for `Wake`), entity world velocity is automatically tracked and injected.
    #[serde(default)]
    pub auto_wake_from_motion: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for WindMotorComp {
    fn default() -> Self {
        Self {
            kind: WindMotorKind::Directional,
            shape: WindMotorShape::default(),
            strength: default_motor_strength(),
            direction: default_motor_dir(),
            falloff_exp: default_falloff_exp(),
            vortex_inward_pull: default_vortex_inward(),
            vortex_updraft: default_vortex_updraft(),
            turbulence_inject: default_turb_inject(),
            pulse_freq: 0.0,
            pulse_amp: 0.0,
            auto_wake_from_motion: false,
            enabled: true,
        }
    }
}

impl WindMotorComp {
    pub fn directional_fan(dir: [f32; 3], strength: f32, radius: f32) -> Self {
        Self {
            kind: WindMotorKind::Directional,
            shape: WindMotorShape::Sphere { radius },
            strength,
            direction: dir,
            ..Default::default()
        }
    }

    pub fn vortex_tornado(strength: f32, radius: f32, height: f32) -> Self {
        Self {
            kind: WindMotorKind::Vortex,
            shape: WindMotorShape::Cylinder { radius, height },
            strength,
            direction: [0.0, 1.0, 0.0],
            vortex_inward_pull: 0.30,
            vortex_updraft: 0.45,
            turbulence_inject: 1.5,
            ..Default::default()
        }
    }

    pub fn omni_blast(strength: f32, radius: f32) -> Self {
        Self {
            kind: WindMotorKind::Omni,
            shape: WindMotorShape::Sphere { radius },
            strength,
            turbulence_inject: 2.0,
            ..Default::default()
        }
    }

    pub fn wake_capsule(radius: f32, half_height: f32, strength: f32) -> Self {
        Self {
            kind: WindMotorKind::Wake,
            shape: WindMotorShape::Capsule {
                radius,
                half_height,
            },
            strength,
            turbulence_inject: 1.2,
            auto_wake_from_motion: true,
            ..Default::default()
        }
    }

    pub fn thermal_column(radius: f32, height: f32, strength: f32) -> Self {
        Self {
            kind: WindMotorKind::ThermalUpdraft,
            shape: WindMotorShape::Cylinder { radius, height },
            strength,
            direction: [0.0, 1.0, 0.0],
            vortex_inward_pull: 0.15,
            turbulence_inject: 0.9,
            ..Default::default()
        }
    }

    pub fn sanitize(&mut self) {
        self.shape.sanitize();
        self.strength = sanitize_f32(self.strength, default_motor_strength()).clamp(-80.0, 80.0);
        let d = glam::Vec3::new(
            sanitize_f32(self.direction[0], 1.0),
            sanitize_f32(self.direction[1], 0.0),
            sanitize_f32(self.direction[2], 0.0),
        );
        self.direction = if d.length_squared() > 1e-6 {
            d.normalize().to_array()
        } else if matches!(
            self.kind,
            WindMotorKind::Vortex | WindMotorKind::ThermalUpdraft
        ) {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        self.falloff_exp = sanitize_f32(self.falloff_exp, default_falloff_exp()).clamp(0.2, 6.0);
        self.vortex_inward_pull =
            sanitize_f32(self.vortex_inward_pull, default_vortex_inward()).clamp(-2.0, 2.0);
        self.vortex_updraft =
            sanitize_f32(self.vortex_updraft, default_vortex_updraft()).clamp(-2.0, 3.0);
        self.turbulence_inject =
            sanitize_f32(self.turbulence_inject, default_turb_inject()).clamp(0.0, 10.0);
        self.pulse_freq = sanitize_f32(self.pulse_freq, 0.0).clamp(0.0, 20.0);
        self.pulse_amp = sanitize_f32(self.pulse_amp, 0.0).clamp(0.0, 2.0);
    }
}

fn default_stiffness() -> f32 {
    14.0
}
fn default_damping() -> f32 {
    3.2
}
fn default_bend_scale() -> f32 {
    0.35
}
fn default_flutter_scale() -> f32 {
    0.12
}
fn default_height_exp() -> f32 {
    1.8
}

/// God-of-War (Sean Feeley, SIGGRAPH 2019) spring-damper & length-preserving foliage/splat wind responder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WindResponderComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Spring restoring stiffness (`k` in spring-damper ODE). Higher = stiffer trunk.
    #[serde(default = "default_stiffness")]
    pub stiffness: f32,
    /// Velocity damping (`c` in spring-damper ODE). Controls settling time after gusts/wakes.
    #[serde(default = "default_damping")]
    pub damping: f32,
    /// Macro lean displacement multiplier from wind vector.
    #[serde(default = "default_bend_scale")]
    pub bend_scale: f32,
    /// High-frequency leaf/tip wiggle amplitude driven by wind turbulence channel.
    #[serde(default = "default_flutter_scale")]
    pub flutter_scale: f32,
    /// Root-to-tip flexibility exponent (`1.0` linear, `2.0` stiff base / flexible crown).
    #[serde(default = "default_height_exp")]
    pub height_exponent: f32,
    /// Automatically anchor pivot at the entity's local AABB bottom Y.
    #[serde(default = "default_true")]
    pub auto_pivot_bottom: bool,
    /// Manual local-space Y pivot offset (used when `auto_pivot_bottom == false`, or added as offset).
    #[serde(default)]
    pub pivot_y_offset: f32,
    /// Enforce God-of-War length-preserving arc bend so tall foliage never stretches or clips underground.
    #[serde(default = "default_true")]
    pub preserve_length: bool,
}

impl Default for WindResponderComp {
    fn default() -> Self {
        Self {
            enabled: true,
            stiffness: default_stiffness(),
            damping: default_damping(),
            bend_scale: default_bend_scale(),
            flutter_scale: default_flutter_scale(),
            height_exponent: default_height_exp(),
            auto_pivot_bottom: true,
            pivot_y_offset: 0.0,
            preserve_length: true,
        }
    }
}

impl WindResponderComp {
    pub fn tree_canopy() -> Self {
        Self {
            stiffness: 16.0,
            damping: 3.6,
            bend_scale: 0.28,
            flutter_scale: 0.14,
            height_exponent: 2.0,
            ..Default::default()
        }
    }

    pub fn grass_tuft() -> Self {
        Self {
            stiffness: 11.0,
            damping: 2.4,
            bend_scale: 0.55,
            flutter_scale: 0.18,
            height_exponent: 1.5,
            ..Default::default()
        }
    }

    pub fn lantern_hanging() -> Self {
        Self {
            stiffness: 9.0,
            damping: 1.8,
            bend_scale: 0.42,
            flutter_scale: 0.06,
            height_exponent: 1.2,
            ..Default::default()
        }
    }

    pub fn sanitize(&mut self) {
        self.stiffness = sanitize_f32(self.stiffness, default_stiffness()).clamp(1.0, 120.0);
        self.damping = sanitize_f32(self.damping, default_damping()).clamp(0.2, 30.0);
        self.bend_scale = sanitize_f32(self.bend_scale, default_bend_scale()).clamp(0.0, 3.0);
        self.flutter_scale =
            sanitize_f32(self.flutter_scale, default_flutter_scale()).clamp(0.0, 1.5);
        self.height_exponent =
            sanitize_f32(self.height_exponent, default_height_exp()).clamp(0.5, 5.0);
        self.pivot_y_offset = sanitize_f32(self.pivot_y_offset, 0.0).clamp(-20.0, 20.0);
    }
}
