//! First-class headless ECS Physics components, collision layers, solver configuration,
//! and runtime debug telemetry for SplaX's unified multi-domain physics engine (`engine-physics`).
//!
//! Pure L1 headless definitions (zero `wgpu`, zero `egui`, zero `mlua`, 100% Desktop & WASM safe).

use engine_ecs::components::EntityId;
use glam::{Mat3, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[inline]
fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}
fn default_mass() -> f32 {
    2.5
}
fn default_restitution() -> f32 {
    0.28
}
fn default_friction() -> f32 {
    0.58
}
fn default_lin_damp() -> f32 {
    0.06
}
fn default_ang_damp() -> f32 {
    0.10
}
fn default_wind_drag() -> f32 {
    0.25
}
fn default_buoyancy() -> f32 {
    1.15
}
fn default_layer_bits() -> u32 {
    PhysicsLayer::DynamicSolid.bit()
}
fn default_mask_bits() -> u32 {
    0xFF
}

/// Canonical 8-layer physics collision bitmask categories (editable via Studio's 8×8 Collision Matrix).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PhysicsLayer {
    Default = 0,
    Player = 1,
    DynamicSolid = 2,
    Projectile = 3,
    Water = 4,
    Foliage = 5,
    WindCarrier = 6,
    Trigger = 7,
}

impl PhysicsLayer {
    pub const ALL: [Self; 8] = [
        Self::Default,
        Self::Player,
        Self::DynamicSolid,
        Self::Projectile,
        Self::Water,
        Self::Foliage,
        Self::WindCarrier,
        Self::Trigger,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Player => "Player",
            Self::DynamicSolid => "Solid",
            Self::Projectile => "Proj",
            Self::Water => "Water",
            Self::Foliage => "Foliage",
            Self::WindCarrier => "WindObj",
            Self::Trigger => "Trigger",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Default => "默认",
            Self::Player => "角色",
            Self::DynamicSolid => "刚体",
            Self::Projectile => "弹丸",
            Self::Water => "水体",
            Self::Foliage => "草木",
            Self::WindCarrier => "风载体",
            Self::Trigger => "触发器",
        }
    }
}

/// Rigid body motion integration mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RigidBodyMode {
    /// Full 6-DOF dynamic rigid body responding to gravity, collisions, torque, wind, water & blasts.
    #[default]
    Dynamic,
    /// User/animation/script driven solid that pushes dynamic bodies with infinite mass.
    Kinematic,
    /// Immovable world geometry.
    Static,
}

impl RigidBodyMode {
    pub const ALL: [Self; 3] = [Self::Dynamic, Self::Kinematic, Self::Static];
}

/// Analytical collision shape attached to a `RigidBodyComp`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PhysicsShape {
    /// Auto-fit box/sphere from entity's `ProceduralSdfComp` or `SplatAssetRefComp` bounds.
    #[default]
    Auto,
    Box {
        half_extents: [f32; 3],
    },
    Sphere {
        radius: f32,
    },
    Capsule {
        radius: f32,
        half_height: f32,
    },
    Cylinder {
        radius: f32,
        half_height: f32,
    },
}

impl PhysicsShape {
    /// Compute analytical body-space inverse inertia diagonal for a solid of given `mass`.
    pub fn body_inv_inertia_diag(&self, mass: f32, scale: Vec3) -> Vec3 {
        if mass <= 1e-5 || !mass.is_finite() {
            return Vec3::ZERO;
        }
        let s = scale.abs().max(Vec3::splat(0.05));
        let (ix, iy, iz) = match *self {
            Self::Sphere { radius } => {
                let r = (radius * s.max_element()).max(0.05);
                let i = 0.4 * mass * r * r;
                (i, i, i)
            }
            Self::Box { half_extents } => {
                let hx = (half_extents[0] * s.x).max(0.04);
                let hy = (half_extents[1] * s.y).max(0.04);
                let hz = (half_extents[2] * s.z).max(0.04);
                let c = mass / 3.0;
                (c * (hy * hy + hz * hz), c * (hx * hx + hz * hz), c * (hx * hx + hy * hy))
            }
            Self::Capsule { radius, half_height } => {
                let r = (radius * s.x.max(s.z)).max(0.04);
                let h = (half_height * 2.0 * s.y).max(0.04);
                let iy = 0.5 * mass * r * r;
                let ixz = mass * (3.0 * r * r + h * h) / 12.0;
                (ixz, iy, ixz)
            }
            Self::Cylinder { radius, half_height } => {
                let r = (radius * s.x.max(s.z)).max(0.04);
                let h = (half_height * 2.0 * s.y).max(0.04);
                let iy = 0.5 * mass * r * r;
                let ixz = mass * (3.0 * r * r + h * h) / 12.0;
                (ixz, iy, ixz)
            }
            Self::Auto => {
                let hx = 0.4 * s.x;
                let hy = 0.4 * s.y;
                let hz = 0.4 * s.z;
                let c = mass / 3.0;
                (c * (hy * hy + hz * hz), c * (hx * hx + hz * hz), c * (hx * hx + hy * hy))
            }
        };
        Vec3::new(
            if ix > 1e-6 { 1.0 / ix } else { 0.0 },
            if iy > 1e-6 { 1.0 / iy } else { 0.0 },
            if iz > 1e-6 { 1.0 / iz } else { 0.0 },
        )
    }

    /// Approximate bounding radius (world units) for fast culling & CCD step checks.
    pub fn bounding_radius(&self, scale: Vec3) -> f32 {
        let s = scale.abs().max(Vec3::splat(0.05));
        match *self {
            Self::Sphere { radius } => (radius * s.max_element()).max(0.05),
            Self::Box { half_extents } => {
                Vec3::new(half_extents[0] * s.x, half_extents[1] * s.y, half_extents[2] * s.z)
                    .length()
                    .max(0.05)
            }
            Self::Capsule { radius, half_height } => {
                (radius * s.x.max(s.z) + half_height * s.y).max(0.05)
            }
            Self::Cylinder { radius, half_height } => {
                let r = radius * s.x.max(s.z);
                let hh = half_height * s.y;
                (r * r + hh * hh).sqrt().max(0.05)
            }
            Self::Auto => (0.5 * s.length()).max(0.1),
        }
    }
}

/// Compute world-space inverse inertia tensor `R * diag(inv_i) * R^T`.
#[inline]
pub fn world_inv_inertia(rot: Quat, inv_inertia_body: Vec3, lock_rot: [bool; 3]) -> Mat3 {
    let diag = Vec3::new(
        if lock_rot[0] { 0.0 } else { inv_inertia_body.x },
        if lock_rot[1] { 0.0 } else { inv_inertia_body.y },
        if lock_rot[2] { 0.0 } else { inv_inertia_body.z },
    );
    if diag.length_squared() <= 1e-12 {
        return Mat3::ZERO;
    }
    let r = Mat3::from_quat(rot);
    let scaled = Mat3::from_cols(r.x_axis * diag.x, r.y_axis * diag.y, r.z_axis * diag.z);
    scaled * r.transpose()
}

/// First-class Havok-style 6-DOF Rigid Body ECS component (`type_id = "rigid_body"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RigidBodyComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub mode: RigidBodyMode,
    #[serde(default)]
    pub shape: PhysicsShape,
    /// Body mass in kilograms (ignored for Static/Kinematic bodies).
    #[serde(default = "default_mass")]
    pub mass: f32,
    /// Bounciness (`0.0` = inelastic clay, `0.85` = bouncy ball).
    #[serde(default = "default_restitution")]
    pub restitution: f32,
    /// Coulomb surface friction (`0.05` = wet ice, `0.6` = wood/stone, `1.1` = rubber).
    #[serde(default = "default_friction")]
    pub friction: f32,
    #[serde(default = "default_lin_damp")]
    pub linear_damping: f32,
    #[serde(default = "default_ang_damp")]
    pub angular_damping: f32,
    #[serde(default = "default_one")]
    pub gravity_scale: f32,
    /// Aerodynamic wind coupling factor (`0.0` = unaffected by wind, `1.5` = light tumbling prop / bell).
    #[serde(default = "default_wind_drag")]
    pub wind_drag: f32,
    /// Buoyancy multiplier in WaterBody & Flowing Water (`> 1.0` floats like wood, `< 1.0` sinks like stone).
    #[serde(default = "default_buoyancy")]
    pub buoyancy_factor: f32,
    /// Enable swept Continuous Collision Detection (prevents fast bodies tunneling through floors/walls).
    #[serde(default)]
    pub ccd: bool,
    /// Allow simulation island automatic sleeping when at rest (0.00 ms CPU overhead while sleeping).
    #[serde(default = "default_true")]
    pub can_sleep: bool,
    /// Optional per-axis rotation locks `[lock_x, lock_y, lock_z]`.
    #[serde(default)]
    pub lock_rotation: [bool; 3],
    /// Initial linear velocity applied when entering Play mode.
    #[serde(default)]
    pub initial_linear_vel: [f32; 3],
    /// Initial angular velocity (rad/s) applied when entering Play mode.
    #[serde(default)]
    pub initial_angular_vel: [f32; 3],
    #[serde(default = "default_layer_bits")]
    pub layer_bits: u32,
    #[serde(default = "default_mask_bits")]
    pub mask_bits: u32,

    // ── Live Play-mode telemetry (synced from PhysicsWorld, never serialized) ──
    #[serde(skip)]
    #[schemars(skip)]
    pub linear_vel: [f32; 3],
    #[serde(skip)]
    #[schemars(skip)]
    pub angular_vel: [f32; 3],
    #[serde(skip)]
    #[schemars(skip)]
    pub sleeping: bool,
    #[serde(skip)]
    #[schemars(skip)]
    pub submerged_fraction: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub contact_count: u32,
    #[serde(skip)]
    #[schemars(skip)]
    pub last_impact_speed: f32,
}

impl Default for RigidBodyComp {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: RigidBodyMode::Dynamic,
            shape: PhysicsShape::Auto,
            mass: default_mass(),
            restitution: default_restitution(),
            friction: default_friction(),
            linear_damping: default_lin_damp(),
            angular_damping: default_ang_damp(),
            gravity_scale: 1.0,
            wind_drag: default_wind_drag(),
            buoyancy_factor: default_buoyancy(),
            ccd: false,
            can_sleep: true,
            lock_rotation: [false; 3],
            initial_linear_vel: [0.0; 3],
            initial_angular_vel: [0.0; 3],
            layer_bits: default_layer_bits(),
            mask_bits: default_mask_bits(),
            linear_vel: [0.0; 3],
            angular_vel: [0.0; 3],
            sleeping: false,
            submerged_fraction: 0.0,
            contact_count: 0,
            last_impact_speed: 0.0,
        }
    }
}

impl RigidBodyComp {
    pub fn wood_crate(half_extents: [f32; 3]) -> Self {
        Self {
            shape: PhysicsShape::Box { half_extents },
            mass: 4.5,
            restitution: 0.22,
            friction: 0.62,
            wind_drag: 0.35,
            buoyancy_factor: 1.65,
            ..Default::default()
        }
    }

    pub fn heavy_rock(radius: f32) -> Self {
        Self {
            shape: PhysicsShape::Sphere { radius },
            mass: 18.0,
            restitution: 0.26,
            friction: 0.68,
            linear_damping: 0.04,
            angular_damping: 0.08,
            wind_drag: 0.08,
            buoyancy_factor: 0.42,
            ccd: true,
            ..Default::default()
        }
    }

    pub fn bouncy_ball(radius: f32) -> Self {
        Self {
            shape: PhysicsShape::Sphere { radius },
            mass: 1.4,
            restitution: 0.72,
            friction: 0.36,
            wind_drag: 0.65,
            buoyancy_factor: 2.2,
            ccd: true,
            ..Default::default()
        }
    }

    pub fn ice_block(half_extents: [f32; 3]) -> Self {
        Self {
            shape: PhysicsShape::Box { half_extents },
            mass: 6.0,
            restitution: 0.14,
            friction: 0.07,
            linear_damping: 0.02,
            angular_damping: 0.05,
            wind_drag: 0.20,
            buoyancy_factor: 1.12,
            ..Default::default()
        }
    }

    pub fn wind_bell_pendulum(radius: f32) -> Self {
        Self {
            shape: PhysicsShape::Sphere { radius },
            mass: 0.65,
            restitution: 0.45,
            friction: 0.30,
            linear_damping: 0.28,
            angular_damping: 0.35,
            wind_drag: 2.6,
            buoyancy_factor: 0.7,
            can_sleep: false,
            layer_bits: PhysicsLayer::WindCarrier.bit(),
            ..Default::default()
        }
    }

    pub fn sanitize(&mut self) {
        self.mass = sanitize_f32(self.mass, default_mass()).clamp(0.05, 50_000.0);
        self.restitution = sanitize_f32(self.restitution, default_restitution()).clamp(0.0, 0.98);
        self.friction = sanitize_f32(self.friction, default_friction()).clamp(0.0, 2.0);
        self.linear_damping = sanitize_f32(self.linear_damping, default_lin_damp()).clamp(0.0, 12.0);
        self.angular_damping = sanitize_f32(self.angular_damping, default_ang_damp()).clamp(0.0, 12.0);
        self.gravity_scale = sanitize_f32(self.gravity_scale, 1.0).clamp(-4.0, 6.0);
        self.wind_drag = sanitize_f32(self.wind_drag, default_wind_drag()).clamp(0.0, 20.0);
        self.buoyancy_factor = sanitize_f32(self.buoyancy_factor, default_buoyancy()).clamp(0.0, 8.0);
    }

    pub fn reset_runtime(&mut self) {
        self.linear_vel = self.initial_linear_vel;
        self.angular_vel = self.initial_angular_vel;
        self.sleeping = false;
        self.submerged_fraction = 0.0;
        self.contact_count = 0;
        self.last_impact_speed = 0.0;
    }
}

/// Mechanical constraint / joint type solved inside the XPBD/PGS island solver.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    Fixed,
    /// Spherical pendulum / wind chime / lantern joint with optional swing-cone angle limit.
    BallSocket {
        max_swing_deg: f32,
    },
    /// Single-axis door / sign / wheel hinge with optional angle limits.
    Hinge {
        axis: [f32; 3],
        min_deg: f32,
        max_deg: f32,
    },
    /// Elastic spring-damper tether.
    SpringDamper {
        stiffness: f32,
        damping: f32,
        rest_length: f32,
    },
    /// Maximum-distance rope / chain tether.
    Distance {
        max_distance: f32,
    },
}

impl Default for JointKind {
    fn default() -> Self {
        Self::BallSocket {
            max_swing_deg: 55.0,
        }
    }
}

fn default_joint_damping() -> f32 {
    0.25
}

/// First-class mechanical joint ECS component (`type_id = "physics_joint"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PhysicsJointComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub kind: JointKind,
    /// Anchor point in this entity's local space.
    #[serde(default)]
    pub anchor_local: [f32; 3],
    /// Optional target entity name to attach to; if `None`, pins directly to `world_anchor`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connected_entity_name: Option<String>,
    /// Anchor point in connected entity's local space.
    #[serde(default)]
    pub connected_anchor_local: [f32; 3],
    /// Optional fixed world-space anchor (if `None` and no connected entity, captured at Play start!).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_anchor: Option<[f32; 3]>,
    /// XPBD inverse stiffness (`0.0` = rigid, higher = softer springy compliance).
    #[serde(default)]
    pub compliance: f32,
    #[serde(default = "default_joint_damping")]
    pub damping: f32,
    /// Break threshold impulse/force (`0.0` = unbreakable).
    #[serde(default)]
    pub break_force: f32,

    #[serde(skip)]
    #[schemars(skip)]
    pub broken: bool,
}

impl Default for PhysicsJointComp {
    fn default() -> Self {
        Self {
            enabled: true,
            kind: JointKind::default(),
            anchor_local: [0.0, 0.35, 0.0],
            connected_entity_name: None,
            connected_anchor_local: [0.0; 3],
            world_anchor: None,
            compliance: 0.0005,
            damping: default_joint_damping(),
            break_force: 0.0,
            broken: false,
        }
    }
}

impl PhysicsJointComp {
    pub fn sanitize(&mut self) {
        self.compliance = sanitize_f32(self.compliance, 0.0005).clamp(0.0, 1.0);
        self.damping = sanitize_f32(self.damping, default_joint_damping()).clamp(0.0, 20.0);
        self.break_force = sanitize_f32(self.break_force, 0.0).clamp(0.0, 1_000_000.0);
    }

    pub fn reset_runtime(&mut self) {
        self.broken = false;
    }
}

/// Archetype for Verlet/XPBD soft strand simulation (`SoftStrandComp`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SoftStrandKind {
    /// Pinned horizontal/flowing ribbon whipped by 3D wind (ideal Wind Carrier!).
    #[default]
    SilkRibbon,
    /// Ground-rooted flexible grass stalk bending from wind, footsteps & burning thermal heat.
    FlexibleGrass,
    /// Gravity-hanging chain or wind chime cord.
    HangingChain,
    /// Vertical flag banner fluttering horizontally in wind.
    FlagStrip,
}

impl SoftStrandKind {
    pub const ALL: [Self; 4] = [
        Self::SilkRibbon,
        Self::FlexibleGrass,
        Self::HangingChain,
        Self::FlagStrip,
    ];
}

fn default_strand_segments() -> u8 {
    7
}
fn default_strand_seg_len() -> f32 {
    0.22
}
fn default_strand_stiffness() -> f32 {
    0.82
}
fn default_strand_damping() -> f32 {
    0.14
}
fn default_strand_wind_sens() -> f32 {
    1.8
}
fn default_strand_push_r() -> f32 {
    0.65
}
fn default_strand_thermal() -> f32 {
    1.4
}

/// Lightweight Verlet/XPBD soft-strand component (`type_id = "soft_strand"`).
/// Simulates fluttering silk ribbons, swaying flexible grass, and hanging cords in 3D wind!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SoftStrandComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub kind: SoftStrandKind,
    #[serde(default = "default_strand_segments")]
    pub segments: u8,
    #[serde(default = "default_strand_seg_len")]
    pub segment_length: f32,
    #[serde(default = "default_strand_stiffness")]
    pub stiffness: f32,
    #[serde(default = "default_strand_damping")]
    pub damping: f32,
    #[serde(default = "default_strand_wind_sens")]
    pub wind_sensitivity: f32,
    #[serde(default = "default_one")]
    pub gravity_scale: f32,
    /// Radius within which character capsules push/part this strand (grass parting / ribbon brush).
    #[serde(default = "default_strand_push_r")]
    pub player_push_radius: f32,
    /// Upward thermal shudder multiplier when this strand's entity is burning.
    #[serde(default = "default_strand_thermal")]
    pub thermal_flutter: f32,
    #[serde(default = "default_true")]
    pub pin_root: bool,
}

impl Default for SoftStrandComp {
    fn default() -> Self {
        Self {
            enabled: true,
            kind: SoftStrandKind::SilkRibbon,
            segments: default_strand_segments(),
            segment_length: default_strand_seg_len(),
            stiffness: default_strand_stiffness(),
            damping: default_strand_damping(),
            wind_sensitivity: default_strand_wind_sens(),
            gravity_scale: 0.45,
            player_push_radius: default_strand_push_r(),
            thermal_flutter: default_strand_thermal(),
            pin_root: true,
        }
    }
}

impl SoftStrandComp {
    pub fn silk_ribbon() -> Self {
        Self {
            kind: SoftStrandKind::SilkRibbon,
            segments: 8,
            segment_length: 0.24,
            stiffness: 0.78,
            damping: 0.12,
            wind_sensitivity: 2.35,
            gravity_scale: 0.35,
            player_push_radius: 0.75,
            thermal_flutter: 1.6,
            pin_root: true,
            enabled: true,
        }
    }

    pub fn flexible_grass() -> Self {
        Self {
            kind: SoftStrandKind::FlexibleGrass,
            segments: 4,
            segment_length: 0.18,
            stiffness: 0.90,
            damping: 0.22,
            wind_sensitivity: 1.45,
            gravity_scale: 0.15,
            player_push_radius: 0.72,
            thermal_flutter: 2.2,
            pin_root: true,
            enabled: true,
        }
    }

    pub fn sanitize(&mut self) {
        self.segments = self.segments.clamp(2, 16);
        self.segment_length = sanitize_f32(self.segment_length, 0.22).clamp(0.05, 1.5);
        self.stiffness = sanitize_f32(self.stiffness, 0.82).clamp(0.05, 1.0);
        self.damping = sanitize_f32(self.damping, 0.14).clamp(0.01, 0.95);
        self.wind_sensitivity = sanitize_f32(self.wind_sensitivity, 1.8).clamp(0.0, 10.0);
        self.gravity_scale = sanitize_f32(self.gravity_scale, 0.45).clamp(-2.0, 4.0);
        self.player_push_radius = sanitize_f32(self.player_push_radius, 0.65).clamp(0.0, 4.0);
        self.thermal_flutter = sanitize_f32(self.thermal_flutter, 1.4).clamp(0.0, 8.0);
    }
}

fn default_flow_rate() -> f32 {
    0.85
}
fn default_flow_radius() -> f32 {
    0.95
}
fn default_max_depth() -> f32 {
    0.55
}
fn default_spread_speed() -> f32 {
    2.6
}
fn default_evap_rate() -> f32 {
    0.018
}
fn default_water_color() -> [u8; 3] {
    [42, 178, 255]
}

/// Real-time 2.5D shallow-water spring / source (`type_id = "water_flow_source"`).
/// Feeds `WaterFlowField` so water flows downhill, splits around obstacles, ripples, floats crates,
/// and extinguishes fires along its wet flow path!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WaterFlowSourceComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Volume of water poured per second (m³/s scaled to grid depth).
    #[serde(default = "default_flow_rate")]
    pub flow_rate: f32,
    /// Footprint radius of the spring emitter (meters).
    #[serde(default = "default_flow_radius")]
    pub radius: f32,
    /// Initial horizontal push velocity `[vx, vz]` (m/s) guiding the stream outflow.
    #[serde(default)]
    pub initial_velocity: [f32; 2],
    /// Soft equilibrium depth cap at the spring source (meters).
    #[serde(default = "default_max_depth")]
    pub max_depth: f32,
    /// Horizontal hydraulic gravity / flow acceleration multiplier.
    #[serde(default = "default_spread_speed")]
    pub spread_speed: f32,
    /// Gentle drainage/evaporation rate so puddles settle cleanly without infinite overflow.
    #[serde(default = "default_evap_rate")]
    pub evaporation_rate: f32,
    #[serde(default = "default_water_color")]
    pub color: [u8; 3],
}

impl Default for WaterFlowSourceComp {
    fn default() -> Self {
        Self {
            enabled: true,
            flow_rate: default_flow_rate(),
            radius: default_flow_radius(),
            initial_velocity: [0.0, 1.2],
            max_depth: default_max_depth(),
            spread_speed: default_spread_speed(),
            evaporation_rate: default_evap_rate(),
            color: default_water_color(),
        }
    }
}

impl WaterFlowSourceComp {
    pub fn sanitize(&mut self) {
        self.flow_rate = sanitize_f32(self.flow_rate, 0.85).clamp(0.0, 10.0);
        self.radius = sanitize_f32(self.radius, 0.95).clamp(0.15, 8.0);
        self.max_depth = sanitize_f32(self.max_depth, 0.55).clamp(0.05, 4.0);
        self.spread_speed = sanitize_f32(self.spread_speed, 2.6).clamp(0.2, 12.0);
        self.evaporation_rate = sanitize_f32(self.evaporation_rate, 0.018).clamp(0.0, 0.5);
    }
}

/// Global solver configuration shared by `PhysicsWorld` and Studio's `Physics Workbench`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PhysicsWorldConfig {
    pub enabled: bool,
    pub paused: bool,
    pub gravity: [f32; 3],
    pub substeps: u32,
    pub solver_iterations: u32,
    pub sleep_linear_threshold: f32,
    pub sleep_angular_threshold: f32,
    pub sleep_delay_sec: f32,
    pub baumgarte_beta: f32,
    pub penetration_slop: f32,
    pub max_particles: usize,
    pub water_flow_enabled: bool,
    pub wind_coupling_scale: f32,
    /// Symmetric 8×8 layer collision bitmask matrix (row `i` bit `j` = layer `i` collides with `j`).
    pub collision_matrix: [u32; 8],
}

impl Default for PhysicsWorldConfig {
    fn default() -> Self {
        let mut matrix = [0xFFu32; 8];
        // Triggers do not generate solid rigid contacts
        matrix[PhysicsLayer::Trigger.index()] = 0;
        for row in &mut matrix {
            *row &= !PhysicsLayer::Trigger.bit();
        }
        // Foliage doesn't block solid bodies (soft parting handled by SoftStrand)
        matrix[PhysicsLayer::Foliage.index()] = 0;
        for row in &mut matrix {
            *row &= !PhysicsLayer::Foliage.bit();
        }
        Self {
            enabled: true,
            paused: false,
            gravity: [0.0, -18.5, 0.0],
            substeps: 3,
            solver_iterations: 8,
            sleep_linear_threshold: 0.08,
            sleep_angular_threshold: 0.10,
            sleep_delay_sec: 0.55,
            baumgarte_beta: 0.24,
            penetration_slop: 0.008,
            max_particles: 384,
            water_flow_enabled: true,
            wind_coupling_scale: 1.0,
            collision_matrix: matrix,
        }
    }
}

impl PhysicsWorldConfig {
    #[inline]
    pub fn layers_collide(&self, layer_a: u32, mask_a: u32, layer_b: u32, mask_b: u32) -> bool {
        if (layer_a & mask_b) == 0 || (layer_b & mask_a) == 0 {
            return false;
        }
        for i in 0..8 {
            if (layer_a & (1u32 << i)) != 0 && (self.collision_matrix[i] & layer_b) != 0 {
                return true;
            }
        }
        false
    }

    pub fn toggle_layer_pair(&mut self, a: usize, b: usize) {
        if a >= 8 || b >= 8 {
            return;
        }
        let bit_b = 1u32 << b;
        let bit_a = 1u32 << a;
        let cur = (self.collision_matrix[a] & bit_b) != 0;
        if cur {
            self.collision_matrix[a] &= !bit_b;
            self.collision_matrix[b] &= !bit_a;
        } else {
            self.collision_matrix[a] |= bit_b;
            self.collision_matrix[b] |= bit_a;
        }
    }
}

/// Real-time solver performance & simulation statistics displayed in Studio's Physics Workbench.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct PhysicsStats {
    pub dynamic_bodies: usize,
    pub active_bodies: usize,
    pub sleeping_bodies: usize,
    pub static_colliders: usize,
    pub kinematic_bodies: usize,
    pub contact_manifolds: usize,
    pub contact_points: usize,
    pub island_count: usize,
    pub joint_count: usize,
    pub soft_strands: usize,
    pub active_particles: usize,
    pub wet_water_cells: usize,
    pub total_water_volume: f32,
    pub last_step_us: u64,
    pub broadphase_pairs: usize,
}

/// Debug rendering snapshot for Studio / GM `showPhysicsGzimos` overlays.
#[derive(Clone, Debug)]
pub struct PhysicsDebugBody {
    pub entity_id: EntityId,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
    pub scale: [f32; 3],
    pub shape: PhysicsShape,
    pub mode: RigidBodyMode,
    pub sleeping: bool,
    pub linear_vel: [f32; 3],
    pub angular_vel: [f32; 3],
}

#[derive(Copy, Clone, Debug)]
pub struct PhysicsDebugContact {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub penetration: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct PhysicsDebugJoint {
    pub anchor_a: [f32; 3],
    pub anchor_b: [f32; 3],
    pub broken: bool,
}

#[derive(Clone, Debug)]
pub struct PhysicsDebugStrand {
    pub entity_id: EntityId,
    pub kind: SoftStrandKind,
    pub nodes: Vec<[f32; 3]>,
}

#[derive(Copy, Clone, Debug)]
pub struct PhysicsDebugFlowCell {
    pub pos: [f32; 3],
    pub depth: f32,
    pub vel_xz: [f32; 2],
}

#[derive(Copy, Clone, Debug)]
pub struct PhysicsDebugParticle {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub color: [u8; 3],
    pub radius: f32,
}

#[derive(Clone, Debug, Default)]
pub struct PhysicsDebugSnapshot {
    pub bodies: Vec<PhysicsDebugBody>,
    pub contacts: Vec<PhysicsDebugContact>,
    pub joints: Vec<PhysicsDebugJoint>,
    pub strands: Vec<PhysicsDebugStrand>,
    pub flow_cells: Vec<PhysicsDebugFlowCell>,
    pub particles: Vec<PhysicsDebugParticle>,
}
