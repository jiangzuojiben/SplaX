use engine_core::render_settings::{AnimMode, AssetId, FootprintShape};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::types::SplatSliceHandle;
use glam::{EulerRot, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Stable persistent entity identifier surviving Edit<->Play snapshots, serialization, and CLI/RPC calls.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct EntityId(pub u64);

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Name(pub String);

/// Local activation state of a scene node (like Unity `GameObject.activeSelf`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Active(pub bool);

impl Default for Active {
    fn default() -> Self {
        Self(true)
    }
}

/// Hierarchy-cascaded activation state (`self.active && parent.effective_active`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EffectiveActive(pub bool);

impl Default for EffectiveActive {
    fn default() -> Self {
        Self(true)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct Tags(pub Vec<String>);

impl Tags {
    pub fn has(&self, tag: &str) -> bool {
        self.0.iter().any(|t| t.eq_ignore_ascii_case(tag))
    }
}

#[derive(Copy, Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Transform {
    pub pos: [f32; 3],
    pub rot_deg: [f32; 3],
    pub scale: [f32; 3],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            rot_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl Transform {
    pub fn to_mat4(&self) -> Mat4 {
        let q = Quat::from_euler(
            EulerRot::YXZ,
            self.rot_deg[1].to_radians(),
            self.rot_deg[0].to_radians(),
            self.rot_deg[2].to_radians(),
        );
        Mat4::from_scale_rotation_translation(Vec3::from(self.scale), q, Vec3::from(self.pos))
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct GlobalTransform(pub Mat4);

#[derive(Copy, Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Parent(pub EntityId);

#[derive(Clone, Debug, Default)]
pub struct Children(pub Vec<EntityId>);

// ─────────────────────────── Geometry & Asset Sources (Orthogonal) ───────────────────────────

/// Reference to a cached local-space `SplatAsset` inside `AssetServer` (e.g. `.ply`, `.splat`, `.bin`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SplatAssetRefComp {
    #[serde(default)]
    pub asset: AssetId,
    /// Optional disk path / URI so scenes referencing external `.ply`/`.splat` files reload cleanly.
    #[serde(default)]
    pub source_uri: Option<String>,
}

fn default_splat_scale() -> f32 {
    0.85
}
fn default_anisotropy() -> f32 {
    0.25
}
fn default_jitter() -> f32 {
    0.25
}

/// Pure geometric SDF shape source (position/rotation/scale live strictly on `Transform`;
/// colors/footprint live strictly on `PixelMaterialComp`; animation on `ProceduralAnimComp`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ProceduralSdfComp {
    pub shape: SdfShape,
    #[serde(default)]
    pub op: CsgOp,
    #[serde(default)]
    pub res_override: Option<f32>,
    #[serde(default = "default_splat_scale")]
    pub splat_scale: f32,
    #[serde(default = "default_anisotropy")]
    pub anisotropy: f32,
    #[serde(default = "default_jitter")]
    pub jitter: f32,
}

impl Default for ProceduralSdfComp {
    fn default() -> Self {
        Self {
            shape: SdfShape::Sphere { radius: 0.45 },
            op: CsgOp::Union,
            res_override: None,
            splat_scale: default_splat_scale(),
            anisotropy: default_anisotropy(),
            jitter: default_jitter(),
        }
    }
}

/// Explicit CSG boolean container: child `ProceduralSdfComp` entities under a `CsgGroupComp`
/// parent are jointly CSG-evaluated and cached as one group asset, while standalone entities
/// outside CSG groups remain independently cached and zero-rebake instanced.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct CsgGroupComp {
    #[serde(default)]
    pub resolution: Option<f32>,
}

/// Pure volumetric particle-cloud generator (position on `Transform`, colors on `PixelMaterialComp`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ParticleVolumeComp {
    pub half_extents: [f32; 3],
    pub count: usize,
    pub radius: f32,
    #[serde(default)]
    pub seed: u32,
}

impl Default for ParticleVolumeComp {
    fn default() -> Self {
        Self {
            half_extents: [0.5, 0.35, 0.5],
            count: 250,
            radius: 0.08,
            seed: 42,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum ClothPinMode {
    None,
    #[default]
    TopEdge,
    TopCorners,
    LeftEdge,
}

fn default_stiff() -> f32 {
    0.85
}
fn default_bend() -> f32 {
    0.25
}

/// Pure 2D cloth grid topology & XPBD mechanics (appearance lives on `PixelMaterialComp`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ClothSheetComp {
    pub cols: u32,
    pub rows: u32,
    pub spacing: f32,
    #[serde(default)]
    pub pin_mode: ClothPinMode,
    #[serde(default = "default_stiff")]
    pub stretch_stiffness: f32,
    #[serde(default = "default_bend")]
    pub bend_stiffness: f32,
    /// Stretch ratio above which cloth links tear (0.0 disables tearing; e.g. 2.2 tears under pull).
    #[serde(default)]
    pub tear_stretch_ratio: f32,
}

impl Default for ClothSheetComp {
    fn default() -> Self {
        Self {
            cols: 12,
            rows: 9,
            spacing: 0.11,
            pin_mode: ClothPinMode::LeftEdge,
            stretch_stiffness: default_stiff(),
            bend_stiffness: default_bend(),
            tear_stretch_ratio: 2.4,
        }
    }
}

// ─────────────────────────── Shared Material & Procedural Animation ───────────────────────────

fn default_opacity() -> f32 {
    0.96
}
fn default_outline_group() -> u16 {
    1
}

/// Shared pixel-art surface material component usable by SDFs, imported `.ply`/`.splat` assets,
/// Particle Volumes, and Cloth Sheets alike.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PixelMaterialComp {
    pub color: [u8; 3],
    #[serde(default)]
    pub color_alt: Option<[u8; 3]>,
    #[serde(default)]
    pub ramp_id: u8,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    #[serde(default)]
    pub color_noise: f32,
    /// Semantic outline group ID used for 1px pixel-art crease outlines (decoupled from picking!).
    #[serde(default = "default_outline_group")]
    pub outline_group_id: u16,
    /// For imported `.ply`/`.splat` assets with per-splat RGB, `false` preserves original colors
    /// while `true` overrides/tints them with `color`.
    #[serde(default)]
    pub tint_override: bool,
}

impl Default for PixelMaterialComp {
    fn default() -> Self {
        Self {
            color: [160, 210, 255],
            color_alt: None,
            ramp_id: 0,
            footprint: FootprintShape::HardDisc,
            opacity: default_opacity(),
            color_noise: 0.06,
            outline_group_id: default_outline_group(),
            tint_override: false,
        }
    }
}

/// Optional GPU-evaluated ambient/procedural motion component attachable to ANY renderable entity.
#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProceduralAnimComp {
    #[serde(default)]
    pub mode: AnimMode,
    #[serde(default)]
    pub speed: f32,
    #[serde(default)]
    pub range: f32,
}

#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SplatSliceComp(pub SplatSliceHandle);

// ─────────────────────────── Physics Components (Orthogonal) ───────────────────────────

/// Unified PhysGaussian MLS-MPM material archetype (all 6 materials + kinematic rigid collider).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum MpmMaterialKind {
    #[default]
    Elastic = 0,
    Fluid = 1,
    Sand = 2,
    Snow = 3,
    DynamicRigid = 4,
    KinematicRigid = 5,
    Cloth = 6,
}

fn default_youngs() -> f32 {
    1200.0
}
fn default_poissons() -> f32 {
    0.28
}
fn default_density() -> f32 {
    1.0
}
fn default_yield_c() -> f32 {
    0.025
}
fn default_yield_s() -> f32 {
    0.0075
}
fn default_friction() -> f32 {
    35.0
}
fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MpmBodyComp {
    pub material: MpmMaterialKind,
    #[serde(default = "default_youngs")]
    pub youngs_modulus: f32,
    #[serde(default = "default_poissons")]
    pub poissons_ratio: f32,
    #[serde(default = "default_density")]
    pub density: f32,
    #[serde(default = "default_yield_c")]
    pub yield_compress: f32,
    #[serde(default = "default_yield_s")]
    pub yield_stretch: f32,
    #[serde(default = "default_friction")]
    pub friction_angle_deg: f32,
    /// Emit hidden volumetric interior particles during SDF baking so solids hold volumetric stiffness.
    #[serde(default = "default_true")]
    pub fill_interior: bool,
    #[serde(default)]
    pub initial_velocity: [f32; 3],
    /// Kinematic rigid body linear velocity (used when `material == KinematicRigid`).
    #[serde(default)]
    pub kinematic_vel: [f32; 3],
    /// Kinematic harmonic oscillation amplitude & frequency (e.g. moving platforms / pendulums).
    #[serde(default)]
    pub kinematic_osc_amp: [f32; 3],
    #[serde(default)]
    pub kinematic_osc_freq: f32,
}

impl Default for MpmBodyComp {
    fn default() -> Self {
        Self {
            material: MpmMaterialKind::Elastic,
            youngs_modulus: default_youngs(),
            poissons_ratio: default_poissons(),
            density: default_density(),
            yield_compress: default_yield_c(),
            yield_stretch: default_yield_s(),
            friction_angle_deg: default_friction(),
            fill_interior: true,
            initial_velocity: [0.0; 3],
            kinematic_vel: [0.0; 3],
            kinematic_osc_amp: [0.0; 3],
            kinematic_osc_freq: 0.0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum ForceFieldKind {
    #[default]
    Wind,
    Vortex,
    RadialExplosion,
    GravityZone,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ForceFieldComp {
    pub kind: ForceFieldKind,
    pub strength: f32,
    pub radius: f32,
    #[serde(default = "default_dir")]
    pub direction: [f32; 3],
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_dir() -> [f32; 3] {
    [1.0, 0.0, 0.0]
}

fn default_light_color() -> [f32; 3] {
    [1.0, 0.96, 0.88]
}
fn default_light_intensity() -> f32 {
    0.88
}
fn default_light_ambient() -> f32 {
    0.34
}

/// First-class scene directional sun light. Light rays travel along the entity's local `-Z` axis
/// (so `sun_dir` pointing toward the light source is local `+Z` transformed by `GlobalTransform`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DirectionalLightComp {
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_light_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_ambient")]
    pub ambient: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for DirectionalLightComp {
    fn default() -> Self {
        Self {
            color: default_light_color(),
            intensity: default_light_intensity(),
            ambient: default_light_ambient(),
            enabled: true,
        }
    }
}

fn default_fov_y_deg() -> f32 {
    38.0
}
fn default_ortho_half_h() -> f32 {
    2.6
}
fn default_cam_near() -> f32 {
    0.1
}
fn default_cam_far() -> f32 {
    200.0
}
fn default_focus_dist() -> f32 {
    9.0
}

/// First-class scene camera entity (looks down its local `-Z` axis with `+Y` up).
/// Adopted automatically by `claw-player` on startup when `is_primary == true`,
/// and previewable live inside `claw-studio`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CameraComp {
    #[serde(default)]
    pub projection: engine_core::camera::ProjectionMode,
    #[serde(default = "default_fov_y_deg")]
    pub fov_y_deg: f32,
    #[serde(default = "default_ortho_half_h")]
    pub ortho_half_height: f32,
    #[serde(default = "default_cam_near")]
    pub near: f32,
    #[serde(default = "default_cam_far")]
    pub far: f32,
    #[serde(default = "default_focus_dist")]
    pub focus_distance: f32,
    #[serde(default)]
    pub is_primary: bool,
}

impl Default for CameraComp {
    fn default() -> Self {
        Self {
            projection: engine_core::camera::ProjectionMode::Orthographic,
            fov_y_deg: default_fov_y_deg(),
            ortho_half_height: default_ortho_half_h(),
            near: default_cam_near(),
            far: default_cam_far(),
            focus_distance: default_focus_dist(),
            is_primary: true,
        }
    }
}

// ─────────────────────────── Gameplay Framework: GAS & Luau Scripting ───────────────────────────

pub use engine_gas::AbilitySystemComp;

/// Typed parameter value exposed from a Luau `ScriptComp` to `.ron`/`.json` scenes and Studio Inspector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScriptValue {
    Bool(bool),
    Number(f64),
    String(String),
    Vec3([f32; 3]),
}

/// First-class Luau behavior script component attached to any ECS entity.
/// Executed strictly during Play mode (sandboxing & hot-reload managed by `engine-script`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ScriptComp {
    /// Script module path relative to project `scripts/` directory (e.g. `"behaviors/training_dummy"`).
    pub script_path: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub params: std::collections::BTreeMap<String, ScriptValue>,
}

impl Default for ScriptComp {
    fn default() -> Self {
        Self {
            script_path: "behaviors/default_actor".to_string(),
            enabled: true,
            params: std::collections::BTreeMap::new(),
        }
    }
}
