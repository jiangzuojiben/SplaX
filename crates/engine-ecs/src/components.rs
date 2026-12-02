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
fn default_roughness() -> f32 {
    0.55
}
fn default_specular() -> f32 {
    0.5
}
fn default_ao() -> f32 {
    1.0
}
fn default_cc_roughness() -> f32 {
    0.1
}
fn default_sss_color() -> [u8; 3] {
    [255, 180, 140]
}
fn default_sss_opacity() -> f32 {
    0.5
}

/// Unreal Engine 5.9-inspired PBR shading model selector (plus Track B `VolumetricMedia`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShadingModel {
    Unlit = 0,
    #[default]
    DefaultLit = 1,
    Subsurface = 2,
    TwoSidedFoliage = 3,
    ClearCoat = 4,
    Cloth = 5,
    VolumetricMedia = 6,
}

impl ShadingModel {
    pub const ALL: [ShadingModel; 7] = [
        ShadingModel::Unlit,
        ShadingModel::DefaultLit,
        ShadingModel::Subsurface,
        ShadingModel::TwoSidedFoliage,
        ShadingModel::ClearCoat,
        ShadingModel::Cloth,
        ShadingModel::VolumetricMedia,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ShadingModel::Unlit => "Unlit",
            ShadingModel::DefaultLit => "Default Lit",
            ShadingModel::Subsurface => "Subsurface",
            ShadingModel::TwoSidedFoliage => "Two-Sided Foliage",
            ShadingModel::ClearCoat => "Clear Coat",
            ShadingModel::Cloth => "Cloth (Fuzz)",
            ShadingModel::VolumetricMedia => "Volumetric Media (3DGS)",
        }
    }
}

/// Per-material palette quantization policy inside `StylizedHdrToPixel` / `Hd2dPbr`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MaterialPaletteMode {
    #[default]
    SceneDefault = 0,
    ColorRamp = 1,
    OklabPalette = 2,
    TrueColor = 3,
}

impl MaterialPaletteMode {
    pub const ALL: [MaterialPaletteMode; 4] = [
        MaterialPaletteMode::SceneDefault,
        MaterialPaletteMode::ColorRamp,
        MaterialPaletteMode::OklabPalette,
        MaterialPaletteMode::TrueColor,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MaterialPaletteMode::SceneDefault => "Scene Default",
            MaterialPaletteMode::ColorRamp => "Color Ramp (4-Step)",
            MaterialPaletteMode::OklabPalette => "OKLab Palette",
            MaterialPaletteMode::TrueColor => "True Color",
        }
    }
}

fn default_mat_vol_density() -> f32 {
    2.2
}
fn default_mat_vol_absorption() -> f32 {
    1.0
}
fn default_mat_vol_phase_g_fwd() -> f32 {
    0.58
}
fn default_mat_vol_phase_g_back() -> f32 {
    -0.22
}
fn default_mat_vol_phase_blend() -> f32 {
    0.72
}
fn default_mat_vol_multi_scatter() -> f32 {
    0.55
}
fn default_mat_vol_true() -> bool {
    true
}

/// Unified PBR + Pixel-Art surface material component usable by SDFs, imported `.ply`/`.splat`
/// assets, Particle Volumes, CSG children, and Cloth Sheets alike.
/// When `shading_model == ShadingModel::VolumetricMedia`, the `vol_*` optical fields drive
/// Track B Native Volumetric Gaussian Beer-Lambert integration & 4-Moment MBOIT shadows!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MaterialComp {
    // --- Core Surface PBR (UE 5.9 parameterization) ---
    #[serde(alias = "base_color")]
    pub color: [u8; 3],
    #[serde(default)]
    pub color_alt: Option<[u8; 3]>,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default = "default_specular")]
    pub specular: f32,
    #[serde(default = "default_ao")]
    pub ao: f32,
    #[serde(default)]
    pub emissive_color: [f32; 3],
    #[serde(default)]
    pub emissive_intensity: f32,

    // --- Extended UE 5.9 Shading Models ---
    #[serde(default)]
    pub shading_model: ShadingModel,
    #[serde(default)]
    pub clear_coat: f32,
    #[serde(default = "default_cc_roughness")]
    pub clear_coat_roughness: f32,
    #[serde(default = "default_sss_color")]
    pub subsurface_color: [u8; 3],
    #[serde(default = "default_sss_opacity")]
    pub subsurface_opacity: f32,

    // --- Track B Volumetric Media Parameters (active when `shading_model == VolumetricMedia`) ---
    #[serde(default = "default_mat_vol_density")]
    pub vol_density: f32,
    #[serde(default = "default_mat_vol_absorption")]
    pub vol_absorption: f32,
    #[serde(default = "default_mat_vol_phase_g_fwd")]
    pub vol_phase_g_fwd: f32,
    #[serde(default = "default_mat_vol_phase_g_back")]
    pub vol_phase_g_back: f32,
    #[serde(default = "default_mat_vol_phase_blend")]
    pub vol_phase_lobe_blend: f32,
    #[serde(default)]
    pub vol_blackbody_temp_k: f32,
    #[serde(default)]
    pub vol_blackbody_intensity: f32,
    #[serde(default = "default_mat_vol_multi_scatter")]
    pub vol_multi_scatter: f32,
    #[serde(default = "default_mat_vol_true")]
    pub vol_cast_shadow: bool,
    #[serde(default = "default_mat_vol_true")]
    pub vol_receive_shadows: bool,
    #[serde(default)]
    pub vol_stylize_mode: VolumeStylizeMode,

    // --- Pixel-Art Stylization (100% preserved) ---
    #[serde(default)]
    pub ramp_id: u8,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default)]
    pub color_noise: f32,
    /// Semantic outline group ID used for 1px pixel-art crease outlines (decoupled from picking!).
    #[serde(default = "default_outline_group")]
    pub outline_group_id: u16,
    #[serde(default)]
    pub palette_mode: MaterialPaletteMode,
    /// Force crisp Bayer alpha & ignore global footprint override for this material.
    #[serde(default)]
    pub pixel_override: bool,
    /// For imported `.ply`/`.splat` assets with per-splat RGB, `false` preserves original colors
    /// while `true` overrides/tints them with `color`.
    #[serde(default)]
    pub tint_override: bool,
}

/// Backwards-compatible alias for existing scene/inspector/API references.
pub type PixelMaterialComp = MaterialComp;

impl Default for MaterialComp {
    fn default() -> Self {
        Self {
            color: [160, 210, 255],
            color_alt: None,
            opacity: default_opacity(),
            metallic: 0.0,
            roughness: default_roughness(),
            specular: default_specular(),
            ao: default_ao(),
            emissive_color: [0.0, 0.0, 0.0],
            emissive_intensity: 0.0,
            shading_model: ShadingModel::DefaultLit,
            clear_coat: 0.0,
            clear_coat_roughness: default_cc_roughness(),
            subsurface_color: default_sss_color(),
            subsurface_opacity: default_sss_opacity(),
            vol_density: default_mat_vol_density(),
            vol_absorption: default_mat_vol_absorption(),
            vol_phase_g_fwd: default_mat_vol_phase_g_fwd(),
            vol_phase_g_back: default_mat_vol_phase_g_back(),
            vol_phase_lobe_blend: default_mat_vol_phase_blend(),
            vol_blackbody_temp_k: 0.0,
            vol_blackbody_intensity: 0.0,
            vol_multi_scatter: default_mat_vol_multi_scatter(),
            vol_cast_shadow: true,
            vol_receive_shadows: true,
            vol_stylize_mode: VolumeStylizeMode::SceneDefault,
            ramp_id: 0,
            footprint: FootprintShape::HardDisc,
            color_noise: 0.06,
            outline_group_id: default_outline_group(),
            palette_mode: MaterialPaletteMode::SceneDefault,
            pixel_override: false,
            tint_override: false,
        }
    }
}

impl MaterialComp {
    /// Returns true ONLY when editing from `prev` to `self` requires CPU splat re-baking
    /// (i.e. per-splat baked procedural color variation `color_alt` / `color_noise` changed,
    /// or baked procedural base `color` changed when not using GPU tint override).
    /// All PBR parameters, VolumetricMedia optical params, emissive, shading model, clearcoat, SSS,
    /// footprint, ramp, outline group, opacity, and palette mode update in O(1) via `MaterialGpu` with ZERO rebake!
    pub fn requires_cpu_rebake(&self, prev: &MaterialComp, is_external: bool) -> bool {
        if is_external {
            return false;
        }
        if self.color_alt != prev.color_alt
            || self.color_noise.to_bits() != prev.color_noise.to_bits()
        {
            return true;
        }
        if self.color != prev.color && !self.tint_override {
            return true;
        }
        false
    }

    /// Pack into the 64-byte `MaterialGpu` storage buffer entry.
    pub fn to_gpu(&self, override_meta: bool) -> engine_splat::types::MaterialGpu {
        let gpu = engine_splat::types::MaterialGpu::from_params(
            self.color,
            self.opacity,
            self.metallic,
            self.roughness,
            self.specular,
            self.ao,
            self.emissive_color,
            self.emissive_intensity,
            self.shading_model as u8,
            self.clear_coat,
            self.clear_coat_roughness,
            self.subsurface_color,
            self.subsurface_opacity,
            self.footprint,
            self.ramp_id,
            self.outline_group_id,
            self.palette_mode as u8,
            self.pixel_override,
            self.tint_override,
            override_meta,
        );
        if self.shading_model == ShadingModel::VolumetricMedia {
            gpu.with_volumetric_media_params(
                self.vol_density,
                self.vol_absorption,
                self.vol_phase_g_fwd,
                self.vol_phase_g_back,
                self.vol_phase_lobe_blend,
                self.vol_blackbody_temp_k,
                self.vol_blackbody_intensity,
                self.vol_multi_scatter,
                self.vol_stylize_mode as u8,
                self.vol_cast_shadow,
                self.vol_receive_shadows,
            )
        } else {
            gpu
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

/// Unified PhysGaussian MLS-MPM material archetype (all 6 solid/fluid materials + Smoke volumetric media).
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
    Smoke = 7,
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

fn default_shadow_bias() -> f32 {
    0.0025
}
fn default_normal_bias() -> f32 {
    0.045
}
fn default_contact_len() -> f32 {
    0.45
}
fn default_cascades() -> u8 {
    2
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
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    #[serde(default = "default_shadow_bias")]
    pub shadow_bias: f32,
    #[serde(default = "default_normal_bias")]
    pub normal_bias: f32,
    #[serde(default = "default_contact_len")]
    pub contact_shadow_length: f32,
    #[serde(default = "default_cascades")]
    pub cascade_count: u8,
}

impl Default for DirectionalLightComp {
    fn default() -> Self {
        Self {
            color: default_light_color(),
            intensity: default_light_intensity(),
            ambient: default_light_ambient(),
            enabled: true,
            cast_shadows: true,
            shadow_bias: default_shadow_bias(),
            normal_bias: default_normal_bias(),
            contact_shadow_length: default_contact_len(),
            cascade_count: default_cascades(),
        }
    }
}

fn default_point_intensity() -> f32 {
    4.0
}
fn default_light_radius() -> f32 {
    6.0
}
fn default_source_radius() -> f32 {
    0.15
}
fn default_falloff_exp() -> f32 {
    2.0
}
fn default_spot_inner() -> f32 {
    18.0
}
fn default_spot_outer() -> f32 {
    36.0
}
fn default_rect_dim() -> f32 {
    1.2
}

/// Local omnidirectional point light (UE 5.9 inverse-square + smooth windowing & sphere horizon wrap).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PointLightComp {
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_point_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_radius")]
    pub radius: f32,
    #[serde(default = "default_source_radius")]
    pub source_radius: f32,
    #[serde(default = "default_falloff_exp")]
    pub falloff_exponent: f32,
    #[serde(default = "default_true")]
    pub use_inverse_squared: bool,
    #[serde(default)]
    pub cast_shadows: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for PointLightComp {
    fn default() -> Self {
        Self {
            color: [1.0, 0.85, 0.65],
            intensity: default_point_intensity(),
            radius: default_light_radius(),
            source_radius: default_source_radius(),
            falloff_exponent: default_falloff_exp(),
            use_inverse_squared: true,
            cast_shadows: false,
            enabled: true,
        }
    }
}

/// Local directional spotlight shining along local `-Z` axis with smooth inner/outer cone attenuation.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SpotLightComp {
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_point_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_radius")]
    pub radius: f32,
    #[serde(default = "default_source_radius")]
    pub source_radius: f32,
    #[serde(default = "default_spot_inner")]
    pub inner_cone_deg: f32,
    #[serde(default = "default_spot_outer")]
    pub outer_cone_deg: f32,
    #[serde(default = "default_falloff_exp")]
    pub falloff_exponent: f32,
    #[serde(default = "default_true")]
    pub use_inverse_squared: bool,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for SpotLightComp {
    fn default() -> Self {
        Self {
            color: [1.0, 0.94, 0.82],
            intensity: 6.0,
            radius: 10.0,
            source_radius: default_source_radius(),
            inner_cone_deg: default_spot_inner(),
            outer_cone_deg: default_spot_outer(),
            falloff_exponent: default_falloff_exp(),
            use_inverse_squared: true,
            cast_shadows: true,
            enabled: true,
        }
    }
}

/// Local rectangular area light shining along local `-Z` axis.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RectLightComp {
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_point_intensity")]
    pub intensity: f32,
    #[serde(default = "default_light_radius")]
    pub radius: f32,
    #[serde(default = "default_rect_dim")]
    pub width: f32,
    #[serde(default = "default_rect_dim")]
    pub height: f32,
    #[serde(default)]
    pub cast_shadows: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for RectLightComp {
    fn default() -> Self {
        Self {
            color: [0.92, 0.96, 1.0],
            intensity: default_point_intensity(),
            radius: 8.0,
            width: default_rect_dim(),
            height: default_rect_dim(),
            cast_shadows: false,
            enabled: true,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SkyLightMode {
    #[default]
    ThreeStopGradient,
    ProceduralAtmosphere,
}

fn default_zenith() -> [f32; 3] {
    [0.24, 0.44, 0.82]
}
fn default_horizon() -> [f32; 3] {
    [0.62, 0.74, 0.92]
}
fn default_ground() -> [f32; 3] {
    [0.18, 0.16, 0.22]
}
fn default_one() -> f32 {
    1.0
}

/// Scene Sky Light driving Tier 1 L2 Spherical Harmonics diffuse IBL + pre-filtered GGX specular cubemap.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SkyLightComp {
    #[serde(default)]
    pub mode: SkyLightMode,
    #[serde(default = "default_zenith")]
    pub zenith_color: [f32; 3],
    #[serde(default = "default_horizon")]
    pub horizon_color: [f32; 3],
    #[serde(default = "default_ground")]
    pub ground_color: [f32; 3],
    #[serde(default = "default_one")]
    pub intensity: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for SkyLightComp {
    fn default() -> Self {
        Self {
            mode: SkyLightMode::ThreeStopGradient,
            zenith_color: default_zenith(),
            horizon_color: default_horizon(),
            ground_color: default_ground(),
            intensity: 1.0,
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

// ─────────────────────────── Smolder Real-Time Volumetric Framework ───────────────────────────

pub use engine_core::render_settings::VolumeStylizeMode;
pub use engine_volume::VolumePresetKind;

/// Analytical shape primitive used by `VolumeSourceKind::Procedural`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VolumeProceduralShape {
    #[default]
    Sphere = 0,
    Box = 1,
    Cylinder = 2,
    Plume = 3,
}

impl VolumeProceduralShape {
    pub const ALL: [VolumeProceduralShape; 4] = [
        VolumeProceduralShape::Sphere,
        VolumeProceduralShape::Box,
        VolumeProceduralShape::Cylinder,
        VolumeProceduralShape::Plume,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Sphere => "Sphere",
            Self::Box => "Box",
            Self::Cylinder => "Cylinder",
            Self::Plume => "Rising Plume",
        }
    }
}

fn default_fbm_octaves() -> u32 {
    3
}
fn default_fbm_scale() -> f32 {
    3.5
}
fn default_edge_softness() -> f32 {
    0.22
}
fn default_scroll_vel() -> [f32; 3] {
    [0.0, -0.45, 0.0]
}
fn default_vol_fps() -> f32 {
    12.0
}
fn default_sim_grid_res() -> u32 {
    32
}
fn default_buoyancy() -> f32 {
    2.4
}
fn default_vorticity() -> f32 {
    1.8
}
fn default_dissipation() -> f32 {
    0.96
}
fn default_emitter_radius() -> f32 {
    0.22
}
fn default_mpm_splat_radius() -> f32 {
    0.28
}
fn default_vol_albedo() -> [f32; 3] {
    [0.86, 0.88, 0.92]
}
fn default_vol_density() -> f32 {
    2.2
}
fn default_phase_fwd() -> f32 {
    0.55
}
fn default_phase_back() -> f32 {
    -0.20
}
fn default_phase_blend() -> f32 {
    0.72
}
fn default_multi_scatter() -> f32 {
    0.45
}

/// Data source driving a `VolumeComp` entity (Smolder unified 3-tier volume model).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum VolumeSourceKind {
    /// Zero-asset analytical SDF + animated 3D FBM noise (instant editor drag-and-drop).
    Procedural {
        #[serde(default)]
        shape: VolumeProceduralShape,
        #[serde(default = "default_fbm_octaves")]
        fbm_octaves: u32,
        #[serde(default = "default_fbm_scale")]
        fbm_scale: f32,
        #[serde(default = "default_scroll_vel")]
        scroll_vel: [f32; 3],
        #[serde(default = "default_edge_softness")]
        edge_softness: f32,
    },
    /// Smolder single-level sparse brick `.cvol` asset (external URI or built-in procedural preset cache).
    SparseAsset {
        /// Optional external `.cvol` path relative to workspace; if empty, uses cached `preset`.
        #[serde(default)]
        uri: String,
        #[serde(default)]
        preset: VolumePresetKind,
        #[serde(default = "default_sim_grid_res")]
        bake_res: u32,
        #[serde(default = "default_vol_fps")]
        frame_rate: f32,
        #[serde(default = "default_true")]
        looping: bool,
        #[serde(default)]
        playback_time: f32,
    },
    /// Real-time GPU 3D Eulerian smoke/fire fluid simulation slot (coupled with ForceFieldComp & colliders).
    FluidSim {
        #[serde(default = "default_sim_grid_res")]
        grid_res: u32,
        #[serde(default = "default_buoyancy")]
        buoyancy: f32,
        #[serde(default = "default_vorticity")]
        vorticity: f32,
        #[serde(default = "default_dissipation")]
        dissipation: f32,
        #[serde(default)]
        fuel_rate: f32,
        #[serde(default = "default_emitter_radius")]
        emitter_radius: f32,
    },
    /// Real-time MLS-MPM live particle density/temperature splatting into a `DynamicVolumePool` slot.
    MpmInject {
        /// Optional entity tag filter (empty = inject all MPM particles inside volume bounds).
        #[serde(default)]
        source_tag: String,
        #[serde(default = "default_mpm_splat_radius")]
        splat_radius: f32,
        #[serde(default = "default_one")]
        inject_density: f32,
    },
}

impl Default for VolumeSourceKind {
    fn default() -> Self {
        Self::Procedural {
            shape: VolumeProceduralShape::Sphere,
            fbm_octaves: default_fbm_octaves(),
            fbm_scale: default_fbm_scale(),
            scroll_vel: default_scroll_vel(),
            edge_softness: default_edge_softness(),
        }
    }
}

/// First-class Smolder Volumetric Effect component (smoke, clouds, fire, toxic mist, live 3D fluid, MPM dust).
/// Oriented bounding box spans local `[-0.5, 0.5]^3` scaled & rotated by the entity's `Transform`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VolumeComp {
    #[serde(default)]
    pub source: VolumeSourceKind,
    /// Linear RGB scattering albedo.
    #[serde(default = "default_vol_albedo")]
    pub albedo: [f32; 3],
    /// Extinction / density multiplier (world-unit optical depth scale).
    #[serde(default = "default_vol_density")]
    pub density_scale: f32,
    /// Absorption fraction multiplier (`1.0` = neutral, `> 1.0` = darker soot).
    #[serde(default = "default_one")]
    pub absorption_scale: f32,
    /// Linear RGB volumetric self-emission tint (toxic glow, magic mist).
    #[serde(default)]
    pub emissive_color: [f32; 3],
    /// Self-emission intensity multiplier (drives Phase 4 Karis HDR Bloom).
    #[serde(default)]
    pub emissive_intensity: f32,
    /// Peak physical blackbody temperature in Kelvin (e.g. `2600.0` for campfire, `4200.0` for explosion).
    #[serde(default)]
    pub blackbody_temp_k: f32,
    /// Multiplier for blackbody thermal emission (`0.0` disables thermal flame emission).
    #[serde(default)]
    pub blackbody_intensity: f32,
    /// Forward Henyey-Greenstein lobe `g` in `[-0.9, 0.9]` (positive = cloud silver-lining).
    #[serde(default = "default_phase_fwd")]
    pub phase_g_forward: f32,
    /// Backward Henyey-Greenstein lobe `g` in `[-0.9, 0.9]` (negative = dense smoke backscatter).
    #[serde(default = "default_phase_back")]
    pub phase_g_back: f32,
    /// Weight of forward lobe vs backward lobe in `[0, 1]`.
    #[serde(default = "default_phase_blend")]
    pub phase_lobe_blend: f32,
    /// Multi-scattering octave energy preservation `[0, 1]` (prevents over-darkening in clouds/smoke).
    #[serde(default = "default_multi_scatter")]
    pub multi_scatter_strength: f32,
    /// Whether this volume casts 4-Moment MBOIT volumetric shadows onto itself and 3DGS surfaces.
    #[serde(default = "default_true")]
    pub cast_volumetric_shadow: bool,
    /// Whether this volume receives shadows from scene geometry & other volumes.
    #[serde(default = "default_true")]
    pub receive_shadows: bool,
    /// Per-volume pixel-art / HD-2D stylization override.
    #[serde(default)]
    pub stylize_mode: VolumeStylizeMode,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for VolumeComp {
    fn default() -> Self {
        Self {
            source: VolumeSourceKind::default(),
            albedo: default_vol_albedo(),
            density_scale: default_vol_density(),
            absorption_scale: 1.0,
            emissive_color: [0.0; 3],
            emissive_intensity: 0.0,
            blackbody_temp_k: 0.0,
            blackbody_intensity: 0.0,
            phase_g_forward: default_phase_fwd(),
            phase_g_back: default_phase_back(),
            phase_lobe_blend: default_phase_blend(),
            multi_scatter_strength: default_multi_scatter(),
            cast_volumetric_shadow: true,
            receive_shadows: true,
            stylize_mode: VolumeStylizeMode::SceneDefault,
            enabled: true,
        }
    }
}

impl VolumeComp {
    pub fn smoke_preset() -> Self {
        Self {
            source: VolumeSourceKind::SparseAsset {
                uri: String::new(),
                preset: VolumePresetKind::SmokePlume,
                bake_res: 32,
                frame_rate: 12.0,
                looping: true,
                playback_time: 0.0,
            },
            albedo: [0.78, 0.80, 0.84],
            density_scale: 2.8,
            absorption_scale: 1.15,
            phase_g_forward: 0.45,
            phase_g_back: -0.25,
            phase_lobe_blend: 0.65,
            ..Default::default()
        }
    }

    pub fn fire_preset() -> Self {
        Self {
            source: VolumeSourceKind::SparseAsset {
                uri: String::new(),
                preset: VolumePresetKind::ExplosionFireball,
                bake_res: 32,
                frame_rate: 14.0,
                looping: true,
                playback_time: 0.0,
            },
            albedo: [0.32, 0.28, 0.26],
            density_scale: 3.2,
            absorption_scale: 1.4,
            blackbody_temp_k: 3100.0,
            blackbody_intensity: 2.6,
            phase_g_forward: 0.40,
            phase_g_back: -0.15,
            phase_lobe_blend: 0.70,
            ..Default::default()
        }
    }

    pub fn cloud_preset() -> Self {
        Self {
            source: VolumeSourceKind::SparseAsset {
                uri: String::new(),
                preset: VolumePresetKind::CumulusCloud,
                bake_res: 32,
                frame_rate: 8.0,
                looping: true,
                playback_time: 0.0,
            },
            albedo: [0.96, 0.97, 1.0],
            density_scale: 2.4,
            absorption_scale: 0.85,
            phase_g_forward: 0.72,
            phase_g_back: -0.22,
            phase_lobe_blend: 0.78,
            multi_scatter_strength: 0.68,
            ..Default::default()
        }
    }

    pub fn fluid_sim_preset() -> Self {
        Self {
            source: VolumeSourceKind::FluidSim {
                grid_res: 32,
                buoyancy: 2.6,
                vorticity: 2.0,
                dissipation: 0.97,
                fuel_rate: 0.8,
                emitter_radius: 0.22,
            },
            albedo: [0.76, 0.78, 0.84],
            density_scale: 3.0,
            absorption_scale: 1.1,
            blackbody_temp_k: 2600.0,
            blackbody_intensity: 1.8,
            ..Default::default()
        }
    }
}
