use crate::sdf::{CsgOp, SdfModifier, SdfShape};
use crate::types::{MaterialGpu, SplatSliceHandle};
use engine_core::render_settings::{
    FootprintShape, LitEdgeMode, MaterialDitherRule, NormalMapProjection, NormalMapSpace,
    SemanticMotionKind, VolumeStylizeMode,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_splat_scale() -> f32 {
    0.85
}
fn default_anisotropy() -> f32 {
    0.25
}
fn default_jitter() -> f32 {
    0.25
}
fn default_opacity() -> f32 {
    0.98
}
fn default_outline_group() -> u16 {
    1
}
fn default_roughness() -> f32 {
    0.72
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
fn default_lit_edge_color() -> [u8; 3] {
    [255, 224, 150]
}
fn default_alpha_cutoff() -> f32 {
    0.5
}

/// Deterministic per-material / per-entity alpha rendering mode.
/// - `Auto`: `opacity >= 0.90` -> Track A Early-Z Opaque; `opacity < 0.90` -> Unified Radial-Sorted Forward Alpha Blending (including Pixel Art mode).
/// - `Opaque`: Force Track A Early-Z Opaque.
/// - `Mask`: Hard alpha cutoff (`alpha < alpha_cutoff`) in Track A Early-Z.
/// - `BayerDither`: Explicit 4x4 ordered Bayer alpha dither in Track A Early-Z.
/// - `Translucent`: Force Unified Radial-Sorted Forward Alpha Blending.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    #[default]
    Auto = 0,
    Opaque = 1,
    Mask = 2,
    BayerDither = 3,
    Translucent = 4,
}

impl AlphaMode {
    pub const ALL: [AlphaMode; 5] = [
        AlphaMode::Auto,
        AlphaMode::Opaque,
        AlphaMode::Mask,
        AlphaMode::BayerDither,
        AlphaMode::Translucent,
    ];

    /// Map this `AlphaMode` to the 2-bit `GpuInstance` alpha override value so multi-submaterial
    /// external meshes also honor entity-level `AlphaMode` selection uniformly.
    #[inline]
    pub fn to_instance_alpha_override(self) -> u8 {
        match self {
            AlphaMode::Auto | AlphaMode::Mask => crate::types::INSTANCE_ALPHA_OVERRIDE_DEFAULT,
            AlphaMode::BayerDither => crate::types::INSTANCE_ALPHA_OVERRIDE_BAYER_DITHER,
            AlphaMode::Translucent => crate::types::INSTANCE_ALPHA_OVERRIDE_TRANSLUCENT,
            AlphaMode::Opaque => crate::types::INSTANCE_ALPHA_OVERRIDE_OPAQUE,
        }
    }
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
    /// Composable local-space SDF domain modifiers (`Mirror`, `Twist`, `Bend`, `OnionShell`, `RadialArray`, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modifiers: Vec<SdfModifier>,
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
            modifiers: Vec::new(),
        }
    }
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

/// Per-material palette quantization policy inside `StylizedHdrToPixel`.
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

    #[serde(default)]
    pub ramp_id: u8,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default)]
    pub color_noise: f32,
    #[serde(default = "default_outline_group")]
    pub outline_group_id: u16,
    #[serde(default)]
    pub palette_mode: MaterialPaletteMode,
    #[serde(default)]
    pub pixel_override: bool,
    #[serde(default)]
    pub tint_override: bool,
    /// Deterministic alpha rendering mode (`Auto` defaults to true translucency for `opacity < 0.90`,
    /// including in Pixel Art mode; Bayer dithering is opt-in via `BayerDither`).
    #[serde(default)]
    pub alpha_mode: AlphaMode,
    /// Hard alpha cutoff threshold in `[0.0, 1.0]` when `alpha_mode == AlphaMode::Mask`.
    #[serde(default = "default_alpha_cutoff")]
    pub alpha_cutoff: f32,
    /// Optional physical surface material tag (`"stone"`, `"metal"`, `"wood"`, `"grass"`, etc.)
    /// consumed by the Contact Response Matrix & Wwise surface switches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_material: Option<String>,

    // ── Per-Material Pixel Stylization Rules (M4) ──
    #[serde(default)]
    pub pixel_dither: MaterialDitherRule,
    /// Discrete lighting bands (`0` = scene default continuous/palette, `2..=16` = quantized steps).
    #[serde(default)]
    pub pixel_shade_steps: u8,
    #[serde(default)]
    pub lit_edge_mode: LitEdgeMode,
    #[serde(default = "default_lit_edge_color")]
    pub lit_edge_color: [u8; 3],
    #[serde(default)]
    pub edge_dither_fade: f32,
}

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
            alpha_mode: AlphaMode::Auto,
            alpha_cutoff: default_alpha_cutoff(),
            surface_material: None,
            pixel_dither: MaterialDitherRule::SceneDefault,
            pixel_shade_steps: 0,
            lit_edge_mode: LitEdgeMode::Off,
            lit_edge_color: default_lit_edge_color(),
            edge_dither_fade: 0.0,
        }
    }
}

impl MaterialComp {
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

    pub fn to_gpu(&self, override_meta: bool) -> MaterialGpu {
        let gpu = MaterialGpu::from_params(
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
        )
        .with_alpha_mode(self.alpha_mode as u8, self.alpha_cutoff);
        let mut gpu = gpu;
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
            gpu.set_pixel_stylize_meta(
                self.pixel_dither as u8,
                self.pixel_shade_steps,
                self.lit_edge_mode as u8,
                self.edge_dither_fade,
                self.lit_edge_color,
            );
            gpu
        }
    }
}

#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SplatSliceComp(pub SplatSliceHandle);

/// Per-entity PBR material palette allowing individual splats in a single static or dynamic
/// `GpuInstance` to select distinct materials via 11-bit `local_mat_slot` (`0..=2047`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MaterialPaletteComp {
    #[serde(default)]
    pub entries: Vec<MaterialComp>,
}

fn default_comp_true() -> bool {
    true
}
fn default_comp_one() -> f32 {
    1.0
}
fn default_motion_amp() -> f32 {
    0.06
}
fn default_motion_freq() -> f32 {
    1.4
}
fn default_motion_curl_scale() -> f32 {
    1.6
}
fn default_motion_axis() -> [f32; 3] {
    [0.0, 0.0, 1.0]
}
fn default_motion_normal_tilt() -> f32 {
    0.35
}

/// Per-entity custom NormalMap override (`type_id = "custom_normal_map"`).
/// Replaces or perturbs splat normals non-destructively from an authored/AI normal map image
/// (instead of deriving normals from splat covariance or depth finite differences), with optional
/// covariance shortest-axis alignment and crisp normal-bilateral bypass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CustomNormalMapComp {
    #[serde(default = "default_comp_true")]
    pub enabled: bool,
    /// Portable VFS URI (`res://textures/head_normals.png`) or local asset path.
    #[serde(default)]
    pub normal_map_uri: String,
    #[serde(default)]
    pub space: NormalMapSpace,
    #[serde(default)]
    pub projection: NormalMapProjection,
    /// Blend/perturbation strength (`1.0` = full replacement in `ObjectSpace`, bump strength in `TangentSpace`).
    #[serde(default = "default_comp_one")]
    pub strength: f32,
    /// Flip green channel for DirectX (`-Y`) normal maps.
    #[serde(default)]
    pub flip_y: bool,
    /// Rotate each splat's 3D covariance shortest axis to align with the overridden normal.
    #[serde(default = "default_comp_true")]
    pub align_covariance: bool,
    /// Set `INSTANCE_FLAG_CRISP_NORMALS` so `normal_bilateral.wgsl` preserves sharp relief & planar walls.
    #[serde(default = "default_comp_true")]
    pub preserve_crisp_normals: bool,
}

impl Default for CustomNormalMapComp {
    fn default() -> Self {
        Self {
            enabled: true,
            normal_map_uri: String::new(),
            space: NormalMapSpace::ObjectSpace,
            projection: NormalMapProjection::default(),
            strength: 1.0,
            flip_y: false,
            align_covariance: true,
            preserve_crisp_normals: true,
        }
    }
}

/// One semantic micro-motion rule bound to a splat semantic slot (`0..=15`, encoded via `SEMANTIC_MOTION_SLOT_BASE + slot`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SemanticMotionRule {
    /// Semantic slot index (`0..=15`).
    #[serde(default)]
    pub slot: u8,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub kind: SemanticMotionKind,
    /// Displacement amplitude in meters (or angular speed in rad/s for `AxisRotate`, radians for `Pendulum`).
    #[serde(default = "default_motion_amp")]
    pub amplitude: f32,
    /// Oscillation frequency in Hz (or wave speed).
    #[serde(default = "default_motion_freq")]
    pub frequency: f32,
    /// Coupling multiplier to the unified 3D Wind Field (`0.0` = autonomous, `1.0` = standard wind response).
    #[serde(default = "default_comp_one")]
    pub wind_coupling: f32,
    /// Spatial curl/wave frequency scale in world units.
    #[serde(default = "default_motion_curl_scale")]
    pub curl_scale: f32,
    /// Local-space pivot/center (stem pivot for `Pendulum`, flower center for `RadialBreath`, clock hub for `AxisRotate`).
    #[serde(default)]
    pub local_anchor: [f32; 3],
    /// Primary direction or rotation axis in local space.
    #[serde(default = "default_motion_axis")]
    pub axis: [f32; 3],
    /// Subtle normal tilt strength along displacement so foliage shimmers under directional light.
    #[serde(default = "default_motion_normal_tilt")]
    pub normal_tilt: f32,
    /// Color tag used by the `MotionTrails` debug visualization (e.g., cyan=foliage, pink=petals, gold=pears/halo/clock).
    #[serde(default)]
    pub trail_color: [u8; 3],
}

impl Default for SemanticMotionRule {
    fn default() -> Self {
        Self::preset_for(1, "Foliage", SemanticMotionKind::CurlCanopy)
    }
}

impl SemanticMotionRule {
    pub fn preset_for(slot: u8, name: impl Into<String>, kind: SemanticMotionKind) -> Self {
        let (amp, freq, wind, curl, axis, tilt) = match kind {
            SemanticMotionKind::Static => (0.0, 0.0, 0.0, 1.0, [0.0, 1.0, 0.0], 0.0),
            SemanticMotionKind::CurlCanopy => (0.045, 1.35, 1.0, 2.2, [1.0, 0.2, 0.4], 0.45),
            SemanticMotionKind::GustWave => (0.055, 1.10, 1.2, 1.5, [1.0, 0.0, 0.3], 0.35),
            SemanticMotionKind::Pendulum => (0.14, 1.65, 0.85, 1.0, [0.0, 0.0, 1.0], 0.25),
            SemanticMotionKind::RadialBreath => (0.032, 0.85, 0.2, 1.0, [0.0, 0.0, 1.0], 0.30),
            SemanticMotionKind::HoverBob => (0.045, 0.75, 0.0, 1.0, [0.0, 1.0, 0.0], 0.12),
            SemanticMotionKind::AxisRotate => (0.35, 1.0, 0.0, 1.0, [0.0, 0.0, 1.0], 0.0),
            SemanticMotionKind::ClothFlutter => (0.06, 3.2, 1.35, 3.4, [1.0, -0.15, 0.2], 0.50),
        };
        Self {
            slot: slot & 0x0F,
            name: name.into(),
            kind,
            amplitude: amp,
            frequency: freq,
            wind_coupling: wind,
            curl_scale: curl,
            local_anchor: [0.0, 0.0, 0.0],
            axis,
            normal_tilt: tilt,
            trail_color: kind.default_trail_color(),
        }
    }
}

/// Per-entity semantic multi-mode micro-motion controller (`type_id = "semantic_motion"`).
/// Drives up to 16 distinct physical micro-motion behaviors on a single splat entity via GPU compute,
/// writing exact per-splat frame deltas into `splat_motion_delta_buf` for TAA & Motion Trails.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SemanticMotionComp {
    #[serde(default = "default_comp_true")]
    pub enabled: bool,
    /// Run live micro-motion preview in Edit mode (restores cleanly to `rest_splats_buf` on disable/Stop).
    #[serde(default = "default_comp_true")]
    pub preview_in_edit: bool,
    #[serde(default)]
    pub rules: Vec<SemanticMotionRule>,
}

impl Default for SemanticMotionComp {
    fn default() -> Self {
        Self {
            enabled: true,
            preview_in_edit: true,
            rules: vec![SemanticMotionRule::default()],
        }
    }
}
