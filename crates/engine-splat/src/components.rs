use crate::sdf::{CsgOp, SdfModifier, SdfShape};
use crate::types::{MaterialGpu, SplatSliceHandle};
use engine_core::render_settings::FootprintShape;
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

/// Unreal Engine 5.9-inspired PBR shading model selector.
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
}

impl ShadingModel {
    pub const ALL: [ShadingModel; 6] = [
        ShadingModel::Unlit,
        ShadingModel::DefaultLit,
        ShadingModel::Subsurface,
        ShadingModel::TwoSidedFoliage,
        ShadingModel::ClearCoat,
        ShadingModel::Cloth,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ShadingModel::Unlit => "Unlit",
            ShadingModel::DefaultLit => "Default Lit",
            ShadingModel::Subsurface => "Subsurface",
            ShadingModel::TwoSidedFoliage => "Two-Sided Foliage",
            ShadingModel::ClearCoat => "Clear Coat",
            ShadingModel::Cloth => "Cloth (Fuzz)",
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

/// Unified PBR + Pixel-Art surface material component usable by SDFs, imported `.ply`/`.splat`
/// assets, Particle Volumes, CSG children, and Cloth Sheets alike.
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
        MaterialGpu::from_params(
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
    }
}

#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SplatSliceComp(pub SplatSliceHandle);
