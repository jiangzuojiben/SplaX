use serde::{Deserialize, Serialize};

/// Stable handle referencing a local-space `SplatAsset` inside `AssetServer`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AssetId(pub u64);

impl AssetId {
    pub const INVALID: Self = Self(0);

    pub fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// Footprint silhouette shape mapped through each splat's 2D projected covariance.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FootprintShape {
    #[default]
    SoftGaussian = 0,
    HardDisc = 1,
    Square = 2,
    Diamond = 3,
    Chip = 4,
    Cross = 5,
    Star = 6,
    Wedge = 7,
}

impl FootprintShape {
    pub const ALL: [FootprintShape; 8] = [
        FootprintShape::SoftGaussian,
        FootprintShape::HardDisc,
        FootprintShape::Square,
        FootprintShape::Diamond,
        FootprintShape::Chip,
        FootprintShape::Cross,
        FootprintShape::Star,
        FootprintShape::Wedge,
    ];

    pub fn label(self) -> &'static str {
        match self {
            FootprintShape::SoftGaussian => "Soft Gaussian",
            FootprintShape::HardDisc => "Hard Disc",
            FootprintShape::Square => "Square Brick",
            FootprintShape::Diamond => "Diamond",
            FootprintShape::Chip => "Chipped Stone",
            FootprintShape::Cross => "Cross",
            FootprintShape::Star => "Star",
            FootprintShape::Wedge => "Wedge",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v & 7 {
            0 => FootprintShape::SoftGaussian,
            1 => FootprintShape::HardDisc,
            2 => FootprintShape::Square,
            3 => FootprintShape::Diamond,
            4 => FootprintShape::Chip,
            5 => FootprintShape::Cross,
            6 => FootprintShape::Star,
            _ => FootprintShape::Wedge,
        }
    }
}

/// GPU-evaluated procedural animation behavior stored per splat (Edit/ambient preview).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AnimMode {
    #[default]
    Static = 0,
    WindSway = 1,
    BobFloat = 2,
    WaterFall = 3,
    OrbitSwirl = 4,
    PulseBreath = 5,
}

impl AnimMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => AnimMode::WindSway,
            2 => AnimMode::BobFloat,
            3 => AnimMode::WaterFall,
            4 => AnimMode::OrbitSwirl,
            5 => AnimMode::PulseBreath,
            _ => AnimMode::Static,
        }
    }
}

/// First `anim_mode` byte code (`64..=79`) reserved for per-splat Semantic Multi-Mode Motion slots (`0..=15`).
/// Preserves 100% backwards compatibility with legacy `AnimMode` values `0..=5` while keeping `SplatGpu` strictly 64 bytes!
pub const SEMANTIC_MOTION_SLOT_BASE: u8 = 64;
/// Maximum semantic motion slots per entity (`0..16`).
pub const MAX_SEMANTIC_MOTION_SLOTS: usize = 16;

/// Encode a semantic motion slot (`0..=15`) into the `anim_mode` byte of `SplatGpu::anim_extra.w`.
#[inline]
pub const fn encode_semantic_motion_slot(slot: u8) -> u8 {
    SEMANTIC_MOTION_SLOT_BASE + (slot & 0x0F)
}

/// Decode a semantic motion slot (`0..=15`) from the `anim_mode` byte if in `[64..=79]`.
#[inline]
pub const fn decode_semantic_motion_slot(anim_mode_byte: u8) -> Option<u8> {
    if anim_mode_byte >= SEMANTIC_MOTION_SLOT_BASE
        && anim_mode_byte < SEMANTIC_MOTION_SLOT_BASE + (MAX_SEMANTIC_MOTION_SLOTS as u8)
    {
        Some(anim_mode_byte - SEMANTIC_MOTION_SLOT_BASE)
    } else {
        None
    }
}

/// Coordinate space of a per-object custom NormalMap (`CustomNormalMapComp` / `depth_to_splat`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NormalMapSpace {
    /// Object / camera-space direct normals (e.g. DSINE / Marigold / StableNormal RGB normal maps).
    #[default]
    ObjectSpace,
    /// Standard tangent-space normal map (blue-purple base, perturbed over base splat tangent frame).
    TangentSpace,
}

fn default_norm_one() -> f32 {
    1.0
}
fn default_norm_axis_z() -> u8 {
    2
}
fn default_norm_uv_scale2() -> [f32; 2] {
    [1.0, 1.0]
}
fn default_norm_sharpness() -> f32 {
    4.0
}

/// 2D-to-3D projection mapping a custom NormalMap image onto an entity's local-space splats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NormalMapProjection {
    /// Perspective/orthographic camera frustum projection (matches single-image RGB-D / 2.5DGS AI normal maps).
    PlanarCamera {
        #[serde(default = "default_planar_fov")]
        fov_y_deg: f32,
        #[serde(default = "default_norm_one")]
        aspect: f32,
        #[serde(default)]
        ortho: bool,
        #[serde(default = "default_norm_one")]
        uv_scale: f32,
        #[serde(default)]
        center_offset: [f32; 3],
    },
    /// Local AABB orthographic planar projection along `axis` (`0=+X`, `1=+Y`, `2=+Z`).
    BoxPlanar {
        #[serde(default = "default_norm_axis_z")]
        axis: u8,
        #[serde(default = "default_norm_uv_scale2")]
        uv_scale: [f32; 2],
        #[serde(default)]
        uv_offset: [f32; 2],
    },
    /// Seamless 3D triplanar projection for arbitrary sculptures, SDFs, and UV-less `.ply`/`.spz` clouds.
    Triplanar {
        #[serde(default = "default_norm_one")]
        tile_scale: f32,
        #[serde(default = "default_norm_sharpness")]
        sharpness: f32,
    },
}

fn default_planar_fov() -> f32 {
    50.0
}

impl Default for NormalMapProjection {
    fn default() -> Self {
        Self::BoxPlanar {
            axis: 2,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
        }
    }
}

/// Physical micro-motion primitive assigned per semantic slot (`SemanticMotionComp`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SemanticMotionKind {
    /// Rigid anchor (stone sculpture, ladder, cross-section).
    #[default]
    Static = 0,
    /// Local 3D Curl Noise + Wind Field swirling sway (tree canopies, leafy clusters).
    CurlCanopy = 1,
    /// Low-frequency directional traveling gust wave (foreground grass, vines).
    GustWave = 2,
    /// Gravity pendulum swing around `local_anchor` pivot (hanging pears, lanterns).
    Pendulum = 3,
    /// Radial / normal-aligned breathing expansion (lotus petals).
    RadialBreath = 4,
    /// Smooth vertical hover bobbing + subtle tilt (floating halo rings).
    HoverBob = 5,
    /// Rigid rotation around `local_anchor` + `axis`, rotating pos, normal & covariance (clock hands, gears).
    AxisRotate = 6,
    /// High-frequency directional fabric flutter (cloaks, banners).
    ClothFlutter = 7,
}

impl SemanticMotionKind {
    pub const ALL: [Self; 8] = [
        Self::Static,
        Self::CurlCanopy,
        Self::GustWave,
        Self::Pendulum,
        Self::RadialBreath,
        Self::HoverBob,
        Self::AxisRotate,
        Self::ClothFlutter,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Static => "Static (Rigid)",
            Self::CurlCanopy => "Curl Canopy Wind",
            Self::GustWave => "Gust Wave (Grass)",
            Self::Pendulum => "Pendulum Swing",
            Self::RadialBreath => "Radial Breath",
            Self::HoverBob => "Hover Bob",
            Self::AxisRotate => "Axis Rotate",
            Self::ClothFlutter => "Cloth Flutter",
        }
    }

    pub fn default_trail_color(self) -> [u8; 3] {
        match self {
            Self::Static => [0, 0, 0],
            Self::CurlCanopy => [140, 245, 225],
            Self::GustWave => [120, 235, 200],
            Self::Pendulum => [245, 196, 95],
            Self::RadialBreath => [248, 148, 168],
            Self::HoverBob => [252, 212, 118],
            Self::AxisRotate => [255, 198, 86],
            Self::ClothFlutter => [246, 184, 96],
        }
    }
}

/// Per-volume stylization override.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum VolumeStylizeMode {
    /// Follow scene `StylizationPipelineMode` (`StylizedHdrToPixel` pixelizes; `PainterlyImpasto` blends smoothly into canvas).
    #[default]
    SceneDefault = 0,
    /// Force volume into virtual pixel grid quantization + ordered dithering.
    Pixelized = 1,
}

impl VolumeStylizeMode {
    pub const ALL: [VolumeStylizeMode; 2] = [
        VolumeStylizeMode::SceneDefault,
        VolumeStylizeMode::Pixelized,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SceneDefault => "Scene Default",
            Self::Pixelized => "Pixelized (Palette + Dither)",
        }
    }
}

/// Global Frustum-Aligned Froxel Volumetric Fog settings (unified transmittance with Smolder volumes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct VolumetricFogSettings {
    pub enabled: bool,
    /// Base homogeneous extinction density.
    pub density: f32,
    /// Exponential height falloff above `base_height`.
    pub height_falloff: f32,
    /// World-space Y height where fog density is maximal.
    pub base_height: f32,
    /// Linear RGB scattering albedo.
    pub scattering_color: [f32; 3],
    /// Henyey-Greenstein anisotropy `g` in `[-0.85, 0.85]` (positive = god-rays toward light).
    pub anisotropy: f32,
    /// Distance from camera (in meters) where volumetric fog begins (foregound before this stays crystal-clear).
    #[serde(default)]
    pub start_distance: f32,
    /// Smooth fade-in band distance after `start_distance` (in meters; `0.0` = hard cut).
    #[serde(default)]
    pub start_fade_distance: f32,
    /// Maximum view distance covered by the Froxel Fog grid.
    pub max_distance: f32,
    /// 3D animated noise modulation strength `[0, 1]`.
    pub noise_strength: f32,
    /// Ambient / Surfel GI contribution to volumetric fog.
    pub ambient_intensity: f32,
}

impl Default for VolumetricFogSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            density: 0.035,
            height_falloff: 0.35,
            base_height: 0.0,
            scattering_color: [0.76, 0.84, 0.96],
            anisotropy: 0.55,
            start_distance: 0.0,
            start_fade_distance: 0.0,
            max_distance: 48.0,
            noise_strength: 0.25,
            ambient_intensity: 0.45,
        }
    }
}

/// Per-material ordered dither rule override (`PixelMaterialComp::pixel_dither`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MaterialDitherRule {
    #[default]
    SceneDefault = 0,
    None = 1,
    Bayer2x2 = 2,
    Bayer4x4 = 3,
    BlueNoise = 4,
}

impl MaterialDitherRule {
    pub const ALL: [Self; 5] = [
        Self::SceneDefault,
        Self::None,
        Self::Bayer2x2,
        Self::Bayer4x4,
        Self::BlueNoise,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SceneDefault => "Scene Default",
            Self::None => "No Dither (Hard Bands)",
            Self::Bayer2x2 => "Bayer 2x2",
            Self::Bayer4x4 => "Bayer 4x4",
            Self::BlueNoise => "Blue Noise",
        }
    }
}

/// Per-material outline warm-edge lighting mode (`PixelMaterialComp::lit_edge_mode`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum LitEdgeMode {
    #[default]
    Off = 0,
    LitSideWarm = 1,
    AllWarm = 2,
}

impl LitEdgeMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::LitSideWarm, Self::AllWarm];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Standard Ink Outline",
            Self::LitSideWarm => "Lit-Side Warm Edge",
            Self::AllWarm => "All Edges Warm",
        }
    }
}

