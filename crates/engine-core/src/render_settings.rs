use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Stable handle referencing a local-space `SplatAsset` inside `AssetServer`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct AssetId(pub u64);

impl AssetId {
    pub const INVALID: Self = Self(0);

    pub fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// Footprint silhouette shape mapped through each splat's 2D projected covariance.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, Default)]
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
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, Default)]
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

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SortMode {
    CpuCounting,
    GpuRadix,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DitherMode {
    None = 0,
    Bayer4x4 = 1,
    Bayer8x8 = 2,
    Checker = 3,
    Diagonal = 4,
    BlueNoise = 5,
}

impl DitherMode {
    pub const ALL: [DitherMode; 6] = [
        DitherMode::None,
        DitherMode::Bayer4x4,
        DitherMode::Bayer8x8,
        DitherMode::Checker,
        DitherMode::Diagonal,
        DitherMode::BlueNoise,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DitherMode::None => "None",
            DitherMode::Bayer4x4 => "Bayer 4x4",
            DitherMode::Bayer8x8 => "Bayer 8x8",
            DitherMode::Checker => "Checkerboard",
            DitherMode::Diagonal => "Diagonal Hatch",
            DitherMode::BlueNoise => "Blue Noise 64x64",
        }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DebugView {
    Final = 0,
    RawSplats = 1,
    Normals = 2,
    Depth = 3,
    KindId = 4,
    MpmVelocity = 5,
    MpmStress = 6,
    Shadows = 7,
    Ao = 8,
    IndirectGi = 9,
    Reflections = 10,
    VolumeSegments = 11,
    VolumeShadows = 12,
    VolumeAdaptiveGroups = 13,
    VolumeDensity = 14,
    VolSplatTransmittance = 15,
    VolSplatOverdraw = 16,
}

impl DebugView {
    pub const ALL: [DebugView; 17] = [
        DebugView::Final,
        DebugView::RawSplats,
        DebugView::Normals,
        DebugView::Depth,
        DebugView::KindId,
        DebugView::MpmVelocity,
        DebugView::MpmStress,
        DebugView::Shadows,
        DebugView::Ao,
        DebugView::IndirectGi,
        DebugView::Reflections,
        DebugView::VolumeSegments,
        DebugView::VolumeShadows,
        DebugView::VolumeAdaptiveGroups,
        DebugView::VolumeDensity,
        DebugView::VolSplatTransmittance,
        DebugView::VolSplatOverdraw,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DebugView::Final => "Final Pixel Art",
            DebugView::RawSplats => "Raw Splats (No Post)",
            DebugView::Normals => "Surface Normals",
            DebugView::Depth => "Linear Depth",
            DebugView::KindId => "Entity / Kind ID",
            DebugView::MpmVelocity => "MPM Velocity Heatmap",
            DebugView::MpmStress => "MPM Stress / J Heatmap",
            DebugView::Shadows => "Shadow Visibility",
            DebugView::Ao => "Hybrid AO (Voxel + GTAO)",
            DebugView::IndirectGi => "Indirect GI (VCT + SSGI)",
            DebugView::Reflections => "Reflections (SSR + VCT + IBL)",
            DebugView::VolumeSegments => "Volume Segments (Smolder)",
            DebugView::VolumeShadows => "Volumetric Shadows (4-Moment)",
            DebugView::VolumeAdaptiveGroups => "Volume Adaptive Groups",
            DebugView::VolumeDensity => "Volume Integrated Density",
            DebugView::VolSplatTransmittance => "Volumetric Gaussian Transmittance",
            DebugView::VolSplatOverdraw => "Volumetric Gaussian Overdraw",
        }
    }
}

/// Blending & anti-popping mode for Track B Native Volumetric Gaussian Splats.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VolSplatBlendMode {
    /// Automatic per-preset: `StylizedHdrToPixel` -> `Stochastic4Spp` (zero popping);
    /// `Hd2dPbr` / `True-Color` -> `SortedAlpha` (Vol3DGS analytical Beer-Lambert + erf depth clip).
    #[default]
    Auto = 0,
    /// Back-to-front sorted Vol3DGS analytical Beer-Lambert alpha blending with erf opaque depth clip.
    SortedAlpha = 1,
    /// Sorting-free 1-SPP Blue-Noise Stochastic Transparency (StochasticSplats ICCV 2025, crisp 1-bit pixel dither).
    Stochastic1Spp = 2,
    /// Sorting-free 4-SPP (2x2 sub-pixel) Blue-Noise Stochastic Transparency with exact t_max Depth32Float.
    Stochastic4Spp = 3,
}

impl VolSplatBlendMode {
    pub const ALL: [VolSplatBlendMode; 4] = [
        VolSplatBlendMode::Auto,
        VolSplatBlendMode::SortedAlpha,
        VolSplatBlendMode::Stochastic1Spp,
        VolSplatBlendMode::Stochastic4Spp,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Stylized=4SPP, HD2D=Sorted)",
            Self::SortedAlpha => "Sorted Alpha (Vol3DGS)",
            Self::Stochastic1Spp => "Stochastic 1-SPP (Retro Blue-Noise)",
            Self::Stochastic4Spp => "Stochastic 4-SPP (2x2 Zero-Pop)",
        }
    }

    pub fn resolve(self, pipeline_mode: StylizationPipelineMode) -> VolSplatBlendMode {
        match self {
            Self::Auto => match pipeline_mode {
                StylizationPipelineMode::StylizedHdrToPixel => Self::Stochastic4Spp,
                StylizationPipelineMode::Hd2dPbr => Self::SortedAlpha,
            },
            other => other,
        }
    }
}

/// Per-volume pixel-art / HD-2D stylization override.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VolumeStylizeMode {
    /// Follow scene `StylizationPipelineMode` (`StylizedHdrToPixel` pixelizes; `Hd2dPbr` stays smooth HDR).
    #[default]
    SceneDefault = 0,
    /// Force volume into virtual pixel grid quantization + ordered dithering.
    Pixelized = 1,
    /// Keep smooth HDR volumetric glow/smoke composited before 32^3 LUT + Bloom (HD-2D style).
    SmoothHdr = 2,
}

impl VolumeStylizeMode {
    pub const ALL: [VolumeStylizeMode; 3] = [
        VolumeStylizeMode::SceneDefault,
        VolumeStylizeMode::Pixelized,
        VolumeStylizeMode::SmoothHdr,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SceneDefault => "Scene Default",
            Self::Pixelized => "Pixelized (Palette + Dither)",
            Self::SmoothHdr => "Smooth HDR (HD-2D Glow)",
        }
    }
}

/// Global Smolder Volumetric Rendering configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct VolumeSettings {
    pub enabled: bool,
    /// Raymarch step multiplier (`1.0` = nominal voxel step, `< 1.0` = finer, `> 1.0` = faster).
    pub step_scale: f32,
    /// Max raymarch steps per segment pass.
    pub max_steps: u32,
    /// Use Blue-Noise per-pixel jitter (false = Bayer 4x4 ordered jitter for retro pixel-art look).
    pub blue_noise_jitter: bool,
    /// Enable 4x4 workgroup Adaptive Sampling Groups (Full -> Half -> Quarter lighting share).
    pub adaptive_sampling: bool,
    /// Transmittance threshold below which a 4x4 group drops from Full to Half lighting rate.
    pub adaptive_half_threshold: f32,
    /// Transmittance threshold below which a 4x4 group drops from Half to Quarter lighting rate.
    pub adaptive_quarter_threshold: f32,
    /// Enable Smolder 4-Moment MBOIT Volumetric Shadow Maps (self-shadowing + scene soft shadows).
    pub volumetric_shadows: bool,
    /// Volumetric shadow atlas resolution (512 or 1024).
    pub shadow_atlas_res: u32,
    /// Use Mip 1 half-res bricks when available (low-VRAM scaling mode).
    pub use_mip1: bool,
    /// Multi-scattering GI intensity multiplier on volumes.
    pub gi_intensity: f32,
    /// Blending / anti-popping mode for Track B Native Volumetric Gaussian Splats.
    pub vol_splat_blend_mode: VolSplatBlendMode,
    /// Global optical extinction multiplier for Track B Native Volumetric Gaussian Splats.
    pub vol_splat_density_scale: f32,
}

impl Default for VolumeSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            step_scale: 1.0,
            max_steps: 64,
            blue_noise_jitter: true,
            adaptive_sampling: true,
            adaptive_half_threshold: 0.55,
            adaptive_quarter_threshold: 0.22,
            volumetric_shadows: true,
            shadow_atlas_res: 1024,
            use_mip1: false,
            gi_intensity: 1.0,
            vol_splat_blend_mode: VolSplatBlendMode::Auto,
            vol_splat_density_scale: 1.0,
        }
    }
}

/// Global Frustum-Aligned Froxel Volumetric Fog settings (unified transmittance with Smolder volumes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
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
            max_distance: 48.0,
            noise_strength: 0.25,
            ambient_intensity: 0.45,
        }
    }
}

/// Shadow filtering mode tailored to Pixel Gaussian Splatting & HD-2D.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShadowFilterMode {
    CrispPixelSnapped = 0,
    #[default]
    BayerDithered = 1,
    SmoothPcf = 2,
}

impl ShadowFilterMode {
    pub const ALL: [ShadowFilterMode; 3] = [
        ShadowFilterMode::CrispPixelSnapped,
        ShadowFilterMode::BayerDithered,
        ShadowFilterMode::SmoothPcf,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::CrispPixelSnapped => "Crisp Pixel-Snapped",
            Self::BayerDithered => "Bayer 4x4 Dithered",
            Self::SmoothPcf => "Smooth Static-Noise PCF",
        }
    }
}

/// Multi-tier real-time Global Illumination & Reflection quality level.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GiTier {
    /// Tier 1 only: Sky L2 SH diffuse + Split-Sum GGX specular IBL.
    SkyShOnly = 0,
    /// Tier 1 + Tier 2: 3DGS Surfel Radiance Volume + 5-Cone Voxel Cone Tracing (zero noise, multi-bounce).
    SurfelVct = 1,
    /// Full stack: Sky SH/IBL + Surfel VCT + Virtual Hi-Z SSGI + Hi-Z SSR.
    #[default]
    FullVctSsgiSsr = 2,
}

impl GiTier {
    pub const ALL: [GiTier; 3] = [
        GiTier::SkyShOnly,
        GiTier::SurfelVct,
        GiTier::FullVctSsgiSsr,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SkyShOnly => "Tier 1: Sky SH + IBL",
            Self::SurfelVct => "Tier 2: 3DGS Surfel VCT",
            Self::FullVctSsgiSsr => "Tier 3: VCT + SSGI + SSR",
        }
    }
}

/// Real-time Shadows, Hybrid AO, and Multi-Tier GI settings (backwards-compatible via `#[serde(default)]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct LightingSettings {
    pub shadows_enabled: bool,
    pub shadow_filter: ShadowFilterMode,
    pub shadow_resolution: u32,
    pub shadow_alpha_cutoff: f32,
    pub shadow_bias: f32,
    pub shadow_normal_bias: f32,
    pub contact_shadows: bool,
    pub contact_shadow_length: f32,
    pub voxel_soft_shadow_strength: f32,
    pub shadow_tint: [f32; 3],
    pub ao_enabled: bool,
    pub gtao_radius: f32,
    pub gtao_intensity: f32,
    pub voxel_ao_intensity: f32,
    pub gi_tier: GiTier,
    pub surfel_gi_intensity: f32,
    pub ssgi_intensity: f32,
    pub ssr_intensity: f32,
    pub gi_bounce_saturation: f32,
    pub sky_intensity: f32,
}

impl Default for LightingSettings {
    fn default() -> Self {
        Self {
            shadows_enabled: true,
            shadow_filter: ShadowFilterMode::BayerDithered,
            shadow_resolution: 1024,
            shadow_alpha_cutoff: 0.35,
            shadow_bias: 0.0025,
            shadow_normal_bias: 0.045,
            contact_shadows: true,
            contact_shadow_length: 0.45,
            voxel_soft_shadow_strength: 0.35,
            shadow_tint: [0.14, 0.17, 0.28],
            ao_enabled: true,
            gtao_radius: 0.65,
            gtao_intensity: 0.85,
            voxel_ao_intensity: 0.65,
            gi_tier: GiTier::FullVctSsgiSsr,
            surfel_gi_intensity: 1.0,
            ssgi_intensity: 0.65,
            ssr_intensity: 0.75,
            gi_bounce_saturation: 1.15,
            sky_intensity: 1.0,
        }
    }
}

/// Pixel-art / PBR stylization pipeline mode (legacy `ClassicPixel` is permanently removed).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StylizationPipelineMode {
    /// Full HDR PBR + Lighting/Shadows/GI -> Exposure & 32^3 Tonemap LUT -> Dither + Ramp/OKLab + 1px Outlines -> Nearest + Bloom.
    #[default]
    StylizedHdrToPixel = 0,
    /// HD-2D PBR (Pixel grid + optional 1px Outlines + Full HDR Bloom + 32^3 ACES/AgX LUT at OutputRes).
    /// With `pixel_scale = 1`, `outline_enabled = false`, seamlessly acts as full-res True-Color 3DGS PBR.
    Hd2dPbr = 1,
}

impl StylizationPipelineMode {
    pub const ALL: [StylizationPipelineMode; 2] = [
        StylizationPipelineMode::StylizedHdrToPixel,
        StylizationPipelineMode::Hd2dPbr,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::StylizedHdrToPixel => "Stylized HDR -> Pixel",
            Self::Hd2dPbr => "HD-2D / True-Color PBR",
        }
    }
}

/// Working linear color space for grading & tonemapping (UE 5.9 ColorSpace.ush).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkingColorSpace {
    #[default]
    LinearSrgb = 0,
    AcesCg = 1,
}

impl WorkingColorSpace {
    pub const ALL: [WorkingColorSpace; 2] = [
        WorkingColorSpace::LinearSrgb,
        WorkingColorSpace::AcesCg,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LinearSrgb => "Linear sRGB (Rec.709)",
            Self::AcesCg => "ACEScg (AP1)",
        }
    }
}

/// HDR-to-SDR tone mapping operator baked into the 32^3 3D LUT.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TonemapperKind {
    /// UE 5.9 ACES Filmic (`FilmToneMap` with RRT Glow, Red Modifier & customizable Slope/Toe/Shoulder).
    AcesFilmic = 0,
    /// Troy Sobotka AgX (smooth highlight desaturation without hue skew).
    AgX = 1,
    /// Khronos PBR Neutral (exact linear identity below 0.8, ideal default for pixel-art palette fidelity).
    #[default]
    PbrNeutral = 2,
    /// Linear clamp pass-through (no tone curve).
    None = 3,
}

impl TonemapperKind {
    pub const ALL: [TonemapperKind; 4] = [
        TonemapperKind::AcesFilmic,
        TonemapperKind::AgX,
        TonemapperKind::PbrNeutral,
        TonemapperKind::None,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AcesFilmic => "ACES Filmic (UE 5.9)",
            Self::AgX => "AgX",
            Self::PbrNeutral => "PBR Neutral",
            Self::None => "None (Linear Clamp)",
        }
    }
}

/// UE 5.9 `TonemapCommon.ush` filmic tone curve parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct FilmCurveParams {
    pub slope: f32,
    pub toe: f32,
    pub shoulder: f32,
    pub black_clip: f32,
    pub white_clip: f32,
}

impl Default for FilmCurveParams {
    fn default() -> Self {
        Self {
            slope: 0.88,
            toe: 0.55,
            shoulder: 0.26,
            black_clip: 0.0,
            white_clip: 0.04,
        }
    }
}

/// Nuke-style color grading controls for Global / Shadows / Midtones / Highlights (UE 5.9 `ColorCorrect`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ColorGradingBand {
    /// `[r, g, b, master]` saturation multiplier (default `[1, 1, 1, 1]`).
    pub saturation: [f32; 4],
    /// `[r, g, b, master]` contrast exponent around 0.18 mid-grey (default `[1, 1, 1, 1]`).
    pub contrast: [f32; 4],
    /// `[r, g, b, master]` gamma divisor (default `[1, 1, 1, 1]`).
    pub gamma: [f32; 4],
    /// `[r, g, b, master]` linear gain multiplier (default `[1, 1, 1, 1]`).
    pub gain: [f32; 4],
    /// `[r, g, b, master]` linear offset (default `[0, 0, 0, 0]`).
    pub offset: [f32; 4],
}

impl Default for ColorGradingBand {
    fn default() -> Self {
        Self {
            saturation: [1.0, 1.0, 1.0, 1.0],
            contrast: [1.0, 1.0, 1.0, 1.0],
            gamma: [1.0, 1.0, 1.0, 1.0],
            gain: [1.0, 1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// UE 5.9 Color Management & 32^3 3D LUT Grading settings (`#[serde(default)]` backwards compatible).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ColorManagementSettings {
    pub working_space: WorkingColorSpace,
    pub tonemapper: TonemapperKind,
    pub film: FilmCurveParams,
    /// White balance color temperature in Kelvin (default `6500.0` D65).
    pub white_temp_k: f32,
    /// Green-magenta tint shift (`[-1.0, 1.0]`, default `0.0`).
    pub white_tint: f32,
    pub global: ColorGradingBand,
    pub shadows: ColorGradingBand,
    pub midtones: ColorGradingBand,
    pub highlights: ColorGradingBand,
    pub shadows_max: f32,
    pub highlights_min: f32,
    pub highlights_max: f32,
}

impl Default for ColorManagementSettings {
    fn default() -> Self {
        Self {
            working_space: WorkingColorSpace::LinearSrgb,
            tonemapper: TonemapperKind::PbrNeutral,
            film: FilmCurveParams::default(),
            white_temp_k: 6500.0,
            white_tint: 0.0,
            global: ColorGradingBand::default(),
            shadows: ColorGradingBand::default(),
            midtones: ColorGradingBand::default(),
            highlights: ColorGradingBand::default(),
            shadows_max: 0.09,
            highlights_min: 0.50,
            highlights_max: 1.00,
        }
    }
}

/// Exposure control mode (Manual EV100 or UE 5.9 64-bin Log2 Histogram Auto-Exposure).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExposureMode {
    #[default]
    Manual = 0,
    AutoHistogram = 1,
}

impl ExposureMode {
    pub const ALL: [ExposureMode; 2] = [ExposureMode::Manual, ExposureMode::AutoHistogram];

    pub fn label(self) -> &'static str {
        match self {
            Self::Manual => "Manual (EV100)",
            Self::AutoHistogram => "Auto Histogram (64-bin)",
        }
    }
}

/// Resolution domain in which Dual-Filter Karis Bloom is composited.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BloomSpace {
    /// Snapped to virtual pixel grid for authentic chunky pixel-art glow.
    PixelGrid = 0,
    /// Smooth bilinear full-resolution optical bloom (classic HD-2D look).
    #[default]
    FullRes = 1,
}

impl BloomSpace {
    pub const ALL: [BloomSpace; 2] = [BloomSpace::PixelGrid, BloomSpace::FullRes];

    pub fn label(self) -> &'static str {
        match self {
            Self::PixelGrid => "Pixel Grid",
            Self::FullRes => "Full Resolution (HD-2D)",
        }
    }
}

/// HDR Post-Processing settings: EV100 Exposure, Dual-Filter Karis Bloom, Lens FX & 8-bit Dither.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct PostProcessSettings {
    pub exposure_mode: ExposureMode,
    /// Exposure compensation in EV100 stops (`0.0` = neutral 1.0x gain).
    pub exposure_ev100: f32,
    pub auto_min_ev100: f32,
    pub auto_max_ev100: f32,
    pub auto_speed_up: f32,
    pub auto_speed_down: f32,
    pub auto_low_percent: f32,
    pub auto_high_percent: f32,

    pub bloom_enabled: bool,
    pub bloom_space: BloomSpace,
    pub bloom_threshold: f32,
    pub bloom_soft_knee: f32,
    pub bloom_intensity: f32,
    pub bloom_radius: f32,

    pub vignette_intensity: f32,
    pub chromatic_aberration: f32,
    pub sharpen_strength: f32,
    pub film_grain: f32,
    pub dither_8bit: bool,
}

impl Default for PostProcessSettings {
    fn default() -> Self {
        Self {
            exposure_mode: ExposureMode::Manual,
            exposure_ev100: 0.0,
            auto_min_ev100: -3.0,
            auto_max_ev100: 6.0,
            auto_speed_up: 3.0,
            auto_speed_down: 1.0,
            auto_low_percent: 0.10,
            auto_high_percent: 0.90,
            bloom_enabled: true,
            bloom_space: BloomSpace::FullRes,
            bloom_threshold: 1.0,
            bloom_soft_knee: 0.5,
            bloom_intensity: 0.25,
            bloom_radius: 1.0,
            vignette_intensity: 0.0,
            chromatic_aberration: 0.0,
            sharpen_strength: 0.0,
            film_grain: 0.0,
            dither_8bit: true,
        }
    }
}

fn default_sun_color() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RenderSettings {
    pub pixel_scale: u32,
    pub sort_mode: SortMode,
    pub splat_scale: f32,
    pub footprint_override: Option<FootprintShape>,
    pub footprint_softness: f32,
    pub bayer_alpha_dither: bool,
    pub use_color_ramps: bool,
    pub dither_mode: DitherMode,
    pub dither_strength: f32,
    pub outline_enabled: bool,
    pub outline_depth_thresh: f32,
    pub outline_normal_thresh: f32,
    pub outline_color_srgb: [f32; 3],
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    #[serde(default = "default_sun_color")]
    pub sun_color_srgb: [f32; 3],
    pub relight_strength: f32,
    pub ambient_strength: f32,
    pub background_srgb: [f32; 3],
    pub animate: bool,
    pub anim_speed: f32,
    pub debug_view: DebugView,
    #[serde(default)]
    pub pipeline_mode: StylizationPipelineMode,
    #[serde(default)]
    pub lighting: LightingSettings,
    #[serde(default)]
    pub color: ColorManagementSettings,
    #[serde(default)]
    pub post: PostProcessSettings,
    #[serde(default)]
    pub volume: VolumeSettings,
    #[serde(default)]
    pub volumetric_fog: VolumetricFogSettings,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            pixel_scale: 3,
            sort_mode: SortMode::GpuRadix,
            splat_scale: 1.0,
            footprint_override: None,
            footprint_softness: 0.04,
            bayer_alpha_dither: true,
            use_color_ramps: true,
            dither_mode: DitherMode::Bayer4x4,
            dither_strength: 0.72,
            outline_enabled: true,
            outline_depth_thresh: 0.55,
            outline_normal_thresh: -1.0,
            outline_color_srgb: [0.08, 0.06, 0.12],
            sun_azimuth_deg: 38.0,
            sun_elevation_deg: 54.0,
            sun_color_srgb: default_sun_color(),
            relight_strength: 0.92,
            ambient_strength: 0.36,
            background_srgb: [0.11, 0.15, 0.26],
            animate: true,
            anim_speed: 1.0,
            debug_view: DebugView::Final,
            pipeline_mode: StylizationPipelineMode::StylizedHdrToPixel,
            lighting: LightingSettings::default(),
            color: ColorManagementSettings::default(),
            post: PostProcessSettings::default(),
            volume: VolumeSettings::default(),
            volumetric_fog: VolumetricFogSettings::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct StyleUniform {
    pub splat_params: [f32; 4],
    pub sun_relight: [f32; 4],
    pub bg_ambient: [f32; 4],
    pub post_params: [f32; 4],
    pub outline_color_norm: [f32; 4],
    pub counts_debug: [u32; 4],
    /// Linear RGB directional sun tint (xyz) + padding (w = 1.0).
    pub sun_color: [f32; 4],
}

fn srgb_f32_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl RenderSettings {
    pub fn sun_direction(&self) -> Vec3 {
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elevation_deg.to_radians();
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize()
    }

    pub fn to_uniform(&self, total_splats: u32, padded_splats: u32) -> StyleUniform {
        let sun = self.sun_direction();
        let fp_override = match self.footprint_override {
            None => 0.0,
            Some(fp) => (fp as u8 + 1) as f32,
        };
        StyleUniform {
            splat_params: [
                self.splat_scale,
                fp_override,
                self.footprint_softness,
                if self.bayer_alpha_dither { 1.0 } else { 0.0 },
            ],
            sun_relight: [sun.x, sun.y, sun.z, self.relight_strength],
            bg_ambient: [
                srgb_f32_to_linear(self.background_srgb[0]),
                srgb_f32_to_linear(self.background_srgb[1]),
                srgb_f32_to_linear(self.background_srgb[2]),
                self.ambient_strength,
            ],
            post_params: [
                self.dither_mode as u32 as f32,
                self.dither_strength,
                if self.outline_enabled { 1.0 } else { 0.0 },
                self.outline_depth_thresh,
            ],
            outline_color_norm: [
                srgb_f32_to_linear(self.outline_color_srgb[0]),
                srgb_f32_to_linear(self.outline_color_srgb[1]),
                srgb_f32_to_linear(self.outline_color_srgb[2]),
                self.outline_normal_thresh,
            ],
            counts_debug: [
                total_splats,
                padded_splats,
                self.debug_view as u32,
                if self.animate { 1 } else { 0 },
            ],
            sun_color: [
                srgb_f32_to_linear(self.sun_color_srgb[0]),
                srgb_f32_to_linear(self.sun_color_srgb[1]),
                srgb_f32_to_linear(self.sun_color_srgb[2]),
                1.0,
            ],
        }
    }

    /// Preset 1: Stylized PBR Pixel Art (`StylizedHdrToPixel`, crisp Bayer/OKLab/Ramp quantization).
    pub fn apply_stylized_pbr_pixel_preset(&mut self) {
        self.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        self.pixel_scale = 3;
        self.outline_enabled = true;
        self.dither_mode = DitherMode::Bayer4x4;
        self.dither_strength = 0.72;
        self.use_color_ramps = true;
        self.lighting.shadow_filter = ShadowFilterMode::BayerDithered;
        self.color.tonemapper = TonemapperKind::PbrNeutral;
        self.post.bloom_enabled = true;
        self.post.bloom_space = BloomSpace::PixelGrid;
        self.post.bloom_intensity = 0.22;
        self.post.vignette_intensity = 0.0;
    }

    /// Preset 2: HD-2D PBR (Crisp pixel grid + 1px outlines + FullRes optical Bloom + UE 5.9 ACES Filmic).
    pub fn apply_hd2d_pbr_preset(&mut self) {
        self.pipeline_mode = StylizationPipelineMode::Hd2dPbr;
        self.pixel_scale = 2;
        self.outline_enabled = true;
        self.dither_mode = DitherMode::Bayer4x4;
        self.dither_strength = 0.35;
        self.lighting.shadow_filter = ShadowFilterMode::SmoothPcf;
        self.color.tonemapper = TonemapperKind::AcesFilmic;
        self.post.bloom_enabled = true;
        self.post.bloom_space = BloomSpace::FullRes;
        self.post.bloom_intensity = 0.42;
        self.post.vignette_intensity = 0.22;
    }

    /// Preset 3: Full-Resolution True-Color UE 5.9 3DGS PBR (`pixel_scale = 1`, no outlines, ACES Filmic).
    pub fn apply_true_color_pbr_preset(&mut self) {
        self.pipeline_mode = StylizationPipelineMode::Hd2dPbr;
        self.pixel_scale = 1;
        self.outline_enabled = false;
        self.dither_mode = DitherMode::None;
        self.dither_strength = 0.0;
        self.bayer_alpha_dither = false;
        self.lighting.shadow_filter = ShadowFilterMode::SmoothPcf;
        self.color.tonemapper = TonemapperKind::AcesFilmic;
        self.post.bloom_enabled = true;
        self.post.bloom_space = BloomSpace::FullRes;
        self.post.bloom_intensity = 0.35;
        self.post.vignette_intensity = 0.14;
    }
}
