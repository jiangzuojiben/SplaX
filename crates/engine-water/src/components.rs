//! First-class ECS Water & Buoyancy components (`WaterBodyComp`, `BuoyancyComp`).
//!
//! Pure L1 headless data definitions (zero `wgpu`, zero `egui`, zero `mlua`) supporting:
//! - Infinite CDLOD Clipmap Oceans (`WaterKind::Ocean`) with 3-Cascade JONSWAP/TMA FFT spectra
//! - Lakes & Ponds (`WaterKind::Lake`, `WaterKind::Pond`)
//! - Sloping variable-width `Spline3D` Rivers (`WaterKind::River`) with Dual-Phase FlowMaps
//! - 4-Stage Parabolic Waterfalls (`WaterKind::Waterfall`)
//! - Multi-probe Archimedes Buoyancy (`BuoyancyComp`)

use engine_curve::Spline3D;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[inline]
pub fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn default_true() -> bool {
    true
}

/// Topological & behavioral category of a water body.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WaterKind {
    /// Camera-following nested CDLOD Clipmap infinite ocean driven by WebGPU FFT spectrum.
    Ocean,
    /// Bounded planar or circular lake/basin with full refraction, caustics, SSR & Wave Particles.
    #[default]
    Lake,
    /// Sloping variable-width `Spline3D` river ribbon with Dual-Phase FlowMap advection.
    River,
    /// Compact decorative pond or canal pool.
    Pond,
    /// 4-stage parabolic free-fall waterfall (crest lip + refracting sheet + plunge Wave Particles + 3DGS mist).
    Waterfall,
}

impl WaterKind {
    pub const ALL: [Self; 5] = [
        Self::Ocean,
        Self::Lake,
        Self::River,
        Self::Pond,
        Self::Waterfall,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Ocean => "Ocean (Infinite CDLOD + FFT)",
            Self::Lake => "Lake (Basin)",
            Self::River => "River (Spline3D FlowMap)",
            Self::Pond => "Pond / Canal",
            Self::Waterfall => "Waterfall (4-Stage)",
        }
    }
}

/// Cross-platform GPU water simulation & Splat emission budget tier.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WaterQualityTier {
    /// Mobile: 1-Cascade 64x64 FFT + 4 Splat Clipmap Rings (24x24) + 4,096 MPM Waterfall Splats.
    Low,
    /// WebGPU Browser: 2-Cascade 128x128 FFT + 5 Splat Clipmap Rings (32x32) + 8,192 MPM Waterfall Splats.
    Medium,
    /// Desktop: 3-Cascade 128x128 FFT + 6 Splat Clipmap Rings (48x48) + 16,384 MPM Waterfall Splats.
    #[default]
    High,
}

impl WaterQualityTier {
    #[inline]
    pub fn fft_resolution(self) -> u32 {
        match self {
            Self::Low => 64,
            Self::Medium | Self::High => 128,
        }
    }

    #[inline]
    pub fn fft_cascades(self) -> u32 {
        match self {
            Self::Low => 1,
            Self::Medium => 2,
            Self::High => 3,
        }
    }

    #[inline]
    pub fn splat_clipmap_rings(self) -> u32 {
        match self {
            Self::Low => 4,
            Self::Medium => 5,
            Self::High => 6,
        }
    }

    #[inline]
    pub fn splat_ring_grid(self) -> u32 {
        match self {
            Self::Low => 24,
            Self::Medium => 32,
            Self::High => 48,
        }
    }

    #[inline]
    pub fn mpm_waterfall_particles(self) -> u32 {
        match self {
            Self::Low => 4_096,
            Self::Medium => 8_192,
            Self::High => 16_384,
        }
    }
}

/// Per-water-body stylization override (`Auto` follows global `StylizationPipelineMode`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WaterStylizeMode {
    #[default]
    Auto,
    PhysicalPbr,
    StylizedPixel,
    PainterlyWatercolor,
    GlyphAscii,
}

/// Built-in artistic & physical water presets.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WaterMaterialPreset {
    #[default]
    DeepOcean,
    ClearTropical,
    AlpineRiver,
    MurkySwamp,
    NightCanal,
    StylizedPixel,
    PainterlyWatercolor,
}

/// Optical & stylistic surface parameters for a water body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WaterMaterial {
    /// Beer-Lambert RGB optical absorption coefficients (higher = absorbs faster with depth).
    #[serde(default = "default_absorption")]
    pub absorption_rgb: [f32; 3],
    /// Subsurface & volume in-scatter color (shallow turquoise / deep teal / emerald).
    #[serde(default = "default_scatter")]
    pub scatter_rgb: [f32; 3],
    /// Base GGX microsurface roughness (`0.01..=0.6`, boosted automatically with distance).
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    /// Index of refraction (`1.333` for pure water).
    #[serde(default = "default_ior")]
    pub ior: f32,
    /// Screen-space refraction UV distortion scale (`0.0..=0.15`).
    #[serde(default = "default_refraction_strength")]
    pub refraction_strength: f32,
    /// World-space projected underwater caustics intensity (`0.0..=3.0`).
    #[serde(default = "default_caustics_strength")]
    pub caustics_strength: f32,
    /// Caustics tiling frequency in world meters.
    #[serde(default = "default_caustics_scale")]
    pub caustics_scale: f32,
    /// Shoreline & object-intersection foam depth band (world meters).
    #[serde(default = "default_foam_depth")]
    pub foam_depth: f32,
    /// Crest & shoreline foam albedo tint (linear RGB).
    #[serde(default = "default_foam_color")]
    pub foam_color: [f32; 3],
    /// Hi-Z SSR reflection weight (`0.0..=1.0`).
    #[serde(default = "default_one")]
    pub ssr_strength: f32,
    /// Wave-crest subsurface forward-scatter glow intensity (`0.0..=2.0`).
    #[serde(default = "default_sss_strength")]
    pub sss_strength: f32,
    /// Height above water surface where 3DGS shoreline rocks/sand darken & become glossy (`0.0..=1.0`m).
    #[serde(default = "default_wet_band_height")]
    pub wet_band_height: f32,
    /// Underwater Beer-Lambert fog density when camera submerges.
    #[serde(default = "default_underwater_fog")]
    pub underwater_fog_density: f32,
    /// Optional stylization override (`Auto` adapts to active `StylizationPipelineMode`).
    #[serde(default)]
    pub stylize_mode: WaterStylizeMode,
    /// Strength of smoothed flow/wave normal hint injected into Painterly 3.0 structure tensor (`0.0..=1.0`).
    #[serde(default = "default_painterly_hint")]
    pub painterly_flow_hint: f32,
}

fn default_absorption() -> [f32; 3] {
    [0.42, 0.14, 0.06]
}
fn default_scatter() -> [f32; 3] {
    [0.02, 0.14, 0.19]
}
fn default_roughness() -> f32 {
    0.045
}
fn default_ior() -> f32 {
    1.333
}
fn default_refraction_strength() -> f32 {
    0.045
}
fn default_caustics_strength() -> f32 {
    0.85
}
fn default_caustics_scale() -> f32 {
    0.55
}
fn default_foam_depth() -> f32 {
    0.55
}
fn default_foam_color() -> [f32; 3] {
    [0.92, 0.96, 1.0]
}
fn default_one() -> f32 {
    1.0
}
fn default_sss_strength() -> f32 {
    0.65
}
fn default_wet_band_height() -> f32 {
    0.28
}
fn default_underwater_fog() -> f32 {
    0.16
}
fn default_painterly_hint() -> f32 {
    0.55
}

impl Default for WaterMaterial {
    fn default() -> Self {
        Self::from_preset(WaterMaterialPreset::DeepOcean)
    }
}

impl WaterMaterial {
    pub fn from_preset(preset: WaterMaterialPreset) -> Self {
        match preset {
            WaterMaterialPreset::DeepOcean => Self {
                absorption_rgb: [0.46, 0.15, 0.06],
                scatter_rgb: [0.015, 0.12, 0.18],
                roughness: 0.045,
                ior: 1.333,
                refraction_strength: 0.045,
                caustics_strength: 0.75,
                caustics_scale: 0.50,
                foam_depth: 0.65,
                foam_color: [0.92, 0.96, 1.0],
                ssr_strength: 1.0,
                sss_strength: 0.75,
                wet_band_height: 0.30,
                underwater_fog_density: 0.14,
                stylize_mode: WaterStylizeMode::Auto,
                painterly_flow_hint: 0.55,
            },
            WaterMaterialPreset::ClearTropical => Self {
                absorption_rgb: [0.34, 0.08, 0.04],
                scatter_rgb: [0.04, 0.28, 0.32],
                roughness: 0.03,
                ior: 1.333,
                refraction_strength: 0.055,
                caustics_strength: 1.35,
                caustics_scale: 0.70,
                foam_depth: 0.45,
                foam_color: [0.95, 0.99, 1.0],
                ssr_strength: 0.95,
                sss_strength: 0.95,
                wet_band_height: 0.26,
                underwater_fog_density: 0.08,
                stylize_mode: WaterStylizeMode::Auto,
                painterly_flow_hint: 0.50,
            },
            WaterMaterialPreset::AlpineRiver => Self {
                absorption_rgb: [0.38, 0.14, 0.09],
                scatter_rgb: [0.04, 0.20, 0.22],
                roughness: 0.055,
                ior: 1.333,
                refraction_strength: 0.05,
                caustics_strength: 1.05,
                caustics_scale: 0.95,
                foam_depth: 0.50,
                foam_color: [0.94, 0.98, 1.0],
                ssr_strength: 0.90,
                sss_strength: 0.55,
                wet_band_height: 0.24,
                underwater_fog_density: 0.12,
                stylize_mode: WaterStylizeMode::Auto,
                painterly_flow_hint: 0.70,
            },
            WaterMaterialPreset::MurkySwamp => Self {
                absorption_rgb: [0.95, 0.65, 1.20],
                scatter_rgb: [0.06, 0.10, 0.04],
                roughness: 0.08,
                ior: 1.34,
                refraction_strength: 0.025,
                caustics_strength: 0.18,
                caustics_scale: 0.60,
                foam_depth: 0.30,
                foam_color: [0.76, 0.80, 0.68],
                ssr_strength: 0.85,
                sss_strength: 0.20,
                wet_band_height: 0.35,
                underwater_fog_density: 0.45,
                stylize_mode: WaterStylizeMode::Auto,
                painterly_flow_hint: 0.45,
            },
            WaterMaterialPreset::NightCanal => Self {
                absorption_rgb: [0.60, 0.28, 0.16],
                scatter_rgb: [0.01, 0.045, 0.075],
                roughness: 0.032,
                ior: 1.333,
                refraction_strength: 0.035,
                caustics_strength: 0.35,
                caustics_scale: 0.75,
                foam_depth: 0.25,
                foam_color: [0.85, 0.90, 0.96],
                ssr_strength: 1.0,
                sss_strength: 0.25,
                wet_band_height: 0.22,
                underwater_fog_density: 0.22,
                stylize_mode: WaterStylizeMode::Auto,
                painterly_flow_hint: 0.50,
            },
            WaterMaterialPreset::StylizedPixel => Self {
                absorption_rgb: [0.50, 0.18, 0.08],
                scatter_rgb: [0.06, 0.26, 0.36],
                roughness: 0.04,
                ior: 1.333,
                refraction_strength: 0.02,
                caustics_strength: 0.90,
                caustics_scale: 0.65,
                foam_depth: 0.50,
                foam_color: [0.96, 0.99, 1.0],
                ssr_strength: 0.80,
                sss_strength: 0.50,
                wet_band_height: 0.20,
                underwater_fog_density: 0.14,
                stylize_mode: WaterStylizeMode::StylizedPixel,
                painterly_flow_hint: 0.40,
            },
            WaterMaterialPreset::PainterlyWatercolor => Self {
                absorption_rgb: [0.40, 0.14, 0.07],
                scatter_rgb: [0.05, 0.22, 0.30],
                roughness: 0.06,
                ior: 1.333,
                refraction_strength: 0.03,
                caustics_strength: 0.65,
                caustics_scale: 0.55,
                foam_depth: 0.55,
                foam_color: [0.97, 0.97, 0.94],
                ssr_strength: 0.85,
                sss_strength: 0.60,
                wet_band_height: 0.25,
                underwater_fog_density: 0.12,
                stylize_mode: WaterStylizeMode::PainterlyWatercolor,
                painterly_flow_hint: 0.85,
            },
        }
    }

    pub fn sanitized(&self) -> Self {
        Self {
            absorption_rgb: [
                sanitize_f32(self.absorption_rgb[0], 0.42).clamp(0.01, 4.0),
                sanitize_f32(self.absorption_rgb[1], 0.14).clamp(0.01, 4.0),
                sanitize_f32(self.absorption_rgb[2], 0.06).clamp(0.01, 4.0),
            ],
            scatter_rgb: [
                sanitize_f32(self.scatter_rgb[0], 0.02).clamp(0.0, 2.0),
                sanitize_f32(self.scatter_rgb[1], 0.14).clamp(0.0, 2.0),
                sanitize_f32(self.scatter_rgb[2], 0.19).clamp(0.0, 2.0),
            ],
            roughness: sanitize_f32(self.roughness, 0.045).clamp(0.01, 0.85),
            ior: sanitize_f32(self.ior, 1.333).clamp(1.01, 2.0),
            refraction_strength: sanitize_f32(self.refraction_strength, 0.045).clamp(0.0, 0.25),
            caustics_strength: sanitize_f32(self.caustics_strength, 0.85).clamp(0.0, 4.0),
            caustics_scale: sanitize_f32(self.caustics_scale, 0.55).clamp(0.05, 8.0),
            foam_depth: sanitize_f32(self.foam_depth, 0.55).clamp(0.0, 4.0),
            foam_color: [
                sanitize_f32(self.foam_color[0], 0.92).clamp(0.0, 2.0),
                sanitize_f32(self.foam_color[1], 0.96).clamp(0.0, 2.0),
                sanitize_f32(self.foam_color[2], 1.0).clamp(0.0, 2.0),
            ],
            ssr_strength: sanitize_f32(self.ssr_strength, 1.0).clamp(0.0, 1.0),
            sss_strength: sanitize_f32(self.sss_strength, 0.65).clamp(0.0, 3.0),
            wet_band_height: sanitize_f32(self.wet_band_height, 0.28).clamp(0.0, 2.0),
            underwater_fog_density: sanitize_f32(self.underwater_fog_density, 0.16).clamp(0.0, 3.0),
            stylize_mode: self.stylize_mode,
            painterly_flow_hint: sanitize_f32(self.painterly_flow_hint, 0.55).clamp(0.0, 1.0),
        }
    }
}

/// JONSWAP / TMA multi-cascade WebGPU FFT ocean spectrum parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OceanSpectrumConfig {
    /// Wind speed at 10m altitude in m/s (`0.5..=35.0`, Beaufort scale; modulated by `WindFieldComp`).
    #[serde(default = "default_wind_speed")]
    pub wind_speed: f32,
    /// Primary wind angle in degrees (`0..=360`).
    #[serde(default = "default_wind_angle")]
    pub wind_angle_deg: f32,
    /// Wind fetch distance in meters (`500.0..=500_000.0`).
    #[serde(default = "default_fetch")]
    pub fetch: f32,
    /// Directional swell alignment (`0.0` = isotropic chop, `1.0` = clean directional swell).
    #[serde(default = "default_swell")]
    pub swell: f32,
    /// Horizontal Gerstner/FFT choppiness factor (`0.0..=2.2`, default `1.25`).
    #[serde(default = "default_choppiness")]
    pub choppiness: f32,
    /// Global vertical wave amplitude multiplier (`0.0..=4.0`, default `1.0`).
    #[serde(default = "default_one")]
    pub wave_scale: f32,
    /// World patch sizes (meters) for the 3 FFT cascades `[Large Swell, Mid Waves, Fine Ripples]`.
    #[serde(default = "default_cascade_lengths")]
    pub cascade_lengths: [f32; 3],
    /// Coupling weight `[0, 1]` to `WindFieldComp` global speed & direction.
    #[serde(default = "default_one")]
    pub wind_field_coupling: f32,
    /// Whitecap crest foam Jacobian threshold (`-0.5..=1.0`, lower = more whitecaps).
    #[serde(default = "default_foam_bias")]
    pub foam_bias: f32,
}

fn default_wind_speed() -> f32 {
    9.5
}
fn default_wind_angle() -> f32 {
    28.0
}
fn default_fetch() -> f32 {
    100_000.0
}
fn default_swell() -> f32 {
    0.45
}
fn default_choppiness() -> f32 {
    1.25
}
fn default_cascade_lengths() -> [f32; 3] {
    [250.0, 45.0, 7.0]
}
fn default_foam_bias() -> f32 {
    0.35
}

impl Default for OceanSpectrumConfig {
    fn default() -> Self {
        Self {
            wind_speed: default_wind_speed(),
            wind_angle_deg: default_wind_angle(),
            fetch: default_fetch(),
            swell: default_swell(),
            choppiness: default_choppiness(),
            wave_scale: 1.0,
            cascade_lengths: default_cascade_lengths(),
            wind_field_coupling: 1.0,
            foam_bias: default_foam_bias(),
        }
    }
}

impl OceanSpectrumConfig {
    pub fn sanitized(&self) -> Self {
        Self {
            wind_speed: sanitize_f32(self.wind_speed, 9.5).clamp(0.5, 40.0),
            wind_angle_deg: sanitize_f32(self.wind_angle_deg, 28.0).rem_euclid(360.0),
            fetch: sanitize_f32(self.fetch, 100_000.0).clamp(100.0, 1_000_000.0),
            swell: sanitize_f32(self.swell, 0.45).clamp(0.0, 1.0),
            choppiness: sanitize_f32(self.choppiness, 1.25).clamp(0.0, 2.5),
            wave_scale: sanitize_f32(self.wave_scale, 1.0).clamp(0.0, 5.0),
            cascade_lengths: [
                sanitize_f32(self.cascade_lengths[0], 250.0).clamp(16.0, 1024.0),
                sanitize_f32(self.cascade_lengths[1], 45.0).clamp(4.0, 256.0),
                sanitize_f32(self.cascade_lengths[2], 7.0).clamp(1.0, 64.0),
            ],
            wind_field_coupling: sanitize_f32(self.wind_field_coupling, 1.0).clamp(0.0, 1.0),
            foam_bias: sanitize_f32(self.foam_bias, 0.35).clamp(-1.0, 1.5),
        }
    }
}

/// Parameters for MLS-MPM `WaterKind::Waterfall` entities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WaterfallParams {
    /// Width of the waterfall lip in world meters.
    #[serde(default = "default_wf_width")]
    pub width: f32,
    /// Vertical drop height in world meters.
    #[serde(default = "default_wf_drop")]
    pub drop_height: f32,
    /// Initial horizontal crest outflow velocity (m/s).
    #[serde(default = "default_wf_v0")]
    pub initial_speed: f32,
    /// Free-fall gravity acceleration (m/s^2).
    #[serde(default = "default_wf_g")]
    pub gravity: f32,
    /// Whitewater streak foam density (`0.0..=2.0`).
    #[serde(default = "default_one")]
    pub foam_intensity: f32,
    /// 3DGS plunge-pool mist particle emission rate multiplier (`0.0..=3.0`).
    #[serde(default = "default_one")]
    pub mist_rate: f32,
    /// Subtle rainbow halo intensity in back-lit mist (`0.0..=1.0`).
    #[serde(default = "default_wf_rainbow")]
    pub rainbow_strength: f32,
    /// Plunge-pool MPM splash & aeration intensity multiplier (`0.0..=2.0`).
    #[serde(default = "default_one", alias = "plunge_ripple_strength")]
    pub plunge_splash_strength: f32,
}

fn default_wf_width() -> f32 {
    3.5
}
fn default_wf_drop() -> f32 {
    8.0
}
fn default_wf_v0() -> f32 {
    2.4
}
fn default_wf_g() -> f32 {
    9.81
}
fn default_wf_rainbow() -> f32 {
    0.35
}

impl Default for WaterfallParams {
    fn default() -> Self {
        Self {
            width: default_wf_width(),
            drop_height: default_wf_drop(),
            initial_speed: default_wf_v0(),
            gravity: default_wf_g(),
            foam_intensity: 1.0,
            mist_rate: 1.0,
            rainbow_strength: default_wf_rainbow(),
            plunge_splash_strength: 1.0,
        }
    }
}

/// First-class ECS Water Body component (`WaterBodyComp`), rendered purely via 3D Gaussian Splats
/// and simulated via WebGPU FFT (Ocean macro swells) + WGSL MLS-MPM (Waterfalls, wakes & splashes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WaterBodyComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub kind: WaterKind,
    /// Bounded XZ extents `[width, depth]` for `Lake` / `Pond` (ignored for infinite `Ocean`).
    #[serde(default = "default_size_xz")]
    pub size_xz: [f32; 2],
    /// Circular pond shape mask for `Pond` / `Lake`.
    #[serde(default)]
    pub circular: bool,
    /// Relative GPU Splat emission density multiplier (`0.25..=2.0`, default `1.0`).
    #[serde(default = "default_one")]
    pub splat_density: f32,
    /// Optional 3D parametric spline driving sloping variable-width `River` or curved `Waterfall`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spline3d: Option<Spline3D>,
    /// River default width (when spline points don't specify custom width) & flow speed (m/s).
    #[serde(default = "default_river_width")]
    pub river_width: f32,
    #[serde(default = "default_river_speed")]
    pub flow_speed: f32,
    /// Optical & stylistic material parameters.
    #[serde(default)]
    pub material: WaterMaterial,
    /// WebGPU FFT ocean wave spectrum settings (active for `Ocean` and large `Lake`s).
    #[serde(default)]
    pub ocean_spectrum: OceanSpectrumConfig,
    /// MLS-MPM fluid particle budget for `Waterfall` or localized splash/wake simulation.
    #[serde(default = "default_mpm_fluid_budget")]
    pub mpm_fluid_budget: u32,
    /// Optional Y elevation below which MPM waterfall fluid particles recycle back to the emitter lip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpm_recycle_basin_y: Option<f32>,
    /// MLS-MPM waterfall parameters (used when `kind == WaterKind::Waterfall`).
    #[serde(default)]
    pub waterfall: WaterfallParams,
    /// Cross-platform GPU simulation & Splat budget tier.
    #[serde(default)]
    pub quality_tier: WaterQualityTier,
    /// Enable 3DGS spray/foam/mist emission on high crests, shorelines & waterfalls.
    #[serde(default = "default_true")]
    pub enable_splat_spray: bool,
    /// Automatically synchronize level/flow with active `TerrainComp` when `true`.
    #[serde(default)]
    pub terrain_sync: bool,
}

fn default_size_xz() -> [f32; 2] {
    [24.0, 24.0]
}
fn default_mpm_fluid_budget() -> u32 {
    8192
}
fn default_river_width() -> f32 {
    3.2
}
fn default_river_speed() -> f32 {
    1.8
}

impl Default for WaterBodyComp {
    fn default() -> Self {
        Self {
            enabled: true,
            kind: WaterKind::Lake,
            size_xz: default_size_xz(),
            circular: false,
            splat_density: 1.0,
            spline3d: None,
            river_width: default_river_width(),
            flow_speed: default_river_speed(),
            material: WaterMaterial::default(),
            ocean_spectrum: OceanSpectrumConfig::default(),
            mpm_fluid_budget: default_mpm_fluid_budget(),
            mpm_recycle_basin_y: None,
            waterfall: WaterfallParams::default(),
            quality_tier: WaterQualityTier::High,
            enable_splat_spray: true,
            terrain_sync: false,
        }
    }
}

impl WaterBodyComp {
    pub fn ocean(preset: WaterMaterialPreset) -> Self {
        Self {
            kind: WaterKind::Ocean,
            material: WaterMaterial::from_preset(preset),
            ..Self::default()
        }
    }

    pub fn lake(size_xz: [f32; 2], preset: WaterMaterialPreset) -> Self {
        Self {
            kind: WaterKind::Lake,
            size_xz,
            material: WaterMaterial::from_preset(preset),
            ..Self::default()
        }
    }

    pub fn river(spline: Spline3D, width: f32, flow_speed: f32) -> Self {
        Self {
            kind: WaterKind::River,
            spline3d: Some(spline),
            river_width: width,
            flow_speed,
            material: WaterMaterial::from_preset(WaterMaterialPreset::AlpineRiver),
            ..Self::default()
        }
    }

    pub fn waterfall(params: WaterfallParams) -> Self {
        Self {
            kind: WaterKind::Waterfall,
            waterfall: params,
            material: WaterMaterial::from_preset(WaterMaterialPreset::AlpineRiver),
            ..Self::default()
        }
    }
}

/// Single Archimedes buoyancy sampling probe in entity local space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BuoyancyProbe {
    pub local_offset: [f32; 3],
    /// Probe displacement radius (meters).
    #[serde(default = "default_probe_radius")]
    pub radius: f32,
    /// Buoyancy lift multiplier (`1.0` = neutral, `> 1.0` floats higher).
    #[serde(default = "default_probe_lift")]
    pub lift_factor: f32,
}

fn default_probe_radius() -> f32 {
    0.45
}
fn default_probe_lift() -> f32 {
    1.6
}

impl Default for BuoyancyProbe {
    fn default() -> Self {
        Self {
            local_offset: [0.0, 0.0, 0.0],
            radius: default_probe_radius(),
            lift_factor: default_probe_lift(),
        }
    }
}

/// Multi-probe Archimedes Buoyancy & Kelvin-Wake component (`BuoyancyComp`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BuoyancyComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Object mass in kg (`0.5..=100_000.0`).
    #[serde(default = "default_mass")]
    pub mass: f32,
    /// Linear hydrodynamic water drag coefficient.
    #[serde(default = "default_lin_drag")]
    pub linear_drag: f32,
    /// Angular hydrodynamic rotational damping.
    #[serde(default = "default_ang_drag")]
    pub angular_drag: f32,
    /// Coupling weight to river/ocean surface flow velocity.
    #[serde(default = "default_one")]
    pub flow_coupling: f32,
    /// Emit MLS-MPM wake splashes when moving through water.
    #[serde(default = "default_true")]
    pub emit_wake_particles: bool,
    /// Local-space buoyancy probes (4-corner hull layout by default).
    #[serde(default = "default_raft_probes")]
    pub probes: Vec<BuoyancyProbe>,
    // Transient Play-mode kinematic state (stripped on serde, reset on Stop)
    #[serde(skip)]
    #[schemars(skip)]
    pub velocity: [f32; 3],
    #[serde(skip)]
    #[schemars(skip)]
    pub angular_velocity: [f32; 3],
}

fn default_mass() -> f32 {
    120.0
}
fn default_lin_drag() -> f32 {
    2.4
}
fn default_ang_drag() -> f32 {
    3.2
}

fn default_raft_probes() -> Vec<BuoyancyProbe> {
    vec![
        BuoyancyProbe { local_offset: [-0.8, 0.0, -1.0], radius: 0.45, lift_factor: 1.6 },
        BuoyancyProbe { local_offset: [ 0.8, 0.0, -1.0], radius: 0.45, lift_factor: 1.6 },
        BuoyancyProbe { local_offset: [-0.8, 0.0,  1.0], radius: 0.45, lift_factor: 1.6 },
        BuoyancyProbe { local_offset: [ 0.8, 0.0,  1.0], radius: 0.45, lift_factor: 1.6 },
    ]
}

impl Default for BuoyancyComp {
    fn default() -> Self {
        Self {
            enabled: true,
            mass: default_mass(),
            linear_drag: default_lin_drag(),
            angular_drag: default_ang_drag(),
            flow_coupling: 1.0,
            emit_wake_particles: true,
            probes: default_raft_probes(),
            velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
        }
    }
}
