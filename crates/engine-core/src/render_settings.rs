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
}

impl DebugView {
    pub const ALL: [DebugView; 7] = [
        DebugView::Final,
        DebugView::RawSplats,
        DebugView::Normals,
        DebugView::Depth,
        DebugView::KindId,
        DebugView::MpmVelocity,
        DebugView::MpmStress,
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
}
