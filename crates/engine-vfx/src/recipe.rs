//! Data-driven `.vfx.ron` Effect Recipe assets with pixel-art palette alignment and sub-emitters.

use engine_curve::{ColorGradient, Curve1D, GradientStop};
use engine_splat::types::FootprintShape;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MAX_VFX_LAYERS: usize = 16;
pub const MAX_SUB_EMITTER_DEPTH: u8 = 3;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EmitterShape {
    #[default]
    Point,
    Sphere {
        radius: f32,
        #[serde(default)]
        shell_only: bool,
    },
    Cone {
        angle_deg: f32,
        #[serde(default)]
        radius: f32,
    },
    Box {
        half_extents: [f32; 3],
    },
    Spline {
        spline_entity_id: u64,
    },
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SimulationSpace {
    #[default]
    World,
    Local,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VfxShadingMode {
    #[default]
    OpaqueUnlit,
    OpaqueLit,
    VolumetricGlow,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PaletteAlignMode {
    /// Let `pixel_stylize.wgsl` quantize in OKLab (preserves HDR bloom in HD-2D).
    #[default]
    SceneQuantize,
    /// Snap evaluated gradient color to the active `PalettePreset` swatch on CPU.
    SnapToActivePalette,
    /// Lock splat `ramp_id` (`1..=7`) to step through a 4-swatch Ink-Studio ramp.
    LockColorRamp { ramp_id: u8 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BurstDef {
    #[serde(default)]
    pub time: f32,
    pub count_min: u32,
    pub count_max: u32,
    #[serde(default = "default_one")]
    pub cycles: u32,
    #[serde(default = "default_interval")]
    pub interval: f32,
}

fn default_one() -> u32 {
    1
}
fn default_interval() -> f32 {
    0.1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EmissionDef {
    #[serde(default)]
    pub bursts: Vec<BurstDef>,
    #[serde(default)]
    pub rate_over_time: f32,
    #[serde(default = "default_duration")]
    pub duration: f32,
    #[serde(default)]
    pub looping: bool,
    #[serde(default)]
    pub space: SimulationSpace,
}

fn default_duration() -> f32 {
    1.2
}

impl Default for EmissionDef {
    fn default() -> Self {
        Self {
            bursts: vec![BurstDef {
                time: 0.0,
                count_min: 12,
                count_max: 18,
                cycles: 1,
                interval: 0.1,
            }],
            rate_over_time: 0.0,
            duration: default_duration(),
            looping: false,
            space: SimulationSpace::World,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KinematicsDef {
    #[serde(default = "default_life_range")]
    pub lifetime_range: [f32; 2],
    #[serde(default = "default_speed_range")]
    pub speed_range: [f32; 2],
    #[serde(default = "default_gravity")]
    pub gravity_mult: f32,
    #[serde(default = "default_drag")]
    pub drag: f32,
    #[serde(default)]
    pub speed_over_life: Curve1D,
    #[serde(default)]
    pub curl_noise_strength: f32,
    #[serde(default)]
    pub collide_world: bool,
    #[serde(default = "default_bounce")]
    pub bounce: f32,
    #[serde(default = "default_friction")]
    pub friction: f32,
    #[serde(default)]
    pub kill_on_hit: bool,
}

fn default_life_range() -> [f32; 2] {
    [0.35, 0.75]
}
fn default_speed_range() -> [f32; 2] {
    [2.0, 5.0]
}
fn default_gravity() -> f32 {
    1.0
}
fn default_drag() -> f32 {
    0.8
}
fn default_bounce() -> f32 {
    0.45
}
fn default_friction() -> f32 {
    0.25
}

impl Default for KinematicsDef {
    fn default() -> Self {
        Self {
            lifetime_range: default_life_range(),
            speed_range: default_speed_range(),
            gravity_mult: default_gravity(),
            drag: default_drag(),
            speed_over_life: Curve1D::constant(1.0),
            curl_noise_strength: 0.0,
            collide_world: false,
            bounce: default_bounce(),
            friction: default_friction(),
            kill_on_hit: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AppearanceDef {
    #[serde(default = "default_base_size")]
    pub base_size: f32,
    #[serde(default = "Curve1D::fade_out")]
    pub size_over_life: Curve1D,
    #[serde(default)]
    pub stretch_by_velocity: f32,
    #[serde(default)]
    pub color_over_life: ColorGradient,
    #[serde(default = "Curve1D::fade_out")]
    pub alpha_over_life: Curve1D,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default)]
    pub shading: VfxShadingMode,
    #[serde(default = "default_emissive")]
    pub emissive_intensity: f32,
    #[serde(default)]
    pub palette_align: PaletteAlignMode,
    #[serde(default = "default_outline")]
    pub outline_group_id: u16,
}

fn default_base_size() -> f32 {
    0.11
}
fn default_emissive() -> f32 {
    1.2
}
fn default_outline() -> u16 {
    240
}

impl Default for AppearanceDef {
    fn default() -> Self {
        Self {
            base_size: default_base_size(),
            size_over_life: Curve1D::fade_out(),
            stretch_by_velocity: 0.0,
            color_over_life: ColorGradient::default(),
            alpha_over_life: Curve1D::fade_out(),
            footprint: FootprintShape::HardDisc,
            shading: VfxShadingMode::OpaqueUnlit,
            emissive_intensity: default_emissive(),
            palette_align: PaletteAlignMode::SceneQuantize,
            outline_group_id: default_outline(),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubEmitterTrigger {
    OnBirth,
    OnCollision,
    OnDeath,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubEmitterDef {
    pub trigger: SubEmitterTrigger,
    pub recipe_uri: String,
    #[serde(default = "default_inherit")]
    pub inherit_velocity: f32,
    #[serde(default = "default_prob")]
    pub probability: f32,
}

fn default_inherit() -> f32 {
    0.25
}
fn default_prob() -> f32 {
    1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VfxLayerDef {
    pub name: String,
    #[serde(default)]
    pub shape: EmitterShape,
    #[serde(default)]
    pub emission: EmissionDef,
    #[serde(default)]
    pub kinematics: KinematicsDef,
    #[serde(default)]
    pub appearance: AppearanceDef,
    #[serde(default)]
    pub sub_emitters: Vec<SubEmitterDef>,
}

impl Default for VfxLayerDef {
    fn default() -> Self {
        Self {
            name: "Main".into(),
            shape: EmitterShape::Point,
            emission: EmissionDef::default(),
            kinematics: KinematicsDef::default(),
            appearance: AppearanceDef::default(),
            sub_emitters: Vec::new(),
        }
    }
}

/// Assetized `.vfx.ron` multi-layer pixel-art VFX recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VfxRecipeAsset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub layers: Vec<VfxLayerDef>,
}

impl Default for VfxRecipeAsset {
    fn default() -> Self {
        Self::preset_metal_sparks()
    }
}

impl VfxRecipeAsset {
    pub fn to_ron_pretty(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize VfxRecipeAsset: {e}"))
    }

    pub fn from_ron(src: &str) -> Result<Self, String> {
        ron::from_str(src).map_err(|e| format!("Failed to parse VfxRecipeAsset RON: {e}"))
    }

    pub fn validate(&self) -> Vec<String> {
        let mut errs = Vec::new();
        if self.name.trim().is_empty() {
            errs.push("VfxRecipeAsset.name cannot be empty".into());
        }
        if self.layers.is_empty() {
            errs.push("VfxRecipeAsset must contain at least 1 layer".into());
        }
        if self.layers.len() > MAX_VFX_LAYERS {
            errs.push(format!("Exceeds MAX_VFX_LAYERS ({MAX_VFX_LAYERS})"));
        }
        for (i, l) in self.layers.iter().enumerate() {
            if !l.emission.duration.is_finite() || l.emission.duration <= 0.0 {
                errs.push(format!("Layer[{i}] '{}' has non-positive duration", l.name));
            }
            if !l.appearance.base_size.is_finite() || l.appearance.base_size <= 0.0 {
                errs.push(format!("Layer[{i}] '{}' has non-positive base_size", l.name));
            }
        }
        errs
    }

    /// Built-in preset: bright golden-orange sparks bouncing off stone/metal (Track B VolumetricGlow).
    pub fn preset_metal_sparks() -> Self {
        Self {
            name: "metal_sparks".into(),
            description: "Hot anisotropic sparks with world bounce + pixel ramp glow".into(),
            layers: vec![VfxLayerDef {
                name: "Sparks".into(),
                shape: EmitterShape::Cone {
                    angle_deg: 42.0,
                    radius: 0.05,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 18,
                        count_max: 26,
                        cycles: 1,
                        interval: 0.05,
                    }],
                    rate_over_time: 0.0,
                    duration: 0.75,
                    looping: false,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.28, 0.62],
                    speed_range: [3.2, 6.8],
                    gravity_mult: 1.4,
                    drag: 0.6,
                    speed_over_life: Curve1D::linear(1.0, 0.35),
                    curl_noise_strength: 0.25,
                    collide_world: true,
                    bounce: 0.55,
                    friction: 0.2,
                    kill_on_hit: false,
                },
                appearance: AppearanceDef {
                    base_size: 0.09,
                    size_over_life: Curve1D::fade_out(),
                    stretch_by_velocity: 0.14,
                    color_over_life: ColorGradient {
                        stops: vec![
                            GradientStop::new(0.0, [255, 252, 200, 255]),
                            GradientStop::new(0.4, [255, 190, 56, 255]),
                            GradientStop::new(1.0, [220, 64, 24, 0]),
                        ],
                        ..Default::default()
                    },
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::VolumetricGlow,
                    emissive_intensity: 2.6,
                    palette_align: PaletteAlignMode::SnapToActivePalette,
                    outline_group_id: 241,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    pub fn preset_dust_puff() -> Self {
        Self {
            name: "dust_puff".into(),
            description: "Soft pixel footstep/landing dust ring".into(),
            layers: vec![VfxLayerDef {
                name: "Dust".into(),
                shape: EmitterShape::Sphere {
                    radius: 0.18,
                    shell_only: true,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 10,
                        count_max: 14,
                        cycles: 1,
                        interval: 0.1,
                    }],
                    rate_over_time: 0.0,
                    duration: 0.65,
                    looping: false,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.3, 0.6],
                    speed_range: [0.7, 1.8],
                    gravity_mult: -0.15,
                    drag: 2.4,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.16,
                    size_over_life: Curve1D::bell(1.3),
                    stretch_by_velocity: 0.0,
                    color_over_life: ColorGradient::two_tone(
                        [214, 198, 174, 220],
                        [150, 142, 132, 0],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::SoftGaussian,
                    shading: VfxShadingMode::OpaqueLit,
                    emissive_intensity: 0.0,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 242,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    pub fn preset_wood_splinters() -> Self {
        Self {
            name: "wood_splinters".into(),
            description: "Elongated wooden chips on slash/fracture".into(),
            layers: vec![VfxLayerDef {
                name: "Splinters".into(),
                shape: EmitterShape::Cone {
                    angle_deg: 55.0,
                    radius: 0.12,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 12,
                        count_max: 18,
                        cycles: 1,
                        interval: 0.1,
                    }],
                    rate_over_time: 0.0,
                    duration: 0.9,
                    looping: false,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.45, 0.85],
                    speed_range: [2.2, 4.8],
                    gravity_mult: 1.6,
                    drag: 0.4,
                    collide_world: true,
                    bounce: 0.35,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.10,
                    size_over_life: Curve1D::linear(1.0, 0.65),
                    stretch_by_velocity: 0.16,
                    color_over_life: ColorGradient::two_tone(
                        [178, 126, 72, 255],
                        [110, 74, 42, 255],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::Square,
                    shading: VfxShadingMode::OpaqueLit,
                    emissive_intensity: 0.0,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 243,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    pub fn preset_water_splash() -> Self {
        Self {
            name: "water_splash".into(),
            description: "Bright cyan-white water droplets".into(),
            layers: vec![VfxLayerDef {
                name: "Droplets".into(),
                shape: EmitterShape::Cone {
                    angle_deg: 48.0,
                    radius: 0.14,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 14,
                        count_max: 22,
                        cycles: 1,
                        interval: 0.1,
                    }],
                    rate_over_time: 0.0,
                    duration: 0.75,
                    looping: false,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.3, 0.65],
                    speed_range: [2.0, 4.4],
                    gravity_mult: 1.5,
                    drag: 0.5,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.11,
                    size_over_life: Curve1D::fade_out(),
                    stretch_by_velocity: 0.1,
                    color_over_life: ColorGradient::two_tone(
                        [210, 245, 255, 255],
                        [74, 178, 240, 0],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::VolumetricGlow,
                    emissive_intensity: 0.85,
                    palette_align: PaletteAlignMode::SnapToActivePalette,
                    outline_group_id: 244,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    pub fn preset_fire_ember() -> Self {
        Self {
            name: "fire_ember".into(),
            description: "Rising glowing embers with 4-step fire ramp lock".into(),
            layers: vec![VfxLayerDef {
                name: "Embers".into(),
                shape: EmitterShape::Sphere {
                    radius: 0.35,
                    shell_only: false,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 14,
                        count_max: 20,
                        cycles: 1,
                        interval: 0.1,
                    }],
                    rate_over_time: 18.0,
                    duration: 1.5,
                    looping: true,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.6, 1.3],
                    speed_range: [0.8, 2.2],
                    gravity_mult: -0.45,
                    drag: 0.9,
                    curl_noise_strength: 1.1,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.12,
                    size_over_life: Curve1D::bell(1.2),
                    stretch_by_velocity: 0.06,
                    color_over_life: ColorGradient {
                        stops: vec![
                            GradientStop::new(0.0, [255, 244, 150, 255]),
                            GradientStop::new(0.5, [255, 130, 36, 255]),
                            GradientStop::new(1.0, [140, 28, 18, 0]),
                        ],
                        ..Default::default()
                    },
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::VolumetricGlow,
                    emissive_intensity: 2.2,
                    palette_align: PaletteAlignMode::LockColorRamp { ramp_id: 6 },
                    outline_group_id: 245,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    pub fn builtin_presets() -> Vec<Self> {
        vec![
            Self::preset_metal_sparks(),
            Self::preset_dust_puff(),
            Self::preset_wood_splinters(),
            Self::preset_water_splash(),
            Self::preset_fire_ember(),
        ]
    }
}
