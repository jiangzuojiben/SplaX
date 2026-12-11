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
    /// Writes crisp 3D depth to G-Buffer (true foreground occlusion) + custom per-emitter HDR emissive glow!
    OpaqueEmissive,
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
    /// Aerodynamic coupling multiplier to the unified 3D Wind Field (`0.0` = immune, `1.0` = standard, `2.0` = light leaves/sparks).
    #[serde(default = "default_wind_influence")]
    pub wind_influence: f32,
}

fn default_wind_influence() -> f32 {
    1.0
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
            wind_influence: default_wind_influence(),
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
                    wind_influence: 0.85,
                },
                appearance: AppearanceDef {
                    base_size: 0.036,
                    size_over_life: Curve1D::fade_out(),
                    stretch_by_velocity: 0.05,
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
                    shading: VfxShadingMode::OpaqueUnlit,
                    emissive_intensity: 2.8,
                    palette_align: PaletteAlignMode::SnapToActivePalette,
                    outline_group_id: 241,
                },
                sub_emitters: Vec::new(),
            },
            VfxLayerDef {
                name: "SparkHalo".into(),
                shape: EmitterShape::Cone {
                    angle_deg: 50.0,
                    radius: 0.08,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 8,
                        count_max: 12,
                        cycles: 1,
                        interval: 0.05,
                    }],
                    rate_over_time: 0.0,
                    duration: 0.55,
                    looping: false,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.20, 0.45],
                    speed_range: [2.4, 5.2],
                    gravity_mult: 1.0,
                    drag: 0.9,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.06,
                    size_over_life: Curve1D::fade_out(),
                    stretch_by_velocity: 0.03,
                    color_over_life: ColorGradient::two_tone(
                        [255, 224, 120, 220],
                        [255, 110, 32, 0],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::SoftGaussian,
                    shading: VfxShadingMode::VolumetricGlow,
                    emissive_intensity: 2.4,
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
                    base_size: 0.085,
                    size_over_life: Curve1D::bell(1.25),
                    stretch_by_velocity: 0.0,
                    color_over_life: ColorGradient::two_tone(
                        [220, 204, 180, 235],
                        [142, 134, 126, 0],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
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
                    base_size: 0.048,
                    size_over_life: Curve1D::linear(1.0, 0.72),
                    stretch_by_velocity: 0.04,
                    color_over_life: ColorGradient::two_tone(
                        [188, 132, 72, 255],
                        [116, 74, 42, 255],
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
                    base_size: 0.055,
                    size_over_life: Curve1D::fade_out(),
                    stretch_by_velocity: 0.03,
                    color_over_life: ColorGradient::two_tone(
                        [224, 248, 255, 255],
                        [74, 188, 248, 0],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::OpaqueUnlit,
                    emissive_intensity: 1.5,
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
                    base_size: 0.048,
                    size_over_life: Curve1D::bell(1.15),
                    stretch_by_velocity: 0.02,
                    color_over_life: ColorGradient {
                        stops: vec![
                            GradientStop::new(0.0, [255, 248, 160, 255]),
                            GradientStop::new(0.45, [255, 126, 28, 255]),
                            GradientStop::new(1.0, [170, 32, 16, 0]),
                        ],
                        ..Default::default()
                    },
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::OpaqueUnlit,
                    emissive_intensity: 2.8,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 245,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    /// Stylized BotW/HD-2D multi-layer blast explosion: hot flash core + rising flames + billowing dark soot smoke.
    pub fn preset_blast_fireball() -> Self {
        Self {
            name: "blast_fireball".into(),
            description: "Multi-layer stylized fireball explosion with bloom flash, fire tongues, and dark soot smoke".into(),
            layers: vec![
                VfxLayerDef {
                    name: "CoreFlash".into(),
                    shape: EmitterShape::Sphere {
                        radius: 0.35,
                        shell_only: false,
                    },
                    emission: EmissionDef {
                        bursts: vec![BurstDef {
                            time: 0.0,
                            count_min: 14,
                            count_max: 18,
                            cycles: 1,
                            interval: 0.05,
                        }],
                        rate_over_time: 0.0,
                        duration: 0.45,
                        looping: false,
                        space: SimulationSpace::World,
                    },
                    kinematics: KinematicsDef {
                        lifetime_range: [0.22, 0.42],
                        speed_range: [1.6, 4.2],
                        gravity_mult: -0.25,
                        drag: 2.6,
                        ..Default::default()
                    },
                    appearance: AppearanceDef {
                        base_size: 0.11,
                        size_over_life: Curve1D::bell(1.25),
                        stretch_by_velocity: 0.0,
                        color_over_life: ColorGradient {
                            stops: vec![
                                GradientStop::new(0.0, [255, 252, 210, 255]),
                                GradientStop::new(0.45, [255, 168, 38, 255]),
                                GradientStop::new(1.0, [225, 62, 18, 0]),
                            ],
                            ..Default::default()
                        },
                        alpha_over_life: Curve1D::fade_out(),
                        footprint: FootprintShape::HardDisc,
                        shading: VfxShadingMode::OpaqueUnlit,
                        emissive_intensity: 3.1,
                        palette_align: PaletteAlignMode::SceneQuantize,
                        outline_group_id: 245,
                    },
                    sub_emitters: Vec::new(),
                },
                VfxLayerDef {
                    name: "FirePlume".into(),
                    shape: EmitterShape::Sphere {
                        radius: 0.55,
                        shell_only: false,
                    },
                    emission: EmissionDef {
                        bursts: vec![BurstDef {
                            time: 0.02,
                            count_min: 20,
                            count_max: 26,
                            cycles: 1,
                            interval: 0.05,
                        }],
                        rate_over_time: 0.0,
                        duration: 0.95,
                        looping: false,
                        space: SimulationSpace::World,
                    },
                    kinematics: KinematicsDef {
                        lifetime_range: [0.45, 0.95],
                        speed_range: [2.2, 5.4],
                        gravity_mult: -0.55,
                        drag: 1.6,
                        curl_noise_strength: 1.6,
                        ..Default::default()
                    },
                    appearance: AppearanceDef {
                        base_size: 0.09,
                        size_over_life: Curve1D::bell(1.2),
                        stretch_by_velocity: 0.02,
                        color_over_life: ColorGradient {
                            stops: vec![
                                GradientStop::new(0.0, [255, 232, 110, 255]),
                                GradientStop::new(0.5, [255, 108, 22, 255]),
                                GradientStop::new(1.0, [140, 26, 18, 0]),
                            ],
                            ..Default::default()
                        },
                        alpha_over_life: Curve1D::fade_out(),
                        footprint: FootprintShape::HardDisc,
                        shading: VfxShadingMode::OpaqueUnlit,
                        emissive_intensity: 2.7,
                        palette_align: PaletteAlignMode::SceneQuantize,
                        outline_group_id: 245,
                    },
                    sub_emitters: Vec::new(),
                },
                VfxLayerDef {
                    name: "BlastSmoke".into(),
                    shape: EmitterShape::Sphere {
                        radius: 0.48,
                        shell_only: true,
                    },
                    emission: EmissionDef {
                        bursts: vec![BurstDef {
                            time: 0.06,
                            count_min: 18,
                            count_max: 24,
                            cycles: 1,
                            interval: 0.08,
                        }],
                        rate_over_time: 0.0,
                        duration: 1.5,
                        looping: false,
                        space: SimulationSpace::World,
                    },
                    kinematics: KinematicsDef {
                        lifetime_range: [0.85, 1.55],
                        speed_range: [1.4, 3.6],
                        gravity_mult: -0.35,
                        drag: 1.9,
                        curl_noise_strength: 1.2,
                        ..Default::default()
                    },
                    appearance: AppearanceDef {
                        base_size: 0.11,
                        size_over_life: Curve1D::bell(1.3),
                        stretch_by_velocity: 0.0,
                        color_over_life: ColorGradient::two_tone(
                            [68, 60, 62, 245],
                            [28, 26, 30, 0],
                        ),
                        alpha_over_life: Curve1D::fade_out(),
                        footprint: FootprintShape::HardDisc,
                        shading: VfxShadingMode::OpaqueLit,
                        emissive_intensity: 0.0,
                        palette_align: PaletteAlignMode::SceneQuantize,
                        outline_group_id: 246,
                    },
                    sub_emitters: Vec::new(),
                },
            ],
        }
    }

    /// 3D stylized rising flame tongues + dark smoke wisps for active chemistry fire cells.
    pub fn preset_chem_flame_plume() -> Self {
        Self {
            name: "chem_flame_plume".into(),
            description: "3D stylized rising flame tongues with dark smoke wisps for live burning chemistry zones".into(),
            layers: vec![
                VfxLayerDef {
                    name: "FlameTongues".into(),
                    shape: EmitterShape::Sphere {
                        radius: 0.30,
                        shell_only: false,
                    },
                    emission: EmissionDef {
                        bursts: vec![BurstDef {
                            time: 0.0,
                            count_min: 5,
                            count_max: 8,
                            cycles: 1,
                            interval: 0.1,
                        }],
                        rate_over_time: 0.0,
                        duration: 0.75,
                        looping: false,
                        space: SimulationSpace::World,
                    },
                    kinematics: KinematicsDef {
                        lifetime_range: [0.35, 0.72],
                        speed_range: [0.8, 2.0],
                        gravity_mult: -0.68,
                        drag: 1.1,
                        curl_noise_strength: 1.7,
                        ..Default::default()
                    },
                    appearance: AppearanceDef {
                        base_size: 0.072,
                        size_over_life: Curve1D::bell(1.18),
                        stretch_by_velocity: 0.02,
                        color_over_life: ColorGradient {
                            stops: vec![
                                GradientStop::new(0.0, [255, 246, 138, 255]),
                                GradientStop::new(0.45, [255, 118, 24, 255]),
                                GradientStop::new(1.0, [185, 34, 16, 0]),
                            ],
                            ..Default::default()
                        },
                        alpha_over_life: Curve1D::fade_out(),
                        footprint: FootprintShape::HardDisc,
                        shading: VfxShadingMode::OpaqueUnlit,
                        emissive_intensity: 2.75,
                        palette_align: PaletteAlignMode::SceneQuantize,
                        outline_group_id: 245,
                    },
                    sub_emitters: Vec::new(),
                },
                VfxLayerDef {
                    name: "SmokeWisps".into(),
                    shape: EmitterShape::Sphere {
                        radius: 0.28,
                        shell_only: false,
                    },
                    emission: EmissionDef {
                        bursts: vec![BurstDef {
                            time: 0.08,
                            count_min: 3,
                            count_max: 5,
                            cycles: 1,
                            interval: 0.1,
                        }],
                        rate_over_time: 0.0,
                        duration: 1.1,
                        looping: false,
                        space: SimulationSpace::World,
                    },
                    kinematics: KinematicsDef {
                        lifetime_range: [0.65, 1.25],
                        speed_range: [0.7, 1.7],
                        gravity_mult: -0.45,
                        drag: 1.2,
                        curl_noise_strength: 1.4,
                        ..Default::default()
                    },
                    appearance: AppearanceDef {
                        base_size: 0.082,
                        size_over_life: Curve1D::bell(1.22),
                        stretch_by_velocity: 0.0,
                        color_over_life: ColorGradient::two_tone(
                            [64, 58, 60, 225],
                            [30, 28, 32, 0],
                        ),
                        alpha_over_life: Curve1D::fade_out(),
                        footprint: FootprintShape::HardDisc,
                        shading: VfxShadingMode::OpaqueLit,
                        emissive_intensity: 0.0,
                        palette_align: PaletteAlignMode::SceneQuantize,
                        outline_group_id: 246,
                    },
                    sub_emitters: Vec::new(),
                },
            ],
        }
    }

    /// Billowing bright white stylized steam burst where Fire meets Water or Ice.
    pub fn preset_chem_steam_burst() -> Self {
        Self {
            name: "chem_steam_burst".into(),
            description: "Billowing stylized white steam clouds emitted when fire reacts with water or ice".into(),
            layers: vec![VfxLayerDef {
                name: "SteamClouds".into(),
                shape: EmitterShape::Sphere {
                    radius: 0.42,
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
                    rate_over_time: 0.0,
                    duration: 1.3,
                    looping: false,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.8, 1.45],
                    speed_range: [0.9, 2.3],
                    gravity_mult: -0.48,
                    drag: 1.5,
                    curl_noise_strength: 1.5,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.105,
                    size_over_life: Curve1D::bell(1.28),
                    stretch_by_velocity: 0.0,
                    color_over_life: ColorGradient::two_tone(
                        [244, 250, 255, 240],
                        [188, 208, 224, 0],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::OpaqueLit,
                    emissive_intensity: 0.0,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 248,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    /// Crystalline cyan-white frost shatter shards + cold vapor mist.
    pub fn preset_chem_frost_shatter() -> Self {
        Self {
            name: "chem_frost_shatter".into(),
            description: "Crystalline cyan-white ice shards and cold ground mist on freeze or ice shatter".into(),
            layers: vec![
                VfxLayerDef {
                    name: "IceShards".into(),
                    shape: EmitterShape::Cone {
                        angle_deg: 68.0,
                        radius: 0.35,
                    },
                    emission: EmissionDef {
                        bursts: vec![BurstDef {
                            time: 0.0,
                            count_min: 14,
                            count_max: 20,
                            cycles: 1,
                            interval: 0.08,
                        }],
                        rate_over_time: 0.0,
                        duration: 0.9,
                        looping: false,
                        space: SimulationSpace::World,
                    },
                    kinematics: KinematicsDef {
                        lifetime_range: [0.45, 0.85],
                        speed_range: [1.8, 4.6],
                        gravity_mult: 1.2,
                        drag: 0.55,
                        collide_world: true,
                        bounce: 0.42,
                        ..Default::default()
                    },
                    appearance: AppearanceDef {
                        base_size: 0.055,
                        size_over_life: Curve1D::linear(1.0, 0.5),
                        stretch_by_velocity: 0.04,
                        color_over_life: ColorGradient::two_tone(
                            [228, 252, 255, 255],
                            [96, 212, 255, 220],
                        ),
                        alpha_over_life: Curve1D::fade_out(),
                        footprint: FootprintShape::Diamond,
                        shading: VfxShadingMode::OpaqueUnlit,
                        emissive_intensity: 2.0,
                        palette_align: PaletteAlignMode::SceneQuantize,
                        outline_group_id: 249,
                    },
                    sub_emitters: Vec::new(),
                },
                VfxLayerDef {
                    name: "FrostMist".into(),
                    shape: EmitterShape::Sphere {
                        radius: 0.55,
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
                        duration: 1.2,
                        looping: false,
                        space: SimulationSpace::World,
                    },
                    kinematics: KinematicsDef {
                        lifetime_range: [0.7, 1.3],
                        speed_range: [0.5, 1.4],
                        gravity_mult: -0.08,
                        drag: 2.0,
                        curl_noise_strength: 0.9,
                        ..Default::default()
                    },
                    appearance: AppearanceDef {
                        base_size: 0.09,
                        size_over_life: Curve1D::bell(1.25),
                        stretch_by_velocity: 0.0,
                        color_over_life: ColorGradient::two_tone(
                            [212, 246, 255, 230],
                            [138, 216, 252, 0],
                        ),
                        alpha_over_life: Curve1D::fade_out(),
                        footprint: FootprintShape::HardDisc,
                        shading: VfxShadingMode::OpaqueLit,
                        emissive_intensity: 0.0,
                        palette_align: PaletteAlignMode::SceneQuantize,
                        outline_group_id: 249,
                    },
                    sub_emitters: Vec::new(),
                },
            ],
        }
    }

    /// High-voltage cyan-white electric burst sparks with intense bloom.
    pub fn preset_chem_electric_burst() -> Self {
        Self {
            name: "chem_electric_burst".into(),
            description: "High-voltage cyan-white electric spark bursts with intense HDR bloom".into(),
            layers: vec![VfxLayerDef {
                name: "ElectricSparks".into(),
                shape: EmitterShape::Sphere {
                    radius: 0.32,
                    shell_only: false,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 16,
                        count_max: 24,
                        cycles: 1,
                        interval: 0.05,
                    }],
                    rate_over_time: 0.0,
                    duration: 0.6,
                    looping: false,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.18, 0.45],
                    speed_range: [3.2, 7.5],
                    gravity_mult: 0.5,
                    drag: 1.4,
                    curl_noise_strength: 2.8,
                    collide_world: true,
                    bounce: 0.6,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.045,
                    size_over_life: Curve1D::fade_out(),
                    stretch_by_velocity: 0.06,
                    color_over_life: ColorGradient {
                        stops: vec![
                            GradientStop::new(0.0, [242, 254, 255, 255]),
                            GradientStop::new(0.5, [72, 228, 255, 255]),
                            GradientStop::new(1.0, [32, 128, 255, 0]),
                        ],
                        ..Default::default()
                    },
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::OpaqueUnlit,
                    emissive_intensity: 3.4,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 250,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    /// Stylized fluttering leaves carried by the unified 3D Wind Field.
    pub fn preset_wind_leaves() -> Self {
        Self {
            name: "wind_leaves".into(),
            description: "Fluttering stylized foliage leaves drifting through the 3D Wind Field".into(),
            layers: vec![VfxLayerDef {
                name: "DriftingLeaves".into(),
                shape: EmitterShape::Box {
                    half_extents: [3.2, 0.8, 3.2],
                },
                emission: EmissionDef {
                    bursts: Vec::new(),
                    rate_over_time: 18.0,
                    duration: 4.0,
                    looping: true,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [2.4, 4.2],
                    speed_range: [0.3, 0.9],
                    gravity_mult: 0.16,
                    drag: 0.85,
                    curl_noise_strength: 1.6,
                    collide_world: true,
                    bounce: 0.2,
                    friction: 0.55,
                    kill_on_hit: false,
                    wind_influence: 1.85,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.065,
                    size_over_life: Curve1D::constant(1.0),
                    stretch_by_velocity: 0.012,
                    color_over_life: ColorGradient {
                        stops: vec![
                            GradientStop::new(0.0, [99, 199, 77, 255]),
                            GradientStop::new(0.55, [228, 166, 62, 255]),
                            GradientStop::new(1.0, [215, 118, 67, 0]),
                        ],
                        ..Default::default()
                    },
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::Diamond,
                    shading: VfxShadingMode::OpaqueLit,
                    emissive_intensity: 0.0,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 251,
                },
                sub_emitters: Vec::new(),
            }],
        }
    }

    /// Atmospheric wind-swept dust & pollen motes for gusts and vortices.
    pub fn preset_wind_dust_motes() -> Self {
        Self {
            name: "wind_dust_motes".into(),
            description: "Luminous atmospheric dust motes swirling in wind gusts and vortices".into(),
            layers: vec![VfxLayerDef {
                name: "WindMotes".into(),
                shape: EmitterShape::Box {
                    half_extents: [4.0, 1.4, 4.0],
                },
                emission: EmissionDef {
                    bursts: Vec::new(),
                    rate_over_time: 24.0,
                    duration: 4.0,
                    looping: true,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [1.8, 3.4],
                    speed_range: [0.15, 0.55],
                    gravity_mult: 0.02,
                    drag: 0.65,
                    curl_noise_strength: 1.2,
                    collide_world: false,
                    wind_influence: 2.1,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.065,
                    size_over_life: Curve1D::fade_out(),
                    stretch_by_velocity: 0.14,
                    color_over_life: ColorGradient {
                        stops: vec![
                            GradientStop::new(0.0, [238, 248, 255, 220]),
                            GradientStop::new(0.65, [186, 228, 255, 180]),
                            GradientStop::new(1.0, [140, 200, 245, 0]),
                        ],
                        ..Default::default()
                    },
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::SoftGaussian,
                    shading: VfxShadingMode::VolumetricGlow,
                    emissive_intensity: 0.85,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 252,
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
            Self::preset_blast_fireball(),
            Self::preset_chem_flame_plume(),
            Self::preset_chem_steam_burst(),
            Self::preset_chem_frost_shatter(),
            Self::preset_chem_electric_burst(),
            Self::preset_wind_leaves(),
            Self::preset_wind_dust_motes(),
        ]
    }
}
