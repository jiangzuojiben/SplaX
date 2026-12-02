use crate::climate::ClimateField;
use engine_core::render_settings::FootprintShape;
use engine_terrain::biome::{BiomeLayer, TrailReaction};
use engine_terrain::grid::{HeightfieldGrid, sanitize_f32};
use engine_terrain::scatter::{ScatterKind, ScatterRule};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Canonical 10-biome Whittaker ecological classification indexed `0..10`.
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum WhittakerBiomeKind {
    AlpineSnow = 0,
    BorealTaiga = 1,
    #[default]
    TemperateMeadow = 2,
    LushForest = 3,
    WetlandMarsh = 4,
    AridSteppe = 5,
    DesertDunes = 6,
    RockyCliff = 7,
    RiverCanyon = 8,
    ShoreSand = 9,
}

impl WhittakerBiomeKind {
    pub const ALL: [WhittakerBiomeKind; 10] = [
        WhittakerBiomeKind::AlpineSnow,
        WhittakerBiomeKind::BorealTaiga,
        WhittakerBiomeKind::TemperateMeadow,
        WhittakerBiomeKind::LushForest,
        WhittakerBiomeKind::WetlandMarsh,
        WhittakerBiomeKind::AridSteppe,
        WhittakerBiomeKind::DesertDunes,
        WhittakerBiomeKind::RockyCliff,
        WhittakerBiomeKind::RiverCanyon,
        WhittakerBiomeKind::ShoreSand,
    ];

    #[inline]
    pub const fn index(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_index(idx: u8) -> Self {
        match idx {
            0 => WhittakerBiomeKind::AlpineSnow,
            1 => WhittakerBiomeKind::BorealTaiga,
            2 => WhittakerBiomeKind::TemperateMeadow,
            3 => WhittakerBiomeKind::LushForest,
            4 => WhittakerBiomeKind::WetlandMarsh,
            5 => WhittakerBiomeKind::AridSteppe,
            6 => WhittakerBiomeKind::DesertDunes,
            7 => WhittakerBiomeKind::RockyCliff,
            8 => WhittakerBiomeKind::RiverCanyon,
            _ => WhittakerBiomeKind::ShoreSand,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            WhittakerBiomeKind::AlpineSnow => "AlpineSnow",
            WhittakerBiomeKind::BorealTaiga => "BorealTaiga",
            WhittakerBiomeKind::TemperateMeadow => "TemperateMeadow",
            WhittakerBiomeKind::LushForest => "LushForest",
            WhittakerBiomeKind::WetlandMarsh => "WetlandMarsh",
            WhittakerBiomeKind::AridSteppe => "AridSteppe",
            WhittakerBiomeKind::DesertDunes => "DesertDunes",
            WhittakerBiomeKind::RockyCliff => "RockyCliff",
            WhittakerBiomeKind::RiverCanyon => "RiverCanyon",
            WhittakerBiomeKind::ShoreSand => "ShoreSand",
        }
    }
}

/// Complete rendering + physical + ecological/chemistry specification for one Whittaker biome.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WhittakerBiomeSpec {
    pub kind: WhittakerBiomeKind,
    pub biome_layer: BiomeLayer,
    /// Secondary Pixel-GS accent color for foliage / rock / contour variation.
    pub color_alt: [u8; 3],
    /// Initial biomass fuel load in `[0.0, 1.0]` for the Chemistry engine.
    pub initial_fuel: f32,
    /// Baseline ecological soil moisture in `[0.0, 1.0]`.
    pub initial_moisture: f32,
    /// Characteristic ambient temperature in Celsius.
    pub ambient_temp_c: f32,
    /// Relative ignition/flammability factor in `[0.0, 1.0]`.
    pub flammability: f32,
    /// Multiplier applied to foliage/prop scatter density on this biome.
    pub scatter_density_mult: f32,
}

/// Canonical 10-biome Pixel-GS Endesga-32-inspired Whittaker palette.
/// Index order matches `WhittakerBiomeKind::index()` (`0..10`).
pub fn default_whittaker_palette() -> Vec<WhittakerBiomeSpec> {
    vec![
        // 0: AlpineSnow
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::AlpineSnow,
            biome_layer: BiomeLayer {
                name: "SnowPeak".into(),
                color: [232, 242, 252],
                ramp_id: 1,
                footprint: FootprintShape::HardDisc,
                roughness: 0.70,
                friction: 0.34,
                color_noise: 0.04,
                min_height: 1.4,
                max_height: 100.0,
                max_slope_deg: 46.0,
                trail_reaction: TrailReaction::Footprint,
            },
            color_alt: [192, 214, 236],
            initial_fuel: 0.04,
            initial_moisture: 0.72,
            ambient_temp_c: -8.0,
            flammability: 0.05,
            scatter_density_mult: 0.15,
        },
        // 1: BorealTaiga
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::BorealTaiga,
            biome_layer: BiomeLayer {
                name: "BorealTaiga".into(),
                color: [44, 108, 76],
                ramp_id: 1,
                footprint: FootprintShape::HardDisc,
                roughness: 0.86,
                friction: 0.62,
                color_noise: 0.08,
                min_height: 0.2,
                max_height: 4.0,
                max_slope_deg: 38.0,
                trail_reaction: TrailReaction::PressGrass,
            },
            color_alt: [30, 78, 58],
            initial_fuel: 0.78,
            initial_moisture: 0.42,
            ambient_temp_c: 5.0,
            flammability: 0.72,
            scatter_density_mult: 1.15,
        },
        // 2: TemperateMeadow
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::TemperateMeadow,
            biome_layer: BiomeLayer {
                name: "TemperateMeadow".into(),
                color: [76, 178, 86],
                ramp_id: 1,
                footprint: FootprintShape::HardDisc,
                roughness: 0.84,
                friction: 0.60,
                color_noise: 0.08,
                min_height: -1.0,
                max_height: 3.0,
                max_slope_deg: 36.0,
                trail_reaction: TrailReaction::PressGrass,
            },
            color_alt: [114, 208, 92],
            initial_fuel: 0.65,
            initial_moisture: 0.36,
            ambient_temp_c: 18.0,
            flammability: 0.78,
            scatter_density_mult: 1.0,
        },
        // 3: LushForest
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::LushForest,
            biome_layer: BiomeLayer {
                name: "LushForest".into(),
                color: [38, 138, 72],
                ramp_id: 1,
                footprint: FootprintShape::HardDisc,
                roughness: 0.86,
                friction: 0.64,
                color_noise: 0.09,
                min_height: -1.0,
                max_height: 3.0,
                max_slope_deg: 36.0,
                trail_reaction: TrailReaction::PressGrass,
            },
            color_alt: [62, 168, 84],
            initial_fuel: 0.88,
            initial_moisture: 0.56,
            ambient_temp_c: 19.0,
            flammability: 0.65,
            scatter_density_mult: 1.45,
        },
        // 4: WetlandMarsh
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::WetlandMarsh,
            biome_layer: BiomeLayer {
                name: "WetlandMarsh".into(),
                color: [64, 126, 98],
                ramp_id: 3,
                footprint: FootprintShape::Chip,
                roughness: 0.68,
                friction: 0.48,
                color_noise: 0.08,
                min_height: -1.0,
                max_height: 1.5,
                max_slope_deg: 28.0,
                trail_reaction: TrailReaction::Footprint,
            },
            color_alt: [48, 96, 86],
            initial_fuel: 0.35,
            initial_moisture: 0.86,
            ambient_temp_c: 16.0,
            flammability: 0.18,
            scatter_density_mult: 0.90,
        },
        // 5: AridSteppe
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::AridSteppe,
            biome_layer: BiomeLayer {
                name: "AridSteppe".into(),
                color: [186, 152, 82],
                ramp_id: 4,
                footprint: FootprintShape::Chip,
                roughness: 0.90,
                friction: 0.68,
                color_noise: 0.09,
                min_height: -2.0,
                max_height: 4.0,
                max_slope_deg: 38.0,
                trail_reaction: TrailReaction::Footprint,
            },
            color_alt: [158, 122, 66],
            initial_fuel: 0.72,
            initial_moisture: 0.14,
            ambient_temp_c: 28.0,
            flammability: 0.94,
            scatter_density_mult: 0.55,
        },
        // 6: DesertDunes
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::DesertDunes,
            biome_layer: BiomeLayer {
                name: "DesertDunes".into(),
                color: [234, 192, 108],
                ramp_id: 6,
                footprint: FootprintShape::Chip,
                roughness: 0.82,
                friction: 0.56,
                color_noise: 0.08,
                min_height: -2.0,
                max_height: 4.0,
                max_slope_deg: 32.0,
                trail_reaction: TrailReaction::Footprint,
            },
            color_alt: [212, 162, 86],
            initial_fuel: 0.05,
            initial_moisture: 0.05,
            ambient_temp_c: 36.0,
            flammability: 0.12,
            scatter_density_mult: 0.12,
        },
        // 7: RockyCliff (named "RockCliff" so `engine-terrain` cliff-fill baker detects it natively!)
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::RockyCliff,
            biome_layer: BiomeLayer {
                name: "RockCliff".into(),
                color: [108, 118, 138],
                ramp_id: 2,
                footprint: FootprintShape::Square,
                roughness: 0.90,
                friction: 0.74,
                color_noise: 0.07,
                min_height: -100.0,
                max_height: 100.0,
                max_slope_deg: 90.0,
                trail_reaction: TrailReaction::None,
            },
            color_alt: [82, 92, 112],
            initial_fuel: 0.02,
            initial_moisture: 0.18,
            ambient_temp_c: 12.0,
            flammability: 0.02,
            scatter_density_mult: 0.20,
        },
        // 8: RiverCanyon
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::RiverCanyon,
            biome_layer: BiomeLayer {
                name: "RiverBed".into(),
                color: [54, 102, 132],
                ramp_id: 3,
                footprint: FootprintShape::Chip,
                roughness: 0.55,
                friction: 0.40,
                color_noise: 0.06,
                min_height: -100.0,
                max_height: -0.05,
                max_slope_deg: 90.0,
                trail_reaction: TrailReaction::WaterRipple,
            },
            color_alt: [42, 78, 108],
            initial_fuel: 0.0,
            initial_moisture: 1.0,
            ambient_temp_c: 13.0,
            flammability: 0.0,
            scatter_density_mult: 0.10,
        },
        // 9: ShoreSand
        WhittakerBiomeSpec {
            kind: WhittakerBiomeKind::ShoreSand,
            biome_layer: BiomeLayer {
                name: "SandShore".into(),
                color: [236, 206, 132],
                ramp_id: 6,
                footprint: FootprintShape::Chip,
                roughness: 0.80,
                friction: 0.58,
                color_noise: 0.09,
                min_height: -0.3,
                max_height: 0.25,
                max_slope_deg: 28.0,
                trail_reaction: TrailReaction::Footprint,
            },
            color_alt: [214, 182, 110],
            initial_fuel: 0.12,
            initial_moisture: 0.62,
            ambient_temp_c: 20.0,
            flammability: 0.15,
            scatter_density_mult: 0.45,
        },
    ]
}

/// Classify a single terrain point into one of the 10 Whittaker biomes (`0..10`).
/// Completely NaN/Inf safe.
pub fn classify_whittaker_biome(
    temp01: f32,
    moisture01: f32,
    height: f32,
    slope_deg: f32,
    water_level: Option<f32>,
    has_river_flow: bool,
) -> u8 {
    let t = sanitize_f32(temp01, 0.5).clamp(0.0, 1.0);
    let m = sanitize_f32(moisture01, 0.5).clamp(0.0, 1.0);
    let h = sanitize_f32(height, 0.0);
    let slope = sanitize_f32(slope_deg, 0.0).clamp(0.0, 90.0);
    let wl = water_level.filter(|w| w.is_finite());

    // 1. Active river channel or submerged lakebed
    if has_river_flow || wl.is_some_and(|w| h < w - 0.04) {
        return WhittakerBiomeKind::RiverCanyon.index();
    }

    // 2. Steep cliff faces
    if slope > 38.0 {
        if t < 0.22 && slope <= 46.0 {
            return WhittakerBiomeKind::AlpineSnow.index();
        }
        return WhittakerBiomeKind::RockyCliff.index();
    }

    // 3. Shoreline band just above water_level
    if wl.is_some_and(|w| h <= w + 0.18) && slope <= 28.0 {
        if m >= 0.78 && t >= 0.30 {
            return WhittakerBiomeKind::WetlandMarsh.index();
        }
        return WhittakerBiomeKind::ShoreSand.index();
    }

    // 4. Whittaker Temperature x Moisture Matrix
    let kind = if t < 0.24 {
        WhittakerBiomeKind::AlpineSnow
    } else if t < 0.42 {
        if m >= 0.35 {
            WhittakerBiomeKind::BorealTaiga
        } else {
            WhittakerBiomeKind::AridSteppe
        }
    } else if t < 0.72 {
        if m >= 0.78 {
            WhittakerBiomeKind::WetlandMarsh
        } else if m >= 0.52 {
            WhittakerBiomeKind::LushForest
        } else if m >= 0.28 {
            WhittakerBiomeKind::TemperateMeadow
        } else {
            WhittakerBiomeKind::AridSteppe
        }
    } else if m >= 0.75 {
        WhittakerBiomeKind::WetlandMarsh
    } else if m >= 0.48 {
        WhittakerBiomeKind::LushForest
    } else if m >= 0.24 {
        WhittakerBiomeKind::AridSteppe
    } else {
        WhittakerBiomeKind::DesertDunes
    };

    kind.index()
}

/// Classify every vertex of `grid` using the 10-biome Whittaker matrix and update `grid.biomes` & `grid.moisture`.
/// Returns a copy of the resulting biome ID buffer.
pub fn apply_whittaker_biomes(grid: &mut HeightfieldGrid, climate: &ClimateField) -> Vec<u8> {
    let wl = grid.water_level.filter(|w| w.is_finite());
    for iz in 0..grid.grid_z {
        for ix in 0..grid.grid_x {
            let (lx, lz) = grid.vertex_local_xz(ix, iz);
            let idx = grid.idx(ix, iz);
            let h = grid.height_at_vertex(ix, iz);
            let slope = grid.sample_slope_deg(lx, lz);
            let (t01, m01) = climate.sample(lx, lz);
            let f = grid.flow[idx];
            let has_river =
                f[0].is_finite() && f[1].is_finite() && (f[0] * f[0] + f[1] * f[1]) > 1e-4;
            let b = classify_whittaker_biome(t01, m01, h, slope, wl, has_river);
            grid.biomes[idx] = b;
            grid.moisture[idx] = (m01 * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    grid.biomes.clone()
}

/// Generate Pixel-GS `ScatterRule`s tailored to the 10 Whittaker biome IDs.
pub fn whittaker_scatter_rules(palette: &[WhittakerBiomeSpec]) -> Vec<ScatterRule> {
    let mult = |kind: WhittakerBiomeKind| -> f32 {
        palette
            .get(kind.index() as usize)
            .map(|s| sanitize_f32(s.scatter_density_mult, 1.0).clamp(0.0, 3.0))
            .unwrap_or(1.0)
    };
    let alt = |kind: WhittakerBiomeKind, fallback: [u8; 3]| -> [u8; 3] {
        palette
            .get(kind.index() as usize)
            .map(|s| s.color_alt)
            .unwrap_or(fallback)
    };

    vec![
        ScatterRule {
            name: "BorealPines".into(),
            kind: ScatterKind::PineTree,
            biome_id: WhittakerBiomeKind::BorealTaiga.index(),
            density: (0.055 * mult(WhittakerBiomeKind::BorealTaiga)).clamp(0.0, 0.9),
            max_slope_deg: 26.0,
            scale: 1.05,
            color: alt(WhittakerBiomeKind::BorealTaiga, [30, 78, 58]),
            ramp_id: 1,
            min_above_water: 0.20,
            max_above_water: None,
        },
        ScatterRule {
            name: "MeadowGrass".into(),
            kind: ScatterKind::GrassTuft,
            biome_id: WhittakerBiomeKind::TemperateMeadow.index(),
            density: (0.28 * mult(WhittakerBiomeKind::TemperateMeadow)).clamp(0.0, 0.9),
            max_slope_deg: 28.0,
            scale: 1.0,
            color: alt(WhittakerBiomeKind::TemperateMeadow, [114, 208, 92]),
            ramp_id: 1,
            min_above_water: 0.08,
            max_above_water: None,
        },
        ScatterRule {
            name: "ForestCanopy".into(),
            kind: ScatterKind::PineTree,
            biome_id: WhittakerBiomeKind::LushForest.index(),
            density: (0.065 * mult(WhittakerBiomeKind::LushForest)).clamp(0.0, 0.9),
            max_slope_deg: 26.0,
            scale: 1.15,
            color: [34, 118, 66],
            ramp_id: 1,
            min_above_water: 0.18,
            max_above_water: None,
        },
        ScatterRule {
            name: "ForestBushes".into(),
            kind: ScatterKind::Bush,
            biome_id: WhittakerBiomeKind::LushForest.index(),
            density: (0.14 * mult(WhittakerBiomeKind::LushForest)).clamp(0.0, 0.9),
            max_slope_deg: 28.0,
            scale: 0.95,
            color: alt(WhittakerBiomeKind::LushForest, [62, 168, 84]),
            ramp_id: 1,
            min_above_water: 0.10,
            max_above_water: None,
        },
        ScatterRule {
            name: "MarshReeds".into(),
            kind: ScatterKind::Reed,
            biome_id: WhittakerBiomeKind::WetlandMarsh.index(),
            density: (0.26 * mult(WhittakerBiomeKind::WetlandMarsh)).clamp(0.0, 0.9),
            max_slope_deg: 20.0,
            scale: 1.05,
            color: [98, 164, 92],
            ramp_id: 1,
            min_above_water: -0.04,
            max_above_water: Some(0.65),
        },
        ScatterRule {
            name: "SteppeDryGrass".into(),
            kind: ScatterKind::GrassTuft,
            biome_id: WhittakerBiomeKind::AridSteppe.index(),
            density: (0.18 * mult(WhittakerBiomeKind::AridSteppe)).clamp(0.0, 0.9),
            max_slope_deg: 28.0,
            scale: 0.85,
            color: alt(WhittakerBiomeKind::AridSteppe, [198, 164, 88]),
            ramp_id: 4,
            min_above_water: 0.08,
            max_above_water: None,
        },
        ScatterRule {
            name: "CliffTalusPebbles".into(),
            kind: ScatterKind::Pebble,
            biome_id: WhittakerBiomeKind::RockyCliff.index(),
            density: (0.12 * mult(WhittakerBiomeKind::RockyCliff)).clamp(0.0, 0.9),
            max_slope_deg: 42.0,
            scale: 0.95,
            color: alt(WhittakerBiomeKind::RockyCliff, [82, 92, 112]),
            ramp_id: 2,
            min_above_water: 0.05,
            max_above_water: None,
        },
        ScatterRule {
            name: "ShoreReeds".into(),
            kind: ScatterKind::Reed,
            biome_id: WhittakerBiomeKind::ShoreSand.index(),
            density: (0.18 * mult(WhittakerBiomeKind::ShoreSand)).clamp(0.0, 0.9),
            max_slope_deg: 22.0,
            scale: 0.95,
            color: [118, 184, 88],
            ramp_id: 1,
            min_above_water: -0.05,
            max_above_water: Some(0.25),
        },
    ]
}
