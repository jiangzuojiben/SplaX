use engine_core::render_settings::FootprintShape;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Surface interaction reaction when an entity or MPM particle contacts a terrain biome cell
/// (aligned with Ink Studio `K.terrainTrails` print / press / ripple channels).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrailReaction {
    #[default]
    None,
    /// Darkens and slightly indents surface splats (mud, snow, wet sand footprints).
    Footprint,
    /// Pushes nearby grass/foliage splats radially outward along contact vector.
    PressGrass,
    /// Generates expanding concentric height/highlight rings on water surfaces.
    WaterRipple,
}

/// Per-biome pixel-art & physical surface definition indexed by cell byte material ID (`0..255`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BiomeLayer {
    pub name: String,
    pub color: [u8; 3],
    #[serde(default)]
    pub ramp_id: u8,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default = "default_friction")]
    pub friction: f32,
    #[serde(default = "default_color_noise")]
    pub color_noise: f32,
    /// Optional elevation window `[min_height, max_height]` used during auto-classification.
    #[serde(default = "default_min_h")]
    pub min_height: f32,
    #[serde(default = "default_max_h")]
    pub max_height: f32,
    /// Maximum slope angle (degrees) for auto-classification; steep cliffs fall back to Rock/Cliff.
    #[serde(default = "default_max_slope")]
    pub max_slope_deg: f32,
    #[serde(default)]
    pub trail_reaction: TrailReaction,
}

fn default_roughness() -> f32 {
    0.82
}
fn default_friction() -> f32 {
    0.55
}
fn default_color_noise() -> f32 {
    0.07
}
fn default_min_h() -> f32 {
    -100.0
}
fn default_max_h() -> f32 {
    100.0
}
fn default_max_slope() -> f32 {
    90.0
}

impl BiomeLayer {
    /// Canonical lowercase physical surface material tag for Contact Response Matrix & Wwise switches.
    pub fn effective_surface_material(&self) -> &'static str {
        let lower = self.name.to_ascii_lowercase();
        if lower.contains("water") || lower.contains("river") {
            "water"
        } else if lower.contains("snow") || lower.contains("glacier") || lower.contains("ice") {
            "snow"
        } else if lower.contains("sand") || lower.contains("desert") || lower.contains("beach") {
            "sand"
        } else if lower.contains("rock")
            || lower.contains("cliff")
            || lower.contains("stone")
            || lower.contains("canyon")
        {
            "stone"
        } else if lower.contains("dirt") || lower.contains("mud") || lower.contains("swamp") {
            "dirt"
        } else {
            "grass"
        }
    }
}

impl Default for BiomeLayer {
    fn default() -> Self {
        Self {
            name: "Grass".to_string(),
            color: [62, 168, 86],
            ramp_id: 1,
            footprint: FootprintShape::HardDisc,
            roughness: 0.85,
            friction: 0.60,
            color_noise: 0.08,
            min_height: -100.0,
            max_height: 100.0,
            max_slope_deg: 36.0,
            trail_reaction: TrailReaction::PressGrass,
        }
    }
}

/// Canonical 6-biome Endesga-32 inspired palette matching CodeClaw's pixel-art look:
/// `0 = Grass`, `1 = DirtPath`, `2 = RockCliff`, `3 = SandShore`, `4 = SnowPeak`, `5 = RiverBed`.
pub fn default_biomes() -> Vec<BiomeLayer> {
    vec![
        BiomeLayer {
            name: "Grass".into(),
            color: [62, 168, 86],
            ramp_id: 1,
            footprint: FootprintShape::HardDisc,
            roughness: 0.85,
            friction: 0.62,
            color_noise: 0.08,
            min_height: 0.05,
            max_height: 2.2,
            max_slope_deg: 34.0,
            trail_reaction: TrailReaction::PressGrass,
        },
        BiomeLayer {
            name: "DirtPath".into(),
            color: [164, 114, 78],
            ramp_id: 4,
            footprint: FootprintShape::Square,
            roughness: 0.90,
            friction: 0.68,
            color_noise: 0.09,
            min_height: -10.0,
            max_height: 10.0,
            max_slope_deg: 40.0,
            trail_reaction: TrailReaction::Footprint,
        },
        BiomeLayer {
            name: "RockCliff".into(),
            color: [104, 116, 138],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            roughness: 0.88,
            friction: 0.72,
            color_noise: 0.07,
            min_height: -100.0,
            max_height: 100.0,
            max_slope_deg: 90.0,
            trail_reaction: TrailReaction::None,
        },
        BiomeLayer {
            name: "SandShore".into(),
            color: [236, 196, 116],
            ramp_id: 6,
            footprint: FootprintShape::Chip,
            roughness: 0.80,
            friction: 0.58,
            color_noise: 0.09,
            min_height: -0.25,
            max_height: 0.22,
            max_slope_deg: 28.0,
            trail_reaction: TrailReaction::Footprint,
        },
        BiomeLayer {
            name: "SnowPeak".into(),
            color: [228, 240, 250],
            ramp_id: 1,
            footprint: FootprintShape::HardDisc,
            roughness: 0.72,
            friction: 0.35,
            color_noise: 0.04,
            min_height: 1.75,
            max_height: 100.0,
            max_slope_deg: 44.0,
            trail_reaction: TrailReaction::Footprint,
        },
        BiomeLayer {
            name: "RiverBed".into(),
            color: [56, 98, 126],
            ramp_id: 3,
            footprint: FootprintShape::Chip,
            roughness: 0.55,
            friction: 0.40,
            color_noise: 0.06,
            min_height: -100.0,
            max_height: -0.08,
            max_slope_deg: 90.0,
            trail_reaction: TrailReaction::WaterRipple,
        },
    ]
}
