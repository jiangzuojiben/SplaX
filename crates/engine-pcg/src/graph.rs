use crate::climate::ClimateConfig;
use crate::whittaker::WhittakerBiomeKind;
use engine_terrain::grid::{
    MAX_CELL_SIZE, MAX_CHUNK_SIZE, MAX_GRID_DIM, MIN_CELL_SIZE, MIN_CHUNK_SIZE, MIN_GRID_DIM,
    sanitize_f32,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Multi-zone world coordinate addressing (inspired by Ink Studio `headless-worlds`).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
pub struct ZoneCoord {
    pub qx: i32,
    pub qz: i32,
}

/// Archetype of procedural landmark / interactive prop emitted by the PCG Grammar compiler.
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum PcgLandmarkKind {
    #[default]
    DestructibleWatchtower,
    DestructibleWoodenBridge,
    DestructibleStoneWall,
    DestructibleArchGate,
    ExplosiveOilBarrel,
    CampfireBrazier,
    BoulderCluster,
    AncientPillar,
}

/// Declarative rule governing deterministic placement of a landmark archetype.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct GrammarRule {
    pub name: String,
    #[serde(with = "landmark_kind_str")]
    #[schemars(with = "PcgLandmarkKind")]
    pub kind: PcgLandmarkKind,
    pub count: u32,
    pub min_spacing: f32,
    /// Allowed biomes for placement (empty = any non-river dry biome).
    #[serde(with = "biome_list_str")]
    #[schemars(with = "Vec<WhittakerBiomeKind>")]
    pub allowed_biomes: Vec<WhittakerBiomeKind>,
    pub max_slope_deg: f32,
    /// When `true`, places along/across traced watershed rivers (e.g. bridges or riverbank props).
    pub near_river: bool,
    /// Minimum height clearance above `water_level` (ignored when `water_level` is `None`).
    pub min_water_clearance: f32,
    /// Uniform scale range `[min_scale, max_scale]`.
    pub scale_range: [f32; 2],
}

/// String-encoded serde helper so `PcgLandmarkKind` roundtrips cleanly inside internally-tagged
/// `#[serde(tag = "type")]` enums across both JSON and RON 0.8.
mod landmark_kind_str {
    use super::PcgLandmarkKind;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &PcgLandmarkKind, s: S) -> Result<S::Ok, S::Error> {
        let name = match v {
            PcgLandmarkKind::DestructibleWatchtower => "destructible_watchtower",
            PcgLandmarkKind::DestructibleWoodenBridge => "destructible_wooden_bridge",
            PcgLandmarkKind::DestructibleStoneWall => "destructible_stone_wall",
            PcgLandmarkKind::DestructibleArchGate => "destructible_arch_gate",
            PcgLandmarkKind::ExplosiveOilBarrel => "explosive_oil_barrel",
            PcgLandmarkKind::CampfireBrazier => "campfire_brazier",
            PcgLandmarkKind::BoulderCluster => "boulder_cluster",
            PcgLandmarkKind::AncientPillar => "ancient_pillar",
        };
        s.serialize_str(name)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<PcgLandmarkKind, D::Error> {
        let raw = String::deserialize(d)?;
        match raw.as_str() {
            "destructible_watchtower" => Ok(PcgLandmarkKind::DestructibleWatchtower),
            "destructible_wooden_bridge" => Ok(PcgLandmarkKind::DestructibleWoodenBridge),
            "destructible_stone_wall" => Ok(PcgLandmarkKind::DestructibleStoneWall),
            "destructible_arch_gate" => Ok(PcgLandmarkKind::DestructibleArchGate),
            "explosive_oil_barrel" => Ok(PcgLandmarkKind::ExplosiveOilBarrel),
            "campfire_brazier" => Ok(PcgLandmarkKind::CampfireBrazier),
            "boulder_cluster" => Ok(PcgLandmarkKind::BoulderCluster),
            "ancient_pillar" => Ok(PcgLandmarkKind::AncientPillar),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &[
                    "destructible_watchtower",
                    "destructible_wooden_bridge",
                    "destructible_stone_wall",
                    "destructible_arch_gate",
                    "explosive_oil_barrel",
                    "campfire_brazier",
                    "boulder_cluster",
                    "ancient_pillar",
                ],
            )),
        }
    }
}

/// String-encoded serde helper for `Vec<WhittakerBiomeKind>` inside internally-tagged `PcgNode`
/// so both JSON and RON 0.8 roundtrip cleanly without unit-identifier loss.
mod biome_list_str {
    use super::WhittakerBiomeKind;
    use serde::{Deserialize, Deserializer, Serializer, ser::SerializeSeq};

    fn to_snake(b: WhittakerBiomeKind) -> &'static str {
        match b {
            WhittakerBiomeKind::AlpineSnow => "alpine_snow",
            WhittakerBiomeKind::BorealTaiga => "boreal_taiga",
            WhittakerBiomeKind::TemperateMeadow => "temperate_meadow",
            WhittakerBiomeKind::LushForest => "lush_forest",
            WhittakerBiomeKind::WetlandMarsh => "wetland_marsh",
            WhittakerBiomeKind::AridSteppe => "arid_steppe",
            WhittakerBiomeKind::DesertDunes => "desert_dunes",
            WhittakerBiomeKind::RockyCliff => "rocky_cliff",
            WhittakerBiomeKind::RiverCanyon => "river_canyon",
            WhittakerBiomeKind::ShoreSand => "shore_sand",
        }
    }

    pub fn serialize<S: Serializer>(v: &[WhittakerBiomeKind], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(v.len()))?;
        for &b in v {
            seq.serialize_element(to_snake(b))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<WhittakerBiomeKind>, D::Error> {
        let raw = Vec::<String>::deserialize(d)?;
        let mut out = Vec::with_capacity(raw.len());
        for s in raw {
            let b = match s.as_str() {
                "alpine_snow" => WhittakerBiomeKind::AlpineSnow,
                "boreal_taiga" => WhittakerBiomeKind::BorealTaiga,
                "temperate_meadow" => WhittakerBiomeKind::TemperateMeadow,
                "lush_forest" => WhittakerBiomeKind::LushForest,
                "wetland_marsh" => WhittakerBiomeKind::WetlandMarsh,
                "arid_steppe" => WhittakerBiomeKind::AridSteppe,
                "desert_dunes" => WhittakerBiomeKind::DesertDunes,
                "rocky_cliff" => WhittakerBiomeKind::RockyCliff,
                "river_canyon" => WhittakerBiomeKind::RiverCanyon,
                "shore_sand" => WhittakerBiomeKind::ShoreSand,
                other => {
                    return Err(serde::de::Error::unknown_variant(
                        other,
                        &[
                            "alpine_snow",
                            "boreal_taiga",
                            "temperate_meadow",
                            "lush_forest",
                            "wetland_marsh",
                            "arid_steppe",
                            "desert_dunes",
                            "rocky_cliff",
                            "river_canyon",
                            "shore_sand",
                        ],
                    ));
                }
            };
            out.push(b);
        }
        Ok(out)
    }
}

impl Default for GrammarRule {
    fn default() -> Self {
        Self {
            name: "Landmark".into(),
            kind: PcgLandmarkKind::BoulderCluster,
            count: 3,
            min_spacing: 1.5,
            allowed_biomes: Vec::new(),
            max_slope_deg: 28.0,
            near_river: false,
            min_water_clearance: 0.12,
            scale_range: [0.9, 1.15],
        }
    }
}

impl GrammarRule {
    /// Sanitize all numeric fields against NaN/Inf/degenerate ranges.
    pub fn sanitized(&self) -> Self {
        let s0 = sanitize_f32(self.scale_range[0], 1.0).clamp(0.2, 5.0);
        let s1 = sanitize_f32(self.scale_range[1], s0).clamp(0.2, 5.0);
        let (lo, hi) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
        Self {
            name: if self.name.trim().is_empty() {
                format!("{:?}", self.kind)
            } else {
                self.name.clone()
            },
            kind: self.kind,
            count: self.count.min(256),
            min_spacing: sanitize_f32(self.min_spacing, 1.5).clamp(0.1, 64.0),
            allowed_biomes: self.allowed_biomes.clone(),
            max_slope_deg: sanitize_f32(self.max_slope_deg, 28.0).clamp(1.0, 90.0),
            near_river: self.near_river,
            min_water_clearance: sanitize_f32(self.min_water_clearance, 0.1).clamp(-8.0, 32.0),
            scale_range: [lo, hi],
        }
    }
}

/// Declarative Unreal-PCG-inspired pipeline node evaluated deterministically in sequence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PcgNode {
    BaseRelief {
        amplitude: f32,
        frequency: f32,
        octaves: u32,
        ridge_weight: f32,
        terrace_steps: Option<u32>,
        island_falloff: f32,
    },
    Erosion {
        iterations: u32,
        thermal_talus: f32,
        hydraulic_strength: f32,
    },
    WatershedRiver {
        source_count: u32,
        min_length: u32,
        width: f32,
        falloff: f32,
        depth: f32,
        flow_speed: f32,
    },
    RoadSpline {
        name: String,
        waypoints_xz: Vec<[f32; 2]>,
        width: f32,
        depth: f32,
    },
    ClimateAndBiomes {
        climate: ClimateConfig,
        water_level: Option<f32>,
    },
    LandmarkGrammar {
        rules: Vec<GrammarRule>,
    },
}

impl PcgNode {
    /// Return a sanitized copy of this PCG node with finite, bounded parameters.
    pub fn sanitized(&self) -> Self {
        match self {
            PcgNode::BaseRelief {
                amplitude,
                frequency,
                octaves,
                ridge_weight,
                terrace_steps,
                island_falloff,
            } => PcgNode::BaseRelief {
                amplitude: sanitize_f32(*amplitude, 1.8).clamp(0.0, 24.0),
                frequency: sanitize_f32(*frequency, 0.16).clamp(0.005, 8.0),
                octaves: (*octaves).clamp(1, 8),
                ridge_weight: sanitize_f32(*ridge_weight, 0.35).clamp(0.0, 1.0),
                terrace_steps: terrace_steps.map(|s| s.clamp(2, 64)),
                island_falloff: sanitize_f32(*island_falloff, 0.22).clamp(0.0, 1.0),
            },
            PcgNode::Erosion {
                iterations,
                thermal_talus,
                hydraulic_strength,
            } => PcgNode::Erosion {
                iterations: (*iterations).min(24),
                thermal_talus: sanitize_f32(*thermal_talus, 0.15).clamp(0.01, 4.0),
                hydraulic_strength: sanitize_f32(*hydraulic_strength, 0.25).clamp(0.0, 2.0),
            },
            PcgNode::WatershedRiver {
                source_count,
                min_length,
                width,
                falloff,
                depth,
                flow_speed,
            } => PcgNode::WatershedRiver {
                source_count: (*source_count).min(12),
                min_length: (*min_length).clamp(2, 512),
                width: sanitize_f32(*width, 0.48).clamp(0.1, 8.0),
                falloff: sanitize_f32(*falloff, 0.65).clamp(0.05, 12.0),
                depth: sanitize_f32(*depth, 0.55).clamp(0.05, 8.0),
                flow_speed: sanitize_f32(*flow_speed, 2.0).clamp(0.1, 12.0),
            },
            PcgNode::RoadSpline {
                name,
                waypoints_xz,
                width,
                depth,
            } => PcgNode::RoadSpline {
                name: if name.trim().is_empty() {
                    "Road".into()
                } else {
                    name.clone()
                },
                waypoints_xz: waypoints_xz
                    .iter()
                    .filter(|p| p[0].is_finite() && p[1].is_finite())
                    .map(|p| [p[0].clamp(-1024.0, 1024.0), p[1].clamp(-1024.0, 1024.0)])
                    .collect(),
                width: sanitize_f32(*width, 0.42).clamp(0.1, 8.0),
                depth: sanitize_f32(*depth, 0.15).clamp(-4.0, 4.0),
            },
            PcgNode::ClimateAndBiomes {
                climate,
                water_level,
            } => PcgNode::ClimateAndBiomes {
                climate: climate.sanitized(),
                water_level: water_level
                    .filter(|w| w.is_finite())
                    .map(|w| w.clamp(-28.0, 28.0)),
            },
            PcgNode::LandmarkGrammar { rules } => PcgNode::LandmarkGrammar {
                rules: rules.iter().map(GrammarRule::sanitized).collect(),
            },
        }
    }
}

/// Complete declarative PCG World Recipe compiled deterministically into a `CompiledWorldPlan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct PcgWorldRecipe {
    pub name: String,
    pub seed: u32,
    pub zone: ZoneCoord,
    pub grid_x: u32,
    pub grid_z: u32,
    pub cell_size: f32,
    pub chunk_size: u32,
    pub nodes: Vec<PcgNode>,
}

impl PcgWorldRecipe {
    /// Flagship Living World terraced river valley recipe with watershed rivers, Whittaker biomes,
    /// a wooden bridge across the river, watchtowers, stone walls, oil barrels, and campfires.
    pub fn living_valley_default() -> Self {
        Self {
            name: "LivingValley".into(),
            seed: 2026,
            zone: ZoneCoord { qx: 0, qz: 0 },
            grid_x: 64,
            grid_z: 64,
            cell_size: 0.22,
            chunk_size: 16,
            nodes: vec![
                PcgNode::BaseRelief {
                    amplitude: 2.2,
                    frequency: 0.15,
                    octaves: 5,
                    ridge_weight: 0.42,
                    terrace_steps: Some(10),
                    island_falloff: 0.22,
                },
                PcgNode::Erosion {
                    iterations: 6,
                    thermal_talus: 0.16,
                    hydraulic_strength: 0.30,
                },
                PcgNode::WatershedRiver {
                    source_count: 2,
                    min_length: 10,
                    width: 0.48,
                    falloff: 0.65,
                    depth: 0.55,
                    flow_speed: 2.2,
                },
                PcgNode::RoadSpline {
                    name: "ValleyTradeRoad".into(),
                    waypoints_xz: vec![[-4.4, -1.6], [-1.2, -0.3], [1.6, 0.7], [4.3, 1.9]],
                    width: 0.42,
                    depth: 0.12,
                },
                PcgNode::ClimateAndBiomes {
                    climate: ClimateConfig::default(),
                    water_level: Some(-0.22),
                },
                PcgNode::LandmarkGrammar {
                    rules: vec![
                        GrammarRule {
                            name: "RiverTimberBridge".into(),
                            kind: PcgLandmarkKind::DestructibleWoodenBridge,
                            count: 1,
                            min_spacing: 2.2,
                            allowed_biomes: Vec::new(),
                            max_slope_deg: 48.0,
                            near_river: true,
                            min_water_clearance: -1.5,
                            scale_range: [1.0, 1.0],
                        },
                        GrammarRule {
                            name: "HighlandWatchtower".into(),
                            kind: PcgLandmarkKind::DestructibleWatchtower,
                            count: 2,
                            min_spacing: 2.8,
                            allowed_biomes: vec![
                                WhittakerBiomeKind::TemperateMeadow,
                                WhittakerBiomeKind::BorealTaiga,
                                WhittakerBiomeKind::AridSteppe,
                                WhittakerBiomeKind::LushForest,
                            ],
                            max_slope_deg: 24.0,
                            near_river: false,
                            min_water_clearance: 0.25,
                            scale_range: [0.95, 1.1],
                        },
                        GrammarRule {
                            name: "OutpostStoneWall".into(),
                            kind: PcgLandmarkKind::DestructibleStoneWall,
                            count: 2,
                            min_spacing: 2.0,
                            allowed_biomes: vec![
                                WhittakerBiomeKind::TemperateMeadow,
                                WhittakerBiomeKind::AridSteppe,
                                WhittakerBiomeKind::BorealTaiga,
                                WhittakerBiomeKind::RockyCliff,
                            ],
                            max_slope_deg: 28.0,
                            near_river: false,
                            min_water_clearance: 0.18,
                            scale_range: [0.9, 1.1],
                        },
                        GrammarRule {
                            name: "CampOilBarrel".into(),
                            kind: PcgLandmarkKind::ExplosiveOilBarrel,
                            count: 4,
                            min_spacing: 1.4,
                            allowed_biomes: vec![
                                WhittakerBiomeKind::TemperateMeadow,
                                WhittakerBiomeKind::AridSteppe,
                                WhittakerBiomeKind::LushForest,
                                WhittakerBiomeKind::ShoreSand,
                                WhittakerBiomeKind::BorealTaiga,
                            ],
                            max_slope_deg: 26.0,
                            near_river: false,
                            min_water_clearance: 0.12,
                            scale_range: [0.95, 1.05],
                        },
                        GrammarRule {
                            name: "TrailCampfire".into(),
                            kind: PcgLandmarkKind::CampfireBrazier,
                            count: 2,
                            min_spacing: 2.2,
                            allowed_biomes: vec![
                                WhittakerBiomeKind::TemperateMeadow,
                                WhittakerBiomeKind::AridSteppe,
                                WhittakerBiomeKind::BorealTaiga,
                                WhittakerBiomeKind::ShoreSand,
                            ],
                            max_slope_deg: 22.0,
                            near_river: false,
                            min_water_clearance: 0.18,
                            scale_range: [0.95, 1.05],
                        },
                        GrammarRule {
                            name: "ValleyBoulder".into(),
                            kind: PcgLandmarkKind::BoulderCluster,
                            count: 5,
                            min_spacing: 1.5,
                            allowed_biomes: Vec::new(),
                            max_slope_deg: 40.0,
                            near_river: false,
                            min_water_clearance: 0.10,
                            scale_range: [0.8, 1.3],
                        },
                    ],
                },
            ],
        }
    }

    /// Return a sanitized recipe guarded against NaN, Inf, zero, and oversized dimensions.
    pub fn sanitized(&self) -> Self {
        Self {
            name: if self.name.trim().is_empty() {
                "UntitledPcgWorld".into()
            } else {
                self.name.clone()
            },
            seed: self.seed,
            zone: ZoneCoord {
                qx: self.zone.qx.clamp(-4096, 4096),
                qz: self.zone.qz.clamp(-4096, 4096),
            },
            grid_x: self.grid_x.clamp(MIN_GRID_DIM, MAX_GRID_DIM),
            grid_z: self.grid_z.clamp(MIN_GRID_DIM, MAX_GRID_DIM),
            cell_size: sanitize_f32(self.cell_size, 0.22).clamp(MIN_CELL_SIZE, MAX_CELL_SIZE),
            chunk_size: self.chunk_size.clamp(MIN_CHUNK_SIZE, MAX_CHUNK_SIZE),
            nodes: self.nodes.iter().map(PcgNode::sanitized).collect(),
        }
    }
}

impl Default for PcgWorldRecipe {
    fn default() -> Self {
        Self::living_valley_default()
    }
}

/// First-class ECS component storing a declarative `PcgWorldRecipe` and transient compile state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct PcgWorldComp {
    pub recipe: PcgWorldRecipe,
    pub auto_compile_on_load: bool,
    #[serde(skip)]
    #[schemars(skip)]
    pub last_compiled_hash: u64,
}

impl Default for PcgWorldComp {
    fn default() -> Self {
        Self {
            recipe: PcgWorldRecipe::living_valley_default(),
            auto_compile_on_load: true,
            last_compiled_hash: 0,
        }
    }
}

impl PcgWorldComp {
    /// Reset transient compile caches (called on Edit/Play snapshot isolation & `patch_entity`).
    pub fn reset_runtime_state(&mut self) {
        self.last_compiled_hash = 0;
    }
}
