use engine_ecs::components::EntityId;
use glam::{Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The 8 base elements in SplaX's elemental reaction system.
///
/// Every scene object and every Gaussian splat carries an `ElementType`
/// (`Default` when unassigned).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ElementType {
    /// Neutral / non-reactive element (e.g. default whitebox geometry, steam produced by evaporation).
    #[default]
    Default,
    /// 土 — Earth / soil / stone.
    Earth,
    /// 水 — Water.
    Water,
    /// 火 — Fire (natively carries Burn Level 1).
    Fire,
    /// 冰 — Ice.
    Ice,
    /// 风 — Wind (carries direction vector; drives procedural flutter/sway on `Light` objects).
    Wind,
    /// 雷 — Lightning / electric charge.
    Lightning,
    /// 草 — Grass / flora (defaults to `Light` weight and `combustible = true`).
    Grass,
}

impl ElementType {
    /// All 8 base elements in canonical order.
    pub const ALL: [ElementType; 8] = [
        ElementType::Default,
        ElementType::Earth,
        ElementType::Water,
        ElementType::Fire,
        ElementType::Ice,
        ElementType::Wind,
        ElementType::Lightning,
        ElementType::Grass,
    ];

    /// The 7 active (non-Default) elements used for the 7x7 ordered reaction matrix.
    pub const ACTIVE: [ElementType; 7] = [
        ElementType::Water,
        ElementType::Earth,
        ElementType::Fire,
        ElementType::Ice,
        ElementType::Wind,
        ElementType::Lightning,
        ElementType::Grass,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            ElementType::Default => "default",
            ElementType::Earth => "earth",
            ElementType::Water => "water",
            ElementType::Fire => "fire",
            ElementType::Ice => "ice",
            ElementType::Wind => "wind",
            ElementType::Lightning => "lightning",
            ElementType::Grass => "grass",
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            ElementType::Default => "Default",
            ElementType::Earth => "Earth",
            ElementType::Water => "Water",
            ElementType::Fire => "Fire",
            ElementType::Ice => "Ice",
            ElementType::Wind => "Wind",
            ElementType::Lightning => "Lightning",
            ElementType::Grass => "Grass",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            ElementType::Default => "默认",
            ElementType::Earth => "土",
            ElementType::Water => "水",
            ElementType::Fire => "火",
            ElementType::Ice => "冰",
            ElementType::Wind => "风",
            ElementType::Lightning => "雷",
            ElementType::Grass => "草",
        }
    }

    pub const fn gas_tag_suffix(self) -> &'static str {
        self.label_en()
    }

    /// Canonical RGB tint used for splat feedback, projectiles, and editor badges.
    pub const fn color_rgb(self) -> [u8; 3] {
        match self {
            ElementType::Default => [196, 204, 216],
            ElementType::Earth => [168, 120, 74],
            ElementType::Water => [58, 178, 250],
            ElementType::Fire => [255, 104, 38],
            ElementType::Ice => [164, 232, 255],
            ElementType::Wind => [124, 238, 198],
            ElementType::Lightning => [212, 134, 255],
            ElementType::Grass => [92, 204, 84],
        }
    }

    pub fn color_f32(self) -> [f32; 3] {
        let [r, g, b] = self.color_rgb();
        [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]
    }

    /// Default emissive intensity hint for procedural visuals & projectiles.
    pub const fn default_emissive_intensity(self) -> f32 {
        match self {
            ElementType::Default => 0.0,
            ElementType::Earth => 0.0,
            ElementType::Water => 0.08,
            ElementType::Fire => 0.95,
            ElementType::Ice => 0.22,
            ElementType::Wind => 0.20,
            ElementType::Lightning => 1.05,
            ElementType::Grass => 0.05,
        }
    }

    /// Default weight class for a freshly authored entity of this element.
    /// Grass, Fire, and Wind default to `Light`; Earth, Water, Ice, Lightning, Default to `Heavy`.
    pub const fn default_weight(self) -> WeightClass {
        match self {
            ElementType::Grass | ElementType::Fire | ElementType::Wind => WeightClass::Light,
            ElementType::Default
            | ElementType::Earth
            | ElementType::Water
            | ElementType::Ice
            | ElementType::Lightning => WeightClass::Heavy,
        }
    }

    /// Whether this element is combustible by default (currently Grass; extensible per entity).
    pub const fn default_combustible(self) -> bool {
        matches!(self, ElementType::Grass)
    }

    /// Whether this element conducts electricity along connected chains by default.
    pub const fn default_conductive(self) -> bool {
        matches!(self, ElementType::Water | ElementType::Earth)
    }

    /// Native burn level (Fire natively carries Burn Level 1).
    pub const fn native_burn_level(self) -> u8 {
        if matches!(self, ElementType::Fire) {
            1
        } else {
            0
        }
    }

    /// Parse from English or Chinese identifier (case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "none" | "neutral" | "默认" | "无" => Some(ElementType::Default),
            "earth" | "soil" | "dirt" | "rock" | "stone" | "土" => Some(ElementType::Earth),
            "water" | "水" => Some(ElementType::Water),
            "fire" | "flame" | "火" => Some(ElementType::Fire),
            "ice" | "frost" | "冰" => Some(ElementType::Ice),
            "wind" | "air" | "风" => Some(ElementType::Wind),
            "lightning" | "electric" | "electro" | "thunder" | "雷" | "电" => {
                Some(ElementType::Lightning)
            }
            "grass" | "plant" | "flora" | "wood" | "草" => Some(ElementType::Grass),
            _ => None,
        }
    }
}

/// Physical mass category used by Wind directional procedural animation & interactions.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WeightClass {
    /// 轻质 — sways/flutters/drifts along active Wind direction (Grass defaults to Light).
    Light,
    /// 重质 — resists wind sway/drift.
    #[default]
    Heavy,
}

impl WeightClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            WeightClass::Light => "light",
            WeightClass::Heavy => "heavy",
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            WeightClass::Light => "Light",
            WeightClass::Heavy => "Heavy",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            WeightClass::Light => "轻质",
            WeightClass::Heavy => "重质",
        }
    }
}

/// Exact reaction outcomes defined by the ordered elemental reaction matrix.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReactionKind {
    #[default]
    None,
    /// 蒸发: Water + Fire -> produces `Default` steam.
    Evaporate,
    /// 熄灭: Earth + Fire, Fire + Earth, Fire + Water -> extinguishes fire.
    Extinguish,
    /// 导电: Water + Lightning, Earth + Lightning, Lightning + Water -> connected Water/Earth gain temporary Lightning.
    Conduct,
    /// 茂盛: Water + Grass, Grass + Earth, Grass + Water -> Grass sparkles & flourishes.
    Flourish,
    /// 播种: Earth + Grass -> small Grass grows on Earth surface.
    Sow,
    /// 霜冻: Earth + Ice, Grass + Ice -> surface temporarily gains Ice attribute.
    Frost,
    /// 液化: Ice + Fire -> Ice turns into Water.
    Liquefy,
    /// 液化+熄灭: Fire + Ice -> Fire extinguished first, AND reacting Ice turns into Water.
    LiquefyAndExtinguish,
    /// 扩散: Fire + Wind, Wind + Fire -> Fire intensifies/accelerates spread to nearby combustibles & leaps downwind across gaps.
    Diffuse,
    /// 爆炸: Fire + Lightning, Lightning + Fire -> AoE blast consuming non-solidified elements in radius.
    Explode,
    /// 燃烧1级: Grass + Fire (and Fire's native state) -> burns down non-solidified object & spreads radially.
    BurnLevel1,
    /// 燃烧2级: Fire + Grass -> fiercer burn with larger spread & faster consumption.
    BurnLevel2,
    /// 冰冻: Ice + Water -> Water turns into Ice.
    Freeze,
}

impl ReactionKind {
    /// All 13 active (non-None) reactions in canonical authoring order.
    pub const ACTIVE: [ReactionKind; 13] = [
        ReactionKind::Explode,
        ReactionKind::BurnLevel1,
        ReactionKind::BurnLevel2,
        ReactionKind::Diffuse,
        ReactionKind::Conduct,
        ReactionKind::Evaporate,
        ReactionKind::Extinguish,
        ReactionKind::Frost,
        ReactionKind::Freeze,
        ReactionKind::Liquefy,
        ReactionKind::LiquefyAndExtinguish,
        ReactionKind::Flourish,
        ReactionKind::Sow,
    ];

    /// All 14 reaction outcomes including `None`.
    pub const ALL: [ReactionKind; 14] = [
        ReactionKind::None,
        ReactionKind::Explode,
        ReactionKind::BurnLevel1,
        ReactionKind::BurnLevel2,
        ReactionKind::Diffuse,
        ReactionKind::Conduct,
        ReactionKind::Evaporate,
        ReactionKind::Extinguish,
        ReactionKind::Frost,
        ReactionKind::Freeze,
        ReactionKind::Liquefy,
        ReactionKind::LiquefyAndExtinguish,
        ReactionKind::Flourish,
        ReactionKind::Sow,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            ReactionKind::None => "none",
            ReactionKind::Evaporate => "evaporate",
            ReactionKind::Extinguish => "extinguish",
            ReactionKind::Conduct => "conduct",
            ReactionKind::Flourish => "flourish",
            ReactionKind::Sow => "sow",
            ReactionKind::Frost => "frost",
            ReactionKind::Liquefy => "liquefy",
            ReactionKind::LiquefyAndExtinguish => "liquefy_and_extinguish",
            ReactionKind::Diffuse => "diffuse",
            ReactionKind::Explode => "explode",
            ReactionKind::BurnLevel1 => "burn_level_1",
            ReactionKind::BurnLevel2 => "burn_level_2",
            ReactionKind::Freeze => "freeze",
        }
    }

    pub const fn label_en(self) -> &'static str {
        match self {
            ReactionKind::None => "None",
            ReactionKind::Evaporate => "Evaporate",
            ReactionKind::Extinguish => "Extinguish",
            ReactionKind::Conduct => "Conduct",
            ReactionKind::Flourish => "Flourish",
            ReactionKind::Sow => "Sow",
            ReactionKind::Frost => "Frost",
            ReactionKind::Liquefy => "Liquefy",
            ReactionKind::LiquefyAndExtinguish => "Liquefy + Extinguish",
            ReactionKind::Diffuse => "Diffuse",
            ReactionKind::Explode => "Explode",
            ReactionKind::BurnLevel1 => "Burn Lv.1",
            ReactionKind::BurnLevel2 => "Burn Lv.2",
            ReactionKind::Freeze => "Freeze",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            ReactionKind::None => "无反应",
            ReactionKind::Evaporate => "蒸发",
            ReactionKind::Extinguish => "熄灭",
            ReactionKind::Conduct => "导电",
            ReactionKind::Flourish => "茂盛",
            ReactionKind::Sow => "播种",
            ReactionKind::Frost => "霜冻",
            ReactionKind::Liquefy => "液化",
            ReactionKind::LiquefyAndExtinguish => "液化+熄灭",
            ReactionKind::Diffuse => "扩散",
            ReactionKind::Explode => "爆炸",
            ReactionKind::BurnLevel1 => "燃烧1级",
            ReactionKind::BurnLevel2 => "燃烧2级",
            ReactionKind::Freeze => "冰冻",
        }
    }

    pub const fn description_zh(self) -> &'static str {
        match self {
            ReactionKind::None => "无元素反应",
            ReactionKind::Evaporate => "产生 default 属性的上升蒸汽",
            ReactionKind::Extinguish => "火元素熄灭消失（固化火源仅短暂压制）",
            ReactionKind::Conduct => "相连水/土物体同时持续短时间雷电属性",
            ReactionKind::Flourish => "草属性物体闪耀茂盛光泽",
            ReactionKind::Sow => "土属性物体表面长出小草",
            ReactionKind::Frost => "物体表面暂时附加冰属性",
            ReactionKind::Liquefy => "冰转化为水",
            ReactionKind::LiquefyAndExtinguish => "火先被熄灭，参与反应的冰同时液化为水",
            ReactionKind::Diffuse => "火势扩大加速蔓延，并顺风跃迁至不直接连接的可燃目标",
            ReactionKind::Explode => "触发范围爆炸并消耗范围内非固化元素",
            ReactionKind::BurnLevel1 => "燃烧1级：持续燃烧并向四周可燃物扩散，燃尽后消耗非固化物体",
            ReactionKind::BurnLevel2 => "燃烧2级：更剧烈的火焰，蔓延更快、范围更大",
            ReactionKind::Freeze => "水冻结转化为冰",
        }
    }

    pub const fn description_en(self) -> &'static str {
        match self {
            ReactionKind::None => "No elemental reaction",
            ReactionKind::Evaporate => "Spawns rising Default-element steam",
            ReactionKind::Extinguish => "Extinguishes fire (solidified flames are briefly suppressed)",
            ReactionKind::Conduct => "Connected water/earth objects temporarily carry Lightning",
            ReactionKind::Flourish => "Grass sparkles and glows with flourishing vitality",
            ReactionKind::Sow => "Spawns small Grass sprouts on the Earth surface",
            ReactionKind::Frost => "Coats the surface with temporary Ice element",
            ReactionKind::Liquefy => "Melts Ice into Water",
            ReactionKind::LiquefyAndExtinguish => "Extinguishes Fire first, then melts the reacting Ice into Water",
            ReactionKind::Diffuse => "Intensifies fire spread and leaps downwind across gaps to combustibles",
            ReactionKind::Explode => "Triggers AoE blast consuming non-solidified elements in range",
            ReactionKind::BurnLevel1 => "Burn Lv.1: burns down non-solidified objects and spreads radially",
            ReactionKind::BurnLevel2 => "Burn Lv.2: fierce fire with faster consumption and wider spread",
            ReactionKind::Freeze => "Freezes Water into Ice",
        }
    }

    pub const fn is_none(self) -> bool {
        matches!(self, ReactionKind::None)
    }

    /// GAS GameplayCue tag emitted when this reaction triggers.
    pub const fn cue_tag(self) -> &'static str {
        match self {
            ReactionKind::None => "Cue.Element.None",
            ReactionKind::Evaporate => "Cue.Element.Reaction.Evaporate",
            ReactionKind::Extinguish => "Cue.Element.Reaction.Extinguish",
            ReactionKind::Conduct => "Cue.Element.Reaction.Conduct",
            ReactionKind::Flourish => "Cue.Element.Reaction.Flourish",
            ReactionKind::Sow => "Cue.Element.Reaction.Sow",
            ReactionKind::Frost => "Cue.Element.Reaction.Frost",
            ReactionKind::Liquefy => "Cue.Element.Reaction.Liquefy",
            ReactionKind::LiquefyAndExtinguish => "Cue.Element.Reaction.LiquefyAndExtinguish",
            ReactionKind::Diffuse => "Cue.Element.Reaction.Diffuse",
            ReactionKind::Explode => "Cue.Element.Reaction.Explode",
            ReactionKind::BurnLevel1 => "Cue.Element.Reaction.BurnLevel1",
            ReactionKind::BurnLevel2 => "Cue.Element.Reaction.BurnLevel2",
            ReactionKind::Freeze => "Cue.Element.Reaction.Freeze",
        }
    }

    /// Accent color for UI reaction log badges & debug gizmos.
    pub const fn color_rgb(self) -> [u8; 3] {
        match self {
            ReactionKind::None => [130, 138, 152],
            ReactionKind::Evaporate => [226, 236, 248],
            ReactionKind::Extinguish => [156, 174, 198],
            ReactionKind::Conduct => [216, 146, 255],
            ReactionKind::Flourish => [156, 255, 138],
            ReactionKind::Sow => [110, 224, 96],
            ReactionKind::Frost => [166, 234, 255],
            ReactionKind::Liquefy => [74, 192, 255],
            ReactionKind::LiquefyAndExtinguish => [124, 214, 255],
            ReactionKind::Diffuse => [255, 166, 78],
            ReactionKind::Explode => [255, 92, 128],
            ReactionKind::BurnLevel1 => [255, 122, 48],
            ReactionKind::BurnLevel2 => [255, 72, 34],
            ReactionKind::Freeze => [186, 244, 255],
        }
    }
}

/// Which slot on a dual-element entity triggered the reaction.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReactionSlot {
    Primary,
    Secondary,
    SplatZone,
}

/// Local-space per-splat elemental region override on a single entity.
/// Allows a single Gaussian splat cloud to assign distinct elements to specific splat subsets
/// (in addition to nested multi-part child entities with separate `ElementalComp`s).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplatElementZone {
    #[serde(default)]
    pub name: String,
    /// Local-space center of the splat subset on this entity.
    #[serde(default)]
    pub local_center: [f32; 3],
    /// Local-space radius selecting splats belonging to this element zone.
    #[serde(default = "default_zone_radius")]
    pub radius: f32,
    #[serde(default)]
    pub element: ElementType,
}

fn default_zone_radius() -> f32 {
    0.5
}
fn default_burn_duration() -> f32 {
    6.0
}
fn default_wind_dir() -> [f32; 3] {
    [1.0, 0.0, 0.0]
}
fn default_wind_strength() -> f32 {
    1.5
}
fn default_wind_radius() -> f32 {
    7.0
}
fn default_conduct_radius() -> f32 {
    2.6
}
fn default_conduct_duration() -> f32 {
    3.5
}
fn default_frost_duration() -> f32 {
    7.0
}
fn default_flourish_duration() -> f32 {
    6.0
}
fn default_dip_grant() -> f32 {
    100.0
}
fn default_max_sown() -> u32 {
    12
}
fn default_spread_radius() -> f32 {
    1.15
}
fn default_explosion_radius() -> f32 {
    3.6
}
fn default_true() -> bool {
    true
}

/// First-class ECS component (`type_id = "elemental"`) giving any scene object (or part of a
/// nested multi-part composite object) elemental identity, dual-element state, physical traits,
/// and per-splat element zone overrides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ElementalComp {
    /// Primary intrinsic element of this object/part (`Default` if neutral).
    #[serde(default)]
    pub primary: ElementType,
    /// Optional second element on the same object (authored dual-element OR runtime coating like
    /// Frost `Ice`, Conduct `Lightning`, or Burning `Fire`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary: Option<ElementType>,
    /// Remaining lifetime of `secondary` in seconds (`None` = persistent authored dual-element).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_remaining_sec: Option<f32>,

    /// Light (`轻质`) vs Heavy (`重质`). `Light` objects sway/flutter/drift along active Wind.
    #[serde(default)]
    pub weight: WeightClass,
    /// Solidified (`固化`) vs Consumable (`非固化`).
    /// Solidified objects are NEVER consumed or destroyed by reactions (burn-out, extinguish, explode).
    #[serde(default)]
    pub solidified: bool,
    /// Whether fire / wind-diffused fire can ignite this object (defaults true for `Grass`,
    /// extensible to future wood/oil/cloth objects).
    #[serde(default)]
    pub combustible: bool,
    /// Whether this object participates in `Conduct` chains (defaults true for `Water` and `Earth`).
    #[serde(default)]
    pub conductive: bool,
    /// Whether this object syncs its `PixelMaterialComp` tint/emissive to reflect live elemental states
    /// (Liquefy/Freeze/Frost/Conduct/Flourish/Burn).
    #[serde(default = "default_true")]
    pub sync_material_visuals: bool,

    // ── Burn state (`燃烧1级` / `燃烧2级`) ──
    /// Active burn level: `0` = not burning, `1` = Burn Lv.1 (native for Fire / Grass+Fire), `2` = Burn Lv.2 (Fire+Grass).
    #[serde(default)]
    pub burn_level: u8,
    /// Total burn duration before a non-solidified burning object is consumed (seconds).
    #[serde(default = "default_burn_duration")]
    pub burn_duration_sec: f32,
    /// Remaining burn duration in Play mode (`0.0` until ignited or Play starts).
    #[serde(default)]
    pub burn_remaining_sec: f32,
    /// Whether native `Fire` entities also self-consume after `burn_duration_sec` when `!solidified`.
    #[serde(default)]
    pub fire_self_consumes: bool,
    /// Base radial spread distance when burning (Lv.2 multiplies this by 1.55x).
    #[serde(default = "default_spread_radius")]
    pub fire_spread_radius: f32,

    // ── Wind source properties (active when `primary == Wind` or `secondary == Some(Wind)`) ──
    /// Normalized world-space wind direction vector.
    #[serde(default = "default_wind_dir")]
    pub wind_dir: [f32; 3],
    /// Wind strength multiplier driving procedural animation amplitude & Diffuse leap distance.
    #[serde(default = "default_wind_strength")]
    pub wind_strength: f32,
    /// Radius of influence for this Wind entity.
    #[serde(default = "default_wind_radius")]
    pub wind_radius: f32,
    /// Optional downwind drift speed (m/s) for unanchored `Light` particles/steam (0 = anchored sway only).
    #[serde(default)]
    pub wind_drift_speed: f32,

    // ── Reaction tuning parameters ──
    #[serde(default = "default_conduct_radius")]
    pub conduct_radius: f32,
    #[serde(default = "default_conduct_duration")]
    pub conduct_duration_sec: f32,
    #[serde(default = "default_frost_duration")]
    pub frost_duration_sec: f32,
    #[serde(default = "default_flourish_duration")]
    pub flourish_duration_sec: f32,
    #[serde(default = "default_explosion_radius")]
    pub explosion_radius: f32,
    /// Amount of brush charge restored when the player dips this object.
    #[serde(default = "default_dip_grant")]
    pub dip_grant_amount: f32,
    /// Whether the player's brush can directly dip this object's element.
    /// Defaults to `true` for tangible elements and `false` for pure ambient `Wind` volumes.
    #[serde(default = "default_true")]
    pub dip_absorbable: bool,
    /// Marks tangible physical Wind-Carrying objects (e.g. fluttering silk ribbons, wind chimes/bells, flags).
    /// Ambient wind in empty air cannot be dipped directly — dipping `Wind` requires `wind_carrier == true`!
    #[serde(default)]
    pub wind_carrier: bool,
    /// Cap on how many grass sprouts `Sow` can grow on this Earth object.
    #[serde(default = "default_max_sown")]
    pub max_sown_sprouts: u32,

    /// Optional per-splat local elemental zones for mixed-element single Gaussian clouds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub splat_zones: Vec<SplatElementZone>,

    // ── Transient Play-mode state (never persisted into scenes) ──
    #[serde(skip)]
    #[schemars(skip)]
    pub flourishing_remaining_sec: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub suppressed_remaining_sec: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub spread_cooldown_sec: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub sown_count: u32,
    #[serde(skip)]
    #[schemars(skip)]
    pub consumed: bool,
}

impl Default for ElementalComp {
    fn default() -> Self {
        Self::preset(ElementType::Default)
    }
}

impl ElementalComp {
    /// Construct an `ElementalComp` preconfigured with canonical defaults for `primary`
    /// (e.g., `Grass` -> `Light` + `combustible`, `Fire` -> `burn_level = 1`, `Water`/`Earth` -> `conductive`).
    pub fn preset(primary: ElementType) -> Self {
        let burn_level = primary.native_burn_level();
        let burn_duration = default_burn_duration();
        Self {
            primary,
            secondary: None,
            secondary_remaining_sec: None,
            weight: primary.default_weight(),
            solidified: false,
            combustible: primary.default_combustible(),
            conductive: primary.default_conductive(),
            sync_material_visuals: true,
            burn_level,
            burn_duration_sec: burn_duration,
            burn_remaining_sec: if burn_level > 0 { burn_duration } else { 0.0 },
            fire_self_consumes: false,
            fire_spread_radius: default_spread_radius(),
            wind_dir: default_wind_dir(),
            wind_strength: default_wind_strength(),
            wind_radius: default_wind_radius(),
            wind_drift_speed: 0.0,
            conduct_radius: default_conduct_radius(),
            conduct_duration_sec: default_conduct_duration(),
            frost_duration_sec: default_frost_duration(),
            flourish_duration_sec: default_flourish_duration(),
            explosion_radius: default_explosion_radius(),
            dip_grant_amount: default_dip_grant(),
            dip_absorbable: primary != ElementType::Wind,
            wind_carrier: false,
            max_sown_sprouts: default_max_sown(),
            splat_zones: Vec::new(),
            flourishing_remaining_sec: 0.0,
            suppressed_remaining_sec: 0.0,
            spread_cooldown_sec: 0.0,
            sown_count: 0,
            consumed: false,
        }
    }

    pub fn with_solidified(mut self, solidified: bool) -> Self {
        self.solidified = solidified;
        self
    }

    pub fn with_weight(mut self, weight: WeightClass) -> Self {
        self.weight = weight;
        self
    }

    pub fn with_secondary(mut self, secondary: ElementType, duration_sec: Option<f32>) -> Self {
        self.secondary = Some(secondary);
        self.secondary_remaining_sec = duration_sec;
        self
    }

    pub fn with_wind(mut self, dir: [f32; 3], strength: f32, radius: f32) -> Self {
        let v = Vec3::from_array(dir);
        let norm = if v.length_squared() > 1e-6 {
            v.normalize()
        } else {
            Vec3::X
        };
        self.wind_dir = norm.to_array();
        self.wind_strength = strength.max(0.1);
        self.wind_radius = radius.max(0.5);
        self
    }

    pub fn with_wind_carrier(mut self, carrier: bool) -> Self {
        self.wind_carrier = carrier;
        if carrier {
            self.dip_absorbable = true;
        }
        self
    }

    /// Whether a player's brush is allowed to absorb `elem` from this entity.
    /// Ambient air / raw `Wind` emitters cannot be dipped directly — `Wind` requires a tangible
    /// `wind_carrier` object (such as a fluttering silk ribbon or ringing wind chime/bell).
    pub fn can_dip_element(&self, elem: ElementType) -> bool {
        if !self.dip_absorbable {
            return false;
        }
        if elem == ElementType::Wind {
            return self.wind_carrier;
        }
        true
    }

    /// Re-apply canonical defaults when changing `primary` in the Editor Inspector.
    pub fn set_primary_with_defaults(&mut self, primary: ElementType) {
        self.primary = primary;
        self.weight = primary.default_weight();
        self.combustible = primary.default_combustible();
        self.conductive = primary.default_conductive();
        self.burn_level = primary.native_burn_level();
        if primary == ElementType::Wind && !self.wind_carrier {
            self.dip_absorbable = false;
        } else {
            self.dip_absorbable = true;
        }
        if self.burn_level > 0 {
            self.burn_remaining_sec = self.burn_duration_sec;
        }
    }

    /// Returns the normalized wind direction vector.
    pub fn normalized_wind_dir(&self) -> Vec3 {
        let v = Vec3::from_array(self.wind_dir);
        if v.length_squared() > 1e-6 {
            v.normalize()
        } else {
            Vec3::X
        }
    }

    /// Whether this entity currently acts as a Wind source.
    pub fn is_wind_source(&self) -> bool {
        self.primary == ElementType::Wind || self.secondary == Some(ElementType::Wind)
    }

    /// Whether this entity currently radiates active Fire (not temporarily suppressed).
    pub fn is_actively_burning(&self) -> bool {
        !self.consumed
            && self.suppressed_remaining_sec <= 0.0
            && (self.burn_level > 0
                || self.primary == ElementType::Fire
                || self.secondary == Some(ElementType::Fire))
    }

    /// Effective burn level (`0`, `1`, or `2`).
    pub fn effective_burn_level(&self) -> u8 {
        if self.consumed || self.suppressed_remaining_sec > 0.0 {
            return 0;
        }
        if self.burn_level > 0 {
            self.burn_level.min(2)
        } else if self.primary == ElementType::Fire || self.secondary == Some(ElementType::Fire) {
            1
        } else {
            0
        }
    }

    /// Whether this entity can currently conduct electricity in a chain.
    pub fn is_currently_conductive(&self) -> bool {
        !self.consumed
            && (self.conductive
                || self.primary.default_conductive()
                || self.secondary.map(|e| e.default_conductive()).unwrap_or(false))
    }

    /// Resolve which element a player's brush absorbs when dipping this entity at an optional
    /// local-space point: checks `splat_zones` first, then active non-Default `secondary`, then `primary`.
    pub fn element_for_dip(&self, local_pos: Option<Vec3>) -> ElementType {
        if let Some(lp) = local_pos {
            for zone in &self.splat_zones {
                if zone.element != ElementType::Default {
                    let dist = lp.distance(Vec3::from_array(zone.local_center));
                    if dist <= zone.radius.max(0.01) {
                        return zone.element;
                    }
                }
            }
        }
        if let Some(sec) = self.secondary {
            if sec != ElementType::Default {
                return sec;
            }
        }
        self.primary
    }

    pub fn sanitize(&mut self) {
        self.burn_level = self.burn_level.min(2);
        self.burn_duration_sec = self.burn_duration_sec.clamp(0.25, 300.0);
        self.fire_spread_radius = self.fire_spread_radius.clamp(0.2, 30.0);
        self.wind_strength = self.wind_strength.clamp(0.0, 20.0);
        self.wind_radius = self.wind_radius.clamp(0.2, 60.0);
        self.wind_drift_speed = self.wind_drift_speed.clamp(0.0, 20.0);
        self.conduct_radius = self.conduct_radius.clamp(0.2, 20.0);
        self.conduct_duration_sec = self.conduct_duration_sec.clamp(0.2, 60.0);
        self.frost_duration_sec = self.frost_duration_sec.clamp(0.2, 120.0);
        self.flourish_duration_sec = self.flourish_duration_sec.clamp(0.2, 120.0);
        self.explosion_radius = self.explosion_radius.clamp(0.5, 30.0);
        self.dip_grant_amount = self.dip_grant_amount.clamp(0.0, 1000.0);
        self.max_sown_sprouts = self.max_sown_sprouts.min(64);
        let dir = Vec3::from_array(self.wind_dir);
        if dir.length_squared() > 1e-6 {
            self.wind_dir = dir.normalize().to_array();
        } else {
            self.wind_dir = [1.0, 0.0, 0.0];
        }
        if self.secondary == Some(ElementType::Default) {
            self.secondary = None;
            self.secondary_remaining_sec = None;
        }
    }

    pub fn reset_runtime(&mut self) {
        self.flourishing_remaining_sec = 0.0;
        self.suppressed_remaining_sec = 0.0;
        self.spread_cooldown_sec = 0.0;
        self.sown_count = 0;
        self.consumed = false;
        if self.primary == ElementType::Fire {
            self.burn_level = self.burn_level.max(1);
            self.burn_remaining_sec = self.burn_duration_sec;
        }
    }
}

fn default_max_charge() -> f32 {
    100.0
}
fn default_cast_cost() -> f32 {
    10.0
}
fn default_dip_range() -> f32 {
    6.5
}
fn default_cast_speed() -> f32 {
    16.0
}
fn default_cast_gravity() -> f32 {
    10.5
}
fn default_projectile_count() -> u8 {
    5
}
fn default_projectile_spread_deg() -> f32 {
    6.5
}
fn default_projectile_radius() -> f32 {
    0.26
}
fn default_cast_cooldown() -> f32 {
    0.22
}

/// First-class ECS component (`type_id = "element_brush"`) representing a character's Elemental Brush.
///
/// The holder can **dip (`蘸取`)** elements from scene objects/splats to replenish `charge` (`额度`)
/// and **cast (`挥笔抛洒`)** elemental Gaussian splat particles that trigger reactions on impact.
/// Automatically synchronizes with `AbilitySystemComp` (`BrushCharge`, `MaxBrushCharge`, `Brush.Held.*`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ElementBrushComp {
    /// Element currently dipped onto the brush tip (`Default` = empty / unloaded).
    #[serde(default)]
    pub dipped_element: ElementType,
    /// Current usable element charge (`额度`).
    #[serde(default)]
    pub charge: f32,
    /// Maximum brush charge capacity.
    #[serde(default = "default_max_charge")]
    pub max_charge: f32,
    /// Charge spent per brush flick/cast.
    #[serde(default = "default_cast_cost")]
    pub cast_cost: f32,
    /// Maximum reach (meters) when dipping an element from the scene.
    #[serde(default = "default_dip_range")]
    pub dip_range: f32,
    /// Launch speed (m/s) of flicked elemental Gaussian splat particles.
    #[serde(default = "default_cast_speed")]
    pub cast_speed: f32,
    /// Gravity (m/s^2) applied to flying elemental projectiles.
    #[serde(default = "default_cast_gravity")]
    pub cast_gravity: f32,
    /// Number of Gaussian splat droplets thrown per brush flick.
    #[serde(default = "default_projectile_count")]
    pub projectile_count: u8,
    /// Cone spread angle (degrees) across the thrown splat droplets.
    #[serde(default = "default_projectile_spread_deg")]
    pub projectile_spread_deg: f32,
    /// Hit detection / splat visual radius (meters) of each thrown particle.
    #[serde(default = "default_projectile_radius")]
    pub projectile_radius: f32,
    /// Minimum cooldown (seconds) between consecutive brush flicks.
    #[serde(default = "default_cast_cooldown")]
    pub cast_cooldown_sec: f32,
    /// Whether dipping a `Default` surface clears/replaces the loaded element (false prevents accidental wipes).
    #[serde(default)]
    pub allow_dip_default: bool,
    /// Optional visual tip child entity whose tint/emissive automatically tracks `dipped_element`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip_entity_name: Option<String>,

    // ── Transient Play-mode state ──
    #[serde(skip)]
    #[schemars(skip)]
    pub cooldown_remaining_sec: f32,
    #[serde(skip)]
    #[schemars(skip)]
    pub total_dips: u32,
    #[serde(skip)]
    #[schemars(skip)]
    pub total_casts: u32,
}

impl Default for ElementBrushComp {
    fn default() -> Self {
        Self {
            dipped_element: ElementType::Default,
            charge: 0.0,
            max_charge: default_max_charge(),
            cast_cost: default_cast_cost(),
            dip_range: default_dip_range(),
            cast_speed: default_cast_speed(),
            cast_gravity: default_cast_gravity(),
            projectile_count: default_projectile_count(),
            projectile_spread_deg: default_projectile_spread_deg(),
            projectile_radius: default_projectile_radius(),
            cast_cooldown_sec: default_cast_cooldown(),
            allow_dip_default: false,
            tip_entity_name: None,
            cooldown_remaining_sec: 0.0,
            total_dips: 0,
            total_casts: 0,
        }
    }
}

impl ElementBrushComp {
    pub fn can_cast(&self) -> bool {
        self.dipped_element != ElementType::Default
            && self.charge + 1e-4 >= self.cast_cost
            && self.cooldown_remaining_sec <= 0.0
    }

    pub fn charge_ratio(&self) -> f32 {
        if self.max_charge <= 1e-5 {
            0.0
        } else {
            (self.charge / self.max_charge).clamp(0.0, 1.0)
        }
    }

    pub fn sanitize(&mut self) {
        self.max_charge = self.max_charge.clamp(1.0, 1000.0);
        self.charge = self.charge.clamp(0.0, self.max_charge);
        self.cast_cost = self.cast_cost.clamp(0.0, self.max_charge);
        self.dip_range = self.dip_range.clamp(0.5, 40.0);
        self.cast_speed = self.cast_speed.clamp(1.0, 80.0);
        self.cast_gravity = self.cast_gravity.clamp(0.0, 40.0);
        self.projectile_count = self.projectile_count.clamp(1, 16);
        self.projectile_spread_deg = self.projectile_spread_deg.clamp(0.0, 45.0);
        self.projectile_radius = self.projectile_radius.clamp(0.05, 2.0);
        self.cast_cooldown_sec = self.cast_cooldown_sec.clamp(0.02, 10.0);
    }

    pub fn reset_runtime(&mut self) {
        self.cooldown_remaining_sec = 0.0;
        self.total_dips = 0;
        self.total_casts = 0;
    }
}

/// A live elemental Gaussian splat projectile launched by `ElementBrushComp` or `Diffuse` fire leaps.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ElementProjectile {
    pub id: u64,
    pub element: ElementType,
    pub caster_entity: Option<EntityId>,
    /// Visual ECS entity representing this splat droplet in the scene (cleaned up on impact/expiry).
    pub visual_entity: Option<EntityId>,
    pub pos: Vec3,
    pub vel: Vec3,
    pub gravity: f32,
    pub radius: f32,
    pub age: f32,
    pub max_lifetime: f32,
    /// Optional explicit wind direction carried by Wind projectiles or downwind Diffuse embers.
    pub wind_dir: Option<Vec3>,
    /// When true, this projectile was spawned by a Wind `Diffuse` leap (ignites combustibles across gaps).
    pub is_diffuse_ember: bool,
    /// Visual silhouette variant index (drives distinct shards/flames/rocks/leaves per burst).
    #[serde(default)]
    pub variant: u8,
    /// Deterministic phase seed for in-flight spin, flutter, flicker, or crackle animation.
    #[serde(default)]
    pub spin_phase: f32,
    /// Normalized tumble rotation axis for spinning rocks, leaves, and shards.
    #[serde(default = "default_tumble_axis")]
    pub tumble_axis: Vec3,
}

fn default_tumble_axis() -> Vec3 {
    Vec3::Y
}

/// Generic SDF projectile silhouette archetype evaluated by `engine-element` from project skill data.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProjectileShapeKind {
    #[default]
    Sphere,
    FlameTongue,
    HydroRibbon,
    HexCrystal,
    FacetedRock,
    CrescentBlade,
    ZigZagBolt,
    LeafBlade,
}

impl ProjectileShapeKind {
    pub const ALL: [ProjectileShapeKind; 8] = [
        ProjectileShapeKind::Sphere,
        ProjectileShapeKind::FlameTongue,
        ProjectileShapeKind::HydroRibbon,
        ProjectileShapeKind::HexCrystal,
        ProjectileShapeKind::FacetedRock,
        ProjectileShapeKind::CrescentBlade,
        ProjectileShapeKind::ZigZagBolt,
        ProjectileShapeKind::LeafBlade,
    ];

    pub const fn label_en(self) -> &'static str {
        match self {
            ProjectileShapeKind::Sphere => "Sphere",
            ProjectileShapeKind::FlameTongue => "Flame Tongue",
            ProjectileShapeKind::HydroRibbon => "Hydro Ribbon",
            ProjectileShapeKind::HexCrystal => "Hex Crystal",
            ProjectileShapeKind::FacetedRock => "Faceted Rock",
            ProjectileShapeKind::CrescentBlade => "Crescent Blade",
            ProjectileShapeKind::ZigZagBolt => "Zig-Zag Bolt",
            ProjectileShapeKind::LeafBlade => "Leaf Blade",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            ProjectileShapeKind::Sphere => "球体",
            ProjectileShapeKind::FlameTongue => "火舌",
            ProjectileShapeKind::HydroRibbon => "水流缎带",
            ProjectileShapeKind::HexCrystal => "六棱冰晶",
            ProjectileShapeKind::FacetedRock => "多面岩块",
            ProjectileShapeKind::CrescentBlade => "月牙风刃",
            ProjectileShapeKind::ZigZagBolt => "折线雷矢",
            ProjectileShapeKind::LeafBlade => "叶刃",
        }
    }
}

/// Generic in-flight procedural motion style driven by project skill data.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProjectileMotionStyle {
    #[default]
    Ballistic,
    FlameFlicker,
    HydroStreak,
    RifledSpin,
    RockTumble,
    WindSwirl,
    ElectricCrackle,
    LeafFlutter,
}

impl ProjectileMotionStyle {
    pub const ALL: [ProjectileMotionStyle; 8] = [
        ProjectileMotionStyle::Ballistic,
        ProjectileMotionStyle::FlameFlicker,
        ProjectileMotionStyle::HydroStreak,
        ProjectileMotionStyle::RifledSpin,
        ProjectileMotionStyle::RockTumble,
        ProjectileMotionStyle::WindSwirl,
        ProjectileMotionStyle::ElectricCrackle,
        ProjectileMotionStyle::LeafFlutter,
    ];

    pub const fn label_en(self) -> &'static str {
        match self {
            ProjectileMotionStyle::Ballistic => "Ballistic",
            ProjectileMotionStyle::FlameFlicker => "Flame Flicker",
            ProjectileMotionStyle::HydroStreak => "Hydro Streak",
            ProjectileMotionStyle::RifledSpin => "Rifled Spin",
            ProjectileMotionStyle::RockTumble => "Rock Tumble",
            ProjectileMotionStyle::WindSwirl => "Wind Swirl",
            ProjectileMotionStyle::ElectricCrackle => "Electric Crackle",
            ProjectileMotionStyle::LeafFlutter => "Leaf Flutter",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            ProjectileMotionStyle::Ballistic => "标准抛物线",
            ProjectileMotionStyle::FlameFlicker => "火焰摇曳",
            ProjectileMotionStyle::HydroStreak => "水束拉伸",
            ProjectileMotionStyle::RifledSpin => "螺旋自转",
            ProjectileMotionStyle::RockTumble => "碎岩翻滚",
            ProjectileMotionStyle::WindSwirl => "旋风盘旋",
            ProjectileMotionStyle::ElectricCrackle => "雷电闪跃",
            ProjectileMotionStyle::LeafFlutter => "落叶飘摆",
        }
    }
}

/// Generic multi-droplet spread pattern driven by project skill data.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProjectileSpreadPattern {
    #[default]
    Cone,
    HorizontalFan,
    WideArc,
    TightBeam,
}

impl ProjectileSpreadPattern {
    pub const ALL: [ProjectileSpreadPattern; 4] = [
        ProjectileSpreadPattern::Cone,
        ProjectileSpreadPattern::HorizontalFan,
        ProjectileSpreadPattern::WideArc,
        ProjectileSpreadPattern::TightBeam,
    ];

    pub const fn label_en(self) -> &'static str {
        match self {
            ProjectileSpreadPattern::Cone => "Cone",
            ProjectileSpreadPattern::HorizontalFan => "Horizontal Fan",
            ProjectileSpreadPattern::WideArc => "Wide Arc",
            ProjectileSpreadPattern::TightBeam => "Tight Beam",
        }
    }

    pub const fn label_zh(self) -> &'static str {
        match self {
            ProjectileSpreadPattern::Cone => "锥形散射",
            ProjectileSpreadPattern::HorizontalFan => "水平扇面",
            ProjectileSpreadPattern::WideArc => "宽弧泼洒",
            ProjectileSpreadPattern::TightBeam => "集束射线",
        }
    }
}

fn default_one_f32() -> f32 {
    1.0
}
fn default_proj_lifetime() -> f32 {
    3.0
}
fn default_proj_emissive() -> f32 {
    0.45
}
fn default_proj_roughness() -> f32 {
    0.62
}
fn default_proj_opacity() -> f32 {
    0.96
}
fn default_proj_res() -> f32 {
    0.070
}
fn default_proj_splat_scale() -> f32 {
    1.05
}
fn default_dip_orb_count() -> u8 {
    5
}
fn default_dip_orb_duration() -> f32 {
    0.26
}
fn default_dip_orb_radius() -> f32 {
    0.075
}
fn default_dip_orb_emissive() -> f32 {
    1.75
}

/// Data-driven projectile skill profile authored in a game project's `res://data/element_skills.ron`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ElementProjectileProfile {
    #[serde(default)]
    pub shape: ProjectileShapeKind,
    #[serde(default)]
    pub motion: ProjectileMotionStyle,
    #[serde(default)]
    pub spread_pattern: ProjectileSpreadPattern,
    #[serde(default = "default_one_f32")]
    pub speed_mul: f32,
    #[serde(default = "default_one_f32")]
    pub gravity_mul: f32,
    #[serde(default = "default_one_f32")]
    pub spread_mul: f32,
    #[serde(default = "default_proj_lifetime")]
    pub lifetime_sec: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[u8; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_alt: Option<[u8; 3]>,
    #[serde(default)]
    pub color_noise: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_color: Option<[f32; 3]>,
    #[serde(default = "default_proj_emissive")]
    pub emissive_intensity: f32,
    #[serde(default = "default_proj_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub clear_coat: f32,
    #[serde(default = "default_proj_opacity")]
    pub opacity: f32,
    /// Optional splat footprint name (`soft_gaussian`, `hard_disc`, `star`, `diamond`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub footprint: Option<String>,
    #[serde(default = "default_proj_res")]
    pub res_override: f32,
    #[serde(default = "default_proj_splat_scale")]
    pub splat_scale: f32,
}

impl Default for ElementProjectileProfile {
    fn default() -> Self {
        Self {
            shape: ProjectileShapeKind::Sphere,
            motion: ProjectileMotionStyle::Ballistic,
            spread_pattern: ProjectileSpreadPattern::Cone,
            speed_mul: 1.0,
            gravity_mul: 1.0,
            spread_mul: 1.0,
            lifetime_sec: default_proj_lifetime(),
            color: None,
            color_alt: None,
            color_noise: 0.0,
            emissive_color: None,
            emissive_intensity: default_proj_emissive(),
            roughness: default_proj_roughness(),
            clear_coat: 0.0,
            opacity: default_proj_opacity(),
            footprint: None,
            res_override: default_proj_res(),
            splat_scale: default_proj_splat_scale(),
        }
    }
}

/// Data-driven dip absorption visual feedback config (authored in `res://data/element_skills.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DipFeedbackConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_dip_orb_count")]
    pub orb_count: u8,
    #[serde(default = "default_dip_orb_duration")]
    pub duration_sec: f32,
    #[serde(default = "default_dip_orb_radius")]
    pub orb_radius: f32,
    #[serde(default = "default_dip_orb_emissive")]
    pub emissive_intensity: f32,
}

impl Default for DipFeedbackConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            orb_count: default_dip_orb_count(),
            duration_sec: default_dip_orb_duration(),
            orb_radius: default_dip_orb_radius(),
            emissive_intensity: default_dip_orb_emissive(),
        }
    }
}

/// Duration policy for a GAS `GameplayEffect` triggered by an elemental reaction.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReactionEffectDuration {
    #[default]
    Instant,
    Duration,
    Infinite,
}

impl ReactionEffectDuration {
    pub const ALL: [ReactionEffectDuration; 3] = [
        ReactionEffectDuration::Instant,
        ReactionEffectDuration::Duration,
        ReactionEffectDuration::Infinite,
    ];
}

/// Attribute modifier operation for a GAS `GameplayEffect` triggered by an elemental reaction.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReactionModifierOp {
    #[default]
    Add,
    Multiply,
    Divide,
    Override,
}

impl ReactionModifierOp {
    pub const ALL: [ReactionModifierOp; 4] = [
        ReactionModifierOp::Add,
        ReactionModifierOp::Multiply,
        ReactionModifierOp::Divide,
        ReactionModifierOp::Override,
    ];

    pub const fn to_gas_op(self) -> engine_gas::ModifierOp {
        match self {
            ReactionModifierOp::Add => engine_gas::ModifierOp::Add,
            ReactionModifierOp::Multiply => engine_gas::ModifierOp::Multiply,
            ReactionModifierOp::Divide => engine_gas::ModifierOp::Divide,
            ReactionModifierOp::Override => engine_gas::ModifierOp::Override,
        }
    }

    pub const fn symbol(self) -> &'static str {
        match self {
            ReactionModifierOp::Add => "+",
            ReactionModifierOp::Multiply => "×",
            ReactionModifierOp::Divide => "÷",
            ReactionModifierOp::Override => "=",
        }
    }
}

/// Data-driven override entry for a single ordered `(target, applied)` cell in the 7×7 reaction matrix.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MatrixOverrideRule {
    pub target: ElementType,
    pub applied: ElementType,
    pub reaction: ReactionKind,
}

fn default_gas_duration() -> f32 {
    4.0
}
fn default_one_u32() -> u32 {
    1
}
fn default_gas_attr() -> String {
    "Health".to_string()
}
fn default_gas_aoe_radius() -> f32 {
    3.0
}
fn default_flash_tint() -> [u8; 3] {
    [255, 220, 160]
}
fn default_flash_emissive() -> f32 {
    0.85
}
fn default_wind_impulse_radius() -> f32 {
    4.0
}
fn default_shake_dur() -> f32 {
    0.22
}
fn default_shake_freq() -> f32 {
    24.0
}
fn default_rumble_dur() -> f32 {
    0.18
}

/// GAS-style unified reaction gameplay effect + multi-modal presentation spec for a `ReactionKind`.
/// Authored inside `res://data/element_skills.ron` via Studio's Elemental GAS Workbench.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReactionSpec {
    // ── 1. GAS Trigger & Core Reaction Rules ──
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Per-entity anti-reentry cooldown (seconds; 0 uses built-in guard where applicable).
    #[serde(default)]
    pub cooldown_sec: f32,
    /// Scales explosion radius, conduct link radius, diffuse leap distance, flourish & burn spread radius.
    #[serde(default = "default_one_f32")]
    pub radius_mul: f32,
    /// Scales status coating / burn / frost / conduct / flourish / temporary patch durations.
    #[serde(default = "default_one_f32")]
    pub duration_mul: f32,
    /// Whether non-solidified targets can be consumed/extinguished by destructive reactions.
    #[serde(default = "default_true")]
    pub consume_target: bool,
    /// Whether chain propagation (Conduct chain, Diffuse embers, Explosion chain, Burn spread) is active.
    #[serde(default = "default_true")]
    pub chain_enabled: bool,
    /// Whether reactions may spawn secondary entities (Steam cloud, Sown grass, Water/Ice patches).
    #[serde(default = "default_true")]
    pub spawn_secondary_entity: bool,
    /// Override lifetime (seconds) for spawned temporary entities (`0.0` = built-in default).
    #[serde(default)]
    pub secondary_lifetime_sec: f32,
    /// GAS target gate: if target has an ASC, it must carry ALL of these tags for the reaction to trigger.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_tags: Vec<String>,
    /// GAS target gate: if target has an ASC carrying ANY of these tags, the reaction is blocked.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_tags: Vec<String>,

    // ── 2. GAS GameplayEffect, Attributes & Tags ──
    #[serde(default)]
    pub gas_effect_enabled: bool,
    #[serde(default)]
    pub gas_duration_policy: ReactionEffectDuration,
    #[serde(default = "default_gas_duration")]
    pub gas_duration_sec: f32,
    /// Periodic tick interval in seconds (`0.0` = continuous modifier, `> 0.0` = periodic DoT/HoT).
    #[serde(default)]
    pub gas_period_sec: f32,
    #[serde(default = "default_one_u32")]
    pub gas_max_stacks: u32,
    /// Target GAS attribute modified (e.g. `Health`, `ElementIntegrity`, `MoveSpeed`, `Mana`, `Armor`).
    #[serde(default = "default_gas_attr")]
    pub gas_attribute: String,
    #[serde(default)]
    pub gas_modifier_op: ReactionModifierOp,
    #[serde(default)]
    pub gas_magnitude: f32,
    /// Whether to also apply this GAS GameplayEffect to nearby entities with `AbilitySystemComp`.
    #[serde(default)]
    pub gas_apply_aoe: bool,
    #[serde(default = "default_gas_aoe_radius")]
    pub gas_aoe_radius: f32,
    /// Additional GameplayTags granted while the custom reaction GameplayEffect is active.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gas_granted_tags: Vec<String>,
    /// GameplayCue tag emitted to Luau cue handlers and Audio cue routing (empty = canonical `Cue.Element.Reaction.*`).
    #[serde(default)]
    pub gas_cue_tag: String,
    /// GameplayEvent tag emitted to Luau `on_event` / `AbilityTask.wait_event` (empty = `Event.Element.Reaction`).
    #[serde(default)]
    pub gas_event_tag: String,

    // ── 3. Visual Presentation (VFX / Lightning / Debris / Material) ──
    #[serde(default = "default_true")]
    pub vfx_enabled: bool,
    /// Built-in `engine-vfx` recipe name (e.g. `blast_fireball`, `chem_steam_burst`) or `res://vfx/*.vfx.ron`.
    #[serde(default)]
    pub vfx_recipe: String,
    #[serde(default = "default_one_f32")]
    pub vfx_scale: f32,
    #[serde(default)]
    pub vfx_offset_y: f32,
    /// Spawn procedural 3D jagged lightning bolts (`VfxSimulator::spawn_lightning_bolt`).
    #[serde(default)]
    pub spawn_lightning_arcs: bool,
    /// Spawn physical bouncing voxel micro-debris chunks (`VfxSimulator::spawn_micro_debris`).
    #[serde(default)]
    pub debris_count: u8,
    /// Override/boost target entity `PixelMaterialComp` tint & emissive glow on reaction.
    #[serde(default)]
    pub material_flash_enabled: bool,
    #[serde(default = "default_flash_tint")]
    pub material_tint: [u8; 3],
    #[serde(default = "default_flash_emissive")]
    pub material_emissive_intensity: f32,

    // ── 4. Physics / Audio / Camera Shake / Haptics / Script Hook ──
    /// Radial physics & MPM blast impulse strength (`0.0` = none).
    #[serde(default)]
    pub blast_strength: f32,
    #[serde(default = "default_explosion_radius")]
    pub blast_radius: f32,
    /// Physical bouncing ember sparks spawned into `PhysicsWorld::particles`.
    #[serde(default)]
    pub spark_count: u8,
    /// Shallow flowing water volume poured into `PhysicsWorld::water_flow` (`0.0` = none).
    #[serde(default)]
    pub water_splash_volume: f32,
    /// Transient 3D wind field burst injected into `WindFieldState` (`0.0` = none).
    #[serde(default)]
    pub wind_impulse_strength: f32,
    #[serde(default = "default_wind_impulse_radius")]
    pub wind_impulse_radius: f32,
    /// Spatial audio event posted via `AudioEngine::post_event` (Wwise / Native SoundBank).
    #[serde(default)]
    pub audio_event: String,
    /// Direct spatial audio file URI played via `AudioEngine::play_file` (e.g. `res://audio/sfx/boom.wav`).
    #[serde(default)]
    pub audio_file: String,
    #[serde(default = "default_one_f32")]
    pub audio_volume: f32,
    /// Camera shake trauma amplitude (`0.0` = disabled).
    #[serde(default)]
    pub camera_shake_amp: f32,
    #[serde(default = "default_shake_dur")]
    pub camera_shake_dur: f32,
    #[serde(default = "default_shake_freq")]
    pub camera_shake_freq: f32,
    /// Gamepad dual-motor rumble (`0.0..=1.0`).
    #[serde(default)]
    pub rumble_low: f32,
    #[serde(default)]
    pub rumble_high: f32,
    #[serde(default = "default_rumble_dur")]
    pub rumble_dur: f32,
    /// Optional custom script callback hook tag forwarded inside `GameplayCueEvent` & `GameplayEvent` payloads.
    #[serde(default)]
    pub script_hook_tag: String,
}

impl Default for ReactionSpec {
    fn default() -> Self {
        Self::default_for(ReactionKind::None)
    }
}

impl ReactionSpec {
    /// Built-in canonical reaction effect & presentation spec for each `ReactionKind`.
    pub fn default_for(kind: ReactionKind) -> Self {
        let mut s = Self {
            enabled: true,
            cooldown_sec: 0.0,
            radius_mul: 1.0,
            duration_mul: 1.0,
            consume_target: true,
            chain_enabled: true,
            spawn_secondary_entity: true,
            secondary_lifetime_sec: 0.0,
            required_tags: Vec::new(),
            blocked_tags: Vec::new(),
            gas_effect_enabled: false,
            gas_duration_policy: ReactionEffectDuration::Instant,
            gas_duration_sec: 4.0,
            gas_period_sec: 0.0,
            gas_max_stacks: 1,
            gas_attribute: "Health".into(),
            gas_modifier_op: ReactionModifierOp::Add,
            gas_magnitude: 0.0,
            gas_apply_aoe: false,
            gas_aoe_radius: 3.0,
            gas_granted_tags: Vec::new(),
            gas_cue_tag: kind.cue_tag().into(),
            gas_event_tag: "Event.Element.Reaction".into(),
            vfx_enabled: !kind.is_none(),
            vfx_recipe: String::new(),
            vfx_scale: 1.0,
            vfx_offset_y: 0.12,
            spawn_lightning_arcs: false,
            debris_count: 0,
            material_flash_enabled: false,
            material_tint: kind.color_rgb(),
            material_emissive_intensity: 0.9,
            blast_strength: 0.0,
            blast_radius: 3.6,
            spark_count: 0,
            water_splash_volume: 0.0,
            wind_impulse_strength: 0.0,
            wind_impulse_radius: 4.0,
            audio_event: String::new(),
            audio_file: String::new(),
            audio_volume: 1.0,
            camera_shake_amp: 0.0,
            camera_shake_dur: 0.22,
            camera_shake_freq: 24.0,
            rumble_low: 0.0,
            rumble_high: 0.0,
            rumble_dur: 0.18,
            script_hook_tag: String::new(),
        };

        match kind {
            ReactionKind::None => {
                s.vfx_enabled = false;
            }
            ReactionKind::Explode => {
                s.cooldown_sec = 0.35;
                s.gas_effect_enabled = true;
                s.gas_duration_policy = ReactionEffectDuration::Instant;
                s.gas_attribute = "Health".into();
                s.gas_modifier_op = ReactionModifierOp::Add;
                s.gas_magnitude = -35.0;
                s.gas_apply_aoe = true;
                s.gas_aoe_radius = 3.6;
                s.vfx_recipe = "blast_fireball".into();
                s.vfx_scale = 1.65;
                s.spawn_lightning_arcs = true;
                s.debris_count = 14;
                s.blast_strength = 12.0;
                s.blast_radius = 3.6;
                s.spark_count = 12;
                s.wind_impulse_strength = 10.5;
                s.wind_impulse_radius = 5.2;
                s.camera_shake_amp = 0.24;
                s.camera_shake_dur = 0.28;
                s.camera_shake_freq = 28.0;
                s.rumble_low = 0.85;
                s.rumble_high = 0.55;
                s.rumble_dur = 0.24;
            }
            ReactionKind::BurnLevel1 => {
                s.gas_effect_enabled = true;
                s.gas_duration_policy = ReactionEffectDuration::Duration;
                s.gas_duration_sec = 6.0;
                s.gas_period_sec = 0.5;
                s.gas_attribute = "Health".into();
                s.gas_modifier_op = ReactionModifierOp::Add;
                s.gas_magnitude = -4.0;
                s.gas_granted_tags = vec!["State.Debuff.Burn".into()];
                s.vfx_recipe = "fire_ember".into();
                s.vfx_scale = 0.95;
                s.spark_count = 4;
            }
            ReactionKind::BurnLevel2 => {
                s.gas_effect_enabled = true;
                s.gas_duration_policy = ReactionEffectDuration::Duration;
                s.gas_duration_sec = 6.0;
                s.gas_period_sec = 0.5;
                s.gas_attribute = "Health".into();
                s.gas_modifier_op = ReactionModifierOp::Add;
                s.gas_magnitude = -9.0;
                s.gas_granted_tags = vec!["State.Debuff.Burn".into()];
                s.vfx_recipe = "chem_flame_plume".into();
                s.vfx_scale = 1.35;
                s.spark_count = 8;
                s.wind_impulse_strength = 2.8;
                s.wind_impulse_radius = 3.0;
                s.camera_shake_amp = 0.06;
                s.camera_shake_dur = 0.14;
            }
            ReactionKind::Diffuse => {
                s.cooldown_sec = 0.45;
                s.vfx_recipe = "chem_flame_plume".into();
                s.vfx_scale = 1.3;
                s.spark_count = 8;
                s.wind_impulse_strength = 6.5;
                s.wind_impulse_radius = 5.0;
                s.camera_shake_amp = 0.05;
                s.camera_shake_dur = 0.16;
            }
            ReactionKind::Conduct => {
                s.cooldown_sec = 0.60;
                s.gas_effect_enabled = true;
                s.gas_duration_policy = ReactionEffectDuration::Duration;
                s.gas_duration_sec = 3.5;
                s.gas_period_sec = 0.5;
                s.gas_attribute = "Health".into();
                s.gas_modifier_op = ReactionModifierOp::Add;
                s.gas_magnitude = -6.0;
                s.gas_granted_tags = vec!["State.Debuff.Shocked".into()];
                s.vfx_recipe = "chem_electric_burst".into();
                s.vfx_scale = 1.15;
                s.spawn_lightning_arcs = true;
                s.camera_shake_amp = 0.05;
                s.camera_shake_dur = 0.14;
                s.rumble_low = 0.25;
                s.rumble_high = 0.65;
                s.rumble_dur = 0.14;
            }
            ReactionKind::Evaporate => {
                s.secondary_lifetime_sec = 4.2;
                s.vfx_recipe = "chem_steam_burst".into();
                s.vfx_scale = 1.15;
                s.wind_impulse_strength = 2.6;
                s.wind_impulse_radius = 2.8;
            }
            ReactionKind::Extinguish => {
                s.vfx_recipe = "dust_puff".into();
                s.vfx_scale = 1.0;
                s.wind_impulse_strength = 1.6;
                s.wind_impulse_radius = 2.4;
            }
            ReactionKind::Frost => {
                s.gas_effect_enabled = true;
                s.gas_duration_policy = ReactionEffectDuration::Duration;
                s.gas_duration_sec = 7.0;
                s.gas_attribute = "MoveSpeed".into();
                s.gas_modifier_op = ReactionModifierOp::Multiply;
                s.gas_magnitude = 0.65;
                s.gas_granted_tags = vec!["State.Debuff.Frosted".into()];
                s.vfx_recipe = "chem_frost_shatter".into();
                s.vfx_scale = 0.95;
                s.debris_count = 4;
            }
            ReactionKind::Freeze => {
                s.secondary_lifetime_sec = 16.0;
                s.gas_effect_enabled = true;
                s.gas_duration_policy = ReactionEffectDuration::Duration;
                s.gas_duration_sec = 4.5;
                s.gas_attribute = "MoveSpeed".into();
                s.gas_modifier_op = ReactionModifierOp::Multiply;
                s.gas_magnitude = 0.15;
                s.gas_granted_tags = vec!["State.Debuff.Frozen".into()];
                s.vfx_recipe = "chem_frost_shatter".into();
                s.vfx_scale = 1.25;
                s.debris_count = 8;
                s.camera_shake_amp = 0.04;
                s.camera_shake_dur = 0.12;
            }
            ReactionKind::Liquefy => {
                s.secondary_lifetime_sec = 8.0;
                s.vfx_recipe = "water_splash".into();
                s.vfx_scale = 1.05;
                s.water_splash_volume = 0.24;
            }
            ReactionKind::LiquefyAndExtinguish => {
                s.secondary_lifetime_sec = 12.0;
                s.vfx_recipe = "chem_steam_burst".into();
                s.vfx_scale = 1.1;
                s.water_splash_volume = 0.18;
            }
            ReactionKind::Flourish => {
                s.gas_effect_enabled = true;
                s.gas_duration_policy = ReactionEffectDuration::Duration;
                s.gas_duration_sec = 6.0;
                s.gas_period_sec = 1.0;
                s.gas_attribute = "Health".into();
                s.gas_modifier_op = ReactionModifierOp::Add;
                s.gas_magnitude = 5.0;
                s.gas_granted_tags = vec!["State.Buff.Flourishing".into()];
                s.vfx_recipe = "wind_leaves".into();
                s.vfx_scale = 1.1;
                s.material_emissive_intensity = 1.1;
            }
            ReactionKind::Sow => {
                s.vfx_recipe = "wind_leaves".into();
                s.vfx_scale = 0.85;
                s.debris_count = 4;
            }
        }
        s
    }

    pub fn sanitize(&mut self) {
        self.cooldown_sec = self.cooldown_sec.clamp(0.0, 30.0);
        self.radius_mul = self.radius_mul.clamp(0.1, 5.0);
        self.duration_mul = self.duration_mul.clamp(0.1, 10.0);
        self.secondary_lifetime_sec = self.secondary_lifetime_sec.clamp(0.0, 120.0);
        self.gas_duration_sec = self.gas_duration_sec.clamp(0.1, 300.0);
        self.gas_period_sec = self.gas_period_sec.clamp(0.0, 60.0);
        self.gas_max_stacks = self.gas_max_stacks.clamp(1, 99);
        self.gas_aoe_radius = self.gas_aoe_radius.clamp(0.2, 40.0);
        self.vfx_scale = self.vfx_scale.clamp(0.1, 6.0);
        self.vfx_offset_y = self.vfx_offset_y.clamp(-5.0, 10.0);
        self.debris_count = self.debris_count.min(48);
        self.material_emissive_intensity = self.material_emissive_intensity.clamp(0.0, 5.0);
        self.blast_strength = self.blast_strength.clamp(0.0, 80.0);
        self.blast_radius = self.blast_radius.clamp(0.3, 30.0);
        self.spark_count = self.spark_count.min(48);
        self.water_splash_volume = self.water_splash_volume.clamp(0.0, 2.0);
        self.wind_impulse_strength = self.wind_impulse_strength.clamp(0.0, 40.0);
        self.wind_impulse_radius = self.wind_impulse_radius.clamp(0.3, 30.0);
        self.audio_volume = self.audio_volume.clamp(0.0, 2.0);
        self.camera_shake_amp = self.camera_shake_amp.clamp(0.0, 2.0);
        self.camera_shake_dur = self.camera_shake_dur.clamp(0.0, 5.0);
        self.camera_shake_freq = self.camera_shake_freq.clamp(1.0, 60.0);
        self.rumble_low = self.rumble_low.clamp(0.0, 1.0);
        self.rumble_high = self.rumble_high.clamp(0.0, 1.0);
        self.rumble_dur = self.rumble_dur.clamp(0.0, 3.0);
    }
}

/// Project-supplied elemental skill, projectile & GAS reaction configuration loaded from
/// `res://data/element_skills.ron`.
/// When a project supplies no config file, `engine-element` falls back to canonical defaults.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ElementSkillConfig {
    #[serde(default)]
    pub projectiles: std::collections::HashMap<ElementType, ElementProjectileProfile>,
    #[serde(default)]
    pub dip_feedback: DipFeedbackConfig,
    /// Per-reaction GAS GameplayEffect & multi-modal presentation overrides.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub reactions: std::collections::BTreeMap<ReactionKind, ReactionSpec>,
    /// Optional custom overrides for `(target, applied) -> ReactionKind` in the 7×7 reaction matrix.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matrix_overrides: Vec<MatrixOverrideRule>,
}

impl ElementSkillConfig {
    pub fn from_ron_str(src: &str) -> Result<Self, String> {
        let mut cfg = ron::from_str::<Self>(src)
            .map_err(|e| format!("Failed to parse element_skills.ron: {e}"))?;
        for spec in cfg.reactions.values_mut() {
            spec.sanitize();
        }
        Ok(cfg)
    }

    pub fn to_ron_pretty(&self) -> Result<String, String> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(6)
            .separate_tuple_members(true)
            .enumerate_arrays(false);
        ron::ser::to_string_pretty(self, pretty)
            .map_err(|e| format!("Failed to serialize element_skills.ron: {e}"))
    }

    pub fn profile_for(&self, elem: ElementType) -> ElementProjectileProfile {
        self.projectiles.get(&elem).cloned().unwrap_or_default()
    }

    /// Resolve effective `ReactionSpec` for `kind` (authored override or built-in default).
    pub fn reaction_spec(&self, kind: ReactionKind) -> ReactionSpec {
        self.reactions
            .get(&kind)
            .cloned()
            .unwrap_or_else(|| ReactionSpec::default_for(kind))
    }

    /// Get a mutable `ReactionSpec` for editing (inserts canonical default if not yet customized).
    pub fn reaction_spec_mut(&mut self, kind: ReactionKind) -> &mut ReactionSpec {
        self.reactions
            .entry(kind)
            .or_insert_with(|| ReactionSpec::default_for(kind))
    }

    /// Reset a single reaction's spec back to canonical built-in defaults.
    pub fn reset_reaction_spec(&mut self, kind: ReactionKind) {
        self.reactions.remove(&kind);
    }

    /// True if `kind` has an explicit authored override differing from `ReactionSpec::default_for`.
    pub fn is_reaction_customized(&self, kind: ReactionKind) -> bool {
        self.reactions
            .get(&kind)
            .map(|s| *s != ReactionSpec::default_for(kind))
            .unwrap_or(false)
    }

    /// Resolve `(target, applied) -> ReactionKind` honoring any user `matrix_overrides`.
    pub fn resolve_matrix(&self, target: ElementType, applied: ElementType) -> ReactionKind {
        if let Some(rule) = self
            .matrix_overrides
            .iter()
            .find(|r| r.target == target && r.applied == applied)
        {
            return rule.reaction;
        }
        crate::matrix::resolve_reaction(target, applied)
    }

    /// Override a single `(target, applied)` matrix rule (clears override if matching canonical default).
    pub fn set_matrix_override(
        &mut self,
        target: ElementType,
        applied: ElementType,
        reaction: ReactionKind,
    ) {
        let canonical = crate::matrix::resolve_reaction(target, applied);
        self.matrix_overrides
            .retain(|r| !(r.target == target && r.applied == applied));
        if reaction != canonical {
            self.matrix_overrides.push(MatrixOverrideRule {
                target,
                applied,
                reaction,
            });
        }
    }

    /// True if `(target, applied)` differs from the canonical built-in 7×7 matrix.
    pub fn is_matrix_overridden(&self, target: ElementType, applied: ElementType) -> bool {
        self.matrix_overrides
            .iter()
            .any(|r| r.target == target && r.applied == applied)
    }
}

/// Structured audit record of a triggered elemental reaction (displayed in Studio's Element Debugger & Luau HUD).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReactionEventRecord {
    pub seq: u64,
    pub time_sec: f32,
    pub target_entity: EntityId,
    pub target_name: String,
    pub source_entity: Option<EntityId>,
    pub target_element: ElementType,
    pub applied_element: ElementType,
    pub slot: ReactionSlot,
    pub reaction: ReactionKind,
    pub world_pos: [f32; 3],
    pub target_solidified: bool,
    pub detail: String,
    /// Compact trace of dispatched GAS & multi-modal presentation hooks (VFX, GAS GE, Blast, Audio, Shake, etc.).
    #[serde(default)]
    pub presentation_summary: String,
}

/// Cached rest transform captured at Play start so procedural Wind sway on `Light` objects
/// never accumulates drift and always animates cleanly around the authored pose.
#[derive(Copy, Clone, Debug)]
pub struct WindRestPose {
    pub pos: Vec3,
    pub rot_deg: [f32; 3],
    pub rot_quat: Quat,
    pub scale: [f32; 3],
    pub phase_seed: f32,
}
