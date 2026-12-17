use engine_ecs::components::EntityId;
use glam::{Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The 8 base elements in SplaX's elemental reaction system.
///
/// Every scene object and every Gaussian splat carries an `ElementType`
/// (`Default` when unassigned).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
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
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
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
    2.2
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

    /// Re-apply canonical defaults when changing `primary` in the Editor Inspector.
    pub fn set_primary_with_defaults(&mut self, primary: ElementType) {
        self.primary = primary;
        self.weight = primary.default_weight();
        self.combustible = primary.default_combustible();
        self.conductive = primary.default_conductive();
        self.burn_level = primary.native_burn_level();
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
