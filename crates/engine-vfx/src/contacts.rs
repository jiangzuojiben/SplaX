//! Material Contact Response Matrix (`.contacts.ron`) & 3-Tier Contact Marks.
//! Eliminates repetitive gameplay glue code by mapping `(SurfaceA × SurfaceB × ContactKind)`
//! to VFX recipes, Contact Marks, Wwise Surface Audio, and Gamepad Rumble.

use engine_curve::Curve1D;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContactKind {
    Footstep,
    Land,
    #[default]
    Impact,
    Scrape,
    Slash,
    ProjectileHit,
    Fracture,
    ChemReaction,
}

impl ContactKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "footstep" | "step" => Some(Self::Footstep),
            "land" | "landing" => Some(Self::Land),
            "impact" | "hit" => Some(Self::Impact),
            "scrape" | "slide" => Some(Self::Scrape),
            "slash" | "cut" => Some(Self::Slash),
            "projectile_hit" | "projectile" => Some(Self::ProjectileHit),
            "fracture" | "break" | "blast" => Some(Self::Fracture),
            "chem_reaction" | "chem" => Some(Self::ChemReaction),
            _ => None,
        }
    }
}

/// 3-Tier Contact Mark delivery (`3A`):
/// - `TerrainTrail`: routes into GPU `GpuTerrainTrails` (footprints/ripples on terrain).
/// - `TransientSplat`: ring-buffered zero-rebake surface-aligned splat decal with TTL fade (default).
/// - `PersistentPaint`: opt-in permanent `SplatPaintLayerComp` projection decal via incremental GPU slice upload.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContactMarkTier {
    TerrainTrail,
    #[default]
    TransientSplat,
    PersistentPaint,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactMarkDef {
    #[serde(default)]
    pub tier: ContactMarkTier,
    #[serde(default = "default_mark_radius")]
    pub radius: f32,
    #[serde(default = "default_mark_color")]
    pub color: [u8; 3],
    #[serde(default = "default_mark_ttl")]
    pub ttl_sec: f32,
    #[serde(default = "default_mark_splats")]
    pub splat_count: u8,
    /// Optional streak aspect ratio (`> 1.0` produces sword scratches / skid marks).
    #[serde(default = "default_mark_aspect")]
    pub streak_aspect: f32,
}

fn default_mark_radius() -> f32 {
    0.22
}
fn default_mark_color() -> [u8; 3] {
    [42, 38, 36]
}
fn default_mark_ttl() -> f32 {
    8.0
}
fn default_mark_splats() -> u8 {
    10
}
fn default_mark_aspect() -> f32 {
    1.0
}

impl Default for ContactMarkDef {
    fn default() -> Self {
        Self {
            tier: ContactMarkTier::TransientSplat,
            radius: default_mark_radius(),
            color: default_mark_color(),
            ttl_sec: default_mark_ttl(),
            splat_count: default_mark_splats(),
            streak_aspect: default_mark_aspect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactRule {
    /// Canonical lowercase surface tag or wildcard `"*"`.
    pub surface_a: String,
    /// Canonical lowercase surface tag or wildcard `"*"`.
    pub surface_b: String,
    pub kind: ContactKind,
    #[serde(default)]
    pub min_impulse: f32,
    #[serde(default = "default_max_impulse")]
    pub max_impulse: f32,
    #[serde(default = "default_cooldown")]
    pub cooldown_sec: f32,
    #[serde(default)]
    pub intensity_curve: Curve1D,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vfx_recipe: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact_mark: Option<ContactMarkDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_event: Option<String>,
    #[serde(default = "default_surface_switch")]
    pub surface_switch_group: String,
    /// `[low_freq, high_freq, duration_sec]` dual-motor gamepad rumble scaled by intensity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rumble: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gameplay_cue: Option<String>,
}

fn default_max_impulse() -> f32 {
    10.0
}
fn default_cooldown() -> f32 {
    0.05
}
fn default_surface_switch() -> String {
    "Surface".into()
}

/// Incoming physical contact event emitted by KCC, AnimNotify, Destruct, Chemistry, GAS, or Luau.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactEvent {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub surface_a: String,
    pub surface_b: String,
    pub kind: ContactKind,
    #[serde(default = "default_impulse")]
    pub impulse: f32,
    #[serde(default)]
    pub entity_a: Option<u64>,
    #[serde(default)]
    pub entity_b: Option<u64>,
    #[serde(default)]
    pub player_index: Option<u8>,
}

fn default_impulse() -> f32 {
    5.0
}

/// Resolved multi-modal feedback plan ready for `EngineHost` dispatch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactResponsePlan {
    pub matched_rule_index: usize,
    pub surface_a: String,
    pub surface_b: String,
    pub kind: ContactKind,
    pub intensity: f32,
    pub vfx_recipe: Option<String>,
    pub contact_mark: Option<ContactMarkDef>,
    pub audio_event: Option<String>,
    pub surface_switch_group: String,
    pub surface_switch_state: String,
    pub rumble: Option<[f32; 3]>,
    pub gameplay_cue: Option<String>,
}

/// Authored `.contacts.ron` Material Contact Response Matrix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactMatrixAsset {
    pub name: String,
    #[serde(default)]
    pub rules: Vec<ContactRule>,
}

impl Default for ContactMatrixAsset {
    fn default() -> Self {
        Self::default_gameplay_matrix()
    }
}

impl ContactMatrixAsset {
    pub fn to_ron_pretty(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize ContactMatrixAsset: {e}"))
    }

    pub fn from_ron(src: &str) -> Result<Self, String> {
        ron::from_str(src).map_err(|e| format!("Failed to parse ContactMatrixAsset RON: {e}"))
    }

    /// Resolve the highest-specificity symmetric rule matching `(surface_a, surface_b, kind)`.
    pub fn resolve(&self, ev: &ContactEvent) -> Option<ContactResponsePlan> {
        let sa = ev.surface_a.trim().to_ascii_lowercase();
        let sb = ev.surface_b.trim().to_ascii_lowercase();
        let imp = if ev.impulse.is_finite() {
            ev.impulse.max(0.0)
        } else {
            0.0
        };

        let mut best: Option<(u8, usize, &ContactRule)> = None;
        for (idx, rule) in self.rules.iter().enumerate() {
            if rule.kind != ev.kind || imp < rule.min_impulse {
                continue;
            }
            let ra = rule.surface_a.trim().to_ascii_lowercase();
            let rb = rule.surface_b.trim().to_ascii_lowercase();

            // Check both (sa, sb) and symmetric (sb, sa)
            let score_direct = pair_specificity(&ra, &rb, &sa, &sb);
            let score_swap = pair_specificity(&ra, &rb, &sb, &sa);
            let score = score_direct.max(score_swap);
            if score == 0 {
                continue;
            }
            if best.map(|(bs, _, _)| score > bs).unwrap_or(true) {
                best = Some((score, idx, rule));
            }
        }

        let (_, idx, rule) = best?;
        let denom = (rule.max_impulse - rule.min_impulse).max(0.1);
        let raw_t = ((imp - rule.min_impulse) / denom).clamp(0.0, 1.0);
        let intensity = rule.intensity_curve.eval(raw_t).clamp(0.1, 2.0);
        let rumble = rule.rumble.map(|r| {
            [
                (r[0] * intensity).clamp(0.0, 1.0),
                (r[1] * intensity).clamp(0.0, 1.0),
                r[2].clamp(0.02, 1.5),
            ]
        });

        Some(ContactResponsePlan {
            matched_rule_index: idx,
            surface_a: sa,
            surface_b: sb.clone(),
            kind: ev.kind,
            intensity,
            vfx_recipe: rule.vfx_recipe.clone(),
            contact_mark: rule.contact_mark.clone(),
            audio_event: rule.audio_event.clone(),
            surface_switch_group: rule.surface_switch_group.clone(),
            surface_switch_state: title_case_surface(&sb),
            rumble,
            gameplay_cue: rule.gameplay_cue.clone(),
        })
    }

    pub fn default_gameplay_matrix() -> Self {
        let ramp = Curve1D::linear(0.35, 1.0);
        Self {
            name: "DefaultSplaXContacts".into(),
            rules: vec![
                // 1. Metal x Stone Slash/Impact -> Golden Sparks + Scratch Mark + Surface Audio + Crisp Rumble
                ContactRule {
                    surface_a: "metal".into(),
                    surface_b: "stone".into(),
                    kind: ContactKind::Slash,
                    min_impulse: 0.5,
                    max_impulse: 8.0,
                    cooldown_sec: 0.04,
                    intensity_curve: ramp.clone(),
                    vfx_recipe: Some("metal_sparks".into()),
                    contact_mark: Some(ContactMarkDef {
                        tier: ContactMarkTier::TransientSplat,
                        radius: 0.24,
                        color: [48, 44, 42],
                        ttl_sec: 12.0,
                        splat_count: 14,
                        streak_aspect: 3.2,
                    }),
                    audio_event: Some("Play_Impact_Metal_Stone".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.35, 0.78, 0.14]),
                    gameplay_cue: None,
                },
                ContactRule {
                    surface_a: "metal".into(),
                    surface_b: "stone".into(),
                    kind: ContactKind::Impact,
                    min_impulse: 0.5,
                    max_impulse: 10.0,
                    cooldown_sec: 0.05,
                    intensity_curve: ramp.clone(),
                    vfx_recipe: Some("metal_sparks".into()),
                    contact_mark: Some(ContactMarkDef {
                        tier: ContactMarkTier::TransientSplat,
                        radius: 0.26,
                        color: [38, 36, 36],
                        ttl_sec: 12.0,
                        splat_count: 12,
                        streak_aspect: 2.4,
                    }),
                    audio_event: Some("Play_Impact_Metal_Stone".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.45, 0.85, 0.16]),
                    gameplay_cue: None,
                },
                // 2. Metal x Wood Slash -> Wood Splinters + Gouge Mark
                ContactRule {
                    surface_a: "metal".into(),
                    surface_b: "wood".into(),
                    kind: ContactKind::Slash,
                    min_impulse: 0.5,
                    max_impulse: 8.0,
                    cooldown_sec: 0.04,
                    intensity_curve: ramp.clone(),
                    vfx_recipe: Some("wood_splinters".into()),
                    contact_mark: Some(ContactMarkDef {
                        tier: ContactMarkTier::TransientSplat,
                        radius: 0.22,
                        color: [66, 44, 28],
                        ttl_sec: 10.0,
                        splat_count: 10,
                        streak_aspect: 2.8,
                    }),
                    audio_event: Some("Play_Impact_Wood".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.30, 0.55, 0.11]),
                    gameplay_cue: None,
                },
                // 3. Water Footstep / Land -> Water Splash + Terrain Ripple + Water Audio
                ContactRule {
                    surface_a: "*".into(),
                    surface_b: "water".into(),
                    kind: ContactKind::Footstep,
                    min_impulse: 0.1,
                    max_impulse: 6.0,
                    cooldown_sec: 0.08,
                    intensity_curve: ramp.clone(),
                    vfx_recipe: Some("water_splash".into()),
                    contact_mark: Some(ContactMarkDef {
                        tier: ContactMarkTier::TerrainTrail,
                        radius: 0.45,
                        color: [160, 225, 255],
                        ttl_sec: 3.0,
                        splat_count: 6,
                        streak_aspect: 1.0,
                    }),
                    audio_event: Some("Play_Footstep".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.12, 0.22, 0.06]),
                    gameplay_cue: None,
                },
                // 4. Generic Footstep / Land -> Dust Puff + Terrain Trail / Footprint
                ContactRule {
                    surface_a: "*".into(),
                    surface_b: "*".into(),
                    kind: ContactKind::Footstep,
                    min_impulse: 0.1,
                    max_impulse: 6.0,
                    cooldown_sec: 0.08,
                    intensity_curve: ramp.clone(),
                    vfx_recipe: Some("dust_puff".into()),
                    contact_mark: Some(ContactMarkDef {
                        tier: ContactMarkTier::TerrainTrail,
                        radius: 0.35,
                        color: [90, 82, 74],
                        ttl_sec: 5.0,
                        splat_count: 6,
                        streak_aspect: 1.0,
                    }),
                    audio_event: Some("Play_Footstep".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: None,
                    gameplay_cue: None,
                },
                ContactRule {
                    surface_a: "*".into(),
                    surface_b: "*".into(),
                    kind: ContactKind::Land,
                    min_impulse: 1.5,
                    max_impulse: 12.0,
                    cooldown_sec: 0.1,
                    intensity_curve: ramp.clone(),
                    vfx_recipe: Some("dust_puff".into()),
                    contact_mark: Some(ContactMarkDef {
                        tier: ContactMarkTier::TransientSplat,
                        radius: 0.38,
                        color: [56, 52, 48],
                        ttl_sec: 8.0,
                        splat_count: 10,
                        streak_aspect: 1.0,
                    }),
                    audio_event: Some("Play_Land".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.45, 0.35, 0.14]),
                    gameplay_cue: None,
                },
                // Loose snow has its own powder burst. Avoid a second, dirt-coloured
                // impact and persistent dark crater under a character's feet.
                ContactRule {
                    surface_a: "*".into(),
                    surface_b: "powder_snow".into(),
                    kind: ContactKind::Land,
                    min_impulse: 1.5,
                    max_impulse: 12.0,
                    cooldown_sec: 0.1,
                    intensity_curve: ramp.clone(),
                    vfx_recipe: None,
                    contact_mark: None,
                    audio_event: Some("Play_Land".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.2, 0.16, 0.08]),
                    gameplay_cue: None,
                },
                // 5. Fracture / Explosion -> Scorch Mark + Embers + Heavy Rumble
                ContactRule {
                    surface_a: "*".into(),
                    surface_b: "*".into(),
                    kind: ContactKind::Fracture,
                    min_impulse: 0.5,
                    max_impulse: 15.0,
                    cooldown_sec: 0.05,
                    intensity_curve: ramp,
                    vfx_recipe: Some("metal_sparks".into()),
                    contact_mark: Some(ContactMarkDef {
                        tier: ContactMarkTier::TransientSplat,
                        radius: 0.55,
                        color: [28, 24, 24],
                        ttl_sec: 16.0,
                        splat_count: 16,
                        streak_aspect: 1.2,
                    }),
                    audio_event: Some("Play_Destruct_Blast".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.85, 0.65, 0.25]),
                    gameplay_cue: None,
                },
            ],
        }
    }
}

fn pair_specificity(ra: &str, rb: &str, sa: &str, sb: &str) -> u8 {
    let a_exact = ra == sa;
    let a_wild = ra == "*";
    let b_exact = rb == sb;
    let b_wild = rb == "*";
    if a_exact && b_exact {
        4
    } else if (a_exact && b_wild) || (a_wild && b_exact) {
        2
    } else if a_wild && b_wild {
        1
    } else {
        0
    }
}

fn title_case_surface(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => "Stone".into(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}
