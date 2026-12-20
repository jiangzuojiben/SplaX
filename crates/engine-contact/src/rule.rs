//! Contact rules, 3-tier contact mark definitions, cooldown scopes, events, and response plans.

use crate::kind::ContactKind;
use engine_curve::Curve1D;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// 3-Tier Contact Mark delivery (`3A`):
/// - `TerrainTrail`: routes into GPU `GpuTerrainTrails` (footprints/ripples/press on terrain).
/// - `TransientSplat`: ring-buffered zero-rebake surface-aligned splat decal with TTL fade (default).
/// - `PersistentPaint`: opt-in Play-mode incremental `SplatPaintLayerComp` color/material decal (falls back to `TransientSplat` if target has no paint layer).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContactMarkTier {
    TerrainTrail,
    #[default]
    TransientSplat,
    PersistentPaint,
}

/// Explicit terrain trail channel selector for `ContactMarkTier::TerrainTrail`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrailChannelSpec {
    /// Legacy-compatible automatic inference (`water -> Ripple`, `grass -> Press`, else `Print`).
    #[default]
    Auto,
    Print,
    Press,
    Ripple,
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
    /// Optional explicit GPU terrain trail channel (used when `tier == TerrainTrail`).
    #[serde(default)]
    pub trail_channel: TrailChannelSpec,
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
            trail_channel: TrailChannelSpec::Auto,
        }
    }
}

/// Cooldown isolation scope for a matched `ContactRule`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CooldownScope {
    /// Isolate cooldown per primary actor (`entity_a`), preventing multi-character footsteps from starving each other.
    #[default]
    PerEntity,
    /// Isolate cooldown per `(entity_a, entity_b)` pair.
    PerPair,
    /// Isolate cooldown per quantized 3D spatial grid cell (`cell_size` in centimeters, clamped >= 10 cm).
    SpatialCell { cell_size: u32 },
    /// Legacy global cooldown shared across all entities.
    Global,
}

fn default_true() -> bool {
    true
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
fn is_true(v: &bool) -> bool {
    *v
}
fn is_false(v: &bool) -> bool {
    !*v
}
fn is_default_cooldown_scope(scope: &CooldownScope) -> bool {
    *scope == CooldownScope::PerEntity
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactRule {
    /// Canonical lowercase surface tag, hierarchical tag, or wildcard `"*"`.
    pub surface_a: String,
    /// Canonical lowercase surface tag, hierarchical tag, or wildcard `"*"`.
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
    /// Whether `(surface_a, surface_b)` matches symmetrically (default `true` for legacy compatibility).
    /// Set `false` for directed events like `Slash` or `ProjectileHit` (`actor -> target`).
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub symmetric: bool,
    /// When `true`, winning this rule explicitly suppresses any lower-priority/wildcard response and returns `None`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub suppress: bool,
    /// Cooldown isolation scope (defaults to `PerEntity`).
    #[serde(default, skip_serializing_if = "is_default_cooldown_scope")]
    pub cooldown_scope: CooldownScope,
    /// Optional event tags required for this rule to match (all listed tags must be present on `ContactEvent::tags`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_tags: Vec<String>,
    /// Arbitrary scalar metadata forwarded to GAS / Luau (e.g. `friction_scale`, `sink_depth`, `camera_shake`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_params: BTreeMap<String, f32>,
    /// Arbitrary response tags forwarded to GAS / Luau.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

impl Default for ContactRule {
    fn default() -> Self {
        Self {
            surface_a: "*".into(),
            surface_b: "*".into(),
            kind: ContactKind::Impact,
            min_impulse: 0.0,
            max_impulse: default_max_impulse(),
            cooldown_sec: default_cooldown(),
            intensity_curve: Curve1D::default(),
            vfx_recipe: None,
            contact_mark: None,
            audio_event: None,
            surface_switch_group: default_surface_switch(),
            rumble: None,
            gameplay_cue: None,
            symmetric: true,
            suppress: false,
            cooldown_scope: CooldownScope::PerEntity,
            required_tags: Vec::new(),
            custom_params: BTreeMap::new(),
            tags: Vec::new(),
        }
    }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangent: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

fn default_impulse() -> f32 {
    5.0
}

impl Default for ContactEvent {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            surface_a: String::new(),
            surface_b: String::new(),
            kind: ContactKind::Impact,
            impulse: default_impulse(),
            entity_a: None,
            entity_b: None,
            player_index: None,
            tangent: None,
            speed: None,
            tags: Vec::new(),
        }
    }
}

/// Resolved multi-modal feedback plan ready for `EngineHost` dispatch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactResponsePlan {
    #[serde(default)]
    pub matched_layer: String,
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
    #[serde(default)]
    pub cooldown_sec: f32,
    #[serde(default)]
    pub cooldown_scope: CooldownScope,
    #[serde(default = "default_true")]
    pub symmetric: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub custom_params: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}
