//! Contact Matrix asset (`.contacts.ron`) and multi-layer `ContactMatrixRegistry` with scoped cooldowns.

use crate::kind::ContactKind;
use crate::rule::{
    ContactEvent, ContactMarkDef, ContactMarkTier, ContactResponsePlan, ContactRule, CooldownScope,
    TrailChannelSpec,
};
use crate::surface::{SurfaceHierarchy, normalize_surface_tag};
use engine_curve::Curve1D;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

pub const LAYER_ENGINE_DEFAULT: &str = "engine_default";
pub const LAYER_PROJECT: &str = "project";
pub const LAYER_SCENE: &str = "scene";
pub const LAYER_RUNTIME: &str = "runtime";

pub const PRIORITY_ENGINE_DEFAULT: i32 = 0;
pub const PRIORITY_PROJECT: i32 = 100;
pub const PRIORITY_SCENE: i32 = 200;
pub const PRIORITY_RUNTIME: i32 = 300;

/// How a mounted `ContactMatrixAsset` layer combines with lower-priority layers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MergeMode {
    /// Merge with lower-priority layers; higher specificity wins, and higher layer priority breaks ties.
    #[default]
    Overlay,
    /// Ignore all layers with lower priority than this layer.
    Replace,
}

/// Check whether a layer ID is reserved for persistent (non-script) layers.
#[inline]
pub fn is_reserved_persistent_layer(id: &str) -> bool {
    let trimmed = id.trim();
    trimmed.eq_ignore_ascii_case(LAYER_ENGINE_DEFAULT)
        || trimmed.eq_ignore_ascii_case(LAYER_PROJECT)
        || trimmed.eq_ignore_ascii_case(LAYER_SCENE)
}

/// Authored `.contacts.ron` Material Contact Response Matrix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactMatrixAsset {
    pub name: String,
    #[serde(default)]
    pub merge_mode: MergeMode,
    /// Optional explicit surface inheritance mappings (`"powder_snow": "snow"`, `"snow": "soft_ground"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub surface_parents: BTreeMap<String, String>,
    /// Optional data-driven `TrailChannelSpec::Auto` surface-to-channel mappings
    /// (e.g. `"water" => Ripple`, `"grass" => Press`), inherited via `surface_parents`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub surface_trail_channels: BTreeMap<String, TrailChannelSpec>,
    /// Optional data-driven fallback surface when a `PixelMaterialComp` has no explicit
    /// `surface_material` and `metallic >= metallic_fallback_threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic_fallback_surface: Option<String>,
    /// Metallic threshold (0..=1) paired with `metallic_fallback_surface` (defaults to `0.65` when surface is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic_fallback_threshold: Option<f32>,
    #[serde(default)]
    pub rules: Vec<ContactRule>,
}

impl Default for ContactMatrixAsset {
    fn default() -> Self {
        Self::empty("Empty")
    }
}

impl ContactMatrixAsset {
    pub fn empty(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            merge_mode: MergeMode::Overlay,
            surface_parents: BTreeMap::new(),
            surface_trail_channels: BTreeMap::new(),
            metallic_fallback_surface: None,
            metallic_fallback_threshold: None,
            rules: Vec::new(),
        }
    }
    pub fn to_ron_pretty(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize ContactMatrixAsset: {e}"))
    }

    pub fn from_ron(src: &str) -> Result<Self, String> {
        ron::from_str(src).map_err(|e| format!("Failed to parse ContactMatrixAsset RON: {e}"))
    }

    /// Resolve the highest-specificity rule inside this standalone matrix asset.
    pub fn resolve(&self, ev: &ContactEvent) -> Option<ContactResponsePlan> {
        let mut hierarchy = SurfaceHierarchy::new();
        hierarchy.merge_from(&self.surface_parents);
        resolve_against_layers(
            &[(self.name.as_str(), 0, &self.rules)],
            &hierarchy,
            ev,
        )
    }

    /// Generic engine physical baseline matrix (zero game-specific surface names).
    pub fn default_gameplay_matrix() -> Self {
        let ramp = Curve1D::linear(0.35, 1.0);
        let mut surface_parents = BTreeMap::new();
        surface_parents.insert("dirt".into(), "ground".into());
        surface_parents.insert("grass".into(), "ground".into());
        surface_parents.insert("mud".into(), "soft_ground".into());
        surface_parents.insert("snow".into(), "soft_ground".into());

        let mut surface_trail_channels = BTreeMap::new();
        surface_trail_channels.insert("water".into(), TrailChannelSpec::Ripple);
        surface_trail_channels.insert("grass".into(), TrailChannelSpec::Press);

        Self {
            name: "DefaultSplaXContacts".into(),
            merge_mode: MergeMode::Overlay,
            surface_parents,
            surface_trail_channels,
            metallic_fallback_surface: Some("metal".into()),
            metallic_fallback_threshold: Some(0.65),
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
                        trail_channel: TrailChannelSpec::Auto,
                    }),
                    audio_event: Some("Play_Impact_Metal_Stone".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.35, 0.78, 0.14]),
                    gameplay_cue: None,
                    ..Default::default()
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
                        trail_channel: TrailChannelSpec::Auto,
                    }),
                    audio_event: Some("Play_Impact_Metal_Stone".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.45, 0.85, 0.16]),
                    gameplay_cue: None,
                    ..Default::default()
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
                        trail_channel: TrailChannelSpec::Auto,
                    }),
                    audio_event: Some("Play_Impact_Wood".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.30, 0.55, 0.11]),
                    gameplay_cue: None,
                    ..Default::default()
                },
                // 3. Water Footstep -> Water Splash + Terrain Ripple + Water Audio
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
                        trail_channel: TrailChannelSpec::Ripple,
                    }),
                    audio_event: Some("Play_Footstep".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.12, 0.22, 0.06]),
                    gameplay_cue: None,
                    ..Default::default()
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
                        trail_channel: TrailChannelSpec::Auto,
                    }),
                    audio_event: Some("Play_Footstep".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: None,
                    gameplay_cue: None,
                    ..Default::default()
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
                        trail_channel: TrailChannelSpec::Auto,
                    }),
                    audio_event: Some("Play_Land".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.45, 0.35, 0.14]),
                    gameplay_cue: None,
                    ..Default::default()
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
                        trail_channel: TrailChannelSpec::Auto,
                    }),
                    audio_event: Some("Play_Destruct_Blast".into()),
                    surface_switch_group: "Surface".into(),
                    rumble: Some([0.85, 0.65, 0.25]),
                    gameplay_cue: None,
                    ..Default::default()
                },
            ],
        }
    }
}

/// One mounted layer inside a `ContactMatrixRegistry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContactMatrixLayer {
    pub id: String,
    pub priority: i32,
    #[serde(default)]
    pub is_runtime: bool,
    pub asset: ContactMatrixAsset,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CooldownScopeKey {
    Global,
    PerEntity(u64),
    PerPair(u64, u64),
    SpatialCell(i32, i32, i32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CooldownKey {
    surface_a: String,
    surface_b: String,
    kind: ContactKind,
    scope: CooldownScopeKey,
}

/// Multi-layer priority stack of `ContactMatrixAsset`s with merged surface inheritance and scoped cooldown tracking.
///
/// Persistent layers (`engine_default`, `project`, `scene`, or any `is_runtime == false` layer)
/// are physically separated from Play-mode runtime layers (`is_runtime == true`) so scripts can
/// never overwrite, mutate, or unmount persistent layers, and `reset_runtime()` restores
/// persistent state verbatim.
#[derive(Clone, Debug)]
pub struct ContactMatrixRegistry {
    persistent_layers: Vec<ContactMatrixLayer>,
    runtime_layers: Vec<ContactMatrixLayer>,
    /// Merged, priority-sorted effective layer cache (`persistent_layers` + `runtime_layers`).
    layers: Vec<ContactMatrixLayer>,
    effective_hierarchy: SurfaceHierarchy,
    effective_trail_channels: BTreeMap<String, TrailChannelSpec>,
    effective_metallic_fallback: Option<(f32, String)>,
    effective_start_idx: usize,
    version: u64,
    cooldowns: HashMap<CooldownKey, f32>,
}

impl Default for ContactMatrixRegistry {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl ContactMatrixRegistry {
    /// Explicit opt-in constructor mounting the built-in starter gameplay preset onto `engine_default`.
    pub fn new_with_defaults() -> Self {
        let mut reg = Self::new_empty();
        reg.mount_layer(
            LAYER_ENGINE_DEFAULT,
            PRIORITY_ENGINE_DEFAULT,
            false,
            ContactMatrixAsset::default_gameplay_matrix(),
        );
        reg
    }

    pub fn new_empty() -> Self {
        Self {
            persistent_layers: Vec::new(),
            runtime_layers: Vec::new(),
            layers: Vec::new(),
            effective_hierarchy: SurfaceHierarchy::new(),
            effective_trail_channels: BTreeMap::new(),
            effective_metallic_fallback: None,
            effective_start_idx: 0,
            version: 1,
            cooldowns: HashMap::new(),
        }
    }

    /// Monotonically increasing revision counter (for version-gated script/Web sidecar sync).
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn layers(&self) -> &[ContactMatrixLayer] {
        &self.layers
    }

    pub fn persistent_layers(&self) -> &[ContactMatrixLayer] {
        &self.persistent_layers
    }

    pub fn runtime_layers(&self) -> &[ContactMatrixLayer] {
        &self.runtime_layers
    }

    pub fn effective_hierarchy(&self) -> &SurfaceHierarchy {
        &self.effective_hierarchy
    }

    /// Resolve a data-driven `TrailChannelSpec` for `surface` (walking `effective_hierarchy`).
    /// Falls back to `TrailChannelSpec::Print` when no layer configures a mapping.
    pub fn resolve_trail_channel(&self, surface: &str) -> TrailChannelSpec {
        for cand in self.effective_hierarchy.expand_chain(surface) {
            if let Some(&ch) = self.effective_trail_channels.get(&cand) {
                if ch != TrailChannelSpec::Auto {
                    return ch;
                }
            }
        }
        TrailChannelSpec::Print
    }

    /// Return the active data-driven metallic fallback `(threshold, surface_name)`, if configured by any active layer.
    pub fn metallic_fallback(&self) -> Option<(f32, &str)> {
        self.effective_metallic_fallback
            .as_ref()
            .map(|(thr, name)| (*thr, name.as_str()))
    }

    pub fn total_active_rules(&self) -> usize {
        self.layers[self.effective_start_idx..]
            .iter()
            .map(|l| l.asset.rules.len())
            .sum()
    }

    fn validate_runtime_layer_id(&self, id: &str) -> Result<String, String> {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return Err("Runtime contact layer ID must not be empty".to_string());
        }
        if is_reserved_persistent_layer(trimmed) {
            return Err(format!(
                "Cannot modify or unmount reserved persistent contact layer '{trimmed}' from runtime scripts"
            ));
        }
        if self
            .persistent_layers
            .iter()
            .any(|l| l.id.eq_ignore_ascii_case(trimmed))
        {
            return Err(format!(
                "Cannot modify or unmount persistent contact layer '{trimmed}' from runtime scripts"
            ));
        }
        Ok(trimmed.to_string())
    }

    /// Checked runtime-only layer mount for scripts (rejects reserved/persistent layer names).
    pub fn try_mount_runtime_layer(
        &mut self,
        id: &str,
        priority: i32,
        asset: ContactMatrixAsset,
    ) -> Result<(), String> {
        let id_str = self.validate_runtime_layer_id(id)?;
        if let Some(existing) = self.runtime_layers.iter_mut().find(|l| l.id == id_str) {
            existing.priority = priority;
            existing.is_runtime = true;
            existing.asset = asset;
        } else {
            self.runtime_layers.push(ContactMatrixLayer {
                id: id_str,
                priority,
                is_runtime: true,
                asset,
            });
        }
        self.rebuild_effective_cache();
        self.version = self.version.saturating_add(1);
        Ok(())
    }

    /// Checked runtime-only layer unmount for scripts (rejects reserved/persistent layer names).
    pub fn try_unmount_runtime_layer(&mut self, id: &str) -> Result<bool, String> {
        let id_str = self.validate_runtime_layer_id(id)?;
        let before = self.runtime_layers.len();
        self.runtime_layers.retain(|l| l.id != id_str);
        if self.runtime_layers.len() != before {
            self.rebuild_effective_cache();
            self.version = self.version.saturating_add(1);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Checked runtime-only rule upsert for scripts (rejects reserved/persistent layer names).
    pub fn try_upsert_runtime_rule(
        &mut self,
        layer_id: &str,
        default_priority: i32,
        rule: ContactRule,
    ) -> Result<(), String> {
        let id_str = self.validate_runtime_layer_id(layer_id)?;
        Self::upsert_rule_in_vec(&mut self.runtime_layers, id_str, default_priority, true, rule);
        self.rebuild_effective_cache();
        self.version = self.version.saturating_add(1);
        Ok(())
    }

    /// Checked runtime-only surface parent registration for scripts (rejects reserved/persistent layer names).
    pub fn try_set_runtime_surface_parent(
        &mut self,
        layer_id: &str,
        default_priority: i32,
        child: impl Into<String>,
        parent: impl Into<String>,
    ) -> Result<(), String> {
        let id_str = self.validate_runtime_layer_id(layer_id)?;
        let c = normalize_surface_tag(&child.into());
        let p = normalize_surface_tag(&parent.into());
        if !c.is_empty() && !p.is_empty() && c != "*" && c != p {
            Self::set_surface_parent_in_vec(
                &mut self.runtime_layers,
                id_str,
                default_priority,
                true,
                c,
                p,
            );
            self.rebuild_effective_cache();
            self.version = self.version.saturating_add(1);
        }
        Ok(())
    }

    /// Mount or replace a named matrix layer at `priority`.
    /// When `is_runtime == true`, reserved/persistent layer names are silently refused to guarantee isolation.
    pub fn mount_layer(
        &mut self,
        id: impl Into<String>,
        priority: i32,
        is_runtime: bool,
        asset: ContactMatrixAsset,
    ) {
        let id_str = id.into();
        if is_runtime {
            let _ = self.try_mount_runtime_layer(&id_str, priority, asset);
            return;
        }
        if let Some(existing) = self.persistent_layers.iter_mut().find(|l| l.id == id_str) {
            existing.priority = priority;
            existing.is_runtime = false;
            existing.asset = asset;
        } else {
            self.persistent_layers.push(ContactMatrixLayer {
                id: id_str,
                priority,
                is_runtime: false,
                asset,
            });
        }
        self.rebuild_effective_cache();
        self.version = self.version.saturating_add(1);
    }

    /// Unmount a named layer (engine/host API; removes matching layer from persistent or runtime stack).
    pub fn unmount_layer(&mut self, id: &str) -> bool {
        let before = self.persistent_layers.len() + self.runtime_layers.len();
        self.persistent_layers.retain(|l| l.id != id);
        self.runtime_layers.retain(|l| l.id != id);
        if self.persistent_layers.len() + self.runtime_layers.len() != before {
            self.rebuild_effective_cache();
            self.version = self.version.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn upsert_rule_in_vec(
        target: &mut Vec<ContactMatrixLayer>,
        id_str: String,
        default_priority: i32,
        is_runtime: bool,
        rule: ContactRule,
    ) {
        if !target.iter().any(|l| l.id == id_str) {
            target.push(ContactMatrixLayer {
                id: id_str.clone(),
                priority: default_priority,
                is_runtime,
                asset: ContactMatrixAsset::empty(id_str.clone()),
            });
        }
        if let Some(layer) = target.iter_mut().find(|l| l.id == id_str) {
            let ra = normalize_surface_tag(&rule.surface_a);
            let rb = normalize_surface_tag(&rule.surface_b);
            if let Some(slot) = layer.asset.rules.iter_mut().find(|r| {
                normalize_surface_tag(&r.surface_a) == ra
                    && normalize_surface_tag(&r.surface_b) == rb
                    && r.kind == rule.kind
                    && r.symmetric == rule.symmetric
                    && r.required_tags == rule.required_tags
            }) {
                *slot = rule;
            } else {
                layer.asset.rules.push(rule);
            }
        }
    }

    fn set_surface_parent_in_vec(
        target: &mut Vec<ContactMatrixLayer>,
        id_str: String,
        default_priority: i32,
        is_runtime: bool,
        child_norm: String,
        parent_norm: String,
    ) {
        if !target.iter().any(|l| l.id == id_str) {
            target.push(ContactMatrixLayer {
                id: id_str.clone(),
                priority: default_priority,
                is_runtime,
                asset: ContactMatrixAsset::empty(id_str.clone()),
            });
        }
        if let Some(layer) = target.iter_mut().find(|l| l.id == id_str) {
            layer.asset.surface_parents.insert(child_norm, parent_norm);
        }
    }

    /// Upsert a single rule into a named layer (creating the layer if it doesn't exist yet).
    /// Matches an existing rule in the same layer with equal `(surface_a, surface_b, kind, symmetric, required_tags)`.
    pub fn upsert_rule(
        &mut self,
        layer_id: impl Into<String>,
        default_priority: i32,
        is_runtime: bool,
        rule: ContactRule,
    ) {
        let id_str = layer_id.into();
        if is_runtime {
            let _ = self.try_upsert_runtime_rule(&id_str, default_priority, rule);
            return;
        }
        Self::upsert_rule_in_vec(&mut self.persistent_layers, id_str, default_priority, false, rule);
        self.rebuild_effective_cache();
        self.version = self.version.saturating_add(1);
    }

    /// Register an explicit `child -> parent` surface inheritance mapping on a layer.
    pub fn set_surface_parent(
        &mut self,
        layer_id: impl Into<String>,
        default_priority: i32,
        is_runtime: bool,
        child: impl Into<String>,
        parent: impl Into<String>,
    ) {
        let id_str = layer_id.into();
        if is_runtime {
            let _ = self.try_set_runtime_surface_parent(&id_str, default_priority, child, parent);
            return;
        }
        let c = normalize_surface_tag(&child.into());
        let p = normalize_surface_tag(&parent.into());
        if !c.is_empty() && !p.is_empty() && c != "*" && c != p {
            Self::set_surface_parent_in_vec(
                &mut self.persistent_layers,
                id_str,
                default_priority,
                false,
                c,
                p,
            );
            self.rebuild_effective_cache();
            self.version = self.version.saturating_add(1);
        }
    }

    /// Drop all Play-mode runtime layers and clear cooldowns (call on `stop_play` / scene load).
    /// Persistent layers remain byte-for-byte untouched.
    pub fn reset_runtime(&mut self) {
        let had_runtime = !self.runtime_layers.is_empty();
        self.runtime_layers.clear();
        self.cooldowns.clear();
        if had_runtime {
            self.rebuild_effective_cache();
            self.version = self.version.saturating_add(1);
        }
    }

    /// Drop ALL persistent and runtime layers (used when switching projects cleanly).
    pub fn clear_all_layers(&mut self) {
        let had_any = !self.persistent_layers.is_empty() || !self.runtime_layers.is_empty();
        self.persistent_layers.clear();
        self.runtime_layers.clear();
        self.cooldowns.clear();
        if had_any {
            self.rebuild_effective_cache();
        }
        self.version = self.version.saturating_add(1);
    }

    pub fn clear_cooldowns(&mut self) {
        self.cooldowns.clear();
    }

    /// Pure read-only resolution against the active layer stack (does not mutate cooldowns).
    pub fn resolve(&self, ev: &ContactEvent) -> Option<ContactResponsePlan> {
        let active: Vec<(&str, i32, &[ContactRule])> = self.layers[self.effective_start_idx..]
            .iter()
            .map(|l| (l.id.as_str(), l.priority, l.asset.rules.as_slice()))
            .collect();
        resolve_against_layers(&active, &self.effective_hierarchy, ev)
    }

    /// Check and update the scoped cooldown for a resolved `ContactResponsePlan`.
    /// Returns `true` if the contact is allowed to fire; `false` if throttled by cooldown.
    pub fn check_and_record_cooldown(
        &mut self,
        plan: &ContactResponsePlan,
        ev: &ContactEvent,
        sim_time: f32,
    ) -> bool {
        let cd = if plan.cooldown_sec.is_finite() {
            plan.cooldown_sec.max(0.0)
        } else {
            0.0
        };
        if cd <= 1e-6 {
            return true;
        }

        let (sa, sb) = if plan.symmetric && plan.surface_a > plan.surface_b {
            (plan.surface_b.clone(), plan.surface_a.clone())
        } else {
            (plan.surface_a.clone(), plan.surface_b.clone())
        };

        let scope_key = match plan.cooldown_scope {
            CooldownScope::Global => CooldownScopeKey::Global,
            CooldownScope::PerEntity => CooldownScopeKey::PerEntity(ev.entity_a.unwrap_or(0)),
            CooldownScope::PerPair => {
                let ea = ev.entity_a.unwrap_or(0);
                let eb = ev.entity_b.unwrap_or(0);
                if plan.symmetric && ea > eb {
                    CooldownScopeKey::PerPair(eb, ea)
                } else {
                    CooldownScopeKey::PerPair(ea, eb)
                }
            }
            CooldownScope::SpatialCell { cell_size } => {
                let cell_m = (cell_size.max(10) as f32) * 0.01;
                let inv = 1.0 / cell_m;
                let q = |v: f32| {
                    if v.is_finite() {
                        (v * inv).floor() as i32
                    } else {
                        0
                    }
                };
                CooldownScopeKey::SpatialCell(q(ev.pos[0]), q(ev.pos[1]), q(ev.pos[2]))
            }
        };

        let key = CooldownKey {
            surface_a: sa,
            surface_b: sb,
            kind: plan.kind.clone(),
            scope: scope_key,
        };

        if let Some(&last_t) = self.cooldowns.get(&key) {
            if sim_time >= last_t && (sim_time - last_t) < cd {
                return false;
            }
        }
        // Prevent unbounded growth on long spatial-cell sessions
        if self.cooldowns.len() >= 4096 {
            self.cooldowns.retain(|_, &mut t| (sim_time - t).abs() < 60.0);
        }
        self.cooldowns.insert(key, sim_time);
        true
    }

    /// Snapshot the active layers into a compact serializable DTO (for OpenRPC & Web Sidecar sync).
    pub fn snapshot_layers(&self) -> Vec<ContactMatrixLayer> {
        self.layers[self.effective_start_idx..].to_vec()
    }

    /// Build a standalone registry from serialized layers (for Web Sidecar / read-only preview).
    pub fn from_layers(layers: Vec<ContactMatrixLayer>, version: u64) -> Self {
        let mut persistent_layers = Vec::new();
        let mut runtime_layers = Vec::new();
        for l in layers {
            if l.is_runtime {
                runtime_layers.push(l);
            } else {
                persistent_layers.push(l);
            }
        }
        let mut reg = Self {
            persistent_layers,
            runtime_layers,
            layers: Vec::new(),
            effective_hierarchy: SurfaceHierarchy::new(),
            effective_trail_channels: BTreeMap::new(),
            effective_metallic_fallback: None,
            effective_start_idx: 0,
            version,
            cooldowns: HashMap::new(),
        };
        reg.rebuild_effective_cache();
        reg
    }

    fn rebuild_effective_cache(&mut self) {
        self.layers.clear();
        self.layers.extend(self.persistent_layers.iter().cloned());
        self.layers.extend(self.runtime_layers.iter().cloned());
        // Stable sort by priority ascending (lower priority first, higher priority overrides)
        self.layers.sort_by_key(|l| l.priority);
        // Find the highest-priority layer with MergeMode::Replace
        self.effective_start_idx = self
            .layers
            .iter()
            .rposition(|l| l.asset.merge_mode == MergeMode::Replace)
            .unwrap_or(0);
        let mut hierarchy = SurfaceHierarchy::new();
        let mut trail_channels = BTreeMap::new();
        let mut metallic_fallback: Option<(f32, String)> = None;
        for layer in &self.layers[self.effective_start_idx..] {
            hierarchy.merge_from(&layer.asset.surface_parents);
            for (k, &v) in &layer.asset.surface_trail_channels {
                let norm = normalize_surface_tag(k);
                if !norm.is_empty() && v != TrailChannelSpec::Auto {
                    trail_channels.insert(norm, v);
                }
            }
            if let Some(ref surf) = layer.asset.metallic_fallback_surface {
                let norm = normalize_surface_tag(surf);
                if !norm.is_empty() {
                    let thr = layer
                        .asset
                        .metallic_fallback_threshold
                        .filter(|v| v.is_finite())
                        .unwrap_or(0.65)
                        .clamp(0.0, 1.0);
                    metallic_fallback = Some((thr, norm));
                }
            }
        }
        self.effective_hierarchy = hierarchy;
        self.effective_trail_channels = trail_channels;
        self.effective_metallic_fallback = metallic_fallback;
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct MatchScore {
    /// 4 = both matched (exact/ancestor), 2 = one matched + one wildcard, 1 = both wildcard
    tier: u8,
    /// `u16::MAX - (dist_a + dist_b)` so smaller inheritance distance ranks strictly higher
    inv_dist: u16,
    /// More required event tags matched ranks higher at equal surface specificity
    tag_specificity: u16,
    /// Directed (`symmetric == false`) breaks ties above symmetric at equal specificity
    directed_bonus: u8,
    /// Higher layer priority breaks ties above lower layer priority
    layer_priority: i32,
}

fn eval_pair_match(
    hierarchy: &SurfaceHierarchy,
    ra: &str,
    rb: &str,
    sa: &str,
    sb: &str,
) -> Option<(u8, u16)> {
    let a_wild = ra == "*";
    let b_wild = rb == "*";

    let da = if a_wild {
        None
    } else {
        Some(hierarchy.ancestor_distance(sa, ra)?)
    };
    let db = if b_wild {
        None
    } else {
        Some(hierarchy.ancestor_distance(sb, rb)?)
    };

    match (da, db) {
        (Some(a), Some(b)) => Some((4, u16::MAX - (a as u16 + b as u16))),
        (Some(a), None) => Some((2, u16::MAX - (a as u16))),
        (None, Some(b)) => Some((2, u16::MAX - (b as u16))),
        (None, None) => Some((1, u16::MAX)),
    }
}

fn event_matches_required_tags(ev_tags: &[String], req_tags: &[String]) -> bool {
    if req_tags.is_empty() {
        return true;
    }
    req_tags.iter().all(|req| {
        let req_t = req.trim();
        !req_t.is_empty()
            && ev_tags
                .iter()
                .any(|et| et.trim().eq_ignore_ascii_case(req_t))
    })
}

fn resolve_against_layers<'a>(
    layers: &[(&'a str, i32, &'a [ContactRule])],
    hierarchy: &SurfaceHierarchy,
    ev: &ContactEvent,
) -> Option<ContactResponsePlan> {
    let sa = normalize_surface_tag(&ev.surface_a);
    let sb = normalize_surface_tag(&ev.surface_b);
    let imp = if ev.impulse.is_finite() {
        ev.impulse.max(0.0)
    } else {
        0.0
    };

    let mut best: Option<(MatchScore, &'a str, usize, &'a ContactRule)> = None;

    for &(layer_id, layer_priority, rules) in layers {
        for (idx, rule) in rules.iter().enumerate() {
            if rule.kind != ev.kind || imp < rule.min_impulse {
                continue;
            }
            if !event_matches_required_tags(&ev.tags, &rule.required_tags) {
                continue;
            }
            let ra = normalize_surface_tag(&rule.surface_a);
            let rb = normalize_surface_tag(&rule.surface_b);

            let pair_match = if rule.symmetric {
                let direct = eval_pair_match(hierarchy, &ra, &rb, &sa, &sb);
                let swap = eval_pair_match(hierarchy, &ra, &rb, &sb, &sa);
                match (direct, swap) {
                    (Some(d), Some(s)) => Some(d.max(s)),
                    (Some(d), None) => Some(d),
                    (None, Some(s)) => Some(s),
                    (None, None) => None,
                }
            } else {
                eval_pair_match(hierarchy, &ra, &rb, &sa, &sb)
            };

            let Some((tier, inv_dist)) = pair_match else {
                continue;
            };

            let score = MatchScore {
                tier,
                inv_dist,
                tag_specificity: rule.required_tags.len().min(u16::MAX as usize) as u16,
                directed_bonus: u8::from(!rule.symmetric),
                layer_priority,
            };

            // Strict `>`: within the same layer & score, the first rule defined wins!
            if best.map(|(bs, _, _, _)| score > bs).unwrap_or(true) {
                best = Some((score, layer_id, idx, rule));
            }
        }
    }

    let (_, layer_id, idx, rule) = best?;
    if rule.suppress {
        return None;
    }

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
        matched_layer: layer_id.to_string(),
        matched_rule_index: idx,
        surface_a: sa,
        surface_b: sb.clone(),
        kind: ev.kind.clone(),
        intensity,
        vfx_recipe: rule.vfx_recipe.clone(),
        contact_mark: rule.contact_mark.clone(),
        audio_event: rule.audio_event.clone(),
        surface_switch_group: rule.surface_switch_group.clone(),
        surface_switch_state: title_case_surface(&sb),
        rumble,
        gameplay_cue: rule.gameplay_cue.clone(),
        cooldown_sec: rule.cooldown_sec,
        cooldown_scope: rule.cooldown_scope,
        symmetric: rule.symmetric,
        custom_params: rule.custom_params.clone(),
        tags: rule.tags.clone(),
    })
}

fn title_case_surface(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => "Stone".into(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}
