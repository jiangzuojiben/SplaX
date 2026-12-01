use crate::attribute::{AttributeSet, ModifierOp};
use crate::cue::GameplayCueEvent;
use crate::tag::GameplayTag;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Duration policy matching Unreal `EGameplayEffectDurationType`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DurationPolicy {
    /// Permanently mutates `AttributeValue.base` immediately and exits.
    Instant,
    /// Active for `f32` seconds: grants tags, modifies `current` (or ticks `base` when `period` is set).
    Duration(f32),
    /// Active until explicitly removed by handle or `remove_effects_with_tags`.
    Infinite,
}

impl Default for DurationPolicy {
    fn default() -> Self {
        Self::Instant
    }
}

/// Stacking policy matching Unreal `EGameplayEffectStackingType`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StackingPolicy {
    #[default]
    None,
    AggregateBySource,
    AggregateByTarget,
}

/// How a modifier computes its numeric magnitude (Unreal `FGameplayEffectModifierMagnitude`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModifierMagnitude {
    ScalableFloat {
        value: f32,
    },
    AttributeBased {
        source_attr: String,
        #[serde(default = "default_one")]
        coeff: f32,
        #[serde(default)]
        bias: f32,
        /// If true, reads `source_attr` from target ASC instead of instigator ASC.
        #[serde(default)]
        use_target: bool,
    },
    SetByCaller {
        tag: GameplayTag,
        #[serde(default)]
        default_value: f32,
    },
    /// Evaluated by a registered Luau ExecutionCalculation function (falls back to `fallback` in pure Rust).
    CustomCalc {
        function_name: String,
        #[serde(default)]
        fallback: f32,
    },
}

impl Default for ModifierMagnitude {
    fn default() -> Self {
        Self::ScalableFloat { value: 0.0 }
    }
}

fn default_one() -> f32 {
    1.0
}

fn default_max_stacks() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

/// Single attribute modifier inside a `GameplayEffectDef`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GameplayEffectModifier {
    pub attribute: String,
    pub op: ModifierOp,
    pub magnitude: ModifierMagnitude,
}

/// Data-driven `GameplayEffect` definition (analogous to Unreal `UGameplayEffect`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GameplayEffectDef {
    pub id: String,
    #[serde(default)]
    pub duration_policy: DurationPolicy,
    /// Optional periodic execution interval (seconds) for Duration/Infinite effects (DoT/HoT).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub period: Option<f32>,
    #[serde(default)]
    pub execute_periodic_on_apply: bool,
    #[serde(default)]
    pub stacking: StackingPolicy,
    #[serde(default = "default_max_stacks")]
    pub max_stacks: u32,
    #[serde(default = "default_true")]
    pub refresh_duration_on_stack: bool,
    #[serde(default)]
    pub reset_period_on_stack: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modifiers: Vec<GameplayEffectModifier>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub granted_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub asset_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub application_required_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub application_blocked_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ongoing_required_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remove_effects_with_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gameplay_cues: Vec<GameplayTag>,
}

impl Default for GameplayEffectDef {
    fn default() -> Self {
        Self {
            id: "GE.Unnamed".to_string(),
            duration_policy: DurationPolicy::Instant,
            period: None,
            execute_periodic_on_apply: false,
            stacking: StackingPolicy::None,
            max_stacks: 1,
            refresh_duration_on_stack: true,
            reset_period_on_stack: false,
            modifiers: Vec::new(),
            granted_tags: Vec::new(),
            asset_tags: Vec::new(),
            application_required_tags: Vec::new(),
            application_blocked_tags: Vec::new(),
            ongoing_required_tags: Vec::new(),
            remove_effects_with_tags: Vec::new(),
            gameplay_cues: Vec::new(),
        }
    }
}

/// Live runtime instance of a `Duration` or `Infinite` GameplayEffect on an `AbilitySystemComp`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ActiveGameplayEffect {
    pub handle: u64,
    pub def: GameplayEffectDef,
    pub source_entity: u64,
    pub stacks: u32,
    pub total_duration: f32,
    pub remaining_duration: f32,
    pub period_timer: f32,
    pub set_by_caller: BTreeMap<String, f32>,
    /// Snapshot magnitudes captured at application time (Unreal source-attribute snapshot semantics).
    pub resolved_magnitudes: Vec<f32>,
    /// True when `ongoing_required_tags` are temporarily unsatisfied (effect remains attached but muted).
    pub inhibited: bool,
}

impl ActiveGameplayEffect {
    pub fn matches_any_tag(&self, tags: &[GameplayTag]) -> bool {
        self.def
            .asset_tags
            .iter()
            .chain(self.def.granted_tags.iter())
            .any(|own| tags.iter().any(|q| own.matches(q)))
    }
}

/// Result returned when applying a `GameplayEffectDef` to an `AbilitySystemComp`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct EffectApplyResult {
    pub applied: bool,
    pub handle: Option<u64>,
    pub stacks: u32,
    pub reason: Option<String>,
    pub cues: Vec<GameplayCueEvent>,
}

/// Resolve a modifier magnitude from source/target attributes, SetByCaller map, or an optional custom Luau override.
pub fn resolve_modifier_magnitude(
    mag: &ModifierMagnitude,
    source_attrs: Option<&AttributeSet>,
    target_attrs: &AttributeSet,
    set_by_caller: &BTreeMap<String, f32>,
    custom_override: Option<f32>,
) -> f32 {
    if let Some(v) = custom_override {
        return v;
    }
    match mag {
        ModifierMagnitude::ScalableFloat { value } => *value,
        ModifierMagnitude::AttributeBased {
            source_attr,
            coeff,
            bias,
            use_target,
        } => {
            let attr_val = if *use_target {
                target_attrs.get_current(source_attr).unwrap_or(0.0)
            } else {
                source_attrs
                    .unwrap_or(target_attrs)
                    .get_current(source_attr)
                    .unwrap_or(0.0)
            };
            attr_val * *coeff + *bias
        }
        ModifierMagnitude::SetByCaller { tag, default_value } => set_by_caller
            .get(tag.as_str())
            .copied()
            .unwrap_or(*default_value),
        ModifierMagnitude::CustomCalc { fallback, .. } => *fallback,
    }
}
