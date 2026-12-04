use crate::effect::GameplayEffectDef;
use crate::tag::GameplayTag;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_level() -> u32 {
    1
}

fn default_enabled() -> bool {
    true
}

/// Declarative definition of a `GameplayAbility` (analogous to Unreal `UGameplayAbility` CDO).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct AbilityDef {
    pub id: String,
    /// Optional Luau module path relative to `scripts/` (e.g. `"abilities/gravity_slam"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_module: Option<String>,
    /// Optional input key binding (e.g. `"1"`, `"2"`, `"3"`, `"Space"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_key: Option<String>,
    /// Optional Enhanced Input Action binding (e.g. `"primary_fire"`, `"charge_attack"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_action: Option<String>,
    /// Optional Enhanced Input TriggerEvent filter (`"Started"`, `"Ongoing"`, `"Triggered"`, `"Completed"`, `"Canceled"`; defaults to `"Triggered"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_trigger: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ability_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cancel_abilities_with_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub block_abilities_with_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub activation_owned_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub activation_required_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub activation_blocked_tags: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_effect: Option<GameplayEffectDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown_effect: Option<GameplayEffectDef>,
}

/// Granted ability entry on an `AbilitySystemComp` (analogous to Unreal `FGameplayAbilitySpec`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AbilitySpec {
    pub def: AbilityDef,
    #[serde(default = "default_level")]
    pub level: u32,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

impl AbilitySpec {
    pub fn new(def: AbilityDef) -> Self {
        Self {
            def,
            level: 1,
            enabled: true,
        }
    }
}

/// Runtime tracking record for an actively executing `GameplayAbility` (paired with a Luau coroutine).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ActiveAbilityInstance {
    pub handle: u64,
    pub ability_id: String,
    pub ability_tags: Vec<GameplayTag>,
    pub owned_tags: Vec<GameplayTag>,
    pub blocked_tags: Vec<GameplayTag>,
    pub target_entity: Option<u64>,
    pub elapsed: f32,
}

/// Structured result of checking whether a granted ability can activate right now.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ActivationCheckResult {
    pub can_activate: bool,
    pub failure_reason: Option<String>,
    pub cooldown_remaining: f32,
}
