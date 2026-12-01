use crate::tag::GameplayTag;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Lifecycle phase of a `GameplayCue` (matching Unreal `EGameplayCueEvent::Type`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GameplayCueOp {
    OnActive,
    WhileActive,
    Executed,
    Removed,
}

/// Presentation-layer event emitted by GameplayEffects and GameplayAbilities.
/// Decouples gameplay rules from Pixel-GS VFX, material flashes, and MPM feedback.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GameplayCueEvent {
    pub cue_tag: GameplayTag,
    pub op: GameplayCueOp,
    pub source_entity: u64,
    pub target_entity: u64,
    #[serde(default)]
    pub magnitude: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<[f32; 3]>,
    #[serde(default)]
    pub payload: serde_json::Value,
}

/// Cross-ability / cross-entity gameplay event routed to waiting `AbilityTask.wait_event` coroutines
/// and `ScriptComp.on_event` callbacks.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct GameplayEvent {
    pub tag: GameplayTag,
    pub instigator: u64,
    pub target: u64,
    #[serde(default)]
    pub magnitude: f32,
    #[serde(default)]
    pub payload: serde_json::Value,
}
