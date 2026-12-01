use engine_ecs::components::{EntityId, Transform};
use engine_ecs::world::EntityBlueprint;
use engine_gas::{GameplayCueEvent, GameplayEffectDef, GameplayEvent, GameplayTag};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptLogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScriptLogEntry {
    pub level: ScriptLogLevel,
    pub source: String,
    pub message: String,
}

/// Deferred mutations emitted by Luau scripts / GameplayAbilities during a tick and applied
/// deterministically onto `play_world` and `MpmSolver` with zero borrow conflicts.
#[derive(Clone, Debug)]
pub enum ScriptCommand {
    SetPosition {
        entity: EntityId,
        pos: [f32; 3],
    },
    Translate {
        entity: EntityId,
        delta: [f32; 3],
    },
    SetTransform {
        entity: EntityId,
        transform: Transform,
    },
    SetActive {
        entity: EntityId,
        active: bool,
    },
    SetMaterialColor {
        entity: EntityId,
        color: [u8; 3],
        ramp_id: Option<u8>,
    },
    FlashMaterialColor {
        entity: EntityId,
        color: [u8; 3],
        ramp_id: Option<u8>,
        duration: f32,
    },
    SpawnBlueprint {
        blueprint: EntityBlueprint,
        ttl: Option<f32>,
    },
    DespawnEntity {
        entity: EntityId,
    },
    ApplyImpulse {
        pos: [f32; 3],
        impulse: [f32; 3],
        radius: f32,
    },
    CommitAbility {
        entity: EntityId,
        ability_id: String,
    },
    ApplyGameplayEffect {
        source: EntityId,
        target: EntityId,
        def: GameplayEffectDef,
        set_by_caller: BTreeMap<String, f32>,
    },
    TryActivateAbility {
        entity: EntityId,
        ability_id: String,
        target: Option<EntityId>,
    },
    CancelAbilitiesWithTags {
        entity: EntityId,
        tags: Vec<GameplayTag>,
    },
    AddLooseTag {
        entity: EntityId,
        tag: GameplayTag,
    },
    RemoveLooseTag {
        entity: EntityId,
        tag: GameplayTag,
    },
    SendGameplayEvent {
        event: GameplayEvent,
    },
    EmitGameplayCue {
        cue: GameplayCueEvent,
    },
    SetVolumeDensity {
        entity: EntityId,
        density_scale: f32,
    },
    SetVolumeEmissive {
        entity: EntityId,
        color: [f32; 3],
        intensity: f32,
    },
    SetVolumeBlackbody {
        entity: EntityId,
        temp_k: f32,
        intensity: f32,
    },
    AddFluidImpulse {
        pos: [f32; 3],
        dir: [f32; 3],
        radius: f32,
        strength: f32,
    },
}

/// Aggregated side-effects returned by `LuauRuntime::step_tick` for `EngineHost` reconciliation.
#[derive(Clone, Debug, Default)]
pub struct ScriptStepOutput {
    pub impulses: Vec<([f32; 3], [f32; 3], f32)>,
    pub fluid_impulses: Vec<([f32; 3], [f32; 3], f32, f32)>,
    pub cues: Vec<GameplayCueEvent>,
    pub dirty_instances: Vec<EntityId>,
    pub structure_changed: bool,
    pub volumes_changed: bool,
    pub logs: Vec<ScriptLogEntry>,
}
