use engine_anim::{AnimParamValue, BoneMask, LayerBlendMode};
use engine_chemistry::ElementKind;
use engine_ecs::components::{EntityId, Transform};
use engine_ecs::world::EntityBlueprint;
use engine_gas::{GameplayCueEvent, GameplayEffectDef, GameplayEvent, GameplayTag};
use engine_terrain::TrailChannel;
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
    AnimPlay {
        entity: EntityId,
        clip_or_state: String,
        crossfade: f32,
    },
    AnimPlayLayer {
        entity: EntityId,
        layer_name: String,
        clip_name: String,
        mask: Option<BoneMask>,
        mode: Option<LayerBlendMode>,
        blend_in: f32,
        blend_out: f32,
        looping: bool,
    },
    AnimStopLayer {
        entity: EntityId,
        layer_name: String,
    },
    AnimSetParam {
        entity: EntityId,
        param: String,
        value: AnimParamValue,
    },
    AnimSetIkTarget {
        entity: EntityId,
        ik_name: String,
        target_world: [f32; 3],
        weight: Option<f32>,
        enabled: Option<bool>,
    },
    AnimSetQuantizeFps {
        entity: EntityId,
        fps: Option<f32>,
    },
    AnimSquashStretch {
        entity: EntityId,
        scale_y: f32,
        duration: f32,
    },
    TerrainStampCrater {
        x: f32,
        z: f32,
        radius: f32,
        depth: f32,
    },
    TerrainAddTrail {
        x: f32,
        z: f32,
        channel: TrailChannel,
        radius: f32,
        strength: f32,
    },
    ChemInject {
        x: f32,
        z: f32,
        radius: f32,
        element: ElementKind,
        strength: f32,
    },
    DestructBlast {
        entity: Option<EntityId>,
        pos: [f32; 3],
        radius: f32,
        power: f32,
    },
    CharMove {
        entity: EntityId,
        wish_xz: [f32; 2],
        jump: bool,
        sprint: bool,
    },
    CharTeleport {
        entity: EntityId,
        pos: [f32; 3],
    },
    NavSetPoint {
        entity: EntityId,
        pos: [f32; 3],
    },
    NavFollowEntity {
        entity: EntityId,
        target: EntityId,
        repath_distance: f32,
    },
    NavSetPatrol {
        entity: EntityId,
        waypoints: Vec<[f32; 3]>,
        loop_patrol: bool,
        wait_seconds: f32,
    },
    NavStop {
        entity: EntityId,
    },
    AudioPostEvent {
        event: String,
        entity: Option<EntityId>,
        pos: Option<[f32; 3]>,
    },
    AudioStopPlaying {
        playing_id: u32,
        transition_ms: i32,
    },
    AudioStopAll,
    AudioSetRtpc {
        name: String,
        value: f32,
        entity: Option<EntityId>,
    },
    AudioSetSwitch {
        group: String,
        state: String,
        entity: EntityId,
    },
    AudioSetState {
        group: String,
        state: String,
    },
    AudioPostTrigger {
        trigger: String,
        entity: Option<EntityId>,
    },
    AudioLoadBank {
        bank: String,
    },
    AudioSetBus {
        bus: String,
        volume_db: Option<f32>,
        mute: Option<bool>,
        solo: Option<bool>,
        bypass_fx: Option<bool>,
    },
}

/// Deferred audio action emitted by Luau `ctx.audio.*` and executed by `EngineHost::audio`.
#[derive(Clone, Debug)]
pub enum ScriptAudioAction {
    PostEvent {
        event: String,
        entity: Option<EntityId>,
        pos: Option<[f32; 3]>,
    },
    StopPlaying {
        playing_id: u32,
        transition_ms: i32,
    },
    StopAll,
    SetRtpc {
        name: String,
        value: f32,
        entity: Option<EntityId>,
    },
    SetSwitch {
        group: String,
        state: String,
        entity: EntityId,
    },
    SetState {
        group: String,
        state: String,
    },
    PostTrigger {
        trigger: String,
        entity: Option<EntityId>,
    },
    LoadBank {
        bank: String,
    },
    SetBus {
        bus: String,
        volume_db: Option<f32>,
        mute: Option<bool>,
        solo: Option<bool>,
        bypass_fx: Option<bool>,
    },
}

/// Aggregated side-effects returned by `LuauRuntime::step_tick` for `EngineHost` reconciliation.
#[derive(Clone, Debug, Default)]
pub struct ScriptStepOutput {
    pub impulses: Vec<([f32; 3], [f32; 3], f32)>,
    pub cues: Vec<GameplayCueEvent>,
    pub dirty_instances: Vec<EntityId>,
    pub structure_changed: bool,
    pub terrain_craters: Vec<([f32; 2], f32, f32)>,
    pub terrain_trails: Vec<([f32; 2], TrailChannel, f32, f32)>,
    pub chem_injects: Vec<([f32; 2], f32, ElementKind, f32)>,
    pub destruct_blasts: Vec<(Option<EntityId>, [f32; 3], f32, f32)>,
    pub audio_actions: Vec<ScriptAudioAction>,
    pub logs: Vec<ScriptLogEntry>,
}
