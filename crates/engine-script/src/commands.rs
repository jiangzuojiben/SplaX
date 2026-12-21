use engine_anim::{AnimParamValue, BoneMask, LayerBlendMode};
use engine_chemistry::ElementKind;
use engine_ecs::components::{EntityId, Transform};
use engine_ecs::world::EntityBlueprint;
use engine_gas::{AbilityDef, GameplayCueEvent, GameplayEffectDef, GameplayEvent, GameplayTag};
use engine_terrain::TrailChannel;
use engine_ui::UiNode;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum number of bone overrides accepted in a single `ctx.anim.set_pose_batch` call.
/// Exceeding this cap atomically rejects the entire batch with zero partial writes.
pub const MAX_POSE_BATCH_BONES: usize = 256;

/// Single bone entry inside `ScriptCommand::AnimSetPoseBatch`.
#[derive(Clone, Debug)]
pub struct BonePoseBatchEntry {
    pub bone: String,
    pub pos: Option<[f32; 3]>,
    pub rot_deg: Option<[f32; 3]>,
    pub scale: Option<[f32; 3]>,
    pub mode: engine_anim::PoseOverrideMode,
    pub weight: f32,
}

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

/// Camera action emitted by Luau `ctx.camera.*` and reconciled by `EngineHost`.
#[derive(Clone, Debug)]
pub enum ScriptCameraAction {
    SetPose {
        entity: Option<EntityId>,
        pos: [f32; 3],
        rot_deg: Option<[f32; 3]>,
    },
    LookAt {
        entity: Option<EntityId>,
        target: [f32; 3],
    },
    SetFov {
        entity: Option<EntityId>,
        fov_deg: f32,
    },
    SetActive {
        entity: EntityId,
    },
    Shake {
        amplitude: f32,
        duration: f32,
        frequency: f32,
    },
    SetVirtualPriority {
        entity: EntityId,
        priority: i32,
    },
    BlendTo {
        entity: EntityId,
        duration: f32,
        easing: String,
    },
    AddTrauma {
        amount: f32,
    },
    SetDolly {
        entity: EntityId,
        path_t: f32,
    },
    /// Supply an external pose (`eye`, `target`, optional FOV/roll) to a `CameraBodyMode::External` virtual camera.
    SetVirtualPose {
        entity: EntityId,
        eye: [f32; 3],
        target: [f32; 3],
        fov_y_deg: Option<f32>,
        roll_deg: Option<f32>,
    },
    /// Override horizontal movement basis yaw (degrees, `None` clears override back to rendered camera yaw)
    /// so KCC WASD movement responds on the same frame as logic-layer camera rotation with zero 1-frame lag.
    SetMoveBasisYaw {
        yaw_deg: Option<f32>,
    },
}

/// Level Sequencer playback action emitted by Luau `ctx.sequence.*` and executed by `EngineHost`.
#[derive(Clone, Debug)]
pub enum ScriptSequenceAction {
    Play { entity: EntityId },
    Pause { entity: EntityId },
    Stop { entity: EntityId },
    Seek { entity: EntityId, time: f32 },
}

/// Scene transition action emitted by Luau `ctx.scene.*` and executed by `EngineHost` while staying in Play!
#[derive(Clone, Debug)]
pub enum ScriptSceneAction {
    Load { uri: String },
    Reload,
}

/// Runtime decal stamp action emitted by Luau `ctx.paint.stamp_decal`.
#[derive(Clone, Debug)]
pub struct ScriptPaintAction {
    pub entity: EntityId,
    pub world_pos: [f32; 3],
    pub radius: f32,
    pub color: [u8; 3],
    pub roughness: Option<f32>,
    pub metallic: Option<f32>,
}

/// Topic event emitted on `ctx.bus.emit(topic, payload)` (also bridged to C-ABI Native Extensions!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScriptBusEvent {
    pub topic: String,
    pub payload: serde_json::Value,
}

/// Deferred mutations emitted by Luau scripts / GameplayAbilities during a tick and applied
/// deterministically onto `play_world` and `MpmSolver` with zero borrow conflicts.
#[derive(Clone, Debug)]
pub enum ScriptCommand {
    SetPosition {
        entity: EntityId,
        pos: [f32; 3],
    },
    SetRotation {
        entity: EntityId,
        rot_deg: [f32; 3],
    },
    SetScale {
        entity: EntityId,
        scale: [f32; 3],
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
    SetGroupActive {
        tag: String,
        active: bool,
    },
    AddTag {
        entity: EntityId,
        tag: String,
    },
    RemoveTag {
        entity: EntityId,
        tag: String,
    },
    SetParent {
        entity: EntityId,
        parent: Option<EntityId>,
    },
    SetCustomData {
        entity: EntityId,
        key: String,
        value: Option<serde_json::Value>,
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
    SetMaterialEmissive {
        entity: EntityId,
        intensity: Option<f32>,
        color: Option<[f32; 3]>,
    },
    SetLight {
        entity: EntityId,
        intensity: Option<f32>,
        color: Option<[f32; 3]>,
        enabled: Option<bool>,
    },
    SpawnBlueprint {
        blueprint: EntityBlueprint,
        ttl: Option<f32>,
    },
    SpawnPrefab {
        uri: String,
        pos: Option<[f32; 3]>,
        rot_deg: Option<[f32; 3]>,
        scale: Option<[f32; 3]>,
        name: Option<String>,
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
    GrantAbility {
        entity: EntityId,
        ability: AbilityDef,
    },
    RevokeAbility {
        entity: EntityId,
        ability_id: String,
    },
    SetBaseAttr {
        entity: EntityId,
        attr: String,
        value: f32,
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
    AnimSetAimTarget {
        entity: EntityId,
        aim_name: String,
        target_world: [f32; 3],
        weight: Option<f32>,
        enabled: Option<bool>,
    },
    AnimSetBonePose {
        entity: EntityId,
        bone: String,
        pos: Option<[f32; 3]>,
        rot_deg: Option<[f32; 3]>,
        scale: Option<[f32; 3]>,
        mode: engine_anim::PoseOverrideMode,
        weight: f32,
    },
    AnimSetPoseBatch {
        entity: EntityId,
        entries: Vec<BonePoseBatchEntry>,
    },
    AnimClearBonePose {
        entity: EntityId,
        bone: Option<String>,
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
    AnimAttachSocket {
        entity: EntityId,
        target_skeleton: EntityId,
        socket_name: String,
    },
    AnimDetachSocket {
        entity: EntityId,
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
    PaintStampDecal(ScriptPaintAction),
    SpriteSetFrame {
        entity: EntityId,
        frame_index: u32,
    },
    PcgCompile {
        entity: EntityId,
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
        assigned_playing_id: u32,
    },
    AudioPlayFile {
        path: String,
        entity: Option<EntityId>,
        pos: Option<[f32; 3]>,
        volume: f32,
        looping: bool,
        assigned_playing_id: u32,
    },
    AudioStopPlaying {
        playing_id: u32,
        transition_ms: i32,
    },
    AudioStopEntity {
        entity: EntityId,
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
    CameraAction(ScriptCameraAction),
    SceneAction(ScriptSceneAction),
    SetCursorLocked(bool),
    ArmCursorCaptureOnNextClick(bool),
    UiSetText {
        canvas_entity: Option<EntityId>,
        node_id: String,
        text: String,
    },
    UiSetVisible {
        canvas_entity: Option<EntityId>,
        node_id: String,
        visible: bool,
    },
    UiSetProgress {
        canvas_entity: Option<EntityId>,
        node_id: String,
        value: f32,
    },
    UiSetColor {
        canvas_entity: Option<EntityId>,
        node_id: String,
        bg_color: Option<[u8; 4]>,
        text_color: Option<[u8; 4]>,
        fill_color: Option<[u8; 4]>,
    },
    UiCreateNode {
        canvas_entity: Option<EntityId>,
        parent_id: Option<String>,
        node: UiNode,
    },
    UiRemoveNode {
        canvas_entity: Option<EntityId>,
        node_id: String,
    },
    BusEmit(ScriptBusEvent),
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
    /// Deferred Enhanced Input mutation emitted by Luau `ctx.input.*`.
    InputAction(ScriptInputAction),
    /// Deferred DebugDraw / CVar / Profiler action emitted by Luau `ctx.debug.*`.
    DebugAction(ScriptDebugAction),
    /// Mutate a `SplineComp` control point or `SplineFollowerComp` parameter from Luau `ctx.spline.*`.
    SplineSetPoint {
        entity: EntityId,
        index: usize,
        pos: [f32; 3],
        radius: Option<f32>,
        width: Option<f32>,
    },
    SplineAddPoint {
        entity: EntityId,
        pos: [f32; 3],
        radius: f32,
        width: f32,
    },
    SplineSetFollower {
        entity: EntityId,
        speed: Option<f32>,
        distance: Option<f32>,
        enabled: Option<bool>,
    },
    /// Deferred VFX action emitted by Luau `ctx.vfx.*`.
    VfxAction(ScriptVfxAction),
    /// Deferred Material Contact action emitted by Luau `ctx.contact.*`.
    ContactAction(ScriptContactAction),
    /// Deferred Unified 3D Wind Field action emitted by Luau `ctx.wind.*`.
    WindAction(ScriptWindAction),
    /// Deferred Water Wave Particle / wake action emitted by Luau `ctx.water.*`.
    WaterAction(ScriptWaterAction),
    /// Deferred Level Sequencer action emitted by Luau `ctx.sequence.*`.
    SequenceAction(ScriptSequenceAction),
    /// Deferred Custom RenderGraph action emitted by Luau `ctx.render.*`.
    RenderExt(ScriptRenderExtCmd),
    /// Deferred Dynamic Texture command emitted by Luau `ctx.texture.*`.
    Texture(ScriptTextureCmd),
    /// Bounded dynamic Splat patch command emitted by Luau `ctx.splat.*`.
    SplatPatch(ScriptSplatPatchCmd),
    /// Adjust active live slice count for a `DynamicSplatComp` entity (`ctx.splat.set_active_count`).
    SplatSetActiveCount(ScriptSplatActiveCountCmd),
}

#[derive(Clone, Debug)]
pub enum ScriptRenderExtCmd {
    LoadGraph { uri: String },
    SetGraphEnabled { name: String, enabled: bool },
    SetParamFloats { graph: String, buffer: String, values: Vec<f32> },
    ApplyLightingPreset { uri_or_json: String },
    SetLodBias { bias: f32 },
    SetForcedLod { level: Option<u8> },
    SetHlodEnabled { enabled: bool },
}

#[derive(Clone, Debug)]
pub enum ScriptTextureCmd {
    Create { name: String, width: u32, height: u32, format: String },
    UploadRgba8 { name: String, width: u32, height: u32, srgb: bool, bytes: Vec<u8> },
    DrawTextGrid { name: String, cols: u32, rows: u32, text: String, fg: [u8; 4], bg: [u8; 4] },
}

#[derive(Clone, Debug)]
pub struct DynamicSplatPointDto {
    pub pos: [f32; 3],
    pub scale: [f32; 3],
    pub rot: Option<[f32; 4]>,
    pub color: [u8; 3],
    pub opacity: f32,
    pub normal: [f32; 3],
    pub footprint: Option<u32>,
    pub outline_group_id: Option<u32>,
    pub ramp_id: Option<u32>,
    pub mat_slot: Option<u16>,
}

#[derive(Clone, Debug)]
pub struct ScriptSplatPatchCmd {
    pub entity: EntityId,
    pub offset: u32,
    pub splats: Vec<DynamicSplatPointDto>,
}

#[derive(Clone, Debug)]
pub struct ScriptSplatActiveCountCmd {
    pub entity: EntityId,
    pub count: u32,
}

/// Deferred Wind Field action executed by `EngineHost` (`wind_bridge`).
#[derive(Clone, Debug)]
pub enum ScriptWindAction {
    SetGlobal {
        direction: [f32; 3],
        speed: f32,
    },
    SetGuidingTarget {
        target: Option<[f32; 3]>,
        weight: f32,
    },
    AddImpulse {
        pos: [f32; 3],
        dir: [f32; 3],
        strength: f32,
        radius: f32,
        ttl: f32,
    },
}

/// Deferred Water simulation action executed by `EngineHost` (`water_bridge`).
#[derive(Clone, Debug)]
pub enum ScriptWaterAction {
    InjectWave {
        x: f32,
        z: f32,
        radius: f32,
        amplitude: f32,
        dir_xz: Option<[f32; 2]>,
    },
}

/// Deferred VFX / Ribbon action executed by `EngineHost::vfx`.
#[derive(Clone, Debug)]
pub enum ScriptVfxAction {
    Spawn {
        recipe: String,
        pos: [f32; 3],
        normal: [f32; 3],
        scale: f32,
    },
    Stop {
        handle: u64,
    },
    SetRibbonEmitting {
        entity: EntityId,
        emitting: bool,
    },
}

/// Deferred Material Contact Matrix action executed by `EngineHost::contacts` in FIFO order.
#[derive(Clone, Debug)]
pub enum ScriptContactAction {
    Emit {
        event: engine_contact::ContactEvent,
        chain_depth: u8,
    },
    MountMatrixUri {
        layer: String,
        uri: String,
        priority: i32,
    },
    MountMatrixAsset {
        layer: String,
        asset: engine_contact::ContactMatrixAsset,
        priority: i32,
    },
    UnmountMatrix {
        layer: String,
    },
    SetRule {
        layer: String,
        rule: engine_contact::ContactRule,
        priority: i32,
    },
    SetSurfaceParent {
        layer: String,
        child: String,
        parent: String,
        priority: i32,
    },
}

/// Deferred Debug / CVar / Profiler action emitted by Luau `ctx.debug.*` and applied by `EngineHost`.
#[derive(Clone, Debug)]
pub enum ScriptDebugAction {
    Draw {
        primitive: engine_debug::DebugPrimitive,
        color: [u8; 4],
        category: engine_debug::DebugDrawCategory,
        duration_sec: f32,
        thickness: f32,
    },
    ClearDraw,
    CVarSet {
        name: String,
        value: String,
    },
    ConsoleExec {
        line: String,
    },
    ProfileScope {
        name: String,
        duration_us: u64,
    },
}

/// Deferred Enhanced Input command emitted by Luau `ctx.input.*` and applied by `EngineHost`.
#[derive(Clone, Debug)]
pub enum ScriptInputAction {
    AddContext {
        player_index: u8,
        context: String,
        priority: i32,
    },
    RemoveContext {
        player_index: u8,
        context: String,
    },
    ClearContexts {
        player_index: u8,
    },
    ConsumeBuffered {
        player_index: u8,
        action: String,
    },
    BeginRebind {
        player_index: u8,
        context: String,
        action: String,
        mapping_index: usize,
        timeout_sec: f32,
    },
    CancelRebind,
    SaveOverrides {
        player_index: u8,
    },
    ResetOverrides {
        player_index: u8,
    },
    PlayRumble {
        player_index: u8,
        low_freq: f32,
        high_freq: f32,
        duration_sec: f32,
    },
    StopRumble {
        player_index: u8,
    },
}

/// Deferred audio action emitted by Luau `ctx.audio.*` and executed by `EngineHost::audio`.
#[derive(Clone, Debug)]
pub enum ScriptAudioAction {
    PostEvent {
        event: String,
        entity: Option<EntityId>,
        pos: Option<[f32; 3]>,
        assigned_playing_id: u32,
    },
    PlayFile {
        path: String,
        entity: Option<EntityId>,
        pos: Option<[f32; 3]>,
        volume: f32,
        looping: bool,
        assigned_playing_id: u32,
    },
    StopPlaying {
        playing_id: u32,
        transition_ms: i32,
    },
    StopEntity {
        entity: EntityId,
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
    pub fluid_impulses: Vec<([f32; 3], [f32; 3], f32, f32)>,
    pub cues: Vec<GameplayCueEvent>,
    pub dirty_instances: Vec<EntityId>,
    pub structure_changed: bool,
    pub terrain_craters: Vec<([f32; 2], f32, f32)>,
    pub terrain_trails: Vec<([f32; 2], TrailChannel, f32, f32)>,
    pub chem_injects: Vec<([f32; 2], f32, ElementKind, f32)>,
    pub destruct_blasts: Vec<(Option<EntityId>, [f32; 3], f32, f32)>,
    pub paint_actions: Vec<ScriptPaintAction>,
    pub audio_actions: Vec<ScriptAudioAction>,
    pub input_actions: Vec<ScriptInputAction>,
    pub debug_actions: Vec<ScriptDebugAction>,
    pub vfx_actions: Vec<ScriptVfxAction>,
    pub contact_actions: Vec<ScriptContactAction>,
    pub wind_actions: Vec<ScriptWindAction>,
    pub water_actions: Vec<ScriptWaterAction>,
    pub camera_actions: Vec<ScriptCameraAction>,
    pub sequence_actions: Vec<ScriptSequenceAction>,
    pub scene_actions: Vec<ScriptSceneAction>,
    pub bus_events: Vec<ScriptBusEvent>,
    pub cursor_locked: Option<bool>,
    pub cursor_relock_on_next_click: Option<bool>,
    pub ui_changed: bool,
    pub volumes_changed: bool,
    pub render_cmds: Vec<ScriptRenderExtCmd>,
    pub texture_cmds: Vec<ScriptTextureCmd>,
    pub splat_patches: Vec<ScriptSplatPatchCmd>,
    pub splat_active_counts: Vec<ScriptSplatActiveCountCmd>,
    pub logs: Vec<ScriptLogEntry>,
}

impl ScriptStepOutput {
    pub fn extend_from(&mut self, other: ScriptStepOutput) {
        self.impulses.extend(other.impulses);
        self.fluid_impulses.extend(other.fluid_impulses);
        self.cues.extend(other.cues);
        self.dirty_instances.extend(other.dirty_instances);
        self.structure_changed |= other.structure_changed;
        self.terrain_craters.extend(other.terrain_craters);
        self.terrain_trails.extend(other.terrain_trails);
        self.chem_injects.extend(other.chem_injects);
        self.destruct_blasts.extend(other.destruct_blasts);
        self.paint_actions.extend(other.paint_actions);
        self.audio_actions.extend(other.audio_actions);
        self.input_actions.extend(other.input_actions);
        self.debug_actions.extend(other.debug_actions);
        self.vfx_actions.extend(other.vfx_actions);
        self.contact_actions.extend(other.contact_actions);
        self.wind_actions.extend(other.wind_actions);
        self.water_actions.extend(other.water_actions);
        self.camera_actions.extend(other.camera_actions);
        self.sequence_actions.extend(other.sequence_actions);
        self.scene_actions.extend(other.scene_actions);
        self.bus_events.extend(other.bus_events);
        if other.cursor_locked.is_some() {
            self.cursor_locked = other.cursor_locked;
        }
        if other.cursor_relock_on_next_click.is_some() {
            self.cursor_relock_on_next_click = other.cursor_relock_on_next_click;
        }
        self.ui_changed |= other.ui_changed;
        self.volumes_changed |= other.volumes_changed;
        self.render_cmds.extend(other.render_cmds);
        self.texture_cmds.extend(other.texture_cmds);
        self.splat_patches.extend(other.splat_patches);
        self.splat_active_counts.extend(other.splat_active_counts);
        self.logs.extend(other.logs);
    }
}
