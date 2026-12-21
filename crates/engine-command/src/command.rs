use engine_anim::{AnimParamValue, BoneMask, LayerBlendMode};
use engine_core::camera::{
    MAX_CAMERA_DISTANCE, MAX_CAMERA_ORTHO_HALF_HEIGHT, MAX_CAMERA_PITCH_RAD, OrbitCamera,
    ProjectionMode,
};
use engine_core::dirty::DirtyFlags;
use engine_render_config::render_settings::{
    ColorManagementSettings, DebugView, DitherMode, EdgeSupersampleMode, FootprintShape,
    GlyphAsciiSettings, LightingSettings, PainterlySettings, PostProcessSettings, RenderSettings,
    SortMode, StylizationPipelineMode,
};
use engine_chemistry::ElementKind;
use engine_ecs::components::EntityId;
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_gameplay::NavGoal;
use engine_gas::{GameplayEffectDef, GameplayEvent, GameplayTag};
use engine_pcg::PcgWorldRecipe;
use engine_scene::scene_doc::SceneDoc;
use engine_splat::paint::{PaintMaterialPreset, PaintOp};
use engine_terrain::{TerrainBrushOp, TerrainGenConfig, TerrainSpline, TrailChannel};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CommandSource {
    Ui,
    Cli,
    Rpc,
    Replay,
    Agent,
    Ptc,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CameraPreset {
    Isometric,
    Perspective,
    Front,
    Top,
    Side,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SimControl {
    Edit,
    Play,
    Pause,
    Stop,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct CameraPatch {
    pub target: Option<[f32; 3]>,
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
    pub distance: Option<f32>,
    pub fov_y_deg: Option<f32>,
    pub ortho_half_height: Option<f32>,
    pub projection: Option<ProjectionMode>,
    pub pixel_snap: Option<bool>,
    pub auto_turntable: Option<bool>,
    pub turntable_speed: Option<f32>,
}

impl CameraPatch {
    pub fn apply_to(&self, cam: &mut OrbitCamera) {
        if let Some(t) = self.target {
            cam.target = glam::Vec3::from(t);
        }
        if let Some(y) = self.yaw {
            cam.yaw = y;
        }
        if let Some(p) = self.pitch {
            cam.pitch = p.clamp(-MAX_CAMERA_PITCH_RAD, MAX_CAMERA_PITCH_RAD);
        }
        if let Some(d) = self.distance {
            if d.is_finite() {
                cam.distance = d.clamp(0.5, MAX_CAMERA_DISTANCE);
                cam.sync_clip_planes();
            }
        }
        if let Some(fov) = self.fov_y_deg {
            cam.fov_y_deg = fov.clamp(10.0, 120.0);
        }
        if let Some(hh) = self.ortho_half_height {
            if hh.is_finite() {
                cam.ortho_half_height = hh.clamp(0.2, MAX_CAMERA_ORTHO_HALF_HEIGHT);
            }
        }
        if let Some(proj) = self.projection {
            cam.projection = proj;
        }
        if let Some(snap) = self.pixel_snap {
            cam.pixel_snap = snap;
        }
        if let Some(tt) = self.auto_turntable {
            cam.auto_turntable = tt;
        }
        if let Some(spd) = self.turntable_speed {
            cam.turntable_speed = spd;
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct RenderSettingsPatch {
    /// Optional 1-click preset applied before individual overrides (`"none"`, `"pixel"`, `"oil"`, `"impasto"`, `"watercolor"`, `"anime"`).
    pub style_preset: Option<String>,
    pub pipeline_mode: Option<StylizationPipelineMode>,
    pub pixel_scale: Option<u32>,
    pub sort_mode: Option<SortMode>,
    #[serde(default)]
    pub stochastic_alpha: Option<bool>,
    #[serde(default)]
    pub use_compact_32b_static: Option<bool>,
    pub splat_scale: Option<f32>,
    pub footprint_override: Option<Option<FootprintShape>>,
    pub footprint_softness: Option<f32>,
    pub bayer_alpha_dither: Option<bool>,
    pub use_color_ramps: Option<bool>,
    pub dither_mode: Option<DitherMode>,
    pub dither_strength: Option<f32>,
    pub outline_enabled: Option<bool>,
    pub outline_depth_thresh: Option<f32>,
    pub outline_normal_thresh: Option<f32>,
    pub outline_color_srgb: Option<[f32; 3]>,
    #[serde(default)]
    pub edge_supersample: Option<EdgeSupersampleMode>,
    pub sun_azimuth_deg: Option<f32>,
    pub sun_elevation_deg: Option<f32>,
    pub sun_color_srgb: Option<[f32; 3]>,
    #[serde(default)]
    pub sun_intensity: Option<f32>,
    pub relight_strength: Option<f32>,
    pub ambient_strength: Option<f32>,
    pub background_srgb: Option<[f32; 3]>,
    pub animate: Option<bool>,
    pub anim_speed: Option<f32>,
    pub debug_view: Option<DebugView>,
    pub lighting: Option<LightingSettings>,
    pub color: Option<ColorManagementSettings>,
    pub post: Option<PostProcessSettings>,
    pub volume: Option<engine_render_config::render_settings::VolumeSettings>,
    pub volumetric_fog: Option<engine_render_config::render_settings::VolumetricFogSettings>,
    #[serde(default)]
    pub painterly: Option<PainterlySettings>,
    #[serde(default)]
    pub glyph_ascii: Option<GlyphAsciiSettings>,
    #[serde(default)]
    pub debug_config: Option<engine_render_config::render_settings::RenderDebugConfig>,
    #[serde(default)]
    pub lod: Option<engine_render_config::render_settings::LodSettings>,
    #[serde(default)]
    pub sh_max_degree: Option<u8>,
    #[serde(default)]
    pub sh_strength: Option<f32>,
}

impl RenderSettingsPatch {
    pub fn apply_to(&self, s: &mut RenderSettings) -> DirtyFlags {
        let mut dirty = DirtyFlags::NONE;
        if let Some(ref preset) = self.style_preset {
            match preset.trim().to_ascii_lowercase().as_str() {
                "none" | "none_pbr" | "pbr" | "raw" | "off" | "desktop_realistic" | "realistic" => {
                    s.apply_none_pbr_preset();
                    dirty |= DirtyFlags::VIRTUAL_SIZE | DirtyFlags::UPDATE_PALETTE;
                }
                "web_mobile" | "web" | "mobile" => {
                    s.apply_web_mobile_preset();
                }
                "stylized_pbr_pixel" | "stylized" | "pixel" => {
                    s.apply_stylized_pbr_pixel_preset();
                    dirty |= DirtyFlags::VIRTUAL_SIZE | DirtyFlags::UPDATE_PALETTE;
                }
                "painterly" | "painterly_oil" | "oil" => {
                    s.apply_painterly_oil_preset();
                    dirty |= DirtyFlags::VIRTUAL_SIZE | DirtyFlags::UPDATE_PALETTE;
                }
                "painterly_impasto" | "impasto" => {
                    s.apply_painterly_impasto_preset();
                    dirty |= DirtyFlags::VIRTUAL_SIZE | DirtyFlags::UPDATE_PALETTE;
                }
                "painterly_watercolor" | "watercolor" => {
                    s.apply_painterly_watercolor_preset();
                    dirty |= DirtyFlags::VIRTUAL_SIZE | DirtyFlags::UPDATE_PALETTE;
                }
                "painterly_anime_cel" | "painterly_anime" | "anime_cel" | "anime" | "manga" => {
                    s.apply_painterly_anime_cel_preset();
                    dirty |= DirtyFlags::VIRTUAL_SIZE | DirtyFlags::UPDATE_PALETTE;
                }
                _ => {}
            }
        }
        if let Some(v) = self.pipeline_mode {
            s.pipeline_mode = v;
            dirty |= DirtyFlags::VIRTUAL_SIZE;
        }
        if let Some(v) = self.pixel_scale {
            s.pixel_scale = v.clamp(1, 8);
            dirty |= DirtyFlags::VIRTUAL_SIZE;
        }
        if let Some(v) = self.sort_mode {
            s.sort_mode = v;
        }
        if let Some(v) = self.stochastic_alpha {
            s.stochastic_alpha = v;
        }
        if let Some(v) = self.use_compact_32b_static {
            s.use_compact_32b_static = v;
        }
        if let Some(v) = self.splat_scale {
            s.splat_scale = v.clamp(0.1, 5.0);
        }
        if let Some(v) = self.sh_max_degree {
            s.sh_max_degree = v.min(3);
        }
        if let Some(v) = self.sh_strength {
            s.sh_strength = v.clamp(0.0, 2.0);
        }
        if let Some(v) = self.footprint_override {
            s.footprint_override = v;
        }
        if let Some(v) = self.footprint_softness {
            s.footprint_softness = v.clamp(0.005, 0.5);
        }
        if let Some(v) = self.bayer_alpha_dither {
            s.bayer_alpha_dither = v;
        }
        if let Some(v) = self.use_color_ramps {
            s.use_color_ramps = v;
            dirty |= DirtyFlags::UPDATE_PALETTE;
        }
        if let Some(v) = self.dither_mode {
            s.dither_mode = v;
        }
        if let Some(v) = self.dither_strength {
            s.dither_strength = v.clamp(0.0, 2.0);
        }
        if let Some(v) = self.outline_enabled {
            s.outline_enabled = v;
        }
        if let Some(v) = self.outline_depth_thresh {
            s.outline_depth_thresh = v.clamp(0.01, 10.0);
        }
        if let Some(v) = self.outline_normal_thresh {
            s.outline_normal_thresh = v.clamp(-1.0, 1.0);
        }
        if let Some(v) = self.outline_color_srgb {
            s.outline_color_srgb = v;
        }
        if let Some(v) = self.edge_supersample {
            s.edge_supersample = v;
        }
        if let Some(v) = self.sun_azimuth_deg {
            s.sun_azimuth_deg = v;
        }
        if let Some(v) = self.sun_elevation_deg {
            s.sun_elevation_deg = v.clamp(1.0, 89.5);
        }
        if let Some(v) = self.sun_color_srgb {
            s.sun_color_srgb = v;
        }
        if let Some(v) = self.sun_intensity {
            s.sun_intensity = v.max(0.0);
        }
        if let Some(v) = self.relight_strength {
            s.relight_strength = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.ambient_strength {
            s.ambient_strength = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.background_srgb {
            s.background_srgb = v;
        }
        if let Some(v) = self.animate {
            s.animate = v;
        }
        if let Some(v) = self.anim_speed {
            s.anim_speed = v.clamp(0.0, 10.0);
        }
        if let Some(v) = self.debug_view {
            s.debug_view = v;
        }
        if let Some(ref v) = self.lighting {
            s.lighting = v.clone();
        }
        if let Some(ref v) = self.color {
            s.color = v.clone();
        }
        if let Some(ref v) = self.post {
            s.post = v.clone();
        }
        if let Some(ref v) = self.volume {
            s.volume = v.clone();
            dirty.insert(DirtyFlags::VOLUMES);
        }
        if let Some(ref v) = self.volumetric_fog {
            s.volumetric_fog = v.clone();
            dirty.insert(DirtyFlags::VOLUMES);
        }
        if let Some(ref v) = self.painterly {
            s.painterly = v.clone();
        }
        if let Some(ref v) = self.glyph_ascii {
            s.glyph_ascii = v.clone();
        }
        if let Some(ref v) = self.debug_config {
            s.debug_config = v.clone();
        }
        if let Some(v) = self.lod {
            s.lod = v;
        }
        dirty
    }
}

/// Unified typed mutation command shared by egui Studio UI, offline CLI, and live JSON-RPC IPC.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineCommand {
    LoadPreset { name: String },
    LoadSceneDoc { doc: SceneDoc, reframe: bool },
    SpawnEntity { blueprint: EntityBlueprint },
    PatchEntity { id: EntityId, patch: EntityPatch },
    DeleteEntity { id: EntityId },
    RebakeSdf { resolution: f32 },
    SetCamera { patch: CameraPatch },
    SetCameraPreset { preset: CameraPreset },
    FrameCamera,
    SetRenderSettings { patch: RenderSettingsPatch },
    SelectPalette { name: String },
    SetPaletteSwatch { index: usize, rgb: [u8; 3] },
    SetSimControl { control: SimControl },
    StepSim { frames: u32, dt: Option<f32> },
    ApplyImpulse { pos: [f32; 3], impulse: [f32; 3], radius: f32 },
    GasActivateAbility {
        entity: EntityId,
        ability_id: String,
        #[serde(default)]
        target: Option<EntityId>,
    },
    GasCancelAbilities {
        entity: EntityId,
        tags: Vec<GameplayTag>,
    },
    GasApplyEffect {
        source: EntityId,
        target: EntityId,
        effect: GameplayEffectDef,
        #[serde(default)]
        set_by_caller: BTreeMap<String, f32>,
    },
    GasAddTag {
        entity: EntityId,
        tag: GameplayTag,
    },
    GasRemoveTag {
        entity: EntityId,
        tag: GameplayTag,
    },
    GasSendEvent {
        event: GameplayEvent,
    },
    ScriptReload {
        #[serde(default)]
        module: Option<String>,
    },
    AnimPlay {
        entity: EntityId,
        clip_or_state: String,
        #[serde(default)]
        crossfade: f32,
    },
    AnimPlayLayer {
        entity: EntityId,
        layer_name: String,
        clip_name: String,
        #[serde(default)]
        mask: Option<BoneMask>,
        #[serde(default)]
        mode: Option<LayerBlendMode>,
        #[serde(default)]
        blend_in: f32,
        #[serde(default)]
        blend_out: f32,
        #[serde(default)]
        looping: bool,
    },
    AnimSetParam {
        entity: EntityId,
        param: String,
        value: AnimParamValue,
    },
    AnimScrub {
        entity: EntityId,
        #[serde(default)]
        clip_or_state: Option<String>,
        time: f32,
    },
    TerrainGenerate {
        entity: EntityId,
        config: TerrainGenConfig,
    },
    TerrainBrushStroke {
        entity: EntityId,
        op: TerrainBrushOp,
    },
    TerrainAddSpline {
        entity: EntityId,
        spline: TerrainSpline,
    },
    /// Replace all control points on a `SplineComp` entity.
    SplineSetPoints {
        entity: EntityId,
        points: Vec<engine_curve::ControlPoint>,
        #[serde(default)]
        closed: Option<bool>,
    },
    /// Append or insert a control point onto a `SplineComp` entity.
    SplineAddPoint {
        entity: EntityId,
        point: engine_curve::ControlPoint,
        #[serde(default)]
        index: Option<usize>,
    },
    /// Move a single control point (and optionally adjust its handles/radius/width/bank).
    SplineMovePoint {
        entity: EntityId,
        index: usize,
        pos: [f32; 3],
        #[serde(default)]
        handle_in: Option<[f32; 3]>,
        #[serde(default)]
        handle_out: Option<[f32; 3]>,
        #[serde(default)]
        radius: Option<f32>,
        #[serde(default)]
        width: Option<f32>,
        #[serde(default)]
        bank_deg: Option<f32>,
    },
    /// Remove a control point by index from a `SplineComp` entity.
    SplineRemovePoint {
        entity: EntityId,
        index: usize,
    },
    /// Stamp a `SplineComp` entity onto a `TerrainComp` entity as a Road/River/Ridge spline.
    SplineApplyToTerrain {
        spline_entity: EntityId,
        terrain_entity: EntityId,
        #[serde(default)]
        kind: engine_terrain::TerrainSplineKind,
        #[serde(default = "default_spline_terrain_depth")]
        depth: f32,
        #[serde(default = "default_spline_terrain_falloff")]
        falloff: f32,
        #[serde(default)]
        biome_id: Option<u8>,
        #[serde(default)]
        flow_speed: Option<f32>,
    },
    TerrainReclassifyBiomes {
        entity: EntityId,
    },
    TerrainAddTrail {
        pos_xz: [f32; 2],
        channel: TrailChannel,
        #[serde(default = "default_trail_radius")]
        radius: f32,
        #[serde(default = "default_trail_strength")]
        strength: f32,
    },
    PcgCompileWorld {
        recipe: PcgWorldRecipe,
        #[serde(default = "default_true")]
        seed_chemistry: bool,
        #[serde(default)]
        replace_world: bool,
    },
    ChemistryInject {
        #[serde(default)]
        entity: Option<EntityId>,
        pos_xz: [f32; 2],
        radius: f32,
        element: ElementKind,
        #[serde(default = "default_trail_strength")]
        strength: f32,
        #[serde(default)]
        edit_persistent: bool,
    },
    ChemistryStep {
        #[serde(default = "default_one_step")]
        steps: u32,
        #[serde(default)]
        dt: Option<f32>,
        #[serde(default)]
        edit_persistent: bool,
    },
    DestructCarve {
        entity: EntityId,
        world_center: [f32; 3],
        radius: f32,
        #[serde(default = "default_blast_power")]
        power: f32,
    },
    DestructBlast {
        #[serde(default)]
        entity: Option<EntityId>,
        world_center: [f32; 3],
        radius: f32,
        #[serde(default = "default_blast_power")]
        power: f32,
        #[serde(default)]
        edit_persistent: bool,
    },
    DestructReset {
        entity: EntityId,
    },
    SplatPaintStroke {
        entity: EntityId,
        op: PaintOp,
    },
    SplatPaintClear {
        entity: EntityId,
    },
    SplatPaintSetPalette {
        entity: EntityId,
        palette: Vec<PaintMaterialPreset>,
    },
    SpriteExtrudeToDestructible {
        entity: EntityId,
    },
    NavBake {
        #[serde(default)]
        entity: Option<EntityId>,
        #[serde(default)]
        edit_persistent: bool,
    },
    NavSetGoal {
        entity: EntityId,
        goal: NavGoal,
        #[serde(default)]
        edit_persistent: bool,
    },
    CharMove {
        entity: EntityId,
        wish_xz: [f32; 2],
        #[serde(default)]
        jump: bool,
        #[serde(default)]
        sprint: bool,
        #[serde(default)]
        duration: Option<f32>,
    },
    CharTeleport {
        entity: EntityId,
        pos: [f32; 3],
        #[serde(default)]
        edit_persistent: bool,
    },
    AudioPostEvent {
        event: String,
        #[serde(default)]
        entity: Option<EntityId>,
        #[serde(default)]
        pos: Option<[f32; 3]>,
    },
    AudioStopAll,
    AudioSetRtpc {
        name: String,
        value: f32,
        #[serde(default)]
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
    AudioLoadBank {
        bank: String,
    },
    AudioUnloadBank {
        bank: String,
    },
    AudioBusSet {
        bus: String,
        #[serde(default)]
        volume_db: Option<f32>,
        #[serde(default)]
        mute: Option<bool>,
        #[serde(default)]
        solo: Option<bool>,
        #[serde(default)]
        bypass_fx: Option<bool>,
    },
    AudioSwitchBackend {
        backend: engine_audio::AudioBackendKind,
    },
    Undo { steps: usize },
    Redo { steps: usize },
    Checkpoint { name: String },
    Rollback { name: String },
}

impl EngineCommand {
    /// Explicit effect access mode (UE 5.9 ToolAccessMode / Verse effect discipline).
    pub fn access_mode(&self) -> crate::tool_registry::ToolAccessMode {
        use crate::tool_registry::ToolAccessMode;
        match self {
            EngineCommand::ScriptReload { .. } => ToolAccessMode::ScriptExec,
            EngineCommand::LoadSceneDoc { .. }
            | EngineCommand::LoadPreset { .. }
            | EngineCommand::PcgCompileWorld { .. }
            | EngineCommand::AudioLoadBank { .. }
            | EngineCommand::AudioUnloadBank { .. }
            | EngineCommand::AudioSwitchBackend { .. } => ToolAccessMode::AssetWrite,
            _ => ToolAccessMode::SceneWrite,
        }
    }

    /// Entity IDs directly mutated or deleted by this command (checked against human locks in `CommandBus`).
    pub fn mutated_entity_ids(&self) -> Vec<u64> {
        match self {
            EngineCommand::PatchEntity { id, .. }
            | EngineCommand::DeleteEntity { id } => vec![id.0],
            EngineCommand::TerrainGenerate { entity, .. }
            | EngineCommand::TerrainBrushStroke { entity, .. }
            | EngineCommand::TerrainAddSpline { entity, .. }
            | EngineCommand::TerrainReclassifyBiomes { entity }
            | EngineCommand::SplineSetPoints { entity, .. }
            | EngineCommand::SplineAddPoint { entity, .. }
            | EngineCommand::SplineMovePoint { entity, .. }
            | EngineCommand::SplineRemovePoint { entity, .. }
            | EngineCommand::DestructCarve { entity, .. }
            | EngineCommand::DestructReset { entity }
            | EngineCommand::SplatPaintStroke { entity, .. }
            | EngineCommand::SplatPaintClear { entity }
            | EngineCommand::SplatPaintSetPalette { entity, .. }
            | EngineCommand::SpriteExtrudeToDestructible { entity }
            | EngineCommand::CharTeleport { entity, .. } => vec![entity.0],
            EngineCommand::SplineApplyToTerrain {
                spline_entity,
                terrain_entity,
                ..
            } => vec![spline_entity.0, terrain_entity.0],
            EngineCommand::DestructBlast { entity: Some(e), .. } => vec![e.0],
            _ => Vec::new(),
        }
    }
}

/// Unified read-only query enum shared across CLI and live JSON-RPC IPC.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineQuery {
    SceneInspect,
    EntityList { tag: Option<String> },
    EntityGet { id: EntityId },
    SdfEval { pos: [f32; 3] },
    Raycast { origin: [f32; 3], dir: [f32; 3], max_dist: f32 },
    VolumeTransmittanceRay { from: [f32; 3], to: [f32; 3] },
    PickPixel { px: [u32; 2] },
    AabbQuery { min: [f32; 3], max: [f32; 3] },
    CameraGet,
    StyleGet,
    PaletteList,
    HistoryList,
    SchemaDump { target: String },
    RuntimeMetrics,
    GasInspect { entity: EntityId },
    AnimInspect { entity: EntityId },
    TerrainInspect { entity: EntityId },
    SplineInspect { entity: EntityId },
    SplineSample {
        entity: EntityId,
        /// Distance (or normalized `[0, 1]` when `normalized == true`).
        t: f32,
        #[serde(default)]
        normalized: bool,
    },
    SplineClosestPoint {
        entity: EntityId,
        world_pos: [f32; 3],
    },
    TerrainSample {
        #[serde(default)]
        entity: Option<EntityId>,
        x: f32,
        z: f32,
    },
    PcgInspect {
        #[serde(default)]
        entity: Option<EntityId>,
    },
    ChemistryInspect {
        #[serde(default)]
        entity: Option<EntityId>,
    },
    ChemistrySample {
        #[serde(default)]
        entity: Option<EntityId>,
        x: f32,
        z: f32,
    },
    DestructInspect {
        entity: EntityId,
    },
    NavInspect {
        #[serde(default)]
        entity: Option<EntityId>,
    },
    NavFindPath {
        #[serde(default)]
        entity: Option<EntityId>,
        from: [f32; 3],
        to: [f32; 3],
        #[serde(default = "default_true")]
        avoid_hazards: bool,
    },
    CharInspect {
        entity: EntityId,
    },
    TriggerInspect {
        #[serde(default)]
        entity: Option<EntityId>,
    },
    AudioInspect,
    AudioParseWwiseManifest {
        path: String,
    },
    ScriptLogs {
        #[serde(default)]
        limit: Option<usize>,
    },
}

fn default_trail_radius() -> f32 {
    0.45
}
fn default_trail_strength() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_one_step() -> u32 {
    1
}
fn default_blast_power() -> f32 {
    5.0
}
fn default_spline_terrain_depth() -> f32 {
    0.45
}
fn default_spline_terrain_falloff() -> f32 {
    0.75
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CommandReceipt {
    pub command_id: u64,
    pub source: CommandSource,
    pub label: String,
    pub dirty_bits: u32,
    pub affected_entity: Option<EntityId>,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HistoryEntryInfo {
    pub id: u64,
    pub source: CommandSource,
    pub label: String,
    pub undoable: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_settings_patch_applies_none_mode_and_edge_supersample() {
        let mut s = RenderSettings::default();
        s.pixel_scale = 4;

        let dirty = RenderSettingsPatch {
            pipeline_mode: Some(StylizationPipelineMode::None),
            stochastic_alpha: Some(true),
            edge_supersample: Some(EdgeSupersampleMode::EdgeCoverage2x2),
            ..Default::default()
        }
        .apply_to(&mut s);

        assert!(dirty.contains(DirtyFlags::VIRTUAL_SIZE));
        assert_eq!(s.pipeline_mode, StylizationPipelineMode::None);
        assert_eq!(s.effective_pixel_scale(), 1);
        assert_eq!(s.pixel_scale, 4, "switching to None must preserve saved pixel_scale");
        assert!(s.stochastic_alpha);
        assert_eq!(s.edge_supersample, EdgeSupersampleMode::EdgeCoverage2x2);

        let preset_dirty = RenderSettingsPatch {
            style_preset: Some("none_pbr".into()),
            ..Default::default()
        }
        .apply_to(&mut s);
        assert!(preset_dirty.contains(DirtyFlags::VIRTUAL_SIZE));
        assert_eq!(s.pipeline_mode, StylizationPipelineMode::None);
        assert!(!s.outline_enabled);
        assert!(!s.bayer_alpha_dither);
    }

    #[test]
    fn camera_patch_supports_large_scale_distance_and_syncs_clip_planes() {
        let mut cam = OrbitCamera::new_isometric();
        // Conventional small distance preserves 0.1 / 120.0 defaults
        CameraPatch {
            distance: Some(12.0),
            ortho_half_height: Some(5.0),
            ..Default::default()
        }
        .apply_to(&mut cam);
        assert_eq!(cam.distance, 12.0);
        assert_eq!(cam.ortho_half_height, 5.0);
        assert_eq!(cam.near, 0.1);
        assert_eq!(cam.far, 120.0);

        // Large whitebox distance expands both far AND near cleanly (preventing 140,000x ratio)
        CameraPatch {
            distance: Some(4000.0),
            ortho_half_height: Some(2000.0),
            ..Default::default()
        }
        .apply_to(&mut cam);
        assert_eq!(cam.distance, MAX_CAMERA_DISTANCE);
        assert_eq!(cam.ortho_half_height, MAX_CAMERA_ORTHO_HALF_HEIGHT);
        assert_eq!(cam.far, 14_000.0);
        assert!((cam.near - 1.75).abs() < 1e-4);
        assert!(cam.far / cam.near <= 8000.5);

        // Patching back to close-up distance shrinks near to prevent clipping target
        CameraPatch {
            distance: Some(1.0),
            ..Default::default()
        }
        .apply_to(&mut cam);
        assert_eq!(cam.distance, 1.0);
        assert_eq!(cam.far, 14_000.0);
        assert!((cam.near - 0.2).abs() < 1e-4);

        // Non-finite distance / ortho values are ignored
        CameraPatch {
            distance: Some(f32::NAN),
            ortho_half_height: Some(f32::INFINITY),
            ..Default::default()
        }
        .apply_to(&mut cam);
        assert_eq!(cam.distance, 1.0);
        assert_eq!(cam.ortho_half_height, MAX_CAMERA_ORTHO_HALF_HEIGHT);
    }
}
