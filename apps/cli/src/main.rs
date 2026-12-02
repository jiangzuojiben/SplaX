mod rpc_client;

use clap::{Parser, Subcommand, ValueEnum};
use engine_assets::asset_server::AssetServer;
use engine_assets::loader::{load_asset_from_path, save_ink_raw_buffer};
use engine_command::bus::{CommandBus, EngineState};
use engine_command::command::{
    CameraPreset, CommandSource, EngineCommand, EngineQuery, RenderSettingsPatch, SimControl,
};
use engine_command::schema::dump_schema;
use engine_ecs::components::{AbilitySystemComp, EntityId};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_gas::{
    DurationPolicy, GameplayEffectDef, GameplayEffectModifier, GameplayEvent, GameplayTag,
    ModifierMagnitude, ModifierOp,
};
use engine_gpu::context::GpuContext;
use engine_gpu::splat_pool::GpuSplatPool;
use engine_physics_mpm::solver::MpmSolver;
use engine_render::observability::{
    diff_png_files, render_diagnostic_passes, render_turnaround_contact_sheet,
};
use engine_render::pipeline::SplatRenderer;
use engine_render::settings::{DebugView, DitherMode};
use engine_runtime::ipc::discover_instances;
use engine_scene::scene_doc::{
    SceneDoc, assemble_scene_instances, builtin_world_by_name, collect_scene_lighting_input,
    resolve_effective_render_settings, resolve_picked_entity, resolve_primary_camera,
    world_from_external_splat_file,
};
use engine_script::LuauRuntime;
use rpc_client::RpcClient;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

mod exit_code {
    pub const OK: i32 = 0;
    pub const INTERNAL: i32 = 1;
    pub const VALIDATION: i32 = 2;
    pub const NOT_FOUND: i32 = 3;
    pub const ASSERTION_FAILED: i32 = 5;
}

#[derive(Debug)]
struct CliErr {
    code: i32,
    tag: &'static str,
    message: String,
    data: Option<serde_json::Value>,
}

impl CliErr {
    fn validation(msg: impl Into<String>) -> Self {
        Self {
            code: exit_code::VALIDATION,
            tag: "validation_error",
            message: msg.into(),
            data: None,
        }
    }
    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            code: exit_code::NOT_FOUND,
            tag: "not_found",
            message: msg.into(),
            data: None,
        }
    }
    fn assertion_with_data(msg: impl Into<String>, data: serde_json::Value) -> Self {
        Self {
            code: exit_code::ASSERTION_FAILED,
            tag: "assertion_failed",
            message: msg.into(),
            data: Some(data),
        }
    }
    fn internal(msg: impl Into<String>) -> Self {
        Self {
            code: exit_code::INTERNAL,
            tag: "internal_error",
            message: msg.into(),
            data: None,
        }
    }
    fn from_rpc(e: (i32, &'static str, String)) -> Self {
        Self {
            code: e.0,
            tag: e.1,
            message: e.2,
            data: None,
        }
    }
}

#[derive(Serialize)]
struct CliEnvelope<T: Serialize> {
    ok: bool,
    mode: String,
    elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<T>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<CliErrorBody>,
}

#[derive(Serialize)]
struct CliErrorBody {
    code: &'static str,
    message: String,
}

#[derive(Parser)]
#[command(
    name = "claw",
    about = "CodeClaw — Agent-Native Dual-Mode Pixel Gaussian Splat Engine CLI"
)]
struct Cli {
    /// Emit structured JSON envelope on stdout (logs strictly on stderr)
    #[arg(long, global = true)]
    json: bool,

    /// Attach to a live running Studio or Player instance ('auto', PID, or http://127.0.0.1:PORT/rpc)
    #[arg(long, global = true)]
    attach: Option<String>,

    /// Explicit Bearer token when attaching directly via URL
    #[arg(long, global = true)]
    token: Option<String>,

    /// Offline scene file (.ron / .json / .splat / .ply / .bin)
    #[arg(long, global = true)]
    scene: Option<PathBuf>,

    /// Built-in preset name when no --scene file is supplied
    #[arg(long, global = true)]
    preset: Option<String>,

    /// Save mutated scene back to the input --scene path in Offline mode
    #[arg(long, global = true)]
    in_place: bool,

    /// Save mutated scene to a specific output .ron / .json path in Offline mode
    #[arg(long, global = true)]
    out: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Discover live attachable Studio / Player instances
    Instances {
        #[command(subcommand)]
        action: InstancesAction,
    },
    /// Inspect, validate, and mutate ECS scene documents & entities
    Scene {
        #[command(subcommand)]
        action: SceneAction,
    },
    /// Analytic SDF evaluation and baking commands
    Sdf {
        #[command(subcommand)]
        action: SdfAction,
    },
    /// Asset inspection
    Asset {
        #[command(subcommand)]
        action: AssetAction,
    },
    /// Smolder sparse volume (.cvol) baking, inspection, and LOS transmittance raycasting
    Volume {
        #[command(subcommand)]
        action: VolumeAction,
    },
    /// Query or adjust camera parameters
    Camera {
        #[command(subcommand)]
        action: CameraAction,
    },
    /// Query or adjust pixel-art style & palettes
    Style {
        #[command(subcommand)]
        action: StyleAction,
    },
    /// Headless or live visual rendering, turnaround contact sheets, passes, and regression diff
    Render {
        #[command(subcommand)]
        action: RenderAction,
    },
    /// Spatial and structural queries (raycast, GPU pick, AABB, entity tags)
    Query {
        #[command(subcommand)]
        action: QueryAction,
    },
    /// Control Edit/Play/Pause/Step/Stop simulation state (primarily live --attach mode)
    Runtime {
        #[command(subcommand)]
        action: RuntimeAction,
    },
    /// Unified 6-material WGSL MLS-MPM physics stepping, impulses, and telemetry
    Physics {
        #[command(subcommand)]
        action: PhysicsAction,
    },
    /// Undo/Redo, Checkpoints, Rollback, and JSONL batch replay
    History {
        #[command(subcommand)]
        action: HistoryAction,
    },
    /// Dump machine-readable JSON Schemas or live OpenRPC discovery
    Schema {
        #[command(subcommand)]
        action: SchemaAction,
    },
    /// Unreal-style Gameplay Ability System (GAS): inspect attributes/tags/effects, activate abilities, send events
    Gas {
        #[command(subcommand)]
        action: GasAction,
    },
    /// Luau scripting runtime: syntax check, hot-reload, and script console logs
    Script {
        #[command(subcommand)]
        action: ScriptAction,
    },
}

#[derive(Subcommand)]
enum GasAction {
    /// Inspect an entity's AttributeSet, active GameplayTags, active GameplayEffects & granted abilities
    Inspect { entity_id: u64 },
    /// Activate a granted GameplayAbility on an entity (in offline mode, steps `frames` ticks after activation)
    Activate {
        entity_id: u64,
        ability_id: String,
        #[arg(long)]
        target: Option<u64>,
        #[arg(long, default_value_t = 30)]
        frames: u32,
    },
    /// Cancel active abilities matching a GameplayTag
    Cancel { entity_id: u64, tag: String },
    /// Add or remove a loose GameplayTag on an entity
    Tag {
        entity_id: u64,
        /// Operation: add | remove
        op: String,
        tag: String,
    },
    /// Apply a GameplayEffect (from shorthand flags or full JSON/file) onto a target entity
    ApplyEffect {
        target_id: u64,
        /// Source/instigator entity ID (defaults to `target_id` if omitted)
        #[arg(long)]
        source: Option<u64>,
        /// Effect identifier (when building from shorthand flags)
        #[arg(long, default_value = "GE.CliEffect")]
        id: String,
        /// Full `GameplayEffectDef` JSON string (mutually exclusive with `--effect-file`)
        #[arg(long)]
        effect_json: Option<String>,
        /// Path to a JSON file containing a full `GameplayEffectDef`
        #[arg(long)]
        effect_file: Option<PathBuf>,
        /// Attribute to modify (shorthand, e.g. Health, Mana, Armor, MoveSpeed)
        #[arg(long)]
        attr: Option<String>,
        /// Modifier operation: add | multiply | divide | override
        #[arg(long, default_value = "add")]
        op: String,
        /// Modifier scalar magnitude (shorthand, e.g. -25.0 or 1.25)
        #[arg(long, allow_hyphen_values = true)]
        value: Option<f32>,
        /// Effect duration in seconds (omit for Instant; mutually exclusive with `--infinite`)
        #[arg(long)]
        duration: Option<f32>,
        /// Make this an Infinite duration effect
        #[arg(long, default_value_t = false)]
        infinite: bool,
        /// Optional periodic tick interval in seconds (for Duration/Infinite effects)
        #[arg(long)]
        period: Option<f32>,
        /// Execute periodic tick immediately on application
        #[arg(long, default_value_t = false)]
        execute_on_apply: bool,
        /// GameplayTag granted while effect is active (repeatable)
        #[arg(long = "grant-tag")]
        grant_tags: Vec<String>,
        /// GameplayCue tag emitted by this effect (repeatable)
        #[arg(long = "cue")]
        cues: Vec<String>,
        /// SetByCaller key=value override (repeatable, e.g. `--set-by-caller Data.Damage=-35`)
        #[arg(long = "set-by-caller")]
        set_by_caller: Vec<String>,
        /// Offline mode: number of simulation ticks (1/60s) to step after applying the effect
        #[arg(long, default_value_t = 1)]
        frames: u32,
    },
    /// Send a GameplayEvent to wake waiting AbilityTask.wait_event coroutines or ScriptComp.on_event
    Event {
        target_id: u64,
        tag: String,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        magnitude: f32,
        /// Instigator entity ID (0 = system/CLI)
        #[arg(long, default_value_t = 0)]
        instigator: u64,
        /// Optional JSON payload delivered to Luau `on_event` / `wait_event` (e.g. `'{"ability":"Ability.CliStrike"}'`)
        #[arg(long)]
        payload: Option<String>,
        /// Offline mode: number of simulation ticks (1/60s) to step after queueing the event
        #[arg(long, default_value_t = 1)]
        frames: u32,
    },
}

#[derive(Subcommand)]
enum ScriptAction {
    /// Syntax-check a `.luau` script file offline without executing it
    Check { path: PathBuf },
    /// Hot-reload Luau scripts (all or a specific module) on a live instance
    Reload {
        #[arg(long)]
        module: Option<String>,
    },
    /// Read recent Luau runtime log / error entries
    Logs {
        #[arg(long, default_value_t = 32)]
        limit: usize,
    },
}

#[derive(Subcommand)]
enum InstancesAction {
    List,
}

#[derive(Subcommand)]
enum VolumeAction {
    /// Bake a procedural preset or dense JSON grid into a Smolder 4-bit sparse .cvol binary asset
    Bake {
        /// Preset: smoke_plume | cumulus_cloud | explosion_fireball | toxic_mist
        #[arg(long, default_value = "smoke_plume")]
        preset: String,
        /// Optional dense JSON volume input (overrides --preset)
        #[arg(long)]
        from_json: Option<PathBuf>,
        /// Output .cvol binary path
        #[arg(long)]
        out: PathBuf,
        /// Grid resolution per axis (16..=64)
        #[arg(long, default_value_t = 32)]
        res: u32,
        /// Number of animated frames
        #[arg(long, default_value_t = 1)]
        frames: u32,
        /// Playback FPS
        #[arg(long, default_value_t = 12.0)]
        fps: f32,
    },
    /// Inspect a .cvol binary asset (bricks, occupancy ratio, mip chain, GI occlusion grid)
    Inspect {
        path: PathBuf,
    },
    /// Evaluate Beer-Lambert line-of-sight transmittance across active volumes in the scene
    Los {
        #[arg(long, allow_hyphen_values = true)]
        from: String,
        #[arg(long, allow_hyphen_values = true)]
        to: String,
    },
    /// Fit a Smolder `.cvol` asset or procedural preset into a Native Volumetric Gaussian cloud (`.splat` or 64B `.bin`)
    FitGaussians {
        /// Optional input `.cvol` binary asset path (overrides --preset)
        #[arg(long = "in")]
        input: Option<PathBuf>,
        /// Procedural preset when --in is omitted: cumulus_cloud | smoke_plume | explosion_fireball | toxic_mist
        #[arg(long, default_value = "cumulus_cloud")]
        preset: String,
        /// Target number of 3D Volumetric Gaussians (8..=4096)
        #[arg(long, default_value_t = 320)]
        count: usize,
        /// Deterministic RNG seed
        #[arg(long, default_value_t = 42)]
        seed: u32,
        /// Bake resolution when using --preset (16..=48)
        #[arg(long, default_value_t = 32)]
        res: u32,
        /// Output path (`.bin` for lossless 64B SplatGpu raw format, `.splat` for 32B standard format)
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum SceneAction {
    Inspect,
    Validate,
    Preset { name: String },
    Save { path: PathBuf },
    EntityList {
        #[arg(long)]
        tag: Option<String>,
    },
    EntityGet { id: u64 },
    EntitySpawn { json_blueprint: String },
    EntityPatch { id: u64, json_patch: String },
    EntityActive {
        id: u64,
        #[arg(action = clap::ArgAction::Set)]
        active: bool,
    },
    EntityDelete { id: u64 },
}

#[derive(Subcommand)]
enum SdfAction {
    Eval {
        #[arg(allow_hyphen_values = true)]
        x: f32,
        #[arg(allow_hyphen_values = true)]
        y: f32,
        #[arg(allow_hyphen_values = true)]
        z: f32,
    },
    Bake {
        #[arg(long)]
        res: Option<f32>,
        #[arg(long)]
        out: PathBuf,
    },
    Rebake {
        #[arg(long)]
        res: f32,
    },
}

#[derive(Subcommand)]
enum AssetAction {
    Stats { path: PathBuf },
}

#[derive(Subcommand)]
enum CameraAction {
    Get,
    Frame,
    Preset {
        #[arg(value_enum)]
        preset: CliCameraPreset,
    },
}

#[derive(Copy, Clone, ValueEnum)]
enum CliCameraPreset {
    Isometric,
    Perspective,
    Front,
    Top,
    Side,
}

impl From<CliCameraPreset> for CameraPreset {
    fn from(p: CliCameraPreset) -> Self {
        match p {
            CliCameraPreset::Isometric => CameraPreset::Isometric,
            CliCameraPreset::Perspective => CameraPreset::Perspective,
            CliCameraPreset::Front => CameraPreset::Front,
            CliCameraPreset::Top => CameraPreset::Top,
            CliCameraPreset::Side => CameraPreset::Side,
        }
    }
}

#[derive(Subcommand)]
enum StyleAction {
    Get,
    PaletteList,
    PaletteSelect { name: String },
    Set {
        #[arg(long)]
        pixel_scale: Option<u32>,
        #[arg(long)]
        splat_scale: Option<f32>,
        #[arg(long)]
        dither: Option<String>,
        #[arg(long)]
        dither_strength: Option<f32>,
        #[arg(long)]
        outline: Option<bool>,
    },
}

#[derive(Copy, Clone, ValueEnum)]
enum CliPass {
    Final,
    Raw,
    Normals,
    Depth,
    Kind,
    MpmVel,
    MpmStress,
    Shadows,
    Ao,
    IndirectGi,
    Reflections,
    VolumeSegments,
    VolumeShadows,
    VolumeGroups,
    VolumeDensity,
    VolSplatTransmittance,
    VolSplatOverdraw,
}

impl From<CliPass> for DebugView {
    fn from(p: CliPass) -> Self {
        match p {
            CliPass::Final => DebugView::Final,
            CliPass::Raw => DebugView::RawSplats,
            CliPass::Normals => DebugView::Normals,
            CliPass::Depth => DebugView::Depth,
            CliPass::Kind => DebugView::KindId,
            CliPass::MpmVel => DebugView::MpmVelocity,
            CliPass::MpmStress => DebugView::MpmStress,
            CliPass::Shadows => DebugView::Shadows,
            CliPass::Ao => DebugView::Ao,
            CliPass::IndirectGi => DebugView::IndirectGi,
            CliPass::Reflections => DebugView::Reflections,
            CliPass::VolumeSegments => DebugView::VolumeSegments,
            CliPass::VolumeShadows => DebugView::VolumeShadows,
            CliPass::VolumeGroups => DebugView::VolumeAdaptiveGroups,
            CliPass::VolumeDensity => DebugView::VolumeDensity,
            CliPass::VolSplatTransmittance => DebugView::VolSplatTransmittance,
            CliPass::VolSplatOverdraw => DebugView::VolSplatOverdraw,
        }
    }
}

#[derive(Subcommand)]
enum RenderAction {
    Shot {
        #[arg(long, default_value = "render.png")]
        out: PathBuf,
        #[arg(long, default_value_t = 960)]
        width: u32,
        #[arg(long, default_value_t = 600)]
        height: u32,
        #[arg(long, default_value_t = 3)]
        scale: u32,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
        #[arg(long, value_enum, default_value_t = CliPass::Final)]
        pass: CliPass,
        #[arg(long)]
        palette: Option<String>,
        #[arg(long)]
        dither: Option<String>,
        /// Optional render style preset: stylized | hd2d | true_color
        #[arg(long)]
        style_preset: Option<String>,
        /// Optional Track B Volumetric Gaussian blend mode: auto | sorted | stoch1 | stoch4
        #[arg(long)]
        vol_splat_blend: Option<String>,
    },
    Turn {
        #[arg(long, default_value = "turnaround.png")]
        out: PathBuf,
        #[arg(long, default_value_t = 8)]
        angles: u32,
        #[arg(long, default_value_t = 4)]
        cols: u32,
        #[arg(long, default_value_t = 360)]
        tile_width: u32,
        #[arg(long, default_value_t = 270)]
        tile_height: u32,
        #[arg(long, default_value_t = 3)]
        scale: u32,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
    },
    Passes {
        #[arg(long, default_value = "passes_out")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 640)]
        width: u32,
        #[arg(long, default_value_t = 400)]
        height: u32,
        #[arg(long, default_value_t = 3)]
        scale: u32,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
    },
    Diff {
        baseline: PathBuf,
        candidate: PathBuf,
        #[arg(long)]
        out_diff: Option<PathBuf>,
        #[arg(long, default_value_t = 0.01)]
        max_rmse: f64,
        #[arg(long, default_value_t = 1.0)]
        max_diff_pct: f64,
    },
}

#[derive(Subcommand)]
enum QueryAction {
    Raycast {
        #[arg(long, allow_hyphen_values = true)]
        ox: f32,
        #[arg(long, allow_hyphen_values = true)]
        oy: f32,
        #[arg(long, allow_hyphen_values = true)]
        oz: f32,
        #[arg(long, allow_hyphen_values = true)]
        dx: f32,
        #[arg(long, allow_hyphen_values = true)]
        dy: f32,
        #[arg(long, allow_hyphen_values = true)]
        dz: f32,
        #[arg(long, default_value_t = 40.0)]
        max_dist: f32,
    },
    Pick {
        #[arg(long)]
        x: u32,
        #[arg(long)]
        y: u32,
        #[arg(long, default_value_t = 960)]
        width: u32,
        #[arg(long, default_value_t = 600)]
        height: u32,
        #[arg(long, default_value_t = 3)]
        scale: u32,
    },
    Aabb {
        #[arg(long, allow_hyphen_values = true)]
        min_x: f32,
        #[arg(long, allow_hyphen_values = true)]
        min_y: f32,
        #[arg(long, allow_hyphen_values = true)]
        min_z: f32,
        #[arg(long, allow_hyphen_values = true)]
        max_x: f32,
        #[arg(long, allow_hyphen_values = true)]
        max_y: f32,
        #[arg(long, allow_hyphen_values = true)]
        max_z: f32,
    },
    Entities {
        #[arg(long)]
        tag: Option<String>,
    },
}

#[derive(Subcommand)]
enum RuntimeAction {
    Play,
    Pause,
    Stop,
    Step {
        #[arg(long, default_value_t = 1)]
        frames: u32,
        #[arg(long)]
        dt: Option<f32>,
    },
    Metrics,
}

#[derive(Subcommand)]
enum PhysicsAction {
    /// Inspect MPM particle, rigid body, cloth sheet, force field, and collider counts
    Status,
    /// Step MPM simulation deterministically (offline headless GPU or live --attach) and optionally render PNG/heatmap
    Step {
        #[arg(long, default_value_t = 30)]
        frames: u32,
        #[arg(long, default_value_t = 1.0 / 60.0)]
        dt: f32,
        #[arg(long)]
        out_png: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliPass::Final)]
        pass: CliPass,
        #[arg(long, default_value_t = 960)]
        width: u32,
        #[arg(long, default_value_t = 600)]
        height: u32,
        #[arg(long, default_value_t = 3)]
        scale: u32,
        #[arg(long, allow_hyphen_values = true)]
        impulse_x: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        impulse_y: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        impulse_z: Option<f32>,
        #[arg(long, default_value_t = 1.6)]
        impulse_radius: f32,
    },
    /// Apply a radial velocity impulse at (x, y, z)
    Impulse {
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        x: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.8)]
        y: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        z: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        ix: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 5.0)]
        iy: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        iz: f32,
        #[arg(long, default_value_t = 1.6)]
        radius: f32,
    },
    /// Read back particle numerical stability stats (nan_count, avg/max speed, min/max Y)
    Stats,
}

#[derive(Subcommand)]
enum HistoryAction {
    List,
    Undo {
        #[arg(long, default_value_t = 1)]
        steps: usize,
    },
    Redo {
        #[arg(long, default_value_t = 1)]
        steps: usize,
    },
    Checkpoint { name: String },
    Rollback { name: String },
    Replay { file: PathBuf },
}

#[derive(Subcommand)]
enum SchemaAction {
    Dump {
        #[arg(long, default_value = "all")]
        target: String,
    },
    Discover,
}

fn load_offline_state(scene: Option<&Path>, preset: Option<&str>) -> Result<EngineState, CliErr> {
    if let Some(p) = scene {
        if !p.exists() {
            return Err(CliErr::not_found(format!(
                "Scene file not found: {}",
                p.display()
            )));
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "ron" || ext == "json" {
            let doc = SceneDoc::load_from_path(p).map_err(CliErr::validation)?;
            return Ok(EngineState::from_world(doc.to_world()));
        }
        let mut assets = AssetServer::new();
        let world = world_from_external_splat_file(p, &mut assets).map_err(CliErr::internal)?;
        return Ok(EngineState::from_world_and_assets(world, assets));
    }

    if let Some(name) = preset {
        let w = builtin_world_by_name(name)
            .ok_or_else(|| CliErr::not_found(format!("Unknown preset '{name}'")))?;
        return Ok(EngineState::from_world(w));
    }

    Ok(EngineState::new_default())
}

fn save_if_requested(cli: &Cli, state: &EngineState) -> Result<Option<String>, CliErr> {
    let target = if let Some(ref out) = cli.out {
        Some(out.as_path())
    } else if cli.in_place {
        cli.scene.as_deref()
    } else {
        None
    };
    let Some(path) = target else {
        return Ok(None);
    };
    let doc = SceneDoc::from_world(&state.world);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("ron")
        .to_ascii_lowercase();
    if ext == "json" {
        doc.save_json(path).map_err(CliErr::internal)?;
    } else {
        doc.save_ron(path).map_err(CliErr::internal)?;
    }
    Ok(Some(path.display().to_string()))
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let t0 = Instant::now();
    let cli = Cli::parse();

    let (mode_label, res) = if let Some(ref target) = cli.attach {
        match RpcClient::resolve(target, cli.token.as_deref()) {
            Ok(client) => {
                let label = match client.pid {
                    Some(pid) => format!("live_attached(pid={pid}, {})", client.endpoint),
                    None => format!("live_attached({})", client.endpoint),
                };
                (label, dispatch_live(&cli, &client))
            }
            Err(e) => ("live_attached".to_string(), Err(CliErr::from_rpc(e))),
        }
    } else {
        ("offline".to_string(), dispatch_offline(&cli))
    };

    let elapsed_ms = t0.elapsed().as_millis() as u64;

    match res {
        Ok(val) => {
            if cli.json {
                let env = CliEnvelope {
                    ok: true,
                    mode: mode_label,
                    elapsed_ms,
                    data: Some(val),
                    error: None,
                };
                println!("{}", serde_json::to_string_pretty(&env).unwrap());
            } else {
                println!("{}", serde_json::to_string_pretty(&val).unwrap());
            }
            std::process::exit(exit_code::OK);
        }
        Err(err) => {
            if cli.json {
                let env: CliEnvelope<serde_json::Value> = CliEnvelope {
                    ok: false,
                    mode: mode_label,
                    elapsed_ms,
                    data: err.data,
                    error: Some(CliErrorBody {
                        code: err.tag,
                        message: err.message,
                    }),
                };
                println!("{}", serde_json::to_string_pretty(&env).unwrap());
            } else {
                eprintln!("[{}] {}", err.tag, err.message);
            }
            std::process::exit(err.code);
        }
    }
}

/// Dispatch CLI commands directly against a live running Studio/Player via HTTP JSON-RPC 2.0.
fn dispatch_live(cli: &Cli, rpc: &RpcClient) -> Result<serde_json::Value, CliErr> {
    let exec = |cmd: EngineCommand| -> Result<serde_json::Value, CliErr> {
        rpc.call("engine.exec", serde_json::to_value(cmd).unwrap())
            .map_err(CliErr::from_rpc)
    };
    let query = |q: EngineQuery| -> Result<serde_json::Value, CliErr> {
        rpc.call("engine.query", serde_json::to_value(q).unwrap())
            .map_err(CliErr::from_rpc)
    };

    match &cli.command {
        Commands::Instances {
            action: InstancesAction::List,
        } => Ok(serde_json::to_value(discover_instances()).unwrap()),
        Commands::Schema {
            action: SchemaAction::Discover,
        } => rpc
            .call("rpc.discover", serde_json::Value::Null)
            .map_err(CliErr::from_rpc),
        Commands::Schema {
            action: SchemaAction::Dump { target },
        } => query(EngineQuery::SchemaDump {
            target: target.clone(),
        }),
        Commands::Scene { action } => match action {
            SceneAction::Inspect => query(EngineQuery::SceneInspect),
            SceneAction::Validate => query(EngineQuery::SceneInspect),
            SceneAction::Preset { name } => exec(EngineCommand::LoadPreset { name: name.clone() }),
            SceneAction::EntityList { tag } => query(EngineQuery::EntityList { tag: tag.clone() }),
            SceneAction::EntityGet { id } => query(EngineQuery::EntityGet { id: EntityId(*id) }),
            SceneAction::EntitySpawn { json_blueprint } => {
                let bp: EntityBlueprint = serde_json::from_str(json_blueprint)
                    .map_err(|e| CliErr::validation(format!("Invalid EntityBlueprint JSON: {e}")))?;
                exec(EngineCommand::SpawnEntity { blueprint: bp })
            }
            SceneAction::EntityPatch { id, json_patch } => {
                let patch: EntityPatch = serde_json::from_str(json_patch)
                    .map_err(|e| CliErr::validation(format!("Invalid EntityPatch JSON: {e}")))?;
                exec(EngineCommand::PatchEntity {
                    id: EntityId(*id),
                    patch,
                })
            }
            SceneAction::EntityActive { id, active } => exec(EngineCommand::PatchEntity {
                id: EntityId(*id),
                patch: EntityPatch {
                    active: Some(*active),
                    ..Default::default()
                },
            }),
            SceneAction::EntityDelete { id } => exec(EngineCommand::DeleteEntity { id: EntityId(*id) }),
            SceneAction::Save { .. } => Err(CliErr::validation(
                "Use Offline mode or Studio UI to save scene files to disk",
            )),
        },
        Commands::Sdf { action } => match action {
            SdfAction::Eval { x, y, z } => query(EngineQuery::SdfEval { pos: [*x, *y, *z] }),
            SdfAction::Rebake { res } => exec(EngineCommand::RebakeSdf { resolution: *res }),
            SdfAction::Bake { .. } => Err(CliErr::validation("sdf bake runs in Offline mode")),
        },
        Commands::Camera { action } => match action {
            CameraAction::Get => query(EngineQuery::CameraGet),
            CameraAction::Frame => exec(EngineCommand::FrameCamera),
            CameraAction::Preset { preset } => exec(EngineCommand::SetCameraPreset {
                preset: (*preset).into(),
            }),
        },
        Commands::Style { action } => match action {
            StyleAction::Get => query(EngineQuery::StyleGet),
            StyleAction::PaletteList => query(EngineQuery::PaletteList),
            StyleAction::PaletteSelect { name } => {
                exec(EngineCommand::SelectPalette { name: name.clone() })
            }
            StyleAction::Set {
                pixel_scale,
                splat_scale,
                dither,
                dither_strength,
                outline,
            } => {
                let dither_mode = match dither.as_deref() {
                    Some(d) => Some(parse_dither(d).ok_or_else(|| {
                        CliErr::validation(format!("Unknown dither mode '{d}'"))
                    })?),
                    None => None,
                };
                exec(EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        pixel_scale: *pixel_scale,
                        splat_scale: *splat_scale,
                        dither_mode,
                        dither_strength: *dither_strength,
                        outline_enabled: *outline,
                        ..Default::default()
                    },
                })
            }
        },
        Commands::Runtime { action } => match action {
            RuntimeAction::Play => exec(EngineCommand::SetSimControl {
                control: SimControl::Play,
            }),
            RuntimeAction::Pause => exec(EngineCommand::SetSimControl {
                control: SimControl::Pause,
            }),
            RuntimeAction::Stop => exec(EngineCommand::SetSimControl {
                control: SimControl::Stop,
            }),
            RuntimeAction::Step { frames, dt } => exec(EngineCommand::StepSim {
                frames: *frames,
                dt: *dt,
            }),
            RuntimeAction::Metrics => query(EngineQuery::RuntimeMetrics),
        },
        Commands::Physics { action } => match action {
            PhysicsAction::Status | PhysicsAction::Stats => rpc
                .call("engine.physics_stats", serde_json::Value::Null)
                .map_err(CliErr::from_rpc),
            PhysicsAction::Step {
                frames,
                dt,
                out_png,
                pass,
                scale,
                impulse_x,
                impulse_y,
                impulse_z,
                impulse_radius,
                ..
            } => {
                if impulse_x.is_some() || impulse_y.is_some() || impulse_z.is_some() {
                    let _ = exec(EngineCommand::ApplyImpulse {
                        pos: [0.0, 0.8, 0.0],
                        impulse: [
                            impulse_x.unwrap_or(0.0),
                            impulse_y.unwrap_or(0.0),
                            impulse_z.unwrap_or(0.0),
                        ],
                        radius: *impulse_radius,
                    })?;
                }
                let step_receipt = exec(EngineCommand::StepSim {
                    frames: *frames,
                    dt: Some(*dt),
                })?;
                let shot = if let Some(out) = out_png {
                    let pass_dv: DebugView = (*pass).into();
                    Some(
                        rpc.call(
                            "engine.render_shot",
                            serde_json::json!({ "out": out, "scale": scale, "pass": pass_dv }),
                        )
                        .map_err(CliErr::from_rpc)?,
                    )
                } else {
                    None
                };
                Ok(serde_json::json!({
                    "step": step_receipt,
                    "output": shot,
                }))
            }
            PhysicsAction::Impulse {
                x,
                y,
                z,
                ix,
                iy,
                iz,
                radius,
            } => exec(EngineCommand::ApplyImpulse {
                pos: [*x, *y, *z],
                impulse: [*ix, *iy, *iz],
                radius: *radius,
            }),
        },
        Commands::History { action } => match action {
            HistoryAction::List => query(EngineQuery::HistoryList),
            HistoryAction::Undo { steps } => exec(EngineCommand::Undo { steps: *steps }),
            HistoryAction::Redo { steps } => exec(EngineCommand::Redo { steps: *steps }),
            HistoryAction::Checkpoint { name } => {
                exec(EngineCommand::Checkpoint { name: name.clone() })
            }
            HistoryAction::Rollback { name } => {
                exec(EngineCommand::Rollback { name: name.clone() })
            }
            HistoryAction::Replay { file } => {
                let cmds = read_jsonl_commands(file)?;
                rpc.call(
                    "engine.batch",
                    serde_json::json!({
                        "label": format!("Replay {} cmds", cmds.len()),
                        "commands": cmds,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
        },
        Commands::Query { action } => match action {
            QueryAction::Raycast {
                ox,
                oy,
                oz,
                dx,
                dy,
                dz,
                max_dist,
            } => query(EngineQuery::Raycast {
                origin: [*ox, *oy, *oz],
                dir: [*dx, *dy, *dz],
                max_dist: *max_dist,
            }),
            QueryAction::Pick { x, y, .. } => query(EngineQuery::PickPixel { px: [*x, *y] }),
            QueryAction::Aabb {
                min_x,
                min_y,
                min_z,
                max_x,
                max_y,
                max_z,
            } => query(EngineQuery::AabbQuery {
                min: [*min_x, *min_y, *min_z],
                max: [*max_x, *max_y, *max_z],
            }),
            QueryAction::Entities { tag } => query(EngineQuery::EntityList { tag: tag.clone() }),
        },
        Commands::Render { action } => match action {
            RenderAction::Shot {
                out, scale, pass, ..
            } => {
                let pass_dv: DebugView = (*pass).into();
                rpc.call(
                    "engine.render_shot",
                    serde_json::json!({ "out": out, "scale": scale, "pass": pass_dv }),
                )
                .map_err(CliErr::from_rpc)
            }
            RenderAction::Turn {
                out,
                angles,
                cols,
                tile_width,
                tile_height,
                ..
            } => rpc
                .call(
                    "engine.render_turn",
                    serde_json::json!({
                        "out": out,
                        "angles": angles,
                        "cols": cols,
                        "tile_width": tile_width,
                        "tile_height": tile_height,
                    }),
                )
                .map_err(CliErr::from_rpc),
            RenderAction::Passes {
                out_dir,
                width,
                height,
                ..
            } => rpc
                .call(
                    "engine.render_passes",
                    serde_json::json!({
                        "out_dir": out_dir,
                        "width": width,
                        "height": height,
                    }),
                )
                .map_err(CliErr::from_rpc),
            RenderAction::Diff { .. } => dispatch_offline(cli),
        },
        Commands::Gas { action } => match action {
            GasAction::Inspect { entity_id } => query(EngineQuery::GasInspect {
                entity: EntityId(*entity_id),
            }),
            GasAction::Activate {
                entity_id,
                ability_id,
                target,
                ..
            } => exec(EngineCommand::GasActivateAbility {
                entity: EntityId(*entity_id),
                ability_id: ability_id.clone(),
                target: target.map(EntityId),
            }),
            GasAction::Cancel { entity_id, tag } => exec(EngineCommand::GasCancelAbilities {
                entity: EntityId(*entity_id),
                tags: vec![GameplayTag::new(tag)],
            }),
            GasAction::Tag { entity_id, op, tag } => {
                if op.eq_ignore_ascii_case("add") {
                    exec(EngineCommand::GasAddTag {
                        entity: EntityId(*entity_id),
                        tag: GameplayTag::new(tag),
                    })
                } else if op.eq_ignore_ascii_case("remove") || op.eq_ignore_ascii_case("rm") {
                    exec(EngineCommand::GasRemoveTag {
                        entity: EntityId(*entity_id),
                        tag: GameplayTag::new(tag),
                    })
                } else {
                    Err(CliErr::validation(format!(
                        "Unknown gas tag operation '{op}' (expected 'add' or 'remove')"
                    )))
                }
            }
            GasAction::ApplyEffect {
                target_id,
                source,
                id,
                effect_json,
                effect_file,
                attr,
                op,
                value,
                duration,
                infinite,
                period,
                execute_on_apply,
                grant_tags,
                cues,
                set_by_caller,
                ..
            } => {
                let effect = build_cli_gameplay_effect(
                    id,
                    effect_json.as_deref(),
                    effect_file.as_deref(),
                    attr.as_deref(),
                    op,
                    *value,
                    *duration,
                    *infinite,
                    *period,
                    *execute_on_apply,
                    grant_tags,
                    cues,
                )?;
                let sbc = parse_set_by_caller_pairs(set_by_caller)?;
                exec(EngineCommand::GasApplyEffect {
                    source: EntityId(source.unwrap_or(*target_id)),
                    target: EntityId(*target_id),
                    effect,
                    set_by_caller: sbc,
                })
            }
            GasAction::Event {
                target_id,
                tag,
                magnitude,
                instigator,
                payload,
                ..
            } => {
                let parsed_payload = parse_optional_json_payload(payload.as_deref())?;
                exec(EngineCommand::GasSendEvent {
                    event: GameplayEvent {
                        tag: GameplayTag::new(tag),
                        instigator: *instigator,
                        target: *target_id,
                        magnitude: *magnitude,
                        payload: parsed_payload,
                    },
                })
            }
        },
        Commands::Script { action } => match action {
            ScriptAction::Check { .. } => dispatch_offline(cli),
            ScriptAction::Reload { module } => exec(EngineCommand::ScriptReload {
                module: module.clone(),
            }),
            ScriptAction::Logs { limit } => query(EngineQuery::ScriptLogs {
                limit: Some(*limit),
            }),
        },
        Commands::Asset { .. } => dispatch_offline(cli),
        Commands::Volume { action } => match action {
            VolumeAction::Los { from, to } => query(EngineQuery::VolumeTransmittanceRay {
                from: parse_cli_vec3(from)?,
                to: parse_cli_vec3(to)?,
            }),
            _ => dispatch_offline(cli),
        },
    }
}

fn dispatch_offline(cli: &Cli) -> Result<serde_json::Value, CliErr> {
    let mut bus = CommandBus::new();

    match &cli.command {
        Commands::Instances {
            action: InstancesAction::List,
        } => Ok(serde_json::to_value(discover_instances()).unwrap()),

        Commands::Schema { action } => match action {
            SchemaAction::Dump { target } => Ok(dump_schema(target)),
            SchemaAction::Discover => Ok(serde_json::json!({
                "protocol": "codeclaw-jsonrpc-2.0",
                "version": 1,
                "note": "Pass --attach auto to query a live Studio/Player instance"
            })),
        },

        Commands::Volume { action } => match action {
            VolumeAction::Bake {
                preset,
                from_json,
                out,
                res,
                frames,
                fps,
            } => {
                let asset = if let Some(json_path) = from_json {
                    engine_volume::import_dense_json_volume(json_path, 0.02)
                        .map_err(CliErr::validation)?
                } else {
                    let pk = match preset.trim().to_ascii_lowercase().as_str() {
                        "smoke" | "smoke_plume" => engine_volume::VolumePresetKind::SmokePlume,
                        "cloud" | "cumulus_cloud" => engine_volume::VolumePresetKind::CumulusCloud,
                        "fire" | "explosion_fireball" => {
                            engine_volume::VolumePresetKind::ExplosionFireball
                        }
                        "toxic" | "toxic_mist" => engine_volume::VolumePresetKind::ToxicMist,
                        other => {
                            return Err(CliErr::validation(format!(
                                "Unknown volume preset '{other}' (expected smoke_plume | cumulus_cloud | explosion_fireball | toxic_mist)"
                            )));
                        }
                    };
                    engine_volume::bake_preset_volume(&engine_volume::VolumeBakeConfig {
                        name: preset.clone(),
                        preset: pk,
                        resolution: (*res).clamp(16, 64),
                        frames: (*frames).clamp(1, 64),
                        frame_rate: (*fps).clamp(1.0, 60.0),
                        empty_threshold: 0.02,
                        generate_mip1: true,
                    })
                };
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let bytes = asset.to_bytes();
                std::fs::write(out, &bytes)
                    .map_err(|e| CliErr::internal(format!("Failed to write {}: {e}", out.display())))?;
                let m0 = asset.mip(0).and_then(|m| m.frames.first());
                Ok(serde_json::json!({
                    "output": out.display().to_string(),
                    "bytes": bytes.len(),
                    "mips": asset.mips.len(),
                    "frames": asset.frame_count(),
                    "mip0_voxel_dims": m0.map(|f| f.voxel_dims),
                    "mip0_brick_count": m0.map(|f| f.brick_count),
                    "mip0_occupancy_ratio": m0.map(|f| {
                        let total = (f.brick_dims[0] * f.brick_dims[1] * f.brick_dims[2]).max(1);
                        f.brick_count as f32 / total as f32
                    }),
                }))
            }
            VolumeAction::Inspect { path } => {
                if !path.exists() {
                    return Err(CliErr::not_found(format!(
                        "Volume asset not found: {}",
                        path.display()
                    )));
                }
                let bytes = std::fs::read(path)
                    .map_err(|e| CliErr::internal(format!("Failed to read {}: {e}", path.display())))?;
                let asset = engine_volume::VolumeAsset::from_bytes(&bytes)
                    .map_err(CliErr::validation)?;
                let mips_info: Vec<serde_json::Value> = asset
                    .mips
                    .iter()
                    .enumerate()
                    .map(|(mi, mip)| {
                        let f0 = mip.frames.first();
                        serde_json::json!({
                            "mip": mi,
                            "voxel_size": mip.voxel_size,
                            "frames": mip.frames.len(),
                            "voxel_dims": f0.map(|f| f.voxel_dims),
                            "brick_dims": f0.map(|f| f.brick_dims),
                            "brick_count": f0.map(|f| f.brick_count),
                            "occupancy_ratio": f0.map(|f| {
                                let total = (f.brick_dims[0] * f.brick_dims[1] * f.brick_dims[2]).max(1);
                                f.brick_count as f32 / total as f32
                            }),
                            "gi_occ_dims": f0.map(|f| f.gi_occ_dims),
                            "has_temperature": f0.map(|f| f.has_temperature),
                        })
                    })
                    .collect();
                Ok(serde_json::json!({
                    "path": path.display().to_string(),
                    "name": asset.name,
                    "bytes": bytes.len(),
                    "frame_rate": asset.frame_rate,
                    "mips": mips_info,
                }))
            }
            VolumeAction::Los { from, to } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::VolumeTransmittanceRay {
                        from: parse_cli_vec3(from)?,
                        to: parse_cli_vec3(to)?,
                    },
                )
                .map_err(CliErr::validation)
            }
            VolumeAction::FitGaussians {
                input,
                preset,
                count,
                seed,
                res,
                out,
            } => {
                let asset = if let Some(in_path) = input {
                    if !in_path.exists() {
                        return Err(CliErr::not_found(format!(
                            "Input .cvol asset not found: {}",
                            in_path.display()
                        )));
                    }
                    let bytes = std::fs::read(in_path).map_err(|e| {
                        CliErr::internal(format!("Failed to read {}: {e}", in_path.display()))
                    })?;
                    engine_volume::VolumeAsset::from_bytes(&bytes).map_err(CliErr::validation)?
                } else {
                    let pk = match preset.trim().to_ascii_lowercase().as_str() {
                        "smoke" | "smoke_plume" => engine_volume::VolumePresetKind::SmokePlume,
                        "cloud" | "cumulus_cloud" => engine_volume::VolumePresetKind::CumulusCloud,
                        "fire" | "explosion_fireball" => {
                            engine_volume::VolumePresetKind::ExplosionFireball
                        }
                        "toxic" | "toxic_mist" => engine_volume::VolumePresetKind::ToxicMist,
                        other => {
                            return Err(CliErr::validation(format!(
                                "Unknown preset '{other}' (expected cumulus_cloud | smoke_plume | explosion_fireball | toxic_mist)"
                            )));
                        }
                    };
                    engine_volume::bake_preset_volume(&engine_volume::VolumeBakeConfig {
                        name: preset.clone(),
                        preset: pk,
                        resolution: (*res).clamp(16, 48),
                        frames: 1,
                        frame_rate: 12.0,
                        empty_threshold: 0.02,
                        generate_mip1: false,
                    })
                };
                let frame = asset
                    .mip(0)
                    .and_then(|m| m.frames.first())
                    .ok_or_else(|| CliErr::validation("Volume asset contains no mip-0 frames"))?;
                let report =
                    engine_volume::fit_cvol_to_gaussians(frame, (*count).clamp(8, 4096), *seed);
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let ext = out
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let bytes = if ext == "splat" {
                    engine_volume::export_gaussians_to_dot_splat(&report.splats)
                } else {
                    engine_volume::export_gaussians_to_raw_bin(&report.splats)
                };
                std::fs::write(out, &bytes).map_err(|e| {
                    CliErr::internal(format!("Failed to write {}: {e}", out.display()))
                })?;
                Ok(serde_json::json!({
                    "output": out.display().to_string(),
                    "format": if ext == "splat" { "splat_32b" } else { "raw_splat_gpu_64b" },
                    "bytes": bytes.len(),
                    "splat_count": report.splats.len(),
                    "source_occupied_voxels": report.source_occupied_voxels,
                    "source_optical_mass": report.source_optical_mass,
                    "fitted_optical_mass": report.fitted_optical_mass,
                }))
            }
        },

        Commands::Asset {
            action: AssetAction::Stats { path },
        } => {
            if !path.exists() {
                return Err(CliErr::not_found(format!(
                    "Asset not found: {}",
                    path.display()
                )));
            }
            let (wb, script) = load_asset_from_path(path, None).map_err(CliErr::validation)?;
            Ok(serde_json::json!({
                "path": path.display().to_string(),
                "name": wb.name,
                "splat_count": wb.splats.len(),
                "byte_size_64b": wb.splats.len() * 64,
                "bounds_min": wb.bounds_min.to_array(),
                "bounds_max": wb.bounds_max.to_array(),
                "has_sdf_script": script.is_some(),
            }))
        }

        Commands::Render {
            action:
                RenderAction::Diff {
                    baseline,
                    candidate,
                    out_diff,
                    max_rmse,
                    max_diff_pct,
                },
        } => {
            if !baseline.exists() {
                return Err(CliErr::not_found(format!(
                    "Baseline PNG not found: {}",
                    baseline.display()
                )));
            }
            if !candidate.exists() {
                return Err(CliErr::not_found(format!(
                    "Candidate PNG not found: {}",
                    candidate.display()
                )));
            }
            let report = diff_png_files(
                baseline,
                candidate,
                out_diff.as_deref(),
                *max_rmse,
                *max_diff_pct,
            )
            .map_err(CliErr::internal)?;
            let val = serde_json::to_value(&report).unwrap();
            if !report.passed {
                return Err(CliErr::assertion_with_data(
                    format!(
                        "Diff threshold exceeded: rmse={:.5} (max {max_rmse}), changed={:.3}% (max {max_diff_pct}%)",
                        report.rmse, report.changed_pct
                    ),
                    val,
                ));
            }
            Ok(val)
        }

        Commands::Runtime { action } => match action {
            RuntimeAction::Metrics => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                state.ensure_baked_world();
                bus.query_cpu(&state, EngineQuery::RuntimeMetrics)
                    .map_err(CliErr::internal)
            }
            _ => Err(CliErr::validation(
                "Interactive play/pause/stop/step requires --attach auto (or use `claw physics step` in Phase 4)",
            )),
        },

        Commands::Scene { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            match action {
                SceneAction::Inspect => {
                    state.ensure_baked_world();
                    bus.query_cpu(&state, EngineQuery::SceneInspect)
                        .map_err(CliErr::internal)
                }
                SceneAction::Validate => {
                    let splats = state.ensure_baked_world().splats.len();
                    Ok(serde_json::json!({
                        "valid": true,
                        "scene": state.world.meta.name,
                        "entities": state.world.entity_count(),
                        "splats": splats,
                    }))
                }
                SceneAction::Preset { name } => {
                    let (receipt, _) = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::LoadPreset { name: name.clone() },
                            None,
                        )
                        .map_err(CliErr::not_found)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
                }
                SceneAction::Save { path } => {
                    let doc = SceneDoc::from_world(&state.world);
                    let ext = path
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("ron")
                        .to_ascii_lowercase();
                    if ext == "json" {
                        doc.save_json(path).map_err(CliErr::internal)?;
                    } else {
                        doc.save_ron(path).map_err(CliErr::internal)?;
                    }
                    Ok(serde_json::json!({ "saved": path.display().to_string() }))
                }
                SceneAction::EntityList { tag } => bus
                    .query_cpu(&state, EngineQuery::EntityList { tag: tag.clone() })
                    .map_err(CliErr::internal),
                SceneAction::EntityGet { id } => bus
                    .query_cpu(&state, EngineQuery::EntityGet { id: EntityId(*id) })
                    .map_err(CliErr::not_found),
                SceneAction::EntitySpawn { json_blueprint } => {
                    let bp: EntityBlueprint = serde_json::from_str(json_blueprint)
                        .map_err(|e| CliErr::validation(format!("Invalid EntityBlueprint JSON: {e}")))?;
                    let (receipt, _) = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::SpawnEntity { blueprint: bp },
                            None,
                        )
                        .map_err(CliErr::validation)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
                }
                SceneAction::EntityPatch { id, json_patch } => {
                    let patch: EntityPatch = serde_json::from_str(json_patch)
                        .map_err(|e| CliErr::validation(format!("Invalid EntityPatch JSON: {e}")))?;
                    let (receipt, _) = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::PatchEntity {
                                id: EntityId(*id),
                                patch,
                            },
                            None,
                        )
                        .map_err(CliErr::not_found)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
                }
                SceneAction::EntityActive { id, active } => {
                    let (receipt, _) = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::PatchEntity {
                                id: EntityId(*id),
                                patch: EntityPatch {
                                    active: Some(*active),
                                    ..Default::default()
                                },
                            },
                            None,
                        )
                        .map_err(CliErr::not_found)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
                }
                SceneAction::EntityDelete { id } => {
                    let (receipt, _) = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::DeleteEntity { id: EntityId(*id) },
                            None,
                        )
                        .map_err(CliErr::not_found)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
                }
            }
        }

        Commands::Sdf { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            match action {
                SdfAction::Eval { x, y, z } => bus
                    .query_cpu(&state, EngineQuery::SdfEval { pos: [*x, *y, *z] })
                    .map_err(CliErr::internal),
                SdfAction::Rebake { res } => {
                    let (receipt, _) = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::RebakeSdf { resolution: *res },
                            None,
                        )
                        .map_err(CliErr::validation)?;
                    let splats = state.ensure_baked_world().splats.len();
                    Ok(serde_json::json!({
                        "receipt": receipt,
                        "splats": splats,
                    }))
                }
                SdfAction::Bake { res, out } => {
                    if let Some(r) = res {
                        let _ = bus.execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::RebakeSdf { resolution: *r },
                            None,
                        );
                    }
                    state.ensure_baked_world();
                    save_ink_raw_buffer(out, &state.baked_world).map_err(CliErr::internal)?;
                    Ok(serde_json::json!({
                        "output": out.display().to_string(),
                        "splats": state.baked_world.splats.len(),
                        "resolution": state.bake_resolution,
                        "bytes": state.baked_world.splats.len() * 64,
                    }))
                }
            }
        }

        Commands::Camera { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            match action {
                CameraAction::Get => bus
                    .query_cpu(&state, EngineQuery::CameraGet)
                    .map_err(CliErr::internal),
                CameraAction::Frame => {
                    state.ensure_baked_world();
                    let _ = bus.execute(&mut state, CommandSource::Cli, EngineCommand::FrameCamera, None);
                    bus.query_cpu(&state, EngineQuery::CameraGet).map_err(CliErr::internal)
                }
                CameraAction::Preset { preset } => {
                    let _ = bus.execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SetCameraPreset {
                            preset: (*preset).into(),
                        },
                        None,
                    );
                    bus.query_cpu(&state, EngineQuery::CameraGet)
                        .map_err(CliErr::internal)
                }
            }
        }

        Commands::Style { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            match action {
                StyleAction::Get => bus
                    .query_cpu(&state, EngineQuery::StyleGet)
                    .map_err(CliErr::internal),
                StyleAction::PaletteList => bus
                    .query_cpu(&state, EngineQuery::PaletteList)
                    .map_err(CliErr::internal),
                StyleAction::PaletteSelect { name } => {
                    bus.execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SelectPalette { name: name.clone() },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                    bus.query_cpu(&state, EngineQuery::PaletteList)
                        .map_err(CliErr::internal)
                }
                StyleAction::Set {
                    pixel_scale,
                    splat_scale,
                    dither,
                    dither_strength,
                    outline,
                } => {
                    let dither_mode = match dither.as_deref() {
                        Some(d) => Some(parse_dither(d).ok_or_else(|| {
                            CliErr::validation(format!("Unknown dither mode '{d}'"))
                        })?),
                        None => None,
                    };
                    bus.execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SetRenderSettings {
                            patch: RenderSettingsPatch {
                                pixel_scale: *pixel_scale,
                                splat_scale: *splat_scale,
                                dither_mode,
                                dither_strength: *dither_strength,
                                outline_enabled: *outline,
                                ..Default::default()
                            },
                        },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                    bus.query_cpu(&state, EngineQuery::StyleGet)
                        .map_err(CliErr::internal)
                }
            }
        }

        Commands::Query { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            match action {
                QueryAction::Raycast {
                    ox,
                    oy,
                    oz,
                    dx,
                    dy,
                    dz,
                    max_dist,
                } => bus
                    .query_cpu(
                        &state,
                        EngineQuery::Raycast {
                            origin: [*ox, *oy, *oz],
                            dir: [*dx, *dy, *dz],
                            max_dist: *max_dist,
                        },
                    )
                    .map_err(CliErr::internal),
                QueryAction::Aabb {
                    min_x,
                    min_y,
                    min_z,
                    max_x,
                    max_y,
                    max_z,
                } => {
                    state.ensure_baked_world();
                    bus.query_cpu(
                        &state,
                        EngineQuery::AabbQuery {
                            min: [*min_x, *min_y, *min_z],
                            max: [*max_x, *max_y, *max_z],
                        },
                    )
                    .map_err(CliErr::internal)
                }
                QueryAction::Entities { tag } => bus
                    .query_cpu(&state, EngineQuery::EntityList { tag: tag.clone() })
                    .map_err(CliErr::internal),
                QueryAction::Pick {
                    x,
                    y,
                    width,
                    height,
                    scale,
                } => {
                    let w = (*width).max(1);
                    let h = (*height).max(1);
                    let sc = (*scale).clamp(1, 8);
                    let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
                    let assembled = assemble_scene_instances(
                        &state.world,
                        &mut state.assets,
                        Some(state.bake_resolution),
                    );
                    state.set_scene_metrics(
                        assembled.bounds_min,
                        assembled.bounds_max,
                        assembled.local_splats.len(),
                    );
                    state
                        .camera
                        .frame_bounds(state.scene_center(), state.scene_radius());
                    let mut pool = GpuSplatPool::new(&gpu.device, assembled.local_splats.len());
                    pool.upload_rest_instanced(
                        &gpu.device,
                        &gpu.queue,
                        &assembled.local_splats,
                        &assembled.splat_instance_ids,
                        &assembled.instances,
                    );
                    pool.upload_materials(&gpu.device, &gpu.queue, &assembled.materials);

                    let mut settings = state.settings.clone();
                    settings.pixel_scale = sc;
                    let mut renderer = SplatRenderer::new(
                        &gpu.device,
                        &gpu.queue,
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        w,
                        h,
                        sc,
                        state.active_palette(),
                        &settings,
                    );
                    let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("pick_dummy"),
                        size: wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: renderer.output_format(),
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    });
                    let view = dummy.create_view(&Default::default());
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.encode_frame(
                        &gpu.device,
                        &gpu.queue,
                        &mut encoder,
                        &view,
                        &pool,
                        &assembled.local_splats,
                        &state.camera,
                        &settings,
                        0.0,
                    );
                    gpu.queue.submit(Some(encoder.finish()));
                    gpu.device.poll(wgpu::Maintain::Wait);

                    let pick = renderer.pick_virtual_pixel(&gpu.device, &gpu.queue, x / sc, y / sc);
                    let matched = if pick.hit {
                        resolve_picked_entity(&state.world, pick.entity_id, pick.kind_id)
                    } else {
                        None
                    };
                    Ok(serde_json::json!({
                        "pick": pick,
                        "matched_entity": matched,
                    }))
                }
            }
        }

        Commands::History { action } => match action {
            HistoryAction::Replay { file } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let cmds = read_jsonl_commands(file)?;
                let count = cmds.len();
                let (receipt, _) = bus
                    .execute_batch(
                        &mut state,
                        CommandSource::Replay,
                        format!("Replay {count} cmds"),
                        cmds,
                    )
                    .map_err(CliErr::validation)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "replayed": count, "receipt": receipt, "saved": saved }))
            }
            _ => Err(CliErr::validation(
                "history list/undo/redo/checkpoint/rollback operate on a live session via --attach auto",
            )),
        },

        Commands::Render { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            let mut assets = AssetServer::new();
            let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
            let has_mpm = MpmSolver::world_has_mpm(&state.world);
            let mut mpm_solver = if has_mpm {
                Some(MpmSolver::new(&gpu.device))
            } else {
                None
            };
            let (render_splats, bounds_min, bounds_max, mut pool) = if let Some(ref mut solver) =
                mpm_solver
            {
                let mut pool = GpuSplatPool::new(&gpu.device, 1024);
                let wb = solver.rebuild_from_world_with_assets(
                    &gpu.device,
                    &gpu.queue,
                    &state.world,
                    Some(&mut assets),
                    Some(state.bake_resolution),
                    &mut pool,
                );
                (wb.splats, wb.bounds_min, wb.bounds_max, pool)
            } else {
                let assembled = assemble_scene_instances(&state.world, &mut assets, None);
                let mut pool = GpuSplatPool::new(&gpu.device, assembled.local_splats.len());
                pool.upload_rest_instanced(
                    &gpu.device,
                    &gpu.queue,
                    &assembled.local_splats,
                    &assembled.splat_instance_ids,
                    &assembled.instances,
                );
                pool.upload_materials(&gpu.device, &gpu.queue, &assembled.materials);
                (
                    assembled.local_splats,
                    assembled.bounds_min,
                    assembled.bounds_max,
                    pool,
                )
            };
            state.set_scene_metrics(bounds_min, bounds_max, render_splats.len());
            if let Some((scene_cam, _)) = resolve_primary_camera(&state.world, &state.camera) {
                state.camera = scene_cam;
            } else {
                state
                    .camera
                    .frame_bounds(state.scene_center(), state.scene_radius());
            }

            match action {
                RenderAction::Shot {
                    out,
                    width,
                    height,
                    scale,
                    time,
                    pass,
                    palette,
                    dither,
                    style_preset,
                    vol_splat_blend,
                } => {
                    let w = (*width).max(1);
                    let h = (*height).max(1);
                    let sc = (*scale).clamp(1, 8);
                    if let Some(pal) = palette {
                        bus.execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::SelectPalette { name: pal.clone() },
                            None,
                        )
                        .map_err(CliErr::validation)?;
                    }
                    let dither_mode = match dither.as_deref() {
                        Some(d) => Some(parse_dither(d).ok_or_else(|| {
                            CliErr::validation(format!(
                                "Unknown dither mode '{d}'. Valid: none, bayer4, bayer8, checker, diagonal, blue_noise"
                            ))
                        })?),
                        None => None,
                    };
                    let vol_override = vol_splat_blend.as_deref().map(|bm| {
                        let mut vcfg = state.settings.volume.clone();
                        vcfg.vol_splat_blend_mode = match bm.to_ascii_lowercase().as_str() {
                            "sorted" | "sorted_alpha" => {
                                engine_core::render_settings::VolSplatBlendMode::SortedAlpha
                            }
                            "stoch1" | "stochastic1" | "stochastic_1spp" => {
                                engine_core::render_settings::VolSplatBlendMode::Stochastic1Spp
                            }
                            "stoch4" | "stochastic4" | "stochastic_4spp" => {
                                engine_core::render_settings::VolSplatBlendMode::Stochastic4Spp
                            }
                            _ => engine_core::render_settings::VolSplatBlendMode::Auto,
                        };
                        vcfg
                    });
                    bus.execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SetRenderSettings {
                            patch: RenderSettingsPatch {
                                style_preset: style_preset.clone(),
                                pixel_scale: Some(sc),
                                debug_view: Some((*pass).into()),
                                dither_mode,
                                volume: vol_override,
                                ..Default::default()
                            },
                        },
                        None,
                    )
                    .map_err(CliErr::validation)?;

                    let eff_settings =
                        resolve_effective_render_settings(&state.world, &state.settings);
                    // If the scene has MPM physics bodies (e.g. direct MPM Smoke or MpmInject),
                    // advance the GPU MLS-MPM solver to `time` so live deformed/stretched splats render!
                    if let Some(ref mut solver) = mpm_solver {
                        if solver.particle_count() > 0 && *time > 0.0 {
                            pool.set_use_live(true);
                            let mut init_enc = gpu.device.create_command_encoder(&Default::default());
                            pool.copy_rest_to_live(&mut init_enc);
                            gpu.queue.submit(Some(init_enc.finish()));
                            let mpm_frames = ((*time * 60.0).round() as u32).clamp(1, 180);
                            let dv_u32 = eff_settings.debug_view as u32;
                            for f in 0..mpm_frames {
                                let mut enc = gpu.device.create_command_encoder(&Default::default());
                                solver.encode_step(
                                    &gpu.device,
                                    &gpu.queue,
                                    &mut enc,
                                    &pool,
                                    1,
                                    1.0 / 60.0,
                                    (f as f32) / 60.0,
                                    dv_u32,
                                );
                                gpu.queue.submit(Some(enc.finish()));
                            }
                            gpu.device.poll(wgpu::Maintain::Wait);
                        }
                    }

                    let mut renderer = SplatRenderer::new(
                        &gpu.device,
                        &gpu.queue,
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        w,
                        h,
                        sc,
                        state.active_palette(),
                        &eff_settings,
                    );
                    renderer.set_scene_lighting(collect_scene_lighting_input(
                        &state.world,
                        bounds_min,
                        bounds_max,
                        &eff_settings,
                    ));
                    let vol_input = engine_runtime::volume_sync::collect_scene_volumes(
                        &state.world,
                        &mut assets,
                        *time,
                        eff_settings.volume.use_mip1,
                    );
                    let has_dynamic_sim = vol_input
                        .volumes
                        .iter()
                        .any(|v| v.source_kind == engine_render::volume::VOL_SOURCE_DYNAMIC_SIM);
                    renderer.set_scene_volumes(vol_input);
                    let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("shot_dummy"),
                        size: wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: renderer.output_format(),
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    });
                    let view = dummy.create_view(&Default::default());
                    // Warm frames so auto-exposure, Surfel GI, and any GPU 3D FluidSim plumes converge
                    let warm_frames = if has_dynamic_sim {
                        ((*time * 30.0).ceil() as u32).clamp(32, 90)
                    } else {
                        2
                    };
                    for fi in 0..warm_frames {
                        let sim_t = if has_dynamic_sim {
                            (fi as f32 + 1.0) * (1.0 / 30.0)
                        } else {
                            *time
                        };
                        let mut encoder = gpu.device.create_command_encoder(&Default::default());
                        renderer.encode_frame(
                            &gpu.device,
                            &gpu.queue,
                            &mut encoder,
                            &view,
                            &pool,
                            &render_splats,
                            &state.camera,
                            &eff_settings,
                            sim_t,
                        );
                        gpu.queue.submit(Some(encoder.finish()));
                    }
                    gpu.device.poll(wgpu::Maintain::Wait);

                    let (ew, eh) = renderer
                        .export_png(&gpu.device, &gpu.queue, out, sc)
                        .map_err(CliErr::internal)?;
                    Ok(serde_json::json!({
                        "scene": state.world.meta.name,
                        "splats": render_splats.len(),
                        "output": out.display().to_string(),
                        "width": ew,
                        "height": eh,
                    }))
                }
                RenderAction::Turn {
                    out,
                    angles,
                    cols,
                    tile_width,
                    tile_height,
                    scale,
                    time,
                } => {
                    let sc = (*scale).clamp(1, 8);
                    state.settings.pixel_scale = sc;
                    let eff_settings =
                        resolve_effective_render_settings(&state.world, &state.settings);
                    let mut renderer = SplatRenderer::new(
                        &gpu.device,
                        &gpu.queue,
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        (*tile_width).max(64),
                        (*tile_height).max(64),
                        sc,
                        state.active_palette(),
                        &eff_settings,
                    );
                    renderer.set_scene_lighting(collect_scene_lighting_input(
                        &state.world,
                        bounds_min,
                        bounds_max,
                        &eff_settings,
                    ));
                    renderer.set_scene_volumes(engine_runtime::volume_sync::collect_scene_volumes(
                        &state.world,
                        &mut assets,
                        *time,
                        eff_settings.volume.use_mip1,
                    ));
                    let (sw, sh) = render_turnaround_contact_sheet(
                        &gpu.device,
                        &gpu.queue,
                        &mut renderer,
                        &pool,
                        &render_splats,
                        &state.camera,
                        &eff_settings,
                        *angles,
                        *cols,
                        *tile_width,
                        *tile_height,
                        *time,
                        out,
                    )
                    .map_err(CliErr::internal)?;
                    Ok(serde_json::json!({
                        "output": out.display().to_string(),
                        "angles": angles,
                        "width": sw,
                        "height": sh,
                    }))
                }
                RenderAction::Passes {
                    out_dir,
                    width,
                    height,
                    scale,
                    time,
                } => {
                    let sc = (*scale).clamp(1, 8);
                    state.settings.pixel_scale = sc;
                    let eff_settings =
                        resolve_effective_render_settings(&state.world, &state.settings);
                    let mut renderer = SplatRenderer::new(
                        &gpu.device,
                        &gpu.queue,
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        (*width).max(64),
                        (*height).max(64),
                        sc,
                        state.active_palette(),
                        &eff_settings,
                    );
                    renderer.set_scene_lighting(collect_scene_lighting_input(
                        &state.world,
                        bounds_min,
                        bounds_max,
                        &eff_settings,
                    ));
                    renderer.set_scene_volumes(engine_runtime::volume_sync::collect_scene_volumes(
                        &state.world,
                        &mut assets,
                        *time,
                        eff_settings.volume.use_mip1,
                    ));
                    let files = render_diagnostic_passes(
                        &gpu.device,
                        &gpu.queue,
                        &mut renderer,
                        &pool,
                        &render_splats,
                        &state.camera,
                        &eff_settings,
                        *width,
                        *height,
                        *time,
                        out_dir,
                    )
                    .map_err(CliErr::internal)?;
                    Ok(serde_json::json!({ "files": files }))
                }
                RenderAction::Diff { .. } => unreachable!(),
            }
        }
        Commands::Physics { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
            let mut pool = GpuSplatPool::new(&gpu.device, state.baked_world.splats.len().max(64));
            let mut solver = MpmSolver::new(&gpu.device);
            state.baked_world = solver.rebuild_from_world_with_assets(
                &gpu.device,
                &gpu.queue,
                &state.world,
                Some(&mut state.assets),
                Some(state.bake_resolution),
                &mut pool,
            );
            state.camera.frame_bounds(
                state.baked_world.center(),
                state.baked_world.radius(),
            );
            pool.set_use_live(true);
            {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                pool.copy_rest_to_live(&mut enc);
                gpu.queue.submit(Some(enc.finish()));
            }

            match action {
                PhysicsAction::Status => Ok(serde_json::json!({
                    "scene": state.world.meta.name,
                    "splats": state.baked_world.splats.len(),
                    "particle_count": solver.particle_count(),
                    "rigid_body_count": solver.rigid_body_count(),
                    "cloth_sheet_count": solver.cloth_sheet_count(),
                    "force_field_count": solver.force_field_count(),
                    "collider_count": solver.collider_count(),
                    "gravity": solver.gravity,
                    "substeps_per_tick": solver.substeps_per_tick,
                })),
                PhysicsAction::Stats => {
                    let stats = solver.readback_stats(&gpu.device, &gpu.queue);
                    serde_json::to_value(stats).map_err(|e| CliErr::internal(e.to_string()))
                }
                PhysicsAction::Impulse {
                    x,
                    y,
                    z,
                    ix,
                    iy,
                    iz,
                    radius,
                } => {
                    solver.queue_impulse([*x, *y, *z], [*ix, *iy, *iz], *radius);
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    solver.encode_step(
                        &gpu.device,
                        &gpu.queue,
                        &mut enc,
                        &pool,
                        1,
                        1.0 / 60.0,
                        0.0,
                        0,
                    );
                    gpu.queue.submit(Some(enc.finish()));
                    gpu.device.poll(wgpu::Maintain::Wait);
                    let stats = solver.readback_stats(&gpu.device, &gpu.queue);
                    serde_json::to_value(stats).map_err(|e| CliErr::internal(e.to_string()))
                }
                PhysicsAction::Step {
                    frames,
                    dt,
                    out_png,
                    pass,
                    width,
                    height,
                    scale,
                    impulse_x,
                    impulse_y,
                    impulse_z,
                    impulse_radius,
                } => {
                    let dv: DebugView = (*pass).into();
                    state.settings.debug_view = dv;
                    if impulse_x.is_some() || impulse_y.is_some() || impulse_z.is_some() {
                        solver.queue_impulse(
                            [0.0, 0.8, 0.0],
                            [
                                impulse_x.unwrap_or(0.0),
                                impulse_y.unwrap_or(0.0),
                                impulse_z.unwrap_or(0.0),
                            ],
                            *impulse_radius,
                        );
                    }
                    if *frames == 0 {
                        let mut enc = gpu.device.create_command_encoder(&Default::default());
                        solver.encode_step(
                            &gpu.device,
                            &gpu.queue,
                            &mut enc,
                            &pool,
                            0,
                            *dt,
                            0.0,
                            dv as u32,
                        );
                        gpu.queue.submit(Some(enc.finish()));
                    } else {
                        for f in 0..*frames {
                            let mut enc = gpu.device.create_command_encoder(&Default::default());
                            solver.encode_step(
                                &gpu.device,
                                &gpu.queue,
                                &mut enc,
                                &pool,
                                1,
                                *dt,
                                (f as f32) * (*dt),
                                dv as u32,
                            );
                            gpu.queue.submit(Some(enc.finish()));
                        }
                    }
                    gpu.device.poll(wgpu::Maintain::Wait);
                    let stats = solver.readback_stats(&gpu.device, &gpu.queue);

                    let mut png_info = serde_json::Value::Null;
                    if let Some(out) = out_png {
                        let sc = (*scale).clamp(1, 8);
                        state.settings.pixel_scale = sc;
                        let eff_settings =
                            resolve_effective_render_settings(&state.world, &state.settings);
                        let mut renderer = SplatRenderer::new(
                            &gpu.device,
                            &gpu.queue,
                            wgpu::TextureFormat::Rgba8UnormSrgb,
                            (*width).max(64),
                            (*height).max(64),
                            sc,
                            state.active_palette(),
                            &eff_settings,
                        );
                        renderer.set_scene_lighting(collect_scene_lighting_input(
                            &state.world,
                            state.baked_world.bounds_min,
                            state.baked_world.bounds_max,
                            &eff_settings,
                        ));
                        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("cli_mpm_shot"),
                            size: wgpu::Extent3d {
                                width: (*width).max(64),
                                height: (*height).max(64),
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: renderer.output_format(),
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                            view_formats: &[],
                        });
                        let view = dummy.create_view(&Default::default());
                        let mut enc = gpu.device.create_command_encoder(&Default::default());
                        renderer.encode_frame(
                            &gpu.device,
                            &gpu.queue,
                            &mut enc,
                            &view,
                            &pool,
                            &state.baked_world.splats,
                            &state.camera,
                            &eff_settings,
                            (*frames as f32) * (*dt),
                        );
                        gpu.queue.submit(Some(enc.finish()));
                        gpu.device.poll(wgpu::Maintain::Wait);
                        let (ew, eh) = renderer
                            .export_png(&gpu.device, &gpu.queue, out, sc)
                            .map_err(CliErr::internal)?;
                        png_info = serde_json::json!({
                            "path": out.display().to_string(),
                            "width": ew,
                            "height": eh,
                        });
                    }

                    Ok(serde_json::json!({
                        "scene": state.world.meta.name,
                        "frames_stepped": frames,
                        "sim_time": (*frames as f32) * (*dt),
                        "stats": stats,
                        "output": png_info,
                    }))
                }
            }
        }

        Commands::Gas { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            match action {
                GasAction::Inspect { entity_id } => bus
                    .query_cpu(
                        &state,
                        EngineQuery::GasInspect {
                            entity: EntityId(*entity_id),
                        },
                    )
                    .map_err(CliErr::not_found),
                GasAction::Activate {
                    entity_id,
                    ability_id,
                    target,
                    frames,
                } => {
                    let mut rt = LuauRuntime::new("scripts").map_err(CliErr::internal)?;
                    rt.register_cue_handler_module("cues/combat_cues");
                    for &id in state.world.entity_ids() {
                        if let Some(e) = state.world.hecs_entity(id) {
                            if let Ok(mut asc) = state.world.ecs.get::<&mut AbilitySystemComp>(e) {
                                asc.ensure_runtime_init();
                            }
                        }
                    }
                    let (handle, init_out) = rt
                        .try_activate_ability(
                            &mut state.world,
                            EntityId(*entity_id),
                            ability_id,
                            target.map(EntityId),
                            0.0,
                        )
                        .map_err(CliErr::validation)?;
                    let mut total_impulses = init_out.impulses.len();
                    let mut total_cues = init_out.cues.len();
                    let dt = 1.0 / 60.0;
                    let empty = std::collections::HashSet::new();
                    for f in 0..*frames {
                        let out = rt.step_tick(
                            &mut state.world,
                            dt,
                            ((f + 1) as f32) * dt,
                            &empty,
                            &empty,
                        );
                        total_impulses += out.impulses.len();
                        total_cues += out.cues.len();
                    }
                    let owner_snap = bus
                        .query_cpu(
                            &state,
                            EngineQuery::GasInspect {
                                entity: EntityId(*entity_id),
                            },
                        )
                        .unwrap_or(serde_json::Value::Null);
                    Ok(serde_json::json!({
                        "activated": ability_id,
                        "handle": handle,
                        "frames_stepped": frames,
                        "impulses_emitted": total_impulses,
                        "cues_emitted": total_cues,
                        "running_tasks": rt.running_task_count(),
                        "owner_gas": owner_snap,
                        "logs": rt.logs,
                    }))
                }
                GasAction::ApplyEffect {
                    target_id,
                    source,
                    id,
                    effect_json,
                    effect_file,
                    attr,
                    op,
                    value,
                    duration,
                    infinite,
                    period,
                    execute_on_apply,
                    grant_tags,
                    cues,
                    set_by_caller,
                    frames,
                } => {
                    let effect = build_cli_gameplay_effect(
                        id,
                        effect_json.as_deref(),
                        effect_file.as_deref(),
                        attr.as_deref(),
                        op,
                        *value,
                        *duration,
                        *infinite,
                        *period,
                        *execute_on_apply,
                        grant_tags,
                        cues,
                    )?;
                    let effect_id = effect.id.clone();
                    let sbc = parse_set_by_caller_pairs(set_by_caller)?;
                    let src_id = EntityId(source.unwrap_or(*target_id));
                    let dst_id = EntityId(*target_id);

                    let mut rt = LuauRuntime::new("scripts").map_err(CliErr::internal)?;
                    rt.register_cue_handler_module("cues/combat_cues");
                    for &eid in state.world.entity_ids() {
                        if let Some(e) = state.world.hecs_entity(eid) {
                            if let Ok(mut asc) = state.world.ecs.get::<&mut AbilitySystemComp>(e) {
                                asc.ensure_runtime_init();
                            }
                        }
                    }
                    let res = rt
                        .apply_effect_with_custom_calc(
                            &mut state.world,
                            src_id,
                            dst_id,
                            effect,
                            sbc,
                        )
                        .map_err(CliErr::validation)?;
                    let mut total_cues = res.cues.len();
                    let dt = 1.0 / 60.0;
                    let empty = std::collections::HashSet::new();
                    for f in 0..*frames {
                        let out = rt.step_tick(
                            &mut state.world,
                            dt,
                            ((f + 1) as f32) * dt,
                            &empty,
                            &empty,
                        );
                        total_cues += out.cues.len();
                    }
                    let target_snap = bus
                        .query_cpu(&state, EngineQuery::GasInspect { entity: dst_id })
                        .unwrap_or(serde_json::Value::Null);
                    Ok(serde_json::json!({
                        "effect_id": effect_id,
                        "applied": res.applied,
                        "reason": res.reason,
                        "handle": res.handle,
                        "source": src_id.0,
                        "target": dst_id.0,
                        "frames_stepped": frames,
                        "cues_emitted": total_cues,
                        "target_gas": target_snap,
                        "logs": rt.logs,
                    }))
                }
                GasAction::Event {
                    target_id,
                    tag,
                    magnitude,
                    instigator,
                    payload,
                    frames,
                } => {
                    let parsed_payload = parse_optional_json_payload(payload.as_deref())?;
                    let mut rt = LuauRuntime::new("scripts").map_err(CliErr::internal)?;
                    rt.register_cue_handler_module("cues/combat_cues");
                    for &eid in state.world.entity_ids() {
                        if let Some(e) = state.world.hecs_entity(eid) {
                            if let Ok(mut asc) = state.world.ecs.get::<&mut AbilitySystemComp>(e) {
                                asc.ensure_runtime_init();
                            }
                        }
                    }
                    rt.send_gameplay_event(GameplayEvent {
                        tag: GameplayTag::new(tag),
                        instigator: *instigator,
                        target: *target_id,
                        magnitude: *magnitude,
                        payload: parsed_payload.clone(),
                    });
                    let step_n = (*frames).max(1);
                    let dt = 1.0 / 60.0;
                    let empty = std::collections::HashSet::new();
                    let mut total_cues = 0usize;
                    for f in 0..step_n {
                        let out = rt.step_tick(
                            &mut state.world,
                            dt,
                            ((f + 1) as f32) * dt,
                            &empty,
                            &empty,
                        );
                        total_cues += out.cues.len();
                    }
                    let target_snap = bus
                        .query_cpu(
                            &state,
                            EngineQuery::GasInspect {
                                entity: EntityId(*target_id),
                            },
                        )
                        .unwrap_or(serde_json::Value::Null);
                    Ok(serde_json::json!({
                        "event_tag": tag,
                        "instigator": instigator,
                        "target": target_id,
                        "magnitude": magnitude,
                        "payload": parsed_payload,
                        "frames_stepped": step_n,
                        "cues_emitted": total_cues,
                        "target_gas": target_snap,
                        "logs": rt.logs,
                    }))
                }
                GasAction::Cancel { .. } | GasAction::Tag { .. } => Err(CliErr::validation(
                    "Live GAS tag/cancel mutations require `--attach auto` (or use `claw gas inspect` / `activate` / `apply-effect` / `event` offline)",
                )),
            }
        }

        Commands::Script { action } => match action {
            ScriptAction::Check { path } => {
                if !path.exists() {
                    return Err(CliErr::not_found(format!(
                        "Script file not found: {}",
                        path.display()
                    )));
                }
                let src = std::fs::read_to_string(path).map_err(|e| CliErr::internal(e.to_string()))?;
                let rt = LuauRuntime::new("scripts").map_err(CliErr::internal)?;
                rt.check_syntax(&src, &path.display().to_string())
                    .map_err(CliErr::validation)?;
                Ok(serde_json::json!({
                    "valid": true,
                    "path": path.display().to_string(),
                    "bytes": src.len(),
                }))
            }
            ScriptAction::Reload { .. } | ScriptAction::Logs { .. } => Err(CliErr::validation(
                "Script reload/logs require `--attach auto` on a running Studio or Player instance",
            )),
        },
    }
}

fn read_jsonl_commands(file: &Path) -> Result<Vec<EngineCommand>, CliErr> {
    if !file.exists() {
        return Err(CliErr::not_found(format!(
            "Replay file not found: {}",
            file.display()
        )));
    }
    let text = std::fs::read_to_string(file).map_err(|e| CliErr::internal(e.to_string()))?;
    let mut cmds = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cmd: EngineCommand = serde_json::from_str(trimmed).map_err(|e| {
            CliErr::validation(format!("Line {} invalid EngineCommand: {e}", line_no + 1))
        })?;
        cmds.push(cmd);
    }
    Ok(cmds)
}

fn parse_optional_json_payload(payload: Option<&str>) -> Result<serde_json::Value, CliErr> {
    match payload {
        None => Ok(serde_json::Value::Null),
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| CliErr::validation(format!("Invalid --payload JSON: {e}"))),
    }
}

fn parse_set_by_caller_pairs(
    items: &[String],
) -> Result<std::collections::BTreeMap<String, f32>, CliErr> {
    let mut map = std::collections::BTreeMap::new();
    for item in items {
        let Some((k, v)) = item.split_once('=') else {
            return Err(CliErr::validation(format!(
                "Invalid --set-by-caller '{item}' (expected KEY=VALUE, e.g. Data.Damage=-30)"
            )));
        };
        let key = k.trim();
        if key.is_empty() {
            return Err(CliErr::validation(format!(
                "Empty key in --set-by-caller '{item}'"
            )));
        }
        let val: f32 = v.trim().parse().map_err(|_| {
            CliErr::validation(format!(
                "Invalid float in --set-by-caller '{item}' (got '{}')",
                v.trim()
            ))
        })?;
        if !val.is_finite() {
            return Err(CliErr::validation(format!(
                "Non-finite float in --set-by-caller '{item}'"
            )));
        }
        map.insert(key.to_string(), val);
    }
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
fn build_cli_gameplay_effect(
    id: &str,
    effect_json: Option<&str>,
    effect_file: Option<&Path>,
    attr: Option<&str>,
    op: &str,
    value: Option<f32>,
    duration: Option<f32>,
    infinite: bool,
    period: Option<f32>,
    execute_on_apply: bool,
    grant_tags: &[String],
    cues: &[String],
) -> Result<GameplayEffectDef, CliErr> {
    if effect_json.is_some() && effect_file.is_some() {
        return Err(CliErr::validation(
            "Pass either --effect-json or --effect-file, not both",
        ));
    }
    if let Some(raw) = effect_json {
        return serde_json::from_str::<GameplayEffectDef>(raw)
            .map_err(|e| CliErr::validation(format!("Invalid --effect-json: {e}")));
    }
    if let Some(path) = effect_file {
        if !path.exists() {
            return Err(CliErr::not_found(format!(
                "Effect JSON file not found: {}",
                path.display()
            )));
        }
        let text =
            std::fs::read_to_string(path).map_err(|e| CliErr::internal(e.to_string()))?;
        return serde_json::from_str::<GameplayEffectDef>(&text)
            .map_err(|e| CliErr::validation(format!("Invalid --effect-file JSON: {e}")));
    }

    if infinite && duration.is_some() {
        return Err(CliErr::validation(
            "Pass either --duration or --infinite, not both",
        ));
    }
    let duration_policy = if infinite {
        DurationPolicy::Infinite
    } else if let Some(d) = duration {
        if !d.is_finite() || d <= 0.0 {
            return Err(CliErr::validation(format!(
                "--duration must be a positive finite number (got {d})"
            )));
        }
        DurationPolicy::Duration(d)
    } else {
        DurationPolicy::Instant
    };

    if let Some(p) = period {
        if !p.is_finite() || p < 1e-3 {
            return Err(CliErr::validation(format!(
                "--period must be a finite number >= 0.001 (got {p})"
            )));
        }
    }

    let mut modifiers = Vec::new();
    if let Some(attr_name) = attr {
        let trimmed = attr_name.trim();
        if trimmed.is_empty() {
            return Err(CliErr::validation("--attr must not be empty"));
        }
        let mag_val = value.ok_or_else(|| {
            CliErr::validation("--value is required when --attr is specified")
        })?;
        if !mag_val.is_finite() {
            return Err(CliErr::validation(format!(
                "--value must be finite (got {mag_val})"
            )));
        }
        let mod_op = match op.trim().to_ascii_lowercase().as_str() {
            "add" => ModifierOp::Add,
            "multiply" | "mul" => ModifierOp::Multiply,
            "divide" | "div" => ModifierOp::Divide,
            "override" | "set" => ModifierOp::Override,
            other => {
                return Err(CliErr::validation(format!(
                    "Unknown --op '{other}' (expected add | multiply | divide | override)"
                )));
            }
        };
        modifiers.push(GameplayEffectModifier {
            attribute: trimmed.to_string(),
            op: mod_op,
            magnitude: ModifierMagnitude::ScalableFloat { value: mag_val },
        });
    } else if value.is_some() {
        return Err(CliErr::validation(
            "--attr is required when --value is specified",
        ));
    }

    if modifiers.is_empty() && grant_tags.is_empty() && cues.is_empty() {
        return Err(CliErr::validation(
            "Specify --effect-json, --effect-file, or at least one of --attr/--value, --grant-tag, or --cue",
        ));
    }

    Ok(GameplayEffectDef {
        id: id.to_string(),
        duration_policy,
        period,
        execute_periodic_on_apply: execute_on_apply,
        modifiers,
        granted_tags: grant_tags.iter().map(GameplayTag::new).collect(),
        gameplay_cues: cues.iter().map(GameplayTag::new).collect(),
        ..Default::default()
    })
}

fn parse_cli_vec3(s: &str) -> Result<[f32; 3], CliErr> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| CliErr::validation(format!("Expected 'x,y,z' floats, got '{s}'")))?;
    if parts.len() != 3 || !parts.iter().all(|v| v.is_finite()) {
        return Err(CliErr::validation(format!(
            "Expected 3 finite comma-separated floats, got '{s}'"
        )));
    }
    Ok([parts[0], parts[1], parts[2]])
}

fn parse_dither(s: &str) -> Option<DitherMode> {
    match s.to_ascii_lowercase().as_str() {
        "none" => Some(DitherMode::None),
        "bayer4" | "bayer4x4" => Some(DitherMode::Bayer4x4),
        "bayer8" | "bayer8x8" => Some(DitherMode::Bayer8x8),
        "checker" => Some(DitherMode::Checker),
        "diagonal" => Some(DitherMode::Diagonal),
        "blue_noise" | "bluenoise" => Some(DitherMode::BlueNoise),
        _ => None,
    }
}
