mod agent_cmds;
mod build_cmds;
mod debug_cmds;
mod mcp_server;
mod minitool_audit;
mod pack_graph;
mod project_cmds;
mod rpc_client;
mod sdk_cmds;
mod spxlite;
mod cinematics_cmds;
mod spline_cmds;
mod vfx_cmds;
mod wind_cmds;

use clap::{Parser, Subcommand, ValueEnum};
use engine_anim::{AnimParamValue, AnimPlayerComp, SkeletonComp};
use engine_assets::asset_server::AssetServer;
use engine_assets::codecs::{
    AssetExportOptions, AssetFileStats, AssetFormat, AssetImportOptions, GltfExportMode,
    export_world_buffer_to_path, import_splats_from_path, inspect_asset_file, vox_codec,
};
use engine_assets::loader::save_ink_raw_buffer;
use engine_audio::{
    AudioBackendKind, AudioBankComp, AudioBusLayout, AudioDriverMode, AudioEngine,
    AudioSourceComp, SPLAX_WWISE_ABI_VERSION, VoiceSpatialParams,
    WwiseDynamicBridge, WwiseManifest, linear_to_db, measure_energy,
    render_waveform_spectrum_rgba8, write_wav_file, wwise_fnv1_hash,
};
use engine_chemistry::{
    ElementKind, EnvironmentFieldComp, render_heatmap_rgba8, step_environment_field,
};
use engine_command::bus::{CommandBus, EngineState};
use engine_command::command::{
    CameraPatch, CameraPreset, CommandSource, EngineCommand, EngineQuery, RenderSettingsPatch,
    SimControl,
};
use engine_command::schema::try_dump_schema;
use project_cmds::InitTemplate;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{EntityId, GlobalTransform, Transform};
use engine_gameplay::{
    CharacterControllerComp, CharacterStepInput, NavGoal, step_character_controller,
};
use engine_scene::collision::build_gameplay_collision_world;
use engine_splat::paint::{
    BuiltInStamp, PaintBlendMode, PaintDab, PaintFalloff, PaintOp, PaintStrokeStyle,
};
use engine_splat::sdf::{SdfAxis, SdfModifier};
use engine_splat::sprite_extrude::{BuiltInSprite, SpriteExtrudeComp, SpriteExtrudeProfile};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_render_config::render_settings::FootprintShape;
use engine_pcg::{
    PcgWorldRecipe, TEMP_MAX_C, TEMP_MIN_C, WhittakerBiomeKind, default_whittaker_palette,
    hash_world_recipe, temp01_to_celsius,
};
use engine_terrain::{
    TerrainBrushKind, TerrainBrushOp, TerrainComp, TerrainGenConfig, TerrainSpline,
    TerrainSplineKind, TrailChannel,
};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_gas::{
    AbilitySystemComp, DurationPolicy, GameplayEffectDef, GameplayEffectModifier, GameplayEvent,
    GameplayTag, ModifierMagnitude, ModifierOp,
};
use engine_gpu::context::GpuContext;
use engine_gpu::splat_pool::GpuSplatPool;
use engine_physics_mpm::solver::MpmSolver;
use engine_render::observability::{
    diff_png_files, render_debug_contact_sheet, render_diagnostic_passes,
    render_turnaround_contact_sheet, DebugSheetPreset,
};
use engine_render::pipeline::SplatRenderer;
use engine_render::settings::{DebugView, DitherMode};
use engine_runtime::ipc::discover_instances;
use engine_runtime::mpm_builder::rebuild_mpm_from_world_with_assets;
use engine_samples::builtin_world_by_name;
use engine_scene::scene_doc::{
    SceneDoc, assemble_scene_instances, collect_scene_lighting_input, collect_world_export_splats,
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

#[inline(never)]
fn run_scene_validate_offline(
    state: &mut EngineState,
    project: Option<&Path>,
    scene: Option<&Path>,
) -> Result<serde_json::Value, CliErr> {
    let vfs_ctx = resolve_offline_project_context(project, scene).ok().flatten();
    let cfg = engine_scene::verifier::VerificationConfig {
        checks: engine_scene::verifier::VerifyCheckKind::INTEGRITY_ONLY.to_vec(),
        ..Default::default()
    };
    let report = engine_scene::verifier::verify_scene_with_vfs(
        &state.world,
        &mut state.assets,
        vfs_ctx.as_ref().map(|c| c.vfs.as_ref()),
        &cfg,
    );
    let payload = serde_json::json!({
        "valid": report.passed,
        "scene": state.world.meta.name,
        "entities": report.total_entities,
        "authored_entities": report.authored_entities,
        "prefab_instances_expanded": report.prefab_instances_expanded,
        "unique_splat_assets": report.unique_splat_assets,
        "splats": report.total_splats,
        "report": report,
    });
    if !report.passed {
        return Err(CliErr::assertion_with_data(
            format!(
                "Scene validation failed with {} error(s): {}",
                report.error_count, report.summary
            ),
            payload,
        ));
    }
    Ok(payload)
}

#[derive(Debug)]
pub(crate) struct CliErr {
    code: i32,
    tag: &'static str,
    message: String,
    data: Option<serde_json::Value>,
}

impl CliErr {
    pub(crate) fn validation(msg: impl Into<String>) -> Self {
        Self {
            code: exit_code::VALIDATION,
            tag: "validation_error",
            message: msg.into(),
            data: None,
        }
    }
    pub(crate) fn not_found(msg: impl Into<String>) -> Self {
        Self {
            code: exit_code::NOT_FOUND,
            tag: "not_found",
            message: msg.into(),
            data: None,
        }
    }
    pub(crate) fn assertion_with_data(msg: impl Into<String>, data: serde_json::Value) -> Self {
        Self {
            code: exit_code::ASSERTION_FAILED,
            tag: "assertion_failed",
            message: msg.into(),
            data: Some(data),
        }
    }
    pub(crate) fn internal(msg: impl Into<String>) -> Self {
        Self {
            code: exit_code::INTERNAL,
            tag: "internal_error",
            message: msg.into(),
            data: None,
        }
    }
    pub(crate) fn from_rpc(e: (i32, &'static str, String)) -> Self {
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
    name = "splax",
    about = "SplaX — Agent-Native Dual-Mode Pixel Gaussian Splat Engine CLI"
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

    /// Explicit SplaX game project root directory containing `splax.project.ron`
    #[arg(long, global = true)]
    project: Option<PathBuf>,

    /// Live IPC HTTP request timeout in milliseconds (overrides `SPLAX_IPC_TIMEOUT_MS`, default 30000)
    #[arg(long, global = true)]
    timeout_ms: Option<u64>,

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
    /// Skeletal & GPU-skinned animation: inspect, play, set-param, sample pose, and export Sprite Sheet + JSON atlas
    Anim {
        #[command(subcommand)]
        action: AnimAction,
    },
    /// Chunked 2.5D heightfield terrain: inspect, generate, sculpt, paint, splines, trails, query & heightmap export
    Terrain {
        #[command(subcommand)]
        action: TerrainAction,
    },
    /// Deterministic PCG World Graph compiler: compile recipes, inspect zones, list Whittaker biomes & export recipes
    Pcg {
        #[command(subcommand)]
        action: PcgAction,
    },
    /// Persistent Environment Field & Elemental Chemistry: inspect, sample, inject elements, step & export heatmap PNG
    Chem {
        #[command(subcommand)]
        action: ChemAction,
    },
    /// Unified 3D Wind Field (God of War Motors, Gusts, Guiding Wind & Foliage): inspect, sample, inject impulses
    Wind {
        #[command(subcommand)]
        action: wind_cmds::WindAction,
    },
    /// Declarative relational spatial layout solver (OnTopOf, GroundSnap, SnapSocket, FlushAgainst, MinClearance, Spline)
    Layout {
        #[command(subcommand)]
        action: agent_cmds::LayoutAction,
    },
    /// Multi-level deterministic 3D scene verifier (Geometry, Support, Clearance, Connectivity, Scale, optional Physics)
    Verify(agent_cmds::VerifyArgs),
    /// Read-only visual & structural inspection for Modeling Agents (state-graph, 4-view entity-sheet, id-map, compare, health)
    Inspect {
        #[command(subcommand)]
        action: agent_cmds::InspectAction,
    },
    /// 6-stage agentic 3D modeling pipeline harness, human entity locks, spatial pins, Best-of-K branches & 3-tier memory
    Pipeline {
        #[command(subcommand)]
        action: agent_cmds::PipelineAction,
    },
    /// Model-agnostic JSON-RPC 2.0 Stdio MCP server for external AI agents (`splax mcp serve`)
    Mcp {
        #[command(subcommand)]
        action: agent_cmds::McpAction,
    },
    /// Sandboxed Luau Authoring PTC (Programmatic Tool Calling) single-transaction runner (`splax ptc run`)
    Ptc {
        #[command(subcommand)]
        action: agent_cmds::PtcAction,
    },
    /// Voxel-backed structural destruction: inspect integrity, carve spheres, detonate blasts & reset damage
    Destruct {
        #[command(subcommand)]
        action: DestructAction,
    },
    /// Non-destructive Viewport Splat Material Painting & Projection Decals (stroke, decal, coat, clear)
    Paint {
        #[command(subcommand)]
        action: PaintAction,
    },
    /// 2D Pixel Art Sprite Extrusion (Flat / Beveled / EDT-Inflated / Heightmap) & Destructible Voxel conversion
    Sprite {
        #[command(subcommand)]
        action: SpriteAction,
    },
    /// 2.5D Layered Navigation Grid & AI Pathing (bake, path, inspect, set-goal)
    Nav {
        #[command(subcommand)]
        action: NavAction,
    },
    /// Standard Kinematic Character Controller (move, teleport, inspect)
    Char {
        #[command(subcommand)]
        action: CharAction,
    },
    /// Pure Luau-Callback Spatial Trigger Volumes (list, inspect)
    Trigger {
        #[command(subcommand)]
        action: TriggerAction,
    },
    /// Godot-style Multi-Bus Audio Mixer, 3D Spatial Occlusion & Native Audiokinetic Wwise Middleware
    Audio {
        #[command(subcommand)]
        action: AudioAction,
    },
    /// Scaffold a standalone closed-source SplaX game project (`splax.project.ron`, scenes, Luau scripts, `.d.luau`)
    Init {
        /// Project display name
        name: String,
        /// Target directory (defaults to `./<name>`)
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Starter game template
        #[arg(long, value_enum, default_value_t = InitTemplate::ActionRpg)]
        template: InitTemplate,
    },
    /// Diagnose project manifest, startup scene, Luau script syntax, and asset references
    Doctor {
        /// Treat Splat-First architecture warnings (>4KB ParamBuf, 0-geometry custom passes, >500 unbaked SDFs) as errors
        #[arg(long)]
        strict: bool,
    },
    /// Pack a game project into a shipping `.splaxpak` archive, or run `splax pack analyze`
    Pack {
        #[command(subcommand)]
        action: Option<build_cmds::PackAction>,
        /// Output `.splaxpak` file path (when no subcommand is given)
        #[arg(long, default_value = "dist/game.splaxpak")]
        out: PathBuf,
        /// Asset selection mode (`reachable` = dependency-graph culling, `all` = legacy full dir)
        #[arg(long, value_enum)]
        pack_mode: Option<build_cmds::PackModeArg>,
        /// Disable incremental cook cache under `.splax/cook_cache`
        #[arg(long)]
        no_cache: bool,
    },
    /// Build & package a game project for Desktop, WebGPU (WASM), Mobile, Xiaohongshu MiniTool, or Bilibili
    Build {
        /// Target export platform (`windows`, `windows-single`, `linux`, `macos`, `web`, `xhs-minitool`, `bilibili-minigame`, `bilibili-h5`, `android`, `ios`)
        #[arg(long, value_enum)]
        target: build_cmds::BuildTargetArg,
        /// Optional named preset inside `export_presets.ron`
        #[arg(long)]
        preset_name: Option<String>,
        /// Output directory (defaults to `<project>/dist/<target>`)
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Explicit Export Templates root directory (overrides `SPLAX_TEMPLATES_DIR`)
        #[arg(long)]
        templates_dir: Option<PathBuf>,
        /// Dev export (keeps cheat CVars / web telemetry enabled)
        #[arg(long)]
        dev: bool,
        /// Embed `.splaxpak` directly into the Desktop executable trailer (`SPLXTRL1`)
        #[arg(long)]
        embed_pak: bool,
        /// Override asset selection mode (`reachable` = default tree-shaking, `all` = full directory)
        #[arg(long, value_enum)]
        pack_mode: Option<build_cmds::PackModeArg>,
        /// Enable L3 per-scene multi-pak chunking (`game.splaxpak` + `chunks/chunk_*.splaxpak` + `chunks.manifest.json`)
        #[arg(long)]
        chunk_by_scene: bool,
        /// Run dependency analysis & culling report only without writing build artifacts
        #[arg(long)]
        dry_run: bool,
        /// Disable `.splax/cook_cache/` incremental cook cache
        #[arg(long)]
        no_cache: bool,
        /// Auto-bake unbaked `ProceduralSdfComp` scenes into `.spz` in the packed copy (never mutates source files)
        #[arg(long)]
        auto_bake_splats: bool,
        /// Run WebGPU InstantGS multi-view differentiable polish on decimated `SPXL` Lite payloads (`xhs-minitool`, `bilibili-minigame`, `bilibili-h5`)
        #[arg(long)]
        refine_spxl: bool,
        /// Optional path to write the full JSON build & culling analysis report
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Serve a WebGPU export directory locally over HTTP (with proper WASM/gzip/COOP-COEP headers)
    Serve {
        /// Directory containing `index.html`, `splax_player_web_bg.wasm`, and `game.splaxpak`
        dir: PathBuf,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Send Cross-Origin-Opener-Policy & Cross-Origin-Embedder-Policy headers
        #[arg(long)]
        coop_coep: bool,
    },
    /// Inspect, verify, or initialize Export Templates and `export_presets.ron`
    Templates {
        #[command(subcommand)]
        action: build_cmds::TemplatesAction,
    },
    /// Launch `splax-player` on a game project or `.splaxpak` archive
    Run {
        /// Shipping `.splaxpak` archive to boot
        #[arg(long)]
        pak: Option<PathBuf>,
        /// Optional startup scene URI override (e.g. `res://scenes/main.ron`)
        #[arg(long)]
        scene_uri: Option<String>,
        /// Enable dev JSON-RPC IPC server inside Player
        #[arg(long)]
        dev_ipc: bool,
    },
    /// Launch `splax-studio` editor on a game project
    Studio {
        /// Optional startup scene path or URI
        #[arg(long)]
        scene_uri: Option<String>,
    },
    /// Headless & Live Retained Pixel UI (`UiCanvasComp`): inspect, click, set-text
    Ui {
        #[command(subcommand)]
        action: UiAction,
    },
    /// Live synthetic keyboard/mouse/action input injection (`--attach auto`)
    Input {
        #[command(subcommand)]
        action: InputAction,
    },
    /// Reusable Prefab workflows (`create`, `instantiate`, `inspect`)
    Prefab {
        #[command(subcommand)]
        action: PrefabAction,
    },
    /// Inspect or clear sandboxed `user://` persistent game save storage
    Save {
        #[command(subcommand)]
        action: SaveAction,
    },
    /// OpenRPC 1.3.2 service discovery
    Rpc {
        #[command(subcommand)]
        action: RpcAction,
    },
    /// Coding-Agent-Native structured log triage, incremental queries, context, bookmarks & assertions
    Log {
        #[command(subcommand)]
        action: debug_cmds::LogAction,
    },
    /// Runtime CVars, console commands, Studio 3D DebugDraw, CPU Profiler, Chrome Trace & diagnostic bundle
    Debug {
        #[command(subcommand)]
        action: debug_cmds::DebugAction,
    },
    /// Parametric 3D splines: create, inspect, arc-length sample, edit & stamp onto terrain
    Spline {
        #[command(subcommand)]
        action: spline_cmds::SplineAction,
    },
    /// Assetized `.vfx.ron` Effect Recipes: list, validate, init-preset, spawn & inspect
    Vfx {
        #[command(subcommand)]
        action: vfx_cmds::VfxAction,
    },
    /// Material Contact Response Matrix (`.contacts.ron`): inspect, dry-run test, emit & validate
    Contact {
        #[command(subcommand)]
        action: vfx_cmds::ContactAction,
    },
    /// Cinemachine-style Virtual Camera Stack: list, cut, and smooth eased blend
    Cam {
        #[command(subcommand)]
        action: cinematics_cmds::CamAction,
    },
    /// Multi-track nested Level Sequencer: inspect, validate, scrub, play & headless trailer render
    Seq {
        #[command(subcommand)]
        action: cinematics_cmds::SeqAction,
    },
    /// Extensible Agent-Native Workflows (strict Design -> Reference -> Modeling -> Verify/Rework & custom templates)
    Workflow {
        #[command(subcommand)]
        action: agent_cmds::WorkflowAction,
    },
    /// External standalone Agent Harness (`splax-harness`) desktop launcher
    Harness {
        #[command(subcommand)]
        action: agent_cmds::HarnessAction,
    },
    /// Film + Game Cinematic Lighting tools (Lookdev 18% Grey/Chrome Balls, Lighting QC audit, Master Light Rigs)
    Lighting {
        #[command(subcommand)]
        action: agent_cmds::LightingAction,
    },
    /// Film DI Color Grading tools (4-Panel Video Scopes, Grading QC audit, .cube 3D LUT import/export, Show Look presets)
    Color {
        #[command(subcommand)]
        action: agent_cmds::ColorAction,
    },
}

#[derive(Subcommand)]
enum UiAction {
    /// Inspect all `UiCanvasComp` trees and nodes
    Inspect {
        /// Optional specific canvas entity ID
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Trigger a UI button click by node ID
    Click { node_id: String },
    /// Update text on a UI Label/Button/Panel node by ID
    SetText { node_id: String, text: String },
}

#[derive(Subcommand)]
enum InputAction {
    /// Hold a key down (`W`, `A`, `S`, `D`, `Space`, `Enter`, `Up`, ...)
    KeyDown { key: String },
    /// Release a held key
    KeyUp { key: String },
    /// Press a key for N simulation ticks and release it
    Tap {
        key: String,
        #[arg(long, default_value_t = 1)]
        frames: u32,
    },
    /// Move virtual mouse cursor to viewport coordinates (px)
    MouseMove { x: f32, y: f32 },
    /// Click a mouse button (`left` | `right` | `middle`) at optional viewport coordinates
    Click {
        #[arg(long, default_value = "left")]
        button: String,
        #[arg(long)]
        x: Option<f32>,
        #[arg(long)]
        y: Option<f32>,
    },
    /// Trigger a named action from `splax.project.ron` `input_actions` (e.g. `jump`, `attack`)
    Action {
        name: String,
        #[arg(long, default_value_t = 1)]
        frames: u32,
    },
    /// Inspect Enhanced Input contexts, actions, triggers, gamepads & replay state (live or offline asset)
    Inspect {
        #[arg(long)]
        player: Option<u8>,
        /// Optional offline `.input.ron` file to inspect without attaching
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Validate a `.input.ron` Enhanced Input asset offline (checks deadzones, actions, and chord/combo cycles)
    Validate { file: PathBuf },
    /// Generate a starter `.input.ron` Enhanced Input asset file
    InitAsset {
        #[arg(long)]
        out: PathBuf,
    },
    /// Manage active InputMappingContexts (`list` | `add` | `remove` | `clear`)
    Context {
        op: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        priority: Option<i32>,
        #[arg(long)]
        player: Option<u8>,
    },
    /// Inject virtual gamepad events (`connect` | `disconnect` | `button` | `stick` | `trigger` | `rumble`)
    Gamepad {
        op: String,
        #[arg(long, default_value_t = 0)]
        slot: u8,
        #[arg(long)]
        button: Option<String>,
        #[arg(long)]
        down: Option<bool>,
        #[arg(long, default_value_t = false)]
        right: bool,
        #[arg(long)]
        x: Option<f32>,
        #[arg(long)]
        y: Option<f32>,
        #[arg(long)]
        value: Option<f32>,
        #[arg(long)]
        low: Option<f32>,
        #[arg(long)]
        high: Option<f32>,
        #[arg(long)]
        duration: Option<f32>,
    },
    /// Programmatically rebind, listen, save, reset, or list overrides (`list` | `set` | `begin` | `cancel` | `save` | `reset`)
    Rebind {
        op: String,
        #[arg(long)]
        context: Option<String>,
        #[arg(long)]
        action: Option<String>,
        #[arg(long)]
        mapping_index: Option<usize>,
        #[arg(long)]
        key: Option<String>,
        #[arg(long)]
        player: Option<u8>,
    },
    /// Start or stop deterministic input recording (`start` | `stop`)
    Record {
        op: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Control deterministic input replay (`play` | `stop` | `status`)
    Replay {
        op: String,
        #[arg(long)]
        file: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum PrefabAction {
    /// Save an existing entity as a reusable `.prefab.ron` file
    Create {
        entity_id: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Instantiate a `.prefab.ron` (or `res://prefabs/...`) into the scene
    Instantiate {
        path: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        x: f32,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        y: f32,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        z: f32,
    },
    /// Inspect a `.prefab.ron` file metadata and components
    Inspect { path: PathBuf },
}

#[derive(Subcommand)]
enum SaveAction {
    /// Inspect files in the project's `user://` persistent save directory
    Inspect,
    /// Clear one key or all save files (`--all`) in `user://`
    Clear {
        /// Specific relative save key (e.g. `save.json`)
        #[arg(long)]
        key: Option<String>,
        /// Delete all files inside `user://`
        #[arg(long)]
        all: bool,
    },
}

#[derive(Subcommand)]
enum RpcAction {
    /// Emit the machine-readable OpenRPC 1.3.2 specification document
    Discover,
}

#[derive(Subcommand)]
enum NavAction {
    /// Bake a 2.5D layered NavGridComp from Terrain + Static SDF/CSG + Destructible Voxels
    Bake {
        /// Optional NavGridComp entity ID (defaults to first active NavGridComp)
        #[arg(long)]
        entity: Option<u64>,
        /// Persist bake on Edit world (live mode defaults to Play runtime)
        #[arg(long)]
        edit_persistent: bool,
    },
    /// Compute a 2.5D A* string-pulled path between two world points
    Path {
        /// Optional NavGridComp entity ID
        #[arg(long)]
        entity: Option<u64>,
        /// Start point `X,Y,Z`
        #[arg(long, allow_hyphen_values = true)]
        from: String,
        /// Goal point `X,Y,Z`
        #[arg(long, allow_hyphen_values = true)]
        to: String,
        /// Ignore EnvironmentFieldComp chemistry hazard costs
        #[arg(long)]
        ignore_hazards: bool,
    },
    /// Inspect NavGridComp (baked cells/spans/generation) or NavAgentComp (goal/status/path)
    Inspect {
        /// Optional entity ID (defaults to first active NavGridComp)
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Set a NavAgentComp goal (`idle`, `point`, `follow`, `patrol`)
    SetGoal {
        entity_id: u64,
        /// Goal mode: idle | point | follow | patrol
        #[arg(long)]
        mode: String,
        /// Target world position `X,Y,Z` for `--mode point`
        #[arg(long, allow_hyphen_values = true)]
        pos: Option<String>,
        /// Target entity ID for `--mode follow`
        #[arg(long)]
        target: Option<u64>,
        /// Semicolon-separated waypoints `X1,Y1,Z1;X2,Y2,Z2` for `--mode patrol`
        #[arg(long, allow_hyphen_values = true)]
        waypoints: Option<String>,
        /// Loop patrol waypoints (default true)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        loop_patrol: bool,
        /// Seconds to pause at each patrol waypoint
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.5)]
        wait: f32,
        /// Repath distance threshold for `--mode follow`
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.65)]
        repath_dist: f32,
        /// Persist goal onto Edit world
        #[arg(long)]
        edit_persistent: bool,
    },
}

#[derive(Subcommand)]
enum CharAction {
    /// Drive a CharacterControllerComp with wish direction XZ, jump, sprint, and optional duration/frames
    Move {
        entity_id: u64,
        /// World-space wish X in [-1, 1]
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        dx: f32,
        /// World-space wish Z in [-1, 1]
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        dz: f32,
        /// Trigger jump
        #[arg(long)]
        jump: bool,
        /// Hold sprint multiplier
        #[arg(long)]
        sprint: bool,
        /// Optional hold duration in seconds (live mode / offline multi-frame)
        #[arg(long, allow_hyphen_values = true)]
        duration: Option<f32>,
        /// Optional simulation frames to advance immediately (default 0 live, 1 offline; max 3600)
        #[arg(long, default_value_t = 0)]
        step_frames: u32,
    },
    /// Teleport a CharacterControllerComp to world position `X,Y,Z`
    Teleport {
        entity_id: u64,
        /// Target world position `X,Y,Z`
        #[arg(long, allow_hyphen_values = true)]
        pos: String,
        /// Persist teleport onto Edit world
        #[arg(long)]
        edit_persistent: bool,
    },
    /// Inspect CharacterControllerComp position, velocity, grounded & ground_entity state
    Inspect { entity_id: u64 },
}

#[derive(Subcommand)]
enum TriggerAction {
    /// List all TriggerVolumeComp entities with shapes, filter tags & live overlap counts
    List,
    /// Inspect one TriggerVolumeComp (or all triggers if `--entity` omitted)
    Inspect {
        #[arg(long)]
        entity: Option<u64>,
    },
}

#[derive(Subcommand)]
enum AudioAction {
    /// Inspect audio engine backend, driver, buses, active voices, Wwise states/RTPCs & recent events
    Status,
    /// List mixer buses with volume dB, Mute/Solo/Bypass state & live stereo VU peaks
    Buses,
    /// Modify a Godot-style audio mixer bus (`Master`, `SFX`, `Music`, `Ambient`, `UI`, `Voice`)
    BusSet {
        /// Bus name (case-insensitive)
        bus: String,
        /// Bus gain in dB `[-80, 12]`
        #[arg(long, allow_hyphen_values = true)]
        volume_db: Option<f32>,
        /// Mute bus (`true` / `false`)
        #[arg(long)]
        mute: Option<bool>,
        /// Solo bus (`true` / `false`)
        #[arg(long)]
        solo: Option<bool>,
        /// Bypass all DSP effects on this bus (`true` / `false`)
        #[arg(long)]
        bypass_fx: Option<bool>,
    },
    /// Post a Wwise Event (or Native emulated event) globally, on an entity, or at a 3D world position
    Play {
        /// Event name (e.g. `Play_Bell_Toll`, `Play_Fireball`, `Play_Footstep`, `Play_Fountain_Loop`)
        event: String,
        /// Optional emitter entity ID
        #[arg(long)]
        entity: Option<u64>,
        /// Optional 3D world position `X,Y,Z`
        #[arg(long, allow_hyphen_values = true)]
        pos: Option<String>,
        /// Optional simulation frames to advance after posting (default 0 live, 6 offline; max 3600)
        #[arg(long, default_value_t = 0)]
        step_frames: u32,
    },
    /// Stop all currently active audio voices
    Stop,
    /// Set a Wwise RTPC / GameParameter globally or on a specific entity
    Rtpc {
        /// RTPC name (e.g. `PlayerSpeed`, `FireIntensity`, `MasterVolume`)
        name: String,
        /// Finite numeric value
        #[arg(allow_hyphen_values = true)]
        value: f32,
        /// Optional entity ID (global RTPC if omitted)
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Set a per-entity Wwise Switch (e.g. `Surface Stone|Wood|Water|Ice`)
    Switch {
        /// Switch group name
        group: String,
        /// Switch state name
        state: String,
        /// Target entity ID
        #[arg(long)]
        entity: u64,
    },
    /// Set a global Wwise State (e.g. `MusicState Explore|Combat`)
    State {
        /// State group name
        group: String,
        /// State value name
        state: String,
    },
    /// Manage Wwise SoundBanks (`load`, `unload`, `inspect`)
    Bank {
        #[command(subcommand)]
        action: AudioBankAction,
    },
    /// Switch active audio backend (`auto | native | wwise | null`)
    Backend {
        /// Backend kind: `auto`, `native`, `wwise`, or `null`
        kind: String,
    },
    /// Deterministically bounce scene audio to a 48 kHz stereo PCM16 `.wav` (+ optional waveform/spectrogram PNG)
    Bounce {
        /// Output `.wav` file path
        #[arg(long)]
        out: PathBuf,
        /// Number of 60 Hz simulation frames to bounce (`1..=3600`, default 90 = 1.5s)
        #[arg(long, default_value_t = 90)]
        frames: u32,
        /// Optional Wwise/Native event to post at frame 0 (e.g. `Play_Bell_Toll`)
        #[arg(long)]
        event: Option<String>,
        /// Optional output path for an RGBA8 waveform + FFT spectrogram PNG
        #[arg(long)]
        viz_png: Option<PathBuf>,
    },
    /// Audiokinetic Wwise middleware diagnostics, manifest parser (`SoundBanksInfo.json` / `Wwise_IDs.h`) & WAAPI
    Wwise {
        #[command(subcommand)]
        action: WwiseAction,
    },
}

#[derive(Subcommand)]
enum AudioBankAction {
    /// Load a Wwise SoundBank (e.g. `Main.bnk`)
    Load { name: String },
    /// Unload a Wwise SoundBank
    Unload { name: String },
    /// Inspect loaded SoundBanks & scene `AudioBankComp` configuration
    Inspect,
}

#[derive(Subcommand)]
enum WwiseAction {
    /// Show Wwise C-ABI version, expected shared library path, discovery status & FNV-1 hash check
    Info,
    /// Parse a Wwise `SoundBanksInfo.json` or `Wwise_IDs.h` file into structured JSON
    ParseManifest {
        /// Path to `SoundBanksInfo.json` or `Wwise_IDs.h`
        path: PathBuf,
    },
    /// Send a lightweight HTTP JSON-RPC call to Wwise Authoring API (WAAPI)
    Waapi {
        /// WAAPI HTTP endpoint URL
        #[arg(long, default_value = "http://127.0.0.1:8080/waapi")]
        endpoint: String,
        /// WAAPI procedure URI
        #[arg(long, default_value = "ak.wwise.core.getInfo")]
        uri: String,
        /// Optional JSON object string for WAAPI `args`
        #[arg(long, default_value = "{}")]
        args_json: String,
    },
}

#[derive(Subcommand)]
enum PaintAction {
    /// Apply a local-space 3D splat brush stroke (one dab or semicolon-separated polyline) onto an entity
    Stroke {
        entity_id: u64,
        /// Local-space dab center `X,Y,Z` (or semicolon-separated polyline `X1,Y1,Z1;X2,Y2,Z2`)
        #[arg(long, allow_hyphen_values = true)]
        pos: String,
        /// Local-space surface normal `X,Y,Z` (defaults to `0,0,1`)
        #[arg(long, allow_hyphen_values = true, default_value = "0,0,1")]
        normal: String,
        #[arg(long, default_value_t = 0.30)]
        radius: f32,
        /// RGB color `R,G,B` (0..255)
        #[arg(long, default_value = "255,205,64")]
        color: String,
        #[arg(long, default_value_t = 1.0)]
        opacity: f32,
        #[arg(long, default_value_t = 0.65)]
        hardness: f32,
        /// Blend mode: mix | replace | multiply | add | erase
        #[arg(long, default_value = "replace")]
        blend: String,
        /// Falloff curve: soft | hard | dither
        #[arg(long, default_value = "soft")]
        falloff: String,
        /// Optional PBR palette slot (0=base, 1=Matte, 2=Brushed Gold, 3=Emissive Rune, 4=Crystal, 5=Moss)
        #[arg(long)]
        slot: Option<u8>,
        /// Optional footprint override: disc | square | diamond | star | chip | soft
        #[arg(long)]
        footprint: Option<String>,
        /// Optional color ramp override (0..15)
        #[arg(long)]
        ramp: Option<u8>,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.15)]
        normal_cone: f32,
    },
    /// Project a 2D pixel stamp or external PNG decal orthogonally onto an entity's curved splats
    Decal {
        entity_id: u64,
        /// Local-space projector origin `X,Y,Z`
        #[arg(long, allow_hyphen_values = true)]
        pos: String,
        /// Built-in 16x16 stamp: star | rune | skull | heart | crack | moss | target | stripe
        #[arg(long)]
        stamp: Option<String>,
        /// Optional external PNG image path
        #[arg(long)]
        image: Option<PathBuf>,
        #[arg(long, allow_hyphen_values = true, default_value = "1,0,0")]
        right: String,
        #[arg(long, allow_hyphen_values = true, default_value = "0,1,0")]
        up: String,
        #[arg(long, allow_hyphen_values = true, default_value = "0,0,-1")]
        forward: String,
        /// Half-extents `HX,HY,HZ`
        #[arg(long, default_value = "0.35,0.35,0.35")]
        extents: String,
        /// Multiplicative RGB tint `R,G,B`
        #[arg(long, default_value = "255,255,255")]
        tint: String,
        #[arg(long, default_value_t = 1.0)]
        opacity: f32,
        /// Blend mode: mix | replace | multiply | add | erase
        #[arg(long, default_value = "replace")]
        blend: String,
        /// Optional PBR palette slot (0..16)
        #[arg(long)]
        slot: Option<u8>,
        /// Optional footprint override
        #[arg(long)]
        footprint: Option<String>,
        /// Optional color ramp override (0..15)
        #[arg(long)]
        ramp: Option<u8>,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.25)]
        normal_fade: f32,
        /// Use bilinear filtering instead of crisp pixel-art nearest sampling
        #[arg(long, default_value_t = false)]
        bilinear: bool,
    },
    /// Apply a directional Surface Coat (e.g. top-down moss, snow, rust) filtered by local normal & height
    Coat {
        entity_id: u64,
        #[arg(long, allow_hyphen_values = true, default_value = "0,1,0")]
        axis: String,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.55)]
        min_dot: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 1.0)]
        max_dot: f32,
        #[arg(long, allow_hyphen_values = true)]
        min_y: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        max_y: Option<f32>,
        #[arg(long, default_value = "98,198,92")]
        color: String,
        #[arg(long, default_value_t = 0.95)]
        opacity: f32,
        #[arg(long, default_value_t = 0.25)]
        noise: f32,
        #[arg(long, default_value_t = 7)]
        seed: u32,
        #[arg(long)]
        slot: Option<u8>,
        #[arg(long)]
        footprint: Option<String>,
        #[arg(long)]
        ramp: Option<u8>,
    },
    /// Clear all paint operations from an entity's SplatPaintLayerComp
    Clear { entity_id: u64 },
}

#[derive(Subcommand)]
enum SpriteAction {
    /// Spawn a 3D extruded pixel-art sprite from an external PNG or one of 6 built-in starter sprites
    Extrude {
        /// Optional path to a 2D RGBA8 PNG pixel sprite
        #[arg(long)]
        image: Option<PathBuf>,
        /// Built-in 16x16 sprite when `--image` is omitted: sword | shield | potion | heart | key | crystal
        #[arg(long, default_value = "sword")]
        builtin: String,
        #[arg(long)]
        name: Option<String>,
        /// Extrusion profile: flat | beveled | inflated | heightmap
        #[arg(long, default_value = "inflated")]
        profile: String,
        #[arg(long, default_value_t = 5)]
        depth: u8,
        #[arg(long, default_value_t = 1)]
        bevel: u8,
        #[arg(long, default_value_t = 0.9)]
        roundness: f32,
        /// Optional grayscale heightmap PNG for `--profile heightmap`
        #[arg(long)]
        heightmap: Option<PathBuf>,
        #[arg(long, default_value_t = 0.085)]
        pixel_size: f32,
        #[arg(long, default_value_t = 128)]
        alpha_threshold: u8,
        #[arg(long, default_value_t = 0.82)]
        side_darken: f32,
        #[arg(long, default_value_t = 0.0)]
        outline_darken: f32,
        #[arg(long, allow_hyphen_values = true, default_value = "0,0.04,0")]
        pos: String,
        #[arg(long, allow_hyphen_values = true, default_value = "0,0,0")]
        rot: String,
        #[arg(long, default_value = "1,1,1")]
        scale: String,
        /// Spawn directly as a blastable DestructibleVoxelComp entity
        #[arg(long, default_value_t = false)]
        as_destructible: bool,
    },
    /// Convert an existing SpriteExtrudeComp entity into a blastable DestructibleVoxelComp
    ToDestructible { entity_id: u64 },
}

#[derive(Subcommand)]
enum PcgAction {
    /// Compile a PcgWorldRecipe (LivingValley default or --recipe .ron/.json) into terrain, chemistry & landmarks
    Compile {
        /// Optional deterministic seed override (overrides recipe.seed if specified)
        #[arg(long)]
        seed: Option<u32>,
        /// Optional path to a PcgWorldRecipe .ron or .json file (defaults to LivingValley)
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Replace the entire current world instead of spawning into the active scene
        #[arg(long, default_value_t = false)]
        replace: bool,
        /// Skip seeding an EnvironmentFieldComp from compiled biome chemistry seeds
        #[arg(long, default_value_t = false)]
        no_seed_chemistry: bool,
    },
    /// Inspect a PcgWorldComp entity (recipe hash, biome histogram, prop & climate summary)
    Inspect {
        /// Optional PcgWorldComp entity ID (auto-selects first PcgWorldComp if omitted)
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Print the 10 Whittaker biomes with temperature/moisture thresholds and chemistry seeds
    Biomes,
    /// Export the default LivingValley PcgWorldRecipe to a .ron (or .json) file
    ExportRecipe {
        #[arg(long)]
        out: PathBuf,
        /// Optional deterministic seed override
        #[arg(long)]
        seed: Option<u32>,
    },
}

#[derive(Subcommand)]
enum ChemAction {
    /// Inspect an EnvironmentFieldComp entity (grid dims, temp range, burn/char/wet/frost/charge counts)
    Inspect {
        /// Optional EnvironmentFieldComp entity ID (auto-selects first active field if omitted)
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Sample bilinearly interpolated chemistry state, updraft, wind & GAS status tags at world (x, z)
    Sample {
        #[arg(long, allow_hyphen_values = true)]
        x: f32,
        #[arg(long, allow_hyphen_values = true)]
        z: f32,
        /// Optional EnvironmentFieldComp entity ID
        #[arg(long)]
        entity: Option<u64>,
    },
    /// Inject an elemental impulse (`fire|water|oil|frost|electricity|wind|fuel|extinguish`) at world (x, z)
    Inject {
        /// Element: fire | water | oil | frost | electricity | wind | fuel | extinguish
        #[arg(long)]
        element: String,
        #[arg(long, allow_hyphen_values = true)]
        x: f32,
        #[arg(long, allow_hyphen_values = true)]
        z: f32,
        #[arg(long, default_value_t = 1.0)]
        radius: f32,
        #[arg(long, default_value_t = 1.0)]
        strength: f32,
        /// Optional EnvironmentFieldComp entity ID
        #[arg(long)]
        entity: Option<u64>,
        /// Persist mutation directly into Edit scene overrides instead of transient Play runtime
        #[arg(long, default_value_t = false)]
        edit_persistent: bool,
    },
    /// Advance the persistent cellular chemistry solver by N steps
    Step {
        #[arg(long, default_value_t = 1)]
        steps: u32,
        /// Fixed timestep in seconds (must be in (0, 1]; default 1/30 offline, 1/60 live)
        #[arg(long)]
        dt: Option<f32>,
        /// Persist stepped chemistry state into Edit scene overrides instead of transient Play runtime
        #[arg(long, default_value_t = false)]
        edit_persistent: bool,
    },
    /// Export an RGBA8 diagnostic chemistry heatmap PNG (heat/fire/water/frost/charge/char visualization)
    ExportHeatmap {
        #[arg(long, alias = "out-png")]
        out: PathBuf,
        /// Optional EnvironmentFieldComp entity ID
        #[arg(long)]
        entity: Option<u64>,
        /// Optional number of chemistry simulation steps to run before exporting
        #[arg(long, default_value_t = 0)]
        steps: u32,
        /// Optional timestep (seconds) used when `--steps > 0`
        #[arg(long)]
        dt: Option<f32>,
    },
}

#[derive(Subcommand)]
enum DestructAction {
    /// Inspect a DestructibleVoxelComp entity (dims, solid counts, integrity, brick count, anchor policy)
    Inspect {
        #[arg(long)]
        entity: u64,
    },
    /// Persistently carve a spherical cavity on a DestructibleVoxelComp entity at world (x, y, z)
    Carve {
        #[arg(long)]
        entity: u64,
        #[arg(long, allow_hyphen_values = true)]
        x: f32,
        #[arg(long, allow_hyphen_values = true)]
        y: f32,
        #[arg(long, allow_hyphen_values = true)]
        z: f32,
        #[arg(long, default_value_t = 0.6)]
        radius: f32,
        #[arg(long, default_value_t = 5.0)]
        power: f32,
    },
    /// Detonate an explosive blast at world (x, y, z) affecting one or all active destructible entities
    Blast {
        #[arg(long, allow_hyphen_values = true)]
        x: f32,
        #[arg(long, allow_hyphen_values = true)]
        y: f32,
        #[arg(long, allow_hyphen_values = true)]
        z: f32,
        #[arg(long, default_value_t = 1.2)]
        radius: f32,
        #[arg(long, default_value_t = 5.0)]
        power: f32,
        /// Optional target entity ID (blasts all active DestructibleVoxelComp entities in radius if omitted)
        #[arg(long)]
        entity: Option<u64>,
        /// Persist damage directly into Edit scene instead of transient Play runtime
        #[arg(long, default_value_t = false)]
        edit_persistent: bool,
    },
    /// Reset all voxel damage on a DestructibleVoxelComp entity back to its pristine recipe
    Reset {
        #[arg(long)]
        entity: u64,
    },
}

#[derive(Subcommand)]
enum TerrainAction {
    /// Inspect a TerrainComp entity (grid dims, chunks, biomes, splines, scatter rules, edits, active trails)
    Inspect { entity_id: u64 },
    /// Procedurally regenerate a TerrainComp heightfield with new parameters
    Generate {
        entity_id: u64,
        #[arg(long)]
        seed: Option<u32>,
        /// Grid dimensions as `WxH` (e.g. `64x64` or `80x80`)
        #[arg(long)]
        grid: Option<String>,
        #[arg(long)]
        cell: Option<f32>,
        #[arg(long)]
        amp: Option<f32>,
        #[arg(long)]
        freq: Option<f32>,
        #[arg(long)]
        terrace: Option<u32>,
        #[arg(long, allow_hyphen_values = true)]
        water: Option<f32>,
        #[arg(long)]
        no_water: bool,
        #[arg(long)]
        island: Option<f32>,
        #[arg(long)]
        erosion: Option<u32>,
    },
    /// Apply a terrain sculpt brush stroke (`raise|lower|smooth|flatten|terrace|crater`) in terrain-local XZ
    Sculpt {
        entity_id: u64,
        /// Operation: raise | lower | smooth | flatten | terrace | crater
        #[arg(long)]
        op: String,
        /// Center position `X,Z` in terrain-local XZ coordinates
        #[arg(long, allow_hyphen_values = true)]
        at: String,
        #[arg(long, default_value_t = 1.2)]
        radius: f32,
        #[arg(long, default_value_t = 0.45)]
        strength: f32,
        #[arg(long, allow_hyphen_values = true)]
        target_height: Option<f32>,
        #[arg(long, default_value_t = 0.35)]
        terrace_step: f32,
    },
    /// Paint biome ID or name onto terrain cells at local XZ
    Paint {
        entity_id: u64,
        /// Numeric biome ID (0..255) or case-insensitive biome name (e.g. Rock, Grass, Sand, Dirt, Snow, RiverBed)
        #[arg(long)]
        biome: String,
        /// Center position `X,Z` in terrain-local XZ coordinates
        #[arg(long, allow_hyphen_values = true)]
        at: String,
        #[arg(long, default_value_t = 1.2)]
        radius: f32,
        #[arg(long, default_value_t = 1.0)]
        strength: f32,
    },
    /// Carve/stamp a Catmull-Rom road, river (with Flow Map), or ridge spline onto a terrain
    StampSpline {
        entity_id: u64,
        /// Kind: road | river | ridge
        #[arg(long)]
        kind: String,
        /// Semicolon-separated control points `X1,Z1;X2,Z2;...`
        #[arg(long, allow_hyphen_values = true)]
        points: String,
        #[arg(long, default_value = "CliSpline")]
        name: String,
        #[arg(long, default_value_t = 1.1)]
        width: f32,
        #[arg(long, default_value_t = 0.7)]
        falloff: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.5)]
        depth: f32,
        #[arg(long)]
        biome: Option<u8>,
        #[arg(long, default_value_t = 1.8)]
        flow_speed: f32,
    },
    /// Re-run automatic slope/elevation biome classification across current sculpted heights
    Reclassify { entity_id: u64 },
    /// Inject a transient Play-mode interactive TerrainTrail contact (`print|press|ripple`)
    Trail {
        /// World XZ center `X,Z`
        #[arg(long, allow_hyphen_values = true)]
        at: String,
        /// Channel: print | press | ripple
        #[arg(long, default_value = "print")]
        channel: String,
        #[arg(long, default_value_t = 0.5)]
        radius: f32,
        #[arg(long, default_value_t = 1.0)]
        strength: f32,
    },
    /// Sample world-space height, normal, slope, biome, water depth & flow at world `X,Z`
    Query {
        /// Optional terrain entity ID (auto-selects containing/nearest active terrain if omitted)
        entity_id: Option<u64>,
        /// World XZ position `X,Z`
        #[arg(long, allow_hyphen_values = true)]
        at: String,
    },
    /// Export a normalized grayscale RGBA8 heightmap PNG
    ExportHeightmap {
        entity_id: u64,
        #[arg(long, alias = "out-png")]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum AnimAction {
    /// Inspect an entity's AnimPlayerComp & SkeletonComp (clips, states, params, bones, sockets, skinned)
    Inspect { entity_id: u64 },
    /// Play an animation clip or state machine state on an entity
    Play {
        entity_id: u64,
        clip_or_state: String,
        #[arg(long, default_value_t = 0.12)]
        crossfade: f32,
    },
    /// Set a state machine parameter (float, bool, int, or trigger) on an entity
    SetParam {
        entity_id: u64,
        name: String,
        #[arg(long, allow_hyphen_values = true)]
        float: Option<f32>,
        #[arg(long)]
        bool: Option<bool>,
        #[arg(long, allow_hyphen_values = true)]
        int: Option<i32>,
        #[arg(long)]
        trigger: bool,
    },
    /// Deterministically scrub an animation to timestamp `time`, inspect evaluated bone positions, and optionally render PNG
    Sample {
        entity_id: u64,
        #[arg(long)]
        clip: Option<String>,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
        #[arg(long)]
        out_png: Option<PathBuf>,
        #[arg(long, default_value_t = 640)]
        width: u32,
        #[arg(long, default_value_t = 480)]
        height: u32,
        #[arg(long, default_value_t = 2)]
        scale: u32,
    },
    /// Export an N-frame Sprite Sheet PNG grid + companion JSON frame atlas for an animation clip
    ExportSheet {
        entity_id: u64,
        #[arg(long)]
        clip: String,
        #[arg(long, default_value_t = 8)]
        frames: u32,
        #[arg(long)]
        out_png: PathBuf,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        cols: Option<u32>,
        #[arg(long, default_value_t = 256)]
        tile_width: u32,
        #[arg(long, default_value_t = 256)]
        tile_height: u32,
        #[arg(long, default_value_t = 2)]
        scale: u32,
        /// Optional stepped pixel-art FPS override (e.g. 12.0); omit to use entity's authored quantize_fps
        #[arg(long)]
        fps: Option<f32>,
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
    /// Syntax-check a `.luau` script file (or all project `.luau` scripts when omitted)
    Check { path: Option<PathBuf> },
    /// Run all `*_test.luau` unit tests or multi-frame headless playtest on `--scene` inside sandboxed Luau VM
    Test {
        /// Number of deterministic 60Hz ticks to simulate (default 1; e.g. 60 for 1s playtest)
        #[arg(long, default_value_t = 1)]
        frames: u32,
    },
    /// Invoke a function on a loaded Luau module in a live instance (`--attach auto`)
    Run {
        module: String,
        #[arg(long, default_value = "run")]
        func: String,
        #[arg(long)]
        args: Option<String>,
    },
    /// Generate `.splax/types/splax.d.luau` and `.luaurc` Luau type stubs for the project
    Types,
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
    /// Create a fresh empty SceneDoc v1 file (offline) or reset live scene (live)
    New {
        /// Output `.ron` / `.json` path (optional in live mode)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Scene display name
        #[arg(long, default_value = "Untitled Scene")]
        name: String,
    },
    /// Load a `.ron`/`.json` or `res://scenes/...` scene into a live instance or inspect offline
    Load { path: String },
    /// List available sample scene presets
    Presets,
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
    /// Offline bake SDF/CSG entities in a scene into `.spz`/`.splat`/`.ply` assets and emit a baked scene `.ron`
    /// (supply scene path or `res://` URI via global `--scene`)
    BakeSplats {
        /// Output directory for baked `.spz`/`.splat`/`.ply` files and baked scene
        #[arg(long, default_value = "assets/baked")]
        out_dir: PathBuf,
        /// Output splat format (`spz`, `splat`, `ply`, `compressed.ply`)
        #[arg(long, default_value = "spz")]
        format: String,
        /// Grouping strategy (`tag`, `entity`, `all`)
        #[arg(long, default_value = "tag")]
        group_by: String,
        /// Optional output baked scene `.ron` path (defaults to `<out_dir>/baked_scene.ron`)
        #[arg(long)]
        out_scene: Option<PathBuf>,
        /// Optional SDF baking voxel resolution override
        #[arg(long)]
        res: Option<f32>,
    },
    /// Offline build spatial HLOD `.spxg2` proxies + `manifest.hlod.ron` for static entities in a scene
    /// (supply scene path or `res://` URI via global `--scene`)
    BuildHlod {
        /// Output directory for baked HLOD `.spxg2` cells and `manifest.hlod.ron`
        #[arg(long, default_value = "assets/hlod")]
        out_dir: PathBuf,
        /// Base HLOD0 XZ cell size in meters
        #[arg(long, default_value_t = 64.0)]
        cell_size: f32,
        /// Base HLOD0 switch distance in meters
        #[arg(long, default_value_t = 120.0)]
        switch_distance: f32,
        /// Target maximum splats per HLOD0 proxy cell
        #[arg(long, default_value_t = 12288)]
        target_splats: u32,
        /// Number of HLOD tiers to generate (`1` = HLOD0 only, `2` = HLOD0 + HLOD1)
        #[arg(long, default_value_t = 2)]
        layers: u8,
        /// Minimum static entities required in a cell to build an HLOD proxy
        #[arg(long, default_value_t = 2)]
        min_entities: usize,
        /// Optional output scene `.ron` path updated with `hlod_manifest_uri`
        #[arg(long)]
        out_scene: Option<PathBuf>,
        /// Optional SDF baking voxel resolution override
        #[arg(long)]
        res: Option<f32>,
        /// Disable incremental content-hash cell reuse and rebuild all cells
        #[arg(long)]
        no_incremental: bool,
        /// Optional WebGPU InstantGS multi-view differentiable proxy refinement iterations (`0` disables)
        #[arg(long, default_value_t = 0)]
        refine_iters: u32,
    },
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
    /// Append a composable SDF domain modifier (`mirror|twist|bend|taper|onion|round|repeat|radial|noise`) to an SDF entity
    AddModifier {
        entity_id: u64,
        /// Modifier kind: mirror | twist | bend | taper | onion | round | repeat | radial | noise
        #[arg(long)]
        kind: String,
        /// Axis (`x|y|z`) for twist, bend, taper, or radial array
        #[arg(long, default_value = "y")]
        axis: String,
        /// Strength / curvature / taper factor
        #[arg(long, allow_hyphen_values = true, default_value_t = 1.0)]
        strength: f32,
        /// Shell thickness for `onion`
        #[arg(long, default_value_t = 0.05)]
        thickness: f32,
        /// Corner rounding radius (`round`) or radial offset (`radial`)
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.05)]
        radius: f32,
        /// Mirror offset `X,Y,Z`
        #[arg(long, allow_hyphen_values = true, default_value = "0,0,0")]
        offset: String,
        /// Mirror axes `X,Y,Z` booleans (e.g. `true,false,false` or `1,0,0`)
        #[arg(long, default_value = "true,false,false")]
        axes: String,
        /// Finite repeat spacing `X,Y,Z`
        #[arg(long, default_value = "1,1,1")]
        spacing: String,
        /// Repeat counts `CX,CY,CZ` or radial count `N`
        #[arg(long, default_value = "6")]
        count: String,
        /// Noise displacement amplitude
        #[arg(long, default_value_t = 0.04)]
        amplitude: f32,
        /// Noise displacement frequency
        #[arg(long, default_value_t = 4.0)]
        frequency: f32,
        /// Noise FBM octaves (1..=4)
        #[arg(long, default_value_t = 3)]
        octaves: u8,
        /// Noise seed
        #[arg(long, default_value_t = 42)]
        seed: u32,
    },
    /// Clear all SDF domain modifiers on a ProceduralSdfComp entity
    ClearModifiers { entity_id: u64 },
}

#[derive(Subcommand)]
enum AssetAction {
    /// Inspect splat count, file bytes, compression ratio, and bounds of any supported 3D / 3DGS file.
    Stats {
        path: PathBuf,
        #[arg(long)]
        res: Option<f32>,
        #[arg(long)]
        max_splats: Option<u32>,
    },
    /// Convert any supported 3D, scene (.ron/.json), or 3DGS file into another standard 3D or compressed 3DGS format.
    #[command(after_help = "Format guide:\n  spxg2          Native SPXG v2 (lossless 64B splats, explicit signed normals, PBR material table, skinning, chunked LOD — recommended for SplaX)\n  spxg / bin     Native SPXG v1 gzip bundle (lossless 64B splats, explicit signed normals, PBR material table)\n  spz            Niantic SPZ v2/v3 (compact 3DGS; drops PBR material table & skinning; SplaX canonicalizes shortest local +Z to +normal)\n  ply            Standard 3DGS PLY (writes explicit nx/ny/nz & SH; drops PBR material table)\n  compressed.ply PlayCanvas chunk-quantized PLY (compact 3DGS; drops PBR & explicit normals)\n  splat          antimatter15 32B/splat binary (drops PBR, SH & explicit normals)\n  glb / gltf     glTF 2.0 (controlled by --gltf-mode)\n  obj / stl / vox Standard polygon mesh or MagicaVoxel export")]
    Convert {
        /// Source 3D mesh (.glb/.gltf/.obj/.stl/.skp/.fbx), 3DGS (.spz/.ply/.compressed.ply/.splat/.spxg2/.spxg/.bin), .vox, or scene (.ron/.json).
        input: PathBuf,
        /// Destination output file path.
        #[arg(long)]
        out: PathBuf,
        /// Target output format (inferred from --out extension if omitted). [possible values: spxg2, spxg, bin, spz, ply, compressed.ply, splat, glb, gltf, obj, stl, vox]
        #[arg(long, value_name = "FORMAT")]
        format: Option<String>,
        /// Export mode when writing .glb/.gltf. [possible values: mesh, surface-nets, gaussian, gaussian-spz]
        #[arg(long, default_value = "mesh", value_name = "MODE")]
        gltf_mode: String,
        /// Target surface sampling spacing (meters) for triangle meshes & .vox voxels.
        #[arg(long)]
        res: Option<f32>,
        /// Maximum splat count cap when sampling triangle meshes (default: 50000).
        #[arg(long)]
        max_splats: Option<u32>,
        /// Niantic SPZ specification version when writing .spz. [possible values: 2, 3]
        #[arg(long, default_value_t = 3)]
        spz_version: u32,
        /// Disable 3D Morton Z-order spatial sorting before compression.
        #[arg(long)]
        no_morton: bool,
        /// Disable SplaX stylized HardDisc pixel footprint on sampled meshes (use SoftGaussian).
        #[arg(long)]
        no_stylize: bool,
        /// Voxel size (meters) when exporting to MagicaVoxel .vox.
        #[arg(long)]
        vox_voxel_size: Option<f32>,
        /// Maximum texture dimension (width/height, 64..4096) before downscaling on import (default: 1024).
        #[arg(long)]
        max_tex_dim: Option<u32>,
        /// Curvature & hard-crease adaptive sampling boost (0.0 = pure area-uniform, default: 1.0, max: 8.0).
        #[arg(long)]
        adaptive_detail: Option<f32>,
        /// Relative sampling weight per glTF material, INDEX=WEIGHT (0.01..256, repeatable).
        #[arg(long, value_parser = parse_material_weight)]
        material_weight: Vec<(usize, f32)>,
        /// Minimum relative footprint spacing for undersampled triangles (0..1).
        #[arg(long, default_value_t = 0.0)]
        coverage_floor: f32,
        /// Treat glTF BLEND surfaces as alpha cutouts at this threshold (0.01..0.99).
        #[arg(long)]
        blend_cutoff: Option<f32>,
        /// Disable emitting paired back-facing splats for glTF materials with doubleSided=true.
        #[arg(long)]
        no_double_sided: bool,
        /// Uniform scale multiplier applied after import (e.g. 0.01 for cm-authored meshes; default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        unit_scale: f32,
        /// Normalize asset so its largest AABB extent equals this target size (meters).
        #[arg(long)]
        normalize_extent: Option<f32>,
        /// Pivot recentering mode applied after import. [possible values: keep_origin, center, bottom_center]
        #[arg(long, default_value = "keep_origin", value_name = "PIVOT")]
        pivot_mode: String,
        /// Source up-axis conversion (z_up rotates -90 deg around X). [possible values: auto, y_up, z_up]
        #[arg(long, default_value = "auto", value_name = "AXIS")]
        up_axis: String,
        /// Disable anisotropic ellipse covariance fitting along triangle edges.
        #[arg(long)]
        no_anisotropic: bool,
        /// Unify connected-component triangle winding & orient outward before sampling (fixes dirty AI/CAD meshes).
        #[arg(long)]
        fix_winding: bool,
        /// Recompute area- and angle-weighted vertex normals from triangle geometry before sampling.
        #[arg(long)]
        recompute_normals: bool,
        /// Ignore material normalTexture perturbation during mesh sampling.
        #[arg(long)]
        ignore_normal_map: bool,
        /// Encode per-splat normals using 12+12-bit Octahedral encoding (<0.06 deg error, P0 PBR).
        #[arg(long)]
        oct12_normals: bool,
        /// P1: Bake GStex per-splat tangent-plane UV derivatives and PBR texture atlas layers into `.spxg2`.
        #[arg(long)]
        bake_gstex: bool,
        /// P1: GStex PBR texture array layer resolution (default: 512, range: 64..=1024).
        #[arg(long, default_value_t = 512)]
        gstex_dim: u32,
    },
    /// Batch-convert all supported 3D / 3DGS files in a directory into a target format (e.g. .spxg2 or .spz).
    BatchConvert {
        /// Source directory containing 3D / 3DGS files.
        input_dir: PathBuf,
        /// Destination output directory.
        #[arg(long)]
        out_dir: PathBuf,
        /// Target output format. [possible values: spxg2, spxg, bin, spz, ply, compressed.ply, splat, glb, gltf, obj, stl, vox]
        #[arg(long, default_value = "spxg2", value_name = "FORMAT")]
        format: String,
        /// Recursively traverse subdirectories of input_dir.
        #[arg(long)]
        recursive: bool,
        /// Target surface sampling spacing (meters) for triangle meshes & .vox voxels.
        #[arg(long)]
        res: Option<f32>,
        /// Maximum splat count cap when sampling triangle meshes.
        #[arg(long)]
        max_splats: Option<u32>,
        /// Disable SplaX stylized HardDisc pixel footprint on sampled meshes.
        #[arg(long)]
        no_stylize: bool,
        /// Disable emitting paired back-facing splats for glTF doubleSided materials.
        #[arg(long)]
        no_double_sided: bool,
        /// Uniform scale multiplier applied after import (default: 1.0).
        #[arg(long, default_value_t = 1.0)]
        unit_scale: f32,
        /// Normalize each asset so its largest AABB extent equals this size (meters).
        #[arg(long)]
        normalize_extent: Option<f32>,
        /// Pivot recentering mode. [possible values: keep_origin, center, bottom_center]
        #[arg(long, default_value = "keep_origin", value_name = "PIVOT")]
        pivot_mode: String,
        /// Source up-axis conversion. [possible values: auto, y_up, z_up]
        #[arg(long, default_value = "auto", value_name = "AXIS")]
        up_axis: String,
        /// Unify connected-component triangle winding & orient outward before sampling.
        #[arg(long)]
        fix_winding: bool,
        /// Recompute area- and angle-weighted vertex normals from triangle geometry before sampling.
        #[arg(long)]
        recompute_normals: bool,
        /// Ignore material normalTexture perturbation during mesh sampling.
        #[arg(long)]
        ignore_normal_map: bool,
        /// Encode per-splat normals using 12+12-bit Octahedral encoding (<0.06 deg error, P0 PBR).
        #[arg(long)]
        oct12_normals: bool,
        /// P1: Bake GStex per-splat tangent-plane UV derivatives and PBR texture atlas layers into `.spxg2`.
        #[arg(long)]
        bake_gstex: bool,
        /// P1: GStex PBR texture array layer resolution (default: 512, range: 64..=1024).
        #[arg(long, default_value_t = 512)]
        gstex_dim: u32,
    },
    /// Import an external 3D / 3DGS asset into a scene (offline --scene/--out or live --attach auto).
    Import {
        input: PathBuf,
        #[arg(long)]
        name: Option<String>,
        /// For MagicaVoxel `.vox` files: import directly into a `DestructibleVoxelComp` entity!
        #[arg(long)]
        as_destructible: bool,
        /// For `--as-destructible` `.vox` imports: link external `.vox` URI (`VoxelRecipe::AssetRef`) instead of embedding compressed inline voxels.
        #[arg(long)]
        link_vox: bool,
        /// For `--as-destructible` `.vox` imports: disable 255-color palette preservation and quantize to built-in 7 materials.
        #[arg(long)]
        no_preserve_palette: bool,
        #[arg(long)]
        res: Option<f32>,
        #[arg(long)]
        max_splats: Option<u32>,
        #[arg(long)]
        no_stylize: bool,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        x: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        y: f32,
        #[arg(long, allow_hyphen_values = true, default_value_t = 0.0)]
        z: f32,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
    },
    /// Export the active scene (or one entity/subtree via --entity) to .spxg2/.spxg/.bin/.spz/.compressed.ply/.ply/.splat/.glb/.gltf/.obj/.stl/.vox.
    Export {
        /// Destination output file path.
        #[arg(long)]
        out: PathBuf,
        /// Optional entity ID to export a single entity/subtree instead of the whole scene.
        #[arg(long)]
        entity: Option<u64>,
        /// Target output format (inferred from --out extension if omitted). [possible values: spxg2, spxg, bin, spz, ply, compressed.ply, splat, glb, gltf, obj, stl, vox]
        #[arg(long, value_name = "FORMAT")]
        format: Option<String>,
        /// Export mode when writing .glb/.gltf. [possible values: mesh, surface-nets, gaussian, gaussian-spz]
        #[arg(long, default_value = "mesh", value_name = "MODE")]
        gltf_mode: String,
        /// Niantic SPZ specification version when writing .spz. [possible values: 2, 3]
        #[arg(long, default_value_t = 3)]
        spz_version: u32,
        /// Disable 3D Morton Z-order spatial sorting before compression.
        #[arg(long)]
        no_morton: bool,
        /// Voxel size (meters) when exporting to MagicaVoxel .vox.
        #[arg(long)]
        vox_voxel_size: Option<f32>,
        /// Optional bake resolution override (meters) for procedural entities.
        #[arg(long)]
        res: Option<f32>,
    },
    /// Pack any 3DGS asset (.bin/.spz/.ply/.splat) into boundary-aware coarse-first `SPXG v2` LZ4 container.
    PackSpxgV2 {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 2)]
        max_levels: u8,
        #[arg(long)]
        bench_stream: bool,
    },
    /// Run a Luau script's `on_ready` headlessly over a DynamicSplatComp stub and export `.spz`/`.splat`/`.ply` directly
    BakeScript {
        /// Path to a `.luau` script file or project script module name
        #[arg(long)]
        script: String,
        /// Output `.spz`/`.splat`/`.ply`/`.compressed.ply` asset path
        #[arg(long)]
        out: PathBuf,
        /// DynamicSplat capacity allocated to the stub entity during baking
        #[arg(long, default_value_t = 65_536)]
        entity_capacity: u32,
    },
    /// Convert an RGB image + grayscale 8/16-bit depth map into an oriented 3D splat asset (.spxg2/.spz/.ply/.glb)
    ImportDepth {
        /// Path to the RGB color image (PNG/JPEG/WebP)
        #[arg(long)]
        rgb: PathBuf,
        /// Path to the grayscale 8-bit or 16-bit depth image (PNG/JPEG/WebP)
        #[arg(long)]
        depth: PathBuf,
        /// Output 3DGS / 3D file path
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 256)]
        max_dim: u32,
        #[arg(long, default_value_t = 0.25)]
        near_depth: f32,
        #[arg(long, default_value_t = 6.0)]
        far_depth: f32,
        #[arg(long, default_value_t = 55.0)]
        fov_y_deg: f32,
        #[arg(long)]
        invert_depth: bool,
        /// Optional pixel-aligned RGB normal map (PNG/JPEG/WebP, e.g. DSINE/Marigold/StableNormal)
        #[arg(long)]
        normal_map: Option<PathBuf>,
        /// Normal map space: `object` (default) or `tangent`
        #[arg(long, default_value = "object")]
        normal_space: String,
        /// Flip green channel on external normal map (DirectX -Y)
        #[arg(long)]
        normal_flip_y: bool,
        /// Optional semantic micro-motion mask (R=slot 0..15, G=weight 0..255, B=phase)
        #[arg(long)]
        semantic_mask: Option<PathBuf>,
    },
    /// Import an Aseprite JSON + PNG sprite sheet into extruded 3D splat flipbook frames
    ImportAseprite {
        /// Path to the Aseprite `.json` metadata file (Array or Hash format)
        #[arg(long)]
        json: PathBuf,
        /// Path to the Aseprite `.png` sprite sheet
        #[arg(long)]
        png: PathBuf,
        /// Output directory where per-frame `.spxg2` (or `--format`) files + manifest are written
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value = "spxg2")]
        format: String,
        #[arg(long, default_value_t = 0.05)]
        pixel_size: f32,
        #[arg(long, default_value_t = 0.14)]
        depth: f32,
    },
    /// Reconstruct a watertight Surface Nets mesh (`.glb`/`.obj`/`.stl`) from any `.ron`/`.json`/3DGS/3D input with optional weld, bevel, and plane-slice+cap
    ReconstructMesh {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 0.08)]
        res: f32,
        /// Weld duplicate vertices within epsilon (0 disables)
        #[arg(long, default_value_t = 0.0)]
        weld: f32,
        /// Bevel hard edges steeper than this dihedral angle in degrees (0 disables)
        #[arg(long, default_value_t = 0.0)]
        bevel_deg: f32,
        /// Bevel inset width in world units
        #[arg(long, default_value_t = 0.015)]
        bevel_width: f32,
        /// Optional horizontal plane slice Y (keeps y <= slice_y)
        #[arg(long, allow_hyphen_values = true)]
        slice_y: Option<f32>,
        /// Cap the cut cross-section when `--slice-y` is specified
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        cap: bool,
    },
    /// Reconstruct & optimize a 3D Gaussian Splatting asset (`.spxg2`/`.spz`/`.ply`/`.splat`) from multi-view calibrated images (`transforms.json`) via Pure-Rust WebGPU InstantGS
    Reconstruct {
        /// Directory containing `transforms.json` (or direct `transforms.json` file path) + multi-view PNG/JPEG/WebP images
        #[arg(long)]
        images: PathBuf,
        /// Destination output 3DGS file path (`.spxg2`, `.spz`, `.ply`, `.compressed.ply`, `.splat`)
        #[arg(long)]
        out: PathBuf,
        /// Optional initial 3DGS / point-cloud file (`.ply`, `.spz`, `.spxg2`, `.glb`); auto-initialized via 2D Structure-Tensor visual hull if omitted
        #[arg(long)]
        init: Option<PathBuf>,
        /// Optimization preset: `fast` (200 iters), `balanced` (500 iters), or `quality` (1000 iters)
        #[arg(long, default_value = "fast")]
        preset: String,
        /// Optional explicit iteration count override
        #[arg(long)]
        iters: Option<u32>,
        /// Optional maximum splat budget override
        #[arg(long)]
        max_splats: Option<usize>,
        /// Maximum training image dimension in pixels (`64..=1024`, default `256`)
        #[arg(long, default_value_t = 256)]
        max_dim: u32,
    },
}

#[derive(Subcommand)]
enum CameraAction {
    Get,
    Frame,
    Preset {
        #[arg(value_enum)]
        preset: CliCameraPreset,
    },
    /// Patch any `CameraPatch` fields via JSON (all 10 fields: target, yaw, pitch, distance, fov_y_deg, ortho_half_height, projection, pixel_snap, auto_turntable, turntable_speed)
    Set {
        /// JSON object matching `CameraPatch`
        #[arg(long, alias = "patch-json")]
        patch: String,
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
        /// Optional JSON object matching full `RenderSettingsPatch` (all 27 fields)
        #[arg(long, alias = "patch-json")]
        patch: Option<String>,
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
    Clay,
    DirectLighting,
    DirectDiffuse,
    DirectSpecular,
    ShadowCascades,
    LightComplexity,
    IndirectLighting,
    SkyIbl,
    SurfelVct,
    #[value(alias = "ssrc", alias = "ssgi")]
    WorldRc,
    Ssr,
    BentNormals,
    LightingOnly,
    DetailLighting,
    BaseColor,
    Roughness,
    Metallic,
    MaterialAo,
    Emissive,
    ShadingModel,
    PbrValidator,
    PreTonemapHdr,
    Bloom,
    FalseColorExposure,
    NanInfDetector,
    WaterDepth,
    WaterNormals,
    WaterRefraction,
    WaterReflection,
    ChemistryField,
    LodLevel,
    HlodClusters,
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
            CliPass::Clay => DebugView::Clay,
            CliPass::DirectLighting => DebugView::DirectLighting,
            CliPass::DirectDiffuse => DebugView::DirectDiffuse,
            CliPass::DirectSpecular => DebugView::DirectSpecular,
            CliPass::ShadowCascades => DebugView::ShadowCascades,
            CliPass::LightComplexity => DebugView::LightComplexity,
            CliPass::IndirectLighting => DebugView::IndirectLighting,
            CliPass::SkyIbl => DebugView::SkyIbl,
            CliPass::SurfelVct => DebugView::SurfelVct,
            CliPass::WorldRc => DebugView::WorldRc,
            CliPass::Ssr => DebugView::Ssr,
            CliPass::BentNormals => DebugView::BentNormals,
            CliPass::LightingOnly => DebugView::LightingOnly,
            CliPass::DetailLighting => DebugView::DetailLighting,
            CliPass::BaseColor => DebugView::BaseColor,
            CliPass::Roughness => DebugView::Roughness,
            CliPass::Metallic => DebugView::Metallic,
            CliPass::MaterialAo => DebugView::MaterialAo,
            CliPass::Emissive => DebugView::Emissive,
            CliPass::ShadingModel => DebugView::ShadingModel,
            CliPass::PbrValidator => DebugView::PbrValidator,
            CliPass::PreTonemapHdr => DebugView::PreTonemapHdr,
            CliPass::Bloom => DebugView::Bloom,
            CliPass::FalseColorExposure => DebugView::FalseColorExposure,
            CliPass::NanInfDetector => DebugView::NanInfDetector,
            CliPass::WaterDepth => DebugView::WaterDepth,
            CliPass::WaterNormals => DebugView::WaterNormals,
            CliPass::WaterRefraction => DebugView::WaterRefraction,
            CliPass::WaterReflection => DebugView::WaterReflection,
            CliPass::ChemistryField => DebugView::ChemistryField,
            CliPass::LodLevel => DebugView::LodLevel,
            CliPass::HlodClusters => DebugView::HlodClusters,
        }
    }
}

#[derive(Copy, Clone, ValueEnum)]
enum CliSheetPreset {
    Lighting,
    Material,
    Gi,
}

impl From<CliSheetPreset> for DebugSheetPreset {
    fn from(p: CliSheetPreset) -> Self {
        match p {
            CliSheetPreset::Lighting => DebugSheetPreset::Lighting,
            CliSheetPreset::Material => DebugSheetPreset::Material,
            CliSheetPreset::Gi => DebugSheetPreset::Gi,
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
        /// Optional render style preset: pixel | oil | impasto | watercolor | anime
        #[arg(long)]
        style_preset: Option<String>,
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
    /// Render a 3x3 labeled diagnostic Contact Sheet PNG (lighting | material | gi)
    DebugSheet {
        #[arg(long, default_value = "debug_sheet.png")]
        out: PathBuf,
        #[arg(long, value_enum, default_value_t = CliSheetPreset::Lighting)]
        sheet_preset: CliSheetPreset,
        #[arg(long, default_value_t = 420)]
        tile_width: u32,
        #[arg(long, default_value_t = 264)]
        tile_height: u32,
        #[arg(long, default_value_t = 2)]
        scale: u32,
        #[arg(long, default_value_t = 0.0)]
        time: f32,
        /// Optional render style preset: pixel | oil | impasto | watercolor | anime
        #[arg(long)]
        style_preset: Option<String>,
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
    /// Report RenderGraph pass culling and TransientResourcePool aliasing statistics
    Stats,
    /// Record live screen sessions or deterministic clips (GIF, APNG, PNG frames, or MP4/WebM via ffmpeg)
    Record {
        #[command(subcommand)]
        action: Box<RecordAction>,
    },
}

#[derive(Subcommand)]
enum RecordAction {
    /// Start asynchronous real-time screen recording on a live Studio/Player instance (`--attach auto`)
    Start {
        /// Output path: `.gif`/`.apng` (built-in), `.mp4`/`.webm`/`.mov`/`.mkv` (ffmpeg), or directory (PNG frames)
        #[arg(long, default_value = "recording.gif")]
        out: PathBuf,
        /// Explicit format override: frames | gif | apng | mp4 | webm | mov | mkv
        #[arg(long)]
        format: Option<String>,
        /// Target capture frame rate (FPS, 1..=120)
        #[arg(long, default_value_t = 20.0)]
        fps: f32,
        /// Optional pixel upscale factor (1..=8)
        #[arg(long)]
        scale: Option<u32>,
        /// Optional debug view pass override during capture
        #[arg(long, value_enum)]
        pass: Option<CliPass>,
        /// Safety cap on captured frames before auto-finalizing (0 = unlimited)
        #[arg(long, default_value_t = 1800)]
        max_frames: u32,
        /// Optional auto-stop duration limit in seconds
        #[arg(long)]
        max_duration: Option<f32>,
        /// Also retain individual PNG frames + `recording_manifest.json` alongside GIF/APNG/video
        #[arg(long, default_value_t = false)]
        keep_frames: bool,
        /// Optional multi-frame Contact Sheet PNG with N columns
        #[arg(long)]
        sheet_cols: Option<u32>,
        /// Optional explicit path to `ffmpeg` executable (overrides `SPLAX_FFMPEG` / `PATH`)
        #[arg(long)]
        ffmpeg: Option<PathBuf>,
    },
    /// Stop active live screen recording and finalize output (`--attach auto`)
    Stop,
    /// Query active live screen recording progress or last completed output (`--attach auto`)
    Status,
    /// Deterministically capture a fixed-length clip (works both offline headless and live `--attach auto`)
    Clip {
        /// Output path: `.gif`/`.apng` (built-in), `.mp4`/`.webm`/`.mov`/`.mkv` (ffmpeg), or directory (PNG frames)
        #[arg(long, default_value = "clip.gif")]
        out: PathBuf,
        /// Explicit format override: frames | gif | apng | mp4 | webm | mov | mkv
        #[arg(long)]
        format: Option<String>,
        /// Capture frame rate (FPS, 1..=120)
        #[arg(long, default_value_t = 20.0)]
        fps: f32,
        /// Exact number of frames to capture (overrides `--duration` when provided)
        #[arg(long)]
        frames: Option<u32>,
        /// Clip duration in seconds (default 2.0s when `--frames` is omitted)
        #[arg(long)]
        duration: Option<f32>,
        /// Output/virtual viewport width (offline default: 640; live default: current viewport)
        #[arg(long)]
        width: Option<u32>,
        /// Output/virtual viewport height (offline default: 360; live default: current viewport)
        #[arg(long)]
        height: Option<u32>,
        /// Pixel upscale factor (1..=8; offline default: 2)
        #[arg(long)]
        scale: Option<u32>,
        /// Optional debug view pass to record
        #[arg(long, value_enum)]
        pass: Option<CliPass>,
        /// Enter Play mode automatically during capture (steps scripts/animation/physics/VFX/sequencer)
        #[arg(long, default_value_t = false)]
        play: bool,
        /// Warmup frames before frame 1 for GI / exposure convergence
        #[arg(long, default_value_t = 2)]
        warmup: u32,
        /// Optional smooth camera yaw orbit in degrees across the clip (e.g. 360 for a turntable clip)
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        orbit_deg: f32,
        /// Also retain individual PNG frames + `recording_manifest.json` alongside GIF/APNG/video
        #[arg(long, default_value_t = false)]
        keep_frames: bool,
        /// Optional multi-frame Contact Sheet PNG with N columns
        #[arg(long)]
        sheet_cols: Option<u32>,
        /// Optional synchronized offline-mixed stereo WAV audio sidecar (also auto-muxed into ffmpeg video)
        #[arg(long)]
        audio_wav: Option<PathBuf>,
        /// Optional palette name (offline mode)
        #[arg(long)]
        palette: Option<String>,
        /// Optional render style preset: pixel | oil | impasto | watercolor | anime (offline mode)
        #[arg(long)]
        style_preset: Option<String>,
        /// Optional explicit path to `ffmpeg` executable (overrides `SPLAX_FFMPEG` / `PATH`)
        #[arg(long)]
        ffmpeg: Option<PathBuf>,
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

pub(crate) struct CliVfsByteSource(pub std::sync::Arc<dyn engine_vfs::Vfs>);

impl engine_assets::asset_server::AssetByteSource for CliVfsByteSource {
    fn read_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        self.0.read_res_bytes(uri)
    }

    fn exists(&self, uri: &str) -> bool {
        self.0.exists_res(uri)
    }
}

thread_local! {
    static ACTIVE_CLI_PROJECT: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

struct ActiveCliProjectGuard {
    prev: Option<PathBuf>,
}

impl ActiveCliProjectGuard {
    fn push(project: Option<&Path>) -> Self {
        let prev = ACTIVE_CLI_PROJECT.with(|cell| cell.replace(project.map(|p| p.to_path_buf())));
        Self { prev }
    }
}

impl Drop for ActiveCliProjectGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_CLI_PROJECT.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Resolve the active `ProjectContext` for offline CLI commands:
/// 1. Explicit `--project <dir>` (returns validation error if invalid);
/// 2. Upward `splax.project.ron` discovery from `--scene <path>` (or CWD when `--scene res://...`);
/// 3. `None` for standalone scenes outside any project.
pub(crate) fn resolve_offline_project_context(
    project: Option<&Path>,
    scene: Option<&Path>,
) -> Result<Option<engine_vfs::ProjectContext>, CliErr> {
    if let Some(proj) = project {
        let ctx = engine_vfs::ProjectContext::discover(Some(proj)).map_err(CliErr::validation)?;
        return Ok(Some(ctx));
    }
    if let Some(sc) = scene {
        let sc_str = sc.to_string_lossy();
        if sc_str.starts_with("res://") || sc_str.starts_with("RES://") {
            let ctx = engine_vfs::ProjectContext::discover(None).map_err(CliErr::validation)?;
            return Ok(Some(ctx));
        }
        if let Some(root) = engine_vfs::find_ancestor_project_root(sc) {
            if let Ok(ctx) = engine_vfs::ProjectContext::discover(Some(&root)) {
                return Ok(Some(ctx));
            }
        }
    }
    Ok(None)
}

/// Bind a discovered `ProjectContext`'s `res://` VFS root and byte source onto `AssetServer`.
pub(crate) fn mount_vfs_on_assets(assets: &mut AssetServer, ctx: &engine_vfs::ProjectContext) {
    assets.set_base_dir(ctx.vfs.project_root().map(|p| p.to_path_buf()));
    assets.set_byte_source(Some(std::sync::Arc::new(CliVfsByteSource(
        std::sync::Arc::clone(&ctx.vfs),
    ))));
}

pub(crate) fn load_offline_state_with_project(
    project: Option<&Path>,
    scene: Option<&Path>,
    preset: Option<&str>,
) -> Result<EngineState, CliErr> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let proj_ctx = resolve_offline_project_context(project, scene)?;

    if let Some(p) = scene {
        let p_str = p.to_string_lossy();
        if p_str.starts_with("res://") || p_str.starts_with("RES://") {
            let ctx = proj_ctx.as_ref().ok_or_else(|| {
                CliErr::validation(format!(
                    "Cannot resolve VFS scene URI '{p_str}' without --project or splax.project.ron"
                ))
            })?;
            let doc = SceneDoc::load_from_vfs(ctx.vfs.as_ref(), p_str.trim())
                .map_err(CliErr::validation)?;
            let mut st = EngineState::from_world(doc.to_world());
            mount_vfs_on_assets(&mut st.assets, ctx);
            if let Some(rs) = doc.render_settings {
                st.settings = rs;
            }
            if let Some(cam) = doc.editor_camera {
                st.camera = cam;
            }
            return Ok(st);
        }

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
            let mut st = EngineState::from_world(doc.to_world());
            if let Some(ref ctx) = proj_ctx {
                mount_vfs_on_assets(&mut st.assets, ctx);
            }
            if let Some(rs) = doc.render_settings {
                st.settings = rs;
            }
            if let Some(cam) = doc.editor_camera {
                st.camera = cam;
            }
            return Ok(st);
        }
        let mut assets = AssetServer::new();
        if let Some(ref ctx) = proj_ctx {
            mount_vfs_on_assets(&mut assets, ctx);
        }
        let world = world_from_external_splat_file(p, &mut assets).map_err(CliErr::internal)?;
        return Ok(EngineState::from_world_and_assets(world, assets));
    }

    if let Some(name) = preset {
        let w = builtin_world_by_name(name)
            .ok_or_else(|| CliErr::not_found(format!("Unknown preset '{name}'")))?;
        let mut st = EngineState::from_world(w);
        if let Some(ref ctx) = proj_ctx {
            mount_vfs_on_assets(&mut st.assets, ctx);
        }
        return Ok(st);
    }

    let mut st = EngineState::new_default();
    if let Some(ref ctx) = proj_ctx {
        mount_vfs_on_assets(&mut st.assets, ctx);
    }
    Ok(st)
}

pub(crate) fn load_offline_state(
    scene: Option<&Path>,
    preset: Option<&str>,
) -> Result<EngineState, CliErr> {
    let active_proj = ACTIVE_CLI_PROJECT.with(|cell| cell.borrow().clone());
    load_offline_state_with_project(active_proj.as_deref(), scene, preset)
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
    let doc = SceneDoc::from_world_with_settings(
        &state.world,
        Some(state.settings.clone()),
        Some(state.camera.clone()),
    );
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "json" => doc.save_json(path).map_err(CliErr::internal)?,
        "ron" => doc.save_ron(path).map_err(CliErr::internal)?,
        _ => {
            return Err(CliErr::validation(format!(
                "Refusing to overwrite non-scene file '{}' with SceneDoc (expected .ron or .json; pass --out scene.ron or use `splax asset export`)",
                path.display()
            )));
        }
    }
    Ok(Some(path.display().to_string()))
}

fn build_style_patch(
    json: Option<&str>,
    pixel_scale: Option<u32>,
    splat_scale: Option<f32>,
    dither: Option<&str>,
    dither_strength: Option<f32>,
    outline: Option<bool>,
) -> Result<RenderSettingsPatch, CliErr> {
    let mut patch: RenderSettingsPatch = if let Some(raw) = json {
        serde_json::from_str(raw)
            .map_err(|e| CliErr::validation(format!("Invalid RenderSettingsPatch JSON: {e}")))?
    } else {
        RenderSettingsPatch::default()
    };
    if let Some(ps) = pixel_scale {
        patch.pixel_scale = Some(ps);
    }
    if let Some(ss) = splat_scale {
        patch.splat_scale = Some(ss);
    }
    if let Some(d) = dither {
        patch.dither_mode = Some(parse_dither(d).ok_or_else(|| {
            CliErr::validation(format!("Unknown dither mode '{d}'"))
        })?);
    }
    if let Some(ds) = dither_strength {
        patch.dither_strength = Some(ds);
    }
    if let Some(o) = outline {
        patch.outline_enabled = Some(o);
    }
    Ok(patch)
}

fn main() {
    // Windows default 1 MB main-thread stack can overflow in unoptimized debug builds
    // when clap builds 40+ nested subcommand trees; run on an 8 MB stack thread.
    let code = std::thread::Builder::new()
        .name("splax-main".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(run_cli)
        .expect("Failed to spawn splax-main thread")
        .join()
        .unwrap_or(exit_code::INTERNAL);
    std::process::exit(code);
}

fn run_cli() -> i32 {
    let _ = engine_debug::init_global_logger(
        engine_debug::LogLevel::Warn,
        true,
        engine_debug::LogLevel::Warn,
    );
    engine_scene::plugins::ensure_builtin_components_registered();
    let t0 = Instant::now();
    let raw_wants_json = std::env::args().any(|a| a == "--json");
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            use clap::error::ErrorKind;
            if matches!(e.kind(), ErrorKind::DisplayHelp | ErrorKind::DisplayVersion) {
                let _ = e.print();
                return exit_code::OK;
            }
            if raw_wants_json {
                let env: CliEnvelope<serde_json::Value> = CliEnvelope {
                    ok: false,
                    mode: "parse".to_string(),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    data: None,
                    error: Some(CliErrorBody {
                        code: "cli_parse_error",
                        message: e.to_string(),
                    }),
                };
                println!("{}", serde_json::to_string_pretty(&env).unwrap());
                return exit_code::VALIDATION;
            }
            let _ = e.print();
            return exit_code::VALIDATION;
        }
    };

    if let Commands::Mcp {
        action: agent_cmds::McpAction::Serve,
    } = &cli.command
    {
        let ctx = mcp_server::McpServerContext::new(
            cli.attach.clone(),
            cli.token.clone(),
            cli.scene.clone(),
            cli.preset.clone(),
            cli.project.clone(),
            cli.timeout_ms,
        );
        return match mcp_server::run_mcp_stdio_server(ctx) {
            Ok(()) => exit_code::OK,
            Err(e) => {
                eprintln!("[{}] {}", e.tag, e.message);
                e.code
            }
        };
    }

    let (mode_label, res) = if let Some(ref target) = cli.attach {
        match RpcClient::resolve(
            target,
            cli.token.as_deref(),
            cli.project.as_deref(),
            cli.timeout_ms,
        ) {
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
            exit_code::OK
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
            err.code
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
        } => {
            if target.eq_ignore_ascii_case("openrpc") {
                rpc.call("rpc.openrpc", serde_json::Value::Null)
                    .map_err(CliErr::from_rpc)
            } else {
                // Validate target locally so unknown schema targets return Exit Code 2 consistently
                try_dump_schema(target).map_err(CliErr::validation)?;
                query(EngineQuery::SchemaDump {
                    target: target.clone(),
                })
            }
        }
        Commands::Rpc {
            action: RpcAction::Discover,
        } => rpc
            .call("rpc.openrpc", serde_json::Value::Null)
            .map_err(CliErr::from_rpc),
        Commands::Log { action } => debug_cmds::run_log_live(&rpc, action, cli.scene.as_deref()),
        Commands::Debug { action } => debug_cmds::run_debug_live(&rpc, action),
        Commands::Spline { action } => spline_cmds::run_spline_live(&rpc, action),
        Commands::Vfx { action } => vfx_cmds::run_vfx_live(&rpc, action),
        Commands::Wind { action } => wind_cmds::run_wind_live(&rpc, action),
        Commands::Layout { action } => {
            agent_cmds::run_layout_live(&rpc, action, cli.project.as_deref())
        }
        Commands::Verify(args) => agent_cmds::run_verify_live(&rpc, args, cli.project.as_deref()),
        Commands::Inspect { action } => agent_cmds::run_inspect_live(&rpc, action),
        Commands::Pipeline { action } => agent_cmds::run_pipeline(
            action,
            cli.scene.as_deref(),
            cli.preset.as_deref(),
            cli.project.as_deref(),
        ),
        Commands::Mcp { .. } => unreachable!("handled before CLI envelope dispatch"),
        Commands::Ptc { action } => agent_cmds::run_ptc_live(&rpc, action),
        Commands::Workflow { action } => agent_cmds::run_workflow_live(&rpc, action),
        Commands::Harness { action } => {
            agent_cmds::run_harness_open(action, cli.project.as_deref())
        }
        Commands::Lighting { action } => agent_cmds::run_lighting_live(&rpc, action),
        Commands::Color { action } => agent_cmds::run_color_live(&rpc, action),
        Commands::Contact { action } => vfx_cmds::run_contact_live(&rpc, action),
        Commands::Cam { action } => cinematics_cmds::run_cam_live(&rpc, action),
        Commands::Seq { action } => cinematics_cmds::run_seq_live(&rpc, action),
        Commands::Scene { action } => match action {
            SceneAction::Inspect => query(EngineQuery::SceneInspect),
            SceneAction::Validate => {
                let res = rpc
                    .call("engine.scene_validate", serde_json::json!({ "_source": "cli" }))
                    .map_err(CliErr::from_rpc)?;
                if res.get("valid").and_then(|v| v.as_bool()) == Some(false) {
                    return Err(CliErr::assertion_with_data(
                        "Scene validation failed (SceneIntegrity / ResourceBudget errors)",
                        res,
                    ));
                }
                Ok(res)
            }
            SceneAction::New { name, .. } => rpc
                .call("engine.scene_new", serde_json::json!({ "name": name }))
                .map_err(CliErr::from_rpc),
            SceneAction::Load { path } => {
                let resolved = if path.starts_with("res://") {
                    path.clone()
                } else {
                    resolve_cli_abs_path(Path::new(path))?
                        .display()
                        .to_string()
                };
                rpc.call("engine.scene_load", serde_json::json!({ "path": resolved }))
                    .map_err(CliErr::from_rpc)
            }
            SceneAction::Presets => Ok(serde_json::json!({
                "presets": engine_samples::BUILTIN_PRESETS,
            })),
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
            SceneAction::Save { path } => {
                let abs = resolve_cli_abs_path(path)?;
                rpc.call(
                    "engine.scene_save",
                    serde_json::json!({ "path": abs.display().to_string() }),
                )
                .map_err(CliErr::from_rpc)
            }
            SceneAction::BakeSplats { .. } | SceneAction::BuildHlod { .. } => dispatch_offline(cli),
        },
        Commands::Sdf { action } => match action {
            SdfAction::Eval { x, y, z } => query(EngineQuery::SdfEval { pos: [*x, *y, *z] }),
            SdfAction::Rebake { res } => exec(EngineCommand::RebakeSdf { resolution: *res }),
            SdfAction::Bake { .. } => Err(CliErr::validation("sdf bake runs in Offline mode")),
            SdfAction::AddModifier {
                entity_id,
                kind,
                axis,
                strength,
                thickness,
                radius,
                offset,
                axes,
                spacing,
                count,
                amplitude,
                frequency,
                octaves,
                seed,
            } => {
                let modifier = build_cli_sdf_modifier(
                    kind, axis, *strength, *thickness, *radius, offset, axes, spacing, count,
                    *amplitude, *frequency, *octaves, *seed,
                )?;
                let cur = query(EngineQuery::EntityGet {
                    id: EntityId(*entity_id),
                })?;
                let mut sdf: ProceduralSdfComp = serde_json::from_value(
                    cur.get("sdf")
                        .cloned()
                        .filter(|v| !v.is_null())
                        .ok_or_else(|| {
                            CliErr::not_found(format!(
                                "Entity {entity_id} has no ProceduralSdfComp"
                            ))
                        })?,
                )
                .map_err(|e| CliErr::internal(format!("Failed decoding ProceduralSdfComp: {e}")))?;
                if sdf.modifiers.len() >= engine_splat::sdf::MAX_SDF_MODIFIERS {
                    return Err(CliErr::validation(format!(
                        "Entity {entity_id} already has the maximum {} SDF modifiers",
                        engine_splat::sdf::MAX_SDF_MODIFIERS
                    )));
                }
                sdf.modifiers.push(modifier);
                exec(EngineCommand::PatchEntity {
                    id: EntityId(*entity_id),
                    patch: EntityPatch::default().with_set("sdf", &sdf),
                })
            }
            SdfAction::ClearModifiers { entity_id } => {
                let cur = query(EngineQuery::EntityGet {
                    id: EntityId(*entity_id),
                })?;
                let mut sdf: ProceduralSdfComp = serde_json::from_value(
                    cur.get("sdf")
                        .cloned()
                        .filter(|v| !v.is_null())
                        .ok_or_else(|| {
                            CliErr::not_found(format!(
                                "Entity {entity_id} has no ProceduralSdfComp"
                            ))
                        })?,
                )
                .map_err(|e| CliErr::internal(format!("Failed decoding ProceduralSdfComp: {e}")))?;
                sdf.modifiers.clear();
                exec(EngineCommand::PatchEntity {
                    id: EntityId(*entity_id),
                    patch: EntityPatch::default().with_set("sdf", &sdf),
                })
            }
        },
        Commands::Camera { action } => match action {
            CameraAction::Get => query(EngineQuery::CameraGet),
            CameraAction::Frame => exec(EngineCommand::FrameCamera),
            CameraAction::Preset { preset } => exec(EngineCommand::SetCameraPreset {
                preset: (*preset).into(),
            }),
            CameraAction::Set { patch } => {
                let patch: CameraPatch = serde_json::from_str(patch)
                    .map_err(|e| CliErr::validation(format!("Invalid CameraPatch JSON: {e}")))?;
                rpc.call("engine.camera_set", serde_json::to_value(&patch).unwrap())
                    .map_err(CliErr::from_rpc)
            }
        },
        Commands::Style { action } => match action {
            StyleAction::Get => query(EngineQuery::StyleGet),
            StyleAction::PaletteList => query(EngineQuery::PaletteList),
            StyleAction::PaletteSelect { name } => {
                exec(EngineCommand::SelectPalette { name: name.clone() })
            }
            StyleAction::Set {
                patch,
                pixel_scale,
                splat_scale,
                dither,
                dither_strength,
                outline,
            } => {
                let patch = build_style_patch(
                    patch.as_deref(),
                    *pixel_scale,
                    *splat_scale,
                    dither.as_deref(),
                    *dither_strength,
                    *outline,
                )?;
                rpc.call("engine.style_set", serde_json::to_value(&patch).unwrap())
                    .map_err(CliErr::from_rpc)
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
                    let abs_out = resolve_cli_abs_path(out)?;
                    let pass_dv: DebugView = (*pass).into();
                    Some(
                        rpc.call(
                            "engine.render_shot",
                            serde_json::json!({ "out": abs_out.display().to_string(), "scale": scale, "pass": pass_dv }),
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
                let abs_out = resolve_cli_abs_path(out)?;
                let pass_dv: DebugView = (*pass).into();
                rpc.call(
                    "engine.render_shot",
                    serde_json::json!({ "out": abs_out.display().to_string(), "scale": scale, "pass": pass_dv }),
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
            } => {
                let abs_out = resolve_cli_abs_path(out)?;
                rpc.call(
                    "engine.render_turn",
                    serde_json::json!({
                        "out": abs_out.display().to_string(),
                        "angles": angles,
                        "cols": cols,
                        "tile_width": tile_width,
                        "tile_height": tile_height,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            RenderAction::Passes {
                out_dir,
                width,
                height,
                ..
            } => {
                let abs_dir = resolve_cli_abs_path(out_dir)?;
                rpc.call(
                    "engine.render_passes",
                    serde_json::json!({
                        "out_dir": abs_dir.display().to_string(),
                        "width": width,
                        "height": height,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            RenderAction::Stats => rpc
                .call("engine.render_stats", serde_json::Value::Null)
                .map_err(CliErr::from_rpc),
            RenderAction::DebugSheet { .. } => dispatch_offline(cli),
            RenderAction::Diff { .. } => dispatch_offline(cli),
            RenderAction::Record { action } => match action.as_ref() {
                RecordAction::Start {
                    out,
                    format,
                    fps,
                    scale,
                    pass,
                    max_frames,
                    max_duration,
                    keep_frames,
                    sheet_cols,
                    ffmpeg,
                } => {
                    let abs_out = resolve_cli_abs_path(out)?;
                    let parsed_fmt = parse_optional_recording_format(format.as_deref())?;
                    let pass_dv: Option<DebugView> = pass.map(Into::into);
                    let abs_ffmpeg = ffmpeg
                        .as_deref()
                        .map(resolve_cli_abs_path)
                        .transpose()?;
                    let req = engine_runtime::recorder::LiveRecordStartOptions {
                        out: abs_out,
                        format: parsed_fmt,
                        fps: *fps,
                        scale: *scale,
                        pass: pass_dv,
                        max_frames: *max_frames,
                        max_duration: *max_duration,
                        keep_frames: *keep_frames,
                        sheet_cols: *sheet_cols,
                        ffmpeg_bin: abs_ffmpeg,
                    };
                    rpc.call(
                        "engine.render_record_start",
                        serde_json::to_value(req).unwrap(),
                    )
                    .map_err(CliErr::from_rpc)
                }
                RecordAction::Stop => rpc
                    .call("engine.render_record_stop", serde_json::Value::Null)
                    .map_err(CliErr::from_rpc),
                RecordAction::Status => rpc
                    .call("engine.render_record_status", serde_json::Value::Null)
                    .map_err(CliErr::from_rpc),
                RecordAction::Clip {
                    out,
                    format,
                    fps,
                    frames,
                    duration,
                    width,
                    height,
                    scale,
                    pass,
                    play,
                    warmup,
                    orbit_deg,
                    keep_frames,
                    sheet_cols,
                    audio_wav,
                    ffmpeg,
                    ..
                } => {
                    let abs_out = resolve_cli_abs_path(out)?;
                    let parsed_fmt = parse_optional_recording_format(format.as_deref())?;
                    let pass_dv: Option<DebugView> = pass.map(Into::into);
                    let abs_wav = audio_wav
                        .as_deref()
                        .map(resolve_cli_abs_path)
                        .transpose()?;
                    let abs_ffmpeg = ffmpeg
                        .as_deref()
                        .map(resolve_cli_abs_path)
                        .transpose()?;
                    let req = engine_runtime::recorder::ClipRecordOptions {
                        out: abs_out,
                        format: parsed_fmt,
                        fps: *fps,
                        frames: *frames,
                        duration: *duration,
                        width: *width,
                        height: *height,
                        scale: *scale,
                        pass: pass_dv,
                        play: *play,
                        warmup: *warmup,
                        orbit_deg: *orbit_deg,
                        keep_frames: *keep_frames,
                        sheet_cols: *sheet_cols,
                        audio_wav: abs_wav,
                        ffmpeg_bin: abs_ffmpeg,
                    };
                    rpc.call(
                        "engine.render_record_clip",
                        serde_json::to_value(req).unwrap(),
                    )
                    .map_err(CliErr::from_rpc)
                }
            },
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
            ScriptAction::Check { path } => {
                if let Some(p) = path {
                    let abs = resolve_cli_abs_path(p)?;
                    rpc.call(
                        "engine.script_check",
                        serde_json::json!({ "path": abs.display().to_string() }),
                    )
                    .map_err(CliErr::from_rpc)
                } else {
                    rpc.call("engine.script_check", serde_json::json!({}))
                        .map_err(CliErr::from_rpc)
                }
            }
            ScriptAction::Test { .. } | ScriptAction::Types => dispatch_offline(cli),
            ScriptAction::Run { module, func, args } => {
                let parsed_args = parse_optional_json_payload(args.as_deref())?;
                rpc.call(
                    "engine.script_run",
                    serde_json::json!({
                        "module": module,
                        "func": func,
                        "args": parsed_args,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            ScriptAction::Reload { module } => rpc
                .call("engine.script_reload", serde_json::json!({ "module": module }))
                .map_err(CliErr::from_rpc),
            ScriptAction::Logs { limit } => rpc
                .call("engine.script_logs", serde_json::json!({ "limit": limit }))
                .map_err(CliErr::from_rpc),
        },
        Commands::Anim { action } => match action {
            AnimAction::Inspect { entity_id } => query(EngineQuery::AnimInspect {
                entity: EntityId(*entity_id),
            }),
            AnimAction::Play {
                entity_id,
                clip_or_state,
                crossfade,
            } => {
                if !crossfade.is_finite() || *crossfade < 0.0 {
                    return Err(CliErr::validation(format!(
                        "--crossfade must be finite and >= 0 (got {crossfade})"
                    )));
                }
                exec(EngineCommand::AnimPlay {
                    entity: EntityId(*entity_id),
                    clip_or_state: clip_or_state.clone(),
                    crossfade: *crossfade,
                })
            }
            AnimAction::SetParam {
                entity_id,
                name,
                float,
                bool: bool_v,
                int,
                trigger,
            } => {
                let value = parse_cli_anim_param(*float, *bool_v, *int, *trigger)?;
                exec(EngineCommand::AnimSetParam {
                    entity: EntityId(*entity_id),
                    param: name.clone(),
                    value,
                })
            }
            AnimAction::Sample {
                entity_id,
                clip,
                time,
                out_png,
                scale,
                ..
            } => {
                if !time.is_finite() || *time < 0.0 {
                    return Err(CliErr::validation(format!(
                        "--time must be finite and >= 0 (got {time})"
                    )));
                }
                let receipt = exec(EngineCommand::AnimScrub {
                    entity: EntityId(*entity_id),
                    clip_or_state: clip.clone(),
                    time: *time,
                })?;
                if let Some(out) = out_png {
                    let abs_out = resolve_cli_abs_path(out)?;
                    let shot = rpc
                        .call(
                            "engine.render_shot",
                            serde_json::json!({
                                "out": abs_out.display().to_string(),
                                "scale": scale,
                            }),
                        )
                        .map_err(CliErr::from_rpc)?;
                    Ok(serde_json::json!({
                        "scrub": receipt,
                        "render": shot,
                    }))
                } else {
                    Ok(receipt)
                }
            }
            AnimAction::ExportSheet { .. } => Err(CliErr::validation(
                "splax anim export-sheet runs in offline headless GPU mode; pass --scene or --preset without --attach",
            )),
        },
        Commands::Terrain { action } => match action {
            TerrainAction::Inspect { entity_id } => query(EngineQuery::TerrainInspect {
                entity: EntityId(*entity_id),
            }),
            TerrainAction::Generate {
                entity_id,
                seed,
                grid,
                cell,
                amp,
                freq,
                terrace,
                water,
                no_water,
                island,
                erosion,
            } => {
                // Fetch current entity config (propagating EntityGet errors cleanly instead of silent fallback)
                let ent_val = query(EngineQuery::EntityGet {
                    id: EntityId(*entity_id),
                })?;
                let mut cfg = ent_val
                    .get("terrain")
                    .and_then(|t_val| serde_json::from_value::<TerrainComp>(t_val.clone()).ok())
                    .map(|tc| tc.config)
                    .ok_or_else(|| {
                        CliErr::not_found(format!("Entity {entity_id} has no TerrainComp"))
                    })?;
                apply_cli_terrain_gen_overrides(
                    &mut cfg,
                    *seed,
                    grid.as_deref(),
                    *cell,
                    *amp,
                    *freq,
                    *terrace,
                    *water,
                    *no_water,
                    *island,
                    *erosion,
                )?;
                exec(EngineCommand::TerrainGenerate {
                    entity: EntityId(*entity_id),
                    config: cfg,
                })
            }
            TerrainAction::Sculpt {
                entity_id,
                op,
                at,
                radius,
                strength,
                target_height,
                terrace_step,
            } => {
                let kind = parse_cli_terrain_brush_kind(op)?;
                let center_xz = parse_xz_pair(at)?;
                validate_cli_sculpt_params(*radius, *strength, *target_height, *terrace_step)?;
                exec(EngineCommand::TerrainBrushStroke {
                    entity: EntityId(*entity_id),
                    op: TerrainBrushOp {
                        kind,
                        center_xz,
                        radius: *radius,
                        strength: *strength,
                        target_height: *target_height,
                        biome_id: 1,
                        flow_vec: [0.0, 0.0],
                        terrace_step: *terrace_step,
                    },
                })
            }
            TerrainAction::Paint {
                entity_id,
                biome,
                at,
                radius,
                strength,
            } => {
                let center_xz = parse_xz_pair(at)?;
                validate_cli_positive_pair(*radius, *strength, "--radius", "--strength")?;
                let biome_names = query(EngineQuery::TerrainInspect {
                    entity: EntityId(*entity_id),
                })
                .ok()
                .and_then(|v| {
                    v.get("biome_names").and_then(|a| a.as_array()).map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect::<Vec<_>>()
                    })
                })
                .unwrap_or_default();
                let biome_id = resolve_cli_biome_id(biome, &biome_names)?;
                exec(EngineCommand::TerrainBrushStroke {
                    entity: EntityId(*entity_id),
                    op: TerrainBrushOp {
                        kind: TerrainBrushKind::PaintBiome,
                        center_xz,
                        radius: *radius,
                        strength: *strength,
                        biome_id,
                        ..Default::default()
                    },
                })
            }
            TerrainAction::StampSpline {
                entity_id,
                kind,
                points,
                name,
                width,
                falloff,
                depth,
                biome,
                flow_speed,
            } => {
                let spline = build_cli_terrain_spline(
                    name,
                    kind,
                    points,
                    *width,
                    *falloff,
                    *depth,
                    *biome,
                    *flow_speed,
                )?;
                exec(EngineCommand::TerrainAddSpline {
                    entity: EntityId(*entity_id),
                    spline,
                })
            }
            TerrainAction::Reclassify { entity_id } => {
                exec(EngineCommand::TerrainReclassifyBiomes {
                    entity: EntityId(*entity_id),
                })
            }
            TerrainAction::Trail {
                at,
                channel,
                radius,
                strength,
            } => {
                let pos_xz = parse_xz_pair(at)?;
                let ch = parse_cli_trail_channel(channel)?;
                validate_cli_positive_pair(*radius, *strength, "--radius", "--strength")?;
                exec(EngineCommand::TerrainAddTrail {
                    pos_xz,
                    channel: ch,
                    radius: *radius,
                    strength: *strength,
                })
            }
            TerrainAction::Query { entity_id, at } => {
                let [x, z] = parse_xz_pair(at)?;
                query(EngineQuery::TerrainSample {
                    entity: entity_id.map(EntityId),
                    x,
                    z,
                })
            }
            TerrainAction::ExportHeightmap { entity_id, out } => {
                let abs_out = resolve_cli_abs_path(out)?;
                rpc.call(
                    "engine.terrain_export_heightmap",
                    serde_json::json!({
                        "entity": EntityId(*entity_id),
                        "out": abs_out.display().to_string(),
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
        },
        Commands::Pcg { action } => match action {
            PcgAction::Compile {
                seed,
                recipe,
                replace,
                no_seed_chemistry,
            } => {
                let loaded_recipe = load_cli_pcg_recipe(recipe.as_deref(), *seed)?;
                exec(EngineCommand::PcgCompileWorld {
                    recipe: loaded_recipe,
                    seed_chemistry: !*no_seed_chemistry,
                    replace_world: *replace,
                })
            }
            PcgAction::Inspect { entity } => query(EngineQuery::PcgInspect {
                entity: entity.map(EntityId),
            }),
            PcgAction::Biomes => Ok(build_whittaker_biomes_json()),
            PcgAction::ExportRecipe { out, seed } => export_cli_pcg_recipe(out, *seed),
        },
        Commands::Chem { action } => match action {
            ChemAction::Inspect { entity } => query(EngineQuery::ChemistryInspect {
                entity: entity.map(EntityId),
            }),
            ChemAction::Sample { x, z, entity } => {
                validate_cli_xz_finite(*x, *z)?;
                query(EngineQuery::ChemistrySample {
                    entity: entity.map(EntityId),
                    x: *x,
                    z: *z,
                })
            }
            ChemAction::Inject {
                element,
                x,
                z,
                radius,
                strength,
                entity,
                edit_persistent,
            } => {
                let elem = parse_cli_element_kind(element)?;
                validate_cli_xz_finite(*x, *z)?;
                validate_cli_positive_pair(*radius, *strength, "--radius", "--strength")?;
                exec(EngineCommand::ChemistryInject {
                    entity: entity.map(EntityId),
                    pos_xz: [*x, *z],
                    radius: *radius,
                    element: elem,
                    strength: *strength,
                    edit_persistent: *edit_persistent,
                })
            }
            ChemAction::Step {
                steps,
                dt,
                edit_persistent,
            } => {
                validate_cli_chem_step(*steps, *dt)?;
                exec(EngineCommand::ChemistryStep {
                    steps: *steps,
                    dt: *dt,
                    edit_persistent: *edit_persistent,
                })
            }
            ChemAction::ExportHeatmap {
                out,
                entity,
                steps,
                dt,
            } => {
                if *steps > 0 {
                    validate_cli_chem_step(*steps, *dt)?;
                    let _ = exec(EngineCommand::ChemistryStep {
                        steps: *steps,
                        dt: *dt,
                        edit_persistent: false,
                    })?;
                }
                let abs_out = resolve_cli_abs_path(out)?;
                rpc.call(
                    "engine.chem_export_heatmap",
                    serde_json::json!({
                        "entity": entity.map(EntityId),
                        "out": abs_out.display().to_string(),
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
        },
        Commands::Destruct { action } => match action {
            DestructAction::Inspect { entity } => query(EngineQuery::DestructInspect {
                entity: EntityId(*entity),
            }),
            DestructAction::Carve {
                entity,
                x,
                y,
                z,
                radius,
                power,
            } => {
                validate_cli_xyz_radius_power(*x, *y, *z, *radius, *power)?;
                exec(EngineCommand::DestructCarve {
                    entity: EntityId(*entity),
                    world_center: [*x, *y, *z],
                    radius: *radius,
                    power: *power,
                })
            }
            DestructAction::Blast {
                x,
                y,
                z,
                radius,
                power,
                entity,
                edit_persistent,
            } => {
                validate_cli_xyz_radius_power(*x, *y, *z, *radius, *power)?;
                exec(EngineCommand::DestructBlast {
                    entity: entity.map(EntityId),
                    world_center: [*x, *y, *z],
                    radius: *radius,
                    power: *power,
                    edit_persistent: *edit_persistent,
                })
            }
            DestructAction::Reset { entity } => exec(EngineCommand::DestructReset {
                entity: EntityId(*entity),
            }),
        },
        Commands::Paint { action } => match action {
            PaintAction::Stroke {
                entity_id,
                pos,
                normal,
                radius,
                color,
                opacity,
                hardness,
                blend,
                falloff,
                slot,
                footprint,
                ramp,
                normal_cone,
            } => {
                let op = build_cli_paint_stroke(
                    pos,
                    normal,
                    *radius,
                    color,
                    *opacity,
                    *hardness,
                    blend,
                    falloff,
                    *slot,
                    footprint.as_deref(),
                    *ramp,
                    *normal_cone,
                )?;
                rpc.call(
                    "engine.paint_stroke",
                    serde_json::json!({ "entity": EntityId(*entity_id), "op": op }),
                )
                .map_err(CliErr::from_rpc)
            }
            PaintAction::Decal {
                entity_id,
                pos,
                stamp,
                image,
                right,
                up,
                forward,
                extents,
                tint,
                opacity,
                blend,
                slot,
                footprint,
                ramp,
                normal_fade,
                bilinear,
            } => {
                let img_abs = image
                    .as_deref()
                    .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
                let op = build_cli_paint_decal(
                    pos,
                    stamp.as_deref(),
                    img_abs.as_deref(),
                    right,
                    up,
                    forward,
                    extents,
                    tint,
                    *opacity,
                    blend,
                    *slot,
                    footprint.as_deref(),
                    *ramp,
                    *normal_fade,
                    *bilinear,
                )?;
                rpc.call(
                    "engine.paint_stroke",
                    serde_json::json!({ "entity": EntityId(*entity_id), "op": op }),
                )
                .map_err(CliErr::from_rpc)
            }
            PaintAction::Coat {
                entity_id,
                axis,
                min_dot,
                max_dot,
                min_y,
                max_y,
                color,
                opacity,
                noise,
                seed,
                slot,
                footprint,
                ramp,
            } => {
                let op = build_cli_paint_coat(
                    axis,
                    *min_dot,
                    *max_dot,
                    *min_y,
                    *max_y,
                    color,
                    *opacity,
                    *noise,
                    *seed,
                    *slot,
                    footprint.as_deref(),
                    *ramp,
                )?;
                rpc.call(
                    "engine.paint_stroke",
                    serde_json::json!({ "entity": EntityId(*entity_id), "op": op }),
                )
                .map_err(CliErr::from_rpc)
            }
            PaintAction::Clear { entity_id } => rpc
                .call(
                    "engine.paint_clear",
                    serde_json::json!({ "entity": EntityId(*entity_id) }),
                )
                .map_err(CliErr::from_rpc),
        },
        Commands::Sprite { action } => match action {
            SpriteAction::Extrude {
                image,
                builtin,
                name,
                profile,
                depth,
                bevel,
                roundness,
                heightmap,
                pixel_size,
                alpha_threshold,
                side_darken,
                outline_darken,
                pos,
                rot,
                scale,
                as_destructible,
            } => {
                let img_abs = image
                    .as_deref()
                    .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
                let hm_abs = heightmap
                    .as_deref()
                    .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
                let (comp, tr) = build_cli_sprite_extrude(
                    img_abs.as_deref(),
                    builtin,
                    profile,
                    *depth,
                    *bevel,
                    *roundness,
                    hm_abs.as_deref(),
                    *pixel_size,
                    *alpha_threshold,
                    *side_darken,
                    *outline_darken,
                    pos,
                    rot,
                    scale,
                )?;
                rpc.call(
                    "engine.sprite_extrude",
                    serde_json::json!({
                        "name": name,
                        "source_uri": comp.source_uri,
                        "builtin_sprite": comp.builtin_sprite,
                        "profile": comp.profile,
                        "pixel_size": comp.pixel_size,
                        "alpha_threshold": comp.alpha_threshold,
                        "side_darken": comp.side_darken,
                        "outline_darken": comp.outline_darken,
                        "pos": tr.pos,
                        "rot_deg": tr.rot_deg,
                        "scale": tr.scale,
                        "as_destructible": as_destructible,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            SpriteAction::ToDestructible { entity_id } => {
                exec(EngineCommand::SpriteExtrudeToDestructible {
                    entity: EntityId(*entity_id),
                })
            }
        },
        Commands::Nav { action } => match action {
            NavAction::Bake {
                entity,
                edit_persistent,
            } => rpc
                .call(
                    "engine.nav_bake",
                    serde_json::json!({
                        "entity": entity.map(EntityId),
                        "edit_persistent": edit_persistent,
                    }),
                )
                .map_err(CliErr::from_rpc),
            NavAction::Path {
                entity,
                from,
                to,
                ignore_hazards,
            } => {
                let from_v = parse_vec3_csv(from, "--from")?;
                let to_v = parse_vec3_csv(to, "--to")?;
                rpc.call(
                    "engine.nav_find_path",
                    serde_json::json!({
                        "entity": entity.map(EntityId),
                        "from": from_v,
                        "to": to_v,
                        "avoid_hazards": !*ignore_hazards,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            NavAction::Inspect { entity } => query(EngineQuery::NavInspect {
                entity: entity.map(EntityId),
            }),
            NavAction::SetGoal {
                entity_id,
                mode,
                pos,
                target,
                waypoints,
                loop_patrol,
                wait,
                repath_dist,
                edit_persistent,
            } => {
                let goal = build_cli_nav_goal(
                    mode,
                    pos.as_deref(),
                    *target,
                    waypoints.as_deref(),
                    *loop_patrol,
                    *wait,
                    *repath_dist,
                )?;
                rpc.call(
                    "engine.nav_set_goal",
                    serde_json::json!({
                        "entity": EntityId(*entity_id),
                        "goal": goal,
                        "edit_persistent": edit_persistent,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
        },
        Commands::Char { action } => match action {
            CharAction::Move {
                entity_id,
                dx,
                dz,
                jump,
                sprint,
                duration,
                step_frames,
            } => {
                validate_cli_char_move(*dx, *dz, *duration, *step_frames)?;
                // Maintain Live <-> Offline parity: if `--step-frames N` is supplied without explicit
                // `--duration`, hold the wish input across all N stepped frames (`N / 60s`)!
                let effective_duration = match (*duration, *step_frames) {
                    (Some(d), _) => Some(d),
                    (None, n) if n > 1 => Some(((n as f32) / 60.0).min(60.0)),
                    _ => None,
                };
                let move_res = rpc
                    .call(
                        "engine.char_move",
                        serde_json::json!({
                            "entity": EntityId(*entity_id),
                            "wish_xz": [*dx, *dz],
                            "jump": jump,
                            "sprint": sprint,
                            "duration": effective_duration,
                        }),
                    )
                    .map_err(CliErr::from_rpc)?;
                if *step_frames > 0 {
                    let _ = exec(EngineCommand::StepSim {
                        frames: *step_frames,
                        dt: Some(1.0 / 60.0),
                    })?;
                    let state = rpc
                        .call(
                            "engine.char_state",
                            serde_json::json!({ "entity": EntityId(*entity_id) }),
                        )
                        .map_err(CliErr::from_rpc)?;
                    Ok(serde_json::json!({ "receipt": move_res, "state": state }))
                } else {
                    Ok(move_res)
                }
            }
            CharAction::Teleport {
                entity_id,
                pos,
                edit_persistent,
            } => {
                let pos_v = parse_vec3_csv(pos, "--pos")?;
                exec(EngineCommand::CharTeleport {
                    entity: EntityId(*entity_id),
                    pos: pos_v,
                    edit_persistent: *edit_persistent,
                })
            }
            CharAction::Inspect { entity_id } => rpc
                .call(
                    "engine.char_state",
                    serde_json::json!({ "entity": EntityId(*entity_id) }),
                )
                .map_err(CliErr::from_rpc),
        },
        Commands::Trigger { action } => match action {
            TriggerAction::List => rpc
                .call("engine.trigger_inspect", serde_json::json!({}))
                .map_err(CliErr::from_rpc),
            TriggerAction::Inspect { entity } => rpc
                .call(
                    "engine.trigger_inspect",
                    serde_json::json!({ "entity": entity.map(EntityId) }),
                )
                .map_err(CliErr::from_rpc),
        },
        Commands::Audio { action } => match action {
            AudioAction::Status => rpc
                .call("engine.audio_inspect", serde_json::json!({}))
                .map_err(CliErr::from_rpc),
            AudioAction::Buses => {
                let snap = rpc
                    .call("engine.audio_inspect", serde_json::json!({}))
                    .map_err(CliErr::from_rpc)?;
                Ok(serde_json::json!({
                    "active_backend": snap.get("active_backend").cloned().unwrap_or(serde_json::Value::Null),
                    "mix_rate": snap.get("mix_rate").cloned().unwrap_or(serde_json::Value::Null),
                    "buses": snap.get("buses").cloned().unwrap_or_else(|| serde_json::json!([])),
                }))
            }
            AudioAction::BusSet {
                bus,
                volume_db,
                mute,
                solo,
                bypass_fx,
            } => {
                validate_cli_audio_bus_set(bus, *volume_db)?;
                rpc.call(
                    "engine.audio_bus_set",
                    serde_json::json!({
                        "bus": bus.trim(),
                        "volume_db": volume_db,
                        "mute": mute,
                        "solo": solo,
                        "bypass_fx": bypass_fx,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            AudioAction::Play {
                event,
                entity,
                pos,
                step_frames,
            } => {
                if event.trim().is_empty() {
                    return Err(CliErr::validation("Audio event name cannot be empty"));
                }
                if *step_frames > 3600 {
                    return Err(CliErr::validation(
                        "--step-frames must be <= 3600 (60s @ 60Hz)",
                    ));
                }
                let pos_v = match pos.as_deref() {
                    Some(raw) => Some(parse_vec3_csv(raw, "--pos")?),
                    None => None,
                };
                let res = rpc
                    .call(
                        "engine.audio_post_event",
                        serde_json::json!({
                            "event": event.trim(),
                            "entity": entity.map(EntityId),
                            "pos": pos_v,
                        }),
                    )
                    .map_err(CliErr::from_rpc)?;
                if *step_frames > 0 {
                    let _ = exec(EngineCommand::StepSim {
                        frames: *step_frames,
                        dt: Some(1.0 / 60.0),
                    })?;
                    let snap = rpc
                        .call("engine.audio_inspect", serde_json::json!({}))
                        .map_err(CliErr::from_rpc)?;
                    Ok(serde_json::json!({ "receipt": res, "audio": snap }))
                } else {
                    Ok(res)
                }
            }
            AudioAction::Stop => rpc
                .call("engine.audio_stop_all", serde_json::json!({}))
                .map_err(CliErr::from_rpc),
            AudioAction::Rtpc {
                name,
                value,
                entity,
            } => {
                if name.trim().is_empty() {
                    return Err(CliErr::validation("RTPC name cannot be empty"));
                }
                if !value.is_finite() {
                    return Err(CliErr::validation("RTPC value must be a finite number"));
                }
                rpc.call(
                    "engine.audio_set_rtpc",
                    serde_json::json!({
                        "name": name.trim(),
                        "value": value,
                        "entity": entity.map(EntityId),
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            AudioAction::Switch {
                group,
                state,
                entity,
            } => {
                if group.trim().is_empty() || state.trim().is_empty() {
                    return Err(CliErr::validation(
                        "Switch group and state cannot be empty",
                    ));
                }
                rpc.call(
                    "engine.audio_set_switch",
                    serde_json::json!({
                        "group": group.trim(),
                        "state": state.trim(),
                        "entity": EntityId(*entity),
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            AudioAction::State { group, state } => {
                if group.trim().is_empty() || state.trim().is_empty() {
                    return Err(CliErr::validation(
                        "State group and value cannot be empty",
                    ));
                }
                rpc.call(
                    "engine.audio_set_state",
                    serde_json::json!({
                        "group": group.trim(),
                        "state": state.trim(),
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            AudioAction::Bank { action } => match action {
                AudioBankAction::Load { name } => {
                    if name.trim().is_empty() {
                        return Err(CliErr::validation("SoundBank name cannot be empty"));
                    }
                    exec(EngineCommand::AudioLoadBank {
                        bank: name.trim().to_string(),
                    })
                }
                AudioBankAction::Unload { name } => {
                    if name.trim().is_empty() {
                        return Err(CliErr::validation("SoundBank name cannot be empty"));
                    }
                    exec(EngineCommand::AudioUnloadBank {
                        bank: name.trim().to_string(),
                    })
                }
                AudioBankAction::Inspect => {
                    let snap = rpc
                        .call("engine.audio_inspect", serde_json::json!({}))
                        .map_err(CliErr::from_rpc)?;
                    Ok(serde_json::json!({
                        "active_backend": snap.get("active_backend").cloned().unwrap_or(serde_json::Value::Null),
                        "wwise_bridge_loaded": snap.get("wwise_bridge_loaded").cloned().unwrap_or(serde_json::Value::Bool(false)),
                        "loaded_banks": snap.get("loaded_banks").cloned().unwrap_or_else(|| serde_json::json!([])),
                    }))
                }
            },
            AudioAction::Backend { kind } => {
                let backend = parse_cli_audio_backend(kind)?;
                let receipt = exec(EngineCommand::AudioSwitchBackend { backend })?;
                let snap = rpc
                    .call("engine.audio_inspect", serde_json::json!({}))
                    .map_err(CliErr::from_rpc)?;
                Ok(serde_json::json!({
                    "receipt": receipt,
                    "active_backend": snap.get("active_backend").cloned().unwrap_or(serde_json::Value::Null),
                    "wwise_bridge_loaded": snap.get("wwise_bridge_loaded").cloned().unwrap_or(serde_json::Value::Bool(false)),
                }))
            }
            AudioAction::Bounce {
                out,
                frames,
                event,
                viz_png,
            } => {
                validate_cli_audio_bounce(out, *frames, event.as_deref(), viz_png.as_deref())?;
                let out_abs = resolve_cli_abs_path(out)?;
                let viz_abs = match viz_png.as_deref() {
                    Some(p) => Some(resolve_cli_abs_path(p)?),
                    None => None,
                };
                rpc.call(
                    "engine.audio_bounce_wav",
                    serde_json::json!({
                        "out": out_abs.display().to_string(),
                        "frames": frames,
                        "event": event.as_deref().map(str::trim),
                        "viz_png": viz_abs.as_ref().map(|p| p.display().to_string()),
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            AudioAction::Wwise { action } => match action {
                WwiseAction::Info => {
                    let live = rpc.call("engine.audio_inspect", serde_json::json!({})).ok();
                    Ok(build_wwise_info_json(live))
                }
                WwiseAction::ParseManifest { path } => parse_cli_wwise_manifest(path),
                WwiseAction::Waapi {
                    endpoint,
                    uri,
                    args_json,
                } => run_cli_waapi(endpoint, uri, args_json),
            },
        },
        Commands::Asset { action } => match action {
            AssetAction::Import {
                input,
                name,
                as_destructible,
                link_vox,
                no_preserve_palette,
                res,
                max_splats,
                no_stylize,
                x,
                y,
                z,
                scale,
            } => {
                if !input.exists() {
                    return Err(CliErr::not_found(format!(
                        "Input asset not found: {}",
                        input.display()
                    )));
                }
                validate_cli_asset_import_args(*res, *max_splats, *x, *y, *z, *scale)?;
                let fmt = AssetFormat::from_path(input).ok_or_else(|| {
                    CliErr::validation(format!(
                        "Unsupported 3D asset extension for '{}'",
                        input.display()
                    ))
                })?;
                if *as_destructible && fmt != AssetFormat::Vox {
                    return Err(CliErr::validation(format!(
                        "--as-destructible requires a MagicaVoxel .vox file (got {})",
                        fmt.label()
                    )));
                }
                let abs_path = std::fs::canonicalize(input)
                    .map_err(|e| CliErr::not_found(format!("Failed to resolve '{}': {e}", input.display())))?;
                rpc.call(
                    "engine.asset_import",
                    serde_json::json!({
                        "path": abs_path,
                        "name": name,
                        "as_destructible": as_destructible,
                        "vox_preserve_palette": !*no_preserve_palette,
                        "vox_link_asset": *link_vox,
                        "res": res,
                        "max_splats": max_splats,
                        "stylize_pixel": !*no_stylize,
                        "pos": [*x, *y, *z],
                        "scale": [*scale, *scale, *scale],
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            AssetAction::Export {
                out,
                entity,
                format,
                gltf_mode,
                spz_version,
                no_morton,
                vox_voxel_size,
                res,
            } => {
                parse_cli_gltf_mode(gltf_mode)?;
                resolve_cli_export_format(format.as_deref(), out)?;
                validate_cli_asset_export_args(*res, *vox_voxel_size, *spz_version)?;
                let abs_out = if out.is_absolute() {
                    out.clone()
                } else {
                    std::env::current_dir()
                        .map(|d| d.join(out))
                        .unwrap_or_else(|_| out.clone())
                };
                rpc.call(
                    "engine.asset_export",
                    serde_json::json!({
                        "out": abs_out,
                        "entity": entity.map(EntityId),
                        "format": format,
                        "gltf_mode": gltf_mode,
                        "spz_version": spz_version,
                        "morton_sort": !*no_morton,
                        "vox_voxel_size": vox_voxel_size,
                        "res": res,
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            AssetAction::Stats { .. }
            | AssetAction::Convert { .. }
            | AssetAction::BatchConvert { .. }
            | AssetAction::PackSpxgV2 { .. }
            | AssetAction::BakeScript { .. }
            | AssetAction::ImportDepth { .. }
            | AssetAction::ImportAseprite { .. }
            | AssetAction::ReconstructMesh { .. }
            | AssetAction::Reconstruct { .. } => dispatch_offline(cli),
        },
        Commands::Init { .. }
        | Commands::Doctor { .. }
        | Commands::Pack { .. }
        | Commands::Build { .. }
        | Commands::Serve { .. }
        | Commands::Templates { .. }
        | Commands::Run { .. }
        | Commands::Studio { .. }
        | Commands::Save { .. } => dispatch_offline(cli),
        Commands::Ui { action } => match action {
            UiAction::Inspect { entity } => rpc
                .call("engine.ui_inspect", serde_json::json!({ "entity": entity }))
                .map_err(CliErr::from_rpc),
            UiAction::Click { node_id } => rpc
                .call("engine.ui_click", serde_json::json!({ "node_id": node_id }))
                .map_err(CliErr::from_rpc),
            UiAction::SetText { node_id, text } => rpc
                .call(
                    "engine.ui_set_text",
                    serde_json::json!({ "node_id": node_id, "text": text }),
                )
                .map_err(CliErr::from_rpc),
        },
        Commands::Input { action } => match action {
            InputAction::KeyDown { key } => rpc
                .call("engine.input", serde_json::json!({ "op": "key_down", "key": key }))
                .map_err(CliErr::from_rpc),
            InputAction::KeyUp { key } => rpc
                .call("engine.input", serde_json::json!({ "op": "key_up", "key": key }))
                .map_err(CliErr::from_rpc),
            InputAction::Tap { key, frames } => rpc
                .call(
                    "engine.input",
                    serde_json::json!({ "op": "tap", "key": key, "frames": frames }),
                )
                .map_err(CliErr::from_rpc),
            InputAction::MouseMove { x, y } => rpc
                .call(
                    "engine.input",
                    serde_json::json!({ "op": "mouse_move", "x": x, "y": y }),
                )
                .map_err(CliErr::from_rpc),
            InputAction::Click { button, x, y } => rpc
                .call(
                    "engine.input",
                    serde_json::json!({ "op": "click", "button": button, "x": x, "y": y }),
                )
                .map_err(CliErr::from_rpc),
            InputAction::Action { name, frames } => rpc
                .call(
                    "engine.input",
                    serde_json::json!({ "op": "action", "action": name, "frames": frames }),
                )
                .map_err(CliErr::from_rpc),
            InputAction::Inspect { player, file } => {
                if let Some(p) = file {
                    let text = std::fs::read_to_string(&p)
                        .map_err(|e| CliErr::not_found(format!("Failed to read '{}': {e}", p.display())))?;
                    let asset = engine_input::InputConfigAsset::from_ron_or_json(&text)
                        .map_err(CliErr::validation)?;
                    let eng = engine_input::EnhancedInputEngine::new_headless(asset);
                    Ok(eng.inspect_json(*player))
                } else {
                    rpc.call("engine.input_inspect", serde_json::json!({ "player": player }))
                        .map_err(CliErr::from_rpc)
                }
            }
            InputAction::Validate { file } => {
                let text = std::fs::read_to_string(file)
                    .map_err(|e| CliErr::not_found(format!("Failed to read '{}': {e}", file.display())))?;
                let asset = engine_input::InputConfigAsset::from_ron_or_json(&text)
                    .map_err(CliErr::validation)?;
                let errs = asset.validate();
                if !errs.is_empty() {
                    return Err(CliErr::validation(format!(
                        "Input asset validation failed ({} error(s)): {}",
                        errs.len(),
                        errs.join("; ")
                    )));
                }
                Ok(serde_json::json!({
                    "valid": true,
                    "file": file.display().to_string(),
                    "actions": asset.actions.len(),
                    "contexts": asset.contexts.len(),
                    "control_schemes": asset.control_schemes.len(),
                }))
            }
            InputAction::InitAsset { out } => {
                let asset = engine_input::InputConfigAsset::standard_gameplay_preset();
                let ron_text = asset.to_ron_pretty().map_err(CliErr::internal)?;
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| CliErr::internal(format!("mkdir failed: {e}")))?;
                    }
                }
                std::fs::write(out, ron_text)
                    .map_err(|e| CliErr::internal(format!("write failed: {e}")))?;
                Ok(serde_json::json!({
                    "created": out.display().to_string(),
                    "actions": asset.actions.len(),
                    "contexts": asset.contexts.len(),
                }))
            }
            InputAction::Context {
                op,
                name,
                priority,
                player,
            } => rpc
                .call(
                    "engine.input_context",
                    serde_json::json!({
                        "op": op,
                        "context": name,
                        "priority": priority,
                        "player": player,
                    }),
                )
                .map_err(CliErr::from_rpc),
            InputAction::Gamepad {
                op,
                slot,
                button,
                down,
                right,
                x,
                y,
                value,
                low,
                high,
                duration,
            } => rpc
                .call(
                    "engine.input_gamepad",
                    serde_json::json!({
                        "op": op,
                        "slot": slot,
                        "button": button,
                        "down": down,
                        "right": right,
                        "x": x,
                        "y": y,
                        "value": value,
                        "low": low,
                        "high": high,
                        "duration": duration,
                    }),
                )
                .map_err(CliErr::from_rpc),
            InputAction::Rebind {
                op,
                context,
                action,
                mapping_index,
                key,
                player,
            } => rpc
                .call(
                    "engine.input_rebind",
                    serde_json::json!({
                        "op": op,
                        "context": context,
                        "action": action,
                        "mapping_index": mapping_index,
                        "key": key,
                        "player": player,
                    }),
                )
                .map_err(CliErr::from_rpc),
            InputAction::Record { op, out } => {
                let op_lc = op.to_ascii_lowercase();
                let rpc_op = match op_lc.as_str() {
                    "start" | "record_start" => "record_start",
                    "stop" | "record_stop" => "record_stop",
                    other => other,
                };
                let abs_out = match out {
                    Some(p) => Some(resolve_cli_abs_path(p)?.display().to_string()),
                    None => None,
                };
                rpc.call(
                    "engine.input_replay",
                    serde_json::json!({ "op": rpc_op, "path": abs_out }),
                )
                .map_err(CliErr::from_rpc)
            }
            InputAction::Replay { op, file } => {
                let abs_file = match file {
                    Some(p) => Some(resolve_cli_abs_path(p)?.display().to_string()),
                    None => None,
                };
                rpc.call(
                    "engine.input_replay",
                    serde_json::json!({ "op": op, "path": abs_file }),
                )
                .map_err(CliErr::from_rpc)
            }
        },
        Commands::Prefab { action } => match action {
            PrefabAction::Create { entity_id, out } => {
                let abs = resolve_cli_abs_path(out)?;
                rpc.call(
                    "engine.prefab_create",
                    serde_json::json!({
                        "entity_id": entity_id,
                        "out": abs.display().to_string(),
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            PrefabAction::Instantiate { path, name, x, y, z } => {
                let resolved = if path.starts_with("res://") {
                    path.clone()
                } else {
                    resolve_cli_abs_path(Path::new(path))?
                        .display()
                        .to_string()
                };
                rpc.call(
                    "engine.prefab_instantiate",
                    serde_json::json!({
                        "path": resolved,
                        "name": name,
                        "pos": [*x, *y, *z],
                    }),
                )
                .map_err(CliErr::from_rpc)
            }
            PrefabAction::Inspect { .. } => dispatch_offline(cli),
        },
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
    let _proj_guard = ActiveCliProjectGuard::push(cli.project.as_deref());
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut bus = CommandBus::new()
        .with_preset_loader(std::sync::Arc::new(engine_samples::builtin_world_by_name));

    match &cli.command {
        Commands::Nav { .. }
        | Commands::Char { .. }
        | Commands::Trigger { .. }
        | Commands::Audio { .. }
        | Commands::Init { .. }
        | Commands::Doctor { .. }
        | Commands::Pack { .. }
        | Commands::Build { .. }
        | Commands::Serve { .. }
        | Commands::Templates { .. }
        | Commands::Run { .. }
        | Commands::Studio { .. }
        | Commands::Ui { .. }
        | Commands::Input { .. }
        | Commands::Prefab { .. }
        | Commands::Save { .. } => dispatch_offline_part3(cli, &mut bus),
        Commands::Physics { .. }
        | Commands::Gas { .. }
        | Commands::Script { .. }
        | Commands::Anim { .. }
        | Commands::Terrain { .. }
        | Commands::Pcg { .. }
        | Commands::Chem { .. }
        | Commands::Destruct { .. }
        | Commands::Paint { .. }
        | Commands::Sprite { .. } => dispatch_offline_part2(cli, &mut bus),
        Commands::Render { action }
            if !matches!(
                action,
                RenderAction::Diff { .. } | RenderAction::Record { .. }
            ) =>
        {
            dispatch_offline_part2(cli, &mut bus)
        }
        _ => dispatch_offline_part1(cli, &mut bus),
    }
}

#[inline(never)]
fn dispatch_offline_part1(cli: &Cli, bus: &mut CommandBus) -> Result<serde_json::Value, CliErr> {
    match &cli.command {
        Commands::Instances {
            action: InstancesAction::List,
        } => Ok(serde_json::to_value(discover_instances()).unwrap()),

        Commands::Schema { action } => match action {
            SchemaAction::Dump { target } => {
                if target.eq_ignore_ascii_case("openrpc") {
                    Ok(engine_runtime::rpc::openrpc_document())
                } else {
                    try_dump_schema(target).map_err(CliErr::validation)
                }
            }
            SchemaAction::Discover => Ok(engine_runtime::rpc::openrpc_document()),
        },

        Commands::Rpc {
            action: RpcAction::Discover,
        } => Ok(engine_runtime::rpc::openrpc_document()),
        Commands::Log { action } => debug_cmds::run_log_offline(action, cli.scene.as_deref()),
        Commands::Debug { action } => {
            debug_cmds::run_debug_offline(action, cli.scene.as_deref(), cli.preset.as_deref())
        }
        Commands::Spline { action } => {
            spline_cmds::run_spline_offline(action, cli.scene.as_deref(), cli.preset.as_deref())
        }
        Commands::Vfx { action } => vfx_cmds::run_vfx_offline(action),
        Commands::Wind { action } => {
            wind_cmds::run_wind_offline(action, cli.scene.as_deref(), cli.preset.as_deref())
        }
        Commands::Layout { action } => agent_cmds::run_layout_offline(
            action,
            cli.scene.as_deref(),
            cli.preset.as_deref(),
            cli.in_place,
            cli.out.as_deref(),
            cli.project.as_deref(),
        ),
        Commands::Verify(args) => agent_cmds::run_verify_offline(
            args,
            cli.scene.as_deref(),
            cli.preset.as_deref(),
            cli.project.as_deref(),
        ),
        Commands::Inspect { action } => agent_cmds::run_inspect_offline(
            action,
            cli.project.as_deref(),
            cli.scene.as_deref(),
            cli.preset.as_deref(),
        ),
        Commands::Pipeline { action } => agent_cmds::run_pipeline(
            action,
            cli.scene.as_deref(),
            cli.preset.as_deref(),
            cli.project.as_deref(),
        ),
        Commands::Mcp { .. } => unreachable!("handled before CLI envelope dispatch"),
        Commands::Ptc { action } => agent_cmds::run_ptc_offline(
            action,
            cli.project.as_deref(),
            cli.scene.as_deref(),
            cli.preset.as_deref(),
            cli.in_place,
            cli.out.as_deref(),
        ),
        Commands::Workflow { action } => agent_cmds::run_workflow_offline(
            action,
            cli.scene.as_deref(),
            cli.preset.as_deref(),
            cli.project.as_deref(),
        ),
        Commands::Harness { action } => {
            agent_cmds::run_harness_open(action, cli.project.as_deref())
        }
        Commands::Lighting { action } => agent_cmds::run_lighting_offline(
            action,
            cli.scene.as_deref(),
            cli.preset.as_deref(),
            cli.project.as_deref(),
            cli.in_place,
            cli.out.as_deref(),
        ),
        Commands::Color { action } => agent_cmds::run_color_offline(
            action,
            cli.scene.as_deref(),
            cli.preset.as_deref(),
            cli.project.as_deref(),
            cli.in_place,
            cli.out.as_deref(),
        ),
        Commands::Contact { action } => vfx_cmds::run_contact_offline(action),
        Commands::Cam { action } => {
            cinematics_cmds::run_cam_offline(action, cli.scene.as_deref(), cli.preset.as_deref())
        }
        Commands::Seq { action } => {
            cinematics_cmds::run_seq_offline(action, cli.scene.as_deref(), cli.preset.as_deref())
        }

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

        Commands::Asset { action } => match action {
            AssetAction::PackSpxgV2 {
                input,
                out,
                max_levels,
                bench_stream,
            } => {
                if !input.exists() {
                    return Err(CliErr::not_found(format!(
                        "Input asset not found: {}",
                        input.display()
                    )));
                }
                let t_load = std::time::Instant::now();
                let opts = AssetImportOptions::default();
                let (wb, _) = engine_assets::loader::load_asset_from_path_with_options(input, &opts)
                    .map_err(CliErr::validation)?;
                let load_input_ms = t_load.elapsed().as_secs_f32() * 1000.0;
                let cfg = engine_splat::chunk_lod::ChunkLodConfig {
                    max_levels: (*max_levels).min(4),
                    ..Default::default()
                };
                let stats = engine_assets::spxg_v2::save_spxg_v2(out, &wb, cfg)
                    .map_err(CliErr::internal)?;

                let mut res = serde_json::json!({
                    "input": input.display().to_string(),
                    "out": out.display().to_string(),
                    "load_input_ms": load_input_ms,
                    "leaf_splats": stats.leaf_splat_count,
                    "total_splats_all_lods": stats.total_splats_all_lods,
                    "coarse_splats": stats.coarse_splat_count,
                    "coarse_ratio_pct": (stats.coarse_splat_count as f64 / stats.leaf_splat_count.max(1) as f64) * 100.0,
                    "total_chunks": stats.total_chunks,
                    "coarse_chunks": stats.coarse_chunk_count,
                    "pages": stats.page_count,
                    "coarse_pages": stats.coarse_page_count,
                    "max_lod": stats.max_lod,
                    "file_bytes": stats.file_bytes,
                    "coarse_payload_bytes": stats.coarse_payload_bytes,
                    "build_lod_ms": stats.build_lod_ms,
                    "compress_ms": stats.compress_ms,
                });

                if *bench_stream {
                    let t_full = std::time::Instant::now();
                    let raw_bytes = std::fs::read(out)
                        .map_err(|e| CliErr::internal(format!("Failed to read SPXG v2: {e}")))?;
                    let _full_wb = engine_assets::spxg_v2::decode_spxg_v2_full_leaf_world("bench", &raw_bytes)
                        .map_err(CliErr::internal)?;
                    let full_parallel_lz4_ms = t_full.elapsed().as_secs_f32() * 1000.0;

                    let t_stream = std::time::Instant::now();
                    let mut streamer = engine_assets::spxg_v2::SpxgV2Streamer::open_path(out, glam::Vec3::ZERO)
                        .map_err(CliErr::internal)?;
                    let ttff_ms = streamer.ttff_ms;
                    let mut total_subdivided = 0usize;
                    while !streamer.is_complete() {
                        let batches = streamer.poll_ready_pages(32);
                        for b in batches {
                            total_subdivided += b.newly_subdivided_parents.len();
                        }
                        if !streamer.is_complete() {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                    let full_stream_ms = t_stream.elapsed().as_secs_f32() * 1000.0;
                    res["stream_bench"] = serde_json::json!({
                        "ttff_ms": ttff_ms,
                        "full_stream_ms": full_stream_ms,
                        "full_parallel_lz4_ms": full_parallel_lz4_ms,
                        "subdivided_parents": total_subdivided,
                    });
                }
                Ok(res)
            }
            AssetAction::BakeScript {
                script,
                out,
                entity_capacity,
            } => sdk_cmds::run_asset_bake_script_offline(
                cli.project.as_deref(),
                script,
                out,
                *entity_capacity,
            )
            .map_err(CliErr::internal),
            AssetAction::Stats {
                path,
                res,
                max_splats,
            } => {
                if !path.exists() {
                    return Err(CliErr::not_found(format!(
                        "Asset not found: {}",
                        path.display()
                    )));
                }
                if let Some(r) = *res {
                    if !r.is_finite() || r <= 0.0 {
                        return Err(CliErr::validation("--res must be finite and > 0"));
                    }
                }
                if *max_splats == Some(0) {
                    return Err(CliErr::validation("--max-splats must be >= 1"));
                }
                let ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if ext == "ron" || ext == "json" {
                    let file_bytes = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
                    let doc = SceneDoc::load_from_path(path).map_err(CliErr::validation)?;
                    let world = doc.to_world();
                    let mut assets = AssetServer::new();
                    if let Some(ctx) =
                        resolve_offline_project_context(cli.project.as_deref(), Some(path))?
                    {
                        mount_vfs_on_assets(&mut assets, &ctx);
                    }
                    let wb = collect_world_export_splats(&world, &mut assets, None, *res);
                    let raw_64b = wb.splats.len().saturating_mul(64);
                    Ok(serde_json::json!({
                        "path": path.display().to_string(),
                        "name": wb.name,
                        "format": ext,
                        "format_label": format!("SplaX SceneDoc (.{ext})"),
                        "file_bytes": file_bytes,
                        "splat_count": wb.splats.len(),
                        "raw_64b_bytes": raw_64b,
                        "byte_size_64b": raw_64b,
                        "compression_ratio": if file_bytes > 0 { raw_64b as f32 / file_bytes as f32 } else { 0.0 },
                        "bytes_per_splat": file_bytes as f32 / wb.splats.len().max(1) as f32,
                        "bounds_min": wb.bounds_min.to_array(),
                        "bounds_max": wb.bounds_max.to_array(),
                        "entity_count": world.entity_count(),
                    }))
                } else {
                    let mut opts = AssetImportOptions::default();
                    opts.res = *res;
                    if let Some(cap) = *max_splats {
                        opts.max_splats = cap;
                    }
                    let stats = inspect_asset_file(path, &opts).map_err(CliErr::validation)?;
                    Ok(serde_json::to_value(stats).unwrap())
                }
            }
            AssetAction::Convert {
                input,
                out,
                format,
                gltf_mode,
                res,
                max_splats,
                spz_version,
                no_morton,
                no_stylize,
                vox_voxel_size,
                max_tex_dim,
                adaptive_detail,
                material_weight,
                coverage_floor,
                blend_cutoff,
                no_double_sided,
                unit_scale,
                normalize_extent,
                pivot_mode,
                up_axis,
                no_anisotropic,
                fix_winding,
                recompute_normals,
                ignore_normal_map,
                oct12_normals,
                bake_gstex,
                gstex_dim,
            } => {
                if !input.exists() {
                    return Err(CliErr::not_found(format!(
                        "Input asset not found: {}",
                        input.display()
                    )));
                }
                if *max_splats == Some(0) {
                    return Err(CliErr::validation("--max-splats must be >= 1"));
                }
                validate_cli_asset_export_args(*res, *vox_voxel_size, *spz_version)?;
                if blend_cutoff.is_some_and(|v| !(0.01..=0.99).contains(&v)) {
                    return Err(CliErr::validation("--blend-cutoff must be in 0.01..=0.99"));
                }
                if !(0.0..=1.0).contains(coverage_floor) {
                    return Err(CliErr::validation("--coverage-floor must be in 0..=1"));
                }
                validate_cli_asset_convert_numeric_args(
                    *unit_scale,
                    *normalize_extent,
                    *adaptive_detail,
                    *max_tex_dim,
                )?;
                let parsed_pivot = parse_cli_pivot_mode(pivot_mode)?;
                let parsed_up = parse_cli_up_axis(up_axis)?;
                let mode = parse_cli_gltf_mode(gltf_mode)?;
                let out_fmt = resolve_cli_export_format(format.as_deref(), out)?;

                let input_ext = input
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let (wb, src_fmt) = if input_ext == "ron" || input_ext == "json" {
                    let doc = SceneDoc::load_from_path(input).map_err(CliErr::validation)?;
                    let world = doc.to_world();
                    let mut assets = AssetServer::new();
                    if let Some(ctx) =
                        resolve_offline_project_context(cli.project.as_deref(), Some(input))?
                    {
                        mount_vfs_on_assets(&mut assets, &ctx);
                    }
                    (collect_world_export_splats(&world, &mut assets, None, *res), None)
                } else {
                    let mut imp_opts = AssetImportOptions::default();
                    imp_opts.res = *res;
                    if let Some(cap) = *max_splats {
                        imp_opts.max_splats = cap;
                    }
                    imp_opts.stylize_pixel = !*no_stylize;
                    if let Some(dim) = *max_tex_dim {
                        imp_opts.max_texture_dim = dim;
                    }
                    if let Some(det) = *adaptive_detail {
                        imp_opts.adaptive_detail = det;
                    }
                    imp_opts.material_weights = material_weight.iter().copied().collect();
                    imp_opts.coverage_floor = *coverage_floor;
                    imp_opts.blend_cutoff = *blend_cutoff;
                    imp_opts.bake_double_sided = !*no_double_sided;
                    imp_opts.unit_scale = *unit_scale;
                    imp_opts.normalize_extent = *normalize_extent;
                    imp_opts.pivot_mode = parsed_pivot;
                    imp_opts.up_axis = parsed_up;
                    imp_opts.anisotropic_fit = !*no_anisotropic;
                    imp_opts.fix_winding = *fix_winding;
                    imp_opts.recompute_normals = *recompute_normals;
                    imp_opts.ignore_normal_map = *ignore_normal_map;
                    imp_opts.oct12_normals = *oct12_normals;
                    imp_opts.bake_gstex = *bake_gstex;
                    imp_opts.gstex_atlas_dim = *gstex_dim;
                    let (wb, fmt) =
                        import_splats_from_path(input, &imp_opts).map_err(CliErr::validation)?;
                    (wb, Some(fmt))
                };
                if wb.splats.is_empty() {
                    return Err(CliErr::validation("Input produced 0 splats to convert"));
                }
                let mut warnings = wb.import_warnings.clone();
                warnings.extend(engine_assets::codecs::export_lossiness_warnings(
                    src_fmt,
                    &wb,
                    out_fmt,
                ));
                for w in &warnings {
                    eprintln!("[SplaX] warning: {w}");
                }
                let exp_opts = AssetExportOptions {
                    format: out_fmt,
                    spz_version: *spz_version,
                    gltf_mode: mode,
                    morton_sort: !*no_morton,
                    vox_voxel_size: *vox_voxel_size,
                    ..AssetExportOptions::default()
                };
                let stats = export_world_buffer_to_path(out, &wb, &exp_opts)
                    .map_err(CliErr::internal)?;
                let mut out_val = serde_json::to_value(stats).unwrap();
                if !warnings.is_empty() {
                    if let Some(obj) = out_val.as_object_mut() {
                        obj.insert("warnings".to_string(), serde_json::json!(warnings));
                    }
                }
                Ok(out_val)
            }
            AssetAction::BatchConvert {
                input_dir,
                out_dir,
                format,
                recursive,
                res,
                max_splats,
                no_stylize,
                no_double_sided,
                unit_scale,
                normalize_extent,
                pivot_mode,
                up_axis,
                fix_winding,
                recompute_normals,
                ignore_normal_map,
                oct12_normals,
                bake_gstex,
                gstex_dim,
            } => {
                if !input_dir.is_dir() {
                    return Err(CliErr::not_found(format!(
                        "Input directory not found: {}",
                        input_dir.display()
                    )));
                }
                if *max_splats == Some(0) {
                    return Err(CliErr::validation("--max-splats must be >= 1"));
                }
                if let Some(r) = *res {
                    if !r.is_finite() || r <= 0.0 {
                        return Err(CliErr::validation("--res must be finite and > 0"));
                    }
                }
                validate_cli_asset_convert_numeric_args(
                    *unit_scale,
                    *normalize_extent,
                    None,
                    None,
                )?;
                let parsed_pivot = parse_cli_pivot_mode(pivot_mode)?;
                let parsed_up = parse_cli_up_axis(up_axis)?;
                let out_fmt = AssetFormat::from_str_name(format).ok_or_else(|| {
                    CliErr::validation(format!(
                        "Unsupported --format '{format}' (expected: spxg2, spxg, bin, spz, ply, compressed.ply, splat, glb, gltf, obj, stl, vox)"
                    ))
                })?;
                std::fs::create_dir_all(out_dir)
                    .map_err(|e| CliErr::internal(format!("Create out_dir failed: {e}")))?;

                let mut files: Vec<PathBuf> = Vec::new();
                fn collect_dir(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) {
                    let Ok(rd) = std::fs::read_dir(dir) else { return };
                    for entry in rd.flatten() {
                        let p = entry.path();
                        if p.is_dir() {
                            if recursive {
                                collect_dir(&p, true, out);
                            }
                        } else if AssetFormat::from_path(&p).is_some()
                            || p.extension()
                                .and_then(|s| s.to_str())
                                .map(|e| e.eq_ignore_ascii_case("fbx"))
                                .unwrap_or(false)
                        {
                            out.push(p);
                        }
                    }
                }
                collect_dir(input_dir, *recursive, &mut files);
                files.sort();

                let mut imp_opts = AssetImportOptions::default();
                imp_opts.res = *res;
                if let Some(cap) = *max_splats {
                    imp_opts.max_splats = cap;
                }
                imp_opts.stylize_pixel = !*no_stylize;
                imp_opts.bake_double_sided = !*no_double_sided;
                imp_opts.unit_scale = *unit_scale;
                imp_opts.normalize_extent = *normalize_extent;
                imp_opts.pivot_mode = parsed_pivot;
                imp_opts.up_axis = parsed_up;
                imp_opts.fix_winding = *fix_winding;
                imp_opts.recompute_normals = *recompute_normals;
                imp_opts.ignore_normal_map = *ignore_normal_map;
                imp_opts.oct12_normals = *oct12_normals;
                imp_opts.bake_gstex = *bake_gstex;
                imp_opts.gstex_atlas_dim = *gstex_dim;
                let exp_opts = AssetExportOptions {
                    format: out_fmt,
                    ..AssetExportOptions::default()
                };

                let mut converted = Vec::new();
                let mut failed = Vec::new();
                for src in &files {
                    let rel = src.strip_prefix(input_dir).unwrap_or(src);
                    let mut dst = out_dir.join(rel);
                    dst.set_extension(out_fmt.extension());
                    match import_splats_from_path(src, &imp_opts).and_then(|(wb, src_fmt)| {
                        let mut file_warnings = wb.import_warnings.clone();
                        file_warnings.extend(engine_assets::codecs::export_lossiness_warnings(
                            Some(src_fmt),
                            &wb,
                            out_fmt,
                        ));
                        for w in &file_warnings {
                            eprintln!("[SplaX] warning ({}): {w}", src.display());
                        }
                        export_world_buffer_to_path(&dst, &wb, &exp_opts)
                            .map(|stats| (stats, file_warnings))
                    }) {
                        Ok((stats, file_warnings)) => {
                            let mut entry = serde_json::json!({
                                "input": src.display().to_string(),
                                "output": dst.display().to_string(),
                                "splat_count": stats.splat_count,
                                "file_bytes": stats.file_bytes,
                            });
                            if !file_warnings.is_empty() {
                                if let Some(obj) = entry.as_object_mut() {
                                    obj.insert(
                                        "warnings".to_string(),
                                        serde_json::json!(file_warnings),
                                    );
                                }
                            }
                            converted.push(entry);
                        }
                        Err(e) => failed.push(serde_json::json!({
                            "input": src.display().to_string(),
                            "error": e,
                        })),
                    }
                }
                Ok(serde_json::json!({
                    "input_dir": input_dir.display().to_string(),
                    "out_dir": out_dir.display().to_string(),
                    "format": out_fmt.extension(),
                    "total_found": files.len(),
                    "converted_count": converted.len(),
                    "failed_count": failed.len(),
                    "converted": converted,
                    "failed": failed,
                }))
            }
            AssetAction::ImportDepth {
                rgb,
                depth,
                out,
                max_dim,
                near_depth,
                far_depth,
                fov_y_deg,
                invert_depth,
                normal_map,
                normal_space,
                normal_flip_y,
                semantic_mask,
            } => {
                let rgb_bytes = std::fs::read(rgb)
                    .map_err(|e| CliErr::internal(format!("Failed to read RGB '{}': {e}", rgb.display())))?;
                let depth_bytes = std::fs::read(depth)
                    .map_err(|e| CliErr::internal(format!("Failed to read depth '{}': {e}", depth.display())))?;
                let normal_bytes = match normal_map {
                    Some(p) => Some(std::fs::read(p).map_err(|e| {
                        CliErr::internal(format!("Failed to read normal map '{}': {e}", p.display()))
                    })?),
                    None => None,
                };
                let mask_bytes = match semantic_mask {
                    Some(p) => Some(std::fs::read(p).map_err(|e| {
                        CliErr::internal(format!("Failed to read semantic mask '{}': {e}", p.display()))
                    })?),
                    None => None,
                };
                let parsed_nspace = match normal_space.trim().to_ascii_lowercase().as_str() {
                    "tangent" | "tangent_space" => engine_render_config::render_settings::NormalMapSpace::TangentSpace,
                    _ => engine_render_config::render_settings::NormalMapSpace::ObjectSpace,
                };
                let stride = if *max_dim > 0 {
                    image::image_dimensions(rgb)
                        .map(|(w, h)| (w.max(h) / (*max_dim).max(16)).max(1))
                        .unwrap_or(2)
                } else {
                    2
                };
                let opts = engine_assets::depth_to_splat::DepthImportOptions {
                    fov_y_deg: *fov_y_deg,
                    near: *near_depth,
                    far: *far_depth,
                    invert_depth: *invert_depth,
                    stride,
                    normal_space: parsed_nspace,
                    normal_flip_y: *normal_flip_y,
                    ..Default::default()
                };
                let name = rgb
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("depth_rgbd");
                let wb = engine_assets::depth_to_splat::decode_depth_rgbd_extended_to_splats(
                    name,
                    &rgb_bytes,
                    &depth_bytes,
                    normal_bytes.as_deref(),
                    mask_bytes.as_deref(),
                    &opts,
                )
                .map_err(CliErr::validation)?;
                let out_fmt = resolve_cli_export_format(None, out)?;
                let exp_opts = AssetExportOptions {
                    format: out_fmt,
                    ..AssetExportOptions::default()
                };
                let stats = export_world_buffer_to_path(out, &wb, &exp_opts)
                    .map_err(CliErr::validation)?;
                Ok(serde_json::json!({
                    "rgb": rgb.display().to_string(),
                    "depth": depth.display().to_string(),
                    "out": out.display().to_string(),
                    "stride": stride,
                    "splat_count": stats.splat_count,
                    "file_bytes": stats.file_bytes,
                }))
            }
            AssetAction::ImportAseprite {
                json,
                png,
                out_dir,
                format,
                pixel_size,
                depth,
            } => {
                let json_bytes = std::fs::read(json)
                    .map_err(|e| CliErr::internal(format!("Failed to read Aseprite JSON '{}': {e}", json.display())))?;
                let png_bytes = std::fs::read(png)
                    .map_err(|e| CliErr::internal(format!("Failed to read Aseprite PNG '{}': {e}", png.display())))?;
                let name = png
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("aseprite_flipbook");
                let depth_layers = ((*depth / (*pixel_size).max(0.01)).round() as u8).clamp(1, 16);
                let profile = engine_splat::sprite_extrude::SpriteExtrudeProfile::Beveled {
                    depth_layers,
                    bevel_layers: (depth_layers / 4).min(2),
                };
                let flipbook = engine_assets::aseprite_codec::decode_aseprite_flipbook(
                    name,
                    &json_bytes,
                    &png_bytes,
                    *pixel_size,
                    profile,
                )
                .map_err(CliErr::validation)?;
                let out_fmt = AssetFormat::from_str_name(format)
                    .ok_or_else(|| CliErr::validation(format!("Unknown --format '{format}'")))?;
                std::fs::create_dir_all(out_dir)
                    .map_err(|e| CliErr::internal(format!("Failed to create '{}': {e}", out_dir.display())))?;
                let exp_opts = AssetExportOptions {
                    format: out_fmt,
                    ..AssetExportOptions::default()
                };
                let mut frame_entries = Vec::with_capacity(flipbook.frames.len());
                for (idx, wb) in flipbook.frames.iter().enumerate() {
                    let meta = flipbook.frame_meta.get(idx);
                    let frame_path = out_dir.join(format!("{name}_frame_{idx:03}.{}", out_fmt.extension()));
                    let stats = export_world_buffer_to_path(&frame_path, wb, &exp_opts)
                        .map_err(CliErr::validation)?;
                    frame_entries.push(serde_json::json!({
                        "index": idx,
                        "name": meta.map(|m| m.name.as_str()).unwrap_or(""),
                        "duration_ms": meta.map(|m| m.duration_ms).unwrap_or(100),
                        "file": frame_path.display().to_string(),
                        "splat_count": stats.splat_count,
                        "file_bytes": stats.file_bytes,
                    }));
                }
                Ok(serde_json::json!({
                    "name": flipbook.name,
                    "out_dir": out_dir.display().to_string(),
                    "frame_count": frame_entries.len(),
                    "tags": flipbook.tags,
                    "frames": frame_entries,
                }))
            }
            AssetAction::ReconstructMesh {
                input,
                out,
                res,
                weld,
                bevel_deg,
                bevel_width,
                slice_y,
                cap,
            } => {
                let ext = input
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let mut mesh = if ext == "ron" || ext == "json" {
                    let mut state = load_offline_state(Some(input), None)?;
                    let wb = collect_world_export_splats(
                        &state.world,
                        &mut state.assets,
                        None,
                        Some(*res),
                    );
                    engine_assets::mesh_ops::extract_surface_nets_from_splats(
                        &wb.splats,
                        engine_assets::mesh_ops::SurfaceNetsConfig {
                            resolution: *res,
                            ..Default::default()
                        },
                    )
                    .map_err(CliErr::validation)?
                } else {
                    let imp_opts = AssetImportOptions {
                        res: Some(*res),
                        ..AssetImportOptions::default()
                    };
                    let (wb, _) = import_splats_from_path(input, &imp_opts)
                        .map_err(CliErr::validation)?;
                    engine_assets::mesh_ops::extract_surface_nets_from_splats(
                        &wb.splats,
                        engine_assets::mesh_ops::SurfaceNetsConfig {
                            resolution: *res,
                            ..Default::default()
                        },
                    )
                    .map_err(CliErr::validation)?
                };
                if *weld > 0.0 {
                    mesh = engine_assets::mesh_ops::weld_vertices(&mesh, *weld);
                }
                if *bevel_deg > 0.0 {
                    mesh = engine_assets::mesh_ops::bevel_hard_edges(&mesh, *bevel_deg, *bevel_width);
                }
                if let Some(sy) = *slice_y {
                    mesh = engine_assets::mesh_ops::plane_slice_and_cap(
                        &mesh,
                        glam::Vec3::new(0.0, sy, 0.0),
                        glam::Vec3::NEG_Y,
                        *cap,
                    );
                }
                let report = engine_assets::mesh_ops::check_topology_health(&mesh);
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let out_ext = out
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("glb")
                    .to_ascii_lowercase();
                let bytes = match out_ext.as_str() {
                    "obj" => engine_assets::codecs::obj_codec::encode_mesh_buffers_to_obj(&mesh),
                    "stl" => engine_assets::codecs::stl_codec::encode_mesh_buffers_to_stl(&mesh),
                    _ => engine_assets::codecs::gltf_codec::encode_mesh_buffers_to_glb(&mesh)
                        .map_err(CliErr::validation)?,
                };
                std::fs::write(out, &bytes)
                    .map_err(|e| CliErr::internal(format!("Failed to write '{}': {e}", out.display())))?;
                Ok(serde_json::json!({
                    "input": input.display().to_string(),
                    "out": out.display().to_string(),
                    "format": out_ext,
                    "file_bytes": bytes.len(),
                    "topology": report,
                }))
            }
            AssetAction::Reconstruct {
                images,
                out,
                init,
                preset,
                iters,
                max_splats,
                max_dim,
            } => {
                if !images.exists() {
                    return Err(CliErr::not_found(format!(
                        "Multi-view dataset path not found: {}",
                        images.display()
                    )));
                }
                let fit_preset = engine_fit::FitPreset::from_str_name(preset).ok_or_else(|| {
                    CliErr::validation(format!(
                        "Unknown --preset '{preset}' (expected fast | balanced | quality)"
                    ))
                })?;
                let mut fit_cfg = engine_fit::FitConfig::for_preset(fit_preset);
                if let Some(it) = iters {
                    fit_cfg.iterations = (*it).clamp(1, 10_000);
                }
                if let Some(ms) = max_splats {
                    fit_cfg.max_splats = (*ms).clamp(16, 500_000);
                }

                let init_hint = (fit_cfg.max_splats / 4)
                    .clamp(16, 16_384)
                    .min(fit_cfg.max_splats);
                let (views, auto_init_splats) =
                    engine_fit::load_multiview_dataset(images, *max_dim, init_hint)
                        .map_err(CliErr::validation)?;
                let seed_splats = if let Some(init_path) = init {
                    if !init_path.exists() {
                        return Err(CliErr::not_found(format!(
                            "Initial point cloud not found: {}",
                            init_path.display()
                        )));
                    }
                    let (wb_init, _) =
                        import_splats_from_path(init_path, &AssetImportOptions::default())
                            .map_err(CliErr::validation)?;
                    wb_init.splats
                } else {
                    auto_init_splats
                };

                let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
                let (fitted_wb, fit_rep) = engine_fit::fit_splats_multiview(
                    &gpu.device,
                    &gpu.queue,
                    &views,
                    &seed_splats,
                    &fit_cfg,
                )
                .map_err(CliErr::internal)?;

                let out_fmt = resolve_cli_export_format(None, out)?;
                let exp_opts = AssetExportOptions {
                    format: out_fmt,
                    ..AssetExportOptions::default()
                };
                let stats = export_world_buffer_to_path(out, &fitted_wb, &exp_opts)
                    .map_err(CliErr::validation)?;

                Ok(serde_json::json!({
                    "images": images.display().to_string(),
                    "out": out.display().to_string(),
                    "format": out_fmt.label(),
                    "file_bytes": stats.file_bytes,
                    "fit": fit_rep,
                }))
            }
            AssetAction::Import {
                input,
                name,
                as_destructible,
                link_vox,
                no_preserve_palette,
                res,
                max_splats,
                no_stylize,
                x,
                y,
                z,
                scale,
            } => {
                if !input.exists() {
                    return Err(CliErr::not_found(format!(
                        "Input asset not found: {}",
                        input.display()
                    )));
                }
                validate_cli_asset_import_args(*res, *max_splats, *x, *y, *z, *scale)?;
                let fmt = AssetFormat::from_path(input).ok_or_else(|| {
                    CliErr::validation(format!(
                        "Unsupported 3D asset extension for '{}'",
                        input.display()
                    ))
                })?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let stem = input
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ImportedAsset")
                    .to_string();
                let entity_name = name
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(stem);
                let tr = Transform {
                    pos: [*x, *y, *z],
                    rot_deg: [0.0; 3],
                    scale: [*scale, *scale, *scale],
                };
                let (blueprint, count) = if *as_destructible {
                    if fmt != AssetFormat::Vox {
                        return Err(CliErr::validation(format!(
                            "--as-destructible requires a MagicaVoxel .vox file (got {})",
                            fmt.label()
                        )));
                    }
                    let bytes = std::fs::read(input)
                        .map_err(|e| CliErr::internal(format!("Failed to read .vox: {e}")))?;
                    let asset_uri = if *link_vox {
                        Some(state.assets.path_to_project_uri(input))
                    } else {
                        None
                    };
                    let vox_opts = vox_codec::VoxDestructImportOptions {
                        voxel_size: res.unwrap_or(0.18),
                        max_dim: engine_destruct::MAX_VOLUME_DIM,
                        preserve_palette: !*no_preserve_palette,
                        asset_uri,
                    };
                    let mut dv = vox_codec::decode_vox_to_destructible_with_options(&bytes, &vox_opts)
                        .map_err(CliErr::validation)?;
                    let solids = dv.ensure_volume().solid_count();
                    (
                        EntityBlueprint {
                            name: entity_name.clone(),
                            active: true,
                            tags: vec![
                                "imported".to_string(),
                                "destructible".to_string(),
                                "vox".to_string(),
                            ],
                            transform: tr,
                            ..Default::default()
                        }
                        .with_comp("destructible_voxel", &dv),
                        solids,
                    )
                } else {
                    let mut imp_opts = AssetImportOptions::default();
                    imp_opts.res = *res;
                    if let Some(cap) = *max_splats {
                        imp_opts.max_splats = cap;
                    }
                    imp_opts.stylize_pixel = !*no_stylize;
                    let aid = state
                        .assets
                        .load_file_with_options(input, &imp_opts)
                        .map_err(CliErr::validation)?;
                    let (cnt, uri, skel_opt, anims_clone, has_skin) = state
                        .assets
                        .get(aid)
                        .map(|a| {
                            (
                                a.splats.len(),
                                a.source_uri.clone(),
                                a.skeleton.clone(),
                                a.animations.clone(),
                                !a.skin_weights.is_empty(),
                            )
                        })
                        .unwrap_or((
                            0,
                            Some(input.to_string_lossy().replace('\\', "/")),
                            None,
                            Vec::new(),
                            false,
                        ));
                    let is_stylized_mesh = matches!(
                        fmt,
                        AssetFormat::Glb
                            | AssetFormat::Gltf
                            | AssetFormat::Obj
                            | AssetFormat::Stl
                            | AssetFormat::Skp
                            | AssetFormat::Vox
                    ) && imp_opts.stylize_pixel;
                    let mut bp = EntityBlueprint {
                        name: entity_name.clone(),
                        active: true,
                        tags: vec!["imported".to_string(), "splat_asset".to_string()],
                        transform: tr,
                        ..Default::default()
                    }
                    .with_comp(
                        "splat_asset",
                        &engine_scene::scene_doc::splat_asset_ref_from_import_options(
                            aid,
                            uri,
                            &imp_opts,
                        ),
                    )
                    .with_comp(
                        "material",
                        &PixelMaterialComp {
                            color: [255, 255, 255],
                            ramp_id: 0,
                            footprint: if is_stylized_mesh {
                                engine_render_config::render_settings::FootprintShape::HardDisc
                            } else {
                                engine_render_config::render_settings::FootprintShape::SoftGaussian
                            },
                            opacity: 1.0,
                            outline_group_id: 1,
                            tint_override: false,
                            ..Default::default()
                        },
                    );
                    if let Some(skel) = skel_opt {
                        let (skel_comp, player_opt) =
                            engine_scene::scene_doc::imported_skeleton_to_components(
                                &skel,
                                &anims_clone,
                                has_skin,
                            );
                        bp = bp.with_comp("skeleton", &skel_comp);
                        if let Some(player) = player_opt {
                            bp = bp.with_comp("anim_player", &player);
                        }
                    }
                    (bp, cnt)
                };
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SpawnEntity { blueprint },
                        None,
                    )
                    .map_err(CliErr::internal)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({
                    "entity_id": receipt.affected_entity,
                    "name": entity_name,
                    "splat_count": count,
                    "as_destructible": *as_destructible,
                    "format": fmt,
                    "format_label": fmt.label(),
                    "path": input.display().to_string(),
                    "saved": saved,
                }))
            }
            AssetAction::Export {
                out,
                entity,
                format,
                gltf_mode,
                spz_version,
                no_morton,
                vox_voxel_size,
                res,
            } => {
                validate_cli_asset_export_args(*res, *vox_voxel_size, *spz_version)?;
                let mode = parse_cli_gltf_mode(gltf_mode)?;
                let out_fmt = resolve_cli_export_format(format.as_deref(), out)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let entity_id = entity.map(EntityId);
                if let Some(eid) = entity_id {
                    if state.world.hecs_entity(eid).is_none() {
                        return Err(CliErr::not_found(format!("Entity {} not found", eid.0)));
                    }
                }

                // Lossless fast-path for active leaf DestructibleVoxelComp -> .vox
                if out_fmt == AssetFormat::Vox {
                    if let Some(eid) = entity_id {
                        let has_active_desc = state.world.entity_ids().iter().any(|&id| {
                            id != eid
                                && state.world.is_same_or_descendant(id, eid)
                                && state.world.is_effective_active(id)
                        });
                        if state.world.is_effective_active(eid) && !has_active_desc {
                            let maybe_vol = state.world.hecs_entity(eid).and_then(|e| {
                                state.world.ecs.get::<&DestructibleVoxelComp>(e).ok().map(|dv| {
                                    let mut cloned = (*dv).clone();
                                    cloned.ensure_volume().clone()
                                })
                            });
                            if let Some(vol) = maybe_vol {
                                let bytes = vox_codec::encode_voxel_volume_to_vox(&vol)
                                    .map_err(CliErr::internal)?;
                                if let Some(parent) = out.parent() {
                                    if !parent.as_os_str().is_empty() {
                                        std::fs::create_dir_all(parent).map_err(|e| {
                                            CliErr::internal(format!(
                                                "Failed to create export dir: {e}"
                                            ))
                                        })?;
                                    }
                                }
                                std::fs::write(out, &bytes).map_err(|e| {
                                    CliErr::internal(format!("Failed to write .vox: {e}"))
                                })?;
                                let solid = vol.solid_count();
                                let raw_64b = solid.saturating_mul(64);
                                let file_bytes = bytes.len();
                                let half_x = vol.dims[0] as f32 * vol.voxel_size * 0.5;
                                let half_z = vol.dims[2] as f32 * vol.voxel_size * 0.5;
                                let height = vol.dims[1] as f32 * vol.voxel_size;
                                let stats = AssetFileStats {
                                    path: out.display().to_string(),
                                    format: AssetFormat::Vox,
                                    format_label: AssetFormat::Vox.label().to_string(),
                                    splat_count: solid,
                                    file_bytes,
                                    raw_64b_bytes: raw_64b,
                                    compression_ratio: if file_bytes > 0 {
                                        raw_64b as f32 / file_bytes as f32
                                    } else {
                                        0.0
                                    },
                                    bytes_per_splat: file_bytes as f32 / solid.max(1) as f32,
                                    bounds_min: [-half_x, 0.0, -half_z],
                                    bounds_max: [half_x, height, half_z],
                                };
                                return Ok(serde_json::to_value(stats).unwrap());
                            }
                        }
                    }
                }

                let wb = collect_world_export_splats(
                    &state.world,
                    &mut state.assets,
                    entity_id,
                    *res,
                );
                if wb.splats.is_empty() {
                    return Err(CliErr::validation("No active splats found to export"));
                }
                let exp_opts = AssetExportOptions {
                    format: out_fmt,
                    spz_version: *spz_version,
                    gltf_mode: mode,
                    morton_sort: !*no_morton,
                    vox_voxel_size: *vox_voxel_size,
                    ..AssetExportOptions::default()
                };
                let stats = export_world_buffer_to_path(out, &wb, &exp_opts)
                    .map_err(CliErr::internal)?;
                Ok(serde_json::to_value(stats).unwrap())
            }
        },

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

        Commands::Render {
            action: RenderAction::Record { action },
        } => match action.as_ref() {
            RecordAction::Start { .. } | RecordAction::Stop | RecordAction::Status => {
                Err(CliErr::validation(
                    "`splax render record start/stop/status` operates on a live Studio/Player session via `--attach auto` (for offline headless recording, use `splax render record clip`)",
                ))
            }
            RecordAction::Clip {
                out,
                format,
                fps,
                frames,
                duration,
                width,
                height,
                scale,
                pass,
                play,
                warmup,
                orbit_deg,
                keep_frames,
                sheet_cols,
                audio_wav,
                palette,
                style_preset,
                ffmpeg,
            } => {
                let parsed_fmt = parse_optional_recording_format(format.as_deref())?;
                let eff_fmt = parsed_fmt.unwrap_or_else(|| {
                    engine_render::recorder::RecordingFormat::infer_from_path(out)
                });
                engine_render::recorder::preflight_format(eff_fmt, ffmpeg.as_deref())
                    .map_err(CliErr::validation)?;

                let w = width.unwrap_or(640).clamp(64, 3840);
                let h = height.unwrap_or(360).clamp(64, 2160);
                let sc = scale.unwrap_or(2).clamp(1, 8);
                let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
                let proj = resolve_offline_project_context(
                    cli.project.as_deref(),
                    cli.scene.as_deref(),
                )?
                .unwrap_or_else(|| {
                    engine_vfs::ProjectContext::discover(cli.scene.as_deref()).unwrap_or_else(|_| {
                        engine_vfs::ProjectContext::open_dir(Path::new(".")).expect("cwd project")
                    })
                });
                let mut host = engine_runtime::host::EngineHost::new_with_project_and_audio_mode(
                    &gpu.device,
                    &gpu.queue,
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                    w,
                    h,
                    proj,
                    None,
                    Some(AudioDriverMode::Null),
                );

                if cli.scene.is_some() || cli.preset.is_some() || cli.project.is_none() {
                    let state = load_offline_state_with_project(
                        cli.project.as_deref(),
                        cli.scene.as_deref(),
                        cli.preset.as_deref(),
                    )?;
                    host.state = state;
                    host.state.dirty.full_asset_rebuild = true;
                    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
                    host.adopt_primary_camera();
                }
                if let Some(pal) = palette {
                    host.execute_command(
                        &gpu.device,
                        &gpu.queue,
                        CommandSource::Cli,
                        EngineCommand::SelectPalette { name: pal.clone() },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                }
                if style_preset.is_some() {
                    host.execute_command(
                        &gpu.device,
                        &gpu.queue,
                        CommandSource::Cli,
                        EngineCommand::SetRenderSettings {
                            patch: RenderSettingsPatch {
                                style_preset: style_preset.clone(),
                                pixel_scale: Some(sc),
                                ..Default::default()
                            },
                        },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                } else {
                    host.state.settings.pixel_scale = sc;
                }
                host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

                let opts = engine_runtime::recorder::ClipRecordOptions {
                    out: out.clone(),
                    format: parsed_fmt,
                    fps: *fps,
                    frames: *frames,
                    duration: *duration,
                    width: Some(w),
                    height: Some(h),
                    scale: Some(sc),
                    pass: pass.map(Into::into),
                    play: *play,
                    warmup: *warmup,
                    orbit_deg: *orbit_deg,
                    keep_frames: *keep_frames,
                    sheet_cols: *sheet_cols,
                    audio_wav: audio_wav.clone(),
                    ffmpeg_bin: ffmpeg.clone(),
                };
                let manifest = host
                    .record_clip_deterministic(&gpu.device, &gpu.queue, &opts)
                    .map_err(CliErr::internal)?;
                Ok(serde_json::to_value(manifest).unwrap_or_default())
            }
        },

        Commands::Runtime { action } => match action {
            RuntimeAction::Metrics => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                state.ensure_baked_world();
                bus.query_cpu(&state, EngineQuery::RuntimeMetrics)
                    .map_err(CliErr::internal)
            }
            _ => Err(CliErr::validation(
                "Interactive play/pause/stop/step requires --attach auto (or use `splax physics step` in Phase 4)",
            )),
        },

        Commands::Scene { action } => {
            let mut state = load_offline_state_with_project(
                cli.project.as_deref(),
                cli.scene.as_deref(),
                cli.preset.as_deref(),
            )?;
            match action {
                SceneAction::Inspect => {
                    state.ensure_baked_world();
                    bus.query_cpu(&state, EngineQuery::SceneInspect)
                        .map_err(CliErr::internal)
                }
                SceneAction::Validate => {
                    run_scene_validate_offline(
                        &mut state,
                        cli.project.as_deref(),
                        cli.scene.as_deref(),
                    )
                }
                SceneAction::New { out, name } => {
                    let target_path = out
                        .as_deref()
                        .or(cli.out.as_deref())
                        .ok_or_else(|| {
                            CliErr::validation(
                                "Offline `splax scene new` requires `--out <scene.ron|scene.json>`",
                            )
                        })?;
                    sdk_cmds::run_scene_new_offline(name, target_path).map_err(CliErr::internal)
                }
                SceneAction::Load { path } => {
                    let doc = if path.starts_with("res://") {
                        let ctx = engine_vfs::ProjectContext::discover(cli.project.as_deref())
                            .map_err(CliErr::not_found)?;
                        SceneDoc::load_from_vfs(ctx.vfs.as_ref(), path)
                            .map_err(CliErr::validation)?
                    } else {
                        SceneDoc::load_from_path(Path::new(path)).map_err(CliErr::validation)?
                    };
                    let world = doc.to_world();
                    let out_state = EngineState::from_world(world);
                    let saved = save_if_requested(cli, &out_state)?;
                    Ok(serde_json::json!({
                        "scene": out_state.world.meta.name,
                        "path": path,
                        "entities": out_state.world.entity_count(),
                        "schema_version": doc.schema_version,
                        "saved": saved,
                    }))
                }
                SceneAction::Presets => Ok(serde_json::json!({
                    "presets": engine_samples::BUILTIN_PRESETS,
                })),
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
                    let doc = SceneDoc::from_world_with_settings(
        &state.world,
        Some(state.settings.clone()),
        Some(state.camera.clone()),
    );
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
                SceneAction::BakeSplats {
                    out_dir,
                    format,
                    group_by,
                    out_scene,
                    res,
                } => {
                    let scene = cli
                        .scene
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned())
                        .ok_or_else(|| {
                            CliErr::validation("scene bake-splats requires --scene <path|res://uri>")
                        })?;
                    sdk_cmds::run_scene_bake_splats_offline(
                        cli.project.as_deref(),
                        &scene,
                        out_dir,
                        format,
                        group_by,
                        out_scene.as_deref(),
                        *res,
                    )
                    .map_err(CliErr::internal)
                }
                SceneAction::BuildHlod {
                    out_dir,
                    cell_size,
                    switch_distance,
                    target_splats,
                    layers,
                    min_entities,
                    out_scene,
                    res,
                    no_incremental,
                    refine_iters,
                } => {
                    let scene = cli
                        .scene
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned())
                        .ok_or_else(|| {
                            CliErr::validation("scene build-hlod requires --scene <path|res://uri>")
                        })?;
                    sdk_cmds::run_scene_build_hlod_offline(
                        cli.project.as_deref(),
                        &scene,
                        out_dir,
                        *cell_size,
                        *switch_distance,
                        *target_splats,
                        *layers,
                        *min_entities,
                        out_scene.as_deref(),
                        *res,
                        !*no_incremental,
                        *refine_iters,
                    )
                    .map_err(CliErr::internal)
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
                SdfAction::AddModifier {
                    entity_id,
                    kind,
                    axis,
                    strength,
                    thickness,
                    radius,
                    offset,
                    axes,
                    spacing,
                    count,
                    amplitude,
                    frequency,
                    octaves,
                    seed,
                } => {
                    let modifier = build_cli_sdf_modifier(
                        kind, axis, *strength, *thickness, *radius, offset, axes, spacing, count,
                        *amplitude, *frequency, *octaves, *seed,
                    )?;
                    let eid = EntityId(*entity_id);
                    let e = state
                        .world
                        .hecs_entity(eid)
                        .ok_or_else(|| CliErr::not_found(format!("Entity {entity_id} not found")))?;
                    let mut sdf = state
                        .world
                        .ecs
                        .get::<&ProceduralSdfComp>(e)
                        .map(|s| (*s).clone())
                        .map_err(|_| {
                            CliErr::not_found(format!(
                                "Entity {entity_id} has no ProceduralSdfComp"
                            ))
                        })?;
                    if sdf.modifiers.len() >= engine_splat::sdf::MAX_SDF_MODIFIERS {
                        return Err(CliErr::validation(format!(
                            "Entity {entity_id} already has the maximum {} SDF modifiers",
                            engine_splat::sdf::MAX_SDF_MODIFIERS
                        )));
                    }
                    sdf.modifiers.push(modifier);
                    let mod_count = sdf.modifiers.len();
                    let (receipt, _) = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::PatchEntity {
                                id: eid,
                                patch: EntityPatch::default().with_set("sdf", &sdf),
                            },
                            None,
                        )
                        .map_err(CliErr::validation)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({
                        "receipt": receipt,
                        "entity_id": eid,
                        "modifier_count": mod_count,
                        "saved": saved,
                    }))
                }
                SdfAction::ClearModifiers { entity_id } => {
                    let eid = EntityId(*entity_id);
                    let e = state
                        .world
                        .hecs_entity(eid)
                        .ok_or_else(|| CliErr::not_found(format!("Entity {entity_id} not found")))?;
                    let mut sdf = state
                        .world
                        .ecs
                        .get::<&ProceduralSdfComp>(e)
                        .map(|s| (*s).clone())
                        .map_err(|_| {
                            CliErr::not_found(format!(
                                "Entity {entity_id} has no ProceduralSdfComp"
                            ))
                        })?;
                    sdf.modifiers.clear();
                    let (receipt, _) = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::PatchEntity {
                                id: eid,
                                patch: EntityPatch::default().with_set("sdf", &sdf),
                            },
                            None,
                        )
                        .map_err(CliErr::validation)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({
                        "receipt": receipt,
                        "entity_id": eid,
                        "modifier_count": 0,
                        "saved": saved,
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
                CameraAction::Set { patch } => {
                    let patch: CameraPatch = serde_json::from_str(patch)
                        .map_err(|e| CliErr::validation(format!("Invalid CameraPatch JSON: {e}")))?;
                    bus.execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SetCamera { patch },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                    let saved = save_if_requested(cli, &state)?;
                    let cam = bus
                        .query_cpu(&state, EngineQuery::CameraGet)
                        .map_err(CliErr::internal)?;
                    Ok(serde_json::json!({ "camera": cam, "saved": saved }))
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
                    patch,
                    pixel_scale,
                    splat_scale,
                    dither,
                    dither_strength,
                    outline,
                } => {
                    let patch = build_style_patch(
                        patch.as_deref(),
                        *pixel_scale,
                        *splat_scale,
                        dither.as_deref(),
                        *dither_strength,
                        *outline,
                    )?;
                    bus.execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SetRenderSettings { patch },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                    let saved = save_if_requested(cli, &state)?;
                    let style = bus
                        .query_cpu(&state, EngineQuery::StyleGet)
                        .map_err(CliErr::internal)?;
                    Ok(serde_json::json!({ "settings": style, "saved": saved }))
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
                    pool.upload_sh_sideband(
                        &gpu.device,
                        &gpu.queue,
                        &assembled.sh_coeffs_u32,
                        &assembled.sh_instance_meta,
                        assembled.sh_splat_count,
                    );
                    pool.upload_pbr_sideband(
                        &gpu.device,
                        &gpu.queue,
                        &assembled.pbr_sideband_u32,
                        &assembled.pbr_instance_meta,
                        assembled.pbr_splat_count,
                    );
                    pool.upload_gstex_sideband(
                        &gpu.device,
                        &gpu.queue,
                        &assembled.gstex_uvs,
                        &assembled.gstex_instance_meta,
                        assembled.gstex_atlas_dim,
                        &assembled.gstex_layers,
                        assembled.gstex_splat_count,
                    );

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
        _ => unreachable!("routed in dispatch_offline"),
    }
}

#[inline(never)]
fn dispatch_offline_part2(cli: &Cli, bus: &mut CommandBus) -> Result<serde_json::Value, CliErr> {
    match &cli.command {
        Commands::Render { action } => {
            let mut state = load_offline_state_with_project(
                cli.project.as_deref(),
                cli.scene.as_deref(),
                cli.preset.as_deref(),
            )?;
            let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
            let has_mpm = engine_runtime::mpm_builder::world_has_mpm(&state.world);
            let mut mpm_solver = if has_mpm {
                Some(MpmSolver::new(&gpu.device))
            } else {
                None
            };
            let (render_splats, bounds_min, bounds_max, mut pool) = if let Some(ref mut solver) =
                mpm_solver
            {
                let mut pool = GpuSplatPool::new(&gpu.device, 1024);
                let (wb, _meta) = rebuild_mpm_from_world_with_assets(
                    solver,
                    &gpu.device,
                    &gpu.queue,
                    &state.world,
                    Some(&mut state.assets),
                    Some(state.bake_resolution),
                    &mut pool,
                );
                (wb.splats, wb.bounds_min, wb.bounds_max, pool)
            } else {
                let assembled = assemble_scene_instances(&state.world, &mut state.assets, None);
                let mut pool = GpuSplatPool::new(&gpu.device, assembled.local_splats.len());
                pool.upload_rest_instanced(
                    &gpu.device,
                    &gpu.queue,
                    &assembled.local_splats,
                    &assembled.splat_instance_ids,
                    &assembled.instances,
                );
                pool.upload_materials(&gpu.device, &gpu.queue, &assembled.materials);
                pool.upload_sh_sideband(
                    &gpu.device,
                    &gpu.queue,
                    &assembled.sh_coeffs_u32,
                    &assembled.sh_instance_meta,
                    assembled.sh_splat_count,
                );
                pool.upload_pbr_sideband(
                    &gpu.device,
                    &gpu.queue,
                    &assembled.pbr_sideband_u32,
                    &assembled.pbr_instance_meta,
                    assembled.pbr_splat_count,
                );
                pool.upload_gstex_sideband(
                    &gpu.device,
                    &gpu.queue,
                    &assembled.gstex_uvs,
                    &assembled.gstex_instance_meta,
                    assembled.gstex_atlas_dim,
                    &assembled.gstex_layers,
                    assembled.gstex_splat_count,
                );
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
                    bus.execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SetRenderSettings {
                            patch: RenderSettingsPatch {
                                style_preset: style_preset.clone(),
                                pixel_scale: Some(sc),
                                debug_view: Some((*pass).into()),
                                dither_mode,
                                ..Default::default()
                            },
                        },
                        None,
                    )
                    .map_err(CliErr::validation)?;

                    let eff_settings =
                        resolve_effective_render_settings(&state.world, &state.settings);
                    let needs_host_passes = state
                        .world
                        .ecs
                        .query::<&engine_water::WaterBodyComp>()
                        .iter()
                        .next()
                        .is_some()
                        || state
                            .world
                            .ecs
                            .query::<&engine_terrain::TerrainComp>()
                            .iter()
                            .any(|(_, tc)| {
                                tc.config.render_mode
                                    == engine_terrain::TerrainRenderMode::GpuClipmapSplats
                            });
                    if needs_host_passes {
                        let proj = resolve_offline_project_context(cli.project.as_deref(), cli.scene.as_deref())?
                            .unwrap_or_else(|| {
                                engine_vfs::ProjectContext::open_dir(Path::new("."))
                                    .expect("cwd project")
                            });
                        let mut host = engine_runtime::host::EngineHost::new_with_project_and_audio_mode(
                            &gpu.device,
                            &gpu.queue,
                            wgpu::TextureFormat::Rgba8UnormSrgb,
                            w,
                            h,
                            proj,
                            cli.scene.as_deref(),
                            Some(engine_audio::AudioDriverMode::Null),
                        );
                        let doc = engine_scene::scene_doc::SceneDoc::from_world_with_settings(
                            &state.world,
                            Some(eff_settings.clone()),
                            Some(state.camera.clone()),
                        );
                        host.execute_command(
                            &gpu.device,
                            &gpu.queue,
                            CommandSource::Cli,
                            EngineCommand::LoadSceneDoc { doc, reframe: false },
                            None,
                        )
                        .map_err(CliErr::validation)?;
                        host.state.camera = state.camera;
                        host.state.settings = eff_settings.clone();
                        host.elapsed_anim = *time;
                        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
                        if host.mpm.fluid_emitter_count() > 0 {
                            host.prewarm_mpm_waterfalls(&gpu.device, &gpu.queue, 18);
                        }
                        let dummy = gpu.device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("shot_host_dummy"),
                            size: wgpu::Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba8UnormSrgb,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                            view_formats: &[],
                        });
                        let view = dummy.create_view(&Default::default());
                        let warm_frames = if eff_settings.lighting.gi_tier
                            != engine_render_config::render_settings::GiTier::SkyShOnly
                        {
                            8
                        } else {
                            2
                        };
                        let mut warm_settings = eff_settings.clone();
                        warm_settings.debug_view = engine_render_config::render_settings::DebugView::Final;
                        for fi in 0..warm_frames {
                            host.state.settings = if fi + 1 < warm_frames {
                                warm_settings.clone()
                            } else {
                                eff_settings.clone()
                            };
                            let mut encoder = gpu.device.create_command_encoder(&Default::default());
                            host.encode_render_to_view(&gpu.device, &gpu.queue, &mut encoder, &view);
                            gpu.queue.submit(Some(encoder.finish()));
                        }
                        gpu.device.poll(wgpu::Maintain::Wait);
                        let (ew, eh) = host
                            .renderer
                            .export_png(&gpu.device, &gpu.queue, out, sc)
                            .map_err(CliErr::internal)?;
                        return Ok(serde_json::json!({
                            "scene": state.world.meta.name,
                            "splats": host.pool.splat_count,
                            "output": out.display().to_string(),
                            "width": ew,
                            "height": eh,
                        }));
                    }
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
                        &mut state.assets,
                        *time,
                        eff_settings.volume.use_mip1,
                    );
                    let has_dynamic_sim = vol_input
                        .volumes
                        .iter()
                        .any(|v| v.source_kind == engine_render::volume::VOL_SOURCE_DYNAMIC_SIM);
                    renderer.set_scene_volumes(vol_input);
                    sync_cli_chemistry_heatmap(
                        &state.world,
                        &gpu.device,
                        &gpu.queue,
                        &mut renderer,
                        &eff_settings,
                    );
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
                    // Warm frames so auto-exposure, Surfel Clipmap multi-bounce, World 3D RC temporal history, and 3D FluidSim plumes converge
                    let warm_frames = if has_dynamic_sim {
                        ((*time * 30.0).ceil() as u32).clamp(32, 90)
                    } else if eff_settings.lighting.gi_tier != engine_render_config::render_settings::GiTier::SkyShOnly {
                        8
                    } else {
                        2
                    };
                    let mut warm_settings = eff_settings.clone();
                    warm_settings.debug_view = engine_render_config::render_settings::DebugView::Final;
                    for fi in 0..warm_frames {
                        let sim_t = if has_dynamic_sim {
                            (fi as f32 + 1.0) * (1.0 / 30.0)
                        } else {
                            *time
                        };
                        let frame_settings = if fi + 1 < warm_frames {
                            &warm_settings
                        } else {
                            &eff_settings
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
                            frame_settings,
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
                        &mut state.assets,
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
                        &mut state.assets,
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
                RenderAction::DebugSheet {
                    out,
                    sheet_preset,
                    tile_width,
                    tile_height,
                    scale,
                    time,
                    style_preset,
                } => {
                    if let Some(sp) = style_preset {
                        let patch = RenderSettingsPatch {
                            style_preset: Some(sp.clone()),
                            ..Default::default()
                        };
                        let _ = patch.apply_to(&mut state.settings);
                    }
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
                        &mut state.assets,
                        *time,
                        eff_settings.volume.use_mip1,
                    ));
                    if eff_settings.lighting.gi_tier != engine_render_config::render_settings::GiTier::SkyShOnly {
                        let mut warm_settings = eff_settings.clone();
                        warm_settings.debug_view = engine_render_config::render_settings::DebugView::Final;
                        warm_settings.debug_config.compare_mode =
                            engine_render_config::render_settings::DebugCompareMode::Single;
                        for _ in 0..7 {
                            let _ = renderer.render_frame_to_rgba8(
                                &gpu.device,
                                &gpu.queue,
                                &pool,
                                &render_splats,
                                &state.camera,
                                &warm_settings,
                                *time,
                                sc,
                            );
                        }
                    }
                    let sheet_preset: DebugSheetPreset = (*sheet_preset).into();
                    let (sw, sh, views) = render_debug_contact_sheet(
                        &gpu.device,
                        &gpu.queue,
                        &mut renderer,
                        &pool,
                        &render_splats,
                        &state.camera,
                        &eff_settings,
                        sheet_preset,
                        *tile_width,
                        *tile_height,
                        *time,
                        out,
                    )
                    .map_err(CliErr::internal)?;
                    Ok(serde_json::json!({
                        "output": out.display().to_string(),
                        "width": sw,
                        "height": sh,
                        "views": views,
                    }))
                }
                RenderAction::Stats => {
                    let eff_settings =
                        resolve_effective_render_settings(&state.world, &state.settings);
                    let sc = eff_settings.pixel_scale.clamp(1, 8);
                    let mut renderer = SplatRenderer::new(
                        &gpu.device,
                        &gpu.queue,
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        640,
                        400,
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
                    let _ = renderer.render_frame_to_rgba8(
                        &gpu.device,
                        &gpu.queue,
                        &pool,
                        &render_splats,
                        &state.camera,
                        &eff_settings,
                        0.0,
                        sc,
                    );
                    let gs = renderer.last_graph_stats();
                    let ps = renderer.last_pool_stats();
                    Ok(serde_json::json!({
                        "virtual_size": renderer.virtual_size(),
                        "graph_passes_total": gs.total_passes,
                        "graph_passes_live": gs.live_passes,
                        "graph_passes_culled": gs.culled_passes,
                        "live_pass_names": gs.live_pass_names,
                        "culled_pass_names": gs.culled_pass_names,
                        "live_transient_textures": gs.live_transient_textures,
                        "live_transient_buffers": gs.live_transient_buffers,
                        "pooled_textures": ps.pooled_textures,
                        "pooled_buffers": ps.pooled_buffers,
                        "textures_allocated": ps.textures_allocated_this_frame,
                        "textures_reused": ps.textures_reused_this_frame,
                        "textures_aliased": ps.textures_aliased_this_frame,
                        "buffers_allocated": ps.buffers_allocated_this_frame,
                        "buffers_reused": ps.buffers_reused_this_frame,
                        "buffers_aliased": ps.buffers_aliased_this_frame,
                    }))
                }
                RenderAction::Diff { .. } | RenderAction::Record { .. } => unreachable!(),
            }
        }
        Commands::Physics { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
            let mut pool = GpuSplatPool::new(&gpu.device, state.baked_world.splats.len().max(64));
            let mut solver = MpmSolver::new(&gpu.device);
            let (wb, _meta) = rebuild_mpm_from_world_with_assets(
                &mut solver,
                &gpu.device,
                &gpu.queue,
                &state.world,
                Some(&mut state.assets),
                Some(state.bake_resolution),
                &mut pool,
            );
            state.baked_world = wb;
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
                    "Live GAS tag/cancel mutations require `--attach auto` (or use `splax gas inspect` / `activate` / `apply-effect` / `event` offline)",
                )),
            }
        }

        Commands::Script { action } => match action {
            ScriptAction::Check { path } => {
                if let Some(p) = path {
                    if !p.exists() {
                        return Err(CliErr::not_found(format!(
                            "Script file not found: {}",
                            p.display()
                        )));
                    }
                    let src = std::fs::read_to_string(p)
                        .map_err(|e| CliErr::internal(e.to_string()))?;
                    let rt = LuauRuntime::new("scripts").map_err(CliErr::internal)?;
                    rt.check_syntax(&src, &p.display().to_string())
                        .map_err(CliErr::validation)?;
                    Ok(serde_json::json!({
                        "ok": true,
                        "valid": true,
                        "path": p.display().to_string(),
                        "bytes": src.len(),
                    }))
                } else {
                    sdk_cmds::run_script_check_offline(None, cli.project.as_deref())
                        .map_err(CliErr::validation)
                }
            }
            ScriptAction::Test { frames } => sdk_cmds::run_script_test_offline(
                cli.project.as_deref(),
                cli.scene.as_deref(),
                *frames,
            )
            .map_err(CliErr::validation),
            ScriptAction::Types => sdk_cmds::run_script_types(cli.project.as_deref())
                .map_err(CliErr::internal),
            ScriptAction::Run { .. }
            | ScriptAction::Reload { .. }
            | ScriptAction::Logs { .. } => Err(CliErr::validation(
                "Script run/reload/logs require `--attach auto` on a running Studio or Player instance",
            )),
        },

        Commands::Anim { action } => match action {
            AnimAction::Inspect { entity_id } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::AnimInspect {
                        entity: EntityId(*entity_id),
                    },
                )
                .map_err(CliErr::not_found)
            }
            AnimAction::Play {
                entity_id,
                clip_or_state,
                crossfade,
            } => {
                if !crossfade.is_finite() || *crossfade < 0.0 {
                    return Err(CliErr::validation(format!(
                        "--crossfade must be finite and >= 0 (got {crossfade})"
                    )));
                }
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let e = state
                    .world
                    .hecs_entity(eid)
                    .ok_or_else(|| CliErr::not_found(format!("Entity {entity_id} not found")))?;
                let mut ap = state
                    .world
                    .ecs
                    .get::<&AnimPlayerComp>(e)
                    .map(|p| (*p).clone())
                    .map_err(|_| {
                        CliErr::not_found(format!("Entity {entity_id} has no AnimPlayerComp"))
                    })?;
                ap.play(clip_or_state, *crossfade)
                    .map_err(CliErr::not_found)?;
                if let Some(ref mut sm) = ap.state_machine {
                    if sm.find_state(clip_or_state).is_some() {
                        sm.entry_state = clip_or_state.clone();
                    } else if ap.find_clip(clip_or_state).is_some() {
                        ap.default_clip = Some(clip_or_state.clone());
                    }
                } else {
                    ap.default_clip = Some(clip_or_state.clone());
                }
                let sk = state
                    .world
                    .ecs
                    .get::<&SkeletonComp>(e)
                    .ok()
                    .map(|s| (*s).clone());
                let snap = ap.inspect_snapshot(sk.as_ref());
                let _ = state.world.ecs.insert_one(e, ap);
                if cli.in_place || cli.out.is_some() {
                    let _ = save_if_requested(cli, &state)?;
                }
                serde_json::to_value(snap).map_err(|e| CliErr::internal(e.to_string()))
            }
            AnimAction::SetParam {
                entity_id,
                name,
                float,
                bool: bool_v,
                int,
                trigger,
            } => {
                let value = parse_cli_anim_param(*float, *bool_v, *int, *trigger)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let e = state
                    .world
                    .hecs_entity(eid)
                    .ok_or_else(|| CliErr::not_found(format!("Entity {entity_id} not found")))?;
                let mut ap = state
                    .world
                    .ecs
                    .get::<&AnimPlayerComp>(e)
                    .map(|p| (*p).clone())
                    .map_err(|_| {
                        CliErr::not_found(format!("Entity {entity_id} has no AnimPlayerComp"))
                    })?;
                if let Some(ref mut sm) = ap.state_machine {
                    sm.initial_params.insert(name.clone(), value.clone());
                }
                match value {
                    AnimParamValue::Float(v) => ap.set_float(name.clone(), v),
                    AnimParamValue::Bool(v) => ap.set_bool(name.clone(), v),
                    AnimParamValue::Int(v) => ap.set_int(name.clone(), v),
                    AnimParamValue::Trigger(true) => ap.set_trigger(name.clone()),
                    AnimParamValue::Trigger(false) => {
                        ap.ensure_runtime_init();
                        ap.params
                            .insert(name.clone(), AnimParamValue::Trigger(false));
                    }
                }
                let sk = state
                    .world
                    .ecs
                    .get::<&SkeletonComp>(e)
                    .ok()
                    .map(|s| (*s).clone());
                let snap = ap.inspect_snapshot(sk.as_ref());
                let _ = state.world.ecs.insert_one(e, ap);
                if cli.in_place || cli.out.is_some() {
                    let _ = save_if_requested(cli, &state)?;
                }
                serde_json::to_value(snap).map_err(|e| CliErr::internal(e.to_string()))
            }
            AnimAction::Sample {
                entity_id,
                clip,
                time,
                out_png,
                width,
                height,
                scale,
            } => {
                if !time.is_finite() || *time < 0.0 {
                    return Err(CliErr::validation(format!(
                        "--time must be finite and >= 0 (got {time})"
                    )));
                }
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let e = state
                    .world
                    .hecs_entity(eid)
                    .ok_or_else(|| CliErr::not_found(format!("Entity {entity_id} not found")))?;
                let root_world = state
                    .world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(glam::Mat4::IDENTITY);
                let mut sk = state
                    .world
                    .ecs
                    .get::<&SkeletonComp>(e)
                    .map(|s| (*s).clone())
                    .map_err(|_| {
                        CliErr::not_found(format!("Entity {entity_id} has no SkeletonComp"))
                    })?;
                let mut ap = state
                    .world
                    .ecs
                    .get::<&AnimPlayerComp>(e)
                    .map(|p| (*p).clone())
                    .map_err(|_| {
                        CliErr::not_found(format!("Entity {entity_id} has no AnimPlayerComp"))
                    })?;
                ap.scrub_to(clip.as_deref(), *time, &mut sk, root_world)
                    .map_err(CliErr::not_found)?;

                let bones: Vec<serde_json::Value> = sk
                    .rig
                    .bones
                    .iter()
                    .enumerate()
                    .map(|(i, b)| {
                        let p = sk
                            .world_bones
                            .get(i)
                            .map(|m| m.transform_point3(glam::Vec3::ZERO).to_array())
                            .unwrap_or([0.0; 3]);
                        serde_json::json!({ "name": b.name, "world_pos": p })
                    })
                    .collect();
                let sockets: Vec<serde_json::Value> = sk
                    .rig
                    .sockets
                    .iter()
                    .filter_map(|s| {
                        let m = sk
                            .rig
                            .resolve_bone_or_socket_world(&s.name, &sk.world_bones)?;
                        Some(serde_json::json!({
                            "name": s.name,
                            "world_pos": m.transform_point3(glam::Vec3::ZERO).to_array(),
                        }))
                    })
                    .collect();

                let mut output_path_str: Option<String> = None;
                if let Some(out) = out_png {
                    let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
                    let w = (*width).clamp(64, 4096);
                    let h = (*height).clamp(64, 4096);
                    let sc = (*scale).clamp(1, 8);
                    let mut host = engine_runtime::host::EngineHost::new(
                        &gpu.device,
                        &gpu.queue,
                        wgpu::TextureFormat::Rgba8UnormSrgb,
                        w,
                        h,
                        None,
                    );
                    host.execute_command(
                        &gpu.device,
                        &gpu.queue,
                        CommandSource::Cli,
                        EngineCommand::LoadSceneDoc {
                            doc: SceneDoc::from_world(&state.world),
                            reframe: true,
                        },
                        None,
                    )
                    .map_err(CliErr::internal)?;
                    host.adopt_primary_camera();
                    host.state.settings.pixel_scale = sc;
                    host.scrub_entity_animation(
                        &gpu.device,
                        &gpu.queue,
                        eid,
                        clip.as_deref(),
                        *time,
                    )
                    .map_err(CliErr::not_found)?;
                    let eff_cam = host.effective_camera();
                    let eff_settings = host.effective_render_settings();
                    let (bmin, bmax) = (host.state.bounds_min, host.state.bounds_max);
                    host.renderer.set_scene_lighting(collect_scene_lighting_input(
                        host.active_world(),
                        bmin,
                        bmax,
                        &eff_settings,
                    ));
                    let cpu_splats = host.pool_splats_cpu().to_vec();
                    host.renderer
                        .ensure_virtual_size(&gpu.device, w, h, sc);
                    host.renderer
                        .export_frame_png(
                            &gpu.device,
                            &gpu.queue,
                            &host.pool,
                            &cpu_splats,
                            &eff_cam,
                            &eff_settings,
                            *time,
                            sc,
                            out,
                        )
                        .map_err(CliErr::internal)?;
                    output_path_str = Some(out.display().to_string());
                }

                Ok(serde_json::json!({
                    "entity_id": entity_id,
                    "clip_or_state": ap.current_state,
                    "time": time,
                    "bone_count": bones.len(),
                    "bones": bones,
                    "sockets": sockets,
                    "output": output_path_str,
                }))
            }
            AnimAction::ExportSheet {
                entity_id,
                clip,
                frames,
                out_png,
                out_json,
                cols,
                tile_width,
                tile_height,
                scale,
                fps,
            } => {
                if *frames == 0 || *frames > 256 {
                    return Err(CliErr::validation(format!(
                        "--frames must be in 1..=256 (got {frames})"
                    )));
                }
                if matches!(cols, Some(0)) {
                    return Err(CliErr::validation("--cols must be >= 1"));
                }
                let tw = (*tile_width).clamp(32, 2048);
                let th = (*tile_height).clamp(32, 2048);
                let sc = (*scale).clamp(1, 8);
                if let Some(f) = fps {
                    if !f.is_finite() || *f < 1.0 || *f > 240.0 {
                        return Err(CliErr::validation(format!(
                            "--fps must be finite in 1.0..=240.0 (got {f})"
                        )));
                    }
                }
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let e = state
                    .world
                    .hecs_entity(eid)
                    .ok_or_else(|| CliErr::not_found(format!("Entity {entity_id} not found")))?;
                if state.world.ecs.get::<&SkeletonComp>(e).is_err() {
                    return Err(CliErr::not_found(format!(
                        "Entity {entity_id} has no SkeletonComp"
                    )));
                }
                let (duration, clip_looping, effective_fps, clip_notifies) = {
                    let mut ap = state
                        .world
                        .ecs
                        .get::<&mut AnimPlayerComp>(e)
                        .map_err(|_| {
                            CliErr::not_found(format!("Entity {entity_id} has no AnimPlayerComp"))
                        })?;
                    let state_opt = ap
                        .state_machine
                        .as_ref()
                        .and_then(|sm| sm.find_state(clip))
                        .cloned();
                    let resolved_clip_name = state_opt
                        .as_ref()
                        .map(|s| s.clip_name.clone())
                        .unwrap_or_else(|| clip.clone());
                    let clip_idx = ap
                        .clips
                        .iter()
                        .position(|c| c.name.eq_ignore_ascii_case(&resolved_clip_name))
                        .ok_or_else(|| {
                            CliErr::not_found(format!(
                                "Clip or state '{clip}' not found on entity {entity_id}"
                            ))
                        })?;
                    if let Some(f) = fps {
                        ap.quantize_fps = Some(*f);
                        ap.clips[clip_idx].quantize_fps = Some(*f);
                    }
                    let found = &ap.clips[clip_idx];
                    let dur = if found.duration.is_finite() {
                        found.duration.clamp(1e-4, 3600.0)
                    } else {
                        1.0
                    };
                    let looping = state_opt
                        .as_ref()
                        .and_then(|s| s.looping)
                        .unwrap_or(found.looping);
                    let eff_fps = found.quantize_fps.or(ap.quantize_fps);
                    (dur, looping, eff_fps, found.notifies.clone())
                };

                let cols_n = cols
                    .unwrap_or_else(|| (*frames as f32).sqrt().ceil() as u32)
                    .clamp(1, *frames);
                let rows_n = frames.div_ceil(cols_n);

                // Validate total sprite sheet dimensions BEFORE launching GPU / allocating RGBA buffer!
                let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
                let mut host = engine_runtime::host::EngineHost::new(
                    &gpu.device,
                    &gpu.queue,
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                    tw,
                    th,
                    None,
                );
                host.execute_command(
                    &gpu.device,
                    &gpu.queue,
                    CommandSource::Cli,
                    EngineCommand::LoadSceneDoc {
                        doc: SceneDoc::from_world(&state.world),
                        reframe: true,
                    },
                    None,
                )
                .map_err(CliErr::internal)?;
                host.adopt_primary_camera();
                host.state.settings.pixel_scale = sc;
                host.renderer
                    .ensure_virtual_size(&gpu.device, tw, th, sc);
                let (vw, vh) = host.renderer.virtual_size();
                let cell_w = vw.checked_mul(sc).ok_or_else(|| {
                    CliErr::validation("Sprite tile width overflowed u32")
                })?;
                let cell_h = vh.checked_mul(sc).ok_or_else(|| {
                    CliErr::validation("Sprite tile height overflowed u32")
                })?;
                let (sheet_w, sheet_h) =
                    validate_sprite_sheet_dims(cols_n, rows_n, cell_w, cell_h)?;
                let mut sheet = image::RgbaImage::new(sheet_w, sheet_h);
                let mut frame_entries = Vec::with_capacity(*frames as usize);

                let eff_cam = host.effective_camera();
                let eff_settings = host.effective_render_settings();
                let (bmin, bmax) = (host.state.bounds_min, host.state.bounds_max);
                host.renderer.set_scene_lighting(collect_scene_lighting_input(
                    host.active_world(),
                    bmin,
                    bmax,
                    &eff_settings,
                ));
                let cpu_splats = host.pool_splats_cpu().to_vec();

                // Warm 1 render pass at frame 0 so AutoHistogram exposure & Surfel GI are consistent across all tiles!
                host.scrub_entity_animation(&gpu.device, &gpu.queue, eid, Some(clip), 0.0)
                    .map_err(CliErr::internal)?;
                let _ = host.renderer.render_frame_to_rgba8(
                    &gpu.device,
                    &gpu.queue,
                    &host.pool,
                    &cpu_splats,
                    &eff_cam,
                    &eff_settings,
                    0.0,
                    sc,
                );

                for i in 0..*frames {
                    let t = sprite_sheet_frame_time(i, *frames, duration, clip_looping);
                    host.scrub_entity_animation(&gpu.device, &gpu.queue, eid, Some(clip), t)
                        .map_err(CliErr::internal)?;
                    let (rw, rh, rgba) = host.renderer.render_frame_to_rgba8(
                        &gpu.device,
                        &gpu.queue,
                        &host.pool,
                        &cpu_splats,
                        &eff_cam,
                        &eff_settings,
                        t,
                        sc,
                    );
                    let col = i % cols_n;
                    let row = i / cols_n;
                    let dst_x0 = col * cell_w;
                    let dst_y0 = row * cell_h;
                    let copy_w = rw.min(cell_w);
                    let copy_h = rh.min(cell_h);
                    for y in 0..copy_h {
                        for x in 0..copy_w {
                            let idx = ((y * rw + x) * 4) as usize;
                            sheet.put_pixel(
                                dst_x0 + x,
                                dst_y0 + y,
                                image::Rgba([
                                    rgba[idx],
                                    rgba[idx + 1],
                                    rgba[idx + 2],
                                    rgba[idx + 3],
                                ]),
                            );
                        }
                    }

                    let frame_notifies =
                        partition_notifies_for_frame(&clip_notifies, i, *frames, duration, clip_looping);
                    frame_entries.push(serde_json::json!({
                        "index": i,
                        "time": t,
                        "x": dst_x0,
                        "y": dst_y0,
                        "w": cell_w,
                        "h": cell_h,
                        "notifies": frame_notifies,
                    }));
                }

                if let Some(parent) = out_png.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                sheet
                    .save(out_png)
                    .map_err(|e| CliErr::internal(format!("Failed saving sprite sheet PNG: {e}")))?;

                let json_path = out_json
                    .clone()
                    .unwrap_or_else(|| out_png.with_extension("json"));
                if let Some(parent) = json_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let atlas_doc = serde_json::json!({
                    "entity_id": entity_id,
                    "clip": clip,
                    "duration": duration,
                    "looping": clip_looping,
                    "quantize_fps": effective_fps,
                    "image": out_png.file_name().and_then(|s| s.to_str()).unwrap_or("sheet.png"),
                    "sheet_width": sheet_w,
                    "sheet_height": sheet_h,
                    "tile_width": cell_w,
                    "tile_height": cell_h,
                    "cols": cols_n,
                    "rows": rows_n,
                    "frames": frame_entries,
                });
                let json_text = serde_json::to_string_pretty(&atlas_doc)
                    .map_err(|e| CliErr::internal(e.to_string()))?;
                std::fs::write(&json_path, json_text)
                    .map_err(|e| CliErr::internal(format!("Failed saving sprite sheet JSON: {e}")))?;

                Ok(serde_json::json!({
                    "output_png": out_png.display().to_string(),
                    "output_json": json_path.display().to_string(),
                    "entity_id": entity_id,
                    "clip": clip,
                    "frames": frames,
                    "cols": cols_n,
                    "rows": rows_n,
                    "sheet_width": sheet_w,
                    "sheet_height": sheet_h,
                    "duration": duration,
                    "quantize_fps": effective_fps,
                }))
            }
        },

        Commands::Terrain { action } => match action {
            TerrainAction::Inspect { entity_id } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::TerrainInspect {
                        entity: EntityId(*entity_id),
                    },
                )
                .map_err(CliErr::not_found)
            }
            TerrainAction::Generate {
                entity_id,
                seed,
                grid,
                cell,
                amp,
                freq,
                terrace,
                water,
                no_water,
                island,
                erosion,
            } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let mut cfg = state
                    .world
                    .hecs_entity(eid)
                    .and_then(|e| state.world.ecs.get::<&TerrainComp>(e).ok().map(|t| t.config.clone()))
                    .ok_or_else(|| {
                        CliErr::not_found(format!("Entity {entity_id} not found or has no TerrainComp"))
                    })?;
                apply_cli_terrain_gen_overrides(
                    &mut cfg,
                    *seed,
                    grid.as_deref(),
                    *cell,
                    *amp,
                    *freq,
                    *terrace,
                    *water,
                    *no_water,
                    *island,
                    *erosion,
                )?;
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::TerrainGenerate {
                            entity: eid,
                            config: cfg,
                        },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::TerrainInspect { entity: eid })
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({ "receipt": receipt, "terrain": summary, "saved": saved }))
            }
            TerrainAction::Sculpt {
                entity_id,
                op,
                at,
                radius,
                strength,
                target_height,
                terrace_step,
            } => {
                let kind = parse_cli_terrain_brush_kind(op)?;
                let center_xz = parse_xz_pair(at)?;
                validate_cli_sculpt_params(*radius, *strength, *target_height, *terrace_step)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::TerrainBrushStroke {
                            entity: eid,
                            op: TerrainBrushOp {
                                kind,
                                center_xz,
                                radius: *radius,
                                strength: *strength,
                                target_height: *target_height,
                                biome_id: 1,
                                flow_vec: [0.0, 0.0],
                                terrace_step: *terrace_step,
                            },
                        },
                        None,
                    )
                    .map_err(CliErr::not_found)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::TerrainInspect { entity: eid })
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({ "receipt": receipt, "terrain": summary, "saved": saved }))
            }
            TerrainAction::Paint {
                entity_id,
                biome,
                at,
                radius,
                strength,
            } => {
                let center_xz = parse_xz_pair(at)?;
                validate_cli_positive_pair(*radius, *strength, "--radius", "--strength")?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let biome_names = state
                    .world
                    .hecs_entity(eid)
                    .and_then(|e| {
                        state
                            .world
                            .ecs
                            .get::<&TerrainComp>(e)
                            .ok()
                            .map(|tc| tc.inspect_snapshot().biome_names)
                    })
                    .unwrap_or_default();
                let biome_id = resolve_cli_biome_id(biome, &biome_names)?;
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::TerrainBrushStroke {
                            entity: eid,
                            op: TerrainBrushOp {
                                kind: TerrainBrushKind::PaintBiome,
                                center_xz,
                                radius: *radius,
                                strength: *strength,
                                biome_id,
                                ..Default::default()
                            },
                        },
                        None,
                    )
                    .map_err(CliErr::not_found)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
            }
            TerrainAction::StampSpline {
                entity_id,
                kind,
                points,
                name,
                width,
                falloff,
                depth,
                biome,
                flow_speed,
            } => {
                let spline = build_cli_terrain_spline(
                    name,
                    kind,
                    points,
                    *width,
                    *falloff,
                    *depth,
                    *biome,
                    *flow_speed,
                )?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::TerrainAddSpline {
                            entity: eid,
                            spline,
                        },
                        None,
                    )
                    .map_err(CliErr::not_found)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::TerrainInspect { entity: eid })
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({ "receipt": receipt, "terrain": summary, "saved": saved }))
            }
            TerrainAction::Reclassify { entity_id } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::TerrainReclassifyBiomes { entity: eid },
                        None,
                    )
                    .map_err(CliErr::not_found)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
            }
            TerrainAction::Trail { .. } => Err(CliErr::validation(
                "splax terrain trail injects live Play-mode GPU contacts; pass --attach auto",
            )),
            TerrainAction::Query { entity_id, at } => {
                let [x, z] = parse_xz_pair(at)?;
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::TerrainSample {
                        entity: entity_id.map(EntityId),
                        x,
                        z,
                    },
                )
                .map_err(CliErr::not_found)
            }
            TerrainAction::ExportHeightmap { entity_id, out } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let e = state
                    .world
                    .hecs_entity(eid)
                    .ok_or_else(|| CliErr::not_found(format!("Entity {entity_id} not found")))?;
                let tc = state.world.ecs.get::<&TerrainComp>(e).map_err(|_| {
                    CliErr::not_found(format!("Entity {entity_id} has no TerrainComp"))
                })?;
                let grid = tc.materialize_grid();
                let (w, h, rgba, min_h, max_h) = grid.export_heightmap_rgba8();
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                engine_render::observability::save_rgba8_png(out, w, h, &rgba)
                    .map_err(CliErr::internal)?;
                Ok(serde_json::json!({
                    "output": out.display().to_string(),
                    "width": w,
                    "height": h,
                    "min_height": min_h,
                    "max_height": max_h,
                }))
            }
        },

        Commands::Pcg { action } => match action {
            PcgAction::Compile {
                seed,
                recipe,
                replace,
                no_seed_chemistry,
            } => {
                let loaded_recipe = load_cli_pcg_recipe(recipe.as_deref(), *seed)?;
                let replace_world = *replace || (cli.scene.is_none() && cli.preset.is_none());
                let mut state = if replace_world {
                    EngineState::new_default()
                } else {
                    load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?
                };
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::PcgCompileWorld {
                            recipe: loaded_recipe,
                            seed_chemistry: !*no_seed_chemistry,
                            replace_world,
                        },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::PcgInspect { entity: None })
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({
                    "receipt": receipt,
                    "pcg": summary,
                    "entity_count": state.world.entity_count(),
                    "saved": saved,
                }))
            }
            PcgAction::Inspect { entity } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::PcgInspect {
                        entity: entity.map(EntityId),
                    },
                )
                .map_err(CliErr::not_found)
            }
            PcgAction::Biomes => Ok(build_whittaker_biomes_json()),
            PcgAction::ExportRecipe { out, seed } => export_cli_pcg_recipe(out, *seed),
        },

        Commands::Chem { action } => match action {
            ChemAction::Inspect { entity } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let cid = ensure_offline_chemistry_seeded(&mut state.world, entity.map(EntityId))?;
                bus.query_cpu(&state, EngineQuery::ChemistryInspect { entity: Some(cid) })
                    .map_err(CliErr::not_found)
            }
            ChemAction::Sample { x, z, entity } => {
                validate_cli_xz_finite(*x, *z)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let cid = ensure_offline_chemistry_seeded(&mut state.world, entity.map(EntityId))?;
                bus.query_cpu(
                    &state,
                    EngineQuery::ChemistrySample {
                        entity: Some(cid),
                        x: *x,
                        z: *z,
                    },
                )
                .map_err(CliErr::not_found)
            }
            ChemAction::Inject {
                element,
                x,
                z,
                radius,
                strength,
                entity,
                edit_persistent: _,
            } => {
                let elem = parse_cli_element_kind(element)?;
                validate_cli_xz_finite(*x, *z)?;
                validate_cli_positive_pair(*radius, *strength, "--radius", "--strength")?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let cid = ensure_offline_chemistry_seeded(&mut state.world, entity.map(EntityId))?;
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::ChemistryInject {
                            entity: Some(cid),
                            pos_xz: [*x, *z],
                            radius: *radius,
                            element: elem,
                            strength: *strength,
                            edit_persistent: true,
                        },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::ChemistryInspect { entity: Some(cid) })
                    .unwrap_or(serde_json::Value::Null);
                let sample = bus
                    .query_cpu(
                        &state,
                        EngineQuery::ChemistrySample {
                            entity: Some(cid),
                            x: *x,
                            z: *z,
                        },
                    )
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({
                    "receipt": receipt,
                    "chemistry": summary,
                    "sample": sample,
                    "saved": saved,
                }))
            }
            ChemAction::Step {
                steps,
                dt,
                edit_persistent: _,
            } => {
                validate_cli_chem_step(*steps, *dt)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let cid = ensure_offline_chemistry_seeded(&mut state.world, None)?;
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::ChemistryStep {
                            steps: *steps,
                            dt: *dt,
                            edit_persistent: true,
                        },
                        None,
                    )
                    .map_err(CliErr::validation)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::ChemistryInspect { entity: Some(cid) })
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({
                    "receipt": receipt,
                    "steps": steps,
                    "dt": dt.unwrap_or(1.0 / 30.0),
                    "chemistry": summary,
                    "saved": saved,
                }))
            }
            ChemAction::ExportHeatmap {
                out,
                entity,
                steps,
                dt,
            } => {
                if *steps > 0 {
                    validate_cli_chem_step(*steps, *dt)?;
                }
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let cid = ensure_offline_chemistry_seeded(&mut state.world, entity.map(EntityId))?;
                let e = state
                    .world
                    .hecs_entity(cid)
                    .ok_or_else(|| CliErr::not_found(format!("Entity {} not found", cid.0)))?;
                let (w, h, rgba, snap) = {
                    let mut ef = state
                        .world
                        .ecs
                        .get::<&mut EnvironmentFieldComp>(e)
                        .map_err(|_| {
                            CliErr::not_found(format!(
                                "Entity {} has no EnvironmentFieldComp",
                                cid.0
                            ))
                        })?;
                    let grid = ef.ensure_grid();
                    if *steps > 0 {
                        let step_dt = dt.unwrap_or(1.0 / 30.0);
                        for _ in 0..*steps {
                            let _ = step_environment_field(grid, step_dt);
                        }
                    }
                    let (w, h, rgba) = render_heatmap_rgba8(grid);
                    let snap = ef.inspect_snapshot();
                    (w, h, rgba, snap)
                };
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                engine_render::observability::save_rgba8_png(out, w, h, &rgba)
                    .map_err(CliErr::internal)?;
                Ok(serde_json::json!({
                    "output": out.display().to_string(),
                    "width": w,
                    "height": h,
                    "active_burn_cells": snap.active_burn_cells,
                    "charred_cells": snap.charred_cells,
                    "wet_cells": snap.wet_cells,
                    "frozen_cells": snap.frozen_cells,
                    "charged_cells": snap.charged_cells,
                }))
            }
        },

        Commands::Destruct { action } => match action {
            DestructAction::Inspect { entity } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::DestructInspect {
                        entity: EntityId(*entity),
                    },
                )
                .map_err(CliErr::not_found)
            }
            DestructAction::Carve {
                entity,
                x,
                y,
                z,
                radius,
                power,
            } => {
                validate_cli_xyz_radius_power(*x, *y, *z, *radius, *power)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::DestructCarve {
                            entity: eid,
                            world_center: [*x, *y, *z],
                            radius: *radius,
                            power: *power,
                        },
                        None,
                    )
                    .map_err(CliErr::not_found)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::DestructInspect { entity: eid })
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({
                    "receipt": receipt,
                    "destruct": summary,
                    "saved": saved,
                }))
            }
            DestructAction::Blast {
                x,
                y,
                z,
                radius,
                power,
                entity,
                edit_persistent: _,
            } => {
                validate_cli_xyz_radius_power(*x, *y, *z, *radius, *power)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let target_eid = entity.map(EntityId);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::DestructBlast {
                            entity: target_eid,
                            world_center: [*x, *y, *z],
                            radius: *radius,
                            power: *power,
                            edit_persistent: true,
                        },
                        None,
                    )
                    .map_err(CliErr::not_found)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = if let Some(eid) = target_eid {
                    bus.query_cpu(&state, EngineQuery::DestructInspect { entity: eid })
                        .unwrap_or(serde_json::Value::Null)
                } else {
                    let snaps: Vec<serde_json::Value> = state
                        .world
                        .entity_ids()
                        .iter()
                        .copied()
                        .filter_map(|id| {
                            let e = state.world.hecs_entity(id)?;
                            let dv = state.world.ecs.get::<&DestructibleVoxelComp>(e).ok()?;
                            Some(serde_json::json!({
                                "entity": id.0,
                                "snapshot": dv.inspect_snapshot(),
                            }))
                        })
                        .collect();
                    serde_json::Value::Array(snaps)
                };
                Ok(serde_json::json!({
                    "receipt": receipt,
                    "destruct": summary,
                    "saved": saved,
                }))
            }
            DestructAction::Reset { entity } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::DestructReset { entity: eid },
                        None,
                    )
                    .map_err(CliErr::not_found)?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::DestructInspect { entity: eid })
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({
                    "receipt": receipt,
                    "destruct": summary,
                    "saved": saved,
                }))
            }
        },
        Commands::Paint { action } => match action {
            PaintAction::Stroke {
                entity_id,
                pos,
                normal,
                radius,
                color,
                opacity,
                hardness,
                blend,
                falloff,
                slot,
                footprint,
                ramp,
                normal_cone,
            } => {
                let op = build_cli_paint_stroke(
                    pos,
                    normal,
                    *radius,
                    color,
                    *opacity,
                    *hardness,
                    blend,
                    falloff,
                    *slot,
                    footprint.as_deref(),
                    *ramp,
                    *normal_cone,
                )?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SplatPaintStroke { entity: eid, op },
                        None,
                    )
                    .map_err(|e| {
                        if e.contains("not found") {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
            }
            PaintAction::Decal {
                entity_id,
                pos,
                stamp,
                image,
                right,
                up,
                forward,
                extents,
                tint,
                opacity,
                blend,
                slot,
                footprint,
                ramp,
                normal_fade,
                bilinear,
            } => {
                let img_abs = image
                    .as_deref()
                    .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
                let op = build_cli_paint_decal(
                    pos,
                    stamp.as_deref(),
                    img_abs.as_deref(),
                    right,
                    up,
                    forward,
                    extents,
                    tint,
                    *opacity,
                    blend,
                    *slot,
                    footprint.as_deref(),
                    *ramp,
                    *normal_fade,
                    *bilinear,
                )?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SplatPaintStroke { entity: eid, op },
                        None,
                    )
                    .map_err(|e| {
                        if e.contains("not found") {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
            }
            PaintAction::Coat {
                entity_id,
                axis,
                min_dot,
                max_dot,
                min_y,
                max_y,
                color,
                opacity,
                noise,
                seed,
                slot,
                footprint,
                ramp,
            } => {
                let op = build_cli_paint_coat(
                    axis,
                    *min_dot,
                    *max_dot,
                    *min_y,
                    *max_y,
                    color,
                    *opacity,
                    *noise,
                    *seed,
                    *slot,
                    footprint.as_deref(),
                    *ramp,
                )?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SplatPaintStroke { entity: eid, op },
                        None,
                    )
                    .map_err(|e| {
                        if e.contains("not found") {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
            }
            PaintAction::Clear { entity_id } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SplatPaintClear { entity: eid },
                        None,
                    )
                    .map_err(CliErr::not_found)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
            }
        },
        Commands::Sprite { action } => match action {
            SpriteAction::Extrude {
                image,
                builtin,
                name,
                profile,
                depth,
                bevel,
                roundness,
                heightmap,
                pixel_size,
                alpha_threshold,
                side_darken,
                outline_darken,
                pos,
                rot,
                scale,
                as_destructible,
            } => {
                let img_abs = image
                    .as_deref()
                    .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
                let hm_abs = heightmap
                    .as_deref()
                    .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
                let (comp, tr) = build_cli_sprite_extrude(
                    img_abs.as_deref(),
                    builtin,
                    profile,
                    *depth,
                    *bevel,
                    *roundness,
                    hm_abs.as_deref(),
                    *pixel_size,
                    *alpha_threshold,
                    *side_darken,
                    *outline_darken,
                    pos,
                    rot,
                    scale,
                )?;
                let preview = engine_assets::sprite_extrude::bake_sprite_extrude_comp(&comp, None)
                    .map_err(CliErr::validation)?;
                let splat_count = preview.len();
                let entity_name = name.clone().unwrap_or_else(|| {
                    if let Some(ref uri) = comp.source_uri {
                        Path::new(uri)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(|s| format!("Sprite_{s}"))
                            .unwrap_or_else(|| "ExtrudedSprite".to_string())
                    } else {
                        format!("Sprite_{:?}", comp.builtin_sprite)
                    }
                });
                let bp = if *as_destructible {
                    let dv = engine_assets::sprite_extrude::sprite_extrude_to_destructible(&comp, None)
                        .map_err(CliErr::validation)?;
                    EntityBlueprint {
                        name: entity_name.clone(),
                        tags: vec!["sprite".into(), "destructible".into()],
                        transform: tr,
                        ..Default::default()
                    }
                    .with_comp("destructible_voxel", &dv)
                } else {
                    EntityBlueprint {
                        name: entity_name.clone(),
                        tags: vec!["sprite".into(), "extrude".into()],
                        transform: tr,
                        ..Default::default()
                    }
                    .with_comp("sprite_extrude", &comp)
                    .with_comp(
                        "material",
                        &PixelMaterialComp {
                            color: [255, 255, 255],
                            outline_group_id: 1,
                            ..Default::default()
                        },
                    )
                };
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SpawnEntity { blueprint: bp },
                        None,
                    )
                    .map_err(CliErr::internal)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({
                    "entity_id": receipt.affected_entity,
                    "name": entity_name,
                    "splat_count": splat_count,
                    "as_destructible": *as_destructible,
                    "saved": saved,
                }))
            }
            SpriteAction::ToDestructible { entity_id } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::SpriteExtrudeToDestructible { entity: eid },
                        None,
                    )
                    .map_err(|e| {
                        if e.contains("not found") || e.contains("no SpriteExtrudeComp") {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                let saved = save_if_requested(cli, &state)?;
                let summary = bus
                    .query_cpu(&state, EngineQuery::DestructInspect { entity: eid })
                    .unwrap_or(serde_json::Value::Null);
                Ok(serde_json::json!({
                    "receipt": receipt,
                    "destruct": summary,
                    "saved": saved,
                }))
            }
        },
        _ => unreachable!("routed in dispatch_offline"),
    }
}

#[inline(never)]
fn dispatch_offline_part3(cli: &Cli, bus: &mut CommandBus) -> Result<serde_json::Value, CliErr> {
    match &cli.command {
        Commands::Nav { action } => match action {
            NavAction::Bake { entity, .. } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::NavBake {
                            entity: entity.map(EntityId),
                            edit_persistent: true,
                        },
                        None,
                    )
                    .map_err(|e| {
                        if is_missing_entity_or_component_err(&e) {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                let info = bus
                    .query_cpu(
                        &state,
                        EngineQuery::NavInspect {
                            entity: entity.map(EntityId),
                        },
                    )
                    .map_err(CliErr::internal)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "nav": info, "saved": saved }))
            }
            NavAction::Path {
                entity,
                from,
                to,
                ignore_hazards,
            } => {
                let from_v = parse_vec3_csv(from, "--from")?;
                let to_v = parse_vec3_csv(to, "--to")?;
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::NavFindPath {
                        entity: entity.map(EntityId),
                        from: from_v,
                        to: to_v,
                        avoid_hazards: !*ignore_hazards,
                    },
                )
                .map_err(|e| {
                    if is_missing_entity_or_component_err(&e) {
                        CliErr::not_found(e)
                    } else {
                        CliErr::validation(e)
                    }
                })
            }
            NavAction::Inspect { entity } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::NavInspect {
                        entity: entity.map(EntityId),
                    },
                )
                .map_err(|e| {
                    if is_missing_entity_or_component_err(&e) {
                        CliErr::not_found(e)
                    } else {
                        CliErr::validation(e)
                    }
                })
            }
            NavAction::SetGoal {
                entity_id,
                mode,
                pos,
                target,
                waypoints,
                loop_patrol,
                wait,
                repath_dist,
                ..
            } => {
                let goal = build_cli_nav_goal(
                    mode,
                    pos.as_deref(),
                    *target,
                    waypoints.as_deref(),
                    *loop_patrol,
                    *wait,
                    *repath_dist,
                )?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::NavSetGoal {
                            entity: EntityId(*entity_id),
                            goal,
                            edit_persistent: true,
                        },
                        None,
                    )
                    .map_err(|e| {
                        if e.contains("not found") || e.contains("has no NavAgentComp") {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
            }
        },
        Commands::Char { action } => match action {
            CharAction::Move {
                entity_id,
                dx,
                dz,
                jump,
                sprint,
                duration,
                step_frames,
            } => {
                validate_cli_char_move(*dx, *dz, *duration, *step_frames)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let eid = EntityId(*entity_id);
                let e = state
                    .world
                    .hecs_entity(eid)
                    .ok_or_else(|| CliErr::not_found(format!("Entity {} not found", eid.0)))?;
                let mut cc = state
                    .world
                    .ecs
                    .get::<&CharacterControllerComp>(e)
                    .map(|c| (*c).clone())
                    .map_err(|_| {
                        CliErr::not_found(format!("Entity {} has no CharacterControllerComp", eid.0))
                    })?;
                let (mut cur_pos, mut cur_yaw) = state
                    .world
                    .ecs
                    .get::<&Transform>(e)
                    .map(|t| (t.pos, t.rot_deg[1]))
                    .unwrap_or(([0.0; 3], 0.0));
                let cw = build_gameplay_collision_world(&state.world);
                let dt = 1.0 / 60.0;
                let frames = if *step_frames > 0 {
                    *step_frames
                } else if let Some(dur) = *duration {
                    ((dur / dt).round() as u32).clamp(1, 1800)
                } else {
                    1
                };
                for f in 0..frames {
                    let hold_j = *jump && cc.runtime.velocity[1] >= 0.0;
                    let out = step_character_controller(
                        &mut cc,
                        cur_pos,
                        cur_yaw,
                        &cw,
                        &CharacterStepInput {
                            dt,
                            wish_move_xz: [dx.clamp(-1.0, 1.0), dz.clamp(-1.0, 1.0)],
                            jump_pressed: *jump && f == 0,
                            jump_held: hold_j,
                            sprint: *sprint,
                            ignore_entity_id: Some(eid.0),
                            ..Default::default()
                        },
                    );
                    cur_pos = out.new_pos;
                    if let Some(y) = out.new_yaw_deg {
                        cur_yaw = y;
                    }
                }
                if let Ok(mut tr) = state.world.ecs.get::<&mut Transform>(e) {
                    tr.pos = cur_pos;
                    tr.rot_deg[1] = cur_yaw;
                }
                if let Ok(mut live_cc) = state.world.ecs.get::<&mut CharacterControllerComp>(e) {
                    *live_cc = cc;
                }
                state.world.rebuild_children_and_transforms();
                let saved = save_if_requested(cli, &state)?;
                let info = bus
                    .query_cpu(&state, EngineQuery::CharInspect { entity: eid })
                    .map_err(CliErr::internal)?;
                Ok(serde_json::json!({
                    "frames_stepped": frames,
                    "character": info,
                    "saved": saved,
                }))
            }
            CharAction::Teleport {
                entity_id,
                pos,
                ..
            } => {
                let pos_v = parse_vec3_csv(pos, "--pos")?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let (receipt, _) = bus
                    .execute(
                        &mut state,
                        CommandSource::Cli,
                        EngineCommand::CharTeleport {
                            entity: EntityId(*entity_id),
                            pos: pos_v,
                            edit_persistent: true,
                        },
                        None,
                    )
                    .map_err(|e| {
                        if e.contains("not found") {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({ "receipt": receipt, "saved": saved }))
            }
            CharAction::Inspect { entity_id } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::CharInspect {
                        entity: EntityId(*entity_id),
                    },
                )
                .map_err(|e| {
                    if e.contains("not found") || e.contains("has no CharacterControllerComp") {
                        CliErr::not_found(e)
                    } else {
                        CliErr::validation(e)
                    }
                })
            }
        },
        Commands::Trigger { action } => match action {
            TriggerAction::List => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(&state, EngineQuery::TriggerInspect { entity: None })
                    .map_err(CliErr::internal)
            }
            TriggerAction::Inspect { entity } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                bus.query_cpu(
                    &state,
                    EngineQuery::TriggerInspect {
                        entity: entity.map(EntityId),
                    },
                )
                .map_err(|e| {
                    if e.contains("not found") || e.contains("has no TriggerVolumeComp") {
                        CliErr::not_found(e)
                    } else {
                        CliErr::validation(e)
                    }
                })
            }
        },
        Commands::Audio { action } => match action {
            AudioAction::Status => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let mut audio =
                    AudioEngine::new(AudioBackendKind::Auto, AudioDriverMode::CaptureOffline);
                engine_runtime::audio::sync_audio_bank_for_play(&mut state.world, &mut audio);
                let scene_info = bus
                    .query_cpu(&state, EngineQuery::AudioInspect)
                    .unwrap_or(serde_json::Value::Null);
                let mut val = serde_json::to_value(audio.inspect_snapshot())
                    .map_err(|e| CliErr::internal(e.to_string()))?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("scene".to_string(), scene_info);
                }
                Ok(val)
            }
            AudioAction::Buses => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let mut audio =
                    AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
                engine_runtime::audio::sync_audio_bank_for_play(&mut state.world, &mut audio);
                let snap = audio.inspect_snapshot();
                Ok(serde_json::json!({
                    "active_backend": snap.active_backend,
                    "mix_rate": snap.mix_rate,
                    "buses": snap.buses,
                }))
            }
            AudioAction::BusSet {
                bus: bus_name,
                volume_db,
                mute,
                solo,
                bypass_fx,
            } => {
                validate_cli_audio_bus_set(bus_name, *volume_db)?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let b_trim = bus_name.trim();
                let bank_id = find_scene_audio_bank_entity(&state.world);
                let updated_bus = if let Some(bid) = bank_id {
                    let e = state
                        .world
                        .hecs_entity(bid)
                        .ok_or_else(|| CliErr::not_found(format!("Entity {} not found", bid.0)))?;
                    let mut bank = state
                        .world
                        .ecs
                        .get::<&AudioBankComp>(e)
                        .map(|b| (*b).clone())
                        .map_err(|_| CliErr::not_found("AudioBankComp missing"))?;
                    let bdef = bank.bus_layout.find_bus_mut(b_trim).ok_or_else(|| {
                        CliErr::not_found(format!("Audio bus '{b_trim}' not found"))
                    })?;
                    if let Some(v) = *volume_db {
                        bdef.volume_db = v.clamp(-80.0, 12.0);
                    }
                    if let Some(m) = *mute {
                        bdef.mute = m;
                    }
                    if let Some(s) = *solo {
                        bdef.solo = s;
                    }
                    if let Some(bp) = *bypass_fx {
                        bdef.bypass_fx = bp;
                    }
                    let snapshot = bdef.clone();
                    bank.sanitize();
                    let _ = bus
                        .execute(
                            &mut state,
                            CommandSource::Cli,
                            EngineCommand::PatchEntity {
                                id: bid,
                                patch: EntityPatch::default().with_set("audio_bank", &bank),
                            },
                            None,
                        )
                        .map_err(CliErr::internal)?;
                    snapshot
                } else {
                    let mut layout = AudioBusLayout::default();
                    let bdef = layout.find_bus_mut(b_trim).ok_or_else(|| {
                        CliErr::not_found(format!("Audio bus '{b_trim}' not found"))
                    })?;
                    if let Some(v) = *volume_db {
                        bdef.volume_db = v.clamp(-80.0, 12.0);
                    }
                    if let Some(m) = *mute {
                        bdef.mute = m;
                    }
                    if let Some(s) = *solo {
                        bdef.solo = s;
                    }
                    if let Some(bp) = *bypass_fx {
                        bdef.bypass_fx = bp;
                    }
                    bdef.clone()
                };
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({
                    "bus": updated_bus,
                    "saved": saved,
                }))
            }
            AudioAction::Play {
                event,
                entity,
                pos,
                step_frames,
            } => {
                if event.trim().is_empty() {
                    return Err(CliErr::validation("Audio event name cannot be empty"));
                }
                if *step_frames > 3600 {
                    return Err(CliErr::validation(
                        "--step-frames must be <= 3600 (60s @ 60Hz)",
                    ));
                }
                let mut pos_v = match pos.as_deref() {
                    Some(raw) => Some(parse_vec3_csv(raw, "--pos")?),
                    None => None,
                };
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                state.world.rebuild_children_and_transforms();
                if let Some(eid) = *entity {
                    let e = state
                        .world
                        .hecs_entity(EntityId(eid))
                        .ok_or_else(|| CliErr::not_found(format!("Entity {eid} not found")))?;
                    if pos_v.is_none() {
                        pos_v = state
                            .world
                            .ecs
                            .get::<&GlobalTransform>(e)
                            .ok()
                            .map(|g| g.0.w_axis.truncate().to_array())
                            .or_else(|| {
                                state
                                    .world
                                    .ecs
                                    .get::<&Transform>(e)
                                    .ok()
                                    .map(|t| t.pos)
                            });
                    }
                }
                let mut audio =
                    AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
                engine_runtime::audio::sync_audio_bank_for_play(&mut state.world, &mut audio);
                if audio.backend_preference != AudioBackendKind::Null {
                    audio.select_backend(AudioBackendKind::Native, "", false, 24024);
                }
                // Sync scene listener pose once before posting 3D event, then clear pre-event silence
                let dt = 1.0 / 60.0;
                engine_runtime::audio::step_play_audio_tick(
                    &mut state.world,
                    &mut audio,
                    &state.camera,
                    dt,
                );
                audio.take_captured_frames();

                let spatial = pos_v.map(|p| VoiceSpatialParams {
                    is_3d: true,
                    transform: engine_audio::AudioTransform3D {
                        pos: p,
                        ..Default::default()
                    },
                    ..Default::default()
                });
                let pid = audio
                    .post_event(event.trim(), *entity, spatial)
                    .map_err(|e| {
                        if e.contains("no Native event_map entry") {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                let frames_to_step = (*step_frames).max(6);
                let mut captured = Vec::new();
                for _ in 0..frames_to_step {
                    engine_runtime::audio::step_play_audio_tick(
                        &mut state.world,
                        &mut audio,
                        &state.camera,
                        dt,
                    );
                    captured.extend(audio.take_captured_frames());
                }
                let metrics = measure_energy(&captured);
                let snap = audio.inspect_snapshot();
                Ok(serde_json::json!({
                    "event": event.trim(),
                    "playing_id": pid.0,
                    "stepped_frames": frames_to_step,
                    "sample_count": captured.len(),
                    "rms_db": linear_to_db(metrics.rms_total),
                    "peak_db": linear_to_db(metrics.peak),
                    "active_voices": snap.active_voice_count,
                    "recent_events": snap.recent_events,
                }))
            }
            AudioAction::Stop => {
                let mut audio =
                    AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
                audio.stop_all();
                Ok(serde_json::json!({
                    "stopped": true,
                    "active_voices": 0,
                }))
            }
            AudioAction::Rtpc {
                name,
                value,
                entity,
            } => {
                if name.trim().is_empty() {
                    return Err(CliErr::validation("RTPC name cannot be empty"));
                }
                if !value.is_finite() {
                    return Err(CliErr::validation("RTPC value must be a finite number"));
                }
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                if let Some(eid) = *entity {
                    let e = state
                        .world
                        .hecs_entity(EntityId(eid))
                        .ok_or_else(|| CliErr::not_found(format!("Entity {eid} not found")))?;
                    if let Ok(mut src) = state
                        .world
                        .ecs
                        .get::<&mut AudioSourceComp>(e)
                    {
                        src.wwise_rtpcs.insert(name.trim().to_string(), *value);
                        src.sanitize();
                    }
                }
                let mut audio =
                    AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
                audio
                    .set_rtpc(name.trim(), *value, *entity)
                    .map_err(CliErr::validation)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({
                    "name": name.trim(),
                    "value": value,
                    "entity": entity,
                    "saved": saved,
                }))
            }
            AudioAction::Switch {
                group,
                state: sw_state,
                entity,
            } => {
                if group.trim().is_empty() || sw_state.trim().is_empty() {
                    return Err(CliErr::validation(
                        "Switch group and state cannot be empty",
                    ));
                }
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let e = state
                    .world
                    .hecs_entity(EntityId(*entity))
                    .ok_or_else(|| CliErr::not_found(format!("Entity {entity} not found")))?;
                if let Ok(mut src) = state
                    .world
                    .ecs
                    .get::<&mut AudioSourceComp>(e)
                {
                    src.wwise_switches
                        .insert(group.trim().to_string(), sw_state.trim().to_string());
                }
                let mut audio =
                    AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
                audio
                    .set_switch(group.trim(), sw_state.trim(), *entity)
                    .map_err(CliErr::validation)?;
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({
                    "group": group.trim(),
                    "state": sw_state.trim(),
                    "entity": entity,
                    "saved": saved,
                }))
            }
            AudioAction::State {
                group,
                state: st_val,
            } => {
                if group.trim().is_empty() || st_val.trim().is_empty() {
                    return Err(CliErr::validation(
                        "State group and value cannot be empty",
                    ));
                }
                let mut audio =
                    AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
                audio
                    .set_state(group.trim(), st_val.trim())
                    .map_err(CliErr::validation)?;
                Ok(serde_json::json!({
                    "group": group.trim(),
                    "state": st_val.trim(),
                    "global_states": audio.global_states,
                }))
            }
            AudioAction::Bank { action } => match action {
                AudioBankAction::Load { name } => {
                    if name.trim().is_empty() {
                        return Err(CliErr::validation("SoundBank name cannot be empty"));
                    }
                    let mut state =
                        load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                    if let Some(bid) = find_scene_audio_bank_entity(&state.world) {
                        if let Some(e) = state.world.hecs_entity(bid) {
                            if let Ok(mut bank) = state
                                .world
                                .ecs
                                .get::<&mut AudioBankComp>(e)
                            {
                                if !bank
                                    .preload_banks
                                    .iter()
                                    .any(|b| b.eq_ignore_ascii_case(name.trim()))
                                {
                                    bank.preload_banks.push(name.trim().to_string());
                                }
                                bank.sanitize();
                            }
                        }
                    }
                    let mut audio = AudioEngine::new(
                        AudioBackendKind::Native,
                        AudioDriverMode::CaptureOffline,
                    );
                    engine_runtime::audio::sync_audio_bank_for_play(&mut state.world, &mut audio);
                    audio.load_bank(name.trim()).map_err(CliErr::validation)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({
                        "loaded": name.trim(),
                        "loaded_banks": audio.loaded_banks,
                        "saved": saved,
                    }))
                }
                AudioBankAction::Unload { name } => {
                    if name.trim().is_empty() {
                        return Err(CliErr::validation("SoundBank name cannot be empty"));
                    }
                    let mut state =
                        load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                    if let Some(bid) = find_scene_audio_bank_entity(&state.world) {
                        if let Some(e) = state.world.hecs_entity(bid) {
                            if let Ok(mut bank) = state
                                .world
                                .ecs
                                .get::<&mut AudioBankComp>(e)
                            {
                                bank.preload_banks
                                    .retain(|b| !b.eq_ignore_ascii_case(name.trim()));
                            }
                        }
                    }
                    let mut audio = AudioEngine::new(
                        AudioBackendKind::Native,
                        AudioDriverMode::CaptureOffline,
                    );
                    engine_runtime::audio::sync_audio_bank_for_play(&mut state.world, &mut audio);
                    audio.unload_bank(name.trim()).map_err(CliErr::validation)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({
                        "unloaded": name.trim(),
                        "loaded_banks": audio.loaded_banks,
                        "saved": saved,
                    }))
                }
                AudioBankAction::Inspect => {
                    let mut state =
                        load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                    let mut audio = AudioEngine::new(
                        AudioBackendKind::Auto,
                        AudioDriverMode::CaptureOffline,
                    );
                    engine_runtime::audio::sync_audio_bank_for_play(&mut state.world, &mut audio);
                    let snap = audio.inspect_snapshot();
                    let scene_info = bus
                        .query_cpu(&state, EngineQuery::AudioInspect)
                        .unwrap_or(serde_json::Value::Null);
                    Ok(serde_json::json!({
                        "active_backend": snap.active_backend,
                        "wwise_bridge_loaded": snap.wwise_bridge_loaded,
                        "loaded_banks": snap.loaded_banks,
                        "scene": scene_info,
                    }))
                }
            },
            AudioAction::Backend { kind } => {
                let backend = parse_cli_audio_backend(kind)?;
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                if let Some(bid) = find_scene_audio_bank_entity(&state.world) {
                    if let Some(e) = state.world.hecs_entity(bid) {
                        if let Ok(mut bank) = state
                            .world
                            .ecs
                            .get::<&mut AudioBankComp>(e)
                        {
                            bank.backend_preference = backend;
                        }
                    }
                }
                let audio = AudioEngine::new(backend, AudioDriverMode::CaptureOffline);
                let snap = audio.inspect_snapshot();
                let saved = save_if_requested(cli, &state)?;
                Ok(serde_json::json!({
                    "preference": backend,
                    "active_backend": snap.active_backend,
                    "wwise_bridge_loaded": snap.wwise_bridge_loaded,
                    "wwise_bridge_path": snap.wwise_bridge_path,
                    "saved": saved,
                }))
            }
            AudioAction::Bounce {
                out,
                frames,
                event,
                viz_png,
            } => {
                validate_cli_audio_bounce(out, *frames, event.as_deref(), viz_png.as_deref())?;
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                state.world.rebuild_children_and_transforms();
                let mut audio =
                    AudioEngine::new(AudioBackendKind::Native, AudioDriverMode::CaptureOffline);
                engine_runtime::audio::sync_audio_bank_for_play(&mut state.world, &mut audio);
                // Preserve explicit Null backend preference; otherwise force Native CaptureOffline so PCM is captured
                if audio.backend_preference != AudioBackendKind::Null {
                    audio.select_backend(AudioBackendKind::Native, "", false, 24024);
                }
                audio.take_captured_frames();

                // Post optional trigger event BEFORE frame 0 (matching live `bounce_audio_wav`)
                if let Some(ev) = event.as_deref() {
                    audio.post_event(ev.trim(), None, None).map_err(|e| {
                        if e.contains("no Native event_map entry") {
                            CliErr::not_found(e)
                        } else {
                            CliErr::validation(e)
                        }
                    })?;
                }

                let mut captured = Vec::with_capacity((*frames as usize) * 800);
                let dt = 1.0 / 60.0;
                for _ in 0..*frames {
                    // `step_play_audio_tick` already drives `audio.tick_frame(dt)` once per frame!
                    engine_runtime::audio::step_play_audio_tick(
                        &mut state.world,
                        &mut audio,
                        &state.camera,
                        dt,
                    );
                    captured.extend(audio.take_captured_frames());
                }
                let mix_rate = audio.mix_rate();
                write_wav_file(out, &captured, mix_rate).map_err(CliErr::internal)?;
                let metrics = measure_energy(&captured);
                let viz_written = if let Some(png_path) = viz_png.as_deref() {
                    let (w, h) = (1024u32, 512u32);
                    let rgba = render_waveform_spectrum_rgba8(
                        &captured,
                        mix_rate,
                        w,
                        h,
                        &[],
                    );
                    engine_render::observability::save_rgba8_png(png_path, w, h, &rgba)
                        .map_err(CliErr::internal)?;
                    Some(png_path.display().to_string())
                } else {
                    None
                };
                let duration_sec = (captured.len() as f64) / (mix_rate.max(1) as f64);
                let out_str = out.display().to_string();
                Ok(serde_json::json!({
                    "out": out_str,
                    "wav": out.display().to_string(),
                    "viz_png": viz_written,
                    "frames": frames,
                    "sample_rate": mix_rate,
                    "sample_frames": captured.len(),
                    "samples": captured.len(),
                    "duration_sec": duration_sec,
                    "duration_seconds": duration_sec,
                    "rms_db": linear_to_db(metrics.rms_total),
                    "peak_db": linear_to_db(metrics.peak),
                    "rms_left": metrics.rms_left,
                    "rms_right": metrics.rms_right,
                    "rms_total": metrics.rms_total,
                    "peak": metrics.peak,
                    "high_freq_rms": metrics.high_freq_rms,
                }))
            }
            AudioAction::Wwise { action } => match action {
                WwiseAction::Info => Ok(build_wwise_info_json(None)),
                WwiseAction::ParseManifest { path } => parse_cli_wwise_manifest(path),
                WwiseAction::Waapi {
                    endpoint,
                    uri,
                    args_json,
                } => run_cli_waapi(endpoint, uri, args_json),
            },
        },
        Commands::Init {
            name,
            dir,
            template,
        } => project_cmds::run_init(name, dir.as_deref(), *template).map_err(CliErr::validation),
        Commands::Doctor { strict } => {
            project_cmds::run_doctor_with_opts(cli.project.as_deref(), *strict)
                .map_err(CliErr::internal)
        }
        Commands::Pack {
            action,
            out,
            pack_mode,
            no_cache,
        } => {
            if let Some(act) = action {
                build_cmds::run_pack_action(cli.project.as_deref(), act).map_err(CliErr::internal)
            } else if pack_mode.is_some() || *no_cache {
                build_cmds::run_smart_pack(
                    cli.project.as_deref(),
                    out,
                    pack_mode.map(|m| m.to_pack_mode()),
                    *no_cache,
                )
                .map_err(CliErr::internal)
            } else {
                project_cmds::run_pack(cli.project.as_deref(), out).map_err(CliErr::internal)
            }
        }
        Commands::Build {
            target,
            preset_name,
            out_dir,
            templates_dir,
            dev,
            embed_pak,
            pack_mode,
            chunk_by_scene,
            dry_run,
            no_cache,
            auto_bake_splats,
            refine_spxl,
            report,
        } => build_cmds::run_build(
            cli.project.as_deref(),
            *target,
            preset_name.as_deref(),
            out_dir.as_deref(),
            templates_dir.as_deref(),
            *dev,
            *embed_pak,
            build_cmds::BuildExtraOptions {
                pack_mode_override: pack_mode.map(|m| m.to_pack_mode()),
                chunk_by_scene: *chunk_by_scene,
                dry_run: *dry_run,
                no_cache: *no_cache,
                auto_bake_splats: *auto_bake_splats,
                refine_spxl: *refine_spxl,
                report_path: report.clone(),
            },
        )
        .map_err(CliErr::internal),
        Commands::Serve {
            dir,
            host,
            port,
            coop_coep,
        } => build_cmds::run_serve(dir, host, *port, *coop_coep).map_err(CliErr::internal),
        Commands::Templates { action } => {
            build_cmds::run_templates(cli.project.as_deref(), action).map_err(CliErr::internal)
        }
        Commands::Run {
            pak,
            scene_uri,
            dev_ipc,
        } => project_cmds::run_launch_player(
            cli.project.as_deref(),
            pak.as_deref(),
            scene_uri.as_deref(),
            *dev_ipc,
        )
        .map_err(CliErr::internal),
        Commands::Studio { scene_uri } => project_cmds::run_launch_studio(
            cli.project.as_deref(),
            scene_uri.as_deref(),
        )
        .map_err(CliErr::internal),
        Commands::Ui { action } => {
            let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
            match action {
                UiAction::Inspect { entity } => {
                    Ok(sdk_cmds::run_ui_inspect_offline(&state.world, *entity))
                }
                UiAction::Click { node_id } => {
                    sdk_cmds::run_ui_click_offline(&state.world, node_id)
                        .map_err(CliErr::not_found)
                }
                UiAction::SetText { node_id, text } => {
                    let res = sdk_cmds::run_ui_set_text_offline(&mut state.world, node_id, text)
                        .map_err(CliErr::not_found)?;
                    let saved = save_if_requested(cli, &state)?;
                    Ok(serde_json::json!({ "updated": res, "saved": saved }))
                }
            }
        }
        Commands::Input { action } => match action {
            InputAction::Validate { file } => {
                let text = std::fs::read_to_string(file)
                    .map_err(|e| CliErr::not_found(format!("Failed to read '{}': {e}", file.display())))?;
                let asset = engine_input::InputConfigAsset::from_ron_or_json(&text)
                    .map_err(CliErr::validation)?;
                let errs = asset.validate();
                if !errs.is_empty() {
                    return Err(CliErr::validation(format!(
                        "Input asset validation failed ({} error(s)): {}",
                        errs.len(),
                        errs.join("; ")
                    )));
                }
                Ok(serde_json::json!({
                    "valid": true,
                    "file": file.display().to_string(),
                    "actions": asset.actions.len(),
                    "contexts": asset.contexts.len(),
                    "control_schemes": asset.control_schemes.len(),
                }))
            }
            InputAction::InitAsset { out } => {
                let asset = engine_input::InputConfigAsset::standard_gameplay_preset();
                let ron_text = asset.to_ron_pretty().map_err(CliErr::internal)?;
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| CliErr::internal(format!("mkdir failed: {e}")))?;
                    }
                }
                std::fs::write(out, ron_text)
                    .map_err(|e| CliErr::internal(format!("write failed: {e}")))?;
                Ok(serde_json::json!({
                    "created": out.display().to_string(),
                    "actions": asset.actions.len(),
                    "contexts": asset.contexts.len(),
                }))
            }
            InputAction::Inspect { player, file } => {
                let asset = if let Some(p) = file {
                    let text = std::fs::read_to_string(p)
                        .map_err(|e| CliErr::not_found(format!("Failed to read '{}': {e}", p.display())))?;
                    engine_input::InputConfigAsset::from_ron_or_json(&text)
                        .map_err(CliErr::validation)?
                } else {
                    engine_input::InputConfigAsset::standard_gameplay_preset()
                };
                let eng = engine_input::EnhancedInputEngine::new_headless(asset);
                Ok(eng.inspect_json(*player))
            }
            _ => Err(CliErr::validation(
                "Live `splax input` injection/replay subcommands require `--attach auto` on a running Studio or Player instance (offline subcommands: `validate`, `init-asset`, `inspect`)",
            )),
        },
        Commands::Prefab { action } => match action {
            PrefabAction::Inspect { path } => {
                if !path.exists() {
                    return Err(CliErr::not_found(format!(
                        "Prefab file not found: {}",
                        path.display()
                    )));
                }
                sdk_cmds::run_prefab_inspect(path).map_err(CliErr::validation)
            }
            PrefabAction::Create { entity_id, out } => {
                let state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let mut bp = state
                    .world
                    .export_blueprint(EntityId(*entity_id))
                    .ok_or_else(|| CliErr::not_found(format!("Entity {entity_id} not found")))?;
                bp.id = None;
                if let Some(parent) = out.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                let is_json = out
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("json"))
                    .unwrap_or(false);
                let text = if is_json {
                    serde_json::to_string_pretty(&bp)
                        .map_err(|e| CliErr::internal(format!("JSON encode error: {e}")))?
                } else {
                    ron::ser::to_string_pretty(&bp, ron::ser::PrettyConfig::default())
                        .map_err(|e| CliErr::internal(format!("RON encode error: {e}")))?
                };
                std::fs::write(out, text)
                    .map_err(|e| CliErr::internal(format!("Write '{}': {e}", out.display())))?;
                Ok(serde_json::json!({
                    "prefab_path": out.display().to_string(),
                    "entity_id": entity_id,
                    "name": bp.name,
                }))
            }
            PrefabAction::Instantiate { path, name, x, y, z } => {
                let mut state = load_offline_state(cli.scene.as_deref(), cli.preset.as_deref())?;
                let text = if path.starts_with("res://") {
                    let ctx = engine_vfs::ProjectContext::discover(cli.project.as_deref())
                        .map_err(CliErr::not_found)?;
                    ctx.vfs
                        .read_res_string(path)
                        .map_err(CliErr::not_found)?
                } else {
                    std::fs::read_to_string(path)
                        .map_err(|e| CliErr::not_found(format!("Read prefab '{path}': {e}")))?
                };
                let mut bp: EntityBlueprint = ron::from_str(&text)
                    .or_else(|_| serde_json::from_str(&text))
                    .map_err(|e| CliErr::validation(format!("Invalid prefab '{path}': {e}")))?;
                bp.id = None;
                if let Some(n) = name {
                    bp.name = n.clone();
                }
                bp.transform.pos = [*x, *y, *z];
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
        },
        Commands::Save { action } => match action {
            SaveAction::Inspect => {
                sdk_cmds::run_save_inspect(cli.project.as_deref()).map_err(CliErr::internal)
            }
            SaveAction::Clear { key, all } => {
                sdk_cmds::run_save_clear(cli.project.as_deref(), key.as_deref(), *all)
                    .map_err(CliErr::validation)
            }
        },
        _ => unreachable!("handled in dispatch_offline"),
    }
}

fn parse_vec3_csv(raw: &str, label: &str) -> Result<[f32; 3], CliErr> {
    let parts: Vec<&str> = raw.split(',').map(|s| s.trim()).collect();
    if parts.len() != 3 {
        return Err(CliErr::validation(format!(
            "Expected '{label}' as 'X,Y,Z', got '{raw}'"
        )));
    }
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let v: f32 = parts[i]
            .parse()
            .map_err(|_| CliErr::validation(format!("Invalid float in {label}: '{raw}'")))?;
        if !v.is_finite() {
            return Err(CliErr::validation(format!("{label} must be finite: '{raw}'")));
        }
        out[i] = v;
    }
    Ok(out)
}

fn parse_rgb_csv(raw: &str, label: &str) -> Result<[u8; 3], CliErr> {
    let parts: Vec<&str> = raw.split(',').map(|s| s.trim()).collect();
    if parts.len() != 3 {
        return Err(CliErr::validation(format!(
            "Expected '{label}' as 'R,G,B' (0..255), got '{raw}'"
        )));
    }
    let mut out = [0u8; 3];
    for i in 0..3 {
        out[i] = parts[i]
            .parse()
            .map_err(|_| CliErr::validation(format!("Invalid u8 in {label}: '{raw}'")))?;
    }
    Ok(out)
}

fn parse_cli_paint_blend(raw: &str) -> Result<PaintBlendMode, CliErr> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mix" => Ok(PaintBlendMode::Mix),
        "replace" => Ok(PaintBlendMode::Replace),
        "multiply" | "mul" => Ok(PaintBlendMode::Multiply),
        "add" | "additive" => Ok(PaintBlendMode::Add),
        "erase" | "eraser" => Ok(PaintBlendMode::Erase),
        other => Err(CliErr::validation(format!(
            "Unknown paint blend '{other}'. Expected: mix|replace|multiply|add|erase"
        ))),
    }
}

fn parse_cli_paint_falloff(raw: &str) -> Result<PaintFalloff, CliErr> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "soft" => Ok(PaintFalloff::Soft),
        "hard" => Ok(PaintFalloff::Hard),
        "dither" | "pixel_dither" | "bayer" => Ok(PaintFalloff::PixelDither),
        other => Err(CliErr::validation(format!(
            "Unknown paint falloff '{other}'. Expected: soft|hard|dither"
        ))),
    }
}

fn parse_cli_footprint_opt(raw: Option<&str>) -> Result<Option<FootprintShape>, CliErr> {
    let Some(s) = raw else {
        return Ok(None);
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "disc" | "hard_disc" | "harddisc" => Ok(Some(FootprintShape::HardDisc)),
        "square" => Ok(Some(FootprintShape::Square)),
        "diamond" => Ok(Some(FootprintShape::Diamond)),
        "star" => Ok(Some(FootprintShape::Star)),
        "chip" => Ok(Some(FootprintShape::Chip)),
        "soft" | "soft_gaussian" | "gaussian" => Ok(Some(FootprintShape::SoftGaussian)),
        other => Err(CliErr::validation(format!(
            "Unknown footprint '{other}'. Expected: disc|square|diamond|star|chip|soft"
        ))),
    }
}

fn parse_cli_sdf_axis(raw: &str) -> Result<SdfAxis, CliErr> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "x" => Ok(SdfAxis::X),
        "y" => Ok(SdfAxis::Y),
        "z" => Ok(SdfAxis::Z),
        other => Err(CliErr::validation(format!(
            "Unknown axis '{other}'. Expected: x|y|z"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cli_paint_stroke(
    pos: &str,
    normal: &str,
    radius: f32,
    color: &str,
    opacity: f32,
    hardness: f32,
    blend: &str,
    falloff: &str,
    slot: Option<u8>,
    footprint: Option<&str>,
    ramp: Option<u8>,
    normal_cone: f32,
) -> Result<PaintOp, CliErr> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(CliErr::validation("--radius must be finite and > 0"));
    }
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(CliErr::validation("--opacity must be in 0..=1"));
    }
    if !hardness.is_finite() || !(0.0..=1.0).contains(&hardness) {
        return Err(CliErr::validation("--hardness must be in 0..=1"));
    }
    if !normal_cone.is_finite() || !(-1.0..=1.0).contains(&normal_cone) {
        return Err(CliErr::validation("--normal-cone must be in -1..=1"));
    }
    let n = parse_vec3_csv(normal, "--normal")?;
    let rgb = parse_rgb_csv(color, "--color")?;
    let blend_mode = parse_cli_paint_blend(blend)?;
    let falloff_mode = parse_cli_paint_falloff(falloff)?;
    let fp = parse_cli_footprint_opt(footprint)?;
    let mut dabs = Vec::new();
    for seg in pos.split(';') {
        let trimmed = seg.trim();
        if trimmed.is_empty() {
            continue;
        }
        dabs.push(PaintDab {
            pos: parse_vec3_csv(trimmed, "--pos")?,
            normal: n,
            radius,
        });
    }
    if dabs.is_empty() {
        return Err(CliErr::validation("--pos must specify at least 1 'X,Y,Z' point"));
    }
    Ok(PaintOp::Stroke {
        dabs,
        style: PaintStrokeStyle {
            color: rgb,
            opacity,
            hardness,
            blend: blend_mode,
            falloff: falloff_mode,
            ramp_id: ramp.map(|r| r.min(15)),
            footprint: fp,
            material_slot: slot,
            normal_cone_cos: normal_cone,
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn build_cli_paint_decal(
    pos: &str,
    stamp: Option<&str>,
    image: Option<&Path>,
    right: &str,
    up: &str,
    forward: &str,
    extents: &str,
    tint: &str,
    opacity: f32,
    blend: &str,
    slot: Option<u8>,
    footprint: Option<&str>,
    ramp: Option<u8>,
    normal_fade: f32,
    bilinear: bool,
) -> Result<PaintOp, CliErr> {
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(CliErr::validation("--opacity must be in 0..=1"));
    }
    if !normal_fade.is_finite() || !(-1.0..=1.0).contains(&normal_fade) {
        return Err(CliErr::validation("--normal-fade must be in -1..=1"));
    }
    let origin = parse_vec3_csv(pos, "--pos")?;
    let ax_r = parse_vec3_csv(right, "--right")?;
    let ax_u = parse_vec3_csv(up, "--up")?;
    let ax_f = parse_vec3_csv(forward, "--forward")?;
    if ax_r[0] * ax_r[0] + ax_r[1] * ax_r[1] + ax_r[2] * ax_r[2] <= 1e-8
        || ax_u[0] * ax_u[0] + ax_u[1] * ax_u[1] + ax_u[2] * ax_u[2] <= 1e-8
        || ax_f[0] * ax_f[0] + ax_f[1] * ax_f[1] + ax_f[2] * ax_f[2] <= 1e-8
    {
        return Err(CliErr::validation(
            "--right, --up, and --forward must all be non-zero vectors",
        ));
    }
    let he = parse_vec3_csv(extents, "--extents")?;
    if !he.iter().all(|&v| v > 0.0) {
        return Err(CliErr::validation("--extents components must all be > 0"));
    }
    let tint_rgb = parse_rgb_csv(tint, "--tint")?;
    let blend_mode = parse_cli_paint_blend(blend)?;
    let fp = parse_cli_footprint_opt(footprint)?;
    let builtin_stamp = match stamp {
        Some(s) => Some(BuiltInStamp::from_str_name(s).ok_or_else(|| {
            CliErr::validation(format!(
                "Unknown decal stamp '{s}'. Expected: star|rune|skull|heart|crack|moss|target|stripe"
            ))
        })?),
        None => None,
    };
    let source_uri = if let Some(img) = image {
        if !img.exists() {
            return Err(CliErr::not_found(format!(
                "Decal image not found: {}",
                img.display()
            )));
        }
        Some(img.to_string_lossy().replace('\\', "/"))
    } else {
        None
    };
    if builtin_stamp.is_none() && source_uri.is_none() {
        return Err(CliErr::validation(
            "Provide either --stamp <name> or --image <path.png> for paint decal",
        ));
    }
    Ok(PaintOp::ProjectionDecal {
        origin,
        right: ax_r,
        up: ax_u,
        forward: ax_f,
        half_extents: he,
        normal_fade_cos: normal_fade,
        source_uri,
        builtin_stamp,
        tint: tint_rgb,
        opacity,
        blend: blend_mode,
        pixel_nearest: !bilinear,
        ramp_id: ramp.map(|r| r.min(15)),
        footprint: fp,
        material_slot: slot,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_cli_paint_coat(
    axis: &str,
    min_dot: f32,
    max_dot: f32,
    min_y: Option<f32>,
    max_y: Option<f32>,
    color: &str,
    opacity: f32,
    noise: f32,
    seed: u32,
    slot: Option<u8>,
    footprint: Option<&str>,
    ramp: Option<u8>,
) -> Result<PaintOp, CliErr> {
    if !min_dot.is_finite() || !max_dot.is_finite() || min_dot > max_dot {
        return Err(CliErr::validation("--min-dot and --max-dot must be finite with min_dot <= max_dot"));
    }
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(CliErr::validation("--opacity must be in 0..=1"));
    }
    if !noise.is_finite() || !(0.0..=1.0).contains(&noise) {
        return Err(CliErr::validation("--noise must be in 0..=1"));
    }
    if min_y.is_some_and(|v| !v.is_finite()) || max_y.is_some_and(|v| !v.is_finite()) {
        return Err(CliErr::validation("--min-y / --max-y must be finite"));
    }
    if let (Some(lo), Some(hi)) = (min_y, max_y) {
        if lo > hi {
            return Err(CliErr::validation("--min-y must be <= --max-y"));
        }
    }
    let ax = parse_vec3_csv(axis, "--axis")?;
    if ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2] <= 1e-8 {
        return Err(CliErr::validation("--axis must be a non-zero vector"));
    }
    let rgb = parse_rgb_csv(color, "--color")?;
    let fp = parse_cli_footprint_opt(footprint)?;
    Ok(PaintOp::SurfaceCoat {
        axis: ax,
        min_dot,
        max_dot,
        min_y,
        max_y,
        color: rgb,
        opacity,
        noise_strength: noise,
        seed,
        ramp_id: ramp.map(|r| r.min(15)),
        footprint: fp,
        material_slot: slot,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_cli_sdf_modifier(
    kind: &str,
    axis: &str,
    strength: f32,
    thickness: f32,
    radius: f32,
    offset: &str,
    axes: &str,
    spacing: &str,
    count: &str,
    amplitude: f32,
    frequency: f32,
    octaves: u8,
    seed: u32,
) -> Result<SdfModifier, CliErr> {
    if !strength.is_finite()
        || !thickness.is_finite()
        || !radius.is_finite()
        || !amplitude.is_finite()
        || !frequency.is_finite()
    {
        return Err(CliErr::validation("Modifier numeric parameters must be finite"));
    }
    match kind.trim().to_ascii_lowercase().as_str() {
        "mirror" => {
            let parts: Vec<&str> = axes.split(',').map(|s| s.trim()).collect();
            if parts.len() != 3 {
                return Err(CliErr::validation("--axes must be 'X,Y,Z' booleans (e.g. true,false,false)"));
            }
            let mut ab = [false; 3];
            for i in 0..3 {
                ab[i] = match parts[i].to_ascii_lowercase().as_str() {
                    "true" | "1" | "t" | "yes" => true,
                    "false" | "0" | "f" | "no" => false,
                    other => {
                        return Err(CliErr::validation(format!(
                            "Invalid boolean '{other}' in --axes"
                        )))
                    }
                };
            }
            Ok(SdfModifier::Mirror {
                axes: ab,
                offset: parse_vec3_csv(offset, "--offset")?,
            })
        }
        "twist" => Ok(SdfModifier::Twist {
            axis: parse_cli_sdf_axis(axis)?,
            strength,
        }),
        "bend" => Ok(SdfModifier::Bend {
            axis: parse_cli_sdf_axis(axis)?,
            curvature: strength,
        }),
        "taper" => Ok(SdfModifier::Taper {
            axis: parse_cli_sdf_axis(axis)?,
            factor: strength,
        }),
        "onion" | "onion_shell" | "shell" => {
            if thickness <= 0.0 {
                return Err(CliErr::validation("--thickness must be > 0"));
            }
            Ok(SdfModifier::OnionShell { thickness })
        }
        "round" => {
            if radius < 0.0 {
                return Err(CliErr::validation("--radius must be >= 0"));
            }
            Ok(SdfModifier::Round { radius })
        }
        "repeat" | "repeat_finite" => {
            let sp = parse_vec3_csv(spacing, "--spacing")?;
            if !sp.iter().all(|&v| v > 0.0) {
                return Err(CliErr::validation("--spacing components must all be > 0"));
            }
            let parts: Vec<&str> = count.split(',').map(|s| s.trim()).collect();
            let cnt = if parts.len() == 3 {
                let mut c = [1u32; 3];
                for i in 0..3 {
                    let v = parts[i]
                        .parse::<u32>()
                        .map_err(|_| CliErr::validation(format!("Invalid count in '{count}'")))?;
                    if v == 0 || v > engine_splat::sdf::MAX_SDF_REPEAT_PER_AXIS {
                        return Err(CliErr::validation(format!(
                            "Repeat --count components must be in 1..={}",
                            engine_splat::sdf::MAX_SDF_REPEAT_PER_AXIS
                        )));
                    }
                    c[i] = v;
                }
                c
            } else if parts.len() == 1 {
                let n = parts[0]
                    .parse::<u32>()
                    .map_err(|_| CliErr::validation(format!("Invalid count '{count}'")))?;
                if n == 0 || n > engine_splat::sdf::MAX_SDF_REPEAT_PER_AXIS {
                    return Err(CliErr::validation(format!(
                        "Repeat --count must be in 1..={}",
                        engine_splat::sdf::MAX_SDF_REPEAT_PER_AXIS
                    )));
                }
                [n, 1, 1]
            } else {
                return Err(CliErr::validation("--count for repeat must be 'N' or 'CX,CY,CZ'"));
            };
            Ok(SdfModifier::RepeatFinite {
                spacing: sp,
                count: cnt,
            })
        }
        "radial" | "radial_array" => {
            let n = count
                .trim()
                .parse::<u32>()
                .map_err(|_| CliErr::validation(format!("Invalid radial --count '{count}'")))?;
            if n == 0 || n > engine_splat::sdf::MAX_SDF_RADIAL_COUNT {
                return Err(CliErr::validation(format!(
                    "Radial --count must be in 1..={}",
                    engine_splat::sdf::MAX_SDF_RADIAL_COUNT
                )));
            }
            Ok(SdfModifier::RadialArray {
                axis: parse_cli_sdf_axis(axis)?,
                count: n,
                radius_offset: radius,
            })
        }
        "noise" | "displace" | "displace_noise" => {
            if amplitude < 0.0 {
                return Err(CliErr::validation("--amplitude must be >= 0"));
            }
            if frequency <= 0.0 {
                return Err(CliErr::validation("--frequency must be > 0"));
            }
            if octaves == 0 || octaves > 5 {
                return Err(CliErr::validation("--octaves must be in 1..=5"));
            }
            Ok(SdfModifier::DisplaceNoise {
                amplitude,
                frequency,
                octaves,
                seed,
            })
        }
        other => Err(CliErr::validation(format!(
            "Unknown SDF modifier kind '{other}'. Expected: mirror|twist|bend|taper|onion|round|repeat|radial|noise"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cli_sprite_extrude(
    image: Option<&Path>,
    builtin: &str,
    profile: &str,
    depth: u8,
    bevel: u8,
    roundness: f32,
    heightmap: Option<&Path>,
    pixel_size: f32,
    alpha_threshold: u8,
    side_darken: f32,
    outline_darken: f32,
    pos: &str,
    rot: &str,
    scale: &str,
) -> Result<(SpriteExtrudeComp, Transform), CliErr> {
    if !pixel_size.is_finite() || pixel_size <= 0.0 {
        return Err(CliErr::validation("--pixel-size must be finite and > 0"));
    }
    if !roundness.is_finite() || roundness <= 0.0 {
        return Err(CliErr::validation("--roundness must be finite and > 0"));
    }
    if !side_darken.is_finite() || !outline_darken.is_finite() {
        return Err(CliErr::validation("--side-darken and --outline-darken must be finite"));
    }
    if depth == 0 || depth > engine_splat::sprite_extrude::MAX_SPRITE_DEPTH {
        return Err(CliErr::validation(format!(
            "--depth must be in 1..={}",
            engine_splat::sprite_extrude::MAX_SPRITE_DEPTH
        )));
    }
    let scale_vec = parse_vec3_csv(scale, "--scale")?;
    if !scale_vec.iter().all(|&v| v > 0.0) {
        return Err(CliErr::validation("--scale components must all be > 0"));
    }
    let builtin_sprite = BuiltInSprite::from_str_name(builtin).ok_or_else(|| {
        CliErr::validation(format!(
            "Unknown built-in sprite '{builtin}'. Expected: sword|shield|potion|heart|key|crystal"
        ))
    })?;
    let source_uri = if let Some(img) = image {
        if !img.exists() {
            return Err(CliErr::not_found(format!(
                "Sprite image not found: {}",
                img.display()
            )));
        }
        Some(img.to_string_lossy().replace('\\', "/"))
    } else {
        None
    };
    let height_uri = if let Some(hm) = heightmap {
        if !hm.exists() {
            return Err(CliErr::not_found(format!(
                "Heightmap image not found: {}",
                hm.display()
            )));
        }
        Some(hm.to_string_lossy().replace('\\', "/"))
    } else {
        None
    };
    let extrude_profile = match profile.trim().to_ascii_lowercase().as_str() {
        "flat" => SpriteExtrudeProfile::Flat { depth_layers: depth },
        "beveled" | "bevel" => SpriteExtrudeProfile::Beveled {
            depth_layers: depth,
            bevel_layers: bevel,
        },
        "inflated" | "inflate" | "edt" => SpriteExtrudeProfile::Inflated {
            max_depth_layers: depth,
            roundness: roundness.clamp(0.1, 2.0),
        },
        "heightmap" | "height" => SpriteExtrudeProfile::Heightmap {
            height_uri,
            max_depth_layers: depth,
            mirror_back: true,
        },
        other => {
            return Err(CliErr::validation(format!(
                "Unknown sprite profile '{other}'. Expected: flat|beveled|inflated|heightmap"
            )))
        }
    };
    let comp = SpriteExtrudeComp {
        source_uri,
        builtin_sprite,
        profile: extrude_profile,
        pixel_size: pixel_size.clamp(0.01, 1.0),
        alpha_threshold,
        side_darken: side_darken.clamp(0.35, 1.0),
        outline_darken: outline_darken.clamp(0.0, 0.6),
        ..Default::default()
    };
    let tr = Transform {
        pos: parse_vec3_csv(pos, "--pos")?,
        rot_deg: parse_vec3_csv(rot, "--rot")?,
        scale: scale_vec,
    };
    Ok((comp, tr))
}

fn parse_xz_pair(raw: &str) -> Result<[f32; 2], CliErr> {
    let parts: Vec<&str> = raw.split(',').map(|s| s.trim()).collect();
    if parts.len() != 2 {
        return Err(CliErr::validation(format!(
            "Expected 'X,Z' coordinate pair, got '{raw}'"
        )));
    }
    let x: f32 = parts[0]
        .parse()
        .map_err(|_| CliErr::validation(format!("Invalid X float in '{raw}'")))?;
    let z: f32 = parts[1]
        .parse()
        .map_err(|_| CliErr::validation(format!("Invalid Z float in '{raw}'")))?;
    if !x.is_finite() || !z.is_finite() {
        return Err(CliErr::validation(format!(
            "Coordinates must be finite numbers, got '{raw}'"
        )));
    }
    Ok([x, z])
}

fn parse_cli_terrain_brush_kind(op: &str) -> Result<TerrainBrushKind, CliErr> {
    match op.trim().to_ascii_lowercase().as_str() {
        "raise" | "up" => Ok(TerrainBrushKind::Raise),
        "lower" | "down" => Ok(TerrainBrushKind::Lower),
        "smooth" | "blur" => Ok(TerrainBrushKind::Smooth),
        "flatten" | "level" => Ok(TerrainBrushKind::Flatten),
        "terrace" | "step" => Ok(TerrainBrushKind::Terrace),
        "crater" | "stamp_crater" | "stamp-crater" => Ok(TerrainBrushKind::StampCrater),
        other => Err(CliErr::validation(format!(
            "Unknown terrain sculpt op '{other}'. Expected: raise|lower|smooth|flatten|terrace|crater"
        ))),
    }
}

fn parse_cli_trail_channel(raw: &str) -> Result<TrailChannel, CliErr> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "print" | "footprint" => Ok(TrailChannel::Print),
        "press" | "grass" => Ok(TrailChannel::Press),
        "ripple" | "water" => Ok(TrailChannel::Ripple),
        other => Err(CliErr::validation(format!(
            "Unknown trail channel '{other}'. Expected: print|press|ripple"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_cli_terrain_gen_overrides(
    cfg: &mut TerrainGenConfig,
    seed: Option<u32>,
    grid: Option<&str>,
    cell: Option<f32>,
    amp: Option<f32>,
    freq: Option<f32>,
    terrace: Option<u32>,
    water: Option<f32>,
    no_water: bool,
    island: Option<f32>,
    erosion: Option<u32>,
) -> Result<(), CliErr> {
    if let Some(s) = seed {
        cfg.seed = s;
    }
    if let Some(g) = grid {
        let lower = g.to_ascii_lowercase();
        let parts: Vec<&str> = lower.split('x').map(|s| s.trim()).collect();
        if parts.len() != 2 {
            return Err(CliErr::validation(format!(
                "Expected --grid as 'WxH' (e.g. 64x64), got '{g}'"
            )));
        }
        let gx: u32 = parts[0]
            .parse()
            .map_err(|_| CliErr::validation(format!("Invalid grid width in '{g}'")))?;
        let gz: u32 = parts[1]
            .parse()
            .map_err(|_| CliErr::validation(format!("Invalid grid height in '{g}'")))?;
        cfg.grid_x = gx.clamp(8, 256);
        cfg.grid_z = gz.clamp(8, 256);
    }
    if let Some(c) = cell {
        if !c.is_finite() || c <= 0.0 {
            return Err(CliErr::validation("--cell must be finite > 0"));
        }
        cfg.cell_size = c;
    }
    if let Some(a) = amp {
        if !a.is_finite() || a < 0.0 {
            return Err(CliErr::validation("--amp must be finite >= 0"));
        }
        cfg.amplitude = a;
    }
    if let Some(f) = freq {
        if !f.is_finite() || f <= 0.0 {
            return Err(CliErr::validation("--freq must be finite > 0"));
        }
        cfg.frequency = f;
    }
    if let Some(t) = terrace {
        cfg.terrace_steps = if t == 0 { None } else { Some(t) };
    }
    if no_water {
        cfg.water_level = None;
    } else if let Some(w) = water {
        if !w.is_finite() {
            return Err(CliErr::validation("--water must be finite"));
        }
        cfg.water_level = Some(w);
    }
    if let Some(isl) = island {
        if !isl.is_finite() {
            return Err(CliErr::validation("--island must be finite"));
        }
        cfg.island_falloff = isl;
    }
    if let Some(er) = erosion {
        cfg.erosion_iterations = er;
    }
    *cfg = cfg.sanitized();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_cli_terrain_spline(
    name: &str,
    kind_str: &str,
    points_raw: &str,
    width: f32,
    falloff: f32,
    depth: f32,
    biome: Option<u8>,
    flow_speed: f32,
) -> Result<TerrainSpline, CliErr> {
    let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
        "road" | "path" => TerrainSplineKind::Road,
        "river" | "stream" => TerrainSplineKind::River,
        "ridge" | "wall" => TerrainSplineKind::Ridge,
        other => {
            return Err(CliErr::validation(format!(
                "Unknown spline kind '{other}'. Expected: road|river|ridge"
            )));
        }
    };
    let mut pts = Vec::new();
    for seg in points_raw.split(';') {
        let trimmed = seg.trim();
        if trimmed.is_empty() {
            continue;
        }
        pts.push(parse_xz_pair(trimmed)?);
    }
    if pts.len() < 2 {
        return Err(CliErr::validation(
            "--points requires at least 2 control points separated by ';' (e.g. '-4,-4;0,0;4,4')",
        ));
    }
    if !width.is_finite()
        || width <= 0.0
        || !falloff.is_finite()
        || falloff < 0.0
        || !depth.is_finite()
        || !flow_speed.is_finite()
        || flow_speed < 0.0
    {
        return Err(CliErr::validation(
            "Spline parameters must be finite with width > 0, falloff >= 0, and flow_speed >= 0",
        ));
    }
    let default_biome = match kind {
        TerrainSplineKind::Road => 1,  // DirtPath
        TerrainSplineKind::River => 5, // RiverBed (WaterRipple)
        TerrainSplineKind::Ridge => 2, // RockCliff
    };
    Ok(TerrainSpline {
        name: name.to_string(),
        kind,
        points_xz: pts,
        spline3d: None,
        width,
        falloff: falloff.max(0.05),
        depth,
        biome_id: biome.unwrap_or(default_biome),
        flow_speed,
    })
}

fn validate_cli_positive_pair(a: f32, b: f32, name_a: &str, name_b: &str) -> Result<(), CliErr> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(CliErr::validation(format!(
            "{name_a} and {name_b} must be finite and > 0"
        )));
    }
    Ok(())
}

fn validate_cli_sculpt_params(
    radius: f32,
    strength: f32,
    target_height: Option<f32>,
    terrace_step: f32,
) -> Result<(), CliErr> {
    validate_cli_positive_pair(radius, strength, "--radius", "--strength")?;
    if !terrace_step.is_finite() || terrace_step <= 0.0 {
        return Err(CliErr::validation("--terrace-step must be finite and > 0"));
    }
    if target_height.is_some_and(|h| !h.is_finite()) {
        return Err(CliErr::validation("--target-height must be finite"));
    }
    Ok(())
}

fn resolve_cli_biome_id(raw: &str, biome_names: &[String]) -> Result<u8, CliErr> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliErr::validation(
            "Biome value cannot be empty; pass numeric ID (0..255) or biome name",
        ));
    }
    if let Ok(id) = trimmed.parse::<u8>() {
        return Ok(id);
    }
    let needle = trimmed.to_ascii_lowercase();
    if let Some(idx) = biome_names
        .iter()
        .position(|n| n.to_ascii_lowercase() == needle)
    {
        return Ok(idx as u8);
    }
    if let Some(idx) = biome_names
        .iter()
        .position(|n| n.to_ascii_lowercase().contains(&needle))
    {
        return Ok(idx as u8);
    }
    // Canonical default_biomes() fallback when biome_names is unavailable
    match needle.as_str() {
        "grass" | "meadow" | "grassmeadow" => Ok(0),
        "dirt" | "path" | "road" | "dirtpath" => Ok(1),
        "rock" | "cliff" | "stone" | "rockcliff" => Ok(2),
        "sand" | "shore" | "sandshore" => Ok(3),
        "snow" | "peak" | "snowpeak" => Ok(4),
        "river" | "riverbed" | "water" => Ok(5),
        _ => Err(CliErr::validation(format!(
            "Unknown biome '{raw}'. Pass numeric biome ID (0..255) or biome name (e.g. Grass, Dirt, Rock, Sand, Snow, RiverBed)"
        ))),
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

fn parse_cli_anim_param(
    float: Option<f32>,
    bool_v: Option<bool>,
    int: Option<i32>,
    trigger: bool,
) -> Result<AnimParamValue, CliErr> {
    let count = usize::from(float.is_some())
        + usize::from(bool_v.is_some())
        + usize::from(int.is_some())
        + usize::from(trigger);
    if count != 1 {
        return Err(CliErr::validation(
            "Specify exactly one of --float, --bool, --int, or --trigger",
        ));
    }
    if let Some(f) = float {
        if !f.is_finite() {
            return Err(CliErr::validation(format!("--float must be finite (got {f})")));
        }
        return Ok(AnimParamValue::Float(f));
    }
    if let Some(b) = bool_v {
        return Ok(AnimParamValue::Bool(b));
    }
    if let Some(i) = int {
        return Ok(AnimParamValue::Int(i));
    }
    Ok(AnimParamValue::Trigger(true))
}

fn sprite_sheet_frame_time(i: u32, frames: u32, duration: f32, clip_looping: bool) -> f32 {
    if frames <= 1 {
        0.0
    } else if clip_looping {
        (i as f32 / frames as f32) * duration
    } else {
        (i as f32 / (frames - 1) as f32) * duration
    }
}

/// Partition `[0.0, duration]` cleanly across `0..frames` with ZERO gaps, ZERO duplicates,
/// and inclusive handling of `t == duration` on the final frame.
fn partition_notifies_for_frame<'a>(
    notifies: &'a [engine_anim::AnimNotifyEvent],
    i: u32,
    frames: u32,
    duration: f32,
    clip_looping: bool,
) -> Vec<&'a str> {
    if frames == 0 {
        return Vec::new();
    }
    let lo = if i == 0 {
        -1e-5
    } else {
        sprite_sheet_frame_time(i, frames, duration, clip_looping)
    };
    let is_last = i + 1 >= frames;
    let hi = if is_last {
        duration + 1e-5
    } else {
        sprite_sheet_frame_time(i + 1, frames, duration, clip_looping)
    };
    notifies
        .iter()
        .filter(|n| n.time.is_finite())
        .filter(|n| {
            let t_n = n.time.clamp(0.0, duration);
            if is_last {
                t_n >= lo && t_n <= hi
            } else {
                t_n >= lo && t_n < hi
            }
        })
        .map(|n| n.tag.as_str())
        .collect()
}

fn validate_sprite_sheet_dims(
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
) -> Result<(u32, u32), CliErr> {
    const MAX_DIM: u32 = 16_384;
    const MAX_PIXELS: u64 = 67_108_864; // 256 MiB RGBA8 cap
    let sheet_w = cols
        .checked_mul(cell_w)
        .ok_or_else(|| CliErr::validation("Sprite sheet width overflowed u32"))?;
    let sheet_h = rows
        .checked_mul(cell_h)
        .ok_or_else(|| CliErr::validation("Sprite sheet height overflowed u32"))?;
    let pixels = (sheet_w as u64) * (sheet_h as u64);
    if sheet_w == 0 || sheet_h == 0 || sheet_w > MAX_DIM || sheet_h > MAX_DIM || pixels > MAX_PIXELS
    {
        return Err(CliErr::validation(format!(
            "Sprite sheet dimensions {sheet_w}x{sheet_h} ({pixels} px) exceed safe ceiling ({MAX_DIM}x{MAX_DIM}, {MAX_PIXELS} px max)"
        )));
    }
    Ok((sheet_w, sheet_h))
}

pub(crate) fn parse_cli_vec3(s: &str) -> Result<[f32; 3], CliErr> {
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

fn parse_optional_recording_format(
    fmt: Option<&str>,
) -> Result<Option<engine_render::recorder::RecordingFormat>, CliErr> {
    match fmt {
        None => Ok(None),
        Some(s) => engine_render::recorder::RecordingFormat::parse_str(s)
            .map(Some)
            .ok_or_else(|| {
                CliErr::validation(format!(
                    "Unknown recording format '{s}'. Valid: frames, gif, apng, mp4, webm, mov, mkv"
                ))
            }),
    }
}

fn load_cli_pcg_recipe(recipe_path: Option<&Path>, seed: Option<u32>) -> Result<PcgWorldRecipe, CliErr> {
    let mut recipe = if let Some(path) = recipe_path {
        if !path.exists() {
            return Err(CliErr::not_found(format!(
                "PCG recipe file not found: {}",
                path.display()
            )));
        }
        let text = std::fs::read_to_string(path).map_err(|e| {
            CliErr::internal(format!("Failed reading PCG recipe {}: {e}", path.display()))
        })?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("ron")
            .to_ascii_lowercase();
        if ext == "json" {
            serde_json::from_str::<PcgWorldRecipe>(&text)
                .map_err(|e| CliErr::validation(format!("Invalid PCG recipe JSON: {e}")))?
        } else {
            ron::from_str::<PcgWorldRecipe>(&text)
                .map_err(|e| CliErr::validation(format!("Invalid PCG recipe RON: {e}")))?
        }
    } else {
        PcgWorldRecipe::living_valley_default()
    };
    if let Some(s) = seed {
        recipe.seed = s;
    }
    Ok(recipe.sanitized())
}

fn export_cli_pcg_recipe(out: &Path, seed: Option<u32>) -> Result<serde_json::Value, CliErr> {
    let mut recipe = PcgWorldRecipe::living_valley_default();
    if let Some(s) = seed {
        recipe.seed = s;
    }
    let recipe = recipe.sanitized();
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let ext = out
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("ron")
        .to_ascii_lowercase();
    let body = if ext == "json" {
        serde_json::to_string_pretty(&recipe).map_err(|e| CliErr::internal(e.to_string()))?
    } else {
        ron::ser::to_string_pretty(&recipe, ron::ser::PrettyConfig::default())
            .map_err(|e| CliErr::internal(e.to_string()))?
    };
    std::fs::write(out, body)
        .map_err(|e| CliErr::internal(format!("Failed writing PCG recipe {}: {e}", out.display())))?;
    Ok(serde_json::json!({
        "output": out.display().to_string(),
        "recipe_name": recipe.name,
        "seed": recipe.seed,
        "grid_x": recipe.grid_x,
        "grid_z": recipe.grid_z,
        "node_count": recipe.nodes.len(),
        "recipe_hash": hash_world_recipe(&recipe),
    }))
}

fn build_whittaker_biomes_json() -> serde_json::Value {
    let palette = default_whittaker_palette();
    let entries: Vec<serde_json::Value> = palette
        .into_iter()
        .map(|spec| {
            let (temp_range_01, moisture_range_01, rule) = match spec.kind {
                WhittakerBiomeKind::AlpineSnow => (
                    [0.0f32, 0.24f32],
                    [0.0f32, 1.0f32],
                    "temp < 0.24 (or steep cold cliff slope <= 46 deg & temp < 0.22)",
                ),
                WhittakerBiomeKind::BorealTaiga => (
                    [0.24, 0.42],
                    [0.35, 1.0],
                    "0.24 <= temp < 0.42 and moisture >= 0.35",
                ),
                WhittakerBiomeKind::TemperateMeadow => (
                    [0.42, 0.72],
                    [0.28, 0.52],
                    "0.42 <= temp < 0.72 and 0.28 <= moisture < 0.52",
                ),
                WhittakerBiomeKind::LushForest => (
                    [0.42, 1.0],
                    [0.48, 0.78],
                    "temp >= 0.42 and moisture in [0.52,0.78) (temperate) or [0.48,0.75) (warm)",
                ),
                WhittakerBiomeKind::WetlandMarsh => (
                    [0.30, 1.0],
                    [0.75, 1.0],
                    "moisture >= 0.78 (temperate / wet shoreline) or moisture >= 0.75 (warm)",
                ),
                WhittakerBiomeKind::AridSteppe => (
                    [0.24, 1.0],
                    [0.0, 0.35],
                    "cool dry (temp < 0.42, m < 0.35), temperate dry (m < 0.28), or warm semi-arid (0.24 <= m < 0.48)",
                ),
                WhittakerBiomeKind::DesertDunes => (
                    [0.72, 1.0],
                    [0.0, 0.24],
                    "temp >= 0.72 and moisture < 0.24",
                ),
                WhittakerBiomeKind::RockyCliff => (
                    [0.0, 1.0],
                    [0.0, 1.0],
                    "slope > 38 deg (excluding snowy cliff faces)",
                ),
                WhittakerBiomeKind::RiverCanyon => (
                    [0.0, 1.0],
                    [0.0, 1.0],
                    "active river flow or height < water_level - 0.04",
                ),
                WhittakerBiomeKind::ShoreSand => (
                    [0.0, 1.0],
                    [0.0, 0.78],
                    "height <= water_level + 0.18 and slope <= 28 deg (non-marsh)",
                ),
            };
            let temp_range_c = [
                temp01_to_celsius(temp_range_01[0]),
                temp01_to_celsius(temp_range_01[1]),
            ];
            serde_json::json!({
                "id": spec.kind.index(),
                "kind": spec.kind.as_str(),
                "layer_name": spec.biome_layer.name,
                "color_rgb": spec.biome_layer.color,
                "color_alt_rgb": spec.color_alt,
                "temp_range_01": temp_range_01,
                "temp_range_c": temp_range_c,
                "moisture_range_01": moisture_range_01,
                "rule": rule,
                "chemistry_seed": {
                    "initial_fuel": spec.initial_fuel,
                    "initial_moisture": spec.initial_moisture,
                    "ambient_temp_c": spec.ambient_temp_c,
                    "flammability": spec.flammability,
                },
                "max_slope_deg": spec.biome_layer.max_slope_deg,
                "scatter_density_mult": spec.scatter_density_mult,
                "trail_reaction": spec.biome_layer.trail_reaction,
            })
        })
        .collect();
    serde_json::json!({
        "count": entries.len(),
        "temp_bounds_c": [TEMP_MIN_C, TEMP_MAX_C],
        "biomes": entries,
    })
}

fn parse_cli_element_kind(raw: &str) -> Result<ElementKind, CliErr> {
    ElementKind::from_name(raw).ok_or_else(|| {
        CliErr::validation(format!(
            "Unknown chemistry element '{raw}'. Expected: fire|water|oil|frost|electricity|wind|fuel|extinguish"
        ))
    })
}

fn validate_cli_xz_finite(x: f32, z: f32) -> Result<(), CliErr> {
    if !x.is_finite() || !z.is_finite() {
        return Err(CliErr::validation(format!(
            "Coordinates --x and --z must be finite numbers (got x={x}, z={z})"
        )));
    }
    Ok(())
}

fn validate_cli_chem_step(steps: u32, dt: Option<f32>) -> Result<(), CliErr> {
    if steps == 0 || steps > 2000 {
        return Err(CliErr::validation(format!(
            "--steps must be in 1..=2000 (got {steps})"
        )));
    }
    if let Some(d) = dt {
        if !d.is_finite() || d <= 0.0 || d > 1.0 {
            return Err(CliErr::validation(format!(
                "--dt must be finite in (0, 1] (got {d})"
            )));
        }
    }
    Ok(())
}

fn validate_cli_xyz_radius_power(
    x: f32,
    y: f32,
    z: f32,
    radius: f32,
    power: f32,
) -> Result<(), CliErr> {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(CliErr::validation(format!(
            "Coordinates --x, --y, --z must be finite (got [{x}, {y}, {z}])"
        )));
    }
    validate_cli_positive_pair(radius, power, "--radius", "--power")
}

fn ensure_offline_chemistry_seeded(
    world: &mut engine_ecs::world::GameWorld,
    entity: Option<EntityId>,
) -> Result<EntityId, CliErr> {
    let cid = match entity {
        Some(id) => id,
        None => world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                world.is_effective_active(id)
                    && world
                        .hecs_entity(id)
                        .map(|e| world.ecs.get::<&EnvironmentFieldComp>(e).is_ok())
                        .unwrap_or(false)
            })
            .or_else(|| {
                world.entity_ids().iter().copied().find(|&id| {
                    world
                        .hecs_entity(id)
                        .map(|e| world.ecs.get::<&EnvironmentFieldComp>(e).is_ok())
                        .unwrap_or(false)
                })
            })
            .ok_or_else(|| CliErr::not_found("No EnvironmentFieldComp entity in scene"))?,
    };
    let e = world
        .hecs_entity(cid)
        .ok_or_else(|| CliErr::not_found(format!("Entity {} not found", cid.0)))?;
    let (needs_grid, want_terrain_seed) = {
        let ef = world.ecs.get::<&EnvironmentFieldComp>(e).map_err(|_| {
            CliErr::not_found(format!("Entity {} has no EnvironmentFieldComp", cid.0))
        })?;
        (ef.runtime_grid.is_none(), ef.seed_from_scene_terrain)
    };
    if needs_grid {
        let first_terrain = if want_terrain_seed {
            world.entity_ids().iter().find_map(|&tid| {
                if !world.is_effective_active(tid) {
                    return None;
                }
                let te = world.hecs_entity(tid)?;
                let tc = world.ecs.get::<&TerrainComp>(te).ok()?;
                let g = world
                    .ecs
                    .get::<&GlobalTransform>(te)
                    .map(|gt| gt.0)
                    .unwrap_or(glam::Mat4::IDENTITY);
                Some(((*tc).clone(), g))
            })
        } else {
            None
        };
        if let Ok(mut ef) = world.ecs.get::<&mut EnvironmentFieldComp>(e) {
            if let Some((tc, g)) = first_terrain {
                ef.seed_from_terrain_with_overrides(&tc, g);
            } else {
                ef.ensure_grid();
            }
        }
    }
    Ok(cid)
}

fn sync_cli_chemistry_heatmap(
    world: &engine_ecs::world::GameWorld,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut SplatRenderer,
    eff_settings: &engine_render_config::render_settings::RenderSettings,
) {
    if eff_settings.debug_view != DebugView::ChemistryField {
        return;
    }
    let chem_ent = world.entity_ids().iter().copied().find(|&id| {
        world.is_effective_active(id)
            && world
                .hecs_entity(id)
                .map(|e| world.ecs.get::<&EnvironmentFieldComp>(e).is_ok())
                .unwrap_or(false)
    });
    let Some(cid) = chem_ent else {
        renderer.sync_chemistry_heatmap(device, queue, [0.0, 0.0], 0.25, 1, 1, None);
        return;
    };
    let Some(e) = world.hecs_entity(cid) else {
        renderer.sync_chemistry_heatmap(device, queue, [0.0, 0.0], 0.25, 1, 1, None);
        return;
    };
    let payload = world.ecs.get::<&EnvironmentFieldComp>(e).ok().map(|ef| {
        if let Some(ref grid) = ef.runtime_grid {
            let (w, h, rgba) = render_heatmap_rgba8(grid);
            ([grid.origin_x(), grid.origin_z()], grid.cell_size(), w, h, rgba)
        } else {
            let mut cloned = (*ef).clone();
            engine_runtime::host::seed_env_field_from_world_terrain(world, &mut cloned);
            let grid = cloned.ensure_grid();
            let (w, h, rgba) = render_heatmap_rgba8(grid);
            ([grid.origin_x(), grid.origin_z()], grid.cell_size(), w, h, rgba)
        }
    });
    if let Some((origin_xz, cell_size, w, h, rgba)) = payload {
        renderer.sync_chemistry_heatmap(
            device,
            queue,
            origin_xz,
            cell_size,
            w,
            h,
            Some(&rgba),
        );
    } else {
        renderer.sync_chemistry_heatmap(device, queue, [0.0, 0.0], 0.25, 1, 1, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_anim::{AnimNotifyEvent, AnimNotifyKind};

    #[test]
    fn material_weight_requires_index_and_bounded_positive_density() {
        assert_eq!(parse_material_weight("218=96").unwrap(), (218, 96.0));
        for bad in ["-1=1", "3", "2=0", "4=NaN", "0=257", "0=1=2"] {
            assert!(parse_material_weight(bad).is_err());
        }
    }

    fn mk_notify(time: f32, tag: &str) -> AnimNotifyEvent {
        AnimNotifyEvent {
            time,
            tag: tag.into(),
            kind: AnimNotifyKind::GameplayEvent,
            magnitude: 1.0,
            payload: serde_json::Value::Null,
        }
    }

    #[test]
    fn sprite_sheet_notify_partition_has_zero_gaps_and_zero_duplicates() {
        let notifies = vec![
            mk_notify(0.0, "N0"),
            mk_notify(0.11, "N1"),
            mk_notify(0.1333333, "N2"),
            mk_notify(0.25, "N3"),
            mk_notify(0.39, "N4"),
            mk_notify(0.4, "N_END"),
        ];
        for looping in [false, true] {
            for frames in [1u32, 2, 4, 8] {
                let mut seen: Vec<&str> = Vec::new();
                for i in 0..frames {
                    seen.extend(partition_notifies_for_frame(
                        &notifies, i, frames, 0.4, looping,
                    ));
                }
                assert_eq!(
                    seen.len(),
                    notifies.len(),
                    "Exact 1-to-1 partition failed for looping={looping}, frames={frames}: {seen:?}"
                );
            }
        }
    }

    #[test]
    fn sprite_sheet_dim_validation_rejects_oom_allocations() {
        assert!(validate_sprite_sheet_dims(16, 16, 2048, 2048).is_err());
        assert!(validate_sprite_sheet_dims(256, 1, 2048, 2048).is_err());
        assert_eq!(validate_sprite_sheet_dims(4, 2, 256, 256).unwrap(), (1024, 512));
    }

    #[test]
    fn clap_parses_pcg_subcommands() {
        let c1 = Cli::try_parse_from([
            "splax",
            "pcg",
            "compile",
            "--seed",
            "42",
            "--recipe",
            "valley.ron",
            "--out",
            "scene.ron",
            "--replace",
        ])
        .expect("parse pcg compile");
        assert_eq!(c1.out.as_deref(), Some(Path::new("scene.ron")));
        match c1.command {
            Commands::Pcg {
                action:
                    PcgAction::Compile {
                        seed,
                        recipe,
                        replace,
                        no_seed_chemistry,
                    },
            } => {
                assert_eq!(seed, Some(42));
                assert_eq!(recipe.as_deref(), Some(Path::new("valley.ron")));
                assert!(replace);
                assert!(!no_seed_chemistry);
            }
            _ => panic!("expected PcgAction::Compile"),
        }

        let c2 = Cli::try_parse_from([
            "splax",
            "pcg",
            "inspect",
            "--scene",
            "valley.ron",
            "--entity",
            "7",
        ])
        .expect("parse pcg inspect");
        assert_eq!(c2.scene.as_deref(), Some(Path::new("valley.ron")));
        match c2.command {
            Commands::Pcg {
                action: PcgAction::Inspect { entity },
            } => assert_eq!(entity, Some(7)),
            _ => panic!("expected PcgAction::Inspect"),
        }

        let c3 = Cli::try_parse_from(["splax", "pcg", "biomes"]).expect("parse pcg biomes");
        assert!(matches!(
            c3.command,
            Commands::Pcg {
                action: PcgAction::Biomes
            }
        ));

        let c4 = Cli::try_parse_from([
            "splax",
            "pcg",
            "export-recipe",
            "--out",
            "living_valley.ron",
            "--seed",
            "999",
        ])
        .expect("parse pcg export-recipe");
        match c4.command {
            Commands::Pcg {
                action: PcgAction::ExportRecipe { out, seed },
            } => {
                assert_eq!(out, PathBuf::from("living_valley.ron"));
                assert_eq!(seed, Some(999));
            }
            _ => panic!("expected PcgAction::ExportRecipe"),
        }
    }

    #[test]
    fn clap_parses_chem_subcommands() {
        let c1 = Cli::try_parse_from([
            "splax",
            "chem",
            "inspect",
            "--preset",
            "living_valley",
            "--entity",
            "3",
        ])
        .expect("parse chem inspect");
        assert_eq!(c1.preset.as_deref(), Some("living_valley"));
        match c1.command {
            Commands::Chem {
                action: ChemAction::Inspect { entity },
            } => assert_eq!(entity, Some(3)),
            _ => panic!("expected ChemAction::Inspect"),
        }

        let c2 = Cli::try_parse_from([
            "splax",
            "chem",
            "sample",
            "--x",
            "-2.5",
            "--z",
            "-1.25",
            "--entity",
            "4",
        ])
        .expect("parse chem sample");
        match c2.command {
            Commands::Chem {
                action: ChemAction::Sample { x, z, entity },
            } => {
                assert!((x - (-2.5)).abs() < 1e-6);
                assert!((z - (-1.25)).abs() < 1e-6);
                assert_eq!(entity, Some(4));
            }
            _ => panic!("expected ChemAction::Sample"),
        }

        let c3 = Cli::try_parse_from([
            "splax",
            "chem",
            "inject",
            "--element",
            "electricity",
            "--x",
            "-1.0",
            "--z",
            "2.0",
            "--radius",
            "1.75",
            "--strength",
            "1.5",
            "--entity",
            "4",
            "--edit-persistent",
            "--out",
            "charged.ron",
        ])
        .expect("parse chem inject");
        assert_eq!(c3.out.as_deref(), Some(Path::new("charged.ron")));
        match c3.command {
            Commands::Chem {
                action:
                    ChemAction::Inject {
                        element,
                        x,
                        z,
                        radius,
                        strength,
                        entity,
                        edit_persistent,
                    },
            } => {
                assert_eq!(element, "electricity");
                assert!((x - (-1.0)).abs() < 1e-6);
                assert!((z - 2.0).abs() < 1e-6);
                assert!((radius - 1.75).abs() < 1e-6);
                assert!((strength - 1.5).abs() < 1e-6);
                assert_eq!(entity, Some(4));
                assert!(edit_persistent);
            }
            _ => panic!("expected ChemAction::Inject"),
        }

        let c4 = Cli::try_parse_from([
            "splax",
            "chem",
            "step",
            "--steps",
            "30",
            "--dt",
            "0.033",
            "--edit-persistent",
        ])
        .expect("parse chem step");
        match c4.command {
            Commands::Chem {
                action:
                    ChemAction::Step {
                        steps,
                        dt,
                        edit_persistent,
                    },
            } => {
                assert_eq!(steps, 30);
                assert!((dt.unwrap() - 0.033).abs() < 1e-6);
                assert!(edit_persistent);
            }
            _ => panic!("expected ChemAction::Step"),
        }

        let c5 = Cli::try_parse_from([
            "splax",
            "chem",
            "export-heatmap",
            "--out",
            "heat.png",
            "--entity",
            "4",
            "--steps",
            "12",
            "--dt",
            "0.05",
        ])
        .expect("parse chem export-heatmap");
        match c5.command {
            Commands::Chem {
                action:
                    ChemAction::ExportHeatmap {
                        out,
                        entity,
                        steps,
                        dt,
                    },
            } => {
                assert_eq!(out, PathBuf::from("heat.png"));
                assert_eq!(entity, Some(4));
                assert_eq!(steps, 12);
                assert!((dt.unwrap() - 0.05).abs() < 1e-6);
            }
            _ => panic!("expected ChemAction::ExportHeatmap"),
        }
    }

    #[test]
    fn clap_parses_destruct_subcommands() {
        let c1 = Cli::try_parse_from(["splax", "destruct", "inspect", "--entity", "11"])
            .expect("parse destruct inspect");
        match c1.command {
            Commands::Destruct {
                action: DestructAction::Inspect { entity },
            } => assert_eq!(entity, 11),
            _ => panic!("expected DestructAction::Inspect"),
        }

        let c2 = Cli::try_parse_from([
            "splax",
            "destruct",
            "carve",
            "--entity",
            "11",
            "--x",
            "-0.5",
            "--y",
            "1.25",
            "--z",
            "-3.0",
            "--radius",
            "0.9",
            "--power",
            "7.5",
        ])
        .expect("parse destruct carve");
        match c2.command {
            Commands::Destruct {
                action:
                    DestructAction::Carve {
                        entity,
                        x,
                        y,
                        z,
                        radius,
                        power,
                    },
            } => {
                assert_eq!(entity, 11);
                assert!((x - (-0.5)).abs() < 1e-6);
                assert!((y - 1.25).abs() < 1e-6);
                assert!((z - (-3.0)).abs() < 1e-6);
                assert!((radius - 0.9).abs() < 1e-6);
                assert!((power - 7.5).abs() < 1e-6);
            }
            _ => panic!("expected DestructAction::Carve"),
        }

        let c3 = Cli::try_parse_from([
            "splax",
            "destruct",
            "blast",
            "--x",
            "0.0",
            "--y",
            "-1.0",
            "--z",
            "2.0",
            "--radius",
            "2.5",
            "--power",
            "9.0",
            "--entity",
            "12",
            "--edit-persistent",
        ])
        .expect("parse destruct blast");
        match c3.command {
            Commands::Destruct {
                action:
                    DestructAction::Blast {
                        x,
                        y,
                        z,
                        radius,
                        power,
                        entity,
                        edit_persistent,
                    },
            } => {
                assert!((x - 0.0).abs() < 1e-6);
                assert!((y - (-1.0)).abs() < 1e-6);
                assert!((z - 2.0).abs() < 1e-6);
                assert!((radius - 2.5).abs() < 1e-6);
                assert!((power - 9.0).abs() < 1e-6);
                assert_eq!(entity, Some(12));
                assert!(edit_persistent);
            }
            _ => panic!("expected DestructAction::Blast"),
        }

        let c4 = Cli::try_parse_from(["splax", "destruct", "reset", "--entity", "11"])
            .expect("parse destruct reset");
        match c4.command {
            Commands::Destruct {
                action: DestructAction::Reset { entity },
            } => assert_eq!(entity, 11),
            _ => panic!("expected DestructAction::Reset"),
        }
    }

    #[test]
    fn element_string_parser_and_validators_cover_all_cases() {
        let canonical = [
            ("fire", ElementKind::Fire),
            ("FIRE", ElementKind::Fire),
            ("water", ElementKind::Water),
            ("oil", ElementKind::Oil),
            ("frost", ElementKind::Frost),
            ("electricity", ElementKind::Electricity),
            ("lightning", ElementKind::Electricity),
            ("wind", ElementKind::Wind),
            ("fuel", ElementKind::Fuel),
            ("extinguish", ElementKind::Extinguish),
            ("quench", ElementKind::Extinguish),
        ];
        for (input, expected) in canonical {
            assert_eq!(
                parse_cli_element_kind(input).unwrap(),
                expected,
                "failed parsing element '{input}'"
            );
        }
        assert!(parse_cli_element_kind("").is_err());
        assert!(parse_cli_element_kind("plasma").is_err());

        // Validation guards
        assert!(validate_cli_xz_finite(f32::NAN, 0.0).is_err());
        assert!(validate_cli_xz_finite(0.0, f32::INFINITY).is_err());
        assert!(validate_cli_xz_finite(-1.0, 2.5).is_ok());

        assert!(validate_cli_chem_step(0, None).is_err());
        assert!(validate_cli_chem_step(2001, None).is_err());
        assert!(validate_cli_chem_step(10, Some(0.0)).is_err());
        assert!(validate_cli_chem_step(10, Some(-0.1)).is_err());
        assert!(validate_cli_chem_step(10, Some(f32::NAN)).is_err());
        assert!(validate_cli_chem_step(10, Some(1.5)).is_err());
        assert!(validate_cli_chem_step(10, Some(0.05)).is_ok());

        assert!(validate_cli_xyz_radius_power(f32::NAN, 0.0, 0.0, 1.0, 5.0).is_err());
        assert!(validate_cli_xyz_radius_power(0.0, 0.0, 0.0, 0.0, 5.0).is_err());
        assert!(validate_cli_xyz_radius_power(0.0, 0.0, 0.0, 1.0, -1.0).is_err());
        assert!(validate_cli_xyz_radius_power(1.0, 2.0, -3.0, 0.8, 5.0).is_ok());
    }

    #[test]
    fn offline_pcg_chem_destruct_end_to_end_pipeline() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_wave3_cli_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let recipe_path = tmp.join("recipe.ron");
        let scene_path = tmp.join("compiled_scene.ron");
        let heatmap_path = tmp.join("chem_heatmap.png");

        // 1. pcg biomes returns all 10 Whittaker biomes
        let biomes = build_whittaker_biomes_json();
        assert_eq!(biomes["count"].as_u64(), Some(10));
        assert_eq!(biomes["biomes"].as_array().unwrap().len(), 10);

        // 2. pcg export-recipe -> pcg compile --recipe --seed --out
        let export_cli = Cli::try_parse_from([
            "splax",
            "pcg",
            "export-recipe",
            "--out",
            recipe_path.to_str().unwrap(),
            "--seed",
            "77",
        ])
        .unwrap();
        let export_res = dispatch_offline(&export_cli).expect("export recipe");
        assert_eq!(export_res["seed"].as_u64(), Some(77));
        assert!(recipe_path.exists());

        let compile_cli = Cli::try_parse_from([
            "splax",
            "pcg",
            "compile",
            "--seed",
            "88",
            "--recipe",
            recipe_path.to_str().unwrap(),
            "--out",
            scene_path.to_str().unwrap(),
            "--replace",
        ])
        .unwrap();
        let compile_res = dispatch_offline(&compile_cli).expect("compile world");
        assert_eq!(compile_res["pcg"]["seed"].as_u64(), Some(88));
        assert!(scene_path.exists());

        // 3. pcg inspect on compiled scene
        let pcg_inspect_cli = Cli::try_parse_from([
            "splax",
            "pcg",
            "inspect",
            "--scene",
            scene_path.to_str().unwrap(),
        ])
        .unwrap();
        let pcg_snap = dispatch_offline(&pcg_inspect_cli).expect("pcg inspect");
        assert_eq!(pcg_snap["seed"].as_u64(), Some(88));

        // 4. chem inject -> chem step -> chem sample -> chem export-heatmap
        let inject_cli = Cli::try_parse_from([
            "splax",
            "chem",
            "inject",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
            "--element",
            "fire",
            "--x",
            "0.0",
            "--z",
            "0.0",
            "--radius",
            "1.2",
            "--strength",
            "1.5",
        ])
        .unwrap();
        let inject_res = dispatch_offline(&inject_cli).expect("chem inject");
        assert!(inject_res["sample"]["cell"]["temperature"].as_f64().unwrap() > 100.0);

        let step_cli = Cli::try_parse_from([
            "splax",
            "chem",
            "step",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
            "--steps",
            "5",
            "--dt",
            "0.05",
        ])
        .unwrap();
        let step_res = dispatch_offline(&step_cli).expect("chem step");
        assert_eq!(step_res["steps"].as_u64(), Some(5));

        let heat_cli = Cli::try_parse_from([
            "splax",
            "chem",
            "export-heatmap",
            "--scene",
            scene_path.to_str().unwrap(),
            "--out",
            heatmap_path.to_str().unwrap(),
        ])
        .unwrap();
        let heat_res = dispatch_offline(&heat_cli).expect("chem export-heatmap");
        assert!(heatmap_path.exists());
        assert!(heat_res["width"].as_u64().unwrap() >= 8);

        // 5. Find a destructible entity in the compiled scene and test inspect -> carve -> reset
        let state = load_offline_state(Some(&scene_path), None).unwrap();
        let destruct_id = state
            .world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                state
                    .world
                    .hecs_entity(id)
                    .map(|e| state.world.ecs.get::<&DestructibleVoxelComp>(e).is_ok())
                    .unwrap_or(false)
            })
            .expect("compiled living valley should spawn destructible landmarks");
        let destruct_pos = {
            let e = state.world.hecs_entity(destruct_id).unwrap();
            let g = state
                .world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|gt| gt.0)
                .unwrap_or(glam::Mat4::IDENTITY);
            g.transform_point3(glam::Vec3::new(0.0, 0.5, 0.0))
        };

        let id_str = destruct_id.0.to_string();
        let dinsp_cli = Cli::try_parse_from([
            "splax",
            "destruct",
            "inspect",
            "--scene",
            scene_path.to_str().unwrap(),
            "--entity",
            &id_str,
        ])
        .unwrap();
        let before = dispatch_offline(&dinsp_cli).expect("destruct inspect");
        let initial_solids = before["current_solid_count"].as_u64().unwrap();
        assert!(initial_solids > 0);

        let carve_cli = Cli::try_parse_from([
            "splax",
            "destruct",
            "carve",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
            "--entity",
            &id_str,
            "--x",
            &destruct_pos.x.to_string(),
            "--y",
            &destruct_pos.y.to_string(),
            "--z",
            &destruct_pos.z.to_string(),
            "--radius",
            "1.2",
            "--power",
            "8.0",
        ])
        .unwrap();
        let after_carve = dispatch_offline(&carve_cli).expect("destruct carve");
        let carved_solids = after_carve["destruct"]["current_solid_count"]
            .as_u64()
            .unwrap();
        assert!(carved_solids < initial_solids);

        let reset_cli = Cli::try_parse_from([
            "splax",
            "destruct",
            "reset",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
            "--entity",
            &id_str,
        ])
        .unwrap();
        let after_reset = dispatch_offline(&reset_cli).expect("destruct reset");
        assert_eq!(
            after_reset["destruct"]["current_solid_count"].as_u64().unwrap(),
            initial_solids
        );

        // Offline `destruct blast` must reject missing / non-destructible `--entity` with exit code 3 (`not_found`)
        let bad_blast_cli = Cli::try_parse_from([
            "splax",
            "destruct",
            "blast",
            "--scene",
            scene_path.to_str().unwrap(),
            "--entity",
            "999999",
            "--x",
            "0",
            "--y",
            "0",
            "--z",
            "0",
        ])
        .unwrap();
        let bad_err = dispatch_offline(&bad_blast_cli)
            .expect_err("invalid --entity on destruct blast must fail");
        assert_eq!(bad_err.code, 3, "invalid entity must return exit code 3 (not_found)");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_asset_export_convert_stats_and_import_pipeline() {
        let tmp = std::env::temp_dir().join("splax_cli_asset_suite_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let spz_path = tmp.join("island.spz");
        let cply_path = tmp.join("island.compressed.ply");
        let glb_path = tmp.join("island.glb");
        let glb_spz_path = tmp.join("island_spz.glb");
        let vox_path = tmp.join("island.vox");
        let scene_ron = tmp.join("imported_scene.ron");

        // 1. Export floating_island preset to .spz
        let exp_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "export",
            "--preset",
            "floating_island",
            "--out",
            spz_path.to_str().unwrap(),
        ])
        .unwrap();
        let exp_out = dispatch_offline(&exp_cli).expect("asset export spz");
        assert!(exp_out["splat_count"].as_u64().unwrap() > 100);
        assert!(exp_out["compression_ratio"].as_f64().unwrap() > 3.0);

        // 2. Stats on .spz
        let stats_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "stats",
            spz_path.to_str().unwrap(),
        ])
        .unwrap();
        let stats_out = dispatch_offline(&stats_cli).expect("asset stats spz");
        assert_eq!(stats_out["format"], "spz");
        assert_eq!(stats_out["splat_count"], exp_out["splat_count"]);

        // 3. Convert .spz -> .compressed.ply, .glb (mesh), .glb (gaussian-spz), .vox
        for (out_p, mode) in [
            (&cply_path, "mesh"),
            (&glb_path, "mesh"),
            (&glb_spz_path, "gaussian-spz"),
            (&vox_path, "mesh"),
        ] {
            let conv_cli = Cli::try_parse_from([
                "splax",
                "asset",
                "convert",
                spz_path.to_str().unwrap(),
                "--out",
                out_p.to_str().unwrap(),
                "--gltf-mode",
                mode,
            ])
            .unwrap();
            let conv_out = dispatch_offline(&conv_cli).expect("asset convert");
            assert!(conv_out["splat_count"].as_u64().unwrap() > 0);
            assert!(out_p.exists());
        }

        // 4. Import .vox with --as-destructible into a RON scene
        let imp_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "import",
            vox_path.to_str().unwrap(),
            "--preset",
            "retro_monolith",
            "--out",
            scene_ron.to_str().unwrap(),
            "--name",
            "ImportedVoxTower",
            "--as-destructible",
            "--x",
            "2.5",
        ])
        .unwrap();
        let imp_out = dispatch_offline(&imp_cli).expect("asset import vox destructible");
        assert_eq!(imp_out["as_destructible"], true);
        assert!(scene_ron.exists());

        // 5. Direct --scene <file.spz> / <file.glb> scene inspect works seamlessly!
        let inspect_spz = Cli::try_parse_from([
            "splax",
            "scene",
            "inspect",
            "--scene",
            spz_path.to_str().unwrap(),
        ])
        .unwrap();
        let insp_out = dispatch_offline(&inspect_spz).expect("scene inspect .spz");
        assert_eq!(insp_out["entity_count"].as_u64().unwrap(), 1);

        // 6. Export with missing --entity must fail with exit code 3 (not_found)
        let bad_exp = Cli::try_parse_from([
            "splax",
            "asset",
            "export",
            "--preset",
            "floating_island",
            "--entity",
            "999999",
            "--out",
            tmp.join("none.spz").to_str().unwrap(),
        ])
        .unwrap();
        let err = dispatch_offline(&bad_exp).expect_err("missing entity must fail");
        assert_eq!(err.code, 3);

        // 7. `splax asset stats` must work on modern SceneDoc `.ron` files
        let stats_ron_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "stats",
            scene_ron.to_str().unwrap(),
        ])
        .unwrap();
        let stats_ron_out = dispatch_offline(&stats_ron_cli).expect("asset stats on SceneDoc .ron");
        assert_eq!(stats_ron_out["format"], "ron");
        assert!(stats_ron_out["splat_count"].as_u64().unwrap() > 0);
        assert!(stats_ron_out["entity_count"].as_u64().unwrap() >= 2);

        // 8. `--in-place` on a binary `.spz` scene MUST be rejected (exit code 2) instead of corrupting it
        let spz_bytes_before = std::fs::read(&spz_path).unwrap();
        let corrupt_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "import",
            vox_path.to_str().unwrap(),
            "--scene",
            spz_path.to_str().unwrap(),
            "--in-place",
        ])
        .unwrap();
        let corrupt_err = dispatch_offline(&corrupt_cli).expect_err("--in-place on .spz must fail");
        assert_eq!(corrupt_err.code, 2);
        assert_eq!(std::fs::read(&spz_path).unwrap(), spz_bytes_before);

        // 9. Lossless DestructibleVoxelComp `.vox` export fast-path & non-destructible `.glb` import
        let vox_ent_id = imp_out["entity_id"].as_u64().unwrap().to_string();
        let lossless_vox = tmp.join("lossless_tower.vox");
        let lossless_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "export",
            "--scene",
            scene_ron.to_str().unwrap(),
            "--entity",
            &vox_ent_id,
            "--out",
            lossless_vox.to_str().unwrap(),
        ])
        .unwrap();
        let lossless_out = dispatch_offline(&lossless_cli).expect("lossless .vox export");
        assert_eq!(lossless_out["splat_count"], imp_out["splat_count"]);

        let imp_glb_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "import",
            glb_path.to_str().unwrap(),
            "--scene",
            scene_ron.to_str().unwrap(),
            "--in-place",
            "--name",
            "ImportedGlbProp",
        ])
        .unwrap();
        let imp_glb_out = dispatch_offline(&imp_glb_cli).expect("non-destructible glb import");
        assert_eq!(imp_glb_out["as_destructible"], false);
        assert!(imp_glb_out["splat_count"].as_u64().unwrap() > 0);

        // 10. Invalid numeric / enum flag guards return exit code 2 (validation)
        for bad_args in [
            vec!["splax", "asset", "export", "--preset", "floating_island", "--out", spz_path.to_str().unwrap(), "--spz-version", "9"],
            vec!["splax", "asset", "export", "--preset", "floating_island", "--out", glb_path.to_str().unwrap(), "--gltf-mode", "bad"],
            vec!["splax", "asset", "export", "--preset", "floating_island", "--out", vox_path.to_str().unwrap(), "--vox-voxel-size", "0"],
            vec!["splax", "asset", "stats", spz_path.to_str().unwrap(), "--max-splats", "0"],
            vec!["splax", "asset", "import", glb_path.to_str().unwrap(), "--preset", "retro_monolith", "--scale", "0"],
        ] {
            let cli_bad = Cli::try_parse_from(bad_args).unwrap();
            let e = dispatch_offline(&cli_bad).expect_err("invalid flag must fail");
            assert_eq!(e.code, 2);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_paint_sdf_modifier_and_sprite_extrude_offline_roundtrip_and_validation() {
        let tmp = std::env::temp_dir().join("splax_cli_authoring_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let scene_path = tmp.join("work.ron");

        // 1. Save authoring_showcase -> work.ron
        let cli_save = Cli::try_parse_from([
            "splax",
            "scene",
            "preset",
            "authoring_showcase",
            "--out",
            scene_path.to_str().unwrap(),
        ])
        .unwrap();
        dispatch_offline(&cli_save).expect("save authoring_showcase");

        // 2. Add SDF Twist modifier to entity #2 (PaintedRuneMonolith)
        let cli_mod = Cli::try_parse_from([
            "splax",
            "sdf",
            "add-modifier",
            "2",
            "--kind",
            "twist",
            "--axis",
            "y",
            "--strength",
            "0.75",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
        ])
        .unwrap();
        let mod_out = dispatch_offline(&cli_mod).expect("sdf add-modifier");
        assert!(mod_out["modifier_count"].as_u64().unwrap() >= 2);

        // 3. Paint stroke + decal + coat + clear on entity #2
        let cli_stroke = Cli::try_parse_from([
            "splax",
            "paint",
            "stroke",
            "2",
            "--pos",
            "0,0,0.4;0.2,0.1,0.4",
            "--color",
            "250,200,40",
            "--slot",
            "2",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
        ])
        .unwrap();
        dispatch_offline(&cli_stroke).expect("paint stroke");

        let cli_decal = Cli::try_parse_from([
            "splax",
            "paint",
            "decal",
            "2",
            "--pos",
            "0,0,0.42",
            "--stamp",
            "star",
            "--slot",
            "3",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
        ])
        .unwrap();
        dispatch_offline(&cli_decal).expect("paint decal");

        let cli_coat = Cli::try_parse_from([
            "splax",
            "paint",
            "coat",
            "2",
            "--axis",
            "0,1,0",
            "--min-dot",
            "0.6",
            "--slot",
            "5",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
        ])
        .unwrap();
        dispatch_offline(&cli_coat).expect("paint coat");

        // 4. Sprite extrude + convert to destructible
        let cli_sprite = Cli::try_parse_from([
            "splax",
            "sprite",
            "extrude",
            "--builtin",
            "heart",
            "--profile",
            "inflated",
            "--depth",
            "5",
            "--name",
            "CliHeart",
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
        ])
        .unwrap();
        let sp_out = dispatch_offline(&cli_sprite).expect("sprite extrude");
        let sp_id = sp_out["entity_id"].as_u64().expect("sprite entity_id");
        assert!(sp_out["splat_count"].as_u64().unwrap() > 100);

        let cli_to_dest = Cli::try_parse_from([
            "splax",
            "sprite",
            "to-destructible",
            &sp_id.to_string(),
            "--scene",
            scene_path.to_str().unwrap(),
            "--in-place",
        ])
        .unwrap();
        let d_out = dispatch_offline(&cli_to_dest).expect("sprite to-destructible");
        assert!(d_out["destruct"]["current_solid_count"].as_u64().unwrap() > 50);

        // 5. Validation (exit code 2) & NotFound (exit code 3) checks
        for (bad_args, expected_code) in [
            (
                vec!["splax", "paint", "decal", "2", "--pos", "0,0,0", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "paint", "stroke", "2", "--pos", "0,0,0", "--radius", "0", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "sdf", "add-modifier", "2", "--kind", "unknown_mod", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "sprite", "extrude", "--builtin", "invalid_sprite", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "paint", "stroke", "99999", "--pos", "0,0,0", "--preset", "authoring_showcase"],
                3,
            ),
            (
                vec!["splax", "sprite", "to-destructible", "99999", "--preset", "authoring_showcase"],
                3,
            ),
            (
                vec!["splax", "sprite", "extrude", "--builtin", "sword", "--depth", "0", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "sprite", "extrude", "--builtin", "sword", "--scale", "0,1,1", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "sdf", "add-modifier", "1", "--kind", "repeat", "--spacing", "0,1,1", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "sdf", "add-modifier", "1", "--kind", "repeat", "--count", "0", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "sdf", "add-modifier", "1", "--kind", "noise", "--octaves", "0", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "paint", "decal", "1", "--pos", "0,0,0", "--stamp", "star", "--right", "0,0,0", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "paint", "coat", "1", "--axis", "0,0,0", "--preset", "authoring_showcase"],
                2,
            ),
            (
                vec!["splax", "paint", "coat", "1", "--min-y", "5.0", "--max-y", "1.0", "--preset", "authoring_showcase"],
                2,
            ),
        ] {
            let cli_bad = Cli::try_parse_from(bad_args).unwrap();
            let err = dispatch_offline(&cli_bad).expect_err("must fail");
            assert_eq!(err.code, expected_code, "Unexpected exit code for: {}", err.message);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_gameplay_nav_char_trigger_offline_and_validation() {
        // 1. Trigger list on gameplay_arena
        let cli_trig = Cli::try_parse_from(["splax", "trigger", "list", "--preset", "gameplay_arena"])
            .expect("parse trigger list");
        let trig_res = dispatch_offline(&cli_trig).expect("trigger list");
        let trigs = trig_res.as_array().expect("trigger array");
        assert_eq!(trigs.len(), 3, "gameplay_arena must list 3 TriggerVolumeComp zones");

        // 2. Nav bake & path across WoodenBridge
        let cli_bake = Cli::try_parse_from(["splax", "nav", "bake", "--preset", "gameplay_arena"])
            .expect("parse nav bake");
        let bake_res = dispatch_offline(&cli_bake).expect("nav bake");
        assert!(
            bake_res["nav"]["snapshot"]["walkable_spans"]
                .as_u64()
                .unwrap_or(0)
                > 100
        );

        let cli_path = Cli::try_parse_from([
            "splax",
            "nav",
            "path",
            "--from",
            "-2.0,0.0,0.2",
            "--to",
            "2.4,0.0,0.2",
            "--preset",
            "gameplay_arena",
        ])
        .expect("parse nav path");
        let path_res = dispatch_offline(&cli_path).expect("nav path");
        assert_eq!(path_res["found"], true);
        assert!(path_res["waypoints"].as_array().unwrap().len() >= 2);

        // 3. Find PlayerKnight & PatrolGuard IDs via scene inspect
        let cli_list = Cli::try_parse_from(["splax", "scene", "inspect", "--preset", "gameplay_arena"])
            .expect("parse scene inspect");
        let ents = dispatch_offline(&cli_list).expect("scene inspect");
        let player_id = ents["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "PlayerKnight")
            .unwrap()["id"]
            .as_u64()
            .unwrap();
        let guard_id = ents["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["name"] == "PatrolGuard")
            .unwrap()["id"]
            .as_u64()
            .unwrap();

        // 4. Char inspect, move (offline headless KCC step!), & teleport
        let cli_move = Cli::try_parse_from([
            "splax",
            "char",
            "move",
            &player_id.to_string(),
            "--dx",
            "1.0",
            "--dz",
            "0.0",
            "--step-frames",
            "15",
            "--preset",
            "gameplay_arena",
        ])
        .expect("parse char move");
        let move_res = dispatch_offline(&cli_move).expect("char move");
        assert!(
            move_res["character"]["pos"][0].as_f64().unwrap() > -3.0,
            "PlayerKnight should move +X from -3.2: {move_res}"
        );

        let cli_goal = Cli::try_parse_from([
            "splax",
            "nav",
            "set-goal",
            &guard_id.to_string(),
            "--mode",
            "point",
            "--pos",
            "1.5,0.0,0.2",
            "--preset",
            "gameplay_arena",
        ])
        .expect("parse nav set-goal");
        dispatch_offline(&cli_goal).expect("nav set-goal");

        let cli_tp = Cli::try_parse_from([
            "splax",
            "char",
            "teleport",
            &player_id.to_string(),
            "--pos",
            "1.25,0.0,0.5",
            "--preset",
            "gameplay_arena",
        ])
        .expect("parse char teleport");
        dispatch_offline(&cli_tp).expect("char teleport");

        let trig_id = trigs[0]["entity"].as_u64().unwrap();
        let cli_trig_one = Cli::try_parse_from([
            "splax",
            "trigger",
            "inspect",
            "--entity",
            &trig_id.to_string(),
            "--preset",
            "gameplay_arena",
        ])
        .expect("parse trigger inspect");
        let trig_one = dispatch_offline(&cli_trig_one).expect("trigger inspect");
        assert_eq!(trig_one["entity"], trig_id);

        // 5. Validation errors must exit with code 2, missing entity/component with code 3
        let too_many_wps = (0..260).map(|i| format!("{i},0,0")).collect::<Vec<_>>().join(";");
        for (bad_args, expected_code) in [
            (
                vec!["splax", "nav", "path", "--from", "NaN,0,0", "--to", "1,0,0", "--preset", "gameplay_arena"],
                2,
            ),
            (
                vec!["splax", "nav", "set-goal", &guard_id.to_string(), "--mode", "bogus", "--preset", "gameplay_arena"],
                2,
            ),
            (
                vec!["splax", "nav", "set-goal", &guard_id.to_string(), "--mode", "patrol", "--waypoints", &too_many_wps, "--preset", "gameplay_arena"],
                2,
            ),
            (
                vec!["splax", "char", "move", &player_id.to_string(), "--dx", "NaN", "--preset", "gameplay_arena"],
                2,
            ),
            (
                vec!["splax", "char", "move", &player_id.to_string(), "--dx", "1.0", "--step-frames", "99999", "--preset", "gameplay_arena"],
                2,
            ),
            (
                vec!["splax", "char", "inspect", "999999", "--preset", "gameplay_arena"],
                3,
            ),
            (
                vec!["splax", "trigger", "inspect", "--entity", &player_id.to_string(), "--preset", "gameplay_arena"],
                3,
            ),
            (
                vec!["splax", "nav", "bake", "--entity", &player_id.to_string(), "--preset", "gameplay_arena"],
                3,
            ),
            (
                vec!["splax", "nav", "path", "--entity", &player_id.to_string(), "--from", "0,0,0", "--to", "1,0,0", "--preset", "gameplay_arena"],
                3,
            ),
            (
                vec!["splax", "nav", "inspect", "--entity", &player_id.to_string(), "--preset", "gameplay_arena"],
                3,
            ),
        ] {
            let parsed = Cli::try_parse_from(bad_args).unwrap();
            let err = dispatch_offline(&parsed).expect_err("must fail");
            assert_eq!(err.code, expected_code, "Unexpected code for: {}", err.message);
        }
    }

    #[test]
    fn cli_audio_offline_bounce_wwise_and_validation() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_cli_audio_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create tmp dir");

        // 1. Status & Buses on audio_showcase preset (flat top-level snapshot matching Live mode!)
        let cli_status = Cli::try_parse_from(["splax", "audio", "status", "--preset", "audio_showcase"])
            .expect("parse audio status");
        let st = dispatch_offline(&cli_status).expect("audio status");
        assert_eq!(st["mix_rate"], 48_000);
        assert!(st["buses"].as_array().unwrap().len() >= 6);
        assert!(st["scene"].is_object());

        let cli_buses = Cli::try_parse_from(["splax", "audio", "buses", "--preset", "audio_showcase"])
            .expect("parse audio buses");
        let buses = dispatch_offline(&cli_buses).expect("audio buses");
        assert!(buses["buses"].as_array().unwrap().iter().any(|b| b["name"] == "SFX"));

        // 2. BusSet + Play + RTPC + Switch + State + Bank + Backend
        let cli_bset = Cli::try_parse_from([
            "splax",
            "audio",
            "bus-set",
            "SFX",
            "--volume-db",
            "-6.5",
            "--mute",
            "false",
            "--preset",
            "audio_showcase",
        ])
        .expect("parse audio bus-set");
        let bset_out = dispatch_offline(&cli_bset).expect("audio bus-set");
        assert!((bset_out["bus"]["volume_db"].as_f64().unwrap() - (-6.5)).abs() < 1e-4);

        let cli_play = Cli::try_parse_from([
            "splax",
            "audio",
            "play",
            "Play_Bell_Toll",
            "--pos",
            "0.0,1.0,-2.0",
            "--step-frames",
            "12",
            "--preset",
            "audio_showcase",
        ])
        .expect("parse audio play");
        let play_out = dispatch_offline(&cli_play).expect("audio play");
        assert!(play_out["playing_id"].as_u64().unwrap() >= 1);
        assert!(
            play_out["rms_db"].as_f64().unwrap() > -50.0,
            "Bell toll should produce audible PCM energy: {play_out}"
        );

        let cli_rtpc = Cli::try_parse_from([
            "splax",
            "audio",
            "rtpc",
            "FireIntensity",
            "0.85",
            "--preset",
            "audio_showcase",
        ])
        .expect("parse audio rtpc");
        dispatch_offline(&cli_rtpc).expect("audio rtpc");

        let cli_state = Cli::try_parse_from([
            "splax",
            "audio",
            "state",
            "MusicState",
            "Combat",
            "--preset",
            "audio_showcase",
        ])
        .expect("parse audio state");
        let st_out = dispatch_offline(&cli_state).expect("audio state");
        assert_eq!(st_out["global_states"]["MusicState"], "Combat");

        let cli_bank = Cli::try_parse_from([
            "splax",
            "audio",
            "bank",
            "inspect",
            "--preset",
            "audio_showcase",
        ])
        .expect("parse audio bank inspect");
        let bk_out = dispatch_offline(&cli_bank).expect("audio bank inspect");
        assert!(!bk_out["loaded_banks"].as_array().unwrap().is_empty());

        let cli_backend = Cli::try_parse_from([
            "splax",
            "audio",
            "backend",
            "native",
            "--preset",
            "audio_showcase",
        ])
        .expect("parse audio backend");
        let be_out = dispatch_offline(&cli_backend).expect("audio backend");
        assert_eq!(be_out["active_backend"], "native_wwise_emulation");

        // 3. Deterministic offline WAV bounce + waveform/spectrogram PNG
        let wav_path = tmp.join("bounce.wav");
        let viz_path = tmp.join("bounce_viz.png");
        let cli_bounce = Cli::try_parse_from([
            "splax",
            "audio",
            "bounce",
            "--out",
            wav_path.to_str().unwrap(),
            "--viz-png",
            viz_path.to_str().unwrap(),
            "--frames",
            "24",
            "--event",
            "Play_Bell_Toll",
            "--preset",
            "audio_showcase",
        ])
        .expect("parse audio bounce");
        let bounce_out = dispatch_offline(&cli_bounce).expect("audio bounce");
        assert!(wav_path.exists(), "WAV file must exist");
        assert!(viz_path.exists(), "Waveform/spectrogram PNG must exist");
        assert!(std::fs::metadata(&wav_path).unwrap().len() > 10_000);
        assert_eq!(
            bounce_out["sample_frames"].as_u64().unwrap(),
            24 * 800,
            "24 frames @ 60Hz must capture exactly 19200 stereo frames (no double-tick!): {bounce_out}"
        );
        assert!(
            (bounce_out["duration_sec"].as_f64().unwrap() - 0.4).abs() < 1e-3,
            "24 frames @ 60Hz must be 0.4s: {bounce_out}"
        );
        assert!(bounce_out["rms_db"].as_f64().unwrap() > -50.0);

        // 4. Wwise info & SoundBanksInfo.json manifest parser
        let cli_winfo = Cli::try_parse_from(["splax", "audio", "wwise", "info"]).expect("wwise info");
        let winfo = dispatch_offline(&cli_winfo).expect("wwise info");
        assert_eq!(winfo["abi_version"], SPLAX_WWISE_ABI_VERSION);

        let manifest_path = tmp.join("SoundBanksInfo.json");
        std::fs::write(
            &manifest_path,
            r#"{
              "SoundBanksInfo": {
                "Platform": "Windows",
                "BasePlatform": "Windows",
                "SoundBanks": [{
                  "Id": "1355168291",
                  "ShortName": "Main",
                  "Path": "Main.bnk",
                  "IncludedEvents": [
                    { "Id": "2385628198", "Name": "Play_Footstep" },
                    { "Id": "111222333", "Name": "Play_Bell_Toll" }
                  ]
                }]
              }
            }"#,
        )
        .expect("write SoundBanksInfo.json");
        let cli_parse = Cli::try_parse_from([
            "splax",
            "audio",
            "wwise",
            "parse-manifest",
            manifest_path.to_str().unwrap(),
        ])
        .expect("parse wwise manifest");
        let parsed_manifest = dispatch_offline(&cli_parse).expect("wwise parse-manifest");
        assert_eq!(parsed_manifest["events"].as_array().unwrap().len(), 2);

        // 5. Validation errors (exit code 2) & NotFound errors (exit code 3)
        let missing_manifest = tmp.join("does_not_exist.json");
        for (bad_args, expected_code) in [
            (
                vec!["splax", "audio", "bus-set", "SFX", "--volume-db", "NaN", "--preset", "audio_showcase"],
                2,
            ),
            (
                vec!["splax", "audio", "bus-set", "SFX", "--volume-db", "99.0", "--preset", "audio_showcase"],
                2,
            ),
            (
                vec!["splax", "audio", "bus-set", "NoSuchBus", "--volume-db", "-3.0", "--preset", "audio_showcase"],
                3,
            ),
            (
                vec!["splax", "audio", "play", "   ", "--preset", "audio_showcase"],
                2,
            ),
            (
                vec!["splax", "audio", "play", "Play_Bell_Toll", "--entity", "999999", "--preset", "audio_showcase"],
                3,
            ),
            (
                vec!["splax", "audio", "rtpc", "PlayerSpeed", "NaN", "--preset", "audio_showcase"],
                2,
            ),
            (
                vec!["splax", "audio", "switch", "Surface", "Stone", "--entity", "999999", "--preset", "audio_showcase"],
                3,
            ),
            (
                vec!["splax", "audio", "backend", "bogus_backend", "--preset", "audio_showcase"],
                2,
            ),
            (
                vec!["splax", "audio", "bounce", "--out", wav_path.to_str().unwrap(), "--frames", "0", "--preset", "audio_showcase"],
                2,
            ),
            (
                vec!["splax", "audio", "bounce", "--out", wav_path.to_str().unwrap(), "--frames", "9999", "--preset", "audio_showcase"],
                2,
            ),
            (
                vec!["splax", "audio", "wwise", "parse-manifest", missing_manifest.to_str().unwrap()],
                3,
            ),
            (
                vec!["splax", "audio", "wwise", "waapi", "--args-json", "[1,2,3]"],
                2,
            ),
        ] {
            let parsed = Cli::try_parse_from(bad_args).unwrap();
            let err = dispatch_offline(&parsed).expect_err("must fail");
            assert_eq!(err.code, expected_code, "Unexpected exit code for: {}", err.message);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn phase3_cli_project_sdk_openrpc_and_schema_end_to_end() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_phase3_cli_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let proj_dir = tmp.join("NeonArena");
        let pak_path = tmp.join("dist").join("neon.splaxpak");

        // 1. `splax init`
        let cli_init = Cli::try_parse_from([
            "splax",
            "init",
            "NeonArena",
            "--dir",
            proj_dir.to_str().unwrap(),
            "--template",
            "action-rpg",
        ])
        .unwrap();
        let init_out = dispatch_offline(&cli_init).expect("splax init must succeed");
        assert_eq!(init_out["project"], "NeonArena");
        assert!(proj_dir.join("splax.project.ron").exists());
        assert!(proj_dir.join(".splax/types/splax.d.luau").exists());

        // 2. `splax doctor`
        let cli_doc = Cli::try_parse_from([
            "splax",
            "--project",
            proj_dir.to_str().unwrap(),
            "doctor",
        ])
        .unwrap();
        let doc_out = dispatch_offline(&cli_doc).expect("splax doctor must succeed");
        assert_eq!(doc_out["healthy"], true, "doctor output: {doc_out}");

        // 3. `splax script types`, `splax script check`, `splax script test`
        let cli_types = Cli::try_parse_from([
            "splax",
            "--project",
            proj_dir.to_str().unwrap(),
            "script",
            "types",
        ])
        .unwrap();
        dispatch_offline(&cli_types).expect("splax script types");

        let cli_check = Cli::try_parse_from([
            "splax",
            "--project",
            proj_dir.to_str().unwrap(),
            "script",
            "check",
        ])
        .unwrap();
        let chk_out = dispatch_offline(&cli_check).expect("splax script check");
        assert!(chk_out["checked_count"].as_u64().unwrap_or(0) >= 2);

        let cli_test = Cli::try_parse_from([
            "splax",
            "--project",
            proj_dir.to_str().unwrap(),
            "script",
            "test",
        ])
        .unwrap();
        let test_out = dispatch_offline(&cli_test).expect("splax script test");
        assert_eq!(test_out["failed_count"], 0);

        // 4. `splax ui inspect`, `click`, `set-text` on starter scene
        let main_scene = proj_dir.join("scenes/main.ron");
        let cli_ui_insp = Cli::try_parse_from([
            "splax",
            "--scene",
            main_scene.to_str().unwrap(),
            "ui",
            "inspect",
        ])
        .unwrap();
        let ui_out = dispatch_offline(&cli_ui_insp).expect("splax ui inspect");
        assert!(ui_out["canvas_count"].as_u64().unwrap_or(0) >= 1);

        let cli_ui_click = Cli::try_parse_from([
            "splax",
            "--scene",
            main_scene.to_str().unwrap(),
            "ui",
            "click",
            "boost_btn",
        ])
        .unwrap();
        let click_out = dispatch_offline(&cli_ui_click).expect("splax ui click boost_btn");
        assert_eq!(click_out["clicked"], "boost_btn");

        let updated_scene = tmp.join("main_updated.ron");
        let cli_ui_txt = Cli::try_parse_from([
            "splax",
            "--scene",
            main_scene.to_str().unwrap(),
            "--out",
            updated_scene.to_str().unwrap(),
            "ui",
            "set-text",
            "score_label",
            "SCORE: 999",
        ])
        .unwrap();
        let txt_out = dispatch_offline(&cli_ui_txt).expect("splax ui set-text");
        assert_eq!(txt_out["updated"]["text"], "SCORE: 999");
        assert!(updated_scene.exists());

        // 5. `splax prefab inspect`
        let coin_prefab = proj_dir.join("prefabs/coin.prefab.ron");
        let cli_prefab = Cli::try_parse_from([
            "splax",
            "prefab",
            "inspect",
            coin_prefab.to_str().unwrap(),
        ])
        .unwrap();
        let pf_out = dispatch_offline(&cli_prefab).expect("splax prefab inspect");
        assert_eq!(pf_out["name"], "GoldCoin");

        // 6. `splax pack` -> open strictly via `ProjectContext::open_pak`
        let cli_pack = Cli::try_parse_from([
            "splax",
            "--project",
            proj_dir.to_str().unwrap(),
            "pack",
            "--out",
            pak_path.to_str().unwrap(),
        ])
        .unwrap();
        let pack_out = dispatch_offline(&cli_pack).expect("splax pack");
        assert!(pack_out["file_count"].as_u64().unwrap_or(0) >= 4);
        assert!(pak_path.exists());
        let pak_ctx = engine_vfs::ProjectContext::open_pak(&pak_path).expect("open_pak must succeed");
        assert_eq!(pak_ctx.manifest.name, "NeonArena");
        assert!(pak_ctx.vfs.exists_res("res://scenes/main.ron"));

        // 7. `splax rpc discover` (OpenRPC 1.3.2) & `splax schema dump` validation (Exit Code 2 on unknown)
        let cli_rpc = Cli::try_parse_from(["splax", "rpc", "discover"]).unwrap();
        let rpc_doc = dispatch_offline(&cli_rpc).expect("splax rpc discover");
        assert_eq!(rpc_doc["openrpc"], "1.3.2");
        assert!(rpc_doc["methods"].as_array().map(|a| a.len()).unwrap_or(0) >= 20);

        let cli_schema_openrpc = Cli::try_parse_from(["splax", "schema", "dump", "--target", "openrpc"]).unwrap();
        let schema_orpc = dispatch_offline(&cli_schema_openrpc).expect("schema dump openrpc");
        assert_eq!(schema_orpc["openrpc"], "1.3.2");

        let cli_schema_bad = Cli::try_parse_from(["splax", "schema", "dump", "--target", "not_a_real_schema"]).unwrap();
        let bad_err = dispatch_offline(&cli_schema_bad).expect_err("unknown schema must fail");
        assert_eq!(bad_err.code, exit_code::VALIDATION);

        // 8. `splax camera set --patch` & `splax style set --patch`
        let cli_cam = Cli::try_parse_from([
            "splax",
            "--json",
            "--scene",
            main_scene.to_str().unwrap(),
            "camera",
            "set",
            "--patch",
            r#"{"yaw":1.25,"distance":9.5,"pixel_snap":true}"#,
        ])
        .unwrap();
        let cam_out = dispatch_offline(&cli_cam).expect("camera set --patch");
        assert!((cam_out["camera"]["distance"].as_f64().unwrap() - 9.5).abs() < 1e-4);

        let cli_style = Cli::try_parse_from([
            "splax",
            "--json",
            "--scene",
            main_scene.to_str().unwrap(),
            "style",
            "set",
            "--patch",
            r#"{"pixel_scale":4,"outline_enabled":false}"#,
        ])
        .unwrap();
        let style_out = dispatch_offline(&cli_style).expect("style set --patch");
        assert_eq!(style_out["settings"]["pixel_scale"], 4);
        assert_eq!(style_out["settings"]["outline_enabled"], false);

        // 9. `splax save clear` safety guard (missing --key/--all -> Exit Code 2)
        let cli_save_bad = Cli::try_parse_from([
            "splax",
            "--project",
            proj_dir.to_str().unwrap(),
            "save",
            "clear",
        ])
        .unwrap();
        let save_err = dispatch_offline(&cli_save_bad).expect_err("save clear without flags must fail");
        assert_eq!(save_err.code, exit_code::VALIDATION);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn phase4_external_closed_source_game_e2e_and_visual_renders() {
        use engine_ecs::components::{CameraComp, DirectionalLightComp, ScriptComp};
        use engine_runtime::host::EngineHost;
        use engine_splat::sdf::SdfShape;
        use engine_ui::{UiAnchor, UiCanvasComp, UiNode};
        use std::collections::BTreeMap;

        engine_scene::plugins::ensure_builtin_components_registered();
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        // 1. Create a brand-new external closed-source game project COMPLETELY OUTSIDE `d:\Dev\SplaX`
        let tmp = std::env::temp_dir().join(format!(
            "splax_ext_closed_source_game_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let ext_dir = tmp.join("NeonDungeon");
        let pak_path = tmp.join("dist").join("neon_dungeon.splaxpak");

        let init_out =
            project_cmds::run_init("NeonDungeon", Some(&ext_dir), InitTemplate::ActionRpg)
                .expect("run_init external game");
        assert_eq!(init_out["project"], "NeonDungeon");

        // 2. Customize external game strictly via data + Luau (ZERO Rust edits, ZERO engine-samples!)
        // 2a. Write Level 2 scene (`scenes/level2.ron`) with distinct violet/emerald crystal sanctuary
        let mut lvl2 = engine_ecs::world::GameWorld::new(engine_ecs::world::SceneMeta {
            name: "NeonDungeon — Level 2 Sanctuary".into(),
            default_res: 0.12,
            background: [0.13, 0.08, 0.22],
            ..Default::default()
        });
        lvl2.spawn_blueprint(
            EntityBlueprint {
                name: "SanctuarySun".into(),
                transform: Transform {
                    rot_deg: [-38.0, -28.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("directional_light", &DirectionalLightComp::default()),
        );
        lvl2.spawn_blueprint(
            EntityBlueprint {
                name: "SanctuaryCam".into(),
                transform: Transform {
                    pos: [0.0, 3.2, 7.4],
                    rot_deg: [-20.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("camera", &CameraComp::default()),
        );
        lvl2.spawn_blueprint(
            EntityBlueprint {
                name: "SanctuaryFloor".into(),
                transform: Transform {
                    pos: [0.0, -0.25, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::RoundBox {
                        half_extents: [4.6, 0.25, 4.6],
                        radius: 0.06,
                    },
                    ..Default::default()
                },
            )
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [108, 72, 146],
                    ..Default::default()
                },
            ),
        );
        // Crystal monoliths flanking Level 2
        for (idx, pos) in [([-2.0, 0.9, -1.2], [240, 198, 68]), ([2.0, 0.9, -1.2], [72, 232, 196])]
            .iter()
            .enumerate()
        {
            lvl2.spawn_blueprint(
                EntityBlueprint {
                    name: format!("CrystalPillar_{idx}"),
                    transform: Transform {
                        pos: pos.0,
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Cylinder {
                            radius: 0.48,
                            half_height: 0.95,
                        },
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: pos.1,
                        ..Default::default()
                    },
                ),
            );
        }
        let hero2 = lvl2.spawn_blueprint(
            EntityBlueprint {
                name: "Hero".into(),
                transform: Transform {
                    pos: [0.0, 0.65, 0.2],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Capsule {
                        radius: 0.34,
                        half_height: 0.48,
                    },
                    ..Default::default()
                },
            )
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [94, 240, 178],
                    ..Default::default()
                },
            )
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/player".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );
        let mut hud2 = UiCanvasComp::default();
        let mut p2 = UiNode::panel("hud_panel", UiAnchor::TopLeft, [10.0, 10.0], [212.0, 78.0]);
        p2.bg_color = [28, 16, 48, 232];
        p2.children.push(UiNode::label(
            "level_label",
            "LVL 2 SANCTUARY",
            UiAnchor::TopLeft,
            [8.0, 6.0],
        ));
        p2.children.push(UiNode::label(
            "score_label",
            "SCORE: 0",
            UiAnchor::TopLeft,
            [8.0, 28.0],
        ));
        p2.children.push(UiNode::progress_bar(
            "hp_bar",
            UiAnchor::TopLeft,
            [8.0, 52.0],
            [192.0, 16.0],
            1.0,
            [94, 240, 178, 255],
        ));
        hud2.root.children.push(p2);
        let mut tag2 =
            UiNode::world_anchor("hero_tag", Some(hero2.0), [0.0, 1.15, 0.0], [108.0, 22.0]);
        tag2.text = "LVL2 HERO".into();
        hud2.root.children.push(tag2);
        lvl2.spawn_blueprint(
            EntityBlueprint {
                name: "MainHud".into(),
                ..Default::default()
            }
            .with_comp("ui_canvas", &hud2),
        );
        SceneDoc::from_world(&lvl2)
            .save_ron(&ext_dir.join("scenes/level2.ron"))
            .expect("save level2.ron");

        // 2b. Upgrade Autoload Singleton (`scripts/autoloads/game_manager.luau`)
        std::fs::write(
            ext_dir.join("scripts/autoloads/game_manager.luau"),
            r#"local GameManager = {}

function GameManager.on_ready(ctx, self)
    ctx.game_state.score = ctx.game_state.score or 0
    ctx.game_state.level = ctx.game_state.level or 1
    ctx.bus.on("ui.spawn_coin", function(_payload, c)
        c.game_state.score = (c.game_state.score or 0) + 50
        c.world.spawn_prefab("res://prefabs/coin.prefab.ron", {
            name = "LootCoinA",
            pos = { 1.35, 0.45, 0.45 },
        })
        c.world.spawn_prefab("res://prefabs/coin.prefab.ron", {
            name = "LootCoinB",
            pos = { -1.35, 0.45, 0.55 },
        })
        c.ui.set_text("score_label", "SCORE: " .. tostring(c.game_state.score))
        c.ui.set_progress("hp_bar", 0.85)
        c.camera.look_at({ 0.0, 0.6, 0.0 })
        c.storage.save_json("user://save.json", {
            score = c.game_state.score,
            level = c.game_state.level,
        })
    end)
    ctx.bus.on("level.next", function(_payload, c)
        c.game_state.level = 2
        c.storage.save_json("user://save.json", {
            score = c.game_state.score or 0,
            level = 2,
        })
        c.scene.load("res://scenes/level2.ron")
    end)
end

function GameManager.on_scene_loaded(ctx, self, uri)
    local sc = ctx.game_state.score or 0
    ctx.ui.set_text("score_label", "SCORE: " .. tostring(sc))
    ctx.ui.set_text("level_label", "LVL 2 SAVED:" .. tostring(sc))
end

return GameManager
"#,
        )
        .expect("write autoload");

        // 2c. Add a Luau unit test script (`scripts/behaviors/rules_test.luau`)
        std::fs::write(
            ext_dir.join("scripts/behaviors/rules_test.luau"),
            r#"local T = {}
function T.on_ready(ctx, self)
    local cfg = ctx.data.load_json("res://data/config.json")
    assert(cfg ~= nil, "config.json must load via res://")
    ctx.log("rules_test passed")
end
return T
"#,
        )
        .expect("write rules_test.luau");

        // 3. Validate external project with `splax doctor` & `splax script test`
        let doc = project_cmds::run_doctor(Some(&ext_dir)).expect("doctor external game");
        assert_eq!(doc["healthy"], true, "doctor: {doc}");
        let test_res = sdk_cmds::run_script_test_offline(Some(&ext_dir), None, 1).expect("script test");
        assert_eq!(test_res["failed_count"], 0);
        assert!(test_res["passed_count"].as_u64().unwrap_or(0) >= 1);

        let shot_dir = std::env::var("SPLAX_PHASE4_SHOT_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let shot1_path = shot_dir
            .as_ref()
            .map(|d| d.join("sdk_external_game_hud.png"))
            .unwrap_or_else(|| tmp.join("sdk_external_game_hud.png"));
        let shot2_path = shot_dir
            .as_ref()
            .map(|d| d.join("sdk_prefab_runtime_spawn.png"))
            .unwrap_or_else(|| tmp.join("sdk_prefab_runtime_spawn.png"));
        let shot3_path = shot_dir
            .as_ref()
            .map(|d| d.join("sdk_scene_transition_autoload.png"))
            .unwrap_or_else(|| tmp.join("sdk_scene_transition_autoload.png"));
        let shot4_path = shot_dir
            .as_ref()
            .map(|d| d.join("sdk_splaxpak_shipping_render.png"))
            .unwrap_or_else(|| tmp.join("sdk_splaxpak_shipping_render.png"));

        // 4. Boot clean closed-source `EngineHost::new_with_project` on external DirVfs (NO engine-samples!)
        let proj = engine_vfs::ProjectContext::discover(Some(&ext_dir)).expect("discover ext");
        let mut host = EngineHost::new_with_project(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            800,
            480,
            proj,
            None,
        );
        host.preview_game_camera = true;
        host.adopt_primary_camera();
        host.enter_play();
        for _ in 0..4 {
            host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 800, 480);
        }

        // Shot 1: External project Level 1 + Pixel HUD
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": shot1_path.display().to_string(), "scale": 2 }),
        )
        .expect("render shot 1");
        assert!(shot1_path.exists());

        // 5. Click `boost_btn` -> Luau spawns `res://prefabs/coin.prefab.ron`, updates HUD & saves user://save.json
        let click_out = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.ui_click",
                serde_json::json!({ "node_id": "boost_btn" }),
            )
            .expect("click boost_btn");
        assert_eq!(click_out["clicked"], "boost_btn");
        for _ in 0..4 {
            host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 800, 480);
        }
        let ui_after_click = host
            .handle_rpc(&gpu.device, &gpu.queue, "engine.ui_inspect", serde_json::json!({}))
            .expect("ui_inspect");
        assert!(
            ui_after_click.to_string().contains("SCORE: 50"),
            "HUD score must update to SCORE: 50: {ui_after_click}"
        );

        // Shot 2: Runtime prefab spawn + updated pixel HUD
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": shot2_path.display().to_string(), "scale": 2 }),
        )
        .expect("render shot 2");
        assert!(shot2_path.exists());

        // 6. Trigger `ctx.scene.load("res://scenes/level2.ron")` via Autoload bus event
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.script_run",
            serde_json::json!({ "source": "ctx.bus.emit('level.next', {})" }),
        )
        .expect("emit level.next");
        for _ in 0..4 {
            host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 800, 480);
        }
        assert!(host.mode.is_playing(), "Scene transition must remain in Play mode");
        assert!(
            host.active_world().meta.name.contains("Level 2"),
            "Expected Level 2 scene, got: {}",
            host.active_world().meta.name
        );
        let ui_lvl2 = host
            .handle_rpc(&gpu.device, &gpu.queue, "engine.ui_inspect", serde_json::json!({}))
            .expect("ui_inspect lvl2");
        assert!(
            ui_lvl2.to_string().contains("LVL 2 SAVED:50"),
            "Autoload must preserve score across ctx.scene.load: {ui_lvl2}"
        );
        // Verify `user://save.json` persisted on disk!
        let saved_bytes = host
            .project
            .vfs
            .read_user_bytes("user://save.json")
            .expect("user://save.json must exist");
        let saved_json: serde_json::Value =
            serde_json::from_slice(&saved_bytes).expect("valid save.json");
        assert_eq!(saved_json["score"], 50);
        assert_eq!(saved_json["level"], 2);

        // Shot 3: Level 2 Sanctuary with Autoload-persisted score
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": shot3_path.display().to_string(), "scale": 2 }),
        )
        .expect("render shot 3");
        assert!(shot3_path.exists());

        // 7. Pack into `.splaxpak`, DELETE loose directory, boot strictly from `ProjectContext::open_pak`!
        let pack_out = project_cmds::run_pack(Some(&ext_dir), &pak_path).expect("run_pack");
        assert!(pack_out["file_count"].as_u64().unwrap_or(0) >= 6);
        let _ = std::fs::remove_dir_all(&ext_dir);
        assert!(!ext_dir.exists(), "Loose external directory must be gone before shipping .splaxpak test");

        let pak_proj = engine_vfs::ProjectContext::open_pak(&pak_path).expect("open_pak");
        let mut pak_host = EngineHost::new_with_project(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            800,
            480,
            pak_proj,
            None,
        );
        pak_host.preview_game_camera = true;
        pak_host.adopt_primary_camera();
        pak_host.enter_play();
        for _ in 0..4 {
            pak_host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 800, 480);
        }

        // Shot 4: Shipping `.splaxpak` render (must match Shot 1 pixel-identically!)
        pak_host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.render_shot",
                serde_json::json!({ "out": shot4_path.display().to_string(), "scale": 2 }),
            )
            .expect("render shot 4");
        assert!(shot4_path.exists());

        let diff = diff_png_files(&shot1_path, &shot4_path, None, 0.05, 5.0)
            .expect("diff shot1 vs shot4");
        assert!(
            diff.rmse < 0.01,
            "Loose DirVfs (shot1) and packed SplaxPakVfs (shot4) must match! rmse={}",
            diff.rmse
        );
        let diff_spawn = diff_png_files(&shot1_path, &shot2_path, None, 1.0, 100.0)
            .expect("diff shot1 vs shot2");
        assert!(
            diff_spawn.rmse > 0.005,
            "Spawning coins + updating HUD must visibly change frame! rmse={}",
            diff_spawn.rmse
        );
        let diff_lvl2 = diff_png_files(&shot1_path, &shot3_path, None, 1.0, 100.0)
            .expect("diff shot1 vs shot3");
        assert!(
            diff_lvl2.rmse > 0.05,
            "Transitioning to Level 2 Sanctuary must visibly change scene! rmse={}",
            diff_lvl2.rmse
        );

        let _ = pak_host.project.vfs.delete_user("user://save.json");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v03_m3_doctor_strict_and_offline_bake_splats_and_bake_script() {
        use engine_render_config::render_ext::{
            CustomBindingRef, CustomBufDesc, CustomBufKind, CustomPassDesc, CustomPassKind,
            CustomRenderGraphSpec, CustomRenderHook,
        };
        use engine_ecs::components::{CustomRenderPassComp, PrefabRefComp};
        use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
        use engine_scene::scene_doc::SceneDoc;
        use engine_splat::sdf::{CsgOp, SdfShape};
        use engine_splat::{PixelMaterialComp, ProceduralSdfComp};

        engine_scene::plugins::ensure_builtin_components_registered();
        let tmp = std::env::temp_dir().join(format!("splax_v03_m3_cli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("scenes")).unwrap();
        std::fs::create_dir_all(tmp.join("shaders")).unwrap();
        std::fs::create_dir_all(tmp.join("scripts")).unwrap();
        std::fs::create_dir_all(tmp.join("assets/baked")).unwrap();

        let manifest = engine_vfs::ProjectManifest {
            name: "V03M3Cli".to_string(),
            startup_scene: "res://scenes/post_only.ron".to_string(),
            ..Default::default()
        };
        manifest.save_ron(&tmp.join("splax.project.ron")).unwrap();

        // 1. Write a .rgraph.ron with >4KB ParamBuf (warning in normal mode, error in --strict)
        let rgraph = CustomRenderGraphSpec {
            name: "warn_big_param".to_string(),
            hook: CustomRenderHook::AfterStylize,
            enabled: true,
            priority: 0,
            textures: Vec::new(),
            buffers: vec![CustomBufDesc {
                name: "big_uniform".to_string(),
                kind: CustomBufKind::Uniform,
                size_bytes: 5_120,
                initial_floats: Vec::new(),
            }],
            passes: vec![CustomPassDesc {
                id: "p0".to_string(),
                kind: CustomPassKind::FullscreenFragment,
                shader_uri: String::new(),
                inline_wgsl: None,
                entry_point: "main".to_string(),
                bindings: vec![CustomBindingRef::EngineTex("stylized_virtual".to_string())],
                color_targets: vec![CustomBindingRef::EngineTarget("stylized_virtual".to_string())],
            }],
        };
        std::fs::write(
            tmp.join("shaders/warn.rgraph.ron"),
            ron::ser::to_string_pretty(&rgraph, Default::default()).unwrap(),
        )
        .unwrap();

        // 2. Scene with CustomRenderPassComp and 0 3DGS geometry + separate scene with missing prefab_ref URI
        let mut post_only = GameWorld::new(SceneMeta::default());
        post_only.spawn_blueprint(
            EntityBlueprint {
                name: "PostOnly".to_string(),
                ..Default::default()
            }
            .with_comp(
                "custom_render_pass",
                &CustomRenderPassComp {
                    graph_uri: "res://shaders/warn.rgraph.ron".to_string(),
                    enabled: true,
                    params: Default::default(),
                },
            ),
        );
        SceneDoc::from_world(&post_only)
            .save_ron(&tmp.join("scenes/post_only.ron"))
            .unwrap();

        let mut broken_prefab = GameWorld::new(SceneMeta::default());
        broken_prefab.spawn_blueprint(
            EntityBlueprint {
                name: "MissingPrefab".to_string(),
                ..Default::default()
            }
            .with_comp(
                "prefab_ref",
                &PrefabRefComp {
                    source_uri: "res://prefabs/does_not_exist.prefab.ron".to_string(),
                    overrides: Default::default(),
                },
            ),
        );
        SceneDoc::from_world(&broken_prefab)
            .save_ron(&tmp.join("scenes/broken_prefab.ron"))
            .unwrap();

        let doc_strict = project_cmds::run_doctor_with_opts(Some(&tmp), true).unwrap();
        assert_eq!(doc_strict["healthy"], false);
        let issues = doc_strict["issues"].as_array().unwrap();
        assert!(
            issues.iter().any(|v| v.as_str().unwrap_or("").contains("warning threshold")),
            "doctor --strict must flag >4KB ParamBuf as error: {issues:?}"
        );
        assert!(
            issues.iter().any(|v| v.as_str().unwrap_or("").contains("0 3DGS/surface geometry")),
            "doctor --strict must flag 0-geometry custom pass scene: {issues:?}"
        );
        assert!(
            issues.iter().any(|v| v.as_str().unwrap_or("").contains("missing prefab")),
            "doctor --strict must flag missing prefab_ref URI: {issues:?}"
        );

        // 3. Test `splax scene bake-splats` on a multi-SDF scene grouped by tag -> .spz + baked_scene.ron
        let mut sdf_world = GameWorld::new(SceneMeta::default());
        sdf_world.spawn_blueprint(
            EntityBlueprint {
                name: "StoneA".to_string(),
                tags: vec!["corridor".to_string()],
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.6 },
                    op: CsgOp::Union,
                    res_override: Some(0.14),
                    ..ProceduralSdfComp::default()
                },
            )
            .with_comp("material", &PixelMaterialComp::default()),
        );
        let sdf_scene_path = tmp.join("scenes/sdf_world.ron");
        SceneDoc::from_world(&sdf_world)
            .save_ron(&sdf_scene_path)
            .unwrap();
        let bake_out_dir = tmp.join("assets/baked");
        let bake_res = sdk_cmds::run_scene_bake_splats_offline(
            Some(&tmp),
            "res://scenes/sdf_world.ron",
            &bake_out_dir,
            "spz",
            "tag",
            None,
            None,
        )
        .unwrap();
        assert_eq!(bake_res["baked_sdf_entities"], 1);
        assert!(bake_res["total_splats_baked"].as_u64().unwrap_or(0) > 0);
        assert!(bake_out_dir.join("corridor.spz").is_file());
        let baked_doc = SceneDoc::load_from_path(&bake_out_dir.join("baked_scene.ron")).unwrap();
        assert!(baked_doc.entities.iter().any(|bp| bp.has_comp("splat_asset_ref")));
        assert!(!baked_doc.entities.iter().any(|bp| bp.has_comp("sdf")));

        // 4. Test `splax asset bake-script` -> executes Luau `on_ready` and writes .spz
        let script_path = tmp.join("scripts/bake_prop.luau");
        std::fs::write(
            &script_path,
            r#"
local M = {}
function M.on_ready(ctx, self)
    ctx.splat.update_range(ctx.owner, 0, {
        { pos = { 0, 0, 0 }, scale = { 0.4, 0.2, 0.2 }, rot = { 0, 0, 0.38268, 0.92388 }, color = { 240, 120, 40 }, opacity = 0.95 },
        { pos = { 0.5, 0.2, 0 }, scale = { 0.3, 0.3, 0.3 }, color = { 40, 200, 240 }, opacity = 0.9 },
    })
end
return M
"#,
        )
        .unwrap();
        let script_spz = tmp.join("assets/baked/from_script.spz");
        let script_bake_res = sdk_cmds::run_asset_bake_script_offline(
            Some(&tmp),
            &script_path.display().to_string(),
            &script_spz,
            128,
        )
        .unwrap();
        assert_eq!(script_bake_res["splats_exported"], 2);
        assert!(script_spz.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_offline_project_vfs_inspect_and_verify_from_outside_cwd() {
        let tmp = std::env::temp_dir().join("splax_cli_vfs_project_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let proj = tmp.join("game");
        std::fs::create_dir_all(proj.join("assets/splats")).unwrap();
        std::fs::create_dir_all(proj.join("scenes")).unwrap();

        // 1. Write splax.project.ron
        let mut manifest = engine_vfs::ProjectManifest::default();
        manifest.name = "MechTest".to_string();
        manifest
            .save_ron(&proj.join(engine_vfs::PROJECT_MANIFEST_FILENAME))
            .unwrap();

        // 2. Export a small valid .spz into game/assets/splats/box.spz
        let spz_file = proj.join("assets/splats/box.spz");
        let exp_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "export",
            "--preset",
            "floating_island",
            "--out",
            spz_file.to_str().unwrap(),
        ])
        .unwrap();
        dispatch_offline(&exp_cli).expect("export box.spz");
        assert!(spz_file.is_file());

        // 3. Author game/scenes/showcase.ron referencing res://assets/splats/box.spz
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = engine_ecs::world::GameWorld::new(engine_ecs::world::SceneMeta::default());
        let _eid = world.spawn_blueprint(
            engine_ecs::world::EntityBlueprint {
                name: "MechTorso".into(),
                ..Default::default()
            }
            .with_comp(
                "splat_asset",
                &engine_ecs::components::SplatAssetRefComp {
                    source_uri: Some("res://assets/splats/box.spz".to_string()),
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();
        let scene_path = proj.join("scenes/showcase.ron");
        SceneDoc::from_world(&world)
            .save_ron(&scene_path)
            .unwrap();

        // 4. Run inspect state-graph & verify WITHOUT changing CWD, using --project <proj>
        let sg_cli = Cli::try_parse_from([
            "splax",
            "--project",
            proj.to_str().unwrap(),
            "--scene",
            scene_path.to_str().unwrap(),
            "inspect",
            "state-graph",
        ])
        .unwrap();
        let sg = dispatch_offline(&sg_cli).expect("inspect state-graph with --project");
        assert!(
            sg["total_splats"].as_u64().unwrap() > 0,
            "Expected non-zero splats via --project VFS mount, got: {sg}"
        );

        let verify_cli = Cli::try_parse_from([
            "splax",
            "--project",
            proj.to_str().unwrap(),
            "--scene",
            scene_path.to_str().unwrap(),
            "verify",
            "--checks",
            "geometry",
        ])
        .unwrap();
        let rep = dispatch_offline(&verify_cli).expect("verify with --project");
        assert_eq!(rep["passed"], true, "Expected PASS when asset loads: {rep}");
        assert!(rep["total_splats"].as_u64().unwrap() > 0);

        // 5. Also works WITHOUT --project by auto-detecting splax.project.ron upward from --scene!
        let sg_auto_cli = Cli::try_parse_from([
            "splax",
            "--scene",
            scene_path.to_str().unwrap(),
            "inspect",
            "state-graph",
        ])
        .unwrap();
        let sg_auto = dispatch_offline(&sg_auto_cli).expect("inspect state-graph upward detect");
        assert!(sg_auto["total_splats"].as_u64().unwrap() > 0);

        // 6. Missing res:// asset must FAIL verify with Geometry error (NEVER 100/100 PASS!)
        let mut broken_world =
            engine_ecs::world::GameWorld::new(engine_ecs::world::SceneMeta::default());
        let _bid = broken_world.spawn_blueprint(
            engine_ecs::world::EntityBlueprint {
                name: "MissingMech".into(),
                ..Default::default()
            }
            .with_comp(
                "splat_asset",
                &engine_ecs::components::SplatAssetRefComp {
                    source_uri: Some("res://assets/splats/missing_mech.spz".to_string()),
                    ..Default::default()
                },
            ),
        );
        broken_world.rebuild_children_and_transforms();
        let broken_scene = proj.join("scenes/broken.ron");
        SceneDoc::from_world(&broken_world)
            .save_ron(&broken_scene)
            .unwrap();

        let bad_verify_cli = Cli::try_parse_from([
            "splax",
            "--project",
            proj.to_str().unwrap(),
            "--scene",
            broken_scene.to_str().unwrap(),
            "verify",
            "--checks",
            "all",
        ])
        .unwrap();
        let bad_rep = dispatch_offline(&bad_verify_cli).expect("verify broken scene");
        assert_eq!(bad_rep["passed"], false, "Broken asset must FAIL verify: {bad_rep}");
        assert!(bad_rep["score"].as_f64().unwrap() < 100.0);
        assert!(bad_rep["error_count"].as_u64().unwrap() >= 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_asset_convert_help_validation_and_spz_warning() {
        // 1. Verify --help lists key enum values and preprocessing switches
        let mut cmd = <Cli as clap::CommandFactory>::command();
        let asset_cmd = cmd.find_subcommand_mut("asset").unwrap();
        let conv_cmd = asset_cmd.find_subcommand_mut("convert").unwrap();
        let help = conv_cmd.render_long_help().to_string();
        for needle in [
            "spxg2",
            "spxg",
            "spz",
            "bottom_center",
            "z_up",
            "gaussian-spz",
            "--fix-winding",
            "--recompute-normals",
            "--ignore-normal-map",
        ] {
            assert!(
                help.contains(needle),
                "asset convert --help missing '{needle}':\n{help}"
            );
        }

        // 2. Verify strict validation rejects typos on --pivot-mode / --up-axis
        let tmp = std::env::temp_dir().join("splax_cli_convert_val_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let glb_in = tmp.join("cube.glb");
        let spz_out = tmp.join("cube.spz");

        let exp_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "export",
            "--preset",
            "floating_island",
            "--out",
            glb_in.to_str().unwrap(),
            "--gltf-mode",
            "mesh",
        ])
        .unwrap();
        dispatch_offline(&exp_cli).expect("export test glb");

        for bad_args in [
            vec![
                "splax",
                "asset",
                "convert",
                glb_in.to_str().unwrap(),
                "--out",
                spz_out.to_str().unwrap(),
                "--pivot-mode",
                "botom_typo",
            ],
            vec![
                "splax",
                "asset",
                "convert",
                glb_in.to_str().unwrap(),
                "--out",
                spz_out.to_str().unwrap(),
                "--up-axis",
                "w_up",
            ],
        ] {
            let cli_bad = Cli::try_parse_from(bad_args).unwrap();
            let err = dispatch_offline(&cli_bad).expect_err("typo enum must fail");
            assert_eq!(err.code, 2);
        }

        // 3. Verify kebab-case aliases + preprocessing flags + GLB->SPZ lossiness warning
        let ok_cli = Cli::try_parse_from([
            "splax",
            "asset",
            "convert",
            glb_in.to_str().unwrap(),
            "--out",
            spz_out.to_str().unwrap(),
            "--format",
            "spz",
            "--pivot-mode",
            "bottom-center",
            "--up-axis",
            "y-up",
            "--fix-winding",
            "--recompute-normals",
            "--ignore-normal-map",
            "--max-splats",
            "2000",
        ])
        .unwrap();
        let res = dispatch_offline(&ok_cli).expect("glb -> spz convert with aliases & flags");
        assert!(res["splat_count"].as_u64().unwrap() > 0);
        let warnings = res["warnings"].as_array().expect("expected warnings array for GLB->SPZ");
        assert!(
            warnings.iter().any(|w| w.as_str().unwrap_or("").contains("spxg2")),
            "Expected GLB->SPZ warning recommending spxg2, got {:?}",
            warnings
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

fn find_scene_audio_bank_entity(world: &engine_ecs::world::GameWorld) -> Option<EntityId> {
    world.entity_ids().iter().copied().find(|&id| {
        world.is_effective_active(id)
            && world
                .hecs_entity(id)
                .map(|e| world.ecs.get::<&AudioBankComp>(e).is_ok())
                .unwrap_or(false)
    })
}

fn parse_cli_audio_backend(kind: &str) -> Result<AudioBackendKind, CliErr> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(AudioBackendKind::Auto),
        "native" | "godot" => Ok(AudioBackendKind::Native),
        "wwise" | "ak" => Ok(AudioBackendKind::Wwise),
        "null" | "silent" | "none" => Ok(AudioBackendKind::Null),
        other => Err(CliErr::validation(format!(
            "Unknown audio backend '{other}' (expected: auto, native, wwise, null)"
        ))),
    }
}

fn validate_cli_audio_bus_set(bus: &str, volume_db: Option<f32>) -> Result<(), CliErr> {
    if bus.trim().is_empty() {
        return Err(CliErr::validation("Audio bus name cannot be empty"));
    }
    if let Some(db) = volume_db {
        if !db.is_finite() || !(-80.0..=12.0).contains(&db) {
            return Err(CliErr::validation(
                "--volume-db must be a finite number in [-80, 12]",
            ));
        }
    }
    Ok(())
}

fn validate_cli_audio_bounce(
    out: &Path,
    frames: u32,
    event: Option<&str>,
    viz_png: Option<&Path>,
) -> Result<(), CliErr> {
    if out.as_os_str().to_string_lossy().trim().is_empty() {
        return Err(CliErr::validation("--out path cannot be empty"));
    }
    if frames == 0 || frames > 3600 {
        return Err(CliErr::validation(format!(
            "--frames must be in 1..=3600 (got {frames})"
        )));
    }
    if let Some(ev) = event {
        if ev.trim().is_empty() {
            return Err(CliErr::validation("--event cannot be empty"));
        }
    }
    if let Some(p) = viz_png {
        if p.as_os_str().to_string_lossy().trim().is_empty() {
            return Err(CliErr::validation("--viz-png path cannot be empty"));
        }
    }
    Ok(())
}

fn build_wwise_info_json(live_inspect: Option<serde_json::Value>) -> serde_json::Value {
    let expected_lib = WwiseDynamicBridge::default_library_filename();
    let discovered = WwiseDynamicBridge::discover_library_path().map(|p| p.display().to_string());
    serde_json::json!({
        "abi_version": SPLAX_WWISE_ABI_VERSION,
        "expected_library": expected_lib,
        "discovered_library_path": discovered,
        "bridge_source_dir": "native/wwise_capi",
        "fnv1_play_footstep": wwise_fnv1_hash("Play_Footstep"),
        "live_audio_inspect": live_inspect,
    })
}

fn parse_cli_wwise_manifest(path: &Path) -> Result<serde_json::Value, CliErr> {
    if !path.exists() {
        return Err(CliErr::not_found(format!(
            "Wwise manifest file '{}' not found",
            path.display()
        )));
    }
    let manifest = WwiseManifest::load_from_path(path).map_err(CliErr::validation)?;
    serde_json::to_value(manifest).map_err(|e| CliErr::internal(e.to_string()))
}

pub(crate) fn resolve_cli_abs_path(p: &Path) -> Result<PathBuf, CliErr> {
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        let cwd = std::env::current_dir()
            .map_err(|e| CliErr::internal(format!("Failed to get current_dir: {e}")))?;
        Ok(cwd.join(p))
    }
}

fn run_cli_waapi(
    endpoint: &str,
    uri: &str,
    args_json: &str,
) -> Result<serde_json::Value, CliErr> {
    if endpoint.trim().is_empty() || uri.trim().is_empty() {
        return Err(CliErr::validation(
            "--endpoint and --uri cannot be empty",
        ));
    }
    let args: serde_json::Value = serde_json::from_str(args_json)
        .map_err(|e| CliErr::validation(format!("Invalid --args-json: {e}")))?;
    if !args.is_object() {
        return Err(CliErr::validation(
            "--args-json must be a JSON object (e.g. '{\"from\": ...}')",
        ));
    }
    let endpoint = endpoint.trim();
    let uri = uri.trim();
    let payload = serde_json::json!({
        "uri": uri,
        "args": args,
        "options": serde_json::json!({}),
    });
    let agent = ureq::AgentBuilder::new()
        .timeout(std::time::Duration::from_millis(600))
        .build();
    let resp = agent
        .post(endpoint)
        .set("Content-Type", "application/json")
        .send_json(payload)
        .map_err(|e| {
            CliErr::internal(format!("WAAPI request to '{endpoint}' ({uri}) failed: {e}"))
        })?;
    resp.into_json::<serde_json::Value>()
        .map_err(|e| CliErr::internal(format!("Failed to parse WAAPI JSON response: {e}")))
}

fn is_missing_entity_or_component_err(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("not found")
        || lower.contains("has no ")
        || lower.contains("has neither ")
        || lower.contains("no navgridcomp")
        || lower.contains("no active navgridcomp")
}

fn validate_cli_char_move(
    dx: f32,
    dz: f32,
    duration: Option<f32>,
    step_frames: u32,
) -> Result<(), CliErr> {
    if !dx.is_finite() || !dz.is_finite() {
        return Err(CliErr::validation("--dx and --dz must be finite numbers"));
    }
    if let Some(d) = duration {
        if !d.is_finite() || d < 0.0 || d > 60.0 {
            return Err(CliErr::validation(
                "--duration must be a finite number in [0, 60]",
            ));
        }
    }
    if step_frames > 3600 {
        return Err(CliErr::validation(
            "--step-frames must be <= 3600 (60s @ 60Hz)",
        ));
    }
    Ok(())
}

fn build_cli_nav_goal(
    mode: &str,
    pos: Option<&str>,
    target: Option<u64>,
    waypoints: Option<&str>,
    loop_patrol: bool,
    wait: f32,
    repath_dist: f32,
) -> Result<NavGoal, CliErr> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "idle" | "stop" => Ok(NavGoal::Idle),
        "point" | "goto" => {
            let raw = pos.ok_or_else(|| CliErr::validation("--mode point requires --pos X,Y,Z"))?;
            let p = parse_vec3_csv(raw, "--pos")?;
            Ok(NavGoal::Point { pos: p })
        }
        "follow" | "entity" => {
            let tid = target.ok_or_else(|| {
                CliErr::validation("--mode follow requires --target <ENTITY_ID>")
            })?;
            if !repath_dist.is_finite() || repath_dist <= 0.0 {
                return Err(CliErr::validation("--repath-dist must be finite and > 0"));
            }
            Ok(NavGoal::FollowEntity {
                target_entity: tid,
                repath_distance: repath_dist,
            })
        }
        "patrol" => {
            let raw = waypoints.ok_or_else(|| {
                CliErr::validation("--mode patrol requires --waypoints X1,Y1,Z1;X2,Y2,Z2")
            })?;
            if !wait.is_finite() || wait < 0.0 {
                return Err(CliErr::validation("--wait must be finite and >= 0"));
            }
            let mut wps = Vec::new();
            for seg in raw.split(';') {
                let s = seg.trim();
                if s.is_empty() {
                    continue;
                }
                wps.push(parse_vec3_csv(s, "--waypoints")?);
            }
            if wps.is_empty() {
                return Err(CliErr::validation(
                    "--waypoints must contain at least 1 valid X,Y,Z point",
                ));
            }
            if wps.len() > 256 {
                return Err(CliErr::validation(format!(
                    "--waypoints exceeds maximum 256 points (got {})",
                    wps.len()
                )));
            }
            Ok(NavGoal::Patrol {
                waypoints: wps,
                loop_patrol,
                wait_seconds: wait,
            })
        }
        other => Err(CliErr::validation(format!(
            "Unknown --mode '{other}' (expected: idle, point, follow, patrol)"
        ))),
    }
}

fn parse_cli_gltf_mode(s: &str) -> Result<GltfExportMode, CliErr> {
    match s.trim().to_ascii_lowercase().as_str() {
        "mesh" | "triangle_mesh" | "triangles" => Ok(GltfExportMode::TriangleMesh),
        "gaussian" | "gaussian_splat" | "khr" => Ok(GltfExportMode::GaussianSplat),
        "gaussian-spz" | "gaussian_splat_spz" | "spz" | "khr_spz" => {
            Ok(GltfExportMode::GaussianSplatSpz)
        }
        "surface-nets" | "surface_nets" | "surfacenets" | "watertight" => {
            Ok(GltfExportMode::SurfaceNetsMesh)
        }
        other => Err(CliErr::validation(format!(
            "Invalid --gltf-mode '{other}' (expected: mesh, surface-nets, gaussian, or gaussian-spz)"
        ))),
    }
}

fn resolve_cli_export_format(
    explicit: Option<&str>,
    out_path: &Path,
) -> Result<AssetFormat, CliErr> {
    if let Some(f) = explicit {
        AssetFormat::from_str_name(f).ok_or_else(|| {
            CliErr::validation(format!(
                "Unknown --format '{f}' (expected: spxg2, spxg, bin, spz, ply, compressed.ply, splat, glb, gltf, obj, stl, vox)"
            ))
        })
    } else {
        AssetFormat::from_path(out_path).ok_or_else(|| {
            CliErr::validation(format!(
                "Cannot infer export format from '{}'; specify --format explicitly (spxg2, spxg, bin, spz, ply, compressed.ply, splat, glb, gltf, obj, stl, vox)",
                out_path.display()
            ))
        })
    }
}

fn parse_cli_pivot_mode(s: &str) -> Result<engine_assets::codecs::PivotMode, CliErr> {
    match s.trim().to_ascii_lowercase().as_str() {
        "keep_origin" | "keep-origin" | "origin" => Ok(engine_assets::codecs::PivotMode::KeepOrigin),
        "center" => Ok(engine_assets::codecs::PivotMode::Center),
        "bottom_center" | "bottom-center" | "bottom" => {
            Ok(engine_assets::codecs::PivotMode::BottomCenter)
        }
        other => Err(CliErr::validation(format!(
            "Invalid --pivot-mode '{other}' (expected: keep_origin, center, or bottom_center)"
        ))),
    }
}

fn parse_cli_up_axis(s: &str) -> Result<engine_assets::codecs::UpAxis, CliErr> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(engine_assets::codecs::UpAxis::Auto),
        "y_up" | "y-up" | "yup" | "y" => Ok(engine_assets::codecs::UpAxis::YUp),
        "z_up" | "z-up" | "zup" | "z" => Ok(engine_assets::codecs::UpAxis::ZUp),
        other => Err(CliErr::validation(format!(
            "Invalid --up-axis '{other}' (expected: auto, y_up, or z_up)"
        ))),
    }
}

fn parse_material_weight(value: &str) -> Result<(usize, f32), String> {
    let (index, weight) = value.split_once('=').ok_or("expected INDEX=WEIGHT")?;
    let index = index.parse().map_err(|_| "invalid material index")?;
    let weight = weight.parse().map_err(|_| "invalid sampling weight")?;
    if !(0.01..=256.0).contains(&weight) {
        return Err("sampling weight must be in 0.01..=256".into());
    }
    Ok((index, weight))
}

fn validate_cli_asset_convert_numeric_args(
    unit_scale: f32,
    normalize_extent: Option<f32>,
    adaptive_detail: Option<f32>,
    max_tex_dim: Option<u32>,
) -> Result<(), CliErr> {
    if !unit_scale.is_finite() || unit_scale <= 0.0 {
        return Err(CliErr::validation("--unit-scale must be finite and > 0"));
    }
    if let Some(ne) = normalize_extent {
        if !ne.is_finite() || ne <= 0.0 {
            return Err(CliErr::validation(
                "--normalize-extent must be finite and > 0",
            ));
        }
    }
    if let Some(ad) = adaptive_detail {
        if !ad.is_finite() || ad < 0.0 {
            return Err(CliErr::validation(
                "--adaptive-detail must be finite and >= 0",
            ));
        }
    }
    if max_tex_dim == Some(0) {
        return Err(CliErr::validation("--max-tex-dim must be >= 1"));
    }
    Ok(())
}

fn validate_cli_asset_import_args(
    res: Option<f32>,
    max_splats: Option<u32>,
    x: f32,
    y: f32,
    z: f32,
    scale: f32,
) -> Result<(), CliErr> {
    if let Some(r) = res {
        if !r.is_finite() || r <= 0.0 {
            return Err(CliErr::validation("--res must be finite and > 0"));
        }
    }
    if max_splats == Some(0) {
        return Err(CliErr::validation("--max-splats must be >= 1"));
    }
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(CliErr::validation("--x/--y/--z must be finite numbers"));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CliErr::validation("--scale must be finite and > 0"));
    }
    Ok(())
}

fn validate_cli_asset_export_args(
    res: Option<f32>,
    vox_voxel_size: Option<f32>,
    spz_version: u32,
) -> Result<(), CliErr> {
    if let Some(r) = res {
        if !r.is_finite() || r <= 0.0 {
            return Err(CliErr::validation("--res must be finite and > 0"));
        }
    }
    if let Some(vs) = vox_voxel_size {
        if !vs.is_finite() || vs <= 0.0 {
            return Err(CliErr::validation("--vox-voxel-size must be finite and > 0"));
        }
    }
    if spz_version != 2 && spz_version != 3 {
        return Err(CliErr::validation("--spz-version must be 2 or 3"));
    }
    Ok(())
}
