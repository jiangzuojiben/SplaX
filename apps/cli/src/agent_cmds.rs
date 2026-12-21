//! Agent-Native 3D Modeling CLI Subcommands:
//! - `splax layout solve` (Declarative spatial constraint solver respecting human locks)
//! - `splax verify` (Multi-level deterministic verifier + optional session regression guard)
//! - `splax inspect state-graph | entity-sheet | id-map | compare | health` (Read-only visual & structural inspection)
//! - `splax pipeline ...` (6-stage harness, human entity locks, spatial pins, Best-of-K branches, 3-tier memory)

use crate::rpc_client::RpcClient;
use crate::{CliErr, load_offline_state, load_offline_state_with_project};
use clap::{Args, Subcommand};
use engine_command::bus::{CommandBus, EngineState};
use engine_command::command::{CommandSource, EngineCommand};
use engine_ecs::components::{EntityId, Name};
use engine_gpu::context::GpuContext;
use engine_gpu::splat_pool::GpuSplatPool;
use engine_pipeline::{
    DiagnosticLesson, ModelingRecipe, PipelineSession, PipelineStage, append_lesson, save_recipe,
    search_memory,
};
use engine_render::observability::{
    analyze_rgba_render_health, compose_before_after_diff_triptych, render_entity_id_overlay_map,
    render_labeled_multiview_sheet,
};
use engine_render::pipeline::SplatRenderer;
use engine_render::settings::DebugView;
use engine_scene::layout_solver::{
    EntityRef, SpatialConstraint, compute_entity_world_aabb, solve_spatial_constraints,
};
use engine_scene::scene_doc::{
    SceneDoc, assemble_scene_instances, collect_scene_lighting_input,
    expand_prefab_refs_in_world_collecting, resolve_effective_render_settings,
    resolve_primary_camera,
};
use engine_scene::verifier::{
    VerificationConfig, build_scene_state_graph_with_vfs, verify_scene_with_vfs,
};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Subcommand)]
pub enum LayoutAction {
    /// Solve declarative spatial constraints (OnTopOf, GroundSnap, SnapSocket, FlushAgainst, MinClearance, KeepInsideBounds, DistributeAlongSpline)
    Solve {
        /// JSON array of SpatialConstraint objects, or path to a .json file containing them
        #[arg(long)]
        constraints: String,
        /// Comma-separated EntityIds locked against movement (automatically merged with active pipeline locks)
        #[arg(long)]
        locked: Option<String>,
        /// Maximum Gauss-Seidel relaxation iterations
        #[arg(long, default_value_t = 8)]
        iterations: usize,
    },
}

#[derive(Args)]
pub struct VerifyArgs {
    /// Preset or comma-separated checks: fast | all | geometry,support,clearance,connectivity,scale,physics
    #[arg(long, default_value = "fast")]
    pub checks: String,
    /// Maximum vertical gap above support before flagging as floating (meters)
    #[arg(long, default_value_t = 0.15)]
    pub float_tol: f32,
    /// Maximum solid AABB penetration depth before flagging as interpenetration (meters)
    #[arg(long, default_value_t = 0.08)]
    pub max_pen: f32,
    /// Optional checkpoint label to record into the active `.splax/runs/active.json` pipeline session
    #[arg(long)]
    pub record_checkpoint: Option<String>,
    /// Optional render path associated with the recorded verification snapshot
    #[arg(long)]
    pub render_path: Option<String>,
    /// Maximum allowed score regression before triggering rollback recommendation
    #[arg(long, default_value_t = 5.0)]
    pub max_regression: f32,
}

#[derive(Subcommand)]
pub enum InspectAction {
    /// Emit compact LLM-friendly SceneStateGraph (entities, transforms, world AABBs, sockets, inferred relations)
    StateGraph,
    /// Render a read-only 2x2 FRONT/RIGHT/TOP/ISO multi-view sheet tightly framed around an entity (never mutates MainCamera)
    EntitySheet {
        /// Entity ID or exact entity Name
        #[arg(long)]
        entity: String,
        /// Output PNG path
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 320)]
        tile_w: u32,
        #[arg(long, default_value_t = 240)]
        tile_h: u32,
        /// Isolate the target entity (hide unrelated geometry during read-only inspection in offline mode)
        #[arg(long)]
        isolate: bool,
    },
    /// Render a FirePlace-inspired color-coded Entity-ID overlay PNG with stamped #ID badges + JSON legend
    IdMap {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 640)]
        width: u32,
        #[arg(long, default_value_t = 360)]
        height: u32,
    },
    /// Compose a labeled BEFORE | AFTER | DIFF 3-panel visual comparison triptych + RMSE report
    Compare {
        #[arg(long)]
        before: PathBuf,
        #[arg(long)]
        after: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run automated RenderHealth check (Final luminance / exposure clipping + NanInfDetector pixel audit)
    Health {
        #[arg(long, default_value_t = 480)]
        width: u32,
        #[arg(long, default_value_t = 270)]
        height: u32,
    },
}

#[derive(Subcommand)]
pub enum PipelineAction {
    /// Initialize a new 6-stage agentic modeling session under `.splax/runs/<run_id>/session.json`
    Init {
        #[arg(long)]
        goal: String,
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long, default_value = "smooth_3dgs")]
        style: String,
        /// Repeatable modeling requirements (e.g. --req "Hero arch grounded" --req "Clear courtyard path")
        #[arg(long = "req")]
        requirements: Vec<String>,
    },
    /// Inspect the active (or specified) pipeline session state, stage, locks, pins, and history
    Status {
        #[arg(long)]
        run_id: Option<String>,
    },
    /// Advance to the next stage (or jump to an explicit stage: intake|blockout|geometry|lookdev|verify|finalize)
    Advance {
        #[arg(long)]
        stage: Option<String>,
    },
    /// Lock an EntityId so neither layout solver nor agent edits may move/delete it
    LockEntity { id: u64 },
    /// Unlock a previously locked EntityId
    UnlockEntity { id: u64 },
    /// Add a human spatial feedback pin to the active session
    PinAdd {
        #[arg(long)]
        note: String,
        #[arg(long)]
        entity: Option<u64>,
        #[arg(long)]
        entity_name: Option<String>,
        #[arg(long, default_value = "0,0,0", allow_hyphen_values = true)]
        pos: String,
    },
    /// Mark a human spatial feedback pin as resolved
    PinResolve {
        pin_id: u64,
        #[arg(long, default_value_t = true)]
        resolved: bool,
    },
    /// Record a Best-of-K candidate branch evaluation in the active session
    BranchRecord {
        #[arg(long)]
        name: String,
        #[arg(long)]
        base: String,
        #[arg(long)]
        score: f32,
        #[arg(long)]
        passed: bool,
        #[arg(long)]
        render: Option<String>,
        #[arg(long, default_value = "")]
        note: String,
    },
    /// Select the highest-scoring passing Best-of-K candidate branch
    BranchSelect,
    /// Save an entity (or whole scene) as a verified reusable ModelingRecipe in `.splax/memory/recipes/`
    MemorySaveRecipe {
        #[arg(long)]
        name: String,
        #[arg(long)]
        summary: String,
        #[arg(long, default_value = "")]
        tags: String,
        #[arg(long)]
        entity: Option<String>,
        #[arg(long, default_value_t = 95.0)]
        score: f32,
    },
    /// Append a reusable DiagnosticLesson to `.splax/memory/lessons.jsonl`
    MemoryAddLesson {
        #[arg(long)]
        symptom: String,
        #[arg(long)]
        root_cause: String,
        #[arg(long)]
        fix: String,
        #[arg(long, default_value = "")]
        tags: String,
    },
    /// Search verified procedural recipes & diagnostic lessons in `.splax/memory/`
    MemorySearch {
        #[arg(long)]
        query: String,
        #[arg(long, default_value_t = 5)]
        limit: usize,
    },
}

#[derive(Subcommand)]
pub enum McpAction {
    /// Start the SplaX JSON-RPC 2.0 Stdio MCP server for external AI agents
    Serve,
}

#[derive(Subcommand)]
pub enum PtcAction {
    /// Execute a sandboxed Luau Authoring PTC script inside ONE atomic undoable transaction
    Run {
        /// Path to a `.luau` PTC script file (mutually exclusive with `--inline`)
        file: Option<PathBuf>,
        /// Inline Luau PTC source snippet
        #[arg(long)]
        inline: Option<String>,
        /// Validate & simulate the entire PTC transaction, then roll back with zero side effects
        #[arg(long)]
        dry_run: bool,
        /// Maximum entities allowed to spawn in this transaction (capped at 500)
        #[arg(long, default_value_t = 256)]
        max_spawns: usize,
    },
}

#[derive(Subcommand)]
pub enum WorkflowAction {
    /// List built-in and custom `.splax/workflows/*.workflow.json` templates + active run
    List,
    /// Initialize a strict extensible workflow run (e.g. `modeling_strict` or `gameplay_feature`)
    Init {
        #[arg(long, default_value = "modeling_strict")]
        template: String,
        #[arg(long)]
        goal: String,
        #[arg(long)]
        run_id: Option<String>,
        #[arg(long, default_value = "smooth_3dgs")]
        style: String,
        #[arg(long = "req")]
        requirements: Vec<String>,
    },
    /// Inspect active WorkflowRun stage, scope gate, attached reference images, and rework tickets
    Status,
    /// Attach a DesignDoc, ReferenceImage, ViewportCapture, EntitySheet, Checkpoint, or Note
    Attach {
        #[arg(long)]
        node: Option<String>,
        #[arg(long, default_value = "reference_image")]
        kind: String,
        #[arg(long)]
        title: String,
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        capture_viewport: bool,
    },
    /// Human Director approval for a gated workflow node (e.g. approving Reference Images)
    Approve {
        #[arg(long)]
        node: Option<String>,
        #[arg(long, default_value_t = true)]
        approved: bool,
        #[arg(long)]
        note: Option<String>,
    },
    /// Evaluate exit gate & advance (at VerificationGate, runs deterministic verifier & auto-reworks on failure)
    Advance {
        #[arg(long)]
        note: Option<String>,
        #[arg(long)]
        approve: bool,
    },
    /// Explicitly send workflow back to a previous node (e.g. `reference` or `design`) with reason
    Rework {
        #[arg(long)]
        node: String,
        #[arg(long)]
        reason: String,
    },
    /// Audited Admin Override: jump to target stage with mandatory audit reason
    Override {
        #[arg(long)]
        node: String,
        #[arg(long)]
        reason: String,
    },
    /// Legally skip the current stage if it is marked `optional: true` (e.g. `optical_finishing` in `color_grading_di`)
    Skip {
        #[arg(long)]
        note: Option<String>,
    },
    /// Export an existing template to `.splax/workflows/<new_id>.workflow.json` for customization
    ExportTemplate {
        #[arg(long, default_value = "modeling_strict")]
        from: String,
        #[arg(long)]
        new_id: String,
        #[arg(long)]
        name: Option<String>,
    },
}

#[derive(Subcommand)]
pub enum HarnessAction {
    /// Launch the external standalone `splax-harness` Unreal-Canvas desktop window
    Open {
        #[arg(long, default_value = "auto")]
        attach: String,
        #[arg(long)]
        workflow: Option<String>,
    },
}

#[derive(Subcommand)]
pub enum LightingAction {
    /// Spawn, remove, or inspect temporary Lookdev 18% Matte Grey Ball + Mirror Chrome Ball probes
    LookdevRig {
        /// `spawn` | `remove` | `status`
        action: String,
        #[arg(long)]
        target_entity: Option<String>,
        #[arg(long, default_value_t = 0.32)]
        radius: f32,
    },
    /// Run style-agnostic Film+Game Lighting QC (NaN/budget, 18% Grey Ball ratio, Hero readability, Color Script drift)
    Audit {
        #[arg(long = "hero")]
        hero_entities: Vec<String>,
        #[arg(long)]
        color_script: Option<PathBuf>,
        #[arg(long, default_value_t = 32)]
        max_lights: usize,
        #[arg(long, default_value_t = 6)]
        max_shadow_lights: usize,
        #[arg(long)]
        require_lookdev_removed: bool,
    },
    /// Save, apply, or list reusable Master Light Rig presets (`.splax/memory/light_rigs/<id>.lightrig.json`)
    Rig {
        /// `save` | `apply` | `list`
        action: String,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = "")]
        description: String,
        #[arg(long, default_value = "")]
        tags: String,
    },
}

#[derive(Subcommand)]
pub enum ColorAction {
    /// Render 2x2 broadcast/DI Video Scopes PNG (Luma Waveform, RGB Parade, Vectorscope + Skin I-Line, Histogram)
    Scopes {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 640)]
        width: u32,
        #[arg(long, default_value_t = 360)]
        height: u32,
    },
    /// Run style-agnostic DI Color Grading QC (NaN/Inf, single-channel clipping, dynamic range, Ref Still drift)
    Audit {
        #[arg(long)]
        ref_still: Option<PathBuf>,
        #[arg(long, default_value_t = 18.0)]
        max_channel_clip_pct: f32,
        #[arg(long, default_value_t = 0.08)]
        min_dynamic_range_span: f32,
        #[arg(long, default_value_t = 480)]
        width: u32,
        #[arg(long, default_value_t = 270)]
        height: u32,
    },
    /// Bidirectional Iridas/DaVinci .cube 3D LUT tool (`import` | `clear` | `export` | `inspect`)
    Lut {
        /// `import` | `clear` | `export` | `inspect`
        action: String,
        #[arg(long)]
        path: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        intensity: f32,
        #[arg(long, default_value = "srgb_display")]
        domain: String,
        #[arg(long, default_value = "SplaX_DI_Grade_33")]
        title: String,
    },
    /// Save, apply, or list reusable Show Look presets (`.splax/memory/color_looks/<id>.look.json`)
    Look {
        /// `save` | `apply` | `list`
        action: String,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = "")]
        description: String,
        #[arg(long, default_value_t = true)]
        include_optical: bool,
        #[arg(long, default_value = "")]
        tags: String,
    },
}

fn workspace_root(project: Option<&Path>) -> PathBuf {
    if let Some(p) = project {
        return p.to_path_buf();
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn parse_csv_u64(raw: &str) -> Result<Vec<u64>, CliErr> {
    let mut out = Vec::new();
    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let id = part
            .parse::<u64>()
            .map_err(|_| CliErr::validation(format!("Invalid EntityId '{part}'")))?;
        out.push(id);
    }
    Ok(out)
}

fn parse_v3(s: &str) -> Result<[f32; 3], CliErr> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| CliErr::validation(format!("Invalid vec3 '{s}'")))?;
    if parts.len() != 3 || !parts.iter().all(|v| v.is_finite()) {
        return Err(CliErr::validation(format!("Invalid vec3 '{s}'")));
    }
    Ok([parts[0], parts[1], parts[2]])
}

pub fn parse_verify_config(args: &VerifyArgs) -> Result<VerificationConfig, CliErr> {
    let mut cfg = VerificationConfig::default();
    cfg.float_tolerance_m = args.float_tol.max(0.01);
    cfg.max_penetration_m = args.max_pen.max(0.005);
    cfg.checks = engine_runtime::harness_bridge::parse_verify_checks_str(&args.checks)
        .map_err(CliErr::validation)?;
    Ok(cfg)
}

fn load_constraints_arg(raw: &str) -> Result<Vec<SpatialConstraint>, CliErr> {
    let trimmed = raw.trim();
    let json_text = if trimmed.starts_with('[') || trimmed.starts_with('{') {
        trimmed.to_string()
    } else {
        let p = Path::new(trimmed);
        std::fs::read_to_string(p).map_err(|e| {
            CliErr::validation(format!("Failed reading constraints file '{}': {e}", p.display()))
        })?
    };
    if json_text.trim_start().starts_with('{') {
        let one: SpatialConstraint = serde_json::from_str(&json_text)
            .map_err(|e| CliErr::validation(format!("Invalid SpatialConstraint JSON: {e}")))?;
        Ok(vec![one])
    } else {
        serde_json::from_str(&json_text)
            .map_err(|e| CliErr::validation(format!("Invalid SpatialConstraint array JSON: {e}")))
    }
}

fn collect_effective_locks(workspace: &Path, explicit_locked: Option<&str>) -> Result<Vec<u64>, CliErr> {
    let mut set: HashSet<u64> = HashSet::new();
    if let Ok(Some(sess)) = PipelineSession::load_active(workspace) {
        for id in sess.spec.locked_entities {
            set.insert(id);
        }
    }
    if let Some(raw) = explicit_locked {
        for id in parse_csv_u64(raw)? {
            set.insert(id);
        }
    }
    let mut out: Vec<u64> = set.into_iter().collect();
    out.sort_unstable();
    Ok(out)
}

fn resolve_entity_ref_str(world: &engine_ecs::world::GameWorld, raw: &str) -> Option<EntityId> {
    if let Ok(id) = raw.trim().parse::<u64>() {
        EntityRef::Id(id).resolve(world)
    } else {
        EntityRef::Name(raw.trim().to_string()).resolve(world)
    }
}

pub(crate) fn build_offline_gpu_bundle(
    state: &mut EngineState,
    width: u32,
    height: u32,
) -> Result<(GpuContext, SplatRenderer, GpuSplatPool, Vec<engine_splat::types::SplatGpu>, engine_render::settings::RenderSettings), CliErr> {
    let gpu = GpuContext::new_headless().map_err(CliErr::internal)?;
    let assembled = assemble_scene_instances(&state.world, &mut state.assets, None);
    let mut pool = GpuSplatPool::new(&gpu.device, assembled.local_splats.len().max(1));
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
    state.set_scene_metrics(
        assembled.bounds_min,
        assembled.bounds_max,
        assembled.local_splats.len(),
    );
    if let Some((scene_cam, _)) = resolve_primary_camera(&state.world, &state.camera) {
        state.camera = scene_cam;
    } else {
        state
            .camera
            .frame_bounds(state.scene_center(), state.scene_radius());
    }
    let eff_settings = resolve_effective_render_settings(&state.world, &state.settings);
    let sc = eff_settings.pixel_scale.clamp(1, 8);
    let mut renderer = SplatRenderer::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        width.max(96),
        height.max(64),
        sc,
        state.active_palette(),
        &eff_settings,
    );
    renderer.set_scene_lighting(collect_scene_lighting_input(
        &state.world,
        assembled.bounds_min,
        assembled.bounds_max,
        &eff_settings,
    ));
    renderer.set_scene_volumes(engine_runtime::volume_sync::collect_scene_volumes(
        &state.world,
        &mut state.assets,
        0.0,
        eff_settings.volume.use_mip1,
    ));
    Ok((gpu, renderer, pool, assembled.local_splats, eff_settings))
}

// ── Live RPC Handlers ────────────────────────────────────────────────────────

pub fn run_layout_live(
    rpc: &RpcClient,
    action: &LayoutAction,
    project: Option<&Path>,
) -> Result<Value, CliErr> {
    let ws = workspace_root(project);
    match action {
        LayoutAction::Solve {
            constraints,
            locked,
            iterations,
        } => {
            let list = load_constraints_arg(constraints)?;
            let locked_ids = collect_effective_locks(&ws, locked.as_deref())?;
            rpc.call(
                "engine.layout_solve",
                json!({
                    "constraints": list,
                    "locked_entities": locked_ids,
                    "max_iterations": iterations,
                }),
            )
            .map_err(CliErr::from_rpc)
        }
    }
}

pub fn run_verify_live(
    rpc: &RpcClient,
    args: &VerifyArgs,
    project: Option<&Path>,
) -> Result<Value, CliErr> {
    let cfg = parse_verify_config(args)?;
    let val = rpc
        .call("engine.verify_scene", serde_json::to_value(&cfg).unwrap_or_default())
        .map_err(CliErr::from_rpc)?;
    if let Some(ref ckpt) = args.record_checkpoint {
        let ws = workspace_root(project);
        if let Ok(Some(mut sess)) = PipelineSession::load_active(&ws) {
            if let Ok(rep) = serde_json::from_value(val.clone()) {
                let guard = sess.record_verification_and_guard(
                    ckpt,
                    rep,
                    args.render_path.clone(),
                    "CLI live verify",
                    args.max_regression,
                );
                let _ = sess.save_to_workspace(&ws, true);
                return Ok(json!({
                    "report": val,
                    "regression_guard": guard,
                }));
            }
        }
    }
    Ok(val)
}

pub fn run_inspect_live(rpc: &RpcClient, action: &InspectAction) -> Result<Value, CliErr> {
    match action {
        InspectAction::StateGraph => rpc
            .call("engine.state_graph", json!({}))
            .map_err(CliErr::from_rpc),
        InspectAction::EntitySheet {
            entity,
            out,
            tile_w,
            tile_h,
            ..
        } => rpc
            .call(
                "engine.inspect_entity_sheet",
                json!({
                    "entity": entity,
                    "out": out.display().to_string(),
                    "tile_width": tile_w,
                    "tile_height": tile_h,
                }),
            )
            .map_err(CliErr::from_rpc),
        InspectAction::IdMap { out, width, height } => rpc
            .call(
                "engine.inspect_id_map",
                json!({
                    "out": out.display().to_string(),
                    "width": width,
                    "height": height,
                }),
            )
            .map_err(CliErr::from_rpc),
        InspectAction::Compare { before, after, out } => {
            let (w, h, diff) = compose_before_after_diff_triptych(before, after, out)
                .map_err(CliErr::internal)?;
            Ok(json!({
                "output": out.display().to_string(),
                "width": w,
                "height": h,
                "diff": diff,
            }))
        }
        InspectAction::Health { width, height } => rpc
            .call("engine.inspect_health", json!({ "width": width, "height": height }))
            .map_err(CliErr::from_rpc),
    }
}

// ── Offline Headless Handlers ────────────────────────────────────────────────

pub fn run_layout_offline(
    action: &LayoutAction,
    scene: Option<&Path>,
    preset: Option<&str>,
    in_place: bool,
    out: Option<&Path>,
    project: Option<&Path>,
) -> Result<Value, CliErr> {
    let ws = workspace_root(project);
    let mut state = load_offline_state_with_project(project, scene, preset)?;
    let mut bus = CommandBus::new();
    match action {
        LayoutAction::Solve {
            constraints,
            locked,
            iterations,
        } => {
            let list = load_constraints_arg(constraints)?;
            let locked_ids: HashSet<EntityId> = collect_effective_locks(&ws, locked.as_deref())?
                .into_iter()
                .map(EntityId)
                .collect();
            let solved = solve_spatial_constraints(
                &state.world,
                &mut state.assets,
                &list,
                &locked_ids,
                *iterations,
            );
            let applied = solved.patches.len();
            for (eid, patch) in solved.patches {
                bus.execute(
                    &mut state,
                    CommandSource::Cli,
                    EngineCommand::PatchEntity { id: eid, patch },
                    None,
                )
                .map_err(CliErr::internal)?;
            }
            let saved = save_offline_if_needed(&state, scene, in_place, out)?;
            Ok(json!({
                "applied_patches": applied,
                "saved_to": saved,
                "report": solved.report,
            }))
        }
    }
}

pub fn run_verify_offline(
    args: &VerifyArgs,
    scene: Option<&Path>,
    preset: Option<&str>,
    project: Option<&Path>,
) -> Result<Value, CliErr> {
    let mut state = load_offline_state_with_project(project, scene, preset)?;
    let vfs_ctx = crate::resolve_offline_project_context(project, scene)
        .ok()
        .flatten();
    let cfg = parse_verify_config(args)?;
    let report = verify_scene_with_vfs(
        &state.world,
        &mut state.assets,
        vfs_ctx.as_ref().map(|c| c.vfs.as_ref()),
        &cfg,
    );
    let rep_val = serde_json::to_value(&report).unwrap_or_default();
    if let Some(ref ckpt) = args.record_checkpoint {
        let ws = workspace_root(project);
        if let Ok(Some(mut sess)) = PipelineSession::load_active(&ws) {
            let guard = sess.record_verification_and_guard(
                ckpt,
                report,
                args.render_path.clone(),
                "CLI offline verify",
                args.max_regression,
            );
            let _ = sess.save_to_workspace(&ws, true);
            return Ok(json!({
                "report": rep_val,
                "regression_guard": guard,
            }));
        }
    }
    Ok(rep_val)
}

/// Run read-only visual or structural inspection directly against an existing in-memory `EngineState`.
/// When `isolate == true`, clones the world transiently so caller's `EngineState` is NEVER mutated!
pub fn run_inspect_on_state(state: &mut EngineState, action: &InspectAction) -> Result<Value, CliErr> {
    match action {
        InspectAction::Compare { before, after, out } => {
            let (w, h, diff) = compose_before_after_diff_triptych(before, after, out)
                .map_err(CliErr::internal)?;
            Ok(json!({
                "output": out.display().to_string(),
                "width": w,
                "height": h,
                "diff": diff,
            }))
        }
        InspectAction::StateGraph => {
            let sg = build_scene_state_graph_with_vfs(&state.world, &mut state.assets, None);
            Ok(serde_json::to_value(sg).unwrap_or_default())
        }
        InspectAction::EntitySheet {
            entity,
            out,
            tile_w,
            tile_h,
            isolate,
        } => {
            let default_res = state.world.meta.default_res;
            let eid = resolve_entity_ref_str(&state.world, entity)
                .ok_or_else(|| CliErr::not_found(format!("Entity '{entity}' not found")))?;
            let label = state
                .world
                .hecs_entity(eid)
                .and_then(|e| state.world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
                .unwrap_or_else(|| format!("E{}", eid.0))
                .to_ascii_uppercase();
            let (bmin, bmax, _) =
                compute_entity_world_aabb(&state.world, &mut state.assets, eid, default_res)
                    .ok_or_else(|| {
                        CliErr::validation(format!(
                            "Entity '{}' (#{}) has no renderable splat bounds",
                            entity, eid.0
                        ))
                    })?;

            let mut isolated_clone = if *isolate {
                let mut cloned_world = SceneDoc::from_world(&state.world).to_world();
                let ids: Vec<EntityId> = cloned_world.entity_ids().to_vec();
                for other in ids {
                    if other == eid || cloned_world.is_same_or_descendant(other, eid) {
                        continue;
                    }
                    let keep = cloned_world
                        .hecs_entity(other)
                        .map(|e| {
                            cloned_world.ecs.get::<&engine_ecs::components::DirectionalLightComp>(e).is_ok()
                                || cloned_world.ecs.get::<&engine_ecs::components::SkyLightComp>(e).is_ok()
                                || cloned_world.ecs.get::<&engine_ecs::components::PointLightComp>(e).is_ok()
                                || cloned_world.ecs.get::<&engine_ecs::components::SpotLightComp>(e).is_ok()
                                || cloned_world.ecs.get::<&engine_ecs::components::RectLightComp>(e).is_ok()
                        })
                        .unwrap_or(false);
                    if !keep {
                        let _ = cloned_world.despawn(other);
                    }
                }
                cloned_world.rebuild_children_and_transforms();
                let mut st = EngineState::from_world(cloned_world);
                st.settings = state.settings.clone();
                st.camera = state.camera.clone();
                st.selected_palette = state.selected_palette;
                Some(st)
            } else {
                None
            };

            let target_state = isolated_clone.as_mut().unwrap_or(state);
            let (gpu, mut renderer, pool, splats, eff_settings) =
                build_offline_gpu_bundle(target_state, *tile_w, *tile_h)?;
            let (sw, sh) = render_labeled_multiview_sheet(
                &gpu.device,
                &gpu.queue,
                &mut renderer,
                &pool,
                &splats,
                bmin,
                bmax,
                &label,
                &eff_settings,
                *tile_w,
                *tile_h,
                0.0,
                out,
            )
            .map_err(CliErr::internal)?;
            Ok(json!({
                "output": out.display().to_string(),
                "entity": label,
                "entity_id": eid.0,
                "isolated": isolate,
                "bounds_min": bmin.to_array(),
                "bounds_max": bmax.to_array(),
                "width": sw,
                "height": sh,
            }))
        }
        InspectAction::IdMap { out, width, height } => {
            let default_res = state.world.meta.default_res;
            let eids: Vec<EntityId> = state.world.entity_ids().to_vec();
            let mut entities = Vec::new();
            for eid in eids {
                let Some((mn, mx, _)) =
                    compute_entity_world_aabb(&state.world, &mut state.assets, eid, default_res)
                else {
                    continue;
                };
                let name = state
                    .world
                    .hecs_entity(eid)
                    .and_then(|e| state.world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
                    .unwrap_or_else(|| format!("Entity_{}", eid.0));
                entities.push((eid.0, name, mn, mx));
            }
            let (gpu, mut renderer, pool, splats, eff_settings) =
                build_offline_gpu_bundle(state, *width, *height)?;
            let (rw, rh, legend) = render_entity_id_overlay_map(
                &gpu.device,
                &gpu.queue,
                &mut renderer,
                &pool,
                &splats,
                &state.camera,
                &eff_settings,
                &entities,
                *width,
                *height,
                0.0,
                out,
            )
            .map_err(CliErr::internal)?;
            Ok(json!({
                "output": out.display().to_string(),
                "width": rw,
                "height": rh,
                "legend": legend,
            }))
        }
        InspectAction::Health { width, height } => {
            let (gpu, mut renderer, pool, splats, mut eff_settings) =
                build_offline_gpu_bundle(state, *width, *height)?;
            renderer.ensure_virtual_size(
                &gpu.device,
                (*width).max(96),
                (*height).max(64),
                eff_settings.pixel_scale,
            );
            eff_settings.debug_view = DebugView::Final;
            let (rw, rh, final_rgba) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &state.camera,
                &eff_settings,
                0.0,
                eff_settings.pixel_scale,
            );
            eff_settings.debug_view = DebugView::NanInfDetector;
            let (_, _, nan_rgba) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &state.camera,
                &eff_settings,
                0.0,
                eff_settings.pixel_scale,
            );
            let report = analyze_rgba_render_health(rw, rh, &final_rgba, Some(&nan_rgba));
            Ok(serde_json::to_value(report).unwrap_or_default())
        }
    }
}

pub fn run_inspect_offline(
    action: &InspectAction,
    project: Option<&Path>,
    scene: Option<&Path>,
    preset: Option<&str>,
) -> Result<Value, CliErr> {
    if let InspectAction::Compare { before, after, out } = action {
        let (w, h, diff) = compose_before_after_diff_triptych(before, after, out)
            .map_err(CliErr::internal)?;
        return Ok(json!({
            "output": out.display().to_string(),
            "width": w,
            "height": h,
            "diff": diff,
        }));
    }
    let mut state = load_offline_state_with_project(project, scene, preset)?;
    if let Ok(Some(vfs_ctx)) = crate::resolve_offline_project_context(project, scene) {
        let _ = expand_prefab_refs_in_world_collecting(&mut state.world, vfs_ctx.vfs.as_ref());
    }
    run_inspect_on_state(&mut state, action)
}

pub fn run_ptc_live(rpc: &RpcClient, action: &PtcAction) -> Result<Value, CliErr> {
    match action {
        PtcAction::Run {
            file,
            inline,
            dry_run,
            max_spawns,
        } => {
            let script = resolve_ptc_script_source(file.as_deref(), inline.as_deref())?;
            rpc.call(
                "engine.ptc_run",
                json!({
                    "script": script,
                    "dry_run": dry_run,
                    "max_spawns": max_spawns,
                    "_source": "cli",
                }),
            )
            .map_err(CliErr::from_rpc)
        }
    }
}

pub fn run_ptc_offline(
    action: &PtcAction,
    project: Option<&Path>,
    scene: Option<&Path>,
    preset: Option<&str>,
    in_place: bool,
    out: Option<&Path>,
) -> Result<Value, CliErr> {
    match action {
        PtcAction::Run {
            file,
            inline,
            dry_run,
            max_spawns,
        } => {
            let script = resolve_ptc_script_source(file.as_deref(), inline.as_deref())?;
            let ws = workspace_root(project);
            let mut state = load_offline_state_with_project(project, scene, preset)?;
            let mut bus = CommandBus::new();
            let locked: HashSet<u64> = collect_effective_locks(&ws, None)?.into_iter().collect();
            let policy = engine_command::ExecutionPolicy {
                validation: engine_ecs::validation::ValidationMode::Strict,
                scope: engine_command::CapabilityScope::FullControl,
                locked_entities: locked,
                allow_locked_override: false,
                dry_run: *dry_run,
            };
            let limits = engine_script::PtcLimits {
                max_spawns: *max_spawns,
                ..Default::default()
            };
            let vfs_ctx = engine_vfs::ProjectContext::discover(project).ok();
            let (res, _dirty) = engine_runtime::harness_bridge::execute_ptc_on_state(
                &mut bus,
                &mut state,
                vfs_ctx.as_ref().map(|c| c.vfs.as_ref()),
                &policy,
                &script,
                limits,
            )
            .map_err(CliErr::validation)?;
            let saved = if !dry_run {
                save_offline_if_needed(&state, scene, in_place, out)?
            } else {
                None
            };
            Ok(json!({
                "dry_run": dry_run,
                "saved_to": saved,
                "return_value": res.return_value,
                "logs": res.logs,
                "ops_executed": res.ops_executed,
                "spawned_ids": res.spawned_ids,
                "patched_ids": res.patched_ids,
                "deleted_ids": res.deleted_ids,
                "instructions_used": res.instructions_used,
            }))
        }
    }
}

fn resolve_ptc_script_source(file: Option<&Path>, inline: Option<&str>) -> Result<String, CliErr> {
    if let Some(src) = inline {
        return Ok(src.to_string());
    }
    if let Some(path) = file {
        return std::fs::read_to_string(path).map_err(|e| {
            CliErr::validation(format!("Failed reading PTC script '{}': {e}", path.display()))
        });
    }
    Err(CliErr::validation(
        "Specify either a `<script.luau>` file path or `--inline \"<luau>\"` for `splax ptc run`",
    ))
}

// ── Pipeline Harness & 3-Tier Memory CLI Handlers ────────────────────────────

pub fn run_pipeline(
    action: &PipelineAction,
    scene: Option<&Path>,
    preset: Option<&str>,
    project: Option<&Path>,
) -> Result<Value, CliErr> {
    let ws = workspace_root(project);
    match action {
        PipelineAction::Init {
            goal,
            run_id,
            style,
            requirements,
        } => {
            let id = run_id.clone().unwrap_or_else(|| {
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                format!("run_{ts}")
            });
            let mut sess = PipelineSession::new(id, goal);
            sess.spec.style_preset = style.clone();
            for (idx, desc) in requirements.iter().enumerate() {
                sess.add_requirement(format!("req_{}", idx + 1), desc, Vec::new());
            }
            let path = sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({
                "session_file": path.display().to_string(),
                "session": sess,
            }))
        }
        PipelineAction::Status { run_id } => {
            let sess = if let Some(id) = run_id {
                Some(PipelineSession::load_by_id(&ws, id).map_err(CliErr::not_found)?)
            } else {
                PipelineSession::load_active(&ws).map_err(CliErr::internal)?
            };
            Ok(json!({
                "active": sess.is_some(),
                "session": sess,
            }))
        }
        PipelineAction::Advance { stage } => {
            let mut sess = PipelineSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active pipeline session. Run `splax pipeline init` first."))?;
            let target = match stage {
                Some(s) => Some(PipelineStage::parse_str(s).ok_or_else(|| {
                    CliErr::validation(format!(
                        "Unknown stage '{s}'. Valid: intake, blockout, geometry, lookdev, verify, finalize"
                    ))
                })?),
                None => None,
            };
            let new_stage = sess.advance_stage(target);
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({
                "run_id": sess.spec.run_id,
                "current_stage": new_stage,
                "stage_label": new_stage.label(),
            }))
        }
        PipelineAction::LockEntity { id } => {
            let mut sess = PipelineSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active pipeline session."))?;
            let changed = sess.lock_entity(*id);
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({
                "entity_id": id,
                "locked": true,
                "changed": changed,
                "locked_entities": sess.spec.locked_entities,
            }))
        }
        PipelineAction::UnlockEntity { id } => {
            let mut sess = PipelineSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active pipeline session."))?;
            let changed = sess.unlock_entity(*id);
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({
                "entity_id": id,
                "locked": false,
                "changed": changed,
                "locked_entities": sess.spec.locked_entities,
            }))
        }
        PipelineAction::PinAdd {
            note,
            entity,
            entity_name,
            pos,
        } => {
            let mut sess = PipelineSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active pipeline session."))?;
            let wp = parse_v3(pos)?;
            let pin = sess.add_spatial_pin(wp, *entity, entity_name.clone(), note);
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(serde_json::to_value(pin).unwrap_or_default())
        }
        PipelineAction::PinResolve { pin_id, resolved } => {
            let mut sess = PipelineSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active pipeline session."))?;
            if !sess.resolve_spatial_pin(*pin_id, *resolved) {
                return Err(CliErr::not_found(format!("Spatial pin #{pin_id} not found")));
            }
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({ "pin_id": pin_id, "resolved": resolved }))
        }
        PipelineAction::BranchRecord {
            name,
            base,
            score,
            passed,
            render,
            note,
        } => {
            let mut sess = PipelineSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active pipeline session."))?;
            sess.record_branch(name, base, *score, *passed, render.clone(), note);
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({ "branches": sess.branches }))
        }
        PipelineAction::BranchSelect => {
            let mut sess = PipelineSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active pipeline session."))?;
            let winner = sess
                .select_best_branch()
                .ok_or_else(|| CliErr::not_found("No candidate branches recorded yet"))?;
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({ "selected": winner }))
        }
        PipelineAction::MemorySaveRecipe {
            name,
            summary,
            tags,
            entity,
            score,
        } => {
            let state = load_offline_state(scene, preset)?;
            let doc = SceneDoc::from_world(&state.world);
            let entities = if let Some(target) = entity {
                let eid = resolve_entity_ref_str(&state.world, target)
                    .ok_or_else(|| CliErr::not_found(format!("Entity '{target}' not found")))?;
                let target_name = state
                    .world
                    .hecs_entity(eid)
                    .and_then(|e| state.world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
                    .unwrap_or_default();
                doc.entities
                    .into_iter()
                    .filter(|b| b.name == target_name)
                    .collect()
            } else {
                doc.entities
            };
            let tag_list: Vec<String> = tags
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let recipe = ModelingRecipe {
                id: name.clone(),
                name: name.clone(),
                tags: tag_list,
                summary: summary.clone(),
                entities,
                constraints: Vec::new(),
                verified_score: *score,
                created_at_secs: now,
            };
            let path = save_recipe(&ws, recipe).map_err(CliErr::internal)?;
            Ok(json!({
                "saved_to": path.display().to_string(),
                "name": name,
            }))
        }
        PipelineAction::MemoryAddLesson {
            symptom,
            root_cause,
            fix,
            tags,
        } => {
            let tag_list: Vec<String> = tags
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let lesson = DiagnosticLesson {
                id: format!("lesson_{ts}"),
                symptom: symptom.clone(),
                check_kind: None,
                root_cause: root_cause.clone(),
                fix_strategy: fix.clone(),
                tags: tag_list,
            };
            let path = append_lesson(&ws, &lesson).map_err(CliErr::internal)?;
            Ok(json!({
                "saved_to": path.display().to_string(),
                "lesson": lesson,
            }))
        }
        PipelineAction::MemorySearch { query, limit } => {
            let res = search_memory(&ws, query, *limit).map_err(CliErr::internal)?;
            Ok(serde_json::to_value(res).unwrap_or_default())
        }
    }
}

pub fn run_harness_open(action: &HarnessAction, project: Option<&Path>) -> Result<Value, CliErr> {
    match action {
        HarnessAction::Open { attach, workflow } => {
            let exe_name = if cfg!(windows) {
                "splax-harness.exe"
            } else {
                "splax-harness"
            };
            let candidate = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join(exe_name)))
                .filter(|p| p.exists())
                .unwrap_or_else(|| PathBuf::from(exe_name));
            let ws = workspace_root(project);
            let mut cmd = std::process::Command::new(&candidate);
            cmd.arg("--attach").arg(attach).arg("--project").arg(&ws);
            if let Some(wf) = workflow {
                cmd.arg("--workflow").arg(wf);
            }
            let child = cmd.spawn().map_err(|e| {
                CliErr::internal(format!(
                    "Failed launching `{}` ({e}). Build it first with `cargo build -p splax-harness`.",
                    candidate.display()
                ))
            })?;
            Ok(json!({
                "launched": true,
                "binary": candidate.display().to_string(),
                "pid": child.id(),
                "attach": attach,
                "project": ws.display().to_string(),
            }))
        }
    }
}

pub fn run_workflow_live(rpc: &RpcClient, action: &WorkflowAction) -> Result<Value, CliErr> {
    let payload = match action {
        WorkflowAction::List => json!({ "action": "list_templates", "_source": "cli" }),
        WorkflowAction::Init {
            template,
            goal,
            run_id,
            style,
            requirements,
        } => json!({
            "action": "init",
            "template": template,
            "goal": goal,
            "run_id": run_id,
            "style": style,
            "requirements": requirements,
            "_source": "cli",
        }),
        WorkflowAction::Status => json!({ "action": "status", "_source": "cli" }),
        WorkflowAction::Attach {
            node,
            kind,
            title,
            path,
            text,
            capture_viewport,
        } => json!({
            "action": "attach_artifact",
            "node": node,
            "kind": kind,
            "title": title,
            "path": path.as_ref().map(|p| p.display().to_string()),
            "text": text,
            "capture_viewport": capture_viewport,
            "actor": "cli",
            "_source": "cli",
        }),
        WorkflowAction::Approve {
            node,
            approved,
            note,
        } => json!({
            "action": "approve_node",
            "node": node,
            "approved": approved,
            "note": note,
            "actor": "director",
            "_source": "cli",
        }),
        WorkflowAction::Advance { note, approve } => json!({
            "action": "advance",
            "note": note,
            "approve": approve,
            "actor": "cli",
            "_source": "cli",
        }),
        WorkflowAction::Rework { node, reason } => json!({
            "action": "rework",
            "node": node,
            "reason": reason,
            "actor": "director",
            "_source": "cli",
        }),
        WorkflowAction::Override { node, reason } => json!({
            "action": "override",
            "node": node,
            "reason": reason,
            "actor": "admin",
            "_source": "cli",
        }),
        WorkflowAction::Skip { note } => json!({
            "action": "skip_optional",
            "note": note,
            "actor": "cli",
            "_source": "cli",
        }),
        WorkflowAction::ExportTemplate { from, new_id, name } => json!({
            "action": "export_template",
            "template": from,
            "new_id": new_id,
            "name": name,
            "_source": "cli",
        }),
    };
    rpc.call("engine.harness_workflow", payload)
        .map_err(CliErr::from_rpc)
}

pub fn run_workflow_offline(
    action: &WorkflowAction,
    scene: Option<&Path>,
    preset: Option<&str>,
    project: Option<&Path>,
) -> Result<Value, CliErr> {
    let ws = workspace_root(project);
    match action {
        WorkflowAction::List => {
            let templates = engine_pipeline::discover_workflow_templates(&ws);
            let active = engine_pipeline::HarnessSession::load_active(&ws)
                .ok()
                .flatten();
            Ok(json!({
                "workspace_root": ws.display().to_string(),
                "workflows_dir": engine_pipeline::workflows_dir(&ws).display().to_string(),
                "templates": templates,
                "active_run_id": active.as_ref().map(|s| s.spec.run_id.clone()),
            }))
        }
        WorkflowAction::Init {
            template,
            goal,
            run_id,
            style,
            requirements,
        } => {
            let tpl = engine_pipeline::find_workflow_template(&ws, template).ok_or_else(|| {
                CliErr::validation(format!("Unknown workflow template '{template}'"))
            })?;
            let id = run_id.clone().unwrap_or_else(|| {
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                format!("wf_{ts}")
            });
            let mut sess = engine_pipeline::HarnessSession::new_with_workflow(id, goal, tpl);
            sess.spec.style_preset = style.clone();
            for (i, r) in requirements.iter().enumerate() {
                if !r.trim().is_empty() {
                    sess.add_requirement(format!("req_{:02}", i + 1), r.trim(), Vec::new());
                }
            }
            let saved = sess
                .save_to_workspace(&ws, true)
                .map_err(CliErr::internal)?;
            Ok(json!({
                "ok": true,
                "session_path": saved.display().to_string(),
                "session": sess,
            }))
        }
        WorkflowAction::Status => {
            let sess = engine_pipeline::HarnessSession::load_active(&ws)
                .map_err(CliErr::internal)?;
            Ok(json!({
                "workspace_root": ws.display().to_string(),
                "session": sess,
            }))
        }
        WorkflowAction::Attach {
            node,
            kind,
            title,
            path,
            text,
            ..
        } => {
            let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active Harness workflow session"))?;
            let ak = engine_pipeline::ArtifactKind::parse_str(kind)
                .ok_or_else(|| CliErr::validation(format!("Invalid artifact kind '{kind}'")))?;
            let wf = sess
                .workflow
                .as_mut()
                .ok_or_else(|| CliErr::not_found("Active session has no WorkflowRun"))?;
            let art = wf
                .attach_artifact(
                    node.as_deref(),
                    ak,
                    title,
                    path.as_ref().map(|p| p.display().to_string()),
                    text.clone(),
                    "cli",
                )
                .map_err(CliErr::validation)?;
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({ "ok": true, "artifact": art, "session": sess }))
        }
        WorkflowAction::Approve {
            node,
            approved,
            note,
        } => {
            let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active Harness workflow session"))?;
            let wf = sess
                .workflow
                .as_mut()
                .ok_or_else(|| CliErr::not_found("Active session has no WorkflowRun"))?;
            wf.approve_node(node.as_deref(), *approved, "director", note.as_deref())
                .map_err(CliErr::validation)?;
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({ "ok": true, "session": sess }))
        }
        WorkflowAction::Advance { note, approve } => {
            let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active Harness workflow session"))?;
            let cur_node = sess
                .workflow
                .as_ref()
                .and_then(|w| w.current_node().cloned())
                .ok_or_else(|| CliErr::not_found("Active session has no WorkflowRun node"))?;
            if *approve {
                if let Some(ref mut wf) = sess.workflow {
                    let _ = wf.approve_node(Some(&cur_node.id), true, "director", note.as_deref());
                }
            }
            let mut report = None;
            if cur_node.kind == engine_pipeline::WorkflowNodeKind::VerificationGate {
                let mut state = load_offline_state_with_project(project, scene, preset)?;
                let checks = if cur_node.exit_gate.verify_checks.is_empty() {
                    engine_scene::verifier::VerifyCheckKind::DEFAULT_FAST.to_vec()
                } else {
                    cur_node.exit_gate.verify_checks.clone()
                };
                let cfg = VerificationConfig {
                    checks,
                    ..Default::default()
                };
                let proj = engine_vfs::ProjectContext::discover(project).ok();
                let vfs_ref = proj.as_ref().map(|p| p.vfs.as_ref());
                let rep = engine_scene::verifier::verify_scene_with_vfs(
                    &state.world,
                    &mut state.assets,
                    vfs_ref,
                    &cfg,
                );
                let _ = sess.record_verification_and_guard(
                    format!("wf_verify_{}", sess.history.len() + 1),
                    rep.clone(),
                    None,
                    note.as_deref().unwrap_or("Offline workflow verify"),
                    5.0,
                );
                report = Some(rep);
            }
            let goal = sess.spec.goal.clone();
            let reqs = sess.spec.requirements.len();
            let outcome = sess.workflow.as_mut().unwrap().evaluate_and_advance(
                &engine_pipeline::GateEvalContext {
                    goal: &goal,
                    requirement_count: reqs,
                    verification_report: report.as_ref(),
                    actor: "cli",
                    note: note.as_deref(),
                    ..Default::default()
                },
            );
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({
                "ok": matches!(outcome, engine_pipeline::WorkflowTransitionOutcome::Advanced { .. }),
                "transition": outcome,
                "verification_report": report,
                "session": sess,
            }))
        }
        WorkflowAction::Rework { node, reason } => {
            let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active Harness workflow session"))?;
            let ticket = sess
                .workflow
                .as_mut()
                .ok_or_else(|| CliErr::not_found("Active session has no WorkflowRun"))?
                .manual_rework(node, reason, "director")
                .map_err(CliErr::validation)?;
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({ "ok": true, "ticket": ticket, "session": sess }))
        }
        WorkflowAction::Override { node, reason } => {
            let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active Harness workflow session"))?;
            let audit = sess
                .workflow
                .as_mut()
                .ok_or_else(|| CliErr::not_found("Active session has no WorkflowRun"))?
                .admin_override_advance(node, reason, "admin")
                .map_err(CliErr::validation)?;
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({ "ok": true, "audit": audit, "session": sess }))
        }
        WorkflowAction::Skip { note } => {
            let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                .map_err(CliErr::internal)?
                .ok_or_else(|| CliErr::not_found("No active Harness workflow session"))?;
            let outcome = sess
                .workflow
                .as_mut()
                .ok_or_else(|| CliErr::not_found("Active session has no WorkflowRun"))?
                .skip_optional_node("cli", note.as_deref())
                .map_err(CliErr::validation)?;
            sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
            Ok(json!({ "ok": true, "transition": outcome, "session": sess }))
        }
        WorkflowAction::ExportTemplate { from, new_id, name } => {
            let mut tpl = engine_pipeline::find_workflow_template(&ws, from)
                .ok_or_else(|| CliErr::validation(format!("Unknown template '{from}'")))?;
            tpl.id = new_id.clone();
            if let Some(n) = name {
                tpl.name = n.clone();
            }
            let p = engine_pipeline::save_workflow_template(&ws, &tpl)
                .map_err(CliErr::internal)?;
            Ok(json!({ "ok": true, "path": p.display().to_string(), "template": tpl }))
        }
    }
}

pub fn run_lighting_live(rpc: &RpcClient, action: &LightingAction) -> Result<Value, CliErr> {
    match action {
        LightingAction::LookdevRig {
            action,
            target_entity,
            radius,
        } => rpc
            .call(
                "engine.lighting_lookdev_rig",
                json!({
                    "action": action,
                    "target_entity": target_entity,
                    "radius": radius,
                    "_source": "cli",
                }),
            )
            .map_err(CliErr::from_rpc),
        LightingAction::Audit {
            hero_entities,
            color_script,
            max_lights,
            max_shadow_lights,
            require_lookdev_removed,
        } => rpc
            .call(
                "engine.lighting_audit",
                json!({
                    "hero_entities": hero_entities,
                    "color_script_path": color_script.as_ref().map(|p| p.display().to_string()),
                    "max_enabled_lights": max_lights,
                    "max_shadow_casters": max_shadow_lights,
                    "require_lookdev_removed": require_lookdev_removed,
                    "_source": "cli",
                }),
            )
            .map_err(CliErr::from_rpc),
        LightingAction::Rig {
            action,
            id,
            name,
            description,
            tags,
        } => {
            let tag_list: Vec<String> = tags
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            rpc.call(
                "engine.lighting_rig_preset",
                json!({
                    "action": action,
                    "id": id,
                    "name": name,
                    "description": description,
                    "tags": tag_list,
                    "_source": "cli",
                }),
            )
            .map_err(CliErr::from_rpc)
        }
    }
}

pub fn run_lighting_offline(
    action: &LightingAction,
    scene: Option<&Path>,
    preset: Option<&str>,
    project: Option<&Path>,
    in_place: bool,
    out: Option<&Path>,
) -> Result<Value, CliErr> {
    let ws = workspace_root(project);
    match action {
        LightingAction::LookdevRig { action, radius, .. } => {
            let mut state = load_offline_state_with_project(project, scene, preset)?;
            let mut bus = CommandBus::default();
            match action.trim().to_ascii_lowercase().as_str() {
                "status" => Ok(json!({
                    "ok": true,
                    "lookdev_probes_present": engine_runtime::lighting_harness::count_lookdev_probes(&state.world),
                })),
                "spawn" => {
                    let (fwd, right, _) = state.camera.basis();
                    let center = state.camera.eye_position() + fwd * (state.camera.distance * 0.52).clamp(2.2, 6.0);
                    let (g_bp, c_bp) = engine_runtime::lighting_harness::build_lookdev_probe_blueprints(
                        center,
                        right,
                        *radius,
                    );
                    let (r1, _) = bus
                        .execute(&mut state, CommandSource::Cli, EngineCommand::SpawnEntity { blueprint: g_bp }, None)
                        .map_err(CliErr::internal)?;
                    let (r2, _) = bus
                        .execute(&mut state, CommandSource::Cli, EngineCommand::SpawnEntity { blueprint: c_bp }, None)
                        .map_err(CliErr::internal)?;
                    let saved = save_offline_if_needed(&state, scene, in_place, out)?;
                    Ok(json!({
                        "ok": true,
                        "action": "spawn",
                        "grey_entity_id": r1.affected_entity.map(|e| e.0),
                        "chrome_entity_id": r2.affected_entity.map(|e| e.0),
                        "saved_to": saved,
                    }))
                }
                "remove" => {
                    let ids: Vec<EntityId> = state
                        .world
                        .entity_ids()
                        .iter()
                        .copied()
                        .filter(|&id| engine_command::is_lookdev_probe_in_world(&state.world, id))
                        .collect();
                    let mut removed = Vec::new();
                    for id in ids {
                        let _ = bus.execute(&mut state, CommandSource::Cli, EngineCommand::DeleteEntity { id }, None);
                        removed.push(id.0);
                    }
                    let saved = save_offline_if_needed(&state, scene, in_place, out)?;
                    Ok(json!({
                        "ok": true,
                        "action": "remove",
                        "removed_count": removed.len(),
                        "removed_ids": removed,
                        "saved_to": saved,
                    }))
                }
                other => Err(CliErr::validation(format!(
                    "Invalid lookdev-rig action '{other}'. Valid: spawn, remove, status"
                ))),
            }
        }
        LightingAction::Audit {
            max_lights,
            max_shadow_lights,
            require_lookdev_removed,
            ..
        } => {
            let state = load_offline_state_with_project(project, scene, preset)?;
            let audit = engine_runtime::lighting_harness::audit_ecs_light_rig(&state.world);
            let mut hard_errors = Vec::new();
            if audit.enabled_lights > *max_lights {
                hard_errors.push(format!("Light budget exceeded: {} > {}", audit.enabled_lights, max_lights));
            }
            if audit.shadow_casters > *max_shadow_lights {
                hard_errors.push(format!("Shadow-caster budget exceeded: {} > {}", audit.shadow_casters, max_shadow_lights));
            }
            if *require_lookdev_removed && audit.lookdev_probes_present > 0 {
                hard_errors.push(format!("{} Lookdev calibration sphere(s) still present", audit.lookdev_probes_present));
            }
            for d in &audit.degenerate_lights {
                hard_errors.push(format!("Degenerate light: {d}"));
            }
            Ok(json!({
                "passed": hard_errors.is_empty(),
                "mode": "offline_structural_audit",
                "hard_errors": hard_errors,
                "rig_audit": audit,
            }))
        }
        LightingAction::Rig {
            action,
            id,
            name,
            description,
            tags,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "list" => Ok(json!({
                "ok": true,
                "dir": engine_pipeline::light_rigs_dir(&ws).display().to_string(),
                "rigs": engine_pipeline::list_light_rigs(&ws),
            })),
            "save" => {
                let state = load_offline_state_with_project(project, scene, preset)?;
                let rid = id.as_deref().unwrap_or("master_light_rig");
                let rname = name.as_deref().unwrap_or(rid);
                let tag_list: Vec<String> = tags
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                let rig = engine_pipeline::extract_light_rig_from_world(
                    &state.world,
                    &state.settings,
                    rid,
                    rname,
                    description,
                    tag_list,
                );
                let path = engine_pipeline::save_light_rig(&ws, &rig).map_err(CliErr::internal)?;
                Ok(json!({
                    "ok": true,
                    "path": path.display().to_string(),
                    "lights_saved": rig.lights.len(),
                    "rig": rig,
                }))
            }
            "apply" => {
                let rid = id.as_deref().ok_or_else(|| CliErr::validation("Missing --id"))?;
                let rig = engine_pipeline::load_light_rig(&ws, rid).map_err(CliErr::not_found)?;
                let mut state = load_offline_state_with_project(project, scene, preset)?;
                let mut bus = CommandBus::default();
                let cmds = engine_pipeline::build_apply_light_rig_commands(&state.world, &rig);
                let _ = bus
                    .execute_batch(
                        &mut state,
                        CommandSource::Cli,
                        format!("Apply Light Rig '{}'", rig.name),
                        cmds,
                    )
                    .map_err(CliErr::internal)?;
                let saved = save_offline_if_needed(&state, scene, in_place, out)?;
                Ok(json!({
                    "ok": true,
                    "applied_id": rig.id,
                    "lights_applied": rig.lights.len(),
                    "saved_to": saved,
                }))
            }
            other => Err(CliErr::validation(format!(
                "Invalid lighting rig action '{other}'. Valid: save, apply, list"
            ))),
        },
    }
}

pub fn run_color_live(rpc: &RpcClient, action: &ColorAction) -> Result<Value, CliErr> {
    match action {
        ColorAction::Scopes { out, width, height } => rpc
            .call(
                "engine.color_scopes",
                json!({
                    "out": out.display().to_string(),
                    "width": width,
                    "height": height,
                    "_source": "cli",
                }),
            )
            .map_err(CliErr::from_rpc),
        ColorAction::Audit {
            ref_still,
            max_channel_clip_pct,
            min_dynamic_range_span,
            width,
            height,
        } => rpc
            .call(
                "engine.color_grading_audit",
                json!({
                    "ref_still_path": ref_still.as_ref().map(|p| p.display().to_string()),
                    "max_channel_clip_pct": max_channel_clip_pct,
                    "min_dynamic_range_span": min_dynamic_range_span,
                    "width": width,
                    "height": height,
                    "_source": "cli",
                }),
            )
            .map_err(CliErr::from_rpc),
        ColorAction::Lut {
            action,
            path,
            intensity,
            domain,
            title,
        } => rpc
            .call(
                "engine.color_lut",
                json!({
                    "action": action,
                    "path": path,
                    "intensity": intensity,
                    "domain": domain,
                    "title": title,
                    "_source": "cli",
                }),
            )
            .map_err(CliErr::from_rpc),
        ColorAction::Look {
            action,
            id,
            name,
            description,
            include_optical,
            tags,
        } => {
            let tag_list: Vec<String> = tags
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            rpc.call(
                "engine.color_look_preset",
                json!({
                    "action": action,
                    "id": id,
                    "name": name,
                    "description": description,
                    "include_optical_finishing": include_optical,
                    "tags": tag_list,
                    "_source": "cli",
                }),
            )
            .map_err(CliErr::from_rpc)
        }
    }
}

pub fn run_color_offline(
    action: &ColorAction,
    scene: Option<&Path>,
    preset: Option<&str>,
    project: Option<&Path>,
    in_place: bool,
    out_scene: Option<&Path>,
) -> Result<Value, CliErr> {
    let ws = workspace_root(project);
    match action {
        ColorAction::Scopes { out, width, height } => {
            let mut state = load_offline_state_with_project(project, scene, preset)?;
            let (gpu, mut renderer, pool, splats, mut eff_settings) =
                build_offline_gpu_bundle(&mut state, *width, *height)?;
            if !eff_settings.color.custom_lut_uri.trim().is_empty() {
                if let Ok(lut) = engine_runtime::grading_harness::load_cube_lut_from_uri(
                    Some(&ws),
                    None,
                    &eff_settings.color.custom_lut_uri,
                ) {
                    renderer.set_external_cube_lut(&gpu.queue, &eff_settings.color.custom_lut_uri, Some(&lut));
                }
            }
            eff_settings.debug_view = engine_render_config::render_settings::DebugView::Final;
            let (fw, fh, rgba) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &state.camera,
                &eff_settings,
                0.0,
                1,
            );
            let (sw, sh, telemetry) =
                engine_render::observability::render_color_scopes_sheet(fw, fh, &rgba, out)
                    .map_err(CliErr::internal)?;
            Ok(json!({
                "ok": true,
                "path": out.display().to_string(),
                "width": sw,
                "height": sh,
                "telemetry": telemetry,
            }))
        }
        ColorAction::Audit {
            ref_still,
            max_channel_clip_pct,
            min_dynamic_range_span,
            width,
            height,
        } => {
            let mut state = load_offline_state_with_project(project, scene, preset)?;
            let (gpu, mut renderer, pool, splats, mut eff_settings) =
                build_offline_gpu_bundle(&mut state, *width, *height)?;
            if !eff_settings.color.custom_lut_uri.trim().is_empty() {
                if let Ok(lut) = engine_runtime::grading_harness::load_cube_lut_from_uri(
                    Some(&ws),
                    None,
                    &eff_settings.color.custom_lut_uri,
                ) {
                    renderer.set_external_cube_lut(&gpu.queue, &eff_settings.color.custom_lut_uri, Some(&lut));
                }
            }
            eff_settings.debug_view = engine_render_config::render_settings::DebugView::Final;
            let (fw, fh, rgba) = renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &pool,
                &splats,
                &state.camera,
                &eff_settings,
                0.0,
                1,
            );
            let (_, _, nan_rgba) = renderer.render_retained_debug_rgba8(
                &gpu.device,
                &gpu.queue,
                &eff_settings,
                engine_render_config::render_settings::DebugView::NanInfDetector,
                1,
            );
            let cfg = engine_render::observability::ColorGradingQcConfig {
                max_channel_clip_pct: *max_channel_clip_pct,
                min_dynamic_range_span: *min_dynamic_range_span,
                ref_still_path: ref_still.as_ref().map(|p| p.display().to_string()),
                ..Default::default()
            };
            let rep = engine_render::observability::evaluate_color_grading_qc(
                fw,
                fh,
                &rgba,
                Some(&nan_rgba),
                &eff_settings,
                &cfg,
            );
            serde_json::to_value(rep).map_err(|e| CliErr::internal(e.to_string()))
        }
        ColorAction::Lut {
            action,
            path,
            intensity,
            domain,
            title,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "inspect" => {
                let p = path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| CliErr::validation("Missing --path <file.cube>"))?;
                let lut = engine_runtime::grading_harness::load_cube_lut_from_uri(Some(&ws), None, p)
                    .map_err(CliErr::validation)?;
                Ok(json!({
                    "ok": true,
                    "path": p,
                    "title": lut.title,
                    "size": lut.size,
                    "domain_min": lut.domain_min,
                    "domain_max": lut.domain_max,
                    "entries": lut.data.len(),
                }))
            }
            "export" => {
                let p = path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| CliErr::validation("Missing --path <out.cube>"))?;
                let state = load_offline_state_with_project(project, scene, preset)?;
                let ext = if !state.settings.color.custom_lut_uri.trim().is_empty() {
                    engine_runtime::grading_harness::load_cube_lut_from_uri(
                        Some(&ws),
                        None,
                        &state.settings.color.custom_lut_uri,
                    )
                    .ok()
                } else {
                    None
                };
                let text = engine_render::cube_lut::export_cube_lut_33(
                    title,
                    &state.settings.color,
                    ext.as_ref(),
                );
                let out_p = PathBuf::from(p);
                if let Some(parent) = out_p.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                std::fs::write(&out_p, text).map_err(|e| CliErr::internal(e.to_string()))?;
                Ok(json!({ "ok": true, "action": "export", "path": out_p.display().to_string(), "size": 33, "title": title }))
            }
            "import" => {
                let p = path
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| CliErr::validation("Missing --path <file.cube>"))?;
                let lut = engine_runtime::grading_harness::load_cube_lut_from_uri(Some(&ws), None, p)
                    .map_err(CliErr::validation)?;
                let mut state = load_offline_state_with_project(project, scene, preset)?;
                state.settings.color.custom_lut_uri = p.to_string();
                state.settings.color.custom_lut_intensity = intensity.clamp(0.0, 1.0);
                if let Some(d) = engine_render_config::render_settings::CustomLutDomain::parse_str(domain) {
                    state.settings.color.custom_lut_domain = d;
                }
                let saved = save_offline_if_needed(&state, scene, in_place, out_scene)?;
                Ok(json!({ "ok": true, "action": "import", "path": p, "title": lut.title, "size": lut.size, "saved_to": saved }))
            }
            "clear" => {
                let mut state = load_offline_state_with_project(project, scene, preset)?;
                state.settings.color.custom_lut_uri.clear();
                let saved = save_offline_if_needed(&state, scene, in_place, out_scene)?;
                Ok(json!({ "ok": true, "action": "clear", "saved_to": saved }))
            }
            other => Err(CliErr::validation(format!(
                "Invalid color lut action '{other}'. Valid: import, clear, export, inspect"
            ))),
        },
        ColorAction::Look {
            action,
            id,
            name,
            description,
            include_optical,
            tags,
        } => match action.trim().to_ascii_lowercase().as_str() {
            "list" => Ok(json!({
                "ok": true,
                "dir": engine_pipeline::color_looks_dir(&ws).display().to_string(),
                "looks": engine_pipeline::list_color_looks(&ws),
            })),
            "save" => {
                let state = load_offline_state_with_project(project, scene, preset)?;
                let lid = id.as_deref().unwrap_or("show_look");
                let lname = name.as_deref().unwrap_or(lid);
                let tag_list: Vec<String> = tags
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                let look = engine_pipeline::extract_color_look_from_settings(
                    &state.settings,
                    lid,
                    lname,
                    description,
                    *include_optical,
                    None,
                    tag_list,
                );
                let path = engine_pipeline::save_color_look(&ws, &look).map_err(CliErr::internal)?;
                Ok(json!({ "ok": true, "path": path.display().to_string(), "look": look }))
            }
            "apply" => {
                let lid = id
                    .as_deref()
                    .ok_or_else(|| CliErr::validation("Missing --id <look_id>"))?;
                let look = engine_pipeline::load_color_look(&ws, lid).map_err(CliErr::not_found)?;
                let mut state = load_offline_state_with_project(project, scene, preset)?;
                let mut bus = CommandBus::default();
                let cmd = engine_pipeline::build_apply_color_look_command(&look);
                let _ = bus
                    .execute(&mut state, CommandSource::Cli, cmd, None)
                    .map_err(CliErr::internal)?;
                let saved = save_offline_if_needed(&state, scene, in_place, out_scene)?;
                Ok(json!({ "ok": true, "applied_id": look.id, "applied_name": look.name, "saved_to": saved }))
            }
            other => Err(CliErr::validation(format!(
                "Invalid color look action '{other}'. Valid: save, apply, list"
            ))),
        },
    }
}

fn save_offline_if_needed(
    state: &EngineState,
    scene: Option<&Path>,
    in_place: bool,
    out: Option<&Path>,
) -> Result<Option<String>, CliErr> {
    let target = if let Some(p) = out {
        Some(p)
    } else if in_place {
        scene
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
                "Expected .ron or .json output path, got '{}'",
                path.display()
            )));
        }
    }
    Ok(Some(path.display().to_string()))
}
