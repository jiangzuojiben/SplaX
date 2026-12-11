//! SplaX Stdio MCP Server (`splax mcp serve`) — Model-Agnostic JSON-RPC 2.0 Interface
//! for Claude / Gemini / OpenAI / Local VLM 3D Modeling Agents (`arXiv:2611.01860v1`).
//!
//! Speaks standard newline-delimited JSON-RPC 2.0 on stdin/stdout (logs strictly on stderr).
//! Supports both Live Studio `--attach auto` IPC AND Offline headless `--scene`/`--preset` modes!

use crate::agent_cmds::{
    InspectAction, LayoutAction, PipelineAction, VerifyArgs, run_inspect_live,
    run_inspect_offline, run_layout_live, run_layout_offline, run_pipeline, run_verify_live,
    run_verify_offline,
};
use crate::rpc_client::RpcClient;
use crate::{CliErr, load_offline_state_with_project};
use engine_command::bus::CommandBus;
use engine_command::command::{CommandSource, EngineCommand};
use engine_ecs::components::EntityId;
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_pipeline::PipelineSession;
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

pub struct McpServerContext {
    pub attach: Option<String>,
    pub token: Option<String>,
    pub scene: Option<PathBuf>,
    pub preset: Option<String>,
    pub project: Option<PathBuf>,
    pub timeout_ms: Option<u64>,
    pub offline_state: Option<engine_command::bus::EngineState>,
    pub offline_bus: CommandBus,
}

impl McpServerContext {
    pub fn new(
        attach: Option<String>,
        token: Option<String>,
        scene: Option<PathBuf>,
        preset: Option<String>,
        project: Option<PathBuf>,
        timeout_ms: Option<u64>,
    ) -> Self {
        Self {
            attach,
            token,
            scene,
            preset,
            project,
            timeout_ms,
            offline_state: None,
            offline_bus: CommandBus::new(),
        }
    }

    fn workspace_root(&self) -> PathBuf {
        self.project
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
    }

    fn connect_live(&self) -> Result<Option<RpcClient>, CliErr> {
        let Some(ref target) = self.attach else {
            return Ok(None);
        };
        let client = RpcClient::resolve(
            target,
            self.token.as_deref(),
            self.project.as_deref(),
            self.timeout_ms,
        )
        .map_err(CliErr::from_rpc)?;
        Ok(Some(client))
    }

    fn ensure_offline_state(&mut self) -> Result<&mut engine_command::bus::EngineState, CliErr> {
        if self.offline_state.is_none() {
            let st = load_offline_state_with_project(
                self.project.as_deref(),
                self.scene.as_deref(),
                self.preset.as_deref(),
            )?;
            self.offline_state = Some(st);
        }
        Ok(self.offline_state.as_mut().unwrap())
    }
}

/// Canonical list of SplaX Agentic 3D Modeling MCP tools with JSON Schemas.
pub fn mcp_tools_manifest() -> Value {
    json!([
        {
            "name": "splax_state_graph",
            "description": "Read-only compact SceneStateGraph (entities, transforms, world AABBs, ArchBuild sockets, and inferred on_top_of spatial relations). Call this first to ground spatial reasoning.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "splax_verify_scene",
            "description": "Run deterministic multi-level verification (Geometry, Support, Clearance, Connectivity, ScaleProportion, optional PhysicsStability). Returns 0..100 score, pass/fail, and actionable suggested_fix per issue.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "checks": { "type": "string", "description": "fast | all | comma-separated checks", "default": "fast" },
                    "float_tol": { "type": "number", "default": 0.15 },
                    "max_pen": { "type": "number", "default": 0.08 },
                    "record_checkpoint": { "type": "string", "description": "Optional checkpoint name to record into active pipeline session" }
                }
            }
        },
        {
            "name": "splax_layout_solve",
            "description": "Declarative relational layout solver (OnTopOf, GroundSnap, FlushAgainst, SnapSocket, Facing, MinClearance, KeepInsideBounds, DistributeAlongSpline). Automatically respects human-locked entities.",
            "inputSchema": {
                "type": "object",
                "required": ["constraints"],
                "properties": {
                    "constraints": { "type": "array", "items": { "type": "object" } },
                    "locked_entities": { "type": "array", "items": { "type": "integer" } },
                    "iterations": { "type": "integer", "default": 8 }
                }
            }
        },
        {
            "name": "splax_inspect_entity_sheet",
            "description": "Render a read-only 2x2 FRONT/RIGHT/TOP/ISO labeled multi-view PNG tightly framed around a target entity without mutating MainCamera.",
            "inputSchema": {
                "type": "object",
                "required": ["entity", "out"],
                "properties": {
                    "entity": { "type": "string", "description": "Entity ID or Name" },
                    "out": { "type": "string", "description": "Output PNG path" },
                    "tile_w": { "type": "integer", "default": 320 },
                    "tile_h": { "type": "integer", "default": 240 },
                    "isolate": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "splax_inspect_id_map",
            "description": "Render a FirePlace-inspired color-coded Entity-ID overlay PNG with stamped #ID badges and return the JSON entity legend.",
            "inputSchema": {
                "type": "object",
                "required": ["out"],
                "properties": {
                    "out": { "type": "string" },
                    "width": { "type": "integer", "default": 640 },
                    "height": { "type": "integer", "default": 360 }
                }
            }
        },
        {
            "name": "splax_inspect_compare",
            "description": "Compose a labeled BEFORE | AFTER | DIFF 3-panel visual comparison PNG and return pixel RMSE/max_channel_diff metrics.",
            "inputSchema": {
                "type": "object",
                "required": ["before", "after", "out"],
                "properties": {
                    "before": { "type": "string" },
                    "after": { "type": "string" },
                    "out": { "type": "string" }
                }
            }
        },
        {
            "name": "splax_render_health",
            "description": "Audit Final frame luminance, overexposure/underexposure clipping, and NanInfDetector pass for NaN/Inf pixel glitches.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "default": 480 },
                    "height": { "type": "integer", "default": 270 }
                }
            }
        },
        {
            "name": "splax_spawn_entity",
            "description": "Spawn a new SplaX entity from an EntityBlueprint JSON (undoable). Supports ArchBuild, Vegetation, GeoForm, CableAndCloth, SDF+CSG, Voxel, PixelMaterial, K.surface, and Lights.",
            "inputSchema": {
                "type": "object",
                "required": ["blueprint"],
                "properties": {
                    "blueprint": { "type": "object" }
                }
            }
        },
        {
            "name": "splax_patch_entity",
            "description": "Patch an existing entity's transform, name, active state, or components (undoable). Refuses to mutate human-locked entities unless force=true.",
            "inputSchema": {
                "type": "object",
                "required": ["id", "patch"],
                "properties": {
                    "id": { "type": "integer" },
                    "patch": { "type": "object" },
                    "force": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "splax_delete_entity",
            "description": "Delete an entity by ID (undoable). Refuses to delete human-locked entities.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "integer" }
                }
            }
        },
        {
            "name": "splax_checkpoint",
            "description": "Create a named rollback checkpoint before risky modeling edits or Best-of-K exploration.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": { "name": { "type": "string" } }
            }
        },
        {
            "name": "splax_rollback",
            "description": "Roll back the scene cleanly to a previously created named checkpoint.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": { "name": { "type": "string" } }
            }
        },
        {
            "name": "splax_pipeline_status",
            "description": "Inspect the active 6-stage PipelineSession (goal, current stage, locked entities, unresolved human spatial pins, best verified checkpoint).",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "splax_memory_search",
            "description": "Search `.splax/memory/` for reusable verified ModelingRecipes and accumulated DiagnosticLessons.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "default": 5 }
                }
            }
        }
    ])
}

fn check_human_lock(ws: &Path, entity_id: u64, force: bool) -> Result<(), CliErr> {
    if force {
        return Ok(());
    }
    if let Ok(Some(sess)) = PipelineSession::load_active(ws) {
        if sess.is_entity_locked(entity_id) {
            return Err(CliErr::validation(format!(
                "Entity #{entity_id} is human-locked in active PipelineSession '{}'. Respect the lock or ask the human director to unlock it.",
                sess.spec.run_id
            )));
        }
    }
    Ok(())
}

pub fn handle_mcp_request(ctx: &mut McpServerContext, req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(Value::Null);

    // JSON-RPC notifications have no `id` and expect no reply.
    if id.is_none() && method.starts_with("notifications/") {
        return None;
    }

    let result: Result<Value, (i32, String)> = match method {
        "initialize" => Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": { "subscribe": false, "listChanged": false }
            },
            "serverInfo": {
                "name": "splax-mcp",
                "version": env!("CARGO_PKG_VERSION")
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": mcp_tools_manifest() })),
        "resources/list" => Ok(json!({
            "resources": [
                {
                    "uri": "splax://skill/modeling",
                    "name": "SplaX Agentic 3D Modeling Skill SOP",
                    "mimeType": "text/markdown"
                },
                {
                    "uri": "splax://session/active",
                    "name": "Active 6-Stage Modeling Pipeline Session",
                    "mimeType": "application/json"
                }
            ]
        })),
        "resources/read" => {
            let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            let ws = ctx.workspace_root();
            match uri {
                "splax://skill/modeling" => {
                    let skill_path = ws.join(".splax").join("skills").join("splax-modeling").join("SKILL.md");
                    let text = std::fs::read_to_string(&skill_path)
                        .or_else(|_| std::fs::read_to_string(ws.join("docs").join("AGENT_MODELING_SKILL.md")))
                        .unwrap_or_else(|_| "# SplaX Agentic Modeling Skill\nUse splax_state_graph -> splax_layout_solve -> splax_verify_scene -> splax_inspect_entity_sheet.".into());
                    Ok(json!({
                        "contents": [{ "uri": uri, "mimeType": "text/markdown", "text": text }]
                    }))
                }
                "splax://session/active" => {
                    let sess = PipelineSession::load_active(&ws).unwrap_or(None);
                    let text = serde_json::to_string_pretty(&sess).unwrap_or_else(|_| "null".into());
                    Ok(json!({
                        "contents": [{ "uri": uri, "mimeType": "application/json", "text": text }]
                    }))
                }
                _ => Err((-32602, format!("Unknown MCP resource URI '{uri}'"))),
            }
        }
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match dispatch_mcp_tool(ctx, name, &args) {
                Ok(val) => Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                    }],
                    "isError": false
                })),
                Err(err) => Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": format!("[{}] {}", err.tag, err.message)
                    }],
                    "isError": true
                })),
            }
        }
        _ => Err((-32601, format!("Method not found: '{method}'"))),
    };

    let id_val = id.unwrap_or(Value::Null);
    Some(match result {
        Ok(res) => json!({ "jsonrpc": "2.0", "id": id_val, "result": res }),
        Err((code, msg)) => json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "error": { "code": code, "message": msg }
        }),
    })
}

fn dispatch_mcp_tool(ctx: &mut McpServerContext, name: &str, args: &Value) -> Result<Value, CliErr> {
    let ws = ctx.workspace_root();
    let live = ctx.connect_live()?;

    match name {
        "splax_state_graph" => {
            if let Some(ref rpc) = live {
                run_inspect_live(rpc, &InspectAction::StateGraph)
            } else {
                let st = ctx.ensure_offline_state()?;
                let sg = engine_scene::verifier::build_scene_state_graph(&st.world, &mut st.assets);
                Ok(serde_json::to_value(sg).unwrap_or_default())
            }
        }
        "splax_verify_scene" => {
            let vargs = VerifyArgs {
                checks: args.get("checks").and_then(|v| v.as_str()).unwrap_or("fast").to_string(),
                float_tol: args.get("float_tol").and_then(|v| v.as_f64()).unwrap_or(0.15) as f32,
                max_pen: args.get("max_pen").and_then(|v| v.as_f64()).unwrap_or(0.08) as f32,
                record_checkpoint: args.get("record_checkpoint").and_then(|v| v.as_str()).map(str::to_string),
                render_path: args.get("render_path").and_then(|v| v.as_str()).map(str::to_string),
                max_regression: args.get("max_regression").and_then(|v| v.as_f64()).unwrap_or(5.0) as f32,
            };
            if let Some(ref rpc) = live {
                run_verify_live(rpc, &vargs, Some(&ws))
            } else if ctx.offline_state.is_some() {
                let cfg = crate::agent_cmds::parse_verify_config(&vargs)?;
                let st = ctx.ensure_offline_state()?;
                let rep = engine_scene::verifier::verify_scene(&st.world, &mut st.assets, &cfg);
                Ok(serde_json::to_value(rep).unwrap_or_default())
            } else {
                run_verify_offline(&vargs, ctx.scene.as_deref(), ctx.preset.as_deref(), Some(&ws))
            }
        }
        "splax_layout_solve" => {
            let constraints_val = args
                .get("constraints")
                .ok_or_else(|| CliErr::validation("Missing required field 'constraints'"))?;
            let constraints_str = serde_json::to_string(constraints_val)
                .map_err(|e| CliErr::validation(format!("Invalid constraints JSON: {e}")))?;
            let locked = args.get("locked_entities").and_then(|v| v.as_array()).map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|n| n.to_string()))
                    .collect::<Vec<_>>()
                    .join(",")
            });
            let iterations = args.get("iterations").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
            let act = LayoutAction::Solve {
                constraints: constraints_str,
                locked,
                iterations,
            };
            if let Some(ref rpc) = live {
                run_layout_live(rpc, &act, Some(&ws))
            } else {
                run_layout_offline(&act, ctx.scene.as_deref(), ctx.preset.as_deref(), false, None, Some(&ws))
            }
        }
        "splax_inspect_entity_sheet" => {
            let entity = args
                .get("entity")
                .and_then(|v| v.as_str().map(str::to_string).or_else(|| v.as_u64().map(|n| n.to_string())))
                .ok_or_else(|| CliErr::validation("Missing 'entity'"))?;
            let out = PathBuf::from(
                args.get("out")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| CliErr::validation("Missing 'out' PNG path"))?,
            );
            let act = InspectAction::EntitySheet {
                entity,
                out,
                tile_w: args.get("tile_w").and_then(|v| v.as_u64()).unwrap_or(320) as u32,
                tile_h: args.get("tile_h").and_then(|v| v.as_u64()).unwrap_or(240) as u32,
                isolate: args.get("isolate").and_then(|v| v.as_bool()).unwrap_or(false),
            };
            if let Some(ref rpc) = live {
                run_inspect_live(rpc, &act)
            } else {
                run_inspect_offline(&act, ctx.project.as_deref(), ctx.scene.as_deref(), ctx.preset.as_deref())
            }
        }
        "splax_inspect_id_map" => {
            let out = PathBuf::from(
                args.get("out")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| CliErr::validation("Missing 'out' PNG path"))?,
            );
            let act = InspectAction::IdMap {
                out,
                width: args.get("width").and_then(|v| v.as_u64()).unwrap_or(640) as u32,
                height: args.get("height").and_then(|v| v.as_u64()).unwrap_or(360) as u32,
            };
            if let Some(ref rpc) = live {
                run_inspect_live(rpc, &act)
            } else {
                run_inspect_offline(&act, ctx.project.as_deref(), ctx.scene.as_deref(), ctx.preset.as_deref())
            }
        }
        "splax_inspect_compare" => {
            let act = InspectAction::Compare {
                before: PathBuf::from(args.get("before").and_then(|v| v.as_str()).ok_or_else(|| CliErr::validation("Missing 'before'"))?),
                after: PathBuf::from(args.get("after").and_then(|v| v.as_str()).ok_or_else(|| CliErr::validation("Missing 'after'"))?),
                out: PathBuf::from(args.get("out").and_then(|v| v.as_str()).ok_or_else(|| CliErr::validation("Missing 'out'"))?),
            };
            run_inspect_offline(&act, None, None, None)
        }
        "splax_render_health" => {
            let act = InspectAction::Health {
                width: args.get("width").and_then(|v| v.as_u64()).unwrap_or(480) as u32,
                height: args.get("height").and_then(|v| v.as_u64()).unwrap_or(270) as u32,
            };
            if let Some(ref rpc) = live {
                run_inspect_live(rpc, &act)
            } else {
                run_inspect_offline(&act, ctx.project.as_deref(), ctx.scene.as_deref(), ctx.preset.as_deref())
            }
        }
        "splax_spawn_entity" => {
            let bp: EntityBlueprint = serde_json::from_value(
                args.get("blueprint")
                    .cloned()
                    .ok_or_else(|| CliErr::validation("Missing 'blueprint'"))?,
            )
            .map_err(|e| CliErr::validation(format!("Invalid EntityBlueprint: {e}")))?;
            let cmd = EngineCommand::SpawnEntity { blueprint: bp };
            if let Some(ref rpc) = live {
                rpc.call("engine.exec", serde_json::to_value(&cmd).unwrap())
                    .map_err(CliErr::from_rpc)
            } else {
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute(st, CommandSource::Cli, cmd, None)
                        .map_err(CliErr::internal)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_patch_entity" => {
            let id = args.get("id").and_then(|v| v.as_u64()).ok_or_else(|| CliErr::validation("Missing 'id'"))?;
            let force = args.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
            check_human_lock(&ws, id, force)?;
            let patch: EntityPatch = serde_json::from_value(
                args.get("patch")
                    .cloned()
                    .ok_or_else(|| CliErr::validation("Missing 'patch'"))?,
            )
            .map_err(|e| CliErr::validation(format!("Invalid EntityPatch: {e}")))?;
            let cmd = EngineCommand::PatchEntity { id: EntityId(id), patch };
            if let Some(ref rpc) = live {
                rpc.call("engine.exec", serde_json::to_value(&cmd).unwrap())
                    .map_err(CliErr::from_rpc)
            } else {
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute(st, CommandSource::Cli, cmd, None)
                        .map_err(CliErr::internal)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_delete_entity" => {
            let id = args.get("id").and_then(|v| v.as_u64()).ok_or_else(|| CliErr::validation("Missing 'id'"))?;
            check_human_lock(&ws, id, false)?;
            let cmd = EngineCommand::DeleteEntity { id: EntityId(id) };
            if let Some(ref rpc) = live {
                rpc.call("engine.exec", serde_json::to_value(&cmd).unwrap())
                    .map_err(CliErr::from_rpc)
            } else {
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute(st, CommandSource::Cli, cmd, None)
                        .map_err(CliErr::internal)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_checkpoint" => {
            let ckpt = args.get("name").and_then(|v| v.as_str()).ok_or_else(|| CliErr::validation("Missing 'name'"))?.to_string();
            let cmd = EngineCommand::Checkpoint { name: ckpt };
            if let Some(ref rpc) = live {
                rpc.call("engine.exec", serde_json::to_value(&cmd).unwrap())
                    .map_err(CliErr::from_rpc)
            } else {
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute(st, CommandSource::Cli, cmd, None)
                        .map_err(CliErr::internal)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_rollback" => {
            let ckpt = args.get("name").and_then(|v| v.as_str()).ok_or_else(|| CliErr::validation("Missing 'name'"))?.to_string();
            let cmd = EngineCommand::Rollback { name: ckpt };
            if let Some(ref rpc) = live {
                rpc.call("engine.exec", serde_json::to_value(&cmd).unwrap())
                    .map_err(CliErr::from_rpc)
            } else {
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute(st, CommandSource::Cli, cmd, None)
                        .map_err(CliErr::internal)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_pipeline_status" => run_pipeline(
            &PipelineAction::Status { run_id: None },
            ctx.scene.as_deref(),
            ctx.preset.as_deref(),
            Some(&ws),
        ),
        "splax_memory_search" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
            run_pipeline(
                &PipelineAction::MemorySearch { query, limit },
                ctx.scene.as_deref(),
                ctx.preset.as_deref(),
                Some(&ws),
            )
        }
        other => Err(CliErr::validation(format!("Unknown MCP tool '{other}'"))),
    }
}

/// Run the blocking newline-delimited JSON-RPC 2.0 Stdio MCP loop until EOF.
pub fn run_mcp_stdio_server(mut ctx: McpServerContext) -> Result<(), CliErr> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out_lock = stdout.lock();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => return Err(CliErr::internal(format!("MCP stdin read error: {e}"))),
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_reply = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                let _ = writeln!(out_lock, "{err_reply}");
                let _ = out_lock.flush();
                continue;
            }
        };
        if let Some(reply) = handle_mcp_request(&mut ctx, &req) {
            writeln!(out_lock, "{reply}")
                .map_err(|e| CliErr::internal(format!("MCP stdout write error: {e}")))?;
            out_lock
                .flush()
                .map_err(|e| CliErr::internal(format!("MCP stdout flush error: {e}")))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_stdio_protocol_initialize_list_and_tool_calls_work() {
        let mut ctx = McpServerContext::new(
            None,
            None,
            None,
            Some("modeling_showcase".into()),
            None,
            None,
        );

        let init = handle_mcp_request(
            &mut ctx,
            &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        )
        .expect("init reply");
        assert_eq!(init["result"]["serverInfo"]["name"], "splax-mcp");

        let tools = handle_mcp_request(
            &mut ctx,
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        )
        .expect("tools/list reply");
        let list = tools["result"]["tools"].as_array().expect("tools array");
        assert_eq!(list.len(), 14, "expected 14 SplaX agentic modeling MCP tools");

        // Call splax_state_graph against modeling_showcase preset
        let sg = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "splax_state_graph", "arguments": {} }
            }),
        )
        .expect("state_graph reply");
        assert_eq!(sg["result"]["isError"], false);
        let text = sg["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("HeroStoneArch"), "state graph should contain HeroStoneArch");

        // Call splax_verify_scene against modeling_showcase preset
        let ver = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "splax_verify_scene", "arguments": { "checks": "fast" } }
            }),
        )
        .expect("verify_scene reply");
        assert_eq!(ver["result"]["isError"], false);
        let vtext = ver["result"]["content"][0]["text"].as_str().unwrap();
        assert!(vtext.contains("\"score\""), "verify_scene should return numeric score");
    }
}
