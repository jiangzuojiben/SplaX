//! SplaX Stdio MCP Server (`splax mcp serve`) — Model-Agnostic JSON-RPC 2.0 Interface
//! for DeepSeek Harness (`dsh`), Claude Code, Gemini, Codex, and OpenAI Agents.
//!
//! Architectural invariants:
//! - Fixed, canonically sorted ~20-tool manifest generated from `ToolRegistry` SSOT (Prefix-Cache friendly)
//! - Progressive disclosure (`splax_tool_search`, `splax_describe`) + Sandboxed Luau Authoring PTC (`splax_ptc_luau`)
//! - 100% Unified State Parity between Live Studio (`--attach auto`) and Offline Headless (`--scene`/`--preset`)
//! - Structured self-healing `AgentDiagnostic` errors + Event-Sourced Trajectory logging

use crate::agent_cmds::{
    InspectAction, LayoutAction, PipelineAction, VerifyArgs, run_inspect_live,
    run_inspect_on_state, run_layout_live, run_pipeline, run_verify_live,
};
use crate::rpc_client::RpcClient;
use crate::{CliErr, load_offline_state_with_project};
use engine_command::bus::CommandBus;
use engine_command::command::{CommandSource, EngineCommand};
use engine_command::{CapabilityScope, ExecutionPolicy, ToolAccessMode, ToolRegistry};
use engine_ecs::components::EntityId;
use engine_ecs::validation::{AgentDiagnostic, ValidationMode};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_pipeline::{
    AgentCallEvent, AgentCallSource, CallStatus, HarnessMonitor, HarnessSession,
    append_trajectory_event, classify_error_status, load_checkpoint_scene, save_checkpoint_scene,
    summarize_json_compact,
};
use engine_scene::layout_solver::{SpatialConstraint, solve_spatial_constraints};
use engine_scene::scene_doc::SceneDoc;
use engine_scene::verifier::{
    VerificationConfig, VerifyCheckKind, build_scene_state_graph, verify_scene_with_vfs,
};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub struct McpServerContext {
    pub attach: Option<String>,
    pub token: Option<String>,
    pub scene: Option<PathBuf>,
    pub preset: Option<String>,
    pub project: Option<PathBuf>,
    pub timeout_ms: Option<u64>,
    pub offline_state: Option<engine_command::bus::EngineState>,
    pub offline_bus: CommandBus,
    pub active_scope: CapabilityScope,
    pub monitor: HarnessMonitor,
    pub registry: ToolRegistry,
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
            active_scope: CapabilityScope::FullControl,
            monitor: HarnessMonitor::default(),
            registry: ToolRegistry::builtin(),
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

    fn offline_policy(&self, dry_run: bool, force_unlock: bool) -> ExecutionPolicy {
        let ws = self.workspace_root();
        let locked: HashSet<u64> = HarnessSession::load_active(&ws)
            .ok()
            .flatten()
            .map(|s| s.spec.locked_entities.into_iter().collect())
            .unwrap_or_default();
        ExecutionPolicy {
            validation: ValidationMode::Strict,
            scope: self.active_scope,
            locked_entities: locked,
            allow_locked_override: force_unlock,
            dry_run,
        }
    }

    fn record_offline_event(
        &mut self,
        tool_name: &str,
        access_mode: ToolAccessMode,
        dry_run: bool,
        duration_ms: u64,
        args: &Value,
        res: &Result<Value, CliErr>,
    ) {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let (status, result_summary, affected_entities, diagnostic) = match res {
            Ok(val) => {
                let mut ents = Vec::new();
                if let Some(id) = val.get("affected_entity").and_then(|v| v.as_u64()) {
                    ents.push(id);
                }
                for key in ["spawned_ids", "patched_ids", "deleted_ids"] {
                    if let Some(arr) = val.get(key).and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(id) = item.as_u64() {
                                if !ents.contains(&id) {
                                    ents.push(id);
                                }
                            }
                        }
                    }
                }
                let st = if dry_run {
                    CallStatus::DryRunOk
                } else {
                    CallStatus::Ok
                };
                (st, summarize_json_compact(val, 200), ents, None)
            }
            Err(err) => {
                let (st, diag) = classify_error_status(&err.message);
                let summary = diag
                    .as_ref()
                    .map(|d| d.to_string())
                    .unwrap_or_else(|| err.message.clone());
                (st, summary, Vec::new(), diag)
            }
        };
        let ev = self.monitor.record(AgentCallEvent {
            seq: 0,
            timestamp_secs: ts,
            corr_id: format!("mcp-{}", self.monitor.stats().total_calls + 1),
            source: if tool_name == "splax_ptc_luau" {
                AgentCallSource::Ptc
            } else {
                AgentCallSource::Mcp
            },
            tool_name: tool_name.to_string(),
            access_mode,
            scope: self.active_scope,
            dry_run,
            duration_ms,
            status,
            args_summary: summarize_json_compact(args, 160),
            result_summary,
            affected_entities,
            diagnostic,
        });
        let ws = self.workspace_root();
        if let Ok(Some(sess)) = HarnessSession::load_active(&ws) {
            let _ = append_trajectory_event(&ws, &sess.spec.run_id, &ev);
        }
    }
}

/// Canonical, deterministically sorted SSOT MCP tools manifest generated from `ToolRegistry`.
pub fn mcp_tools_manifest() -> Value {
    let reg = ToolRegistry::builtin();
    let list: Vec<Value> = reg
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": format!("[{}] {}", t.access_mode.badge(), t.summary),
                "inputSchema": t.input_schema,
            })
        })
        .collect();
    Value::Array(list)
}

fn format_mcp_error_payload(err: &CliErr) -> String {
    if let Some(diag) = AgentDiagnostic::parse_tagged_str(&err.message) {
        serde_json::to_string_pretty(&json!({
            "error": err.tag,
            "diagnostic": diag,
        }))
        .unwrap_or_else(|_| diag.to_string())
    } else {
        serde_json::to_string_pretty(&json!({
            "error": err.tag,
            "message": err.message,
        }))
        .unwrap_or_else(|_| format!("[{}] {}", err.tag, err.message))
    }
}

pub fn handle_mcp_request(ctx: &mut McpServerContext, req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(Value::Null);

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
                    "uri": "splax://skill/core",
                    "name": "SplaX Agent-Native Core Rules, Tool Discovery & Luau PTC Guide",
                    "mimeType": "text/markdown"
                },
                {
                    "uri": "splax://skill/modeling",
                    "name": "SplaX Agentic 3D Modeling 6-Stage SOP",
                    "mimeType": "text/markdown"
                },
                {
                    "uri": "splax://skill/gameplay",
                    "name": "SplaX Luau Gameplay & Headless Playtest SOP",
                    "mimeType": "text/markdown"
                },
                {
                    "uri": "splax://session/active",
                    "name": "Active Unified Harness Session & FeatureContracts",
                    "mimeType": "application/json"
                },
                {
                    "uri": "splax://monitor/recent",
                    "name": "Recent Agent Invocation Monitor Telemetry & KPIs",
                    "mimeType": "application/json"
                }
            ]
        })),
        "resources/read" => {
            let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            let ws = ctx.workspace_root();
            match uri {
                "splax://skill/core" => {
                    let text = std::fs::read_to_string(
                        ws.join(".splax").join("skills").join("splax-core").join("SKILL.md"),
                    )
                    .unwrap_or_else(|_| {
                        "# SplaX Core Agent Rules\n1. Call splax_describe before guessing schemas.\n2. Prefer splax_ptc_luau for multi-step authoring.\n3. Verify with splax_scene_validate & splax_verify_scene."
                            .into()
                    });
                    Ok(json!({
                        "contents": [{ "uri": uri, "mimeType": "text/markdown", "text": text }]
                    }))
                }
                "splax://skill/modeling" => {
                    let skill_path = ws
                        .join(".splax")
                        .join("skills")
                        .join("splax-modeling")
                        .join("SKILL.md");
                    let text = std::fs::read_to_string(&skill_path)
                        .or_else(|_| {
                            std::fs::read_to_string(ws.join("docs").join("AGENT_MODELING_SKILL.md"))
                        })
                        .unwrap_or_else(|_| {
                            "# SplaX Agentic Modeling Skill\nUse splax_state_graph -> splax_ptc_luau / splax_layout_solve -> splax_verify_scene -> splax_inspect_entity_sheet."
                                .into()
                        });
                    Ok(json!({
                        "contents": [{ "uri": uri, "mimeType": "text/markdown", "text": text }]
                    }))
                }
                "splax://skill/gameplay" => {
                    let text = std::fs::read_to_string(
                        ws.join(".splax")
                            .join("skills")
                            .join("splax-gameplay")
                            .join("SKILL.md"),
                    )
                    .unwrap_or_else(|_| {
                        "# SplaX Gameplay Skill\nRun `splax script types`, `splax script check`, and `splax script test --frames 60`."
                            .into()
                    });
                    Ok(json!({
                        "contents": [{ "uri": uri, "mimeType": "text/markdown", "text": text }]
                    }))
                }
                "splax://session/active" => {
                    let sess = HarnessSession::load_active(&ws).unwrap_or(None);
                    let text = serde_json::to_string_pretty(&sess).unwrap_or_else(|_| "null".into());
                    Ok(json!({
                        "contents": [{ "uri": uri, "mimeType": "application/json", "text": text }]
                    }))
                }
                "splax://monitor/recent" => {
                    let snap = json!({
                        "active_scope": ctx.active_scope,
                        "stats": ctx.monitor.stats(),
                        "recent_events": ctx.monitor.recent(50),
                    });
                    let text = serde_json::to_string_pretty(&snap).unwrap_or_else(|_| "{}".into());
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
            let started = Instant::now();
            let access_mode = ctx
                .registry
                .get(name)
                .map(|t| t.access_mode)
                .unwrap_or(ToolAccessMode::Admin);
            let dry_run = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
            let call_res = dispatch_mcp_tool(ctx, name, &args);
            if ctx.attach.is_none() {
                ctx.record_offline_event(
                    name,
                    access_mode,
                    dry_run,
                    started.elapsed().as_millis() as u64,
                    &args,
                    &call_res,
                );
            }
            match call_res {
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
                        "text": format_mcp_error_payload(&err)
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
        // ── Progressive Discovery (SSOT) ──────────────────────────────────
        "splax_tool_search" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let domain = args.get("domain").and_then(|v| v.as_str());
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(12) as usize;
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.tool_search",
                    json!({ "query": query, "domain": domain, "limit": limit, "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                Ok(ctx.registry.search(query, domain, limit))
            }
        }
        "splax_describe" => {
            let kind = args
                .get("kind")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing required field 'kind'"))?;
            let target = args
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing required field 'name'"))?;
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.tool_describe",
                    json!({ "kind": kind, "name": target, "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                ctx.registry
                    .describe(kind, target)
                    .map_err(|d| CliErr::validation(d.to_tagged_string()))
            }
        }

        // ── Sandboxed Luau Authoring PTC & Atomic Batch ───────────────────
        "splax_ptc_luau" => {
            let script = args
                .get("script")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing required field 'script'"))?;
            let dry_run = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
            let max_spawns = args.get("max_spawns").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.ptc_run",
                    json!({
                        "script": script,
                        "dry_run": dry_run,
                        "max_spawns": max_spawns,
                        "_source": "mcp",
                    }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let policy = ctx.offline_policy(dry_run, false);
                let vfs_ctx = engine_vfs::ProjectContext::discover(ctx.project.as_deref()).ok();
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    engine_runtime::harness_bridge::execute_ptc_on_state(
                        &mut bus,
                        st,
                        vfs_ctx.as_ref().map(|c| c.vfs.as_ref()),
                        &policy,
                        script,
                        engine_script::PtcLimits {
                            max_spawns,
                            ..Default::default()
                        },
                    )
                    .map_err(CliErr::validation)
                };
                ctx.offline_bus = bus;
                let (out, _dirty) = res?;
                Ok(json!({
                    "dry_run": dry_run,
                    "return_value": out.return_value,
                    "logs": out.logs,
                    "ops_executed": out.ops_executed,
                    "spawned_ids": out.spawned_ids,
                    "patched_ids": out.patched_ids,
                    "deleted_ids": out.deleted_ids,
                    "instructions_used": out.instructions_used,
                }))
            }
        }
        "splax_exec_batch" => {
            let label = args
                .get("label")
                .and_then(|v| v.as_str())
                .unwrap_or("MCP Batch")
                .to_string();
            let dry_run = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
            let cmds_val = args
                .get("commands")
                .cloned()
                .ok_or_else(|| CliErr::validation("Missing required field 'commands'"))?;
            let cmds: Vec<EngineCommand> = serde_json::from_value(cmds_val)
                .map_err(|e| CliErr::validation(format!("Invalid EngineCommand array: {e}")))?;
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.batch",
                    json!({
                        "label": label,
                        "commands": cmds,
                        "dry_run": dry_run,
                        "_source": "mcp",
                    }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let policy = ctx.offline_policy(dry_run, false);
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute_batch_with_policy(st, CommandSource::Agent, label, cmds, &policy)
                        .map_err(CliErr::validation)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }

        // ── Grounding, Integrity Validation & Deterministic Verification ──
        "splax_state_graph" => {
            let max_entities = args.get("max_entities").and_then(|v| v.as_u64()).map(|n| n as usize);
            let mut val = if let Some(ref rpc) = live {
                run_inspect_live(rpc, &InspectAction::StateGraph)?
            } else {
                let st = ctx.ensure_offline_state()?;
                let sg = build_scene_state_graph(&st.world, &mut st.assets);
                serde_json::to_value(sg).unwrap_or_default()
            };
            if let Some(limit) = max_entities {
                if let Some(ents) = val.get_mut("entities").and_then(|v| v.as_array_mut()) {
                    if ents.len() > limit {
                        let total = ents.len();
                        ents.truncate(limit);
                        val["truncated_from"] = json!(total);
                    }
                }
            }
            Ok(val)
        }
        "splax_scene_validate" => {
            if let Some(ref rpc) = live {
                rpc.call("engine.scene_validate", json!({ "_source": "mcp" }))
                    .map_err(CliErr::from_rpc)
            } else {
                let vfs_ctx = engine_vfs::ProjectContext::discover(ctx.project.as_deref()).ok();
                let st = ctx.ensure_offline_state()?;
                let cfg = VerificationConfig {
                    checks: VerifyCheckKind::INTEGRITY_ONLY.to_vec(),
                    ..Default::default()
                };
                let rep = verify_scene_with_vfs(
                    &st.world,
                    &mut st.assets,
                    vfs_ctx.as_ref().map(|c| c.vfs.as_ref()),
                    &cfg,
                );
                Ok(json!({
                    "valid": rep.passed,
                    "scene": st.world.meta.name,
                    "entities": rep.total_entities,
                    "splats": rep.total_splats,
                    "report": rep,
                }))
            }
        }
        "splax_verify_scene" => {
            let vargs = VerifyArgs {
                checks: args
                    .get("checks")
                    .and_then(|v| v.as_str())
                    .unwrap_or("fast")
                    .to_string(),
                float_tol: args.get("float_tol").and_then(|v| v.as_f64()).unwrap_or(0.15) as f32,
                max_pen: args.get("max_pen").and_then(|v| v.as_f64()).unwrap_or(0.08) as f32,
                record_checkpoint: args
                    .get("record_checkpoint")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                render_path: args
                    .get("render_path")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                max_regression: args
                    .get("max_regression")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(5.0) as f32,
            };
            if let Some(ref rpc) = live {
                run_verify_live(rpc, &vargs, Some(&ws))
            } else {
                let cfg = crate::agent_cmds::parse_verify_config(&vargs)?;
                let vfs_ctx = engine_vfs::ProjectContext::discover(ctx.project.as_deref()).ok();
                let st = ctx.ensure_offline_state()?;
                let rep = verify_scene_with_vfs(
                    &st.world,
                    &mut st.assets,
                    vfs_ctx.as_ref().map(|c| c.vfs.as_ref()),
                    &cfg,
                );
                let rep_val = serde_json::to_value(&rep).unwrap_or_default();
                if let Some(ref ckpt) = vargs.record_checkpoint {
                    if let Ok(Some(mut sess)) = HarnessSession::load_active(&ws) {
                        sess.evaluate_contracts(&st.world, Some(&rep), None, None, None);
                        let guard = sess.record_verification_and_guard(
                            ckpt,
                            rep,
                            vargs.render_path.clone(),
                            "MCP offline verify",
                            vargs.max_regression,
                        );
                        let _ = sess.save_to_workspace(&ws, true);
                        return Ok(json!({ "report": rep_val, "regression_guard": guard }));
                    }
                }
                Ok(rep_val)
            }
        }
        "splax_layout_solve" => {
            let constraints_val = args
                .get("constraints")
                .ok_or_else(|| CliErr::validation("Missing required field 'constraints'"))?;
            let iterations = args.get("iterations").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
            if let Some(ref rpc) = live {
                let constraints_str = serde_json::to_string(constraints_val)
                    .map_err(|e| CliErr::validation(format!("Invalid constraints JSON: {e}")))?;
                let locked = args.get("locked_entities").and_then(|v| v.as_array()).map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n.to_string()))
                        .collect::<Vec<_>>()
                        .join(",")
                });
                let act = LayoutAction::Solve {
                    constraints: constraints_str,
                    locked,
                    iterations,
                };
                run_layout_live(rpc, &act, Some(&ws))
            } else {
                // Unified offline state: solves directly on `ctx.offline_state`!
                let list: Vec<SpatialConstraint> = serde_json::from_value(constraints_val.clone())
                    .map_err(|e| CliErr::validation(format!("Invalid SpatialConstraint array: {e}")))?;
                let policy = ctx.offline_policy(false, false);
                let mut locked: HashSet<EntityId> =
                    policy.locked_entities.iter().copied().map(EntityId).collect();
                if let Some(arr) = args.get("locked_entities").and_then(|v| v.as_array()) {
                    for x in arr {
                        if let Some(id) = x.as_u64() {
                            locked.insert(EntityId(id));
                        }
                    }
                }
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    let solved = solve_spatial_constraints(
                        &st.world,
                        &mut st.assets,
                        &list,
                        &locked,
                        iterations,
                    );
                    let applied = solved.patches.len();
                    if !solved.patches.is_empty() {
                        let cmds: Vec<EngineCommand> = solved
                            .patches
                            .into_iter()
                            .map(|(eid, patch)| EngineCommand::PatchEntity { id: eid, patch })
                            .collect();
                        bus.execute_batch_with_policy(
                            st,
                            CommandSource::Agent,
                            "MCP Layout Solve",
                            cmds,
                            &policy,
                        )
                        .map_err(CliErr::validation)?;
                    }
                    Ok(json!({
                        "applied_patches": applied,
                        "report": solved.report,
                    }))
                };
                ctx.offline_bus = bus;
                res
            }
        }

        // ── Read-Only Visual Observers (Unified Offline State!) ───────────
        "splax_inspect_entity_sheet" => {
            let entity = args
                .get("entity")
                .and_then(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .or_else(|| v.as_u64().map(|n| n.to_string()))
                })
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
                let st = ctx.ensure_offline_state()?;
                run_inspect_on_state(st, &act)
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
                let st = ctx.ensure_offline_state()?;
                run_inspect_on_state(st, &act)
            }
        }
        "splax_inspect_compare" => {
            let act = InspectAction::Compare {
                before: PathBuf::from(
                    args.get("before")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| CliErr::validation("Missing 'before'"))?,
                ),
                after: PathBuf::from(
                    args.get("after")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| CliErr::validation("Missing 'after'"))?,
                ),
                out: PathBuf::from(
                    args.get("out")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| CliErr::validation("Missing 'out'"))?,
                ),
            };
            crate::agent_cmds::run_inspect_offline(&act, None, None, None)
        }
        "splax_render_health" => {
            let act = InspectAction::Health {
                width: args.get("width").and_then(|v| v.as_u64()).unwrap_or(480) as u32,
                height: args.get("height").and_then(|v| v.as_u64()).unwrap_or(270) as u32,
            };
            if let Some(ref rpc) = live {
                run_inspect_live(rpc, &act)
            } else {
                let st = ctx.ensure_offline_state()?;
                run_inspect_on_state(st, &act)
            }
        }

        // ── Strict-Validated Entity Mutations & Persistence ───────────────
        "splax_spawn_entity" => {
            let dry_run = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
            let bp: EntityBlueprint = serde_json::from_value(
                args.get("blueprint")
                    .cloned()
                    .ok_or_else(|| CliErr::validation("Missing 'blueprint'"))?,
            )
            .map_err(|e| CliErr::validation(format!("Invalid EntityBlueprint: {e}")))?;
            let cmd = EngineCommand::SpawnEntity { blueprint: bp };
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.exec",
                    json!({ "command": cmd, "dry_run": dry_run, "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let policy = ctx.offline_policy(dry_run, false);
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute_with_policy(st, CommandSource::Agent, cmd, None, &policy)
                        .map_err(CliErr::validation)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_patch_entity" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| CliErr::validation("Missing 'id'"))?;
            let force = args.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
            let dry_run = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
            let merge_components = args
                .get("merge_components")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let mut patch: EntityPatch = serde_json::from_value(
                args.get("patch")
                    .cloned()
                    .ok_or_else(|| CliErr::validation("Missing 'patch'"))?,
            )
            .map_err(|e| CliErr::validation(format!("Invalid EntityPatch: {e}")))?;
            patch.merge_components = merge_components;
            let cmd = EngineCommand::PatchEntity {
                id: EntityId(id),
                patch,
            };
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.exec",
                    json!({ "command": cmd, "dry_run": dry_run, "force": force, "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let policy = ctx.offline_policy(dry_run, force);
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute_with_policy(st, CommandSource::Agent, cmd, None, &policy)
                        .map_err(CliErr::validation)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_delete_entity" => {
            let id = args
                .get("id")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| CliErr::validation("Missing 'id'"))?;
            let dry_run = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
            let cmd = EngineCommand::DeleteEntity { id: EntityId(id) };
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.exec",
                    json!({ "command": cmd, "dry_run": dry_run, "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let policy = ctx.offline_policy(dry_run, false);
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    bus.execute_with_policy(st, CommandSource::Agent, cmd, None, &policy)
                        .map_err(CliErr::validation)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_save_scene" => {
            let target_path = args
                .get("path")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .or_else(|| ctx.scene.clone())
                .ok_or_else(|| {
                    CliErr::validation(
                        "Specify 'path' (e.g. 'scenes/out.ron') or launch MCP with --scene <file.ron>",
                    )
                })?;
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.scene_save",
                    json!({ "path": target_path.display().to_string(), "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let st = ctx.ensure_offline_state()?;
                let doc = SceneDoc::from_world_with_settings(
                    &st.world,
                    Some(st.settings.clone()),
                    Some(st.camera.clone()),
                );
                if target_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|e| e.eq_ignore_ascii_case("json"))
                    .unwrap_or(false)
                {
                    doc.save_json(&target_path).map_err(CliErr::internal)?;
                } else {
                    doc.save_ron(&target_path).map_err(CliErr::internal)?;
                }
                Ok(json!({
                    "saved": target_path.display().to_string(),
                    "entities": doc.entities.len(),
                }))
            }
        }

        // ── Durable Checkpoints & Rollback ────────────────────────────────
        "splax_checkpoint" => {
            let ckpt = args
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing 'name'"))?
                .to_string();
            let cmd = EngineCommand::Checkpoint { name: ckpt.clone() };
            if let Some(ref rpc) = live {
                rpc.call("engine.exec", json!({ "command": cmd, "_source": "mcp" }))
                    .map_err(CliErr::from_rpc)
            } else {
                let policy = ctx.offline_policy(false, false);
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    let out = bus
                        .execute_with_policy(st, CommandSource::Agent, cmd, None, &policy)
                        .map_err(CliErr::internal)?;
                    if let Ok(Some(sess)) = HarnessSession::load_active(&ws) {
                        let doc = SceneDoc::from_world_with_settings(
                            &st.world,
                            Some(st.settings.clone()),
                            Some(st.camera.clone()),
                        );
                        let _ = save_checkpoint_scene(&ws, &sess.spec.run_id, &ckpt, &doc);
                    }
                    Ok(out)
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }
        "splax_rollback" => {
            let ckpt = args
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing 'name'"))?
                .to_string();
            let cmd = EngineCommand::Rollback { name: ckpt.clone() };
            if let Some(ref rpc) = live {
                rpc.call("engine.exec", json!({ "command": cmd, "_source": "mcp" }))
                    .map_err(CliErr::from_rpc)
            } else {
                let policy = ctx.offline_policy(false, false);
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = {
                    let st = ctx.ensure_offline_state()?;
                    if !bus.has_checkpoint(&ckpt) {
                        if let Ok(Some(sess)) = HarnessSession::load_active(&ws) {
                            if let Ok(doc) = load_checkpoint_scene(&ws, &sess.spec.run_id, &ckpt) {
                                bus.execute_with_policy(
                                    st,
                                    CommandSource::Agent,
                                    EngineCommand::LoadSceneDoc {
                                        doc,
                                        reframe: false,
                                    },
                                    None,
                                    &policy,
                                )
                                .map_err(CliErr::internal)
                            } else {
                                Err(CliErr::not_found(format!("Checkpoint '{ckpt}' not found")))
                            }
                        } else {
                            Err(CliErr::not_found(format!("Checkpoint '{ckpt}' not found")))
                        }
                    } else {
                        bus.execute_with_policy(st, CommandSource::Agent, cmd, None, &policy)
                            .map_err(CliErr::internal)
                    }
                };
                ctx.offline_bus = bus;
                let (rec, _dirty) = res?;
                Ok(serde_json::to_value(rec).unwrap_or_default())
            }
        }

        // ── Harness Status & 3-Tier Memory ────────────────────────────────
        "splax_pipeline_status" => {
            let mut base = run_pipeline(
                &PipelineAction::Status { run_id: None },
                ctx.scene.as_deref(),
                ctx.preset.as_deref(),
                Some(&ws),
            )?;
            if let Some(ref rpc) = live {
                if let Ok(mon) = rpc.call("engine.harness_monitor", json!({ "limit": 10 })) {
                    base["monitor"] = mon;
                }
            } else {
                base["monitor"] = json!({
                    "active_scope": ctx.active_scope,
                    "stats": ctx.monitor.stats(),
                });
            }
            Ok(base)
        }
        "splax_memory_search" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
            run_pipeline(
                &PipelineAction::MemorySearch { query, limit },
                ctx.scene.as_deref(),
                ctx.preset.as_deref(),
                Some(&ws),
            )
        }
        other => {
            let valid = ctx.registry.names();
            let diag = AgentDiagnostic::new(
                "UNKNOWN_TOOL",
                format!("tools/call.{other}"),
                format!("Unknown MCP tool '{other}'."),
                engine_ecs::validation::suggest_closest(other, &valid, 4),
                "Call splax_tool_search(query='<keyword>') to discover available tools.",
            );
            Err(CliErr::validation(diag.to_tagged_string()))
        }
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
        assert_eq!(list.len(), 20, "expected 20 SSOT SplaX Harness MCP tools");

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

    #[test]
    fn mcp_self_healing_diagnostic_ptc_luau_dry_run_and_offline_state_parity() {
        let mut ctx = McpServerContext::new(
            None,
            None,
            None,
            Some("modeling_showcase".into()),
            None,
            None,
        );

        // 1. Typo component must fail fast with structured AgentDiagnostic + did_you_mean
        let bad = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "splax_spawn_entity",
                    "arguments": {
                        "blueprint": {
                            "name": "BrokenLight",
                            "components": { "point_ligh": { "intensity": 2.0 } }
                        }
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(bad["result"]["isError"], true);
        let err_txt = bad["result"]["content"][0]["text"].as_str().unwrap();
        assert!(err_txt.contains("UNKNOWN_COMPONENT"));
        assert!(err_txt.contains("point_light"));

        // 2. Progressive disclosure: splax_describe returns schema + minimal_example
        let desc = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "splax_describe",
                    "arguments": { "kind": "component", "name": "point_light" }
                }
            }),
        )
        .unwrap();
        assert_eq!(desc["result"]["isError"], false);
        assert!(desc["result"]["content"][0]["text"].as_str().unwrap().contains("minimal_example"));

        // 3. Sandboxed Luau PTC dry_run validates & rolls back with zero side effects
        let dry = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "splax_ptc_luau",
                    "arguments": {
                        "dry_run": true,
                        "script": "local id = ptc.spawn({ name = 'DryRunLantern', components = { point_light = { intensity = 3.0 } } })\nreturn { id = id }"
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(dry["result"]["isError"], false);
        let sg_after_dry = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": { "name": "splax_state_graph", "arguments": {} }
            }),
        )
        .unwrap();
        assert!(!sg_after_dry["result"]["content"][0]["text"].as_str().unwrap().contains("DryRunLantern"));

        // 4. Real Luau PTC commit mutates unified offline_state -> immediately visible in state_graph & scene_validate!
        let real = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "splax_ptc_luau",
                    "arguments": {
                        "script": "local id = ptc.spawn({ name = 'PtcCourtyardTorch', transform = { pos = {0, 2, 0}, rot_deg = {0,0,0}, scale = {1,1,1} }, components = { point_light = { intensity = 4.0, radius = 8.0 } } })\nptc.patch(id, { components = { point_light = { intensity = 7.5 } } })\nlocal rep = ptc.verify('integrity')\nreturn { id = id, integrity_ok = rep.passed }"
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(real["result"]["isError"], false);
        let sg_after_ptc = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": { "name": "splax_state_graph", "arguments": {} }
            }),
        )
        .unwrap();
        assert!(
            sg_after_ptc["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("PtcCourtyardTorch"),
            "Offline MCP state must be unified between splax_ptc_luau and splax_state_graph!"
        );

        let val_res = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0",
                "id": 16,
                "method": "tools/call",
                "params": { "name": "splax_scene_validate", "arguments": {} }
            }),
        )
        .unwrap();
        assert_eq!(val_res["result"]["isError"], false);
        assert!(val_res["result"]["content"][0]["text"].as_str().unwrap().contains("\"valid\": true"));
        assert!(ctx.monitor.stats().total_calls >= 6);
        assert!(ctx.monitor.stats().ptc_calls >= 2);
    }
}
