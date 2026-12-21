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
    VerificationConfig, VerifyCheckKind, build_scene_state_graph_with_vfs, verify_scene_with_vfs,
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

    fn effective_offline_scope(&self) -> (CapabilityScope, Option<String>) {
        let ws = self.workspace_root();
        if let Ok(Some(sess)) = HarnessSession::load_active(&ws) {
            if let Some(ref wf) = sess.workflow {
                if wf.template.strict_mode && !wf.completed {
                    let wf_sc = wf.effective_scope();
                    let combined = self.active_scope.intersect(wf_sc);
                    let hint = if !wf_sc.allows(ToolAccessMode::SceneWrite)
                        || !wf_sc.allows(ToolAccessMode::ScriptExec)
                    {
                        Some(wf.stage_gate_hint())
                    } else {
                        None
                    };
                    return (combined, hint);
                }
            }
        }
        (self.active_scope, None)
    }

    fn offline_policy(&self, dry_run: bool, force_unlock: bool) -> ExecutionPolicy {
        let ws = self.workspace_root();
        let locked: HashSet<u64> = HarnessSession::load_active(&ws)
            .ok()
            .flatten()
            .map(|s| s.spec.locked_entities.into_iter().collect())
            .unwrap_or_default();
        let (eff_scope, _) = self.effective_offline_scope();
        ExecutionPolicy {
            validation: ValidationMode::Strict,
            scope: eff_scope,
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
                    "uri": "splax://skill/lighting",
                    "name": "SplaX Film + Game Cinematic Lighting Workflow SOP",
                    "mimeType": "text/markdown"
                },
                {
                    "uri": "splax://skill/color-grading",
                    "name": "SplaX Film DI Color Grading, .cube LUT & Video Scopes SOP",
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
                "splax://skill/lighting" => {
                    let text = std::fs::read_to_string(
                        ws.join(".splax")
                            .join("skills")
                            .join("splax-lighting")
                            .join("SKILL.md"),
                    )
                    .unwrap_or_else(|_| {
                        "# SplaX Cinematic Lighting Skill\nFollow lighting_cinematic: Color Script -> Lookdev Baseline & 18% Grey/Chrome Balls -> Master Key/Fill/Rim (LightingOnly Clay) -> Practicals/Fog/Grading -> Lighting QC & Dailies -> Master Light Rig."
                            .into()
                    });
                    Ok(json!({
                        "contents": [{ "uri": uri, "mimeType": "text/markdown", "text": text }]
                    }))
                }
                "splax://skill/color-grading" => {
                    let text = std::fs::read_to_string(
                        ws.join(".splax")
                            .join("skills")
                            .join("splax-color-grading")
                            .join("SKILL.md"),
                    )
                    .unwrap_or_else(|_| {
                        "# SplaX Film DI Color Grading Skill\nFollow color_grading_di under GradingAuthor (geometry & 3D lights locked): Ref Still -> ACEScg Pipeline Base -> Primary Balance (4-Panel Scopes) -> Creative Look & .cube LUT -> Optional Optical Finishing (skippable) -> Scopes QC & Screening -> Show Look & 33^3 .cube Export."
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
            let is_wf_tool = name.starts_with("splax_workflow_");
            let call_res = if ctx.attach.is_none() && !is_wf_tool {
                let (eff_scope, wf_hint) = ctx.effective_offline_scope();
                let allowed = eff_scope.allows(access_mode)
                    || (eff_scope == CapabilityScope::LightingAuthor && name == "splax_ptc_luau");
                if !allowed {
                    let code = if ctx.active_scope.allows(access_mode) && wf_hint.is_some() {
                        "WORKFLOW_STAGE_GATE_BLOCKED"
                    } else {
                        "SCOPE_DENIED"
                    };
                    let msg = if let Some(h) = wf_hint {
                        format!("Tool '{name}' ({access_mode:?}) blocked by strict workflow stage gate. {h}")
                    } else {
                        format!("Tool '{name}' requires {access_mode:?}, denied by active scope {eff_scope:?}.")
                    };
                    let diag = AgentDiagnostic::new(
                        code,
                        name,
                        msg,
                        Vec::new(),
                        "Call `splax_workflow_status` to inspect required Design/Reference artifacts or Human approval, then advance via `splax_workflow_advance`.",
                    );
                    Err(CliErr::validation(diag.to_tagged_string()))
                } else {
                    dispatch_mcp_tool(ctx, name, &args)
                }
            } else {
                dispatch_mcp_tool(ctx, name, &args)
            };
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
                let vfs_ctx = crate::resolve_offline_project_context(
                    ctx.project.as_deref(),
                    ctx.scene.as_deref(),
                )
                .ok()
                .flatten();
                let st = ctx.ensure_offline_state()?;
                let sg = build_scene_state_graph_with_vfs(
                    &st.world,
                    &mut st.assets,
                    vfs_ctx.as_ref().map(|c| c.vfs.as_ref()),
                );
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

        // ── Extensible Workflow Engine (Unreal Canvas Paradigm) ────────────
        "splax_workflow_list" => {
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.harness_workflow",
                    json!({ "action": "list_templates", "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let templates = engine_pipeline::discover_workflow_templates(&ws);
                let active = HarnessSession::load_active(&ws).ok().flatten();
                Ok(json!({
                    "workspace_root": ws.display().to_string(),
                    "workflows_dir": engine_pipeline::workflows_dir(&ws).display().to_string(),
                    "templates": templates,
                    "active_run_id": active.as_ref().map(|s| s.spec.run_id.clone()),
                }))
            }
        }
        "splax_workflow_init" => {
            let template = args
                .get("template")
                .and_then(|v| v.as_str())
                .unwrap_or("modeling_strict");
            let goal = args
                .get("goal")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing required 'goal'"))?;
            let run_id = args.get("run_id").and_then(|v| v.as_str());
            let style = args
                .get("style")
                .and_then(|v| v.as_str())
                .unwrap_or("smooth_3dgs");
            let requirements: Vec<String> = args
                .get("requirements")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.harness_workflow",
                    json!({
                        "action": "init",
                        "template": template,
                        "goal": goal,
                        "run_id": run_id,
                        "style": style,
                        "requirements": requirements,
                        "_source": "mcp",
                    }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let tpl = engine_pipeline::find_workflow_template(&ws, template).ok_or_else(|| {
                    CliErr::validation(format!("Unknown workflow template '{template}'"))
                })?;
                let id = run_id.map(str::to_string).unwrap_or_else(|| {
                    let ts = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    format!("wf_{ts}")
                });
                let mut sess = HarnessSession::new_with_workflow(id, goal, tpl);
                sess.spec.style_preset = style.to_string();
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
                    "effective_scope": sess.effective_scope(ctx.active_scope),
                    "session": sess,
                }))
            }
        }
        "splax_workflow_status" => {
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.harness_workflow",
                    json!({ "action": "status", "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let sess = HarnessSession::load_active(&ws).map_err(CliErr::internal)?;
                let (eff, hint) = ctx.effective_offline_scope();
                Ok(json!({
                    "workspace_root": ws.display().to_string(),
                    "effective_scope": eff,
                    "workflow_gate_hint": hint,
                    "session": sess,
                }))
            }
        }
        "splax_workflow_attach_artifact" => {
            let node = args.get("node").and_then(|v| v.as_str());
            let kind_s = args
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("reference_image");
            let title = args
                .get("title")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing required 'title'"))?;
            let path = args.get("path").and_then(|v| v.as_str()).map(str::to_string);
            let text = args.get("text").and_then(|v| v.as_str()).map(str::to_string);
            let capture_viewport = args
                .get("capture_viewport")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.harness_workflow",
                    json!({
                        "action": "attach_artifact",
                        "node": node,
                        "kind": kind_s,
                        "title": title,
                        "path": path,
                        "text": text,
                        "capture_viewport": capture_viewport,
                        "actor": "mcp",
                        "_source": "mcp",
                    }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let mut sess = HarnessSession::load_active(&ws)
                    .map_err(CliErr::internal)?
                    .ok_or_else(|| CliErr::not_found("No active Harness workflow session"))?;
                let ak = engine_pipeline::ArtifactKind::parse_str(kind_s)
                    .ok_or_else(|| CliErr::validation(format!("Invalid artifact kind '{kind_s}'")))?;
                let wf = sess
                    .workflow
                    .as_mut()
                    .ok_or_else(|| CliErr::not_found("Active session has no WorkflowRun"))?;
                let art = wf
                    .attach_artifact(node, ak, title, path, text, "mcp")
                    .map_err(CliErr::validation)?;
                sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
                Ok(json!({ "ok": true, "artifact": art, "session": sess }))
            }
        }
        "splax_workflow_advance" => {
            let note = args.get("note").and_then(|v| v.as_str());
            let approve = args.get("approve").and_then(|v| v.as_bool()).unwrap_or(false);
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.harness_workflow",
                    json!({
                        "action": "advance",
                        "note": note,
                        "approve": approve,
                        "actor": "mcp",
                        "_source": "mcp",
                    }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let mut sess = HarnessSession::load_active(&ws)
                    .map_err(CliErr::internal)?
                    .ok_or_else(|| CliErr::not_found("No active Harness workflow session"))?;
                let cur_node = sess
                    .workflow
                    .as_ref()
                    .and_then(|w| w.current_node().cloned())
                    .ok_or_else(|| CliErr::not_found("Active session has no WorkflowRun node"))?;
                if approve {
                    if let Some(ref mut wf) = sess.workflow {
                        let _ = wf.approve_node(Some(&cur_node.id), true, "director", note);
                    }
                }
                let mut report = None;
                if cur_node.kind == engine_pipeline::WorkflowNodeKind::VerificationGate {
                    let checks = if cur_node.exit_gate.verify_checks.is_empty() {
                        VerifyCheckKind::DEFAULT_FAST.to_vec()
                    } else {
                        cur_node.exit_gate.verify_checks.clone()
                    };
                    let cfg = VerificationConfig {
                        checks,
                        ..Default::default()
                    };
                    let proj = engine_vfs::ProjectContext::discover(ctx.project.as_deref()).ok();
                    let vfs_ref = proj.as_ref().map(|p| p.vfs.as_ref());
                    let st = ctx.ensure_offline_state()?;
                    let rep = verify_scene_with_vfs(&st.world, &mut st.assets, vfs_ref, &cfg);
                    let _ = sess.record_verification_and_guard(
                        format!("wf_verify_{}", sess.history.len() + 1),
                        rep.clone(),
                        None,
                        note.unwrap_or("MCP workflow verify gate"),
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
                        actor: "mcp",
                        note,
                        ..Default::default()
                    },
                );
                sess.save_to_workspace(&ws, true).map_err(CliErr::internal)?;
                Ok(json!({
                    "ok": matches!(outcome, engine_pipeline::WorkflowTransitionOutcome::Advanced { .. }),
                    "transition": outcome,
                    "verification_report": report,
                    "effective_scope": sess.effective_scope(ctx.active_scope),
                    "session": sess,
                }))
            }
        }

        // ── Film + Game Cinematic Lighting & AOV Tools ────────────────────
        "splax_lighting_lookdev_rig" => {
            let action = args
                .get("action")
                .and_then(|v| v.as_str())
                .unwrap_or("status");
            let target_entity = args.get("target_entity").and_then(|v| v.as_str());
            let radius = args.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.32) as f32;
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.lighting_lookdev_rig",
                    json!({
                        "action": action,
                        "target_entity": target_entity,
                        "radius": radius,
                        "_source": "mcp",
                    }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let policy = ctx.offline_policy(false, false);
                let mut bus = std::mem::take(&mut ctx.offline_bus);
                let res = (|| {
                    let st = ctx.ensure_offline_state()?;
                    match action {
                        "status" => Ok(json!({
                            "ok": true,
                            "lookdev_probes_present": engine_runtime::lighting_harness::count_lookdev_probes(&st.world),
                        })),
                        "spawn" => {
                            let (fwd, right, _) = st.camera.basis();
                            let center = st.camera.eye_position() + fwd * (st.camera.distance * 0.52).clamp(2.2, 6.0);
                            let (g_bp, c_bp) = engine_runtime::lighting_harness::build_lookdev_probe_blueprints(
                                center,
                                right,
                                radius,
                            );
                            let (r1, _) = bus
                                .execute_with_policy(st, CommandSource::Agent, EngineCommand::SpawnEntity { blueprint: g_bp }, None, &policy)
                                .map_err(CliErr::validation)?;
                            let (r2, _) = bus
                                .execute_with_policy(st, CommandSource::Agent, EngineCommand::SpawnEntity { blueprint: c_bp }, None, &policy)
                                .map_err(CliErr::validation)?;
                            Ok(json!({
                                "ok": true,
                                "action": "spawn",
                                "grey_entity_id": r1.affected_entity.map(|e| e.0),
                                "chrome_entity_id": r2.affected_entity.map(|e| e.0),
                            }))
                        }
                        "remove" => {
                            let ids: Vec<EntityId> = st
                                .world
                                .entity_ids()
                                .iter()
                                .copied()
                                .filter(|&id| engine_command::is_lookdev_probe_in_world(&st.world, id))
                                .collect();
                            let mut removed = Vec::new();
                            for id in ids {
                                let _ = bus
                                    .execute_with_policy(st, CommandSource::Agent, EngineCommand::DeleteEntity { id }, None, &policy)
                                    .map_err(CliErr::validation)?;
                                removed.push(id.0);
                            }
                            Ok(json!({ "ok": true, "action": "remove", "removed_count": removed.len(), "removed_ids": removed }))
                        }
                        other => Err(CliErr::validation(format!("Invalid lookdev action '{other}'"))),
                    }
                })();
                ctx.offline_bus = bus;
                res
            }
        }
        "splax_lighting_audit" => {
            if let Some(ref rpc) = live {
                let mut payload = if args.is_object() { args.clone() } else { json!({}) };
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("_source".into(), json!("mcp"));
                }
                rpc.call("engine.lighting_audit", payload).map_err(CliErr::from_rpc)
            } else {
                let st = ctx.ensure_offline_state()?;
                let audit = engine_runtime::lighting_harness::audit_ecs_light_rig(&st.world);
                let max_lights = args.get("max_enabled_lights").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
                let max_shadows = args.get("max_shadow_casters").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
                let req_rm = args.get("require_lookdev_removed").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut hard_errors = Vec::new();
                if audit.enabled_lights > max_lights {
                    hard_errors.push(format!("Light budget exceeded: {} > {max_lights}", audit.enabled_lights));
                }
                if audit.shadow_casters > max_shadows {
                    hard_errors.push(format!("Shadow-caster budget exceeded: {} > {max_shadows}", audit.shadow_casters));
                }
                if req_rm && audit.lookdev_probes_present > 0 {
                    hard_errors.push(format!("{} Lookdev probe(s) still present", audit.lookdev_probes_present));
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
        }
        "splax_lighting_rig_preset" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("list");
            if let Some(ref rpc) = live {
                let mut payload = if args.is_object() { args.clone() } else { json!({}) };
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("_source".into(), json!("mcp"));
                }
                rpc.call("engine.lighting_rig_preset", payload).map_err(CliErr::from_rpc)
            } else {
                match action {
                    "list" => Ok(json!({
                        "ok": true,
                        "rigs": engine_pipeline::list_light_rigs(&ws),
                    })),
                    "save" => {
                        let st = ctx.ensure_offline_state()?;
                        let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("master_light_rig");
                        let name = args.get("name").and_then(|v| v.as_str()).unwrap_or(id);
                        let desc = args.get("description").and_then(|v| v.as_str()).unwrap_or("");
                        let tags: Vec<String> = args
                            .get("tags")
                            .and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                            .unwrap_or_default();
                        let rig = engine_pipeline::extract_light_rig_from_world(&st.world, &st.settings, id, name, desc, tags);
                        let path = engine_pipeline::save_light_rig(&ws, &rig).map_err(CliErr::internal)?;
                        Ok(json!({ "ok": true, "path": path.display().to_string(), "lights_saved": rig.lights.len(), "rig": rig }))
                    }
                    "apply" => {
                        let id = args.get("id").and_then(|v| v.as_str()).ok_or_else(|| CliErr::validation("Missing 'id'"))?;
                        let rig = engine_pipeline::load_light_rig(&ws, id).map_err(CliErr::not_found)?;
                        let policy = ctx.offline_policy(false, false);
                        let mut bus = std::mem::take(&mut ctx.offline_bus);
                        let res = (|| {
                            let st = ctx.ensure_offline_state()?;
                            let cmds = engine_pipeline::build_apply_light_rig_commands(&st.world, &rig);
                            let (rec, _) = bus
                                .execute_batch_with_policy(st, CommandSource::Agent, format!("Apply Light Rig '{}'", rig.name), cmds, &policy)
                                .map_err(CliErr::validation)?;
                            Ok(json!({ "ok": true, "applied_id": rig.id, "lights_applied": rig.lights.len(), "receipt": rec }))
                        })();
                        ctx.offline_bus = bus;
                        res
                    }
                    other => Err(CliErr::validation(format!("Invalid lighting rig action '{other}'"))),
                }
            }
        }
        "splax_render_debug_sheet" => {
            let preset_name = args.get("preset").and_then(|v| v.as_str()).unwrap_or("lighting");
            let out_str = args
                .get("out")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing required 'out' PNG path"))?;
            let tile_w = args.get("tile_w").and_then(|v| v.as_u64()).unwrap_or(320) as u32;
            let tile_h = args.get("tile_h").and_then(|v| v.as_u64()).unwrap_or(180) as u32;
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.render_debug_sheet",
                    json!({
                        "preset": preset_name,
                        "out": out_str,
                        "tile_w": tile_w,
                        "tile_h": tile_h,
                        "_source": "mcp",
                    }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let preset = engine_render::observability::DebugSheetPreset::from_name(preset_name)
                    .ok_or_else(|| CliErr::validation(format!("Invalid preset '{preset_name}'")))?;
                let st = ctx.ensure_offline_state()?;
                let (gpu, mut renderer, pool, splats, eff_settings) =
                    crate::agent_cmds::build_offline_gpu_bundle(st, tile_w, tile_h)?;
                let out_path = PathBuf::from(out_str);
                let (sw, sh, tiles) = engine_render::observability::render_debug_contact_sheet(
                    &gpu.device,
                    &gpu.queue,
                    &mut renderer,
                    &pool,
                    &splats,
                    &st.camera,
                    &eff_settings,
                    preset,
                    tile_w,
                    tile_h,
                    0.0,
                    &out_path,
                )
                .map_err(CliErr::internal)?;
                Ok(json!({ "ok": true, "preset": preset_name, "output": out_path.display().to_string(), "width": sw, "height": sh, "tiles": tiles }))
            }
        }
        "splax_color_scopes" => {
            let out_str = args
                .get("out")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CliErr::validation("Missing required 'out' PNG path"))?;
            let width = args.get("width").and_then(|v| v.as_u64()).unwrap_or(640) as u32;
            let height = args.get("height").and_then(|v| v.as_u64()).unwrap_or(360) as u32;
            if let Some(ref rpc) = live {
                rpc.call(
                    "engine.color_scopes",
                    json!({ "out": out_str, "width": width, "height": height, "_source": "mcp" }),
                )
                .map_err(CliErr::from_rpc)
            } else {
                let st = ctx.ensure_offline_state()?;
                let (gpu, mut renderer, pool, splats, mut eff_settings) =
                    crate::agent_cmds::build_offline_gpu_bundle(st, width, height)?;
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
                    &st.camera,
                    &eff_settings,
                    0.0,
                    1,
                );
                let out_path = PathBuf::from(out_str);
                let (sw, sh, telemetry) =
                    engine_render::observability::render_color_scopes_sheet(fw, fh, &rgba, &out_path)
                        .map_err(CliErr::internal)?;
                Ok(json!({ "ok": true, "path": out_path.display().to_string(), "width": sw, "height": sh, "telemetry": telemetry }))
            }
        }
        "splax_color_grading_audit" => {
            if let Some(ref rpc) = live {
                let mut payload = if args.is_object() { args.clone() } else { json!({}) };
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("_source".into(), json!("mcp"));
                }
                rpc.call("engine.color_grading_audit", payload).map_err(CliErr::from_rpc)
            } else {
                let width = args.get("width").and_then(|v| v.as_u64()).unwrap_or(480) as u32;
                let height = args.get("height").and_then(|v| v.as_u64()).unwrap_or(270) as u32;
                let cfg: engine_render::observability::ColorGradingQcConfig = if args.is_object() {
                    serde_json::from_value(args.clone()).unwrap_or_default()
                } else {
                    Default::default()
                };
                let st = ctx.ensure_offline_state()?;
                let (gpu, mut renderer, pool, splats, mut eff_settings) =
                    crate::agent_cmds::build_offline_gpu_bundle(st, width, height)?;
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
                    &st.camera,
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
        }
        "splax_color_lut" => {
            if let Some(ref rpc) = live {
                let mut payload = if args.is_object() { args.clone() } else { json!({}) };
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("_source".into(), json!("mcp"));
                }
                rpc.call("engine.color_lut", payload).map_err(CliErr::from_rpc)
            } else {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("inspect");
                let path_opt = args.get("path").and_then(|v| v.as_str());
                match action {
                    "inspect" => {
                        let p = path_opt.ok_or_else(|| CliErr::validation("Missing 'path'"))?;
                        let lut = engine_runtime::grading_harness::load_cube_lut_from_uri(Some(&ws), None, p)
                            .map_err(CliErr::validation)?;
                        Ok(json!({ "ok": true, "path": p, "title": lut.title, "size": lut.size, "entries": lut.data.len() }))
                    }
                    "export" => {
                        let p = path_opt.ok_or_else(|| CliErr::validation("Missing 'path'"))?;
                        let title = args.get("title").and_then(|v| v.as_str()).unwrap_or("SplaX_DI_Grade_33");
                        let st = ctx.ensure_offline_state()?;
                        let text = engine_render::cube_lut::export_cube_lut_33(title, &st.settings.color, None);
                        std::fs::write(p, text).map_err(|e| CliErr::internal(e.to_string()))?;
                        Ok(json!({ "ok": true, "action": "export", "path": p, "size": 33, "title": title }))
                    }
                    "import" => {
                        let p = path_opt.ok_or_else(|| CliErr::validation("Missing 'path'"))?;
                        let lut = engine_runtime::grading_harness::load_cube_lut_from_uri(Some(&ws), None, p)
                            .map_err(CliErr::validation)?;
                        let intensity = args.get("intensity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                        let domain = args
                            .get("domain")
                            .and_then(|v| v.as_str())
                            .and_then(engine_render_config::render_settings::CustomLutDomain::parse_str)
                            .unwrap_or(engine_render_config::render_settings::CustomLutDomain::SrgbDisplay);
                        let policy = ctx.offline_policy(false, false);
                        let mut bus = std::mem::take(&mut ctx.offline_bus);
                        let res = (|| {
                            let st = ctx.ensure_offline_state()?;
                            let mut color = st.settings.color.clone();
                            color.custom_lut_uri = p.to_string();
                            color.custom_lut_intensity = intensity.clamp(0.0, 1.0);
                            color.custom_lut_domain = domain;
                            let _ = bus
                                .execute_with_policy(
                                    st,
                                    CommandSource::Agent,
                                    EngineCommand::SetRenderSettings {
                                        patch: engine_command::command::RenderSettingsPatch {
                                            color: Some(color),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                    &policy,
                                )
                                .map_err(CliErr::validation)?;
                            Ok(json!({ "ok": true, "action": "import", "path": p, "title": lut.title, "size": lut.size }))
                        })();
                        ctx.offline_bus = bus;
                        res
                    }
                    "clear" => {
                        let policy = ctx.offline_policy(false, false);
                        let mut bus = std::mem::take(&mut ctx.offline_bus);
                        let res = (|| {
                            let st = ctx.ensure_offline_state()?;
                            let mut color = st.settings.color.clone();
                            color.custom_lut_uri.clear();
                            let _ = bus
                                .execute_with_policy(
                                    st,
                                    CommandSource::Agent,
                                    EngineCommand::SetRenderSettings {
                                        patch: engine_command::command::RenderSettingsPatch {
                                            color: Some(color),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                    &policy,
                                )
                                .map_err(CliErr::validation)?;
                            Ok(json!({ "ok": true, "action": "clear" }))
                        })();
                        ctx.offline_bus = bus;
                        res
                    }
                    other => Err(CliErr::validation(format!("Invalid color_lut action '{other}'"))),
                }
            }
        }
        "splax_color_look_preset" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("list");
            if let Some(ref rpc) = live {
                let mut payload = if args.is_object() { args.clone() } else { json!({}) };
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("_source".into(), json!("mcp"));
                }
                rpc.call("engine.color_look_preset", payload).map_err(CliErr::from_rpc)
            } else {
                match action {
                    "list" => Ok(json!({ "ok": true, "looks": engine_pipeline::list_color_looks(&ws) })),
                    "save" => {
                        let st = ctx.ensure_offline_state()?;
                        let id = args.get("id").and_then(|v| v.as_str()).unwrap_or("show_look");
                        let name = args.get("name").and_then(|v| v.as_str()).unwrap_or(id);
                        let desc = args.get("description").and_then(|v| v.as_str()).unwrap_or("");
                        let inc_opt = args.get("include_optical_finishing").and_then(|v| v.as_bool()).unwrap_or(true);
                        let tags: Vec<String> = args
                            .get("tags")
                            .and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                            .unwrap_or_default();
                        let look = engine_pipeline::extract_color_look_from_settings(
                            &st.settings,
                            id,
                            name,
                            desc,
                            inc_opt,
                            None,
                            tags,
                        );
                        let path = engine_pipeline::save_color_look(&ws, &look).map_err(CliErr::internal)?;
                        Ok(json!({ "ok": true, "path": path.display().to_string(), "look": look }))
                    }
                    "apply" => {
                        let id = args.get("id").and_then(|v| v.as_str()).ok_or_else(|| CliErr::validation("Missing 'id'"))?;
                        let look = engine_pipeline::load_color_look(&ws, id).map_err(CliErr::not_found)?;
                        let policy = ctx.offline_policy(false, false);
                        let mut bus = std::mem::take(&mut ctx.offline_bus);
                        let res = (|| {
                            let st = ctx.ensure_offline_state()?;
                            let cmd = engine_pipeline::build_apply_color_look_command(&look);
                            let (rec, _) = bus
                                .execute_with_policy(st, CommandSource::Agent, cmd, None, &policy)
                                .map_err(CliErr::validation)?;
                            Ok(json!({ "ok": true, "applied_id": look.id, "applied_name": look.name, "receipt": rec }))
                        })();
                        ctx.offline_bus = bus;
                        res
                    }
                    other => Err(CliErr::validation(format!("Invalid color_look_preset action '{other}'"))),
                }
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
        assert_eq!(list.len(), 33, "expected 33 SSOT SplaX Harness MCP tools");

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

    #[test]
    fn mcp_strict_modeling_workflow_gates_and_auto_rework_loop() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_mcp_workflow_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mut ctx = McpServerContext::new(
            None,
            None,
            None,
            Some("modeling_showcase".into()),
            Some(tmp.clone()),
            None,
        );

        // 1. Start `modeling_strict` workflow (Design -> Reference -> Modeling -> Verify -> Finalize)
        let init = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0", "id": 100, "method": "tools/call",
                "params": {
                    "name": "splax_workflow_init",
                    "arguments": {
                        "template": "modeling_strict",
                        "goal": "Courtyard lantern showcase",
                        "requirements": ["All props grounded with zero floating errors"]
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(init["result"]["isError"], false);

        // 2. Attempting to mutate scene while at `design` MUST be blocked by strict workflow stage gate!
        let blocked = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0", "id": 101, "method": "tools/call",
                "params": {
                    "name": "splax_ptc_luau",
                    "arguments": { "script": "return ptc.spawn({ name = 'PrematureProp' })" }
                }
            }),
        )
        .unwrap();
        assert_eq!(blocked["result"]["isError"], true);
        assert!(
            blocked["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("WORKFLOW_STAGE_GATE_BLOCKED")
        );

        // 3. Advance `design` -> `reference`, attach ReferenceImage, approve -> unlocks `modeling`!
        let adv1 = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0", "id": 102, "method": "tools/call",
                "params": { "name": "splax_workflow_advance", "arguments": {} }
            }),
        )
        .unwrap();
        assert!(adv1["result"]["content"][0]["text"].as_str().unwrap().contains("\"to_node\": \"reference\""));

        let att = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0", "id": 103, "method": "tools/call",
                "params": {
                    "name": "splax_workflow_attach_artifact",
                    "arguments": {
                        "node": "reference",
                        "kind": "reference_image",
                        "title": "Lantern Concept",
                        "path": "refs/lantern.png"
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(att["result"]["isError"], false);

        let adv2 = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0", "id": 104, "method": "tools/call",
                "params": { "name": "splax_workflow_advance", "arguments": { "approve": true } }
            }),
        )
        .unwrap();
        assert!(adv2["result"]["content"][0]["text"].as_str().unwrap().contains("\"to_node\": \"modeling\""));

        // 4. Now in `modeling`! Intentionally spawn a broken zero-scale or floating entity via PTC
        let ptc_bad = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0", "id": 105, "method": "tools/call",
                "params": {
                    "name": "splax_ptc_luau",
                    "arguments": {
                        "script": "local id = ptc.spawn({ name = 'FloatingOrb', transform = { pos = { 0, 8.0, 0 }, rot_deg = {0,0,0}, scale = {1,1,1} }, components = { sdf = { shape = { Sphere = { radius = 0.5 } } } } })\nreturn { id = id }"
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(ptc_bad["result"]["isError"], false);

        // Submit `modeling` -> `verify`
        let adv3 = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0", "id": 106, "method": "tools/call",
                "params": { "name": "splax_workflow_advance", "arguments": {} }
            }),
        )
        .unwrap();
        assert!(adv3["result"]["content"][0]["text"].as_str().unwrap().contains("\"to_node\": \"verify\""));

        // 5. Run VerificationGate -> FloatingOrb triggers Support error -> AUTO-REWORK back to `modeling`!
        let verify_fail = handle_mcp_request(
            &mut ctx,
            &json!({
                "jsonrpc": "2.0", "id": 107, "method": "tools/call",
                "params": { "name": "splax_workflow_advance", "arguments": {} }
            }),
        )
        .unwrap();
        let vf_text = verify_fail["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            vf_text.contains("rework_triggered"),
            "Expected auto rework_triggered on floating entity, got: {vf_text}"
        );
        assert!(vf_text.contains("\"to_node\": \"modeling\""));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
