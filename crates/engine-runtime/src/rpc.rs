//! Modular JSON-RPC 2.0 & OpenRPC 1.3.2 Extension Dispatcher for `EngineHost`.
//! Keeps `host.rs` modular while providing full Live RPC parity for:
//! - OpenRPC 1.3.2 discovery (`rpc.openrpc`, enriched `rpc.discover`)
//! - Live Input injection (`engine.input`)
//! - Live UI inspection & interaction (`engine.ui_inspect`, `engine.ui_click`, `engine.ui_set_text`)
//! - Live Scripting (`engine.script_check`, `engine.script_reload`, `engine.script_logs`, `engine.script_run`)
//! - Live Prefabs (`engine.prefab_create`, `engine.prefab_instantiate`)
//! - Live Scenes, Camera, Style & RenderGraph observability (`engine.scene_*`, `engine.camera_set`, `engine.style_set`, `engine.render_stats`).

use crate::host::EngineHost;
use crate::ui_bridge::{find_clickable_ui_node, inspect_world_ui, set_world_ui_text};
use engine_command::command::{CommandSource, EngineCommand};
use engine_ecs::components::EntityId;
use engine_ecs::world::EntityBlueprint;
use engine_scene::scene_doc::SceneDoc;
use std::path::PathBuf;

/// Build a canonical OpenRPC 1.3.2 discovery document aligned 1-to-1 with all CodeClaw JSON-RPC 2.0 methods.
pub fn openrpc_document() -> serde_json::Value {
    let method_specs = [
        ("rpc.discover", "Legacy + OpenRPC 1.3 method discovery", "object"),
        ("rpc.openrpc", "Pure OpenRPC 1.3.2 specification document", "object"),
        ("engine.exec", "Execute a single typed EngineCommand (undoable)", "object"),
        ("engine.batch", "Execute an atomic batch of EngineCommands with rollback", "object"),
        ("engine.query", "Execute a read-only EngineQuery", "object"),
        ("engine.render_shot", "Render single PNG frame with optional pass & scale", "object"),
        ("engine.render_turn", "Render turntable contact sheet PNG", "object"),
        ("engine.render_passes", "Render diagnostic G-Buffer & lighting pass PNGs", "object"),
        ("engine.render_stats", "Inspect RenderGraph, TransientPool & BindCache metrics", "object"),
        ("engine.physics_stats", "Inspect live MPM physics solver particle/grid telemetry", "object"),
        ("engine.terrain_export_heightmap", "Export terrain heightmap PNG from a live TerrainComp", "object"),
        ("engine.chem_export_heatmap", "Export elemental chemistry field heatmap PNG", "object"),
        ("engine.asset_export", "Export entity/world to PLY/SPLAT/SPZ/GLB/OBJ/VOX", "object"),
        ("engine.asset_import", "Import 3D asset (PLY/SPLAT/SPZ/GLB/OBJ/VOX) into scene", "object"),
        ("engine.paint_stroke", "Apply non-destructive 3D splat paint brush stroke", "object"),
        ("engine.paint_decal", "Project a 3D decal stamp onto splats", "object"),
        ("engine.paint_clear", "Clear non-destructive paint layer on an entity", "object"),
        ("engine.sprite_extrude", "Extrude 2D pixel sprite into 3D splats or destructible voxels", "object"),
        ("engine.nav_bake", "Bake 2.5D layered navigation grid from scene colliders", "object"),
        ("engine.nav_find_path", "Query A* navigation path on baked NavGridComp", "object"),
        ("engine.nav_set_goal", "Assign navigation goal to a NavAgentComp", "object"),
        ("engine.char_move", "Drive Kinematic Character Controller movement/jump", "object"),
        ("engine.char_state", "Inspect Kinematic Character Controller grounded/velocity state", "object"),
        ("engine.trigger_inspect", "Inspect spatial TriggerVolumeComp overlaps and callbacks", "object"),
        ("engine.audio_inspect", "Inspect AudioServer/Wwise telemetry snapshot", "object"),
        ("engine.audio_post_event", "Post Wwise/Native audio event", "object"),
        ("engine.audio_stop_all", "Stop all active audio voices", "object"),
        ("engine.audio_set_rtpc", "Set global or per-entity RTPC parameter", "object"),
        ("engine.audio_set_switch", "Set per-entity Wwise switch", "object"),
        ("engine.audio_set_state", "Set global Wwise state", "object"),
        ("engine.audio_bus_set", "Modify AudioServer mixer bus volume/mute/solo/bypass", "object"),
        ("engine.audio_bounce_wav", "Bounce deterministic offline stereo WAV + optional waveform PNG", "object"),
        ("engine.input", "Inject live keyboard/mouse/action inputs into Play mode", "object"),
        ("engine.ui_inspect", "Inspect retained pixel UI canvases and widget trees", "object"),
        ("engine.ui_click", "Programmatically click a named UI Button node", "object"),
        ("engine.ui_set_text", "Update text of a named UI node", "object"),
        ("engine.script_check", "Syntax-check Luau script file, inline source, or all project scripts", "object"),
        ("engine.script_reload", "Force hot-reload of one or all Luau modules", "object"),
        ("engine.script_logs", "Fetch recent Luau console logs", "object"),
        ("engine.script_run", "Invoke a Luau module function or evaluate a sandboxed inline snippet", "object"),
        ("engine.prefab_create", "Save an entity as a reusable .prefab.ron / .prefab.json", "object"),
        ("engine.prefab_instantiate", "Instantiate a prefab into the active world", "object"),
        ("engine.scene_new", "Reset active scene to a clean empty world", "object"),
        ("engine.scene_load", "Load a SceneDoc from disk or res:// VFS", "object"),
        ("engine.scene_save", "Save active scene to .ron or .json (Schema v1)", "object"),
        ("engine.camera_set", "Update OrbitCamera fields via CameraPatch", "object"),
        ("engine.style_set", "Patch RenderSettings fields via RenderSettingsPatch", "object"),
    ];

    let methods: Vec<serde_json::Value> = method_specs
        .iter()
        .map(|&(name, summary, result_type)| {
            serde_json::json!({
                "name": name,
                "summary": summary,
                "params": [
                    {
                        "name": "params",
                        "required": false,
                        "schema": { "type": "object" }
                    }
                ],
                "result": {
                    "name": "result",
                    "schema": { "type": result_type }
                }
            })
        })
        .collect();

    serde_json::json!({
        "openrpc": "1.3.2",
        "info": {
            "title": "CodeClaw Engine JSON-RPC API",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Closed-source CodeClaw Engine live & offline JSON-RPC 2.0 / OpenRPC 1.3.2 interface"
        },
        "methods": methods,
    })
}

/// Additional Phase 3 RPC method names advertised in `rpc.discover`.
pub const PHASE3_RPC_METHODS: &[&str] = &[
    "rpc.openrpc",
    "engine.render_stats",
    "engine.input",
    "engine.ui_inspect",
    "engine.ui_click",
    "engine.ui_set_text",
    "engine.script_check",
    "engine.script_reload",
    "engine.script_logs",
    "engine.script_run",
    "engine.prefab_create",
    "engine.prefab_instantiate",
    "engine.scene_new",
    "engine.scene_load",
    "engine.scene_save",
    "engine.camera_set",
    "engine.style_set",
];

impl EngineHost {
    /// Dispatch Phase 3 extension RPCs cleanly outside `host.rs`.
    /// Returns `Some(result)` if handled, or `None` to fall through to unknown method error.
    pub(crate) fn handle_rpc_extension(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        method: &str,
        params: serde_json::Value,
    ) -> Option<Result<serde_json::Value, (i32, String)>> {
        let res = match method {
            "rpc.openrpc" => Ok(openrpc_document()),

            "engine.render_stats" => {
                let gs = self.renderer.last_graph_stats();
                let ps = self.renderer.last_pool_stats();
                Ok(serde_json::json!({
                    "virtual_size": self.renderer.virtual_size(),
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
                    "evicted_this_frame": ps.evicted_this_frame,
                    "fps_smooth": self.fps_smooth,
                    "frame_ms": self.frame_ms,
                }))
            }

            "engine.input" => {
                #[derive(serde::Deserialize)]
                struct InputReq {
                    op: String,
                    #[serde(default)]
                    key: Option<String>,
                    #[serde(default)]
                    action: Option<String>,
                    #[serde(default)]
                    x: Option<f32>,
                    #[serde(default)]
                    y: Option<f32>,
                    #[serde(default)]
                    button: Option<String>,
                    #[serde(default)]
                    frames: Option<u32>,
                }
                match serde_json::from_value::<InputReq>(params) {
                    Err(e) => Err((-32602, format!("Invalid engine.input params: {e}"))),
                    Ok(req) => {
                        let resolved_key = req
                            .key
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .or_else(|| {
                                req.action.as_deref().and_then(|act| {
                                    self.project
                                        .manifest
                                        .input_actions
                                        .keys_for(act)
                                        .first()
                                        .cloned()
                                })
                            });
                        let require_key = || -> Result<String, (i32, String)> {
                            resolved_key.clone().ok_or_else(|| {
                                if let Some(ref act) = req.action {
                                    (
                                        -32602,
                                        format!("Unknown or unmapped input action '{act}'"),
                                    )
                                } else {
                                    (
                                        -32602,
                                        "Missing non-empty `key` or mapped `action` for engine.input"
                                            .to_string(),
                                    )
                                }
                            })
                        };
                        match req.op.to_ascii_lowercase().as_str() {
                            "key_down" | "down" => match require_key() {
                                Ok(k) => {
                                    self.input.press_key(&k);
                                    Ok(serde_json::json!({ "op": "key_down", "key": k }))
                                }
                                Err(e) => Err(e),
                            },
                            "key_up" | "up" => match require_key() {
                                Ok(k) => {
                                    self.input.release_key(&k);
                                    Ok(serde_json::json!({ "op": "key_up", "key": k }))
                                }
                                Err(e) => Err(e),
                            },
                            "tap" | "action" => match require_key() {
                                Ok(k) => {
                                    self.input.press_key(&k);
                                    let step_n = req.frames.unwrap_or(1).clamp(1, 60);
                                    let _ = self.execute_command(
                                        device,
                                        queue,
                                        CommandSource::Rpc,
                                        EngineCommand::StepSim {
                                            frames: step_n,
                                            dt: Some(1.0 / 60.0),
                                        },
                                        None,
                                    );
                                    self.flush_pending_gpu_state(device, queue);
                                    self.input.release_key(&k);
                                    Ok(serde_json::json!({ "op": "tap", "key": k, "frames": step_n }))
                                }
                                Err(e) => Err(e),
                            },
                            "mouse_move" => {
                                let x = req.x.unwrap_or(0.0);
                                let y = req.y.unwrap_or(0.0);
                                self.input.set_mouse_pos(x, y);
                                Ok(serde_json::json!({ "op": "mouse_move", "x": x, "y": y }))
                            }
                            "click" => {
                                if let (Some(x), Some(y)) = (req.x, req.y) {
                                    self.input.set_mouse_pos(x, y);
                                }
                                let btn_idx = match req
                                    .button
                                    .as_deref()
                                    .unwrap_or("left")
                                    .to_ascii_lowercase()
                                    .as_str()
                                {
                                    "right" => 1,
                                    "middle" => 2,
                                    _ => 0,
                                };
                                self.input.set_mouse_button(btn_idx, true);
                                let step_n = req.frames.unwrap_or(1).clamp(1, 30);
                                let _ = self.execute_command(
                                    device,
                                    queue,
                                    CommandSource::Rpc,
                                    EngineCommand::StepSim {
                                        frames: step_n,
                                        dt: Some(1.0 / 60.0),
                                    },
                                    None,
                                );
                                self.flush_pending_gpu_state(device, queue);
                                self.input.set_mouse_button(btn_idx, false);
                                Ok(serde_json::json!({
                                    "op": "click",
                                    "mouse_pos": self.input.mouse_pos,
                                    "button": btn_idx,
                                }))
                            }
                            other => Err((-32602, format!("Unknown engine.input op '{other}'"))),
                        }
                    }
                }
            }

            "engine.ui_inspect" => {
                let ent = params.get("entity").and_then(|v| v.as_u64()).map(EntityId);
                Ok(inspect_world_ui(self.active_world(), ent))
            }

            "engine.ui_click" => {
                let node_id = params
                    .get("node_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                match find_clickable_ui_node(self.active_world(), &node_id) {
                    Err(e) => Err((-32000, e)),
                    Ok(ev) => {
                        if !self.pending_clicked_ui_nodes.contains(&ev.node_id) {
                            self.pending_clicked_ui_nodes.push(ev.node_id.clone());
                        }
                        if let Some(ref topic) = ev.event_name {
                            if let Some(mut pw) = self.play_world.take() {
                                let mut bus_out = engine_script::ScriptStepOutput::default();
                                let payload = serde_json::json!({
                                    "canvas_entity": ev.canvas_entity,
                                    "node_id": ev.node_id,
                                });
                                self.scripts.dispatch_bus_event(
                                    &mut pw,
                                    topic,
                                    &payload,
                                    0.0,
                                    self.clock.sim_time,
                                    &self.input.pressed,
                                    &self.input.just_pressed,
                                    &mut bus_out,
                                    0,
                                );
                                self.play_world = Some(pw);
                                self.apply_play_world_script_output(device, queue, &bus_out);
                            }
                        }
                        Ok(serde_json::json!({
                            "clicked": ev.node_id,
                            "canvas_entity": ev.canvas_entity,
                            "event_name": ev.event_name,
                        }))
                    }
                }
            }

            "engine.ui_set_text" => {
                let node_id = params
                    .get("node_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let text = params.get("text").and_then(|v| v.as_str()).unwrap_or("");
                let w = if let Some(ref mut pw) = self.play_world {
                    pw
                } else {
                    &mut self.state.world
                };
                match set_world_ui_text(w, node_id, text) {
                    Ok(cid) => Ok(serde_json::json!({
                        "canvas_entity": cid.0,
                        "node_id": node_id,
                        "text": text,
                    })),
                    Err(e) => Err((-32000, e)),
                }
            }

            "engine.script_check" => {
                let path_opt = params.get("path").and_then(|v| v.as_str());
                let src_opt = params.get("source").and_then(|v| v.as_str());
                if src_opt.is_none() && path_opt.is_none() {
                    let mut checked = Vec::new();
                    let mut errors = Vec::new();
                    for rel in self
                        .project
                        .vfs
                        .list_res_dir(&self.project.manifest.paths.scripts)
                    {
                        if rel.ends_with(".luau") || rel.ends_with(".lua") {
                            match self.project.vfs.read_res_string(&rel) {
                                Ok(src) => match self.scripts.check_syntax(&src, &rel) {
                                    Ok(()) => checked.push(rel),
                                    Err(e) => errors.push(serde_json::json!({ "file": rel, "error": e })),
                                },
                                Err(e) => errors.push(serde_json::json!({ "file": rel, "error": e })),
                            }
                        }
                    }
                    if !errors.is_empty() {
                        Err((
                            -32000,
                            format!(
                                "Luau syntax check failed: {}",
                                serde_json::to_string(&errors).unwrap_or_default()
                            ),
                        ))
                    } else {
                        Ok(serde_json::json!({
                            "ok": true,
                            "checked_count": checked.len(),
                            "files": checked,
                        }))
                    }
                } else {
                    let (label, src) = if let Some(s) = src_opt {
                        (path_opt.unwrap_or("inline.luau").to_string(), s.to_string())
                    } else {
                        let p = path_opt.unwrap();
                        let text = if p.starts_with("res://") {
                            self.project.vfs.read_res_string(p)
                        } else {
                            std::fs::read_to_string(p)
                                .map_err(|e| format!("Failed to read '{p}': {e}"))
                        };
                        match text {
                            Ok(t) => (p.to_string(), t),
                            Err(e) => return Some(Err((-32000, e))),
                        }
                    };
                    match self.scripts.check_syntax(&src, &label) {
                        Ok(()) => Ok(serde_json::json!({ "ok": true, "script": label })),
                        Err(e) => Err((-32000, e)),
                    }
                }
            }

            "engine.script_reload" => {
                let module = params
                    .get("module")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty());
                match self.handle_script_reload(module) {
                    Ok(msg) => Ok(serde_json::json!({ "reloaded": true, "module": module, "message": msg })),
                    Err(e) => Err((-32000, e)),
                }
            }

            "engine.script_logs" => {
                let limit = params
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(64) as usize;
                let total = self.scripts.logs.len();
                let start = total.saturating_sub(limit);
                Ok(serde_json::json!({
                    "count": total - start,
                    "logs": &self.scripts.logs[start..],
                }))
            }

            "engine.script_run" => {
                let module_opt = params
                    .get("module")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty());
                let source_opt = params
                    .get("source")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty());
                if module_opt.is_none() && source_opt.is_none() {
                    Err((
                        -32602,
                        "Provide `{ module, func, args? }` or `{ source }` for engine.script_run"
                            .into(),
                    ))
                } else {
                    let mut step_out = engine_script::ScriptStepOutput::default();
                    let in_play = self.play_world.is_some();
                    let exec_res = if let Some(mut pw) = self.play_world.take() {
                        let r = if let Some(mod_name) = module_opt {
                            let func_name = params
                                .get("func")
                                .and_then(|v| v.as_str())
                                .unwrap_or("run");
                            let args_val = params
                                .get("args")
                                .cloned()
                                .unwrap_or(serde_json::Value::Null);
                            self.scripts.invoke_module_function(
                                &mut pw,
                                mod_name,
                                func_name,
                                &args_val,
                                self.clock.sim_time,
                                &self.input.pressed,
                                &self.input.just_pressed,
                                &mut step_out,
                            )
                        } else {
                            self.scripts.eval_inline_snippet(
                                &mut pw,
                                source_opt.unwrap(),
                                self.clock.sim_time,
                                &self.input.pressed,
                                &self.input.just_pressed,
                                &mut step_out,
                            )
                        };
                        self.play_world = Some(pw);
                        r
                    } else if let Some(mod_name) = module_opt {
                        let func_name = params
                            .get("func")
                            .and_then(|v| v.as_str())
                            .unwrap_or("run");
                        let args_val = params
                            .get("args")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null);
                        self.scripts.invoke_module_function(
                            &mut self.state.world,
                            mod_name,
                            func_name,
                            &args_val,
                            self.clock.sim_time,
                            &self.input.pressed,
                            &self.input.just_pressed,
                            &mut step_out,
                        )
                    } else {
                        self.scripts.eval_inline_snippet(
                            &mut self.state.world,
                            source_opt.unwrap(),
                            self.clock.sim_time,
                            &self.input.pressed,
                            &self.input.just_pressed,
                            &mut step_out,
                        )
                    };
                    if in_play {
                        self.apply_play_world_script_output(device, queue, &step_out);
                    }
                    match exec_res {
                        Ok(val) => Ok(serde_json::json!({
                            "ok": true,
                            "result": val,
                            "logs": step_out.logs,
                        })),
                        Err(e) => Err((-32000, e)),
                    }
                }
            }

            "engine.prefab_create" => {
                let eid_opt = params
                    .get("entity")
                    .or_else(|| params.get("entity_id"))
                    .and_then(|v| v.as_u64());
                let out_path = params
                    .get("out")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from);
                match (eid_opt, out_path) {
                    (None, _) => Err((
                        -32602,
                        "Missing `entity` / `entity_id` for engine.prefab_create".into(),
                    )),
                    (_, None) => Err((
                        -32602,
                        "Missing `out` path for engine.prefab_create".into(),
                    )),
                    (Some(eid), Some(path)) => {
                        match self.active_world().export_blueprint(EntityId(eid)) {
                            None => Err((-32000, format!("Entity #{eid} not found"))),
                            Some(mut bp) => {
                                bp.id = None;
                                if let Some(parent) = path.parent() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                let is_json = path
                                    .extension()
                                    .and_then(|s| s.to_str())
                                    .map(|s| s.eq_ignore_ascii_case("json"))
                                    .unwrap_or(false);
                                let ser = if is_json {
                                    serde_json::to_string_pretty(&bp).map_err(|e| e.to_string())
                                } else {
                                    ron::ser::to_string_pretty(
                                        &bp,
                                        ron::ser::PrettyConfig::default(),
                                    )
                                    .map_err(|e| e.to_string())
                                };
                                match ser.and_then(|txt| {
                                    std::fs::write(&path, txt).map_err(|e| e.to_string())
                                }) {
                                    Ok(()) => Ok(serde_json::json!({
                                        "entity": eid,
                                        "out": path.display().to_string(),
                                        "name": bp.name,
                                    })),
                                    Err(e) => Err((-32000, e)),
                                }
                            }
                        }
                    }
                }
            }

            "engine.prefab_instantiate" => {
                let uri_opt = params
                    .get("uri")
                    .or_else(|| params.get("path"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let Some(uri) = uri_opt else {
                    return Some(Err((
                        -32602,
                        "Missing `uri` / `path` for engine.prefab_instantiate".into(),
                    )));
                };
                let text = if uri.starts_with("res://") || self.project.vfs.exists_res(uri) {
                    self.project.vfs.read_res_string(uri)
                } else {
                    std::fs::read_to_string(uri)
                        .map_err(|e| format!("Failed to read prefab '{uri}': {e}"))
                };
                match text.and_then(|t| {
                    serde_json::from_str::<EntityBlueprint>(&t)
                        .or_else(|_| ron::from_str::<EntityBlueprint>(&t))
                        .map_err(|e| format!("Failed to parse prefab '{uri}': {e}"))
                }) {
                    Err(e) => Err((-32000, e)),
                    Ok(mut bp) => {
                        bp.id = None;
                        if let Some(pos) = params
                            .get("pos")
                            .and_then(|v| serde_json::from_value::<[f32; 3]>(v.clone()).ok())
                        {
                            bp.transform.pos = pos;
                        }
                        if let Some(name) = params.get("name").and_then(|v| v.as_str()) {
                            bp.name = name.to_string();
                        }
                        match self.execute_command(
                            device,
                            queue,
                            CommandSource::Rpc,
                            EngineCommand::SpawnEntity { blueprint: bp },
                            None,
                        ) {
                            Ok(rec) => Ok(serde_json::json!({
                                "entity_id": rec.affected_entity.map(|e| e.0),
                                "message": rec.message,
                            })),
                            Err(e) => Err((-32000, e)),
                        }
                    }
                }
            }

            "engine.scene_new" => {
                let name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Untitled Scene");
                let mut w = engine_command::bus::EngineState::new_default().world;
                w.meta.name = name.to_string();
                let doc = SceneDoc::from_world(&w);
                match self.execute_command(
                    device,
                    queue,
                    CommandSource::Rpc,
                    EngineCommand::LoadSceneDoc { doc, reframe: true },
                    None,
                ) {
                    Ok(rec) => Ok(serde_json::json!({ "scene": name, "message": rec.message })),
                    Err(e) => Err((-32000, e)),
                }
            }

            "engine.scene_load" => {
                let path_str = params
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let doc_res = if path_str.starts_with("res://")
                    || self.project.vfs.exists_res(path_str)
                {
                    SceneDoc::load_from_vfs(self.project.vfs.as_ref(), path_str)
                } else {
                    SceneDoc::load_from_path(&PathBuf::from(path_str))
                };
                match doc_res {
                    Err(e) => Err((-32000, e)),
                    Ok(doc) => {
                        let scene_name = doc.meta.name.clone();
                        match self.execute_command(
                            device,
                            queue,
                            CommandSource::Rpc,
                            EngineCommand::LoadSceneDoc { doc, reframe: true },
                            None,
                        ) {
                            Ok(rec) => {
                                self.current_scene_uri = path_str.to_string();
                                Ok(serde_json::json!({
                                    "scene": scene_name,
                                    "path": path_str,
                                    "message": rec.message,
                                }))
                            }
                            Err(e) => Err((-32000, e)),
                        }
                    }
                }
            }

            "engine.scene_save" => {
                let path_str = params
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if path_str.trim().is_empty() {
                    Err((-32602, "Missing `path` for engine.scene_save".into()))
                } else {
                    let path = PathBuf::from(path_str);
                    let doc = SceneDoc::from_world_with_settings(
                        &self.state.world,
                        Some(self.state.settings.clone()),
                        Some(self.state.camera.clone()),
                    );
                    let res = if path
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("json"))
                        .unwrap_or(false)
                    {
                        doc.save_json(&path)
                    } else {
                        doc.save_ron(&path)
                    };
                    match res {
                        Ok(()) => Ok(serde_json::json!({
                            "saved": path.display().to_string(),
                            "schema_version": doc.schema_version,
                            "entity_count": doc.entities.len(),
                        })),
                        Err(e) => Err((-32000, e)),
                    }
                }
            }

            "engine.camera_set" => {
                match serde_json::from_value::<engine_command::command::CameraPatch>(params) {
                    Ok(patch) => match self.execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::SetCamera { patch },
                        None,
                    ) {
                        Ok(rec) => Ok(serde_json::json!({
                            "camera": self.state.camera,
                            "message": rec.message,
                        })),
                        Err(e) => Err((-32000, e)),
                    },
                    Err(e) => Err((-32602, format!("Invalid camera fields: {e}"))),
                }
            }

            "engine.style_set" => {
                match serde_json::from_value::<engine_command::command::RenderSettingsPatch>(params)
                {
                    Ok(patch) => match self.execute_command(
                        device,
                        queue,
                        CommandSource::Rpc,
                        EngineCommand::SetRenderSettings { patch },
                        None,
                    ) {
                        Ok(rec) => Ok(serde_json::json!({
                            "settings": self.state.settings,
                            "message": rec.message,
                        })),
                        Err(e) => Err((-32000, e)),
                    },
                    Err(e) => Err((-32602, format!("Invalid render settings fields: {e}"))),
                }
            }

            _ => return None,
        };
        Some(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_gpu::context::GpuContext;
    use std::collections::BTreeSet;

    #[test]
    fn phase3_rpc_openrpc_parity_script_run_prefab_and_input_validation() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            200,
            None,
        );

        // 1. OpenRPC 1.3.2 method set matches `rpc.discover` 1-to-1!
        let disc = host
            .handle_rpc(&gpu.device, &gpu.queue, "rpc.discover", serde_json::Value::Null)
            .expect("rpc.discover");
        let orpc = host
            .handle_rpc(&gpu.device, &gpu.queue, "rpc.openrpc", serde_json::Value::Null)
            .expect("rpc.openrpc");
        let disc_set: BTreeSet<String> = disc["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        let orpc_set: BTreeSet<String> = orpc["methods"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.get("name").and_then(|n| n.as_str()).map(str::to_string))
            .collect();
        assert_eq!(disc_set, orpc_set, "rpc.discover and rpc.openrpc must advertise identical methods");

        // 2. `engine.input` rejects empty key / unknown action with -32602
        let err_empty = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.input",
                serde_json::json!({ "op": "key_down", "key": "" }),
            )
            .expect_err("empty key must fail");
        assert_eq!(err_empty.0, -32602);
        let err_act = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.input",
                serde_json::json!({ "op": "action", "action": "nonexistent_action_xyz" }),
            )
            .expect_err("unmapped action must fail");
        assert_eq!(err_act.0, -32602);

        // 3. `engine.script_run` executes BOTH inline source AND module.func(args)
        host.scripts.register_inline_module(
            "rpc_test_mod",
            r#"local M = {}
function M.add(ctx, args)
    ctx.log("rpc_test_mod.add called")
    return (args.a or 0) + (args.b or 0)
end
return M"#,
        );
        let mod_out = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.script_run",
                serde_json::json!({ "module": "rpc_test_mod", "func": "add", "args": { "a": 17, "b": 25 } }),
            )
            .expect("module script_run");
        assert_eq!(mod_out["result"], 42);

        let src_out = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.script_run",
                serde_json::json!({ "source": "return 6 * 7" }),
            )
            .expect("inline script_run");
        assert_eq!(src_out["result"], 42);

        // 4. `engine.prefab_create` (`entity_id`) + `engine.prefab_instantiate` (`path`) roundtrip
        let spawn_rec = host
            .execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "CrateA".into(),
                        ..Default::default()
                    },
                },
                None,
            )
            .expect("spawn CrateA");
        let eid = spawn_rec.affected_entity.unwrap().0;
        let tmp_prefab = std::env::temp_dir().join(format!(
            "codeclaw_rpc_prefab_{}.prefab.ron",
            std::process::id()
        ));
        let create_out = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.prefab_create",
                serde_json::json!({
                    "entity_id": eid,
                    "out": tmp_prefab.display().to_string(),
                }),
            )
            .expect("prefab_create with entity_id");
        assert_eq!(create_out["name"], "CrateA");

        let inst_out = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.prefab_instantiate",
                serde_json::json!({
                    "path": tmp_prefab.display().to_string(),
                    "name": "CrateB",
                    "pos": [3.0, 1.0, -2.0],
                }),
            )
            .expect("prefab_instantiate with path");
        assert!(inst_out["entity_id"].as_u64().is_some());
        let _ = std::fs::remove_file(&tmp_prefab);

        // 5. `engine.script_check` with `{}` succeeds without -32602
        let chk_all = host
            .handle_rpc(&gpu.device, &gpu.queue, "engine.script_check", serde_json::json!({}))
            .expect("script_check all project scripts");
        assert_eq!(chk_all["ok"], true);
    }
}
