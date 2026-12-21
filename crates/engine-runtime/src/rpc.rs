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

/// Build a canonical OpenRPC 1.3.2 discovery document aligned 1-to-1 with all SplaX JSON-RPC 2.0 methods.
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
        ("engine.render_record_start", "Start live asynchronous screen recording (GIF / APNG / PNG frames / FFmpeg video)", "object"),
        ("engine.render_record_stop", "Stop active live screen recording and encode output", "object"),
        ("engine.render_record_status", "Inspect active live screen recording progress or last result", "object"),
        ("engine.render_record_clip", "Capture a deterministic fixed-length clip (GIF / APNG / PNG frames / FFmpeg video + optional WAV)", "object"),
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
        ("engine.input_inspect", "Inspect Enhanced Input contexts, actions, triggers, gamepads & replay state", "object"),
        ("engine.input_context", "Add, remove, clear, or list active InputMappingContexts for a player", "object"),
        ("engine.input_gamepad", "Inject virtual gamepad buttons/sticks/triggers or play dual-motor rumble", "object"),
        ("engine.input_rebind", "Programmatically rebind, listen, save, or reset input overrides", "object"),
        ("engine.input_replay", "Start/stop deterministic input recording or playback (.splaxreplay)", "object"),
        ("engine.log_summary", "Fetch ultra-compact Coding-Agent log triage digest (counts + top deduplicated errors/warnings)", "object"),
        ("engine.log_query", "Query unified LogHub with incremental seq/mark cursors, category/level/corr_id filters, collapse & byte budget", "object"),
        ("engine.log_context", "Fetch causal log neighborhood before/after a target seq ID", "object"),
        ("engine.log_mark", "Set a named log cursor bookmark at the current latest_seq", "object"),
        ("engine.log_config", "Update global/per-category log level, clear ring buffer, or export JSONL", "object"),
        ("engine.log_assert", "Assert error/warning limits and expected/forbidden log patterns", "object"),
        ("engine.debug_cvar", "List, get, set, execute, reset, or save typed CVars & console commands", "object"),
        ("engine.debug_draw", "Push or clear 3D DebugDraw primitives rendered in Studio viewport", "object"),
        ("engine.debug_profile", "Inspect or clear 240-frame rolling CPU/Schedule stage profiler metrics", "object"),
        ("engine.debug_trace_export", "Export FrameProfiler history in Perfetto / chrome://tracing JSON format", "object"),
        ("engine.debug_bundle", "Generate unified one-shot diagnostic JSON bundle for Coding Agents", "object"),
        ("engine.spline_inspect", "Inspect a SplineComp entity (points, arc-length, bounds)", "object"),
        ("engine.spline_sample", "Sample a world-space point & Parallel Transport frame along a SplineComp", "object"),
        ("engine.spline_closest_point", "Find the closest arc-length point on a SplineComp to a 3D world position", "object"),
        ("engine.vfx_spawn", "Spawn a data-driven .vfx.ron Effect Recipe or built-in preset at a world position", "object"),
        ("engine.vfx_inspect", "Inspect active VFX instances, live particle count, transient contact marks, and loaded recipes", "object"),
        ("engine.vfx_reload", "Reload project .contacts.ron matrix and preloaded .vfx.ron recipes from VFS", "object"),
        ("engine.contact_emit", "Emit a physical material ContactEvent through the Contact Response Matrix (VFX + Mark + Audio + Rumble + Cue)", "object"),
        ("engine.contact_inspect", "Inspect the active ContactMatrixRegistry layers, surface hierarchy, and dispatch statistics", "object"),
        ("engine.contact_resolve_surface", "Resolve the physical surface material at a world position (and optional entity ID)", "object"),
        ("engine.contact_reload", "Reload project .contacts.ron matrix from VFS (returns explicit RPC error on failure)", "object"),
        ("engine.wind_inspect", "Inspect active 3D Wind Field configuration, motors, gusts, foliage splats, and GPU dispatch stats", "object"),
        ("engine.wind_sample", "Sample instantaneous 3D wind velocity, turbulence, and gust factor at a world position", "object"),
        ("engine.wind_impulse", "Inject a transient decaying wind impulse into the unified 3D Wind Field", "object"),
        ("engine.cam_list", "List all VirtualCameraComp and fallback CameraComp entities sorted by priority", "object"),
        ("engine.cam_set_active", "Cut immediately to a virtual camera entity", "object"),
        ("engine.cam_blend", "Smoothly blend the CameraBrain to a target virtual camera with easing", "object"),
        ("engine.seq_inspect", "Inspect a SequencerComp entity, its tracks, playback time, and recorded events", "object"),
        ("engine.seq_play", "Start or resume a SequencerComp entity", "object"),
        ("engine.seq_pause", "Pause a SequencerComp entity", "object"),
        ("engine.seq_stop", "Stop and reset a SequencerComp entity (and clear Edit scrub preview)", "object"),
        ("engine.seq_scrub", "Scrub a SequencerComp to time t (non-destructive preview in Edit mode, seek in Play)", "object"),
        ("engine.seq_validate", "Validate a SequencerComp or .seq.ron asset for cycles, nesting depth, and warnings", "object"),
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
        ("engine.state_graph", "Build compact LLM-friendly SceneStateGraph with world AABBs, sockets, and inferred relations", "object"),
        ("engine.verify_scene", "Run deterministic multi-level geometric, support, clearance, connectivity & scale verification", "object"),
        ("engine.layout_solve", "Solve relational spatial constraints (OnTopOf/SnapSocket/FlushAgainst/MinClearance/Spline) respecting human locks", "object"),
        ("engine.inspect_entity_sheet", "Render read-only 2x2 FRONT/RIGHT/TOP/ISO multi-view sheet framed around a target entity without mutating MainCamera", "object"),
        ("engine.inspect_id_map", "Render color-coded Entity-ID labeled visual grounding PNG + JSON legend", "object"),
        ("engine.inspect_health", "Analyze Final + NanInfDetector renders for exposure clipping and NaN/Inf health", "object"),
        ("engine.ptc_run", "Execute a sandboxed Luau Authoring PTC script inside ONE atomic undoable CommandBus transaction (supports dry_run)", "object"),
        ("engine.tool_search", "Progressive-disclosure search over SplaX ToolRegistry and 61 registered ECS components", "object"),
        ("engine.tool_describe", "Fetch exact schemars JSON Schema and copy-pasteable minimal valid JSON example for any component, tool, command, rpc, constraint, or ptc API", "object"),
        ("engine.scene_validate", "Run SceneIntegrity & ResourceBudget validation (ghost components, missing res:// refs, NaN/zero-scale, hierarchy cycles)", "object"),
        ("engine.harness_monitor", "Inspect live Agent Harness invocation telemetry ring buffer, KPI stats, and active CapabilityScope", "object"),
        ("engine.harness_set_scope", "Update live Agent Harness CapabilityScope (e.g. emergency ReadOnly freeze or resume FullControl) from external splax-harness", "object"),
        ("engine.harness_focus_entity", "Select an EntityId in Studio Outliner/Details and optionally frame the Viewport camera on it (external Harness deep-link)", "object"),
        ("engine.harness_workflow", "Manage extensible Harness Workflows (list_templates, status, init, add_requirement, attach_artifact, approve_node, advance, rework, override, move_card, export_template, lock_baseline)", "object"),
        ("engine.render_debug_sheet", "Render 3x3 AOV diagnostic contact sheet (lighting incl. FalseColorExposure & LightComplexity, gi, or material) to PNG", "object"),
        ("engine.lighting_lookdev_rig", "Spawn, remove, or inspect the temporary 18% Matte Grey Ball + Mirror Chrome Ball Lookdev Calibration Rig", "object"),
        ("engine.lighting_audit", "Run style-agnostic Film+Game Lighting QC (NaN/budget, LightComplexity, 18% Grey Ball Key-to-Fill, Hero readability, Color Script drift advisory)", "object"),
        ("engine.lighting_rig_preset", "Save, apply, or list reusable Master Light Rig presets (.splax/memory/light_rigs/<id>.lightrig.json) without touching scene geometry", "object"),
        ("engine.color_scopes", "Render a 2x2 broadcast/DI Video Scopes PNG (Luma Waveform, RGB Parade, Vectorscope + Skin I-Line + Rec.709 targets, Histogram) plus numeric telemetry", "object"),
        ("engine.color_grading_audit", "Run style-agnostic DI Color Grading QC (NaN/Inf, single-channel gamut clipping, dynamic range, RGB Parade cast, Vectorscope saturation, optional reference still drift)", "object"),
        ("engine.color_lut", "Import a .cube 3D LUT directly into GPU combine_lut.wgsl (0ms per-pixel cost), clear active LUT, export current grade as 33^3 .cube, or inspect .cube metadata", "object"),
        ("engine.color_look_preset", "Save, apply, or list reusable Show Look grading presets (.splax/memory/color_looks/<id>.look.json) without touching geometry or 3D lights", "object"),
    ];

    let methods: Vec<serde_json::Value> = method_specs
        .iter()
        .map(|&(name, summary, result_type)| {
            let param_schema = engine_command::rpc_params_schema_for_method(name);
            let access_mode = engine_command::classify_rpc_access_mode(name);
            serde_json::json!({
                "name": name,
                "summary": summary,
                "x-access-mode": access_mode,
                "params": [
                    {
                        "name": "params",
                        "required": false,
                        "schema": param_schema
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
            "title": "SplaX Engine JSON-RPC API",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Closed-source SplaX Engine live & offline JSON-RPC 2.0 / OpenRPC 1.3.2 interface"
        },
        "methods": methods,
    })
}

/// Additional Phase 3 RPC method names advertised in `rpc.discover`.
pub const PHASE3_RPC_METHODS: &[&str] = &[
    "rpc.openrpc",
    "engine.render_stats",
    "engine.input",
    "engine.input_inspect",
    "engine.input_context",
    "engine.input_gamepad",
    "engine.input_rebind",
    "engine.input_replay",
    "engine.log_summary",
    "engine.log_query",
    "engine.log_context",
    "engine.log_mark",
    "engine.log_config",
    "engine.log_assert",
    "engine.debug_cvar",
    "engine.debug_draw",
    "engine.debug_profile",
    "engine.debug_trace_export",
    "engine.debug_bundle",
    "engine.spline_inspect",
    "engine.spline_sample",
    "engine.spline_closest_point",
    "engine.vfx_spawn",
    "engine.vfx_inspect",
    "engine.vfx_reload",
    "engine.contact_emit",
    "engine.contact_inspect",
    "engine.wind_inspect",
    "engine.wind_sample",
    "engine.wind_impulse",
    "engine.cam_list",
    "engine.cam_set_active",
    "engine.cam_blend",
    "engine.seq_inspect",
    "engine.seq_play",
    "engine.seq_pause",
    "engine.seq_stop",
    "engine.seq_scrub",
    "engine.seq_validate",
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
    "engine.state_graph",
    "engine.verify_scene",
    "engine.layout_solve",
    "engine.inspect_entity_sheet",
    "engine.inspect_id_map",
    "engine.inspect_health",
    "engine.ptc_run",
    "engine.tool_search",
    "engine.tool_describe",
    "engine.scene_validate",
    "engine.harness_monitor",
    "engine.harness_set_scope",
    "engine.harness_focus_entity",
    "engine.harness_workflow",
    "engine.render_debug_sheet",
    "engine.lighting_lookdev_rig",
    "engine.lighting_audit",
    "engine.lighting_rig_preset",
    "engine.color_scopes",
    "engine.color_grading_audit",
    "engine.color_lut",
    "engine.color_look_preset",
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
                let gpu_timings: Vec<serde_json::Value> = self
                    .renderer
                    .last_gpu_pass_timings()
                    .into_iter()
                    .map(|t| {
                        serde_json::json!({
                            "name": t.name,
                            "gpu_ms": t.gpu_ms,
                        })
                    })
                    .collect();
                let vb = self.pool.vram_breakdown();
                let gpu_pool_json = serde_json::json!({
                    "instanced_geometry": self.pool.is_instanced_geometry(),
                    "unique_assets": self.pool.unique_source_count(),
                    "unique_blas_clusters": self.pool.unique_blas_clusters(),
                    "physical_splats": self.pool.splat_count,
                    "logical_splats": self.pool.logical_splat_count,
                    "physical_capacity": self.pool.capacity_padded,
                    "projected_slot_capacity": self.pool.projected_slot_capacity,
                    "logical_instance_count": self.pool.instance_count,
                    "cluster_count": self.pool.cluster_count,
                    "instance_cull_ready": self.pool.is_instance_cull_ready(),
                    "instance_cull_count": self.pool.instance_cull_count(),
                    "splat_upload_count": self.pool.splat_upload_count(),
                    "instance_write_count": self.pool.instance_write_count(),
                    "base_instance_write_count": self.pool.base_instance_write_count(),
                    "material_write_count": self.pool.material_write_count(),
                    "vram_bytes": {
                        "geometry_reserved": vb.geometry_reserved_bytes,
                        "geometry_used": vb.geometry_used_bytes,
                        "live_reserved": vb.live_reserved_bytes,
                        "instance_reserved": vb.instance_reserved_bytes,
                        "instance_used": vb.instance_used_bytes,
                        "cluster_reserved": vb.cluster_reserved_bytes,
                        "cluster_used": vb.cluster_used_bytes,
                        "projected_reserved": vb.projected_reserved_bytes,
                        "sorting_reserved": vb.sorting_reserved_bytes,
                        "sideband_reserved": vb.sideband_reserved_bytes,
                        "compact_reserved": vb.compact_reserved_bytes,
                        "total_reserved": vb.total_reserved_bytes,
                    },
                });
                let st = self.spxg_stream_stats();
                let spxg_streaming_json = serde_json::json!({
                    "active": st.active,
                    "instanced_geometry": st.instanced_geometry,
                    "stream_count": st.stream_count,
                    "unique_stream_sources": st.stream_count,
                    "logical_stream_references": st.logical_stream_references,
                    "ttff_ms": st.ttff_ms,
                    "ttff_open_ms": st.ttff_open_ms,
                    "ttff_upload_ms": st.ttff_upload_ms,
                    "total_stream_ms": st.total_stream_ms,
                    "coarse_splats": st.coarse_splats,
                    "logical_coarse_splats": st.logical_coarse_splats,
                    "resident_splats": st.resident_splats,
                    "logical_resident_splats": st.logical_resident_splats,
                    "total_splats": st.total_splats,
                    "logical_total_splats": st.logical_total_splats,
                    "leaf_splats": st.leaf_splats,
                    "physical_leaf_splats": st.physical_leaf_splats,
                    "resident_chunks": st.resident_chunks,
                    "logical_resident_chunks": st.logical_resident_chunks,
                    "total_chunks": st.total_chunks,
                    "logical_total_chunks": st.logical_total_chunks,
                    "subdivided_parents": st.subdivided_parents,
                    "unique_geometry_bytes": st.unique_geometry_bytes,
                    "coarse_resident_bytes": st.coarse_resident_bytes,
                    "deferred_small_sources": st.deferred_small_sources,
                    "direct_leaf_sources": st.direct_leaf_sources,
                    "complete": st.complete,
                });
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
                    "gpu_timestamps_enabled": self.renderer.gpu_timestamps_enabled(),
                    "gpu_total_ms": self.renderer.last_gpu_total_ms(),
                    "gpu_pass_timings": gpu_timings,
                    "pool_vram_mb": self.pool.vram_bytes_estimate() as f64 / (1024.0 * 1024.0),
                    "live_splats_allocated": self.pool.is_live_allocated(),
                    "gpu_pool": gpu_pool_json,
                    "spxg_streaming": spxg_streaming_json,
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

            "engine.input_inspect" => {
                let player = params
                    .get("player")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u8);
                Ok(self.enhanced_input.inspect_json(player))
            }

            "engine.input_context" => {
                let op = params
                    .get("op")
                    .and_then(|v| v.as_str())
                    .unwrap_or("list")
                    .to_ascii_lowercase();
                let player_idx = params
                    .get("player")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as u8;
                match op.as_str() {
                    "list" => Ok(serde_json::json!({
                        "player": player_idx,
                        "active_contexts": self.enhanced_input.player(player_idx).active_contexts,
                        "available_contexts": self.enhanced_input.asset.contexts.keys().collect::<Vec<_>>(),
                    })),
                    "add" => {
                        let Some(name) = params
                            .get("context")
                            .or_else(|| params.get("name"))
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        else {
                            return Some(Err((-32602, "Missing `context` name for engine.input_context add".into())));
                        };
                        let priority = params
                            .get("priority")
                            .and_then(|v| v.as_i64())
                            .map(|v| v as i32)
                            .unwrap_or_else(|| {
                                self.enhanced_input
                                    .asset
                                    .contexts
                                    .get(name)
                                    .map(|c| c.default_priority)
                                    .unwrap_or(0)
                            });
                        self.enhanced_input
                            .player_mut(player_idx)
                            .add_context(name.to_string(), priority);
                        Ok(serde_json::json!({
                            "op": "add",
                            "player": player_idx,
                            "context": name,
                            "priority": priority,
                            "active_contexts": self.enhanced_input.player(player_idx).active_contexts,
                        }))
                    }
                    "remove" => {
                        let Some(name) = params
                            .get("context")
                            .or_else(|| params.get("name"))
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        else {
                            return Some(Err((-32602, "Missing `context` name for engine.input_context remove".into())));
                        };
                        let removed = self.enhanced_input.player_mut(player_idx).remove_context(name);
                        Ok(serde_json::json!({
                            "op": "remove",
                            "player": player_idx,
                            "context": name,
                            "removed": removed,
                            "active_contexts": self.enhanced_input.player(player_idx).active_contexts,
                        }))
                    }
                    "clear" => {
                        self.enhanced_input.player_mut(player_idx).clear_contexts();
                        Ok(serde_json::json!({ "op": "clear", "player": player_idx }))
                    }
                    other => Err((-32602, format!("Unknown engine.input_context op '{other}'"))),
                }
            }

            "engine.input_gamepad" => {
                let op = params
                    .get("op")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let slot = params.get("slot").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if slot >= engine_input::MAX_GAMEPADS {
                    return Some(Err((-32602, format!("Gamepad slot {slot} out of range 0..3"))));
                }
                match op.as_str() {
                    "connect" => {
                        let name = params.get("name").and_then(|v| v.as_str());
                        self.enhanced_input.set_virtual_gamepad_connected(slot, true, name);
                        Ok(serde_json::json!({ "op": "connect", "slot": slot, "connected": true }))
                    }
                    "disconnect" => {
                        self.enhanced_input.set_virtual_gamepad_connected(slot, false, None);
                        Ok(serde_json::json!({ "op": "disconnect", "slot": slot, "connected": false }))
                    }
                    "button" => {
                        let Some(btn_str) = params.get("button").and_then(|v| v.as_str()) else {
                            return Some(Err((-32602, "Missing `button` for engine.input_gamepad".into())));
                        };
                        let Some(btn) = engine_input::GamepadButton::parse(btn_str) else {
                            return Some(Err((-32602, format!("Unknown gamepad button '{btn_str}'"))));
                        };
                        let down = params.get("down").and_then(|v| v.as_bool()).unwrap_or(true);
                        self.enhanced_input.set_virtual_gamepad_button(slot, btn, down);
                        Ok(serde_json::json!({ "op": "button", "slot": slot, "button": btn_str, "down": down }))
                    }
                    "stick" => {
                        let right = params.get("right").and_then(|v| v.as_bool()).unwrap_or(false);
                        let x = params.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        let y = params.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        self.enhanced_input.set_virtual_gamepad_stick(slot, right, x, y);
                        Ok(serde_json::json!({ "op": "stick", "slot": slot, "right": right, "x": x, "y": y }))
                    }
                    "trigger" => {
                        let right = params.get("right").and_then(|v| v.as_bool()).unwrap_or(true);
                        let value = params.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        self.enhanced_input.set_virtual_gamepad_trigger(slot, right, value);
                        Ok(serde_json::json!({ "op": "trigger", "slot": slot, "right": right, "value": value }))
                    }
                    "rumble" => {
                        let low = params.get("low").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
                        let high = params.get("high").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
                        let dur = params.get("duration").and_then(|v| v.as_f64()).unwrap_or(0.25) as f32;
                        self.enhanced_input.haptics.play(slot, low, high, dur);
                        Ok(serde_json::json!({ "op": "rumble", "slot": slot, "low": low, "high": high, "duration": dur }))
                    }
                    other => Err((-32602, format!("Unknown engine.input_gamepad op '{other}'"))),
                }
            }

            "engine.input_rebind" => {
                let op = params
                    .get("op")
                    .and_then(|v| v.as_str())
                    .unwrap_or("list")
                    .to_ascii_lowercase();
                let player_idx = params.get("player").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
                match op.as_str() {
                    "list" => Ok(serde_json::json!({
                        "player": player_idx,
                        "rebind_state": self.enhanced_input.rebind_state,
                        "overrides": self.enhanced_input.player(player_idx).overrides,
                    })),
                    "set" => {
                        let context = params.get("context").and_then(|v| v.as_str()).unwrap_or("IMC_Gameplay");
                        let Some(action) = params.get("action").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
                            return Some(Err((-32602, "Missing `action` for engine.input_rebind set".into())));
                        };
                        let Some(key_str) = params.get("key").and_then(|v| v.as_str()) else {
                            return Some(Err((-32602, "Missing `key` for engine.input_rebind set".into())));
                        };
                        let Some(parsed_key) = engine_input::InputKey::parse(key_str) else {
                            return Some(Err((-32602, format!("Unknown input key '{key_str}'"))));
                        };
                        let mapping_index = params
                            .get("mapping_index")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize)
                            .or_else(|| {
                                self.enhanced_input
                                    .asset
                                    .contexts
                                    .get(context)
                                    .and_then(|c| c.mappings.iter().position(|m| m.action == action))
                            })
                            .unwrap_or(0);
                        let new_src = engine_input::InputBindingSource::Single(parsed_key.clone());
                        let conflicts = self
                            .enhanced_input
                            .player(player_idx)
                            .overrides
                            .detect_conflicts(&self.enhanced_input.asset, context, &new_src, Some(mapping_index));
                        self.enhanced_input.player_mut(player_idx).overrides.set_override(
                            context,
                            action,
                            mapping_index,
                            new_src,
                        );
                        Ok(serde_json::json!({
                            "op": "set",
                            "player": player_idx,
                            "context": context,
                            "action": action,
                            "mapping_index": mapping_index,
                            "key": parsed_key.to_string(),
                            "conflicts": conflicts,
                        }))
                    }
                    "begin" => {
                        let context = params.get("context").and_then(|v| v.as_str()).unwrap_or("IMC_Gameplay");
                        let action = params.get("action").and_then(|v| v.as_str()).unwrap_or("jump");
                        let mapping_index = params.get("mapping_index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let timeout = params.get("timeout").and_then(|v| v.as_f64()).unwrap_or(10.0) as f32;
                        self.enhanced_input.begin_rebind(player_idx, context, action, mapping_index, timeout);
                        Ok(serde_json::json!({ "op": "begin", "rebind_state": self.enhanced_input.rebind_state }))
                    }
                    "cancel" => {
                        self.enhanced_input.cancel_rebind();
                        Ok(serde_json::json!({ "op": "cancel" }))
                    }
                    "save" => {
                        self.save_input_overrides(player_idx);
                        Ok(serde_json::json!({ "op": "save", "player": player_idx }))
                    }
                    "reset" => {
                        self.reset_input_overrides(player_idx);
                        Ok(serde_json::json!({ "op": "reset", "player": player_idx }))
                    }
                    other => Err((-32602, format!("Unknown engine.input_rebind op '{other}'"))),
                }
            }

            "engine.input_replay" => {
                let op = params
                    .get("op")
                    .and_then(|v| v.as_str())
                    .unwrap_or("status")
                    .to_ascii_lowercase();
                match op.as_str() {
                    "record_start" | "start_record" => {
                        let scene_name = params
                            .get("scene_name")
                            .and_then(|v| v.as_str())
                            .unwrap_or(&self.state.world.meta.name)
                            .to_string();
                        self.enhanced_input.start_recording(scene_name.clone());
                        Ok(serde_json::json!({ "op": "record_start", "scene_name": scene_name }))
                    }
                    "record_stop" | "stop_record" => {
                        let track = self.enhanced_input.stop_recording();
                        let saved_path = if let Some(p) = params.get("path").and_then(|v| v.as_str()) {
                            let json = match track.to_json_pretty() {
                                Ok(j) => j,
                                Err(e) => return Some(Err((-32000, e))),
                            };
                            if let Some(parent) = std::path::Path::new(p).parent() {
                                if !parent.as_os_str().is_empty() {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                            }
                            if let Err(e) = std::fs::write(p, json) {
                                return Some(Err((-32000, format!("Write replay failed: {e}"))));
                            }
                            Some(p.to_string())
                        } else {
                            None
                        };
                        Ok(serde_json::json!({
                            "op": "record_stop",
                            "frames": track.frames.len(),
                            "saved_path": saved_path,
                        }))
                    }
                    "play" => {
                        let Some(p) = params.get("path").and_then(|v| v.as_str()) else {
                            return Some(Err((-32602, "Missing `path` for engine.input_replay play".into())));
                        };
                        let text = match std::fs::read_to_string(p) {
                            Ok(t) => t,
                            Err(e) => return Some(Err((-32000, format!("Failed to read replay '{p}': {e}")))),
                        };
                        let track = match engine_input::InputReplayTrack::from_json_or_ron(&text) {
                            Ok(t) => t,
                            Err(e) => return Some(Err((-32602, format!("Invalid replay file '{p}': {e}")))),
                        };
                        let frame_count = track.frames.len();
                        self.enhanced_input.start_replay(track);
                        Ok(serde_json::json!({ "op": "play", "path": p, "frames": frame_count }))
                    }
                    "stop" => {
                        self.enhanced_input.stop_replay();
                        Ok(serde_json::json!({ "op": "stop" }))
                    }
                    "status" => Ok(serde_json::json!({
                        "recording": self.enhanced_input.replay.recording,
                        "recorded_frames": self.enhanced_input.replay.recorded.frames.len(),
                        "playing": self.enhanced_input.replay.is_playing(),
                        "play_cursor": self.enhanced_input.replay.play_cursor,
                    })),
                    other => Err((-32602, format!("Unknown engine.input_replay op '{other}'"))),
                }
            }

            "engine.log_summary" => {
                let since_seq = params.get("since_seq").and_then(|v| v.as_u64());
                let since_mark = params.get("since_mark").and_then(|v| v.as_str());
                let top_k = params.get("top_k").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
                let summary = engine_debug::global_log_hub().summary(since_seq, since_mark, top_k);
                Ok(serde_json::to_value(summary).unwrap_or_default())
            }

            "engine.log_query" => {
                let q: engine_debug::LogQuery = match serde_json::from_value(params) {
                    Ok(v) => v,
                    Err(e) => return Some(Err((-32602, format!("Invalid engine.log_query params: {e}")))),
                };
                let res = engine_debug::global_log_hub().query(&q);
                Ok(serde_json::to_value(res).unwrap_or_default())
            }

            "engine.log_context" => {
                let Some(seq) = params.get("seq").and_then(|v| v.as_u64()) else {
                    return Some(Err((-32602, "Missing `seq` for engine.log_context".into())));
                };
                let before = params.get("before").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
                let after = params.get("after").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
                let records = engine_debug::global_log_hub().context_around(seq, before, after);
                Ok(serde_json::json!({
                    "target_seq": seq,
                    "count": records.len(),
                    "records": records,
                }))
            }

            "engine.log_mark" => {
                let Some(name) = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    return Some(Err((-32602, "Missing non-empty `name` for engine.log_mark".into())));
                };
                let seq = engine_debug::global_log_hub().set_mark(name);
                Ok(serde_json::json!({ "name": name, "seq": seq }))
            }

            "engine.log_config" => {
                let hub = engine_debug::global_log_hub();
                if params.get("clear").and_then(|v| v.as_bool()).unwrap_or(false) {
                    hub.clear();
                }
                if let Some(lvl_s) = params.get("level").and_then(|v| v.as_str()) {
                    let Some(lvl) = engine_debug::LogLevel::parse(lvl_s) else {
                        return Some(Err((-32602, format!("Invalid log level '{lvl_s}'"))));
                    };
                    if let Some(cat_s) = params.get("category").and_then(|v| v.as_str()) {
                        let Some(cat) = engine_debug::LogCategory::parse(cat_s) else {
                            return Some(Err((-32602, format!("Invalid log category '{cat_s}'"))));
                        };
                        hub.set_category_level(cat, Some(lvl));
                    } else {
                        hub.set_min_level(lvl);
                        let _ = self.debug_cvars.set(
                            "log.level",
                            engine_debug::CVarValue::String(lvl.as_str().into()),
                        );
                    }
                }
                let mut exported = None;
                if let Some(out_p) = params.get("export_path").and_then(|v| v.as_str()) {
                    match hub.export_jsonl(std::path::Path::new(out_p)) {
                        Ok(n) => exported = Some(serde_json::json!({ "path": out_p, "records": n })),
                        Err(e) => return Some(Err((-32000, e))),
                    }
                }
                Ok(serde_json::json!({
                    "min_level": hub.min_level().as_str(),
                    "latest_seq": hub.latest_seq(),
                    "log_file": hub.file_sink_path().map(|p| p.display().to_string()),
                    "exported": exported,
                }))
            }

            "engine.log_assert" => {
                let spec: engine_debug::LogAssertSpec = match serde_json::from_value(params) {
                    Ok(v) => v,
                    Err(e) => return Some(Err((-32602, format!("Invalid engine.log_assert params: {e}")))),
                };
                let res = engine_debug::global_log_hub().assert_logs(&spec);
                Ok(serde_json::to_value(res).unwrap_or_default())
            }

            "engine.debug_cvar" => {
                let op = params
                    .get("op")
                    .and_then(|v| v.as_str())
                    .unwrap_or("list")
                    .to_ascii_lowercase();
                match op.as_str() {
                    "list" => {
                        let prefix = params.get("prefix").and_then(|v| v.as_str());
                        let items = self.debug_cvars.list(prefix);
                        Ok(serde_json::json!({ "count": items.len(), "cvars": items }))
                    }
                    "get" => {
                        let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
                            return Some(Err((-32602, "Missing `name` for engine.debug_cvar get".into())));
                        };
                        match self.debug_cvars.get(name) {
                            Some(entry) => Ok(serde_json::to_value(entry).unwrap_or_default()),
                            None => Err((-32602, format!("Unknown CVar '{name}'"))),
                        }
                    }
                    "set" => {
                        let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
                            return Some(Err((-32602, "Missing `name` for engine.debug_cvar set".into())));
                        };
                        let val_str = match params.get("value") {
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(serde_json::Value::Bool(b)) => b.to_string(),
                            Some(serde_json::Value::Number(n)) => n.to_string(),
                            _ => return Some(Err((-32602, "Missing `value` for engine.debug_cvar set".into()))),
                        };
                        match self.debug_cvars.set_from_str(name, &val_str) {
                            Ok(v) => {
                                self.sync_debug_cvars();
                                Ok(serde_json::json!({ "name": name, "value": v }))
                            }
                            Err(e) => Err((-32602, e)),
                        }
                    }
                    "exec" => {
                        let Some(line) = params.get("line").and_then(|v| v.as_str()) else {
                            return Some(Err((-32602, "Missing `line` for engine.debug_cvar exec".into())));
                        };
                        let r = self.debug_cvars.execute_line(line);
                        self.sync_debug_cvars();
                        if r.ok {
                            Ok(serde_json::to_value(r).unwrap_or_default())
                        } else {
                            Err((-32602, r.output))
                        }
                    }
                    "reset" => {
                        self.debug_cvars.reset_all();
                        self.sync_debug_cvars();
                        Ok(serde_json::json!({ "reset": true }))
                    }
                    "save" => match self.debug_cvars.save_archive_ron() {
                        Ok(txt) => {
                            let _ = self.project.vfs.write_user_bytes("debug_cvars.ron", txt.as_bytes());
                            Ok(serde_json::json!({ "saved": "user://debug_cvars.ron" }))
                        }
                        Err(e) => Err((-32000, e)),
                    },
                    other => Err((-32602, format!("Unknown engine.debug_cvar op '{other}'"))),
                }
            }

            "engine.debug_draw" => {
                let op = params
                    .get("op")
                    .and_then(|v| v.as_str())
                    .unwrap_or("stats")
                    .to_ascii_lowercase();
                match op.as_str() {
                    "clear" => {
                        self.debug_draw.clear();
                        Ok(serde_json::json!({ "cleared": true }))
                    }
                    "stats" => Ok(serde_json::json!({
                        "enabled": self.debug_draw.enabled,
                        "primitive_count": self.debug_draw.len(),
                    })),
                    "push" => {
                        let prim_val = params.get("primitive").cloned().unwrap_or(serde_json::Value::Null);
                        let prim: engine_debug::DebugPrimitive = match serde_json::from_value(prim_val) {
                            Ok(p) => p,
                            Err(e) => return Some(Err((-32602, format!("Invalid `primitive`: {e}")))),
                        };
                        let color = params
                            .get("color")
                            .and_then(|v| serde_json::from_value::<[u8; 4]>(v.clone()).ok())
                            .unwrap_or([80, 235, 140, 255]);
                        let duration = params
                            .get("duration")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(3.0) as f32;
                        let thickness = params
                            .get("thickness")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(1.5) as f32;
                        self.debug_draw.push(
                            prim,
                            color,
                            engine_debug::DebugDrawCategory::User,
                            duration,
                            thickness,
                        );
                        Ok(serde_json::json!({
                            "pushed": true,
                            "primitive_count": self.debug_draw.len(),
                        }))
                    }
                    other => Err((-32602, format!("Unknown engine.debug_draw op '{other}'"))),
                }
            }

            "engine.debug_profile" => {
                let op = params
                    .get("op")
                    .and_then(|v| v.as_str())
                    .unwrap_or("stats")
                    .to_ascii_lowercase();
                if op == "clear" {
                    self.profiler.clear();
                }
                Ok(serde_json::to_value(self.profiler.stats()).unwrap_or_default())
            }

            "engine.debug_trace_export" => {
                let Some(out_p) = params.get("out").and_then(|v| v.as_str()) else {
                    return Some(Err((-32602, "Missing `out` path for engine.debug_trace_export".into())));
                };
                match self.profiler.export_chrome_trace(std::path::Path::new(out_p)) {
                    Ok(events) => Ok(serde_json::json!({ "out": out_p, "events": events })),
                    Err(e) => Err((-32000, e)),
                }
            }

            "engine.debug_bundle" => {
                let since_seq = params.get("since_seq").and_then(|v| v.as_u64());
                let since_mark = params.get("since_mark").and_then(|v| v.as_str());
                let bundle = self.build_debug_bundle_json(since_seq, since_mark);
                if let Some(out_p) = params.get("out").and_then(|v| v.as_str()) {
                    if let Ok(txt) = serde_json::to_string_pretty(&bundle) {
                        if let Some(parent) = std::path::Path::new(out_p).parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                        }
                        if let Err(e) = std::fs::write(out_p, txt) {
                            return Some(Err((-32000, format!("Write bundle failed: {e}"))));
                        }
                    }
                }
                Ok(bundle)
            }

            "engine.spline_inspect" => {
                let Some(eid) = params.get("entity").and_then(|v| v.as_u64()) else {
                    return Some(Err((-32602, "Missing `entity` for engine.spline_inspect".into())));
                };
                let world = self.active_world();
                let Some(e) = world.hecs_entity(EntityId(eid)) else {
                    return Some(Err((-32000, format!("Entity {eid} not found"))));
                };
                let Ok(sp) = world.ecs.get::<&engine_curve::SplineComp>(e) else {
                    return Some(Err((-32000, format!("Entity {eid} has no SplineComp"))));
                };
                let lut = sp.lut_readonly();
                Ok(serde_json::json!({
                    "entity_id": eid,
                    "kind": sp.spline.kind,
                    "closed": sp.spline.closed,
                    "frame_mode": sp.spline.frame_mode,
                    "control_point_count": sp.spline.points.len(),
                    "lut_sample_count": lut.samples.len(),
                    "total_length": lut.total_length,
                    "bounds_min": lut.bounds_min.to_array(),
                    "bounds_max": lut.bounds_max.to_array(),
                    "points": sp.spline.points,
                }))
            }

            "engine.spline_sample" => {
                let Some(eid) = params.get("entity").and_then(|v| v.as_u64()) else {
                    return Some(Err((-32602, "Missing `entity` for engine.spline_sample".into())));
                };
                let t = params.get("t").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let normalized = params
                    .get("normalized")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !t.is_finite() {
                    return Some(Err((-32602, "`t` must be finite".into())));
                }
                let world = self.active_world();
                let Some(e) = world.hecs_entity(EntityId(eid)) else {
                    return Some(Err((-32000, format!("Entity {eid} not found"))));
                };
                let global = world
                    .ecs
                    .get::<&engine_ecs::components::GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(glam::Mat4::IDENTITY);
                let Ok(sp) = world.ecs.get::<&engine_curve::SplineComp>(e) else {
                    return Some(Err((-32000, format!("Entity {eid} has no SplineComp"))));
                };
                let lut = sp.lut_readonly();
                let local_sp = if normalized {
                    lut.sample_normalized(t)
                } else {
                    lut.sample_by_distance(t)
                };
                let ws = local_sp.transform_world(global);
                Ok(serde_json::json!({
                    "entity_id": eid,
                    "total_length": lut.total_length,
                    "local": local_sp,
                    "world": ws,
                    "rot_deg": ws.euler_deg(),
                }))
            }

            "engine.spline_closest_point" => {
                let Some(eid) = params.get("entity").and_then(|v| v.as_u64()) else {
                    return Some(Err((
                        -32602,
                        "Missing `entity` for engine.spline_closest_point".into(),
                    )));
                };
                let Some(pos_arr) = params.get("world_pos").and_then(|v| v.as_array()) else {
                    return Some(Err((
                        -32602,
                        "Missing `world_pos: [x,y,z]` for engine.spline_closest_point".into(),
                    )));
                };
                if pos_arr.len() != 3 {
                    return Some(Err((-32602, "`world_pos` must have 3 floats".into())));
                }
                let q = glam::Vec3::new(
                    pos_arr[0].as_f64().unwrap_or(0.0) as f32,
                    pos_arr[1].as_f64().unwrap_or(0.0) as f32,
                    pos_arr[2].as_f64().unwrap_or(0.0) as f32,
                );
                if !q.is_finite() {
                    return Some(Err((-32602, "`world_pos` must be finite".into())));
                }
                let world = self.active_world();
                let Some(e) = world.hecs_entity(EntityId(eid)) else {
                    return Some(Err((-32000, format!("Entity {eid} not found"))));
                };
                let global = world
                    .ecs
                    .get::<&engine_ecs::components::GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(glam::Mat4::IDENTITY);
                let Ok(sp) = world.ecs.get::<&engine_curve::SplineComp>(e) else {
                    return Some(Err((-32000, format!("Entity {eid} has no SplineComp"))));
                };
                let lut = sp.lut_readonly();
                let cp = lut.closest_point(global.inverse().transform_point3(q));
                let ws = cp.sample.transform_world(global);
                Ok(serde_json::json!({
                    "entity_id": eid,
                    "pos": ws.pos,
                    "distance": ws.distance,
                    "t": ws.t,
                    "world_dist": q.distance(ws.pos_vec()),
                    "sample": ws,
                }))
            }

            "engine.vfx_spawn" => {
                let Some(recipe) = params.get("recipe").and_then(|v| v.as_str()) else {
                    return Some(Err((-32602, "Missing `recipe` for engine.vfx_spawn".into())));
                };
                let pos = params
                    .get("pos")
                    .and_then(|v| serde_json::from_value::<[f32; 3]>(v.clone()).ok())
                    .unwrap_or([0.0; 3]);
                let normal = params
                    .get("normal")
                    .and_then(|v| serde_json::from_value::<[f32; 3]>(v.clone()).ok())
                    .unwrap_or([0.0, 1.0, 0.0]);
                let scale = params
                    .get("scale")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32;
                if self.vfx.resolve_recipe(recipe).is_none() {
                    self.load_vfx_recipe_from_vfs(recipe);
                }
                match self.vfx.spawn_recipe(
                    recipe,
                    None,
                    glam::Vec3::from(pos),
                    glam::Vec3::from(normal),
                    scale,
                ) {
                    Some(handle) => {
                        self.vfx_stats.recipes_spawned =
                            self.vfx_stats.recipes_spawned.saturating_add(1);
                        self.vfx_stats.last_vfx_recipe = Some(recipe.to_string());
                        Ok(serde_json::json!({
                            "handle": handle,
                            "recipe": recipe,
                            "active_instances": self.vfx.instances.len(),
                        }))
                    }
                    None => Err((-32602, format!("Unknown VFX recipe '{recipe}'"))),
                }
            }

            "engine.vfx_inspect" => {
                let mut names: Vec<String> = self.vfx.recipes.keys().cloned().collect();
                names.sort();
                Ok(serde_json::json!({
                    "active_instances": self.vfx.instances.len(),
                    "particle_count": self.vfx.particle_count(),
                    "contact_mark_count": self.vfx.contact_mark_count(),
                    "max_particles": self.vfx.max_particles,
                    "max_contact_marks": self.vfx.max_contact_marks,
                    "loaded_recipes": names,
                    "stats": self.vfx_stats,
                }))
            }

            "engine.vfx_reload" => {
                let contact_res = self.load_project_contact_matrix();
                self.vfx.max_particles =
                    self.project.manifest.vfx.max_particles.clamp(256, 32_768) as usize;
                self.vfx.max_contact_marks =
                    self.project.manifest.vfx.max_contact_marks.clamp(32, 4096) as usize;
                let preload = self.project.manifest.vfx.preload_recipes.clone();
                for uri in preload {
                    self.load_vfx_recipe_from_vfs(&uri);
                }
                match contact_res {
                    Ok(rule_count) => Ok(serde_json::json!({
                        "reloaded": true,
                        "recipe_count": self.vfx.recipes.len(),
                        "contact_rule_count": rule_count,
                    })),
                    Err(e) => Err((-32000, e)),
                }
            }

            "engine.contact_reload" => {
                let res = if let Some(uri) = params
                    .get("uri")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let layer = params
                        .get("layer")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(engine_contact::LAYER_PROJECT);
                    let priority = params
                        .get("priority")
                        .and_then(|v| v.as_i64())
                        .map(|p| p as i32)
                        .unwrap_or(engine_contact::PRIORITY_PROJECT);
                    self.project
                        .vfs
                        .read_res_string(uri)
                        .map_err(|e| format!("Failed to read contact matrix '{uri}': {e}"))
                        .and_then(|src| {
                            engine_contact::ContactMatrixAsset::from_ron(&src)
                                .map_err(|e| format!("Failed to parse contact matrix '{uri}': {e}"))
                        })
                        .map(|asset| {
                            let count = asset.rules.len();
                            self.contacts.registry.mount_layer(layer, priority, false, asset);
                            count
                        })
                } else {
                    self.load_project_contact_matrix()
                };
                match res {
                    Ok(rule_count) => Ok(serde_json::json!({
                        "reloaded": true,
                        "layer_count": self.contacts.registry.layers().len(),
                        "rule_count": rule_count,
                        "version": self.contacts.registry.version(),
                    })),
                    Err(e) => Err((-32000, e)),
                }
            }

            "engine.contact_resolve_surface" => {
                let pos = params
                    .get("pos")
                    .and_then(|v| serde_json::from_value::<[f32; 3]>(v.clone()).ok())
                    .unwrap_or([0.0; 3]);
                let entity = params
                    .get("entity")
                    .and_then(|v| v.as_u64())
                    .map(EntityId);
                let res = self.resolve_surface_at(glam::Vec3::from(pos), entity);
                Ok(serde_json::json!({
                    "material": res.material,
                    "source": res.source,
                }))
            }

            "engine.contact_emit" => {
                let ev: engine_contact::ContactEvent = match serde_json::from_value(params) {
                    Ok(v) => v,
                    Err(e) => {
                        return Some(Err((
                            -32602,
                            format!("Invalid engine.contact_emit params: {e}"),
                        )));
                    }
                };
                let plan = self.dispatch_contact_event(ev);
                Ok(serde_json::json!({
                    "matched": plan.is_some(),
                    "plan": plan,
                    "stats": self.vfx_stats,
                }))
            }

            "engine.contact_inspect" => {
                let active_layers = self.contacts.registry.snapshot_layers();
                let all_rules: Vec<&engine_contact::ContactRule> = active_layers
                    .iter()
                    .flat_map(|l| l.asset.rules.iter())
                    .collect();
                let top_name = active_layers
                    .last()
                    .map(|l| l.asset.name.as_str())
                    .unwrap_or("Empty");
                Ok(serde_json::json!({
                    "matrix_name": top_name,
                    "version": self.contacts.registry.version(),
                    "layer_count": active_layers.len(),
                    "layers": active_layers,
                    "surface_parents": self.contacts.registry.effective_hierarchy().parents,
                    "rule_count": all_rules.len(),
                    "rules": all_rules,
                    "gameplay_cues_dispatched": self.contacts.gameplay_cues_dispatched,
                    "persistent_paints_applied": self.contacts.persistent_paints_applied,
                    "stats": self.vfx_stats,
                }))
            }

            "engine.wind_inspect" => {
                let stats = self.inspect_wind_stats();
                Ok(serde_json::to_value(&stats).unwrap_or_default())
            }

            "engine.wind_sample" => {
                let pos = params
                    .get("pos")
                    .and_then(|v| serde_json::from_value::<[f32; 3]>(v.clone()).ok())
                    .unwrap_or([0.0, 1.0, 0.0]);
                let s = self.sample_wind_world(pos);
                Ok(serde_json::json!({
                    "pos": pos,
                    "velocity": s.velocity,
                    "speed": s.speed(),
                    "turbulence": s.turbulence,
                    "gust": s.gust,
                }))
            }

            "engine.wind_impulse" => {
                let pos = params
                    .get("pos")
                    .and_then(|v| serde_json::from_value::<[f32; 3]>(v.clone()).ok())
                    .unwrap_or([0.0, 1.0, 0.0]);
                let dir = params
                    .get("dir")
                    .and_then(|v| serde_json::from_value::<[f32; 3]>(v.clone()).ok())
                    .unwrap_or([1.0, 0.0, 0.0]);
                let strength = params
                    .get("strength")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(18.0) as f32;
                let radius = params
                    .get("radius")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(3.5) as f32;
                let ttl = params
                    .get("ttl")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.5) as f32;
                self.add_wind_impulse(pos, dir, strength, radius, ttl);
                Ok(serde_json::json!({
                    "injected": true,
                    "pos": pos,
                    "dir": dir,
                    "strength": strength,
                    "radius": radius,
                    "ttl": ttl,
                }))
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
                                let mut bus_out = crate::script_shim::ScriptStepOutput::default();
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
                    let mut step_out = crate::script_shim::ScriptStepOutput::default();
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
                        Err(e) => {
                            let code = engine_debug::infer_diagnostic_code(
                                engine_debug::LogLevel::Error,
                                engine_debug::LogCategory::Script,
                                &e,
                            )
                            .or_else(|| Some("LUAU_RUNTIME_ERR".to_string()));
                            let loc = engine_debug::extract_luau_location(&e);
                            engine_debug::global_log_hub().push_structured(
                                engine_debug::LogLevel::Error,
                                engine_debug::LogCategory::Script,
                                code,
                                module_opt.unwrap_or("inline_script").to_string(),
                                e.clone(),
                                loc,
                                None,
                                None,
                            );
                            Err((-32000, e))
                        }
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

            "engine.cam_list" => {
                let cams = self.list_virtual_cameras();
                Ok(serde_json::json!({
                    "active_vcam": self.camera_brain.active_vcam,
                    "is_blending": self.camera_brain.is_blending(),
                    "blend_progress": self.camera_brain.blend_progress(),
                    "trauma": self.camera_brain.trauma,
                    "cameras": cams,
                }))
            }

            "engine.cam_set_active" => {
                let eid = params
                    .get("entity")
                    .or_else(|| params.get("entity_id"))
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| (-32602, "Missing required 'entity' u64".to_string()));
                match eid {
                    Ok(id) => {
                        self.camera_brain
                            .request_blend(id, 0.0, engine_curve::Easing::Step);
                        let w = self.active_world().clone_snapshot();
                        let pose = self.step_camera_brain_for_world(&w, 0.0);
                        Ok(serde_json::json!({
                            "active_vcam": id,
                            "pose": pose,
                        }))
                    }
                    Err(e) => Err(e),
                }
            }

            "engine.cam_blend" => {
                let eid = params
                    .get("entity")
                    .or_else(|| params.get("entity_id"))
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| (-32602, "Missing required 'entity' u64".to_string()));
                let dur = params
                    .get("duration")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.65) as f32;
                let ease_s = params
                    .get("easing")
                    .and_then(|v| v.as_str())
                    .unwrap_or("ease_in_out");
                let easing = match ease_s.to_ascii_lowercase().as_str() {
                    "linear" => engine_curve::Easing::Linear,
                    "ease_in" => engine_curve::Easing::EaseIn,
                    "ease_out" => engine_curve::Easing::EaseOut,
                    "step" => engine_curve::Easing::Step,
                    _ => engine_curve::Easing::EaseInOut,
                };
                match eid {
                    Ok(id) => {
                        self.camera_brain.request_blend(id, dur, easing);
                        Ok(serde_json::json!({
                            "target_vcam": id,
                            "duration": dur,
                            "easing": ease_s,
                            "is_blending": self.camera_brain.is_blending(),
                        }))
                    }
                    Err(e) => Err(e),
                }
            }

            "engine.seq_inspect" => {
                let target_id = params
                    .get("entity")
                    .or_else(|| params.get("entity_id"))
                    .and_then(|v| v.as_u64());
                let world = self.active_world();
                let mut found = Vec::new();
                for &id in world.entity_ids() {
                    if let Some(tid) = target_id {
                        if id.0 != tid {
                            continue;
                        }
                    }
                    let Some(e) = world.hecs_entity(id) else {
                        continue;
                    };
                    if let Ok(sc) = world.ecs.get::<&engine_cinematics::SequencerComp>(e) {
                        let asset = self.resolve_sequencer_asset(&sc);
                        let tracks: Vec<serde_json::Value> = asset
                            .as_ref()
                            .map(|a| {
                                a.tracks
                                    .iter()
                                    .map(|t| {
                                        serde_json::json!({
                                            "name": t.name(),
                                            "kind": t.kind_label(),
                                        })
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        found.push(serde_json::json!({
                            "entity": id.0,
                            "sequence_uri": sc.sequence_uri,
                            "name": asset.as_ref().map(|a| a.name.clone()),
                            "duration": asset.as_ref().map(|a| a.duration).unwrap_or(0.0),
                            "fps": asset.as_ref().map(|a| a.fps).unwrap_or(30.0),
                            "playing": sc.runtime.playing,
                            "time": sc.runtime.time,
                            "completed": sc.runtime.completed,
                            "track_count": tracks.len(),
                            "tracks": tracks,
                        }));
                    }
                }
                Ok(serde_json::json!({
                    "sequencers": found,
                    "event_count": self.cinematics_events.len(),
                    "events": self.cinematics_events,
                }))
            }

            "engine.seq_play" | "engine.seq_pause" | "engine.seq_stop" => {
                let target_id = params
                    .get("entity")
                    .or_else(|| params.get("entity_id"))
                    .and_then(|v| v.as_u64());
                if method == "engine.seq_stop" && !self.mode.is_playing() {
                    self.clear_edit_seq_preview(queue);
                }
                let mut updated = 0u32;
                let w = if let Some(ref mut pw) = self.play_world {
                    pw
                } else {
                    &mut self.state.world
                };
                for &id in w.entity_ids() {
                    if let Some(tid) = target_id {
                        if id.0 != tid {
                            continue;
                        }
                    }
                    if let Some(e) = w.hecs_entity(id) {
                        if let Ok(mut sc) = w.ecs.get::<&mut engine_cinematics::SequencerComp>(e) {
                            match method {
                                "engine.seq_play" => {
                                    sc.runtime.playing = true;
                                    sc.runtime.completed = false;
                                    if sc.runtime.direction == 0.0 {
                                        sc.runtime.direction = 1.0;
                                    }
                                }
                                "engine.seq_pause" => {
                                    sc.runtime.playing = false;
                                }
                                _ => {
                                    sc.reset_runtime();
                                }
                            }
                            updated += 1;
                        }
                    }
                }
                if method == "engine.seq_stop" {
                    self.camera_brain.clear_forced_vcam();
                }
                Ok(serde_json::json!({ "ok": true, "updated": updated }))
            }

            "engine.seq_scrub" => {
                let time = params
                    .get("time")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32;
                let target_id = params
                    .get("entity")
                    .or_else(|| params.get("entity_id"))
                    .and_then(|v| v.as_u64())
                    .map(EntityId)
                    .or_else(|| {
                        let w = self.active_world();
                        w.entity_ids().iter().copied().find(|&id| {
                            w.hecs_entity(id)
                                .map(|e| w.ecs.get::<&engine_cinematics::SequencerComp>(e).is_ok())
                                .unwrap_or(false)
                        })
                    });
                match target_id {
                    None => Err((-32602, "No SequencerComp entity found to scrub".into())),
                    Some(sid) => {
                        if !self.mode.is_playing() {
                            match self.preview_sequence_scrub_edit(device, queue, sid, time) {
                                Ok(out) => Ok(serde_json::json!({
                                    "mode": "edit_preview",
                                    "entity": sid.0,
                                    "time": out.evaluated_time,
                                    "transforms": out.transforms.len(),
                                    "impulses_fired": out.impulses.len(),
                                })),
                                Err(e) => Err((-32000, e)),
                            }
                        } else {
                            if let Some(ref mut pw) = self.play_world {
                                if let Some(e) = pw.hecs_entity(sid) {
                                    if let Ok(mut sc) =
                                        pw.ecs.get::<&mut engine_cinematics::SequencerComp>(e)
                                    {
                                        sc.runtime.time = time.max(0.0);
                                        sc.runtime.prev_time = sc.runtime.time;
                                    }
                                }
                            }
                            self.step_sequencers_and_camera_brain(device, queue, 0.0);
                            Ok(serde_json::json!({
                                "mode": "play_seek",
                                "entity": sid.0,
                                "time": time.max(0.0),
                            }))
                        }
                    }
                }
            }

            "engine.seq_validate" => {
                let uri_opt = params.get("uri").and_then(|v| v.as_str()).map(str::to_string);
                let entity_opt = params
                    .get("entity")
                    .or_else(|| params.get("entity_id"))
                    .and_then(|v| v.as_u64())
                    .map(EntityId);
                let asset_and_uri = if let Some(uri) = uri_opt {
                    self.load_sequence_from_vfs(&uri).map(|a| (uri, a))
                } else {
                    let w = self.active_world();
                    let sid = entity_opt.or_else(|| {
                        w.entity_ids().iter().copied().find(|&id| {
                            w.hecs_entity(id)
                                .map(|e| w.ecs.get::<&engine_cinematics::SequencerComp>(e).is_ok())
                                .unwrap_or(false)
                        })
                    });
                    sid.and_then(|id| {
                        let e = w.hecs_entity(id)?;
                        let sc = w.ecs.get::<&engine_cinematics::SequencerComp>(e).ok()?;
                        let a = self.resolve_sequencer_asset(&sc)?;
                        Some((sc.sequence_uri.clone(), a))
                    })
                };
                match asset_and_uri {
                    Some((root_uri, asset)) => {
                        let rep = asset.validate(&root_uri, &|u| self.load_sequence_from_vfs(u));
                        Ok(serde_json::to_value(rep).unwrap_or_default())
                    }
                    None => Err((-32602, "No sequence URI or SequencerComp found to validate".into())),
                }
            }

            "engine.state_graph" => {
                let world = self.play_world.as_ref().unwrap_or(&self.state.world);
                let sg = engine_scene::verifier::build_scene_state_graph_with_vfs(
                    world,
                    &mut self.state.assets,
                    Some(self.project.vfs.as_ref()),
                );
                Ok(serde_json::to_value(sg).unwrap_or_default())
            }

            "engine.verify_scene" => (|| {
                let cfg: engine_scene::verifier::VerificationConfig = if params.is_null() {
                    Default::default()
                } else {
                    serde_json::from_value(params)
                        .map_err(|e| (-32602, format!("Invalid verify_scene params: {e}")))?
                };
                let world = self.play_world.as_ref().unwrap_or(&self.state.world);
                let report = engine_scene::verifier::verify_scene_with_vfs(
                    world,
                    &mut self.state.assets,
                    Some(self.project.vfs.as_ref()),
                    &cfg,
                );
                Ok(serde_json::to_value(report).unwrap_or_default())
            })(),

            "engine.scene_validate" => {
                let cfg = engine_scene::verifier::VerificationConfig {
                    checks: engine_scene::verifier::VerifyCheckKind::INTEGRITY_ONLY.to_vec(),
                    ..Default::default()
                };
                let world = self.play_world.as_ref().unwrap_or(&self.state.world);
                let report = engine_scene::verifier::verify_scene_with_vfs(
                    world,
                    &mut self.state.assets,
                    Some(self.project.vfs.as_ref()),
                    &cfg,
                );
                Ok(serde_json::json!({
                    "valid": report.passed,
                    "scene": world.meta.name,
                    "entities": report.total_entities,
                    "splats": report.total_splats,
                    "report": report,
                }))
            }

            "engine.layout_solve" => (|| {
                #[derive(serde::Deserialize)]
                struct LayoutSolveReq {
                    constraints: Vec<engine_scene::layout_solver::SpatialConstraint>,
                    #[serde(default)]
                    locked_entities: Vec<u64>,
                    #[serde(default = "def_iters")]
                    max_iterations: usize,
                }
                fn def_iters() -> usize {
                    8
                }
                let req: LayoutSolveReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid layout_solve params: {e}")))?;
                let mut locked: std::collections::HashSet<EntityId> =
                    req.locked_entities.into_iter().map(EntityId).collect();
                for lid in self.active_locked_entities() {
                    locked.insert(EntityId(lid));
                }
                let out = {
                    let world = self.play_world.as_ref().unwrap_or(&self.state.world);
                    engine_scene::layout_solver::solve_spatial_constraints(
                        world,
                        &mut self.state.assets,
                        &req.constraints,
                        &locked,
                        req.max_iterations,
                    )
                };
                let applied_count = out.patches.len();
                if !out.patches.is_empty() {
                    let cmds: Vec<EngineCommand> = out
                        .patches
                        .into_iter()
                        .map(|(eid, patch)| EngineCommand::PatchEntity { id: eid, patch })
                        .collect();
                    let policy = self.active_execution_policy(false, false);
                    self.execute_batch_with_policy(
                        device,
                        queue,
                        CommandSource::Rpc,
                        "Layout Solve",
                        cmds,
                        &policy,
                    )
                    .map_err(|e| (-32000, e))?;
                }
                Ok(serde_json::json!({
                    "applied_patches": applied_count,
                    "report": out.report,
                }))
            })(),

            "engine.inspect_entity_sheet" => (|| {
                self.flush_pending_gpu_state(device, queue);
                #[derive(serde::Deserialize)]
                struct SheetReq {
                    entity: serde_json::Value,
                    out: PathBuf,
                    #[serde(default = "def_tw")]
                    tile_width: u32,
                    #[serde(default = "def_th")]
                    tile_height: u32,
                }
                fn def_tw() -> u32 { 320 }
                fn def_th() -> u32 { 240 }
                let req: SheetReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid inspect_entity_sheet params: {e}")))?;
                let default_res = self.active_world().meta.default_res;
                let target_id = if let Some(id) = req.entity.as_u64() {
                    Some(EntityId(id))
                } else if let Some(name) = req.entity.as_str() {
                    if let Ok(id) = name.parse::<u64>() {
                        Some(EntityId(id))
                    } else {
                        engine_scene::layout_solver::EntityRef::Name(name.to_string())
                            .resolve(self.active_world())
                    }
                } else {
                    None
                };
                let (label, bmin, bmax) = if let Some(eid) = target_id {
                    let world = self.play_world.as_ref().unwrap_or(&self.state.world);
                    let name = world
                        .hecs_entity(eid)
                        .and_then(|e| {
                            world
                                .ecs
                                .get::<&engine_ecs::components::Name>(e)
                                .ok()
                                .map(|n| n.0.clone())
                        })
                        .unwrap_or_else(|| format!("E{}", eid.0));
                    let (mn, mx, _) = engine_scene::layout_solver::compute_entity_world_aabb(
                        world,
                        &mut self.state.assets,
                        eid,
                        default_res,
                    )
                    .ok_or_else(|| (-32602, format!("Entity #{} has no spatial bounds", eid.0)))?;
                    (name.to_ascii_uppercase(), mn, mx)
                } else {
                    return Err((-32602, "Target entity not found".into()));
                };
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let (sw, sh) = engine_render::observability::render_labeled_multiview_sheet(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.pool_splats_cpu,
                    bmin,
                    bmax,
                    &label,
                    &eff_settings,
                    req.tile_width,
                    req.tile_height,
                    self.elapsed_anim,
                    &req.out,
                )
                .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "output": req.out.display().to_string(),
                    "entity": label,
                    "bounds_min": bmin.to_array(),
                    "bounds_max": bmax.to_array(),
                    "width": sw,
                    "height": sh,
                }))
            })(),

            "engine.inspect_id_map" => (|| {
                self.flush_pending_gpu_state(device, queue);
                #[derive(serde::Deserialize)]
                struct IdMapReq {
                    out: PathBuf,
                    #[serde(default = "def_w")]
                    width: u32,
                    #[serde(default = "def_h")]
                    height: u32,
                }
                fn def_w() -> u32 { 640 }
                fn def_h() -> u32 { 360 }
                let req: IdMapReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid inspect_id_map params: {e}")))?;
                let default_res = self.active_world().meta.default_res;
                let eids: Vec<EntityId> = self.active_world().entity_ids().to_vec();
                let mut entities: Vec<(u64, String, glam::Vec3, glam::Vec3)> = Vec::new();
                {
                    let world = self.play_world.as_ref().unwrap_or(&self.state.world);
                    for eid in eids {
                        let Some((mn, mx, _)) = engine_scene::layout_solver::compute_entity_world_aabb(
                            world,
                            &mut self.state.assets,
                            eid,
                            default_res,
                        ) else {
                            continue;
                        };
                        let name = world
                            .hecs_entity(eid)
                            .and_then(|e| {
                                world
                                    .ecs
                                    .get::<&engine_ecs::components::Name>(e)
                                    .ok()
                                    .map(|n| n.0.clone())
                            })
                            .unwrap_or_else(|| format!("Entity_{}", eid.0));
                        entities.push((eid.0, name, mn, mx));
                    }
                }
                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let (rw, rh, legend) = engine_render::observability::render_entity_id_overlay_map(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    &entities,
                    req.width,
                    req.height,
                    self.elapsed_anim,
                    &req.out,
                )
                .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "output": req.out.display().to_string(),
                    "width": rw,
                    "height": rh,
                    "legend": legend,
                }))
            })(),

            "engine.inspect_health" => {
                self.flush_pending_gpu_state(device, queue);
                let width = params.get("width").and_then(|v| v.as_u64()).unwrap_or(480) as u32;
                let height = params.get("height").and_then(|v| v.as_u64()).unwrap_or(270) as u32;
                let eff_cam = self.effective_camera();
                let mut eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let eff_scale = eff_settings.effective_pixel_scale();
                self.renderer.ensure_virtual_size(
                    device,
                    width.max(96),
                    height.max(64),
                    eff_scale,
                );
                eff_settings.debug_view = engine_render::settings::DebugView::Final;
                let (rw, rh, final_rgba) = self.renderer.render_frame_to_rgba8(
                    device,
                    queue,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    self.elapsed_anim,
                    eff_scale,
                );
                eff_settings.debug_view = engine_render::settings::DebugView::NanInfDetector;
                let (_, _, nan_rgba) = self.renderer.render_frame_to_rgba8(
                    device,
                    queue,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    self.elapsed_anim,
                    eff_settings.pixel_scale,
                );
                let report = engine_render::observability::analyze_rgba_render_health(
                    rw,
                    rh,
                    &final_rgba,
                    Some(&nan_rgba),
                );
                Ok(serde_json::to_value(report).unwrap_or_default())
            }

            "engine.ptc_run" => (|| {
                #[derive(serde::Deserialize)]
                struct PtcReq {
                    script: String,
                    #[serde(default)]
                    dry_run: bool,
                    #[serde(default)]
                    max_spawns: Option<usize>,
                    #[serde(default)]
                    instruction_budget: Option<usize>,
                }
                let req: PtcReq = serde_json::from_value(params)
                    .map_err(|e| (-32602, format!("Invalid engine.ptc_run params: {e}")))?;
                let mut limits = crate::script_shim::PtcLimits::default();
                if let Some(ms) = req.max_spawns {
                    limits.max_spawns = ms;
                }
                if let Some(ib) = req.instruction_budget {
                    limits.instruction_budget = ib;
                }
                let policy = self.active_execution_policy(req.dry_run, false);
                let (out, dirty) = crate::harness_bridge::execute_ptc_on_state(
                    &mut self.bus,
                    &mut self.state,
                    Some(self.project.vfs.as_ref()),
                    &policy,
                    &req.script,
                    limits,
                )
                .map_err(|e| (-32000, e))?;
                if !req.dry_run && !dirty.is_empty() {
                    let _ = self.reconcile_dirty(device, queue, dirty);
                }
                Ok(serde_json::json!({
                    "dry_run": req.dry_run,
                    "return_value": out.return_value,
                    "logs": out.logs,
                    "ops_executed": out.ops_executed,
                    "spawned_ids": out.spawned_ids,
                    "patched_ids": out.patched_ids,
                    "deleted_ids": out.deleted_ids,
                    "instructions_used": out.instructions_used,
                }))
            })(),

            "engine.tool_search" => {
                let query = params.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let domain = params.get("domain").and_then(|v| v.as_str());
                let limit = params.get("limit").and_then(|v| v.as_u64()).unwrap_or(12) as usize;
                let reg = engine_command::ToolRegistry::builtin();
                Ok(reg.search(query, domain, limit))
            }

            "engine.tool_describe" => (|| {
                let kind = params
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required 'kind' field".to_string()))?;
                let name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required 'name' field".to_string()))?;
                let reg = engine_command::ToolRegistry::builtin();
                reg.describe(kind, name)
                    .map_err(|d| (-32602, d.to_tagged_string()))
            })(),

            "engine.harness_monitor" => {
                let limit = params.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
                let (eff_scope, wf_hint) = self.effective_agent_scope();
                Ok(serde_json::json!({
                    "active_scope": self.active_scope,
                    "effective_scope": eff_scope,
                    "workflow_gate_hint": wf_hint,
                    "workspace_root": self.harness_workspace_root().display().to_string(),
                    "scene_name": self.state.world.meta.name,
                    "entity_count": self.state.world.entity_count(),
                    "locked_entities": self.active_locked_entities().into_iter().collect::<Vec<_>>(),
                    "stats": self.harness_monitor.stats(),
                    "recent_events": self.harness_monitor.recent(limit),
                }))
            }

            "engine.harness_set_scope" => (|| {
                let raw = params
                    .get("scope")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required 'scope' field".to_string()))?;
                let scope = engine_command::CapabilityScope::parse_str(raw).ok_or_else(|| {
                    (
                        -32602,
                        format!(
                            "Invalid scope '{raw}'. Valid: read_only, scene_author, script_author, full_control"
                        ),
                    )
                })?;
                let prev = self.active_scope;
                self.active_scope = scope;
                let (eff_scope, wf_hint) = self.effective_agent_scope();
                Ok(serde_json::json!({
                    "previous_scope": prev,
                    "active_scope": self.active_scope,
                    "effective_scope": eff_scope,
                    "workflow_gate_hint": wf_hint,
                }))
            })(),

            "engine.harness_focus_entity" => (|| {
                let eid_num = params
                    .get("entity_id")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| (-32602, "Missing required 'entity_id' field".to_string()))?;
                let frame_camera = params
                    .get("frame_camera")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let eid = EntityId(eid_num);
                let hecs_ent = self.active_world().hecs_entity(eid).ok_or_else(|| {
                    (-32602, format!("Entity #{eid_num} does not exist in active world"))
                })?;
                let world_pos = self
                    .active_world()
                    .ecs
                    .get::<&engine_ecs::components::GlobalTransform>(hecs_ent)
                    .ok()
                    .map(|g| g.0.w_axis.truncate().to_array())
                    .unwrap_or([0.0, 0.0, 0.0]);
                let name = self
                    .active_world()
                    .ecs
                    .get::<&engine_ecs::components::Name>(hecs_ent)
                    .ok()
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|| format!("Entity_{eid_num}"));
                self.pending_editor_select_entity = Some(eid);
                if frame_camera {
                    let _ = self.execute_command(
                        device,
                        queue,
                        CommandSource::Ui,
                        EngineCommand::SetCamera {
                            patch: engine_command::command::CameraPatch {
                                target: Some(world_pos),
                                ..Default::default()
                            },
                        },
                        None,
                    );
                }
                Ok(serde_json::json!({
                    "focused": true,
                    "entity_id": eid_num,
                    "entity_name": name,
                    "world_pos": world_pos,
                    "framed_camera": frame_camera,
                }))
            })(),

            "engine.harness_workflow" => {
                self.handle_harness_workflow_rpc(device, queue, params)
            }

            "engine.render_debug_sheet" => (|| {
                let preset_name = params
                    .get("preset")
                    .and_then(|v| v.as_str())
                    .unwrap_or("lighting");
                let preset = engine_render::observability::DebugSheetPreset::from_name(preset_name)
                    .ok_or_else(|| {
                        (
                            -32602,
                            format!(
                                "Unknown debug sheet preset '{preset_name}'. Valid: lighting, gi, material"
                            ),
                        )
                    })?;
                let out_str = params
                    .get("out")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required 'out' PNG path".to_string()))?;
                let tile_w = params.get("tile_w").and_then(|v| v.as_u64()).unwrap_or(320) as u32;
                let tile_h = params.get("tile_h").and_then(|v| v.as_u64()).unwrap_or(180) as u32;
                self.flush_pending_gpu_state(device, queue);
                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let out_path = PathBuf::from(out_str);
                let (sw, sh, tiles) = engine_render::observability::render_debug_contact_sheet(
                    device,
                    queue,
                    &mut self.renderer,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    preset,
                    tile_w,
                    tile_h,
                    self.elapsed_anim,
                    &out_path,
                )
                .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "preset": preset_name,
                    "output": out_path.display().to_string(),
                    "width": sw,
                    "height": sh,
                    "tiles": tiles,
                }))
            })(),

            "engine.lighting_lookdev_rig" => (|| {
                let action = params
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("status");
                match action {
                    "spawn" => {
                        let target = params.get("target_entity").and_then(|v| v.as_str());
                        let radius = params
                            .get("radius")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.32) as f32;
                        self.spawn_lookdev_calibration_rig(device, queue, target, radius)
                            .map_err(|e| (-32000, e))
                    }
                    "remove" => self
                        .remove_lookdev_calibration_rig(device, queue)
                        .map_err(|e| (-32000, e)),
                    "status" => {
                        let count = crate::lighting_harness::count_lookdev_probes(&self.state.world);
                        Ok(serde_json::json!({
                            "ok": true,
                            "lookdev_probes_present": count,
                        }))
                    }
                    other => Err((
                        -32602,
                        format!("Invalid lookdev rig action '{other}'. Valid: spawn, remove, status"),
                    )),
                }
            })(),

            "engine.lighting_audit" => (|| {
                let mut cfg: engine_render::observability::LightingQcConfig = if params.is_object() {
                    serde_json::from_value(params.clone()).unwrap_or_default()
                } else {
                    Default::default()
                };
                // Auto-discover approved Color Script from active workflow if caller didn't pass one
                if cfg.color_script_path.is_none() {
                    let ws = self.harness_workspace_root();
                    if let Ok(Some(sess)) = engine_pipeline::HarnessSession::load_active(&ws) {
                        if let Some(ref wf) = sess.workflow {
                            let cs = wf
                                .artifacts_of_kind(engine_pipeline::ArtifactKind::ColorScript)
                                .into_iter()
                                .chain(wf.artifacts_of_kind(engine_pipeline::ArtifactKind::ReferenceImage))
                                .find_map(|(_, a)| a.path.clone());
                            cfg.color_script_path = cs;
                        }
                    }
                }
                let report = self
                    .run_lighting_qc(device, queue, &cfg)
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(report).map_err(|e| (-32000, e.to_string()))
            })(),

            "engine.lighting_rig_preset" => (|| {
                let ws = self.harness_workspace_root();
                let action = params
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("list");
                match action {
                    "list" => {
                        let rigs = engine_pipeline::list_light_rigs(&ws);
                        Ok(serde_json::json!({
                            "ok": true,
                            "dir": engine_pipeline::light_rigs_dir(&ws).display().to_string(),
                            "rigs": rigs,
                        }))
                    }
                    "save" => {
                        let id = params
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or("master_light_rig");
                        let name = params
                            .get("name")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or(id);
                        let desc = params
                            .get("description")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let tags: Vec<String> = params
                            .get("tags")
                            .and_then(|v| v.as_array())
                            .map(|a| {
                                a.iter()
                                    .filter_map(|v| v.as_str().map(str::to_string))
                                    .collect()
                            })
                            .unwrap_or_default();
                        let rig = engine_pipeline::extract_light_rig_from_world(
                            &self.state.world,
                            &self.state.settings,
                            id,
                            name,
                            desc,
                            tags,
                        );
                        let path = engine_pipeline::save_light_rig(&ws, &rig)
                            .map_err(|e| (-32000, e))?;
                        Ok(serde_json::json!({
                            "ok": true,
                            "path": path.display().to_string(),
                            "lights_saved": rig.lights.len(),
                            "rig": rig,
                        }))
                    }
                    "apply" => {
                        let id = params
                            .get("id")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| (-32602, "Missing required 'id' field".to_string()))?;
                        let rig = engine_pipeline::load_light_rig(&ws, id)
                            .map_err(|e| (-32000, e))?;
                        let cmds =
                            engine_pipeline::build_apply_light_rig_commands(&self.state.world, &rig);
                        let policy = self.active_execution_policy(false, false);
                        let rec = self
                            .execute_batch_with_policy(
                                device,
                                queue,
                                CommandSource::Agent,
                                format!("Apply Master Light Rig '{}'", rig.name),
                                cmds,
                                &policy,
                            )
                            .map_err(|e| (-32000, e))?;
                        Ok(serde_json::json!({
                            "ok": true,
                            "applied_id": rig.id,
                            "applied_name": rig.name,
                            "lights_applied": rig.lights.len(),
                            "receipt": rec,
                        }))
                    }
                    other => Err((
                        -32602,
                        format!("Invalid lighting_rig_preset action '{other}'. Valid: save, apply, list"),
                    )),
                }
            })(),

            "engine.color_scopes" => (|| {
                let out_str = params
                    .get("out")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| (-32602, "Missing required 'out' PNG path".to_string()))?;
                let width = params.get("width").and_then(|v| v.as_u64()).unwrap_or(640) as u32;
                let height = params.get("height").and_then(|v| v.as_u64()).unwrap_or(360) as u32;
                let out_path = PathBuf::from(out_str);
                let (sw, sh, telemetry) = self
                    .capture_color_scopes(device, queue, width, height, &out_path)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "path": out_path.display().to_string(),
                    "width": sw,
                    "height": sh,
                    "telemetry": telemetry,
                }))
            })(),

            "engine.color_grading_audit" => (|| {
                let mut cfg: engine_render::observability::ColorGradingQcConfig = if params.is_object() {
                    serde_json::from_value(params.clone()).unwrap_or_default()
                } else {
                    Default::default()
                };
                let width = params.get("width").and_then(|v| v.as_u64()).unwrap_or(480) as u32;
                let height = params.get("height").and_then(|v| v.as_u64()).unwrap_or(270) as u32;
                if cfg.ref_still_path.is_none() {
                    let ws = self.harness_workspace_root();
                    if let Ok(Some(sess)) = engine_pipeline::HarnessSession::load_active(&ws) {
                        if let Some(ref wf) = sess.workflow {
                            cfg.ref_still_path = wf
                                .artifacts_of_kind(engine_pipeline::ArtifactKind::ReferenceImage)
                                .into_iter()
                                .chain(wf.artifacts_of_kind(engine_pipeline::ArtifactKind::ColorScript))
                                .find_map(|(_, a)| a.path.clone());
                        }
                    }
                }
                let report = self
                    .run_color_grading_qc(device, queue, width, height, &cfg)
                    .map_err(|e| (-32000, e))?;
                serde_json::to_value(report).map_err(|e| (-32000, e.to_string()))
            })(),

            "engine.color_lut" => (|| {
                let action = params
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("inspect");
                let ws_root = self.project.vfs.project_root().map(std::path::Path::to_path_buf);
                match action {
                    "import" => {
                        let path = params
                            .get("path")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .ok_or_else(|| (-32602, "Missing required 'path' to .cube file".to_string()))?;
                        let lut = crate::grading_harness::load_cube_lut_from_uri(
                            ws_root.as_deref(),
                            Some(self.project.vfs.as_ref()),
                            path,
                        )
                        .map_err(|e| (-32000, e))?;
                        let intensity = params
                            .get("intensity")
                            .and_then(|v| v.as_f64())
                            .map(|v| (v as f32).clamp(0.0, 1.0))
                            .unwrap_or(1.0);
                        let domain = params
                            .get("domain")
                            .and_then(|v| v.as_str())
                            .and_then(engine_render_config::render_settings::CustomLutDomain::parse_str)
                            .unwrap_or(self.state.settings.color.custom_lut_domain);

                        let mut color = self.state.settings.color.clone();
                        color.custom_lut_uri = path.to_string();
                        color.custom_lut_intensity = intensity;
                        color.custom_lut_domain = domain;
                        let policy = self.active_execution_policy(false, false);
                        let _ = self
                            .execute_command_with_policy(
                                device,
                                queue,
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
                            .map_err(|e| (-32000, e))?;
                        self.renderer.set_external_cube_lut(queue, path, Some(&lut));
                        Ok(serde_json::json!({
                            "ok": true,
                            "action": "import",
                            "path": path,
                            "title": lut.title,
                            "size": lut.size,
                            "intensity": intensity,
                            "domain": domain,
                        }))
                    }
                    "clear" => {
                        let mut color = self.state.settings.color.clone();
                        color.custom_lut_uri.clear();
                        let policy = self.active_execution_policy(false, false);
                        let _ = self
                            .execute_command_with_policy(
                                device,
                                queue,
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
                            .map_err(|e| (-32000, e))?;
                        self.renderer.set_external_cube_lut(queue, "", None);
                        Ok(serde_json::json!({
                            "ok": true,
                            "action": "clear",
                        }))
                    }
                    "export" => {
                        let out_str = params
                            .get("path")
                            .or_else(|| params.get("out"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .ok_or_else(|| (-32602, "Missing required 'path' for .cube export".to_string()))?;
                        let title = params
                            .get("title")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or("SplaX_DI_Grade_33");
                        let saved = self
                            .export_current_grade_cube_lut(title, std::path::Path::new(out_str))
                            .map_err(|e| (-32000, e))?;
                        Ok(serde_json::json!({
                            "ok": true,
                            "action": "export",
                            "path": saved.display().to_string(),
                            "title": title,
                            "size": engine_render::cube_lut::EXPORT_CUBE_LUT_DIM,
                        }))
                    }
                    "inspect" => {
                        let path = params
                            .get("path")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or(&self.state.settings.color.custom_lut_uri);
                        if path.is_empty() {
                            return Ok(serde_json::json!({
                                "ok": true,
                                "active": false,
                                "custom_lut_uri": "",
                                "intensity": self.state.settings.color.custom_lut_intensity,
                                "domain": self.state.settings.color.custom_lut_domain,
                            }));
                        }
                        let lut = crate::grading_harness::load_cube_lut_from_uri(
                            ws_root.as_deref(),
                            Some(self.project.vfs.as_ref()),
                            path,
                        )
                        .map_err(|e| (-32000, e))?;
                        Ok(serde_json::json!({
                            "ok": true,
                            "active": path == self.state.settings.color.custom_lut_uri,
                            "path": path,
                            "title": lut.title,
                            "size": lut.size,
                            "domain_min": lut.domain_min,
                            "domain_max": lut.domain_max,
                            "entries": lut.data.len(),
                            "intensity": self.state.settings.color.custom_lut_intensity,
                            "domain": self.state.settings.color.custom_lut_domain,
                        }))
                    }
                    other => Err((
                        -32602,
                        format!("Invalid color_lut action '{other}'. Valid: import, clear, export, inspect"),
                    )),
                }
            })(),

            "engine.color_look_preset" => (|| {
                let ws = self.harness_workspace_root();
                let action = params
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("list");
                match action {
                    "list" => {
                        let looks = engine_pipeline::list_color_looks(&ws);
                        Ok(serde_json::json!({
                            "ok": true,
                            "dir": engine_pipeline::color_looks_dir(&ws).display().to_string(),
                            "looks": looks,
                        }))
                    }
                    "save" => {
                        let id = params
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or("show_look");
                        let name = params
                            .get("name")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or(id);
                        let desc = params
                            .get("description")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let include_opt = params
                            .get("include_optical_finishing")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true);
                        let cube_path = params
                            .get("exported_cube_path")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                        let tags: Vec<String> = params
                            .get("tags")
                            .and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                            .unwrap_or_default();
                        let look = engine_pipeline::extract_color_look_from_settings(
                            &self.state.settings,
                            id,
                            name,
                            desc,
                            include_opt,
                            cube_path,
                            tags,
                        );
                        let path = engine_pipeline::save_color_look(&ws, &look)
                            .map_err(|e| (-32000, e))?;
                        Ok(serde_json::json!({
                            "ok": true,
                            "path": path.display().to_string(),
                            "look": look,
                        }))
                    }
                    "apply" => {
                        let id = params
                            .get("id")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| (-32602, "Missing required 'id' field".to_string()))?;
                        let look = engine_pipeline::load_color_look(&ws, id)
                            .map_err(|e| (-32000, e))?;
                        let cmd = engine_pipeline::build_apply_color_look_command(&look);
                        let policy = self.active_execution_policy(false, false);
                        let rec = self
                            .execute_command_with_policy(
                                device,
                                queue,
                                CommandSource::Agent,
                                cmd,
                                None,
                                &policy,
                            )
                            .map_err(|e| (-32000, e))?;
                        let eff = self.effective_render_settings();
                        self.sync_external_cube_lut_from_settings(queue, &eff);
                        Ok(serde_json::json!({
                            "ok": true,
                            "applied_id": look.id,
                            "applied_name": look.name,
                            "command_id": rec.command_id,
                        }))
                    }
                    other => Err((
                        -32602,
                        format!("Invalid color_look_preset action '{other}'. Valid: save, apply, list"),
                    )),
                }
            })(),

            _ => return None,
        };
        Some(res)
    }

    fn handle_harness_workflow_rpc(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, (i32, String)> {
        let ws = self.harness_workspace_root();
        let action = params
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("status");

        match action {
            "list_templates" => {
                let templates = engine_pipeline::discover_workflow_templates(&ws);
                let active_sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .ok()
                    .flatten();
                let active_summary = active_sess.as_ref().map(|s| {
                    serde_json::json!({
                        "run_id": s.spec.run_id,
                        "goal": s.spec.goal,
                        "template_id": s.workflow.as_ref().map(|w| w.template_id.clone()),
                        "current_node_id": s.workflow.as_ref().map(|w| w.current_node_id.clone()),
                        "completed": s.workflow.as_ref().map(|w| w.completed).unwrap_or(false),
                    })
                });
                Ok(serde_json::json!({
                    "workspace_root": ws.display().to_string(),
                    "workflows_dir": engine_pipeline::workflows_dir(&ws).display().to_string(),
                    "templates": templates,
                    "active_run": active_summary,
                }))
            }

            "status" => {
                let sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?;
                let (eff_scope, wf_hint) = self.effective_agent_scope();
                Ok(serde_json::json!({
                    "workspace_root": ws.display().to_string(),
                    "active_scope": self.active_scope,
                    "effective_scope": eff_scope,
                    "workflow_gate_hint": wf_hint,
                    "session": sess,
                }))
            }

            "init" => {
                let template_id = params
                    .get("template")
                    .and_then(|v| v.as_str())
                    .unwrap_or("modeling_strict");
                let goal = params
                    .get("goal")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if goal.is_empty() {
                    return Err((-32602, "Missing required non-empty 'goal' field".into()));
                }
                let tpl = engine_pipeline::find_workflow_template(&ws, template_id).ok_or_else(
                    || {
                        let avail: Vec<String> = engine_pipeline::discover_workflow_templates(&ws)
                            .into_iter()
                            .map(|t| t.id)
                            .collect();
                        (
                            -32602,
                            format!(
                                "Unknown workflow template '{template_id}'. Available: {}",
                                avail.join(", ")
                            ),
                        )
                    },
                )?;
                #[cfg(not(target_arch = "wasm32"))]
                let default_run_id = format!(
                    "wf_{}",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0)
                );
                #[cfg(target_arch = "wasm32")]
                let default_run_id = "wf_run".to_string();

                let run_id = params
                    .get("run_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
                    .unwrap_or(default_run_id);
                let mut sess = engine_pipeline::HarnessSession::new_with_workflow(run_id, goal, tpl);
                if let Some(style) = params.get("style").and_then(|v| v.as_str()) {
                    if !style.trim().is_empty() {
                        sess.spec.style_preset = style.to_string();
                    }
                }
                if let Some(reqs) = params.get("requirements").and_then(|v| v.as_array()) {
                    for (idx, r) in reqs.iter().enumerate() {
                        if let Some(desc) = r.as_str() {
                            if !desc.trim().is_empty() {
                                sess.add_requirement(
                                    format!("req_{:02}", idx + 1),
                                    desc.trim(),
                                    Vec::new(),
                                );
                            }
                        }
                    }
                }
                let saved = sess
                    .save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "session_path": saved.display().to_string(),
                    "effective_scope": sess.effective_scope(self.active_scope),
                    "session": sess,
                }))
            }

            "add_requirement" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let desc = params
                    .get("description")
                    .or_else(|| params.get("text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if desc.is_empty() {
                    return Err((-32602, "Requirement description must not be empty".into()));
                }
                let id = params
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("req_{:02}", sess.spec.requirements.len() + 1));
                sess.add_requirement(id, desc, Vec::new());
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({ "ok": true, "session": sess }))
            }

            "attach_artifact" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let kind_str = params
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("reference_image");
                let kind = engine_pipeline::ArtifactKind::parse_str(kind_str).ok_or_else(|| {
                    (-32602, format!("Invalid artifact kind '{kind_str}'"))
                })?;
                let title = params
                    .get("title")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| kind.label())
                    .to_string();
                let node_id = params.get("node").and_then(|v| v.as_str());
                let inline_text = params
                    .get("text")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                let actor = params
                    .get("actor")
                    .and_then(|v| v.as_str())
                    .unwrap_or("harness");
                let capture_vp = params
                    .get("capture_viewport")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let capture_pass = params
                    .get("capture_pass")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_ascii_lowercase());

                let mut path_opt = params
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                if capture_vp || capture_pass.is_some() {
                    let art_dir = engine_pipeline::run_artifacts_dir(&ws, &sess.spec.run_id);
                    let _ = std::fs::create_dir_all(&art_dir);
                    let seq = sess
                        .workflow
                        .as_ref()
                        .map(|w| w.next_artifact_seq)
                        .unwrap_or(1);
                    let mode_tag = capture_pass.as_deref().unwrap_or("final");
                    let out_path = art_dir.join(format!("capture_{mode_tag}_{seq:04}.png"));
                    match mode_tag {
                        "lighting_aov_sheet" | "aov" => {
                            let _ = self.handle_rpc_extension(
                                device,
                                queue,
                                "engine.render_debug_sheet",
                                serde_json::json!({
                                    "preset": "lighting",
                                    "out": out_path.display().to_string(),
                                    "tile_w": 320,
                                    "tile_h": 180
                                }),
                            ).transpose()?;
                        }
                        "lighting_only" | "clay" => {
                            let _ = self.handle_rpc_inner(
                                device,
                                queue,
                                "engine.render_shot",
                                serde_json::json!({
                                    "out": out_path.display().to_string(),
                                    "scale": 1,
                                    "pass": "lighting_only"
                                }),
                            )?;
                        }
                        "false_color" | "ev" => {
                            let _ = self.handle_rpc_inner(
                                device,
                                queue,
                                "engine.render_shot",
                                serde_json::json!({
                                    "out": out_path.display().to_string(),
                                    "scale": 1,
                                    "pass": "false_color_exposure"
                                }),
                            )?;
                        }
                        "scopes_sheet" | "scopes" | "video_scopes" => {
                            let _ = self
                                .capture_color_scopes(device, queue, 640, 360, &out_path)
                                .map_err(|e| (-32000, e))?;
                        }
                        _ => {
                            let _ = self.handle_rpc_inner(
                                device,
                                queue,
                                "engine.render_shot",
                                serde_json::json!({ "out": out_path.display().to_string(), "scale": 1 }),
                            )?;
                        }
                    }
                    path_opt = Some(out_path.display().to_string());
                }

                let wf = sess.workflow.as_mut().ok_or_else(|| {
                    (-32000, "Active session has no WorkflowRun attached".to_string())
                })?;
                let art = wf
                    .attach_artifact(node_id, kind, title, path_opt, inline_text, actor)
                    .map_err(|e| (-32602, e))?;
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "artifact": art,
                    "session": sess,
                }))
            }

            "approve_node" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let node_id = params.get("node").and_then(|v| v.as_str());
                let approved = params
                    .get("approved")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let actor = params
                    .get("actor")
                    .and_then(|v| v.as_str())
                    .unwrap_or("director");
                let note = params.get("note").and_then(|v| v.as_str());
                let wf = sess.workflow.as_mut().ok_or_else(|| {
                    (-32000, "Active session has no WorkflowRun attached".to_string())
                })?;
                wf.approve_node(node_id, approved, actor, note)
                    .map_err(|e| (-32602, e))?;
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "session": sess,
                }))
            }

            "advance" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let actor = params
                    .get("actor")
                    .and_then(|v| v.as_str())
                    .unwrap_or("harness");
                let note = params.get("note").and_then(|v| v.as_str());
                let auto_approve = params
                    .get("approve")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

                let current_node = sess
                    .workflow
                    .as_ref()
                    .and_then(|w| w.current_node().cloned())
                    .ok_or_else(|| {
                        (-32000, "Active session has no WorkflowRun node".to_string())
                    })?;

                if auto_approve {
                    if let Some(ref mut wf) = sess.workflow {
                        let _ = wf.approve_node(Some(&current_node.id), true, actor, note);
                    }
                }

                // If leaving ExecutionStage, auto-save a durable checkpoint!
                if current_node.kind == engine_pipeline::WorkflowNodeKind::ExecutionStage {
                    let ckpt_name = format!(
                        "wf_{}_submit_{}",
                        current_node.id,
                        sess.history.len() + 1
                    );
                    let doc = SceneDoc::from_world(self.active_world());
                    let _ = engine_pipeline::save_checkpoint_scene(
                        &ws,
                        &sess.spec.run_id,
                        &ckpt_name,
                        &doc,
                    );
                    if let Some(ref mut wf) = sess.workflow {
                        if let Some(st) = wf.node_states.get_mut(&current_node.id) {
                            st.last_checkpoint = Some(ckpt_name.clone());
                        }
                    }
                }

                // Run live deterministic sensors if at a VerificationGate!
                let mut verify_report = None;
                let mut render_health_ok = None;
                let mut script_check_ok = None;
                let mut lighting_qc_report = None;
                let mut lighting_qc_passed = None;
                let mut lighting_qc_issues: Vec<String> = Vec::new();
                let mut grading_qc_report = None;
                let mut grading_qc_passed = None;
                let mut grading_qc_issues: Vec<String> = Vec::new();
                let lookdev_probes_present =
                    Some(crate::lighting_harness::count_lookdev_probes(&self.state.world));

                if current_node.kind == engine_pipeline::WorkflowNodeKind::VerificationGate {
                    if current_node.exit_gate.require_lighting_qc {
                        let color_script_path = sess.workflow.as_ref().and_then(|wf| {
                            wf.artifacts_of_kind(engine_pipeline::ArtifactKind::ColorScript)
                                .into_iter()
                                .chain(wf.artifacts_of_kind(engine_pipeline::ArtifactKind::ReferenceImage))
                                .find_map(|(_, a)| a.path.clone())
                        });
                        let lcfg = engine_render::observability::LightingQcConfig {
                            color_script_path,
                            require_lookdev_removed: current_node.exit_gate.require_lookdev_removed,
                            ..Default::default()
                        };
                        let lrep = self
                            .run_lighting_qc(device, queue, &lcfg)
                            .map_err(|e| (-32000, e))?;
                        lighting_qc_passed = Some(lrep.passed);
                        lighting_qc_issues = lrep.hard_errors.clone();

                        // Auto-capture Dailies visual review package (3x3 Lighting AOV + Clay + Before/After Diff)
                        let before_path = sess.workflow.as_ref().and_then(|wf| {
                            wf.artifacts_of_kind(engine_pipeline::ArtifactKind::ViewportCapture)
                                .into_iter()
                                .find_map(|(_, a)| a.path.as_deref().map(PathBuf::from))
                        });
                        let art_dir = engine_pipeline::run_artifacts_dir(&ws, &sess.spec.run_id);
                        let seq = sess
                            .workflow
                            .as_ref()
                            .map(|w| w.next_artifact_seq)
                            .unwrap_or(1);
                        if let Ok(dailies) = self.capture_dailies_package(
                            device,
                            queue,
                            &art_dir,
                            seq,
                            before_path.as_deref(),
                        ) {
                            if let Some(ref mut wf) = sess.workflow {
                                let _ = wf.attach_artifact(
                                    Some(&current_node.id),
                                    engine_pipeline::ArtifactKind::LightingAovSheet,
                                    "Dailies 3x3 Lighting AOV (incl. FalseColor EV)",
                                    Some(dailies.aov_sheet_path.display().to_string()),
                                    None,
                                    "lighting_qc",
                                );
                                let _ = wf.attach_artifact(
                                    Some(&current_node.id),
                                    engine_pipeline::ArtifactKind::ClayPass,
                                    "Dailies Clay (LightingOnly)",
                                    Some(dailies.clay_pass_path.display().to_string()),
                                    None,
                                    "lighting_qc",
                                );
                                if let Some(diff_p) = dailies.before_after_diff_path {
                                    let _ = wf.attach_artifact(
                                        Some(&current_node.id),
                                        engine_pipeline::ArtifactKind::BeforeAfterDiff,
                                        "Before | After | Diff Triptych",
                                        Some(diff_p.display().to_string()),
                                        None,
                                        "lighting_qc",
                                    );
                                }
                            }
                        }
                        lighting_qc_report = Some(lrep);
                    }

                    if current_node.exit_gate.require_grading_qc {
                        let ref_still_path = sess.workflow.as_ref().and_then(|wf| {
                            wf.artifacts_of_kind(engine_pipeline::ArtifactKind::ReferenceImage)
                                .into_iter()
                                .chain(wf.artifacts_of_kind(engine_pipeline::ArtifactKind::ColorScript))
                                .find_map(|(_, a)| a.path.clone())
                        });
                        let gcfg = engine_render::observability::ColorGradingQcConfig {
                            ref_still_path,
                            ..Default::default()
                        };
                        let grep = self
                            .run_color_grading_qc(device, queue, 480, 270, &gcfg)
                            .map_err(|e| (-32000, e))?;
                        grading_qc_passed = Some(grep.passed);
                        grading_qc_issues = grep.hard_errors.clone();

                        // Auto-capture Client Screening Package (4-Panel Video Scopes + Before/After Diff)
                        let before_path = sess.workflow.as_ref().and_then(|wf| {
                            wf.artifacts_of_kind(engine_pipeline::ArtifactKind::ViewportCapture)
                                .into_iter()
                                .find_map(|(_, a)| a.path.as_deref().map(PathBuf::from))
                        });
                        let art_dir = engine_pipeline::run_artifacts_dir(&ws, &sess.spec.run_id);
                        let seq = sess
                            .workflow
                            .as_ref()
                            .map(|w| w.next_artifact_seq)
                            .unwrap_or(1);
                        if let Ok(screen) = self.capture_grading_screening_package(
                            device,
                            queue,
                            &art_dir,
                            seq,
                            before_path.as_deref(),
                        ) {
                            if let Some(ref mut wf) = sess.workflow {
                                let _ = wf.attach_artifact(
                                    Some(&current_node.id),
                                    engine_pipeline::ArtifactKind::ScopesSheet,
                                    "Screening 4-Panel Video Scopes",
                                    Some(screen.scopes_sheet_path.display().to_string()),
                                    None,
                                    "grading_qc",
                                );
                                if let Some(diff_p) = screen.before_after_diff_path {
                                    let _ = wf.attach_artifact(
                                        Some(&current_node.id),
                                        engine_pipeline::ArtifactKind::BeforeAfterDiff,
                                        "Before (Ungraded) | After (Graded) | Diff",
                                        Some(diff_p.display().to_string()),
                                        None,
                                        "grading_qc",
                                    );
                                }
                            }
                        }
                        grading_qc_report = Some(grep);
                    }

                    let needs_scene_verifier = !current_node.exit_gate.verify_checks.is_empty()
                        || current_node.exit_gate.min_verify_score.is_some()
                        || current_node.exit_gate.require_zero_errors;
                    if needs_scene_verifier {
                        let checks = if current_node.exit_gate.verify_checks.is_empty() {
                            engine_scene::verifier::VerifyCheckKind::DEFAULT_FAST.to_vec()
                        } else {
                            current_node.exit_gate.verify_checks.clone()
                        };
                        let cfg = engine_scene::verifier::VerificationConfig {
                            checks,
                            ..Default::default()
                        };
                        let vfs_ref = self.project.vfs.as_ref();
                        let rep = engine_scene::verifier::verify_scene_with_vfs(
                            &self.state.world,
                            &mut self.state.assets,
                            Some(vfs_ref),
                            &cfg,
                        );
                        let ckpt_label = format!("wf_verify_{}", sess.history.len() + 1);
                        let _ = sess.record_verification_and_guard(
                            &ckpt_label,
                            rep.clone(),
                            None,
                            note.unwrap_or("Workflow verification gate"),
                            5.0,
                        );
                        verify_report = Some(rep);
                    }

                    if current_node.exit_gate.require_render_health {
                        if let Ok(hval) = self.handle_rpc_inner(
                            device,
                            queue,
                            "engine.inspect_health",
                            serde_json::json!({ "width": 320, "height": 180 }),
                        ) {
                            render_health_ok = hval.get("healthy").and_then(|v| v.as_bool());
                        }
                    }
                    if current_node.exit_gate.require_script_check {
                        if let Ok(sval) = self.handle_rpc_inner(
                            device,
                            queue,
                            "engine.script_check",
                            serde_json::json!({}),
                        ) {
                            script_check_ok = sval.get("ok").and_then(|v| v.as_bool());
                        }
                    }
                }

                let goal_copy = sess.spec.goal.clone();
                let req_count = sess.spec.requirements.len();
                let outcome = {
                    let wf = sess.workflow.as_mut().unwrap();
                    wf.evaluate_and_advance(&engine_pipeline::GateEvalContext {
                        goal: &goal_copy,
                        requirement_count: req_count,
                        verification_report: verify_report.as_ref(),
                        render_health_ok,
                        script_check_ok,
                        playtest_ok: None,
                        lighting_qc_passed,
                        lighting_qc_issues: &lighting_qc_issues,
                        lookdev_probes_present,
                        grading_qc_passed,
                        grading_qc_issues: &grading_qc_issues,
                        actor,
                        note,
                    })
                };

                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": matches!(outcome, engine_pipeline::WorkflowTransitionOutcome::Advanced { .. }),
                    "transition": outcome,
                    "verification_report": verify_report,
                    "lighting_qc_report": lighting_qc_report,
                    "grading_qc_report": grading_qc_report,
                    "effective_scope": sess.effective_scope(self.active_scope),
                    "session": sess,
                }))
            }

            "skip_optional" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let actor = params
                    .get("actor")
                    .and_then(|v| v.as_str())
                    .unwrap_or("colorist");
                let note = params
                    .get("note")
                    .or_else(|| params.get("reason"))
                    .and_then(|v| v.as_str());
                let outcome = sess
                    .workflow
                    .as_mut()
                    .ok_or_else(|| (-32000, "Active session has no WorkflowRun attached".to_string()))?
                    .skip_optional_node(actor, note)
                    .map_err(|e| (-32602, e))?;
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "transition": outcome,
                    "effective_scope": sess.effective_scope(self.active_scope),
                    "session": sess,
                }))
            }

            "add_tool_card" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let tool_id = params
                    .get("tool_id")
                    .or_else(|| params.get("kind"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required 'tool_id'".to_string()))?;
                let title = params
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or(tool_id);
                let subtitle = params
                    .get("subtitle")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Modular Canvas Tool Card");
                let pos = params
                    .get("pos")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() >= 2)
                    .map(|a| [
                        a[0].as_f64().unwrap_or(420.0) as f32,
                        a[1].as_f64().unwrap_or(440.0) as f32,
                    ])
                    .unwrap_or([420.0, 440.0]);
                let node_id = sess
                    .workflow
                    .as_mut()
                    .ok_or_else(|| (-32000, "Active session has no WorkflowRun attached".to_string()))?
                    .add_tool_card(tool_id, title, subtitle, pos)
                    .map_err(|e| (-32602, e))?;
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "node_id": node_id,
                    "session": sess,
                }))
            }

            "remove_tool_card" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let node_id = params
                    .get("node")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required 'node' ID".to_string()))?;
                sess.workflow
                    .as_mut()
                    .ok_or_else(|| (-32000, "Active session has no WorkflowRun attached".to_string()))?
                    .remove_tool_card(node_id)
                    .map_err(|e| (-32602, e))?;
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "removed_node": node_id,
                    "session": sess,
                }))
            }

            "init_grading_baseline" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let neutral_color = Self::neutral_di_baseline_color();
                let mut post = self.state.settings.post.clone();
                post.exposure_mode = engine_render_config::render_settings::ExposureMode::Manual;
                let policy = self.active_execution_policy(false, false);
                let _ = self
                    .execute_command_with_policy(
                        device,
                        queue,
                        CommandSource::Agent,
                        EngineCommand::SetRenderSettings {
                            patch: engine_command::command::RenderSettingsPatch {
                                color: Some(neutral_color),
                                post: Some(post),
                                ..Default::default()
                            },
                        },
                        None,
                        &policy,
                    )
                    .map_err(|e| (-32000, e))?;
                self.renderer.set_external_cube_lut(queue, "", None);

                let art_dir = engine_pipeline::run_artifacts_dir(&ws, &sess.spec.run_id);
                let _ = std::fs::create_dir_all(&art_dir);
                let seq = sess
                    .workflow
                    .as_ref()
                    .map(|w| w.next_artifact_seq)
                    .unwrap_or(1);
                let before_path = art_dir.join(format!("ungraded_before_{seq:04}.png"));
                let _ = self.handle_rpc_inner(
                    device,
                    queue,
                    "engine.render_shot",
                    serde_json::json!({ "out": before_path.display().to_string(), "scale": 1 }),
                )?;
                let scopes_path = art_dir.join(format!("baseline_scopes_{seq:04}.png"));
                let (_, _, telemetry) = self
                    .capture_color_scopes(device, queue, 640, 360, &scopes_path)
                    .map_err(|e| (-32000, e))?;

                let target_node = params
                    .get("node")
                    .and_then(|v| v.as_str())
                    .unwrap_or("color_pipeline_base");
                if let Some(ref mut wf) = sess.workflow {
                    let node_arg = if wf.template.node(target_node).is_some() {
                        Some(target_node)
                    } else {
                        None
                    };
                    let _ = wf.attach_artifact(
                        node_arg,
                        engine_pipeline::ArtifactKind::ViewportCapture,
                        "Before (Ungraded ACEScg Neutral)",
                        Some(before_path.display().to_string()),
                        None,
                        "harness",
                    );
                    let _ = wf.attach_artifact(
                        node_arg,
                        engine_pipeline::ArtifactKind::ScopesSheet,
                        "Baseline 4-Panel Video Scopes",
                        Some(scopes_path.display().to_string()),
                        None,
                        "harness",
                    );
                }
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "before_path": before_path.display().to_string(),
                    "scopes_path": scopes_path.display().to_string(),
                    "telemetry": telemetry,
                    "working_space": "aces_cg",
                    "tonemapper": "aces_filmic",
                    "exposure_mode": "manual",
                    "session": sess,
                }))
            }

            "lock_baseline" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                // 1. Lock Manual EV100 Exposure + UE 5.9 ACES Filmic tonemapper
                let mut color = self.state.settings.color.clone();
                color.tonemapper = engine_render_config::render_settings::TonemapperKind::AcesFilmic;
                let mut post = self.state.settings.post.clone();
                post.exposure_mode = engine_render_config::render_settings::ExposureMode::Manual;
                let policy = self.active_execution_policy(false, false);
                let _ = self
                    .execute_command_with_policy(
                        device,
                        queue,
                        CommandSource::Agent,
                        EngineCommand::SetRenderSettings {
                            patch: engine_command::command::RenderSettingsPatch {
                                color: Some(color),
                                post: Some(post),
                                ..Default::default()
                            },
                        },
                        None,
                        &policy,
                    )
                    .map_err(|e| (-32000, e))?;

                // 2. Capture Before Baseline Viewport PNG onto `baseline_lookdev` (or current node)
                let art_dir = engine_pipeline::run_artifacts_dir(&ws, &sess.spec.run_id);
                let _ = std::fs::create_dir_all(&art_dir);
                let seq = sess
                    .workflow
                    .as_ref()
                    .map(|w| w.next_artifact_seq)
                    .unwrap_or(1);
                let out_path = art_dir.join(format!("before_baseline_{seq:04}.png"));
                let _ = self.handle_rpc_inner(
                    device,
                    queue,
                    "engine.render_shot",
                    serde_json::json!({ "out": out_path.display().to_string(), "scale": 1 }),
                )?;
                let target_node = params
                    .get("node")
                    .and_then(|v| v.as_str())
                    .unwrap_or("baseline_lookdev");
                if let Some(ref mut wf) = sess.workflow {
                    let node_arg = if wf.template.node(target_node).is_some() {
                        Some(target_node)
                    } else {
                        None
                    };
                    let _ = wf.attach_artifact(
                        node_arg,
                        engine_pipeline::ArtifactKind::ViewportCapture,
                        "Before Baseline (Manual EV100 + ACES)",
                        Some(out_path.display().to_string()),
                        None,
                        "harness",
                    );
                }
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "baseline_path": out_path.display().to_string(),
                    "exposure_mode": "manual",
                    "tonemapper": "aces_filmic",
                    "session": sess,
                }))
            }

            "rework" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let target = params
                    .get("node")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required target 'node' field".into()))?;
                let reason = params
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let actor = params
                    .get("actor")
                    .and_then(|v| v.as_str())
                    .unwrap_or("director");
                let wf = sess.workflow.as_mut().ok_or_else(|| {
                    (-32000, "Active session has no WorkflowRun attached".to_string())
                })?;
                let ticket = wf
                    .manual_rework(target, reason, actor)
                    .map_err(|e| (-32602, e))?;
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "ticket": ticket,
                    "effective_scope": sess.effective_scope(self.active_scope),
                    "session": sess,
                }))
            }

            "override" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let target = params
                    .get("node")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required target 'node' field".into()))?;
                let reason = params
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let operator = params
                    .get("actor")
                    .and_then(|v| v.as_str())
                    .unwrap_or("admin");
                let wf = sess.workflow.as_mut().ok_or_else(|| {
                    (-32000, "Active session has no WorkflowRun attached".to_string())
                })?;
                let audit = wf
                    .admin_override_advance(target, reason, operator)
                    .map_err(|e| (-32602, e))?;
                sess.save_to_workspace(&ws, true)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "audit": audit,
                    "effective_scope": sess.effective_scope(self.active_scope),
                    "session": sess,
                }))
            }

            "move_card" => {
                let mut sess = engine_pipeline::HarnessSession::load_active(&ws)
                    .map_err(|e| (-32000, e))?
                    .ok_or_else(|| (-32000, "No active Harness workflow session".to_string()))?;
                let node_id = params
                    .get("node")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| (-32602, "Missing required 'node' field".into()))?;
                let pos_arr = params
                    .get("pos")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| (-32602, "Missing 'pos': [x, y]".into()))?;
                let x = pos_arr[0].as_f64().unwrap_or(0.0) as f32;
                let y = pos_arr[1].as_f64().unwrap_or(0.0) as f32;
                let wf = sess.workflow.as_mut().ok_or_else(|| {
                    (-32000, "Active session has no WorkflowRun attached".to_string())
                })?;
                let moved = wf.update_card_position(node_id, [x, y]);
                if moved {
                    sess.save_to_workspace(&ws, true)
                        .map_err(|e| (-32000, e))?;
                }
                Ok(serde_json::json!({ "ok": moved }))
            }

            "export_template" => {
                let template_id = params
                    .get("template")
                    .and_then(|v| v.as_str())
                    .unwrap_or("modeling_strict");
                let new_id = params
                    .get("new_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("custom_modeling");
                let mut tpl = engine_pipeline::find_workflow_template(&ws, template_id)
                    .ok_or_else(|| (-32602, format!("Unknown workflow template '{template_id}'")))?;
                tpl.id = new_id.to_string();
                tpl.name = params
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("Custom Workflow ({new_id})"));
                let out_path = engine_pipeline::save_workflow_template(&ws, &tpl)
                    .map_err(|e| (-32000, e))?;
                Ok(serde_json::json!({
                    "ok": true,
                    "path": out_path.display().to_string(),
                    "template": tpl,
                }))
            }

            other => Err((
                -32602,
                format!("Unknown harness_workflow action '{other}'"),
            )),
        }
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
            "splax_rpc_prefab_{}.prefab.ron",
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

        // 6. Unified Harness: OpenRPC real schemas, `engine.tool_describe`, `engine.ptc_run`,
        //    `engine.scene_validate`, `engine.harness_monitor` & `CapabilityScope::ReadOnly` freeze!
        let desc = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.tool_describe",
                serde_json::json!({ "kind": "component", "name": "point_light" }),
            )
            .expect("tool_describe");
        assert_eq!(desc["type_id"], "point_light");

        let ptc = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.ptc_run",
                serde_json::json!({
                    "script": "local id = ptc.spawn({ name = 'LivePtcLamp', components = { point_light = { intensity = 3.0 } } })\nreturn { id = id }",
                }),
            )
            .expect("live engine.ptc_run");
        assert_eq!(ptc["spawned_ids"].as_array().unwrap().len(), 1);

        let val = host
            .handle_rpc(&gpu.device, &gpu.queue, "engine.scene_validate", serde_json::json!({}))
            .expect("engine.scene_validate");
        assert_eq!(val["valid"], true);

        // Emergency Freeze: ReadOnly scope blocks mutations and logs ScopeDenied into HarnessMonitor!
        host.active_scope = engine_command::CapabilityScope::ReadOnly;
        let denied = host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.ptc_run",
            serde_json::json!({ "script": "return 1" }),
        );
        assert!(denied.is_err(), "ReadOnly scope must deny engine.ptc_run");
        assert!(denied.unwrap_err().1.contains("SCOPE_DENIED"));

        let mon = host
            .handle_rpc(&gpu.device, &gpu.queue, "engine.harness_monitor", serde_json::json!({ "limit": 20 }))
            .expect("engine.harness_monitor");
        assert!(mon["stats"]["total_calls"].as_u64().unwrap() >= 4);
        assert!(mon["stats"]["scope_denials"].as_u64().unwrap() >= 1);

        // 7. Harness control-plane RPCs bypass Agent freeze: unfreeze via `engine.harness_set_scope`
        //    and deep-link entity selection via `engine.harness_focus_entity`
        let unfreeze = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.harness_set_scope",
                serde_json::json!({ "scope": "full_control" }),
            )
            .expect("engine.harness_set_scope must bypass agent freeze");
        assert_eq!(unfreeze["active_scope"], "full_control");

        let focus = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.harness_focus_entity",
                serde_json::json!({ "entity_id": eid, "frame_camera": true }),
            )
            .expect("engine.harness_focus_entity");
        assert_eq!(focus["focused"], true);
        assert_eq!(host.pending_editor_select_entity, Some(EntityId(eid)));

        // 8. Cinematic Lighting Workflow RPCs: Lookdev Rig, LightingAuthor geometry lock in PTC, and Lighting Audit
        host.active_scope = engine_command::CapabilityScope::LightingAuthor;
        let rig_spawn = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.lighting_lookdev_rig",
                serde_json::json!({ "action": "spawn", "radius": 0.3 }),
            )
            .expect("spawn lookdev rig under LightingAuthor");
        assert_eq!(rig_spawn["ok"], true);

        // Under LightingAuthor, PTC MUST block spawning geometry, while allowing Light entities!
        let ptc_geom_err = host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.ptc_run",
            serde_json::json!({
                "script": "return ptc.spawn({ name = 'IllegalBox', components = { sdf = { shape = { Sphere = { radius = 1.0 } } } } })"
            }),
        );
        assert!(ptc_geom_err.is_err());
        assert!(ptc_geom_err.unwrap_err().1.contains("LIGHTING_SCOPE_GEOMETRY_PROTECTED"));

        let ptc_light_ok = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.ptc_run",
                serde_json::json!({
                    "script": "local id = ptc.spawn({ name = 'LGT_Rim_Test', components = { point_light = { intensity = 4.0, radius = 8.0 } } })\nreturn { id = id }"
                }),
            )
            .expect("PTC light spawn allowed under LightingAuthor");
        assert_eq!(ptc_light_ok["spawned_ids"].as_array().unwrap().len(), 1);

        let audit = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.lighting_audit",
                serde_json::json!({}),
            )
            .expect("engine.lighting_audit");
        assert!(audit["rig_audit"]["lookdev_probes_present"].as_u64().unwrap() >= 2);

        let rig_rm = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.lighting_lookdev_rig",
                serde_json::json!({ "action": "remove" }),
            )
            .expect("remove lookdev rig");
        assert!(rig_rm["removed_count"].as_u64().unwrap() >= 2);

        // 9. Film DI Color Grading RPCs: GradingAuthor blocks 3D lights + geometry, permits color/post,
        //    renders 4-Panel Scopes, runs Grading Audit, and round-trips .cube export -> GPU import!
        host.active_scope = engine_command::CapabilityScope::GradingAuthor;
        let ptc_light_blocked = host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.ptc_run",
            serde_json::json!({
                "script": "return ptc.spawn({ name = 'LGT_BlockedInDI', components = { point_light = { intensity = 4.0, radius = 8.0 } } })"
            }),
        );
        assert!(ptc_light_blocked.is_err());
        assert!(
            ptc_light_blocked
                .unwrap_err()
                .1
                .contains("GRADING_SCOPE_ONLY_COLOR_AND_POST")
        );

        let ptc_grade_ok = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.ptc_run",
                serde_json::json!({
                    "script": "ptc.set_render_settings({ color = { working_space = 'aces_cg', tonemapper = 'aces_filmic', white_temp_k = 5800.0 } })\nreturn { ok = true }"
                }),
            )
            .expect("PTC color patch allowed under GradingAuthor");
        assert_eq!(ptc_grade_ok["return_value"]["ok"], true);
        assert_eq!(
            host.state.settings.color.working_space,
            engine_render_config::render_settings::WorkingColorSpace::AcesCg
        );

        let tmp_di = std::env::temp_dir().join("splax_rpc_color_grading_test");
        let _ = std::fs::create_dir_all(&tmp_di);
        let scopes_png = tmp_di.join("rpc_scopes.png");
        let scopes_res = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.color_scopes",
                serde_json::json!({ "out": scopes_png.display().to_string(), "width": 240, "height": 135 }),
            )
            .expect("engine.color_scopes");
        assert_eq!(scopes_res["ok"], true);
        assert!(scopes_png.exists());

        let lut_path = tmp_di.join("exported_33.cube");
        let lut_exp = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.color_lut",
                serde_json::json!({ "action": "export", "path": lut_path.display().to_string(), "title": "RpcTestGrade" }),
            )
            .expect("engine.color_lut export");
        assert_eq!(lut_exp["size"], 33);
        assert!(lut_path.exists());

        let lut_imp = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.color_lut",
                serde_json::json!({ "action": "import", "path": lut_path.display().to_string(), "intensity": 0.75, "domain": "srgb_display" }),
            )
            .expect("engine.color_lut import");
        assert_eq!(lut_imp["size"], 33);
        assert!(host.renderer.has_external_cube_lut());

        let grade_audit = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.color_grading_audit",
                serde_json::json!({ "width": 240, "height": 135 }),
            )
            .expect("engine.color_grading_audit");
        assert!(grade_audit["scopes"]["dynamic_range_span"].is_number());

        let _ = host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.color_lut",
            serde_json::json!({ "action": "clear" }),
        );
        assert!(!host.renderer.has_external_cube_lut());
        let _ = std::fs::remove_dir_all(&tmp_di);

        host.active_scope = engine_command::CapabilityScope::FullControl;
    }
}
