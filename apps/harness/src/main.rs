//! SplaX External Standalone Agent Harness (`splax-harness`).
//!
//! Runs as an independent native desktop window decoupled from `splax-studio`,
//! inspired by Unreal Engine 5.9 **Unreal Canvas** (Standalone App + Connect Bridge):
//! - Connects over HTTP JSON-RPC 2.0 to any running `splax-studio` / `splax-player` instance
//!   (auto-discovered from `%LOCALAPPDATA%/splax/instances/` or attached via `--attach <pid|url>`)
//! - Also works seamlessly in Offline mode directly against `.splax/runs/` & `.splax/workflows/`
//! - Features:
//!   1. **Canvas Workflow**: Infinite 2D pan/zoom node canvas with draggable Tool/Action/Gate cards,
//!      real Reference Image thumbnails + Lightbox, Studio Viewport Capture, local/HTTP Provider
//!      image generation, strict Gate enforcement, automatic `OnFailRework` loops, and audited overrides
//!   2. **Live Monitor**: Real-time Agent call stream, KPIs, Emergency `ReadOnly` Freeze toggle,
//!      structured `AgentDiagnostic` inspector, and clickable `#EntityId` deep-linking to Studio
//!   3. **Templates & Memory**: Built-in + custom `.splax/workflows/*.workflow.json` browser/creator,
//!      Reference Image Provider config, and 3-Tier procedural/diagnostic memory search

mod canvas_view;
mod ipc_bridge;
mod monitor_view;
mod templates_view;
mod tools;

use canvas_view::{CanvasViewState, draw_canvas_view, draw_lightbox_modal};
use engine_command::CapabilityScope;
use engine_pipeline::{
    AgentCallEvent, ArtifactKind, GateEvalContext, HarnessMonitorStats, HarnessProvidersFile,
    HarnessSession, MasterLightRigPreset, ShowLookPreset, WorkflowDefinition,
    discover_workflow_templates, list_color_looks, list_light_rigs, load_providers_config,
    load_trajectory_events, run_artifacts_dir, save_providers_config, save_workflow_template,
};
use ipc_bridge::{AsyncIpcBridge, BridgeReply, ConnectionTarget, InstanceDescriptor, discover_instances};
use monitor_view::{MonitorViewState, draw_monitor_view};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use templates_view::{TemplatesViewState, draw_templates_view};
use tools::{HarnessToolAction, HarnessToolsState, draw_tools_workspace};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TopTab {
    CanvasWorkflow,
    HarnessTools,
    LiveMonitor,
    TemplatesAndMemory,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CliArgs {
    attach: String,
    project: Option<PathBuf>,
    initial_workflow: Option<String>,
    show_help: bool,
    show_version: bool,
}

impl CliArgs {
    fn parse() -> Self {
        Self::parse_from(std::env::args().skip(1))
    }

    fn parse_from<I, S>(args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut attach = "auto".to_string();
        let mut project = None;
        let mut initial_workflow = None;
        let mut show_help = false;
        let mut show_version = false;
        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_ref() {
                "--help" | "-h" => show_help = true,
                "--version" | "-V" => show_version = true,
                "--attach" | "-a" => {
                    if let Some(v) = iter.next() {
                        attach = v.as_ref().to_string();
                    }
                }
                "--project" | "-p" => {
                    if let Some(v) = iter.next() {
                        project = Some(PathBuf::from(v.as_ref()));
                    }
                }
                "--workflow" | "-w" => {
                    if let Some(v) = iter.next() {
                        initial_workflow = Some(v.as_ref().to_string());
                    }
                }
                _ => {}
            }
        }
        Self {
            attach,
            project,
            initial_workflow,
            show_help,
            show_version,
        }
    }
}

fn print_harness_usage() {
    println!(
        "SplaX Agent Harness v{}\n\
         Usage: splax-harness [OPTIONS]\n\n\
         Options:\n\
         \x20 -a, --attach <PID|URL|auto>  Attach to a running Studio/Player instance (default: auto)\n\
         \x20 -p, --project <DIR>          Project root for offline/live workflow files\n\
         \x20 -w, --workflow <TEMPLATE>    Open the new workflow modal with the given template\n\
         \x20 -h, --help                   Show this help message and exit\n\
         \x20 -V, --version                Show version and exit",
        env!("CARGO_PKG_VERSION")
    );
}

struct HarnessAppState {
    window: Arc<Window>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    bridge: AsyncIpcBridge,
    workspace_root: PathBuf,
    attach_hint: String,
    instances: Vec<InstanceDescriptor>,
    connected_target: Option<ConnectionTarget>,
    live_scene_name: String,
    live_entity_count: usize,
    active_scope: CapabilityScope,
    effective_scope: CapabilityScope,
    workflow_gate_hint: Option<String>,
    monitor_stats: HarnessMonitorStats,
    monitor_events: Vec<AgentCallEvent>,
    locked_entities: Vec<u64>,

    session: Option<HarnessSession>,
    templates: Vec<WorkflowDefinition>,
    providers: HarnessProvidersFile,
    color_looks: Vec<ShowLookPreset>,
    light_rigs: Vec<MasterLightRigPreset>,

    active_tab: TopTab,
    canvas_ui: CanvasViewState,
    tools_ui: HarnessToolsState,
    monitor_ui: MonitorViewState,
    templates_ui: TemplatesViewState,

    // New Workflow Run modal
    show_new_workflow_modal: bool,
    new_wf_template_id: String,
    new_wf_goal: String,
    new_wf_req1: String,
    new_wf_style: String,

    status_banner: String,
    last_poll: Instant,
    last_discover: Instant,
    poll_in_flight: bool,
}

impl HarnessAppState {
    fn new(window: Arc<Window>, cli: CliArgs) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .expect("create wgpu surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("wgpu adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("splax_harness_device"),
                ..Default::default()
            },
            None,
        ))
        .expect("wgpu device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let egui_ctx = egui::Context::default();
        install_harness_fonts_and_theme(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        let workspace_root = cli
            .project
            .clone()
            .or_else(|| {
                engine_vfs::ProjectContext::discover(None)
                    .ok()
                    .and_then(|p| p.vfs.project_root().map(Path::to_path_buf))
            })
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let templates = discover_workflow_templates(&workspace_root);
        let providers = load_providers_config(&workspace_root);
        let color_looks = list_color_looks(&workspace_root);
        let light_rigs = list_light_rigs(&workspace_root);
        let session = HarnessSession::load_active(&workspace_root).ok().flatten();
        let mut monitor_events = Vec::new();
        if let Some(ref s) = session {
            if let Ok(evs) = load_trajectory_events(&workspace_root, &s.spec.run_id, 200) {
                monitor_events = evs.into_iter().rev().collect();
            }
        }

        let mut app = Self {
            window,
            device,
            queue,
            surface,
            surface_config,
            egui_ctx,
            egui_state,
            egui_renderer,
            bridge: AsyncIpcBridge::spawn(),
            workspace_root,
            attach_hint: cli.attach,
            instances: Vec::new(),
            connected_target: None,
            live_scene_name: String::new(),
            live_entity_count: 0,
            active_scope: CapabilityScope::FullControl,
            effective_scope: CapabilityScope::FullControl,
            workflow_gate_hint: None,
            monitor_stats: HarnessMonitorStats::default(),
            monitor_events,
            locked_entities: Vec::new(),
            session,
            templates,
            providers,
            color_looks,
            light_rigs,
            active_tab: TopTab::CanvasWorkflow,
            canvas_ui: CanvasViewState::default(),
            tools_ui: HarnessToolsState::default(),
            monitor_ui: MonitorViewState::default(),
            templates_ui: TemplatesViewState::default(),
            show_new_workflow_modal: cli.initial_workflow.is_some(),
            new_wf_template_id: cli
                .initial_workflow
                .unwrap_or_else(|| "modeling_strict".to_string()),
            new_wf_goal: "Stylized stone archway hero prop".to_string(),
            new_wf_req1: "Hero archway pillars grounded cleanly on courtyard plaza".to_string(),
            new_wf_style: "smooth_3dgs".to_string(),
            status_banner: "Standalone Agent Harness ready (discovering SplaX Studio instances...)".to_string(),
            last_poll: Instant::now() - Duration::from_secs(10),
            last_discover: Instant::now() - Duration::from_secs(10),
            poll_in_flight: false,
        };
        app.refresh_instances_and_auto_attach();
        app
    }

    fn refresh_instances_and_auto_attach(&mut self) {
        self.last_discover = Instant::now();
        self.instances = discover_instances();

        if self.attach_hint.starts_with("http://") || self.attach_hint.starts_with("https://") {
            self.connected_target = Some(ConnectionTarget {
                endpoint: self.attach_hint.clone(),
                token: String::new(),
                pid: None,
                app_kind: "remote".into(),
                scene: String::new(),
                project_root: None,
            });
            return;
        }

        // Preserve existing target if still alive
        if let Some(ref cur) = self.connected_target {
            if let Some(found) = self.instances.iter().find(|d| d.endpoint == cur.endpoint) {
                self.connected_target = Some(found.clone().into());
                return;
            }
        }

        // Pick requested PID or auto-match workspace
        let chosen = if let Ok(pid) = self.attach_hint.parse::<u32>() {
            self.instances.iter().find(|d| d.pid == pid).cloned()
        } else {
            let ws_str = self.workspace_root.display().to_string();
            self.instances
                .iter()
                .find(|d| {
                    d.project_root
                        .as_deref()
                        .map(|p| p.eq_ignore_ascii_case(&ws_str))
                        .unwrap_or(false)
                })
                .or_else(|| self.instances.first())
                .cloned()
        };

        if let Some(desc) = chosen {
            if let Some(ref pr) = desc.project_root {
                let p = PathBuf::from(pr);
                if p.exists() {
                    self.workspace_root = p;
                    self.templates = discover_workflow_templates(&self.workspace_root);
                    self.providers = load_providers_config(&self.workspace_root);
                }
            }
            self.status_banner = format!(
                "Connected to {} [PID {}] · scene: {}",
                desc.app_kind, desc.pid, desc.scene
            );
            self.connected_target = Some(desc.into());
        } else {
            self.connected_target = None;
            self.status_banner = format!(
                "Offline Mode (workspace: {}) — launch SplaX Studio to live-bridge",
                self.workspace_root.display()
            );
        }
    }

    fn poll_live_state_if_due(&mut self) {
        if self.last_discover.elapsed() >= Duration::from_secs(4) && self.connected_target.is_none()
        {
            self.refresh_instances_and_auto_attach();
        }
        if let Some(target) = self.connected_target.clone() {
            if !self.poll_in_flight && self.last_poll.elapsed() >= Duration::from_millis(550) {
                self.last_poll = Instant::now();
                self.poll_in_flight = true;
                self.bridge.call_rpc(
                    "poll_monitor",
                    target.clone(),
                    "engine.harness_monitor",
                    json!({ "limit": 120 }),
                );
                self.bridge.call_rpc(
                    "poll_workflow",
                    target,
                    "engine.harness_workflow",
                    json!({ "action": "status" }),
                );
            }
        }
    }

    fn process_bridge_replies(&mut self) {
        for reply in self.bridge.poll_replies() {
            match reply {
                BridgeReply::Rpc {
                    tag,
                    method,
                    result,
                } => {
                    if tag == "poll_monitor" || tag == "poll_workflow" {
                        self.poll_in_flight = false;
                    }
                    match result {
                        Ok(val) => self.handle_rpc_ok(&tag, &method, val),
                        Err(err) => {
                            if tag == "poll_monitor" || tag == "poll_workflow" {
                                // Studio closed -> fall back gracefully to offline mode
                                self.connected_target = None;
                                self.status_banner =
                                    format!("Disconnected from Studio ({err}) — switched to Offline Mode");
                            } else {
                                self.status_banner = format!("RPC {method} error: {err}");
                            }
                        }
                    }
                }
                BridgeReply::ReferenceImageGenerated {
                    node_id,
                    title,
                    result,
                } => match result {
                    Ok(path) => {
                        self.attach_local_image_to_node(&node_id, &title, &path, "provider");
                    }
                    Err(e) => {
                        self.status_banner = format!("Provider generation failed: {e}");
                    }
                },
            }
        }
    }

    fn handle_rpc_ok(&mut self, tag: &str, method: &str, val: serde_json::Value) {
        match tag {
            "poll_monitor" => {
                if let Some(sc) = val
                    .get("active_scope")
                    .and_then(|v| serde_json::from_value::<CapabilityScope>(v.clone()).ok())
                {
                    self.active_scope = sc;
                }
                if let Some(sc) = val
                    .get("effective_scope")
                    .and_then(|v| serde_json::from_value::<CapabilityScope>(v.clone()).ok())
                {
                    self.effective_scope = sc;
                }
                self.workflow_gate_hint = val
                    .get("workflow_gate_hint")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                if let Some(sn) = val.get("scene_name").and_then(|v| v.as_str()) {
                    self.live_scene_name = sn.to_string();
                }
                if let Some(ec) = val.get("entity_count").and_then(|v| v.as_u64()) {
                    self.live_entity_count = ec as usize;
                }
                if let Some(st) = val
                    .get("stats")
                    .and_then(|v| serde_json::from_value::<HarnessMonitorStats>(v.clone()).ok())
                {
                    self.monitor_stats = st;
                }
                if let Some(evs) = val
                    .get("recent_events")
                    .and_then(|v| serde_json::from_value::<Vec<AgentCallEvent>>(v.clone()).ok())
                {
                    self.monitor_events = evs;
                }
                if let Some(locks) = val
                    .get("locked_entities")
                    .and_then(|v| serde_json::from_value::<Vec<u64>>(v.clone()).ok())
                {
                    self.locked_entities = locks;
                }
            }
            "poll_workflow" => {
                // Avoid overwriting card positions mid-drag
                if self.canvas_ui.dragging_node_id.is_none() {
                    if let Some(sess_v) = val.get("session") {
                        if !sess_v.is_null() {
                            if let Ok(sess) = serde_json::from_value::<HarnessSession>(sess_v.clone()) {
                                self.session = Some(sess);
                            }
                        }
                    }
                }
            }
            "set_scope" => {
                if let Some(sc) = val
                    .get("active_scope")
                    .and_then(|v| serde_json::from_value::<CapabilityScope>(v.clone()).ok())
                {
                    self.active_scope = sc;
                    self.status_banner = format!("Studio Agent Scope updated -> {}", sc.label());
                }
            }
            "focus_entity" => {
                let name = val
                    .get("entity_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Entity");
                let eid = val.get("entity_id").and_then(|v| v.as_u64()).unwrap_or(0);
                self.status_banner = format!("Focused #{eid} ({name}) in SplaX Studio");
            }
            "workflow_mut" => {
                if let Some(lqc) = val.get("lighting_qc_report") {
                    if !lqc.is_null() {
                        self.tools_ui.last_lighting_qc = Some(lqc.clone());
                    }
                }
                if let Some(gqc) = val.get("grading_qc_report") {
                    if !gqc.is_null() {
                        self.tools_ui.last_grading_qc = Some(gqc.clone());
                    }
                }
                if let Some(sp) = val.get("scopes_path").and_then(|v| v.as_str()) {
                    self.tools_ui.last_scopes_png = Some(PathBuf::from(sp));
                }
                if let Some(tel) = val.get("telemetry") {
                    if !tel.is_null() {
                        self.tools_ui.last_scopes_telemetry = Some(tel.clone());
                    }
                }
                if let Some(sess_v) = val.get("session") {
                    if let Ok(sess) = serde_json::from_value::<HarnessSession>(sess_v.clone()) {
                        if let Some(ref wf) = sess.workflow {
                            self.canvas_ui.selected_node_id = Some(wf.current_node_id.clone());
                        }
                        self.session = Some(sess);
                    }
                }
                if let Some(msg) = val
                    .get("transition")
                    .and_then(|t| t.get("message"))
                    .and_then(|m| m.as_str())
                {
                    self.status_banner = msg.to_string();
                } else if let Some(msg) = val
                    .get("ticket")
                    .and_then(|t| t.get("summary"))
                    .and_then(|m| m.as_str())
                {
                    self.status_banner = msg.to_string();
                } else if let Some(msg) = val
                    .get("audit")
                    .and_then(|t| t.get("reason"))
                    .and_then(|m| m.as_str())
                {
                    self.status_banner = format!("Admin override recorded: {msg}");
                } else {
                    self.status_banner = format!("Workflow updated via {method}");
                }
            }
            "checkpoint" => {
                self.status_banner = "Saved scene checkpoint in SplaX Studio".to_string();
            }
            "lighting_audit" => {
                let sum = val
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Lighting QC completed")
                    .to_string();
                self.tools_ui.last_lighting_qc = Some(val);
                self.status_banner = sum;
            }
            "lookdev_rig" => {
                let act = val.get("action").and_then(|v| v.as_str()).unwrap_or("ok");
                self.status_banner = format!("Lookdev Calibration Rig ({act}) updated in Studio");
            }
            "light_rig_preset" => {
                self.light_rigs = list_light_rigs(&self.workspace_root);
                if let Some(p) = val.get("path").and_then(|v| v.as_str()) {
                    self.status_banner = format!("Saved Master Light Rig -> {p}");
                } else if let Some(n) = val.get("applied_name").and_then(|v| v.as_str()) {
                    self.status_banner = format!("Applied Master Light Rig '{n}' to Studio");
                }
            }
            "color_scopes" => {
                if let Some(p) = val.get("path").and_then(|v| v.as_str()) {
                    self.tools_ui.last_scopes_png = Some(PathBuf::from(p));
                    self.status_banner = format!("Captured 4-Panel Video Scopes -> {p}");
                }
                if let Some(tel) = val.get("telemetry") {
                    if !tel.is_null() {
                        self.tools_ui.last_scopes_telemetry = Some(tel.clone());
                    }
                }
            }
            "color_grading_audit" => {
                let sum = val
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or("DI Color Grading QC completed")
                    .to_string();
                if let Some(sc) = val.get("scopes") {
                    if !sc.is_null() {
                        self.tools_ui.last_scopes_telemetry = Some(sc.clone());
                    }
                }
                self.tools_ui.last_grading_qc = Some(val);
                self.status_banner = sum;
            }
            "color_lut" => {
                let act = val.get("action").and_then(|v| v.as_str()).unwrap_or("ok");
                let path = val.get("path").and_then(|v| v.as_str()).unwrap_or("");
                self.status_banner = match act {
                    "import" => format!("Loaded .cube 3D LUT into GPU 32³ baker -> {path}"),
                    "clear" => "Cleared external .cube 3D LUT (restored identity)".to_string(),
                    "export" => format!("Exported 33³ .cube 3D LUT -> {path}"),
                    _ => format!("Color LUT ({act}) completed"),
                };
            }
            "color_look_preset" => {
                self.color_looks = list_color_looks(&self.workspace_root);
                if let Some(p) = val.get("path").and_then(|v| v.as_str()) {
                    self.status_banner = format!("Saved Show Look preset -> {p}");
                } else if let Some(n) = val.get("applied_name").and_then(|v| v.as_str()) {
                    self.status_banner = format!("Applied Show Look '{n}' to Studio");
                }
            }
            "debug_sheet" => {
                if let Some(p) = val.get("path").and_then(|v| v.as_str()) {
                    self.tools_ui.last_aov_png = Some(PathBuf::from(p));
                    self.status_banner = format!("Captured 3x3 AOV sheet -> {p}");
                }
            }
            _ => {}
        }
    }

    fn dispatch_workflow_action(&mut self, action_payload: serde_json::Value) {
        if let Some(target) = self.connected_target.clone() {
            self.bridge.call_rpc(
                "workflow_mut",
                target,
                "engine.harness_workflow",
                action_payload,
            );
            return;
        }
        // Offline direct fallback (zero Studio dependency)
        let action = action_payload
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        match action {
            "init" => {
                let tpl_id = action_payload
                    .get("template")
                    .and_then(|v| v.as_str())
                    .unwrap_or("modeling_strict");
                let goal = action_payload
                    .get("goal")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Modeling task");
                let Some(tpl) = engine_pipeline::find_workflow_template(&self.workspace_root, tpl_id) else {
                    self.status_banner = format!("Unknown template '{tpl_id}'");
                    return;
                };
                let run_id = format!(
                    "wf_{}",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0)
                );
                let mut sess = HarnessSession::new_with_workflow(run_id, goal, tpl);
                if let Some(st) = action_payload.get("style").and_then(|v| v.as_str()) {
                    sess.spec.style_preset = st.to_string();
                }
                if let Some(reqs) = action_payload.get("requirements").and_then(|v| v.as_array()) {
                    for (i, r) in reqs.iter().enumerate() {
                        if let Some(d) = r.as_str() {
                            if !d.trim().is_empty() {
                                sess.add_requirement(format!("req_{:02}", i + 1), d.trim(), Vec::new());
                            }
                        }
                    }
                }
                let _ = sess.save_to_workspace(&self.workspace_root, true);
                if let Some(ref wf) = sess.workflow {
                    self.canvas_ui.selected_node_id = Some(wf.current_node_id.clone());
                }
                self.session = Some(sess);
                self.status_banner = format!("Initialized offline workflow '{tpl_id}'");
            }
            "add_requirement" => {
                if let Some(ref mut sess) = self.session {
                    if let Some(desc) = action_payload.get("description").and_then(|v| v.as_str()) {
                        let id = format!("req_{:02}", sess.spec.requirements.len() + 1);
                        sess.add_requirement(id, desc, Vec::new());
                        let _ = sess.save_to_workspace(&self.workspace_root, true);
                        self.status_banner = format!("Added requirement: {desc}");
                    }
                }
            }
            "approve_node" => {
                if let Some(ref mut sess) = self.session {
                    let node = action_payload.get("node").and_then(|v| v.as_str());
                    let approved = action_payload
                        .get("approved")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    if let Some(ref mut wf) = sess.workflow {
                        if let Ok(()) = wf.approve_node(node, approved, "director", None) {
                            let _ = sess.save_to_workspace(&self.workspace_root, true);
                            self.status_banner = format!("Set approval={approved} on {:?}", node);
                        }
                    }
                }
            }
            "advance" => {
                if let Some(ref mut sess) = self.session {
                    let goal = sess.spec.goal.clone();
                    let reqs = sess.spec.requirements.len();
                    let last_rep = sess.last_report.clone();
                    if let Some(ref mut wf) = sess.workflow {
                        let out = wf.evaluate_and_advance(&GateEvalContext {
                            goal: &goal,
                            requirement_count: reqs,
                            verification_report: last_rep.as_ref(),
                            actor: "director",
                            ..Default::default()
                        });
                        self.canvas_ui.selected_node_id = Some(wf.current_node_id.clone());
                        let _ = sess.save_to_workspace(&self.workspace_root, true);
                        self.status_banner = format!("{out:?}");
                    }
                }
            }
            "rework" => {
                if let Some(ref mut sess) = self.session {
                    let node = action_payload.get("node").and_then(|v| v.as_str()).unwrap_or("reference");
                    let reason = action_payload.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(ref mut wf) = sess.workflow {
                        match wf.manual_rework(node, reason, "director") {
                            Ok(t) => {
                                self.canvas_ui.selected_node_id = Some(wf.current_node_id.clone());
                                let _ = sess.save_to_workspace(&self.workspace_root, true);
                                self.status_banner = t.summary;
                            }
                            Err(e) => self.status_banner = e,
                        }
                    }
                }
            }
            "override" => {
                if let Some(ref mut sess) = self.session {
                    let node = action_payload.get("node").and_then(|v| v.as_str()).unwrap_or("modeling");
                    let reason = action_payload.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(ref mut wf) = sess.workflow {
                        match wf.admin_override_advance(node, reason, "admin") {
                            Ok(a) => {
                                self.canvas_ui.selected_node_id = Some(wf.current_node_id.clone());
                                let _ = sess.save_to_workspace(&self.workspace_root, true);
                                self.status_banner = format!("Admin override: {}", a.reason);
                            }
                            Err(e) => self.status_banner = e,
                        }
                    }
                }
            }
            "move_card" => {
                if let Some(ref mut sess) = self.session {
                    let node = action_payload.get("node").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(pos) = action_payload.get("pos").and_then(|v| v.as_array()) {
                        if pos.len() == 2 {
                            let p = [
                                pos[0].as_f64().unwrap_or(0.0) as f32,
                                pos[1].as_f64().unwrap_or(0.0) as f32,
                            ];
                            if let Some(ref mut wf) = sess.workflow {
                                if wf.update_card_position(node, p) {
                                    let _ = sess.save_to_workspace(&self.workspace_root, true);
                                }
                            }
                        }
                    }
                }
            }
            "skip_optional" => {
                if let Some(ref mut sess) = self.session {
                    let note = action_payload.get("note").and_then(|v| v.as_str());
                    if let Some(ref mut wf) = sess.workflow {
                        match wf.skip_optional_node("director", note) {
                            Ok(out) => {
                                self.canvas_ui.selected_node_id = Some(wf.current_node_id.clone());
                                let _ = sess.save_to_workspace(&self.workspace_root, true);
                                self.status_banner = format!("{out:?}");
                            }
                            Err(e) => self.status_banner = e,
                        }
                    }
                }
            }
            "add_tool_card" => {
                if let Some(ref mut sess) = self.session {
                    let tool_id = action_payload.get("tool_id").and_then(|v| v.as_str()).unwrap_or("");
                    let title = action_payload.get("title").and_then(|v| v.as_str()).unwrap_or(tool_id);
                    let subtitle = action_payload.get("subtitle").and_then(|v| v.as_str()).unwrap_or("");
                    let pos = action_payload
                        .get("pos")
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() >= 2)
                        .map(|a| [a[0].as_f64().unwrap_or(400.0) as f32, a[1].as_f64().unwrap_or(445.0) as f32])
                        .unwrap_or([400.0, 445.0]);
                    if let Some(ref mut wf) = sess.workflow {
                        match wf.add_tool_card(tool_id, title, subtitle, pos) {
                            Ok(nid) => {
                                self.canvas_ui.selected_node_id = Some(nid.clone());
                                let _ = sess.save_to_workspace(&self.workspace_root, true);
                                self.status_banner = format!("Added Canvas ToolCard '{nid}'");
                            }
                            Err(e) => self.status_banner = e,
                        }
                    }
                }
            }
            "remove_tool_card" => {
                if let Some(ref mut sess) = self.session {
                    let node = action_payload.get("node").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(ref mut wf) = sess.workflow {
                        match wf.remove_tool_card(node) {
                            Ok(()) => {
                                let _ = sess.save_to_workspace(&self.workspace_root, true);
                                self.status_banner = format!("Removed ToolCard '{node}'");
                            }
                            Err(e) => self.status_banner = e,
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn dispatch_tool_actions(&mut self, actions: Vec<HarnessToolAction>) {
        for act in actions {
            match act {
                HarnessToolAction::InitGradingBaseline { node_id } => {
                    self.dispatch_workflow_action(json!({
                        "action": "init_grading_baseline",
                        "node": node_id,
                    }));
                }
                HarnessToolAction::CaptureColorScopes { attach_to_node } => {
                    if let Some(nid) = attach_to_node {
                        self.dispatch_workflow_action(json!({
                            "action": "attach_artifact",
                            "node": nid,
                            "kind": "scopes_sheet",
                            "title": "4-Panel Video Scopes",
                            "capture_pass": "scopes_sheet",
                            "actor": "harness",
                        }));
                    }
                    if let Some(target) = self.connected_target.clone() {
                        let out_dir = self.workspace_root.join(".splax").join("tools_cache");
                        let _ = std::fs::create_dir_all(&out_dir);
                        let out_png = out_dir.join("latest_video_scopes.png");
                        self.bridge.call_rpc(
                            "color_scopes",
                            target,
                            "engine.color_scopes",
                            json!({
                                "out": out_png.display().to_string(),
                                "width": 640,
                                "height": 360,
                            }),
                        );
                    }
                }
                HarnessToolAction::RunGradingAudit => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "color_grading_audit",
                            target,
                            "engine.color_grading_audit",
                            json!({}),
                        );
                    }
                }
                HarnessToolAction::ImportCubeLut { path, intensity, domain } => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "color_lut",
                            target,
                            "engine.color_lut",
                            json!({
                                "action": "import",
                                "path": path,
                                "intensity": intensity,
                                "domain": domain,
                            }),
                        );
                    }
                }
                HarnessToolAction::ClearCubeLut => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "color_lut",
                            target,
                            "engine.color_lut",
                            json!({ "action": "clear" }),
                        );
                    }
                }
                HarnessToolAction::ExportCubeLut { path, title } => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "color_lut",
                            target,
                            "engine.color_lut",
                            json!({ "action": "export", "path": path, "title": title }),
                        );
                    }
                }
                HarnessToolAction::SaveColorLook { id, name, include_optical } => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "color_look_preset",
                            target,
                            "engine.color_look_preset",
                            json!({
                                "action": "save",
                                "id": id,
                                "name": name,
                                "include_optical_finishing": include_optical,
                            }),
                        );
                    }
                }
                HarnessToolAction::ApplyColorLook { id } => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "color_look_preset",
                            target,
                            "engine.color_look_preset",
                            json!({ "action": "apply", "id": id }),
                        );
                    }
                }
                HarnessToolAction::LockLightingBaseline { node_id } => {
                    self.dispatch_workflow_action(json!({
                        "action": "lock_baseline",
                        "node": node_id,
                    }));
                }
                HarnessToolAction::LookdevRig { action } => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "lookdev_rig",
                            target,
                            "engine.lighting_lookdev_rig",
                            json!({ "action": action, "radius": 0.32 }),
                        );
                    }
                }
                HarnessToolAction::CapturePassArtifact { node_id, kind, title, pass } => {
                    if let Some(nid) = node_id {
                        self.dispatch_workflow_action(json!({
                            "action": "attach_artifact",
                            "node": nid,
                            "kind": kind,
                            "title": title,
                            "capture_pass": pass,
                            "actor": "harness",
                        }));
                    } else if let Some(target) = self.connected_target.clone() {
                        let out_dir = self.workspace_root.join(".splax").join("tools_cache");
                        let _ = std::fs::create_dir_all(&out_dir);
                        let out_png = out_dir.join("latest_aov_sheet.png");
                        self.bridge.call_rpc(
                            "debug_sheet",
                            target,
                            "engine.render_debug_sheet",
                            json!({
                                "preset": self.tools_ui.aov_preset,
                                "out": out_png.display().to_string(),
                            }),
                        );
                    }
                }
                HarnessToolAction::RunLightingAudit => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "lighting_audit",
                            target,
                            "engine.lighting_audit",
                            json!({}),
                        );
                    }
                }
                HarnessToolAction::SaveLightRig { id, name } => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "light_rig_preset",
                            target,
                            "engine.lighting_rig_preset",
                            json!({ "action": "save", "id": id, "name": name }),
                        );
                    }
                }
                HarnessToolAction::ApplyLightRig { id } => {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "light_rig_preset",
                            target,
                            "engine.lighting_rig_preset",
                            json!({ "action": "apply", "id": id }),
                        );
                    }
                }
                HarnessToolAction::OpenLightbox { title, path } => {
                    self.canvas_ui.lightbox_image = Some((title, path));
                }
                HarnessToolAction::RefreshPresets => {
                    self.color_looks = list_color_looks(&self.workspace_root);
                    self.light_rigs = list_light_rigs(&self.workspace_root);
                    self.status_banner = format!(
                        "Refreshed {} Show Look(s) & {} Master Light Rig(s)",
                        self.color_looks.len(),
                        self.light_rigs.len()
                    );
                }
            }
        }
    }

    fn attach_local_image_to_node(
        &mut self,
        node_id: &str,
        title: &str,
        source_path: &Path,
        actor: &str,
    ) {
        // Copy imported image cleanly into `.splax/runs/<run_id>/artifacts/refs/` so the run is self-contained
        let final_path = if let Some(ref sess) = self.session {
            let refs_dir = run_artifacts_dir(&self.workspace_root, &sess.spec.run_id).join("refs");
            let _ = std::fs::create_dir_all(&refs_dir);
            let fname = source_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("reference.png");
            let dest = refs_dir.join(fname);
            if source_path != dest && std::fs::copy(source_path, &dest).is_ok() {
                dest
            } else {
                source_path.to_path_buf()
            }
        } else {
            source_path.to_path_buf()
        };

        if let Some(target) = self.connected_target.clone() {
            self.bridge.call_rpc(
                "workflow_mut",
                target,
                "engine.harness_workflow",
                json!({
                    "action": "attach_artifact",
                    "node": node_id,
                    "kind": "reference_image",
                    "title": title,
                    "path": final_path.display().to_string(),
                    "actor": actor,
                }),
            );
        } else if let Some(ref mut sess) = self.session {
            if let Some(ref mut wf) = sess.workflow {
                match wf.attach_artifact(
                    Some(node_id),
                    ArtifactKind::ReferenceImage,
                    title,
                    Some(final_path.display().to_string()),
                    None,
                    actor,
                ) {
                    Ok(_) => {
                        let _ = sess.save_to_workspace(&self.workspace_root, true);
                        self.status_banner =
                            format!("Attached reference image '{title}' to '{node_id}'");
                    }
                    Err(e) => self.status_banner = e,
                }
            }
        }
    }

    fn handle_event(&mut self, event: &WindowEvent) -> bool {
        let _ = self.egui_state.on_window_event(&self.window, event);
        match event {
            WindowEvent::CloseRequested => return true,
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    self.surface_config.width = new_size.width;
                    self.surface_config.height = new_size.height;
                    self.surface.configure(&self.device, &self.surface_config);
                }
            }
            WindowEvent::DroppedFile(path) => {
                let ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp") {
                    let target_node = self
                        .session
                        .as_ref()
                        .and_then(|s| s.workflow.as_ref())
                        .map(|wf| {
                            if wf.template.node("color_script").is_some() {
                                "color_script".to_string()
                            } else if wf.template.node("reference").is_some() {
                                "reference".to_string()
                            } else {
                                wf.current_node_id.clone()
                            }
                        })
                        .unwrap_or_else(|| "reference".to_string());
                    let title = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Dropped Reference")
                        .to_string();
                    self.attach_local_image_to_node(&target_node, &title, path, "human_drop");
                } else if ext == "cube" {
                    let lut_str = path.display().to_string();
                    self.tools_ui.lut_path_input = lut_str.clone();
                    let intensity = self.tools_ui.lut_intensity;
                    let domain = self.tools_ui.lut_domain.clone();
                    self.dispatch_tool_actions(vec![HarnessToolAction::ImportCubeLut {
                        path: lut_str,
                        intensity,
                        domain,
                    }]);
                } else {
                    self.status_banner = format!(
                        "Dropped '{}': drop PNG/JPG/WebP/BMP images or .cube 3D LUT files",
                        path.display()
                    );
                }
            }
            _ => {}
        }
        false
    }

    fn render_frame(&mut self) {
        self.process_bridge_replies();
        self.poll_live_state_if_due();

        let output = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.surface_config);
                return;
            }
            Err(_) => return,
        };
        let swap_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let egui_ctx = self.egui_ctx.clone();
        let full_output = egui_ctx.run(raw_input, |ctx| {
            self.draw_ui(ctx);
        });
        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);
        let tris = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.surface_config.width, self.surface_config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("splax_harness_encoder"),
            });
        self.egui_renderer
            .update_buffers(&self.device, &self.queue, &mut encoder, &tris, &screen_desc);
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splax_harness_egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.06,
                            g: 0.07,
                            b: 0.09,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.egui_renderer
                .render(&mut rpass.forget_lifetime(), &tris, &screen_desc);
        }
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        self.queue.submit(Some(encoder.finish()));
        output.present();
    }

    fn draw_ui(&mut self, ctx: &egui::Context) {
        let connected = self.connected_target.is_some();

        // ── Top Bar: Brand + Unreal Connect Studio Link + Scope/Freeze + Tabs ──
        egui::TopBottomPanel::top("harness_top_bar")
            .exact_height(42.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(
                        egui::RichText::new("SplaX Agent Harness")
                            .strong()
                            .size(15.0)
                            .color(egui::Color32::from_rgb(110, 180, 255)),
                    );
                    ui.separator();

                    // Tab Switcher
                    ui.selectable_value(
                        &mut self.active_tab,
                        TopTab::CanvasWorkflow,
                        "Canvas Workflow",
                    );
                    ui.selectable_value(
                        &mut self.active_tab,
                        TopTab::HarnessTools,
                        "Harness Tools",
                    );
                    ui.selectable_value(&mut self.active_tab, TopTab::LiveMonitor, "Live Monitor");
                    ui.selectable_value(
                        &mut self.active_tab,
                        TopTab::TemplatesAndMemory,
                        "Templates & Memory",
                    );

                    ui.separator();
                    if ui.button("+ New Workflow").clicked() {
                        self.show_new_workflow_modal = true;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Emergency Freeze / Resume (live-synced via engine.harness_set_scope)
                        if connected {
                            if self.active_scope != CapabilityScope::ReadOnly {
                                if ui
                                    .button(
                                        egui::RichText::new("Freeze (ReadOnly)")
                                            .color(egui::Color32::from_rgb(250, 110, 105)),
                                    )
                                    .clicked()
                                {
                                    if let Some(target) = self.connected_target.clone() {
                                        self.bridge.call_rpc(
                                            "set_scope",
                                            target,
                                            "engine.harness_set_scope",
                                            json!({ "scope": "read_only" }),
                                        );
                                    }
                                }
                            } else if ui
                                .button(
                                    egui::RichText::new("Resume FullControl")
                                        .color(egui::Color32::from_rgb(95, 220, 135)),
                                )
                                .clicked()
                            {
                                if let Some(target) = self.connected_target.clone() {
                                    self.bridge.call_rpc(
                                        "set_scope",
                                        target,
                                        "engine.harness_set_scope",
                                        json!({ "scope": "full_control" }),
                                    );
                                }
                            }
                            ui.separator();
                        }

                        // Connection Selector ("Unreal Connect")
                        if ui.small_button("Scan").clicked() {
                            self.refresh_instances_and_auto_attach();
                        }
                        let conn_lbl = match &self.connected_target {
                            Some(t) => format!(
                                "● {} [PID {}] · {}",
                                t.app_kind,
                                t.pid.map(|p| p.to_string()).unwrap_or_else(|| "net".into()),
                                if self.live_scene_name.is_empty() {
                                    &t.scene
                                } else {
                                    &self.live_scene_name
                                }
                            ),
                            None => "○ Offline Mode".to_string(),
                        };
                        let conn_col = if connected {
                            egui::Color32::from_rgb(90, 220, 135)
                        } else {
                            egui::Color32::from_rgb(235, 185, 85)
                        };
                        egui::ComboBox::from_id_salt("harness_connect_combo")
                            .selected_text(egui::RichText::new(conn_lbl).color(conn_col).small())
                            .width(230.0)
                            .show_ui(ui, |ui| {
                                if ui.selectable_label(self.connected_target.is_none(), "Offline Mode (Disk only)").clicked() {
                                    self.connected_target = None;
                                }
                                for inst in self.instances.clone() {
                                    let sel = self
                                        .connected_target
                                        .as_ref()
                                        .map(|c| c.endpoint == inst.endpoint)
                                        .unwrap_or(false);
                                    let lbl = format!(
                                        "{} [PID {}] · {}",
                                        inst.app_kind, inst.pid, inst.scene
                                    );
                                    if ui.selectable_label(sel, lbl).clicked() {
                                        if let Some(ref pr) = inst.project_root {
                                            let p = PathBuf::from(pr);
                                            if p.exists() {
                                                self.workspace_root = p;
                                                self.templates = discover_workflow_templates(&self.workspace_root);
                                                self.providers = load_providers_config(&self.workspace_root);
                                            }
                                        }
                                        self.connected_target = Some(inst.into());
                                    }
                                }
                            });
                    });
                });
            });

        // ── Bottom Status Bar ──
        egui::TopBottomPanel::bottom("harness_status_bar")
            .exact_height(24.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(egui::RichText::new(&self.status_banner).small());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "Workspace: {} · Entities: {} · Effective Scope: {}",
                                self.workspace_root.display(),
                                self.live_entity_count,
                                self.effective_scope.label()
                            ))
                            .small()
                            .weak(),
                        );
                    });
                });
            });

        // ── Central View ──
        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            TopTab::CanvasWorkflow => {
                let actions = draw_canvas_view(
                    ctx,
                    ui,
                    &self.workspace_root,
                    self.session.as_mut(),
                    &self.providers,
                    &self.color_looks,
                    &self.light_rigs,
                    connected,
                    &mut self.canvas_ui,
                    &mut self.tools_ui,
                );
                if actions.open_new_workflow_modal {
                    self.show_new_workflow_modal = true;
                }
                if let Some(req_desc) = actions.add_requirement {
                    self.dispatch_workflow_action(json!({
                        "action": "add_requirement",
                        "description": req_desc,
                    }));
                }
                if let Some(node_id) = actions.import_reference_image {
                    if let Some(file) = rfd::FileDialog::new()
                        .set_title("Import Reference Image")
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp"])
                        .pick_file()
                    {
                        let title = file
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("Reference")
                            .to_string();
                        self.attach_local_image_to_node(&node_id, &title, &file, "human");
                    }
                }
                if let Some(node_id) = actions.capture_studio_viewport {
                    self.dispatch_workflow_action(json!({
                        "action": "attach_artifact",
                        "node": node_id,
                        "kind": "reference_image",
                        "title": "Studio Viewport Capture",
                        "capture_viewport": true,
                        "actor": "studio_viewport",
                    }));
                }
                if let Some((node_id, prov_idx, prompt)) = actions.generate_reference_via_provider {
                    if let Some(provider) = self.providers.image_providers.get(prov_idx).cloned() {
                        let run_id = self
                            .session
                            .as_ref()
                            .map(|s| s.spec.run_id.clone())
                            .unwrap_or_else(|| "default".into());
                        let seq = self
                            .session
                            .as_ref()
                            .and_then(|s| s.workflow.as_ref())
                            .map(|w| w.next_artifact_seq)
                            .unwrap_or(1);
                        let out_path = run_artifacts_dir(&self.workspace_root, &run_id)
                            .join("refs")
                            .join(format!("gen_ref_{seq:04}.png"));
                        let title = format!("Generated ({})", provider.label);
                        self.status_banner =
                            format!("Generating reference image via '{}'...", provider.label);
                        self.bridge.generate_reference(
                            provider,
                            prompt,
                            out_path,
                            None,
                            node_id,
                            title,
                        );
                    }
                }
                if let Some((node_id, approved)) = actions.approve_node {
                    self.dispatch_workflow_action(json!({
                        "action": "approve_node",
                        "node": node_id,
                        "approved": approved,
                        "actor": "director",
                    }));
                }
                if actions.advance_current_node {
                    self.dispatch_workflow_action(json!({
                        "action": "advance",
                        "actor": "director",
                    }));
                }
                if actions.skip_optional_current_node {
                    self.dispatch_workflow_action(json!({
                        "action": "skip_optional",
                        "actor": "director",
                    }));
                }
                if let Some((tid, title, sub, pos)) = actions.add_tool_card {
                    self.dispatch_workflow_action(json!({
                        "action": "add_tool_card",
                        "tool_id": tid,
                        "title": title,
                        "subtitle": sub,
                        "pos": [pos[0], pos[1]],
                    }));
                }
                if let Some(rm_id) = actions.remove_tool_card {
                    self.dispatch_workflow_action(json!({
                        "action": "remove_tool_card",
                        "node": rm_id,
                    }));
                }
                if let Some(ckpt_name) = actions.save_checkpoint {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "checkpoint",
                            target,
                            "engine.exec",
                            json!({ "op": "create_checkpoint", "name": ckpt_name }),
                        );
                    }
                }
                if let Some((target_node, reason)) = actions.manual_rework {
                    self.dispatch_workflow_action(json!({
                        "action": "rework",
                        "node": target_node,
                        "reason": reason,
                        "actor": "director",
                    }));
                }
                if let Some((target_node, reason)) = actions.admin_override {
                    self.dispatch_workflow_action(json!({
                        "action": "override",
                        "node": target_node,
                        "reason": reason,
                        "actor": "admin",
                    }));
                }
                if let Some((node_id, pos)) = actions.move_card {
                    self.dispatch_workflow_action(json!({
                        "action": "move_card",
                        "node": node_id,
                        "pos": [pos[0], pos[1]],
                    }));
                }
                if let Some(eid) = actions.focus_entity_in_studio {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "focus_entity",
                            target,
                            "engine.harness_focus_entity",
                            json!({ "entity_id": eid, "frame_camera": true }),
                        );
                    }
                }
                if let Some(msg) = actions.copy_prompt_feedback {
                    self.status_banner = msg;
                }
                if !actions.tool_actions.is_empty() {
                    self.dispatch_tool_actions(actions.tool_actions);
                }
            }
            TopTab::HarnessTools => {
                let tool_actions = draw_tools_workspace(
                    ctx,
                    ui,
                    &self.workspace_root,
                    connected,
                    &self.color_looks,
                    &self.light_rigs,
                    &mut self.canvas_ui.textures,
                    &mut self.tools_ui,
                );
                if !tool_actions.is_empty() {
                    self.dispatch_tool_actions(tool_actions);
                }
            }
            TopTab::LiveMonitor => {
                let actions = draw_monitor_view(
                    ui,
                    &self.monitor_stats,
                    &self.monitor_events,
                    &self.locked_entities,
                    connected,
                    &mut self.monitor_ui,
                );
                if let Some(eid) = actions.focus_entity_in_studio {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "focus_entity",
                            target,
                            "engine.harness_focus_entity",
                            json!({ "entity_id": eid, "frame_camera": true }),
                        );
                    }
                }
            }
            TopTab::TemplatesAndMemory => {
                let actions = draw_templates_view(
                    ui,
                    &self.workspace_root,
                    &self.templates,
                    &self.providers,
                    &self.light_rigs,
                    connected,
                    &mut self.templates_ui,
                );
                if actions.reload_templates {
                    self.templates = discover_workflow_templates(&self.workspace_root);
                    self.light_rigs = list_light_rigs(&self.workspace_root);
                    self.status_banner =
                        format!("Reloaded {} workflow templates & {} light rigs", self.templates.len(), self.light_rigs.len());
                }
                if let Some(rig_id) = actions.apply_light_rig_id {
                    if let Some(target) = self.connected_target.clone() {
                        self.bridge.call_rpc(
                            "light_rig_preset",
                            target,
                            "engine.lighting_rig_preset",
                            json!({ "action": "apply", "id": rig_id }),
                        );
                    }
                }
                if let Some(tpl_id) = actions.start_run_with_template {
                    self.new_wf_template_id = tpl_id;
                    self.show_new_workflow_modal = true;
                }
                if let Some((base_id, new_id, new_name)) = actions.export_custom_template {
                    if let Some(mut tpl) = self.templates.iter().find(|t| t.id == base_id).cloned() {
                        tpl.id = new_id;
                        if !new_name.is_empty() {
                            tpl.name = new_name;
                        }
                        match save_workflow_template(&self.workspace_root, &tpl) {
                            Ok(p) => {
                                self.templates = discover_workflow_templates(&self.workspace_root);
                                self.status_banner =
                                    format!("Saved custom workflow template -> {}", p.display());
                            }
                            Err(e) => self.status_banner = format!("Template save error: {e}"),
                        }
                    }
                }
                if let Some(prov) = actions.add_provider {
                    self.providers.image_providers.push(prov);
                    let _ = save_providers_config(&self.workspace_root, &self.providers);
                    self.status_banner = "Saved Reference Image Provider config".to_string();
                }
                if let Some(idx) = actions.remove_provider_idx {
                    if idx < self.providers.image_providers.len() {
                        self.providers.image_providers.remove(idx);
                        let _ = save_providers_config(&self.workspace_root, &self.providers);
                        self.status_banner = "Removed Reference Image Provider".to_string();
                    }
                }
            }
        });

        // ── New Workflow Run Modal ──
        if self.show_new_workflow_modal {
            let mut open = true;
            egui::Window::new("Start New Extensible Workflow Run")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label("Workflow Template (Built-in + `.splax/workflows/*.workflow.json`):");
                    egui::ComboBox::from_id_salt("new_wf_template_combo")
                        .selected_text(&self.new_wf_template_id)
                        .width(340.0)
                        .show_ui(ui, |ui| {
                            for t in &self.templates {
                                ui.selectable_value(
                                    &mut self.new_wf_template_id,
                                    t.id.clone(),
                                    format!("{} [{}]", t.name, t.id),
                                );
                            }
                        });
                    ui.add_space(6.0);
                    ui.label("Goal / Brief:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_wf_goal).desired_width(360.0),
                    );
                    ui.label("Initial Requirement / Contract:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_wf_req1).desired_width(360.0),
                    );
                    ui.label("Style Preset:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_wf_style).desired_width(220.0),
                    );
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let can_create = !self.new_wf_goal.trim().is_empty();
                        if ui
                            .add_enabled(can_create, egui::Button::new("Create Workflow Run"))
                            .clicked()
                        {
                            let reqs: Vec<String> = if self.new_wf_req1.trim().is_empty() {
                                Vec::new()
                            } else {
                                vec![self.new_wf_req1.trim().to_string()]
                            };
                            self.dispatch_workflow_action(json!({
                                "action": "init",
                                "template": self.new_wf_template_id,
                                "goal": self.new_wf_goal.trim(),
                                "style": self.new_wf_style.trim(),
                                "requirements": reqs,
                            }));
                            self.active_tab = TopTab::CanvasWorkflow;
                            self.show_new_workflow_modal = false;
                        }
                        if ui.button("Cancel").clicked() {
                            self.show_new_workflow_modal = false;
                        }
                    });
                });
            if !open {
                self.show_new_workflow_modal = false;
            }
        }
        draw_lightbox_modal(ctx, &mut self.canvas_ui);
    }
}

fn install_harness_fonts_and_theme(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let bytes = engine_ui::default_font_bytes();
    if !bytes.is_empty() {
        fonts.font_data.insert(
            "smiley_sans".to_owned(),
            Arc::new(egui::FontData::from_static(bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(0, "smiley_sans".to_owned());
        let mono = fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default();
        let idx = if mono.is_empty() { 0 } else { 1 };
        mono.insert(idx, "smiley_sans".to_owned());
    }
    ctx.set_fonts(fonts);

    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = egui::Color32::from_rgb(20, 22, 28);
    visuals.panel_fill = egui::Color32::from_rgb(20, 22, 28);
    visuals.selection.bg_fill = egui::Color32::from_rgb(48, 102, 185);
    ctx.set_visuals(visuals);
}

struct HarnessApp {
    cli: Option<CliArgs>,
    state: Option<HarnessAppState>,
}

impl ApplicationHandler for HarnessApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("SplaX Agent Harness — External Unreal-Canvas Workflow & Monitor")
            .with_inner_size(PhysicalSize::new(1440, 900));
        let window = Arc::new(event_loop.create_window(attrs).expect("create_window"));
        let cli = self.cli.take().unwrap_or_else(CliArgs::parse);
        self.state = Some(HarnessAppState::new(window, cli));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if matches!(event, WindowEvent::RedrawRequested) {
            state.render_frame();
            return;
        }
        if state.handle_event(&event) {
            event_loop.exit();
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref state) = self.state {
            state.window.request_redraw();
        }
    }
}

fn main() {
    let cli = CliArgs::parse();
    if cli.show_help {
        print_harness_usage();
        return;
    }
    if cli.show_version {
        println!("splax-harness {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let event_loop = EventLoop::new().expect("EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = HarnessApp {
        cli: Some(cli),
        state: None,
    };
    event_loop.run_app(&mut app).expect("run_app");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harness_cli_args_parse_flags_and_help() {
        let a = CliArgs::parse_from(["-a", "1234", "-p", "proj", "-w", "lighting_cinematic"]);
        assert_eq!(a.attach, "1234");
        assert_eq!(a.project, Some(PathBuf::from("proj")));
        assert_eq!(a.initial_workflow.as_deref(), Some("lighting_cinematic"));
        assert!(!a.show_help);
        assert!(!a.show_version);

        let b = CliArgs::parse_from(["--help"]);
        assert!(b.show_help);

        let c = CliArgs::parse_from(["-V"]);
        assert!(c.show_version);
    }
}
