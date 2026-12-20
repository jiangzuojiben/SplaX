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
mod i18n;
mod ipc_bridge;
mod monitor_view;
mod templates_view;
mod tools;

use canvas_view::{CanvasViewState, draw_canvas_view, draw_lightbox_modal};
use engine_command::{CapabilityScope, ToolAccessMode};
use crate::i18n::{UiLanguage, current_language, init_language_from_disk, reload_language_from_disk, set_and_save_language, t, tf};
use engine_pipeline::{
    AgentCallEvent, AgentCallSource, ArtifactKind, CallStatus, GateEvalContext,
    HarnessMonitorStats, HarnessProvidersFile, HarnessSession, MasterLightRigPreset, NodeStatus,
    ShowLookPreset, WorkflowAuditKind, WorkflowDefinition, WorkflowNodeKind,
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

pub(crate) fn scope_label(scope: CapabilityScope) -> &'static str {
    match scope {
        CapabilityScope::ReadOnly => t("harness.app.readonly_freeze") /* ReadOnly (Freeze) */,
        CapabilityScope::GradingAuthor => {
            t("harness.app.gradingauthor_color_post_only") /* GradingAuthor (Color/Post Only) */
        }
        CapabilityScope::LightingAuthor => {
            t("harness.app.lightingauthor_geom_locked") /* LightingAuthor (Geom Locked) */
        }
        CapabilityScope::SceneAuthor => t("harness.app.sceneauthor") /* SceneAuthor */,
        CapabilityScope::ScriptAuthor => t("harness.app.scriptauthor_ptc") /* ScriptAuthor (+PTC) */,
        CapabilityScope::FullControl => t("harness.app.fullcontrol") /* FullControl */,
    }
}

pub(crate) fn node_status_label(st: NodeStatus) -> &'static str {
    match st {
        NodeStatus::Locked => t("harness.app.locked") /* LOCKED */,
        NodeStatus::Active => t("harness.app.active") /* ACTIVE */,
        NodeStatus::AwaitingApproval => t("harness.app.needs_approval") /* NEEDS APPROVAL */,
        NodeStatus::Passed => t("harness.app.passed") /* PASSED */,
        NodeStatus::Skipped => t("harness.app.skipped") /* SKIPPED */,
        NodeStatus::Failed => t("harness.app.failed") /* FAILED */,
        NodeStatus::Reworking => t("harness.app.reworking") /* REWORKING */,
        NodeStatus::EscalatedToHuman => t("harness.app.escalated") /* ESCALATED */,
    }
}

pub(crate) fn node_kind_label(kind: WorkflowNodeKind) -> &'static str {
    match kind {
        WorkflowNodeKind::DesignBrief => t("harness.app.tool_card_design") /* Tool Card · Design */,
        WorkflowNodeKind::ReferenceBoard => t("harness.app.tool_action_reference") /* Tool/Action · Reference */,
        WorkflowNodeKind::ExecutionStage => t("harness.app.action_card_execute") /* Action Card · Execute */,
        WorkflowNodeKind::VerificationGate => t("harness.app.gate_card_verify") /* Gate Card · Verify */,
        WorkflowNodeKind::FinalizeCurate => t("harness.app.utility_finalize") /* Utility · Finalize */,
        WorkflowNodeKind::ToolCard => t("harness.app.canvas_tool_modular") /* Canvas Tool · Modular */,
    }
}

pub(crate) fn artifact_kind_label(kind: ArtifactKind) -> &'static str {
    match kind {
        ArtifactKind::DesignDoc => t("harness.app.design_doc") /* Design Doc */,
        ArtifactKind::ReferenceImage => t("harness.app.reference_image") /* Reference Image */,
        ArtifactKind::ColorScript => t("harness.app.color_script") /* Color Script */,
        ArtifactKind::ViewportCapture => t("harness.app.viewport_capture") /* Viewport Capture */,
        ArtifactKind::EntitySheet => t("harness.app.entity_sheet") /* Entity Sheet */,
        ArtifactKind::LightingAovSheet => t("common.n_3x3_lighting_aov") /* 3x3 Lighting AOV */,
        ArtifactKind::ClayPass => t("harness.app.clay_lightingonly") /* Clay (LightingOnly) */,
        ArtifactKind::FalseColorPass => t("harness.app.false_color_ev") /* False Color EV */,
        ArtifactKind::BeforeAfterDiff => t("harness.app.before_after_diff") /* Before/After Diff */,
        ArtifactKind::VerificationReport => t("harness.app.verify_report") /* Verify Report */,
        ArtifactKind::Checkpoint => t("harness.app.checkpoint") /* Checkpoint */,
        ArtifactKind::LightRigPreset => t("harness.app.master_light_rig") /* Master Light Rig */,
        ArtifactKind::ScopesSheet => t("common.n_4_panel_video_scopes") /* 4-Panel Video Scopes */,
        ArtifactKind::CubeLut => t("harness.app.cube_3d_lut") /* .cube 3D LUT */,
        ArtifactKind::ColorLookPreset => t("harness.app.show_look_preset") /* Show Look Preset */,
        ArtifactKind::ScriptFile => t("harness.app.luau_script") /* Luau Script */,
        ArtifactKind::Note => t("harness.app.note") /* Note */,
    }
}

pub(crate) fn call_status_label(st: CallStatus) -> &'static str {
    match st {
        CallStatus::Ok => t("harness.app.ok") /* OK */,
        CallStatus::DryRunOk => t("harness.app.dry_run") /* DRY-RUN */,
        CallStatus::ValidationFailed => t("harness.app.validation") /* VALIDATION */,
        CallStatus::ScopeDenied => t("harness.app.denied") /* DENIED */,
        CallStatus::LockBlocked => t("harness.app.locked_2") /* LOCKED */,
        CallStatus::RuntimeError => t("harness.app.error") /* ERROR */,
    }
}

pub(crate) fn access_mode_label(mode: ToolAccessMode) -> &'static str {
    match mode {
        ToolAccessMode::Read => t("harness.app.read") /* Read */,
        ToolAccessMode::SceneWrite => t("harness.app.scenewrite") /* SceneWrite */,
        ToolAccessMode::ScriptExec => t("harness.app.scriptexec") /* ScriptExec */,
        ToolAccessMode::AssetWrite => t("harness.app.assetwrite") /* AssetWrite */,
        ToolAccessMode::Admin => t("harness.app.admin") /* Admin */,
    }
}

pub(crate) fn call_source_label(src: AgentCallSource) -> &'static str {
    match src {
        AgentCallSource::Mcp => "MCP",
        AgentCallSource::Rpc => "RPC",
        AgentCallSource::Cli => "CLI",
        AgentCallSource::Ptc => "PTC",
        AgentCallSource::Studio => "Studio",
    }
}

pub(crate) fn audit_kind_label(kind: WorkflowAuditKind) -> &'static str {
    match kind {
        WorkflowAuditKind::Initialized => t("harness.app.initialized") /* Initialized */,
        WorkflowAuditKind::ArtifactAttached => t("harness.app.artifactattached") /* ArtifactAttached */,
        WorkflowAuditKind::HumanApproved => t("harness.app.humanapproved") /* HumanApproved */,
        WorkflowAuditKind::StageAdvanced => t("harness.app.stageadvanced") /* StageAdvanced */,
        WorkflowAuditKind::OptionalNodeSkipped => t("harness.app.optionalnodeskipped") /* OptionalNodeSkipped */,
        WorkflowAuditKind::AutoReworkTriggered => t("harness.app.autoreworktriggered") /* AutoReworkTriggered */,
        WorkflowAuditKind::ManualReworkTriggered => t("harness.app.manualreworktriggered") /* ManualReworkTriggered */,
        WorkflowAuditKind::AdminOverride => t("harness.app.adminoverride") /* AdminOverride */,
        WorkflowAuditKind::EscalatedToHuman => t("harness.app.escalatedtohuman") /* EscalatedToHuman */,
    }
}

fn harness_window_title() -> &'static str {
    t("harness.app.splax_agent_harness_2d_workflow") /* SplaX Agent Harness — 2D Workflow Canvas & Live Monitor */
}

fn resolve_workspace_root(project_arg: Option<&Path>) -> PathBuf {
    project_arg
        .map(Path::to_path_buf)
        .or_else(|| {
            engine_vfs::ProjectContext::discover(None)
                .ok()
                .and_then(|p| p.vfs.project_root().map(Path::to_path_buf))
        })
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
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
    last_language: UiLanguage,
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

        let workspace_root = resolve_workspace_root(cli.project.as_deref());
        let last_language = init_language_from_disk(Some(&workspace_root));
        window.set_title(harness_window_title());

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
            new_wf_goal: t("harness.app.stylized_stone_archway_hero_prop") /* Stylized stone archway hero prop */.to_string(),
            new_wf_req1: t("harness.app.hero_archway_pillars_grounded_cleanly") /* Hero archway pillars grounded cleanly on courtyard plaza */
            .to_string(),
            new_wf_style: "smooth_3dgs".to_string(),
            status_banner: t("harness.app.standalone_agent_harness_ready_discovering") /* Standalone Agent Harness ready (discovering SplaX Studio instances...) */
            .to_string(),
            last_language,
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
            let kind = &desc.app_kind;
            let pid = desc.pid;
            let scene = &desc.scene;
            self.status_banner = tf("harness.app.connected_kind_pid_pid_scene", &[("kind", &kind), ("pid", &pid), ("scene", &scene)]) /* Connected to {kind} [PID {pid}] · scene: {scene} */;
            self.connected_target = Some(desc.into());
        } else {
            self.connected_target = None;
            let ws = self.workspace_root.display();
            self.status_banner = tf("harness.app.offline_mode_workspace_ws_launch", &[("ws", &ws)]) /* Offline Mode (workspace: {ws}) — launch SplaX Studio to live-bridge */;
        }
    }

    fn apply_language_switch(&mut self, lang: UiLanguage) {
        let res = set_and_save_language(lang, Some(&self.workspace_root));
        self.last_language = current_language();
        self.window.set_title(harness_window_title());
        let native = lang.native_label();
        self.status_banner = match res {
            Ok(_) => tf("harness.app.ui_language_switched_native_saved", &[("native", &native)]) /* UI language switched to {native} (saved & synced with SplaX Studio) */,
            Err(e) => tf("harness.app.switched_native_but_saving_language", &[("native", &native), ("e", &e)]) /* Switched to {native}, but saving language preference failed: {e} */,
        };
    }

    fn sync_language_from_disk(&mut self) {
        let lang = reload_language_from_disk(Some(&self.workspace_root));
        self.last_language = lang;
        self.window.set_title(harness_window_title());
        let native = lang.native_label();
        self.status_banner = tf("harness.app.synced_ui_language_from_shared", &[("native", &native)]) /* Synced UI language from shared config: {native} */;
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
                                self.status_banner = tf("harness.app.disconnected_from_studio_err_switched", &[("err", &err)]) /* Disconnected from Studio ({err}) — switched to Offline Mode */;
                            } else {
                                self.status_banner = tf("harness.app.rpc_method_error_err", &[("method", &method), ("err", &err)]) /* RPC {method} error: {err} */;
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
                        self.status_banner = tf("harness.app.provider_generation_failed_e", &[("e", &e)]) /* Provider generation failed: {e} */;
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
                    let lbl = scope_label(sc);
                    self.status_banner = tf("harness.app.studio_agent_scope_updated_lbl", &[("lbl", &lbl)]) /* Studio Agent Scope updated -> {lbl} */;
                }
            }
            "focus_entity" => {
                let name = val
                    .get("entity_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or_else(|| t("harness.app.entity") /* Entity */);
                let eid = val.get("entity_id").and_then(|v| v.as_u64()).unwrap_or(0);
                self.status_banner = tf("harness.app.focused_eid_name_splax_studio", &[("eid", &eid), ("name", &name)]) /* Focused #{eid} ({name}) in SplaX Studio */;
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
                    self.status_banner = tf("harness.app.admin_override_recorded_msg", &[("msg", &msg)]) /* Admin override recorded: {msg} */;
                } else {
                    self.status_banner = tf("harness.app.workflow_updated_via_method", &[("method", &method)]) /* Workflow updated via {method} */;
                }
            }
            "checkpoint" => {
                self.status_banner = t("harness.app.saved_scene_checkpoint_splax_studio") /* Saved scene checkpoint in SplaX Studio */
                .to_string();
            }
            "lighting_audit" => {
                let sum = val
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or_else(|| t("harness.app.lighting_qc_completed") /* Lighting QC completed */)
                    .to_string();
                self.tools_ui.last_lighting_qc = Some(val);
                self.status_banner = sum;
            }
            "lookdev_rig" => {
                let act = val.get("action").and_then(|v| v.as_str()).unwrap_or("ok");
                self.status_banner = tf("harness.app.lookdev_calibration_rig_act_updated", &[("act", &act)]) /* Lookdev Calibration Rig ({act}) updated in Studio */;
            }
            "light_rig_preset" => {
                self.light_rigs = list_light_rigs(&self.workspace_root);
                if let Some(p) = val.get("path").and_then(|v| v.as_str()) {
                    self.status_banner = tf("harness.app.saved_master_light_rig_p", &[("p", &p)]) /* Saved Master Light Rig -> {p} */;
                } else if let Some(n) = val.get("applied_name").and_then(|v| v.as_str()) {
                    self.status_banner = tf("harness.app.applied_master_light_rig_n", &[("n", &n)]) /* Applied Master Light Rig '{n}' to Studio */;
                }
            }
            "color_scopes" => {
                if let Some(p) = val.get("path").and_then(|v| v.as_str()) {
                    self.tools_ui.last_scopes_png = Some(PathBuf::from(p));
                    self.status_banner = tf("harness.app.captured_4_panel_video_scopes", &[("p", &p)]) /* Captured 4-Panel Video Scopes -> {p} */;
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
                    .unwrap_or_else(|| t("harness.app.di_color_grading_qc_completed") /* DI Color Grading QC completed */)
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
                    "import" => tf("harness.app.loaded_cube_3d_lut_into", &[("path", &path)]) /* Loaded .cube 3D LUT into GPU 32³ baker -> {path} */,
                    "clear" => t("harness.app.cleared_external_cube_3d_lut") /* Cleared external .cube 3D LUT (restored identity) */
                    .to_string(),
                    "export" => tf("harness.app.exported_33_cube_3d_lut", &[("path", &path)]) /* Exported 33³ .cube 3D LUT -> {path} */,
                    _ => tf("harness.app.color_lut_act_completed", &[("act", &act)]) /* Color LUT ({act}) completed */,
                };
            }
            "color_look_preset" => {
                self.color_looks = list_color_looks(&self.workspace_root);
                if let Some(p) = val.get("path").and_then(|v| v.as_str()) {
                    self.status_banner = tf("harness.app.saved_show_look_preset_p", &[("p", &p)]) /* Saved Show Look preset -> {p} */;
                } else if let Some(n) = val.get("applied_name").and_then(|v| v.as_str()) {
                    self.status_banner = tf("harness.app.applied_show_look_n_studio", &[("n", &n)]) /* Applied Show Look '{n}' to Studio */;
                }
            }
            "debug_sheet" => {
                if let Some(p) = val.get("path").and_then(|v| v.as_str()) {
                    self.tools_ui.last_aov_png = Some(PathBuf::from(p));
                    self.status_banner = tf("harness.app.captured_3x3_aov_sheet_p", &[("p", &p)]) /* Captured 3x3 AOV sheet -> {p} */;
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
                    self.status_banner = tf("harness.app.unknown_template_tpl_id", &[("tpl_id", &tpl_id)]) /* Unknown template '{tpl_id}' */;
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
                self.status_banner = tf("harness.app.initialized_offline_workflow_tpl_id", &[("tpl_id", &tpl_id)]) /* Initialized offline workflow '{tpl_id}' */;
            }
            "add_requirement" => {
                if let Some(ref mut sess) = self.session {
                    if let Some(desc) = action_payload.get("description").and_then(|v| v.as_str()) {
                        let id = format!("req_{:02}", sess.spec.requirements.len() + 1);
                        sess.add_requirement(id, desc, Vec::new());
                        let _ = sess.save_to_workspace(&self.workspace_root, true);
                        self.status_banner = tf("harness.app.added_requirement_desc", &[("desc", &desc)]) /* Added requirement: {desc} */;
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
                            let state_lbl = if approved {
                                t("harness.app.approved") /* Approved */
                            } else {
                                t("harness.app.unapproved") /* Unapproved */
                            };
                            self.status_banner = tf("harness.app.set_approval_state_lbl_node", &[("state_lbl", &state_lbl), ("node", &format!("{:?}", node))]) /* Set approval={state_lbl} on {node} */;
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
                                self.status_banner = tf("harness.app.admin_override_reason", &[("reason", &a.reason)]) /* Admin override: {reason} */;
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
                                self.status_banner = tf("harness.app.added_canvas_toolcard_nid", &[("nid", &nid)]) /* Added Canvas ToolCard '{nid}' */;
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
                                self.status_banner = tf("harness.app.removed_toolcard_node", &[("node", &node)]) /* Removed ToolCard '{node}' */;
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
                            "title": t("common.n_4_panel_video_scopes") /* 4-Panel Video Scopes */,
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
                    let looks_n = self.color_looks.len();
                    let rigs_n = self.light_rigs.len();
                    self.status_banner = tf("harness.app.refreshed_looks_n_show_look", &[("looks_n", &looks_n), ("rigs_n", &rigs_n)]) /* Refreshed {looks_n} Show Look(s) & {rigs_n} Master Light Rig(s) */;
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
                        self.status_banner = tf("harness.app.attached_reference_image_title_node", &[("title", &title), ("node_id", &node_id)]) /* Attached reference image '{title}' to '{node_id}' */;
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
                    let p = path.display();
                    self.status_banner = tf("harness.app.dropped_p_drop_png_jpg", &[("p", &p)]) /* Dropped '{p}': drop PNG/JPG/WebP/BMP images or .cube 3D LUT files */;
                }
            }
            _ => {}
        }
        false
    }

    fn render_frame(&mut self) {
        self.process_bridge_replies();
        self.poll_live_state_if_due();

        let cur_lang = current_language();
        if cur_lang != self.last_language {
            self.last_language = cur_lang;
            self.window.set_title(harness_window_title());
        }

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
                        egui::RichText::new(t("harness.app.splax_agent_harness") /* SplaX Agent Harness */)
                            .strong()
                            .size(15.0)
                            .color(egui::Color32::from_rgb(110, 180, 255)),
                    );
                    ui.separator();

                    // Tab Switcher
                    ui.selectable_value(
                        &mut self.active_tab,
                        TopTab::CanvasWorkflow,
                        t("harness.app.canvas_workflow") /* Canvas Workflow */,
                    );
                    ui.selectable_value(
                        &mut self.active_tab,
                        TopTab::HarnessTools,
                        t("harness.app.harness_tools") /* Harness Tools */,
                    );
                    ui.selectable_value(
                        &mut self.active_tab,
                        TopTab::LiveMonitor,
                        t("harness.app.live_monitor") /* Live Monitor */,
                    );
                    ui.selectable_value(
                        &mut self.active_tab,
                        TopTab::TemplatesAndMemory,
                        t("harness.app.templates_memory") /* Templates & Memory */,
                    );

                    ui.separator();
                    if ui.button(t("harness.app.new_workflow") /* + New Workflow */).clicked() {
                        self.show_new_workflow_modal = true;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Live Language Switcher (中文 / EN) synced with SplaX Studio
                        let cur_lang = current_language();
                        let lang_tip = t("harness.app.switch_ui_language_live_shared") /* Switch UI language live (shared preference with SplaX Studio) */;
                        if ui
                            .selectable_label(cur_lang == UiLanguage::EnUs, UiLanguage::EnUs.short_badge())
                            .on_hover_text(lang_tip)
                            .clicked()
                            && cur_lang != UiLanguage::EnUs
                        {
                            self.apply_language_switch(UiLanguage::EnUs);
                        }
                        if ui
                            .selectable_label(cur_lang == UiLanguage::ZhCn, UiLanguage::ZhCn.short_badge())
                            .on_hover_text(lang_tip)
                            .clicked()
                            && cur_lang != UiLanguage::ZhCn
                        {
                            self.apply_language_switch(UiLanguage::ZhCn);
                        }
                        ui.separator();

                        // Emergency Freeze / Resume (live-synced via engine.harness_set_scope)
                        if connected {
                            if self.active_scope != CapabilityScope::ReadOnly {
                                if ui
                                    .button(
                                        egui::RichText::new(t("harness.app.freeze_readonly") /* Freeze (ReadOnly) */)
                                            .color(egui::Color32::from_rgb(250, 110, 105)),
                                    )
                                    .on_hover_text(t("harness.app.immediately_freeze_attached_studio_into") /* Immediately freeze attached Studio into ReadOnly scope to block all agent mutations */)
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
                                    egui::RichText::new(t("harness.app.resume_fullcontrol") /* Resume FullControl */)
                                        .color(egui::Color32::from_rgb(95, 220, 135)),
                                )
                                .on_hover_text(t("harness.app.lift_readonly_freeze_resume_fullcontrol") /* Lift ReadOnly freeze and resume FullControl in Studio (still bounded by active workflow stage) */)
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
                        if ui
                            .small_button(t("harness.app.scan") /* Scan */)
                            .on_hover_text(t("harness.app.re_scan_running_splax_studio") /* Re-scan running SplaX Studio / Player instances */)
                            .clicked()
                        {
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
                            None => t("harness.app.offline_mode") /* ○ Offline Mode */.to_string(),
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
                                if ui
                                    .selectable_label(
                                        self.connected_target.is_none(),
                                        t("harness.app.offline_mode_disk_only") /* Offline Mode (Disk only) */,
                                    )
                                    .clicked()
                                {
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
                        let ws = self.workspace_root.display();
                        let ent_n = self.live_entity_count;
                        let eff_lbl = scope_label(self.effective_scope);
                        let resp = ui.label(
                            egui::RichText::new(tf("harness.app.workspace_ws_entities_ent_n", &[("ws", &ws), ("ent_n", &ent_n), ("eff_lbl", &eff_lbl)]) /* Workspace: {ws} · Entities: {ent_n} · Effective Scope: {eff_lbl} */)
                            .small()
                            .weak(),
                        );
                        if let Some(ref hint) = self.workflow_gate_hint {
                            resp.on_hover_text(hint);
                        }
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
                        .set_title(t("harness.app.import_reference_image") /* Import Reference Image */)
                        .add_filter(
                            t("harness.app.images") /* Images */,
                            &["png", "jpg", "jpeg", "webp", "bmp"],
                        )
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
                        "title": t("harness.app.studio_viewport_capture") /* Studio Viewport Capture */,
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
                        let prov_lbl = provider.label.clone();
                        let title = tf("harness.app.generated_prov_lbl", &[("prov_lbl", &prov_lbl)]) /* Generated ({prov_lbl}) */;
                        self.status_banner = tf("harness.app.generating_reference_image_via_prov", &[("prov_lbl", &prov_lbl)]) /* Generating reference image via '{prov_lbl}'... */;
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
                if let Some(lang) = actions.set_language {
                    self.apply_language_switch(lang);
                }
                if actions.reload_language {
                    self.sync_language_from_disk();
                }
                if actions.reload_templates {
                    self.templates = discover_workflow_templates(&self.workspace_root);
                    self.light_rigs = list_light_rigs(&self.workspace_root);
                    let tpl_n = self.templates.len();
                    let rig_n = self.light_rigs.len();
                    self.status_banner = tf("harness.app.reloaded_tpl_n_workflow_templates", &[("tpl_n", &tpl_n), ("rig_n", &rig_n)]) /* Reloaded {tpl_n} workflow templates & {rig_n} light rigs */;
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
                                let disp = p.display();
                                self.status_banner = tf("harness.app.saved_custom_workflow_template_disp", &[("disp", &disp)]) /* Saved custom workflow template -> {disp} */;
                            }
                            Err(e) => {
                                self.status_banner = tf("harness.app.template_save_error_e", &[("e", &e)]) /* Template save error: {e} */;
                            }
                        }
                    }
                }
                if let Some(prov) = actions.add_provider {
                    self.providers.image_providers.push(prov);
                    let _ = save_providers_config(&self.workspace_root, &self.providers);
                    self.status_banner = t("harness.app.saved_reference_image_provider_config") /* Saved Reference Image Provider config */
                    .to_string();
                }
                if let Some(idx) = actions.remove_provider_idx {
                    if idx < self.providers.image_providers.len() {
                        self.providers.image_providers.remove(idx);
                        let _ = save_providers_config(&self.workspace_root, &self.providers);
                        self.status_banner = t("harness.app.removed_reference_image_provider") /* Removed Reference Image Provider */
                        .to_string();
                    }
                }
            }
        });

        // ── New Workflow Run Modal ──
        if self.show_new_workflow_modal {
            let mut open = true;
            let selected_tpl_label = self
                .templates
                .iter()
                .find(|t| t.id == self.new_wf_template_id)
                .map(|t| format!("{} [{}]", t.name, t.id))
                .unwrap_or_else(|| self.new_wf_template_id.clone());
            egui::Window::new(t("harness.app.start_new_extensible_workflow_run") /* Start New Extensible Workflow Run */)
            .id(egui::Id::new("harness_new_workflow_modal"))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                ui.label(t("harness.app.workflow_template_built_splax_workflows") /* Workflow Template (Built-in + `.splax/workflows/ *.workflow.json`): */);
                egui::ComboBox::from_id_salt("new_wf_template_combo")
                    .selected_text(selected_tpl_label)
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
                ui.label(t("harness.app.goal_brief") /* Goal / Brief: */);
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_wf_goal).desired_width(360.0),
                );
                ui.label(t("harness.app.initial_requirement_contract") /* Initial Requirement / Contract: */);
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_wf_req1).desired_width(360.0),
                );
                ui.label(t("harness.app.style_preset") /* Style Preset: */);
                ui.add(
                    egui::TextEdit::singleline(&mut self.new_wf_style).desired_width(220.0),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    let can_create = !self.new_wf_goal.trim().is_empty();
                    if ui
                        .add_enabled(
                            can_create,
                            egui::Button::new(t("harness.app.create_workflow_run") /* Create Workflow Run */),
                        )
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
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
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

#[cfg(not(target_arch = "wasm32"))]
fn load_system_cjk_fallback_bytes() -> Option<Vec<u8>> {
    #[cfg(target_os = "windows")]
    let candidates: &[&str] = &[
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\Deng.ttf",
    ];
    #[cfg(target_os = "macos")]
    let candidates: &[&str] = &[
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ];
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let candidates: &[&str] = &[
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ];

    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            if engine_ui::is_valid_cjk_font_bytes(&bytes, 0) {
                return Some(bytes);
            }
        }
    }
    None
}

fn install_harness_fonts_and_theme(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let bytes = engine_ui::default_font_bytes();
    let mut smiley_mono_idx = 0usize;
    let has_smiley = !bytes.is_empty();
    if has_smiley {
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
        smiley_mono_idx = if mono.is_empty() { 0 } else { 1 };
        mono.insert(smiley_mono_idx, "smiley_sans".to_owned());
    }

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(fallback_bytes) = load_system_cjk_fallback_bytes() {
        fonts.font_data.insert(
            "system_cjk_fallback".to_owned(),
            Arc::new(egui::FontData::from_owned(fallback_bytes)),
        );
        let prop = fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default();
        let prop_idx = if has_smiley { 1usize.min(prop.len()) } else { 0 };
        prop.insert(prop_idx, "system_cjk_fallback".to_owned());

        let mono = fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default();
        let mono_idx = if has_smiley {
            (smiley_mono_idx + 1).min(mono.len())
        } else if mono.is_empty() {
            0
        } else {
            1
        };
        mono.insert(mono_idx, "system_cjk_fallback".to_owned());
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
            .with_title(harness_window_title())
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
    let initial_workspace = resolve_workspace_root(cli.project.as_deref());
    let _ = init_language_from_disk(Some(&initial_workspace));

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
