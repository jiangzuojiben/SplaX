//! SplaX Studio Unified `Agent Harness` & Live Invocation Monitor Panel (`EditorTab::AgentPipeline`).
//!
//! Refactors the previous `Agent Pipeline` panel in-place into a complete Agent-Native Harness
//! control & observability console with 3 sub-tabs:
//! 1. `Live Monitor`: Real-time 60fps stream of MCP/RPC/CLI/PTC invocations (`host.harness_monitor`),
//!    KPI strip, live `CapabilityScope` emergency freeze toggle, filter pills, structured
//!    `AgentDiagnostic` inspector, and clickable `#EntityId` Deep-Linking into Viewport/Inspector.
//! 2. `Workflow & Contracts`: 6-stage Harness stepper, executable `FeatureContract` sensor gates,
//!    human entity locks (MUSE), spatial feedback pins, and durable Checkpoint/Rollback controls.
//! 3. `Verifier & Memory`: Full-stack deterministic verifier (`SceneIntegrity` + 6-family 3D +
//!    `ResourceBudget` + optional `Physics`) and 3-tier procedural/diagnostic memory search.

use engine_command::CapabilityScope;
use engine_command::command::{CameraPatch, EngineCommand};
use engine_command::ToolAccessMode;
use engine_ecs::components::{EntityId, GlobalTransform, Name};
use engine_pipeline::{
    AgentCallEvent, CallStatus, ContractPredicate, HarnessSession, MemorySearchResult,
    PipelineStage, RequirementStatus, load_trajectory_events, search_memory,
};
use engine_runtime::host::EngineHost;
use engine_scene::verifier::{
    VerificationConfig, VerificationReport, VerifyCheckKind, VerifySeverity, verify_scene_with_vfs,
};
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HarnessSubTab {
    #[default]
    LiveMonitor,
    WorkflowContracts,
    VerifierMemory,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MonitorFilter {
    #[default]
    All,
    Errors,
    Blocked,
    Mutations,
    Ptc,
}

pub struct AgentPipelinePanelState {
    pub initialized: bool,
    pub active_tab: HarnessSubTab,
    pub session: Option<HarnessSession>,
    pub new_goal_input: String,
    pub pin_note_input: String,
    pub memory_query: String,
    pub memory_results: Option<MemorySearchResult>,
    pub last_report: Option<VerificationReport>,
    pub include_physics_check: bool,
    pub status_banner: String,
    // Live Monitor UI state
    pub monitor_filter: MonitorFilter,
    pub monitor_search: String,
    pub selected_event_seq: Option<u64>,
    pub new_contract_entity: String,
}

impl Default for AgentPipelinePanelState {
    fn default() -> Self {
        Self {
            initialized: false,
            active_tab: HarnessSubTab::LiveMonitor,
            session: None,
            new_goal_input: "Build courtyard hero showcase".to_string(),
            pin_note_input: String::new(),
            memory_query: "floating support".to_string(),
            memory_results: None,
            last_report: None,
            include_physics_check: false,
            status_banner: String::new(),
            monitor_filter: MonitorFilter::All,
            monitor_search: String::new(),
            selected_event_seq: None,
            new_contract_entity: String::new(),
        }
    }
}

#[derive(Default)]
pub struct AgentPipelinePanelOutput {
    pub select_entity: Option<EntityId>,
    pub focus_inspector: bool,
    pub focus_viewport: bool,
}

fn workspace_root(host: &EngineHost) -> PathBuf {
    host.harness_workspace_root()
}

fn entity_label(host: &EngineHost, eid: EntityId) -> String {
    let w = host.active_world();
    w.hecs_entity(eid)
        .and_then(|e| w.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
        .unwrap_or_else(|| format!("Entity_{}", eid.0))
}

fn entity_world_pos(host: &EngineHost, eid: EntityId) -> [f32; 3] {
    let w = host.active_world();
    w.hecs_entity(eid)
        .and_then(|e| {
            w.ecs
                .get::<&GlobalTransform>(e)
                .ok()
                .map(|g| g.0.w_axis.truncate().to_array())
        })
        .unwrap_or([0.0, 0.0, 0.0])
}

fn status_color(st: CallStatus) -> egui::Color32 {
    match st {
        CallStatus::Ok => egui::Color32::from_rgb(90, 215, 130),
        CallStatus::DryRunOk => egui::Color32::from_rgb(110, 195, 250),
        CallStatus::ValidationFailed => egui::Color32::from_rgb(245, 185, 75),
        CallStatus::ScopeDenied | CallStatus::LockBlocked => egui::Color32::from_rgb(245, 100, 95),
        CallStatus::RuntimeError => egui::Color32::from_rgb(255, 80, 110),
    }
}

fn access_color(mode: ToolAccessMode) -> egui::Color32 {
    match mode {
        ToolAccessMode::Read => egui::Color32::from_rgb(130, 185, 235),
        ToolAccessMode::SceneWrite => egui::Color32::from_rgb(240, 185, 95),
        ToolAccessMode::ScriptExec => egui::Color32::from_rgb(195, 145, 250),
        ToolAccessMode::AssetWrite => egui::Color32::from_rgb(245, 140, 110),
        ToolAccessMode::Admin => egui::Color32::from_rgb(250, 105, 105),
    }
}

fn matches_monitor_filter(ev: &AgentCallEvent, filter: MonitorFilter, query: &str) -> bool {
    let pass_filter = match filter {
        MonitorFilter::All => true,
        MonitorFilter::Errors => !ev.status.is_ok(),
        MonitorFilter::Blocked => ev.status.is_blocked(),
        MonitorFilter::Mutations => ev.access_mode != ToolAccessMode::Read,
        MonitorFilter::Ptc => {
            ev.access_mode == ToolAccessMode::ScriptExec || ev.tool_name.contains("ptc")
        }
    };
    if !pass_filter {
        return false;
    }
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return true;
    }
    ev.tool_name.to_ascii_lowercase().contains(&q)
        || ev.args_summary.to_ascii_lowercase().contains(&q)
        || ev.result_summary.to_ascii_lowercase().contains(&q)
        || ev.corr_id.to_ascii_lowercase().contains(&q)
}

pub fn draw_agent_pipeline_panel(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut AgentPipelinePanelState,
    selected_entity: Option<EntityId>,
    commands: &mut Vec<(EngineCommand, Option<String>)>,
) -> AgentPipelinePanelOutput {
    let mut out = AgentPipelinePanelOutput::default();
    let root = workspace_root(host);

    if !state.initialized {
        state.initialized = true;
        if let Ok(sess) = HarnessSession::load_active(&root) {
            if let Some(ref s) = sess {
                if state.last_report.is_none() {
                    state.last_report = s.last_report.clone();
                }
                if host.harness_monitor.stats().total_calls == 0 {
                    if let Ok(events) = load_trajectory_events(&root, &s.spec.run_id, 200) {
                        if !events.is_empty() {
                            host.harness_monitor.hydrate_from_events(events);
                        }
                    }
                }
            }
            state.session = sess;
        }
    }

    // ── Header Bar: Title + Live Capability Scope Switcher + Reload ─────────
    ui.horizontal_wrapped(|ui| {
        ui.strong("Agent Harness");
        ui.separator();

        // Emergency Freeze / Capability Scope selector
        let scope_color = match host.active_scope {
            CapabilityScope::ReadOnly => egui::Color32::from_rgb(245, 100, 95),
            CapabilityScope::SceneAuthor => egui::Color32::from_rgb(245, 190, 90),
            CapabilityScope::ScriptAuthor => egui::Color32::from_rgb(180, 145, 250),
            CapabilityScope::FullControl => egui::Color32::from_rgb(95, 215, 135),
        };
        ui.label(egui::RichText::new("Scope:").small().weak());
        egui::ComboBox::from_id_salt("harness_capability_scope")
            .selected_text(egui::RichText::new(host.active_scope.label()).small().color(scope_color))
            .width(136.0)
            .show_ui(ui, |ui| {
                for sc in CapabilityScope::ALL {
                    if ui
                        .selectable_value(&mut host.active_scope, sc, sc.label())
                        .clicked()
                    {
                        state.status_banner = format!("Active Agent Scope -> {}", sc.label());
                    }
                }
            });

        if host.active_scope != CapabilityScope::ReadOnly {
            if ui
                .small_button("Freeze")
                .on_hover_text("Immediately restrict external Agents to ReadOnly")
                .clicked()
            {
                host.active_scope = CapabilityScope::ReadOnly;
                state.status_banner = "EMERGENCY FREEZE: Agent Scope set to ReadOnly".to_string();
            }
        } else if ui
            .small_button("Resume")
            .on_hover_text("Restore FullControl scope for external Agents")
            .clicked()
        {
            host.active_scope = CapabilityScope::FullControl;
            state.status_banner = "Resumed Agent Scope -> FullControl".to_string();
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("Reload")
                .on_hover_text("Reload active Harness session & disk trajectory.jsonl")
                .clicked()
            {
                match HarnessSession::load_active(&root) {
                    Ok(sess) => {
                        if let Some(ref s) = sess {
                            if let Some(ref r) = s.last_report {
                                state.last_report = Some(r.clone());
                            }
                            if let Ok(events) = load_trajectory_events(&root, &s.spec.run_id, 256) {
                                host.harness_monitor.hydrate_from_events(events);
                            }
                        }
                        state.session = sess;
                        state.status_banner = "Reloaded active Harness session & trajectory".to_string();
                    }
                    Err(e) => state.status_banner = format!("Reload error: {e}"),
                }
            }
        });
    });

    // Compact KPI strip
    {
        let st = host.harness_monitor.stats();
        let blocked = st.scope_denials + st.lock_blocks;
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(format!("Calls: {}", st.total_calls)).small());
            ui.label(
                egui::RichText::new(format!("OK: {:.0}%", st.success_rate_pct))
                    .small()
                    .color(if st.total_calls == 0 || st.success_rate_pct >= 90.0 {
                        egui::Color32::from_rgb(95, 215, 135)
                    } else {
                        egui::Color32::from_rgb(245, 185, 80)
                    }),
            );
            ui.label(
                egui::RichText::new(format!("PTC: {}", st.ptc_calls))
                    .small()
                    .color(egui::Color32::from_rgb(190, 145, 250)),
            );
            ui.label(
                egui::RichText::new(format!("Blocked: {blocked}"))
                    .small()
                    .color(if blocked > 0 {
                        egui::Color32::from_rgb(245, 105, 95)
                    } else {
                        egui::Color32::from_gray(150)
                    }),
            );
            ui.label(
                egui::RichText::new(format!("ValErr: {}", st.validation_errors))
                    .small()
                    .color(if st.validation_errors > 0 {
                        egui::Color32::from_rgb(245, 185, 75)
                    } else {
                        egui::Color32::from_gray(150)
                    }),
            );
            ui.label(
                egui::RichText::new(format!("Avg: {:.1}ms", st.avg_duration_ms))
                    .small()
                    .weak(),
            );
        });
    }

    if !state.status_banner.is_empty() {
        ui.label(
            egui::RichText::new(&state.status_banner)
                .small()
                .color(egui::Color32::from_rgb(130, 196, 255)),
        );
    }

    // ── Sub-Tab Bar ─────────────────────────────────────────────────────────
    ui.horizontal(|ui| {
        ui.selectable_value(&mut state.active_tab, HarnessSubTab::LiveMonitor, "Live Monitor");
        ui.selectable_value(
            &mut state.active_tab,
            HarnessSubTab::WorkflowContracts,
            "Workflow & Contracts",
        );
        ui.selectable_value(
            &mut state.active_tab,
            HarnessSubTab::VerifierMemory,
            "Verifier & Memory",
        );
    });
    ui.separator();

    egui::ScrollArea::vertical().show(ui, |ui| match state.active_tab {
        HarnessSubTab::LiveMonitor => {
            draw_live_monitor_tab(ui, host, state, &root, commands, &mut out);
        }
        HarnessSubTab::WorkflowContracts => {
            draw_workflow_contracts_tab(ui, host, state, selected_entity, &root, commands, &mut out);
        }
        HarnessSubTab::VerifierMemory => {
            draw_verifier_memory_tab(ui, host, state, &root, commands, &mut out);
        }
    });

    out
}

fn draw_live_monitor_tab(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut AgentPipelinePanelState,
    root: &PathBuf,
    commands: &mut Vec<(EngineCommand, Option<String>)>,
    out: &mut AgentPipelinePanelOutput,
) {
    // Filter & Search bar
    ui.horizontal_wrapped(|ui| {
        for (f, lbl) in [
            (MonitorFilter::All, "All"),
            (MonitorFilter::Errors, "Errors"),
            (MonitorFilter::Blocked, "Blocked"),
            (MonitorFilter::Mutations, "Writes"),
            (MonitorFilter::Ptc, "PTC"),
        ] {
            ui.selectable_value(&mut state.monitor_filter, f, lbl);
        }
        if ui.small_button("Clear").clicked() {
            host.harness_monitor.clear();
            state.selected_event_seq = None;
        }
        if let Some(ref sess) = state.session {
            if ui
                .small_button("Load Trajectory")
                .on_hover_text("Load .splax/runs/<run_id>/trajectory.jsonl from disk")
                .clicked()
            {
                match load_trajectory_events(root, &sess.spec.run_id, 256) {
                    Ok(events) => {
                        let cnt = events.len();
                        host.harness_monitor.hydrate_from_events(events);
                        state.status_banner = format!("Loaded {cnt} trajectory event(s) from disk");
                    }
                    Err(e) => state.status_banner = format!("Trajectory load error: {e}"),
                }
            }
        }
    });

    ui.add(
        egui::TextEdit::singleline(&mut state.monitor_search)
            .desired_width(f32::INFINITY)
            .hint_text("Filter tool, RPC method, args, or diagnostic..."),
    );
    ui.add_space(4.0);

    let events: Vec<AgentCallEvent> = host
        .harness_monitor
        .events()
        .iter()
        .rev()
        .filter(|ev| matches_monitor_filter(ev, state.monitor_filter, &state.monitor_search))
        .take(150)
        .cloned()
        .collect();

    if events.is_empty() {
        ui.label(
            egui::RichText::new(
                "No Agent invocations captured yet. Connect an external Agent via `splax --attach auto mcp serve` or run CLI/PTC commands to monitor live calls here.",
            )
            .small()
            .weak(),
        );
        return;
    }

    // Selected event detail inspector (pinned above list when selected)
    if let Some(sel_seq) = state.selected_event_seq {
        if let Some(ev) = events.iter().find(|e| e.seq == sel_seq) {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!("#{} {}", ev.seq, ev.tool_name));
                    ui.label(
                        egui::RichText::new(format!("[{}]", ev.status.label()))
                            .small()
                            .strong()
                            .color(status_color(ev.status)),
                    );
                    ui.label(
                        egui::RichText::new(format!("{} | {}ms | {:?}", ev.corr_id, ev.duration_ms, ev.scope))
                            .small()
                            .weak(),
                    );
                    if ui.small_button("Close").clicked() {
                        state.selected_event_seq = None;
                    }
                });
                if !ev.args_summary.is_empty() {
                    ui.label(egui::RichText::new(format!("Args: {}", ev.args_summary)).small().monospace());
                }
                if !ev.result_summary.is_empty() {
                    ui.label(
                        egui::RichText::new(format!("Result: {}", ev.result_summary))
                            .small()
                            .weak(),
                    );
                }
                if let Some(ref diag) = ev.diagnostic {
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new(format!("Diagnostic [{}] @ {}", diag.code, diag.path))
                            .small()
                            .strong()
                            .color(egui::Color32::from_rgb(245, 165, 80)),
                    );
                    ui.label(egui::RichText::new(&diag.message).small());
                    if !diag.did_you_mean.is_empty() {
                        ui.label(
                            egui::RichText::new(format!("Did you mean: {}", diag.did_you_mean.join(", ")))
                                .small()
                                .color(egui::Color32::from_rgb(130, 210, 250)),
                        );
                    }
                    if !diag.remediation.is_empty() {
                        ui.label(
                            egui::RichText::new(format!("Remediation: {}", diag.remediation))
                                .small()
                                .weak(),
                        );
                    }
                }
                if !ev.affected_entities.is_empty() {
                    ui.add_space(2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(egui::RichText::new("Entities:").small().weak());
                        for &eid in &ev.affected_entities {
                            let lbl = entity_label(host, EntityId(eid));
                            if ui
                                .small_button(format!("Select {lbl} (#{eid})"))
                                .on_hover_text("Deep-link: select entity & focus Viewport camera")
                                .clicked()
                            {
                                out.select_entity = Some(EntityId(eid));
                                out.focus_inspector = true;
                                out.focus_viewport = true;
                                commands.push((
                                    EngineCommand::SetCamera {
                                        patch: CameraPatch {
                                            target: Some(entity_world_pos(host, EntityId(eid))),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }
                        }
                    });
                }
                ui.horizontal(|ui| {
                    if ui.small_button("Undo Last").clicked() {
                        commands.push((EngineCommand::Undo { steps: 1 }, None));
                    }
                    if let Some(ref sess) = state.session {
                        if let Some(ref ckpt) = sess.best_verified_checkpoint {
                            if ui.small_button(format!("Rollback '{ckpt}'")).clicked() {
                                commands.push((
                                    EngineCommand::Rollback { name: ckpt.clone() },
                                    None,
                                ));
                            }
                        }
                    }
                });
            });
            ui.add_space(4.0);
        }
    }

    // Event timeline rows
    for ev in &events {
        let selected = state.selected_event_seq == Some(ev.seq);
        let frame_fill = if selected {
            egui::Color32::from_rgb(40, 56, 84)
        } else {
            egui::Color32::TRANSPARENT
        };
        egui::Frame::NONE
            .fill(frame_fill)
            .inner_margin(egui::Margin::symmetric(4, 2))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("#{}", ev.seq)).small().weak());
                    ui.label(
                        egui::RichText::new(format!("[{}]", ev.source.badge()))
                            .small()
                            .color(egui::Color32::from_gray(180)),
                    );
                    ui.label(
                        egui::RichText::new(format!("[{}]", ev.access_mode.badge()))
                            .small()
                            .color(access_color(ev.access_mode)),
                    );
                    if ui
                        .selectable_label(selected, egui::RichText::new(&ev.tool_name).small().strong())
                        .clicked()
                    {
                        state.selected_event_seq = if selected { None } else { Some(ev.seq) };
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(ev.status.label())
                                .small()
                                .strong()
                                .color(status_color(ev.status)),
                        );
                        ui.label(egui::RichText::new(format!("{}ms", ev.duration_ms)).small().weak());
                    });
                });
            });
    }
}

fn draw_workflow_contracts_tab(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut AgentPipelinePanelState,
    selected_entity: Option<EntityId>,
    root: &PathBuf,
    commands: &mut Vec<(EngineCommand, Option<String>)>,
    out: &mut AgentPipelinePanelOutput,
) {
    // ── 1. Session Lifecycle & 6-Stage Stepper ──────────────────────────────
    if state.session.is_none() {
        ui.label("No active Harness session (.splax/runs/active.json).");
        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut state.new_goal_input);
            if ui.button("Start Session").clicked() && !state.new_goal_input.trim().is_empty() {
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let mut sess = HarnessSession::new(
                    format!("studio_run_{ts}"),
                    state.new_goal_input.trim(),
                );
                // Seed default executable SceneIntegrity & Quality contracts
                sess.add_contract(
                    "c_integrity",
                    "SceneIntegrity passes with 0 errors",
                    ContractPredicate::SceneIntegrityPass,
                );
                sess.add_contract(
                    "c_quality",
                    "Deterministic Verifier score >= 90",
                    ContractPredicate::VerifyScoreAtLeast { min_score: 90.0 },
                );
                match sess.save_to_workspace(root, true) {
                    Ok(_) => {
                        state.status_banner = format!("Started Harness session '{}'", sess.spec.run_id);
                        state.session = Some(sess);
                    }
                    Err(e) => state.status_banner = format!("Save failed: {e}"),
                }
            }
        });
        return;
    }

    if let Some(ref mut sess) = state.session {
        ui.horizontal_wrapped(|ui| {
            ui.strong(&sess.spec.run_id);
            ui.label(egui::RichText::new(format!("| {}", sess.spec.goal)).weak());
        });
        ui.add_space(4.0);

        let mut stage_changed = false;
        ui.horizontal_wrapped(|ui| {
            for st in PipelineStage::ALL {
                let active = sess.current_stage == st;
                let completed = st.index() < sess.current_stage.index();
                let label = if completed {
                    format!("[ok] {}", st.short_label())
                } else {
                    st.short_label().to_string()
                };
                let btn = egui::Button::new(
                    egui::RichText::new(label).small().color(if active {
                        egui::Color32::WHITE
                    } else if completed {
                        egui::Color32::from_rgb(120, 220, 150)
                    } else {
                        egui::Color32::from_gray(175)
                    }),
                )
                .fill(if active {
                    egui::Color32::from_rgb(44, 114, 214)
                } else {
                    egui::Color32::from_gray(38)
                });
                if ui.add(btn).clicked() && !active {
                    sess.advance_stage(Some(st));
                    stage_changed = true;
                }
            }
        });
        if stage_changed {
            let _ = sess.save_to_workspace(root, true);
            state.status_banner = format!("Stage -> {}", sess.current_stage.label());
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.small_button("Checkpoint").clicked() {
                let name = format!(
                    "studio_{}_v{}",
                    sess.current_stage.short_label().to_ascii_lowercase(),
                    sess.history.len() + 1
                );
                commands.push((EngineCommand::Checkpoint { name: name.clone() }, None));
                state.status_banner = format!("Created durable checkpoint '{name}'");
            }
            if let Some(ref best_ckpt) = sess.best_verified_checkpoint {
                if ui
                    .small_button(format!("Rollback Best ({:.0})", sess.best_verified_score))
                    .on_hover_text(format!("Rollback to best verified checkpoint '{best_ckpt}'"))
                    .clicked()
                {
                    commands.push((
                        EngineCommand::Rollback {
                            name: best_ckpt.clone(),
                        },
                        None,
                    ));
                    state.status_banner = format!("Rolling back to '{best_ckpt}'");
                }
            }
            if ui.small_button("Undo").clicked() {
                commands.push((EngineCommand::Undo { steps: 1 }, None));
            }
        });

        ui.separator();

        // ── 2. Executable Feature Contracts (Sensor-Evaluated Only) ─────────
        ui.horizontal(|ui| {
            ui.strong("Feature Contracts (Sensor Gates)");
            if ui.small_button("Evaluate Sensors").clicked() {
                let cfg = VerificationConfig::default();
                let report = {
                    let world = host.play_world.as_ref().unwrap_or(&host.state.world);
                    verify_scene_with_vfs(
                        world,
                        &mut host.state.assets,
                        Some(host.project.vfs.as_ref()),
                        &cfg,
                    )
                };
                let passed_n = {
                    let world = host.play_world.as_ref().unwrap_or(&host.state.world);
                    sess.evaluate_contracts(world, Some(&report), None, None, None)
                };
                let total_n = sess.spec.requirements.len();
                let _ = sess.save_to_workspace(root, true);
                state.last_report = Some(report);
                state.status_banner =
                    format!("Contracts evaluated: {passed_n}/{total_n} satisfied by sensors");
            }
        });

        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut state.new_contract_entity)
                    .desired_width(140.0)
                    .hint_text("Required entity name..."),
            );
            if ui.small_button("+ Entity Contract").clicked()
                && !state.new_contract_entity.trim().is_empty()
            {
                let ename = state.new_contract_entity.trim().to_string();
                let cid = format!("c_ent_{}", sess.spec.requirements.len() + 1);
                sess.add_contract(
                    cid,
                    format!("Entity '{ename}' exists"),
                    ContractPredicate::EntityExists { name: ename },
                );
                state.new_contract_entity.clear();
                let _ = sess.save_to_workspace(root, true);
            }
        });

        for req in &sess.spec.requirements {
            let (badge, col) = match req.status {
                RequirementStatus::Pending => ("FAILING", egui::Color32::from_rgb(245, 115, 95)),
                RequirementStatus::Verified => ("PASS", egui::Color32::from_rgb(90, 215, 130)),
                RequirementStatus::Locked => ("LOCKED", egui::Color32::from_rgb(120, 190, 250)),
            };
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new(format!("[{badge}]")).small().strong().color(col));
                ui.label(egui::RichText::new(&req.description).small());
                if let Some(ref msg) = req.last_evaluated_msg {
                    ui.label(egui::RichText::new(format!("({msg})")).small().weak());
                }
            });
        }

        ui.separator();

        // ── 3. Human Entity Locks (MUSE Anti-Regression) ────────────────────
        ui.strong("Human Entity Locks (Enforced in CommandBus)");
        ui.horizontal(|ui| {
            if let Some(sel) = selected_entity {
                let name = entity_label(host, sel);
                let locked = sess.is_entity_locked(sel.0);
                let btn_label = if locked {
                    format!("Unlock {name} (#{})", sel.0)
                } else {
                    format!("Lock {name} (#{})", sel.0)
                };
                if ui.button(btn_label).clicked() {
                    if locked {
                        sess.unlock_entity(sel.0);
                        state.status_banner = format!("Unlocked #{}: {name}", sel.0);
                    } else {
                        sess.lock_entity(sel.0);
                        state.status_banner = format!("Locked #{}: {name}", sel.0);
                    }
                    let _ = sess.save_to_workspace(root, true);
                }
            } else {
                ui.label(
                    egui::RichText::new("Select an entity in Viewport/Outliner to lock.")
                        .small()
                        .weak(),
                );
            }
        });

        if !sess.spec.locked_entities.is_empty() {
            let locked_copy = sess.spec.locked_entities.clone();
            let mut to_unlock = None;
            ui.horizontal_wrapped(|ui| {
                for id in locked_copy {
                    let lbl = entity_label(host, EntityId(id));
                    if ui.small_button(format!("[LOCK] {lbl} (#{id}) x")).clicked() {
                        to_unlock = Some(id);
                    }
                }
            });
            if let Some(id) = to_unlock {
                sess.unlock_entity(id);
                let _ = sess.save_to_workspace(root, true);
                state.status_banner = format!("Unlocked entity #{id}");
            }
        }

        ui.separator();

        // ── 4. Human Spatial Pin Notes ──────────────────────────────────────
        ui.strong("Human Spatial Feedback Pins");
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut state.pin_note_input)
                    .hint_text("Pin feedback on selected entity or camera target..."),
            );
            if ui.button("Add Pin").clicked() && !state.pin_note_input.trim().is_empty() {
                let (pos, eid, ename) = if let Some(sel) = selected_entity {
                    (
                        entity_world_pos(host, sel),
                        Some(sel.0),
                        Some(entity_label(host, sel)),
                    )
                } else {
                    (host.state.camera.target.to_array(), None, None)
                };
                let pin = sess.add_spatial_pin(pos, eid, ename, state.pin_note_input.trim());
                state.pin_note_input.clear();
                let _ = sess.save_to_workspace(root, true);
                state.status_banner = format!("Pinned note #{}", pin.id);
            }
        });

        let mut pins_dirty = false;
        for pin in &mut sess.spec.human_pins {
            ui.horizontal_wrapped(|ui| {
                if ui.checkbox(&mut pin.resolved, "").changed() {
                    pins_dirty = true;
                }
                let text = if let Some(ref en) = pin.entity_name {
                    format!("#{} [{}]: {}", pin.id, en, pin.note)
                } else {
                    format!("#{}: {}", pin.id, pin.note)
                };
                let rt = if pin.resolved {
                    egui::RichText::new(text).small().strikethrough().weak()
                } else {
                    egui::RichText::new(text).small()
                };
                ui.label(rt);
                if let Some(eid) = pin.entity_id {
                    if ui.small_button("Focus").clicked() {
                        out.select_entity = Some(EntityId(eid));
                        out.focus_viewport = true;
                        commands.push((
                            EngineCommand::SetCamera {
                                patch: CameraPatch {
                                    target: Some(entity_world_pos(host, EntityId(eid))),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }
                }
            });
        }
        if pins_dirty {
            let _ = sess.save_to_workspace(root, true);
        }
    }
}

fn draw_verifier_memory_tab(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut AgentPipelinePanelState,
    root: &PathBuf,
    commands: &mut Vec<(EngineCommand, Option<String>)>,
    out: &mut AgentPipelinePanelOutput,
) {
    // ── Deterministic Full-Stack Scene Verifier ─────────────────────────────
    ui.horizontal(|ui| {
        ui.strong("Deterministic Scene Verifier");
        ui.checkbox(&mut state.include_physics_check, "Physics");
        if ui.button("Run Verifier").clicked() {
            let mut cfg = VerificationConfig::default();
            if state.include_physics_check
                && !cfg.checks.contains(&VerifyCheckKind::PhysicsStability)
            {
                cfg.checks.push(VerifyCheckKind::PhysicsStability);
            }
            let report = {
                let world = host.play_world.as_ref().unwrap_or(&host.state.world);
                verify_scene_with_vfs(
                    world,
                    &mut host.state.assets,
                    Some(host.project.vfs.as_ref()),
                    &cfg,
                )
            };
            if let Some(ref mut sess) = state.session {
                let ckpt = format!("verify_{}", sess.history.len() + 1);
                {
                    let world = host.play_world.as_ref().unwrap_or(&host.state.world);
                    sess.evaluate_contracts(world, Some(&report), None, None, None);
                }
                let guard = sess.record_verification_and_guard(
                    ckpt,
                    report.clone(),
                    None,
                    "Studio verifier run",
                    5.0,
                );
                let _ = sess.save_to_workspace(root, true);
                state.status_banner = guard.message;
            } else {
                state.status_banner = report.summary.clone();
            }
            state.last_report = Some(report);
        }
    });

    if let Some(ref rep) = state.last_report {
        let color = if rep.passed {
            egui::Color32::from_rgb(80, 210, 120)
        } else {
            egui::Color32::from_rgb(240, 100, 90)
        };
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(if rep.passed { "PASS" } else { "ISSUES" })
                    .strong()
                    .color(color),
            );
            ui.label(format!(
                "Score {:.1}/100 | {} err / {} warn | {} splats",
                rep.score, rep.error_count, rep.warning_count, rep.total_splats
            ));
        });
        ui.add(egui::ProgressBar::new((rep.score / 100.0).clamp(0.0, 1.0)).desired_height(6.0));

        if !rep.issues.is_empty() {
            ui.add_space(4.0);
            for issue in &rep.issues {
                let sev_color = match issue.severity {
                    VerifySeverity::Error => egui::Color32::from_rgb(245, 110, 95),
                    VerifySeverity::Warning => egui::Color32::from_rgb(245, 195, 85),
                    VerifySeverity::Info => egui::Color32::from_rgb(130, 190, 250),
                };
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(format!("[{:?}]", issue.kind))
                                .small()
                                .strong()
                                .color(sev_color),
                        );
                        if let Some(&eid) = issue.entity_ids.first() {
                            let name = issue
                                .entity_names
                                .first()
                                .cloned()
                                .unwrap_or_else(|| format!("#{eid}"));
                            if ui.small_button(format!("Select {name} (#{eid})")).clicked() {
                                out.select_entity = Some(EntityId(eid));
                                out.focus_inspector = true;
                                out.focus_viewport = true;
                                commands.push((
                                    EngineCommand::SetCamera {
                                        patch: CameraPatch {
                                            target: Some(entity_world_pos(host, EntityId(eid))),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }
                        }
                    });
                    ui.label(egui::RichText::new(&issue.diagnosis).small());
                    ui.label(
                        egui::RichText::new(format!("Fix: {}", issue.suggested_fix))
                            .small()
                            .weak(),
                    );
                });
            }
        }
    }

    ui.separator();

    // ── 3-Tier Procedural & Diagnostic Memory Lookup ────────────────────────
    ui.strong("Procedural Memory & Diagnostic Lessons");
    ui.horizontal(|ui| {
        ui.text_edit_singleline(&mut state.memory_query);
        if ui.button("Search").clicked() {
            match search_memory(root, &state.memory_query, 5) {
                Ok(res) => state.memory_results = Some(res),
                Err(e) => state.status_banner = format!("Memory search error: {e}"),
            }
        }
    });
    if let Some(ref res) = state.memory_results {
        ui.label(
            egui::RichText::new(format!(
                "{} recipe(s), {} lesson(s)",
                res.recipes.len(),
                res.lessons.len()
            ))
            .small()
            .weak(),
        );
        for r in &res.recipes {
            ui.label(
                egui::RichText::new(format!(
                    "[Recipe] {} (score {:.0}): {}",
                    r.name, r.verified_score, r.summary
                ))
                .small()
                .color(egui::Color32::from_rgb(130, 220, 175)),
            );
        }
        for l in &res.lessons {
            ui.label(
                egui::RichText::new(format!("[Lesson] {} -> {}", l.symptom, l.fix_strategy))
                    .small()
                    .weak(),
            );
        }
    }
}
