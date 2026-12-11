//! External `splax-harness` Live Monitor View.
//!
//! Displays live (or offline trajectory.jsonl) Agent invocation streams, KPI cards,
//! filter pills, structured `AgentDiagnostic` inspection, and clickable `#EntityId`
//! deep-links that remotely select & frame entities in the attached `splax-studio`!

use engine_command::ToolAccessMode;
use engine_pipeline::{AgentCallEvent, CallStatus, HarnessMonitorStats};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MonitorFilter {
    #[default]
    All,
    Errors,
    Blocked,
    Mutations,
    Ptc,
}

#[derive(Default)]
pub struct MonitorViewState {
    pub filter: MonitorFilter,
    pub search: String,
    pub selected_seq: Option<u64>,
}

#[derive(Default)]
pub struct MonitorViewActions {
    pub focus_entity_in_studio: Option<u64>,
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

fn matches_filter(ev: &AgentCallEvent, filter: MonitorFilter, query: &str) -> bool {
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

pub fn draw_monitor_view(
    ui: &mut egui::Ui,
    stats: &HarnessMonitorStats,
    events: &[AgentCallEvent],
    locked_entities: &[u64],
    connected: bool,
    state: &mut MonitorViewState,
) -> MonitorViewActions {
    let mut actions = MonitorViewActions::default();

    // ── KPI Strip ──
    let blocked = stats.scope_denials + stats.lock_blocks;
    egui::Frame::new()
        .fill(egui::Color32::from_rgb(26, 29, 36))
        .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(48, 53, 66)))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                kpi_pill(ui, "TOTAL CALLS", &stats.total_calls.to_string(), egui::Color32::WHITE);
                ui.separator();
                kpi_pill(
                    ui,
                    "SUCCESS RATE",
                    &format!("{:.0}%", stats.success_rate_pct),
                    if stats.success_rate_pct >= 90.0 {
                        egui::Color32::from_rgb(90, 215, 130)
                    } else {
                        egui::Color32::from_rgb(245, 185, 75)
                    },
                );
                ui.separator();
                kpi_pill(
                    ui,
                    "VALIDATION ERR",
                    &stats.validation_errors.to_string(),
                    egui::Color32::from_rgb(245, 185, 75),
                );
                ui.separator();
                kpi_pill(
                    ui,
                    "BLOCKED (SCOPE/GATE/LOCK)",
                    &blocked.to_string(),
                    if blocked > 0 {
                        egui::Color32::from_rgb(245, 100, 95)
                    } else {
                        egui::Color32::from_gray(160)
                    },
                );
                ui.separator();
                kpi_pill(
                    ui,
                    "PTC TX",
                    &stats.ptc_calls.to_string(),
                    egui::Color32::from_rgb(195, 145, 250),
                );
                ui.separator();
                kpi_pill(
                    ui,
                    "AVG LATENCY",
                    &format!("{:.1} ms", stats.avg_duration_ms),
                    egui::Color32::from_rgb(130, 185, 235),
                );
                if !locked_entities.is_empty() {
                    ui.separator();
                    kpi_pill(
                        ui,
                        "LOCKED ENTITIES",
                        &locked_entities.len().to_string(),
                        egui::Color32::from_rgb(245, 185, 75),
                    );
                }
            });
        });

    ui.add_space(6.0);

    // ── Filter Bar ──
    ui.horizontal_wrapped(|ui| {
        for (f, lbl) in [
            (MonitorFilter::All, "All"),
            (MonitorFilter::Errors, "Errors"),
            (MonitorFilter::Blocked, "Blocked"),
            (MonitorFilter::Mutations, "Mutations"),
            (MonitorFilter::Ptc, "PTC"),
        ] {
            ui.selectable_value(&mut state.filter, f, lbl);
        }
        ui.separator();
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(240.0)
                .hint_text("Search tool, args, corr_id..."),
        );
    });

    ui.add_space(6.0);

    // ── Split: Left Call Stream / Right Diagnostic & Deep-Link Inspector ──
    let filtered: Vec<&AgentCallEvent> = events
        .iter()
        .filter(|e| matches_filter(e, state.filter, &state.search))
        .collect();

    let avail = ui.available_size();
    ui.horizontal_top(|ui| {
        // Left: stream list
        ui.vertical(|ui| {
            ui.set_width((avail.x * 0.62).max(400.0));
            if filtered.is_empty() {
                ui.add_space(16.0);
                ui.label(
                    egui::RichText::new(
                        "No Agent calls captured yet. Start an MCP/CLI/PTC call against Studio or run a Workflow gate to observe invocations live.",
                    )
                    .weak(),
                );
            } else {
                egui::ScrollArea::vertical()
                    .id_salt("ext_harness_monitor_stream")
                    .max_height((avail.y - 12.0).max(200.0))
                    .show(ui, |ui| {
                        for ev in &filtered {
                            let selected = state.selected_seq == Some(ev.seq);
                            let bg = if selected {
                                egui::Color32::from_rgb(38, 49, 68)
                            } else {
                                egui::Color32::from_rgb(24, 27, 33)
                            };
                            let resp = egui::Frame::new()
                                .fill(bg)
                                .stroke(egui::Stroke::new(
                                    1.0,
                                    if selected {
                                        egui::Color32::from_rgb(80, 145, 240)
                                    } else {
                                        egui::Color32::from_rgb(42, 46, 56)
                                    },
                                ))
                                .corner_radius(4.0)
                                .inner_margin(egui::Margin::symmetric(8, 5))
                                .show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            egui::RichText::new(format!("#{}", ev.seq))
                                                .monospace()
                                                .small()
                                                .weak(),
                                        );
                                        ui.label(
                                            egui::RichText::new(ev.status.label())
                                                .small()
                                                .strong()
                                                .color(status_color(ev.status)),
                                        );
                                        ui.label(
                                            egui::RichText::new(format!("[{:?}]", ev.source))
                                                .small()
                                                .weak(),
                                        );
                                        ui.label(
                                            egui::RichText::new(&ev.tool_name)
                                                .monospace()
                                                .strong(),
                                        );
                                        ui.label(
                                            egui::RichText::new(format!("{:?}", ev.access_mode))
                                                .small()
                                                .color(access_color(ev.access_mode)),
                                        );
                                        if ev.dry_run {
                                            ui.label(
                                                egui::RichText::new("DRY-RUN")
                                                    .small()
                                                    .color(egui::Color32::from_rgb(110, 195, 250)),
                                            );
                                        }
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    egui::RichText::new(format!(
                                                        "{} ms",
                                                        ev.duration_ms
                                                    ))
                                                    .monospace()
                                                    .small()
                                                    .weak(),
                                                );
                                            },
                                        );
                                    });
                                    if !ev.result_summary.is_empty() {
                                        ui.label(
                                            egui::RichText::new(&ev.result_summary)
                                                .small()
                                                .weak(),
                                        );
                                    }
                                    if !ev.affected_entities.is_empty() {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(egui::RichText::new("Entities:").small().weak());
                                            for &eid in ev.affected_entities.iter().take(8) {
                                                let btn = ui
                                                    .small_button(format!("#{eid}"))
                                                    .on_hover_text(if connected {
                                                        "Select & frame entity in attached SplaX Studio"
                                                    } else {
                                                        "Attach to SplaX Studio to deep-link entity"
                                                    });
                                                if btn.clicked() && connected {
                                                    actions.focus_entity_in_studio = Some(eid);
                                                }
                                            }
                                        });
                                    }
                                })
                                .response;
                            if resp.interact(egui::Sense::click()).clicked() {
                                state.selected_seq = Some(ev.seq);
                            }
                            ui.add_space(3.0);
                        }
                    });
            }
        });

        ui.separator();

        // Right: Event / Diagnostic Inspector
        ui.vertical(|ui| {
            ui.strong("Invocation & Diagnostic Inspector");
            ui.add_space(4.0);
            let chosen = state
                .selected_seq
                .and_then(|s| events.iter().find(|e| e.seq == s))
                .or_else(|| filtered.first().copied());

            if let Some(ev) = chosen {
                egui::ScrollArea::vertical()
                    .id_salt("ext_harness_monitor_detail")
                    .max_height((avail.y - 36.0).max(200.0))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!("{} (#{} · {})", ev.tool_name, ev.seq, ev.corr_id))
                                .strong(),
                        );
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(ev.status.label())
                                    .color(status_color(ev.status))
                                    .strong(),
                            );
                            ui.label(format!(
                                "· {:?} · Scope: {} · {} ms",
                                ev.access_mode,
                                ev.scope.label(),
                                ev.duration_ms
                            ));
                        });
                        ui.separator();
                        ui.label(egui::RichText::new("Arguments").small().strong());
                        ui.code(&ev.args_summary);
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new("Result / Output").small().strong());
                        ui.code(&ev.result_summary);

                        if let Some(ref diag) = ev.diagnostic {
                            ui.add_space(6.0);
                            egui::Frame::new()
                                .fill(egui::Color32::from_rgb(48, 28, 30))
                                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(230, 95, 95)))
                                .corner_radius(5.0)
                                .inner_margin(egui::Margin::same(8))
                                .show(ui, |ui| {
                                    ui.label(
                                        egui::RichText::new(format!("AgentDiagnostic [{}]", diag.code))
                                            .strong()
                                            .color(egui::Color32::from_rgb(250, 125, 115)),
                                    );
                                    ui.label(format!("Path: {}", diag.path));
                                    ui.label(&diag.message);
                                    if !diag.did_you_mean.is_empty() {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Did you mean: {}",
                                                diag.did_you_mean.join(", ")
                                            ))
                                            .color(egui::Color32::from_rgb(250, 210, 110)),
                                        );
                                    }
                                    if !diag.remediation.is_empty() {
                                        ui.label(
                                            egui::RichText::new(format!("Fix: {}", diag.remediation))
                                                .color(egui::Color32::from_rgb(130, 225, 165)),
                                        );
                                    }
                                });
                        }

                        if !ev.affected_entities.is_empty() {
                            ui.add_space(6.0);
                            ui.label(egui::RichText::new("Affected Entities (Deep-Link to Studio)").small().strong());
                            ui.horizontal_wrapped(|ui| {
                                for &eid in &ev.affected_entities {
                                    if ui
                                        .button(format!("Focus #{eid} in Studio"))
                                        .clicked()
                                        && connected
                                    {
                                        actions.focus_entity_in_studio = Some(eid);
                                    }
                                }
                            });
                        }
                    });
            } else {
                ui.label(egui::RichText::new("Select an invocation to inspect details.").weak());
            }
        });
    });

    actions
}

fn kpi_pill(ui: &mut egui::Ui, label: &str, value: &str, color: egui::Color32) {
    ui.vertical(|ui| {
        ui.label(egui::RichText::new(label).size(9.5).weak());
        ui.label(egui::RichText::new(value).size(15.0).strong().color(color));
    });
}
