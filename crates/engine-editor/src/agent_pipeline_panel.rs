//! SplaX Studio Human-Agent Co-Authoring Panel (`EditorTab::AgentPipeline`).
//! Syncs live with `.splax/runs/active.json` & `.splax/memory/` so external MCP/CLI Modeling Agents
//! and the human director collaborate seamlessly:
//! - 6-Stage Pipeline Progress Stepper
//! - 1-Click Deterministic Verifier + Clickable Issue Jump-to-Entity
//! - Human Entity Locks (MUSE anti-regression: prevents Agent/Solver from moving approved entities)
//! - Human Spatial Pin Notes (pinned directly on selected entities / camera target)
//! - Checkpoint / Rollback-to-Best / Undo Quick Bar
//! - 3-Tier Procedural & Diagnostic Memory Search

use engine_command::command::EngineCommand;
use engine_ecs::components::{EntityId, GlobalTransform, Name};
use engine_pipeline::{
    MemorySearchResult, PipelineSession, PipelineStage, search_memory,
};
use engine_runtime::host::EngineHost;
use engine_scene::verifier::{
    VerificationConfig, VerificationReport, VerifyCheckKind, VerifySeverity, verify_scene,
};
use std::path::PathBuf;

pub struct AgentPipelinePanelState {
    pub initialized: bool,
    pub session: Option<PipelineSession>,
    pub new_goal_input: String,
    pub pin_note_input: String,
    pub memory_query: String,
    pub memory_results: Option<MemorySearchResult>,
    pub last_report: Option<VerificationReport>,
    pub include_physics_check: bool,
    pub status_banner: String,
}

impl Default for AgentPipelinePanelState {
    fn default() -> Self {
        Self {
            initialized: false,
            session: None,
            new_goal_input: "Build courtyard hero showcase".to_string(),
            pin_note_input: String::new(),
            memory_query: "floating support".to_string(),
            memory_results: None,
            last_report: None,
            include_physics_check: false,
            status_banner: String::new(),
        }
    }
}

#[derive(Default)]
pub struct AgentPipelinePanelOutput {
    pub select_entity: Option<EntityId>,
    pub focus_inspector: bool,
}

fn workspace_root(host: &EngineHost) -> PathBuf {
    host.project
        .vfs
        .project_root()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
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
        if let Ok(sess) = PipelineSession::load_active(&root) {
            if let Some(ref s) = sess {
                if state.last_report.is_none() {
                    state.last_report = s.last_report.clone();
                }
            }
            state.session = sess;
        }
    }

    egui::ScrollArea::vertical().show(ui, |ui| {
        // ── Header Bar ──────────────────────────────────────────────────────
        ui.horizontal(|ui| {
            ui.strong("Agentic Modeling Pipeline");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Reload").on_hover_text("Reload .splax/runs/active.json from disk").clicked() {
                    match PipelineSession::load_active(&root) {
                        Ok(sess) => {
                            if let Some(ref s) = sess {
                                if let Some(ref r) = s.last_report {
                                    state.last_report = Some(r.clone());
                                }
                            }
                            state.session = sess;
                            state.status_banner = "Reloaded active session".to_string();
                        }
                        Err(e) => state.status_banner = format!("Reload error: {e}"),
                    }
                }
            });
        });
        if !state.status_banner.is_empty() {
            ui.label(
                egui::RichText::new(&state.status_banner)
                    .small()
                    .color(egui::Color32::from_rgb(130, 196, 255)),
            );
        }
        ui.separator();

        // ── 1. Session Lifecycle & 6-Stage Stepper ──────────────────────────
        if state.session.is_none() {
            ui.label("No active modeling session (.splax/runs/active.json).");
            ui.horizontal(|ui| {
                ui.text_edit_singleline(&mut state.new_goal_input);
                if ui.button("Start Session").clicked() && !state.new_goal_input.trim().is_empty() {
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let sess = PipelineSession::new(
                        format!("studio_run_{ts}"),
                        state.new_goal_input.trim(),
                    );
                    match sess.save_to_workspace(&root, true) {
                        Ok(_) => {
                            state.status_banner = format!("Started session '{}'", sess.spec.run_id);
                            state.session = Some(sess);
                        }
                        Err(e) => state.status_banner = format!("Save failed: {e}"),
                    }
                }
            });
        } else if let Some(ref mut sess) = state.session {
            ui.horizontal_wrapped(|ui| {
                ui.strong(&sess.spec.run_id);
                ui.label(egui::RichText::new(format!("| {}", sess.spec.goal)).weak());
            });
            ui.add_space(4.0);

            // 6-stage interactive stepper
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
                let _ = sess.save_to_workspace(&root, true);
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
                    state.status_banner = format!("Created checkpoint '{name}'");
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
        }

        ui.separator();

        // ── 2. Deterministic Scene Verifier ─────────────────────────────────
        ui.horizontal(|ui| {
            ui.strong("Deterministic Scene Verifier");
            ui.checkbox(&mut state.include_physics_check, "Physics");
            if ui.button("Run Verifier").clicked() {
                let mut cfg = VerificationConfig::default();
                if state.include_physics_check && !cfg.checks.contains(&VerifyCheckKind::PhysicsStability) {
                    cfg.checks.push(VerifyCheckKind::PhysicsStability);
                }
                let report = {
                    let world = host.play_world.as_ref().unwrap_or(&host.state.world);
                    verify_scene(world, &mut host.state.assets, &cfg)
                };
                if let Some(ref mut sess) = state.session {
                    let ckpt = format!("verify_{}", sess.history.len() + 1);
                    let guard = sess.record_verification_and_guard(
                        ckpt,
                        report.clone(),
                        None,
                        "Studio verifier run",
                        5.0,
                    );
                    let _ = sess.save_to_workspace(&root, true);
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

        // ── 3. Human Entity Locks (MUSE Anti-Regression) ────────────────────
        ui.strong("Human Entity Locks (Protected from Agent/Solver)");
        if let Some(ref mut sess) = state.session {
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
                        let _ = sess.save_to_workspace(&root, true);
                    }
                } else {
                    ui.label(egui::RichText::new("Select an entity in Viewport/Outliner to lock.").small().weak());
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
                    let _ = sess.save_to_workspace(&root, true);
                    state.status_banner = format!("Unlocked entity #{id}");
                }
            }
        } else {
            ui.label(egui::RichText::new("Start a session to manage human entity locks.").small().weak());
        }

        ui.separator();

        // ── 4. Human Spatial Pin Notes ──────────────────────────────────────
        ui.strong("Human Spatial Feedback Pins");
        if let Some(ref mut sess) = state.session {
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
                    let _ = sess.save_to_workspace(&root, true);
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
                        }
                    }
                });
            }
            if pins_dirty {
                let _ = sess.save_to_workspace(&root, true);
            }
        } else {
            ui.label(egui::RichText::new("Start a session to attach spatial feedback pins.").small().weak());
        }

        ui.separator();

        // ── 5. 3-Tier Procedural & Diagnostic Memory Lookup ─────────────────
        ui.strong("Procedural Memory & Diagnostic Lessons");
        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut state.memory_query);
            if ui.button("Search").clicked() {
                match search_memory(&root, &state.memory_query, 5) {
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
    });

    out
}
