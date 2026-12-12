//! Extensible Workflow Templates, Reference-Image Provider Config & 3-Tier Memory Browser.

use engine_pipeline::{
    HarnessProvidersFile, ImageGenProvider, ImageGenProviderKind, MasterLightRigPreset,
    MemorySearchResult, WorkflowDefinition, search_memory,
};
use std::path::Path;

pub struct TemplatesViewState {
    pub clone_source_id: String,
    pub clone_new_id: String,
    pub clone_new_name: String,
    // Provider quick-add form
    pub new_prov_id: String,
    pub new_prov_label: String,
    pub new_prov_is_http: bool,
    pub new_prov_endpoint_or_prog: String,
    pub new_prov_args: String,
    // 3-Tier Memory Search
    pub memory_query: String,
    pub memory_results: Option<MemorySearchResult>,
}

impl Default for TemplatesViewState {
    fn default() -> Self {
        Self {
            clone_source_id: "modeling_strict".to_string(),
            clone_new_id: "my_custom_modeling".to_string(),
            clone_new_name: "Custom Studio Modeling Workflow".to_string(),
            new_prov_id: "local_comfy".to_string(),
            new_prov_label: "Local Image Gen (ComfyUI / Script)".to_string(),
            new_prov_is_http: false,
            new_prov_endpoint_or_prog: "python".to_string(),
            new_prov_args: "scripts/gen_ref.py --prompt {prompt} --out {out}".to_string(),
            memory_query: "floating support".to_string(),
            memory_results: None,
        }
    }
}

#[derive(Default)]
pub struct TemplatesViewActions {
    pub start_run_with_template: Option<String>,
    pub export_custom_template: Option<(String, String, String)>,
    pub reload_templates: bool,
    pub add_provider: Option<ImageGenProvider>,
    pub remove_provider_idx: Option<usize>,
    pub apply_light_rig_id: Option<String>,
}

pub fn draw_templates_view(
    ui: &mut egui::Ui,
    workspace_root: &Path,
    templates: &[WorkflowDefinition],
    providers: &HarnessProvidersFile,
    light_rigs: &[MasterLightRigPreset],
    connected: bool,
    state: &mut TemplatesViewState,
) -> TemplatesViewActions {
    let mut actions = TemplatesViewActions::default();

    egui::ScrollArea::vertical()
        .id_salt("ext_harness_templates_scroll")
        .show(ui, |ui| {
            // ── Section 1: Extensible Workflow Templates ──
            ui.horizontal(|ui| {
                ui.heading(format!("Extensible Workflow Templates ({})", templates.len()));
                if ui.small_button("Refresh .splax/workflows/").clicked() {
                    actions.reload_templates = true;
                }
            });
            ui.label(
                egui::RichText::new(format!(
                    "Drop any custom `*.workflow.json` into `{}` to register new Workflows automatically.",
                    engine_pipeline::workflows_dir(workspace_root).display()
                ))
                .small()
                .weak(),
            );
            ui.add_space(6.0);

            for tpl in templates {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(26, 29, 37))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(50, 56, 70)))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.strong(&tpl.name);
                            ui.label(
                                egui::RichText::new(format!("[{}] v{}", tpl.id, tpl.version))
                                    .monospace()
                                    .small()
                                    .weak(),
                            );
                            if tpl.strict_mode {
                                ui.label(
                                    egui::RichText::new("STRICT GATES")
                                        .small()
                                        .strong()
                                        .color(egui::Color32::from_rgb(245, 190, 85)),
                                );
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button("Start Run").clicked() {
                                    actions.start_run_with_template = Some(tpl.id.clone());
                                }
                            });
                        });
                        if !tpl.description.is_empty() {
                            ui.label(egui::RichText::new(&tpl.description).small().weak());
                        }
                        let stages: Vec<&str> = tpl.nodes.iter().map(|n| n.title.as_str()).collect();
                        ui.label(
                            egui::RichText::new(format!("Flow: {}", stages.join("  →  ")))
                                .small()
                                .color(egui::Color32::from_rgb(130, 190, 245)),
                        );
                    });
                ui.add_space(6.0);
            }

            // Clone / Export Custom Template
            egui::CollapsingHeader::new("+ Create / Export Custom `.workflow.json` Template")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Base template:");
                        egui::ComboBox::from_id_salt("clone_base_tpl")
                            .selected_text(&state.clone_source_id)
                            .show_ui(ui, |ui| {
                                for t in templates {
                                    ui.selectable_value(&mut state.clone_source_id, t.id.clone(), &t.id);
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label("New ID:");
                        ui.text_edit_singleline(&mut state.clone_new_id);
                        ui.label("Display Name:");
                        ui.text_edit_singleline(&mut state.clone_new_name);
                    });
                    if ui.button("Export to `.splax/workflows/<id>.workflow.json`").clicked()
                        && !state.clone_new_id.trim().is_empty()
                    {
                        actions.export_custom_template = Some((
                            state.clone_source_id.clone(),
                            state.clone_new_id.trim().to_string(),
                            state.clone_new_name.trim().to_string(),
                        ));
                    }
                });

            ui.add_space(12.0);
            ui.separator();

            // ── Section 2: Reference Image Providers (Zero-TLS Local Command / Local HTTP) ──
            ui.heading(format!(
                "Reference Image Providers ({})",
                providers.image_providers.len()
            ));
            ui.label(
                egui::RichText::new(format!(
                    "Stored in `{}`. Supports local scripts (`{{prompt}}`, `{{out}}`, `{{ref}}`) or local HTTP JSON endpoints (e.g. ComfyUI on 127.0.0.1).",
                    engine_pipeline::providers_config_path(workspace_root).display()
                ))
                .small()
                .weak(),
            );
            for (idx, prov) in providers.image_providers.iter().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(&prov.label);
                    ui.label(egui::RichText::new(format!("[{}]", prov.id)).monospace().small().weak());
                    match &prov.kind {
                        ImageGenProviderKind::LocalCommand { program, args } => {
                            ui.label(
                                egui::RichText::new(format!("CMD: {} {}", program, args.join(" ")))
                                    .monospace()
                                    .small(),
                            );
                        }
                        ImageGenProviderKind::LocalHttpJson { url, .. } => {
                            ui.label(egui::RichText::new(format!("HTTP POST: {url}")).monospace().small());
                        }
                    }
                    if ui.small_button("Remove").clicked() {
                        actions.remove_provider_idx = Some(idx);
                    }
                });
            }
            egui::CollapsingHeader::new("+ Add Reference Image Provider")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut state.new_prov_is_http, false, "Local Command");
                        ui.selectable_value(&mut state.new_prov_is_http, true, "Local HTTP JSON");
                    });
                    ui.horizontal(|ui| {
                        ui.label("ID:");
                        ui.text_edit_singleline(&mut state.new_prov_id);
                        ui.label("Label:");
                        ui.text_edit_singleline(&mut state.new_prov_label);
                    });
                    if state.new_prov_is_http {
                        ui.horizontal(|ui| {
                            ui.label("HTTP URL:");
                            ui.add(
                                egui::TextEdit::singleline(&mut state.new_prov_endpoint_or_prog)
                                    .desired_width(340.0)
                                    .hint_text("http://127.0.0.1:8188/generate"),
                            );
                        });
                    } else {
                        ui.horizontal(|ui| {
                            ui.label("Program:");
                            ui.text_edit_singleline(&mut state.new_prov_endpoint_or_prog);
                            ui.label("Args:");
                            ui.add(
                                egui::TextEdit::singleline(&mut state.new_prov_args)
                                    .desired_width(320.0),
                            );
                        });
                    }
                    if ui.button("Save Provider").clicked()
                        && !state.new_prov_id.trim().is_empty()
                        && !state.new_prov_endpoint_or_prog.trim().is_empty()
                    {
                        let kind = if state.new_prov_is_http {
                            ImageGenProviderKind::LocalHttpJson {
                                url: state.new_prov_endpoint_or_prog.trim().to_string(),
                                extra_fields: serde_json::json!({}),
                            }
                        } else {
                            ImageGenProviderKind::LocalCommand {
                                program: state.new_prov_endpoint_or_prog.trim().to_string(),
                                args: state
                                    .new_prov_args
                                    .split_whitespace()
                                    .map(str::to_string)
                                    .collect(),
                            }
                        };
                        actions.add_provider = Some(ImageGenProvider {
                            id: state.new_prov_id.trim().to_string(),
                            label: state.new_prov_label.trim().to_string(),
                            kind,
                        });
                    }
                });

            ui.add_space(12.0);
            ui.separator();

            // ── Section 2.5: Master Light Rig Presets (Master -> Shot Propagation) ──
            ui.heading(format!("Master Light Rig Presets ({})", light_rigs.len()));
            ui.label(
                egui::RichText::new(format!(
                    "Reusable film/game lighting rigs stored in `{}`. Applying replaces lights & grading without touching geometry.",
                    engine_pipeline::light_rigs_dir(workspace_root).display()
                ))
                .small()
                .weak(),
            );
            if light_rigs.is_empty() {
                ui.label(egui::RichText::new("No Master Light Rigs saved yet. Export one from `lighting_cinematic` Finalize stage.").small().weak());
            } else {
                for rig in light_rigs {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(&rig.name);
                        ui.label(
                            egui::RichText::new(format!(
                                "[{}] · {} lights · {:?}",
                                rig.id,
                                rig.lights.len(),
                                rig.render_settings.color.tonemapper
                            ))
                            .monospace()
                            .small()
                            .weak(),
                        );
                        if ui
                            .add_enabled(connected, egui::Button::new("Apply Rig to Studio").small())
                            .clicked()
                        {
                            actions.apply_light_rig_id = Some(rig.id.clone());
                        }
                    });
                }
            }

            ui.add_space(12.0);
            ui.separator();

            // ── Section 3: 3-Tier Procedural & Diagnostic Memory Search ──
            ui.heading("3-Tier Procedural & Diagnostic Memory");
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut state.memory_query)
                        .desired_width(280.0)
                        .hint_text("Search verified recipes & diagnostic lessons..."),
                );
                if ui.button("Search Memory").clicked() {
                    if let Ok(res) = search_memory(workspace_root, &state.memory_query, 10) {
                        state.memory_results = Some(res);
                    }
                }
            });
            if let Some(ref res) = state.memory_results {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Matched {} recipe(s) and {} diagnostic lesson(s):",
                        res.recipes.len(),
                        res.lessons.len()
                    ))
                    .small()
                    .weak(),
                );
                for r in &res.recipes {
                    ui.label(format!(
                        "• [Recipe] {} (score={:.1}) — {}",
                        r.name, r.verified_score, r.summary
                    ));
                }
                for l in &res.lessons {
                    ui.label(format!(
                        "• [Lesson] {} → Fix: {}",
                        l.symptom, l.fix_strategy
                    ));
                }
            }
        });

    actions
}
