//! Extensible Workflow Templates, Reference-Image Provider Config & 3-Tier Memory Browser.

use engine_core::i18n::{UiLanguage, current_language, t, tf};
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
    pub set_language: Option<UiLanguage>,
    pub reload_language: bool,
}

fn localized_template_description(tpl: &WorkflowDefinition) -> &str {
    match tpl.id.as_str() {
        "modeling_strict" => t("harness.templates.desc.modeling_strict") /* Strict Unreal-Canvas-style 3D asset & scene modeling pipeline enforcing Design Brief -> Approved Reference Images -> 3D Modeling -> Deterministic Verification (auto-rework loop on failure) -> Finalize. */,
        "gameplay_feature" => t("harness.templates.desc.gameplay_feature") /* Strict Gameplay & Luau scripting workflow: Feature Contract -> Luau & ECS Implementation -> Script Check & Headless Playtest Gate (auto-rework on error) -> Finalize. */,
        "lighting_cinematic" => t("harness.templates.desc.lighting_cinematic") /* Film & AAA game layered lighting pipeline with engine-enforced LightingAuthor geometry lock, 18% Grey/Chrome Lookdev calibration balls, Clay (LightingOnly) master key pass, style-agnostic Lighting QC + 3x3 AOV Dailies review, and Master Light Rig preset export. */,
        "color_grading_di" => t("harness.templates.desc.color_grading_di") /* Film DI (DaVinci Resolve / ACES) color grading workflow with GradingAuthor fence (locks BOTH geometry & 3D lights), 4-Panel Broadcast Video Scopes, bidirectional .cube 3D LUT GPU compositing/export, optional skippable Optical Finishing, and portable Show Look presets. */,
        _ => &tpl.description,
    }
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
            // ── Section 0: Settings & Language Preferences ──
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(26, 30, 39))
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(56, 66, 86)))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(t("harness.templates.settings_language_preferences") /* Settings & Language Preferences */);
                        ui.separator();
                        ui.label(t("harness.templates.language") /* Language: */);
                        let cur_lang = current_language();
                        for lang in UiLanguage::ALL {
                            if ui
                                .selectable_label(cur_lang == lang, lang.native_label())
                                .clicked()
                                && cur_lang != lang
                            {
                                actions.set_language = Some(lang);
                            }
                        }
                        if ui
                            .small_button(t("harness.templates.sync_from_disk") /* Sync from Disk */)
                            .on_hover_text(t("harness.templates.reload_language_preference_from_shared") /* Reload language preference from shared ui_preferences.ron (synced with SplaX Studio) */)
                            .clicked()
                        {
                            actions.reload_language = true;
                        }
                    });
                    ui.label(
                        egui::RichText::new(t("harness.templates.switches_live_zero_restart_preference") /* Switches live with zero restart. Preference is persisted to shared ui_preferences.ron and synced with SplaX Studio. */)
                        .small()
                        .weak(),
                    );
                });

            ui.add_space(10.0);

            // ── Section 1: Extensible Workflow Templates ──
            ui.horizontal(|ui| {
                ui.heading(tf("harness.templates.extensible_workflow_templates_templates_coun", &[("templates_count", &templates.len())]) /* Extensible Workflow Templates ({templates_count}) */);
                if ui
                    .small_button(t("harness.templates.refresh_splax_workflows") /* Refresh .splax/workflows/ */)
                    .clicked()
                {
                    actions.reload_templates = true;
                }
            });
            let wf_dir = engine_pipeline::workflows_dir(workspace_root);
            ui.label(
                egui::RichText::new(tf("harness.templates.drop_any_custom_workflow_json", &[("wf_dir", &wf_dir.display())]) /* Drop any custom `*.workflow.json` into `{wf_dir}` to register new Workflows automatically. */)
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
                                    egui::RichText::new(t("harness.templates.strict_gates") /* STRICT GATES */)
                                        .small()
                                        .strong()
                                        .color(egui::Color32::from_rgb(245, 190, 85)),
                                );
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button(t("harness.templates.start_run") /* Start Run */).clicked() {
                                    actions.start_run_with_template = Some(tpl.id.clone());
                                }
                            });
                        });
                        let desc = localized_template_description(tpl);
                        if !desc.is_empty() {
                            ui.label(egui::RichText::new(desc).small().weak());
                        }
                        let stages: Vec<&str> = tpl.nodes.iter().map(|n| n.title.as_str()).collect();
                        let joined = stages.join("  →  ");
                        ui.label(
                            egui::RichText::new(tf("harness.templates.flow_joined", &[("joined", &joined)]) /* Flow: {joined} */)
                            .small()
                            .color(egui::Color32::from_rgb(130, 190, 245)),
                        );
                    });
                ui.add_space(6.0);
            }

            // Clone / Export Custom Template
            egui::CollapsingHeader::new(t("harness.templates.create_export_custom_workflow_json") /* + Create / Export Custom `.workflow.json` Template */)
            .id_salt("harness_export_custom_tpl")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(t("harness.templates.base_template") /* Base template: */);
                    egui::ComboBox::from_id_salt("clone_base_tpl")
                        .selected_text(&state.clone_source_id)
                        .show_ui(ui, |ui| {
                            for t in templates {
                                ui.selectable_value(&mut state.clone_source_id, t.id.clone(), &t.id);
                            }
                        });
                });
                ui.horizontal(|ui| {
                    ui.label(t("harness.templates.new_id") /* New ID: */);
                    ui.text_edit_singleline(&mut state.clone_new_id);
                    ui.label(t("harness.templates.display_name") /* Display Name: */);
                    ui.text_edit_singleline(&mut state.clone_new_name);
                });
                if ui
                    .button(t("harness.templates.export_splax_workflows_id_workflow") /* Export to `.splax/workflows/<id>.workflow.json` */)
                    .clicked()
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
            ui.heading(tf("harness.templates.reference_image_providers_image_providers", &[("image_providers_count", &providers.image_providers.len())]) /* Reference Image Providers ({image_providers_count}) */);
            let prov_cfg_path = engine_pipeline::providers_config_path(workspace_root);
            ui.label(
                egui::RichText::new(tf("harness.templates.stored_prov_cfg_path_supports", &[("prov_cfg_path", &prov_cfg_path.display())]) /* Stored in `{prov_cfg_path}`. Supports local scripts (`{{prompt}}`, `{{out}}`, `{{ref}}`) or local HTTP JSON endpoints (e.g. ComfyUI on 127.0.0.1). */)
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
                    if ui.small_button(t("harness.templates.remove") /* Remove */).clicked() {
                        actions.remove_provider_idx = Some(idx);
                    }
                });
            }
            egui::CollapsingHeader::new(t("harness.templates.add_reference_image_provider") /* + Add Reference Image Provider */)
            .id_salt("harness_add_ref_provider")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut state.new_prov_is_http,
                        false,
                        t("harness.templates.local_command") /* Local Command */,
                    );
                    ui.selectable_value(
                        &mut state.new_prov_is_http,
                        true,
                        t("harness.templates.local_http_json") /* Local HTTP JSON */,
                    );
                });
                ui.horizontal(|ui| {
                    ui.label(t("harness.templates.id") /* ID: */);
                    ui.text_edit_singleline(&mut state.new_prov_id);
                    ui.label(t("harness.templates.label") /* Label: */);
                    ui.text_edit_singleline(&mut state.new_prov_label);
                });
                if state.new_prov_is_http {
                    ui.horizontal(|ui| {
                        ui.label(t("harness.templates.http_url") /* HTTP URL: */);
                        ui.add(
                            egui::TextEdit::singleline(&mut state.new_prov_endpoint_or_prog)
                                .desired_width(340.0)
                                .hint_text("http://127.0.0.1:8188/generate"),
                        );
                    });
                } else {
                    ui.horizontal(|ui| {
                        ui.label(t("harness.templates.program") /* Program: */);
                        ui.text_edit_singleline(&mut state.new_prov_endpoint_or_prog);
                        ui.label(t("harness.templates.args") /* Args: */);
                        ui.add(
                            egui::TextEdit::singleline(&mut state.new_prov_args)
                                .desired_width(320.0),
                        );
                    });
                }
                if ui.button(t("harness.templates.save_provider") /* Save Provider */).clicked()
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
            ui.heading(tf("harness.templates.master_light_rig_presets_light", &[("light_rigs_count", &light_rigs.len())]) /* Master Light Rig Presets ({light_rigs_count}) */);
            let rigs_dir = engine_pipeline::light_rigs_dir(workspace_root);
            ui.label(
                egui::RichText::new(tf("harness.templates.reusable_film_game_lighting_rigs", &[("rigs_dir", &rigs_dir.display())]) /* Reusable film/game lighting rigs stored in `{rigs_dir}`. Applying replaces lights & grading without touching geometry. */)
                .small()
                .weak(),
            );
            if light_rigs.is_empty() {
                ui.label(
                    egui::RichText::new(t("harness.templates.no_master_light_rigs_saved") /* No Master Light Rigs saved yet. Export one from `lighting_cinematic` Finalize stage. */)
                    .small()
                    .weak(),
                );
            } else {
                for rig in light_rigs {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(&rig.name);
                        ui.label(
                            egui::RichText::new(tf("harness.templates.id_lights_count_lights_tonemapper", &[("id", &rig.id), ("lights_count", &rig.lights.len()), ("tonemapper", &format!("{:?}", rig.render_settings.color.tonemapper))]) /* [{id}] · {lights_count} lights · {tonemapper} */)
                            .monospace()
                            .small()
                            .weak(),
                        );
                        if ui
                            .add_enabled(
                                connected,
                                egui::Button::new(t("harness.templates.apply_rig_to_studio") /* Apply Rig to Studio */)
                                    .small(),
                            )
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
            ui.heading(t("harness.templates.n_3_tier_procedural_diagnostic_memory") /* 3-Tier Procedural & Diagnostic Memory */);
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut state.memory_query)
                        .desired_width(280.0)
                        .hint_text(t("harness.templates.search_verified_recipes_diagnostic_lessons") /* Search verified recipes & diagnostic lessons... */),
                );
                if ui.button(t("harness.templates.search_memory") /* Search Memory */).clicked() {
                    if let Ok(res) = search_memory(workspace_root, &state.memory_query, 10) {
                        state.memory_results = Some(res);
                    }
                }
            });
            if let Some(ref res) = state.memory_results {
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(tf("harness.templates.matched_recipes_count_recipe_s", &[("recipes_count", &res.recipes.len()), ("lessons_count", &res.lessons.len())]) /* Matched {recipes_count} recipe(s) and {lessons_count} diagnostic lesson(s): */)
                    .small()
                    .weak(),
                );
                for r in &res.recipes {
                    ui.label(tf("harness.templates.recipe_name_score_verified_score", &[("name", &r.name), ("verified_score", &format!("{:.1}", r.verified_score)), ("summary", &r.summary)]) /* • [Recipe] {name} (score={verified_score}) — {summary} */);
                }
                for l in &res.lessons {
                    ui.label(tf("harness.templates.lesson_symptom_fix_fix_strategy", &[("symptom", &l.symptom), ("fix_strategy", &l.fix_strategy)]) /* • [Lesson] {symptom} → Fix: {fix_strategy} */);
                }
            }
        });

    actions
}
