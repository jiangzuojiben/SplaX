//! Modular DI Video Scopes & `.cube` 3D LUT Tool (`scopes_tool`).

use super::{HarnessToolAction, HarnessToolsState};
use crate::canvas_view::ImageTextureCache;
use engine_core::i18n::{t, tf};

/// Compact 4-Panel Video Scopes + DI Grading QC readout embedded inside Canvas Inspector.
pub fn draw_scopes_inspector_section(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    attach_node: Option<&str>,
    connected: bool,
    textures: &mut ImageTextureCache,
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    ui.strong(t("harness.scopes.di_video_scopes_grading_qc") /* DI Video Scopes & Grading QC */);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                connected,
                egui::Button::new(t("harness.scopes.capture_4_panel_scopes") /* Capture 4-Panel Scopes */).small(),
            )
            .clicked()
        {
            out_actions.push(HarnessToolAction::CaptureColorScopes {
                attach_to_node: attach_node.map(str::to_string),
            });
        }
        if ui
            .add_enabled(
                connected,
                egui::Button::new(t("harness.scopes.run_grading_qc") /* Run Grading QC */).small(),
            )
            .clicked()
        {
            out_actions.push(HarnessToolAction::RunGradingAudit);
        }
    });

    if let Some(ref png) = state.last_scopes_png {
        if let Some(tex) = textures.get_or_load(ctx, png) {
            let avail_w = ui.available_width().clamp(160.0, 360.0);
            let aspect = (tex.size[1] as f32) / (tex.size[0].max(1) as f32);
            let resp = ui
                .add(
                    egui::Image::new((tex.handle.id(), egui::vec2(avail_w, avail_w * aspect)))
                        .corner_radius(4.0)
                        .sense(egui::Sense::click()),
                )
                .on_hover_text(t("harness.scopes.click_inspect_4_panel_video") /* Click to inspect 4-Panel Video Scopes in Lightbox */);
            if resp.clicked() {
                out_actions.push(HarnessToolAction::OpenLightbox {
                    title: t("common.n_4_panel_video_scopes") /* 4-Panel Video Scopes */.to_string(),
                    path: png.clone(),
                });
            }
        }
    }

    draw_grading_qc_summary(ui, state);
}

/// Interactive `.cube` 3D LUT Importer / Domain / Intensity / 33^3 Exporter controls.
pub fn draw_cube_lut_controls(
    ui: &mut egui::Ui,
    connected: bool,
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    ui.strong(t("harness.scopes.cube_3d_lut_pipeline_gpu") /* .cube 3D LUT Pipeline (GPU 32³ Baked) */);
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.lut_path_input)
                .desired_width(180.0)
                .hint_text(t("harness.scopes.res_path_look_cube") /* res://... or path/to/look.cube */),
        );
        if ui.small_button(t("common.browse") /* Browse... */).clicked() {
            if let Some(p) = rfd::FileDialog::new()
                .set_title(t("harness.scopes.select_iridas_davinci_cube_3d") /* Select Iridas / DaVinci .cube 3D LUT */)
                .add_filter(t("harness.scopes.n_3d_lut_cube") /* 3D LUT (.cube) */, &["cube"])
                .pick_file()
            {
                state.lut_path_input = p.display().to_string();
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(t("harness.scopes.domain") /* Domain: */);
        egui::ComboBox::from_id_salt("harness_cube_lut_domain")
            .selected_text(if state.lut_domain == "linear_working" {
                t("harness.scopes.linear_working_pre_tm") /* Linear Working (Pre-TM) */
            } else {
                t("harness.scopes.display_srgb_post_tm") /* Display sRGB (Post-TM) */
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut state.lut_domain,
                    "srgb_display".to_string(),
                    t("harness.scopes.display_srgb_post_tonemap") /* Display sRGB (Post-Tonemap) */,
                );
                ui.selectable_value(
                    &mut state.lut_domain,
                    "linear_working".to_string(),
                    t("harness.scopes.linear_working_pre_tonemap") /* Linear Working (Pre-Tonemap) */,
                );
            });
    });
    ui.add(egui::Slider::new(&mut state.lut_intensity, 0.0..=1.0).text(t("harness.scopes.intensity") /* Intensity */));
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                connected && !state.lut_path_input.trim().is_empty(),
                egui::Button::new(t("harness.scopes.apply_cube_to_studio") /* Apply .cube to Studio */).small(),
            )
            .clicked()
        {
            out_actions.push(HarnessToolAction::ImportCubeLut {
                path: state.lut_path_input.trim().to_string(),
                intensity: state.lut_intensity,
                domain: state.lut_domain.clone(),
            });
        }
        if ui
            .add_enabled(
                connected,
                egui::Button::new(t("harness.scopes.clear_lut") /* Clear LUT */).small(),
            )
            .clicked()
        {
            state.lut_path_input.clear();
            out_actions.push(HarnessToolAction::ClearCubeLut);
        }
        if ui
            .add_enabled(
                connected,
                egui::Button::new(t("harness.scopes.export_33_cube") /* Export 33³ .cube... */).small(),
            )
            .clicked()
        {
            if let Some(p) = rfd::FileDialog::new()
                .set_title(t("harness.scopes.export_33_3_cube_3d") /* Export 33^3 .cube 3D LUT */)
                .set_file_name("show_grade_33.cube")
                .add_filter(t("harness.scopes.n_3d_lut_cube") /* 3D LUT (.cube) */, &["cube"])
                .save_file()
            {
                out_actions.push(HarnessToolAction::ExportCubeLut {
                    path: p.display().to_string(),
                    title: state.lut_export_title.clone(),
                });
            }
        }
    });
}

pub fn draw_grading_qc_summary(ui: &mut egui::Ui, state: &HarnessToolsState) {
    if let Some(ref tel) = state.last_scopes_telemetry {
        let p02 = tel.get("luma_p02").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;
        let p50 = tel.get("luma_p50").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;
        let p98 = tel.get("luma_p98").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;
        let clip = tel.get("max_channel_clip_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let sat = tel.get("high_sat_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
        ui.label(
            egui::RichText::new(tf("harness.scopes.ire_p02_p50_p98_p02", &[("p02", &format!("{:.0}", p02)), ("p50", &format!("{:.0}", p50)), ("p98", &format!("{:.0}", p98)), ("clip", &format!("{:.1}", clip)), ("sat", &format!("{:.1}", sat))]) /* IRE P02/P50/P98: {p02}/{p50}/{p98} · MaxClip: {clip}% · HiSat: {sat}% */)
            .monospace()
            .small(),
        );
    }

    if let Some(ref gqc) = state.last_grading_qc {
        let passed = gqc.get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
        let col = if passed {
            egui::Color32::from_rgb(90, 220, 135)
        } else {
            egui::Color32::from_rgb(245, 100, 95)
        };
        if let Some(sum) = gqc.get("summary").and_then(|v| v.as_str()) {
            ui.label(egui::RichText::new(sum).small().strong().color(col));
        }
        if let Some(errs) = gqc.get("hard_errors").and_then(|v| v.as_array()) {
            for e in errs {
                if let Some(s) = e.as_str() {
                    ui.label(
                        egui::RichText::new(format!("✖ {s}"))
                            .small()
                            .color(egui::Color32::from_rgb(245, 105, 100)),
                    );
                }
            }
        }
        if let Some(warns) = gqc.get("warnings").and_then(|v| v.as_array()) {
            for w in warns {
                if let Some(s) = w.as_str() {
                    ui.label(
                        egui::RichText::new(format!("⚠ {s}"))
                            .small()
                            .color(egui::Color32::from_rgb(245, 195, 85)),
                    );
                }
            }
        }
        if let Some(advs) = gqc.get("advisories").and_then(|v| v.as_array()) {
            for a in advs.iter().take(4) {
                if let Some(s) = a.as_str() {
                    ui.label(egui::RichText::new(format!("ℹ {s}")).small().weak());
                }
            }
        }
    }
}

/// Full standalone panel rendered in the `Harness Tools` tab (`Scopes & .cube LUT` module).
pub fn draw_scopes_and_lut_panel(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    connected: bool,
    textures: &mut ImageTextureCache,
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    ui.columns(2, |cols| {
        cols[0].heading(t("harness.scopes.broadcast_di_4_panel_video") /* Broadcast / DI 4-Panel Video Scopes */);
        cols[0].label(
            egui::RichText::new(t("harness.scopes.captures_studio_final_frame_into") /* Captures Studio Final frame into a deterministic 960x544 4-Panel PNG: Luma Waveform (0-100 IRE), RGB Parade, Vectorscope (Rec.709 75% targets + Skin-Tone I-Line), and RGB+Luma Histogram. */)
            .small()
            .weak(),
        );
        cols[0].add_space(6.0);
        cols[0].horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    connected,
                    egui::Button::new(t("harness.scopes.capture_4_panel_scopes") /* Capture 4-Panel Scopes */),
                )
                .clicked()
            {
                out_actions.push(HarnessToolAction::CaptureColorScopes {
                    attach_to_node: None,
                });
            }
            if ui
                .add_enabled(
                    connected,
                    egui::Button::new(t("harness.scopes.run_style_agnostic_grading_qc") /* Run Style-Agnostic Grading QC */),
                )
                .clicked()
            {
                out_actions.push(HarnessToolAction::RunGradingAudit);
            }
        });
        cols[0].add_space(6.0);
        if let Some(ref png) = state.last_scopes_png {
            if let Some(tex) = textures.get_or_load(ctx, png) {
                let w = cols[0].available_width().clamp(260.0, 680.0);
                let aspect = (tex.size[1] as f32) / (tex.size[0].max(1) as f32);
                let r = cols[0]
                    .add(
                        egui::Image::new((tex.handle.id(), egui::vec2(w, w * aspect)))
                            .corner_radius(6.0)
                            .sense(egui::Sense::click()),
                    )
                    .on_hover_text(t("harness.scopes.click_to_enlarge_in_lightbox") /* Click to enlarge in Lightbox */);
                if r.clicked() {
                    out_actions.push(HarnessToolAction::OpenLightbox {
                        title: t("common.n_4_panel_video_scopes") /* 4-Panel Video Scopes */.to_string(),
                        path: png.clone(),
                    });
                }
            }
        } else {
            cols[0].label(
                egui::RichText::new(t("harness.scopes.no_video_scopes_captured_yet") /* No Video Scopes captured yet. Connect to SplaX Studio and click 'Capture 4-Panel Scopes'. */)
                .small()
                .weak(),
            );
        }
        cols[0].add_space(6.0);
        draw_grading_qc_summary(&mut cols[0], state);

        cols[1].heading(t("harness.scopes.bidirectional_cube_3d_lut_deck") /* Bidirectional .cube 3D LUT Deck */);
        cols[1].label(
            egui::RichText::new(t("harness.scopes.imports_any_iridas_davinci_cube") /* Imports any Iridas / DaVinci .cube (2^3..=65^3) directly into SplaX's dirty-cached 32^3 GPU combine_lut.wgsl baker (0.00ms per-pixel runtime overhead), or exports the active grade as a standard 33^3 .cube. */)
            .small()
            .weak(),
        );
        cols[1].add_space(8.0);
        cols[1].horizontal(|ui| {
            ui.label(t("harness.scopes.export_title") /* Export Title: */);
            ui.text_edit_singleline(&mut state.lut_export_title);
        });
        cols[1].add_space(4.0);
        draw_cube_lut_controls(&mut cols[1], connected, state, out_actions);
    });
}
