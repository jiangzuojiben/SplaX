//! Modular Lookdev Calibration Balls & Lighting QC Tool (`lookdev_tool`).

use super::{HarnessToolAction, HarnessToolsState};
use crate::canvas_view::ImageTextureCache;

pub fn draw_lighting_qc_telemetry(ui: &mut egui::Ui, state: &HarnessToolsState) {
    let Some(ref lqc) = state.last_lighting_qc else {
        ui.label(egui::RichText::new("No Lighting QC report captured yet.").small().weak());
        return;
    };
    ui.strong("Latest Lighting QC Telemetry");
    let passed = lqc.get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
    let col = if passed {
        egui::Color32::from_rgb(90, 220, 135)
    } else {
        egui::Color32::from_rgb(245, 100, 95)
    };
    if let Some(sum) = lqc.get("summary").and_then(|v| v.as_str()) {
        ui.label(egui::RichText::new(sum).small().strong().color(col));
    }
    if let Some(gb) = lqc
        .get("grey_ball")
        .and_then(|v| v.get("summary"))
        .and_then(|v| v.as_str())
    {
        ui.label(
            egui::RichText::new(format!("• {gb}"))
                .small()
                .color(egui::Color32::from_rgb(130, 210, 245)),
        );
    }
    if let Some(errs) = lqc.get("hard_errors").and_then(|v| v.as_array()) {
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
    if let Some(warns) = lqc.get("warnings").and_then(|v| v.as_array()) {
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
    if let Some(advs) = lqc.get("advisories").and_then(|v| v.as_array()) {
        for a in advs.iter().take(4) {
            if let Some(s) = a.as_str() {
                ui.label(egui::RichText::new(format!("ℹ {s}")).small().weak());
            }
        }
    }
}

pub fn draw_lookdev_and_lighting_panel(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    connected: bool,
    textures: &mut ImageTextureCache,
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    ui.heading("Lookdev Calibration Rig & Lighting Diagnostics");
    ui.label(
        egui::RichText::new(
            "Spawn calibrated 18% Matte Grey & Mirror Chrome Lookdev balls, run style-agnostic Lighting QC, or capture 3x3 AOV sheets directly from Studio.",
        )
        .small()
        .weak(),
    );
    ui.add_space(8.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(connected, egui::Button::new("+ Spawn 18% Grey & Chrome Balls"))
            .clicked()
        {
            out_actions.push(HarnessToolAction::LookdevRig { action: "spawn" });
        }
        if ui
            .add_enabled(connected, egui::Button::new("- Remove Lookdev Balls"))
            .clicked()
        {
            out_actions.push(HarnessToolAction::LookdevRig { action: "remove" });
        }
        if ui
            .add_enabled(connected, egui::Button::new("Run Lighting Audit"))
            .clicked()
        {
            out_actions.push(HarnessToolAction::RunLightingAudit);
        }
        if ui
            .add_enabled(connected, egui::Button::new("Capture 3x3 Lighting AOV"))
            .clicked()
        {
            out_actions.push(HarnessToolAction::CapturePassArtifact {
                node_id: None,
                kind: "lighting_aov_sheet",
                title: "3x3 Lighting AOV",
                pass: "lighting_aov_sheet",
            });
        }
    });
    ui.add_space(8.0);
    draw_lighting_qc_telemetry(ui, state);
    if let Some(ref png) = state.last_aov_png {
        if let Some(tex) = textures.get_or_load(ctx, png) {
            ui.add_space(8.0);
            let w = ui.available_width().clamp(260.0, 720.0);
            let aspect = (tex.size[1] as f32) / (tex.size[0].max(1) as f32);
            let r = ui
                .add(
                    egui::Image::new((tex.handle.id(), egui::vec2(w, w * aspect)))
                        .corner_radius(6.0)
                        .sense(egui::Sense::click()),
                )
                .on_hover_text("Click to inspect in Lightbox");
            if r.clicked() {
                out_actions.push(HarnessToolAction::OpenLightbox {
                    title: "3x3 Lighting AOV Sheet".to_string(),
                    path: png.clone(),
                });
            }
        }
    }
}
