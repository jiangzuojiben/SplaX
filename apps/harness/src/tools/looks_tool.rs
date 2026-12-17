//! Modular Show Look (`.look.json`) & Master Light Rig (`.lightrig.json`) Presets Tool (`looks_tool`).

use super::{HarnessToolAction, HarnessToolsState};
use engine_core::i18n::{t, tf};
use engine_pipeline::{MasterLightRigPreset, ShowLookPreset, color_looks_dir, light_rigs_dir};
use std::path::Path;

pub fn draw_color_looks_compact(
    ui: &mut egui::Ui,
    connected: bool,
    goal_hint: &str,
    color_looks: &[ShowLookPreset],
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    ui.strong(tf("harness.looks.show_look_presets_color_looks", &[("color_looks_count", &color_looks.len())]) /* Show Look Presets ({color_looks_count}) */);
    ui.horizontal(|ui| {
        ui.label(t("harness.looks.id") /* ID: */);
        ui.add(egui::TextEdit::singleline(&mut state.look_save_id).desired_width(130.0));
        if ui
            .add_enabled(connected, egui::Button::new(t("common.save") /* Save */).small())
            .clicked()
        {
            out_actions.push(HarnessToolAction::SaveColorLook {
                id: state.look_save_id.clone(),
                name: if state.look_save_name.trim().is_empty() {
                    goal_hint.to_string()
                } else {
                    state.look_save_name.clone()
                },
                include_optical: state.look_include_optical,
            });
        }
    });
    ui.checkbox(
        &mut state.look_include_optical,
        t("harness.looks.include_optical_finishing_bloom_grain") /* Include Optical Finishing (Bloom/Grain/Vignette) */,
    );
    for look in color_looks.iter().take(6) {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(&look.name).small().strong());
            if ui
                .add_enabled(connected, egui::Button::new(t("harness.looks.apply") /* Apply */).small())
                .clicked()
            {
                out_actions.push(HarnessToolAction::ApplyColorLook {
                    id: look.id.clone(),
                });
            }
        });
    }
}

pub fn draw_light_rigs_compact(
    ui: &mut egui::Ui,
    connected: bool,
    goal_hint: &str,
    light_rigs: &[MasterLightRigPreset],
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    ui.strong(tf("harness.looks.master_light_rigs_light_rigs", &[("light_rigs_count", &light_rigs.len())]) /* Master Light Rigs ({light_rigs_count}) */);
    ui.horizontal(|ui| {
        ui.label(t("harness.looks.id") /* ID: */);
        ui.add(egui::TextEdit::singleline(&mut state.rig_save_id).desired_width(130.0));
        if ui
            .add_enabled(connected, egui::Button::new(t("common.save") /* Save */).small())
            .clicked()
        {
            out_actions.push(HarnessToolAction::SaveLightRig {
                id: state.rig_save_id.clone(),
                name: goal_hint.to_string(),
            });
        }
    });
    for rig in light_rigs.iter().take(6) {
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(&rig.name).small().strong());
            if ui
                .add_enabled(connected, egui::Button::new(t("harness.looks.apply") /* Apply */).small())
                .clicked()
            {
                out_actions.push(HarnessToolAction::ApplyLightRig {
                    id: rig.id.clone(),
                });
            }
        });
    }
}

pub fn draw_looks_and_rigs_panel(
    ui: &mut egui::Ui,
    workspace_root: &Path,
    connected: bool,
    color_looks: &[ShowLookPreset],
    light_rigs: &[MasterLightRigPreset],
    state: &mut HarnessToolsState,
    out_actions: &mut Vec<HarnessToolAction>,
) {
    ui.horizontal(|ui| {
        ui.heading(t("harness.looks.show_looks_master_light_rigs") /* Show Looks & Master Light Rigs */);
        if ui
            .small_button(t("harness.looks.refresh_libraries") /* Refresh Libraries */)
            .clicked()
        {
            out_actions.push(HarnessToolAction::RefreshPresets);
        }
    });
    ui.add_space(6.0);

    ui.columns(2, |cols| {
        cols[0].heading(tf("harness.looks.show_look_presets_color_looks", &[("color_looks_count", &color_looks.len())]) /* Show Look Presets ({color_looks_count}) */);
        let looks_dir = color_looks_dir(workspace_root);
        cols[0].label(
            egui::RichText::new(tf("harness.looks.stored_looks_dir_applies_colormanagement", &[("looks_dir", &looks_dir.display())]) /* Stored in `{looks_dir}`. Applies ColorManagement + optional optical finishing cleanly under GradingAuthor (never touches geometry or lights). */)
            .small()
            .weak(),
        );
        cols[0].add_space(6.0);
        cols[0].horizontal(|ui| {
            ui.label(t("harness.looks.id") /* ID: */);
            ui.add(egui::TextEdit::singleline(&mut state.look_save_id).desired_width(130.0));
            ui.label(t("harness.looks.name") /* Name: */);
            ui.add(egui::TextEdit::singleline(&mut state.look_save_name).desired_width(140.0));
        });
        cols[0].horizontal(|ui| {
            ui.checkbox(
                &mut state.look_include_optical,
                t("harness.looks.include_optical_finishing") /* Include Optical Finishing */,
            );
            if ui
                .add_enabled(
                    connected,
                    egui::Button::new(t("harness.looks.save_active_grade_as_look") /* Save Active Grade as Look */),
                )
                .clicked()
            {
                out_actions.push(HarnessToolAction::SaveColorLook {
                    id: state.look_save_id.clone(),
                    name: state.look_save_name.clone(),
                    include_optical: state.look_include_optical,
                });
            }
        });
        cols[0].separator();
        if color_looks.is_empty() {
            cols[0].label(
                egui::RichText::new(t("harness.looks.no_show_looks_saved_yet") /* No Show Looks saved yet. */)
                    .small()
                    .weak(),
            );
        } else {
            for look in color_looks {
                cols[0].horizontal_wrapped(|ui| {
                    ui.strong(&look.name);
                    ui.label(
                        egui::RichText::new(format!(
                            "[{}] · {:?} · {:?}",
                            look.id, look.color.working_space, look.color.tonemapper
                        ))
                        .monospace()
                        .small()
                        .weak(),
                    );
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.looks.apply_look") /* Apply Look */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::ApplyColorLook {
                            id: look.id.clone(),
                        });
                    }
                });
            }
        }

        cols[1].heading(tf("harness.looks.master_light_rigs_light_rigs", &[("light_rigs_count", &light_rigs.len())]) /* Master Light Rigs ({light_rigs_count}) */);
        let rigs_dir = light_rigs_dir(workspace_root);
        cols[1].label(
            egui::RichText::new(tf("harness.looks.stored_rigs_dir_applies_portable", &[("rigs_dir", &rigs_dir.display())]) /* Stored in `{rigs_dir}`. Applies portable lighting rig without touching modeled geometry. */)
            .small()
            .weak(),
        );
        cols[1].add_space(6.0);
        cols[1].horizontal(|ui| {
            ui.label(t("harness.looks.id") /* ID: */);
            ui.add(egui::TextEdit::singleline(&mut state.rig_save_id).desired_width(130.0));
            ui.label(t("harness.looks.name") /* Name: */);
            ui.add(egui::TextEdit::singleline(&mut state.rig_save_name).desired_width(140.0));
        });
        if cols[1]
            .add_enabled(
                connected,
                egui::Button::new(t("harness.looks.save_active_lights_as_rig") /* Save Active Lights as Rig */),
            )
            .clicked()
        {
            out_actions.push(HarnessToolAction::SaveLightRig {
                id: state.rig_save_id.clone(),
                name: state.rig_save_name.clone(),
            });
        }
        cols[1].separator();
        if light_rigs.is_empty() {
            cols[1].label(
                egui::RichText::new(t("harness.looks.no_master_light_rigs_saved") /* No Master Light Rigs saved yet. */)
                    .small()
                    .weak(),
            );
        } else {
            for rig in light_rigs {
                cols[1].horizontal_wrapped(|ui| {
                    ui.strong(&rig.name);
                    ui.label(
                        egui::RichText::new(tf("harness.looks.id_lights_count_lights", &[("id", &rig.id), ("lights_count", &rig.lights.len())]) /* [{id}] · {lights_count} lights */)
                        .monospace()
                        .small()
                        .weak(),
                    );
                    if ui
                        .add_enabled(
                            connected,
                            egui::Button::new(t("harness.looks.apply_rig") /* Apply Rig */).small(),
                        )
                        .clicked()
                    {
                        out_actions.push(HarnessToolAction::ApplyLightRig {
                            id: rig.id.clone(),
                        });
                    }
                });
            }
        }
    });
}
