//! UE5-style `World Settings` panel (`EditorTab::WorldSettings`).
//!
//! Holds level-wide global configuration: MPM Unified Physics, SDF World Baker,
//! and Rendering Pipeline / Ambient Animation / Still Frame Capture.

use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_core::render_settings::{NormalFilterMode, SortMode};
use engine_runtime::host::EngineHost;
use std::path::PathBuf;

type CommandVec = Vec<(EngineCommand, Option<String>)>;

#[derive(Default)]
pub struct WorldSettingsOutput {
    pub export_png_native: Option<PathBuf>,
    pub export_png_upscaled: Option<PathBuf>,
}

pub fn draw_world_settings_panel(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    commands: &mut CommandVec,
) -> WorldSettingsOutput {
    let mut out = WorldSettingsOutput::default();
    let mut s = host.state.settings.clone();
    let mut res = host.state.bake_resolution;

    egui::ScrollArea::vertical()
        .id_salt("world_settings_scroll")
        .show(ui, |ui| {
            // ── 1. Physics (MPM Unified) ──
            egui::CollapsingHeader::new("Physics (MPM Unified)")
                .default_open(true)
                .show(ui, |ui| {
                    ui.label(format!(
                        "Particles: {} | Rigids: {} | Cloth: {} | Fields: {}",
                        host.mpm.particle_count(),
                        host.mpm.rigid_body_count(),
                        host.mpm.cloth_sheet_count(),
                        host.mpm.force_field_count(),
                    ));
                    ui.add(
                        egui::Slider::new(&mut host.mpm.gravity[1], -25.0..=5.0).text("Gravity Y"),
                    );
                    ui.add(
                        egui::Slider::new(&mut host.mpm.substeps_per_tick, 4..=24).text("Substeps"),
                    );
                    ui.add(egui::Slider::new(&mut host.mpm.damping, 0.0..=4.0).text("Damping"));
                    if ui.button("Trigger Center Impulse").clicked() {
                        commands.push((
                            EngineCommand::ApplyImpulse {
                                pos: [0.0, 0.6, 0.2],
                                impulse: [0.0, 5.5, 0.0],
                                radius: 1.8,
                            },
                            None,
                        ));
                    }
                });

            // ── 2. World Baking (SDF) ──
            egui::CollapsingHeader::new("World Baking (SDF)")
                .default_open(true)
                .show(ui, |ui| {
                    if ui
                        .add(egui::Slider::new(&mut res, 0.05..=0.28).text("Bake Res"))
                        .changed()
                    {
                        host.state.bake_resolution = res;
                    }
                    if ui.button("Re-bake SDF World").clicked() {
                        commands.push((EngineCommand::RebakeSdf { resolution: res }, None));
                    }
                });

            // ── 3. Rendering Pipeline & Capture ──
            egui::CollapsingHeader::new("Rendering Pipeline & Capture")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Sorter:");
                        if ui
                            .selectable_label(s.sort_mode == SortMode::GpuRadix, "GPU Radix")
                            .clicked()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        sort_mode: Some(SortMode::GpuRadix),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                        if ui
                            .selectable_label(s.sort_mode == SortMode::CpuCounting, "CPU Counting")
                            .clicked()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        sort_mode: Some(SortMode::CpuCounting),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                    });

                    let mut nf_changed = false;
                    egui::ComboBox::from_label("Normal Filter")
                        .selected_text(s.normal_filter_mode.label())
                        .show_ui(ui, |ui| {
                            for mode in NormalFilterMode::ALL {
                                nf_changed |= ui
                                    .selectable_value(&mut s.normal_filter_mode, mode, mode.label())
                                    .changed();
                            }
                        });
                    if nf_changed {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    normal_filter_mode: Some(s.normal_filter_mode),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }

                    ui.separator();
                    if ui
                        .checkbox(&mut s.animate, "Ambient Splat Animation")
                        .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    animate: Some(s.animate),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }
                    if s.animate {
                        ui.indent("world_anim_opts", |ui| {
                            if ui
                                .add(
                                    egui::Slider::new(&mut s.anim_speed, 0.0..=5.0)
                                        .text("Anim Speed"),
                                )
                                .changed()
                            {
                                commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            anim_speed: Some(s.anim_speed),
                                            ..Default::default()
                                        },
                                    },
                                    Some("world:anim_speed".into()),
                                ));
                            }
                        });
                    }

                    ui.add_space(4.0);
                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("Export 1:1 PNG").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name("pixel_gs_native.png")
                                .add_filter("PNG", &["png"])
                                .save_file()
                            {
                                out.export_png_native = Some(p);
                            }
                        }
                        if ui.button("Export Upscaled PNG").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name("pixel_gs_upscaled.png")
                                .add_filter("PNG", &["png"])
                                .save_file()
                            {
                                out.export_png_upscaled = Some(p);
                            }
                        }
                    });
                });
        });

    out
}
