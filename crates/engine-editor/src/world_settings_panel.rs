//! UE5-style `World Settings` panel (`EditorTab::WorldSettings`).
//!
//! Holds level-wide global configuration: MPM Unified Physics, SDF World Baker,
//! and Rendering Pipeline / Ambient Animation / Still Frame Capture.

use crate::i18n::{sort_mode_label, t, tf};
use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_render_config::render_settings::SortMode;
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
            egui::CollapsingHeader::new(t("world.physics_mpm_unified") /* Physics (MPM Unified) */)
                .id_salt("Physics (MPM Unified)")
                .default_open(true)
                .show(ui, |ui| {
                    ui.label(tf("world.particles_particle_count_rigids_rigid", &[("particle_count", &host.mpm.particle_count()), ("rigid_body_count", &host.mpm.rigid_body_count()), ("cloth_sheet_count", &host.mpm.cloth_sheet_count()), ("force_field_count", &host.mpm.force_field_count())]) /* Particles: {particle_count} | Rigids: {rigid_body_count} | Cloth: {cloth_sheet_count} | Fields: {force_field_count} */);
                    ui.add(
                        egui::Slider::new(&mut host.mpm.gravity[1], -25.0..=5.0)
                            .text(t("world.gravity_y") /* Gravity Y */),
                    );
                    ui.add(
                        egui::Slider::new(&mut host.mpm.substeps_per_tick, 4..=24)
                            .text(t("world.substeps") /* Substeps */),
                    );
                    ui.add(
                        egui::Slider::new(&mut host.mpm.damping, 0.0..=4.0)
                            .text(t("world.damping") /* Damping */),
                    );
                    if ui.button(t("world.trigger_center_impulse") /* Trigger Center Impulse */).clicked() {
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
            egui::CollapsingHeader::new(t("world.world_baking_sdf") /* World Baking (SDF) */)
                .id_salt("World Baking (SDF)")
                .default_open(true)
                .show(ui, |ui| {
                    if ui
                        .add(
                            egui::Slider::new(&mut res, 0.05..=0.28)
                                .text(t("world.bake_res") /* Bake Res */),
                        )
                        .changed()
                    {
                        host.state.bake_resolution = res;
                    }
                    if ui.button(t("world.re_bake_sdf_world") /* Re-bake SDF World */).clicked() {
                        commands.push((EngineCommand::RebakeSdf { resolution: res }, None));
                    }
                });

            // ── 3. Rendering Pipeline & Capture ──
            egui::CollapsingHeader::new(t("world.rendering_pipeline_capture") /* Rendering Pipeline & Capture */)
                .id_salt("Rendering Pipeline & Capture")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(t("world.sorter") /* Sorter: */);
                        if ui
                            .selectable_label(
                                s.sort_mode == SortMode::GpuRadix,
                                sort_mode_label(SortMode::GpuRadix),
                            )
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
                            .selectable_label(
                                s.sort_mode == SortMode::CpuCounting,
                                sort_mode_label(SortMode::CpuCounting),
                            )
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

                    ui.separator();
                    if ui
                        .checkbox(&mut s.animate, t("world.ambient_splat_animation") /* Ambient Splat Animation */)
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
                                        .text(t("world.anim_speed") /* Anim Speed */),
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
                        if ui.button(t("world.export_1_1_png") /* Export 1:1 PNG */).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name("pixel_gs_native.png")
                                .add_filter("PNG", &["png"])
                                .save_file()
                            {
                                out.export_png_native = Some(p);
                            }
                        }
                        if ui.button(t("world.export_upscaled_png") /* Export Upscaled PNG */).clicked() {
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
