//! Focused SplaX Lookdev & Stylization panel (`EditorTab::StyleAndPalette`).
//!
//! Covers Pipeline Mode & 1-Click Presets, 3DGS Splat & SH base controls,
//! mode-specific stylization (Pixel Art & Footprints / Painterly Impasto / Glyph & ASCII),
//! and Color Palette & Ramps.

use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_core::render_settings::{
    DitherMode, FootprintShape, GlyphCharsetMode, GlyphColorMode, PainterlyReliefLightMode,
    StylizationPipelineMode,
};
use engine_runtime::host::EngineHost;

type CommandVec = Vec<(EngineCommand, Option<String>)>;

pub fn draw_style_panel(ui: &mut egui::Ui, host: &EngineHost, commands: &mut CommandVec) {
    let mut s = host.state.settings.clone();

    egui::ScrollArea::vertical()
        .id_salt("style_palette_scroll")
        .show(ui, |ui| {
            // ── 1. Pipeline Mode & 1-Click Presets ──
            egui::CollapsingHeader::new("Pipeline Mode & 1-Click Presets")
                .default_open(true)
                .show(ui, |ui| {
                    let mut pm_changed = false;
                    egui::ComboBox::from_label("Pipeline Mode")
                        .selected_text(s.pipeline_mode.label())
                        .show_ui(ui, |ui| {
                            for m in StylizationPipelineMode::ALL {
                                pm_changed |= ui
                                    .selectable_value(&mut s.pipeline_mode, m, m.label())
                                    .changed();
                            }
                        });
                    if pm_changed {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    pipeline_mode: Some(s.pipeline_mode),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }
                    ui.horizontal_wrapped(|ui| {
                        for (label, id) in [
                            ("Pixel Art", "stylized_pbr_pixel"),
                            ("Oil Painting", "painterly_oil"),
                            ("Thick Impasto", "painterly_impasto"),
                            ("Watercolor", "painterly_watercolor"),
                        ] {
                            if ui.small_button(label).clicked() {
                                commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            style_preset: Some(id.to_string()),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }
                        }
                    });
                });

            // ── 2. 3DGS Splat & SH Base ──
            egui::CollapsingHeader::new("3DGS Splat & SH")
                .default_open(true)
                .show(ui, |ui| {
                    if ui
                        .add(egui::Slider::new(&mut s.splat_scale, 0.4..=2.5).text("Splat Scale"))
                        .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    splat_scale: Some(s.splat_scale),
                                    ..Default::default()
                                },
                            },
                            Some("style:splat_scale".into()),
                        ));
                    }
                    let mut sh_deg = s.sh_max_degree as i32;
                    if ui
                        .add(egui::Slider::new(&mut sh_deg, 0..=3).text("SH Max Degree"))
                        .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    sh_max_degree: Some(sh_deg.clamp(0, 3) as u8),
                                    ..Default::default()
                                },
                            },
                            Some("style:sh_degree".into()),
                        ));
                    }
                    if ui
                        .add(
                            egui::Slider::new(&mut s.sh_strength, 0.0..=2.0)
                                .text("SH View Strength"),
                        )
                        .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    sh_strength: Some(s.sh_strength),
                                    ..Default::default()
                                },
                            },
                            Some("style:sh_strength".into()),
                        ));
                    }
                });

            // ── 3. Pixel Art & Footprints ──
            let pixel_default_open = !matches!(
                s.pipeline_mode,
                StylizationPipelineMode::PainterlyImpasto | StylizationPipelineMode::GlyphAscii
            );
            egui::CollapsingHeader::new("Pixel Art & Footprints")
                .default_open(pixel_default_open)
                .show(ui, |ui| {
                    if ui
                        .add(egui::Slider::new(&mut s.pixel_scale, 1..=8).text("Pixel Scale"))
                        .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    pixel_scale: Some(s.pixel_scale),
                                    ..Default::default()
                                },
                            },
                            Some("style:pixel_scale".into()),
                        ));
                    }

                    let fp_label = s
                        .footprint_override
                        .map(|f| f.label())
                        .unwrap_or("Per-Splat (Baked)");
                    let mut fp_changed = false;
                    egui::ComboBox::from_label("Footprint")
                        .selected_text(fp_label)
                        .show_ui(ui, |ui| {
                            fp_changed |= ui
                                .selectable_value(
                                    &mut s.footprint_override,
                                    None,
                                    "Per-Splat (Baked)",
                                )
                                .changed();
                            for fp in FootprintShape::ALL {
                                fp_changed |= ui
                                    .selectable_value(&mut s.footprint_override, Some(fp), fp.label())
                                    .changed();
                            }
                        });
                    if fp_changed {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    footprint_override: Some(s.footprint_override),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }

                    let mut dm_changed = false;
                    egui::ComboBox::from_label("Dither")
                        .selected_text(s.dither_mode.label())
                        .show_ui(ui, |ui| {
                            for dm in DitherMode::ALL {
                                dm_changed |= ui
                                    .selectable_value(&mut s.dither_mode, dm, dm.label())
                                    .changed();
                            }
                        });
                    if dm_changed {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    dither_mode: Some(s.dither_mode),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }

                    if ui
                        .add(
                            egui::Slider::new(&mut s.dither_strength, 0.0..=1.5).text("Dither Str"),
                        )
                        .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    dither_strength: Some(s.dither_strength),
                                    ..Default::default()
                                },
                            },
                            Some("style:dither_str".into()),
                        ));
                    }

                    if ui.checkbox(&mut s.outline_enabled, "1px Outlines").changed() {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    outline_enabled: Some(s.outline_enabled),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }
                });

            // ── 4. Active Mode-Specific Stylization (Glyph/ASCII or Painterly Impasto) ──
            if s.pipeline_mode == StylizationPipelineMode::GlyphAscii {
                egui::CollapsingHeader::new("Glyph / ASCII (3DGS)")
                    .default_open(true)
                    .show(ui, |ui| {
                        let mut g = s.glyph_ascii.clone();
                        let mut changed = false;
                        let mut cell = g.cell_size_px as i32;
                        if ui
                            .add(egui::Slider::new(&mut cell, 4..=24).text("Cell Size (px)"))
                            .changed()
                        {
                            g.cell_size_px = cell.max(4) as u32;
                            changed = true;
                        }
                        egui::ComboBox::from_label("Charset Mode")
                            .selected_text(g.charset_mode.label())
                            .show_ui(ui, |ui| {
                                for c in GlyphCharsetMode::ALL {
                                    changed |= ui
                                        .selectable_value(&mut g.charset_mode, c, c.label())
                                        .changed();
                                }
                            });
                        egui::ComboBox::from_label("Color Mode")
                            .selected_text(g.color_mode.label())
                            .show_ui(ui, |ui| {
                                for c in GlyphColorMode::ALL {
                                    changed |= ui
                                        .selectable_value(&mut g.color_mode, c, c.label())
                                        .changed();
                                }
                            });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut g.fg_boost, 0.2..=4.0)
                                    .text("FG Luminance Boost"),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut g.bg_mix, 0.0..=1.0).text("BG Fill Mix"))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut g.depth_edge_weight, 0.0..=2.0)
                                    .text("Depth Edge Weight"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut g.jitter_stability, 0.0..=1.0)
                                    .text("Temporal Stability"),
                            )
                            .changed();
                        ui.horizontal(|ui| {
                            ui.label("FG Tint:");
                            changed |= ui.color_edit_button_rgb(&mut g.fg_tint).changed();
                            ui.label("BG:");
                            changed |= ui.color_edit_button_rgb(&mut g.bg_color).changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label("Atlas Slot:");
                            changed |= ui.text_edit_singleline(&mut g.custom_atlas_slot).changed();
                        });
                        if changed {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        glyph_ascii: Some(g),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                    });
            } else if s.pipeline_mode == StylizationPipelineMode::PainterlyImpasto {
                egui::CollapsingHeader::new("Painterly Impasto (3DGS Brushstrokes)")
                    .default_open(true)
                    .show(ui, |ui| {
                        let mut p = s.painterly.clone();
                        let mut changed = false;

                        ui.strong("Brush Geometry");
                        changed |= ui
                            .add(egui::Slider::new(&mut p.brush_size, 0.5..=3.0).text("Brush Size"))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut p.brush_length, 0.5..=2.5).text("Length"))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_thinness, 0.5..=2.5)
                                    .text("Thinness"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_roundness, 0.0..=1.0)
                                    .text("Roundness"),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut p.brush_bend, 0.0..=0.8).text("Curve Bend"))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_softness, 0.02..=0.45)
                                    .text("Softness"),
                            )
                            .changed();

                        ui.separator();
                        ui.strong("Bristles & Pigment");
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.bristle_density, 4.0..=64.0)
                                    .text("Bristle Density"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.grain_strength, 0.0..=2.0)
                                    .text("Grain Strength"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.streak_length, 0.2..=4.0)
                                    .text("Streak Length"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.edge_paint_load, 0.0..=1.0)
                                    .text("Edge Paint Load"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.paint_opacity, 0.15..=1.0)
                                    .text("Paint Opacity"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.hue_variation, 0.0..=0.15)
                                    .text("Hue Variation"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.value_variation, 0.0..=0.25)
                                    .text("Value / Temp Shift"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.saturation_boost, 0.6..=1.8)
                                    .text("Saturation"),
                            )
                            .changed();

                        ui.separator();
                        ui.strong("Orientation Flow & Adaptive Sizing");
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.flow_align_strength, 0.0..=1.0)
                                    .text("Tensor Flow Align"),
                            )
                            .changed();
                        changed |= ui
                            .checkbox(&mut p.depth_adaptive_enabled, "Depth & Detail Adaptive Brush")
                            .changed();
                        if p.depth_adaptive_enabled {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.depth_influence, 0.0..=1.0)
                                        .text("Depth Influence"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.detail_influence, 0.0..=1.0)
                                        .text("Detail Influence"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.min_size_mult, 0.3..=1.0)
                                        .text("Min Size Mult"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.max_size_mult, 1.0..=2.8)
                                        .text("Max Size Mult"),
                                )
                                .changed();
                        }

                        ui.separator();
                        ui.strong("Impasto Relief & Paper");
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.relief_strength, 0.0..=1.5)
                                    .text("Impasto Relief"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.impasto_specular, 0.0..=0.8)
                                    .text("Ridge Specular"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.paper_strength, 0.0..=1.0)
                                    .text("Paper Texture"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.paper_scale, 0.25..=4.0)
                                    .text("Paper Scale"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.light_offset_xy[0], -2.0..=2.0)
                                    .text("Light Offset X"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.light_offset_xy[1], -2.0..=2.0)
                                    .text("Light Offset Y"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.light_height, 0.1..=2.5)
                                    .text("Light Height"),
                            )
                            .changed();

                        ui.separator();
                        ui.strong("Handmade Ink Outlines & Frame");
                        changed |= ui
                            .checkbox(&mut p.ink_outline_enabled, "Handmade Ink Outlines")
                            .changed();
                        if p.ink_outline_enabled {
                            ui.horizontal(|ui| {
                                ui.label("Ink Color");
                                changed |= ui
                                    .color_edit_button_rgb(&mut p.ink_outline_color_srgb)
                                    .changed();
                                changed |= ui.checkbox(&mut p.ink_over_paint, "Over Paint").changed();
                            });
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.ink_outline_opacity, 0.0..=1.0)
                                        .text("Ink Opacity"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.ink_outline_thickness, 0.15..=3.0)
                                        .text("Ink Thickness"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.ink_outline_handmade, 0.0..=1.0)
                                        .text("Handmade Wobble"),
                                )
                                .changed();
                        }
                        changed |= ui
                            .checkbox(&mut p.frame_enabled, "Deckled Gallery Frame")
                            .changed();
                        if p.frame_enabled {
                            ui.horizontal(|ui| {
                                ui.label("Paper Color");
                                changed |= ui
                                    .color_edit_button_rgb(&mut p.frame_color_srgb)
                                    .changed();
                            });
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.frame_margin_px, 0.0..=200.0)
                                        .text("Margin (px)"),
                                )
                                .changed();
                        }

                        ui.separator();
                        ui.label(
                            egui::RichText::new(
                                "Painterly 2.0 (History / Mixbox / Point Relief / Zones)",
                            )
                            .strong(),
                        );
                        changed |= ui
                            .checkbox(&mut p.history_enabled, "Temporal Stroke History")
                            .changed();
                        if p.history_enabled {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.history_retention, 0.0..=0.98)
                                        .text("History Retention"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.motion_repaint_threshold, 0.005..=0.5)
                                        .text("Motion Repaint Threshold"),
                                )
                                .changed();
                            changed |= ui
                                .checkbox(&mut p.camera_reproject, "Camera Reproject")
                                .changed();
                        }
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.mixbox_blend, 0.0..=1.0)
                                    .text("Mixbox Pigment Blend"),
                            )
                            .changed();
                        egui::ComboBox::from_label("Relief Light Source")
                            .selected_text(p.relief_light_mode.label())
                            .show_ui(ui, |ui| {
                                for mode in PainterlyReliefLightMode::ALL {
                                    changed |= ui
                                        .selectable_value(
                                            &mut p.relief_light_mode,
                                            mode,
                                            mode.label(),
                                        )
                                        .changed();
                                }
                            });
                        if p.relief_light_mode == PainterlyReliefLightMode::Point2D {
                            ui.horizontal(|ui| {
                                ui.label("Point UV:");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut p.relief_point_uv[0])
                                            .speed(0.01)
                                            .range(0.0..=1.0),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut p.relief_point_uv[1])
                                            .speed(0.01)
                                            .range(0.0..=1.0),
                                    )
                                    .changed();
                            });
                        }
                        for (zi, zone) in p.brush_zones.iter_mut().enumerate() {
                            ui.push_id(zi, |ui| {
                                ui.collapsing(format!("Brush Zone {zi}"), |ui| {
                                    changed |= ui.checkbox(&mut zone.enabled, "Enabled").changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut zone.hue_range[0], 0.0..=1.0)
                                                .text("Hue Min"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut zone.hue_range[1], 0.0..=1.0)
                                                .text("Hue Max"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut zone.sat_min, 0.0..=1.0)
                                                .text("Sat Min"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut zone.val_min, 0.0..=1.0)
                                                .text("Val Min"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut zone.brush_size_mult, 0.2..=2.5)
                                                .text("Size Mult"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut zone.bristle_density_mult,
                                                0.2..=2.5,
                                            )
                                            .text("Bristle Mult"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(&mut zone.grain_mult, 0.0..=2.5)
                                                .text("Grain Mult"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut zone.paint_opacity_mult,
                                                0.1..=2.0,
                                            )
                                            .text("Opacity Mult"),
                                        )
                                        .changed();
                                });
                            });
                        }

                        if changed {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        painterly: Some(p),
                                        ..Default::default()
                                    },
                                },
                                Some("style:painterly".into()),
                            ));
                        }
                    });
            }

            // ── 5. Palette & Color Ramps ──
            egui::CollapsingHeader::new("Palette & Color Ramps")
                .default_open(true)
                .show(ui, |ui| {
                    let cur_name = host.state.active_palette().name.clone();
                    let names: Vec<String> = host
                        .state
                        .palettes
                        .iter()
                        .map(|p| p.name.clone())
                        .collect();
                    egui::ComboBox::from_label("Palette")
                        .selected_text(cur_name)
                        .show_ui(ui, |ui| {
                            for name in names {
                                if ui
                                    .selectable_label(
                                        host.state.active_palette().name == name,
                                        &name,
                                    )
                                    .clicked()
                                {
                                    commands.push((EngineCommand::SelectPalette { name }, None));
                                }
                            }
                        });

                    if ui
                        .checkbox(&mut s.use_color_ramps, "Ink Studio 4-Step Ramps")
                        .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    use_color_ramps: Some(s.use_color_ramps),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }
                });
        });
}
