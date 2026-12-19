//! Focused SplaX Lookdev & Stylization panel (`EditorTab::StyleAndPalette`).
//!
//! Covers Pipeline Mode & 1-Click Presets (`None` / `Pixel Art` / `Painterly Impasto` / `Glyph & ASCII`),
//! 3DGS Splat & SH base controls, strictly mode-gated stylization sections, and Palette & Color Ramps.

use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_render_config::render_settings::{
    DitherMode, EdgeSupersampleMode, FootprintShape, GlyphCharsetMode, GlyphColorMode,
    PainterlyMedium, PainterlyReliefLightMode, StylizationPipelineMode,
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
                            ("None (PBR)", "none_pbr"),
                            ("Pixel Art", "stylized_pbr_pixel"),
                            ("Oil Painting", "painterly_oil"),
                            ("Thick Impasto", "painterly_impasto"),
                            ("Watercolor", "painterly_watercolor"),
                            ("Anime Cel", "painterly_anime_cel"),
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
                        s.sh_max_degree = sh_deg.clamp(0, 3) as u8;
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    sh_max_degree: Some(s.sh_max_degree),
                                    ..Default::default()
                                },
                            },
                            Some("style:sh_degree".into()),
                        ));
                    }
                    if s.sh_max_degree > 0
                        && ui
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
                                    .selectable_value(
                                        &mut s.footprint_override,
                                        Some(fp),
                                        fp.label(),
                                    )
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

                    if s.footprint_override != Some(FootprintShape::SoftGaussian)
                        && ui
                            .add(
                                egui::Slider::new(&mut s.footprint_softness, 0.005..=0.5)
                                    .text("Footprint Softness"),
                            )
                            .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    footprint_softness: Some(s.footprint_softness),
                                    ..Default::default()
                                },
                            },
                            Some("style:footprint_softness".into()),
                        ));
                    }
                });

            // ── 3. Pixel Art (Visible only in StylizedHdrToPixel mode) ──
            if s.pipeline_mode == StylizationPipelineMode::StylizedHdrToPixel {
                egui::CollapsingHeader::new("Pixel Art")
                    .default_open(true)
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

                        if ui
                            .checkbox(&mut s.bayer_alpha_dither, "Bayer Alpha Dither")
                            .changed()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        bayer_alpha_dither: Some(s.bayer_alpha_dither),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        let mut es_changed = false;
                        egui::ComboBox::from_label("Edge Supersample")
                            .selected_text(s.edge_supersample.label())
                            .show_ui(ui, |ui| {
                                for mode in EdgeSupersampleMode::ALL {
                                    es_changed |= ui
                                        .selectable_value(
                                            &mut s.edge_supersample,
                                            mode,
                                            mode.label(),
                                        )
                                        .changed();
                                }
                            });
                        if es_changed {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        edge_supersample: Some(s.edge_supersample),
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

                        if s.dither_mode != DitherMode::None
                            && ui
                                .add(
                                    egui::Slider::new(&mut s.dither_strength, 0.0..=1.5)
                                        .text("Dither Str"),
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

                        if s.outline_enabled {
                            ui.indent("pixel_outline_opts", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Outline Color:");
                                    if ui
                                        .color_edit_button_rgb(&mut s.outline_color_srgb)
                                        .changed()
                                    {
                                        commands.push((
                                            EngineCommand::SetRenderSettings {
                                                patch: RenderSettingsPatch {
                                                    outline_color_srgb: Some(s.outline_color_srgb),
                                                    ..Default::default()
                                                },
                                            },
                                            Some("style:outline_color".into()),
                                        ));
                                    }
                                });
                                if ui
                                    .add(
                                        egui::Slider::new(&mut s.outline_depth_thresh, 0.05..=3.0)
                                            .text("Depth Thresh"),
                                    )
                                    .changed()
                                {
                                    commands.push((
                                        EngineCommand::SetRenderSettings {
                                            patch: RenderSettingsPatch {
                                                outline_depth_thresh: Some(s.outline_depth_thresh),
                                                ..Default::default()
                                            },
                                        },
                                        Some("style:outline_depth".into()),
                                    ));
                                }
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut s.outline_normal_thresh,
                                            -1.0..=0.95,
                                        )
                                        .text("Normal Thresh (-1=Off)"),
                                    )
                                    .changed()
                                {
                                    commands.push((
                                        EngineCommand::SetRenderSettings {
                                            patch: RenderSettingsPatch {
                                                outline_normal_thresh: Some(
                                                    s.outline_normal_thresh,
                                                ),
                                                ..Default::default()
                                            },
                                        },
                                        Some("style:outline_normal".into()),
                                    ));
                                }
                            });
                        }
                    });
            }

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
                        if g.charset_mode == GlyphCharsetMode::CustomAtlas {
                            ui.indent("glyph_custom_atlas_opts", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Atlas Slot:");
                                    changed |=
                                        ui.text_edit_singleline(&mut g.custom_atlas_slot).changed();
                                });
                                let mut cols = g.atlas_cols as i32;
                                if ui
                                    .add(egui::Slider::new(&mut cols, 1..=64).text("Atlas Cols"))
                                    .changed()
                                {
                                    g.atlas_cols = cols.clamp(1, 64) as u32;
                                    changed = true;
                                }
                                let mut rows = g.atlas_rows as i32;
                                if ui
                                    .add(egui::Slider::new(&mut rows, 1..=64).text("Atlas Rows"))
                                    .changed()
                                {
                                    g.atlas_rows = rows.clamp(1, 64) as u32;
                                    changed = true;
                                }
                            });
                        }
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
                            if g.color_mode != GlyphColorMode::QuantizedSplatColor {
                                ui.label("FG Tint:");
                                changed |= ui.color_edit_button_rgb(&mut g.fg_tint).changed();
                            }
                            ui.label("BG:");
                            changed |= ui.color_edit_button_rgb(&mut g.bg_color).changed();
                        });
                        if changed {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        glyph_ascii: Some(g),
                                        ..Default::default()
                                    },
                                },
                                Some("style:glyph_ascii".into()),
                            ));
                        }
                    });
            } else if s.pipeline_mode == StylizationPipelineMode::PainterlyImpasto {
                egui::CollapsingHeader::new("Painterly Impasto (3DGS Brushstrokes)")
                    .default_open(true)
                    .show(ui, |ui| {
                        let mut p = s.painterly.clone();
                        let mut changed = false;

                        egui::ComboBox::from_label("Painting Medium")
                            .selected_text(p.medium.label())
                            .show_ui(ui, |ui| {
                                for m in PainterlyMedium::ALL {
                                    changed |= ui
                                        .selectable_value(&mut p.medium, m, m.label())
                                        .changed();
                                }
                            });
                        ui.separator();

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
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.edge_overhang_px, 0.0..=10.0)
                                    .text("Silhouette Overhang (px)"),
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
                            ui.indent("painterly_adaptive_opts", |ui| {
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
                            });
                        }

                        ui.separator();
                        if p.medium == PainterlyMedium::AnimeCel {
                            ui.strong("Anime Cel & G-Pen Shading");
                            let mut cel_steps = p.anime_cel_steps as i32;
                            if ui
                                .add(egui::Slider::new(&mut cel_steps, 2..=5).text("Cel Shading Steps"))
                                .changed()
                            {
                                p.anime_cel_steps = cel_steps.clamp(2, 5) as u32;
                                changed = true;
                            }
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.anime_cel_softness, 0.02..=0.50)
                                        .text("Cel Edge Softness"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.anime_rim_strength, 0.0..=1.5)
                                        .text("Anime Rim Light"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.anime_shadow_hatch, 0.0..=1.0)
                                        .text("Shadow Pen Hatching"),
                                )
                                .changed();
                            ui.horizontal(|ui| {
                                ui.label("Shadow Tint");
                                changed |= ui
                                    .color_edit_button_rgb(&mut p.anime_shadow_tint_srgb)
                                    .changed();
                            });
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.paper_strength, 0.0..=1.0)
                                        .text("Paper Grain"),
                                )
                                .changed();
                            if p.paper_strength > 1e-4 || p.frame_enabled {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.paper_scale, 0.25..=4.0)
                                            .text("Paper Scale"),
                                    )
                                    .changed();
                            }
                        } else if p.medium == PainterlyMedium::Watercolor {
                            ui.strong("Watercolor Physics & Paper");
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.watercolor_edge_darkening, 0.0..=1.0)
                                        .text("Edge Pigment Pooling"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.watercolor_granulation, 0.0..=1.0)
                                        .text("Paper Granulation"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.watercolor_paper_reserve, 0.0..=1.0)
                                        .text("Highlight Paper Reserve"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.paper_strength, 0.0..=1.0)
                                        .text("Cold-Press Paper Tooth"),
                                )
                                .changed();
                            if p.paper_strength > 1e-4 || p.frame_enabled {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.paper_scale, 0.25..=4.0)
                                            .text("Paper Scale"),
                                    )
                                    .changed();
                            }
                        } else {
                            ui.strong("Impasto Relief & Canvas");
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
                                        .text("Canvas / Paper Texture"),
                                )
                                .changed();
                            if p.paper_strength > 1e-4 || p.frame_enabled {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.paper_scale, 0.25..=4.0)
                                            .text("Canvas Scale"),
                                    )
                                    .changed();
                            }
                            if p.relief_strength > 1e-4
                                || p.paper_strength > 1e-4
                                || p.impasto_specular > 1e-4
                            {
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
                            }
                        }

                        ui.separator();
                        ui.strong("Handmade Ink Outlines & Frame");
                        changed |= ui
                            .checkbox(&mut p.ink_outline_enabled, "Handmade Ink Outlines")
                            .changed();
                        if p.ink_outline_enabled {
                            ui.indent("painterly_ink_opts", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Ink Color");
                                    changed |= ui
                                        .color_edit_button_rgb(&mut p.ink_outline_color_srgb)
                                        .changed();
                                    changed |=
                                        ui.checkbox(&mut p.ink_over_paint, "Over Paint").changed();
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
                            });
                        }
                        changed |= ui
                            .checkbox(&mut p.frame_enabled, "Deckled Gallery Frame")
                            .changed();
                        if p.frame_enabled {
                            ui.indent("painterly_frame_opts", |ui| {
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
                            });
                        }

                        ui.separator();
                        ui.label(
                            egui::RichText::new("Painterly 2.0 (History / Mixbox / Zones)")
                                .strong(),
                        );
                        changed |= ui
                            .checkbox(&mut p.history_enabled, "Temporal Stroke History")
                            .changed();
                        if p.history_enabled {
                            ui.indent("painterly_history_opts", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.history_retention, 0.0..=0.98)
                                            .text("History Retention"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut p.motion_repaint_threshold,
                                            0.005..=0.5,
                                        )
                                        .text("Motion Repaint Threshold"),
                                    )
                                    .changed();
                                changed |= ui
                                    .checkbox(&mut p.camera_reproject, "Camera Reproject")
                                    .changed();
                            });
                        }
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.mixbox_blend, 0.0..=1.0)
                                    .text("Mixbox Pigment Blend"),
                            )
                            .changed();

                        for (zi, zone) in p.brush_zones.iter_mut().enumerate() {
                            ui.push_id(zi, |ui| {
                                let header = if zone.enabled {
                                    format!("Brush Zone {zi} (Active)")
                                } else {
                                    format!("Brush Zone {zi}")
                                };
                                ui.collapsing(header, |ui| {
                                    changed |= ui.checkbox(&mut zone.enabled, "Enabled").changed();
                                    if zone.enabled {
                                        changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut zone.hue_range[0],
                                                    0.0..=1.0,
                                                )
                                                .text("Hue Min"),
                                            )
                                            .changed();
                                        changed |= ui
                                            .add(
                                                egui::Slider::new(
                                                    &mut zone.hue_range[1],
                                                    0.0..=1.0,
                                                )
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
                                                egui::Slider::new(
                                                    &mut zone.brush_size_mult,
                                                    0.2..=2.5,
                                                )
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
                                    }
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

            // ── 5. Palette & Color Ramps (Visible only in StylizedHdrToPixel mode) ──
            if s.pipeline_mode == StylizationPipelineMode::StylizedHdrToPixel {
                egui::CollapsingHeader::new("Palette & Color Ramps")
                    .default_open(true)
                    .show(ui, |ui| {
                        let active_pal = host.state.active_palette();
                        let cur_name = active_pal.name.clone();
                        let is_bypass = active_pal.bypass;
                        let swatches = active_pal.colors.clone();
                        let names: Vec<String> = host
                            .state
                            .palettes
                            .iter()
                            .map(|p| p.name.clone())
                            .collect();
                        egui::ComboBox::from_label("Palette")
                            .selected_text(&cur_name)
                            .show_ui(ui, |ui| {
                                for name in names {
                                    if ui.selectable_label(cur_name == name, &name).clicked() {
                                        commands.push((EngineCommand::SelectPalette { name }, None));
                                    }
                                }
                            });

                        if !is_bypass {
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

                            if !swatches.is_empty() {
                                egui::CollapsingHeader::new(format!(
                                    "Palette Swatches ({})",
                                    swatches.len()
                                ))
                                .default_open(false)
                                .show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
                                        for (idx, &orig_rgb) in swatches.iter().enumerate() {
                                            let mut rgb = orig_rgb;
                                            let resp = ui
                                                .push_id(("pal_swatch", idx), |ui| {
                                                    ui.color_edit_button_srgb(&mut rgb)
                                                })
                                                .inner
                                                .on_hover_text(format!(
                                                    "Swatch #{idx} (#{:02X}{:02X}{:02X})",
                                                    rgb[0], rgb[1], rgb[2]
                                                ));
                                            if resp.changed() {
                                                commands.push((
                                                    EngineCommand::SetPaletteSwatch {
                                                        index: idx,
                                                        rgb,
                                                    },
                                                    Some(format!("style:swatch:{idx}")),
                                                ));
                                            }
                                        }
                                    });
                                });
                            }
                        }
                    });
            }
        });
}
