//! Focused SplaX Lookdev & Stylization panel (`EditorTab::StyleAndPalette`).
//!
//! Covers Pipeline Mode & 1-Click Presets (`None` / `Pixel Art` / `Painterly Impasto` / `Glyph & ASCII`),
//! 3DGS Splat & SH base controls, strictly mode-gated stylization sections, and Palette & Color Ramps.

use crate::i18n::{dither_mode_label, edge_supersample_label, footprint_shape_label, glyph_charset_label, glyph_color_label, painterly_medium_label, painterly_relief_light_label, pipeline_mode_label, t, tf};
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
            egui::CollapsingHeader::new(t("style.pipeline_mode_1_click_presets") /* Pipeline Mode & 1-Click Presets */)
                .id_salt("Pipeline Mode & 1-Click Presets")
                .default_open(true)
                .show(ui, |ui| {
                    let mut pm_changed = false;
                    egui::ComboBox::from_label(t("style.pipeline_mode") /* Pipeline Mode */)
                        .selected_text(pipeline_mode_label(s.pipeline_mode))
                        .show_ui(ui, |ui| {
                            for m in StylizationPipelineMode::ALL {
                                pm_changed |= ui
                                    .selectable_value(
                                        &mut s.pipeline_mode,
                                        m,
                                        pipeline_mode_label(m),
                                    )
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
                            (t("style.none_pbr") /* None (PBR) */, "none_pbr"),
                            (t("style.pixel_art") /* Pixel Art */, "stylized_pbr_pixel"),
                            (t("style.oil_painting") /* Oil Painting */, "painterly_oil"),
                            (t("style.thick_impasto") /* Thick Impasto */, "painterly_impasto"),
                            (t("style.watercolor") /* Watercolor */, "painterly_watercolor"),
                            (t("style.anime_cel") /* Anime Cel */, "painterly_anime_cel"),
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
            egui::CollapsingHeader::new(t("style.n_3dgs_splat_sh") /* 3DGS Splat & SH */)
                .id_salt("3DGS Splat & SH")
                .default_open(true)
                .show(ui, |ui| {
                    if ui
                        .add(
                            egui::Slider::new(&mut s.splat_scale, 0.4..=2.5)
                                .text(t("style.splat_scale") /* Splat Scale */),
                        )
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
                        .add(
                            egui::Slider::new(&mut sh_deg, 0..=3)
                                .text(t("style.sh_max_degree") /* SH Max Degree */),
                        )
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
                                    .text(t("style.sh_view_strength") /* SH View Strength */),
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
                        .map(footprint_shape_label)
                        .unwrap_or_else(|| t("style.per_splat_baked") /* Per-Splat (Baked) */);
                    let mut fp_changed = false;
                    egui::ComboBox::from_label(t("style.footprint") /* Footprint */)
                        .selected_text(fp_label)
                        .show_ui(ui, |ui| {
                            fp_changed |= ui
                                .selectable_value(
                                    &mut s.footprint_override,
                                    None,
                                    t("style.per_splat_baked") /* Per-Splat (Baked) */,
                                )
                                .changed();
                            for fp in FootprintShape::ALL {
                                fp_changed |= ui
                                    .selectable_value(
                                        &mut s.footprint_override,
                                        Some(fp),
                                        footprint_shape_label(fp),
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
                                    .text(t("style.footprint_softness") /* Footprint Softness */),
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
                egui::CollapsingHeader::new(t("style.pixel_art") /* Pixel Art */)
                    .id_salt("Pixel Art")
                    .default_open(true)
                    .show(ui, |ui| {
                        if ui
                            .add(
                                egui::Slider::new(&mut s.pixel_scale, 1..=8)
                                    .text(t("style.pixel_scale") /* Pixel Scale */),
                            )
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
                            .checkbox(
                                &mut s.bayer_alpha_dither,
                                t("style.bayer_alpha_dither") /* Bayer Alpha Dither */,
                            )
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
                        egui::ComboBox::from_label(t("style.edge_supersample") /* Edge Supersample */)
                            .selected_text(edge_supersample_label(s.edge_supersample))
                            .show_ui(ui, |ui| {
                                for mode in EdgeSupersampleMode::ALL {
                                    es_changed |= ui
                                        .selectable_value(
                                            &mut s.edge_supersample,
                                            mode,
                                            edge_supersample_label(mode),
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
                        egui::ComboBox::from_label(t("style.dither") /* Dither */)
                            .selected_text(dither_mode_label(s.dither_mode))
                            .show_ui(ui, |ui| {
                                for dm in DitherMode::ALL {
                                    dm_changed |= ui
                                        .selectable_value(
                                            &mut s.dither_mode,
                                            dm,
                                            dither_mode_label(dm),
                                        )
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
                                        .text(t("style.dither_str") /* Dither Str */),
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

                        if ui
                            .checkbox(&mut s.outline_enabled, t("style.n_1px_outlines") /* 1px Outlines */)
                            .changed()
                        {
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
                                    ui.label(t("style.outline_color") /* Outline Color: */);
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
                                            .text(t("style.depth_thresh") /* Depth Thresh */),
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
                                        .text(t("style.normal_thresh_1_off") /* Normal Thresh (-1=Off) */),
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
                egui::CollapsingHeader::new(t("style.glyph_ascii_3dgs") /* Glyph / ASCII (3DGS) */)
                    .id_salt("Glyph / ASCII (3DGS)")
                    .default_open(true)
                    .show(ui, |ui| {
                        let mut g = s.glyph_ascii.clone();
                        let mut changed = false;
                        let mut cell = g.cell_size_px as i32;
                        if ui
                            .add(
                                egui::Slider::new(&mut cell, 4..=24)
                                    .text(t("style.cell_size_px") /* Cell Size (px) */),
                            )
                            .changed()
                        {
                            g.cell_size_px = cell.max(4) as u32;
                            changed = true;
                        }
                        egui::ComboBox::from_label(t("style.charset_mode") /* Charset Mode */)
                            .selected_text(glyph_charset_label(g.charset_mode))
                            .show_ui(ui, |ui| {
                                for c in GlyphCharsetMode::ALL {
                                    changed |= ui
                                        .selectable_value(
                                            &mut g.charset_mode,
                                            c,
                                            glyph_charset_label(c),
                                        )
                                        .changed();
                                }
                            });
                        if g.charset_mode == GlyphCharsetMode::CustomAtlas {
                            ui.indent("glyph_custom_atlas_opts", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(t("style.atlas_slot") /* Atlas Slot: */);
                                    changed |=
                                        ui.text_edit_singleline(&mut g.custom_atlas_slot).changed();
                                });
                                let mut cols = g.atlas_cols as i32;
                                if ui
                                    .add(
                                        egui::Slider::new(&mut cols, 1..=64)
                                            .text(t("style.atlas_cols") /* Atlas Cols */),
                                    )
                                    .changed()
                                {
                                    g.atlas_cols = cols.clamp(1, 64) as u32;
                                    changed = true;
                                }
                                let mut rows = g.atlas_rows as i32;
                                if ui
                                    .add(
                                        egui::Slider::new(&mut rows, 1..=64)
                                            .text(t("style.atlas_rows") /* Atlas Rows */),
                                    )
                                    .changed()
                                {
                                    g.atlas_rows = rows.clamp(1, 64) as u32;
                                    changed = true;
                                }
                            });
                        }
                        egui::ComboBox::from_label(t("style.color_mode") /* Color Mode */)
                            .selected_text(glyph_color_label(g.color_mode))
                            .show_ui(ui, |ui| {
                                for c in GlyphColorMode::ALL {
                                    changed |= ui
                                        .selectable_value(
                                            &mut g.color_mode,
                                            c,
                                            glyph_color_label(c),
                                        )
                                        .changed();
                                }
                            });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut g.fg_boost, 0.2..=4.0)
                                    .text(t("style.fg_luminance_boost") /* FG Luminance Boost */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut g.bg_mix, 0.0..=1.0)
                                    .text(t("style.bg_fill_mix") /* BG Fill Mix */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut g.depth_edge_weight, 0.0..=2.0)
                                    .text(t("style.depth_edge_weight") /* Depth Edge Weight */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut g.jitter_stability, 0.0..=1.0)
                                    .text(t("style.temporal_stability") /* Temporal Stability */),
                            )
                            .changed();
                        ui.horizontal(|ui| {
                            if g.color_mode != GlyphColorMode::QuantizedSplatColor {
                                ui.label(t("style.fg_tint") /* FG Tint: */);
                                changed |= ui.color_edit_button_rgb(&mut g.fg_tint).changed();
                            }
                            ui.label(t("style.bg") /* BG: */);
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
                egui::CollapsingHeader::new(t("style.painterly_impasto_3dgs_brushstrokes") /* Painterly Impasto (3DGS Brushstrokes) */)
                    .id_salt("Painterly Impasto (3DGS Brushstrokes)")
                    .default_open(true)
                    .show(ui, |ui| {
                        let mut p = s.painterly.clone();
                        let mut changed = false;

                        egui::ComboBox::from_label(t("style.painting_medium") /* Painting Medium */)
                            .selected_text(painterly_medium_label(p.medium))
                            .show_ui(ui, |ui| {
                                for m in PainterlyMedium::ALL {
                                    changed |= ui
                                        .selectable_value(
                                            &mut p.medium,
                                            m,
                                            painterly_medium_label(m),
                                        )
                                        .changed();
                                }
                            });
                        ui.separator();

                        ui.strong(t("style.brush_geometry") /* Brush Geometry */);
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_size, 0.5..=3.0)
                                    .text(t("style.brush_size") /* Brush Size */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_length, 0.5..=2.5)
                                    .text(t("style.length") /* Length */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_thinness, 0.5..=2.5)
                                    .text(t("style.thinness") /* Thinness */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_roundness, 0.0..=1.0)
                                    .text(t("style.roundness") /* Roundness */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_bend, 0.0..=0.8)
                                    .text(t("style.curve_bend") /* Curve Bend */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.brush_softness, 0.02..=0.45)
                                    .text(t("style.softness") /* Softness */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.edge_overhang_px, 0.0..=10.0)
                                    .text(t("style.silhouette_overhang_px") /* Silhouette Overhang (px) */),
                            )
                            .changed();

                        ui.separator();
                        ui.strong(t("style.bristles_pigment") /* Bristles & Pigment */);
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.bristle_density, 4.0..=64.0)
                                    .text(t("style.bristle_density") /* Bristle Density */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.grain_strength, 0.0..=2.0)
                                    .text(t("style.grain_strength") /* Grain Strength */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.streak_length, 0.2..=4.0)
                                    .text(t("style.streak_length") /* Streak Length */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.edge_paint_load, 0.0..=1.0)
                                    .text(t("style.edge_paint_load") /* Edge Paint Load */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.paint_opacity, 0.15..=1.0)
                                    .text(t("style.paint_opacity") /* Paint Opacity */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.hue_variation, 0.0..=0.15)
                                    .text(t("style.hue_variation") /* Hue Variation */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.value_variation, 0.0..=0.25)
                                    .text(t("style.value_temp_shift") /* Value / Temp Shift */),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.saturation_boost, 0.6..=1.8)
                                    .text(t("style.saturation") /* Saturation */),
                            )
                            .changed();

                        ui.separator();
                        ui.strong(t("style.orientation_flow_adaptive_sizing") /* Orientation Flow & Adaptive Sizing */);
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.flow_align_strength, 0.0..=1.0)
                                    .text(t("style.tensor_flow_align") /* Tensor Flow Align */),
                            )
                            .changed();
                        changed |= ui
                            .checkbox(
                                &mut p.depth_adaptive_enabled,
                                t("style.depth_detail_adaptive_brush") /* Depth & Detail Adaptive Brush */,
                            )
                            .changed();
                        if p.depth_adaptive_enabled {
                            ui.indent("painterly_adaptive_opts", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.depth_influence, 0.0..=1.0)
                                            .text(t("style.depth_influence") /* Depth Influence */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.detail_influence, 0.0..=1.0)
                                            .text(t("style.detail_influence") /* Detail Influence */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.min_size_mult, 0.3..=1.0)
                                            .text(t("style.min_size_mult") /* Min Size Mult */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.max_size_mult, 1.0..=2.8)
                                            .text(t("style.max_size_mult") /* Max Size Mult */),
                                    )
                                    .changed();
                            });
                        }

                        ui.separator();
                        if p.medium == PainterlyMedium::AnimeCel {
                            ui.strong(t("style.anime_cel_g_pen_shading") /* Anime Cel & G-Pen Shading */);
                            let mut cel_steps = p.anime_cel_steps as i32;
                            if ui
                                .add(
                                    egui::Slider::new(&mut cel_steps, 2..=5)
                                        .text(t("style.cel_shading_steps") /* Cel Shading Steps */),
                                )
                                .changed()
                            {
                                p.anime_cel_steps = cel_steps.clamp(2, 5) as u32;
                                changed = true;
                            }
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.anime_cel_softness, 0.02..=0.50)
                                        .text(t("style.cel_edge_softness") /* Cel Edge Softness */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.anime_rim_strength, 0.0..=1.5)
                                        .text(t("style.anime_rim_light") /* Anime Rim Light */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.anime_shadow_hatch, 0.0..=1.0)
                                        .text(t("style.shadow_pen_hatching") /* Shadow Pen Hatching */),
                                )
                                .changed();
                            ui.horizontal(|ui| {
                                ui.label(t("style.shadow_tint") /* Shadow Tint */);
                                changed |= ui
                                    .color_edit_button_rgb(&mut p.anime_shadow_tint_srgb)
                                    .changed();
                            });
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.paper_strength, 0.0..=1.0)
                                        .text(t("style.paper_grain") /* Paper Grain */),
                                )
                                .changed();
                            if p.paper_strength > 1e-4 || p.frame_enabled {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.paper_scale, 0.25..=4.0)
                                            .text(t("style.paper_scale") /* Paper Scale */),
                                    )
                                    .changed();
                            }
                        } else if p.medium == PainterlyMedium::Watercolor {
                            ui.strong(t("style.watercolor_physics_paper") /* Watercolor Physics & Paper */);
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.watercolor_edge_darkening, 0.0..=1.0)
                                        .text(t("style.edge_pigment_pooling") /* Edge Pigment Pooling */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.watercolor_granulation, 0.0..=1.0)
                                        .text(t("style.paper_granulation") /* Paper Granulation */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.watercolor_paper_reserve, 0.0..=1.0)
                                        .text(t("style.highlight_paper_reserve") /* Highlight Paper Reserve */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.paper_strength, 0.0..=1.0)
                                        .text(t("style.cold_press_paper_tooth") /* Cold-Press Paper Tooth */),
                                )
                                .changed();
                            if p.paper_strength > 1e-4 || p.frame_enabled {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.paper_scale, 0.25..=4.0)
                                            .text(t("style.paper_scale") /* Paper Scale */),
                                    )
                                    .changed();
                            }
                        } else {
                            ui.strong(t("style.impasto_relief_canvas") /* Impasto Relief & Canvas */);
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.relief_strength, 0.0..=1.5)
                                        .text(t("style.impasto_relief") /* Impasto Relief */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.impasto_specular, 0.0..=0.8)
                                        .text(t("style.ridge_specular") /* Ridge Specular */),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.paper_strength, 0.0..=1.0)
                                        .text(t("style.canvas_paper_texture") /* Canvas / Paper Texture */),
                                )
                                .changed();
                            if p.paper_strength > 1e-4 || p.frame_enabled {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.paper_scale, 0.25..=4.0)
                                            .text(t("style.canvas_scale") /* Canvas Scale */),
                                    )
                                    .changed();
                            }
                            if p.relief_strength > 1e-4
                                || p.paper_strength > 1e-4
                                || p.impasto_specular > 1e-4
                            {
                                egui::ComboBox::from_label(t("style.relief_light_source") /* Relief Light Source */)
                                    .selected_text(painterly_relief_light_label(
                                        p.relief_light_mode,
                                    ))
                                    .show_ui(ui, |ui| {
                                        for mode in PainterlyReliefLightMode::ALL {
                                            changed |= ui
                                                .selectable_value(
                                                    &mut p.relief_light_mode,
                                                    mode,
                                                    painterly_relief_light_label(mode),
                                                )
                                                .changed();
                                        }
                                    });
                                if p.relief_light_mode == PainterlyReliefLightMode::Point2D {
                                    ui.horizontal(|ui| {
                                        ui.label(t("style.point_uv") /* Point UV: */);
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
                                            .text(t("style.light_offset_x") /* Light Offset X */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.light_offset_xy[1], -2.0..=2.0)
                                            .text(t("style.light_offset_y") /* Light Offset Y */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.light_height, 0.1..=2.5)
                                            .text(t("style.light_height") /* Light Height */),
                                    )
                                    .changed();
                            }
                        }

                        ui.separator();
                        ui.strong(t("style.handmade_ink_outlines_frame") /* Handmade Ink Outlines & Frame */);
                        changed |= ui
                            .checkbox(
                                &mut p.ink_outline_enabled,
                                t("style.handmade_ink_outlines") /* Handmade Ink Outlines */,
                            )
                            .changed();
                        if p.ink_outline_enabled {
                            ui.indent("painterly_ink_opts", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(t("style.ink_color") /* Ink Color */);
                                    changed |= ui
                                        .color_edit_button_rgb(&mut p.ink_outline_color_srgb)
                                        .changed();
                                    changed |= ui
                                        .checkbox(
                                            &mut p.ink_over_paint,
                                            t("style.over_paint") /* Over Paint */,
                                        )
                                        .changed();
                                });
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.ink_outline_opacity, 0.0..=1.0)
                                            .text(t("style.ink_opacity") /* Ink Opacity */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.ink_outline_thickness, 0.15..=3.0)
                                            .text(t("style.ink_thickness") /* Ink Thickness */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.ink_outline_handmade, 0.0..=1.0)
                                            .text(t("style.handmade_wobble") /* Handmade Wobble */),
                                    )
                                    .changed();
                            });
                        }
                        changed |= ui
                            .checkbox(
                                &mut p.frame_enabled,
                                t("style.deckled_gallery_frame") /* Deckled Gallery Frame */,
                            )
                            .changed();
                        if p.frame_enabled {
                            ui.indent("painterly_frame_opts", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(t("style.paper_color") /* Paper Color */);
                                    changed |= ui
                                        .color_edit_button_rgb(&mut p.frame_color_srgb)
                                        .changed();
                                });
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.frame_margin_px, 0.0..=200.0)
                                            .text(t("style.margin_px") /* Margin (px) */),
                                    )
                                    .changed();
                            });
                        }

                        ui.separator();
                        ui.label(
                            egui::RichText::new(t("style.painterly_2_0_history_mixbox") /* Painterly 2.0 (History / Mixbox / Zones) */)
                            .strong(),
                        );
                        changed |= ui
                            .checkbox(
                                &mut p.history_enabled,
                                t("style.temporal_stroke_history") /* Temporal Stroke History */,
                            )
                            .changed();
                        if p.history_enabled {
                            ui.indent("painterly_history_opts", |ui| {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.history_retention, 0.0..=0.98)
                                            .text(t("style.history_retention") /* History Retention */),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut p.motion_repaint_threshold,
                                            0.005..=0.5,
                                        )
                                        .text(t("style.motion_repaint_threshold") /* Motion Repaint Threshold */),
                                    )
                                    .changed();
                                changed |= ui
                                    .checkbox(
                                        &mut p.camera_reproject,
                                        t("style.camera_reproject") /* Camera Reproject */,
                                    )
                                    .changed();
                            });
                        }
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.mixbox_blend, 0.0..=1.0)
                                    .text(t("style.mixbox_pigment_blend") /* Mixbox Pigment Blend */),
                            )
                            .changed();

                        for (zi, zone) in p.brush_zones.iter_mut().enumerate() {
                            ui.push_id(zi, |ui| {
                                let header = if zone.enabled {
                                    tf("style.brush_zone_zi_active", &[("zi", &zi)]) /* Brush Zone {zi} (Active) */
                                } else {
                                    tf("style.brush_zone_zi", &[("zi", &zi)]) /* Brush Zone {zi} */
                                };
                                egui::CollapsingHeader::new(header)
                                    .id_salt("brush_zone")
                                    .show(ui, |ui| {
                                        changed |= ui
                                            .checkbox(&mut zone.enabled, t("common.enabled") /* Enabled */)
                                            .changed();
                                        if zone.enabled {
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut zone.hue_range[0],
                                                        0.0..=1.0,
                                                    )
                                                    .text(t("style.hue_min") /* Hue Min */),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut zone.hue_range[1],
                                                        0.0..=1.0,
                                                    )
                                                    .text(t("style.hue_max") /* Hue Max */),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(&mut zone.sat_min, 0.0..=1.0)
                                                        .text(t("style.sat_min") /* Sat Min */),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(&mut zone.val_min, 0.0..=1.0)
                                                        .text(t("style.val_min") /* Val Min */),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut zone.brush_size_mult,
                                                        0.2..=2.5,
                                                    )
                                                    .text(t("style.size_mult") /* Size Mult */),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut zone.bristle_density_mult,
                                                        0.2..=2.5,
                                                    )
                                                    .text(t("style.bristle_mult") /* Bristle Mult */),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut zone.grain_mult,
                                                        0.0..=2.5,
                                                    )
                                                    .text(t("style.grain_mult") /* Grain Mult */),
                                                )
                                                .changed();
                                            changed |= ui
                                                .add(
                                                    egui::Slider::new(
                                                        &mut zone.paint_opacity_mult,
                                                        0.1..=2.0,
                                                    )
                                                    .text(t("style.opacity_mult") /* Opacity Mult */),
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
                egui::CollapsingHeader::new(t("style.palette_color_ramps") /* Palette & Color Ramps */)
                    .id_salt("Palette & Color Ramps")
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
                        egui::ComboBox::from_label(t("style.palette") /* Palette */)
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
                                .checkbox(
                                    &mut s.use_color_ramps,
                                    t("style.ink_studio_4_step_ramps") /* Ink Studio 4-Step Ramps */,
                                )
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
                                egui::CollapsingHeader::new(tf("style.palette_swatches_swatches_count", &[("swatches_count", &swatches.len())]) /* Palette Swatches ({swatches_count}) */)
                                .id_salt("Palette Swatches")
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
                                                .on_hover_text(tf("style.swatch_idx_r_g_b", &[("idx", &idx), ("r", &format!("{:02X}", rgb[0])), ("g", &format!("{:02X}", rgb[1])), ("b", &format!("{:02X}", rgb[2]))]) /* Swatch #{idx} (#{r}{g}{b}) */);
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
