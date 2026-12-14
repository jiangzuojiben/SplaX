//! Dedicated UE5-style `Graphics Settings` panel (`EditorTab::GraphicsSettings`).
//!
//! Centralizes the Dynamic Relightable PBR Splat rendering switches & platform presets:
//! - Target Profile & 1-Click Presets (Desktop Realistic PBR / Stylized Pixel / Painterly / WebGPU & Mobile)
//! - P2 Ray-Traced Glossy Reflections (Cluster-BVH 1-spp + Max Roughness) & MegaLights ReSTIR DI Reuse
//! - P1 2DGS Visibility Buffer, StochasticSplats Alpha Testing & P2 32B Compact Static Splats
//! - P0 PBR Shading Normals, Kaplanyan Specular AA, GI Tier, Shadows/AO & Upscaler (TAA / FSR)

use crate::theme;
use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_core::platform::RenderQualityTier;
use engine_core::render_settings::{
    GiTier, NormalFilterMode, SortMode, SplatRasterMode, StylizationPipelineMode, UpscalerMode,
};
use engine_runtime::host::EngineHost;

type CommandVec = Vec<(EngineCommand, Option<String>)>;

fn emit_lighting_patch(
    commands: &mut CommandVec,
    lighting: engine_core::render_settings::LightingSettings,
    coalesce: Option<&str>,
) {
    commands.push((
        EngineCommand::SetRenderSettings {
            patch: RenderSettingsPatch {
                lighting: Some(lighting),
                ..Default::default()
            },
        },
        coalesce.map(str::to_string),
    ));
}

pub fn draw_graphics_settings_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    commands: &mut CommandVec,
) {
    let mut s = host.state.settings.clone();
    let pm = &host.platform_metrics;
    let tier_label = match pm.quality_tier {
        RenderQualityTier::High => "Desktop (High)",
        RenderQualityTier::Medium => "WebGPU (Medium)",
        RenderQualityTier::Mobile => "Mobile",
    };

    egui::ScrollArea::vertical()
        .id_salt("graphics_settings_scroll")
        .show(ui, |ui| {
            // ── 1. Target Profile & 1-Click Presets ──
            egui::CollapsingHeader::new("Target Profile & 1-Click Presets")
                .default_open(true)
                .show(ui, |ui| {
                    egui::Frame::group(ui.style())
                        .fill(theme::BG_CARD)
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Active Platform:")
                                        .size(11.5)
                                        .color(theme::TEXT_SECONDARY),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}  |  {}",
                                        pm.platform.as_str().to_uppercase(),
                                        tier_label
                                    ))
                                    .strong()
                                    .size(11.5)
                                    .color(theme::ACCENT_BLUE),
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Pipeline:")
                                        .size(11.5)
                                        .color(theme::TEXT_SECONDARY),
                                );
                                ui.label(
                                    egui::RichText::new(s.pipeline_mode.label())
                                        .size(11.5)
                                        .color(theme::TEXT_PRIMARY),
                                );
                            });
                        });

                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("Quick Graphics Profiles")
                            .size(11.0)
                            .color(theme::TEXT_SECONDARY),
                    );
                    ui.horizontal_wrapped(|ui| {
                        let is_desktop_pbr = s.pipeline_mode == StylizationPipelineMode::None
                            && s.lighting.rt_glossy_reflections;
                        if ui
                            .selectable_label(is_desktop_pbr, "Desktop Realistic (PBR + RT)")
                            .on_hover_text(
                                "Raw HDR PBR (`None`), RT Glossy Reflections ON (max_roughness = 0.38), ReSTIR DI ON, 32B Compact Static OFF.",
                            )
                            .clicked()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        style_preset: Some("desktop_realistic".into()),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        let is_pixel =
                            s.pipeline_mode == StylizationPipelineMode::StylizedHdrToPixel;
                        if ui
                            .selectable_label(is_pixel, "Stylized Pixel (Free SSR+VCT)")
                            .on_hover_text(
                                "Stylized PBR Pixel Art preset: keeps RT Glossy OFF (uses free Hi-Z SSR + VCT + HDRI PMREM).",
                            )
                            .clicked()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        style_preset: Some("stylized_pbr_pixel".into()),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        let is_painterly =
                            s.pipeline_mode == StylizationPipelineMode::PainterlyImpasto;
                        if ui
                            .selectable_label(is_painterly, "Painterly Oil (Free SSR+VCT)")
                            .on_hover_text(
                                "Painterly 3.0 preset: keeps RT Glossy OFF (uses free Hi-Z SSR + VCT + HDRI PMREM).",
                            )
                            .clicked()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        style_preset: Some("painterly_oil".into()),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        let is_web_mobile = !s.lighting.rt_glossy_reflections
                            && s.lighting.restir_di_enabled
                            && !s.use_compact_32b_static;
                        if ui
                            .selectable_label(is_web_mobile, "WebGPU / Mobile Balanced")
                            .on_hover_text(
                                "Keeps current pipeline mode, disables RT Glossy Reflections (free Hi-Z SSR + VCT + HDRI PMREM), keeps ReSTIR DI ON and 32B Compact Static OFF.",
                            )
                            .clicked()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        style_preset: Some("web_mobile".into()),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                    });
                });

            ui.separator();

            // ── 2. Ray-Traced Reflections & Multi-Light Lighting (P2) ──
            egui::CollapsingHeader::new("RT Glossy Reflections & ReSTIR DI (P2)")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(
                                &mut s.lighting.rt_glossy_reflections,
                                "RT Glossy Reflections (Cluster-BVH 1-spp)",
                            )
                            .on_hover_text(
                                "Desktop Realistic preset defaults ON. Traces off-screen & occluded glossy reflections on the shared Shadow Cluster-BVH with virtual-reflection-point temporal + 2-pass A-Trous denoising. Stylized/WebGPU/Mobile presets keep this OFF to use free Hi-Z SSR + VCT + HDRI PMREM.",
                            )
                            .changed()
                        {
                            emit_lighting_patch(commands, s.lighting.clone(), None);
                        }
                        let (badge, col) = if s.lighting.rt_glossy_reflections {
                            ("4-Tier Active", theme::PLAY_GREEN)
                        } else {
                            ("SSR + VCT + PMREM", theme::TEXT_MUTED)
                        };
                        ui.label(egui::RichText::new(badge).size(10.5).color(col));
                    });

                    ui.indent("rt_glossy_opts", |ui| {
                        ui.add_enabled_ui(s.lighting.rt_glossy_reflections, |ui| {
                            if ui
                                .add(
                                    egui::Slider::new(
                                        &mut s.lighting.rt_glossy_max_roughness,
                                        0.05..=0.75,
                                    )
                                    .fixed_decimals(2)
                                    .text("Max Roughness"),
                                )
                                .on_hover_text(
                                    "Recommended Desktop Realistic range: 0.35 ~ 0.42 (balances metallic, water & polished floor reflections with frame rate).",
                                )
                                .changed()
                            {
                                emit_lighting_patch(
                                    commands,
                                    s.lighting.clone(),
                                    Some("gfx:rt_glossy_max_rough"),
                                );
                            }
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Recommended:")
                                        .size(10.5)
                                        .color(theme::TEXT_MUTED),
                                );
                                for (lbl, val) in [
                                    ("0.35 (Fast)", 0.35f32),
                                    ("0.38 (Balanced)", 0.38f32),
                                    ("0.42 (Rich)", 0.42f32),
                                ] {
                                    let active = (s.lighting.rt_glossy_max_roughness - val).abs()
                                        < 0.005;
                                    if ui.selectable_label(active, lbl).clicked() {
                                        s.lighting.rt_glossy_max_roughness = val;
                                        emit_lighting_patch(commands, s.lighting.clone(), None);
                                    }
                                }
                            });
                        });
                    });

                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(
                                &mut s.lighting.restir_di_enabled,
                                "MegaLights ReSTIR DI Reuse",
                            )
                            .on_hover_text(
                                "Default ON. Temporal (M <= 20) + 1-Pass Spatial Unbiased MIS reservoir reuse for multi-light pixels; zero overhead on single-light / low-light pixels.",
                            )
                            .changed()
                        {
                            emit_lighting_patch(commands, s.lighting.clone(), None);
                        }
                        if s.lighting.restir_di_enabled {
                            ui.label(
                                egui::RichText::new("Zero-cost single light")
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                        }
                    });
                });

            ui.separator();

            // ── 3. Splat Rasterization & Geometry Pipeline (P1 / P2) ──
            egui::CollapsingHeader::new("Splat Rasterization & Geometry (P1 / P2)")
                .default_open(true)
                .show(ui, |ui| {
                    let mut rm_changed = false;
                    egui::ComboBox::from_label("Raster Mode")
                        .selected_text(s.raster_mode.label())
                        .show_ui(ui, |ui| {
                            for mode in SplatRasterMode::ALL {
                                rm_changed |= ui
                                    .selectable_value(&mut s.raster_mode, mode, mode.label())
                                    .changed();
                            }
                        });
                    if rm_changed {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    raster_mode: Some(s.raster_mode),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }

                    if ui
                        .checkbox(
                            &mut s.stochastic_alpha,
                            "Stochastic Alpha (Blue-Noise OIT)",
                        )
                        .on_hover_text(
                            "Order-independent spatiotemporal R2 blue-noise alpha testing for translucent splats (opacity < 0.985). Works best with TAA or FSR 2.",
                        )
                        .changed()
                    {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    stochastic_alpha: Some(s.stochastic_alpha),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }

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

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(
                                &mut s.use_compact_32b_static,
                                "32B Compact Static Splats",
                            )
                            .on_hover_text(
                                "Default OFF (Experimental). Uses 32-byte half-precision static splat projection (-50% static VRAM) when a compact buffer is uploaded. Reserved for future mobile / million-splat static auto-upload + cluster-cull integration.",
                            )
                            .changed()
                        {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        use_compact_32b_static: Some(s.use_compact_32b_static),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                        ui.label(
                            egui::RichText::new("Experimental")
                                .size(10.5)
                                .color(theme::PAUSE_AMBER),
                        );
                    });
                });

            ui.separator();

            // ── 4. PBR Shading, GI & Anti-Aliasing (P0) ──
            egui::CollapsingHeader::new("PBR Shading, GI & Anti-Aliasing")
                .default_open(true)
                .show(ui, |ui| {
                    if ui
                        .checkbox(
                            &mut s.lighting.split_shading_normal,
                            "Split Geometric / Shading Normals",
                        )
                        .on_hover_text(
                            "Feeds crisp GStex/normal-map shading normals to GGX specular while keeping smooth geometric normals for shadows, AO & GI.",
                        )
                        .changed()
                    {
                        emit_lighting_patch(commands, s.lighting.clone(), None);
                    }

                    if ui
                        .add(
                            egui::Slider::new(&mut s.lighting.specular_aa_strength, 0.0..=1.0)
                                .fixed_decimals(2)
                                .text("Specular AA (Kaplanyan)"),
                        )
                        .on_hover_text(
                            "Screen-space normal-derivative roughness variance filter to eliminate grazing specular aliasing & fireflies.",
                        )
                        .changed()
                    {
                        emit_lighting_patch(
                            commands,
                            s.lighting.clone(),
                            Some("gfx:specular_aa"),
                        );
                    }

                    let mut gi_changed = false;
                    egui::ComboBox::from_label("GI Tier")
                        .selected_text(s.lighting.gi_tier.label())
                        .show_ui(ui, |ui| {
                            for tier in GiTier::ALL {
                                gi_changed |= ui
                                    .selectable_value(&mut s.lighting.gi_tier, tier, tier.label())
                                    .changed();
                            }
                        });
                    if gi_changed {
                        emit_lighting_patch(commands, s.lighting.clone(), None);
                    }

                    ui.horizontal(|ui| {
                        let mut l_changed = false;
                        l_changed |= ui
                            .checkbox(&mut s.lighting.shadows_enabled, "RT Shadows")
                            .changed();
                        l_changed |= ui
                            .checkbox(&mut s.lighting.ao_enabled, "Hybrid AO")
                            .changed();
                        if l_changed {
                            emit_lighting_patch(commands, s.lighting.clone(), None);
                        }
                    });

                    if ui
                        .add(
                            egui::Slider::new(&mut s.lighting.ssr_intensity, 0.0..=2.0)
                                .fixed_decimals(2)
                                .text("Hi-Z SSR Intensity"),
                        )
                        .changed()
                    {
                        emit_lighting_patch(commands, s.lighting.clone(), Some("gfx:ssr_int"));
                    }

                    let mut up_changed = false;
                    egui::ComboBox::from_label("Upscaler / AA")
                        .selected_text(s.post.upscaler_mode.label())
                        .show_ui(ui, |ui| {
                            for mode in UpscalerMode::ALL {
                                up_changed |= ui
                                    .selectable_value(
                                        &mut s.post.upscaler_mode,
                                        mode,
                                        mode.label(),
                                    )
                                    .changed();
                            }
                        });
                    if up_changed {
                        commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    post: Some(s.post.clone()),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }
                });
        });
}

#[cfg(test)]
mod tests {
    use engine_command::command::RenderSettingsPatch;
    use engine_core::render_settings::{RenderSettings, SplatRasterMode, StylizationPipelineMode};

    #[test]
    fn graphics_settings_patches_and_presets_roundtrip() {
        let mut s = RenderSettings::default();
        assert!(!s.lighting.rt_glossy_reflections);
        assert!(s.lighting.restir_di_enabled);
        assert!(!s.use_compact_32b_static);

        // Desktop Realistic preset enables RT Glossy within 0.35..=0.42
        let p_desk = RenderSettingsPatch {
            style_preset: Some("desktop_realistic".into()),
            raster_mode: Some(SplatRasterMode::VisBuffer2dgs),
            stochastic_alpha: Some(true),
            ..Default::default()
        };
        p_desk.apply_to(&mut s);
        assert_eq!(s.pipeline_mode, StylizationPipelineMode::None);
        assert_eq!(s.raster_mode, SplatRasterMode::VisBuffer2dgs);
        assert!(s.stochastic_alpha);
        assert!(s.lighting.rt_glossy_reflections);
        assert!((0.35..=0.42).contains(&s.lighting.rt_glossy_max_roughness));
        assert!(s.lighting.restir_di_enabled);
        assert!(!s.use_compact_32b_static);

        // WebGPU / Mobile preset disables RT Glossy and keeps 32B compact static off
        let p_web = RenderSettingsPatch {
            style_preset: Some("web_mobile".into()),
            ..Default::default()
        };
        p_web.apply_to(&mut s);
        assert!(!s.lighting.rt_glossy_reflections);
        assert!(s.lighting.restir_di_enabled);
        assert!(!s.use_compact_32b_static);

        // Stylized Pixel preset keeps RT Glossy off
        let p_pix = RenderSettingsPatch {
            style_preset: Some("stylized_pbr_pixel".into()),
            ..Default::default()
        };
        p_pix.apply_to(&mut s);
        assert_eq!(s.pipeline_mode, StylizationPipelineMode::StylizedHdrToPixel);
        assert!(!s.lighting.rt_glossy_reflections);
        assert!(!s.use_compact_32b_static);

        // Explicit experimental compact 32B patch toggle works cleanly
        let p_c32 = RenderSettingsPatch {
            use_compact_32b_static: Some(true),
            ..Default::default()
        };
        p_c32.apply_to(&mut s);
        assert!(s.use_compact_32b_static);
    }
}
