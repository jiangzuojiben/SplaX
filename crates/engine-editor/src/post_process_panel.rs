//! UE5-inspired `Post Process` panel (`EditorTab::PostProcess`).
//!
//! Organizes Color Management (32^3 LUT & ACES Filmic), Exposure (EV100), FFT Convolution Bloom,
//! Depth of Field, Lens & Film effects, and Anti-Aliasing / Upscaling (TAA / FSR 1.0 / FSR 2).

use engine_command::command::{EngineCommand, RenderSettingsPatch};
use engine_core::render_settings::{
    BUILTIN_BLOOM_KERNELS, BloomFftSize, BloomSpace, ChromaticAberrationMode,
    DEFAULT_BLOOM_KERNEL_ASSET, DofMode, DofStage, ExposureMode, TonemapperKind, UpscalerMode,
    WorkingColorSpace,
};
use engine_runtime::host::EngineHost;
use std::path::Path;

type CommandVec = Vec<(EngineCommand, Option<String>)>;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PostFilterCategory {
    #[default]
    All,
    ColorAndFilm,
    Exposure,
    Bloom,
    DepthOfField,
    LensAndAa,
}

impl PostFilterCategory {
    pub const ALL: &'static [Self] = &[
        Self::All,
        Self::ColorAndFilm,
        Self::Exposure,
        Self::Bloom,
        Self::DepthOfField,
        Self::LensAndAa,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::ColorAndFilm => "Color & Film",
            Self::Exposure => "Exposure",
            Self::Bloom => "Bloom",
            Self::DepthOfField => "DoF",
            Self::LensAndAa => "Lens & AA",
        }
    }
}

#[derive(Default)]
pub struct PostProcessPanelState {
    pub search: String,
    pub filter: PostFilterCategory,
}

fn section_matches(query_lower: &str, keywords: &str) -> bool {
    query_lower.is_empty() || keywords.contains(query_lower)
}

pub fn draw_post_process_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    state: &mut PostProcessPanelState,
    commands: &mut CommandVec,
) {
    let s = host.state.settings.clone();

    // ── UE5-style Search Bar + Category Filter Pills ──
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .hint_text("Search color, exposure, bloom, DoF, AA...")
                .desired_width(ui.available_width() - 26.0),
        );
        if !state.search.is_empty() && ui.small_button("×").on_hover_text("Clear search").clicked()
        {
            state.search.clear();
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for &cat in PostFilterCategory::ALL {
            let active = state.filter == cat;
            if ui.selectable_label(active, cat.label()).clicked() {
                state.filter = cat;
            }
        }
    });
    ui.separator();

    let query = state.search.trim().to_ascii_lowercase();
    let show_cat = |cat: PostFilterCategory, keywords: &str| {
        (state.filter == PostFilterCategory::All || state.filter == cat)
            && section_matches(&query, keywords)
    };
    let force_open = !query.is_empty() || state.filter != PostFilterCategory::All;

    let mut post = s.post.clone();
    let mut post_changed = false;

    egui::ScrollArea::vertical()
        .id_salt("post_process_panel_scroll")
        .show(ui, |ui| {
            // ── 1. Color Management & Filmic (UE 5.9 32^3 LUT) ──
            if show_cat(
                PostFilterCategory::ColorAndFilm,
                "color management lut working space tonemapper aces filmic temp tint white balance slope toe shoulder",
            ) {
                egui::CollapsingHeader::new("Color Management (UE 5.9 32^3 LUT)")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        let mut c = s.color.clone();
                        let mut changed = false;
                        egui::ComboBox::from_label("Working Space")
                            .selected_text(c.working_space.label())
                            .show_ui(ui, |ui| {
                                for ws in WorkingColorSpace::ALL {
                                    changed |= ui
                                        .selectable_value(&mut c.working_space, ws, ws.label())
                                        .changed();
                                }
                            });
                        egui::ComboBox::from_label("Tonemapper")
                            .selected_text(c.tonemapper.label())
                            .show_ui(ui, |ui| {
                                for tm in TonemapperKind::ALL {
                                    changed |= ui
                                        .selectable_value(&mut c.tonemapper, tm, tm.label())
                                        .changed();
                                }
                            });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut c.white_temp_k, 2500.0..=11000.0)
                                    .text("Temp (K)"),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut c.white_tint, -1.0..=1.0).text("Tint"))
                            .changed();
                        if c.tonemapper == TonemapperKind::AcesFilmic {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut c.film.slope, 0.4..=1.4)
                                        .text("Film Slope"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut c.film.toe, 0.2..=0.9).text("Film Toe"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut c.film.shoulder, 0.1..=0.6)
                                        .text("Film Shoulder"),
                                )
                                .changed();
                        }
                        if changed {
                            commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        color: Some(c),
                                        ..Default::default()
                                    },
                                },
                                Some("post:color".into()),
                            ));
                        }
                    });
            }

            // ── 2. Exposure (EV100) ──
            if show_cat(
                PostFilterCategory::Exposure,
                "exposure ev100 metering compensation auto manual",
            ) {
                egui::CollapsingHeader::new("Exposure (EV100)")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        egui::ComboBox::from_label("Exposure Mode")
                            .selected_text(post.exposure_mode.label())
                            .show_ui(ui, |ui| {
                                for em in ExposureMode::ALL {
                                    post_changed |= ui
                                        .selectable_value(&mut post.exposure_mode, em, em.label())
                                        .changed();
                                }
                            });
                        post_changed |= ui
                            .add(
                                egui::Slider::new(&mut post.exposure_ev100, -4.0..=4.0)
                                    .text("EV100 Comp"),
                            )
                            .changed();
                    });
            }

            // ── 3. Bloom (FFT Convolution) ──
            if show_cat(
                PostFilterCategory::Bloom,
                "bloom fft convolution kernel asset exr hdr threshold soft knee intensity radius scatter dispersion pre-filter highlight boost",
            ) {
                egui::CollapsingHeader::new("Bloom (FFT Convolution)")
                    .default_open(true)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        post_changed |= ui
                            .checkbox(&mut post.bloom_enabled, "FFT Convolution Bloom")
                            .changed();
                        if post.bloom_enabled {
                            egui::ComboBox::from_label("FFT Resolution")
                                .selected_text(post.bloom_fft_size.label())
                                .show_ui(ui, |ui| {
                                    for sz in BloomFftSize::ALL {
                                        post_changed |= ui
                                            .selectable_value(
                                                &mut post.bloom_fft_size,
                                                sz,
                                                sz.label(),
                                            )
                                            .changed();
                                    }
                                });
                            egui::ComboBox::from_label("Bloom Space")
                                .selected_text(post.bloom_space.label())
                                .show_ui(ui, |ui| {
                                    for bs in BloomSpace::ALL {
                                        post_changed |= ui
                                            .selectable_value(&mut post.bloom_space, bs, bs.label())
                                            .changed();
                                    }
                                });
                            let cur_kernel_label = BUILTIN_BLOOM_KERNELS
                                .iter()
                                .find(|(_, uri)| *uri == post.bloom_kernel_asset.as_str())
                                .map(|(lbl, _)| (*lbl).to_string())
                                .unwrap_or_else(|| {
                                    Path::new(&post.bloom_kernel_asset)
                                        .file_name()
                                        .and_then(|n| n.to_str())
                                        .unwrap_or("Custom Kernel")
                                        .to_string()
                                });
                            egui::ComboBox::from_label("Kernel Asset")
                                .selected_text(&cur_kernel_label)
                                .show_ui(ui, |ui| {
                                    for &(lbl, uri) in BUILTIN_BLOOM_KERNELS {
                                        if ui
                                            .selectable_label(post.bloom_kernel_asset == uri, lbl)
                                            .clicked()
                                        {
                                            post.bloom_kernel_asset = uri.to_string();
                                            post_changed = true;
                                        }
                                    }
                                });
                            ui.horizontal(|ui| {
                                if ui.button("Browse Fab .exr/.hdr...").clicked() {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_title("Select Convolution Bloom Kernel Texture")
                                        .add_filter(
                                            "HDR / EXR Bloom Kernel",
                                            &["exr", "hdr", "png", "webp", "bmp", "jpg"],
                                        )
                                        .pick_file()
                                    {
                                        post.bloom_kernel_asset =
                                            path.to_string_lossy().replace('\\', "/");
                                        post_changed = true;
                                    }
                                }
                                if post.bloom_kernel_asset != DEFAULT_BLOOM_KERNEL_ASSET
                                    && ui.button("Reset").clicked()
                                {
                                    post.bloom_kernel_asset =
                                        DEFAULT_BLOOM_KERNEL_ASSET.to_string();
                                    post_changed = true;
                                }
                            });
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.bloom_threshold, 0.0..=4.0)
                                        .text("Threshold"),
                                )
                                .changed();
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.bloom_soft_knee, 0.05..=1.0)
                                        .text("Soft Knee"),
                                )
                                .changed();
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.bloom_intensity, 0.0..=1.5)
                                        .text("Intensity"),
                                )
                                .changed();
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.bloom_radius, 0.2..=3.0)
                                        .text("Kernel Scale"),
                                )
                                .changed();
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(
                                        &mut post.bloom_scatter_dispersion,
                                        0.35..=2.5,
                                    )
                                    .text("Scatter Dispersion"),
                                )
                                .changed();
                            ui.horizontal(|ui| {
                                ui.label("Center UV:");
                                post_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut post.bloom_convolution_center[0])
                                            .speed(0.002)
                                            .range(0.05..=0.95)
                                            .prefix("U: "),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut post.bloom_convolution_center[1])
                                            .speed(0.002)
                                            .range(0.05..=0.95)
                                            .prefix("V: "),
                                    )
                                    .changed();
                            });
                            egui::CollapsingHeader::new("Pre-Filter Highlight Boost")
                                .default_open(false)
                                .show(ui, |ui| {
                                    post_changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut post.bloom_pre_filter_min,
                                                0.0..=16.0,
                                            )
                                            .text("Boost Min"),
                                        )
                                        .changed();
                                    post_changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut post.bloom_pre_filter_max,
                                                0.0..=32.0,
                                            )
                                            .text("Boost Max"),
                                        )
                                        .changed();
                                    post_changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut post.bloom_pre_filter_mult,
                                                1.0..=8.0,
                                            )
                                            .text("Boost Mult"),
                                        )
                                        .changed();
                                });
                        }
                    });
            }

            // ── 4. Depth of Field ──
            if show_cat(
                PostFilterCategory::DepthOfField,
                "depth of field dof telephoto tilt-shift focus distance focal length aperture bokeh iris blades",
            ) {
                egui::CollapsingHeader::new("Depth of Field (Telephoto / Tilt-Shift)")
                    .default_open(false)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        egui::ComboBox::from_id_salt("post_dof_mode")
                            .selected_text(post.dof.mode.label())
                            .show_ui(ui, |ui| {
                                for dm in DofMode::ALL {
                                    post_changed |= ui
                                        .selectable_value(&mut post.dof.mode, dm, dm.label())
                                        .changed();
                                }
                            });
                        if post.dof.mode != DofMode::Off {
                            egui::ComboBox::from_id_salt("post_dof_stage")
                                .selected_text(post.dof.stage.label())
                                .show_ui(ui, |ui| {
                                    for ds in DofStage::ALL {
                                        post_changed |= ui
                                            .selectable_value(&mut post.dof.stage, ds, ds.label())
                                            .changed();
                                    }
                                });
                            if post.dof.mode == DofMode::PhysicalLens {
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut post.dof.focus_distance,
                                            0.25..=100.0,
                                        )
                                        .logarithmic(true)
                                        .text("Focus Dist (m)"),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut post.dof.focal_length_mm,
                                            12.0..=300.0,
                                        )
                                        .text("Focal Len (mm)"),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut post.dof.aperture_f_stop, 0.95..=22.0)
                                            .text("Aperture f/"),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut post.dof.near_blur_scale, 0.0..=3.0)
                                            .text("Near Scale"),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut post.dof.far_blur_scale, 0.0..=3.0)
                                            .text("Far Scale"),
                                    )
                                    .changed();
                            } else if post.dof.mode == DofMode::TiltShift {
                                ui.horizontal(|ui| {
                                    ui.label("Center UV:");
                                    post_changed |= ui
                                        .add(egui::Slider::new(
                                            &mut post.dof.tilt_focus_center[0],
                                            0.0..=1.0,
                                        ))
                                        .changed();
                                    post_changed |= ui
                                        .add(egui::Slider::new(
                                            &mut post.dof.tilt_focus_center[1],
                                            0.0..=1.0,
                                        ))
                                        .changed();
                                });
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut post.dof.tilt_angle_deg,
                                            -90.0..=90.0,
                                        )
                                        .text("Tilt Angle °"),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut post.dof.tilt_band_width, 0.02..=0.8)
                                            .text("Band Width"),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(&mut post.dof.tilt_falloff, 0.02..=0.8)
                                            .text("Band Falloff"),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut post.dof.tilt_max_blur_px,
                                            1.0..=32.0,
                                        )
                                        .text("Tilt Max Blur px"),
                                    )
                                    .changed();
                            }
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.dof.max_blur_radius_px, 2.0..=36.0)
                                        .text("Max Bokeh px"),
                                )
                                .changed();
                            let mut blades_i = post.dof.bokeh_blades as i32;
                            if ui
                                .add(
                                    egui::Slider::new(&mut blades_i, 0..=12)
                                        .text("Iris Blades (0=Disk)"),
                                )
                                .changed()
                            {
                                post.dof.bokeh_blades = if blades_i >= 5 {
                                    blades_i as u32
                                } else {
                                    0
                                };
                                post_changed = true;
                            }
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.dof.bokeh_highlight_boost, 0.0..=6.0)
                                        .text("Highlight Boost"),
                                )
                                .changed();
                        }
                    });
            }

            // ── 5. Lens & Image Effects ──
            if show_cat(
                PostFilterCategory::LensAndAa,
                "lens film vignette chromatic aberration ca scanline sharpen film grain 8-bit dither",
            ) {
                egui::CollapsingHeader::new("Lens & Film Effects")
                    .default_open(false)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        post_changed |= ui
                            .add(
                                egui::Slider::new(&mut post.vignette_intensity, 0.0..=1.0)
                                    .text("Vignette"),
                            )
                            .changed();
                        post_changed |= ui
                            .add(
                                egui::Slider::new(&mut post.chromatic_aberration, 0.0..=2.5)
                                    .text("Chromatic Ab."),
                            )
                            .changed();
                        egui::ComboBox::from_label("CA Mode")
                            .selected_text(post.ca_mode.label())
                            .show_ui(ui, |ui| {
                                for cm in ChromaticAberrationMode::ALL {
                                    post_changed |= ui
                                        .selectable_value(&mut post.ca_mode, cm, cm.label())
                                        .changed();
                                }
                            });
                        if post.ca_mode == ChromaticAberrationMode::DirectionalScanline {
                            ui.horizontal(|ui| {
                                ui.label("CA Dir:");
                                post_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut post.ca_dir_xy[0])
                                            .speed(0.02)
                                            .range(-2.0..=2.0),
                                    )
                                    .changed();
                                post_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut post.ca_dir_xy[1])
                                            .speed(0.02)
                                            .range(-2.0..=2.0),
                                    )
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label("CA Mask Outline ID (0=All):");
                                post_changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut post.ca_mask_outline_group_id)
                                            .range(0..=65535),
                                    )
                                    .changed();
                            });
                            post_changed |= ui
                                .checkbox(&mut post.ca_one_sided, "One-Sided Streaks")
                                .changed();
                        }
                        post_changed |= ui
                            .add(
                                egui::Slider::new(&mut post.sharpen_strength, 0.0..=1.0)
                                    .text("Sharpen"),
                            )
                            .changed();
                        post_changed |= ui
                            .add(
                                egui::Slider::new(&mut post.film_grain, 0.0..=0.3)
                                    .text("Film Grain"),
                            )
                            .changed();
                        post_changed |= ui
                            .checkbox(&mut post.dither_8bit, "8-bit Triangular Dither")
                            .changed();
                    });
            }

            // ── 6. Anti-Aliasing & Upscaling (TAA / FSR) ──
            if show_cat(
                PostFilterCategory::LensAndAa,
                "anti-aliasing aa upscaling taa fsr render scale history blend variance gamma reactive rcas sharpness",
            ) {
                egui::CollapsingHeader::new("AA & Upscaling (TAA / FSR 1.0 / FSR 2)")
                    .default_open(false)
                    .open(force_open.then_some(true))
                    .show(ui, |ui| {
                        egui::ComboBox::from_id_salt("post_upscaler_mode")
                            .selected_text(post.upscaler_mode.label())
                            .show_ui(ui, |ui| {
                                for um in UpscalerMode::ALL {
                                    post_changed |= ui
                                        .selectable_value(&mut post.upscaler_mode, um, um.label())
                                        .changed();
                                }
                            });
                        if matches!(
                            post.upscaler_mode,
                            UpscalerMode::Fsr1Spatial | UpscalerMode::Fsr2Temporal
                        ) {
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.render_scale, 0.5..=1.0)
                                        .text("Render Scale"),
                                )
                                .changed();
                        }
                        if matches!(
                            post.upscaler_mode,
                            UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
                        ) {
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.taa_blend_factor, 0.05..=0.98)
                                        .text("TAA History Blend"),
                                )
                                .changed();
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(
                                        &mut post.taa_variance_clamp_gamma,
                                        0.5..=3.0,
                                    )
                                    .text("TAA Variance Gamma"),
                                )
                                .changed();
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.taa_reactive_weight, 0.0..=1.0)
                                        .text("TAA Reactive Weight"),
                                )
                                .changed();
                        }
                        if post.upscaler_mode != UpscalerMode::Off {
                            post_changed |= ui
                                .add(
                                    egui::Slider::new(&mut post.fsr_rcas_sharpness, 0.0..=1.0)
                                        .text("FSR RCAS Sharpness"),
                                )
                                .changed();
                        }
                    });
            }
        });

    if post_changed {
        commands.push((
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    post: Some(post),
                    ..Default::default()
                },
            },
            Some("post:postfx".into()),
        ));
    }
}
