use crate::camera::{OrbitCamera, ProjectionMode};
use crate::palette::PalettePreset;
use crate::renderer::settings::{DebugView, DitherMode, RenderSettings, SortMode};
use crate::splat::scene_script::SceneHotReloader;
use crate::splat::types::FootprintShape;
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BuiltinScene {
    FloatingIsland,
    RetroMonolith,
    FootprintShowcase,
    StressField250k,
    StressField500k,
}

impl BuiltinScene {
    pub const ALL: [BuiltinScene; 5] = [
        BuiltinScene::FloatingIsland,
        BuiltinScene::RetroMonolith,
        BuiltinScene::FootprintShowcase,
        BuiltinScene::StressField250k,
        BuiltinScene::StressField500k,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BuiltinScene::FloatingIsland => "Floating Pixel Island (SDF)",
            BuiltinScene::RetroMonolith => "Retro Monolith Shrine (SDF)",
            BuiltinScene::FootprintShowcase => "Footprint Atlas Showcase (8 Shapes)",
            BuiltinScene::StressField250k => "Galaxy Stress Field (250k Splats)",
            BuiltinScene::StressField500k => "Galaxy Stress Field (500k Splats)",
        }
    }
}

/// Actions emitted by the egui studio inspector each frame.
#[derive(Default)]
pub struct UiActions {
    pub select_builtin: Option<BuiltinScene>,
    pub rebake_current_sdf: bool,
    pub open_asset_file: Option<PathBuf>,
    pub save_script_ron: Option<PathBuf>,
    pub save_script_json: Option<PathBuf>,
    pub export_png_native: Option<PathBuf>,
    pub export_png_upscaled: Option<PathBuf>,
    pub palette_dirty: bool,
    pub frame_camera: bool,
}

pub struct UiState {
    pub selected_builtin: BuiltinScene,
    pub bake_resolution: f32,
    pub selected_palette: usize,
    pub show_inspector: bool,
    pub fps: f32,
    pub frame_ms: f32,
    pub status_message: String,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            selected_builtin: BuiltinScene::FloatingIsland,
            bake_resolution: 0.105,
            selected_palette: 0,
            show_inspector: true,
            fps: 60.0,
            frame_ms: 16.6,
            status_message: "Ready — Drag LMB to Orbit, RMB to Pan, Scroll to Zoom".to_string(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn draw_studio_ui(
    ctx: &egui::Context,
    ui_state: &mut UiState,
    settings: &mut RenderSettings,
    camera: &mut OrbitCamera,
    palettes: &mut [PalettePreset],
    reloader: &mut SceneHotReloader,
    world_name: &str,
    has_sdf_script: bool,
    splat_count: u32,
    virt_size: (u32, u32),
    win_size: (u32, u32),
) -> UiActions {
    let mut actions = UiActions::default();

    // Compact top telemetry bar
    egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.strong("Pixel-GS Studio");
            ui.separator();
            ui.label(format!(
                "{:.1} FPS ({:.2} ms)",
                ui_state.fps, ui_state.frame_ms
            ));
            ui.separator();
            ui.label(format!("Splats: {}", splat_count));
            ui.separator();
            ui.label(format!(
                "Virtual: {}x{} (Scale {}x | Window {}x{})",
                virt_size.0, virt_size.1, settings.pixel_scale, win_size.0, win_size.1
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(&mut ui_state.show_inspector, "Inspector");
            });
        });
    });

    // Bottom status bar
    egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.label(format!("Scene: {world_name}"));
            ui.separator();
            ui.label(&ui_state.status_message);
        });
    });

    if !ui_state.show_inspector {
        return actions;
    }

    egui::SidePanel::right("inspector_panel")
        .resizable(true)
        .default_width(315.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                // 1. Scene & Hot-Reload Section
                egui::CollapsingHeader::new("Scene & SDF Baker")
                    .default_open(true)
                    .show(ui, |ui| {
                        egui::ComboBox::from_label("Preset")
                            .selected_text(ui_state.selected_builtin.label())
                            .show_ui(ui, |ui| {
                                for preset in BuiltinScene::ALL {
                                    if ui
                                        .selectable_value(
                                            &mut ui_state.selected_builtin,
                                            preset,
                                            preset.label(),
                                        )
                                        .clicked()
                                    {
                                        actions.select_builtin = Some(preset);
                                    }
                                }
                            });

                        if has_sdf_script {
                            ui.add(
                                egui::Slider::new(&mut ui_state.bake_resolution, 0.05..=0.28)
                                    .text("SDF Bake Res"),
                            );
                            if ui.button("Re-bake SDF Scene").clicked() {
                                actions.rebake_current_sdf = true;
                            }
                        }

                        ui.horizontal(|ui| {
                            if ui.button("Open (.ron/.json/.splat/.ply/.bin)").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter(
                                        "Pixel-GS / 3DGS Assets",
                                        &["ron", "json", "splat", "ply", "bin", "f32", "ink"],
                                    )
                                    .pick_file()
                                {
                                    actions.open_asset_file = Some(path);
                                }
                            }
                        });

                        if has_sdf_script {
                            ui.horizontal(|ui| {
                                if ui.button("Save .ron").clicked() {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_file_name("scene.ron")
                                        .add_filter("RON Scene", &["ron"])
                                        .save_file()
                                    {
                                        actions.save_script_ron = Some(path);
                                    }
                                }
                                if ui.button("Save .json").clicked() {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_file_name("scene.json")
                                        .add_filter("JSON Scene", &["json"])
                                        .save_file()
                                    {
                                        actions.save_script_json = Some(path);
                                    }
                                }
                            });
                        }

                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut reloader.enabled, "Script Hot-Reload");
                            ui.label(&reloader.last_status);
                        });
                    });

                // 2. Pixel-Art Style & Footprints
                egui::CollapsingHeader::new("Pixel Style & Footprints")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.add(
                            egui::Slider::new(&mut settings.pixel_scale, 1..=8)
                                .text("Pixel Scale"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.splat_scale, 0.4..=2.5)
                                .text("Splat Scale"),
                        );

                        let fp_label = settings
                            .footprint_override
                            .map(|f| f.label())
                            .unwrap_or("Per-Splat (Baked)");
                        egui::ComboBox::from_label("Footprint")
                            .selected_text(fp_label)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut settings.footprint_override,
                                    None,
                                    "Per-Splat (Baked)",
                                );
                                for fp in FootprintShape::ALL {
                                    ui.selectable_value(
                                        &mut settings.footprint_override,
                                        Some(fp),
                                        fp.label(),
                                    );
                                }
                            });

                        ui.add(
                            egui::Slider::new(&mut settings.footprint_softness, 0.01..=0.35)
                                .text("Edge Softness"),
                        );
                        ui.checkbox(
                            &mut settings.bayer_alpha_dither,
                            "Bayer Alpha-Cutout Dither",
                        );

                        ui.separator();
                        egui::ComboBox::from_label("Dither Pattern")
                            .selected_text(settings.dither_mode.label())
                            .show_ui(ui, |ui| {
                                for dm in DitherMode::ALL {
                                    ui.selectable_value(
                                        &mut settings.dither_mode,
                                        dm,
                                        dm.label(),
                                    );
                                }
                            });
                        ui.add(
                            egui::Slider::new(&mut settings.dither_strength, 0.0..=1.5)
                                .text("Dither Strength"),
                        );

                        ui.separator();
                        ui.checkbox(&mut settings.outline_enabled, "1px Pixel Outlines");
                        if settings.outline_enabled {
                            ui.add(
                                egui::Slider::new(
                                    &mut settings.outline_depth_thresh,
                                    0.05..=2.5,
                                )
                                .text("Depth Threshold"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut settings.outline_normal_thresh,
                                    -1.0..=0.85,
                                )
                                .text("Normal Crease"),
                            );
                            ui.horizontal(|ui| {
                                ui.label("Ink Color");
                                ui.color_edit_button_rgb(&mut settings.outline_color_srgb);
                            });
                        }
                    });

                // 3. Palette & Ink Studio Color Ramps
                egui::CollapsingHeader::new("Palette & Color Ramps")
                    .default_open(true)
                    .show(ui, |ui| {
                        let cur_name = palettes[ui_state.selected_palette].name.clone();
                        egui::ComboBox::from_label("Palette")
                            .selected_text(cur_name)
                            .show_ui(ui, |ui| {
                                for (i, p) in palettes.iter().enumerate() {
                                    if ui
                                        .selectable_value(
                                            &mut ui_state.selected_palette,
                                            i,
                                            &p.name,
                                        )
                                        .clicked()
                                    {
                                        actions.palette_dirty = true;
                                    }
                                }
                            });

                        if ui
                            .checkbox(
                                &mut settings.use_color_ramps,
                                "Use Ink Studio 4-Step Ramps",
                            )
                            .changed()
                        {
                            actions.palette_dirty = true;
                        }

                        // Interactive swatch grid editor
                        let pal = &mut palettes[ui_state.selected_palette];
                        if !pal.bypass {
                            ui.label("Swatches (click to tweak live):");
                            ui.horizontal_wrapped(|ui| {
                                for swatch in pal.colors.iter_mut() {
                                    let mut rgb = [
                                        swatch[0] as f32 / 255.0,
                                        swatch[1] as f32 / 255.0,
                                        swatch[2] as f32 / 255.0,
                                    ];
                                    if ui.color_edit_button_rgb(&mut rgb).changed() {
                                        swatch[0] = (rgb[0] * 255.0).round() as u8;
                                        swatch[1] = (rgb[1] * 255.0).round() as u8;
                                        swatch[2] = (rgb[2] * 255.0).round() as u8;
                                        actions.palette_dirty = true;
                                    }
                                }
                            });
                        }
                    });

                // 4. Camera & Live Sun Relighting
                egui::CollapsingHeader::new("Camera & Live Sun")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(
                                    camera.projection == ProjectionMode::Orthographic,
                                    "Isometric / Ortho",
                                )
                                .clicked()
                            {
                                camera.set_isometric_preset();
                            }
                            if ui
                                .selectable_label(
                                    camera.projection == ProjectionMode::Perspective,
                                    "Perspective",
                                )
                                .clicked()
                            {
                                camera.set_perspective_preset();
                            }
                            if ui.button("Frame").clicked() {
                                actions.frame_camera = true;
                            }
                        });

                        ui.checkbox(&mut camera.pixel_snap, "Pixel-Grid Snapping (Anti-Shimmer)");
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut camera.auto_turntable, "Turntable");
                            if camera.auto_turntable {
                                ui.add(
                                    egui::Slider::new(&mut camera.turntable_speed, -2.0..=2.0)
                                        .text("rad/s"),
                                );
                            }
                        });

                        ui.separator();
                        ui.add(
                            egui::Slider::new(&mut settings.relight_strength, 0.0..=1.0)
                                .text("Live Relight"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.sun_azimuth_deg, -180.0..=180.0)
                                .text("Sun Azimuth"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.sun_elevation_deg, 5.0..=89.0)
                                .text("Sun Elevation"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.ambient_strength, 0.05..=0.9)
                                .text("Ambient"),
                        );
                        ui.horizontal(|ui| {
                            ui.label("Sky Background");
                            ui.color_edit_button_rgb(&mut settings.background_srgb);
                        });

                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut settings.animate, "Animate GPU Splats");
                            ui.add(
                                egui::Slider::new(&mut settings.anim_speed, 0.1..=3.0).text("x"),
                            );
                        });
                    });

                // 5. GPU Pipeline, Debug & PNG Export
                egui::CollapsingHeader::new("Pipeline, Debug & Export")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Sorter:");
                            ui.selectable_value(
                                &mut settings.sort_mode,
                                SortMode::GpuRadix,
                                "GPU Radix (M2)",
                            );
                            ui.selectable_value(
                                &mut settings.sort_mode,
                                SortMode::CpuCounting,
                                "CPU Counting (M1)",
                            );
                        });

                        egui::ComboBox::from_label("Debug View")
                            .selected_text(settings.debug_view.label())
                            .show_ui(ui, |ui| {
                                for dv in DebugView::ALL {
                                    ui.selectable_value(
                                        &mut settings.debug_view,
                                        dv,
                                        dv.label(),
                                    );
                                }
                            });

                        ui.separator();
                        ui.horizontal(|ui| {
                            if ui.button("Export 1:1 Pixel PNG").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name("pixel_gs_native.png")
                                    .add_filter("PNG Image", &["png"])
                                    .save_file()
                                {
                                    actions.export_png_native = Some(path);
                                }
                            }
                            if ui.button("Export Upscaled PNG").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name("pixel_gs_upscaled.png")
                                    .add_filter("PNG Image", &["png"])
                                    .save_file()
                                {
                                    actions.export_png_upscaled = Some(path);
                                }
                            }
                        });
                    });
            });
        });

    actions
}
