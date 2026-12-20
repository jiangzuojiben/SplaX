//! Studio Modal Dialog for importing external 3D / 3DGS assets (`.glb`, `.gltf`, `.obj`, `.stl`,
//! `.skp`, `.vox`, `.ply`, `.compressed.ply`, `.spz`, `.splat`, `.bin`, `.spxg2`, `.fbx`) with interactive
//! Mesh-to-Splat parameters, normalization/pivot/up-axis controls, and `ImportDiagnostics` preview.

use egui;
use engine_assets::codecs::{
    AssetFormat, AssetImportOptions, CoordSystem, ImportDiagnostics, PivotMode, UpAxis,
    fbx_bridge, import_splats_from_path,
};
use std::path::PathBuf;

/// Result emitted when the user clicks "Import into Scene" in `ImportDialogState`.
#[derive(Clone, Debug)]
pub struct ConfirmedAssetImport {
    pub path: PathBuf,
    pub entity_name: String,
    pub options: AssetImportOptions,
    pub as_destructible: bool,
    pub also_pack_spxg2: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ImportDialogState {
    pub open: bool,
    pub path: Option<PathBuf>,
    pub entity_name: String,
    pub options: AssetImportOptions,
    pub as_destructible: bool,
    pub also_pack_spxg2: bool,
    pub skp_version: Option<String>,
    pub preview_diag: Option<Result<ImportDiagnostics, String>>,
}

impl ImportDialogState {
    pub fn open_for_path(&mut self, path: PathBuf) {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_skp = ext == "skp";
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("ImportedAsset")
            .to_string();
        let skp_version = if is_skp {
            engine_assets::codecs::skp_codec::inspect_skp_version_from_path(&path)
        } else {
            None
        };
        let mut options = AssetImportOptions::default();
        if is_skp {
            // SketchUp level whiteboxes benefit from a generous splat budget, double-sided faces,
            // and BottomCenter pivot so models authored far from origin land cleanly at (0, 0, 0).
            options.max_splats = 150_000;
            options.bake_double_sided = true;
            options.anisotropic_fit = true;
            options.pivot_mode = PivotMode::BottomCenter;
        }
        self.path = Some(path);
        self.entity_name = stem;
        self.options = options;
        self.as_destructible = false;
        self.also_pack_spxg2 = false;
        self.skp_version = skp_version;
        self.preview_diag = None;
        self.open = true;
    }

    pub fn close(&mut self) {
        self.open = false;
        self.skp_version = None;
        self.preview_diag = None;
    }

    /// Render the modal dialog if open. Returns `Some(ConfirmedAssetImport)` when confirmed.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<ConfirmedAssetImport> {
        if !self.open {
            return None;
        }
        let Some(path) = self.path.clone() else {
            self.open = false;
            return None;
        };

        let mut confirmed: Option<ConfirmedAssetImport> = None;
        let mut keep_open = self.open;
        let mut close_now = false;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_vox = ext == "vox";
        let is_fbx = ext == "fbx";
        let is_skp = ext == "skp";
        let fmt_label = if is_fbx {
            match fbx_bridge::detect_fbx_bridge() {
                Some(b) => format!("Autodesk FBX (via {} bridge)", b.label()),
                None => "Autodesk FBX (requires Blender or FBX2glTF on PATH)".to_string(),
            }
        } else {
            AssetFormat::from_path(&path)
                .map(|f| f.label().to_string())
                .unwrap_or_else(|| format!("External Asset (.{ext})"))
        };

        egui::Window::new("Import 3D / 3DGS Asset")
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(true)
            .default_width(440.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(egui::RichText::new(fmt_label).strong());
                if is_skp {
                    let badge = match &self.skp_version {
                        Some(ver) => {
                            format!("SketchUp {ver} Native Parser (Inches->Meters, Z-Up->Y-Up)")
                        }
                        None => {
                            "SketchUp 2021+ Native Parser (Inches->Meters, Z-Up->Y-Up)".to_string()
                        }
                    };
                    ui.colored_label(egui::Color32::from_rgb(125, 200, 255), badge);
                }
                ui.small(path.display().to_string());
                ui.separator();

                egui::Grid::new("import_dialog_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Entity Name:");
                        ui.text_edit_singleline(&mut self.entity_name);
                        ui.end_row();

                        if is_vox {
                            ui.label("Voxel Mode:");
                            ui.checkbox(
                                &mut self.as_destructible,
                                "Import as Destructible Voxel",
                            );
                            ui.end_row();

                            if self.as_destructible {
                                ui.label("Palette:");
                                ui.checkbox(
                                    &mut self.options.vox_preserve_palette,
                                    "Preserve Original Palette (255 colors)",
                                )
                                .on_hover_text(
                                    "Keep original .vox 255-color palette, MATL hints, and SPXM custom physical properties",
                                );
                                ui.end_row();

                                ui.label("Storage Mode:");
                                ui.horizontal(|ui| {
                                    ui.selectable_value(
                                        &mut self.options.vox_link_asset,
                                        false,
                                        "Embed Compressed Inline",
                                    );
                                    ui.selectable_value(
                                        &mut self.options.vox_link_asset,
                                        true,
                                        "Link External .vox Asset",
                                    );
                                });
                                ui.end_row();

                                ui.label("Voxel Size:");
                                let mut vs = self.options.res.unwrap_or(0.18);
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut vs)
                                            .speed(0.01)
                                            .range(0.02..=2.0)
                                            .fixed_decimals(3)
                                            .suffix(" m"),
                                    )
                                    .changed()
                                {
                                    self.options.res = Some(vs);
                                }
                                ui.end_row();
                            }
                        }

                        ui.label("Max Splats:");
                        ui.add(
                            egui::DragValue::new(&mut self.options.max_splats)
                                .speed(500.0)
                                .range(256..=2_000_000),
                        );
                        ui.end_row();

                        ui.label("Sampling Spacing:");
                        ui.horizontal(|ui| {
                            let mut has_res = self.options.res.is_some();
                            if ui.checkbox(&mut has_res, "Custom").changed() {
                                self.options.res = if has_res { Some(0.06) } else { None };
                            }
                            if let Some(ref mut r) = self.options.res {
                                ui.add(
                                    egui::DragValue::new(r)
                                        .speed(0.004)
                                        .range(0.005..=2.0)
                                        .fixed_decimals(3),
                                );
                            }
                        });
                        ui.end_row();

                        ui.label("Style & Fitting:");
                        ui.vertical(|ui| {
                            ui.checkbox(
                                &mut self.options.stylize_pixel,
                                "Stylize Pixel (HardDisc)",
                            );
                            ui.checkbox(
                                &mut self.options.anisotropic_fit,
                                "Anisotropic Ellipse Covariance",
                            );
                            ui.checkbox(
                                &mut self.options.bake_double_sided,
                                "Bake Double-Sided Surfaces",
                            );
                            ui.checkbox(
                                &mut self.options.material_outline_groups,
                                "Per-Material Outline Groups",
                            );
                        });
                        ui.end_row();

                        ui.label("Adaptive Detail:");
                        ui.add(
                            egui::Slider::new(&mut self.options.adaptive_detail, 0.0..=4.0)
                                .fixed_decimals(2),
                        );
                        ui.end_row();

                        ui.label("Max Texture Dim:");
                        ui.horizontal(|ui| {
                            for dim in [256u32, 512, 1024, 2048] {
                                ui.selectable_value(
                                    &mut self.options.max_texture_dim,
                                    dim,
                                    format!("{dim}"),
                                );
                            }
                        });
                        ui.end_row();

                        ui.label("Unit Scale:");
                        ui.add(
                            egui::DragValue::new(&mut self.options.unit_scale)
                                .speed(0.01)
                                .range(0.001..=100.0)
                                .fixed_decimals(3),
                        );
                        ui.end_row();

                        ui.label("Normalize Extent:");
                        ui.horizontal(|ui| {
                            let mut has_ext = self.options.normalize_extent.is_some();
                            if ui.checkbox(&mut has_ext, "Fit Size").changed() {
                                self.options.normalize_extent =
                                    if has_ext { Some(2.0) } else { None };
                            }
                            if let Some(ref mut ext_v) = self.options.normalize_extent {
                                ui.add(
                                    egui::DragValue::new(ext_v)
                                        .speed(0.1)
                                        .range(0.1..=200.0)
                                        .suffix(" m"),
                                );
                            }
                        });
                        ui.end_row();

                        ui.label("Pivot Mode:");
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.options.pivot_mode,
                                PivotMode::KeepOrigin,
                                "Origin",
                            );
                            ui.selectable_value(
                                &mut self.options.pivot_mode,
                                PivotMode::Center,
                                "Center",
                            );
                            ui.selectable_value(
                                &mut self.options.pivot_mode,
                                PivotMode::BottomCenter,
                                "Bottom",
                            );
                        });
                        ui.end_row();

                        ui.label("Up Axis:");
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.options.up_axis,
                                UpAxis::Auto,
                                "Auto",
                            );
                            ui.selectable_value(
                                &mut self.options.up_axis,
                                UpAxis::YUp,
                                "Y-Up",
                            );
                            ui.selectable_value(
                                &mut self.options.up_axis,
                                UpAxis::ZUp,
                                "Z-Up",
                            );
                        });
                        ui.end_row();

                        ui.label("Coord System:");
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.options.coord_system,
                                CoordSystem::Auto,
                                "Auto",
                            );
                            ui.selectable_value(
                                &mut self.options.coord_system,
                                CoordSystem::SplaxYUp,
                                "SplaX Y-Up",
                            );
                            ui.selectable_value(
                                &mut self.options.coord_system,
                                CoordSystem::OpenCvYDown,
                                "OpenCV Y-Down",
                            );
                        });
                        ui.end_row();

                        if !is_vox || !self.as_destructible {
                            ui.label("Streaming Cache:");
                            ui.checkbox(
                                &mut self.also_pack_spxg2,
                                "Also pack companion .spxg2",
                            );
                            ui.end_row();
                        }
                    });

                ui.separator();

                // Diagnostics preview panel
                if ui.button("🔍 Inspect / Preview Stats").clicked() {
                    self.preview_diag = Some(
                        import_splats_from_path(&path, &self.options)
                            .map(|(wb, _)| ImportDiagnostics::from_world(&wb)),
                    );
                }
                if let Some(ref res) = self.preview_diag {
                    match res {
                        Ok(d) => {
                            let sz = [
                                d.bounds_max[0] - d.bounds_min[0],
                                d.bounds_max[1] - d.bounds_min[1],
                                d.bounds_max[2] - d.bounds_min[2],
                            ];
                            ui.small(format!(
                                "Splats: {} | Materials: {} | Bones: {} | Clips: {} | SH: deg-{}",
                                d.splat_count,
                                d.material_count,
                                d.bone_count,
                                d.animation_count,
                                d.sh_degree
                            ));
                            ui.small(format!(
                                "Size: {:.2} × {:.2} × {:.2} m",
                                sz[0], sz[1], sz[2]
                            ));
                            for w in &d.warnings {
                                ui.colored_label(
                                    egui::Color32::from_rgb(245, 185, 65),
                                    format!("⚠ {w}"),
                                );
                            }
                        }
                        Err(e) => {
                            ui.colored_label(
                                egui::Color32::from_rgb(240, 95, 95),
                                format!("Error: {e}"),
                            );
                        }
                    }
                }

                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close_now = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button(egui::RichText::new("Import into Scene").strong())
                            .clicked()
                        {
                            confirmed = Some(ConfirmedAssetImport {
                                path: path.clone(),
                                entity_name: self.entity_name.clone(),
                                options: self.options.sanitized(),
                                as_destructible: self.as_destructible && is_vox,
                                also_pack_spxg2: self.also_pack_spxg2,
                            });
                            close_now = true;
                        }
                    });
                });
            });

        self.open = keep_open && !close_now;
        confirmed
    }
}
