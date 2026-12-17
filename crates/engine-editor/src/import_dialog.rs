//! Studio Modal Dialog for importing external 3D / 3DGS assets (`.glb`, `.gltf`, `.obj`, `.stl`,
//! `.vox`, `.ply`, `.compressed.ply`, `.spz`, `.splat`, `.bin`, `.spxg2`, `.fbx`) with interactive
//! Mesh-to-Splat parameters, normalization/pivot/up-axis controls, and `ImportDiagnostics` preview.

use crate::i18n::{t, tf};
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
    pub as_whitebox_ref: bool,
    pub copy_to_whitebox_dir: bool,
    pub auto_frame_camera: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ImportDialogState {
    pub open: bool,
    pub path: Option<PathBuf>,
    pub entity_name: String,
    pub options: AssetImportOptions,
    pub as_destructible: bool,
    pub also_pack_spxg2: bool,
    pub as_whitebox_ref: bool,
    pub copy_to_whitebox_dir: bool,
    pub auto_frame_camera: bool,
    pub skp_version: Option<String>,
    pub preview_diag: Option<Result<ImportDiagnostics, String>>,
}

impl ImportDialogState {
    pub fn open_for_path(&mut self, path: PathBuf) {
        self.open_for_path_with_whitebox(path, false);
    }

    pub fn open_for_path_with_whitebox(&mut self, path: PathBuf, force_whitebox: bool) {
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
            std::fs::read(&path)
                .ok()
                .and_then(|b| engine_assets::codecs::skp_codec::inspect_skp_version(&b))
        } else {
            None
        };
        let whitebox = force_whitebox || is_skp;
        let mut options = AssetImportOptions::default();
        if whitebox {
            // Level whiteboxes benefit from generous splat budget, crisp double-sided faces,
            // and BottomCenter pivot so SketchUp models far from origin land cleanly at (0, 0, 0).
            options.max_splats = 150_000;
            options.bake_double_sided = true;
            options.anisotropic_fit = true;
            options.pivot_mode = PivotMode::BottomCenter;
        }
        let already_in_whiteboxes = path
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase()
            .contains("/assets/whiteboxes/");

        self.path = Some(path);
        self.entity_name = stem;
        self.options = options;
        self.as_destructible = false;
        self.also_pack_spxg2 = false;
        self.as_whitebox_ref = whitebox;
        self.copy_to_whitebox_dir = whitebox && !already_in_whiteboxes;
        self.auto_frame_camera = whitebox;
        self.skp_version = skp_version;
        self.preview_diag = None;
        self.open = true;
    }

    pub fn close(&mut self) {
        self.open = false;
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
        let fmt_label = if is_fbx {
            match fbx_bridge::detect_fbx_bridge() {
                Some(b) => tf("import.autodesk_fbx_via_label_bridge", &[("label", &b.label())]) /* Autodesk FBX (via {label} bridge) */,
                None => t("import.autodesk_fbx_requires_blender_fbx2gltf") /* Autodesk FBX (requires Blender or FBX2glTF on PATH) */
                .to_string(),
            }
        } else {
            AssetFormat::from_path(&path)
                .map(|f| f.label().to_string())
                .unwrap_or_else(|| {
                    tf("import.external_asset_ext", &[("ext", &ext)]) /* External Asset (.{ext}) */
                })
        };

        egui::Window::new(t("import.import_3d_3dgs_asset") /* Import 3D / 3DGS Asset */)
            .id(egui::Id::new("splax_import_dialog_modal"))
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(true)
            .default_width(440.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(egui::RichText::new(fmt_label).strong());
                if let Some(ref ver) = self.skp_version {
                    ui.colored_label(
                        egui::Color32::from_rgb(125, 200, 255),
                        tf("import.skp_version_badge", &[("ver", ver)]) /* SketchUp {ver} Native Parser (Inches->Meters, Z-Up->Y-Up) */,
                    );
                }
                ui.small(path.display().to_string());
                ui.separator();

                egui::Grid::new("import_dialog_grid")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label(t("import.entity_name") /* Entity Name: */);
                        ui.text_edit_singleline(&mut self.entity_name);
                        ui.end_row();

                        ui.label(t("import.whitebox_reference_mode") /* Whitebox Reference: */);
                        ui.vertical(|ui| {
                            ui.checkbox(
                                &mut self.as_whitebox_ref,
                                t("import.import_as_whitebox_ref") /* Import as Whitebox Reference (tag 'whitebox' + crisp normals) */,
                            );
                            if self.as_whitebox_ref {
                                ui.checkbox(
                                    &mut self.copy_to_whitebox_dir,
                                    t("import.copy_to_whitebox_folder") /* Copy into project whitebox folder (assets/whiteboxes/) */,
                                );
                                ui.checkbox(
                                    &mut self.auto_frame_camera,
                                    t("import.auto_frame_camera_after_import") /* Auto-frame camera onto imported whitebox */,
                                );
                                ui.small(t("import.whitebox_dir_hint") /* Recommended whitebox folder: res://assets/whiteboxes/ (auto-indexed in Place Actors -> Whitebox) */);
                            }
                        });
                        ui.end_row();

                        if is_vox {
                            ui.label(t("import.voxel_mode") /* Voxel Mode: */);
                            ui.checkbox(
                                &mut self.as_destructible,
                                t("import.import_as_destructible_voxel") /* Import as Destructible Voxel */,
                            );
                            ui.end_row();

                            if self.as_destructible {
                                ui.label(t("import.palette") /* Palette: */);
                                ui.checkbox(
                                    &mut self.options.vox_preserve_palette,
                                    t("import.preserve_original_palette_255_colors") /* Preserve Original Palette (255 colors) */,
                                )
                                .on_hover_text(t("import.keep_original_vox_255_color") /* Keep original .vox 255-color palette, MATL hints, and SPXM custom physical properties */);
                                ui.end_row();

                                ui.label(t("import.storage_mode") /* Storage Mode: */);
                                ui.horizontal(|ui| {
                                    ui.selectable_value(
                                        &mut self.options.vox_link_asset,
                                        false,
                                        t("import.embed_compressed_inline") /* Embed Compressed Inline */,
                                    );
                                    ui.selectable_value(
                                        &mut self.options.vox_link_asset,
                                        true,
                                        t("import.link_external_vox_asset") /* Link External .vox Asset */,
                                    );
                                });
                                ui.end_row();

                                ui.label(t("import.voxel_size") /* Voxel Size: */);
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

                        ui.label(t("import.max_splats") /* Max Splats: */);
                        ui.add(
                            egui::DragValue::new(&mut self.options.max_splats)
                                .speed(500.0)
                                .range(256..=2_000_000),
                        );
                        ui.end_row();

                        ui.label(t("import.sampling_spacing") /* Sampling Spacing: */);
                        ui.horizontal(|ui| {
                            let mut has_res = self.options.res.is_some();
                            if ui.checkbox(&mut has_res, t("import.custom") /* Custom */).changed() {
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

                        ui.label(t("import.style_fitting") /* Style & Fitting: */);
                        ui.vertical(|ui| {
                            ui.checkbox(
                                &mut self.options.stylize_pixel,
                                t("import.stylize_pixel_harddisc") /* Stylize Pixel (HardDisc) */,
                            );
                            ui.checkbox(
                                &mut self.options.anisotropic_fit,
                                t("import.anisotropic_ellipse_covariance") /* Anisotropic Ellipse Covariance */,
                            );
                            ui.checkbox(
                                &mut self.options.bake_double_sided,
                                t("import.bake_double_sided_surfaces") /* Bake Double-Sided Surfaces */,
                            );
                            ui.checkbox(
                                &mut self.options.material_outline_groups,
                                t("import.per_material_outline_groups") /* Per-Material Outline Groups */,
                            );
                        });
                        ui.end_row();

                        ui.label(t("import.adaptive_detail") /* Adaptive Detail: */);
                        ui.add(
                            egui::Slider::new(&mut self.options.adaptive_detail, 0.0..=4.0)
                                .fixed_decimals(2),
                        );
                        ui.end_row();

                        ui.label(t("import.max_texture_dim") /* Max Texture Dim: */);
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

                        ui.label(t("import.unit_scale") /* Unit Scale: */);
                        ui.add(
                            egui::DragValue::new(&mut self.options.unit_scale)
                                .speed(0.01)
                                .range(0.001..=100.0)
                                .fixed_decimals(3),
                        );
                        ui.end_row();

                        ui.label(t("import.normalize_extent") /* Normalize Extent: */);
                        ui.horizontal(|ui| {
                            let mut has_ext = self.options.normalize_extent.is_some();
                            if ui.checkbox(&mut has_ext, t("import.fit_size") /* Fit Size */).changed() {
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

                        ui.label(t("import.pivot_mode") /* Pivot Mode: */);
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.options.pivot_mode,
                                PivotMode::KeepOrigin,
                                t("import.origin") /* Origin */,
                            );
                            ui.selectable_value(
                                &mut self.options.pivot_mode,
                                PivotMode::Center,
                                t("import.center") /* Center */,
                            );
                            ui.selectable_value(
                                &mut self.options.pivot_mode,
                                PivotMode::BottomCenter,
                                t("import.bottom") /* Bottom */,
                            );
                        });
                        ui.end_row();

                        ui.label(t("import.up_axis") /* Up Axis: */);
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.options.up_axis,
                                UpAxis::Auto,
                                t("common.auto") /* Auto */,
                            );
                            ui.selectable_value(
                                &mut self.options.up_axis,
                                UpAxis::YUp,
                                t("import.y_up") /* Y-Up */,
                            );
                            ui.selectable_value(
                                &mut self.options.up_axis,
                                UpAxis::ZUp,
                                t("import.z_up") /* Z-Up */,
                            );
                        });
                        ui.end_row();

                        ui.label(t("import.coord_system") /* Coord System: */);
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.options.coord_system,
                                CoordSystem::Auto,
                                t("common.auto") /* Auto */,
                            );
                            ui.selectable_value(
                                &mut self.options.coord_system,
                                CoordSystem::SplaxYUp,
                                t("import.splax_y_up") /* SplaX Y-Up */,
                            );
                            ui.selectable_value(
                                &mut self.options.coord_system,
                                CoordSystem::OpenCvYDown,
                                t("import.opencv_y_down") /* OpenCV Y-Down */,
                            );
                        });
                        ui.end_row();

                        if !is_vox || !self.as_destructible {
                            ui.label(t("import.streaming_cache") /* Streaming Cache: */);
                            ui.checkbox(
                                &mut self.also_pack_spxg2,
                                t("import.also_pack_companion_spxg2") /* Also pack companion .spxg2 */,
                            );
                            ui.end_row();
                        }
                    });

                ui.separator();

                // Diagnostics preview panel
                if ui
                    .button(t("import.inspect_preview_stats") /* 🔍 Inspect / Preview Stats */)
                    .clicked()
                {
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
                            ui.small(tf("import.splats_splat_count_materials_material", &[("splat_count", &d.splat_count), ("material_count", &d.material_count), ("bone_count", &d.bone_count), ("animation_count", &d.animation_count), ("sh_degree", &d.sh_degree)]) /* Splats: {splat_count} | Materials: {material_count} | Bones: {bone_count} | Clips: {animation_count} | SH: deg-{sh_degree} */);
                            ui.small(tf("import.size_sz_0_sz_1", &[("sz_0", &format!("{:.2}", sz[0])), ("sz_1", &format!("{:.2}", sz[1])), ("sz_2", &format!("{:.2}", sz[2]))]) /* Size: {sz_0} × {sz_1} × {sz_2} m */);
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
                                tf("import.error_e", &[("e", &e)]) /* Error: {e} */,
                            );
                        }
                    }
                }

                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        close_now = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button(
                                egui::RichText::new(t("import.import_into_scene") /* Import into Scene */)
                                    .strong(),
                            )
                            .clicked()
                        {
                            confirmed = Some(ConfirmedAssetImport {
                                path: path.clone(),
                                entity_name: self.entity_name.clone(),
                                options: self.options.sanitized(),
                                as_destructible: self.as_destructible && is_vox,
                                also_pack_spxg2: self.also_pack_spxg2,
                                as_whitebox_ref: self.as_whitebox_ref,
                                copy_to_whitebox_dir: self.copy_to_whitebox_dir,
                                auto_frame_camera: self.auto_frame_camera,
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
