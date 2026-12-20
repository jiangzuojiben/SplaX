//! UE5-style Top Menu Bar, Main Toolbar, Build & Export runner, and `Ctrl+P` Command Palette.

use crate::actor_catalog::actor_catalog;
use crate::content_browser::ContentBrowserState;
use crate::i18n::{
    UiLanguage, draw_compact_language_toggle, draw_language_menu_items, set_and_save_language, t,
    tf,
};
use crate::icons::{self, IconKind};
use crate::layout::{EditorTab, LayoutMenuState, WorkspacePreset, is_tab_open, named_layouts_dir};
use crate::living_world_tools::ViewportToolTab;
use crate::project_panel::ProjectUiState;
use crate::shell::PlayTool;
use crate::theme;
use egui_dock::DockState;
use engine_assets::codecs::{AssetFormat, GltfExportMode};
use engine_command::command::{EngineCommand, SimControl};
use engine_ecs::components::EntityId;
use engine_runtime::host::{EngineHost, EngineMode};
use std::path::PathBuf;

/// Target loaded by an entry in the `Labs` menu and `Ctrl+P` Command Palette.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LabTarget {
    Preset(&'static str),
    SceneUri(&'static str),
}

impl LabTarget {
    pub fn search_key(self) -> &'static str {
        match self {
            Self::Preset(id) => id,
            Self::SceneUri(uri) => uri,
        }
    }
}

/// All built-in Module Lab & Showcase scenes grouped for the `Labs` menu and Command Palette.
pub const MODULE_LAB_GROUPS: &[(&str, &[(&str, LabTarget)])] = &[
    (
        "Core & Authoring",
        &[
            ("Floating Island", LabTarget::Preset("floating_island")),
            ("Retro Monolith", LabTarget::Preset("retro_monolith")),
            ("Footprint Showcase", LabTarget::Preset("footprint_showcase")),
            ("Authoring Showcase", LabTarget::Preset("authoring_showcase")),
        ],
    ),
    (
        "Rendering & Volumetric",
        &[
            (
                "Painterly Impasto Showcase",
                LabTarget::SceneUri("res://scenes/painterly_impasto_showcase.ron"),
            ),
            (
                "PBR & Multi-Light Showcase",
                LabTarget::SceneUri("res://scenes/pbr_lighting_showcase.ron"),
            ),
            (
                "Smolder Volumetric Showcase",
                LabTarget::SceneUri("res://scenes/smolder_volumetric_showcase.ron"),
            ),
            (
                "Dual-Track Volumetric Showcase",
                LabTarget::SceneUri("res://scenes/dual_track_volumetric_showcase.ron"),
            ),
            (
                "Intel Sponza Pixel Showcase",
                LabTarget::SceneUri("res://scenes/sponza_showcase.ron"),
            ),
            (
                "Cornell Box GI Showcase",
                LabTarget::SceneUri("res://scenes/cornell_box_showcase.ron"),
            ),
            (
                "Lumberyard Bistro Showcase",
                LabTarget::SceneUri("res://scenes/bistro_showcase.ron"),
            ),
        ],
    ),
    (
        "World, Terrain & Physics",
        &[
            ("MPM 6-Material Playground", LabTarget::Preset("mpm_playground")),
            ("MPM Stress Lab", LabTarget::Preset("mpm_stress_lab")),
            ("Terrain Valley", LabTarget::Preset("terrain_valley")),
            ("Living World (Integrated)", LabTarget::Preset("living_world")),
            (
                "Chemistry & Destruct Lab",
                LabTarget::SceneUri("res://scenes/chemistry_destruct_lab.ron"),
            ),
            ("PCG Biomes Lab", LabTarget::Preset("pcg_biomes_lab")),
            ("Wind Field Lab", LabTarget::Preset("wind_field_lab")),
            (
                "Water Showcase 1: Ocean Coast (FFT + Clipmap)",
                LabTarget::SceneUri("res://scenes/water_ocean_coast.ron"),
            ),
            (
                "Water Showcase 2: River & Waterfall Cave",
                LabTarget::SceneUri("res://scenes/water_river_waterfall.ron"),
            ),
            (
                "Water Showcase 3: Night Canal SSR",
                LabTarget::SceneUri("res://scenes/water_night_canal.ron"),
            ),
        ],
    ),
    (
        "Motion, VFX & Cinematics",
        &[
            ("Anim Showcase", LabTarget::Preset("anim_showcase")),
            ("Curve & Spline Lab", LabTarget::Preset("curve_spline_lab")),
            ("VFX & Contact Lab", LabTarget::Preset("vfx_contact_lab")),
            (
                "Cinematics Studio Lab",
                LabTarget::Preset("cinematics_studio_lab"),
            ),
        ],
    ),
    (
        "Gameplay, UI, Input & Audio",
        &[
            ("GAS Arena", LabTarget::Preset("gas_arena")),
            ("Gameplay Arena", LabTarget::Preset("gameplay_arena")),
            ("UI & Input Sandbox", LabTarget::Preset("ui_input_sandbox")),
            ("Audio Showcase", LabTarget::Preset("audio_showcase")),
        ],
    ),
    (
        "Infra & Debug",
        &[("Infra & Debug Lab", LabTarget::Preset("infra_debug_lab"))],
    ),
];

/// Localized display label for a `MODULE_LAB_GROUPS` group header.
pub fn lab_group_label(group: &'static str) -> &'static str {
    match group {
        "Core & Authoring" => t("lab.group.core_authoring") /* Core & Authoring */,
        "Rendering & Volumetric" => {
            t("lab.group.rendering_volumetric") /* Rendering & Volumetric */
        }
        "World, Terrain & Physics" => {
            t("lab.group.world_terrain_physics") /* World, Terrain & Physics */
        }
        "Motion, VFX & Cinematics" => {
            t("lab.group.motion_vfx_cinematics") /* Motion, VFX & Cinematics */
        }
        "Gameplay, UI, Input & Audio" => {
            t("lab.group.gameplay_ui_input_audio") /* Gameplay, UI, Input & Audio */
        }
        "Infra & Debug" => t("lab.group.infra_debug") /* Infra & Debug */,
        other => other,
    }
}

/// Localized display label for a built-in Lab / Showcase entry.
pub fn lab_entry_label(en: &'static str) -> &'static str {
    match en {
        "Floating Island" => t("lab.entry.floating_island") /* Floating Island */,
        "Retro Monolith" => t("lab.entry.retro_monolith") /* Retro Monolith */,
        "Footprint Showcase" => t("lab.entry.footprint_showcase") /* Footprint Showcase */,
        "Authoring Showcase" => t("lab.entry.authoring_showcase") /* Authoring Showcase */,
        "Painterly Impasto Showcase" => {
            t("lab.entry.painterly_impasto_showcase") /* Painterly Impasto Showcase */
        }
        "PBR & Multi-Light Showcase" => {
            t("lab.entry.pbr_multi_light_showcase") /* PBR & Multi-Light Showcase */
        }
        "Smolder Volumetric Showcase" => {
            t("lab.entry.smolder_volumetric_showcase") /* Smolder Volumetric Showcase */
        }
        "Dual-Track Volumetric Showcase" => {
            t("lab.entry.dual_track_volumetric_showcase") /* Dual-Track Volumetric Showcase */
        }
        "Intel Sponza Pixel Showcase" => {
            t("lab.entry.intel_sponza_pixel_showcase") /* Intel Sponza Pixel Showcase */
        }
        "Cornell Box GI Showcase" => {
            t("lab.entry.cornell_box_gi_showcase") /* Cornell Box GI Showcase */
        }
        "Lumberyard Bistro Showcase" => {
            t("lab.entry.lumberyard_bistro_showcase") /* Lumberyard Bistro Showcase */
        }
        "MPM 6-Material Playground" => {
            t("lab.entry.mpm_6_material_playground") /* MPM 6-Material Playground */
        }
        "MPM Stress Lab" => t("lab.entry.mpm_stress_lab") /* MPM Stress Lab */,
        "Terrain Valley" => t("lab.entry.terrain_valley") /* Terrain Valley */,
        "Living World (Integrated)" => {
            t("lab.entry.living_world_integrated") /* Living World (Integrated) */
        }
        "Chemistry & Destruct Lab" => {
            t("lab.entry.chemistry_destruct_lab") /* Chemistry & Destruct Lab */
        }
        "PCG Biomes Lab" => t("lab.entry.pcg_biomes_lab") /* PCG Biomes Lab */,
        "Wind Field Lab" => t("lab.entry.wind_field_lab") /* Wind Field Lab */,
        "Water Showcase 1: Ocean Coast (FFT + Clipmap)" => {
            t("lab.entry.water_showcase_1_ocean_coast") /* Water Showcase 1: Ocean Coast (FFT + Clipmap) */
        }
        "Water Showcase 2: River & Waterfall Cave" => {
            t("lab.entry.water_showcase_2_river_waterfall") /* Water Showcase 2: River & Waterfall Cave */
        }
        "Water Showcase 3: Night Canal SSR" => {
            t("lab.entry.water_showcase_3_night_canal") /* Water Showcase 3: Night Canal SSR */
        }
        "Anim Showcase" => t("lab.entry.anim_showcase") /* Anim Showcase */,
        "Curve & Spline Lab" => t("lab.entry.curve_spline_lab") /* Curve & Spline Lab */,
        "VFX & Contact Lab" => t("lab.entry.vfx_contact_lab") /* VFX & Contact Lab */,
        "Cinematics Studio Lab" => {
            t("lab.entry.cinematics_studio_lab") /* Cinematics Studio Lab */
        }
        "GAS Arena" => t("lab.entry.gas_arena") /* GAS Arena */,
        "Gameplay Arena" => t("lab.entry.gameplay_arena") /* Gameplay Arena */,
        "UI & Input Sandbox" => t("lab.entry.ui_input_sandbox") /* UI & Input Sandbox */,
        "Audio Showcase" => t("lab.entry.audio_showcase") /* Audio Showcase */,
        "Infra & Debug Lab" => t("lab.entry.infra_debug_lab") /* Infra & Debug Lab */,
        other => other,
    }
}

/// Actions emitted by the UE5 Top Menu Bar, Main Toolbar, or Command Palette.
#[derive(Default)]
pub struct MenuBarActions {
    pub commands: Vec<(EngineCommand, Option<String>)>,
    pub quick_save_scene: bool,
    pub new_scene_dialog: bool,
    pub new_empty_scene: bool,
    pub revert_scene: bool,
    pub close_scene: bool,
    pub open_file: Option<PathBuf>,
    pub import_3d_asset: Option<PathBuf>,
    pub export_3d_asset: Option<(PathBuf, Option<EntityId>, Option<AssetFormat>, GltfExportMode)>,
    pub save_ron: Option<PathBuf>,
    pub save_json: Option<PathBuf>,
    pub export_png_native: Option<PathBuf>,
    pub export_png_upscaled: Option<PathBuf>,
    pub switch_preset: Option<WorkspacePreset>,
    pub toggle_tab: Option<EditorTab>,
    pub focus_tab: Option<EditorTab>,
    pub save_layout: bool,
    pub reset_layout: bool,
    pub save_named_layout: Option<String>,
    pub load_named_layout: Option<String>,
    pub delete_named_layout: Option<String>,
    pub load_layout_file: Option<PathBuf>,
    pub export_layout_file: Option<PathBuf>,
    pub toggle_content_drawer: bool,
    pub toggle_log_drawer: bool,
    pub open_command_palette: bool,
    pub open_shortcuts_modal: bool,
    pub launch_external_harness: bool,
    pub duplicate_selected: bool,
    pub delete_selected: bool,
    pub rename_selected: bool,
    pub frame_selected: bool,
    pub init_export_presets: bool,
    pub run_build_target: Option<String>,
    pub reload_scripts: bool,
    pub regen_luau_stubs: bool,
    pub set_viewport_tool_tab: Option<ViewportToolTab>,
    pub set_play_tool: Option<PlayTool>,
    pub open_scene_uri: Option<String>,
    pub spawn_prefab_uri: Option<String>,
    pub open_in_viewer: Option<String>,
    pub status_message: Option<String>,
}

/// Read-only active scene metadata shown in the File menu (dirty indicator, revert/close eligibility).
#[derive(Copy, Clone, Debug, Default)]
pub struct ActiveSceneMenuInfo {
    pub dirty: bool,
    pub has_disk_path: bool,
    pub scene_closed: bool,
}

/// Draw the UE5-style Top Menu Bar (`File | Edit | Window | Tools | Build & Export | Labs | Help`).
#[allow(clippy::too_many_arguments)]
pub fn draw_menu_bar(
    ui: &mut egui::Ui,
    host: &EngineHost,
    dock_state: &DockState<EditorTab>,
    selected_entity: Option<EntityId>,
    active_scene_info: ActiveSceneMenuInfo,
    project_ui: &mut ProjectUiState,
    layout_ui: &mut LayoutMenuState,
    export_gltf_mode: &mut GltfExportMode,
    ipc_endpoint: &str,
    out: &mut MenuBarActions,
) {
    let is_playing = host.mode.is_playing();
    let project_root = host
        .project
        .vfs
        .project_root()
        .map(std::path::Path::to_path_buf);

    egui::menu::bar(ui, |ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        // ── Brand mark ──
        icons::draw_inline_icon(ui, 13.0, IconKind::Cube, theme::ACCENT_BLUE);
        ui.label(
            egui::RichText::new("SplaX")
                .strong()
                .size(12.5)
                .color(theme::TEXT_PRIMARY),
        );
        ui.separator();

        // ── FILE ──
        ui.menu_button(t("menu.file") /* File */, |ui| {
            ui.set_min_width(235.0);
            if ui
                .add_enabled(
                    !is_playing,
                    egui::Button::new(t("menu.new_scene") /* New Scene... */),
                )
                .clicked()
            {
                out.new_scene_dialog = true;
                ui.close_menu();
            }
            if ui
                .button(t("menu.open_scene_list") /* Open Scene List */)
                .clicked()
            {
                out.focus_tab = Some(EditorTab::SceneList);
                ui.close_menu();
            }
            if ui
                .button(t("menu.open_project_splax_project_ron") /* Open Project (splax.project.ron)... */)
                .clicked()
            {
                ui.close_menu();
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title(t("menu.open_splax_project_folder") /* Open SplaX Project Folder */)
                    .pick_folder()
                {
                    project_ui.pending_open_project = Some(dir);
                }
            }
            if ui
                .button(t("menu.open_scene_asset") /* Open Scene / Asset... */)
                .clicked()
            {
                ui.close_menu();
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(
                        t("menu.scenes_3d_3dgs_assets") /* Scenes, 3D & 3DGS Assets */,
                        &[
                            "ron", "json", "glb", "gltf", "obj", "stl", "skp", "vox", "spz",
                            "gsz", "ply", "splat", "bin",
                        ],
                    )
                    .pick_file()
                {
                    out.open_file = Some(p);
                }
            }

            ui.separator();

            let save_label = if active_scene_info.dirty {
                t("menu.save_scene_dirty_ctrl_s") /* Save Scene *   (Ctrl+S) */
            } else {
                t("menu.save_scene_ctrl_s") /* Save Scene   (Ctrl+S) */
            };
            if ui
                .add_enabled(!active_scene_info.scene_closed, egui::Button::new(save_label))
                .clicked()
            {
                out.quick_save_scene = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(
                    !active_scene_info.scene_closed,
                    egui::Button::new(t("menu.save_scene_as_ron") /* Save Scene As .ron... */),
                )
                .clicked()
            {
                ui.close_menu();
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name("scene.ron")
                    .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron"])
                    .save_file()
                {
                    out.save_ron = Some(p);
                }
            }
            if ui
                .add_enabled(
                    !active_scene_info.scene_closed,
                    egui::Button::new(t("menu.save_scene_as_json") /* Save Scene As .json... */),
                )
                .clicked()
            {
                ui.close_menu();
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name("scene.json")
                    .add_filter(t("menu.json_scene") /* JSON Scene */, &["json"])
                    .save_file()
                {
                    out.save_json = Some(p);
                }
            }
            if ui
                .add_enabled(
                    !is_playing && !active_scene_info.scene_closed && active_scene_info.has_disk_path,
                    egui::Button::new(t("menu.revert_scene_from_disk") /* Revert Scene from Disk */),
                )
                .clicked()
            {
                out.revert_scene = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(
                    !is_playing && !active_scene_info.scene_closed,
                    egui::Button::new(t("menu.close_scene") /* Close Scene */),
                )
                .clicked()
            {
                out.close_scene = true;
                ui.close_menu();
            }

            ui.separator();

            if ui
                .add_enabled(
                    !is_playing,
                    egui::Button::new(t("menu.import_3d_3dgs_asset") /* Import 3D / 3DGS Asset... */),
                )
                .clicked()
            {
                ui.close_menu();
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(
                        t("menu.n_3d_3dgs_assets") /* 3D & 3DGS Assets */,
                        &[
                            "glb", "gltf", "obj", "stl", "skp", "vox", "spz", "gsz", "ply",
                            "splat", "bin", "spxg2", "fbx",
                        ],
                    )
                    .pick_file()
                {
                    out.import_3d_asset = Some(p);
                }
            }

            ui.menu_button(t("menu.export_3d_3dgs") /* Export 3D / 3DGS */, |ui| {
                ui.set_min_width(250.0);
                ui.horizontal(|ui| {
                    ui.small(t("menu.default_glb") /* Default GLB: */);
                    ui.selectable_value(
                        export_gltf_mode,
                        GltfExportMode::TriangleMesh,
                        t("menu.mesh") /* Mesh */,
                    );
                    ui.selectable_value(
                        export_gltf_mode,
                        GltfExportMode::GaussianSplat,
                        "3DGS",
                    );
                    ui.selectable_value(
                        export_gltf_mode,
                        GltfExportMode::GaussianSplatSpz,
                        "SPZ",
                    );
                });
                ui.separator();
                let scene_name = host.state.world.meta.name.clone();
                let choices: &[(&str, AssetFormat, Option<GltfExportMode>, &str, &str)] = &[
                    (t("menu.export_spxg_v2") /* SplaX SPXG v2 Streamable (.spxg2) */, AssetFormat::SpxgV2, None, "spxg2", "SPXG v2 (.spxg2)"),
                    (t("menu.export_glb_surface_nets") /* glTF Binary — Surface Nets Watertight Mesh (.glb) */, AssetFormat::Glb, Some(GltfExportMode::SurfaceNetsMesh), "glb", "glTF Binary (.glb)"),
                    (t("menu.export_glb_triangle_mesh") /* glTF Binary — Triangle Mesh (.glb) */, AssetFormat::Glb, Some(GltfExportMode::TriangleMesh), "glb", "glTF Binary (.glb)"),
                    (t("menu.export_glb_khr_gs") /* glTF Binary — KHR_gaussian_splatting (.glb) */, AssetFormat::Glb, Some(GltfExportMode::GaussianSplat), "glb", "glTF Binary (.glb)"),
                    (t("menu.export_glb_khr_gs_spz") /* glTF Binary — KHR_gs + SPZ v3 (.glb) */, AssetFormat::Glb, Some(GltfExportMode::GaussianSplatSpz), "glb", "glTF Binary (.glb)"),
                    (t("menu.export_spz_v3") /* Niantic SPZ v3 (.spz) */, AssetFormat::Spz, None, "spz", "Niantic SPZ (.spz)"),
                    (t("menu.export_compressed_ply") /* PlayCanvas Compressed PLY (.compressed.ply) */, AssetFormat::CompressedPly, None, "compressed.ply", "Compressed PLY (.compressed.ply)"),
                    (t("menu.export_standard_ply") /* Standard 3DGS PLY (.ply) */, AssetFormat::Ply, None, "ply", "3DGS PLY (.ply)"),
                    (t("menu.export_dot_splat") /* Antimatter15 Splat (.splat) */, AssetFormat::DotSplat, None, "splat", "Splat (.splat)"),
                    (t("menu.export_obj") /* Wavefront OBJ (.obj) */, AssetFormat::Obj, None, "obj", "Wavefront OBJ (.obj)"),
                    (t("menu.export_stl") /* STL Triangle Mesh (.stl) */, AssetFormat::Stl, None, "stl", "Binary STL (.stl)"),
                    (t("menu.export_vox") /* MagicaVoxel VOX (.vox) */, AssetFormat::Vox, None, "vox", "MagicaVoxel (.vox)"),
                    (t("menu.export_gltf_json") /* glTF JSON (.gltf) */, AssetFormat::Gltf, None, "gltf", "glTF JSON (.gltf)"),
                    (t("menu.export_ink_raw") /* SplaX / Ink Raw (.bin) */, AssetFormat::InkRaw, None, "bin", "Raw 64B (.bin)"),
                ];
                for &(label, fmt, gmode, ext, filter_label) in choices {
                    if ui.button(label).clicked() {
                        ui.close_menu();
                        let primary_ext = ext.rsplit('.').next().unwrap_or(ext);
                        if let Some(p) = rfd::FileDialog::new()
                            .set_file_name(format!("{scene_name}.{ext}"))
                            .add_filter(filter_label, &[primary_ext])
                            .save_file()
                        {
                            out.export_3d_asset = Some((
                                p,
                                None,
                                Some(fmt),
                                gmode.unwrap_or(*export_gltf_mode),
                            ));
                        }
                    }
                }
            });

            ui.menu_button(t("menu.export_viewport_png") /* Export Viewport PNG */, |ui| {
                if ui
                    .button(t("menu.n_1_1_native_virtual_png") /* 1:1 Native Virtual PNG... */)
                    .clicked()
                {
                    ui.close_menu();
                    if let Some(p) = rfd::FileDialog::new()
                        .set_file_name("render_native.png")
                        .add_filter(t("menu.png_image") /* PNG Image */, &["png"])
                        .save_file()
                    {
                        out.export_png_native = Some(p);
                    }
                }
                if ui
                    .button(t("menu.upscaled_pixel_art_png") /* Upscaled Pixel-Art PNG... */)
                    .clicked()
                {
                    ui.close_menu();
                    if let Some(p) = rfd::FileDialog::new()
                        .set_file_name("render_upscaled.png")
                        .add_filter(t("menu.png_image") /* PNG Image */, &["png"])
                        .save_file()
                    {
                        out.export_png_upscaled = Some(p);
                    }
                }
            });

            ui.separator();
            if ui
                .button(t("menu.project_settings") /* Project Settings... */)
                .clicked()
            {
                project_ui.show_settings_modal = true;
                ui.close_menu();
            }
        });

        // ── EDIT ──
        ui.menu_button(t("menu.edit") /* Edit */, |ui| {
            ui.set_min_width(210.0);
            if ui
                .add_enabled(
                    host.bus.can_undo(),
                    egui::Button::new(t("menu.undo_ctrl_z") /* Undo   (Ctrl+Z) */),
                )
                .clicked()
            {
                out.commands.push((EngineCommand::Undo { steps: 1 }, None));
                ui.close_menu();
            }
            if ui
                .add_enabled(
                    host.bus.can_redo(),
                    egui::Button::new(t("menu.redo_ctrl_y") /* Redo   (Ctrl+Y) */),
                )
                .clicked()
            {
                out.commands.push((EngineCommand::Redo { steps: 1 }, None));
                ui.close_menu();
            }
            ui.separator();
            let has_sel = selected_entity.is_some();
            if ui
                .add_enabled(
                    has_sel && !is_playing,
                    egui::Button::new(t("menu.duplicate_selected_ctrl_d") /* Duplicate Selected   (Ctrl+D) */),
                )
                .clicked()
            {
                out.duplicate_selected = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(
                    has_sel && !is_playing,
                    egui::Button::new(t("menu.rename_selected_f2") /* Rename Selected   (F2) */),
                )
                .clicked()
            {
                out.rename_selected = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(
                    has_sel && !is_playing,
                    egui::Button::new(t("menu.delete_selected_del") /* Delete Selected   (Del) */),
                )
                .clicked()
            {
                out.delete_selected = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(
                    has_sel,
                    egui::Button::new(t("menu.focus_selected_f") /* Focus Selected   (F) */),
                )
                .clicked()
            {
                out.frame_selected = true;
                ui.close_menu();
            }
            ui.separator();
            ui.menu_button(t("menu.interface_language") /* Interface Language */, |ui| {
                if let Some(new_lang) = draw_language_menu_items(ui, project_root.as_deref()) {
                    out.status_message = Some(
                        tf("project.interface_language_switched_native_label", &[("native_label", &new_lang.native_label())]) /* Interface language switched to: {native_label} */,
                    );
                }
            });
            if ui
                .button(t("menu.project_settings") /* Project Settings... */)
                .clicked()
            {
                project_ui.show_settings_modal = true;
                ui.close_menu();
            }
        });

        // ── WINDOW ──
        ui.menu_button(t("menu.window") /* Window */, |ui| {
            ui.set_min_width(235.0);
            ui.menu_button(t("menu.workspace_presets") /* Workspace Presets */, |ui| {
                ui.set_min_width(230.0);
                for &preset in WorkspacePreset::ALL {
                    if ui
                        .button(preset.label())
                        .on_hover_text(preset.description())
                        .clicked()
                    {
                        out.switch_preset = Some(preset);
                        ui.close_menu();
                    }
                }
            });

            ui.separator();

            for &group in EditorTab::MENU_GROUPS {
                ui.label(
                    egui::RichText::new(EditorTab::menu_group_label(group))
                        .size(10.5)
                        .strong()
                        .color(theme::TEXT_MUTED),
                );
                for &tab in EditorTab::ALL {
                    if tab.menu_group() != group || tab == EditorTab::Viewport {
                        continue;
                    }
                    let open = is_tab_open(dock_state, tab);
                    let mut checked = open;
                    if ui.checkbox(&mut checked, tab.title()).clicked() {
                        out.toggle_tab = Some(tab);
                        ui.close_menu();
                    }
                }
                ui.add_space(2.0);
            }

            ui.separator();
            if ui
                .button(t("menu.content_drawer_ctrl_space") /* Content Drawer   (Ctrl+Space) */)
                .clicked()
            {
                out.toggle_content_drawer = true;
                ui.close_menu();
            }
            if ui
                .button(t("menu.output_log_drawer") /* Output Log Drawer */)
                .clicked()
            {
                out.toggle_log_drawer = true;
                ui.close_menu();
            }
        });

        // ── TOOLS ──
        ui.menu_button(t("menu.tools") /* Tools */, |ui| {
            ui.set_min_width(230.0);
            if ui
                .button(t("menu.command_palette_ctrl_p") /* Command Palette...   (Ctrl+P) */)
                .clicked()
            {
                out.open_command_palette = true;
                ui.close_menu();
            }
            if ui
                .button(t("menu.launch_agent_harness_external_window") /* Launch Agent Harness (External Window)... */)
                .on_hover_text(t("menu.open_standalone_splax_harness_unreal_canvas") /* Open standalone `splax-harness` Unreal-Canvas Workflow & Live Monitor window attached to this Studio */)
                .clicked()
            {
                out.launch_external_harness = true;
                ui.close_menu();
            }
            ui.separator();
            if ui
                .button(t("menu.regenerate_luau_type_stubs_d_luau") /* Regenerate Luau Type Stubs (.d.luau) */)
                .clicked()
            {
                out.regen_luau_stubs = true;
                ui.close_menu();
            }
            if ui
                .button(t("menu.reload_scripts") /* Reload Scripts */)
                .clicked()
            {
                out.reload_scripts = true;
                ui.close_menu();
            }
            ui.separator();
            if ui
                .button(t("menu.open_place_actors_panel") /* Open Place Actors Panel */)
                .clicked()
            {
                out.focus_tab = Some(EditorTab::PlaceActors);
                ui.close_menu();
            }
            if ui
                .button(t("menu.open_content_browser_tab") /* Open Content Browser Tab */)
                .clicked()
            {
                out.focus_tab = Some(EditorTab::ContentBrowser);
                ui.close_menu();
            }
        });

        // ── BUILD & EXPORT ──
        ui.menu_button(t("menu.build_export") /* Build & Export */, |ui| {
            ui.set_min_width(240.0);
            if ui
                .button(t("menu.pack_shipping_splaxpak") /* Pack Shipping .splaxpak... */)
                .clicked()
            {
                ui.close_menu();
                if let Some(out_path) = rfd::FileDialog::new()
                    .set_title(t("menu.pack_shipping_splaxpak_title") /* Pack Shipping .splaxpak */)
                    .add_filter(t("menu.splax_pak") /* SplaX Pak */, &["splaxpak"])
                    .set_file_name("game.splaxpak")
                    .save_file()
                {
                    project_ui.pending_pack_out = Some(out_path);
                }
            }
            if ui
                .button(t("menu.initialize_export_presets_ron") /* Initialize export_presets.ron */)
                .clicked()
            {
                out.init_export_presets = true;
                ui.close_menu();
            }
            ui.separator();
            ui.label(
                egui::RichText::new(t("menu.quick_export_via_splax_build") /* Quick Export via `splax build` */)
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            for (label, target) in [
                (t("menu.export_webgpu_browser_target_web") /* Export WebGPU (Browser)     --target web */, "web"),
                (t("menu.export_xiaohongshu_minitool_target_xhs") /* Export Xiaohongshu MiniTool --target xhs-minitool */, "xhs-minitool"),
                (t("menu.export_bilibili_minigame_target_bilibili") /* Export Bilibili MiniGame    --target bilibili-minigame */, "bilibili-minigame"),
                (t("menu.export_bilibili_h5_live_target") /* Export Bilibili H5 / Live   --target bilibili-h5 */, "bilibili-h5"),
                (t("menu.export_windows_desktop_target_windows") /* Export Windows Desktop      --target windows */, "windows"),
                (t("menu.export_windows_single_exe_target") /* Export Windows Single-Exe   --target windows-single */, "windows-single"),
                (t("menu.export_linux_desktop_target_linux") /* Export Linux Desktop        --target linux */, "linux"),
                (t("menu.export_macos_app_target_macos") /* Export macOS (.app)         --target macos */, "macos"),
                (t("menu.export_android_gradle_target_android") /* Export Android (Gradle)     --target android */, "android"),
                (t("menu.export_ios_xcodegen_target_ios") /* Export iOS (XcodeGen)       --target ios */, "ios"),
            ] {
                if ui.button(label).clicked() {
                    out.run_build_target = Some(target.to_string());
                    ui.close_menu();
                }
            }
        });

        // ── LABS ──
        let lab_count: usize = MODULE_LAB_GROUPS.iter().map(|(_, items)| items.len()).sum();
        ui.menu_button(tf("menu.labs_lab_count", &[("lab_count", &lab_count)]) /* Labs ({lab_count}) */, |ui| {
            ui.set_min_width(230.0);
            for (group_name, items) in MODULE_LAB_GROUPS {
                ui.menu_button(lab_group_label(group_name), |ui| {
                    ui.set_min_width(230.0);
                    for &(label, target) in *items {
                        if ui.button(lab_entry_label(label)).clicked() {
                            match target {
                                LabTarget::Preset(id) => {
                                    out.commands.push((
                                        EngineCommand::LoadPreset {
                                            name: id.to_string(),
                                        },
                                        None,
                                    ));
                                }
                                LabTarget::SceneUri(uri) => {
                                    out.open_scene_uri = Some(uri.to_string());
                                }
                            }
                            ui.close_menu();
                        }
                    }
                });
            }
        });

        // ── HELP ──
        ui.menu_button(t("menu.help") /* Help */, |ui| {
            if ui
                .button(t("menu.keyboard_shortcuts") /* Keyboard Shortcuts... */)
                .clicked()
            {
                out.open_shortcuts_modal = true;
                ui.close_menu();
            }
        });

        // Right-aligned Language Toggle + Window Layout Save/Load Menu + IPC endpoint + Project name
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(new_lang) = draw_compact_language_toggle(ui, project_root.as_deref()) {
                out.status_message = Some(
                    tf("project.interface_language_switched_native_label", &[("native_label", &new_lang.native_label())]) /* Interface language switched to: {native_label} */,
                );
            }
            ui.separator();
            layout_ui.ensure_scanned(project_root.as_deref());
            let layout_btn_text = if let Some(ref active) = layout_ui.active_layout_name {
                tf("menu.layout_active", &[("name", active)]) /* Layout: {name} */
            } else {
                (t("menu.layout") /* Layout */).to_string()
            };
            ui.menu_button(
                egui::RichText::new(format!("{layout_btn_text} v"))
                    .size(11.5)
                    .strong()
                    .color(theme::TEXT_PRIMARY),
                |ui| {
                    ui.set_min_width(250.0);

                    if ui
                        .button(t("menu.save_current_layout") /* Save Current Layout */)
                        .clicked()
                    {
                        out.save_layout = true;
                        ui.close_menu();
                    }

                    // Inline Save Named Layout row
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut layout_ui.save_name_draft)
                                .hint_text(t("menu.new_layout_name_hint") /* New layout name... */)
                                .desired_width(155.0),
                        );
                        let enter_pressed = resp.lost_focus()
                            && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let can_save = !layout_ui.save_name_draft.trim().is_empty();
                        if ui
                            .add_enabled(
                                can_save,
                                egui::Button::new(t("menu.save_as") /* Save As */),
                            )
                            .clicked()
                            || (enter_pressed && can_save)
                        {
                            let name = layout_ui.save_name_draft.trim().to_string();
                            layout_ui.save_name_draft.clear();
                            out.save_named_layout = Some(name);
                            ui.close_menu();
                        }
                    });

                    ui.separator();
                    ui.label(
                        egui::RichText::new(t("menu.saved_layouts") /* Saved Layouts */)
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                    if layout_ui.saved_layouts_cache.is_empty() {
                        ui.label(
                            egui::RichText::new(t("menu.no_saved_layouts_yet") /* No saved layouts yet */)
                                .size(11.0)
                                .italics()
                                .color(theme::TEXT_MUTED),
                        );
                    } else {
                        let names = layout_ui.saved_layouts_cache.clone();
                        for name in names {
                            let is_active =
                                layout_ui.active_layout_name.as_deref() == Some(name.as_str());
                            ui.horizontal(|ui| {
                                let label = if is_active {
                                    format!("* {name}")
                                } else {
                                    format!("  {name}")
                                };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(label).color(if is_active {
                                                theme::ACCENT_BLUE
                                            } else {
                                                theme::TEXT_PRIMARY
                                            }),
                                        )
                                        .min_size(egui::vec2(196.0, 20.0))
                                        .frame(false),
                                    )
                                    .clicked()
                                {
                                    out.load_named_layout = Some(name.clone());
                                    ui.close_menu();
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if icons::small_icon_button(
                                            ui,
                                            IconKind::Trash,
                                            theme::TEXT_MUTED,
                                            18.0,
                                        )
                                        .on_hover_text(t("menu.delete_saved_layout") /* Delete this saved layout */)
                                        .clicked()
                                        {
                                            out.delete_named_layout = Some(name.clone());
                                        }
                                    },
                                );
                            });
                        }
                    }

                    ui.separator();
                    if ui
                        .button(t("menu.load_layout_from_file") /* Load Layout from File... */)
                        .clicked()
                    {
                        ui.close_menu();
                        let mut dlg = rfd::FileDialog::new()
                            .add_filter(t("menu.splax_layout_ron") /* SplaX Layout (.ron) */, &["ron"]);
                        if let Some(dir) = named_layouts_dir(project_root.as_deref()) {
                            if dir.is_dir() {
                                dlg = dlg.set_directory(dir);
                            }
                        }
                        if let Some(p) = dlg.pick_file() {
                            out.load_layout_file = Some(p);
                        }
                    }
                    if ui
                        .button(t("menu.export_layout_to_file") /* Export Layout to File... */)
                        .clicked()
                    {
                        ui.close_menu();
                        let mut dlg = rfd::FileDialog::new()
                            .set_file_name("studio_layout.ron")
                            .add_filter(t("menu.splax_layout_ron") /* SplaX Layout (.ron) */, &["ron"]);
                        if let Some(dir) = named_layouts_dir(project_root.as_deref()) {
                            if dir.is_dir() {
                                dlg = dlg.set_directory(dir);
                            }
                        }
                        if let Some(p) = dlg.save_file() {
                            out.export_layout_file = Some(p);
                        }
                    }

                    ui.separator();
                    ui.menu_button(t("menu.builtin_presets") /* Built-in Presets */, |ui| {
                        ui.set_min_width(210.0);
                        for &preset in WorkspacePreset::ALL {
                            if ui
                                .button(preset.label())
                                .on_hover_text(preset.description())
                                .clicked()
                            {
                                out.switch_preset = Some(preset);
                                ui.close_menu();
                            }
                        }
                    });
                    if ui
                        .button(t("menu.reset_to_default_layout") /* Reset to Default Layout */)
                        .clicked()
                    {
                        out.reset_layout = true;
                        ui.close_menu();
                    }
                },
            );
            icons::draw_inline_icon(ui, 12.0, IconKind::Grid, theme::ACCENT_BLUE);
            ui.separator();
            if !ipc_endpoint.is_empty() {
                ui.label(
                    egui::RichText::new(format!("IPC {ipc_endpoint}"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.separator();
            }
            ui.label(
                egui::RichText::new(&host.project.manifest.name)
                    .size(11.0)
                    .color(theme::TEXT_SECONDARY),
            );
        });
    });
}

/// Draw the UE5-style Main Toolbar directly below the menu bar.
pub fn draw_main_toolbar(
    ui: &mut egui::Ui,
    host: &EngineHost,
    play_tool: PlayTool,
    project_ui: &mut ProjectUiState,
    out: &mut MenuBarActions,
) {
    let mode = host.mode;
    let is_playing = mode.is_playing();

    // Subtle 2px Play/Pause status strip along the top edge of the toolbar
    let top_rect = ui.available_rect_before_wrap();
    if mode == (EngineMode::Play { paused: false }) {
        ui.painter().rect_filled(
            egui::Rect::from_min_size(top_rect.min, egui::vec2(top_rect.width(), 2.0)),
            egui::CornerRadius::ZERO,
            theme::PLAY_GREEN,
        );
    } else if mode == (EngineMode::Play { paused: true }) {
        ui.painter().rect_filled(
            egui::Rect::from_min_size(top_rect.min, egui::vec2(top_rect.width(), 2.0)),
            egui::CornerRadius::ZERO,
            theme::PAUSE_AMBER,
        );
    }

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;

        // ── Left Group: Undo / Redo ──
        ui.add_enabled_ui(host.bus.can_undo(), |ui| {
            if icons::small_icon_button(ui, IconKind::Undo, theme::TEXT_PRIMARY, 22.0)
                .on_hover_text(t("toolbar.undo_ctrl_z") /* Undo (Ctrl+Z) */)
                .clicked()
            {
                out.commands.push((EngineCommand::Undo { steps: 1 }, None));
            }
        });
        ui.add_enabled_ui(host.bus.can_redo(), |ui| {
            if icons::small_icon_button(ui, IconKind::Redo, theme::TEXT_PRIMARY, 22.0)
                .on_hover_text(t("toolbar.redo_ctrl_y") /* Redo (Ctrl+Y) */)
                .clicked()
            {
                out.commands.push((EngineCommand::Redo { steps: 1 }, None));
            }
        });

        // Keep Play / Pause / Step / Stop anchored near their original horizontal slot
        // instead of collapsing to the far left after streamlining the toolbar.
        let keep_slot_space = (ui.available_width() - 540.0).clamp(12.0, 200.0);
        ui.add_space(keep_slot_space);
        ui.separator();

        // ── Center Group: Play / Pause / Step / Stop (+ Play Tools) ──
        let play_active = mode == EngineMode::Play { paused: false };
        if icons::icon_label_button(
            ui,
            IconKind::Play,
            if play_active {
                theme::PLAY_GREEN
            } else {
                egui::Color32::from_rgb(95, 210, 125)
            },
            t("toolbar.play") /* Play */,
            play_active,
        )
        .on_hover_text(t("toolbar.play_in_viewport") /* Play in Viewport */)
        .clicked()
        {
            out.commands.push((
                EngineCommand::SetSimControl {
                    control: SimControl::Play,
                },
                None,
            ));
        }

        let pause_active = mode == EngineMode::Play { paused: true };
        if icons::icon_label_button(
            ui,
            IconKind::Pause,
            if pause_active {
                theme::PAUSE_AMBER
            } else {
                theme::TEXT_SECONDARY
            },
            t("toolbar.pause") /* Pause */,
            pause_active,
        )
        .on_hover_text(t("toolbar.pause_simulation") /* Pause Simulation */)
        .clicked()
        {
            out.commands.push((
                EngineCommand::SetSimControl {
                    control: SimControl::Pause,
                },
                None,
            ));
        }

        if icons::icon_label_button(
            ui,
            IconKind::Step,
            theme::TEXT_SECONDARY,
            t("toolbar.step") /* Step */,
            false,
        )
        .on_hover_text(t("toolbar.step_1_simulation_frame") /* Step 1 Simulation Frame */)
        .clicked()
        {
            out.commands.push((
                EngineCommand::StepSim {
                    frames: 1,
                    dt: None,
                },
                None,
            ));
        }

        ui.add_enabled_ui(is_playing, |ui| {
            if icons::icon_label_button(
                ui,
                IconKind::Stop,
                if is_playing {
                    theme::ERROR_RED
                } else {
                    theme::TEXT_MUTED
                },
                t("toolbar.stop") /* Stop */,
                false,
            )
            .on_hover_text(t("toolbar.stop_restore_edit_snapshot") /* Stop & Restore Edit Snapshot */)
            .clicked()
            {
                out.commands.push((
                    EngineCommand::SetSimControl {
                        control: SimControl::Stop,
                    },
                    None,
                ));
            }
        });

        if is_playing {
            ui.separator();
            for tool in [
                PlayTool::OrbitPick,
                PlayTool::RadialBlast,
                PlayTool::ThrowElastic,
                PlayTool::ThrowRigid,
            ] {
                let (ic, col) = match tool {
                    PlayTool::OrbitPick => (IconKind::Select, theme::ACCENT_BLUE),
                    PlayTool::RadialBlast => (IconKind::Destruct, theme::CAT_VFX),
                    PlayTool::ThrowElastic => (IconKind::Physics, theme::CAT_PHYSICS),
                    PlayTool::ThrowRigid => (IconKind::Cube, theme::CAT_MESH),
                };
                if icons::icon_label_button(ui, ic, col, tool.label(), play_tool == tool).clicked()
                {
                    out.set_play_tool = Some(tool);
                }
            }
        }

        // ── Right Group: Settings + Performance Pill ──
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icons::icon_label_button(
                ui,
                IconKind::Settings,
                theme::TEXT_SECONDARY,
                t("toolbar.settings") /* Settings */,
                project_ui.show_settings_modal,
            )
            .on_hover_text(t("toolbar.project_export_settings") /* Project & Export Settings */)
            .clicked()
            {
                project_ui.show_settings_modal = true;
            }

            {
                let (eff_scope, _) = host.effective_agent_scope();
                let scope_col = match eff_scope {
                    engine_command::CapabilityScope::ReadOnly => theme::ERROR_RED,
                    engine_command::CapabilityScope::GradingAuthor => egui::Color32::from_rgb(235, 130, 220),
                    engine_command::CapabilityScope::LightingAuthor => egui::Color32::from_rgb(95, 205, 240),
                    engine_command::CapabilityScope::SceneAuthor => theme::PAUSE_AMBER,
                    engine_command::CapabilityScope::ScriptAuthor => egui::Color32::from_rgb(185, 145, 250),
                    engine_command::CapabilityScope::FullControl => theme::PLAY_GREEN,
                };
                if icons::icon_label_button(
                    ui,
                    IconKind::Sequence,
                    scope_col,
                    t("toolbar.harness") /* Harness */,
                    false,
                )
                .on_hover_text(tf("toolbar.launch_external_agent_harness_scope", &[("scope", &eff_scope.label())]) /* Launch External Agent Harness Window (`splax-harness`)\nEffective Agent Scope: {scope} */)
                .clicked()
                {
                    out.launch_external_harness = true;
                }
            }

            if icons::small_icon_button(ui, IconKind::Search, theme::TEXT_SECONDARY, 22.0)
                .on_hover_text(t("toolbar.command_palette_ctrl_p") /* Command Palette (Ctrl+P) */)
                .clicked()
            {
                out.open_command_palette = true;
            }

            ui.separator();

            let (vw, vh) = host.renderer.virtual_size();
            let fps_color = if host.fps_smooth >= 55.0 {
                theme::PLAY_GREEN
            } else if host.fps_smooth >= 28.0 {
                theme::PAUSE_AMBER
            } else {
                theme::ERROR_RED
            };
            ui.label(
                egui::RichText::new(tf(
                    "toolbar.splats_vw_vh_px",
                    &[
                        ("count", &host.pool.splat_count),
                        ("vw", &vw),
                        ("vh", &vh),
                        ("px", &host.state.settings.effective_pixel_scale()),
                    ],
                ) /* {count} splats · {vw}x{vh} ({px}x) */)
                .size(11.0)
                .color(theme::TEXT_MUTED),
            );
            ui.label(
                egui::RichText::new(format!(
                    "{:.0} FPS ({:.1} ms)",
                    host.fps_smooth, host.frame_ms
                ))
                .size(11.0)
                .strong()
                .color(fps_color),
            );
        });
    });
}

/// Spawn `splax build --target <target> --json` on a background thread and stream output to `LogHub`.
pub fn spawn_background_splax_build(project_root: Option<PathBuf>, target: String) {
    let hub = engine_debug::global_log_hub();
    let log_build = |level: engine_debug::LogLevel, msg: String| {
        hub.push_structured(
            level,
            engine_debug::LogCategory::Engine,
            None,
            "build",
            msg,
            None,
            None,
            None,
        );
    };
    log_build(
        engine_debug::LogLevel::Info,
        format!("Starting `splax build --target {target}`..."),
    );

    std::thread::spawn(move || {
        let splax_exe = locate_splax_cli_binary();
        let mut cmd = std::process::Command::new(&splax_exe);
        cmd.arg("build").arg("--target").arg(&target).arg("--json");
        if let Some(ref root) = project_root {
            cmd.arg("--project").arg(root);
        }
        let push = |level: engine_debug::LogLevel, msg: String| {
            hub.push_structured(
                level,
                engine_debug::LogCategory::Engine,
                None,
                "build",
                msg,
                None,
                None,
                None,
            );
        };
        match cmd.output() {
            Ok(output) => {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                for line in stdout.lines().filter(|l| !l.trim().is_empty()) {
                    push(engine_debug::LogLevel::Info, line.to_string());
                }
                for line in stderr.lines().filter(|l| !l.trim().is_empty()) {
                    push(
                        if output.status.success() {
                            engine_debug::LogLevel::Warn
                        } else {
                            engine_debug::LogLevel::Error
                        },
                        line.to_string(),
                    );
                }
                if output.status.success() {
                    push(
                        engine_debug::LogLevel::Info,
                        format!("Build target `{target}` completed successfully."),
                    );
                } else {
                    push(
                        engine_debug::LogLevel::Error,
                        format!(
                            "Build target `{target}` exited with status {:?}.",
                            output.status.code()
                        ),
                    );
                }
            }
            Err(err) => {
                push(
                    engine_debug::LogLevel::Error,
                    format!(
                        "Failed to invoke `{}`: {err}. Ensure `splax` CLI is built alongside `splax-studio`.",
                        splax_exe.display()
                    ),
                );
            }
        }
    });
}

fn locate_splax_cli_binary() -> PathBuf {
    let exe_name = if cfg!(windows) { "splax.exe" } else { "splax" };
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            let sibling = dir.join(exe_name);
            if sibling.is_file() {
                return sibling;
            }
        }
    }
    PathBuf::from(exe_name)
}

/// Draw the `Ctrl+P` Command Palette overlay searching Tabs, Presets, Actors, Labs, and Assets.
pub fn draw_command_palette(
    ctx: &egui::Context,
    open: &mut bool,
    query: &mut String,
    host: &EngineHost,
    content_browser: &ContentBrowserState,
    selected_entity: Option<EntityId>,
    out: &mut MenuBarActions,
) {
    if !*open {
        return;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        *open = false;
        query.clear();
        return;
    }

    let mut close_now = false;
    let project_root = host
        .project
        .vfs
        .project_root()
        .map(std::path::Path::to_path_buf);
    egui::Window::new(t("palette_cmd.command_palette") /* Command Palette */)
        .id(egui::Id::new("splax_command_palette"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 72.0))
        .fixed_size(egui::vec2(460.0, 360.0))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                icons::draw_inline_icon(ui, 14.0, IconKind::Search, theme::ACCENT_BLUE);
                let resp = ui.add(
                    egui::TextEdit::singleline(query)
                        .hint_text(t("palette_cmd.type_search_panels_workspaces_actors") /* Type to search Panels, Workspaces, Actors, Labs, or Assets... */)
                        .desired_width(390.0),
                );
                resp.request_focus();
                if ui
                    .small_button("x")
                    .on_hover_text(t("palette_cmd.close_esc") /* Close (Esc) */)
                    .clicked()
                {
                    close_now = true;
                }
            });
            ui.separator();

            let q = query.trim().to_lowercase();
            let is_playing = host.mode.is_playing();
            let entity_count = host.state.world.entity_count();

            egui::ScrollArea::vertical().max_height(310.0).show(ui, |ui| {
                let mut shown = 0usize;

                // 0. Quick Language Switch commands
                for (lang, kw) in [
                    (UiLanguage::ZhCn, "language chinese zh 中文 简体中文 语言"),
                    (UiLanguage::EnUs, "language english en 英文 语言"),
                ] {
                    if q.is_empty() || kw.contains(&q) {
                        shown += 1;
                        let lbl = tf("palette_cmd.switch_language", &[("lang", &lang.native_label())]) /* [Language]  Switch to {lang} */;
                        if ui.selectable_label(false, lbl).clicked() {
                            let _ = set_and_save_language(lang, project_root.as_deref());
                            out.status_message = Some(
                                tf("project.interface_language_switched_native_label", &[("native_label", &lang.native_label())]) /* Interface language switched to: {native_label} */,
                            );
                            close_now = true;
                        }
                    }
                }

                // 1. Workspace Presets
                for &preset in WorkspacePreset::ALL {
                    if !q.is_empty()
                        && !preset.label().to_lowercase().contains(&q)
                        && !"workspace 工作区".contains(&q)
                    {
                        continue;
                    }
                    shown += 1;
                    if ui
                        .selectable_label(
                            false,
                            tf("palette_cmd.workspace_item", &[("label", &preset.label())]) /* [Workspace]  {label} */,
                        )
                        .clicked()
                    {
                        out.switch_preset = Some(preset);
                        close_now = true;
                    }
                }

                // 2. Editor Panels
                for &tab in EditorTab::ALL {
                    if !q.is_empty()
                        && !tab.title().to_lowercase().contains(&q)
                        && !"panel 面板".contains(&q)
                    {
                        continue;
                    }
                    shown += 1;
                    if ui
                        .selectable_label(
                            false,
                            tf("palette_cmd.panel_item", &[("title", &tab.title())]) /* [Panel]  {title} */,
                        )
                        .clicked()
                    {
                        out.focus_tab = Some(tab);
                        close_now = true;
                    }
                }

                // 3. Actors (when Edit mode)
                if !is_playing {
                    for tpl in actor_catalog() {
                        if !q.is_empty() && !tpl.matches_query(&q) {
                            continue;
                        }
                        shown += 1;
                        if ui
                            .selectable_label(
                                false,
                                tf("palette_cmd.spawn_actor_item", &[("label", &tpl.display_label())]) /* [Spawn Actor]  {label} */,
                            )
                            .clicked()
                        {
                            out.commands.push((
                                EngineCommand::SpawnEntity {
                                    blueprint: (tpl.build)(entity_count, selected_entity),
                                },
                                None,
                            ));
                            close_now = true;
                        }
                    }
                }

                // 4. Module Labs
                for (_, items) in MODULE_LAB_GROUPS {
                    for &(label, target) in *items {
                        let loc = lab_entry_label(label);
                        if !q.is_empty()
                            && !loc.to_lowercase().contains(&q)
                            && !label.to_ascii_lowercase().contains(&q)
                            && !target.search_key().to_ascii_lowercase().contains(&q)
                        {
                            continue;
                        }
                        shown += 1;
                        if ui
                            .selectable_label(
                                false,
                                tf("palette_cmd.lab_item", &[("label", &loc)]) /* [Lab]  {label} */,
                            )
                            .clicked()
                        {
                            match target {
                                LabTarget::Preset(id) => {
                                    out.commands.push((
                                        EngineCommand::LoadPreset {
                                            name: id.to_string(),
                                        },
                                        None,
                                    ));
                                }
                                LabTarget::SceneUri(uri) => {
                                    out.open_scene_uri = Some(uri.to_string());
                                }
                            }
                            close_now = true;
                        }
                    }
                }

                // 5. Project Assets (scenes, docs & prefabs)
                for asset in content_browser.snapshot.files_by_dir.values().flatten() {
                    let uri = format!("res://{}", asset.rel_path);
                    if !q.is_empty() && !uri.to_ascii_lowercase().contains(&q) {
                        continue;
                    }
                    match asset.kind {
                        crate::content_browser::AssetKind::Scene => {
                            shown += 1;
                            if ui
                                .selectable_label(
                                    false,
                                    tf("palette_cmd.scene_item", &[("uri", &uri)]) /* [Scene]  {uri} */,
                                )
                                .clicked()
                            {
                                out.open_scene_uri = Some(uri);
                                close_now = true;
                            }
                        }
                        crate::content_browser::AssetKind::Doc => {
                            shown += 1;
                            if ui
                                .selectable_label(
                                    false,
                                    tf("palette_cmd.doc_item", &[("uri", &uri)]) /* [Doc]  {uri} */,
                                )
                                .clicked()
                            {
                                out.open_in_viewer = Some(asset.rel_path.clone());
                                close_now = true;
                            }
                        }
                        crate::content_browser::AssetKind::Prefab if !is_playing => {
                            shown += 1;
                            if ui
                                .selectable_label(
                                    false,
                                    tf("palette_cmd.prefab_item", &[("uri", &uri)]) /* [Prefab]  {uri} */,
                                )
                                .clicked()
                            {
                                out.spawn_prefab_uri = Some(uri);
                                close_now = true;
                            }
                        }
                        _ => {}
                    }
                    if shown > 80 {
                        break;
                    }
                }

                if shown == 0 {
                    ui.weak(t("palette_cmd.no_matching_commands_actors_labs") /* No matching commands, actors, labs, or assets. */);
                }
            });
        });

    if close_now {
        *open = false;
        query.clear();
    }
}

/// Draw the Keyboard Shortcuts reference modal.
pub fn draw_shortcuts_modal(ctx: &egui::Context, open: &mut bool) {
    if !*open {
        return;
    }
    egui::Window::new(t("shortcuts.keyboard_shortcuts") /* Keyboard Shortcuts */)
        .id(egui::Id::new("splax_shortcuts_modal"))
        .open(open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            egui::Grid::new("studio_shortcuts_grid")
                .striped(true)
                .spacing([18.0, 6.0])
                .show(ui, |ui| {
                    for (key, desc) in [
                        ("F5", t("shortcuts.f5_play_stop_runtime") /* Play / Stop in RunTime Window */),
                        ("Ctrl + Space", t("shortcuts.toggle_ue5_content_drawer") /* Toggle UE5 Content Drawer */),
                        ("Ctrl + P", t("shortcuts.open_command_palette") /* Open Command Palette */),
                        ("Ctrl + S", t("shortcuts.quick_save_scene") /* Quick Save Scene */),
                        ("Ctrl + Z / Ctrl + Y", t("shortcuts.undo_redo") /* Undo / Redo */),
                        ("Ctrl + D", t("shortcuts.duplicate_selected_entity") /* Duplicate Selected Entity */),
                        ("F", t("shortcuts.frame_focus_selected_entity") /* Frame / Focus Selected Entity */),
                        ("F2", t("shortcuts.rename_selected_entity_in_outliner") /* Rename Selected Entity in Outliner */),
                        ("Delete", t("shortcuts.delete_selected_entity") /* Delete Selected Entity */),
                        ("G", t("shortcuts.toggle_game_view_hide_show") /* Toggle Game View (Hide/Show Gizmos) */),
                        ("W / E / R / X", t("shortcuts.move_rotate_scale_gizmo_toggle") /* Move / Rotate / Scale Gizmo / Toggle Local-World */),
                        ("Shift + WASD / QE", t("shortcuts.free_fly_preview") /* Viewport Free-Fly Preview (Wheel: Speed, RMB: Look) */),
                        ("Ctrl + W", t("shortcuts.raycast_snap") /* Raycast Snap Selected Entity to Cursor Surface */),
                        ("Ctrl + Shift + W", t("shortcuts.clone_raycast_place") /* Clone & Raycast Place Selected Entity to Cursor */),
                        ("End", t("shortcuts.drop_flush_surface") /* Drop Selected Entity Flush onto Surface Underneath */),
                        ("[ / ]", t("shortcuts.quick_yaw_rotate") /* Quick Yaw Rotate Selected Entity by Step */),
                        ("- / =", t("shortcuts.ground_anchored_scale") /* Ground-Anchored Proportional Scale Selected Entity */),
                        ("Esc", t("shortcuts.exit_mode_close_modal") /* Exit Active Placement Mode / Close Drawer or Modal */),
                    ] {
                        ui.label(
                            egui::RichText::new(key)
                                .monospace()
                                .strong()
                                .color(theme::ACCENT_BLUE),
                        );
                        ui.label(desc);
                        ui.end_row();
                    }
                });
        });
}
