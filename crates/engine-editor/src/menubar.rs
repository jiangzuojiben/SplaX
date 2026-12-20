//! UE5-style Top Menu Bar, Main Toolbar, Build & Export runner, and `Ctrl+P` Command Palette.

use crate::actor_catalog::actor_catalog;
use crate::content_browser::ContentBrowserState;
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
        ui.menu_button("File", |ui| {
            ui.set_min_width(235.0);
            if ui
                .add_enabled(!is_playing, egui::Button::new("New Scene..."))
                .clicked()
            {
                out.new_scene_dialog = true;
                ui.close_menu();
            }
            if ui.button("Open Scene List").clicked() {
                out.focus_tab = Some(EditorTab::SceneList);
                ui.close_menu();
            }
            if ui.button("Open Project (splax.project.ron)...").clicked() {
                ui.close_menu();
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Open SplaX Project Folder")
                    .pick_folder()
                {
                    project_ui.pending_open_project = Some(dir);
                }
            }
            if ui.button("Open Scene / Asset...").clicked() {
                ui.close_menu();
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(
                        "Scenes, 3D & 3DGS Assets",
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
                "Save Scene *   (Ctrl+S)"
            } else {
                "Save Scene   (Ctrl+S)"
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
                    egui::Button::new("Save Scene As .ron..."),
                )
                .clicked()
            {
                ui.close_menu();
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name("scene.ron")
                    .add_filter("RON Scene", &["ron"])
                    .save_file()
                {
                    out.save_ron = Some(p);
                }
            }
            if ui
                .add_enabled(
                    !active_scene_info.scene_closed,
                    egui::Button::new("Save Scene As .json..."),
                )
                .clicked()
            {
                ui.close_menu();
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name("scene.json")
                    .add_filter("JSON Scene", &["json"])
                    .save_file()
                {
                    out.save_json = Some(p);
                }
            }
            if ui
                .add_enabled(
                    !is_playing && !active_scene_info.scene_closed && active_scene_info.has_disk_path,
                    egui::Button::new("Revert Scene from Disk"),
                )
                .clicked()
            {
                out.revert_scene = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(
                    !is_playing && !active_scene_info.scene_closed,
                    egui::Button::new("Close Scene"),
                )
                .clicked()
            {
                out.close_scene = true;
                ui.close_menu();
            }

            ui.separator();

            if ui
                .add_enabled(!is_playing, egui::Button::new("Import 3D / 3DGS Asset..."))
                .clicked()
            {
                ui.close_menu();
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(
                        "3D & 3DGS Assets",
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

            ui.menu_button("Export 3D / 3DGS", |ui| {
                ui.set_min_width(250.0);
                ui.horizontal(|ui| {
                    ui.small("Default GLB:");
                    ui.selectable_value(
                        export_gltf_mode,
                        GltfExportMode::TriangleMesh,
                        "Mesh",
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
                    ("SplaX SPXG v2 Streamable (.spxg2)", AssetFormat::SpxgV2, None, "spxg2", "SPXG v2 (.spxg2)"),
                    ("glTF Binary — Surface Nets Watertight Mesh (.glb)", AssetFormat::Glb, Some(GltfExportMode::SurfaceNetsMesh), "glb", "glTF Binary (.glb)"),
                    ("glTF Binary — Triangle Mesh (.glb)", AssetFormat::Glb, Some(GltfExportMode::TriangleMesh), "glb", "glTF Binary (.glb)"),
                    ("glTF Binary — KHR_gaussian_splatting (.glb)", AssetFormat::Glb, Some(GltfExportMode::GaussianSplat), "glb", "glTF Binary (.glb)"),
                    ("glTF Binary — KHR_gs + SPZ v3 (.glb)", AssetFormat::Glb, Some(GltfExportMode::GaussianSplatSpz), "glb", "glTF Binary (.glb)"),
                    ("Niantic SPZ v3 (.spz)", AssetFormat::Spz, None, "spz", "Niantic SPZ (.spz)"),
                    ("PlayCanvas Compressed PLY (.compressed.ply)", AssetFormat::CompressedPly, None, "compressed.ply", "Compressed PLY (.compressed.ply)"),
                    ("Standard 3DGS PLY (.ply)", AssetFormat::Ply, None, "ply", "3DGS PLY (.ply)"),
                    ("Antimatter15 Splat (.splat)", AssetFormat::DotSplat, None, "splat", "Splat (.splat)"),
                    ("Wavefront OBJ (.obj)", AssetFormat::Obj, None, "obj", "Wavefront OBJ (.obj)"),
                    ("STL Triangle Mesh (.stl)", AssetFormat::Stl, None, "stl", "Binary STL (.stl)"),
                    ("MagicaVoxel VOX (.vox)", AssetFormat::Vox, None, "vox", "MagicaVoxel (.vox)"),
                    ("glTF JSON (.gltf)", AssetFormat::Gltf, None, "gltf", "glTF JSON (.gltf)"),
                    ("SplaX / Ink Raw (.bin)", AssetFormat::InkRaw, None, "bin", "Raw 64B (.bin)"),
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

            ui.menu_button("Export Viewport PNG", |ui| {
                if ui.button("1:1 Native Virtual PNG...").clicked() {
                    ui.close_menu();
                    if let Some(p) = rfd::FileDialog::new()
                        .set_file_name("render_native.png")
                        .add_filter("PNG Image", &["png"])
                        .save_file()
                    {
                        out.export_png_native = Some(p);
                    }
                }
                if ui.button("Upscaled Pixel-Art PNG...").clicked() {
                    ui.close_menu();
                    if let Some(p) = rfd::FileDialog::new()
                        .set_file_name("render_upscaled.png")
                        .add_filter("PNG Image", &["png"])
                        .save_file()
                    {
                        out.export_png_upscaled = Some(p);
                    }
                }
            });

            ui.separator();
            if ui.button("Project Settings...").clicked() {
                project_ui.show_settings_modal = true;
                ui.close_menu();
            }
        });

        // ── EDIT ──
        ui.menu_button("Edit", |ui| {
            ui.set_min_width(210.0);
            if ui
                .add_enabled(host.bus.can_undo(), egui::Button::new("Undo   (Ctrl+Z)"))
                .clicked()
            {
                out.commands.push((EngineCommand::Undo { steps: 1 }, None));
                ui.close_menu();
            }
            if ui
                .add_enabled(host.bus.can_redo(), egui::Button::new("Redo   (Ctrl+Y)"))
                .clicked()
            {
                out.commands.push((EngineCommand::Redo { steps: 1 }, None));
                ui.close_menu();
            }
            ui.separator();
            let has_sel = selected_entity.is_some();
            if ui
                .add_enabled(has_sel && !is_playing, egui::Button::new("Duplicate Selected   (Ctrl+D)"))
                .clicked()
            {
                out.duplicate_selected = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(has_sel && !is_playing, egui::Button::new("Rename Selected   (F2)"))
                .clicked()
            {
                out.rename_selected = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(has_sel && !is_playing, egui::Button::new("Delete Selected   (Del)"))
                .clicked()
            {
                out.delete_selected = true;
                ui.close_menu();
            }
            if ui
                .add_enabled(has_sel, egui::Button::new("Focus Selected   (F)"))
                .clicked()
            {
                out.frame_selected = true;
                ui.close_menu();
            }
            ui.separator();
            if ui.button("Project Settings...").clicked() {
                project_ui.show_settings_modal = true;
                ui.close_menu();
            }
        });

        // ── WINDOW ──
        ui.menu_button("Window", |ui| {
            ui.set_min_width(235.0);
            ui.menu_button("Workspace Presets", |ui| {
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
                    egui::RichText::new(group)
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
            if ui.button("Content Drawer   (Ctrl+Space)").clicked() {
                out.toggle_content_drawer = true;
                ui.close_menu();
            }
            if ui.button("Output Log Drawer").clicked() {
                out.toggle_log_drawer = true;
                ui.close_menu();
            }
        });

        // ── TOOLS ──
        ui.menu_button("Tools", |ui| {
            ui.set_min_width(230.0);
            if ui.button("Command Palette...   (Ctrl+P)").clicked() {
                out.open_command_palette = true;
                ui.close_menu();
            }
            if ui
                .button("Launch Agent Harness (External Window)...")
                .on_hover_text("Open standalone `splax-harness` Unreal-Canvas Workflow & Live Monitor window attached to this Studio")
                .clicked()
            {
                out.launch_external_harness = true;
                ui.close_menu();
            }
            ui.separator();
            if ui.button("Regenerate Luau Type Stubs (.d.luau)").clicked() {
                out.regen_luau_stubs = true;
                ui.close_menu();
            }
            if ui.button("Reload Scripts").clicked() {
                out.reload_scripts = true;
                ui.close_menu();
            }
            ui.separator();
            if ui.button("Open Place Actors Panel").clicked() {
                out.focus_tab = Some(EditorTab::PlaceActors);
                ui.close_menu();
            }
            if ui.button("Open Content Browser Tab").clicked() {
                out.focus_tab = Some(EditorTab::ContentBrowser);
                ui.close_menu();
            }
        });

        // ── BUILD & EXPORT ──
        ui.menu_button("Build & Export", |ui| {
            ui.set_min_width(240.0);
            if ui.button("Pack Shipping .splaxpak...").clicked() {
                ui.close_menu();
                if let Some(out_path) = rfd::FileDialog::new()
                    .set_title("Pack Shipping .splaxpak")
                    .add_filter("SplaX Pak", &["splaxpak"])
                    .set_file_name("game.splaxpak")
                    .save_file()
                {
                    project_ui.pending_pack_out = Some(out_path);
                }
            }
            if ui.button("Initialize export_presets.ron").clicked() {
                out.init_export_presets = true;
                ui.close_menu();
            }
            ui.separator();
            ui.label(
                egui::RichText::new("Quick Export via `splax build`")
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            for (label, target) in [
                ("Export WebGPU (Browser)     --target web", "web"),
                ("Export Xiaohongshu MiniTool --target xhs-minitool", "xhs-minitool"),
                ("Export Bilibili MiniGame    --target bilibili-minigame", "bilibili-minigame"),
                ("Export Bilibili H5 / Live   --target bilibili-h5", "bilibili-h5"),
                ("Export Windows Desktop      --target windows", "windows"),
                ("Export Windows Single-Exe   --target windows-single", "windows-single"),
                ("Export Linux Desktop        --target linux", "linux"),
                ("Export macOS (.app)         --target macos", "macos"),
                ("Export Android (Gradle)     --target android", "android"),
                ("Export iOS (XcodeGen)       --target ios", "ios"),
            ] {
                if ui.button(label).clicked() {
                    out.run_build_target = Some(target.to_string());
                    ui.close_menu();
                }
            }
        });

        // ── LABS ──
        let lab_count: usize = MODULE_LAB_GROUPS.iter().map(|(_, items)| items.len()).sum();
        ui.menu_button(format!("Labs ({lab_count})"), |ui| {
            ui.set_min_width(230.0);
            for (group_name, items) in MODULE_LAB_GROUPS {
                ui.menu_button(*group_name, |ui| {
                    ui.set_min_width(230.0);
                    for &(label, target) in *items {
                        if ui.button(label).clicked() {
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
        ui.menu_button("Help", |ui| {
            if ui.button("Keyboard Shortcuts...").clicked() {
                out.open_shortcuts_modal = true;
                ui.close_menu();
            }
        });

        // Right-aligned Window Layout Save/Load Menu + IPC endpoint + Project name
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            layout_ui.ensure_scanned(project_root.as_deref());
            let layout_btn_text = if let Some(ref active) = layout_ui.active_layout_name {
                format!("Layout: {active}")
            } else {
                "Layout".to_string()
            };
            ui.menu_button(
                egui::RichText::new(format!("{layout_btn_text} v"))
                    .size(11.5)
                    .strong()
                    .color(theme::TEXT_PRIMARY),
                |ui| {
                    ui.set_min_width(250.0);

                    if ui.button("Save Current Layout").clicked() {
                        out.save_layout = true;
                        ui.close_menu();
                    }

                    // Inline Save Named Layout row
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut layout_ui.save_name_draft)
                                .hint_text("New layout name...")
                                .desired_width(155.0),
                        );
                        let enter_pressed = resp.lost_focus()
                            && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let can_save = !layout_ui.save_name_draft.trim().is_empty();
                        if ui
                            .add_enabled(can_save, egui::Button::new("Save As"))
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
                        egui::RichText::new("Saved Layouts")
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                    if layout_ui.saved_layouts_cache.is_empty() {
                        ui.label(
                            egui::RichText::new("No saved layouts yet")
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
                                        .on_hover_text("Delete this saved layout")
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
                    if ui.button("Load Layout from File...").clicked() {
                        ui.close_menu();
                        let mut dlg = rfd::FileDialog::new()
                            .add_filter("SplaX Layout (.ron)", &["ron"]);
                        if let Some(dir) = named_layouts_dir(project_root.as_deref()) {
                            if dir.is_dir() {
                                dlg = dlg.set_directory(dir);
                            }
                        }
                        if let Some(p) = dlg.pick_file() {
                            out.load_layout_file = Some(p);
                        }
                    }
                    if ui.button("Export Layout to File...").clicked() {
                        ui.close_menu();
                        let mut dlg = rfd::FileDialog::new()
                            .set_file_name("studio_layout.ron")
                            .add_filter("SplaX Layout (.ron)", &["ron"]);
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
                    ui.menu_button("Built-in Presets", |ui| {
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
                    if ui.button("Reset to Default Layout").clicked() {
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
                .on_hover_text("Undo (Ctrl+Z)")
                .clicked()
            {
                out.commands.push((EngineCommand::Undo { steps: 1 }, None));
            }
        });
        ui.add_enabled_ui(host.bus.can_redo(), |ui| {
            if icons::small_icon_button(ui, IconKind::Redo, theme::TEXT_PRIMARY, 22.0)
                .on_hover_text("Redo (Ctrl+Y)")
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
            "Play",
            play_active,
        )
        .on_hover_text("Play in Viewport")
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
            "Pause",
            pause_active,
        )
        .on_hover_text("Pause Simulation")
        .clicked()
        {
            out.commands.push((
                EngineCommand::SetSimControl {
                    control: SimControl::Pause,
                },
                None,
            ));
        }

        if icons::icon_label_button(ui, IconKind::Step, theme::TEXT_SECONDARY, "Step", false)
            .on_hover_text("Step 1 Simulation Frame")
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
                "Stop",
                false,
            )
            .on_hover_text("Stop & Restore Edit Snapshot")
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
                "Settings",
                project_ui.show_settings_modal,
            )
            .on_hover_text("Project & Export Settings")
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
                    "Harness",
                    false,
                )
                .on_hover_text(format!(
                    "Launch External Agent Harness Window (`splax-harness`)\nEffective Agent Scope: {}",
                    eff_scope.label()
                ))
                .clicked()
                {
                    out.launch_external_harness = true;
                }
            }

            if icons::small_icon_button(ui, IconKind::Search, theme::TEXT_SECONDARY, 22.0)
                .on_hover_text("Command Palette (Ctrl+P)")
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
                egui::RichText::new(format!(
                    "{} splats · {}x{} ({}x)",
                    host.pool.splat_count,
                    vw,
                    vh,
                    host.state.settings.effective_pixel_scale()
                ))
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
    egui::Window::new("Command Palette")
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
                        .hint_text("Type to search Panels, Workspaces, Actors, Labs, or Assets...")
                        .desired_width(390.0),
                );
                resp.request_focus();
                if ui.small_button("x").on_hover_text("Close (Esc)").clicked() {
                    close_now = true;
                }
            });
            ui.separator();

            let q = query.trim().to_ascii_lowercase();
            let is_playing = host.mode.is_playing();
            let entity_count = host.state.world.entity_count();

            egui::ScrollArea::vertical().max_height(310.0).show(ui, |ui| {
                let mut shown = 0usize;

                // 1. Workspace Presets
                for &preset in WorkspacePreset::ALL {
                    if !q.is_empty() && !preset.label().to_ascii_lowercase().contains(&q) && !"workspace".contains(&q) {
                        continue;
                    }
                    shown += 1;
                    if ui
                        .selectable_label(false, format!("[Workspace]  {}", preset.label()))
                        .clicked()
                    {
                        out.switch_preset = Some(preset);
                        close_now = true;
                    }
                }

                // 2. Editor Panels
                for &tab in EditorTab::ALL {
                    if !q.is_empty() && !tab.title().to_ascii_lowercase().contains(&q) && !"panel".contains(&q) {
                        continue;
                    }
                    shown += 1;
                    if ui
                        .selectable_label(false, format!("[Panel]  {}", tab.title()))
                        .clicked()
                    {
                        out.focus_tab = Some(tab);
                        close_now = true;
                    }
                }

                // 3. Actors (when Edit mode)
                if !is_playing {
                    for tpl in actor_catalog() {
                        if !q.is_empty()
                            && !tpl.label.to_ascii_lowercase().contains(&q)
                            && !tpl.id.contains(&q)
                        {
                            continue;
                        }
                        shown += 1;
                        if ui
                            .selectable_label(false, format!("[Spawn Actor]  {}", tpl.label))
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
                        if !q.is_empty()
                            && !label.to_ascii_lowercase().contains(&q)
                            && !target.search_key().to_ascii_lowercase().contains(&q)
                        {
                            continue;
                        }
                        shown += 1;
                        if ui
                            .selectable_label(false, format!("[Lab]  {}", label))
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
                                .selectable_label(false, format!("[Scene]  {}", uri))
                                .clicked()
                            {
                                out.open_scene_uri = Some(uri);
                                close_now = true;
                            }
                        }
                        crate::content_browser::AssetKind::Doc => {
                            shown += 1;
                            if ui
                                .selectable_label(false, format!("[Doc]  {}", uri))
                                .clicked()
                            {
                                out.open_in_viewer = Some(asset.rel_path.clone());
                                close_now = true;
                            }
                        }
                        crate::content_browser::AssetKind::Prefab if !is_playing => {
                            shown += 1;
                            if ui
                                .selectable_label(false, format!("[Prefab]  {}", uri))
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
                    ui.weak("No matching commands, actors, labs, or assets.");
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
    egui::Window::new("Keyboard Shortcuts")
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
                        ("F5", "Play / Stop in RunTime Window"),
                        ("Ctrl + Space", "Toggle UE5 Content Drawer"),
                        ("Ctrl + P", "Open Command Palette"),
                        ("Ctrl + S", "Quick Save Scene"),
                        ("Ctrl + Z / Ctrl + Y", "Undo / Redo"),
                        ("Ctrl + D", "Duplicate Selected Entity"),
                        ("F", "Frame / Focus Selected Entity"),
                        ("F2", "Rename Selected Entity in Outliner"),
                        ("Delete", "Delete Selected Entity"),
                        ("G", "Toggle Game View (Hide/Show Gizmos)"),
                        ("W / E / R / X", "Move / Rotate / Scale Gizmo / Toggle Local-World"),
                        ("Shift + WASD / QE", "Viewport Free-Fly Preview (Wheel: Speed, RMB: Look)"),
                        ("Ctrl + W", "Raycast Snap Selected Entity to Cursor Surface"),
                        ("Ctrl + Shift + W", "Clone & Raycast Place Selected Entity to Cursor"),
                        ("End", "Drop Selected Entity Flush onto Surface Underneath"),
                        ("[ / ]", "Quick Yaw Rotate Selected Entity by Step"),
                        ("- / =", "Ground-Anchored Proportional Scale Selected Entity"),
                        ("Esc", "Exit Active Placement Mode / Close Drawer or Modal"),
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
