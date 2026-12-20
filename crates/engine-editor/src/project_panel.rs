//! Studio Project Workflow UI: Content Browser dock tab & Project Settings / Pack `.splaxpak` modal.

use crate::i18n::{draw_language_selector_row, user_preferences_path, t, tf};
use engine_command::command::{CommandSource, EngineCommand};
use engine_ecs::world::EntityBlueprint;
use engine_runtime::host::EngineHost;
use engine_scene::scene_doc::SceneDoc;
use engine_script::{generate_luau_type_stubs, generate_luaurc_json};
use engine_vfs::{
    PROJECT_MANIFEST_FILENAME, ProjectContext, pack_directory_to_splaxpak,
};
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ContentCategory {
    Scenes,
    Prefabs,
    Scripts,
    Assets,
    Audio,
}

impl ContentCategory {
    pub fn label(self) -> &'static str {
        match self {
            ContentCategory::Scenes => t("project.scenes") /* 🗺 Scenes */,
            ContentCategory::Prefabs => t("project.prefabs") /* 📦 Prefabs */,
            ContentCategory::Scripts => t("project.scripts") /* 📜 Scripts */,
            ContentCategory::Assets => t("project.assets") /* 🗿 Assets */,
            ContentCategory::Audio => t("project.audio") /* 🔊 Audio */,
        }
    }

    pub fn dir_for(self, manifest: &engine_vfs::ProjectManifest) -> String {
        match self {
            ContentCategory::Scenes => manifest.paths.scenes.clone(),
            ContentCategory::Prefabs => manifest.paths.prefabs.clone(),
            ContentCategory::Scripts => manifest.paths.scripts.clone(),
            ContentCategory::Assets => manifest.paths.assets.clone(),
            ContentCategory::Audio => manifest.paths.audio.clone(),
        }
    }
}

pub struct ProjectUiState {
    pub category: ContentCategory,
    pub filter: String,
    pub show_settings_modal: bool,
    pub new_autoload_input: String,
    pub pending_open_project: Option<PathBuf>,
    pub pending_pack_out: Option<PathBuf>,
    pub pending_load_scene_uri: Option<String>,
    pub pending_instantiate_prefab_uri: Option<String>,
    pub pending_check_script_uri: Option<String>,
}

impl Default for ProjectUiState {
    fn default() -> Self {
        Self {
            category: ContentCategory::Scenes,
            filter: String::new(),
            show_settings_modal: false,
            new_autoload_input: String::new(),
            pending_open_project: None,
            pending_pack_out: None,
            pending_load_scene_uri: None,
            pending_instantiate_prefab_uri: None,
            pending_check_script_uri: None,
        }
    }
}

/// Draw the `Project` menu button in the Studio top toolbar.
pub fn draw_project_toolbar_menu(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut ProjectUiState,
) {
    ui.menu_button(t("project.project") /* 📁 Project */, |ui| {
        ui.label(tf("project.active_name", &[("name", &host.project.manifest.name)]) /* Active: {name} */);
        if let Some(root) = host.project.vfs.project_root() {
            ui.small(root.display().to_string());
        }
        ui.separator();

        if ui
            .button(t("project.open_project_splax_project_ron") /* 📂 Open Project (splax.project.ron)... */)
            .clicked()
        {
            ui.close_menu();
            if let Some(dir) = rfd::FileDialog::new()
                .set_title(t("project.open_splax_project_folder") /* Open SplaX Project Folder */)
                .pick_folder()
            {
                state.pending_open_project = Some(dir);
            }
        }

        if ui
            .button(t("project.project_editor_settings") /* ⚙ Project & Editor Settings... */)
            .clicked()
        {
            ui.close_menu();
            state.show_settings_modal = true;
        }

        if ui
            .button(t("project.pack_game_splaxpak") /* 📦 Pack Game (.splaxpak)... */)
            .clicked()
        {
            ui.close_menu();
            if let Some(out) = rfd::FileDialog::new()
                .set_title(t("project.pack_shipping_splaxpak") /* Pack Shipping .splaxpak */)
                .add_filter("SplaX Pak", &["splaxpak"])
                .set_file_name("game.splaxpak")
                .save_file()
            {
                state.pending_pack_out = Some(out);
            }
        }

        if ui
            .button(t("project.regenerate_luau_type_stubs_d") /* 📘 Regenerate Luau Type Stubs (.d.luau) */)
            .clicked()
        {
            ui.close_menu();
            if let Some(root) = host.project.vfs.project_root() {
                let types_dir = root.join(".splax").join("types");
                let res = std::fs::create_dir_all(&types_dir)
                    .and_then(|_| {
                        std::fs::write(
                            types_dir.join("splax.d.luau"),
                            generate_luau_type_stubs(),
                        )
                    })
                    .and_then(|_| {
                        std::fs::write(
                            root.join(".luaurc"),
                            generate_luaurc_json(
                                &host.project.manifest.paths.scripts,
                                &host.project.manifest.scripts.require_aliases,
                            ),
                        )
                    });
                match res {
                    Ok(()) => {
                        host.status_message = t("project.regenerated_splax_types_splax_d") /* Regenerated .splax/types/splax.d.luau & .luaurc */
                        .into();
                    }
                    Err(e) => {
                        host.status_message = tf("project.failed_write_luau_stubs_e", &[("e", &e)]) /* Failed to write Luau stubs: {e} */;
                    }
                }
            } else {
                host.status_message = t("project.cannot_write_luau_stubs_into") /* Cannot write Luau stubs into a read-only .splaxpak project */
                .into();
            }
        }
    });
}

/// Draw the dockable Content Browser panel listing project `res://` files.
pub fn draw_content_browser_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    state: &mut ProjectUiState,
) {
    ui.horizontal_wrapped(|ui| {
        for cat in [
            ContentCategory::Scenes,
            ContentCategory::Prefabs,
            ContentCategory::Scripts,
            ContentCategory::Assets,
            ContentCategory::Audio,
        ] {
            if ui
                .selectable_label(state.category == cat, cat.label())
                .clicked()
            {
                state.category = cat;
            }
        }
        ui.separator();
        ui.add(
            egui::TextEdit::singleline(&mut state.filter)
                .desired_width(140.0)
                .hint_text(t("project.filter") /* Filter... */),
        );
    });
    ui.separator();

    let dir = state.category.dir_for(&host.project.manifest);
    let files = host.project.vfs.list_res_dir(&dir);
    let needle = state.filter.trim().to_ascii_lowercase();

    egui::ScrollArea::vertical().show(ui, |ui| {
        let mut shown = 0usize;
        for rel in &files {
            if !needle.is_empty() && !rel.to_ascii_lowercase().contains(&needle) {
                continue;
            }
            shown += 1;
            let uri = format!("res://{rel}");
            ui.horizontal(|ui| {
                ui.monospace(&uri);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    match state.category {
                        ContentCategory::Scenes => {
                            if ui.small_button(t("project.load") /* Load */).clicked() {
                                state.pending_load_scene_uri = Some(uri.clone());
                            }
                        }
                        ContentCategory::Prefabs => {
                            if ui.small_button(t("project.spawn") /* Spawn */).clicked() {
                                state.pending_instantiate_prefab_uri = Some(uri.clone());
                            }
                        }
                        ContentCategory::Scripts => {
                            if ui.small_button(t("project.check") /* Check */).clicked() {
                                state.pending_check_script_uri = Some(uri.clone());
                            }
                        }
                        ContentCategory::Assets | ContentCategory::Audio => {}
                    }
                });
            });
        }
        if shown == 0 {
            ui.weak(tf("project.no_files_under_res_dir", &[("dir", &dir)]) /* (No files under res://{dir}/) */);
        }
    });
}

/// Draw the Project & Editor Settings modal window (Language preference + `splax.project.ron` editor).
pub fn draw_project_settings_modal(
    ctx: &egui::Context,
    host: &mut EngineHost,
    state: &mut ProjectUiState,
) {
    if !state.show_settings_modal {
        return;
    }
    let mut open = state.show_settings_modal;
    let project_root = host.project.vfs.project_root().map(std::path::Path::to_path_buf);
    egui::Window::new(t("project.project_editor_settings_splax_project") /* Project & Editor Settings (splax.project.ron) */)
        .id(egui::Id::new("splax_project_settings_modal"))
        .open(&mut open)
        .resizable(true)
        .default_width(470.0)
        .show(ctx, |ui| {
            // ── Editor Preferences (Language) ──
            egui::Frame::group(ui.style())
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.strong(t("project.editor_preferences") /* Editor Preferences */);
                    ui.add_space(4.0);
                    if let Some(new_lang) =
                        draw_language_selector_row(ui, project_root.as_deref())
                    {
                        host.status_message = tf("project.interface_language_switched_native_label", &[("native_label", &new_lang.native_label())]) /* Interface language switched to: {native_label} */;
                    }
                    ui.small(
                        egui::RichText::new(t("project.takes_effect_immediately_persists_automatica") /* Takes effect immediately and persists automatically across Studio and Agent Harness. */)
                        .weak(),
                    );
                    if let Some(p) = user_preferences_path() {
                        ui.small(
                            egui::RichText::new(format!("{} {}", t("project.config") /* Config: */, p.display()))
                                .weak(),
                        );
                    }
                });

            ui.add_space(6.0);
            ui.strong(t("project.project_manifest_splax_project_ron") /* Project Manifest (splax.project.ron) */);
            ui.add_space(4.0);

            let m = &mut host.project.manifest;
            egui::Grid::new("proj_settings_grid")
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label(t("project.project_name") /* Project Name */);
                    ui.text_edit_singleline(&mut m.name);
                    ui.end_row();

                    ui.label(t("project.startup_scene") /* Startup Scene */);
                    ui.text_edit_singleline(&mut m.startup_scene);
                    ui.end_row();

                    ui.label(t("project.window_title") /* Window Title */);
                    ui.text_edit_singleline(&mut m.window.title);
                    ui.end_row();

                    ui.label(t("project.window_size") /* Window Size */);
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut m.window.width).range(320..=3840));
                        ui.label("×");
                        ui.add(egui::DragValue::new(&mut m.window.height).range(200..=2160));
                    });
                    ui.end_row();

                    ui.label(t("project.window_fullscreen") /* Window Fullscreen */);
                    ui.checkbox(&mut m.window.fullscreen, t("project.fullscreen") /* Fullscreen */);
                    ui.end_row();
                });

            ui.separator();
            ui.strong(t("project.autoload_singletons_persist_across_ctx") /* Autoload Singletons (persist across ctx.scene.load) */);
            let mut remove_idx: Option<usize> = None;
            for (idx, a) in m.scripts.autoloads.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(a);
                    if ui.small_button("✕").clicked() {
                        remove_idx = Some(idx);
                    }
                });
            }
            if let Some(i) = remove_idx {
                m.scripts.autoloads.remove(i);
            }
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut state.new_autoload_input)
                        .hint_text("autoloads/game_manager"),
                );
                if ui.button(t("project.add_autoload") /* + Add Autoload */).clicked() {
                    let s = state.new_autoload_input.trim().to_string();
                    if !s.is_empty() && !m.scripts.autoloads.contains(&s) {
                        m.scripts.autoloads.push(s);
                        state.new_autoload_input.clear();
                    }
                }
            });

            ui.separator();
            ui.horizontal(|ui| {
                if ui
                    .button(t("project.save_splax_project_ron") /* Save splax.project.ron */)
                    .clicked()
                {
                    if let Some(root) = host.project.vfs.project_root() {
                        let path = root.join(PROJECT_MANIFEST_FILENAME);
                        match host.project.manifest.save_ron(&path) {
                            Ok(()) => {
                                host.scripts
                                    .set_autoload_modules(&host.project.manifest.scripts.autoloads);
                                let disp = path.display().to_string();
                                host.status_message = tf("project.saved_disp", &[("disp", &disp)]) /* Saved {disp} */;
                            }
                            Err(e) => {
                                host.status_message = tf("project.save_manifest_error_e", &[("e", &e)]) /* Save manifest error: {e} */;
                            }
                        }
                    } else {
                        host.status_message = t("project.read_only_splaxpak_project_cannot") /* Read-only .splaxpak project cannot save manifest */
                        .into();
                    }
                }
                if ui.button(t("project.close") /* Close */).clicked() {
                    state.show_settings_modal = false;
                }
            });
        });
    state.show_settings_modal = open && state.show_settings_modal;
}

/// Execute deferred project workflow actions cleanly after the UI frame.
/// Returns `true` when the active project or scene was replaced so callers can reset transient editor state.
pub fn apply_project_actions(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut EngineHost,
    state: &mut ProjectUiState,
) -> bool {
    let mut scene_reset = false;
    if let Some(dir) = state.pending_open_project.take() {
        match ProjectContext::discover(Some(&dir)) {
            Ok(proj) => {
                if host.mode.is_playing() {
                    host.stop_play();
                }
                let startup = proj.manifest.startup_scene.clone();
                let name = proj.manifest.name.clone();
                host.apply_project_context(proj);
                crate::i18n::reload_language_from_disk(host.project.vfs.project_root());
                if host.project.vfs.exists_res(&startup) {
                    if let Ok(doc) = SceneDoc::load_from_vfs(host.project.vfs.as_ref(), &startup) {
                        if host
                            .execute_command(
                                device,
                                queue,
                                CommandSource::Ui,
                                EngineCommand::LoadSceneDoc { doc, reframe: true },
                                None,
                            )
                            .is_ok()
                        {
                            host.current_scene_uri = startup;
                        }
                    }
                }
                host.status_message = format!("Opened project '{name}' ({})", dir.display());
                scene_reset = true;
            }
            Err(e) => {
                host.status_message = format!("Open project failed: {e}");
            }
        }
    }

    if let Some(out_pak) = state.pending_pack_out.take() {
        if let Some(root) = host.project.vfs.project_root() {
            match pack_directory_to_splaxpak(root, &out_pak) {
                Ok(rep) => {
                    host.status_message = format!(
                        "Packed {} files ({} bytes) -> {}",
                        rep.file_count, rep.packed_bytes, rep.out_path
                    );
                }
                Err(e) => {
                    host.status_message = format!("Pack failed: {e}");
                }
            }
        } else {
            host.status_message = "Cannot pack a read-only .splaxpak project".into();
        }
    }

    if let Some(uri) = state.pending_load_scene_uri.take() {
        if host.mode.is_playing() {
            host.stop_play();
        }
        match SceneDoc::load_from_vfs(host.project.vfs.as_ref(), &uri) {
            Ok(doc) => {
                match host.execute_command(
                    device,
                    queue,
                    CommandSource::Ui,
                    EngineCommand::LoadSceneDoc { doc, reframe: true },
                    None,
                ) {
                    Ok(_) => {
                        host.current_scene_uri = uri.clone();
                        host.status_message = format!("Loaded {uri}");
                        scene_reset = true;
                    }
                    Err(e) => host.status_message = format!("Load {uri} failed: {e}"),
                }
            }
            Err(e) => host.status_message = format!("Load {uri} failed: {e}"),
        }
    }

    if let Some(uri) = state.pending_instantiate_prefab_uri.take() {
        let res = host.project.vfs.read_res_string(&uri).and_then(|txt| {
            ron::from_str::<EntityBlueprint>(&txt)
                .or_else(|_| serde_json::from_str::<EntityBlueprint>(&txt))
                .map_err(|e| format!("Invalid prefab '{uri}': {e}"))
        });
        match res {
            Ok(mut bp) => {
                bp.id = None;
                match host.execute_command(
                    device,
                    queue,
                    CommandSource::Ui,
                    EngineCommand::SpawnEntity { blueprint: bp },
                    None,
                ) {
                    Ok(rec) => host.status_message = format!("Spawned {uri}: {}", rec.message),
                    Err(e) => host.status_message = format!("Spawn {uri} failed: {e}"),
                }
            }
            Err(e) => host.status_message = e,
        }
    }

    if let Some(uri) = state.pending_check_script_uri.take() {
        match host
            .project
            .vfs
            .read_res_string(&uri)
            .and_then(|src| host.scripts.check_syntax(&src, &uri))
        {
            Ok(()) => host.status_message = format!("Luau syntax OK: {uri}"),
            Err(e) => host.status_message = format!("Luau syntax error in {uri}: {e}"),
        }
    }

    scene_reset
}
