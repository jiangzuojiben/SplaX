//! Studio Project Workflow UI: Content Browser dock tab & Project Settings / Pack `.splaxpak` modal.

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
            ContentCategory::Scenes => "🗺 Scenes",
            ContentCategory::Prefabs => "📦 Prefabs",
            ContentCategory::Scripts => "📜 Scripts",
            ContentCategory::Assets => "🗿 Assets",
            ContentCategory::Audio => "🔊 Audio",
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
    ui.menu_button("📁 Project", |ui| {
        ui.label(format!("Active: {}", host.project.manifest.name));
        if let Some(root) = host.project.vfs.project_root() {
            ui.small(root.display().to_string());
        }
        ui.separator();

        if ui.button("📂 Open Project (splax.project.ron)...").clicked() {
            ui.close_menu();
            if let Some(dir) = rfd::FileDialog::new()
                .set_title("Open SplaX Project Folder")
                .pick_folder()
            {
                state.pending_open_project = Some(dir);
            }
        }

        if ui.button("⚙ Project Settings...").clicked() {
            ui.close_menu();
            state.show_settings_modal = true;
        }

        if ui.button("📦 Pack Game (.splaxpak)...").clicked() {
            ui.close_menu();
            if let Some(out) = rfd::FileDialog::new()
                .set_title("Pack Shipping .splaxpak")
                .add_filter("SplaX Pak", &["splaxpak"])
                .set_file_name("game.splaxpak")
                .save_file()
            {
                state.pending_pack_out = Some(out);
            }
        }

        if ui.button("📘 Regenerate Luau Type Stubs (.d.luau)").clicked() {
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
                        host.status_message =
                            "Regenerated .splax/types/splax.d.luau & .luaurc".into();
                    }
                    Err(e) => {
                        host.status_message = format!("Failed to write Luau stubs: {e}");
                    }
                }
            } else {
                host.status_message =
                    "Cannot write Luau stubs into a read-only .splaxpak project".into();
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
                .hint_text("Filter..."),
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
                            if ui.small_button("Load").clicked() {
                                state.pending_load_scene_uri = Some(uri.clone());
                            }
                        }
                        ContentCategory::Prefabs => {
                            if ui.small_button("Spawn").clicked() {
                                state.pending_instantiate_prefab_uri = Some(uri.clone());
                            }
                        }
                        ContentCategory::Scripts => {
                            if ui.small_button("Check").clicked() {
                                state.pending_check_script_uri = Some(uri.clone());
                            }
                        }
                        ContentCategory::Assets | ContentCategory::Audio => {}
                    }
                });
            });
        }
        if shown == 0 {
            ui.weak(format!("(No files under res://{dir}/)"));
        }
    });
}

/// Draw the Project Settings modal window (`splax.project.ron` editor).
pub fn draw_project_settings_modal(
    ctx: &egui::Context,
    host: &mut EngineHost,
    state: &mut ProjectUiState,
) {
    if !state.show_settings_modal {
        return;
    }
    let mut open = state.show_settings_modal;
    egui::Window::new("⚙ Project Settings (splax.project.ron)")
        .open(&mut open)
        .resizable(true)
        .default_width(440.0)
        .show(ctx, |ui| {
            let m = &mut host.project.manifest;
            egui::Grid::new("proj_settings_grid")
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Project Name");
                    ui.text_edit_singleline(&mut m.name);
                    ui.end_row();

                    ui.label("Startup Scene");
                    ui.text_edit_singleline(&mut m.startup_scene);
                    ui.end_row();

                    ui.label("Window Title");
                    ui.text_edit_singleline(&mut m.window.title);
                    ui.end_row();

                    ui.label("Window Size");
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut m.window.width).range(320..=3840));
                        ui.label("x");
                        ui.add(egui::DragValue::new(&mut m.window.height).range(200..=2160));
                    });
                    ui.end_row();

                    ui.label("Window Fullscreen");
                    ui.checkbox(&mut m.window.fullscreen, "Fullscreen");
                    ui.end_row();
                });

            ui.separator();
            ui.strong("Autoload Singletons (persist across ctx.scene.load)");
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
                if ui.button("+ Add Autoload").clicked() {
                    let s = state.new_autoload_input.trim().to_string();
                    if !s.is_empty() && !m.scripts.autoloads.contains(&s) {
                        m.scripts.autoloads.push(s);
                        state.new_autoload_input.clear();
                    }
                }
            });

            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("💾 Save splax.project.ron").clicked() {
                    if let Some(root) = host.project.vfs.project_root() {
                        let path = root.join(PROJECT_MANIFEST_FILENAME);
                        match host.project.manifest.save_ron(&path) {
                            Ok(()) => {
                                host.scripts
                                    .set_autoload_modules(&host.project.manifest.scripts.autoloads);
                                host.status_message = format!("Saved {}", path.display());
                            }
                            Err(e) => {
                                host.status_message = format!("Save manifest error: {e}");
                            }
                        }
                    } else {
                        host.status_message = "Read-only .splaxpak project cannot save manifest".into();
                    }
                }
                if ui.button("Close").clicked() {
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
