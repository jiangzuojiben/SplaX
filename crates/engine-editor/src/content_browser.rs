//! Unreal Engine 5-style Dual-Pane Content Browser & `Ctrl+Space` Content Drawer.
//!
//! Features:
//! - Collapsible left Sources Panel (Favorites + recursive real/virtual folder tree)
//! - Breadcrumb navigation, multi-type color filter chips, live search, Grid (UE5 cards) & List views
//! - Full asset CRUD on `DirVfs` (New Folder / Scene / Luau Script / VFX / Sequence / Input / Save Prefab,
//!   Import into current folder, Rename, Duplicate, Move via drag-to-folder, Delete with confirm,
//!   Copy `res://` URI, Reveal in OS Explorer) with clean read-only guard on `.splaxpak`
//! - Drag-and-drop payload (`dragged_asset_uri`) for spawning Prefabs/3D into Viewport or attaching `.luau` onto entities.

use crate::asset_preview::{AssetPreviewActions, AssetPreviewCache, GridThumb, draw_asset_preview};
use crate::i18n::{t, tf};
use crate::icons::{IconKind, draw_inline_icon, icon_label_button, paint_icon, small_icon_button};
use crate::theme;
use egui::{Color32, CornerRadius, Rect, Sense, Stroke, Ui, Vec2, pos2, vec2};
use engine_core::time::{Duration, Instant};
use engine_ecs::components::EntityId;
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_runtime::host::EngineHost;
use engine_scene::scene_doc::SceneDoc;
use engine_script::RelatedAssetLink;
use engine_vfs::Vfs;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, TryRecvError};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AssetKind {
    Folder,
    Scene,
    Prefab,
    Script,
    Mesh3D,
    Image,
    Vfx,
    Sequence,
    Audio,
    Input,
    Doc,
    Data,
    Other,
}

impl AssetKind {
    pub const FILTER_CHOICES: &'static [(Option<AssetKind>, &'static str)] = &[
        (None, "All"),
        (Some(AssetKind::Scene), "Scenes"),
        (Some(AssetKind::Prefab), "Prefabs"),
        (Some(AssetKind::Script), "Scripts"),
        (Some(AssetKind::Mesh3D), "3D / Splats"),
        (Some(AssetKind::Image), "Images"),
        (Some(AssetKind::Vfx), "VFX"),
        (Some(AssetKind::Sequence), "Sequences"),
        (Some(AssetKind::Audio), "Audio"),
        (Some(AssetKind::Input), "Input"),
        (Some(AssetKind::Doc), "Docs"),
        (Some(AssetKind::Data), "Data"),
    ];

    pub fn filter_label(kind: Option<AssetKind>) -> &'static str {
        match kind {
            None => t("common.all") /* All */,
            Some(Self::Scene) => t("content.scenes") /* Scenes */,
            Some(Self::Prefab) => t("content.prefabs") /* Prefabs */,
            Some(Self::Script) => t("content.scripts") /* Scripts */,
            Some(Self::Mesh3D) => t("content.n_3d_splats") /* 3D / Splats */,
            Some(Self::Image) => t("content.images") /* Images */,
            Some(Self::Vfx) => t("content.vfx") /* VFX */,
            Some(Self::Sequence) => t("content.sequences") /* Sequences */,
            Some(Self::Audio) => t("common.audio") /* Audio */,
            Some(Self::Input) => t("content.input") /* Input */,
            Some(Self::Doc) => t("content.docs") /* Docs */,
            Some(Self::Data) => t("content.data") /* Data */,
            Some(Self::Folder) => t("content.folder") /* Folder */,
            Some(Self::Other) => t("content.file") /* File */,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Folder => t("content.folder") /* Folder */,
            Self::Scene => t("content.scene") /* Scene */,
            Self::Prefab => t("content.prefab") /* Prefab */,
            Self::Script => t("content.luau_script") /* Luau Script */,
            Self::Mesh3D => t("content.n_3d_splat") /* 3D / Splat */,
            Self::Image => t("content.image_sprite") /* Image / Sprite */,
            Self::Vfx => t("content.vfx_contact") /* VFX / Contact */,
            Self::Sequence => t("content.sequence") /* Sequence */,
            Self::Audio => t("common.audio") /* Audio */,
            Self::Input => t("content.input_map") /* Input Map */,
            Self::Doc => t("content.markdown_doc") /* Markdown Doc */,
            Self::Data => t("content.data") /* Data */,
            Self::Other => t("content.file") /* File */,
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Folder => t("content.dir") /* DIR */,
            Self::Scene => t("content.scene_2") /* SCENE */,
            Self::Prefab => t("content.prefab_2") /* PREFAB */,
            Self::Script => t("content.luau") /* LUAU */,
            Self::Mesh3D => t("content.n_3d") /* 3D */,
            Self::Image => t("content.img") /* IMG */,
            Self::Vfx => t("content.vfx_2") /* VFX */,
            Self::Sequence => t("content.seq") /* SEQ */,
            Self::Audio => t("content.audio") /* AUDIO */,
            Self::Input => t("content.input_2") /* INPUT */,
            Self::Doc => t("content.doc") /* DOC */,
            Self::Data => t("content.data_2") /* DATA */,
            Self::Other => t("content.file_2") /* FILE */,
        }
    }

    pub fn icon(self) -> IconKind {
        match self {
            Self::Folder => IconKind::Folder,
            Self::Scene => IconKind::Scene,
            Self::Prefab => IconKind::Prefab,
            Self::Script => IconKind::Script,
            Self::Mesh3D => IconKind::Mesh3D,
            Self::Image => IconKind::Image,
            Self::Vfx => IconKind::Vfx,
            Self::Sequence => IconKind::Sequence,
            Self::Audio => IconKind::Audio,
            Self::Input => IconKind::Input,
            Self::Doc => IconKind::Doc,
            Self::Data => IconKind::Data,
            Self::Other => IconKind::FileGeneric,
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Self::Folder => Color32::from_rgb(222, 180, 92),
            Self::Scene => theme::CAT_SCENE,
            Self::Prefab => theme::CAT_PREFAB,
            Self::Script => theme::CAT_SCRIPT,
            Self::Mesh3D => theme::CAT_MESH,
            Self::Image => theme::CAT_IMAGE,
            Self::Vfx => theme::CAT_VFX,
            Self::Sequence => theme::CAT_SEQUENCE,
            Self::Audio => theme::CAT_AUDIO,
            Self::Input => theme::CAT_INPUT,
            Self::Doc => theme::CAT_DOC,
            Self::Data => theme::CAT_DATA,
            Self::Other => theme::TEXT_MUTED,
        }
    }
}

/// Classify a relative `res://` path into its UE5 asset kind.
pub fn classify_asset_path(rel_path: &str) -> AssetKind {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".prefab.ron") || lower.ends_with(".prefab.json") {
        AssetKind::Prefab
    } else if lower.ends_with(".vfx.ron") || lower.ends_with(".contacts.ron") {
        AssetKind::Vfx
    } else if lower.ends_with(".seq.ron") {
        AssetKind::Sequence
    } else if lower.ends_with(".input.ron") {
        AssetKind::Input
    } else if lower.ends_with(".luau") || lower.ends_with(".lua") {
        AssetKind::Script
    } else if lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".webp")
        || lower.ends_with(".bmp")
        || lower.ends_with(".gif")
    {
        AssetKind::Image
    } else if lower.ends_with(".glb")
        || lower.ends_with(".gltf")
        || lower.ends_with(".obj")
        || lower.ends_with(".stl")
        || lower.ends_with(".skp")
        || lower.ends_with(".vox")
        || lower.ends_with(".spz")
        || lower.ends_with(".gsz")
        || lower.ends_with(".ply")
        || lower.ends_with(".splat")
        || lower.ends_with(".bin")
        || lower.ends_with(".spxg2")
        || lower.ends_with(".cvol")
    {
        AssetKind::Mesh3D
    } else if lower.ends_with(".wav")
        || lower.ends_with(".ogg")
        || lower.ends_with(".mp3")
        || lower.ends_with(".flac")
        || lower.ends_with(".aac")
        || lower.ends_with(".bnk")
    {
        AssetKind::Audio
    } else if lower.ends_with(".scene.ron")
        || ((lower.starts_with("scenes/") || lower.contains("/scenes/"))
            && (lower.ends_with(".ron") || lower.ends_with(".json")))
    {
        AssetKind::Scene
    } else if lower.ends_with(".md") || lower.ends_with(".markdown") {
        AssetKind::Doc
    } else if lower.ends_with(".ron") || lower.ends_with(".json") {
        AssetKind::Data
    } else {
        AssetKind::Other
    }
}

#[derive(Clone, Debug)]
pub struct ContentEntry {
    pub name: String,
    pub rel_path: String,
    pub kind: AssetKind,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ContentSnapshot {
    /// Sorted list of all folder relative paths (excluding root `""`).
    pub folders: BTreeSet<String>,
    /// All files keyed by parent folder relative path (`""` for project root).
    pub files_by_dir: BTreeMap<String, Vec<ContentEntry>>,
}

impl ContentSnapshot {
    /// Scan a project `Vfs` (`DirVfs` real folders + files, or `SplaxPakVfs` virtual tree).
    pub fn scan(vfs: &dyn Vfs) -> Self {
        let mut snap = Self::default();
        if let Some(root) = vfs.project_root() {
            scan_disk_dir(root, root, &mut snap);
        } else {
            for rel in vfs.list_res_dir("") {
                let parent = parent_rel(&rel);
                add_ancestor_folders(&parent, &mut snap.folders);
                let name = rel.rsplit('/').next().unwrap_or(&rel).to_string();
                let kind = classify_asset_path(&rel);
                snap.files_by_dir
                    .entry(parent)
                    .or_default()
                    .push(ContentEntry {
                        name,
                        rel_path: rel,
                        kind,
                        size_bytes: 0,
                    });
            }
        }
        for list in snap.files_by_dir.values_mut() {
            list.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
        }
        snap
    }

    pub fn immediate_subfolders(&self, dir: &str) -> Vec<String> {
        let prefix = if dir.is_empty() {
            String::new()
        } else {
            format!("{dir}/")
        };
        let mut out = Vec::new();
        for f in &self.folders {
            if let Some(rest) = f.strip_prefix(&prefix) {
                if !rest.is_empty() && !rest.contains('/') {
                    out.push(f.clone());
                }
            }
        }
        out
    }

    pub fn all_files(&self) -> Vec<&ContentEntry> {
        let mut out = Vec::new();
        for list in self.files_by_dir.values() {
            for e in list {
                out.push(e);
            }
        }
        out
    }
}

fn parent_rel(rel: &str) -> String {
    match rel.rsplit_once('/') {
        Some((p, _)) => p.to_string(),
        None => String::new(),
    }
}

fn add_ancestor_folders(dir: &str, out: &mut BTreeSet<String>) {
    if dir.is_empty() {
        return;
    }
    let mut cur = String::new();
    for seg in dir.split('/') {
        if seg.is_empty() {
            continue;
        }
        if !cur.is_empty() {
            cur.push('/');
        }
        cur.push_str(seg);
        out.insert(cur.clone());
    }
}

fn scan_disk_dir(root: &Path, dir: &Path, snap: &mut ContentSnapshot) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let path = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if name.starts_with('.')
            || name.eq_ignore_ascii_case("target")
            || name.eq_ignore_ascii_case("dist")
        {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let Ok(rel_p) = path.strip_prefix(root) else {
            continue;
        };
        let rel = rel_p
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if meta.is_dir() {
            snap.folders.insert(rel);
            scan_disk_dir(root, &path, snap);
        } else if meta.is_file() {
            let parent = parent_rel(&rel);
            let kind = classify_asset_path(&rel);
            snap.files_by_dir
                .entry(parent)
                .or_default()
                .push(ContentEntry {
                    name,
                    rel_path: rel,
                    kind,
                    size_bytes: meta.len(),
                });
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NewAssetTemplate {
    Folder,
    Scene,
    LuauScript,
    VfxRecipe,
    Sequence,
    InputAsset,
}

impl NewAssetTemplate {
    pub fn label(self) -> &'static str {
        match self {
            Self::Folder => t("content.new_folder") /* New Folder */,
            Self::Scene => t("content.new_scene_ron") /* New Scene (.ron) */,
            Self::LuauScript => t("content.new_luau_script_luau") /* New Luau Script (.luau) */,
            Self::VfxRecipe => t("content.new_vfx_recipe_vfx_ron") /* New VFX Recipe (.vfx.ron) */,
            Self::Sequence => t("content.new_level_sequence_seq_ron") /* New Level Sequence (.seq.ron) */,
            Self::InputAsset => t("content.new_input_config_input_ron") /* New Input Config (.input.ron) */,
        }
    }

    pub fn default_filename(self) -> &'static str {
        match self {
            Self::Folder => "NewFolder",
            Self::Scene => "new_scene.ron",
            Self::LuauScript => "new_behavior.luau",
            Self::VfxRecipe => "new_effect.vfx.ron",
            Self::Sequence => "new_cutscene.seq.ron",
            Self::InputAsset => "new_controls.input.ron",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ContentViewMode {
    Grid,
    List,
}

pub struct ContentBrowserState {
    pub current_dir: String,
    pub history_back: Vec<String>,
    pub show_sources_tree: bool,
    pub show_preview_pane: bool,
    pub view_mode: ContentViewMode,
    pub tile_size: f32,
    pub search: String,
    pub type_filter: Option<AssetKind>,
    pub selected_rel: Option<String>,
    pub favorites: BTreeSet<String>,
    pub expanded_dirs: BTreeSet<String>,
    pub snapshot: ContentSnapshot,
    pub last_scan: Option<Instant>,
    pub dirty_rescan: bool,
    /// Non-blocking background disk/VFS scan receiver so recursive directory walks
    /// never stall the Studio UI main thread.
    pending_scan_rx: Option<Receiver<ContentSnapshot>>,

    // Interactive modals & drag state
    pub create_prompt: Option<(NewAssetTemplate, String)>,
    pub rename_prompt: Option<(String, String)>,
    pub delete_confirm: Option<String>,
    pub dragged_asset_uri: Option<String>,
    pub dragged_asset_kind: Option<AssetKind>,
}

impl Default for ContentBrowserState {
    fn default() -> Self {
        let mut expanded = BTreeSet::new();
        expanded.insert(String::new());
        let mut favs = BTreeSet::new();
        favs.insert("Contents".to_string());
        favs.insert("scenes".to_string());
        favs.insert("assets/whiteboxes".to_string());
        favs.insert("scripts".to_string());
        Self {
            current_dir: String::new(),
            history_back: Vec::new(),
            show_sources_tree: true,
            show_preview_pane: true,
            view_mode: ContentViewMode::Grid,
            tile_size: 92.0,
            search: String::new(),
            type_filter: None,
            selected_rel: None,
            favorites: favs,
            expanded_dirs: expanded,
            snapshot: ContentSnapshot::default(),
            last_scan: None,
            dirty_rescan: true,
            pending_scan_rx: None,
            create_prompt: None,
            rename_prompt: None,
            delete_confirm: None,
            dragged_asset_uri: None,
            dragged_asset_kind: None,
        }
    }
}

impl ContentBrowserState {
    pub fn mark_dirty(&mut self) {
        self.dirty_rescan = true;
    }

    pub fn navigate_to(&mut self, dir: String) {
        if self.current_dir != dir {
            self.history_back.push(self.current_dir.clone());
            if self.history_back.len() > 32 {
                self.history_back.remove(0);
            }
            self.current_dir = dir;
            self.selected_rel = None;
        }
    }

    pub fn ensure_fresh(&mut self, vfs: &dyn Vfs) {
        self.poll_pending_scan();
        let need_scan = self.dirty_rescan
            || self
                .last_scan
                .map(|t| t.elapsed() >= Duration::from_millis(1500))
                .unwrap_or(true);
        if need_scan {
            self.snapshot = ContentSnapshot::scan(vfs);
            self.last_scan = Some(Instant::now());
            self.dirty_rescan = false;
            self.pending_scan_rx = None;
        }
    }

    /// Poll a completed background scan (non-blocking). Returns `true` if a scan is still running.
    fn poll_pending_scan(&mut self) -> bool {
        if let Some(ref rx) = self.pending_scan_rx {
            match rx.try_recv() {
                Ok(snap) => {
                    self.snapshot = snap;
                    self.last_scan = Some(Instant::now());
                    self.pending_scan_rx = None;
                    return false;
                }
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => {
                    self.pending_scan_rx = None;
                    return false;
                }
            }
        }
        false
    }

    /// Non-blocking refresh: spawns `ContentSnapshot::scan` on a background thread and receives
    /// results via `mpsc::Receiver::try_recv()` so the Studio UI thread never stalls on disk I/O.
    /// Returns `true` while a background scan is in flight.
    pub fn ensure_fresh_async(&mut self, vfs: &Arc<dyn Vfs>) -> bool {
        if self.poll_pending_scan() {
            return true;
        }
        let need_scan = self.dirty_rescan
            || self
                .last_scan
                .map(|t| t.elapsed() >= Duration::from_millis(1500))
                .unwrap_or(true);
        if !need_scan {
            return false;
        }
        self.dirty_rescan = false;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (tx, rx) = mpsc::channel();
            let vfs_bg = Arc::clone(vfs);
            if std::thread::Builder::new()
                .name("splax-content-scan".to_string())
                .spawn(move || {
                    let snap = ContentSnapshot::scan(vfs_bg.as_ref());
                    let _ = tx.send(snap);
                })
                .is_ok()
            {
                self.pending_scan_rx = Some(rx);
                return true;
            }
        }
        // Fallback (wasm32 or thread spawn failure)
        self.snapshot = ContentSnapshot::scan(vfs.as_ref());
        self.last_scan = Some(Instant::now());
        false
    }
}

/// Deferred actions emitted by Content Browser for `EditorShell` / `project_panel`.
#[derive(Default)]
pub struct ContentBrowserActions {
    pub load_scene_uri: Option<String>,
    pub spawn_prefab_uri: Option<String>,
    pub import_3d_path: Option<PathBuf>,
    pub check_script_uri: Option<String>,
    pub save_selected_as_prefab: Option<(EntityId, PathBuf)>,
    pub open_in_viewer: Option<String>,
    pub preview_actions: AssetPreviewActions,
    pub dock_in_layout: bool,
    pub refresh_project_assets: bool,
    pub status_message: Option<String>,
}

/// Draw the UE5-style Dual-Pane Content Browser (used inside both the Dock tab and `Ctrl+Space` Content Drawer).
#[allow(clippy::too_many_arguments)]
pub fn draw_content_browser(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    state: &mut ContentBrowserState,
    preview_cache: &mut AssetPreviewCache,
    related_for_selected: &[RelatedAssetLink],
    in_drawer: bool,
) -> ContentBrowserActions {
    let mut actions = ContentBrowserActions::default();
    if state.ensure_fresh_async(&host.project.vfs) {
        ui.ctx().request_repaint_after(Duration::from_millis(60));
    }
    let project_root = host.project.vfs.project_root().map(Path::to_path_buf);
    let writable = project_root.is_some();

    // Clear drag state if pointer was released outside any drop target
    if state.dragged_asset_uri.is_some() && !ui.input(|i| i.pointer.any_down()) {
        // Keep for this frame so Viewport / Outliner drop handlers can observe release;
        // `EditorShell` clears it after DockArea finishes!
    }

    // ── Top Bar: [+ Add] [Import] [Back/Up] [Breadcrumbs] ... [Dock in Layout] ──
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;

        // Toggle left folder tree
        if small_icon_button(
            ui,
            if state.show_sources_tree {
                IconKind::FolderOpen
            } else {
                IconKind::Folder
            },
            if state.show_sources_tree {
                theme::ACCENT_BLUE
            } else {
                theme::TEXT_SECONDARY
            },
            22.0,
        )
        .on_hover_text(t("content.toggle_sources_folder_tree") /* Toggle Sources Folder Tree */)
        .clicked()
        {
            state.show_sources_tree = !state.show_sources_tree;
        }

        // `+ Add` dropdown (UE5 green accent button)
        ui.add_enabled_ui(writable, |ui| {
            ui.menu_button(
                egui::RichText::new(t("content.add") /* + Add */).color(theme::PLAY_GREEN).strong(),
                |ui| {
                    for tpl in [
                        NewAssetTemplate::Folder,
                        NewAssetTemplate::Scene,
                        NewAssetTemplate::LuauScript,
                        NewAssetTemplate::VfxRecipe,
                        NewAssetTemplate::Sequence,
                        NewAssetTemplate::InputAsset,
                    ] {
                        if ui.button(tpl.label()).clicked() {
                            state.create_prompt = Some((tpl, tpl.default_filename().to_string()));
                            ui.close_menu();
                        }
                    }
                    ui.separator();
                    let can_save_prefab = selected_entity.is_some() && !host.mode.is_playing();
                    if ui
                        .add_enabled(
                            can_save_prefab,
                            egui::Button::new(t("content.save_selected_entity_as_prefab") /* Save Selected Entity as Prefab... */),
                        )
                        .clicked()
                    {
                        if let (Some(eid), Some(root)) = (selected_entity, &project_root) {
                            let target_dir = if state.current_dir.is_empty() {
                                root.join(&host.project.manifest.paths.prefabs)
                            } else {
                                root.join(&state.current_dir)
                            };
                            let default_name = host
                                .state
                                .world
                                .entity_summary(eid)
                                .map(|s| format!("{}.prefab.ron", sanitize_stem(&s.name)))
                                .unwrap_or_else(|| "entity.prefab.ron".into());
                            actions.save_selected_as_prefab =
                                Some((eid, target_dir.join(default_name)));
                        }
                        ui.close_menu();
                    }
                },
            );

            // `Import` directly into current folder
            if icon_label_button(ui, IconKind::Import, theme::ACCENT_BLUE, t("content.import") /* Import */, false)
                .on_hover_text(t("content.copy_3d_splat_audio_file") /* Copy a 3D/Splat/Audio file directly into the current Content folder */)
                .clicked()
            {
                if let Some(root) = &project_root {
                    if let Some(src) = rfd::FileDialog::new()
                        .set_title(t("content.import_asset_into_current_content") /* Import Asset into Current Content Folder */)
                        .add_filter(
                            t("content.splax_assets") /* SplaX Assets */,
                            &[
                                "glb", "gltf", "obj", "stl", "vox", "spz", "ply", "splat", "spxg2",
                                "fbx", "wav", "ogg", "mp3", "flac", "png",
                            ],
                        )
                        .pick_file()
                    {
                        let dest_dir = if state.current_dir.is_empty() {
                            root.join(&host.project.manifest.paths.assets)
                        } else {
                            root.join(&state.current_dir)
                        };
                        match import_file_into_folder(&src, &dest_dir) {
                            Ok(dst) => {
                                state.mark_dirty();
                                let fname = src.file_name().unwrap_or_default().to_string_lossy();
                                actions.status_message = Some(tf("content.imported_fname_dst", &[("fname", &fname), ("dst", &dst.display())]) /* Imported '{fname}' -> {dst} */);
                            }
                            Err(e) => {
                                actions.status_message = Some(tf("content.import_failed_e", &[("e", &e)]) /* Import failed: {e} */);
                            }
                        }
                    }
                }
            }
        });

        ui.separator();

        // Back & Up buttons
        if ui
            .add_enabled(!state.history_back.is_empty(), egui::Button::new("←"))
            .on_hover_text(t("content.back") /* Back */)
            .clicked()
        {
            if let Some(prev) = state.history_back.pop() {
                state.current_dir = prev;
                state.selected_rel = None;
            }
        }
        if ui
            .add_enabled(!state.current_dir.is_empty(), egui::Button::new("↑"))
            .on_hover_text(t("content.parent_folder") /* Parent Folder */)
            .clicked()
        {
            let up = parent_rel(&state.current_dir);
            state.navigate_to(up);
        }

        // Clickable Breadcrumb Trail (`Content › scripts › abilities`)
        if ui
            .selectable_label(state.current_dir.is_empty(), t("content.content") /* Content */)
            .clicked()
        {
            state.navigate_to(String::new());
        }
        if !state.current_dir.is_empty() {
            let mut accum = String::new();
            let segs: Vec<String> = state.current_dir.split('/').map(String::from).collect();
            for (idx, seg) in segs.iter().enumerate() {
                ui.weak("›");
                if !accum.is_empty() {
                    accum.push('/');
                }
                accum.push_str(seg);
                let is_last = idx + 1 == segs.len();
                let target = accum.clone();
                if ui.selectable_label(is_last, seg).clicked() {
                    state.navigate_to(target);
                }
            }
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if in_drawer
                && icon_label_button(
                    ui,
                    IconKind::Pin,
                    theme::ACCENT_BLUE,
                    t("content.dock_in_layout") /* Dock in Layout */,
                    false,
                )
                .on_hover_text(t("content.pin_content_browser_into_docked") /* Pin Content Browser into the docked workspace */)
                .clicked()
            {
                actions.dock_in_layout = true;
            }
            if !writable {
                ui.colored_label(
                    theme::WARN_YELLOW,
                    t("content.read_only_splaxpak") /* Read-Only (.splaxpak) */,
                );
            }
            if ui
                .small_button(t("content.refresh") /* Refresh */)
                .on_hover_text(
                    t("content.refresh_project_assets_tip") /* Refresh all project assets, scripts, VFX, audio & thumbnails from disk (Ctrl+R) */,
                )
                .clicked()
            {
                state.mark_dirty();
                preview_cache.invalidate_all();
                actions.refresh_project_assets = true;
            }
            if small_icon_button(
                ui,
                IconKind::Preview,
                if state.show_preview_pane {
                    theme::ACCENT_BLUE
                } else {
                    theme::TEXT_SECONDARY
                },
                20.0,
            )
            .on_hover_text(t("content.toggle_inline_quick_asset_preview") /* Toggle Inline Quick Asset Preview Pane */)
            .clicked()
            {
                state.show_preview_pane = !state.show_preview_pane;
            }
            // View mode toggles
            let is_list = state.view_mode == ContentViewMode::List;
            if small_icon_button(
                ui,
                IconKind::List,
                if is_list { theme::ACCENT_BLUE } else { theme::TEXT_SECONDARY },
                20.0,
            )
            .on_hover_text(t("content.list_view") /* List View */)
            .clicked()
            {
                state.view_mode = ContentViewMode::List;
            }
            if small_icon_button(
                ui,
                IconKind::Grid,
                if !is_list { theme::ACCENT_BLUE } else { theme::TEXT_SECONDARY },
                20.0,
            )
            .on_hover_text(t("content.card_grid_view") /* Card Grid View */)
            .clicked()
            {
                state.view_mode = ContentViewMode::Grid;
            }
            if !is_list {
                ui.add(
                    egui::Slider::new(&mut state.tile_size, 72.0..=132.0)
                        .show_value(false)
                        .text(""),
                )
                .on_hover_text(t("content.tile_scale") /* Tile Scale */);
            }
        });
    });

    // ── Filter & Search Bar ──
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(160.0)
                .hint_text(t("content.search_content") /* Search Content... */),
        );
        if !state.search.is_empty() && ui.small_button("×").clicked() {
            state.search.clear();
        }
        ui.separator();
        for &(kind_opt, _en_label) in AssetKind::FILTER_CHOICES {
            let label = AssetKind::filter_label(kind_opt);
            let active = state.type_filter == kind_opt;
            let text = if let Some(k) = kind_opt {
                egui::RichText::new(label)
                    .size(11.5)
                    .color(if active { Color32::WHITE } else { k.color() })
            } else {
                egui::RichText::new(label).size(11.5)
            };
            if ui.selectable_label(active, text).clicked() {
                state.type_filter = kind_opt;
            }
        }
    });
    ui.separator();

    // ── Multi-Pane Split: Sources Tree (Left) | Asset Grid/List (Center) | Quick Preview (Right) ──
    let selected_file_info: Option<(String, u64)> = state.selected_rel.as_ref().and_then(|sel| {
        if state.snapshot.folders.contains(sel) {
            return None;
        }
        let pdir = parent_rel(sel);
        let sz = state
            .snapshot
            .files_by_dir
            .get(&pdir)
            .and_then(|list| list.iter().find(|e| e.rel_path == *sel))
            .map(|e| e.size_bytes)
            .unwrap_or(0);
        Some((sel.clone(), sz))
    });
    let show_quick_preview =
        state.show_preview_pane && selected_file_info.is_some() && ui.available_width() >= 540.0;

    let avail_h = ui.available_height().max(120.0);
    ui.horizontal_top(|ui| {
        if state.show_sources_tree {
            ui.allocate_ui_with_layout(
                vec2(180.0, avail_h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    draw_sources_tree(ui, state, project_root.as_deref(), &mut actions);
                },
            );
            ui.separator();
        }

        let preview_w = if show_quick_preview {
            (ui.available_width() * 0.36).clamp(260.0, 340.0)
        } else {
            0.0
        };
        let center_w = (ui.available_width() - if show_quick_preview { preview_w + 10.0 } else { 0.0 }).max(180.0);
        ui.allocate_ui_with_layout(
            vec2(center_w, avail_h),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                draw_asset_pane(
                    ui,
                    host.project.vfs.as_ref(),
                    state,
                    preview_cache,
                    project_root.as_deref(),
                    &mut actions,
                );
            },
        );

        if show_quick_preview {
            if let Some((sel_rel, sel_size)) = selected_file_info {
                ui.separator();
                ui.allocate_ui_with_layout(
                    vec2(preview_w, avail_h),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        let pa = draw_asset_preview(
                            ui,
                            host,
                            selected_entity,
                            &sel_rel,
                            sel_size,
                            preview_cache,
                            related_for_selected,
                            true,
                        );
                        if let Some(ref v) = pa.open_in_viewer {
                            actions.open_in_viewer = Some(v.clone());
                        }
                        actions.preview_actions.merge(pa);
                    },
                );
            }
        }
    });

    // ── Modals: Create Asset/Folder, Rename, Delete Confirm ──
    draw_crud_modals(ui.ctx(), state, project_root.as_deref(), &mut actions);

    // Draw floating drag tooltip when dragging an asset
    if let Some(ref uri) = state.dragged_asset_uri {
        if let Some(pos) = ui.ctx().pointer_hover_pos() {
            let color = state
                .dragged_asset_kind
                .map(AssetKind::color)
                .unwrap_or(theme::ACCENT_BLUE);
            egui::Area::new(egui::Id::new("content_drag_preview"))
                .fixed_pos(pos + vec2(14.0, 12.0))
                .order(egui::Order::Tooltip)
                .interactable(false)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style())
                        .stroke(Stroke::new(1.5, color))
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new(uri).color(color).strong().size(11.5));
                        });
                });
        }
    }

    actions
}

fn draw_sources_tree(
    ui: &mut Ui,
    state: &mut ContentBrowserState,
    project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) {
    egui::ScrollArea::vertical()
        .id_salt("content_sources_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Favorites
            let favs: Vec<String> = state
                .favorites
                .iter()
                .filter(|f| f.is_empty() || state.snapshot.folders.contains(*f))
                .cloned()
                .collect();
            if !favs.is_empty() {
                ui.horizontal(|ui| {
                    draw_inline_icon(ui, 11.0, IconKind::StarFilled, theme::CAT_LIGHT);
                    ui.label(
                        egui::RichText::new(t("content.favorites") /* FAVORITES */)
                            .size(10.5)
                            .color(theme::TEXT_MUTED)
                            .strong(),
                    );
                });
                for fav in favs {
                    let is_cur = state.current_dir == fav;
                    let label = if fav.is_empty() {
                        t("content.content") /* Content */
                    } else {
                        fav.rsplit('/').next().unwrap_or(&fav)
                    };
                    if draw_folder_tree_row(ui, 0, label, is_cur, false, false, state, &fav, project_root, actions) {
                        state.navigate_to(fav);
                    }
                }
                ui.add_space(6.0);
            }

            ui.label(
                egui::RichText::new(t("content.all_content") /* ALL CONTENT */)
                    .size(10.5)
                    .color(theme::TEXT_MUTED)
                    .strong(),
            );
            let root_has_kids = !state.snapshot.immediate_subfolders("").is_empty();
            let root_open = state.expanded_dirs.contains("");
            if draw_folder_tree_row(
                ui,
                0,
                t("content.content_res") /* Content (res://) */,
                state.current_dir.is_empty(),
                root_has_kids,
                root_open,
                state,
                "",
                project_root,
                actions,
            ) {
                state.navigate_to(String::new());
            }
            if root_open {
                let top_dirs = state.snapshot.immediate_subfolders("");
                for d in top_dirs {
                    draw_folder_tree_rec(ui, &d, 1, state, project_root, actions);
                }
            }
        });
}

fn draw_folder_tree_rec(
    ui: &mut Ui,
    dir: &str,
    depth: usize,
    state: &mut ContentBrowserState,
    project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) {
    if depth > 12 {
        return;
    }
    let kids = state.snapshot.immediate_subfolders(dir);
    let expanded = state.expanded_dirs.contains(dir);
    let name = dir.rsplit('/').next().unwrap_or(dir);
    if draw_folder_tree_row(
        ui,
        depth,
        name,
        state.current_dir == dir,
        !kids.is_empty(),
        expanded,
        state,
        dir,
        project_root,
        actions,
    ) {
        state.navigate_to(dir.to_string());
    }
    if expanded {
        for k in kids {
            draw_folder_tree_rec(ui, &k, depth + 1, state, project_root, actions);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_folder_tree_row(
    ui: &mut Ui,
    depth: usize,
    label: &str,
    selected: bool,
    has_children: bool,
    expanded: bool,
    state: &mut ContentBrowserState,
    dir_rel: &str,
    project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 20.0), Sense::click());
    let drop_hover = state.dragged_asset_uri.is_some() && resp.hovered() && project_root.is_some();

    if drop_hover {
        ui.painter().rect_filled(rect, CornerRadius::same(2), theme::ACCENT_BLUE_DIM);
        if ui.input(|i| i.pointer.any_released()) {
            if let (Some(uri), Some(root)) = (state.dragged_asset_uri.take(), project_root) {
                state.dragged_asset_kind = None;
                let src_rel = uri.strip_prefix("res://").unwrap_or(&uri);
                match move_asset_to_folder(root, src_rel, dir_rel) {
                    Ok(new_rel) => {
                        state.mark_dirty();
                        actions.status_message = Some(tf("content.moved_asset_res_new_rel", &[("new_rel", &new_rel)]) /* Moved asset -> res://{new_rel} */);
                    }
                    Err(e) => {
                        actions.status_message = Some(tf("content.move_failed_e", &[("e", &e)]) /* Move failed: {e} */);
                    }
                }
            }
        }
    } else if selected {
        ui.painter().rect_filled(rect, CornerRadius::same(2), theme::ACCENT_BLUE_DIM);
    } else if resp.hovered() {
        ui.painter().rect_filled(rect, CornerRadius::same(2), theme::BG_HOVER);
    }

    let mut x = rect.left() + 4.0 + (depth as f32) * 12.0;
    if has_children {
        let chev_rect = Rect::from_center_size(pos2(x + 6.0, rect.center().y), Vec2::splat(14.0));
        let chev_resp = ui.interact(chev_rect, ui.id().with(("fold_chev", dir_rel)), Sense::click());
        ui.painter().text(
            chev_rect.center(),
            egui::Align2::CENTER_CENTER,
            if expanded { "▾" } else { "▸" },
            egui::FontId::proportional(10.5),
            theme::TEXT_SECONDARY,
        );
        if chev_resp.clicked() {
            if expanded {
                state.expanded_dirs.remove(dir_rel);
            } else {
                state.expanded_dirs.insert(dir_rel.to_string());
            }
        }
    }
    x += 14.0;
    let ir = Rect::from_center_size(pos2(x + 6.0, rect.center().y), Vec2::splat(12.0));
    paint_icon(
        ui.painter(),
        ir,
        if expanded && has_children { IconKind::FolderOpen } else { IconKind::Folder },
        AssetKind::Folder.color(),
    );
    ui.painter().text(
        pos2(ir.right() + 5.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(12.0),
        if selected { Color32::WHITE } else { theme::TEXT_PRIMARY },
    );

    resp.context_menu(|ui| {
        let is_fav = state.favorites.contains(dir_rel);
        if ui
            .button(if is_fav {
                t("content.remove_from_favorites") /* Remove from Favorites */
            } else {
                t("content.add_to_favorites") /* Add to Favorites */
            })
            .clicked()
        {
            if is_fav {
                state.favorites.remove(dir_rel);
            } else {
                state.favorites.insert(dir_rel.to_string());
            }
            ui.close_menu();
        }
        if let Some(root) = project_root {
            if ui.button(t("content.reveal_in_explorer") /* Reveal in Explorer */).clicked() {
                reveal_in_os_explorer(&root.join(dir_rel));
                ui.close_menu();
            }
        }
    });

    resp.clicked()
}

fn draw_asset_pane(
    ui: &mut Ui,
    vfs: &dyn Vfs,
    state: &mut ContentBrowserState,
    preview_cache: &mut AssetPreviewCache,
    project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) {
    let needle = state.search.trim().to_ascii_lowercase();
    let global_search = !needle.is_empty() || state.type_filter.is_some();

    let mut entries: Vec<ContentEntry> = Vec::new();
    if !global_search {
        // Show immediate subfolders first
        for sub in state.snapshot.immediate_subfolders(&state.current_dir) {
            let name = sub.rsplit('/').next().unwrap_or(&sub).to_string();
            entries.push(ContentEntry {
                name,
                rel_path: sub,
                kind: AssetKind::Folder,
                size_bytes: 0,
            });
        }
        if let Some(files) = state.snapshot.files_by_dir.get(&state.current_dir) {
            entries.extend(files.iter().cloned());
        }
    } else {
        // Filter across current directory subtree (or entire project when at root)
        let prefix = if state.current_dir.is_empty() {
            String::new()
        } else {
            format!("{}/", state.current_dir)
        };
        for f in state.snapshot.all_files() {
            if !prefix.is_empty() && !f.rel_path.starts_with(&prefix) {
                continue;
            }
            if let Some(tf) = state.type_filter {
                if f.kind != tf {
                    continue;
                }
            }
            if !needle.is_empty()
                && !f.name.to_ascii_lowercase().contains(&needle)
                && !f.rel_path.to_ascii_lowercase().contains(&needle)
            {
                continue;
            }
            entries.push(f.clone());
        }
    }

    egui::ScrollArea::vertical()
        .id_salt("content_assets_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if entries.is_empty() {
                ui.add_space(24.0);
                ui.vertical_centered(|ui| {
                    ui.weak(if global_search {
                        t("content.no_assets_match_current_filter") /* No assets match the current filter. */
                    } else {
                        t("content.empty_folder_use_add_import") /* Empty folder — use [+ Add] or [Import] to create assets. */
                    });
                });
                return;
            }

            match state.view_mode {
                ContentViewMode::Grid => {
                    let tile_w = state.tile_size;
                    let tile_h = tile_w * 1.18;
                    let spacing = 8.0;
                    let cols = ((ui.available_width() + spacing) / (tile_w + spacing))
                        .floor()
                        .max(1.0) as usize;
                    for chunk in entries.chunks(cols) {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = spacing;
                            for entry in chunk {
                                draw_asset_card(
                                    ui,
                                    vfs,
                                    entry,
                                    vec2(tile_w, tile_h),
                                    state,
                                    preview_cache,
                                    project_root,
                                    actions,
                                );
                            }
                        });
                        ui.add_space(spacing);
                    }
                }
                ContentViewMode::List => {
                    for entry in &entries {
                        draw_asset_list_row(ui, entry, state, project_root, actions);
                    }
                }
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_asset_card(
    ui: &mut Ui,
    vfs: &dyn Vfs,
    entry: &ContentEntry,
    size: Vec2,
    state: &mut ContentBrowserState,
    preview_cache: &mut AssetPreviewCache,
    project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) {
    let selected = state.selected_rel.as_deref() == Some(entry.rel_path.as_str());
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let accent = entry.kind.color();

    let bg = if selected {
        theme::ACCENT_BLUE_DIM
    } else if resp.hovered() {
        theme::BG_HOVER
    } else {
        theme::BG_CARD
    };
    let border = if selected {
        Stroke::new(1.5, theme::ACCENT_BLUE)
    } else if resp.hovered() {
        Stroke::new(1.0, accent)
    } else {
        Stroke::new(1.0, theme::BORDER_SUBTLE)
    };
    ui.painter().rect(rect, CornerRadius::same(4), bg, border, egui::StrokeKind::Inside);

    // Upper thumbnail area (live lazy thumbnail for Image / 3D / Prefab / Audio; crisp vector icon fallback)
    let thumb_h = size.y * 0.58;
    let thumb_rect = Rect::from_min_max(rect.min + vec2(2.0, 2.0), pos2(rect.right() - 2.0, rect.top() + thumb_h));
    ui.painter().rect_filled(thumb_rect, CornerRadius::same(3), theme::BG_WINDOW);

    let mut drew_live_thumb = false;
    if ui.is_rect_visible(thumb_rect) {
        if let Some(thumb) = preview_cache.get_or_queue_thumb(
            ui.ctx(),
            vfs,
            &entry.rel_path,
            entry.kind,
            entry.size_bytes,
        ) {
            match thumb {
                GridThumb::Texture(tex) | GridThumb::Prefab(tex, _) => {
                    let ts = tex.size_vec2();
                    let aspect = (ts.x / ts.y.max(1.0)).max(0.1);
                    let max_w = (thumb_rect.width() - 4.0).max(8.0);
                    let max_h = (thumb_rect.height() - 4.0).max(8.0);
                    let (dw, dh) = if max_w / aspect > max_h {
                        (max_h * aspect, max_h)
                    } else {
                        (max_w, max_w / aspect)
                    };
                    let img_r = Rect::from_center_size(thumb_rect.center(), vec2(dw, dh));
                    ui.painter().image(
                        tex.id(),
                        img_r,
                        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                        Color32::WHITE,
                    );
                    drew_live_thumb = true;
                }
                GridThumb::AudioWaveform(bins) if !bins.is_empty() => {
                    let mid_y = thumb_rect.center().y;
                    let step = (thumb_rect.width() - 8.0) / bins.len() as f32;
                    let half_h = thumb_rect.height() * 0.40;
                    for (i, &(lo, hi)) in bins.iter().enumerate() {
                        let x = thumb_rect.left() + 4.0 + (i as f32 + 0.5) * step;
                        ui.painter().line_segment(
                            [pos2(x, mid_y - hi * half_h), pos2(x, mid_y - lo * half_h)],
                            Stroke::new((step * 0.8).clamp(1.0, 2.5), accent),
                        );
                    }
                    drew_live_thumb = true;
                }
                _ => {}
            }
        }
    }

    if !drew_live_thumb {
        let icon_sz = (thumb_h * 0.56).clamp(22.0, 44.0);
        let icon_rect = Rect::from_center_size(thumb_rect.center(), Vec2::splat(icon_sz));
        paint_icon(ui.painter(), icon_rect, entry.kind.icon(), accent);
    }

    // UE5 3px Asset Type Color Strip separating thumbnail & label
    let bar_rect = Rect::from_min_max(
        pos2(rect.left() + 2.0, thumb_rect.bottom()),
        pos2(rect.right() - 2.0, thumb_rect.bottom() + 3.0),
    );
    ui.painter().rect_filled(bar_rect, CornerRadius::ZERO, accent);

    // Filename & Type tag
    let label_rect = Rect::from_min_max(
        pos2(rect.left() + 5.0, bar_rect.bottom() + 3.0),
        pos2(rect.right() - 5.0, rect.bottom() - 4.0),
    );
    let max_chars = ((size.x / 7.2) as usize).max(8);
    let short_name = truncate_ellipsis(&entry.name, max_chars);
    ui.painter().text(
        pos2(label_rect.left(), label_rect.top()),
        egui::Align2::LEFT_TOP,
        short_name,
        egui::FontId::proportional(11.5),
        if selected { Color32::WHITE } else { theme::TEXT_PRIMARY },
    );
    ui.painter().text(
        pos2(label_rect.left(), label_rect.bottom()),
        egui::Align2::LEFT_BOTTOM,
        entry.kind.short_tag(),
        egui::FontId::proportional(9.5),
        accent.gamma_multiply(0.9),
    );
    if entry.kind != AssetKind::Folder && entry.size_bytes > 0 {
        ui.painter().text(
            pos2(label_rect.right(), label_rect.bottom()),
            egui::Align2::RIGHT_BOTTOM,
            format_size(entry.size_bytes),
            egui::FontId::proportional(9.5),
            theme::TEXT_MUTED,
        );
    }

    handle_entry_interaction(ui, &resp, entry, state, project_root, actions);
}

fn draw_asset_list_row(
    ui: &mut Ui,
    entry: &ContentEntry,
    state: &mut ContentBrowserState,
    project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) {
    let selected = state.selected_rel.as_deref() == Some(entry.rel_path.as_str());
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::click_and_drag());
    let accent = entry.kind.color();
    if selected {
        ui.painter().rect_filled(rect, CornerRadius::same(2), theme::ACCENT_BLUE_DIM);
    } else if resp.hovered() {
        ui.painter().rect_filled(rect, CornerRadius::same(2), theme::BG_HOVER);
    }
    let ir = Rect::from_center_size(pos2(rect.left() + 12.0, rect.center().y), Vec2::splat(13.0));
    paint_icon(ui.painter(), ir, entry.kind.icon(), accent);
    ui.painter().text(
        pos2(ir.right() + 7.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        &entry.name,
        egui::FontId::proportional(12.0),
        if selected { Color32::WHITE } else { theme::TEXT_PRIMARY },
    );
    ui.painter().text(
        pos2(rect.right() - 78.0, rect.center().y),
        egui::Align2::RIGHT_CENTER,
        entry.kind.label(),
        egui::FontId::proportional(10.5),
        accent,
    );
    if entry.kind != AssetKind::Folder {
        ui.painter().text(
            pos2(rect.right() - 8.0, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            format_size(entry.size_bytes),
            egui::FontId::proportional(10.5),
            theme::TEXT_MUTED,
        );
    }
    handle_entry_interaction(ui, &resp, entry, state, project_root, actions);
}

fn handle_entry_interaction(
    _ui: &mut Ui,
    resp: &egui::Response,
    entry: &ContentEntry,
    state: &mut ContentBrowserState,
    project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) {
    let uri = format!("res://{}", entry.rel_path);
    let hover = if entry.kind == AssetKind::Folder {
        tf("content.folder_uri_double_click_open", &[("uri", &uri)]) /* Folder: {uri} (double-click to open) */
    } else {
        let kind_lbl = entry.kind.label();
        let size_str = format_size(entry.size_bytes);
        tf("content.uri_type_kind_lbl_size", &[("uri", &uri), ("kind_lbl", &kind_lbl), ("size_str", &size_str)]) /* {uri}\nType: {kind_lbl} · Size: {size_str} */
    };
    let resp = resp.clone().on_hover_text(hover);

    if resp.clicked() {
        state.selected_rel = Some(entry.rel_path.clone());
    }
    if resp.drag_started() && entry.kind != AssetKind::Folder {
        state.dragged_asset_uri = Some(uri.clone());
        state.dragged_asset_kind = Some(entry.kind);
    }
    if resp.double_clicked() {
        trigger_default_entry_action(entry, &uri, state, project_root, actions);
    }

    resp.context_menu(|ui| {
        ui.label(egui::RichText::new(&entry.name).strong());
        ui.small(&uri);
        ui.separator();

        if entry.kind != AssetKind::Folder {
            if ui
                .button(t("content.inspect_in_asset_viewer") /* Inspect in Asset Viewer */)
                .clicked()
            {
                actions.open_in_viewer = Some(entry.rel_path.clone());
                ui.close_menu();
            }
        }

        match entry.kind {
            AssetKind::Folder => {
                if ui.button(t("content.open_folder") /* Open Folder */).clicked() {
                    state.navigate_to(entry.rel_path.clone());
                    ui.close_menu();
                }
                let is_fav = state.favorites.contains(&entry.rel_path);
                if ui
                    .button(if is_fav {
                        t("content.remove_from_favorites") /* Remove from Favorites */
                    } else {
                        t("content.add_to_favorites") /* Add to Favorites */
                    })
                    .clicked()
                {
                    if is_fav {
                        state.favorites.remove(&entry.rel_path);
                    } else {
                        state.favorites.insert(entry.rel_path.clone());
                    }
                    ui.close_menu();
                }
            }
            AssetKind::Scene => {
                if ui.button(t("content.load_scene") /* Load Scene */).clicked() {
                    actions.load_scene_uri = Some(uri.clone());
                    ui.close_menu();
                }
            }
            AssetKind::Prefab => {
                if ui.button(t("content.spawn_into_level") /* Spawn into Level */).clicked() {
                    actions.spawn_prefab_uri = Some(uri.clone());
                    ui.close_menu();
                }
            }
            AssetKind::Mesh3D => {
                if let Some(root) = project_root {
                    if ui
                        .button(t("content.import_into_current_level") /* Import into Current Level */)
                        .clicked()
                    {
                        actions.import_3d_path = Some(root.join(&entry.rel_path));
                        ui.close_menu();
                    }
                }
            }
            AssetKind::Script => {
                if ui.button(t("content.check_luau_syntax") /* Check Luau Syntax */).clicked() {
                    actions.check_script_uri = Some(uri.clone());
                    ui.close_menu();
                }
            }
            _ => {}
        }

        ui.separator();
        if ui.button(t("content.copy_res_uri") /* Copy res:// URI */).clicked() {
            ui.ctx().copy_text(uri.clone());
            actions.status_message = Some(tf("content.copied_uri", &[("uri", &uri)]) /* Copied {uri} */);
            ui.close_menu();
        }
        if let Some(root) = project_root {
            if ui.button(t("content.reveal_in_explorer") /* Reveal in Explorer */).clicked() {
                reveal_in_os_explorer(&root.join(&entry.rel_path));
                ui.close_menu();
            }
            ui.separator();
            if ui.button(t("content.rename") /* Rename... */).clicked() {
                state.rename_prompt = Some((entry.rel_path.clone(), entry.name.clone()));
                ui.close_menu();
            }
            if entry.kind != AssetKind::Folder && ui.button(t("content.duplicate") /* Duplicate */).clicked() {
                match duplicate_asset(root, &entry.rel_path) {
                    Ok(new_rel) => {
                        state.mark_dirty();
                        actions.status_message = Some(tf("content.duplicated_res_new_rel", &[("new_rel", &new_rel)]) /* Duplicated -> res://{new_rel} */);
                    }
                    Err(e) => {
                        actions.status_message = Some(tf("content.duplicate_failed_e", &[("e", &e)]) /* Duplicate failed: {e} */);
                    }
                }
                ui.close_menu();
            }
            if ui
                .button(egui::RichText::new(t("content.delete") /* Delete... */).color(theme::ERROR_RED))
                .clicked()
            {
                state.delete_confirm = Some(entry.rel_path.clone());
                ui.close_menu();
            }
        }
    });
}

fn trigger_default_entry_action(
    entry: &ContentEntry,
    uri: &str,
    state: &mut ContentBrowserState,
    _project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) {
    match entry.kind {
        AssetKind::Folder => state.navigate_to(entry.rel_path.clone()),
        AssetKind::Scene => actions.load_scene_uri = Some(uri.to_string()),
        _ => {
            actions.open_in_viewer = Some(entry.rel_path.clone());
        }
    }
}

fn draw_crud_modals(
    ctx: &egui::Context,
    state: &mut ContentBrowserState,
    project_root: Option<&Path>,
    actions: &mut ContentBrowserActions,
) {
    // 1. Create Folder / New Asset Modal
    if let Some((tpl, mut name_draft)) = state.create_prompt.take() {
        let mut keep = true;
        let mut submit = false;
        egui::Window::new(tpl.label())
            .id(egui::Id::new("content_browser_create_modal"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                let dir_str = if state.current_dir.is_empty() {
                    ""
                } else {
                    &state.current_dir
                };
                ui.label(tf("content.location_res_dir_str", &[("dir_str", &dir_str)]) /* Location: res://{dir_str}/ */);
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut name_draft)
                        .desired_width(240.0),
                );
                resp.request_focus();
                if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    submit = true;
                }
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    keep = false;
                }
                ui.horizontal(|ui| {
                    if ui.button(t("content.create") /* Create */).clicked() {
                        submit = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        keep = false;
                    }
                });
            });
        if submit {
            if let Some(root) = project_root {
                match create_asset_in_folder(root, &state.current_dir, tpl, name_draft.trim()) {
                    Ok(rel) => {
                        state.mark_dirty();
                        actions.status_message = Some(tf("content.created_res_rel", &[("rel", &rel)]) /* Created res://{rel} */);
                    }
                    Err(e) => {
                        actions.status_message = Some(tf("content.create_failed_e", &[("e", &e)]) /* Create failed: {e} */);
                    }
                }
            }
        } else if keep {
            state.create_prompt = Some((tpl, name_draft));
        }
    }

    // 2. Rename Modal
    if let Some((old_rel, mut new_name)) = state.rename_prompt.take() {
        let mut keep = true;
        let mut submit = false;
        egui::Window::new(t("content.rename_asset") /* Rename Asset */)
            .id(egui::Id::new("content_browser_rename_modal"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.small(tf("content.current_res_old_rel", &[("old_rel", &old_rel)]) /* Current: res://{old_rel} */);
                let resp = ui.add(egui::TextEdit::singleline(&mut new_name).desired_width(240.0));
                resp.request_focus();
                if ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    submit = true;
                }
                if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    keep = false;
                }
                ui.horizontal(|ui| {
                    if ui.button(t("content.rename_2") /* Rename */).clicked() {
                        submit = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        keep = false;
                    }
                });
            });
        if submit {
            if let Some(root) = project_root {
                match rename_asset(root, &old_rel, new_name.trim()) {
                    Ok(new_rel) => {
                        state.mark_dirty();
                        state.selected_rel = Some(new_rel.clone());
                        actions.status_message = Some(tf("content.renamed_res_new_rel", &[("new_rel", &new_rel)]) /* Renamed -> res://{new_rel} */);
                    }
                    Err(e) => {
                        actions.status_message = Some(tf("content.rename_failed_e", &[("e", &e)]) /* Rename failed: {e} */);
                    }
                }
            }
        } else if keep {
            state.rename_prompt = Some((old_rel, new_name));
        }
    }

    // 3. Delete Confirmation Modal
    if let Some(target_rel) = state.delete_confirm.take() {
        let mut keep = true;
        let mut confirm = false;
        egui::Window::new(t("content.confirm_delete") /* Confirm Delete */)
            .id(egui::Id::new("content_browser_delete_modal"))
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(tf("content.permanently_delete_res_target_rel", &[("target_rel", &target_rel)]) /* Permanently delete 'res://{target_rel}'? */);
                ui.weak(t("content.this_action_removes_file_folder") /* This action removes the file/folder from disk. */);
                ui.horizontal(|ui| {
                    if ui
                        .button(
                            egui::RichText::new(t("content.delete_2") /* Delete */)
                                .color(theme::ERROR_RED)
                                .strong(),
                        )
                        .clicked()
                    {
                        confirm = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked()
                        || ui.input(|i| i.key_pressed(egui::Key::Escape))
                    {
                        keep = false;
                    }
                });
            });
        if confirm {
            if let Some(root) = project_root {
                match delete_asset(root, &target_rel) {
                    Ok(()) => {
                        state.mark_dirty();
                        if state.selected_rel.as_deref() == Some(target_rel.as_str()) {
                            state.selected_rel = None;
                        }
                        actions.status_message = Some(tf("content.deleted_res_target_rel", &[("target_rel", &target_rel)]) /* Deleted res://{target_rel} */);
                    }
                    Err(e) => {
                        actions.status_message = Some(tf("content.delete_failed_e", &[("e", &e)]) /* Delete failed: {e} */);
                    }
                }
            }
        } else if keep {
            state.delete_confirm = Some(target_rel);
        }
    }
}

// ── Safe Filesystem CRUD Helpers (Strictly sandboxed under `project_root`) ────

fn validate_single_name(name: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
        || trimmed.contains(':')
    {
        return Err(tf("content.invalid_file_folder_name_name", &[("name", &name)]) /* Invalid file/folder name: '{name}' */);
    }
    Ok(trimmed.to_string())
}

pub fn create_asset_in_folder(
    project_root: &Path,
    rel_dir: &str,
    tpl: NewAssetTemplate,
    name: &str,
) -> Result<String, String> {
    let safe_name = validate_single_name(name)?;
    let base = if rel_dir.is_empty() {
        project_root.to_path_buf()
    } else {
        project_root.join(rel_dir)
    };
    std::fs::create_dir_all(&base).map_err(|e| e.to_string())?;
    let target = base.join(&safe_name);
    if target.exists() {
        return Err(tf("content.target_already_exists", &[("target", &target.display())]) /* '{target}' already exists */);
    }

    match tpl {
        NewAssetTemplate::Folder => {
            std::fs::create_dir_all(&target).map_err(|e| e.to_string())?;
        }
        NewAssetTemplate::Scene => {
            let world = GameWorld::new(SceneMeta {
                name: safe_name.trim_end_matches(".ron").to_string(),
                ..Default::default()
            });
            let doc = SceneDoc::from_world(&world);
            let txt = ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default())
                .map_err(|e| e.to_string())?;
            std::fs::write(&target, txt).map_err(|e| e.to_string())?;
        }
        NewAssetTemplate::LuauScript => {
            let stem = sanitize_stem(safe_name.trim_end_matches(".luau").trim_end_matches(".lua"));
            let body = format!(
                "-- SplaX Luau Behavior: {stem}\nlocal {stem} = {{}}\n\nfunction {stem}.on_ready(ctx, self)\n    ctx.log(\"{stem} ready on #\" .. tostring(ctx.owner))\nend\n\nfunction {stem}.on_physics_tick(ctx, self, dt)\nend\n\nreturn {stem}\n"
            );
            std::fs::write(&target, body).map_err(|e| e.to_string())?;
        }
        NewAssetTemplate::VfxRecipe => {
            let recipe = engine_vfx::VfxRecipeAsset::preset_metal_sparks();
            let txt = ron::ser::to_string_pretty(&recipe, ron::ser::PrettyConfig::default())
                .map_err(|e| e.to_string())?;
            std::fs::write(&target, txt).map_err(|e| e.to_string())?;
        }
        NewAssetTemplate::Sequence => {
            let seq = engine_cinematics::SequenceAsset::preset_boss_intro();
            let txt = ron::ser::to_string_pretty(&seq, ron::ser::PrettyConfig::default())
                .map_err(|e| e.to_string())?;
            std::fs::write(&target, txt).map_err(|e| e.to_string())?;
        }
        NewAssetTemplate::InputAsset => {
            let cfg = engine_input::InputConfigAsset::default();
            let txt = ron::ser::to_string_pretty(&cfg, ron::ser::PrettyConfig::default())
                .map_err(|e| e.to_string())?;
            std::fs::write(&target, txt).map_err(|e| e.to_string())?;
        }
    }

    let rel = if rel_dir.is_empty() {
        safe_name
    } else {
        format!("{rel_dir}/{safe_name}")
    };
    Ok(rel)
}

pub fn rename_asset(project_root: &Path, old_rel: &str, new_name: &str) -> Result<String, String> {
    let safe_name = validate_single_name(new_name)?;
    let parent = parent_rel(old_rel);
    let new_rel = if parent.is_empty() {
        safe_name
    } else {
        format!("{parent}/{safe_name}")
    };
    let src = project_root.join(old_rel);
    let dst = project_root.join(&new_rel);
    if !src.exists() {
        return Err(tf("content.source_res_old_rel_not", &[("old_rel", &old_rel)]) /* Source 'res://{old_rel}' not found */);
    }
    if dst.exists() {
        return Err(tf("content.destination_res_new_rel_already", &[("new_rel", &new_rel)]) /* Destination 'res://{new_rel}' already exists */);
    }
    std::fs::rename(&src, &dst).map_err(|e| e.to_string())?;
    Ok(new_rel)
}

pub fn duplicate_asset(project_root: &Path, rel_path: &str) -> Result<String, String> {
    let src = project_root.join(rel_path);
    if !src.is_file() {
        return Err(t("content.only_files_can_be_duplicated") /* Only files can be duplicated */.to_string());
    }
    let parent = parent_rel(rel_path);
    let fname = rel_path.rsplit('/').next().unwrap_or(rel_path);
    let (stem, ext) = match fname.split_once('.') {
        Some((s, e)) => (s, format!(".{e}")),
        None => (fname, String::new()),
    };
    for idx in 1..=999 {
        let cand_name = if idx == 1 {
            format!("{stem}_copy{ext}")
        } else {
            format!("{stem}_copy{idx}{ext}")
        };
        let cand_rel = if parent.is_empty() {
            cand_name
        } else {
            format!("{parent}/{cand_name}")
        };
        let dst = project_root.join(&cand_rel);
        if !dst.exists() {
            std::fs::copy(&src, &dst).map_err(|e| e.to_string())?;
            return Ok(cand_rel);
        }
    }
    Err(t("content.too_many_duplicate_copies") /* Too many duplicate copies */.to_string())
}

pub fn move_asset_to_folder(
    project_root: &Path,
    src_rel: &str,
    dst_dir_rel: &str,
) -> Result<String, String> {
    let fname = src_rel
        .rsplit('/')
        .next()
        .ok_or_else(|| t("content.invalid_source_path") /* Invalid source path */.to_string())?;
    let new_rel = if dst_dir_rel.is_empty() {
        fname.to_string()
    } else {
        format!("{dst_dir_rel}/{fname}")
    };
    if new_rel == src_rel {
        return Ok(new_rel);
    }
    let src = project_root.join(src_rel);
    let dst = project_root.join(&new_rel);
    if !src.exists() {
        return Err(tf("content.source_res_src_rel_not", &[("src_rel", &src_rel)]) /* Source 'res://{src_rel}' not found */);
    }
    if dst.exists() {
        return Err(tf("content.destination_res_new_rel_already", &[("new_rel", &new_rel)]) /* Destination 'res://{new_rel}' already exists */);
    }
    if let Some(p) = dst.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    std::fs::rename(&src, &dst).map_err(|e| e.to_string())?;
    Ok(new_rel)
}

pub fn delete_asset(project_root: &Path, rel_path: &str) -> Result<(), String> {
    if rel_path.trim().is_empty() || rel_path.contains("..") {
        return Err(
            t("content.refusing_delete_project_root_traversal") /* Refusing to delete project root or traversal path */
            .to_string(),
        );
    }
    let target = project_root.join(rel_path);
    if target.is_dir() {
        std::fs::remove_dir_all(&target).map_err(|e| e.to_string())
    } else if target.is_file() {
        std::fs::remove_file(&target).map_err(|e| e.to_string())
    } else {
        Err(tf("content.path_res_rel_path_does", &[("rel_path", &rel_path)]) /* Path 'res://{rel_path}' does not exist */)
    }
}

pub fn import_file_into_folder(src: &Path, dest_dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dest_dir).map_err(|e| e.to_string())?;
    let fname = src
        .file_name()
        .ok_or_else(|| t("content.invalid_source_file") /* Invalid source file */.to_string())?;
    let dst = dest_dir.join(fname);
    std::fs::copy(src, &dst).map_err(|e| e.to_string())?;

    // Copy companion sidecar resources for multi-file formats (`.gltf` -> `.bin` + images; `.obj` -> `.mtl` + maps).
    if let Some(src_dir) = src.parent() {
        let ext = src
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let copy_rel = |rel: &str| {
            let clean = rel.trim().replace('\\', "/");
            if clean.is_empty()
                || clean.starts_with("data:")
                || clean.starts_with("http://")
                || clean.starts_with("https://")
                || clean.contains("..")
            {
                return;
            }
            let sp = src_dir.join(&clean);
            if sp.is_file() {
                let dp = dest_dir.join(&clean);
                if let Some(p) = dp.parent() {
                    let _ = std::fs::create_dir_all(p);
                }
                let _ = std::fs::copy(&sp, &dp);
            }
        };
        if ext == "gltf" {
            if let Ok(bytes) = std::fs::read(src) {
                if let Ok(root) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    for key in ["buffers", "images"] {
                        if let Some(arr) = root.get(key).and_then(|v| v.as_array()) {
                            for item in arr {
                                if let Some(uri) = item.get("uri").and_then(|v| v.as_str()) {
                                    copy_rel(uri);
                                }
                            }
                        }
                    }
                }
            }
        } else if ext == "obj" {
            if let Ok(text) = std::fs::read_to_string(src) {
                for raw in text.lines() {
                    let line = raw.split('#').next().unwrap_or("").trim();
                    if let Some(mtl_rel) = line.strip_prefix("mtllib").map(|s| s.trim()) {
                        copy_rel(mtl_rel);
                        let mtl_src = src_dir.join(mtl_rel);
                        let mtl_sub = mtl_rel
                            .replace('\\', "/")
                            .rsplit_once('/')
                            .map(|(d, _)| d.to_string())
                            .unwrap_or_default();
                        if let Ok(mtl_txt) = std::fs::read_to_string(&mtl_src) {
                            for mraw in mtl_txt.lines() {
                                let mline = mraw.split('#').next().unwrap_or("").trim();
                                let mut parts = mline.split_whitespace();
                                let Some(tag) = parts.next() else { continue };
                                if tag.starts_with("map_") || tag == "bump" || tag == "norm" {
                                    if let Some(tex) = parts.last() {
                                        let rel_tex = if mtl_sub.is_empty() {
                                            tex.to_string()
                                        } else {
                                            format!("{mtl_sub}/{}", tex.trim_start_matches("./"))
                                        };
                                        copy_rel(&rel_tex);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(dst)
}

pub fn save_entity_as_prefab(bp: &EntityBlueprint, out_path: &Path) -> Result<(), String> {
    let mut clean = bp.clone();
    clean.id = None;
    clean.parent = None;
    clean.tags.retain(|t| t != engine_scene::scene_doc::TRANSIENT_PREFAB_CHILD_TAG);
    write_prefab(&clean, out_path)
}

fn write_prefab(value: &impl serde::Serialize, out_path: &Path) -> Result<(), String> {
    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let txt = if out_path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("json")) {
        serde_json::to_string_pretty(value).map_err(|e| e.to_string())
    } else {
        ron::ser::to_string_pretty(value, ron::ser::PrettyConfig::default()).map_err(|e| e.to_string())
    }.map_err(|e| {
        tf("content.failed_serializing_prefab_e", &[("e", &e)]) /* Failed serializing prefab: {e} */
    })?;
    std::fs::write(out_path, txt).map_err(|e| e.to_string())
}

/// Save all authored descendants under the selected pivot. A live nested prefab keeps its
/// reference and regenerates its transient children when placed.
pub(crate) fn save_prefab_hierarchy(world: &GameWorld, bp: &EntityBlueprint, out_path: &Path) -> Result<(), String> {
    use engine_scene::scene_doc::{PrefabBundle, TRANSIENT_PREFAB_CHILD_TAG};
    let mut clean = bp.clone();
    clean.parent = None;
    clean.tags.retain(|tag| tag != TRANSIENT_PREFAB_CHILD_TAG);
    let mut children = Vec::new();
    if let Some(id) = bp.id {
        let mut seen = BTreeSet::from([id]);
        let mut stack = world.children_of(id);
        stack.reverse();
        while let Some(child) = stack.pop() {
            if !seen.insert(child) {
                return Err(format!("Cyclic hierarchy for '{}'", bp.name));
            }
            if let Some(part) = world.export_blueprint(child) {
                if part.tags.iter().any(|tag| tag == TRANSIENT_PREFAB_CHILD_TAG) {
                    continue;
                }
                children.push(part);
                stack.extend(world.children_of(child).into_iter().rev());
            }
        }
    }
    if children.is_empty() {
        return save_entity_as_prefab(bp, out_path);
    }
    clean.transform.pos = [0.0; 3];
    // Elide an unmodified placement pivot to avoid growing a new empty wrapper
    // with each Save as Prefab -> place -> save cycle.
    if clean.active && clean.tags.is_empty() && clean.components.is_empty()
        && clean.transform.rot_deg == [0.0; 3] && clean.transform.scale == [1.0; 3]
    {
        for part in &mut children {
            if part.parent == clean.id {
                part.parent = None;
            }
        }
    } else {
        children.insert(0, clean);
    }
    write_prefab(&PrefabBundle { entities: children }, out_path)
}

fn reveal_in_os_explorer(path: &Path) {
    #[cfg(target_os = "windows")]
    {
        if path.is_file() {
            let _ = std::process::Command::new("explorer")
                .arg(format!("/select,{}", path.display()))
                .spawn();
        } else {
            let _ = std::process::Command::new("explorer").arg(path).spawn();
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg("-R").arg(path).spawn();
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        let target = if path.is_file() {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        let _ = std::process::Command::new("xdg-open").arg(target).spawn();
    }
}

fn sanitize_stem(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if s.is_empty() { "Asset".to_string() } else { s }
}

fn truncate_ellipsis(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_vfs::{DirVfs, MemoryUserStorage, ProjectContext, pack_directory_to_splaxpak};
    use std::sync::Arc;

    #[test]
    fn content_browser_scan_classify_crud_and_readonly_pak_virtual_tree() {
        let tmp = std::env::temp_dir().join(format!("splax_cb_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Create folder + typed assets
        let dir_rel = create_asset_in_folder(&tmp, "", NewAssetTemplate::Folder, "scripts").unwrap();
        assert_eq!(dir_rel, "scripts");
        let luau_rel =
            create_asset_in_folder(&tmp, "scripts", NewAssetTemplate::LuauScript, "hero.luau")
                .unwrap();
        assert_eq!(classify_asset_path(&luau_rel), AssetKind::Script);
        let vfx_rel =
            create_asset_in_folder(&tmp, "", NewAssetTemplate::VfxRecipe, "sparks.vfx.ron")
                .unwrap();
        assert_eq!(classify_asset_path(&vfx_rel), AssetKind::Vfx);
        let seq_rel =
            create_asset_in_folder(&tmp, "", NewAssetTemplate::Sequence, "intro.seq.ron").unwrap();
        assert_eq!(classify_asset_path(&seq_rel), AssetKind::Sequence);

        // 2. Duplicate, Rename, Move
        let dup = duplicate_asset(&tmp, &luau_rel).unwrap();
        assert_eq!(dup, "scripts/hero_copy.luau");
        let ren = rename_asset(&tmp, &dup, "boss.luau").unwrap();
        assert_eq!(ren, "scripts/boss.luau");
        let vfx_dir = create_asset_in_folder(&tmp, "", NewAssetTemplate::Folder, "vfx").unwrap();
        assert_eq!(vfx_dir, "vfx");
        let moved = move_asset_to_folder(&tmp, &vfx_rel, "vfx").unwrap();
        assert_eq!(moved, "vfx/sparks.vfx.ron");

        // 3. Scan DirVfs
        let vfs = DirVfs::new(tmp.clone(), tmp.join("user"));
        let snap = ContentSnapshot::scan(&vfs);
        assert!(snap.folders.contains("scripts"));
        assert!(snap.folders.contains("vfx"));
        assert_eq!(snap.files_by_dir.get("scripts").unwrap().len(), 2);
        assert_eq!(snap.files_by_dir.get("vfx").unwrap().len(), 1);

        // 4. Pack to .splaxpak and verify virtual read-only tree derivation
        let pak_path = tmp.join("test.splaxpak");
        pack_directory_to_splaxpak(&tmp, &pak_path).unwrap();
        let bytes = std::fs::read(&pak_path).unwrap();
        let pak_ctx = ProjectContext::from_pak_bytes(bytes, Arc::new(MemoryUserStorage::new())).unwrap();
        let pak_snap = ContentSnapshot::scan(pak_ctx.vfs.as_ref());
        assert!(pak_snap.folders.contains("scripts"));
        assert!(pak_snap.folders.contains("vfx"));
        assert_eq!(pak_snap.files_by_dir.get("vfx").unwrap().len(), 1);

        // 5. Delete & traversal guard
        assert!(delete_asset(&tmp, "../escape").is_err());
        delete_asset(&tmp, &ren).unwrap();
        assert!(!tmp.join(&ren).exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
