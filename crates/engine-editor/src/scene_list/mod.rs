//! UE5/Unity-style dockable `Scene List` panel, multi-scene indexing, built-in/custom scene groups
//! (`default`, `白盒关卡`, user custom groups persisted in `.splax/scene_groups.json`), inline
//! double-click rename, new scene templates, and unsaved-changes lifecycle guard modals.

pub mod dialogs;
pub mod groups;
pub mod scanner;
pub mod templates;
pub mod ui;

pub use dialogs::draw_scene_lifecycle_modals;
pub use groups::{
    CustomSceneGroup, GROUP_ID_DEFAULT, GROUP_ID_WHITEBOX, SCENE_GROUPS_REL_PATH, SceneCategory,
    SceneGroupDescriptor, SceneGroupKind, SceneGroupsConfig,
};
pub use scanner::{SceneIndexEntry, format_bytes_short, sanitize_scene_file_stem, scan_engine_scenes};
pub use templates::{NewSceneTemplate, build_new_scene_world};
pub use ui::draw_scene_list_panel;

use crate::i18n::{t, tf};
use engine_runtime::host::EngineHost;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Action deferred behind the Unsaved Changes Confirmation Modal.
#[derive(Clone, Debug)]
pub enum PendingSceneTransition {
    OpenNewSceneDialog,
    OpenPath { path: PathBuf, replace: bool },
    OpenUri { uri: String, replace: bool },
    LoadPreset { preset_id: String, replace: bool },
    CloseScene,
    CloseOpenScene { id: u64, name: String },
    CloseOtherOpenScenes {
        keep_id: u64,
        dirty_id: u64,
        dirty_name: String,
    },
    RevertScene,
}

impl PendingSceneTransition {
    /// Human-readable description of the pending action shown in the Unsaved Changes modal.
    pub fn summary_label(&self) -> String {
        match self {
            Self::OpenNewSceneDialog => (t("scene_list.transition.new_scene") /* create a new scene */).to_string(),
            Self::OpenPath { path, .. } => tf(
                "scene_list.transition.open_path",
                &[(
                    "name",
                    &path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("scene"),
                )],
            ) /* open '{name}' */,
            Self::OpenUri { uri, .. } => tf("scene_list.transition.open_uri", &[("uri", uri)]) /* open '{uri}' */,
            Self::LoadPreset { preset_id, .. } => {
                tf("scene_list.transition.load_preset", &[("preset", preset_id)]) /* load preset '{preset}' */
            }
            Self::CloseScene => (t("scene_list.transition.close_current") /* close the current scene */).to_string(),
            Self::CloseOpenScene { name, .. } => {
                tf("scene_list.transition.close_named", &[("name", name)]) /* close '{name}' */
            }
            Self::CloseOtherOpenScenes { dirty_name, .. } => tf(
                "scene_list.transition.close_others_dirty",
                &[("name", dirty_name)],
            ) /* close '{name}' (while closing other open scenes) */,
            Self::RevertScene => (t("scene_list.transition.revert") /* revert the current scene from disk */).to_string(),
        }
    }

    /// True if this transition specifically reverts from disk (saving before revert makes no sense).
    pub fn is_revert(&self) -> bool {
        matches!(self, Self::RevertScene)
    }
}

/// Actions emitted by `Scene List`, `Outliner` scene cards, and scene lifecycle modals to `EditorShell`.
#[derive(Default)]
pub struct SceneListActions {
    /// `(scene_name, template, optional_save_path, target_group_id)`
    pub create_new_scene: Option<(String, NewSceneTemplate, Option<PathBuf>, String)>,
    pub open_scene_path: Option<PathBuf>,
    pub open_scene_uri: Option<String>,
    pub load_preset: Option<String>,
    /// When `false` (default), opening a scene keeps currently open scenes alive (multi-open).
    /// When `true`, replaces the active scene slot directly.
    pub open_scene_replace: bool,
    /// Switch active scene to an already-open scene slot ID.
    pub switch_open_scene: Option<u64>,
    /// Close a specific open scene slot by ID (only after dirty guard passed or clean).
    pub close_open_scene: Option<u64>,
    /// Close all open scenes EXCEPT the given slot ID.
    pub close_other_open_scenes: Option<u64>,
    /// Execute a guarded "Save & Continue" transition: `EditorShell` MUST save the relevant slot
    /// first and ONLY execute the transition if `SaveOutcome::Saved(_)` succeeds.
    pub save_and_continue: Option<PendingSceneTransition>,
    /// Execute a "Discard & Continue" transition immediately without saving.
    pub discard_and_continue: Option<PendingSceneTransition>,
    pub save_current_scene: bool,
    pub save_scene_as_ron: Option<PathBuf>,
    pub close_current_scene: bool,
    pub revert_current_scene: bool,
    pub set_startup_scene_uri: Option<String>,
    /// Propagate inline scene rename from Scene List to open scenes / custom scene files on disk.
    pub rename_scene_entry: Option<(SceneIndexEntry, String)>,
    /// Triggered after a custom disk scene is deleted so open slots referencing it can close cleanly.
    pub deleted_scene_path: Option<PathBuf>,
    pub status_message: Option<String>,
}

/// Persistent UI state for the dockable `Scene List` panel & scene lifecycle modals.
pub struct SceneListUiState {
    pub entries: Vec<SceneIndexEntry>,
    pub search: String,
    pub group_filter: Option<String>,
    pub dirty_rescan: bool,
    last_project_root: Option<PathBuf>,
    pub recent_scenes: Vec<PathBuf>,

    // Custom groups & inline rename state
    pub groups: SceneGroupsConfig,
    groups_loaded_root: Option<PathBuf>,
    groups_loaded: bool,
    pub collapsed_groups: HashSet<String>,
    pub renaming_group: Option<(String, String)>,
    pub(crate) renaming_group_just_started: bool,
    pub renaming_scene: Option<(String, String)>,
    pub(crate) renaming_scene_just_started: bool,
    pub dragging_scene_key: Option<String>,
    pub selected_scene_key: Option<String>,

    // New Scene modal
    pub new_modal_open: bool,
    pub new_scene_name: String,
    pub new_scene_subfolder: String,
    pub new_scene_template: NewSceneTemplate,
    pub new_scene_save_now: bool,
    pub new_scene_target_group: String,

    // Unsaved changes guard modal
    pub pending_confirm: Option<PendingSceneTransition>,

    // Duplicate & Delete modals
    pub duplicate_source: Option<SceneIndexEntry>,
    pub duplicate_name: String,
    pub pending_delete: Option<SceneIndexEntry>,
}

impl Default for SceneListUiState {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            search: String::new(),
            group_filter: None,
            dirty_rescan: true,
            last_project_root: None,
            recent_scenes: Vec::new(),
            groups: SceneGroupsConfig::default(),
            groups_loaded_root: None,
            groups_loaded: false,
            collapsed_groups: HashSet::new(),
            renaming_group: None,
            renaming_group_just_started: false,
            renaming_scene: None,
            renaming_scene_just_started: false,
            dragging_scene_key: None,
            selected_scene_key: None,
            new_modal_open: false,
            new_scene_name: "MyLevel".to_string(),
            new_scene_subfolder: String::new(),
            new_scene_template: NewSceneTemplate::BasicLitStage,
            new_scene_save_now: true,
            new_scene_target_group: GROUP_ID_DEFAULT.to_string(),
            pending_confirm: None,
            duplicate_source: None,
            duplicate_name: String::new(),
            pending_delete: None,
        }
    }
}

impl SceneListUiState {
    pub fn record_recent(&mut self, path: &Path) {
        let norm = path.to_path_buf();
        self.recent_scenes.retain(|p| p != &norm);
        self.recent_scenes.insert(0, norm);
        self.recent_scenes.truncate(10);
    }

    pub fn open_new_scene_dialog(&mut self) {
        self.open_new_scene_dialog_for_group(GROUP_ID_DEFAULT, NewSceneTemplate::BasicLitStage);
    }

    pub fn open_new_scene_dialog_for_group(
        &mut self,
        group_id: &str,
        template: NewSceneTemplate,
    ) {
        let base = if group_id == GROUP_ID_WHITEBOX {
            "WhiteboxLevel"
        } else {
            "NewLevel"
        };
        self.new_scene_name = self.suggest_unique_scene_name(base);
        self.new_scene_template = template;
        self.new_scene_target_group = if self.groups.group_exists(group_id) {
            group_id.to_string()
        } else {
            GROUP_ID_DEFAULT.to_string()
        };
        self.new_modal_open = true;
    }

    pub fn begin_group_rename(&mut self, group_id: String, current_name: String) {
        self.renaming_scene = None;
        self.renaming_group = Some((group_id, current_name));
        self.renaming_group_just_started = true;
    }

    pub fn begin_scene_rename(&mut self, scene_key: String, current_name: String) {
        self.renaming_group = None;
        self.selected_scene_key = Some(scene_key.clone());
        self.renaming_scene = Some((scene_key, current_name));
        self.renaming_scene_just_started = true;
    }

    fn suggest_unique_scene_name(&self, base: &str) -> String {
        let exists = |cand: &str| {
            let low = cand.to_ascii_lowercase();
            self.entries
                .iter()
                .any(|e| e.stem.eq_ignore_ascii_case(&low))
        };
        if !exists(base) {
            return base.to_string();
        }
        for i in 1..=999 {
            let cand = format!("{base}_{i:02}");
            if !exists(&cand) {
                return cand;
            }
        }
        base.to_string()
    }

    /// Ensure the scene catalog & custom group configuration match the current project root on disk.
    pub fn ensure_scanned(&mut self, host: &EngineHost) {
        let root = host.project.vfs.project_root().map(Path::to_path_buf);
        if !self.groups_loaded || self.groups_loaded_root != root {
            self.groups = SceneGroupsConfig::load(root.as_deref());
            self.groups_loaded_root = root.clone();
            self.groups_loaded = true;
        }
        if !self.dirty_rescan && self.last_project_root == root && !self.entries.is_empty() {
            return;
        }
        self.last_project_root = root.clone();
        self.dirty_rescan = false;
        self.entries = scan_engine_scenes(root.as_deref(), &host.project.manifest.paths.scenes);
    }

    /// Persist custom groups & overrides to `<project_root>/.splax/scene_groups.json`.
    pub fn save_groups(&self, project_root: Option<&Path>) {
        self.groups.save(project_root);
    }

    /// Look up any user display-name override for a given URI or scene path.
    pub fn display_name_override_for_uri(&self, uri: &str) -> Option<&str> {
        let norm = uri.replace('\\', "/").to_ascii_lowercase();
        self.groups
            .scene_name_overrides
            .get(&norm)
            .map(String::as_str)
            .filter(|s| !s.trim().is_empty())
    }
}
