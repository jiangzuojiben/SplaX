use crate::asset_preview::{
    ActiveAudition, AssetPreviewActions, AssetPreviewCache, draw_asset_preview,
};
use crate::audio_panel::{AudioMixerUiState, draw_audio_mixer_panel};
use crate::character_3c_panel::{
    Character3CActions, Character3CPanelState, draw_character_3c_panel,
};
use crate::content_browser::{
    ContentBrowserActions, ContentBrowserState, draw_content_browser, save_prefab_hierarchy,
};
use crate::debug_panel::{
    DebugPanelUiState, draw_enhanced_console_panel, draw_profiler_debug_panel,
};
use crate::element_debug_panel::{
    ElementDebugActions, ElementDebugPanelState, draw_element_debugger_panel,
    draw_element_viewport_overlay, viewport_screen_ray,
};
use crate::environment_panel::{EnvironmentPanelState, draw_environment_panel};
use crate::gizmos::{GizmoMode, GizmoSpace, GizmoSystem, GizmoVisibility};
use crate::gm_console::{
    GmCommandActions, GmConsoleState, draw_gm_console_overlay, draw_runtime_gm_gizmos,
};
use crate::physics_panel::{
    PhysicsPanelActions, PhysicsPanelState, draw_physics_debug_overlay, draw_physics_panel,
};
use crate::i18n::{t, tf};
use crate::icons::{self, IconKind};
use crate::input_panel::{InputPanelUiState, draw_input_panel};
use crate::graphics_settings_panel::draw_graphics_settings_panel;
use crate::inspector::{InspectorUiState, draw_entity_inspector};
pub use crate::layout::{EditorTab, WorkspacePreset};
use crate::layout::{
    LayoutMenuState, build_preset_dock, delete_named_layout, focus_or_open_tab, layout_file_path,
    load_layout_ron, load_named_layout, save_layout_ron, save_named_layout, toggle_tab,
};
use crate::living_world_tools::{
    ChemBrushState, DestructInteractionOut, DestructToolMode, DestructToolState, ViewportToolTab,
    draw_chem_brush_toolbar, draw_destruct_tool_toolbar, find_active_chemistry_entity,
    has_active_destructible_entity, interact_and_draw_chem_brush, interact_and_draw_destruct_tool,
};
use crate::menubar::{
    MenuBarActions, draw_command_palette, draw_main_toolbar, draw_menu_bar, draw_shortcuts_modal,
    spawn_background_splax_build,
};
use crate::outliner::{
    OutlinerActions, OutlinerUiState, WHITEBOX_DIR_REL, build_create_empty_parent_batch,
    build_delete_subtrees_batch, build_reparent_batch, build_spawn_subtrees_batch,
    build_unpack_parent_batch, capture_clipboard_subtrees, compute_entity_focus_target,
    draw_place_actors_panel, draw_world_outliner, make_attach_script_patch,
};
use crate::scene_list::{
    GROUP_ID_DEFAULT, NewSceneTemplate, OpenSceneSlot, OpenSceneSummary, PendingSceneTransition,
    SceneIndexEntry, SceneListActions, SceneListUiState, build_new_scene_world,
    draw_scene_lifecycle_modals, draw_scene_list_panel,
};
use crate::paint_tool::{
    SplatPaintInteractionOut, SplatPaintSubTool, SplatPaintToolState, draw_splat_paint_toolbar,
    interact_and_draw_splat_paint,
};
use crate::post_process_panel::{PostProcessPanelState, draw_post_process_panel};
use crate::project_panel::{
    ProjectUiState, apply_project_actions, draw_project_settings_modal,
};
use crate::render_debug_panel::{
    draw_render_debugger_panel, draw_viewport_debug_overlays, draw_viewport_view_mode_menu,
    handle_view_mode_shortcuts,
};
use crate::sequencer_panel::{SequencerUiState, draw_sequencer_panel};
use crate::style_panel::draw_style_panel;
use crate::terrain_tools::{
    TerrainBrushMode, TerrainBrushUiState, draw_terrain_brush_toolbar,
    interact_and_draw_terrain_brush,
};
use crate::theme;
use crate::timeline::{TimelineUiState, draw_timeline_panel};
use crate::viewport::EditorViewport;
use crate::viewport_tools::{
    FlyCameraState, LevelToolsState, draw_and_interact_level_tools, find_actor_template,
    focus_surface, interact_and_draw_fly_camera, placement_at_hit, screen_ray_hit_surface,
    spawn_actor_template_smart,
};
use crate::world_settings_panel::draw_world_settings_panel;
use egui_dock::{DockArea, DockState, TabViewer};
use engine_assets::codecs::{
    AssetExportOptions, AssetFormat, AssetImportOptions, GltfExportMode, PivotMode,
};
use engine_chemistry::{EnvironmentFieldComp, render_heatmap_rgba8};
use engine_command::command::{
    CameraPatch, CameraPreset, CommandSource, EngineCommand, SimControl,
};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::FootprintShape;
use engine_ecs::components::{
    Active, EntityId, GlobalTransform, MpmBodyComp, MpmMaterialKind, Tags, Transform,
};
use engine_ecs::world::{EntityBlueprint, EntityPatch, GameWorld, SceneMeta};
use engine_runtime::host::EngineHost;
use engine_scene::scene_doc::{SceneDoc, resolve_picked_entity};
use engine_script::{
    EditorScriptAction, EditorScriptHost, EditorViewerSnapshot, RelatedAssetAction,
    RelatedAssetLink, generate_luau_type_stubs, generate_luaurc_json,
};
use engine_splat::paint::{PaintDab, PaintStrokeStyle};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::TerrainComp;
use engine_vfs::PROJECT_MANIFEST_FILENAME;
use engine_vfs::export::{EXPORT_PRESETS_FILENAME, ExportPresetsFile};
use glam::Mat4;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PlayTool {
    OrbitPick,
    RadialBlast,
    ThrowElastic,
    ThrowRigid,
}

impl PlayTool {
    pub fn label(self) -> &'static str {
        match self {
            PlayTool::OrbitPick => t("shell.pick") /* Pick */,
            PlayTool::RadialBlast => t("shell.blast") /* Blast */,
            PlayTool::ThrowElastic => t("shell.throw_jelly") /* Throw Jelly */,
            PlayTool::ThrowRigid => t("shell.throw_crate") /* Throw Crate */,
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum RuntimeAspectPreset {
    #[default]
    Free,
    Ratio16x9,
    Ratio16x10,
    Ratio4x3,
    Ratio9x16,
}

impl RuntimeAspectPreset {
    pub const ALL: &'static [Self] = &[
        Self::Free,
        Self::Ratio16x9,
        Self::Ratio16x10,
        Self::Ratio4x3,
        Self::Ratio9x16,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Free => t("shell.runtime.aspect_free") /* Free Aspect */,
            Self::Ratio16x9 => t("shell.runtime.aspect_16_9") /* 16:9 HD */,
            Self::Ratio16x10 => t("shell.runtime.aspect_16_10") /* 16:10 Wide */,
            Self::Ratio4x3 => t("shell.runtime.aspect_4_3") /* 4:3 Classic */,
            Self::Ratio9x16 => t("shell.runtime.aspect_9_16") /* 9:16 Mobile */,
        }
    }

    pub fn ratio(self) -> Option<f32> {
        match self {
            Self::Free => None,
            Self::Ratio16x9 => Some(16.0 / 9.0),
            Self::Ratio16x10 => Some(16.0 / 10.0),
            Self::Ratio4x3 => Some(4.0 / 3.0),
            Self::Ratio9x16 => Some(9.0 / 16.0),
        }
    }
}

/// Persistent UI state for Studio's dedicated Unity-style `RunTime` (Game) window.
#[derive(Clone, Debug)]
pub struct RuntimeViewState {
    pub aspect: RuntimeAspectPreset,
    pub maximize_on_play: bool,
    pub mute_audio: bool,
    pub show_stats: bool,
    pub show_camera_debug: bool,
    pub show_camera_tuner: bool,
    pub tuner_persist_to_scene: bool,
    pub auto_return_to_scene_on_stop: bool,
    pub focused: bool,
    /// True when the player clicked into the Play canvas to capture/lock the OS cursor for 360° free mouse-look.
    pub cursor_captured: bool,
}

impl Default for RuntimeViewState {
    fn default() -> Self {
        Self {
            aspect: RuntimeAspectPreset::Free,
            maximize_on_play: false,
            mute_audio: false,
            show_stats: false,
            show_camera_debug: false,
            show_camera_tuner: false,
            tuner_persist_to_scene: true,
            auto_return_to_scene_on_stop: true,
            focused: false,
            cursor_captured: false,
        }
    }
}

#[derive(Default)]
pub struct EditorFrameOutput {
    pub desired_viewport_size: Option<(u32, u32)>,
    pub desired_runtime_viewport_size: Option<(u32, u32)>,
    pub scene_viewport_visible: bool,
    pub runtime_viewport_visible: bool,
    pub runtime_viewport_hovered: bool,
    pub want_runtime_cursor_lock: bool,
    pub pick_virtual_px: Option<(u32, u32)>,
    pub commands: Vec<(EngineCommand, Option<String>)>,
    pub open_file: Option<PathBuf>,
    pub import_3d_asset: Option<PathBuf>,
    pub import_whitebox_asset: Option<PathBuf>,
    pub quick_place_whitebox: Option<(PathBuf, [f32; 3], bool)>,
    pub toggle_all_whiteboxes_visibility: bool,
    pub confirmed_import: Option<crate::import_dialog::ConfirmedAssetImport>,
    pub export_3d_asset: Option<(PathBuf, Option<EntityId>, Option<AssetFormat>, GltfExportMode)>,
    pub status_message_override: Option<String>,
    pub save_ron: Option<PathBuf>,
    pub save_json: Option<PathBuf>,
    pub quick_save_scene: bool,
    pub scene_list_actions: SceneListActions,
    pub save_prefab: Option<(EntityId, PathBuf)>,
    pub spawn_prefab_at: Option<(String, Transform)>,
    pub create_csg_group: Option<(Vec<EntityId>, CsgOp)>,
    pub freeze_to_spxg2: Option<EntityId>,
    pub outliner_actions: OutlinerActions,
    pub init_export_presets: bool,
    pub run_build_target: Option<String>,
    pub refresh_project_assets: bool,
    pub reload_scripts: bool,
    pub regen_luau_stubs: bool,
    pub export_png_native: Option<PathBuf>,
    pub export_png_upscaled: Option<PathBuf>,
    pub export_chem_heatmap: Option<PathBuf>,
    pub viewport_hovered: bool,
    pub focus_tab: Option<EditorTab>,
    pub open_in_viewer: Option<String>,
    pub preview_actions: AssetPreviewActions,
    pub clear_edit_anim_preview: bool,
    pub live_paint_preview_dabs: Vec<(EntityId, PaintDab, PaintStrokeStyle)>,
    pub cancel_paint_preview: bool,
    pub launch_external_harness: bool,
    pub element_actions: ElementDebugActions,
    pub character_3c_actions: Character3CActions,
    pub open_character_3c_tab: bool,
    pub physics_actions: PhysicsPanelActions,
    pub open_physics_tab: bool,
    pub open_tool_docs: Option<EditorTab>,
    pub gm_actions: GmCommandActions,
}

pub struct EditorShell {
    dock_state: DockState<EditorTab>,
    pub selected_entity: Option<EntityId>,
    pub play_tool: PlayTool,
    pub viewport_tool_tab: ViewportToolTab,
    pub gizmos: GizmoSystem,
    pub splat_paint: SplatPaintToolState,
    pub terrain_brush: TerrainBrushUiState,
    pub chem_brush: ChemBrushState,
    pub destruct_tool: DestructToolState,
    pub inspector_ui: InspectorUiState,
    pub outliner_ui: OutlinerUiState,
    pub scene_list: SceneListUiState,
    pub active_scene_path: Option<PathBuf>,
    pub scene_closed: bool,
    saved_revision: (usize, u64),
    active_scene_base_dirty: bool,
    pub open_scenes: Vec<OpenSceneSlot>,
    pub active_scene_idx: Option<usize>,
    next_open_scene_id: u64,
    pub content_browser: ContentBrowserState,
    pub asset_preview: AssetPreviewCache,
    pub editor_scripts: EditorScriptHost,
    last_notified_scene_uri: String,
    related_assets_cache: HashMap<String, Vec<RelatedAssetLink>>,
    pub viewer_tabs: Vec<String>,
    pub active_viewer_tab: usize,
    pub timeline_ui: TimelineUiState,
    pub sequencer_ui: SequencerUiState,
    pub audio_mixer_ui: AudioMixerUiState,
    pub input_panel_ui: InputPanelUiState,
    pub element_debug: ElementDebugPanelState,
    pub character_3c: Character3CPanelState,
    pub physics_panel: PhysicsPanelState,
    pub gm_console: GmConsoleState,
    pub debug_panel_ui: DebugPanelUiState,
    pub env_panel_ui: EnvironmentPanelState,
    pub post_panel_ui: PostProcessPanelState,
    pub project_ui: ProjectUiState,
    pub layout_ui: LayoutMenuState,
    pub collapsed_nodes: HashSet<EntityId>,
    pub checkpoint_name: String,
    pub ipc_endpoint: String,
    pub export_gltf_mode: GltfExportMode,
    pub content_drawer_open: bool,
    pub log_drawer_open: bool,
    pub command_palette_open: bool,
    pub command_palette_query: String,
    pub show_shortcuts_modal: bool,
    pub tool_docs: crate::tool_docs_panel::ToolDocsState,
    pub saved_gizmo_visibility: Option<GizmoVisibility>,
    pub import_dialog: crate::import_dialog::ImportDialogState,
    pub runtime_ui: RuntimeViewState,
    pub level_tools: LevelToolsState,
    pub fly_cam: FlyCameraState,
}

impl EditorShell {
    pub fn new(ipc_endpoint: impl Into<String>) -> Self {
        Self {
            dock_state: build_preset_dock(WorkspacePreset::DefaultUe5),
            selected_entity: None,
            play_tool: PlayTool::OrbitPick,
            viewport_tool_tab: ViewportToolTab::SelectGizmo,
            gizmos: GizmoSystem::default(),
            splat_paint: SplatPaintToolState::default(),
            terrain_brush: TerrainBrushUiState::default(),
            chem_brush: ChemBrushState::default(),
            destruct_tool: DestructToolState::default(),
            inspector_ui: InspectorUiState::default(),
            outliner_ui: OutlinerUiState::default(),
            scene_list: SceneListUiState::default(),
            active_scene_path: None,
            scene_closed: false,
            saved_revision: (0, 0),
            active_scene_base_dirty: false,
            open_scenes: Vec::new(),
            active_scene_idx: None,
            next_open_scene_id: 1,
            content_browser: ContentBrowserState::default(),
            asset_preview: AssetPreviewCache::default(),
            editor_scripts: EditorScriptHost::new(),
            last_notified_scene_uri: String::new(),
            related_assets_cache: HashMap::new(),
            viewer_tabs: Vec::new(),
            active_viewer_tab: 0,
            timeline_ui: TimelineUiState::default(),
            sequencer_ui: SequencerUiState::default(),
            audio_mixer_ui: AudioMixerUiState::default(),
            input_panel_ui: InputPanelUiState::default(),
            element_debug: ElementDebugPanelState::default(),
            character_3c: Character3CPanelState::default(),
            physics_panel: PhysicsPanelState::default(),
            gm_console: GmConsoleState::default(),
            debug_panel_ui: DebugPanelUiState::default(),
            env_panel_ui: EnvironmentPanelState::default(),
            post_panel_ui: PostProcessPanelState::default(),
            project_ui: ProjectUiState::default(),
            layout_ui: LayoutMenuState::default(),
            collapsed_nodes: HashSet::new(),
            checkpoint_name: "checkpoint_1".to_string(),
            ipc_endpoint: ipc_endpoint.into(),
            export_gltf_mode: GltfExportMode::TriangleMesh,
            content_drawer_open: false,
            log_drawer_open: false,
            command_palette_open: false,
            command_palette_query: String::new(),
            show_shortcuts_modal: false,
            tool_docs: crate::tool_docs_panel::ToolDocsState::default(),
            saved_gizmo_visibility: None,
            import_dialog: crate::import_dialog::ImportDialogState::default(),
            runtime_ui: RuntimeViewState::default(),
            level_tools: LevelToolsState::default(),
            fly_cam: FlyCameraState::default(),
        }
    }

    /// Open the interactive Studio 3D/3DGS Import modal for `path` without wiping the active scene.
    pub fn open_import_dialog(&mut self, path: PathBuf) {
        self.import_dialog.open_for_path(path);
    }

    /// Open the interactive Import modal pre-configured in Whitebox Reference mode (`.skp`, `.glb`, etc.).
    pub fn open_whitebox_import_dialog(&mut self, path: PathBuf) {
        self.import_dialog.open_for_path_with_whitebox(path, true);
    }

    /// Unified safe Play-mode entry used by tool panels (Physics, 3C, Element Debugger).
    /// Ends active Edit brushes and focuses `EditorTab::Runtime` so Studio NEVER enters Play invisibly.
    fn enter_play_from_panel(&mut self, host: &mut EngineHost) {
        if host.mode.is_playing() {
            return;
        }
        self.splat_paint.end_stroke();
        self.terrain_brush.mode = TerrainBrushMode::Off;
        self.terrain_brush.end_stroke();
        self.chem_brush.end_stroke();
        if self.destruct_tool.mode == DestructToolMode::Carve {
            self.destruct_tool.mode = DestructToolMode::Blast;
        }
        host.enter_play();
        focus_or_open_tab(&mut self.dock_state, EditorTab::Runtime);
        self.runtime_ui.focused = true;
        self.runtime_ui.cursor_captured = false;
    }

    /// True when the active open scene has unsaved edits relative to the last load/save checkpoint.
    pub fn has_unsaved_changes(&self, host: &EngineHost) -> bool {
        !self.scene_closed
            && (self.active_scene_base_dirty || host.bus.document_revision() != self.saved_revision)
    }

    fn alloc_open_scene_id(&mut self) -> u64 {
        let id = self.next_open_scene_id.max(1);
        self.next_open_scene_id = id + 1;
        id
    }

    fn resolved_scene_display_name(&self, host: &EngineHost, uri: &str) -> String {
        if !uri.is_empty() {
            if let Some(ov) = self.scene_list.display_name_override_for_uri(uri) {
                return ov.to_string();
            }
        }
        host.state.world.meta.name.clone()
    }

    /// Keep the active `OpenSceneSlot` synchronized with live `EngineHost` world metadata.
    fn sync_active_slot_metadata(&mut self, host: &EngineHost) {
        if self.scene_closed {
            self.active_scene_idx = None;
            return;
        }
        let dirty = self.has_unsaved_changes(host);
        let entity_count = host.state.world.entity_count();
        let uri = host.current_scene_uri.clone();
        let path = self.active_scene_path.clone();
        let name = self.resolved_scene_display_name(host, &uri);
        if let Some(idx) = self.active_scene_idx.filter(|&i| i < self.open_scenes.len()) {
            let slot = &mut self.open_scenes[idx];
            slot.name = name;
            slot.path = path;
            slot.uri = uri;
            slot.dirty = dirty;
            slot.entity_count = entity_count;
        } else if self.open_scenes.is_empty() {
            let id = self.alloc_open_scene_id();
            let preset_id = uri.strip_prefix("preset://").map(|s| s.to_string());
            self.open_scenes.push(OpenSceneSlot {
                id,
                name,
                path,
                uri,
                preset_id,
                dirty,
                entity_count,
                snapshot: None,
            });
            self.active_scene_idx = Some(0);
        } else {
            self.active_scene_idx = Some(0);
        }
    }

    /// Build lightweight read-only open-scene summaries shared with Outliner & Scene List.
    fn build_open_scene_summaries(&self, host: &EngineHost) -> Vec<OpenSceneSummary> {
        if self.scene_closed || self.open_scenes.is_empty() {
            return Vec::new();
        }
        let active_dirty = self.has_unsaved_changes(host);
        let active_count = host.state.world.entity_count();
        self.open_scenes
            .iter()
            .enumerate()
            .map(|(idx, slot)| {
                let is_active = self.active_scene_idx == Some(idx);
                OpenSceneSummary {
                    id: slot.id,
                    name: slot.name.clone(),
                    path: slot.path.clone(),
                    uri: slot.uri.clone(),
                    preset_id: slot.preset_id.clone(),
                    is_active,
                    dirty: if is_active { active_dirty } else { slot.dirty },
                    entity_count: if is_active {
                        active_count
                    } else {
                        slot.entity_count
                    },
                }
            })
            .collect()
    }

    /// Snapshot the currently active editable scene (world + render settings + editor camera)
    /// into its `OpenSceneSlot` before switching to or multi-opening another scene.
    fn snapshot_active_scene_into_slot(&mut self, host: &EngineHost) {
        if self.scene_closed {
            return;
        }
        self.sync_active_slot_metadata(host);
        let Some(idx) = self.active_scene_idx.filter(|&i| i < self.open_scenes.len()) else {
            return;
        };
        let doc = SceneDoc::from_world_with_settings(
            &host.state.world,
            Some(host.state.settings.clone()),
            Some(host.state.camera.clone()),
        );
        let dirty = self.has_unsaved_changes(host);
        let slot = &mut self.open_scenes[idx];
        slot.dirty = dirty;
        slot.entity_count = host.state.world.entity_count();
        slot.path = self.active_scene_path.clone();
        slot.uri = host.current_scene_uri.clone();
        slot.snapshot = Some(doc);
    }

    fn find_open_scene_by_path(&self, path: &Path) -> Option<usize> {
        let target = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
        self.open_scenes.iter().position(|s| {
            s.path.as_deref().map_or(false, |p| {
                p.to_string_lossy().replace('\\', "/").to_ascii_lowercase() == target
            })
        })
    }

    fn find_open_scene_by_uri(&self, uri: &str) -> Option<usize> {
        let target = uri.replace('\\', "/").to_ascii_lowercase();
        if target.is_empty() {
            return None;
        }
        self.open_scenes
            .iter()
            .position(|s| s.uri.replace('\\', "/").to_ascii_lowercase() == target)
    }

    fn find_open_scene_by_preset(&self, preset_id: &str) -> Option<usize> {
        let target_uri = format!("preset://{}", preset_id.to_ascii_lowercase());
        self.open_scenes.iter().position(|s| {
            s.preset_id
                .as_deref()
                .map_or(false, |p| p.eq_ignore_ascii_case(preset_id))
                || s.uri.to_ascii_lowercase() == target_uri
        })
    }

    /// Register a newly loaded/created scene into `open_scenes` (either appending for multi-open
    /// or replacing the active slot in place).
    fn register_newly_loaded_scene(
        &mut self,
        host: &EngineHost,
        path: Option<PathBuf>,
        preset_id: Option<String>,
        replace_current: bool,
    ) {
        let uri = host.current_scene_uri.clone();
        let name = self.resolved_scene_display_name(host, &uri);
        let entity_count = host.state.world.entity_count();
        if let Some(ref p) = path {
            self.scene_list.record_recent(p);
        }
        self.active_scene_path = path.clone();
        self.scene_closed = false;
        self.saved_revision = host.bus.document_revision();
        self.active_scene_base_dirty = false;
        self.outliner_ui.active_scene_collapsed = false;
        self.outliner_ui.force_rebuild = true;

        if replace_current {
            if let Some(idx) = self.active_scene_idx.filter(|&i| i < self.open_scenes.len()) {
                let slot = &mut self.open_scenes[idx];
                slot.name = name;
                slot.path = path;
                slot.uri = uri;
                slot.preset_id = preset_id;
                slot.dirty = false;
                slot.entity_count = entity_count;
                slot.snapshot = None;
                return;
            }
        }
        let id = self.alloc_open_scene_id();
        self.open_scenes.push(OpenSceneSlot {
            id,
            name,
            path,
            uri,
            preset_id,
            dirty: false,
            entity_count,
            snapshot: None,
        });
        self.active_scene_idx = Some(self.open_scenes.len() - 1);
    }

    /// Switch the active viewport & Outliner to an already-open scene slot at `idx`,
    /// preserving full unsaved edits, render settings, and camera in both scenes.
    fn activate_open_scene_index(
        &mut self,
        idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        if idx >= self.open_scenes.len() {
            return;
        }
        if !self.scene_closed && self.active_scene_idx == Some(idx) {
            return;
        }
        if host.mode.is_playing() {
            host.stop_play();
            self.runtime_ui.focused = false;
            self.runtime_ui.cursor_captured = false;
        }
        self.snapshot_active_scene_into_slot(host);

        let target_doc = self.open_scenes[idx].snapshot.clone();
        let target_path = self.open_scenes[idx].path.clone();
        let target_uri = self.open_scenes[idx].uri.clone();
        let target_dirty = self.open_scenes[idx].dirty;
        let target_name = self.open_scenes[idx].name.clone();

        let load_res = if let Some(doc) = target_doc {
            host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::LoadSceneDoc {
                    doc,
                    reframe: false,
                },
                None,
            )
            .map(|_| ())
        } else if let Some(ref p) = target_path {
            host.load_file(device, queue, p)
        } else {
            Ok(())
        };

        match load_res {
            Ok(()) => {
                self.reset_scene_state();
                self.active_scene_idx = Some(idx);
                self.scene_closed = false;
                self.active_scene_path = target_path;
                host.current_scene_uri = target_uri;
                self.saved_revision = host.bus.document_revision();
                self.active_scene_base_dirty = target_dirty;
                self.outliner_ui.active_scene_collapsed = false;
                self.outliner_ui.force_rebuild = true;
                host.status_message = tf(
                    "shell.switched_open_scene_name",
                    &[("name", &target_name)],
                ) /* Switched to open scene '{name}' */;
            }
            Err(e) => host.status_message = e,
        }
    }

    fn save_open_scene_by_id(&mut self, slot_id: u64, host: &mut EngineHost) {
        let Some(pos) = self.open_scenes.iter().position(|s| s.id == slot_id) else {
            return;
        };
        if !self.scene_closed && self.active_scene_idx == Some(pos) {
            self.quick_save_active_scene(host);
            return;
        }
        let Some(doc) = self.open_scenes[pos].snapshot.clone() else {
            return;
        };
        let target_path = if let Some(p) = self.open_scenes[pos].path.clone() {
            Some(p)
        } else {
            let safe = crate::scene_list::sanitize_scene_file_stem(&self.open_scenes[pos].name);
            let mut dlg = rfd::FileDialog::new()
                .set_file_name(format!("{safe}.ron"))
                .add_filter(t("shell.ron_scene") /* RON Scene */, &["ron"]);
            if let Some(root) = host.project.vfs.project_root() {
                let sdir = root.join(&host.project.manifest.paths.scenes);
                let _ = std::fs::create_dir_all(&sdir);
                dlg = dlg.set_directory(sdir);
            }
            dlg.save_file()
        };
        if let Some(path) = target_path {
            let is_json = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("json"))
                .unwrap_or(false);
            let res = if is_json {
                doc.save_json(&path)
            } else {
                doc.save_ron(&path)
            };
            match res {
                Ok(()) => {
                    self.open_scenes[pos].dirty = false;
                    self.open_scenes[pos].path = Some(path.clone());
                    if let Some(root) = host.project.vfs.project_root() {
                        if let Ok(rel) = path.strip_prefix(root) {
                            self.open_scenes[pos].uri =
                                format!("res://{}", rel.to_string_lossy().replace('\\', "/"));
                        }
                    }
                    self.scene_list.dirty_rescan = true;
                    host.status_message = tf(
                        "shell.saved_watching_path",
                        &[("path", &path.display())],
                    ) /* Saved & watching {path} */;
                }
                Err(e) => host.status_message = e,
            }
        }
    }

    fn close_open_scene_by_id(
        &mut self,
        slot_id: u64,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        let Some(pos) = self.open_scenes.iter().position(|s| s.id == slot_id) else {
            return;
        };
        let was_active = !self.scene_closed && self.active_scene_idx == Some(pos);
        let closed_name = self.open_scenes[pos].name.clone();
        self.open_scenes.remove(pos);

        if !was_active {
            if let Some(cur) = self.active_scene_idx {
                if pos < cur {
                    self.active_scene_idx = Some(cur - 1);
                }
            }
            host.status_message = tf(
                "shell.closed_open_scene_name",
                &[("name", &closed_name)],
            ) /* Closed scene '{name}' */;
            return;
        }

        if host.mode.is_playing() {
            host.stop_play();
            self.runtime_ui.focused = false;
            self.runtime_ui.cursor_captured = false;
        }
        if !self.open_scenes.is_empty() {
            let next_idx = pos.min(self.open_scenes.len() - 1);
            // Force-activate next remaining open scene without snapshotting the removed one
            self.active_scene_idx = None;
            self.scene_closed = true;
            self.activate_open_scene_index(next_idx, device, queue, host);
            host.status_message = tf(
                "shell.closed_open_scene_name",
                &[("name", &closed_name)],
            ) /* Closed scene '{name}' */;
        } else {
            let blank = GameWorld::new(SceneMeta {
                name: "NoScene".to_string(),
                default_res: 0.11,
                default_palette: None,
                background: [0.09, 0.10, 0.13],
            });
            let doc = SceneDoc::from_world(&blank);
            let _ = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::LoadSceneDoc {
                    doc,
                    reframe: false,
                },
                None,
            );
            self.reset_scene_state();
            self.active_scene_idx = None;
            self.scene_closed = true;
            self.active_scene_path = None;
            self.active_scene_base_dirty = false;
            host.current_scene_uri.clear();
            self.saved_revision = host.bus.document_revision();
            host.status_message = t("shell.scene_closed_status") /* Scene closed — create or open a scene from Scene List or File menu */
                .to_string();
        }
    }

    fn apply_scene_rename_entry(
        &mut self,
        host: &mut EngineHost,
        entry: &SceneIndexEntry,
        new_name: &str,
    ) {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return;
        }
        let target_uri = entry.res_uri.replace('\\', "/").to_ascii_lowercase();
        let target_path = entry
            .abs_path
            .as_deref()
            .map(|p| p.to_string_lossy().replace('\\', "/").to_ascii_lowercase());

        // 1. Update any matching open scene slot (and live host world if active)
        for (idx, slot) in self.open_scenes.iter_mut().enumerate() {
            let matched = (!target_uri.is_empty()
                && slot.uri.replace('\\', "/").to_ascii_lowercase() == target_uri)
                || target_path.as_deref().map_or(false, |tp| {
                    slot.path.as_deref().map_or(false, |sp| {
                        sp.to_string_lossy().replace('\\', "/").to_ascii_lowercase() == tp
                    })
                });
            if matched {
                slot.name = trimmed.to_string();
                if let Some(ref mut doc) = slot.snapshot {
                    doc.meta.name = trimmed.to_string();
                }
                if self.active_scene_idx == Some(idx) && !self.scene_closed {
                    host.state.world.meta.name = trimmed.to_string();
                }
            }
        }

        // 2. For writable custom (non-builtin) scene files on disk, also sync `meta.name` in file
        if !entry.is_builtin {
            if let Some(ref p) = entry.abs_path {
                let is_json = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("json"))
                    .unwrap_or(false);
                if let Ok(mut doc) = SceneDoc::load_from_path(p) {
                    doc.meta.name = trimmed.to_string();
                    let _ = if is_json {
                        doc.save_json(p)
                    } else {
                        doc.save_ron(p)
                    };
                }
            }
        }
    }

    fn quick_save_active_scene(&mut self, host: &mut EngineHost) {
        if self.scene_closed {
            return;
        }
        if let Some(existing_path) = self.active_scene_path.clone() {
            let is_json = existing_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("json"))
                .unwrap_or(false);
            self.save_scene_to_path(host, &existing_path, is_json);
        } else {
            let safe_name = crate::scene_list::sanitize_scene_file_stem(&host.state.world.meta.name);
            if let Some(root) = host.project.vfs.project_root() {
                let scenes_dir = root.join(&host.project.manifest.paths.scenes);
                let _ = std::fs::create_dir_all(&scenes_dir);
                if let Some(save_path) = rfd::FileDialog::new()
                    .set_directory(&scenes_dir)
                    .set_file_name(format!("{safe_name}.ron"))
                    .add_filter(t("shell.ron_scene") /* RON Scene */, &["ron"])
                    .save_file()
                {
                    self.save_scene_to_path(host, &save_path, false);
                }
            } else if let Some(p) = rfd::FileDialog::new()
                .set_file_name(format!("{safe_name}.ron"))
                .add_filter(t("shell.ron_scene") /* RON Scene */, &["ron"])
                .save_file()
            {
                self.save_scene_to_path(host, &p, false);
            }
        }
    }

    /// Synchronize initial `active_scene_path`, open-scene slot, & clean saved revision after Studio startup.
    pub fn init_active_scene_from_host(&mut self, host: &EngineHost, initial_path: Option<&Path>) {
        self.scene_list.ensure_scanned(host);
        let mut resolved = initial_path.map(Path::to_path_buf);
        if resolved.is_none() {
            if let Some(rel) = host.current_scene_uri.strip_prefix("res://") {
                if let Some(root) = host.project.vfs.project_root() {
                    let p = root.join(rel);
                    if p.is_file() {
                        resolved = Some(p);
                    }
                }
            }
        }
        self.open_scenes.clear();
        self.active_scene_idx = None;
        let preset_id = host
            .current_scene_uri
            .strip_prefix("preset://")
            .map(|s| s.to_string());
        self.register_newly_loaded_scene(host, resolved, preset_id, false);
    }

    /// Mark the active scene as clean after a load or save operation.
    pub fn mark_scene_clean(&mut self, host: &EngineHost, path: Option<PathBuf>) {
        self.saved_revision = host.bus.document_revision();
        self.active_scene_base_dirty = false;
        self.scene_closed = false;
        if let Some(p) = path {
            self.scene_list.record_recent(&p);
            self.active_scene_path = Some(p.clone());
            if let Some(idx) = self.active_scene_idx.filter(|&i| i < self.open_scenes.len()) {
                self.open_scenes[idx].path = Some(p);
                self.open_scenes[idx].uri = host.current_scene_uri.clone();
                self.open_scenes[idx].dirty = false;
            }
        } else if let Some(idx) = self.active_scene_idx.filter(|&i| i < self.open_scenes.len()) {
            self.open_scenes[idx].dirty = false;
        }
    }

    pub fn open_asset_in_viewer(&mut self, rel_path: String) {
        self.open_asset_in_viewer_with_focus(rel_path, true);
    }

    pub fn open_asset_in_viewer_with_focus(&mut self, rel_path: String, focus: bool) {
        if let Some(pos) = self.viewer_tabs.iter().position(|p| p == &rel_path) {
            self.active_viewer_tab = pos;
        } else {
            self.viewer_tabs.push(rel_path);
            self.active_viewer_tab = self.viewer_tabs.len().saturating_sub(1);
        }
        if focus {
            self.content_drawer_open = false;
            focus_or_open_tab(&mut self.dock_state, EditorTab::AssetViewer);
        }
    }

    pub fn replace_asset_in_viewer(&mut self, old_rel: &str, new_rel: String, focus: bool) {
        if old_rel == new_rel {
            if focus {
                self.open_asset_in_viewer_with_focus(new_rel, true);
            }
            return;
        }
        if let Some(existing_new_idx) = self.viewer_tabs.iter().position(|p| p == &new_rel) {
            if let Some(old_idx) = self.viewer_tabs.iter().position(|p| p == old_rel) {
                self.viewer_tabs.remove(old_idx);
                let adjusted = if old_idx < existing_new_idx {
                    existing_new_idx.saturating_sub(1)
                } else {
                    existing_new_idx
                };
                self.active_viewer_tab = adjusted.min(self.viewer_tabs.len().saturating_sub(1));
            } else {
                self.active_viewer_tab = existing_new_idx;
            }
        } else if let Some(old_idx) = self.viewer_tabs.iter().position(|p| p == old_rel) {
            self.viewer_tabs[old_idx] = new_rel;
            if self.active_viewer_tab == old_idx {
                self.active_viewer_tab = old_idx;
            }
        } else {
            self.viewer_tabs.push(new_rel);
            self.active_viewer_tab = self.viewer_tabs.len().saturating_sub(1);
        }
        if focus {
            self.content_drawer_open = false;
            focus_or_open_tab(&mut self.dock_state, EditorTab::AssetViewer);
        }
    }

    fn viewer_snapshot(&self, host: &EngineHost) -> EditorViewerSnapshot {
        let active_viewer_asset = self.viewer_tabs.get(self.active_viewer_tab).cloned();
        EditorViewerSnapshot {
            current_scene_uri: host.current_scene_uri.clone(),
            open_viewer_assets: self.viewer_tabs.clone(),
            active_viewer_asset,
            is_viewer_open: crate::layout::is_tab_open(&self.dock_state, EditorTab::AssetViewer),
        }
    }

    fn sync_editor_scene_hooks(&mut self, host: &EngineHost) {
        let cur = host.current_scene_uri.clone();
        if cur.is_empty() || cur == self.last_notified_scene_uri {
            return;
        }
        self.last_notified_scene_uri = cur.clone();
        self.related_assets_cache.clear();
        let snap = self.viewer_snapshot(host);
        let actions = self
            .editor_scripts
            .dispatch_scene_loaded(host.project.vfs.as_ref(), &snap, &cur);
        for act in actions {
            match act {
                EditorScriptAction::OpenAsset { rel_path, focus } => {
                    self.open_asset_in_viewer_with_focus(rel_path, focus);
                }
                EditorScriptAction::ReplaceViewerAsset {
                    old_rel,
                    new_rel,
                    focus,
                } => {
                    self.replace_asset_in_viewer(&old_rel, new_rel, focus);
                }
                EditorScriptAction::LoadScene { uri } => {
                    self.project_ui.pending_load_scene_uri = Some(uri);
                }
                EditorScriptAction::Log { source, message } => {
                    engine_debug::global_log_hub().push_structured(
                        engine_debug::LogLevel::Info,
                        engine_debug::LogCategory::Script,
                        None,
                        source,
                        message,
                        None,
                        None,
                        None,
                    );
                }
            }
        }
    }

    fn cached_related_assets(&mut self, host: &EngineHost, key: &str) -> Vec<RelatedAssetLink> {
        if key.is_empty() {
            return Vec::new();
        }
        if let Some(hit) = self.related_assets_cache.get(key) {
            return hit.clone();
        }
        let snap = self.viewer_snapshot(host);
        let links = self
            .editor_scripts
            .query_related_assets(host.project.vfs.as_ref(), &snap, key);
        self.related_assets_cache
            .insert(key.to_string(), links.clone());
        links
    }

    /// Restore `.splax/studio_layout.ron` if present in `project_root`.
    pub fn load_project_layout(&mut self, project_root: Option<&Path>) {
        if let Some(path) = layout_file_path(project_root) {
            if let Some(loaded) = load_layout_ron(&path) {
                self.dock_state = loaded;
            }
        }
    }

    /// Persist the current dock layout to `.splax/studio_layout.ron`.
    pub fn save_project_layout(&self, project_root: Option<&Path>) -> Result<(), String> {
        let Some(path) = layout_file_path(project_root) else {
            return Err(t("shell.read_only_project_splaxpak_cannot") /* Read-only project (.splaxpak): cannot save studio_layout.ron */
            .into());
        };
        save_layout_ron(&self.dock_state, &path)
    }

    fn switch_viewport_tool_tab(&mut self, tab: ViewportToolTab, out: &mut EditorFrameOutput) {
        let was_painting = self.viewport_tool_tab == ViewportToolTab::SplatPaint;
        self.viewport_tool_tab = tab;
        if was_painting && tab != ViewportToolTab::SplatPaint && self.splat_paint.is_dragging() {
            self.splat_paint.end_stroke();
            out.cancel_paint_preview = true;
        }
        match tab {
            ViewportToolTab::SelectGizmo | ViewportToolTab::SplatPaint => {
                self.terrain_brush.mode = TerrainBrushMode::Off;
                self.terrain_brush.end_stroke();
                self.chem_brush.active = false;
                self.chem_brush.end_stroke();
                self.destruct_tool.mode = DestructToolMode::Off;
            }
            ViewportToolTab::TerrainSculpt => {
                self.chem_brush.active = false;
                self.chem_brush.end_stroke();
                self.destruct_tool.mode = DestructToolMode::Off;
            }
            ViewportToolTab::ChemBrush => {
                self.terrain_brush.mode = TerrainBrushMode::Off;
                self.terrain_brush.end_stroke();
                self.destruct_tool.mode = DestructToolMode::Off;
            }
            ViewportToolTab::DestructTool => {
                self.terrain_brush.mode = TerrainBrushMode::Off;
                self.terrain_brush.end_stroke();
                self.chem_brush.active = false;
                self.chem_brush.end_stroke();
            }
        }
    }

    fn active_selection_targets(&self) -> Vec<EntityId> {
        if !self.outliner_ui.multi_selected.is_empty() {
            self.outliner_ui.multi_selected.clone()
        } else if let Some(sel_id) = self.selected_entity {
            vec![sel_id]
        } else {
            Vec::new()
        }
    }

    fn duplicate_selected_entity(&self, _host: &EngineHost, out: &mut EditorFrameOutput) {
        let targets = self.active_selection_targets();
        if !targets.is_empty() {
            out.outliner_actions.duplicate_entities = Some(targets);
        }
    }

    fn toggle_game_view(&mut self) {
        if let Some(prev) = self.saved_gizmo_visibility.take() {
            self.gizmos.visibility = prev;
        } else {
            self.saved_gizmo_visibility = Some(self.gizmos.visibility);
            self.gizmos.visibility = GizmoVisibility::Off;
        }
    }

    fn handle_global_shortcuts(
        &mut self,
        ctx: &egui::Context,
        host: &EngineHost,
        out: &mut EditorFrameOutput,
    ) {
        let wants_kb = ctx.wants_keyboard_input();
        let is_playing = host.mode.is_playing();

        // Ctrl+Space (UE5 Content Drawer) and Ctrl+P (Command Palette) work cleanly unless typing in a text field
        let (
            ctrl_space,
            ctrl_p,
            ctrl_n,
            ctrl_o,
            ctrl_s,
            ctrl_shift_s,
            ctrl_r,
            ctrl_f4,
            ctrl_z,
            ctrl_y,
            ctrl_c,
            ctrl_v,
            ctrl_d,
            key_f,
            key_f2,
            key_del,
            key_g,
            key_esc,
            key_w,
            key_e,
            key_r,
            key_x,
            key_f5,
        ) = ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            let no_mod = !ctrl && !i.modifiers.alt && !i.modifiers.shift && !i.pointer.secondary_down();
            (
                ctrl && i.key_pressed(egui::Key::Space),
                ctrl && i.key_pressed(egui::Key::P),
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::N),
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::O),
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::S),
                ctrl && i.modifiers.shift && i.key_pressed(egui::Key::S),
                ctrl && !i.modifiers.shift && !i.modifiers.alt && i.key_pressed(egui::Key::R),
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::F4),
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                (ctrl && i.key_pressed(egui::Key::Y))
                    || (ctrl && i.modifiers.shift && i.key_pressed(egui::Key::Z)),
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::C),
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::V),
                ctrl && i.key_pressed(egui::Key::D),
                no_mod && i.key_pressed(egui::Key::F),
                i.key_pressed(egui::Key::F2),
                i.key_pressed(egui::Key::Delete),
                no_mod && i.key_pressed(egui::Key::G),
                i.key_pressed(egui::Key::Escape),
                no_mod && i.key_pressed(egui::Key::W),
                no_mod && i.key_pressed(egui::Key::E),
                no_mod && i.key_pressed(egui::Key::R),
                no_mod && i.key_pressed(egui::Key::X),
                i.key_pressed(egui::Key::F5),
            )
        });

        if key_esc && !wants_kb {
            if self.level_tools.is_modal_active() {
                self.level_tools.cancel_mode();
            } else if self.command_palette_open {
                self.command_palette_open = false;
                self.command_palette_query.clear();
            } else if self.content_drawer_open {
                self.content_drawer_open = false;
            } else if self.log_drawer_open {
                self.log_drawer_open = false;
            }
        }

        if wants_kb {
            return;
        }

        if ctrl_space {
            self.content_drawer_open = !self.content_drawer_open;
            if self.content_drawer_open {
                self.log_drawer_open = false;
            }
        }
        if ctrl_p {
            self.command_palette_open = !self.command_palette_open;
            self.command_palette_query.clear();
        }
        if ctrl_s && !self.scene_closed {
            out.quick_save_scene = true;
        }
        if ctrl_r {
            out.refresh_project_assets = true;
        }
        if key_f5 && (is_playing || !self.scene_closed) {
            out.commands.push((
                EngineCommand::SetSimControl {
                    control: if is_playing {
                        SimControl::Stop
                    } else {
                        SimControl::Play
                    },
                },
                None,
            ));
        }
        if ctrl_shift_s && !is_playing && !self.scene_closed {
            let mut dlg = rfd::FileDialog::new()
                .set_file_name("scene.ron")
                .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron"]);
            if let Some(root) = host.project.vfs.project_root() {
                let sdir = root.join(&host.project.manifest.paths.scenes);
                if sdir.is_dir() {
                    dlg = dlg.set_directory(sdir);
                }
            }
            if let Some(p) = dlg.save_file() {
                out.save_ron = Some(p);
            }
        }

        if !is_playing {
            let dirty = self.has_unsaved_changes(host);
            if ctrl_n {
                self.scene_list.open_new_scene_dialog();
            }
            if ctrl_o {
                let mut dlg = rfd::FileDialog::new()
                    .add_filter(t("menu.ron_scene") /* RON Scene */, &["ron", "json"]);
                if let Some(root) = host.project.vfs.project_root() {
                    let sdir = root.join(&host.project.manifest.paths.scenes);
                    if sdir.is_dir() {
                        dlg = dlg.set_directory(sdir);
                    }
                }
                if let Some(p) = dlg.pick_file() {
                    out.open_file = Some(p);
                }
            }
            if ctrl_f4 && !self.scene_closed {
                if dirty {
                    self.scene_list.pending_confirm = Some(PendingSceneTransition::CloseScene);
                } else {
                    out.scene_list_actions.close_current_scene = true;
                }
            }
            if ctrl_z && host.bus.can_undo() {
                out.commands.push((EngineCommand::Undo { steps: 1 }, None));
            }
            if ctrl_y && host.bus.can_redo() {
                out.commands.push((EngineCommand::Redo { steps: 1 }, None));
            }
            if ctrl_c {
                let targets = self.active_selection_targets();
                if !targets.is_empty() {
                    let copied = capture_clipboard_subtrees(&host.state.world, &targets);
                    let count = copied.len();
                    self.outliner_ui.clipboard = copied;
                    if count > 0 {
                        out.outliner_actions.status_message = Some(tf(
                            "shell.copied_entities_status",
                            &[("count", &count)],
                        ) /* Copied {count} object(s) to clipboard */);
                    }
                }
            }
            if ctrl_v && !self.outliner_ui.clipboard.is_empty() {
                let target_parent = self
                    .selected_entity
                    .and_then(|sel| host.state.world.parent_of(sel));
                out.outliner_actions.paste_clipboard = Some(target_parent);
            }
            if ctrl_d {
                self.duplicate_selected_entity(host, out);
            }
            if key_f {
                if let Some(sel_id) = self.selected_entity {
                    out.outliner_actions.focus_entity = Some(sel_id);
                } else {
                    out.commands.push((EngineCommand::FrameCamera, None));
                }
            }
            if key_f2 {
                if let Some(sel_id) = self.selected_entity {
                    if let Some(e) = host.state.world.hecs_entity(sel_id) {
                        let name = host
                            .state
                            .world
                            .ecs
                            .get::<&engine_ecs::components::Name>(e)
                            .map(|n| n.0.clone())
                            .unwrap_or_else(|_| format!("Entity_{}", sel_id.0));
                        self.outliner_ui.begin_rename(sel_id, name);
                        out.focus_tab = Some(EditorTab::Hierarchy);
                    }
                }
            }
            if key_del {
                let targets = self.active_selection_targets();
                if !targets.is_empty() {
                    out.outliner_actions.delete_entities = Some(targets);
                }
            }
            if key_g {
                self.toggle_game_view();
            }
            if key_w {
                self.level_tools.cancel_mode();
                self.gizmos.mode = GizmoMode::Translate;
                if self.gizmos.visibility == GizmoVisibility::Off {
                    self.gizmos.visibility = GizmoVisibility::Selected;
                }
            }
            if key_e {
                self.level_tools.cancel_mode();
                self.gizmos.mode = GizmoMode::Rotate;
                if self.gizmos.visibility == GizmoVisibility::Off {
                    self.gizmos.visibility = GizmoVisibility::Selected;
                }
            }
            if key_r {
                self.level_tools.cancel_mode();
                self.gizmos.mode = GizmoMode::Scale;
                if self.gizmos.visibility == GizmoVisibility::Off {
                    self.gizmos.visibility = GizmoVisibility::Selected;
                }
            }
            if key_x {
                self.gizmos.space = self.gizmos.space.toggle();
            }
        }
    }

    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        host: &mut EngineHost,
        viewport: &EditorViewport,
        runtime_viewport: &EditorViewport,
    ) -> EditorFrameOutput {
        let mut out = EditorFrameOutput::default();
        self.asset_preview.begin_frame();
        self.sync_editor_scene_hooks(host);
        if let Some(remote_eid) = host.pending_editor_select_entity.take() {
            self.selected_entity = Some(remote_eid);
            out.focus_tab = Some(EditorTab::Inspector);
        }

        // Pre-query script-provided related asset links (cached per path -> zero Luau overhead on steady frames)
        let status_related_links = self.cached_related_assets(host, &host.current_scene_uri);
        let content_selected_related = self
            .content_browser
            .selected_rel
            .clone()
            .map(|sel| self.cached_related_assets(host, &sel))
            .unwrap_or_default();
        let active_viewer_related = self
            .viewer_tabs
            .get(self.active_viewer_tab)
            .cloned()
            .map(|rel| self.cached_related_assets(host, &rel))
            .unwrap_or_default();

        // Global UE5 Editor shortcuts (before input forwarding so Ctrl+Space / Ctrl+P stay responsive)
        self.handle_global_shortcuts(ctx, host, &mut out);

        // Forward Play-mode (or active Rebind-listening) keyboard input to `host.input`
        let listening_rebind = matches!(
            host.enhanced_input.rebind_state,
            engine_input::RebindListenState::Listening { .. }
        );
        if (host.mode.is_playing() || listening_rebind)
            && !ctx.wants_keyboard_input()
            && !self.command_palette_open
            && !self.gm_console.open
        {
            sync_egui_keys_to_input(ctx, &mut host.input);
            if listening_rebind && !host.mode.is_playing() {
                host.enhanced_input.sync_from_legacy(&host.input);
                host.enhanced_input.tick(1.0 / 60.0);
                host.input.clear_edge_triggers();
                host.enhanced_input.clear_edge_triggers();
            }
        } else {
            host.input.clear_all();
        }

        // ── 1. UE5 Top Menu Bar ──
        self.scene_list.ensure_scanned(host);
        self.sync_active_slot_metadata(host);
        let open_scene_summaries = self.build_open_scene_summaries(host);
        let has_unsaved_changes = self.has_unsaved_changes(host);
        let has_active_scene_path = self.active_scene_path.is_some();
        let mut menu_actions = MenuBarActions::default();
        egui::TopBottomPanel::top("ue5_menu_bar")
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_VOID)
                    .inner_margin(egui::Margin::symmetric(8, 3))
                    .stroke(egui::Stroke::new(1.0, theme::BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                draw_menu_bar(
                    ui,
                    host,
                    &self.dock_state,
                    self.selected_entity,
                    &mut self.project_ui,
                    &mut self.layout_ui,
                    &mut self.export_gltf_mode,
                    &self.ipc_endpoint,
                    &self.scene_list.recent_scenes,
                    self.scene_closed,
                    has_unsaved_changes,
                    has_active_scene_path,
                    &mut menu_actions,
                );
            });

        // ── 2. UE5 Main Toolbar ──
        egui::TopBottomPanel::top("ue5_main_toolbar")
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_WINDOW)
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .stroke(egui::Stroke::new(1.0, theme::BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                draw_main_toolbar(
                    ui,
                    host,
                    self.play_tool,
                    &mut self.project_ui,
                    &mut menu_actions,
                );
            });

        // ── 3. UE5 Bottom Status Bar (Content Drawer + Output Log triggers) ──
        let log_error_count = engine_debug::global_log_hub().error_count() as usize;

        let status_bar_resp = egui::TopBottomPanel::bottom("ue5_status_bar")
            .frame(
                egui::Frame::new()
                    .fill(theme::BG_VOID)
                    .inner_margin(egui::Margin::symmetric(8, 3))
                    .stroke(egui::Stroke::new(1.0, theme::BORDER_SUBTLE)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    if icons::icon_label_button(
                        ui,
                        IconKind::FolderOpen,
                        if self.content_drawer_open {
                            theme::ACCENT_BLUE
                        } else {
                            egui::Color32::from_rgb(222, 180, 92)
                        },
                        t("shell.content_drawer") /* Content Drawer */,
                        self.content_drawer_open,
                    )
                    .on_hover_text(t("shell.toggle_ue5_content_drawer_ctrl") /* Toggle UE5 Content Drawer (Ctrl+Space) */)
                    .clicked()
                    {
                        self.content_drawer_open = !self.content_drawer_open;
                        if self.content_drawer_open {
                            self.log_drawer_open = false;
                        }
                    }

                    let log_label = if log_error_count > 0 {
                        tf("shell.output_log_log_error_count", &[("log_error_count", &log_error_count)]) /* Output Log ({log_error_count}) */
                    } else {
                        t("shell.output_log") /* Output Log */.to_string()
                    };
                    if icons::icon_label_button(
                        ui,
                        IconKind::Log,
                        if log_error_count > 0 {
                            theme::ERROR_RED
                        } else if self.log_drawer_open {
                            theme::ACCENT_BLUE
                        } else {
                            theme::TEXT_SECONDARY
                        },
                        &log_label,
                        self.log_drawer_open,
                    )
                    .on_hover_text(t("shell.toggle_floating_output_log_drawer") /* Toggle Floating Output Log Drawer */)
                    .clicked()
                    {
                        self.log_drawer_open = !self.log_drawer_open;
                        if self.log_drawer_open {
                            self.content_drawer_open = false;
                        }
                    }

                    ui.separator();

                    if self.scene_closed {
                        ui.label(
                            egui::RichText::new(
                                t("scene_list.no_scene_open") /* No Scene Open */,
                            )
                            .size(11.0)
                            .color(theme::PAUSE_AMBER),
                        );
                    } else {
                        let scene_display = if has_unsaved_changes {
                            format!("{} *", host.state.world.meta.name)
                        } else {
                            host.state.world.meta.name.clone()
                        };
                        ui.label(
                            egui::RichText::new(tf("shell.scene_name", &[("name", &scene_display)]) /* Scene: {name} */)
                                .size(11.0)
                                .color(if has_unsaved_changes {
                                    theme::PAUSE_AMBER
                                } else {
                                    theme::TEXT_SECONDARY
                                }),
                        );
                    }
                    for link in &status_related_links {
                        let target_kind = crate::content_browser::classify_asset_path(&link.path);
                        let (icon, color) = match link.action {
                            RelatedAssetAction::LoadScene => (IconKind::Scene, theme::CAT_SCENE),
                            RelatedAssetAction::View => (target_kind.icon(), target_kind.color()),
                        };
                        if icons::icon_label_button(ui, icon, color, &link.label, false)
                            .on_hover_text(format!("res://{}", link.path))
                            .clicked()
                        {
                            match link.action {
                                RelatedAssetAction::LoadScene => {
                                    self.project_ui.pending_load_scene_uri =
                                        Some(format!("res://{}", link.path));
                                }
                                RelatedAssetAction::View => {
                                    out.open_in_viewer = Some(link.path.clone());
                                }
                            }
                        }
                    }
                    ui.separator();
                    ui.label(
                        egui::RichText::new(&host.status_message)
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let tab_count = self.dock_state.iter_all_tabs().count();
                        ui.label(
                            egui::RichText::new(tf("shell.ctrl_space_drawer_ctrl_p", &[("tab_count", &tab_count)]) /* Ctrl+Space Drawer · Ctrl+P Search · {tab_count} panels */)
                                .size(10.5)
                                .color(theme::TEXT_MUTED),
                        );
                    });
                });
            });
        let status_bar_height = status_bar_resp.response.rect.height();

        // ── 4. Docked Multi-Pane Workspace (or Maximized RunTime while Playing) ──
        let mut viewer = StudioTabViewer {
            host,
            viewport,
            runtime_viewport,
            selected_entity: &mut self.selected_entity,
            play_tool: self.play_tool,
            viewport_tool_tab: &mut self.viewport_tool_tab,
            gizmos: &mut self.gizmos,
            saved_gizmo_visibility: &mut self.saved_gizmo_visibility,
            splat_paint: &mut self.splat_paint,
            terrain_brush: &mut self.terrain_brush,
            chem_brush: &mut self.chem_brush,
            destruct_tool: &mut self.destruct_tool,
            inspector_ui: &mut self.inspector_ui,
            outliner_ui: &mut self.outliner_ui,
            scene_list: &mut self.scene_list,
            open_scenes: &open_scene_summaries,
            scene_closed: self.scene_closed,
            content_browser: &mut self.content_browser,
            asset_preview: &mut self.asset_preview,
            related_for_content_selected: &content_selected_related,
            related_for_active_viewer: &active_viewer_related,
            viewer_tabs: &mut self.viewer_tabs,
            active_viewer_tab: &mut self.active_viewer_tab,
            timeline_ui: &mut self.timeline_ui,
            sequencer_ui: &mut self.sequencer_ui,
            audio_mixer_ui: &mut self.audio_mixer_ui,
            input_panel_ui: &mut self.input_panel_ui,
            element_debug: &mut self.element_debug,
            character_3c: &mut self.character_3c,
            physics_panel: &mut self.physics_panel,
            gm_console: &mut self.gm_console,
            debug_panel_ui: &mut self.debug_panel_ui,
            env_panel_ui: &mut self.env_panel_ui,
            post_panel_ui: &mut self.post_panel_ui,
            project_ui: &mut self.project_ui,
            runtime_ui: &mut self.runtime_ui,
            level_tools: &mut self.level_tools,
            fly_cam: &mut self.fly_cam,
            collapsed_nodes: &mut self.collapsed_nodes,
            checkpoint_name: &mut self.checkpoint_name,
            out: &mut out,
        };
        if viewer.runtime_ui.maximize_on_play && viewer.host.mode.is_playing() {
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(theme::BG_VOID).inner_margin(egui::Margin::same(4)))
                .show(ctx, |ui| {
                    viewer.ui_runtime(ui);
                });
        } else {
            DockArea::new(&mut self.dock_state)
                .style(theme::ue5_dock_style(ctx.style().as_ref()))
                .show(ctx, &mut viewer);
        }

        // ── 5. Floating UE5 Content Drawer (`Ctrl+Space`) ──
        let screen_rect = ctx.screen_rect();
        if !host.mode.is_playing() && self.gm_console.open {
            self.gm_console.close();
        } else if self.gm_console.open && !out.runtime_viewport_visible {
            self.character_3c.ensure_project_config_loaded(host);
            let bookmarks = self.character_3c.active_bookmarks(host);
            let spawn_pos = host
                .active_character_entity_id(self.selected_entity)
                .and_then(|cid| host.character_pos_yaw(cid))
                .map(|(_, _, sp)| sp)
                .unwrap_or([0.0, 0.08, 0.0]);
            draw_gm_console_overlay(
                ctx,
                screen_rect,
                &mut self.gm_console,
                &bookmarks,
                spawn_pos,
                &mut out.gm_actions,
            );
        }
        if self.content_drawer_open {
            let drawer_h = (screen_rect.height() * 0.40).clamp(260.0, 440.0);
            let mut drawer_actions = ContentBrowserActions::default();
            let area_resp = egui::Area::new(egui::Id::new("ue5_content_drawer_overlay"))
                .order(egui::Order::Foreground)
                .anchor(
                    egui::Align2::LEFT_BOTTOM,
                    egui::vec2(4.0, -(status_bar_height + 2.0)),
                )
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme::BG_PANEL)
                        .stroke(egui::Stroke::new(1.5, theme::ACCENT_BLUE))
                        .corner_radius(egui::CornerRadius {
                            nw: 6,
                            ne: 6,
                            sw: 0,
                            se: 0,
                        })
                        .inner_margin(egui::Margin::same(8))
                        .shadow(egui::Shadow {
                            offset: [0, -4],
                            blur: 14,
                            spread: 2,
                            color: egui::Color32::from_black_alpha(150),
                        })
                        .show(ui, |ui| {
                            ui.set_min_size(egui::vec2((screen_rect.width() - 24.0).max(320.0), drawer_h));
                            ui.set_max_size(egui::vec2((screen_rect.width() - 24.0).max(320.0), drawer_h));
                            drawer_actions = draw_content_browser(
                                ui,
                                host,
                                self.selected_entity,
                                &mut self.content_browser,
                                &mut self.asset_preview,
                                &content_selected_related,
                                true,
                            );
                        });
                });

            apply_content_browser_actions(
                drawer_actions,
                &mut self.dock_state,
                &mut self.content_drawer_open,
                &mut self.project_ui,
                &mut out,
            );

            // Auto-close Content Drawer if user clicks outside while NOT dragging an asset
            if self.content_browser.dragged_asset_uri.is_none()
                && ctx.input(|i| i.pointer.primary_clicked())
            {
                if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                    let over_drawer = area_resp.response.rect.contains(pos);
                    let over_status = status_bar_resp.response.rect.contains(pos);
                    if !over_drawer
                        && !over_status
                        && !ctx.memory(|m| m.any_popup_open())
                    {
                        self.content_drawer_open = false;
                    }
                }
            }
        }

        // ── 6. Floating UE5 Output Log Drawer ──
        if self.log_drawer_open {
            let drawer_h = (screen_rect.height() * 0.34).clamp(220.0, 380.0);
            let mut dock_log = false;
            let mut close_log = false;
            egui::Area::new(egui::Id::new("ue5_log_drawer_overlay"))
                .order(egui::Order::Foreground)
                .anchor(
                    egui::Align2::LEFT_BOTTOM,
                    egui::vec2(4.0, -(status_bar_height + 2.0)),
                )
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme::BG_PANEL)
                        .stroke(egui::Stroke::new(1.5, theme::BORDER_STRONG))
                        .corner_radius(egui::CornerRadius {
                            nw: 6,
                            ne: 6,
                            sw: 0,
                            se: 0,
                        })
                        .inner_margin(egui::Margin::same(8))
                        .shadow(egui::Shadow {
                            offset: [0, -4],
                            blur: 14,
                            spread: 2,
                            color: egui::Color32::from_black_alpha(150),
                        })
                        .show(ui, |ui| {
                            ui.set_min_size(egui::vec2((screen_rect.width() - 24.0).max(320.0), drawer_h));
                            ui.set_max_size(egui::vec2((screen_rect.width() - 24.0).max(320.0), drawer_h));
                            ui.horizontal(|ui| {
                                icons::draw_inline_icon(ui, 13.0, IconKind::Log, theme::ACCENT_BLUE);
                                ui.strong(t("shell.output_log") /* Output Log */);
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button(t("shell.close") /* Close */).clicked() {
                                        close_log = true;
                                    }
                                    if icons::icon_label_button(
                                        ui,
                                        IconKind::Pin,
                                        theme::ACCENT_BLUE,
                                        t("shell.dock_in_layout") /* Dock in Layout */,
                                        false,
                                    )
                                    .clicked()
                                    {
                                        dock_log = true;
                                    }
                                });
                            });
                            ui.separator();
                            draw_enhanced_console_panel(
                                ui,
                                host,
                                &mut self.debug_panel_ui,
                                &mut self.checkpoint_name,
                                &mut out.commands,
                            );
                        });
                });
            if dock_log {
                self.log_drawer_open = false;
                focus_or_open_tab(&mut self.dock_state, EditorTab::ConsoleAndHistory);
            } else if close_log {
                self.log_drawer_open = false;
            }
        }

        // ── 7. Command Palette, Shortcuts & Project Settings Modals ──
        draw_command_palette(
            ctx,
            &mut self.command_palette_open,
            &mut self.command_palette_query,
            host,
            &self.content_browser,
            self.selected_entity,
            &mut menu_actions,
        );
        draw_shortcuts_modal(ctx, &mut self.show_shortcuts_modal);
        if let Some(focus_tab) =
            crate::tool_docs_panel::draw_tool_docs_window(ctx, &mut self.tool_docs)
        {
            out.focus_tab = Some(focus_tab);
        }
        crate::element_preview::draw_element_preview_floating_window(
            ctx,
            host,
            &mut self.element_debug,
            &mut out.element_actions,
        );
        draw_project_settings_modal(ctx, host, &mut self.project_ui);
        draw_scene_lifecycle_modals(ctx, host, &mut self.scene_list, &mut out.scene_list_actions);

        // ── 8. Apply MenuBar / Toolbar / Command Palette Actions ──
        handle_view_mode_shortcuts(ctx, &host.state.settings, &mut out.commands);
        out.commands.extend(menu_actions.commands);
        if menu_actions.quick_save_scene && !self.scene_closed {
            out.quick_save_scene = true;
        }
        if menu_actions.open_new_scene_dialog {
            self.scene_list.open_new_scene_dialog();
        }
        if menu_actions.close_scene && !self.scene_closed {
            if has_unsaved_changes {
                self.scene_list.pending_confirm = Some(PendingSceneTransition::CloseScene);
            } else {
                out.scene_list_actions.close_current_scene = true;
            }
        }
        if menu_actions.revert_scene && !self.scene_closed && self.active_scene_path.is_some() {
            if has_unsaved_changes {
                self.scene_list.pending_confirm = Some(PendingSceneTransition::RevertScene);
            } else {
                out.scene_list_actions.revert_current_scene = true;
            }
        }
        if menu_actions.new_empty_scene {
            out.scene_list_actions.create_new_scene = Some((
                "UntitledScene".to_string(),
                NewSceneTemplate::Empty,
                None,
                GROUP_ID_DEFAULT.to_string(),
            ));
        }
        if let Some(p) = menu_actions.open_file {
            out.open_file = Some(p);
        }
        if let Some(p) = menu_actions.import_3d_asset {
            out.import_3d_asset = Some(p);
        }
        if let Some(p) = menu_actions.import_whitebox_asset {
            out.import_whitebox_asset = Some(p);
        }
        if let Some(e) = menu_actions.export_3d_asset {
            out.export_3d_asset = Some(e);
        }
        if let Some(p) = menu_actions.save_ron {
            out.save_ron = Some(p);
        }
        if let Some(p) = menu_actions.save_json {
            out.save_json = Some(p);
        }
        if let Some(p) = menu_actions.export_png_native {
            out.export_png_native = Some(p);
        }
        if let Some(p) = menu_actions.export_png_upscaled {
            out.export_png_upscaled = Some(p);
        }
        if let Some(preset) = menu_actions.switch_preset {
            self.dock_state = build_preset_dock(preset);
            self.layout_ui.active_layout_name = None;
            out.status_message_override = Some(tf("shell.switched_workspace_to_label", &[("label", &preset.label())]) /* Switched workspace to '{label}' */);
        }
        if let Some(tab) = menu_actions.toggle_tab {
            toggle_tab(&mut self.dock_state, tab);
        }
        if let Some(tab) = menu_actions.focus_tab {
            focus_or_open_tab(&mut self.dock_state, tab);
        }
        if menu_actions.save_layout {
            let root = host.project.vfs.project_root();
            let res = if let Some(ref active_name) = self.layout_ui.active_layout_name.clone() {
                save_named_layout(&self.dock_state, root, active_name).map(|_| ())
            } else {
                self.save_project_layout(root)
            };
            match res {
                Ok(()) => {
                    self.layout_ui.dirty_rescan = true;
                    out.status_message_override = Some(
                        t("shell.saved_layout_splax_studio_layout") /* Saved layout to .splax/studio_layout.ron */
                            .into(),
                    );
                }
                Err(e) => {
                    out.status_message_override = Some(e);
                }
            }
        }
        if let Some(name) = menu_actions.save_named_layout {
            match save_named_layout(&self.dock_state, host.project.vfs.project_root(), &name) {
                Ok((saved_name, _)) => {
                    self.layout_ui.active_layout_name = Some(saved_name.clone());
                    self.layout_ui.dirty_rescan = true;
                    out.status_message_override = Some(tf(
                        "shell.saved_named_layout",
                        &[("name", &saved_name)],
                    ) /* Saved layout '{name}' */);
                }
                Err(e) => {
                    out.status_message_override = Some(e);
                }
            }
        }
        if let Some(name) = menu_actions.load_named_layout {
            match load_named_layout(host.project.vfs.project_root(), &name) {
                Ok(dock) => {
                    self.dock_state = dock;
                    self.layout_ui.active_layout_name = Some(name.clone());
                    out.status_message_override = Some(tf(
                        "shell.loaded_named_layout",
                        &[("name", &name)],
                    ) /* Loaded layout '{name}' */);
                }
                Err(e) => {
                    out.status_message_override = Some(e);
                }
            }
        }
        if let Some(name) = menu_actions.delete_named_layout {
            match delete_named_layout(host.project.vfs.project_root(), &name) {
                Ok(()) => {
                    if self.layout_ui.active_layout_name.as_deref() == Some(name.as_str()) {
                        self.layout_ui.active_layout_name = None;
                    }
                    self.layout_ui.dirty_rescan = true;
                    out.status_message_override = Some(tf(
                        "shell.deleted_named_layout",
                        &[("name", &name)],
                    ) /* Deleted layout '{name}' */);
                }
                Err(e) => {
                    out.status_message_override = Some(e);
                }
            }
        }
        if let Some(path) = menu_actions.load_layout_file {
            match load_layout_ron(&path) {
                Some(dock) => {
                    self.dock_state = dock;
                    let stem = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .map(str::to_string);
                    self.layout_ui.active_layout_name = stem;
                    let _ = self.save_project_layout(host.project.vfs.project_root());
                    out.status_message_override = Some(tf(
                        "shell.loaded_layout_file",
                        &[("path", &path.display().to_string())],
                    ) /* Loaded layout from '{path}' */);
                }
                None => {
                    out.status_message_override = Some(tf(
                        "shell.failed_load_layout_file",
                        &[("path", &path.display().to_string())],
                    ) /* Failed to load valid layout from '{path}' */);
                }
            }
        }
        if let Some(path) = menu_actions.export_layout_file {
            match save_layout_ron(&self.dock_state, &path) {
                Ok(()) => {
                    out.status_message_override = Some(tf(
                        "shell.exported_layout_file",
                        &[("path", &path.display().to_string())],
                    ) /* Exported layout to '{path}' */);
                }
                Err(e) => {
                    out.status_message_override = Some(e);
                }
            }
        }
        if menu_actions.reset_layout {
            self.dock_state = build_preset_dock(WorkspacePreset::DefaultUe5);
            self.layout_ui.active_layout_name = None;
            out.status_message_override = Some(
                t("shell.reset_workspace_default_ue5_layout") /* Reset workspace to Default UE5 Layout */
                .into(),
            );
        }
        if menu_actions.toggle_content_drawer {
            self.content_drawer_open = !self.content_drawer_open;
            if self.content_drawer_open {
                self.log_drawer_open = false;
            }
        }
        if menu_actions.toggle_log_drawer {
            self.log_drawer_open = !self.log_drawer_open;
            if self.log_drawer_open {
                self.content_drawer_open = false;
            }
        }
        if menu_actions.open_command_palette {
            self.command_palette_open = true;
            self.command_palette_query.clear();
        }
        if menu_actions.open_shortcuts_modal {
            self.show_shortcuts_modal = true;
        }
        if menu_actions.open_tool_docs {
            self.tool_docs.open = true;
        }
        if let Some(doc_tab) = out.open_tool_docs {
            self.tool_docs.open_for_tab(doc_tab);
        }
        if menu_actions.launch_external_harness {
            out.launch_external_harness = true;
        }
        if menu_actions.duplicate_selected {
            self.duplicate_selected_entity(host, &mut out);
        }
        if menu_actions.delete_selected {
            let targets = self.active_selection_targets();
            if !targets.is_empty() {
                out.outliner_actions.delete_entities = Some(targets);
            }
        }
        if menu_actions.rename_selected {
            if let Some(sel_id) = self.selected_entity {
                if let Some(e) = host.state.world.hecs_entity(sel_id) {
                    let name = host
                        .state
                        .world
                        .ecs
                        .get::<&engine_ecs::components::Name>(e)
                        .map(|n| n.0.clone())
                        .unwrap_or_else(|_| format!("Entity_{}", sel_id.0));
                    self.outliner_ui.begin_rename(sel_id, name);
                    focus_or_open_tab(&mut self.dock_state, EditorTab::Hierarchy);
                }
            }
        }
        if menu_actions.frame_selected {
            if let Some(sel_id) = self.selected_entity {
                out.outliner_actions.focus_entity = Some(sel_id);
            } else {
                out.commands.push((EngineCommand::FrameCamera, None));
            }
        }
        if menu_actions.init_export_presets {
            out.init_export_presets = true;
        }
        if let Some(target) = menu_actions.run_build_target {
            out.run_build_target = Some(target);
            self.log_drawer_open = true;
            self.content_drawer_open = false;
        }
        if menu_actions.refresh_project_assets {
            out.refresh_project_assets = true;
        }
        if menu_actions.reload_scripts {
            out.reload_scripts = true;
        }
        if menu_actions.regen_luau_stubs {
            out.regen_luau_stubs = true;
        }
        if let Some(tab) = menu_actions.set_viewport_tool_tab {
            self.switch_viewport_tool_tab(tab, &mut out);
        }
        if let Some(pt) = menu_actions.set_play_tool {
            self.play_tool = pt;
        }
        if let Some(uri) = menu_actions.open_scene_uri {
            self.project_ui.pending_load_scene_uri = Some(uri);
        }
        if let Some(uri) = menu_actions.spawn_prefab_uri {
            self.project_ui.pending_instantiate_prefab_uri = Some(uri);
        }
        if let Some(rel) = menu_actions.open_in_viewer {
            out.open_in_viewer = Some(rel);
        }
        if let Some(msg) = menu_actions.status_message {
            out.status_message_override = Some(msg);
        }

        if let Some((path, entity_id, fmt_opt, mode_opt)) =
            self.inspector_ui.pending_export_asset.take()
        {
            out.export_3d_asset = Some((
                path,
                entity_id,
                fmt_opt,
                mode_opt.unwrap_or(self.export_gltf_mode),
            ));
        }
        if let Some(msg) = self.inspector_ui.pending_status_message.take() {
            out.status_message_override = Some(msg);
        }

        if let Some(rel_path) = out.open_in_viewer.take() {
            self.open_asset_in_viewer(rel_path);
        }
        if let Some(tab) = out.focus_tab.take() {
            focus_or_open_tab(&mut self.dock_state, tab);
        }

        if let Some(path) = out.import_whitebox_asset.take() {
            self.import_dialog.open_for_path_with_whitebox(path, true);
        }
        if let Some(path) = out.import_3d_asset.take() {
            self.import_dialog.open_for_path(path);
        }
        if let Some(confirmed) = self.import_dialog.show(ctx) {
            out.confirmed_import = Some(confirmed);
        }

        // Clear Content Browser & Place Actors drag payloads at end of frame once pointer is released
        if self.content_browser.dragged_asset_uri.is_some()
            && !ctx.input(|i| i.pointer.any_down())
        {
            self.content_browser.dragged_asset_uri = None;
        }
        if self.level_tools.dragging_actor_template_id.is_some()
            && !ctx.input(|i| i.pointer.any_down())
        {
            self.level_tools.dragging_actor_template_id = None;
        }

        out
    }

    /// Reset transient editor selection / timeline / viewport tool state after loading a new scene.
    pub fn reset_scene_state(&mut self) {
        self.selected_entity = None;
        self.viewport_tool_tab = ViewportToolTab::SelectGizmo;
        self.timeline_ui = TimelineUiState::default();
        self.sequencer_ui = SequencerUiState::default();
        self.splat_paint = SplatPaintToolState::default();
        self.terrain_brush = TerrainBrushUiState::default();
        self.chem_brush = ChemBrushState::default();
        self.destruct_tool = DestructToolState::default();
        self.level_tools.cancel_mode();
        self.fly_cam.reset_motion();
    }

    /// Save the active world (with render settings & editor camera) to `path` and clear the dirty flag.
    fn save_scene_to_path(&mut self, host: &mut EngineHost, path: &Path, as_json: bool) {
        let doc = SceneDoc::from_world_with_settings(
            &host.state.world,
            Some(host.state.settings.clone()),
            Some(host.state.camera.clone()),
        );
        let res = if as_json {
            doc.save_json(path)
        } else {
            doc.save_ron(path)
        };
        match res {
            Ok(()) => {
                host.reloader.watch(path.to_path_buf());
                if let Some(root) = host.project.vfs.project_root() {
                    if let Ok(rel) = path.strip_prefix(root) {
                        host.current_scene_uri =
                            format!("res://{}", rel.to_string_lossy().replace('\\', "/"));
                    }
                }
                self.mark_scene_clean(host, Some(path.to_path_buf()));
                self.scene_list.dirty_rescan = true;
                self.content_browser.dirty_rescan = true;
                host.status_message = tf(
                    "shell.saved_watching_path",
                    &[("path", &path.display())],
                ) /* Saved & watching {path} */;
            }
            Err(e) => host.status_message = e,
        }
    }

    /// Ensure an editable scene is open before placing a whitebox/asset when the workspace has no open scene.
    fn ensure_scene_open_for_whitebox(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
        hint_name: &str,
    ) {
        if !self.scene_closed {
            return;
        }
        let scene_name = if hint_name.trim().is_empty() {
            "WhiteboxLevel".to_string()
        } else {
            format!("{}_Level", hint_name.trim())
        };
        let world = build_new_scene_world(&scene_name, NewSceneTemplate::WhiteboxLevel);
        let doc = SceneDoc::from_world(&world);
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
            self.reset_scene_state();
            host.current_scene_uri.clear();
            self.register_newly_loaded_scene(host, None, None, false);
        }
    }

    /// Tag a newly imported entity as a whitebox reference and optionally frame the editor camera on it.
    fn finalize_whitebox_entity(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
        eid: EntityId,
        source_path: &Path,
        auto_frame: bool,
    ) {
        let mut tags: Vec<String> = host
            .state
            .world
            .hecs_entity(eid)
            .and_then(|he| host.state.world.ecs.get::<&Tags>(he).ok().map(|t| t.0.clone()))
            .unwrap_or_default();
        for extra in ["whitebox", "reference"] {
            if !tags.iter().any(|t| t.eq_ignore_ascii_case(extra)) {
                tags.push(extra.to_string());
            }
        }
        if let Some(ext) = source_path.extension().and_then(|s| s.to_str()) {
            let low = ext.to_ascii_lowercase();
            if !low.is_empty() && !tags.iter().any(|t| t.eq_ignore_ascii_case(&low)) {
                tags.push(low);
            }
        }
        let patch = EntityPatch {
            tags: Some(tags),
            ..Default::default()
        };
        let _ = host.execute_command(
            device,
            queue,
            CommandSource::Ui,
            EngineCommand::PatchEntity { id: eid, patch },
            None,
        );
        if auto_frame {
            let _ = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::FrameCamera,
                None,
            );
        }
    }

    pub fn apply_output(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
        out: EditorFrameOutput,
    ) {
        let mut had_paint_commit = false;
        for (cmd, coalesce) in out.commands {
            let auto_select = matches!(cmd, EngineCommand::SpawnEntity { .. });
            let preset_name_opt = match &cmd {
                EngineCommand::LoadPreset { name } => Some(name.clone()),
                _ => None,
            };
            let is_load_preset = preset_name_opt.is_some();
            let resets_scene = matches!(
                cmd,
                EngineCommand::LoadPreset { .. }
                    | EngineCommand::LoadSceneDoc { .. }
                    | EngineCommand::PcgCompileWorld {
                        replace_world: true,
                        ..
                    }
            );
            if let Some(ref preset_name) = preset_name_opt {
                if let Some(existing_idx) = self.find_open_scene_by_preset(preset_name) {
                    self.activate_open_scene_index(existing_idx, device, queue, host);
                    continue;
                }
                if !self.scene_closed {
                    self.snapshot_active_scene_into_slot(host);
                }
            }
            let was_playing_before_cmd = host.mode.is_playing();
            let entering_play = matches!(
                cmd,
                EngineCommand::SetSimControl {
                    control: SimControl::Play | SimControl::Pause,
                } | EngineCommand::StepSim { .. }
            );
            let stopping_play = matches!(
                cmd,
                EngineCommand::SetSimControl {
                    control: SimControl::Stop | SimControl::Edit,
                }
            );
            let cancels_active_paint = entering_play
                || matches!(
                    cmd,
                    EngineCommand::Undo { .. }
                        | EngineCommand::Redo { .. }
                        | EngineCommand::Rollback { .. }
                );
            if cancels_active_paint && self.splat_paint.is_dragging() {
                self.splat_paint.end_stroke();
                host.cancel_paint_preview(device, queue);
            }
            if matches!(
                cmd,
                EngineCommand::SplatPaintStroke { .. }
                    | EngineCommand::SplatPaintClear { .. }
                    | EngineCommand::SplatPaintSetPalette { .. }
                    | EngineCommand::Undo { .. }
                    | EngineCommand::Redo { .. }
                    | EngineCommand::Rollback { .. }
                    | EngineCommand::LoadPreset { .. }
                    | EngineCommand::LoadSceneDoc { .. }
            ) {
                had_paint_commit = true;
            }
            match host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                cmd,
                coalesce.as_deref(),
            ) {
                Ok(receipt) => {
                    if resets_scene {
                        self.reset_scene_state();
                        if let Some(preset_name) = preset_name_opt {
                            if host.current_scene_uri.is_empty() {
                                host.current_scene_uri = format!("preset://{preset_name}");
                            }
                            self.register_newly_loaded_scene(host, None, Some(preset_name), false);
                        } else {
                            self.scene_closed = false;
                            if is_load_preset {
                                self.active_scene_path = None;
                            }
                            self.saved_revision = host.bus.document_revision();
                            self.active_scene_base_dirty = false;
                        }
                    } else if entering_play {
                        self.splat_paint.end_stroke();
                        self.terrain_brush.mode = TerrainBrushMode::Off;
                        self.terrain_brush.end_stroke();
                        self.chem_brush.end_stroke();
                        if self.destruct_tool.mode == DestructToolMode::Carve {
                            self.destruct_tool.mode = DestructToolMode::Blast;
                        }
                        // Unity Game-window workflow: entering Play automatically activates the dedicated `RunTime` window!
                        if !was_playing_before_cmd {
                            focus_or_open_tab(&mut self.dock_state, EditorTab::Runtime);
                            self.runtime_ui.focused = true;
                            self.runtime_ui.cursor_captured = false;
                        }
                    } else if stopping_play && was_playing_before_cmd {
                        self.runtime_ui.focused = false;
                        self.runtime_ui.cursor_captured = false;
                        if self.runtime_ui.auto_return_to_scene_on_stop {
                            focus_or_open_tab(&mut self.dock_state, EditorTab::Viewport);
                        }
                    }
                    if let Some(ent) = receipt.affected_entity {
                        if host.state.world.hecs_entity(ent).is_none() {
                            if self.selected_entity == Some(ent) {
                                self.selected_entity = None;
                            }
                        } else if auto_select {
                            self.selected_entity = Some(ent);
                        }
                    }
                }
                Err(err) => {
                    host.status_message = err;
                }
            }
        }

        // ── Scene List & Lifecycle Actions (Multi-Open / Switch / New / Open / Save / Revert / Close / Rename / Startup) ──
        let mut quick_save_requested = out.quick_save_scene;
        let mut save_ron_path = out.save_ron;
        let mut open_file_path = out.open_file;
        let sla = out.scene_list_actions;
        let mut replace_current_on_open = sla.open_scene_replace;
        if let Some(p) = sla.save_scene_as_ron {
            save_ron_path = Some(p);
        }
        // IMPORTANT: When the user clicks "Save & Continue" in the Unsaved Changes guard,
        // flush the save FIRST before replacing or closing the target scene!
        if let Some(slot_id) = sla.save_open_scene {
            self.save_open_scene_by_id(slot_id, host);
        }
        if sla.save_current_scene {
            quick_save_requested = true;
        }
        if quick_save_requested && !self.scene_closed {
            self.quick_save_active_scene(host);
        }
        if let Some((entry, new_name)) = sla.rename_scene_entry {
            self.apply_scene_rename_entry(host, &entry, &new_name);
        }
        if let Some(slot_id) = sla.switch_open_scene {
            if let Some(pos) = self.open_scenes.iter().position(|s| s.id == slot_id) {
                self.activate_open_scene_index(pos, device, queue, host);
            }
        }
        if let Some(keep_id) = sla.close_other_open_scenes {
            // Close all clean other scenes immediately; if any other scene is dirty, prompt for it
            let other_ids: Vec<(u64, bool, String)> = self
                .open_scenes
                .iter()
                .filter(|s| s.id != keep_id)
                .map(|s| (s.id, s.dirty, s.name.clone()))
                .collect();
            let mut first_dirty: Option<(u64, String)> = None;
            for (oid, dirty, name) in other_ids {
                if dirty {
                    if first_dirty.is_none() {
                        first_dirty = Some((oid, name));
                    }
                } else {
                    self.close_open_scene_by_id(oid, device, queue, host);
                }
            }
            if let Some((dirty_id, dirty_name)) = first_dirty {
                self.scene_list.pending_confirm = Some(PendingSceneTransition::CloseOpenScene {
                    id: dirty_id,
                    name: dirty_name,
                });
            }
        }
        if let Some((scene_name, template, save_now_path, target_group_id)) = sla.create_new_scene {
            if host.mode.is_playing() {
                host.stop_play();
            }
            if !self.scene_closed {
                self.snapshot_active_scene_into_slot(host);
            }
            let world = build_new_scene_world(&scene_name, template);
            let doc = SceneDoc::from_world(&world);
            match host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::LoadSceneDoc { doc, reframe: true },
                None,
            ) {
                Ok(_) => {
                    self.reset_scene_state();
                    self.scene_closed = false;
                    self.active_scene_path = None;
                    host.current_scene_uri.clear();
                    self.register_newly_loaded_scene(host, None, None, false);
                    if let Some(save_path) = save_now_path {
                        self.save_scene_to_path(host, &save_path, false);
                        if !host.current_scene_uri.is_empty() && !target_group_id.is_empty() {
                            let key = host
                                .current_scene_uri
                                .replace('\\', "/")
                                .to_ascii_lowercase();
                            self.scene_list
                                .groups
                                .assign_scene_to_group(&key, &target_group_id);
                            self.scene_list
                                .save_groups(host.project.vfs.project_root());
                        }
                    } else {
                        self.mark_scene_clean(host, None);
                        host.status_message = tf(
                            "shell.created_new_scene_name",
                            &[("name", &scene_name)],
                        ) /* Created new scene '{name}' */;
                    }
                    self.scene_list.dirty_rescan = true;
                    self.content_browser.dirty_rescan = true;
                }
                Err(err) => host.status_message = err,
            }
        }
        if let Some(p) = sla.open_scene_path {
            open_file_path = Some(p);
        }
        if let Some(uri) = sla.open_scene_uri {
            if !replace_current_on_open {
                if let Some(existing) = self.find_open_scene_by_uri(&uri) {
                    self.activate_open_scene_index(existing, device, queue, host);
                } else {
                    self.project_ui.pending_load_scene_uri = Some(uri);
                }
            } else {
                self.project_ui.pending_load_scene_uri = Some(uri);
            }
        }
        if let Some(preset) = sla.load_preset {
            if !replace_current_on_open {
                if let Some(existing) = self.find_open_scene_by_preset(&preset) {
                    self.activate_open_scene_index(existing, device, queue, host);
                } else {
                    if host.mode.is_playing() {
                        host.stop_play();
                    }
                    if !self.scene_closed {
                        self.snapshot_active_scene_into_slot(host);
                    }
                    match host.execute_command(
                        device,
                        queue,
                        CommandSource::Ui,
                        EngineCommand::LoadPreset {
                            name: preset.clone(),
                        },
                        None,
                    ) {
                        Ok(_) => {
                            self.reset_scene_state();
                            if host.current_scene_uri.is_empty() {
                                host.current_scene_uri = format!("preset://{preset}");
                            }
                            self.register_newly_loaded_scene(host, None, Some(preset), false);
                        }
                        Err(err) => host.status_message = err,
                    }
                }
            } else {
                if host.mode.is_playing() {
                    host.stop_play();
                }
                match host.execute_command(
                    device,
                    queue,
                    CommandSource::Ui,
                    EngineCommand::LoadPreset {
                        name: preset.clone(),
                    },
                    None,
                ) {
                    Ok(_) => {
                        self.reset_scene_state();
                        if host.current_scene_uri.is_empty() {
                            host.current_scene_uri = format!("preset://{preset}");
                        }
                        self.register_newly_loaded_scene(host, None, Some(preset), true);
                    }
                    Err(err) => host.status_message = err,
                }
            }
        }
        if sla.revert_current_scene {
            replace_current_on_open = true;
            if let Some(p) = self.active_scene_path.clone() {
                open_file_path = Some(p);
            } else if host.current_scene_uri.starts_with("res://") {
                self.project_ui.pending_load_scene_uri = Some(host.current_scene_uri.clone());
            }
        }
        if let Some(slot_id) = sla.close_open_scene {
            self.close_open_scene_by_id(slot_id, device, queue, host);
        } else if sla.close_current_scene {
            if let Some(active_id) = self
                .active_scene_idx
                .and_then(|i| self.open_scenes.get(i))
                .map(|s| s.id)
            {
                self.close_open_scene_by_id(active_id, device, queue, host);
            } else {
                if host.mode.is_playing() {
                    host.stop_play();
                }
                let blank = GameWorld::new(SceneMeta {
                    name: "NoScene".to_string(),
                    default_res: 0.11,
                    default_palette: None,
                    background: [0.09, 0.10, 0.13],
                });
                let doc = SceneDoc::from_world(&blank);
                let _ = host.execute_command(
                    device,
                    queue,
                    CommandSource::Ui,
                    EngineCommand::LoadSceneDoc {
                        doc,
                        reframe: false,
                    },
                    None,
                );
                self.reset_scene_state();
                self.scene_closed = true;
                self.active_scene_path = None;
                self.active_scene_base_dirty = false;
                host.current_scene_uri.clear();
                self.saved_revision = host.bus.document_revision();
                host.status_message = t("shell.scene_closed_status") /* Scene closed — create or open a scene from Scene List or File menu */
                    .to_string();
            }
        }
        if let Some(rel) = sla.open_doc_rel {
            self.open_asset_in_viewer(rel);
        }
        if let Some(uri) = sla.set_startup_scene_uri {
            host.project.manifest.startup_scene = uri.clone();
            if let Some(root) = host.project.vfs.project_root() {
                let manifest_path = root.join(PROJECT_MANIFEST_FILENAME);
                match host.project.manifest.save_ron(&manifest_path) {
                    Ok(()) => {
                        host.status_message = tf(
                            "shell.set_startup_scene_uri",
                            &[("uri", &uri)],
                        ) /* Startup scene set to {uri} */;
                    }
                    Err(e) => {
                        host.status_message = tf(
                            "project.save_manifest_error_e",
                            &[("e", &e)],
                        ) /* Save manifest error: {e} */;
                    }
                }
            } else {
                host.status_message =
                    t("project.read_only_splaxpak_project_cannot") /* Read-only .splaxpak project cannot save manifest */
                        .to_string();
            }
        }
        if let Some(msg) = sla.status_message {
            host.status_message = msg;
        }

        if out.cancel_paint_preview {
            host.cancel_paint_preview(device, queue);
        } else if !had_paint_commit && !host.mode.is_playing() {
            for (eid, dab, style) in out.live_paint_preview_dabs {
                host.preview_paint_dab_gpu(device, queue, eid, &dab, &style);
            }
        }

        if out.clear_edit_anim_preview {
            host.clear_edit_animation_preview(device, queue);
        }

        if out.open_character_3c_tab {
            focus_or_open_tab(&mut self.dock_state, EditorTab::Character3CTool);
        }
        if out.open_physics_tab {
            focus_or_open_tab(&mut self.dock_state, EditorTab::PhysicsWorkbench);
        }

        // Dispatch Physics Workbench actions
        let pa = out.physics_actions;
        if pa.start_play && !host.mode.is_playing() {
            self.enter_play_from_panel(host);
        }
        if let Some(cfg) = pa.apply_config {
            let grav_changed = host.physics.config.gravity != cfg.gravity;
            host.physics.config = cfg;
            if grav_changed {
                host.physics.wake_all();
            }
        }
        if pa.single_step {
            host.physics.request_single_step();
        }
        if pa.wake_all {
            host.physics.wake_all();
        }
        if let Some((dir, spd, gust)) = pa.set_wind {
            host.physics_set_ambient_wind(dir, spd, gust);
        }
        if let Some((eid, preset)) = pa.attach_preset {
            host.physics_attach_preset_to_entity(eid, &preset);
        }
        // Resolve a clean drop/action point right in front of the active character (or camera target)
        let phys_focus = host
            .active_character_entity_id(self.selected_entity)
            .and_then(|cid| host.character_pos_yaw(cid))
            .map(|(p, yaw_deg, _)| {
                let rad = yaw_deg.to_radians();
                let fwd = glam::Vec3::new(rad.sin(), 0.0, rad.cos());
                glam::Vec3::from_array(p) + fwd * 2.4 + glam::Vec3::new(0.0, 2.2, 0.0)
            })
            .unwrap_or_else(|| host.state.camera.target + glam::Vec3::new(0.0, 2.2, 0.0));
        if let Some(kind) = pa.spawn_rigid {
            let _ = host.physics_spawn_test_rigid(device, queue, &kind, phys_focus);
        }
        if let Some((radius, strength)) = pa.trigger_blast {
            host.physics_trigger_blast(phys_focus - glam::Vec3::new(0.0, 1.5, 0.0), radius, strength);
        }
        if pa.pour_water {
            host.physics_pour_water(
                phys_focus - glam::Vec3::new(0.0, 1.6, 0.0),
                1.2,
                0.38,
                [0.8, 0.4],
            );
        }
        if pa.spawn_embers {
            host.physics
                .particles
                .spawn_fire_embers(phys_focus - glam::Vec3::new(0.0, 1.5, 0.0), 12, 2, None);
        }

        // Dispatch Character 3C Tuner live actions
        if let Some(sel_id) = out.character_3c_actions.select_entity {
            self.selected_entity = Some(sel_id);
        }
        if out.character_3c_actions.start_play && !host.mode.is_playing() {
            self.enter_play_from_panel(host);
        }
        if out.character_3c_actions.clear_camera_trail {
            host.camera_brain.recent_eye_trail.clear();
        }
        if let Some((cid, cc, persist)) = out.character_3c_actions.patch_cc {
            host.patch_live_character_controller(cid, cc, persist);
        }
        if let Some((cam_id, vc, persist)) = out.character_3c_actions.patch_vcam {
            host.patch_live_virtual_camera(cam_id, vc, persist);
        }
        if let Some((cid, brush, persist)) = out.character_3c_actions.patch_brush {
            host.patch_live_element_brush(cid, brush, persist);
        }
        if let Some(cid) = out.character_3c_actions.reset_metrics {
            host.reset_live_character_metrics(cid);
        }
        if let Some((cid, pos)) = out.character_3c_actions.teleport {
            host.teleport_character_live(device, queue, cid, pos);
        }

        // Dispatch Runtime GM Console commands (~)
        let gm_act = out.gm_actions;
        if let Some(ts) = gm_act.set_time_scale {
            let _ = host
                .debug_cvars
                .set("time.scale", engine_debug::CVarValue::Float(ts));
        }
        if gm_act.reload_play {
            if host.mode.is_playing() {
                host.stop_play();
            }
            host.enter_play();
        }
        if let Some(kind) = gm_act.spawn_rigid {
            let _ = host.physics_spawn_test_rigid(device, queue, &kind, phys_focus);
        }
        if let Some(power) = gm_act.blast_strength {
            host.physics_trigger_blast(phys_focus - glam::Vec3::new(0.0, 1.5, 0.0), 6.5, power);
        }
        if let Some((spd, dir_opt)) = gm_act.set_wind {
            let dir = dir_opt.unwrap_or(host.wind_state.config.global_direction);
            host.physics_set_ambient_wind(dir, spd, (spd * 0.45).clamp(0.0, 12.0));
        }
        if gm_act.pour_water {
            host.physics_pour_water(
                phys_focus - glam::Vec3::new(0.0, 1.6, 0.0),
                1.2,
                0.38,
                [0.8, 0.4],
            );
        }
        if let Some(cid) = host.active_character_entity_id(self.selected_entity) {
            if gm_act.reset_metrics {
                host.reset_live_character_metrics(cid);
            }
            if let Some(pos) = gm_act.teleport_pos {
                host.teleport_character_live(device, queue, cid, pos);
            }
            if gm_act.set_speed.is_some()
                || gm_act.set_jump.is_some()
                || gm_act.set_gravity.is_some()
            {
                if let Some(mut cc) = host.character_controller_comp(cid) {
                    if let Some(s) = gm_act.set_speed {
                        cc.move_speed = s;
                    }
                    if let Some(j) = gm_act.set_jump {
                        cc.jump_speed = j;
                    }
                    if let Some(g) = gm_act.set_gravity {
                        cc.gravity = g;
                    }
                    host.patch_live_character_controller(cid, cc, false);
                }
            }
            if gm_act.set_element.is_some() || gm_act.refill_brush {
                if let Some(mut brush) = host.element_brush_comp(cid) {
                    if let Some(elem) = gm_act.set_element {
                        brush.dipped_element = elem;
                        brush.charge = if elem == engine_element::ElementType::Default {
                            0.0
                        } else {
                            brush.max_charge
                        };
                    }
                    if gm_act.refill_brush {
                        brush.charge = brush.max_charge;
                    }
                    host.patch_live_element_brush(cid, brush, false);
                }
            }
        }

        // Dispatch Element Debugger (GAS Reaction & Presentation Workbench) & Viewport Test Brush actions
        if let Some(sel_id) = out.element_actions.select_entity {
            self.selected_entity = Some(sel_id);
        }
        if let Some(cfg) = out.element_actions.update_skill_config {
            host.set_element_skill_config(cfg);
        }
        if out.element_actions.save_skill_config {
            match host.save_element_skill_config() {
                Ok(path) => {
                    host.status_message = format!("Saved Element GAS Config: {}", path.display());
                }
                Err(err) => {
                    host.status_message = format!("Failed to save Element GAS Config: {err}");
                }
            }
        }
        if out.element_actions.reload_skill_config {
            host.load_project_element_skill_config();
            host.status_message = "Reloaded res://data/element_skills.ron".into();
        }
        if out.element_actions.reset_skill_config {
            host.reset_element_skill_config();
            host.status_message = "Reset Element GAS & FX specs to engine defaults".into();
        }
        if let Some((eid, comp, persist_edit)) = out.element_actions.patch_entity_elemental {
            host.patch_live_elemental_comp(device, queue, eid, comp, persist_edit);
        }
        if out.element_actions.clear_log {
            host.element_runtime.reaction_log.clear();
            host.element_runtime.reaction_counts.clear();
        }
        if out.element_actions.start_play && !host.mode.is_playing() {
            self.enter_play_from_panel(host);
        }
        if let Some((reaction, target_opt)) = out.element_actions.preview_reaction {
            if host.mode.is_playing() {
                let r = host.debug_trigger_reaction_preview(device, queue, reaction, target_opt);
                host.status_message = format!(
                    "Element GAS Preview: {}",
                    crate::element_debug_panel::reaction_short_label(r)
                );
            }
        }
        if let Some(elem) = out.element_actions.preview_spray_element {
            if host.mode.is_playing() {
                let cam = host.effective_camera();
                let eye = cam.eye_position();
                let fwd = (cam.target - eye).normalize_or_zero();
                let n = host.debug_spray_element(
                    device,
                    queue,
                    elem,
                    eye + fwd * 0.85,
                    fwd,
                );
                host.status_message = format!(
                    "Cast {} ({} Gaussian droplets)",
                    crate::element_debug_panel::elem_short_label(elem),
                    n
                );
            }
        }
        if let Some((event_name, file_uri, vol)) = out.element_actions.audition_audio {
            host.audition_element_audio(&event_name, &file_uri, vol);
        }
        if let Some((target_id, applied)) = out.element_actions.apply_to_entity {
            if host.mode.is_playing() {
                let r = host.debug_apply_element(device, queue, target_id, applied, None, None);
                host.status_message = format!(
                    "Element Test: +{} -> {}",
                    crate::element_debug_panel::elem_short_label(applied),
                    crate::element_debug_panel::reaction_short_label(r)
                );
            }
        }
        if let Some((elem, orig, dir)) = out.element_actions.spray_ray {
            if host.mode.is_playing() {
                let n = host.debug_spray_element(
                    device,
                    queue,
                    elem,
                    glam::Vec3::from_array(orig),
                    glam::Vec3::from_array(dir),
                );
                host.status_message = format!(
                    "Sprayed {} ({} Gaussian droplets)",
                    crate::element_debug_panel::elem_short_label(elem),
                    n
                );
            }
        }

        if let Some((vx, vy)) = out.pick_virtual_px {
            let pick = host.renderer.pick_virtual_pixel(device, queue, vx, vy);
            if pick.hit {
                if let Some(ent) =
                    resolve_picked_entity(host.active_world(), pick.entity_id, pick.kind_id)
                {
                    self.selected_entity = Some(ent.id);
                    host.status_message = tf("shell.picked_name_entity_id_kind", &[("name", &ent.name), ("id", &ent.id.0), ("kind_id", &pick.kind_id), ("linear_depth", &format!("{:.2}", pick.linear_depth))]) /* Picked '{name}' (Entity #{id}, kind={kind_id}, depth={linear_depth}) */;
                }
            }
        }

        if let Some(path) = open_file_path {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "skp" {
                self.open_whitebox_import_dialog(path);
            } else if !replace_current_on_open
                && self.find_open_scene_by_path(&path).is_some()
            {
                if let Some(existing) = self.find_open_scene_by_path(&path) {
                    self.activate_open_scene_index(existing, device, queue, host);
                }
            } else {
                if host.mode.is_playing() {
                    host.stop_play();
                }
                if !replace_current_on_open && !self.scene_closed {
                    self.snapshot_active_scene_into_slot(host);
                }
                if let Err(err) = host.load_file(device, queue, &path) {
                    host.status_message = err;
                } else {
                    self.reset_scene_state();
                    if let Some(root) = host.project.vfs.project_root() {
                        if let Ok(rel) = path.strip_prefix(root) {
                            host.current_scene_uri =
                                format!("res://{}", rel.to_string_lossy().replace('\\', "/"));
                        } else {
                            host.current_scene_uri.clear();
                        }
                    }
                    self.register_newly_loaded_scene(
                        host,
                        Some(path),
                        None,
                        replace_current_on_open,
                    );
                    self.scene_list.dirty_rescan = true;
                }
            }
        }
        if let Some(confirmed) = out.confirmed_import {
            if confirmed.as_whitebox_ref {
                self.ensure_scene_open_for_whitebox(device, queue, host, &confirmed.entity_name);
            }
            let mut import_path = confirmed.path.clone();
            if confirmed.copy_to_whitebox_dir {
                if let Some(root) = host.project.vfs.project_root() {
                    let wb_dir = root.join(WHITEBOX_DIR_REL);
                    if std::fs::create_dir_all(&wb_dir).is_ok() {
                        if let Some(fname) = import_path.file_name() {
                            let dest = wb_dir.join(fname);
                            let same_file = std::fs::canonicalize(&import_path)
                                .ok()
                                .zip(std::fs::canonicalize(&dest).ok())
                                .map(|(a, b)| a == b)
                                .unwrap_or(false);
                            if !same_file {
                                if std::fs::copy(&import_path, &dest).is_ok() {
                                    import_path = dest;
                                }
                            } else {
                                import_path = dest;
                            }
                            self.outliner_ui.whitebox_dirty = true;
                            self.content_browser.dirty_rescan = true;
                        }
                    }
                }
            }
            if confirmed.also_pack_spxg2 && !confirmed.as_destructible {
                let packed_path = import_path.with_extension("spxg2");
                if let Ok((wb, _)) =
                    engine_assets::codecs::import_splats_from_path(&import_path, &confirmed.options)
                {
                    if engine_assets::spxg_v2::save_spxg_v2(
                        &packed_path,
                        &wb,
                        engine_splat::chunk_lod::ChunkLodConfig::default(),
                    )
                    .is_ok()
                    {
                        import_path = packed_path;
                    }
                }
            }
            match host.import_asset_into_scene(
                device,
                queue,
                CommandSource::Ui,
                &import_path,
                Some(confirmed.entity_name),
                confirmed.as_destructible,
                &confirmed.options,
                Transform::default(),
            ) {
                Ok((eid, name, count, fmt)) => {
                    self.selected_entity = Some(eid);
                    if confirmed.as_whitebox_ref {
                        self.finalize_whitebox_entity(
                            device,
                            queue,
                            host,
                            eid,
                            &import_path,
                            confirmed.auto_frame_camera,
                        );
                    } else if confirmed.auto_frame_camera {
                        let _ = host.execute_command(
                            device,
                            queue,
                            CommandSource::Ui,
                            EngineCommand::FrameCamera,
                            None,
                        );
                    }
                    host.status_message = tf("shell.imported_label_name_count_splats", &[("label", &fmt.label()), ("name", &name), ("count", &count), ("eid", &eid.0)]) /* Imported {label} '{name}' ({count} splats, Entity #{eid}) */;
                }
                Err(err) => {
                    host.status_message = err;
                }
            }
        }
        if let Some((wb_path, drop_pos, auto_frame)) = out.quick_place_whitebox {
            let stem = wb_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Whitebox")
                .to_string();
            self.ensure_scene_open_for_whitebox(device, queue, host, &stem);
            let wb_opts = AssetImportOptions {
                max_splats: 150_000,
                bake_double_sided: true,
                anisotropic_fit: true,
                pivot_mode: PivotMode::BottomCenter,
                ..AssetImportOptions::default()
            };
            match host.import_asset_into_scene(
                device,
                queue,
                CommandSource::Ui,
                &wb_path,
                Some(format!("WB_{stem}")),
                false,
                &wb_opts,
                Transform {
                    pos: drop_pos,
                    ..Default::default()
                },
            ) {
                Ok((eid, name, count, _fmt)) => {
                    self.selected_entity = Some(eid);
                    self.finalize_whitebox_entity(device, queue, host, eid, &wb_path, auto_frame);
                    host.status_message = tf(
                        "shell.placed_whitebox_name_count",
                        &[("name", &name), ("count", &count), ("eid", &eid.0)],
                    ) /* Placed whitebox '{name}' ({count} splats, Entity #{eid}) */;
                }
                Err(err) => host.status_message = err,
            }
        }
        if out.toggle_all_whiteboxes_visibility {
            let wb_ids: Vec<(EntityId, bool)> = host
                .state
                .world
                .entity_ids()
                .iter()
                .filter_map(|&eid| {
                    let he = host.state.world.hecs_entity(eid)?;
                    let tags = host.state.world.ecs.get::<&Tags>(he).ok()?;
                    if !tags.0.iter().any(|t| t.eq_ignore_ascii_case("whitebox")) {
                        return None;
                    }
                    let active = host
                        .state
                        .world
                        .ecs
                        .get::<&Active>(he)
                        .map(|a| a.0)
                        .unwrap_or(true);
                    Some((eid, active))
                })
                .collect();
            if wb_ids.is_empty() {
                host.status_message =
                    t("shell.no_whitebox_entities_in_scene") /* No whitebox entities in current scene */
                        .to_string();
            } else {
                let any_visible = wb_ids.iter().any(|&(_, a)| a);
                let target_active = !any_visible;
                let count = wb_ids.len();
                for (eid, _) in wb_ids {
                    let _ = host.execute_command(
                        device,
                        queue,
                        CommandSource::Ui,
                        EngineCommand::PatchEntity {
                            id: eid,
                            patch: EntityPatch {
                                active: Some(target_active),
                                ..Default::default()
                            },
                        },
                        None,
                    );
                }
                host.status_message = if target_active {
                    tf("shell.shown_whiteboxes_count", &[("count", &count)]) /* Shown {count} whitebox entities */
                } else {
                    tf("shell.hidden_whiteboxes_count", &[("count", &count)]) /* Hidden {count} whitebox entities */
                };
            }
        }
        if let Some(uri) = self.inspector_ui.pending_reimport_uri.take() {
            if let Err(err) = host.reimport_asset_uri(device, queue, &uri) {
                host.status_message = tf("shell.re_import_error_err", &[("err", &err)]) /* Re-import error: {err} */;
            }
        }
        if let Some(eid) = self.inspector_ui.pending_reload_destruct_asset.take() {
            if let Err(err) = host.reload_destructible_voxel_asset(device, queue, eid) {
                host.status_message = tf("shell.voxel_reload_error_err", &[("err", &err)]) /* Voxel reload error: {err} */;
            }
        }
        if let Some(eid) = self.inspector_ui.pending_bake_destruct_inline.take() {
            if let Err(err) = host.bake_destructible_voxel_inline(device, queue, eid) {
                host.status_message = tf("shell.voxel_inline_bake_error_err", &[("err", &err)]) /* Voxel inline bake error: {err} */;
            }
        }
        if let Some((path, entity_opt, explicit_fmt, gltf_mode)) = out.export_3d_asset {
            match explicit_fmt.or_else(|| AssetFormat::from_path(&path)) {
                Some(fmt) => {
                    let export_opts = AssetExportOptions {
                        format: fmt,
                        gltf_mode,
                        ..AssetExportOptions::default()
                    };
                    if let Err(err) = host.export_asset_from_scene(
                        device,
                        queue,
                        &path,
                        entity_opt,
                        &export_opts,
                        None,
                    ) {
                        host.status_message = err;
                    }
                }
                None => {
                    host.status_message = tf("shell.export_error_unrecognized_extension_path", &[("path", &path.display())]) /* Export error: unrecognized extension for '{path}' (use .glb, .gltf, .spz, .compressed.ply, .ply, .splat, .obj, .vox, or .bin) */;
                }
            }
        }
        if let Some(msg) = out.status_message_override {
            host.status_message = msg;
        }
        if let Some(path) = save_ron_path {
            self.save_scene_to_path(host, &path, false);
        }
        if let Some(path) = out.save_json {
            self.save_scene_to_path(host, &path, true);
        }
        if let Some(path) = out.export_png_native {
            match host.renderer.export_png(device, queue, &path, 1) {
                Ok((w, h)) => {
                    host.status_message = tf("shell.exported_1_1_png_w", &[("w", &w), ("h", &h), ("path", &path.display())]) /* Exported 1:1 PNG ({w}x{h}) -> {path} */;
                }
                Err(e) => host.status_message = e,
            }
        }
        if let Some(path) = out.export_png_upscaled {
            match host.renderer.export_png(
                device,
                queue,
                &path,
                host.state.settings.effective_pixel_scale(),
            ) {
                Ok((w, h)) => {
                    host.status_message = tf("shell.exported_upscaled_png_w_x", &[("w", &w), ("h", &h), ("path", &path.display())]) /* Exported upscaled PNG ({w}x{h}) -> {path} */;
                }
                Err(e) => host.status_message = e,
            }
        }
        if let Some(path) = out.export_chem_heatmap {
            let world = host.active_world();
            let export_res: Result<(u32, u32), String> = (|| {
                let cid = find_active_chemistry_entity(world).ok_or_else(|| {
                    t("shell.no_active_environmentfieldcomp_entity_scene") /* No active EnvironmentFieldComp entity in scene */
                    .to_string()
                })?;
                let e = world.hecs_entity(cid).ok_or_else(|| {
                    tf("shell.entity_cid_not_found", &[("cid", &cid.0)]) /* Entity {cid} not found */
                })?;
                let ef = world
                    .ecs
                    .get::<&EnvironmentFieldComp>(e)
                    .map_err(|_| {
                        tf("shell.entity_cid_has_no_environmentfieldcomp", &[("cid", &cid.0)]) /* Entity {cid} has no EnvironmentFieldComp */
                    })?;
                let (w, h, rgba) = if let Some(ref grid) = ef.runtime_grid {
                    render_heatmap_rgba8(grid)
                } else {
                    let mut cloned = (*ef).clone();
                    if cloned.seed_from_scene_terrain {
                        for &tid in world.entity_ids() {
                            if !world.is_effective_active(tid) {
                                continue;
                            }
                            if let Some(te) = world.hecs_entity(tid) {
                                if let Ok(tc) = world.ecs.get::<&TerrainComp>(te) {
                                    let tg = world
                                        .ecs
                                        .get::<&GlobalTransform>(te)
                                        .map(|g| g.0)
                                        .unwrap_or(Mat4::IDENTITY);
                                    cloned.seed_from_terrain_with_overrides(&tc, tg);
                                    break;
                                }
                            }
                        }
                    }
                    render_heatmap_rgba8(cloned.ensure_grid())
                };
                engine_render::observability::save_rgba8_png(&path, w, h, &rgba)?;
                Ok((w, h))
            })();
            match export_res {
                Ok((w, h)) => {
                    host.status_message = tf("shell.exported_chemistry_heatmap_w_x", &[("w", &w), ("h", &h), ("path", &path.display())]) /* Exported Chemistry Heatmap ({w}x{h}) -> {path} */;
                }
                Err(e) => host.status_message = e,
            }
        }
        let _ = quick_save_requested;
        if let Some((eid, out_path)) = out.save_prefab {
            if let Some(bp) = host.state.world.export_blueprint(eid) {
                match save_prefab_hierarchy(&host.state.world, &bp, &out_path) {
                    Ok(()) => {
                        self.outliner_ui.prefabs.invalidate();
                        self.asset_preview.invalidate_prefab_thumbnails();
                        self.content_browser.dirty_rescan = true;
                        host.status_message = tf("shell.saved_prefab_name_out_path", &[("name", &bp.name), ("out_path", &out_path.display())]) /* Saved Prefab '{name}' -> {out_path} */;
                    }
                    Err(e) => host.status_message = e,
                }
            }
        }
        // ── Atomic Unity-Style Object List (Outliner) Hierarchy Actions ──
        let oa = out.outliner_actions;
        if let Some(msg) = oa.status_message {
            host.status_message = msg;
        }
        if let Some(eid) = oa.focus_entity {
            if let Some((center, dist)) = compute_entity_focus_target(host.active_world(), eid) {
                let _ = host.execute_command(
                    device,
                    queue,
                    CommandSource::Ui,
                    EngineCommand::SetCamera {
                        patch: engine_command::command::CameraPatch {
                            target: Some(center.to_array()),
                            distance: Some(dist),
                            ..Default::default()
                        },
                    },
                    None,
                );
            } else {
                let _ = host.execute_command(
                    device,
                    queue,
                    CommandSource::Ui,
                    EngineCommand::FrameCamera,
                    None,
                );
            }
        }
        if let Some(targets) = oa.create_empty_parent {
            if let Some((new_pid, parent_name, common_parent, cmds)) =
                build_create_empty_parent_batch(&host.state.world, &targets)
            {
                let child_count = cmds.len().saturating_sub(1);
                if host
                    .execute_batch(device, queue, CommandSource::Ui, "Create Empty Parent", cmds)
                    .is_ok()
                {
                    if let Some(cp) = common_parent {
                        self.collapsed_nodes.remove(&cp);
                    }
                    self.collapsed_nodes.remove(&new_pid);
                    self.selected_entity = Some(new_pid);
                    self.outliner_ui.multi_selected = vec![new_pid];
                    self.outliner_ui.begin_rename(new_pid, parent_name.clone());
                    self.outliner_ui.force_rebuild = true;
                    host.status_message = tf(
                        "shell.created_empty_parent_status",
                        &[("count", &child_count), ("name", &parent_name)],
                    ) /* Created empty parent '{name}' for {count} object(s) */;
                }
            }
        }
        if let Some((parent, name)) = oa.create_empty {
            let bp = EntityBlueprint {
                name: name.clone(),
                parent,
                ..Default::default()
            };
            if let Ok(rec) = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::SpawnEntity { blueprint: bp },
                None,
            ) {
                if let Some(eid) = rec.affected_entity {
                    if let Some(pid) = parent {
                        self.collapsed_nodes.remove(&pid);
                    }
                    self.selected_entity = Some(eid);
                    self.outliner_ui.multi_selected = vec![eid];
                    self.outliner_ui.begin_rename(eid, name);
                    self.outliner_ui.force_rebuild = true;
                }
            }
        }
        if let Some((bp, parent)) = oa.spawn_actor_blueprint {
            if let Ok(rec) = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::SpawnEntity { blueprint: bp },
                None,
            ) {
                if let Some(eid) = rec.affected_entity {
                    if let Some(pid) = parent {
                        self.collapsed_nodes.remove(&pid);
                    }
                    self.selected_entity = Some(eid);
                    self.outliner_ui.multi_selected = vec![eid];
                    self.outliner_ui.force_rebuild = true;
                }
            }
        }
        if let Some((targets, new_parent)) = oa.reparent_entities {
            let cmds = build_reparent_batch(&host.state.world, &targets, new_parent);
            if !cmds.is_empty()
                && host
                    .execute_batch(device, queue, CommandSource::Ui, "Reparent Entities", cmds)
                    .is_ok()
            {
                if let Some(pid) = new_parent {
                    self.collapsed_nodes.remove(&pid);
                }
                self.outliner_ui.force_rebuild = true;
            }
        }
        if let Some(targets) = oa.duplicate_entities {
            let subtrees = capture_clipboard_subtrees(&host.state.world, &targets);
            let (spawned_roots, cmds) =
                build_spawn_subtrees_batch(&host.state.world, &subtrees, None, true);
            if !cmds.is_empty()
                && host
                    .execute_batch(device, queue, CommandSource::Ui, "Duplicate Entities", cmds)
                    .is_ok()
            {
                self.selected_entity = spawned_roots.first().copied();
                self.outliner_ui.multi_selected = spawned_roots;
                self.outliner_ui.force_rebuild = true;
            }
        }
        if let Some(target_parent) = oa.paste_clipboard {
            let (spawned_roots, cmds) = build_spawn_subtrees_batch(
                &host.state.world,
                &self.outliner_ui.clipboard,
                Some(target_parent),
                false,
            );
            let count = spawned_roots.len();
            if !cmds.is_empty()
                && host
                    .execute_batch(device, queue, CommandSource::Ui, "Paste Entities", cmds)
                    .is_ok()
            {
                if let Some(pid) = target_parent {
                    self.collapsed_nodes.remove(&pid);
                }
                self.selected_entity = spawned_roots.first().copied();
                self.outliner_ui.multi_selected = spawned_roots;
                self.outliner_ui.force_rebuild = true;
                host.status_message = tf(
                    "shell.pasted_entities_status",
                    &[("count", &count)],
                ) /* Pasted {count} object(s) */;
            }
        }
        if let Some(targets) = oa.delete_entities {
            let cmds = build_delete_subtrees_batch(&host.state.world, &targets);
            if !cmds.is_empty()
                && host
                    .execute_batch(device, queue, CommandSource::Ui, "Delete Entities", cmds)
                    .is_ok()
            {
                self.outliner_ui
                    .multi_selected
                    .retain(|&id| host.state.world.hecs_entity(id).is_some());
                if self
                    .selected_entity
                    .map(|id| host.state.world.hecs_entity(id).is_none())
                    .unwrap_or(false)
                {
                    self.selected_entity = self.outliner_ui.multi_selected.first().copied();
                }
                self.outliner_ui.renaming = None;
                self.outliner_ui.force_rebuild = true;
            }
        }
        if let Some(parent_id) = oa.unpack_parent {
            if let Some((pname, child_count, cmds)) =
                build_unpack_parent_batch(&host.state.world, parent_id)
            {
                if host
                    .execute_batch(device, queue, CommandSource::Ui, "Unpack Parent", cmds)
                    .is_ok()
                {
                    if self.selected_entity == Some(parent_id) {
                        self.selected_entity = None;
                    }
                    self.outliner_ui.multi_selected.retain(|&id| id != parent_id);
                    self.outliner_ui.force_rebuild = true;
                    host.status_message = tf(
                        "shell.unpacked_parent_status",
                        &[("name", &pname), ("count", &child_count)],
                    ) /* Unpacked parent '{name}', kept {count} child object(s) */;
                }
            }
        }
        if let Some(targets) = oa.reset_transforms {
            let cmds: Vec<EngineCommand> = targets
                .into_iter()
                .filter(|&id| host.state.world.hecs_entity(id).is_some())
                .map(|id| EngineCommand::PatchEntity {
                    id,
                    patch: engine_ecs::world::EntityPatch {
                        transform: Some(Transform::default()),
                        ..Default::default()
                    },
                })
                .collect();
            if !cmds.is_empty() {
                let _ = host.execute_batch(
                    device,
                    queue,
                    CommandSource::Ui,
                    "Reset Transform",
                    cmds,
                );
            }
        }
        if let Some((targets, active)) = oa.set_active {
            let cmds: Vec<EngineCommand> = targets
                .into_iter()
                .filter(|&id| host.state.world.hecs_entity(id).is_some())
                .map(|id| EngineCommand::PatchEntity {
                    id,
                    patch: engine_ecs::world::EntityPatch {
                        active: Some(active),
                        ..Default::default()
                    },
                })
                .collect();
            if !cmds.is_empty() {
                let _ = host.execute_batch(
                    device,
                    queue,
                    CommandSource::Ui,
                    "Toggle Visibility",
                    cmds,
                );
            }
        }
        if let Some((ids, op)) = out.create_csg_group {
            if ids.len() >= 2 {
                // Compute centroid of selected entities for clean group origin
                let mut sum = glam::Vec3::ZERO;
                let mut cnt = 0.0f32;
                for &cid in &ids {
                    if let Some(e) = host.state.world.hecs_entity(cid) {
                        if let Ok(tr) = host.state.world.ecs.get::<&Transform>(e) {
                            sum += glam::Vec3::from(tr.pos);
                            cnt += 1.0;
                        }
                    }
                }
                let center = if cnt > 0.0 { sum / cnt } else { glam::Vec3::ZERO };
                let group_bp = EntityBlueprint {
                    name: format!("CSG_{op:?}_Group"),
                    transform: Transform {
                        pos: center.to_array(),
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp("csg_group", &engine_ecs::components::CsgGroupComp::default());
                if let Ok(rec) = host.execute_command(
                    device,
                    queue,
                    CommandSource::Ui,
                    EngineCommand::SpawnEntity { blueprint: group_bp },
                    None,
                ) {
                    if let Some(gid) = rec.affected_entity {
                        for (idx, &cid) in ids.iter().enumerate() {
                            if let Some(bp) = host.state.world.export_blueprint(cid) {
                                let mut tr = bp.transform;
                                tr.pos = (glam::Vec3::from(tr.pos) - center).to_array();
                                let mut patch = engine_ecs::world::EntityPatch {
                                    parent: Some(Some(gid)),
                                    transform: Some(tr),
                                    ..Default::default()
                                };
                                if idx > 0 {
                                    if let Some(mut sdf) = bp.get_comp::<ProceduralSdfComp>("sdf") {
                                        sdf.op = op;
                                        patch.set_comp("sdf", &sdf);
                                    }
                                }
                                let _ = host.execute_command(
                                    device,
                                    queue,
                                    CommandSource::Ui,
                                    EngineCommand::PatchEntity { id: cid, patch },
                                    None,
                                );
                            }
                        }
                        self.selected_entity = Some(gid);
                        self.outliner_ui.multi_selected = vec![gid];
                        let count = ids.len();
                        let group_id = gid.0;
                        host.status_message = tf("shell.created_csg_op_group_group", &[("op", &format!("{:?}", op)), ("group_id", &group_id), ("count", &count)]) /* Created CSG {op} Group (#{group_id}) from {count} entities */;
                    }
                }
            }
        }
        if let Some(eid) = out.freeze_to_spxg2 {
            if let Some(bp) = host.state.world.export_blueprint(eid) {
                let wb = engine_scene::scene_doc::collect_world_export_splats(
                    &host.state.world,
                    &mut host.state.assets,
                    Some(eid),
                    None,
                );
                if wb.splats.is_empty() {
                    host.status_message = tf("shell.freeze_skipped_name_has_0", &[("name", &bp.name)]) /* Freeze skipped: '{name}' has 0 splats */;
                } else {
                    let safe_name: String = bp
                        .name
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
                        .collect();
                    let file_name = format!("frozen_{safe_name}_{}.spxg2", eid.0);
                    let target_path = if let Some(root) = host.project.vfs.project_root() {
                        let dir = root.join(&host.project.manifest.paths.assets).join("frozen");
                        let _ = std::fs::create_dir_all(&dir);
                        dir.join(&file_name)
                    } else {
                        std::env::temp_dir().join(&file_name)
                    };
                    let exp_opts = engine_assets::codecs::AssetExportOptions {
                        format: AssetFormat::SpxgV2,
                        ..Default::default()
                    };
                    match engine_assets::codecs::export_world_buffer_to_path(&target_path, &wb, &exp_opts) {
                        Ok(stats) => {
                            let uri = host
                                .project
                                .vfs
                                .project_root()
                                .and_then(|r| target_path.strip_prefix(r).ok())
                                .map(|rel| format!("res://{}", rel.to_string_lossy().replace('\\', "/")))
                                .unwrap_or_else(|| target_path.display().to_string());
                            let mut patch = engine_ecs::world::EntityPatch::default();
                            patch.set_comp(
                                "splat_asset",
                                &engine_ecs::components::SplatAssetRefComp {
                                    source_uri: Some(uri.clone()),
                                    ..Default::default()
                                },
                            );
                            for rm in ["sdf", "csg_group", "vegetation", "geo_form", "arch_build", "cable_cloth", "sprite_extrude"] {
                                if bp.has_comp(rm) {
                                    patch.remove_comp(rm);
                                }
                            }
                            patch.transform = Some(Transform::default());
                            let _ = host.execute_command(
                                device,
                                queue,
                                CommandSource::Ui,
                                EngineCommand::PatchEntity { id: eid, patch },
                                None,
                            );
                            self.content_browser.dirty_rescan = true;
                            host.status_message = tf("shell.frozen_name_uri_splat_count", &[("name", &bp.name), ("uri", &uri), ("splat_count", &stats.splat_count), ("f32", &format!("{:.1}", stats.file_bytes as f32 / 1024.0))]) /* Frozen '{name}' -> {uri} ({splat_count} splats, {f32} KB) */;
                        }
                        Err(e) => {
                            host.status_message = tf("shell.freeze_to_spxg2_failed_e", &[("e", &e)]) /* Freeze to .spxg2 failed: {e} */;
                        }
                    }
                }
            }
        }
        if let Some((uri, transform)) = out.spawn_prefab_at {
            self.ensure_scene_open_for_whitebox(device, queue, host, crate::prefab_library::prefab_name(&uri));
            if let Some(root) = crate::prefab_library::place_prefab(device, queue, host, &uri, Some(transform)) {
                self.selected_entity = Some(root);
                self.outliner_ui.multi_selected = vec![root];
                self.outliner_ui.force_rebuild = true;
            }
        }
        if out.init_export_presets {
            if let Some(root) = host.project.vfs.project_root() {
                let target_path = root.join(EXPORT_PRESETS_FILENAME);
                let doc = ExportPresetsFile::default();
                match doc.save_ron(&target_path) {
                    Ok(()) => {
                        self.content_browser.dirty_rescan = true;
                        host.status_message = tf("shell.initialized_target_path", &[("target_path", &target_path.display())]) /* Initialized {target_path} */;
                    }
                    Err(e) => {
                        host.status_message = tf("shell.failed_writing_export_presets_ron", &[("e", &e)]) /* Failed writing export_presets.ron: {e} */;
                    }
                }
            } else {
                host.status_message = t("shell.cannot_initialize_export_presets_ron") /* Cannot initialize export_presets.ron in a read-only .splaxpak project */
                .into();
            }
        }
        if let Some(target) = out.run_build_target {
            let root = host.project.vfs.project_root().map(Path::to_path_buf);
            spawn_background_splax_build(root, target.clone());
            host.status_message = tf("shell.started_splax_build_target_target", &[("target", &target)]) /* Started `splax build --target {target}` (see Output Log)... */;
        }
        if out.refresh_project_assets {
            let report = host.refresh_project_assets(device, queue);
            self.content_browser.dirty_rescan = true;
            self.scene_list.invalidate_for_refresh();
            self.outliner_ui.whitebox_dirty = true;
            self.outliner_ui.prefabs.invalidate();
            self.layout_ui.dirty_rescan = true;
            self.asset_preview.invalidate_all();
            self.editor_scripts.reload(host.project.vfs.as_ref());
            self.related_assets_cache.clear();
            self.character_3c.reload_project_config(host);
            self.element_debug.preview.invalidate_for_refresh();
            if report.warnings.is_empty() {
                host.status_message = tf(
                    "shell.refreshed_project_assets",
                    &[
                        ("models", &report.splat_entities_reloaded),
                        ("scripts", &report.scripts_reloaded),
                        ("audio", &report.audio_files_cleared),
                    ],
                ) /* Refreshed project assets (Ctrl+R): {models} models · {scripts} scripts · {audio} audio caches */;
            } else {
                host.status_message = tf(
                    "shell.refreshed_project_assets_warn",
                    &[
                        ("models", &report.splat_entities_reloaded),
                        ("scripts", &report.scripts_reloaded),
                        ("warns", &report.warnings.len()),
                    ],
                ) /* Refreshed project assets (Ctrl+R): {models} models · {scripts} scripts ({warns} warning(s) — see Output Log) */;
            }
        }
        if out.reload_scripts {
            self.editor_scripts.reload(host.project.vfs.as_ref());
            self.related_assets_cache.clear();
            match host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::ScriptReload { module: None },
                None,
            ) {
                Ok(rec) => host.status_message = rec.message,
                Err(e) => {
                    host.status_message = tf("shell.script_reload_failed_e", &[("e", &e)]) /* Script reload failed: {e} */;
                }
            }
        }
        if out.regen_luau_stubs {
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
                        self.content_browser.dirty_rescan = true;
                        host.status_message = t("shell.regenerated_splax_types_splax_d") /* Regenerated .splax/types/splax.d.luau & .luaurc */
                        .into();
                    }
                    Err(e) => {
                        host.status_message = tf("shell.failed_writing_luau_stubs_e", &[("e", &e)]) /* Failed writing Luau stubs: {e} */;
                    }
                }
            } else {
                host.status_message = t("shell.cannot_write_luau_stubs_into") /* Cannot write Luau stubs into a read-only .splaxpak project */
                .into();
            }
        }

        // ── Asset Preview & Viewer Actions (Audition, Light In-Place Save, One-Click Spawns) ──
        let pa = out.preview_actions;
        if pa.stop_audio {
            if let Some(prev) = self.asset_preview.active_audition.take() {
                host.audio.stop_playing_id(prev.playing_id, 40);
            }
        }
        if let Some((rel_path, looping, volume_db, duration_sec)) = pa.play_audio {
            if let Some(prev) = self.asset_preview.active_audition.take() {
                host.audio.stop_playing_id(prev.playing_id, 20);
            }
            let uri = format!("res://{rel_path}");
            let req = engine_audio::PlayVoiceRequest {
                entity_id: None,
                label: format!("Preview:{rel_path}"),
                source: engine_audio::AudioStreamSource::File { uri: uri.clone() },
                bus: "Master".into(),
                volume_db,
                pitch_scale: 1.0,
                looping,
                spatial: engine_audio::VoiceSpatialParams::default(),
            };
            match host.audio.play_native(req) {
                Ok(pid) => {
                    self.asset_preview.active_audition = Some(ActiveAudition {
                        rel_path: rel_path.clone(),
                        playing_id: pid,
                        started_at: engine_core::time::Instant::now(),
                        duration_sec,
                        looping,
                    });
                    host.status_message = tf("shell.auditioning_uri", &[("uri", &uri)]) /* Auditioning {uri} */;
                }
                Err(e) => {
                    host.status_message = tf("shell.audio_preview_failed_uri_e", &[("uri", &uri), ("e", &e)]) /* Audio preview failed for {uri}: {e} */;
                }
            }
        }
        if let Some((rel_path, content)) = pa.save_text_file {
            if let Some(root) = host.project.vfs.project_root() {
                let target = root.join(&rel_path);
                match std::fs::write(&target, &content) {
                    Ok(()) => {
                        self.asset_preview.invalidate(&rel_path);
                        self.content_browser.dirty_rescan = true;
                        if rel_path.starts_with("scripts/editor/") {
                            self.editor_scripts.reload(host.project.vfs.as_ref());
                            self.related_assets_cache.clear();
                        }
                        host.status_message = tf("shell.saved_res_rel_path", &[("rel_path", &rel_path)]) /* Saved res://{rel_path} */;
                    }
                    Err(e) => {
                        host.status_message = tf("shell.failed_saving_res_rel_path", &[("rel_path", &rel_path), ("e", &e)]) /* Failed saving res://{rel_path}: {e} */;
                    }
                }
            } else {
                host.status_message = t("shell.cannot_save_read_only_splaxpak") /* Cannot save in read-only .splaxpak project */
                .into();
            }
        }
        if let Some(rel_path) = pa.open_in_viewer {
            self.open_asset_in_viewer(rel_path);
        }
        if let Some(uri) = pa.open_scene_uri {
            self.project_ui.pending_load_scene_uri = Some(uri);
        }
        if let Some(uri) = pa.spawn_prefab_uri {
            self.project_ui.pending_instantiate_prefab_uri = Some(uri);
        }
        if let Some(path) = pa.import_3d_path {
            let import_opts = AssetImportOptions::default();
            if let Ok((eid, name, count, fmt)) = host.import_asset_into_scene(
                device,
                queue,
                CommandSource::Ui,
                &path,
                None,
                false,
                &import_opts,
                Transform::default(),
            ) {
                self.selected_entity = Some(eid);
                host.status_message = tf("shell.imported_label_name_count_splats_2", &[("label", &fmt.label()), ("name", &name), ("count", &count)]) /* Imported {label} '{name}' ({count} splats) */;
            }
        }
        if let Some(uri) = pa.spawn_sprite_uri {
            let stem = uri
                .rsplit('/')
                .next()
                .unwrap_or("Sprite")
                .split('.')
                .next()
                .unwrap_or("Sprite");
            let bp = EntityBlueprint {
                name: format!("Sprite_{stem}"),
                tags: vec!["sprite".into()],
                transform: Transform {
                    pos: [0.0, 0.8, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sprite_extrude",
                &engine_splat::sprite_extrude::SpriteExtrudeComp {
                    source_uri: Some(uri.clone()),
                    ..Default::default()
                },
            );
            if let Ok(rec) = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::SpawnEntity { blueprint: bp },
                None,
            ) {
                if let Some(eid) = rec.affected_entity {
                    self.selected_entity = Some(eid);
                }
                host.status_message = tf("shell.spawned_2_5d_sprite_from", &[("uri", &uri)]) /* Spawned 2.5D Sprite from {uri} */;
            }
        }
        if let Some(uri) = pa.spawn_audio_uri {
            let stem = uri
                .rsplit('/')
                .next()
                .unwrap_or("Sound")
                .split('.')
                .next()
                .unwrap_or("Sound");
            let bp = EntityBlueprint {
                name: format!("Audio_{stem}"),
                tags: vec!["audio".into()],
                ..Default::default()
            }
            .with_comp(
                "audio_source",
                &engine_audio::AudioSourceComp {
                    stream: engine_audio::AudioStreamSource::File { uri: uri.clone() },
                    ..Default::default()
                },
            );
            if let Ok(rec) = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::SpawnEntity { blueprint: bp },
                None,
            ) {
                if let Some(eid) = rec.affected_entity {
                    self.selected_entity = Some(eid);
                }
                host.status_message = tf("shell.spawned_audiosource_for_uri", &[("uri", &uri)]) /* Spawned AudioSource for {uri} */;
            }
        }
        if let Some(uri) = pa.spawn_vfx_uri {
            let stem = uri
                .rsplit('/')
                .next()
                .unwrap_or("Vfx")
                .split('.')
                .next()
                .unwrap_or("Vfx");
            let bp = EntityBlueprint {
                name: format!("VFX_{stem}"),
                tags: vec!["vfx".into()],
                transform: Transform {
                    pos: [0.0, 1.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "vfx_emitter",
                &engine_vfx::VfxEmitterComp {
                    recipe_uri: uri.clone(),
                    ..Default::default()
                },
            );
            if let Ok(rec) = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::SpawnEntity { blueprint: bp },
                None,
            ) {
                if let Some(eid) = rec.affected_entity {
                    self.selected_entity = Some(eid);
                }
                host.status_message = tf("shell.spawned_vfx_emitter_for_uri", &[("uri", &uri)]) /* Spawned VFX Emitter for {uri} */;
            }
        }
        if let Some(uri) = pa.spawn_sequencer_uri {
            let stem = uri
                .rsplit('/')
                .next()
                .unwrap_or("Seq")
                .split('.')
                .next()
                .unwrap_or("Seq");
            let bp = EntityBlueprint {
                name: format!("Sequencer_{stem}"),
                tags: vec!["sequencer".into()],
                ..Default::default()
            }
            .with_comp(
                "sequencer",
                &engine_cinematics::SequencerComp {
                    sequence_uri: uri.clone(),
                    ..Default::default()
                },
            );
            if let Ok(rec) = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::SpawnEntity { blueprint: bp },
                None,
            ) {
                if let Some(eid) = rec.affected_entity {
                    self.selected_entity = Some(eid);
                }
                host.status_message = tf("shell.spawned_sequencer_for_uri", &[("uri", &uri)]) /* Spawned Sequencer for {uri} */;
            }
        }
        if let Some(uri) = pa.attach_script_uri {
            if let Some(eid) = self.selected_entity {
                let scripts_dir = host.project.manifest.paths.scripts.clone();
                let _ = host.execute_command(
                    device,
                    queue,
                    CommandSource::Ui,
                    EngineCommand::PatchEntity {
                        id: eid,
                        patch: make_attach_script_patch(&uri, &scripts_dir),
                    },
                    None,
                );
                host.status_message = tf("shell.attached_uri_to_entity_eid", &[("uri", &uri), ("eid", &eid.0)]) /* Attached {uri} to Entity #{eid} */;
            }
        }
        if pa.reload_scripts {
            let _ = host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                EngineCommand::ScriptReload { module: None },
                None,
            );
        }
        if pa.focus_sequencer {
            focus_or_open_tab(&mut self.dock_state, EditorTab::Sequencer);
        }
        if pa.focus_input_panel {
            focus_or_open_tab(&mut self.dock_state, EditorTab::InputDebugger);
        }
        if let Some(msg) = pa.status_message {
            host.status_message = msg;
        }

        let mut switched_pending_uri = false;
        let pending_uri_will_load = if let Some(uri) = self.project_ui.pending_load_scene_uri.clone() {
            if !replace_current_on_open {
                if let Some(existing) = self.find_open_scene_by_uri(&uri) {
                    self.project_ui.pending_load_scene_uri = None;
                    self.activate_open_scene_index(existing, device, queue, host);
                    switched_pending_uri = true;
                    false
                } else {
                    if !self.scene_closed {
                        self.snapshot_active_scene_into_slot(host);
                    }
                    true
                }
            } else {
                true
            }
        } else {
            false
        };
        if !switched_pending_uri && apply_project_actions(device, queue, host, &mut self.project_ui)
        {
            self.reset_scene_state();
            let resolved_path = host
                .current_scene_uri
                .strip_prefix("res://")
                .and_then(|rel| host.project.vfs.project_root().map(|r| r.join(rel)))
                .filter(|p| p.is_file());
            let should_replace = if pending_uri_will_load {
                replace_current_on_open
            } else {
                // Switching entire project resets the open-scene workspace
                self.level_tools.active_place_template_id = None;
                self.open_scenes.clear();
                self.active_scene_idx = None;
                false
            };
            self.register_newly_loaded_scene(host, resolved_path, None, should_replace);
            self.scene_list.dirty_rescan = true;
            self.outliner_ui.whitebox_dirty = true;
            self.outliner_ui.prefabs.invalidate();
            self.content_browser.dirty_rescan = true;
            self.asset_preview.invalidate_all();
        }
        if self.sequencer_ui.pending_reset_preview {
            self.sequencer_ui.pending_reset_preview = false;
            host.clear_edit_seq_preview(queue);
        }
        if let Some((sid, t)) = self.sequencer_ui.pending_scrub.take() {
            if !host.mode.is_playing() {
                let _ = host.preview_sequence_scrub_edit(device, queue, sid, t);
            } else {
                if let Some(ref mut pw) = host.play_world {
                    if let Some(e) = pw.hecs_entity(sid) {
                        if let Ok(mut sc) = pw.ecs.get::<&mut engine_cinematics::SequencerComp>(e) {
                            sc.runtime.time = t;
                            sc.runtime.prev_time = t;
                        }
                    }
                }
                host.step_sequencers_and_camera_brain(device, queue, 0.0);
            }
        }
    }
}

fn apply_content_browser_actions(
    actions: ContentBrowserActions,
    dock_state: &mut DockState<EditorTab>,
    content_drawer_open: &mut bool,
    project_ui: &mut ProjectUiState,
    out: &mut EditorFrameOutput,
) {
    if let Some(uri) = actions.load_scene_uri {
        project_ui.pending_load_scene_uri = Some(uri);
        *content_drawer_open = false;
    }
    if let Some(uri) = actions.spawn_prefab_uri {
        project_ui.pending_instantiate_prefab_uri = Some(uri);
        *content_drawer_open = false;
    }
    if let Some(path) = actions.import_3d_path {
        out.import_3d_asset = Some(path);
        *content_drawer_open = false;
    }
    if let Some(uri) = actions.check_script_uri {
        project_ui.pending_check_script_uri = Some(uri);
    }
    if let Some(pair) = actions.save_selected_as_prefab {
        out.save_prefab = Some(pair);
    }
    if let Some(rel) = actions.open_in_viewer {
        out.open_in_viewer = Some(rel);
    }
    out.preview_actions.merge(actions.preview_actions);
    if actions.dock_in_layout {
        *content_drawer_open = false;
        focus_or_open_tab(dock_state, EditorTab::ContentBrowser);
    }
    if actions.refresh_project_assets {
        out.refresh_project_assets = true;
    }
    if let Some(msg) = actions.status_message {
        out.status_message_override = Some(msg);
    }
}

struct StudioTabViewer<'a> {
    host: &'a mut EngineHost,
    viewport: &'a EditorViewport,
    runtime_viewport: &'a EditorViewport,
    selected_entity: &'a mut Option<EntityId>,
    play_tool: PlayTool,
    viewport_tool_tab: &'a mut ViewportToolTab,
    gizmos: &'a mut GizmoSystem,
    saved_gizmo_visibility: &'a mut Option<GizmoVisibility>,
    splat_paint: &'a mut SplatPaintToolState,
    terrain_brush: &'a mut TerrainBrushUiState,
    chem_brush: &'a mut ChemBrushState,
    destruct_tool: &'a mut DestructToolState,
    inspector_ui: &'a mut InspectorUiState,
    outliner_ui: &'a mut OutlinerUiState,
    scene_list: &'a mut SceneListUiState,
    open_scenes: &'a [OpenSceneSummary],
    scene_closed: bool,
    content_browser: &'a mut ContentBrowserState,
    asset_preview: &'a mut AssetPreviewCache,
    related_for_content_selected: &'a [RelatedAssetLink],
    related_for_active_viewer: &'a [RelatedAssetLink],
    viewer_tabs: &'a mut Vec<String>,
    active_viewer_tab: &'a mut usize,
    timeline_ui: &'a mut TimelineUiState,
    sequencer_ui: &'a mut SequencerUiState,
    audio_mixer_ui: &'a mut AudioMixerUiState,
    input_panel_ui: &'a mut InputPanelUiState,
    element_debug: &'a mut ElementDebugPanelState,
    character_3c: &'a mut Character3CPanelState,
    physics_panel: &'a mut PhysicsPanelState,
    gm_console: &'a mut GmConsoleState,
    debug_panel_ui: &'a mut DebugPanelUiState,
    env_panel_ui: &'a mut EnvironmentPanelState,
    post_panel_ui: &'a mut PostProcessPanelState,
    project_ui: &'a mut ProjectUiState,
    runtime_ui: &'a mut RuntimeViewState,
    level_tools: &'a mut LevelToolsState,
    fly_cam: &'a mut FlyCameraState,
    collapsed_nodes: &'a mut HashSet<EntityId>,
    checkpoint_name: &'a mut String,
    out: &'a mut EditorFrameOutput,
}

impl TabViewer for StudioTabViewer<'_> {
    type Tab = EditorTab;

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            EditorTab::Viewport => self.ui_viewport(ui),
            EditorTab::Runtime => self.ui_runtime(ui),
            EditorTab::AssetViewer => self.ui_asset_viewer(ui),
            EditorTab::Hierarchy => self.ui_hierarchy(ui),
            EditorTab::SceneList => self.ui_scene_list(ui),
            EditorTab::PlaceActors => self.ui_place_actors(ui),
            EditorTab::Inspector => self.ui_inspector(ui),
            EditorTab::StyleAndPalette => {
                draw_style_panel(ui, self.host, &mut self.out.commands);
            }
            EditorTab::GraphicsSettings => {
                draw_graphics_settings_panel(ui, self.host, &mut self.out.commands);
            }
            EditorTab::WorldSettings => {
                let ws_out = draw_world_settings_panel(ui, self.host, &mut self.out.commands);
                if ws_out.export_png_native.is_some() {
                    self.out.export_png_native = ws_out.export_png_native;
                }
                if ws_out.export_png_upscaled.is_some() {
                    self.out.export_png_upscaled = ws_out.export_png_upscaled;
                }
            }
            EditorTab::EnvironmentLighting => {
                let env_out = draw_environment_panel(
                    ui,
                    self.host,
                    self.env_panel_ui,
                    &mut self.out.commands,
                );
                if let Some(eid) = env_out.select_entity {
                    *self.selected_entity = Some(eid);
                }
                if env_out.focus_inspector {
                    self.out.focus_tab = Some(EditorTab::Inspector);
                }
            }
            EditorTab::PostProcess => {
                draw_post_process_panel(ui, self.host, self.post_panel_ui, &mut self.out.commands);
            }
            EditorTab::ConsoleAndHistory => self.ui_console(ui),
            EditorTab::Profiler => {
                draw_profiler_debug_panel(ui, self.host, self.debug_panel_ui);
            }
            EditorTab::RenderDebugger => {
                draw_render_debugger_panel(
                    ui,
                    &self.host.state.settings,
                    self.host.renderer.last_graph_stats(),
                    self.host.renderer.last_pool_stats(),
                    self.host.renderer.bind_cache_stats(),
                    &mut self.out.commands,
                );
            }
            EditorTab::AgentPipeline => {
                ui.vertical_centered(|ui| {
                    ui.add_space(24.0);
                    ui.heading(t("shell.agent_harness_moved_external_window") /* Agent Harness moved to External Window */);
                    ui.label(t("shell.launch_splax_harness_via_tools") /* Launch `splax-harness` via Tools -> Launch Agent Harness (External Window). */);
                    ui.add_space(8.0);
                    if ui
                        .button(t("shell.launch_external_agent_harness") /* Launch External Agent Harness */)
                        .clicked()
                    {
                        self.out.launch_external_harness = true;
                    }
                });
            }
            EditorTab::Timeline => self.ui_timeline(ui),
            EditorTab::Sequencer => {
                draw_sequencer_panel(ui, self.host, self.sequencer_ui);
            }
            EditorTab::AudioMixer => {
                draw_audio_mixer_panel(
                    ui,
                    self.host,
                    self.audio_mixer_ui,
                    &mut self.out.commands,
                );
            }
            EditorTab::InputDebugger => {
                draw_input_panel(ui, self.host, self.input_panel_ui);
            }
            EditorTab::ElementDebugger => {
                draw_element_debugger_panel(
                    ui,
                    self.host,
                    self.element_debug,
                    *self.selected_entity,
                    &mut self.out.element_actions,
                );
            }
            EditorTab::Character3CTool => {
                draw_character_3c_panel(
                    ui,
                    self.host,
                    self.character_3c,
                    *self.selected_entity,
                    &mut self.runtime_ui.show_camera_debug,
                    &mut self.out.character_3c_actions,
                );
            }
            EditorTab::PhysicsWorkbench => {
                draw_physics_panel(
                    ui,
                    self.host,
                    self.physics_panel,
                    *self.selected_entity,
                    &mut self.out.physics_actions,
                );
            }
            EditorTab::ContentBrowser => self.ui_content_browser(ui),
        }
    }

    fn context_menu(
        &mut self,
        ui: &mut egui::Ui,
        tab: &mut Self::Tab,
        _surface: egui_dock::SurfaceIndex,
        _node: egui_dock::NodeIndex,
    ) {
        if ui
            .button(t("tool_docs.tab_context_open") /* Tool Guide & Parameter Docs... */)
            .clicked()
        {
            self.out.open_tool_docs = Some(*tab);
            ui.close_menu();
        }
        ui.separator();
    }

    fn closeable(&mut self, tab: &mut Self::Tab) -> bool {
        tab.closeable()
    }

    fn scroll_bars(&self, tab: &Self::Tab) -> [bool; 2] {
        match tab {
            // ElementDebugger manages its own pinned header + responsive internal ScrollAreas
            // so outer dock scrollbars never fight clicks, scroll wheel, or split-column layout.
            EditorTab::ElementDebugger => [false, false],
            _ => [true, true],
        }
    }
}

impl StudioTabViewer<'_> {
    /// Dedicated Unity-style `RunTime` (Game) window:
    /// - Renders strictly through the active Game Camera (`CameraBrain` / `VirtualCameraComp` / primary `CameraComp`)
    /// - Zero editor gizmos or selection outlines; displays live `UiCanvasComp` HUD
    /// - Captures Play-mode mouse position, delta, buttons, and scroll wheel cleanly into `host.input`
    /// - Provides aspect-ratio letterboxing, Maximize-on-Play, Mute Audio, and live Stats HUD
    fn ui_runtime(&mut self, ui: &mut egui::Ui) {
        self.out.runtime_viewport_visible = true;
        let is_playing = self.host.mode.is_playing();
        let is_paused = matches!(self.host.mode, engine_runtime::host::EngineMode::Play { paused: true });

        // ── Unity-Style RunTime Top Control Bar ──
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;

            let (badge_text, badge_col) = if is_paused {
                (t("shell.runtime.status_paused") /* ⏸ PAUSED */, theme::PAUSE_AMBER)
            } else if is_playing {
                (t("shell.runtime.status_playing") /* ● PLAYING */, theme::PLAY_GREEN)
            } else {
                (t("shell.runtime.status_preview") /* ● PREVIEW */, theme::TEXT_MUTED)
            };
            ui.label(egui::RichText::new(badge_text).size(11.0).strong().color(badge_col));

            ui.separator();

            // Quick Transport (Play / Pause / Step / Stop)
            if icons::icon_label_button(
                ui,
                IconKind::Play,
                if is_playing && !is_paused {
                    theme::PLAY_GREEN
                } else {
                    theme::TEXT_PRIMARY
                },
                "",
                is_playing && !is_paused,
            )
            .on_hover_text(t("shell.runtime.play_tooltip") /* Play in RunTime window (F5) */)
            .clicked()
            {
                self.out.commands.push((
                    EngineCommand::SetSimControl {
                        control: SimControl::Play,
                    },
                    None,
                ));
            }
            if icons::icon_label_button(
                ui,
                IconKind::Pause,
                if is_paused {
                    theme::PAUSE_AMBER
                } else {
                    theme::TEXT_PRIMARY
                },
                "",
                is_paused,
            )
            .on_hover_text(t("shell.runtime.pause_tooltip") /* Pause / Resume Play */)
            .clicked()
            {
                self.out.commands.push((
                    EngineCommand::SetSimControl {
                        control: SimControl::Pause,
                    },
                    None,
                ));
            }
            if icons::icon_label_button(ui, IconKind::Step, theme::TEXT_PRIMARY, "", false)
                .on_hover_text(t("shell.runtime.step_tooltip") /* Step One Frame */)
                .clicked()
            {
                self.out.commands.push((
                    EngineCommand::StepSim {
                        frames: 1,
                        dt: None,
                    },
                    None,
                ));
            }
            if ui
                .add_enabled_ui(is_playing, |ui| {
                    icons::icon_label_button(
                        ui,
                        IconKind::Stop,
                        if is_playing {
                            theme::ERROR_RED
                        } else {
                            theme::TEXT_MUTED
                        },
                        "",
                        false,
                    )
                    .on_hover_text(t("shell.runtime.stop_tooltip") /* Stop Play & Return to Scene (F5) */)
                })
                .inner
                .clicked()
            {
                self.out.commands.push((
                    EngineCommand::SetSimControl {
                        control: SimControl::Stop,
                    },
                    None,
                ));
            }

            ui.separator();

            // Aspect Ratio selector
            egui::ComboBox::from_id_salt("runtime_aspect_preset")
                .width(105.0)
                .selected_text(self.runtime_ui.aspect.label())
                .show_ui(ui, |ui| {
                    for &preset in RuntimeAspectPreset::ALL {
                        ui.selectable_value(&mut self.runtime_ui.aspect, preset, preset.label());
                    }
                });

            // Maximize on Play
            ui.toggle_value(
                &mut self.runtime_ui.maximize_on_play,
                t("shell.runtime.maximize_on_play") /* Maximize on Play */,
            )
            .on_hover_text(t("shell.runtime.maximize_on_play_tip") /* Automatically maximize RunTime while playing and restore layout on Stop */);

            // Mute Audio
            if ui
                .toggle_value(
                    &mut self.runtime_ui.mute_audio,
                    t("shell.runtime.mute_audio") /* Mute */,
                )
                .changed()
            {
                self.out.commands.push((
                    EngineCommand::AudioBusSet {
                        bus: "Master".to_string(),
                        volume_db: None,
                        mute: Some(self.runtime_ui.mute_audio),
                        solo: None,
                        bypass_fx: None,
                    },
                    None,
                ));
            }

            // Stats HUD toggle
            ui.toggle_value(
                &mut self.runtime_ui.show_stats,
                t("shell.runtime.stats") /* Stats */,
            );

            // Cinemachine Camera Debug Guides toggle (Dead/Soft Zone + Lookahead + Scene 3D Trajectory)
            ui.toggle_value(
                &mut self.runtime_ui.show_camera_debug,
                t("shell.runtime.cam_debug") /* Cam Debug */,
            )
            .on_hover_text(t("shell.runtime.cam_debug_tip") /* Show Unity Cinemachine Dead/Soft Zone guides, lookahead & Scene 3D trajectory cage */);

            // Live Cinemachine / A Short Hike Camera Tuner Drawer toggle
            ui.toggle_value(
                &mut self.runtime_ui.show_camera_tuner,
                t("shell.runtime.cam_tuner") /* Cam Tuner */,
            )
            .on_hover_text(t("shell.runtime.cam_tuner_tip") /* Open live Cinemachine & A Short Hike camera tuning drawer (live in Edit & Play) */);

            // Quick open dockable Character 3C Tuner Tool
            if ui
                .button(t("shell.runtime.char_3c_tool") /* 3C Tool */)
                .on_hover_text(t("shell.runtime.char_3c_tool_tip") /* Open the dockable Character 3C Tuner window (Locomotion, Jump Metrics, Camera, Brush) */)
                .clicked()
            {
                self.out.open_character_3c_tab = true;
            }

            // Quick open dockable Physics Workbench
            if ui
                .button(t("shell.runtime.physics_tool") /* Physics */)
                .on_hover_text(t("shell.runtime.physics_tool_tip") /* Open the dockable Physics Workbench (Solver, Forces, Water Flow, 3D Wind, Collision Matrix) */)
                .clicked()
            {
                self.out.open_physics_tab = true;
            }

            // Quick toggle Runtime GM Console (~)
            if ui
                .toggle_value(
                    &mut self.gm_console.open,
                    t("shell.runtime.gm_console") /* GM (~) */,
                )
                .on_hover_text(t("shell.runtime.gm_console_tip") /* Toggle Runtime GM Command Console (~) with autocomplete & showGzimos / showElementGzimos */)
                .changed()
                && self.gm_console.open
            {
                self.gm_console.focus_input_next_frame = true;
            }

            // Active Game Camera readout (right-aligned)
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let cam_label = match self.host.active_game_camera_name() {
                    Some(name) => tf("shell.runtime.cam_badge", &[("name", &name)]) /* Cam: {name} */,
                    None => t("shell.runtime.no_game_cam") /* Fallback View (No Camera Comp) */.to_string(),
                };
                ui.label(
                    egui::RichText::new(cam_label)
                        .size(10.5)
                        .color(theme::TEXT_SECONDARY),
                );
            });
        });
        ui.separator();

        // ── Letterboxed RunTime Canvas ──
        let avail = ui.available_size();
        let (outer_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        ui.painter().rect_filled(outer_rect, 0.0, egui::Color32::from_rgb(10, 12, 16));

        let display_size = if let Some(target_aspect) = self.runtime_ui.aspect.ratio() {
            let cur_aspect = outer_rect.width() / outer_rect.height().max(1.0);
            if cur_aspect > target_aspect {
                let h = outer_rect.height().max(64.0);
                egui::vec2((h * target_aspect).max(64.0), h)
            } else {
                let w = outer_rect.width().max(64.0);
                egui::vec2(w, (w / target_aspect).max(64.0))
            }
        } else {
            egui::vec2(outer_rect.width().max(64.0), outer_rect.height().max(64.0))
        };
        let display_rect = egui::Rect::from_center_size(outer_rect.center(), display_size);

        let ppp = ui.ctx().pixels_per_point();
        let phys_w = (display_rect.width() * ppp).round().max(64.0) as u32;
        let phys_h = (display_rect.height() * ppp).round().max(64.0) as u32;
        self.out.desired_runtime_viewport_size = Some((phys_w, phys_h));

        let resp = ui.put(
            display_rect,
            egui::Image::new((self.runtime_viewport.texture_id, display_rect.size()))
                .sense(egui::Sense::click_and_drag()),
        );
        self.out.runtime_viewport_hovered = resp.hovered();

        // Subtle emerald border while live Playing so it's unmistakable from the Scene tab
        if is_playing {
            let stroke_col = if is_paused {
                theme::PAUSE_AMBER.gamma_multiply(0.75)
            } else {
                theme::PLAY_GREEN.gamma_multiply(0.75)
            };
            ui.painter().rect_stroke(
                display_rect.shrink(1.0),
                0.0,
                egui::Stroke::new(2.0_f32, stroke_col),
                egui::StrokeKind::Inside,
            );
        }

        // ── Play-mode Mouse, Cursor Capture & Focus Forwarding to `host.input` (Genshin-style!) ──
        let free_look_mode = self.host.wants_free_mouse_look();
        if is_playing {
            let (alt_down, esc_pressed) = ui.input(|i| {
                (
                    i.modifiers.alt,
                    i.key_pressed(egui::Key::Escape),
                )
            });
            if is_paused || !free_look_mode || esc_pressed {
                self.runtime_ui.cursor_captured = false;
            }
            let was_captured = self.runtime_ui.cursor_captured;
            if (resp.clicked() || resp.drag_started()) && !alt_down {
                self.runtime_ui.focused = true;
                if free_look_mode && !is_paused {
                    self.runtime_ui.cursor_captured = true;
                }
            }
            let active_lock = !is_paused
                && free_look_mode
                && self.runtime_ui.focused
                && self.runtime_ui.cursor_captured
                && !alt_down
                && !self.gm_console.open
                && !ui.ctx().wants_keyboard_input();
            self.out.want_runtime_cursor_lock = active_lock;
            self.host.input.cursor_locked = active_lock;

            if active_lock {
                // While OS cursor is locked, Studio's winit loop feeds raw DeviceEvent::MouseMotion,
                // MouseInput, and MouseWheel directly to `host.input`. Keep `mouse_pos` centered for crosshair aiming!
                self.host.input.mouse_pos = [phys_w as f32 * 0.5, phys_h as f32 * 0.5];
                if !was_captured {
                    // Consume the lock-acquisition click cleanly without misfiring a cast or dip on frame 0
                    self.host.input.set_mouse_button(0, false);
                    self.host.input.set_mouse_button(1, false);
                    self.host.input.mouse_just_pressed = [false; 3];
                }
            } else {
                let pointer_active = resp.hovered()
                    || resp.dragged()
                    || resp.is_pointer_button_down_on()
                    || self.runtime_ui.focused;
                if pointer_active && !ui.ctx().wants_keyboard_input() {
                    ui.input(|i| {
                        if let Some(pos) = i.pointer.latest_pos() {
                            let lx = (pos.x - display_rect.min.x).clamp(0.0, display_rect.width());
                            let ly = (pos.y - display_rect.min.y).clamp(0.0, display_rect.height());
                            self.host.input.mouse_pos = [lx * ppp, ly * ppp];
                        }
                        if resp.hovered() || resp.dragged() || resp.is_pointer_button_down_on() {
                            let delta = i.pointer.delta();
                            if delta.x.abs() > 1e-4 || delta.y.abs() > 1e-4 {
                                self.host.input.add_mouse_delta(delta.x, delta.y);
                            }
                            self.host
                                .input
                                .set_mouse_button(0, i.pointer.primary_down());
                            self.host
                                .input
                                .set_mouse_button(1, i.pointer.secondary_down());
                            self.host
                                .input
                                .set_mouse_button(2, i.pointer.middle_down());
                            let scroll = i.raw_scroll_delta.y;
                            if scroll.abs() > 0.01 {
                                self.host.input.add_mouse_wheel(scroll / 40.0);
                            }
                        } else {
                            self.host.input.set_mouse_button(0, false);
                            self.host.input.set_mouse_button(1, false);
                            self.host.input.set_mouse_button(2, false);
                        }
                    });
                }
            }
        } else {
            self.runtime_ui.cursor_captured = false;
            self.out.want_runtime_cursor_lock = false;
            self.host.input.cursor_locked = false;
        }

        // ── Optional Unity-Style RunTime Stats Overlay ──
        if self.runtime_ui.show_stats {
            let stats_rect = egui::Rect::from_min_size(
                egui::pos2(display_rect.right() - 228.0, display_rect.top() + 10.0),
                egui::vec2(218.0, 66.0),
            );
            ui.painter().rect_filled(
                stats_rect,
                egui::CornerRadius::same(5),
                egui::Color32::from_rgba_unmultiplied(14, 17, 24, 212),
            );
            ui.painter().rect_stroke(
                stats_rect,
                egui::CornerRadius::same(5),
                egui::Stroke::new(1.0_f32, theme::BORDER_STRONG),
                egui::StrokeKind::Inside,
            );
            ui.painter().text(
                egui::pos2(stats_rect.left() + 8.0, stats_rect.top() + 12.0),
                egui::Align2::LEFT_CENTER,
                t("shell.runtime.stats_title") /* RunTime Stats */,
                egui::FontId::proportional(11.0),
                theme::ACCENT_BLUE,
            );
            ui.painter().text(
                egui::pos2(stats_rect.left() + 8.0, stats_rect.top() + 31.0),
                egui::Align2::LEFT_CENTER,
                tf(
                    "shell.runtime.stats_fps",
                    &[
                        ("fps", &format!("{:.1}", self.host.fps_smooth)),
                        ("ms", &format!("{:.2}", self.host.frame_ms)),
                    ],
                ) /* FPS: {fps} ({ms} ms) */,
                egui::FontId::monospace(10.5),
                theme::TEXT_PRIMARY,
            );
            let splats = self.host.pool.splat_count;
            ui.painter().text(
                egui::pos2(stats_rect.left() + 8.0, stats_rect.top() + 50.0),
                egui::Align2::LEFT_CENTER,
                tf(
                    "shell.runtime.stats_res",
                    &[("w", &phys_w), ("h", &phys_h), ("splats", &splats)],
                ) /* Res: {w}×{h}  Splats: {splats} */,
                egui::FontId::monospace(10.5),
                theme::TEXT_SECONDARY,
            );
        }

        // ── Optional Unity Cinemachine Game Window Guides (Dead/Soft Zone + Lookahead + Telemetry) ──
        if self.runtime_ui.show_camera_debug {
            if let Some(tele) = self.host.active_camera_telemetry() {
                let game_cam = self.host.game_camera();
                crate::gizmos::GizmoSystem::draw_cinemachine_runtime_guides(
                    ui,
                    display_rect,
                    &game_cam,
                    &tele,
                );
            }
        }

        // ── Runtime GM 3D Gizmos (`showGzimos` all gizmos / `showElementGzimos` element-only gizmos / `showPhysicsGzimos` physics gizmos) ──
        if self.gm_console.show_all_gizmos || self.gm_console.show_element_gizmos {
            let game_cam = self.host.game_camera();
            draw_runtime_gm_gizmos(
                ui,
                display_rect,
                self.host,
                &game_cam,
                self.gizmos,
                self.gm_console,
                *self.selected_entity,
            );
        }
        if self.physics_panel.show_overlay
            || self.gm_console.show_physics_gizmos
            || self.gm_console.show_all_gizmos
        {
            let game_cam = self.host.game_camera();
            draw_physics_debug_overlay(
                ui,
                display_rect,
                self.host,
                &game_cam,
                self.physics_panel,
                self.gm_console.show_physics_gizmos || self.gm_console.show_all_gizmos,
            );
        }

        // ── Runtime GM Command Console Overlay (`~` toggle, IDE-style autocomplete) ──
        if self.gm_console.open {
            self.character_3c.ensure_project_config_loaded(self.host);
            let bookmarks = self.character_3c.active_bookmarks(self.host);
            let spawn_pos = self
                .host
                .active_character_entity_id(*self.selected_entity)
                .and_then(|cid| self.host.character_pos_yaw(cid))
                .map(|(_, _, sp)| sp)
                .unwrap_or([0.0, 0.08, 0.0]);
            draw_gm_console_overlay(
                ui.ctx(),
                display_rect,
                self.gm_console,
                &bookmarks,
                spawn_pos,
                &mut self.out.gm_actions,
            );
        }

        // ── Optional Live Cinemachine / A Short Hike Camera Tuner Panel (Works LIVE in Edit & Play!) ──
        if self.runtime_ui.show_camera_tuner {
            if let Some((vcam_id, mut vc)) = self.host.active_virtual_camera_comp() {
                let mut changed = false;
                let mut clear_trail = false;
                egui::Window::new(t("shell.runtime.tuner_title") /* Cinemachine / A Short Hike Live Tuner */)
                    .id(egui::Id::new("splax_runtime_cinemachine_tuner"))
                    .collapsible(true)
                    .resizable(false)
                    .default_width(310.0)
                    .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-14.0, -44.0))
                    .show(ui.ctx(), |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .small_button(t("shell.runtime.tuner_preset_genshin") /* Genshin Free-Look */)
                                .clicked()
                            {
                                let tgt = match vc.body {
                                    engine_cinematics::CameraBodyMode::ThirdPersonOrbit { target_entity, .. }
                                    | engine_cinematics::CameraBodyMode::FollowTarget { target_entity, .. } => target_entity,
                                    _ => 1,
                                };
                                vc.body = engine_cinematics::CameraBodyMode::third_person_genshin(tgt);
                                vc.lens.fov_y_deg = 45.0;
                                changed = true;
                            }
                            if ui
                                .small_button(t("shell.runtime.tuner_preset_short_hike") /* A Short Hike Airy */)
                                .clicked()
                            {
                                let tgt = match vc.body {
                                    engine_cinematics::CameraBodyMode::ThirdPersonOrbit { target_entity, .. }
                                    | engine_cinematics::CameraBodyMode::FollowTarget { target_entity, .. } => target_entity,
                                    _ => 1,
                                };
                                vc.body = engine_cinematics::CameraBodyMode::third_person_short_hike(tgt);
                                vc.lens.fov_y_deg = 43.0;
                                changed = true;
                            }
                            if ui
                                .small_button(t("shell.runtime.tuner_preset_ots") /* Over-Shoulder */)
                                .clicked()
                            {
                                if let engine_cinematics::CameraBodyMode::ThirdPersonOrbit {
                                    ref mut distance,
                                    ref mut pitch_deg,
                                    ref mut shoulder_offset,
                                    ref mut dead_zone_size,
                                    ref mut lookahead_time,
                                    ..
                                } = vc.body
                                {
                                    *distance = 5.4;
                                    *pitch_deg = 16.0;
                                    *shoulder_offset = 0.48;
                                    *dead_zone_size = [0.22, 0.30, 0.22];
                                    *lookahead_time = 0.24;
                                    vc.lens.fov_y_deg = 46.0;
                                    changed = true;
                                }
                            }
                            if ui
                                .small_button(t("shell.runtime.tuner_preset_bird") /* Scenic Vista */)
                                .clicked()
                            {
                                if let engine_cinematics::CameraBodyMode::ThirdPersonOrbit {
                                    ref mut distance,
                                    ref mut pitch_deg,
                                    ref mut shoulder_offset,
                                    ref mut speed_zoom_out,
                                    ..
                                } = vc.body
                                {
                                    *distance = 12.5;
                                    *pitch_deg = 36.0;
                                    *shoulder_offset = 0.0;
                                    *speed_zoom_out = 2.6;
                                    vc.lens.fov_y_deg = 40.0;
                                    changed = true;
                                }
                            }
                        });
                        ui.separator();
                        if let engine_cinematics::CameraBodyMode::ThirdPersonOrbit {
                            ref mut distance,
                            ref mut pitch_deg,
                            ref mut shoulder_offset,
                            ref mut damping_xyz,
                            ref mut dead_zone_size,
                            ref mut soft_zone_size,
                            ref mut lookahead_time,
                            ref mut lookahead_smoothing,
                            ref mut rig_bottom_scale,
                            ref mut rig_top_scale,
                            ref mut speed_zoom_out,
                            ref mut speed_fov_boost,
                            ref mut elevation_pull_back,
                            ref mut auto_align_strength,
                            ..
                        } = vc.body
                        {
                            changed |= ui
                                .add(egui::Slider::new(distance, 3.0..=22.0).text(t("inspector.virtual_camera.distance") /* Distance: */))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(pitch_deg, -10.0..=68.0).text(t("inspector.virtual_camera.yaw_pitch") /* Yaw / Pitch°: */))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut vc.lens.fov_y_deg, 24.0..=80.0).text(t("inspector.virtual_camera.fov") /* FOV: */))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(shoulder_offset, -1.5..=1.5).text(t("inspector.virtual_camera.shoulder_offset") /* Shoulder Offset: */))
                                .changed();
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label(t("inspector.virtual_camera.damping_xyz") /* Damping X/Y/Z: */);
                                for v in damping_xyz.iter_mut() {
                                    changed |= ui.add(egui::DragValue::new(v).speed(0.15).range(0.0..=30.0)).changed();
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(t("inspector.virtual_camera.dead_zone") /* Dead Zone X/Y/Z: */);
                                for v in dead_zone_size.iter_mut() {
                                    changed |= ui.add(egui::DragValue::new(v).speed(0.02).range(0.0..=4.0)).changed();
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(t("inspector.virtual_camera.soft_zone") /* Soft Zone X/Y/Z: */);
                                for v in soft_zone_size.iter_mut() {
                                    changed |= ui.add(egui::DragValue::new(v).speed(0.04).range(0.1..=8.0)).changed();
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(t("inspector.virtual_camera.lookahead") /* Lookahead s / Smooth: */);
                                changed |= ui.add(egui::DragValue::new(lookahead_time).speed(0.02).range(0.0..=1.8)).changed();
                                changed |= ui.add(egui::DragValue::new(lookahead_smoothing).speed(0.15).range(0.5..=25.0)).changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label(t("inspector.virtual_camera.rig_scales") /* Rig Curve (Bot/Top): */);
                                changed |= ui.add(egui::DragValue::new(rig_bottom_scale).speed(0.02).range(0.45..=1.6)).changed();
                                changed |= ui.add(egui::DragValue::new(rig_top_scale).speed(0.02).range(0.6..=2.2)).changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label(t("inspector.virtual_camera.speed_zoom_fov") /* Speed Zoom / FOV+: */);
                                changed |= ui.add(egui::DragValue::new(speed_zoom_out).speed(0.05).range(0.0..=8.0)).changed();
                                changed |= ui.add(egui::DragValue::new(speed_fov_boost).speed(0.2).range(0.0..=20.0)).changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label(t("inspector.virtual_camera.elev_align") /* Elev Pull / AutoAlign: */);
                                changed |= ui.add(egui::DragValue::new(elevation_pull_back).speed(0.03).range(0.0..=2.5)).changed();
                                changed |= ui.add(egui::DragValue::new(auto_align_strength).speed(0.05).range(0.0..=4.0)).changed();
                            });
                        }
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.checkbox(
                                &mut self.runtime_ui.tuner_persist_to_scene,
                                t("shell.runtime.tuner_persist") /* Keep Edits on Stop */,
                            );
                            if ui
                                .small_button(t("shell.runtime.tuner_clear_trail") /* Clear Trail */)
                                .clicked()
                            {
                                clear_trail = true;
                            }
                        });
                    });
                if changed {
                    self.host.patch_live_virtual_camera(
                        vcam_id,
                        vc,
                        self.runtime_ui.tuner_persist_to_scene,
                    );
                }
                if clear_trail {
                    self.host.camera_brain.recent_eye_trail.clear();
                }
            }
        }

        // ── Bottom Status Hint Pill (Edit preview vs Play focus / Genshin cursor-lock reminder) ──
        let hint_text = if !is_playing {
            Some(t("shell.runtime.edit_preview_hint") /* RunTime Preview · Click ▶ Play (F5) to run */)
        } else if free_look_mode && !self.runtime_ui.cursor_captured && !is_paused {
            Some(t("shell.runtime.free_look_hint") /* Click canvas to lock free camera · Move mouse to turn · Scroll to zoom · Hold Alt for cursor · Esc to unlock */)
        } else if !self.runtime_ui.focused && !resp.hovered() {
            Some(t("shell.runtime.click_to_focus_hint") /* Click canvas to focus · WASD Move · Space Jump · RMB Orbit · LMB Action */)
        } else {
            None
        };
        if let Some(hint) = hint_text {
            let pill_w = (display_rect.width() - 24.0).clamp(180.0, 520.0);
            let pill_rect = egui::Rect::from_center_size(
                egui::pos2(display_rect.center().x, display_rect.bottom() - 22.0),
                egui::vec2(pill_w, 24.0),
            );
            ui.painter().rect_filled(
                pill_rect,
                egui::CornerRadius::same(12),
                egui::Color32::from_rgba_unmultiplied(15, 18, 26, 200),
            );
            ui.painter().text(
                pill_rect.center(),
                egui::Align2::CENTER_CENTER,
                hint,
                egui::FontId::proportional(11.0),
                theme::TEXT_PRIMARY,
            );
        }
    }

    fn ui_viewport(&mut self, ui: &mut egui::Ui) {
        self.out.scene_viewport_visible = true;
        let active_cam_id = self.host.active_primary_camera().map(|(_, id)| id);
        let active_cam_name = active_cam_id.and_then(|cid| {
            self.host
                .active_world()
                .entity_summary(cid)
                .map(|s| s.name)
        });
        let has_game_cam = active_cam_id.is_some();
        if !has_game_cam {
            self.host.preview_game_camera = false;
        }
        let previewing_game_cam = self.host.preview_game_camera && has_game_cam;

        // Compact single-row Viewport Header Bar (Editor Camera, Game Cam Preview, Gizmos, Debug View)
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;

            let free_cam_enabled = !previewing_game_cam;
            if ui
                .add_enabled(
                    free_cam_enabled,
                    egui::SelectableLabel::new(
                        self.host.state.camera.projection == ProjectionMode::Orthographic,
                        t("shell.ortho") /* Ortho */,
                    ),
                )
                .on_hover_text(t("shell.editor_viewport_free_camera_isometric") /* Editor Viewport free camera: Isometric Orthographic projection */)
                .clicked()
            {
                self.out.commands.push((
                    EngineCommand::SetCameraPreset {
                        preset: CameraPreset::Isometric,
                    },
                    None,
                ));
            }
            if ui
                .add_enabled(
                    free_cam_enabled,
                    egui::SelectableLabel::new(
                        self.host.state.camera.projection == ProjectionMode::Perspective,
                        t("shell.persp") /* Persp */,
                    ),
                )
                .on_hover_text(t("shell.editor_viewport_free_camera_perspective") /* Editor Viewport free camera: Perspective projection */)
                .clicked()
            {
                self.out.commands.push((
                    EngineCommand::SetCameraPreset {
                        preset: CameraPreset::Perspective,
                    },
                    None,
                ));
            }
            if ui
                .add_enabled(free_cam_enabled, egui::Button::new(t("shell.frame") /* Frame */))
                .on_hover_text(t("shell.frame_editor_viewport_free_camera") /* Frame the Editor Viewport free camera to scene bounds (F) */)
                .clicked()
            {
                self.out.commands.push((EngineCommand::FrameCamera, None));
            }
            ui.add_enabled_ui(free_cam_enabled, |ui| {
                ui.menu_button(t("shell.cam") /* Cam ▾ */, |ui| {
                    ui.set_min_width(210.0);
                    ui.strong(t("shell.view_presets") /* View Presets */);
                    ui.horizontal_wrapped(|ui| {
                        for (label, preset) in [
                            (t("shell.iso") /* Iso */, CameraPreset::Isometric),
                            (t("shell.persp") /* Persp */, CameraPreset::Perspective),
                            (t("shell.front") /* Front */, CameraPreset::Front),
                            (t("shell.top") /* Top */, CameraPreset::Top),
                            (t("shell.side") /* Side */, CameraPreset::Side),
                        ] {
                            if ui.small_button(label).clicked() {
                                self.out
                                    .commands
                                    .push((EngineCommand::SetCameraPreset { preset }, None));
                                ui.close_menu();
                            }
                        }
                    });
                    ui.separator();
                    let cam = &self.host.state.camera;
                    match cam.projection {
                        ProjectionMode::Perspective => {
                            let mut fov = cam.fov_y_deg;
                            if ui
                                .add(
                                    egui::Slider::new(&mut fov, 15.0..=110.0)
                                        .text(t("shell.fov_y") /* FOV Y ° */),
                                )
                                .changed()
                            {
                                self.out.commands.push((
                                    EngineCommand::SetCamera {
                                        patch: CameraPatch {
                                            fov_y_deg: Some(fov),
                                            ..Default::default()
                                        },
                                    },
                                    Some("cam:fov".into()),
                                ));
                            }
                        }
                        ProjectionMode::Orthographic => {
                            let mut hh = cam.ortho_half_height;
                            if ui
                                .add(
                                    egui::Slider::new(&mut hh, 0.3..=600.0)
                                        .logarithmic(true)
                                        .text(t("shell.ortho_half_h") /* Ortho Half-H */),
                                )
                                .changed()
                            {
                                self.out.commands.push((
                                    EngineCommand::SetCamera {
                                        patch: CameraPatch {
                                            ortho_half_height: Some(hh),
                                            ..Default::default()
                                        },
                                    },
                                    Some("cam:ortho_hh".into()),
                                ));
                            }
                            let mut snap = cam.pixel_snap;
                            if ui
                                .checkbox(&mut snap, t("shell.pixel_grid_snap") /* Pixel Grid Snap */)
                                .changed()
                            {
                                self.out.commands.push((
                                    EngineCommand::SetCamera {
                                        patch: CameraPatch {
                                            pixel_snap: Some(snap),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }
                        }
                    }
                    ui.separator();
                    let mut tt = cam.auto_turntable;
                    if ui
                        .checkbox(&mut tt, t("shell.auto_turntable") /* Auto Turntable */)
                        .changed()
                    {
                        self.out.commands.push((
                            EngineCommand::SetCamera {
                                patch: CameraPatch {
                                    auto_turntable: Some(tt),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }
                    if tt {
                        let mut spd = cam.turntable_speed;
                        if ui
                            .add(
                                egui::Slider::new(&mut spd, -3.0..=3.0)
                                    .text(t("shell.turntable_speed") /* Turntable Speed */),
                            )
                            .changed()
                        {
                            self.out.commands.push((
                                EngineCommand::SetCamera {
                                    patch: CameraPatch {
                                        turntable_speed: Some(spd),
                                        ..Default::default()
                                    },
                                },
                                Some("cam:tt_speed".into()),
                            ));
                        }
                    }
                });
            });

            ui.separator();

            let game_cam_tip = match (active_cam_id, active_cam_name.as_deref()) {
                (Some(cid), Some(name)) => tf("shell.preview_scene_camera_entity_cid", &[("cid", &cid.0), ("name", &name)]) /* Preview scene Camera entity #{cid} '{name}' in Viewport */,
                _ => t("shell.no_active_cameracomp_entity_scene") /* No active CameraComp entity in scene (add Camera via + Add) */
                .to_string(),
            };
            ui.add_enabled_ui(has_game_cam, |ui| {
                if icons::icon_label_button(
                    ui,
                    IconKind::Camera,
                    if previewing_game_cam {
                        theme::ACCENT_BLUE
                    } else {
                        theme::TEXT_SECONDARY
                    },
                    t("shell.game_cam") /* Game Cam */,
                    previewing_game_cam,
                )
                .on_hover_text(game_cam_tip)
                .clicked()
                {
                    self.host.preview_game_camera = !self.host.preview_game_camera;
                }
            });
            if previewing_game_cam {
                if let Some(cid) = active_cam_id {
                    let badge = format!(
                        "#{} {}",
                        cid.0,
                        active_cam_name.as_deref().unwrap_or(t("shell.camera") /* Camera */)
                    );
                    if ui
                        .small_button(egui::RichText::new(badge).color(theme::PAUSE_AMBER))
                        .on_hover_text(t("shell.viewport_orbit_locked_game_camera") /* Viewport orbit locked to Game Camera. Click to select Camera in Details. */)
                        .clicked()
                    {
                        *self.selected_entity = Some(cid);
                        self.out.focus_tab = Some(EditorTab::Inspector);
                    }
                }
            }

            ui.separator();

            // Viewport Editor Mode selector (moved from Main Toolbar to replace W/E/R buttons; W/E/R hotkeys & right tool rail still active!)
            let cur_tab = *self.viewport_tool_tab;
            let mode_icon = match cur_tab {
                ViewportToolTab::SelectGizmo => IconKind::Select,
                ViewportToolTab::SplatPaint => IconKind::Paint,
                ViewportToolTab::TerrainSculpt => IconKind::Terrain,
                ViewportToolTab::ChemBrush => IconKind::Chem,
                ViewportToolTab::DestructTool => IconKind::Destruct,
            };
            icons::draw_inline_icon(ui, 13.0, mode_icon, theme::ACCENT_BLUE);
            let mut selected_mode = cur_tab;
            egui::ComboBox::from_id_salt("viewport_editor_mode_combo")
                .width(108.0)
                .selected_text(cur_tab.label())
                .show_ui(ui, |ui| {
                    for tab in [
                        ViewportToolTab::SelectGizmo,
                        ViewportToolTab::SplatPaint,
                        ViewportToolTab::TerrainSculpt,
                        ViewportToolTab::ChemBrush,
                        ViewportToolTab::DestructTool,
                    ] {
                        ui.selectable_value(&mut selected_mode, tab, tab.label());
                    }
                });
            if selected_mode != cur_tab {
                let was_painting = cur_tab == ViewportToolTab::SplatPaint;
                *self.viewport_tool_tab = selected_mode;
                if was_painting
                    && selected_mode != ViewportToolTab::SplatPaint
                    && self.splat_paint.is_dragging()
                {
                    self.splat_paint.end_stroke();
                    self.out.cancel_paint_preview = true;
                }
                match selected_mode {
                    ViewportToolTab::SelectGizmo | ViewportToolTab::SplatPaint => {
                        self.terrain_brush.mode = TerrainBrushMode::Off;
                        self.terrain_brush.end_stroke();
                        self.chem_brush.active = false;
                        self.chem_brush.end_stroke();
                        self.destruct_tool.mode = DestructToolMode::Off;
                    }
                    ViewportToolTab::TerrainSculpt => {
                        self.chem_brush.active = false;
                        self.chem_brush.end_stroke();
                        self.destruct_tool.mode = DestructToolMode::Off;
                    }
                    ViewportToolTab::ChemBrush => {
                        self.terrain_brush.mode = TerrainBrushMode::Off;
                        self.terrain_brush.end_stroke();
                        self.destruct_tool.mode = DestructToolMode::Off;
                    }
                    ViewportToolTab::DestructTool => {
                        self.terrain_brush.mode = TerrainBrushMode::Off;
                        self.terrain_brush.end_stroke();
                        self.chem_brush.active = false;
                        self.chem_brush.end_stroke();
                    }
                }
            }

            let space_label = match self.gizmos.space {
                GizmoSpace::World => t("shell.world") /* World */,
                GizmoSpace::Local => t("shell.local") /* Local */,
            };
            if ui
                .button(space_label)
                .on_hover_text(t("shell.toggle_transform_gizmo_space_world") /* Toggle Transform Gizmo Space: World / Local (X) */)
                .clicked()
            {
                self.gizmos.space = self.gizmos.space.toggle();
            }
            if ui
                .selectable_label(self.gizmos.snap.enabled, t("shell.snap") /* 🧲 Snap */)
                .on_hover_text(tf("shell.toggle_grid_grid_step_m", &[("grid_step", &format!("{:.2}", self.gizmos.snap.grid_step)), ("angle_step_deg", &format!("{:.0}", self.gizmos.snap.angle_step_deg)), ("scale_step", &format!("{:.2}", self.gizmos.snap.scale_step))]) /* Toggle Grid ({grid_step}m) / Angle ({angle_step_deg}°) / Scale ({scale_step}) Snap (or hold Ctrl while dragging) */)
                .clicked()
            {
                self.gizmos.snap.enabled = !self.gizmos.snap.enabled;
            }

            ui.separator();

            let vis_label = match self.gizmos.visibility {
                GizmoVisibility::Off => t("shell.gizmos_off") /* Gizmos: Off */,
                GizmoVisibility::Selected => t("shell.gizmos_selected") /* Gizmos: Selected */,
                GizmoVisibility::All => t("shell.gizmos_all") /* Gizmos: All */,
            };
            if ui
                .button(vis_label)
                .on_hover_text(t("shell.cycle_3d_viewport_component_gizmos") /* Cycle 3D Viewport Component Gizmos (Off / Selected / All) */)
                .clicked()
            {
                *self.saved_gizmo_visibility = None;
                self.gizmos.visibility = self.gizmos.visibility.next();
            }

            let game_view_on = self.saved_gizmo_visibility.is_some();
            if icons::icon_label_button(
                ui,
                if game_view_on {
                    IconKind::EyeOff
                } else {
                    IconKind::Eye
                },
                if game_view_on {
                    theme::ACCENT_BLUE
                } else {
                    theme::TEXT_SECONDARY
                },
                t("shell.game_view") /* Game View */,
                game_view_on,
            )
            .on_hover_text(t("shell.toggle_game_view_hide_show") /* Toggle Game View — Hide/Show all Viewport Gizmos (G) */)
            .clicked()
            {
                if let Some(prev) = self.saved_gizmo_visibility.take() {
                    self.gizmos.visibility = prev;
                } else {
                    *self.saved_gizmo_visibility = Some(self.gizmos.visibility);
                    self.gizmos.visibility = GizmoVisibility::Off;
                }
            }

            ui.separator();

            if draw_viewport_view_mode_menu(ui, &self.host.state.settings, &mut self.out.commands) {
                self.out.focus_tab = Some(EditorTab::RenderDebugger);
            }
        });
        // Show contextual Viewport Tool Bar (Splat Paint / Terrain Brush / Chem Brush / Destruct Tool)
        let selected_terrain_info: Option<(EntityId, Vec<engine_terrain::BiomeLayer>)> =
            if !self.host.mode.is_playing() {
                (*self.selected_entity).and_then(|sid| {
                    if !self.host.state.world.is_effective_active(sid) {
                        return None;
                    }
                    let e = self.host.state.world.hecs_entity(sid)?;
                    let tc = self.host.state.world.ecs.get::<&TerrainComp>(e).ok()?;
                    Some((sid, tc.biomes.clone()))
                })
            } else {
                None
            };
        let is_playing = self.host.mode.is_playing();
        match *self.viewport_tool_tab {
            ViewportToolTab::SelectGizmo => {
                // Keep quick Terrain Brush bar whenever a TerrainComp is selected in Edit mode
                if let Some((_, ref biomes)) = selected_terrain_info {
                    ui.separator();
                    draw_terrain_brush_toolbar(ui, self.terrain_brush, biomes);
                    if self.terrain_brush.is_active() {
                        *self.viewport_tool_tab = ViewportToolTab::TerrainSculpt;
                    }
                } else {
                    self.terrain_brush.end_stroke();
                }
            }
            ViewportToolTab::SplatPaint => {
                self.terrain_brush.end_stroke();
                self.chem_brush.end_stroke();
                ui.separator();
                if draw_splat_paint_toolbar(
                    ui,
                    self.splat_paint,
                    is_playing,
                    *self.selected_entity,
                    &mut self.out.commands,
                ) {
                    self.out.cancel_paint_preview = true;
                }
            }
            ViewportToolTab::TerrainSculpt => {
                ui.separator();
                if let Some((_, ref biomes)) = selected_terrain_info {
                    draw_terrain_brush_toolbar(ui, self.terrain_brush, biomes);
                } else {
                    self.terrain_brush.end_stroke();
                    ui.horizontal(|ui| {
                        ui.strong(t("shell.terrain_brush") /* 🏔 Terrain Brush: */);
                        if is_playing {
                            ui.weak(t("shell.terrain_sculpting_available_edit_mode") /* Terrain sculpting is available in Edit mode. */);
                        } else {
                            ui.weak(t("shell.select_active_terrain_entity_hierarchy") /* Select an active Terrain entity in Hierarchy to sculpt. */);
                        }
                    });
                }
            }
            ViewportToolTab::ChemBrush => {
                self.terrain_brush.end_stroke();
                ui.separator();
                let has_chem = find_active_chemistry_entity(self.host.active_world()).is_some();
                let chem_tb = draw_chem_brush_toolbar(
                    ui,
                    self.chem_brush,
                    is_playing,
                    has_chem,
                    &mut self.out.commands,
                );
                if let Some(p) = chem_tb.export_heatmap {
                    self.out.export_chem_heatmap = Some(p);
                }
            }
            ViewportToolTab::DestructTool => {
                self.terrain_brush.end_stroke();
                self.chem_brush.end_stroke();
                ui.separator();
                let has_vox = has_active_destructible_entity(self.host.active_world());
                draw_destruct_tool_toolbar(ui, self.destruct_tool, is_playing, has_vox);
            }
        }
        ui.separator();

        let avail = ui.available_size();
        let ppp = ui.ctx().pixels_per_point();
        let phys_w = (avail.x * ppp).round().max(64.0) as u32;
        let phys_h = (avail.y * ppp).round().max(64.0) as u32;
        self.out.desired_viewport_size = Some((phys_w, phys_h));

        let img = egui::Image::new((self.viewport.texture_id, avail))
            .sense(egui::Sense::click_and_drag());
        let resp = ui.add(img);
        self.out.viewport_hovered = resp.hovered();

        if self.scene_closed {
            let rect = resp.rect;
            ui.painter()
                .rect_filled(rect, egui::CornerRadius::ZERO, egui::Color32::from_rgba_unmultiplied(18, 21, 28, 215));
            let card_size = egui::vec2(380.0_f32.min(rect.width() - 24.0).max(220.0), 156.0);
            let card_rect = egui::Rect::from_center_size(rect.center(), card_size);
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(card_rect), |ui| {
                egui::Frame::new()
                    .fill(theme::BG_PANEL)
                    .stroke(egui::Stroke::new(1.0, theme::BORDER_SUBTLE))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(16))
                    .show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.label(
                                egui::RichText::new(t("scene_list.no_scene_open") /* No Scene Open */)
                                    .strong()
                                    .size(16.0)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                egui::RichText::new(
                                    t("shell.no_scene_open_hint") /* Create a new scene, open an existing scene, or drag a SketchUp (.skp) whitebox here. */,
                                )
                                .size(11.5)
                                .color(theme::TEXT_SECONDARY),
                            );
                            ui.add_space(12.0);
                            ui.horizontal(|ui| {
                                if ui
                                    .button(t("scene_list.new_scene") /* + New Scene */)
                                    .clicked()
                                {
                                    self.scene_list.open_new_scene_dialog();
                                }
                                if ui
                                    .button(t("shell.open_scene_btn") /* Open Scene... */)
                                    .clicked()
                                {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .add_filter(
                                            "SplaX Scene / Whitebox",
                                            &["ron", "json", "skp"],
                                        )
                                        .pick_file()
                                    {
                                        self.out.open_file = Some(p);
                                    }
                                }
                                if ui
                                    .button(t("shell.open_scene_list_btn") /* Open Scene List */)
                                    .clicked()
                                {
                                    self.out.focus_tab = Some(EditorTab::SceneList);
                                }
                            });
                        });
                    });
            });
        }

        // 3D Viewport Component Gizmo overlays + interactive XYZ Translate handles (Edit mode only)
        let splat_paint_active =
            *self.viewport_tool_tab == ViewportToolTab::SplatPaint && !is_playing;
        let terrain_brush_active = selected_terrain_info.is_some()
            && self.terrain_brush.is_active()
            && matches!(
                *self.viewport_tool_tab,
                ViewportToolTab::SelectGizmo | ViewportToolTab::TerrainSculpt
            );
        let chem_brush_active =
            *self.viewport_tool_tab == ViewportToolTab::ChemBrush && self.chem_brush.is_active();
        let destruct_tool_active = *self.viewport_tool_tab == ViewportToolTab::DestructTool
            && self.destruct_tool.is_active();
        let allow_translate_drag = !is_playing
            && !self.level_tools.is_modal_active()
            && !splat_paint_active
            && !terrain_brush_active
            && !chem_brush_active
            && !destruct_tool_active;
        let previewing_game_cam = !is_playing && self.host.preview_game_camera && active_cam_id.is_some();
        let eff_cam = self.host.scene_camera();
        let empty_preview = HashMap::new();
        let preview_bones = if is_playing {
            &empty_preview
        } else {
            &self.host.edit_anim_preview_bones
        };
        let gizmo_res = self.gizmos.draw_and_interact(
            ui,
            resp.rect,
            &eff_cam,
            self.host.renderer.virtual_size(),
            self.host.active_world(),
            *self.selected_entity,
            allow_translate_drag,
            if previewing_game_cam { active_cam_id } else { None },
            preview_bones,
            &mut self.out.commands,
        );
        // Studio-only 3D Debug Draw overlay (2B: never drawn on splax-player or offline render PNGs)
        self.gizmos.draw_debug_draw_queue(
            ui,
            resp.rect,
            &eff_cam,
            self.host.renderer.virtual_size(),
            &self.host.debug_draw,
        );
        // 3D Elemental Badges, Wind Direction Arrows & Test Sprayer HUD
        if !self.scene_closed {
            draw_element_viewport_overlay(
                ui,
                resp.rect,
                &eff_cam,
                self.host.renderer.virtual_size(),
                self.host.active_world(),
                *self.selected_entity,
                self.element_debug,
                is_playing,
            );
        }
        // Unity Cinemachine + A Short Hike 3D Trajectory Cage in Scene viewport
        // (visible when Cam Debug is enabled OR when a VirtualCameraComp entity is selected)
        let selected_is_vcam = (*self.selected_entity).is_some_and(|sid| {
            self.host
                .active_world()
                .hecs_entity(sid)
                .is_some_and(|e| {
                    self.host
                        .active_world()
                        .ecs
                        .get::<&engine_cinematics::VirtualCameraComp>(e)
                        .is_ok()
                })
        });
        if self.runtime_ui.show_camera_debug || selected_is_vcam {
            if let Some(tele) = self.host.active_camera_telemetry() {
                self.gizmos.draw_cinemachine_scene_trajectory(
                    ui,
                    resp.rect,
                    &eff_cam,
                    self.host.renderer.virtual_size(),
                    &tele,
                    &self.host.camera_brain.recent_eye_trail,
                );
            }
        }

        let mut open_render_debugger = false;
        let debug_overlay_consumed = draw_viewport_debug_overlays(
            ui,
            resp.rect,
            &self.host.state.settings,
            &mut self.out.commands,
            &mut open_render_debugger,
        );
        if open_render_debugger {
            self.out.focus_tab = Some(EditorTab::RenderDebugger);
        }

        let level_tools_res = if !self.scene_closed && !previewing_game_cam {
            draw_and_interact_level_tools(
                ui,
                resp.rect,
                &resp,
                &eff_cam,
                self.host.renderer.virtual_size(),
                self.host,
                *self.selected_entity,
                self.gizmos,
                self.level_tools,
                &mut self.out.commands,
            )
        } else {
            Default::default()
        };
        if let Some(msg) = level_tools_res.status_message {
            self.out.status_message_override = Some(msg);
        }
        if let Some(request) = level_tools_res.spawn_prefab_at {
            self.out.spawn_prefab_at = Some(request);
        }
        if level_tools_res.request_duplicate {
            if let Some(sel_id) = *self.selected_entity {
                if !self.host.state.world.children_of(sel_id).is_empty() {
                    self.out.outliner_actions.duplicate_entities = Some(vec![sel_id]);
                } else if let Some(mut dup) = self.host.state.world.export_blueprint(sel_id) {
                    dup.id = None;
                    dup.name = format!("{}_Copy", dup.name);
                    dup.transform.pos[0] += 0.35;
                    if let Some(mut m) = dup.get_comp::<PixelMaterialComp>("material") {
                        m.outline_group_id =
                            (self.host.state.world.entity_count() as u16 + 15).min(60000);
                        dup.set_comp("material", &m);
                    }
                    self.out
                        .commands
                        .push((EngineCommand::SpawnEntity { blueprint: dup }, None));
                }
            }
        }

        let splat_paint_res = if splat_paint_active {
            interact_and_draw_splat_paint(
                ui,
                resp.rect,
                &resp,
                &eff_cam,
                self.host.renderer.virtual_size(),
                self.host,
                is_playing,
                self.splat_paint,
                &mut self.out.commands,
                &mut self.out.live_paint_preview_dabs,
            )
        } else {
            if self.splat_paint.is_dragging() {
                self.splat_paint.end_stroke();
                self.out.cancel_paint_preview = true;
            }
            SplatPaintInteractionOut::default()
        };
        if splat_paint_res.cancelled_preview {
            self.out.cancel_paint_preview = true;
        }
        if let Some(msg) = splat_paint_res.sampled_status {
            self.out.status_message_override = Some(msg);
        }

        let brush_consumed = if terrain_brush_active {
            if let Some((tid, _)) = selected_terrain_info {
                interact_and_draw_terrain_brush(
                    ui,
                    resp.rect,
                    &resp,
                    &eff_cam,
                    self.host.renderer.virtual_size(),
                    &self.host.state.world,
                    tid,
                    self.terrain_brush,
                    &mut self.out.commands,
                )
            } else {
                false
            }
        } else {
            false
        };
        let chem_consumed = if chem_brush_active {
            interact_and_draw_chem_brush(
                ui,
                resp.rect,
                &resp,
                &eff_cam,
                self.host.renderer.virtual_size(),
                self.host.active_world(),
                is_playing,
                self.chem_brush,
                &mut self.out.commands,
            )
        } else {
            self.chem_brush.end_stroke();
            false
        };
        let destruct_res = if destruct_tool_active {
            interact_and_draw_destruct_tool(
                ui,
                resp.rect,
                &resp,
                &eff_cam,
                self.host.renderer.virtual_size(),
                self.host.active_world(),
                is_playing,
                self.destruct_tool,
                &mut self.out.commands,
            )
        } else {
            DestructInteractionOut::default()
        };

        // Unity-style Free-Fly Preview (`Shift + WASD/QE`, `Shift + Scroll` speed, `Shift + RMB` / `RMB + WASD` FPS look)
        let fly_res = interact_and_draw_fly_camera(
            ui,
            resp.rect,
            &resp,
            &mut self.host.state.camera,
            self.fly_cam,
            !is_playing && !previewing_game_cam && !self.scene_closed,
        );

        // Interactive Play-mode Viewport Element Test Sprayer (left-click shoots elemental splat droplets!)
        let mut elem_spray_consumed = false;
        if self.element_debug.spray_mode_enabled {
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.element_debug.spray_mode_enabled = false;
            } else if resp.hovered() && ui.input(|i| i.pointer.primary_clicked()) {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if is_playing {
                        if let Some((orig, dir)) = viewport_screen_ray(
                            &eff_cam,
                            resp.rect,
                            pos,
                            self.host.renderer.virtual_size(),
                        ) {
                            self.out.element_actions.spray_ray =
                                Some((self.element_debug.active_test_element, orig, dir));
                            elem_spray_consumed = true;
                        }
                    } else {
                        self.out.element_actions.start_play = true;
                        elem_spray_consumed = true;
                    }
                }
            }
        }

        // Drag consumption suppresses LMB orbit only for active drag-sculpt/paint tools & gizmos.
        // DestructTool & Decal/Eyedropper act on click only so LMB drag continues orbiting smoothly!
        let drag_consumed = debug_overlay_consumed
            || elem_spray_consumed
            || level_tools_res.consumed_pointer
            || gizmo_res.consumed_pointer
            || splat_paint_res.consumed_drag
            || (splat_paint_active && self.splat_paint.sub_tool == SplatPaintSubTool::Brush)
            || brush_consumed
            || terrain_brush_active
            || chem_consumed
            || chem_brush_active;
        let click_consumed = drag_consumed
            || fly_res.active_fly
            || level_tools_res.consumed_click
            || self.level_tools.is_modal_active()
            || splat_paint_res.consumed_click
            || splat_paint_active
            || destruct_res.consumed_click;

        if !previewing_game_cam
            && !drag_consumed
            && resp.dragged_by(egui::PointerButton::Primary)
        {
            let d = resp.drag_delta();
            self.host.state.camera.orbit(d.x, d.y);
        } else if !previewing_game_cam
            && ((!fly_res.consumed_rmb_look && resp.dragged_by(egui::PointerButton::Secondary))
                || resp.dragged_by(egui::PointerButton::Middle))
        {
            let d = resp.drag_delta();
            self.host.state.camera.pan(d.x, d.y, avail.y.max(1.0));
        }

        if !previewing_game_cam && !fly_res.consumed_scroll && resp.hovered() {
            let scroll = ui.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.host.state.camera.zoom(scroll * 0.03);
            }
        }

        if !click_consumed && resp.clicked_by(egui::PointerButton::Primary) {
            if let Some(pos) = resp.interact_pointer_pos() {
                let rel = pos - resp.rect.min;
                let u = (rel.x / avail.x.max(1.0)).clamp(0.0, 1.0);
                let v = (rel.y / avail.y.max(1.0)).clamp(0.0, 1.0);
                if self.host.mode.is_playing() && self.play_tool != PlayTool::OrbitPick {
                    let aspect = avail.x.max(1.0) / avail.y.max(1.0);
                    let (ro, rd) = eff_cam.screen_uv_ray(u, v, aspect);
                    // Intersect horizontal plane y = 0.65 (fallback to 4.5 units forward)
                    let t = if rd.y.abs() > 1e-4 {
                        let th = (0.65 - ro.y) / rd.y;
                        if th > 0.2 && th < 30.0 { th } else { 4.5 }
                    } else {
                        4.5
                    };
                    let hit = ro + rd * t;
                    match self.play_tool {
                        PlayTool::RadialBlast => {
                            self.out.commands.push((
                                EngineCommand::ApplyImpulse {
                                    pos: [hit.x, hit.y.max(0.3), hit.z],
                                    impulse: [0.0, 6.5, 0.0],
                                    radius: 1.8,
                                },
                                None,
                            ));
                        }
                        PlayTool::ThrowElastic | PlayTool::ThrowRigid => {
                            let is_rigid = self.play_tool == PlayTool::ThrowRigid;
                            let id_hint = self.host.state.world.entity_count() as u16 + 20;
                            let spawn_p = [hit.x, (hit.y + 1.4).max(1.2), hit.z];
                            let vel = [rd.x * 3.5, -1.5, rd.z * 3.5];
                            self.out.commands.push((
                                EngineCommand::SpawnEntity {
                                    blueprint: EntityBlueprint { name: format!(
                                            "{}_{id_hint}",
                                            if is_rigid { "ThrownCrate" } else { "ThrownJelly" }
                                        ),
tags: vec!["mpm".into(), "spawned".into()],
transform: Transform {
                                            pos: spawn_p,
                                            ..Default::default()
                                        },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                                            shape: if is_rigid {
                                                SdfShape::RoundBox {
                                                    half_extents: [0.32, 0.32, 0.32],
                                                    radius: 0.04,
                                                }
                                            } else {
                                                SdfShape::Sphere { radius: 0.34 }
                                            },
                                            op: CsgOp::Union,
                                            modifiers: Vec::new(),
                                            res_override: None,
                                            splat_scale: 0.90,
                                            anisotropy: 0.25,
                                            jitter: 0.2,
                                        })).with_comp("material", &(PixelMaterialComp {
                                            color: if is_rigid {
                                                [184, 111, 80]
                                            } else {
                                                [246, 117, 155]
                                            },
                                            ramp_id: if is_rigid { 4 } else { 5 },
                                            footprint: if is_rigid {
                                                FootprintShape::Square
                                            } else {
                                                FootprintShape::HardDisc
                                            },
                                            opacity: 0.98,
                                            color_noise: 0.08,
                                            outline_group_id: id_hint,
                                            ..Default::default()
                                        })).with_comp("mpm_body", &(MpmBodyComp {
                                            material: if is_rigid {
                                                MpmMaterialKind::DynamicRigid
                                            } else {
                                                MpmMaterialKind::Elastic
                                            },
                                            initial_velocity: vel,
                                            ..Default::default()
                                        })),
                                },
                                None,
                            ));
                        }
                        PlayTool::OrbitPick => {}
                    }
                } else {
                    let (vw, vh) = self.host.renderer.virtual_size();
                    let vx = (u * vw as f32).clamp(0.0, (vw - 1) as f32) as u32;
                    let vy = (v * vh as f32).clamp(0.0, (vh - 1) as f32) as u32;
                    self.out.pick_virtual_px = Some((vx, vy));
                }
            }
        }

        // ── Drag-and-Drop from Content Browser / Drawer into 3D Viewport ──
        if !self.host.mode.is_playing() {
            if let Some(drag_uri) = self.content_browser.dragged_asset_uri.clone() {
                let kind = crate::content_browser::classify_asset_path(&drag_uri);
                let droppable = matches!(
                    kind,
                    crate::content_browser::AssetKind::Prefab
                        | crate::content_browser::AssetKind::Mesh3D
                        | crate::content_browser::AssetKind::Scene
                );
                let rect = resp.rect;
                if droppable && ui.rect_contains_pointer(rect) {
                    ui.painter().rect_stroke(
                        rect.shrink(3.0),
                        egui::CornerRadius::same(4),
                        egui::Stroke::new(2.0, kind.color()),
                        egui::StrokeKind::Inside,
                    );
                    let drag_low = drag_uri.to_ascii_lowercase();
                    let is_whitebox_drag = kind == crate::content_browser::AssetKind::Mesh3D
                        && (drag_low.ends_with(".skp")
                            || drag_low.contains("assets/whiteboxes/"));
                    let drop_hint = match kind {
                        crate::content_browser::AssetKind::Prefab => tf("shell.drop_spawn_prefab_drag_uri", &[("drag_uri", &drag_uri)]) /* Drop to Spawn Prefab: {drag_uri} */,
                        crate::content_browser::AssetKind::Mesh3D if is_whitebox_drag => tf("shell.drop_spawn_whitebox_drag_uri", &[("drag_uri", &drag_uri)]) /* Drop to Place Whitebox Reference: {drag_uri} */,
                        crate::content_browser::AssetKind::Mesh3D => tf("shell.drop_import_3d_asset_drag", &[("drag_uri", &drag_uri)]) /* Drop to Import 3D Asset: {drag_uri} */,
                        crate::content_browser::AssetKind::Scene => tf("shell.drop_open_scene_drag_uri", &[("drag_uri", &drag_uri)]) /* Drop to Open Scene: {drag_uri} */,
                        _ => String::new(),
                    };
                    if !drop_hint.is_empty() {
                        ui.painter().text(
                            egui::pos2(rect.center().x, rect.top() + 22.0),
                            egui::Align2::CENTER_CENTER,
                            drop_hint,
                            egui::FontId::proportional(12.0),
                            theme::TEXT_PRIMARY,
                        );
                    }
                    if ui.input(|i| i.pointer.any_released()) {
                        match kind {
                            crate::content_browser::AssetKind::Prefab => {
                                if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                                    if let Some(hit) = screen_ray_hit_surface(
                                        self.host,
                                        &eff_cam,
                                        rect,
                                        pos,
                                        None,
                                        0.0,
                                    ) {
                                        let transform = placement_at_hit(
                                            hit, self.level_tools, self.gizmos, false, Transform::default(), 0.0,
                                        );
                                        self.out.spawn_prefab_at = Some((drag_uri, transform));
                                    }
                                }
                            }
                            crate::content_browser::AssetKind::Mesh3D => {
                                if let Some(root) = self.host.project.vfs.project_root() {
                                    let rel = drag_uri.strip_prefix("res://").unwrap_or(&drag_uri);
                                    let abs = root.join(rel);
                                    if is_whitebox_drag {
                                        let drop_pos = if drag_low.ends_with(".skp") {
                                            [0.0, 0.0, 0.0]
                                        } else {
                                            let mut pos_out = [0.0f32, 0.0, 0.0];
                                            if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                                                if let Some(hit) = screen_ray_hit_surface(
                                                    self.host,
                                                    &eff_cam,
                                                    rect,
                                                    pos,
                                                    None,
                                                    0.0,
                                                ) {
                                                    pos_out = [
                                                        hit.pos.x,
                                                        hit.pos.y + self.level_tools.surface_offset,
                                                        hit.pos.z,
                                                    ];
                                                }
                                            }
                                            pos_out
                                        };
                                        self.out.quick_place_whitebox = Some((abs, drop_pos, true));
                                    } else {
                                        self.out.import_3d_asset = Some(abs);
                                    }
                                }
                            }
                            crate::content_browser::AssetKind::Scene => {
                                self.project_ui.pending_load_scene_uri = Some(drag_uri);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    fn ui_hierarchy(&mut self, ui: &mut egui::Ui) {
        let dragged = self.content_browser.dragged_asset_uri.as_deref();
        let actions = draw_world_outliner(
            ui,
            self.host,
            self.selected_entity,
            self.collapsed_nodes,
            self.outliner_ui,
            self.open_scenes,
            self.scene_list,
            &mut self.out.scene_list_actions,
            dragged,
            &mut self.out.commands,
        );
        if let Some(eid) = actions.focus_entity {
            self.out.outliner_actions.focus_entity = Some(eid);
        } else if actions.focus_selected {
            self.out.commands.push((EngineCommand::FrameCamera, None));
        }
        if let Some((eid, uri)) = actions.attach_script_uri {
            let scripts_dir = self.host.project.manifest.paths.scripts.clone();
            self.out.commands.push((
                EngineCommand::PatchEntity {
                    id: eid,
                    patch: make_attach_script_patch(&uri, &scripts_dir),
                },
                None,
            ));
        }
        if let Some(csg) = actions.create_csg_group {
            self.out.create_csg_group = Some(csg);
        }
        if let Some(eid) = actions.freeze_to_spxg2 {
            self.out.freeze_to_spxg2 = Some(eid);
        }
        if actions.create_empty_parent.is_some() {
            self.out.outliner_actions.create_empty_parent = actions.create_empty_parent;
        }
        if actions.create_empty.is_some() {
            self.out.outliner_actions.create_empty = actions.create_empty;
        }
        if actions.spawn_actor_blueprint.is_some() {
            self.out.outliner_actions.spawn_actor_blueprint = actions.spawn_actor_blueprint;
        }
        if actions.reparent_entities.is_some() {
            self.out.outliner_actions.reparent_entities = actions.reparent_entities;
        }
        if actions.duplicate_entities.is_some() {
            self.out.outliner_actions.duplicate_entities = actions.duplicate_entities;
        }
        if actions.paste_clipboard.is_some() {
            self.out.outliner_actions.paste_clipboard = actions.paste_clipboard;
        }
        if actions.delete_entities.is_some() {
            self.out.outliner_actions.delete_entities = actions.delete_entities;
        }
        if actions.unpack_parent.is_some() {
            self.out.outliner_actions.unpack_parent = actions.unpack_parent;
        }
        if actions.reset_transforms.is_some() {
            self.out.outliner_actions.reset_transforms = actions.reset_transforms;
        }
        if actions.set_active.is_some() {
            self.out.outliner_actions.set_active = actions.set_active;
        }
        if actions.status_message.is_some() {
            self.out.outliner_actions.status_message = actions.status_message;
        }
        if let Some(eid) = actions.save_prefab_entity {
            if let Some(e) = self.host.state.world.hecs_entity(eid) {
                let ent_name = self
                    .host
                    .state
                    .world
                    .ecs
                    .get::<&engine_ecs::components::Name>(e)
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|_| format!("Entity_{}", eid.0));
                let default_name = format!("{}.prefab.ron", ent_name.to_ascii_lowercase().replace(' ', "_"));
                if let Some(root) = self.host.project.vfs.project_root() {
                    let out_dir = root.join(&self.host.project.manifest.paths.prefabs);
                    self.out.save_prefab = Some((eid, out_dir.join(default_name)));
                } else if let Some(p) = rfd::FileDialog::new()
                    .set_file_name(&default_name)
                    .add_filter(t("shell.splax_prefab") /* SplaX Prefab */, &["ron"])
                    .save_file()
                {
                    self.out.save_prefab = Some((eid, p));
                }
            }
        }
    }

    fn ui_scene_list(&mut self, ui: &mut egui::Ui) {
        draw_scene_list_panel(
            ui,
            self.host,
            self.scene_list,
            self.open_scenes,
            &mut self.out.scene_list_actions,
        );
    }

    fn ui_place_actors(&mut self, ui: &mut egui::Ui) {
        let actions = draw_place_actors_panel(
            ui,
            self.host,
            self.asset_preview,
            self.outliner_ui,
            self.level_tools.active_place_template_id.as_deref(),
        );
        if let Some(uri) = actions.smart_spawn_prefab {
            let hit = focus_surface(self.host);
            let transform = placement_at_hit(
                hit, self.level_tools, self.gizmos, false, Transform::default(), 0.0,
            );
            self.out.spawn_prefab_at = Some((uri, transform));
        }
        if let Some(uri) = actions.select_stamp_prefab {
            let name = crate::prefab_library::prefab_name(&uri);
            self.out.status_message_override = Some(tf(
                "level_tools.status_brush_selected",
                &[("name", &name)],
            ) /* Ray Stamp Brush set to '{name}' — click in Viewport to place (RMB / Esc to exit) */);
            self.level_tools.set_stamp_template(uri);
        }
        if let Some((path, auto_frame)) = actions.quick_place_whitebox {
            self.out.quick_place_whitebox = Some((path, [0.0, 0.0, 0.0], auto_frame));
        }
        if let Some(path) = actions.open_whitebox_import_dialog {
            self.out.import_whitebox_asset = Some(path);
        }
        if let Some(uri) = actions.start_drag_asset_uri {
            self.content_browser.dragged_asset_uri = Some(uri);
        }
        if actions.toggle_all_whiteboxes_visibility {
            self.out.toggle_all_whiteboxes_visibility = true;
        }
        if let Some(tmpl_id) = actions.smart_spawn_template {
            if let Some(tmpl) = find_actor_template(tmpl_id) {
                let msg = spawn_actor_template_smart(
                    self.host,
                    tmpl,
                    *self.selected_entity,
                    self.level_tools,
                    self.gizmos,
                    &mut self.out.commands,
                );
                self.out.status_message_override = Some(msg);
            }
        }
        if let Some(tmpl_id) = actions.start_drag_template {
            self.level_tools.dragging_actor_template_id = Some(tmpl_id);
        }
        if let Some(tmpl_id) = actions.select_stamp_template {
            self.level_tools.set_stamp_template(tmpl_id);
            if let Some(tmpl) = find_actor_template(tmpl_id) {
                let name = tmpl.display_label();
                self.out.status_message_override = Some(tf(
                    "level_tools.status_brush_selected",
                    &[("name", &name)],
                ) /* Ray Stamp Brush set to '{name}' — click in Viewport to place (RMB / Esc to exit) */);
            }
        }
    }

    fn ui_content_browser(&mut self, ui: &mut egui::Ui) {
        let actions = draw_content_browser(
            ui,
            self.host,
            *self.selected_entity,
            self.content_browser,
            self.asset_preview,
            self.related_for_content_selected,
            false,
        );
        if let Some(uri) = actions.load_scene_uri {
            self.project_ui.pending_load_scene_uri = Some(uri);
        }
        if let Some(uri) = actions.spawn_prefab_uri {
            self.project_ui.pending_instantiate_prefab_uri = Some(uri);
        }
        if let Some(path) = actions.import_3d_path {
            self.out.import_3d_asset = Some(path);
        }
        if let Some(uri) = actions.check_script_uri {
            self.project_ui.pending_check_script_uri = Some(uri);
        }
        if let Some(pair) = actions.save_selected_as_prefab {
            self.out.save_prefab = Some(pair);
        }
        if let Some(rel) = actions.open_in_viewer {
            self.out.open_in_viewer = Some(rel);
        }
        self.out.preview_actions.merge(actions.preview_actions);
        if actions.refresh_project_assets {
            self.out.refresh_project_assets = true;
        }
        if let Some(msg) = actions.status_message {
            self.out.status_message_override = Some(msg);
        }
    }

    fn ui_asset_viewer(&mut self, ui: &mut egui::Ui) {
        if self.viewer_tabs.is_empty() {
            ui.vertical_centered(|ui| {
                ui.add_space(48.0);
                icons::draw_inline_icon(ui, 32.0, IconKind::Preview, theme::TEXT_MUTED);
                ui.add_space(8.0);
                ui.label(
                    egui::RichText::new(t("shell.no_asset_open_asset_viewer") /* No asset open in Asset Viewer */)
                        .strong()
                        .color(theme::TEXT_SECONDARY),
                );
                ui.weak(t("shell.double_click_any_asset_content") /* Double-click any asset in Content Browser or Content Drawer (Ctrl+Space) to inspect it here. */);
            });
            return;
        }

        // Sub-tab bar for multiple open assets
        let mut close_idx: Option<usize> = None;
        egui::ScrollArea::horizontal()
            .id_salt("asset_viewer_tab_strip")
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for (idx, rel) in self.viewer_tabs.iter().enumerate() {
                        let active = idx == *self.active_viewer_tab;
                        let kind = crate::content_browser::classify_asset_path(rel);
                        let name = rel.rsplit('/').next().unwrap_or(rel);
                        egui::Frame::new()
                            .fill(if active { theme::BG_CARD } else { theme::BG_WINDOW })
                            .stroke(egui::Stroke::new(
                                1.0,
                                if active { theme::ACCENT_BLUE } else { theme::BORDER_SUBTLE },
                            ))
                            .corner_radius(egui::CornerRadius::same(3))
                            .inner_margin(egui::Margin::symmetric(6, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    icons::draw_inline_icon(ui, 12.0, kind.icon(), kind.color());
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                egui::RichText::new(name)
                                                    .size(11.5)
                                                    .color(if active {
                                                        egui::Color32::WHITE
                                                    } else {
                                                        theme::TEXT_SECONDARY
                                                    }),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text(format!("res://{rel}"))
                                        .clicked()
                                    {
                                        *self.active_viewer_tab = idx;
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                egui::RichText::new("x")
                                                    .size(10.5)
                                                    .color(theme::TEXT_MUTED),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text(t("shell.close_tab") /* Close tab */)
                                        .clicked()
                                    {
                                        close_idx = Some(idx);
                                    }
                                });
                            });
                    }
                });
            });

        if let Some(idx) = close_idx {
            self.viewer_tabs.remove(idx);
            if *self.active_viewer_tab >= self.viewer_tabs.len() {
                *self.active_viewer_tab = self.viewer_tabs.len().saturating_sub(1);
            }
            if self.viewer_tabs.is_empty() {
                return;
            }
        }

        ui.separator();

        let active_rel = self.viewer_tabs[*self.active_viewer_tab].clone();
        let size_bytes = self
            .content_browser
            .snapshot
            .all_files()
            .into_iter()
            .find(|e| e.rel_path == active_rel)
            .map(|e| e.size_bytes)
            .unwrap_or(0);
        let pa = draw_asset_preview(
            ui,
            self.host,
            *self.selected_entity,
            &active_rel,
            size_bytes,
            self.asset_preview,
            self.related_for_active_viewer,
            false,
        );
        self.out.preview_actions.merge(pa);
    }

    fn ui_inspector(&mut self, ui: &mut egui::Ui) {
        let active_primary_cam_id = self.host.active_primary_camera().map(|(_, id)| id);
        let is_playing = self.host.mode.is_playing();
        let editor_cam = self.host.state.camera.clone();
        let mut preview_cam = self.host.preview_game_camera;
        let dragged = self.content_browser.dragged_asset_uri.as_deref();
        draw_entity_inspector(
            ui,
            self.host.active_world(),
            self.selected_entity,
            &editor_cam,
            &mut preview_cam,
            active_primary_cam_id,
            is_playing,
            self.inspector_ui,
            dragged,
            &mut self.out.commands,
        );
        self.host.preview_game_camera = preview_cam;
    }

    fn ui_timeline(&mut self, ui: &mut egui::Ui) {
        let t_out = draw_timeline_panel(
            ui,
            self.host,
            *self.selected_entity,
            self.timeline_ui,
            &mut self.out.commands,
        );
        if let Some(id) = t_out.select_entity {
            *self.selected_entity = Some(id);
        }
        if t_out.clear_edit_anim_preview {
            self.out.clear_edit_anim_preview = true;
        }
    }

    fn ui_console(&mut self, ui: &mut egui::Ui) {
        draw_enhanced_console_panel(
            ui,
            self.host,
            self.debug_panel_ui,
            self.checkpoint_name,
            &mut self.out.commands,
        );
    }
}

const EGUI_KEY_MAP: &[(egui::Key, &str)] = &[
    (egui::Key::Num0, "0"),
    (egui::Key::Num1, "1"),
    (egui::Key::Num2, "2"),
    (egui::Key::Num3, "3"),
    (egui::Key::Num4, "4"),
    (egui::Key::Num5, "5"),
    (egui::Key::Num6, "6"),
    (egui::Key::Num7, "7"),
    (egui::Key::Num8, "8"),
    (egui::Key::Num9, "9"),
    (egui::Key::A, "a"),
    (egui::Key::B, "b"),
    (egui::Key::C, "c"),
    (egui::Key::D, "d"),
    (egui::Key::E, "e"),
    (egui::Key::F, "f"),
    (egui::Key::G, "g"),
    (egui::Key::H, "h"),
    (egui::Key::I, "i"),
    (egui::Key::J, "j"),
    (egui::Key::K, "k"),
    (egui::Key::L, "l"),
    (egui::Key::M, "m"),
    (egui::Key::N, "n"),
    (egui::Key::O, "o"),
    (egui::Key::P, "p"),
    (egui::Key::Q, "q"),
    (egui::Key::R, "r"),
    (egui::Key::S, "s"),
    (egui::Key::T, "t"),
    (egui::Key::U, "u"),
    (egui::Key::V, "v"),
    (egui::Key::W, "w"),
    (egui::Key::X, "x"),
    (egui::Key::Y, "y"),
    (egui::Key::Z, "z"),
    (egui::Key::Space, "space"),
    (egui::Key::Enter, "enter"),
    (egui::Key::Escape, "escape"),
    (egui::Key::Tab, "tab"),
    (egui::Key::ArrowUp, "up"),
    (egui::Key::ArrowDown, "down"),
    (egui::Key::ArrowLeft, "left"),
    (egui::Key::ArrowRight, "right"),
];

fn egui_key_to_name(key: egui::Key) -> Option<&'static str> {
    EGUI_KEY_MAP
        .iter()
        .find(|&&(k, _)| k == key)
        .map(|&(_, name)| name)
}

fn sync_egui_keys_to_input(ctx: &egui::Context, input: &mut engine_core::input::InputState) {
    ctx.input(|i| {
        if !i.focused {
            input.clear_all();
            return;
        }
        // Catch sub-frame fast taps (press + release within a single UI frame)
        for ev in &i.events {
            if let egui::Event::Key {
                key,
                pressed: true,
                repeat: false,
                ..
            } = ev
            {
                if let Some(name) = egui_key_to_name(*key) {
                    input.press_key(name);
                }
            }
        }
        // Reconcile held / released state (leaving `just_pressed` intact until next fixed tick)
        for &(key, name) in EGUI_KEY_MAP {
            if i.key_down(key) {
                input.press_key(name);
            } else if input.is_pressed(name) {
                input.release_key(name);
            }
        }
        if i.modifiers.shift {
            input.press_key("shift");
        } else if input.is_pressed("shift") {
            input.release_key("shift");
        }
        if i.modifiers.ctrl {
            input.press_key("ctrl");
        } else if input.is_pressed("ctrl") {
            input.release_key("ctrl");
        }
        if i.modifiers.alt {
            input.press_key("alt");
        } else if input.is_pressed("alt") {
            input.release_key("alt");
        }
    });
}

#[cfg(test)]
mod tests {
    use crate::outliner::make_attach_script_patch;

    #[test]
    fn outliner_attach_script_patch_normalizes_res_uri() {
        let patch = make_attach_script_patch("res://scripts/behaviors/patrol.luau", "scripts");
        let val = patch
            .components
            .get("script")
            .and_then(|v| v.as_ref())
            .expect("script component patch must be present");
        assert_eq!(val["script_path"], "behaviors/patrol");
        assert_eq!(val["enabled"], true);
    }
}
