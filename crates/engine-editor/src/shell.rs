use crate::asset_preview::{
    ActiveAudition, AssetPreviewActions, AssetPreviewCache, draw_asset_preview,
};
use crate::audio_panel::{AudioMixerUiState, draw_audio_mixer_panel};
use crate::character_3c_panel::{
    Character3CActions, Character3CPanelState, dispatch_character_3c_actions,
    draw_character_3c_panel,
};
use crate::content_browser::{
    ContentBrowserActions, ContentBrowserState, draw_content_browser, save_entity_as_prefab,
};
use crate::debug_panel::{
    DebugPanelUiState, draw_enhanced_console_panel, draw_profiler_debug_panel,
};
use crate::environment_panel::{EnvironmentPanelState, draw_environment_panel};
use crate::gizmos::{GizmoFrameResult, GizmoMode, GizmoSystem, GizmoVisibility};
use crate::gm_console::{
    GmConsoleState, GmDeferredActions, dispatch_gm_actions, draw_gm_console_overlay,
};
use crate::i18n::{t, tf};
use crate::icons::{self, IconKind};
use crate::input_panel::{InputPanelUiState, draw_input_panel};
use crate::graphics_settings_panel::draw_graphics_settings_panel;
use crate::inspector::{InspectorUiState, draw_entity_inspector};
pub use crate::layout::{EditorTab, WorkspacePreset};
use crate::layout::{
    LayoutMenuState, build_preset_dock, delete_named_layout, focus_or_open_tab, layout_file_path,
    load_layout_ron, load_named_layout, named_layouts_dir, save_layout_ron, save_named_layout,
    toggle_tab,
};
use crate::living_world_tools::{
    ChemBrushState, DestructInteractionOut, DestructToolMode, DestructToolState, ViewportToolTab,
    draw_chem_brush_toolbar, draw_destruct_tool_toolbar, find_active_chemistry_entity,
    has_active_destructible_entity, interact_and_draw_chem_brush, interact_and_draw_destruct_tool,
};
use crate::menubar::{
    ActiveSceneMenuInfo, MenuBarActions, draw_command_palette, draw_main_toolbar, draw_menu_bar,
    draw_shortcuts_modal, spawn_background_splax_build,
};
use crate::outliner::{
    OutlinerUiState, draw_world_outliner, make_attach_script_patch,
};
use crate::paint_tool::{
    SplatPaintInteractionOut, SplatPaintSubTool, SplatPaintToolState, draw_splat_paint_toolbar,
    interact_and_draw_splat_paint,
};
use crate::place_actors::{
    PlaceActorsUiState, draw_place_actors_panel, handle_viewport_template_drop,
};
use crate::post_process_panel::{PostProcessPanelState, draw_post_process_panel};
use crate::project_3c_config::Project3CConfigStore;
use crate::project_panel::{
    ProjectUiState, apply_project_actions, draw_project_settings_modal,
};
use crate::render_debug_panel::{
    draw_render_debugger_panel, draw_viewport_debug_overlays, draw_viewport_view_mode_menu,
    handle_view_mode_shortcuts,
};
use crate::scene_list::{
    NewSceneTemplate, PendingSceneTransition, SceneIndexEntry, SceneListActions, SceneListUiState,
    build_new_scene_world, draw_scene_lifecycle_modals, draw_scene_list_panel,
    sanitize_scene_file_stem,
};
use crate::scene_workspace::{
    OpenSceneSummary, SaveOutcome, SceneWorkspaceManager, new_studio_command_bus, path_to_res_uri,
    resolve_res_uri_to_path,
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
use crate::viewport_tools::ViewportToolsPlugin;
use crate::world_settings_panel::draw_world_settings_panel;
use egui_dock::{DockArea, DockState, TabViewer};
use engine_assets::codecs::{
    AssetExportOptions, AssetFormat, AssetImportOptions, GltfExportMode,
};
use engine_chemistry::{EnvironmentFieldComp, render_heatmap_rgba8};
use engine_command::command::{
    CameraPatch, CameraPreset, CommandSource, EngineCommand, SimControl,
};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::FootprintShape;
use engine_ecs::components::{
    EntityId, GlobalTransform, MpmBodyComp, MpmMaterialKind, Transform,
};
use engine_ecs::world::EntityBlueprint;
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
            PlayTool::OrbitPick => t("shell.play_tool.pick") /* Pick */,
            PlayTool::RadialBlast => t("shell.play_tool.blast") /* Blast */,
            PlayTool::ThrowElastic => t("shell.play_tool.throw_jelly") /* Throw Jelly */,
            PlayTool::ThrowRigid => t("shell.play_tool.throw_crate") /* Throw Crate */,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RuntimeAspectPreset {
    Free,
    Aspect16x9,
    Aspect16x10,
    Aspect4x3,
    Aspect9x16,
    Aspect1x1,
}

impl RuntimeAspectPreset {
    pub const ALL: &'static [RuntimeAspectPreset] = &[
        RuntimeAspectPreset::Free,
        RuntimeAspectPreset::Aspect16x9,
        RuntimeAspectPreset::Aspect16x10,
        RuntimeAspectPreset::Aspect4x3,
        RuntimeAspectPreset::Aspect9x16,
        RuntimeAspectPreset::Aspect1x1,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Free => t("shell.runtime.free_aspect") /* Free Aspect */,
            Self::Aspect16x9 => "16:9",
            Self::Aspect16x10 => "16:10",
            Self::Aspect4x3 => "4:3",
            Self::Aspect9x16 => t("shell.runtime.portrait_9x16") /* 9:16 (Portrait) */,
            Self::Aspect1x1 => "1:1",
        }
    }

    pub fn ratio(self) -> Option<f32> {
        match self {
            Self::Free => None,
            Self::Aspect16x9 => Some(16.0 / 9.0),
            Self::Aspect16x10 => Some(16.0 / 10.0),
            Self::Aspect4x3 => Some(4.0 / 3.0),
            Self::Aspect9x16 => Some(9.0 / 16.0),
            Self::Aspect1x1 => Some(1.0),
        }
    }

    /// Compute the centered letterboxed sub-rect inside `outer` for this aspect preset.
    pub fn fit_rect(self, outer: egui::Rect) -> egui::Rect {
        let Some(target) = self.ratio() else {
            return outer;
        };
        let ow = outer.width().max(1.0);
        let oh = outer.height().max(1.0);
        let cur = ow / oh;
        let (w, h) = if cur > target {
            (oh * target, oh)
        } else {
            (ow, ow / target)
        };
        egui::Rect::from_center_size(outer.center(), egui::vec2(w.max(1.0), h.max(1.0)))
    }
}

/// UI state for Studio's dockable `RunTime` (Game) window.
pub struct RuntimeViewState {
    pub aspect_preset: RuntimeAspectPreset,
    pub maximize_on_play: bool,
    pub mute_audio: bool,
    pub show_stats: bool,
    pub focused: bool,
    pub dragging_inside: bool,
    pub auto_focus_on_play: bool,
    pub return_to_scene_on_stop: bool,
    pub(crate) saved_dock_before_maximize: Option<DockState<EditorTab>>,
}

impl Default for RuntimeViewState {
    fn default() -> Self {
        Self {
            aspect_preset: RuntimeAspectPreset::Free,
            maximize_on_play: false,
            mute_audio: false,
            show_stats: false,
            focused: false,
            dragging_inside: false,
            auto_focus_on_play: true,
            return_to_scene_on_stop: false,
            saved_dock_before_maximize: None,
        }
    }
}

#[derive(Default)]
pub struct EditorFrameOutput {
    pub scene_visible: bool,
    pub runtime_visible: bool,
    pub desired_viewport_size: Option<(u32, u32)>,
    pub desired_runtime_size: Option<(u32, u32)>,
    pub pick_virtual_px: Option<(u32, u32)>,
    /// Normalized `[0, 1]` UV pick inside `Scene` (`ViewportId::Primary`), mapped directly to
    /// rendered RT5 extent for FSR2 accuracy and validated against `host.scene_epoch`.
    pub pick_scene_uv: Option<(f32, f32)>,
    pub commands: Vec<(EngineCommand, Option<String>)>,
    pub open_file: Option<PathBuf>,
    pub import_3d_asset: Option<PathBuf>,
    pub confirmed_import: Option<crate::import_dialog::ConfirmedAssetImport>,
    pub export_3d_asset: Option<(PathBuf, Option<EntityId>, Option<AssetFormat>, GltfExportMode)>,
    pub status_message_override: Option<String>,
    pub save_ron: Option<PathBuf>,
    pub save_json: Option<PathBuf>,
    pub quick_save_scene: bool,
    pub save_prefab: Option<(EntityId, PathBuf)>,
    pub spawn_prefab_at: Option<(String, [f32; 3])>,
    pub create_csg_group: Option<(Vec<EntityId>, CsgOp)>,
    pub freeze_to_spxg2: Option<EntityId>,
    pub init_export_presets: bool,
    pub run_build_target: Option<String>,
    pub reload_scripts: bool,
    pub regen_luau_stubs: bool,
    pub export_png_native: Option<PathBuf>,
    pub export_png_upscaled: Option<PathBuf>,
    pub export_chem_heatmap: Option<PathBuf>,
    pub viewport_hovered: bool,
    pub runtime_hovered: bool,
    pub runtime_focused: bool,
    /// Physical pixel rect `[min_x, min_y, max_x, max_y]` of the active 3D Play viewport for host cursor capture.
    pub viewport_rect_px: Option<[f32; 4]>,
    /// True when the Studio host should engage OS cursor lock for Play mode.
    pub want_runtime_cursor_lock: bool,
    pub focus_tab: Option<EditorTab>,
    pub open_in_viewer: Option<String>,
    pub preview_actions: AssetPreviewActions,
    pub clear_edit_anim_preview: bool,
    pub live_paint_preview_dabs: Vec<(EntityId, PaintDab, PaintStrokeStyle)>,
    pub cancel_paint_preview: bool,
    pub suppress_spawn_auto_select: bool,
    pub launch_external_harness: bool,
    pub scene_list_actions: SceneListActions,
    pub gm_actions: GmDeferredActions,
    pub gm_overlay_drawn: bool,
    pub character_3c_actions: Character3CActions,
}

pub struct EditorShell {
    dock_state: DockState<EditorTab>,
    pub runtime_view: RuntimeViewState,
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
    pub place_actors_ui: PlaceActorsUiState,
    pub scene_workspace: SceneWorkspaceManager,
    pub scene_list_ui: SceneListUiState,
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
    pub character_3c: Character3CPanelState,
    pub project_3c_config: Project3CConfigStore,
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
    pub saved_gizmo_visibility: Option<GizmoVisibility>,
    pub import_dialog: crate::import_dialog::ImportDialogState,
    pub gm_console: GmConsoleState,
    was_playing: bool,
    pub viewport_tools: ViewportToolsPlugin,
    /// Studio permission gate: true once the user clicks the Play viewport while a script requests cursor lock.
    pub play_cursor_captured: bool,
}

impl EditorShell {
    pub fn new(ipc_endpoint: impl Into<String>) -> Self {
        Self {
            dock_state: build_preset_dock(WorkspacePreset::DefaultUe5),
            runtime_view: RuntimeViewState::default(),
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
            place_actors_ui: PlaceActorsUiState::default(),
            scene_workspace: SceneWorkspaceManager::new(),
            scene_list_ui: SceneListUiState::default(),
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
            character_3c: Character3CPanelState::default(),
            project_3c_config: Project3CConfigStore::default(),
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
            saved_gizmo_visibility: None,
            import_dialog: crate::import_dialog::ImportDialogState::default(),
            gm_console: GmConsoleState::default(),
            was_playing: false,
            viewport_tools: ViewportToolsPlugin::default(),
            play_cursor_captured: false,
        }
    }

    /// Open the interactive Studio 3D/3DGS Import modal for `path` without wiping the active scene.
    pub fn open_import_dialog(&mut self, path: PathBuf) {
        self.import_dialog.open_for_path(path);
    }

    pub fn dock_state(&self) -> &DockState<EditorTab> {
        &self.dock_state
    }

    pub fn dock_state_mut(&mut self) -> &mut DockState<EditorTab> {
        &mut self.dock_state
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
            return Err("No writable layout storage directory available".into());
        };
        save_layout_ron(&self.dock_state, &path)
    }

    fn switch_viewport_tool_tab(&mut self, tab: ViewportToolTab, out: &mut EditorFrameOutput) {
        let was_painting = self.viewport_tool_tab == ViewportToolTab::SplatPaint;
        self.viewport_tool_tab = tab;
        if tab != ViewportToolTab::SelectGizmo {
            self.viewport_tools.cancel_modal();
        }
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

    fn duplicate_selected_entity(&self, host: &EngineHost, out: &mut EditorFrameOutput) {
        let Some(sel_id) = self.selected_entity else {
            return;
        };
        let Some(bp) = host.state.world.export_blueprint(sel_id) else {
            return;
        };
        let mut dup = bp.clone();
        dup.id = None;
        dup.name = format!("{}_Copy", bp.name);
        dup.transform.pos[0] += 0.35;
        if let Some(mut m) = dup.get_comp::<PixelMaterialComp>("material") {
            m.outline_group_id = (host.state.world.entity_count() as u16 + 15).min(60000);
            dup.set_comp("material", &m);
        }
        out.commands
            .push((EngineCommand::SpawnEntity { blueprint: dup }, None));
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

        // Play-mode `~` / Backtick toggle for Runtime GM Command Console (zero invasiveness to Studio host)
        if is_playing && (self.gm_console.open || !wants_kb) {
            let toggle_gm = ctx.input_mut(|i| {
                i.consume_key(egui::Modifiers::NONE, egui::Key::Backtick)
                    || i.consume_key(egui::Modifiers::SHIFT, egui::Key::Backtick)
            });
            if toggle_gm {
                self.gm_console.toggle();
                return;
            }
        }
        if self.gm_console.open {
            return;
        }

        // Ctrl+Space (UE5 Content Drawer), Ctrl+P (Command Palette), and F5 (Play/Stop) work cleanly unless typing
        let (
            ctrl_space,
            ctrl_p,
            ctrl_s,
            ctrl_z,
            ctrl_y,
            ctrl_d,
            key_f,
            key_f2,
            key_f5,
            key_del,
            key_g,
            key_esc,
            key_w,
            key_e,
            key_r,
            key_x,
        ) = ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            let no_mod =
                !ctrl && !i.modifiers.alt && !i.modifiers.shift && !i.pointer.secondary_down();
            (
                ctrl && i.key_pressed(egui::Key::Space),
                ctrl && i.key_pressed(egui::Key::P),
                ctrl && i.key_pressed(egui::Key::S),
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                (ctrl && i.key_pressed(egui::Key::Y))
                    || (ctrl && i.modifiers.shift && i.key_pressed(egui::Key::Z)),
                ctrl && i.key_pressed(egui::Key::D),
                no_mod && i.key_pressed(egui::Key::F),
                i.key_pressed(egui::Key::F2),
                no_mod && i.key_pressed(egui::Key::F5),
                i.key_pressed(egui::Key::Delete),
                no_mod && i.key_pressed(egui::Key::G),
                i.key_pressed(egui::Key::Escape),
                no_mod && i.key_pressed(egui::Key::W),
                no_mod && i.key_pressed(egui::Key::E),
                no_mod && i.key_pressed(egui::Key::R),
                no_mod && i.key_pressed(egui::Key::X),
            )
        });

        if key_esc && !wants_kb {
            if self.viewport_tools.handle_escape() {
                // Handled by active viewport placement modal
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

        if key_f5 {
            if is_playing {
                out.commands.push((
                    EngineCommand::SetSimControl {
                        control: SimControl::Stop,
                    },
                    None,
                ));
            } else {
                out.commands.push((
                    EngineCommand::SetSimControl {
                        control: SimControl::Play,
                    },
                    None,
                ));
            }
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
        if ctrl_s {
            out.quick_save_scene = true;
        }

        if !is_playing {
            if ctrl_z && host.bus.can_undo() {
                out.commands.push((EngineCommand::Undo { steps: 1 }, None));
            }
            if ctrl_y && host.bus.can_redo() {
                out.commands.push((EngineCommand::Redo { steps: 1 }, None));
            }
            if ctrl_d {
                self.duplicate_selected_entity(host, out);
            }
            if key_f {
                out.commands.push((EngineCommand::FrameCamera, None));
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
                        self.outliner_ui.renaming = Some((sel_id, name));
                        out.focus_tab = Some(EditorTab::Hierarchy);
                    }
                }
            }
            if key_del {
                if let Some(sel_id) = self.selected_entity.take() {
                    out.commands
                        .push((EngineCommand::DeleteEntity { id: sel_id }, None));
                }
            }
            if key_g {
                self.toggle_game_view();
            }
            if key_w {
                self.viewport_tools.cancel_modal();
                self.gizmos.mode = GizmoMode::Translate;
            }
            if key_e {
                self.viewport_tools.cancel_modal();
                self.gizmos.mode = GizmoMode::Rotate;
            }
            if key_r {
                self.viewport_tools.cancel_modal();
                self.gizmos.mode = GizmoMode::Scale;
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
        let frame_dt_sec = if host.frame_ms.is_finite() && host.frame_ms > 0.0 {
            host.frame_ms * 0.001
        } else {
            ctx.input(|i| i.unstable_dt)
        };
        self.character_3c.telemetry.sample_from_host(host, frame_dt_sec);
        if let Some(remote_eid) = host.pending_editor_select_entity.take() {
            self.selected_entity = Some(remote_eid);
            out.focus_tab = Some(EditorTab::Inspector);
        }

        // Release RunTime focus & held inputs immediately when the OS window loses focus
        if !ctx.input(|i| i.focused) {
            self.runtime_view.focused = false;
            self.runtime_view.dragging_inside = false;
            host.input.clear_all();
            host.enhanced_input.raw.clear_all();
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

        // Detect Play -> Edit exit cleanly (covers Toolbar Stop, Menu Stop, RPC Stop, or scene reload)
        let is_playing_now = host.mode.is_playing();
        if self.was_playing != is_playing_now {
            self.place_actors_ui.reset_transient_state();
        }
        if self.was_playing && !is_playing_now {
            self.gm_console.on_exit_play();
            self.gizmos.on_exit_play(&mut host.debug_cvars);
            host.sync_debug_cvars();
        }
        self.was_playing = is_playing_now;

        // Global UE5 Editor shortcuts (before input forwarding so Ctrl+Space / Ctrl+P / F5 stay responsive)
        self.handle_global_shortcuts(ctx, host, &mut out);

        // Route Play-mode keyboard input ONLY when `RunTime` is focused (or during active Rebind listening)
        let listening_rebind = matches!(
            host.enhanced_input.rebind_state,
            engine_input::RebindListenState::Listening { .. }
        );
        if ((host.mode.is_playing() && self.runtime_view.focused) || listening_rebind)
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
        } else if host.mode.is_playing() {
            // Preserve logic-layer `cursor_lock_requested` when Studio UI temporarily takes focus.
            host.input.clear_transient_input();
        } else {
            self.play_cursor_captured = false;
            host.input.clear_all();
            host.enhanced_input.raw.clear_all();
        }
        let is_unpaused_play = matches!(host.mode, engine_runtime::host::EngineMode::Play { paused: false });
        if !is_unpaused_play || !host.input.cursor_lock_requested {
            self.play_cursor_captured = false;
        }
        out.want_runtime_cursor_lock = is_unpaused_play
            && self.play_cursor_captured
            && host.input.cursor_lock_requested
            && !ctx.wants_keyboard_input()
            && !self.command_palette_open;

        // Ensure the active scene is tracked in the multi-scene workspace
        self.scene_list_ui.ensure_scanned(host);
        let active_name_override = self
            .scene_list_ui
            .display_name_override_for_uri(&host.current_scene_uri)
            .map(str::to_string);
        self.scene_workspace
            .ensure_active_tracked(host, active_name_override.as_deref());
        let open_scenes = self.scene_workspace.open_summaries(host);
        let active_dirty = self.scene_workspace.is_active_dirty(&host.bus);
        let scene_closed = self.scene_workspace.is_scene_closed();
        let active_scene_has_path = self
            .scene_workspace
            .active_slot()
            .and_then(|s| s.path.as_ref())
            .is_some();
        let active_scene_info = ActiveSceneMenuInfo {
            dirty: active_dirty,
            has_disk_path: active_scene_has_path,
            scene_closed,
        };

        // ── 1. UE5 Top Menu Bar ──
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
                    active_scene_info,
                    &mut self.project_ui,
                    &mut self.layout_ui,
                    &mut self.export_gltf_mode,
                    &self.ipc_endpoint,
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
                        tf("shell.output_log_errors", &[("count", &log_error_count)]) /* Output Log ({count}) */
                    } else {
                        (t("layout.tab.output_log") /* Output Log */).to_string()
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

                    let scene_status_text = if scene_closed {
                        (t("shell.scene_no_scene_open") /* Scene: No Scene Open */).to_string()
                    } else if active_dirty {
                        let name = self
                            .scene_workspace
                            .active_slot()
                            .map(|s| s.name.as_str())
                            .unwrap_or(host.state.world.meta.name.as_str());
                        tf("shell.scene_name_dirty", &[("name", &name)]) /* Scene: {name} * */
                    } else {
                        let name = self
                            .scene_workspace
                            .active_slot()
                            .map(|s| s.name.as_str())
                            .unwrap_or(host.state.world.meta.name.as_str());
                        tf("shell.scene_name", &[("name", &name)]) /* Scene: {name} */
                    };
                    ui.label(
                        egui::RichText::new(scene_status_text)
                            .size(11.0)
                            .color(if active_dirty {
                                theme::PAUSE_AMBER
                            } else {
                                theme::TEXT_SECONDARY
                            }),
                    );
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
                            egui::RichText::new(tf(
                                "shell.status_right_hint",
                                &[("tab_count", &tab_count)],
                            ) /* Ctrl+Space Drawer · Ctrl+P Search · {tab_count} panels */)
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                        );
                    });
                });
            });
        let status_bar_height = status_bar_resp.response.rect.height();

        // ── 4. Docked Multi-Pane Workspace (UE5 Dark Slate style) ──
        let mut viewer = StudioTabViewer {
            host,
            viewport,
            runtime_viewport,
            runtime_view: &mut self.runtime_view,
            selected_entity: &mut self.selected_entity,
            play_tool: self.play_tool,
            viewport_tool_tab: &mut self.viewport_tool_tab,
            gizmos: &mut self.gizmos,
            saved_gizmo_visibility: &mut self.saved_gizmo_visibility,
            gm_console: &mut self.gm_console,
            splat_paint: &mut self.splat_paint,
            terrain_brush: &mut self.terrain_brush,
            chem_brush: &mut self.chem_brush,
            destruct_tool: &mut self.destruct_tool,
            inspector_ui: &mut self.inspector_ui,
            outliner_ui: &mut self.outliner_ui,
            place_actors_ui: &mut self.place_actors_ui,
            scene_list_ui: &mut self.scene_list_ui,
            open_scenes: &open_scenes,
            active_dirty,
            scene_closed,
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
            character_3c: &mut self.character_3c,
            project_3c_config: &mut self.project_3c_config,
            debug_panel_ui: &mut self.debug_panel_ui,
            env_panel_ui: &mut self.env_panel_ui,
            post_panel_ui: &mut self.post_panel_ui,
            project_ui: &mut self.project_ui,
            viewport_tools: &mut self.viewport_tools,
            collapsed_nodes: &mut self.collapsed_nodes,
            checkpoint_name: &mut self.checkpoint_name,
            out: &mut out,
        };
        DockArea::new(&mut self.dock_state)
            .style(theme::ue5_dock_style(ctx.style().as_ref()))
            .show(ctx, &mut viewer);

        // If RunTime pane is hidden/closed this frame, drop focus & release held inputs cleanly!
        if !out.runtime_visible && self.runtime_view.focused {
            self.runtime_view.focused = false;
            self.runtime_view.dragging_inside = false;
            host.input.clear_all();
            host.enhanced_input.raw.clear_all();
        }
        out.runtime_focused = self.runtime_view.focused;

        // ── 5. Floating UE5 Content Drawer (`Ctrl+Space`) & GM Console fallback ──
        let screen_rect = ctx.screen_rect();
        if host.mode.is_playing() && self.gm_console.open && !out.gm_overlay_drawn {
            draw_gm_console_overlay(
                ctx,
                screen_rect,
                &mut self.gm_console,
                &mut self.gizmos,
                host,
                self.selected_entity,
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
                                ui.strong(t("layout.tab.output_log") /* Output Log */);
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button(t("common.close") /* Close */).clicked() {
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
        draw_project_settings_modal(ctx, host, &mut self.project_ui);
        draw_scene_lifecycle_modals(
            ctx,
            host,
            &mut self.scene_list_ui,
            &mut out.scene_list_actions,
        );

        // ── 8. Apply MenuBar / Toolbar / Command Palette Actions ──
        handle_view_mode_shortcuts(ctx, &host.state.settings, &mut out.commands);
        out.commands.extend(menu_actions.commands);
        if menu_actions.quick_save_scene {
            out.quick_save_scene = true;
        }
        if menu_actions.new_scene_dialog {
            self.scene_list_ui.open_new_scene_dialog();
        }
        if menu_actions.revert_scene {
            if active_dirty {
                self.scene_list_ui.pending_confirm = Some(PendingSceneTransition::RevertScene);
            } else {
                out.scene_list_actions.revert_current_scene = true;
            }
        }
        if menu_actions.close_scene {
            if let Some(slot) = self.scene_workspace.active_slot() {
                if active_dirty {
                    self.scene_list_ui.pending_confirm =
                        Some(PendingSceneTransition::CloseOpenScene {
                            id: slot.id,
                            name: slot.name.clone(),
                        });
                } else {
                    out.scene_list_actions.close_open_scene = Some(slot.id);
                }
            }
        }
        if menu_actions.new_empty_scene {
            out.scene_list_actions.create_new_scene = Some((
                "Untitled".to_string(),
                NewSceneTemplate::Empty,
                None,
                crate::scene_list::GROUP_ID_DEFAULT.to_string(),
            ));
        }
        if let Some(p) = menu_actions.open_file {
            out.open_file = Some(p);
        }
        if let Some(p) = menu_actions.import_3d_asset {
            out.import_3d_asset = Some(p);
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
            out.status_message_override = Some(format!("Switched workspace to '{}'", preset.label()));
        }
        if let Some(tab) = menu_actions.toggle_tab {
            toggle_tab(&mut self.dock_state, tab);
        }
        if let Some(tab) = menu_actions.focus_tab {
            focus_or_open_tab(&mut self.dock_state, tab);
        }
        if menu_actions.save_layout {
            let root = host.project.vfs.project_root();
            if let Some(active_name) = self.layout_ui.active_layout_name.clone() {
                match save_named_layout(&self.dock_state, root, &active_name) {
                    Ok((saved_name, _)) => {
                        self.layout_ui.dirty_rescan = true;
                        out.status_message_override =
                            Some(format!("Saved layout '{saved_name}'"));
                    }
                    Err(e) => {
                        out.status_message_override = Some(e);
                    }
                }
            } else {
                match self.save_project_layout(root) {
                    Ok(()) => {
                        self.layout_ui.dirty_rescan = true;
                        out.status_message_override =
                            Some("Saved layout to .splax/studio_layout.ron".into());
                    }
                    Err(e) => {
                        out.status_message_override = Some(e);
                    }
                }
            }
        }
        if let Some(name) = menu_actions.save_named_layout {
            match save_named_layout(&self.dock_state, host.project.vfs.project_root(), &name) {
                Ok((saved_name, _)) => {
                    self.layout_ui.active_layout_name = Some(saved_name.clone());
                    self.layout_ui.dirty_rescan = true;
                    out.status_message_override = Some(format!("Saved layout '{saved_name}'"));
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
                    out.status_message_override = Some(format!("Loaded layout '{name}'"));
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
                    out.status_message_override = Some(format!("Deleted layout '{name}'"));
                }
                Err(e) => {
                    out.status_message_override = Some(e);
                }
            }
        }
        if let Some(path) = menu_actions.load_layout_file {
            match load_layout_ron(&path) {
                Some(dock) => {
                    let root = host.project.vfs.project_root();
                    self.dock_state = dock;
                    let is_managed_named = named_layouts_dir(root)
                        .is_some_and(|dir| path.parent() == Some(dir.as_path()));
                    self.layout_ui.active_layout_name = if is_managed_named {
                        path.file_stem()
                            .and_then(|s| s.to_str())
                            .map(str::to_string)
                    } else {
                        None
                    };
                    let _ = self.save_project_layout(root);
                    out.status_message_override =
                        Some(format!("Loaded layout from '{}'", path.display()));
                }
                None => {
                    out.status_message_override = Some(format!(
                        "Failed to load valid layout from '{}'",
                        path.display()
                    ));
                }
            }
        }
        if let Some(path) = menu_actions.export_layout_file {
            match save_layout_ron(&self.dock_state, &path) {
                Ok(()) => {
                    out.status_message_override =
                        Some(format!("Exported layout to '{}'", path.display()));
                }
                Err(e) => {
                    out.status_message_override = Some(e);
                }
            }
        }
        if menu_actions.reset_layout {
            self.dock_state = build_preset_dock(WorkspacePreset::DefaultUe5);
            self.layout_ui.active_layout_name = None;
            out.status_message_override = Some("Reset workspace to Default UE5 Layout".into());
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
        if menu_actions.launch_external_harness {
            out.launch_external_harness = true;
        }
        if menu_actions.duplicate_selected {
            self.duplicate_selected_entity(host, &mut out);
        }
        if menu_actions.delete_selected {
            if let Some(sel_id) = self.selected_entity.take() {
                out.commands
                    .push((EngineCommand::DeleteEntity { id: sel_id }, None));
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
                    self.outliner_ui.renaming = Some((sel_id, name));
                    focus_or_open_tab(&mut self.dock_state, EditorTab::Hierarchy);
                }
            }
        }
        if menu_actions.frame_selected {
            out.commands.push((EngineCommand::FrameCamera, None));
        }
        if menu_actions.init_export_presets {
            out.init_export_presets = true;
        }
        if let Some(target) = menu_actions.run_build_target {
            out.run_build_target = Some(target);
            self.log_drawer_open = true;
            self.content_drawer_open = false;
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
        if self.place_actors_ui.dragging_template_id.is_some()
            && !ctx.input(|i| i.pointer.any_down())
        {
            self.place_actors_ui.dragging_template_id = None;
        }

        out
    }

    /// Reset transient editor selection / timeline / viewport tool state after loading a new scene.
    pub fn reset_scene_state(&mut self) {
        self.selected_entity = None;
        self.outliner_ui.reset_transient_state();
        self.place_actors_ui.reset_transient_state();
        self.collapsed_nodes.clear();
        self.viewport_tool_tab = ViewportToolTab::SelectGizmo;
        self.timeline_ui = TimelineUiState::default();
        self.sequencer_ui = SequencerUiState::default();
        self.splat_paint = SplatPaintToolState::default();
        self.terrain_brush = TerrainBrushUiState::default();
        self.chem_brush = ChemBrushState::default();
        self.destruct_tool = DestructToolState::default();
        self.gm_console.on_exit_play();
        self.character_3c.reset_for_scene_change();
        self.viewport_tools.reset_transient();
    }

    fn save_active_scene_to_path(
        &mut self,
        host: &mut EngineHost,
        path: &Path,
        is_json: bool,
    ) -> SaveOutcome {
        let doc = SceneDoc::from_world_with_settings(
            &host.state.world,
            Some(host.state.settings.clone()),
            Some(host.state.camera.clone()),
        );
        let res = if is_json {
            doc.save_json(path)
        } else {
            doc.save_ron(path)
        };
        match res {
            Ok(()) => {
                host.reloader.watch(path.to_path_buf());
                let uri = path_to_res_uri(host.project.vfs.project_root(), path);
                if !uri.is_empty() {
                    host.current_scene_uri = uri.clone();
                }
                let name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_string());
                self.scene_workspace.mark_active_saved(
                    &host.bus,
                    Some(path.to_path_buf()),
                    if uri.is_empty() { None } else { Some(uri) },
                    name,
                );
                self.content_browser.dirty_rescan = true;
                self.scene_list_ui.dirty_rescan = true;
                self.scene_list_ui.record_recent(path);
                host.status_message = format!("Saved & watching {}", path.display());
                SaveOutcome::Saved(path.to_path_buf())
            }
            Err(e) => {
                host.status_message = e.clone();
                SaveOutcome::Failed(e)
            }
        }
    }

    fn quick_save_active_scene(&mut self, host: &mut EngineHost) -> SaveOutcome {
        if self.scene_workspace.is_scene_closed() {
            return SaveOutcome::Cancelled;
        }
        if let Some(existing_path) = self
            .scene_workspace
            .active_slot()
            .and_then(|s| s.path.clone())
        {
            let is_json = existing_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("json"))
                .unwrap_or(false);
            return self.save_active_scene_to_path(host, &existing_path, is_json);
        }

        let safe_name = sanitize_scene_file_stem(&host.state.world.meta.name).to_ascii_lowercase();
        let mut dialog = rfd::FileDialog::new()
            .set_file_name(format!("{safe_name}.ron"))
            .add_filter("RON Scene", &["ron"])
            .add_filter("JSON Scene", &["json"]);
        if let Some(root) = host.project.vfs.project_root() {
            let scenes_dir = root.join(&host.project.manifest.paths.scenes);
            let _ = std::fs::create_dir_all(&scenes_dir);
            dialog = dialog.set_directory(scenes_dir);
        }
        let Some(chosen) = dialog.save_file() else {
            host.status_message = "Save cancelled".to_string();
            return SaveOutcome::Cancelled;
        };
        let is_json = chosen
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("json"))
            .unwrap_or(false);
        self.save_active_scene_to_path(host, &chosen, is_json)
    }

    fn save_open_scene_by_id(&mut self, host: &mut EngineHost, slot_id: u64) -> SaveOutcome {
        let is_active = self
            .scene_workspace
            .active_slot()
            .map(|s| s.id == slot_id)
            .unwrap_or(false);
        if is_active {
            return self.quick_save_active_scene(host);
        }
        let Some(slot_meta) = self
            .scene_workspace
            .slot_by_id(slot_id)
            .map(|s| (s.name.clone(), s.path.clone()))
        else {
            return SaveOutcome::Failed(format!("Scene slot #{slot_id} not found"));
        };
        let Some(doc) = self.scene_workspace.build_save_doc_for_slot(slot_id, host) else {
            return SaveOutcome::Failed(format!("Scene '{}' has no snapshot to save", slot_meta.0));
        };
        let target_path = if let Some(p) = slot_meta.1 {
            p
        } else {
            let safe_name = sanitize_scene_file_stem(&slot_meta.0).to_ascii_lowercase();
            let mut dialog = rfd::FileDialog::new()
                .set_file_name(format!("{safe_name}.ron"))
                .add_filter("RON Scene", &["ron"])
                .add_filter("JSON Scene", &["json"]);
            if let Some(root) = host.project.vfs.project_root() {
                let scenes_dir = root.join(&host.project.manifest.paths.scenes);
                let _ = std::fs::create_dir_all(&scenes_dir);
                dialog = dialog.set_directory(scenes_dir);
            }
            let Some(chosen) = dialog.save_file() else {
                host.status_message = "Save cancelled".to_string();
                return SaveOutcome::Cancelled;
            };
            chosen
        };
        let is_json = target_path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("json"))
            .unwrap_or(false);
        let res = if is_json {
            doc.save_json(&target_path)
        } else {
            doc.save_ron(&target_path)
        };
        match res {
            Ok(()) => {
                let uri = path_to_res_uri(host.project.vfs.project_root(), &target_path);
                let name = target_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&slot_meta.0)
                    .to_string();
                self.scene_workspace
                    .mark_slot_saved(slot_id, &host.bus, target_path.clone(), uri, name);
                self.scene_list_ui.dirty_rescan = true;
                self.content_browser.dirty_rescan = true;
                self.scene_list_ui.record_recent(&target_path);
                host.status_message = format!("Saved background scene -> {}", target_path.display());
                SaveOutcome::Saved(target_path)
            }
            Err(e) => {
                host.status_message = e.clone();
                SaveOutcome::Failed(e)
            }
        }
    }

    fn open_scene_from_path(
        &mut self,
        path: &Path,
        replace: bool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        if !replace {
            if let Some(existing_idx) = self.scene_workspace.find_by_path(path) {
                match self
                    .scene_workspace
                    .activate_index(existing_idx, device, queue, host)
                {
                    Ok(name) => {
                        self.reset_scene_state();
                        host.status_message = format!("Switched to open scene '{name}'");
                    }
                    Err(e) => host.status_message = e,
                }
                return;
            }
        }

        if host.mode.is_playing() {
            host.stop_play();
        }
        let had_open_active = !self.scene_workspace.is_scene_closed()
            && self.scene_workspace.active_slot().is_some();
        if !replace && had_open_active {
            self.scene_workspace
                .park_active_scene_cpu(&host.state, &mut host.bus);
        }

        match host.load_file(device, queue, path) {
            Ok(()) => {
                let uri = host.current_scene_uri.clone();
                let name = self
                    .scene_list_ui
                    .display_name_override_for_uri(&uri)
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        let meta_name = host.state.world.meta.name.trim();
                        if !meta_name.is_empty() {
                            meta_name.to_string()
                        } else {
                            path.file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("Scene")
                                .to_string()
                        }
                    });
                self.scene_workspace.register_loaded_active_slot(
                    &host.state,
                    &mut host.bus,
                    name,
                    Some(path.to_path_buf()),
                    uri,
                    None,
                    false,
                    replace,
                );
                self.reset_scene_state();
                self.scene_list_ui.record_recent(path);
                self.scene_list_ui.dirty_rescan = true;
            }
            Err(err) => {
                // Restore previously parked active scene so a failed disk load never loses edits!
                if !replace && had_open_active {
                    self.scene_workspace
                        .unpark_active_scene_cpu(&mut host.state, &mut host.bus);
                }
                host.status_message = err;
            }
        }
    }

    fn open_scene_from_preset(
        &mut self,
        preset_id: &str,
        replace: bool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        if !replace {
            if let Some(existing_idx) = self.scene_workspace.find_by_preset(preset_id) {
                match self
                    .scene_workspace
                    .activate_index(existing_idx, device, queue, host)
                {
                    Ok(name) => {
                        self.reset_scene_state();
                        host.status_message = format!("Switched to open scene '{name}'");
                    }
                    Err(e) => host.status_message = e,
                }
                return;
            }
        }

        if host.mode.is_playing() {
            host.stop_play();
        }
        let had_open_active = !self.scene_workspace.is_scene_closed()
            && self.scene_workspace.active_slot().is_some();
        if !replace && had_open_active {
            self.scene_workspace
                .park_active_scene_cpu(&host.state, &mut host.bus);
        }

        // Load preset on a clean bus so it does not pollute any scene's Undo stack
        host.bus = new_studio_command_bus();
        match host.execute_command(
            device,
            queue,
            CommandSource::Ui,
            EngineCommand::LoadPreset {
                name: preset_id.to_string(),
            },
            None,
        ) {
            Ok(_) => {
                let uri = host.current_scene_uri.clone();
                let disk_path =
                    resolve_res_uri_to_path(host.project.vfs.project_root(), &uri).filter(|p| p.exists());
                if let Some(ref p) = disk_path {
                    host.reloader.watch(p.clone());
                } else {
                    host.reloader.clear();
                }
                let name = self
                    .scene_list_ui
                    .display_name_override_for_uri(&uri)
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        let meta_name = host.state.world.meta.name.trim();
                        if !meta_name.is_empty() {
                            meta_name.to_string()
                        } else {
                            preset_id.to_string()
                        }
                    });
                self.scene_workspace.register_loaded_active_slot(
                    &host.state,
                    &mut host.bus,
                    name,
                    disk_path,
                    uri,
                    Some(preset_id.to_string()),
                    false,
                    replace,
                );
                self.reset_scene_state();
            }
            Err(err) => {
                if !replace && had_open_active {
                    self.scene_workspace
                        .unpark_active_scene_cpu(&mut host.state, &mut host.bus);
                }
                host.status_message = err;
            }
        }
    }

    fn open_scene_from_uri(
        &mut self,
        uri: &str,
        replace: bool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        if let Some(preset_id) = uri.strip_prefix("preset://") {
            self.open_scene_from_preset(preset_id, replace, device, queue, host);
            return;
        }
        if let Some(path) = resolve_res_uri_to_path(host.project.vfs.project_root(), uri) {
            if path.exists() {
                self.open_scene_from_path(&path, replace, device, queue, host);
                return;
            }
        }
        if !replace {
            if let Some(existing_idx) = self.scene_workspace.find_by_uri(uri) {
                if let Ok(name) = self
                    .scene_workspace
                    .activate_index(existing_idx, device, queue, host)
                {
                    self.reset_scene_state();
                    host.status_message = format!("Switched to open scene '{name}'");
                    return;
                }
            }
        }
        // Fallback: delegate to project_panel's VFS loader and track slot
        if host.mode.is_playing() {
            host.stop_play();
        }
        let had_open_active = !self.scene_workspace.is_scene_closed()
            && self.scene_workspace.active_slot().is_some();
        if !replace && had_open_active {
            self.scene_workspace
                .park_active_scene_cpu(&host.state, &mut host.bus);
        }
        self.project_ui.pending_load_scene_uri = Some(uri.to_string());
        if apply_project_actions(device, queue, host, &mut self.project_ui) {
            let name = host.state.world.meta.name.clone();
            self.scene_workspace.register_loaded_active_slot(
                &host.state,
                &mut host.bus,
                name,
                host.reloader.path.clone(),
                host.current_scene_uri.clone(),
                None,
                false,
                replace,
            );
            self.reset_scene_state();
        } else if !replace && had_open_active {
            self.scene_workspace
                .unpark_active_scene_cpu(&mut host.state, &mut host.bus);
        }
    }

    fn create_new_scene(
        &mut self,
        name: String,
        template: NewSceneTemplate,
        save_path: Option<PathBuf>,
        target_group: String,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        if host.mode.is_playing() {
            host.stop_play();
        }
        let had_open_active = !self.scene_workspace.is_scene_closed()
            && self.scene_workspace.active_slot().is_some();
        if had_open_active {
            self.scene_workspace
                .park_active_scene_cpu(&host.state, &mut host.bus);
        }

        let world = build_new_scene_world(&name, template);
        host.state.world = world;
        host.state.settings = engine_render_config::render_settings::RenderSettings::default();
        host.state.settings.background_srgb = host.state.world.meta.background;
        host.state.bake_resolution = host.state.world.meta.default_res;
        host.state.baked_world_stale = true;
        host.renderer.clear_transient_dynamic_textures();
        host.renderer.reset_painterly_history();
        host.renderer.reset_temporal_history();
        let _ = host.reconcile_dirty(
            device,
            queue,
            engine_core::dirty::DirtyFlags::REBAKE_SDF
                | engine_core::dirty::DirtyFlags::UPDATE_PALETTE
                | engine_core::dirty::DirtyFlags::FRAME_CAMERA,
        );

        let mut saved_path: Option<PathBuf> = None;
        let mut uri = String::new();
        let mut base_dirty = true;
        if let Some(ref p) = save_path {
            let doc = SceneDoc::from_world_with_settings(
                &host.state.world,
                Some(host.state.settings.clone()),
                Some(host.state.camera.clone()),
            );
            match doc.save_ron(p) {
                Ok(()) => {
                    host.reloader.watch(p.clone());
                    uri = path_to_res_uri(host.project.vfs.project_root(), p);
                    host.current_scene_uri = uri.clone();
                    saved_path = Some(p.clone());
                    base_dirty = false;
                    self.scene_list_ui.record_recent(p);
                    if !uri.is_empty() {
                        self.scene_list_ui
                            .groups
                            .assign_scene_to_group(&uri, &target_group);
                        self.scene_list_ui
                            .save_groups(host.project.vfs.project_root());
                    }
                    self.scene_list_ui.dirty_rescan = true;
                    self.content_browser.dirty_rescan = true;
                    host.status_message = format!("Created & saved new scene -> {}", p.display());
                }
                Err(e) => {
                    host.reloader.clear();
                    host.current_scene_uri.clear();
                    host.status_message =
                        format!("Created unsaved scene '{name}' (save failed: {e})");
                }
            }
        } else {
            host.reloader.clear();
            host.current_scene_uri.clear();
            host.status_message = format!("Created new unsaved scene '{name}'");
        }

        self.scene_workspace.register_loaded_active_slot(
            &host.state,
            &mut host.bus,
            name,
            saved_path,
            uri,
            None,
            base_dirty,
            false,
        );
        self.reset_scene_state();
    }

    fn revert_active_scene_from_disk(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        let Some(path) = self
            .scene_workspace
            .active_slot()
            .and_then(|s| s.path.clone())
        else {
            host.status_message = "Active scene has no disk file to revert from".to_string();
            return;
        };
        self.open_scene_from_path(&path, true, device, queue, host);
    }

    fn execute_scene_transition(
        &mut self,
        transition: PendingSceneTransition,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        match transition {
            PendingSceneTransition::OpenNewSceneDialog => {
                self.scene_list_ui.open_new_scene_dialog();
            }
            PendingSceneTransition::OpenPath { path, replace } => {
                self.open_scene_from_path(&path, replace, device, queue, host);
            }
            PendingSceneTransition::OpenUri { uri, replace } => {
                self.open_scene_from_uri(&uri, replace, device, queue, host);
            }
            PendingSceneTransition::LoadPreset { preset_id, replace } => {
                self.open_scene_from_preset(&preset_id, replace, device, queue, host);
            }
            PendingSceneTransition::CloseScene => {
                if let Some(id) = self.scene_workspace.active_slot().map(|s| s.id) {
                    match self
                        .scene_workspace
                        .close_slot_by_id(id, device, queue, host)
                    {
                        Ok(changed) => {
                            if changed {
                                self.reset_scene_state();
                            }
                            host.status_message = "Closed scene".to_string();
                        }
                        Err(e) => host.status_message = e,
                    }
                }
            }
            PendingSceneTransition::CloseOpenScene { id, .. } => {
                match self
                    .scene_workspace
                    .close_slot_by_id(id, device, queue, host)
                {
                    Ok(changed) => {
                        if changed {
                            self.reset_scene_state();
                        }
                        host.status_message = "Closed scene".to_string();
                    }
                    Err(e) => host.status_message = e,
                }
            }
            PendingSceneTransition::CloseOtherOpenScenes {
                keep_id, dirty_id, ..
            } => {
                if let Ok(changed) = self
                    .scene_workspace
                    .close_slot_by_id(dirty_id, device, queue, host)
                {
                    if changed {
                        self.reset_scene_state();
                    }
                }
                // Check if another dirty scene still needs confirmation; otherwise close remaining clean ones
                if let Some((next_id, next_name)) =
                    self.scene_workspace
                        .first_dirty_other_slot(keep_id, &host.bus)
                {
                    self.scene_list_ui.pending_confirm =
                        Some(PendingSceneTransition::CloseOtherOpenScenes {
                            keep_id,
                            dirty_id: next_id,
                            dirty_name: next_name,
                        });
                } else if let Ok(changed) = self
                    .scene_workspace
                    .close_other_slots(keep_id, device, queue, host)
                {
                    if changed {
                        self.reset_scene_state();
                    }
                    host.status_message = "Closed other open scenes".to_string();
                }
            }
            PendingSceneTransition::RevertScene => {
                self.revert_active_scene_from_disk(device, queue, host);
            }
        }
    }

    fn handle_rename_scene_entry(
        &mut self,
        entry: SceneIndexEntry,
        new_name: String,
        host: &mut EngineHost,
    ) {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut new_path: Option<PathBuf> = None;
        let mut new_uri: Option<String> = None;

        // For non-builtin project scenes on disk, rename the file and update meta.name if safe
        if !entry.is_builtin {
            if let Some(ref old_path) = entry.abs_path {
                let stem = sanitize_scene_file_stem(trimmed);
                let ext = old_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ron");
                let candidate = old_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(format!("{stem}.{ext}"));
                if candidate != *old_path && !candidate.exists() {
                    if std::fs::rename(old_path, &candidate).is_ok() {
                        let uri = path_to_res_uri(host.project.vfs.project_root(), &candidate);
                        let old_key = entry.scene_key();
                        if !uri.is_empty() {
                            self.scene_list_ui.groups.migrate_scene_key(&old_key, &uri);
                            self.scene_list_ui.groups.rename_scene(&uri, trimmed);
                            self.scene_list_ui
                                .save_groups(host.project.vfs.project_root());
                            new_uri = Some(uri);
                        }
                        new_path = Some(candidate);
                        self.scene_list_ui.dirty_rescan = true;
                        self.content_browser.dirty_rescan = true;
                    }
                }
            }
        }

        let active_renamed = self.scene_workspace.rename_matching_open_slot(
            &entry.res_uri,
            entry.abs_path.as_deref(),
            trimmed,
            new_path.clone(),
            new_uri.clone(),
        );
        if active_renamed {
            host.state.world.meta.name = trimmed.to_string();
            if let Some(ref np) = new_path {
                host.reloader.watch(np.clone());
            }
            if let Some(ref nu) = new_uri {
                host.current_scene_uri = nu.clone();
            }
        }
        host.status_message = format!("Renamed scene to '{trimmed}'");
    }

    fn handle_scene_list_actions(
        &mut self,
        actions: SceneListActions,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) {
        if let Some(msg) = actions.status_message {
            host.status_message = msg;
        }
        if let Some(deleted_path) = actions.deleted_scene_path {
            if let Some(idx) = self.scene_workspace.find_by_path(&deleted_path) {
                let slot_id = self.scene_workspace.open_scenes[idx].id;
                if let Ok(changed) = self
                    .scene_workspace
                    .close_slot_by_id(slot_id, device, queue, host)
                {
                    if changed {
                        self.reset_scene_state();
                    }
                }
            }
            self.content_browser.dirty_rescan = true;
        }
        if let Some((entry, new_name)) = actions.rename_scene_entry {
            self.handle_rename_scene_entry(entry, new_name, host);
        }
        if let Some(uri) = actions.set_startup_scene_uri {
            host.project.manifest.startup_scene = uri.clone();
            if let Some(root) = host.project.vfs.project_root() {
                let _ = host
                    .project
                    .manifest
                    .save_ron(&root.join(engine_vfs::PROJECT_MANIFEST_FILENAME));
            }
            host.status_message = format!("Startup scene set to {uri}");
        }
        if let Some(transition) = actions.save_and_continue {
            let outcome = match &transition {
                PendingSceneTransition::CloseOpenScene { id, .. } => {
                    self.save_open_scene_by_id(host, *id)
                }
                PendingSceneTransition::CloseOtherOpenScenes { dirty_id, .. } => {
                    self.save_open_scene_by_id(host, *dirty_id)
                }
                _ => self.quick_save_active_scene(host),
            };
            if outcome.is_saved() {
                self.execute_scene_transition(transition, device, queue, host);
            }
        }
        if let Some(transition) = actions.discard_and_continue {
            self.execute_scene_transition(transition, device, queue, host);
        }
        if let Some((name, tpl, save_path, target_group)) = actions.create_new_scene {
            self.create_new_scene(name, tpl, save_path, target_group, device, queue, host);
        }
        if let Some(slot_id) = actions.switch_open_scene {
            if let Some(idx) = self.scene_workspace.find_by_id(slot_id) {
                match self
                    .scene_workspace
                    .activate_index(idx, device, queue, host)
                {
                    Ok(name) => {
                        self.reset_scene_state();
                        host.status_message = format!("Switched to scene '{name}'");
                    }
                    Err(e) => host.status_message = e,
                }
            }
        }
        if let Some(slot_id) = actions.close_open_scene {
            match self
                .scene_workspace
                .close_slot_by_id(slot_id, device, queue, host)
            {
                Ok(changed) => {
                    if changed {
                        self.reset_scene_state();
                    }
                    host.status_message = "Closed scene".to_string();
                }
                Err(e) => host.status_message = e,
            }
        }
        if let Some(keep_id) = actions.close_other_open_scenes {
            if let Some((dirty_id, dirty_name)) = self
                .scene_workspace
                .first_dirty_other_slot(keep_id, &host.bus)
            {
                self.scene_list_ui.pending_confirm =
                    Some(PendingSceneTransition::CloseOtherOpenScenes {
                        keep_id,
                        dirty_id,
                        dirty_name,
                    });
            } else {
                match self
                    .scene_workspace
                    .close_other_slots(keep_id, device, queue, host)
                {
                    Ok(changed) => {
                        if changed {
                            self.reset_scene_state();
                        }
                        host.status_message = "Closed other open scenes".to_string();
                    }
                    Err(e) => host.status_message = e,
                }
            }
        }
        if let Some(path) = actions.open_scene_path {
            self.open_scene_from_path(&path, actions.open_scene_replace, device, queue, host);
        }
        if let Some(uri) = actions.open_scene_uri {
            self.open_scene_from_uri(&uri, actions.open_scene_replace, device, queue, host);
        }
        if let Some(preset_id) = actions.load_preset {
            self.open_scene_from_preset(&preset_id, actions.open_scene_replace, device, queue, host);
        }
        if actions.save_current_scene {
            let _ = self.quick_save_active_scene(host);
        }
        if let Some(path) = actions.save_scene_as_ron {
            let _ = self.save_active_scene_to_path(host, &path, false);
        }
        if actions.revert_current_scene {
            self.revert_active_scene_from_disk(device, queue, host);
        }
        if actions.close_current_scene {
            if let Some(id) = self.scene_workspace.active_slot().map(|s| s.id) {
                match self
                    .scene_workspace
                    .close_slot_by_id(id, device, queue, host)
                {
                    Ok(changed) => {
                        if changed {
                            self.reset_scene_state();
                        }
                        host.status_message = "Closed scene".to_string();
                    }
                    Err(e) => host.status_message = e,
                }
            }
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
            if let EngineCommand::LoadPreset { ref name } = cmd {
                self.open_scene_from_preset(name, false, device, queue, host);
                continue;
            }
            let auto_select =
                matches!(cmd, EngineCommand::SpawnEntity { .. }) && !out.suppress_spawn_auto_select;
            let resets_scene = matches!(
                cmd,
                EngineCommand::LoadPreset { .. }
                    | EngineCommand::LoadSceneDoc { .. }
                    | EngineCommand::PcgCompileWorld {
                        replace_world: true,
                        ..
                    }
            );
            let starting_play = matches!(
                cmd,
                EngineCommand::SetSimControl {
                    control: SimControl::Play,
                }
            );
            let stopping_play = matches!(
                cmd,
                EngineCommand::SetSimControl {
                    control: SimControl::Stop,
                }
            );
            let entering_play = matches!(
                cmd,
                EngineCommand::SetSimControl {
                    control: SimControl::Play | SimControl::Pause,
                } | EngineCommand::StepSim { .. }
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
                    } else if entering_play {
                        self.viewport_tools.reset_transient();
                        self.splat_paint.end_stroke();
                        self.terrain_brush.mode = TerrainBrushMode::Off;
                        self.terrain_brush.end_stroke();
                        self.chem_brush.end_stroke();
                        if self.destruct_tool.mode == DestructToolMode::Carve {
                            self.destruct_tool.mode = DestructToolMode::Blast;
                        }
                        if starting_play {
                            if self.runtime_view.maximize_on_play
                                && self.runtime_view.saved_dock_before_maximize.is_none()
                            {
                                self.runtime_view.saved_dock_before_maximize =
                                    Some(self.dock_state.clone());
                                self.dock_state = DockState::new(vec![EditorTab::Runtime]);
                            } else if self.runtime_view.auto_focus_on_play {
                                focus_or_open_tab(&mut self.dock_state, EditorTab::Runtime);
                            }
                            self.runtime_view.focused = true;
                        }
                    } else if stopping_play {
                        if let Some(saved) = self.runtime_view.saved_dock_before_maximize.take() {
                            self.dock_state = saved;
                        }
                        if self.runtime_view.return_to_scene_on_stop {
                            focus_or_open_tab(&mut self.dock_state, EditorTab::Viewport);
                        }
                        self.runtime_view.focused = false;
                        self.runtime_view.dragging_inside = false;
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

        // Dispatch deferred Runtime GM Console actions (teleport / timeScale / CVar / reload)
        dispatch_gm_actions(
            out.gm_actions,
            &mut self.gm_console,
            &mut self.gizmos,
            host,
            device,
            queue,
        );

        if let Some((u, v)) = out.pick_scene_uv {
            let pick = host.renderer.pick_virtual_uv_for(
                engine_render::ViewportId::Primary,
                device,
                queue,
                u,
                v,
                Some(host.scene_epoch),
            );
            if pick.hit {
                if let Some(ent) =
                    resolve_picked_entity(host.active_world(), pick.entity_id, pick.kind_id)
                {
                    self.selected_entity = Some(ent.id);
                    host.status_message = format!(
                        "Picked '{}' (Entity #{}, kind={}, depth={:.2})",
                        ent.name, ent.id.0, pick.kind_id, pick.linear_depth
                    );
                }
            }
        } else if let Some((vx, vy)) = out.pick_virtual_px {
            let pick = host.renderer.pick_virtual_pixel_for(
                engine_render::ViewportId::Primary,
                device,
                queue,
                vx,
                vy,
                Some(host.scene_epoch),
            );
            if pick.hit {
                if let Some(ent) =
                    resolve_picked_entity(host.active_world(), pick.entity_id, pick.kind_id)
                {
                    self.selected_entity = Some(ent.id);
                    host.status_message = format!(
                        "Picked '{}' (Entity #{}, kind={}, depth={:.2})",
                        ent.name, ent.id.0, pick.kind_id, pick.linear_depth
                    );
                }
            }
        }

        if let Some(path) = out.open_file {
            self.open_scene_from_path(&path, false, device, queue, host);
        }
        if let Some(confirmed) = out.confirmed_import {
            let mut import_path = confirmed.path.clone();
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
                    host.status_message = format!(
                        "Imported {} '{}' ({} splats, Entity #{})",
                        fmt.label(),
                        name,
                        count,
                        eid.0
                    );
                }
                Err(err) => {
                    host.status_message = err;
                }
            }
        }
        if let Some(uri) = self.inspector_ui.pending_reimport_uri.take() {
            if let Err(err) = host.reimport_asset_uri(device, queue, &uri) {
                host.status_message = format!("Re-import error: {err}");
            }
        }
        if let Some(eid) = self.inspector_ui.pending_reload_destruct_asset.take() {
            if let Err(err) = host.reload_destructible_voxel_asset(device, queue, eid) {
                host.status_message = format!("Voxel reload error: {err}");
            }
        }
        if let Some(eid) = self.inspector_ui.pending_bake_destruct_inline.take() {
            if let Err(err) = host.bake_destructible_voxel_inline(device, queue, eid) {
                host.status_message = format!("Voxel inline bake error: {err}");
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
                    host.status_message = format!(
                        "Export error: unrecognized extension for '{}' (use .glb, .gltf, .spz, .compressed.ply, .ply, .splat, .obj, .vox, or .bin)",
                        path.display()
                    );
                }
            }
        }
        if let Some(msg) = out.status_message_override {
            host.status_message = msg;
        }
        if let Some(path) = out.save_ron {
            let _ = self.save_active_scene_to_path(host, &path, false);
        }
        if let Some(path) = out.save_json {
            let _ = self.save_active_scene_to_path(host, &path, true);
        }
        if let Some(path) = out.export_png_native {
            match host.renderer.export_png(device, queue, &path, 1) {
                Ok((w, h)) => {
                    host.status_message =
                        format!("Exported 1:1 PNG ({w}x{h}) -> {}", path.display());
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
                    host.status_message =
                        format!("Exported upscaled PNG ({w}x{h}) -> {}", path.display());
                }
                Err(e) => host.status_message = e,
            }
        }
        if let Some(path) = out.export_chem_heatmap {
            let world = host.active_world();
            let export_res: Result<(u32, u32), String> = (|| {
                let cid = find_active_chemistry_entity(world)
                    .ok_or_else(|| "No active EnvironmentFieldComp entity in scene".to_string())?;
                let e = world
                    .hecs_entity(cid)
                    .ok_or_else(|| format!("Entity {} not found", cid.0))?;
                let ef = world
                    .ecs
                    .get::<&EnvironmentFieldComp>(e)
                    .map_err(|_| format!("Entity {} has no EnvironmentFieldComp", cid.0))?;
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
                    host.status_message =
                        format!("Exported Chemistry Heatmap ({w}x{h}) -> {}", path.display());
                }
                Err(e) => host.status_message = e,
            }
        }
        if out.quick_save_scene {
            let _ = self.quick_save_active_scene(host);
        }
        self.handle_scene_list_actions(out.scene_list_actions, device, queue, host);
        if let Some((eid, out_path)) = out.save_prefab {
            if let Some(bp) = host.state.world.export_blueprint(eid) {
                match save_entity_as_prefab(&bp, &out_path) {
                    Ok(()) => {
                        self.content_browser.dirty_rescan = true;
                        host.status_message = format!(
                            "Saved Prefab '{}' -> {}",
                            bp.name,
                            out_path.display()
                        );
                    }
                    Err(e) => host.status_message = e,
                }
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
                        host.status_message = format!("Created CSG {op:?} Group (#{}) from {} entities", gid.0, ids.len());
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
                    host.status_message = format!("Freeze skipped: '{}' has 0 splats", bp.name);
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
                            host.status_message = format!(
                                "Frozen '{}' -> {} ({} splats, {:.1} KB)",
                                bp.name,
                                uri,
                                stats.splat_count,
                                stats.file_bytes as f32 / 1024.0
                            );
                        }
                        Err(e) => host.status_message = format!("Freeze to .spxg2 failed: {e}"),
                    }
                }
            }
        }
        if let Some((uri, drop_pos)) = out.spawn_prefab_at {
            match host
                .project
                .vfs
                .read_res_string(&uri)
                .and_then(|s| ron::from_str::<EntityBlueprint>(&s).map_err(|e| e.to_string()))
            {
                Ok(mut bp) => {
                    bp.id = None;
                    bp.transform.pos = drop_pos;
                    match host.execute_command(
                        device,
                        queue,
                        CommandSource::Ui,
                        EngineCommand::SpawnEntity { blueprint: bp },
                        None,
                    ) {
                        Ok(rec) => {
                            if let Some(ent) = rec.affected_entity {
                                self.selected_entity = Some(ent);
                            }
                            host.status_message = format!("Dropped Prefab {uri}: {}", rec.message);
                        }
                        Err(e) => host.status_message = format!("Drop Prefab {uri} failed: {e}"),
                    }
                }
                Err(e) => host.status_message = format!("Failed loading Prefab {uri}: {e}"),
            }
        }
        if out.init_export_presets {
            if let Some(root) = host.project.vfs.project_root() {
                let target_path = root.join(EXPORT_PRESETS_FILENAME);
                let doc = ExportPresetsFile::default();
                match doc.save_ron(&target_path) {
                    Ok(()) => {
                        self.content_browser.dirty_rescan = true;
                        host.status_message =
                            format!("Initialized {}", target_path.display());
                    }
                    Err(e) => host.status_message = format!("Failed writing export_presets.ron: {e}"),
                }
            } else {
                host.status_message =
                    "Cannot initialize export_presets.ron in a read-only .splaxpak project".into();
            }
        }
        if let Some(target) = out.run_build_target {
            let root = host.project.vfs.project_root().map(Path::to_path_buf);
            spawn_background_splax_build(root, target.clone());
            host.status_message =
                format!("Started `splax build --target {target}` (see Output Log)...");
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
                Err(e) => host.status_message = format!("Script reload failed: {e}"),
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
                        host.status_message =
                            "Regenerated .splax/types/splax.d.luau & .luaurc".into();
                    }
                    Err(e) => host.status_message = format!("Failed writing Luau stubs: {e}"),
                }
            } else {
                host.status_message =
                    "Cannot write Luau stubs into a read-only .splaxpak project".into();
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
                    host.status_message = format!("Auditioning {uri}");
                }
                Err(e) => {
                    host.status_message = format!("Audio preview failed for {uri}: {e}");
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
                        host.status_message = format!("Saved res://{rel_path}");
                    }
                    Err(e) => {
                        host.status_message = format!("Failed saving res://{rel_path}: {e}");
                    }
                }
            } else {
                host.status_message = "Cannot save in read-only .splaxpak project".into();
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
                host.status_message = format!("Imported {} '{}' ({} splats)", fmt.label(), name, count);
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
                host.status_message = format!("Spawned 2.5D Sprite from {uri}");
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
                host.status_message = format!("Spawned AudioSource for {uri}");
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
                host.status_message = format!("Spawned VFX Emitter for {uri}");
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
                host.status_message = format!("Spawned Sequencer for {uri}");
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
                host.status_message = format!("Attached {uri} to Entity #{}", eid.0);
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

        if let Some(uri) = self.project_ui.pending_load_scene_uri.take() {
            self.open_scene_from_uri(&uri, false, device, queue, host);
        }
        let switching_project = self.project_ui.pending_open_project.is_some();
        if apply_project_actions(device, queue, host, &mut self.project_ui) {
            if switching_project {
                self.scene_workspace = SceneWorkspaceManager::new();
                self.scene_list_ui.dirty_rescan = true;
            }
            self.reset_scene_state();
            self.project_3c_config.invalidate();
            self.content_browser.dirty_rescan = true;
            self.layout_ui.invalidate_for_project_switch();
            self.load_project_layout(host.project.vfs.project_root());
            self.asset_preview.invalidate_all();
        }
        dispatch_character_3c_actions(
            out.character_3c_actions,
            host,
            device,
            queue,
            &mut self.character_3c,
            &mut self.project_3c_config,
            &mut self.selected_entity,
        );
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
    if let Some(msg) = actions.status_message {
        out.status_message_override = Some(msg);
    }
}

struct StudioTabViewer<'a> {
    host: &'a mut EngineHost,
    viewport: &'a EditorViewport,
    runtime_viewport: &'a EditorViewport,
    runtime_view: &'a mut RuntimeViewState,
    selected_entity: &'a mut Option<EntityId>,
    play_tool: PlayTool,
    viewport_tool_tab: &'a mut ViewportToolTab,
    gizmos: &'a mut GizmoSystem,
    saved_gizmo_visibility: &'a mut Option<GizmoVisibility>,
    gm_console: &'a mut GmConsoleState,
    splat_paint: &'a mut SplatPaintToolState,
    terrain_brush: &'a mut TerrainBrushUiState,
    chem_brush: &'a mut ChemBrushState,
    destruct_tool: &'a mut DestructToolState,
    inspector_ui: &'a mut InspectorUiState,
    outliner_ui: &'a mut OutlinerUiState,
    place_actors_ui: &'a mut PlaceActorsUiState,
    scene_list_ui: &'a mut SceneListUiState,
    open_scenes: &'a [OpenSceneSummary],
    active_dirty: bool,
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
    character_3c: &'a mut Character3CPanelState,
    project_3c_config: &'a mut Project3CConfigStore,
    debug_panel_ui: &'a mut DebugPanelUiState,
    env_panel_ui: &'a mut EnvironmentPanelState,
    post_panel_ui: &'a mut PostProcessPanelState,
    project_ui: &'a mut ProjectUiState,
    viewport_tools: &'a mut ViewportToolsPlugin,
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
            EditorTab::SceneList => {
                draw_scene_list_panel(
                    ui,
                    self.host,
                    self.open_scenes,
                    self.active_dirty,
                    self.scene_list_ui,
                    &mut self.out.scene_list_actions,
                );
            }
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
            EditorTab::Character3CTool => {
                draw_character_3c_panel(
                    ui,
                    self.host,
                    self.character_3c,
                    self.project_3c_config,
                    *self.selected_entity,
                    &mut self.out.character_3c_actions,
                );
            }
            EditorTab::ContentBrowser => self.ui_content_browser(ui),
        }
    }

    fn closeable(&mut self, tab: &mut Self::Tab) -> bool {
        tab.closeable()
    }
}

impl StudioTabViewer<'_> {
    fn ui_viewport(&mut self, ui: &mut egui::Ui) {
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
                        t("shell.vp.ortho") /* Ortho */,
                    ),
                )
                .on_hover_text(t("shell.vp.ortho_tip") /* Editor Viewport free camera: Isometric Orthographic projection */)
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
                        t("shell.vp.persp") /* Persp */,
                    ),
                )
                .on_hover_text(t("shell.vp.persp_tip") /* Editor Viewport free camera: Perspective projection */)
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
                .add_enabled(
                    free_cam_enabled,
                    egui::Button::new(t("shell.vp.frame") /* Frame */),
                )
                .on_hover_text(t("shell.vp.frame_tip") /* Frame the Editor Viewport free camera to scene bounds (F) */)
                .clicked()
            {
                self.out.commands.push((EngineCommand::FrameCamera, None));
            }
            ui.add_enabled_ui(free_cam_enabled, |ui| {
                ui.menu_button(t("shell.vp.cam_menu") /* Cam ▾ */, |ui| {
                    ui.set_min_width(210.0);
                    ui.strong(t("shell.vp.view_presets") /* View Presets */);
                    ui.horizontal_wrapped(|ui| {
                        for (label, preset) in [
                            (t("shell.vp.iso") /* Iso */, CameraPreset::Isometric),
                            (t("shell.vp.persp") /* Persp */, CameraPreset::Perspective),
                            (t("enum.camera_preset.front") /* Front */, CameraPreset::Front),
                            (t("enum.camera_preset.top") /* Top */, CameraPreset::Top),
                            (t("enum.camera_preset.side") /* Side */, CameraPreset::Side),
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
                                        .text(t("shell.vp.fov_y_deg") /* FOV Y ° */),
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
                                    egui::Slider::new(&mut hh, 0.3..=40.0)
                                        .logarithmic(true)
                                        .text(t("shell.vp.ortho_half_h") /* Ortho Half-H */),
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
                                .checkbox(&mut snap, t("shell.vp.pixel_grid_snap") /* Pixel Grid Snap */)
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
                        .checkbox(&mut tt, t("shell.vp.auto_turntable") /* Auto Turntable */)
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
                                    .text(t("shell.vp.turntable_speed") /* Turntable Speed */),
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
                (Some(cid), Some(name)) => tf(
                    "shell.vp.preview_game_cam_tip",
                    &[("id", &cid.0), ("name", &name)],
                ) /* Preview scene Camera entity #{id} '{name}' in Viewport */,
                _ => (t("shell.vp.no_game_cam_tip") /* No active CameraComp entity in scene (add Camera via + Add) */).to_string(),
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
                    t("shell.vp.game_cam") /* Game Cam */,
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
                        active_cam_name.as_deref().unwrap_or("Camera")
                    );
                    if ui
                        .small_button(egui::RichText::new(badge).color(theme::PAUSE_AMBER))
                        .on_hover_text(t("shell.vp.game_cam_locked_tip") /* Viewport orbit locked to Game Camera. Click to select Camera in Details. */)
                        .clicked()
                    {
                        *self.selected_entity = Some(cid);
                        self.out.focus_tab = Some(EditorTab::Inspector);
                    }
                }
            }

            ui.separator();

            // Viewport Editor Mode selector (relocated from Main Toolbar)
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

            ui.separator();

            // W / E / R Transform Gizmo Mode (crisp vector icons) + World/Local Space + Grid/Angle Snap
            for (mode, icon, short, tip) in [
                (
                    GizmoMode::Translate,
                    IconKind::GizmoMove,
                    "W",
                    t("shell.vp.gizmo_w_tip") /* Translate Gizmo (W) — XYZ axes + XY/XZ/YZ planes */,
                ),
                (
                    GizmoMode::Rotate,
                    IconKind::GizmoRotate,
                    "E",
                    t("shell.vp.gizmo_e_tip") /* Rotate Gizmo (E) — XYZ rings + angle arc */,
                ),
                (
                    GizmoMode::Scale,
                    IconKind::GizmoScale,
                    "R",
                    t("shell.vp.gizmo_r_tip") /* Scale Gizmo (R) — XYZ handles + uniform center */,
                ),
            ] {
                let active = self.gizmos.mode == mode;
                if icons::icon_label_button(
                    ui,
                    icon,
                    if active {
                        theme::ACCENT_BLUE
                    } else {
                        theme::TEXT_SECONDARY
                    },
                    short,
                    active,
                )
                .on_hover_text(tip)
                .clicked()
                {
                    self.gizmos.mode = mode;
                }
            }
            if ui
                .button(self.gizmos.space.label())
                .on_hover_text(t("shell.vp.gizmo_space_tip") /* Toggle Transform Gizmo Space: World / Local (X) */)
                .clicked()
            {
                self.gizmos.space = self.gizmos.space.toggle();
            }
            if icons::icon_label_button(
                ui,
                IconKind::Magnet,
                if self.gizmos.snap.enabled {
                    theme::ACCENT_BLUE
                } else {
                    theme::TEXT_SECONDARY
                },
                t("shell.vp.snap") /* Snap */,
                self.gizmos.snap.enabled,
            )
            .on_hover_text(tf(
                "shell.vp.snap_tip",
                &[
                    ("grid", &format!("{:.2}", self.gizmos.snap.grid_step)),
                    ("angle", &format!("{:.0}", self.gizmos.snap.angle_step_deg)),
                    ("scale", &format!("{:.2}", self.gizmos.snap.scale_step)),
                ],
            ) /* Toggle Grid ({grid}m) / Angle ({angle}°) / Scale ({scale}) Snap (or hold Ctrl while dragging) */)
            .clicked()
            {
                self.gizmos.snap.enabled = !self.gizmos.snap.enabled;
            }

            ui.separator();

            let is_playing_bar = self.host.mode.is_playing();
            self.gizmos.draw_gizmos_dropdown_ui(
                ui,
                is_playing_bar,
                self.saved_gizmo_visibility,
                &mut self.host.debug_cvars,
            );

            if is_playing_bar {
                if ui
                    .toggle_value(&mut self.gm_console.open, "GM (~)")
                    .on_hover_text(
                        t("shell.vp.gm_console_tip") /* Toggle Runtime GM Command Console (~) with autocomplete, CVar passthrough & showGizmos */,
                    )
                    .changed()
                    && self.gm_console.open
                {
                    self.gm_console.focus_input_next_frame = true;
                }
            } else {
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
                    t("shell.vp.game_view") /* Game View */,
                    game_view_on,
                )
                .on_hover_text(t("shell.vp.game_view_tip") /* Toggle Game View — Hide/Show all Viewport Gizmos (G) */)
                .clicked()
                {
                    if let Some(prev) = self.saved_gizmo_visibility.take() {
                        self.gizmos.visibility = prev;
                    } else {
                        *self.saved_gizmo_visibility = Some(self.gizmos.visibility);
                        self.gizmos.visibility = GizmoVisibility::Off;
                    }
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
                            ui.weak(t("shell.terrain_sculpting_available_in_edit") /* Terrain sculpting is available in Edit mode. */);
                        } else {
                            ui.weak(t("shell.select_active_terrain_entity_in") /* Select an active Terrain entity in Outliner to sculpt. */);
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
        self.out.scene_visible = true;
        self.out.desired_viewport_size = Some((phys_w, phys_h));
        let eff_scale = self.host.state.settings.effective_pixel_scale();
        let scene_vsize = ((phys_w / eff_scale).max(32), (phys_h / eff_scale).max(32));

        let img = egui::Image::new((self.viewport.texture_id, avail))
            .sense(egui::Sense::click_and_drag());
        let resp = ui.add(img);
        self.out.viewport_hovered = resp.hovered();
        if resp.clicked() || resp.drag_started() {
            self.runtime_view.focused = false;
            self.runtime_view.dragging_inside = false;
        }
        if self.out.viewport_rect_px.is_none() {
            self.out.viewport_rect_px = Some([
                resp.rect.min.x * ppp,
                resp.rect.min.y * ppp,
                resp.rect.max.x * ppp,
                resp.rect.max.y * ppp,
            ]);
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
            && !self.viewport_tools.is_modal_active()
            && !splat_paint_active
            && !terrain_brush_active
            && !chem_brush_active
            && !destruct_tool_active;
        let previewing_game_cam = !is_playing && self.host.preview_game_camera && active_cam_id.is_some();
        let eff_cam = self.host.editor_camera();
        let empty_preview = HashMap::new();
        let preview_bones = if is_playing {
            &empty_preview
        } else {
            &self.host.edit_anim_preview_bones
        };
        let gizmo_res = if is_playing {
            // Play-mode Unity-style Runtime 3D Gizmo overlay (isolated from Edit gizmos)
            self.gizmos.draw_runtime_overlay(
                ui,
                resp.rect,
                &eff_cam,
                scene_vsize,
                self.host.active_world(),
                *self.selected_entity,
                if previewing_game_cam { active_cam_id } else { None },
                &self.host.debug_draw,
                &self.host.debug_cvars,
            );
            if self.gm_console.open {
                draw_gm_console_overlay(
                    ui.ctx(),
                    resp.rect,
                    self.gm_console,
                    self.gizmos,
                    self.host,
                    *self.selected_entity,
                    &mut self.out.gm_actions,
                );
                self.out.gm_overlay_drawn = true;
            }
            GizmoFrameResult {
                consumed_pointer: self.gm_console.open,
            }
        } else {
            let res = self.gizmos.draw_and_interact(
                ui,
                resp.rect,
                &eff_cam,
                scene_vsize,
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
                scene_vsize,
                &self.host.debug_draw,
            );
            res
        };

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

        let vt_out = self.viewport_tools.draw_and_interact(
            ui,
            resp.rect,
            &resp,
            &eff_cam,
            self.host.renderer.virtual_size(),
            self.host,
            *self.selected_entity,
            previewing_game_cam,
            self.gizmos,
            &mut self.out.commands,
        );
        if vt_out.request_select_gizmo_tab {
            *self.viewport_tool_tab = ViewportToolTab::SelectGizmo;
            self.terrain_brush.mode = TerrainBrushMode::Off;
            self.terrain_brush.end_stroke();
            self.chem_brush.active = false;
            self.chem_brush.end_stroke();
            self.destruct_tool.mode = DestructToolMode::Off;
        }
        if vt_out.suppress_spawn_auto_select {
            self.out.suppress_spawn_auto_select = true;
        }
        if let Some(msg) = vt_out.status_message {
            self.out.status_message_override = Some(msg);
        }
        let vt_modal = self.viewport_tools.is_modal_active();
        let splat_paint_active = splat_paint_active && !vt_modal;
        let terrain_brush_active = terrain_brush_active && !vt_modal;
        let chem_brush_active = chem_brush_active && !vt_modal;
        let destruct_tool_active = destruct_tool_active && !vt_modal;

        let splat_paint_res = if splat_paint_active {
            interact_and_draw_splat_paint(
                ui,
                resp.rect,
                &resp,
                &eff_cam,
                scene_vsize,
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
                    scene_vsize,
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
                scene_vsize,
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
                scene_vsize,
                self.host.active_world(),
                is_playing,
                self.destruct_tool,
                &mut self.out.commands,
            )
        } else {
            DestructInteractionOut::default()
        };

        // Drag consumption suppresses LMB orbit only for active drag-sculpt/paint tools & gizmos.
        // DestructTool & Decal/Eyedropper act on click only so LMB drag continues orbiting smoothly!
        let drag_consumed = debug_overlay_consumed
            || vt_out.consumed_pointer
            || gizmo_res.consumed_pointer
            || splat_paint_res.consumed_drag
            || (splat_paint_active && self.splat_paint.sub_tool == SplatPaintSubTool::Brush)
            || brush_consumed
            || terrain_brush_active
            || chem_consumed
            || chem_brush_active;
        let click_consumed = drag_consumed
            || vt_out.active_fly
            || vt_out.consumed_click
            || vt_modal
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
            && ((!vt_out.consumed_rmb_look && resp.dragged_by(egui::PointerButton::Secondary))
                || resp.dragged_by(egui::PointerButton::Middle))
        {
            let d = resp.drag_delta();
            self.host.state.camera.pan(d.x, d.y, avail.y.max(1.0));
        }

        if !previewing_game_cam && !vt_out.consumed_scroll && resp.hovered() {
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
                    // Emit normalized UV so picking maps directly to rendered RT5 extent even under FSR2.
                    self.out.pick_scene_uv = Some((u, v));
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
                    let drop_hint = match kind {
                        crate::content_browser::AssetKind::Prefab => format!("Drop to Spawn Prefab: {drag_uri}"),
                        crate::content_browser::AssetKind::Mesh3D => format!("Drop to Import 3D Asset: {drag_uri}"),
                        crate::content_browser::AssetKind::Scene => format!("Drop to Open Scene: {drag_uri}"),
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
                                let mut drop_pos = [0.0f32, 0.5, 0.0];
                                if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                                    let u = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                                    let v = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                                    let aspect = rect.width() / rect.height().max(1.0);
                                    let (ro, rd) = self.host.state.camera.screen_uv_ray(u, v, aspect);
                                    if rd.y.abs() > 1e-4 {
                                        let t = (-ro.y / rd.y).clamp(0.5, 25.0);
                                        let hit = ro + rd * t;
                                        drop_pos = [hit.x, hit.y.max(0.0), hit.z];
                                    }
                                }
                                self.out.spawn_prefab_at = Some((drag_uri, drop_pos));
                            }
                            crate::content_browser::AssetKind::Mesh3D => {
                                if let Some(root) = self.host.project.vfs.project_root() {
                                    let rel = drag_uri.strip_prefix("res://").unwrap_or(&drag_uri);
                                    self.out.import_3d_asset = Some(root.join(rel));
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

            // ── Drag-and-Drop from Place Actors into 3D Viewport (raycast surface-snapped) ──
            let grid_snap = self.gizmos.snap.enabled.then_some(self.gizmos.snap.grid_step);
            if let Some(msg) = handle_viewport_template_drop(
                ui,
                resp.rect,
                self.host,
                *self.selected_entity,
                self.place_actors_ui,
                &mut self.viewport_tools.level_tools,
                grid_snap,
                self.host.renderer.virtual_size(),
                &mut self.out.commands,
            ) {
                self.out.status_message_override = Some(msg);
            }
        }
    }

    fn ui_runtime(&mut self, ui: &mut egui::Ui) {
        let is_playing = self.host.mode.is_playing();
        let is_paused = matches!(
            self.host.mode,
            engine_runtime::host::EngineMode::Play { paused: true }
        );
        let has_play_cam = self.host.has_play_camera();
        let play_cam_name = self.host.active_play_camera_name();

        // Compact single-row RunTime Header Bar (Play/Pause/Step/Stop, Aspect, Max on Play, Mute, Stats, Play Cam badge)
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;

            // Transport controls
            if !is_playing {
                if icons::icon_label_button(
                    ui,
                    IconKind::Play,
                    theme::PLAY_GREEN,
                    t("toolbar.play") /* Play */,
                    false,
                )
                .on_hover_text(t("shell.runtime.play_tip") /* Enter Play Mode in RunTime window (F5) */)
                .clicked()
                {
                    self.out.commands.push((
                        EngineCommand::SetSimControl {
                            control: SimControl::Play,
                        },
                        None,
                    ));
                }
            } else {
                let pause_label = if is_paused {
                    t("shell.runtime.resume") /* Resume */
                } else {
                    t("toolbar.pause") /* Pause */
                };
                let pause_icon = if is_paused {
                    IconKind::Play
                } else {
                    IconKind::Pause
                };
                if icons::icon_label_button(
                    ui,
                    pause_icon,
                    theme::PAUSE_AMBER,
                    pause_label,
                    is_paused,
                )
                .on_hover_text(t("shell.runtime.pause_tip") /* Pause / Resume simulation */)
                .clicked()
                {
                    self.out.commands.push((
                        EngineCommand::SetSimControl {
                            control: SimControl::Pause,
                        },
                        None,
                    ));
                }
                if icons::icon_label_button(
                    ui,
                    IconKind::Step,
                    theme::ACCENT_BLUE,
                    t("toolbar.step") /* Step */,
                    false,
                )
                .on_hover_text(t("shell.runtime.step_tip") /* Advance simulation by 1 deterministic fixed tick */)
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
                if icons::icon_label_button(
                    ui,
                    IconKind::Stop,
                    theme::ERROR_RED,
                    t("toolbar.stop") /* Stop */,
                    false,
                )
                .on_hover_text(t("shell.runtime.stop_tip") /* Stop Play Mode and restore Edit world (F5) */)
                .clicked()
                {
                    self.out.commands.push((
                        EngineCommand::SetSimControl {
                            control: SimControl::Stop,
                        },
                        None,
                    ));
                }
            }

            ui.separator();

            // Aspect Ratio Preset selector
            egui::ComboBox::from_id_salt("runtime_aspect_preset")
                .width(105.0)
                .selected_text(self.runtime_view.aspect_preset.label())
                .show_ui(ui, |ui| {
                    for &preset in RuntimeAspectPreset::ALL {
                        ui.selectable_value(
                            &mut self.runtime_view.aspect_preset,
                            preset,
                            preset.label(),
                        );
                    }
                });

            ui.toggle_value(
                &mut self.runtime_view.maximize_on_play,
                t("shell.runtime.max_on_play") /* Max on Play */,
            )
            .on_hover_text(t("shell.runtime.max_on_play_tip") /* Temporarily maximize RunTime tab while playing and restore layout on Stop */);

            if ui
                .selectable_label(
                    self.runtime_view.mute_audio,
                    t("shell.runtime.mute") /* Mute */,
                )
                .on_hover_text(t("shell.runtime.mute_tip") /* Mute / Unmute Master audio bus */)
                .clicked()
            {
                self.runtime_view.mute_audio = !self.runtime_view.mute_audio;
                self.out.commands.push((
                    EngineCommand::AudioBusSet {
                        bus: "Master".to_string(),
                        volume_db: None,
                        mute: Some(self.runtime_view.mute_audio),
                        solo: None,
                        bypass_fx: None,
                    },
                    None,
                ));
            }

            ui.toggle_value(
                &mut self.runtime_view.show_stats,
                t("shell.runtime.stats") /* Stats */,
            )
            .on_hover_text(t("shell.runtime.stats_tip") /* Show compact RunTime FPS & resolution overlay */);

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let badge_color = if has_play_cam {
                    theme::PLAY_GREEN
                } else {
                    theme::PAUSE_AMBER
                };
                let focus_tag = if is_playing && self.runtime_view.focused {
                    t("shell.runtime.input_active") /*  [Input Active] */
                } else if is_playing {
                    t("shell.runtime.click_to_focus") /*  [Click to Focus] */
                } else {
                    ""
                };
                ui.label(
                    egui::RichText::new(tf(
                        "shell.runtime.play_cam_badge",
                        &[("cam", &play_cam_name), ("focus", &focus_tag)],
                    ) /* Play Cam: {cam}{focus} */)
                    .size(11.0)
                    .color(badge_color),
                );
            });
        });

        ui.separator();

        // Outer viewport container + centered letterbox rect
        let outer_avail = ui.available_size();
        let (outer_rect, _) = ui.allocate_exact_size(
            egui::vec2(outer_avail.x.max(1.0), outer_avail.y.max(1.0)),
            egui::Sense::hover(),
        );
        ui.painter().rect_filled(outer_rect, 0.0, theme::BG_VOID);

        let content_rect = self.runtime_view.aspect_preset.fit_rect(outer_rect);
        let ppp = ui.ctx().pixels_per_point();
        let phys_w = (content_rect.width() * ppp).round().max(64.0) as u32;
        let phys_h = (content_rect.height() * ppp).round().max(64.0) as u32;
        self.out.runtime_visible = true;
        self.out.desired_runtime_size = Some((phys_w, phys_h));

        let img = egui::Image::new((self.runtime_viewport.texture_id, content_rect.size()))
            .sense(egui::Sense::click_and_drag());
        let resp = ui.put(content_rect, img);
        self.out.runtime_hovered = resp.hovered();
        self.out.viewport_rect_px = Some([
            resp.rect.min.x * ppp,
            resp.rect.min.y * ppp,
            resp.rect.max.x * ppp,
            resp.rect.max.y * ppp,
        ]);

        // Subtle focus highlight border during Play mode when RunTime owns gameplay input
        if is_playing && self.runtime_view.focused {
            ui.painter().rect_stroke(
                resp.rect,
                0.0,
                egui::Stroke::new(1.5, theme::PLAY_GREEN),
                egui::StrokeKind::Inside,
            );
        }

        // Focus / blur + physical letterbox-local HUD pointer forwarding
        let (any_pressed, any_down, ptr_pos, btn_l, btn_r, btn_m) = ui.input(|i| {
            (
                i.pointer.any_pressed(),
                i.pointer.any_down(),
                i.pointer.hover_pos().or(i.pointer.interact_pos()),
                i.pointer.primary_down(),
                i.pointer.secondary_down(),
                i.pointer.middle_down(),
            )
        });
        let ptr_in_rect = ptr_pos.is_some_and(|p| resp.rect.contains(p));

        if any_pressed {
            if ptr_in_rect {
                self.runtime_view.focused = true;
                self.runtime_view.dragging_inside = true;
            } else {
                // Clicking outside RunTime immediately blurs it and releases held inputs
                self.runtime_view.focused = false;
                self.runtime_view.dragging_inside = false;
                self.host.input.clear_all();
                self.host.enhanced_input.raw.clear_all();
            }
        }
        if !any_down {
            if self.runtime_view.dragging_inside && !ptr_in_rect {
                self.host.input.set_mouse_button(0, false);
                self.host.input.set_mouse_button(1, false);
                self.host.input.set_mouse_button(2, false);
                self.host.enhanced_input.raw.set_mouse_button(0, false);
                self.host.enhanced_input.raw.set_mouse_button(1, false);
                self.host.enhanced_input.raw.set_mouse_button(2, false);
            }
            self.runtime_view.dragging_inside = false;
        }

        if is_playing && self.runtime_view.focused && (ptr_in_rect || self.runtime_view.dragging_inside)
        {
            if let Some(pos) = ptr_pos {
                let lx = ((pos.x - resp.rect.min.x) * ppp).clamp(0.0, phys_w as f32);
                let ly = ((pos.y - resp.rect.min.y) * ppp).clamp(0.0, phys_h as f32);
                self.host.input.set_mouse_pos(lx, ly);
            }
            let forward_buttons = ptr_in_rect || self.runtime_view.dragging_inside;
            let l = forward_buttons && btn_l;
            let r = forward_buttons && btn_r;
            let m = forward_buttons && btn_m;
            self.host.input.set_mouse_button(0, l);
            self.host.input.set_mouse_button(1, r);
            self.host.input.set_mouse_button(2, m);
            self.host.enhanced_input.raw.set_mouse_button(0, l);
            self.host.enhanced_input.raw.set_mouse_button(1, r);
            self.host.enhanced_input.raw.set_mouse_button(2, m);
        } else if is_playing {
            self.host.input.set_mouse_button(0, false);
            self.host.input.set_mouse_button(1, false);
            self.host.input.set_mouse_button(2, false);
            self.host.enhanced_input.raw.set_mouse_button(0, false);
            self.host.enhanced_input.raw.set_mouse_button(1, false);
            self.host.enhanced_input.raw.set_mouse_button(2, false);
        }

        // Optional compact translucent Stats overlay
        if self.runtime_view.show_stats {
            let mode_str = if is_paused {
                t("shell.runtime.mode_paused") /* PLAY (PAUSED) */
            } else if is_playing {
                t("shell.runtime.mode_play") /* PLAY */
            } else {
                t("shell.runtime.mode_edit_preview") /* EDIT PREVIEW */
            };
            let overlay_rect = egui::Rect::from_min_size(
                resp.rect.min + egui::vec2(8.0, 8.0),
                egui::vec2(220.0, 56.0),
            );
            ui.painter().rect_filled(
                overlay_rect,
                4.0,
                egui::Color32::from_black_alpha(170),
            );
            let stats_text = tf(
                "shell.runtime.stats_overlay",
                &[
                    ("mode", &mode_str),
                    ("fps", &format!("{:.1}", self.host.fps_smooth)),
                    ("ms", &format!("{:.2}", self.host.frame_ms)),
                    ("w", &phys_w),
                    ("h", &phys_h),
                    ("cam", &play_cam_name),
                ],
            ) /* {mode}  |  {fps} FPS ({ms} ms)\nRes: {w}x{h}  |  Cam: {cam} */;
            ui.painter().text(
                overlay_rect.min + egui::vec2(8.0, 8.0),
                egui::Align2::LEFT_TOP,
                stats_text,
                egui::FontId::monospace(11.0),
                theme::TEXT_PRIMARY,
            );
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
            self.scene_closed,
            self.scene_list_ui,
            &mut self.out.scene_list_actions,
            dragged,
            &mut self.out.commands,
        );
        if actions.open_scene_list {
            self.out.focus_tab = Some(EditorTab::SceneList);
        }
        if actions.focus_selected {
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
                    .add_filter("SplaX Prefab", &["ron"])
                    .save_file()
                {
                    self.out.save_prefab = Some((eid, p));
                }
            }
        }
    }

    fn ui_place_actors(&mut self, ui: &mut egui::Ui) {
        let actions = draw_place_actors_panel(
            ui,
            self.host,
            *self.selected_entity,
            self.place_actors_ui,
            self.viewport_tools.level_tools.active_place_template_id,
            &mut self.out.commands,
        );
        if let Some(tmpl_id) = actions.select_stamp_template {
            self.viewport_tools.level_tools.set_stamp_template(tmpl_id);
            *self.viewport_tool_tab = ViewportToolTab::SelectGizmo;
            self.terrain_brush.mode = TerrainBrushMode::Off;
            self.terrain_brush.end_stroke();
            self.chem_brush.active = false;
            self.chem_brush.end_stroke();
            self.destruct_tool.mode = DestructToolMode::Off;
            if let Some(tmpl) = crate::actor_catalog::find_actor_template(tmpl_id) {
                self.out.status_message_override = Some(tf(
                    "level_tools.status_brush_selected",
                    &[("name", &tmpl.display_label())],
                ) /* Ray Stamp Brush set to '{name}' — click in Viewport to place (RMB / Esc to exit) */);
            }
        } else if actions.clear_stamp_template {
            self.viewport_tools
                .level_tools
                .select_entity_stamp_source(*self.selected_entity);
            self.viewport_tools.cancel_modal();
            self.out.status_message_override =
                Some((t("shell.cleared_ray_stamp_brush") /* Cleared Ray Stamp brush */).to_string());
        }
        if let Some(msg) = actions.status_message {
            self.out.status_message_override = Some(msg);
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
                    egui::RichText::new(t("shell.no_asset_open_in_asset_viewer") /* No asset open in Asset Viewer */)
                        .strong()
                        .color(theme::TEXT_SECONDARY),
                );
                ui.weak(t("shell.double_click_any_asset_in_content") /* Double-click any asset in Content Browser or Content Drawer (Ctrl+Space) to inspect it here. */);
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
            input.clear_transient_input();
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

    #[test]
    fn reset_scene_state_clears_all_dangling_entity_ids() {
        use super::*;
        let mut shell = EditorShell::new("http://127.0.0.1:0");
        let stale = EntityId(42);
        shell.selected_entity = Some(stale);
        shell.outliner_ui.multi_selected.push(stale);
        shell.outliner_ui.renaming = Some((stale, "OldName".into()));
        shell.outliner_ui.dragged_entity = Some(stale);
        shell.place_actors_ui.dragging_template_id = Some("wb_floor");
        shell.collapsed_nodes.insert(stale);

        shell.reset_scene_state();

        assert!(shell.selected_entity.is_none());
        assert!(shell.outliner_ui.multi_selected.is_empty());
        assert!(shell.outliner_ui.renaming.is_none());
        assert!(shell.outliner_ui.dragged_entity.is_none());
        assert!(shell.place_actors_ui.dragging_template_id.is_none());
        assert!(shell.collapsed_nodes.is_empty());
    }
}
