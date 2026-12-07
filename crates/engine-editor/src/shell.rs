use crate::asset_preview::{
    ActiveAudition, AssetPreviewActions, AssetPreviewCache, draw_asset_preview,
};
use crate::audio_panel::{AudioMixerUiState, draw_audio_mixer_panel};
use crate::content_browser::{
    ContentBrowserActions, ContentBrowserState, draw_content_browser, save_entity_as_prefab,
};
use crate::debug_panel::{
    DebugPanelUiState, draw_enhanced_console_panel, draw_profiler_debug_panel,
};
use crate::gizmos::{GizmoSystem, GizmoVisibility};
use crate::icons::{self, IconKind};
use crate::input_panel::{InputPanelUiState, draw_input_panel};
use crate::inspector::{InspectorUiState, draw_entity_inspector};
pub use crate::layout::{EditorTab, WorkspacePreset};
use crate::layout::{
    build_preset_dock, focus_or_open_tab, layout_file_path, load_layout_ron, save_layout_ron,
    toggle_tab,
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
    OutlinerUiState, draw_place_actors_panel, draw_world_outliner, make_attach_script_patch,
};
use crate::paint_tool::{
    SplatPaintInteractionOut, SplatPaintSubTool, SplatPaintToolState, draw_splat_paint_toolbar,
    interact_and_draw_splat_paint,
};
use crate::project_panel::{
    ProjectUiState, apply_project_actions, draw_project_settings_modal,
};
use crate::render_debug_panel::{
    draw_render_debugger_panel, draw_viewport_debug_overlays, draw_viewport_view_mode_menu,
    handle_view_mode_shortcuts,
};
use crate::sequencer_panel::{SequencerUiState, draw_sequencer_panel};
use crate::terrain_tools::{
    TerrainBrushMode, TerrainBrushUiState, draw_terrain_brush_toolbar,
    interact_and_draw_terrain_brush,
};
use crate::theme;
use crate::timeline::{TimelineUiState, draw_timeline_panel};
use crate::viewport::EditorViewport;
use egui_dock::{DockArea, DockState, TabViewer};
use engine_assets::codecs::{
    AssetExportOptions, AssetFormat, AssetImportOptions, GltfExportMode,
};
use engine_chemistry::{EnvironmentFieldComp, render_heatmap_rgba8};
use engine_command::command::{
    CameraPreset, CommandSource, EngineCommand, RenderSettingsPatch, SimControl,
};
use engine_core::camera::ProjectionMode;
use engine_core::render_settings::{
    BUILTIN_BLOOM_KERNELS, BloomFftSize, BloomSpace, DEFAULT_BLOOM_KERNEL_ASSET, DofMode, DofStage,
    ExposureMode, FootprintShape, GiTier, GlyphCharsetMode, GlyphColorMode, ShadowFilterMode,
    StylizationPipelineMode, TonemapperKind, UpscalerMode, WorkingColorSpace,
};
use engine_ecs::components::{
    DirectionalLightComp, EntityId, GlobalTransform, MpmBodyComp, MpmMaterialKind, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_render::settings::{DitherMode, SortMode};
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
            PlayTool::OrbitPick => "Pick",
            PlayTool::RadialBlast => "Blast",
            PlayTool::ThrowElastic => "Throw Jelly",
            PlayTool::ThrowRigid => "Throw Crate",
        }
    }
}

#[derive(Default)]
pub struct EditorFrameOutput {
    pub desired_viewport_size: Option<(u32, u32)>,
    pub pick_virtual_px: Option<(u32, u32)>,
    pub commands: Vec<(EngineCommand, Option<String>)>,
    pub open_file: Option<PathBuf>,
    pub import_3d_asset: Option<PathBuf>,
    pub export_3d_asset: Option<(PathBuf, Option<EntityId>, Option<AssetFormat>, GltfExportMode)>,
    pub status_message_override: Option<String>,
    pub save_ron: Option<PathBuf>,
    pub save_json: Option<PathBuf>,
    pub quick_save_scene: bool,
    pub save_prefab: Option<(EntityId, PathBuf)>,
    pub spawn_prefab_at: Option<(String, [f32; 3])>,
    pub init_export_presets: bool,
    pub run_build_target: Option<String>,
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
    pub debug_panel_ui: DebugPanelUiState,
    pub project_ui: ProjectUiState,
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
            debug_panel_ui: DebugPanelUiState::default(),
            project_ui: ProjectUiState::default(),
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
            return Err("Read-only project (.splaxpak): cannot save studio_layout.ron".into());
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

        // Ctrl+Space (UE5 Content Drawer) and Ctrl+P (Command Palette) work cleanly unless typing in a text field
        let (ctrl_space, ctrl_p, ctrl_s, ctrl_z, ctrl_y, ctrl_d, key_f, key_f2, key_del, key_g, key_esc) =
            ctx.input(|i| {
                let ctrl = i.modifiers.ctrl || i.modifiers.command;
                (
                    ctrl && i.key_pressed(egui::Key::Space),
                    ctrl && i.key_pressed(egui::Key::P),
                    ctrl && i.key_pressed(egui::Key::S),
                    ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                    (ctrl && i.key_pressed(egui::Key::Y))
                        || (ctrl && i.modifiers.shift && i.key_pressed(egui::Key::Z)),
                    ctrl && i.key_pressed(egui::Key::D),
                    !ctrl && i.key_pressed(egui::Key::F),
                    i.key_pressed(egui::Key::F2),
                    i.key_pressed(egui::Key::Delete),
                    !ctrl && i.key_pressed(egui::Key::G),
                    i.key_pressed(egui::Key::Escape),
                )
            });

        if key_esc && !wants_kb {
            if self.command_palette_open {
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
                    if let Some(bp) = host.state.world.export_blueprint(sel_id) {
                        self.outliner_ui.renaming = Some((sel_id, bp.name));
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
        }
    }

    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        host: &mut EngineHost,
        viewport: &EditorViewport,
    ) -> EditorFrameOutput {
        let mut out = EditorFrameOutput::default();
        self.asset_preview.begin_frame();
        self.sync_editor_scene_hooks(host);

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
                    self.viewport_tool_tab,
                    self.play_tool,
                    self.selected_entity,
                    &mut self.outliner_ui.quick_add_search,
                    &mut self.project_ui,
                    &mut menu_actions,
                );
            });

        // ── 3. UE5 Bottom Status Bar (Content Drawer + Output Log triggers) ──
        let log_error_count = engine_debug::global_log_hub()
            .snapshot_all()
            .into_iter()
            .filter(|e| matches!(e.level, engine_debug::LogLevel::Error))
            .count();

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
                        "Content Drawer",
                        self.content_drawer_open,
                    )
                    .on_hover_text("Toggle UE5 Content Drawer (Ctrl+Space)")
                    .clicked()
                    {
                        self.content_drawer_open = !self.content_drawer_open;
                        if self.content_drawer_open {
                            self.log_drawer_open = false;
                        }
                    }

                    let log_label = if log_error_count > 0 {
                        format!("Output Log ({log_error_count})")
                    } else {
                        "Output Log".to_string()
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
                    .on_hover_text("Toggle Floating Output Log Drawer")
                    .clicked()
                    {
                        self.log_drawer_open = !self.log_drawer_open;
                        if self.log_drawer_open {
                            self.content_drawer_open = false;
                        }
                    }

                    ui.separator();

                    ui.label(
                        egui::RichText::new(format!("Scene: {}", host.state.world.meta.name))
                            .size(11.0)
                            .color(theme::TEXT_SECONDARY),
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
                            egui::RichText::new(format!("Ctrl+Space Drawer · Ctrl+P Search · {tab_count} panels"))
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
            debug_panel_ui: &mut self.debug_panel_ui,
            project_ui: &mut self.project_ui,
            collapsed_nodes: &mut self.collapsed_nodes,
            checkpoint_name: &mut self.checkpoint_name,
            out: &mut out,
        };
        DockArea::new(&mut self.dock_state)
            .style(theme::ue5_dock_style(ctx.style().as_ref()))
            .show(ctx, &mut viewer);

        // ── 5. Floating UE5 Content Drawer (`Ctrl+Space`) ──
        let screen_rect = ctx.screen_rect();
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
                                ui.strong("Output Log");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("Close").clicked() {
                                        close_log = true;
                                    }
                                    if icons::icon_label_button(
                                        ui,
                                        IconKind::Pin,
                                        theme::ACCENT_BLUE,
                                        "Dock in Layout",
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

        // ── 8. Apply MenuBar / Toolbar / Command Palette Actions ──
        handle_view_mode_shortcuts(ctx, &host.state.settings, &mut out.commands);
        out.commands.extend(menu_actions.commands);
        if menu_actions.quick_save_scene {
            out.quick_save_scene = true;
        }
        if menu_actions.new_empty_scene {
            out.commands.push((
                EngineCommand::LoadSceneDoc {
                    doc: SceneDoc::from_world(&GameWorld::new(engine_ecs::world::SceneMeta::default())),
                    reframe: true,
                },
                None,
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
            out.status_message_override = Some(format!("Switched workspace to '{}'", preset.label()));
        }
        if let Some(tab) = menu_actions.toggle_tab {
            toggle_tab(&mut self.dock_state, tab);
        }
        if let Some(tab) = menu_actions.focus_tab {
            focus_or_open_tab(&mut self.dock_state, tab);
        }
        if menu_actions.save_layout {
            match self.save_project_layout(host.project.vfs.project_root()) {
                Ok(()) => {
                    out.status_message_override = Some("Saved layout to .splax/studio_layout.ron".into());
                }
                Err(e) => {
                    out.status_message_override = Some(e);
                }
            }
        }
        if menu_actions.reset_layout {
            self.dock_state = build_preset_dock(WorkspacePreset::DefaultUe5);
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
                if let Some(bp) = host.state.world.export_blueprint(sel_id) {
                    self.outliner_ui.renaming = Some((sel_id, bp.name));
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

        // Clear Content Browser drag payload at end of frame once pointer is released
        if self.content_browser.dragged_asset_uri.is_some()
            && !ctx.input(|i| i.pointer.any_down())
        {
            self.content_browser.dragged_asset_uri = None;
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
            let resets_scene = matches!(
                cmd,
                EngineCommand::LoadPreset { .. }
                    | EngineCommand::LoadSceneDoc { .. }
                    | EngineCommand::PcgCompileWorld {
                        replace_world: true,
                        ..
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
                        self.splat_paint.end_stroke();
                        self.terrain_brush.mode = TerrainBrushMode::Off;
                        self.terrain_brush.end_stroke();
                        self.chem_brush.end_stroke();
                        if self.destruct_tool.mode == DestructToolMode::Carve {
                            self.destruct_tool.mode = DestructToolMode::Blast;
                        }
                    }
                    if let Some(ent) = receipt.affected_entity {
                        if host.state.world.export_blueprint(ent).is_none() {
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

        if let Some((vx, vy)) = out.pick_virtual_px {
            let pick = host.renderer.pick_virtual_pixel(device, queue, vx, vy);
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
            if let Err(err) = host.load_file(device, queue, &path) {
                host.status_message = err;
            } else {
                self.reset_scene_state();
            }
        }
        if let Some(path) = out.import_3d_asset {
            let import_opts = AssetImportOptions::default();
            match host.import_asset_into_scene(
                device,
                queue,
                CommandSource::Ui,
                &path,
                None,
                false,
                &import_opts,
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
            let doc = SceneDoc::from_world(&host.state.world);
            match doc.save_ron(&path) {
                Ok(()) => {
                    host.reloader.watch(path.clone());
                    host.status_message = format!("Saved & watching {}", path.display());
                }
                Err(e) => host.status_message = e,
            }
        }
        if let Some(path) = out.save_json {
            let doc = SceneDoc::from_world(&host.state.world);
            match doc.save_json(&path) {
                Ok(()) => {
                    host.reloader.watch(path.clone());
                    host.status_message = format!("Saved & watching {}", path.display());
                }
                Err(e) => host.status_message = e,
            }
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
            match host
                .renderer
                .export_png(device, queue, &path, host.state.settings.pixel_scale)
            {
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
            let scene_name = host
                .state
                .world
                .meta
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .collect::<String>();
            let safe_name = if scene_name.is_empty() {
                "scene".to_string()
            } else {
                scene_name.to_ascii_lowercase()
            };
            if let Some(root) = host.project.vfs.project_root() {
                let scenes_dir = root.join(&host.project.manifest.paths.scenes);
                let _ = std::fs::create_dir_all(&scenes_dir);
                let save_path = scenes_dir.join(format!("{safe_name}.ron"));
                let doc = SceneDoc::from_world(&host.state.world);
                match doc.save_ron(&save_path) {
                    Ok(()) => {
                        host.reloader.watch(save_path.clone());
                        self.content_browser.dirty_rescan = true;
                        host.status_message = format!("Saved scene -> {}", save_path.display());
                    }
                    Err(e) => host.status_message = e,
                }
            } else if let Some(p) = rfd::FileDialog::new()
                .set_file_name(format!("{safe_name}.ron"))
                .add_filter("RON Scene", &["ron"])
                .save_file()
            {
                let doc = SceneDoc::from_world(&host.state.world);
                match doc.save_ron(&p) {
                    Ok(()) => {
                        host.reloader.watch(p.clone());
                        host.status_message = format!("Saved & watching {}", p.display());
                    }
                    Err(e) => host.status_message = e,
                }
            }
        }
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

        if apply_project_actions(device, queue, host, &mut self.project_ui) {
            self.reset_scene_state();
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
    if let Some(msg) = actions.status_message {
        out.status_message_override = Some(msg);
    }
}

struct StudioTabViewer<'a> {
    host: &'a mut EngineHost,
    viewport: &'a EditorViewport,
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
    debug_panel_ui: &'a mut DebugPanelUiState,
    project_ui: &'a mut ProjectUiState,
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
            EditorTab::AssetViewer => self.ui_asset_viewer(ui),
            EditorTab::Hierarchy => self.ui_hierarchy(ui),
            EditorTab::PlaceActors => self.ui_place_actors(ui),
            EditorTab::Inspector => self.ui_inspector(ui),
            EditorTab::StyleAndPalette => self.ui_style(ui),
            EditorTab::WorldSettings => self.ui_world_settings(ui),
            EditorTab::ConsoleAndHistory => self.ui_console(ui),
            EditorTab::Profiler => {
                draw_profiler_debug_panel(ui, self.host, self.debug_panel_ui);
            }
            EditorTab::RenderDebugger => {
                draw_render_debugger_panel(
                    ui,
                    &self.host.state.settings,
                    self.host.renderer.last_graph_stats(),
                    &mut self.out.commands,
                );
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
                        "Ortho",
                    ),
                )
                .on_hover_text("Editor Viewport free camera: Isometric Orthographic projection")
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
                        "Persp",
                    ),
                )
                .on_hover_text("Editor Viewport free camera: Perspective projection")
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
                .add_enabled(free_cam_enabled, egui::Button::new("Frame"))
                .on_hover_text("Frame the Editor Viewport free camera to scene bounds (F)")
                .clicked()
            {
                self.out.commands.push((EngineCommand::FrameCamera, None));
            }

            ui.separator();

            let game_cam_tip = match (active_cam_id, active_cam_name.as_deref()) {
                (Some(cid), Some(name)) => {
                    format!("Preview scene Camera entity #{} '{}' in Viewport", cid.0, name)
                }
                _ => "No active CameraComp entity in scene (add Camera via + Add)".to_string(),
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
                    "Game Cam",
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
                        .on_hover_text("Viewport orbit locked to Game Camera. Click to select Camera in Details.")
                        .clicked()
                    {
                        *self.selected_entity = Some(cid);
                        self.out.focus_tab = Some(EditorTab::Inspector);
                    }
                }
            }

            ui.separator();

            if ui
                .button(self.gizmos.visibility.label())
                .on_hover_text("Cycle 3D Viewport Component Gizmos (Off / Selected / All)")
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
                "Game View",
                game_view_on,
            )
            .on_hover_text("Toggle Game View — Hide/Show all Viewport Gizmos (G)")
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
                        ui.strong("🏔 Terrain Brush:");
                        if is_playing {
                            ui.weak("Terrain sculpting is available in Edit mode.");
                        } else {
                            ui.weak("Select an active Terrain entity in Hierarchy to sculpt.");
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
            && !splat_paint_active
            && !terrain_brush_active
            && !chem_brush_active
            && !destruct_tool_active;
        let previewing_game_cam = self.host.preview_game_camera && active_cam_id.is_some();
        let eff_cam = self.host.effective_camera();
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

        // Drag consumption suppresses LMB orbit only for active drag-sculpt/paint tools & gizmos.
        // DestructTool & Decal/Eyedropper act on click only so LMB drag continues orbiting smoothly!
        let drag_consumed = debug_overlay_consumed
            || gizmo_res.consumed_pointer
            || splat_paint_res.consumed_drag
            || (splat_paint_active && self.splat_paint.sub_tool == SplatPaintSubTool::Brush)
            || brush_consumed
            || terrain_brush_active
            || chem_consumed
            || chem_brush_active;
        let click_consumed = drag_consumed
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
            && (resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle))
        {
            let d = resp.drag_delta();
            self.host.state.camera.pan(d.x, d.y, avail.y.max(1.0));
        }

        if !previewing_game_cam && resp.hovered() {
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
            dragged,
            &mut self.out.commands,
        );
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
        if let Some(eid) = actions.save_prefab_entity {
            if let Some(bp) = self.host.state.world.export_blueprint(eid) {
                let default_name = format!("{}.prefab.ron", bp.name.to_ascii_lowercase().replace(' ', "_"));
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
        draw_place_actors_panel(
            ui,
            self.host,
            *self.selected_entity,
            self.outliner_ui,
            &mut self.out.commands,
        );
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
                    egui::RichText::new("No asset open in Asset Viewer")
                        .strong()
                        .color(theme::TEXT_SECONDARY),
                );
                ui.weak("Double-click any asset in Content Browser or Content Drawer (Ctrl+Space) to inspect it here.");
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

    fn ui_style(&mut self, ui: &mut egui::Ui) {
        let mut s = self.host.state.settings.clone();

        egui::ScrollArea::vertical()
            .id_salt("style_palette_scroll")
            .show(ui, |ui| {
                egui::CollapsingHeader::new("Pixel Style & Footprints")
                    .default_open(true)
                    .show(ui, |ui| {
                        if ui
                            .add(egui::Slider::new(&mut s.pixel_scale, 1..=8).text("Pixel Scale"))
                            .changed()
                        {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        pixel_scale: Some(s.pixel_scale),
                                        ..Default::default()
                                    },
                                },
                                Some("style:pixel_scale".into()),
                            ));
                        }
                        if ui
                            .add(egui::Slider::new(&mut s.splat_scale, 0.4..=2.5).text("Splat Scale"))
                            .changed()
                        {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        splat_scale: Some(s.splat_scale),
                                        ..Default::default()
                                    },
                                },
                                Some("style:splat_scale".into()),
                            ));
                        }
                        let mut sh_deg = s.sh_max_degree as i32;
                        if ui
                            .add(egui::Slider::new(&mut sh_deg, 0..=3).text("SH Max Degree"))
                            .changed()
                        {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        sh_max_degree: Some(sh_deg.clamp(0, 3) as u8),
                                        ..Default::default()
                                    },
                                },
                                Some("style:sh_degree".into()),
                            ));
                        }
                        if ui
                            .add(egui::Slider::new(&mut s.sh_strength, 0.0..=2.0).text("SH View Strength"))
                            .changed()
                        {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        sh_strength: Some(s.sh_strength),
                                        ..Default::default()
                                    },
                                },
                                Some("style:sh_strength".into()),
                            ));
                        }

                        let fp_label = s
                            .footprint_override
                            .map(|f| f.label())
                            .unwrap_or("Per-Splat (Baked)");
                        let mut fp_changed = false;
                        egui::ComboBox::from_label("Footprint")
                            .selected_text(fp_label)
                            .show_ui(ui, |ui| {
                                fp_changed |= ui
                                    .selectable_value(&mut s.footprint_override, None, "Per-Splat (Baked)")
                                    .changed();
                                for fp in FootprintShape::ALL {
                                    fp_changed |= ui
                                        .selectable_value(&mut s.footprint_override, Some(fp), fp.label())
                                        .changed();
                                }
                            });
                        if fp_changed {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        footprint_override: Some(s.footprint_override),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        let mut dm_changed = false;
                        egui::ComboBox::from_label("Dither")
                            .selected_text(s.dither_mode.label())
                            .show_ui(ui, |ui| {
                                for dm in DitherMode::ALL {
                                    dm_changed |=
                                        ui.selectable_value(&mut s.dither_mode, dm, dm.label()).changed();
                                }
                            });
                        if dm_changed {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        dither_mode: Some(s.dither_mode),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        if ui
                            .add(egui::Slider::new(&mut s.dither_strength, 0.0..=1.5).text("Dither Str"))
                            .changed()
                        {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        dither_strength: Some(s.dither_strength),
                                        ..Default::default()
                                    },
                                },
                                Some("style:dither_str".into()),
                            ));
                        }

                        if ui.checkbox(&mut s.outline_enabled, "1px Outlines").changed() {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        outline_enabled: Some(s.outline_enabled),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                    });

                egui::CollapsingHeader::new("Palette & Background")
                    .default_open(true)
                    .show(ui, |ui| {
                        let cur_name = self.host.state.active_palette().name.clone();
                        let names: Vec<String> = self
                            .host
                            .state
                            .palettes
                            .iter()
                            .map(|p| p.name.clone())
                            .collect();
                        egui::ComboBox::from_label("Palette")
                            .selected_text(cur_name)
                            .show_ui(ui, |ui| {
                                for name in names {
                                    if ui
                                        .selectable_label(
                                            self.host.state.active_palette().name == name,
                                            &name,
                                        )
                                        .clicked()
                                    {
                                        self.out
                                            .commands
                                            .push((EngineCommand::SelectPalette { name }, None));
                                    }
                                }
                            });

                        if ui
                            .checkbox(&mut s.use_color_ramps, "Ink Studio 4-Step Ramps")
                            .changed()
                        {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        use_color_ramps: Some(s.use_color_ramps),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        ui.horizontal(|ui| {
                            ui.label("Background:");
                            let mut bg_rgb = [
                                (s.background_srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (s.background_srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (s.background_srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                            ];
                            if ui.color_edit_button_srgb(&mut bg_rgb).changed() {
                                self.out.commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            background_srgb: Some([
                                                bg_rgb[0] as f32 / 255.0,
                                                bg_rgb[1] as f32 / 255.0,
                                                bg_rgb[2] as f32 / 255.0,
                                            ]),
                                            ..Default::default()
                                        },
                                    },
                                    Some("style:bg_color".into()),
                                ));
                            }
                        });
                    });

                egui::CollapsingHeader::new("Scene Lighting")
                    .default_open(true)
                    .show(ui, |ui| {
                        if let Some((light_id, light_name, _)) =
                            self.host.active_directional_light_entity()
                        {
                            ui.horizontal(|ui| {
                                ui.label(format!("☀ Active Sun: #{} {}", light_id.0, light_name));
                                if ui
                                    .small_button("Select")
                                    .on_hover_text("Select DirectionalLight entity to edit Azimuth, Elevation, Tint & Intensity in Inspector")
                                    .clicked()
                                {
                                    *self.selected_entity = Some(light_id);
                                    self.out.focus_tab = Some(EditorTab::Inspector);
                                }
                            });
                            ui.small("Edit sun direction, tint, intensity & ambient on the DirectionalLight entity in Inspector.");
                        } else {
                            ui.colored_label(
                                egui::Color32::from_rgb(240, 195, 85),
                                "⚠ No active DirectionalLight (using fallback lighting)",
                            );
                            if ui.button("+ Add SunLight").clicked() {
                                self.out.commands.push((
                                    EngineCommand::SpawnEntity {
                                        blueprint: EntityBlueprint { name: "SunLight".into(),
tags: vec!["light".into(), "sun".into()],
transform: Transform {
                                                pos: [2.5, 3.5, 2.0],
                                                rot_deg: [-54.0, 38.0, 0.0],
                                                scale: [1.0; 3],
                                            },
..Default::default() }.with_comp("directional_light", &(DirectionalLightComp {
                                                color: [1.0, 1.0, 1.0],
                                                intensity: 0.92,
                                                ambient: 0.36,
                                                enabled: true,
                                                ..Default::default()
                                            })),
                                    },
                                    None,
                                ));
                                self.out.focus_tab = Some(EditorTab::Inspector);
                            }
                        }
                    });

                egui::CollapsingHeader::new("Pipeline Mode & 1-Click Presets")
                    .default_open(true)
                    .show(ui, |ui| {
                        let mut pm_changed = false;
                        egui::ComboBox::from_label("Pipeline Mode")
                            .selected_text(s.pipeline_mode.label())
                            .show_ui(ui, |ui| {
                                for m in StylizationPipelineMode::ALL {
                                    pm_changed |= ui
                                        .selectable_value(&mut s.pipeline_mode, m, m.label())
                                        .changed();
                                }
                            });
                        if pm_changed {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        pipeline_mode: Some(s.pipeline_mode),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                        ui.horizontal_wrapped(|ui| {
                            for (label, id) in [
                                ("Pixel Art", "stylized_pbr_pixel"),
                                ("Oil Painting", "painterly_oil"),
                                ("Thick Impasto", "painterly_impasto"),
                                ("Watercolor", "painterly_watercolor"),
                            ] {
                                if ui.small_button(label).clicked() {
                                    self.out.commands.push((
                                        EngineCommand::SetRenderSettings {
                                            patch: RenderSettingsPatch {
                                                style_preset: Some(id.to_string()),
                                                ..Default::default()
                                            },
                                        },
                                        None,
                                    ));
                                }
                            }
                        });
                    });

                if s.pipeline_mode == StylizationPipelineMode::GlyphAscii {
                    egui::CollapsingHeader::new("Glyph / ASCII (3DGS)")
                        .default_open(true)
                        .show(ui, |ui| {
                            let mut g = s.glyph_ascii.clone();
                            let mut changed = false;
                            let mut cell = g.cell_size_px as i32;
                            if ui.add(egui::Slider::new(&mut cell, 4..=24).text("Cell Size (px)")).changed() {
                                g.cell_size_px = cell.max(4) as u32;
                                changed = true;
                            }
                            egui::ComboBox::from_label("Charset Mode")
                                .selected_text(g.charset_mode.label())
                                .show_ui(ui, |ui| {
                                    for c in GlyphCharsetMode::ALL {
                                        changed |= ui.selectable_value(&mut g.charset_mode, c, c.label()).changed();
                                    }
                                });
                            egui::ComboBox::from_label("Color Mode")
                                .selected_text(g.color_mode.label())
                                .show_ui(ui, |ui| {
                                    for c in GlyphColorMode::ALL {
                                        changed |= ui.selectable_value(&mut g.color_mode, c, c.label()).changed();
                                    }
                                });
                            changed |= ui.add(egui::Slider::new(&mut g.fg_boost, 0.2..=4.0).text("FG Luminance Boost")).changed();
                            changed |= ui.add(egui::Slider::new(&mut g.bg_mix, 0.0..=1.0).text("BG Fill Mix")).changed();
                            changed |= ui.add(egui::Slider::new(&mut g.depth_edge_weight, 0.0..=2.0).text("Depth Edge Weight")).changed();
                            changed |= ui.add(egui::Slider::new(&mut g.jitter_stability, 0.0..=1.0).text("Temporal Stability")).changed();
                            ui.horizontal(|ui| {
                                ui.label("FG Tint:");
                                changed |= ui.color_edit_button_rgb(&mut g.fg_tint).changed();
                                ui.label("BG:");
                                changed |= ui.color_edit_button_rgb(&mut g.bg_color).changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label("Atlas Slot:");
                                changed |= ui.text_edit_singleline(&mut g.custom_atlas_slot).changed();
                            });
                            if changed {
                                s.glyph_ascii = g.clone();
                                self.out.commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            glyph_ascii: Some(g),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }
                        });
                } else if s.pipeline_mode == StylizationPipelineMode::PainterlyImpasto {
                    egui::CollapsingHeader::new("Painterly Impasto (3DGS Brushstrokes)")
                        .default_open(true)
                        .show(ui, |ui| {
                            let mut p = s.painterly.clone();
                            let mut changed = false;

                            ui.strong("Brush Geometry");
                            changed |= ui
                                .add(egui::Slider::new(&mut p.brush_size, 0.5..=3.0).text("Brush Size"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.brush_length, 0.5..=2.5).text("Length"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.brush_thinness, 0.5..=2.5).text("Thinness"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.brush_roundness, 0.0..=1.0).text("Roundness"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.brush_bend, 0.0..=0.8).text("Curve Bend"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.brush_softness, 0.02..=0.45).text("Softness"))
                                .changed();

                            ui.separator();
                            ui.strong("Bristles & Pigment");
                            changed |= ui
                                .add(egui::Slider::new(&mut p.bristle_density, 4.0..=64.0).text("Bristle Density"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.grain_strength, 0.0..=2.0).text("Grain Strength"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.streak_length, 0.2..=4.0).text("Streak Length"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.edge_paint_load, 0.0..=1.0).text("Edge Paint Load"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.paint_opacity, 0.15..=1.0).text("Paint Opacity"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.hue_variation, 0.0..=0.15).text("Hue Variation"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.value_variation, 0.0..=0.25).text("Value / Temp Shift"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.saturation_boost, 0.6..=1.8).text("Saturation"))
                                .changed();

                            ui.separator();
                            ui.strong("Orientation Flow & Adaptive Sizing");
                            changed |= ui
                                .add(egui::Slider::new(&mut p.flow_align_strength, 0.0..=1.0).text("Tensor Flow Align"))
                                .changed();
                            changed |= ui
                                .checkbox(&mut p.depth_adaptive_enabled, "Depth & Detail Adaptive Brush")
                                .changed();
                            if p.depth_adaptive_enabled {
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.depth_influence, 0.0..=1.0).text("Depth Influence"))
                                    .changed();
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.detail_influence, 0.0..=1.0).text("Detail Influence"))
                                    .changed();
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.min_size_mult, 0.3..=1.0).text("Min Size Mult"))
                                    .changed();
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.max_size_mult, 1.0..=2.8).text("Max Size Mult"))
                                    .changed();
                            }

                            ui.separator();
                            ui.strong("Impasto Relief & Paper");
                            changed |= ui
                                .add(egui::Slider::new(&mut p.relief_strength, 0.0..=1.5).text("Impasto Relief"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.impasto_specular, 0.0..=0.8).text("Ridge Specular"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.paper_strength, 0.0..=1.0).text("Paper Texture"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.paper_scale, 0.25..=4.0).text("Paper Scale"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.light_offset_xy[0], -2.0..=2.0).text("Light Offset X"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.light_offset_xy[1], -2.0..=2.0).text("Light Offset Y"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.light_height, 0.1..=2.5).text("Light Height"))
                                .changed();

                            ui.separator();
                            ui.strong("Handmade Ink Outlines & Frame");
                            changed |= ui
                                .checkbox(&mut p.ink_outline_enabled, "Handmade Ink Outlines")
                                .changed();
                            if p.ink_outline_enabled {
                                ui.horizontal(|ui| {
                                    ui.label("Ink Color");
                                    changed |= ui
                                        .color_edit_button_rgb(&mut p.ink_outline_color_srgb)
                                        .changed();
                                    changed |= ui.checkbox(&mut p.ink_over_paint, "Over Paint").changed();
                                });
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.ink_outline_opacity, 0.0..=1.0).text("Ink Opacity"))
                                    .changed();
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.ink_outline_thickness, 0.15..=3.0).text("Ink Thickness"))
                                    .changed();
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.ink_outline_handmade, 0.0..=1.0).text("Handmade Wobble"))
                                    .changed();
                            }
                            changed |= ui
                                .checkbox(&mut p.frame_enabled, "Deckled Gallery Frame")
                                .changed();
                            if p.frame_enabled {
                                ui.horizontal(|ui| {
                                    ui.label("Paper Color");
                                    changed |= ui
                                        .color_edit_button_rgb(&mut p.frame_color_srgb)
                                        .changed();
                                });
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.frame_margin_px, 0.0..=200.0).text("Margin (px)"))
                                    .changed();
                            }

                            ui.separator();
                            ui.label(egui::RichText::new("Painterly 2.0 (History / Mixbox / Point Relief / Zones)").strong());
                            changed |= ui
                                .checkbox(&mut p.history_enabled, "Temporal Stroke History")
                                .changed();
                            if p.history_enabled {
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.history_retention, 0.0..=0.98).text("History Retention"))
                                    .changed();
                                changed |= ui
                                    .add(egui::Slider::new(&mut p.motion_repaint_threshold, 0.005..=0.5).text("Motion Repaint Threshold"))
                                    .changed();
                                changed |= ui
                                    .checkbox(&mut p.camera_reproject, "Camera Reproject")
                                    .changed();
                            }
                            changed |= ui
                                .add(egui::Slider::new(&mut p.mixbox_blend, 0.0..=1.0).text("Mixbox Pigment Blend"))
                                .changed();
                            egui::ComboBox::from_label("Relief Light Source")
                                .selected_text(p.relief_light_mode.label())
                                .show_ui(ui, |ui| {
                                    for mode in engine_core::render_settings::PainterlyReliefLightMode::ALL {
                                        changed |= ui
                                            .selectable_value(&mut p.relief_light_mode, mode, mode.label())
                                            .changed();
                                    }
                                });
                            if p.relief_light_mode == engine_core::render_settings::PainterlyReliefLightMode::Point2D {
                                ui.horizontal(|ui| {
                                    ui.label("Point UV:");
                                    changed |= ui
                                        .add(egui::DragValue::new(&mut p.relief_point_uv[0]).speed(0.01).range(0.0..=1.0))
                                        .changed();
                                    changed |= ui
                                        .add(egui::DragValue::new(&mut p.relief_point_uv[1]).speed(0.01).range(0.0..=1.0))
                                        .changed();
                                });
                            }
                            for (zi, zone) in p.brush_zones.iter_mut().enumerate() {
                                ui.push_id(zi, |ui| {
                                    ui.collapsing(format!("Brush Zone {zi}"), |ui| {
                                        changed |= ui.checkbox(&mut zone.enabled, "Enabled").changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut zone.hue_range[0], 0.0..=1.0).text("Hue Min"))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut zone.hue_range[1], 0.0..=1.0).text("Hue Max"))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut zone.sat_min, 0.0..=1.0).text("Sat Min"))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut zone.val_min, 0.0..=1.0).text("Val Min"))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut zone.brush_size_mult, 0.2..=2.5).text("Size Mult"))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut zone.bristle_density_mult, 0.2..=2.5).text("Bristle Mult"))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut zone.grain_mult, 0.0..=2.5).text("Grain Mult"))
                                            .changed();
                                        changed |= ui
                                            .add(egui::Slider::new(&mut zone.paint_opacity_mult, 0.1..=2.0).text("Opacity Mult"))
                                            .changed();
                                    });
                                });
                            }

                            if changed {
                                self.out.commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            painterly: Some(p),
                                            ..Default::default()
                                        },
                                    },
                                    Some("style:painterly".into()),
                                ));
                            }
                        });
                }

                egui::CollapsingHeader::new("Shadows, Hybrid AO & Multi-Tier GI")
                    .default_open(false)
                    .show(ui, |ui| {
                        let mut l = s.lighting.clone();
                        let mut changed = false;
                        changed |= ui.checkbox(&mut l.shadows_enabled, "3DGS Shadows").changed();
                        egui::ComboBox::from_label("Shadow Filter")
                            .selected_text(l.shadow_filter.label())
                            .show_ui(ui, |ui| {
                                for sf in ShadowFilterMode::ALL {
                                    changed |= ui
                                        .selectable_value(&mut l.shadow_filter, sf, sf.label())
                                        .changed();
                                }
                            });
                        if l.shadow_filter == ShadowFilterMode::Pcss {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.pcss_light_size, 0.05..=8.0)
                                        .text("PCSS Light Size"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.pcss_min_penumbra_texels, 0.25..=6.0)
                                        .text("PCSS Min Penumbra"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut l.pcss_max_penumbra_texels, 1.0..=32.0)
                                        .text("PCSS Max Penumbra"),
                                )
                                .changed();
                        }
                        ui.separator();
                        ui.strong("Directional Light Cookie (Gobo)");
                        ui.horizontal(|ui| {
                            ui.label("URI:");
                            changed |= ui.text_edit_singleline(&mut l.dir_cookie_uri).changed();
                        });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut l.dir_cookie_strength, 0.0..=1.0)
                                    .text("Cookie Strength"),
                            )
                            .changed();
                        ui.horizontal(|ui| {
                            ui.label("Scale XY:");
                            changed |= ui
                                .add(egui::DragValue::new(&mut l.dir_cookie_scale[0]).speed(0.05).range(0.01..=64.0))
                                .changed();
                            changed |= ui
                                .add(egui::DragValue::new(&mut l.dir_cookie_scale[1]).speed(0.05).range(0.01..=64.0))
                                .changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label("Scroll XY:");
                            changed |= ui
                                .add(egui::DragValue::new(&mut l.dir_cookie_scroll[0]).speed(0.02))
                                .changed();
                            changed |= ui
                                .add(egui::DragValue::new(&mut l.dir_cookie_scroll[1]).speed(0.02))
                                .changed();
                        });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut l.dir_cookie_rotation_deg, -180.0..=180.0)
                                    .text("Cookie Rot °"),
                            )
                            .changed();
                        changed |= ui
                            .checkbox(&mut l.contact_shadows, "Screen-Space Contact Shadows")
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut l.voxel_soft_shadow_strength, 0.0..=1.0)
                                    .text("Voxel Soft Shadow"),
                            )
                            .changed();
                        ui.separator();
                        changed |= ui.checkbox(&mut l.ao_enabled, "Hybrid AO (Voxel + GTAO)").changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut l.gtao_radius, 0.1..=2.5).text("GTAO Radius"))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut l.gtao_intensity, 0.0..=2.0).text("GTAO Int"))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut l.voxel_ao_intensity, 0.0..=2.0)
                                    .text("Voxel AO Int"),
                            )
                            .changed();
                        ui.separator();
                        egui::ComboBox::from_label("GI Tier")
                            .selected_text(l.gi_tier.label())
                            .show_ui(ui, |ui| {
                                for gt in GiTier::ALL {
                                    changed |= ui
                                        .selectable_value(&mut l.gi_tier, gt, gt.label())
                                        .changed();
                                }
                            });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut l.surfel_gi_intensity, 0.0..=2.5)
                                    .text("Surfel VCT GI"),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut l.ssgi_intensity, 0.0..=2.5).text("Hi-Z SSGI"))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut l.ssr_intensity, 0.0..=2.0).text("Hi-Z SSR"))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut l.sky_intensity, 0.0..=2.5).text("Sky IBL"))
                            .changed();
                        if changed {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        lighting: Some(l),
                                        ..Default::default()
                                    },
                                },
                                Some("style:lighting".into()),
                            ));
                        }
                    });

                egui::CollapsingHeader::new("Color Management (UE 5.9 32^3 LUT)")
                    .default_open(false)
                    .show(ui, |ui| {
                        let mut c = s.color.clone();
                        let mut changed = false;
                        egui::ComboBox::from_label("Working Space")
                            .selected_text(c.working_space.label())
                            .show_ui(ui, |ui| {
                                for ws in WorkingColorSpace::ALL {
                                    changed |= ui
                                        .selectable_value(&mut c.working_space, ws, ws.label())
                                        .changed();
                                }
                            });
                        egui::ComboBox::from_label("Tonemapper")
                            .selected_text(c.tonemapper.label())
                            .show_ui(ui, |ui| {
                                for tm in TonemapperKind::ALL {
                                    changed |= ui
                                        .selectable_value(&mut c.tonemapper, tm, tm.label())
                                        .changed();
                                }
                            });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut c.white_temp_k, 2500.0..=11000.0)
                                    .text("Temp (K)"),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut c.white_tint, -1.0..=1.0).text("Tint"))
                            .changed();
                        if c.tonemapper == TonemapperKind::AcesFilmic {
                            changed |= ui
                                .add(egui::Slider::new(&mut c.film.slope, 0.4..=1.4).text("Film Slope"))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut c.film.toe, 0.2..=0.9).text("Film Toe"))
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut c.film.shoulder, 0.1..=0.6)
                                        .text("Film Shoulder"),
                                )
                                .changed();
                        }
                        if changed {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        color: Some(c),
                                        ..Default::default()
                                    },
                                },
                                Some("style:color".into()),
                            ));
                        }
                    });

                egui::CollapsingHeader::new("Post-Processing (EV100 & Bloom)")
                    .default_open(false)
                    .show(ui, |ui| {
                        let mut p = s.post.clone();
                        let mut changed = false;
                        egui::ComboBox::from_label("Exposure")
                            .selected_text(p.exposure_mode.label())
                            .show_ui(ui, |ui| {
                                for em in ExposureMode::ALL {
                                    changed |= ui
                                        .selectable_value(&mut p.exposure_mode, em, em.label())
                                        .changed();
                                }
                            });
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.exposure_ev100, -4.0..=4.0)
                                    .text("EV100 Comp"),
                            )
                            .changed();
                        ui.separator();
                        changed |= ui
                            .checkbox(&mut p.bloom_enabled, "FFT Convolution Bloom")
                            .changed();
                        if p.bloom_enabled {
                            egui::ComboBox::from_label("FFT Resolution")
                                .selected_text(p.bloom_fft_size.label())
                                .show_ui(ui, |ui| {
                                    for sz in BloomFftSize::ALL {
                                        changed |= ui
                                            .selectable_value(&mut p.bloom_fft_size, sz, sz.label())
                                            .changed();
                                    }
                                });
                            egui::ComboBox::from_label("Bloom Space")
                                .selected_text(p.bloom_space.label())
                                .show_ui(ui, |ui| {
                                    for bs in BloomSpace::ALL {
                                        changed |= ui
                                            .selectable_value(&mut p.bloom_space, bs, bs.label())
                                            .changed();
                                    }
                                });
                            let cur_kernel_label = BUILTIN_BLOOM_KERNELS
                                .iter()
                                .find(|(_, uri)| *uri == p.bloom_kernel_asset.as_str())
                                .map(|(lbl, _)| (*lbl).to_string())
                                .unwrap_or_else(|| {
                                    Path::new(&p.bloom_kernel_asset)
                                        .file_name()
                                        .and_then(|n| n.to_str())
                                        .unwrap_or("Custom Kernel")
                                        .to_string()
                                });
                            egui::ComboBox::from_label("Kernel Asset")
                                .selected_text(&cur_kernel_label)
                                .show_ui(ui, |ui| {
                                    for &(lbl, uri) in BUILTIN_BLOOM_KERNELS {
                                        if ui
                                            .selectable_label(p.bloom_kernel_asset == uri, lbl)
                                            .clicked()
                                        {
                                            p.bloom_kernel_asset = uri.to_string();
                                            changed = true;
                                        }
                                    }
                                });
                            ui.horizontal(|ui| {
                                if ui.button("Browse Fab .exr/.hdr...").clicked() {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_title("Select Convolution Bloom Kernel Texture")
                                        .add_filter(
                                            "HDR / EXR Bloom Kernel",
                                            &["exr", "hdr", "png", "webp", "bmp", "jpg"],
                                        )
                                        .pick_file()
                                    {
                                        p.bloom_kernel_asset =
                                            path.to_string_lossy().replace('\\', "/");
                                        changed = true;
                                    }
                                }
                                if p.bloom_kernel_asset != DEFAULT_BLOOM_KERNEL_ASSET
                                    && ui.button("Reset").clicked()
                                {
                                    p.bloom_kernel_asset = DEFAULT_BLOOM_KERNEL_ASSET.to_string();
                                    changed = true;
                                }
                            });
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.bloom_threshold, 0.0..=4.0)
                                        .text("Threshold"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.bloom_soft_knee, 0.05..=1.0)
                                        .text("Soft Knee"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.bloom_intensity, 0.0..=1.5)
                                        .text("Intensity"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.bloom_radius, 0.2..=3.0)
                                        .text("Kernel Scale"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.bloom_scatter_dispersion, 0.35..=2.5)
                                        .text("Scatter Dispersion"),
                                )
                                .changed();
                            ui.horizontal(|ui| {
                                ui.label("Center UV:");
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut p.bloom_convolution_center[0])
                                            .speed(0.002)
                                            .range(0.05..=0.95)
                                            .prefix("U: "),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut p.bloom_convolution_center[1])
                                            .speed(0.002)
                                            .range(0.05..=0.95)
                                            .prefix("V: "),
                                    )
                                    .changed();
                            });
                            egui::CollapsingHeader::new("Pre-Filter Highlight Boost")
                                .default_open(false)
                                .show(ui, |ui| {
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut p.bloom_pre_filter_min,
                                                0.0..=16.0,
                                            )
                                            .text("Boost Min"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut p.bloom_pre_filter_max,
                                                0.0..=32.0,
                                            )
                                            .text("Boost Max"),
                                        )
                                        .changed();
                                    changed |= ui
                                        .add(
                                            egui::Slider::new(
                                                &mut p.bloom_pre_filter_mult,
                                                1.0..=8.0,
                                            )
                                            .text("Boost Mult"),
                                        )
                                        .changed();
                                });
                        }
                        ui.separator();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.vignette_intensity, 0.0..=1.0)
                                    .text("Vignette"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.chromatic_aberration, 0.0..=2.5)
                                    .text("Chromatic Ab."),
                            )
                            .changed();
                        egui::ComboBox::from_label("CA Mode")
                            .selected_text(p.ca_mode.label())
                            .show_ui(ui, |ui| {
                                for cm in engine_core::render_settings::ChromaticAberrationMode::ALL {
                                    changed |= ui
                                        .selectable_value(&mut p.ca_mode, cm, cm.label())
                                        .changed();
                                }
                            });
                        if p.ca_mode == engine_core::render_settings::ChromaticAberrationMode::DirectionalScanline {
                            ui.horizontal(|ui| {
                                ui.label("CA Dir:");
                                changed |= ui
                                    .add(egui::DragValue::new(&mut p.ca_dir_xy[0]).speed(0.02).range(-2.0..=2.0))
                                    .changed();
                                changed |= ui
                                    .add(egui::DragValue::new(&mut p.ca_dir_xy[1]).speed(0.02).range(-2.0..=2.0))
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label("CA Mask Outline ID (0=All):");
                                changed |= ui
                                    .add(egui::DragValue::new(&mut p.ca_mask_outline_group_id).range(0..=65535))
                                    .changed();
                            });
                            changed |= ui
                                .checkbox(&mut p.ca_one_sided, "One-Sided Streaks")
                                .changed();
                        }
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut p.sharpen_strength, 0.0..=1.0)
                                    .text("Sharpen"),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut p.film_grain, 0.0..=0.3).text("Film Grain"))
                            .changed();
                        changed |= ui.checkbox(&mut p.dither_8bit, "8-bit Triangular Dither").changed();
                        ui.separator();
                        ui.strong("AA & Upscaling (TAA / FSR 1.0 / FSR 2)");
                        egui::ComboBox::from_id_salt("post_upscaler_mode")
                            .selected_text(p.upscaler_mode.label())
                            .show_ui(ui, |ui| {
                                for um in UpscalerMode::ALL {
                                    changed |= ui
                                        .selectable_value(&mut p.upscaler_mode, um, um.label())
                                        .changed();
                                }
                            });
                        if matches!(
                            p.upscaler_mode,
                            UpscalerMode::Fsr1Spatial | UpscalerMode::Fsr2Temporal
                        ) {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.render_scale, 0.5..=1.0)
                                        .text("Render Scale"),
                                )
                                .changed();
                        }
                        if matches!(
                            p.upscaler_mode,
                            UpscalerMode::Taa | UpscalerMode::Fsr2Temporal
                        ) {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.taa_blend_factor, 0.05..=0.98)
                                        .text("TAA History Blend"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.taa_variance_clamp_gamma, 0.5..=3.0)
                                        .text("TAA Variance Gamma"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.taa_reactive_weight, 0.0..=1.0)
                                        .text("TAA Reactive Weight"),
                                )
                                .changed();
                        }
                        if p.upscaler_mode != UpscalerMode::Off {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.fsr_rcas_sharpness, 0.0..=1.0)
                                        .text("FSR RCAS Sharpness"),
                                )
                                .changed();
                        }

                        ui.separator();
                        ui.strong("Depth of Field (Telephoto / Tilt-Shift)");
                        egui::ComboBox::from_id_salt("post_dof_mode")
                            .selected_text(p.dof.mode.label())
                            .show_ui(ui, |ui| {
                                for dm in DofMode::ALL {
                                    changed |= ui
                                        .selectable_value(&mut p.dof.mode, dm, dm.label())
                                        .changed();
                                }
                            });
                        if p.dof.mode != DofMode::Off {
                            egui::ComboBox::from_id_salt("post_dof_stage")
                                .selected_text(p.dof.stage.label())
                                .show_ui(ui, |ui| {
                                    for ds in DofStage::ALL {
                                        changed |= ui
                                            .selectable_value(&mut p.dof.stage, ds, ds.label())
                                            .changed();
                                    }
                                });
                            if p.dof.mode == DofMode::PhysicalLens {
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.focus_distance, 0.25..=100.0)
                                            .logarithmic(true)
                                            .text("Focus Dist (m)"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.focal_length_mm, 12.0..=300.0)
                                            .text("Focal Len (mm)"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.aperture_f_stop, 0.95..=22.0)
                                            .text("Aperture f/"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.near_blur_scale, 0.0..=3.0)
                                            .text("Near Scale"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.far_blur_scale, 0.0..=3.0)
                                            .text("Far Scale"),
                                    )
                                    .changed();
                            } else if p.dof.mode == DofMode::TiltShift {
                                ui.horizontal(|ui| {
                                    ui.label("Center UV:");
                                    changed |= ui
                                        .add(egui::Slider::new(&mut p.dof.tilt_focus_center[0], 0.0..=1.0))
                                        .changed();
                                    changed |= ui
                                        .add(egui::Slider::new(&mut p.dof.tilt_focus_center[1], 0.0..=1.0))
                                        .changed();
                                });
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.tilt_angle_deg, -90.0..=90.0)
                                            .text("Tilt Angle °"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.tilt_band_width, 0.02..=0.8)
                                            .text("Band Width"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.tilt_falloff, 0.02..=0.8)
                                            .text("Band Falloff"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::Slider::new(&mut p.dof.tilt_max_blur_px, 1.0..=32.0)
                                            .text("Tilt Max Blur px"),
                                    )
                                    .changed();
                            }
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.dof.max_blur_radius_px, 2.0..=36.0)
                                        .text("Max Bokeh px"),
                                )
                                .changed();
                            let mut blades_i = p.dof.bokeh_blades as i32;
                            if ui
                                .add(egui::Slider::new(&mut blades_i, 0..=12).text("Iris Blades (0=Disk)"))
                                .changed()
                            {
                                p.dof.bokeh_blades = if blades_i >= 5 { blades_i as u32 } else { 0 };
                                changed = true;
                            }
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.dof.bokeh_highlight_boost, 0.0..=6.0)
                                        .text("Highlight Boost"),
                                )
                                .changed();
                        }
                        if changed {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        post: Some(p),
                                        ..Default::default()
                                    },
                                },
                                Some("style:postfx".into()),
                            ));
                        }
                    });

                egui::CollapsingHeader::new("Volumetrics & Fog (Smolder)")
                    .default_open(false)
                    .show(ui, |ui| {
                        let mut v = s.volume.clone();
                        let mut f = s.volumetric_fog.clone();
                        let mut v_changed = false;
                        let mut f_changed = false;

                        ui.strong("Smolder Local Volumes");
                        v_changed |= ui.checkbox(&mut v.enabled, "Enable Volumes").changed();
                        v_changed |= ui.checkbox(&mut v.volumetric_shadows, "4-Moment MBOIT Vol Shadows").changed();
                        v_changed |= ui.checkbox(&mut v.adaptive_sampling, "4x4 Adaptive Sampling Groups").changed();
                        v_changed |= ui.checkbox(&mut v.blue_noise_jitter, "Blue-Noise Ray Jitter").changed();
                        v_changed |= ui.checkbox(&mut v.use_mip1, "Use Sparse Mip 1 (Half-Res)").changed();
                        v_changed |= ui
                            .add(egui::Slider::new(&mut v.step_scale, 0.4..=2.5).text("Step Scale"))
                            .changed();
                        v_changed |= ui
                            .add(egui::Slider::new(&mut v.max_steps, 16..=128).text("Max Steps"))
                            .changed();
                        v_changed |= ui
                            .add(egui::Slider::new(&mut v.gi_intensity, 0.0..=3.0).text("Surfel GI Int."))
                            .changed();

                        ui.separator();
                        ui.strong("Native Volumetric Gaussians (Track B)");
                        egui::ComboBox::from_id_salt("vol_splat_blend_mode")
                            .selected_text(format!("{:?}", v.vol_splat_blend_mode))
                            .show_ui(ui, |ui| {
                                for bm in [
                                    engine_core::render_settings::VolSplatBlendMode::Auto,
                                    engine_core::render_settings::VolSplatBlendMode::SortedAlpha,
                                    engine_core::render_settings::VolSplatBlendMode::Stochastic1Spp,
                                    engine_core::render_settings::VolSplatBlendMode::Stochastic4Spp,
                                ] {
                                    v_changed |= ui
                                        .selectable_value(
                                            &mut v.vol_splat_blend_mode,
                                            bm,
                                            format!("{bm:?}"),
                                        )
                                        .changed();
                                }
                            });
                        v_changed |= ui
                            .add(
                                egui::Slider::new(&mut v.vol_splat_density_scale, 0.1..=4.0)
                                    .text("Vol Splat Density"),
                            )
                            .changed();

                        ui.separator();
                        ui.strong("Global Froxel Fog (80x45x64)");
                        f_changed |= ui.checkbox(&mut f.enabled, "Enable Volumetric Fog").changed();
                        if f.enabled {
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.density, 0.0..=0.25).text("Density"))
                                .changed();
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.height_falloff, 0.0..=2.0).text("Height Falloff"))
                                .changed();
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.base_height, -4.0..=8.0).text("Base Height"))
                                .changed();
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.anisotropy, -0.8..=0.85).text("Anisotropy g"))
                                .changed();
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.max_distance, 8.0..=120.0).text("Max Distance"))
                                .changed();
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.start_distance, 0.0..=60.0).text("Start Distance"))
                                .changed();
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.start_fade_distance, 0.0..=20.0).text("Start Fade"))
                                .changed();
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.noise_strength, 0.0..=1.0).text("3D Wisp Noise"))
                                .changed();
                            f_changed |= ui
                                .add(egui::Slider::new(&mut f.ambient_intensity, 0.0..=2.0).text("Ambient Int."))
                                .changed();
                        }

                        if v_changed || f_changed {
                            self.out.commands.push((
                                EngineCommand::SetRenderSettings {
                                    patch: RenderSettingsPatch {
                                        volume: if v_changed { Some(v) } else { None },
                                        volumetric_fog: if f_changed { Some(f) } else { None },
                                        ..Default::default()
                                    },
                                },
                                Some("style:volumetrics".into()),
                            ));
                        }
                    });

                egui::CollapsingHeader::new("RenderGraph Diagnostics")
                    .default_open(false)
                    .show(ui, |ui| {
                        let gs = self.host.renderer.last_graph_stats();
                        let ps = self.host.renderer.last_pool_stats();
                        let bc = self.host.renderer.bind_cache_stats();
                        ui.small(format!(
                            "Passes: {} live / {} culled (total {})",
                            gs.live_passes, gs.culled_passes, gs.total_passes
                        ));
                        ui.small(format!(
                            "Pool: {} tex ({} reused, {} aliased), {} buf",
                            ps.pooled_textures,
                            ps.textures_reused_this_frame,
                            ps.textures_aliased_this_frame,
                            ps.pooled_buffers
                        ));
                        ui.small(format!(
                            "BindCache: {} entries | {} hits / {} misses",
                            bc.entries, bc.hits, bc.misses
                        ));
                    });
            });
    }

    fn ui_world_settings(&mut self, ui: &mut egui::Ui) {
        let s = self.host.state.settings.clone();
        let mut res = self.host.state.bake_resolution;

        egui::ScrollArea::vertical()
            .id_salt("world_settings_scroll")
            .show(ui, |ui| {
                egui::CollapsingHeader::new("MPM Unified Physics")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.label(format!(
                            "Particles: {} | Rigids: {} | Cloth: {} | Fields: {}",
                            self.host.mpm.particle_count(),
                            self.host.mpm.rigid_body_count(),
                            self.host.mpm.cloth_sheet_count(),
                            self.host.mpm.force_field_count(),
                        ));
                        ui.add(
                            egui::Slider::new(&mut self.host.mpm.gravity[1], -25.0..=5.0)
                                .text("Gravity Y"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.host.mpm.substeps_per_tick, 4..=24)
                                .text("Substeps"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.host.mpm.damping, 0.0..=4.0)
                                .text("Damping"),
                        );
                        if ui.button("💥 Trigger Center Impulse").clicked() {
                            self.out.commands.push((
                                EngineCommand::ApplyImpulse {
                                    pos: [0.0, 0.6, 0.2],
                                    impulse: [0.0, 5.5, 0.0],
                                    radius: 1.8,
                                },
                                None,
                            ));
                        }
                    });

                egui::CollapsingHeader::new("SDF Baker")
                    .default_open(true)
                    .show(ui, |ui| {
                        if ui
                            .add(egui::Slider::new(&mut res, 0.05..=0.28).text("Bake Res"))
                            .changed()
                        {
                            self.host.state.bake_resolution = res;
                        }
                        if ui.button("Re-bake SDF World").clicked() {
                            self.out
                                .commands
                                .push((EngineCommand::RebakeSdf { resolution: res }, None));
                        }
                    });

                egui::CollapsingHeader::new("Render Pipeline & Export")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Sorter:");
                            if ui
                                .selectable_label(s.sort_mode == SortMode::GpuRadix, "GPU Radix")
                                .clicked()
                            {
                                self.out.commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            sort_mode: Some(SortMode::GpuRadix),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }
                            if ui
                                .selectable_label(s.sort_mode == SortMode::CpuCounting, "CPU Counting")
                                .clicked()
                            {
                                self.out.commands.push((
                                    EngineCommand::SetRenderSettings {
                                        patch: RenderSettingsPatch {
                                            sort_mode: Some(SortMode::CpuCounting),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }
                        });

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            if ui.button("Export 1:1 PNG").clicked() {
                                if let Some(p) = rfd::FileDialog::new()
                                    .set_file_name("pixel_gs_native.png")
                                    .add_filter("PNG", &["png"])
                                    .save_file()
                                {
                                    self.out.export_png_native = Some(p);
                                }
                            }
                            if ui.button("Export Upscaled PNG").clicked() {
                                if let Some(p) = rfd::FileDialog::new()
                                    .set_file_name("pixel_gs_upscaled.png")
                                    .add_filter("PNG", &["png"])
                                    .save_file()
                                {
                                    self.out.export_png_upscaled = Some(p);
                                }
                            }
                        });
                    });
            });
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
