use crate::audio_panel::{AudioMixerUiState, draw_audio_mixer_panel};
use crate::debug_panel::{
    DebugPanelUiState, draw_enhanced_console_panel, draw_profiler_debug_panel,
};
use crate::input_panel::{InputPanelUiState, draw_input_panel};
use crate::gizmos::GizmoSystem;
use crate::inspector::{InspectorUiState, draw_entity_inspector};
use crate::living_world_tools::{
    ChemBrushState, DestructInteractionOut, DestructToolMode, DestructToolState, ViewportToolTab,
    draw_chem_brush_toolbar, draw_destruct_tool_toolbar, find_active_chemistry_entity,
    has_active_destructible_entity, interact_and_draw_chem_brush, interact_and_draw_destruct_tool,
};
use crate::paint_tool::{
    SplatPaintInteractionOut, SplatPaintSubTool, SplatPaintToolState, draw_splat_paint_toolbar,
    interact_and_draw_splat_paint,
};
use crate::project_panel::{
    ProjectUiState, apply_project_actions, draw_content_browser_panel,
    draw_project_settings_modal, draw_project_toolbar_menu,
};
use crate::sequencer_panel::{SequencerUiState, draw_sequencer_panel};
use crate::terrain_tools::{
    TerrainBrushMode, TerrainBrushUiState, draw_terrain_brush_toolbar,
    interact_and_draw_terrain_brush,
};
use crate::timeline::{TimelineUiState, draw_timeline_panel};
use crate::viewport::EditorViewport;
use egui_dock::{DockArea, DockState, NodeIndex, Style, TabViewer};
use engine_assets::codecs::{
    AssetExportOptions, AssetFormat, AssetImportOptions, GltfExportMode,
};
use engine_audio::{AudioBankComp, AudioListenerComp, AudioRoomComp, AudioSourceComp};
use engine_chemistry::{EnvironmentFieldComp, render_heatmap_rgba8};
use engine_command::command::{
    CameraPreset, CommandSource, EngineCommand, RenderSettingsPatch, SimControl,
};
use engine_core::camera::ProjectionMode;
use engine_core::render_settings::{
    BloomSpace, ExposureMode, FootprintShape, GiTier, ShadowFilterMode, StylizationPipelineMode,
    TonemapperKind, WorkingColorSpace,
};
use engine_destruct::{DestructibleVoxelComp, VoxelRecipe};
use engine_ecs::components::{
    CameraComp, ClothPinMode, ClothSheetComp, DirectionalLightComp, EntityId, ForceFieldComp,
    ForceFieldKind, GlobalTransform, MpmBodyComp, MpmMaterialKind, PointLightComp, RectLightComp,
    SkyLightComp, SpotLightComp, Transform,
};
use engine_volume::VolumeComp;
use engine_ecs::world::{EntityBlueprint, EntityPatch, EntitySummary};
use engine_gameplay::{CharacterControllerComp, NavGridComp, TriggerVolumeComp};
use engine_render::settings::{DebugView, DitherMode, SortMode};
use engine_runtime::host::{EngineHost, EngineMode};
use engine_scene::scene_doc::{SceneDoc, resolve_picked_entity};
use engine_splat::paint::{PaintDab, PaintStrokeStyle};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::sprite_extrude::{BuiltInSprite, SpriteExtrudeComp, SpriteExtrudeProfile};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::TerrainComp;
use glam::Mat4;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EditorTab {
    Viewport,
    Hierarchy,
    Inspector,
    StyleAndPalette,
    WorldSettings,
    ConsoleAndHistory,
    Profiler,
    Timeline,
    Sequencer,
    AudioMixer,
    InputDebugger,
    ContentBrowser,
}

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
            PlayTool::OrbitPick => "🎯 Pick",
            PlayTool::RadialBlast => "💥 Blast",
            PlayTool::ThrowElastic => "🟣 Throw Jelly",
            PlayTool::ThrowRigid => "📦 Throw Crate",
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
    pub export_png_native: Option<PathBuf>,
    pub export_png_upscaled: Option<PathBuf>,
    pub export_chem_heatmap: Option<PathBuf>,
    pub viewport_hovered: bool,
    pub focus_tab: Option<EditorTab>,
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
}

impl EditorShell {
    pub fn new(ipc_endpoint: impl Into<String>) -> Self {
        let mut dock_state = DockState::new(vec![EditorTab::Viewport]);
        let surface = dock_state.main_surface_mut();
        let [_center, _right] = surface.split_right(
            NodeIndex::root(),
            0.74,
            vec![
                EditorTab::Inspector,
                EditorTab::StyleAndPalette,
                EditorTab::WorldSettings,
            ],
        );
        let [center_left, _left] =
            surface.split_left(NodeIndex::root(), 0.22, vec![EditorTab::Hierarchy]);
        let [_, _bottom] = surface.split_below(
            center_left,
            0.75,
            vec![
                EditorTab::ConsoleAndHistory,
                EditorTab::Profiler,
                EditorTab::Timeline,
                EditorTab::Sequencer,
                EditorTab::AudioMixer,
                EditorTab::InputDebugger,
                EditorTab::ContentBrowser,
            ],
        );

        Self {
            dock_state,
            selected_entity: None,
            play_tool: PlayTool::OrbitPick,
            viewport_tool_tab: ViewportToolTab::SelectGizmo,
            gizmos: GizmoSystem::default(),
            splat_paint: SplatPaintToolState::default(),
            terrain_brush: TerrainBrushUiState::default(),
            chem_brush: ChemBrushState::default(),
            destruct_tool: DestructToolState::default(),
            inspector_ui: InspectorUiState::default(),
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
        }
    }

    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        host: &mut EngineHost,
        viewport: &EditorViewport,
    ) -> EditorFrameOutput {
        let mut out = EditorFrameOutput::default();

        // Forward Play-mode (or active Rebind-listening) keyboard input to `host.input`
        let listening_rebind = matches!(
            host.enhanced_input.rebind_state,
            engine_input::RebindListenState::Listening { .. }
        );
        if (host.mode.is_playing() || listening_rebind) && !ctx.wants_keyboard_input() {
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

        // Top Unity/Unreal-style Play/Pause/Step/Stop + Undo/Redo Toolbar
        egui::TopBottomPanel::top("editor_toolbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("CodeClaw Engine");
                ui.separator();
                draw_project_toolbar_menu(ui, host, &mut self.project_ui);
                ui.separator();

                let mode = host.mode;
                let mode_color = match mode {
                    EngineMode::Edit => egui::Color32::from_rgb(100, 180, 255),
                    EngineMode::Play { paused: false } => egui::Color32::from_rgb(90, 230, 120),
                    EngineMode::Play { paused: true } => egui::Color32::from_rgb(255, 200, 80),
                };
                ui.colored_label(mode_color, format!("[{}]", mode.label()));
                ui.separator();

                if ui
                    .selectable_label(mode == EngineMode::Play { paused: false }, "▶ Play")
                    .clicked()
                {
                    out.commands.push((
                        EngineCommand::SetSimControl {
                            control: SimControl::Play,
                        },
                        None,
                    ));
                }
                if ui
                    .selectable_label(mode == EngineMode::Play { paused: true }, "⏸ Pause")
                    .clicked()
                {
                    out.commands.push((
                        EngineCommand::SetSimControl {
                            control: SimControl::Pause,
                        },
                        None,
                    ));
                }
                if ui.button("⏭ Step").clicked() {
                    out.commands.push((
                        EngineCommand::StepSim {
                            frames: 1,
                            dt: None,
                        },
                        None,
                    ));
                }
                if ui
                    .add_enabled(mode.is_playing(), egui::Button::new("⏹ Stop"))
                    .clicked()
                {
                    out.commands.push((
                        EngineCommand::SetSimControl {
                            control: SimControl::Stop,
                        },
                        None,
                    ));
                }

                ui.separator();
                if ui
                    .add_enabled(host.bus.can_undo(), egui::Button::new("↩ Undo"))
                    .clicked()
                {
                    out.commands.push((EngineCommand::Undo { steps: 1 }, None));
                }
                if ui
                    .add_enabled(host.bus.can_redo(), egui::Button::new("↪ Redo"))
                    .clicked()
                {
                    out.commands.push((EngineCommand::Redo { steps: 1 }, None));
                }

                if mode.is_playing() {
                    ui.separator();
                    for tool in [
                        PlayTool::OrbitPick,
                        PlayTool::RadialBlast,
                        PlayTool::ThrowElastic,
                        PlayTool::ThrowRigid,
                    ] {
                        if ui
                            .selectable_label(self.play_tool == tool, tool.label())
                            .clicked()
                        {
                            self.play_tool = tool;
                        }
                    }
                }

                ui.separator();
                let (vw, vh) = host.renderer.virtual_size();
                ui.label(format!(
                    "{:.1} FPS ({:.1} ms) | Splats: {} | Virt: {}x{} ({}x)",
                    host.fps_smooth,
                    host.frame_ms,
                    host.pool.splat_count,
                    vw,
                    vh,
                    host.state.settings.pixel_scale
                ));

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if !self.ipc_endpoint.is_empty() {
                        ui.small(format!("IPC: {}", self.ipc_endpoint));
                    }
                });
            });
        });

        // Bottom Status Bar
        egui::TopBottomPanel::bottom("editor_status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("Scene: {}", host.state.world.meta.name));
                ui.separator();
                ui.label(&host.status_message);
            });
        });

        // Docked Multi-Pane Workspace
        let mut viewer = StudioTabViewer {
            host,
            viewport,
            selected_entity: &mut self.selected_entity,
            play_tool: self.play_tool,
            viewport_tool_tab: &mut self.viewport_tool_tab,
            gizmos: &mut self.gizmos,
            splat_paint: &mut self.splat_paint,
            terrain_brush: &mut self.terrain_brush,
            chem_brush: &mut self.chem_brush,
            destruct_tool: &mut self.destruct_tool,
            inspector_ui: &mut self.inspector_ui,
            timeline_ui: &mut self.timeline_ui,
            sequencer_ui: &mut self.sequencer_ui,
            audio_mixer_ui: &mut self.audio_mixer_ui,
            input_panel_ui: &mut self.input_panel_ui,
            debug_panel_ui: &mut self.debug_panel_ui,
            project_ui: &mut self.project_ui,
            collapsed_nodes: &mut self.collapsed_nodes,
            checkpoint_name: &mut self.checkpoint_name,
            export_gltf_mode: &mut self.export_gltf_mode,
            out: &mut out,
        };
        DockArea::new(&mut self.dock_state)
            .style(Style::from_egui(ctx.style().as_ref()))
            .show(ctx, &mut viewer);
        draw_project_settings_modal(ctx, host, &mut self.project_ui);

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

        if let Some(tab) = out.focus_tab.take() {
            if let Some(loc) = self.dock_state.find_tab(&tab) {
                self.dock_state.set_active_tab(loc);
            }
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
        if apply_project_actions(device, queue, host, &mut self.project_ui) {
            self.reset_scene_state();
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

struct StudioTabViewer<'a> {
    host: &'a mut EngineHost,
    viewport: &'a EditorViewport,
    selected_entity: &'a mut Option<EntityId>,
    play_tool: PlayTool,
    viewport_tool_tab: &'a mut ViewportToolTab,
    gizmos: &'a mut GizmoSystem,
    splat_paint: &'a mut SplatPaintToolState,
    terrain_brush: &'a mut TerrainBrushUiState,
    chem_brush: &'a mut ChemBrushState,
    destruct_tool: &'a mut DestructToolState,
    inspector_ui: &'a mut InspectorUiState,
    timeline_ui: &'a mut TimelineUiState,
    sequencer_ui: &'a mut SequencerUiState,
    audio_mixer_ui: &'a mut AudioMixerUiState,
    input_panel_ui: &'a mut InputPanelUiState,
    debug_panel_ui: &'a mut DebugPanelUiState,
    project_ui: &'a mut ProjectUiState,
    collapsed_nodes: &'a mut HashSet<EntityId>,
    checkpoint_name: &'a mut String,
    export_gltf_mode: &'a mut GltfExportMode,
    out: &'a mut EditorFrameOutput,
}

impl TabViewer for StudioTabViewer<'_> {
    type Tab = EditorTab;

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        match tab {
            EditorTab::Viewport => "Viewport".into(),
            EditorTab::Hierarchy => "Hierarchy".into(),
            EditorTab::Inspector => "Inspector".into(),
            EditorTab::StyleAndPalette => "Style & Palette".into(),
            EditorTab::WorldSettings => "World Settings".into(),
            EditorTab::ConsoleAndHistory => "Console & History".into(),
            EditorTab::Profiler => "📊 Profiler".into(),
            EditorTab::Timeline => "Timeline".into(),
            EditorTab::Sequencer => "🎬 Sequencer".into(),
            EditorTab::AudioMixer => "🔊 Audio".into(),
            EditorTab::InputDebugger => "🎮 Input".into(),
            EditorTab::ContentBrowser => "📁 Content".into(),
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            EditorTab::Viewport => self.ui_viewport(ui),
            EditorTab::Hierarchy => self.ui_hierarchy(ui),
            EditorTab::Inspector => self.ui_inspector(ui),
            EditorTab::StyleAndPalette => self.ui_style(ui),
            EditorTab::WorldSettings => self.ui_world_settings(ui),
            EditorTab::ConsoleAndHistory => self.ui_console(ui),
            EditorTab::Profiler => {
                draw_profiler_debug_panel(ui, self.host, self.debug_panel_ui);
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
            EditorTab::ContentBrowser => {
                draw_content_browser_panel(ui, self.host, self.project_ui);
            }
        }
    }

    fn closeable(&mut self, _tab: &mut Self::Tab) -> bool {
        false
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
                .add_enabled(free_cam_enabled, egui::Button::new("⌖ Frame"))
                .on_hover_text("Frame the Editor Viewport free camera to scene bounds")
                .clicked()
            {
                self.out.commands.push((EngineCommand::FrameCamera, None));
            }

            ui.separator();

            let game_cam_tip = match (active_cam_id, active_cam_name.as_deref()) {
                (Some(cid), Some(name)) => {
                    format!("Preview scene Camera entity #{} '{}' in Viewport", cid.0, name)
                }
                _ => "No active CameraComp entity in scene (click '+ Camera' in Hierarchy)".to_string(),
            };
            if ui
                .add_enabled(
                    has_game_cam,
                    egui::SelectableLabel::new(previewing_game_cam, "📷 Game Cam"),
                )
                .on_hover_text(game_cam_tip)
                .clicked()
            {
                self.host.preview_game_camera = !self.host.preview_game_camera;
            }
            if previewing_game_cam {
                if let Some(cid) = active_cam_id {
                    let badge = format!(
                        "🔒 #{} {}",
                        cid.0,
                        active_cam_name.as_deref().unwrap_or("Camera")
                    );
                    if ui
                        .small_button(
                            egui::RichText::new(badge).color(egui::Color32::from_rgb(255, 210, 95)),
                        )
                        .on_hover_text("Viewport orbit locked to Game Camera. Click to select Camera in Inspector.")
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
                self.gizmos.visibility = self.gizmos.visibility.next();
            }

            let mut dv = self.host.state.settings.debug_view;
            let mut dv_changed = false;
            egui::ComboBox::from_id_salt("viewport_debug_view_combo")
                .width(128.0)
                .selected_text(dv.label())
                .show_ui(ui, |ui| {
                    for mode in DebugView::ALL {
                        dv_changed |= ui.selectable_value(&mut dv, mode, mode.label()).changed();
                    }
                });
            if dv_changed {
                self.out.commands.push((
                    EngineCommand::SetRenderSettings {
                        patch: RenderSettingsPatch {
                            debug_view: Some(dv),
                            ..Default::default()
                        },
                    },
                    None,
                ));
            }

            ui.separator();
            for tab in [
                ViewportToolTab::SelectGizmo,
                ViewportToolTab::SplatPaint,
                ViewportToolTab::TerrainSculpt,
                ViewportToolTab::ChemBrush,
                ViewportToolTab::DestructTool,
            ] {
                if ui
                    .selectable_label(*self.viewport_tool_tab == tab, tab.label())
                    .clicked()
                {
                    let was_painting = *self.viewport_tool_tab == ViewportToolTab::SplatPaint;
                    *self.viewport_tool_tab = tab;
                    if was_painting && tab != ViewportToolTab::SplatPaint && self.splat_paint.is_dragging() {
                        self.splat_paint.end_stroke();
                        self.out.cancel_paint_preview = true;
                    }
                    match tab {
                        ViewportToolTab::SelectGizmo => {
                            self.terrain_brush.mode = TerrainBrushMode::Off;
                            self.terrain_brush.end_stroke();
                            self.chem_brush.active = false;
                            self.chem_brush.end_stroke();
                            self.destruct_tool.mode = DestructToolMode::Off;
                        }
                        ViewportToolTab::SplatPaint => {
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
        // Studio-only 3D Debug Draw overlay (2B: never drawn on claw-player or offline render PNGs)
        self.gizmos.draw_debug_draw_queue(
            ui,
            resp.rect,
            &eff_cam,
            self.host.renderer.virtual_size(),
            &self.host.debug_draw,
        );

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
        let drag_consumed = gizmo_res.consumed_pointer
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
    }

    fn ui_hierarchy(&mut self, ui: &mut egui::Ui) {
        let is_playing = self.host.mode.is_playing();
        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal_wrapped(|ui| {
            if ui.button("+ Empty").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: format!("Node_{id_hint}"),
                            parent: *self.selected_entity,
                            ..Default::default()
                        },
                    },
                    None,
                ));
            }
            if ui.button("+ Terrain").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("Terrain_{id_hint}"),
tags: vec!["terrain".into(), "ground".into()],
..Default::default() }.with_comp("terrain", &(TerrainComp::default())),
                    },
                    None,
                ));
            }
            if ui.button("+ Sphere").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 10;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("ElasticSphere_{id_hint}"),
tags: vec!["sdf".into(), "mpm".into()],
transform: Transform {
                                pos: [0.0, 2.6, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                                shape: SdfShape::Sphere { radius: 0.42 },
                                op: CsgOp::Union,
                                modifiers: Vec::new(),
                                res_override: None,
                                splat_scale: 0.88,
                                anisotropy: 0.25,
                                jitter: 0.25,
                            })).with_comp("material", &(PixelMaterialComp {
                                color: [255, 110, 150],
                                ramp_id: 5,
                                footprint: FootprintShape::HardDisc,
                                opacity: 0.98,
                                color_noise: 0.08,
                                outline_group_id: id_hint,
                                ..Default::default()
                            })).with_comp("mpm_body", &(MpmBodyComp {
                                material: MpmMaterialKind::Elastic,
                                ..Default::default()
                            })),
                    },
                    None,
                ));
            }
            if ui.button("+ Rigid Crate").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 10;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("RigidCrate_{id_hint}"),
tags: vec!["sdf".into(), "rigid".into()],
transform: Transform {
                                pos: [0.4, 2.8, 0.2],
                                ..Default::default()
                            },
..Default::default() }.with_comp("sdf", &(ProceduralSdfComp {
                                shape: SdfShape::RoundBox {
                                    half_extents: [0.35, 0.35, 0.35],
                                    radius: 0.04,
                                },
                                op: CsgOp::Union,
                                modifiers: Vec::new(),
                                res_override: None,
                                splat_scale: 0.88,
                                anisotropy: 0.22,
                                jitter: 0.2,
                            })).with_comp("material", &(PixelMaterialComp {
                                color: [184, 111, 80],
                                ramp_id: 4,
                                footprint: FootprintShape::Square,
                                opacity: 0.98,
                                color_noise: 0.08,
                                outline_group_id: id_hint,
                                ..Default::default()
                            })).with_comp("mpm_body", &(MpmBodyComp {
                                material: MpmMaterialKind::DynamicRigid,
                                ..Default::default()
                            })),
                    },
                    None,
                ));
            }
            if ui.button("+ Cloth Flag").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: "ClothBanner".into(),
tags: vec!["cloth".into()],
transform: Transform {
                                pos: [0.0, 2.4, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("cloth", &(ClothSheetComp {
                                cols: 14,
                                rows: 10,
                                spacing: 0.10,
                                pin_mode: ClothPinMode::LeftEdge,
                                stretch_stiffness: 0.88,
                                bend_stiffness: 0.25,
                                tear_stretch_ratio: 2.4,
                            })).with_comp("material", &(PixelMaterialComp {
                                color: [228, 59, 68],
                                ramp_id: 7,
                                footprint: FootprintShape::Square,
                                opacity: 0.98,
                                outline_group_id: 30,
                                ..Default::default()
                            })).with_comp("mpm_body", &(MpmBodyComp {
                                material: MpmMaterialKind::Cloth,
                                fill_interior: false,
                                ..Default::default()
                            })),
                    },
                    None,
                ));
            }
            if ui.button("+ Wind").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: "WindField".into(),
tags: vec!["field".into()],
..Default::default() }.with_comp("force_field", &(ForceFieldComp {
                                kind: ForceFieldKind::Wind,
                                strength: 8.0,
                                radius: 12.0,
                                direction: [1.0, 0.1, 0.2],
                                enabled: true,
                            })),
                    },
                    None,
                ));
            }
            if ui.button("+ Sun").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: "DirectionalLight".into(),
tags: vec!["light".into()],
transform: Transform {
                                pos: [2.5, 3.5, 2.0],
                                rot_deg: [-42.0, 35.0, 0.0],
                                scale: [1.0; 3],
                            },
..Default::default() }.with_comp("directional_light", &(DirectionalLightComp::default())),
                    },
                    None,
                ));
            }
            if ui.button("+ Point").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: "PointLight".into(),
tags: vec!["light".into(), "point".into()],
transform: Transform {
                                pos: [0.0, 2.2, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("point_light", &(PointLightComp::default())),
                    },
                    None,
                ));
            }
            if ui.button("+ Spot").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: "SpotLight".into(),
tags: vec!["light".into(), "spot".into()],
transform: Transform {
                                pos: [-1.8, 3.2, 1.8],
                                rot_deg: [-55.0, -35.0, 0.0],
                                scale: [1.0; 3],
                            },
..Default::default() }.with_comp("spot_light", &(SpotLightComp::default())),
                    },
                    None,
                ));
            }
            if ui.button("+ Rect").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: "RectLight".into(),
tags: vec!["light".into(), "rect".into()],
transform: Transform {
                                pos: [0.0, 2.8, 2.0],
                                rot_deg: [-35.0, 0.0, 0.0],
                                scale: [1.0; 3],
                            },
..Default::default() }.with_comp("rect_light", &(RectLightComp::default())),
                    },
                    None,
                ));
            }
            if ui.button("+ Sky").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: "SkyLight".into(),
tags: vec!["light".into(), "sky".into()],
..Default::default() }.with_comp("sky_light", &(SkyLightComp::default())),
                    },
                    None,
                ));
            }
            if ui.button("+ Smoke").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: "SmokePlume".into(),
                            tags: vec!["volume".into(), "smoke".into()],
                            transform: Transform {
                                pos: [0.0, 1.4, 0.0],
                                rot_deg: [0.0; 3],
                                scale: [2.4, 2.8, 2.4],
                            },
                            ..Default::default()
                        }
                        .with_comp("volume", &VolumeComp::smoke_preset()),
                    },
                    None,
                ));
            }
            if ui.button("+ Fire").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: "Fireball".into(),
                            tags: vec!["volume".into(), "fire".into()],
                            transform: Transform {
                                pos: [0.0, 1.2, 0.0],
                                rot_deg: [0.0; 3],
                                scale: [2.0, 2.2, 2.0],
                            },
                            ..Default::default()
                        }
                        .with_comp("volume", &VolumeComp::fire_preset()),
                    },
                    None,
                ));
            }
            if ui.button("+ Cloud").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: "CumulusCloud".into(),
                            tags: vec!["volume".into(), "cloud".into()],
                            transform: Transform {
                                pos: [0.0, 2.6, 0.0],
                                rot_deg: [0.0; 3],
                                scale: [3.2, 1.8, 2.4],
                            },
                            ..Default::default()
                        }
                        .with_comp("volume", &VolumeComp::cloud_preset()),
                    },
                    None,
                ));
            }
            if ui.button("+ Fluid Sim").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: "FluidSmokeSim".into(),
                            tags: vec!["volume".into(), "fluid".into()],
                            transform: Transform {
                                pos: [0.0, 1.6, 0.0],
                                rot_deg: [0.0; 3],
                                scale: [3.0, 3.0, 2.6],
                            },
                            ..Default::default()
                        }
                        .with_comp("volume", &VolumeComp::fluid_sim_preset()),
                    },
                    None,
                ));
            }
            if ui.button("+ Gaussian Cloud").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: "GaussianCumulusCloud".into(),
                            tags: vec!["volume".into(), "gaussian_cloud".into()],
                            transform: Transform {
                                pos: [0.0, 2.8, 0.0],
                                rot_deg: [0.0; 3],
                                scale: [2.8, 1.5, 2.2],
                            },
                            ..Default::default()
                        }
                        .with_comp(
                            "splat_asset",
                            &engine_ecs::components::SplatAssetRefComp {
                                asset: engine_core::render_settings::AssetId(0),
                                source_uri: Some(
                                    "gaussian://cvol_fit:cumulus_cloud?count=280&seed=42".into(),
                                ),
                                ..Default::default()
                            },
                        )
                        .with_comp(
                            "material",
                            &PixelMaterialComp {
                                color: [246, 249, 255],
                                shading_model: engine_splat::ShadingModel::VolumetricMedia,
                                vol_density: 2.8,
                                vol_absorption: 0.75,
                                vol_phase_g_fwd: 0.72,
                                vol_phase_g_back: -0.22,
                                vol_phase_lobe_blend: 0.78,
                                vol_multi_scatter: 0.72,
                                vol_cast_shadow: true,
                                vol_receive_shadows: true,
                                ..Default::default()
                            },
                        ),
                    },
                    None,
                ));
            }
            if ui.button("+ MPM Smoke").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: "MpmSmokePlume".into(),
                            tags: vec!["volume".into(), "mpm_smoke".into()],
                            transform: Transform {
                                pos: [0.0, 0.75, 0.0],
                                rot_deg: [0.0; 3],
                                scale: [1.0; 3],
                            },
                            ..Default::default()
                        }
                        .with_comp(
                            "particle_volume",
                            &engine_ecs::components::ParticleVolumeComp {
                                half_extents: [0.55, 0.45, 0.55],
                                count: 240,
                                radius: 0.17,
                                seed: 1337,
                            },
                        )
                        .with_comp(
                            "material",
                            &PixelMaterialComp {
                                color: [216, 222, 232],
                                shading_model: engine_splat::ShadingModel::VolumetricMedia,
                                vol_density: 2.4,
                                vol_absorption: 1.05,
                                vol_phase_g_fwd: 0.58,
                                vol_phase_g_back: -0.18,
                                vol_phase_lobe_blend: 0.72,
                                vol_multi_scatter: 0.55,
                                vol_blackbody_temp_k: 2800.0,
                                vol_blackbody_intensity: 1.2,
                                vol_cast_shadow: true,
                                vol_receive_shadows: true,
                                ..Default::default()
                            },
                        )
                        .with_comp(
                            "mpm_body",
                            &MpmBodyComp {
                                material: MpmMaterialKind::Smoke,
                                density: 0.65,
                                fill_interior: false,
                                initial_velocity: [0.0, 0.85, 0.0],
                                ..Default::default()
                            },
                        ),
                    },
                    None,
                ));
            }
            if ui.button("+ Camera").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: "GameCamera".into(),
tags: vec!["camera".into()],
transform: Transform {
                                pos: [5.5, 4.5, 5.5],
                                rot_deg: [-32.0, 45.0, 0.0],
                                scale: [1.0; 3],
                            },
..Default::default() }.with_comp("camera", &(CameraComp::default())),
                    },
                    None,
                ));
            }
            if ui.button("+ Watchtower").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 20;
                let mut vox = DestructibleVoxelComp::new(
                    VoxelRecipe::Watchtower {
                        width: 10,
                        height: 16,
                        depth: 10,
                    },
                    0.20,
                );
                vox.outline_group_id = id_hint;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("Watchtower_{id_hint}"),
tags: vec!["destructible".into(), "watchtower".into()],
transform: Transform {
                                pos: [0.0, 0.0, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("destructible_voxel", &(vox)),
                    },
                    None,
                ));
            }
            if ui.button("+ WoodenBridge").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 20;
                let mut vox = DestructibleVoxelComp::new(
                    VoxelRecipe::WoodenBridge {
                        length: 18,
                        width: 4,
                        thickness: 2,
                        pillar_height: 4,
                    },
                    0.20,
                );
                vox.outline_group_id = id_hint;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("WoodenBridge_{id_hint}"),
tags: vec!["destructible".into(), "bridge".into()],
transform: Transform {
                                pos: [0.0, 0.0, 2.2],
                                ..Default::default()
                            },
..Default::default() }.with_comp("destructible_voxel", &(vox)),
                    },
                    None,
                ));
            }
            if ui.button("+ OilBarrel").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 20;
                let mut vox = DestructibleVoxelComp::new(
                    VoxelRecipe::OilBarrel {
                        radius_vox: 2,
                        height: 6,
                    },
                    0.18,
                );
                vox.outline_group_id = id_hint;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("OilBarrel_{id_hint}"),
tags: vec!["destructible".into(), "explosive".into()],
transform: Transform {
                                pos: [1.5, 0.0, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("destructible_voxel", &(vox)),
                    },
                    None,
                ));
            }
            if ui.button("+ Chemistry Field").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("ChemistryField_{id_hint}"),
tags: vec!["chemistry".into(), "environment".into()],
..Default::default() }.with_comp("environment_field", &(EnvironmentFieldComp::default())),
                    },
                    None,
                ));
            }
            if ui
                .button("+ Sprite 2D")
                .on_hover_text("Spawn a 2D Pixel Art Sprite Extrusion (Inflated 16x16 Sword)")
                .clicked()
            {
                let id_hint = self.host.state.world.entity_count() as u16 + 20;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("PixelSprite_{id_hint}"),
tags: vec!["sprite".into(), "pixel_art".into()],
transform: Transform {
                                pos: [0.0, 0.04, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("sprite_extrude", &(SpriteExtrudeComp {
                                source_uri: None,
                                builtin_sprite: BuiltInSprite::Sword,
                                profile: SpriteExtrudeProfile::Inflated {
                                    max_depth_layers: 6,
                                    roundness: 0.85,
                                },
                                outline_group_id: id_hint,
                                ..Default::default()
                            })),
                    },
                    None,
                ));
            }
            if ui
                .button("+ Character")
                .on_hover_text("Spawn a Kinematic Character Controller (KCC) capsule entity")
                .clicked()
            {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("Character_{id_hint}"),
tags: vec!["player".into(), "character".into()],
transform: Transform {
                                pos: [0.0, 0.2, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("character_controller", &(CharacterControllerComp::default(),)),
                    },
                    None,
                ));
            }
            if ui
                .button("+ Trigger")
                .on_hover_text("Spawn a pure Luau-callback spatial TriggerVolumeComp sensor")
                .clicked()
            {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("TriggerZone_{id_hint}"),
tags: vec!["trigger".into()],
transform: Transform {
                                pos: [0.0, 0.5, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("trigger_volume", &(TriggerVolumeComp::default(),)),
                    },
                    None,
                ));
            }
            if ui
                .button("+ NavGrid")
                .on_hover_text("Spawn a 2.5D layered dynamic NavGridComp pathfinding volume")
                .clicked()
            {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("NavGrid_{id_hint}"),
tags: vec!["nav".into(), "navgrid".into()],
..Default::default() }.with_comp("nav_grid", &(NavGridComp::default())),
                    },
                    None,
                ));
            }
            if ui
                .button("+ Audio Source")
                .on_hover_text("Spawn a 3D Godot/Wwise AudioSourceComp emitter")
                .clicked()
            {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("AudioSource_{id_hint}"),
tags: vec!["audio".into(), "source".into()],
transform: Transform {
                                pos: [0.0, 1.0, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("audio_source", &(AudioSourceComp::default())),
                    },
                    None,
                ));
            }
            if ui
                .button("+ Audio Listener")
                .on_hover_text("Spawn a 3D AudioListenerComp (Godot AudioListener3D / Wwise AkListener)")
                .clicked()
            {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("AudioListener_{id_hint}"),
tags: vec!["audio".into(), "listener".into()],
transform: Transform {
                                pos: [0.0, 1.6, 3.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("audio_listener", &(AudioListenerComp::default(),)),
                    },
                    None,
                ));
            }
            if ui
                .button("+ Audio Room")
                .on_hover_text("Spawn an acoustic Reverb Zone + optional Spatial Portal (AkRoom/AkPortal)")
                .clicked()
            {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("AudioRoom_{id_hint}"),
tags: vec!["audio".into(), "room".into()],
transform: Transform {
                                pos: [0.0, 1.5, 0.0],
                                ..Default::default()
                            },
..Default::default() }.with_comp("audio_room", &(AudioRoomComp::default())),
                    },
                    None,
                ));
            }
            if ui
                .button("+ Audio Bank")
                .on_hover_text("Spawn a scene AudioBankComp (Godot BusLayout + Wwise SoundBanks)")
                .clicked()
            {
                let id_hint = self.host.state.world.entity_count() as u16 + 1;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint { name: format!("AudioBank_{id_hint}"),
tags: vec!["audio".into(), "bank".into()],
..Default::default() }.with_comp("audio_bank", &(AudioBankComp::default())),
                    },
                    None,
                ));
            }
            });
        });

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Open Asset...")
                .on_hover_text("Open a scene (.ron/.json) or any 3D/3DGS asset (.glb/.gltf/.obj/.vox/.spz/.compressed.ply/.ply/.splat/.bin)")
                .clicked()
            {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(
                        "Scenes, 3D & 3DGS Assets",
                        &[
                            "ron", "json", "glb", "gltf", "obj", "vox", "spz", "gsz", "ply",
                            "splat", "bin",
                        ],
                    )
                    .pick_file()
                {
                    self.out.open_file = Some(p);
                }
            }
            if ui
                .add_enabled(!self.host.mode.is_playing(), egui::Button::new("Import 3D..."))
                .on_hover_text("Import a 3D or compressed 3DGS file as a new entity in the current scene (Undo/Redo-safe)")
                .clicked()
            {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(
                        "3D & 3DGS Assets",
                        &["glb", "gltf", "obj", "vox", "spz", "gsz", "ply", "splat", "bin"],
                    )
                    .pick_file()
                {
                    self.out.import_3d_asset = Some(p);
                }
            }
            ui.menu_button("Export 3D ▾", |ui| {
                let scene_name = self.host.state.world.meta.name.clone();
                let choices: &[(&str, AssetFormat, Option<GltfExportMode>, &str, &str)] = &[
                    ("glTF Binary — Triangle Mesh (.glb)", AssetFormat::Glb, Some(GltfExportMode::TriangleMesh), "glb", "glTF Binary (.glb)"),
                    ("glTF Binary — KHR_gaussian_splatting (.glb)", AssetFormat::Glb, Some(GltfExportMode::GaussianSplat), "glb", "glTF Binary (.glb)"),
                    ("glTF Binary — KHR_gs + SPZ v3 (.glb)", AssetFormat::Glb, Some(GltfExportMode::GaussianSplatSpz), "glb", "glTF Binary (.glb)"),
                    ("Niantic SPZ v3 (.spz)", AssetFormat::Spz, None, "spz", "Niantic SPZ (.spz)"),
                    ("PlayCanvas Compressed PLY (.compressed.ply)", AssetFormat::CompressedPly, None, "compressed.ply", "Compressed PLY (.compressed.ply)"),
                    ("Standard 3DGS PLY (.ply)", AssetFormat::Ply, None, "ply", "3DGS PLY (.ply)"),
                    ("Antimatter15 Splat (.splat)", AssetFormat::DotSplat, None, "splat", "Splat (.splat)"),
                    ("Wavefront OBJ (.obj)", AssetFormat::Obj, None, "obj", "Wavefront OBJ (.obj)"),
                    ("MagicaVoxel VOX (.vox)", AssetFormat::Vox, None, "vox", "MagicaVoxel (.vox)"),
                    ("glTF JSON (.gltf)", AssetFormat::Gltf, None, "gltf", "glTF JSON (.gltf)"),
                    ("CodeClaw / Ink Raw (.bin)", AssetFormat::InkRaw, None, "bin", "Raw 64B (.bin)"),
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
                            self.out.export_3d_asset = Some((
                                p,
                                None,
                                Some(fmt),
                                gmode.unwrap_or(*self.export_gltf_mode),
                            ));
                        }
                    }
                }
            });
            egui::ComboBox::from_id_salt("studio_export_glb_mode")
                .width(96.0)
                .selected_text(match *self.export_gltf_mode {
                    GltfExportMode::TriangleMesh => "GLB: Mesh",
                    GltfExportMode::GaussianSplat => "GLB: 3DGS",
                    GltfExportMode::GaussianSplatSpz => "GLB: SPZ",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        self.export_gltf_mode,
                        GltfExportMode::TriangleMesh,
                        "GLB: Triangle Mesh (Universal)",
                    );
                    ui.selectable_value(
                        self.export_gltf_mode,
                        GltfExportMode::GaussianSplat,
                        "GLB: KHR_gaussian_splatting",
                    );
                    ui.selectable_value(
                        self.export_gltf_mode,
                        GltfExportMode::GaussianSplatSpz,
                        "GLB: KHR_gs + SPZ v3",
                    );
                });
            if ui.button("Save .ron").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name("scene.ron")
                    .add_filter("RON Scene", &["ron"])
                    .save_file()
                {
                    self.out.save_ron = Some(p);
                }
            }
            if ui.button("Save .json").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .set_file_name("scene.json")
                    .add_filter("JSON Scene", &["json"])
                    .save_file()
                {
                    self.out.save_json = Some(p);
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.label("Presets:");
            for (label, id) in [
                ("Island", "floating_island"),
                ("Monolith", "retro_monolith"),
                ("Footprints", "footprint_showcase"),
                ("MPM 6-Mat", "mpm_playground"),
                ("GAS Arena", "gas_arena"),
                ("Anim Showcase", "anim_showcase"),
                ("Terrain Valley", "terrain_valley"),
                ("+ Living World", "living_world"),
                ("🎨 Authoring", "authoring_showcase"),
                ("🎮 Gameplay", "gameplay_arena"),
                ("🔊 Audio", "audio_showcase"),
            ] {
                if ui.small_button(label).clicked() {
                    self.out.commands.push((
                        EngineCommand::LoadPreset {
                            name: id.to_string(),
                        },
                        None,
                    ));
                }
            }
        });

        ui.separator();
        let entities = self.host.active_world().list_entities(None);
        let mut by_id: HashMap<EntityId, EntitySummary> = HashMap::with_capacity(entities.len());
        let mut children_map: HashMap<EntityId, Vec<EntityId>> = HashMap::new();
        let mut roots: Vec<EntityId> = Vec::new();
        for ent in entities {
            let id = ent.id;
            let parent = ent.parent;
            by_id.insert(id, ent);
            if let Some(pid) = parent {
                children_map.entry(pid).or_default().push(id);
            } else {
                roots.push(id);
            }
        }
        // Fallback: any node whose parent ID is missing becomes a root
        for (&id, ent) in &by_id {
            if let Some(pid) = ent.parent {
                if !by_id.contains_key(&pid) {
                    roots.push(id);
                }
            }
        }

        let mut visited: HashSet<EntityId> = HashSet::new();
        egui::ScrollArea::vertical()
            .id_salt("hierarchy_tree_scroll")
            .show(ui, |ui| {
                for root_id in roots {
                    self.draw_hierarchy_node(ui, root_id, 0, &by_id, &children_map, &mut visited);
                }
            });
    }

    fn draw_hierarchy_node(
        &mut self,
        ui: &mut egui::Ui,
        id: EntityId,
        depth: usize,
        by_id: &HashMap<EntityId, EntitySummary>,
        children_map: &HashMap<EntityId, Vec<EntityId>>,
        visited: &mut HashSet<EntityId>,
    ) {
        if depth > 32 || !visited.insert(id) {
            return;
        }
        let Some(ent) = by_id.get(&id) else {
            return;
        };
        let has_children = children_map
            .get(&id)
            .map(|v| !v.is_empty())
            .unwrap_or(false);
        let collapsed = self.collapsed_nodes.contains(&id);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if depth > 0 {
                ui.add_space((depth as f32) * 14.0);
            }

            if has_children {
                let arrow = if collapsed { "▸" } else { "▾" };
                if ui.small_button(arrow).clicked() {
                    if collapsed {
                        self.collapsed_nodes.remove(&id);
                    } else {
                        self.collapsed_nodes.insert(id);
                    }
                }
            } else {
                ui.add_space(16.0);
            }

            // Inline Active toggle checkbox (Unity-style: disabled during Play to protect Edit snapshot)
            let is_playing = self.host.mode.is_playing();
            let mut active = ent.active;
            let cb_resp = ui.add_enabled(
                !is_playing,
                egui::Checkbox::without_text(&mut active),
            );
            if !is_playing
                && cb_resp
                    .on_hover_text(if ent.active_in_hierarchy {
                        "Active (click to disable node)"
                    } else if ent.active {
                        "Self active, but disabled by inactive parent"
                    } else {
                        "Inactive (click to enable node)"
                    })
                    .changed()
            {
                self.out.commands.push((
                    EngineCommand::PatchEntity {
                        id,
                        patch: EntityPatch {
                            active: Some(active),
                            ..Default::default()
                        },
                    },
                    None,
                ));
            }

            let selected = *self.selected_entity == Some(id);
            let mut text = egui::RichText::new(format!("#{} {}", id.0, ent.name));
            if !ent.active_in_hierarchy {
                text = text
                    .italics()
                    .color(egui::Color32::from_rgb(125, 130, 145));
            }
            if ui.selectable_label(selected, text).clicked() {
                *self.selected_entity = Some(id);
            }

            // Compact component badges on the right
            let badges = component_badges(&ent.components);
            if !badges.is_empty() {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.small(
                        egui::RichText::new(badges).color(if ent.active_in_hierarchy {
                            egui::Color32::from_rgb(140, 185, 225)
                        } else {
                            egui::Color32::from_rgb(100, 105, 118)
                        }),
                    );
                });
            }
        });

        if has_children && !collapsed {
            if let Some(kids) = children_map.get(&id) {
                for &kid in kids {
                    self.draw_hierarchy_node(ui, kid, depth + 1, by_id, children_map, visited);
                }
            }
        }
    }

    fn ui_inspector(&mut self, ui: &mut egui::Ui) {
        let active_primary_cam_id = self.host.active_primary_camera().map(|(_, id)| id);
        let is_playing = self.host.mode.is_playing();
        let editor_cam = self.host.state.camera.clone();
        let mut preview_cam = self.host.preview_game_camera;
        draw_entity_inspector(
            ui,
            self.host.active_world(),
            self.selected_entity,
            &editor_cam,
            &mut preview_cam,
            active_primary_cam_id,
            is_playing,
            self.inspector_ui,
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
                                ("Stylized PBR Pixel", "stylized_pbr_pixel"),
                                ("HD-2D PBR", "hd2d_pbr"),
                                ("True-Color 3DGS PBR", "true_color_pbr"),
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
                        changed |= ui.checkbox(&mut p.bloom_enabled, "Karis Dual-Filter Bloom").changed();
                        if p.bloom_enabled {
                            egui::ComboBox::from_label("Bloom Space")
                                .selected_text(p.bloom_space.label())
                                .show_ui(ui, |ui| {
                                    for bs in BloomSpace::ALL {
                                        changed |= ui
                                            .selectable_value(&mut p.bloom_space, bs, bs.label())
                                            .changed();
                                    }
                                });
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.bloom_threshold, 0.2..=4.0)
                                        .text("Threshold"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut p.bloom_intensity, 0.0..=1.5)
                                        .text("Intensity"),
                                )
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut p.bloom_radius, 0.3..=2.5).text("Radius"))
                                .changed();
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

fn component_badges(comps: &[String]) -> String {
    let mut out = String::new();
    for c in comps {
        if c == "SplatAsset" {
            out.push_str("📦 ");
        } else if c == "CsgGroup" {
            out.push_str("🧩 ");
        } else if c == "ProceduralSdf" {
            out.push_str("◆ ");
        } else if c == "ParticleVolume" {
            out.push_str("✦ ");
        } else if c.starts_with("MpmBody") {
            out.push_str("⚛ ");
        } else if c == "ClothSheet" {
            out.push_str("⚑ ");
        } else if c == "ForceField" {
            out.push_str("〰 ");
        } else if c == "DirectionalLight" {
            out.push_str("☀ ");
        } else if c == "Camera" {
            out.push_str("📷 ");
        } else if c == "AbilitySystem" {
            out.push_str("⚡ ");
        } else if c == "Script" {
            out.push_str("📜 ");
        } else if c == "Skeleton" {
            out.push_str("🦴 ");
        } else if c == "AnimPlayer" {
            out.push_str("🎬 ");
        } else if c == "BoneSocket" {
            out.push_str("📌 ");
        } else if c == "Terrain" {
            out.push_str("🏔 ");
        } else if c == "PcgWorld" {
            out.push_str("PCG ");
        } else if c == "EnvironmentField" {
            out.push_str("CHEM ");
        } else if c == "DestructibleVoxel" {
            out.push_str("VOX ");
        } else if c == "SplatPaintLayer" {
            out.push_str("🎨 ");
        } else if c == "SpriteExtrude" {
            out.push_str("🖼 ");
        } else if c == "CharacterController" {
            out.push_str("🏃 ");
        } else if c == "TriggerVolume" {
            out.push_str("🎯 ");
        } else if c == "NavGrid" {
            out.push_str("🧭 ");
        } else if c == "NavAgent" {
            out.push_str("🤖 ");
        } else if c == "AudioListener" {
            out.push_str("👂 ");
        } else if c == "AudioSource" {
            out.push_str("🔊 ");
        } else if c == "AudioRoom" {
            out.push_str("🏛 ");
        } else if c == "AudioBank" {
            out.push_str("🎚 ");
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::component_badges;

    #[test]
    fn hierarchy_component_badges_include_living_world_tags() {
        let comps = vec![
            "Transform".to_string(),
            "PcgWorld".to_string(),
            "EnvironmentField".to_string(),
            "DestructibleVoxel".to_string(),
            "SplatPaintLayer".to_string(),
            "SpriteExtrude".to_string(),
            "CharacterController".to_string(),
            "TriggerVolume".to_string(),
            "NavGrid".to_string(),
            "NavAgent".to_string(),
            "AudioListener".to_string(),
            "AudioSource".to_string(),
            "AudioRoom".to_string(),
            "AudioBank".to_string(),
        ];
        let badges = component_badges(&comps);
        assert!(badges.contains("PCG"));
        assert!(badges.contains("CHEM"));
        assert!(badges.contains("VOX"));
        assert!(badges.contains("🎨"));
        assert!(badges.contains("🖼"));
        assert!(badges.contains("🏃"));
        assert!(badges.contains("🎯"));
        assert!(badges.contains("🧭"));
        assert!(badges.contains("🤖"));
        assert!(badges.contains("👂"));
        assert!(badges.contains("🔊"));
        assert!(badges.contains("🏛"));
        assert!(badges.contains("🎚"));
    }
}
