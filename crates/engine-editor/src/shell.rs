use crate::viewport::EditorViewport;
use egui_dock::{DockArea, DockState, NodeIndex, Style, TabViewer};
use engine_command::command::{
    CameraPreset, CommandSource, EngineCommand, RenderSettingsPatch, SimControl,
};
use engine_core::camera::ProjectionMode;
use engine_ecs::components::{
    ClothPinMode, ClothSheetComp, EntityId, ForceFieldComp, ForceFieldKind, MpmBodyComp,
    MpmMaterialKind, Transform,
};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_render::settings::{DebugView, DitherMode, SortMode};
use engine_runtime::host::{EngineHost, EngineMode};
use engine_scene::scene_doc::SceneDoc;
use engine_splat::scene_script::SolidNode;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::types::{AnimMode, FootprintShape};
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EditorTab {
    Viewport,
    Hierarchy,
    Inspector,
    StyleAndPalette,
    ConsoleAndHistory,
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
    pub save_ron: Option<PathBuf>,
    pub save_json: Option<PathBuf>,
    pub export_png_native: Option<PathBuf>,
    pub export_png_upscaled: Option<PathBuf>,
    pub viewport_hovered: bool,
}

pub struct EditorShell {
    dock_state: DockState<EditorTab>,
    pub selected_entity: Option<EntityId>,
    pub play_tool: PlayTool,
    pub checkpoint_name: String,
    pub ipc_endpoint: String,
}

impl EditorShell {
    pub fn new(ipc_endpoint: impl Into<String>) -> Self {
        let mut dock_state = DockState::new(vec![EditorTab::Viewport]);
        let surface = dock_state.main_surface_mut();
        let [_center, _right] = surface.split_right(
            NodeIndex::root(),
            0.74,
            vec![EditorTab::Inspector, EditorTab::StyleAndPalette],
        );
        let [center_left, _left] =
            surface.split_left(NodeIndex::root(), 0.22, vec![EditorTab::Hierarchy]);
        let [_, _bottom] =
            surface.split_below(center_left, 0.77, vec![EditorTab::ConsoleAndHistory]);

        Self {
            dock_state,
            selected_entity: None,
            play_tool: PlayTool::OrbitPick,
            checkpoint_name: "checkpoint_1".to_string(),
            ipc_endpoint: ipc_endpoint.into(),
        }
    }

    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        host: &mut EngineHost,
        viewport: &EditorViewport,
    ) -> EditorFrameOutput {
        let mut out = EditorFrameOutput::default();

        // Top Unity/Unreal-style Play/Pause/Step/Stop + Undo/Redo Toolbar
        egui::TopBottomPanel::top("editor_toolbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("CodeClaw Engine");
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
            checkpoint_name: &mut self.checkpoint_name,
            out: &mut out,
        };
        DockArea::new(&mut self.dock_state)
            .style(Style::from_egui(ctx.style().as_ref()))
            .show(ctx, &mut viewer);

        out
    }

    pub fn apply_output(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
        out: EditorFrameOutput,
    ) {
        for (cmd, coalesce) in out.commands {
            match host.execute_command(
                device,
                queue,
                CommandSource::Ui,
                cmd,
                coalesce.as_deref(),
            ) {
                Ok(receipt) => {
                    if let Some(ent) = receipt.affected_entity {
                        if host.state.world.export_blueprint(ent).is_some() {
                            self.selected_entity = Some(ent);
                        } else if self.selected_entity == Some(ent) {
                            self.selected_entity = None;
                        }
                    }
                }
                Err(err) => {
                    host.status_message = err;
                }
            }
        }

        if let Some((vx, vy)) = out.pick_virtual_px {
            let pick = host.renderer.pick_virtual_pixel(device, queue, vx, vy);
            if pick.hit {
                if let Some(ent) = host.active_world().find_by_kind_id(pick.kind_id) {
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
                self.selected_entity = None;
            }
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
    }
}

struct StudioTabViewer<'a> {
    host: &'a mut EngineHost,
    viewport: &'a EditorViewport,
    selected_entity: &'a mut Option<EntityId>,
    play_tool: PlayTool,
    checkpoint_name: &'a mut String,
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
            EditorTab::ConsoleAndHistory => "Console & History".into(),
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            EditorTab::Viewport => self.ui_viewport(ui),
            EditorTab::Hierarchy => self.ui_hierarchy(ui),
            EditorTab::Inspector => self.ui_inspector(ui),
            EditorTab::StyleAndPalette => self.ui_style(ui),
            EditorTab::ConsoleAndHistory => self.ui_console(ui),
        }
    }

    fn closeable(&mut self, _tab: &mut Self::Tab) -> bool {
        false
    }
}

impl StudioTabViewer<'_> {
    fn ui_viewport(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let ppp = ui.ctx().pixels_per_point();
        let phys_w = (avail.x * ppp).round().max(64.0) as u32;
        let phys_h = (avail.y * ppp).round().max(64.0) as u32;
        self.out.desired_viewport_size = Some((phys_w, phys_h));

        let img = egui::Image::new((self.viewport.texture_id, avail))
            .sense(egui::Sense::click_and_drag());
        let resp = ui.add(img);
        self.out.viewport_hovered = resp.hovered();

        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            self.host.state.camera.orbit(d.x, d.y);
        } else if resp.dragged_by(egui::PointerButton::Secondary)
            || resp.dragged_by(egui::PointerButton::Middle)
        {
            let d = resp.drag_delta();
            self.host.state.camera.pan(d.x, d.y, avail.y.max(1.0));
        }

        if resp.hovered() {
            let scroll = ui.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.host.state.camera.zoom(scroll * 0.03);
            }
        }

        if resp.clicked_by(egui::PointerButton::Primary) {
            if let Some(pos) = resp.interact_pointer_pos() {
                let rel = pos - resp.rect.min;
                let u = (rel.x / avail.x.max(1.0)).clamp(0.0, 1.0);
                let v = (rel.y / avail.y.max(1.0)).clamp(0.0, 1.0);
                if self.host.mode.is_playing() && self.play_tool != PlayTool::OrbitPick {
                    let aspect = avail.x.max(1.0) / avail.y.max(1.0);
                    let (ro, rd) = self.host.state.camera.screen_uv_ray(u, v, aspect);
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
                                    blueprint: EntityBlueprint {
                                        id: None,
                                        name: format!(
                                            "{}_{id_hint}",
                                            if is_rigid { "ThrownCrate" } else { "ThrownJelly" }
                                        ),
                                        tags: vec!["mpm".into(), "spawned".into()],
                                        transform: Transform {
                                            pos: spawn_p,
                                            ..Default::default()
                                        },
                                        parent: None,
                                        solid: Some(SolidNode {
                                            name: format!("Thrown_{id_hint}"),
                                            shape: if is_rigid {
                                                SdfShape::RoundBox {
                                                    half_extents: [0.32, 0.32, 0.32],
                                                    radius: 0.04,
                                                }
                                            } else {
                                                SdfShape::Sphere { radius: 0.34 }
                                            },
                                            op: CsgOp::Union,
                                            pos: spawn_p,
                                            rot_deg: [0.0; 3],
                                            scale: [1.0; 3],
                                            color: if is_rigid {
                                                [184, 111, 80]
                                            } else {
                                                [246, 117, 155]
                                            },
                                            ramp_id: if is_rigid { 4 } else { 5 },
                                            kind_id: id_hint,
                                            footprint: if is_rigid {
                                                FootprintShape::Square
                                            } else {
                                                FootprintShape::HardDisc
                                            },
                                            density: 0.98,
                                            anisotropy: 0.25,
                                            splat_scale: 0.90,
                                            jitter: 0.2,
                                            color_noise: 0.08,
                                            anim_mode: AnimMode::Static,
                                            anim_speed: 0.0,
                                            anim_range: 0.0,
                                        }),
                                        emitter: None,
                                        mpm_body: Some(MpmBodyComp {
                                            material: if is_rigid {
                                                MpmMaterialKind::DynamicRigid
                                            } else {
                                                MpmMaterialKind::Elastic
                                            },
                                            initial_velocity: vel,
                                            ..Default::default()
                                        }),
                                        cloth: None,
                                        force_field: None,
                                    },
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
        ui.horizontal_wrapped(|ui| {
            if ui.button("+ Sphere").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 10;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            id: None,
                            name: format!("ElasticSphere_{id_hint}"),
                            tags: vec!["solid".into(), "mpm".into()],
                            transform: Transform {
                                pos: [0.0, 2.6, 0.0],
                                ..Default::default()
                            },
                            parent: None,
                            solid: Some(SolidNode {
                                name: format!("ElasticSphere_{id_hint}"),
                                shape: SdfShape::Sphere { radius: 0.42 },
                                op: CsgOp::Union,
                                pos: [0.0, 2.6, 0.0],
                                rot_deg: [0.0; 3],
                                scale: [1.0; 3],
                                color: [255, 110, 150],
                                ramp_id: 5,
                                kind_id: id_hint,
                                footprint: FootprintShape::HardDisc,
                                density: 0.98,
                                anisotropy: 0.25,
                                splat_scale: 0.88,
                                jitter: 0.25,
                                color_noise: 0.08,
                                anim_mode: AnimMode::Static,
                                anim_speed: 0.0,
                                anim_range: 0.0,
                            }),
                            emitter: None,
                            mpm_body: Some(MpmBodyComp {
                                material: MpmMaterialKind::Elastic,
                                ..Default::default()
                            }),
                            cloth: None,
                            force_field: None,
                        },
                    },
                    None,
                ));
            }
            if ui.button("+ Rigid Crate").clicked() {
                let id_hint = self.host.state.world.entity_count() as u16 + 10;
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            id: None,
                            name: format!("RigidCrate_{id_hint}"),
                            tags: vec!["solid".into(), "rigid".into()],
                            transform: Transform {
                                pos: [0.4, 2.8, 0.2],
                                ..Default::default()
                            },
                            parent: None,
                            solid: Some(SolidNode {
                                name: format!("RigidCrate_{id_hint}"),
                                shape: SdfShape::RoundBox {
                                    half_extents: [0.35, 0.35, 0.35],
                                    radius: 0.04,
                                },
                                op: CsgOp::Union,
                                pos: [0.4, 2.8, 0.2],
                                rot_deg: [0.0; 3],
                                scale: [1.0; 3],
                                color: [184, 111, 80],
                                ramp_id: 4,
                                kind_id: id_hint,
                                footprint: FootprintShape::Square,
                                density: 0.98,
                                anisotropy: 0.22,
                                splat_scale: 0.88,
                                jitter: 0.2,
                                color_noise: 0.08,
                                anim_mode: AnimMode::Static,
                                anim_speed: 0.0,
                                anim_range: 0.0,
                            }),
                            emitter: None,
                            mpm_body: Some(MpmBodyComp {
                                material: MpmMaterialKind::DynamicRigid,
                                ..Default::default()
                            }),
                            cloth: None,
                            force_field: None,
                        },
                    },
                    None,
                ));
            }
            if ui.button("+ Cloth Flag").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            id: None,
                            name: "ClothBanner".into(),
                            tags: vec!["cloth".into()],
                            transform: Transform {
                                pos: [0.0, 2.4, 0.0],
                                ..Default::default()
                            },
                            parent: None,
                            solid: None,
                            emitter: None,
                            mpm_body: Some(MpmBodyComp {
                                material: MpmMaterialKind::Cloth,
                                fill_interior: false,
                                ..Default::default()
                            }),
                            cloth: Some(ClothSheetComp {
                                cols: 14,
                                rows: 10,
                                spacing: 0.10,
                                color: [228, 59, 68],
                                ramp_id: 7,
                                kind_id: 30,
                                footprint: FootprintShape::Square,
                                pin_mode: ClothPinMode::LeftEdge,
                                stretch_stiffness: 0.88,
                                bend_stiffness: 0.25,
                                tear_stretch_ratio: 2.4,
                            }),
                            force_field: None,
                        },
                    },
                    None,
                ));
            }
            if ui.button("+ Wind").clicked() {
                self.out.commands.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            id: None,
                            name: "WindField".into(),
                            tags: vec!["field".into()],
                            transform: Transform::default(),
                            parent: None,
                            solid: None,
                            emitter: None,
                            mpm_body: None,
                            cloth: None,
                            force_field: Some(ForceFieldComp {
                                kind: ForceFieldKind::Wind,
                                strength: 8.0,
                                radius: 12.0,
                                direction: [1.0, 0.1, 0.2],
                                enabled: true,
                            }),
                        },
                    },
                    None,
                ));
            }
        });

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Open Asset...").clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("Scenes & Splats", &["ron", "json", "splat", "ply", "bin"])
                    .pick_file()
                {
                    self.out.open_file = Some(p);
                }
            }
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
        egui::ScrollArea::vertical().show(ui, |ui| {
            for ent in entities {
                let selected = *self.selected_entity == Some(ent.id);
                let prefix = if ent.parent.is_some() { "  ↳ " } else { "" };
                let label = format!("{prefix}#{} {}", ent.id.0, ent.name);
                if ui.selectable_label(selected, label).clicked() {
                    *self.selected_entity = Some(ent.id);
                }
            }
        });
    }

    fn ui_inspector(&mut self, ui: &mut egui::Ui) {
        let Some(sel_id) = *self.selected_entity else {
            ui.label("Select an entity in Hierarchy or click inside the Viewport.");
            return;
        };
        let Some(bp) = self.host.state.world.export_blueprint(sel_id) else {
            *self.selected_entity = None;
            return;
        };

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.strong(format!("Entity #{} — {}", sel_id.0, bp.name));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("🗑 Delete").clicked() {
                        self.out
                            .commands
                            .push((EngineCommand::DeleteEntity { id: sel_id }, None));
                        *self.selected_entity = None;
                    }
                });
            });
            ui.separator();

            // Transform editor (routed via CommandBus with slider coalescing!)
            let mut tr = bp.transform;
            let mut tr_changed = false;
            ui.label("Transform");
            ui.horizontal(|ui| {
                ui.label("Pos");
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.pos[0]).speed(0.05)).changed();
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.pos[1]).speed(0.05)).changed();
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.pos[2]).speed(0.05)).changed();
            });
            ui.horizontal(|ui| {
                ui.label("Rot");
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.rot_deg[0]).speed(1.0)).changed();
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.rot_deg[1]).speed(1.0)).changed();
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.rot_deg[2]).speed(1.0)).changed();
            });
            ui.horizontal(|ui| {
                ui.label("Scl");
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.scale[0]).speed(0.02)).changed();
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.scale[1]).speed(0.02)).changed();
                tr_changed |= ui.add(egui::DragValue::new(&mut tr.scale[2]).speed(0.02)).changed();
            });
            if tr_changed {
                self.out.commands.push((
                    EngineCommand::PatchEntity {
                        id: sel_id,
                        patch: EntityPatch {
                            transform: Some(tr),
                            ..Default::default()
                        },
                    },
                    Some(format!("tr:{}", sel_id.0)),
                ));
            }

            ui.separator();
            // MPM Body editor
            let mut has_mpm = bp.mpm_body.is_some();
            if ui.checkbox(&mut has_mpm, "MPM Physics Body").changed() {
                let next = if has_mpm {
                    Some(MpmBodyComp::default())
                } else {
                    None
                };
                self.out.commands.push((
                    EngineCommand::PatchEntity {
                        id: sel_id,
                        patch: EntityPatch {
                            mpm_body: Some(next),
                            ..Default::default()
                        },
                    },
                    None,
                ));
            }
            if let Some(mut mpm) = bp.mpm_body.clone() {
                let mut mpm_changed = false;
                egui::ComboBox::from_label("Material")
                    .selected_text(format!("{:?}", mpm.material))
                    .show_ui(ui, |ui| {
                        for mat in [
                            MpmMaterialKind::Elastic,
                            MpmMaterialKind::Fluid,
                            MpmMaterialKind::Sand,
                            MpmMaterialKind::Snow,
                            MpmMaterialKind::DynamicRigid,
                            MpmMaterialKind::KinematicRigid,
                            MpmMaterialKind::Cloth,
                        ] {
                            if ui
                                .selectable_value(&mut mpm.material, mat, format!("{mat:?}"))
                                .changed()
                            {
                                mpm_changed = true;
                            }
                        }
                    });
                mpm_changed |= ui
                    .add(egui::Slider::new(&mut mpm.youngs_modulus, 100.0..=20000.0).text("Young E"))
                    .changed();
                mpm_changed |= ui
                    .add(egui::Slider::new(&mut mpm.density, 0.2..=5.0).text("Density"))
                    .changed();
                mpm_changed |= ui
                    .checkbox(&mut mpm.fill_interior, "Volumetric Interior Fill")
                    .changed();
                if mpm_changed {
                    self.out.commands.push((
                        EngineCommand::PatchEntity {
                            id: sel_id,
                            patch: EntityPatch {
                                mpm_body: Some(Some(mpm)),
                                ..Default::default()
                            },
                        },
                        Some(format!("mpm:{}", sel_id.0)),
                    ));
                }
            }

            if let Some(mut ff) = bp.force_field.clone() {
                ui.separator();
                ui.label("Force Field");
                let mut changed = false;
                changed |= ui.checkbox(&mut ff.enabled, "Enabled").changed();
                changed |= ui
                    .add(egui::Slider::new(&mut ff.strength, -30.0..=30.0).text("Strength"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut ff.radius, 0.5..=25.0).text("Radius"))
                    .changed();
                if changed {
                    self.out.commands.push((
                        EngineCommand::PatchEntity {
                            id: sel_id,
                            patch: EntityPatch {
                                force_field: Some(Some(ff)),
                                ..Default::default()
                            },
                        },
                        Some(format!("ff:{}", sel_id.0)),
                    ));
                }
            }
        });
    }

    fn ui_style(&mut self, ui: &mut egui::Ui) {
        let mut s = self.host.state.settings.clone();
        let mut res = self.host.state.bake_resolution;

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.collapsing("SDF Baker", |ui| {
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

            egui::CollapsingHeader::new("MPM Unified Physics")
                .default_open(self.host.mpm.particle_count() > 0)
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
                        egui::Slider::new(&mut self.host.mpm.damping, 0.0..=4.0).text("Damping"),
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

            egui::CollapsingHeader::new("Palette & Live Sun")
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

                    if ui
                        .add(egui::Slider::new(&mut s.sun_azimuth_deg, -180.0..=180.0).text("Sun Az"))
                        .changed()
                    {
                        self.out.commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    sun_azimuth_deg: Some(s.sun_azimuth_deg),
                                    ..Default::default()
                                },
                            },
                            Some("style:sun_az".into()),
                        ));
                    }
                    if ui
                        .add(egui::Slider::new(&mut s.sun_elevation_deg, 5.0..=89.0).text("Sun El"))
                        .changed()
                    {
                        self.out.commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    sun_elevation_deg: Some(s.sun_elevation_deg),
                                    ..Default::default()
                                },
                            },
                            Some("style:sun_el".into()),
                        ));
                    }
                });

            egui::CollapsingHeader::new("Camera, Pipeline & Export")
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(
                                self.host.state.camera.projection == ProjectionMode::Orthographic,
                                "Isometric",
                            )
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
                            .selectable_label(
                                self.host.state.camera.projection == ProjectionMode::Perspective,
                                "Perspective",
                            )
                            .clicked()
                        {
                            self.out.commands.push((
                                EngineCommand::SetCameraPreset {
                                    preset: CameraPreset::Perspective,
                                },
                                None,
                            ));
                        }
                        if ui.button("Frame").clicked() {
                            self.out.commands.push((EngineCommand::FrameCamera, None));
                        }
                    });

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

                    let mut dv_changed = false;
                    egui::ComboBox::from_label("Debug View")
                        .selected_text(s.debug_view.label())
                        .show_ui(ui, |ui| {
                            for dv in DebugView::ALL {
                                dv_changed |=
                                    ui.selectable_value(&mut s.debug_view, dv, dv.label()).changed();
                            }
                        });
                    if dv_changed {
                        self.out.commands.push((
                            EngineCommand::SetRenderSettings {
                                patch: RenderSettingsPatch {
                                    debug_view: Some(s.debug_view),
                                    ..Default::default()
                                },
                            },
                            None,
                        ));
                    }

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

    fn ui_console(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.host.reloader.enabled, "Hot-Reload");
            ui.label(&self.host.reloader.last_status);
            ui.separator();
            ui.add(egui::TextEdit::singleline(self.checkpoint_name).desired_width(110.0));
            if ui.button("Save Checkpoint").clicked() {
                self.out.commands.push((
                    EngineCommand::Checkpoint {
                        name: self.checkpoint_name.clone(),
                    },
                    None,
                ));
            }
            if ui.button("Rollback").clicked() {
                self.out.commands.push((
                    EngineCommand::Rollback {
                        name: self.checkpoint_name.clone(),
                    },
                    None,
                ));
            }
        });
        ui.separator();

        egui::ScrollArea::vertical()
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for entry in self.host.bus.recent_log() {
                    let (tag, color) = match entry.source {
                        CommandSource::Ui => ("[User]", egui::Color32::from_rgb(100, 210, 255)),
                        CommandSource::Rpc | CommandSource::Cli => {
                            ("[Agent]", egui::Color32::from_rgb(255, 190, 80))
                        }
                        CommandSource::Replay => {
                            ("[Replay]", egui::Color32::from_rgb(180, 140, 255))
                        }
                    };
                    ui.horizontal(|ui| {
                        ui.colored_label(color, tag);
                        ui.label(format!("#{} {}", entry.id, entry.label));
                    });
                }
            });
    }
}
