pub mod components_ui;

use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EntityId, GlobalTransform};
use engine_ecs::world::{EntityBlueprint, EntityPatch, GameWorld};
use glam::{Mat4, Vec3};

/// Per-frame output returned by a component inspector body.
#[derive(Default)]
pub struct ComponentEditOut {
    pub patch: Option<EntityPatch>,
    pub coalesce_key: Option<String>,
}

/// Read-only viewport/scene context supplied to component inspectors each frame
/// (used by `CameraInspector` for "Align to Viewport" and "Preview in Viewport").
#[derive(Clone, Debug)]
pub struct InspectorViewportContext {
    pub editor_camera: OrbitCamera,
    pub preview_game_camera: bool,
    pub active_primary_camera_id: Option<EntityId>,
    pub parent_global: Option<Mat4>,
    pub active_in_hierarchy: bool,
}

impl Default for InspectorViewportContext {
    fn default() -> Self {
        Self {
            editor_camera: OrbitCamera::new_isometric(),
            preview_game_camera: false,
            active_primary_camera_id: None,
            parent_global: None,
            active_in_hierarchy: true,
        }
    }
}

/// Persistent UI draft state for text fields and deferred high-cost particle-count sliders
/// (e.g., `ParticleEmitter.count`, `ClothSheet.cols` / `rows` commit only on drag release!).
#[derive(Default)]
pub struct InspectorUiState {
    pub editing_entity: Option<EntityId>,
    pub name_draft: String,
    pub new_tag_draft: String,
    pub emitter_count_draft: Option<usize>,
    pub cloth_cols_draft: Option<u32>,
    pub cloth_rows_draft: Option<u32>,
    pub viewport_ctx: InspectorViewportContext,
    pub pending_preview_game_camera: Option<bool>,
}

impl InspectorUiState {
    pub fn sync_for_entity(&mut self, id: EntityId, bp: &EntityBlueprint) {
        if self.editing_entity != Some(id) {
            self.editing_entity = Some(id);
            self.name_draft = bp.name.clone();
            self.new_tag_draft.clear();
            self.emitter_count_draft = bp.particle_volume.as_ref().map(|e| e.count);
            self.cloth_cols_draft = bp.cloth.as_ref().map(|c| c.cols);
            self.cloth_rows_draft = bp.cloth.as_ref().map(|c| c.rows);
        }
    }
}

/// Pluggable Component Inspector Card contract.
/// Adding a new ECS component to the Inspector only requires implementing this trait
/// and adding it to `registered_component_inspectors()`.
pub trait ComponentInspector {
    fn type_id(&self) -> &'static str;
    fn title(&self) -> &'static str;
    fn icon(&self) -> &'static str;
    fn removable(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool;
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch;
    fn remove(&self) -> EntityPatch;
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut;
}

/// Draw the full Entity Inspector (Active Header + Tags/Parent + Component Cards + `+ Add Component`).
pub fn draw_entity_inspector(
    ui: &mut egui::Ui,
    world: &GameWorld,
    selected_entity: &mut Option<EntityId>,
    editor_camera: &OrbitCamera,
    preview_game_camera: &mut bool,
    active_primary_camera_id: Option<EntityId>,
    ui_state: &mut InspectorUiState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    let Some(sel_id) = *selected_entity else {
        ui.vertical_centered(|ui| {
            ui.add_space(16.0);
            ui.label("Select an entity in Hierarchy or click inside the Viewport.");
            ui.small("Tip: Use [+ Add Component] to assemble SDF, Emitter, Cloth, MPM, Light, or Camera nodes.");
        });
        return;
    };

    let Some(bp) = world.export_blueprint(sel_id) else {
        *selected_entity = None;
        return;
    };
    ui_state.sync_for_entity(sel_id, &bp);

    let active_in_hierarchy = world.is_effective_active(sel_id);
    let world_pos = world
        .hecs_entity(sel_id)
        .and_then(|e| world.ecs.get::<&GlobalTransform>(e).ok().map(|g| g.0.transform_point3(Vec3::ZERO)));
    let parent_global = bp.parent.and_then(|pid| {
        world
            .hecs_entity(pid)
            .and_then(|pe| world.ecs.get::<&GlobalTransform>(pe).ok().map(|g| g.0))
    });
    ui_state.viewport_ctx = InspectorViewportContext {
        editor_camera: editor_camera.clone(),
        preview_game_camera: *preview_game_camera,
        active_primary_camera_id,
        parent_global,
        active_in_hierarchy,
    };
    ui_state.pending_preview_game_camera = None;

    egui::ScrollArea::vertical()
        .id_salt("entity_inspector_scroll")
        .show(ui, |ui| {
            // ── 1. Entity Header: [✓] Active | Name | #id | Duplicate | Delete ──
            egui::Frame::group(ui.style())
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let mut active = bp.active;
                        let active_resp = ui
                            .checkbox(&mut active, "")
                            .on_hover_text("Toggle Node Active (cascades to children)");
                        if active_resp.changed() {
                            commands_out.push((
                                EngineCommand::PatchEntity {
                                    id: sel_id,
                                    patch: EntityPatch {
                                        active: Some(active),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        // Sync name draft when not actively editing (e.g. after Undo/Redo)
                        let name_id = ui.make_persistent_id(("entity_name_edit", sel_id.0));
                        if !ui.memory(|m| m.has_focus(name_id)) && ui_state.name_draft != bp.name {
                            ui_state.name_draft = bp.name.clone();
                        }
                        let name_resp = ui.add(
                            egui::TextEdit::singleline(&mut ui_state.name_draft)
                                .id(name_id)
                                .desired_width(140.0),
                        );
                        if (name_resp.lost_focus()
                            || ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            && ui_state.name_draft != bp.name
                            && !ui_state.name_draft.trim().is_empty()
                        {
                            commands_out.push((
                                EngineCommand::PatchEntity {
                                    id: sel_id,
                                    patch: EntityPatch {
                                        name: Some(ui_state.name_draft.trim().to_string()),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }

                        ui.weak(format!("#{}", sel_id.0));

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("🗑").on_hover_text("Delete Entity").clicked() {
                                commands_out
                                    .push((EngineCommand::DeleteEntity { id: sel_id }, None));
                                *selected_entity = None;
                            }
                            if ui
                                .small_button("⧉")
                                .on_hover_text("Duplicate Entity")
                                .clicked()
                            {
                                let mut dup = bp.clone();
                                dup.id = None;
                                dup.name = format!("{}_Copy", bp.name);
                                dup.transform.pos[0] += 0.35;
                                if let Some(ref mut m) = dup.material {
                                    m.outline_group_id = (world.entity_count() as u16 + 15).min(60000);
                                }
                                commands_out.push((
                                    EngineCommand::SpawnEntity { blueprint: dup },
                                    None,
                                ));
                            }
                        });
                    });

                    if bp.active && !active_in_hierarchy {
                        ui.colored_label(
                            egui::Color32::from_rgb(245, 195, 70),
                            "⚠ Inactive in hierarchy (an ancestor node is disabled)",
                        );
                    } else if !bp.active {
                        ui.colored_label(
                            egui::Color32::from_rgb(155, 160, 175),
                            "Node is disabled (excluded from baking, raycast & MPM physics)",
                        );
                    }

                    ui.add_space(4.0);

                    // Parent selector (cycle-safe!)
                    ui.horizontal(|ui| {
                        ui.label("Parent:");
                        let parent_label = match bp.parent {
                            Some(pid) => world
                                .export_blueprint(pid)
                                .map(|p| format!("#{} {}", pid.0, p.name))
                                .unwrap_or_else(|| format!("#{}", pid.0)),
                            None => "(Root)".to_string(),
                        };
                        let mut next_parent: Option<Option<EntityId>> = None;
                        egui::ComboBox::from_id_salt(("parent_combo", sel_id.0))
                            .selected_text(parent_label)
                            .width(175.0)
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(bp.parent.is_none(), "(Root)")
                                    .clicked()
                                    && bp.parent.is_some()
                                {
                                    next_parent = Some(None);
                                }
                                for &cand in world.entity_ids() {
                                    if world.is_same_or_descendant(cand, sel_id) {
                                        continue;
                                    }
                                    if let Some(cbp) = world.export_blueprint(cand) {
                                        let selected = bp.parent == Some(cand);
                                        if ui
                                            .selectable_label(
                                                selected,
                                                format!("#{} {}", cand.0, cbp.name),
                                            )
                                            .clicked()
                                            && !selected
                                        {
                                            next_parent = Some(Some(cand));
                                        }
                                    }
                                }
                            });
                        if let Some(p_opt) = next_parent {
                            commands_out.push((
                                EngineCommand::PatchEntity {
                                    id: sel_id,
                                    patch: EntityPatch {
                                        parent: Some(p_opt),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                    });

                    // Tags bar (editable pills)
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Tags:");
                        let mut remove_idx: Option<usize> = None;
                        for (idx, tag) in bp.tags.iter().enumerate() {
                            if ui
                                .small_button(format!("{tag} ×"))
                                .on_hover_text("Click to remove tag")
                                .clicked()
                            {
                                remove_idx = Some(idx);
                            }
                        }
                        if let Some(idx) = remove_idx {
                            let mut next_tags = bp.tags.clone();
                            next_tags.remove(idx);
                            commands_out.push((
                                EngineCommand::PatchEntity {
                                    id: sel_id,
                                    patch: EntityPatch {
                                        tags: Some(next_tags),
                                        ..Default::default()
                                    },
                                },
                                None,
                            ));
                        }
                        let tag_resp = ui.add(
                            egui::TextEdit::singleline(&mut ui_state.new_tag_draft)
                                .hint_text("+ tag")
                                .desired_width(64.0),
                        );
                        let add_clicked = ui.small_button("+").clicked();
                        if (add_clicked
                            || (tag_resp.lost_focus()
                                && ui.input(|i| i.key_pressed(egui::Key::Enter))))
                            && !ui_state.new_tag_draft.trim().is_empty()
                        {
                            let new_tag = ui_state.new_tag_draft.trim().to_string();
                            ui_state.new_tag_draft.clear();
                            if !bp.tags.iter().any(|t| t.eq_ignore_ascii_case(&new_tag)) {
                                let mut next_tags = bp.tags.clone();
                                next_tags.push(new_tag);
                                commands_out.push((
                                    EngineCommand::PatchEntity {
                                        id: sel_id,
                                        patch: EntityPatch {
                                            tags: Some(next_tags),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }
                        }
                    });
                });

            ui.add_space(6.0);

            // ── 2. Modular Component Cards ──
            let inspectors = components_ui::registered_component_inspectors();
            let mut missing_components: Vec<&Box<dyn ComponentInspector>> = Vec::new();

            for insp in &inspectors {
                if !insp.is_present(&bp) {
                    missing_components.push(insp);
                    continue;
                }

                let mut remove_clicked = false;
                let mut edit_out = ComponentEditOut::default();

                egui::Frame::group(ui.style())
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        let header_id = ui.make_persistent_id(("comp_card", sel_id.0, insp.type_id()));
                        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
                            ui.ctx(),
                            header_id,
                            true,
                        );
                        ui.horizontal(|ui| {
                            let toggle_icon = if state.is_open() { "▾" } else { "▸" };
                            if ui
                                .button(
                                    egui::RichText::new(format!(
                                        "{toggle_icon} {} {}",
                                        insp.icon(),
                                        insp.title()
                                    ))
                                    .strong(),
                                )
                                .clicked()
                            {
                                state.toggle(ui);
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if insp.removable()
                                    && ui
                                        .small_button("✕")
                                        .on_hover_text(format!("Remove {}", insp.title()))
                                        .clicked()
                                {
                                    remove_clicked = true;
                                }
                            });
                        });

                        state.show_body_unindented(ui, |ui| {
                            ui.separator();
                            edit_out = insp.draw_body(ui, sel_id, &bp, world_pos, ui_state);
                        });
                    });

                if remove_clicked {
                    commands_out.push((
                        EngineCommand::PatchEntity {
                            id: sel_id,
                            patch: insp.remove(),
                        },
                        None,
                    ));
                } else if let Some(patch) = edit_out.patch {
                    commands_out.push((
                        EngineCommand::PatchEntity { id: sel_id, patch },
                        edit_out.coalesce_key,
                    ));
                }

                ui.add_space(4.0);
            }

            if let Some(next_preview) = ui_state.pending_preview_game_camera.take() {
                *preview_game_camera = next_preview;
            }

            // ── 3. [+ Add Component] Menu ──
            if !missing_components.is_empty() {
                ui.add_space(4.0);
                let next_kind = (world.entity_count() as u16 + 20).min(60000);
                ui.vertical_centered(|ui| {
                    ui.menu_button("➕ Add Component", |ui| {
                        for insp in &missing_components {
                            if ui
                                .button(format!("{} {}", insp.icon(), insp.title()))
                                .clicked()
                            {
                                commands_out.push((
                                    EngineCommand::PatchEntity {
                                        id: sel_id,
                                        patch: insp.add_default(&bp, next_kind),
                                    },
                                    None,
                                ));
                                ui.close_menu();
                            }
                        }
                    });
                });
            }
        });
}
