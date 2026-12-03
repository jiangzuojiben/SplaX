pub mod components_ui;

use engine_anim::{AnimInspectSnapshot, AnimPlayerComp, SkeletonComp};
use engine_assets::codecs::{AssetFormat, GltfExportMode};
use engine_audio::{
    AudioBankComp, AudioBankRuntime, AudioListenerComp, AudioListenerRuntime, AudioRoomComp,
    AudioRoomRuntime, AudioSourceComp, AudioSourceRuntime,
};
use engine_chemistry::{ChemistryInspectSnapshot, EnvironmentFieldComp};
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_destruct::{DestructInspectSnapshot, DestructibleVoxelComp};
use engine_ecs::components::{ClothSheetComp, EntityId, GlobalTransform, ParticleVolumeComp};
use engine_ecs::world::{EntityBlueprint, EntityPatch, GameWorld};
use engine_gameplay::{
    CharacterControllerComp, CharacterInspectSnapshot, NavAgentComp, NavAgentInspectSnapshot,
    NavGridComp, NavGridInspectSnapshot, TriggerInspectSnapshot, TriggerVolumeComp,
};
use engine_gas::{AbilitySystemComp, GasInspectSnapshot};
use glam::{Mat4, Vec3};
use std::path::PathBuf;

/// Per-frame output returned by a component inspector body.
#[derive(Default)]
pub struct ComponentEditOut {
    pub patch: Option<EntityPatch>,
    pub coalesce_key: Option<String>,
}

/// Read-only viewport/scene context supplied to component inspectors each frame
/// (used by `CameraInspector` for "Align to Viewport" and by `AbilitySystemInspector` for live Play debugging).
#[derive(Clone, Debug)]
pub struct InspectorViewportContext {
    pub editor_camera: OrbitCamera,
    pub preview_game_camera: bool,
    pub active_primary_camera_id: Option<EntityId>,
    pub parent_global: Option<Mat4>,
    pub active_in_hierarchy: bool,
    pub is_playing: bool,
    pub gas_snapshot: Option<GasInspectSnapshot>,
    pub anim_snapshot: Option<AnimInspectSnapshot>,
    pub chem_snapshot: Option<ChemistryInspectSnapshot>,
    pub destruct_snapshot: Option<DestructInspectSnapshot>,
    pub char_snapshot: Option<CharacterInspectSnapshot>,
    pub trigger_snapshot: Option<TriggerInspectSnapshot>,
    pub nav_grid_snapshot: Option<NavGridInspectSnapshot>,
    pub nav_agent_snapshot: Option<NavAgentInspectSnapshot>,
    pub audio_listener_rt: Option<AudioListenerRuntime>,
    pub audio_source_rt: Option<AudioSourceRuntime>,
    pub audio_room_rt: Option<AudioRoomRuntime>,
    pub audio_bank_rt: Option<AudioBankRuntime>,
    /// Scene-wide known Wwise/Native audio event names (from `AudioBankComp` event_map).
    pub audio_known_events: Vec<String>,
    /// Scene skeleton catalog `(entity_id, name, bone_and_socket_names)` for `BoneSocketInspector`.
    pub skeleton_entities: Vec<(EntityId, String, Vec<String>)>,
    /// Nearest ancestor entity with `SkeletonComp` for the currently selected entity (for `(Auto Ancestor)`).
    pub ancestor_skeleton_id: Option<EntityId>,
}

impl Default for InspectorViewportContext {
    fn default() -> Self {
        Self {
            editor_camera: OrbitCamera::new_isometric(),
            preview_game_camera: false,
            active_primary_camera_id: None,
            parent_global: None,
            active_in_hierarchy: true,
            is_playing: false,
            gas_snapshot: None,
            anim_snapshot: None,
            chem_snapshot: None,
            destruct_snapshot: None,
            char_snapshot: None,
            trigger_snapshot: None,
            nav_grid_snapshot: None,
            nav_agent_snapshot: None,
            audio_listener_rt: None,
            audio_source_rt: None,
            audio_room_rt: None,
            audio_bank_rt: None,
            audio_known_events: Vec::new(),
            skeleton_entities: Vec::new(),
            ancestor_skeleton_id: None,
        }
    }
}

/// Persistent UI draft state for text fields and deferred high-cost particle-count sliders
/// (e.g., `ParticleEmitter.count`, `ClothSheet.cols` / `rows` commit only on drag release!).
#[derive(Default)]
pub struct InspectorUiState {
    pub editing_entity: Option<EntityId>,
    pub name_draft: String,
    pub pcg_recipe_name_draft: String,
    pub new_tag_draft: String,
    pub new_gas_tag_draft: String,
    pub new_attr_name_draft: String,
    pub new_attr_val_draft: f32,
    pub new_param_name_draft: String,
    pub new_param_val_draft: String,
    pub audio_new_sw_group: String,
    pub audio_new_sw_state: String,
    pub audio_new_rtpc_name: String,
    pub audio_new_rtpc_val: f32,
    pub audio_new_bank_name: String,
    pub emitter_count_draft: Option<usize>,
    pub cloth_cols_draft: Option<u32>,
    pub cloth_rows_draft: Option<u32>,
    pub viewport_ctx: InspectorViewportContext,
    pub pending_preview_game_camera: Option<bool>,
    pub pending_extra_commands: Vec<(EngineCommand, Option<String>)>,
    /// Optional 3D/3DGS export request emitted by `SplatAssetRefInspector` or `DestructibleVoxelInspector`:
    /// `(path, entity_filter, explicit_format, explicit_gltf_mode)`.
    pub pending_export_asset:
        Option<(PathBuf, Option<EntityId>, Option<AssetFormat>, Option<GltfExportMode>)>,
    /// Optional non-fatal status/error message emitted by inspector file actions.
    pub pending_status_message: Option<String>,
}

impl InspectorUiState {
    pub fn sync_for_entity(&mut self, id: EntityId, bp: &EntityBlueprint) {
        if self.editing_entity != Some(id) {
            self.editing_entity = Some(id);
            self.name_draft = bp.name.clone();
            self.pcg_recipe_name_draft = bp
                .get_comp::<engine_pcg::PcgWorldComp>("pcg_world")
                .map(|p| p.recipe.name)
                .unwrap_or_default();
            self.new_tag_draft.clear();
            self.new_gas_tag_draft.clear();
            self.new_attr_name_draft.clear();
            self.new_attr_val_draft = 0.0;
            self.new_param_name_draft.clear();
            self.new_param_val_draft.clear();
            self.audio_new_sw_group.clear();
            self.audio_new_sw_state.clear();
            self.audio_new_rtpc_name.clear();
            self.audio_new_rtpc_val = 0.0;
            self.audio_new_bank_name.clear();
            self.emitter_count_draft = bp
                .get_comp::<ParticleVolumeComp>("particle_volume")
                .map(|e| e.count);
            self.cloth_cols_draft = bp.get_comp::<ClothSheetComp>("cloth").map(|c| c.cols);
            self.cloth_rows_draft = bp.get_comp::<ClothSheetComp>("cloth").map(|c| c.rows);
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
    /// Whether this component card exposes live Play-mode controls (such as GAS Live Debugger,
    /// Script Hot-Reload, or Game Camera Preview) and handles `is_playing` gating internally.
    fn interactive_in_play(&self) -> bool {
        false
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
    is_playing: bool,
    ui_state: &mut InspectorUiState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    let Some(sel_id) = *selected_entity else {
        ui.vertical_centered(|ui| {
            ui.add_space(16.0);
            ui.label("Select an entity in Hierarchy or click inside the Viewport.");
            ui.small("Tip: Use [+ Add Component] to assemble SDF, MPM, Light, Camera, GAS, or Luau Script nodes.");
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
    let gas_snapshot = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&AbilitySystemComp>(e)
            .ok()
            .map(|asc| asc.inspect_snapshot())
    });
    let anim_snapshot = world.hecs_entity(sel_id).and_then(|e| {
        let sk_ref = world.ecs.get::<&SkeletonComp>(e).ok();
        world
            .ecs
            .get::<&AnimPlayerComp>(e)
            .ok()
            .map(|ap| ap.inspect_snapshot(sk_ref.as_deref()))
    });
    let chem_snapshot = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&EnvironmentFieldComp>(e)
            .ok()
            .map(|ef| ef.inspect_snapshot())
    });
    let destruct_snapshot = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&DestructibleVoxelComp>(e)
            .ok()
            .map(|dv| dv.inspect_snapshot())
    });
    let char_snapshot = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&CharacterControllerComp>(e)
            .ok()
            .map(|cc| cc.inspect_snapshot())
    });
    let trigger_snapshot = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&TriggerVolumeComp>(e)
            .ok()
            .map(|tv| tv.inspect_snapshot())
    });
    let nav_grid_snapshot = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&NavGridComp>(e)
            .ok()
            .map(|ng| ng.inspect_snapshot())
    });
    let nav_agent_snapshot = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&NavAgentComp>(e)
            .ok()
            .map(|na| na.inspect_snapshot())
    });
    let audio_listener_rt = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&AudioListenerComp>(e)
            .ok()
            .map(|al| al.runtime.clone())
    });
    let audio_source_rt = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&AudioSourceComp>(e)
            .ok()
            .map(|asrc| asrc.runtime.clone())
    });
    let audio_room_rt = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&AudioRoomComp>(e)
            .ok()
            .map(|ar| ar.runtime.clone())
    });
    let audio_bank_rt = world.hecs_entity(sel_id).and_then(|e| {
        world
            .ecs
            .get::<&AudioBankComp>(e)
            .ok()
            .map(|ab| ab.runtime.clone())
    });
    let mut audio_known_events: Vec<String> = engine_audio::default_gameplay_event_map()
        .into_iter()
        .map(|m| m.event_name)
        .collect();
    for &eid in world.entity_ids() {
        if let Some(e) = world.hecs_entity(eid) {
            if let Ok(ab) = world.ecs.get::<&AudioBankComp>(e) {
                for rule in &ab.event_map {
                    if !audio_known_events
                        .iter()
                        .any(|x| x.eq_ignore_ascii_case(&rule.event_name))
                    {
                        audio_known_events.push(rule.event_name.clone());
                    }
                }
            }
        }
    }
    audio_known_events.sort();
    let mut skeleton_entities = Vec::new();
    for &eid in world.entity_ids() {
        if let Some(e) = world.hecs_entity(eid) {
            if let Ok(sk) = world.ecs.get::<&SkeletonComp>(e) {
                let name = world
                    .entity_summary(eid)
                    .map(|s| s.name)
                    .unwrap_or_else(|| format!("Skeleton_{}", eid.0));
                let mut targets: Vec<String> =
                    sk.rig.sockets.iter().map(|s| s.name.clone()).collect();
                for b in &sk.rig.bones {
                    if !targets.iter().any(|t| t == &b.name) {
                        targets.push(b.name.clone());
                    }
                }
                skeleton_entities.push((eid, name, targets));
            }
        }
    }
    let mut ancestor_skeleton_id = None;
    let mut cursor = bp.parent;
    for _ in 0..64 {
        let Some(pid) = cursor else {
            break;
        };
        if let Some(pe) = world.hecs_entity(pid) {
            if world.ecs.get::<&SkeletonComp>(pe).is_ok() {
                ancestor_skeleton_id = Some(pid);
                break;
            }
            cursor = world.ecs.get::<&engine_ecs::components::Parent>(pe).ok().map(|p| p.0);
        } else {
            break;
        }
    }
    ui_state.viewport_ctx = InspectorViewportContext {
        editor_camera: editor_camera.clone(),
        preview_game_camera: *preview_game_camera,
        active_primary_camera_id,
        parent_global,
        active_in_hierarchy,
        is_playing,
        gas_snapshot,
        anim_snapshot,
        chem_snapshot,
        destruct_snapshot,
        char_snapshot,
        trigger_snapshot,
        nav_grid_snapshot,
        nav_agent_snapshot,
        audio_listener_rt,
        audio_source_rt,
        audio_room_rt,
        audio_bank_rt,
        audio_known_events,
        skeleton_entities,
        ancestor_skeleton_id,
    };
    ui_state.pending_preview_game_camera = None;
    ui_state.pending_extra_commands.clear();

    egui::ScrollArea::vertical()
        .id_salt("entity_inspector_scroll")
        .show(ui, |ui| {
            if is_playing {
                egui::Frame::group(ui.style())
                    .inner_margin(egui::Margin::same(5))
                    .show(ui, |ui| {
                        ui.colored_label(
                            egui::Color32::from_rgb(90, 230, 120),
                            "▶ PLAY MODE — Inspecting live simulation (Stop to edit scene)",
                        );
                    });
                ui.add_space(4.0);
            }

            // ── 1. Entity Header: [✓] Active | Name | #id | Duplicate | Delete ──
            egui::Frame::group(ui.style())
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.add_enabled_ui(!is_playing, |ui| {
                        ui.horizontal(|ui| {
                            let mut active = bp.active;
                            let active_resp = ui
                                .checkbox(&mut active, "")
                                .on_hover_text("Toggle Node Active (cascades to children)");
                            if !is_playing && active_resp.changed() {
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
                            if !is_playing
                                && (name_resp.lost_focus()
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
                                if !is_playing
                                    && ui.small_button("🗑").on_hover_text("Delete Entity").clicked()
                                {
                                    commands_out
                                        .push((EngineCommand::DeleteEntity { id: sel_id }, None));
                                    *selected_entity = None;
                                }
                                if !is_playing
                                    && ui
                                        .small_button("⧉")
                                        .on_hover_text("Duplicate Entity")
                                        .clicked()
                                {
                                    let mut dup = bp.clone();
                                    dup.id = None;
                                    dup.name = format!("{}_Copy", bp.name);
                                    dup.transform.pos[0] += 0.35;
                                    if let Some(mut m) =
                                        dup.get_comp::<engine_splat::PixelMaterialComp>("material")
                                    {
                                        m.outline_group_id =
                                            (world.entity_count() as u16 + 15).min(60000);
                                        dup.set_comp("material", &m);
                                    }
                                    commands_out.push((
                                        EngineCommand::SpawnEntity { blueprint: dup },
                                        None,
                                    ));
                                }
                            });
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

                    ui.add_enabled_ui(!is_playing, |ui| {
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
                            if !is_playing {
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
                            if !is_playing {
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
                            }
                            let tag_resp = ui.add(
                                egui::TextEdit::singleline(&mut ui_state.new_tag_draft)
                                    .hint_text("+ tag")
                                    .desired_width(64.0),
                            );
                            let add_clicked = ui.small_button("+").clicked();
                            if !is_playing
                                && (add_clicked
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
                                if !is_playing
                                    && insp.removable()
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
                            if is_playing && !insp.interactive_in_play() {
                                ui.add_enabled_ui(false, |ui| {
                                    let _ = insp.draw_body(ui, sel_id, &bp, world_pos, ui_state);
                                });
                            } else {
                                edit_out = insp.draw_body(ui, sel_id, &bp, world_pos, ui_state);
                            }
                        });
                    });

                if !is_playing {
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
                }

                ui.add_space(4.0);
            }

            if let Some(next_preview) = ui_state.pending_preview_game_camera.take() {
                *preview_game_camera = next_preview;
            }
            if !ui_state.pending_extra_commands.is_empty() {
                commands_out.extend(ui_state.pending_extra_commands.drain(..));
            }

            // ── 3. [+ Add Component] Menu (Edit mode only) ──
            if !is_playing && !missing_components.is_empty() {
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
