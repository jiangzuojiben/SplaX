//! UE5-style World Outliner & dockable `Place Actors` panel.
//!
//! Replaces the overloaded Hierarchy button wall with a crisp, searchable entity tree featuring
//! type-colored vector icons, visibility eye toggles, inline F2 rename, right-click context menus,
//! and Content Browser `.luau` script drag-and-drop attachment.

use crate::actor_catalog::{ActorCategory, actor_catalog};
use crate::icons::{IconKind, draw_inline_icon, paint_icon, small_icon_button};
use crate::theme;
use egui::{Color32, CornerRadius, Sense, Stroke, Ui, Vec2, pos2, vec2};
use engine_command::command::EngineCommand;
use engine_ecs::components::{EntityId, ScriptComp};
use engine_ecs::world::{EntityBlueprint, EntityPatch, EntitySummary};
use engine_runtime::host::EngineHost;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum OutlinerTypeFilter {
    #[default]
    All,
    Lights,
    Cameras,
    Geometry,
    Physics,
    VfxAndSplines,
    Audio,
    Scripts,
}

impl OutlinerTypeFilter {
    pub const ALL: &'static [OutlinerTypeFilter] = &[
        OutlinerTypeFilter::All,
        OutlinerTypeFilter::Lights,
        OutlinerTypeFilter::Cameras,
        OutlinerTypeFilter::Geometry,
        OutlinerTypeFilter::Physics,
        OutlinerTypeFilter::VfxAndSplines,
        OutlinerTypeFilter::Audio,
        OutlinerTypeFilter::Scripts,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All Types",
            Self::Lights => "Lights",
            Self::Cameras => "Cameras",
            Self::Geometry => "Geometry / Terrain",
            Self::Physics => "Physics / Destruct",
            Self::VfxAndSplines => "VFX / Splines / Seq",
            Self::Audio => "Audio",
            Self::Scripts => "Scripts",
        }
    }
}

pub struct OutlinerUiState {
    pub search: String,
    pub filter: OutlinerTypeFilter,
    pub renaming: Option<(EntityId, String)>,
    pub place_category: Option<ActorCategory>,
    pub place_search: String,
    pub quick_add_search: String,
    /// Multi-selection set (`Ctrl`/`Shift`-click) for batch CSG Boolean grouping & operations.
    pub multi_selected: Vec<EntityId>,
    /// Entity currently being dragged in the Outliner for drag-reparenting.
    pub dragged_entity: Option<EntityId>,
}

impl Default for OutlinerUiState {
    fn default() -> Self {
        Self {
            search: String::new(),
            filter: OutlinerTypeFilter::All,
            renaming: None,
            place_category: None,
            place_search: String::new(),
            quick_add_search: String::new(),
            multi_selected: Vec::new(),
            dragged_entity: None,
        }
    }
}

/// Deferred Outliner actions handled cleanly by `EditorShell`.
#[derive(Default)]
pub struct OutlinerActions {
    pub save_prefab_entity: Option<EntityId>,
    pub focus_selected: bool,
    pub attach_script_uri: Option<(EntityId, String)>,
    pub create_csg_group: Option<(Vec<EntityId>, engine_splat::sdf::CsgOp)>,
    pub freeze_to_spxg2: Option<EntityId>,
}

/// Classify an entity for its primary Outliner icon, accent color, and short badge.
pub fn entity_visual_badge(ent: &EntitySummary) -> (IconKind, Color32, &'static str) {
    let has = |k: &str| ent.components.iter().any(|c| c == k);
    if has("directional_light") || has("point_light") || has("spot_light") || has("rect_light") || has("sky_light") {
        (IconKind::Light, theme::CAT_LIGHT, "LIGHT")
    } else if has("camera") || has("virtual_camera") || has("camera_brain") {
        (IconKind::Camera, theme::CAT_SCENE, "CAM")
    } else if has("sequencer") {
        (IconKind::Sequence, theme::CAT_SEQUENCE, "SEQ")
    } else if has("vfx_emitter") || has("ribbon_trail") {
        (IconKind::Vfx, theme::CAT_VFX, "VFX")
    } else if has("spline") || has("spline_sweep") {
        (IconKind::Spline, theme::CAT_VFX, "SPL")
    } else if has("terrain") || has("pcg_world") {
        (IconKind::Terrain, theme::CAT_TERRAIN, "TERR")
    } else if has("volume") {
        (IconKind::Volume, theme::CAT_TERRAIN, "VOL")
    } else if has("environment_field") {
        (IconKind::Chem, theme::CAT_TERRAIN, "CHEM")
    } else if has("destructible_voxel") {
        (IconKind::Destruct, theme::CAT_PHYSICS, "VOX")
    } else if has("audio_source") || has("audio_listener") || has("audio_room") || has("audio_bank") {
        (IconKind::Audio, theme::CAT_AUDIO, "AUD")
    } else if has("character_controller") || has("nav_agent") || has("nav_grid") {
        (IconKind::Character, theme::CAT_GAMEPLAY, "CHAR")
    } else if has("mpm_body") || has("cloth") || has("force_field") {
        (IconKind::Physics, theme::CAT_PHYSICS, "MPM")
    } else if has("ui_canvas") || has("player_input") {
        (IconKind::Input, theme::CAT_INPUT, "UI")
    } else if has("script") || has("ability_system") {
        (IconKind::Script, theme::CAT_SCRIPT, "LUAU")
    } else if has("vegetation") {
        (IconKind::Terrain, theme::CAT_TERRAIN, "VEG")
    } else if has("geo_form") {
        (IconKind::Cube, theme::CAT_TERRAIN, "GEO")
    } else if has("arch_build") {
        (IconKind::Cube, theme::CAT_MESH, "ARCH")
    } else if has("cable_cloth") {
        (IconKind::Spline, theme::CAT_VFX, "CABLE")
    } else if has("sdf") || has("splat_asset") || has("sprite_extrude") {
        (IconKind::Cube, theme::CAT_MESH, "MESH")
    } else {
        (IconKind::Select, theme::TEXT_MUTED, "")
    }
}

fn matches_type_filter(ent: &EntitySummary, filter: OutlinerTypeFilter) -> bool {
    let has = |k: &str| ent.components.iter().any(|c| c == k);
    match filter {
        OutlinerTypeFilter::All => true,
        OutlinerTypeFilter::Lights => {
            has("directional_light") || has("point_light") || has("spot_light") || has("rect_light") || has("sky_light")
        }
        OutlinerTypeFilter::Cameras => has("camera") || has("virtual_camera") || has("camera_brain"),
        OutlinerTypeFilter::Geometry => {
            has("sdf")
                || has("splat_asset")
                || has("sprite_extrude")
                || has("terrain")
                || has("volume")
                || has("vegetation")
                || has("geo_form")
                || has("arch_build")
                || has("cable_cloth")
        }
        OutlinerTypeFilter::Physics => {
            has("mpm_body") || has("cloth") || has("destructible_voxel") || has("force_field") || has("environment_field")
        }
        OutlinerTypeFilter::VfxAndSplines => {
            has("vfx_emitter") || has("ribbon_trail") || has("spline") || has("spline_sweep") || has("sequencer")
        }
        OutlinerTypeFilter::Audio => {
            has("audio_source") || has("audio_listener") || has("audio_room") || has("audio_bank")
        }
        OutlinerTypeFilter::Scripts => has("script") || has("ability_system"),
    }
}

/// Draw the pure UE5-style World Outliner panel.
#[allow(clippy::too_many_arguments)]
pub fn draw_world_outliner(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: &mut Option<EntityId>,
    collapsed_nodes: &mut HashSet<EntityId>,
    state: &mut OutlinerUiState,
    dragged_asset_uri: Option<&str>,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> OutlinerActions {
    let mut actions = OutlinerActions::default();
    let is_playing = host.mode.is_playing();
    let entity_count = host.active_world().entity_count();

    // ── Header Bar: Search + Filter + Quick Add ──
    ui.horizontal(|ui| {
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        let search_w = (ui.available_width() - 138.0).max(70.0);
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(search_w)
                .hint_text("Search Outliner..."),
        );
        if !state.search.is_empty() && ui.small_button("×").clicked() {
            state.search.clear();
        }
        egui::ComboBox::from_id_salt("outliner_type_filter")
            .width(86.0)
            .selected_text(state.filter.label())
            .show_ui(ui, |ui| {
                for &f in OutlinerTypeFilter::ALL {
                    ui.selectable_value(&mut state.filter, f, f.label());
                }
            });
        ui.add_enabled_ui(!is_playing, |ui| {
            ui.menu_button("+", |ui| {
                draw_quick_add_actor_menu_contents(
                    ui,
                    entity_count,
                    *selected_entity,
                    &mut state.quick_add_search,
                    commands_out,
                );
            })
            .response
            .on_hover_text("Quick Add Actor");
        });
    });

    // Keep multi_selected pruned to live entities and synced with primary selected_entity
    let live_ids: HashSet<EntityId> = host.active_world().entity_ids().iter().copied().collect();
    state.multi_selected.retain(|id| live_ids.contains(id));
    if let Some(sel) = *selected_entity {
        if state.multi_selected.is_empty() && live_ids.contains(&sel) {
            state.multi_selected.push(sel);
        }
    } else {
        state.multi_selected.clear();
    }

    // Multi-Select Boolean CSG Group Toolbar (appears when 2+ entities are selected via Ctrl/Shift+Click)
    if state.multi_selected.len() >= 2 && !is_playing {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(format!("{} selected:", state.multi_selected.len()))
                    .size(11.0)
                    .strong()
                    .color(theme::ACCENT_BLUE),
            );
            if ui
                .small_button("⊕ CSG Union")
                .on_hover_text("Group selected SDF entities into a 1-click CSG Union container")
                .clicked()
            {
                actions.create_csg_group =
                    Some((state.multi_selected.clone(), engine_splat::sdf::CsgOp::Union));
            }
            if ui
                .small_button("⊖ CSG Sub")
                .on_hover_text("Group selected entities with second+ subtracting from first")
                .clicked()
            {
                actions.create_csg_group =
                    Some((state.multi_selected.clone(), engine_splat::sdf::CsgOp::Subtract));
            }
            if ui
                .small_button("⊗ CSG Intersect")
                .on_hover_text("Group selected entities with CSG Intersection")
                .clicked()
            {
                actions.create_csg_group =
                    Some((state.multi_selected.clone(), engine_splat::sdf::CsgOp::Intersect));
            }
            if ui.small_button("×").on_hover_text("Clear multi-selection").clicked() {
                state.multi_selected.clear();
                if let Some(sel) = *selected_entity {
                    state.multi_selected.push(sel);
                }
            }
        });
    }

    // Clear stale drag if pointer released anywhere
    if ui.input(|i| !i.pointer.any_down() && !i.pointer.any_released()) {
        state.dragged_entity = None;
    }

    // Subtle column header bar (like UE5 Outliner: Item Label | Type)
    let hdr_rect = ui.allocate_space(vec2(ui.available_width(), 18.0)).1;
    ui.painter().rect_filled(hdr_rect, CornerRadius::same(2), theme::BG_WINDOW);
    ui.painter().text(
        pos2(hdr_rect.left() + 8.0, hdr_rect.center().y),
        egui::Align2::LEFT_CENTER,
        format!("Item Label ({entity_count})"),
        egui::FontId::proportional(11.0),
        theme::TEXT_MUTED,
    );
    ui.painter().text(
        pos2(hdr_rect.right() - 28.0, hdr_rect.center().y),
        egui::Align2::RIGHT_CENTER,
        "Type",
        egui::FontId::proportional(11.0),
        theme::TEXT_MUTED,
    );

    let entities = host.active_world().list_entities(None);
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
    for (&id, ent) in &by_id {
        if let Some(pid) = ent.parent {
            if !by_id.contains_key(&pid) {
                roots.push(id);
            }
        }
    }

    let needle = state.search.trim().to_ascii_lowercase();
    let filtering = !needle.is_empty() || state.filter != OutlinerTypeFilter::All;

    let mut visited = HashSet::new();
    let mut row_idx = 0usize;
    egui::ScrollArea::vertical()
        .id_salt("ue5_outliner_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            for root_id in roots {
                draw_outliner_node(
                    ui,
                    host,
                    root_id,
                    0,
                    &by_id,
                    &children_map,
                    &mut visited,
                    &mut row_idx,
                    filtering,
                    &needle,
                    state,
                    selected_entity,
                    collapsed_nodes,
                    dragged_asset_uri,
                    is_playing,
                    commands_out,
                    &mut actions,
                );
            }
        });

    actions
}

fn subtree_matches(
    id: EntityId,
    by_id: &HashMap<EntityId, EntitySummary>,
    children_map: &HashMap<EntityId, Vec<EntityId>>,
    needle: &str,
    filter: OutlinerTypeFilter,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    let Some(ent) = by_id.get(&id) else {
        return false;
    };
    let name_ok = needle.is_empty()
        || ent.name.to_ascii_lowercase().contains(needle)
        || ent.id.0.to_string().contains(needle)
        || ent.tags.iter().any(|t| t.to_ascii_lowercase().contains(needle));
    if name_ok && matches_type_filter(ent, filter) {
        return true;
    }
    if let Some(kids) = children_map.get(&id) {
        for &k in kids {
            if subtree_matches(k, by_id, children_map, needle, filter, depth + 1) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn draw_outliner_node(
    ui: &mut Ui,
    host: &EngineHost,
    id: EntityId,
    depth: usize,
    by_id: &HashMap<EntityId, EntitySummary>,
    children_map: &HashMap<EntityId, Vec<EntityId>>,
    visited: &mut HashSet<EntityId>,
    row_idx: &mut usize,
    filtering: bool,
    needle: &str,
    state: &mut OutlinerUiState,
    selected_entity: &mut Option<EntityId>,
    collapsed_nodes: &mut HashSet<EntityId>,
    dragged_asset_uri: Option<&str>,
    is_playing: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
    actions: &mut OutlinerActions,
) {
    if depth > 32 || !visited.insert(id) {
        return;
    }
    if filtering && !subtree_matches(id, by_id, children_map, needle, state.filter, 0) {
        return;
    }
    let Some(ent) = by_id.get(&id) else {
        return;
    };
    let has_children = children_map.get(&id).map(|v| !v.is_empty()).unwrap_or(false);
    let is_collapsed = !filtering && collapsed_nodes.contains(&id);
    let is_primary_selected = *selected_entity == Some(id);
    let is_multi_selected = state.multi_selected.contains(&id);
    let is_selected = is_primary_selected || is_multi_selected;
    let (icon, accent, badge) = entity_visual_badge(ent);

    let row_h = 22.0;
    let avail_w = ui.available_width();
    let (row_rect, row_resp) = ui.allocate_exact_size(vec2(avail_w, row_h), Sense::click_and_drag());

    // Begin Outliner entity drag for drag-reparenting
    if !is_playing && row_resp.drag_started() {
        state.dragged_entity = Some(id);
    }
    let entity_drop_hover = !is_playing
        && state
            .dragged_entity
            .map(|src| src != id && !host.active_world().is_same_or_descendant(id, src))
            .unwrap_or(false)
        && row_resp.hovered();

    // Check if user is hovering a dragged `.luau` script over this entity
    let dragging_script = dragged_asset_uri
        .map(|u| u.to_ascii_lowercase().ends_with(".luau") || u.to_ascii_lowercase().ends_with(".lua"))
        .unwrap_or(false);
    let script_drop_hover = dragging_script && row_resp.hovered() && !is_playing;

    let bg = if script_drop_hover || entity_drop_hover {
        Color32::from_rgb(76, 42, 128)
    } else if is_selected {
        theme::ACCENT_BLUE_DIM
    } else if row_resp.hovered() {
        theme::BG_HOVER
    } else if *row_idx % 2 == 1 {
        Color32::from_rgb(27, 30, 37)
    } else {
        Color32::TRANSPARENT
    };
    if bg != Color32::TRANSPARENT {
        ui.painter().rect_filled(row_rect, CornerRadius::same(2), bg);
    }
    if is_selected {
        ui.painter().rect_filled(
            egui::Rect::from_min_max(row_rect.min, pos2(row_rect.left() + 2.5, row_rect.bottom())),
            CornerRadius::ZERO,
            theme::ACCENT_BLUE,
        );
    }
    if entity_drop_hover {
        ui.painter().rect_stroke(
            row_rect,
            CornerRadius::same(2),
            Stroke::new(1.2, theme::ACCENT_BLUE),
            egui::StrokeKind::Inside,
        );
        if ui.input(|i| i.pointer.any_released()) {
            if let Some(src) = state.dragged_entity.take() {
                commands_out.push((
                    EngineCommand::PatchEntity {
                        id: src,
                        patch: EntityPatch {
                            parent: Some(Some(id)),
                            ..Default::default()
                        },
                    },
                    None,
                ));
            }
        }
    }
    if script_drop_hover {
        ui.painter().rect_stroke(
            row_rect,
            CornerRadius::same(2),
            Stroke::new(1.2, theme::CAT_SCRIPT),
            egui::StrokeKind::Inside,
        );
        if ui.input(|i| i.pointer.any_released()) {
            if let Some(uri) = dragged_asset_uri {
                actions.attach_script_uri = Some((id, uri.to_string()));
            }
        }
    }

    *row_idx += 1;

    // Interactive child widgets overlaid inside row_rect
    let mut child_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(row_rect)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    child_ui.spacing_mut().item_spacing.x = 4.0;
    child_ui.add_space(6.0 + (depth as f32) * 14.0);

    // Expand/collapse chevron
    if has_children {
        let ch = if is_collapsed { "▸" } else { "▾" };
        if child_ui
            .add(
                egui::Button::new(egui::RichText::new(ch).size(11.0).color(theme::TEXT_SECONDARY))
                    .frame(false)
                    .min_size(Vec2::splat(14.0)),
            )
            .clicked()
        {
            if is_collapsed {
                collapsed_nodes.remove(&id);
            } else {
                collapsed_nodes.insert(id);
            }
        }
    } else {
        child_ui.add_space(14.0);
    }

    // Type vector icon
    let icon_color = if ent.active_in_hierarchy {
        accent
    } else {
        theme::TEXT_MUTED
    };
    draw_inline_icon(&mut child_ui, 13.0, icon, icon_color);

    // Inline F2 rename or display label
    let is_renaming = state.renaming.as_ref().map(|(eid, _)| *eid == id).unwrap_or(false);
    if is_renaming {
        if let Some((_, ref mut draft)) = state.renaming {
            let te = child_ui.add(
                egui::TextEdit::singleline(draft)
                    .desired_width((avail_w - 110.0).max(60.0)),
            );
            te.request_focus();
            let enter = child_ui.input(|i| i.key_pressed(egui::Key::Enter));
            let esc = child_ui.input(|i| i.key_pressed(egui::Key::Escape));
            if esc {
                state.renaming = None;
            } else if enter || te.lost_focus() {
                let new_name = draft.trim().to_string();
                if !new_name.is_empty() && new_name != ent.name {
                    commands_out.push((
                        EngineCommand::PatchEntity {
                            id,
                            patch: EntityPatch {
                                name: Some(new_name),
                                ..Default::default()
                            },
                        },
                        None,
                    ));
                }
                state.renaming = None;
            }
        }
    } else {
        let name_col = if is_selected {
            Color32::WHITE
        } else if ent.active_in_hierarchy {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_MUTED
        };
        let label_resp = child_ui.add(
            egui::Label::new(egui::RichText::new(&ent.name).color(name_col).size(12.5))
                .truncate()
                .sense(Sense::click()),
        );
        if label_resp.clicked() || row_resp.clicked() {
            let multi_mod = child_ui.input(|i| i.modifiers.ctrl || i.modifiers.command || i.modifiers.shift);
            if multi_mod {
                if let Some(pos) = state.multi_selected.iter().position(|&x| x == id) {
                    if state.multi_selected.len() > 1 {
                        state.multi_selected.remove(pos);
                    }
                } else {
                    state.multi_selected.push(id);
                }
                *selected_entity = Some(id);
            } else {
                state.multi_selected.clear();
                state.multi_selected.push(id);
                *selected_entity = Some(id);
            }
        }
        if label_resp.double_clicked() && !is_playing {
            state.renaming = Some((id, ent.name.clone()));
        }
    }

    // Right side: compact Type badge + Eye visibility toggle
    child_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.add_space(4.0);
        let eye_kind = if ent.active {
            IconKind::Eye
        } else {
            IconKind::EyeOff
        };
        let eye_col = if !ent.active {
            theme::ERROR_RED
        } else if row_resp.hovered() || is_selected {
            theme::TEXT_SECONDARY
        } else {
            Color32::from_rgba_unmultiplied(140, 150, 165, 90)
        };
        if !is_playing
            && small_icon_button(ui, eye_kind, eye_col, 18.0)
                .on_hover_text(if ent.active { "Hide Entity" } else { "Show Entity" })
                .clicked()
        {
            commands_out.push((
                EngineCommand::PatchEntity {
                    id,
                    patch: EntityPatch {
                        active: Some(!ent.active),
                        ..Default::default()
                    },
                },
                None,
            ));
        }
        if !badge.is_empty() {
            ui.label(
                egui::RichText::new(badge)
                    .size(9.5)
                    .color(if ent.active_in_hierarchy {
                        accent.gamma_multiply(0.85)
                    } else {
                        theme::TEXT_MUTED
                    }),
            );
        }
    });

    // Right-click UE5 Outliner Context Menu
    row_resp.context_menu(|ui| {
        ui.label(egui::RichText::new(format!("#{} {}", id.0, ent.name)).strong());
        ui.separator();
        if ui.button("Focus in Viewport (F)").clicked() {
            *selected_entity = Some(id);
            actions.focus_selected = true;
            ui.close_menu();
        }
        ui.add_enabled_ui(!is_playing, |ui| {
            if ui.button("Rename (F2)").clicked() {
                state.renaming = Some((id, ent.name.clone()));
                ui.close_menu();
            }
            if ui.button("Duplicate (Ctrl+D)").clicked() {
                if let Some(mut bp) = host.state.world.export_blueprint(id) {
                    bp.id = None;
                    bp.name = format!("{}_Copy", bp.name);
                    bp.transform.pos[0] += 0.6;
                    commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                }
                ui.close_menu();
            }
            if ui.button("Create Child Empty").clicked() {
                commands_out.push((
                    EngineCommand::SpawnEntity {
                        blueprint: EntityBlueprint {
                            name: format!("{}_Child", ent.name),
                            parent: Some(id),
                            ..Default::default()
                        },
                    },
                    None,
                ));
                ui.close_menu();
            }
            if ent.parent.is_some() && ui.button("Unparent to Root").clicked() {
                commands_out.push((
                    EngineCommand::PatchEntity {
                        id,
                        patch: EntityPatch {
                            parent: Some(None),
                            ..Default::default()
                        },
                    },
                    None,
                ));
                ui.close_menu();
            }
            if ui
                .button("❄ Freeze to .spxg2 Asset")
                .on_hover_text("Bake this procedural/CSG entity into a lightweight streaming .spxg2 asset")
                .clicked()
            {
                actions.freeze_to_spxg2 = Some(id);
                ui.close_menu();
            }
            if ui.button("Save as Prefab...").clicked() {
                actions.save_prefab_entity = Some(id);
                ui.close_menu();
            }
            ui.separator();
            if ui
                .button(egui::RichText::new("Delete (Del)").color(theme::ERROR_RED))
                .clicked()
            {
                commands_out.push((EngineCommand::DeleteEntity { id }, None));
                if *selected_entity == Some(id) {
                    *selected_entity = None;
                }
                ui.close_menu();
            }
        });
    });

    if has_children && !is_collapsed {
        if let Some(kids) = children_map.get(&id) {
            for &kid in kids {
                draw_outliner_node(
                    ui,
                    host,
                    kid,
                    depth + 1,
                    by_id,
                    children_map,
                    visited,
                    row_idx,
                    filtering,
                    needle,
                    state,
                    selected_entity,
                    collapsed_nodes,
                    dragged_asset_uri,
                    is_playing,
                    commands_out,
                    actions,
                );
            }
        }
    }
}

/// Draw the searchable categorized `+ Add Actor` popup menu (shared by Toolbar `+ Add` and Outliner `+`).
pub fn draw_quick_add_actor_menu_contents(
    ui: &mut Ui,
    entity_count: usize,
    selected_entity: Option<EntityId>,
    search: &mut String,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    ui.set_min_width(240.0);
    ui.horizontal(|ui| {
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        ui.add(
            egui::TextEdit::singleline(search)
                .desired_width(200.0)
                .hint_text("Search Actors..."),
        );
    });
    ui.separator();

    let needle = search.trim().to_ascii_lowercase();
    egui::ScrollArea::vertical()
        .max_height(360.0)
        .show(ui, |ui| {
            let catalog = actor_catalog();
            if !needle.is_empty() {
                let mut hits = 0usize;
                for t in catalog {
                    if t.label.to_ascii_lowercase().contains(&needle)
                        || t.id.contains(&needle)
                        || t.category.label().to_ascii_lowercase().contains(&needle)
                    {
                        hits += 1;
                        if draw_actor_menu_row(ui, t.icon, t.category.color(), t.label, t.tooltip) {
                            let bp = (t.build)(entity_count, selected_entity);
                            commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                            search.clear();
                            ui.close_menu();
                        }
                    }
                }
                if hits == 0 {
                    ui.weak("No matching actors.");
                }
            } else {
                for &cat in ActorCategory::ALL {
                    ui.menu_button(cat.label(), |ui| {
                        ui.set_min_width(200.0);
                        for t in catalog.iter().filter(|a| a.category == cat) {
                            if draw_actor_menu_row(ui, t.icon, cat.color(), t.label, t.tooltip) {
                                let bp = (t.build)(entity_count, selected_entity);
                                commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                                ui.close_menu();
                            }
                        }
                    });
                }
            }
        });
}

fn draw_actor_menu_row(
    ui: &mut Ui,
    icon: IconKind,
    color: Color32,
    label: &str,
    tooltip: &str,
) -> bool {
    let desired = vec2(ui.available_width().max(180.0), 22.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    if resp.hovered() {
        ui.painter().rect_filled(rect, CornerRadius::same(3), theme::BG_HOVER);
    }
    let ir = egui::Rect::from_center_size(pos2(rect.left() + 12.0, rect.center().y), Vec2::splat(13.0));
    paint_icon(ui.painter(), ir, icon, color);
    ui.painter().text(
        pos2(ir.right() + 7.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(12.5),
        theme::TEXT_PRIMARY,
    );
    resp.on_hover_text(tooltip).clicked()
}

/// Draw the dockable UE5 `Place Actors` panel (left category tabs + searchable actor list).
pub fn draw_place_actors_panel(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    state: &mut OutlinerUiState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    let is_playing = host.mode.is_playing();
    let entity_count = host.active_world().entity_count();

    ui.horizontal(|ui| {
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        ui.add(
            egui::TextEdit::singleline(&mut state.place_search)
                .desired_width(ui.available_width() - 24.0)
                .hint_text("Search Place Actors..."),
        );
    });
    ui.separator();

    ui.add_enabled_ui(!is_playing, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(state.place_category.is_none(), "All")
                .clicked()
            {
                state.place_category = None;
            }
            for &cat in ActorCategory::ALL {
                if ui
                    .selectable_label(state.place_category == Some(cat), cat.label())
                    .clicked()
                {
                    state.place_category = Some(cat);
                }
            }
        });
        ui.separator();

        let needle = state.place_search.trim().to_ascii_lowercase();
        egui::ScrollArea::vertical()
            .id_salt("place_actors_scroll")
            .show(ui, |ui| {
                for t in actor_catalog() {
                    if let Some(cat) = state.place_category {
                        if t.category != cat {
                            continue;
                        }
                    }
                    if !needle.is_empty()
                        && !t.label.to_ascii_lowercase().contains(&needle)
                        && !t.id.contains(&needle)
                    {
                        continue;
                    }
                    if draw_actor_menu_row(ui, t.icon, t.category.color(), t.label, t.tooltip) {
                        let bp = (t.build)(entity_count, selected_entity);
                        commands_out.push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                    }
                }
            });
    });
}

/// Build an entity patch attaching a `res://scripts/...luau` URI cleanly as `ScriptComp`.
pub fn make_attach_script_patch(uri: &str, scripts_dir: &str) -> EntityPatch {
    let rel = uri.trim().strip_prefix("res://").unwrap_or(uri.trim());
    let prefix = format!("{}/", scripts_dir.trim_matches('/'));
    let mod_path = rel
        .strip_prefix(&prefix)
        .unwrap_or(rel)
        .trim_end_matches(".luau")
        .trim_end_matches(".lua")
        .to_string();
    EntityPatch::default().with_set(
        "script",
        &ScriptComp {
            script_path: mod_path,
            enabled: true,
            params: BTreeMap::new(),
        },
    )
}
