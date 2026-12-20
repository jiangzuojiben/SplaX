//! Standalone UE5-style collapsible `Place Actors` dock panel & viewport template drag-drop.
//!
//! Decoupled from `outliner.rs` to keep hierarchy editing and actor placement cleanly isolated.
//! Directly drives `EngineCommand::SpawnEntity` / Undo-coalesced `PatchEntity` and integrates
//! with `viewport_tools` (`RayStamp` brush binding & raycast surface-snapped drag-and-drop).

use crate::actor_catalog::{ActorCategory, ActorTemplate, actor_catalog, find_actor_template};
use crate::i18n::{t, tf};
use crate::icons::{IconKind, draw_inline_icon, paint_icon, small_icon_button};
use crate::theme;
use crate::viewport_tools::overlay::draw_ray_target_preview;
use crate::viewport_tools::placement::{
    LevelToolsState, screen_uv_ray_hit_surface, spawn_actor_template_at_hit,
};
use egui::{Color32, CornerRadius, Rect, Sense, Stroke, Ui, Vec2, pos2, vec2};
use engine_command::command::EngineCommand;
use engine_ecs::components::{Active, EntityId, Tags};
use engine_ecs::world::{EntityPatch, GameWorld};
use engine_runtime::host::EngineHost;
use std::collections::HashSet;

const STAMP_ACCENT: Color32 = Color32::from_rgb(82, 224, 152);
const STAMP_LABEL_ACTIVE: Color32 = Color32::from_rgb(132, 244, 184);

/// Self-contained UI state for the dockable `Place Actors` panel.
///
/// Holds zero `EntityId` references so Play ↔ Edit transitions and multi-scene switches
/// can never leave behind dangling entity handles.
#[derive(Clone, Debug)]
pub struct PlaceActorsUiState {
    pub search: String,
    /// Categories explicitly collapsed by the user (preserved across searches and scene switches).
    pub collapsed_categories: HashSet<ActorCategory>,
    /// Active catalog template ID currently being dragged from `Place Actors` toward the 3D Viewport.
    pub dragging_template_id: Option<&'static str>,
    /// Monotonic counter so each Whitebox visibility toggle click coalesces into 1 atomic Undo entry.
    whitebox_toggle_seq: u64,
}

impl Default for PlaceActorsUiState {
    fn default() -> Self {
        let mut collapsed_categories = HashSet::new();
        for &cat in ActorCategory::ALL {
            if !matches!(cat, ActorCategory::Basic | ActorCategory::Whitebox) {
                collapsed_categories.insert(cat);
            }
        }
        Self {
            search: String::new(),
            collapsed_categories,
            dragging_template_id: None,
            whitebox_toggle_seq: 0,
        }
    }
}

impl PlaceActorsUiState {
    /// Clear transient drag state on scene switch, Play entry, or pointer release.
    pub fn reset_transient_state(&mut self) {
        self.dragging_template_id = None;
    }

    pub fn all_collapsed(&self) -> bool {
        ActorCategory::ALL
            .iter()
            .all(|cat| self.collapsed_categories.contains(cat))
    }

    pub fn set_all_collapsed(&mut self, collapsed: bool) {
        if collapsed {
            for &cat in ActorCategory::ALL {
                self.collapsed_categories.insert(cat);
            }
        } else {
            self.collapsed_categories.clear();
        }
    }

    pub fn toggle_category(&mut self, cat: ActorCategory) {
        if !self.collapsed_categories.remove(&cat) {
            self.collapsed_categories.insert(cat);
        }
    }

    /// Categories automatically expand while a search query is active without mutating user fold state.
    pub fn is_category_collapsed(&self, cat: ActorCategory, search_active: bool) -> bool {
        !search_active && self.collapsed_categories.contains(&cat)
    }

    pub fn next_whitebox_toggle_key(&mut self) -> String {
        self.whitebox_toggle_seq = self.whitebox_toggle_seq.wrapping_add(1);
        format!("place_actors.toggle_whitebox_vis.{}", self.whitebox_toggle_seq)
    }
}

/// Deferred non-command actions returned to `EditorShell` from `draw_place_actors_panel`.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct PlaceActorsActions {
    /// Bind the given catalog template ID as the active Viewport `RayStamp` brush.
    pub select_stamp_template: Option<&'static str>,
    /// Clear the active `RayStamp` template brush (toggle off).
    pub clear_stamp_template: bool,
    /// Optional status bar feedback message.
    pub status_message: Option<String>,
}

/// Returns `true` if `id` is tagged `"whitebox"` (ASCII case-insensitive).
pub fn is_whitebox_entity(world: &GameWorld, id: EntityId) -> bool {
    let Some(e) = world.hecs_entity(id) else {
        return false;
    };
    world
        .ecs
        .get::<&Tags>(e)
        .map(|tags| tags.0.iter().any(|t| t.eq_ignore_ascii_case("whitebox")))
        .unwrap_or(false)
}

/// Count `(total_whiteboxes, active_whiteboxes)` in `world`.
pub fn whitebox_visibility_summary(world: &GameWorld) -> (usize, usize) {
    let mut total = 0usize;
    let mut active = 0usize;
    for &id in world.entity_ids() {
        if is_whitebox_entity(world, id) {
            total += 1;
            let is_active = world
                .hecs_entity(id)
                .and_then(|e| world.ecs.get::<&Active>(e).ok().map(|a| a.0))
                .unwrap_or(true);
            if is_active {
                active += 1;
            }
        }
    }
    (total, active)
}

/// Build an Undo-coalesced batch of `PatchEntity` commands toggling `Active` on all `"whitebox"`
/// entities in `world`.
///
/// - If any whitebox entity is currently active, hides all active whitebox entities (`target = false`).
/// - If all whitebox entities are currently hidden, reveals all of them (`target = true`).
/// - Returns `None` when the scene contains no `"whitebox"`-tagged entities.
pub fn build_toggle_whiteboxes_visibility_commands(
    world: &GameWorld,
    coalesce_key: String,
) -> Option<(bool, Vec<(EngineCommand, Option<String>)>)> {
    let mut targets: Vec<(EntityId, bool)> = Vec::new();
    let mut any_active = false;
    for &id in world.entity_ids() {
        if is_whitebox_entity(world, id) {
            let is_active = world
                .hecs_entity(id)
                .and_then(|e| world.ecs.get::<&Active>(e).ok().map(|a| a.0))
                .unwrap_or(true);
            if is_active {
                any_active = true;
            }
            targets.push((id, is_active));
        }
    }
    if targets.is_empty() {
        return None;
    }

    let target_active = !any_active;
    let cmds = targets
        .into_iter()
        .filter(|&(_, cur)| cur != target_active)
        .map(|(id, _)| {
            (
                EngineCommand::PatchEntity {
                    id,
                    patch: EntityPatch {
                        active: Some(target_active),
                        ..Default::default()
                    },
                },
                Some(coalesce_key.clone()),
            )
        })
        .collect();

    Some((target_active, cmds))
}

/// Draw the dockable UE5-style collapsible `Place Actors` panel.
pub fn draw_place_actors_panel(
    ui: &mut Ui,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    state: &mut PlaceActorsUiState,
    active_stamp_template_id: Option<&'static str>,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> PlaceActorsActions {
    let mut actions = PlaceActorsActions::default();
    let is_playing = host.mode.is_playing();
    let world = host.active_world();
    let entity_count = world.entity_count();
    let (wb_total, wb_active) = whitebox_visibility_summary(world);
    ui.style_mut().interaction.selectable_labels = false;

    // ── Header Bar: Search + Clear + Expand/Collapse All ──
    let all_collapsed = state.all_collapsed();
    ui.horizontal(|ui| {
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        let clear_w = if state.search.is_empty() { 0.0 } else { 20.0 };
        let search_w = (ui.available_width() - 28.0 - clear_w).max(72.0);
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(search_w)
                .hint_text(t("place_actors.search_hint") /* Search Place Actors... */),
        )
        .on_hover_text(
            t("place_actors.search_tooltip") /* Click: spawn · Drag to Viewport: ray-snap · Stamp icon / Right-click: Ray Stamp brush */,
        );
        if !state.search.is_empty()
            && ui
                .small_button("×")
                .on_hover_text(t("place_actors.clear_search") /* Clear search */)
                .clicked()
        {
            state.search.clear();
        }
        let toggle_icon = if all_collapsed {
            IconKind::ExpandAll
        } else {
            IconKind::CollapseAll
        };
        let toggle_tip = if all_collapsed {
            t("place_actors.expand_all") /* Expand All Categories */
        } else {
            t("place_actors.collapse_all") /* Collapse All Categories */
        };
        if small_icon_button(ui, toggle_icon, theme::TEXT_SECONDARY, 20.0)
            .on_hover_text(toggle_tip)
            .clicked()
        {
            state.set_all_collapsed(!all_collapsed);
        }
    });
    ui.add_space(2.0);
    ui.separator();

    ui.add_enabled_ui(!is_playing, |ui| {
        let needle = state.search.trim().to_ascii_lowercase();
        let search_active = !needle.is_empty();
        let catalog = actor_catalog();
        let scrollbar_gutter = 14.0;

        egui::ScrollArea::vertical()
            .id_salt("place_actors_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let mut shown = 0usize;

                for &cat in ActorCategory::ALL {
                    let matching_templates: Vec<&ActorTemplate> = catalog
                        .iter()
                        .filter(|tmpl| tmpl.category == cat && tmpl.matches_query(&needle))
                        .collect();

                    let cat_count = matching_templates.len();
                    if search_active && cat_count == 0 {
                        continue;
                    }

                    let is_collapsed = state.is_category_collapsed(cat, search_active);
                    let cat_col = cat.color();

                    // ── Collapsible Category Header Bar ──
                    let hdr_w = (ui.available_width() - scrollbar_gutter).max(150.0);
                    let (hdr_rect, hdr_resp) =
                        ui.allocate_exact_size(vec2(hdr_w, 24.0), Sense::click());
                    let hdr_bg = if hdr_resp.hovered() {
                        Color32::from_rgb(38, 45, 59)
                    } else {
                        Color32::from_rgb(28, 33, 44)
                    };
                    ui.painter()
                        .rect_filled(hdr_rect, CornerRadius::same(4), hdr_bg);
                    ui.painter().rect_stroke(
                        hdr_rect,
                        CornerRadius::same(4),
                        Stroke::new(1.0_f32, theme::BORDER_SUBTLE),
                        egui::StrokeKind::Inside,
                    );

                    let tri_rect = Rect::from_center_size(
                        pos2(hdr_rect.left() + 10.0, hdr_rect.center().y),
                        Vec2::splat(10.0),
                    );
                    paint_icon(
                        ui.painter(),
                        tri_rect,
                        if is_collapsed {
                            IconKind::TriangleRight
                        } else {
                            IconKind::TriangleDown
                        },
                        theme::TEXT_SECONDARY,
                    );

                    let cat_icon_rect = Rect::from_center_size(
                        pos2(hdr_rect.left() + 25.0, hdr_rect.center().y),
                        Vec2::splat(12.5),
                    );
                    paint_icon(ui.painter(), cat_icon_rect, cat.icon(), cat_col);

                    ui.painter().text(
                        pos2(cat_icon_rect.right() + 6.0, hdr_rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        cat.label(),
                        egui::FontId::proportional(11.8),
                        cat_col,
                    );

                    let is_whitebox_cat = cat == ActorCategory::Whitebox;
                    let eye_rect = Rect::from_center_size(
                        pos2(hdr_rect.right() - 13.0, hdr_rect.center().y),
                        Vec2::splat(18.0),
                    );
                    let count_right = if is_whitebox_cat {
                        eye_rect.left() - 5.0
                    } else {
                        hdr_rect.right() - 8.0
                    };
                    ui.painter().text(
                        pos2(count_right, hdr_rect.center().y),
                        egui::Align2::RIGHT_CENTER,
                        format!("({cat_count})"),
                        egui::FontId::proportional(10.5),
                        theme::TEXT_MUTED,
                    );

                    let over_eye = is_whitebox_cat
                        && hdr_resp
                            .hover_pos()
                            .is_some_and(|p| eye_rect.contains(p));
                    if is_whitebox_cat {
                        let all_wb_hidden = wb_total > 0 && wb_active == 0;
                        if over_eye && wb_total > 0 {
                            ui.painter().rect_filled(
                                eye_rect,
                                CornerRadius::same(3),
                                theme::BG_HOVER,
                            );
                        }
                        let eye_icon = if all_wb_hidden {
                            IconKind::EyeOff
                        } else {
                            IconKind::Eye
                        };
                        let eye_col = if wb_total == 0 {
                            theme::TEXT_MUTED.gamma_multiply(0.45)
                        } else if all_wb_hidden {
                            theme::ERROR_RED
                        } else if over_eye {
                            Color32::WHITE
                        } else {
                            theme::TEXT_SECONDARY
                        };
                        paint_icon(ui.painter(), eye_rect.shrink(3.0), eye_icon, eye_col);
                    }

                    if hdr_resp.clicked() {
                        let clicked_eye = is_whitebox_cat
                            && hdr_resp
                                .interact_pointer_pos()
                                .is_some_and(|p| eye_rect.contains(p));
                        if clicked_eye {
                            if wb_total > 0 {
                                let key = state.next_whitebox_toggle_key();
                                if let Some((target_active, mut cmds)) =
                                    build_toggle_whiteboxes_visibility_commands(world, key)
                                {
                                    commands_out.append(&mut cmds);
                                    actions.status_message = Some(if target_active {
                                        tf("place_actors.status_showed_whiteboxes", &[("count", &wb_total)]) /* Showed {count} whitebox entities */
                                    } else {
                                        tf("place_actors.status_hid_whiteboxes", &[("count", &wb_total)]) /* Hid {count} whitebox entities */
                                    });
                                }
                            }
                        } else if !search_active {
                            state.toggle_category(cat);
                        }
                    }

                    if over_eye {
                        let eye_tip = if wb_total == 0 {
                            (t("place_actors.no_whitebox_in_scene") /* No whitebox entities in scene */).to_string()
                        } else if wb_active > 0 {
                            tf("place_actors.hide_all_whiteboxes", &[("active", &wb_active), ("total", &wb_total)]) /* Hide all whitebox entities ({active}/{total} visible) */
                        } else {
                            tf("place_actors.show_all_whiteboxes", &[("total", &wb_total)]) /* Show all whitebox entities ({total} hidden) */
                        };
                        hdr_resp.on_hover_text(eye_tip);
                    }

                    if is_collapsed {
                        ui.add_space(3.0);
                        continue;
                    }

                    ui.add_space(2.0);

                    // ── Actor Template Rows under this Category ──
                    for tmpl in matching_templates {
                        shown += 1;
                        let is_brush = active_stamp_template_id == Some(tmpl.id);
                        let row_w = (ui.available_width() - scrollbar_gutter).max(150.0);
                        let (rect, resp) =
                            ui.allocate_exact_size(vec2(row_w, 23.0), Sense::click_and_drag());
                        let inner_rect =
                            Rect::from_min_max(pos2(rect.left() + 6.0, rect.top()), rect.max);

                        if is_brush {
                            ui.painter().rect_filled(
                                inner_rect,
                                CornerRadius::same(3),
                                Color32::from_rgba_unmultiplied(82, 224, 152, 34),
                            );
                            ui.painter().rect_stroke(
                                inner_rect,
                                CornerRadius::same(3),
                                Stroke::new(
                                    1.0_f32,
                                    Color32::from_rgba_unmultiplied(82, 224, 152, 160),
                                ),
                                egui::StrokeKind::Inside,
                            );
                        } else if resp.hovered() {
                            ui.painter().rect_filled(
                                inner_rect,
                                CornerRadius::same(3),
                                theme::BG_HOVER,
                            );
                        }

                        let icon_rect = Rect::from_center_size(
                            pos2(inner_rect.left() + 12.0, inner_rect.center().y),
                            Vec2::splat(13.0),
                        );
                        paint_icon(ui.painter(), icon_rect, tmpl.icon, cat_col);
                        ui.painter().text(
                            pos2(icon_rect.right() + 7.0, inner_rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            tmpl.display_label(),
                            egui::FontId::proportional(12.2),
                            if is_brush {
                                STAMP_LABEL_ACTIVE
                            } else {
                                theme::TEXT_PRIMARY
                            },
                        );

                        let stamp_rect = Rect::from_center_size(
                            pos2(inner_rect.right() - 12.0, inner_rect.center().y),
                            Vec2::splat(16.0),
                        );
                        let over_stamp = resp
                            .hover_pos()
                            .is_some_and(|p| stamp_rect.contains(p));
                        if is_brush || resp.hovered() {
                            if over_stamp {
                                ui.painter().rect_filled(
                                    stamp_rect,
                                    CornerRadius::same(3),
                                    Color32::from_rgba_unmultiplied(82, 224, 152, 55),
                                );
                            }
                            paint_icon(
                                ui.painter(),
                                stamp_rect.shrink(2.0),
                                IconKind::Stamp,
                                if is_brush || over_stamp {
                                    STAMP_ACCENT
                                } else {
                                    theme::TEXT_MUTED
                                },
                            );
                        }

                        if resp.drag_started() {
                            state.dragging_template_id = Some(tmpl.id);
                        }
                        if resp.clicked() {
                            let clicked_stamp = resp
                                .interact_pointer_pos()
                                .is_some_and(|p| stamp_rect.contains(p));
                            if clicked_stamp {
                                if is_brush {
                                    actions.clear_stamp_template = true;
                                } else {
                                    actions.select_stamp_template = Some(tmpl.id);
                                }
                            } else {
                                let bp = (tmpl.build)(entity_count, selected_entity);
                                commands_out
                                    .push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                            }
                        }

                        let tip = if over_stamp {
                            if is_brush {
                                t("place_actors.click_clear_stamp") /* Click to clear Ray Stamp brush */
                            } else {
                                t("place_actors.use_as_stamp") /* Use as Viewport Ray Stamp brush */
                            }
                        } else {
                            tmpl.display_description()
                        };
                        resp.on_hover_text(tip).context_menu(|ui| {
                            ui.label(egui::RichText::new(tmpl.display_label()).strong());
                            ui.separator();
                            if ui.button(t("place_actors.spawn_actor") /* Spawn Actor */).clicked() {
                                let bp = (tmpl.build)(entity_count, selected_entity);
                                commands_out
                                    .push((EngineCommand::SpawnEntity { blueprint: bp }, None));
                                ui.close_menu();
                            }
                            let brush_btn_label = if is_brush {
                                t("place_actors.clear_stamp_brush") /* Clear Viewport Ray Stamp Brush */
                            } else {
                                t("place_actors.use_stamp_brush") /* Use as Viewport Ray Stamp Brush */
                            };
                            if ui.button(brush_btn_label).clicked() {
                                if is_brush {
                                    actions.clear_stamp_template = true;
                                } else {
                                    actions.select_stamp_template = Some(tmpl.id);
                                }
                                ui.close_menu();
                            }
                        });
                    }
                    ui.add_space(4.0);
                }

                if shown == 0 {
                    ui.weak(t("place_actors.no_matching") /* No matching actors. */);
                }
            });
    });

    actions
}

/// Preview and execute drag-and-drop of a `Place Actors` template directly onto the 3D Viewport
/// surface using `viewport_tools` raycast grounding & grid snap.
#[allow(clippy::too_many_arguments)]
pub fn handle_viewport_template_drop(
    ui: &mut Ui,
    viewport_rect: Rect,
    host: &mut EngineHost,
    selected_entity: Option<EntityId>,
    state: &mut PlaceActorsUiState,
    level_tools: &mut LevelToolsState,
    grid_snap: Option<f32>,
    virt_size: (u32, u32),
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> Option<String> {
    if host.mode.is_playing() {
        state.dragging_template_id = None;
        return None;
    }
    let tid = state.dragging_template_id?;
    let Some(tmpl) = find_actor_template(tid) else {
        state.dragging_template_id = None;
        return None;
    };

    if !ui.rect_contains_pointer(viewport_rect) {
        return None;
    }

    let accent = tmpl.category.color();
    ui.painter().rect_stroke(
        viewport_rect.shrink(3.0),
        CornerRadius::same(4),
        Stroke::new(2.0, accent),
        egui::StrokeKind::Inside,
    );

    let pointer_pos = ui.input(|i| i.pointer.interact_pos())?;
    let u = ((pointer_pos.x - viewport_rect.left()) / viewport_rect.width().max(1.0))
        .clamp(0.0, 1.0);
    let v = ((pointer_pos.y - viewport_rect.top()) / viewport_rect.height().max(1.0))
        .clamp(0.0, 1.0);
    let aspect = viewport_rect.width() / viewport_rect.height().max(1.0);

    let hit = screen_uv_ray_hit_surface(
        &host.state.world,
        &mut host.state.assets,
        &host.state.camera,
        u,
        v,
        aspect,
        None,
        0.0,
    )?;

    draw_ray_target_preview(
        ui,
        viewport_rect,
        &host.state.camera,
        virt_size,
        hit,
        accent,
        &tf("place_actors.drop_label", &[("name", &tmpl.display_label())]) /* Drop: {name} */,
    );

    if ui.input(|i| i.pointer.any_released()) {
        let msg = spawn_actor_template_at_hit(
            &host.state.world,
            tmpl,
            selected_entity,
            hit,
            level_tools,
            grid_snap,
            false,
            commands_out,
        );
        state.dragging_template_id = None;
        return Some(msg);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_command::bus::{CommandBus, EngineState};
    use engine_command::command::CommandSource;
    use engine_ecs::world::{EntityBlueprint, SceneMeta};

    #[test]
    fn default_state_expands_basic_and_whitebox_only() {
        let state = PlaceActorsUiState::default();
        assert!(!state.is_category_collapsed(ActorCategory::Basic, false));
        assert!(!state.is_category_collapsed(ActorCategory::Whitebox, false));
        for &cat in ActorCategory::ALL {
            if !matches!(cat, ActorCategory::Basic | ActorCategory::Whitebox) {
                assert!(
                    state.is_category_collapsed(cat, false),
                    "category {:?} should start collapsed by default",
                    cat
                );
            }
        }
        assert!(!state.all_collapsed());
        assert!(state.dragging_template_id.is_none());
    }

    #[test]
    fn collapse_expand_and_search_auto_expand_preserve_user_state() {
        let mut state = PlaceActorsUiState::default();
        // Search auto-expands collapsed categories without mutating collapsed_categories
        assert!(!state.is_category_collapsed(ActorCategory::Lights, true));
        assert!(state.is_category_collapsed(ActorCategory::Lights, false));

        // Toggle single category
        state.toggle_category(ActorCategory::Whitebox);
        assert!(state.is_category_collapsed(ActorCategory::Whitebox, false));
        state.toggle_category(ActorCategory::Whitebox);
        assert!(!state.is_category_collapsed(ActorCategory::Whitebox, false));

        // Collapse all / expand all
        state.set_all_collapsed(true);
        assert!(state.all_collapsed());
        assert!(!state.is_category_collapsed(ActorCategory::Basic, true));

        state.set_all_collapsed(false);
        assert!(!state.all_collapsed());
        for &cat in ActorCategory::ALL {
            assert!(!state.is_category_collapsed(cat, false));
        }
    }

    #[test]
    fn reset_transient_state_clears_drag_but_keeps_user_foldouts() {
        let mut state = PlaceActorsUiState::default();
        state.dragging_template_id = Some("wb_floor");
        state.toggle_category(ActorCategory::Lights);
        assert!(!state.is_category_collapsed(ActorCategory::Lights, false));

        state.reset_transient_state();
        assert!(state.dragging_template_id.is_none());
        assert!(!state.is_category_collapsed(ActorCategory::Lights, false));
    }

    #[test]
    fn toggle_whiteboxes_visibility_coalesces_into_single_undo_and_preserves_mixed_states() {
        let mut state = EngineState::new_default();
        state.world = GameWorld::new(SceneMeta::default());
        let mut bus = CommandBus::new();
        let mut ui_state = PlaceActorsUiState::default();

        // Spawn 2 active whiteboxes, 1 initially hidden whitebox, and 1 non-whitebox actor
        let wb1 = state.world.spawn_blueprint(
            (find_actor_template("wb_floor").unwrap().build)(0, None),
        );
        let wb2 = state.world.spawn_blueprint(
            (find_actor_template("wb_wall").unwrap().build)(1, None),
        );
        let mut hidden_bp = (find_actor_template("wb_cover").unwrap().build)(2, None);
        hidden_bp.active = false;
        let wb3 = state.world.spawn_blueprint(hidden_bp);
        let regular = state.world.spawn_blueprint(EntityBlueprint {
            name: "RegularProp".into(),
            tags: vec!["prop".into()],
            ..Default::default()
        });

        let is_active = |w: &GameWorld, id: EntityId| -> bool {
            w.ecs
                .get::<&Active>(w.hecs_entity(id).unwrap())
                .map(|a| a.0)
                .unwrap_or(true)
        };

        assert_eq!(whitebox_visibility_summary(&state.world), (3, 2));

        // Click 1: some whiteboxes visible -> hides all whiteboxes in ONE coalesced Undo entry
        let key1 = ui_state.next_whitebox_toggle_key();
        let (target1, cmds1) =
            build_toggle_whiteboxes_visibility_commands(&state.world, key1).expect("has whiteboxes");
        assert!(!target1);
        assert_eq!(cmds1.len(), 2, "only currently active whiteboxes need patching");
        for (cmd, ck) in cmds1 {
            bus.execute(&mut state, CommandSource::Ui, cmd, ck.as_deref())
                .expect("patch ok");
        }
        assert_eq!(whitebox_visibility_summary(&state.world), (3, 0));
        assert!(!is_active(&state.world, wb1));
        assert!(!is_active(&state.world, wb2));
        assert!(!is_active(&state.world, wb3));
        assert!(is_active(&state.world, regular), "non-whitebox must stay active");

        // Single Undo must restore exact mixed initial states (wb1=true, wb2=true, wb3=false)
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .expect("undo ok");
        assert_eq!(whitebox_visibility_summary(&state.world), (3, 2));
        assert!(is_active(&state.world, wb1));
        assert!(is_active(&state.world, wb2));
        assert!(!is_active(&state.world, wb3));

        // Redo re-hides all whiteboxes
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Redo { steps: 1 },
            None,
        )
        .expect("redo ok");
        assert_eq!(whitebox_visibility_summary(&state.world), (3, 0));

        // Click 2: all hidden -> shows all 3 whiteboxes as a distinct second Undo step
        let key2 = ui_state.next_whitebox_toggle_key();
        let (target2, cmds2) =
            build_toggle_whiteboxes_visibility_commands(&state.world, key2).expect("has whiteboxes");
        assert!(target2);
        assert_eq!(cmds2.len(), 3);
        for (cmd, ck) in cmds2 {
            bus.execute(&mut state, CommandSource::Ui, cmd, ck.as_deref())
                .expect("patch ok");
        }
        assert_eq!(whitebox_visibility_summary(&state.world), (3, 3));
        assert!(is_active(&state.world, wb3));

        // Undoing Click 2 returns to all-hidden (does not collapse into Click 1)
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .expect("undo click 2 ok");
        assert_eq!(whitebox_visibility_summary(&state.world), (3, 0));
    }

    #[test]
    fn toggle_whiteboxes_returns_none_when_no_whitebox_entities_exist() {
        let mut world = GameWorld::new(SceneMeta::default());
        world.spawn_blueprint(EntityBlueprint {
            name: "PlainBox".into(),
            ..Default::default()
        });
        assert_eq!(whitebox_visibility_summary(&world), (0, 0));
        assert!(build_toggle_whiteboxes_visibility_commands(&world, "k".into()).is_none());
    }
}
