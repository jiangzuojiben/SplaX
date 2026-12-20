//! Dockable `Scene List` panel UI: search, built-in & custom groups, drag-to-group,
//! double-click inline rename, and multi-open scene actions.

use crate::i18n::{t, tf};
use crate::icons::{IconKind, draw_inline_icon, paint_icon};
use crate::scene_list::groups::{GROUP_ID_DEFAULT, GROUP_ID_WHITEBOX, SceneGroupKind};
use crate::scene_list::scanner::{SceneIndexEntry, format_bytes_short};
use crate::scene_list::templates::NewSceneTemplate;
use crate::scene_list::{PendingSceneTransition, SceneListActions, SceneListUiState};
use crate::scene_workspace::OpenSceneSummary;
use crate::theme;
use egui::{Color32, CornerRadius, Sense, Stroke, Ui, pos2, vec2};
use engine_runtime::host::EngineHost;
use std::collections::BTreeMap;
use std::path::Path;

fn dispatch_open_scene_entry(
    entry: &SceneIndexEntry,
    replace: bool,
    active_dirty: bool,
    open_scenes: &[OpenSceneSummary],
    state: &mut SceneListUiState,
    actions: &mut SceneListActions,
) {
    // If already open in a multi-open slot and not forcing replace, switch immediately!
    if !replace {
        if let Some(existing) = open_scenes.iter().find(|s| s.matches_entry(entry)) {
            actions.switch_open_scene = Some(existing.id);
            return;
        }
    }

    // Guard unsaved edits only when replacing the currently active dirty scene
    if replace && active_dirty {
        if let Some(ref p) = entry.abs_path {
            state.pending_confirm = Some(PendingSceneTransition::OpenPath {
                path: p.clone(),
                replace: true,
            });
        } else if let Some(pid) = entry.preset_id {
            state.pending_confirm = Some(PendingSceneTransition::LoadPreset {
                preset_id: pid.to_string(),
                replace: true,
            });
        } else if !entry.res_uri.is_empty() {
            state.pending_confirm = Some(PendingSceneTransition::OpenUri {
                uri: entry.res_uri.clone(),
                replace: true,
            });
        }
        return;
    }

    actions.open_scene_replace = replace;
    if let Some(ref p) = entry.abs_path {
        actions.open_scene_path = Some(p.clone());
    } else if let Some(pid) = entry.preset_id {
        actions.load_preset = Some(pid.to_string());
    } else if !entry.res_uri.is_empty() {
        actions.open_scene_uri = Some(entry.res_uri.clone());
    }
}

/// Draw the dockable `Scene List` panel.
#[allow(clippy::too_many_arguments)]
pub fn draw_scene_list_panel(
    ui: &mut Ui,
    host: &EngineHost,
    open_scenes: &[OpenSceneSummary],
    active_dirty: bool,
    state: &mut SceneListUiState,
    actions: &mut SceneListActions,
) {
    state.ensure_scanned(host);
    let is_playing = host.mode.is_playing();
    let project_root = host.project.vfs.project_root().map(Path::to_path_buf);

    // Clear stale drag if pointer is not down/released
    if ui.input(|i| !i.pointer.any_down() && !i.pointer.any_released()) {
        state.dragging_scene_key = None;
    }

    // ── 1. Top Toolbar: Search + New Scene + New Group + Refresh ──
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        draw_inline_icon(ui, 13.0, IconKind::Search, theme::TEXT_MUTED);
        let search_w = (ui.available_width() - 156.0).max(70.0);
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(search_w)
                .hint_text(t("scene_list.search_hint") /* Search scenes... */),
        );
        if !state.search.is_empty() && ui.small_button("×").clicked() {
            state.search.clear();
        }
        if ui
            .add_enabled(
                !is_playing,
                egui::Button::new(t("scene_list.new_scene_btn") /* + Scene */).small(),
            )
            .on_hover_text(t("scene_list.new_scene_tip") /* Create a new scene from template */)
            .clicked()
        {
            state.open_new_scene_dialog();
        }
        if ui
            .small_button(t("scene_list.new_group_btn") /* + Group */)
            .on_hover_text(t("scene_list.new_group_tip") /* Create a custom scene group */)
            .clicked()
        {
            let created = state
                .groups
                .create_custom_group(t("scene_list.new_group_default_name") /* New Group */);
            state.save_groups(project_root.as_deref());
            state.collapsed_groups.remove(&created.id);
            state.begin_group_rename(created.id, created.name);
        }
        if ui
            .small_button("↻")
            .on_hover_text(t("scene_list.rescan_tip") /* Rescan project scenes/ */)
            .clicked()
        {
            state.dirty_rescan = true;
        }
    });

    // ── 2. Group Filter Strip ──
    let groups_desc = state.groups.all_groups();
    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let all_selected = state.group_filter.is_none();
        if ui
            .selectable_label(all_selected, t("common.all") /* All */)
            .clicked()
        {
            state.group_filter = None;
        }
        for g in &groups_desc {
            // Only surface non-builtin groups in the quick filter bar to keep it compact
            if matches!(g.kind, SceneGroupKind::Builtin(_)) {
                continue;
            }
            let sel = state.group_filter.as_deref() == Some(g.id.as_str());
            if ui.selectable_label(sel, &g.name).clicked() {
                state.group_filter = if sel { None } else { Some(g.id.clone()) };
            }
        }
    });
    ui.separator();

    // ── 3. Bucket indexed scenes by resolved group ID ──
    let needle = state.search.trim().to_ascii_lowercase();
    let mut entries_by_group: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, entry) in state.entries.iter().enumerate() {
        let gid = state.groups.resolve_group_id(entry);
        if let Some(ref filter_gid) = state.group_filter {
            if &gid != filter_gid {
                continue;
            }
        }
        if !needle.is_empty() {
            let label = entry.display_label_with_config(&state.groups).to_ascii_lowercase();
            let hit = label.contains(&needle)
                || entry.stem.to_ascii_lowercase().contains(&needle)
                || entry.rel_path.to_ascii_lowercase().contains(&needle);
            if !hit {
                continue;
            }
        }
        entries_by_group.entry(gid).or_default().push(idx);
    }

    // ── 4. Grouped Scene List ScrollArea ──
    let mut group_to_delete: Option<String> = None;
    let mut move_scene_req: Option<(String, String)> = None;
    let mut commit_group_rename: Option<(String, String)> = None;
    let mut cancel_group_rename = false;
    let mut commit_scene_rename: Option<(usize, String)> = None;
    let mut cancel_scene_rename = false;
    let mut new_scene_for_group: Option<(String, NewSceneTemplate)> = None;

    egui::ScrollArea::vertical()
        .id_salt("splax_scene_list_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;

            for g in &groups_desc {
                if let Some(ref filter_gid) = state.group_filter {
                    if &g.id != filter_gid {
                        continue;
                    }
                }
                let member_indices = entries_by_group.get(&g.id).map(Vec::as_slice).unwrap_or(&[]);
                if member_indices.is_empty() && (!g.always_show_when_empty || !needle.is_empty()) {
                    continue;
                }

                let is_collapsed =
                    needle.is_empty() && state.collapsed_groups.contains(&g.id);
                let is_renaming_this_group = state
                    .renaming_group
                    .as_ref()
                    .map(|(gid, _)| gid == &g.id)
                    .unwrap_or(false);

                // ── Group Header Row ──
                let avail_w = ui.available_width().max(140.0);
                let (hdr_rect, hdr_resp) =
                    ui.allocate_exact_size(vec2(avail_w, 24.0), Sense::click());
                let drop_hover = state.dragging_scene_key.is_some() && hdr_resp.hovered();

                let hdr_bg = if drop_hover {
                    theme::ACCENT_BLUE_DIM
                } else if hdr_resp.hovered() {
                    Color32::from_rgb(38, 44, 56)
                } else {
                    Color32::from_rgb(30, 34, 43)
                };
                ui.painter()
                    .rect_filled(hdr_rect, CornerRadius::same(3), hdr_bg);
                ui.painter().rect_filled(
                    egui::Rect::from_min_max(
                        pos2(hdr_rect.left(), hdr_rect.top() + 2.0),
                        pos2(hdr_rect.left() + 3.0, hdr_rect.bottom() - 2.0),
                    ),
                    CornerRadius::same(1),
                    g.accent,
                );
                if drop_hover {
                    ui.painter().rect_stroke(
                        hdr_rect,
                        CornerRadius::same(3),
                        Stroke::new(1.2, theme::ACCENT_BLUE),
                        egui::StrokeKind::Inside,
                    );
                    if ui.input(|i| i.pointer.any_released()) {
                        if let Some(scene_key) = state.dragging_scene_key.take() {
                            move_scene_req = Some((scene_key, g.id.clone()));
                        }
                    }
                }

                // Chevron + Folder icon
                let tri_rect = egui::Rect::from_center_size(
                    pos2(hdr_rect.left() + 13.0, hdr_rect.center().y),
                    vec2(9.0, 9.0),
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
                let fld_rect = egui::Rect::from_center_size(
                    pos2(hdr_rect.left() + 28.0, hdr_rect.center().y),
                    vec2(12.5, 12.5),
                );
                paint_icon(
                    ui.painter(),
                    fld_rect,
                    if is_collapsed {
                        IconKind::Folder
                    } else {
                        IconKind::FolderOpen
                    },
                    g.accent,
                );

                // Count pill on right
                let count_text = format!("{}", member_indices.len());
                let count_galley = ui.painter().layout_no_wrap(
                    count_text,
                    egui::FontId::proportional(10.0),
                    theme::TEXT_MUTED,
                );
                let count_w = count_galley.size().x;
                ui.painter().galley(
                    pos2(
                        hdr_rect.right() - count_w - 8.0,
                        hdr_rect.center().y - count_galley.size().y * 0.5,
                    ),
                    count_galley,
                    theme::TEXT_MUTED,
                );

                // Inline group rename OR label
                let label_left = fld_rect.right() + 6.0;
                let label_right = (hdr_rect.right() - count_w - 14.0).max(label_left + 30.0);
                if is_renaming_this_group {
                    let edit_rect = egui::Rect::from_min_max(
                        pos2(label_left, hdr_rect.top() + 2.0),
                        pos2(label_right, hdr_rect.bottom() - 2.0),
                    );
                    let mut child_ui = ui.new_child(egui::UiBuilder::new().max_rect(edit_rect));
                    if let Some((_, ref mut buf)) = state.renaming_group {
                        let resp = child_ui.add(
                            egui::TextEdit::singleline(buf)
                                .desired_width(edit_rect.width())
                                .frame(true),
                        );
                        if state.renaming_group_just_started {
                            resp.request_focus();
                            state.renaming_group_just_started = false;
                        }
                        if child_ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                            cancel_group_rename = true;
                        } else if (resp.lost_focus()
                            && child_ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || resp.lost_focus()
                        {
                            commit_group_rename = Some((g.id.clone(), buf.clone()));
                        }
                    }
                } else {
                    let title_galley = ui.painter().layout_no_wrap(
                        g.name.clone(),
                        egui::FontId::proportional(11.5),
                        theme::TEXT_PRIMARY,
                    );
                    let clip = egui::Rect::from_min_max(
                        pos2(label_left, hdr_rect.top()),
                        pos2(label_right, hdr_rect.bottom()),
                    );
                    ui.painter().with_clip_rect(clip).galley(
                        pos2(label_left, hdr_rect.center().y - title_galley.size().y * 0.5),
                        title_galley,
                        theme::TEXT_PRIMARY,
                    );

                    if hdr_resp.double_clicked() {
                        state.begin_group_rename(g.id.clone(), g.name.clone());
                    } else if hdr_resp.clicked() {
                        if state.collapsed_groups.contains(&g.id) {
                            state.collapsed_groups.remove(&g.id);
                        } else {
                            state.collapsed_groups.insert(g.id.clone());
                        }
                    }
                }

                // Group context menu
                hdr_resp.context_menu(|ui| {
                    ui.label(egui::RichText::new(&g.name).strong());
                    ui.separator();
                    if !is_playing && !matches!(g.kind, SceneGroupKind::Builtin(_)) {
                        let default_tpl = if g.id == GROUP_ID_WHITEBOX {
                            NewSceneTemplate::WhiteboxLevel
                        } else {
                            NewSceneTemplate::BasicLitStage
                        };
                        if ui
                            .button(t("scene_list.new_scene_in_group") /* New Scene in This Group... */)
                            .clicked()
                        {
                            new_scene_for_group = Some((g.id.clone(), default_tpl));
                            ui.close_menu();
                        }
                    }
                    if ui
                        .button(t("scene_list.rename_group") /* Rename Group */)
                        .clicked()
                    {
                        state.begin_group_rename(g.id.clone(), g.name.clone());
                        ui.close_menu();
                    }
                    if g.deletable
                        && ui
                            .button(t("scene_list.delete_group") /* Delete Group */)
                            .clicked()
                    {
                        group_to_delete = Some(g.id.clone());
                        ui.close_menu();
                    }
                });

                if is_collapsed {
                    continue;
                }

                // ── Group Member Rows ──
                if member_indices.is_empty() {
                    ui.horizontal(|ui| {
                        ui.add_space(28.0);
                        ui.label(
                            egui::RichText::new(t("scene_list.empty_group_hint") /* Empty — drag a scene here or right-click to add */)
                                .size(10.0)
                                .italics()
                                .color(theme::TEXT_MUTED),
                        );
                    });
                    continue;
                }

                for &entry_idx in member_indices {
                    let entry = state.entries[entry_idx].clone();
                    let scene_key = entry.scene_key();
                    let display_name = entry.display_label_with_config(&state.groups);
                    let open_match = open_scenes.iter().find(|s| s.matches_entry(&entry));
                    let is_active = open_match.map(|s| s.is_active).unwrap_or(false);
                    let is_open_bg = open_match.map(|s| !s.is_active).unwrap_or(false);
                    let is_dirty = open_match.map(|s| s.dirty).unwrap_or(false);
                    let is_selected = state.selected_scene_key.as_deref() == Some(scene_key.as_str());
                    let is_renaming_scene = state
                        .renaming_scene
                        .as_ref()
                        .map(|(k, _)| k == &scene_key)
                        .unwrap_or(false);

                    let row_w = ui.available_width().max(140.0);
                    let (row_rect, row_resp) =
                        ui.allocate_exact_size(vec2(row_w, 23.0), Sense::click_and_drag());

                    if row_resp.drag_started() {
                        state.dragging_scene_key = Some(scene_key.clone());
                    }

                    let emerald = Color32::from_rgb(58, 204, 146);
                    let row_bg = if is_active {
                        theme::ACCENT_BLUE_DIM
                    } else if is_selected {
                        Color32::from_rgb(42, 49, 64)
                    } else if row_resp.hovered() {
                        theme::BG_HOVER
                    } else {
                        Color32::TRANSPARENT
                    };
                    if row_bg != Color32::TRANSPARENT {
                        ui.painter()
                            .rect_filled(row_rect, CornerRadius::same(3), row_bg);
                    }
                    if is_active {
                        ui.painter().rect_filled(
                            egui::Rect::from_min_max(
                                row_rect.min,
                                pos2(row_rect.left() + 2.5, row_rect.bottom()),
                            ),
                            CornerRadius::ZERO,
                            theme::ACCENT_BLUE,
                        );
                    } else if is_open_bg {
                        ui.painter().rect_filled(
                            egui::Rect::from_min_max(
                                row_rect.min,
                                pos2(row_rect.left() + 2.5, row_rect.bottom()),
                            ),
                            CornerRadius::ZERO,
                            emerald,
                        );
                    }

                    // Scene icon
                    let icon_rect = egui::Rect::from_center_size(
                        pos2(row_rect.left() + 24.0, row_rect.center().y),
                        vec2(12.5, 12.5),
                    );
                    let icon_col = if is_active {
                        theme::ACCENT_BLUE
                    } else if is_open_bg {
                        emerald
                    } else {
                        g.accent
                    };
                    paint_icon(ui.painter(), icon_rect, IconKind::Scene, icon_col);

                    // Right-side status badges (format / open / active / dirty)
                    let mut right_cursor = row_rect.right() - 6.0;
                    let badge_text = if is_active {
                        if is_dirty {
                            t("scene_list.badge.active_dirty") /* ACTIVE * */
                        } else {
                            t("scene_list.badge.active") /* ACTIVE */
                        }
                    } else if is_open_bg {
                        if is_dirty {
                            t("scene_list.badge.open_dirty") /* OPEN * */
                        } else {
                            t("scene_list.badge.open") /* OPEN */
                        }
                    } else {
                        entry.format_badge
                    };
                    let badge_col = if is_active {
                        if is_dirty {
                            theme::PAUSE_AMBER
                        } else {
                            theme::ACCENT_BLUE
                        }
                    } else if is_open_bg {
                        if is_dirty {
                            theme::PAUSE_AMBER
                        } else {
                            emerald
                        }
                    } else {
                        theme::TEXT_MUTED
                    };
                    let badge_g = ui.painter().layout_no_wrap(
                        badge_text.to_string(),
                        egui::FontId::proportional(9.5),
                        badge_col,
                    );
                    let bw = badge_g.size().x;
                    ui.painter().galley(
                        pos2(
                            right_cursor - bw,
                            row_rect.center().y - badge_g.size().y * 0.5,
                        ),
                        badge_g,
                        badge_col,
                    );
                    right_cursor -= bw + 8.0;

                    let text_left = icon_rect.right() + 6.0;
                    if is_renaming_scene {
                        let edit_rect = egui::Rect::from_min_max(
                            pos2(text_left, row_rect.top() + 2.0),
                            pos2(right_cursor.max(text_left + 40.0), row_rect.bottom() - 2.0),
                        );
                        let mut child_ui =
                            ui.new_child(egui::UiBuilder::new().max_rect(edit_rect));
                        if let Some((_, ref mut buf)) = state.renaming_scene {
                            let resp = child_ui.add(
                                egui::TextEdit::singleline(buf)
                                    .desired_width(edit_rect.width())
                                    .frame(true),
                            );
                            if state.renaming_scene_just_started {
                                resp.request_focus();
                                state.renaming_scene_just_started = false;
                            }
                            if child_ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                cancel_scene_rename = true;
                            } else if (resp.lost_focus()
                                && child_ui.input(|i| i.key_pressed(egui::Key::Enter)))
                                || resp.lost_focus()
                            {
                                commit_scene_rename = Some((entry_idx, buf.clone()));
                            }
                        }
                    } else {
                        let label_col = if is_active {
                            Color32::WHITE
                        } else {
                            theme::TEXT_PRIMARY
                        };
                        let name_g = ui.painter().layout_no_wrap(
                            display_name.clone(),
                            egui::FontId::proportional(11.5),
                            label_col,
                        );
                        let clip = egui::Rect::from_min_max(
                            pos2(text_left, row_rect.top()),
                            pos2(right_cursor.max(text_left + 20.0), row_rect.bottom()),
                        );
                        ui.painter().with_clip_rect(clip).galley(
                            pos2(text_left, row_rect.center().y - name_g.size().y * 0.5),
                            name_g,
                            label_col,
                        );

                        if row_resp.double_clicked() {
                            // Double-click opens in multi-open mode (or switches if already open)
                            if !is_playing {
                                dispatch_open_scene_entry(
                                    &entry,
                                    false,
                                    active_dirty,
                                    open_scenes,
                                    state,
                                    actions,
                                );
                            }
                        } else if row_resp.clicked() {
                            state.selected_scene_key = Some(scene_key.clone());
                        }
                    }

                    // Hover tooltip + context menu
                    let size_str = format_bytes_short(entry.size_bytes);
                    let tip = if size_str.is_empty() {
                        tf("scene_list.row_tip_no_size", &[("path", &entry.rel_path)]) /* {path}\nDouble-click to open (multi-scene) • Drag onto a group to move */
                    } else {
                        tf(
                            "scene_list.row_tip_with_size",
                            &[("path", &entry.rel_path), ("size", &size_str)],
                        ) /* {path} ({size})\nDouble-click to open (multi-scene) • Drag onto a group to move */
                    };

                    row_resp.on_hover_text(tip).context_menu(|ui| {
                        ui.label(egui::RichText::new(&display_name).strong());
                        ui.label(
                            egui::RichText::new(&entry.rel_path)
                                .size(10.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.separator();

                        if !is_playing {
                            let open_label = if open_match.is_some() {
                                t("scene_list.switch_to_open") /* Switch to Open Scene */
                            } else {
                                t("scene_list.open_scene_add_card") /* Open Scene (Add Card) */
                            };
                            if ui.button(open_label).clicked() {
                                dispatch_open_scene_entry(
                                    &entry,
                                    false,
                                    active_dirty,
                                    open_scenes,
                                    state,
                                    actions,
                                );
                                ui.close_menu();
                            }
                            if !is_active
                                && ui
                                    .button(t("scene_list.replace_active_scene") /* Replace Active Scene */)
                                    .clicked()
                            {
                                dispatch_open_scene_entry(
                                    &entry,
                                    true,
                                    active_dirty,
                                    open_scenes,
                                    state,
                                    actions,
                                );
                                ui.close_menu();
                            }
                            ui.separator();
                        }

                        if ui.button(t("outliner.rename_f2") /* Rename (F2) */).clicked() {
                            state.begin_scene_rename(scene_key.clone(), display_name.clone());
                            ui.close_menu();
                        }

                        ui.menu_button(t("scene_list.move_to_group") /* Move to Group */, |ui| {
                            for target_g in &groups_desc {
                                let cur = target_g.id == g.id;
                                if ui.selectable_label(cur, &target_g.name).clicked() {
                                    move_scene_req =
                                        Some((scene_key.clone(), target_g.id.clone()));
                                    ui.close_menu();
                                }
                            }
                        });

                        if entry.abs_path.is_some() && !is_playing {
                            if ui
                                .button(t("scene_list.duplicate_scene") /* Duplicate Scene... */)
                                .clicked()
                            {
                                state.duplicate_name = format!("{}_copy", entry.stem);
                                state.duplicate_source = Some(entry.clone());
                                ui.close_menu();
                            }
                        }

                        if !entry.res_uri.is_empty() && entry.res_uri.starts_with("res://") {
                            if ui
                                .button(t("scene_list.set_startup_scene") /* Set as Startup Scene */)
                                .clicked()
                            {
                                actions.set_startup_scene_uri = Some(entry.res_uri.clone());
                                ui.close_menu();
                            }
                        }

                        if !entry.is_builtin && entry.abs_path.is_some() && !is_playing {
                            ui.separator();
                            if ui
                                .button(
                                    egui::RichText::new(t("scene_list.delete_scene_file") /* Delete Scene File... */)
                                        .color(Color32::from_rgb(235, 96, 96)),
                                )
                                .clicked()
                            {
                                state.pending_delete = Some(entry.clone());
                                ui.close_menu();
                            }
                        }
                    });
                }
            }
        });

    // F2 shortcut to rename selected scene inside Scene List
    if ui.ctx().input(|i| i.key_pressed(egui::Key::F2))
        && !ui.ctx().wants_keyboard_input()
        && state.renaming_scene.is_none()
        && state.renaming_group.is_none()
    {
        if let Some(ref sel_key) = state.selected_scene_key.clone() {
            if let Some(entry) = state.entries.iter().find(|e| &e.scene_key() == sel_key) {
                let label = entry.display_label_with_config(&state.groups);
                state.begin_scene_rename(sel_key.clone(), label);
            }
        }
    }

    // ── 5. Apply deferred group/rename mutations ──
    if let Some((gid, tpl)) = new_scene_for_group {
        state.open_new_scene_dialog_for_group(&gid, tpl);
    }
    if cancel_group_rename {
        state.renaming_group = None;
    } else if let Some((gid, new_name)) = commit_group_rename {
        if state.groups.rename_group(&gid, &new_name) {
            state.save_groups(project_root.as_deref());
        }
        state.renaming_group = None;
    }
    if cancel_scene_rename {
        state.renaming_scene = None;
    } else if let Some((entry_idx, new_name)) = commit_scene_rename {
        if let Some(entry) = state.entries.get(entry_idx).cloned() {
            let trimmed = new_name.trim().to_string();
            if !trimmed.is_empty() {
                state.groups.rename_scene(&entry.scene_key(), &trimmed);
                state.save_groups(project_root.as_deref());
                actions.rename_scene_entry = Some((entry, trimmed));
            }
        }
        state.renaming_scene = None;
    }
    if let Some((scene_key, target_gid)) = move_scene_req {
        state.groups.assign_scene_to_group(&scene_key, &target_gid);
        state.save_groups(project_root.as_deref());
    }
    if let Some(gid) = group_to_delete {
        if let Some(deleted_name) = state.groups.delete_group(&gid) {
            if state.group_filter.as_deref() == Some(gid.as_str()) {
                state.group_filter = None;
            }
            state.save_groups(project_root.as_deref());
            actions.status_message = Some(tf(
                "scene_list.status.deleted_group",
                &[("name", &deleted_name), ("default_group", &GROUP_ID_DEFAULT)],
            ) /* Deleted group '{name}' (scenes moved back to '{default_group}') */);
        }
    }
}
