//! Scene lifecycle modals: New Scene Wizard, Unsaved Changes Guard, Duplicate Scene, Delete Scene.

use crate::i18n::{t, tf};
use crate::scene_list::groups::{GROUP_ID_DEFAULT, SceneGroupKind};
use crate::scene_list::scanner::sanitize_scene_file_stem;
use crate::scene_list::templates::NewSceneTemplate;
use crate::scene_list::{SceneListActions, SceneListUiState};
use crate::theme;
use egui::{Color32, CornerRadius, Stroke};
use engine_runtime::host::EngineHost;
use std::path::Path;

/// Render Scene Lifecycle Modals (New Scene Wizard, Unsaved Changes Guard, Duplicate & Delete).
pub fn draw_scene_lifecycle_modals(
    ctx: &egui::Context,
    host: &EngineHost,
    state: &mut SceneListUiState,
    actions: &mut SceneListActions,
) {
    let project_root = host.project.vfs.project_root().map(Path::to_path_buf);

    // ── 1. New Scene Dialog ──
    if state.new_modal_open {
        let mut keep_open = true;
        let mut create_clicked = false;
        let mut cancel_clicked = false;
        let assignable_groups: Vec<(String, String)> = state
            .groups
            .all_groups()
            .into_iter()
            .filter(|g| !matches!(g.kind, SceneGroupKind::Builtin(_)))
            .map(|g| (g.id, g.name))
            .collect();
        if !assignable_groups
            .iter()
            .any(|(id, _)| id == &state.new_scene_target_group)
        {
            state.new_scene_target_group = GROUP_ID_DEFAULT.to_string();
        }

        egui::Window::new(t("scene_list.dialog.new_scene_title") /* New Scene */)
            .id(egui::Id::new("splax_new_scene_modal"))
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .default_width(430.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                egui::Grid::new("splax_new_scene_grid")
                    .num_columns(2)
                    .spacing([10.0, 6.0])
                    .show(ui, |ui| {
                        ui.label(t("scene_list.dialog.scene_name") /* Scene Name: */);
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut state.new_scene_name)
                                .desired_width(260.0),
                        );
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                            create_clicked = true;
                        }
                        ui.end_row();

                        ui.label(t("scene_list.dialog.target_group") /* Target Group: */);
                        let cur_group_label = assignable_groups
                            .iter()
                            .find(|(id, _)| id == &state.new_scene_target_group)
                            .map(|(_, n)| n.as_str())
                            .unwrap_or(GROUP_ID_DEFAULT);
                        egui::ComboBox::from_id_salt("splax_new_scene_group_combo")
                            .width(260.0)
                            .selected_text(cur_group_label)
                            .show_ui(ui, |ui| {
                                for (gid, gname) in &assignable_groups {
                                    ui.selectable_value(
                                        &mut state.new_scene_target_group,
                                        gid.clone(),
                                        gname,
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label(t("scene_list.dialog.subfolder_optional") /* Subfolder (optional): */);
                        ui.add(
                            egui::TextEdit::singleline(&mut state.new_scene_subfolder)
                                .desired_width(260.0)
                                .hint_text("levels"),
                        );
                        ui.end_row();
                    });

                ui.add_space(6.0);
                ui.label(egui::RichText::new(t("scene_list.dialog.scene_template") /* Scene Template: */).strong());
                ui.add_space(2.0);
                for &tpl in NewSceneTemplate::ALL {
                    let selected = state.new_scene_template == tpl;
                    egui::Frame::new()
                        .fill(if selected {
                            theme::ACCENT_BLUE_DIM
                        } else {
                            Color32::from_rgb(30, 34, 42)
                        })
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .stroke(Stroke::new(
                            1.0,
                            if selected {
                                theme::ACCENT_BLUE
                            } else {
                                theme::BORDER_SUBTLE
                            },
                        ))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            if ui
                                .radio_value(&mut state.new_scene_template, tpl, tpl.label())
                                .clicked()
                            {
                                state.new_scene_template = tpl;
                            }
                            ui.label(
                                egui::RichText::new(tpl.description())
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                    ui.add_space(3.0);
                }

                ui.add_space(4.0);
                ui.checkbox(
                    &mut state.new_scene_save_now,
                    t("scene_list.dialog.save_now_checkbox") /* Save new .ron scene file to project scenes/ immediately */,
                );

                if state.new_scene_save_now {
                    let stem = sanitize_scene_file_stem(&state.new_scene_name);
                    let sub = state
                        .new_scene_subfolder
                        .trim()
                        .trim_matches(['/', '\\']);
                    let preview_rel = if sub.is_empty() {
                        format!("{}/{stem}.ron", host.project.manifest.paths.scenes)
                    } else {
                        format!("{}/{sub}/{stem}.ron", host.project.manifest.paths.scenes)
                    };
                    ui.label(
                        egui::RichText::new(tf("scene_list.dialog.target_preview", &[("path", &preview_rel)]) /* Target: {path} */)
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                    );
                }

                ui.separator();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button(egui::RichText::new(t("scene_list.dialog.create_scene") /* Create Scene */).strong())
                        .clicked()
                    {
                        create_clicked = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        cancel_clicked = true;
                    }
                });
            });

        if create_clicked {
            let name = if state.new_scene_name.trim().is_empty() {
                "NewLevel".to_string()
            } else {
                state.new_scene_name.trim().to_string()
            };
            let save_path = if state.new_scene_save_now {
                project_root.as_ref().map(|root| {
                    let mut dir = root.join(&host.project.manifest.paths.scenes);
                    let sub = state.new_scene_subfolder.trim().trim_matches(['/', '\\']);
                    if !sub.is_empty() {
                        dir = dir.join(sub);
                    }
                    let stem = sanitize_scene_file_stem(&name);
                    dir.join(format!("{stem}.ron"))
                })
            } else {
                None
            };
            actions.create_new_scene = Some((
                name,
                state.new_scene_template,
                save_path,
                state.new_scene_target_group.clone(),
            ));
            state.new_modal_open = false;
        } else if cancel_clicked || !keep_open {
            state.new_modal_open = false;
        }
    }

    // ── 2. Unsaved Changes Lifecycle Guard Modal ──
    if let Some(pending) = state.pending_confirm.clone() {
        let mut keep_open = true;
        let mut save_and_continue = false;
        let mut discard_and_continue = false;
        let mut cancel = false;
        let is_revert = pending.is_revert();

        egui::Window::new(if is_revert {
            t("scene_list.dialog.revert_title") /* Revert Scene from Disk? */
        } else {
            t("scene_list.dialog.unsaved_title") /* Unsaved Scene Changes */
        })
        .id(egui::Id::new("splax_unsaved_scene_guard_modal"))
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(false)
        .default_width(400.0)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            let target_desc = pending.summary_label();
            if is_revert {
                ui.label(tf("scene_list.dialog.revert_body", &[("action", &target_desc)]) /* You have unsaved edits. Are you sure you want to {action}? All unsaved changes will be discarded. */);
            } else {
                ui.label(tf("scene_list.dialog.unsaved_body", &[("action", &target_desc)]) /* There are unsaved changes before you {action}. */);
                ui.add_space(3.0);
                ui.label(
                    egui::RichText::new(
                        t("scene_list.dialog.unsaved_safety_hint") /* If saving fails or is cancelled, the current scene will remain open so no edits are lost. */,
                    )
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
                );
            }
            ui.add_space(10.0);
            ui.separator();
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !is_revert
                    && ui
                        .button(
                            egui::RichText::new(t("scene_list.dialog.save_and_continue") /* Save & Continue */)
                                .strong()
                                .color(theme::ACCENT_BLUE),
                        )
                        .clicked()
                {
                    save_and_continue = true;
                }
                let discard_label = if is_revert {
                    t("scene_list.dialog.discard_and_revert") /* Discard Changes & Revert */
                } else {
                    t("scene_list.dialog.discard_and_continue") /* Discard & Continue */
                };
                if ui
                    .button(egui::RichText::new(discard_label).color(theme::PAUSE_AMBER))
                    .clicked()
                {
                    discard_and_continue = true;
                }
                if ui.button(t("common.cancel") /* Cancel */).clicked() {
                    cancel = true;
                }
            });
        });

        if save_and_continue {
            actions.save_and_continue = Some(pending);
            state.pending_confirm = None;
        } else if discard_and_continue {
            actions.discard_and_continue = Some(pending);
            state.pending_confirm = None;
        } else if cancel || !keep_open {
            state.pending_confirm = None;
        }
    }

    // ── 3. Duplicate Scene Modal ──
    if let Some(src) = state.duplicate_source.clone() {
        let mut keep_open = true;
        let mut do_dup = false;
        let mut cancel = false;

        egui::Window::new(t("scene_list.dialog.duplicate_title") /* Duplicate Scene */)
            .id(egui::Id::new("splax_duplicate_scene_modal"))
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .default_width(380.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(tf("scene_list.dialog.source_path", &[("path", &src.rel_path)]) /* Source: {path} */);
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(t("scene_list.dialog.new_name") /* New Name: */);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut state.duplicate_name)
                            .desired_width(240.0),
                    );
                    if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        do_dup = true;
                    }
                });
                ui.add_space(8.0);
                ui.separator();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button(egui::RichText::new(t("scene_list.dialog.duplicate_btn") /* Duplicate */).strong())
                        .clicked()
                    {
                        do_dup = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        cancel = true;
                    }
                });
            });

        if do_dup {
            let new_stem = sanitize_scene_file_stem(&state.duplicate_name);
            if let Some(src_path) = src.abs_path.as_deref() {
                let ext = src_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ron");
                let parent = src_path.parent().unwrap_or_else(|| Path::new("."));
                let dst_path = parent.join(format!("{new_stem}.{ext}"));
                if dst_path.exists() {
                    actions.status_message = Some(tf(
                        "scene_list.status.duplicate_exists",
                        &[("path", &dst_path.display())],
                    ) /* Duplicate failed: '{path}' already exists */);
                } else {
                    match std::fs::copy(src_path, &dst_path) {
                        Ok(_) => {
                            let src_group = state.groups.resolve_group_id(&src);
                            if let Some(ref root) = project_root {
                                if let Ok(rel) = dst_path.strip_prefix(root) {
                                    let uri =
                                        format!("res://{}", rel.to_string_lossy().replace('\\', "/"));
                                    state.groups.assign_scene_to_group(&uri, &src_group);
                                    state.save_groups(Some(root));
                                }
                            }
                            state.dirty_rescan = true;
                            actions.status_message = Some(tf(
                                "scene_list.status.duplicated",
                                &[("path", &dst_path.display())],
                            ) /* Duplicated scene -> {path} */);
                        }
                        Err(e) => {
                            actions.status_message =
                                Some(tf("scene_list.status.duplicate_failed", &[("e", &e)]) /* Duplicate failed: {e} */);
                        }
                    }
                }
            } else {
                actions.status_message = Some(
                    (t("scene_list.status.builtin_cannot_duplicate") /* Built-in presets without a disk file cannot be duplicated directly */).to_string(),
                );
            }
            state.duplicate_source = None;
        } else if cancel || !keep_open {
            state.duplicate_source = None;
        }
    }

    // ── 4. Delete Scene Confirmation Modal ──
    if let Some(target) = state.pending_delete.clone() {
        let mut keep_open = true;
        let mut do_del = false;
        let mut cancel = false;

        egui::Window::new(t("scene_list.dialog.delete_title") /* Delete Scene File? */)
            .id(egui::Id::new("splax_delete_scene_modal"))
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .default_width(380.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(tf(
                    "scene_list.dialog.delete_confirm_body",
                    &[("path", &target.rel_path)],
                ) /* Permanently delete '{path}' from disk? */);
                ui.label(
                    egui::RichText::new(t("scene_list.dialog.cannot_undo") /* This action cannot be undone. */)
                        .size(10.5)
                        .color(theme::PAUSE_AMBER),
                );
                ui.add_space(8.0);
                ui.separator();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button(
                            egui::RichText::new(t("scene_list.dialog.delete_file_btn") /* Delete File */)
                                .strong()
                                .color(Color32::from_rgb(235, 96, 96)),
                        )
                        .clicked()
                    {
                        do_del = true;
                    }
                    if ui.button(t("common.cancel") /* Cancel */).clicked() {
                        cancel = true;
                    }
                });
            });

        if do_del {
            if let Some(ref p) = target.abs_path {
                match std::fs::remove_file(p) {
                    Ok(()) => {
                        state.dirty_rescan = true;
                        actions.deleted_scene_path = Some(p.clone());
                        actions.status_message = Some(tf(
                            "scene_list.status.deleted",
                            &[("path", &target.rel_path)],
                        ) /* Deleted scene '{path}' */);
                    }
                    Err(e) => {
                        actions.status_message =
                            Some(tf("scene_list.status.delete_failed", &[("e", &e)]) /* Delete failed: {e} */);
                    }
                }
            }
            state.pending_delete = None;
        } else if cancel || !keep_open {
            state.pending_delete = None;
        }
    }
}
