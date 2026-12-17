use crate::i18n::{t, tf};
use engine_anim::{AnimClip, AnimNotifyKind, AnimParamValue, AnimPlayerComp, SkeletonComp};
use engine_command::command::{EngineCommand, SimControl};
use engine_ecs::components::EntityId;
use engine_ecs::world::EntityPatch;
use engine_runtime::host::{EngineHost, EngineMode};

/// Persistent UI state for the Ink Studio-inspired Animation Timeline dock tab.
#[derive(Default)]
pub struct TimelineUiState {
    pub active_entity: Option<EntityId>,
    pub selected_clip: String,
    pub scrub_time: f32,
}

/// Output emitted by one frame of the Animation Timeline dock tab.
#[derive(Default)]
pub struct TimelineOut {
    pub select_entity: Option<EntityId>,
    pub clear_edit_anim_preview: bool,
}

const STEPPED_FPS_PRESETS: &[(&str, Option<f32>)] = &[
    ("Smooth", None),
    ("24", Some(24.0)),
    ("15", Some(15.0)),
    ("12", Some(12.0)),
    ("8", Some(8.0)),
];

pub fn draw_timeline_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    selected_entity: Option<EntityId>,
    state: &mut TimelineUiState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> TimelineOut {
    let mut out = TimelineOut::default();
    let world = host.active_world();
    let is_playing = host.mode.is_playing();

    // Collect all entities that have an AnimPlayerComp
    let mut anim_entities: Vec<(EntityId, String)> = Vec::new();
    for &id in world.entity_ids() {
        if let Some(e) = world.hecs_entity(id) {
            if world.ecs.get::<&AnimPlayerComp>(e).is_ok() {
                let name = world
                    .entity_summary(id)
                    .map(|s| s.name)
                    .unwrap_or_else(|| format!("Entity_{}", id.0));
                anim_entities.push((id, name));
            }
        }
    }

    if anim_entities.is_empty() {
        ui.vertical_centered(|ui| {
            ui.add_space(14.0);
            ui.label(t("timeline.no_animated_entities_current_scene") /* No animated entities in the current scene. */);
            ui.small(t("timeline.tip_load_anim_showcase_preset") /* Tip: Load the 'Anim Showcase' preset or add [Skeleton] + [AnimPlayer] in the Inspector. */);
        });
        state.active_entity = None;
        return out;
    }

    // Follow Hierarchy/Viewport selection automatically when it has an AnimPlayerComp
    if let Some(sel) = selected_entity {
        if anim_entities.iter().any(|(id, _)| *id == sel) {
            state.active_entity = Some(sel);
        }
    }
    let target_id = match state.active_entity {
        Some(id) if anim_entities.iter().any(|(eid, _)| *eid == id) => id,
        _ => {
            let first = anim_entities[0].0;
            state.active_entity = Some(first);
            first
        }
    };

    let Some(e) = world.hecs_entity(target_id) else {
        return out;
    };
    let Ok(player_ref) = world.ecs.get::<&AnimPlayerComp>(e) else {
        return out;
    };
    let player = (*player_ref).clone();
    let skel_ref = world.ecs.get::<&SkeletonComp>(e).ok();
    let has_skeleton = skel_ref.is_some();
    let snap = player.inspect_snapshot(skel_ref.as_deref());

    // Determine currently displayed clip
    let displayed_clip_name = if is_playing {
        if !snap.current_clip.is_empty() {
            snap.current_clip.clone()
        } else {
            player
                .clips
                .first()
                .map(|c| c.name.clone())
                .unwrap_or_default()
        }
    } else {
        let valid = !state.selected_clip.is_empty()
            && player.clips.iter().any(|c| c.name == state.selected_clip);
        if valid {
            state.selected_clip.clone()
        } else if !snap.current_clip.is_empty()
            && player.clips.iter().any(|c| c.name == snap.current_clip)
        {
            state.selected_clip = snap.current_clip.clone();
            snap.current_clip.clone()
        } else if let Some(first) = player.clips.first() {
            state.selected_clip = first.name.clone();
            first.name.clone()
        } else {
            String::new()
        }
    };

    let active_clip: Option<&AnimClip> = player
        .clips
        .iter()
        .find(|c| c.name == displayed_clip_name);
    let raw_duration = active_clip
        .map(|c| c.duration)
        .unwrap_or(snap.clip_duration);
    let duration = if raw_duration.is_finite() {
        raw_duration.clamp(0.01, 3600.0)
    } else {
        1.0
    };

    if is_playing {
        state.scrub_time = if snap.state_time.is_finite() {
            snap.state_time.clamp(0.0, duration)
        } else {
            0.0
        };
    } else {
        state.scrub_time = if state.scrub_time.is_finite() {
            state.scrub_time.clamp(0.0, duration)
        } else {
            0.0
        };
    }

    // ── Row 1: Entity selector | Clip selector | Transport | Stepped Pixel FPS ──
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        // Entity selector
        let target_label = anim_entities
            .iter()
            .find(|(id, _)| *id == target_id)
            .map(|(id, n)| format!("#{} {n}", id.0))
            .unwrap_or_else(|| format!("#{}", target_id.0));
        egui::ComboBox::from_id_salt("timeline_entity_combo")
            .width(135.0)
            .selected_text(target_label)
            .show_ui(ui, |ui| {
                for (id, name) in &anim_entities {
                    let lbl = format!("#{} {name}", id.0);
                    if ui.selectable_label(*id == target_id, lbl).clicked() {
                        state.active_entity = Some(*id);
                        state.selected_clip.clear();
                        state.scrub_time = 0.0;
                        out.select_entity = Some(*id);
                    }
                }
            });

        // Clip / State selector
        egui::ComboBox::from_id_salt("timeline_clip_combo")
            .width(130.0)
            .selected_text(if displayed_clip_name.is_empty() {
                t("timeline.no_clips") /* (no clips) */
            } else {
                displayed_clip_name.as_str()
            })
            .show_ui(ui, |ui| {
                for clip in &player.clips {
                    let selected = clip.name == displayed_clip_name;
                    let label = format!("{} ({:.2}s)", clip.name, clip.duration);
                    if ui.selectable_label(selected, label).clicked() {
                        state.selected_clip = clip.name.clone();
                        state.scrub_time = 0.0;
                        if is_playing {
                            commands_out.push((
                                EngineCommand::AnimPlay {
                                    entity: target_id,
                                    clip_or_state: clip.name.clone(),
                                    crossfade: 0.10,
                                },
                                None,
                            ));
                        } else if has_skeleton {
                            commands_out.push((
                                EngineCommand::AnimScrub {
                                    entity: target_id,
                                    clip_or_state: Some(clip.name.clone()),
                                    time: 0.0,
                                },
                                Some(format!("anim_scrub:{}", target_id.0)),
                            ));
                        }
                    }
                }
            });

        ui.separator();

        // Transport Controls
        let running = host.mode == EngineMode::Play { paused: false };
        if ui
            .selectable_label(
                running,
                if running {
                    t("timeline.pause") /* ⏸ Pause */
                } else {
                    t("timeline.play") /* ▶ Play */
                },
            )
            .on_hover_text(if is_playing {
                t("timeline.pause_resume_play_simulation") /* Pause / Resume Play simulation */
            } else {
                t("timeline.enter_play_mode_preview_live") /* Enter Play Mode to preview live animation, springs, IK & state machine */
            })
            .clicked()
        {
            commands_out.push((
                EngineCommand::SetSimControl {
                    control: if running {
                        SimControl::Pause
                    } else {
                        SimControl::Play
                    },
                },
                None,
            ));
        }
        if ui
            .small_button("⏭")
            .on_hover_text(t("timeline.step_1_fixed_animation_physics") /* Step 1 fixed animation/physics frame */)
            .clicked()
        {
            commands_out.push((
                EngineCommand::StepSim {
                    frames: 1,
                    dt: None,
                },
                None,
            ));
        }

        if !is_playing && host.is_edit_anim_preview_active() {
            if ui
                .small_button(t("timeline.reset_bind") /* ↺ Reset Bind */)
                .on_hover_text(t("timeline.exit_edit_scrub_preview_restore") /* Exit Edit scrub preview and restore exact bind pose (O(1)) */)
                .clicked()
            {
                out.clear_edit_anim_preview = true;
                state.scrub_time = 0.0;
            }
        }

        ui.separator();

        // Time slider
        let mut scrub_t = state.scrub_time;
        let slider = ui.add(
            egui::Slider::new(&mut scrub_t, 0.0..=duration)
                .fixed_decimals(2)
                .suffix("s")
                .max_decimals(3),
        );
        if slider.changed() && has_skeleton && (!displayed_clip_name.is_empty() || is_playing) {
            state.scrub_time = if scrub_t.is_finite() {
                scrub_t.clamp(0.0, duration)
            } else {
                0.0
            };
            commands_out.push((
                EngineCommand::AnimScrub {
                    entity: target_id,
                    // Preserve active StateMachine state name during Play-mode scrubbing!
                    clip_or_state: if is_playing {
                        None
                    } else {
                        Some(displayed_clip_name.clone())
                    },
                    time: state.scrub_time,
                },
                Some(format!("anim_scrub:{}", target_id.0)),
            ));
        }

        ui.separator();

        // Stepped Pixel FPS quick selector (Ink Studio aesthetic!)
        ui.weak(t("timeline.fps") /* FPS: */);
        let cur_fps = player.quantize_fps;
        for &(lbl, preset_fps) in STEPPED_FPS_PRESETS {
            let active = match (cur_fps, preset_fps) {
                (None, None) => true,
                (Some(a), Some(b)) => (a - b).abs() < 0.25,
                _ => false,
            };
            let display_lbl = if preset_fps.is_none() {
                t("common.smooth") /* Smooth */
            } else {
                lbl
            };
            let btn = ui.add_enabled(
                !is_playing,
                egui::SelectableLabel::new(active, display_lbl),
            );
            if !is_playing && btn.clicked() && !active {
                let mut patched = player.clone();
                patched.quantize_fps = preset_fps;
                commands_out.push((
                    EngineCommand::PatchEntity {
                        id: target_id,
                        patch: EntityPatch::default().with_set("anim_player", &patched),
                    },
                    None,
                ));
            }
        }

        // Live state badge
        if is_playing {
            ui.separator();
            let mut status = tf("timeline.state_current_state", &[("current_state", &snap.current_state)]) /* State: {current_state} */;
            if let Some(ref cf) = snap.crossfading_from {
                status.push_str(&tf("timeline.fade_cf", &[("cf", &cf)]) /* (fade ← {cf}) */);
            }
            if !snap.active_layers.is_empty() {
                let n_layers = snap.active_layers.len();
                status.push_str(&tf("timeline.n_layers_layer_s", &[("n_layers", &n_layers)]) /* | {n_layers} layer(s) */);
            }
            ui.colored_label(egui::Color32::from_rgb(105, 230, 150), status);
        } else if host.is_edit_anim_preview_active() {
            ui.separator();
            ui.colored_label(
                egui::Color32::from_rgb(255, 200, 90),
                t("timeline.previewing_scrub_pose_non_destructive") /* Previewing Scrub Pose (non-destructive) */,
            );
        }
    });

    // ── Row 2 (optional): State Machine / Runtime Parameter Bar ──
    let empty_params = std::collections::BTreeMap::new();
    let param_map = if is_playing {
        &snap.params
    } else if let Some(ref sm) = player.state_machine {
        &sm.initial_params
    } else {
        &empty_params
    };
    if !param_map.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            ui.weak(if is_playing {
                t("timeline.params_live") /* Params (Live): */
            } else {
                t("timeline.params_init") /* Params (Init): */
            });
            let mut edited_init = if !is_playing {
                player.state_machine.as_ref().map(|sm| sm.initial_params.clone())
            } else {
                None
            };
            let mut init_changed = false;

            for (k, v) in param_map {
                match v {
                    AnimParamValue::Float(val) => {
                        let mut f = if val.is_finite() { *val } else { 0.0 };
                        ui.label(k);
                        if ui
                            .add(
                                egui::DragValue::new(&mut f)
                                    .speed(0.05)
                                    .range(-10.0..=10.0)
                                    .fixed_decimals(2),
                            )
                            .changed()
                        {
                            if is_playing {
                                commands_out.push((
                                    EngineCommand::AnimSetParam {
                                        entity: target_id,
                                        param: k.clone(),
                                        value: AnimParamValue::Float(f),
                                    },
                                    Some(format!("anim_param:{}:{k}", target_id.0)),
                                ));
                            } else if let Some(ref mut map) = edited_init {
                                map.insert(k.clone(), AnimParamValue::Float(f));
                                init_changed = true;
                            }
                        }
                    }
                    AnimParamValue::Bool(val) => {
                        let mut b = *val;
                        if ui.checkbox(&mut b, k).changed() {
                            if is_playing {
                                commands_out.push((
                                    EngineCommand::AnimSetParam {
                                        entity: target_id,
                                        param: k.clone(),
                                        value: AnimParamValue::Bool(b),
                                    },
                                    None,
                                ));
                            } else if let Some(ref mut map) = edited_init {
                                map.insert(k.clone(), AnimParamValue::Bool(b));
                                init_changed = true;
                            }
                        }
                    }
                    AnimParamValue::Int(val) => {
                        let mut i = *val;
                        ui.label(k);
                        if ui.add(egui::DragValue::new(&mut i).speed(1)).changed() {
                            if is_playing {
                                commands_out.push((
                                    EngineCommand::AnimSetParam {
                                        entity: target_id,
                                        param: k.clone(),
                                        value: AnimParamValue::Int(i),
                                    },
                                    None,
                                ));
                            } else if let Some(ref mut map) = edited_init {
                                map.insert(k.clone(), AnimParamValue::Int(i));
                                init_changed = true;
                            }
                        }
                    }
                    AnimParamValue::Trigger(_) => {
                        if ui
                            .add_enabled(is_playing, egui::Button::new(format!("⚡ {k}")).small())
                            .on_hover_text(t("timeline.fire_state_machine_trigger_play") /* Fire State Machine Trigger (Play Mode) */)
                            .clicked()
                        {
                            commands_out.push((
                                EngineCommand::AnimSetParam {
                                    entity: target_id,
                                    param: k.clone(),
                                    value: AnimParamValue::Trigger(true),
                                },
                                None,
                            ));
                        }
                    }
                }
            }

            if init_changed {
                if let Some(new_map) = edited_init {
                    let mut patched = player.clone();
                    if let Some(ref mut sm_mut) = patched.state_machine {
                        sm_mut.initial_params = new_map;
                    }
                    commands_out.push((
                        EngineCommand::PatchEntity {
                            id: target_id,
                            patch: EntityPatch::default().with_set("anim_player", &patched),
                        },
                        Some(format!("anim_init_param:{}", target_id.0)),
                    ));
                }
            }
        });
    }

    ui.separator();

    // ── Row 3: Multi-Track Keyframe & Notify Dope Sheet Canvas ──
    let Some(clip) = active_clip else {
        ui.weak(t("timeline.selected_entity_has_no_animclips") /* Selected entity has no AnimClips yet. */);
        return out;
    };

    let effective_fps = clip.quantize_fps.or(player.quantize_fps);
    let ruler_h = 22.0f32;
    let row_h = 20.0f32;
    let label_w = 128.0f32;
    let total_rows = 1 + clip.tracks.len(); // Row 0 = Notifies, Rows 1.. = Bone tracks
    let content_h = (ruler_h + total_rows as f32 * row_h + 6.0).max(70.0);

    egui::ScrollArea::vertical()
        .id_salt("timeline_tracks_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let avail_w = ui.available_width().max(label_w + 140.0);
            let (rect, resp) = ui.allocate_exact_size(
                egui::vec2(avail_w, content_h),
                egui::Sense::click_and_drag(),
            );
            let painter = ui.painter_at(rect);

            let track_x0 = rect.min.x + label_w;
            let track_w = (rect.max.x - track_x0 - 10.0).max(60.0);
            let time_to_x = |t: f32| -> f32 {
                let norm = if t.is_finite() {
                    (t / duration).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                track_x0 + norm * track_w
            };

            // Background panels
            painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(20, 23, 31));
            painter.rect_filled(
                egui::Rect::from_min_max(rect.min, egui::pos2(track_x0, rect.max.y)),
                0.0,
                egui::Color32::from_rgb(26, 30, 40),
            );
            // Ruler background
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(track_x0, rect.min.y),
                    egui::pos2(rect.max.x, rect.min.y + ruler_h),
                ),
                0.0,
                egui::Color32::from_rgb(31, 36, 48),
            );
            painter.line_segment(
                [egui::pos2(track_x0, rect.min.y), egui::pos2(track_x0, rect.max.y)],
                egui::Stroke::new(1.0, egui::Color32::from_rgb(55, 62, 78)),
            );

            // Stepped Pixel FPS vertical frame guides (bounded to at most 240 lines for UI safety)
            if let Some(fps) = effective_fps {
                if fps.is_finite() && fps > 0.5 && fps <= 60.0 {
                    let est_frames = (duration * fps).ceil();
                    if est_frames.is_finite() && est_frames <= 240.0 {
                        let step = 1.0 / fps;
                        let count = (est_frames as usize).min(240);
                        for fi in 0..=count {
                            let ft = fi as f32 * step;
                            if ft > duration + 1e-4 {
                                break;
                            }
                            let x = time_to_x(ft);
                            painter.line_segment(
                                [
                                    egui::pos2(x, rect.min.y + ruler_h),
                                    egui::pos2(x, rect.max.y),
                                ],
                                egui::Stroke::new(
                                    1.0,
                                    egui::Color32::from_rgba_unmultiplied(110, 130, 175, 22),
                                ),
                            );
                        }
                    }
                }
            }

            // Ruler major time ticks (adaptive spacing targeting ~6-12 labels, strictly capped)
            let raw_step = (duration / 8.0).max(0.05);
            let tick_step = [0.05f32, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 300.0]
                .iter()
                .copied()
                .find(|&s| s >= raw_step)
                .unwrap_or((duration / 6.0).max(1.0));
            let max_ticks = ((duration / tick_step).ceil() as usize).min(64);
            for ti in 0..=max_ticks {
                let tk = ti as f32 * tick_step;
                if tk > duration + 1e-4 {
                    break;
                }
                let x = time_to_x(tk);
                painter.line_segment(
                    [
                        egui::pos2(x, rect.min.y + ruler_h - 6.0),
                        egui::pos2(x, rect.min.y + ruler_h),
                    ],
                    egui::Stroke::new(1.0, egui::Color32::from_rgb(135, 148, 175)),
                );
                painter.text(
                    egui::pos2(x + 2.0, rect.min.y + 3.0),
                    egui::Align2::LEFT_TOP,
                    format!("{tk:.1}s"),
                    egui::FontId::monospace(10.0),
                    egui::Color32::from_rgb(165, 178, 205),
                );
            }
            painter.text(
                egui::pos2(rect.min.x + 8.0, rect.min.y + 4.0),
                egui::Align2::LEFT_TOP,
                if let Some(fps) = effective_fps.filter(|f| f.is_finite() && *f > 0.5) {
                    tf("timeline.tracks_fps_fps", &[("fps", &format!("{:.0}", fps))]) /* Tracks ({fps}fps) */
                } else {
                    t("timeline.tracks_smooth") /* Tracks (Smooth) */.to_string()
                },
                egui::FontId::proportional(11.0),
                egui::Color32::from_rgb(180, 195, 220),
            );

            // Handle click / drag scrubbing on track canvas
            if (resp.clicked() || resp.dragged()) && has_skeleton {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if pos.x >= track_x0 - 4.0 {
                        let u = ((pos.x - track_x0) / track_w).clamp(0.0, 1.0);
                        let new_t = u * duration;
                        state.scrub_time = new_t;
                        commands_out.push((
                            EngineCommand::AnimScrub {
                                entity: target_id,
                                // Preserve active StateMachine state name during Play-mode scrubbing!
                                clip_or_state: if is_playing {
                                    None
                                } else {
                                    Some(clip.name.clone())
                                },
                                time: new_t,
                            },
                            Some(format!("anim_scrub:{}", target_id.0)),
                        ));
                    }
                }
            }

            let hover_pos = ui.input(|i| i.pointer.hover_pos());
            let mut tooltip_text: Option<String> = None;

            // Row 0: Notifies Lane
            let notify_y0 = rect.min.y + ruler_h;
            let notify_cy = notify_y0 + row_h * 0.5;
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(track_x0, notify_y0),
                    egui::pos2(rect.max.x, notify_y0 + row_h),
                ),
                0.0,
                egui::Color32::from_rgb(28, 30, 42),
            );
            let n_notifies = clip.notifies.len();
            painter.text(
                egui::pos2(rect.min.x + 8.0, notify_cy),
                egui::Align2::LEFT_CENTER,
                tf("timeline.notifies_n_notifies", &[("n_notifies", &n_notifies)]) /* ⚡ Notifies ({n_notifies}) */,
                egui::FontId::proportional(11.0),
                egui::Color32::from_rgb(255, 200, 100),
            );
            for notify in &clip.notifies {
                if !notify.time.is_finite() {
                    continue;
                }
                let x = time_to_x(notify.time);
                let col = match notify.kind {
                    AnimNotifyKind::GameplayEvent => egui::Color32::from_rgb(80, 225, 255),
                    AnimNotifyKind::GameplayCue => egui::Color32::from_rgb(255, 185, 65),
                    AnimNotifyKind::LuauCallback => egui::Color32::from_rgb(210, 130, 255),
                };
                draw_diamond(&painter, egui::pos2(x, notify_cy), 5.0, col);
                if let Some(hp) = hover_pos {
                    if hp.distance(egui::pos2(x, notify_cy)) < 8.0 {
                        let kind_lbl = notify_kind_label(notify.kind);
                        tooltip_text = Some(tf("timeline.notify_tag_kind_kind_lbl", &[("tag", &notify.tag), ("kind_lbl", &kind_lbl), ("time", &format!("{:.3}", notify.time)), ("magnitude", &format!("{:.1}", notify.magnitude))]) /* Notify: {tag}\nKind: {kind_lbl} | t={time}s | mag={magnitude} */);
                    }
                }
            }

            // Rows 1..N: Per-Bone Keyframe Tracks
            for (idx, track) in clip.tracks.iter().enumerate() {
                let y0 = rect.min.y + ruler_h + (idx + 1) as f32 * row_h;
                let cy = y0 + row_h * 0.5;
                if idx % 2 == 1 {
                    painter.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(track_x0, y0),
                            egui::pos2(rect.max.x, y0 + row_h),
                        ),
                        0.0,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 7),
                    );
                }
                painter.line_segment(
                    [egui::pos2(rect.min.x, y0), egui::pos2(rect.max.x, y0)],
                    egui::Stroke::new(0.5, egui::Color32::from_rgb(42, 48, 62)),
                );
                painter.text(
                    egui::pos2(rect.min.x + 8.0, cy),
                    egui::Align2::LEFT_CENTER,
                    &track.bone_name,
                    egui::FontId::proportional(11.0),
                    egui::Color32::from_rgb(210, 220, 238),
                );
                for kf in &track.keyframes {
                    if !kf.time.is_finite() {
                        continue;
                    }
                    let x = time_to_x(kf.time);
                    let col = if kf.pos.is_some() && kf.rot_deg.is_some() {
                        egui::Color32::from_rgb(255, 210, 75)
                    } else if kf.rot_deg.is_some() {
                        egui::Color32::from_rgb(125, 220, 145)
                    } else if kf.pos.is_some() {
                        egui::Color32::from_rgb(110, 185, 255)
                    } else {
                        egui::Color32::from_rgb(230, 150, 240)
                    };
                    draw_diamond(&painter, egui::pos2(x, cy), 4.2, col);
                    if let Some(hp) = hover_pos {
                        if hp.distance(egui::pos2(x, cy)) < 7.5 {
                            let mut channels = Vec::new();
                            if let Some(p) = kf.pos {
                                channels.push(tf("timeline.pos_x_y_z", &[("x", &format!("{:.2}", p[0])), ("y", &format!("{:.2}", p[1])), ("z", &format!("{:.2}", p[2]))]) /* pos=({x},{y},{z}) */);
                            }
                            if let Some(r) = kf.rot_deg {
                                channels.push(tf("timeline.rot_x_y_z", &[("x", &format!("{:.0}", r[0])), ("y", &format!("{:.0}", r[1])), ("z", &format!("{:.0}", r[2]))]) /* rot=({x}°,{y}°,{z}°) */);
                            }
                            if let Some(s) = kf.scale {
                                channels.push(tf("timeline.scl_x_y_z", &[("x", &format!("{:.2}", s[0])), ("y", &format!("{:.2}", s[1])), ("z", &format!("{:.2}", s[2]))]) /* scl=({x},{y},{z}) */);
                            }
                            let ease_lbl = easing_label(kf.easing);
                            tooltip_text = Some(tf("timeline.bone_name_time_s_ease", &[("bone_name", &track.bone_name), ("time", &format!("{:.3}", kf.time)), ("ease_lbl", &ease_lbl), ("join", &(channels.join(" | ")))]) /* {bone_name} @ {time}s ({ease_lbl})\n{join} */);
                        }
                    }
                }
            }

            // Playhead vertical line + triangular top handle
            let ph_x = time_to_x(state.scrub_time);
            let ph_col = egui::Color32::from_rgb(255, 85, 85);
            painter.line_segment(
                [egui::pos2(ph_x, rect.min.y), egui::pos2(ph_x, rect.max.y)],
                egui::Stroke::new(1.6, ph_col),
            );
            painter.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(ph_x - 5.0, rect.min.y + 1.0),
                    egui::pos2(ph_x + 5.0, rect.min.y + 1.0),
                    egui::pos2(ph_x, rect.min.y + 9.0),
                ],
                ph_col,
                egui::Stroke::NONE,
            ));

            if let Some(tip) = tooltip_text {
                resp.on_hover_text(tip);
            }
        });

    out
}

fn notify_kind_label(kind: AnimNotifyKind) -> &'static str {
    match kind {
        AnimNotifyKind::GameplayEvent => t("timeline.gameplayevent") /* GameplayEvent */,
        AnimNotifyKind::GameplayCue => t("timeline.gameplaycue") /* GameplayCue */,
        AnimNotifyKind::LuauCallback => t("timeline.luaucallback") /* LuauCallback */,
    }
}

fn easing_label(easing: engine_curve::Easing) -> &'static str {
    match easing {
        engine_curve::Easing::Step => t("timeline.step") /* Step */,
        engine_curve::Easing::Linear => t("timeline.linear") /* Linear */,
        engine_curve::Easing::EaseIn => t("timeline.easein") /* EaseIn */,
        engine_curve::Easing::EaseOut => t("timeline.easeout") /* EaseOut */,
        engine_curve::Easing::EaseInOut => t("timeline.easeinout") /* EaseInOut */,
        engine_curve::Easing::CubicBezier { .. } => {
            t("timeline.cubicbezier") /* CubicBezier */
        }
    }
}

fn draw_diamond(painter: &egui::Painter, center: egui::Pos2, r: f32, fill: egui::Color32) {
    let pts = vec![
        egui::pos2(center.x, center.y - r),
        egui::pos2(center.x + r, center.y),
        egui::pos2(center.x, center.y + r),
        egui::pos2(center.x - r, center.y),
    ];
    painter.add(egui::Shape::convex_polygon(
        pts,
        fill,
        egui::Stroke::new(0.8, egui::Color32::from_rgb(15, 18, 25)),
    ));
}
