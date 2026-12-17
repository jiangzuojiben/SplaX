//! Studio `🎬 Sequencer` Multi-Track Dope Sheet Dock Panel.
//! Displays CameraCut bars, Transform / SkeletalAnim / Lighting / Audio / VFX / EventMarker / SubSequence
//! tracks, interactive timeline scrubber with non-destructive Edit preview & Reset Preview.

use crate::i18n::{t, tf};
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use engine_cinematics::{SequenceTrack, SequencerComp};
use engine_ecs::components::{EntityId, Name};
use engine_runtime::host::EngineHost;

#[derive(Default)]
pub struct SequencerUiState {
    pub selected_sequencer: Option<EntityId>,
    pub scrub_time: f32,
    pub pending_scrub: Option<(EntityId, f32)>,
    pub pending_reset_preview: bool,
    pub zoom_px_per_sec: f32,
}

pub fn draw_sequencer_panel(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut SequencerUiState,
) {
    if state.zoom_px_per_sec <= 10.0 {
        state.zoom_px_per_sec = 140.0;
    }

    // Collect all SequencerComp entities in the active world
    let world = host.active_world();
    let seq_entities: Vec<(EntityId, String)> = world
        .entity_ids()
        .iter()
        .copied()
        .filter_map(|id| {
            let e = world.hecs_entity(id)?;
            world.ecs.get::<&SequencerComp>(e).ok()?;
            let nm = world
                .ecs
                .get::<&Name>(e)
                .ok()
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Sequencer_{}", id.0));
            Some((id, nm))
        })
        .collect();

    if seq_entities.is_empty() {
        ui.vertical_centered(|ui| {
            ui.add_space(12.0);
            ui.weak(t("sequencer.no_sequencercomp_scene_add_sequencer") /* No SequencerComp in scene. Add a 'Sequencer' component to any entity to author multi-track cutscenes. */);
        });
        return;
    }

    let sel_id = match state.selected_sequencer {
        Some(id) if seq_entities.iter().any(|(eid, _)| *eid == id) => id,
        _ => {
            state.selected_sequencer = Some(seq_entities[0].0);
            seq_entities[0].0
        }
    };

    // Snapshot SequencerComp & resolved asset
    let (sc_playing, sc_time, asset_opt) = {
        let w = host.active_world();
        if let Some(e) = w.hecs_entity(sel_id) {
            if let Ok(sc) = w.ecs.get::<&SequencerComp>(e) {
                let asset = host.resolve_sequencer_asset(&sc);
                (sc.runtime.playing, sc.runtime.time, asset)
            } else {
                (false, 0.0, None)
            }
        } else {
            (false, 0.0, None)
        }
    };

    if host.mode.is_playing() {
        state.scrub_time = sc_time;
    }

    let Some(asset) = asset_opt else {
        ui.colored_label(
            Color32::LIGHT_RED,
            t("sequencer.selected_sequencercomp_has_no_sequenceasset") /* Selected SequencerComp has no SequenceAsset. */,
        );
        return;
    };
    let duration = asset.duration.max(0.1);

    // ── Transport & Selector Bar ──
    ui.horizontal_wrapped(|ui| {
        ui.strong("🎬");
        let cur_label = seq_entities
            .iter()
            .find(|(id, _)| *id == sel_id)
            .map(|(_, n)| n.as_str())
            .unwrap_or_else(|| t("sequencer.sequencer") /* Sequencer */);
        egui::ComboBox::from_id_salt("seq_panel_entity")
            .selected_text(cur_label)
            .width(135.0)
            .show_ui(ui, |ui| {
                for (id, nm) in &seq_entities {
                    if ui.selectable_label(*id == sel_id, nm).clicked() {
                        state.selected_sequencer = Some(*id);
                    }
                }
            });

        if host.mode.is_playing() {
            if ui
                .button(if sc_playing {
                    t("sequencer.pause") /* ⏸ Pause */
                } else {
                    t("sequencer.play") /* ▶ Play */
                })
                .clicked()
            {
                if let Some(ref mut pw) = host.play_world {
                    if let Some(e) = pw.hecs_entity(sel_id) {
                        if let Ok(mut sc) = pw.ecs.get::<&mut SequencerComp>(e) {
                            sc.runtime.playing = !sc_playing;
                            if sc.runtime.playing && sc.runtime.direction == 0.0 {
                                sc.runtime.direction = 1.0;
                            }
                        }
                    }
                }
            }
            if ui.button(t("sequencer.stop") /* ⏹ Stop */).clicked() {
                if let Some(ref mut pw) = host.play_world {
                    if let Some(e) = pw.hecs_entity(sel_id) {
                        if let Ok(mut sc) = pw.ecs.get::<&mut SequencerComp>(e) {
                            sc.reset_runtime();
                        }
                    }
                }
                host.camera_brain.clear_forced_vcam();
            }
        } else {
            if ui.button(t("sequencer.reset_preview") /* ↺ Reset Preview */).clicked() {
                state.scrub_time = 0.0;
                state.pending_reset_preview = true;
            }
        }

        ui.separator();
        ui.label(format!("t = {:.2}s / {:.2}s ({:.0} fps)", state.scrub_time, duration, asset.fps));
        if ui
            .add(
                egui::Slider::new(&mut state.scrub_time, 0.0..=duration)
                    .show_value(false)
                    .fixed_decimals(2),
            )
            .changed()
        {
            state.pending_scrub = Some((sel_id, state.scrub_time));
        }

        if let Some(active_cam) = host.camera_brain.active_vcam {
            ui.separator();
            ui.colored_label(
                Color32::from_rgb(120, 220, 255),
                tf("sequencer.vcam_active_cam", &[("active_cam", &active_cam)]) /* 🎥 VCam #{active_cam} */,
            );
        }
    });

    ui.separator();

    // ── Multi-Track Dope Sheet ──
    let label_w = 148.0f32;
    let row_h = 22.0f32;
    egui::ScrollArea::vertical().show(ui, |ui| {
        let avail_w = (ui.available_width() - label_w - 8.0).max(160.0);
        let to_x = |t: f32, rect: Rect| -> f32 {
            rect.min.x + ((t / duration).clamp(0.0, 1.0)) * rect.width()
        };

        for (ti, track) in asset.tracks.iter().enumerate() {
            ui.horizontal(|ui| {
                let kind_col = match track {
                    SequenceTrack::CameraCut { .. } => Color32::from_rgb(95, 200, 255),
                    SequenceTrack::Transform { .. } => Color32::from_rgb(120, 235, 140),
                    SequenceTrack::SkeletalAnim { .. } => Color32::from_rgb(245, 205, 95),
                    SequenceTrack::LightingAndStyle { .. } => Color32::from_rgb(255, 165, 90),
                    SequenceTrack::AudioRtpc { .. } | SequenceTrack::AudioEvent { .. } => {
                        Color32::from_rgb(195, 130, 255)
                    }
                    SequenceTrack::VfxAndVolume { .. } => Color32::from_rgb(255, 110, 110),
                    SequenceTrack::EventMarker { .. } => Color32::from_rgb(245, 245, 120),
                    SequenceTrack::SubSequence { .. } => Color32::from_rgb(90, 235, 215),
                };
                ui.allocate_ui_with_layout(
                    Vec2::new(label_w, row_h),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.colored_label(kind_col, format!("[{}]", sequence_track_kind_label(track)));
                        ui.small(track.name());
                    },
                );

                let (rect, resp) = ui.allocate_exact_size(
                    Vec2::new(avail_w, row_h),
                    Sense::click_and_drag(),
                );
                let painter = ui.painter_at(rect);
                let bg = if ti % 2 == 0 {
                    Color32::from_rgb(22, 25, 34)
                } else {
                    Color32::from_rgb(28, 32, 42)
                };
                painter.rect_filled(rect, 2.0, bg);

                if (resp.clicked() || resp.dragged()) && resp.interact_pointer_pos().is_some() {
                    let px = resp.interact_pointer_pos().unwrap().x;
                    let nt = (((px - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0)) * duration;
                    state.scrub_time = nt;
                    state.pending_scrub = Some((sel_id, nt));
                }

                // Draw track bars / diamonds
                match track {
                    SequenceTrack::CameraCut { segments, .. } => {
                        for seg in segments {
                            let x0 = to_x(seg.start, rect);
                            let x1 = to_x(seg.end, rect).max(x0 + 4.0);
                            let bar = Rect::from_min_max(
                                Pos2::new(x0, rect.min.y + 3.0),
                                Pos2::new(x1, rect.max.y - 3.0),
                            );
                            painter.rect_filled(bar, 3.0, Color32::from_rgba_unmultiplied(60, 155, 235, 175));
                            painter.rect_stroke(bar, 3.0, Stroke::new(1.0, kind_col), egui::StrokeKind::Inside);
                        }
                    }
                    SequenceTrack::SkeletalAnim { segments, .. } => {
                        for seg in segments {
                            let x0 = to_x(seg.start, rect);
                            let x1 = to_x(seg.end, rect).max(x0 + 4.0);
                            let bar = Rect::from_min_max(
                                Pos2::new(x0, rect.min.y + 3.0),
                                Pos2::new(x1, rect.max.y - 3.0),
                            );
                            painter.rect_filled(bar, 3.0, Color32::from_rgba_unmultiplied(210, 165, 65, 175));
                        }
                    }
                    SequenceTrack::SubSequence { segments, .. } => {
                        for seg in segments {
                            let x0 = to_x(seg.start, rect);
                            let x1 = to_x(seg.end, rect).max(x0 + 4.0);
                            let bar = Rect::from_min_max(
                                Pos2::new(x0, rect.min.y + 2.0),
                                Pos2::new(x1, rect.max.y - 2.0),
                            );
                            painter.rect_filled(bar, 3.0, Color32::from_rgba_unmultiplied(50, 185, 170, 165));
                            painter.rect_stroke(bar, 3.0, Stroke::new(1.0, kind_col), egui::StrokeKind::Inside);
                        }
                    }
                    SequenceTrack::Transform { keys, .. } => {
                        for k in keys {
                            let cx = to_x(k.time, rect);
                            let cy = rect.center().y;
                            painter.circle_filled(Pos2::new(cx, cy), 4.0, kind_col);
                        }
                    }
                    SequenceTrack::LightingAndStyle { keys, .. } => {
                        for k in keys {
                            let cx = to_x(k.time, rect);
                            let cy = rect.center().y;
                            painter.circle_filled(Pos2::new(cx, cy), 4.0, kind_col);
                        }
                    }
                    SequenceTrack::AudioRtpc { curve, .. } => {
                        for k in &curve.keys {
                            let cx = to_x(k.time, rect);
                            let cy = rect.center().y;
                            painter.circle_filled(Pos2::new(cx, cy), 3.5, kind_col);
                        }
                    }
                    SequenceTrack::VfxAndVolume { events, .. } => {
                        for ev in events {
                            let cx = to_x(ev.time, rect);
                            painter.line_segment(
                                [Pos2::new(cx, rect.min.y + 3.0), Pos2::new(cx, rect.max.y - 3.0)],
                                Stroke::new(2.0, kind_col),
                            );
                        }
                    }
                    SequenceTrack::AudioEvent { events, .. } => {
                        for ev in events {
                            let cx = to_x(ev.time, rect);
                            painter.line_segment(
                                [Pos2::new(cx, rect.min.y + 3.0), Pos2::new(cx, rect.max.y - 3.0)],
                                Stroke::new(2.0, kind_col),
                            );
                        }
                    }
                    SequenceTrack::EventMarker { markers, .. } => {
                        for mk in markers {
                            let cx = to_x(mk.time, rect);
                            painter.circle_filled(Pos2::new(cx, rect.center().y), 3.5, kind_col);
                        }
                    }
                }

                // Playhead needle
                let ph_x = to_x(state.scrub_time, rect);
                painter.line_segment(
                    [Pos2::new(ph_x, rect.min.y), Pos2::new(ph_x, rect.max.y)],
                    Stroke::new(1.5, Color32::from_rgb(255, 85, 95)),
                );
            });
        }
    });
}

fn sequence_track_kind_label(track: &SequenceTrack) -> &'static str {
    match track {
        SequenceTrack::CameraCut { .. } => t("sequencer.camera_cut") /* camera_cut */,
        SequenceTrack::Transform { .. } => t("sequencer.transform") /* transform */,
        SequenceTrack::SkeletalAnim { .. } => t("sequencer.skeletal_anim") /* skeletal_anim */,
        SequenceTrack::LightingAndStyle { .. } => t("sequencer.lighting_style") /* lighting_style */,
        SequenceTrack::AudioRtpc { .. } => t("sequencer.audio_rtpc") /* audio_rtpc */,
        SequenceTrack::VfxAndVolume { .. } => t("sequencer.vfx_volume") /* vfx_volume */,
        SequenceTrack::AudioEvent { .. } => t("sequencer.audio_event") /* audio_event */,
        SequenceTrack::EventMarker { .. } => t("sequencer.event_marker") /* event_marker */,
        SequenceTrack::SubSequence { .. } => t("sequencer.sub_sequence") /* sub_sequence */,
    }
}
