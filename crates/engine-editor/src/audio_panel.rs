use engine_audio::{
    ActiveBackendKind, AudioBackendKind, AudioBusTelemetry, AudioTelemetrySnapshot,
    CODECLAW_WWISE_ABI_VERSION, SILENCE_DB, WwiseDynamicBridge, WwiseManifest,
};
use engine_command::command::EngineCommand;
use engine_ecs::components::{AudioBankComp, EntityId};
use engine_ecs::world::EntityPatch;
use engine_runtime::host::EngineHost;

/// Persistent UI state for the Studio `🔊 Audio` dock tab (Godot-style Mixer + Wwise Live Monitor).
#[derive(Clone, Debug)]
pub struct AudioMixerUiState {
    pub test_event_name: String,
    pub rtpc_name: String,
    pub rtpc_value: f32,
    pub state_group: String,
    pub state_value: String,
    pub bank_name_draft: String,
    pub manifest_status: Option<String>,
    pub selected_bus: String,
}

impl Default for AudioMixerUiState {
    fn default() -> Self {
        Self {
            test_event_name: "Play_Bell_Toll".to_string(),
            rtpc_name: "FireIntensity".to_string(),
            rtpc_value: 0.75,
            state_group: "MusicState".to_string(),
            state_value: "Explore".to_string(),
            bank_name_draft: "Ambience.bnk".to_string(),
            manifest_status: None,
            selected_bus: "Master".to_string(),
        }
    }
}

/// Draw the Godot 4.x-style Multi-Bus Audio Mixer + Audiokinetic Wwise Live Monitor panel.
pub fn draw_audio_mixer_panel(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut AudioMixerUiState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    let snap: AudioTelemetrySnapshot = host.audio.inspect_snapshot();
    let is_playing = host.mode.is_playing();

    // ── Header Bar: Backend Badge, Driver Info, Backend Switcher & Stop All ──
    ui.horizontal_wrapped(|ui| {
        let (badge_col, badge_txt) = match snap.active_backend {
            ActiveBackendKind::WwiseNativeSdk => (
                egui::Color32::from_rgb(72, 232, 145),
                "● Wwise Native SDK",
            ),
            ActiveBackendKind::NativeWwiseEmulation => (
                egui::Color32::from_rgb(95, 195, 255),
                "● Native + Wwise Emulation",
            ),
            ActiveBackendKind::Native => (
                egui::Color32::from_rgb(120, 215, 255),
                "● Native AudioServer",
            ),
            ActiveBackendKind::Null => (egui::Color32::from_rgb(150, 155, 168), "○ Null (Silent)"),
        };
        ui.colored_label(badge_col, egui::RichText::new(badge_txt).strong());
        ui.separator();

        let mut pref = snap.backend_preference;
        let mut pref_changed = false;
        egui::ComboBox::from_id_salt("audio_panel_backend_combo")
            .width(96.0)
            .selected_text(backend_pref_label(pref))
            .show_ui(ui, |ui| {
                for b in [
                    AudioBackendKind::Auto,
                    AudioBackendKind::Native,
                    AudioBackendKind::Wwise,
                    AudioBackendKind::Null,
                ] {
                    pref_changed |= ui
                        .selectable_value(&mut pref, b, backend_pref_label(b))
                        .changed();
                }
            });
        if pref_changed {
            commands_out.push((EngineCommand::AudioSwitchBackend { backend: pref }, None));
        }

        if ui
            .button("⏹ Stop All")
            .on_hover_text("Stop all active native & Wwise audio voices")
            .clicked()
        {
            commands_out.push((EngineCommand::AudioStopAll, None));
        }

        ui.separator();
        ui.small(format!(
            "Driver: {} @ {} Hz | Voices: {} | GameObjs: {} | Rooms: {}",
            snap.driver_name,
            snap.mix_rate,
            snap.active_voice_count,
            snap.registered_game_objects,
            snap.active_rooms
        ));
    });
    ui.separator();

    // ── Two-Column Layout: Left = Godot Multi-Bus Mixer, Right = Wwise Live Monitor ──
    ui.columns(2, |cols| {
        // LEFT COLUMN: Godot-Style Vertical Channel Strip Mixer
        cols[0].vertical(|ui| {
            ui.strong("🎚 Audio Bus Mixer (Godot-Style DAG)");
            ui.add_space(4.0);
            egui::ScrollArea::horizontal()
                .id_salt("audio_mixer_bus_strips")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for bus in &snap.buses {
                            draw_bus_strip(ui, bus, &mut state.selected_bus, commands_out);
                        }
                    });
                });

            ui.add_space(4.0);
            // Selected bus DSP chain summary
            if let Some(bus_name) = snap
                .buses
                .iter()
                .find(|b| b.name.eq_ignore_ascii_case(&state.selected_bus))
                .map(|b| b.name.clone())
            {
                let fx_labels: Vec<(String, bool)> = host
                    .audio
                    .core
                    .lock()
                    .ok()
                    .and_then(|g| {
                        g.layout
                            .buses
                            .iter()
                            .find(|b| b.name.eq_ignore_ascii_case(&bus_name))
                            .map(|b| {
                                b.effects
                                    .iter()
                                    .map(|e| (e.label().to_string(), e.is_enabled()))
                                    .collect()
                            })
                    })
                    .unwrap_or_default();
                ui.horizontal_wrapped(|ui| {
                    ui.small(format!("DSP Chain [{bus_name}]:"));
                    if fx_labels.is_empty() {
                        ui.weak("(No effects — add on AudioBankComp Inspector)");
                    } else {
                        for (lbl, en) in fx_labels {
                            let col = if en {
                                egui::Color32::from_rgb(130, 225, 175)
                            } else {
                                egui::Color32::from_rgb(135, 140, 150)
                            };
                            ui.colored_label(
                                col,
                                format!("[{}{}]", if en { "✓ " } else { "× " }, lbl),
                            );
                        }
                    }
                });
            }
        });

        // RIGHT COLUMN: Audiokinetic Wwise Live Monitor & Event Console
        cols[1].vertical(|ui| {
            ui.horizontal(|ui| {
                ui.strong("🎛 Wwise Live Monitor");
                ui.weak(format!("(ABI v{CODECLAW_WWISE_ABI_VERSION})"));
                if ui
                    .small_button("📂 SoundBanksInfo.json...")
                    .on_hover_text("Load Audiokinetic Wwise SoundBanksInfo.json or Wwise_IDs.h")
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Wwise Manifest", &["json", "h", "hpp"])
                        .pick_file()
                    {
                        match WwiseManifest::load_from_path(&p) {
                            Ok(manifest) => {
                                let ev_count = manifest.events.len();
                                let bk_count = manifest.banks.len();
                                host.audio.manifest = manifest;
                                state.manifest_status = Some(format!(
                                    "Loaded {} ({bk_count} banks, {ev_count} events)",
                                    p.file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("manifest")
                                ));
                                // Persist manifest path onto scene AudioBankComp when in Edit mode
                                if !is_playing {
                                    if let Some(bid) = find_first_audio_bank(host) {
                                        if let Some(e) = host.state.world.hecs_entity(bid) {
                                            if let Ok(mut bank) = host
                                                .state
                                                .world
                                                .ecs
                                                .get::<&AudioBankComp>(e)
                                                .map(|b| (*b).clone())
                                            {
                                                bank.manifest_path =
                                                    Some(p.display().to_string());
                                                commands_out.push((
                                                    EngineCommand::PatchEntity {
                                                        id: bid,
                                                        patch: EntityPatch {
                                                            audio_bank: Some(Some(bank)),
                                                            ..Default::default()
                                                        },
                                                    },
                                                    None,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                state.manifest_status = Some(format!("Manifest error: {e}"));
                            }
                        }
                    }
                }
            });

            if let Some(ref bridge_path) = snap.wwise_bridge_path {
                ui.small(format!(
                    "Bridge: {bridge_path} | Profiler: {}",
                    if snap.wwise_profiler_active {
                        "ON"
                    } else {
                        "OFF"
                    }
                ));
            } else {
                ui.small(format!(
                    "Bridge '{}' not loaded — zero-SDK Wwise emulation active",
                    WwiseDynamicBridge::default_library_filename()
                ));
            }
            if let Some(ref msg) = state.manifest_status {
                ui.small(msg);
            }

            // Quick Post Event bar
            ui.horizontal(|ui| {
                ui.label("Event:");
                let mut known_events: Vec<String> = host
                    .audio
                    .event_map
                    .values()
                    .map(|m| m.event_name.clone())
                    .collect();
                for ev in &host.audio.manifest.events {
                    if !known_events.iter().any(|x| x.eq_ignore_ascii_case(&ev.name)) {
                        known_events.push(ev.name.clone());
                    }
                }
                known_events.sort();
                egui::ComboBox::from_id_salt("audio_panel_event_combo")
                    .width(145.0)
                    .selected_text(&state.test_event_name)
                    .show_ui(ui, |ui| {
                        for ev in &known_events {
                            ui.selectable_value(&mut state.test_event_name, ev.clone(), ev);
                        }
                    });
                ui.add(
                    egui::TextEdit::singleline(&mut state.test_event_name)
                        .desired_width(110.0)
                        .hint_text("Play_..."),
                );
                if ui.button("▶ Post").clicked() && !state.test_event_name.trim().is_empty() {
                    commands_out.push((
                        EngineCommand::AudioPostEvent {
                            event: state.test_event_name.trim().to_string(),
                            entity: None,
                            pos: None,
                        },
                        None,
                    ));
                }
            });

            // Quick RTPC & State bars
            if !state.rtpc_value.is_finite() {
                state.rtpc_value = 0.0;
            }
            ui.horizontal(|ui| {
                ui.label("RTPC:");
                ui.add(egui::TextEdit::singleline(&mut state.rtpc_name).desired_width(88.0));
                ui.add(
                    egui::DragValue::new(&mut state.rtpc_value)
                        .speed(0.05)
                        .range(-100.0..=100.0),
                );
                if ui.small_button("Set").clicked()
                    && !state.rtpc_name.trim().is_empty()
                    && state.rtpc_value.is_finite()
                {
                    commands_out.push((
                        EngineCommand::AudioSetRtpc {
                            name: state.rtpc_name.trim().to_string(),
                            value: state.rtpc_value,
                            entity: None,
                        },
                        None,
                    ));
                }
                ui.separator();
                ui.label("State:");
                ui.add(egui::TextEdit::singleline(&mut state.state_group).desired_width(70.0));
                ui.add(egui::TextEdit::singleline(&mut state.state_value).desired_width(64.0));
                if ui.small_button("Set").clicked()
                    && !state.state_group.trim().is_empty()
                    && !state.state_value.trim().is_empty()
                {
                    commands_out.push((
                        EngineCommand::AudioSetState {
                            group: state.state_group.trim().to_string(),
                            state: state.state_value.trim().to_string(),
                        },
                        None,
                    ));
                }
            });

            // Banks & Live States/RTPCs summary
            ui.horizontal_wrapped(|ui| {
                ui.small(format!(
                    "Banks ({}): {}",
                    snap.loaded_banks.len(),
                    if snap.loaded_banks.is_empty() {
                        "none".to_string()
                    } else {
                        snap.loaded_banks.join(", ")
                    }
                ));
                ui.add(egui::TextEdit::singleline(&mut state.bank_name_draft).desired_width(84.0));
                if ui.small_button("+ Load").clicked() && !state.bank_name_draft.trim().is_empty() {
                    commands_out.push((
                        EngineCommand::AudioLoadBank {
                            bank: state.bank_name_draft.trim().to_string(),
                        },
                        None,
                    ));
                }
            });

            // Scrollable Active Voices + Live Event Telemetry Log
            egui::ScrollArea::vertical()
                .id_salt("audio_wwise_monitor_scroll")
                .max_height(130.0)
                .show(ui, |ui| {
                    if !snap.voices.is_empty() {
                        ui.small(egui::RichText::new("Active Voices:").strong());
                        for v in &snap.voices {
                            ui.small(format!(
                                "  #{} [{}] {} | 3D={} loop={} obs={:.2} occ={:.2} gain={:.2}",
                                v.playing_id,
                                v.bus,
                                v.label,
                                if v.is_3d { "Y" } else { "N" },
                                if v.looping { "Y" } else { "N" },
                                v.obstruction,
                                v.occlusion,
                                v.gain_linear,
                            ));
                        }
                    }
                    if !snap.global_states.is_empty() || !snap.global_rtpcs.is_empty() {
                        let states_txt: Vec<String> = snap
                            .global_states
                            .iter()
                            .map(|(k, v)| format!("{k}={v}"))
                            .collect();
                        let rtpcs_txt: Vec<String> = snap
                            .global_rtpcs
                            .iter()
                            .map(|(k, v)| format!("{k}:{v:.2}"))
                            .collect();
                        ui.small(format!(
                            "States: [{}] | RTPCs: [{}]",
                            states_txt.join(", "),
                            rtpcs_txt.join(", ")
                        ));
                    }
                    ui.small(egui::RichText::new("Recent Events:").strong());
                    for ev in snap.recent_events.iter().rev().take(24) {
                        let col = match ev.kind.as_str() {
                            "wwise_event" => egui::Color32::from_rgb(90, 240, 155),
                            "wwise_emulated" | "play" => egui::Color32::from_rgb(125, 205, 255),
                            "rtpc" | "switch" | "state" => egui::Color32::from_rgb(250, 210, 105),
                            "bus" => egui::Color32::from_rgb(195, 165, 255),
                            _ => egui::Color32::from_rgb(175, 180, 195),
                        };
                        let ent_tag = ev
                            .entity_id
                            .map(|id| format!(" #{id}"))
                            .unwrap_or_default();
                        ui.colored_label(
                            col,
                            format!("#{} [{}]{} {} — {}", ev.seq, ev.kind, ent_tag, ev.name, ev.detail),
                        );
                    }
                });
        });
    });
}

fn draw_bus_strip(
    ui: &mut egui::Ui,
    bus: &AudioBusTelemetry,
    selected_bus: &mut String,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    let is_selected = selected_bus.eq_ignore_ascii_case(&bus.name);
    let frame = egui::Frame::group(ui.style()).stroke(if is_selected {
        egui::Stroke::new(1.5, egui::Color32::from_rgb(95, 195, 255))
    } else {
        ui.style().visuals.widgets.noninteractive.bg_stroke
    });
    frame.show(ui, |ui| {
        ui.set_width(74.0);
        ui.vertical_centered(|ui| {
            if ui
                .selectable_label(is_selected, egui::RichText::new(&bus.name).strong())
                .clicked()
            {
                *selected_bus = bus.name.clone();
            }
            ui.small(bus.send.as_deref().unwrap_or("OUT"));

            // Vertical Fader + Stereo L/R VU Peak Meter side-by-side
            let safe_vol = if bus.volume_db.is_finite() {
                bus.volume_db.clamp(SILENCE_DB, 12.0)
            } else {
                0.0
            };
            ui.horizontal(|ui| {
                let mut vol = safe_vol;
                let slider = egui::Slider::new(&mut vol, SILENCE_DB..=12.0)
                    .vertical()
                    .show_value(false);
                if ui.add_sized([20.0, 86.0], slider).changed() && vol.is_finite() {
                    commands_out.push((
                        EngineCommand::AudioBusSet {
                            bus: bus.name.clone(),
                            volume_db: Some(vol.clamp(SILENCE_DB, 12.0)),
                            mute: None,
                            solo: None,
                            bypass_fx: None,
                        },
                        Some(format!("audio_bus_vol:{}", bus.name)),
                    ));
                }
                draw_stereo_vu_meter(ui, bus.peak_db_l, bus.peak_db_r, egui::vec2(22.0, 86.0));
            });

            ui.small(format!("{:+.1} dB", safe_vol));

            // Mute / Solo / Bypass FX toggles
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                if toggle_pill(ui, "M", bus.mute, egui::Color32::from_rgb(235, 85, 85)) {
                    commands_out.push((
                        EngineCommand::AudioBusSet {
                            bus: bus.name.clone(),
                            volume_db: None,
                            mute: Some(!bus.mute),
                            solo: None,
                            bypass_fx: None,
                        },
                        None,
                    ));
                }
                if toggle_pill(ui, "S", bus.solo, egui::Color32::from_rgb(245, 200, 65)) {
                    commands_out.push((
                        EngineCommand::AudioBusSet {
                            bus: bus.name.clone(),
                            volume_db: None,
                            mute: None,
                            solo: Some(!bus.solo),
                            bypass_fx: None,
                        },
                        None,
                    ));
                }
                if toggle_pill(
                    ui,
                    "FX",
                    bus.bypass_fx,
                    egui::Color32::from_rgb(160, 120, 245),
                ) {
                    commands_out.push((
                        EngineCommand::AudioBusSet {
                            bus: bus.name.clone(),
                            volume_db: None,
                            mute: None,
                            solo: None,
                            bypass_fx: Some(!bus.bypass_fx),
                        },
                        None,
                    ));
                }
            });
            ui.small(format!("{} fx", bus.effect_count));
        });
    });
}

fn toggle_pill(ui: &mut egui::Ui, label: &str, active: bool, active_col: egui::Color32) -> bool {
    let mut btn = egui::Button::new(egui::RichText::new(label).small());
    if active {
        btn = btn.fill(active_col);
    }
    ui.add(btn).clicked()
}

fn draw_stereo_vu_meter(ui: &mut egui::Ui, db_l: f32, db_r: f32, size: egui::Vec2) {
    let (rect, _resp) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, egui::Color32::from_rgb(18, 22, 30));

    let norm = |db: f32| -> f32 {
        if !db.is_finite() || db <= SILENCE_DB {
            0.0
        } else {
            ((db + 60.0) / 66.0).clamp(0.0, 1.0)
        }
    };
    let bar_w = (rect.width() - 5.0) * 0.5;
    for (idx, level) in [norm(db_l), norm(db_r)].into_iter().enumerate() {
        let x0 = rect.min.x + 1.5 + (idx as f32) * (bar_w + 2.0);
        let fill_h = (rect.height() - 2.0) * level;
        if fill_h > 0.5 {
            let col = if level > 0.90 {
                egui::Color32::from_rgb(245, 72, 72)
            } else if level > 0.72 {
                egui::Color32::from_rgb(250, 198, 64)
            } else {
                egui::Color32::from_rgb(72, 228, 138)
            };
            let bar_rect = egui::Rect::from_min_max(
                egui::pos2(x0, rect.max.y - 1.0 - fill_h),
                egui::pos2(x0 + bar_w, rect.max.y - 1.0),
            );
            painter.rect_filled(bar_rect, 1.0, col);
        }
    }
    painter.rect_stroke(
        rect,
        2.0,
        egui::Stroke::new(0.8, egui::Color32::from_rgb(55, 62, 78)),
        egui::StrokeKind::Inside,
    );
}

fn backend_pref_label(pref: AudioBackendKind) -> &'static str {
    match pref {
        AudioBackendKind::Auto => "Auto",
        AudioBackendKind::Native => "Native",
        AudioBackendKind::Wwise => "Wwise SDK",
        AudioBackendKind::Null => "Null",
    }
}

fn find_first_audio_bank(host: &EngineHost) -> Option<EntityId> {
    host.state.world.entity_ids().iter().copied().find(|&id| {
        host.state
            .world
            .hecs_entity(id)
            .map(|e| host.state.world.ecs.get::<&AudioBankComp>(e).is_ok())
            .unwrap_or(false)
    })
}
