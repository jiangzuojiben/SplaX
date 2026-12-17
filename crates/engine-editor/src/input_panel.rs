//! Studio Enhanced Input Asset Editor & Live Input Debugger (`🎮 Input` dock tab).

use crate::i18n::{t, tf};
use egui::{Color32, Pos2, RichText, Sense, Stroke, Vec2};
use engine_input::{
    DeadZoneKind, GamepadButton, InputActionDef, InputBindingSource, InputConfigAsset, InputKey,
    InputMapping, InputMappingContext, InputModifier, InputReplayTrack, InputTrigger,
    InputValueType, KeyCode, RebindListenState, TriggerEvent,
};
use engine_runtime::host::EngineHost;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InputPanelMode {
    #[default]
    LiveDebugger,
    AssetEditor,
}

#[derive(Clone, Debug)]
pub struct InputPanelUiState {
    pub mode: InputPanelMode,
    pub selected_player: u8,
    pub selected_context: String,
    pub new_action_name: String,
    pub new_action_type: InputValueType,
    pub new_context_name: String,
    pub new_context_priority: i32,
    pub add_ctx_combo: String,
    pub add_ctx_priority: i32,
    pub new_mapping_action: String,
    pub new_mapping_key: String,
    pub status_line: String,
    pub validation_errors: Vec<String>,
    pub sim_lx: f32,
    pub sim_ly: f32,
    pub sim_rt: f32,
}

impl Default for InputPanelUiState {
    fn default() -> Self {
        Self {
            mode: InputPanelMode::LiveDebugger,
            selected_player: 0,
            selected_context: "IMC_Gameplay".into(),
            new_action_name: "dash".into(),
            new_action_type: InputValueType::Digital,
            new_context_name: "IMC_Menu".into(),
            new_context_priority: 100,
            add_ctx_combo: "IMC_Gameplay".into(),
            add_ctx_priority: 0,
            new_mapping_action: "jump".into(),
            new_mapping_key: "Key:Space".into(),
            status_line: String::new(),
            validation_errors: Vec::new(),
            sim_lx: 0.0,
            sim_ly: 0.0,
            sim_rt: 0.0,
        }
    }
}

pub fn draw_input_panel(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut InputPanelUiState,
) {
    // ── Header Bar ──
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut state.mode,
            InputPanelMode::LiveDebugger,
            t("input.live_debugger") /* 📡 Live Debugger */,
        );
        ui.selectable_value(
            &mut state.mode,
            InputPanelMode::AssetEditor,
            t("input.asset_editor") /* ⚙ Asset Editor */,
        );
        ui.separator();

        ui.label(t("input.player") /* Player: */);
        egui::ComboBox::from_id_salt("input_panel_player")
            .width(54.0)
            .selected_text(format!("P{}", state.selected_player))
            .show_ui(ui, |ui| {
                for p in 0..4u8 {
                    ui.selectable_value(&mut state.selected_player, p, format!("P{p}"));
                }
            });

        let scheme = host.enhanced_input.player(state.selected_player).active_scheme.clone();
        let backend = host.enhanced_input.backend_name();
        ui.label(
            RichText::new(tf("input.scheme_scheme", &[("scheme", &scheme)]) /* Scheme: {scheme} */)
            .strong()
            .color(Color32::from_rgb(120, 220, 255)),
        );
        ui.label(
            RichText::new(tf("input.backend_backend", &[("backend", &backend)]) /* Backend: {backend} */)
            .weak()
            .small(),
        );

        ui.separator();
        // Quick Record / Stop / Replay controls
        if host.enhanced_input.replay.recording {
            if ui
                .button(
                    RichText::new(t("input.stop_rec") /* ⏹ Stop Rec */)
                        .color(Color32::from_rgb(255, 95, 95)),
                )
                .clicked()
            {
                let track = host.enhanced_input.stop_recording();
                let frames = track.frames.len();
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter(t("input.splax_replay") /* SplaX Replay */, &["splaxreplay", "json"])
                    .set_file_name("session.splaxreplay")
                    .save_file()
                {
                    match track.to_json_pretty().and_then(|j| {
                        std::fs::write(&path, j).map_err(|e| e.to_string())
                    }) {
                        Ok(()) => {
                            state.status_line = tf("input.saved_frames_frames_path", &[("frames", &frames), ("path", &path.display())]) /* Saved {frames} frames -> {path} */;
                        }
                        Err(e) => {
                            state.status_line = tf("input.save_replay_error_e", &[("e", &e)]) /* Save replay error: {e} */;
                        }
                    }
                } else {
                    state.status_line = tf("input.stopped_recording_frames_frames", &[("frames", &frames)]) /* Stopped recording ({frames} frames) */;
                }
            }
            let rec_n = host.enhanced_input.replay.recorded.frames.len();
            ui.label(
                RichText::new(tf("input.rec_rec_n", &[("rec_n", &rec_n)]) /* ● REC ({rec_n}) */)
                .color(Color32::from_rgb(255, 80, 80)),
            );
        } else if ui.small_button(t("input.record") /* ⏺ Record */).clicked() {
            let scene_name = host.state.world.meta.name.clone();
            host.enhanced_input.start_recording(scene_name);
            state.status_line = t("input.recording_input_frames") /* Recording input frames... */.into();
        }

        if host.enhanced_input.replay.is_playing() {
            if ui.small_button(t("input.stop_replay") /* ⏹ Stop Replay */).clicked() {
                host.enhanced_input.stop_replay();
                state.status_line = t("input.replay_stopped") /* Replay stopped */.into();
            }
            let play_cur = host.enhanced_input.replay.play_cursor;
            ui.label(
                RichText::new(tf("input.frame_play_cur", &[("play_cur", &play_cur)]) /* ▶ Frame {play_cur} */)
                .color(Color32::from_rgb(120, 240, 140)),
            );
        } else if ui.small_button(t("input.replay") /* ▶ Replay… */).clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter(t("input.splax_replay") /* SplaX Replay */, &["splaxreplay", "json"])
                .pick_file()
            {
                match std::fs::read_to_string(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|s| InputReplayTrack::from_json_or_ron(&s))
                {
                    Ok(track) => {
                        let n = track.frames.len();
                        host.enhanced_input.start_replay(track);
                        state.status_line = tf("input.playing_replay_n_frames", &[("n", &n)]) /* Playing replay ({n} frames) */;
                    }
                    Err(e) => {
                        state.status_line = tf("input.load_replay_error_e", &[("e", &e)]) /* Load replay error: {e} */;
                    }
                }
            }
        }
    });

    if !state.status_line.is_empty() {
        ui.label(RichText::new(&state.status_line).small().color(Color32::from_rgb(200, 225, 160)));
    }

    // Active Rebind Banner
    match host.enhanced_input.rebind_state.clone() {
        RebindListenState::Listening {
            context,
            action,
            timeout_sec,
            ..
        } => {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(tf("input.listening_new_key_button_context", &[("context", &context), ("action", &action), ("timeout_sec", &format!("{:.1}", timeout_sec))]) /* ⌨ Listening for new key/button for '{context}::{action}' ({timeout_sec}s, ESC to cancel)... */)
                    .strong()
                    .color(Color32::from_rgb(255, 220, 90)),
                );
                if ui.small_button(t("common.cancel") /* Cancel */).clicked() {
                    host.enhanced_input.cancel_rebind();
                }
            });
        }
        RebindListenState::Completed {
            action,
            new_key,
            conflicts,
            ..
        } => {
            let msg = if conflicts.is_empty() {
                tf("input.rebound_action_new_key", &[("action", &action), ("new_key", &new_key)]) /* Rebound '{action}' -> [{new_key}] */
            } else {
                let n_conf = conflicts.len();
                tf("input.rebound_action_new_key_n", &[("action", &action), ("new_key", &new_key), ("n_conf", &n_conf)]) /* Rebound '{action}' -> [{new_key}] ({n_conf} conflict(s)) */
            };
            ui.label(RichText::new(msg).small().color(Color32::from_rgb(130, 235, 140)));
        }
        _ => {}
    }

    ui.separator();

    match state.mode {
        InputPanelMode::LiveDebugger => draw_live_debugger_tab(ui, host, state),
        InputPanelMode::AssetEditor => draw_asset_editor_tab(ui, host, state),
    }
}

fn draw_live_debugger_tab(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut InputPanelUiState,
) {
    let p_idx = state.selected_player;
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.columns(2, |cols| {
            // Left Column: Active IMC Priority Stack + Virtual Gamepad Test Pad
            cols[0].heading(t("input.active_imc_stack_high_low") /* Active IMC Stack (High -> Low) */);
            let active_ctxs = host.enhanced_input.player(p_idx).active_contexts.clone();
            let mut to_remove: Option<String> = None;
            for c in &active_ctxs {
                cols[0].horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("[P{:>3}]", c.priority))
                            .monospace()
                            .color(Color32::from_rgb(170, 200, 255)),
                    );
                    ui.label(RichText::new(&c.name).strong());
                    if ui.small_button("×").clicked() {
                        to_remove = Some(c.name.clone());
                    }
                });
            }
            if let Some(rm) = to_remove {
                host.enhanced_input.player_mut(p_idx).remove_context(&rm);
            }
            let ctx_names: Vec<String> = host.enhanced_input.asset.contexts.keys().cloned().collect();
            if !ctx_names.is_empty() && !ctx_names.contains(&state.add_ctx_combo) {
                state.add_ctx_combo = ctx_names[0].clone();
            }
            cols[0].horizontal(|ui| {
                egui::ComboBox::from_id_salt("add_imc_combo")
                    .width(120.0)
                    .selected_text(&state.add_ctx_combo)
                    .show_ui(ui, |ui| {
                        for n in &ctx_names {
                            ui.selectable_value(&mut state.add_ctx_combo, n.clone(), n);
                        }
                    });
                ui.add(egui::DragValue::new(&mut state.add_ctx_priority).prefix("P:"));
                if ui.small_button(t("input.push") /* + Push */).clicked()
                    && !state.add_ctx_combo.is_empty()
                {
                    host.enhanced_input
                        .player_mut(p_idx)
                        .add_context(state.add_ctx_combo.clone(), state.add_ctx_priority);
                }
            });

            cols[0].add_space(6.0);
            cols[0].heading(t("input.virtual_gamepad_simulator") /* Virtual Gamepad Simulator */);
            let slot = host.enhanced_input.player(p_idx).paired_gamepad;
            let mut stick_changed = false;
            cols[0].horizontal(|ui| {
                ui.label(t("input.ls_x_y") /* LS X/Y: */);
                stick_changed |= ui.add(egui::Slider::new(&mut state.sim_lx, -1.0..=1.0)).changed();
                stick_changed |= ui.add(egui::Slider::new(&mut state.sim_ly, -1.0..=1.0)).changed();
            });
            if stick_changed {
                host.enhanced_input
                    .set_virtual_gamepad_stick(slot, false, state.sim_lx, state.sim_ly);
            }
            cols[0].horizontal(|ui| {
                ui.label(t("input.rt") /* RT: */);
                if ui.add(egui::Slider::new(&mut state.sim_rt, 0.0..=1.0)).changed() {
                    host.enhanced_input
                        .set_virtual_gamepad_trigger(slot, true, state.sim_rt);
                }
                let a_resp = ui.button(t("input.hold_a_jump") /* Hold A (Jump) */);
                host.enhanced_input.set_virtual_gamepad_button(
                    slot,
                    GamepadButton::South,
                    a_resp.is_pointer_button_down_on(),
                );
                if ui.small_button(t("input.zero") /* Zero */).clicked() {
                    state.sim_lx = 0.0;
                    state.sim_ly = 0.0;
                    state.sim_rt = 0.0;
                    host.enhanced_input.set_virtual_gamepad_stick(slot, false, 0.0, 0.0);
                    host.enhanced_input.set_virtual_gamepad_trigger(slot, true, 0.0);
                }
                if ui.small_button(t("input.rumble") /* 🔊 Rumble */).clicked() {
                    host.enhanced_input.play_rumble(p_idx, 0.6, 0.35, 0.25);
                }
            });

            // Right Column: Axis2D Stick & DeadZone Radar Plot
            cols[1].heading(t("input.axis2d_stick_deadzone_plot_move") /* Axis2D Stick & DeadZone Plot (move) */);
            let move_st = host
                .enhanced_input
                .player(p_idx)
                .action_state("move")
                .cloned()
                .unwrap_or_default();
            draw_axis2d_radar(
                &mut cols[1],
                move_st.raw_value.as_axis2d(),
                move_st.value.as_axis2d(),
                0.15,
            );
            let raw_v = move_st.raw_value.as_axis2d();
            let fin_v = move_st.value.as_axis2d();
            cols[1].small(tf("input.raw_raw_v_0_raw", &[("raw_v_0", &format!("{:+.2}", raw_v[0])), ("raw_v_1", &format!("{:+.2}", raw_v[1])), ("fin_v_0", &format!("{:+.2}", fin_v[0])), ("fin_v_1", &format!("{:+.2}", fin_v[1]))]) /* Raw: ({raw_v_0}, {raw_v_1})  |  Final: ({fin_v_0}, {fin_v_1}) */);
        });

        ui.separator();
        ui.heading(t("input.actions_trigger_lifecycle_telemetry") /* Actions & Trigger Lifecycle Telemetry */);

        egui::Grid::new("enhanced_input_live_grid")
            .striped(true)
            .min_col_width(64.0)
            .show(ui, |ui| {
                ui.strong(t("input.action") /* Action */);
                ui.strong(t("input.prompt") /* Prompt */);
                ui.strong(t("input.state") /* State */);
                ui.strong(t("input.value") /* Value */);
                ui.strong(t("input.ongoing_buffer") /* Ongoing / Buffer */);
                ui.end_row();

                let action_names: Vec<String> =
                    host.enhanced_input.asset.actions.keys().cloned().collect();
                let player = host.enhanced_input.player(p_idx);
                for name in action_names {
                    let st = player.action_state(&name).cloned().unwrap_or_default();
                    let prompt = player.binding_display(&host.enhanced_input.asset, &name);
                    let (badge_col, badge_txt) = match st.event {
                        TriggerEvent::None => (Color32::GRAY, t("input.none") /* None */),
                        TriggerEvent::Started => {
                            (Color32::from_rgb(120, 210, 255), t("input.started") /* Started */)
                        }
                        TriggerEvent::Ongoing => {
                            (Color32::from_rgb(255, 200, 90), t("input.ongoing") /* Ongoing */)
                        }
                        TriggerEvent::Triggered => {
                            (Color32::from_rgb(95, 235, 130), t("input.triggered") /* Triggered */)
                        }
                        TriggerEvent::Completed => {
                            (Color32::from_rgb(180, 160, 255), t("input.completed") /* Completed */)
                        }
                        TriggerEvent::Canceled => {
                            (Color32::from_rgb(255, 110, 110), t("input.canceled") /* Canceled */)
                        }
                    };
                    ui.label(RichText::new(&name).strong());
                    ui.label(RichText::new(prompt).monospace().color(Color32::LIGHT_YELLOW));
                    ui.label(RichText::new(badge_txt).strong().color(badge_col));
                    let val_str = match st.value.value_type {
                        InputValueType::Digital => format!("{}", st.value.as_bool()),
                        InputValueType::Axis1D => format!("{:+.2}", st.value.as_axis1d()),
                        InputValueType::Axis2D => {
                            let v = st.value.as_axis2d();
                            format!("({:+.2}, {:+.2})", v[0], v[1])
                        }
                        InputValueType::Axis3D => {
                            let v = st.value.as_axis3d();
                            format!("({:+.2}, {:+.2}, {:+.2})", v[0], v[1], v[2])
                        }
                    };
                    ui.monospace(val_str);
                    ui.horizontal(|ui| {
                        if st.elapsed_ongoing_sec > 0.0 {
                            ui.add(
                                egui::ProgressBar::new((st.elapsed_ongoing_sec / 1.0).clamp(0.0, 1.0))
                                    .desired_width(68.0)
                                    .text(format!("{:.2}s", st.elapsed_ongoing_sec)),
                            );
                        }
                        if st.buffer_remaining_sec > 0.0 {
                            let buf_ms = st.buffer_remaining_sec * 1000.0;
                            ui.label(
                                RichText::new(tf("input.buf_buf_ms_ms", &[("buf_ms", &format!("{:.0}", buf_ms))]) /* BUF {buf_ms}ms */)
                                .small()
                                .color(Color32::from_rgb(110, 255, 210)),
                            );
                        }
                    });
                    ui.end_row();
                }
            });
    });
}

fn draw_axis2d_radar(ui: &mut egui::Ui, raw: [f32; 2], final_v: [f32; 2], deadzone: f32) {
    let size = Vec2::splat(112.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter();
    let center = rect.center();
    let radius = size.x * 0.44;

    painter.rect_filled(rect, 6.0, Color32::from_rgb(24, 26, 32));
    painter.circle_stroke(center, radius, Stroke::new(1.0, Color32::from_rgb(90, 95, 115)));
    painter.circle_stroke(
        center,
        radius * deadzone.clamp(0.0, 1.0),
        Stroke::new(1.0, Color32::from_rgb(210, 120, 70)),
    );
    painter.line_segment(
        [Pos2::new(center.x - radius, center.y), Pos2::new(center.x + radius, center.y)],
        Stroke::new(0.75, Color32::from_rgb(60, 64, 78)),
    );
    painter.line_segment(
        [Pos2::new(center.x, center.y - radius), Pos2::new(center.x, center.y + radius)],
        Stroke::new(0.75, Color32::from_rgb(60, 64, 78)),
    );

    let raw_pt = Pos2::new(
        center.x + raw[0].clamp(-1.0, 1.0) * radius,
        center.y - raw[1].clamp(-1.0, 1.0) * radius,
    );
    let fin_pt = Pos2::new(
        center.x + final_v[0].clamp(-1.0, 1.0) * radius,
        center.y - final_v[1].clamp(-1.0, 1.0) * radius,
    );
    painter.circle_filled(raw_pt, 3.5, Color32::from_rgb(255, 175, 70));
    painter.line_segment([center, fin_pt], Stroke::new(2.0, Color32::from_rgb(95, 235, 130)));
    painter.circle_filled(fin_pt, 4.5, Color32::from_rgb(95, 235, 130));
}

fn draw_asset_editor_tab(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut InputPanelUiState,
) {
    let p_idx = state.selected_player;
    ui.horizontal_wrapped(|ui| {
        if ui
            .small_button(t("input.load_input_ron") /* 📂 Load .input.ron */)
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter(t("input.enhanced_input_asset") /* Enhanced Input Asset */, &["ron", "json"])
                .pick_file()
            {
                match std::fs::read_to_string(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|s| InputConfigAsset::from_ron_or_json(&s))
                {
                    Ok(asset) => {
                        state.validation_errors = asset.validate();
                        host.enhanced_input.load_asset(asset);
                        state.status_line = tf("input.loaded_path", &[("path", &path.display())]) /* Loaded {path} */;
                    }
                    Err(e) => {
                        state.status_line = tf("input.load_error_e", &[("e", &e)]) /* Load error: {e} */;
                    }
                }
            }
        }
        if ui
            .small_button(t("input.save_input_ron") /* 💾 Save .input.ron */)
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter(t("input.enhanced_input_asset") /* Enhanced Input Asset */, &["ron"])
                .set_file_name("default.input.ron")
                .save_file()
            {
                match host
                    .enhanced_input
                    .asset
                    .to_ron_pretty()
                    .and_then(|s| std::fs::write(&path, s).map_err(|e| e.to_string()))
                {
                    Ok(()) => {
                        state.status_line = tf("input.saved_path", &[("path", &path.display())]) /* Saved {path} */;
                    }
                    Err(e) => {
                        state.status_line = tf("input.save_error_e", &[("e", &e)]) /* Save error: {e} */;
                    }
                }
            }
        }
        if ui.small_button(t("input.validate") /* ✅ Validate */).clicked() {
            state.validation_errors = host.enhanced_input.asset.validate();
            if state.validation_errors.is_empty() {
                state.status_line = t("input.validation_pass_0_errors") /* Validation PASS: 0 errors */.into();
            } else {
                let n_err = state.validation_errors.len();
                state.status_line = tf("input.n_err_validation_error_s", &[("n_err", &n_err)]) /* {n_err} validation error(s) */;
            }
        }
        if ui
            .small_button(t("input.save_user_overrides") /* 💾 Save User Overrides */)
            .clicked()
        {
            host.save_input_overrides(p_idx);
            state.status_line = t("input.saved_user_input_overrides_ron") /* Saved user://input_overrides.ron */
            .into();
        }
        if ui
            .small_button(t("input.reset_overrides") /* ↺ Reset Overrides */)
            .clicked()
        {
            host.reset_input_overrides(p_idx);
            state.status_line = t("input.reset_user_overrides") /* Reset user overrides */.into();
        }
    });

    for err in &state.validation_errors {
        ui.label(RichText::new(format!("⚠ {err}")).small().color(Color32::from_rgb(255, 110, 110)));
    }

    egui::ScrollArea::vertical().show(ui, |ui| {
        // 1. Actions Section
        let act_cnt = host.enhanced_input.asset.actions.len();
        egui::CollapsingHeader::new(tf("input.actions_act_cnt", &[("act_cnt", &act_cnt)]) /* Actions ({act_cnt}) */)
        .id_salt("input_editor_actions_header")
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut state.new_action_name).desired_width(110.0));
                egui::ComboBox::from_id_salt("new_act_vt")
                    .width(92.0)
                    .selected_text(input_value_type_label(state.new_action_type))
                    .show_ui(ui, |ui| {
                        for vt in [
                            InputValueType::Digital,
                            InputValueType::Axis1D,
                            InputValueType::Axis2D,
                            InputValueType::Axis3D,
                        ] {
                            ui.selectable_value(
                                &mut state.new_action_type,
                                vt,
                                input_value_type_label(vt),
                            );
                        }
                    });
                if ui.small_button(t("input.add_action") /* + Add Action */).clicked() {
                    let n = state.new_action_name.trim().to_string();
                    if !n.is_empty() {
                        host.enhanced_input.asset.actions.entry(n).or_insert_with(|| {
                            InputActionDef {
                                value_type: state.new_action_type,
                                triggers: vec![InputTrigger::Pressed {
                                    actuation_threshold: 0.5,
                                }],
                                ..Default::default()
                            }
                        });
                    }
                }
            });

            let mut rm_action: Option<String> = None;
            for (name, def) in &mut host.enhanced_input.asset.actions {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(name).strong());
                    ui.small(input_value_type_label(def.value_type));
                    ui.checkbox(&mut def.consume_lower_priority, t("input.consume") /* Consume */);
                    ui.label(t("input.buf_s") /* Buf(s): */);
                    ui.add(
                        egui::DragValue::new(&mut def.buffer_window_sec)
                            .speed(0.01)
                            .range(0.0..=1.0),
                    );
                    if ui.small_button(t("input.deadzone") /* +DeadZone */).clicked() {
                        def.modifiers.push(InputModifier::DeadZone {
                            lower: 0.15,
                            upper: 0.95,
                            kind: DeadZoneKind::Radial,
                        });
                    }
                    if ui.small_button(t("input.hold_0_4s") /* +Hold(0.4s) */).clicked() {
                        def.triggers = vec![InputTrigger::Hold {
                            hold_time: 0.4,
                            is_one_shot: true,
                            actuation_threshold: 0.5,
                        }];
                    }
                    if ui.small_button("×").clicked() {
                        rm_action = Some(name.clone());
                    }
                });
            }
            if let Some(rm) = rm_action {
                host.enhanced_input.asset.actions.remove(&rm);
            }
        });

        // 2. Mapping Contexts Section
        let ctx_cnt = host.enhanced_input.asset.contexts.len();
        egui::CollapsingHeader::new(tf("input.mapping_contexts_ctx_cnt", &[("ctx_cnt", &ctx_cnt)]) /* Mapping Contexts ({ctx_cnt}) */)
        .id_salt("input_editor_contexts_header")
        .default_open(true)
        .show(ui, |ui| {
            let ctx_keys: Vec<String> = host.enhanced_input.asset.contexts.keys().cloned().collect();
            if !ctx_keys.is_empty() && !ctx_keys.contains(&state.selected_context) {
                state.selected_context = ctx_keys[0].clone();
            }
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("edit_ctx_sel")
                    .selected_text(&state.selected_context)
                    .show_ui(ui, |ui| {
                        for k in &ctx_keys {
                            ui.selectable_value(&mut state.selected_context, k.clone(), k);
                        }
                    });
                ui.add(egui::TextEdit::singleline(&mut state.new_context_name).desired_width(95.0));
                ui.add(egui::DragValue::new(&mut state.new_context_priority).prefix("P:"));
                if ui.small_button(t("input.context") /* + Context */).clicked() {
                    let n = state.new_context_name.trim().to_string();
                    if !n.is_empty() {
                        host.enhanced_input.asset.contexts.entry(n.clone()).or_insert_with(|| {
                            InputMappingContext {
                                description: String::new(),
                                default_priority: state.new_context_priority,
                                active_by_default: false,
                                mappings: Vec::new(),
                            }
                        });
                        state.selected_context = n;
                    }
                }
            });

            // Add Mapping row
            let act_keys: Vec<String> = host.enhanced_input.asset.actions.keys().cloned().collect();
            if !act_keys.is_empty() && !act_keys.contains(&state.new_mapping_action) {
                state.new_mapping_action = act_keys[0].clone();
            }
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("new_map_act")
                    .width(96.0)
                    .selected_text(&state.new_mapping_action)
                    .show_ui(ui, |ui| {
                        for a in &act_keys {
                            ui.selectable_value(&mut state.new_mapping_action, a.clone(), a);
                        }
                    });
                ui.add(egui::TextEdit::singleline(&mut state.new_mapping_key).desired_width(110.0));
                if ui.small_button(t("input.single") /* + Single */).clicked() {
                    if let Some(key) = InputKey::parse(&state.new_mapping_key) {
                        if let Some(imc) = host.enhanced_input.asset.contexts.get_mut(&state.selected_context) {
                            imc.mappings.push(InputMapping {
                                action: state.new_mapping_action.clone(),
                                source: InputBindingSource::Single(key),
                                scheme: None,
                                rebind_id: None,
                                modifiers: Vec::new(),
                                triggers: Vec::new(),
                            });
                        }
                    } else {
                        let bad_tok = state.new_mapping_key.clone();
                        state.status_line = tf("input.invalid_key_token_bad_tok", &[("bad_tok", &bad_tok)]) /* Invalid key token '{bad_tok}' */;
                    }
                }
                if ui.small_button(t("input.wasd_2d") /* + WASD 2D */).clicked() {
                    if let Some(imc) = host.enhanced_input.asset.contexts.get_mut(&state.selected_context) {
                        imc.mappings.push(InputMapping {
                            action: state.new_mapping_action.clone(),
                            source: InputBindingSource::Vector2DComposite {
                                up: InputKey::Key(KeyCode::W),
                                down: InputKey::Key(KeyCode::S),
                                left: InputKey::Key(KeyCode::A),
                                right: InputKey::Key(KeyCode::D),
                                normalize: true,
                            },
                            scheme: Some("KeyboardMouse".into()),
                            rebind_id: None,
                            modifiers: Vec::new(),
                            triggers: Vec::new(),
                        });
                    }
                }
            });

            // Existing mappings list with interactive "Listen Key..." rebinding
            let sel_ctx = state.selected_context.clone();
            let mut listen_req: Option<(String, usize)> = None;
            let mut rm_idx: Option<usize> = None;
            if let Some(imc) = host.enhanced_input.asset.contexts.get_mut(&sel_ctx) {
                ui.horizontal(|ui| {
                    ui.label(t("input.default_priority") /* Default Priority: */);
                    ui.add(egui::DragValue::new(&mut imc.default_priority));
                    ui.checkbox(&mut imc.active_by_default, t("input.active_by_default") /* Active by Default */);
                });
                for (idx, m) in imc.mappings.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.small(format!("#{idx}"));
                        ui.label(RichText::new(&m.action).strong());
                        ui.monospace(m.source.display_prompt(engine_input::GamepadGlyphStyle::Xbox));
                        if ui.small_button(t("input.listen_key") /* ⌨ Listen Key… */).clicked() {
                            listen_req = Some((m.action.clone(), idx));
                        }
                        if ui.small_button("×").clicked() {
                            rm_idx = Some(idx);
                        }
                    });
                }
                if let Some(i) = rm_idx {
                    imc.mappings.remove(i);
                }
            }
            if let Some((act, idx)) = listen_req {
                host.enhanced_input.begin_rebind(p_idx, sel_ctx, act, idx, 10.0);
            }
        });
    });
}

fn input_value_type_label(vt: InputValueType) -> &'static str {
    match vt {
        InputValueType::Digital => t("input.digital") /* Digital */,
        InputValueType::Axis1D => t("input.axis1d") /* Axis1D */,
        InputValueType::Axis2D => t("input.axis2d") /* Axis2D */,
        InputValueType::Axis3D => t("input.axis3d") /* Axis3D */,
    }
}
