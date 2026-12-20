//! Studio Enhanced Console (LogHub + CVar Command Bar) & `📊 Profiler` Dock Panel (`2B`).

use crate::i18n::{t, tf};
use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use engine_command::command::{CommandSource, EngineCommand};
use engine_debug::{
    CVarValue, CollapsedLogRecord, LogCategory, LogLevel, LogQuery, global_log_hub,
};
use engine_runtime::host::EngineHost;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

#[derive(Clone, Debug)]
pub struct DebugPanelUiState {
    pub show_trace: bool,
    pub show_debug: bool,
    pub show_info: bool,
    pub show_warn: bool,
    pub show_error: bool,
    pub show_command_history: bool,
    pub collapse_duplicates: bool,
    pub category_filter: Option<LogCategory>,
    pub search_text: String,
    pub console_input: String,
    pub last_exec_output: String,
    pub last_exec_ok: bool,
    pub cvar_filter: String,
    pub profiler_status: String,
    /// Cached per-level log counts keyed by `(latest_seq, total_count)`.
    cached_summary_key: (u64, u64),
    cached_level_counts: [usize; 4],
    /// Cached visible log records keyed by `(latest_seq, total_count, filter_hash)`.
    cached_query_key: (u64, u64, u64),
    cached_logs: Vec<CollapsedLogRecord>,
}

impl Default for DebugPanelUiState {
    fn default() -> Self {
        Self {
            show_trace: false,
            show_debug: true,
            show_info: true,
            show_warn: true,
            show_error: true,
            show_command_history: false,
            collapse_duplicates: true,
            category_filter: None,
            search_text: String::new(),
            console_input: String::new(),
            last_exec_output: String::new(),
            last_exec_ok: true,
            cvar_filter: String::new(),
            profiler_status: String::new(),
            cached_summary_key: (u64::MAX, u64::MAX),
            cached_level_counts: [0; 4],
            cached_query_key: (u64::MAX, u64::MAX, 0),
            cached_logs: Vec::new(),
        }
    }
}

impl DebugPanelUiState {
    fn filter_hash(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.show_trace.hash(&mut h);
        self.show_debug.hash(&mut h);
        self.show_info.hash(&mut h);
        self.show_warn.hash(&mut h);
        self.show_error.hash(&mut h);
        self.collapse_duplicates.hash(&mut h);
        self.category_filter.map(|c| c.as_str()).hash(&mut h);
        self.search_text.trim().hash(&mut h);
        h.finish()
    }
}

pub fn draw_enhanced_console_panel(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut DebugPanelUiState,
    checkpoint_name: &mut String,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    // Row 1: Hot-Reload + Reload Scripts + Checkpoints
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut host.reloader.enabled, t("debug.hot_reload") /* Hot-Reload */);
        ui.small(&host.reloader.last_status);
        ui.separator();
        if ui
            .small_button(t("debug.reload_scripts") /* 🔄 Reload Scripts */)
            .on_hover_text(t("debug.hot_reload_all_luau_scripts") /* Hot-reload all Luau scripts under scripts/ */)
            .clicked()
        {
            commands_out.push((EngineCommand::ScriptReload { module: None }, None));
        }
        ui.separator();
        ui.add(egui::TextEdit::singleline(checkpoint_name).desired_width(100.0));
        if ui.small_button(t("debug.save_cp") /* Save CP */).clicked() {
            commands_out.push((
                EngineCommand::Checkpoint {
                    name: checkpoint_name.clone(),
                },
                None,
            ));
        }
        if ui.small_button(t("debug.rollback") /* Rollback */).clicked() {
            commands_out.push((
                EngineCommand::Rollback {
                    name: checkpoint_name.clone(),
                },
                None,
            ));
        }
    });

    // Row 2: Unified LogHub Level Toggles, Category Filter, Search, Collapse & Export
    let hub = global_log_hub();
    let sum_key = (hub.latest_seq(), hub.total_count());
    if state.cached_summary_key != sum_key {
        let summary = hub.summary(None, None, 5);
        state.cached_level_counts = [
            summary.counts_by_level.get("error").copied().unwrap_or(0),
            summary.counts_by_level.get("warn").copied().unwrap_or(0),
            summary.counts_by_level.get("info").copied().unwrap_or(0),
            summary.counts_by_level.get("debug").copied().unwrap_or(0),
        ];
        state.cached_summary_key = sum_key;
    }
    let [n_err, n_wrn, n_inf, n_dbg] = state.cached_level_counts;

    ui.horizontal_wrapped(|ui| {
        ui.toggle_value(
            &mut state.show_error,
            RichText::new(tf("debug.err_n_err", &[("n_err", &n_err)]) /* ERR ({n_err}) */)
            .color(Color32::from_rgb(255, 95, 95)),
        );
        ui.toggle_value(
            &mut state.show_warn,
            RichText::new(tf("debug.wrn_n_wrn", &[("n_wrn", &n_wrn)]) /* WRN ({n_wrn}) */)
            .color(Color32::from_rgb(250, 200, 75)),
        );
        ui.toggle_value(
            &mut state.show_info,
            RichText::new(tf("debug.inf_n_inf", &[("n_inf", &n_inf)]) /* INF ({n_inf}) */)
            .color(Color32::from_rgb(120, 225, 160)),
        );
        ui.toggle_value(
            &mut state.show_debug,
            RichText::new(tf("debug.dbg_n_dbg", &[("n_dbg", &n_dbg)]) /* DBG ({n_dbg}) */)
            .color(Color32::from_rgb(130, 195, 255)),
        );
        ui.toggle_value(&mut state.show_trace, t("debug.trc") /* TRC */);
        ui.toggle_value(&mut state.show_command_history, t("debug.history") /* History */);
        ui.checkbox(&mut state.collapse_duplicates, t("debug.collapse") /* Collapse */);

        let cat_label = state
            .category_filter
            .map(log_category_label)
            .unwrap_or_else(|| t("debug.all_cats") /* All Cats */);
        egui::ComboBox::from_id_salt("console_cat_filter")
            .width(86.0)
            .selected_text(cat_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.category_filter, None, t("debug.all_cats") /* All Cats */);
                for c in LogCategory::ALL {
                    ui.selectable_value(&mut state.category_filter, Some(c), log_category_label(c));
                }
            });

        ui.add(
            egui::TextEdit::singleline(&mut state.search_text)
                .desired_width(120.0)
                .hint_text(t("debug.search_logs") /* Search logs... */),
        );

        if ui.small_button(t("debug.clear") /* Clear */).clicked() {
            hub.clear();
        }
        if ui.small_button(t("debug.export_jsonl") /* Export .jsonl */).clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter(t("debug.json_lines_log") /* JSON Lines Log */, &["jsonl", "log"])
                .set_file_name("splax_logs.jsonl")
                .save_file()
            {
                match hub.export_jsonl(&path) {
                    Ok(n) => {
                        state.last_exec_ok = true;
                        state.last_exec_output = tf("debug.exported_n_records_path", &[("n", &n), ("path", &path.display())]) /* Exported {n} records -> {path} */;
                    }
                    Err(e) => {
                        state.last_exec_ok = false;
                        state.last_exec_output = e;
                    }
                }
            }
        }
    });

    ui.separator();

    // Scrollable Log / Command History Stream (cached query + virtualized `show_rows`)
    let avail_h = (ui.available_height() - 46.0).max(60.0);
    let row_h = ui.text_style_height(&egui::TextStyle::Body).max(18.0);
    if state.show_command_history {
        let recent = host.bus.recent_log();
        egui::ScrollArea::vertical()
            .id_salt("enhanced_console_scroll")
            .max_height(avail_h)
            .stick_to_bottom(true)
            .show_rows(ui, row_h, recent.len(), |ui, row_range| {
                for entry in &recent[row_range] {
                    let (tag, color) = match entry.source {
                        CommandSource::Ui => (t("debug.user") /* [User] */, Color32::from_rgb(100, 210, 255)),
                        CommandSource::Rpc | CommandSource::Cli | CommandSource::Agent => {
                            (t("debug.agent") /* [Agent] */, Color32::from_rgb(255, 190, 80))
                        }
                        CommandSource::Ptc => ("[PTC]", Color32::from_rgb(195, 145, 255)),
                        CommandSource::Replay => {
                            (t("debug.replay") /* [Replay] */, Color32::from_rgb(180, 140, 255))
                        }
                    };
                    ui.horizontal(|ui| {
                        ui.colored_label(color, tag);
                        ui.label(format!("#{} {}", entry.id, entry.label));
                    });
                }
            });
    } else {
        let q_key = (hub.latest_seq(), hub.total_count(), state.filter_hash());
        if state.cached_query_key != q_key {
            let q = LogQuery {
                categories: state.category_filter.into_iter().collect(),
                search: if state.search_text.trim().is_empty() {
                    None
                } else {
                    Some(state.search_text.clone())
                },
                collapse: state.collapse_duplicates,
                limit: 400,
                max_bytes: 512 * 1024,
                ..Default::default()
            };
            let res = hub.query(&q);
            state.cached_logs.clear();
            for item in res.records {
                let visible = match item.record.level {
                    LogLevel::Trace => state.show_trace,
                    LogLevel::Debug => state.show_debug,
                    LogLevel::Info => state.show_info,
                    LogLevel::Warn => state.show_warn,
                    LogLevel::Error => state.show_error,
                };
                if visible {
                    state.cached_logs.push(item);
                }
            }
            state.cached_query_key = q_key;
        }
        egui::ScrollArea::vertical()
            .id_salt("enhanced_console_scroll")
            .max_height(avail_h)
            .stick_to_bottom(true)
            .show_rows(ui, row_h, state.cached_logs.len(), |ui, row_range| {
                for item in &state.cached_logs[row_range] {
                    let r = &item.record;
                    let color = match r.level {
                        LogLevel::Trace => Color32::from_rgb(140, 145, 160),
                        LogLevel::Debug => Color32::from_rgb(130, 195, 255),
                        LogLevel::Info => Color32::from_rgb(120, 230, 155),
                        LogLevel::Warn => Color32::from_rgb(250, 200, 75),
                        LogLevel::Error => Color32::from_rgb(255, 95, 95),
                    };
                    ui.horizontal(|ui| {
                        ui.small(RichText::new(format!("#{}", r.seq)).weak().monospace());
                        ui.colored_label(color, format!("[{}]", log_level_short_tag(r.level)));
                        ui.label(
                            RichText::new(format!("[{}]", log_category_label(r.category)))
                                .small()
                                .color(Color32::from_rgb(175, 185, 210)),
                        );
                        if let Some(ref code) = r.code {
                            ui.label(
                                RichText::new(format!("[{code}]"))
                                    .small()
                                    .strong()
                                    .color(Color32::from_rgb(255, 175, 120)),
                            );
                        }
                        if let Some(ref loc) = r.location {
                            ui.label(
                                RichText::new(format!("{}:{}", loc.file, loc.line))
                                    .small()
                                    .monospace()
                                    .weak(),
                            );
                        }
                        if item.count > 1 {
                            ui.label(
                                RichText::new(format!("×{}", item.count))
                                    .small()
                                    .strong()
                                    .color(Color32::from_rgb(255, 220, 110)),
                            );
                        }
                        ui.add(egui::Label::new(&r.message).truncate())
                            .on_hover_text(&r.message);
                    });
                }
            });
    }

    ui.separator();
    // Row 3: Interactive CVar & Debug Console Command Input
    ui.horizontal(|ui| {
        ui.monospace(">");
        let resp = ui.add(
            egui::TextEdit::singleline(&mut state.console_input)
                .desired_width((ui.available_width() - 68.0).max(120.0))
                .hint_text(t("debug.cvar_command_e_g_time") /* CVar command (e.g. time.scale 0.25 | r.debug_view normals | help) */),
        );
        let run_clicked = ui.small_button(t("debug.run") /* Run */).clicked()
            || (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
        if run_clicked && !state.console_input.trim().is_empty() {
            let line = state.console_input.clone();
            let res = host.debug_cvars.execute_line(&line);
            host.sync_debug_cvars();
            state.last_exec_ok = res.ok;
            state.last_exec_output = res.output;
            state.console_input.clear();
        }
    });
    if !state.last_exec_output.is_empty() {
        let col = if state.last_exec_ok {
            Color32::from_rgb(145, 230, 165)
        } else {
            Color32::from_rgb(255, 110, 110)
        };
        ui.label(RichText::new(&state.last_exec_output).small().color(col));
    }
}

pub fn draw_profiler_debug_panel(
    ui: &mut egui::Ui,
    host: &mut EngineHost,
    state: &mut DebugPanelUiState,
) {
    let stats = host.profiler.stats();
    ui.horizontal_wrapped(|ui| {
        let mut prof_on = host.profiler.enabled;
        if ui.checkbox(&mut prof_on, t("debug.profiler") /* Profiler */).changed() {
            let _ = host.debug_cvars.set("prof.enabled", CVarValue::Bool(prof_on));
            host.sync_debug_cvars();
        }
        ui.label(
            RichText::new(tf("debug.fps_fps_avg_avg_frame", &[("fps_avg", &format!("{:.1}", stats.fps_avg)), ("frame_ms_avg", &format!("{:.2}", stats.frame_ms_avg)), ("frame_ms_p50", &format!("{:.2}", stats.frame_ms_p50)), ("frame_ms_p95", &format!("{:.2}", stats.frame_ms_p95)), ("frame_ms_max", &format!("{:.2}", stats.frame_ms_max))]) /* FPS: {fps_avg} | Avg: {frame_ms_avg}ms | P50: {frame_ms_p50}ms | P95: {frame_ms_p95}ms | Max: {frame_ms_max}ms */)
            .monospace()
            .strong()
            .color(Color32::from_rgb(140, 225, 255)),
        );
        if ui.small_button(t("debug.clear") /* Clear */).clicked() {
            host.profiler.clear();
        }
        if ui
            .small_button(t("debug.export_chrome_trace") /* 📈 Export Chrome Trace */)
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter(
                    t("debug.chrome_perfetto_trace_json") /* Chrome / Perfetto Trace JSON */,
                    &["json"],
                )
                .set_file_name("splax_trace.json")
                .save_file()
            {
                match host.profiler.export_chrome_trace(&path) {
                    Ok(n) => {
                        state.profiler_status = tf("debug.exported_n_trace_events_path", &[("n", &n), ("path", &path.display())]) /* Exported {n} trace events -> {path} */;
                    }
                    Err(e) => {
                        state.profiler_status = tf("debug.export_failed_e", &[("e", &e)]) /* Export failed: {e} */;
                    }
                }
            }
        }
        if ui
            .small_button(t("debug.export_debug_bundle") /* 📦 Export Debug Bundle */)
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter(t("debug.debug_bundle_json") /* Debug Bundle JSON */, &["json"])
                .set_file_name("splax_debug_bundle.json")
                .save_file()
            {
                let bundle = host.build_debug_bundle_json(None, None);
                match serde_json::to_string_pretty(&bundle)
                    .map_err(|e| e.to_string())
                    .and_then(|s| std::fs::write(&path, s).map_err(|e| e.to_string()))
                {
                    Ok(()) => {
                        state.profiler_status = tf("debug.saved_debug_bundle_path", &[("path", &path.display())]) /* Saved debug bundle -> {path} */;
                    }
                    Err(e) => {
                        state.profiler_status = tf("debug.save_failed_e", &[("e", &e)]) /* Save failed: {e} */;
                    }
                }
            }
        }
    });

    if !state.profiler_status.is_empty() {
        ui.label(RichText::new(&state.profiler_status).small().color(Color32::from_rgb(160, 235, 165)));
    }

    // 120-Frame Frame-Time Histogram
    draw_frame_time_bars(ui, host);

    ui.separator();
    egui::ScrollArea::vertical().id_salt("profiler_debug_scroll").show(ui, |ui| {
        ui.columns(2, |cols| {
            // Left: Stage Breakdown + DebugDraw toggles
            cols[0].heading(t("debug.per_stage_cpu_timings") /* Per-Stage CPU Timings */);
            egui::Grid::new("prof_stages_grid")
                .striped(true)
                .show(&mut cols[0], |ui| {
                    ui.strong(t("debug.stage") /* Stage */);
                    ui.strong(t("debug.avg") /* Avg */);
                    ui.strong("P95");
                    ui.strong(t("debug.max") /* Max */);
                    ui.end_row();
                    for s in &stats.stages {
                        ui.label(&s.name);
                        ui.monospace(format!("{:.2}ms", s.avg_ms));
                        ui.monospace(format!("{:.2}ms", s.p95_ms));
                        ui.monospace(format!("{:.2}ms", s.max_ms));
                        ui.end_row();
                    }
                });

            cols[0].add_space(8.0);
            let dd_len = host.debug_draw.len();
            cols[0].heading(tf("debug.studio_3d_debugdraw_dd_len", &[("dd_len", &dd_len)]) /* Studio 3D DebugDraw ({dd_len}) */);
            cols[0].horizontal_wrapped(|ui| {
                for (cvar, label) in [
                    ("debug.draw", t("debug.master") /* Master */),
                    ("debug.draw.kcc", t("debug.kcc") /* KCC */),
                    ("debug.draw.nav", t("debug.nav") /* Nav */),
                    ("debug.draw.triggers", t("debug.triggers") /* Triggers */),
                    ("debug.draw.audio", t("common.audio") /* Audio */),
                    ("debug.draw.volumes", t("debug.volumes") /* Volumes */),
                    ("debug.draw.camera", t("common.camera") /* Camera */),
                ] {
                    let mut v = host.debug_cvars.get_bool(cvar, false);
                    if ui.checkbox(&mut v, label).changed() {
                        let _ = host.debug_cvars.set(cvar, CVarValue::Bool(v));
                        host.sync_debug_cvars();
                    }
                }
                if ui.small_button(t("debug.clear_draw") /* Clear Draw */).clicked() {
                    host.debug_draw.clear();
                }
            });

            // Right: Live CVar Table
            cols[1].horizontal(|ui| {
                ui.heading(t("debug.cvars") /* CVars */);
                ui.add(
                    egui::TextEdit::singleline(&mut state.cvar_filter)
                        .desired_width(110.0)
                        .hint_text(t("debug.filter") /* Filter... */),
                );
                if ui.small_button(t("common.reset_all") /* Reset All */).clicked() {
                    host.debug_cvars.reset_all();
                    host.sync_debug_cvars();
                }
            });
            let list = host.debug_cvars.list(if state.cvar_filter.trim().is_empty() {
                None
            } else {
                Some(state.cvar_filter.as_str())
            });
            let mut updates: Vec<(String, CVarValue)> = Vec::new();
            egui::Grid::new("cvar_table_grid")
                .striped(true)
                .show(&mut cols[1], |ui| {
                    for entry in &list {
                        ui.monospace(&entry.name).on_hover_text(&entry.help);
                        match &entry.value {
                            CVarValue::Bool(b) => {
                                let mut bv = *b;
                                if ui.checkbox(&mut bv, "").changed() {
                                    updates.push((entry.name.clone(), CVarValue::Bool(bv)));
                                }
                            }
                            CVarValue::Int(i) => {
                                let mut iv = *i;
                                let mut dv = egui::DragValue::new(&mut iv);
                                if let (Some(lo), Some(hi)) = (entry.min_num, entry.max_num) {
                                    dv = dv.range((lo as i64)..=(hi as i64));
                                }
                                if ui.add(dv).changed() {
                                    updates.push((entry.name.clone(), CVarValue::Int(iv)));
                                }
                            }
                            CVarValue::Float(f) => {
                                let mut fv = *f;
                                let mut dv = egui::DragValue::new(&mut fv).speed(0.05);
                                if let (Some(lo), Some(hi)) = (entry.min_num, entry.max_num) {
                                    dv = dv.range((lo as f32)..=(hi as f32));
                                }
                                if ui.add(dv).changed() {
                                    updates.push((entry.name.clone(), CVarValue::Float(fv)));
                                }
                            }
                            CVarValue::String(s) => {
                                let mut sv = s.clone();
                                if ui
                                    .add(egui::TextEdit::singleline(&mut sv).desired_width(110.0))
                                    .lost_focus()
                                {
                                    updates.push((entry.name.clone(), CVarValue::String(sv)));
                                }
                            }
                        }
                        ui.end_row();
                    }
                });
            if !updates.is_empty() {
                for (k, v) in updates {
                    let _ = host.debug_cvars.set(&k, v);
                }
                host.sync_debug_cvars();
            }
        });
    });
}

fn draw_frame_time_bars(ui: &mut egui::Ui, host: &EngineHost) {
    let h = 68.0;
    let w = ui.available_width().max(180.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
    resp.on_hover_text(t("debug.frame_time_histogram_green_16") /* Frame Time histogram (green 16.7ms / 60fps, orange 33.3ms / 30fps) */);
    let painter = ui.painter();
    painter.rect_filled(rect, 4.0, Color32::from_rgb(20, 22, 28));

    let max_ms = 40.0f32;
    // 16.6ms (60fps) and 33.3ms (30fps) guide lines
    for (ms, col) in [
        (16.67f32, Color32::from_rgba_unmultiplied(90, 220, 120, 120)),
        (33.33f32, Color32::from_rgba_unmultiplied(240, 140, 80, 120)),
    ] {
        let y = rect.bottom() - (ms / max_ms).clamp(0.0, 1.0) * rect.height();
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(1.0, col),
        );
    }

    let hist = host.profiler.history();
    let count = hist.len().min(120);
    if count == 0 {
        return;
    }
    let start_idx = hist.len() - count;
    let bar_w = (rect.width() / 120.0).max(1.5);
    for (i, sample) in hist.iter().skip(start_idx).enumerate() {
        let frac = (sample.total_ms / max_ms).clamp(0.02, 1.0);
        let bh = frac * rect.height();
        let x0 = rect.left() + i as f32 * bar_w;
        let bar_rect = Rect::from_min_max(
            Pos2::new(x0, rect.bottom() - bh),
            Pos2::new((x0 + bar_w - 0.5).max(x0 + 1.0), rect.bottom()),
        );
        let col = if sample.total_ms <= 16.7 {
            Color32::from_rgb(90, 225, 130)
        } else if sample.total_ms <= 33.4 {
            Color32::from_rgb(245, 195, 70)
        } else {
            Color32::from_rgb(250, 90, 90)
        };
        painter.rect_filled(bar_rect, 0.0, col);
    }
}

fn log_level_short_tag(level: LogLevel) -> &'static str {
    match level {
        LogLevel::Trace => t("debug.trc") /* TRC */,
        LogLevel::Debug => t("debug.dbg") /* DBG */,
        LogLevel::Info => t("debug.inf") /* INF */,
        LogLevel::Warn => t("debug.wrn") /* WRN */,
        LogLevel::Error => t("debug.err") /* ERR */,
    }
}

fn log_category_label(cat: LogCategory) -> &'static str {
    match cat {
        LogCategory::Engine => t("debug.engine") /* engine */,
        LogCategory::Render => t("debug.render") /* render */,
        LogCategory::Physics => t("debug.physics") /* physics */,
        LogCategory::Volume => t("debug.volume") /* volume */,
        LogCategory::Audio => t("debug.audio") /* audio */,
        LogCategory::Input => t("debug.input") /* input */,
        LogCategory::Gameplay => t("debug.gameplay") /* gameplay */,
        LogCategory::Script => t("debug.script") /* script */,
        LogCategory::Gas => t("debug.gas") /* gas */,
        LogCategory::Scene => t("debug.scene") /* scene */,
        LogCategory::Assets => t("debug.assets") /* assets */,
        LogCategory::Ui => t("debug.ui") /* ui */,
        LogCategory::Vfs => t("debug.vfs") /* vfs */,
        LogCategory::Rpc => t("debug.rpc") /* rpc */,
        LogCategory::Editor => t("debug.editor") /* editor */,
        LogCategory::Game => t("debug.game") /* game */,
    }
}
