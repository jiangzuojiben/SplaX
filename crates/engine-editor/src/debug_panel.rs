//! Studio Enhanced Console (LogHub + CVar Command Bar) & `📊 Profiler` Dock Panel (`2B`).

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
        ui.checkbox(&mut host.reloader.enabled, "Hot-Reload");
        ui.small(&host.reloader.last_status);
        ui.separator();
        if ui
            .small_button("🔄 Reload Scripts")
            .on_hover_text("Hot-reload all Luau scripts under scripts/")
            .clicked()
        {
            commands_out.push((EngineCommand::ScriptReload { module: None }, None));
        }
        ui.separator();
        ui.add(egui::TextEdit::singleline(checkpoint_name).desired_width(100.0));
        if ui.small_button("Save CP").clicked() {
            commands_out.push((
                EngineCommand::Checkpoint {
                    name: checkpoint_name.clone(),
                },
                None,
            ));
        }
        if ui.small_button("Rollback").clicked() {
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
            RichText::new(format!("ERR ({n_err})")).color(Color32::from_rgb(255, 95, 95)),
        );
        ui.toggle_value(
            &mut state.show_warn,
            RichText::new(format!("WRN ({n_wrn})")).color(Color32::from_rgb(250, 200, 75)),
        );
        ui.toggle_value(
            &mut state.show_info,
            RichText::new(format!("INF ({n_inf})")).color(Color32::from_rgb(120, 225, 160)),
        );
        ui.toggle_value(
            &mut state.show_debug,
            RichText::new(format!("DBG ({n_dbg})")).color(Color32::from_rgb(130, 195, 255)),
        );
        ui.toggle_value(&mut state.show_trace, "TRC");
        ui.toggle_value(&mut state.show_command_history, "History");
        ui.checkbox(&mut state.collapse_duplicates, "Collapse");

        let cat_label = state
            .category_filter
            .map(|c| c.as_str())
            .unwrap_or("All Cats");
        egui::ComboBox::from_id_salt("console_cat_filter")
            .width(86.0)
            .selected_text(cat_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.category_filter, None, "All Cats");
                for c in LogCategory::ALL {
                    ui.selectable_value(&mut state.category_filter, Some(c), c.as_str());
                }
            });

        ui.add(
            egui::TextEdit::singleline(&mut state.search_text)
                .desired_width(120.0)
                .hint_text("Search logs..."),
        );

        if ui.small_button("Clear").clicked() {
            hub.clear();
        }
        if ui.small_button("Export .jsonl").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("JSON Lines Log", &["jsonl", "log"])
                .set_file_name("splax_logs.jsonl")
                .save_file()
            {
                match hub.export_jsonl(&path) {
                    Ok(n) => {
                        state.last_exec_ok = true;
                        state.last_exec_output = format!("Exported {n} records -> {}", path.display());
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
                        CommandSource::Ui => ("[User]", Color32::from_rgb(100, 210, 255)),
                        CommandSource::Rpc | CommandSource::Cli | CommandSource::Agent => {
                            ("[Agent]", Color32::from_rgb(255, 190, 80))
                        }
                        CommandSource::Ptc => ("[PTC]", Color32::from_rgb(195, 145, 255)),
                        CommandSource::Replay => ("[Replay]", Color32::from_rgb(180, 140, 255)),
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
                        ui.colored_label(color, format!("[{}]", r.level.short_tag()));
                        ui.label(
                            RichText::new(format!("[{}]", r.category.as_str()))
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
                .hint_text("CVar command (e.g. time.scale 0.25 | r.debug_view normals | help)"),
        );
        let run_clicked = ui.small_button("Run").clicked()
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
        if ui.checkbox(&mut prof_on, "Profiler").changed() {
            let _ = host.debug_cvars.set("prof.enabled", CVarValue::Bool(prof_on));
            host.sync_debug_cvars();
        }
        ui.label(
            RichText::new(format!(
                "FPS: {:.1} | Avg: {:.2}ms | P50: {:.2}ms | P95: {:.2}ms | Max: {:.2}ms",
                stats.fps_avg,
                stats.frame_ms_avg,
                stats.frame_ms_p50,
                stats.frame_ms_p95,
                stats.frame_ms_max
            ))
            .monospace()
            .strong()
            .color(Color32::from_rgb(140, 225, 255)),
        );
        if ui.small_button("Clear").clicked() {
            host.profiler.clear();
        }
        if ui.small_button("📈 Export Chrome Trace").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Chrome / Perfetto Trace JSON", &["json"])
                .set_file_name("splax_trace.json")
                .save_file()
            {
                match host.profiler.export_chrome_trace(&path) {
                    Ok(n) => state.profiler_status = format!("Exported {n} trace events -> {}", path.display()),
                    Err(e) => state.profiler_status = format!("Export failed: {e}"),
                }
            }
        }
        if ui.small_button("📦 Export Debug Bundle").clicked() {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Debug Bundle JSON", &["json"])
                .set_file_name("splax_debug_bundle.json")
                .save_file()
            {
                let bundle = host.build_debug_bundle_json(None, None);
                match serde_json::to_string_pretty(&bundle)
                    .map_err(|e| e.to_string())
                    .and_then(|s| std::fs::write(&path, s).map_err(|e| e.to_string()))
                {
                    Ok(()) => state.profiler_status = format!("Saved debug bundle -> {}", path.display()),
                    Err(e) => state.profiler_status = format!("Save failed: {e}"),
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
            cols[0].heading("Per-Stage CPU Timings");
            egui::Grid::new("prof_stages_grid")
                .striped(true)
                .show(&mut cols[0], |ui| {
                    ui.strong("Stage");
                    ui.strong("Avg");
                    ui.strong("P95");
                    ui.strong("Max");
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
            cols[0].heading(format!("Studio 3D DebugDraw ({})", host.debug_draw.len()));
            cols[0].horizontal_wrapped(|ui| {
                for (cvar, label) in [
                    ("debug.draw", "Master"),
                    ("debug.draw.kcc", "KCC"),
                    ("debug.draw.nav", "Nav"),
                    ("debug.draw.triggers", "Triggers"),
                    ("debug.draw.audio", "Audio"),
                    ("debug.draw.volumes", "Volumes"),
                    ("debug.draw.camera", "Camera"),
                ] {
                    let mut v = host.debug_cvars.get_bool(cvar, false);
                    if ui.checkbox(&mut v, label).changed() {
                        let _ = host.debug_cvars.set(cvar, CVarValue::Bool(v));
                        host.sync_debug_cvars();
                    }
                }
                if ui.small_button("Clear Draw").clicked() {
                    host.debug_draw.clear();
                }
            });

            // Right: Live CVar Table
            cols[1].horizontal(|ui| {
                ui.heading("CVars");
                ui.add(
                    egui::TextEdit::singleline(&mut state.cvar_filter)
                        .desired_width(110.0)
                        .hint_text("Filter..."),
                );
                if ui.small_button("Reset All").clicked() {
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
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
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
