//! Coding-Agent-Native `claw log` and `claw debug` CLI command implementations.
//! Supports 100% isomorphic Live (`--attach auto`) and Offline (`--file <path|latest>` `.jsonl`) analysis.

use crate::rpc_client::RpcClient;
use crate::{CliErr, parse_cli_vec3, resolve_cli_abs_path};
use clap::Subcommand;
use engine_debug::{
    CollapsedLogRecord, LogAssertResult, LogAssertSpec, LogCategory, LogLevel, LogQuery,
    LogQueryResult, LogRecord, build_log_summary, evaluate_log_assert, execute_log_query,
    extract_log_context, load_jsonl_records,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Subcommand)]
pub enum LogAction {
    /// Ultra-compact Coding-Agent triage digest (level/category counts + top deduplicated errors/warnings)
    Summary {
        #[arg(long)]
        since_seq: Option<u64>,
        #[arg(long)]
        since_mark: Option<String>,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        /// Analyze offline `.jsonl` log file (`latest` auto-locates project's `user://logs/codeclaw.jsonl`)
        #[arg(long)]
        file: Option<String>,
    },
    /// Query logs with incremental cursors, category/level/code/corr_id/entity filters, dedup & byte budget
    Query {
        #[arg(long)]
        since_seq: Option<u64>,
        #[arg(long)]
        since_mark: Option<String>,
        #[arg(long)]
        min_level: Option<String>,
        #[arg(long)]
        category: Vec<String>,
        #[arg(long)]
        search: Option<String>,
        #[arg(long)]
        code: Option<String>,
        #[arg(long)]
        corr: Option<String>,
        #[arg(long)]
        entity: Option<u64>,
        #[arg(long, default_value_t = false)]
        no_collapse: bool,
        #[arg(long, default_value_t = 80)]
        limit: usize,
        #[arg(long, default_value_t = 24576)]
        max_bytes: usize,
        /// Output format: `json` (default) | `compact` (ultra-low-token lines) | `jsonl`
        #[arg(long, default_value = "json")]
        format: String,
        /// Analyze offline `.jsonl` log file (`latest` auto-locates project's `user://logs/codeclaw.jsonl`)
        #[arg(long)]
        file: Option<String>,
    },
    /// Fetch causal log neighborhood before/after a target `seq` ID (like `grep -C`)
    Context {
        seq: u64,
        #[arg(long, default_value_t = 6)]
        before: usize,
        #[arg(long, default_value_t = 4)]
        after: usize,
        #[arg(long, default_value = "json")]
        format: String,
        #[arg(long)]
        file: Option<String>,
    },
    /// Place a named incremental bookmark at the current `latest_seq` (`--attach auto`)
    Mark { name: String },
    /// Machine-checked log assertion (exits 0 on pass, exit code 3 on violation!)
    Assert {
        #[arg(long)]
        since_seq: Option<u64>,
        #[arg(long)]
        since_mark: Option<String>,
        #[arg(long)]
        max_errors: Option<usize>,
        #[arg(long)]
        max_warnings: Option<usize>,
        #[arg(long)]
        expect_pattern: Option<String>,
        #[arg(long)]
        forbid_pattern: Option<String>,
        #[arg(long)]
        corr: Option<String>,
        #[arg(long)]
        file: Option<String>,
    },
    /// Block cleanly until a matching log record arrives on a live instance (exits 3 on timeout)
    Wait {
        #[arg(long)]
        pattern: String,
        #[arg(long)]
        min_level: Option<String>,
        #[arg(long)]
        since_seq: Option<u64>,
        #[arg(long)]
        since_mark: Option<String>,
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
        #[arg(long, default_value_t = 100)]
        poll_ms: u64,
    },
    /// Fetch the most recent N log records (live or offline `.jsonl`)
    Tail {
        #[arg(long, default_value_t = 30)]
        limit: usize,
        #[arg(long)]
        min_level: Option<String>,
        #[arg(long)]
        category: Vec<String>,
        #[arg(long, default_value_t = false)]
        no_collapse: bool,
        #[arg(long, default_value = "json")]
        format: String,
        #[arg(long)]
        file: Option<String>,
    },
    /// Dynamically change global or per-category minimum log level on a live instance
    Level {
        level: String,
        #[arg(long)]
        category: Option<String>,
    },
    /// Clear in-memory ring buffer on a live instance
    Clear,
    /// Export all in-memory log records to a `.jsonl` file
    Export {
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
pub enum DebugAction {
    /// Inspect, modify, reset, or save Console Variables (`list` | `get` | `set` | `reset` | `save`)
    Cvar {
        op: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        value: Option<String>,
        #[arg(long)]
        prefix: Option<String>,
    },
    /// Execute a single interactive debug console command line (e.g. `"time.scale 0.25"`)
    Exec { line: String },
    /// Push or clear 3D DebugDraw primitives in Studio viewport (`line` | `box` | `sphere` | `ray` | `text` | `clear` | `stats`)
    Draw {
        op: String,
        #[arg(long)]
        a: Option<String>,
        #[arg(long)]
        b: Option<String>,
        #[arg(long, default_value_t = 0.5)]
        radius: f32,
        #[arg(long)]
        text: Option<String>,
        #[arg(long, default_value = "80,235,140,255")]
        color: String,
        #[arg(long, default_value_t = 3.0)]
        duration: f32,
    },
    /// Inspect or clear 240-frame rolling CPU/Schedule stage profiler metrics
    Profile {
        #[arg(long, default_value_t = false)]
        clear: bool,
    },
    /// Export Perfetto / `chrome://tracing` JSON timeline (live or offline scene simulation)
    TraceExport {
        #[arg(long)]
        out: PathBuf,
        /// Number of offline frames to simulate when not attached to a live instance
        #[arg(long, default_value_t = 10)]
        frames: u32,
    },
    /// Generate one-shot Coding-Agent diagnostic JSON bundle (logs + CVars + profiler + world/render stats)
    Bundle {
        #[arg(long)]
        since_seq: Option<u64>,
        #[arg(long)]
        since_mark: Option<String>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// Locate a `.jsonl` log file: `"latest"` resolves the current project's `user://logs/codeclaw.jsonl`.
pub fn resolve_log_file_path(spec: &str, project_hint: Option<&Path>) -> Result<PathBuf, CliErr> {
    if spec.eq_ignore_ascii_case("latest") {
        let project = engine_vfs::ProjectContext::discover(project_hint)
            .map_err(|e| CliErr::not_found(format!("Cannot discover project for latest log: {e}")))?;
        let p = project.vfs.user_data_root().join("logs").join("codeclaw.jsonl");
        if !p.exists() {
            return Err(CliErr::not_found(format!(
                "No log file found at '{}'",
                p.display()
            )));
        }
        return Ok(p);
    }
    let p = PathBuf::from(spec);
    if !p.exists() {
        return Err(CliErr::not_found(format!(
            "Log file not found: '{}'",
            p.display()
        )));
    }
    Ok(p)
}

fn parse_categories(cats: &[String]) -> Result<Vec<LogCategory>, CliErr> {
    let mut out = Vec::new();
    for c in cats {
        for part in c.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parsed = LogCategory::parse(trimmed)
                .ok_or_else(|| CliErr::validation(format!("Unknown log category '{trimmed}'")))?;
            out.push(parsed);
        }
    }
    Ok(out)
}

fn parse_level_opt(s: Option<&str>) -> Result<Option<LogLevel>, CliErr> {
    match s {
        None => Ok(None),
        Some(raw) => LogLevel::parse(raw)
            .map(Some)
            .ok_or_else(|| CliErr::validation(format!("Unknown log level '{raw}'"))),
    }
}

fn format_query_result(res: &LogQueryResult, format: &str) -> serde_json::Value {
    match format.trim().to_ascii_lowercase().as_str() {
        "compact" => {
            let lines: Vec<String> = res
                .records
                .iter()
                .map(|c| c.record.format_compact(c.count))
                .collect();
            serde_json::json!({
                "latest_seq": res.latest_seq,
                "returned": res.returned,
                "truncated": res.truncated,
                "omitted": res.omitted,
                "next_since_seq": res.next_since_seq,
                "lines": lines,
            })
        }
        "jsonl" => {
            let lines: Vec<String> = res
                .records
                .iter()
                .filter_map(|c| serde_json::to_string(c).ok())
                .collect();
            serde_json::json!({
                "latest_seq": res.latest_seq,
                "jsonl": lines.join("\n"),
            })
        }
        _ => serde_json::to_value(res).unwrap_or_default(),
    }
}

fn format_context_records(seq: u64, records: &[LogRecord], format: &str) -> serde_json::Value {
    match format.trim().to_ascii_lowercase().as_str() {
        "compact" => serde_json::json!({
            "target_seq": seq,
            "count": records.len(),
            "lines": records.iter().map(|r| r.format_compact(1)).collect::<Vec<_>>(),
        }),
        _ => serde_json::json!({
            "target_seq": seq,
            "count": records.len(),
            "records": records,
        }),
    }
}

fn parse_rgba_csv(s: &str) -> [u8; 4] {
    let nums: Vec<u8> = s
        .split(',')
        .filter_map(|p| p.trim().parse::<u8>().ok())
        .collect();
    match nums.as_slice() {
        [r, g, b, a, ..] => [*r, *g, *b, *a],
        [r, g, b] => [*r, *g, *b, 255],
        _ => [80, 235, 140, 255],
    }
}

fn run_log_offline_from_file(
    action: &LogAction,
    file_spec: &str,
    project_hint: Option<&Path>,
) -> Result<serde_json::Value, CliErr> {
    let path = resolve_log_file_path(file_spec, project_hint)?;
    let records = load_jsonl_records(&path).map_err(CliErr::internal)?;
    let latest_seq = records.last().map(|r| r.seq).unwrap_or(0);
    let marks = BTreeMap::new();
    match action {
        LogAction::Summary {
            since_seq,
            since_mark,
            top_k,
            ..
        } => {
            let sum = build_log_summary(&records, &marks, latest_seq, *since_seq, since_mark.as_deref(), *top_k);
            Ok(serde_json::to_value(sum).unwrap_or_default())
        }
        LogAction::Query {
            since_seq,
            since_mark,
            min_level,
            category,
            search,
            code,
            corr,
            entity,
            no_collapse,
            limit,
            max_bytes,
            format,
            ..
        } => {
            let q = LogQuery {
                since_seq: *since_seq,
                since_mark: since_mark.clone(),
                min_level: parse_level_opt(min_level.as_deref())?,
                categories: parse_categories(category)?,
                search: search.clone(),
                code: code.clone(),
                corr_id: corr.clone(),
                entity_id: *entity,
                collapse: !*no_collapse,
                limit: *limit,
                max_bytes: *max_bytes,
            };
            let res = execute_log_query(&records, &marks, latest_seq, &q);
            Ok(format_query_result(&res, format))
        }
        LogAction::Tail {
            limit,
            min_level,
            category,
            no_collapse,
            format,
            ..
        } => {
            let q = LogQuery {
                min_level: parse_level_opt(min_level.as_deref())?,
                categories: parse_categories(category)?,
                collapse: !*no_collapse,
                limit: 2000,
                max_bytes: 512 * 1024,
                ..Default::default()
            };
            let mut res = execute_log_query(&records, &marks, latest_seq, &q);
            if res.records.len() > *limit {
                let start = res.records.len() - *limit;
                res.records = res.records.split_off(start);
                res.returned = res.records.len();
            }
            Ok(format_query_result(&res, format))
        }
        LogAction::Context {
            seq,
            before,
            after,
            format,
            ..
        } => {
            let ctx = extract_log_context(&records, *seq, *before, *after);
            Ok(format_context_records(*seq, &ctx, format))
        }
        LogAction::Assert {
            since_seq,
            since_mark,
            max_errors,
            max_warnings,
            expect_pattern,
            forbid_pattern,
            corr,
            ..
        } => {
            let spec = LogAssertSpec {
                since_seq: *since_seq,
                since_mark: since_mark.clone(),
                max_errors: *max_errors,
                max_warnings: *max_warnings,
                expect_pattern: expect_pattern.clone(),
                forbid_pattern: forbid_pattern.clone(),
                corr_id: corr.clone(),
            };
            let res = evaluate_log_assert(&records, &marks, latest_seq, &spec);
            if !res.passed {
                return Err(CliErr::assertion_with_data(
                    format!("Log assertion failed: {}", res.reasons.join("; ")),
                    serde_json::to_value(res).unwrap_or_default(),
                ));
            }
            Ok(serde_json::to_value(res).unwrap_or_default())
        }
        _ => Err(CliErr::validation("This `claw log` subcommand requires `--attach auto`")),
    }
}

pub fn run_log_live(
    rpc: &RpcClient,
    action: &LogAction,
    project_hint: Option<&Path>,
) -> Result<serde_json::Value, CliErr> {
    match action {
        LogAction::Summary {
            since_seq,
            since_mark,
            top_k,
            file,
        } => {
            if let Some(f) = file {
                return run_log_offline_from_file(action, f, project_hint);
            }
            rpc.call(
                "engine.log_summary",
                serde_json::json!({
                    "since_seq": since_seq,
                    "since_mark": since_mark,
                    "top_k": top_k,
                }),
            )
            .map_err(CliErr::from_rpc)
        }
        LogAction::Query {
            since_seq,
            since_mark,
            min_level,
            category,
            search,
            code,
            corr,
            entity,
            no_collapse,
            limit,
            max_bytes,
            format,
            file,
        } => {
            if let Some(f) = file {
                return run_log_offline_from_file(action, f, project_hint);
            }
            let q = LogQuery {
                since_seq: *since_seq,
                since_mark: since_mark.clone(),
                min_level: parse_level_opt(min_level.as_deref())?,
                categories: parse_categories(category)?,
                search: search.clone(),
                code: code.clone(),
                corr_id: corr.clone(),
                entity_id: *entity,
                collapse: !*no_collapse,
                limit: *limit,
                max_bytes: *max_bytes,
            };
            let raw = rpc
                .call("engine.log_query", serde_json::to_value(&q).unwrap_or_default())
                .map_err(CliErr::from_rpc)?;
            let parsed: LogQueryResult = serde_json::from_value(raw).map_err(|e| {
                CliErr::internal(format!("Failed decoding engine.log_query result: {e}"))
            })?;
            Ok(format_query_result(&parsed, format))
        }
        LogAction::Context {
            seq,
            before,
            after,
            format,
            file,
        } => {
            if let Some(f) = file {
                return run_log_offline_from_file(action, f, project_hint);
            }
            let raw = rpc
                .call(
                    "engine.log_context",
                    serde_json::json!({ "seq": seq, "before": before, "after": after }),
                )
                .map_err(CliErr::from_rpc)?;
            let recs: Vec<LogRecord> = serde_json::from_value(raw["records"].clone()).unwrap_or_default();
            Ok(format_context_records(*seq, &recs, format))
        }
        LogAction::Mark { name } => rpc
            .call("engine.log_mark", serde_json::json!({ "name": name }))
            .map_err(CliErr::from_rpc),
        LogAction::Assert {
            since_seq,
            since_mark,
            max_errors,
            max_warnings,
            expect_pattern,
            forbid_pattern,
            corr,
            file,
        } => {
            if let Some(f) = file {
                return run_log_offline_from_file(action, f, project_hint);
            }
            let spec = LogAssertSpec {
                since_seq: *since_seq,
                since_mark: since_mark.clone(),
                max_errors: *max_errors,
                max_warnings: *max_warnings,
                expect_pattern: expect_pattern.clone(),
                forbid_pattern: forbid_pattern.clone(),
                corr_id: corr.clone(),
            };
            let raw = rpc
                .call("engine.log_assert", serde_json::to_value(&spec).unwrap_or_default())
                .map_err(CliErr::from_rpc)?;
            let res: LogAssertResult = serde_json::from_value(raw.clone())
                .map_err(|e| CliErr::internal(format!("Decode log_assert failed: {e}")))?;
            if !res.passed {
                return Err(CliErr::assertion_with_data(
                    format!("Log assertion failed: {}", res.reasons.join("; ")),
                    raw,
                ));
            }
            Ok(raw)
        }
        LogAction::Wait {
            pattern,
            min_level,
            since_seq,
            since_mark,
            timeout_ms,
            poll_ms,
        } => {
            let min_l = parse_level_opt(min_level.as_deref())?;
            let start = Instant::now();
            let timeout = Duration::from_millis((*timeout_ms).clamp(50, 120_000));
            let poll = Duration::from_millis((*poll_ms).clamp(20, 2000));
            let mut cursor = *since_seq;
            loop {
                let q = LogQuery {
                    since_seq: cursor,
                    since_mark: if cursor.is_some() { None } else { since_mark.clone() },
                    min_level: min_l,
                    search: Some(pattern.clone()),
                    collapse: false,
                    limit: 10,
                    max_bytes: 16384,
                    ..Default::default()
                };
                let raw = rpc
                    .call("engine.log_query", serde_json::to_value(&q).unwrap_or_default())
                    .map_err(CliErr::from_rpc)?;
                let res: LogQueryResult = serde_json::from_value(raw)
                    .map_err(|e| CliErr::internal(format!("Decode log_query failed: {e}")))?;
                if let Some(hit) = res.records.first() {
                    return Ok(serde_json::json!({
                        "matched": true,
                        "elapsed_ms": start.elapsed().as_millis() as u64,
                        "record": hit,
                    }));
                }
                cursor = Some(res.latest_seq);
                if start.elapsed() >= timeout {
                    return Err(CliErr::assertion_with_data(
                        format!("Timed out after {}ms waiting for log pattern '{pattern}'", timeout_ms),
                        serde_json::json!({ "matched": false, "latest_seq": res.latest_seq }),
                    ));
                }
                std::thread::sleep(poll);
            }
        }
        LogAction::Tail {
            limit,
            min_level,
            category,
            no_collapse,
            format,
            file,
        } => {
            if let Some(f) = file {
                return run_log_offline_from_file(action, f, project_hint);
            }
            let q = LogQuery {
                min_level: parse_level_opt(min_level.as_deref())?,
                categories: parse_categories(category)?,
                collapse: !*no_collapse,
                limit: 2000,
                max_bytes: 256 * 1024,
                ..Default::default()
            };
            let raw = rpc
                .call("engine.log_query", serde_json::to_value(&q).unwrap_or_default())
                .map_err(CliErr::from_rpc)?;
            let mut res: LogQueryResult = serde_json::from_value(raw)
                .map_err(|e| CliErr::internal(format!("Decode log_query failed: {e}")))?;
            if res.records.len() > *limit {
                let start = res.records.len() - *limit;
                res.records = res.records.split_off(start);
                res.returned = res.records.len();
            }
            Ok(format_query_result(&res, format))
        }
        LogAction::Level { level, category } => rpc
            .call(
                "engine.log_config",
                serde_json::json!({ "level": level, "category": category }),
            )
            .map_err(CliErr::from_rpc),
        LogAction::Clear => rpc
            .call("engine.log_config", serde_json::json!({ "clear": true }))
            .map_err(CliErr::from_rpc),
        LogAction::Export { out } => {
            let abs = resolve_cli_abs_path(out)?;
            rpc.call(
                "engine.log_config",
                serde_json::json!({ "export_path": abs.display().to_string() }),
            )
            .map_err(CliErr::from_rpc)
        }
    }
}

pub fn run_log_offline(
    action: &LogAction,
    project_hint: Option<&Path>,
) -> Result<serde_json::Value, CliErr> {
    let file_opt = match action {
        LogAction::Summary { file, .. }
        | LogAction::Query { file, .. }
        | LogAction::Context { file, .. }
        | LogAction::Assert { file, .. }
        | LogAction::Tail { file, .. } => file.as_deref(),
        _ => None,
    };
    if let Some(f) = file_opt {
        return run_log_offline_from_file(action, f, project_hint);
    }
    Err(CliErr::validation(
        "`claw log` requires either `--attach auto` (live) or `--file <path|latest>` (offline `.jsonl`)",
    ))
}

pub fn run_debug_live(rpc: &RpcClient, action: &DebugAction) -> Result<serde_json::Value, CliErr> {
    match action {
        DebugAction::Cvar {
            op,
            name,
            value,
            prefix,
        } => rpc
            .call(
                "engine.debug_cvar",
                serde_json::json!({
                    "op": op,
                    "name": name,
                    "value": value,
                    "prefix": prefix,
                }),
            )
            .map_err(CliErr::from_rpc),
        DebugAction::Exec { line } => rpc
            .call(
                "engine.debug_cvar",
                serde_json::json!({ "op": "exec", "line": line }),
            )
            .map_err(CliErr::from_rpc),
        DebugAction::Draw {
            op,
            a,
            b,
            radius,
            text,
            color,
            duration,
        } => {
            let op_lc = op.to_ascii_lowercase();
            if op_lc == "clear" || op_lc == "stats" {
                return rpc
                    .call("engine.debug_draw", serde_json::json!({ "op": op_lc }))
                    .map_err(CliErr::from_rpc);
            }
            let va = a
                .as_deref()
                .map(parse_cli_vec3)
                .transpose()?
                .unwrap_or([0.0, 0.0, 0.0]);
            let vb = b
                .as_deref()
                .map(parse_cli_vec3)
                .transpose()?
                .unwrap_or([0.0, 1.0, 0.0]);
            let prim = match op_lc.as_str() {
                "line" => engine_debug::DebugPrimitive::Line { start: va, end: vb },
                "arrow" => engine_debug::DebugPrimitive::Arrow {
                    start: va,
                    end: vb,
                    head_size: 0.18,
                },
                "ray" => engine_debug::DebugPrimitive::Ray {
                    origin: va,
                    dir: vb,
                    length: *radius,
                },
                "box" => engine_debug::DebugPrimitive::Box {
                    center: va,
                    half_extents: vb,
                },
                "sphere" => engine_debug::DebugPrimitive::Sphere {
                    center: va,
                    radius: *radius,
                    segments: 20,
                },
                "axes" => engine_debug::DebugPrimitive::Axes {
                    origin: va,
                    size: *radius,
                },
                "text" => engine_debug::DebugPrimitive::WorldText {
                    pos: va,
                    text: text.clone().unwrap_or_else(|| "DEBUG".into()),
                },
                other => {
                    return Err(CliErr::validation(format!(
                        "Unknown debug draw op '{other}' (expected line|arrow|ray|box|sphere|axes|text|clear|stats)"
                    )));
                }
            };
            let rgba = parse_rgba_csv(color);
            rpc.call(
                "engine.debug_draw",
                serde_json::json!({
                    "op": "push",
                    "primitive": prim,
                    "color": rgba,
                    "duration": duration,
                }),
            )
            .map_err(CliErr::from_rpc)
        }
        DebugAction::Profile { clear } => rpc
            .call(
                "engine.debug_profile",
                serde_json::json!({ "op": if *clear { "clear" } else { "stats" } }),
            )
            .map_err(CliErr::from_rpc),
        DebugAction::TraceExport { out, .. } => {
            let abs = resolve_cli_abs_path(out)?;
            rpc.call(
                "engine.debug_trace_export",
                serde_json::json!({ "out": abs.display().to_string() }),
            )
            .map_err(CliErr::from_rpc)
        }
        DebugAction::Bundle {
            since_seq,
            since_mark,
            out,
        } => {
            let abs = match out {
                Some(p) => Some(resolve_cli_abs_path(p)?.display().to_string()),
                None => None,
            };
            rpc.call(
                "engine.debug_bundle",
                serde_json::json!({
                    "since_seq": since_seq,
                    "since_mark": since_mark,
                    "out": abs,
                }),
            )
            .map_err(CliErr::from_rpc)
        }
    }
}

pub fn run_debug_offline(
    action: &DebugAction,
    scene: Option<&Path>,
    preset: Option<&str>,
) -> Result<serde_json::Value, CliErr> {
    match action {
        DebugAction::Cvar {
            op,
            name,
            prefix,
            ..
        } => {
            let reg = engine_debug::CVarRegistry::with_builtin_engine_cvars();
            match op.to_ascii_lowercase().as_str() {
                "list" => {
                    let items = reg.list(prefix.as_deref());
                    Ok(serde_json::json!({ "count": items.len(), "cvars": items }))
                }
                "get" => {
                    let n = name
                        .as_deref()
                        .ok_or_else(|| CliErr::validation("Missing --name for cvar get"))?;
                    let e = reg
                        .get(n)
                        .ok_or_else(|| CliErr::not_found(format!("Unknown CVar '{n}'")))?;
                    Ok(serde_json::to_value(e).unwrap_or_default())
                }
                _ => Err(CliErr::validation(
                    "Mutating CVars offline is a no-op; pass `--attach auto` to mutate a live instance",
                )),
            }
        }
        DebugAction::TraceExport { out, frames } => {
            let gpu = engine_gpu::context::GpuContext::new_headless()
                .map_err(|e| CliErr::internal(format!("GPU init failed: {e}")))?;
            let project = engine_vfs::ProjectContext::discover(scene).unwrap_or_else(|_| {
                engine_vfs::ProjectContext::open_dir(Path::new(".")).expect("cwd project")
            });
            let mut host = engine_runtime::host::EngineHost::new_with_project(
                &gpu.device,
                &gpu.queue,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                480,
                270,
                project,
                scene,
            );
            if scene.is_none() {
                if let Some(p) = preset {
                    if let Some(w) = engine_samples::builtin_world_by_name(p) {
                        host.state = engine_command::bus::EngineState::from_world(w);
                    }
                }
            }
            host.enter_play();
            host.pause_play();
            let n = (*frames).clamp(1, 240);
            for f in 1..=n {
                host.profiler.begin_frame(f as u64);
                host.step_sim(1, Some(1.0 / 60.0));
                host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
                host.profiler.end_frame();
            }
            let events = host
                .profiler
                .export_chrome_trace(out)
                .map_err(CliErr::internal)?;
            Ok(serde_json::json!({
                "out": out.display().to_string(),
                "frames": n,
                "events": events,
                "stats": host.profiler.stats(),
            }))
        }
        DebugAction::Bundle {
            since_seq,
            since_mark,
            out,
        } => {
            let gpu = engine_gpu::context::GpuContext::new_headless()
                .map_err(|e| CliErr::internal(format!("GPU init failed: {e}")))?;
            let project = engine_vfs::ProjectContext::discover(scene).unwrap_or_else(|_| {
                engine_vfs::ProjectContext::open_dir(Path::new(".")).expect("cwd project")
            });
            let host = engine_runtime::host::EngineHost::new_with_project(
                &gpu.device,
                &gpu.queue,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                480,
                270,
                project,
                scene,
            );
            let bundle = host.build_debug_bundle_json(*since_seq, since_mark.as_deref());
            if let Some(p) = out {
                let txt = serde_json::to_string_pretty(&bundle)
                    .map_err(|e| CliErr::internal(e.to_string()))?;
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                std::fs::write(p, txt).map_err(|e| CliErr::internal(e.to_string()))?;
            }
            Ok(bundle)
        }
        _ => Err(CliErr::validation(
            "This `claw debug` subcommand requires `--attach auto` (offline subcommands: `cvar list/get`, `trace-export`, `bundle`)",
        )),
    }
}

#[allow(dead_code)]
fn _keep_collapsed_import(_: Option<CollapsedLogRecord>) {}
