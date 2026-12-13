//! Unified structured logging hub (`LogHub`) designed for both Studio UI and Coding Agents.
//!
//! Features:
//! - Installs as the global `log::Log` dispatcher so all 29 crates' `log::*` macros flow here automatically.
//! - 4096-entry in-memory ring buffer with monotonic `seq`, `frame`, `sim_time`, `category`, `code`, `location`, `entity_id`, `corr_id`, and `fields`.
//! - Thread-local RAII `CorrIdGuard` for automatic RPC/Command causal correlation (`corr_id`).
//! - Named bookmarks (`mark`) + `--since-seq` / `--since-mark` incremental cursor queries.
//! - Consecutive/windowed deduplication (`collapse`) + `--max-bytes` token-budget protection.
//! - `summary` triage digest, `context(seq, before, after)` causal neighborhood, and `assert` machine verification.
//! - Automatic Luau `file:line` stack parser and stable diagnostic error code classification.
//! - Optional rotating `.jsonl` file sink (`4 MiB × 3`) + 100% isomorphic offline `.jsonl` query engine.

use engine_core::time::Instant;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub const DEFAULT_RING_CAPACITY: usize = 4096;
pub const DEFAULT_ROTATE_MAX_BYTES: u64 = 4 * 1024 * 1024;
pub const DEFAULT_ROTATE_KEEP_FILES: usize = 3;

/// Severity level ordered `Trace < Debug < Info < Warn < Error`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum LogLevel {
    Trace = 0,
    Debug = 1,
    #[default]
    Info = 2,
    Warn = 3,
    Error = 4,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Trace => "TRC",
            Self::Debug => "DBG",
            Self::Info => "INF",
            Self::Warn => "WRN",
            Self::Error => "ERR",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "trace" | "trc" => Some(Self::Trace),
            "debug" | "dbg" => Some(Self::Debug),
            "info" | "inf" => Some(Self::Info),
            "warn" | "warning" | "wrn" => Some(Self::Warn),
            "error" | "err" => Some(Self::Error),
            _ => None,
        }
    }

    pub fn from_log_crate(l: log::Level) -> Self {
        match l {
            log::Level::Trace => Self::Trace,
            log::Level::Debug => Self::Debug,
            log::Level::Info => Self::Info,
            log::Level::Warn => Self::Warn,
            log::Level::Error => Self::Error,
        }
    }

    pub fn to_log_filter(self) -> log::LevelFilter {
        match self {
            Self::Trace => log::LevelFilter::Trace,
            Self::Debug => log::LevelFilter::Debug,
            Self::Info => log::LevelFilter::Info,
            Self::Warn => log::LevelFilter::Warn,
            Self::Error => log::LevelFilter::Error,
        }
    }
}

/// Engine subsystem category automatically inferred from Rust module target or explicitly passed.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum LogCategory {
    #[default]
    Engine,
    Render,
    Physics,
    Volume,
    Audio,
    Input,
    Gameplay,
    Script,
    Gas,
    Scene,
    Assets,
    Ui,
    Vfs,
    Rpc,
    Editor,
    Game,
}

impl LogCategory {
    pub const ALL: [LogCategory; 16] = [
        Self::Engine, Self::Render, Self::Physics, Self::Volume, Self::Audio, Self::Input,
        Self::Gameplay, Self::Script, Self::Gas, Self::Scene, Self::Assets, Self::Ui,
        Self::Vfs, Self::Rpc, Self::Editor, Self::Game,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Engine => "engine",
            Self::Render => "render",
            Self::Physics => "physics",
            Self::Volume => "volume",
            Self::Audio => "audio",
            Self::Input => "input",
            Self::Gameplay => "gameplay",
            Self::Script => "script",
            Self::Gas => "gas",
            Self::Scene => "scene",
            Self::Assets => "assets",
            Self::Ui => "ui",
            Self::Vfs => "vfs",
            Self::Rpc => "rpc",
            Self::Editor => "editor",
            Self::Game => "game",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "engine" | "core" | "runtime" => Some(Self::Engine),
            "render" | "gpu" | "wgpu" | "splat" => Some(Self::Render),
            "physics" | "mpm" | "destruct" | "chemistry" => Some(Self::Physics),
            "volume" | "smolder" => Some(Self::Volume),
            "audio" | "wwise" => Some(Self::Audio),
            "input" => Some(Self::Input),
            "gameplay" | "kcc" | "nav" | "trigger" => Some(Self::Gameplay),
            "script" | "luau" => Some(Self::Script),
            "gas" | "ability" => Some(Self::Gas),
            "scene" | "ecs" | "terrain" | "pcg" | "anim" => Some(Self::Scene),
            "assets" | "asset" => Some(Self::Assets),
            "ui" | "hud" => Some(Self::Ui),
            "vfs" | "pak" => Some(Self::Vfs),
            "rpc" | "ipc" | "cli" => Some(Self::Rpc),
            "editor" | "studio" => Some(Self::Editor),
            "game" | "user" => Some(Self::Game),
            _ => None,
        }
    }

    pub fn from_rust_target(target: &str) -> Self {
        let t = target.to_ascii_lowercase();
        if t.contains("engine_render") || t.contains("engine_gpu") || t.contains("wgpu") || t.contains("engine_splat") {
            Self::Render
        } else if t.contains("engine_physics") || t.contains("mpm") || t.contains("engine_destruct") || t.contains("engine_chemistry") {
            Self::Physics
        } else if t.contains("engine_volume") {
            Self::Volume
        } else if t.contains("engine_audio") {
            Self::Audio
        } else if t.contains("engine_input") {
            Self::Input
        } else if t.contains("engine_gameplay") {
            Self::Gameplay
        } else if t.contains("engine_script") {
            Self::Script
        } else if t.contains("engine_gas") {
            Self::Gas
        } else if t.contains("engine_assets") {
            Self::Assets
        } else if t.contains("engine_ui") {
            Self::Ui
        } else if t.contains("engine_vfs") {
            Self::Vfs
        } else if t.contains("rpc") || t.contains("ipc") {
            Self::Rpc
        } else if t.contains("engine_editor") || t.contains("splax_studio") {
            Self::Editor
        } else if t.contains("engine_scene") || t.contains("engine_ecs") || t.contains("engine_terrain") || t.contains("engine_anim") || t.contains("engine_pcg") {
            Self::Scene
        } else {
            Self::Engine
        }
    }
}

/// Source code location extracted from Rust `log::Record` or parsed from Luau error tracebacks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LogLocation {
    pub file: String,
    pub line: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col: Option<u32>,
}

/// Canonical machine-readable log record stored in `LogHub` and `.jsonl` log files.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LogRecord {
    pub seq: u64,
    pub ts_ms: u64,
    pub frame: u64,
    pub sim_time: f32,
    pub level: LogLevel,
    pub category: LogCategory,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub source: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<LogLocation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corr_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<serde_json::Value>,
}

impl LogRecord {
    /// Ultra-compact single-line representation optimized for Coding Agent context budgets.
    pub fn format_compact(&self, repeat_count: u64) -> String {
        let mut s = format!("#{} [{}][{}]", self.seq, self.level.short_tag(), self.category.as_str());
        if let Some(ref code) = self.code {
            s.push_str(&format!("[{code}]"));
        }
        if let Some(ref loc) = self.location {
            s.push_str(&format!(" {}:{}", loc.file, loc.line));
        } else if !self.source.is_empty() {
            s.push_str(&format!(" {}", self.source));
        }
        let mut meta = Vec::new();
        if let Some(eid) = self.entity_id {
            meta.push(format!("e={eid}"));
        }
        if let Some(ref cid) = self.corr_id {
            meta.push(format!("corr={cid}"));
        }
        if repeat_count > 1 {
            meta.push(format!("x{repeat_count}"));
        }
        if !meta.is_empty() {
            s.push_str(&format!(" ({})", meta.join(" ")));
        }
        s.push(' ');
        s.push_str(&self.message);
        s
    }
}

/// Deduplicated/collapsed log entry returned to Coding Agents to eliminate 60fps log spam.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CollapsedLogRecord {
    #[serde(flatten)]
    pub record: LogRecord,
    pub count: u64,
    pub first_seq: u64,
    pub last_seq: u64,
    pub first_frame: u64,
    pub last_frame: u64,
}

/// Filter parameters for `LogHub::query` and offline `.jsonl` analysis.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct LogQuery {
    #[serde(default)]
    pub since_seq: Option<u64>,
    #[serde(default)]
    pub since_mark: Option<String>,
    #[serde(default)]
    pub min_level: Option<LogLevel>,
    #[serde(default)]
    pub categories: Vec<LogCategory>,
    #[serde(default)]
    pub search: Option<String>,
    #[serde(default)]
    pub code: Option<String>,
    #[serde(default)]
    pub corr_id: Option<String>,
    #[serde(default)]
    pub entity_id: Option<u64>,
    #[serde(default = "default_true")]
    pub collapse: bool,
    #[serde(default = "default_query_limit")]
    pub limit: usize,
    #[serde(default = "default_max_bytes")]
    pub max_bytes: usize,
}

fn default_true() -> bool {
    true
}
fn default_query_limit() -> usize {
    100
}
fn default_max_bytes() -> usize {
    32 * 1024
}

/// Structured query response with explicit pagination and token-budget truncation signals.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LogQueryResult {
    pub latest_seq: u64,
    pub total_matched: usize,
    pub returned: usize,
    pub truncated: bool,
    pub omitted: usize,
    pub next_since_seq: u64,
    pub records: Vec<CollapsedLogRecord>,
}

/// Ultra-compact triage digest (< 300 tokens) designed as a Coding Agent's first diagnostic call.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LogSummary {
    pub latest_seq: u64,
    pub since_seq: u64,
    pub total_records: usize,
    pub counts_by_level: BTreeMap<String, usize>,
    pub counts_by_category: BTreeMap<String, usize>,
    pub top_errors: Vec<CollapsedLogRecord>,
    pub top_warnings: Vec<CollapsedLogRecord>,
    pub marks: BTreeMap<String, u64>,
}

/// Machine assertion specification (`splax log assert` / `engine.log_assert`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct LogAssertSpec {
    #[serde(default)]
    pub since_seq: Option<u64>,
    #[serde(default)]
    pub since_mark: Option<String>,
    #[serde(default)]
    pub max_errors: Option<usize>,
    #[serde(default)]
    pub max_warnings: Option<usize>,
    #[serde(default)]
    pub expect_pattern: Option<String>,
    #[serde(default)]
    pub forbid_pattern: Option<String>,
    #[serde(default)]
    pub corr_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct LogAssertResult {
    pub passed: bool,
    pub latest_seq: u64,
    pub error_count: usize,
    pub warning_count: usize,
    pub reasons: Vec<String>,
    pub offending: Vec<CollapsedLogRecord>,
}

/// Thread-local correlation context so every Rust/Luau log emitted during a single RPC or Command
/// automatically carries `corr_id` (and optionally `entity_id`).
#[derive(Default)]
struct ThreadCorrCtx {
    corr_stack: Vec<String>,
    entity_stack: Vec<u64>,
}

thread_local! {
    static THREAD_CORR: RefCell<ThreadCorrCtx> = RefCell::new(ThreadCorrCtx::default());
}

/// RAII guard binding `corr_id` to the current thread for causal log tracking.
pub struct CorrIdGuard {
    active: bool,
}

impl CorrIdGuard {
    pub fn enter(corr_id: impl Into<String>) -> Self {
        let id = corr_id.into();
        if id.is_empty() {
            return Self { active: false };
        }
        THREAD_CORR.with(|c| c.borrow_mut().corr_stack.push(id));
        Self { active: true }
    }
}

impl Drop for CorrIdGuard {
    fn drop(&mut self) {
        if self.active {
            THREAD_CORR.with(|c| {
                let _ = c.borrow_mut().corr_stack.pop();
            });
        }
    }
}

pub fn current_corr_id() -> Option<String> {
    THREAD_CORR.with(|c| c.borrow().corr_stack.last().cloned())
}

pub fn push_entity_context(entity_id: u64) {
    THREAD_CORR.with(|c| c.borrow_mut().entity_stack.push(entity_id));
}

pub fn pop_entity_context() {
    THREAD_CORR.with(|c| {
        let _ = c.borrow_mut().entity_stack.pop();
    });
}

pub fn current_entity_id() -> Option<u64> {
    THREAD_CORR.with(|c| c.borrow().entity_stack.last().copied())
}

/// Parse Luau traceback / runtime error messages to extract the first `file:line` location
/// (e.g. `"runtime error: scripts/hero.luau:42: attempt to index nil"` -> `LogLocation { file: "scripts/hero.luau", line: 42 }`).
pub fn extract_luau_location(message: &str) -> Option<LogLocation> {
    for token in message.split(|c: char| c.is_whitespace() || c == '\'' || c == '"' || c == '(' || c == ')') {
        let cleaned = token.trim_matches(|c: char| c == ':' || c == ',' || c == ';');
        // Match `<path>:<line>` where path contains `.luau` or `.lua` or looks like a script module name
        let mut parts = cleaned.split(':');
        let Some(file_part) = parts.next() else {
            continue;
        };
        let Some(line_part) = parts.next() else {
            continue;
        };
        if let Ok(line) = line_part.parse::<u32>() {
            if line > 0
                && !file_part.is_empty()
                && !file_part.eq_ignore_ascii_case("error")
                && !file_part.eq_ignore_ascii_case("line")
                && (file_part.ends_with(".luau")
                    || file_part.ends_with(".lua")
                    || file_part.contains('/')
                    || file_part.contains('_'))
            {
                let normalized = if file_part.ends_with(".luau") || file_part.ends_with(".lua") {
                    file_part.to_string()
                } else {
                    format!("{file_part}.luau")
                };
                return Some(LogLocation {
                    file: normalized,
                    line,
                    col: None,
                });
            }
        }
    }
    None
}

/// Classify a diagnostic error code automatically from category + message when none was explicitly supplied.
pub fn infer_diagnostic_code(level: LogLevel, category: LogCategory, message: &str) -> Option<String> {
    if level < LogLevel::Warn {
        return None;
    }
    let m = message.to_ascii_lowercase();
    if m.contains("budget exceeded") || m.contains("interrupt") {
        return Some("LUAU_BUDGET_EXCEEDED".into());
    }
    if m.contains("syntax error") {
        return Some("LUAU_SYNTAX_ERR".into());
    }
    if m.contains("assert") && category == LogCategory::Script {
        return Some("LUAU_ASSERT_FAILED".into());
    }
    if category == LogCategory::Script && level == LogLevel::Error {
        return Some("LUAU_RUNTIME_ERR".into());
    }
    if category == LogCategory::Gas && (m.contains("cannot activate") || m.contains("failed")) {
        return Some("GAS_ACTIVATION_FAILED".into());
    }
    if category == LogCategory::Vfs && (m.contains("not found") || m.contains("escape")) {
        return Some("VFS_NOT_FOUND".into());
    }
    if category == LogCategory::Assets && (m.contains("decode") || m.contains("invalid") || m.contains("failed")) {
        return Some("ASSET_DECODE_ERR".into());
    }
    if category == LogCategory::Input && m.contains("validation") {
        return Some("INPUT_ASSET_INVALID".into());
    }
    if category == LogCategory::Audio && m.contains("bank") {
        return Some("AUDIO_BANK_MISSING".into());
    }
    if category == LogCategory::Rpc && m.contains("invalid") {
        return Some("RPC_INVALID_PARAMS".into());
    }
    None
}

struct RotatingFileSink {
    path: PathBuf,
    max_bytes: u64,
    keep_files: usize,
    written_bytes: u64,
    file: Option<BufWriter<File>>,
    pending_lines: u32,
    last_flush: Instant,
}

impl RotatingFileSink {
    const BUF_CAPACITY: usize = 16 * 1024;
    const FLUSH_INTERVAL_LINES: u32 = 32;
    const FLUSH_INTERVAL_MS: u128 = 250;

    #[cfg(not(target_arch = "wasm32"))]
    fn open(path: PathBuf, max_bytes: u64, keep_files: usize) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating log dir '{}': {e}", parent.display()))?;
            }
        }
        let existing_len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("Failed opening log file '{}': {e}", path.display()))?;
        Ok(Self {
            path,
            max_bytes: max_bytes.max(64 * 1024),
            keep_files: keep_files.clamp(1, 10),
            written_bytes: existing_len,
            file: Some(BufWriter::with_capacity(Self::BUF_CAPACITY, file)),
            pending_lines: 0,
            last_flush: Instant::now(),
        })
    }

    fn flush(&mut self) {
        if let Some(ref mut f) = self.file {
            let _ = f.flush();
        }
        self.pending_lines = 0;
        self.last_flush = Instant::now();
    }

    fn rotate(&mut self) {
        self.flush();
        self.file = None;
        for idx in (1..=self.keep_files).rev() {
            let src = if idx == 1 {
                self.path.clone()
            } else {
                rotated_path(&self.path, idx - 1)
            };
            let dst = rotated_path(&self.path, idx);
            if src.exists() {
                let _ = std::fs::remove_file(&dst);
                let _ = std::fs::rename(&src, &dst);
            }
        }
        self.written_bytes = 0;
        self.file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)
            .ok()
            .map(|f| BufWriter::with_capacity(Self::BUF_CAPACITY, f));
        self.pending_lines = 0;
        self.last_flush = Instant::now();
    }

    fn write_record(&mut self, rec: &LogRecord) {
        if let Ok(line) = serde_json::to_string(rec) {
            let need = (line.len() + 1) as u64;
            if self.written_bytes + need > self.max_bytes {
                self.rotate();
            }
            if let Some(ref mut f) = self.file {
                if writeln!(f, "{line}").is_ok() {
                    self.written_bytes += need;
                    self.pending_lines = self.pending_lines.saturating_add(1);
                    let must_flush = rec.level >= LogLevel::Error
                        || rec.code.as_deref() == Some("SESSION_START")
                        || self.pending_lines >= Self::FLUSH_INTERVAL_LINES
                        || self.last_flush.elapsed().as_millis() >= Self::FLUSH_INTERVAL_MS;
                    if must_flush {
                        let _ = f.flush();
                        self.pending_lines = 0;
                        self.last_flush = Instant::now();
                    }
                }
            }
        }
    }
}

impl Drop for RotatingFileSink {
    fn drop(&mut self) {
        self.flush();
    }
}

fn rotated_path(base: &Path, index: usize) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(format!(".{index}"));
    PathBuf::from(os)
}

struct LogHubInner {
    capacity: usize,
    ring: VecDeque<LogRecord>,
    ring_errors: u64,
    ring_warns: u64,
    min_level: LogLevel,
    category_levels: HashMap<LogCategory, LogLevel>,
    marks: BTreeMap<String, u64>,
    stderr_enabled: bool,
    stderr_level: LogLevel,
    console_sink: Option<fn(LogLevel, &str)>,
    file_sink: Option<RotatingFileSink>,
    frame: u64,
    sim_time: f32,
}

impl LogHubInner {
    fn recompute_effective_min_level(&self) -> u8 {
        self.category_levels
            .values()
            .copied()
            .fold(self.min_level, std::cmp::min) as u8
    }
}

/// Process-wide unified structured logging hub.
pub struct LogHub {
    start: Instant,
    next_seq: AtomicU64,
    effective_min_level: AtomicU8,
    error_count: AtomicU64,
    warn_count: AtomicU64,
    total_count: AtomicU64,
    inner: Mutex<LogHubInner>,
}

impl LogHub {
    pub fn new(capacity: usize) -> Self {
        Self {
            start: Instant::now(),
            next_seq: AtomicU64::new(1),
            effective_min_level: AtomicU8::new(LogLevel::Info as u8),
            error_count: AtomicU64::new(0),
            warn_count: AtomicU64::new(0),
            total_count: AtomicU64::new(0),
            inner: Mutex::new(LogHubInner {
                capacity: capacity.max(64),
                ring: VecDeque::with_capacity(capacity.min(4096)),
                ring_errors: 0,
                ring_warns: 0,
                min_level: LogLevel::Info,
                category_levels: HashMap::new(),
                marks: BTreeMap::new(),
                stderr_enabled: true,
                stderr_level: LogLevel::Warn,
                console_sink: None,
                file_sink: None,
                frame: 0,
                sim_time: 0.0,
            }),
        }
    }

    pub fn set_frame_context(&self, frame: u64, sim_time: f32) {
        if let Ok(mut g) = self.inner.lock() {
            g.frame = frame;
            g.sim_time = sim_time;
        }
    }

    pub fn set_min_level(&self, level: LogLevel) {
        if let Ok(mut g) = self.inner.lock() {
            g.min_level = level;
            let eff = g.recompute_effective_min_level();
            self.effective_min_level.store(eff, Ordering::Relaxed);
        }
        log::set_max_level(LogLevel::Trace.to_log_filter());
    }

    pub fn min_level(&self) -> LogLevel {
        self.inner.lock().map(|g| g.min_level).unwrap_or(LogLevel::Info)
    }

    /// Lock-free effective minimum `LogLevel as u8` across global and per-category overrides.
    pub fn effective_min_level(&self) -> u8 {
        self.effective_min_level.load(Ordering::Relaxed)
    }

    pub fn set_category_level(&self, category: LogCategory, level: Option<LogLevel>) {
        if let Ok(mut g) = self.inner.lock() {
            if let Some(l) = level {
                g.category_levels.insert(category, l);
            } else {
                g.category_levels.remove(&category);
            }
            let eff = g.recompute_effective_min_level();
            self.effective_min_level.store(eff, Ordering::Relaxed);
        }
    }

    pub fn set_stderr_config(&self, enabled: bool, min_level: LogLevel) {
        if let Ok(mut g) = self.inner.lock() {
            g.stderr_enabled = enabled;
            g.stderr_level = min_level;
        }
    }

    /// Optional platform console sink (e.g. browser `console.*` on WebAssembly or `logcat`/`os_log` on mobile).
    pub fn set_console_sink(&self, sink: Option<fn(LogLevel, &str)>) {
        if let Ok(mut g) = self.inner.lock() {
            g.console_sink = sink;
        }
    }

    /// Attach or replace the rotating `.jsonl` file sink (e.g. `user://logs/splax.jsonl`).
    pub fn enable_file_sink(
        &self,
        path: PathBuf,
        max_bytes: u64,
        keep_files: usize,
        session_meta: Option<serde_json::Value>,
    ) -> Result<(), String> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (path, max_bytes, keep_files, session_meta);
            return Err("Rotating file sink is unavailable on WebAssembly".to_string());
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let sink = RotatingFileSink::open(path.clone(), max_bytes, keep_files)?;
            if let Ok(mut g) = self.inner.lock() {
                g.file_sink = Some(sink);
            }
            self.push_structured(
                LogLevel::Info,
                LogCategory::Engine,
                Some("SESSION_START".into()),
                "engine_debug",
                format!("Log session started -> {}", path.display()),
                None,
                None,
                session_meta,
            );
            Ok(())
        }
    }

    pub fn disable_file_sink(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.file_sink = None;
        }
    }

    pub fn flush_file_sink(&self) {
        if let Ok(mut g) = self.inner.lock() {
            if let Some(ref mut sink) = g.file_sink {
                sink.flush();
            }
        }
    }

    pub fn file_sink_path(&self) -> Option<PathBuf> {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.file_sink.as_ref().map(|s| s.path.clone()))
    }

    pub fn latest_seq(&self) -> u64 {
        self.next_seq.load(Ordering::Relaxed).saturating_sub(1)
    }

    /// Lock-free count of `Error` records currently retained in the ring buffer.
    pub fn error_count(&self) -> u64 {
        self.error_count.load(Ordering::Relaxed)
    }

    /// Lock-free count of `Warn` records currently retained in the ring buffer.
    pub fn warn_count(&self) -> u64 {
        self.warn_count.load(Ordering::Relaxed)
    }

    /// Lock-free count of total records currently retained in the ring buffer.
    pub fn total_count(&self) -> u64 {
        self.total_count.load(Ordering::Relaxed)
    }

    /// Place a named cursor bookmark at the current `latest_seq` (for Coding Agent incremental queries).
    pub fn set_mark(&self, name: impl Into<String>) -> u64 {
        let seq = self.latest_seq();
        if let Ok(mut g) = self.inner.lock() {
            g.marks.insert(name.into(), seq);
        }
        seq
    }

    pub fn get_mark(&self, name: &str) -> Option<u64> {
        self.inner.lock().ok().and_then(|g| g.marks.get(name).copied())
    }

    pub fn marks_snapshot(&self) -> BTreeMap<String, u64> {
        self.inner.lock().map(|g| g.marks.clone()).unwrap_or_default()
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.ring.clear();
            g.ring_errors = 0;
            g.ring_warns = 0;
            self.error_count.store(0, Ordering::Relaxed);
            self.warn_count.store(0, Ordering::Relaxed);
            self.total_count.store(0, Ordering::Relaxed);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_structured(
        &self,
        level: LogLevel,
        category: LogCategory,
        code: Option<String>,
        source: impl Into<String>,
        message: impl Into<String>,
        location: Option<LogLocation>,
        entity_id: Option<u64>,
        fields: Option<serde_json::Value>,
    ) -> u64 {
        // Lock-free fast-reject when below effective minimum level across global + category overrides.
        if (level as u8) < self.effective_min_level.load(Ordering::Relaxed) {
            return self.latest_seq();
        }
        let source = source.into();
        let message = message.into();
        let effective_entity = entity_id.or_else(current_entity_id);
        let corr_id = current_corr_id();
        let effective_code = code.or_else(|| infer_diagnostic_code(level, category, &message));
        let effective_loc = location.or_else(|| {
            if category == LogCategory::Script || category == LogCategory::Gas {
                extract_luau_location(&message)
            } else {
                None
            }
        });

        let mut g = match self.inner.lock() {
            Ok(lock) => lock,
            Err(poisoned) => poisoned.into_inner(),
        };
        let threshold = g.category_levels.get(&category).copied().unwrap_or(g.min_level);
        if level < threshold {
            return self.latest_seq();
        }
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let ts_ms = self.start.elapsed().as_millis() as u64;
        let rec = LogRecord {
            seq,
            ts_ms,
            frame: g.frame,
            sim_time: g.sim_time,
            level,
            category,
            code: effective_code,
            source,
            message,
            location: effective_loc,
            entity_id: effective_entity,
            corr_id,
            fields,
        };

        if let Some(cb) = g.console_sink {
            cb(level, &rec.format_compact(1));
        } else if g.stderr_enabled && level >= g.stderr_level {
            let _ = writeln!(std::io::stderr(), "{}", rec.format_compact(1));
        }
        if let Some(ref mut sink) = g.file_sink {
            sink.write_record(&rec);
        }
        if g.ring.len() >= g.capacity {
            if let Some(evicted) = g.ring.pop_front() {
                match evicted.level {
                    LogLevel::Error => g.ring_errors = g.ring_errors.saturating_sub(1),
                    LogLevel::Warn => g.ring_warns = g.ring_warns.saturating_sub(1),
                    _ => {}
                }
            }
        }
        match rec.level {
            LogLevel::Error => g.ring_errors = g.ring_errors.saturating_add(1),
            LogLevel::Warn => g.ring_warns = g.ring_warns.saturating_add(1),
            _ => {}
        }
        g.ring.push_back(rec);
        self.error_count.store(g.ring_errors, Ordering::Relaxed);
        self.warn_count.store(g.ring_warns, Ordering::Relaxed);
        self.total_count.store(g.ring.len() as u64, Ordering::Relaxed);
        seq
    }

    pub fn snapshot_all(&self) -> Vec<LogRecord> {
        self.inner
            .lock()
            .map(|g| g.ring.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn query(&self, q: &LogQuery) -> LogQueryResult {
        let (records, marks, latest_seq) = {
            let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            (
                g.ring.iter().cloned().collect::<Vec<_>>(),
                g.marks.clone(),
                self.latest_seq(),
            )
        };
        execute_log_query(&records, &marks, latest_seq, q)
    }

    pub fn summary(&self, since_seq: Option<u64>, since_mark: Option<&str>, top_k: usize) -> LogSummary {
        let (records, marks, latest_seq) = {
            let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            (
                g.ring.iter().cloned().collect::<Vec<_>>(),
                g.marks.clone(),
                self.latest_seq(),
            )
        };
        build_log_summary(&records, &marks, latest_seq, since_seq, since_mark, top_k)
    }

    pub fn context_around(&self, target_seq: u64, before: usize, after: usize) -> Vec<LogRecord> {
        let records = self.snapshot_all();
        extract_log_context(&records, target_seq, before, after)
    }

    pub fn assert_logs(&self, spec: &LogAssertSpec) -> LogAssertResult {
        let (records, marks, latest_seq) = {
            let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            (
                g.ring.iter().cloned().collect::<Vec<_>>(),
                g.marks.clone(),
                self.latest_seq(),
            )
        };
        evaluate_log_assert(&records, &marks, latest_seq, spec)
    }

    /// Export all in-memory records to a `.jsonl` file (one JSON `LogRecord` per line).
    pub fn export_jsonl(&self, path: &Path) -> Result<usize, String> {
        let records = self.snapshot_all();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating dir '{}': {e}", parent.display()))?;
            }
        }
        let mut f = File::create(path)
            .map_err(|e| format!("Failed creating '{}': {e}", path.display()))?;
        for r in &records {
            let line = serde_json::to_string(r).map_err(|e| e.to_string())?;
            writeln!(f, "{line}").map_err(|e| e.to_string())?;
        }
        Ok(records.len())
    }
}

// ── Shared Pure Query / Summary / Context / Assert Engine (Live & Offline `.jsonl` 100% Isomorphic) ──

pub fn load_jsonl_records(path: &Path) -> Result<Vec<LogRecord>, String> {
    let f = File::open(path)
        .map_err(|e| format!("Failed opening log file '{}': {e}", path.display()))?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines() {
        let Ok(l) = line else { continue };
        let trimmed = l.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<LogRecord>(trimmed) {
            out.push(rec);
        }
    }
    Ok(out)
}

fn resolve_since_seq(
    since_seq: Option<u64>,
    since_mark: Option<&str>,
    marks: &BTreeMap<String, u64>,
) -> u64 {
    let from_mark = since_mark.and_then(|m| marks.get(m).copied()).unwrap_or(0);
    since_seq.unwrap_or(0).max(from_mark)
}

fn collapse_records(records: &[LogRecord]) -> Vec<CollapsedLogRecord> {
    let mut out: Vec<CollapsedLogRecord> = Vec::new();
    let mut key_to_idx: HashMap<(LogLevel, LogCategory, Option<String>, String, String), usize> =
        HashMap::new();
    for r in records {
        let key = (
            r.level,
            r.category,
            r.code.clone(),
            r.source.clone(),
            r.message.clone(),
        );
        if let Some(&idx) = key_to_idx.get(&key) {
            let entry = &mut out[idx];
            entry.count += 1;
            entry.last_seq = r.seq;
            entry.last_frame = r.frame;
            entry.record.seq = r.seq;
            entry.record.ts_ms = r.ts_ms;
            entry.record.frame = r.frame;
            entry.record.sim_time = r.sim_time;
        } else {
            let idx = out.len();
            key_to_idx.insert(key, idx);
            out.push(CollapsedLogRecord {
                first_seq: r.seq,
                last_seq: r.seq,
                first_frame: r.frame,
                last_frame: r.frame,
                count: 1,
                record: r.clone(),
            });
        }
    }
    out
}

pub fn execute_log_query(
    all: &[LogRecord],
    marks: &BTreeMap<String, u64>,
    latest_seq: u64,
    q: &LogQuery,
) -> LogQueryResult {
    let floor_seq = resolve_since_seq(q.since_seq, q.since_mark.as_deref(), marks);
    let search_lc = q
        .search
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let code_lc = q
        .code
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let filtered: Vec<LogRecord> = all
        .iter()
        .filter(|r| {
            if r.seq <= floor_seq {
                return false;
            }
            if let Some(min_l) = q.min_level {
                if r.level < min_l {
                    return false;
                }
            }
            if !q.categories.is_empty() && !q.categories.contains(&r.category) {
                return false;
            }
            if let Some(eid) = q.entity_id {
                if r.entity_id != Some(eid) {
                    return false;
                }
            }
            if let Some(ref cid) = q.corr_id {
                if r.corr_id.as_deref() != Some(cid.as_str()) {
                    return false;
                }
            }
            if let Some(ref cd) = code_lc {
                let matches_code = r
                    .code
                    .as_deref()
                    .map(|c| c.to_ascii_lowercase().contains(cd))
                    .unwrap_or(false);
                if !matches_code {
                    return false;
                }
            }
            if let Some(ref needle) = search_lc {
                let in_msg = r.message.to_ascii_lowercase().contains(needle);
                let in_src = r.source.to_ascii_lowercase().contains(needle);
                let in_code = r
                    .code
                    .as_deref()
                    .map(|c| c.to_ascii_lowercase().contains(needle))
                    .unwrap_or(false);
                if !in_msg && !in_src && !in_code {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();

    let grouped: Vec<CollapsedLogRecord> = if q.collapse {
        collapse_records(&filtered)
    } else {
        filtered
            .into_iter()
            .map(|r| CollapsedLogRecord {
                first_seq: r.seq,
                last_seq: r.seq,
                first_frame: r.frame,
                last_frame: r.frame,
                count: 1,
                record: r,
            })
            .collect()
    };

    let total_matched = grouped.len();
    let limit = q.limit.clamp(1, 2000);
    let max_bytes = q.max_bytes.clamp(512, 1024 * 1024);

    let mut returned_records = Vec::new();
    let mut used_bytes = 0usize;
    let mut truncated = false;
    for rec in grouped {
        if returned_records.len() >= limit {
            truncated = true;
            break;
        }
        let est = serde_json::to_string(&rec).map(|s| s.len() + 2).unwrap_or(128);
        if !returned_records.is_empty() && used_bytes + est > max_bytes {
            truncated = true;
            break;
        }
        used_bytes += est;
        returned_records.push(rec);
    }

    let returned = returned_records.len();
    let omitted = total_matched.saturating_sub(returned);
    let next_since_seq = returned_records
        .last()
        .map(|r| r.last_seq)
        .unwrap_or(latest_seq);

    LogQueryResult {
        latest_seq,
        total_matched,
        returned,
        truncated,
        omitted,
        next_since_seq,
        records: returned_records,
    }
}

pub fn build_log_summary(
    all: &[LogRecord],
    marks: &BTreeMap<String, u64>,
    latest_seq: u64,
    since_seq: Option<u64>,
    since_mark: Option<&str>,
    top_k: usize,
) -> LogSummary {
    let floor_seq = resolve_since_seq(since_seq, since_mark, marks);
    let slice: Vec<LogRecord> = all.iter().filter(|r| r.seq > floor_seq).cloned().collect();
    let mut counts_by_level: BTreeMap<String, usize> = BTreeMap::new();
    let mut counts_by_category: BTreeMap<String, usize> = BTreeMap::new();
    let mut errs = Vec::new();
    let mut warns = Vec::new();
    for r in &slice {
        *counts_by_level.entry(r.level.as_str().into()).or_insert(0) += 1;
        *counts_by_category.entry(r.category.as_str().into()).or_insert(0) += 1;
        if r.level == LogLevel::Error {
            errs.push(r.clone());
        } else if r.level == LogLevel::Warn {
            warns.push(r.clone());
        }
    }
    let k = top_k.clamp(1, 50);
    let mut top_errors = collapse_records(&errs);
    top_errors.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| b.last_seq.cmp(&a.last_seq)));
    top_errors.truncate(k);

    let mut top_warnings = collapse_records(&warns);
    top_warnings.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| b.last_seq.cmp(&a.last_seq)));
    top_warnings.truncate(k);

    LogSummary {
        latest_seq,
        since_seq: floor_seq,
        total_records: slice.len(),
        counts_by_level,
        counts_by_category,
        top_errors,
        top_warnings,
        marks: marks.clone(),
    }
}

pub fn extract_log_context(all: &[LogRecord], target_seq: u64, before: usize, after: usize) -> Vec<LogRecord> {
    let Some(pos) = all.iter().position(|r| r.seq == target_seq) else {
        return Vec::new();
    };
    let start = pos.saturating_sub(before.min(200));
    let end = (pos + after.min(200) + 1).min(all.len());
    all[start..end].to_vec()
}

pub fn evaluate_log_assert(
    all: &[LogRecord],
    marks: &BTreeMap<String, u64>,
    latest_seq: u64,
    spec: &LogAssertSpec,
) -> LogAssertResult {
    let floor_seq = resolve_since_seq(spec.since_seq, spec.since_mark.as_deref(), marks);
    let slice: Vec<LogRecord> = all
        .iter()
        .filter(|r| {
            r.seq > floor_seq
                && spec
                    .corr_id
                    .as_deref()
                    .map(|cid| r.corr_id.as_deref() == Some(cid))
                    .unwrap_or(true)
        })
        .cloned()
        .collect();

    let errors: Vec<LogRecord> = slice.iter().filter(|r| r.level == LogLevel::Error).cloned().collect();
    let warnings: Vec<LogRecord> = slice.iter().filter(|r| r.level == LogLevel::Warn).cloned().collect();
    let mut reasons = Vec::new();
    let mut offending_raw = Vec::new();

    if let Some(max_e) = spec.max_errors {
        if errors.len() > max_e {
            reasons.push(format!("Expected <= {max_e} errors, found {}", errors.len()));
            offending_raw.extend(errors.iter().cloned());
        }
    }
    if let Some(max_w) = spec.max_warnings {
        if warnings.len() > max_w {
            reasons.push(format!("Expected <= {max_w} warnings, found {}", warnings.len()));
            offending_raw.extend(warnings.iter().cloned());
        }
    }
    if let Some(ref pat) = spec.expect_pattern {
        let needle = pat.to_ascii_lowercase();
        let found = slice.iter().any(|r| {
            r.message.to_ascii_lowercase().contains(&needle)
                || r.code
                    .as_deref()
                    .map(|c| c.to_ascii_lowercase().contains(&needle))
                    .unwrap_or(false)
        });
        if !found {
            reasons.push(format!("Expected pattern '{pat}' not found in {} log records", slice.len()));
        }
    }
    if let Some(ref forb) = spec.forbid_pattern {
        let needle = forb.to_ascii_lowercase();
        let hits: Vec<LogRecord> = slice
            .iter()
            .filter(|r| {
                r.message.to_ascii_lowercase().contains(&needle)
                    || r.code
                        .as_deref()
                        .map(|c| c.to_ascii_lowercase().contains(&needle))
                        .unwrap_or(false)
            })
            .cloned()
            .collect();
        if !hits.is_empty() {
            reasons.push(format!("Forbidden pattern '{forb}' matched {} record(s)", hits.len()));
            offending_raw.extend(hits);
        }
    }

    let mut offending = collapse_records(&offending_raw);
    offending.truncate(20);
    LogAssertResult {
        passed: reasons.is_empty(),
        latest_seq,
        error_count: errors.len(),
        warning_count: warnings.len(),
        reasons,
        offending,
    }
}

// ── Global Singleton + `log::Log` Bridge ──

static GLOBAL_LOG_HUB: OnceLock<LogHub> = OnceLock::new();

pub fn global_log_hub() -> &'static LogHub {
    GLOBAL_LOG_HUB.get_or_init(|| LogHub::new(DEFAULT_RING_CAPACITY))
}

struct GlobalLogBridge;

impl log::Log for GlobalLogBridge {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        let level = LogLevel::from_log_crate(metadata.level());
        let target = metadata.target();
        if (target.starts_with("wgpu") || target.starts_with("naga") || target.starts_with("egui"))
            && level < LogLevel::Warn
        {
            return false;
        }
        (level as u8) >= global_log_hub().effective_min_level()
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let target = record.target();
        let level = LogLevel::from_log_crate(record.level());
        let category = LogCategory::from_rust_target(target);
        let location = match (record.file(), record.line()) {
            (Some(f), Some(l)) => Some(LogLocation {
                file: f.replace('\\', "/"),
                line: l,
                col: None,
            }),
            _ => None,
        };
        global_log_hub().push_structured(
            level,
            category,
            None,
            target.to_string(),
            record.args().to_string(),
            location,
            None,
            None,
        );
    }

    fn flush(&self) {
        global_log_hub().flush_file_sink();
    }
}

static LOGGER_BRIDGE: GlobalLogBridge = GlobalLogBridge;

/// Initialize the process-wide `LogHub` as the global `log::Log` backend (idempotent).
pub fn init_global_logger(
    min_level: LogLevel,
    stderr_enabled: bool,
    stderr_level: LogLevel,
) -> &'static LogHub {
    let hub = global_log_hub();
    hub.set_min_level(min_level);
    hub.set_stderr_config(stderr_enabled, stderr_level);
    let _ = log::set_logger(&LOGGER_BRIDGE);
    log::set_max_level(LogLevel::Trace.to_log_filter());
    hub
}
