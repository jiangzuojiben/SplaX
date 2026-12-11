//! Real-time Agent Invocation Monitor (`HarnessMonitor`) & Event-Sourced Call Records.
//!
//! Feeds both SplaX Studio's `Agent Harness -> Live Monitor` panel (60fps zero-disk-poll ring buffer)
//! and `.splax/runs/<run_id>/trajectory.jsonl` persistent audit logs.

use engine_command::{CapabilityScope, ToolAccessMode};
use engine_ecs::validation::AgentDiagnostic;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AgentCallSource {
    Mcp,
    Rpc,
    Cli,
    Ptc,
    Studio,
}

impl AgentCallSource {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Mcp => "MCP",
            Self::Rpc => "RPC",
            Self::Cli => "CLI",
            Self::Ptc => "PTC",
            Self::Studio => "STUDIO",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CallStatus {
    Ok,
    DryRunOk,
    ValidationFailed,
    ScopeDenied,
    LockBlocked,
    RuntimeError,
}

impl CallStatus {
    pub fn is_ok(self) -> bool {
        matches!(self, Self::Ok | Self::DryRunOk)
    }

    pub fn is_blocked(self) -> bool {
        matches!(self, Self::ScopeDenied | Self::LockBlocked)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::DryRunOk => "DRY-RUN",
            Self::ValidationFailed => "VALIDATION",
            Self::ScopeDenied => "DENIED",
            Self::LockBlocked => "LOCKED",
            Self::RuntimeError => "ERROR",
        }
    }
}

/// Immutable event-sourced record of a single Agent / CLI / RPC / PTC invocation.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AgentCallEvent {
    pub seq: u64,
    pub timestamp_secs: u64,
    pub corr_id: String,
    pub source: AgentCallSource,
    pub tool_name: String,
    pub access_mode: ToolAccessMode,
    pub scope: CapabilityScope,
    #[serde(default)]
    pub dry_run: bool,
    pub duration_ms: u64,
    pub status: CallStatus,
    #[serde(default)]
    pub args_summary: String,
    #[serde(default)]
    pub result_summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub affected_entities: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<AgentDiagnostic>,
}

/// Compact aggregated telemetry KPIs displayed in Studio `Agent Harness -> Live Monitor`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct HarnessMonitorStats {
    pub total_calls: u64,
    pub ok_calls: u64,
    pub dry_run_calls: u64,
    pub validation_errors: u64,
    pub scope_denials: u64,
    pub lock_blocks: u64,
    pub runtime_errors: u64,
    pub ptc_calls: u64,
    pub avg_duration_ms: f32,
    pub success_rate_pct: f32,
}

/// Bounded in-memory ring buffer of live Agent invocations with O(1) KPI tracking.
#[derive(Clone, Debug)]
pub struct HarnessMonitor {
    max_entries: usize,
    next_seq: u64,
    total_duration_ms: u64,
    stats: HarnessMonitorStats,
    events: VecDeque<AgentCallEvent>,
}

impl Default for HarnessMonitor {
    fn default() -> Self {
        Self::new(512)
    }
}

impl HarnessMonitor {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(32),
            next_seq: 1,
            total_duration_ms: 0,
            stats: HarnessMonitorStats::default(),
            events: VecDeque::new(),
        }
    }

    pub fn record(&mut self, mut ev: AgentCallEvent) -> AgentCallEvent {
        if ev.seq == 0 {
            ev.seq = self.next_seq;
        }
        self.next_seq = self.next_seq.max(ev.seq.saturating_add(1));

        self.stats.total_calls += 1;
        self.total_duration_ms = self.total_duration_ms.saturating_add(ev.duration_ms);
        match ev.status {
            CallStatus::Ok => self.stats.ok_calls += 1,
            CallStatus::DryRunOk => {
                self.stats.ok_calls += 1;
                self.stats.dry_run_calls += 1;
            }
            CallStatus::ValidationFailed => self.stats.validation_errors += 1,
            CallStatus::ScopeDenied => self.stats.scope_denials += 1,
            CallStatus::LockBlocked => self.stats.lock_blocks += 1,
            CallStatus::RuntimeError => self.stats.runtime_errors += 1,
        }
        if ev.source == AgentCallSource::Ptc
            || ev.access_mode == ToolAccessMode::ScriptExec
            || ev.tool_name.contains("ptc")
        {
            self.stats.ptc_calls += 1;
        }
        if self.stats.total_calls > 0 {
            self.stats.avg_duration_ms =
                self.total_duration_ms as f32 / self.stats.total_calls as f32;
            self.stats.success_rate_pct =
                (self.stats.ok_calls as f32 / self.stats.total_calls as f32) * 100.0;
        }

        if self.events.len() >= self.max_entries {
            self.events.pop_front();
        }
        self.events.push_back(ev.clone());
        ev
    }

    pub fn events(&self) -> &VecDeque<AgentCallEvent> {
        &self.events
    }

    pub fn recent(&self, limit: usize) -> Vec<AgentCallEvent> {
        let n = limit.min(self.events.len());
        self.events.iter().rev().take(n).cloned().collect()
    }

    pub fn stats(&self) -> &HarnessMonitorStats {
        &self.stats
    }

    pub fn clear(&mut self) {
        self.events.clear();
        self.total_duration_ms = 0;
        self.stats = HarnessMonitorStats::default();
    }

    /// Replace in-memory buffer with persisted trajectory events loaded from disk.
    pub fn hydrate_from_events(&mut self, loaded: Vec<AgentCallEvent>) {
        self.clear();
        for ev in loaded {
            self.record(ev);
        }
    }
}

/// Helper to classify a tagged or plain error string into `(CallStatus, Option<AgentDiagnostic>)`.
pub fn classify_error_status(err: &str) -> (CallStatus, Option<AgentDiagnostic>) {
    if let Some(diag) = AgentDiagnostic::parse_tagged_str(err) {
        let status = match diag.code.as_str() {
            "SCOPE_DENIED" => CallStatus::ScopeDenied,
            "ENTITY_LOCKED" => CallStatus::LockBlocked,
            "UNKNOWN_COMPONENT"
            | "UNKNOWN_FIELD"
            | "INVALID_COMPONENT"
            | "INVALID_TRANSFORM"
            | "PARENT_NOT_FOUND"
            | "PARENT_CYCLE"
            | "ENTITY_NOT_FOUND"
            | "VALIDATION_ERROR" => CallStatus::ValidationFailed,
            _ => CallStatus::RuntimeError,
        };
        return (status, Some(diag));
    }
    let low = err.to_ascii_lowercase();
    let status = if low.contains("scope") && low.contains("denied") {
        CallStatus::ScopeDenied
    } else if low.contains("human-locked") || low.contains("locked") {
        CallStatus::LockBlocked
    } else if low.contains("invalid") || low.contains("unknown") || low.contains("missing") {
        CallStatus::ValidationFailed
    } else {
        CallStatus::RuntimeError
    };
    (status, None)
}

/// Truncate a JSON value into a compact single-line summary safe for monitoring UI & JSONL logs.
pub fn summarize_json_compact(v: &serde_json::Value, max_chars: usize) -> String {
    let raw = serde_json::to_string(v).unwrap_or_default();
    if raw.chars().count() <= max_chars {
        raw
    } else {
        let prefix: String = raw.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{prefix}...")
    }
}
