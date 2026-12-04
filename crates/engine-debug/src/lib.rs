//! `engine-debug` — L1 Headless Unified Logging, CVar Console, 3D DebugDraw & FrameProfiler crate.
//!
//! Hard architectural invariant: ZERO `wgpu`, ZERO `egui`, ZERO `mlua`, ZERO `engine-ecs`, ZERO `ureq`.

pub mod cvar;
pub mod debug_draw;
pub mod log_hub;
pub mod profiler;

pub use cvar::{CVarArchive, CVarEntry, CVarFlags, CVarRegistry, CVarValue, ConsoleExecResult};
pub use debug_draw::{DebugDrawCategory, DebugDrawItem, DebugDrawQueue, DebugPrimitive};
pub use log_hub::{
    CollapsedLogRecord, CorrIdGuard, DEFAULT_RING_CAPACITY, DEFAULT_ROTATE_KEEP_FILES,
    DEFAULT_ROTATE_MAX_BYTES, LogAssertResult, LogAssertSpec, LogCategory, LogHub, LogLevel,
    LogLocation, LogQuery, LogQueryResult, LogRecord, LogSummary, build_log_summary,
    current_corr_id, current_entity_id, evaluate_log_assert, execute_log_query,
    extract_log_context, extract_luau_location, global_log_hub, infer_diagnostic_code,
    init_global_logger, load_jsonl_records, pop_entity_context, push_entity_context,
};
pub use profiler::{
    DEFAULT_PROFILE_HISTORY, FrameProfiler, FrameSample, ProfileScopeEntry, ProfilerStats,
    StageSummary,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_hub_dedup_marks_corr_id_context_assert_and_jsonl_rotation() {
        let hub = LogHub::new(128);
        hub.set_stderr_config(false, LogLevel::Error);
        hub.set_min_level(LogLevel::Debug);

        let tmp = std::env::temp_dir().join(format!("codeclaw_log_test_{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        hub.enable_file_sink(tmp.clone(), 64 * 1024, 2, Some(serde_json::json!({"test": true})))
            .unwrap();

        let mark0 = hub.set_mark("before_test");
        assert!(mark0 >= 1);

        // Emit correlated spam + Luau runtime error with stack location
        {
            let _g = CorrIdGuard::enter("rpc-42");
            hub.push_structured(
                LogLevel::Debug,
                LogCategory::Input,
                None,
                "engine_input",
                "Pressed Space",
                None,
                Some(7),
                None,
            );
            for _ in 0..25 {
                hub.push_structured(
                    LogLevel::Warn,
                    LogCategory::Physics,
                    None,
                    "engine_physics_mpm",
                    "MPM velocity clamped",
                    None,
                    Some(7),
                    None,
                );
            }
            let err_seq = hub.push_structured(
                LogLevel::Error,
                LogCategory::Script,
                None,
                "hero",
                "runtime error: scripts/hero.luau:58: attempt to index nil value",
                None,
                Some(7),
                Some(serde_json::json!({"ability": "Dash"})),
            );
            hub.push_structured(
                LogLevel::Info,
                LogCategory::Script,
                None,
                "hero",
                "Recovered gracefully",
                None,
                Some(7),
                None,
            );

            // Context window around err_seq
            let ctx = hub.context_around(err_seq, 2, 1);
            assert_eq!(ctx.len(), 4);
            let err_rec = ctx.iter().find(|r| r.seq == err_seq).unwrap();
            assert_eq!(err_rec.code.as_deref(), Some("LUAU_RUNTIME_ERR"));
            assert_eq!(err_rec.corr_id.as_deref(), Some("rpc-42"));
            assert_eq!(
                err_rec.location,
                Some(LogLocation {
                    file: "scripts/hero.luau".into(),
                    line: 58,
                    col: None,
                })
            );
        }

        // Summary collapses 25 identical warnings into 1 Top-Warning entry with count=25!
        let sum = hub.summary(None, Some("before_test"), 5);
        assert_eq!(sum.counts_by_level.get("error").copied(), Some(1));
        assert_eq!(sum.counts_by_level.get("warn").copied(), Some(25));
        assert_eq!(sum.top_warnings.len(), 1);
        assert_eq!(sum.top_warnings[0].count, 25);
        assert_eq!(sum.top_errors.len(), 1);
        assert_eq!(sum.top_errors[0].record.code.as_deref(), Some("LUAU_RUNTIME_ERR"));

        // Query by corr_id with collapse=true collapses 28 records into 4!
        let qr = hub.query(&LogQuery {
            since_mark: Some("before_test".into()),
            corr_id: Some("rpc-42".into()),
            collapse: true,
            ..Default::default()
        });
        assert_eq!(qr.total_matched, 4);

        // Assert fails when max_errors=0
        let a_fail = hub.assert_logs(&LogAssertSpec {
            since_mark: Some("before_test".into()),
            max_errors: Some(0),
            ..Default::default()
        });
        assert!(!a_fail.passed);
        assert_eq!(a_fail.error_count, 1);

        // Offline `.jsonl` file reload produces identical summary!
        hub.disable_file_sink();
        let disk_records = load_jsonl_records(&tmp).unwrap();
        assert!(disk_records.len() >= 29);
        let offline_sum = build_log_summary(&disk_records, &hub.marks_snapshot(), hub.latest_seq(), None, Some("before_test"), 5);
        assert_eq!(offline_sum.top_warnings[0].count, 25);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn cvar_registry_validation_cheat_gate_console_exec_and_archive() {
        let mut reg = CVarRegistry::with_builtin_engine_cvars();
        let res = reg.execute_line("time.scale 0.25");
        assert!(res.ok);
        assert!((reg.get_f32("time.scale", 1.0) - 0.25).abs() < 1e-4);

        // Shipping mode blocks cheat CVar `time.scale`
        reg.shipping_mode = true;
        let blocked = reg.execute_line("time.scale 2.0");
        assert!(!blocked.ok);
        assert!(blocked.output.contains("shipping"));

        // Archive roundtrip preserves archive-flagged CVars like `r.pixel_scale`
        reg.shipping_mode = false;
        assert!(reg.execute_line("r.pixel_scale 4").ok);
        let ron_txt = reg.save_archive_ron().unwrap();
        let mut reg2 = CVarRegistry::with_builtin_engine_cvars();
        reg2.load_archive_ron(&ron_txt).unwrap();
        assert_eq!(reg2.get_i64("r.pixel_scale", 2), 4);
    }

    #[test]
    fn debug_draw_ttl_nan_sanitization_and_profiler_chrome_trace() {
        let mut dq = DebugDrawQueue::default();
        dq.line([f32::NAN, 1.0, 2.0], [3.0, f32::INFINITY, 4.0], [255, 0, 0, 255], 0.0);
        dq.sphere([0.0, 1.0, 0.0], 0.5, [0, 255, 0, 255], 0.5);
        assert_eq!(dq.len(), 2);
        dq.tick(0.2);
        // Single-frame line expired, 0.5s sphere survives with 0.3s left
        assert_eq!(dq.len(), 1);
        dq.tick(0.4);
        assert!(dq.is_empty());

        let mut prof = FrameProfiler::new(64);
        for f in 1..=10 {
            prof.begin_frame(f);
            prof.record_scope_us("ScriptAndGas", "sim", 1200);
            prof.record_scope_us("Render", "gpu", 4500);
            prof.end_frame();
        }
        let st = prof.stats();
        assert_eq!(st.sample_count, 10);
        assert_eq!(st.stages.len(), 2);
        assert!(st.stages[0].avg_ms >= 4.4);
        let trace = prof.to_chrome_trace_json();
        assert_eq!(trace["traceEvents"].as_array().unwrap().len(), 30);
    }
}
