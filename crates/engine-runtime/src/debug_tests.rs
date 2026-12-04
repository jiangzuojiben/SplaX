use crate::host::EngineHost;
use engine_debug::{
    CVarValue, LogAssertSpec, LogCategory, LogLevel, build_log_summary, evaluate_log_assert,
    load_jsonl_records,
};
use engine_ecs::components::{ScriptComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use engine_vfs::{ProjectContext, ProjectDebugConfig, ProjectManifest};
use serde_json::json;
use std::collections::BTreeMap;

fn rpc(
    host: &mut EngineHost,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    method: &str,
    params: serde_json::Value,
) -> serde_json::Value {
    host.handle_rpc(device, queue, method, params)
        .unwrap_or_else(|(code, msg)| panic!("RPC {method} failed ({code}): {msg}"))
}

#[test]
fn agent_native_log_hub_luau_sdk_openrpc_and_offline_jsonl_parity() {
    engine_scene::plugins::ensure_builtin_components_registered();
    engine_debug::init_global_logger(LogLevel::Debug, false, LogLevel::Warn);

    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "codeclaw_debug_framework_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();

    // Write project manifest with default shipping cheat gate (allow_cheats_in_shipping = false)
    let mut manifest = ProjectManifest::default();
    manifest.name = "DebugE2E".into();
    manifest.startup_scene = "res://scenes/main.ron".into();
    manifest.debug = ProjectDebugConfig {
        log_level: "debug".into(),
        log_to_file: true,
        allow_cheats_in_shipping: false,
        ..ProjectDebugConfig::default()
    };
    manifest.save_ron(&tmp_dir.join("claw.project.ron")).unwrap();

    // Write Luau script exercising ctx.log, ctx.log_debug, ctx.debug.log (structured fields + code),
    // ctx.debug.assert, ctx.debug.draw_*, ctx.debug.cvar_set, and ctx.debug.profile_begin/end.
    let script_src = r#"
local M = {}

function M.on_ready(ctx, self)
    self.tick_n = 0
    ctx.log("debug_e2e started")
    ctx.log_debug("debug detail message")
    ctx.debug.log("warn", "stamina low", { stamina = 12, unit = "hero" }, "GAS_LOW_STAMINA")
    ctx.debug.cvar_set("time.scale", 0.5)
    ctx.debug.draw_line({0, 0, 0}, {2, 1, 0}, {255, 220, 64, 255}, 2.0, "gameplay")
    ctx.debug.draw_sphere({1, 1, 0}, 0.75, {80, 220, 255, 255}, 2.0, "user")
    ctx.debug.draw_axes({0, 0, 0}, 1.0, 2.0, "user")
    ctx.debug.draw_text_3d({0, 2, 0}, "HERO_OK", {255, 255, 255, 255}, 2.0, "user")
end

function M.on_physics_tick(ctx, self, dt)
    self.tick_n = (self.tick_n or 0) + 1
    ctx.debug.profile_begin("ai_think")
    if self.tick_n == 1 then
        ctx.debug.assert(false, "mana underflow check")
    end
    ctx.debug.profile_end("ai_think")
end

return M
"#;
    std::fs::write(tmp_dir.join("scripts/debug_probe.luau"), script_src).unwrap();

    let mut world = GameWorld::new(SceneMeta {
        name: "DebugProbeScene".into(),
        ..SceneMeta::default()
    });
    let bp = EntityBlueprint {
        name: "ProbeAgent".into(),
        transform: Transform::default(),
        ..Default::default()
    }
    .with_comp(
        "script",
        &ScriptComp {
            script_path: "debug_probe".into(),
            enabled: true,
            ..Default::default()
        },
    );
    world.spawn_blueprint(bp);
    let doc = SceneDoc::from_world(&world);
    doc.save_ron(&tmp_dir.join("scenes/main.ron")).unwrap();

    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        project,
        None,
    );
    host.enable_project_log_file("test_runner");
    let log_file = engine_debug::global_log_hub()
        .file_sink_path()
        .expect("file sink should be enabled");
    assert!(log_file.exists(), "rotating codeclaw.jsonl should exist at {}", log_file.display());

    // 1. Place a named cursor bookmark via OpenRPC
    let mark_resp = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_mark",
        json!({ "name": "e2e_start" }),
    );
    let mark_seq = mark_resp["seq"].as_u64().expect("marker seq");

    // 2. Enter Play mode and step 4 frames
    host.enter_play();
    for _ in 0..4 {
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 200);
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        host.profiler.end_frame();
    }

    // 3. Verify Luau ctx.debug.cvar_set updated time.scale
    let cvar_get = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_cvar",
        json!({ "op": "get", "name": "time.scale" }),
    );
    let ts = cvar_get["value"].as_f64().unwrap_or(-1.0);
    assert!((ts - 0.5).abs() < 1e-4, "expected time.scale == 0.5, got {cvar_get}");

    // 4. Verify Luau ctx.debug.draw_* pushed 4 primitives into DebugDrawQueue
    let draw_stats = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_draw",
        json!({ "op": "stats" }),
    );
    assert!(
        draw_stats["primitive_count"].as_u64().unwrap_or(0) >= 4,
        "expected >= 4 debug draw primitives from Luau, got {draw_stats}"
    );

    // 5. Trigger a Luau runtime error via `engine.script_run` to verify automatic `LUAU_RUNTIME_ERR`,
    //    `file:line` extraction, and RPC `corr_id` tagging!
    let _ = host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.script_run",
        json!({ "source": "local x = nil\nlocal y = x + 1\nreturn y" }),
    );

    // 6. Query logs via OpenRPC (`engine.log_summary`, `engine.log_query`, `engine.log_context`, `engine.log_assert`)
    let summary = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_summary",
        json!({ "since_mark": "e2e_start" }),
    );
    let err_count = summary["counts_by_level"]["error"].as_u64().unwrap_or(0);
    assert!(
        err_count >= 2,
        "expected >= 2 errors (LUAU_ASSERT_FAILED + LUAU_RUNTIME_ERR), got {summary}"
    );

    let assert_query = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_query",
        json!({
            "since_seq": mark_seq,
            "code": "LUAU_ASSERT_FAILED",
            "collapse": false
        }),
    );
    let assert_records = assert_query["records"].as_array().unwrap();
    assert_eq!(assert_records.len(), 1, "expected 1 LUAU_ASSERT_FAILED record: {assert_query}");
    let assert_seq = assert_records[0]["seq"].as_u64().unwrap();

    let runtime_err_query = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_query",
        json!({
            "since_seq": mark_seq,
            "code": "LUAU_RUNTIME_ERR",
            "collapse": false
        }),
    );
    let rt_records = runtime_err_query["records"].as_array().unwrap();
    assert!(!rt_records.is_empty(), "expected LUAU_RUNTIME_ERR record: {runtime_err_query}");
    assert_eq!(
        rt_records[0]["location"]["line"].as_u64(),
        Some(3),
        "expected automatic line=3 extraction from wrapped inline Luau traceback, got {}",
        rt_records[0]
    );
    assert!(
        rt_records[0]["corr_id"]
            .as_str()
            .unwrap_or("")
            .starts_with("rpc-"),
        "expected RPC corr_id on script_run error, got {}",
        rt_records[0]
    );

    let warn_query = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_query",
        json!({
            "since_seq": mark_seq,
            "code": "GAS_LOW_STAMINA",
            "collapse": false
        }),
    );
    let warn_records = warn_query["records"].as_array().unwrap();
    assert_eq!(warn_records.len(), 1, "expected 1 GAS_LOW_STAMINA record: {warn_query}");
    assert_eq!(warn_records[0]["fields"]["stamina"], json!(12));

    let ctx_resp = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_context",
        json!({ "seq": assert_seq, "before": 3, "after": 2 }),
    );
    assert!(!ctx_resp["records"].as_array().unwrap().is_empty());

    // Log assert: should FAIL when max_errors == 0
    let assert_fail = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_assert",
        json!({ "since_mark": "e2e_start", "max_errors": 0 }),
    );
    assert_eq!(assert_fail["passed"], json!(false));

    // Log assert: should PASS when expecting `stamina low` and allowing up to 5 errors
    let assert_ok = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_assert",
        json!({
            "since_mark": "e2e_start",
            "max_errors": 5,
            "expect_pattern": "stamina low"
        }),
    );
    assert_eq!(assert_ok["passed"], json!(true));

    // 7. Verify Shipping Cheat Gate blocks CHEAT CVars (`time.scale`) when shipping_mode == true
    host.debug_cvars.shipping_mode = true;
    host.debug_cvars.allow_cheats_in_shipping = false;
    let cheat_err = host.debug_cvars.set("time.scale", CVarValue::Float(2.0));
    assert!(cheat_err.is_err(), "shipping mode must reject CHEAT CVar time.scale");
    let meta = host
        .debug_cvars
        .list(Some("time."))
        .into_iter()
        .find(|e| e.name == "time.scale")
        .unwrap();
    assert!(meta.flags.cheat, "time.scale must be flagged as CHEAT");
    host.debug_cvars.shipping_mode = false;

    // 8. Verify Profiler, Chrome Trace export, and Debug Bundle via OpenRPC
    let prof_resp = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_profile",
        json!({ "op": "stats" }),
    );
    assert!(
        prof_resp["sample_count"].as_u64().unwrap_or(0) >= 4,
        "profiler should record >= 4 frames: {prof_resp}"
    );
    assert!(
        prof_resp["stages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["name"].as_str() == Some("Luau::ai_think")),
        "profiler should record custom Luau::ai_think scope: {prof_resp}"
    );

    let trace_path = tmp_dir.join("trace_out.json");
    let trace_resp = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_trace_export",
        json!({ "out": trace_path.to_string_lossy() }),
    );
    assert!(trace_resp["events"].as_u64().unwrap_or(0) > 0);
    let trace_text = std::fs::read_to_string(&trace_path).unwrap();
    let trace_json: serde_json::Value = serde_json::from_str(&trace_text).unwrap();
    assert!(
        !trace_json["traceEvents"].as_array().unwrap().is_empty(),
        "Perfetto/Chrome traceEvents must be non-empty"
    );

    let bundle_resp = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_bundle",
        json!({ "since_mark": "e2e_start" }),
    );
    assert!(bundle_resp["log_summary"].is_object());
    assert!(bundle_resp["profiler"].is_object());
    assert!(bundle_resp["cvars"].is_object());

    // 9. Verify offline JSONL file sink parity (`A1`)
    let file_records = load_jsonl_records(&log_file).expect("read codeclaw.jsonl");
    assert!(
        file_records
            .iter()
            .any(|r| r.code.as_deref() == Some("SESSION_START")),
        "codeclaw.jsonl must contain SESSION_START"
    );
    assert!(
        file_records
            .iter()
            .any(|r| r.code.as_deref() == Some("GAS_LOW_STAMINA")),
        "codeclaw.jsonl must contain structured Luau GAS_LOW_STAMINA record"
    );
    let empty_marks = BTreeMap::new();
    let latest_file_seq = file_records.last().map(|r| r.seq).unwrap_or(0);
    let offline_summary = build_log_summary(
        &file_records,
        &empty_marks,
        latest_file_seq,
        Some(mark_seq),
        None,
        5,
    );
    assert!(
        offline_summary
            .counts_by_level
            .get("error")
            .copied()
            .unwrap_or(0)
            >= 2
    );
    let offline_assert = evaluate_log_assert(
        &file_records,
        &empty_marks,
        latest_file_seq,
        &LogAssertSpec {
            since_seq: Some(mark_seq),
            max_errors: Some(0),
            ..LogAssertSpec::default()
        },
    );
    assert!(!offline_assert.passed);
    assert!(
        file_records.iter().any(|r| r.category == LogCategory::Script),
        "expected Script category records in JSONL"
    );

    // Detach file sink before removing temp dirs on Windows
    engine_debug::global_log_hub().disable_file_sink();
    let _ = std::fs::remove_file(&log_file);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
