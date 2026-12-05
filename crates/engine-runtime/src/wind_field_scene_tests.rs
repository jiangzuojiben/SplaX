//! Full end-to-end Headless GPU + Multi-Subsystem Integration Tests for the Unified 3D Wind Field.
//! Exercises:
//! 1. `wind_field_lab` preset -> RON serialization & roundtrip
//! 2. God-of-War 3D GPU Wind Fluid (`GpuWindField`) + Spring-Damper Foliage (`GpuWindFoliage`)
//! 3. MLS-MPM Cloth banners & Snow flurry aerodynamic coupling
//! 4. VFX falling leaves + Ghost-of-Tsushima Wind Streak overlay splats
//! 5. BotW Chemistry fire wind advection + automatic Thermal Updraft extraction
//! 6. OpenRPC `engine.wind_inspect`, `engine.wind_sample`, `engine.wind_impulse`
//! 7. Luau `ctx.wind.sample` / `ctx.wind.set_guiding_target` / `ctx.wind.add_impulse`
//! 8. Clean `Stop` rollback restoring `live_splats` & zeroing transient impulses

use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand};
use engine_ecs::world::EntityBlueprint;
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use engine_wind::{WindFieldComp, WindMotorComp, WindResponderComp};

fn render_offscreen(host: &mut EngineHost, ctx: &GpuContext) -> (u32, u32, Vec<u8>) {
    host.flush_pending_gpu_state(&ctx.device, &ctx.queue);
    let eff_cam = host.effective_camera();
    let eff_settings = host.effective_render_settings();
    host.sync_scene_lighting(&eff_settings);
    host.renderer.render_frame_to_rgba8(
        &ctx.device,
        &ctx.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &eff_cam,
        &eff_settings,
        host.clock.sim_time,
        1,
    )
}

#[test]
fn wind_field_lab_end_to_end_gpu_multi_subsystem_and_rpc() {
    let Ok(ctx) = GpuContext::new_headless() else {
        return;
    };
    let world = engine_samples::preset_wind_field_lab();

    // 1. Verify RON roundtrip preserves all 3 new ECS wind components
    let doc = SceneDoc::from_world(&world);
    let ron_str = ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default())
        .expect("serialize wind_field_lab RON");
    let parsed =
        SceneDoc::load_from_str(&ron_str, "ron", "wind_field_lab.ron").expect("parse RON");
    let restored = parsed.to_world();
    let has_wf = restored.entity_ids().iter().any(|&id| {
        restored
            .hecs_entity(id)
            .and_then(|e| restored.ecs.get::<&WindFieldComp>(e).ok())
            .is_some()
    });
    let motor_count = restored
        .entity_ids()
        .iter()
        .filter(|&&id| {
            restored
                .hecs_entity(id)
                .and_then(|e| restored.ecs.get::<&WindMotorComp>(e).ok())
                .is_some()
        })
        .count();
    let responder_count = restored
        .entity_ids()
        .iter()
        .filter(|&&id| {
            restored
                .hecs_entity(id)
                .and_then(|e| restored.ecs.get::<&WindResponderComp>(e).ok())
                .is_some()
        })
        .count();
    assert!(has_wf, "WindFieldComp must survive RON roundtrip");
    assert!(motor_count >= 2, "WindMotorComp entities must survive RON roundtrip");
    assert!(
        responder_count >= 10,
        "WindResponderComp foliage entities must survive RON roundtrip"
    );

    // 2. Boot headless EngineHost on `wind_field_lab`
    let mut host = EngineHost::new(
        &ctx.device,
        &ctx.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        640,
        400,
        None,
    );
    host.install_test_samples();
    host.execute_command(
        &ctx.device,
        &ctx.queue,
        CommandSource::Cli,
        EngineCommand::LoadSceneDoc {
            doc: parsed,
            reframe: true,
        },
        None,
    )
    .expect("LoadSceneDoc wind_field_lab");
    host.adopt_primary_camera();
    host.flush_pending_gpu_state(&ctx.device, &ctx.queue);

    host.enter_play();
    let (w0, h0, img_t0) = render_offscreen(&mut host, &ctx);

    // 3. Inject an OpenRPC wind impulse and step 35 frames deterministically
    let imp_res = host
        .handle_rpc(
            &ctx.device,
            &ctx.queue,
            "engine.wind_impulse",
            serde_json::json!({
                "pos": [0.0, 1.5, 0.0],
                "dir": [1.0, 0.2, 0.0],
                "strength": 22.0,
                "radius": 4.0,
                "ttl": 0.4
            }),
        )
        .expect("engine.wind_impulse RPC");
    assert_eq!(imp_res["injected"], serde_json::json!(true));

    host.step_sim(35, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&ctx.device, &ctx.queue);

    // 4. Verify OpenRPC `engine.wind_inspect` & `engine.wind_sample`
    let inspect = host
        .handle_rpc(
            &ctx.device,
            &ctx.queue,
            "engine.wind_inspect",
            serde_json::json!({}),
        )
        .expect("engine.wind_inspect RPC");
    assert_eq!(inspect["enabled"], serde_json::json!(true));
    assert!(
        inspect["gpu_dispatches"].as_u64().unwrap_or(0) >= 30,
        "GPU 3D wind solver must dispatch each tick: {inspect}"
    );
    assert!(
        inspect["foliage_entity_count"].as_u64().unwrap_or(0) >= 10,
        "GpuWindFoliage must bind all trees & grass tufts: {inspect}"
    );
    assert!(
        inspect["foliage_splat_count"].as_u64().unwrap_or(0) > 100,
        "GpuWindFoliage must cover foliage splats: {inspect}"
    );
    assert!(
        inspect["streak_count"].as_u64().unwrap_or(0) >= 10,
        "Ghost-of-Tsushima wind streaks must be active: {inspect}"
    );
    assert!(
        inspect["thermal_updrafts"].as_u64().unwrap_or(0) >= 1,
        "BotW Chemistry campfire must auto-inject ThermalUpdraft into 3D Wind Field: {inspect}"
    );

    // Sample near campfire (-1.8, 2.0, 1.4): must show positive upward thermal velocity!
    let campfire_sample = host
        .handle_rpc(
            &ctx.device,
            &ctx.queue,
            "engine.wind_sample",
            serde_json::json!({ "pos": [-1.8, 2.0, 1.4] }),
        )
        .expect("engine.wind_sample RPC");
    let vy_campfire = campfire_sample["velocity"][1].as_f64().unwrap_or(0.0);
    assert!(
        vy_campfire > 1.0,
        "Campfire thermal updraft must produce strong upward wind vy > 1.0, got {campfire_sample}"
    );

    // Verify MPM particles stayed NaN-free and reacted dynamically to the 3D wind
    let mpm_stats = host.mpm.readback_stats(&ctx.device, &ctx.queue);
    assert_eq!(
        mpm_stats.nan_count, 0,
        "MPM wind coupling must stay 100% NaN-free"
    );
    assert!(
        mpm_stats.max_speed > 0.25,
        "MPM banners & snow must respond to 3D wind: {mpm_stats:?}"
    );

    // Verify VFX leaves & wind streaks produced overlay splats
    assert!(
        host.vfx.particle_count() > 0,
        "VFX wind_leaves emitter should have live particles"
    );
    assert!(
        host.pool.splat_count > host.pool.base_splat_count,
        "VFX leaves + wind streaks should populate live splat overlay"
    );

    // 5. Render frame 35 and assert visual motion vs frame 0
    let (w35, h35, img_t35) = render_offscreen(&mut host, &ctx);
    if let Ok(dir) = std::env::var("SPLAX_DUMP_WIND_PNGS") {
        let out_dir = std::path::PathBuf::from(dir);
        let _ = image::save_buffer(
            out_dir.join("wind_lab_t0.png"),
            &img_t0,
            w0,
            h0,
            image::ColorType::Rgba8,
        );
        let _ = image::save_buffer(
            out_dir.join("wind_lab_t35.png"),
            &img_t35,
            w35,
            h35,
            image::ColorType::Rgba8,
        );
    }
    let changed_px = img_t0
        .chunks_exact(4)
        .zip(img_t35.chunks_exact(4))
        .filter(|(a, b)| {
            (a[0] as i32 - b[0] as i32).abs()
                + (a[1] as i32 - b[1] as i32).abs()
                + (a[2] as i32 - b[2] as i32).abs()
                > 12
        })
        .count();
    assert!(
        changed_px > 200,
        "Wind-driven trees, banners, snow, leaves & streaks must produce clear visual motion ({changed_px} changed pixels)"
    );

    // 6. Clean Stop rollback
    host.stop_play();
    assert!(host.wind_streaks.lines.is_empty());
    assert!(host.wind_state.transient_impulses.is_empty());
}

#[test]
fn wind_field_lab_luau_ctx_wind_api_works() {
    let mut world = engine_samples::preset_wind_field_lab();
    let probe = world.spawn_blueprint(EntityBlueprint {
        name: "WindScriptProbe".into(),
        ..Default::default()
    });
    if let Some(e) = world.hecs_entity(probe) {
        let _ = world.ecs.insert_one(
            e,
            engine_ecs::components::ScriptComp {
                script_path: "wind_probe".into(),
                enabled: true,
                params: Default::default(),
            },
        );
    }
    let mut vm = engine_script::LuauRuntime::new(std::path::PathBuf::from("scripts"))
        .expect("LuauRuntime");
    vm.register_inline_module(
        "wind_probe",
        r#"
return {
    on_tick = function(ctx, dt)
        local w = ctx.wind.sample(0, 1.5, 0)
        ctx.world.set_custom(ctx.owner, "wind_speed", w.speed)
        ctx.world.set_custom(ctx.owner, "wind_vx", w.vx)
        ctx.wind.set_guiding_target(0, 1, 25, 0.9)
        ctx.wind.add_impulse(0, 1, 0, 0, 1, 0, 15, 3, 0.5)
    end
}
"#,
    );
    let out = vm.step_tick(
        &mut world,
        1.0 / 60.0,
        0.1,
        &std::collections::HashSet::new(),
        &std::collections::HashSet::new(),
    );
    assert_eq!(
        out.wind_actions.len(),
        2,
        "expected set_guiding_target + add_impulse"
    );
    let cd = world
        .hecs_entity(probe)
        .and_then(|e| world.ecs.get::<&engine_ecs::components::CustomDataComp>(e).ok())
        .map(|c| c.values.clone())
        .unwrap_or_default();
    let spd = cd.get("wind_speed").and_then(|v| v.as_f64()).unwrap_or(0.0);
    assert!(
        spd > 3.0,
        "Luau ctx.wind.sample must return live wind speed > 3.0, got {spd}"
    );
}
