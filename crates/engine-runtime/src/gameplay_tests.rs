use crate::host::EngineHost;
use engine_anim::AnimPlayerComp;
use engine_command::command::{CommandSource, EngineCommand, EngineQuery, SimControl};
use engine_ecs::components::EntityId;
use engine_gameplay::{
    CharacterControllerComp, NavAgentComp, NavGoal, NavGridComp, TriggerVolumeComp,
};
use engine_gas::AbilitySystemComp;
use engine_gpu::context::GpuContext;

fn find_entity_by_name(host: &EngineHost, name: &str) -> EntityId {
    host.active_world()
        .list_entities(None)
        .into_iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("Entity '{name}' not found"))
        .id
}

fn step_and_render(host: &mut EngineHost, gpu: &GpuContext, frames: u32) {
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::StepSim {
            frames,
            dt: Some(1.0 / 60.0),
        },
        None,
    )
    .expect("StepSim");
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
}

#[test]
fn gameplay_arena_kcc_steps_anim_sync_luau_triggers_and_stop_rollback() {
    let gpu = GpuContext::new_headless().expect("headless GPU");
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        240,
        None,
    );
    host.install_test_samples();

    // 1. Load gameplay_arena preset & enter Play mode
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadPreset {
            name: "gameplay_arena".into(),
        },
        None,
    )
    .expect("LoadPreset gameplay_arena");

    let player_id = find_entity_by_name(&host, "PlayerKnight");
    let gate_id = find_entity_by_name(&host, "CrystalGate");
    let shrine_id = find_entity_by_name(&host, "HealShrineTrigger");
    let gate_sensor_id = find_entity_by_name(&host, "GateSensorTrigger");
    let nav_id = find_entity_by_name(&host, "ArenaNavGrid");

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::SetSimControl {
            control: SimControl::Play,
        },
        None,
    )
    .expect("Enter Play");

    // Verify ArenaNavGrid auto-baked on Play entry
    {
        let pw = host.play_world.as_ref().expect("play_world active");
        let ng = pw
            .ecs
            .get::<&NavGridComp>(pw.hecs_entity(nav_id).unwrap())
            .unwrap();
        assert!(
            ng.runtime.walkable_span_count > 100,
            "ArenaNavGrid must auto-bake on Play entry (got {})",
            ng.runtime.walkable_span_count
        );
    }

    // 2. Walk PlayerKnight northward up the Stone Steps (ShrineStep1 -> ShrineStep2 -> ElevatedShrinePlatform)
    //    into HealShrineTrigger via timed CharMove!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharTeleport {
            entity: player_id,
            pos: [-3.9, 0.0, -0.9],
            edit_persistent: false,
        },
        None,
    )
    .expect("Align player south of steps");

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharMove {
            entity: player_id,
            wish_xz: [0.0, -1.0],
            jump: false,
            sprint: false,
            duration: Some(0.54),
        },
        None,
    )
    .expect("CharMove up shrine steps");

    step_and_render(&mut host, &gpu, 22);

    // Mid-stride: verify AnimPlayerComp received Speed > 0.5 & Grounded == true
    {
        let pw = host.play_world.as_ref().expect("play_world");
        let pe = pw.hecs_entity(player_id).unwrap();
        let ap = pw.ecs.get::<&AnimPlayerComp>(pe).unwrap();
        let speed = match ap.params.get("Speed") {
            Some(engine_anim::AnimParamValue::Float(v)) => *v,
            _ => 0.0,
        };
        assert!(
            speed > 0.5,
            "KCC must auto-drive AnimPlayerComp Speed while moving (got {speed})"
        );
    }

    step_and_render(&mut host, &gpu, 25);

    // Verify PlayerKnight climbed the steps onto ElevatedShrinePlatform (y ~ 0.72) AND triggered HealShrine Luau callback!
    {
        let pw = host.play_world.as_ref().expect("play_world");
        let pe = pw.hecs_entity(player_id).unwrap();
        let cc = pw.ecs.get::<&CharacterControllerComp>(pe).unwrap();
        let tr = pw.ecs.get::<&engine_ecs::components::Transform>(pe).unwrap();
        assert!(
            tr.pos[1] >= 0.65 && cc.runtime.grounded,
            "PlayerKnight must climb steps onto ElevatedShrinePlatform (pos={:?}, grounded={})",
            tr.pos,
            cc.runtime.grounded
        );
        let asc = pw.ecs.get::<&AbilitySystemComp>(pe).unwrap();
        let hp = asc.attributes.get_current("Health").unwrap_or(0.0);
        assert!(
            hp > 95.0,
            "HealShrineTrigger Luau callback must heal Health from 80 -> >95 (got {hp})"
        );
        let shrine = pw
            .ecs
            .get::<&TriggerVolumeComp>(pw.hecs_entity(shrine_id).unwrap())
            .unwrap();
        assert!(
            shrine.runtime.trigger_count >= 1,
            "HealShrineTrigger must have fired at least once"
        );
    }

    // 3. Move PlayerKnight into GateSensorTrigger -> verify Luau callback opens CrystalGate
    //    AND triggers incremental NavGrid rebuild around the deactivated obstacle (P1-3b)!
    let nav_gen_before_gate = {
        let pw = host.play_world.as_ref().expect("play_world");
        pw.ecs
            .get::<&NavGridComp>(pw.hecs_entity(nav_id).unwrap())
            .unwrap()
            .runtime
            .generation
    };
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharTeleport {
            entity: player_id,
            pos: [2.4, 0.0, -2.0],
            edit_persistent: false,
        },
        None,
    )
    .expect("Teleport onto GateSensorTrigger");
    step_and_render(&mut host, &gpu, 4);
    {
        let pw = host.play_world.as_ref().expect("play_world");
        assert!(
            !pw.is_effective_active(gate_id),
            "GateSensorTrigger Luau on_trigger_enter must deactivate CrystalGate!"
        );
        let gs = pw
            .ecs
            .get::<&TriggerVolumeComp>(pw.hecs_entity(gate_sensor_id).unwrap())
            .unwrap();
        assert!(gs.runtime.trigger_count >= 1);
        let nav_gen_after_gate = pw
            .ecs
            .get::<&NavGridComp>(pw.hecs_entity(nav_id).unwrap())
            .unwrap()
            .runtime
            .generation;
        assert!(
            nav_gen_after_gate > nav_gen_before_gate,
            "Deactivating static CrystalGate via Luau must incrementally rebuild NavGrid (gen {nav_gen_before_gate} -> {nav_gen_after_gate})"
        );
    }

    // 4. Stop Play -> verify 100% lossless Edit world rollback!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::SetSimControl {
            control: SimControl::Stop,
        },
        None,
    )
    .expect("Stop Play");

    assert!(host.play_world.is_none());
    assert!(
        host.state.world.is_effective_active(gate_id),
        "CrystalGate must be active again in Edit world after Stop!"
    );
    let edit_pe = host.state.world.hecs_entity(player_id).unwrap();
    let edit_tr = host
        .state
        .world
        .ecs
        .get::<&engine_ecs::components::Transform>(edit_pe)
        .unwrap();
    assert!(
        (edit_tr.pos[0] - (-3.2)).abs() < 1e-4 && edit_tr.pos[1].abs() < 1e-4,
        "PlayerKnight Edit position must be untouched after Stop (got {:?})",
        edit_tr.pos
    );
    let edit_asc = host
        .state
        .world
        .ecs
        .get::<&AbilitySystemComp>(edit_pe)
        .unwrap();
    assert!(
        (edit_asc.attributes.get_base("Health").unwrap_or(0.0) - 80.0).abs() < 1e-4,
        "Edit world GAS Health must remain untouched at 80.0"
    );
}

#[test]
fn gameplay_arena_bridge_blast_rebuilds_navgrid_reroutes_ai_and_exposes_openrpc() {
    let gpu = GpuContext::new_headless().expect("headless GPU");
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        240,
        None,
    );
    host.install_test_samples();

    // 1. Verify OpenRPC discovery lists all 6 new gameplay endpoints
    let disc = host
        .handle_rpc(&gpu.device, &gpu.queue, "rpc.discover", serde_json::Value::Null)
        .expect("rpc.discover");
    let methods: Vec<&str> = disc["methods"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    for required in [
        "engine.nav_bake",
        "engine.nav_find_path",
        "engine.nav_set_goal",
        "engine.char_move",
        "engine.char_state",
        "engine.trigger_inspect",
    ] {
        assert!(
            methods.contains(&required),
            "rpc.discover missing '{required}'"
        );
    }

    // 2. Load gameplay_arena & enter Play
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadPreset {
            name: "gameplay_arena".into(),
        },
        None,
    )
    .expect("LoadPreset gameplay_arena");
    let nav_id = find_entity_by_name(&host, "ArenaNavGrid");
    let guard_id = find_entity_by_name(&host, "PatrolGuard");
    let bridge_id = find_entity_by_name(&host, "WoodenBridge");

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::SetSimControl {
            control: SimControl::Play,
        },
        None,
    )
    .expect("Enter Play");

    // 3. Before blast: path crosses intact WoodenBridge (z < 2.2)
    let path_before = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.nav_find_path",
            serde_json::json!({
                "from": [-2.0, 0.0, 0.2],
                "to": [2.4, 0.0, 0.2]
            }),
        )
        .expect("nav_find_path before blast");
    assert_eq!(path_before["found"], true);
    let wps_before = path_before["waypoints"].as_array().unwrap();
    assert!(
        wps_before.iter().all(|p| p[2].as_f64().unwrap() < 2.2),
        "Intact WoodenBridge path must cross bridge north of causeway: {wps_before:?}"
    );

    let gen_before = {
        let pw = host.play_world.as_ref().unwrap();
        pw.ecs
            .get::<&NavGridComp>(pw.hecs_entity(nav_id).unwrap())
            .unwrap()
            .runtime
            .generation
    };

    // 4. Blast WoodenBridge center -> must auto-rebuild local NavGrid region & bump generation!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::DestructBlast {
            entity: Some(bridge_id),
            world_center: [0.0, -0.15, 0.20],
            radius: 1.35,
            power: 14.0,
            edit_persistent: false,
        },
        None,
    )
    .expect("DestructBlast WoodenBridge");

    let gen_after = {
        let pw = host.play_world.as_ref().unwrap();
        pw.ecs
            .get::<&NavGridComp>(pw.hecs_entity(nav_id).unwrap())
            .unwrap()
            .runtime
            .generation
    };
    assert!(
        gen_after > gen_before,
        "DestructBlast must trigger incremental NavGrid rebuild_region (gen {gen_before} -> {gen_after})"
    );

    // 5. After blast: path must automatically reroute via SouthCauseway (max z > 2.2)!
    let path_after = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.nav_find_path",
            serde_json::json!({
                "from": [-2.0, 0.0, 0.2],
                "to": [2.4, 0.0, 0.2]
            }),
        )
        .expect("nav_find_path after blast");
    assert_eq!(path_after["found"], true, "Reroute via SouthCauseway must succeed");
    let wps_after = path_after["waypoints"].as_array().unwrap();
    assert!(
        wps_after.iter().any(|p| p[2].as_f64().unwrap() > 2.2),
        "Broken bridge path must detour via SouthCauseway (z > 2.2), got {wps_after:?}"
    );

    // 6. Set explicit goal on PatrolGuard via RPC & step 90 frames -> verify guard walks south toward causeway!
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.nav_set_goal",
        serde_json::json!({
            "entity": guard_id,
            "goal": NavGoal::Point { pos: [2.4, 0.0, 0.2] }
        }),
    )
    .expect("engine.nav_set_goal");

    step_and_render(&mut host, &gpu, 90);

    let guard_state = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.char_state",
            serde_json::json!({ "entity": guard_id }),
        )
        .expect("engine.char_state");
    let gz = guard_state["pos"][2].as_f64().unwrap();
    let gy = guard_state["pos"][1].as_f64().unwrap();
    assert!(
        gz > 1.2 && gy > -0.35,
        "PatrolGuard must steer south toward SouthCauseway without falling into ravine (pos={:?})",
        guard_state["pos"]
    );

    // Verify NavAgent & TriggerInspect queries work live too
    let triggers = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.trigger_inspect",
            serde_json::Value::Null,
        )
        .expect("engine.trigger_inspect");
    assert_eq!(triggers.as_array().unwrap().len(), 3);

    let nav_agent_info = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::NavInspect {
                entity: Some(guard_id),
            })
            .unwrap(),
        )
        .expect("NavInspect on PatrolGuard");
    assert_eq!(nav_agent_info["kind"], "nav_agent");
    let pw = host.play_world.as_ref().unwrap();
    let na = pw
        .ecs
        .get::<&NavAgentComp>(pw.hecs_entity(guard_id).unwrap())
        .unwrap();
    assert!(!na.runtime.current_path.is_empty());
}

/// Manual visual-verification capture harness (invoked via `-- --ignored --nocapture`)
/// that renders all 4 Play-mode Gameplay Arena showcase PNGs through the real GPU
/// `SplatRenderer` + `GpuChemistrySurface` + `DestructibleVoxel` + `LuauRuntime` pipeline.
#[test]
#[ignore]
fn gameplay_capture_visual_showcase_pngs() {
    use engine_chemistry::ElementKind;
    use std::path::PathBuf;

    let out_dir = std::env::var("SPLAX_SHOWCASE_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let _ = std::fs::create_dir_all(&out_dir);

    let gpu = GpuContext::new_headless().expect("headless GPU");
    let new_host = || {
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            960,
            600,
            None,
        );
        host.install_test_samples();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "gameplay_arena".into(),
            },
            None,
        )
        .expect("load gameplay_arena");
        host.state.settings.apply_painterly_oil_preset();
        host.state.settings.pixel_scale = 2;
        host.preview_game_camera = true;
        host.adopt_primary_camera();
        host
    };

    let render_shot = |host: &mut EngineHost, filename: &str| {
        let out = out_dir.join(filename);
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": out, "scale": 2 }),
        )
        .unwrap_or_else(|e| panic!("render_shot {filename} failed: {e:?}"));
        println!("Rendered {}", out.display());
    };

    // ── Shot 1: Gameplay Arena Overview (`gameplay_arena_overview.png`) ──
    {
        let mut host = new_host();
        host.enter_play();
        step_and_render(&mut host, &gpu, 3);
        render_shot(&mut host, "gameplay_arena_overview.png");
    }

    // ── Shot 2: KCC Step-Up Climb + HealShrine Luau Trigger (`gameplay_kcc_slope_trigger.png`) ──
    {
        let mut host = new_host();
        let player_id = find_entity_by_name(&host, "PlayerKnight");
        host.enter_play();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::CharTeleport {
                entity: player_id,
                pos: [-3.9, 0.0, -0.9],
                edit_persistent: false,
            },
            None,
        )
        .expect("align south of steps");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::CharMove {
                entity: player_id,
                wish_xz: [0.0, -1.0],
                jump: false,
                sprint: false,
                duration: Some(0.42),
            },
            None,
        )
        .expect("walk up shrine steps");
        step_and_render(&mut host, &gpu, 38);
        let st = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.char_state",
                serde_json::json!({ "entity": player_id }),
            )
            .unwrap();
        println!("Shot2 PlayerKnight state: {st}");
        render_shot(&mut host, "gameplay_kcc_slope_trigger.png");
    }

    // ── Shot 3: Blasted WoodenBridge + Fire Chemistry + AI SouthCauseway Reroute (`gameplay_nav_bridge_reroute.png`) ──
    {
        let mut host = new_host();
        let guard_id = find_entity_by_name(&host, "PatrolGuard");
        let bridge_id = find_entity_by_name(&host, "WoodenBridge");
        host.enter_play();
        step_and_render(&mut host, &gpu, 2);

        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::DestructBlast {
                entity: Some(bridge_id),
                world_center: [0.0, -0.15, 0.20],
                radius: 1.45,
                power: 15.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("blast WoodenBridge");

        // Ignite TrapZone chemistry on East Keep landing so hazard avoidance & fire glow read vividly
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [2.2, 0.20],
                radius: 1.55,
                element: ElementKind::Oil,
                strength: 0.9,
                edit_persistent: false,
            },
            None,
        )
        .expect("inject oil");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [2.2, 0.20],
                radius: 1.35,
                element: ElementKind::Fire,
                strength: 1.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("inject fire");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryStep {
                steps: 6,
                dt: Some(1.0 / 20.0),
                edit_persistent: false,
            },
            None,
        )
        .expect("step fire chemistry");

        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.nav_set_goal",
            serde_json::json!({
                "entity": guard_id,
                "goal": NavGoal::Point { pos: [2.4, 0.0, 0.2] }
            }),
        )
        .expect("reroute PatrolGuard");

        step_and_render(&mut host, &gpu, 92);
        let gs = host
            .handle_rpc(
                &gpu.device,
                &gpu.queue,
                "engine.char_state",
                serde_json::json!({ "entity": guard_id }),
            )
            .unwrap();
        println!("Shot3 PatrolGuard state: {gs}");
        render_shot(&mut host, "gameplay_nav_bridge_reroute.png");
    }

    // ── Shot 4: GateSensor Luau Trigger Opens CrystalGate + KCC Jump & Bridge Gap (`gameplay_kcc_destruct_fall.png`) ──
    {
        let mut host = new_host();
        let player_id = find_entity_by_name(&host, "PlayerKnight");
        let bridge_id = find_entity_by_name(&host, "WoodenBridge");
        host.enter_play();
        step_and_render(&mut host, &gpu, 2);

        // Open CrystalGate via GateSensorTrigger (Luau on_trigger_enter turns pad emerald & deactivates gate)
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::CharTeleport {
                entity: player_id,
                pos: [2.4, 0.0, -2.0],
                edit_persistent: false,
            },
            None,
        )
        .expect("step onto GateSensorTrigger");
        step_and_render(&mut host, &gpu, 6);

        // Blast WoodenBridge & have PlayerKnight sprint-jump through the opened gate corridor!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::DestructBlast {
                entity: Some(bridge_id),
                world_center: [0.0, -0.15, 0.20],
                radius: 1.40,
                power: 14.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("blast bridge");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::CharMove {
                entity: player_id,
                wish_xz: [0.65, 0.76],
                jump: true,
                sprint: true,
                duration: Some(0.32),
            },
            None,
        )
        .expect("sprint-jump through opened CrystalGate");
        step_and_render(&mut host, &gpu, 14);
        render_shot(&mut host, "gameplay_kcc_destruct_fall.png");
    }
}
