use crate::host::EngineHost;
use engine_audio::{
    AudioListenerComp, AudioRoomComp, AudioSourceComp, measure_energy,
    render_waveform_spectrum_rgba8,
};
use engine_command::command::{CommandSource, EngineCommand, SimControl};
use engine_ecs::components::EntityId;
use engine_gpu::context::GpuContext;
use std::path::PathBuf;

fn find_entity_by_name(host: &EngineHost, name: &str) -> EntityId {
    host.active_world()
        .list_entities(None)
        .into_iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("Entity '{name}' not found"))
        .id
}

fn step_and_flush(host: &mut EngineHost, gpu: &GpuContext, frames: u32) {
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
fn audio_showcase_3source_occlusion_portal_opening_voxel_blast_and_stop_rollback() {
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

    // 1. Verify OpenRPC discovery lists all 8 new audio endpoints
    let disc = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "rpc.discover",
            serde_json::Value::Null,
        )
        .expect("rpc.discover");
    let methods: Vec<&str> = disc["methods"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    for required in [
        "engine.audio_inspect",
        "engine.audio_post_event",
        "engine.audio_stop_all",
        "engine.audio_set_rtpc",
        "engine.audio_set_switch",
        "engine.audio_set_state",
        "engine.audio_bus_set",
        "engine.audio_bounce_wav",
    ] {
        assert!(
            methods.contains(&required),
            "rpc.discover missing '{required}'"
        );
    }

    // 2. Load audio_showcase & enter Play mode
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadPreset {
            name: "audio_showcase".into(),
        },
        None,
    )
    .expect("LoadPreset audio_showcase");

    let hero_id = find_entity_by_name(&host, "ListenerHero");
    let gate_id = find_entity_by_name(&host, "CrystalGate");
    let fountain_id = find_entity_by_name(&host, "SacredFountain");
    let room_id = find_entity_by_name(&host, "CathedralAudioRoom");
    let wall_id = find_entity_by_name(&host, "BrickSoundWall");
    let fire_id = find_entity_by_name(&host, "CourtyardCampfire");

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

    // Step 15 frames with CrystalGate CLOSED: SacredFountain must be occluded (raycast + closed portal)!
    step_and_flush(&mut host, &gpu, 15);
    let _ = host.audio.take_captured_frames(); // discard initial startup transient
    step_and_flush(&mut host, &gpu, 20);
    let occluded_pcm = host.audio.take_captured_frames();
    let occluded_energy = measure_energy(&occluded_pcm);

    let (fountain_obs_closed, fountain_occ_closed, portal_closed) = {
        let pw = host.play_world.as_ref().unwrap();
        let fs = pw
            .ecs
            .get::<&AudioSourceComp>(pw.hecs_entity(fountain_id).unwrap())
            .unwrap();
        let rm = pw
            .ecs
            .get::<&AudioRoomComp>(pw.hecs_entity(room_id).unwrap())
            .unwrap();
        (
            fs.runtime.current_obstruction,
            fs.runtime.current_occlusion,
            rm.runtime.effective_portal_opening,
        )
    };
    assert!(
        fountain_obs_closed > 0.5 && fountain_occ_closed > 0.5 && portal_closed < 0.05,
        "SacredFountain behind closed CrystalGate must be obstructed & occluded (obs={fountain_obs_closed}, occ={fountain_occ_closed}, portal={portal_closed})"
    );

    // 3. Step ListenerHero onto GateSensorTrigger -> Luau opens CrystalGate & Acoustic Portal!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharTeleport {
            entity: hero_id,
            pos: [-1.8, 0.0, -2.0],
            edit_persistent: false,
        },
        None,
    )
    .expect("Teleport onto GateSensorTrigger");
    step_and_flush(&mut host, &gpu, 6);
    // Move hero straight in front of the now-open portal doorway to hear unoccluded fountain!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharTeleport {
            entity: hero_id,
            pos: [-2.4, 0.0, -0.65],
            edit_persistent: false,
        },
        None,
    )
    .expect("Return hero in front of portal");
    step_and_flush(&mut host, &gpu, 12);
    let _ = host.audio.take_captured_frames();
    step_and_flush(&mut host, &gpu, 20);
    let open_pcm = host.audio.take_captured_frames();
    let open_energy = measure_energy(&open_pcm);

    let (fountain_obs_open, fountain_occ_open, portal_open, gate_active) = {
        let pw = host.play_world.as_ref().unwrap();
        let fs = pw
            .ecs
            .get::<&AudioSourceComp>(pw.hecs_entity(fountain_id).unwrap())
            .unwrap();
        let rm = pw
            .ecs
            .get::<&AudioRoomComp>(pw.hecs_entity(room_id).unwrap())
            .unwrap();
        (
            fs.runtime.current_obstruction,
            fs.runtime.current_occlusion,
            rm.runtime.effective_portal_opening,
            pw.is_effective_active(gate_id),
        )
    };
    assert!(!gate_active, "GateSensorTrigger must deactivate CrystalGate");
    // Verify GateSensorTrigger Luau on_trigger_enter emitted Play_GateOpen!
    let snap_after_gate = host.audio.inspect_snapshot();
    assert!(
        snap_after_gate
            .recent_events
            .iter()
            .any(|e| e.name.eq_ignore_ascii_case("Play_GateOpen")),
        "GateSensorTrigger Luau callback must emit Play_GateOpen (events={:?})",
        snap_after_gate.recent_events
    );
    // Verify CharTeleport did NOT inject a huge Doppler velocity spike (> 40 m/s) on ListenerHero!
    {
        let pw = host.play_world.as_ref().unwrap();
        let lc = pw
            .ecs
            .get::<&AudioListenerComp>(pw.hecs_entity(hero_id).unwrap())
            .unwrap();
        let speed = glam::Vec3::from(lc.runtime.velocity).length();
        assert!(
            speed <= 40.0 + 1e-3,
            "Teleport must not produce unbounded Doppler velocity (got {speed})"
        );
    }
    assert!(
        fountain_obs_open < 0.05 && fountain_occ_open < 0.05 && portal_open > 0.95,
        "Opening CrystalGate must clear raycast obstruction & open Cathedral Portal (obs={fountain_obs_open}, occ={fountain_occ_open}, portal={portal_open})"
    );
    assert!(
        open_energy.high_freq_rms > occluded_energy.high_freq_rms * 1.4,
        "Opening CrystalGate Portal must restore high-frequency energy (closed HF={}, open HF={})",
        occluded_energy.high_freq_rms,
        open_energy.high_freq_rms
    );

    // 4. Verify 3-source DestructibleVoxel occlusion on CourtyardCampfire before & after blasting BrickSoundWall!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharTeleport {
            entity: hero_id,
            pos: [-2.2, 0.0, 2.70],
            edit_persistent: false,
        },
        None,
    )
    .expect("Move hero west of BrickSoundWall");
    step_and_flush(&mut host, &gpu, 4);
    let fire_obs_before = {
        let pw = host.play_world.as_ref().unwrap();
        pw.ecs
            .get::<&AudioSourceComp>(pw.hecs_entity(fire_id).unwrap())
            .unwrap()
            .runtime
            .current_obstruction
    };
    assert!(
        fire_obs_before > 0.5,
        "Intact BrickSoundWall must obstruct CourtyardCampfire (got {fire_obs_before})"
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::DestructBlast {
            entity: Some(wall_id),
            world_center: [0.0, 0.75, 2.70],
            radius: 1.55,
            power: 16.0,
            edit_persistent: false,
        },
        None,
    )
    .expect("Blast BrickSoundWall");
    step_and_flush(&mut host, &gpu, 4);
    let fire_obs_after = {
        let pw = host.play_world.as_ref().unwrap();
        pw.ecs
            .get::<&AudioSourceComp>(pw.hecs_entity(fire_id).unwrap())
            .unwrap()
            .runtime
            .current_obstruction
    };
    assert!(
        fire_obs_after < 0.05,
        "Blasting BrickSoundWall must clear 3-source voxel obstruction (got {fire_obs_after})"
    );

    // 5. Verify ALL 8 OpenRPC audio endpoints + strict validation + Edit/Play bounce + Stop rollback!
    let inspect = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.audio_inspect",
            serde_json::Value::Null,
        )
        .expect("engine.audio_inspect");
    assert!(inspect["active_voice_count"].as_u64().unwrap() >= 1);
    assert!(
        inspect["loaded_banks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some("Main.bnk"))
    );

    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.audio_set_rtpc",
        serde_json::json!({ "name": "FireIntensity", "value": 0.9 }),
    )
    .expect("engine.audio_set_rtpc");
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.audio_set_switch",
        serde_json::json!({ "group": "Surface", "state": "Ice", "entity": hero_id }),
    )
    .expect("engine.audio_set_switch");
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.audio_set_state",
        serde_json::json!({ "group": "Environment", "state": "Cathedral" }),
    )
    .expect("engine.audio_set_state");
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.audio_bus_set",
        serde_json::json!({ "bus": "SFX", "volume_db": -2.5 }),
    )
    .expect("engine.audio_bus_set");
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.audio_post_event",
        serde_json::json!({ "event": "Play_Footstep", "entity": hero_id }),
    )
    .expect("engine.audio_post_event");

    // Verify invalid bounce params return -32602
    let bad_frames = host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.audio_bounce_wav",
        serde_json::json!({ "out": "x.wav", "frames": 0 }),
    );
    assert_eq!(bad_frames.unwrap_err().0, -32602);
    let bad_viz = host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.audio_bounce_wav",
        serde_json::json!({ "out": "x.wav", "frames": 10, "viz_png": "" }),
    );
    assert_eq!(bad_viz.unwrap_err().0, -32602);

    // Bounce in Play mode WITHOUT event (must still capture looping SacredFountain audio cleanly!)
    let tmp_wav = std::env::temp_dir().join("codeclaw_audio_test_bounce.wav");
    let _ = std::fs::remove_file(&tmp_wav);
    let bounce = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.audio_bounce_wav",
            serde_json::json!({
                "out": tmp_wav.display().to_string(),
                "frames": 18
            }),
        )
        .expect("engine.audio_bounce_wav in Play");
    assert!(tmp_wav.is_file());
    assert!(
        bounce["rms_total"].as_f64().unwrap() > 0.005,
        "Play-mode bounce without explicit event must still capture active looping sources: {bounce}"
    );
    let _ = std::fs::remove_file(&tmp_wav);

    // Stop all voices via OpenRPC
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.audio_stop_all",
        serde_json::Value::Null,
    )
    .expect("engine.audio_stop_all");
    assert_eq!(host.audio.inspect_snapshot().active_voice_count, 0);

    // Stop Play -> 0 active voices and Edit world CrystalGate active again!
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
    let after_stop = host.audio.inspect_snapshot();
    assert_eq!(after_stop.active_voice_count, 0);
    assert!(host.state.world.is_effective_active(gate_id));

    // Bounce in Edit mode (must leave host cleanly in Edit mode afterward!)
    let edit_bounce = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.audio_bounce_wav",
            serde_json::json!({
                "out": tmp_wav.display().to_string(),
                "frames": 12,
                "event": "Play_Bell_Toll"
            }),
        )
        .expect("Edit-mode audio_bounce_wav");
    assert!(edit_bounce["rms_total"].as_f64().unwrap() > 0.01);
    assert!(!host.mode.is_playing(), "Edit-mode bounce must keep host in Edit mode");
    let _ = std::fs::remove_file(&tmp_wav);

    // 6. Verify AnimNotify Cue.Footstep fires ONCE per notify (no double-fire!) and distinguishes Stone vs Wood voxel!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::SetSimControl {
            control: SimControl::Play,
        },
        None,
    )
    .expect("Re-enter Play for footstep check");
    let seq_before_footstep = host
        .audio
        .inspect_snapshot()
        .recent_events
        .last()
        .map(|e| e.seq)
        .unwrap_or(0);
    // Move hero continuously so Run animation crosses 1 footstep notify
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharMove {
            entity: hero_id,
            wish_xz: [0.0, -1.0],
            jump: false,
            sprint: false,
            duration: Some(0.22),
        },
        None,
    )
    .expect("CharMove for footstep");
    step_and_flush(&mut host, &gpu, 14);
    let footstep_events: Vec<_> = host
        .audio
        .inspect_snapshot()
        .recent_events
        .into_iter()
        .filter(|e| e.seq > seq_before_footstep && e.kind == "wwise_emulated" && e.name == "Play_Footstep")
        .collect();
    assert_eq!(
        footstep_events.len(),
        1,
        "Single crossed Cue.Footstep.L AnimNotify must fire Play_Footstep exactly ONCE (got {:?})",
        footstep_events
    );
    // Hero is on Stone Courtyard floor (near BrickSoundWall Stone voxels, NOT Wood) -> Surface must be Stone!
    let surf = host
        .audio
        .object_switches
        .get(&hero_id.0)
        .and_then(|m| m.get("Surface"))
        .map(String::as_str);
    assert_eq!(surf, Some("Stone"));
}

/// Visual + Acoustic Waveform/Spectrogram showcase capture harness (`-- --ignored --nocapture`).
#[test]
#[ignore]
fn audio_capture_visual_and_spectrum_showcase_pngs() {
    let out_dir = std::env::var("CODECLAW_SHOWCASE_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let _ = std::fs::create_dir_all(&out_dir);

    let gpu = GpuContext::new_headless().expect("headless GPU");
    let new_host = |preset: &str| {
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
                name: preset.into(),
            },
            None,
        )
        .expect("load preset");
        host.state.settings.apply_hd2d_pbr_preset();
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

    // Shot 1: Audio Showcase Overview (closed CrystalGate Portal + intact BrickSoundWall + SacredFountain + Bell + Campfire)
    {
        let mut host = new_host("audio_showcase");
        host.enter_play();
        step_and_flush(&mut host, &gpu, 4);
        render_shot(&mut host, "audio_showcase_overview.png");
    }

    // Shot 2 + Shot 3: Acoustic Transition (Occluded -> Open CrystalGate Portal + Blast BrickSoundWall -> Bright Clear Spectrum!)
    {
        let mut host = new_host("audio_showcase");
        let hero_id = find_entity_by_name(&host, "ListenerHero");
        let wall_id = find_entity_by_name(&host, "BrickSoundWall");
        host.enter_play();
        step_and_flush(&mut host, &gpu, 4);
        let _ = host.audio.take_captured_frames();

        // Phase A (0.0 -> 0.5s): CrystalGate CLOSED + BrickSoundWall INTACT (heavily low-pass occluded!)
        step_and_flush(&mut host, &gpu, 30);
        let pcm_occluded = host.audio.take_captured_frames();

        // Phase B (0.5 -> 1.1s): Step on GateSensorTrigger -> CrystalGate opens + Play_GateOpen + Blast BrickSoundWall!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::CharTeleport {
                entity: hero_id,
                pos: [-1.8, 0.0, -2.0],
                edit_persistent: false,
            },
            None,
        )
        .unwrap();
        step_and_flush(&mut host, &gpu, 4);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::CharTeleport {
                entity: hero_id,
                pos: [-1.2, 0.0, -0.65],
                edit_persistent: false,
            },
            None,
        )
        .unwrap();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::DestructBlast {
                entity: Some(wall_id),
                world_center: [0.0, 0.75, 2.70],
                radius: 1.55,
                power: 16.0,
                edit_persistent: false,
            },
            None,
        )
        .unwrap();
        let _ = host.handle_audio_post_event("Play_Bell_Toll", None, Some([2.6, 1.4, -1.6]));
        step_and_flush(&mut host, &gpu, 36);
        let pcm_open = host.audio.take_captured_frames();

        // Render Shot 2: Visual 3D scene after CrystalGate Portal opened & BrickSoundWall blasted open!
        render_shot(&mut host, "audio_portal_open_obstruction.png");

        // Render Shot 3: Combined Stereo Waveform + Log-Frequency Spectrogram comparison PNG!
        let mut combined = Vec::with_capacity(pcm_occluded.len() + pcm_open.len());
        let split_frac = pcm_occluded.len() as f32 / (pcm_occluded.len() + pcm_open.len()).max(1) as f32;
        combined.extend_from_slice(&pcm_occluded);
        combined.extend_from_slice(&pcm_open);
        let rgba = render_waveform_spectrum_rgba8(
            &combined,
            host.audio.mix_rate(),
            960,
            540,
            &[split_frac],
        );
        let spec_path = out_dir.join("audio_waveform_occlusion_compare.png");
        image::RgbaImage::from_raw(960, 540, rgba)
            .unwrap()
            .save(&spec_path)
            .expect("save spectrum png");
        println!("Rendered {}", spec_path.display());
    }

    // Shot 4: gameplay_arena with live Footsteps / Shrine Heal / Gate Audio integration
    {
        let mut host = new_host("gameplay_arena");
        let player_id = find_entity_by_name(&host, "PlayerKnight");
        let bridge_id = find_entity_by_name(&host, "WoodenBridge");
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
        .unwrap();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::CharMove {
                entity: player_id,
                wish_xz: [0.0, -1.0],
                jump: false,
                sprint: false,
                duration: Some(0.45),
            },
            None,
        )
        .unwrap();
        step_and_flush(&mut host, &gpu, 38);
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
        .unwrap();
        step_and_flush(&mut host, &gpu, 24);
        render_shot(&mut host, "audio_gameplay_arena_live.png");
    }
}
