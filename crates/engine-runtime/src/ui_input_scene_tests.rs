use crate::host::EngineHost;
use crate::ui_bridge::build_world_ui_overlay_batch;
use engine_audio::{AudioSourceComp, measure_energy};
use engine_command::command::{CommandSource, EngineCommand, EngineQuery, SimControl};
use engine_ecs::components::{CustomDataComp, EntityId, GlobalTransform, Transform};
use engine_gpu::context::GpuContext;
use engine_input::TouchPhase;
use engine_ui::{UiCanvasComp, compute_ui_layout};
use glam::{Mat4, Vec3, Vec4};
use std::path::PathBuf;

fn workspace_scene_path(filename: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("scenes")
        .join(filename)
}

fn find_entity_by_name(host: &EngineHost, name: &str) -> EntityId {
    host.active_world()
        .list_entities(None)
        .into_iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("Entity '{name}' not found"))
        .id
}

fn entity_pos_in_active_world(host: &EngineHost, id: EntityId) -> [f32; 3] {
    let w = host.active_world();
    let e = w.hecs_entity(id).expect("entity handle");
    w.ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0.transform_point3(Vec3::ZERO).to_array())
        .or_else(|_| w.ecs.get::<&Transform>(e).map(|t| t.pos))
        .expect("entity transform")
}

fn entity_pos_in_edit_world(host: &EngineHost, id: EntityId) -> [f32; 3] {
    let e = host.state.world.hecs_entity(id).expect("edit entity handle");
    host.state
        .world
        .ecs
        .get::<&Transform>(e)
        .expect("edit transform")
        .pos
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

fn render_rgba_frame(host: &mut EngineHost, gpu: &GpuContext) -> (u32, u32, Vec<u8>) {
    host.run_sync_schedule(&gpu.device, &gpu.queue, None)
        .expect("run_sync_schedule");
    let eff_cam = host.effective_camera();
    let eff_settings = host.effective_render_settings();
    host.sync_scene_lighting(&eff_settings);
    let (vw, vh) = host.renderer.virtual_size();
    let sc = eff_settings.pixel_scale.max(1);
    host.sync_ui_overlay_to_renderer(&eff_cam, vw * sc, vh * sc);
    let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &eff_cam,
        &eff_settings,
        host.clock.sim_time as f32,
        sc,
    );
    (w, h, rgba)
}

fn assert_non_black_frame(w: u32, h: u32, rgba: &[u8], label: &str) {
    assert!(
        w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize,
        "{label}: invalid RGBA8 dimensions {w}x{h} (len={})",
        rgba.len()
    );
    let mut lit_pixels = 0usize;
    let mut min_luma = u32::MAX;
    let mut max_luma = 0u32;
    for px in rgba.chunks_exact(4) {
        let luma = (px[0] as u32) + (px[1] as u32) + (px[2] as u32);
        if px[0] > 12 || px[1] > 12 || px[2] > 12 {
            lit_pixels += 1;
        }
        min_luma = min_luma.min(luma);
        max_luma = max_luma.max(luma);
    }
    assert!(
        lit_pixels > 200,
        "{label}: rendered frame looks blank/black (lit_pixels={lit_pixels}, total={})",
        (w * h) as usize
    );
    assert!(
        max_luma > min_luma + 20,
        "{label}: rendered frame lacks visual contrast (min_luma={min_luma}, max_luma={max_luma})"
    );
}

fn find_ui_node_in_inspect<'a>(
    inspect: &'a serde_json::Value,
    canvas_name: &str,
    node_id: &str,
) -> Option<&'a serde_json::Value> {
    let canvases = inspect.get("canvases")?.as_array()?;
    let canvas_entry = canvases
        .iter()
        .find(|c| c.get("name").and_then(|v| v.as_str()) == Some(canvas_name))?;
    let nodes = canvas_entry
        .get("canvas")?
        .get("nodes")?
        .as_array()?;
    nodes
        .iter()
        .find(|n| n.get("id").and_then(|v| v.as_str()) == Some(node_id))
}

fn project_beacon_world_anchor_rect(
    host: &EngineHost,
    canvas_entity: EntityId,
    viewport_w: u32,
    viewport_h: u32,
) -> Option<engine_ui::UiRect> {
    let world = host.active_world();
    let e = world.hecs_entity(canvas_entity)?;
    let canvas = world.ecs.get::<&UiCanvasComp>(e).ok()?;
    let cam = host.effective_camera();
    let u = cam.build_uniform(viewport_w.max(1), viewport_h.max(1), 0.0);
    let view = Mat4::from_cols_array_2d(&u.view);
    let proj = Mat4::from_cols_array_2d(&u.proj);
    let laid = compute_ui_layout(&canvas, viewport_w, viewport_h, |ent_opt, offset| {
        let base = ent_opt
            .and_then(|eid| world.hecs_entity(EntityId(eid)))
            .and_then(|he| {
                world
                    .ecs
                    .get::<&GlobalTransform>(he)
                    .ok()
                    .map(|g| g.0.transform_point3(Vec3::ZERO))
                    .or_else(|| {
                        world
                            .ecs
                            .get::<&Transform>(he)
                            .ok()
                            .map(|t| Vec3::from(t.pos))
                    })
            })
            .unwrap_or(Vec3::ZERO);
        let wp = base + Vec3::from(offset);
        let clip = proj * view * Vec4::new(wp.x, wp.y, wp.z, 1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if !ndc.is_finite() {
            return None;
        }
        let sx = (ndc.x * 0.5 + 0.5) * viewport_w.max(1) as f32;
        let sy = (0.5 - ndc.y * 0.5) * viewport_h.max(1) as f32;
        Some([sx, sy])
    });
    laid.into_iter().find(|n| n.id == "beacon_tag").map(|n| n.rect)
}

#[test]
fn ui_input_sandbox_scene_multicanvas_world_anchor_focus_block_and_touch() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let scene_path = workspace_scene_path("ui_input_sandbox.ron");
    assert!(
        scene_path.exists(),
        "Expected ui_input_sandbox.ron at {}",
        scene_path.display()
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        640,
        360,
        Some(&scene_path),
    );
    host.install_test_samples();
    host.preview_game_camera = true;
    host.adopt_primary_camera();

    let p1_id = find_entity_by_name(&host, "PlayerHeroP1");
    let p2_id = find_entity_by_name(&host, "PlayerHeroP2");
    let beacon_id = find_entity_by_name(&host, "FloatingBeacon");
    let base_canvas_id = find_entity_by_name(&host, "BaseHudCanvas");

    let edit_p1_pos = entity_pos_in_edit_world(&host, p1_id);
    let edit_p2_pos = entity_pos_in_edit_world(&host, p2_id);
    let edit_beacon_pos = entity_pos_in_edit_world(&host, beacon_id);

    // 1. Enter Play mode and settle 2 frames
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
    step_and_flush(&mut host, &gpu, 2);

    // 2. Verify `engine.ui_inspect` lists both canvases & expected widget nodes
    let inspect_initial = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.ui_inspect",
            serde_json::Value::Null,
        )
        .expect("engine.ui_inspect");
    assert_eq!(
        inspect_initial["canvas_count"].as_u64(),
        Some(2),
        "Expected 2 canvases (BaseHudCanvas + ModalOverlayCanvas): {inspect_initial}"
    );
    for (cname, nid) in [
        ("BaseHudCanvas", "hud_panel"),
        ("BaseHudCanvas", "hud_status_lbl"),
        ("BaseHudCanvas", "hud_energy_bar"),
        ("BaseHudCanvas", "hud_emblem_img"),
        ("BaseHudCanvas", "hud_action_btn"),
        ("BaseHudCanvas", "base_underlay_btn"),
        ("BaseHudCanvas", "beacon_tag"),
        ("ModalOverlayCanvas", "modal_panel"),
        ("ModalOverlayCanvas", "modal_status_lbl"),
        ("ModalOverlayCanvas", "modal_confirm_btn"),
    ] {
        assert!(
            find_ui_node_in_inspect(&inspect_initial, cname, nid).is_some(),
            "Missing UI node '{nid}' on '{cname}'"
        );
    }

    // 3. Verify Z-order click occlusion & UI pointer focus blocking:
    //    `modal_confirm_btn` (layer 10) overlaps `base_underlay_btn` (layer 0) at BottomRight.
    let (vp_w, vp_h) = host.last_viewport_size();
    let overlap_x = vp_w as f32 - 94.0;
    let overlap_y = vp_h as f32 - 44.0;
    {
        let eff_cam = host.effective_camera();
        let batch = build_world_ui_overlay_batch(
            host.active_world(),
            &eff_cam,
            vp_w,
            vp_h,
            [overlap_x, overlap_y],
            true,
            true,
        );
        assert_eq!(
            batch.hovered_node_id.as_deref(),
            Some("modal_confirm_btn"),
            "Higher layer_order ModalOverlayCanvas button must occlude BaseHudCanvas underlay button"
        );
        assert_eq!(batch.clicked_events.len(), 1);
        assert_eq!(batch.clicked_events[0].node_id, "modal_confirm_btn");
    }

    // Perform live mouse click on the overlapping modal button:
    // Must fire `modal_confirm_btn` (NOT `base_underlay_btn`) AND block `primary_fire` via UI pointer capture!
    host.input.set_mouse_pos(overlap_x, overlap_y);
    host.input.set_mouse_button(0, true);
    step_and_flush(&mut host, &gpu, 1);
    let primary_fire_blocked_on_ui = host
        .enhanced_input
        .player(0)
        .action_state("primary_fire")
        .map(|s| s.triggered)
        .unwrap_or(false);
    assert!(
        !primary_fire_blocked_on_ui,
        "Clicking a UI button must set ui_consumed_pointer and block primary_fire!"
    );
    host.input.set_mouse_button(0, false);
    step_and_flush(&mut host, &gpu, 1);
    {
        let pw = host.play_world.as_ref().expect("play_world");
        let e = pw.hecs_entity(p1_id).unwrap();
        let cd = pw.ecs.get::<&CustomDataComp>(e).expect("PlayerHeroP1 CustomDataComp");
        assert_eq!(cd.values.get("modal_clicks"), Some(&serde_json::json!(1)));
        assert_eq!(cd.values.get("underlay_clicks"), Some(&serde_json::json!(0)));
        assert_eq!(
            cd.values.get("last_clicked"),
            Some(&serde_json::json!("modal_confirm_btn"))
        );
    }

    // Clicking empty viewport space (bottom-left, outside all UI widgets) must let `primary_fire` through!
    host.input.set_mouse_pos(56.0, vp_h as f32 - 36.0);
    host.input.set_mouse_button(0, true);
    step_and_flush(&mut host, &gpu, 1);
    let primary_fire_open_space = host
        .enhanced_input
        .player(0)
        .action_state("primary_fire")
        .map(|s| s.triggered)
        .unwrap_or(false);
    assert!(
        primary_fire_open_space,
        "Clicking empty viewport space must NOT be blocked by UI focus!"
    );
    host.input.set_mouse_button(0, false);
    step_and_flush(&mut host, &gpu, 1);

    // 4. Programmatic RPC `engine.ui_click` on `hud_action_btn` -> Luau updates label & progress bar!
    let click_res = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.ui_click",
            serde_json::json!({ "node_id": "hud_action_btn" }),
        )
        .expect("engine.ui_click hud_action_btn");
    assert_eq!(click_res["clicked"].as_str(), Some("hud_action_btn"));
    step_and_flush(&mut host, &gpu, 2);

    let inspect_after_click = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.ui_inspect",
            serde_json::Value::Null,
        )
        .expect("engine.ui_inspect after click");
    let status_node =
        find_ui_node_in_inspect(&inspect_after_click, "BaseHudCanvas", "hud_status_lbl")
            .expect("hud_status_lbl");
    assert_eq!(status_node["text"].as_str(), Some("ACTION CLICKS: 1"));
    let bar_node =
        find_ui_node_in_inspect(&inspect_after_click, "BaseHudCanvas", "hud_energy_bar")
            .expect("hud_energy_bar");
    let bar_val = bar_node["value"].as_f64().unwrap_or(0.0);
    assert!(
        (bar_val - 0.50).abs() < 1e-3,
        "hud_energy_bar must increase from 0.25 -> 0.50 after click (got {bar_val})"
    );
    let modal_lbl =
        find_ui_node_in_inspect(&inspect_after_click, "ModalOverlayCanvas", "modal_status_lbl")
            .expect("modal_status_lbl");
    assert_eq!(modal_lbl["text"].as_str(), Some("MODAL OK x1"));

    // 5. Verify `WorldAnchor` tracks moving 3D `FloatingBeacon` and GPU renders non-empty UI overlay pixels
    let anchor_rect_a = project_beacon_world_anchor_rect(&host, base_canvas_id, vp_w, vp_h)
        .expect("beacon_tag WorldAnchor must project in front of camera at frame A");
    let beacon_pos_a = entity_pos_in_active_world(&host, beacon_id);
    step_and_flush(&mut host, &gpu, 25);
    let anchor_rect_b = project_beacon_world_anchor_rect(&host, base_canvas_id, vp_w, vp_h)
        .expect("beacon_tag WorldAnchor must project in front of camera at frame B");
    let beacon_pos_b = entity_pos_in_active_world(&host, beacon_id);
    let beacon_3d_disp = Vec3::from(beacon_pos_b).distance(Vec3::from(beacon_pos_a));
    let anchor_2d_disp = (anchor_rect_b.x - anchor_rect_a.x).hypot(anchor_rect_b.y - anchor_rect_a.y);
    assert!(
        beacon_3d_disp > 0.20,
        "FloatingBeacon must move in 3D during Play (disp={beacon_3d_disp})"
    );
    assert!(
        anchor_2d_disp > 2.0,
        "WorldAnchor beacon_tag must follow moving FloatingBeacon across screen space (2D disp={anchor_2d_disp}, A={anchor_rect_a:?}, B={anchor_rect_b:?})"
    );

    let (rw, rh, rgba) = render_rgba_frame(&mut host, &gpu);
    assert_non_black_frame(rw, rh, &rgba, "ui_input_sandbox");
    // Verify bright green pixels from `hud_energy_bar` ([76, 232, 134]) rendered into the top-left HUD
    let mut green_bar_px = 0usize;
    for y in 66..96.min(rh) {
        for x in 20..124.min(rw) {
            let idx = ((y * rw + x) * 4) as usize;
            let (r, g, b) = (rgba[idx], rgba[idx + 1], rgba[idx + 2]);
            if g > 175 && r < 125 && b < 175 {
                green_bar_px += 1;
            }
        }
    }
    assert!(
        green_bar_px > 120,
        "UI overlay must composite green hud_energy_bar pixels into rendered RGBA8 frame (got {green_bar_px})"
    );

    // 6. Verify 2-player local input isolation (`player_index` 0 vs 1) via Virtual Gamepad slot 1
    let p1_before_p2 = entity_pos_in_active_world(&host, p1_id);
    let p2_before_p2 = entity_pos_in_active_world(&host, p2_id);
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.input_gamepad",
        serde_json::json!({ "op": "stick", "slot": 1, "right": false, "x": 0.9, "y": 0.0 }),
    )
    .expect("gamepad slot 1 stick");
    step_and_flush(&mut host, &gpu, 18);
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.input_gamepad",
        serde_json::json!({ "op": "disconnect", "slot": 1 }),
    )
    .expect("gamepad slot 1 disconnect");
    // Allow PlayerHeroP2's KCC horizontal inertia to decelerate to a full stop before Step 7
    step_and_flush(&mut host, &gpu, 20);

    let p1_after_p2 = entity_pos_in_active_world(&host, p1_id);
    let p2_after_p2 = entity_pos_in_active_world(&host, p2_id);
    let p2_move_dist = (p2_after_p2[0] - p2_before_p2[0]).hypot(p2_after_p2[2] - p2_before_p2[2]);
    let p1_iso_drift = (p1_after_p2[0] - p1_before_p2[0]).hypot(p1_after_p2[2] - p1_before_p2[2]);
    assert!(
        p2_move_dist > 0.35,
        "Gamepad slot 1 stick must drive PlayerHeroP2 KCC movement (disp={p2_move_dist})"
    );
    assert!(
        p1_iso_drift < 0.05,
        "Gamepad slot 1 must NOT move PlayerHeroP1 (drift={p1_iso_drift})"
    );

    // 7. Verify `TouchInputState` virtual twin-stick drives PlayerHeroP1 KCC while PlayerHeroP2 stays isolated
    let p1_before_touch = entity_pos_in_active_world(&host, p1_id);
    let p2_before_touch = entity_pos_in_active_world(&host, p2_id);
    // Mark slot 0 virtual so hardware XInput polling on Windows does not overwrite TouchInputState
    host.enhanced_input
        .set_virtual_gamepad_connected(0, true, Some("TouchVirtualPad"));
    host.on_touch(1, TouchPhase::Started, 0.20, 0.70);
    host.on_touch(1, TouchPhase::Moved, 0.34, 0.70);
    assert!(
        host.touch_input.move_axis[0] > 0.8,
        "Left virtual touch stick drag must produce strong +X axis (got {:?})",
        host.touch_input.move_axis
    );
    step_and_flush(&mut host, &gpu, 18);
    host.on_touch(1, TouchPhase::Ended, 0.34, 0.70);
    host.enhanced_input
        .set_virtual_gamepad_connected(0, false, None);
    step_and_flush(&mut host, &gpu, 2);

    let p1_after_touch = entity_pos_in_active_world(&host, p1_id);
    let p2_after_touch = entity_pos_in_active_world(&host, p2_id);
    let p1_touch_dist =
        (p1_after_touch[0] - p1_before_touch[0]).hypot(p1_after_touch[2] - p1_before_touch[2]);
    let p2_touch_drift =
        (p2_after_touch[0] - p2_before_touch[0]).hypot(p2_after_touch[2] - p2_before_touch[2]);
    assert!(
        p1_touch_dist > 0.35,
        "TouchInputState virtual stick must drive PlayerHeroP1 KCC (disp={p1_touch_dist})"
    );
    assert!(
        p2_touch_drift < 0.05,
        "TouchInputState (slot 0) must NOT move PlayerHeroP2 (drift={p2_touch_drift})"
    );

    // 8. Verify `stop_play()` lossless Edit-world rollback
    host.stop_play();
    assert!(host.play_world.is_none());
    assert!(!host.mode.is_playing());
    assert!(
        Vec3::from(entity_pos_in_edit_world(&host, p1_id)).distance(Vec3::from(edit_p1_pos)) < 1e-4,
        "PlayerHeroP1 Edit transform must roll back cleanly"
    );
    assert!(
        Vec3::from(entity_pos_in_edit_world(&host, p2_id)).distance(Vec3::from(edit_p2_pos)) < 1e-4,
        "PlayerHeroP2 Edit transform must roll back cleanly"
    );
    assert!(
        Vec3::from(entity_pos_in_edit_world(&host, beacon_id)).distance(Vec3::from(edit_beacon_pos))
            < 1e-4,
        "FloatingBeacon Edit transform must roll back cleanly"
    );
    let inspect_after_stop = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.ui_inspect",
            serde_json::Value::Null,
        )
        .expect("engine.ui_inspect after stop");
    assert_eq!(
        find_ui_node_in_inspect(&inspect_after_stop, "BaseHudCanvas", "hud_status_lbl")
            .and_then(|n| n["text"].as_str()),
        Some("ACTION CLICKS: 0")
    );
}

#[test]
fn audio_showcase_scene_ron_cones_rtpc_and_render() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let scene_path = workspace_scene_path("audio_showcase.ron");
    assert!(
        scene_path.exists(),
        "Expected audio_showcase.ron at {}",
        scene_path.display()
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        480,
        300,
        Some(&scene_path),
    );
    host.install_test_samples();
    host.preview_game_camera = true;
    host.adopt_primary_camera();

    let hero_id = find_entity_by_name(&host, "ListenerHero");
    let fountain_id = find_entity_by_name(&host, "SacredFountain");
    let campfire_id = find_entity_by_name(&host, "CourtyardCampfire");
    let edit_hero_pos = entity_pos_in_edit_world(&host, hero_id);

    // 1. Enter Play mode & warm up spatial voices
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
    step_and_flush(&mut host, &gpu, 12);

    // 2. Exercise `EngineCommand::AudioSetRtpc` (global & per-entity)
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::AudioSetRtpc {
            name: "FireIntensity".into(),
            value: 0.85,
            entity: None,
        },
        None,
    )
    .expect("AudioSetRtpc FireIntensity");
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::AudioSetRtpc {
            name: "PlayerSpeed".into(),
            value: 4.5,
            entity: Some(hero_id),
        },
        None,
    )
    .expect("AudioSetRtpc PlayerSpeed");

    // 3. Verify directional cone attenuation on SacredFountain inside Cathedral Hall:
    //    Stop currently playing voices, isolate SacredFountain with a narrow -Z cone, and restart it so
    //    `PlayVoiceRequest` picks up the cone parameters cleanly.
    let _ = campfire_id;
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::AudioStopAll,
        None,
    )
    .expect("AudioStopAll before cone isolation");
    {
        let pw = host.play_world.as_mut().expect("play_world");
        let other_sources: Vec<EntityId> = pw
            .list_entities(None)
            .into_iter()
            .map(|e| e.id)
            .filter(|&id| id != fountain_id && pw.get_comp::<AudioSourceComp>(id).is_some())
            .collect();
        for oid in other_sources {
            if let Some(he) = pw.hecs_entity(oid) {
                if let Ok(mut src) = pw.ecs.get::<&mut AudioSourceComp>(he) {
                    src.play_on_start = false;
                }
            }
        }
        let fe = pw.hecs_entity(fountain_id).unwrap();
        let mut f_src = pw.ecs.get::<&mut AudioSourceComp>(fe).unwrap();
        f_src.cone_inner_deg = 45.0;
        f_src.cone_outer_deg = 90.0;
        f_src.cone_outer_gain_db = -24.0;
        f_src.runtime.started_on_play = false;
        f_src.runtime.playing_id = None;
    }

    // On-axis: ListenerHero 1.5m in front of SacredFountain ([2.6, 0.65, -0.65] -> -Z = [2.6, 0.0, -2.15])
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharTeleport {
            entity: hero_id,
            pos: [2.6, 0.0, -2.15],
            edit_persistent: false,
        },
        None,
    )
    .expect("Teleport on-axis");
    step_and_flush(&mut host, &gpu, 10);
    let _ = host.audio.take_captured_frames();
    step_and_flush(&mut host, &gpu, 20);
    let on_axis_pcm = host.audio.take_captured_frames();
    let on_axis_energy = measure_energy(&on_axis_pcm);

    // Off-axis: ListenerHero 1.5m directly behind SacredFountain ([2.6, 0.0, 0.85], still inside CathedralAudioRoom)
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharTeleport {
            entity: hero_id,
            pos: [2.6, 0.0, 0.85],
            edit_persistent: false,
        },
        None,
    )
    .expect("Teleport off-axis");
    step_and_flush(&mut host, &gpu, 10);
    let _ = host.audio.take_captured_frames();
    step_and_flush(&mut host, &gpu, 20);
    let off_axis_pcm = host.audio.take_captured_frames();
    let off_axis_energy = measure_energy(&off_axis_pcm);

    assert!(
        on_axis_energy.rms_total > 0.005,
        "On-axis SacredFountain must produce audible signal (rms={})",
        on_axis_energy.rms_total
    );
    assert!(
        on_axis_energy.rms_total > off_axis_energy.rms_total * 2.0,
        "Directional cone (-24dB outer) must attenuate off-axis audio (on_rms={}, off_rms={})",
        on_axis_energy.rms_total,
        off_axis_energy.rms_total
    );

    // 4. Verify `engine.query` (`AudioInspect`) reflects active voices, room, soundbank, and RTPC
    let audio_info = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::AudioInspect).unwrap(),
        )
        .expect("engine.query AudioInspect");
    assert!(
        audio_info["active_voice_count"].as_u64().unwrap_or(0) >= 1,
        "AudioInspect must report active voices: {audio_info}"
    );
    assert!(
        audio_info["active_rooms"].as_u64().unwrap_or(0) >= 1,
        "AudioInspect must report CathedralAudioRoom: {audio_info}"
    );
    assert!(
        audio_info["loaded_banks"]
            .as_array()
            .map(|arr| arr.iter().any(|b| b.as_str() == Some("Main.bnk")))
            .unwrap_or(false),
        "AudioInspect must list Main.bnk: {audio_info}"
    );
    let rtpc_fire = audio_info["global_rtpcs"]["FireIntensity"]
        .as_f64()
        .unwrap_or(0.0);
    assert!(
        (rtpc_fire - 0.85).abs() < 1e-3,
        "AudioInspect must report FireIntensity RTPC=0.85 (got {rtpc_fire})"
    );

    // 5. Render a non-black RGBA8 frame
    let (rw, rh, rgba) = render_rgba_frame(&mut host, &gpu);
    assert_non_black_frame(rw, rh, &rgba, "audio_showcase");

    // 6. Verify `stop_play()` rollback
    host.stop_play();
    assert!(host.play_world.is_none());
    assert_eq!(host.audio.inspect_snapshot().active_voice_count, 0);
    assert!(
        Vec3::from(entity_pos_in_edit_world(&host, hero_id)).distance(Vec3::from(edit_hero_pos))
            < 1e-4,
        "ListenerHero Edit position must be restored on stop_play()"
    );
    let edit_cone = host
        .state
        .world
        .ecs
        .get::<&AudioSourceComp>(host.state.world.hecs_entity(fountain_id).unwrap())
        .unwrap()
        .cone_inner_deg;
    assert!(
        (edit_cone - 360.0).abs() < 1e-3,
        "SacredFountain Edit cone_inner_deg must remain untouched at 360.0 (got {edit_cone})"
    );
}

#[test]
fn gameplay_arena_scene_ron_patrol_nav_and_render() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let scene_path = workspace_scene_path("gameplay_arena.ron");
    assert!(
        scene_path.exists(),
        "Expected gameplay_arena.ron at {}",
        scene_path.display()
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        480,
        300,
        Some(&scene_path),
    );
    host.install_test_samples();
    host.preview_game_camera = true;
    host.adopt_primary_camera();

    let player_id = find_entity_by_name(&host, "PlayerKnight");
    let guard_id = find_entity_by_name(&host, "PatrolGuard");
    let golem_id = find_entity_by_name(&host, "ChaserGolem");
    let shrine_id = find_entity_by_name(&host, "HealShrineTrigger");

    let edit_player_pos = entity_pos_in_edit_world(&host, player_id);
    let edit_guard_pos = entity_pos_in_edit_world(&host, guard_id);
    let edit_golem_pos = entity_pos_in_edit_world(&host, golem_id);

    // 1. Enter Play mode and step frames for NavGrid auto-bake & NavAgent patrol/follow steering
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
    step_and_flush(&mut host, &gpu, 45);

    // 2. Verify NavGrid & NavAgent patrol/follow movement via `engine.query` (`NavInspect`)
    let nav_grid_info = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::NavInspect { entity: None }).unwrap(),
        )
        .expect("NavInspect grid");
    assert_eq!(nav_grid_info["kind"].as_str(), Some("nav_grid"));
    assert!(
        nav_grid_info["snapshot"]["walkable_spans"]
            .as_u64()
            .unwrap_or(0)
            > 100,
        "ArenaNavGrid must bake walkable spans on Play entry: {nav_grid_info}"
    );

    let guard_nav = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::NavInspect {
                entity: Some(guard_id),
            })
            .unwrap(),
        )
        .expect("NavInspect PatrolGuard");
    assert_eq!(guard_nav["kind"].as_str(), Some("nav_agent"));

    let golem_nav = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::NavInspect {
                entity: Some(golem_id),
            })
            .unwrap(),
        )
        .expect("NavInspect ChaserGolem");
    assert_eq!(golem_nav["kind"].as_str(), Some("nav_agent"));

    let guard_pos_now = entity_pos_in_active_world(&host, guard_id);
    let golem_pos_now = entity_pos_in_active_world(&host, golem_id);
    let guard_disp =
        (guard_pos_now[0] - edit_guard_pos[0]).hypot(guard_pos_now[2] - edit_guard_pos[2]);
    let golem_disp =
        (golem_pos_now[0] - edit_golem_pos[0]).hypot(golem_pos_now[2] - edit_golem_pos[2]);
    assert!(
        guard_disp > 0.45,
        "PatrolGuard NavAgent must patrol across arena (disp={guard_disp}, pos={guard_pos_now:?})"
    );
    assert!(
        golem_disp > 0.30,
        "ChaserGolem NavAgent must pursue PlayerKnight (disp={golem_disp}, pos={golem_pos_now:?})"
    );

    // 3. Verify `TriggerVolumeComp` inspection via `engine.query` (`TriggerInspect`) & live firing
    let all_triggers = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::TriggerInspect { entity: None }).unwrap(),
        )
        .expect("TriggerInspect all");
    let trig_arr = all_triggers.as_array().expect("TriggerInspect array");
    assert_eq!(
        trig_arr.len(),
        3,
        "gameplay_arena.ron must expose 3 TriggerVolumeComp entities"
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::CharTeleport {
            entity: player_id,
            pos: [-3.9, 0.72, -3.35],
            edit_persistent: false,
        },
        None,
    )
    .expect("Teleport onto HealShrineTrigger");
    step_and_flush(&mut host, &gpu, 4);

    let shrine_info = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::TriggerInspect {
                entity: Some(shrine_id),
            })
            .unwrap(),
        )
        .expect("TriggerInspect HealShrineTrigger");
    assert!(
        shrine_info["snapshot"]["trigger_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "HealShrineTrigger must record trigger_count >= 1 after player entry: {shrine_info}"
    );

    // 4. Render a non-black RGBA8 frame
    let (rw, rh, rgba) = render_rgba_frame(&mut host, &gpu);
    assert_non_black_frame(rw, rh, &rgba, "gameplay_arena");

    // 5. Verify `stop_play()` lossless Edit-world rollback
    host.stop_play();
    assert!(host.play_world.is_none());
    assert!(
        Vec3::from(entity_pos_in_edit_world(&host, player_id)).distance(Vec3::from(edit_player_pos))
            < 1e-4,
        "PlayerKnight Edit transform must roll back cleanly"
    );
    assert!(
        Vec3::from(entity_pos_in_edit_world(&host, guard_id)).distance(Vec3::from(edit_guard_pos))
            < 1e-4,
        "PatrolGuard Edit transform must roll back cleanly"
    );
    assert!(
        Vec3::from(entity_pos_in_edit_world(&host, golem_id)).distance(Vec3::from(edit_golem_pos))
            < 1e-4,
        "ChaserGolem Edit transform must roll back cleanly"
    );
}
