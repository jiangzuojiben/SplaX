use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand};
use engine_curve::{
    SplineComp, SplineFollowerComp, SplineLoopMode, SplineSweepComp, SweepProfile,
};
use engine_ecs::components::{DirectionalLightComp, EntityId, Transform};
use engine_gpu::context::GpuContext;
use engine_samples::builtin_world_by_name;
use engine_scene::scene_doc::{SceneDoc, resolve_entity_local_asset};
use engine_terrain::TerrainSplineKind;
use engine_vfx::{
    PaletteAlignMode, RibbonRenderMode, RibbonTrailComp, SimulationSpace, SubEmitterTrigger,
    SurfaceMaterialComp, VfxEmitterComp,
};
use serde_json::json;
use std::path::PathBuf;

fn repo_scene_path(file_name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("scenes")
        .join(file_name)
}

fn load_scene_or_preset(
    host: &mut EngineHost,
    gpu: &GpuContext,
    scene_file: &str,
    preset_name: &str,
) {
    let path = repo_scene_path(scene_file);
    let doc = if path.exists() {
        SceneDoc::load_from_path(&path)
            .unwrap_or_else(|e| panic!("Failed to load scene {}: {e}", path.display()))
    } else {
        let world = builtin_world_by_name(preset_name)
            .unwrap_or_else(|| panic!("Preset '{preset_name}' not found"));
        SceneDoc::from_world(&world)
    };
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadSceneDoc { doc, reframe: true },
        None,
    )
    .unwrap_or_else(|e| panic!("LoadSceneDoc failed for {scene_file}: {e}"));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
}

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

fn render_non_black_pixel_count(host: &mut EngineHost, gpu: &GpuContext) -> usize {
    let eff_cam = host.effective_camera();
    let eff_settings = host.effective_render_settings();
    host.sync_scene_lighting(&eff_settings);
    let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &eff_cam,
        &eff_settings,
        host.clock.sim_time as f32,
        2,
    );
    assert!(
        w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize,
        "Invalid rendered frame dimensions: {w}x{h} ({} bytes)",
        rgba.len()
    );
    rgba.chunks_exact(4)
        .filter(|px| px[0] > 18 || px[1] > 18 || px[2] > 18)
        .count()
}

fn entity_transform(host: &EngineHost, id: EntityId) -> Transform {
    let w = host.active_world();
    let e = w.hecs_entity(id).expect("entity exists");
    *w.ecs.get::<&Transform>(e).expect("Transform")
}

#[test]
fn curve_spline_lab_scene_sweeps_followers_undo_and_render() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        None,
    );
    load_scene_or_preset(&mut host, &gpu, "curve_spline_lab.ron", "curve_spline_lab");

    let terrain_id = find_entity_by_name(&host, "LabTerrain");
    let road_spline_id = find_entity_by_name(&host, "TerrainRoadSpline");
    let circle_id = find_entity_by_name(&host, "SplineCircleLoop");
    let rect_id = find_entity_by_name(&host, "SplineRoundedRectBeam");
    let ribbon_id = find_entity_by_name(&host, "SplineRibbonBanner");
    let poly_id = find_entity_by_name(&host, "SplinePolygonHexRail");

    let loop_follower_id = find_entity_by_name(&host, "FollowerLoopOrb");
    let pingpong_follower_id = find_entity_by_name(&host, "FollowerPingPongCart");
    let once_follower_id = find_entity_by_name(&host, "FollowerOnceReverseShuttle");

    // 1. Verify all 4 SweepProfile variants exist and bake non-empty splats
    let mut saw_circle = false;
    let mut saw_rounded_rect = false;
    let mut saw_ribbon = false;
    let mut saw_polygon = false;
    let res = host.state.bake_resolution.clamp(0.05, 0.35);

    for sweep_id in [circle_id, rect_id, ribbon_id, poly_id] {
        {
            let e = host.state.world.hecs_entity(sweep_id).unwrap();
            let sweep = host
                .state
                .world
                .ecs
                .get::<&SplineSweepComp>(e)
                .expect("SplineSweepComp");
            match sweep.profile {
                SweepProfile::Circle => saw_circle = true,
                SweepProfile::RoundedRect { .. } => saw_rounded_rect = true,
                SweepProfile::Ribbon { .. } => saw_ribbon = true,
                SweepProfile::Polygon2D { .. } => saw_polygon = true,
            }
        }
        let (aid, _, _, _) =
            resolve_entity_local_asset(&host.state.world, sweep_id, &mut host.state.assets, res)
                .unwrap_or_else(|| panic!("Sweep entity {} failed to resolve baked asset", sweep_id.0));
        let splat_len = host
            .state
            .assets
            .get(aid)
            .map(|a| a.splats.len())
            .unwrap_or(0);
        assert!(
            splat_len > 20,
            "Sweep entity {} should bake > 20 splats, got {splat_len}",
            sweep_id.0
        );
    }
    assert!(
        saw_circle && saw_rounded_rect && saw_ribbon && saw_polygon,
        "Scene must cover all 4 SweepProfile variants"
    );
    assert!(
        host.pool.splat_count > 1000,
        "GPU splat pool must contain terrain + 4 spline sweeps + follower markers (got {})",
        host.pool.splat_count
    );

    // 2. Verify `SplineApplyToTerrain` stamps `TerrainRoadSpline` onto `LabTerrain`
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Rpc,
        EngineCommand::SplineApplyToTerrain {
            spline_entity: road_spline_id,
            terrain_entity: terrain_id,
            kind: TerrainSplineKind::Road,
            depth: 0.22,
            falloff: 0.85,
            biome_id: Some(1),
            flow_speed: None,
        },
        None,
    )
    .expect("SplineApplyToTerrain should succeed");

    // 3. Verify `EngineCommand::SplineMovePoint` + Undo + Redo
    let orig_pt = {
        let e = host.state.world.hecs_entity(rect_id).unwrap();
        host.state
            .world
            .ecs
            .get::<&SplineComp>(e)
            .unwrap()
            .spline
            .points[1]
            .pos
    };
    let moved_pt = [orig_pt[0], orig_pt[1] + 0.9, orig_pt[2]];
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::SplineMovePoint {
            entity: rect_id,
            index: 1,
            pos: moved_pt,
            handle_in: None,
            handle_out: None,
            radius: None,
            width: None,
            bank_deg: None,
        },
        None,
    )
    .expect("SplineMovePoint");

    let insp_moved = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.spline_inspect",
            json!({ "entity": rect_id.0 }),
        )
        .expect("engine.spline_inspect after move");
    let moved_y = insp_moved["points"][1]["pos"][1].as_f64().unwrap() as f32;
    assert!(
        (moved_y - moved_pt[1]).abs() < 1e-4,
        "SplineMovePoint must update point[1].y to {}, got {moved_y}",
        moved_pt[1]
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::Undo { steps: 1 },
        None,
    )
    .expect("Undo SplineMovePoint");
    let after_undo_y = {
        let e = host.state.world.hecs_entity(rect_id).unwrap();
        host.state
            .world
            .ecs
            .get::<&SplineComp>(e)
            .unwrap()
            .spline
            .points[1]
            .pos[1]
    };
    assert!(
        (after_undo_y - orig_pt[1]).abs() < 1e-4,
        "Undo must restore point[1].y to {}, got {after_undo_y}",
        orig_pt[1]
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::Redo { steps: 1 },
        None,
    )
    .expect("Redo SplineMovePoint");
    let after_redo_y = {
        let e = host.state.world.hecs_entity(rect_id).unwrap();
        host.state
            .world
            .ecs
            .get::<&SplineComp>(e)
            .unwrap()
            .spline
            .points[1]
            .pos[1]
    };
    assert!(
        (after_redo_y - moved_pt[1]).abs() < 1e-4,
        "Redo must reapply point[1].y to {}, got {after_redo_y}",
        moved_pt[1]
    );

    // Restore original point before Play assertions
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::Undo { steps: 1 },
        None,
    )
    .expect("Restore original spline point");

    let edit_loop_tr = entity_transform(&host, loop_follower_id);
    let edit_pingpong_tr = entity_transform(&host, pingpong_follower_id);
    let edit_once_tr = entity_transform(&host, once_follower_id);

    // 4. Enter Play mode and verify Loop, PingPong (+ banking), and reverse Once (+ banking)
    host.enter_play();
    step_and_flush(&mut host, &gpu, 20);

    {
        let pw = host.play_world.as_ref().expect("play_world active");

        let lf = pw
            .ecs
            .get::<&SplineFollowerComp>(pw.hecs_entity(loop_follower_id).unwrap())
            .unwrap();
        assert_eq!(lf.loop_mode, SplineLoopMode::Loop);
        assert!(lf.runtime.current_distance > 1.0 && !lf.runtime.finished);

        let pp_e = pw.hecs_entity(pingpong_follower_id).unwrap();
        let pp = pw.ecs.get::<&SplineFollowerComp>(pp_e).unwrap();
        let pp_tr = *pw.ecs.get::<&Transform>(pp_e).unwrap();
        assert_eq!(pp.loop_mode, SplineLoopMode::PingPong);
        assert!(pp.apply_bank);
        assert!(
            pp.runtime.current_distance > 1.5 && pp.runtime.direction > 0.0,
            "PingPong follower should advance forward initially: {:?}",
            pp.runtime
        );
        assert!(
            pp_tr.rot_deg[0].abs() + pp_tr.rot_deg[2].abs() > 1.0,
            "Banked PingPong follower should tilt with spline frame: {:?}",
            pp_tr.rot_deg
        );

        let of_e = pw.hecs_entity(once_follower_id).unwrap();
        let of = pw.ecs.get::<&SplineFollowerComp>(of_e).unwrap();
        assert_eq!(of.loop_mode, SplineLoopMode::Once);
        assert!(of.speed < 0.0 && of.apply_bank);
        assert!(
            of.runtime.current_distance < of.start_distance - 0.8,
            "Reverse Once follower must move backward from start_distance: {:?}",
            of.runtime
        );
    }

    // Step another 100 frames (total ~2.0s) so PingPong bounces & reverse Once reaches 0 and finishes
    step_and_flush(&mut host, &gpu, 100);
    {
        let pw = host.play_world.as_ref().expect("play_world active");

        let lf = pw
            .ecs
            .get::<&SplineFollowerComp>(pw.hecs_entity(loop_follower_id).unwrap())
            .unwrap();
        assert!(!lf.runtime.finished, "Loop follower must never finish");

        let pp = pw
            .ecs
            .get::<&SplineFollowerComp>(pw.hecs_entity(pingpong_follower_id).unwrap())
            .unwrap();
        assert!(
            pp.runtime.direction < 0.0,
            "PingPong follower should have bounced at far end (direction < 0), got {:?}",
            pp.runtime
        );

        let of = pw
            .ecs
            .get::<&SplineFollowerComp>(pw.hecs_entity(once_follower_id).unwrap())
            .unwrap();
        assert!(
            of.runtime.finished && of.runtime.current_distance <= 1e-4,
            "Reverse Once follower must stop at distance 0 with finished=true, got {:?}",
            of.runtime
        );
    }

    // 5. Verify non-black rendered output
    let non_black = render_non_black_pixel_count(&mut host, &gpu);
    assert!(
        non_black > 5_000,
        "Expected rich rendered curve_spline_lab frame, got {non_black} non-black pixels"
    );

    // 6. Verify stop_play() cleanly rolls back Edit transforms and follower runtime state
    host.stop_play();
    assert!(host.play_world.is_none());
    let post_loop_tr = entity_transform(&host, loop_follower_id);
    let post_pingpong_tr = entity_transform(&host, pingpong_follower_id);
    let post_once_tr = entity_transform(&host, once_follower_id);
    assert!(
        glam::Vec3::from(post_loop_tr.pos).distance(glam::Vec3::from(edit_loop_tr.pos)) < 1e-4
            && glam::Vec3::from(post_pingpong_tr.pos)
                .distance(glam::Vec3::from(edit_pingpong_tr.pos))
                < 1e-4
            && glam::Vec3::from(post_once_tr.pos).distance(glam::Vec3::from(edit_once_tr.pos))
                < 1e-4,
        "stop_play() must restore original Edit transforms for all spline followers"
    );
    for fid in [loop_follower_id, pingpong_follower_id, once_follower_id] {
        let e = host.state.world.hecs_entity(fid).unwrap();
        let f = host.state.world.ecs.get::<&SplineFollowerComp>(e).unwrap();
        assert!(
            !f.runtime.initialized,
            "Edit-world follower runtime must remain clean after stop_play()"
        );
    }
}

#[test]
fn vfx_contact_lab_scene_emitters_ribbons_contacts_and_rollback() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        None,
    );
    load_scene_or_preset(&mut host, &gpu, "vfx_contact_lab.ron", "vfx_contact_lab");

    let world_emitter_id = find_entity_by_name(&host, "EmitterWorldSubEmitters");
    let local_emitter_id = find_entity_by_name(&host, "EmitterLocalOrbit");
    let manual_emitter_id = find_entity_by_name(&host, "EmitterManualStandby");
    let slash_blade_id = find_entity_by_name(&host, "PixelSlashBlade");
    let vol_orb_id = find_entity_by_name(&host, "VolumetricTrailOrb");
    let pad_metal_id = find_entity_by_name(&host, "PadMetal");
    let pad_stone_id = find_entity_by_name(&host, "PadStone");
    let pad_wood_id = find_entity_by_name(&host, "PadWood");
    let pad_water_id = find_entity_by_name(&host, "PadWater");

    // 1. Verify scene structure: World/Local space, OnBirth/OnDeath, PaletteAlignMode, auto_play, Ribbons, 4 pads
    {
        let w = &host.state.world;
        let em_w = w
            .ecs
            .get::<&VfxEmitterComp>(w.hecs_entity(world_emitter_id).unwrap())
            .unwrap();
        assert!(em_w.auto_play);
        let rec_w = em_w.inline_recipe.as_ref().expect("world inline recipe");
        assert!(rec_w.layers.iter().any(|l| l.emission.space == SimulationSpace::World));
        assert!(rec_w.layers.iter().any(|l| {
            l.sub_emitters
                .iter()
                .any(|s| s.trigger == SubEmitterTrigger::OnBirth)
                && l.sub_emitters
                    .iter()
                    .any(|s| s.trigger == SubEmitterTrigger::OnDeath)
        }));
        assert!(rec_w.layers.iter().any(|l| matches!(
            l.appearance.palette_align,
            PaletteAlignMode::LockColorRamp { .. }
        )));

        let em_l = w
            .ecs
            .get::<&VfxEmitterComp>(w.hecs_entity(local_emitter_id).unwrap())
            .unwrap();
        assert!(em_l.auto_play);
        let rec_l = em_l.inline_recipe.as_ref().expect("local inline recipe");
        assert!(rec_l.layers.iter().any(|l| l.emission.space == SimulationSpace::Local));
        assert!(rec_l
            .layers
            .iter()
            .any(|l| l.appearance.palette_align == PaletteAlignMode::SceneQuantize));

        let em_m = w
            .ecs
            .get::<&VfxEmitterComp>(w.hecs_entity(manual_emitter_id).unwrap())
            .unwrap();
        assert!(!em_m.auto_play, "standby emitter must have auto_play = false");

        let rib_a = w
            .ecs
            .get::<&RibbonTrailComp>(w.hecs_entity(slash_blade_id).unwrap())
            .unwrap();
        assert_eq!(rib_a.render_mode, RibbonRenderMode::OpaquePixelSlash);
        let rib_b = w
            .ecs
            .get::<&RibbonTrailComp>(w.hecs_entity(vol_orb_id).unwrap())
            .unwrap();
        assert_eq!(rib_b.render_mode, RibbonRenderMode::VolumetricGlow);

        for (pid, expected) in [
            (pad_metal_id, "metal"),
            (pad_stone_id, "stone"),
            (pad_wood_id, "wood"),
            (pad_water_id, "water"),
        ] {
            let sm = w
                .ecs
                .get::<&SurfaceMaterialComp>(w.hecs_entity(pid).unwrap())
                .expect("SurfaceMaterialComp on pad");
            assert_eq!(sm.material, expected);
        }
    }

    // 2. Enter Play mode and step 28 frames (~0.47s) so auto_play emitters, sub-emitters & ribbons run
    host.enter_play();
    step_and_flush(&mut host, &gpu, 28);

    let vfx_insp = host
        .handle_rpc(&gpu.device, &gpu.queue, "engine.vfx_inspect", json!({}))
        .expect("engine.vfx_inspect");
    let active_instances = vfx_insp["active_instances"].as_u64().unwrap_or(0);
    let particle_count = vfx_insp["particle_count"].as_u64().unwrap_or(0);
    assert!(
        active_instances >= 2,
        "Expected >= 2 active VFX instances from auto_play World + Local emitters, got {vfx_insp}"
    );
    assert!(
        particle_count > 10,
        "Expected live simulated VFX particles > 10, got {vfx_insp}"
    );
    assert!(
        host.pool.has_vol_media(),
        "Expected Track B volumetric overlay active when VolumetricGlow particles/ribbons emit"
    );

    {
        let pw = host.play_world.as_ref().expect("play_world active");
        let hw = pw
            .ecs
            .get::<&VfxEmitterComp>(pw.hecs_entity(world_emitter_id).unwrap())
            .unwrap()
            .runtime_handle;
        let hl = pw
            .ecs
            .get::<&VfxEmitterComp>(pw.hecs_entity(local_emitter_id).unwrap())
            .unwrap()
            .runtime_handle;
        let hm = pw
            .ecs
            .get::<&VfxEmitterComp>(pw.hecs_entity(manual_emitter_id).unwrap())
            .unwrap()
            .runtime_handle;
        assert!(hw.is_some() && hl.is_some(), "auto_play emitters must spawn runtime handles");
        assert!(
            hm.is_none(),
            "auto_play=false standby emitter must not auto-spawn on Play entry"
        );

        let rib_a = pw
            .ecs
            .get::<&RibbonTrailComp>(pw.hecs_entity(slash_blade_id).unwrap())
            .unwrap();
        let rib_b = pw
            .ecs
            .get::<&RibbonTrailComp>(pw.hecs_entity(vol_orb_id).unwrap())
            .unwrap();
        assert!(
            rib_a.runtime.samples.len() >= 4,
            "OpaquePixelSlash ribbon should accumulate world samples while sweeping (got {})",
            rib_a.runtime.samples.len()
        );
        assert!(
            rib_b.runtime.samples.len() >= 4,
            "VolumetricGlow ribbon should accumulate world samples while sweeping (got {})",
            rib_b.runtime.samples.len()
        );
    }

    // 3. Emit `engine.contact_emit` against SurfaceMaterialComp pads (testing automatic surface_b lookup!)
    let c_stone = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.contact_emit",
            json!({
                "surface_a": "metal",
                "surface_b": "",
                "kind": "slash",
                "pos": [-1.0, 0.16, 1.55],
                "normal": [0.0, 1.0, 0.0],
                "impulse": 7.5,
                "entity_b": pad_stone_id.0
            }),
        )
        .expect("contact_emit PadStone");
    assert_eq!(c_stone["matched"].as_bool(), Some(true));
    assert_eq!(c_stone["plan"]["surface_b"].as_str(), Some("stone"));
    assert_eq!(c_stone["plan"]["vfx_recipe"].as_str(), Some("metal_sparks"));

    let c_wood = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.contact_emit",
            json!({
                "surface_a": "metal",
                "surface_b": "",
                "kind": "slash",
                "pos": [1.0, 0.16, 1.55],
                "normal": [0.0, 1.0, 0.0],
                "impulse": 6.8,
                "entity_b": pad_wood_id.0
            }),
        )
        .expect("contact_emit PadWood");
    assert_eq!(c_wood["matched"].as_bool(), Some(true));
    assert_eq!(c_wood["plan"]["surface_b"].as_str(), Some("wood"));
    assert_eq!(c_wood["plan"]["vfx_recipe"].as_str(), Some("wood_splinters"));

    let c_water = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.contact_emit",
            json!({
                "surface_a": "metal",
                "surface_b": "",
                "kind": "footstep",
                "pos": [3.0, 0.16, 1.55],
                "normal": [0.0, 1.0, 0.0],
                "impulse": 4.2,
                "entity_b": pad_water_id.0
            }),
        )
        .expect("contact_emit PadWater");
    assert_eq!(c_water["matched"].as_bool(), Some(true));
    assert_eq!(c_water["plan"]["surface_b"].as_str(), Some("water"));
    assert_eq!(c_water["plan"]["vfx_recipe"].as_str(), Some("water_splash"));

    step_and_flush(&mut host, &gpu, 4);

    let contact_insp = host
        .handle_rpc(&gpu.device, &gpu.queue, "engine.contact_inspect", json!({}))
        .expect("engine.contact_inspect");
    assert!(
        contact_insp["stats"]["contacts_matched"].as_u64().unwrap_or(0) >= 3,
        "Expected >= 3 matched pad contacts: {contact_insp}"
    );
    assert!(
        contact_insp["stats"]["marks_placed"].as_u64().unwrap_or(0) >= 2,
        "Expected >= 2 contact marks placed: {contact_insp}"
    );

    // 4. Render frame and verify non-black pixels
    let non_black = render_non_black_pixel_count(&mut host, &gpu);
    assert!(
        non_black > 5_000,
        "Expected rich rendered vfx_contact_lab frame, got {non_black} non-black pixels"
    );

    // 5. Verify stop_play() rollback
    host.stop_play();
    assert!(host.play_world.is_none());
    assert_eq!(host.vfx.particle_count(), 0, "particles must clear on stop_play");
    assert_eq!(host.vfx.contact_mark_count(), 0, "contact marks must clear on stop_play");
    assert_eq!(host.vfx_stats.contacts_matched, 0, "contact stats must reset on stop_play");
    {
        let w = &host.state.world;
        let rib_a = w
            .ecs
            .get::<&RibbonTrailComp>(w.hecs_entity(slash_blade_id).unwrap())
            .unwrap();
        assert!(rib_a.runtime.samples.is_empty(), "Edit ribbon runtime must stay clean");
        let em_w = w
            .ecs
            .get::<&VfxEmitterComp>(w.hecs_entity(world_emitter_id).unwrap())
            .unwrap();
        assert!(em_w.runtime_handle.is_none(), "Edit emitter handle must stay None");
    }
}

#[test]
fn cinematics_studio_lab_scene_vcam_blend_trauma_sequencer_and_rollback() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        None,
    );
    load_scene_or_preset(
        &mut host,
        &gpu,
        "cinematics_studio_lab.ron",
        "cinematics_studio_lab",
    );

    let director_id = find_entity_by_name(&host, "CinematicsDirector");
    let hero_id = find_entity_by_name(&host, "StudioHero");
    let sun_id = find_entity_by_name(&host, "StudioSun");
    let vcam_wide_id = find_entity_by_name(&host, "VCam_WideEstablishing");
    let vcam_dolly_id = find_entity_by_name(&host, "VCam_DollyTrack");
    let vcam_ots_id = find_entity_by_name(&host, "VCam_OverShoulder");

    // 1. Inspect virtual camera stack & validate nested sequencer
    let cam_list = host
        .handle_rpc(&gpu.device, &gpu.queue, "engine.cam_list", json!({}))
        .expect("engine.cam_list");
    assert!(
        cam_list["cameras"].as_array().map(|a| a.len()).unwrap_or(0) >= 3,
        "Expected >= 3 virtual cameras in cinematics_studio_lab: {cam_list}"
    );

    let val = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.seq_validate",
            json!({ "entity": director_id.0 }),
        )
        .expect("engine.seq_validate");
    assert_eq!(val["valid"].as_bool(), Some(true), "Sequencer must validate cleanly: {val}");
    assert_eq!(
        val["max_subsequence_depth"].as_u64(),
        Some(1),
        "Expected nested SubSequence depth == 1: {val}"
    );

    let edit_hero_tr = entity_transform(&host, hero_id);
    let edit_sun_intensity = {
        let e = host.state.world.hecs_entity(sun_id).unwrap();
        host.state
            .world
            .ecs
            .get::<&DirectionalLightComp>(e)
            .unwrap()
            .intensity
    };

    // 2. Non-destructive Edit-mode scrub must not fire impulses or mutate Edit world
    let scrub_res = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.seq_scrub",
            json!({ "entity": director_id.0, "time": 1.0 }),
        )
        .expect("engine.seq_scrub");
    assert_eq!(scrub_res["mode"].as_str(), Some("edit_preview"));
    assert_eq!(scrub_res["impulses_fired"].as_u64(), Some(0));
    let hero_after_scrub = entity_transform(&host, hero_id);
    assert!(
        (hero_after_scrub.pos[1] - edit_hero_tr.pos[1]).abs() < 1e-6,
        "Edit-mode scrub must never mutate Edit world transform"
    );
    let _ = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.seq_stop",
            json!({ "entity": director_id.0 }),
        )
        .expect("engine.seq_stop");

    // 3. Verify SpringArm anti-clipping behind OccluderWall via `engine.cam_set_active`
    let sa_res = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.cam_set_active",
            json!({ "entity": vcam_ots_id.0 }),
        )
        .expect("engine.cam_set_active VCam_OverShoulder");
    assert_eq!(
        sa_res["pose"]["spring_arm_clipped"].as_bool(),
        Some(true),
        "SpringArm on VCam_OverShoulder behind OccluderWall must clip: {sa_res}"
    );
    assert!(
        sa_res["pose"]["spring_arm_distance"].as_f64().unwrap_or(99.0) < 4.5,
        "SpringArm must pull camera in front of OccluderWall: {sa_res}"
    );

    // 4. Enter Play mode and step through CameraCut blends, trauma/shake, and nested Sequencer
    host.enter_play();

    // t ~ 0.17s: Wide Establishing shot active
    step_and_flush(&mut host, &gpu, 10);
    assert_eq!(
        host.camera_brain.active_vcam,
        Some(vcam_wide_id.0),
        "Wide establishing camera should be active at t=0.17s"
    );

    // Step 32 more frames (t ~ 0.70s): crossed 0.65s cut to VCam_DollyTrack (blend_in 0.45s + trauma 0.55)
    step_and_flush(&mut host, &gpu, 32);
    assert_eq!(
        host.camera_brain.active_vcam,
        Some(vcam_dolly_id.0),
        "Sequencer should blend to VCam_DollyTrack at t=0.70s"
    );
    assert!(
        host.camera_brain.is_blending(),
        "CameraBrain should be mid-blend into VCam_DollyTrack at t=0.70s"
    );
    let trauma_peak = host.camera_brain.trauma;
    assert!(
        trauma_peak > 0.2,
        "CameraCut trauma_impulse must excite camera_brain.trauma (got {trauma_peak})"
    );

    // Step 30 more frames (t ~ 1.20s): trauma decays, hero transform elevated by TransformKey track
    step_and_flush(&mut host, &gpu, 30);
    assert!(
        host.camera_brain.trauma < trauma_peak,
        "Camera trauma must decay over time ({trauma_peak} -> {})",
        host.camera_brain.trauma
    );
    let play_hero_tr = entity_transform(&host, hero_id);
    assert!(
        (play_hero_tr.pos[1] - edit_hero_tr.pos[1]).abs() > 0.15,
        "Sequencer TransformKey track must animate StudioHero during Play ({:?} vs {:?})",
        play_hero_tr.pos,
        edit_hero_tr.pos
    );

    // Step 78 more frames (t ~ 2.50s): finishes sequence, transitions to VCam_OverShoulder with SpringArm
    step_and_flush(&mut host, &gpu, 78);
    assert_eq!(
        host.camera_brain.active_vcam,
        Some(vcam_ots_id.0),
        "Sequencer should transition to VCam_OverShoulder by t=2.50s"
    );
    let ots_pose_calm = host
        .camera_brain
        .current_pose
        .clone()
        .expect("resolved VCam_OverShoulder pose");
    assert!(
        ots_pose_calm.spring_arm_clipped,
        "VCam_OverShoulder SpringArm must clip behind OccluderWall during Play"
    );

    // Trigger explicit trauma shake on VCam_OverShoulder (which has CameraNoiseProfile configured)
    host.camera_brain.add_trauma(0.75);
    step_and_flush(&mut host, &gpu, 2);
    let ots_pose_shaken = host
        .camera_brain
        .current_pose
        .clone()
        .expect("shaken VCam_OverShoulder pose");
    let eye_delta = glam::Vec3::from(ots_pose_shaken.eye)
        .distance(glam::Vec3::from(ots_pose_calm.eye));
    let roll_delta = (ots_pose_shaken.roll_deg - ots_pose_calm.roll_deg).abs();
    assert!(
        eye_delta > 0.005 || roll_delta > 0.05,
        "CameraNoiseProfile + trauma must perturb eye ({eye_delta}) or roll ({roll_delta})"
    );

    // 5. Verify top-level & nested SubSequence impulses fired via `engine.seq_inspect`
    let seq_insp = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.seq_inspect",
            json!({ "entity": director_id.0 }),
        )
        .expect("engine.seq_inspect");
    let events = seq_insp["events"].as_array().expect("events array");
    assert!(
        events
            .iter()
            .any(|e| e["kind"] == "vfx" && e["name"] == "metal_sparks"),
        "Expected top-level metal_sparks VFX impulse: {seq_insp}"
    );
    assert!(
        events
            .iter()
            .any(|e| e["kind"] == "audio" && e["name"] == "Play_Studio_Cue"),
        "Expected top-level Play_Studio_Cue Audio impulse: {seq_insp}"
    );
    assert!(
        events
            .iter()
            .any(|e| e["kind"] == "audio" && e["name"] == "Play_Hero_Flourish"),
        "Expected nested SubSequence Play_Hero_Flourish Audio impulse: {seq_insp}"
    );
    assert!(
        events
            .iter()
            .any(|e| e["kind"] == "vfx" && e["name"] == "dust_puff"),
        "Expected nested SubSequence dust_puff VFX impulse: {seq_insp}"
    );
    assert!(
        events
            .iter()
            .any(|e| e["kind"] == "event_marker" && e["name"] == "studio_climax_beat"),
        "Expected nested SubSequence studio_climax_beat EventMarker: {seq_insp}"
    );

    // 6. Verify non-black rendered output
    let non_black = render_non_black_pixel_count(&mut host, &gpu);
    assert!(
        non_black > 5_000,
        "Expected rich rendered cinematics_studio_lab frame, got {non_black} non-black pixels"
    );

    // 7. Verify stop_play() cleanly rolls back CameraBrain, Sequencer events, Hero transform, and Sun light
    host.stop_play();
    assert!(host.play_world.is_none());
    assert!(
        host.camera_brain.active_vcam.is_none(),
        "CameraBrain active_vcam must reset on stop_play()"
    );
    assert!(
        host.camera_brain.trauma.abs() < 1e-6,
        "CameraBrain trauma must reset to 0 on stop_play()"
    );
    assert!(
        host.cinematics_events.is_empty(),
        "Cinematics impulse log must clear on stop_play()"
    );
    let post_hero_tr = entity_transform(&host, hero_id);
    assert!(
        glam::Vec3::from(post_hero_tr.pos).distance(glam::Vec3::from(edit_hero_tr.pos)) < 1e-4,
        "StudioHero Edit transform must be untouched after stop_play()"
    );
    let post_sun_intensity = {
        let e = host.state.world.hecs_entity(sun_id).unwrap();
        host.state
            .world
            .ecs
            .get::<&DirectionalLightComp>(e)
            .unwrap()
            .intensity
    };
    assert!(
        (post_sun_intensity - edit_sun_intensity).abs() < 1e-4,
        "StudioSun intensity must be untouched after stop_play()"
    );
}
