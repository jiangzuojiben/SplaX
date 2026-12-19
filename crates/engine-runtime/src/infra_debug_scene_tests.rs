use crate::host::{EngineHost, EngineMode};
use engine_debug::{CVarValue, LogLevel};
use engine_ecs::components::{EntityId, GlobalTransform, Transform};
use engine_ecs::world::EntityBlueprint;
use engine_gpu::context::GpuContext;
use engine_scene::collision::build_gameplay_collision_world;
use engine_scene::scene_doc::SceneDoc;
use engine_vfs::export::{ExportPresetsFile, ShippingOverrides};
use engine_vfs::pak::{SplaxPakCookOptions, pack_directory_with_options};
use engine_vfs::{PROJECT_MANIFEST_FILENAME, ProjectContext, ProjectDebugConfig, ProjectManifest};
use glam::{Mat4, Vec3};
use serde_json::json;
use std::path::PathBuf;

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

fn find_entity_id(world: &engine_ecs::world::GameWorld, name: &str) -> EntityId {
    world
        .list_entities(None)
        .into_iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("Entity '{name}' not found in world '{}'", world.meta.name))
        .id
}

fn mat4_approx_eq(a: Mat4, b: Mat4, eps: f32) -> bool {
    let ca = a.to_cols_array();
    let cb = b.to_cols_array();
    ca.iter().zip(cb.iter()).all(|(x, y)| (x - y).abs() <= eps)
}

#[test]
fn infra_debug_lab_scene_hierarchy_debug_draw_cvar_and_rollback() {
    engine_scene::plugins::ensure_builtin_components_registered();
    engine_debug::init_global_logger(LogLevel::Debug, false, LogLevel::Warn);

    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let scene_path = root.join("scenes").join("infra_debug_lab.ron");
    assert!(
        scene_path.exists(),
        "infra_debug_lab scene must exist at {}",
        scene_path.display()
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        Some(&scene_path),
    );
    host.install_test_samples();

    // 1. Verify Edit-mode 3-level hierarchy & EffectiveActive cascade + collision layer filtering
    let edit_count = host.state.world.entity_count();
    assert!(edit_count >= 10, "expected >= 10 entities, got {edit_count}");

    let root_id = find_entity_id(&host.state.world, "HierarchyRoot");
    let mid_id = find_entity_id(&host.state.world, "HierarchyMid");
    let leaf_id = find_entity_id(&host.state.world, "HierarchyLeaf");
    let inactive_root_id = find_entity_id(&host.state.world, "InactiveBranchRoot");
    let inactive_child_id = find_entity_id(&host.state.world, "InactiveBranchChild");
    let solid_pillar_id = find_entity_id(&host.state.world, "SolidPillar");
    let ghost_beacon_id = find_entity_id(&host.state.world, "GhostSensorBeacon");

    let root_local = host
        .state
        .world
        .get_comp::<Transform>(root_id)
        .unwrap()
        .to_mat4();
    let mid_local = host
        .state
        .world
        .get_comp::<Transform>(mid_id)
        .unwrap()
        .to_mat4();
    let leaf_local = host
        .state
        .world
        .get_comp::<Transform>(leaf_id)
        .unwrap()
        .to_mat4();

    let expected_mid_global = root_local * mid_local;
    let expected_leaf_global = expected_mid_global * leaf_local;

    let actual_root_global = host
        .state
        .world
        .get_comp::<GlobalTransform>(root_id)
        .unwrap()
        .0;
    let actual_mid_global = host
        .state
        .world
        .get_comp::<GlobalTransform>(mid_id)
        .unwrap()
        .0;
    let actual_leaf_global = host
        .state
        .world
        .get_comp::<GlobalTransform>(leaf_id)
        .unwrap()
        .0;

    assert!(mat4_approx_eq(actual_root_global, root_local, 1e-4));
    assert!(mat4_approx_eq(actual_mid_global, expected_mid_global, 1e-4));
    assert!(mat4_approx_eq(actual_leaf_global, expected_leaf_global, 1e-4));

    // Verify EffectiveActive cascade: InactiveBranchChild has self active == true, but effective == false
    assert!(!host.state.world.is_self_active(inactive_root_id));
    assert!(host.state.world.is_self_active(inactive_child_id));
    assert!(!host.state.world.is_effective_active(inactive_root_id));
    assert!(!host.state.world.is_effective_active(inactive_child_id));
    assert!(host.state.world.is_effective_active(leaf_id));

    // Verify collision builder honors ColliderLayerComp solid vs trigger-only and inactive subtree exclusion
    let cw = build_gameplay_collision_world(&host.state.world);
    let collider_ids: Vec<u64> = cw.sdf_groups.iter().map(|g| g.root_entity_id).collect();
    assert!(
        collider_ids.contains(&solid_pillar_id.0),
        "SolidPillar must be included in GameplayCollisionWorld"
    );
    assert!(
        !collider_ids.contains(&ghost_beacon_id.0),
        "Non-solid trigger-only GhostSensorBeacon must be excluded from GameplayCollisionWorld"
    );
    assert!(
        !collider_ids.contains(&inactive_child_id.0),
        "InactiveBranchChild must be excluded from GameplayCollisionWorld"
    );

    // 2. Place log bookmark, enter Play mode, and step 6 frames
    let mark_resp = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_mark",
        json!({ "name": "infra_lab_start" }),
    );
    let mark_seq = mark_resp["seq"].as_u64().expect("marker seq");

    host.enter_play();
    assert_eq!(host.mode, EngineMode::Play { paused: false });
    for _ in 0..6 {
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 200);
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        host.profiler.end_frame();
    }

    // Verify Play world preserves 3-level hierarchy & EffectiveActive == false on InactiveBranchChild
    {
        let pw = host.play_world.as_ref().expect("play_world active");
        let pw_leaf_gt = pw.get_comp::<GlobalTransform>(leaf_id).unwrap().0;
        assert!(mat4_approx_eq(pw_leaf_gt, expected_leaf_global, 1e-4));
        assert!(!pw.is_effective_active(inactive_child_id));
    }

    // 3. Verify Luau ctx.debug.log + ctx.bus + ctx.timer populated LogHub via OpenRPC
    let summary = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_summary",
        json!({ "since_mark": "infra_lab_start" }),
    );
    assert!(
        summary["total_records"].as_u64().unwrap_or(0) >= 4,
        "expected >= 4 structured log records since mark, got {summary}"
    );
    for code in [
        "INFRA_PROBE_READY",
        "INFRA_BUS_PONG",
        "INFRA_TIMER_FIRED",
        "INFRA_PROBE_TICK",
    ] {
        let q = rpc(
            &mut host,
            &gpu.device,
            &gpu.queue,
            "engine.log_query",
            json!({
                "since_seq": mark_seq,
                "code": code,
                "collapse": false
            }),
        );
        let recs = q["records"].as_array().expect("records array");
        assert!(
            !recs.is_empty(),
            "expected structured log with code '{code}' from infra_debug_probe.luau, got {q}"
        );
    }

    // 4. Verify Luau ctx.debug.draw_* populated DebugDrawQueue
    let draw_stats = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_draw",
        json!({ "op": "stats" }),
    );
    assert!(
        draw_stats["primitive_count"].as_u64().unwrap_or(0) >= 5,
        "expected >= 5 debug draw primitives from infra_debug_probe, got {draw_stats}"
    );

    // 5. Verify engine.debug_cvar and engine.debug_profile RPCs
    let _ = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_cvar",
        json!({ "op": "set", "name": "time.scale", "value": 0.75 }),
    );
    let cvar_get = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_cvar",
        json!({ "op": "get", "name": "time.scale" }),
    );
    assert!(
        (cvar_get["value"].as_f64().unwrap_or(-1.0) - 0.75).abs() < 1e-4,
        "expected time.scale == 0.75, got {cvar_get}"
    );

    let prof_resp = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_profile",
        json!({ "op": "stats" }),
    );
    assert!(
        prof_resp["sample_count"].as_u64().unwrap_or(0) >= 6,
        "profiler should record >= 6 frames: {prof_resp}"
    );
    assert!(
        prof_resp["stages"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["name"].as_str() == Some("Luau::infra_probe_tick")),
        "profiler should record Luau::infra_probe_tick scope: {prof_resp}"
    );

    // 6. Verify headless GPU render produces non-black pixels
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
        0.1,
        1,
    );
    assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
    let non_black_pixels = rgba
        .chunks_exact(4)
        .filter(|px| px[0] > 12 || px[1] > 12 || px[2] > 12)
        .count();
    assert!(
        non_black_pixels > (w * h / 4) as usize,
        "rendered infra_debug_lab frame must have substantial non-black pixels (got {non_black_pixels}/{})",
        w * h
    );

    // 7. Mutate play_world & verify stop_play() cleanly rolls back to exact Edit state
    {
        let pw = host.play_world.as_mut().unwrap();
        pw.spawn_blueprint(EntityBlueprint {
            name: "TransientPlayEntity".into(),
            transform: Transform {
                pos: [9.0, 9.0, 9.0],
                ..Default::default()
            },
            ..Default::default()
        });
        if let Some(mut tr) = pw.get_comp_mut::<Transform>(root_id) {
            tr.pos = [42.0, 42.0, 42.0];
        }
        pw.rebuild_children_and_transforms();
        assert_eq!(pw.entity_count(), edit_count + 1);
    }

    host.stop_play();
    assert_eq!(host.mode, EngineMode::Edit);
    assert!(host.play_world.is_none());
    assert_eq!(host.state.world.entity_count(), edit_count);
    let rolled_back_leaf = host
        .state
        .world
        .get_comp::<GlobalTransform>(leaf_id)
        .unwrap()
        .0;
    assert!(
        mat4_approx_eq(rolled_back_leaf, expected_leaf_global, 1e-4),
        "stop_play must preserve exact Edit-mode GlobalTransform"
    );
    let rolled_back_root_pos = Vec3::from(
        host.state
            .world
            .get_comp::<Transform>(root_id)
            .unwrap()
            .pos,
    );
    assert!(
        (rolled_back_root_pos - Vec3::new(1.0, 0.5, 0.0)).length() < 1e-4,
        "stop_play must restore original Edit-mode HierarchyRoot pos"
    );
}

#[test]
fn infra_splaxpak_cooked_bundle_and_user_save_roundtrip() {
    engine_scene::plugins::ensure_builtin_components_registered();
    engine_debug::init_global_logger(LogLevel::Debug, false, LogLevel::Warn);

    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_infra_splaxpak_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let proj_dir = tmp_dir.join("project");
    std::fs::create_dir_all(proj_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(proj_dir.join("scripts/behaviors")).unwrap();
    std::fs::create_dir_all(proj_dir.join("tests")).unwrap();
    std::fs::create_dir_all(proj_dir.join("art")).unwrap();

    // 1. Author temporary project with infra_debug_lab scene + Luau probe script + excluded files
    let mut manifest = ProjectManifest::default();
    manifest.name = "InfraSplaxPakE2E".into();
    manifest.startup_scene = "res://scenes/infra_debug_lab.ron".into();
    manifest.shipping.ipc_enabled = true; // will be locked down by ShippingOverrides during cooking
    manifest.debug = ProjectDebugConfig {
        log_level: "debug".into(),
        log_to_file: false,
        allow_cheats_in_shipping: true, // will be locked down to false by ShippingOverrides
        ..ProjectDebugConfig::default()
    };
    manifest
        .save_ron(&proj_dir.join(PROJECT_MANIFEST_FILENAME))
        .unwrap();

    let world = engine_samples::infra_debug_preset::preset_infra_debug_lab();
    let doc = SceneDoc::from_world(&world);
    doc.save_ron(&proj_dir.join("scenes/infra_debug_lab.ron"))
        .unwrap();
    std::fs::write(
        proj_dir.join("scripts/behaviors/infra_debug_probe.luau"),
        engine_samples::infra_debug_preset::INFRA_DEBUG_PROBE_LUAU,
    )
    .unwrap();
    // Excluded authoring/test files that must NOT enter the cooked .splaxpak
    std::fs::write(proj_dir.join("tests/scratch.txt"), "exclude me").unwrap();
    std::fs::write(proj_dir.join("art/source.psd"), "raw psd bytes").unwrap();

    // 2. Cook into a v2 .splaxpak archive with shipping overrides & default exclude globs
    let presets = ExportPresetsFile::default();
    let cook_opts = SplaxPakCookOptions {
        include_globs: Vec::new(),
        exclude_globs: presets.common.exclude_globs.clone(),
        shipping_overrides: Some(ShippingOverrides {
            ipc_enabled: false,
            allow_cheats: false,
            hot_reload: false,
            log_to_file: Some(false),
        }),
        strip_ron_comments: true,
        target_label: Some("windows".into()),
        app_version: Some("1.0.0".into()),
        format_version: 2,
        ..Default::default()
    };
    let pak_path = tmp_dir.join("infra_lab.splaxpak");
    let report = pack_directory_with_options(&proj_dir, &pak_path, &cook_opts)
        .expect("cook .splaxpak bundle");
    assert_eq!(report.format_version, 2);
    assert_eq!(report.file_count, 3, "manifest + scene + luau script");
    assert_eq!(report.excluded_count, 2, "tests/scratch.txt + art/source.psd");

    // 3. Open cooked .splaxpak via ProjectContext / SplaxPakVfs and boot EngineHost::new_with_project
    let project = ProjectContext::open_pak(&pak_path).expect("open cooked .splaxpak");
    assert!(project.vfs.is_shipping());
    assert!(!project.manifest.shipping.ipc_enabled);
    assert!(!project.manifest.debug.allow_cheats_in_shipping);
    assert!(project.vfs.exists_res("res://scenes/infra_debug_lab.ron"));
    assert!(
        project
            .vfs
            .exists_res("res://scripts/behaviors/infra_debug_probe.luau")
    );
    assert!(!project.vfs.exists_res("res://tests/scratch.txt"));
    assert!(!project.vfs.exists_res("res://art/source.psd"));

    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        project,
        None,
    );
    assert_eq!(host.state.world.meta.name, "SplaX Core Infra & Debug Lab");

    // 4. Step Play mode strictly from the cooked .splaxpak (zero install_test_samples!)
    let mark_resp = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_mark",
        json!({ "name": "splaxpak_start" }),
    );
    let mark_seq = mark_resp["seq"].as_u64().expect("marker seq");

    host.enter_play();
    for _ in 0..6 {
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 320, 200);
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        host.profiler.end_frame();
    }

    let ready_q = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.log_query",
        json!({
            "since_seq": mark_seq,
            "code": "INFRA_PROBE_READY",
            "collapse": false
        }),
    );
    assert!(
        !ready_q["records"].as_array().unwrap().is_empty(),
        "cooked .splaxpak Luau probe script must execute in Play mode: {ready_q}"
    );
    let draw_stats = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_draw",
        json!({ "op": "stats" }),
    );
    assert!(
        draw_stats["primitive_count"].as_u64().unwrap_or(0) >= 5,
        "cooked .splaxpak script must populate DebugDrawQueue: {draw_stats}"
    );

    // 5. Sandboxed user://save_slot.json write/read/delete roundtrip + traversal protection
    let save_payload = json!({
        "slot": 1,
        "scene": "res://scenes/infra_debug_lab.ron",
        "score": 1337,
        "flags": ["hierarchy_ok", "pak_ok"]
    });
    let save_bytes = serde_json::to_vec(&save_payload).unwrap();
    host.project
        .vfs
        .write_user_bytes("user://save_slot.json", &save_bytes)
        .expect("write user://save_slot.json");
    assert!(host.project.vfs.exists_user("user://save_slot.json"));
    let loaded_bytes = host
        .project
        .vfs
        .read_user_bytes("user://save_slot.json")
        .expect("read user://save_slot.json");
    let loaded_json: serde_json::Value = serde_json::from_slice(&loaded_bytes).unwrap();
    assert_eq!(loaded_json, save_payload);
    assert!(
        host.project
            .vfs
            .write_user_bytes("user://../escape.json", b"{}")
            .is_err(),
        "user:// VFS must reject path traversal"
    );
    assert!(
        host.project
            .vfs
            .delete_user("user://save_slot.json")
            .unwrap()
    );
    assert!(!host.project.vfs.exists_user("user://save_slot.json"));

    // 6. Verify shipping CVar cheat-gating behavior
    assert!(
        host.debug_cvars.shipping_mode,
        "SplaxPakVfs host must enable shipping_mode on CVarRegistry"
    );
    assert!(
        !host.debug_cvars.allow_cheats_in_shipping,
        "ShippingOverrides must keep allow_cheats_in_shipping == false"
    );
    assert!(
        host.debug_cvars
            .set("time.scale", CVarValue::Float(2.5))
            .is_err(),
        "Shipping mode must block CHEAT CVar time.scale"
    );
    assert!(
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.debug_cvar",
            json!({ "op": "set", "name": "sim.pause", "value": true }),
        )
        .is_err(),
        "Shipping mode must block CHEAT CVar sim.pause via OpenRPC"
    );
    // Non-cheat CVar (`r.pixel_scale`) must still be allowed in shipping mode
    let non_cheat = rpc(
        &mut host,
        &gpu.device,
        &gpu.queue,
        "engine.debug_cvar",
        json!({ "op": "set", "name": "r.pixel_scale", "value": 3 }),
    );
    assert_eq!(non_cheat["value"], json!(3));

    host.stop_play();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn splaxpak_loads_external_glb_ply_vox_cvol_without_disk_files() {
    use engine_assets::codecs::{AssetExportOptions, AssetFormat, export_splats_to_bytes};
    use engine_render_config::render_settings::{AnimMode, FootprintShape};
    use engine_ecs::components::{DirectionalLightComp, SplatAssetRefComp};
    use engine_splat::types::SplatGpu;
    use engine_volume::{
        VolumeBakeConfig, VolumeComp, VolumePresetKind, VolumeSourceKind, bake_preset_volume,
    };

    engine_scene::plugins::ensure_builtin_components_registered();
    let Ok(gpu) = GpuContext::new_headless() else {
        return;
    };

    let tmp_dir = std::env::temp_dir().join("splax_m1_pak_external_assets_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let proj_dir = tmp_dir.join("game_src");
    std::fs::create_dir_all(proj_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(proj_dir.join("assets")).unwrap();

    // 1. Generate valid synthetic .glb, .ply, .vox, and .cvol assets inside game_src/assets/
    let sample_splats = vec![
        SplatGpu::new(
            Vec3::new(0.0, 0.2, 0.0),
            0.95,
            [0.08, 0.0, 0.0, 0.08, 0.0, 0.08],
            [240, 120, 60],
            0,
            10,
            FootprintShape::HardDisc,
            1,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ),
        SplatGpu::new(
            Vec3::new(0.35, 0.4, 0.1),
            0.95,
            [0.08, 0.0, 0.0, 0.08, 0.0, 0.08],
            [60, 210, 140],
            0,
            11,
            FootprintShape::HardDisc,
            2,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ),
    ];

    let glb_bytes = export_splats_to_bytes(
        &sample_splats,
        &AssetExportOptions {
            format: AssetFormat::Glb,
            ..Default::default()
        },
    )
    .expect("export glb");
    let ply_bytes = export_splats_to_bytes(
        &sample_splats,
        &AssetExportOptions {
            format: AssetFormat::Ply,
            ..Default::default()
        },
    )
    .expect("export ply");
    let vox_bytes = export_splats_to_bytes(
        &sample_splats,
        &AssetExportOptions {
            format: AssetFormat::Vox,
            ..Default::default()
        },
    )
    .expect("export vox");
    let cvol = bake_preset_volume(&VolumeBakeConfig {
        name: "PakCloud".into(),
        preset: VolumePresetKind::SmokePlume,
        resolution: 16,
        frames: 2,
        frame_rate: 8.0,
        empty_threshold: 0.02,
        generate_mip1: true,
    });
    let cvol_bytes = cvol.to_bytes();

    std::fs::write(proj_dir.join("assets/prop.glb"), &glb_bytes).unwrap();
    std::fs::write(proj_dir.join("assets/cloud.ply"), &ply_bytes).unwrap();
    std::fs::write(proj_dir.join("assets/block.vox"), &vox_bytes).unwrap();
    std::fs::write(proj_dir.join("assets/smoke.cvol"), &cvol_bytes).unwrap();

    // 2. Build a SceneDoc v1 referencing all 4 external assets via res://assets/*
    let mut world = engine_ecs::world::GameWorld::new(engine_ecs::world::SceneMeta {
        name: "Packed External Assets Scene".into(),
        default_res: 0.12,
        default_palette: None,
        background: [0.05, 0.07, 0.12],
    });
    world.spawn_blueprint(
        EntityBlueprint {
            name: "PakGlb".into(),
            transform: Transform {
                pos: [-1.2, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "splat_asset",
            &SplatAssetRefComp {
                source_uri: Some("res://assets/prop.glb".into()),
                ..Default::default()
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "PakPly".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "splat_asset",
            &SplatAssetRefComp {
                source_uri: Some("res://assets/cloud.ply".into()),
                ..Default::default()
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "PakVox".into(),
            transform: Transform {
                pos: [1.2, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "splat_asset",
            &SplatAssetRefComp {
                source_uri: Some("res://assets/block.vox".into()),
                ..Default::default()
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "PakVolume".into(),
            transform: Transform {
                pos: [0.0, 0.8, 0.0],
                scale: [1.5, 1.5, 1.5],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "volume",
            &VolumeComp {
                source: VolumeSourceKind::SparseAsset {
                    uri: "res://assets/smoke.cvol".into(),
                    preset: VolumePresetKind::SmokePlume,
                    bake_res: 16,
                    frame_rate: 8.0,
                    looping: true,
                    playback_time: 0.0,
                },
                density_scale: 2.0,
                absorption_scale: 0.4,
                cast_volumetric_shadow: false,
                ..Default::default()
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "Sun".into(),
            ..Default::default()
        }
        .with_comp("directional_light", &DirectionalLightComp::default()),
    );
    let doc = SceneDoc::from_world(&world);
    doc.save_ron(&proj_dir.join("scenes/main.ron")).unwrap();

    let mut manifest = ProjectManifest::default();
    manifest.name = "M1PakTest".into();
    manifest.startup_scene = "res://scenes/main.ron".into();
    std::fs::write(
        proj_dir.join(PROJECT_MANIFEST_FILENAME),
        ron::ser::to_string_pretty(&manifest, ron::ser::PrettyConfig::default()).unwrap(),
    )
    .unwrap();

    let pak_path = tmp_dir.join("standalone.splaxpak");
    let report = pack_directory_with_options(&proj_dir, &pak_path, &SplaxPakCookOptions::default())
        .expect("pack external assets");
    assert_eq!(report.file_count, 6);

    // 3. Delete source folder completely so ZERO disk files remain!
    std::fs::remove_dir_all(&proj_dir).expect("remove source dir");
    assert!(!proj_dir.exists());

    // 4. Load purely from .splaxpak and verify splats + cvol + headless render succeed!
    let project = ProjectContext::open_pak(&pak_path).expect("open standalone pak");
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        project,
        None,
    );
    host.state.camera.target = Vec3::new(0.0, 0.25, 0.0);
    host.state.camera.distance = 4.2;
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let eff_cam = host.effective_camera();
    let eff_settings = host.effective_render_settings();
    host.sync_scene_lighting(&eff_settings);

    assert!(
        host.pool.splat_count >= 4,
        "Expected GLB+PLY+VOX splats loaded strictly from .splaxpak, got {}",
        host.pool.splat_count
    );
    assert!(
        host.state.assets.volume_cache_count() >= 1,
        "Expected .cvol volume cached from .splaxpak"
    );
    // Verify repeated URI load hits the VFS volume cache (0 extra disk/file loads!)
    let loads_before = host.state.assets.file_load_count();
    let vol_ref = host
        .state
        .assets
        .ensure_volume_uri_loaded("res://assets/smoke.cvol")
        .expect("ensure_volume_uri_loaded res://assets/smoke.cvol");
    assert_eq!(vol_ref.name, "PakCloud");
    assert_eq!(host.state.assets.file_load_count(), loads_before);

    let (_w, _h, rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &eff_cam,
        &eff_settings,
        0.1,
        1,
    );
    let unique_colors: std::collections::HashSet<[u8; 3]> =
        rgba.chunks_exact(4).map(|c| [c[0], c[1], c[2]]).collect();
    assert!(
        unique_colors.len() >= 4,
        "Packed .splaxpak scene with GLB/PLY/VOX/CVOL must render rich pixels, got {} unique colors",
        unique_colors.len()
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
