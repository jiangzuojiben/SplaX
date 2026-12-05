use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand, EngineQuery, RenderSettingsPatch};
use engine_core::render_settings::{
    DitherMode, ExposureMode, LightingSettings, PostProcessSettings, SortMode, VolSplatBlendMode,
};
use engine_ecs::components::Transform;
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use std::path::PathBuf;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn count_lit_pixels(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4)
        .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
        .count()
}

fn rgba8_rgb_rmse(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "RGBA8 buffers must have identical byte length");
    let pixels = (a.len() / 4).max(1);
    let mut sq_sum = 0.0f64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            let d = (pa[c] as f64 - pb[c] as f64) / 255.0;
            sq_sum += d * d;
        }
    }
    (sq_sum / (pixels * 3) as f64).sqrt()
}

#[test]
fn mpm_stress_lab_scene_all_materials_force_fields_and_rollback() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let scene_path = workspace_root().join("scenes").join("mpm_stress_lab.ron");
    assert!(
        scene_path.exists(),
        "MPM stress lab scene must exist at {}",
        scene_path.display()
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        480,
        270,
        Some(&scene_path),
    );
    let edit_entity_count = host.state.world.entity_count();
    assert!(
        edit_entity_count >= 12,
        "Expected full MPM stress lab bays, got {edit_entity_count} entities"
    );
    assert!(
        host.mpm.particle_count() > 200,
        "Expected active MPM particles across all 6+ materials, got {}",
        host.mpm.particle_count()
    );
    assert!(
        host.mpm.rigid_body_count() >= 2,
        "Expected DynamicRigid + KinematicRigid bodies, got {}",
        host.mpm.rigid_body_count()
    );
    assert!(
        host.mpm.cloth_sheet_count() >= 1,
        "Expected tearable cloth sheet(s), got {}",
        host.mpm.cloth_sheet_count()
    );
    assert!(
        host.mpm.force_field_count() >= 3,
        "Expected Vortex + RadialExplosion + GravityZone force fields, got {}",
        host.mpm.force_field_count()
    );
    assert!(
        host.mpm.collider_count() >= 2,
        "Expected static floor + angled ramp colliders, got {}",
        host.mpm.collider_count()
    );

    // Step 30 deterministic Play frames and read back MPM telemetry
    host.enter_play();
    host.pause_play();
    host.step_sim(30, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
    assert_eq!(
        stats.nan_count, 0,
        "30-frame MPM stress lab simulation must produce 0 NaNs (stats={stats:?})"
    );
    assert!(
        stats.particle_count > 200,
        "Active MPM particles must remain populated (got {})",
        stats.particle_count
    );
    assert!(
        stats.avg_speed > 0.01 && stats.max_speed > 0.05 && stats.max_speed.is_finite(),
        "Expected realistic non-zero speeds across force fields & falling bodies (stats={stats:?})"
    );

    // Render live Play frame and verify non-black RGBA8 output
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
        0.5,
        1,
    );
    assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
    let lit = count_lit_pixels(&rgba);
    assert!(
        lit > 100,
        "MPM stress lab Play render must produce non-black pixels (lit={lit})"
    );

    // Verify O(1) stop_play() rollback (zero full splat re-upload, Edit state restored)
    let uploads_before_stop = host.pool.splat_upload_count();
    host.stop_play();
    host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
    assert!(!host.mode.is_playing(), "stop_play must return to Edit mode");
    assert!(!host.pool.use_live, "stop_play must switch pool back to rest_splats_buf");
    assert!(host.play_world.is_none(), "stop_play must drop play_world snapshot");
    assert_eq!(host.state.world.entity_count(), edit_entity_count);
    assert_eq!(
        host.pool.splat_upload_count(),
        uploads_before_stop,
        "stop_play rollback must be O(1) without full splat re-upload"
    );
}

#[test]
fn render_sort_mode_parity_and_pbr_volumetric_scenes() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let scenes_dir = workspace_root().join("scenes");
    for scene_file in [
        "pbr_lighting_showcase.ron",
        "painterly_impasto_showcase.ron",
        "dual_track_volumetric_showcase.ron",
    ] {
        let scene_path = scenes_dir.join(scene_file);
        assert!(
            scene_path.exists(),
            "Showcase scene must exist at {}",
            scene_path.display()
        );

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            320,
            180,
            Some(&scene_path),
        );

        let mut vol_cfg = host.state.settings.volume.clone();
        vol_cfg.vol_splat_blend_mode = VolSplatBlendMode::SortedAlpha;
        vol_cfg.blue_noise_jitter = false;
        let mut post_cfg = PostProcessSettings::default();
        post_cfg.dither_8bit = false;

        let render_with_sort = |host: &mut EngineHost, mode: SortMode| -> (u32, u32, Vec<u8>) {
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some("painterly_oil".into()),
                        sort_mode: Some(mode),
                        dither_mode: Some(DitherMode::Bayer4x4),
                        volume: Some(vol_cfg.clone()),
                        post: Some(post_cfg.clone()),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
            host.renderer.reset_volume_sim();
            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            host.sync_scene_lighting(&eff_settings);
            host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            )
        };

        let (w_cpu, h_cpu, px_cpu) = render_with_sort(&mut host, SortMode::CpuCounting);
        let (w_gpu, h_gpu, px_gpu) = render_with_sort(&mut host, SortMode::GpuRadix);

        assert!(w_cpu > 0 && h_cpu > 0);
        assert_eq!(
            (w_cpu, h_cpu),
            (w_gpu, h_gpu),
            "CpuCounting and GpuRadix dimensions must match for {scene_file}"
        );
        assert!(
            count_lit_pixels(&px_cpu) > 100 && count_lit_pixels(&px_gpu) > 100,
            "Both sort modes must produce non-black RGBA8 frames for {scene_file}"
        );
        let rmse = rgba8_rgb_rmse(&px_cpu, &px_gpu);
        assert!(
            rmse < 0.08,
            "SortMode::CpuCounting vs SortMode::GpuRadix parity RMSE too high on {scene_file}: rmse={rmse:.4}"
        );

        // Verify AutoHistogram exposure + full lighting stack renders cleanly on PBR showcase
        if scene_file == "pbr_lighting_showcase.ron" {
            let mut auto_post = PostProcessSettings::default();
            auto_post.exposure_mode = ExposureMode::AutoHistogram;
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some("painterly_oil".into()),
                        sort_mode: Some(SortMode::GpuRadix),
                        lighting: Some(LightingSettings::default()),
                        post: Some(auto_post),
                        ..Default::default()
                    },
                },
                None,
            )
            .unwrap();
            host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();
            let eff_cam = host.effective_camera();
            let eff_settings = host.effective_render_settings();
            host.sync_scene_lighting(&eff_settings);
            let (aw0, ah0, px0) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            );
            let (aw1, ah1, px1) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.15,
                1,
            );
            assert_eq!((aw0, ah0), (aw1, ah1));
            assert!(
                count_lit_pixels(&px0) > 100 && count_lit_pixels(&px1) > 100,
                "AutoHistogram exposure + lighting must render cleanly across adaptation frames"
            );
        }
    }
}

#[test]
fn volumetric_procedural_shapes_and_multipass_gpu_safety() {
    use engine_anim::{
        AnimClip, AnimPlayerComp, BoneDef, BoneTrack, Easing, Keyframe, SkeletonComp, SkeletonRig,
        WeightZone,
    };
    use engine_chemistry::{ElementKind, EnvironmentFieldComp, EnvironmentFieldConfig};
    use engine_ecs::components::DirectionalLightComp;
    use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_terrain::{TerrainComp, TerrainGenConfig, TerrainTrailConfig, TrailChannel};
    use engine_volume::{VolumeComp, VolumeProceduralShape, VolumeSourceKind};

    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    // Part A: Procedural Box & Cylinder volumes alongside smolder_volumetric_showcase.ron
    let smolder_path = workspace_root()
        .join("scenes")
        .join("smolder_volumetric_showcase.ron");
    assert!(
        smolder_path.exists(),
        "Smolder volumetric showcase scene must exist at {}",
        smolder_path.display()
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        180,
        Some(&smolder_path),
    );

    let box_vol = VolumeComp {
        source: VolumeSourceKind::Procedural {
            shape: VolumeProceduralShape::Box,
            fbm_octaves: 3,
            fbm_scale: 3.0,
            scroll_vel: [0.0, -0.25, 0.0],
            edge_softness: 0.16,
        },
        albedo: [0.72, 0.88, 0.96],
        density_scale: 3.2,
        absorption_scale: 1.0,
        ..Default::default()
    };
    let cyl_vol = VolumeComp {
        source: VolumeSourceKind::Procedural {
            shape: VolumeProceduralShape::Cylinder,
            fbm_octaves: 3,
            fbm_scale: 3.2,
            scroll_vel: [0.0, -0.35, 0.0],
            edge_softness: 0.16,
        },
        albedo: [0.95, 0.78, 0.60],
        density_scale: 3.2,
        absorption_scale: 1.0,
        ..Default::default()
    };

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Rpc,
        EngineCommand::SpawnEntity {
            blueprint: EntityBlueprint {
                name: "ProceduralBoxVolume".into(),
                tags: vec!["volume".into(), "procedural_box".into()],
                transform: Transform {
                    pos: [-0.25, 1.05, 0.35],
                    rot_deg: [0.0, 0.0, 0.0],
                    scale: [1.3, 1.1, 1.3],
                },
                ..Default::default()
            }
            .with_comp("volume", &box_vol),
        },
        None,
    )
    .unwrap();
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Rpc,
        EngineCommand::SpawnEntity {
            blueprint: EntityBlueprint {
                name: "ProceduralCylinderVolume".into(),
                tags: vec!["volume".into(), "procedural_cylinder".into()],
                transform: Transform {
                    pos: [1.65, 1.05, 0.35],
                    rot_deg: [0.0, 0.0, 0.0],
                    scale: [1.2, 1.5, 1.2],
                },
                ..Default::default()
            }
            .with_comp("volume", &cyl_vol),
        },
        None,
    )
    .unwrap();
    host.run_sync_schedule(&gpu.device, &gpu.queue, None).unwrap();

    // Verify CPU transmittance raycast & density queries for both Box and Cylinder shapes
    let box_density = engine_scene::volume_query::sample_world_volume_density(
        &host.state.world,
        glam::Vec3::new(-0.25, 1.05, 0.35),
    );
    assert!(
        box_density > 1.0,
        "Procedural Box volume center must report positive density (got {box_density:.3})"
    );
    let cyl_density = engine_scene::volume_query::sample_world_volume_density(
        &host.state.world,
        glam::Vec3::new(1.65, 1.05, 0.35),
    );
    assert!(
        cyl_density > 1.0,
        "Procedural Cylinder volume center must report positive density (got {cyl_density:.3})"
    );

    let box_ray = host
        .bus
        .query_cpu(
            &host.state,
            EngineQuery::VolumeTransmittanceRay {
                from: [-1.45, 1.05, 0.35],
                to: [0.95, 1.05, 0.35],
            },
        )
        .unwrap();
    let t_box = box_ray["transmittance"].as_f64().unwrap();
    assert!(
        t_box < 0.55,
        "Ray through Procedural Box volume must attenuate transmittance (T={t_box:.3})"
    );

    let cyl_ray = host
        .bus
        .query_cpu(
            &host.state,
            EngineQuery::VolumeTransmittanceRay {
                from: [1.65, 1.05, -0.95],
                to: [1.65, 1.05, 1.65],
            },
        )
        .unwrap();
    let t_cyl = cyl_ray["transmittance"].as_f64().unwrap();
    assert!(
        t_cyl < 0.55,
        "Ray through Procedural Cylinder volume must attenuate transmittance (T={t_cyl:.3})"
    );

    // Render Smolder showcase + added Box & Cylinder volumes cleanly
    let eff_cam = host.effective_camera();
    let eff_settings = host.effective_render_settings();
    host.sync_scene_lighting(&eff_settings);
    let (vw, vh, v_rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &eff_cam,
        &eff_settings,
        0.2,
        1,
    );
    assert!(vw > 0 && vh > 0 && count_lit_pixels(&v_rgba) > 100);

    // Part B: Combined multi-pass GPU safety (Skinning + TerrainTrails + ChemistrySurface together)
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "Multipass GPU Safety Scene".into(),
        default_res: 0.14,
        ..Default::default()
    });

    let mut tc = TerrainComp::new(TerrainGenConfig {
        seed: 99,
        grid_x: 17,
        grid_z: 17,
        cell_size: 0.35,
        chunk_size: 16,
        amplitude: 0.35,
        terrace_steps: None,
        scatter_enabled: false,
        water_level: None,
        ..Default::default()
    });
    tc.trails_config = TerrainTrailConfig {
        enabled: true,
        max_contacts: 32,
        decay_seconds: 5.0,
        ripple_speed: 1.5,
        print_depth: 0.05,
        press_displacement: 0.16,
    };
    tc.ensure_grid();
    world.spawn_blueprint(
        EntityBlueprint {
            name: "MultipassTerrain".into(),
            tags: vec!["terrain".into()],
            ..Default::default()
        }
        .with_comp("terrain", &tc),
    );

    let mut chem = EnvironmentFieldComp::new(EnvironmentFieldConfig {
        grid_x: 16,
        grid_z: 16,
        cell_size: 0.4,
        ..Default::default()
    });
    chem.seed_from_scene_terrain = true;
    world.spawn_blueprint(
        EntityBlueprint {
            name: "MultipassChemField".into(),
            tags: vec!["chemistry".into()],
            ..Default::default()
        }
        .with_comp("environment_field", &chem),
    );

    let rig = SkeletonRig {
        name: "MiniSlimeRig".into(),
        bones: vec![
            BoneDef {
                name: "Base".into(),
                parent: None,
                rest_pos: [0.0, -0.45, 0.0],
                ..Default::default()
            },
            BoneDef {
                name: "Tip".into(),
                parent: Some(0),
                rest_pos: [0.0, 0.90, 0.0],
                ..Default::default()
            },
        ],
        sockets: vec![],
        weight_zones: vec![
            WeightZone {
                bone_name: "Base".into(),
                p0: [0.0, -0.6, 0.0],
                p1: [0.0, 0.0, 0.0],
                radius: 0.45,
                falloff: 0.4,
                weight: 1.0,
            },
            WeightZone {
                bone_name: "Tip".into(),
                p0: [0.0, 0.0, 0.0],
                p1: [0.0, 0.6, 0.0],
                radius: 0.45,
                falloff: 0.4,
                weight: 1.0,
            },
        ],
    };
    let wobble = AnimClip {
        name: "Wobble".into(),
        duration: 0.8,
        looping: true,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Tip".into(),
            keyframes: vec![
                Keyframe::rot(0.0, [0.0, 0.0, -22.0], Easing::EaseInOut),
                Keyframe::rot(0.4, [0.0, 0.0, 22.0], Easing::EaseInOut),
                Keyframe::rot(0.8, [0.0, 0.0, -22.0], Easing::Linear),
            ],
        }],
        notifies: vec![],
    };
    world.spawn_blueprint(
        EntityBlueprint {
            name: "SkinnedActor".into(),
            tags: vec!["skinned".into(), "anim".into()],
            transform: Transform {
                pos: [0.0, 0.85, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.28,
                    half_height: 0.42,
                },
                op: CsgOp::Union,
                modifiers: vec![],
                res_override: Some(0.14),
                splat_scale: 0.92,
                anisotropy: 0.26,
                jitter: 0.14,
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [72, 232, 152],
                outline_group_id: 12,
                ..Default::default()
            },
        )
        .with_comp(
            "skeleton",
            &SkeletonComp {
                rig,
                skinned: true,
                show_gizmos: false,
                ..Default::default()
            },
        )
        .with_comp(
            "anim_player",
            &AnimPlayerComp {
                enabled: true,
                playing: true,
                speed: 1.0,
                default_clip: Some("Wobble".into()),
                clips: vec![wobble],
                ..Default::default()
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "SunLight".into(),
            transform: Transform {
                pos: [2.0, 4.0, 2.0],
                rot_deg: [-42.0, 35.0, 0.0],
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp("directional_light", &DirectionalLightComp::default()),
    );
    world.rebuild_children_and_transforms();

    let tmp_ron = std::env::temp_dir().join(format!(
        "splax_multipass_gpu_safety_{}.ron",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_ron);
    SceneDoc::from_world(&world)
        .save_ron(&tmp_ron)
        .expect("serialize multipass scene");

    host.load_file(&gpu.device, &gpu.queue, &tmp_ron)
        .expect("load multipass scene");
    let _ = std::fs::remove_file(&tmp_ron);

    assert!(
        host.skinner.has_skinned_splats(),
        "Combined scene must bind GPU skinned splats"
    );
    assert!(
        host.terrain_trails.has_terrain_splats(),
        "Combined scene must bind GPU terrain trail splats"
    );

    host.enter_play();
    host.pause_play();
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Rpc,
        EngineCommand::TerrainAddTrail {
            pos_xz: [0.0, 0.0],
            channel: TrailChannel::Print,
            radius: 0.6,
            strength: 1.0,
        },
        None,
    )
    .unwrap();
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Rpc,
        EngineCommand::ChemistryInject {
            entity: None,
            pos_xz: [0.0, 0.0],
            radius: 1.2,
            element: ElementKind::Fire,
            strength: 1.5,
            edit_persistent: false,
        },
        None,
    )
    .unwrap();
    host.step_sim(6, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    assert!(
        host.skinner.dispatch_count() > 0,
        "GpuSplatSkinner must dispatch during Play"
    );
    assert!(
        host.terrain_trails.dispatch_count() > 0,
        "GpuTerrainTrails must dispatch during Play"
    );
    assert!(
        host.chemistry_surface.dispatch_count() > 0,
        "GpuChemistrySurface must dispatch during Play"
    );

    let eff_cam = host.effective_camera();
    let eff_settings = host.effective_render_settings();
    host.sync_scene_lighting(&eff_settings);
    let (mw, mh, m_rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &eff_cam,
        &eff_settings,
        0.1,
        1,
    );
    assert!(mw > 0 && mh > 0 && m_rgba.len() == (mw * mh * 4) as usize);
    assert!(
        count_lit_pixels(&m_rgba) > 100,
        "Combined skinning + terrain trails + chemistry surface scene must render cleanly"
    );

    host.stop_play();
    assert!(!host.mode.is_playing());
}

#[test]
fn clay_debug_view_strips_albedo_and_preserves_colored_lighting() {
    use engine_core::render_settings::{DebugView, StylizationPipelineMode};
    use engine_ecs::components::PointLightComp;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};

    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_scene = std::env::temp_dir().join(format!(
        "splax_clay_view_{}.ron",
        std::process::id()
    ));

    let mut world = GameWorld::new(SceneMeta {
        name: "ClayLightingTest".into(),
        ..SceneMeta::default()
    });
    world.spawn_blueprint(
        EntityBlueprint {
            name: "RedSphere".into(),
            transform: Transform {
                pos: [-1.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.75 },
                op: CsgOp::Union,
                res_override: Some(0.1),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [245, 20, 20],
                ..PixelMaterialComp::default()
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "BlueSphere".into(),
            transform: Transform {
                pos: [1.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.75 },
                op: CsgOp::Union,
                res_override: Some(0.1),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [20, 40, 245],
                ..PixelMaterialComp::default()
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "GreenKeyLight".into(),
            transform: Transform {
                pos: [0.0, 0.6, 1.8],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "point_light",
            &PointLightComp {
                color: [0.1, 1.0, 0.25],
                intensity: 14.0,
                radius: 8.0,
                ..PointLightComp::default()
            },
        ),
    );

    SceneDoc::from_world(&world).save_ron(&tmp_scene).unwrap();
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        240,
        Some(&tmp_scene),
    );
    host.state.camera.target = glam::Vec3::ZERO;
    host.state.camera.yaw = 0.0;
    host.state.camera.pitch = 0.15;
    host.state.camera.distance = 4.2;
    host.state.settings.pipeline_mode = StylizationPipelineMode::PainterlyImpasto;
    host.state.settings.pixel_scale = 1;
    host.state.settings.outline_enabled = false;
    host.state.settings.relight_strength = 1.0;

    let cam = host.effective_camera();
    let mut final_settings = host.effective_render_settings();
    final_settings.debug_view = DebugView::Final;
    host.sync_scene_lighting(&final_settings);
    let (w, h, final_rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &final_settings,
        0.0,
        0,
    );

    let mut clay_settings = final_settings.clone();
    clay_settings.debug_view = DebugView::Clay;
    host.sync_scene_lighting(&clay_settings);
    let (cw, ch, clay_rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &clay_settings,
        0.0,
        1,
    );
    let _ = std::fs::remove_file(&tmp_scene);
    assert_eq!((w, h), (cw, ch));
    assert!(count_lit_pixels(&clay_rgba) > 200);

    // Sample average R-B delta on left half (RedSphere) vs right half (BlueSphere)
    let sample_rb_delta = |rgba: &[u8], x0: u32, x1: u32| -> (f64, f64) {
        let mut rb_sum = 0.0f64;
        let mut g_sum = 0.0f64;
        let mut cnt = 0usize;
        for y in (h / 3)..((2 * h) / 3) {
            for x in x0..x1 {
                let i = ((y * w + x) * 4) as usize;
                let r = rgba[i] as f64;
                let g = rgba[i + 1] as f64;
                let b = rgba[i + 2] as f64;
                if r + g + b > 90.0 {
                    rb_sum += r - b;
                    g_sum += g;
                    cnt += 1;
                }
            }
        }
        if cnt == 0 {
            (0.0, 0.0)
        } else {
            (rb_sum / cnt as f64, g_sum / cnt as f64)
        }
    };

    let (final_left_rb, _) = sample_rb_delta(&final_rgba, w / 6, (w * 5) / 12);
    let (final_right_rb, _) = sample_rb_delta(&final_rgba, (w * 7) / 12, (w * 5) / 6);
    let (clay_left_rb, clay_left_g) = sample_rb_delta(&clay_rgba, w / 6, (w * 5) / 12);
    let (clay_right_rb, clay_right_g) = sample_rb_delta(&clay_rgba, (w * 7) / 12, (w * 5) / 6);

    let final_chroma_gap = (final_left_rb - final_right_rb).abs();
    let clay_chroma_gap = (clay_left_rb - clay_right_rb).abs();
    assert!(
        final_chroma_gap > 40.0,
        "Final view must distinguish red vs blue spheres (gap={final_chroma_gap:.1})"
    );
    assert!(
        clay_chroma_gap < final_chroma_gap * 0.35,
        "Clay view must strip per-object albedo difference (final_gap={final_chroma_gap:.1}, clay_gap={clay_chroma_gap:.1})"
    );
    assert!(
        clay_left_g > 60.0 && clay_right_g > 60.0,
        "Clay view must retain colored local lighting (left_g={clay_left_g:.1}, right_g={clay_right_g:.1})"
    );
}

#[test]
fn m2_rtt_ui_on_3d_crt_textured_surface_and_video_sequence() {
    use engine_core::render_ext::{TexturedSurfaceMeshKind, VideoSourceKind};
    use engine_ecs::components::{TexturedSurfaceComp, VideoSourceComp};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
    use engine_ui::{UiAnchor, UiCanvasComp, UiNode, UiNodeKind};
    use engine_vfs::ProjectContext;

    engine_scene::plugins::ensure_builtin_components_registered();
    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping M2 RTT UI / TexturedSurface GPU test (no GPU adapter available)");
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!("splax_m2_rtt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let frames_dir = tmp_dir.join("frames");
    std::fs::create_dir_all(&frames_dir).unwrap();
    let scene_path = tmp_dir.join("scene.ron");

    // Write 2 synthetic PNG frames (frame 0 = solid red, frame 1 = solid blue)
    let img0 = image::RgbaImage::from_pixel(16, 16, image::Rgba([240, 20, 20, 255]));
    img0.save(frames_dir.join("f_0000.png")).unwrap();
    let img1 = image::RgbaImage::from_pixel(16, 16, image::Rgba([20, 30, 245, 255]));
    img1.save(frames_dir.join("f_0001.png")).unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    // 1. Offscreen UI RTT canvas driving "crt_tex"
    let mut crt_root = UiNode::root_container();
    crt_root.bg_color = [10, 20, 12, 255];
    let mut panel = UiNode::root_container();
    panel.id = "crt_glow_bar".to_string();
    panel.kind = UiNodeKind::Panel;
    panel.anchor = UiAnchor::Center;
    panel.size = [110.0, 96.0];
    panel.bg_color = [30, 255, 70, 255];
    let mut label = UiNode::root_container();
    label.id = "crt_text".to_string();
    label.kind = UiNodeKind::Label;
    label.anchor = UiAnchor::Center;
    label.size = [100.0, 24.0];
    label.text = "SYS OK".to_string();
    label.text_color = [255, 255, 255, 255];
    panel.children.push(label);
    crt_root.children.push(panel);

    world.spawn_blueprint(
        EntityBlueprint {
            name: "CrtUiRtt".into(),
            ..Default::default()
        }
        .with_comp(
            "ui_canvas",
            &UiCanvasComp {
                enabled: true,
                layer_order: 0,
                pixel_scale: 1,
                render_target: Some("crt_tex".to_string()),
                render_target_size: [128, 128],
                root: crt_root,
            },
        ),
    );

    // 2. Left 3D quad bound to "dyn://crt_tex" with bright emissive glow -> HDR + Bloom
    world.spawn_blueprint(
        EntityBlueprint {
            name: "CrtScreen3D".into(),
            transform: Transform {
                pos: [-1.15, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "textured_surface",
            &TexturedSurfaceComp {
                mesh: TexturedSurfaceMeshKind::Quad {
                    width: 1.8,
                    height: 1.8,
                },
                albedo_tex: Some("dyn://crt_tex".to_string()),
                emissive_tex: Some("dyn://crt_tex".to_string()),
                base_color: [20, 30, 20],
                emissive_color: [0.3, 1.0, 0.3],
                emissive_intensity: 2.5,
                roughness: 0.4,
                metallic: 0.0,
                double_sided: true,
                outline_group_id: 1,
                cast_shadows: false,
                enabled: true,
                ..TexturedSurfaceComp::default()
            },
        ),
    );

    // 3. 3DGS Splat sphere positioned IN FRONT of right edge of CrtScreen3D to test G-Buffer occlusion!
    world.spawn_blueprint(
        EntityBlueprint {
            name: "FrontOcclusionSphere".into(),
            transform: Transform {
                pos: [-0.55, 0.0, 1.1],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.45 },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [240, 220, 40],
                ..PixelMaterialComp::default()
            },
        ),
    );

    // 4. Right 3D quad bound to VideoSourceComp deterministic image sequence "video_seq"
    world.spawn_blueprint(
        EntityBlueprint {
            name: "VideoBoard".into(),
            transform: Transform {
                pos: [1.15, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "video_source",
            &VideoSourceComp {
                target_slot: "video_seq".to_string(),
                source: VideoSourceKind::ImageSequence {
                    uri_pattern: "res://frames/f_{:04}.png".to_string(),
                    frame_count: 2,
                    fps: 10.0,
                    looping: true,
                },
                playing: true,
                playback_time: 0.0,
                speed: 1.0,
            },
        )
        .with_comp(
            "textured_surface",
            &TexturedSurfaceComp {
                mesh: TexturedSurfaceMeshKind::Quad {
                    width: 1.8,
                    height: 1.8,
                },
                albedo_tex: Some("dyn://video_seq".to_string()),
                emissive_tex: None,
                base_color: [255, 255, 255],
                emissive_color: [0.0, 0.0, 0.0],
                emissive_intensity: 0.0,
                roughness: 0.5,
                metallic: 0.0,
                double_sided: true,
                outline_group_id: 2,
                cast_shadows: false,
                enabled: true,
                ..TexturedSurfaceComp::default()
            },
        ),
    );

    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        240,
        project,
        Some(&scene_path),
    );
    host.state.camera.target = glam::Vec3::ZERO;
    host.state.camera.yaw = 0.0;
    host.state.camera.pitch = 0.0;
    host.state.camera.distance = 4.6;
    host.state.settings.pixel_scale = 1;
    host.state.settings.outline_enabled = false;
    host.state.settings.post.bloom_enabled = true;
    host.state.settings.post.bloom_threshold = 0.8;
    host.state.settings.post.bloom_intensity = 0.6;
    host.state.settings.ambient_strength = 0.7;

    let sample_avg_rgb = |rgba: &[u8], w: u32, h: u32, x0: u32, x1: u32| -> (f64, f64, f64) {
        let mut r = 0.0f64;
        let mut g = 0.0f64;
        let mut b = 0.0f64;
        let mut cnt = 0usize;
        for y in (h / 3)..((2 * h) / 3) {
            for x in x0..x1 {
                let i = ((y * w + x) * 4) as usize;
                r += rgba[i] as f64;
                g += rgba[i + 1] as f64;
                b += rgba[i + 2] as f64;
                cnt += 1;
            }
        }
        let c = cnt.max(1) as f64;
        (r / c, g / c, b / c)
    };

    // Frame 0: CRT screen (left) glows green, Video board (right) shows frame 0 (red)
    host.sync_dynamic_surfaces_and_videos(&gpu.device, &gpu.queue, 0.0, false);
    let cam = host.effective_camera();
    let settings = host.effective_render_settings();
    host.sync_scene_lighting(&settings);
    let (w0, h0, px0) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &settings,
        0.0,
        1,
    );
    assert!(
        host.renderer.dynamic_textures().contains("crt_tex"),
        "UiCanvasComp RTT must allocate and populate 'crt_tex' in DynamicTexturePool"
    );
    assert!(
        host.renderer.dynamic_textures().contains("video_seq"),
        "VideoSourceComp must upload 'video_seq' in DynamicTexturePool"
    );
    let (crt_r, crt_g, crt_b) = sample_avg_rgb(&px0, w0, h0, (w0 * 10) / 100, (w0 * 18) / 100);
    assert!(
        crt_g > crt_r + 30.0 && crt_g > crt_b + 30.0 && crt_g > 90.0,
        "Left 3D CRT quad must show glowing green offscreen RTT UI (r={crt_r:.1}, g={crt_g:.1}, b={crt_b:.1})"
    );
    let (vid0_r, _, vid0_b) = sample_avg_rgb(&px0, w0, h0, (w0 * 2) / 3, (w0 * 7) / 8);
    assert!(
        vid0_r > vid0_b + 30.0,
        "Video board frame 0 must display red frame (r={vid0_r:.1}, b={vid0_b:.1})"
    );

    // Advance 0.15s (@ 10 fps -> frame 1 = blue!)
    host.sync_dynamic_surfaces_and_videos(&gpu.device, &gpu.queue, 0.15, true);
    let (w1, h1, px1) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &settings,
        0.15,
        1,
    );
    let (vid1_r, _, vid1_b) = sample_avg_rgb(&px1, w1, h1, (w1 * 2) / 3, (w1 * 7) / 8);
    assert!(
        vid1_b > vid1_r + 30.0,
        "Video board after 0.15s must advance deterministically to blue frame 1 (r={vid1_r:.1}, b={vid1_b:.1})"
    );
    let vid_rmse = rgba8_rgb_rmse(&px0, &px1);
    assert!(
        vid_rmse > 0.05,
        "Advancing VideoSourceComp frame must measurably change rendered output (rmse={vid_rmse:.4})"
    );

    // Verify front 3DGS occlusion on center-left where FrontOcclusionSphere (yellow) occludes CrtScreen3D!
    let (occ_r, occ_g, occ_b) = sample_avg_rgb(&px1, w1, h1, (w1 * 34) / 100, (w1 * 41) / 100);
    assert!(
        occ_r > occ_b + 20.0 && occ_g > occ_b + 20.0,
        "Front 3DGS splat sphere must occlude rear TexturedSurfaceComp (r={occ_r:.1}, g={occ_g:.1}, b={occ_b:.1})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn m3_custom_rgraph_glyphoras_and_scanline_ca_and_dynamic_splat_patch() {
    use engine_core::render_ext::{
        CustomBindingRef, CustomBufDesc, CustomBufKind, CustomPassDesc, CustomPassKind,
        CustomRenderGraphSpec, CustomRenderHook, CustomTexDesc, CustomTexSize,
        CustomWorkgroupMode, DynamicTextureFormat,
    };
    use engine_ecs::components::{CustomRenderPassComp, DynamicSplatComp, ScriptComp};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
    use engine_vfs::ProjectContext;

    engine_scene::plugins::ensure_builtin_components_registered();
    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping M3 CustomRenderGraph GPU test (no GPU adapter available)");
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!("splax_m3_rgraph_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("shaders")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();
    let scene_path = tmp_dir.join("scene.ron");

    // 1. Write a BeforeBloom WGSL + .rgraph.ron demonstrating `#include "splax/common.wgsl"` + persistent ping-pong
    let glyph_wgsl = r#"
#include "splax/common.wgsl"

struct GlyphParams {
    tint_strength: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> frame: CustomFrameUniform;
@group(0) @binding(1) var src_hdr: texture_2d<f32>;
@group(0) @binding(2) var prev_hist: texture_2d<f32>;
@group(0) @binding(3) var<uniform> params: GlyphParams;
@group(0) @binding(4) var dst_hdr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var dst_hist: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_glyph(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(max(frame.params.z, 1.0));
    let h = u32(max(frame.params.w, 1.0));
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let base = textureLoad(src_hdr, px, 0).rgb;
    let prev = textureLoad(prev_hist, px, 0).rgb;
    let cell = ((gid.x / 8u + gid.y / 8u) & 1u) == 0u;
    let accent = select(vec3<f32>(0.05, 0.25, 0.9), vec3<f32>(0.1, 0.95, 0.35), cell);
    let blended = mixbox_lerp(base, accent, clamp(params.tint_strength, 0.0, 1.0));
    let next_h = mix(blended, prev, 0.25);
    textureStore(dst_hist, px, vec4<f32>(next_h, 1.0));
    textureStore(dst_hdr, px, vec4<f32>(next_h, 1.0));
}
"#;
    std::fs::write(tmp_dir.join("shaders/glyph.wgsl"), glyph_wgsl).unwrap();

    let rgraph_spec = CustomRenderGraphSpec {
        name: "m3_glyph_tint".to_string(),
        hook: CustomRenderHook::BeforeBloom,
        enabled: true,
        priority: 0,
        textures: vec![CustomTexDesc {
            name: "hist".to_string(),
            size: CustomTexSize::Virtual,
            format: DynamicTextureFormat::Rgba16Float,
            persistent: true,
        }],
        buffers: vec![CustomBufDesc {
            name: "params".to_string(),
            kind: CustomBufKind::Uniform,
            size_bytes: 16,
            initial_floats: vec![0.75, 0.0, 0.0, 0.0],
        }],
        passes: vec![CustomPassDesc {
            id: "glyph_pass".to_string(),
            kind: CustomPassKind::Compute {
                workgroup_mode: CustomWorkgroupMode::TextureTiles8x8,
            },
            shader_uri: "res://shaders/glyph.wgsl".to_string(),
            inline_wgsl: None,
            entry_point: "cs_glyph".to_string(),
            bindings: vec![
                CustomBindingRef::EngineFrameUniform,
                CustomBindingRef::EngineTex("scene_hdr".to_string()),
                CustomBindingRef::LocalPrevTex("hist".to_string()),
                CustomBindingRef::ParamBuf("params".to_string()),
                CustomBindingRef::EngineTarget("scene_hdr".to_string()),
                CustomBindingRef::LocalTarget("hist".to_string()),
            ],
            color_targets: Vec::new(),
        }],
    };
    let ron_str = ron::ser::to_string_pretty(&rgraph_spec, Default::default()).unwrap();
    std::fs::write(tmp_dir.join("shaders/glyph.rgraph.ron"), &ron_str).unwrap();

    // 2. Write a Luau script that spawns bright green dynamic splats via `ctx.splat.update_range` during Play
    let dyn_lua = r#"
local M = {}
function M.on_ready(ctx, self)
    ctx.splat.update_range(ctx.owner, 0, {
        { pos = { -0.5,  0.0, 0.2 }, scale = { 0.75, 0.75, 0.75 }, color = { 20, 255, 45 }, opacity = 1.0 },
        { pos = {  0.5,  0.0, 0.2 }, scale = { 0.75, 0.75, 0.75 }, color = { 20, 255, 45 }, opacity = 1.0 },
        { pos = {  0.0,  0.4, 0.2 }, scale = { 0.75, 0.75, 0.75 }, color = { 20, 255, 45 }, opacity = 1.0 },
        { pos = {  0.0, -0.4, 0.2 }, scale = { 0.75, 0.75, 0.75 }, color = { 20, 255, 45 }, opacity = 1.0 },
    })
end
return M
"#;
    std::fs::write(tmp_dir.join("scripts/dyn_cloud.luau"), dyn_lua).unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    world.spawn_blueprint(
        EntityBlueprint {
            name: "StaticBackdropSphere".into(),
            transform: Transform {
                pos: [0.0, 0.0, -0.8],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.7 },
                op: CsgOp::Union,
                res_override: Some(0.1),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [220, 220, 220],
                ..PixelMaterialComp::default()
            },
        )
        .with_comp(
            "custom_render_pass",
            &CustomRenderPassComp {
                graph_uri: "res://shaders/glyph.rgraph.ron".to_string(),
                enabled: false,
                params: Default::default(),
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "DynCloud".into(),
            ..Default::default()
        }
        .with_comp(
            "dynamic_splat",
            &DynamicSplatComp {
                capacity: 64,
                initial_uri: None,
                enabled: true,
            },
        )
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "dyn_cloud".to_string(),
                enabled: true,
                params: Default::default(),
            },
        ),
    );

    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        160,
        120,
        project,
        Some(&scene_path),
    );
    host.state.camera.target = glam::Vec3::ZERO;
    host.state.camera.yaw = 0.0;
    host.state.camera.pitch = 0.0;
    host.state.camera.distance = 3.8;
    host.state.settings.pixel_scale = 1;
    host.renderer.ensure_virtual_size(&gpu.device, 160, 120, 1);
    host.state.settings.outline_enabled = false;
    host.state.settings.ambient_strength = 0.8;

    // Baseline frame (custom graph disabled -> 0 custom passes injected)
    host.sync_custom_render_passes(&gpu.device, &gpu.queue);
    let cam = host.effective_camera();
    let settings = host.effective_render_settings();
    host.sync_scene_lighting(&settings);
    let (_, _, base_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &settings,
        0.0,
        1,
    );

    // Invalid WGSL must return Err cleanly without panicking
    let bad_err = engine_render::custom_graph::validate_custom_wgsl("@compute fn bad( { }");
    assert!(bad_err.is_err(), "Invalid WGSL must return Err cleanly");

    // Enable the custom BeforeBloom RenderGraph and verify output visibly changes!
    assert!(
        host.renderer.set_custom_graph_enabled("m3_glyph_tint", true),
        "m3_glyph_tint must be registered by CustomRenderPassComp"
    );
    let (_, _, custom_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &settings,
        0.016,
        1,
    );
    let rgraph_rmse = rgba8_rgb_rmse(&base_px, &custom_px);
    assert!(
        rgraph_rmse > 0.05,
        "Enabling BeforeBloom Custom RenderGraph must visibly alter output (rmse={rgraph_rmse:.4})"
    );

    // Enter Play -> `ctx.splat.update_range` patches DynamicSplatComp -> Stop rolls back!
    host.renderer.set_custom_graph_enabled("m3_glyph_tint", false);
    host.enter_play();
    host.pause_play();
    host.step_sim(1, Some(1.0 / 60.0));
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 160, 120);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let _ = host.run_sync_schedule(&gpu.device, &gpu.queue, None);
    let cam_play = host.effective_camera();
    let set_play = host.effective_render_settings();
    host.sync_scene_lighting(&set_play);
    let (_, _, play_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam_play,
        &set_play,
        0.032,
        1,
    );
    let dyn_rmse = rgba8_rgb_rmse(&base_px, &play_px);
    assert!(
        dyn_rmse > 0.04,
        "ctx.splat.update_range must visibly draw dynamic green splats (rmse={dyn_rmse:.4})"
    );

    host.stop_play();
    let _ = host.run_sync_schedule(&gpu.device, &gpu.queue, None);
    let (_, _, stop_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &settings,
        0.0,
        1,
    );
    let stop_rmse = rgba8_rgb_rmse(&base_px, &stop_px);
    assert!(
        stop_rmse < 0.01,
        "stop_play() must roll back DynamicSplatComp & persistent ping-pong state (rmse={stop_rmse:.4})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn m4_stylized_2_painterly_history_mixbox_pixel_rules_scanline_ca_and_iridescent_clouds() {
    use engine_core::render_settings::{
        ChromaticAberrationMode, LitEdgeMode, MaterialDitherRule, PainterlyBrushZone,
        PainterlyReliefLightMode, StylizationPipelineMode,
    };
    use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_vfs::ProjectContext;
    use engine_volume::components::{VolumeComp, VolumeProceduralShape, VolumeSourceKind};

    engine_scene::plugins::ensure_builtin_components_registered();
    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping M4 Stylized 2.0 GPU test (no GPU adapter available)");
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!("splax_m4_stylized2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let scene_path = tmp_dir.join("scene.ron");

    let mut world = GameWorld::new(SceneMeta::default());
    let sphere_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "StylizedHeroSphere".into(),
            transform: Transform {
                pos: [-0.45, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.95 },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [55, 130, 235],
                outline_group_id: 7,
                ..PixelMaterialComp::default()
            },
        ),
    );
    let cloud_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "IridescentCloud".into(),
            transform: Transform {
                pos: [0.65, 0.1, 0.0],
                scale: [1.8, 1.4, 1.5],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "volume",
            &VolumeComp {
                source: VolumeSourceKind::Procedural {
                    shape: VolumeProceduralShape::Sphere,
                    fbm_octaves: 3,
                    fbm_scale: 2.5,
                    scroll_vel: [0.0; 3],
                    edge_softness: 0.25,
                },
                albedo: [0.88, 0.90, 0.94],
                density_scale: 3.4,
                absorption_scale: 0.85,
                ..VolumeComp::default()
            },
        ),
    );

    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        160,
        120,
        project,
        Some(&scene_path),
    );
    host.state.camera.target = glam::Vec3::ZERO;
    host.state.camera.yaw = 0.0;
    host.state.camera.pitch = 0.0;
    host.state.camera.distance = 4.2;
    host.state.settings.pixel_scale = 1;
    host.renderer.ensure_virtual_size(&gpu.device, 160, 120, 1);
    host.state.settings.outline_enabled = true;
    host.state.settings.ambient_strength = 0.45;
    host.state.settings.relight_strength = 1.4;

    // 1. Painterly Impasto 2.0: off history vs Mixbox + Point2D + 4-Zone Brush + Ping-Pong History
    host.state.settings.pipeline_mode = StylizationPipelineMode::PainterlyImpasto;
    host.state.settings.painterly.history_enabled = false;
    host.state.settings.painterly.mixbox_blend = 0.0;
    host.state.settings.painterly.relief_light_mode = PainterlyReliefLightMode::SceneSun;
    let cam = host.effective_camera();
    let s_paint0 = host.effective_render_settings();
    host.sync_scene_lighting(&s_paint0);
    let (_, _, paint_base) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_paint0,
        0.0,
        1,
    );
    assert!(
        !host
            .renderer
            .last_graph_stats()
            .live_pass_names
            .contains(&"painterly_history_blend_pass"),
        "painterly_history_blend_pass must be zero-overhead skipped when history_enabled=false"
    );

    host.state.settings.painterly.mixbox_blend = 1.0;
    host.state.settings.painterly.relief_light_mode = PainterlyReliefLightMode::Point2D;
    host.state.settings.painterly.relief_point_uv = [0.2, 0.8];
    host.state.settings.painterly.brush_zones[0] = PainterlyBrushZone {
        enabled: true,
        hue_range: [0.0, 1.0],
        sat_min: 0.0,
        val_min: 0.0,
        brush_size_mult: 1.65,
        bristle_density_mult: 1.8,
        grain_mult: 1.4,
        paint_opacity_mult: 1.0,
    };
    host.state.settings.painterly.history_enabled = true;
    let s_paint1 = host.effective_render_settings();
    let (_, _, paint_2_f0) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_paint1,
        0.016,
        1,
    );
    assert!(
        host.renderer
            .last_graph_stats()
            .live_pass_names
            .contains(&"painterly_history_blend_pass"),
        "painterly_history_blend_pass must run when history_enabled=true"
    );
    let paint_rmse = rgba8_rgb_rmse(&paint_base, &paint_2_f0);
    assert!(
        paint_rmse > 0.03,
        "Painterly 2.0 Mixbox + Point2D + BrushZone must visibly alter frame (rmse={paint_rmse:.4})"
    );
    // Second frame tests cross-frame ping-pong read path cleanly without GPU validation issues
    let (_, _, _) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_paint1,
        0.032,
        1,
    );
    host.renderer.reset_painterly_history();

    // 2. Per-Material Pixel Rules & Lit-Side Warm Edge (zero MaterialGpu struct growth)
    host.state.settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
    host.state.settings.painterly.history_enabled = false;
    let s_pix0 = host.effective_render_settings();
    let (_, _, pix_base) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_pix0,
        0.0,
        1,
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Rpc,
        EngineCommand::PatchEntity {
            id: sphere_id,
            patch: engine_ecs::world::EntityPatch::default().with_set(
                "material",
                &PixelMaterialComp {
                    color: [55, 130, 235],
                    outline_group_id: 7,
                    pixel_dither: MaterialDitherRule::Bayer2x2,
                    pixel_shade_steps: 4,
                    lit_edge_mode: LitEdgeMode::LitSideWarm,
                    lit_edge_color: [255, 224, 120],
                    edge_dither_fade: 0.75,
                    ..PixelMaterialComp::default()
                },
            ),
        },
        None,
    )
    .unwrap();
    let _ = host.run_sync_schedule(&gpu.device, &gpu.queue, None);
    let (_, _, pix_rules) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_pix0,
        0.0,
        1,
    );
    let mat_rules_rmse = rgba8_rgb_rmse(&pix_base, &pix_rules);
    assert!(
        mat_rules_rmse > 0.025,
        "Per-material dither/shade_steps/lit_edge/edge_dither_fade must visibly change Pixel output (rmse={mat_rules_rmse:.4})"
    );

    // 3. Directional & Masked One-Sided Scanline Chromatic Aberration
    host.state.settings.post.chromatic_aberration = 2.0;
    host.state.settings.post.ca_mode = ChromaticAberrationMode::DirectionalScanline;
    host.state.settings.post.ca_dir_xy = [1.0, 0.0];
    host.state.settings.post.ca_mask_outline_group_id = 7;
    host.state.settings.post.ca_one_sided = true;
    let s_ca = host.effective_render_settings();
    let (_, _, pix_ca) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_ca,
        0.016,
        1,
    );
    let ca_rmse = rgba8_rgb_rmse(&pix_rules, &pix_ca);
    assert!(
        ca_rmse > 0.015,
        "Masked directional one-sided scanline CA must visibly displace RGB streaks (rmse={ca_rmse:.4})"
    );

    // 4. Iridescent Multi-Band Clouds (VolumeComp.band_palette)
    host.state.settings.post.chromatic_aberration = 0.0;
    let s_vol = host.effective_render_settings();
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Rpc,
        EngineCommand::PatchEntity {
            id: cloud_id,
            patch: engine_ecs::world::EntityPatch::default().with_set(
                "volume",
                &VolumeComp {
                    source: VolumeSourceKind::Procedural {
                        shape: VolumeProceduralShape::Sphere,
                        fbm_octaves: 3,
                        fbm_scale: 2.5,
                        scroll_vel: [0.0; 3],
                        edge_softness: 0.25,
                    },
                    albedo: [0.88, 0.90, 0.94],
                    density_scale: 3.4,
                    absorption_scale: 0.85,
                    band_palette: vec![
                        [1.0, 0.20, 0.72, 1.2],
                        [0.20, 0.95, 1.0, 1.2],
                        [1.0, 0.88, 0.22, 1.2],
                    ],
                    band_flow_speeds: [0.3, 0.55, 0.8, 1.0],
                    band_softness: 0.25,
                    ..VolumeComp::default()
                },
            ),
        },
        None,
    )
    .unwrap();
    let _ = host.run_sync_schedule(&gpu.device, &gpu.queue, None);
    host.sync_scene_lighting(&s_vol);
    let (_, _, vol_irid) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_vol,
        0.5,
        1,
    );
    let cloud_rmse = rgba8_rgb_rmse(&pix_rules, &vol_irid);
    assert!(
        cloud_rmse > 0.02,
        "Iridescent multi-band clouds must visibly tint & animate cloud bands (rmse={cloud_rmse:.4})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
