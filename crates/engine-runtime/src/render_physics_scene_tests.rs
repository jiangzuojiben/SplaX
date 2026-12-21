use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand, EngineQuery, RenderSettingsPatch};
use engine_render_config::render_settings::{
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
    use engine_render_config::render_settings::{DebugView, StylizationPipelineMode};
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
fn m2_rtt_ui_and_video_sequence_dynamic_textures() {
    use engine_render_config::render_ext::VideoSourceKind;
    use engine_ecs::components::VideoSourceComp;
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
    use engine_ui::{UiAnchor, UiCanvasComp, UiNode, UiNodeKind};
    use engine_vfs::ProjectContext;

    engine_scene::plugins::ensure_builtin_components_registered();
    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping M2 RTT UI / VideoSource GPU test (no GPU adapter available)");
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

    // 2. Pure 3DGS Splat sphere in scene
    world.spawn_blueprint(
        EntityBlueprint {
            name: "FrontSplatSphere".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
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

    // 3. VideoSourceComp deterministic image sequence pumping "video_seq"
    world.spawn_blueprint(
        EntityBlueprint {
            name: "VideoSourceEntity".into(),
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
    host.state.camera.distance = 3.2;

    // Frame 0: both DynamicTexturePool slots populated + pure 3DGS frame renders cleanly
    host.sync_dynamic_surfaces_and_videos(&gpu.device, &gpu.queue, 0.0, false);
    let cam = host.effective_camera();
    let settings = host.effective_render_settings();
    host.sync_scene_lighting(&settings);
    let _ = host.renderer.render_frame_to_rgba8(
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
        "VideoSourceComp must allocate and populate 'video_seq' in DynamicTexturePool"
    );
    let frame0 = host
        .video_cache
        .last_uploaded_frame
        .values()
        .copied()
        .next()
        .expect("VideoSourceComp must record uploaded frame 0");
    assert_eq!(frame0, 0);

    // Advance 0.15s (@ 10 fps -> frame 1) -> VideoSourceComp uploads frame 1 into 'video_seq'!
    host.sync_dynamic_surfaces_and_videos(&gpu.device, &gpu.queue, 0.15, true);
    let frame1 = host
        .video_cache
        .last_uploaded_frame
        .values()
        .copied()
        .next()
        .expect("VideoSourceComp must record uploaded frame 1");
    assert_eq!(
        frame1, 1,
        "Advancing VideoSourceComp to frame 1 must upload frame 1 (got frame1={frame1})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn m3_custom_rgraph_glyphoras_and_scanline_ca_and_dynamic_splat_patch() {
    use engine_render_config::render_ext::{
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
    use engine_render_config::render_settings::{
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
    host.state.settings.sun_intensity = 1.4;
    host.state.settings.relight_strength = 1.0;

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

#[test]
fn v03_m2_dynamic_splat_frame0_no_race_anisotropic_quat_and_active_count() {
    use engine_render_config::render_settings::FootprintShape;
    use engine_ecs::components::{DynamicSplatComp, ScriptComp};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::PixelMaterialComp;
    use engine_vfs::ProjectContext;

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping GPU test (no adapter)");
        return;
    };
    engine_scene::plugins::ensure_builtin_components_registered();

    let tmp_dir = std::env::temp_dir().join(format!("splax_v03_m2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();
    let manifest = engine_vfs::ProjectManifest {
        name: "V03M2Test".to_string(),
        startup_scene: "res://scenes/main.ron".to_string(),
        ..Default::default()
    };
    manifest.save_ron(&tmp_dir.join("splax.project.ron")).unwrap();

    // Frame-0 test: write splats in on_ready WITH anisotropic scale + 45deg quat rotation, NO retryAt hack!
    // Later toggle via `set_active_count(ctx.owner, 0)` after 0.5s.
    let lua_src = r#"
local M = {}
M._cleared = false
function M.on_ready(ctx, self)
    -- 45 deg rotation around Z axis: q = (0, 0, sin(pi/8), cos(pi/8))
    local s = math.sin(math.pi / 8)
    local c = math.cos(math.pi / 8)
    ctx.splat.update_range(ctx.owner, 0, {
        { pos = { -0.55,  0.35, 0.0 }, scale = { 0.95, 0.35, 0.35 }, rot = { 0, 0, s, c }, color = { 255, 60, 40 }, opacity = 1.0, footprint = 2, outline_group_id = 7, ramp_id = 3 },
        { pos = {  0.55,  0.35, 0.0 }, scale = { 0.95, 0.35, 0.35 }, rot = { 0, 0, s, c }, color = { 40, 120, 255 }, opacity = 1.0, footprint = 3, outline_group_id = 8, ramp_id = 4 },
        { pos = { -0.55, -0.35, 0.0 }, scale = { 0.95, 0.35, 0.35 }, rot = { 0, 0, s, c }, color = { 60, 255, 110 }, opacity = 1.0, footprint = 1, outline_group_id = 7, ramp_id = 2 },
        { pos = {  0.55, -0.35, 0.0 }, scale = { 0.95, 0.35, 0.35 }, rot = { 0, 0, s, c }, color = { 255, 220, 40 }, opacity = 1.0, footprint = 1, outline_group_id = 8, ramp_id = 1 },
    })
end
function M.on_frame(ctx, self, dt)
    if ctx.sim_time > 0.25 and not M._cleared then
        M._cleared = true
        ctx.splat.set_active_count(ctx.owner, 0)
    end
end
return M
"#;
    std::fs::write(tmp_dir.join("scripts/dyn_f0.luau"), lua_src).unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    let dyn_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "DynQuad".into(),
            ..Default::default()
        }
        .with_comp(
            "dynamic_splat",
            &DynamicSplatComp {
                capacity: 16,
                initial_uri: None,
                enabled: true,
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                ramp_id: 1,
                footprint: FootprintShape::HardDisc,
                outline_group_id: 5,
                ..PixelMaterialComp::default()
            },
        )
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "dyn_f0".to_string(),
                enabled: true,
                params: Default::default(),
            },
        ),
    );

    let scene_path = tmp_dir.join("scenes/main.ron");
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
    host.state.camera.distance = 2.2;
    host.state.settings.pixel_scale = 1;
    host.state.settings.outline_enabled = false;
    host.state.settings.ambient_strength = 1.0;
    host.renderer.ensure_virtual_size(&gpu.device, 160, 120, 1);

    let cam = host.effective_camera();
    let settings = host.effective_render_settings();
    host.sync_scene_lighting(&settings);
    let (_, _, edit_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &settings,
        0.0,
        1,
    );

    // 1. Frame-0 interactive Play (NO pause/step_sim workaround): on_ready MUST survive flush_pending_gpu_state!
    host.enter_play();
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 160, 120);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let cam_p = host.effective_camera();
    let set_p = host.effective_render_settings();
    host.sync_scene_lighting(&set_p);
    let (_, _, f0_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam_p,
        &set_p,
        0.016,
        1,
    );
    let f0_rmse = rgba8_rgb_rmse(&edit_px, &f0_px);
    assert!(
        f0_rmse > 0.025,
        "Frame-0 on_ready dynamic splats must render immediately without retryAt hack (rmse={f0_rmse:.4})"
    );

    // 2. Verify anisotropic quaternion rotation wrote non-zero off-diagonal covariance `c01` + packed footprint/ramp/kind_id!
    let sp0 = host.pool_splats_cpu[0];
    assert!(
        sp0.cov0_color[1].abs() > 0.05,
        "45-deg rotated anisotropic splat must produce non-zero off-diagonal c01 (got {})",
        sp0.cov0_color[1]
    );
    assert!(sp0.pos_density[3] > 0.9);
    let (kind0, fp0, _) = engine_splat::types::unpack_kind_footprint(sp0.cov1_kind[3]);
    assert_eq!(kind0, 7);
    assert_eq!(fp0, FootprintShape::Square); // index 2
    let (_, ramp0) = engine_splat::types::unpack_rgb_ramp(sp0.cov0_color[3]);
    assert_eq!(ramp0, 3);

    // 3. Advance sim_time past 0.25s -> Lua calls `ctx.splat.set_active_count(ctx.owner, 0)` -> splats vanish!
    host.pause_play();
    host.step_sim(20, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host.pause_play(); // toggle pause off to resume Play
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 160, 120);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    assert_eq!(
        host.pool_splats_cpu[0].pos_density[3], 0.0,
        "set_active_count(0) must zero out previously written dynamic splat density"
    );
    let _ = dyn_id;
    let (_, _, cleared_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam_p,
        &set_p,
        0.35,
        1,
    );
    let cleared_rmse = rgba8_rgb_rmse(&edit_px, &cleared_px);
    assert!(
        cleared_rmse < 0.01,
        "After set_active_count(0), dynamic entity must match empty backdrop (rmse={cleared_rmse:.4})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn dynamic_splat_survives_particle_burst_rebuild_and_stop_rolls_back() {
    use engine_core::render_settings::FootprintShape;
    use engine_ecs::components::{DynamicSplatComp, ScriptComp};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::PixelMaterialComp;
    use engine_vfs::ProjectContext;

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping dynamic_splat particle rebuild GPU test (no GPU adapter)");
        return;
    };
    engine_scene::plugins::ensure_builtin_components_registered();

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_dyn_splat_rebuild_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();
    std::fs::write(
        tmp_dir.join("splax.project.ron"),
        "(schema_version: 1, name: \"DynRebuildTest\", startup_scene: \"res://scenes/main.ron\")",
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("scripts/dyn_rebuild.luau"),
        r#"
local M = {}
function M.on_physics_tick(ctx, self, dt)
    self.tick = (self.tick or 0) + 1
    if self.tick == 1 then
        -- Paint 4 bright magenta splats AND spawn a short-lived particle burst on the SAME frame!
        local pts = {}
        for i = 1, 4 do
            pts[i] = {
                pos = { (i - 2.5) * 0.28, 0.0, 0.0 },
                scale = { 0.24, 0.24, 0.24 },
                normal = { 0.0, 0.0, 1.0 },
                color = { 255, 40, 210 },
                opacity = 1.0,
            }
        end
        ctx.splat.update_range(ctx.owner, 0, pts)
        ctx.world.spawn_particle_burst("PaintSparkle", { 8.0, 8.0, 8.0 }, { 255, 220, 80 }, 8, 0.2, 0.05)
    end
end
return M
"#,
    )
    .unwrap();

    let mut world = GameWorld::new(SceneMeta {
        name: "DynRebuild".into(),
        ..Default::default()
    });
    world.spawn_blueprint(
        EntityBlueprint {
            name: "PaintCanvas".into(),
            ..Default::default()
        }
        .with_comp(
            "dynamic_splat",
            &DynamicSplatComp {
                capacity: 32,
                initial_uri: None,
                enabled: true,
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                ramp_id: 0,
                footprint: FootprintShape::HardDisc,
                ..PixelMaterialComp::default()
            },
        )
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "dyn_rebuild".into(),
                enabled: true,
                params: Default::default(),
            },
        ),
    );

    let scene_path = tmp_dir.join("scenes/main.ron");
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
    host.state.camera.distance = 2.4;
    host.state.settings.pixel_scale = 1;
    host.state.settings.outline_enabled = false;
    host.state.settings.ambient_strength = 1.0;
    host.renderer.ensure_virtual_size(&gpu.device, 160, 120, 1);

    let cam_e = host.effective_camera();
    let set_e = host.effective_render_settings();
    host.sync_scene_lighting(&set_e);
    let (_, _, edit_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam_e,
        &set_e,
        0.0,
        1,
    );

    // Tick 1: paint splats + spawn particle burst on the same frame
    host.enter_play();
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 160, 120);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let cam_p = host.effective_camera();
    let set_p = host.effective_render_settings();
    host.sync_scene_lighting(&set_p);
    let (_, _, same_frame_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam_p,
        &set_p,
        0.016,
        1,
    );
    let same_frame_rmse = rgba8_rgb_rmse(&edit_px, &same_frame_px);
    assert!(
        same_frame_rmse > 0.02,
        "Same-frame dynamic splats + spawn_particle_burst must render immediately (rmse={same_frame_rmse:.4})"
    );

    // Advance 10 frames past the 0.05s particle TTL so the particle expires and triggers another non-MPM rebuild!
    for _ in 0..10 {
        host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 160, 120);
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    }
    host.sync_scene_lighting(&set_p);
    let (_, _, after_expire_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam_p,
        &set_p,
        0.20,
        1,
    );
    let after_expire_rmse = rgba8_rgb_rmse(&edit_px, &after_expire_px);
    assert!(
        after_expire_rmse > 0.02,
        "DynamicSplatComp strokes MUST survive particle expiry pool rebuild without vanishing (rmse={after_expire_rmse:.4})"
    );

    // Stop Play -> Edit state must roll back cleanly to the empty canvas!
    host.stop_play();
    let _ = host.run_sync_schedule(&gpu.device, &gpu.queue, None);
    let cam_stop = host.effective_camera();
    let set_stop = host.effective_render_settings();
    host.sync_scene_lighting(&set_stop);
    let (_, _, stop_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam_stop,
        &set_stop,
        0.0,
        1,
    );
    let stop_rmse = rgba8_rgb_rmse(&edit_px, &stop_px);
    assert!(
        stop_rmse < 0.01,
        "stop_play() must roll back restored DynamicSplatComp strokes cleanly (rmse={stop_rmse:.4})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn v03_m3_prefab_ref_expansion_and_zero_rebake_lighting_preset_shot_switch() {
    use engine_render_config::render_settings::LightingAtmospherePreset;
    use engine_ecs::components::{PrefabRefComp, ScriptComp};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::{PrefabBundle, SceneDoc, TRANSIENT_PREFAB_CHILD_TAG};
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
    use engine_vfs::ProjectContext;

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping M3 GPU test (no GPU adapter)");
        return;
    };
    engine_scene::plugins::ensure_builtin_components_registered();

    let tmp_dir = std::env::temp_dir().join(format!("splax_v03_m3_prefab_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("prefabs")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("presets")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();
    engine_vfs::ProjectManifest {
        name: "V03M3Prefab".to_string(),
        startup_scene: "res://scenes/main.ron".to_string(),
        ..Default::default()
    }
    .save_ron(&tmp_dir.join("splax.project.ron"))
    .unwrap();

    // 1. Multi-entity .prefab.ron with relative offset children
    let child_bp = EntityBlueprint {
        name: "BeaconCore".to_string(),
        ..Default::default()
    }
    .with_comp(
        "sdf",
        &ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.75 },
            op: CsgOp::Union,
            res_override: Some(0.11),
            ..ProceduralSdfComp::default()
        },
    )
    .with_comp(
        "material",
        &PixelMaterialComp {
            color: [230, 230, 230],
            ..PixelMaterialComp::default()
        },
    );
    let bundle = PrefabBundle {
        entities: vec![child_bp],
    };
    std::fs::write(
        tmp_dir.join("prefabs/beacon.prefab.ron"),
        ron::ser::to_string_pretty(&bundle, Default::default()).unwrap(),
    )
    .unwrap();

    // 2. Write two LightingAtmospherePreset files (Day vs Night)
    let night_preset = LightingAtmospherePreset {
        ambient_strength: Some(0.12),
        background_srgb: Some([0.02, 0.03, 0.14]),
        sun_color_srgb: Some([0.25, 0.45, 1.0]),
        ..Default::default()
    };
    std::fs::write(
        tmp_dir.join("presets/night.ron"),
        ron::ser::to_string_pretty(&night_preset, Default::default()).unwrap(),
    )
    .unwrap();

    // 3. Director script switching shot group & lighting preset in O(1) at sim_time > 0.1s
    std::fs::write(
        tmp_dir.join("scripts/shot_switch.luau"),
        r#"
local M = {}
M._switched = false
function M.on_frame(ctx, self, dt)
    if ctx.sim_time > 0.1 and not M._switched then
        M._switched = true
        ctx.render.apply_lighting_preset("res://presets/night.ron")
        ctx.world.set_group_active("shot_day", false)
        ctx.world.set_group_active("shot_night", true)
    end
end
return M
"#,
    )
    .unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    // Day shot prefab instance (starts active, red override)
    world.spawn_blueprint(
        EntityBlueprint {
            name: "DayBeacon".to_string(),
            tags: vec!["shot_day".to_string()],
            transform: engine_ecs::components::Transform {
                pos: [-0.6, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "prefab_ref",
            &PrefabRefComp {
                source_uri: "res://prefabs/beacon.prefab.ron".to_string(),
                overrides: [(
                    "material".to_string(),
                    serde_json::json!({ "color": [255, 50, 40] }),
                )]
                .into_iter()
                .collect(),
            },
        ),
    );
    // Night shot prefab instance (starts inactive, cyan override)
    world.spawn_blueprint(
        EntityBlueprint {
            name: "NightBeacon".to_string(),
            tags: vec!["shot_night".to_string()],
            active: false,
            transform: engine_ecs::components::Transform {
                pos: [0.6, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "prefab_ref",
            &PrefabRefComp {
                source_uri: "res://prefabs/beacon.prefab.ron".to_string(),
                overrides: [(
                    "material".to_string(),
                    serde_json::json!({ "color": [40, 220, 255] }),
                )]
                .into_iter()
                .collect(),
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "Director".to_string(),
            ..Default::default()
        }
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "shot_switch".to_string(),
                enabled: true,
                params: Default::default(),
            },
        ),
    );

    let scene_path = tmp_dir.join("scenes/main.ron");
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
    // Prefabs must already be expanded into live world & GPU splat pool!
    assert!(host.state.world.entity_count() >= 5);
    assert!(host.pool.splat_count > 10);
    // Saving expanded scene must strip transient prefab children!
    let saved_doc = SceneDoc::from_world(&host.state.world);
    assert_eq!(saved_doc.entities.len(), 3);
    assert!(
        !saved_doc
            .entities
            .iter()
            .any(|bp| bp.tags.iter().any(|t| t == TRANSIENT_PREFAB_CHILD_TAG))
    );

    host.state.camera.target = glam::Vec3::ZERO;
    host.state.camera.yaw = 0.0;
    host.state.camera.pitch = 0.0;
    host.state.camera.distance = 3.2;
    host.state.settings.pixel_scale = 1;
    host.state.settings.outline_enabled = false;
    host.state.settings.ambient_strength = 0.85;
    host.renderer.ensure_virtual_size(&gpu.device, 160, 120, 1);

    let cam = host.effective_camera();
    let s_day = host.effective_render_settings();
    host.sync_scene_lighting(&s_day);
    let (_, _, day_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_day,
        0.0,
        1,
    );

    // Enter Play, advance past 0.1s -> script switches preset & active groups with ZERO splat re-uploads!
    host.enter_play();
    let uploads_before = host.pool.splat_upload_count();
    host.pause_play();
    host.step_sim(10, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host.pause_play();
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 160, 120);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    assert_eq!(
        host.pool.splat_upload_count(),
        uploads_before,
        "apply_lighting_preset + set_group_active must execute with ZERO splat re-uploads"
    );
    let s_night = host.effective_render_settings();
    assert!((s_night.ambient_strength - 0.12).abs() < 1e-4);
    host.sync_scene_lighting(&s_night);
    let (_, _, night_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_night,
        0.2,
        1,
    );
    let shot_rmse = rgba8_rgb_rmse(&day_px, &night_px);
    assert!(
        shot_rmse > 0.04,
        "Lighting preset + set_group_active shot switch must visibly transform frame (rmse={shot_rmse:.4})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn v03_m4_native_glyph_ascii_3dgs_stylization_and_custom_atlas() {
    use engine_render_config::render_settings::{GlyphCharsetMode, GlyphColorMode, StylizationPipelineMode};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping M4 GlyphAscii GPU test (no GPU adapter)");
        return;
    };
    engine_scene::plugins::ensure_builtin_components_registered();

    let mut world = GameWorld::new(SceneMeta::default());
    world.spawn_blueprint(
        EntityBlueprint {
            name: "HeroSphere".into(),
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.9 },
                op: CsgOp::Union,
                res_override: Some(0.09),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [110, 235, 160],
                ..PixelMaterialComp::default()
            },
        ),
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        192,
        144,
        None,
    );
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadSceneDoc {
            doc: SceneDoc::from_world(&world),
            reframe: true,
        },
        None,
    )
    .unwrap();
    host.state.camera.target = glam::Vec3::ZERO;
    host.state.camera.distance = 2.6;
    host.state.settings.pixel_scale = 1;
    host.renderer.ensure_virtual_size(&gpu.device, 192, 144, 1);

    let cam = host.effective_camera();
    let mut s = host.effective_render_settings();
    s.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
    host.sync_scene_lighting(&s);
    let (_, _, px_pixel) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s,
        0.0,
        1,
    );

    // 1. Native 3DGS GlyphAscii (AsciiDensity)
    s.pipeline_mode = StylizationPipelineMode::GlyphAscii;
    s.glyph_ascii.cell_size_px = 8;
    s.glyph_ascii.charset_mode = GlyphCharsetMode::AsciiDensity;
    s.glyph_ascii.color_mode = GlyphColorMode::QuantizedSplatColor;
    let (_, _, px_ascii) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s,
        0.05,
        1,
    );
    let rmse_ascii = rgba8_rgb_rmse(&px_pixel, &px_ascii);
    assert!(
        rmse_ascii > 0.03,
        "Native GlyphAscii must visibly stylize 3DGS scene_hdr (rmse={rmse_ascii:.4})"
    );

    // 2. Compact 3x3 glyph fallback at cell_size_px = 4 keeps 3DGS scene chromaticity vs TerminalDuotone
    s.glyph_ascii.cell_size_px = 4;
    let (_, _, px_ascii_4px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s,
        0.07,
        1,
    );
    let rmse_4px_vs_pixel = rgba8_rgb_rmse(&px_pixel, &px_ascii_4px);
    assert!(
        rmse_4px_vs_pixel > 0.02,
        "4px GlyphAscii compact 3x3 fallback must visibly stylize scene_hdr (rmse={rmse_4px_vs_pixel:.4})"
    );
    s.glyph_ascii.cell_size_px = 8;

    // 3. BotanicalGlyph + TerminalDuotone
    s.glyph_ascii.charset_mode = GlyphCharsetMode::BotanicalGlyph;
    s.glyph_ascii.color_mode = GlyphColorMode::TerminalDuotone;
    let (_, _, px_botanical) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s,
        0.10,
        1,
    );
    let rmse_bot = rgba8_rgb_rmse(&px_ascii, &px_botanical);
    assert!(
        rmse_bot > 0.02,
        "BotanicalGlyph + TerminalDuotone must visibly differ from AsciiDensity (rmse={rmse_bot:.4})"
    );
    let rmse_4px_vs_duotone = rgba8_rgb_rmse(&px_ascii_4px, &px_botanical);
    assert!(
        rmse_4px_vs_duotone > 0.02,
        "4px QuantizedSplatColor must retain scene color delta vs TerminalDuotone (rmse={rmse_4px_vs_duotone:.4})"
    );

    // 3. CustomAtlas uploaded into DynamicTexturePool
    let mut atlas_rgba = vec![0u8; 64 * 32 * 4];
    for y in 0..32usize {
        for x in 0..64usize {
            let idx = (y * 64 + x) * 4;
            let bar = if ((x + y) % 4) < 2 { 255 } else { 20 };
            atlas_rgba[idx] = bar;
            atlas_rgba[idx + 1] = bar;
            atlas_rgba[idx + 2] = bar;
            atlas_rgba[idx + 3] = 255;
        }
    }
    host.renderer
        .dynamic_textures_mut()
        .upload_rgba8(&gpu.device, &gpu.queue, "custom_glyphs", 64, 32, false, &atlas_rgba)
        .unwrap();
    s.glyph_ascii.charset_mode = GlyphCharsetMode::CustomAtlas;
    s.glyph_ascii.custom_atlas_slot = "custom_glyphs".to_string();
    s.glyph_ascii.atlas_cols = 8;
    s.glyph_ascii.atlas_rows = 4;
    let (_, _, px_custom) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s,
        0.15,
        1,
    );
    let rmse_custom = rgba8_rgb_rmse(&px_botanical, &px_custom);
    assert!(
        rmse_custom > 0.02,
        "CustomAtlas charset must visibly sample DynamicTexturePool atlas (rmse={rmse_custom:.4})"
    );
}

#[test]
fn v04_m1_volfog_start_distance_dir_cookie_and_pcss_soft_shadows() {
    use engine_core::camera::ProjectionMode;
    use engine_render_config::render_settings::{
        ShadowFilterMode, StylizationPipelineMode, TonemapperKind,
    };
    use engine_ecs::components::Transform;
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{PixelMaterialComp, ProceduralSdfComp};

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping v04_m1 GPU test (no GPU adapter)");
        return;
    };
    engine_scene::plugins::ensure_builtin_components_registered();

    let mut world = GameWorld::new(SceneMeta::default());
    world.spawn_blueprint(
        EntityBlueprint {
            name: "Pillar".into(),
            ..Default::default()
        }
        .with_comp(
            "transform",
            &Transform {
                pos: [0.0, 1.0, 0.0],
                ..Transform::default()
            },
        )
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 0.45,
                    half_height: 1.0,
                },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [220, 220, 220],
                ..PixelMaterialComp::default()
            },
        ),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "Ground".into(),
            ..Default::default()
        }
        .with_comp(
            "transform",
            &Transform {
                pos: [0.0, -0.15, 0.0],
                ..Transform::default()
            },
        )
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [4.0, 0.15, 4.0],
                },
                op: CsgOp::Union,
                res_override: Some(0.14),
                ..ProceduralSdfComp::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [210, 210, 210],
                ..PixelMaterialComp::default()
            },
        ),
    );

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        192,
        144,
        None,
    );
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadSceneDoc {
            doc: SceneDoc::from_world(&world),
            reframe: true,
        },
        None,
    )
    .unwrap();

    host.state.camera.projection = ProjectionMode::Perspective;
    host.state.camera.target = glam::Vec3::new(0.0, 0.6, 0.0);
    host.state.camera.distance = 6.0;
    host.state.camera.yaw = 0.65;
    host.state.camera.pitch = 0.35;
    host.state.settings.pixel_scale = 1;
    host.state.settings.pipeline_mode = StylizationPipelineMode::PainterlyImpasto;
    host.state.settings.color.tonemapper = TonemapperKind::AgX;
    host.state.settings.sun_azimuth_deg = 42.0;
    host.state.settings.sun_elevation_deg = 38.0;
    host.state.settings.sun_intensity = 1.6;
    host.state.settings.relight_strength = 1.0;
    host.renderer.ensure_virtual_size(&gpu.device, 192, 144, 1);

    let cam = host.effective_camera();

    // 1. VolumetricFog.start_distance verification:
    let mut s_no_fog = host.effective_render_settings();
    s_no_fog.volumetric_fog.enabled = false;
    host.sync_scene_lighting(&s_no_fog);
    let (_, _, px_no_fog) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_no_fog,
        0.0,
        1,
    );

    let mut s_fog_near = s_no_fog.clone();
    s_fog_near.volumetric_fog.enabled = true;
    s_fog_near.volumetric_fog.density = 0.22;
    s_fog_near.volumetric_fog.height_falloff = 0.05;
    s_fog_near.volumetric_fog.scattering_color = [1.0, 0.72, 0.38];
    s_fog_near.volumetric_fog.anisotropy = 0.65;
    s_fog_near.volumetric_fog.max_distance = 36.0;
    s_fog_near.volumetric_fog.start_distance = 0.0;
    host.sync_scene_lighting(&s_fog_near);
    let (_, _, px_fog_near) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_fog_near,
        0.0,
        1,
    );
    let rmse_fog_full = rgba8_rgb_rmse(&px_no_fog, &px_fog_near);
    assert!(
        rmse_fog_full > 0.02,
        "Volumetric fog at start_distance=0 must visibly add scattering (rmse={rmse_fog_full:.4})"
    );

    // Push start_distance past the entire foreground & mid-ground -> background still has fog,
    // while start_distance=7.0 keeps the pillar/front ground clear and differs noticeably from 0.0.
    let mut s_fog_delayed = s_fog_near.clone();
    s_fog_delayed.volumetric_fog.start_distance = 7.0;
    s_fog_delayed.volumetric_fog.start_fade_distance = 2.0;
    host.sync_scene_lighting(&s_fog_delayed);
    let (_, _, px_fog_delayed) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_fog_delayed,
        0.0,
        1,
    );
    let rmse_start_diff = rgba8_rgb_rmse(&px_fog_near, &px_fog_delayed);
    assert!(
        rmse_start_diff > 0.015,
        "VolumetricFog.start_distance=7 must clear foreground fog relative to start_distance=0 (rmse={rmse_start_diff:.4})"
    );
    let rmse_bg_still_foggy = rgba8_rgb_rmse(&px_no_fog, &px_fog_delayed);
    assert!(
        rmse_bg_still_foggy > 0.008,
        "VolumetricFog.start_distance=7 must still render fog beyond 7m (rmse={rmse_bg_still_foggy:.4})"
    );

    // 2. Directional Light Cookie (modulates BOTH surface lighting AND volumetric fog):
    let mut cookie_rgba = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let i = (y * 64 + x) * 4;
            let stripe = ((x / 16) ^ (y / 16)) & 1 == 0;
            if stripe {
                cookie_rgba[i] = 255;
                cookie_rgba[i + 1] = 240;
                cookie_rgba[i + 2] = 200;
            } else {
                cookie_rgba[i] = 15;
                cookie_rgba[i + 1] = 25;
                cookie_rgba[i + 2] = 45;
            }
            cookie_rgba[i + 3] = 255;
        }
    }
    host.renderer
        .dynamic_textures_mut()
        .upload_rgba8(&gpu.device, &gpu.queue, "cookie_checker", 64, 64, false, &cookie_rgba)
        .unwrap();

    // Switch to Pixel-mode HDR-to-pixel with no fog first to isolate surface cookie modulation
    let mut s_surf_plain = host.effective_render_settings();
    s_surf_plain.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
    s_surf_plain.pixel_scale = 1;
    s_surf_plain.use_color_ramps = false;
    s_surf_plain.dither_strength = 0.0;
    s_surf_plain.outline_enabled = false;
    s_surf_plain.volumetric_fog.enabled = false;
    s_surf_plain.lighting.shadow_filter = ShadowFilterMode::SmoothPcf;
    host.sync_scene_lighting(&s_surf_plain);
    let (_, _, px_surf_plain) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_surf_plain,
        0.0,
        1,
    );

    let mut s_surf_cookie = s_surf_plain.clone();
    s_surf_cookie.lighting.dir_cookie_uri = "dyn://cookie_checker".to_string();
    s_surf_cookie.lighting.dir_cookie_scale = [0.65, 0.65];
    s_surf_cookie.lighting.dir_cookie_strength = 1.0;
    host.sync_scene_lighting(&s_surf_cookie);
    let (_, _, px_surf_cookie) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_surf_cookie,
        0.0,
        1,
    );
    let rmse_cookie_surf = rgba8_rgb_rmse(&px_surf_plain, &px_surf_cookie);
    assert!(
        rmse_cookie_surf > 0.03,
        "Directional Light Cookie must visibly modulate surface lighting (rmse={rmse_cookie_surf:.4})"
    );

    // Also confirm Light Cookie modulates volumetric fog scattering!
    let mut s_fog_plain = s_surf_plain.clone();
    s_fog_plain.volumetric_fog.enabled = true;
    s_fog_plain.volumetric_fog.density = 0.20;
    s_fog_plain.volumetric_fog.anisotropy = 0.65;
    s_fog_plain.volumetric_fog.ambient_intensity = 0.05;
    host.sync_scene_lighting(&s_fog_plain);
    let (_, _, px_fog_plain) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_fog_plain,
        0.0,
        1,
    );
    let mut s_fog_cookie = s_fog_plain.clone();
    s_fog_cookie.lighting.dir_cookie_uri = "dyn://cookie_checker".to_string();
    s_fog_cookie.lighting.dir_cookie_scale = [0.65, 0.65];
    s_fog_cookie.lighting.dir_cookie_strength = 1.0;
    host.sync_scene_lighting(&s_fog_cookie);
    let (_, _, px_fog_cookie) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_fog_cookie,
        0.0,
        1,
    );
    let rmse_cookie_fog_total = rgba8_rgb_rmse(&px_fog_plain, &px_fog_cookie);
    assert!(
        rmse_cookie_fog_total > 0.025,
        "Directional Light Cookie must modulate surface + volumetric fog (rmse={rmse_cookie_fog_total:.4})"
    );

    // 3. PCSS Contact-Hardening Soft Shadows verification:
    let mut s_crisp = s_surf_plain.clone();
    s_crisp.lighting.shadow_filter = ShadowFilterMode::CrispPixelSnapped;
    s_crisp.lighting.shadow_resolution = 512;
    host.sync_scene_lighting(&s_crisp);
    let (_, _, px_crisp) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_crisp,
        0.0,
        1,
    );

    let mut s_pcss = s_crisp.clone();
    s_pcss.lighting.shadow_filter = ShadowFilterMode::Pcss;
    s_pcss.lighting.pcss_light_size = 0.08;
    s_pcss.lighting.pcss_min_penumbra_texels = 1.0;
    s_pcss.lighting.pcss_max_penumbra_texels = 14.0;
    host.sync_scene_lighting(&s_pcss);
    let (_, _, px_pcss) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_pcss,
        0.0,
        1,
    );
    let rmse_pcss = rgba8_rgb_rmse(&px_crisp, &px_pcss);
    assert!(
        rmse_pcss > 0.005,
        "PCSS shadow filter must differ visibly from CrispPixelSnapped (rmse={rmse_pcss:.4})"
    );
    assert!(px_pcss.chunks_exact(4).any(|p| p[0] > 20 || p[1] > 20 || p[2] > 20));
}

#[test]
fn v04_m2_per_splat_material_palette_and_sh1_3_view_dependent_eval() {
    use engine_assets::codecs::CoordSystem;
    use engine_assets::codecs::spz_codec::encode_spz_with_sh;
    use engine_core::camera::ProjectionMode;
    use engine_render_config::render_settings::StylizationPipelineMode;
    use engine_ecs::components::{DynamicSplatComp, SplatAssetRefComp};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::types::{FootprintShape, SplatShData};
    use engine_splat::{MaterialPaletteComp, PixelMaterialComp};

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping v04_m2 GPU test (no GPU adapter)");
        return;
    };
    engine_scene::plugins::ensure_builtin_components_registered();

    // 1. Per-Splat MaterialPaletteComp + Luau DynamicSplatPoint.mat_slot test
    let tmp_dir = std::env::temp_dir().join("splax_v04_m2_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let script_dir = tmp_dir.join("scripts");
    let assets_dir = tmp_dir.join("assets");
    std::fs::create_dir_all(&script_dir).unwrap();
    std::fs::create_dir_all(&assets_dir).unwrap();

    let lua_path = script_dir.join("mat_palette_test.luau");
    std::fs::write(
        &lua_path,
        r#"
local M = {}
function M.on_ready(ctx, self)
    ctx.splat.update_range(ctx.owner, 0, {
        { pos = { -0.7, 0.0, 0.0 }, scale = { 0.42, 0.42, 0.42 }, color = { 200, 200, 200 }, opacity = 1.0, mat_slot = 0 },
        { pos = {  0.7, 0.0, 0.0 }, scale = { 0.42, 0.42, 0.42 }, color = { 200, 200, 200 }, opacity = 1.0, mat_slot = 1 },
    })
    ctx.splat.set_active_count(ctx.owner, 2)
end
return M
"#,
    )
    .unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    world.spawn_blueprint(
        EntityBlueprint {
            name: "DynPalette".into(),
            ..Default::default()
        }
        .with_comp(
            "dynamic_splat",
            &DynamicSplatComp {
                capacity: 8,
                enabled: true,
                initial_uri: None,
            },
        )
        .with_comp(
            "material_palette",
            &MaterialPaletteComp {
                entries: vec![
                    PixelMaterialComp {
                        color: [240, 35, 35],
                        tint_override: true,
                        roughness: 0.85,
                        ..PixelMaterialComp::default()
                    },
                    PixelMaterialComp {
                        color: [35, 95, 245],
                        tint_override: true,
                        emissive_color: [0.15, 0.45, 2.2],
                        emissive_intensity: 2.0,
                        roughness: 0.25,
                        ..PixelMaterialComp::default()
                    },
                ],
            },
        )
        .with_comp(
            "script",
            &engine_ecs::components::ScriptComp {
                script_path: "mat_palette_test".to_string(),
                enabled: true,
                params: Default::default(),
            },
        ),
    );

    let scene_path = tmp_dir.join("scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = engine_vfs::ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        160,
        120,
        project,
        Some(&scene_path),
    );
    host.state.camera.projection = ProjectionMode::Perspective;
    host.state.camera.target = glam::Vec3::ZERO;
    host.state.camera.distance = 3.0;
    host.state.camera.yaw = 0.0;
    host.state.camera.pitch = 0.0;
    host.state.settings.pixel_scale = 1;
    host.state.settings.pipeline_mode = StylizationPipelineMode::PainterlyImpasto;
    host.renderer.ensure_virtual_size(&gpu.device, 160, 120, 1);

    host.enter_play();
    host.pause_play();
    host.step_sim(1, Some(1.0 / 60.0));
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 160, 120);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let _ = host.run_sync_schedule(&gpu.device, &gpu.queue, None);
    let cam = host.effective_camera();
    let s_mat = host.effective_render_settings();
    host.sync_scene_lighting(&s_mat);
    let (_, _, px_mat) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &s_mat,
        0.02,
        1,
    );
    let red_dom = px_mat
        .chunks_exact(4)
        .filter(|p| p[0] > p[2].saturating_add(45) && p[0] > 110)
        .count();
    let blue_dom = px_mat
        .chunks_exact(4)
        .filter(|p| p[2] > p[0].saturating_add(45) && p[2] > 110)
        .count();
    assert!(
        red_dom > 20 && blue_dom > 20,
        "MaterialPaletteComp + mat_slot must render distinct red ({red_dom}) and blue ({blue_dom}) splats inside one DynamicSplatComp"
    );

    // 2. Sideband SH1-3 View-Dependent Evaluation test
    let spz_splats = vec![engine_assets::codecs::splat_from_gaussian(
        glam::Vec3::ZERO,
        glam::Vec3::splat(0.55),
        glam::Quat::IDENTITY,
        [140, 140, 140],
        0.99,
        FootprintShape::SoftGaussian,
        1,
    )];
    // SH degree 3 (15 coeffs * 3 = 45 bytes); strongly drive SH1 Z basis (coeff index 1):
    // coeff[1] = (+0.95 red, -0.4 green, -0.95 blue) -> along +Z becomes warm red, along -Z cool blue!
    let bps = SplatShData::bytes_per_splat(3);
    let mut coeffs_u8 = vec![128u8; bps];
    coeffs_u8[1 * 3] = SplatShData::quantize_coeff(0.95, 1.0);
    coeffs_u8[1 * 3 + 1] = SplatShData::quantize_coeff(-0.35, 1.0);
    coeffs_u8[1 * 3 + 2] = SplatShData::quantize_coeff(-0.95, 1.0);
    let sh = SplatShData {
        degree: 3,
        scale: 1.0,
        coeffs_u8,
    };
    let spz_bytes = encode_spz_with_sh(
        &spz_splats,
        Some(&sh),
        3,
        12,
        CoordSystem::OpenCvYDown,
        false,
    )
    .unwrap();
    let spz_path = assets_dir.join("sh3_sphere.spz");
    std::fs::write(&spz_path, &spz_bytes).unwrap();

    let mut sh_world = GameWorld::new(SceneMeta::default());
    sh_world.spawn_blueprint(
        EntityBlueprint {
            name: "Sh3Sphere".into(),
            ..Default::default()
        }
        .with_comp(
            "splat_asset",
            &SplatAssetRefComp {
                source_uri: Some("res://assets/sh3_sphere.spz".to_string()),
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                shading_model: engine_splat::ShadingModel::Unlit,
                tint_override: false,
                ..PixelMaterialComp::default()
            },
        ),
    );

    let sh_scene_path = tmp_dir.join("sh_scene.ron");
    SceneDoc::from_world(&sh_world).save_ron(&sh_scene_path).unwrap();
    let project_sh = engine_vfs::ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host_sh = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        128,
        128,
        project_sh,
        Some(&sh_scene_path),
    );
    assert!(
        host_sh.pool.sh_splat_count > 0,
        "SH3 .spz asset must populate pool.sh_splat_count"
    );

    host_sh.state.settings.pixel_scale = 1;
    host_sh.state.settings.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
    host_sh.state.settings.use_color_ramps = false;
    host_sh.state.settings.dither_strength = 0.0;
    host_sh.state.settings.outline_enabled = false;
    host_sh.renderer.ensure_virtual_size(&gpu.device, 128, 128, 1);
    host_sh.state.camera.target = glam::Vec3::ZERO;
    host_sh.state.camera.distance = 2.5;
    host_sh.state.camera.pitch = 0.0;

    // View A (+Z side, looking toward -Z)
    host_sh.state.camera.yaw = 0.0;
    let cam_a = host_sh.effective_camera();
    let mut s_sh = host_sh.effective_render_settings();
    s_sh.sh_max_degree = 3;
    s_sh.sh_strength = 1.0;
    host_sh.sync_scene_lighting(&s_sh);
    let (_, _, px_view_a) = host_sh.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host_sh.pool,
        &host_sh.pool_splats_cpu,
        &cam_a,
        &s_sh,
        0.0,
        1,
    );

    // View B (-Z side, looking toward +Z)
    host_sh.state.camera.yaw = std::f32::consts::PI;
    let cam_b = host_sh.effective_camera();
    let (_, _, px_view_b) = host_sh.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host_sh.pool,
        &host_sh.pool_splats_cpu,
        &cam_b,
        &s_sh,
        0.0,
        1,
    );
    let rmse_sh_views = rgba8_rgb_rmse(&px_view_a, &px_view_b);
    assert!(
        rmse_sh_views > 0.04,
        "SH1-3 evaluation must produce distinct view-dependent colors from opposite directions (rmse={rmse_sh_views:.4})"
    );

    // Confirm sh_max_degree = 0 disables SH view shift (matching neutral DC across both views!)
    s_sh.sh_max_degree = 0;
    let (_, _, px_sh0_a) = host_sh.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host_sh.pool,
        &host_sh.pool_splats_cpu,
        &cam_a,
        &s_sh,
        0.0,
        1,
    );
    let (_, _, px_sh0_b) = host_sh.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host_sh.pool,
        &host_sh.pool_splats_cpu,
        &cam_b,
        &s_sh,
        0.0,
        1,
    );
    let rmse_sh0 = rgba8_rgb_rmse(&px_sh0_a, &px_sh0_b);
    assert!(
        rmse_sh0 < 0.015,
        "With sh_max_degree=0 opposite views should collapse to nearly identical SH0 DC color (rmse={rmse_sh0:.4})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn v04_m3_motion_vectors_taa_fsr1_and_fsr2_temporal_upscaling() {
    use engine_core::camera::{OrbitCamera, ProjectionMode};
    use engine_core::palette::builtin_palettes;
    use engine_render_config::render_settings::{AnimMode, RenderSettings, UpscalerMode};
    use engine_gpu::splat_pool::{GpuInstance, GpuSplatPool};
    use engine_render::pipeline::SplatRenderer;
    use engine_splat::ShadingModel;
    use engine_splat::types::{FootprintShape, MaterialGpu, SplatGpu};

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping v04_m3 GPU test (no GPU adapter)");
        return;
    };

    // Build a textured multi-splat sphere at origin so jitter & upscaling show clear detail
    let mut splats = Vec::new();
    let grid_n = 7i32;
    let r2_scale = 0.11_f32 * 0.11_f32;
    let cov = [r2_scale, 0.0, 0.0, r2_scale, 0.0, r2_scale];
    for iz in -grid_n..=grid_n {
        for ix in -grid_n..=grid_n {
            let x = ix as f32 * 0.22;
            let z = iz as f32 * 0.22;
            let r2 = x * x + z * z;
            if r2 < 2.2 {
                let y = (2.2 - r2).sqrt() * 0.55;
                let checker = ((ix + iz) & 1) == 0;
                let col = if checker { [245, 195, 70] } else { [45, 130, 235] };
                let s = SplatGpu::new(
                    glam::Vec3::new(x, y, z),
                    1.0,
                    cov,
                    col,
                    0,
                    0,
                    FootprintShape::HardDisc,
                    0,
                    glam::Vec3::new(x, y.max(0.2), z).normalize(),
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                splats.push(s);
            }
        }
    }
    let inst_ids = vec![0u32; splats.len()];
    let base_inst = GpuInstance::from_transform(1, glam::Mat4::IDENTITY, true);

    let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
    let mat = MaterialGpu::from_params(
        [255, 255, 255],
        1.0,
        0.0,
        0.5,
        0.5,
        1.0,
        [0.0; 3],
        0.0,
        ShadingModel::Unlit as u8,
        0.0,
        0.5,
        [0; 3],
        0.0,
        FootprintShape::HardDisc,
        0,
        0,
        0,
        false,
        false,
        false,
    );
    pool.upload_materials(&gpu.device, &gpu.queue, &[mat]);
    pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &[base_inst]);

    let mut cam = OrbitCamera::new_isometric();
    cam.projection = ProjectionMode::Perspective;
    cam.target = glam::Vec3::new(0.0, 0.35, 0.0);
    cam.distance = 4.2;
    cam.yaw = 0.6;
    cam.pitch = 0.45;
    cam.fov_y_deg = 42.0;

    let mut settings = RenderSettings::default();
    settings.pixel_scale = 2; // Verifies Decision A3: TAA / FSR stay enabled even when pixel_scale > 1!
    settings.use_color_ramps = false;
    settings.dither_strength = 0.0;
    settings.outline_enabled = true;
    settings.background_srgb = [0.04, 0.06, 0.10];
    settings.post.bloom_enabled = false;
    settings.post.upscaler_mode = UpscalerMode::Off;
    settings.post.render_scale = 1.0;

    let palettes = builtin_palettes();
    let mut renderer = SplatRenderer::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        240,
        settings.pixel_scale,
        &palettes[0],
        &settings,
    );

    let count_lit = |px: &[u8]| -> usize {
        px.chunks_exact(4)
            .filter(|c| c[0] > 40 || c[1] > 40 || c[2] > 40)
            .count()
    };

    // 1. Baseline UpscalerMode::Off
    let (w_off, h_off, px_off) = renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &pool,
        &splats,
        &cam,
        &settings,
        0.0,
        settings.pixel_scale,
    );
    assert_eq!((w_off, h_off), (320, 240));
    let lit_off = count_lit(&px_off);
    assert!(lit_off > 1500, "baseline render must contain sphere pixels (lit={lit_off})");

    // 2. Native TAA across 4 stationary frames + 1 moving-instance frame (no black frames, smooth convergence)
    settings.post.upscaler_mode = UpscalerMode::Taa;
    settings.post.render_scale = 1.0;
    settings.post.fsr_rcas_sharpness = 0.0;
    let mut taa_frames = Vec::new();
    for i in 0..4u32 {
        let (_, _, px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &cam,
            &settings,
            i as f32 * (1.0 / 60.0),
            settings.pixel_scale,
        );
        let lit = count_lit(&px);
        assert!(lit > 1500, "TAA frame {i} must stay populated (lit={lit})");
        taa_frames.push(px);
    }
    let taa_vs_off = rgba8_rgb_rmse(&taa_frames[3], &px_off);
    assert!(
        taa_vs_off < 0.22,
        "Stationary TAA must match native frame closely (rmse={taa_vs_off:.4})"
    );
    let taa_delta_late = rgba8_rgb_rmse(&taa_frames[2], &taa_frames[3]);
    assert!(
        taa_delta_late < 0.08,
        "TAA must remain stable on stationary frames (delta={taa_delta_late:.4})"
    );

    // Move instance on GPU -> motion vector reprojection should keep image coherent vs re-rendered baseline at new pose
    let mut moved_inst = base_inst;
    moved_inst.model[3][0] = 0.65;
    pool.update_single_instance(&gpu.queue, 0, moved_inst);
    let (_, _, px_taa_moved) = renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &pool,
        &splats,
        &cam,
        &settings,
        0.10,
        settings.pixel_scale,
    );
    let lit_moved = count_lit(&px_taa_moved);
    assert!(lit_moved > 1500, "Moving TAA frame must stay populated (lit={lit_moved})");
    // Compare against Off at the moved pose to confirm ghosting stays minimal
    settings.post.upscaler_mode = UpscalerMode::Off;
    let (_, _, px_off_moved) = renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &pool,
        &splats,
        &cam,
        &settings,
        0.12,
        settings.pixel_scale,
    );
    let moved_rmse = rgba8_rgb_rmse(&px_taa_moved, &px_off_moved);
    assert!(
        moved_rmse < 0.25,
        "Moving instance TAA reprojection should track new pose without heavy ghosting (rmse={moved_rmse:.4})"
    );

    // Reset instance back to origin and clear temporal history
    pool.update_single_instance(&gpu.queue, 0, base_inst);
    renderer.reset_temporal_history();
    let _ = renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &pool,
        &splats,
        &cam,
        &settings,
        0.14,
        settings.pixel_scale,
    );

    // 3. FSR 1.0 Spatial (EASU + RCAS) at render_scale = 0.5 with pixel_scale = 2 (verifies Decision A3)
    settings.post.upscaler_mode = UpscalerMode::Fsr1Spatial;
    settings.post.render_scale = 0.5;
    settings.post.fsr_rcas_sharpness = 0.0;
    let (w_fsr1, h_fsr1, px_fsr1_nosharp) = renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &pool,
        &splats,
        &cam,
        &settings,
        0.16,
        settings.pixel_scale,
    );
    assert_eq!((w_fsr1, h_fsr1), (320, 240));
    let lit_fsr1 = count_lit(&px_fsr1_nosharp);
    assert!(lit_fsr1 > 1400, "FSR1 0.5x upscale must cover sphere (lit={lit_fsr1})");
    let fsr1_vs_off = rgba8_rgb_rmse(&px_fsr1_nosharp, &px_off);
    assert!(
        fsr1_vs_off < 0.25,
        "FSR1 0.5x spatial upscale must stay faithful to native frame (rmse={fsr1_vs_off:.4})"
    );

    settings.post.fsr_rcas_sharpness = 0.85;
    let (_, _, px_fsr1_rcas) = renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &pool,
        &splats,
        &cam,
        &settings,
        0.18,
        settings.pixel_scale,
    );
    let rcas_delta = rgba8_rgb_rmse(&px_fsr1_nosharp, &px_fsr1_rcas);
    assert!(
        rcas_delta > 0.002,
        "FSR RCAS sharpening must measurably modify edge detail (delta={rcas_delta:.4})"
    );

    // 4. FSR 2 Temporal Upscaling at render_scale = 0.5 + RCAS across 4 jittered frames
    renderer.reset_temporal_history();
    settings.post.upscaler_mode = UpscalerMode::Fsr2Temporal;
    settings.post.render_scale = 0.5;
    settings.post.fsr_rcas_sharpness = 0.35;
    let mut px_fsr2_last = Vec::new();
    for i in 0..4u32 {
        let (w_f2, h_f2, px) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &cam,
            &settings,
            0.20 + i as f32 * (1.0 / 60.0),
            settings.pixel_scale,
        );
        assert_eq!((w_f2, h_f2), (320, 240));
        let lit = count_lit(&px);
        assert!(lit > 1400, "FSR2 frame {i} must stay populated (lit={lit})");
        px_fsr2_last = px;
    }
    let fsr2_vs_off = rgba8_rgb_rmse(&px_fsr2_last, &px_off);
    assert!(
        fsr2_vs_off < 0.25,
        "FSR2 0.5x temporal upscale must reconstruct full-res image cleanly (rmse={fsr2_vs_off:.4})"
    );
}

#[test]
fn v04_m4_dof_physical_telephoto_and_tilt_shift_both_stages() {
    use engine_core::camera::{OrbitCamera, ProjectionMode};
    use engine_core::palette::builtin_palettes;
    use engine_render_config::render_settings::{AnimMode, DofMode, DofStage, RenderSettings};
    use engine_gpu::splat_pool::{GpuInstance, GpuSplatPool};
    use engine_render::pipeline::SplatRenderer;
    use engine_splat::ShadingModel;
    use engine_splat::types::{FootprintShape, MaterialGpu, SplatGpu};

    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping v04_m4 GPU test (no GPU adapter)");
        return;
    };

    // Build 3 high-contrast checkerboard planes at distinct depths along -Z from camera at (0, 0, 8):
    // Near plane at z = +5.8 (d ≈ 2.2m, left x in [-1.05, -0.45])
    // Focal plane at z = +2.0 (d ≈ 6.0m, center x in [-0.7, +0.7])
    // Far plane at z = -6.0 (d ≈ 14.0m, right x in [+1.0, +2.6])
    let mut splats = Vec::new();
    let add_checker_patch =
        |out: &mut Vec<SplatGpu>, x0: f32, x1: f32, y0: f32, y1: f32, z: f32, step: f32, r: f32| {
            let cov = [r * r, 0.0, 0.0, r * r, 0.0, r * r];
            let nx = ((x1 - x0) / step).round() as i32;
            let ny = ((y1 - y0) / step).round() as i32;
            for iy in 0..=ny {
                for ix in 0..=nx {
                    let x = x0 + ix as f32 * step;
                    let y = y0 + iy as f32 * step;
                    let c = if ((ix + iy) & 1) == 0 {
                        [245, 245, 245]
                    } else {
                        [20, 45, 190]
                    };
                    out.push(SplatGpu::new(
                        glam::Vec3::new(x, y, z),
                        1.0,
                        cov,
                        c,
                        0,
                        0,
                        FootprintShape::HardDisc,
                        0,
                        glam::Vec3::Z,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                }
            }
        };

    // Near checker wall (d = 2.2m) on left side of frame
    add_checker_patch(&mut splats, -1.05, -0.35, -0.75, 0.75, 5.8, 0.09, 0.055);
    // Focal checker wall (d = 6.0m) in center band
    add_checker_patch(&mut splats, -0.65, 0.65, -0.8, 0.8, 2.0, 0.22, 0.12);
    // Far checker wall (d = 14.0m) on right side & vertical extremes (for tilt-shift test)
    add_checker_patch(&mut splats, 1.3, 4.4, -3.8, 3.8, -6.0, 0.48, 0.27);
    // Also put high-contrast checkerboard strip near top/bottom around center for tilt-shift
    add_checker_patch(&mut splats, -1.6, 1.6, 1.35, 2.6, 2.0, 0.22, 0.12);
    add_checker_patch(&mut splats, -1.6, 1.6, -2.6, -1.35, 2.0, 0.22, 0.12);

    let inst_ids = vec![0u32; splats.len()];
    let base_inst = GpuInstance::from_transform(1, glam::Mat4::IDENTITY, true);
    let mut pool = GpuSplatPool::new(&gpu.device, splats.len());
    let mat = MaterialGpu::from_params(
        [255, 255, 255],
        1.0,
        0.0,
        0.5,
        0.5,
        1.0,
        [0.0; 3],
        0.0,
        ShadingModel::Unlit as u8,
        0.0,
        0.5,
        [0; 3],
        0.0,
        FootprintShape::HardDisc,
        0,
        0,
        0,
        false,
        false,
        false,
    );
    pool.upload_materials(&gpu.device, &gpu.queue, &[mat]);
    pool.upload_rest_instanced(&gpu.device, &gpu.queue, &splats, &inst_ids, &[base_inst]);

    let mut cam = OrbitCamera::new_isometric();
    cam.projection = ProjectionMode::Perspective;
    cam.target = glam::Vec3::new(0.0, 0.0, 2.0);
    cam.distance = 6.0;
    cam.yaw = 0.0;
    cam.pitch = 0.0;
    cam.fov_y_deg = 45.0;

    let mut settings = RenderSettings::default();
    settings.pixel_scale = 1;
    settings.use_color_ramps = false;
    settings.dither_strength = 0.0;
    settings.outline_enabled = false;
    settings.background_srgb = [0.05, 0.05, 0.07];
    settings.post.bloom_enabled = false;
    settings.post.dof.mode = DofMode::Off;

    let palettes = builtin_palettes();
    let mut renderer = SplatRenderer::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        240,
        180,
        1,
        &palettes[0],
        &settings,
    );

    let region_grad = |px: &[u8], w: u32, h: u32, u0: f32, u1: f32, v0: f32, v1: f32| -> f32 {
        let x0 = ((w as f32 * u0) as u32).clamp(1, w - 2);
        let x1 = ((w as f32 * u1) as u32).clamp(x0 + 1, w - 1);
        let y0 = ((h as f32 * v0) as u32).clamp(1, h - 2);
        let y1 = ((h as f32 * v1) as u32).clamp(y0 + 1, h - 1);
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = ((y * w + x) * 4) as usize;
                let rgt = ((y * w + x + 1) * 4) as usize;
                let dwn = (((y + 1) * w + x) * 4) as usize;
                let gx = (px[rgt] as i32 - px[idx] as i32).abs()
                    + (px[rgt + 1] as i32 - px[idx + 1] as i32).abs()
                    + (px[rgt + 2] as i32 - px[idx + 2] as i32).abs();
                let gy = (px[dwn] as i32 - px[idx] as i32).abs()
                    + (px[dwn + 1] as i32 - px[idx + 1] as i32).abs()
                    + (px[dwn + 2] as i32 - px[idx + 2] as i32).abs();
                sum += (gx + gy) as f64;
                cnt += 1;
            }
        }
        (sum / (cnt.max(1) as f64 * 3.0 * 255.0)) as f32
    };

    let region_rmse = |a: &[u8], b: &[u8], w: u32, h: u32, u0: f32, u1: f32, v0: f32, v1: f32| -> f32 {
        let x0 = (w as f32 * u0) as u32;
        let x1 = ((w as f32 * u1) as u32).min(w);
        let y0 = (h as f32 * v0) as u32;
        let y1 = ((h as f32 * v1) as u32).min(h);
        let mut sq = 0.0_f64;
        let mut cnt = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    let d = (a[i + c] as f64 - b[i + c] as f64) / 255.0;
                    sq += d * d;
                }
                cnt += 3;
            }
        }
        (sq / cnt.max(1) as f64).sqrt() as f32
    };

    // 1. Baseline DofMode::Off
    let (w, h, px_off) = renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &pool,
        &splats,
        &cam,
        &settings,
        0.0,
        1,
    );
    let grad_near_off = region_grad(&px_off, w, h, 0.04, 0.30, 0.28, 0.72);
    let grad_far_off = region_grad(&px_off, w, h, 0.70, 0.96, 0.25, 0.75);
    let grad_center_off = region_grad(&px_off, w, h, 0.42, 0.58, 0.40, 0.60);
    assert!(grad_near_off > 0.05, "near checker must have crisp edges (grad={grad_near_off:.4})");
    assert!(grad_far_off > 0.05, "far checker must have crisp edges (grad={grad_far_off:.4})");
    assert!(grad_center_off > 0.05, "center checker must have crisp edges (grad={grad_center_off:.4})");

    // 2. PhysicalLens Telephoto DoF on BOTH PreStylizeHdr & PostStylizeVirtual stages
    settings.post.dof.mode = DofMode::PhysicalLens;
    settings.post.dof.focus_distance = 6.0;
    settings.post.dof.focal_length_mm = 135.0;
    settings.post.dof.aperture_f_stop = 1.4;
    settings.post.dof.max_blur_radius_px = 14.0;
    settings.post.dof.bokeh_blades = 6;
    settings.post.dof.bokeh_highlight_boost = 1.5;

    for stage in [DofStage::PreStylizeHdr, DofStage::PostStylizeVirtual] {
        settings.post.dof.stage = stage;
        let (_, _, px_dof) = renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &pool,
            &splats,
            &cam,
            &settings,
            0.02,
            1,
        );
        let grad_near = region_grad(&px_dof, w, h, 0.04, 0.30, 0.28, 0.72);
        let grad_far = region_grad(&px_dof, w, h, 0.70, 0.96, 0.25, 0.75);
        let rmse_center = region_rmse(&px_dof, &px_off, w, h, 0.42, 0.58, 0.40, 0.60);
        let rmse_far = region_rmse(&px_dof, &px_off, w, h, 0.70, 0.96, 0.25, 0.75);
        assert!(
            grad_near < grad_near_off * 0.75,
            "PhysicalLens ({stage:?}) must blur near field (off={grad_near_off:.4}, dof={grad_near:.4})"
        );
        assert!(
            grad_far < grad_far_off * 0.75,
            "PhysicalLens ({stage:?}) must blur far field (off={grad_far_off:.4}, dof={grad_far:.4})"
        );
        assert!(
            rmse_center < rmse_far * 0.65,
            "PhysicalLens ({stage:?}) focal center must stay sharper than far field (rmse_center={rmse_center:.4}, rmse_far={rmse_far:.4})"
        );
    }

    // 3. Tilt-Shift miniature band (center horizontal band sharp, top & bottom strips blurred)
    settings.post.dof.mode = DofMode::TiltShift;
    settings.post.dof.stage = DofStage::PostStylizeVirtual;
    settings.post.dof.tilt_focus_center = [0.5, 0.5];
    settings.post.dof.tilt_angle_deg = 0.0;
    settings.post.dof.tilt_band_width = 0.24;
    settings.post.dof.tilt_falloff = 0.14;
    settings.post.dof.tilt_max_blur_px = 12.0;

    let grad_top_off = region_grad(&px_off, w, h, 0.25, 0.75, 0.04, 0.22);
    let (_, _, px_tilt) = renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &pool,
        &splats,
        &cam,
        &settings,
        0.04,
        1,
    );
    let grad_top_tilt = region_grad(&px_tilt, w, h, 0.25, 0.75, 0.04, 0.22);
    let rmse_center_tilt = region_rmse(&px_tilt, &px_off, w, h, 0.35, 0.65, 0.42, 0.58);
    let rmse_top_tilt = region_rmse(&px_tilt, &px_off, w, h, 0.25, 0.75, 0.04, 0.22);
    assert!(
        grad_top_tilt < grad_top_off * 0.75,
        "TiltShift must blur top strip outside focus band (off={grad_top_off:.4}, tilt={grad_top_tilt:.4})"
    );
    assert!(
        rmse_center_tilt < 0.02 && rmse_top_tilt > rmse_center_tilt * 3.0,
        "TiltShift center band must stay crisp while outer strip blurs (center_rmse={rmse_center_tilt:.4}, top_rmse={rmse_top_tilt:.4})"
    );
}

#[test]
fn custom_normal_semantic_motion_and_niagara_dust_motes_e2e() {
    use engine_assets::depth_to_splat::{DepthImportOptions, decode_depth_rgbd_extended_to_splats};
    use engine_assets::codecs::{AssetExportOptions, AssetFormat, export_world_buffer_to_path};
    use engine_render_config::render_settings::{
        DebugView, NormalMapProjection, NormalMapSpace, SemanticMotionKind,
    };
    use engine_ecs::components::SplatAssetRefComp;
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_scene::scene_doc::SceneDoc;
    use engine_splat::sdf::{CsgOp, SdfShape};
    use engine_splat::{
        CustomNormalMapComp, PixelMaterialComp, ProceduralSdfComp, SemanticMotionComp,
        SemanticMotionRule,
    };
    use engine_vfx::VfxEmitterComp;
    use engine_vfs::ProjectContext;
    use std::io::Cursor;

    engine_scene::plugins::ensure_builtin_components_registered();
    let Ok(gpu) = GpuContext::new_headless() else {
        eprintln!("Skipping CustomNormal + SemanticMotion + Niagara DustMotes E2E test (no GPU)");
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!("splax_nrm_sem_vfx_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("textures")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("assets")).unwrap();

    // 1. Author a crisp split ObjectSpace NormalMap: left = +X (255,128,128), right = +Y (128,255,128)
    let mut nrm_img = image::RgbaImage::new(32, 32);
    for y in 0..32 {
        for x in 0..32 {
            let px = if x < 16 {
                image::Rgba([255, 128, 128, 255])
            } else {
                image::Rgba([128, 255, 128, 255])
            };
            nrm_img.put_pixel(x, y, px);
        }
    }
    nrm_img
        .save(tmp_dir.join("textures/split_normals.png"))
        .unwrap();

    // 2. Author 4-channel RGBD + Normal + SemanticMask -> export `.spxg` asset
    let mut rgb_img = image::RgbaImage::new(32, 32);
    let mut depth_img = image::GrayImage::new(32, 32);
    let mut mask_img = image::RgbaImage::new(32, 32);
    for y in 0..32 {
        for x in 0..32 {
            rgb_img.put_pixel(x, y, image::Rgba([160, 195, 140, 255]));
            depth_img.put_pixel(x, y, image::Luma([180]));
            // Top half = slot 1 (CurlCanopy), bottom half = slot 0 (Static)
            let slot = if y < 16 { 1u8 } else { 0u8 };
            let weight = if slot > 0 { 255u8 } else { 0u8 };
            mask_img.put_pixel(x, y, image::Rgba([slot, weight, (x * 8) as u8, 255]));
        }
    }
    let encode_png_rgba = |im: &image::RgbaImage| -> Vec<u8> {
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgba8(im.clone())
            .write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    };
    let mut depth_png = Vec::new();
    image::DynamicImage::ImageLuma8(depth_img)
        .write_to(&mut Cursor::new(&mut depth_png), image::ImageFormat::Png)
        .unwrap();
    let wb = decode_depth_rgbd_extended_to_splats(
        "diorama_4ch",
        &encode_png_rgba(&rgb_img),
        &depth_png,
        Some(&encode_png_rgba(&nrm_img)),
        Some(&encode_png_rgba(&mask_img)),
        &DepthImportOptions {
            stride: 1,
            fov_y_deg: 0.0,
            ..Default::default()
        },
    )
    .expect("4-channel RGBD+Normal+SemanticMask decode must succeed");
    assert!(wb.splats.len() >= 900);
    let spxg_path = tmp_dir.join("assets/diorama_4ch.spxg");
    export_world_buffer_to_path(
        &spxg_path,
        &wb,
        &AssetExportOptions {
            format: AssetFormat::InkRaw,
            ..Default::default()
        },
    )
    .unwrap();

    // 3. Build scene with:
    //    - Flat SDF slab carrying CustomNormalMapComp (verifying crisp normal override on non-RGBD geometry!)
    //    - 4-channel RGBD diorama carrying SemanticMotionComp (preview_in_edit = true)
    //    - Niagara floating_dust_motes VfxEmitterComp (preview_in_edit = true)
    let mut world = GameWorld::new(SceneMeta::default());
    world.spawn_blueprint(
        EntityBlueprint {
            name: "CustomNormalSlab".into(),
            transform: Transform {
                pos: [-1.1, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.65, 0.65, 0.12],
                },
                op: CsgOp::Union,
                res_override: Some(0.06),
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [220, 215, 200],
                ..Default::default()
            },
        )
        .with_comp(
            "custom_normal_map",
            &CustomNormalMapComp {
                enabled: true,
                normal_map_uri: "res://textures/split_normals.png".into(),
                space: NormalMapSpace::ObjectSpace,
                projection: NormalMapProjection::BoxPlanar {
                    axis: 2,
                    uv_scale: [1.0, 1.0],
                    uv_offset: [0.0, 0.0],
                },
                strength: 1.0,
                flip_y: false,
                align_covariance: true,
                preserve_crisp_normals: true,
            },
        ),
    );

    world.spawn_blueprint(
        EntityBlueprint {
            name: "SemanticDiorama".into(),
            transform: Transform {
                pos: [1.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "splat_asset",
            &SplatAssetRefComp {
                source_uri: Some("res://assets/diorama_4ch.spxg".into()),
                ..Default::default()
            },
        )
        .with_comp(
            "semantic_motion",
            &SemanticMotionComp {
                enabled: true,
                preview_in_edit: true,
                rules: vec![SemanticMotionRule {
                    amplitude: 0.16,
                    frequency: 1.8,
                    ..SemanticMotionRule::preset_for(1, "Canopy", SemanticMotionKind::CurlCanopy)
                }],
            },
        ),
    );

    world.spawn_blueprint(
        EntityBlueprint {
            name: "FloatingDustMotes".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.5],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "vfx_emitter",
            &VfxEmitterComp {
                recipe_uri: "floating_dust_motes".into(),
                auto_play: true,
                preview_in_edit: true,
                enabled: true,
                scale: 1.0,
                ..Default::default()
            },
        ),
    );

    world.spawn_blueprint(
        EntityBlueprint {
            name: "FloatingDustMotesGpu".into(),
            transform: Transform {
                pos: [0.0, 0.2, 0.4],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "vfx_emitter",
            &VfxEmitterComp {
                recipe_uri: "floating_dust_motes_gpu".into(),
                auto_play: true,
                preview_in_edit: true,
                enabled: true,
                scale: 1.0,
                ..Default::default()
            },
        ),
    );

    let scene_path = tmp_dir.join("scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        240,
        160,
        project,
        Some(&scene_path),
    );
    host.state.camera.target = glam::Vec3::ZERO;
    host.state.camera.yaw = 0.0;
    host.state.camera.pitch = 0.0;
    host.state.camera.distance = 4.2;
    host.state.camera.ortho_half_height = 1.8;
    host.state.settings.pixel_scale = 1;
    host.state.settings.outline_enabled = false;

    // Step Edit-mode preview (SemanticMotion + Niagara Floating Dust Motes) at t=0.05
    host.elapsed_anim = 0.05;
    let mut enc0 = gpu.device.create_command_encoder(&Default::default());
    let sem_ran0 = host.run_animation_stage(&gpu.device, &gpu.queue, &mut enc0);
    gpu.queue.submit(Some(enc0.finish()));
    assert!(sem_ran0, "SemanticMotionComp with preview_in_edit=true must dispatch in Edit mode");
    assert!(host.gpu_semantic_motion.dispatch_count() >= 1);

    host.run_cinematics_and_vfx_stage(&gpu.device, &gpu.queue);
    assert!(
        host.vfx.particle_count() >= 100,
        "Niagara floating_dust_motes with preview_in_edit=true must prewarm immediately (got {})",
        host.vfx.particle_count()
    );
    assert!(
        host.gpu_vfx.is_active()
            && host.gpu_vfx.dispatch_count() >= 1
            && host.gpu_vfx.total_particles() >= 100,
        "Niagara GPU floating_dust_motes_gpu must dispatch zero-copy on GPU (active={}, dispatches={}, count={})",
        host.gpu_vfx.is_active(),
        host.gpu_vfx.dispatch_count(),
        host.gpu_vfx.total_particles()
    );

    // Render Normals debug view and verify split CustomNormalMap on left slab!
    let cam = host.effective_camera();
    let mut nrm_settings = host.effective_render_settings();
    nrm_settings.debug_view = DebugView::Normals;
    let (w, h, nrm_px) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &nrm_settings,
        0.05,
        1,
    );
    let sample_avg = |rgba: &[u8], x0: u32, x1: u32, y0: u32, y1: u32| -> (f64, f64, f64) {
        let (mut r, mut g, mut b, mut c) = (0.0, 0.0, 0.0, 0usize);
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y * w + x) * 4) as usize;
                r += rgba[i] as f64;
                g += rgba[i + 1] as f64;
                b += rgba[i + 2] as f64;
                c += 1;
            }
        }
        let n = c.max(1) as f64;
        (r / n, g / n, b / n)
    };
    let (lr, lg, _) = sample_avg(&nrm_px, (w * 20) / 100, (w * 27) / 100, (h * 40) / 100, (h * 60) / 100);
    let (rr, rg, _) = sample_avg(&nrm_px, (w * 32) / 100, (w * 39) / 100, (h * 40) / 100, (h * 60) / 100);
    assert!(
        lr > lg + 50.0,
        "Left half of CustomNormalSlab must show +X red/magenta normal (lr={lr:.1}, lg={lg:.1})"
    );
    assert!(
        rg > rr + 50.0,
        "Right half of CustomNormalSlab must show +Y green normal (rr={rr:.1}, rg={rg:.1})"
    );

    // Advance Edit preview to t=0.45 and confirm live Final render changes visibly from SemanticMotion + Dust Motes!
    let final_settings = host.effective_render_settings();
    host.sync_scene_lighting(&final_settings);
    let (_, _, f0) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &final_settings,
        0.05,
        1,
    );
    host.elapsed_anim = 0.45;
    let mut enc1 = gpu.device.create_command_encoder(&Default::default());
    host.run_animation_stage(&gpu.device, &gpu.queue, &mut enc1);
    gpu.queue.submit(Some(enc1.finish()));
    host.run_cinematics_and_vfx_stage(&gpu.device, &gpu.queue);
    let (_, _, f1) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &cam,
        &final_settings,
        0.45,
        1,
    );
    let rmse = rgba8_rgb_rmse(&f0, &f1);
    assert!(
        rmse > 0.01,
        "SemanticMotion + Niagara floating dust motes must visibly animate in Edit preview (rmse={rmse:.5})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
