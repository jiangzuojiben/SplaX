use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand};
use engine_ecs::components::EntityId;
use engine_gpu::context::GpuContext;
use std::path::PathBuf;
    #[test]
    fn phase6_smolder_showcase_and_gas_smoke_grenade_los_blocking() {
        use engine_command::command::{EngineQuery, RenderSettingsPatch};
        use engine_render_config::render_settings::{VolumeSettings, VolumetricFogSettings};
        use engine_gas::{AbilitySystemComp, GameplayTag};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let scene_path = root.join("scenes").join("smolder_volumetric_showcase.ron");
        assert!(
            scene_path.exists(),
            "Smolder volumetric showcase scene must exist at {}",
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
        host.scripts = engine_script::LuauRuntime::new(root.join("scripts")).unwrap();
        assert_eq!(host.state.world.entity_count(), 15);
        assert!(
            host.state.world.volumetric_fog.as_ref().map(|f| f.enabled).unwrap_or(false),
            "Showcase scene must persist & load VolumetricFogSettings"
        );

        // 1. Verify RenderSettingsPatch volume & volumetric_fog + Undo/Redo roundtrip
        let mut custom_vol = VolumeSettings::default();
        custom_vol.step_scale = 1.45;
        let mut custom_fog = VolumetricFogSettings::default();
        custom_fog.enabled = true;
        custom_fog.density = 0.06;
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    volume: Some(custom_vol),
                    volumetric_fog: Some(custom_fog),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        assert!((host.state.settings.volume.step_scale - 1.45).abs() < 1e-4);
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .unwrap();
        assert!((host.state.settings.volume.step_scale - 1.0).abs() < 1e-4);

        // 2. Render showcase across Pixel & Painterly presets cleanly
        for preset in ["stylized_pbr_pixel", "painterly_oil", "painterly_impasto"] {
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some(preset.into()),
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
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                0.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        }

        // 3. Verify 007-style stealth LOS query BEFORE smoke grenade (clear sightline -> T > 0.90)
        let guard_eye = [0.55, 1.05, -2.15];
        let hero_eye = [-0.55, 1.05, 1.95];
        let los_before = host
            .bus
            .query_cpu(
                &host.state,
                EngineQuery::VolumeTransmittanceRay {
                    from: guard_eye,
                    to: hero_eye,
                },
            )
            .unwrap();
        let t_before = los_before["transmittance"].as_f64().unwrap();
        assert!(
            t_before > 0.90,
            "Sightline between PatrolGuard and StealthHero must be clear before smoke grenade (T={t_before:.3})"
        );

        // 4. Enter Play Mode, activate GAS Ability.SmokeGrenade (scripts/abilities/smoke_grenade.luau)
        let hero_id = EntityId(10);
        host.enter_play();
        host.pause_play();
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Rpc,
            EngineCommand::GasActivateAbility {
                entity: hero_id,
                ability_id: "Ability.SmokeGrenade".into(),
                target: None,
            },
            None,
        )
        .unwrap();
        host.step_sim(4, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

        {
            let pw = host.play_world.as_ref().expect("play_world active");
            let (t_after, tau_after, hit_id) = engine_scene::volume_query::raycast_world_volume_transmittance(pw, 
                glam::Vec3::from(guard_eye),
                glam::Vec3::from(hero_eye),
            );
            assert!(
                t_after < 0.25 && hit_id.is_some(),
                "Smoke grenade must drop stealth LOS transmittance < 0.25 (T={t_after:.3}, tau={tau_after:.2}, hit={hit_id:?})"
            );
            let hero_e = pw.hecs_entity(hero_id).unwrap();
            let hero_asc = pw.ecs.get::<&AbilitySystemComp>(hero_e).unwrap();
            assert!(
                hero_asc.has_tag(&GameplayTag::new("Status.Concealed")),
                "smoke_grenade.luau must grant Status.Concealed when volumetric LOS transmittance < 0.25"
            );
        }

        // 5. Stop Play Mode cleanly rolls back spawned smoke & resets FluidSim!
        host.stop_play();
        assert_eq!(host.state.world.entity_count(), 15);
    }

    #[test]
    fn phase_d_dual_track_showcase_mpm_smoke_and_gaussian_cloud_comparison() {
        use engine_command::command::RenderSettingsPatch;
        use engine_render_config::render_settings::{DebugView, VolSplatBlendMode};

        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let scene_path = root.join("scenes").join("dual_track_volumetric_showcase.ron");
        assert!(scene_path.exists(), "missing {}", scene_path.display());

        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            480,
            270,
            Some(&scene_path),
        );
        assert_eq!(host.state.world.entity_count(), 15);
        assert!(
            host.pool.has_vol_media(),
            "Dual-track showcase must register Track B VolumetricMedia Gaussian cloud & MPM Smoke"
        );
        assert!(
            host.mpm.particle_count() >= 350,
            "Expected MpmInject dust + direct MPM Smoke particles (got {})",
            host.mpm.particle_count()
        );

        // 1. Enter Play Mode and simulate 20 MPM frames -> zero NaNs, buoyant smoke moves
        host.enter_play();
        host.pause_play();
        host.step_sim(20, Some(1.0 / 60.0));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        let stats = host.mpm.readback_stats(&gpu.device, &gpu.queue);
        assert_eq!(stats.nan_count, 0, "Dual-track MPM Smoke simulation must have 0 NaNs");
        assert!(stats.avg_speed > 0.05, "Wind + buoyancy must drive live MPM Smoke");

        // 2. Render across presets, blend modes, and diagnostic views cleanly
        let configs = [
            ("painterly_oil", VolSplatBlendMode::SortedAlpha, DebugView::Final),
            ("stylized_pbr_pixel", VolSplatBlendMode::Stochastic4Spp, DebugView::Final),
            ("stylized_pbr_pixel", VolSplatBlendMode::Stochastic1Spp, DebugView::Final),
            ("painterly_impasto", VolSplatBlendMode::SortedAlpha, DebugView::Final),
            ("painterly_oil", VolSplatBlendMode::SortedAlpha, DebugView::VolumeShadows),
            ("painterly_oil", VolSplatBlendMode::SortedAlpha, DebugView::VolSplatTransmittance),
        ];
        for (preset, blend, dv) in configs {
            let mut vcfg = host.state.settings.volume.clone();
            vcfg.vol_splat_blend_mode = blend;
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Rpc,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        style_preset: Some(preset.into()),
                        debug_view: Some(dv),
                        volume: Some(vcfg),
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
            let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
                &gpu.device,
                &gpu.queue,
                &host.pool,
                &host.pool_splats_cpu,
                &eff_cam,
                &eff_settings,
                1.0,
                1,
            );
            assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        }

        // 3. Stop Play Mode cleanly rolls back MPM & world state
        host.stop_play();
        assert_eq!(host.state.world.entity_count(), 15);
    }