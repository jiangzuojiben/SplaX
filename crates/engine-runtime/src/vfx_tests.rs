use crate::host::EngineHost;
use engine_ecs::components::{DirectionalLightComp, ScriptComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_vfs::{ProjectContext, ProjectManifest};
use engine_contact::{ContactMatrixAsset, SurfaceMaterialComp};
use engine_vfx::{RibbonRenderMode, RibbonTrailComp, VfxEmitterComp, VfxRecipeAsset};
use serde_json::json;
use std::path::PathBuf;

#[test]
fn vfx_e2e_recipes_dual_track_ribbon_contact_matrix_and_rollback() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_vfx_contacts_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("vfx")).unwrap();

    // 1. Author external .vfx.ron recipe & .contacts.ron matrix inside project VFS
    let sparks_ron = ron::ser::to_string_pretty(
        &VfxRecipeAsset::preset_metal_sparks(),
        ron::ser::PrettyConfig::default(),
    )
    .unwrap();
    std::fs::write(tmp_dir.join("vfx/metal_sparks.vfx.ron"), sparks_ron).unwrap();

    let matrix_ron = ron::ser::to_string_pretty(
        &ContactMatrixAsset::default_gameplay_matrix(),
        ron::ser::PrettyConfig::default(),
    )
    .unwrap();
    std::fs::write(tmp_dir.join("vfx/default.contacts.ron"), matrix_ron).unwrap();

    // 2. Luau script sweeping a blade along an arc (Track A OpaquePixelSlash RibbonTrail)
    //    and emitting a `metal x stone` Slash contact at mid-swing!
    let slash_script = r#"
local M = {}
local elapsed = 0.0
local hit_fired = false

function M.on_tick(ctx, dt)
    elapsed = elapsed + dt
    local angle = -1.25 + math.min(elapsed * 4.4, 2.40)
    local x = math.sin(angle) * 1.45
    local y = 0.85 + math.cos(angle * 0.8) * 0.45
    local z = math.cos(angle) * 0.65
    ctx.world.set_pos(ctx.owner, { x, y, z })
    ctx.world.set_rot(ctx.owner, { 15.0, angle * 57.3, -38.0 + angle * 32.0 })

    if (not hit_fired) and elapsed >= 0.24 then
        hit_fired = true
        ctx.contact.emit({
            surface_a = "metal",
            surface_b = "stone",
            kind = "slash",
            pos = { 0.15, 0.72, 0.15 },
            normal = { 0.0, 0.75, 0.66 },
            impulse = 8.5,
            player_index = 0,
        })
        ctx.vfx.spawn("fire_ember", { -1.15, 0.55, 0.2 }, { normal = { 0.0, 1.0, 0.0 }, scale = 1.2 })
    end
end

return M
"#;
    std::fs::write(tmp_dir.join("scripts/blade_slash.luau"), slash_script).unwrap();

    // 3. Build VFX & Contact Showcase scene
    let mut world = GameWorld::new(SceneMeta {
        name: "VfxContactShowcase".into(),
        ..SceneMeta::default()
    });
    world.spawn_blueprint(
        EntityBlueprint {
            name: "SunLight".into(),
            transform: Transform {
                pos: [0.0, 6.0, 0.0],
                rot_deg: [-42.0, 34.0, 0.0],
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "directional_light",
            &DirectionalLightComp {
                color: [1.0, 0.94, 0.86],
                intensity: 2.3,
                cast_shadows: true,
                ..Default::default()
            },
        ),
    );

    world.spawn_blueprint(
        EntityBlueprint {
            name: "StoneFloor".into(),
            transform: Transform {
                pos: [0.0, -0.25, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [4.2, 0.25, 3.2],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [72, 78, 90],
                roughness: 0.82,
                surface_material: Some("stone".into()),
                ..Default::default()
            },
        )
        .with_comp(
            "surface_material",
            &SurfaceMaterialComp {
                material: "stone".into(),
            },
        ),
    );

    world.spawn_blueprint(
        EntityBlueprint {
            name: "StoneAnvil".into(),
            transform: Transform {
                pos: [0.15, 0.45, -0.2],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.55, 0.45, 0.45],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [108, 114, 126],
                roughness: 0.78,
                surface_material: Some("stone".into()),
                ..Default::default()
            },
        )
        .with_comp(
            "surface_material",
            &SurfaceMaterialComp {
                material: "stone".into(),
            },
        ),
    );

    world.spawn_blueprint(
        EntityBlueprint {
            name: "FireBrazier".into(),
            transform: Transform {
                pos: [-1.45, 0.32, -0.15],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 0.34,
                    half_height: 0.32,
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [66, 62, 74],
                metallic: 0.85,
                roughness: 0.38,
                surface_material: Some("metal".into()),
                ..Default::default()
            },
        )
        .with_comp(
            "vfx_emitter",
            &VfxEmitterComp {
                recipe_uri: "fire_ember".into(),
                auto_play: true,
                enabled: true,
                scale: 1.35,
                local_offset: [0.0, 0.40, 0.0],
                ..Default::default()
            },
        ),
    );

    let mut blade_ribbon = RibbonTrailComp::default();
    blade_ribbon.render_mode = RibbonRenderMode::OpaquePixelSlash;
    blade_ribbon.lifetime_sec = 0.48;
    blade_ribbon.base_offset_local = [0.0, -0.15, 0.0];
    blade_ribbon.tip_offset_local = [0.0, 1.05, 0.0];
    blade_ribbon.thickness = 0.07;
    blade_ribbon.subdivisions_per_seg = 4;

    world.spawn_blueprint(
        EntityBlueprint {
            name: "HeroBlade".into(),
            transform: Transform {
                pos: [-1.1, 0.85, 0.3],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.06, 0.55, 0.03],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [215, 226, 240],
                metallic: 0.92,
                roughness: 0.2,
                surface_material: Some("metal".into()),
                ..Default::default()
            },
        )
        .with_comp("ribbon_trail", &blade_ribbon)
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "blade_slash".into(),
                enabled: true,
                ..Default::default()
            },
        ),
    );

    let mut glow_ribbon = RibbonTrailComp::default();
    glow_ribbon.render_mode = RibbonRenderMode::VolumetricGlow;
    glow_ribbon.lifetime_sec = 0.48;
    glow_ribbon.base_offset_local = [0.0, -0.18, 0.0];
    glow_ribbon.tip_offset_local = [0.0, 0.55, 0.0];
    glow_ribbon.thickness = 0.08;
    glow_ribbon.emissive_intensity = 3.2;
    world.spawn_blueprint(
        EntityBlueprint {
            name: "ArcaneRibbon".into(),
            transform: Transform {
                pos: [1.35, 0.85, 0.15],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("ribbon_trail", &glow_ribbon)
        .with_comp(
            "vfx_emitter",
            &VfxEmitterComp {
                recipe_uri: "metal_sparks".into(),
                auto_play: true,
                enabled: true,
                scale: 1.25,
                local_offset: [0.0, 0.15, 0.0],
                ..Default::default()
            },
        ),
    );

    let doc = SceneDoc::from_world(&world);
    doc.save_ron(&tmp_dir.join("scenes/vfx_showcase.ron")).unwrap();
    let mut manifest = ProjectManifest::default();
    manifest.name = "VfxContactTest".into();
    manifest.startup_scene = "res://scenes/vfx_showcase.ron".into();
    manifest.vfx.use_starter_contact_matrix = true;
    manifest.save_ron(&tmp_dir.join("splax.project.ron")).unwrap();

    // 4. Boot EngineHost with project VFS
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        800,
        480,
        project,
        None,
    );
    host.load_project_vfx_assets();

    // 5. Enter Play mode & step 28 frames (~0.47s)
    host.enter_play();
    host.step_sim(28, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    // 6. Verify OpenRPC endpoints: engine.vfx_inspect, engine.contact_inspect, engine.contact_emit
    let vfx_res = host
        .handle_rpc(&gpu.device, &gpu.queue, "engine.vfx_inspect", json!({}))
        .expect("engine.vfx_inspect");
    let active_particles = vfx_res["particle_count"].as_u64().unwrap_or(0);
    let active_marks = vfx_res["contact_mark_count"].as_u64().unwrap_or(0);
    assert!(active_particles > 0, "expected active VFX particles > 0, got {vfx_res}");
    assert!(active_marks > 0, "expected active Tier-2 Contact Marks > 0, got {vfx_res}");

    let contact_res = host
        .handle_rpc(&gpu.device, &gpu.queue, "engine.contact_inspect", json!({}))
        .expect("engine.contact_inspect");
    let stats = &contact_res["stats"];
    assert!(stats["contacts_matched"].as_u64().unwrap_or(0) >= 1, "expected metal x stone match: {stats}");
    assert!(stats["marks_placed"].as_u64().unwrap_or(0) >= 1, "expected contact mark placed: {stats}");
    assert!(stats["audio_events_dispatched"].as_u64().unwrap_or(0) >= 1, "expected Wwise audio event: {stats}");
    assert!(stats["rumbles_dispatched"].as_u64().unwrap_or(0) >= 1, "expected rumble dispatch: {stats}");
    assert_eq!(stats["last_audio_event"].as_str(), Some("Play_Impact_Metal_Stone"));
    assert_eq!(
        stats["last_surface_switch"],
        json!(["Surface", "Stone"]),
        "expected Wwise Surface=Stone switch: {stats}"
    );

    // Verify Track B volumetric overlay dynamically enabled!
    assert!(
        host.pool.has_vol_media(),
        "expected GpuSplatPool::has_vol_media() == true when Track B VolumetricGlow VFX are active"
    );

    let rpc_emit = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.contact_emit",
            json!({
                "surface_a": "metal",
                "surface_b": "wood",
                "kind": "slash",
                "pos": [0.85, 0.3, 0.55],
                "normal": [0.0, 1.0, 0.0],
                "impulse": 7.5
            }),
        )
        .expect("engine.contact_emit");
    assert_eq!(rpc_emit["matched"].as_bool(), Some(true));

    host.step_sim(3, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    // 7. Render 800x480 verification PNG
    host.state.camera.target = glam::Vec3::new(0.0, 0.70, 0.0);
    host.state.camera.distance = 5.4;
    host.state.camera.yaw = 0.28;
    host.state.camera.pitch = 0.36;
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
    assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
    let non_dark = rgba
        .chunks_exact(4)
        .filter(|px| px[0] > 28 || px[1] > 28 || px[2] > 28)
        .count();
    assert!(non_dark > 20_000, "expected rich rendered VFX frame, got {non_dark} lit pixels");

    if let Ok(out_png) = std::env::var("SPLAX_CAPTURE_VFX_PNG") {
        let p = PathBuf::from(out_png);
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let img = image::RgbaImage::from_raw(w, h, rgba).unwrap();
        img.save(&p).unwrap();
    }

    // 8. Verify Stop cleanly rolls back all transient VFX particles, contact marks, and stats!
    host.stop_play();
    assert_eq!(host.vfx.particle_count(), 0, "particles must clear on Stop");
    assert_eq!(host.vfx.contact_mark_count(), 0, "contact marks must clear on Stop");
    assert_eq!(host.vfx_stats.contacts_matched, 0, "stats must reset on Stop");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
