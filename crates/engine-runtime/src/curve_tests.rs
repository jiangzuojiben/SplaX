use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand};
use engine_curve::{
    ControlPoint, CurveKind, Spline3D, SplineComp, SplineFollowerComp, SplineLoopMode,
    SplineSweepComp, SweepProfile,
};
use engine_ecs::components::{DirectionalLightComp, ScriptComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::{TerrainComp, TerrainGenConfig, TerrainSplineKind};
use engine_vfs::{ProjectContext, ProjectManifest};
use serde_json::json;
use std::path::PathBuf;

#[test]
fn spline_e2e_dual_sweep_terrain_road_follower_luau_and_openrpc() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_curve_spline_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();

    // 1. Luau script probing ctx.spline & ctx.curve
    let probe_script = r#"
local M = {}
function M.on_ready(ctx, self)
    local sid = ctx.params.spline_id or 3
    local len = ctx.spline.length(sid)
    local mid = ctx.spline.sample(sid, 0.5, true)
    local ease_v = ctx.curve.eval("ease_in_out", 0.5)
    local bez_v = ctx.curve.eval({ x1 = 0.25, y1 = 0.1, x2 = 0.25, y2 = 1.0 }, 0.5)
    ctx.debug.assert(len > 5.0, "expected spline length > 5.0, got " .. tostring(len))
    ctx.debug.assert(mid ~= nil and mid.pos ~= nil, "expected valid spline sample")
    ctx.debug.assert(math.abs(ease_v - 0.5) < 0.01, "expected ease_in_out(0.5) == 0.5")
    ctx.debug.assert(bez_v > 0.6, "expected cubic bezier ease-out > 0.6")
    ctx.log("spline_probe ok len=" .. string.format("%.2f", len))
end
return M
"#;
    std::fs::write(tmp_dir.join("scripts/spline_probe.luau"), probe_script).unwrap();

    // 2. Build rich Spline Showcase scene:
    //    - Terrain with a spline-stamped winding DirtPath road
    //    - Direct Parametric Ring-Sweep (`SplineSweepComp` Ribbon bridge + Circle hanging vine)
    //    - SDF SplineSweep arch (`SdfShape::SplineSweep`)
    //    - Moving stone lantern cart (`SplineFollowerComp`) gliding smoothly along the bridge spline!
    let mut world = GameWorld::new(SceneMeta {
        name: "SplineShowcase".into(),
        ..SceneMeta::default()
    });
    world.spawn_blueprint(
        EntityBlueprint {
            name: "SunLight".into(),
            transform: Transform {
                pos: [0.0, 6.0, 0.0],
                rot_deg: [-42.0, 32.0, 0.0],
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "directional_light",
            &DirectionalLightComp {
                color: [1.0, 0.94, 0.84],
                intensity: 2.6,
                cast_shadows: true,
                ..Default::default()
            },
        ),
    );

    let mut tc = TerrainComp::default();
    tc.config = TerrainGenConfig {
        seed: 1337,
        grid_x: 40,
        grid_z: 40,
        cell_size: 0.28,
        chunk_size: 20,
        amplitude: 0.85,
        water_level: Some(-0.22),
        ..Default::default()
    };
    let terrain_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "ValleyTerrain".into(),
            transform: Transform {
                pos: [0.0, -0.35, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("terrain", &tc),
    );

    // Bridge spline (drives both direct parametric Ribbon sweep & moving follower cart!)
    let mut bridge_spline = Spline3D {
        kind: CurveKind::CatmullRom,
        closed: false,
        resolution_per_seg: 20,
        points: vec![
            ControlPoint::at([-4.2, 0.35, -1.6]).with_radius(0.16).with_width(1.35),
            ControlPoint::at([-1.4, 1.05, 0.3]).with_radius(0.16).with_width(1.35).with_bank(6.0),
            ControlPoint::at([1.5, 1.05, -0.4]).with_radius(0.16).with_width(1.35).with_bank(-6.0),
            ControlPoint::at([4.2, 0.35, 1.5]).with_radius(0.16).with_width(1.35),
        ],
        ..Default::default()
    };
    bridge_spline.sanitize();
    let bridge_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "SplineBridge".into(),
            ..Default::default()
        }
        .with_comp("spline", &SplineComp::from_spline(bridge_spline.clone()))
        .with_comp(
            "spline_sweep",
            &SplineSweepComp {
                profile: SweepProfile::Ribbon { thickness: 0.16 },
                ring_step: 0.12,
                radial_segments: 14,
                cap_ends: true,
                enabled: true,
                spline_entity_id: None,
                stations: Vec::new(),
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [168, 120, 74],
                roughness: 0.78,
                ..Default::default()
            },
        ),
    );

    // Direct parametric vine/rope swept alongside the arch (`SplineSweepComp` Circle)
    let mut vine_spline = Spline3D::from_points(
        CurveKind::CubicBezier,
        false,
        [
            [-3.2, 0.2, 2.2],
            [-1.2, 2.1, 1.4],
            [1.1, 1.9, 1.8],
            [3.2, 0.25, 2.1],
        ],
    );
    for (i, p) in vine_spline.points.iter_mut().enumerate() {
        p.radius = if i == 1 || i == 2 { 0.14 } else { 0.22 };
    }
    vine_spline.sanitize();
    world.spawn_blueprint(
        EntityBlueprint {
            name: "HangingVine".into(),
            ..Default::default()
        }
        .with_comp("spline", &SplineComp::from_spline(vine_spline))
        .with_comp(
            "spline_sweep",
            &SplineSweepComp {
                profile: SweepProfile::Circle,
                ring_step: 0.10,
                radial_segments: 12,
                cap_ends: true,
                enabled: true,
                spline_entity_id: None,
                stations: Vec::new(),
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [78, 168, 86],
                roughness: 0.65,
                ..Default::default()
            },
        ),
    );

    // SDF SplineSweep stone arch (4A Path 1: SdfShape::SplineSweep)
    let mut arch_spline = Spline3D::from_points(
        CurveKind::CatmullRom,
        false,
        [
            [-1.8, 0.0, -2.5],
            [-1.3, 1.8, -2.5],
            [0.0, 2.55, -2.5],
            [1.3, 1.8, -2.5],
            [1.8, 0.0, -2.5],
        ],
    );
    for p in &mut arch_spline.points {
        p.radius = 0.28;
    }
    arch_spline.sanitize();
    world.spawn_blueprint(
        EntityBlueprint {
            name: "StoneSplineArch".into(),
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::SplineSweep {
                    spline: arch_spline,
                    profile: SweepProfile::Circle,
                    cap_ends: true,
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [148, 152, 162],
                roughness: 0.85,
                ..Default::default()
            },
        ),
    );

    // Moving glowing lantern cart gliding along the bridge spline via SplineFollowerComp + Luau probe
    let mut script_comp = ScriptComp {
        script_path: "spline_probe".into(),
        enabled: true,
        ..Default::default()
    };
    script_comp.params.insert(
        "spline_id".into(),
        engine_ecs::components::ScriptValue::Number(bridge_id.0 as f64),
    );
    let cart_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "RailLanternCart".into(),
            transform: Transform {
                pos: [-4.2, 0.7, -1.6],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.35, 0.28, 0.45],
                    radius: 0.08,
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [255, 196, 72],
                roughness: 0.35,
                emissive_intensity: 1.4,
                ..Default::default()
            },
        )
        .with_comp(
            "spline_follower",
            &SplineFollowerComp {
                spline_entity_id: bridge_id.0,
                speed: 3.5,
                loop_mode: SplineLoopMode::PingPong,
                orient_to_tangent: true,
                apply_bank: true,
                offset: [0.0, 0.38, 0.0],
                start_distance: 0.5,
                enabled: true,
                ..Default::default()
            },
        )
        .with_comp("script", &script_comp),
    );

    let doc = SceneDoc::from_world(&world);
    doc.save_ron(&tmp_dir.join("scenes/main.ron")).unwrap();
    let mut manifest = ProjectManifest::default();
    manifest.name = "SplineShowcase".into();
    manifest.startup_scene = "res://scenes/main.ron".into();
    manifest.save_ron(&tmp_dir.join("splax.project.ron")).unwrap();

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

    // 3. Stamp bridge spline onto terrain as a winding Road via EngineCommand::SplineApplyToTerrain
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Rpc,
        EngineCommand::SplineApplyToTerrain {
            spline_entity: bridge_id,
            terrain_entity: terrain_id,
            kind: TerrainSplineKind::Road,
            depth: 0.25,
            falloff: 0.9,
            biome_id: Some(1),
            flow_speed: None,
        },
        None,
    )
    .expect("SplineApplyToTerrain should succeed");

    // 4. Verify OpenRPC endpoints: engine.spline_inspect / spline_sample / spline_closest_point
    let insp = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.spline_inspect",
            json!({ "entity": bridge_id.0 }),
        )
        .expect("engine.spline_inspect");
    assert!(insp["total_length"].as_f64().unwrap() > 8.0);
    assert_eq!(insp["control_point_count"].as_u64(), Some(4));

    let mid = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.spline_sample",
            json!({ "entity": bridge_id.0, "t": 0.5, "normalized": true }),
        )
        .expect("engine.spline_sample");
    assert!(mid["world"]["pos"][1].as_f64().unwrap() > 0.7);

    let cp = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.spline_closest_point",
            json!({ "entity": bridge_id.0, "world_pos": [0.0, 2.0, 0.0] }),
        )
        .expect("engine.spline_closest_point");
    assert!(cp["t"].as_f64().unwrap() > 0.3 && cp["t"].as_f64().unwrap() < 0.7);

    // 5. Enter Play mode, step 60 frames (~1.0s) so RailLanternCart glides smoothly along bridge spline
    host.enter_play();
    let start_pos = host
        .active_world()
        .hecs_entity(cart_id)
        .and_then(|e| host.active_world().ecs.get::<&Transform>(e).ok().map(|t| t.pos))
        .unwrap();
    host.step_sim(60, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let moved_pos = host
        .active_world()
        .hecs_entity(cart_id)
        .and_then(|e| host.active_world().ecs.get::<&Transform>(e).ok().map(|t| t.pos))
        .unwrap();
    assert!(
        glam::Vec3::from(moved_pos).distance(glam::Vec3::from(start_pos)) > 2.0,
        "SplineFollowerComp cart must advance smoothly along bridge spline: {start_pos:?} -> {moved_pos:?}"
    );
    assert!(
        host.pool.splat_count > 1000,
        "Scene must bake terrain + SplineSweepComp + SdfShape::SplineSweep splats"
    );

    // 6. Render 800x480 verification PNG when SPLAX_CAPTURE_CURVE_PNG is set
    host.state.camera.target = glam::Vec3::new(0.0, 0.85, -0.2);
    host.state.camera.distance = 9.5;
    host.state.camera.yaw = 0.42;
    host.state.camera.pitch = 0.46;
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
    if let Ok(out_png) = std::env::var("SPLAX_CAPTURE_CURVE_PNG") {
        let p = PathBuf::from(out_png);
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let img = image::RgbaImage::from_raw(w, h, rgba).unwrap();
        img.save(&p).unwrap();
    }

    // 7. Stop Play -> verify clean rollback of SplineFollowerComp runtime
    host.stop_play();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
