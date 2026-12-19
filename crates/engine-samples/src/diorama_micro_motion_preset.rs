use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::{FootprintShape, SemanticMotionKind};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, PointLightComp, SkyLightComp, SkyLightMode, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_splat::components::{
    PixelMaterialComp, ProceduralSdfComp, SemanticMotionComp, SemanticMotionRule,
};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_vfx::{SimTarget, VfxEmitterComp};
use engine_wind::WindFieldComp;

/// Pure-Splat Diorama Micro-Motion & Niagara Floating Dust Motes Lab (`diorama_micro_motion_lab`):
/// Showcases:
/// - Pure-Splat stylized floating botanical diorama (zero triangle-mesh surfaces)
/// - Multi-mode GPU `SemanticMotionComp` with `preview_in_edit: true` (`CurlCanopy`, `Pendulum`,
///   `ClothFlutter`, `HoverBob`, `RadialBreath`) writing exact per-splat velocity to `gbuf_velocity`
/// - Niagara-style `VfxEmitterComp` with `preview_in_edit: true` driving BOTH:
///   - `floating_dust_motes` (CPU Niagara + 3D `ParticleTrailRenderer` golden arcs)
///   - `floating_dust_motes_gpu` (Zero-copy GPU Compute `GpuVfxSim` 3D floating dust motes)
/// - Unified 3D `WindFieldComp` coupling gentle breeze & gusts into both canopy micro-motion and motes
pub fn preset_diorama_micro_motion_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Diorama Micro-Motion & Niagara Dust Lab".to_string(),
        default_res: 0.095,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.09, 0.13, 0.21],
    });

    // 1. Floating Island Rock Base
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaIslandRock".into(),
            tags: vec!["static".into(), "diorama".into(), "stone".into()],
            transform: Transform {
                pos: [0.0, -0.92, 0.0],
                rot_deg: [180.0, 12.0, 0.0],
                scale: [1.08, 0.95, 0.96],
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cone {
                    radius: 2.35,
                    height: 1.95,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.11),
                splat_scale: 0.92,
                anisotropy: 0.24,
                jitter: 0.22,
            }),
            material: Some(PixelMaterialComp {
                color: [108, 102, 118],
                color_alt: Some([84, 78, 96]),
                color_noise: 0.14,
                ramp_id: 2,
                footprint: FootprintShape::Chip,
                opacity: 0.99,
                outline_group_id: 1,
                roughness: 0.88,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 2. Lush Moss Turf Cap
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaMossLawn".into(),
            tags: vec!["static".into(), "diorama".into(), "grass".into()],
            transform: Transform {
                pos: [0.0, 0.08, 0.0],
                scale: [1.08, 1.0, 0.96],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 2.32,
                    half_height: 0.2,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.10),
                splat_scale: 0.92,
                anisotropy: 0.22,
                jitter: 0.26,
            }),
            material: Some(PixelMaterialComp {
                color: [96, 186, 86],
                color_alt: Some([68, 152, 74]),
                color_noise: 0.14,
                ramp_id: 1,
                footprint: FootprintShape::HardDisc,
                opacity: 0.99,
                outline_group_id: 2,
                roughness: 0.84,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 3. Stone Courtyard Pedestal
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaStonePedestal".into(),
            tags: vec!["static".into(), "diorama".into(), "stone".into()],
            transform: Transform {
                pos: [0.85, 0.42, 0.35],
                rot_deg: [0.0, -18.0, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.58, 0.22, 0.52],
                    radius: 0.05,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.085),
                splat_scale: 0.88,
                anisotropy: 0.18,
                jitter: 0.12,
            }),
            material: Some(PixelMaterialComp {
                color: [176, 168, 158],
                color_alt: Some([148, 140, 134]),
                color_noise: 0.08,
                ramp_id: 0,
                footprint: FootprintShape::Square,
                opacity: 0.99,
                outline_group_id: 3,
                roughness: 0.78,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 4. Leaning Bonsai Tree Trunk
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaTreeTrunk".into(),
            tags: vec!["static".into(), "diorama".into(), "wood".into()],
            transform: Transform {
                pos: [-0.72, 1.05, -0.35],
                rot_deg: [5.0, 0.0, -9.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.22,
                    half_height: 0.82,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.085),
                splat_scale: 0.88,
                anisotropy: 0.25,
                jitter: 0.18,
            }),
            material: Some(PixelMaterialComp {
                color: [138, 84, 58],
                color_alt: Some([108, 64, 46]),
                color_noise: 0.12,
                ramp_id: 4,
                footprint: FootprintShape::Square,
                opacity: 0.99,
                outline_group_id: 4,
                roughness: 0.86,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 5. Primary Foliage Canopy (SemanticMotion: CurlCanopy, live Edit preview!)
    let canopy_main = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaCanopyMain".into(),
            tags: vec!["foliage".into(), "hanging".into(), "semantic_motion".into()],
            transform: Transform {
                pos: [-0.78, 2.12, -0.38],
                scale: [1.28, 0.86, 1.18],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.92 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.09),
                splat_scale: 0.98,
                anisotropy: 0.32,
                jitter: 0.42,
            }),
            material: Some(PixelMaterialComp {
                color: [86, 198, 92],
                color_alt: Some([134, 218, 102]),
                color_noise: 0.18,
                ramp_id: 1,
                footprint: FootprintShape::Chip,
                opacity: 0.98,
                outline_group_id: 5,
                roughness: 0.78,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(canopy_main) {
        let mut rule =
            SemanticMotionRule::preset_for(0, "CanopyMain", SemanticMotionKind::CurlCanopy);
        rule.amplitude = 0.085;
        rule.frequency = 1.15;
        rule.curl_scale = 1.6;
        rule.wind_coupling = 1.0;
        let _ = world.ecs.insert_one(
            e,
            SemanticMotionComp {
                enabled: true,
                preview_in_edit: true,
                rules: vec![rule],
            },
        );
    }

    // 6. Accent Blossom Crown (SemanticMotion: RadialBreath)
    let canopy_accent = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaBlossomCrown".into(),
            tags: vec!["foliage".into(), "hanging".into(), "semantic_motion".into()],
            transform: Transform {
                pos: [-0.05, 1.72, -0.68],
                scale: [1.05, 0.78, 1.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.56 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.085),
                splat_scale: 0.96,
                anisotropy: 0.28,
                jitter: 0.36,
            }),
            material: Some(PixelMaterialComp {
                color: [246, 152, 178],
                color_alt: Some([254, 196, 208]),
                color_noise: 0.14,
                ramp_id: 5,
                footprint: FootprintShape::HardDisc,
                opacity: 0.98,
                outline_group_id: 6,
                roughness: 0.74,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(canopy_accent) {
        let mut rule =
            SemanticMotionRule::preset_for(0, "BlossomBreath", SemanticMotionKind::RadialBreath);
        rule.amplitude = 0.045;
        rule.frequency = 0.85;
        let _ = world.ecs.insert_one(
            e,
            SemanticMotionComp {
                enabled: true,
                preview_in_edit: true,
                rules: vec![rule],
            },
        );
    }

    // 7. Hanging Warm Lantern (SemanticMotion: Pendulum with covariance rotation!)
    let lantern = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaHangingLantern".into(),
            tags: vec!["prop".into(), "hanging".into(), "semantic_motion".into(), "emissive".into()],
            transform: Transform {
                pos: [-0.15, 1.24, 0.38],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.14,
                    half_height: 0.18,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.06),
                splat_scale: 0.9,
                anisotropy: 0.15,
                jitter: 0.08,
            }),
            material: Some(PixelMaterialComp {
                color: [255, 208, 124],
                emissive_color: [1.0, 0.72, 0.34],
                emissive_intensity: 2.2,
                footprint: FootprintShape::Diamond,
                opacity: 0.99,
                outline_group_id: 7,
                roughness: 0.45,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(lantern) {
        let mut rule =
            SemanticMotionRule::preset_for(0, "LanternSwing", SemanticMotionKind::Pendulum);
        rule.amplitude = 0.19;
        rule.frequency = 0.72;
        rule.local_anchor = [0.0, 0.45, 0.0];
        rule.axis = [0.0, 0.0, 1.0];
        let _ = world.ecs.insert_one(
            e,
            SemanticMotionComp {
                enabled: true,
                preview_in_edit: true,
                rules: vec![rule],
            },
        );
    }

    // 8. Fluttering Shrine Pennant (SemanticMotion: ClothFlutter)
    let banner = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaWindBanner".into(),
            tags: vec!["cloth".into(), "semantic_motion".into()],
            transform: Transform {
                pos: [1.32, 1.15, -0.25],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.22, 0.48, 0.035],
                    radius: 0.015,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.065),
                splat_scale: 0.92,
                anisotropy: 0.22,
                jitter: 0.12,
            }),
            material: Some(PixelMaterialComp {
                color: [226, 86, 78],
                color_alt: Some([198, 66, 62]),
                color_noise: 0.08,
                footprint: FootprintShape::Square,
                opacity: 0.99,
                outline_group_id: 8,
                roughness: 0.8,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(banner) {
        let mut rule =
            SemanticMotionRule::preset_for(0, "ClothPennant", SemanticMotionKind::ClothFlutter);
        rule.amplitude = 0.09;
        rule.frequency = 2.1;
        rule.axis = [1.0, 0.0, 0.2];
        let _ = world.ecs.insert_one(
            e,
            SemanticMotionComp {
                enabled: true,
                preview_in_edit: true,
                rules: vec![rule],
            },
        );
    }

    // 9. Hovering Shrine Crystal (SemanticMotion: HoverBob)
    let crystal = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaHoverCrystal".into(),
            tags: vec!["prop".into(), "floating".into(), "semantic_motion".into(), "emissive".into()],
            transform: Transform {
                pos: [0.85, 1.38, 0.35],
                rot_deg: [4.0, 22.0, -5.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cone {
                    radius: 0.24,
                    height: 0.68,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.06),
                splat_scale: 0.86,
                anisotropy: 0.18,
                jitter: 0.08,
            }),
            material: Some(PixelMaterialComp {
                color: [116, 232, 248],
                emissive_color: [0.32, 0.88, 1.0],
                emissive_intensity: 1.85,
                footprint: FootprintShape::Diamond,
                opacity: 0.98,
                outline_group_id: 9,
                roughness: 0.25,
                metallic: 0.2,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(crystal) {
        let mut rule =
            SemanticMotionRule::preset_for(0, "CrystalHover", SemanticMotionKind::HoverBob);
        rule.amplitude = 0.12;
        rule.frequency = 0.95;
        let _ = world.ecs.insert_one(
            e,
            SemanticMotionComp {
                enabled: true,
                preview_in_edit: true,
                rules: vec![rule],
            },
        );
    }

    // 10. Unified 3D Wind Field Controller
    let wind_ent = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaWindField".into(),
            tags: vec!["wind".into(), "environment".into()],
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(wind_ent) {
        let mut wf = WindFieldComp::default();
        wf.enabled = true;
        wf.global_direction = [0.92, 0.08, 0.36];
        wf.global_speed = 1.65;
        wf.gust_strength = 0.55;
        wf.gust_frequency = 0.42;
        wf.vfx_drag_strength = 0.95;
        let _ = world.ecs.insert_one(e, wf);
    }

    // 11. Niagara 3D Floating Dust Motes — CPU track (with sweeping 3D ParticleTrailRenderer arcs!)
    let dust_cpu = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "FloatingDustMotesCpu".into(),
            tags: vec!["vfx".into(), "dust_motes".into(), "niagara".into()],
            transform: Transform {
                pos: [0.0, 1.45, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(dust_cpu) {
        let _ = world.ecs.insert_one(
            e,
            VfxEmitterComp {
                recipe_uri: "floating_dust_motes".into(),
                auto_play: true,
                preview_in_edit: true,
                enabled: true,
                scale: 1.0,
                ..Default::default()
            },
        );
    }

    // 12. Niagara 3D Floating Dust Motes — Zero-Copy GPU Compute track (`GpuVfxSim`)
    let dust_gpu = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "FloatingDustMotesGpu".into(),
            tags: vec!["vfx".into(), "dust_motes".into(), "gpu_vfx".into()],
            transform: Transform {
                pos: [0.0, 1.65, 0.2],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(dust_gpu) {
        let _ = world.ecs.insert_one(
            e,
            VfxEmitterComp {
                recipe_uri: "floating_dust_motes_gpu".into(),
                auto_play: true,
                preview_in_edit: true,
                sim_target_override: Some(SimTarget::GpuCompute),
                enabled: true,
                scale: 1.05,
                ..Default::default()
            },
        );
    }

    // 13. Golden-Hour Directional Sun Light
    let sun = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaSunLight".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                rot_deg: [-42.0, 34.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(sun) {
        let _ = world.ecs.insert_one(
            e,
            DirectionalLightComp {
                enabled: true,
                color: [1.0, 0.93, 0.80],
                intensity: 2.4,
                cast_shadows: true,
                ..Default::default()
            },
        );
    }

    // 14. Soft Sky Ambient Light
    let sky = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DioramaSkyLight".into(),
            tags: vec!["light".into(), "sky".into()],
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(sky) {
        let _ = world.ecs.insert_one(
            e,
            SkyLightComp {
                enabled: true,
                mode: SkyLightMode::ThreeStopGradient,
                zenith_color: [0.24, 0.38, 0.68],
                horizon_color: [0.46, 0.56, 0.72],
                ground_color: [0.16, 0.14, 0.18],
                intensity: 0.52,
                ..Default::default()
            },
        );
    }

    // 15. Warm Lantern Point Light
    let warm_pt = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LanternGlowLight".into(),
            tags: vec!["light".into()],
            transform: Transform {
                pos: [-0.15, 1.18, 0.42],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(warm_pt) {
        let _ = world.ecs.insert_one(
            e,
            PointLightComp {
                enabled: true,
                color: [1.0, 0.70, 0.34],
                intensity: 2.2,
                radius: 4.5,
                cast_shadows: false,
                ..Default::default()
            },
        );
    }

    // 16. Main Camera (3/4 Cozy Diorama Framing)
    let cam = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: [3.2, 2.8, 5.2],
                rot_deg: [-20.0, 31.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    if let Some(e) = world.hecs_entity(cam) {
        let _ = world.ecs.insert_one(
            e,
            CameraComp {
                projection: ProjectionMode::Perspective,
                fov_y_deg: 38.0,
                ortho_half_height: 3.4,
                near: 0.1,
                far: 120.0,
                focus_distance: 6.2,
                is_primary: true,
                ..Default::default()
            },
        );
    }

    world
}
