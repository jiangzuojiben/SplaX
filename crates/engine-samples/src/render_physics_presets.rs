use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::FootprintShape;
use engine_ecs::components::*;
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
use engine_splat::sdf::{CsgOp, SdfShape};

/// Unified MPM Stress Lab preset:
/// Exercises ALL 6+ PhysGaussian MLS-MPM material models in isolated test bays
/// (`Elastic`, `Fluid`, `Sand`, `Snow`, `DynamicRigid`, `KinematicRigid` oscillating,
/// and tearable `ClothSheetComp` under strong `Wind` + `Vortex`), plus `RadialExplosion`
/// and `GravityZone` force fields and an angled static SDF ramp collider.
pub fn preset_mpm_stress_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "Unified MPM Stress Lab (All Materials + Tearable Cloth + Force Fields)".to_string(),
        default_res: 0.14,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.08, 0.11, 0.19],
    });

    // 1. Wide Static Stone Arena Floor
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StoneArenaFloor".into(),
            tags: vec!["static".into(), "floor".into()],
            transform: Transform {
                pos: [0.0, -0.22, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [4.2, 0.20, 3.2],
                    radius: 0.05,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.16),
                splat_scale: 0.92,
                anisotropy: 0.22,
                jitter: 0.15,
            }),
            material: Some(PixelMaterialComp {
                color: [78, 92, 122],
                color_alt: Some([64, 76, 102]),
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                color_noise: 0.07,
                outline_group_id: 1,
                roughness: 0.72,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 2. Angled Static SDF Ramp Collider (under Elastic Jelly bay)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "AngledStaticRamp".into(),
            tags: vec!["static".into(), "collider".into(), "ramp".into()],
            transform: Transform {
                pos: [-2.35, 0.35, 0.95],
                rot_deg: [0.0, 0.0, -24.0],
                scale: [1.0; 3],
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.85, 0.12, 0.80],
                    radius: 0.04,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.14),
                splat_scale: 0.92,
                anisotropy: 0.22,
                jitter: 0.12,
            }),
            material: Some(PixelMaterialComp {
                color: [118, 130, 158],
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                color_noise: 0.05,
                outline_group_id: 2,
                roughness: 0.62,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 3. Bay 1 — Elastic Jelly Block (drops onto AngledStaticRamp)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ElasticJellyBay".into(),
            tags: vec!["mpm".into(), "elastic".into()],
            transform: Transform {
                pos: [-2.45, 1.38, 0.95],
                rot_deg: [0.0, 12.0, 0.0],
                scale: [1.0; 3],
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.36, 0.36, 0.36],
                    radius: 0.06,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.92,
                anisotropy: 0.28,
                jitter: 0.18,
            }),
            material: Some(PixelMaterialComp {
                color: [246, 117, 155],
                ramp_id: 5,
                footprint: FootprintShape::HardDisc,
                opacity: 0.98,
                color_noise: 0.06,
                outline_group_id: 3,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                youngs_modulus: 950.0,
                poissons_ratio: 0.30,
                density: 1.0,
                fill_interior: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 4. Bay 2 — Weakly-Compressible Fluid Volume (ParticleVolumeComp)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "FluidSplashBay".into(),
            tags: vec!["mpm".into(), "fluid".into()],
            transform: Transform {
                pos: [-0.85, 0.72, 1.05],
                ..Default::default()
            },
            particle_volume: Some(ParticleVolumeComp {
                half_extents: [0.62, 0.30, 0.48],
                count: 480,
                radius: 0.09,
                seed: 77,
            }),
            material: Some(PixelMaterialComp {
                color: [44, 232, 245],
                color_alt: Some([0, 153, 219]),
                ramp_id: 3,
                footprint: FootprintShape::HardDisc,
                opacity: 0.95,
                outline_group_id: 4,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Fluid,
                youngs_modulus: 650.0,
                poissons_ratio: 0.32,
                density: 1.0,
                fill_interior: false,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 5. Bay 3 — Drucker-Prager Granular Sand Mound
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SandMoundBay".into(),
            tags: vec!["mpm".into(), "sand".into()],
            transform: Transform {
                pos: [0.75, 1.12, 1.05],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.42 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.88,
                anisotropy: 0.45,
                jitter: 0.25,
            }),
            material: Some(PixelMaterialComp {
                color: [254, 174, 52],
                ramp_id: 6,
                footprint: FootprintShape::Chip,
                opacity: 0.98,
                color_noise: 0.12,
                outline_group_id: 5,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Sand,
                youngs_modulus: 1400.0,
                poissons_ratio: 0.25,
                density: 1.5,
                friction_angle_deg: 36.0,
                fill_interior: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 6. Bay 4 — Stomakhin Brittle Snowball
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowBallBay".into(),
            tags: vec!["mpm".into(), "snow".into(), "destructible".into()],
            transform: Transform {
                pos: [2.35, 1.38, 0.95],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.40 },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.90,
                anisotropy: 0.40,
                jitter: 0.22,
            }),
            material: Some(PixelMaterialComp {
                color: [232, 240, 250],
                ramp_id: 0,
                footprint: FootprintShape::Chip,
                opacity: 0.98,
                color_noise: 0.06,
                outline_group_id: 6,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Snow,
                youngs_modulus: 1200.0,
                poissons_ratio: 0.22,
                density: 0.9,
                yield_compress: 0.025,
                yield_stretch: 0.0075,
                fill_interior: true,
                initial_velocity: [-1.1, -0.4, 0.0],
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 7. Bay 5 — Dynamic Rigid Crate (Shape-Matching Rigid Body)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "DynamicRigidCrateBay".into(),
            tags: vec!["mpm".into(), "rigid".into(), "dynamic".into()],
            transform: Transform {
                pos: [-0.85, 1.45, -0.75],
                rot_deg: [12.0, 20.0, 8.0],
                scale: [1.0; 3],
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.34, 0.34, 0.34],
                    radius: 0.04,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.92,
                anisotropy: 0.24,
                jitter: 0.14,
            }),
            material: Some(PixelMaterialComp {
                color: [184, 111, 80],
                ramp_id: 4,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                color_noise: 0.08,
                outline_group_id: 7,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::DynamicRigid,
                youngs_modulus: 1600.0,
                poissons_ratio: 0.25,
                density: 1.4,
                fill_interior: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 8. Bay 6 — Kinematic Oscillating Rigid Sweeper
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "KinematicOscillatorBay".into(),
            tags: vec!["mpm".into(), "rigid".into(), "kinematic".into()],
            transform: Transform {
                pos: [0.65, 0.38, -0.85],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.22, 0.26, 0.52],
                    radius: 0.04,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.92,
                anisotropy: 0.24,
                jitter: 0.10,
            }),
            material: Some(PixelMaterialComp {
                color: [192, 203, 220],
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                color_noise: 0.04,
                outline_group_id: 8,
                metallic: 0.55,
                roughness: 0.32,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::KinematicRigid,
                density: 3.0,
                fill_interior: true,
                kinematic_osc_amp: [0.95, 0.0, 0.0],
                kinematic_osc_freq: 2.6,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 9. Bay 7a — High-Stretch Tearable Cloth Sheet (TopCorners under Vortex)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "TearableClothBanner".into(),
            tags: vec!["mpm".into(), "cloth".into(), "tearable".into()],
            transform: Transform {
                pos: [2.10, 1.95, -0.95],
                ..Default::default()
            },
            cloth: Some(ClothSheetComp {
                cols: 10,
                rows: 8,
                spacing: 0.11,
                pin_mode: ClothPinMode::TopCorners,
                stretch_stiffness: 0.85,
                bend_stiffness: 0.22,
                tear_stretch_ratio: 1.25,
            }),
            material: Some(PixelMaterialComp {
                color: [228, 59, 68],
                ramp_id: 7,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                outline_group_id: 9,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Cloth,
                density: 0.65,
                fill_interior: false,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 10. Bay 7b — Tearable Cloth Flag (LeftEdge under strong Wind)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "TearableClothFlag".into(),
            tags: vec!["mpm".into(), "cloth".into(), "tearable".into()],
            transform: Transform {
                pos: [-2.20, 1.95, -0.95],
                ..Default::default()
            },
            cloth: Some(ClothSheetComp {
                cols: 10,
                rows: 7,
                spacing: 0.11,
                pin_mode: ClothPinMode::LeftEdge,
                stretch_stiffness: 0.86,
                bend_stiffness: 0.22,
                tear_stretch_ratio: 1.30,
            }),
            material: Some(PixelMaterialComp {
                color: [112, 224, 138],
                ramp_id: 1,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                outline_group_id: 10,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Cloth,
                density: 0.65,
                fill_interior: false,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 11. ForceField Bay A — Vortex Field (swirls TearableClothBanner + nearby particles)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VortexForceField".into(),
            tags: vec!["field".into(), "vortex".into()],
            transform: Transform {
                pos: [2.05, 1.45, -0.85],
                ..Default::default()
            },
            force_field: Some(ForceFieldComp {
                kind: ForceFieldKind::Vortex,
                strength: 22.0,
                radius: 2.6,
                direction: [0.0, 1.0, 0.0],
                enabled: true,
            }),
            ..Default::default()
        },
    );

    // 12. ForceField Bay B — Radial Explosion Field (disperses SandMoundBay)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "RadialExplosionField".into(),
            tags: vec!["field".into(), "explosion".into()],
            transform: Transform {
                pos: [0.75, 0.55, 1.05],
                ..Default::default()
            },
            force_field: Some(ForceFieldComp {
                kind: ForceFieldKind::RadialExplosion,
                strength: 16.0,
                radius: 2.0,
                direction: [0.0, 1.0, 0.0],
                enabled: true,
            }),
            ..Default::default()
        },
    );

    // 13. ForceField Bay C — Gravity Zone (upward counter-gravity over FluidSplashBay)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "GravityZoneField".into(),
            tags: vec!["field".into(), "gravity_zone".into()],
            transform: Transform {
                pos: [-0.85, 0.90, 1.05],
                ..Default::default()
            },
            force_field: Some(ForceFieldComp {
                kind: ForceFieldKind::GravityZone,
                strength: 6.5,
                radius: 2.2,
                direction: [0.0, 1.0, 0.0],
                enabled: true,
            }),
            ..Default::default()
        },
    );

    // 14. ForceField Bay D — Strong Wind Field (stretches TearableClothFlag)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StrongWindField".into(),
            tags: vec!["field".into(), "wind".into()],
            transform: Transform {
                pos: [-2.10, 1.85, -0.95],
                ..Default::default()
            },
            force_field: Some(ForceFieldComp {
                kind: ForceFieldKind::Wind,
                strength: 26.0,
                radius: 2.8,
                direction: [0.95, 0.15, 0.25],
                enabled: true,
            }),
            ..Default::default()
        },
    );

    // 15. Lighting (Directional Sun + Sky + Accent Point Light)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabSunLight".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [3.2, 5.2, 2.8],
                rot_deg: [-44.0, 36.0, 0.0],
                scale: [1.0; 3],
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.96, 0.90],
                intensity: 1.0,
                ambient: 0.34,
                enabled: true,
                cast_shadows: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabSkyLight".into(),
            tags: vec!["light".into(), "sky".into()],
            sky_light: Some(SkyLightComp {
                zenith_color: [0.16, 0.24, 0.44],
                horizon_color: [0.34, 0.42, 0.58],
                ground_color: [0.09, 0.10, 0.16],
                intensity: 0.85,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabAccentLight".into(),
            tags: vec!["light".into(), "point".into()],
            transform: Transform {
                pos: [-2.6, 2.6, 2.2],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [1.0, 0.82, 0.54],
                intensity: 3.2,
                radius: 8.0,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 16. Primary Framed Camera
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: [7.2, 6.2, 7.2],
                rot_deg: [-33.0, 45.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Orthographic,
                fov_y_deg: 38.0,
                ortho_half_height: 3.8,
                near: 0.1,
                far: 160.0,
                focus_distance: 11.8,
                is_primary: true,
                ..Default::default()

            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}
