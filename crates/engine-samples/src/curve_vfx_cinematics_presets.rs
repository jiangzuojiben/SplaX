use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_anim::{
    AnimClip, AnimParamValue, AnimPlayerComp, AnimState, AnimStateMachine, BoneDef, BoneTrack,
    Easing as AnimEasing, Keyframe, SkeletonComp, SkeletonRig,
};
use engine_cinematics::{
    AudioImpulseEvent, CameraAimMode, CameraBlendDef, CameraBodyMode, CameraBrainComp,
    CameraCutSegment, CameraLensDef, CameraNoiseProfile, LightingStyleKey, SequenceAsset,
    SequenceEventMarker, SequenceLoopMode, SequenceTrack, SequencerComp, SkeletalAnimSegment,
    SpringArmConfig, SubSequenceSegment, TrackBinding, TransformKey, VfxImpulseEvent,
    VirtualCameraComp,
};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::FootprintShape;
use engine_curve::{
    ColorGradient, ControlPoint, Curve1D, CurveKind, Easing, FrameMode, GradientStop, Spline3D,
    SplineComp, SplineFollowerComp, SplineLoopMode, SplineSweepComp, SweepProfile,
};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, PointLightComp, SkyLightComp, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::{TerrainComp, TerrainGenConfig};
use engine_vfx::{
    AppearanceDef, BurstDef, EmissionDef, EmitterShape, KinematicsDef, PaletteAlignMode,
    RibbonRenderMode, RibbonTrailComp, SimulationSpace, SubEmitterDef, SubEmitterTrigger,
    SurfaceMaterialComp, VfxEmitterComp, VfxLayerDef, VfxRecipeAsset, VfxShadingMode,
};
use std::collections::BTreeMap;

fn make_spline_comp(
    spline: Spline3D,
    gizmo_color: [u8; 4],
    show_width_ribbon: bool,
) -> SplineComp {
    let mut comp = SplineComp::from_spline(spline);
    comp.gizmo_color = gizmo_color;
    comp.show_width_ribbon = show_width_ribbon;
    comp
}

/// Showcase & integration-test lab for `engine-curve`:
/// - Compact `TerrainComp` + road guide `SplineComp` for `SplineApplyToTerrain`
/// - 4 parametric ring-sweep splines covering ALL 4 `SweepProfile` variants:
///   `Circle`, `RoundedRect`, `Ribbon`, and `Polygon2D`
/// - 3 `SplineFollowerComp` actors covering `Loop`, `PingPong` (with banking), and `Once`
///   (reverse/negative speed with banking)
pub fn preset_curve_spline_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX Curve & Spline Lab".to_string(),
        default_res: 0.10,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.06, 0.08, 0.14],
    });

    // 1. Compact terrain ground slab so `SplineApplyToTerrain` can stamp roads/rivers directly
    let mut terrain = TerrainComp::default();
    terrain.config = TerrainGenConfig {
        seed: 4041,
        grid_x: 32,
        grid_z: 32,
        cell_size: 0.34,
        chunk_size: 16,
        amplitude: 0.45,
        water_level: Some(-0.28),
        ..Default::default()
    };
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabTerrain".into(),
            tags: vec!["terrain".into(), "ground".into()],
            transform: Transform {
                pos: [0.0, -0.35, 0.0],
                ..Default::default()
            },
            terrain: Some(terrain),
            ..Default::default()
        },
    );

    // 2. Spline #1 — SweepProfile::Circle (closed CatmullRom loop on the west side)
    let mut circle_spline = Spline3D {
        kind: CurveKind::CatmullRom,
        closed: true,
        frame_mode: FrameMode::ParallelTransport,
        resolution_per_seg: 16,
        points: vec![
            ControlPoint::at([-4.2, 0.95, -0.8])
                .with_radius(0.18)
                .with_width(0.8),
            ControlPoint::at([-2.9, 1.35, -2.1])
                .with_radius(0.20)
                .with_width(0.8)
                .with_bank(15.0),
            ControlPoint::at([-1.6, 0.95, -0.8])
                .with_radius(0.18)
                .with_width(0.8),
            ControlPoint::at([-2.9, 1.25, 0.5])
                .with_radius(0.22)
                .with_width(0.8)
                .with_bank(-15.0),
        ],
    };
    circle_spline.sanitize();
    let circle_spline_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SplineCircleLoop".into(),
            tags: vec!["spline".into(), "sweep".into(), "profile_circle".into()],
            spline: Some(make_spline_comp(
                circle_spline,
                [86, 224, 132, 235],
                true,
            )),
            spline_sweep: Some(SplineSweepComp {
                profile: SweepProfile::Circle,
                spline_entity_id: None,
                ring_step: 0.14,
                radial_segments: 12,
                cap_ends: true,
                enabled: true,
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [68, 198, 108],
                ramp_id: 1,
                footprint: FootprintShape::HardDisc,
                roughness: 0.58,
                outline_group_id: 10,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 3. Spline #2 — SweepProfile::RoundedRect (banked CubicBezier bridge beam across the center)
    let mut rect_spline = Spline3D {
        kind: CurveKind::CubicBezier,
        closed: false,
        frame_mode: FrameMode::ParallelTransport,
        resolution_per_seg: 18,
        points: vec![
            ControlPoint::at([-3.8, 0.75, 1.35])
                .with_radius(0.18)
                .with_width(1.15)
                .with_bank(0.0),
            ControlPoint::at([-1.25, 1.45, 1.85])
                .with_radius(0.18)
                .with_width(1.25)
                .with_bank(28.0),
            ControlPoint::at([1.25, 1.45, 0.95])
                .with_radius(0.18)
                .with_width(1.25)
                .with_bank(-28.0),
            ControlPoint::at([3.8, 0.75, 1.45])
                .with_radius(0.18)
                .with_width(1.15)
                .with_bank(0.0),
        ],
    };
    rect_spline.sanitize();
    let rect_spline_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SplineRoundedRectBeam".into(),
            tags: vec![
                "spline".into(),
                "sweep".into(),
                "profile_rounded_rect".into(),
            ],
            spline: Some(make_spline_comp(
                rect_spline,
                [248, 184, 82, 235],
                true,
            )),
            spline_sweep: Some(SplineSweepComp {
                profile: SweepProfile::RoundedRect {
                    aspect: 1.85,
                    corner_radius: 0.22,
                },
                spline_entity_id: None,
                ring_step: 0.14,
                radial_segments: 12,
                cap_ends: true,
                enabled: true,
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [214, 148, 72],
                ramp_id: 6,
                footprint: FootprintShape::Square,
                roughness: 0.70,
                outline_group_id: 11,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 4. Spline #3 — SweepProfile::Ribbon (elevated banked ribbon track along the back)
    let mut ribbon_spline = Spline3D {
        kind: CurveKind::CatmullRom,
        closed: false,
        frame_mode: FrameMode::ParallelTransport,
        resolution_per_seg: 18,
        points: vec![
            ControlPoint::at([-3.2, 1.85, -2.6])
                .with_radius(0.14)
                .with_width(1.25)
                .with_bank(24.0),
            ControlPoint::at([-1.0, 2.25, -2.1])
                .with_radius(0.14)
                .with_width(1.30)
                .with_bank(32.0),
            ControlPoint::at([1.1, 2.20, -2.8])
                .with_radius(0.14)
                .with_width(1.30)
                .with_bank(-30.0),
            ControlPoint::at([3.2, 1.85, -2.3])
                .with_radius(0.14)
                .with_width(1.25)
                .with_bank(-20.0),
        ],
    };
    ribbon_spline.sanitize();
    let ribbon_spline_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SplineRibbonBanner".into(),
            tags: vec!["spline".into(), "sweep".into(), "profile_ribbon".into()],
            spline: Some(make_spline_comp(
                ribbon_spline,
                [78, 220, 255, 235],
                true,
            )),
            spline_sweep: Some(SplineSweepComp {
                profile: SweepProfile::Ribbon { thickness: 0.14 },
                spline_entity_id: None,
                ring_step: 0.14,
                radial_segments: 12,
                cap_ends: true,
                enabled: true,
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [72, 206, 248],
                ramp_id: 3,
                footprint: FootprintShape::HardDisc,
                roughness: 0.42,
                outline_group_id: 12,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 5. Spline #4 — SweepProfile::Polygon2D (hexagonal pillar arch on the east side)
    let mut poly_spline = Spline3D {
        kind: CurveKind::CatmullRom,
        closed: false,
        frame_mode: FrameMode::ParallelTransport,
        resolution_per_seg: 16,
        points: vec![
            ControlPoint::at([1.6, 0.35, -1.0]).with_radius(0.26).with_width(0.8),
            ControlPoint::at([2.1, 1.85, -1.0]).with_radius(0.24).with_width(0.8),
            ControlPoint::at([2.9, 2.35, -1.0]).with_radius(0.22).with_width(0.8),
            ControlPoint::at([3.7, 1.85, -1.0]).with_radius(0.24).with_width(0.8),
            ControlPoint::at([4.2, 0.35, -1.0]).with_radius(0.26).with_width(0.8),
        ],
    };
    poly_spline.sanitize();
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SplinePolygonHexRail".into(),
            tags: vec!["spline".into(), "sweep".into(), "profile_polygon2d".into()],
            spline: Some(make_spline_comp(
                poly_spline,
                [242, 98, 108, 235],
                true,
            )),
            spline_sweep: Some(SplineSweepComp {
                profile: SweepProfile::Polygon2D {
                    verts: vec![
                        [1.0, 0.0],
                        [0.5, 0.866],
                        [-0.5, 0.866],
                        [-1.0, 0.0],
                        [-0.5, -0.866],
                        [0.5, -0.866],
                    ],
                },
                spline_entity_id: None,
                ring_step: 0.14,
                radial_segments: 12,
                cap_ends: true,
                enabled: true,
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [230, 86, 98],
                ramp_id: 7,
                footprint: FootprintShape::Square,
                roughness: 0.62,
                outline_group_id: 13,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 6. Road guide spline over `LabTerrain` so `EngineCommand::SplineApplyToTerrain` can stamp a road
    let mut road_spline = Spline3D {
        kind: CurveKind::CatmullRom,
        closed: false,
        frame_mode: FrameMode::FixedUp,
        resolution_per_seg: 16,
        points: vec![
            ControlPoint::at([-3.6, 0.15, 3.0]).with_radius(0.25).with_width(1.35),
            ControlPoint::at([-1.2, 0.15, 2.5]).with_radius(0.25).with_width(1.35),
            ControlPoint::at([1.2, 0.15, 3.2]).with_radius(0.25).with_width(1.35),
            ControlPoint::at([3.6, 0.15, 2.7]).with_radius(0.25).with_width(1.35),
        ],
    };
    road_spline.sanitize();
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "TerrainRoadSpline".into(),
            tags: vec!["spline".into(), "terrain_road".into()],
            spline: Some(make_spline_comp(
                road_spline,
                [228, 206, 152, 235],
                true,
            )),
            ..Default::default()
        },
    );

    // 7. Three `SplineFollowerComp` actors with visible SDF markers:
    //    (a) Loop on closed circle pipe
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "FollowerLoopOrb".into(),
            tags: vec!["follower".into(), "loop_mode".into()],
            transform: Transform {
                pos: [-4.2, 1.30, -0.8],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.28 },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [255, 220, 74],
                roughness: 0.28,
                metallic: 0.45,
                emissive_intensity: 1.2,
                outline_group_id: 20,
                ..Default::default()
            }),
            spline_follower: Some(SplineFollowerComp {
                spline_entity_id: circle_spline_id.0,
                speed: 4.5,
                loop_mode: SplineLoopMode::Loop,
                orient_to_tangent: true,
                apply_bank: false,
                offset: [0.0, 0.34, 0.0],
                start_distance: 0.0,
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    //    (b) PingPong with `apply_bank: true` on banked RoundedRect bridge beam
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "FollowerPingPongCart".into(),
            tags: vec!["follower".into(), "ping_pong_mode".into()],
            transform: Transform {
                pos: [-3.4, 1.15, 1.4],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.30, 0.22, 0.42],
                    radius: 0.06,
                },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [255, 148, 56],
                roughness: 0.35,
                emissive_intensity: 0.9,
                outline_group_id: 21,
                ..Default::default()
            }),
            spline_follower: Some(SplineFollowerComp {
                spline_entity_id: rect_spline_id.0,
                speed: 5.2,
                loop_mode: SplineLoopMode::PingPong,
                orient_to_tangent: true,
                apply_bank: true,
                offset: [0.0, 0.32, 0.0],
                start_distance: 0.4,
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    //    (c) Once with reverse/negative speed & `apply_bank: true` on elevated Ribbon track
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "FollowerOnceReverseShuttle".into(),
            tags: vec!["follower".into(), "once_mode".into()],
            transform: Transform {
                pos: [1.5, 2.50, -2.5],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.22,
                    half_height: 0.28,
                },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [216, 108, 255],
                roughness: 0.32,
                emissive_intensity: 1.1,
                outline_group_id: 22,
                ..Default::default()
            }),
            spline_follower: Some(SplineFollowerComp {
                spline_entity_id: ribbon_spline_id.0,
                speed: -4.2,
                loop_mode: SplineLoopMode::Once,
                orient_to_tangent: true,
                apply_bank: true,
                offset: [0.0, 0.30, 0.0],
                start_distance: 4.4,
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 8. Lighting & primary framed camera
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabSun".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [6.0, 9.5, 5.0],
                rot_deg: [-44.0, 34.0, 0.0],
                scale: [1.0; 3],
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.95, 0.88],
                intensity: 2.3,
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
                zenith_color: [0.36, 0.54, 0.88],
                horizon_color: [0.28, 0.38, 0.56],
                ground_color: [0.16, 0.18, 0.24],
                intensity: 0.55,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabAccentLight".into(),
            tags: vec!["light".into()],
            transform: Transform {
                pos: [0.0, 3.2, 1.5],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [1.0, 0.82, 0.54],
                intensity: 2.4,
                radius: 8.5,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: [0.0, 5.4, 9.8],
                rot_deg: [-25.0, 0.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Perspective,
                fov_y_deg: 44.0,
                ortho_half_height: 5.5,
                near: 0.1,
                far: 150.0,
                focus_distance: 10.5,
                is_primary: true,
                ..Default::default()

            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}

/// Self-contained showcase & integration-test lab for `engine-vfx`:
/// - Multi-layer `VfxEmitterComp`s with inline recipes exercising `World` vs `Local` simulation space,
///   `OnBirth` and `OnDeath` sub-emitters, all `PaletteAlignMode` variants, and `auto_play` true/false
/// - Two continuously sweeping spline-driven entities with `RibbonTrailComp` (`OpaquePixelSlash` and
///   `VolumetricGlow`)
/// - 4 colored test pads tagged with `SurfaceMaterialComp` (`metal`, `stone`, `wood`, `water`)
pub fn preset_vfx_contact_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX VFX & Contact Lab".to_string(),
        default_res: 0.10,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.05, 0.06, 0.11],
    });

    // 1. Arena Floor
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VfxLabFloor".into(),
            tags: vec!["static".into(), "floor".into()],
            transform: Transform {
                pos: [0.0, -0.25, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [5.2, 0.25, 3.8],
                    radius: 0.04,
                },
                op: CsgOp::Union,
                res_override: Some(0.14),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [62, 68, 84],
                ramp_id: 2,
                footprint: FootprintShape::Square,
                roughness: 0.84,
                surface_material: Some("stone".into()),
                outline_group_id: 1,
                ..Default::default()
            }),
            surface_material: Some(SurfaceMaterialComp {
                material: "stone".into(),
            }),
            ..Default::default()
        },
    );

    // 2. Four colored Material Contact test pads (`metal`, `stone`, `wood`, `water`)
    let pads: [(&str, [f32; 3], [u8; 3], f32, f32, &str, u16); 4] = [
        ("PadMetal", [-3.0, 0.08, 1.55], [186, 198, 214], 0.90, 0.26, "metal", 10),
        ("PadStone", [-1.0, 0.08, 1.55], [126, 132, 144], 0.05, 0.84, "stone", 11),
        ("PadWood", [1.0, 0.08, 1.55], [168, 114, 68], 0.0, 0.72, "wood", 12),
        ("PadWater", [3.0, 0.08, 1.55], [64, 184, 240], 0.05, 0.14, "water", 13),
    ];
    for (name, pos, color, metallic, roughness, surf, outline_id) in pads {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: name.into(),
                tags: vec!["contact_pad".into(), surf.into()],
                transform: Transform {
                    pos,
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::RoundBox {
                        half_extents: [0.78, 0.08, 0.78],
                        radius: 0.03,
                    },
                    op: CsgOp::Union,
                    res_override: Some(0.10),
                    ..Default::default()
                }),
                material: Some(PixelMaterialComp {
                    color,
                    metallic,
                    roughness,
                    footprint: FootprintShape::Square,
                    surface_material: Some(surf.into()),
                    outline_group_id: outline_id,
                    ..Default::default()
                }),
                surface_material: Some(SurfaceMaterialComp {
                    material: surf.into(),
                }),
                ..Default::default()
            },
        );
    }

    // 3. Multi-layer World-space VFX emitter (`auto_play: true`) with `OnBirth` & `OnDeath` sub-emitters
    let world_sub_recipe = VfxRecipeAsset {
        name: "lab_world_sub_emitters".into(),
        description: "Multi-layer World-space emitter testing OnBirth + OnDeath sub-emitters and palette alignment".into(),
        layers: vec![
            VfxLayerDef {
                name: "WorldCoreBurst".into(),
                shape: EmitterShape::Cone {
                    angle_deg: 38.0,
                    radius: 0.12,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 4,
                        count_max: 6,
                        cycles: 1,
                        interval: 0.1,
                    }],
                    rate_over_time: 8.0,
                    duration: 0.9,
                    looping: true,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.18, 0.26],
                    speed_range: [1.8, 3.2],
                    gravity_mult: 0.65,
                    drag: 0.5,
                    collide_world: true,
                    bounce: 0.45,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.12,
                    size_over_life: Curve1D::fade_out(),
                    stretch_by_velocity: 0.10,
                    color_over_life: ColorGradient {
                        stops: vec![
                            GradientStop::new(0.0, [255, 248, 196, 255]),
                            GradientStop::new(0.5, [255, 162, 54, 255]),
                            GradientStop::new(1.0, [210, 56, 28, 0]),
                        ],
                        ..Default::default()
                    },
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::VolumetricGlow,
                    emissive_intensity: 2.4,
                    palette_align: PaletteAlignMode::SnapToActivePalette,
                    outline_group_id: 241,
                },
                sub_emitters: vec![
                    SubEmitterDef {
                        trigger: SubEmitterTrigger::OnBirth,
                        recipe_uri: "metal_sparks".into(),
                        inherit_velocity: 0.25,
                        probability: 0.5,
                    },
                    SubEmitterDef {
                        trigger: SubEmitterTrigger::OnDeath,
                        recipe_uri: "dust_puff".into(),
                        inherit_velocity: 0.1,
                        probability: 1.0,
                    },
                ],
            },
            VfxLayerDef {
                name: "WorldRampEmbers".into(),
                shape: EmitterShape::Sphere {
                    radius: 0.28,
                    shell_only: false,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 6,
                        count_max: 8,
                        cycles: 1,
                        interval: 0.1,
                    }],
                    rate_over_time: 12.0,
                    duration: 1.2,
                    looping: true,
                    space: SimulationSpace::World,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.45, 0.85],
                    speed_range: [0.8, 1.8],
                    gravity_mult: -0.35,
                    drag: 0.7,
                    curl_noise_strength: 0.8,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.10,
                    size_over_life: Curve1D::bell(1.25),
                    color_over_life: ColorGradient::two_tone(
                        [255, 224, 96, 255],
                        [224, 72, 32, 0],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::Square,
                    shading: VfxShadingMode::OpaqueUnlit,
                    emissive_intensity: 1.6,
                    palette_align: PaletteAlignMode::LockColorRamp { ramp_id: 6 },
                    outline_group_id: 242,
                    ..Default::default()
                },
                sub_emitters: Vec::new(),
            },
        ],
    };

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "EmitterWorldSubEmitters".into(),
            tags: vec!["vfx".into(), "world_space".into()],
            transform: Transform {
                pos: [-2.4, 0.35, -1.25],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 0.36,
                    half_height: 0.35,
                },
                op: CsgOp::Union,
                res_override: Some(0.09),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [84, 76, 94],
                metallic: 0.75,
                roughness: 0.40,
                outline_group_id: 20,
                ..Default::default()
            }),
            vfx_emitter: Some(VfxEmitterComp {
                recipe_uri: "lab_world_sub_emitters".into(),
                inline_recipe: Some(world_sub_recipe),
                auto_play: true,
                enabled: true,
                scale: 1.15,
                local_offset: [0.0, 0.42, 0.0],
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 4. Multi-layer Local-space VFX emitter (`auto_play: true`) testing `SceneQuantize` & `SnapToActivePalette`
    let local_orbit_recipe = VfxRecipeAsset {
        name: "lab_local_aura".into(),
        description: "Multi-layer Local-space arcane emitter with curl swirl + scene quantize".into(),
        layers: vec![
            VfxLayerDef {
                name: "LocalAuraSwirl".into(),
                shape: EmitterShape::Sphere {
                    radius: 0.34,
                    shell_only: true,
                },
                emission: EmissionDef {
                    bursts: vec![BurstDef {
                        time: 0.0,
                        count_min: 10,
                        count_max: 14,
                        cycles: 1,
                        interval: 0.1,
                    }],
                    rate_over_time: 18.0,
                    duration: 1.2,
                    looping: true,
                    space: SimulationSpace::Local,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.45, 0.90],
                    speed_range: [0.5, 1.4],
                    gravity_mult: -0.25,
                    drag: 0.85,
                    curl_noise_strength: 1.2,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.13,
                    size_over_life: Curve1D::bell(1.3),
                    color_over_life: ColorGradient {
                        stops: vec![
                            GradientStop::new(0.0, [214, 248, 255, 255]),
                            GradientStop::new(0.5, [76, 198, 255, 235]),
                            GradientStop::new(1.0, [74, 88, 224, 0]),
                        ],
                        ..Default::default()
                    },
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::SoftGaussian,
                    shading: VfxShadingMode::VolumetricGlow,
                    emissive_intensity: 2.2,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 243,
                    ..Default::default()
                },
                sub_emitters: Vec::new(),
            },
            VfxLayerDef {
                name: "LocalSparkRing".into(),
                shape: EmitterShape::Box {
                    half_extents: [0.28, 0.12, 0.28],
                },
                emission: EmissionDef {
                    bursts: Vec::new(),
                    rate_over_time: 12.0,
                    duration: 1.0,
                    looping: true,
                    space: SimulationSpace::Local,
                },
                kinematics: KinematicsDef {
                    lifetime_range: [0.35, 0.70],
                    speed_range: [0.6, 1.6],
                    gravity_mult: 0.2,
                    drag: 1.1,
                    ..Default::default()
                },
                appearance: AppearanceDef {
                    base_size: 0.09,
                    size_over_life: Curve1D::fade_out(),
                    color_over_life: ColorGradient::two_tone(
                        [180, 255, 210, 255],
                        [62, 188, 140, 0],
                    ),
                    alpha_over_life: Curve1D::fade_out(),
                    footprint: FootprintShape::HardDisc,
                    shading: VfxShadingMode::OpaqueLit,
                    emissive_intensity: 0.0,
                    palette_align: PaletteAlignMode::SnapToActivePalette,
                    outline_group_id: 244,
                    ..Default::default()
                },
                sub_emitters: Vec::new(),
            },
        ],
    };

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "EmitterLocalOrbit".into(),
            tags: vec!["vfx".into(), "local_space".into()],
            transform: Transform {
                pos: [0.0, 0.42, -1.35],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.32 },
                op: CsgOp::Union,
                res_override: Some(0.09),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [76, 198, 255],
                metallic: 0.35,
                roughness: 0.25,
                emissive_intensity: 0.9,
                outline_group_id: 21,
                ..Default::default()
            }),
            vfx_emitter: Some(VfxEmitterComp {
                recipe_uri: "lab_local_aura".into(),
                inline_recipe: Some(local_orbit_recipe),
                auto_play: true,
                enabled: true,
                scale: 1.1,
                local_offset: [0.0, 0.38, 0.0],
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 5. Standby VFX emitter (`auto_play: false`) using built-in preset `"fire_ember"`
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "EmitterManualStandby".into(),
            tags: vec!["vfx".into(), "manual_trigger".into()],
            transform: Transform {
                pos: [2.4, 0.35, -1.25],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 0.34,
                    half_height: 0.35,
                },
                op: CsgOp::Union,
                res_override: Some(0.09),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [164, 118, 68],
                metallic: 0.65,
                roughness: 0.42,
                outline_group_id: 22,
                ..Default::default()
            }),
            vfx_emitter: Some(VfxEmitterComp {
                recipe_uri: "fire_ember".into(),
                inline_recipe: None,
                auto_play: false,
                enabled: true,
                scale: 1.2,
                local_offset: [0.0, 0.42, 0.0],
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 6. Moving/sweeping ribbon-trail rail + 2 dual-track RibbonTrailComp entities
    //    (driven by SplineFollowerComp so they emit trails automatically with zero external scripts!)
    let mut sweep_rail = Spline3D::circle_xz(1.55, 1.15, 12);
    for (idx, pt) in sweep_rail.points.iter_mut().enumerate() {
        pt.pos[1] = 1.15 + ((idx as f32 * 0.55).sin() * 0.28);
        pt.bank_deg = if idx % 2 == 0 { 18.0 } else { -18.0 };
    }
    sweep_rail.sanitize();
    let sweep_rail_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SlashSweepRail".into(),
            tags: vec!["spline".into(), "ribbon_rail".into()],
            spline: Some(SplineComp::from_spline(sweep_rail)),
            ..Default::default()
        },
    );

    let mut pixel_slash_ribbon = RibbonTrailComp::default();
    pixel_slash_ribbon.render_mode = RibbonRenderMode::OpaquePixelSlash;
    pixel_slash_ribbon.lifetime_sec = 0.48;
    pixel_slash_ribbon.min_vertex_dist = 0.03;
    pixel_slash_ribbon.base_offset_local = [0.0, -0.22, 0.0];
    pixel_slash_ribbon.tip_offset_local = [0.0, 0.88, 0.0];
    pixel_slash_ribbon.thickness = 0.065;
    pixel_slash_ribbon.palette_align = PaletteAlignMode::SnapToActivePalette;
    pixel_slash_ribbon.subdivisions_per_seg = 4;

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "PixelSlashBlade".into(),
            tags: vec!["ribbon".into(), "opaque_slash".into()],
            transform: Transform {
                pos: [1.55, 1.15, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.06, 0.50, 0.03],
                },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [222, 232, 246],
                metallic: 0.92,
                roughness: 0.20,
                surface_material: Some("metal".into()),
                outline_group_id: 25,
                ..Default::default()
            }),
            surface_material: Some(SurfaceMaterialComp {
                material: "metal".into(),
            }),
            spline_follower: Some(SplineFollowerComp {
                spline_entity_id: sweep_rail_id.0,
                speed: 5.4,
                loop_mode: SplineLoopMode::Loop,
                orient_to_tangent: true,
                apply_bank: true,
                offset: [0.0, 0.0, 0.0],
                start_distance: 0.0,
                enabled: true,
                ..Default::default()
            }),
            ribbon_trail: Some(pixel_slash_ribbon),
            ..Default::default()
        },
    );

    let mut vol_glow_ribbon = RibbonTrailComp::default();
    vol_glow_ribbon.render_mode = RibbonRenderMode::VolumetricGlow;
    vol_glow_ribbon.lifetime_sec = 0.52;
    vol_glow_ribbon.min_vertex_dist = 0.03;
    vol_glow_ribbon.base_offset_local = [0.0, -0.18, 0.0];
    vol_glow_ribbon.tip_offset_local = [0.0, 0.62, 0.0];
    vol_glow_ribbon.thickness = 0.075;
    vol_glow_ribbon.emissive_intensity = 2.8;
    vol_glow_ribbon.palette_align = PaletteAlignMode::LockColorRamp { ramp_id: 3 };
    vol_glow_ribbon.color_over_life = ColorGradient {
        stops: vec![
            GradientStop::new(0.0, [255, 224, 255, 255]),
            GradientStop::new(0.45, [180, 92, 255, 235]),
            GradientStop::new(1.0, [68, 44, 180, 0]),
        ],
        ..Default::default()
    };

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VolumetricTrailOrb".into(),
            tags: vec!["ribbon".into(), "volumetric_trail".into()],
            transform: Transform {
                pos: [-1.55, 1.15, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.18 },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [204, 122, 255],
                roughness: 0.22,
                emissive_intensity: 1.6,
                outline_group_id: 26,
                ..Default::default()
            }),
            spline_follower: Some(SplineFollowerComp {
                spline_entity_id: sweep_rail_id.0,
                speed: 5.4,
                loop_mode: SplineLoopMode::Loop,
                orient_to_tangent: true,
                apply_bank: false,
                offset: [0.0, 0.15, 0.0],
                start_distance: 4.8,
                enabled: true,
                ..Default::default()
            }),
            ribbon_trail: Some(vol_glow_ribbon),
            ..Default::default()
        },
    );

    // 7. Lighting & framed camera
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VfxLabSun".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [5.0, 8.5, 4.5],
                rot_deg: [-42.0, 32.0, 0.0],
                scale: [1.0; 3],
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.94, 0.86],
                intensity: 2.2,
                cast_shadows: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VfxLabSky".into(),
            tags: vec!["light".into(), "sky".into()],
            sky_light: Some(SkyLightComp {
                zenith_color: [0.28, 0.38, 0.68],
                horizon_color: [0.20, 0.26, 0.42],
                ground_color: [0.12, 0.14, 0.20],
                intensity: 0.48,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VfxLabWarmLight".into(),
            tags: vec!["light".into()],
            transform: Transform {
                pos: [-2.4, 2.2, -0.4],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [1.0, 0.62, 0.28],
                intensity: 2.6,
                radius: 6.5,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: [0.0, 4.2, 7.6],
                rot_deg: [-26.0, 0.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Perspective,
                fov_y_deg: 44.0,
                ortho_half_height: 4.5,
                near: 0.1,
                far: 120.0,
                focus_distance: 8.2,
                is_primary: true,
                ..Default::default()

            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}

fn build_studio_hero_anim() -> (SkeletonComp, AnimPlayerComp) {
    let rig = SkeletonRig {
        name: "StudioHero_Rig".into(),
        bones: vec![
            BoneDef {
                name: "Root".into(),
                parent: None,
                rest_pos: [0.0; 3],
                rest_rot_deg: [0.0; 3],
                rest_scale: [1.0; 3],
                bound_entity_name: None,
                spring: None,
            },
            BoneDef {
                name: "Torso".into(),
                parent: Some(0),
                rest_pos: [0.0, 0.55, 0.0],
                rest_rot_deg: [0.0; 3],
                rest_scale: [1.0; 3],
                bound_entity_name: None,
                spring: None,
            },
        ],
        sockets: vec![],
        weight_zones: vec![],
    };

    let idle_clip = AnimClip {
        name: "Idle".into(),
        duration: 1.0,
        looping: true,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Torso".into(),
            keyframes: vec![
                Keyframe::pos(0.0, [0.0, 0.55, 0.0], AnimEasing::EaseInOut),
                Keyframe::pos(0.5, [0.0, 0.60, 0.0], AnimEasing::EaseInOut),
                Keyframe::pos(1.0, [0.0, 0.55, 0.0], AnimEasing::Linear),
            ],
        }],
        notifies: vec![],
    };

    let hero_pose_clip = AnimClip {
        name: "HeroPose".into(),
        duration: 1.2,
        looping: false,
        quantize_fps: None,
        tracks: vec![BoneTrack {
            bone_name: "Torso".into(),
            keyframes: vec![
                Keyframe::pos(0.0, [0.0, 0.55, 0.0], AnimEasing::EaseOut),
                Keyframe::pos(0.6, [0.0, 0.72, 0.0], AnimEasing::EaseInOut),
                Keyframe::pos(1.2, [0.0, 0.58, 0.0], AnimEasing::EaseOut),
            ],
        }],
        notifies: vec![],
    };

    let sm = AnimStateMachine {
        entry_state: "Idle".into(),
        states: vec![
            AnimState {
                name: "Idle".into(),
                clip_name: "Idle".into(),
                speed: 1.0,
                looping: Some(true),
            },
            AnimState {
                name: "HeroPose".into(),
                clip_name: "HeroPose".into(),
                speed: 1.0,
                looping: Some(false),
            },
        ],
        transitions: vec![],
        initial_params: BTreeMap::from([("Speed".into(), AnimParamValue::Float(0.0))]),
    };

    (
        SkeletonComp {
            rig,
            skinned: false,
            ..Default::default()
        },
        AnimPlayerComp {
            clips: vec![idle_clip, hero_pose_clip],
            state_machine: Some(sm),
            quantize_fps: Some(12.0),
            ..Default::default()
        },
    )
}

/// Showcase & integration-test lab for `engine-cinematics`:
/// - `CameraBrainComp` + 3 `VirtualCameraComp` rigs:
///   1. `VCam_WideEstablishing` (fixed wide establishing shot)
///   2. `VCam_DollyTrack` (`DollyOnSpline` paired with `CameraDollyRail`)
///   3. `VCam_OverShoulder` (`FollowTarget` + `SpringArmConfig` behind `OccluderWall` + `CameraNoiseProfile`)
/// - Articulated hero (`StudioHero` with `SkeletonComp` + `AnimPlayerComp` + visible SDF)
/// - `SequencerComp` with self-contained `inline_asset` featuring `CameraCutSegment`, `TransformKey`,
///   `LightingStyleKey`, `AudioImpulseEvent`, `VfxImpulseEvent`, and a nested `SubSequenceSegment`
pub fn preset_cinematics_studio_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX Cinematics Studio Lab".to_string(),
        default_res: 0.10,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.05, 0.06, 0.12],
    });

    // 1. Lighting (StudioSun is animated by the Sequencer's `LightingAndStyle` track!)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StudioSun".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [6.0, 9.0, 5.0],
                rot_deg: [-42.0, 34.0, 0.0],
                scale: [1.0; 3],
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.94, 0.86],
                intensity: 2.3,
                cast_shadows: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StudioSkyLight".into(),
            tags: vec!["light".into(), "sky".into()],
            sky_light: Some(SkyLightComp {
                zenith_color: [0.32, 0.46, 0.78],
                horizon_color: [0.24, 0.30, 0.48],
                ground_color: [0.14, 0.15, 0.22],
                intensity: 0.48,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StageKeyLight".into(),
            tags: vec!["light".into()],
            transform: Transform {
                pos: [-2.2, 3.2, 2.4],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [0.95, 0.86, 1.0],
                intensity: 2.4,
                radius: 8.0,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 2. Stage floor & SpringArm occluder wall
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StudioStageFloor".into(),
            tags: vec!["static".into(), "floor".into()],
            transform: Transform {
                pos: [0.0, -0.25, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [6.0, 0.25, 6.0],
                    radius: 0.04,
                },
                op: CsgOp::Union,
                res_override: Some(0.14),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [70, 76, 94],
                ramp_id: 2,
                footprint: FootprintShape::Square,
                roughness: 0.80,
                outline_group_id: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // Occluder wall positioned directly along the line from StudioHero to VCam_OverShoulder
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "OccluderWall".into(),
            tags: vec!["static".into(), "occluder".into()],
            transform: Transform {
                pos: [2.4, 1.35, 2.2],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.75, 1.60, 0.45],
                },
                op: CsgOp::Union,
                res_override: Some(0.11),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [122, 96, 80],
                ramp_id: 6,
                footprint: FootprintShape::Square,
                roughness: 0.74,
                outline_group_id: 2,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 3. Articulated hero actor (`SkeletonComp` + `AnimPlayerComp` + visible SDF)
    let (hero_skel, hero_anim) = build_studio_hero_anim();
    let hero_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StudioHero".into(),
            tags: vec!["hero".into(), "actor".into()],
            transform: Transform {
                pos: [0.0, 0.75, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.44,
                    half_height: 0.62,
                },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [228, 76, 66],
                metallic: 0.42,
                roughness: 0.34,
                emissive_intensity: 0.65,
                outline_group_id: 10,
                ..Default::default()
            }),
            skeleton: Some(hero_skel),
            anim_player: Some(hero_anim),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StudioHeroCrown".into(),
            tags: vec!["hero_prop".into()],
            parent: Some(hero_id),
            transform: Transform {
                pos: [0.0, 1.05, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.25 },
                op: CsgOp::Union,
                res_override: Some(0.08),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [255, 214, 78],
                metallic: 0.85,
                roughness: 0.20,
                emissive_intensity: 1.35,
                outline_group_id: 11,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 4. Camera Dolly Spline Rail
    let mut dolly_spline = Spline3D {
        kind: CurveKind::CatmullRom,
        closed: false,
        frame_mode: FrameMode::ParallelTransport,
        resolution_per_seg: 16,
        points: vec![
            ControlPoint::at([-4.2, 2.5, 4.8]).with_bank(0.0),
            ControlPoint::at([-0.8, 2.8, 5.5]).with_bank(-6.0),
            ControlPoint::at([2.6, 2.2, 4.4]).with_bank(4.0),
        ],
    };
    dolly_spline.sanitize();
    let dolly_rail_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CameraDollyRail".into(),
            tags: vec!["spline".into(), "camera_rail".into()],
            spline: Some(make_spline_comp(
                dolly_spline,
                [110, 210, 255, 235],
                false,
            )),
            ..Default::default()
        },
    );

    // 5. Three Virtual Cameras: Wide Establishing, Dolly-on-Spline, Over-the-Shoulder SpringArm
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VCam_WideEstablishing".into(),
            tags: vec!["vcam".into(), "wide".into()],
            transform: Transform {
                pos: [-4.6, 3.3, 6.2],
                ..Default::default()
            },
            virtual_camera: Some(VirtualCameraComp {
                priority: 15,
                enabled: true,
                player_index: 0,
                lens: CameraLensDef {
                    projection: ProjectionMode::Perspective,
                    fov_y_deg: 48.0,
                    ..Default::default()
                },
                body: CameraBodyMode::Fixed,
                aim: CameraAimMode::LookAtTarget {
                    target_entity: hero_id.0,
                    offset: [0.0, 0.55, 0.0],
                    dead_zone: [0.02, 0.02],
                    soft_zone: [0.22, 0.22],
                    damping: 14.0,
                },
                spring_arm: None,
                blend_in: CameraBlendDef {
                    duration: 0.45,
                    easing: Easing::EaseInOut,
                },
                noise: None,
            }),
            ..Default::default()
        },
    );

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VCam_DollyTrack".into(),
            tags: vec!["vcam".into(), "dolly".into()],
            transform: Transform {
                pos: [-1.0, 2.7, 5.4],
                ..Default::default()
            },
            virtual_camera: Some(VirtualCameraComp {
                priority: 10,
                enabled: true,
                player_index: 0,
                lens: CameraLensDef {
                    projection: ProjectionMode::Perspective,
                    fov_y_deg: 40.0,
                    roll_deg: -3.5,
                    ..Default::default()
                },
                body: CameraBodyMode::DollyOnSpline {
                    spline_entity: dolly_rail_id.0,
                    path_t: 0.45,
                    auto_dolly_target: None,
                    damping: 6.0,
                    apply_spline_bank: true,
                },
                aim: CameraAimMode::LookAtTarget {
                    target_entity: hero_id.0,
                    offset: [0.0, 0.60, 0.0],
                    dead_zone: [0.02, 0.02],
                    soft_zone: [0.20, 0.20],
                    damping: 16.0,
                },
                spring_arm: Some(SpringArmConfig::default()),
                blend_in: CameraBlendDef {
                    duration: 0.45,
                    easing: Easing::EaseInOut,
                },
                noise: Some(CameraNoiseProfile {
                    amplitude_pos: 0.14,
                    amplitude_roll_deg: 2.2,
                    frequency_hz: 13.0,
                }),
            }),
            ..Default::default()
        },
    );

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "VCam_OverShoulder".into(),
            tags: vec!["vcam".into(), "spring_arm".into()],
            transform: Transform {
                pos: [4.6, 1.65, 4.2],
                ..Default::default()
            },
            virtual_camera: Some(VirtualCameraComp {
                priority: 5,
                enabled: true,
                player_index: 0,
                lens: CameraLensDef {
                    projection: ProjectionMode::Perspective,
                    fov_y_deg: 38.0,
                    roll_deg: 0.0,
                    ..Default::default()
                },
                body: CameraBodyMode::FollowTarget {
                    target_entity: hero_id.0,
                    offset: [4.6, 0.90, 4.2],
                    damping: [0.0, 0.0, 0.0],
                    world_space_offset: true,
                },
                aim: CameraAimMode::LookAtTarget {
                    target_entity: hero_id.0,
                    offset: [0.0, 0.55, 0.0],
                    dead_zone: [0.0, 0.0],
                    soft_zone: [0.18, 0.18],
                    damping: 20.0,
                },
                spring_arm: Some(SpringArmConfig {
                    enabled: true,
                    probe_radius: 0.24,
                    min_dist: 0.80,
                    pull_in_speed: 48.0,
                    return_speed: 8.0,
                }),
                blend_in: CameraBlendDef {
                    duration: 0.35,
                    easing: Easing::EaseInOut,
                },
                noise: Some(CameraNoiseProfile {
                    amplitude_pos: 0.20,
                    amplitude_roll_deg: 3.0,
                    frequency_hz: 16.0,
                }),
            }),
            ..Default::default()
        },
    );

    // 6. Self-contained Nested Level Sequencer (`inline_asset` + nested `inline_sequence`)
    let nested_flourish = SequenceAsset {
        name: "HeroFlourishSubSeq".into(),
        duration: 1.4,
        fps: 24.0,
        quantize_fps: None,
        loop_mode: SequenceLoopMode::Once,
        tracks: vec![
            SequenceTrack::SkeletalAnim {
                name: "HeroPoseClip".into(),
                binding: TrackBinding::EntityName("StudioHero".into()),
                segments: vec![SkeletalAnimSegment {
                    start: 0.0,
                    end: 1.2,
                    clip_name: "HeroPose".into(),
                    speed: 1.0,
                    weight: 1.0,
                    looping: false,
                }],
            },
            SequenceTrack::AudioEvent {
                name: "NestedFlourishAudio".into(),
                binding: Some(TrackBinding::EntityName("StudioHero".into())),
                events: vec![AudioImpulseEvent {
                    time: 0.25,
                    event_name: "Play_Hero_Flourish".into(),
                    switch_group: None,
                    switch_state: None,
                    state_group: None,
                    state_value: None,
                }],
            },
            SequenceTrack::VfxAndVolume {
                name: "NestedDustBurst".into(),
                binding: Some(TrackBinding::EntityName("StudioHero".into())),
                events: vec![VfxImpulseEvent {
                    time: 0.35,
                    recipe_uri: "dust_puff".into(),
                    pos_offset: [0.0, 0.15, 0.25],
                    normal: [0.0, 1.0, 0.0],
                    scale: 1.1,
                }],
            },
            SequenceTrack::EventMarker {
                name: "NestedClimaxBeat".into(),
                binding: Some(TrackBinding::EntityName("StudioHero".into())),
                markers: vec![SequenceEventMarker {
                    time: 0.45,
                    event_name: "studio_climax_beat".into(),
                    payload_json: serde_json::json!({ "cue": "flourish_peak" }),
                    contact_surface_a: Some("metal".into()),
                    contact_surface_b: Some("stone".into()),
                    contact_kind: Some("impact".into()),
                }],
            },
        ],
    };

    let master_sequence = SequenceAsset {
        name: "CinematicsStudioMaster".into(),
        duration: 2.4,
        fps: 24.0,
        quantize_fps: None,
        loop_mode: SequenceLoopMode::Once,
        tracks: vec![
            SequenceTrack::CameraCut {
                name: "StudioCameraCuts".into(),
                segments: vec![
                    CameraCutSegment {
                        start: 0.0,
                        end: 0.65,
                        camera_binding: TrackBinding::EntityName("VCam_WideEstablishing".into()),
                        blend_in_sec: 0.0,
                        blend_easing: Easing::Linear,
                        fov_override: Some(48.0),
                        roll_deg_override: Some(0.0),
                        trauma_impulse: 0.0,
                    },
                    CameraCutSegment {
                        start: 0.65,
                        end: 1.55,
                        camera_binding: TrackBinding::EntityName("VCam_DollyTrack".into()),
                        blend_in_sec: 0.45,
                        blend_easing: Easing::EaseInOut,
                        fov_override: Some(40.0),
                        roll_deg_override: Some(-3.5),
                        trauma_impulse: 0.55,
                    },
                    CameraCutSegment {
                        start: 1.55,
                        end: 2.40,
                        camera_binding: TrackBinding::EntityName("VCam_OverShoulder".into()),
                        blend_in_sec: 0.35,
                        blend_easing: Easing::EaseInOut,
                        fov_override: Some(38.0),
                        roll_deg_override: Some(0.0),
                        trauma_impulse: 0.35,
                    },
                ],
            },
            SequenceTrack::Transform {
                name: "HeroStageMotion".into(),
                binding: TrackBinding::EntityName("StudioHero".into()),
                keys: vec![
                    TransformKey {
                        time: 0.0,
                        pos: Some([0.0, 0.75, 0.0]),
                        rot_deg: Some([0.0, 0.0, 0.0]),
                        scale: Some([1.0, 1.0, 1.0]),
                        easing: Easing::EaseOut,
                    },
                    TransformKey {
                        time: 1.2,
                        pos: Some([0.0, 1.18, 0.15]),
                        rot_deg: Some([0.0, 22.0, 0.0]),
                        scale: Some([1.08, 1.12, 1.08]),
                        easing: Easing::EaseInOut,
                    },
                    TransformKey {
                        time: 2.4,
                        pos: Some([0.0, 0.80, 0.0]),
                        rot_deg: Some([0.0, 0.0, 0.0]),
                        scale: Some([1.0, 1.0, 1.0]),
                        easing: Easing::EaseOut,
                    },
                ],
                spline_rail_binding: None,
                spline_progress: None,
            },
            SequenceTrack::LightingAndStyle {
                name: "StageLightingShift".into(),
                binding: Some(TrackBinding::EntityName("StudioSun".into())),
                keys: vec![
                    LightingStyleKey {
                        time: 0.0,
                        light_intensity: Some(2.3),
                        light_color: Some([1.0, 0.94, 0.86]),
                        emissive_intensity: None,
                        emissive_color: None,
                        exposure_ev: Some(0.0),
                        bloom_intensity: Some(0.18),
                        fog_density: None,
                        sun_azimuth_deg: Some(34.0),
                        sun_elevation_deg: Some(42.0),
                        easing: Easing::EaseInOut,
                    },
                    LightingStyleKey {
                        time: 1.8,
                        light_intensity: Some(3.2),
                        light_color: Some([1.0, 0.72, 0.52]),
                        emissive_intensity: None,
                        emissive_color: None,
                        exposure_ev: Some(0.22),
                        bloom_intensity: Some(0.38),
                        fog_density: None,
                        sun_azimuth_deg: Some(64.0),
                        sun_elevation_deg: Some(28.0),
                        easing: Easing::EaseInOut,
                    },
                ],
            },
            SequenceTrack::AudioEvent {
                name: "MasterAudioCue".into(),
                binding: Some(TrackBinding::EntityName("StudioHero".into())),
                events: vec![AudioImpulseEvent {
                    time: 0.30,
                    event_name: "Play_Studio_Cue".into(),
                    switch_group: None,
                    switch_state: None,
                    state_group: None,
                    state_value: None,
                }],
            },
            SequenceTrack::VfxAndVolume {
                name: "MasterSparks".into(),
                binding: Some(TrackBinding::EntityName("StudioHero".into())),
                events: vec![VfxImpulseEvent {
                    time: 0.45,
                    recipe_uri: "metal_sparks".into(),
                    pos_offset: [0.0, 0.75, 0.35],
                    normal: [0.0, 1.0, 0.0],
                    scale: 1.25,
                }],
            },
            SequenceTrack::SubSequence {
                name: "NestedHeroFlourish".into(),
                segments: vec![SubSequenceSegment {
                    start: 0.40,
                    end: 1.80,
                    sequence_uri: "inline://hero_flourish".into(),
                    inline_sequence: Some(Box::new(nested_flourish)),
                    start_offset: 0.0,
                    time_scale: 1.0,
                    loop_sub: false,
                }],
            },
        ],
    };

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CinematicsDirector".into(),
            tags: vec!["cinematics".into(), "director".into()],
            camera_brain: Some(CameraBrainComp {
                enabled: true,
                default_blend: CameraBlendDef {
                    duration: 0.50,
                    easing: Easing::EaseInOut,
                },
                trauma_decay: 1.2,
            }),
            sequencer: Some(SequencerComp {
                sequence_uri: String::new(),
                inline_asset: Some(master_sequence),
                auto_play: true,
                play_rate: 1.0,
                loop_mode_override: None,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 7. Fallback primary CameraComp for clean Edit-mode framing
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: [-4.6, 3.3, 6.2],
                rot_deg: [-20.0, -36.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Perspective,
                fov_y_deg: 46.0,
                ortho_half_height: 4.8,
                near: 0.1,
                far: 140.0,
                focus_distance: 8.2,
                is_primary: true,
                ..Default::default()

            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::scene_doc::SceneDoc;

    #[test]
    fn curve_vfx_cinematics_presets_ron_roundtrip() {
        for (label, world) in [
            ("curve_spline_lab", preset_curve_spline_lab()),
            ("vfx_contact_lab", preset_vfx_contact_lab()),
            ("cinematics_studio_lab", preset_cinematics_studio_lab()),
        ] {
            let doc = SceneDoc::from_world(&world);
            let ron_text = ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default())
                .unwrap_or_else(|e| panic!("RON serialize failed for {label}: {e}"));
            let parsed: SceneDoc = ron::from_str(&ron_text)
                .unwrap_or_else(|e| panic!("RON parse failed for {label}: {e}"));
            assert_eq!(
                parsed.entities.len(),
                doc.entities.len(),
                "Entity count mismatch after RON roundtrip for {label}"
            );
        }
    }
}
