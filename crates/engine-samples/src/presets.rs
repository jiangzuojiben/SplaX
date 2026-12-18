use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_render_config::render_settings::FootprintShape;
use engine_ecs::components::*;
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_splat::components::{PixelMaterialComp, ProceduralSdfComp};
use engine_splat::paint::{
    BuiltInStamp, PaintBlendMode, PaintDab, PaintFalloff, PaintOp, PaintStrokeStyle,
    SplatPaintLayerComp,
};
use engine_splat::sdf::{CsgOp, SdfAxis, SdfModifier, SdfShape};
use engine_splat::sprite_extrude::{BuiltInSprite, SpriteExtrudeComp, SpriteExtrudeProfile};
use glam::Mat4;

/// Ink Studio-inspired Authoring Showcase:
/// - Advanced SDF primitives (`HexPrism`, `LatheProfile`, `SplineTube`, `RoundedCone`, `ExtrudePolygon`)
///   + composable domain modifiers (`Twist`, `Taper`, `RadialArray`, `Mirror`, `DisplaceNoise`, `Round`)
/// - Non-destructive per-splat PBR painting (`SplatPaintLayerComp`: Brushed Gold strokes,
///   Emissive Cyan Rune & Star projection decals, Velvet Moss top surface coat)
/// - 2D Pixel Art Sprite Extrusion (`BuiltInSprite::{Sword, Shield, Potion}` across `Inflated`,
///   `Beveled`, and `Flat` profiles)
pub fn preset_authoring_showcase() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "Ink Authoring Showcase (SDF + Splat Paint + 2D Sprite Extrude)".to_string(),
        default_res: 0.085,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.07, 0.09, 0.16],
    });

    // 1. Hexagonal Studio Pedestal Base
    spawn_sample(&mut world, SampleBlueprint {
        name: "StudioPedestal".into(),
        tags: vec!["static".into(), "pedestal".into()],
        transform: Transform {
            pos: [0.0, -0.18, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::HexPrism {
                radius: 3.1,
                half_height: 0.16,
            },
            op: CsgOp::Union,
            modifiers: vec![SdfModifier::Round { radius: 0.04 }],
            res_override: Some(0.11),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.10,
        }),
        material: Some(PixelMaterialComp {
            color: [54, 62, 86],
            color_alt: Some([42, 49, 70]),
            color_noise: 0.06,
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.99,
            outline_group_id: 1,
            roughness: 0.72,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 2. Center Hero: Hand-Painted & Decal-Projected Monolith (Brushed Gold + Emissive Rune + Velvet Moss!)
    let mut hero_paint = SplatPaintLayerComp::default();
    hero_paint.push_op(PaintOp::Stroke {
        dabs: vec![
            PaintDab { pos: [-0.36, 0.35, 0.42], normal: [0.0, 0.0, 1.0], radius: 0.22 },
            PaintDab { pos: [-0.14, 0.45, 0.42], normal: [0.0, 0.0, 1.0], radius: 0.22 },
            PaintDab { pos: [0.14, 0.45, 0.42], normal: [0.0, 0.0, 1.0], radius: 0.22 },
            PaintDab { pos: [0.36, 0.35, 0.42], normal: [0.0, 0.0, 1.0], radius: 0.22 },
            PaintDab { pos: [-0.36, -0.35, 0.42], normal: [0.0, 0.0, 1.0], radius: 0.20 },
            PaintDab { pos: [0.0, -0.35, 0.42], normal: [0.0, 0.0, 1.0], radius: 0.20 },
            PaintDab { pos: [0.36, -0.35, 0.42], normal: [0.0, 0.0, 1.0], radius: 0.20 },
        ],
        style: PaintStrokeStyle {
            color: [248, 200, 72],
            opacity: 1.0,
            hardness: 0.75,
            blend: PaintBlendMode::Replace,
            falloff: PaintFalloff::Soft,
            ramp_id: Some(6),
            footprint: Some(FootprintShape::HardDisc),
            material_slot: Some(2), // Brushed Gold (palette[1]: metallic 0.96, rough 0.22)
            normal_cone_cos: 0.2,
        },
    });
    hero_paint.push_op(PaintOp::ProjectionDecal {
        origin: [0.0, 0.04, 0.42],
        right: [1.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, -1.0],
        half_extents: [0.36, 0.36, 0.35],
        normal_fade_cos: 0.3,
        source_uri: None,
        builtin_stamp: Some(BuiltInStamp::Rune),
        tint: [68, 238, 255],
        opacity: 1.0,
        blend: PaintBlendMode::Replace,
        pixel_nearest: true,
        ramp_id: Some(3),
        footprint: Some(FootprintShape::Star),
        material_slot: Some(3), // Emissive Rune (palette[2]: emissive 2.8)
    });
    hero_paint.push_op(PaintOp::SurfaceCoat {
        axis: [0.0, 1.0, 0.0],
        min_dot: 0.55,
        max_dot: 1.0,
        min_y: Some(0.42),
        max_y: None,
        color: [98, 198, 92],
        opacity: 0.95,
        noise_strength: 0.35,
        seed: 7,
        ramp_id: Some(1),
        footprint: Some(FootprintShape::Chip),
        material_slot: Some(5), // Velvet Moss (TwoSidedFoliage)
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "PaintedRuneMonolith".into(),
        tags: vec!["hero".into(), "painted".into(), "sdf".into()],
        transform: Transform {
            pos: [0.0, 0.85, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.56, 0.82, 0.42],
                radius: 0.08,
            },
            op: CsgOp::Union,
            modifiers: vec![SdfModifier::DisplaceNoise {
                amplitude: 0.03,
                frequency: 4.5,
                octaves: 2,
                seed: 19,
            }],
            res_override: Some(0.068),
            splat_scale: 0.95,
            anisotropy: 0.22,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [108, 118, 146],
            color_alt: Some([88, 96, 122]),
            color_noise: 0.06,
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.99,
            outline_group_id: 2,
            roughness: 0.78,
            ..Default::default()
        }),
        splat_paint_layer: Some(hero_paint),
        ..Default::default()
    });

    // 3. Left-Front: Twisted + Tapered Hexagonal Crystal Spire with Star Decal
    let mut spire_paint = SplatPaintLayerComp::default();
    spire_paint.push_op(PaintOp::ProjectionDecal {
        origin: [0.0, 0.15, 0.32],
        right: [1.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, -1.0],
        half_extents: [0.28, 0.28, 0.35],
        normal_fade_cos: 0.2,
        source_uri: None,
        builtin_stamp: Some(BuiltInStamp::Star),
        tint: [255, 224, 96],
        opacity: 1.0,
        blend: PaintBlendMode::Replace,
        pixel_nearest: true,
        ramp_id: Some(6),
        footprint: None,
        material_slot: Some(2), // Brushed Gold (palette[1])
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "TwistedHexSpire".into(),
        tags: vec!["sdf".into(), "advanced_sdf".into(), "painted".into()],
        transform: Transform {
            pos: [-1.55, 0.85, 0.55],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::HexPrism {
                radius: 0.42,
                half_height: 0.82,
            },
            op: CsgOp::Union,
            modifiers: vec![
                SdfModifier::Twist {
                    axis: SdfAxis::Y,
                    strength: 1.45,
                },
                SdfModifier::Taper {
                    axis: SdfAxis::Y,
                    factor: 0.28,
                },
            ],
            res_override: Some(0.072),
            splat_scale: 0.92,
            anisotropy: 0.24,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [122, 168, 250],
            color_alt: Some([84, 128, 228]),
            color_noise: 0.07,
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.99,
            outline_group_id: 3,
            roughness: 0.22,
            clear_coat: 0.8,
            ..Default::default()
        }),
        splat_paint_layer: Some(spire_paint),
        ..Default::default()
    });

    // 4. Left-Back: LatheProfile Royal Goblet
    spawn_sample(&mut world, SampleBlueprint {
        name: "LatheRoyalGoblet".into(),
        tags: vec!["sdf".into(), "advanced_sdf".into(), "lathe".into()],
        transform: Transform {
            pos: [-1.55, 0.62, -0.85],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::LatheProfile {
                points: vec![
                    [0.36, -0.58],
                    [0.36, -0.46],
                    [0.10, -0.34],
                    [0.10, 0.05],
                    [0.44, 0.28],
                    [0.48, 0.58],
                    [0.34, 0.58],
                    [0.30, 0.30],
                    [0.02, 0.14],
                ],
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.068),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.06,
        }),
        material: Some(PixelMaterialComp {
            color: [242, 186, 62],
            color_alt: Some([216, 152, 42]),
            color_noise: 0.05,
            ramp_id: 6,
            footprint: FootprintShape::HardDisc,
            opacity: 0.99,
            outline_group_id: 4,
            metallic: 0.88,
            roughness: 0.24,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 5. Back-Center: RadialArray Crown Halo + SplineTube Organic Vine
    spawn_sample(&mut world, SampleBlueprint {
        name: "RadialCrystalCrown".into(),
        tags: vec!["sdf".into(), "advanced_sdf".into(), "radial".into()],
        transform: Transform {
            pos: [0.0, 2.02, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundedCone {
                r1: 0.11,
                r2: 0.03,
                height: 0.36,
            },
            op: CsgOp::Union,
            modifiers: vec![SdfModifier::RadialArray {
                axis: SdfAxis::Y,
                count: 6,
                radius_offset: 0.58,
            }],
            res_override: Some(0.068),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.06,
        }),
        material: Some(PixelMaterialComp {
            color: [255, 118, 178],
            ramp_id: 5,
            footprint: FootprintShape::Star,
            opacity: 0.99,
            outline_group_id: 5,
            emissive_intensity: 1.4,
            emissive_color: [1.0, 0.35, 0.72],
            ..Default::default()
        }),
        ..Default::default()
    });

    spawn_sample(&mut world, SampleBlueprint {
        name: "SplineVineArch".into(),
        tags: vec!["sdf".into(), "advanced_sdf".into(), "spline".into()],
        transform: Transform {
            pos: [0.0, 0.05, -0.95],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::SplineTube {
                points: vec![
                    [-0.85, 0.0, 0.0],
                    [-0.65, 1.05, 0.15],
                    [0.0, 1.55, -0.10],
                    [0.65, 1.05, 0.15],
                    [0.85, 0.0, 0.0],
                ],
                radii: vec![0.14, 0.12, 0.10, 0.12, 0.14],
                closed: false,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.072),
            splat_scale: 0.92,
            anisotropy: 0.24,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [86, 188, 116],
            color_alt: Some([62, 148, 86]),
            color_noise: 0.10,
            ramp_id: 1,
            footprint: FootprintShape::Chip,
            opacity: 0.99,
            outline_group_id: 6,
            roughness: 0.65,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 6. Right Gallery — 2D Pixel Art Extruded Sprites (Inflated Sword, Beveled Shield, Flat Potion!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "SpriteSwordInflated".into(),
        tags: vec!["sprite".into(), "extrude".into(), "weapon".into()],
        transform: Transform {
            pos: [1.45, 0.04, 0.58],
            rot_deg: [0.0, -22.0, -10.0],
            scale: [1.0; 3],
        },
        sprite_extrude: Some(SpriteExtrudeComp {
            source_uri: None,
            builtin_sprite: BuiltInSprite::Sword,
            profile: SpriteExtrudeProfile::Inflated {
                max_depth_layers: 6,
                roundness: 0.92,
            },
            pixel_size: 0.085,
            outline_group_id: 10,
            ..Default::default()
        }),
        material: Some(PixelMaterialComp {
            color: [255, 255, 255],
            metallic: 0.55,
            roughness: 0.32,
            outline_group_id: 10,
            ..Default::default()
        }),
        ..Default::default()
    });

    spawn_sample(&mut world, SampleBlueprint {
        name: "SpriteShieldBeveled".into(),
        tags: vec!["sprite".into(), "extrude".into(), "armor".into()],
        transform: Transform {
            pos: [1.82, 0.04, -0.35],
            rot_deg: [0.0, -32.0, 0.0],
            scale: [1.0; 3],
        },
        sprite_extrude: Some(SpriteExtrudeComp {
            source_uri: None,
            builtin_sprite: BuiltInSprite::Shield,
            profile: SpriteExtrudeProfile::Beveled {
                depth_layers: 5,
                bevel_layers: 1,
            },
            pixel_size: 0.085,
            outline_group_id: 11,
            ..Default::default()
        }),
        material: Some(PixelMaterialComp {
            color: [255, 255, 255],
            metallic: 0.35,
            roughness: 0.45,
            outline_group_id: 11,
            ..Default::default()
        }),
        ..Default::default()
    });

    spawn_sample(&mut world, SampleBlueprint {
        name: "SpritePotionFlat".into(),
        tags: vec!["sprite".into(), "extrude".into(), "potion".into()],
        transform: Transform {
            pos: [1.15, 0.04, -0.95],
            rot_deg: [0.0, -18.0, 0.0],
            scale: [0.88; 3],
        },
        sprite_extrude: Some(SpriteExtrudeComp {
            source_uri: None,
            builtin_sprite: BuiltInSprite::Potion,
            profile: SpriteExtrudeProfile::Flat { depth_layers: 3 },
            pixel_size: 0.08,
            outline_group_id: 12,
            ..Default::default()
        }),
        material: Some(PixelMaterialComp {
            color: [255, 255, 255],
            roughness: 0.20,
            clear_coat: 0.75,
            outline_group_id: 12,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 7. Studio Lighting & Framed Camera
    spawn_sample(&mut world, SampleBlueprint {
        name: "StudioSun".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [0.0, 6.0, 0.0],
            rot_deg: [-48.0, 34.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.96, 0.90],
            intensity: 1.05,
            ambient: 0.28,
            cast_shadows: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "WarmRimLight".into(),
        tags: vec!["light".into(), "point".into()],
        transform: Transform {
            pos: [-2.2, 2.2, 2.2],
            ..Default::default()
        },
        point_light: Some(PointLightComp {
            color: [1.0, 0.78, 0.45],
            intensity: 3.5,
            radius: 7.5,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "StudioSky".into(),
        tags: vec!["light".into(), "sky".into()],
        sky_light: Some(SkyLightComp {
            zenith_color: [0.14, 0.20, 0.36],
            horizon_color: [0.28, 0.34, 0.48],
            ground_color: [0.08, 0.09, 0.14],
            intensity: 0.85,
            ..Default::default()
        }),
        ..Default::default()
    });

    world.rebuild_children_and_transforms();
    world
}

/// Built-in 6-Material Unified PhysGaussian MLS-MPM Playground using pure orthogonal ECS components:
/// Elastic Jelly + Dynamic Rigid Crate + Kinematic Sweeper + Drucker-Prager Sand +
/// Stomakhin Snow + Weakly-Compressible Fluid Splash + Pinned Pixel Cloth Banner + Wind Field.
pub fn preset_mpm_playground() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "Unified 6-Material MPM Playground".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.09, 0.12, 0.21],
    });

    // 1. Static Stone Arena Floor Slab
    spawn_sample(&mut world, SampleBlueprint {
        name: "StoneArenaFloor".into(),
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [0.0, -0.22, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [3.2, 0.20, 2.4],
                radius: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.9,
            anisotropy: 0.22,
            jitter: 0.2,
        }),
        material: Some(PixelMaterialComp {
            color: [90, 105, 136],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 1,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 2. Elastic Jelly Cube (Fixed Corotated)
    spawn_sample(&mut world, SampleBlueprint {
        name: "ElasticJellyCube".into(),
        tags: vec!["mpm".into(), "elastic".into()],
        transform: Transform {
            pos: [-1.7, 1.35, 0.4],
            rot_deg: [0.0, 15.0, 0.0],
            scale: [1.0; 3],
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.42, 0.42, 0.42],
                radius: 0.06,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.92,
            anisotropy: 0.28,
            jitter: 0.2,
        }),
        material: Some(PixelMaterialComp {
            color: [246, 117, 155],
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 2,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Elastic,
            youngs_modulus: 900.0,
            poissons_ratio: 0.30,
            density: 1.0,
            fill_interior: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 3. Dynamic Rigid Wooden Crate (Shape-Matching Rigid Body!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "DynamicRigidCrate".into(),
        tags: vec!["mpm".into(), "rigid".into(), "dynamic".into()],
        transform: Transform {
            pos: [-0.45, 1.55, 0.55],
            rot_deg: [12.0, 22.0, 8.0],
            scale: [1.0; 3],
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.38, 0.38, 0.38],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.92,
            anisotropy: 0.24,
            jitter: 0.15,
        }),
        material: Some(PixelMaterialComp {
            color: [184, 111, 80],
            ramp_id: 4,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 3,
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
    });

    // 4. Kinematic Moving Sweeper Bar (Oscillating Kinematic Rigid Body!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "KinematicSweeper".into(),
        tags: vec!["mpm".into(), "rigid".into(), "kinematic".into()],
        transform: Transform {
            pos: [0.0, 0.38, -0.85],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.22, 0.28, 0.55],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.92,
            anisotropy: 0.24,
            jitter: 0.1,
        }),
        material: Some(PixelMaterialComp {
            color: [192, 203, 220],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.04,
            outline_group_id: 4,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::KinematicRigid,
            density: 3.0,
            fill_interior: true,
            kinematic_osc_amp: [1.1, 0.0, 0.0],
            kinematic_osc_freq: 2.0,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 5. Drucker-Prager Golden Sand Mound
    spawn_sample(&mut world, SampleBlueprint {
        name: "SandMound".into(),
        tags: vec!["mpm".into(), "sand".into()],
        transform: Transform {
            pos: [0.85, 1.15, 0.55],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.48 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.88,
            anisotropy: 0.5,
            jitter: 0.3,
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
    });

    // 6. Stomakhin Brittle Snowball
    spawn_sample(&mut world, SampleBlueprint {
        name: "Snowball".into(),
        tags: vec!["mpm".into(), "snow".into(), "destructible".into()],
        transform: Transform {
            pos: [1.95, 1.45, -0.15],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.44 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.90,
            anisotropy: 0.4,
            jitter: 0.25,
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
            initial_velocity: [-1.2, -0.5, 0.0],
            ..Default::default()
        }),
        ..Default::default()
    });

    // 7. Weakly-Compressible Cyan Water Volume
    spawn_sample(&mut world, SampleBlueprint {
        name: "WaterSplash".into(),
        tags: vec!["mpm".into(), "fluid".into()],
        transform: Transform {
            pos: [-0.45, 0.55, 0.55],
            ..Default::default()
        },
        particle_volume: Some(ParticleVolumeComp {
            half_extents: [0.75, 0.35, 0.55],
            count: 900,
            radius: 0.09,
            seed: 42,
        }),
        material: Some(PixelMaterialComp {
            color: [44, 232, 245],
            color_alt: Some([0, 153, 219]),
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.95,
            outline_group_id: 7,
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
    });

    // 8. Pinned Pixel Cloth Banner (waving in Wind ForceField!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "ClothBanner".into(),
        tags: vec!["mpm".into(), "cloth".into()],
        transform: Transform {
            pos: [-1.6, 2.15, -1.1],
            ..Default::default()
        },
        cloth: Some(ClothSheetComp {
            cols: 14,
            rows: 10,
            spacing: 0.11,
            pin_mode: ClothPinMode::LeftEdge,
            stretch_stiffness: 0.88,
            bend_stiffness: 0.25,
            tear_stretch_ratio: 2.5,
        }),
        material: Some(PixelMaterialComp {
            color: [228, 59, 68],
            ramp_id: 7,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            outline_group_id: 8,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Cloth,
            density: 0.65,
            fill_interior: false,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 9. Wind ForceField blowing across the cloth banner
    spawn_sample(&mut world, SampleBlueprint {
        name: "BreezeWind".into(),
        tags: vec!["field".into(), "wind".into()],
        transform: Transform {
            pos: [-1.2, 2.0, -1.0],
            ..Default::default()
        },
        force_field: Some(ForceFieldComp {
            kind: ForceFieldKind::Wind,
            strength: 9.5,
            radius: 3.5,
            direction: [0.95, 0.12, 0.28],
            enabled: true,
        }),
        ..Default::default()
    });

    // 10. First-Class Directional Sun Light entity (rotate Transform to steer live shadows & color ramps!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "SunLight".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [2.8, 3.6, 2.2],
            rot_deg: [-42.0, 35.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.96, 0.88],
            intensity: 0.92,
            ambient: 0.34,
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 11. First-Class Main Game Camera entity (adopted by splax-player & previewable in splax-studio!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "MainCamera".into(),
        tags: vec!["camera".into(), "main".into()],
        transform: Transform {
            pos: [6.4, 5.8, 6.4],
            rot_deg: [-33.0, 45.0, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: engine_core::camera::ProjectionMode::Orthographic,
            fov_y_deg: 38.0,
            ortho_half_height: 3.3,
            near: 0.1,
            far: 150.0,
            focus_distance: 10.5,
            is_primary: true,
            ..Default::default()

        }),
        ..Default::default()
    });

    world
}

/// Built-in Luau + Unreal GAS Gameplay Arena showcasing:
/// - `#2 HeroKnight` (`AbilitySystemComp` with `Ability.GravitySlam [1]`, `Ability.FireDot [2]`, `Ability.ArcaneShield [3]`)
/// - `#3 TrainingDummy` (`AbilitySystemComp` + `ScriptComp` `behaviors/training_dummy` auto-regen & hit events)
/// - `#4..#6` Live WGSL MLS-MPM props (Jelly, Dynamic Crate, Sand) launched by Gravity Slam's shockwave!
pub fn preset_gas_arena() -> GameWorld {
    use engine_ecs::components::{ScriptComp, ScriptValue};
    use engine_gas::{
        AbilityDef, AbilitySystemComp, DurationPolicy, GameplayEffectDef, GameplayEffectModifier,
        GameplayTag, ModifierMagnitude, ModifierOp,
    };
    use std::collections::BTreeMap;

    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "Luau + GAS Gameplay Arena".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.08, 0.10, 0.19],
    });

    // 1. Static Stone Arena Floor
    spawn_sample(&mut world, SampleBlueprint {
        name: "StoneArenaFloor".into(),
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [0.0, -0.22, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [3.2, 0.20, 2.5],
                radius: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.9,
            anisotropy: 0.22,
            jitter: 0.2,
        }),
        material: Some(PixelMaterialComp {
            color: [86, 98, 128],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 1,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 2. Hero Knight with 3 Luau GAS Abilities (Key 1 / 2 / 3)
    let mut hero_asc = AbilitySystemComp::combat_starter(120.0, 100.0, 22.0);
    hero_asc.attributes.set_base("Armor", 10.0);
    hero_asc.initial_tags.push(GameplayTag::new("Faction.Player"));
    hero_asc.grant_ability(AbilityDef {
        id: "Ability.GravitySlam".into(),
        script_module: Some("abilities/gravity_slam".into()),
        input_key: Some("1".into()),
        ability_tags: vec![GameplayTag::new("Ability.Combat.Slam")],
        block_abilities_with_tags: vec![GameplayTag::new("Ability.Combat.Slam")],
        activation_owned_tags: vec![GameplayTag::new("State.Action.Channeling")],
        activation_blocked_tags: vec![
            GameplayTag::new("State.Debuff.Stun"),
            GameplayTag::new("Cooldown.GravitySlam"),
        ],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.SlamCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -25.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.SlamCooldown".into(),
            duration_policy: DurationPolicy::Duration(3.0),
            granted_tags: vec![GameplayTag::new("Cooldown.GravitySlam")],
            ..Default::default()
        }),
        ..Default::default()
    });
    hero_asc.grant_ability(AbilityDef {
        id: "Ability.FireDot".into(),
        script_module: Some("abilities/fire_dot".into()),
        input_key: Some("2".into()),
        ability_tags: vec![GameplayTag::new("Ability.Combat.Fire")],
        activation_blocked_tags: vec![
            GameplayTag::new("State.Debuff.Stun"),
            GameplayTag::new("Cooldown.FireDot"),
        ],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.FireCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -15.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.FireCooldown".into(),
            duration_policy: DurationPolicy::Duration(2.5),
            granted_tags: vec![GameplayTag::new("Cooldown.FireDot")],
            ..Default::default()
        }),
        ..Default::default()
    });
    hero_asc.grant_ability(AbilityDef {
        id: "Ability.ArcaneShield".into(),
        script_module: Some("abilities/arcane_shield".into()),
        input_key: Some("3".into()),
        ability_tags: vec![GameplayTag::new("Ability.Defense.Shield")],
        activation_blocked_tags: vec![
            GameplayTag::new("State.Debuff.Stun"),
            GameplayTag::new("Cooldown.ArcaneShield"),
        ],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.ShieldCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -20.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.ShieldCooldown".into(),
            duration_policy: DurationPolicy::Duration(4.0),
            granted_tags: vec![GameplayTag::new("Cooldown.ArcaneShield")],
            ..Default::default()
        }),
        ..Default::default()
    });

    spawn_sample(&mut world, SampleBlueprint {
        name: "HeroKnight".into(),
        tags: vec!["hero".into(), "gas".into()],
        transform: Transform {
            pos: [-0.95, 0.56, 0.15],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.34,
                half_height: 0.36,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.90,
            anisotropy: 0.25,
            jitter: 0.18,
        }),
        material: Some(PixelMaterialComp {
            color: [68, 198, 255],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 2,
            ..Default::default()
        }),
        ability_system: Some(hero_asc),
        ..Default::default()
    });

    // 3. Training Dummy (GAS Target + Luau auto-regen behavior script)
    let mut dummy_asc = AbilitySystemComp::combat_starter(150.0, 0.0, 0.0);
    dummy_asc.attributes.set_base("Armor", 15.0);
    dummy_asc.initial_tags.push(GameplayTag::new("Faction.Target"));
    spawn_sample(&mut world, SampleBlueprint {
        name: "TrainingDummy".into(),
        tags: vec!["enemy".into(), "gas".into()],
        transform: Transform {
            pos: [1.15, 0.58, 0.15],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Cylinder {
                radius: 0.36,
                half_height: 0.52,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.90,
            anisotropy: 0.25,
            jitter: 0.20,
        }),
        material: Some(PixelMaterialComp {
            color: [240, 118, 66],
            ramp_id: 7,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 3,
            ..Default::default()
        }),
        ability_system: Some(dummy_asc),
        script: Some(ScriptComp {
            script_path: "behaviors/training_dummy".into(),
            enabled: true,
            params: BTreeMap::from([("regen_threshold".into(), ScriptValue::Number(45.0))]),
        }),
        ..Default::default()
    });

    // 4. Interactive MPM Elastic Jelly Cube (launched by Gravity Slam shockwave!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "ArenaJelly".into(),
        tags: vec!["mpm".into(), "elastic".into()],
        transform: Transform {
            pos: [0.10, 0.72, -0.95],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.36, 0.36, 0.36],
                radius: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.90,
            anisotropy: 0.25,
            jitter: 0.18,
        }),
        material: Some(PixelMaterialComp {
            color: [246, 117, 155],
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 4,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Elastic,
            youngs_modulus: 900.0,
            poissons_ratio: 0.30,
            density: 1.0,
            fill_interior: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 5. Interactive MPM Dynamic Rigid Crate
    spawn_sample(&mut world, SampleBlueprint {
        name: "ArenaCrate".into(),
        tags: vec!["mpm".into(), "rigid".into()],
        transform: Transform {
            pos: [0.15, 0.68, 1.10],
            rot_deg: [0.0, 18.0, 0.0],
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
            splat_scale: 0.90,
            anisotropy: 0.24,
            jitter: 0.15,
        }),
        material: Some(PixelMaterialComp {
            color: [184, 111, 80],
            ramp_id: 4,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.08,
            outline_group_id: 5,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::DynamicRigid,
            youngs_modulus: 1600.0,
            poissons_ratio: 0.25,
            density: 1.35,
            fill_interior: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 6. Golden Sand Mound
    spawn_sample(&mut world, SampleBlueprint {
        name: "ArenaSand".into(),
        tags: vec!["mpm".into(), "sand".into()],
        transform: Transform {
            pos: [-0.25, 0.72, 0.90],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.36 },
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
            color_noise: 0.10,
            outline_group_id: 6,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Sand,
            youngs_modulus: 1300.0,
            poissons_ratio: 0.25,
            density: 1.4,
            friction_angle_deg: 36.0,
            fill_interior: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 7. SunLight
    spawn_sample(&mut world, SampleBlueprint {
        name: "SunLight".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [2.8, 3.8, 2.2],
            rot_deg: [-44.0, 36.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.96, 0.88],
            intensity: 0.92,
            ambient: 0.35,
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 8. MainCamera
    spawn_sample(&mut world, SampleBlueprint {
        name: "MainCamera".into(),
        tags: vec!["camera".into(), "main".into()],
        transform: Transform {
            pos: [6.2, 5.4, 6.2],
            rot_deg: [-33.0, 45.0, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: engine_core::camera::ProjectionMode::Orthographic,
            fov_y_deg: 38.0,
            ortho_half_height: 3.1,
            near: 0.1,
            far: 150.0,
            focus_distance: 10.0,
            is_primary: true,
            ..Default::default()

        }),
        ..Default::default()
    });

    world
}

/// Built-in Ink Studio-inspired Dual-Mode Animation Showcase:
/// 1) Articulated Multi-Part `KnightPuppet` (10 bones, SpringBone Cape, `WeaponSocket` Warhammer +
///    `ShieldSocket` Kite Shield, 12fps Stepped Pixel FPS, 4 clips + State Machine + Luau `GA.AnimSlam`);
/// 2) Continuous GPU-Skinned `SkinnedSlime` (single organic SDF capsule deformed via WGSL LBS `skin_splats.wgsl`);
/// 3) Interactive MPM Elastic `SlimeTargetJelly` + GAS Health target positioned in the warhammer slam zone!
pub fn preset_anim_showcase() -> GameWorld {
    use engine_anim::{
        AnimClip, AnimNotifyEvent, AnimNotifyKind, AnimParamValue, AnimPlayerComp, AnimState,
        AnimStateMachine, AnimTransition, BoneDef, BoneSocketComp, BoneTrack, CompareOp, Easing,
        Keyframe, SkeletonComp, SkeletonRig, SocketDef, SpringBoneParams, TransitionCondition,
        TwoBoneIkTarget, WeightZone,
    };
    use engine_gas::{
        AbilityDef, AbilitySystemComp, DurationPolicy, GameplayEffectDef, GameplayEffectModifier,
        GameplayTag, ModifierMagnitude, ModifierOp,
    };
    use std::collections::BTreeMap;

    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "Ink Studio Animation Showcase".to_string(),
        default_res: 0.10,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.08, 0.10, 0.18],
    });

    // 1. Stone Arena Floor (top at y = -0.02)
    spawn_sample(&mut world, SampleBlueprint {
        name: "StoneArenaFloor".into(),
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [0.0, -0.22, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [3.2, 0.20, 2.5],
                radius: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.90,
            anisotropy: 0.22,
            jitter: 0.18,
        }),
        material: Some(PixelMaterialComp {
            color: [82, 96, 126],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.07,
            outline_group_id: 1,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 2. Articulated Knight Puppet Root (faces +X toward SlimeTargetJelly; right warhammer faces camera!)
    let knight_rig = SkeletonRig {
        name: "KnightPuppetRig".into(),
        bones: vec![
            BoneDef {
                name: "Pelvis".into(),
                parent: None,
                rest_pos: [0.0, 0.56, 0.0],
                bound_entity_name: Some("KnightPelvis".into()),
                ..Default::default()
            },
            BoneDef {
                name: "LeftLeg".into(),
                parent: Some(0),
                rest_pos: [0.13, -0.28, 0.0],
                bound_entity_name: Some("KnightLeftLeg".into()),
                ..Default::default()
            },
            BoneDef {
                name: "RightLeg".into(),
                parent: Some(0),
                rest_pos: [-0.13, -0.28, 0.0],
                bound_entity_name: Some("KnightRightLeg".into()),
                ..Default::default()
            },
            BoneDef {
                name: "Torso".into(),
                parent: Some(0),
                rest_pos: [0.0, 0.34, 0.0],
                bound_entity_name: Some("KnightTorso".into()),
                ..Default::default()
            },
            BoneDef {
                name: "Head".into(),
                parent: Some(3),
                rest_pos: [0.0, 0.42, 0.0],
                bound_entity_name: Some("KnightHead".into()),
                ..Default::default()
            },
            BoneDef {
                name: "LeftArm".into(),
                parent: Some(3),
                rest_pos: [0.34, 0.10, 0.0],
                bound_entity_name: Some("KnightLeftArm".into()),
                ..Default::default()
            },
            BoneDef {
                name: "RightArm".into(),
                parent: Some(3),
                rest_pos: [-0.34, 0.12, 0.0],
                bound_entity_name: Some("KnightRightArm".into()),
                ..Default::default()
            },
            BoneDef {
                name: "RightForearm".into(),
                parent: Some(6),
                rest_pos: [0.0, -0.26, 0.08],
                bound_entity_name: Some("KnightRightForearm".into()),
                ..Default::default()
            },
            BoneDef {
                name: "RightHand".into(),
                parent: Some(7),
                rest_pos: [0.0, -0.20, 0.10],
                bound_entity_name: None,
                ..Default::default()
            },
            BoneDef {
                name: "Cape".into(),
                parent: Some(3),
                rest_pos: [0.0, 0.06, -0.24],
                bound_entity_name: Some("KnightCape".into()),
                spring: Some(SpringBoneParams {
                    stiffness: 85.0,
                    damping: 9.0,
                    gravity_weight: 0.45,
                    max_angle_deg: 42.0,
                    tip_length: 0.55,
                }),
                ..Default::default()
            },
        ],
        sockets: vec![
            SocketDef {
                name: "WeaponSocket".into(),
                bone_name: "RightHand".into(),
                local_pos: [0.0, 0.0, 0.22],
                local_rot_deg: [0.0, 0.0, 0.0],
                local_scale: [1.0; 3],
            },
            SocketDef {
                name: "ShieldSocket".into(),
                bone_name: "LeftArm".into(),
                local_pos: [0.14, -0.06, 0.14],
                local_rot_deg: [0.0, 15.0, 0.0],
                local_scale: [1.0; 3],
            },
        ],
        weight_zones: vec![],
    };

    let idle_clip = AnimClip {
        name: "Idle".into(),
        duration: 0.80,
        looping: true,
        quantize_fps: None,
        tracks: vec![
            BoneTrack {
                bone_name: "Pelvis".into(),
                keyframes: vec![
                    Keyframe::pos(0.0, [0.0, 0.56, 0.0], Easing::EaseInOut),
                    Keyframe::pos(0.40, [0.0, 0.60, 0.0], Easing::EaseInOut),
                    Keyframe::pos(0.80, [0.0, 0.56, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "Torso".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, -4.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.40, [4.0, 4.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.80, [0.0, -4.0, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "RightArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [-18.0, 0.0, -6.0], Easing::EaseInOut),
                    Keyframe::rot(0.40, [-26.0, 4.0, -10.0], Easing::EaseInOut),
                    Keyframe::rot(0.80, [-18.0, 0.0, -6.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "Head".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, -6.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.40, [-4.0, 6.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.80, [0.0, -6.0, 0.0], Easing::Linear),
                ],
            },
        ],
        notifies: vec![],
    };

    let walk_clip = AnimClip {
        name: "Walk".into(),
        duration: 0.60,
        looping: true,
        quantize_fps: None,
        tracks: vec![
            BoneTrack {
                bone_name: "Pelvis".into(),
                keyframes: vec![
                    Keyframe::pos(0.0, [0.0, 0.56, 0.0], Easing::EaseOut),
                    Keyframe::pos(0.15, [0.0, 0.63, 0.0], Easing::EaseIn),
                    Keyframe::pos(0.30, [0.0, 0.56, 0.0], Easing::EaseOut),
                    Keyframe::pos(0.45, [0.0, 0.63, 0.0], Easing::EaseIn),
                    Keyframe::pos(0.60, [0.0, 0.56, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "LeftLeg".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [32.0, 0.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.30, [-32.0, 0.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.60, [32.0, 0.0, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "RightLeg".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [-32.0, 0.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.30, [32.0, 0.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.60, [-32.0, 0.0, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "LeftArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [-26.0, 0.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.30, [26.0, 0.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.60, [-26.0, 0.0, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "RightArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [20.0, 0.0, -5.0], Easing::EaseInOut),
                    Keyframe::rot(0.30, [-36.0, 0.0, -5.0], Easing::EaseInOut),
                    Keyframe::rot(0.60, [20.0, 0.0, -5.0], Easing::Linear),
                ],
            },
        ],
        notifies: vec![
            AnimNotifyEvent {
                time: 0.0,
                tag: "Cue.Footstep.L".into(),
                kind: AnimNotifyKind::GameplayCue,
                magnitude: 1.0,
                payload: serde_json::Value::Null,
            },
            AnimNotifyEvent {
                time: 0.30,
                tag: "Cue.Footstep.R".into(),
                kind: AnimNotifyKind::GameplayCue,
                magnitude: 1.0,
                payload: serde_json::Value::Null,
            },
        ],
    };

    let slam_clip = AnimClip {
        name: "Attack_Slam".into(),
        duration: 0.64,
        looping: false,
        quantize_fps: None,
        tracks: vec![
            BoneTrack {
                bone_name: "Pelvis".into(),
                keyframes: vec![
                    Keyframe::pos(0.0, [0.0, 0.56, 0.0], Easing::EaseOut),
                    Keyframe::pos(0.14, [0.0, 0.64, -0.08], Easing::EaseIn),
                    Keyframe::pos(0.26, [0.0, 0.44, 0.22], Easing::EaseOut),
                    Keyframe::pos(0.42, [0.0, 0.48, 0.14], Easing::EaseInOut),
                    Keyframe::pos(0.64, [0.0, 0.56, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "Torso".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.14, [-18.0, -28.0, 0.0], Easing::EaseIn),
                    Keyframe::rot(0.26, [30.0, 32.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.42, [22.0, 24.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.64, [0.0, 0.0, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "RightArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [-18.0, 0.0, -6.0], Easing::EaseOut),
                    Keyframe::rot(0.14, [-138.0, 12.0, -16.0], Easing::EaseIn),
                    Keyframe::rot(0.26, [58.0, -18.0, 12.0], Easing::EaseOut),
                    Keyframe::rot(0.42, [42.0, -12.0, 8.0], Easing::EaseInOut),
                    Keyframe::rot(0.64, [-18.0, 0.0, -6.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "RightForearm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [-12.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.14, [-42.0, 0.0, 0.0], Easing::EaseIn),
                    Keyframe::rot(0.26, [18.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.64, [-12.0, 0.0, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "LeftArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.14, [28.0, 0.0, 22.0], Easing::EaseIn),
                    Keyframe::rot(0.26, [-42.0, 0.0, -16.0], Easing::EaseOut),
                    Keyframe::rot(0.64, [0.0, 0.0, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "Head".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.14, [-10.0, 18.0, 0.0], Easing::EaseIn),
                    Keyframe::rot(0.26, [14.0, -16.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.64, [0.0, 0.0, 0.0], Easing::Linear),
                ],
            },
        ],
        notifies: vec![
            AnimNotifyEvent {
                time: 0.24,
                tag: "Notify.Slam.Impact".into(),
                kind: AnimNotifyKind::GameplayEvent,
                magnitude: 45.0,
                payload: serde_json::json!({ "ability": "GA.AnimSlam", "radius": 2.4 }),
            },
            AnimNotifyEvent {
                time: 0.26,
                tag: "Cue.Hit.Impact".into(),
                kind: AnimNotifyKind::GameplayCue,
                magnitude: 1.0,
                payload: serde_json::json!({ "source": "warhammer" }),
            },
        ],
    };

    let shield_clip = AnimClip {
        name: "Cast_Shield".into(),
        duration: 0.56,
        looping: false,
        quantize_fps: None,
        tracks: vec![
            BoneTrack {
                bone_name: "Torso".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.20, [-8.0, -24.0, 0.0], Easing::EaseInOut),
                    Keyframe::rot(0.56, [0.0, 0.0, 0.0], Easing::Linear),
                ],
            },
            BoneTrack {
                bone_name: "LeftArm".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, 0.0], Easing::EaseOut),
                    Keyframe::rot(0.20, [-88.0, -22.0, 18.0], Easing::EaseInOut),
                    Keyframe::rot(0.38, [-82.0, -18.0, 14.0], Easing::EaseInOut),
                    Keyframe::rot(0.56, [0.0, 0.0, 0.0], Easing::Linear),
                ],
            },
        ],
        notifies: vec![AnimNotifyEvent {
            time: 0.18,
            tag: "Cue.Buff.Shield".into(),
            kind: AnimNotifyKind::GameplayCue,
            magnitude: 1.0,
            payload: serde_json::Value::Null,
        }],
    };

    let knight_sm = AnimStateMachine {
        entry_state: "Idle".into(),
        states: vec![
            AnimState {
                name: "Idle".into(),
                clip_name: "Idle".into(),
                speed: 1.0,
                looping: Some(true),
            },
            AnimState {
                name: "Walk".into(),
                clip_name: "Walk".into(),
                speed: 1.0,
                looping: Some(true),
            },
            AnimState {
                name: "Attack_Slam".into(),
                clip_name: "Attack_Slam".into(),
                speed: 1.0,
                looping: Some(false),
            },
            AnimState {
                name: "Cast_Shield".into(),
                clip_name: "Cast_Shield".into(),
                speed: 1.0,
                looping: Some(false),
            },
        ],
        transitions: vec![
            AnimTransition {
                from_state: "Idle".into(),
                to_state: "Walk".into(),
                crossfade_duration: 0.10,
                priority: 1,
                conditions: vec![TransitionCondition::Float {
                    param: "Speed".into(),
                    op: CompareOp::Greater,
                    value: 0.1,
                }],
            },
            AnimTransition {
                from_state: "Walk".into(),
                to_state: "Idle".into(),
                crossfade_duration: 0.10,
                priority: 1,
                conditions: vec![TransitionCondition::Float {
                    param: "Speed".into(),
                    op: CompareOp::LessEq,
                    value: 0.1,
                }],
            },
            AnimTransition {
                from_state: "*".into(),
                to_state: "Attack_Slam".into(),
                crossfade_duration: 0.06,
                priority: 10,
                conditions: vec![TransitionCondition::Trigger {
                    param: "Attack".into(),
                }],
            },
            AnimTransition {
                from_state: "Attack_Slam".into(),
                to_state: "Idle".into(),
                crossfade_duration: 0.12,
                priority: 5,
                conditions: vec![TransitionCondition::ExitTime { normalized: 0.95 }],
            },
            AnimTransition {
                from_state: "*".into(),
                to_state: "Cast_Shield".into(),
                crossfade_duration: 0.08,
                priority: 9,
                conditions: vec![TransitionCondition::Trigger {
                    param: "Cast".into(),
                }],
            },
            AnimTransition {
                from_state: "Cast_Shield".into(),
                to_state: "Idle".into(),
                crossfade_duration: 0.12,
                priority: 5,
                conditions: vec![TransitionCondition::ExitTime { normalized: 0.95 }],
            },
        ],
        initial_params: BTreeMap::from([
            ("Speed".into(), AnimParamValue::Float(0.0)),
            ("Attack".into(), AnimParamValue::Trigger(false)),
            ("Cast".into(), AnimParamValue::Trigger(false)),
        ]),
    };

    let mut knight_asc = AbilitySystemComp::combat_starter(120.0, 100.0, 24.0);
    knight_asc.initial_tags.push(GameplayTag::new("Faction.Player"));
    knight_asc.grant_ability(AbilityDef {
        id: "GA.AnimSlam".into(),
        script_module: Some("abilities/anim_slam".into()),
        input_key: Some("1".into()),
        ability_tags: vec![GameplayTag::new("Ability.Combat.AnimSlam")],
        activation_blocked_tags: vec![GameplayTag::new("Cooldown.AnimSlam")],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.AnimSlamCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -15.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.AnimSlamCooldown".into(),
            duration_policy: DurationPolicy::Duration(1.2),
            granted_tags: vec![GameplayTag::new("Cooldown.AnimSlam")],
            ..Default::default()
        }),
        ..Default::default()
    });
    knight_asc.grant_ability(AbilityDef {
        id: "GA.ArcaneShield".into(),
        script_module: Some("abilities/arcane_shield".into()),
        input_key: Some("2".into()),
        ability_tags: vec![GameplayTag::new("Ability.Defense.Shield")],
        activation_blocked_tags: vec![GameplayTag::new("Cooldown.ArcaneShield")],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.ShieldCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -15.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.ShieldCooldown".into(),
            duration_policy: DurationPolicy::Duration(2.5),
            granted_tags: vec![GameplayTag::new("Cooldown.ArcaneShield")],
            ..Default::default()
        }),
        ..Default::default()
    });

    let knight_id = spawn_sample(&mut world, SampleBlueprint {
        name: "KnightPuppet".into(),
        tags: vec!["hero".into(), "puppet".into(), "anim".into()],
        transform: Transform {
            pos: [-0.85, 0.0, 0.05],
            rot_deg: [0.0, 90.0, 0.0],
            scale: [1.0; 3],
        },
        skeleton: Some(SkeletonComp {
            rig: knight_rig,
            skinned: false,
            show_gizmos: true,
            ik_targets: vec![TwoBoneIkTarget {
                name: "RightHandIK".into(),
                root_bone: "RightArm".into(),
                mid_bone: "RightForearm".into(),
                end_bone: "RightHand".into(),
                target_world: [-0.15, 0.85, 0.35],
                pole_world: Some([-0.95, 1.15, 0.65]),
                weight: 1.0,
                enabled: false,
            }],
            ..Default::default()
        }),
        anim_player: Some(AnimPlayerComp {
            enabled: true,
            playing: true,
            speed: 1.0,
            quantize_fps: Some(12.0),
            smooth_root_motion: true,
            default_clip: Some("Idle".into()),
            clips: vec![idle_clip, walk_clip, slam_clip, shield_clip],
            state_machine: Some(knight_sm),
            ..Default::default()
        }),
        ability_system: Some(knight_asc),
        ..Default::default()
    });

    // Helper to spawn articulated puppet limb entities under KnightPuppet
    let mut spawn_limb = |name: &str,
                          pos: [f32; 3],
                          shape: SdfShape,
                          color: [u8; 3],
                          ramp_id: u8,
                          outline_id: u16|
     -> EntityId {
        spawn_sample(&mut world, SampleBlueprint {
            name: name.into(),
            parent: Some(knight_id),
            tags: vec!["puppet_part".into()],
            transform: Transform {
                pos,
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape,
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: None,
                splat_scale: 0.90,
                anisotropy: 0.24,
                jitter: 0.14,
            }),
            material: Some(PixelMaterialComp {
                color,
                ramp_id,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                color_noise: 0.05,
                outline_group_id: outline_id,
                ..Default::default()
            }),
            ..Default::default()
        })
    };

    spawn_limb(
        "KnightPelvis",
        [0.0, 0.56, 0.0],
        SdfShape::RoundBox {
            half_extents: [0.22, 0.14, 0.16],
            radius: 0.04,
        },
        [58, 108, 196],
        3,
        10,
    );
    spawn_limb(
        "KnightLeftLeg",
        [0.13, 0.28, 0.0],
        SdfShape::Capsule {
            radius: 0.09,
            half_height: 0.19,
        },
        [64, 74, 96],
        2,
        11,
    );
    spawn_limb(
        "KnightRightLeg",
        [-0.13, 0.28, 0.0],
        SdfShape::Capsule {
            radius: 0.09,
            half_height: 0.19,
        },
        [64, 74, 96],
        2,
        12,
    );
    spawn_limb(
        "KnightTorso",
        [0.0, 0.90, 0.0],
        SdfShape::RoundBox {
            half_extents: [0.26, 0.24, 0.18],
            radius: 0.05,
        },
        [172, 206, 232],
        1,
        13,
    );
    let head_id = spawn_limb(
        "KnightHead",
        [0.0, 1.32, 0.0],
        SdfShape::RoundBox {
            half_extents: [0.20, 0.20, 0.20],
            radius: 0.06,
        },
        [224, 236, 248],
        1,
        14,
    );
    spawn_limb(
        "KnightLeftArm",
        [0.34, 1.00, 0.0],
        SdfShape::Capsule {
            radius: 0.08,
            half_height: 0.18,
        },
        [76, 134, 218],
        3,
        15,
    );
    spawn_limb(
        "KnightRightArm",
        [-0.34, 1.02, 0.0],
        SdfShape::Capsule {
            radius: 0.085,
            half_height: 0.16,
        },
        [244, 188, 66],
        6,
        16,
    );
    spawn_limb(
        "KnightRightForearm",
        [-0.34, 0.76, 0.08],
        SdfShape::Capsule {
            radius: 0.075,
            half_height: 0.14,
        },
        [184, 204, 224],
        1,
        17,
    );
    spawn_limb(
        "KnightCape",
        [0.0, 0.96, -0.24],
        SdfShape::RoundBox {
            half_extents: [0.22, 0.34, 0.04],
            radius: 0.02,
        },
        [228, 59, 68],
        7,
        18,
    );

    // Crimson helmet crest plume (rigidly parented to KnightHead)
    spawn_sample(&mut world, SampleBlueprint {
        name: "KnightPlume".into(),
        parent: Some(head_id),
        tags: vec!["puppet_part".into()],
        transform: Transform {
            pos: [0.0, 0.24, -0.04],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.05, 0.12, 0.18],
                radius: 0.03,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.88,
            anisotropy: 0.22,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [232, 68, 86],
            ramp_id: 7,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.04,
            outline_group_id: 14,
            ..Default::default()
        }),
        ..Default::default()
    });

    // Socket-attached Warhammer (follows WeaponSocket on RightHand!)
    let hammer_id = spawn_sample(&mut world, SampleBlueprint {
        name: "KnightWarhammer".into(),
        parent: Some(knight_id),
        tags: vec!["weapon".into(), "socket".into()],
        transform: Transform {
            pos: [-0.34, 0.56, 0.40],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.16, 0.16, 0.28],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.90,
            anisotropy: 0.22,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [254, 174, 52],
            ramp_id: 6,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 19,
            ..Default::default()
        }),
        bone_socket: Some(BoneSocketComp {
            skeleton_entity: None,
            socket_name: "WeaponSocket".into(),
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "WarhammerShaft".into(),
        parent: Some(hammer_id),
        tags: vec!["weapon".into()],
        transform: Transform {
            pos: [0.0, 0.0, -0.28],
            rot_deg: [90.0, 0.0, 0.0],
            scale: [1.0; 3],
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Cylinder {
                radius: 0.045,
                half_height: 0.30,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.88,
            anisotropy: 0.22,
            jitter: 0.10,
        }),
        material: Some(PixelMaterialComp {
            color: [148, 88, 56],
            ramp_id: 4,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 19,
            ..Default::default()
        }),
        ..Default::default()
    });

    // Socket-attached Kite Shield (follows ShieldSocket on LeftArm!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "KnightShield".into(),
        parent: Some(knight_id),
        tags: vec!["shield".into(), "socket".into()],
        transform: Transform {
            pos: [0.48, 0.94, 0.14],
            rot_deg: [0.0, 15.0, 0.0],
            scale: [1.0; 3],
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.05, 0.28, 0.22],
                radius: 0.03,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.90,
            anisotropy: 0.22,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [68, 198, 255],
            ramp_id: 3,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.05,
            outline_group_id: 20,
            ..Default::default()
        }),
        bone_socket: Some(BoneSocketComp {
            skeleton_entity: None,
            socket_name: "ShieldSocket".into(),
            ..Default::default()
        }),
        ..Default::default()
    });

    // 3. Continuous GPU-Skinned Slime Sculpture (single organic SDF capsule deformed via skin_splats.wgsl!)
    let slime_rig = SkeletonRig {
        name: "SkinnedSlimeRig".into(),
        bones: vec![
            BoneDef {
                name: "SlimeBase".into(),
                parent: None,
                rest_pos: [0.0, -0.75, 0.0],
                ..Default::default()
            },
            BoneDef {
                name: "SlimeMid".into(),
                parent: Some(0),
                rest_pos: [0.0, 0.75, 0.0],
                ..Default::default()
            },
            BoneDef {
                name: "SlimeTip".into(),
                parent: Some(1),
                rest_pos: [0.0, 0.75, 0.0],
                ..Default::default()
            },
        ],
        sockets: vec![],
        weight_zones: vec![
            WeightZone {
                bone_name: "SlimeBase".into(),
                p0: [0.0, -0.98, 0.0],
                p1: [0.0, -0.30, 0.0],
                radius: 0.48,
                falloff: 0.45,
                weight: 1.0,
            },
            WeightZone {
                bone_name: "SlimeMid".into(),
                p0: [0.0, -0.35, 0.0],
                p1: [0.0, 0.35, 0.0],
                radius: 0.48,
                falloff: 0.45,
                weight: 1.0,
            },
            WeightZone {
                bone_name: "SlimeTip".into(),
                p0: [0.0, 0.30, 0.0],
                p1: [0.0, 0.98, 0.0],
                radius: 0.48,
                falloff: 0.45,
                weight: 1.0,
            },
        ],
    };
    let wobble_clip = AnimClip {
        name: "Wobble".into(),
        duration: 1.00,
        looping: true,
        quantize_fps: None,
        tracks: vec![
            BoneTrack {
                bone_name: "SlimeMid".into(),
                keyframes: vec![
                    Keyframe {
                        time: 0.0,
                        pos: None,
                        rot_deg: Some([0.0, 0.0, -28.0]),
                        scale: Some([1.14, 0.88, 1.14]),
                        easing: Easing::EaseInOut,
                    },
                    Keyframe {
                        time: 0.50,
                        pos: None,
                        rot_deg: Some([0.0, 0.0, 28.0]),
                        scale: Some([0.90, 1.12, 0.90]),
                        easing: Easing::EaseInOut,
                    },
                    Keyframe {
                        time: 1.00,
                        pos: None,
                        rot_deg: Some([0.0, 0.0, -28.0]),
                        scale: Some([1.14, 0.88, 1.14]),
                        easing: Easing::Linear,
                    },
                ],
            },
            BoneTrack {
                bone_name: "SlimeTip".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [14.0, 0.0, -34.0], Easing::EaseInOut),
                    Keyframe::rot(0.50, [-14.0, 0.0, 34.0], Easing::EaseInOut),
                    Keyframe::rot(1.00, [14.0, 0.0, -34.0], Easing::Linear),
                ],
            },
        ],
        notifies: vec![],
    };

    spawn_sample(&mut world, SampleBlueprint {
        name: "SkinnedSlime".into(),
        tags: vec!["skinned".into(), "slime".into(), "anim".into()],
        transform: Transform {
            pos: [-0.15, 0.98, -1.15],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.36,
                half_height: 0.62,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: None,
            splat_scale: 0.92,
            anisotropy: 0.28,
            jitter: 0.16,
        }),
        material: Some(PixelMaterialComp {
            color: [68, 232, 146],
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 30,
            ..Default::default()
        }),
        skeleton: Some(SkeletonComp {
            rig: slime_rig,
            skinned: true,
            show_gizmos: true,
            ..Default::default()
        }),
        anim_player: Some(AnimPlayerComp {
            enabled: true,
            playing: true,
            speed: 1.0,
            quantize_fps: Some(12.0),
            smooth_root_motion: true,
            default_clip: Some("Wobble".into()),
            clips: vec![wobble_clip],
            state_machine: None,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 4. Interactive MPM Elastic Jelly Target (in Knight's warhammer slam zone + GAS Health target!)
    let mut jelly_asc = AbilitySystemComp::combat_starter(150.0, 0.0, 0.0);
    jelly_asc.initial_tags.push(GameplayTag::new("Faction.Target"));
    spawn_sample(&mut world, SampleBlueprint {
        name: "SlimeTargetJelly".into(),
        tags: vec!["mpm".into(), "elastic".into(), "target".into()],
        transform: Transform {
            pos: [0.65, 0.45, 0.15],
            ..Default::default()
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
            anisotropy: 0.26,
            jitter: 0.16,
        }),
        material: Some(PixelMaterialComp {
            color: [246, 117, 155],
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 40,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Elastic,
            youngs_modulus: 900.0,
            poissons_ratio: 0.30,
            density: 1.0,
            fill_interior: true,
            ..Default::default()
        }),
        ability_system: Some(jelly_asc),
        ..Default::default()
    });

    // 5. SunLight
    spawn_sample(&mut world, SampleBlueprint {
        name: "SunLight".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [2.8, 3.8, 2.2],
            rot_deg: [-42.0, 38.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.96, 0.90],
            intensity: 0.95,
            ambient: 0.36,
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 6. MainCamera (crisp isometric framing of Puppet + SkinnedSlime + MPM Jelly Target)
    spawn_sample(&mut world, SampleBlueprint {
        name: "MainCamera".into(),
        tags: vec!["camera".into(), "main".into()],
        transform: Transform {
            pos: [5.4, 4.4, 5.4],
            rot_deg: [-30.0, 45.0, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: engine_core::camera::ProjectionMode::Orthographic,
            fov_y_deg: 38.0,
            ortho_half_height: 2.35,
            near: 0.1,
            far: 150.0,
            focus_distance: 9.0,
            is_primary: true,
            ..Default::default()

        }),
        ..Default::default()
    });

    world
}

/// Built-in flagship Terrain showcase (`terrain_valley`):
/// - `64×64` terraced highland valley (`16×16` chunks = 16 chunks) with Ink Studio contour ribbons,
///   automatic cliff-face splat fill, winding `ValleyRiver` spline (Flow Map + turquoise water + foam),
///   `VillageRoad` dirt path spline, and biome-filtered grass/reed/pebble/pine scatter;
/// - Hybrid 3D SDF `StoneArchway` landmark straddling the riverbank;
/// - Playable `KnightPuppet` with `GA.CraterSlam` (`scripts/abilities/crater_slam.luau`, key `1`)
///   + Footstep/Slam AnimNotifies driving GPU `TerrainTrails`;
/// - Upstream MPM Fluid stream + slope-rolling Elastic Jelly & Snow balls + DynamicRigid boulder.
pub fn preset_terrain_valley() -> GameWorld {
    use engine_anim::{
        AnimClip, AnimNotifyEvent, AnimNotifyKind, AnimParamValue, AnimPlayerComp, AnimState,
        AnimStateMachine, AnimTransition, BoneDef, BoneSocketComp, BoneTrack, Easing, Keyframe,
        SkeletonComp, SkeletonRig, SocketDef, TransitionCondition,
    };
    use engine_gas::{
        AbilityDef, AbilitySystemComp, DurationPolicy, GameplayEffectDef, GameplayEffectModifier,
        GameplayTag, ModifierMagnitude, ModifierOp,
    };
    use engine_terrain::{
        TerrainComp, TerrainGenConfig, TerrainSpline, TerrainSplineKind, TerrainTrailConfig,
    };

    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Terrain Valley Showcase".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.16, 0.24, 0.38],
    });

    let mut valley_tc = TerrainComp::new(TerrainGenConfig {
        seed: 2026,
        grid_x: 64,
        grid_z: 64,
        cell_size: 0.22,
        chunk_size: 16,
        amplitude: 2.65,
        frequency: 0.16,
        octaves: 4,
        ridge_weight: 0.36,
        terrace_steps: Some(6),
        island_falloff: 0.0,
        erosion_iterations: 8,
        water_level: Some(-0.62),
        contour_enabled: true,
        contour_step: 0.42,
        cliff_fill_enabled: true,
        scatter_enabled: true,
        scatter_density: 0.95,
        splat_scale: 1.08,
        outline_group_id: 200,
        ..TerrainGenConfig::default()
    });
    valley_tc.splines = vec![
        TerrainSpline {
            name: "ValleyRiver".into(),
            kind: TerrainSplineKind::River,
            points_xz: vec![
                [-6.4, -5.2],
                [-3.2, -2.4],
                [-0.4, -0.3],
                [2.6, 1.9],
                [6.2, 5.0],
            ],
            spline3d: None,
            width: 1.15,
            falloff: 0.95,
            depth: 1.05,
            biome_id: 5,
            flow_speed: 2.4,
        },
        TerrainSpline {
            name: "VillageRoad".into(),
            kind: TerrainSplineKind::Road,
            points_xz: vec![
                [-5.6, 4.2],
                [-2.4, 2.3],
                [0.4, 1.8],
                [3.4, -0.6],
                [5.8, -3.4],
            ],
            spline3d: None,
            width: 0.85,
            falloff: 0.65,
            depth: 0.14,
            biome_id: 1,
            flow_speed: 0.0,
        },
    ];
    valley_tc.trails_config = TerrainTrailConfig {
        enabled: true,
        max_contacts: 64,
        decay_seconds: 6.5,
        ripple_speed: 1.8,
        print_depth: 0.055,
        press_displacement: 0.20,
    };
    valley_tc.ensure_grid();

    let h_at = |x: f32, z: f32| -> f32 { valley_tc.sample_world(Mat4::IDENTITY, x, z).height };

    spawn_sample(&mut world, SampleBlueprint {
        name: "ValleyTerrain".into(),
        tags: vec!["terrain".into(), "ground".into(), "valley".into()],
        terrain: Some(valley_tc.clone()),
        ..Default::default()
    });

    // 2. Hybrid 3D SDF Landmark: mossy stone archway framing the village road crossing!
    let arch_x = 2.45;
    let arch_z = -0.35;
    let arch_y = h_at(arch_x, arch_z);
    let arch_id = spawn_sample(&mut world, SampleBlueprint {
        name: "StoneArchway".into(),
        tags: vec!["landmark".into(), "csg".into(), "sdf".into()],
        transform: Transform {
            pos: [arch_x, arch_y + 0.95, arch_z],
            rot_deg: [0.0, -36.0, 0.0],
            scale: [1.0; 3],
        },
        csg_group: Some(CsgGroupComp::default()),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "ArchFrame".into(),
        parent: Some(arch_id),
        transform: Transform::default(),
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.95, 1.05, 0.28],
                radius: 0.08,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.11),
            splat_scale: 0.95,
            anisotropy: 0.25,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [148, 152, 162],
            color_alt: Some([112, 118, 128]),
            color_noise: 0.14,
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.99,
            outline_group_id: 55,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "ArchCutout".into(),
        parent: Some(arch_id),
        transform: Transform {
            pos: [0.0, -0.22, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.56,
                half_height: 0.52,
            },
            op: CsgOp::Subtract,
            modifiers: Vec::new(),
            res_override: Some(0.11),
            ..Default::default()
        }),
        ..Default::default()
    });

    // 3. Playable Articulated KnightPuppet with `GA.CraterSlam` (key `1`) + Footstep/Slam notifies
    let knight_x = -1.75;
    let knight_z = 1.95;
    let knight_y = h_at(knight_x, knight_z);
    let knight_rig = SkeletonRig {
        name: "ValleyKnightRig".into(),
        bones: vec![
            BoneDef {
                name: "Root".into(),
                parent: None,
                rest_pos: [0.0, 0.0, 0.0],
                bound_entity_name: None,
                ..Default::default()
            },
            BoneDef {
                name: "Torso".into(),
                parent: Some(0),
                rest_pos: [0.0, 0.52, 0.0],
                bound_entity_name: Some("ValleyKnightTorso".into()),
                ..Default::default()
            },
            BoneDef {
                name: "Head".into(),
                parent: Some(1),
                rest_pos: [0.0, 0.52, 0.0],
                bound_entity_name: Some("ValleyKnightHead".into()),
                ..Default::default()
            },
            BoneDef {
                name: "ArmR".into(),
                parent: Some(1),
                rest_pos: [0.38, 0.16, 0.0],
                rest_rot_deg: [0.0, 0.0, -14.0],
                bound_entity_name: Some("ValleyKnightArmR".into()),
                ..Default::default()
            },
        ],
        sockets: vec![SocketDef {
            name: "WeaponR".into(),
            bone_name: "ArmR".into(),
            local_pos: [0.18, -0.32, 0.12],
            local_rot_deg: [12.0, 0.0, 0.0],
            local_scale: [1.0; 3],
        }],
        weight_zones: vec![],
    };
    let idle_clip = AnimClip {
        name: "Idle".into(),
        duration: 1.2,
        looping: true,
        quantize_fps: None,
        tracks: vec![
            BoneTrack {
                bone_name: "Torso".into(),
                keyframes: vec![
                    Keyframe {
                        time: 0.0,
                        pos: Some([0.0, 0.52, 0.0]),
                        rot_deg: Some([0.0, 0.0, 0.0]),
                        scale: None,
                        easing: Easing::EaseInOut,
                    },
                    Keyframe {
                        time: 0.6,
                        pos: Some([0.0, 0.56, 0.0]),
                        rot_deg: Some([3.0, 4.0, 0.0]),
                        scale: None,
                        easing: Easing::EaseInOut,
                    },
                    Keyframe {
                        time: 1.2,
                        pos: Some([0.0, 0.52, 0.0]),
                        rot_deg: Some([0.0, 0.0, 0.0]),
                        scale: None,
                        easing: Easing::Linear,
                    },
                ],
            },
            BoneTrack {
                bone_name: "ArmR".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [0.0, 0.0, -14.0], Easing::EaseInOut),
                    Keyframe::rot(0.6, [-10.0, 0.0, -22.0], Easing::EaseInOut),
                    Keyframe::rot(1.2, [0.0, 0.0, -14.0], Easing::Linear),
                ],
            },
        ],
        notifies: vec![AnimNotifyEvent {
            time: 0.6,
            kind: AnimNotifyKind::GameplayCue,
            tag: "Cue.Footstep.Ground".into(),
            magnitude: 0.8,
            payload: serde_json::Value::Null,
        }],
    };
    let slam_clip = AnimClip {
        name: "Attack_Slam".into(),
        duration: 0.62,
        looping: false,
        quantize_fps: None,
        tracks: vec![
            BoneTrack {
                bone_name: "Torso".into(),
                keyframes: vec![
                    Keyframe {
                        time: 0.0,
                        pos: Some([0.0, 0.52, 0.0]),
                        rot_deg: Some([-14.0, -12.0, 0.0]),
                        scale: None,
                        easing: Easing::EaseOut,
                    },
                    Keyframe {
                        time: 0.18,
                        pos: Some([0.0, 0.64, 0.0]),
                        rot_deg: Some([-22.0, -18.0, 0.0]),
                        scale: None,
                        easing: Easing::EaseIn,
                    },
                    Keyframe {
                        time: 0.28,
                        pos: Some([0.0, 0.44, 0.12]),
                        rot_deg: Some([28.0, 14.0, 0.0]),
                        scale: None,
                        easing: Easing::EaseOut,
                    },
                    Keyframe {
                        time: 0.62,
                        pos: Some([0.0, 0.52, 0.0]),
                        rot_deg: Some([0.0, 0.0, 0.0]),
                        scale: None,
                        easing: Easing::EaseInOut,
                    },
                ],
            },
            BoneTrack {
                bone_name: "ArmR".into(),
                keyframes: vec![
                    Keyframe::rot(0.0, [-30.0, 0.0, -20.0], Easing::EaseOut),
                    Keyframe::rot(0.18, [-135.0, 0.0, -18.0], Easing::EaseIn),
                    Keyframe::rot(0.28, [68.0, 0.0, -8.0], Easing::EaseOut),
                    Keyframe::rot(0.62, [0.0, 0.0, -14.0], Easing::EaseInOut),
                ],
            },
        ],
        notifies: vec![AnimNotifyEvent {
            time: 0.26,
            kind: AnimNotifyKind::GameplayEvent,
            tag: "Notify.Slam.Impact".into(),
            magnitude: 1.5,
            payload: serde_json::json!({ "ability": "GA.CraterSlam" }),
        }],
    };
    let knight_sm = AnimStateMachine {
        entry_state: "Idle".into(),
        states: vec![
            AnimState {
                name: "Idle".into(),
                clip_name: "Idle".into(),
                speed: 1.0,
                looping: Some(true),
            },
            AnimState {
                name: "Attack_Slam".into(),
                clip_name: "Attack_Slam".into(),
                speed: 1.0,
                looping: Some(false),
            },
        ],
        transitions: vec![
            AnimTransition {
                from_state: "*".into(),
                to_state: "Attack_Slam".into(),
                crossfade_duration: 0.08,
                priority: 10,
                conditions: vec![TransitionCondition::Trigger {
                    param: "Attack".into(),
                }],
            },
            AnimTransition {
                from_state: "Attack_Slam".into(),
                to_state: "Idle".into(),
                crossfade_duration: 0.14,
                priority: 5,
                conditions: vec![TransitionCondition::ExitTime { normalized: 0.95 }],
            },
        ],
        initial_params: std::collections::BTreeMap::from([(
            "Attack".into(),
            AnimParamValue::Trigger(false),
        )]),
    };

    let mut knight_asc = AbilitySystemComp::combat_starter(220.0, 120.0, 28.0);
    knight_asc.initial_tags.push(GameplayTag::new("Faction.Player"));
    knight_asc.grant_ability(AbilityDef {
        id: "GA.CraterSlam".into(),
        script_module: Some("abilities/crater_slam".into()),
        input_key: Some("1".into()),
        ability_tags: vec![GameplayTag::new("Ability.CraterSlam")],
        activation_blocked_tags: vec![
            GameplayTag::new("State.Debuff.Stun"),
            GameplayTag::new("Cooldown.CraterSlam"),
        ],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.CraterSlamCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -15.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.CraterSlamCooldown".into(),
            duration_policy: DurationPolicy::Duration(1.2),
            granted_tags: vec![GameplayTag::new("Cooldown.CraterSlam")],
            ..Default::default()
        }),
        ..Default::default()
    });

    let knight_id = spawn_sample(&mut world, SampleBlueprint {
        name: "KnightPuppet".into(),
        tags: vec!["player".into(), "hero".into(), "anim".into(), "gas".into()],
        transform: Transform {
            pos: [knight_x, knight_y, knight_z],
            rot_deg: [0.0, 99.0, 0.0],
            scale: [1.0; 3],
        },
        skeleton: Some(SkeletonComp {
            rig: knight_rig,
            skinned: false,
            show_gizmos: true,
            ..Default::default()
        }),
        anim_player: Some(AnimPlayerComp {
            enabled: true,
            playing: true,
            speed: 1.0,
            quantize_fps: Some(12.0),
            smooth_root_motion: true,
            default_clip: Some("Idle".into()),
            clips: vec![idle_clip, slam_clip],
            state_machine: Some(knight_sm),
            ..Default::default()
        }),
        ability_system: Some(knight_asc),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "ValleyKnightTorso".into(),
        parent: Some(knight_id),
        transform: Transform {
            pos: [0.0, 0.52, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.24, 0.30, 0.18],
                radius: 0.06,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.92,
            anisotropy: 0.25,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [66, 134, 244],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.99,
            outline_group_id: 11,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "ValleyKnightHead".into(),
        parent: Some(knight_id),
        transform: Transform {
            pos: [0.0, 1.04, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.22 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.92,
            anisotropy: 0.25,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [248, 212, 136],
            ramp_id: 1,
            footprint: FootprintShape::HardDisc,
            opacity: 0.99,
            outline_group_id: 12,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "ValleyKnightArmR".into(),
        parent: Some(knight_id),
        transform: Transform {
            pos: [0.38, 0.68, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.11,
                half_height: 0.24,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.92,
            anisotropy: 0.25,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [196, 206, 224],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.99,
            outline_group_id: 13,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "ValleyWarhammer".into(),
        parent: Some(knight_id),
        bone_socket: Some(BoneSocketComp {
            skeleton_entity: None,
            socket_name: "WeaponR".into(),
            ..Default::default()
        }),
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.16, 0.28, 0.16],
                radius: 0.04,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.92,
            anisotropy: 0.25,
            jitter: 0.12,
        }),
        material: Some(PixelMaterialComp {
            color: [236, 174, 58],
            ramp_id: 3,
            footprint: FootprintShape::Square,
            opacity: 0.99,
            outline_group_id: 14,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 4. Unified 6-Material MPM Valley Actors (flow down river + roll down terraced slopes!)
    let fluid_x = -3.6;
    let fluid_z = -2.8;
    let fluid_y = h_at(fluid_x, fluid_z).max(-0.1) + 0.65;
    spawn_sample(&mut world, SampleBlueprint {
        name: "RiverFluidStream".into(),
        tags: vec!["mpm".into(), "fluid".into(), "water".into()],
        transform: Transform {
            pos: [fluid_x, fluid_y, fluid_z],
            ..Default::default()
        },
        particle_volume: Some(ParticleVolumeComp {
            half_extents: [0.68, 0.32, 0.68],
            count: 220,
            radius: 0.095,
            seed: 901,
        }),
        material: Some(PixelMaterialComp {
            color: [66, 224, 248],
            color_alt: Some([175, 246, 255]),
            color_noise: 0.12,
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.95,
            outline_group_id: 31,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Fluid,
            youngs_modulus: 320.0,
            poissons_ratio: 0.35,
            density: 1.0,
            initial_velocity: [0.9, -0.3, 0.7],
            fill_interior: false,
            ..Default::default()
        }),
        ..Default::default()
    });

    let jelly_x = -0.75;
    let jelly_z = 1.65;
    let jelly_y = h_at(jelly_x, jelly_z) + 0.48;
    let mut jelly_asc = AbilitySystemComp::combat_starter(150.0, 0.0, 0.0);
    jelly_asc.initial_tags.push(GameplayTag::new("Faction.Target"));
    spawn_sample(&mut world, SampleBlueprint {
        name: "ValleyJellyBall".into(),
        tags: vec!["mpm".into(), "elastic".into(), "target".into()],
        transform: Transform {
            pos: [jelly_x, jelly_y, jelly_z],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.42 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.11),
            splat_scale: 0.94,
            anisotropy: 0.25,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [248, 108, 148],
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.99,
            outline_group_id: 32,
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
        ability_system: Some(jelly_asc),
        ..Default::default()
    });

    let snow_x = 2.6;
    let snow_z = -3.4;
    let snow_y = h_at(snow_x, snow_z) + 0.50;
    spawn_sample(&mut world, SampleBlueprint {
        name: "HighlandSnowball".into(),
        tags: vec!["mpm".into(), "snow".into()],
        transform: Transform {
            pos: [snow_x, snow_y, snow_z],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.40 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.11),
            splat_scale: 0.94,
            anisotropy: 0.25,
            jitter: 0.15,
        }),
        material: Some(PixelMaterialComp {
            color: [240, 246, 255],
            ramp_id: 0,
            footprint: FootprintShape::HardDisc,
            opacity: 0.99,
            outline_group_id: 33,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Snow,
            youngs_modulus: 1200.0,
            poissons_ratio: 0.25,
            density: 0.85,
            fill_interior: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    let rock_x = -2.6;
    let rock_z = -0.35;
    let rock_y = h_at(rock_x, rock_z) + 0.45;
    spawn_sample(&mut world, SampleBlueprint {
        name: "RiverbankBoulder".into(),
        tags: vec!["mpm".into(), "rigid".into()],
        transform: Transform {
            pos: [rock_x, rock_y, rock_z],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.32, 0.30, 0.32],
                radius: 0.08,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.11),
            splat_scale: 0.94,
            anisotropy: 0.25,
            jitter: 0.16,
        }),
        material: Some(PixelMaterialComp {
            color: [192, 134, 86],
            ramp_id: 4,
            footprint: FootprintShape::Square,
            opacity: 0.99,
            outline_group_id: 34,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::DynamicRigid,
            youngs_modulus: 2200.0,
            density: 1.5,
            fill_interior: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 5. Golden Afternoon SunLight
    spawn_sample(&mut world, SampleBlueprint {
        name: "SunLight".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [6.0, 9.0, 4.5],
            rot_deg: [-44.0, 36.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.95, 0.86],
            intensity: 1.0,
            ambient: 0.38,
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 6. MainCamera (crisp elevated 3/4 isometric panorama framing the entire terraced valley!)
    spawn_sample(&mut world, SampleBlueprint {
        name: "MainCamera".into(),
        tags: vec!["camera".into(), "main".into()],
        transform: Transform {
            pos: [10.6, 9.6, 11.4],
            rot_deg: [-35.0, 43.0, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: engine_core::camera::ProjectionMode::Orthographic,
            fov_y_deg: 40.0,
            ortho_half_height: 6.45,
            near: 0.1,
            far: 120.0,
            focus_distance: 15.8,
            is_primary: true,
            ..Default::default()

        }),
        ..Default::default()
    });

    world.rebuild_children_and_transforms();
    world
}

/// Phase 1–4 Ink Studio Modeling & Procedural Showcase:
/// Combines 3D Extruded Text (`SPLAX`), `VoxelSurface` Orb, `FacetedSurface` Gem,
/// Procedural `VegetationComp` (Billow Tree + Conifer Pine + Climbing Vine),
/// `GeoFormComp` (Layered Rock + Crystal Cluster),
/// `ArchBuildComp` (Stone Arch + Stairs),
/// and `CableAndClothComp` (Bistro Light String + Striped Café Awning + Banner).
pub fn preset_modeling_showcase() -> GameWorld {
    use engine_ecs::world::EntityBlueprint;
    use engine_splat::proc_generators::{
        ArchBuildComp, ArchKind, CableAndClothComp, CableClothKind, CanopyStyle, GeoFormComp,
        GeoFormKind, VegetationComp, VegetationKind,
    };
    use engine_splat::sdf::VoxelSurfaceStyle;
    use engine_splat::text_sdf::TextAlign;

    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX Ink-Inspired Modeling & Procedural Showcase".to_string(),
        default_res: 0.08,
        default_palette: Some("vintage_sunlit".to_string()),
        background: [0.16, 0.24, 0.36],
    });

    // Ground courtyard platform
    spawn_sample(&mut world, SampleBlueprint {
        name: "CourtyardPlaza".into(),
        transform: Transform { pos: [0.0, -0.22, 0.0], ..Default::default() },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox { half_extents: [6.8, 0.22, 5.2], radius: 0.05 },
            op: CsgOp::Union,
            res_override: Some(0.14),
            ..Default::default()
        }),
        material: Some(PixelMaterialComp {
            color: [148, 138, 122],
            color_alt: Some([126, 118, 106]),
            color_noise: 0.08,
            footprint: FootprintShape::Square,
            roughness: 0.82,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 1. Center Archway + Stairs (ArchBuildComp / K.build)
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "HeroStoneArch".into(),
            transform: Transform { pos: [0.0, 0.0, -1.6], ..Default::default() },
            ..Default::default()
        }
        .with_comp("arch_build", &ArchBuildComp {
            kind: ArchKind::Arch,
            width: 3.4,
            height: 3.5,
            depth: 0.72,
            segments: 11,
            thickness: 0.48,
            primary_color: [204, 186, 158],
            trim_color: [152, 136, 118],
            splat_res: 0.075,
            ..Default::default()
        }),
    );
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "EntranceStairs".into(),
            transform: Transform { pos: [0.0, 0.0, -0.35], ..Default::default() },
            ..Default::default()
        }
        .with_comp("arch_build", &ArchBuildComp {
            kind: ArchKind::Stairs,
            width: 2.4,
            height: 0.72,
            depth: 1.5,
            segments: 5,
            primary_color: [182, 168, 148],
            trim_color: [138, 126, 112],
            splat_res: 0.075,
            ..Default::default()
        }),
    );

    // 2. 3D Extruded "SPLAX" Signboard hovering above the archway (TextExtrude)
    spawn_sample(&mut world, SampleBlueprint {
        name: "SignText3D".into(),
        transform: Transform { pos: [0.0, 4.15, -1.55], ..Default::default() },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::TextExtrude {
                text: "SPLAX".into(),
                font_path: None,
                size: 0.92,
                depth: 0.22,
                bevel: 0.03,
                letter_spacing: 0.08,
                align: TextAlign::Center,
            },
            op: CsgOp::Union,
            res_override: Some(0.055),
            ..Default::default()
        }),
        material: Some(PixelMaterialComp {
            color: [248, 198, 72],
            metallic: 0.65,
            roughness: 0.28,
            footprint: FootprintShape::Square,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 3. Bistro Light String & Striped Café Awning + Banner (CableAndClothComp / K.xpbd)
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "BistroLightString".into(),
            transform: Transform { pos: [0.0, 0.0, 0.8], ..Default::default() },
            ..Default::default()
        }
        .with_comp("cable_cloth", &CableAndClothComp {
            kind: CableClothKind::LightString,
            start_pos: [-4.2, 3.1, -0.6],
            end_pos: [4.2, 3.1, -0.6],
            sag: 0.68,
            segments: 24,
            bulb_count: 9,
            bulb_emissive: 1.4,
            accent_color: [255, 224, 128],
            splat_res: 0.055,
            ..Default::default()
        }),
    );
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "CafeAwning".into(),
            transform: Transform { pos: [-3.4, 2.2, -1.3], ..Default::default() },
            ..Default::default()
        }
        .with_comp("cable_cloth", &CableAndClothComp {
            kind: CableClothKind::Awning,
            cloth_width: 2.3,
            cloth_height: 1.25,
            primary_color: [194, 48, 52],
            accent_color: [246, 238, 224],
            splat_res: 0.06,
            ..Default::default()
        }),
    );
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "CourtyardBanner".into(),
            transform: Transform { pos: [1.65, 2.75, -1.2], ..Default::default() },
            ..Default::default()
        }
        .with_comp("cable_cloth", &CableAndClothComp {
            kind: CableClothKind::Banner,
            cloth_width: 0.72,
            cloth_height: 1.65,
            primary_color: [52, 82, 158],
            accent_color: [242, 196, 68],
            splat_res: 0.055,
            ..Default::default()
        }),
    );

    // 4. Stylized Billow Tree, Conifer Pine & Climbing Vine (VegetationComp / K.grow)
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "BillowTree".into(),
            transform: Transform { pos: [-4.1, 0.0, 1.35], ..Default::default() },
            ..Default::default()
        }
        .with_comp("vegetation", &VegetationComp {
            kind: VegetationKind::Tree,
            canopy_style: CanopyStyle::BillowCloud,
            height: 3.6,
            canopy_radius: 1.55,
            seed: 42,
            splat_res: 0.08,
            ..Default::default()
        }),
    );
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "PineTree".into(),
            transform: Transform { pos: [4.2, 0.0, -1.9], ..Default::default() },
            ..Default::default()
        }
        .with_comp("vegetation", &VegetationComp {
            kind: VegetationKind::Tree,
            canopy_style: CanopyStyle::ConiferTiers,
            height: 4.1,
            canopy_radius: 1.35,
            leaf_color: [44, 102, 58],
            leaf_tip_color: [96, 162, 92],
            seed: 19,
            splat_res: 0.08,
            ..Default::default()
        }),
    );
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "ArchVine".into(),
            transform: Transform { pos: [-1.45, 0.0, -1.25], ..Default::default() },
            ..Default::default()
        }
        .with_comp("vegetation", &VegetationComp {
            kind: VegetationKind::SurfaceVine,
            height: 2.8,
            canopy_radius: 0.55,
            seed: 7,
            splat_res: 0.065,
            ..Default::default()
        }),
    );

    // 5. Geological Cluster: Crystal Cluster + Layered Rock (GeoFormComp)
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "QuartzCrystals".into(),
            transform: Transform { pos: [3.4, 0.0, 1.4], ..Default::default() },
            ..Default::default()
        }
        .with_comp("geo_form", &GeoFormComp {
            kind: GeoFormKind::CrystalCluster,
            size: [1.5, 1.9, 1.5],
            primary_color: [72, 168, 236],
            secondary_color: [204, 242, 255],
            seed: 55,
            splat_res: 0.065,
            ..Default::default()
        }),
    );
    let _ = world.spawn_blueprint(
        EntityBlueprint {
            name: "StratifiedRock".into(),
            transform: Transform { pos: [-2.1, 0.0, 2.3], ..Default::default() },
            ..Default::default()
        }
        .with_comp("geo_form", &GeoFormComp {
            kind: GeoFormKind::LayeredRock,
            size: [1.7, 1.1, 1.4],
            snow_cap: 0.35,
            seed: 108,
            splat_res: 0.07,
            ..Default::default()
        }),
    );

    // 6. VoxelSurface Orb & FacetedSurface Gem on foreground pedestals (Phase 2.1 Modifiers)
    spawn_sample(&mut world, SampleBlueprint {
        name: "VoxelSurfaceOrb".into(),
        transform: Transform { pos: [-1.45, 0.72, 1.35], ..Default::default() },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.68 },
            modifiers: vec![SdfModifier::VoxelSurface {
                cell_size: 0.16,
                bevel: 0.018,
                style: VoxelSurfaceStyle::Cubes,
            }],
            op: CsgOp::Union,
            res_override: Some(0.055),
            ..Default::default()
        }),
        material: Some(PixelMaterialComp {
            color: [96, 204, 148],
            footprint: FootprintShape::Square,
            roughness: 0.45,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "FacetedSurfaceGem".into(),
        transform: Transform { pos: [1.45, 0.72, 1.35], ..Default::default() },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.68 },
            modifiers: vec![SdfModifier::FacetedSurface {
                facet_size: 0.30,
                angular_quant_deg: 24.0,
                ridge_darken: 0.25,
            }],
            op: CsgOp::Union,
            res_override: Some(0.055),
            ..Default::default()
        }),
        material: Some(PixelMaterialComp {
            color: [226, 118, 168],
            metallic: 0.25,
            roughness: 0.24,
            footprint: FootprintShape::Square,
            ..Default::default()
        }),
        ..Default::default()
    });

    // Sun + Sky + Warm LightString Point Light + Camera
    spawn_sample(&mut world, SampleBlueprint {
        name: "SunLight".into(),
        transform: Transform { rot_deg: [-42.0, 38.0, 0.0], ..Default::default() },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.94, 0.82],
            intensity: 1.25,
            ambient: 0.24,
            cast_shadows: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "SkyLight".into(),
        sky_light: Some(SkyLightComp {
            intensity: 0.78,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "FestoonWarmGlow".into(),
        transform: Transform { pos: [0.0, 2.5, 0.4], ..Default::default() },
        point_light: Some(PointLightComp {
            color: [1.0, 0.80, 0.42],
            intensity: 12.0,
            radius: 10.0,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "MainCamera".into(),
        transform: Transform {
            pos: [0.0, 4.6, 10.8],
            rot_deg: [-16.0, 0.0, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: engine_core::camera::ProjectionMode::Perspective,
            fov_y_deg: 42.0,
            near: 0.1,
            far: 120.0,
            focus_distance: 11.2,
            is_primary: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    world.rebuild_children_and_transforms();
    world
}
