use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_core::render_settings::AnimMode;
use engine_ecs::components::{
    CameraComp, CsgGroupComp, DirectionalLightComp, EntityId, ParticleVolumeComp,
    PixelMaterialComp, ProceduralAnimComp, ProceduralSdfComp, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_splat::scene_script::{ParticleVolume, SceneScript, SolidNode};
use engine_splat::sdf::CsgOp;
use glam::Vec3;

/// External compatibility importer converting a legacy Ink-Studio-style declarative `SceneScript`
/// into CodeClaw's decoupled orthogonal ECS `GameWorld`:
/// - Splits monolithic `SolidNode` -> `Transform` + `ProceduralSdfComp` + `PixelMaterialComp` + optional `ProceduralAnimComp`
/// - Splits `ParticleVolume` -> `Transform` + `ParticleVolumeComp` + `PixelMaterialComp` + optional `ProceduralAnimComp`
/// - When the script contains cross-solid CSG boolean operations (`Subtract`, `Intersect`, `SmoothUnion`, `SmoothSubtract`),
///   automatically wraps those solids under an explicit `CsgGroupComp` parent container so CSG sculpting works identically
///   while independent entities outside CSG groups remain standalone and zero-rebake instanced.
pub fn import_scene_script(script: &SceneScript) -> GameWorld {
    let meta = SceneMeta {
        name: script.name.clone(),
        default_res: script.default_res,
        default_palette: script.default_palette.clone(),
        background: script.background,
    };

    let has_csg_interaction = script
        .solids
        .iter()
        .any(|s| !matches!(s.op, CsgOp::Union));

    let mut world = GameWorld::new(meta);
    let mut next_id = 1u64;

    let csg_parent_id = if has_csg_interaction && !script.solids.is_empty() {
        let pid = EntityId(next_id);
        next_id += 1;
        world.spawn_blueprint(EntityBlueprint {
            id: Some(pid),
            name: "CsgSculptGroup".to_string(),
            active: true,
            tags: vec!["csg_group".to_string()],
            transform: Transform::default(),
            csg_group: Some(CsgGroupComp {
                resolution: Some(script.default_res),
            }),
            ..Default::default()
        });
        Some(pid)
    } else {
        None
    };

    for solid in &script.solids {
        let id = EntityId(next_id);
        next_id += 1;
        let name = if solid.name.is_empty() {
            format!("Solid_{}", id.0)
        } else {
            solid.name.clone()
        };
        let anim = if solid.anim_mode != AnimMode::Static {
            Some(ProceduralAnimComp {
                mode: solid.anim_mode,
                speed: solid.anim_speed,
                range: solid.anim_range,
            })
        } else {
            None
        };
        world.spawn_blueprint(EntityBlueprint {
            id: Some(id),
            name,
            active: true,
            tags: vec!["sdf".to_string()],
            transform: Transform {
                pos: solid.pos,
                rot_deg: solid.rot_deg,
                scale: solid.scale,
            },
            parent: csg_parent_id,
            sdf: Some(ProceduralSdfComp {
                shape: solid.shape.clone(),
                op: solid.op,
                res_override: None,
                splat_scale: solid.splat_scale,
                anisotropy: solid.anisotropy,
                jitter: solid.jitter,
                modifiers: solid.modifiers.clone(),
            }),
            material: Some(PixelMaterialComp {
                color: solid.color,
                color_alt: None,
                ramp_id: solid.ramp_id,
                footprint: solid.footprint,
                opacity: solid.density,
                color_noise: solid.color_noise,
                outline_group_id: solid.kind_id,
                tint_override: false,
                ..Default::default()
            }),
            anim,
            ..Default::default()
        });
    }

    for em in &script.emitters {
        let id = EntityId(next_id);
        next_id += 1;
        let name = if em.name.is_empty() {
            format!("Emitter_{}", id.0)
        } else {
            em.name.clone()
        };
        let anim = if em.anim_mode != AnimMode::Static {
            Some(ProceduralAnimComp {
                mode: em.anim_mode,
                speed: em.anim_speed,
                range: em.anim_range,
            })
        } else {
            None
        };
        world.spawn_blueprint(EntityBlueprint {
            id: Some(id),
            name,
            active: true,
            tags: vec!["emitter".to_string()],
            transform: Transform {
                pos: em.center,
                ..Default::default()
            },
            particle_volume: Some(ParticleVolumeComp {
                half_extents: em.half_extents,
                count: em.count,
                radius: em.radius,
                seed: em.seed,
            }),
            material: Some(PixelMaterialComp {
                color: em.color,
                color_alt: em.color_alt,
                ramp_id: em.ramp_id,
                footprint: em.footprint,
                opacity: em.density,
                color_noise: 0.0,
                outline_group_id: em.kind_id,
                tint_override: false,
                ..Default::default()
            }),
            anim,
            ..Default::default()
        });
    }

    // Compute approximate scene bounds across imported solids & emitters for default MainCamera framing.
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for s in &script.solids {
        if matches!(s.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. }) {
            continue;
        }
        let ext = (s.shape.local_half_extents() * Vec3::from(s.scale).abs()).max(Vec3::splat(0.1));
        let r = Vec3::splat(ext.length());
        let p = Vec3::from(s.pos);
        bmin = bmin.min(p - r);
        bmax = bmax.max(p + r);
    }
    for em in &script.emitters {
        let p = Vec3::from(em.center);
        let e = Vec3::from(em.half_extents).abs();
        bmin = bmin.min(p - e);
        bmax = bmax.max(p + e);
    }
    let (center, radius) = if bmin.is_finite() && bmax.is_finite() {
        let c = (bmin + bmax) * 0.5;
        let r = ((bmax - bmin) * 0.5).length().clamp(0.8, 30.0);
        (c, r)
    } else {
        (Vec3::new(0.0, 0.35, 0.0), 2.7)
    };

    // Append default first-class SunLight AFTER imported solids/emitters so existing EntityIds never shift.
    // rot_deg = [-54, 38, 0] + white tint + intensity 0.92 + ambient 0.36 matches RenderSettings::default() bit-for-bit!
    let sun_id = EntityId(next_id);
    next_id += 1;
    world.spawn_blueprint(EntityBlueprint {
        id: Some(sun_id),
        name: "SunLight".to_string(),
        active: true,
        tags: vec!["light".to_string(), "sun".to_string()],
        transform: Transform {
            pos: [
                center.x + radius * 0.85,
                center.y + radius * 1.15,
                center.z + radius * 0.70,
            ],
            rot_deg: [-54.0, 38.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 1.0, 1.0],
            intensity: 0.92,
            ambient: 0.36,
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // Append default first-class MainCamera framed cleanly around the imported scene.
    let mut cam = OrbitCamera::new_isometric();
    cam.frame_bounds(center, radius);
    let cam_eye = cam.eye_position();
    let cam_id = EntityId(next_id);
    world.spawn_blueprint(EntityBlueprint {
        id: Some(cam_id),
        name: "MainCamera".to_string(),
        active: true,
        tags: vec!["camera".to_string(), "main".to_string()],
        transform: Transform {
            pos: cam_eye.to_array(),
            rot_deg: [-cam.pitch.to_degrees(), cam.yaw.to_degrees(), 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: ProjectionMode::Orthographic,
            fov_y_deg: cam.fov_y_deg,
            ortho_half_height: cam.ortho_half_height,
            near: cam.near,
            far: cam.far,
            focus_distance: cam.distance,
            is_primary: true,
        }),
        ..Default::default()
    });

    world
}

/// Convert orthogonal ECS components into a `SolidNode` descriptor for invoking `engine_splat::baker`.
pub fn to_baker_solid(
    name: &str,
    pos: [f32; 3],
    rot_deg: [f32; 3],
    scale: [f32; 3],
    sdf: &ProceduralSdfComp,
    mat: Option<&PixelMaterialComp>,
    anim: Option<&ProceduralAnimComp>,
) -> SolidNode {
    let m = mat.cloned().unwrap_or_default();
    let a = anim.copied().unwrap_or_default();
    SolidNode {
        name: name.to_string(),
        shape: sdf.shape.clone(),
        op: sdf.op,
        pos,
        rot_deg,
        scale,
        color: m.color,
        ramp_id: m.ramp_id,
        kind_id: m.outline_group_id,
        footprint: m.footprint,
        density: m.opacity,
        anisotropy: sdf.anisotropy,
        splat_scale: sdf.splat_scale,
        jitter: sdf.jitter,
        color_noise: m.color_noise,
        anim_mode: a.mode,
        anim_speed: a.speed,
        anim_range: a.range,
        modifiers: sdf.modifiers.clone(),
    }
}

/// Convert orthogonal ECS components into a `ParticleVolume` descriptor for invoking `engine_splat::baker`.
pub fn to_baker_volume(
    name: &str,
    center: [f32; 3],
    pv: &ParticleVolumeComp,
    mat: Option<&PixelMaterialComp>,
    anim: Option<&ProceduralAnimComp>,
) -> ParticleVolume {
    let m = mat.cloned().unwrap_or_default();
    let a = anim.copied().unwrap_or_default();
    ParticleVolume {
        name: name.to_string(),
        center,
        half_extents: pv.half_extents,
        count: pv.count,
        radius: pv.radius,
        color: m.color,
        color_alt: m.color_alt,
        ramp_id: m.ramp_id,
        kind_id: m.outline_group_id,
        footprint: m.footprint,
        density: m.opacity,
        anim_mode: a.mode,
        anim_speed: a.speed,
        anim_range: a.range,
        seed: pv.seed,
    }
}
