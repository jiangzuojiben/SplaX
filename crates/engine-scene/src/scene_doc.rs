use engine_ecs::components::{
    ClothPinMode, ClothSheetComp, EntityId, ForceFieldComp, ForceFieldKind, GlobalTransform,
    MpmBodyComp, MpmMaterialKind, Name, ParticleEmitterComp, SdfSolidComp, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_splat::baker::{
    bake_scene_script, preset_floating_island, preset_footprint_showcase, preset_retro_monolith,
};
use engine_splat::scene_script::{ParticleVolume, SceneScript, SolidNode};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, covariance_from_basis, tangent_basis,
};
use glam::{EulerRot, Mat4, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Rich engine scene document (`.ron` / `.json`) representing a full ECS `GameWorld`,
/// while remaining 100% backward-compatible with legacy Ink-Studio-style `SceneScript` files.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SceneDoc {
    pub meta: SceneMeta,
    pub entities: Vec<EntityBlueprint>,
}

impl SceneDoc {
    pub fn from_world(world: &GameWorld) -> Self {
        Self {
            meta: world.meta.clone(),
            entities: world.export_all_blueprints(),
        }
    }

    pub fn to_world(&self) -> GameWorld {
        let mut world = GameWorld::new(self.meta.clone());
        world.spawn_batch(self.entities.iter().cloned());
        world
    }

    pub fn from_scene_script(script: &SceneScript) -> Self {
        let meta = SceneMeta {
            name: script.name.clone(),
            default_res: script.default_res,
            default_palette: script.default_palette.clone(),
            background: script.background,
        };
        let mut entities = Vec::new();
        let mut next_id = 1u64;

        for solid in &script.solids {
            let name = if solid.name.is_empty() {
                format!("Solid_{next_id}")
            } else {
                solid.name.clone()
            };
            entities.push(EntityBlueprint {
                id: Some(EntityId(next_id)),
                name,
                active: true,
                tags: vec!["solid".to_string()],
                transform: Transform {
                    pos: solid.pos,
                    rot_deg: solid.rot_deg,
                    scale: solid.scale,
                },
                parent: None,
                solid: Some(solid.clone()),
                emitter: None,
                mpm_body: None,
                cloth: None,
                force_field: None,
            });
            next_id += 1;
        }

        for em in &script.emitters {
            let name = if em.name.is_empty() {
                format!("Emitter_{next_id}")
            } else {
                em.name.clone()
            };
            entities.push(EntityBlueprint {
                id: Some(EntityId(next_id)),
                name,
                active: true,
                tags: vec!["emitter".to_string()],
                transform: Transform {
                    pos: em.center,
                    ..Default::default()
                },
                parent: None,
                solid: None,
                emitter: Some(em.clone()),
                mpm_body: None,
                cloth: None,
                force_field: None,
            });
            next_id += 1;
        }

        Self { meta, entities }
    }

    /// Extract a `SceneScript` view of all SDF solids and particle emitters in the world.
    pub fn to_scene_script(&self) -> SceneScript {
        let mut solids = Vec::new();
        let mut emitters = Vec::new();
        for bp in &self.entities {
            if let Some(mut s) = bp.solid.clone() {
                s.pos = bp.transform.pos;
                s.rot_deg = bp.transform.rot_deg;
                s.scale = bp.transform.scale;
                if s.name.is_empty() {
                    s.name = bp.name.clone();
                }
                solids.push(s);
            }
            if let Some(mut em) = bp.emitter.clone() {
                em.center = bp.transform.pos;
                if em.name.is_empty() {
                    em.name = bp.name.clone();
                }
                emitters.push(em);
            }
        }
        SceneScript {
            name: self.meta.name.clone(),
            default_res: self.meta.default_res,
            default_palette: self.meta.default_palette.clone(),
            background: self.meta.background,
            solids,
            emitters,
        }
    }

    /// Load either a `SceneDoc` OR a legacy `SceneScript` seamlessly from `.ron` or `.json`.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if ext == "ron" {
            if let Ok(doc) = ron::from_str::<SceneDoc>(&text) {
                return Ok(doc);
            }
            let script = ron::from_str::<SceneScript>(&text)
                .map_err(|e| format!("RON parse error in {}: {e}", path.display()))?;
            return Ok(Self::from_scene_script(&script));
        }
        if ext == "json" {
            if let Ok(doc) = serde_json::from_str::<SceneDoc>(&text) {
                return Ok(doc);
            }
            let script = serde_json::from_str::<SceneScript>(&text)
                .map_err(|e| format!("JSON parse error in {}: {e}", path.display()))?;
            return Ok(Self::from_scene_script(&script));
        }

        // Auto-detect
        if let Ok(doc) = serde_json::from_str::<SceneDoc>(&text) {
            return Ok(doc);
        }
        if let Ok(doc) = ron::from_str::<SceneDoc>(&text) {
            return Ok(doc);
        }
        let script = SceneScript::load_from_path(path)?;
        Ok(Self::from_scene_script(&script))
    }

    pub fn save_ron(&self, path: &Path) -> Result<(), String> {
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(5)
            .struct_names(false);
        let text = ron::ser::to_string_pretty(self, pretty)
            .map_err(|e| format!("RON serialize error: {e}"))?;
        std::fs::write(path, text).map_err(|e| format!("Write error: {e}"))
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("JSON serialize error: {e}"))?;
        std::fs::write(path, text).map_err(|e| format!("Write error: {e}"))
    }
}

fn decompose_world_transform(global: Mat4, fallback: &Transform) -> ([f32; 3], [f32; 3], [f32; 3]) {
    if global.determinant().abs() > 1e-6 {
        let (scale, rot, pos) = global.to_scale_rotation_translation();
        let (ry, rx, rz) = rot.to_euler(EulerRot::YXZ);
        return (
            pos.to_array(),
            [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()],
            scale.to_array(),
        );
    }
    (fallback.pos, fallback.rot_deg, fallback.scale)
}

/// Bake an entire `GameWorld` (SDF solids + particle emitters + 2D cloth sheets) into a `WorldBuffer`,
/// resolving full parent-child `GlobalTransform` matrices for every entity.
pub fn bake_world(world: &GameWorld, res_override: Option<f32>) -> WorldBuffer {
    let solids: Vec<_> = collect_world_solids(world)
        .into_iter()
        .map(|(_, _, s)| s)
        .collect();
    let mut emitters = Vec::new();
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        if let Some(e) = world.hecs_entity(id) {
            if let Ok(em) = world.ecs.get::<&ParticleEmitterComp>(e) {
                let mut vol = em.0.clone();
                if let Ok(g) = world.ecs.get::<&GlobalTransform>(e) {
                    vol.center = g.0.transform_point3(Vec3::ZERO).to_array();
                }
                emitters.push(vol);
            }
        }
    }

    let script = SceneScript {
        name: world.meta.name.clone(),
        default_res: world.meta.default_res,
        default_palette: world.meta.default_palette.clone(),
        background: world.meta.background,
        solids,
        emitters,
    };
    let mut wb = bake_scene_script(&script, res_override);

    // Also bake any active 2D ClothSheet entities transformed by their GlobalTransform
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(cloth) = world.ecs.get::<&ClothSheetComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let cols = cloth.cols.max(2);
        let rows = cloth.rows.max(2);
        let sp = cloth.spacing.max(0.02);
        let normal = global.transform_vector3(Vec3::Z).normalize_or_zero();
        let normal = if normal.length_squared() > 1e-4 {
            normal
        } else {
            Vec3::Z
        };
        let (t1, t2) = tangent_basis(normal);
        let cov = covariance_from_basis(t1, t2, normal, sp * 0.65, sp * 0.65, sp * 0.18);
        let half_w = (cols - 1) as f32 * sp * 0.5;
        let half_h = (rows - 1) as f32 * sp * 0.5;

        for r in 0..rows {
            for c in 0..cols {
                let local_p = Vec3::new(c as f32 * sp - half_w, half_h - r as f32 * sp, 0.0);
                let pos = global.transform_point3(local_p);
                let seed = ((r * cols + c) & 0xFF) as u8;
                wb.splats.push(SplatGpu::new(
                    pos,
                    0.98,
                    cov,
                    cloth.color,
                    cloth.ramp_id,
                    cloth.kind_id,
                    cloth.footprint,
                    seed,
                    normal,
                    AnimMode::Static,
                    (c as f32) * 0.25,
                    0.0,
                    0.0,
                ));
            }
        }
    }

    let (bmin, bmax) = engine_splat::types::compute_bounds(&wb.splats);
    wb.bounds_min = bmin;
    wb.bounds_max = bmax;
    wb
}

pub fn builtin_world_by_name(name: &str) -> Option<GameWorld> {
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "mpm_playground" | "mpm-playground" | "mpm" => return Some(preset_mpm_playground()),
        _ => {}
    }
    let script = match lower.as_str() {
        "floating_island" | "floating-island" | "island" => preset_floating_island(),
        "retro_monolith" | "retro-monolith" | "monolith" => preset_retro_monolith(),
        "footprint_showcase" | "footprint-showcase" | "footprints" => preset_footprint_showcase(),
        _ => return None,
    };
    Some(SceneDoc::from_scene_script(&script).to_world())
}

/// Built-in 6-Material Unified PhysGaussian MLS-MPM Playground:
/// Elastic Jelly + Dynamic Rigid Crate + Kinematic Moving Sweeper + Drucker-Prager Sand +
/// Stomakhin Snow + Weakly-Compressible Fluid Splash + Pinned Pixel Cloth Banner + Wind Field.
pub fn preset_mpm_playground() -> GameWorld {
    let mut world = GameWorld::new(SceneMeta {
        name: "Unified 6-Material MPM Playground".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.09, 0.12, 0.21],
    });

    // 1. Static Stone Arena Floor Slab
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "StoneArenaFloor".into(),
        active: true,
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [0.0, -0.22, 0.0],
            ..Default::default()
        },
        parent: None,
        solid: Some(SolidNode {
            name: "StoneArenaFloor".into(),
            shape: SdfShape::RoundBox {
                half_extents: [3.2, 0.20, 2.4],
                radius: 0.05,
            },
            op: CsgOp::Union,
            pos: [0.0, -0.22, 0.0],
            rot_deg: [0.0; 3],
            scale: [1.0; 3],
            color: [90, 105, 136],
            ramp_id: 2,
            kind_id: 1,
            footprint: FootprintShape::Square,
            density: 0.98,
            anisotropy: 0.22,
            splat_scale: 0.9,
            jitter: 0.2,
            color_noise: 0.08,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
        }),
        emitter: None,
        mpm_body: None,
        cloth: None,
        force_field: None,
    });

    // 2. Elastic Jelly Cube (Fixed Corotated)
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "ElasticJellyCube".into(),
        active: true,
        tags: vec!["mpm".into(), "elastic".into()],
        transform: Transform {
            pos: [-1.7, 1.35, 0.4],
            ..Default::default()
        },
        parent: None,
        solid: Some(SolidNode {
            name: "ElasticJellyCube".into(),
            shape: SdfShape::RoundBox {
                half_extents: [0.42, 0.42, 0.42],
                radius: 0.06,
            },
            op: CsgOp::Union,
            pos: [-1.7, 1.35, 0.4],
            rot_deg: [0.0, 15.0, 0.0],
            scale: [1.0; 3],
            color: [246, 117, 155],
            ramp_id: 5,
            kind_id: 2,
            footprint: FootprintShape::HardDisc,
            density: 0.98,
            anisotropy: 0.28,
            splat_scale: 0.92,
            jitter: 0.2,
            color_noise: 0.06,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
        }),
        emitter: None,
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Elastic,
            youngs_modulus: 900.0,
            poissons_ratio: 0.30,
            density: 1.0,
            fill_interior: true,
            ..Default::default()
        }),
        cloth: None,
        force_field: None,
    });

    // 3. Dynamic Rigid Wooden Crate (Shape-Matching Rigid Body!)
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "DynamicRigidCrate".into(),
        active: true,
        tags: vec!["mpm".into(), "rigid".into(), "dynamic".into()],
        transform: Transform {
            pos: [-0.45, 1.55, 0.55],
            rot_deg: [12.0, 22.0, 8.0],
            scale: [1.0; 3],
        },
        parent: None,
        solid: Some(SolidNode {
            name: "DynamicRigidCrate".into(),
            shape: SdfShape::RoundBox {
                half_extents: [0.38, 0.38, 0.38],
                radius: 0.04,
            },
            op: CsgOp::Union,
            pos: [-0.45, 1.55, 0.55],
            rot_deg: [12.0, 22.0, 8.0],
            scale: [1.0; 3],
            color: [184, 111, 80],
            ramp_id: 4,
            kind_id: 3,
            footprint: FootprintShape::Square,
            density: 0.98,
            anisotropy: 0.24,
            splat_scale: 0.92,
            jitter: 0.15,
            color_noise: 0.08,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
        }),
        emitter: None,
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::DynamicRigid,
            youngs_modulus: 1600.0,
            poissons_ratio: 0.25,
            density: 1.4,
            fill_interior: true,
            ..Default::default()
        }),
        cloth: None,
        force_field: None,
    });

    // 4. Kinematic Moving Sweeper Bar (Oscillating Kinematic Rigid Body!)
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "KinematicSweeper".into(),
        active: true,
        tags: vec!["mpm".into(), "rigid".into(), "kinematic".into()],
        transform: Transform {
            pos: [0.0, 0.38, -0.85],
            ..Default::default()
        },
        parent: None,
        solid: Some(SolidNode {
            name: "KinematicSweeper".into(),
            shape: SdfShape::RoundBox {
                half_extents: [0.22, 0.28, 0.55],
                radius: 0.04,
            },
            op: CsgOp::Union,
            pos: [0.0, 0.38, -0.85],
            rot_deg: [0.0; 3],
            scale: [1.0; 3],
            color: [192, 203, 220],
            ramp_id: 2,
            kind_id: 4,
            footprint: FootprintShape::Square,
            density: 0.98,
            anisotropy: 0.24,
            splat_scale: 0.92,
            jitter: 0.1,
            color_noise: 0.04,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
        }),
        emitter: None,
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::KinematicRigid,
            density: 3.0,
            fill_interior: true,
            kinematic_osc_amp: [1.1, 0.0, 0.0],
            kinematic_osc_freq: 2.0,
            ..Default::default()
        }),
        cloth: None,
        force_field: None,
    });

    // 5. Drucker-Prager Golden Sand Mound
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "SandMound".into(),
        active: true,
        tags: vec!["mpm".into(), "sand".into()],
        transform: Transform {
            pos: [0.85, 1.15, 0.55],
            ..Default::default()
        },
        parent: None,
        solid: Some(SolidNode {
            name: "SandMound".into(),
            shape: SdfShape::Sphere { radius: 0.48 },
            op: CsgOp::Union,
            pos: [0.85, 1.15, 0.55],
            rot_deg: [0.0; 3],
            scale: [1.0; 3],
            color: [254, 174, 52],
            ramp_id: 6,
            kind_id: 5,
            footprint: FootprintShape::Chip,
            density: 0.98,
            anisotropy: 0.5,
            splat_scale: 0.88,
            jitter: 0.3,
            color_noise: 0.12,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
        }),
        emitter: None,
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Sand,
            youngs_modulus: 1400.0,
            poissons_ratio: 0.25,
            density: 1.5,
            friction_angle_deg: 36.0,
            fill_interior: true,
            ..Default::default()
        }),
        cloth: None,
        force_field: None,
    });

    // 6. Stomakhin Brittle Snowball
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "Snowball".into(),
        active: true,
        tags: vec!["mpm".into(), "snow".into(), "destructible".into()],
        transform: Transform {
            pos: [1.95, 1.45, -0.15],
            ..Default::default()
        },
        parent: None,
        solid: Some(SolidNode {
            name: "Snowball".into(),
            shape: SdfShape::Sphere { radius: 0.44 },
            op: CsgOp::Union,
            pos: [1.95, 1.45, -0.15],
            rot_deg: [0.0; 3],
            scale: [1.0; 3],
            color: [232, 240, 250],
            ramp_id: 0,
            kind_id: 6,
            footprint: FootprintShape::Chip,
            density: 0.98,
            anisotropy: 0.4,
            splat_scale: 0.90,
            jitter: 0.25,
            color_noise: 0.06,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
        }),
        emitter: None,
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
        cloth: None,
        force_field: None,
    });

    // 7. Weakly-Compressible Cyan Water Volume
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "WaterSplash".into(),
        active: true,
        tags: vec!["mpm".into(), "fluid".into()],
        transform: Transform {
            pos: [-0.45, 0.55, 0.55],
            ..Default::default()
        },
        parent: None,
        solid: None,
        emitter: Some(ParticleVolume {
            name: "WaterSplash".into(),
            center: [-0.45, 0.55, 0.55],
            half_extents: [0.75, 0.35, 0.55],
            count: 900,
            radius: 0.09,
            color: [44, 232, 245],
            color_alt: Some([0, 153, 219]),
            ramp_id: 3,
            kind_id: 7,
            footprint: FootprintShape::HardDisc,
            density: 0.95,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
            seed: 42,
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Fluid,
            youngs_modulus: 650.0,
            poissons_ratio: 0.32,
            density: 1.0,
            fill_interior: false,
            ..Default::default()
        }),
        cloth: None,
        force_field: None,
    });

    // 8. Pinned Pixel Cloth Banner (waving in Wind ForceField!)
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "ClothBanner".into(),
        active: true,
        tags: vec!["mpm".into(), "cloth".into()],
        transform: Transform {
            pos: [-1.6, 2.15, -1.1],
            ..Default::default()
        },
        parent: None,
        solid: None,
        emitter: None,
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Cloth,
            density: 0.65,
            fill_interior: false,
            ..Default::default()
        }),
        cloth: Some(ClothSheetComp {
            cols: 14,
            rows: 10,
            spacing: 0.11,
            color: [228, 59, 68],
            ramp_id: 7,
            kind_id: 8,
            footprint: FootprintShape::Square,
            pin_mode: ClothPinMode::LeftEdge,
            stretch_stiffness: 0.88,
            bend_stiffness: 0.25,
            tear_stretch_ratio: 2.5,
        }),
        force_field: None,
    });

    // 9. Wind ForceField blowing across the cloth banner
    world.spawn_blueprint(EntityBlueprint {
        id: None,
        name: "BreezeWind".into(),
        active: true,
        tags: vec!["field".into(), "wind".into()],
        transform: Transform {
            pos: [-1.2, 2.0, -1.0],
            ..Default::default()
        },
        parent: None,
        solid: None,
        emitter: None,
        mpm_body: None,
        cloth: None,
        force_field: Some(ForceFieldComp {
            kind: ForceFieldKind::Wind,
            strength: 9.5,
            radius: 3.5,
            direction: [0.95, 0.12, 0.28],
            enabled: true,
        }),
    });

    world
}

/// Helper to read all active SDF solids from a `GameWorld` with resolved world `GlobalTransform`.
pub fn collect_world_solids(
    world: &GameWorld,
) -> Vec<(EntityId, String, engine_splat::scene_script::SolidNode)> {
    let mut out = Vec::new();
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        if let Some(e) = world.hecs_entity(id) {
            if let Ok(solid) = world.ecs.get::<&SdfSolidComp>(e) {
                let mut s = solid.0.clone();
                let local_tr = world
                    .ecs
                    .get::<&Transform>(e)
                    .map(|t| *t)
                    .unwrap_or_default();
                let global = world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or_else(|_| local_tr.to_mat4());
                let (pos, rot_deg, scale) = decompose_world_transform(global, &local_tr);
                s.pos = pos;
                s.rot_deg = rot_deg;
                s.scale = scale;
                let name = world
                    .ecs
                    .get::<&Name>(e)
                    .map(|n| n.0.clone())
                    .unwrap_or_default();
                out.push((id, name, s));
            }
        }
    }
    out
}
