use engine_assets::asset_server::AssetServer;
use engine_assets::importers::ink_studio::{
    import_scene_script, to_baker_solid, to_baker_volume,
};
use engine_core::camera::OrbitCamera;
use engine_core::render_settings::{AnimMode, AssetId, FootprintShape, RenderSettings};
use engine_ecs::components::{
    CameraComp, ClothPinMode, ClothSheetComp, CsgGroupComp, DirectionalLightComp, EntityId,
    ForceFieldComp, ForceFieldKind, GlobalTransform, MpmBodyComp, MpmMaterialKind, Name,
    ParticleVolumeComp, PixelMaterialComp, PointLightComp, ProceduralAnimComp, ProceduralSdfComp,
    RectLightComp, SkyLightComp, SkyLightMode, SplatAssetRefComp, SpotLightComp, Transform,
};
use engine_ecs::world::{EntityBlueprint, EntitySummary, GameWorld, SceneMeta};
use engine_splat::baker::{
    bake_scene_script, preset_floating_island, preset_footprint_showcase, preset_retro_monolith,
};
use engine_splat::scene_script::{SceneScript, SolidNode};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::types::{
    GpuInstance, SplatGpu, WorldBuffer, compute_bounds, covariance_from_basis, pack_kind_footprint,
    pack_rgb_ramp, tangent_basis, unpack_kind_footprint, unpack_rgb_ramp,
};
use glam::{EulerRot, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

/// Rich engine scene document (`.ron` / `.json`) representing a decoupled orthogonal ECS `GameWorld`,
/// while remaining 100% backward-compatible with legacy Ink-Studio-style `SceneScript` files.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SceneDoc {
    pub meta: SceneMeta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volumetric_fog: Option<engine_core::render_settings::VolumetricFogSettings>,
    pub entities: Vec<EntityBlueprint>,
}

impl SceneDoc {
    pub fn from_world(world: &GameWorld) -> Self {
        Self {
            meta: world.meta.clone(),
            volumetric_fog: world.volumetric_fog.clone(),
            entities: world.export_all_blueprints(),
        }
    }

    pub fn to_world(&self) -> GameWorld {
        let mut world = GameWorld::new(self.meta.clone());
        world.volumetric_fog = self.volumetric_fog.clone();
        world.spawn_batch(self.entities.iter().cloned());
        world
    }

    pub fn from_scene_script(script: &SceneScript) -> Self {
        Self::from_world(&import_scene_script(script))
    }

    /// Export active/all SDF solids and particle volumes to a legacy Ink Studio `SceneScript` view.
    pub fn to_scene_script(&self) -> SceneScript {
        let world = self.to_world();
        let solids = collect_world_solids(&world)
            .into_iter()
            .map(|(_, _, s)| s)
            .collect();
        let mut emitters = Vec::new();
        for &id in world.entity_ids() {
            if !world.is_effective_active(id) {
                continue;
            }
            if let Some(e) = world.hecs_entity(id) {
                if let Ok(pv) = world.ecs.get::<&ParticleVolumeComp>(e) {
                    let pos = world
                        .ecs
                        .get::<&GlobalTransform>(e)
                        .map(|g| g.0.transform_point3(Vec3::ZERO).to_array())
                        .unwrap_or([0.0; 3]);
                    let name = world
                        .ecs
                        .get::<&Name>(e)
                        .map(|n| n.0.clone())
                        .unwrap_or_default();
                    let mat = world.ecs.get::<&PixelMaterialComp>(e).ok().map(|m| (*m).clone());
                    let anim = world.ecs.get::<&ProceduralAnimComp>(e).ok().map(|a| *a);
                    emitters.push(to_baker_volume(&name, pos, &pv, mat.as_ref(), anim.as_ref()));
                }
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

    /// Load either a modern `SceneDoc` OR a legacy Ink Studio `SceneScript` seamlessly from `.ron` or `.json`.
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

/// Create a first-class ECS `GameWorld` containing an imported external `.ply` / `.splat` / `.bin`
/// asset registered in `AssetServer` (editable, transformable, duplicable, MPM-ready!).
pub fn world_from_external_splat_file(
    path: &Path,
    assets: &mut AssetServer,
) -> Result<GameWorld, String> {
    let asset_id = assets.load_file(path)?;
    let name = assets
        .get(asset_id)
        .map(|a| a.name.clone())
        .unwrap_or_else(|| "ImportedSplat".to_string());
    let uri = assets
        .get(asset_id)
        .and_then(|a| a.source_uri.clone());

    let mut world = GameWorld::new(SceneMeta {
        name: name.clone(),
        default_res: 0.11,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.09, 0.12, 0.21],
    });
    world.spawn_blueprint(EntityBlueprint {
        name,
        active: true,
        tags: vec!["imported".to_string(), "splat_asset".to_string()],
        transform: Transform::default(),
        splat_asset: Some(SplatAssetRefComp {
            asset: asset_id,
            source_uri: uri,
        }),
        material: Some(PixelMaterialComp {
            color: [255, 255, 255],
            ramp_id: 0,
            footprint: FootprintShape::SoftGaussian,
            opacity: 1.0,
            outline_group_id: 1,
            tint_override: false,
            ..Default::default()
        }),
        ..Default::default()
    });
    Ok(world)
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

fn hash_str(h: &mut DefaultHasher, tag: &str) {
    tag.hash(h);
}
fn hash_f32(h: &mut DefaultHasher, v: f32) {
    v.to_bits().hash(h);
}
fn hash_mat(h: &mut DefaultHasher, mat: &PixelMaterialComp) {
    // Only hash CPU-baked procedural color variation fields.
    // All PBR params, footprint, ramp_id, outline_group_id, opacity, and emissive live in
    // MaterialGpu[] and update on GPU in O(1) without invalidating the AssetServer cache!
    mat.color.hash(h);
    mat.color_alt.hash(h);
    hash_f32(h, mat.color_noise);
}
fn hash_anim(h: &mut DefaultHasher, anim: &ProceduralAnimComp) {
    (anim.mode as u8).hash(h);
    hash_f32(h, anim.speed);
    hash_f32(h, anim.range);
}
fn hash_sdf(h: &mut DefaultHasher, sdf: &ProceduralSdfComp) {
    if let Ok(j) = serde_json::to_string(&sdf.shape) {
        j.hash(h);
    }
    if let Ok(j) = serde_json::to_string(&sdf.op) {
        j.hash(h);
    }
    hash_f32(h, sdf.splat_scale);
    hash_f32(h, sdf.anisotropy);
    hash_f32(h, sdf.jitter);
}

/// Resolve an active entity to its cached local-space `AssetId` (baking ONLY on cache miss)
/// plus the world affine transform to place it in the scene.
pub fn resolve_entity_local_asset(
    world: &GameWorld,
    id: EntityId,
    assets: &mut AssetServer,
    default_res: f32,
) -> Option<(AssetId, Mat4, Option<PixelMaterialComp>, bool)> {
    resolve_entity_local_asset_opts(world, id, assets, default_res, false)
}

/// Resolve an entity to its cached local-space `AssetId`. When `include_inactive` is true,
/// inactive standalone entities are still resolved so GPU instancing can keep them resident
/// in `rest_splats_buf` with `INSTANCE_FLAG_ACTIVE = 0` for zero-rebake toggling.
pub fn resolve_entity_local_asset_opts(
    world: &GameWorld,
    id: EntityId,
    assets: &mut AssetServer,
    default_res: f32,
    include_inactive: bool,
) -> Option<(AssetId, Mat4, Option<PixelMaterialComp>, bool)> {
    if !include_inactive && !world.is_effective_active(id) {
        return None;
    }
    let e = world.hecs_entity(id)?;
    let global = world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY);
    let name = world
        .ecs
        .get::<&Name>(e)
        .map(|n| n.0.clone())
        .unwrap_or_else(|_| format!("Entity_{}", id.0));
    let mat = world
        .ecs
        .get::<&PixelMaterialComp>(e)
        .ok()
        .map(|m| (*m).clone());
    let anim = world
        .ecs
        .get::<&ProceduralAnimComp>(e)
        .ok()
        .map(|a| *a);

    // 1. External / pre-cached SplatAssetRefComp (ZERO baking! Always prefer persistent source_uri over ephemeral AssetId)
    if let Ok(aref) = world.ecs.get::<&SplatAssetRefComp>(e) {
        let resolved_id = if let Some(ref uri) = aref.source_uri {
            assets
                .ensure_uri_loaded(uri)
                .ok()
                .or_else(|| assets.get(aref.asset).map(|a| a.id))
        } else {
            assets.get(aref.asset).map(|a| a.id)
        };
        if let Some(aid) = resolved_id {
            return Some((aid, global, mat, true));
        }
    }

    // 2. Explicit CSG Group container: jointly evaluates all active child ProceduralSdfComp in group-local space
    if let Ok(group) = world.ecs.get::<&CsgGroupComp>(e) {
        let res = group.resolution.unwrap_or(default_res).clamp(0.035, 0.45);
        let group_inv = if global.determinant().abs() > 1e-6 {
            global.inverse()
        } else {
            Mat4::IDENTITY
        };
        let mut child_solids = Vec::new();
        let mut hasher = DefaultHasher::new();
        hash_str(&mut hasher, "csg_group_v1");
        hash_f32(&mut hasher, res);

        for &cid in world.entity_ids() {
            let child_active = if include_inactive {
                world.is_self_active(cid)
            } else {
                world.is_effective_active(cid)
            };
            if world.parent_of(cid) != Some(id) || !child_active {
                continue;
            }
            let Some(ce) = world.hecs_entity(cid) else {
                continue;
            };
            let Ok(csdf) = world.ecs.get::<&ProceduralSdfComp>(ce) else {
                continue;
            };
            let c_local_tr = world
                .ecs
                .get::<&Transform>(ce)
                .map(|t| *t)
                .unwrap_or_default();
            let c_global = world
                .ecs
                .get::<&GlobalTransform>(ce)
                .map(|g| g.0)
                .unwrap_or_else(|_| c_local_tr.to_mat4());
            let rel = group_inv * c_global;
            let (pos, rot_deg, scale) = decompose_world_transform(rel, &c_local_tr);
            let cname = world
                .ecs
                .get::<&Name>(ce)
                .map(|n| n.0.clone())
                .unwrap_or_default();
            let cmat = world
                .ecs
                .get::<&PixelMaterialComp>(ce)
                .ok()
                .map(|m| (*m).clone())
                .unwrap_or_default();
            let canim = world
                .ecs
                .get::<&ProceduralAnimComp>(ce)
                .ok()
                .map(|a| *a)
                .unwrap_or_default();

            hash_sdf(&mut hasher, &csdf);
            hash_mat(&mut hasher, &cmat);
            hash_anim(&mut hasher, &canim);
            for f in pos.iter().chain(rot_deg.iter()).chain(scale.iter()) {
                hash_f32(&mut hasher, *f);
            }

            child_solids.push(to_baker_solid(
                &cname,
                pos,
                rot_deg,
                scale,
                &csdf,
                Some(&cmat),
                Some(&canim),
            ));
        }

        if child_solids.is_empty() {
            return None;
        }
        let hash = hasher.finish();
        let aid = assets.get_or_bake_procedural(hash, format!("CsgGroup_{name}"), move || {
            let script = SceneScript {
                name,
                default_res: res,
                default_palette: None,
                background: [0.0; 3],
                solids: child_solids,
                emitters: vec![],
            };
            bake_scene_script(&script, Some(res)).splats
        });
        return Some((aid, global, None, false));
    }

    // 3. Standalone ProceduralSdfComp (NOT inside a CsgGroupComp): baked in LOCAL space at origin!
    // Moving/rotating/scaling/toggling Active hits the AssetServer hash cache -> ZERO CPU re-baking!
    if let Ok(sdf) = world.ecs.get::<&ProceduralSdfComp>(e) {
        if world.has_csg_group_parent(id) {
            return None;
        }
        let res = sdf.res_override.unwrap_or(default_res).clamp(0.035, 0.45);
        let m = mat.clone().unwrap_or_default();
        let a = anim.unwrap_or_default();
        let mut hasher = DefaultHasher::new();
        hash_str(&mut hasher, "sdf_local_v1");
        hash_f32(&mut hasher, res);
        hash_sdf(&mut hasher, &sdf);
        hash_mat(&mut hasher, &m);
        hash_anim(&mut hasher, &a);
        let hash = hasher.finish();

        let solid_local = to_baker_solid(
            &name,
            [0.0; 3],
            [0.0; 3],
            [1.0; 3],
            &sdf,
            Some(&m),
            Some(&a),
        );
        let aid = assets.get_or_bake_procedural(hash, format!("Sdf_{name}"), move || {
            let script = SceneScript {
                name,
                default_res: res,
                default_palette: None,
                background: [0.0; 3],
                solids: vec![solid_local],
                emitters: vec![],
            };
            bake_scene_script(&script, Some(res)).splats
        });
        return Some((aid, global, None, false));
    }

    // 4. ParticleVolumeComp: baked in local space centered at origin -> ZERO re-bake on Transform move!
    if let Ok(pv) = world.ecs.get::<&ParticleVolumeComp>(e) {
        let m = mat.clone().unwrap_or_default();
        let a = anim.unwrap_or_default();
        let mut hasher = DefaultHasher::new();
        hash_str(&mut hasher, "pv_local_v1");
        for f in pv.half_extents {
            hash_f32(&mut hasher, f);
        }
        pv.count.hash(&mut hasher);
        hash_f32(&mut hasher, pv.radius);
        pv.seed.hash(&mut hasher);
        hash_mat(&mut hasher, &m);
        hash_anim(&mut hasher, &a);
        let hash = hasher.finish();

        let vol_local = to_baker_volume(&name, [0.0; 3], &pv, Some(&m), Some(&a));
        let aid = assets.get_or_bake_procedural(hash, format!("Emitter_{name}"), move || {
            let script = SceneScript {
                name,
                default_res,
                default_palette: None,
                background: [0.0; 3],
                solids: vec![],
                emitters: vec![vol_local],
            };
            bake_scene_script(&script, Some(default_res)).splats
        });
        let world_pos = global.transform_point3(Vec3::ZERO);
        return Some((aid, Mat4::from_translation(world_pos), None, false));
    }

    // 5. ClothSheetComp: baked in local XY plane centered at origin -> ZERO re-bake on Transform move!
    if let Ok(cloth) = world.ecs.get::<&ClothSheetComp>(e) {
        let m = mat.clone().unwrap_or_default();
        let mut hasher = DefaultHasher::new();
        hash_str(&mut hasher, "cloth_local_v1");
        cloth.cols.hash(&mut hasher);
        cloth.rows.hash(&mut hasher);
        hash_f32(&mut hasher, cloth.spacing);
        hash_mat(&mut hasher, &m);
        let hash = hasher.finish();

        let cols = cloth.cols.max(2);
        let rows = cloth.rows.max(2);
        let sp = cloth.spacing.max(0.02);
        let aid = assets.get_or_bake_procedural(hash, format!("Cloth_{name}"), move || {
            let normal = Vec3::Z;
            let (t1, t2) = tangent_basis(normal);
            let cov = covariance_from_basis(t1, t2, normal, sp * 0.65, sp * 0.65, sp * 0.18);
            let half_w = (cols - 1) as f32 * sp * 0.5;
            let half_h = (rows - 1) as f32 * sp * 0.5;
            let mut out = Vec::with_capacity((cols * rows) as usize);
            for r in 0..rows {
                for c in 0..cols {
                    let pos = Vec3::new(c as f32 * sp - half_w, half_h - r as f32 * sp, 0.0);
                    let seed = ((r * cols + c) & 0xFF) as u8;
                    out.push(SplatGpu::new(
                        pos,
                        m.opacity.clamp(0.05, 1.0),
                        cov,
                        m.color,
                        m.ramp_id,
                        m.outline_group_id,
                        m.footprint,
                        seed,
                        normal,
                        AnimMode::Static,
                        (c as f32) * 0.25,
                        0.0,
                        0.0,
                    ));
                }
            }
            out
        });
        return Some((aid, global, None, false));
    }

    None
}

/// Apply a `PixelMaterialComp` onto a transformed splat from an external `.ply`/`.splat` asset.
/// Shared by both `bake_world_with_assets` (Edit/static) and `engine-physics-mpm` (Play/MPM)
/// so visual styling stays 100% identical across Edit and Play modes.
pub fn apply_pixel_material_to_external_splat(ws: &mut SplatGpu, m: &PixelMaterialComp) {
    let (orig_rgb, orig_ramp) = unpack_rgb_ramp(ws.cov0_color[3]);
    let (_, _, seed) = unpack_kind_footprint(ws.cov1_kind[3]);
    let is_vol = ws.is_volumetric_media()
        || m.shading_model == engine_ecs::components::ShadingModel::VolumetricMedia;
    let rgb = if m.tint_override { m.color } else { orig_rgb };
    let ramp = if m.tint_override || m.ramp_id > 0 {
        m.ramp_id
    } else {
        orig_ramp
    };
    ws.cov0_color[3] = pack_rgb_ramp(rgb, ramp);
    let kind_id = if is_vol {
        (m.outline_group_id & 0x7FFF) | engine_splat::types::SPLAT_KIND_VOLUMETRIC_MEDIA
    } else {
        m.outline_group_id & 0x7FFF
    };
    ws.cov1_kind[3] = pack_kind_footprint(kind_id, m.footprint, seed);
    let max_d = if is_vol { 64.0 } else { 1.0 };
    ws.pos_density[3] = (ws.pos_density[3] * m.opacity).clamp(0.0, max_d);
}

/// GPU-instanced scene assembly: keeps all splats in asset-local space, maps each splat to its
/// entity's 96B `GpuInstance`, and records `entity_to_instance` + `instance_local_bounds` so
/// Transform/Active/Material edits update a single 96B GPU instance slot and recompute world
/// bounds in O(instances) with ZERO CPU re-baking and ZERO splat buffer re-uploads!
#[derive(Clone, Debug)]
pub struct AssembledScene {
    pub local_splats: Vec<SplatGpu>,
    pub splat_instance_ids: Vec<u32>,
    pub instances: Vec<GpuInstance>,
    pub materials: Vec<engine_splat::types::MaterialGpu>,
    pub instance_local_bounds: Vec<(Vec3, Vec3)>,
    pub entity_to_instance: HashMap<EntityId, u32>,
    pub entity_to_material: HashMap<EntityId, u32>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl AssembledScene {
    pub fn to_world_buffer_meta(&self, world: &GameWorld) -> WorldBuffer {
        let mut wb = WorldBuffer::from_splats(world.meta.name.clone(), self.local_splats.clone());
        wb.bounds_min = self.bounds_min;
        wb.bounds_max = self.bounds_max;
        wb.background = world.meta.background;
        wb.default_palette = world.meta.default_palette.clone();
        wb
    }
}

/// Recompute conservative world-space AABB across active GPU instances in O(instances).
pub fn compute_instances_world_bounds(
    instances: &[GpuInstance],
    local_bounds: &[(Vec3, Vec3)],
) -> (Vec3, Vec3) {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for (inst, &(lmin, lmax)) in instances.iter().zip(local_bounds.iter()) {
        if !inst.is_active() {
            continue;
        }
        let model = if inst.is_world_space_live() {
            Mat4::IDENTITY
        } else {
            Mat4::from_cols_array_2d(&inst.model)
        };
        let (wmin, wmax) = transform_aabb(lmin, lmax, model);
        bmin = bmin.min(wmin);
        bmax = bmax.max(wmax);
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        (Vec3::splat(-1.0), Vec3::splat(1.0))
    } else {
        (bmin, bmax)
    }
}

/// Build the 64B `MaterialGpu` for an ECS entity (returns default PBR/pixel material if none attached).
pub fn build_entity_material_gpu(
    world: &GameWorld,
    id: EntityId,
) -> Option<engine_splat::types::MaterialGpu> {
    let e = world.hecs_entity(id)?;
    let is_external = world.ecs.get::<&SplatAssetRefComp>(e).is_ok();
    let mat = world
        .ecs
        .get::<&PixelMaterialComp>(e)
        .ok()
        .map(|m| (*m).clone());
    match mat {
        Some(m) => Some(m.to_gpu(true)),
        None => Some(engine_splat::types::MaterialGpu::default()),
    }
    .map(|mut gpu| {
        if is_external && world.ecs.get::<&PixelMaterialComp>(e).is_err() {
            // Preserve raw external .ply/.splat baked colors/meta when no MaterialComp is attached
            gpu.packed_ext[2] &= 0xFFFF;
        }
        gpu
    })
}

/// Build the 96B `GpuInstance` for an ECS entity (capturing `GlobalTransform`, `EffectiveActive`,
/// exact 64-bit `EntityId`, base `material_id`, and GPU-side tint/opacity override).
pub fn build_entity_gpu_instance_with_mat(
    world: &GameWorld,
    id: EntityId,
    material_id: u32,
    per_splat_mat: bool,
) -> Option<GpuInstance> {
    let e = world.hecs_entity(id)?;
    let mut global = world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY);
    // Align ParticleVolumeComp with bake_world_with_assets & resolve_entity_local_asset_opts (translation-only)
    if world.ecs.get::<&ParticleVolumeComp>(e).is_ok()
        && world.ecs.get::<&SplatAssetRefComp>(e).is_err()
        && world.ecs.get::<&CsgGroupComp>(e).is_err()
        && world.ecs.get::<&ProceduralSdfComp>(e).is_err()
    {
        global = Mat4::from_translation(global.transform_point3(Vec3::ZERO));
    }
    let active = world.is_effective_active(id);
    let is_vol_mat = world
        .ecs
        .get::<&PixelMaterialComp>(e)
        .map(|m| m.shading_model == engine_ecs::components::ShadingModel::VolumetricMedia)
        .unwrap_or(false);
    let mut inst = GpuInstance::from_transform(id.0, global, active)
        .with_material_id(material_id, per_splat_mat)
        .with_volumetric_media(is_vol_mat);
    let is_external = world.ecs.get::<&SplatAssetRefComp>(e).is_ok();
    if is_external {
        if let Ok(m) = world.ecs.get::<&PixelMaterialComp>(e) {
            inst = inst.with_tint_override(m.color, m.opacity, m.tint_override);
        }
    }
    Some(inst)
}

/// Backwards-compatible helper building a `GpuInstance` with `material_id = 0`.
pub fn build_entity_gpu_instance(world: &GameWorld, id: EntityId) -> Option<GpuInstance> {
    build_entity_gpu_instance_with_mat(world, id, 0, false)
}

/// Transform a local AABB by an affine matrix (8-corner conservative world bounds in O(1)).
fn transform_aabb(bmin: Vec3, bmax: Vec3, model: Mat4) -> (Vec3, Vec3) {
    let mut wmin = Vec3::splat(f32::INFINITY);
    let mut wmax = Vec3::splat(f32::NEG_INFINITY);
    for &x in &[bmin.x, bmax.x] {
        for &y in &[bmin.y, bmax.y] {
            for &z in &[bmin.z, bmax.z] {
                let p = model.transform_point3(Vec3::new(x, y, z));
                wmin = wmin.min(p);
                wmax = wmax.max(p);
            }
        }
    }
    (wmin, wmax)
}

/// Assemble a `GameWorld` into GPU-instanced local-space splats + 96B `GpuInstance` table.
/// Includes inactive standalone entities with `INSTANCE_FLAG_ACTIVE = 0` so toggling `Active`
/// in either direction (`true -> false` or `false -> true`) requires ZERO CPU re-baking and
/// ZERO splat buffer re-uploads!
pub fn assemble_scene_instances(
    world: &GameWorld,
    assets: &mut AssetServer,
    res_override: Option<f32>,
) -> AssembledScene {
    let default_res = res_override.unwrap_or(world.meta.default_res).clamp(0.035, 0.45);
    let mut local_splats = Vec::with_capacity(8192);
    let mut splat_instance_ids = Vec::with_capacity(8192);
    let mut instances = Vec::new();
    let mut materials = vec![engine_splat::types::MaterialGpu::default()];
    let mut instance_local_bounds = Vec::new();
    let mut entity_to_instance = HashMap::new();
    let mut entity_to_material = HashMap::new();

    for &id in world.entity_ids() {
        let Some((aid, _model, _ext_mat, _is_external)) =
            resolve_entity_local_asset_opts(world, id, assets, default_res, true)
        else {
            continue;
        };
        let Some(asset) = assets.get(aid) else {
            continue;
        };
        if asset.splats.is_empty() {
            continue;
        }

        let is_csg = world
            .hecs_entity(id)
            .map(|e| world.ecs.get::<&CsgGroupComp>(e).is_ok())
            .unwrap_or(false);

        let (mat_base, per_splat_mat) = if is_csg {
            let base = materials.len() as u32;
            for &cid in world.entity_ids() {
                if world.parent_of(cid) != Some(id) || !world.is_self_active(cid) {
                    continue;
                }
                let Some(ce) = world.hecs_entity(cid) else {
                    continue;
                };
                if world.ecs.get::<&ProceduralSdfComp>(ce).is_err() {
                    continue;
                }
                let slot = materials.len() as u32;
                let mat_gpu = build_entity_material_gpu(world, cid)
                    .unwrap_or_default();
                materials.push(mat_gpu);
                entity_to_material.insert(cid, slot);
            }
            if materials.len() as u32 == base {
                (0u32, false)
            } else {
                (base, true)
            }
        } else {
            let slot = materials.len() as u32;
            let mat_gpu = build_entity_material_gpu(world, id).unwrap_or_default();
            materials.push(mat_gpu);
            entity_to_material.insert(id, slot);
            (slot, false)
        };

        let Some(inst) = build_entity_gpu_instance_with_mat(world, id, mat_base, per_splat_mat) else {
            continue;
        };
        let inst_idx = instances.len() as u32;
        instances.push(inst);
        instance_local_bounds.push((asset.bounds_min, asset.bounds_max));
        entity_to_instance.insert(id, inst_idx);

        local_splats.extend_from_slice(&asset.splats);
        splat_instance_ids.resize(local_splats.len(), inst_idx);
    }

    let (bounds_min, bounds_max) =
        compute_instances_world_bounds(&instances, &instance_local_bounds);

    AssembledScene {
        local_splats,
        splat_instance_ids,
        instances,
        materials,
        instance_local_bounds,
        entity_to_instance,
        entity_to_material,
        bounds_min,
        bounds_max,
    }
}

/// Resolve an exact GPU pixel pick `(entity_id, kind_id)` back to the best ECS `EntitySummary`:
/// - Uses exact 64-bit `EntityId` first (zero `kind_id` collision across instanced entities!).
/// - If the picked entity is a `CsgGroupComp`, drills down to the active child matching `kind_id`
///   so clicking a carved part inside a CSG group selects that specific child entity.
/// - Falls back to `find_by_kind_id(kind_id)` only when `entity_id == 0` (legacy untagged buffers).
pub fn resolve_picked_entity(
    world: &GameWorld,
    entity_id: u64,
    kind_id: u16,
) -> Option<EntitySummary> {
    if entity_id != 0 {
        let id = EntityId(entity_id);
        if let Some(e) = world.hecs_entity(id) {
            if world.ecs.get::<&CsgGroupComp>(e).is_ok() && kind_id > 0 {
                // Drill down into active CSG child matching the pixel's outline_group_id
                for &cid in world.entity_ids() {
                    if world.parent_of(cid) != Some(id) || !world.is_effective_active(cid) {
                        continue;
                    }
                    if let Some(summary) = world.entity_summary(cid) {
                        if summary.kind_id == Some(kind_id) {
                            return Some(summary);
                        }
                    }
                }
            }
            if let Some(summary) = world.entity_summary(id) {
                return Some(summary);
            }
        }
    }
    if kind_id > 0 {
        world.find_by_kind_id(kind_id)
    } else {
        None
    }
}

/// Find the first active enabled `DirectionalLightComp` entity in `world` and return
/// `(entity_id, world_sun_dir, DirectionalLightComp)` (rotation extracted cleanly even under non-uniform parent scale).
pub fn resolve_active_directional_light_with_id(
    world: &GameWorld,
) -> Option<(EntityId, Vec3, DirectionalLightComp)> {
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(light) = world.ecs.get::<&DirectionalLightComp>(e) else {
            continue;
        };
        if !light.enabled {
            continue;
        }
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let sun_dir = global.transform_vector3(Vec3::Z).normalize_or_zero();
        let sun_dir = if sun_dir.length_squared() > 1e-4 {
            sun_dir
        } else {
            Vec3::new(0.45, 0.78, 0.42).normalize()
        };
        return Some((id, sun_dir, (*light).clone()));
    }
    None
}

/// Find the first active enabled `DirectionalLightComp` entity in `world` and return
/// `(world_sun_dir, DirectionalLightComp)`.
pub fn resolve_active_directional_light(world: &GameWorld) -> Option<(Vec3, DirectionalLightComp)> {
    resolve_active_directional_light_with_id(world).map(|(_, dir, light)| (dir, light))
}

/// Extract `(azimuth_deg, elevation_deg)` from a directional light entity's `Transform`
/// (inverse of `Transform::to_mat4()`'s `YXZ` local `+Z` sun direction).
pub fn sun_angles_from_transform(tr: &Transform) -> (f32, f32) {
    let dir = tr.to_mat4().transform_vector3(Vec3::Z).normalize_or_zero();
    if dir.length_squared() <= 1e-6 {
        return (38.0, 54.0);
    }
    let elevation_deg = dir.y.clamp(-1.0, 1.0).asin().to_degrees();
    let azimuth_deg = if dir.x * dir.x + dir.z * dir.z > 1e-8 {
        dir.x.atan2(dir.z).to_degrees()
    } else {
        tr.rot_deg[1]
    };
    (azimuth_deg, elevation_deg)
}

/// Collect all active local lights (`PointLightComp`, `SpotLightComp`, `RectLightComp`),
/// active `SkyLightComp`, and `DirectionalLightComp` shadow parameters into a single renderer DTO.
pub fn collect_scene_lighting_input(
    world: &GameWorld,
    bounds_min: Vec3,
    bounds_max: Vec3,
    settings: &RenderSettings,
) -> engine_core::lighting::SceneLightingInput {
    use engine_core::lighting::{
        LocalLightKind, MAX_LOCAL_LIGHTS, SceneLightingInput, SceneLocalLight, SceneSkyLight,
    };

    let mut out = SceneLightingInput {
        local_lights: Vec::new(),
        sky: SceneSkyLight {
            zenith_srgb: [
                (settings.background_srgb[0] * 1.4 + 0.12).min(1.0),
                (settings.background_srgb[1] * 1.5 + 0.16).min(1.0),
                (settings.background_srgb[2] * 1.6 + 0.22).min(1.0),
            ],
            horizon_srgb: [
                (settings.background_srgb[0] * 1.6 + 0.28).min(1.0),
                (settings.background_srgb[1] * 1.6 + 0.30).min(1.0),
                (settings.background_srgb[2] * 1.6 + 0.36).min(1.0),
            ],
            ground_srgb: [
                (settings.background_srgb[0] * 0.7 + 0.06).min(1.0),
                (settings.background_srgb[1] * 0.7 + 0.06).min(1.0),
                (settings.background_srgb[2] * 0.7 + 0.08).min(1.0),
            ],
            intensity: settings.lighting.sky_intensity,
            procedural_atmosphere: false,
            enabled: true,
        },
        scene_bounds_min: bounds_min.to_array(),
        scene_bounds_max: bounds_max.to_array(),
        sun_cast_shadows: settings.lighting.shadows_enabled,
        sun_shadow_bias: settings.lighting.shadow_bias,
        sun_normal_bias: settings.lighting.shadow_normal_bias,
        sun_contact_len: settings.lighting.contact_shadow_length,
        sun_cascade_count: 2,
    };

    if let Some((_, _, dl)) = resolve_active_directional_light_with_id(world) {
        out.sun_cast_shadows = settings.lighting.shadows_enabled && dl.cast_shadows;
        out.sun_shadow_bias = dl.shadow_bias;
        out.sun_normal_bias = dl.normal_bias;
        out.sun_contact_len = dl.contact_shadow_length;
        out.sun_cascade_count = dl.cascade_count.clamp(1, 2);
    }

    let mut found_sky = false;
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let world_pos = global.transform_point3(Vec3::ZERO);
        // Light emission forward direction is local -Z
        let emit_dir = {
            let d = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
            if d.length_squared() > 1e-4 {
                d
            } else {
                Vec3::NEG_Y
            }
        };

        if !found_sky {
            if let Ok(sky) = world.ecs.get::<&SkyLightComp>(e) {
                found_sky = true;
                out.sky = SceneSkyLight {
                    zenith_srgb: sky.zenith_color,
                    horizon_srgb: sky.horizon_color,
                    ground_srgb: sky.ground_color,
                    intensity: sky.intensity * settings.lighting.sky_intensity,
                    procedural_atmosphere: sky.mode == SkyLightMode::ProceduralAtmosphere,
                    enabled: sky.enabled,
                };
            }
        }

        if out.local_lights.len() < MAX_LOCAL_LIGHTS {
            if let Ok(pl) = world.ecs.get::<&PointLightComp>(e) {
                if pl.enabled && pl.intensity > 0.0 && pl.radius > 0.01 {
                    out.local_lights.push(SceneLocalLight {
                        kind: LocalLightKind::Point,
                        position: world_pos.to_array(),
                        direction: emit_dir.to_array(),
                        color_srgb: pl.color,
                        intensity: pl.intensity,
                        radius: pl.radius,
                        source_radius: pl.source_radius,
                        inner_cone_deg: 0.0,
                        outer_cone_deg: 0.0,
                        falloff_exponent: pl.falloff_exponent,
                        use_inverse_squared: pl.use_inverse_squared,
                        rect_width: 0.0,
                        rect_height: 0.0,
                        cast_shadows: settings.lighting.shadows_enabled && pl.cast_shadows,
                    });
                }
            }
        }

        if out.local_lights.len() < MAX_LOCAL_LIGHTS {
            if let Ok(sl) = world.ecs.get::<&SpotLightComp>(e) {
                if sl.enabled && sl.intensity > 0.0 && sl.radius > 0.01 {
                    out.local_lights.push(SceneLocalLight {
                        kind: LocalLightKind::Spot,
                        position: world_pos.to_array(),
                        direction: emit_dir.to_array(),
                        color_srgb: sl.color,
                        intensity: sl.intensity,
                        radius: sl.radius,
                        source_radius: sl.source_radius,
                        inner_cone_deg: sl.inner_cone_deg.clamp(1.0, 88.0),
                        outer_cone_deg: sl.outer_cone_deg.clamp(2.0, 89.0),
                        falloff_exponent: sl.falloff_exponent,
                        use_inverse_squared: sl.use_inverse_squared,
                        rect_width: 0.0,
                        rect_height: 0.0,
                        cast_shadows: settings.lighting.shadows_enabled && sl.cast_shadows,
                    });
                }
            }
        }

        if out.local_lights.len() < MAX_LOCAL_LIGHTS {
            if let Ok(rl) = world.ecs.get::<&RectLightComp>(e) {
                if rl.enabled && rl.intensity > 0.0 && rl.radius > 0.01 {
                    out.local_lights.push(SceneLocalLight {
                        kind: LocalLightKind::Rect,
                        position: world_pos.to_array(),
                        direction: emit_dir.to_array(),
                        color_srgb: rl.color,
                        intensity: rl.intensity,
                        radius: rl.radius,
                        source_radius: 0.5 * rl.width.max(rl.height),
                        inner_cone_deg: 0.0,
                        outer_cone_deg: 89.0,
                        falloff_exponent: 2.0,
                        use_inverse_squared: true,
                        rect_width: rl.width.max(0.05),
                        rect_height: rl.height.max(0.05),
                        cast_shadows: false,
                    });
                }
            }
        }
    }

    out
}

/// Produce an updated `Transform` whose local `+Z` sun direction matches `(azimuth_deg, elevation_deg)`
/// while preserving position, scale, and Z roll.
pub fn transform_with_sun_angles(
    tr: &Transform,
    azimuth_deg: f32,
    elevation_deg: f32,
) -> Transform {
    let mut out = *tr;
    out.rot_deg[0] = -elevation_deg.clamp(-89.0, 89.0);
    out.rot_deg[1] = azimuth_deg.clamp(-180.0, 180.0);
    out
}

/// Convert an editor/runtime `OrbitCamera` viewpoint into `(Transform, CameraComp)` for a camera entity
/// ("Align to Viewport"), cleanly handling optional parent transforms.
pub fn camera_transform_and_comp_from_orbit(
    orbit: &OrbitCamera,
    existing: &CameraComp,
    parent_global: Option<Mat4>,
    existing_scale: [f32; 3],
) -> (Transform, CameraComp) {
    let eye = orbit.eye_position();
    let yaw_deg = orbit.yaw.to_degrees().rem_euclid(360.0);
    let yaw_deg = if yaw_deg > 180.0 { yaw_deg - 360.0 } else { yaw_deg };
    let pitch_deg = orbit.pitch.to_degrees().clamp(-85.0, 85.0);
    let world_rot = Quat::from_euler(
        EulerRot::YXZ,
        yaw_deg.to_radians(),
        (-pitch_deg).to_radians(),
        0.0,
    );

    let tr = if let Some(p_mat) = parent_global {
        let p_inv = p_mat.inverse();
        let world_mat = Mat4::from_rotation_translation(world_rot, eye);
        let local_mat = p_inv * world_mat;
        let local_pos = local_mat.transform_point3(Vec3::ZERO);
        // Orthonormalize local basis to stay shear-safe under non-uniform parent scale
        let l_back = local_mat.transform_vector3(Vec3::Z).normalize_or_zero();
        let l_back = if l_back.length_squared() > 1e-4 {
            l_back
        } else {
            Vec3::Z
        };
        let l_right = local_mat.transform_vector3(Vec3::X).normalize_or_zero();
        let l_pitch = l_back.y.clamp(-1.0, 1.0).asin().clamp(-1.48, 1.48);
        let l_yaw = if l_back.x * l_back.x + l_back.z * l_back.z > 1e-6 {
            l_back.x.atan2(l_back.z)
        } else if l_right.length_squared() > 1e-4 {
            (-l_right.z).atan2(l_right.x)
        } else {
            0.0
        };
        Transform {
            pos: local_pos.to_array(),
            rot_deg: [-l_pitch.to_degrees(), l_yaw.to_degrees(), 0.0],
            scale: existing_scale,
        }
    } else {
        Transform {
            pos: eye.to_array(),
            rot_deg: [-pitch_deg, yaw_deg, 0.0],
            scale: existing_scale,
        }
    };

    let mut cam = existing.clone();
    cam.projection = orbit.projection;
    cam.fov_y_deg = orbit.fov_y_deg.clamp(15.0, 110.0);
    cam.ortho_half_height = orbit.ortho_half_height.max(0.25);
    cam.focus_distance = orbit.distance.max(0.5);
    cam.near = orbit.near.max(0.01);
    cam.far = orbit.far.max(cam.near + 1.0);
    (tr, cam)
}

/// Derive effective `RenderSettings` by overlaying any active enabled `DirectionalLightComp`
/// (direction, relight intensity, ambient, and sRGB tint color) onto `base`.
/// Shared by `EngineHost` (Studio/Player/IPC) and offline `claw` CLI for exact visual parity!
pub fn resolve_effective_render_settings(world: &GameWorld, base: &RenderSettings) -> RenderSettings {
    let mut settings = base.clone();
    if let Some((sun_dir, light)) = resolve_active_directional_light(world) {
        settings.sun_elevation_deg = sun_dir.y.clamp(-1.0, 1.0).asin().to_degrees();
        settings.sun_azimuth_deg = sun_dir.x.atan2(sun_dir.z).to_degrees();
        settings.sun_color_srgb = light.color;
        settings.relight_strength = light.intensity.clamp(0.0, 1.5);
        settings.ambient_strength = light.ambient.clamp(0.0, 1.0);
    }
    if let Some(ref fog) = world.volumetric_fog {
        settings.volumetric_fog = fog.clone();
    }
    settings
}

/// Find the active primary `CameraComp` entity (falling back to any active `CameraComp`) and
/// convert its pure `GlobalTransform` rotation/translation + projection parameters into an `OrbitCamera`.
/// Preserves exact `eye_position() == pos` even at steep top-down/up pitch (`±90°`) and under non-uniform parent scale!
pub fn resolve_primary_camera(
    world: &GameWorld,
    base_cam: &OrbitCamera,
) -> Option<(OrbitCamera, EntityId)> {
    let mut fallback: Option<(OrbitCamera, EntityId)> = None;
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(cc) = world.ecs.get::<&CameraComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let pos = global.transform_point3(Vec3::ZERO);
        // Orthonormal basis via direct axis transform (safe even under sheared non-uniform parent scale!)
        let fwd = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
        let fwd = if fwd.length_squared() > 1e-4 {
            fwd
        } else {
            Vec3::NEG_Z
        };
        let right_raw = global.transform_vector3(Vec3::X).normalize_or_zero();
        let right = if right_raw.length_squared() > 1e-4 {
            right_raw
        } else {
            Vec3::X
        };
        let back = -fwd;
        let pitch = back.y.clamp(-1.0, 1.0).asin().clamp(-1.48, 1.48);
        let yaw = if back.x * back.x + back.z * back.z > 1e-6 {
            back.x.atan2(back.z)
        } else {
            // Looking straight down/up: recover yaw from camera's world +X right axis!
            (-right.z).atan2(right.x)
        };
        let dist = cc.focus_distance.max(0.5);
        // Compute target from the clamped (yaw, pitch) basis so eye_position() == pos exactly!
        let actual_back = Vec3::new(pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos())
            .normalize();
        let cam = OrbitCamera {
            target: pos - actual_back * dist,
            yaw,
            pitch,
            distance: dist,
            fov_y_deg: cc.fov_y_deg.clamp(15.0, 110.0),
            ortho_half_height: cc.ortho_half_height.max(0.25),
            near: cc.near.max(0.01),
            far: cc.far.max(cc.near + 1.0),
            projection: cc.projection,
            pixel_snap: base_cam.pixel_snap,
            auto_turntable: false,
            turntable_speed: base_cam.turntable_speed,
        };
        if cc.is_primary {
            return Some((cam, id));
        }
        if fallback.is_none() {
            fallback = Some((cam, id));
        }
    }
    fallback
}

/// Bake / assemble an entire `GameWorld` into a world-space `WorldBuffer`, caching all local-space
/// procedural & external splat assets inside `assets` (`AssetServer`) so Transform/Active edits
/// incur ZERO redundant CPU SDF voxel sweeps!
pub fn bake_world_with_assets(
    world: &GameWorld,
    assets: &mut AssetServer,
    res_override: Option<f32>,
) -> WorldBuffer {
    let default_res = res_override.unwrap_or(world.meta.default_res).clamp(0.035, 0.45);
    let mut splats = Vec::with_capacity(8192);

    for &id in world.entity_ids() {
        let Some((aid, model, ext_mat, is_external)) =
            resolve_entity_local_asset(world, id, assets, default_res)
        else {
            continue;
        };
        let Some(asset) = assets.get(aid) else {
            continue;
        };
        let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
        for s in &asset.splats {
            let mut ws = if is_identity { *s } else { s.transformed(model) };
            if is_external {
                if let Some(ref m) = ext_mat {
                    apply_pixel_material_to_external_splat(&mut ws, m);
                }
            }
            splats.push(ws);
        }
    }

    let (bmin, bmax) = compute_bounds(&splats);
    let mut wb = WorldBuffer::from_splats(world.meta.name.clone(), splats);
    wb.bounds_min = bmin;
    wb.bounds_max = bmax;
    wb.background = world.meta.background;
    wb.default_palette = world.meta.default_palette.clone();
    wb
}

/// Stateless convenience wrapper around `bake_world_with_assets` for one-off CLI/test baking.
pub fn bake_world(world: &GameWorld, res_override: Option<f32>) -> WorldBuffer {
    let mut tmp_assets = AssetServer::new();
    bake_world_with_assets(world, &mut tmp_assets, res_override)
}

pub fn builtin_world_by_name(name: &str) -> Option<GameWorld> {
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "mpm_playground" | "mpm-playground" | "mpm" => return Some(preset_mpm_playground()),
        "gas_arena" | "gas-arena" | "gas" | "gameplay" => return Some(preset_gas_arena()),
        _ => {}
    }
    let script = match lower.as_str() {
        "floating_island" | "floating-island" | "island" => preset_floating_island(),
        "retro_monolith" | "retro-monolith" | "monolith" => preset_retro_monolith(),
        "footprint_showcase" | "footprint-showcase" | "footprints" => preset_footprint_showcase(),
        _ => return None,
    };
    Some(import_scene_script(&script))
}

/// Built-in 6-Material Unified PhysGaussian MLS-MPM Playground using pure orthogonal ECS components:
/// Elastic Jelly + Dynamic Rigid Crate + Kinematic Sweeper + Drucker-Prager Sand +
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
        name: "SandMound".into(),
        tags: vec!["mpm".into(), "sand".into()],
        transform: Transform {
            pos: [0.85, 1.15, 0.55],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.48 },
            op: CsgOp::Union,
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
    world.spawn_blueprint(EntityBlueprint {
        name: "Snowball".into(),
        tags: vec!["mpm".into(), "snow".into(), "destructible".into()],
        transform: Transform {
            pos: [1.95, 1.45, -0.15],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.44 },
            op: CsgOp::Union,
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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

    // 11. First-Class Main Game Camera entity (adopted by claw-player & previewable in claw-studio!)
    world.spawn_blueprint(EntityBlueprint {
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
    use engine_ecs::components::{AbilitySystemComp, ScriptComp, ScriptValue};
    use engine_gas::{
        AbilityDef, DurationPolicy, GameplayEffectDef, GameplayEffectModifier, GameplayTag,
        ModifierMagnitude, ModifierOp,
    };
    use std::collections::BTreeMap;

    let mut world = GameWorld::new(SceneMeta {
        name: "Luau + GAS Gameplay Arena".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.08, 0.10, 0.19],
    });

    // 1. Static Stone Arena Floor
    world.spawn_blueprint(EntityBlueprint {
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

    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
        name: "ArenaSand".into(),
        tags: vec!["mpm".into(), "sand".into()],
        transform: Transform {
            pos: [-0.25, 0.72, 0.90],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.36 },
            op: CsgOp::Union,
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
        }),
        ..Default::default()
    });

    world
}

/// Helper to read all active `ProceduralSdfComp` entities from a `GameWorld` with resolved world `GlobalTransform`.
pub fn collect_world_solids(world: &GameWorld) -> Vec<(EntityId, String, SolidNode)> {
    let mut out = Vec::new();
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        if let Some(e) = world.hecs_entity(id) {
            if let Ok(sdf) = world.ecs.get::<&ProceduralSdfComp>(e) {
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
                let name = world
                    .ecs
                    .get::<&Name>(e)
                    .map(|n| n.0.clone())
                    .unwrap_or_default();
                let mat = world
                    .ecs
                    .get::<&PixelMaterialComp>(e)
                    .ok()
                    .map(|m| (*m).clone());
                let anim = world
                    .ecs
                    .get::<&ProceduralAnimComp>(e)
                    .ok()
                    .map(|a| *a);
                out.push((
                    id,
                    name.clone(),
                    to_baker_solid(
                        &name,
                        pos,
                        rot_deg,
                        scale,
                        &sdf,
                        mat.as_ref(),
                        anim.as_ref(),
                    ),
                ));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::world::EntityPatch;

    #[test]
    fn moving_standalone_sdf_or_toggling_active_hits_asset_cache_with_zero_rebake() {
        let mut world = GameWorld::new(SceneMeta::default());
        let id = world.spawn_blueprint(EntityBlueprint {
            name: "StandaloneOrb".into(),
            transform: Transform {
                pos: [0.0, 1.0, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.5 },
                ..Default::default()
            }),
            material: Some(PixelMaterialComp::default()),
            ..Default::default()
        });

        let mut assets = AssetServer::new();
        let wb1 = bake_world_with_assets(&world, &mut assets, Some(0.15));
        assert!(!wb1.splats.is_empty());
        assert_eq!(assets.bake_count(), 1);

        // Move Transform -> AssetServer must NOT re-bake!
        world
            .patch_entity(
                id,
                EntityPatch {
                    transform: Some(Transform {
                        pos: [3.0, 2.0, -1.0],
                        rot_deg: [15.0, 30.0, 0.0],
                        scale: [1.2, 1.2, 1.2],
                    }),
                    ..Default::default()
                },
            )
            .unwrap();
        let wb2 = bake_world_with_assets(&world, &mut assets, Some(0.15));
        assert_eq!(
            assets.bake_count(),
            1,
            "Transform move on standalone SDF must hit AssetServer cache with ZERO re-bake"
        );
        assert!((wb2.center() - Vec3::new(3.0, 2.0, -1.0)).length() < 0.25);

        // Toggle Active=false -> ZERO re-bake, empty splats
        world
            .patch_entity(
                id,
                EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        let wb3 = bake_world_with_assets(&world, &mut assets, Some(0.15));
        assert_eq!(assets.bake_count(), 1);
        assert!(wb3.splats.is_empty());
    }

    #[test]
    fn stale_asset_id_resolves_via_source_uri_without_collision() {
        let mut assets = AssetServer::new();
        // Occupy AssetId(1) with a totally different dummy asset (simulating prior scene in session)
        let dummy_id = assets.insert_raw(
            "WrongAsset",
            None,
            vec![SplatGpu::new(
                Vec3::new(99.0, 99.0, 99.0),
                1.0,
                [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
                [10, 10, 10],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )],
        );
        assert_eq!(dummy_id, AssetId(1));

        // Insert target asset under URI "virtual://hero.splat" (gets AssetId(2))
        let hero_id = assets.insert_raw(
            "HeroAsset",
            Some("virtual://hero.splat".to_string()),
            vec![SplatGpu::new(
                Vec3::new(1.0, 2.0, 3.0),
                1.0,
                [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
                [200, 100, 50],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )],
        );
        assert_eq!(hero_id, AssetId(2));

        // Entity reloaded from disk carries STALE AssetId(1) + valid source_uri
        let mut world = GameWorld::new(SceneMeta::default());
        world.spawn_blueprint(EntityBlueprint {
            name: "ReloadedHero".into(),
            splat_asset: Some(SplatAssetRefComp {
                asset: AssetId(1),
                source_uri: Some("virtual://hero.splat".to_string()),
            }),
            material: Some(PixelMaterialComp {
                color: [255, 0, 128],
                tint_override: true,
                outline_group_id: 9,
                ..Default::default()
            }),
            ..Default::default()
        });

        let wb = bake_world_with_assets(&world, &mut assets, None);
        assert_eq!(wb.splats.len(), 1);
        assert!(
            (wb.splats[0].position() - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4,
            "Must resolve via source_uri (HeroAsset), not collide with stale AssetId(1)"
        );
        let (rgb, _) = unpack_rgb_ramp(wb.splats[0].cov0_color[3]);
        assert_eq!(rgb, [255, 0, 128]);
    }

    #[test]
    fn import_scene_script_appends_default_sun_and_camera_without_shifting_ids() {
        let script = preset_floating_island();
        let expected_content_count = script.solids.len() + script.emitters.len() + 1; // +1 for CsgSculptGroup
        let world = import_scene_script(&script);

        // Existing entity IDs (e.g. CsgSculptGroup=#1, PondWater=#6) remain unchanged;
        // SunLight & MainCamera are appended at the end.
        assert_eq!(world.entity_count(), expected_content_count + 2);
        let (sun_id, sun_dir, light) =
            resolve_active_directional_light_with_id(&world).expect("default SunLight");
        assert_eq!(sun_id, EntityId((expected_content_count + 1) as u64));
        assert!(light.enabled);

        let default_rs = RenderSettings::default();
        let eff_rs = resolve_effective_render_settings(&world, &default_rs);
        assert!(
            (sun_dir - default_rs.sun_direction()).length() < 1e-4,
            "default SunLight direction must match RenderSettings::default() bit-for-bit"
        );
        assert!((eff_rs.relight_strength - default_rs.relight_strength).abs() < 1e-5);
        assert!((eff_rs.ambient_strength - default_rs.ambient_strength).abs() < 1e-5);
        assert_eq!(eff_rs.sun_color_srgb, default_rs.sun_color_srgb);

        let (cam, cam_id) =
            resolve_primary_camera(&world, &OrbitCamera::new_isometric()).expect("default MainCamera");
        assert_eq!(cam_id, EntityId((expected_content_count + 2) as u64));
        assert_eq!(cam.projection, engine_core::camera::ProjectionMode::Orthographic);
        assert!(cam.ortho_half_height > 0.5);
    }

    #[test]
    fn directional_light_azimuth_elevation_roundtrip() {
        let base = Transform {
            pos: [1.0, 2.0, 3.0],
            rot_deg: [0.0, 0.0, 15.0],
            scale: [1.0; 3],
        };
        for &(az, el) in &[(38.0f32, 54.0f32), (-125.0, 22.0), (145.0, 78.0), (0.0, 5.0)] {
            let tr = transform_with_sun_angles(&base, az, el);
            let (az2, el2) = sun_angles_from_transform(&tr);
            assert!((az - az2).abs() < 1e-3, "az mismatch: {az} vs {az2}");
            assert!((el - el2).abs() < 1e-3, "el mismatch: {el} vs {el2}");
            assert_eq!(tr.pos, base.pos);
            assert_eq!(tr.rot_deg[2], base.rot_deg[2]);
        }
    }

    #[test]
    fn camera_align_from_orbit_camera_roundtrip() {
        let mut orbit = OrbitCamera::new_isometric();
        orbit.target = Vec3::new(0.6, 0.8, -0.4);
        orbit.yaw = 1.15;
        orbit.pitch = 0.52;
        orbit.distance = 8.4;
        orbit.ortho_half_height = 2.9;
        orbit.projection = engine_core::camera::ProjectionMode::Perspective;
        orbit.fov_y_deg = 48.0;

        let existing = CameraComp::default();
        let (tr, cc) = camera_transform_and_comp_from_orbit(&orbit, &existing, None, [1.0; 3]);

        let mut world = GameWorld::new(SceneMeta::default());
        world.spawn_blueprint(EntityBlueprint {
            name: "AlignedCam".into(),
            transform: tr,
            camera: Some(cc),
            ..Default::default()
        });

        let (resolved, _) =
            resolve_primary_camera(&world, &OrbitCamera::new_isometric()).expect("camera");
        assert!(
            (resolved.eye_position() - orbit.eye_position()).length() < 1e-3,
            "eye mismatch: {:?} vs {:?}",
            resolved.eye_position(),
            orbit.eye_position()
        );
        assert!((resolved.yaw - orbit.yaw).abs() < 1e-3);
        assert!((resolved.pitch - orbit.pitch).abs() < 1e-3);
        assert!((resolved.distance - orbit.distance).abs() < 1e-3);
        assert_eq!(resolved.projection, orbit.projection);
        assert!((resolved.fov_y_deg - orbit.fov_y_deg).abs() < 1e-3);
    }
}
