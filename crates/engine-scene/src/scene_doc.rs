use engine_assets::asset_server::AssetServer;
use engine_assets::importers::ink_studio::{
    import_scene_script, to_baker_solid, to_baker_volume,
};
use engine_core::camera::OrbitCamera;
use engine_core::render_settings::{AnimMode, AssetId, FootprintShape, RenderSettings};
use engine_ecs::components::{
    CameraComp, ClothPinMode, ClothSheetComp, CsgGroupComp, DestructibleVoxelComp,
    DirectionalLightComp, EntityId, EnvironmentFieldComp, ForceFieldComp, ForceFieldKind,
    GlobalTransform, MpmBodyComp, MpmMaterialKind, Name, ParticleVolumeComp, PixelMaterialComp,
    PointLightComp, ProceduralAnimComp, ProceduralSdfComp, RectLightComp, SkyLightComp,
    SkyLightMode, SplatAssetRefComp, SplatPaintLayerComp, SpotLightComp, SpriteExtrudeComp,
    TerrainComp, Transform,
};
use engine_ecs::world::{EntityBlueprint, EntitySummary, GameWorld, SceneMeta};
use engine_splat::baker::{
    bake_scene_script, preset_floating_island, preset_footprint_showcase, preset_retro_monolith,
};
use engine_splat::paint::{
    BuiltInStamp, PaintBlendMode, PaintDab, PaintFalloff, PaintOp, PaintStrokeStyle,
    apply_paint_layer_to_splats_with_offset,
};
use engine_splat::scene_script::{SceneScript, SolidNode};
use engine_splat::sdf::{CsgOp, SdfAxis, SdfModifier, SdfShape};
use engine_splat::sprite_extrude::{BuiltInSprite, SpriteExtrudeProfile};
use engine_splat::types::{
    GpuInstance, MaterialGpu, SplatGpu, WorldBuffer, compute_bounds, covariance_from_basis,
    pack_kind_footprint, pack_rgb_ramp, tangent_basis, unpack_kind_footprint, unpack_rgb_ramp,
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

/// Build `AssetImportOptions` from an entity's `SplatAssetRefComp` settings.
pub fn import_options_from_asset_ref(
    aref: &SplatAssetRefComp,
) -> engine_assets::codecs::AssetImportOptions {
    let mut opts = engine_assets::codecs::AssetImportOptions::default();
    opts.res = aref.import_res;
    if let Some(cap) = aref.max_splats {
        opts.max_splats = cap;
    }
    opts.stylize_pixel = aref.stylize_pixel;
    opts
}

/// Create a first-class ECS `GameWorld` containing an imported external 3D / 3DGS asset
/// registered in `AssetServer` (editable, transformable, duplicable, MPM-ready!).
pub fn world_from_external_splat_file(
    path: &Path,
    assets: &mut AssetServer,
) -> Result<GameWorld, String> {
    world_from_external_splat_file_with_options(
        path,
        assets,
        &engine_assets::codecs::AssetImportOptions::default(),
    )
}

/// Create a first-class ECS `GameWorld` from any supported external 3D or compressed 3DGS file
/// (`.glb`, `.gltf`, `.obj`, `.vox`, `.spz`, `.compressed.ply`, `.ply`, `.splat`, `.bin`) with
/// explicit `AssetImportOptions`.
pub fn world_from_external_splat_file_with_options(
    path: &Path,
    assets: &mut AssetServer,
    opts: &engine_assets::codecs::AssetImportOptions,
) -> Result<GameWorld, String> {
    let asset_id = assets.load_file_with_options(path, opts)?;
    let name = assets
        .get(asset_id)
        .map(|a| a.name.clone())
        .unwrap_or_else(|| "ImportedAsset".to_string());
    let uri = assets
        .get(asset_id)
        .and_then(|a| a.source_uri.clone());

    let fmt = engine_assets::codecs::AssetFormat::from_path(path);
    let is_stylized_mesh = matches!(
        fmt,
        Some(
            engine_assets::codecs::AssetFormat::Glb
                | engine_assets::codecs::AssetFormat::Gltf
                | engine_assets::codecs::AssetFormat::Obj
                | engine_assets::codecs::AssetFormat::Vox
        )
    ) && opts.stylize_pixel;

    let mut world = GameWorld::new(SceneMeta {
        name: name.clone(),
        default_res: opts.res.unwrap_or(0.11),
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
            import_res: opts.res,
            max_splats: Some(opts.max_splats),
            stylize_pixel: opts.stylize_pixel,
        }),
        material: Some(PixelMaterialComp {
            color: [255, 255, 255],
            ramp_id: 0,
            footprint: if is_stylized_mesh {
                FootprintShape::HardDisc
            } else {
                FootprintShape::SoftGaussian
            },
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
    match serde_json::to_string(&sdf.shape) {
        Ok(j) => j.hash(h),
        Err(_) => format!("{:?}", sdf.shape).hash(h),
    }
    match serde_json::to_string(&sdf.op) {
        Ok(j) => j.hash(h),
        Err(_) => format!("{:?}", sdf.op).hash(h),
    }
    if !sdf.modifiers.is_empty() {
        match serde_json::to_string(&sdf.modifiers) {
            Ok(j) => j.hash(h),
            Err(_) => format!("{:?}", sdf.modifiers).hash(h),
        }
    }
    hash_f32(h, sdf.splat_scale);
    hash_f32(h, sdf.anisotropy);
    hash_f32(h, sdf.jitter);
}

fn hash_file_meta(h: &mut DefaultHasher, uri: &str) {
    uri.hash(h);
    if let Ok(meta) = std::fs::metadata(uri) {
        meta.len().hash(h);
        if let Ok(mod_t) = meta.modified() {
            if let Ok(dur) = mod_t.duration_since(std::time::UNIX_EPOCH) {
                dur.as_secs().hash(h);
                dur.subsec_nanos().hash(h);
            }
        }
    }
}

fn hash_sprite_extrude(h: &mut DefaultHasher, se: &SpriteExtrudeComp) {
    hash_str(h, "sprite_extrude_v1");
    if let Some(ref uri) = se.source_uri {
        hash_file_meta(h, uri);
    }
    if let SpriteExtrudeProfile::Heightmap {
        height_uri: Some(ref huri),
        ..
    } = se.profile
    {
        hash_file_meta(h, huri);
    }
    match serde_json::to_string(&se.builtin_sprite) {
        Ok(j) => j.hash(h),
        Err(_) => format!("{:?}", se.builtin_sprite).hash(h),
    }
    match serde_json::to_string(&se.profile) {
        Ok(j) => j.hash(h),
        Err(_) => format!("{:?}", se.profile).hash(h),
    }
    hash_f32(h, se.pixel_size);
    se.alpha_threshold.hash(h);
    hash_f32(h, se.side_darken);
    hash_f32(h, se.outline_darken);
    (se.footprint as u8).hash(h);
    se.outline_group_id.hash(h);
    se.ramp_id.hash(h);
}

fn hash_paint_layer(h: &mut DefaultHasher, layer: &SplatPaintLayerComp) {
    hash_str(h, "splat_paint_layer_v1");
    layer.enabled.hash(h);
    layer.palette.len().hash(h);
    match serde_json::to_string(&layer.ops) {
        Ok(j) => j.hash(h),
        Err(_) => format!("{:?}", layer.ops).hash(h),
    }
    for op in &layer.ops {
        if let PaintOp::ProjectionDecal {
            source_uri: Some(uri),
            ..
        } = op
        {
            hash_file_meta(h, uri);
        }
    }
}

/// Apply an entity's active `SplatPaintLayerComp` onto local-space `splats` in place, resolving
/// any external PNG decal textures via `engine_assets::sprite_extrude::load_paint_decal_texture`.
pub fn apply_entity_paint_layer_in_place(
    world: &GameWorld,
    id: EntityId,
    splats: &mut [SplatGpu],
    slot_offset: u16,
) {
    let Some(e) = world.hecs_entity(id) else {
        return;
    };
    let Ok(layer) = world.ecs.get::<&SplatPaintLayerComp>(e) else {
        return;
    };
    if !layer.has_active_paint() {
        return;
    }
    let mut decal_cache: HashMap<String, Option<(u32, u32, Vec<u8>)>> = HashMap::new();
    apply_paint_layer_to_splats_with_offset(splats, &layer, slot_offset, |uri| {
        decal_cache
            .entry(uri.to_string())
            .or_insert_with(|| engine_assets::sprite_extrude::load_paint_decal_texture(uri, None))
            .clone()
    });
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
/// If the entity carries an active `SplatPaintLayerComp`, transparently evaluates the
/// non-destructive paint stack onto a cached derivative asset in `AssetServer`.
pub fn resolve_entity_local_asset_opts(
    world: &GameWorld,
    id: EntityId,
    assets: &mut AssetServer,
    default_res: f32,
    include_inactive: bool,
) -> Option<(AssetId, Mat4, Option<PixelMaterialComp>, bool)> {
    let (base_aid, model, ext_mat, is_external, csg_child_count) =
        resolve_entity_base_local_asset_opts(world, id, assets, default_res, include_inactive)?;

    let e = world.hecs_entity(id)?;
    let paint_layer = world
        .ecs
        .get::<&SplatPaintLayerComp>(e)
        .ok()
        .filter(|l| l.has_active_paint())
        .map(|l| (*l).clone());

    let Some(layer) = paint_layer else {
        return Some((base_aid, model, ext_mat, is_external));
    };

    let slot_offset = csg_child_count.saturating_sub(1) as u16;
    let mut hasher = DefaultHasher::new();
    hash_str(&mut hasher, "painted_overlay_v1");
    base_aid.0.hash(&mut hasher);
    slot_offset.hash(&mut hasher);
    is_external.hash(&mut hasher);
    if is_external {
        if let Some(ref m) = ext_mat {
            m.tint_override.hash(&mut hasher);
            m.color.hash(&mut hasher);
            m.ramp_id.hash(&mut hasher);
            (m.footprint as u8).hash(&mut hasher);
            m.outline_group_id.hash(&mut hasher);
            hash_f32(&mut hasher, m.opacity);
        }
    }
    hash_paint_layer(&mut hasher, &layer);
    let paint_hash = hasher.finish();

    if let Some(cached_aid) = assets.get_procedural_id(paint_hash) {
        return Some((cached_aid, model, None, false));
    }

    let mut painted_splats = assets.get(base_aid)?.splats.clone();
    if is_external {
        if let Some(ref m) = ext_mat {
            for s in &mut painted_splats {
                apply_pixel_material_to_external_splat(s, m);
            }
        }
    }
    let mut decal_cache: HashMap<String, Option<(u32, u32, Vec<u8>)>> = HashMap::new();
    apply_paint_layer_to_splats_with_offset(&mut painted_splats, &layer, slot_offset, |uri| {
        decal_cache
            .entry(uri.to_string())
            .or_insert_with(|| engine_assets::sprite_extrude::load_paint_decal_texture(uri, None))
            .clone()
    });
    let name = world
        .ecs
        .get::<&Name>(e)
        .map(|n| n.0.clone())
        .unwrap_or_else(|_| format!("Entity_{}", id.0));
    let painted_aid =
        assets.get_or_bake_procedural(paint_hash, format!("Painted_{name}"), move || painted_splats);
    Some((painted_aid, model, None, false))
}

/// Resolve an entity's unpainted local-space base `AssetId` directly from `AssetServer` cache
/// (used by live 60 FPS `PaintBlendMode::Erase` viewport preview without re-baking).
pub fn resolve_entity_unpainted_local_asset(
    world: &GameWorld,
    id: EntityId,
    assets: &mut AssetServer,
    default_res: f32,
) -> Option<AssetId> {
    resolve_entity_base_local_asset_opts(world, id, assets, default_res, true)
        .map(|(aid, _, _, _, _)| aid)
}

fn resolve_entity_base_local_asset_opts(
    world: &GameWorld,
    id: EntityId,
    assets: &mut AssetServer,
    default_res: f32,
    include_inactive: bool,
) -> Option<(AssetId, Mat4, Option<PixelMaterialComp>, bool, usize)> {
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
        let import_opts = import_options_from_asset_ref(&aref);
        let resolved_id = if let Some(ref uri) = aref.source_uri {
            assets
                .ensure_uri_loaded_with_options(uri, &import_opts)
                .ok()
                .or_else(|| assets.get(aref.asset).map(|a| a.id))
        } else {
            assets.get(aref.asset).map(|a| a.id)
        };
        if let Some(aid) = resolved_id {
            return Some((aid, global, mat, true, 1));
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
        let csg_count = child_solids.len();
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
        return Some((aid, global, None, false, csg_count));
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
        return Some((aid, global, None, false, 1));
    }

    // 4. 2D Pixel Art SpriteExtrudeComp: cached in local space, preserving per-pixel RGBA colors!
    if let Ok(se) = world.ecs.get::<&SpriteExtrudeComp>(e) {
        let mut hasher = DefaultHasher::new();
        hash_sprite_extrude(&mut hasher, &se);
        let hash = hasher.finish();
        let se_cloned = (*se).clone();
        let aid = assets.get_or_bake_procedural(hash, format!("Sprite_{name}"), move || {
            engine_assets::sprite_extrude::bake_sprite_extrude_comp(&se_cloned, None)
                .unwrap_or_default()
        });
        return Some((aid, global, None, false, 1));
    }

    // 5. ParticleVolumeComp: baked in local space centered at origin -> ZERO re-bake on Transform move!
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
        return Some((aid, Mat4::from_translation(world_pos), None, false, 1));
    }

    // 6. ClothSheetComp: baked in local XY plane centered at origin -> ZERO re-bake on Transform move!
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
        return Some((aid, global, None, false, 1));
    }

    None
}

/// Apply a `PixelMaterialComp` onto a transformed splat from an external `.ply`/`.splat` asset.
/// Shared by both `bake_world_with_assets` (Edit/static) and `engine-physics-mpm` (Play/MPM)
/// so visual styling stays 100% identical across Edit and Play modes.
pub fn apply_pixel_material_to_external_splat(ws: &mut SplatGpu, m: &PixelMaterialComp) {
    let (orig_rgb, orig_ramp) = unpack_rgb_ramp(ws.cov0_color[3]);
    let (_, _, seed) = unpack_kind_footprint(ws.cov1_kind[3]);
    let rgb = if m.tint_override { m.color } else { orig_rgb };
    let ramp = if m.tint_override || m.ramp_id > 0 {
        m.ramp_id
    } else {
        orig_ramp
    };
    ws.cov0_color[3] = pack_rgb_ramp(rgb, ramp);
    ws.cov1_kind[3] = pack_kind_footprint(m.outline_group_id, m.footprint, seed);
    ws.pos_density[3] = (ws.pos_density[3] * m.opacity).clamp(0.0, 1.0);
}

/// Per-entity local-space GPU skinning binding produced during scene assembly for
/// entities carrying `SkeletonComp { skinned: true }`.
#[derive(Clone, Debug)]
pub struct SkinnedSplatBinding {
    pub entity_id: EntityId,
    pub splat_offset: u32,
    pub splat_count: u32,
    pub bone_count: u32,
    pub weights: Vec<([u16; 4], [f32; 4])>,
}

/// Per-entity interactive `TerrainTrails` binding produced during scene/MPM assembly for
/// entities carrying `TerrainComp`.
#[derive(Clone, Debug)]
pub struct TerrainTrailBinding {
    pub entity_id: EntityId,
    pub splat_offset: u32,
    pub splat_count: u32,
    /// Per-splat reaction tag (`0=None, 1=Footprint, 2=PressGrass, 3=WaterRipple`).
    pub reactions: Vec<u8>,
    pub model: Mat4,
    pub is_world_space: bool,
    pub ripple_speed: f32,
    pub print_depth: f32,
    pub press_displacement: f32,
}

/// Chunk-level cached resolution output for a `TerrainComp` entity.
#[derive(Clone, Debug)]
pub struct ResolvedTerrainChunks {
    pub chunk_asset_ids: Vec<AssetId>,
    pub model: Mat4,
    pub local_bounds: (Vec3, Vec3),
    pub ripple_speed: f32,
    pub print_depth: f32,
    pub press_displacement: f32,
    pub trails_enabled: bool,
}

/// Resolve a `TerrainComp` entity into its per-chunk `AssetId`s inside `AssetServer`,
/// baking ONLY chunks whose content hash missed the cache (incremental O(dirty chunks) baking!).
pub fn resolve_entity_terrain_chunks(
    world: &GameWorld,
    id: EntityId,
    assets: &mut AssetServer,
    include_inactive: bool,
) -> Option<ResolvedTerrainChunks> {
    if !include_inactive && !world.is_effective_active(id) {
        return None;
    }
    let e = world.hecs_entity(id)?;
    let tc = world.ecs.get::<&TerrainComp>(e).ok()?;
    let global = world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY);
    let name = world
        .ecs
        .get::<&Name>(e)
        .map(|n| n.0.clone())
        .unwrap_or_else(|_| format!("Terrain_{}", id.0));

    let grid = tc.materialize_grid();
    let style_salt = tc.bake_style_salt();
    let (chunks_x, chunks_z) = grid.chunk_counts();
    let mut chunk_asset_ids = Vec::with_capacity((chunks_x * chunks_z) as usize);

    for cz in 0..chunks_z {
        for cx in 0..chunks_x {
            let hash = grid.chunk_content_hash(cx, cz, style_salt);
            let aid = assets.get_or_bake_procedural_with_meta(
                hash,
                format!("{name}_chunk_{cx}_{cz}"),
                || {
                    let baked = tc.bake_chunk(&grid, cx, cz);
                    (baked.splats, baked.trail_reactions)
                },
            );
            chunk_asset_ids.push(aid);
        }
    }

    Some(ResolvedTerrainChunks {
        chunk_asset_ids,
        model: global,
        local_bounds: grid.local_bounds(),
        ripple_speed: tc.trails_config.ripple_speed,
        print_depth: tc.trails_config.print_depth,
        press_displacement: tc.trails_config.press_displacement,
        trails_enabled: tc.trails_config.enabled,
    })
}

/// Default GPU `ChemistrySurface` reactivity bitmask: burn/char (`bit 0`), frost (`bit 1`), charge (`bit 2`).
pub const CHEM_REACTIVITY_ALL: u32 = 0b111;

/// Per-entity GPU `ChemistrySurface` binding produced during scene/MPM assembly for
/// `TerrainComp` and `DestructibleVoxelComp` entities so `chemistry_surface.wgsl` overlays
/// live burn/char/frost/charge tints with 0 extra Storage Buffers on `project_splats.wgsl`.
#[derive(Clone, Debug)]
pub struct ChemistrySurfaceBinding {
    pub entity_id: EntityId,
    pub splat_offset: u32,
    pub splat_count: u32,
    pub model: Mat4,
    pub is_world_space: bool,
    /// Bitmask: bit 0 = burn/char, bit 1 = frost, bit 2 = charge
    pub reactivity: u32,
}

/// Brick-level cached resolution output for a `DestructibleVoxelComp` entity.
#[derive(Clone, Debug)]
pub struct ResolvedDestructBricks {
    pub brick_asset_ids: Vec<AssetId>,
    pub model: Mat4,
    pub local_bounds: (Vec3, Vec3),
}

/// Resolve a `DestructibleVoxelComp` entity into its per-`8x8x8`-brick `AssetId`s inside `AssetServer`,
/// baking ONLY bricks whose halo content hash missed the cache (incremental O(dirty bricks) baking!).
pub fn resolve_entity_destruct_bricks(
    world: &GameWorld,
    id: EntityId,
    assets: &mut AssetServer,
    include_inactive: bool,
) -> Option<ResolvedDestructBricks> {
    if !include_inactive && !world.is_effective_active(id) {
        return None;
    }
    let e = world.hecs_entity(id)?;
    let dv = world.ecs.get::<&DestructibleVoxelComp>(e).ok()?;
    let global = world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY);
    let name = world
        .ecs
        .get::<&Name>(e)
        .map(|n| n.0.clone())
        .unwrap_or_else(|_| format!("Voxel_{}", id.0));

    let vol = dv.volume_cow();
    let [bx_n, by_n, bz_n] = vol.brick_counts();
    let mut brick_asset_ids = Vec::with_capacity((bx_n * by_n * bz_n) as usize);
    let scale_bits = dv.splat_scale.to_bits() as u64;
    let outline_bits = dv.outline_group_id as u64;

    for bz in 0..bz_n {
        for by in 0..by_n {
            for bx in 0..bx_n {
                let bc = engine_destruct::BrickCoord::new(bx, by, bz);
                let mut h = vol.brick_content_hash(bc);
                h ^= scale_bits.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                h ^= outline_bits.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let aid = assets.get_or_bake_procedural(
                    h.max(1),
                    format!("{name}_brick_{bx}_{by}_{bz}"),
                    || {
                        engine_destruct::bake_voxel_brick_splats(
                            &vol,
                            bc,
                            dv.splat_scale,
                            dv.outline_group_id,
                        )
                    },
                );
                brick_asset_ids.push(aid);
            }
        }
    }

    Some(ResolvedDestructBricks {
        brick_asset_ids,
        model: global,
        local_bounds: vol.local_bounds(),
    })
}

/// Receipt returned after spawning a compiled `engine_pcg::CompiledWorldPlan` into a `GameWorld`.
#[derive(Clone, Debug)]
pub struct CompiledSpawnReceipt {
    pub terrain_id: EntityId,
    pub chemistry_id: Option<EntityId>,
    pub prop_ids: Vec<EntityId>,
}

/// Instantiate a deterministic `CompiledWorldPlan` (`engine-pcg`) into `world`,
/// spawning its Whittaker `TerrainComp`, seeded `EnvironmentFieldComp`, and all
/// grammar-placed destructible structures (Watchtower, WoodenBridge flush with riverbanks,
/// StoneWall, OilBarrels, CampfireBrazier, boulders/pillars).
pub fn spawn_compiled_world_plan(
    world: &mut GameWorld,
    plan: &engine_pcg::CompiledWorldPlan,
    seed_chemistry: bool,
) -> CompiledSpawnReceipt {
    let terrain_id = world.spawn_blueprint(EntityBlueprint {
        name: "PcgTerrain".into(),
        tags: vec!["terrain".into(), "ground".into(), "pcg".into()],
        terrain: Some(plan.terrain.clone()),
        ..Default::default()
    });

    let chemistry_id = if seed_chemistry {
        let mut cfg = engine_chemistry::EnvironmentFieldConfig {
            grid_x: plan.chem_grid_x,
            grid_z: plan.chem_grid_z,
            cell_size: plan.chem_cell_size,
            auto_center: true,
            ..Default::default()
        };
        cfg = cfg.sanitized();
        let mut ef = EnvironmentFieldComp::new(cfg.clone());
        let baseline = engine_chemistry::ChemCell::ambient(cfg.ambient_temp_c);
        for (idx, seed) in plan.chem_seeds.iter().enumerate() {
            let cell = engine_chemistry::ChemCell {
                temperature: seed.temperature,
                moisture: seed.moisture,
                fuel: seed.fuel,
                oil: seed.oil,
                ..baseline
            }
            .sanitized();
            if !cell.approx_eq(&baseline, 0.25, 1e-3) {
                ef.sparse_overrides.insert(idx as u32, cell);
            }
        }
        Some(world.spawn_blueprint(EntityBlueprint {
            name: "EnvironmentChemistry".into(),
            tags: vec!["chemistry".into(), "environment".into(), "pcg".into()],
            environment_field: Some(ef),
            ..Default::default()
        }))
    } else {
        None
    };

    let mut prop_ids = Vec::with_capacity(plan.props.len());
    for (idx, prop) in plan.props.iter().enumerate() {
        let outline_id = 300u16.saturating_add(idx as u16);
        let bp = match prop.kind {
            engine_pcg::PcgLandmarkKind::DestructibleWatchtower => {
                let mut dv = DestructibleVoxelComp::new(
                    engine_destruct::VoxelRecipe::Watchtower {
                        width: 10,
                        height: 16,
                        depth: 10,
                    },
                    0.18,
                );
                dv.outline_group_id = outline_id;
                EntityBlueprint {
                    name: prop.name.clone(),
                    tags: vec!["destructible".into(), "watchtower".into(), "pcg".into()],
                    transform: Transform {
                        pos: prop.pos,
                        rot_deg: [0.0, prop.yaw_deg, 0.0],
                        scale: [prop.scale; 3],
                    },
                    destructible_voxel: Some(dv),
                    ..Default::default()
                }
            }
            engine_pcg::PcgLandmarkKind::DestructibleWoodenBridge => {
                let pillar_height = 5u32;
                let voxel_size = 0.18f32;
                let mut dv = DestructibleVoxelComp::new(
                    engine_destruct::VoxelRecipe::WoodenBridge {
                        length: 16,
                        width: 8,
                        thickness: 2,
                        pillar_height,
                    },
                    voxel_size,
                );
                dv.outline_group_id = outline_id;
                // Offset Y by `-pillar_height * voxel_size` so the wood deck sits flush with riverbanks!
                let mut pos = prop.pos;
                pos[1] -= (pillar_height as f32) * voxel_size * prop.scale;
                EntityBlueprint {
                    name: prop.name.clone(),
                    tags: vec!["destructible".into(), "bridge".into(), "wood".into(), "pcg".into()],
                    transform: Transform {
                        pos,
                        rot_deg: [0.0, prop.yaw_deg, 0.0],
                        scale: [prop.scale; 3],
                    },
                    destructible_voxel: Some(dv),
                    ..Default::default()
                }
            }
            engine_pcg::PcgLandmarkKind::DestructibleStoneWall => {
                let mut dv = DestructibleVoxelComp::new(
                    engine_destruct::VoxelRecipe::StoneWall {
                        width: 12,
                        height: 8,
                        depth: 3,
                        arch_opening: true,
                    },
                    0.18,
                );
                dv.outline_group_id = outline_id;
                EntityBlueprint {
                    name: prop.name.clone(),
                    tags: vec!["destructible".into(), "wall".into(), "pcg".into()],
                    transform: Transform {
                        pos: prop.pos,
                        rot_deg: [0.0, prop.yaw_deg, 0.0],
                        scale: [prop.scale; 3],
                    },
                    destructible_voxel: Some(dv),
                    ..Default::default()
                }
            }
            engine_pcg::PcgLandmarkKind::DestructibleArchGate => {
                let mut dv = DestructibleVoxelComp::new(
                    engine_destruct::VoxelRecipe::StoneWall {
                        width: 10,
                        height: 10,
                        depth: 4,
                        arch_opening: true,
                    },
                    0.18,
                );
                dv.outline_group_id = outline_id;
                EntityBlueprint {
                    name: prop.name.clone(),
                    tags: vec!["destructible".into(), "arch".into(), "pcg".into()],
                    transform: Transform {
                        pos: prop.pos,
                        rot_deg: [0.0, prop.yaw_deg, 0.0],
                        scale: [prop.scale; 3],
                    },
                    destructible_voxel: Some(dv),
                    ..Default::default()
                }
            }
            engine_pcg::PcgLandmarkKind::ExplosiveOilBarrel => {
                let mut dv = DestructibleVoxelComp::new(
                    engine_destruct::VoxelRecipe::OilBarrel {
                        radius_vox: 2,
                        height: 5,
                    },
                    0.16,
                );
                dv.outline_group_id = outline_id;
                EntityBlueprint {
                    name: prop.name.clone(),
                    tags: vec!["destructible".into(), "explosive".into(), "oil".into(), "pcg".into()],
                    transform: Transform {
                        pos: prop.pos,
                        rot_deg: [0.0, prop.yaw_deg, 0.0],
                        scale: [prop.scale; 3],
                    },
                    destructible_voxel: Some(dv),
                    ..Default::default()
                }
            }
            engine_pcg::PcgLandmarkKind::CampfireBrazier => EntityBlueprint {
                name: prop.name.clone(),
                tags: vec!["campfire".into(), "fire".into(), "pcg".into()],
                transform: Transform {
                    pos: [prop.pos[0], prop.pos[1] + 0.28, prop.pos[2]],
                    rot_deg: [0.0, prop.yaw_deg, 0.0],
                    scale: [prop.scale; 3],
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::Cylinder {
                        radius: 0.34,
                        half_height: 0.26,
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.09),
                    splat_scale: 0.92,
                    anisotropy: 0.22,
                    jitter: 0.14,
                }),
                material: Some(PixelMaterialComp {
                    color: [248, 128, 36],
                    color_alt: Some([255, 224, 96]),
                    color_noise: 0.18,
                    ramp_id: 6,
                    footprint: FootprintShape::HardDisc,
                    opacity: 0.99,
                    outline_group_id: outline_id,
                    emissive_intensity: 2.2,
                    emissive_color: [1.0, 0.52, 0.12],
                    ..Default::default()
                }),
                ..Default::default()
            },
            engine_pcg::PcgLandmarkKind::BoulderCluster => EntityBlueprint {
                name: prop.name.clone(),
                tags: vec!["boulder".into(), "pcg".into()],
                transform: Transform {
                    pos: [prop.pos[0], prop.pos[1] + 0.30, prop.pos[2]],
                    rot_deg: [0.0, prop.yaw_deg, 0.0],
                    scale: [prop.scale; 3],
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::Ellipsoid {
                        radii: [0.46, 0.34, 0.40],
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.11),
                    splat_scale: 0.94,
                    anisotropy: 0.25,
                    jitter: 0.18,
                }),
                material: Some(PixelMaterialComp {
                    color: [132, 138, 148],
                    color_alt: Some([98, 104, 114]),
                    color_noise: 0.16,
                    ramp_id: 2,
                    footprint: FootprintShape::Square,
                    opacity: 0.99,
                    outline_group_id: outline_id,
                    ..Default::default()
                }),
                ..Default::default()
            },
            engine_pcg::PcgLandmarkKind::AncientPillar => {
                let mut dv = DestructibleVoxelComp::new(
                    engine_destruct::VoxelRecipe::CrateStack {
                        width: 4,
                        height: 8,
                        depth: 4,
                    },
                    0.18,
                );
                dv.outline_group_id = outline_id;
                EntityBlueprint {
                    name: prop.name.clone(),
                    tags: vec!["destructible".into(), "pillar".into(), "pcg".into()],
                    transform: Transform {
                        pos: prop.pos,
                        rot_deg: [0.0, prop.yaw_deg, 0.0],
                        scale: [prop.scale; 3],
                    },
                    destructible_voxel: Some(dv),
                    ..Default::default()
                }
            }
        };
        prop_ids.push(world.spawn_blueprint(bp));
    }

    CompiledSpawnReceipt {
        terrain_id,
        chemistry_id,
        prop_ids,
    }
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
    pub skinned_bindings: Vec<SkinnedSplatBinding>,
    pub terrain_trail_bindings: Vec<TerrainTrailBinding>,
    pub chemistry_surface_bindings: Vec<ChemistrySurfaceBinding>,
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
    let is_terrain = world.ecs.get::<&TerrainComp>(e).is_ok();
    let is_destruct = world.ecs.get::<&DestructibleVoxelComp>(e).is_ok();
    let is_sprite = world.ecs.get::<&SpriteExtrudeComp>(e).is_ok();
    let own_active_paint = world
        .ecs
        .get::<&SplatPaintLayerComp>(e)
        .ok()
        .map(|l| l.has_active_paint())
        .unwrap_or(false);
    let csg_parent_active_paint = world.has_csg_group_parent(id)
        && world
            .parent_of(id)
            .and_then(|pid| world.hecs_entity(pid))
            .and_then(|pe| world.ecs.get::<&SplatPaintLayerComp>(pe).ok().map(|l| l.has_active_paint()))
            .unwrap_or(false);
    let has_active_paint = own_active_paint || csg_parent_active_paint;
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
        if is_terrain
            || is_destruct
            || is_sprite
            || has_active_paint
            || (is_external && world.ecs.get::<&PixelMaterialComp>(e).is_err())
        {
            // Preserve per-splat baked/painted footprints, ramps, outlines, opacity, and RGB.
            gpu.packed_ext[2] &= 0xFFFF;
        }
        if is_sprite || has_active_paint {
            // Clear MAT_FLAG_TINT_OVERRIDE so per-pixel sprite colors & painted RGB shine through!
            gpu.packed_ext[0] &= !(1u32 << 31);
        }
        gpu
    })
}

/// Emit `MaterialGpu` entries for an entity into `materials`, returning `(base_material_id, per_splat_mat)`.
/// Handles standalone entities, multi-material `CsgGroupComp`, and `SplatPaintLayerComp` PBR palettes
/// cleanly via `INSTANCE_FLAG_PER_SPLAT_MAT` (zero WGSL shader changes!).
pub fn emit_entity_materials(
    world: &GameWorld,
    id: EntityId,
    materials: &mut Vec<MaterialGpu>,
    mut entity_to_material: Option<&mut HashMap<EntityId, u32>>,
    include_inactive_csg_children: bool,
) -> (u32, bool) {
    let Some(e) = world.hecs_entity(id) else {
        return (0, false);
    };
    let is_csg = world.ecs.get::<&CsgGroupComp>(e).is_ok();
    let paint_layer = world
        .ecs
        .get::<&SplatPaintLayerComp>(e)
        .ok()
        .filter(|l| l.has_active_paint())
        .map(|l| (*l).clone());

    let (base, mut per_splat_mat) = if is_csg {
        let base = materials.len() as u32;
        for &cid in world.entity_ids() {
            let child_active = if include_inactive_csg_children {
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
            if world.ecs.get::<&ProceduralSdfComp>(ce).is_err() {
                continue;
            }
            let slot = materials.len() as u32;
            let mut mat_gpu = build_entity_material_gpu(world, cid).unwrap_or_default();
            if paint_layer.is_some() {
                mat_gpu.packed_ext[2] &= 0xFFFF;
                mat_gpu.packed_ext[0] &= !(1u32 << 31);
            }
            materials.push(mat_gpu);
            if let Some(ref mut map) = entity_to_material {
                map.insert(cid, slot);
            }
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
        if let Some(ref mut map) = entity_to_material {
            map.insert(id, slot);
        }
        (slot, false)
    };

    if let Some(layer) = paint_layer {
        if !layer.palette.is_empty() {
            let (base_outline, palette_mode, pixel_override) = world
                .ecs
                .get::<&PixelMaterialComp>(e)
                .map(|m| (m.outline_group_id, m.palette_mode as u8, m.pixel_override))
                .unwrap_or((1, 0, false));
            for preset in layer.palette.iter().take(engine_splat::paint::MAX_PAINT_PALETTE) {
                materials.push(preset.to_material_gpu(base_outline, palette_mode, pixel_override));
            }
            per_splat_mat = true;
        }
    }

    (base, per_splat_mat)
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
        && world.ecs.get::<&SpriteExtrudeComp>(e).is_err()
    {
        global = Mat4::from_translation(global.transform_point3(Vec3::ZERO));
    }
    let active = world.is_effective_active(id);
    let mut inst = GpuInstance::from_transform(id.0, global, active)
        .with_material_id(material_id, per_splat_mat);
    let is_external = world.ecs.get::<&SplatAssetRefComp>(e).is_ok();
    let own_active_paint = world
        .ecs
        .get::<&SplatPaintLayerComp>(e)
        .ok()
        .map(|l| l.has_active_paint())
        .unwrap_or(false);
    let csg_parent_active_paint = world.has_csg_group_parent(id)
        && world
            .parent_of(id)
            .and_then(|pid| world.hecs_entity(pid))
            .and_then(|pe| world.ecs.get::<&SplatPaintLayerComp>(pe).ok().map(|l| l.has_active_paint()))
            .unwrap_or(false);
    let has_active_paint = own_active_paint || csg_parent_active_paint;
    if is_external && !has_active_paint {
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
    let mut skinned_bindings = Vec::new();
    let mut terrain_trail_bindings = Vec::new();
    let mut chemistry_surface_bindings = Vec::new();

    for &id in world.entity_ids() {
        // 0. Chunked TerrainComp entity (incremental per-chunk AssetServer cache!)
        if let Some(resolved_t) = resolve_entity_terrain_chunks(world, id, assets, true) {
            let (mat_base, per_splat_mat) = emit_entity_materials(
                world,
                id,
                &mut materials,
                Some(&mut entity_to_material),
                true,
            );
            if let Some(inst) = build_entity_gpu_instance_with_mat(world, id, mat_base, per_splat_mat) {
                let splat_offset = local_splats.len() as u32;
                let mut reactions = Vec::new();
                for aid in &resolved_t.chunk_asset_ids {
                    if let Some(asset) = assets.get(*aid) {
                        local_splats.extend_from_slice(&asset.splats);
                        if asset.extra_meta.len() == asset.splats.len() {
                            reactions.extend_from_slice(&asset.extra_meta);
                        } else {
                            reactions.resize(reactions.len() + asset.splats.len(), 0);
                        }
                    }
                }
                let splat_count = (local_splats.len() as u32).saturating_sub(splat_offset);
                if splat_count > 0 {
                    apply_entity_paint_layer_in_place(
                        world,
                        id,
                        &mut local_splats[splat_offset as usize..],
                        0,
                    );
                    let inst_idx = instances.len() as u32;
                    instances.push(inst);
                    instance_local_bounds.push(resolved_t.local_bounds);
                    entity_to_instance.insert(id, inst_idx);
                    splat_instance_ids.resize(local_splats.len(), inst_idx);
                    if resolved_t.trails_enabled {
                        terrain_trail_bindings.push(TerrainTrailBinding {
                            entity_id: id,
                            splat_offset,
                            splat_count,
                            reactions,
                            model: resolved_t.model,
                            is_world_space: false,
                            ripple_speed: resolved_t.ripple_speed,
                            print_depth: resolved_t.print_depth,
                            press_displacement: resolved_t.press_displacement,
                        });
                    }
                    chemistry_surface_bindings.push(ChemistrySurfaceBinding {
                        entity_id: id,
                        splat_offset,
                        splat_count,
                        model: resolved_t.model,
                        is_world_space: false,
                        reactivity: 0b111,
                    });
                }
            }
            continue;
        }

        // 0b. Incremental 8x8x8 brick-cached DestructibleVoxelComp entity
        if let Some(resolved_v) = resolve_entity_destruct_bricks(world, id, assets, true) {
            let (mat_base, per_splat_mat) = emit_entity_materials(
                world,
                id,
                &mut materials,
                Some(&mut entity_to_material),
                true,
            );
            if let Some(inst) = build_entity_gpu_instance_with_mat(world, id, mat_base, per_splat_mat) {
                let splat_offset = local_splats.len() as u32;
                for aid in &resolved_v.brick_asset_ids {
                    if let Some(asset) = assets.get(*aid) {
                        local_splats.extend_from_slice(&asset.splats);
                    }
                }
                let splat_count = (local_splats.len() as u32).saturating_sub(splat_offset);
                if splat_count > 0 {
                    apply_entity_paint_layer_in_place(
                        world,
                        id,
                        &mut local_splats[splat_offset as usize..],
                        0,
                    );
                    let inst_idx = instances.len() as u32;
                    instances.push(inst);
                    instance_local_bounds.push(resolved_v.local_bounds);
                    entity_to_instance.insert(id, inst_idx);
                    splat_instance_ids.resize(local_splats.len(), inst_idx);
                    chemistry_surface_bindings.push(ChemistrySurfaceBinding {
                        entity_id: id,
                        splat_offset,
                        splat_count,
                        model: resolved_v.model,
                        is_world_space: false,
                        reactivity: 0b111,
                    });
                }
            }
            continue;
        }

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

        let (mat_base, per_splat_mat) = emit_entity_materials(
            world,
            id,
            &mut materials,
            Some(&mut entity_to_material),
            true,
        );

        let Some(inst) = build_entity_gpu_instance_with_mat(world, id, mat_base, per_splat_mat) else {
            continue;
        };
        let inst_idx = instances.len() as u32;
        instances.push(inst);
        instance_local_bounds.push((asset.bounds_min, asset.bounds_max));
        entity_to_instance.insert(id, inst_idx);

        let splat_offset = local_splats.len() as u32;
        local_splats.extend_from_slice(&asset.splats);
        splat_instance_ids.resize(local_splats.len(), inst_idx);

        // Bake 4-bone Linear Blend Skinning weights for continuous GPU-skinned sculptures
        if let Some(e) = world.hecs_entity(id) {
            if let Ok(sk) = world.ecs.get::<&engine_ecs::components::SkeletonComp>(e) {
                if sk.skinned && !sk.rig.bones.is_empty() {
                    let local_pts: Vec<Vec3> =
                        asset.splats.iter().map(|s| s.position()).collect();
                    let weights = sk.rig.compute_skin_weights_batch(&local_pts);
                    skinned_bindings.push(SkinnedSplatBinding {
                        entity_id: id,
                        splat_offset,
                        splat_count: asset.splats.len() as u32,
                        bone_count: sk.rig.bones.len() as u32,
                        weights,
                    });
                }
            }
        }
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
        skinned_bindings,
        terrain_trail_bindings,
        chemistry_surface_bindings,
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
        if let Some(resolved_t) = resolve_entity_terrain_chunks(world, id, assets, false) {
            let is_identity = resolved_t.model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            let mut local_chunk_splats = Vec::new();
            for aid in &resolved_t.chunk_asset_ids {
                if let Some(asset) = assets.get(*aid) {
                    local_chunk_splats.extend_from_slice(&asset.splats);
                }
            }
            apply_entity_paint_layer_in_place(world, id, &mut local_chunk_splats, 0);
            for s in local_chunk_splats {
                splats.push(if is_identity { s } else { s.transformed(resolved_t.model) });
            }
            continue;
        }
        if let Some(resolved_v) = resolve_entity_destruct_bricks(world, id, assets, false) {
            let is_identity = resolved_v.model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            let mut local_brick_splats = Vec::new();
            for aid in &resolved_v.brick_asset_ids {
                if let Some(asset) = assets.get(*aid) {
                    local_brick_splats.extend_from_slice(&asset.splats);
                }
            }
            apply_entity_paint_layer_in_place(world, id, &mut local_brick_splats, 0);
            for s in local_brick_splats {
                splats.push(if is_identity { s } else { s.transformed(resolved_v.model) });
            }
            continue;
        }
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

/// Collect active splats from `world` (either the entire scene in world space, or a single
/// entity & its descendant subtree in entity-local space) into a clean `WorldBuffer` for export
/// to `.glb`, `.gltf`, `.obj`, `.vox`, `.spz`, `.compressed.ply`, `.ply`, `.splat`, or `.bin`.
pub fn collect_world_export_splats(
    world: &GameWorld,
    assets: &mut AssetServer,
    entity_filter: Option<EntityId>,
    res_override: Option<f32>,
) -> WorldBuffer {
    if let Some(target_id) = entity_filter {
        if world.hecs_entity(target_id).is_none() {
            let mut empty = WorldBuffer::from_splats(format!("Entity_{}", target_id.0), Vec::new());
            empty.background = world.meta.background;
            empty.default_palette = world.meta.default_palette.clone();
            return empty;
        }
    }
    let default_res = res_override.unwrap_or(world.meta.default_res).clamp(0.035, 0.45);
    let root_inv = if let Some(target_id) = entity_filter {
        let te = world.hecs_entity(target_id);
        let is_particle_vol = te
            .map(|e| world.ecs.get::<&ParticleVolumeComp>(e).is_ok())
            .unwrap_or(false);
        let g = te
            .and_then(|e| world.ecs.get::<&GlobalTransform>(e).ok().map(|gt| gt.0))
            .unwrap_or(Mat4::IDENTITY);
        if is_particle_vol {
            Mat4::from_translation(-g.w_axis.truncate())
        } else if g.determinant().abs() > 1e-6 {
            g.inverse()
        } else {
            Mat4::IDENTITY
        }
    } else {
        Mat4::IDENTITY
    };

    let mut splats: Vec<SplatGpu> = Vec::new();

    for &id in world.entity_ids() {
        if let Some(target_id) = entity_filter {
            if id != target_id && !world.is_same_or_descendant(id, target_id) {
                continue;
            }
        }
        if let Some(resolved_t) = resolve_entity_terrain_chunks(world, id, assets, false) {
            let model = root_inv * resolved_t.model;
            let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            let mut local_chunk_splats = Vec::new();
            for aid in &resolved_t.chunk_asset_ids {
                if let Some(asset) = assets.get(*aid) {
                    local_chunk_splats.extend_from_slice(&asset.splats);
                }
            }
            apply_entity_paint_layer_in_place(world, id, &mut local_chunk_splats, 0);
            for s in local_chunk_splats {
                splats.push(if is_identity { s } else { s.transformed(model) });
            }
            continue;
        }
        if let Some(resolved_v) = resolve_entity_destruct_bricks(world, id, assets, false) {
            let model = root_inv * resolved_v.model;
            let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            let mut local_brick_splats = Vec::new();
            for aid in &resolved_v.brick_asset_ids {
                if let Some(asset) = assets.get(*aid) {
                    local_brick_splats.extend_from_slice(&asset.splats);
                }
            }
            apply_entity_paint_layer_in_place(world, id, &mut local_brick_splats, 0);
            for s in local_brick_splats {
                splats.push(if is_identity { s } else { s.transformed(model) });
            }
            continue;
        }
        let Some((aid, model_world, ext_mat, is_external)) =
            resolve_entity_local_asset(world, id, assets, default_res)
        else {
            continue;
        };
        let Some(asset) = assets.get(aid) else {
            continue;
        };
        let model = root_inv * model_world;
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

    let label = if let Some(target_id) = entity_filter {
        world
            .hecs_entity(target_id)
            .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
            .unwrap_or_else(|| format!("Entity_{}", target_id.0))
    } else {
        world.meta.name.clone()
    };
    let (bmin, bmax) = compute_bounds(&splats);
    let mut wb = WorldBuffer::from_splats(label, splats);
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

/// Canonical list of built-in scene preset names accepted by `builtin_world_by_name`.
pub const BUILTIN_PRESETS: &[&str] = &[
    "audio_showcase",
    "gameplay_arena",
    "authoring_showcase",
    "living_world",
    "terrain_valley",
    "anim_showcase",
    "gas_arena",
    "mpm_playground",
    "floating_island",
    "retro_monolith",
    "footprint_showcase",
];

pub fn builtin_world_by_name(name: &str) -> Option<GameWorld> {
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "audio_showcase" | "audio-showcase" | "audio" | "wwise_showcase" => {
            return Some(crate::audio_preset::preset_audio_showcase())
        }
        "gameplay_arena" | "gameplay-arena" | "gameplay" | "kcc_arena" => {
            return Some(crate::gameplay_preset::preset_gameplay_arena())
        }
        "authoring_showcase" | "authoring-showcase" | "authoring" | "ink_showcase" => {
            return Some(preset_authoring_showcase())
        }
        "living_world" | "living-world" | "living" => {
            return Some(crate::living_world_preset::living_world_preset_world())
        }
        "mpm_playground" | "mpm-playground" | "mpm" => return Some(preset_mpm_playground()),
        "gas_arena" | "gas-arena" | "gas" => return Some(preset_gas_arena()),
        "anim_showcase" | "anim-showcase" | "anim" | "animation" => {
            return Some(preset_anim_showcase())
        }
        "terrain_valley" | "terrain-valley" | "valley" | "terrain" => {
            return Some(preset_terrain_valley())
        }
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

/// Ink Studio-inspired Authoring Showcase:
/// - Advanced SDF primitives (`HexPrism`, `LatheProfile`, `SplineTube`, `RoundedCone`, `ExtrudePolygon`)
///   + composable domain modifiers (`Twist`, `Taper`, `RadialArray`, `Mirror`, `DisplaceNoise`, `Round`)
/// - Non-destructive per-splat PBR painting (`SplatPaintLayerComp`: Brushed Gold strokes,
///   Emissive Cyan Rune & Star projection decals, Velvet Moss top surface coat)
/// - 2D Pixel Art Sprite Extrusion (`BuiltInSprite::{Sword, Shield, Potion}` across `Inflated`,
///   `Beveled`, and `Flat` profiles)
pub fn preset_authoring_showcase() -> GameWorld {
    let mut world = GameWorld::new(SceneMeta {
        name: "Ink Authoring Showcase (SDF + Splat Paint + 2D Sprite Extrude)".to_string(),
        default_res: 0.085,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.07, 0.09, 0.16],
    });

    // 1. Hexagonal Studio Pedestal Base
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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

    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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

    world.spawn_blueprint(EntityBlueprint {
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

    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    use engine_ecs::components::AbilitySystemComp;
    use engine_gas::{
        AbilityDef, DurationPolicy, GameplayEffectDef, GameplayEffectModifier, GameplayTag,
        ModifierMagnitude, ModifierOp,
    };
    use std::collections::BTreeMap;

    let mut world = GameWorld::new(SceneMeta {
        name: "Ink Studio Animation Showcase".to_string(),
        default_res: 0.10,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.08, 0.10, 0.18],
    });

    // 1. Stone Arena Floor (top at y = -0.02)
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

    let knight_id = world.spawn_blueprint(EntityBlueprint {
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
        world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    let hammer_id = world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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

    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    use engine_ecs::components::AbilitySystemComp;
    use engine_gas::{
        AbilityDef, DurationPolicy, GameplayEffectDef, GameplayEffectModifier, GameplayTag,
        ModifierMagnitude, ModifierOp,
    };
    use engine_terrain::{
        TerrainComp, TerrainGenConfig, TerrainSpline, TerrainSplineKind, TerrainTrailConfig,
    };

    let mut world = GameWorld::new(SceneMeta {
        name: "CodeClaw — Terrain Valley Showcase".to_string(),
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

    world.spawn_blueprint(EntityBlueprint {
        name: "ValleyTerrain".into(),
        tags: vec!["terrain".into(), "ground".into(), "valley".into()],
        terrain: Some(valley_tc.clone()),
        ..Default::default()
    });

    // 2. Hybrid 3D SDF Landmark: mossy stone archway framing the village road crossing!
    let arch_x = 2.45;
    let arch_z = -0.35;
    let arch_y = h_at(arch_x, arch_z);
    let arch_id = world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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

    let knight_id = world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
    world.spawn_blueprint(EntityBlueprint {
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
        }),
        ..Default::default()
    });

    world.rebuild_children_and_transforms();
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
                ..Default::default()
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

    #[test]
    fn anim_showcase_preset_builds_dual_mode_rig_and_ron_roundtrips() {
        let world = builtin_world_by_name("anim_showcase").expect("anim_showcase preset");
        let doc = SceneDoc::from_world(&world);
        let ron_text = ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default())
            .expect("serialize anim_showcase RON");
        let restored_doc: SceneDoc = ron::from_str(&ron_text).unwrap_or_else(|err| {
            let line = err.position.line.saturating_sub(1);
            let snippet: Vec<String> = ron_text
                .lines()
                .enumerate()
                .skip(line.saturating_sub(4))
                .take(10)
                .map(|(i, l)| format!("{}: {l}", i + 1))
                .collect();
            panic!(
                "deserialize anim_showcase RON: {err:?}\n---\n{}",
                snippet.join("\n")
            );
        });
        let restored_world = restored_doc.to_world();

        let mut assets = AssetServer::new();
        let assembled = assemble_scene_instances(&restored_world, &mut assets, Some(0.14));
        assert!(
            !assembled.local_splats.is_empty(),
            "anim_showcase must bake splats"
        );
        assert_eq!(
            assembled.skinned_bindings.len(),
            1,
            "anim_showcase must bake exactly 1 GPU-skinned entity (SkinnedSlime)"
        );
        assert!(
            !assembled.skinned_bindings[0].weights.is_empty(),
            "SkinnedSlime must produce non-empty per-splat LBS weights"
        );
        // Verify KnightPuppet has SkeletonComp + AnimPlayerComp + AbilitySystemComp + StateMachine
        let knight_id = restored_world
            .entity_ids()
            .iter()
            .copied()
            .find(|&id| {
                restored_world
                    .entity_summary(id)
                    .map(|s| s.name == "KnightPuppet")
                    .unwrap_or(false)
            })
            .expect("KnightPuppet entity");
        let bp = restored_world.export_blueprint(knight_id).unwrap();
        let sk = bp.skeleton.expect("KnightPuppet SkeletonComp");
        let ap = bp.anim_player.expect("KnightPuppet AnimPlayerComp");
        assert!(!sk.skinned, "KnightPuppet must be articulated (non-skinned)");
        assert_eq!(sk.rig.bones.len(), 10);
        assert_eq!(sk.rig.sockets.len(), 2);
        assert_eq!(ap.clips.len(), 4);
        assert_eq!(ap.quantize_fps, Some(12.0));
        assert!(ap.state_machine.is_some());
        assert!(bp.ability_system.is_some());
    }

    #[test]
    fn terrain_chunk_incremental_cache_rebakes_only_dirty_chunks_and_raycast_hits() {
        use crate::spatial::raycast_world_sdf;
        use engine_terrain::TerrainGenConfig;

        let mut world = GameWorld::new(SceneMeta::default());
        let tid = world.spawn_blueprint(EntityBlueprint {
            name: "ChunkedHill".into(),
            terrain: Some(TerrainComp::new(TerrainGenConfig {
                grid_x: 33,
                grid_z: 33,
                cell_size: 0.20,
                chunk_size: 16, // 2x2 = 4 chunks
                amplitude: 1.0,
                ..Default::default()
            })),
            ..Default::default()
        });

        let mut assets = AssetServer::new();
        let assembled1 = assemble_scene_instances(&world, &mut assets, None);
        assert!(!assembled1.local_splats.is_empty());
        assert_eq!(assembled1.terrain_trail_bindings.len(), 1);
        assert_eq!(
            assets.bake_count(),
            4,
            "Initial 2x2 terrain must bake exactly 4 chunks"
        );

        // Stamp a small crater strictly inside chunk (0, 0) away from chunk seams!
        {
            let e = world.hecs_entity(tid).unwrap();
            let mut tc = world.ecs.get::<&mut TerrainComp>(e).unwrap();
            let res = tc.stamp_crater_local(-2.2, -2.2, 0.45, 0.8);
            assert_eq!(
                res.dirty_chunks,
                vec![(0, 0)],
                "Interior crater must dirty ONLY chunk (0, 0)"
            );
        }

        let assembled2 = assemble_scene_instances(&world, &mut assets, None);
        assert!(!assembled2.local_splats.is_empty());
        assert_eq!(
            assets.bake_count(),
            5,
            "Incremental chunk cache must re-bake ONLY the 1 dirty chunk (4 -> 5, NOT 8)!"
        );

        // Analytic spatial raycast must hit the terrain cleanly
        let hit = raycast_world_sdf(&world, Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y, 20.0);
        assert!(hit.hit);
        assert_eq!(hit.entity_id, Some(tid));
    }

    #[test]
    fn terrain_valley_preset_bakes_chunks_and_ron_roundtrips() {
        let world = builtin_world_by_name("terrain_valley").expect("terrain_valley preset");
        let t_id = world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "ValleyTerrain")
            .expect("ValleyTerrain")
            .id;
        let h_before = world
            .ecs
            .get::<&engine_terrain::TerrainComp>(world.hecs_entity(t_id).unwrap())
            .unwrap()
            .sample_world(Mat4::IDENTITY, -0.8, 1.8)
            .height;

        let doc = SceneDoc::from_world(&world);
        let ron_str = ron::ser::to_string(&doc).expect("RON serialize terrain_valley");
        let parsed: SceneDoc = ron::from_str(&ron_str).expect("RON parse terrain_valley");
        assert_eq!(parsed.entities.len(), doc.entities.len());

        let rt_world = parsed.to_world();
        let rt_t_id = rt_world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "ValleyTerrain")
            .expect("ValleyTerrain")
            .id;
        let rt_tc = rt_world
            .ecs
            .get::<&engine_terrain::TerrainComp>(rt_world.hecs_entity(rt_t_id).unwrap())
            .unwrap();
        let snap = rt_tc.inspect_snapshot();
        assert_eq!(snap.chunk_counts, [4, 4], "64x64 / 16x16 must yield 4x4=16 chunks");
        let h_after = rt_tc.sample_world(Mat4::IDENTITY, -0.8, 1.8).height;
        assert!(
            (h_before - h_after).abs() < 1e-4,
            "RON roundtrip must preserve exact terrain height: before={h_before}, after={h_after}"
        );
        drop(rt_tc);

        let mut assets = AssetServer::new();
        let assembled = assemble_scene_instances(&rt_world, &mut assets, None);
        assert!(
            assembled.local_splats.len() > 2000,
            "terrain_valley should produce rich splats, got {}",
            assembled.local_splats.len()
        );
        assert_eq!(assembled.terrain_trail_bindings.len(), 1);
    }
}
