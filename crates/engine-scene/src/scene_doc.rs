use crate::ink_studio::{import_scene_script, to_baker_solid, to_baker_volume};
use engine_anim::SkeletonComp;
use engine_assets::asset_server::AssetServer;
use engine_chemistry::EnvironmentFieldComp;
use engine_core::camera::OrbitCamera;
use engine_render_config::render_settings::{AnimMode, AssetId, FootprintShape, RenderSettings};
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    CameraComp, ClothSheetComp, CsgGroupComp, DirectionalLightComp, EntityId, GlobalTransform,
    LodGroupComp, Name, ParticleVolumeComp, PointLightComp, PrefabRefComp, ProceduralAnimComp,
    RectLightComp, SkyLightComp, SkyLightMode, SplatAssetRefComp, SpotLightComp, Tags, Transform,
    VideoSourceComp,
};
use engine_ecs::world::{EntityBlueprint, EntitySummary, GameWorld, SceneMeta};
use engine_splat::baker::{
    DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES, MIN_SDF_BAKE_RES, bake_scene_script,
};
use engine_splat::paint::{
    PaintOp, SplatPaintLayerComp, apply_paint_layer_to_splats_with_offset,
};
use engine_splat::scene_script::{SceneScript, SolidNode};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::proc_generators::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, VegetationComp, bake_arch_build,
    bake_cable_and_cloth, bake_geo_form, bake_vegetation,
};
use engine_splat::sprite_extrude::{SpriteExtrudeComp, SpriteExtrudeProfile};
use engine_splat::types::{
    GpuInstance, GstexInstanceMetaGpu, GstexMaterialLayer, INSTANCE_FLAG_HAS_GSTEX,
    INSTANCE_FLAG_HAS_PBR_SIDEBAND, INSTANCE_FLAG_NO_SHADOW, INSTANCE_FLAG_OCT12_NORMALS,
    MaterialGpu, PbrInstanceMetaGpu, ShInstanceMetaGpu, SplatGpu, SplatGstexUvGpu, WorldBuffer,
    compute_bounds, covariance_from_basis, pack_kind_footprint, pack_rgb_ramp, tangent_basis,
    unpack_kind_footprint, unpack_rgb_ramp,
};
use engine_splat::{
    CustomNormalMapComp, MaterialPaletteComp, PixelMaterialComp, ProceduralSdfComp,
};
use engine_terrain::TerrainComp;
use engine_vfs::Vfs;
use engine_water::{WaterBodyComp, WaterKind};
use glam::{EulerRot, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

pub const SCENE_SCHEMA_VERSION: u32 = 1;
/// Internal tag marking transient entities spawned by `PrefabRefComp` expansion so scene saves
/// keep only the lightweight `PrefabRefComp` reference instead of duplicating child entities.
pub const TRANSIENT_PREFAB_CHILD_TAG: &str = "__splax_prefab_child";
/// Internal tag marking transient HLOD proxy entities mounted from an `.hlod.ron` manifest so
/// scene saves never duplicate derived HLOD proxies into authored scenes.
pub const TRANSIENT_HLOD_PROXY_TAG: &str = "__splax_hlod_proxy";

/// Multi-entity `.prefab.ron` container (also accepts single `EntityBlueprint` files).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct PrefabBundle {
    #[serde(default)]
    pub entities: Vec<EntityBlueprint>,
}

fn default_scene_schema_version() -> u32 {
    SCENE_SCHEMA_VERSION
}

fn default_engine_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Rich engine scene document (`.ron` / `.json`, Schema v1) representing a decoupled orthogonal
/// ECS `GameWorld`, with optional Ink-Studio `SceneScript` interop import.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SceneDoc {
    #[serde(default = "default_scene_schema_version")]
    pub schema_version: u32,
    #[serde(default = "default_engine_version")]
    pub engine_version: String,
    pub meta: SceneMeta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_settings: Option<RenderSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editor_camera: Option<OrbitCamera>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volumetric_fog: Option<engine_render_config::render_settings::VolumetricFogSettings>,
    /// Optional scene-level HLOD manifest URI (`res://hlod/<scene>/manifest.hlod.ron`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hlod_manifest_uri: Option<String>,
    pub entities: Vec<EntityBlueprint>,
}

impl SceneDoc {
    fn export_non_transient_blueprints(world: &GameWorld) -> Vec<EntityBlueprint> {
        world
            .export_all_blueprints()
            .into_iter()
            .filter(|bp| {
                !bp.tags
                    .iter()
                    .any(|t| t == TRANSIENT_PREFAB_CHILD_TAG || t == TRANSIENT_HLOD_PROXY_TAG)
            })
            .collect()
    }

    pub fn from_world(world: &GameWorld) -> Self {
        Self {
            schema_version: SCENE_SCHEMA_VERSION,
            engine_version: default_engine_version(),
            meta: world.meta.clone(),
            render_settings: None,
            editor_camera: None,
            volumetric_fog: world.volumetric_fog.clone(),
            hlod_manifest_uri: world.hlod_manifest_uri.clone(),
            entities: Self::export_non_transient_blueprints(world),
        }
    }

    pub fn from_world_with_settings(
        world: &GameWorld,
        render_settings: Option<RenderSettings>,
        editor_camera: Option<OrbitCamera>,
    ) -> Self {
        Self {
            schema_version: SCENE_SCHEMA_VERSION,
            engine_version: default_engine_version(),
            meta: world.meta.clone(),
            render_settings,
            editor_camera,
            volumetric_fog: world.volumetric_fog.clone(),
            hlod_manifest_uri: world.hlod_manifest_uri.clone(),
            entities: Self::export_non_transient_blueprints(world),
        }
    }

    pub fn to_world(&self) -> GameWorld {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(self.meta.clone());
        world.volumetric_fog = self.volumetric_fog.clone();
        world.hlod_manifest_uri = self.hlod_manifest_uri.clone();
        world.spawn_batch(self.entities.iter().cloned());
        world
    }

    /// Instantiates this scene and recursively expands any `PrefabRefComp` references via `vfs`.
    pub fn to_world_expanded(&self, vfs: &dyn Vfs) -> Result<GameWorld, String> {
        let mut world = self.to_world();
        expand_prefab_refs_in_world(&mut world, vfs)?;
        Ok(world)
    }

    pub fn from_scene_script(script: &SceneScript) -> Self {
        Self::from_world(&import_scene_script(script))
    }

    /// Upgrade any legacy v0 / pre-envelope document to the current `SCENE_SCHEMA_VERSION`.
    pub fn migrate_in_place(&mut self) {
        if self.schema_version == 0 {
            self.schema_version = SCENE_SCHEMA_VERSION;
        }
        if self.engine_version.is_empty() {
            self.engine_version = default_engine_version();
        }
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

    /// Parse a `SceneDoc` or legacy `SceneScript` from text with optional format hint (`"ron"` / `"json"`).
    pub fn load_from_str(text: &str, ext_hint: &str, label: &str) -> Result<Self, String> {
        let ext = ext_hint.to_ascii_lowercase();
        if ext == "ron" {
            if let Ok(mut doc) = ron::from_str::<SceneDoc>(text) {
                doc.migrate_in_place();
                return Ok(doc);
            }
            let script = ron::from_str::<SceneScript>(text)
                .map_err(|e| format!("RON parse error in {label}: {e}"))?;
            return Ok(Self::from_scene_script(&script));
        }
        if ext == "json" {
            if let Ok(mut doc) = serde_json::from_str::<SceneDoc>(text) {
                doc.migrate_in_place();
                return Ok(doc);
            }
            let script = serde_json::from_str::<SceneScript>(text)
                .map_err(|e| format!("JSON parse error in {label}: {e}"))?;
            return Ok(Self::from_scene_script(&script));
        }
        if let Ok(mut doc) = serde_json::from_str::<SceneDoc>(text) {
            doc.migrate_in_place();
            return Ok(doc);
        }
        if let Ok(mut doc) = ron::from_str::<SceneDoc>(text) {
            doc.migrate_in_place();
            return Ok(doc);
        }
        if let Ok(script) = ron::from_str::<SceneScript>(text) {
            return Ok(Self::from_scene_script(&script));
        }
        if let Ok(script) = serde_json::from_str::<SceneScript>(text) {
            return Ok(Self::from_scene_script(&script));
        }
        Err(format!("Unable to parse {label} as SceneDoc or SceneScript"))
    }

    /// Load a `SceneDoc` (or legacy `SceneScript`) via an abstract `Vfs` (supports `DirVfs` & `SplaxPakVfs`).
    pub fn load_from_vfs(vfs: &dyn Vfs, uri: &str) -> Result<Self, String> {
        let text = vfs.read_res_string(uri)?;
        let ext = Path::new(uri)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        Self::load_from_str(&text, ext, uri)
    }

    /// Load either a modern `SceneDoc` OR a legacy Ink Studio `SceneScript` seamlessly from `.ron` or `.json`.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        Self::load_from_str(&text, ext, &path.display().to_string())
    }

    pub fn save_ron(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let pretty = ron::ser::PrettyConfig::new()
            .depth_limit(6)
            .struct_names(false);
        let text = ron::ser::to_string_pretty(self, pretty)
            .map_err(|e| format!("RON serialize error: {e}"))?;
        std::fs::write(path, text).map_err(|e| format!("Write error: {e}"))
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("JSON serialize error: {e}"))?;
        std::fs::write(path, text).map_err(|e| format!("Write error: {e}"))
    }
}

/// Parses either a single `EntityBlueprint` prefab, a multi-entity `PrefabBundle`, or a `SceneDoc`
/// formatted as RON or JSON.
pub fn parse_prefab_blueprints(text: &str, label: &str) -> Result<Vec<EntityBlueprint>, String> {
    if let Ok(bundle) = ron::from_str::<PrefabBundle>(text) {
        if !bundle.entities.is_empty() {
            return Ok(bundle.entities);
        }
    }
    if let Ok(bundle) = serde_json::from_str::<PrefabBundle>(text) {
        if !bundle.entities.is_empty() {
            return Ok(bundle.entities);
        }
    }
    if let Ok(bp) = ron::from_str::<EntityBlueprint>(text) {
        return Ok(vec![bp]);
    }
    if let Ok(bp) = serde_json::from_str::<EntityBlueprint>(text) {
        return Ok(vec![bp]);
    }
    if let Ok(doc) = ron::from_str::<SceneDoc>(text) {
        if !doc.entities.is_empty() {
            return Ok(doc.entities);
        }
    }
    if let Ok(doc) = serde_json::from_str::<SceneDoc>(text) {
        if !doc.entities.is_empty() {
            return Ok(doc.entities);
        }
    }
    Err(format!(
        "Unable to parse prefab '{label}' as PrefabBundle, EntityBlueprint, or SceneDoc"
    ))
}

fn apply_prefab_overrides(
    bp: &mut EntityBlueprint,
    overrides: &std::collections::BTreeMap<String, serde_json::Value>,
) {
    for (comp_key, override_val) in overrides {
        if comp_key == "name" {
            if let Some(s) = override_val.as_str() {
                bp.name = s.to_string();
            }
            continue;
        }
        if comp_key == "active" {
            if let Some(a) = override_val.as_bool() {
                bp.active = a;
            }
            continue;
        }
        if let Some(existing) = bp.components.get_mut(comp_key) {
            if let (Some(dst), Some(src)) = (existing.as_object_mut(), override_val.as_object()) {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
                continue;
            }
        }
        bp.components.insert(comp_key.clone(), override_val.clone());
    }
}

/// Non-fatal or fatal issue encountered while recursively expanding `PrefabRefComp` references.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefabExpansionIssue {
    pub entity_id: EntityId,
    pub source_uri: String,
    pub kind: &'static str,
    pub message: String,
}

fn expand_entity_prefab_recursive_collecting(
    world: &mut GameWorld,
    host_id: EntityId,
    vfs: &dyn Vfs,
    visited_stack: &mut HashSet<String>,
    prefab_cache: &mut HashMap<String, Result<Vec<EntityBlueprint>, String>>,
    depth: usize,
    spawned_count: &mut usize,
    issues: &mut Vec<PrefabExpansionIssue>,
) {
    let Some(pref) = world
        .hecs_entity(host_id)
        .and_then(|he| world.ecs.get::<&PrefabRefComp>(he).ok().map(|p| (*p).clone()))
    else {
        return;
    };
    let uri = pref.source_uri.trim().to_string();
    if uri.is_empty() {
        return;
    }
    if depth >= 8 {
        issues.push(PrefabExpansionIssue {
            entity_id: host_id,
            source_uri: uri,
            kind: "depth_exceeded",
            message: format!(
                "PrefabRefComp recursion depth exceeded limit (8) on entity {}",
                host_id.0
            ),
        });
        return;
    }
    // Idempotency: if host already owns transient expanded children, skip re-expanding.
    let already_expanded = world.children_of(host_id).into_iter().any(|cid| {
        world
            .hecs_entity(cid)
            .and_then(|ce| {
                world
                    .ecs
                    .get::<&Tags>(ce)
                    .ok()
                    .map(|t| t.0.iter().any(|tag| tag == TRANSIENT_PREFAB_CHILD_TAG))
            })
            .unwrap_or(false)
    });
    if already_expanded {
        return;
    }
    if !visited_stack.insert(uri.clone()) {
        issues.push(PrefabExpansionIssue {
            entity_id: host_id,
            source_uri: uri.clone(),
            kind: "cyclic_reference",
            message: format!(
                "Cyclic PrefabRefComp reference detected at '{uri}' (depth={depth})"
            ),
        });
        return;
    }

    let cached = prefab_cache.entry(uri.clone()).or_insert_with(|| {
        let text = vfs
            .read_res_string(&uri)
            .map_err(|e| format!("Failed to load PrefabRefComp '{uri}': {e}"))?;
        parse_prefab_blueprints(&text, &uri)
    });
    let blueprints = match cached {
        Ok(bps) => bps.clone(),
        Err(msg) => {
            let kind = if msg.starts_with("Failed to load PrefabRefComp") {
                "missing_prefab"
            } else {
                "invalid_prefab"
            };
            issues.push(PrefabExpansionIssue {
                entity_id: host_id,
                source_uri: uri.clone(),
                kind,
                message: msg.clone(),
            });
            visited_stack.remove(&uri);
            return;
        }
    };

    let orig_ids: HashSet<EntityId> = blueprints.iter().filter_map(|b| b.id).collect();
    let mut id_map: HashMap<EntityId, EntityId> = HashMap::new();
    let mut newly_spawned = Vec::with_capacity(blueprints.len());

    let mut applied_root_overrides = false;
    for mut bp in blueprints {
        let old_id = bp.id.take();
        let is_root = bp.parent.map(|p| !orig_ids.contains(&p)).unwrap_or(true);
        if is_root && !applied_root_overrides && !pref.overrides.is_empty() {
            apply_prefab_overrides(&mut bp, &pref.overrides);
            applied_root_overrides = true;
        }
        bp.parent = match bp.parent {
            Some(old_parent) if orig_ids.contains(&old_parent) => {
                Some(*id_map.get(&old_parent).unwrap_or(&host_id))
            }
            _ => Some(host_id),
        };
        if !bp.tags.iter().any(|t| t == TRANSIENT_PREFAB_CHILD_TAG) {
            bp.tags.push(TRANSIENT_PREFAB_CHILD_TAG.to_string());
        }
        let new_id = world.spawn_blueprint(bp);
        if let Some(oid) = old_id {
            id_map.insert(oid, new_id);
        }
        *spawned_count += 1;
        newly_spawned.push(new_id);
    }

    for cid in newly_spawned {
        expand_entity_prefab_recursive_collecting(
            world,
            cid,
            vfs,
            visited_stack,
            prefab_cache,
            depth + 1,
            spawned_count,
            issues,
        );
    }
    visited_stack.remove(&uri);
}

/// Recursively expands all `PrefabRefComp` entities in `world` using `vfs` (up to depth 8,
/// with cycle detection, parsed prefab blueprint caching, and `PrefabRefComp::overrides` merging),
/// collecting every expansion error without aborting sibling prefab expansion.
pub fn expand_prefab_refs_in_world_collecting(
    world: &mut GameWorld,
    vfs: &dyn Vfs,
) -> (usize, Vec<PrefabExpansionIssue>) {
    let candidates: Vec<EntityId> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|&id| {
            world
                .hecs_entity(id)
                .map(|he| world.ecs.get::<&PrefabRefComp>(he).is_ok())
                .unwrap_or(false)
        })
        .collect();
    let mut spawned_count = 0usize;
    let mut visited = HashSet::new();
    let mut prefab_cache = HashMap::new();
    let mut issues = Vec::new();
    for id in candidates {
        expand_entity_prefab_recursive_collecting(
            world,
            id,
            vfs,
            &mut visited,
            &mut prefab_cache,
            0,
            &mut spawned_count,
            &mut issues,
        );
    }
    if spawned_count > 0 {
        world.rebuild_children_and_transforms();
    }
    (spawned_count, issues)
}

/// Recursively expands all `PrefabRefComp` entities in `world` using `vfs` (up to depth 8,
/// with cycle detection and `PrefabRefComp::overrides` component merging).
pub fn expand_prefab_refs_in_world(world: &mut GameWorld, vfs: &dyn Vfs) -> Result<usize, String> {
    let (spawned_count, issues) = expand_prefab_refs_in_world_collecting(world, vfs);
    if let Some(first) = issues.into_iter().next() {
        return Err(first.message);
    }
    Ok(spawned_count)
}

/// Build `AssetImportOptions` from an entity's persisted `SplatAssetRefComp` settings.
pub fn import_options_from_asset_ref(
    aref: &SplatAssetRefComp,
) -> engine_assets::codecs::AssetImportOptions {
    use engine_assets::codecs::{CoordSystem, PivotMode, UpAxis};
    let mut opts = engine_assets::codecs::AssetImportOptions::default();
    opts.res = aref.import_res;
    if let Some(cap) = aref.max_splats {
        opts.max_splats = cap;
    }
    opts.stylize_pixel = aref.stylize_pixel;
    if let Some(ref cs) = aref.coord_system {
        opts.coord_system = match cs.as_str() {
            "splax_y_up" | "yup" => CoordSystem::SplaxYUp,
            "opencv_y_down" | "opencv" => CoordSystem::OpenCvYDown,
            _ => CoordSystem::Auto,
        };
    }
    if let Some(td) = aref.max_texture_dim {
        opts.max_texture_dim = td;
    }
    if let Some(ad) = aref.adaptive_detail {
        opts.adaptive_detail = ad;
    }
    if let Some(ds) = aref.bake_double_sided {
        opts.bake_double_sided = ds;
    }
    if let Some(og) = aref.material_outline_groups {
        opts.material_outline_groups = og;
    }
    if let Some(us) = aref.unit_scale {
        opts.unit_scale = us;
    }
    opts.normalize_extent = aref.normalize_extent;
    if let Some(ref pm) = aref.pivot_mode {
        opts.pivot_mode = match pm.to_ascii_lowercase().as_str() {
            "center" => PivotMode::Center,
            "bottom_center" | "bottom-center" | "bottom" => PivotMode::BottomCenter,
            _ => PivotMode::KeepOrigin,
        };
    }
    if let Some(ref ua) = aref.up_axis {
        opts.up_axis = match ua.to_ascii_lowercase().as_str() {
            "y_up" | "y-up" | "yup" => UpAxis::YUp,
            "z_up" | "z-up" | "zup" => UpAxis::ZUp,
            _ => UpAxis::Auto,
        };
    }
    if let Some(af) = aref.anisotropic_fit {
        opts.anisotropic_fit = af;
    }
    if let Some(fw) = aref.fix_winding {
        opts.fix_winding = fw;
    }
    if let Some(rn) = aref.recompute_normals {
        opts.recompute_normals = rn;
    }
    if let Some(inm) = aref.ignore_normal_map {
        opts.ignore_normal_map = inm;
    }
    opts
}

/// Construct a persistent `SplatAssetRefComp` storing all non-default `AssetImportOptions`.
pub fn splat_asset_ref_from_import_options(
    asset: engine_render_config::render_settings::AssetId,
    source_uri: Option<String>,
    opts: &engine_assets::codecs::AssetImportOptions,
) -> SplatAssetRefComp {
    use engine_assets::codecs::{CoordSystem, PivotMode, UpAxis};
    let s = opts.sanitized();
    let def = engine_assets::codecs::AssetImportOptions::default();
    SplatAssetRefComp {
        asset,
        source_uri,
        import_res: s.res,
        max_splats: Some(s.max_splats),
        stylize_pixel: s.stylize_pixel,
        coord_system: (s.coord_system != CoordSystem::Auto).then(|| match s.coord_system {
            CoordSystem::SplaxYUp => "splax_y_up".to_string(),
            CoordSystem::OpenCvYDown => "opencv_y_down".to_string(),
            CoordSystem::Auto => "auto".to_string(),
        }),
        max_texture_dim: (s.max_texture_dim != def.max_texture_dim).then_some(s.max_texture_dim),
        adaptive_detail: ((s.adaptive_detail - def.adaptive_detail).abs() > 1e-4)
            .then_some(s.adaptive_detail),
        bake_double_sided: (s.bake_double_sided != def.bake_double_sided)
            .then_some(s.bake_double_sided),
        material_outline_groups: (s.material_outline_groups != def.material_outline_groups)
            .then_some(s.material_outline_groups),
        unit_scale: ((s.unit_scale - 1.0).abs() > 1e-4).then_some(s.unit_scale),
        normalize_extent: s.normalize_extent,
        pivot_mode: (s.pivot_mode != PivotMode::KeepOrigin).then(|| match s.pivot_mode {
            PivotMode::Center => "center".to_string(),
            PivotMode::BottomCenter => "bottom_center".to_string(),
            PivotMode::KeepOrigin => "keep_origin".to_string(),
        }),
        up_axis: (s.up_axis != UpAxis::Auto).then(|| match s.up_axis {
            UpAxis::YUp => "y_up".to_string(),
            UpAxis::ZUp => "z_up".to_string(),
            UpAxis::Auto => "auto".to_string(),
        }),
        anisotropic_fit: (s.anisotropic_fit != def.anisotropic_fit).then_some(s.anisotropic_fit),
        fix_winding: s.fix_winding.then_some(true),
        recompute_normals: s.recompute_normals.then_some(true),
        ignore_normal_map: s.ignore_normal_map.then_some(true),
        exclude_from_gi: None,
        exclude_from_shadows: None,
    }
}

/// Convert an imported glTF 2.0 `ImportedSkeleton` + `ImportedAnimClip[]` into native ECS
/// `SkeletonComp` (with GPU skinning + exact `inverseBindMatrices`) and optional `AnimPlayerComp`.
pub fn imported_skeleton_to_components(
    skel: &engine_splat::types::ImportedSkeleton,
    anims: &[engine_splat::types::ImportedAnimClip],
    has_skin_weights: bool,
) -> (
    engine_anim::skeleton::SkeletonComp,
    Option<engine_anim::player::AnimPlayerComp>,
) {
    use engine_anim::clip::{AnimClip, BoneTrack, Easing, Keyframe};
    use engine_anim::player::AnimPlayerComp;
    use engine_anim::skeleton::{BoneDef, SkeletonComp, SkeletonRig, quat_to_euler_deg};
    use engine_splat::types::ImportedAnimInterp;

    let bones: Vec<BoneDef> = skel
        .bones
        .iter()
        .map(|b| BoneDef {
            name: b.name.clone(),
            parent: b.parent,
            rest_pos: b.rest_translation.to_array(),
            rest_rot_deg: quat_to_euler_deg(b.rest_rotation),
            rest_scale: b.rest_scale.to_array(),
            bound_entity_name: None,
            spring: None,
        })
        .collect();
    let authored_inv_bind_poses: Vec<[f32; 16]> = skel
        .bones
        .iter()
        .map(|b| b.inverse_bind_matrix.to_cols_array())
        .collect();

    let skel_comp = SkeletonComp {
        rig: SkeletonRig {
            name: skel.name.clone(),
            bones,
            sockets: Vec::new(),
            weight_zones: Vec::new(),
        },
        skinned: has_skin_weights,
        skin_mode: if has_skin_weights {
            engine_anim::SkinMode::Dqs
        } else {
            engine_anim::SkinMode::Lbs
        },
        show_gizmos: false,
        authored_inv_bind_poses,
        ..Default::default()
    };

    let map_easing = |interp: ImportedAnimInterp| -> Easing {
        match interp {
            ImportedAnimInterp::Step => Easing::Step,
            ImportedAnimInterp::Linear => Easing::Linear,
            ImportedAnimInterp::CubicSpline => Easing::EaseInOut,
        }
    };

    let mut clips: Vec<AnimClip> = Vec::with_capacity(anims.len());
    for ac in anims {
        let mut tracks: Vec<BoneTrack> = Vec::with_capacity(ac.tracks.len());
        for tr in &ac.tracks {
            let Some(bone) = skel.bones.get(tr.bone_index) else {
                continue;
            };
            let mut keyframes: Vec<Keyframe> = Vec::new();
            let pos_ease = map_easing(tr.translation_interp);
            for &(t, p) in &tr.translation_keys {
                keyframes.push(Keyframe::pos(t, p.to_array(), pos_ease));
            }
            let rot_ease = map_easing(tr.rotation_interp);
            for &(t, q) in &tr.rotation_keys {
                keyframes.push(Keyframe::rot(t, quat_to_euler_deg(q), rot_ease));
            }
            let sc_ease = map_easing(tr.scale_interp);
            for &(t, s) in &tr.scale_keys {
                keyframes.push(Keyframe::trs(t, None, None, Some(s.to_array()), sc_ease));
            }
            keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
            if !keyframes.is_empty() {
                tracks.push(BoneTrack {
                    bone_name: bone.name.clone(),
                    keyframes,
                });
            }
        }
        if !tracks.is_empty() {
            clips.push(AnimClip {
                name: ac.name.clone(),
                duration: ac.duration.max(0.01),
                looping: true,
                quantize_fps: None,
                tracks,
                notifies: Vec::new(),
            });
        }
    }

    let player = if !clips.is_empty() {
        let default_clip = Some(clips[0].name.clone());
        Some(AnimPlayerComp {
            enabled: true,
            playing: true,
            speed: 1.0,
            quantize_fps: None,
            smooth_root_motion: true,
            clips,
            default_clip,
            ..Default::default()
        })
    } else {
        None
    };

    (skel_comp, player)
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
/// (`.glb`, `.gltf`, `.obj`, `.stl`, `.vox`, `.spz`, `.compressed.ply`, `.ply`, `.splat`, `.bin`, `.spxg2`, `.fbx`) with
/// explicit `AssetImportOptions`.
pub fn world_from_external_splat_file_with_options(
    path: &Path,
    assets: &mut AssetServer,
    opts: &engine_assets::codecs::AssetImportOptions,
) -> Result<GameWorld, String> {
    let asset_id = assets.load_file_with_options(path, opts)?;
    let (name, uri, skel_opt, anims_clone, has_skin) = assets
        .get(asset_id)
        .map(|a| {
            (
                a.name.clone(),
                a.source_uri.clone(),
                a.skeleton.clone(),
                a.animations.clone(),
                !a.skin_weights.is_empty(),
            )
        })
        .unwrap_or_else(|| ("ImportedAsset".to_string(), None, None, Vec::new(), false));

    let fmt = engine_assets::codecs::AssetFormat::from_path(path);
    let is_stylized_mesh = matches!(
        fmt,
        Some(
            engine_assets::codecs::AssetFormat::Glb
                | engine_assets::codecs::AssetFormat::Gltf
                | engine_assets::codecs::AssetFormat::Obj
                | engine_assets::codecs::AssetFormat::Stl
                | engine_assets::codecs::AssetFormat::Skp
                | engine_assets::codecs::AssetFormat::Vox
        )
    ) && opts.stylize_pixel;

    crate::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: name.clone(),
        default_res: opts.res.unwrap_or(0.11),
        default_palette: Some("Endesga-32".to_string()),
        background: [0.09, 0.12, 0.21],
    });
    let mut bp = EntityBlueprint {
        name,
        active: true,
        tags: vec!["imported".to_string(), "splat_asset".to_string()],
        transform: Transform::default(),
        ..Default::default()
    }
    .with_comp(
        "splat_asset",
        &splat_asset_ref_from_import_options(asset_id, uri, opts),
    )
    .with_comp(
        "material",
        &PixelMaterialComp {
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
        },
    );
    if let Some(skel) = skel_opt {
        let (skel_comp, player_opt) = imported_skeleton_to_components(&skel, &anims_clone, has_skin);
        bp = bp.with_comp("skeleton", &skel_comp);
        if let Some(player) = player_opt {
            bp = bp.with_comp("anim_player", &player);
        }
    }
    world.spawn_blueprint(bp);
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
    if let Some(uri) = se.source_uri.as_deref() {
        hash_file_meta(h, uri);
    }
    if let SpriteExtrudeProfile::Heightmap {
        height_uri: Some(ref huri),
        ..
    } = se.profile
    {
        hash_file_meta(h, huri.as_str());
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
            hash_file_meta(h, uri.as_str());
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
    apply_entity_paint_layer_in_place_with_base(world, id, splats, slot_offset, None);
}

pub fn apply_entity_paint_layer_in_place_with_base(
    world: &GameWorld,
    id: EntityId,
    splats: &mut [SplatGpu],
    slot_offset: u16,
    base_dir: Option<&Path>,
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
        let stripped = uri.strip_prefix("res://").unwrap_or(uri);
        decal_cache
            .entry(uri.to_string())
            .or_insert_with(|| engine_assets::sprite_extrude::load_paint_decal_texture(stripped, base_dir))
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

    let (resolved_aid, resolved_ext_mat, resolved_is_external) = if let Some(layer) = paint_layer {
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
            (cached_aid, None, false)
        } else {
            let mut painted_splats = assets.get(base_aid)?.splats.clone();
            if is_external {
                if let Some(ref m) = ext_mat {
                    for s in &mut painted_splats {
                        apply_pixel_material_to_external_splat(s, m);
                    }
                }
            }
            let base_dir_owned = assets.base_dir().map(|p| p.to_path_buf());
            let mut decal_cache: HashMap<String, Option<(u32, u32, Vec<u8>)>> = HashMap::new();
            apply_paint_layer_to_splats_with_offset(
                &mut painted_splats,
                &layer,
                slot_offset,
                |uri| {
                    let stripped = uri.strip_prefix("res://").unwrap_or(uri);
                    decal_cache
                        .entry(uri.to_string())
                        .or_insert_with(|| {
                            engine_assets::sprite_extrude::load_paint_decal_texture(
                                stripped,
                                base_dir_owned.as_deref(),
                            )
                        })
                        .clone()
                },
            );
            let name = world
                .ecs
                .get::<&Name>(e)
                .map(|n| n.0.clone())
                .unwrap_or_else(|_| format!("Entity_{}", id.0));
            let painted_aid = assets.get_or_bake_procedural(
                paint_hash,
                format!("Painted_{name}"),
                move || painted_splats,
            );
            (painted_aid, None, false)
        }
    } else {
        (base_aid, ext_mat, is_external)
    };

    // Non-destructive per-object CustomNormalMapComp override (replaces/perturbs splat normals from external map)
    let custom_nrm = world
        .ecs
        .get::<&CustomNormalMapComp>(e)
        .ok()
        .filter(|c| c.enabled && !c.normal_map_uri.trim().is_empty())
        .map(|c| (*c).clone());
    let Some(nrm_comp) = custom_nrm else {
        return Some((resolved_aid, model, resolved_ext_mat, resolved_is_external));
    };

    let uri = nrm_comp.normal_map_uri.trim().to_string();
    let Ok(bytes) = assets.read_raw_uri_bytes(&uri) else {
        if assets.record_load_error(
            &uri,
            format!("CustomNormalMapComp failed to read normal map '{uri}'"),
        ) {
            eprintln!("[SplaX] WARN: CustomNormalMapComp could not read '{uri}'");
        }
        return Some((resolved_aid, model, resolved_ext_mat, resolved_is_external));
    };
    let mut nrm_hasher = DefaultHasher::new();
    hash_str(&mut nrm_hasher, "custom_normal_map_v1");
    resolved_aid.0.hash(&mut nrm_hasher);
    hash_str(&mut nrm_hasher, &uri);
    bytes.len().hash(&mut nrm_hasher);
    // Mix sample bytes so disk hot-reload of the normal map invalidates cache immediately
    if !bytes.is_empty() {
        let step = (bytes.len() / 64).max(1);
        for &b in bytes.iter().step_by(step) {
            b.hash(&mut nrm_hasher);
        }
    }
    (nrm_comp.space as u8).hash(&mut nrm_hasher);
    hash_f32(&mut nrm_hasher, nrm_comp.strength);
    nrm_comp.flip_y.hash(&mut nrm_hasher);
    nrm_comp.align_covariance.hash(&mut nrm_hasher);
    if let Ok(proj_json) = serde_json::to_string(&nrm_comp.projection) {
        hash_str(&mut nrm_hasher, &proj_json);
    }
    let nrm_hash = nrm_hasher.finish();
    if let Some(cached_aid) = assets.get_procedural_id(nrm_hash) {
        return Some((cached_aid, model, resolved_ext_mat, resolved_is_external));
    }

    let mut overridden = assets.get(resolved_aid)?.splats.clone();
    if let Err(err) = engine_assets::normal_map_apply::apply_custom_normal_map_bytes_to_splats(
        &mut overridden,
        &bytes,
        &nrm_comp,
    ) {
        if assets.record_load_error(
            &uri,
            format!("CustomNormalMapComp failed to decode normal map '{uri}': {err}"),
        ) {
            eprintln!("[SplaX] WARN: CustomNormalMapComp could not decode '{uri}': {err}");
        }
        return Some((resolved_aid, model, resolved_ext_mat, resolved_is_external));
    }
    let name = world
        .ecs
        .get::<&Name>(e)
        .map(|n| n.0.clone())
        .unwrap_or_else(|_| format!("Entity_{}", id.0));
    let nrm_aid = assets.get_or_bake_procedural(
        nrm_hash,
        format!("CustomNrm_{name}"),
        move || overridden,
    );
    Some((nrm_aid, model, resolved_ext_mat, resolved_is_external))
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
            match assets.ensure_uri_loaded_with_options(uri, &import_opts) {
                Ok(aid) => {
                    if assets.get(aid).is_some_and(|a| a.splats.is_empty()) {
                        let msg = format!("SplatAssetRefComp '{uri}' loaded with 0 splats");
                        if assets.record_load_error(uri, msg.clone()) {
                            eprintln!("[SplaX] ERROR: {msg}");
                        }
                    }
                    Some(aid)
                }
                Err(err) => {
                    if assets.record_load_error(uri, err.clone()) {
                        eprintln!("[SplaX] ERROR: Failed to load SplatAssetRefComp '{uri}': {err}");
                    }
                    assets.get(aref.asset).map(|a| a.id)
                }
            }
        } else {
            assets.get(aref.asset).map(|a| a.id)
        };
        if let Some(aid) = resolved_id {
            return Some((aid, global, mat, true, 1));
        }
    }

    // 2. Explicit CSG Group container: jointly evaluates all active child ProceduralSdfComp in group-local space
    if let Ok(group) = world.ecs.get::<&CsgGroupComp>(e) {
        let res = group
            .resolution
            .unwrap_or(default_res)
            .clamp(MIN_SDF_BAKE_RES, MAX_SDF_BAKE_RES);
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
        let res = sdf
            .res_override
            .unwrap_or(default_res)
            .clamp(MIN_SDF_BAKE_RES, MAX_SDF_BAKE_RES);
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
        let base_dir = assets.base_dir().map(|p| p.to_path_buf());
        let aid = assets.get_or_bake_procedural(hash, format!("Sprite_{name}"), move || {
            let mut se_eff = se_cloned;
            if let Some(ref uri) = se_eff.source_uri {
                if let Some(stripped) = uri.strip_prefix("res://") {
                    se_eff.source_uri = Some(stripped.to_string());
                }
            }
            engine_assets::sprite_extrude::bake_sprite_extrude_comp(&se_eff, base_dir.as_deref())
                .unwrap_or_default()
        });
        return Some((aid, global, None, false, 1));
    }

    // 4b. Direct parametric ring-sweep SplineSweepComp (`4A` Path 2): cached in local space,
    // bypassing 220^3 dense voxel limits for high-resolution vines, ropes, cables, bridges & rivers.
    if let Ok(sweep) = world.ecs.get::<&engine_curve::SplineSweepComp>(e) {
        if sweep.enabled {
            let spline_opt: Option<engine_curve::Spline3D> = if let Some(ref_id) = sweep.spline_entity_id {
                world
                    .hecs_entity(EntityId(ref_id))
                    .and_then(|re| world.ecs.get::<&engine_curve::SplineComp>(re).ok().map(|s| s.spline.clone()))
            } else {
                world
                    .ecs
                    .get::<&engine_curve::SplineComp>(e)
                    .ok()
                    .map(|s| s.spline.clone())
            };
            if let Some(spline3d) = spline_opt {
                let m = mat.clone().unwrap_or_default();
                let mut hasher = DefaultHasher::new();
                hash_str(&mut hasher, "spline_sweep_v1");
                spline3d.content_hash().hash(&mut hasher);
                hash_f32(&mut hasher, sweep.ring_step);
                sweep.radial_segments.hash(&mut hasher);
                sweep.cap_ends.hash(&mut hasher);
                if let Ok(pj) = serde_json::to_string(&sweep.profile) {
                    pj.hash(&mut hasher);
                }
                if !sweep.stations.is_empty() {
                    if let Ok(sj) = serde_json::to_string(&sweep.stations) {
                        sj.hash(&mut hasher);
                    }
                }
                hash_mat(&mut hasher, &m);
                let hash = hasher.finish();
                let sweep_cloned = (*sweep).clone();
                let mat_cloned = m;
                let aid = assets.get_or_bake_procedural(hash, format!("SplineSweep_{name}"), move || {
                    engine_splat::baker::bake_spline_sweep_direct(
                        &spline3d,
                        &sweep_cloned,
                        &mat_cloned,
                        1,
                    )
                });
                return Some((aid, global, None, false, 1));
            }
        }
    }

    // 4c. Phase 3 Procedural Nature, Geological, Architecture & XPBD Cable/Cloth Generators
    if let Ok(veg) = world.ecs.get::<&VegetationComp>(e) {
        let mut hasher = DefaultHasher::new();
        hash_str(&mut hasher, "proc_vegetation_v1");
        if let Ok(j) = serde_json::to_string(&*veg) {
            j.hash(&mut hasher);
        }
        let hash = hasher.finish();
        let veg_cloned = (*veg).clone();
        let aid = assets.get_or_bake_procedural(hash, format!("Vegetation_{name}"), move || {
            bake_vegetation(&veg_cloned, 1)
        });
        return Some((aid, global, None, false, 1));
    }
    if let Ok(geo) = world.ecs.get::<&GeoFormComp>(e) {
        let mut hasher = DefaultHasher::new();
        hash_str(&mut hasher, "proc_geo_form_v1");
        if let Ok(j) = serde_json::to_string(&*geo) {
            j.hash(&mut hasher);
        }
        let hash = hasher.finish();
        let geo_cloned = (*geo).clone();
        let aid = assets.get_or_bake_procedural(hash, format!("GeoForm_{name}"), move || {
            bake_geo_form(&geo_cloned, 1)
        });
        return Some((aid, global, None, false, 1));
    }
    if let Ok(arch) = world.ecs.get::<&ArchBuildComp>(e) {
        let mut hasher = DefaultHasher::new();
        hash_str(&mut hasher, "proc_arch_build_v1");
        if let Ok(j) = serde_json::to_string(&*arch) {
            j.hash(&mut hasher);
        }
        let hash = hasher.finish();
        let arch_cloned = (*arch).clone();
        let aid = assets.get_or_bake_procedural(hash, format!("ArchBuild_{name}"), move || {
            bake_arch_build(&arch_cloned, 1)
        });
        return Some((aid, global, None, false, 1));
    }
    if let Ok(cc) = world.ecs.get::<&CableAndClothComp>(e) {
        let mut hasher = DefaultHasher::new();
        hash_str(&mut hasher, "proc_cable_cloth_v1");
        if let Ok(j) = serde_json::to_string(&*cc) {
            j.hash(&mut hasher);
        }
        let hash = hasher.finish();
        let cc_cloned = (*cc).clone();
        let aid = assets.get_or_bake_procedural(hash, format!("CableCloth_{name}"), move || {
            bake_cable_and_cloth(&cc_cloned, 1)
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
    let is_vol = ws.is_volumetric_media()
        || m.shading_model == engine_splat::ShadingModel::VolumetricMedia;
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

/// Compute `(primary, secondary)` Splat grid dimensions for a surface `WaterBodyComp`.
/// - `Ocean`: `(ring_grid, rings)`
/// - `Lake | Pond`: `(grid_x, grid_z)`
/// - `River`: `(segs_along, segs_across)`
pub fn water_surface_splat_grid(wb: &WaterBodyComp) -> (u32, u32) {
    let dens = wb.splat_density.clamp(0.25, 2.0);
    match wb.kind {
        WaterKind::Ocean => (
            wb.quality_tier.splat_ring_grid(),
            wb.quality_tier.splat_clipmap_rings(),
        ),
        WaterKind::Lake | WaterKind::Pond => {
            let sx = wb.size_xz[0].clamp(0.5, 400.0);
            let sz = wb.size_xz[1].clamp(0.5, 400.0);
            let step = (0.36 / dens).clamp(0.14, 1.5);
            let mut gx = ((sx / step).round() as u32).clamp(16, 160);
            let mut gz = ((sz / step).round() as u32).clamp(16, 160);
            while (gx as usize) * (gz as usize) > 16_384 {
                gx = (gx * 3 / 4).max(16);
                gz = (gz * 3 / 4).max(16);
            }
            (gx, gz)
        }
        WaterKind::River => {
            let len = wb
                .spline3d
                .as_ref()
                .map(|sp| sp.build_lut().total_length)
                .unwrap_or_else(|| wb.size_xz[0].max(16.0));
            let along = ((len * 2.4 * dens).round() as u32).clamp(24, 256);
            let across = ((wb.river_width * 2.6 * dens).round() as u32).clamp(6, 24);
            (along, across)
        }
        WaterKind::Waterfall => (0, 0),
    }
}

/// Reserved `GpuSplatPool` capacity for a `GpuWaterSplats` surface `WaterBodyComp`.
pub fn water_surface_splat_capacity(wb: &WaterBodyComp) -> usize {
    let (a, b) = water_surface_splat_grid(wb);
    (a as usize) * (b as usize)
}

/// Construct `SHADING_CLEAR_COAT` Track A `MaterialGpu` for a surface `WaterBodyComp`.
pub fn water_surface_material_gpu(wb: &WaterBodyComp) -> MaterialGpu {
    let m = wb.material.sanitized();
    let s = m.scatter_rgb;
    let lin_to_u8 = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
    let col = [lin_to_u8(s[0]), lin_to_u8(s[1]), lin_to_u8(s[2])];
    let is_dark_mirror = (s[0] + s[1] + s[2]) < 0.28 && m.ssr_strength > 0.85;
    let cc_amt = if is_dark_mirror { 0.85 } else { 0.16 };
    let spec_amt = if is_dark_mirror { 0.88 } else { 0.32 };
    let cc_rough = (m.roughness * 0.85).clamp(0.03, 0.16);
    MaterialGpu::from_params(
        col,
        1.0,
        0.0,
        m.roughness.clamp(0.05, 0.35),
        spec_amt,
        1.0,
        [0.0; 3],
        0.0,
        4, // SHADING_CLEAR_COAT
        cc_amt,
        cc_rough,
        [0; 3],
        0.0,
        FootprintShape::SoftGaussian,
        0, // ramp_id = 0 preserves water palette colors cleanly
        0,
        0,
        false,
        false, // tint_override = false so each splat carries Beer-Lambert depth + foam RGB
        false,
    )
}

/// Construct Track B `VolumetricMedia` `MaterialGpu` for an MLS-MPM `WaterKind::Waterfall`.
pub fn waterfall_volumetric_material_gpu(wb: &WaterBodyComp) -> MaterialGpu {
    let m = wb.material.sanitized();
    let base = MaterialGpu::from_params(
        [45, 185, 240],
        1.0,
        0.0,
        0.15,
        0.5,
        1.0,
        [0.0; 3],
        0.0,
        engine_splat::types::SHADING_MODEL_VOLUMETRIC_MEDIA,
        0.0,
        0.5,
        [0; 3],
        0.0,
        FootprintShape::SoftGaussian,
        0,
        0,
        0,
        false,
        false,
        false,
    );
    base.with_volumetric_media_params(
        (1.35 + m.sss_strength * 0.25).clamp(0.8, 2.2),
        0.48,
        0.22,
        -0.12,
        0.65,
        0.0,
        0.0,
        0.55,
        0,
        false, // Waterfall mist & falling sheet let cave crystals glow through without blocking sunlight
        true,
    )
}

/// World-space bounding box for a surface `WaterBodyComp`.
pub fn water_surface_world_bounds(wb: &WaterBodyComp, model: Mat4) -> (Vec3, Vec3) {
    let p = model.transform_point3(Vec3::ZERO);
    match wb.kind {
        WaterKind::Ocean => (
            Vec3::new(p.x - 160.0, p.y - 1.5, p.z - 160.0),
            Vec3::new(p.x + 160.0, p.y + 1.5, p.z + 160.0),
        ),
        WaterKind::Lake | WaterKind::Pond => {
            let hx = wb.size_xz[0].max(1.0) * 0.5;
            let hz = wb.size_xz[1].max(1.0) * 0.5;
            (
                Vec3::new(p.x - hx, p.y - 0.8, p.z - hz),
                Vec3::new(p.x + hx, p.y + 0.8, p.z + hz),
            )
        }
        WaterKind::River => {
            if let Some(ref sp) = wb.spline3d {
                let mut bmin = Vec3::splat(f32::INFINITY);
                let mut bmax = Vec3::splat(f32::NEG_INFINITY);
                for pt in &sp.points {
                    let wp = model.transform_point3(Vec3::from(pt.pos));
                    bmin = bmin.min(wp - Vec3::splat(wb.river_width));
                    bmax = bmax.max(wp + Vec3::splat(wb.river_width));
                }
                if bmin.is_finite() && bmax.is_finite() {
                    return (bmin, bmax);
                }
            }
            (p - Vec3::splat(10.0), p + Vec3::splat(10.0))
        }
        WaterKind::Waterfall => (
            Vec3::new(p.x - 4.0, p.y - wb.waterfall.drop_height - 1.0, p.z - 4.0),
            Vec3::new(p.x + 4.0, p.y + 1.0, p.z + 6.0),
        ),
    }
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
    /// True when `render_mode == GpuClipmapSplats` (reserves zeroed dynamic splat slice instead of CPU chunk baking).
    pub is_gpu_clipmap: bool,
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

    // Large-scale GPU Clipmap mode: reserve a fixed-capacity live splat slice with ZERO CPU chunk baking!
    if tc.config.render_mode == engine_terrain::TerrainRenderMode::GpuClipmapSplats {
        let cm = tc.config.clipmap.sanitized();
        let cap = (cm.rings * cm.ring_grid * cm.ring_grid).min(cm.max_splats) as usize;
        let hash = 0x434C_4950_4D41_5000u64 ^ (cap as u64);
        let aid = assets.get_or_bake_procedural_with_meta(
            hash,
            format!("{name}_clipmap_slice_{cap}"),
            || {
                let zero = engine_splat::types::SplatGpu {
                    pos_density: [0.0; 4],
                    cov0_color: [0.0; 4],
                    cov1_kind: [0.0; 4],
                    anim_extra: [0.0; 4],
                };
                let placeholder = vec![zero; cap];
                (placeholder, Vec::new())
            },
        );
        return Some(ResolvedTerrainChunks {
            chunk_asset_ids: vec![aid],
            model: global,
            local_bounds: grid.local_bounds(),
            ripple_speed: tc.trails_config.ripple_speed,
            print_depth: tc.trails_config.print_depth,
            press_displacement: tc.trails_config.press_displacement,
            trails_enabled: false,
            is_gpu_clipmap: true,
        });
    }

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
        is_gpu_clipmap: false,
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

/// Per-entity GPU `WindFoliage` binding produced during scene/MPM assembly for entities with
/// `WindResponderComp` or `ProceduralAnimComp { mode: AnimMode::WindSway }`.
#[derive(Clone, Debug)]
pub struct WindFoliageBinding {
    pub entity_id: EntityId,
    pub splat_offset: u32,
    pub splat_count: u32,
    pub model: Mat4,
    pub pivot_y_local: f32,
    pub height_extent: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub bend_scale: f32,
    pub flutter_scale: f32,
    pub height_exp: f32,
    pub preserve_length: bool,
}

/// Extract a `WindFoliageBinding` if `id` carries an enabled `WindResponderComp` or legacy `WindSway`.
pub fn extract_wind_foliage_binding(
    world: &GameWorld,
    id: EntityId,
    splat_offset: u32,
    splat_count: u32,
    model: Mat4,
    bounds_min: Vec3,
    bounds_max: Vec3,
) -> Option<WindFoliageBinding> {
    if splat_count == 0 {
        return None;
    }
    let e = world.hecs_entity(id)?;
    let resp = if let Ok(wr) = world.ecs.get::<&engine_wind::WindResponderComp>(e) {
        if !wr.enabled {
            return None;
        }
        let mut r = (*wr).clone();
        r.sanitize();
        r
    } else if let Ok(pa) = world.ecs.get::<&ProceduralAnimComp>(e) {
        if pa.mode == AnimMode::WindSway {
            engine_wind::WindResponderComp::default()
        } else {
            return None;
        }
    } else {
        return None;
    };

    let pivot_y = if resp.auto_pivot_bottom {
        bounds_min.y + resp.pivot_y_offset
    } else {
        resp.pivot_y_offset
    };
    let height_extent = (bounds_max.y - pivot_y).max(0.25);

    Some(WindFoliageBinding {
        entity_id: id,
        splat_offset,
        splat_count,
        model,
        pivot_y_local: pivot_y,
        height_extent,
        stiffness: resp.stiffness,
        damping: resp.damping,
        bend_scale: resp.bend_scale,
        flutter_scale: resp.flutter_scale,
        height_exp: resp.height_exponent,
        preserve_length: resp.preserve_length,
    })
}

/// Brick-level cached resolution output for a `DestructibleVoxelComp` entity.
#[derive(Clone, Debug)]
pub struct ResolvedDestructBricks {
    pub brick_asset_ids: Vec<AssetId>,
    pub model: Mat4,
    pub local_bounds: (Vec3, Vec3),
}

/// Hydrate external `VoxelRecipe::AssetRef` destructible voxel entities in `world` using `assets`.
///
/// When `force_reload` is `false`, already-hydrated entities are skipped with zero disk/VFS I/O.
/// When `force_reload` is `true`, external `.vox` bytes are re-read and content-hash checked to
/// pick up live edits on disk while preserving entity-level palette & damage overrides.
pub fn hydrate_world_destructibles(
    world: &mut GameWorld,
    assets: &mut AssetServer,
    force_reload: bool,
) -> usize {
    let mut updated = 0usize;
    for (_, dv) in world.ecs.query_mut::<&mut DestructibleVoxelComp>() {
        if !force_reload && dv.needs_asset_hydration().is_none() {
            continue;
        }
        if let Some((uri, _, _)) = dv.external_asset_spec() {
            if force_reload {
                let uri_owned = uri.to_string();
                assets.invalidate_voxel_asset_cache(Some(&uri_owned));
            }
            match assets.hydrate_destructible_comp(dv) {
                Ok(true) => {
                    dv.ensure_volume();
                    updated += 1;
                }
                Ok(false) => {}
                Err(_) => {
                    // Failure is already deduplicated in `assets.record_load_error(...)`.
                }
            }
        }
    }
    updated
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
    let dv_ref = world.ecs.get::<&DestructibleVoxelComp>(e).ok()?;
    let mut hydrated_fallback: Option<DestructibleVoxelComp> = None;
    if dv_ref.needs_asset_hydration().is_some() {
        let mut tmp = (*dv_ref).clone();
        let _ = assets.hydrate_destructible_comp(&mut tmp);
        hydrated_fallback = Some(tmp);
    }
    let dv: &DestructibleVoxelComp = hydrated_fallback.as_ref().unwrap_or(&dv_ref);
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
    let terrain_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "PcgTerrain".into(),
            tags: vec!["terrain".into(), "ground".into(), "pcg".into()],
            ..Default::default()
        }
        .with_comp("terrain", &plan.terrain),
    );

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
        Some(
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "EnvironmentChemistry".into(),
                    tags: vec!["chemistry".into(), "environment".into(), "pcg".into()],
                    ..Default::default()
                }
                .with_comp("environment_field", &ef),
            ),
        )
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
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &dv)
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
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &dv)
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
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &dv)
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
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &dv)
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
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &dv)
            }
            engine_pcg::PcgLandmarkKind::CampfireBrazier => EntityBlueprint {
                name: prop.name.clone(),
                tags: vec!["campfire".into(), "fire".into(), "pcg".into()],
                transform: Transform {
                    pos: [prop.pos[0], prop.pos[1] + 0.28, prop.pos[2]],
                    rot_deg: [0.0, prop.yaw_deg, 0.0],
                    scale: [prop.scale; 3],
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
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
                },
            )
            .with_comp(
                "material",
                &PixelMaterialComp {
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
                },
            ),
            engine_pcg::PcgLandmarkKind::BoulderCluster => EntityBlueprint {
                name: prop.name.clone(),
                tags: vec!["boulder".into(), "pcg".into()],
                transform: Transform {
                    pos: [prop.pos[0], prop.pos[1] + 0.30, prop.pos[2]],
                    rot_deg: [0.0, prop.yaw_deg, 0.0],
                    scale: [prop.scale; 3],
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Ellipsoid {
                        radii: [0.46, 0.34, 0.40],
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.11),
                    splat_scale: 0.94,
                    anisotropy: 0.25,
                    jitter: 0.18,
                },
            )
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [132, 138, 148],
                    color_alt: Some([98, 104, 114]),
                    color_noise: 0.16,
                    ramp_id: 2,
                    footprint: FootprintShape::Square,
                    opacity: 0.99,
                    outline_group_id: outline_id,
                    ..Default::default()
                },
            ),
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
                    ..Default::default()
                }
                .with_comp("destructible_voxel", &dv)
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
pub struct DynamicSplatBinding {
    pub entity_id: EntityId,
    pub splat_offset: u32,
    pub capacity: u32,
}

/// Per-instance GPU LOD / HLOD culling range emitted during `assemble_scene_instances`.
#[derive(Copy, Clone, Debug)]
pub struct AssembledInstanceLodSpec {
    pub instance_idx: u32,
    pub min_thresh: f32,
    pub max_thresh: f32,
    pub fade_width: f32,
    pub lod_level: u8,
    pub fade_mode: u8,
    pub hlod_tier: u8,
    pub lod_bias: f32,
    pub is_distance_mode: bool,
    pub hlod_role_flag: u32,
}

pub struct AssembledScene {
    pub local_splats: Vec<SplatGpu>,
    pub splat_instance_ids: Vec<u32>,
    pub instances: Vec<GpuInstance>,
    pub materials: Vec<engine_splat::types::MaterialGpu>,
    pub sh_coeffs_u32: Vec<u32>,
    pub sh_instance_meta: Vec<ShInstanceMetaGpu>,
    pub sh_splat_count: u32,
    pub pbr_sideband_u32: Vec<u32>,
    pub pbr_instance_meta: Vec<PbrInstanceMetaGpu>,
    pub pbr_splat_count: u32,
    pub gstex_uvs: Vec<SplatGstexUvGpu>,
    pub gstex_instance_meta: Vec<GstexInstanceMetaGpu>,
    pub gstex_atlas_dim: u32,
    pub gstex_layers: Vec<GstexMaterialLayer>,
    pub gstex_splat_count: u32,
    pub instance_local_bounds: Vec<(Vec3, Vec3)>,
    pub entity_to_instance: HashMap<EntityId, u32>,
    /// Extra GPU instance indices owned by an entity (e.g., additional `LodGroupComp` asset tiers).
    pub entity_extra_instances: HashMap<EntityId, Vec<u32>>,
    pub entity_to_material: HashMap<EntityId, u32>,
    /// Per-instance GPU LOD / HLOD culling descriptors for `GpuSplatPool::apply_instance_lod_ranges`.
    pub instance_lod_specs: Vec<AssembledInstanceLodSpec>,
    /// Runtime HLOD proxy-to-source bindings for Play-mode Break-out & Edit/Play rollback.
    pub hlod_cell_bindings: Vec<crate::hlod::HlodRuntimeCellBinding>,
    pub skinned_bindings: Vec<SkinnedSplatBinding>,
    pub terrain_trail_bindings: Vec<TerrainTrailBinding>,
    pub chemistry_surface_bindings: Vec<ChemistrySurfaceBinding>,
    pub wind_foliage_bindings: Vec<WindFoliageBinding>,
    /// Entities where GPU skinning claimed exclusive ownership over a splat range that also had
    /// wind foliage metadata (`(entity_id, splat_offset, splat_count)`).
    pub skin_wind_conflicts: Vec<(EntityId, u32, u32)>,
    pub dynamic_splat_bindings: Vec<DynamicSplatBinding>,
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

/// Returns true when an entity's semantic tags mark it as a sky/celestial/horizon backdrop
/// that should not inflate GI world bounds, inject into Surfel GI, or cast world shadows.
fn has_sky_backdrop_tag(world: &GameWorld, id: EntityId) -> bool {
    let Some(e) = world.hecs_entity(id) else {
        return false;
    };
    world
        .ecs
        .get::<&Tags>(e)
        .ok()
        .map(|tags| {
            tags.0.iter().any(|t| {
                matches!(
                    t.trim().to_ascii_lowercase().as_str(),
                    "celestial" | "sky" | "skybox" | "skydome" | "backdrop" | "background_sky"
                )
            })
        })
        .unwrap_or(false)
}

/// Resolve `(exclude_from_gi, exclude_from_shadows)` for an entity from explicit
/// `SplatAssetRefComp` overrides or automatic defaults:
/// - Sky/celestial backdrops default to `(true, true)`.
/// - Non-emissive GPU-skinned characters (`SkeletonComp { skinned: true }`) default to
///   `(true, false)` (GI ReceiverOnly: receive full GI & cast crisp direct shadows without
///   polluting world-space GI ray traces or triggering dynamic GI invalidation).
/// - Emissive skinned entities or explicit `exclude_from_gi: Some(false)` remain GI casters.
pub fn resolve_entity_gi_shadow_exclusions(world: &GameWorld, id: EntityId) -> (bool, bool) {
    let sky_backdrop = has_sky_backdrop_tag(world, id);
    let Some(e) = world.hecs_entity(id) else {
        return (sky_backdrop, sky_backdrop);
    };
    let is_skinned = world
        .ecs
        .get::<&SkeletonComp>(e)
        .ok()
        .is_some_and(|s| s.skinned);
    let is_emissive = world
        .ecs
        .get::<&PixelMaterialComp>(e)
        .ok()
        .is_some_and(|m| {
            m.emissive_intensity > 0.0
                && (m.emissive_color[0]
                    .max(m.emissive_color[1])
                    .max(m.emissive_color[2])
                    * m.emissive_intensity)
                    > 0.02
        });
    let auto_exclude_gi = sky_backdrop || (is_skinned && !is_emissive);
    world
        .ecs
        .get::<&SplatAssetRefComp>(e)
        .ok()
        .map(|a| {
            (
                a.exclude_from_gi.unwrap_or(auto_exclude_gi),
                a.exclude_from_shadows.unwrap_or(sky_backdrop),
            )
        })
        .unwrap_or((auto_exclude_gi, sky_backdrop))
}

/// Recompute conservative world-space AABB across active GPU instances in O(instances).
/// Excludes `INSTANCE_FLAG_NO_GI` sky/celestial backdrops so distant sky domes never inflate
/// GI cascades or invalidate Far World RC when rotated (falls back to all active instances if
/// every active instance carries `INSTANCE_FLAG_NO_GI`).
pub fn compute_instances_world_bounds(
    instances: &[GpuInstance],
    local_bounds: &[(Vec3, Vec3)],
) -> (Vec3, Vec3) {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut all_min = Vec3::splat(f32::INFINITY);
    let mut all_max = Vec3::splat(f32::NEG_INFINITY);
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
        all_min = all_min.min(wmin);
        all_max = all_max.max(wmax);
        if !inst.is_no_gi() {
            bmin = bmin.min(wmin);
            bmax = bmax.max(wmax);
        }
    }
    if bmin.is_finite() && bmax.is_finite() {
        (bmin, bmax)
    } else if all_min.is_finite() && all_max.is_finite() {
        (all_min, all_max)
    } else {
        (Vec3::splat(-1.0), Vec3::splat(1.0))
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
    let is_proc_gen = world.ecs.get::<&VegetationComp>(e).is_ok()
        || world.ecs.get::<&GeoFormComp>(e).is_ok()
        || world.ecs.get::<&ArchBuildComp>(e).is_ok()
        || world.ecs.get::<&CableAndClothComp>(e).is_ok();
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
            || is_proc_gen
            || has_active_paint
            || (is_external && world.ecs.get::<&PixelMaterialComp>(e).is_err())
        {
            // Preserve per-splat baked/painted footprints, ramps, outlines, opacity, and RGB.
            gpu.packed_ext[2] &= 0xFFFF;
        }
        if is_sprite || is_proc_gen || has_active_paint {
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

    let palette_entries = world
        .ecs
        .get::<&MaterialPaletteComp>(e)
        .ok()
        .filter(|p| !p.entries.is_empty())
        .map(|p| p.entries.clone());

    let (base, mut per_splat_mat) = if let Some(entries) = palette_entries {
        let base = materials.len() as u32;
        for entry in entries.iter().take(2048) {
            let slot = materials.len() as u32;
            materials.push(entry.to_gpu(true));
            if slot == base {
                if let Some(ref mut map) = entity_to_material {
                    map.insert(id, slot);
                }
            }
        }
        (base, true)
    } else if is_csg {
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
        && world.ecs.get::<&VegetationComp>(e).is_err()
        && world.ecs.get::<&GeoFormComp>(e).is_err()
        && world.ecs.get::<&ArchBuildComp>(e).is_err()
        && world.ecs.get::<&CableAndClothComp>(e).is_err()
    {
        global = Mat4::from_translation(global.transform_point3(Vec3::ZERO));
    }
    let active = world.is_effective_active(id);
    let (is_vol_mat, alpha_override) = world
        .ecs
        .get::<&PixelMaterialComp>(e)
        .map(|m| {
            (
                m.shading_model == engine_splat::ShadingModel::VolumetricMedia,
                m.alpha_mode.to_instance_alpha_override(),
            )
        })
        .unwrap_or((false, engine_splat::types::INSTANCE_ALPHA_OVERRIDE_DEFAULT));
    let has_crisp_normals = world
        .ecs
        .get::<&CustomNormalMapComp>(e)
        .ok()
        .map(|c| c.enabled && c.preserve_crisp_normals && !c.normal_map_uri.trim().is_empty())
        .unwrap_or(false);
    let (exclude_from_gi, exclude_from_shadows) = resolve_entity_gi_shadow_exclusions(world, id);
    let is_skinned = world
        .ecs
        .get::<&SkeletonComp>(e)
        .ok()
        .is_some_and(|s| s.skinned);
    let mut inst = GpuInstance::from_transform(id.0, global, active)
        .with_material_id(material_id, per_splat_mat)
        .with_volumetric_media(is_vol_mat)
        .with_alpha_override(alpha_override)
        .with_crisp_normals(has_crisp_normals)
        .with_no_gi(exclude_from_gi)
        .with_no_shadow(exclude_from_shadows)
        .with_dynamic_surface(is_skinned);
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
    if is_external && !has_active_paint && !per_splat_mat {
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
    let default_res = res_override
        .unwrap_or(world.meta.default_res)
        .clamp(DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES);
    let mut local_splats = Vec::with_capacity(8192);
    let mut splat_instance_ids = Vec::with_capacity(8192);
    let mut instances = Vec::new();
    let mut materials = vec![engine_splat::types::MaterialGpu::default()];
    let mut sh_coeffs_bytes: Vec<u8> = Vec::new();
    let mut sh_instance_meta: Vec<ShInstanceMetaGpu> = Vec::new();
    let mut sh_splat_count: u32 = 0;
    let mut pbr_sideband_u32: Vec<u32> = Vec::new();
    let mut pbr_instance_meta: Vec<PbrInstanceMetaGpu> = Vec::new();
    let mut pbr_splat_count: u32 = 0;
    let mut gstex_uvs: Vec<SplatGstexUvGpu> = Vec::new();
    let mut gstex_instance_meta: Vec<GstexInstanceMetaGpu> = Vec::new();
    let mut gstex_atlas_dim: u32 = 0;
    let mut gstex_layers: Vec<GstexMaterialLayer> = Vec::new();
    let mut gstex_splat_count: u32 = 0;
    let mut instance_local_bounds = Vec::new();
    let mut entity_to_instance = HashMap::new();
    let mut entity_to_material = HashMap::new();
    let mut skinned_bindings = Vec::new();
    let mut terrain_trail_bindings = Vec::new();
    let mut chemistry_surface_bindings = Vec::new();
    let mut wind_foliage_bindings = Vec::new();
    let mut skin_wind_conflicts = Vec::new();
    let mut dynamic_splat_bindings = Vec::new();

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
                    sh_instance_meta.push(ShInstanceMetaGpu {
                        byte_offset: 0,
                        degree: 0,
                        scale: 1.0,
                        base_splat: splat_offset,
                    });
                    pbr_instance_meta.push(PbrInstanceMetaGpu {
                        word_offset: 0,
                        splat_count: 0,
                        base_splat: splat_offset,
                        flags: 0,
                    });
                    gstex_instance_meta.push(GstexInstanceMetaGpu::default());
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
                    sh_instance_meta.push(ShInstanceMetaGpu {
                        byte_offset: 0,
                        degree: 0,
                        scale: 1.0,
                        base_splat: splat_offset,
                    });
                    pbr_instance_meta.push(PbrInstanceMetaGpu {
                        word_offset: 0,
                        splat_count: 0,
                        base_splat: splat_offset,
                        flags: 0,
                    });
                    gstex_instance_meta.push(GstexInstanceMetaGpu::default());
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
            if let Some(e) = world.hecs_entity(id) {
                if let Ok(dsc) = world.ecs.get::<&engine_ecs::components::DynamicSplatComp>(e) {
                    if dsc.enabled && world.is_effective_active(id) {
                        let cap = dsc.capacity.clamp(1, 65_536);
                        let (mat_base, per_splat_mat) = emit_entity_materials(
                            world,
                            id,
                            &mut materials,
                            Some(&mut entity_to_material),
                            true,
                        );
                        if let Some(inst) =
                            build_entity_gpu_instance_with_mat(world, id, mat_base, per_splat_mat)
                        {
                            let inst_idx = instances.len() as u32;
                            instances.push(inst);
                            instance_local_bounds
                                .push((Vec3::splat(-4.0), Vec3::splat(4.0)));
                            entity_to_instance.insert(id, inst_idx);
                            let splat_offset = local_splats.len() as u32;
                            sh_instance_meta.push(ShInstanceMetaGpu {
                                byte_offset: 0,
                                degree: 0,
                                scale: 1.0,
                                base_splat: splat_offset,
                            });
                            pbr_instance_meta.push(PbrInstanceMetaGpu {
                                word_offset: 0,
                                splat_count: 0,
                                base_splat: splat_offset,
                                flags: 0,
                            });
                            gstex_instance_meta.push(GstexInstanceMetaGpu::default());
                            let init_splats: Vec<SplatGpu> = dsc
                                .initial_uri
                                .as_deref()
                                .map(|u| u.trim())
                                .filter(|u| !u.is_empty())
                                .and_then(|u| assets.ensure_uri_loaded(u).ok())
                                .and_then(|aid| assets.get(aid))
                                .map(|a| a.splats.clone())
                                .unwrap_or_default();
                            let placeholder = SplatGpu::new(
                                Vec3::ZERO,
                                0.0,
                                [0.0001, 0.0, 0.0, 0.0001, 0.0, 0.0001],
                                [255, 255, 255],
                                0,
                                0,
                                engine_splat::types::FootprintShape::default(),
                                0,
                                Vec3::Y,
                                engine_splat::types::AnimMode::Static,
                                0.0,
                                0.0,
                                0.0,
                            );
                            for i in 0..(cap as usize) {
                                local_splats
                                    .push(init_splats.get(i).copied().unwrap_or(placeholder));
                            }
                            splat_instance_ids.resize(local_splats.len(), inst_idx);
                            dynamic_splat_bindings.push(DynamicSplatBinding {
                                entity_id: id,
                                splat_offset,
                                capacity: cap,
                            });
                        }
                    }
                } else if let Ok(wb) = world.ecs.get::<&WaterBodyComp>(e) {
                    if wb.enabled
                        && wb.kind != WaterKind::Waterfall
                        && world.is_effective_active(id)
                    {
                        let cap = water_surface_splat_capacity(&wb);
                        if cap > 0 {
                            let model = world
                                .ecs
                                .get::<&GlobalTransform>(e)
                                .map(|g| g.0)
                                .unwrap_or(Mat4::IDENTITY);
                            let mat_slot = materials.len() as u32;
                            materials.push(water_surface_material_gpu(&wb));
                            entity_to_material.insert(id, mat_slot);
                            let mut inst = GpuInstance::identity_live(id.0)
                                .with_material_id(mat_slot, false);
                            inst.entity_id_flags[2] |= INSTANCE_FLAG_NO_SHADOW;
                            let inst_idx = instances.len() as u32;
                            instances.push(inst);
                            instance_local_bounds.push(water_surface_world_bounds(&wb, model));
                            entity_to_instance.insert(id, inst_idx);
                            let splat_offset = local_splats.len() as u32;
                            sh_instance_meta.push(ShInstanceMetaGpu {
                                byte_offset: 0,
                                degree: 0,
                                scale: 1.0,
                                base_splat: splat_offset,
                            });
                            pbr_instance_meta.push(PbrInstanceMetaGpu {
                                word_offset: 0,
                                splat_count: 0,
                                base_splat: splat_offset,
                                flags: 0,
                            });
                            gstex_instance_meta.push(GstexInstanceMetaGpu::default());
                            let zero = SplatGpu {
                                pos_density: [0.0; 4],
                                cov0_color: [0.0; 4],
                                cov1_kind: [0.0; 4],
                                anim_extra: [0.0; 4],
                            };
                            local_splats.extend(std::iter::repeat_n(zero, cap));
                            splat_instance_ids.resize(local_splats.len(), inst_idx);
                        }
                    }
                }
            }
            continue;
        };
        let Some(asset) = assets.get(aid) else {
            continue;
        };
        if asset.splats.is_empty() {
            continue;
        }

        let has_active_paint = world
            .hecs_entity(id)
            .and_then(|e| world.ecs.get::<&SplatPaintLayerComp>(e).ok().map(|l| l.has_active_paint()))
            .unwrap_or(false);

        let (mat_base, per_splat_mat) = if !asset.materials.is_empty() && !has_active_paint {
            let base = materials.len() as u32;
            materials.extend_from_slice(&asset.materials);
            entity_to_material.insert(id, base);
            (base, true)
        } else {
            emit_entity_materials(
                world,
                id,
                &mut materials,
                Some(&mut entity_to_material),
                true,
            )
        };

        let Some(mut inst) = build_entity_gpu_instance_with_mat(world, id, mat_base, per_splat_mat) else {
            continue;
        };
        if asset.oct12_normals {
            inst.entity_id_flags[2] |= INSTANCE_FLAG_OCT12_NORMALS;
        }
        let has_asset_pbr = !asset.pbr.is_empty() && asset.pbr.splat_count() == asset.splats.len();
        if has_asset_pbr {
            inst.entity_id_flags[2] |= INSTANCE_FLAG_HAS_PBR_SIDEBAND;
        }
        let can_add_gstex = !asset.gstex.is_empty()
            && asset.gstex.splat_count() == asset.splats.len()
            && (gstex_atlas_dim == 0 || gstex_atlas_dim == asset.gstex.atlas_dim)
            && gstex_layers.len() + asset.gstex.layers.len() <= 128;
        if can_add_gstex {
            inst.entity_id_flags[2] |= INSTANCE_FLAG_HAS_GSTEX;
        }
        let inst_idx = instances.len() as u32;
        instances.push(inst);
        instance_local_bounds.push((asset.bounds_min, asset.bounds_max));
        entity_to_instance.insert(id, inst_idx);

        let splat_offset = local_splats.len() as u32;
        if !asset.sh.is_empty() && asset.sh.splat_count() == asset.splats.len() {
            while sh_coeffs_bytes.len() % 4 != 0 {
                sh_coeffs_bytes.push(0);
            }
            let byte_offset = sh_coeffs_bytes.len() as u32;
            sh_coeffs_bytes.extend_from_slice(&asset.sh.coeffs_u8);
            sh_splat_count = sh_splat_count.saturating_add(asset.splats.len() as u32);
            sh_instance_meta.push(ShInstanceMetaGpu {
                byte_offset,
                degree: asset.sh.degree as u32,
                scale: asset.sh.scale,
                base_splat: splat_offset,
            });
        } else {
            sh_instance_meta.push(ShInstanceMetaGpu {
                byte_offset: 0,
                degree: 0,
                scale: 1.0,
                base_splat: splat_offset,
            });
        }
        if has_asset_pbr {
            let word_offset = pbr_sideband_u32.len() as u32;
            pbr_sideband_u32.extend_from_slice(&asset.pbr.packed_u32);
            pbr_splat_count = pbr_splat_count.saturating_add(asset.splats.len() as u32);
            pbr_instance_meta.push(PbrInstanceMetaGpu {
                word_offset,
                splat_count: asset.splats.len() as u32,
                base_splat: splat_offset,
                flags: 1,
            });
        } else {
            pbr_instance_meta.push(PbrInstanceMetaGpu {
                word_offset: 0,
                splat_count: 0,
                base_splat: splat_offset,
                flags: 0,
            });
        }
        if can_add_gstex {
            let uv_offset = gstex_uvs.len() as u32;
            let layer_offset = gstex_layers.len() as u32;
            if gstex_atlas_dim == 0 {
                gstex_atlas_dim = asset.gstex.atlas_dim;
            }
            gstex_layers.extend(asset.gstex.layers.iter().cloned());
            gstex_uvs.extend_from_slice(&asset.gstex.uvs);
            gstex_splat_count = gstex_splat_count.saturating_add(asset.splats.len() as u32);
            gstex_instance_meta.push(GstexInstanceMetaGpu {
                uv_offset,
                splat_count: asset.splats.len() as u32,
                base_splat: splat_offset,
                layer_flags: (layer_offset & 0xFFFF) | (1u32 << 16),
            });
        } else {
            gstex_instance_meta.push(GstexInstanceMetaGpu::default());
        }
        local_splats.extend_from_slice(&asset.splats);
        splat_instance_ids.resize(local_splats.len(), inst_idx);

        // Bake 4-bone skinning weights for continuous GPU-skinned sculptures
        // (prefers exact imported glTF JOINTS_0/WEIGHTS_0 when present, falling back to procedural rig weights)
        let mut is_gpu_skinned = false;
        if let Some(e) = world.hecs_entity(id) {
            if let Ok(sk) = world.ecs.get::<&SkeletonComp>(e) {
                if sk.skinned && !sk.rig.bones.is_empty() {
                    let max_bone = (sk.rig.bones.len() - 1).min(u16::MAX as usize) as u16;
                    let weights = if asset.skin_weights.len() == asset.splats.len()
                        && !asset.skin_weights.is_empty()
                    {
                        asset
                            .skin_weights
                            .iter()
                            .map(|&(j, w)| {
                                (
                                    [
                                        j[0].min(max_bone),
                                        j[1].min(max_bone),
                                        j[2].min(max_bone),
                                        j[3].min(max_bone),
                                    ],
                                    w,
                                )
                            })
                            .collect()
                    } else {
                        let local_pts: Vec<Vec3> =
                            asset.splats.iter().map(|s| s.position()).collect();
                        sk.rig.compute_skin_weights_batch(&local_pts)
                    };
                    skinned_bindings.push(SkinnedSplatBinding {
                        entity_id: id,
                        splat_offset,
                        splat_count: asset.splats.len() as u32,
                        bone_count: sk.rig.bones.len() as u32,
                        weights,
                    });
                    is_gpu_skinned = true;
                }
            }
        }

        if let Some(wb) = extract_wind_foliage_binding(
            world,
            id,
            splat_offset,
            asset.splats.len() as u32,
            Mat4::from_cols_array_2d(&inst.model),
            asset.bounds_min,
            asset.bounds_max,
        ) {
            if is_gpu_skinned {
                skin_wind_conflicts.push((id, splat_offset, asset.splats.len() as u32));
            } else {
                wind_foliage_bindings.push(wb);
            }
        }
    }

    // Phase 2: Resolve `LodGroupComp` (multi-asset tiers AND Unity-style `child_entities` tiers).
    let mut entity_extra_instances: HashMap<EntityId, Vec<u32>> = HashMap::new();
    let mut instance_lod_specs: Vec<AssembledInstanceLodSpec> = Vec::new();
    let lod_entities: Vec<(EntityId, LodGroupComp)> = world
        .entity_ids()
        .iter()
        .filter_map(|&id| {
            let e = world.hecs_entity(id)?;
            let lg = world.ecs.get::<&LodGroupComp>(e).ok()?;
            (!lg.levels.is_empty()).then(|| (id, (*lg).clone()))
        })
        .collect();
    for (id, lg) in lod_entities {
        let bands = lg.resolve_bands();
        let fade_mode_u8 = lg.fade_mode as u8;
        let fade_w = lg.fade_width.max(0.0);
        let bias = lg.lod_bias.clamp(0.1, 4.0);
        let primary_inst = entity_to_instance.get(&id).copied();

        for (li, (lvl, band)) in lg.levels.iter().zip(bands.iter()).enumerate() {
            // Mode B: Child-entity LOD binding (Unity LODGroup style)
            for &child_id in &lvl.child_entities {
                if let Some(&c_inst_idx) = entity_to_instance.get(&child_id) {
                    if let Some(inst) = instances.get_mut(c_inst_idx as usize) {
                        if !lvl.cast_shadows {
                            inst.entity_id_flags[2] |= INSTANCE_FLAG_NO_SHADOW;
                        }
                        if !band.active {
                            inst.entity_id_flags[2] &= !engine_splat::types::INSTANCE_FLAG_ACTIVE;
                        }
                    }
                    instance_lod_specs.push(AssembledInstanceLodSpec {
                        instance_idx: c_inst_idx,
                        min_thresh: band.min_thresh,
                        max_thresh: band.max_thresh,
                        fade_width: fade_w,
                        lod_level: band.lod_level,
                        fade_mode: fade_mode_u8,
                        hlod_tier: 0,
                        lod_bias: bias,
                        is_distance_mode: band.is_distance_mode,
                        hlod_role_flag: 0,
                    });
                }
            }

            // Mode A: Single entity primary geometry as LOD 0
            if li == 0 {
                if let Some(p_idx) = primary_inst {
                    if let Some(inst) = instances.get_mut(p_idx as usize) {
                        if !lvl.cast_shadows {
                            inst.entity_id_flags[2] |= INSTANCE_FLAG_NO_SHADOW;
                        }
                        if !band.active {
                            inst.entity_id_flags[2] &= !engine_splat::types::INSTANCE_FLAG_ACTIVE;
                        }
                    }
                    instance_lod_specs.push(AssembledInstanceLodSpec {
                        instance_idx: p_idx,
                        min_thresh: band.min_thresh,
                        max_thresh: band.max_thresh,
                        fade_width: fade_w,
                        lod_level: band.lod_level,
                        fade_mode: fade_mode_u8,
                        hlod_tier: 0,
                        lod_bias: bias,
                        is_distance_mode: band.is_distance_mode,
                        hlod_role_flag: 0,
                    });
                    continue;
                }
            }

            // Mode A: Additional external asset URI tier on the same entity
            let Some(uri) = lvl.source_uri.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let Ok(aid) = assets.ensure_uri_loaded_with_options(
                uri,
                &engine_assets::codecs::AssetImportOptions::default(),
            ) else {
                continue;
            };
            let Some(asset) = assets.get(aid) else {
                continue;
            };
            if asset.splats.is_empty() {
                continue;
            }
            let (mat_base, per_splat_mat) = if !asset.materials.is_empty() {
                let base = materials.len() as u32;
                materials.extend_from_slice(&asset.materials);
                (base, true)
            } else {
                emit_entity_materials(world, id, &mut materials, None, true)
            };
            let Some(mut inst) = build_entity_gpu_instance_with_mat(world, id, mat_base, per_splat_mat) else {
                continue;
            };
            if asset.oct12_normals {
                inst.entity_id_flags[2] |= INSTANCE_FLAG_OCT12_NORMALS;
            }
            let has_asset_pbr = !asset.pbr.is_empty() && asset.pbr.splat_count() == asset.splats.len();
            if has_asset_pbr {
                inst.entity_id_flags[2] |= INSTANCE_FLAG_HAS_PBR_SIDEBAND;
            }
            if !lvl.cast_shadows {
                inst.entity_id_flags[2] |= INSTANCE_FLAG_NO_SHADOW;
            }
            if !band.active {
                inst.entity_id_flags[2] &= !engine_splat::types::INSTANCE_FLAG_ACTIVE;
            }
            let inst_idx = instances.len() as u32;
            instances.push(inst);
            instance_local_bounds.push((asset.bounds_min, asset.bounds_max));
            if primary_inst.is_none() && li == 0 {
                entity_to_instance.insert(id, inst_idx);
            } else {
                entity_extra_instances.entry(id).or_default().push(inst_idx);
            }
            let splat_offset = local_splats.len() as u32;
            if !asset.sh.is_empty() && asset.sh.splat_count() == asset.splats.len() {
                while sh_coeffs_bytes.len() % 4 != 0 {
                    sh_coeffs_bytes.push(0);
                }
                let byte_offset = sh_coeffs_bytes.len() as u32;
                sh_coeffs_bytes.extend_from_slice(&asset.sh.coeffs_u8);
                sh_splat_count = sh_splat_count.saturating_add(asset.splats.len() as u32);
                sh_instance_meta.push(ShInstanceMetaGpu {
                    byte_offset,
                    degree: asset.sh.degree as u32,
                    scale: asset.sh.scale,
                    base_splat: splat_offset,
                });
            } else {
                sh_instance_meta.push(ShInstanceMetaGpu {
                    byte_offset: 0,
                    degree: 0,
                    scale: 1.0,
                    base_splat: splat_offset,
                });
            }
            if has_asset_pbr {
                let word_offset = pbr_sideband_u32.len() as u32;
                pbr_sideband_u32.extend_from_slice(&asset.pbr.packed_u32);
                pbr_splat_count = pbr_splat_count.saturating_add(asset.splats.len() as u32);
                pbr_instance_meta.push(PbrInstanceMetaGpu {
                    word_offset,
                    splat_count: asset.splats.len() as u32,
                    base_splat: splat_offset,
                    flags: 1,
                });
            } else {
                pbr_instance_meta.push(PbrInstanceMetaGpu {
                    word_offset: 0,
                    splat_count: 0,
                    base_splat: splat_offset,
                    flags: 0,
                });
            }
            gstex_instance_meta.push(GstexInstanceMetaGpu::default());
            local_splats.extend_from_slice(&asset.splats);
            splat_instance_ids.resize(local_splats.len(), inst_idx);
            instance_lod_specs.push(AssembledInstanceLodSpec {
                instance_idx: inst_idx,
                min_thresh: band.min_thresh,
                max_thresh: band.max_thresh,
                fade_width: fade_w,
                lod_level: band.lod_level,
                fade_mode: fade_mode_u8,
                hlod_tier: 0,
                lod_bias: bias,
                is_distance_mode: band.is_distance_mode,
                hlod_role_flag: 0,
            });
        }
    }

    let (bounds_min, bounds_max) =
        compute_instances_world_bounds(&instances, &instance_local_bounds);

    let sh_coeffs_u32 = if sh_coeffs_bytes.is_empty() {
        Vec::new()
    } else {
        let mut out = Vec::with_capacity(sh_coeffs_bytes.len().div_ceil(4));
        for chunk in sh_coeffs_bytes.chunks(4) {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            out.push(u32::from_le_bytes(b));
        }
        out
    };

    AssembledScene {
        local_splats,
        splat_instance_ids,
        instances,
        materials,
        sh_coeffs_u32,
        sh_instance_meta,
        sh_splat_count,
        pbr_sideband_u32,
        pbr_instance_meta,
        pbr_splat_count,
        gstex_uvs,
        gstex_instance_meta,
        gstex_atlas_dim,
        gstex_layers,
        gstex_splat_count,
        instance_local_bounds,
        entity_to_instance,
        entity_extra_instances,
        entity_to_material,
        instance_lod_specs,
        hlod_cell_bindings: Vec::new(),
        skinned_bindings,
        terrain_trail_bindings,
        chemistry_surface_bindings,
        wind_foliage_bindings,
        skin_wind_conflicts,
        dynamic_splat_bindings,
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
    let mut best: Option<(EntityId, engine_ecs::hecs::Entity)> = None;
    for (e, (&id, light)) in world.ecs.query::<(&EntityId, &DirectionalLightComp)>().iter() {
        if !light.enabled || !world.is_entity_effective_active(e) {
            continue;
        }
        if best.is_none_or(|(bid, _)| id.0 < bid.0) {
            best = Some((id, e));
        }
    }
    let (id, e) = best?;
    let light = world.ecs.get::<&DirectionalLightComp>(e).ok()?;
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
    Some((id, sun_dir, (*light).clone()))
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
        LocalLightKind, MAX_AREA_LIGHTS, MAX_LOCAL_LIGHTS, SceneAreaLight, SceneLightingInput,
        SceneLocalLight, SceneSkyLight,
    };

    let mut out = SceneLightingInput {
        local_lights: Vec::new(),
        area_lights: Vec::new(),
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
            intensity: 1.0,
            procedural_atmosphere: false,
            enabled: true,
        },
        scene_bounds_min: bounds_min.to_array(),
        scene_bounds_max: bounds_max.to_array(),
        sun_cast_shadows: settings.lighting.shadows_enabled,
        sun_shadow_bias: settings.lighting.shadow_bias,
        sun_normal_bias: settings.lighting.shadow_normal_bias,
        sun_cascade_count: 2,
        pcss_light_size: None,
        dir_cookie_uri: settings.lighting.dir_cookie_uri.clone(),
        dir_cookie_scale: settings.lighting.dir_cookie_scale,
        dir_cookie_scroll: settings.lighting.dir_cookie_scroll,
        dir_cookie_rotation_deg: settings.lighting.dir_cookie_rotation_deg,
        dir_cookie_strength: settings.lighting.dir_cookie_strength,
        sim_time: 0.0,
    };

    if let Some((_, _, dl)) = resolve_active_directional_light_with_id(world) {
        out.sun_cast_shadows = settings.lighting.shadows_enabled && dl.cast_shadows;
        // Prefer explicit non-default DirectionalLightComp overrides while allowing
        // RenderSettings.lighting shadow biases to take effect when the entity uses defaults.
        let dl_defaults = DirectionalLightComp::default();
        if (dl.shadow_bias - dl_defaults.shadow_bias).abs() > 1e-6 {
            out.sun_shadow_bias = dl.shadow_bias;
        }
        if (dl.normal_bias - dl_defaults.normal_bias).abs() > 1e-6 {
            out.sun_normal_bias = dl.normal_bias;
        }
        out.sun_cascade_count = dl.cascade_count.clamp(1, 2);
        if dl.pcss_light_size.is_some() {
            out.pcss_light_size = dl.pcss_light_size;
        }
        if !dl.cookie_uri.trim().is_empty() {
            out.dir_cookie_uri = dl.cookie_uri.clone();
            out.dir_cookie_scale = dl.cookie_scale;
            out.dir_cookie_scroll = dl.cookie_scroll;
            out.dir_cookie_rotation_deg = dl.cookie_rotation_deg;
            out.dir_cookie_strength = dl.cookie_strength;
        }
    }

    // Sparse `hecs` archetype queries: O(active lights) instead of scanning all 2,000+ scene entities!
    let mut best_sky: Option<(EntityId, engine_ecs::hecs::Entity)> = None;
    for (e, (&id, _sky)) in world.ecs.query::<(&EntityId, &SkyLightComp)>().iter() {
        if world.is_entity_effective_active(e) && best_sky.is_none_or(|(bid, _)| id.0 < bid.0) {
            best_sky = Some((id, e));
        }
    }
    if let Some((_, e)) = best_sky {
        if let Ok(sky) = world.ecs.get::<&SkyLightComp>(e) {
            out.sky = SceneSkyLight {
                zenith_srgb: sky.zenith_color,
                horizon_srgb: sky.horizon_color,
                ground_srgb: sky.ground_color,
                intensity: sky.intensity,
                procedural_atmosphere: sky.mode == SkyLightMode::ProceduralAtmosphere,
                enabled: sky.enabled,
            };
        }
    }

    let max_collect_local = MAX_LOCAL_LIGHTS * 4;
    let mut local_entries: Vec<(u64, u8, SceneLocalLight)> = Vec::new();
    for (e, (&id, pl)) in world.ecs.query::<(&EntityId, &PointLightComp)>().iter() {
        if !pl.enabled || pl.intensity <= 0.0 || pl.radius <= 0.01 || !world.is_entity_effective_active(e) {
            continue;
        }
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let world_pos = global.transform_point3(Vec3::ZERO);
        let d = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
        let emit_dir = if d.length_squared() > 1e-4 { d } else { Vec3::NEG_Y };
        local_entries.push((
            id.0,
            0,
            SceneLocalLight {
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
                cookie_uri: String::new(),
                cookie_rotation_deg: 0.0,
                stable_id: (id.0 << 2) | 0,
            },
        ));
    }
    for (e, (&id, sl)) in world.ecs.query::<(&EntityId, &SpotLightComp)>().iter() {
        if !sl.enabled || sl.intensity <= 0.0 || sl.radius <= 0.01 || !world.is_entity_effective_active(e) {
            continue;
        }
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let world_pos = global.transform_point3(Vec3::ZERO);
        let d = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
        let emit_dir = if d.length_squared() > 1e-4 { d } else { Vec3::NEG_Y };
        let mut cookie_uri = sl.cookie_uri.trim().to_string();
        if cookie_uri.is_empty() {
            if let Ok(vs) = world.ecs.get::<&VideoSourceComp>(e) {
                let slot = vs.target_slot.trim();
                if !slot.is_empty() {
                    cookie_uri = format!("dyn://{slot}");
                }
            }
        }
        local_entries.push((
            id.0,
            1,
            SceneLocalLight {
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
                cookie_uri,
                cookie_rotation_deg: sl.cookie_rotation_deg,
                stable_id: (id.0 << 2) | 1,
            },
        ));
    }
    local_entries.sort_unstable_by_key(|(eid, kind_ord, _)| (*eid, *kind_ord));
    out.local_lights
        .extend(local_entries.into_iter().take(max_collect_local).map(|(_, _, l)| l));

    let max_collect_area = MAX_AREA_LIGHTS * 2;
    let mut area_entries: Vec<(u64, SceneAreaLight)> = Vec::new();
    for (e, (&id, rl)) in world.ecs.query::<(&EntityId, &RectLightComp)>().iter() {
        if !rl.enabled || rl.intensity <= 0.0 || rl.radius <= 0.01 || !world.is_entity_effective_active(e) {
            continue;
        }
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let world_pos = global.transform_point3(Vec3::ZERO);
        let d = global.transform_vector3(Vec3::NEG_Z).normalize_or_zero();
        let emit_dir = if d.length_squared() > 1e-4 { d } else { Vec3::NEG_Y };
        let raw_x = global.transform_vector3(Vec3::X);
        let raw_y = global.transform_vector3(Vec3::Y);
        let scale_x = raw_x.length().max(1e-4);
        let scale_y = raw_y.length().max(1e-4);
        let mut right = (raw_x / scale_x) - emit_dir * (raw_x / scale_x).dot(emit_dir);
        if right.length_squared() < 1e-6 {
            let fallback_up = if emit_dir.y.abs() > 0.96 {
                Vec3::X
            } else {
                Vec3::Y
            };
            right = fallback_up.cross(emit_dir);
        }
        let right = right.normalize_or_zero();
        let up = right.cross(emit_dir).normalize_or_zero();

        let mut texture_uri = rl.texture_uri.trim().to_string();
        if texture_uri.is_empty() {
            if let Ok(vs) = world.ecs.get::<&VideoSourceComp>(e) {
                let slot = vs.target_slot.trim();
                if !slot.is_empty() {
                    texture_uri = format!("dyn://{slot}");
                }
            }
        }
        area_entries.push((
            id.0,
            SceneAreaLight {
                shape: rl.shape,
                position: world_pos.to_array(),
                normal: emit_dir.to_array(),
                right: right.to_array(),
                up: up.to_array(),
                color_srgb: rl.color,
                intensity: rl.intensity,
                radius: rl.radius,
                width: (rl.width * scale_x).max(0.05),
                height: (rl.height * scale_y).max(0.05),
                tube_radius: (rl.tube_radius * scale_y).clamp(0.01, 4.0),
                barn_door_angle_deg: rl.barn_door_angle_deg.clamp(10.0, 88.0),
                barn_door_length: rl.barn_door_length.max(0.0),
                two_sided: rl.two_sided,
                cast_shadows: settings.lighting.shadows_enabled && rl.cast_shadows,
                shadow_mode: rl.shadow_mode,
                voxel_shadow_strength: rl.voxel_shadow_strength.clamp(0.0, 1.0),
                texture_uri,
                texture_uv_scale: rl.texture_uv_scale,
                visible_to_camera: rl.visible_to_camera,
                camera_visibility_scale: rl.camera_visibility_scale.clamp(0.0, 16.0),
                softbox_vignette: rl.softbox_vignette.clamp(0.0, 1.0),
                stable_id: (id.0 << 2) | 2,
            },
        ));
    }
    area_entries.sort_unstable_by_key(|(eid, _)| *eid);
    out.area_lights
        .extend(area_entries.into_iter().take(max_collect_area).map(|(_, a)| a));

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
/// Shared by `EngineHost` (Studio/Player/IPC) and offline `splax` CLI for exact visual parity!
pub fn resolve_effective_render_settings(world: &GameWorld, base: &RenderSettings) -> RenderSettings {
    let mut settings = base.clone();
    if let Some((sun_dir, light)) = resolve_active_directional_light(world) {
        settings.sun_elevation_deg = sun_dir.y.clamp(-1.0, 1.0).asin().to_degrees();
        settings.sun_azimuth_deg = sun_dir.x.atan2(sun_dir.z).to_degrees();
        settings.sun_color_srgb = light.color;
        settings.sun_intensity = light.intensity.max(0.0);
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
pub fn orbit_camera_from_comp(
    cc: &CameraComp,
    global: Mat4,
    base_cam: &OrbitCamera,
) -> OrbitCamera {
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
    OrbitCamera {
        target: pos - actual_back * dist,
        yaw,
        pitch,
        roll_rad: 0.0,
        distance: dist,
        fov_y_deg: cc.fov_y_deg.clamp(15.0, 110.0),
        ortho_half_height: cc.ortho_half_height.max(0.25),
        near: cc.near.max(0.01),
        far: cc.far.max(cc.near + 1.0),
        projection: cc.projection,
        pixel_snap: base_cam.pixel_snap,
        auto_turntable: false,
        turntable_speed: base_cam.turntable_speed,
    }
}

pub fn resolve_primary_camera(
    world: &GameWorld,
    base_cam: &OrbitCamera,
) -> Option<(OrbitCamera, EntityId)> {
    let mut best_primary: Option<(EntityId, engine_ecs::hecs::Entity)> = None;
    let mut best_fallback: Option<(EntityId, engine_ecs::hecs::Entity)> = None;
    for (e, (&id, cc)) in world.ecs.query::<(&EntityId, &CameraComp)>().iter() {
        if !world.is_entity_effective_active(e) {
            continue;
        }
        if cc.is_primary {
            if best_primary.is_none_or(|(bid, _)| id.0 < bid.0) {
                best_primary = Some((id, e));
            }
        } else if best_fallback.is_none_or(|(bid, _)| id.0 < bid.0) {
            best_fallback = Some((id, e));
        }
    }
    let (id, e) = best_primary.or(best_fallback)?;
    let cc = world.ecs.get::<&CameraComp>(e).ok()?;
    let global = world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY);
    Some((orbit_camera_from_comp(&cc, global, base_cam), id))
}

/// Resolve all active secondary `CameraComp` entities that target an offscreen `DynamicTexturePool` RTT slot.
pub fn resolve_rtt_cameras(
    world: &GameWorld,
    base_cam: &OrbitCamera,
) -> Vec<(String, OrbitCamera)> {
    let mut items: Vec<(u64, String, OrbitCamera)> = Vec::new();
    for (e, (&id, cc)) in world.ecs.query::<(&EntityId, &CameraComp)>().iter() {
        if cc.is_primary || !world.is_entity_effective_active(e) {
            continue;
        }
        let Some(slot) = cc.render_target.as_deref() else {
            continue;
        };
        let slot = slot.trim();
        if slot.is_empty() {
            continue;
        }
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        items.push((id.0, slot.to_string(), orbit_camera_from_comp(&cc, global, base_cam)));
    }
    items.sort_unstable_by_key(|(eid, _, _)| *eid);
    items.into_iter().map(|(_, s, c)| (s, c)).collect()
}

/// Bake / assemble an entire `GameWorld` into a world-space `WorldBuffer`, caching all local-space
/// procedural & external splat assets inside `assets` (`AssetServer`) so Transform/Active edits
/// incur ZERO redundant CPU SDF voxel sweeps!
pub fn bake_world_with_assets(
    world: &GameWorld,
    assets: &mut AssetServer,
    res_override: Option<f32>,
) -> WorldBuffer {
    let default_res = res_override
        .unwrap_or(world.meta.default_res)
        .clamp(DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES);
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
    let default_res = res_override
        .unwrap_or(world.meta.default_res)
        .clamp(DEFAULT_SCENE_MIN_RES, MAX_SDF_BAKE_RES);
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


/// Helper to read all active `ProceduralSdfComp` entities from a `GameWorld` with resolved world `GlobalTransform`.
pub fn collect_world_solids(world: &GameWorld) -> Vec<(EntityId, String, SolidNode)> {
    let mut active_sdfs: Vec<(EntityId, engine_ecs::hecs::Entity)> = Vec::new();
    for (e, (&id, _sdf)) in world.ecs.query::<(&EntityId, &ProceduralSdfComp)>().iter() {
        if world.is_entity_effective_active(e) {
            active_sdfs.push((id, e));
        }
    }
    active_sdfs.sort_unstable_by_key(|(id, _)| id.0);
    let mut out = Vec::with_capacity(active_sdfs.len());
    for (id, e) in active_sdfs {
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
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::world::EntityPatch;
    use engine_splat::baker::preset_floating_island;

    #[test]
    fn moving_standalone_sdf_or_toggling_active_hits_asset_cache_with_zero_rebake() {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let id = world.spawn_blueprint(
            EntityBlueprint {
                name: "StandaloneOrb".into(),
                transform: Transform {
                    pos: [0.0, 1.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.5 },
                    ..Default::default()
                },
            )
            .with_comp("material", &PixelMaterialComp::default()),
        );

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
        crate::plugins::ensure_builtin_components_registered();
        let mut assets = AssetServer::new();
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

        let mut world = GameWorld::new(SceneMeta::default());
        world.spawn_blueprint(
            EntityBlueprint {
                name: "ReloadedHero".into(),
                ..Default::default()
            }
            .with_comp(
                "splat_asset",
                &SplatAssetRefComp {
                    asset: AssetId(1),
                    source_uri: Some("virtual://hero.splat".to_string()),
                    ..Default::default()
                },
            )
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: [255, 0, 128],
                    tint_override: true,
                    outline_group_id: 9,
                    ..Default::default()
                },
            ),
        );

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
        crate::plugins::ensure_builtin_components_registered();
        let script = preset_floating_island();
        let expected_content_count = script.solids.len() + script.emitters.len() + 1;
        let world = import_scene_script(&script);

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
        assert!((eff_rs.sun_intensity - default_rs.sun_intensity).abs() < 1e-5);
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
        crate::plugins::ensure_builtin_components_registered();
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
        world.spawn_blueprint(
            EntityBlueprint {
                name: "AlignedCam".into(),
                transform: tr,
                ..Default::default()
            }
            .with_comp("camera", &cc),
        );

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
    fn terrain_chunk_incremental_cache_rebakes_only_dirty_chunks_and_raycast_hits() {
        use crate::spatial::raycast_world_sdf;
        use engine_terrain::TerrainGenConfig;

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let tid = world.spawn_blueprint(
            EntityBlueprint {
                name: "ChunkedHill".into(),
                ..Default::default()
            }
            .with_comp(
                "terrain",
                &TerrainComp::new(TerrainGenConfig {
                    grid_x: 33,
                    grid_z: 33,
                    cell_size: 0.20,
                    chunk_size: 16, // 2x2 = 4 chunks
                    amplitude: 1.0,
                    ..Default::default()
                }),
            ),
        );

        let mut assets = AssetServer::new();
        let assembled1 = assemble_scene_instances(&world, &mut assets, None);
        assert!(!assembled1.local_splats.is_empty());
        assert_eq!(assembled1.terrain_trail_bindings.len(), 1);
        assert_eq!(
            assets.bake_count(),
            4,
            "Initial 2x2 terrain must bake exactly 4 chunks"
        );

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

        let hit = raycast_world_sdf(&world, Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y, 20.0);
        assert!(hit.hit);
        assert_eq!(hit.entity_id, Some(tid));
    }

    #[test]
    fn assemble_scene_instances_uses_imported_gltf_materials_and_skin_weights() {
        use engine_anim::{BoneDef, SkeletonComp, SkeletonRig};
        use engine_splat::types::INSTANCE_FLAG_PER_SPLAT_MAT;

        crate::plugins::ensure_builtin_components_registered();

        // Build a minimal 1-triangle GLB with explicit PBR emissive material + JOINTS_0/WEIGHTS_0
        let pos: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let joints: [[u8; 4]; 3] = [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]];
        let weights: [[f32; 4]; 3] = [
            [0.25, 0.75, 0.0, 0.0],
            [0.10, 0.90, 0.0, 0.0],
            [0.05, 0.95, 0.0, 0.0],
        ];
        let indices: [u16; 3] = [0, 1, 2];

        let mut bin = Vec::new();
        let pad4 = |b: &mut Vec<u8>| {
            while !b.len().is_multiple_of(4) {
                b.push(0);
            }
        };
        let push = |b: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
            let off = b.len();
            b.extend_from_slice(bytes);
            let len = bytes.len();
            pad4(b);
            (off, len)
        };
        let mut pos_bytes = Vec::new();
        for p in &pos {
            for f in p {
                pos_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let mut joints_bytes = Vec::new();
        for j in &joints {
            joints_bytes.extend_from_slice(j);
        }
        let mut weights_bytes = Vec::new();
        for w in &weights {
            for f in w {
                weights_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let mut idx_bytes = Vec::new();
        for i in &indices {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }
        let (o0, l0) = push(&mut bin, &pos_bytes);
        let (o1, l1) = push(&mut bin, &joints_bytes);
        let (o2, l2) = push(&mut bin, &weights_bytes);
        let (o3, l3) = push(&mut bin, &idx_bytes);

        let root = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": o0, "byteLength": l0 },
                { "buffer": 0, "byteOffset": o1, "byteLength": l1 },
                { "buffer": 0, "byteOffset": o2, "byteLength": l2 },
                { "buffer": 0, "byteOffset": o3, "byteLength": l3 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4" },
                { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.8, 0.8, 1.0],
                    "metallicFactor": 0.9,
                    "roughnessFactor": 0.2
                },
                "emissiveFactor": [0.0, 1.0, 0.4],
                "extensions": { "KHR_materials_emissive_strength": { "emissiveStrength": 3.0 } }
            }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 },
                    "indices": 3,
                    "material": 0
                }]
            }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });
        let mut json_bytes = serde_json::to_vec(&root).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(0x20);
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let tmp_glb = std::env::temp_dir().join(format!(
            "splax_scene_gltf_skin_{}.glb",
            std::process::id()
        ));
        std::fs::write(&tmp_glb, &glb).unwrap();

        let mut world = GameWorld::new(SceneMeta::default());
        let rig = SkeletonRig {
            bones: vec![
                BoneDef {
                    name: "Root".into(),
                    rest_pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                BoneDef {
                    name: "Arm".into(),
                    parent: Some(0),
                    rest_pos: [10.0, 0.0, 0.0], // Far away so procedural weights would favor bone 0, proving imported weights win!
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let eid = world.spawn_blueprint(
            EntityBlueprint {
                name: "SkinnedMech".into(),
                ..Default::default()
            }
            .with_comp(
                "splat_asset",
                &SplatAssetRefComp {
                    source_uri: Some(tmp_glb.to_string_lossy().into_owned()),
                    ..Default::default()
                },
            )
            .with_comp(
                "skeleton",
                &SkeletonComp {
                    rig,
                    skinned: true,
                    ..Default::default()
                },
            ),
        );

        let mut assets = AssetServer::new();
        let assembled = assemble_scene_instances(&world, &mut assets, None);
        let _ = std::fs::remove_file(&tmp_glb);

        let inst_idx = *assembled.entity_to_instance.get(&eid).unwrap() as usize;
        let inst = assembled.instances[inst_idx];
        assert_ne!(
            inst.entity_id_flags[2] & INSTANCE_FLAG_PER_SPLAT_MAT,
            0,
            "Multi-material glTF instance must auto-enable INSTANCE_FLAG_PER_SPLAT_MAT"
        );
        let mat_base = inst.material_id() as usize;
        assert!(
            assembled.materials.len() >= mat_base + 2,
            "Imported glTF material table must be appended to scene materials"
        );
        assert!(
            (assembled.materials[mat_base + 1].emissive_sss[1] - 3.0).abs() < 1e-2,
            "Imported glTF emissive strength must carry through to scene GPU materials"
        );

        assert_eq!(assembled.skinned_bindings.len(), 1);
        let sb = &assembled.skinned_bindings[0];
        assert_eq!(sb.entity_id, eid);
        assert!(!sb.weights.is_empty());
        // All vertices heavily weighted bone 1 (0.75..0.95) despite bone 1 being at x=10;
        // verify imported JOINTS_0/WEIGHTS_0 took precedence over procedural distance skinning!
        for &(j, w) in &sb.weights {
            let b1_w: f32 = (0..4).filter(|&k| j[k] == 1).map(|k| w[k]).sum();
            assert!(
                b1_w > 0.7,
                "Expected imported glTF bone 1 weight > 0.7, got joints={j:?} weights={w:?}"
            );
        }
    }

    #[test]
    fn collect_scene_lighting_auto_links_video_source_to_rect_light_and_spot_gobo() {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        // 1. RectLightComp + VideoSourceComp on same entity with empty texture_uri -> auto-links `dyn://led_wall`
        world.spawn_blueprint(
            EntityBlueprint {
                name: "StudioLedWall".into(),
                transform: Transform {
                    pos: [0.0, 2.5, -4.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "rect_light",
                &RectLightComp {
                    width: 6.0,
                    height: 3.0,
                    intensity: 8.0,
                    visible_to_camera: true,
                    camera_visibility_scale: 0.45,
                    softbox_vignette: 0.2,
                    ..Default::default()
                },
            )
            .with_comp(
                "video_source",
                &VideoSourceComp {
                    target_slot: "led_wall".into(),
                    ..Default::default()
                },
            ),
        );

        // 2. SpotLightComp with Gobo cookie URI + rotation
        world.spawn_blueprint(
            EntityBlueprint {
                name: "StageGoboSpot".into(),
                transform: Transform {
                    pos: [0.0, 5.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "spot_light",
                &SpotLightComp {
                    intensity: 16.0,
                    cookie_uri: "textures/blinds_gobo.png".into(),
                    cookie_rotation_deg: 45.0,
                    ..Default::default()
                },
            ),
        );

        world.rebuild_children_and_transforms();
        let settings = RenderSettings::default();
        let input = collect_scene_lighting_input(
            &world,
            Vec3::splat(-10.0),
            Vec3::splat(10.0),
            &settings,
        );

        assert_eq!(input.area_lights.len(), 1);
        let al = &input.area_lights[0];
        assert_eq!(al.texture_uri, "dyn://led_wall");
        assert!(al.visible_to_camera);
        assert!((al.camera_visibility_scale - 0.45).abs() < 1e-5);
        assert!((al.softbox_vignette - 0.2).abs() < 1e-5);

        assert_eq!(input.local_lights.len(), 1);
        let sl = &input.local_lights[0];
        assert_eq!(sl.cookie_uri, "textures/blinds_gobo.png");
        assert!((sl.cookie_rotation_deg - 45.0).abs() < 1e-5);
    }

    #[test]
    fn collect_scene_lighting_merges_directional_light_overrides() {
        let mut world = GameWorld::new(SceneMeta::default());
        let sun_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "Sun".into(),
                ..Default::default()
            }
            .with_comp("directional_light", &DirectionalLightComp::default()),
        );
        world.rebuild_children_and_transforms();

        // 1. DirectionalLightComp uses defaults -> RenderSettings.lighting biases & pcss_light_size apply
        let mut settings = RenderSettings::default();
        settings.lighting.shadow_bias = 0.04;
        settings.lighting.shadow_normal_bias = 0.65;
        settings.lighting.pcss_light_size = 0.0;
        let out = collect_scene_lighting_input(&world, Vec3::splat(-50.0), Vec3::splat(50.0), &settings);
        assert!((out.sun_shadow_bias - 0.04).abs() < 1e-6);
        assert!((out.sun_normal_bias - 0.65).abs() < 1e-6);
        assert_eq!(out.pcss_light_size, None);

        // 2. Non-default DirectionalLightComp overrides take priority over RenderSettings.lighting
        let mut world_ovr = GameWorld::new(SceneMeta::default());
        let mut dl_ovr = DirectionalLightComp::default();
        dl_ovr.shadow_bias = 0.08;
        dl_ovr.normal_bias = 1.25;
        dl_ovr.pcss_light_size = Some(0.12);
        let _ = sun_id;
        world_ovr.spawn_blueprint(
            EntityBlueprint {
                name: "SunOverride".into(),
                ..Default::default()
            }
            .with_comp("directional_light", &dl_ovr),
        );
        world_ovr.rebuild_children_and_transforms();

        let out_ovr = collect_scene_lighting_input(
            &world_ovr,
            Vec3::splat(-50.0),
            Vec3::splat(50.0),
            &settings,
        );
        assert!((out_ovr.sun_shadow_bias - 0.08).abs() < 1e-6);
        assert!((out_ovr.sun_normal_bias - 1.25).abs() < 1e-6);
        assert_eq!(out_ovr.pcss_light_size, Some(0.12));
    }

    #[test]
    fn celestial_tags_isolate_gi_and_shadow_bounds() {
        let mut world = GameWorld::new(SceneMeta::default());
        let colony_id = world.spawn_blueprint(EntityBlueprint {
            name: "ColonyDeck".into(),
            tags: vec!["architecture".into()],
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            ..Default::default()
        });
        let moon_id = world.spawn_blueprint(EntityBlueprint {
            name: "MoonHorizon".into(),
            tags: vec!["celestial".into(), "moon".into()],
            transform: Transform {
                pos: [0.0, -400.0, 600.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [10.0, 10.0, 10.0],
            },
            ..Default::default()
        });
        let override_sky_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "ForceGiSky".into(),
                tags: vec!["skybox".into()],
                ..Default::default()
            }
            .with_comp(
                "splat_asset",
                &SplatAssetRefComp {
                    exclude_from_gi: Some(false),
                    exclude_from_shadows: Some(true),
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let colony_inst = build_entity_gpu_instance_with_mat(&world, colony_id, 0, false).unwrap();
        let moon_inst = build_entity_gpu_instance_with_mat(&world, moon_id, 0, false).unwrap();
        let ovr_inst = build_entity_gpu_instance_with_mat(&world, override_sky_id, 0, false).unwrap();

        assert!(!colony_inst.is_no_gi());
        assert!(!colony_inst.is_no_shadow());
        assert!(moon_inst.is_no_gi());
        assert!(moon_inst.is_no_shadow());
        assert!(!ovr_inst.is_no_gi(), "Explicit exclude_from_gi=Some(false) must override tag default");
        assert!(ovr_inst.is_no_shadow());

        // Colony [-50..50] + Moon [-1000..1000]: world GI bounds must ignore Moon!
        let (bmin, bmax) = compute_instances_world_bounds(
            &[colony_inst, moon_inst],
            &[
                (Vec3::splat(-50.0), Vec3::splat(50.0)),
                (Vec3::splat(-100.0), Vec3::splat(100.0)),
            ],
        );
        assert!((bmin - Vec3::splat(-50.0)).length() < 1e-3);
        assert!((bmax - Vec3::splat(50.0)).length() < 1e-3);

        // Edge case: when ALL active instances are NO_GI, bounds fall back cleanly to finite AABB
        let (fb_min, fb_max) = compute_instances_world_bounds(
            &[moon_inst],
            &[(Vec3::splat(-10.0), Vec3::splat(10.0))],
        );
        assert!(fb_min.is_finite() && fb_max.is_finite());
        assert!(fb_max.x > fb_min.x);
    }

    #[test]
    fn skinned_entity_defaults_to_receiver_only_while_emissive_or_override_remains_gi_caster() {
        use engine_anim::{BoneDef, SkeletonComp, SkeletonRig};

        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let rig = SkeletonRig {
            bones: vec![BoneDef {
                name: "Root".into(),
                rest_pos: [0.0, 0.0, 0.0],
                ..Default::default()
            }],
            ..Default::default()
        };
        let skinned_comp = SkeletonComp {
            rig,
            skinned: true,
            ..Default::default()
        };

        let static_wall = world.spawn_blueprint(EntityBlueprint {
            name: "StaticWall".into(),
            ..Default::default()
        });
        let char_auto = world.spawn_blueprint(
            EntityBlueprint {
                name: "StoatAuto".into(),
                ..Default::default()
            }
            .with_comp("skeleton", &skinned_comp)
            .with_comp("splat_asset", &SplatAssetRefComp::default()),
        );
        let char_emissive = world.spawn_blueprint(
            EntityBlueprint {
                name: "GlowingStoat".into(),
                ..Default::default()
            }
            .with_comp("skeleton", &skinned_comp)
            .with_comp(
                "material",
                &PixelMaterialComp {
                    emissive_color: [1.0, 0.8, 0.4],
                    emissive_intensity: 2.0,
                    ..Default::default()
                },
            ),
        );
        let char_force_caster = world.spawn_blueprint(
            EntityBlueprint {
                name: "BossForceGi".into(),
                ..Default::default()
            }
            .with_comp("skeleton", &skinned_comp)
            .with_comp(
                "splat_asset",
                &SplatAssetRefComp {
                    exclude_from_gi: Some(false),
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let wall_inst = build_entity_gpu_instance_with_mat(&world, static_wall, 0, false).unwrap();
        let auto_inst = build_entity_gpu_instance_with_mat(&world, char_auto, 0, false).unwrap();
        let em_inst = build_entity_gpu_instance_with_mat(&world, char_emissive, 0, false).unwrap();
        let force_inst = build_entity_gpu_instance_with_mat(&world, char_force_caster, 0, false).unwrap();

        assert!(!wall_inst.is_no_gi());
        assert!(!wall_inst.is_no_shadow());
        assert!(!wall_inst.is_dynamic_surface());

        assert!(auto_inst.is_no_gi(), "non-emissive skinned character must default to GI ReceiverOnly");
        assert!(!auto_inst.is_no_shadow(), "skinned character must still cast direct shadows");
        assert!(auto_inst.is_dynamic_surface(), "skinned character must carry DYNAMIC_SURFACE");

        assert!(!em_inst.is_no_gi(), "emissive skinned character must remain a GI caster");
        assert!(em_inst.is_dynamic_surface());

        assert!(!force_inst.is_no_gi(), "explicit exclude_from_gi=Some(false) must override skinned default");
        assert!(force_inst.is_dynamic_surface());
    }
}
