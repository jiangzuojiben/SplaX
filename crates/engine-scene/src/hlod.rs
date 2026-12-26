//! Scene-Level Splat-Native HLOD (Hierarchical Level of Detail) Baker, Manifest & Runtime Bindings.
//!
//! Leverages SplaX's unified 64-byte `SplatGpu` representation to merge groups of spatially adjacent
//! static entities into compact cell-local `.spxg2` proxy assets using existing KD-Split,
//! Boundary-Aware Importance, Moment-Matched Gaussian Mixture Merging, and Toksvig roughness inflation.
//!
//! Architecture:
//! - Offline / Editor baker (`build_scene_hlod`): partitions eligible static entities into XZ cells
//!   for multi-tier HLOD layers (`HLOD0` = 64m / 120m switch, `HLOD1` = 256m / 350m switch), skips
//!   unchanged cells via deterministic `content_hash`, bakes GStex average PBR/color into splats,
//!   and emits `<out_dir>/manifest.hlod.ron` + `hlod<tier>_<cx>_<cz>.spxg2`.
//! - Runtime integration: `assemble_scene_instances_with_hlod` mounts proxy `GpuInstance`s with
//!   `INST_CULL_FLAG_HLOD_PROXY` and tags covered source entities with `INST_CULL_FLAG_HLOD_SOURCE`
//!   so `instance_cull.wgsl` performs zero-CPU, per-viewport isolated HLOD switching.
//! - Play-mode Break-out: `HlodRuntimeCellBinding` allows `EngineHost` to disable a cell's proxy
//!   and restore its source entities in O(1) if any member moves, mutates, or destructs during Play.

use crate::scene_doc::{
    AssembledInstanceLodSpec, AssembledScene, TRANSIENT_HLOD_PROXY_TAG, assemble_scene_instances,
    resolve_entity_gi_shadow_exclusions,
};
use engine_anim::SkeletonComp;
use engine_assets::asset_server::AssetServer;
use engine_assets::codecs::AssetImportOptions;
use engine_assets::spxg_v2::encode_spxg_v2_from_world;
use engine_ecs::components::{
    ClothSheetComp, DynamicSplatComp, EntityId, GlobalTransform, HlodMemberComp, MpmBodyComp,
    ParticleVolumeComp, SplatAssetRefComp, Tags,
};
use engine_ecs::world::GameWorld;
use engine_splat::chunk_lod::{
    CHUNK_LOD_SIZE, ChunkLodConfig, build_boundary_aware_chunk_lod_with_pbr,
    moment_match_merge_with_pbr,
};
use engine_splat::components::{PixelMaterialComp, SemanticMotionComp, ShadingModel};
use engine_splat::types::{
    GpuInstance, GstexInstanceMetaGpu, INSTANCE_FLAG_ACTIVE, INSTANCE_FLAG_HAS_PBR_SIDEBAND,
    INSTANCE_FLAG_NO_GI, INSTANCE_FLAG_NO_SHADOW, INSTANCE_FLAG_OCT12_NORMALS,
    INSTANCE_FLAG_PER_SPLAT_MAT, MaterialGpu, PbrInstanceMetaGpu, ShInstanceMetaGpu, SplatGpu,
    SplatPbrData, WorldBuffer, compute_bounds, morton_code_3d, pack_kind_footprint_mat,
    pack_rgb_ramp, unpack_kind_footprint_mat, unpack_rgb_ramp,
};
use engine_terrain::TerrainComp;
use engine_vfs::Vfs;
use engine_water::WaterBodyComp;
use glam::{Mat4, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

pub const HLOD_MANIFEST_SCHEMA_VERSION: u32 = 1;
/// Must match `engine_gpu::splat_pool::INST_CULL_FLAG_HLOD_PROXY`.
pub const HLOD_ROLE_FLAG_PROXY: u32 = 1 << 5;
/// Must match `engine_gpu::splat_pool::INST_CULL_FLAG_HLOD_SOURCE`.
pub const HLOD_ROLE_FLAG_SOURCE: u32 = 1 << 6;

fn default_hlod_schema_version() -> u32 {
    HLOD_MANIFEST_SCHEMA_VERSION
}
fn default_true() -> bool {
    true
}
fn default_min_entities_per_cell() -> usize {
    2
}

/// Configuration for one HLOD spatial aggregation layer (e.g. HLOD0 = 64m, HLOD1 = 256m).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HlodLayerConfig {
    pub name: String,
    /// HLOD tier (`1` = HLOD0, `2` = HLOD1, `3` = HLOD2+).
    pub tier: u8,
    /// XZ world cell size in meters.
    pub cell_size: f32,
    /// Distance in meters beyond which this HLOD layer replaces finer geometry.
    pub switch_distance: f32,
    /// Cross-fade transition width in meters (0.0 = hard cut).
    #[serde(default)]
    pub fade_width: f32,
    /// Target maximum splats per baked cell proxy (`256..=65536`).
    pub target_splats_per_cell: u32,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    #[serde(default = "default_true")]
    pub contribute_gi: bool,
}

impl HlodLayerConfig {
    pub fn default_hlod0() -> Self {
        Self {
            name: "hlod0".to_string(),
            tier: 1,
            cell_size: 64.0,
            switch_distance: 120.0,
            fade_width: 12.0,
            target_splats_per_cell: 12_288,
            cast_shadows: true,
            contribute_gi: true,
        }
    }

    pub fn default_hlod1() -> Self {
        Self {
            name: "hlod1".to_string(),
            tier: 2,
            cell_size: 256.0,
            switch_distance: 350.0,
            fade_width: 24.0,
            target_splats_per_cell: 6_144,
            cast_shadows: false,
            contribute_gi: false,
        }
    }
}

/// Parameters controlling offline/editor HLOD generation (`build_scene_hlod`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HlodBuildConfig {
    pub layers: Vec<HlodLayerConfig>,
    #[serde(default = "default_min_entities_per_cell")]
    pub min_entities_per_cell: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bake_resolution: Option<f32>,
    /// Skip re-baking cells whose `content_hash` matches an existing manifest & file on disk.
    #[serde(default = "default_true")]
    pub incremental: bool,
    /// Optional post-bake differentiable refinement iteration count hashed into incremental cache keys.
    #[serde(default)]
    pub refine_iters: u32,
}

impl Default for HlodBuildConfig {
    fn default() -> Self {
        Self {
            layers: vec![HlodLayerConfig::default_hlod0(), HlodLayerConfig::default_hlod1()],
            min_entities_per_cell: default_min_entities_per_cell(),
            bake_resolution: None,
            incremental: true,
            refine_iters: 0,
        }
    }
}

/// Persisted metadata for one baked HLOD proxy cell inside `HlodManifest`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HlodCellEntry {
    pub cell_id: String,
    pub tier: u8,
    pub cell_coord: [i32; 2],
    /// Cell-local origin in world space (proxy splats are stored relative to this origin).
    pub origin: [f32; 3],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub min_distance: f32,
    pub max_distance: f32,
    #[serde(default)]
    pub fade_width: f32,
    pub proxy_uri: String,
    #[serde(default)]
    pub source_entity_ids: Vec<EntityId>,
    pub splat_count: u32,
    #[serde(default = "default_true")]
    pub cast_shadows: bool,
    #[serde(default = "default_true")]
    pub contribute_gi: bool,
    #[serde(default)]
    pub content_hash: u64,
}

/// Independent scene HLOD manifest (`res://hlod/<scene>/manifest.hlod.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HlodManifest {
    #[serde(default = "default_hlod_schema_version")]
    pub schema_version: u32,
    pub scene_name: String,
    #[serde(default)]
    pub layers: Vec<HlodLayerConfig>,
    #[serde(default)]
    pub cells: Vec<HlodCellEntry>,
}

impl HlodManifest {
    pub fn to_ron_pretty(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize HlodManifest RON: {e}"))
    }

    pub fn from_ron_str(raw: &str) -> Result<Self, String> {
        ron::from_str(raw).map_err(|e| format!("Failed to parse HlodManifest RON: {e}"))
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create HLOD manifest dir '{}': {e}", parent.display()))?;
        }
        let body = self.to_ron_pretty()?;
        std::fs::write(path, body)
            .map_err(|e| format!("Failed to write HLOD manifest '{}': {e}", path.display()))
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read HLOD manifest '{}': {e}", path.display()))?;
        Self::from_ron_str(&raw)
    }

    pub fn load_from_vfs(vfs: &dyn Vfs, uri: &str) -> Result<Self, String> {
        let bytes = vfs
            .read_res_bytes(uri)
            .map_err(|e| format!("Failed to read HLOD manifest '{uri}' from VFS: {e}"))?;
        let raw = std::str::from_utf8(&bytes)
            .map_err(|e| format!("HLOD manifest '{uri}' is not valid UTF-8: {e}"))?;
        Self::from_ron_str(raw)
    }
}

#[inline]
fn material_dedup_key(mat: &MaterialGpu) -> [u32; 16] {
    [
        mat.base_color_opacity[0].to_bits(),
        mat.base_color_opacity[1].to_bits(),
        mat.base_color_opacity[2].to_bits(),
        mat.base_color_opacity[3].to_bits(),
        mat.pbr_params[0].to_bits(),
        mat.pbr_params[1].to_bits(),
        mat.pbr_params[2].to_bits(),
        mat.pbr_params[3].to_bits(),
        mat.emissive_sss[0].to_bits(),
        mat.emissive_sss[1].to_bits(),
        mat.emissive_sss[2].to_bits(),
        mat.emissive_sss[3].to_bits(),
        mat.packed_ext[0],
        mat.packed_ext[1],
        mat.packed_ext[2],
        mat.packed_ext[3],
    ]
}

/// Summary report emitted by `build_scene_hlod`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HlodBuildReport {
    pub manifest_uri: String,
    pub eligible_entities: usize,
    pub cells_built: usize,
    pub cells_reused_incremental: usize,
    pub total_source_splats: u64,
    pub total_proxy_splats: u64,
    pub compression_ratio: f32,
    pub layer_cell_counts: Vec<(String, usize)>,
    /// Cell IDs freshly written during this build (excludes incrementally reused cache hits).
    #[serde(default)]
    pub built_cell_ids: Vec<String>,
}

/// Runtime binding linking one HLOD proxy GPU instance back to its covered source entities
/// so `EngineHost` can perform O(1) Break-out if any member moves or destructs during Play.
#[derive(Clone, Debug)]
pub struct HlodRuntimeCellBinding {
    pub cell_id: String,
    pub tier: u8,
    pub proxy_instance_idx: u32,
    pub source_entity_ids: Vec<EntityId>,
    pub source_instance_indices: Vec<u32>,
}

/// Determine whether an entity is eligible for static HLOD clustering.
pub fn is_entity_hlod_eligible(world: &GameWorld, id: EntityId) -> bool {
    if !world.is_effective_active(id) {
        return false;
    }
    let Some(e) = world.hecs_entity(id) else {
        return false;
    };
    if let Ok(tags) = world.ecs.get::<&Tags>(e) {
        if tags.0.iter().any(|t| t == TRANSIENT_HLOD_PROXY_TAG) {
            return false;
        }
    }
    if let Ok(member) = world.ecs.get::<&HlodMemberComp>(e) {
        if !member.include_in_hlod {
            return false;
        }
    }
    // Exclude dynamic, physics, skinned, water, terrain, cloth, particle, and volumetric entities.
    if world.ecs.get::<&MpmBodyComp>(e).is_ok()
        || world.ecs.get::<&SkeletonComp>(e).is_ok()
        || world.ecs.get::<&SemanticMotionComp>(e).is_ok()
        || world.ecs.get::<&DynamicSplatComp>(e).is_ok()
        || world.ecs.get::<&WaterBodyComp>(e).is_ok()
        || world.ecs.get::<&TerrainComp>(e).is_ok()
        || world.ecs.get::<&ClothSheetComp>(e).is_ok()
        || world.ecs.get::<&ParticleVolumeComp>(e).is_ok()
    {
        return false;
    }
    if let Ok(mat) = world.ecs.get::<&PixelMaterialComp>(e) {
        if mat.shading_model == ShadingModel::VolumetricMedia {
            return false;
        }
    }
    let (excl_gi, excl_sh) = resolve_entity_gi_shadow_exclusions(world, id);
    if excl_gi && excl_sh {
        // Skybox / celestial backdrops should not be merged into world HLOD cells.
        return false;
    }
    true
}

/// Coarsen an arbitrary world-space splat + PBR slice down to `<= target_splats` using:
/// 1. SuGaR binary-entropy opacity sharpening + InstantGS O(N) multi-view transmittance/sensitivity
///    evidence pre-pruning (eliminating occluded interior clutter & faint floaters before merging!),
/// 2. 3D Morton spatial grouping + exact Moment-Matched Gaussian Mixture merge + Toksvig roughness inflation.
pub fn coarsen_splats_to_budget(
    mut splats: Vec<SplatGpu>,
    mut pbr: Vec<u32>,
    target_splats: usize,
    oct12_normals: bool,
) -> (Vec<SplatGpu>, Vec<u32>) {
    let target = target_splats.max(CHUNK_LOD_SIZE);
    let mut has_pbr = pbr.len() == splats.len();
    engine_splat::prune_refine::sharpen_splat_opacities_entropy(&mut splats, 0.60);
    if splats.len() <= target {
        return (splats, pbr);
    }
    // Pre-prune deep occluded interior splats & low-sensitivity floaters down to `2 * target`
    // in O(N) via 11+11+10-bit radix-select so exterior facades aren't diluted by hidden interior rooms!
    let pre_prune_cap = target.saturating_mul(2);
    if splats.len() > pre_prune_cap {
        let keep = engine_splat::prune_refine::prune_indices_evidence_guided(
            &splats,
            pre_prune_cap,
            &engine_splat::prune_refine::PruneConfig {
                entropy_opacity_sharpen: false,
                ..Default::default()
            },
        );
        if has_pbr {
            pbr = keep.iter().map(|&i| pbr[i]).collect();
        }
        splats = keep.into_iter().map(|i| splats[i]).collect();
        has_pbr = pbr.len() == splats.len();
    }
    let (bmin, bmax) = compute_bounds(&splats);
    let ext = (bmax - bmin).max(Vec3::splat(1e-4));
    let inv = Vec3::new(1023.0 / ext.x, 1023.0 / ext.y, 1023.0 / ext.z);
    let mut keyed: Vec<(u32, usize)> = splats
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let p = s.position();
            let qx = if p.x.is_finite() { ((p.x - bmin.x) * inv.x).clamp(0.0, 1023.0) as u32 } else { 0 };
            let qy = if p.y.is_finite() { ((p.y - bmin.y) * inv.y).clamp(0.0, 1023.0) as u32 } else { 0 };
            let qz = if p.z.is_finite() { ((p.z - bmin.z) * inv.z).clamp(0.0, 1023.0) as u32 } else { 0 };
            (morton_code_3d(qx, qy, qz), i)
        })
        .collect();
    keyed.sort_unstable_by_key(|&(code, i)| (code, i));

    let sorted_splats: Vec<SplatGpu> = keyed.iter().map(|&(_, i)| splats[i]).collect();
    let sorted_pbr: Vec<u32> = if has_pbr {
        keyed.iter().map(|&(_, i)| pbr[i]).collect()
    } else {
        Vec::new()
    };
    splats.clear();
    pbr.clear();

    let n = sorted_splats.len();
    let mut out_splats = Vec::with_capacity(target);
    let mut out_pbr = Vec::with_capacity(if has_pbr { target } else { 0 });
    for b in 0..target {
        let lo = (b * n) / target;
        let hi = ((b + 1) * n) / target;
        if lo < hi {
            let pbr_slice = if has_pbr { Some(&sorted_pbr[lo..hi]) } else { None };
            let (ms, mp) = moment_match_merge_with_pbr(
                &sorted_splats[lo..hi],
                pbr_slice,
                oct12_normals,
                0.5,
            );
            out_splats.push(ms);
            if has_pbr {
                out_pbr.push(mp);
            }
        }
    }
    (out_splats, out_pbr)
}

const HLOD_REFINE_ALGO_VERSION: u32 = 2;

fn compute_cell_content_hash(
    world: &GameWorld,
    eids: &[EntityId],
    layer: &HlodLayerConfig,
    refine_iters: u32,
) -> u64 {
    let mut h = DefaultHasher::new();
    layer.tier.hash(&mut h);
    layer.cell_size.to_bits().hash(&mut h);
    layer.target_splats_per_cell.hash(&mut h);
    refine_iters.hash(&mut h);
    if refine_iters > 0 {
        HLOD_REFINE_ALGO_VERSION.hash(&mut h);
    }
    for &eid in eids {
        eid.0.hash(&mut h);
        if let Some(e) = world.hecs_entity(eid) {
            if let Ok(gt) = world.ecs.get::<&GlobalTransform>(e) {
                for v in gt.0.to_cols_array() {
                    v.to_bits().hash(&mut h);
                }
            }
            if let Ok(aref) = world.ecs.get::<&SplatAssetRefComp>(e) {
                aref.source_uri.hash(&mut h);
            }
            if let Ok(mat) = world.ecs.get::<&PixelMaterialComp>(e) {
                mat.color.hash(&mut h);
                mat.roughness.to_bits().hash(&mut h);
                mat.metallic.to_bits().hash(&mut h);
            }
        }
    }
    h.finish()
}

/// Offline / Editor Splat-Native HLOD Baker:
/// Aggregates eligible static entities into spatial XZ cells across configured HLOD layers,
/// bakes each cell to an `.spxg2` proxy under `out_dir`, and writes `manifest.hlod.ron`.
pub fn build_scene_hlod(
    world: &GameWorld,
    assets: &mut AssetServer,
    out_dir: &Path,
    uri_prefix: &str,
    config: &HlodBuildConfig,
) -> Result<(HlodManifest, HlodBuildReport), String> {
    if config.layers.is_empty() {
        return Err("HlodBuildConfig must define at least one HLOD layer".to_string());
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create HLOD output dir '{}': {e}", out_dir.display()))?;

    let prefix_trimmed = uri_prefix.trim_end_matches('/');
    let manifest_path = out_dir.join("manifest.hlod.ron");
    let prev_cells: HashMap<String, HlodCellEntry> = if config.incremental {
        HlodManifest::load_from_path(&manifest_path)
            .ok()
            .map(|m| m.cells.into_iter().map(|c| (c.cell_id.clone(), c)).collect())
            .unwrap_or_default()
    } else {
        HashMap::new()
    };

    let assembled = assemble_scene_instances(world, assets, config.bake_resolution);

    // Group assembled splats + optional PBR words by instance_idx.
    let mut inst_splats: HashMap<u32, Vec<(SplatGpu, u32)>> = HashMap::new();
    for (si, (&sp, &iid)) in assembled
        .local_splats
        .iter()
        .zip(assembled.splat_instance_ids.iter())
        .enumerate()
    {
        let mut pbr_w = 0u32;
        if let Some(pm) = assembled.pbr_instance_meta.get(iid as usize) {
            if (pm.flags & 1) != 0 && (si as u32) >= pm.base_splat {
                let li = (si as u32 - pm.base_splat) as usize;
                if li < pm.splat_count as usize {
                    pbr_w = assembled
                        .pbr_sideband_u32
                        .get(pm.word_offset as usize + li)
                        .copied()
                        .unwrap_or(0);
                }
            }
        }
        inst_splats.entry(iid).or_default().push((sp, pbr_w));
    }

    // Collect eligible entities with world centers & instance indices.
    let mut eligible: Vec<(EntityId, u32, Vec3)> = Vec::new();
    for &eid in world.entity_ids() {
        if !is_entity_hlod_eligible(world, eid) {
            continue;
        }
        let Some(&inst_idx) = assembled.entity_to_instance.get(&eid) else {
            continue;
        };
        if inst_splats.get(&inst_idx).is_none_or(|v| v.is_empty()) {
            continue;
        }
        let Some(inst) = assembled.instances.get(inst_idx as usize) else {
            continue;
        };
        let (lmin, lmax) = assembled
            .instance_local_bounds
            .get(inst_idx as usize)
            .copied()
            .unwrap_or((Vec3::ZERO, Vec3::ZERO));
        let model = Mat4::from_cols_array_2d(&inst.model);
        let center_w = model.transform_point3(0.5 * (lmin + lmax));
        eligible.push((eid, inst_idx, center_w));
    }

    let mut layers = config.layers.clone();
    layers.sort_by_key(|l| l.tier);
    let hlod0_cfg = &layers[0];
    let cell_size0 = hlod0_cfg.cell_size.max(4.0);

    // Partition eligible entities into Layer 0 XZ cells.
    let mut cell_map0: BTreeMap<[i32; 2], Vec<(EntityId, u32)>> = BTreeMap::new();
    for &(eid, inst_idx, center_w) in &eligible {
        let coord = world
            .hecs_entity(eid)
            .and_then(|e| world.ecs.get::<&HlodMemberComp>(e).ok().and_then(|m| m.cell_override))
            .unwrap_or_else(|| {
                [
                    (center_w.x / cell_size0).floor() as i32,
                    (center_w.z / cell_size0).floor() as i32,
                ]
            });
        cell_map0.entry(coord).or_default().push((eid, inst_idx));
    }

    let mut manifest_cells: Vec<HlodCellEntry> = Vec::new();
    let mut built_cell_ids: Vec<String> = Vec::new();
    let mut cells_built = 0usize;
    let mut cells_reused = 0usize;
    let mut total_source_splats = 0u64;
    let mut total_proxy_splats = 0u64;
    let mut layer_counts: Vec<(String, usize)> = Vec::new();

    // Keep baked HLOD0 world-space splats in memory so HLOD1+ can merge directly without re-reading disk.
    struct BuiltProxyData {
        origin: Vec3,
        splats: Vec<SplatGpu>,
        pbr: Vec<u32>,
        materials: Vec<MaterialGpu>,
        oct12: bool,
        source_ids: Vec<EntityId>,
    }
    let mut prev_tier_proxies: Vec<([i32; 2], BuiltProxyData)> = Vec::new();

    let next_layer_dist = layers.get(1).map(|l| l.switch_distance).unwrap_or(1e30);
    let mut hlod0_count = 0usize;

    for (coord, members) in cell_map0 {
        if members.len() < config.min_entities_per_cell.max(1) {
            continue;
        }
        let mut eids: Vec<EntityId> = members.iter().map(|&(eid, _)| eid).collect();
        eids.sort_by_key(|id| id.0);
        let cell_id = format!("{}_{}_{}", hlod0_cfg.name, coord[0], coord[1]);
        let proxy_file = format!("{cell_id}.spxg2");
        let proxy_path = out_dir.join(&proxy_file);
        let proxy_uri = format!("{prefix_trimmed}/{proxy_file}");
        let content_hash = compute_cell_content_hash(world, &eids, hlod0_cfg, config.refine_iters);

        // Gather all member splats in world space first to compute exact origin & bounds.
        let mut world_splats: Vec<SplatGpu> = Vec::new();
        let mut world_pbr: Vec<u32> = Vec::new();
        let mut cell_materials: Vec<MaterialGpu> = vec![MaterialGpu::default()];
        let mut mat_dedup: HashMap<[u32; 16], u16> = HashMap::new();
        let mut any_pbr = false;
        let mut all_oct12 = true;

        for &(_eid, inst_idx) in &members {
            let inst = assembled.instances[inst_idx as usize];
            let model = Mat4::from_cols_array_2d(&inst.model);
            let is_world_live = (inst.entity_id_flags[2] & engine_splat::types::INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0;
            let inst_oct12 = (inst.entity_id_flags[2] & INSTANCE_FLAG_OCT12_NORMALS) != 0;
            if !inst_oct12 {
                all_oct12 = false;
            }
            let per_splat_mat = (inst.entity_id_flags[2] & INSTANCE_FLAG_PER_SPLAT_MAT) != 0;
            let base_mat = inst.entity_id_flags[3];
            let Some(list) = inst_splats.get(&inst_idx) else {
                continue;
            };
            total_source_splats += list.len() as u64;

            for &(sp, pbr_w) in list {
                let mut ws = if is_world_live {
                    sp
                } else {
                    sp.transformed_ex(model, inst_oct12)
                };
                // Remap material slot into cell-local palette (<= 2048 slots)
                let (kind_id, fp, seed, local_slot) = unpack_kind_footprint_mat(ws.cov1_kind[3]);
                let src_mat_idx = if per_splat_mat {
                    base_mat.saturating_add(local_slot as u32)
                } else {
                    base_mat
                };
                let mat = assembled
                    .materials
                    .get(src_mat_idx as usize)
                    .copied()
                    .unwrap_or_default();
                let mat_bytes = material_dedup_key(&mat);
                let new_slot = if let Some(&s) = mat_dedup.get(&mat_bytes) {
                    s
                } else if cell_materials.len() < 2048 {
                    let s = cell_materials.len() as u16;
                    cell_materials.push(mat);
                    mat_dedup.insert(mat_bytes, s);
                    s
                } else {
                    0u16
                };
                ws.cov1_kind[3] = pack_kind_footprint_mat(kind_id, fp, seed, new_slot);
                // If instance has tint override, bake tint directly into splat RGB for standalone proxy!
                if (inst.entity_id_flags[2] & engine_splat::types::INSTANCE_FLAG_TINT_OVERRIDE) != 0 {
                    let (_, ramp) = unpack_rgb_ramp(ws.cov0_color[3]);
                    let lin_to_srgb = |c: f32| -> u8 {
                        let x = c.clamp(0.0, 1.0);
                        let s = if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
                        (s * 255.0).round().clamp(0.0, 255.0) as u8
                    };
                    let rgb = [
                        lin_to_srgb(inst.tint_material[0]),
                        lin_to_srgb(inst.tint_material[1]),
                        lin_to_srgb(inst.tint_material[2]),
                    ];
                    ws.cov0_color[3] = pack_rgb_ramp(rgb, ramp);
                }
                if pbr_w != 0 {
                    any_pbr = true;
                }
                world_splats.push(ws);
                world_pbr.push(pbr_w);
            }
        }
        if world_splats.is_empty() {
            continue;
        }
        let (wmin, wmax) = compute_bounds(&world_splats);
        let origin = 0.5 * (wmin + wmax);
        let inv_origin = Mat4::from_translation(-origin);
        for s in &mut world_splats {
            s.pos_density[0] -= origin.x;
            s.pos_density[1] -= origin.y;
            s.pos_density[2] -= origin.z;
        }
        let _ = inv_origin;

        // Incremental reuse if hash matches and file exists!
        if let Some(prev) = prev_cells.get(&cell_id) {
            if prev.content_hash == content_hash && proxy_path.exists() {
                let mut reused = prev.clone();
                reused.min_distance = hlod0_cfg.switch_distance;
                reused.max_distance = next_layer_dist;
                reused.fade_width = hlod0_cfg.fade_width;
                reused.proxy_uri = proxy_uri;
                total_proxy_splats += reused.splat_count as u64;
                manifest_cells.push(reused);
                cells_reused += 1;
                hlod0_count += 1;
                if layers.len() > 1 {
                    let (coarse_s, coarse_p) = coarsen_splats_to_budget(
                        world_splats,
                        if any_pbr { world_pbr } else { Vec::new() },
                        hlod0_cfg.target_splats_per_cell as usize,
                        all_oct12,
                    );
                    prev_tier_proxies.push((
                        coord,
                        BuiltProxyData {
                            origin,
                            splats: coarse_s,
                            pbr: coarse_p,
                            materials: cell_materials,
                            oct12: all_oct12,
                            source_ids: eids,
                        },
                    ));
                }
                continue;
            }
        }

        let (coarse_splats, coarse_pbr) = coarsen_splats_to_budget(
            world_splats,
            if any_pbr { world_pbr } else { Vec::new() },
            hlod0_cfg.target_splats_per_cell as usize,
            all_oct12,
        );
        let mut wb = WorldBuffer::from_splats(cell_id.clone(), coarse_splats.clone());
        wb.materials = cell_materials.clone();
        wb.oct12_normals = all_oct12;
        if coarse_pbr.len() == coarse_splats.len() && !coarse_pbr.is_empty() {
            wb.pbr = SplatPbrData { packed_u32: coarse_pbr.clone() };
        }
        let (bytes, stats) = encode_spxg_v2_from_world(&wb, ChunkLodConfig::default())?;
        std::fs::write(&proxy_path, &bytes)
            .map_err(|e| format!("Failed to write HLOD proxy '{}': {e}", proxy_path.display()))?;

        total_proxy_splats += stats.leaf_splat_count as u64;
        built_cell_ids.push(cell_id.clone());
        manifest_cells.push(HlodCellEntry {
            cell_id,
            tier: hlod0_cfg.tier,
            cell_coord: coord,
            origin: origin.to_array(),
            aabb_min: wmin.to_array(),
            aabb_max: wmax.to_array(),
            min_distance: hlod0_cfg.switch_distance,
            max_distance: next_layer_dist,
            fade_width: hlod0_cfg.fade_width,
            proxy_uri,
            source_entity_ids: eids.clone(),
            splat_count: stats.leaf_splat_count,
            cast_shadows: hlod0_cfg.cast_shadows,
            contribute_gi: hlod0_cfg.contribute_gi,
            content_hash,
        });
        cells_built += 1;
        hlod0_count += 1;

        if layers.len() > 1 {
            prev_tier_proxies.push((
                coord,
                BuiltProxyData {
                    origin,
                    splats: coarse_splats,
                    pbr: coarse_pbr,
                    materials: cell_materials,
                    oct12: all_oct12,
                    source_ids: eids,
                },
            ));
        }
    }
    layer_counts.push((hlod0_cfg.name.clone(), hlod0_count));

    // Higher HLOD tiers (HLOD1, HLOD2, ...): spatially merge previous tier proxies!
    for li in 1..layers.len() {
        let layer_cfg = &layers[li];
        let csize = layer_cfg.cell_size.max(cell_size0);
        let next_dist = layers.get(li + 1).map(|l| l.switch_distance).unwrap_or(1e30);
        let mut grouped: BTreeMap<[i32; 2], Vec<BuiltProxyData>> = BTreeMap::new();
        for (_old_coord, data) in prev_tier_proxies.drain(..) {
            let nc = [
                (data.origin.x / csize).floor() as i32,
                (data.origin.z / csize).floor() as i32,
            ];
            grouped.entry(nc).or_default().push(data);
        }
        let mut this_layer_cnt = 0usize;
        let mut next_tier_proxies = Vec::new();
        for (nc, group) in grouped {
            let mut all_world_splats = Vec::new();
            let mut all_pbr = Vec::new();
            let mut all_sources = Vec::new();
            let mut any_pbr = false;
            let mut all_oct12 = true;
            let mut cell_mats = vec![MaterialGpu::default()];
            let mut mat_dedup: HashMap<[u32; 16], u16> = HashMap::new();
            for item in group {
                if !item.oct12 {
                    all_oct12 = false;
                }
                all_sources.extend_from_slice(&item.source_ids);
                let item_has_pbr = item.pbr.len() == item.splats.len();
                for (si, mut s) in item.splats.into_iter().enumerate() {
                    s.pos_density[0] += item.origin.x;
                    s.pos_density[1] += item.origin.y;
                    s.pos_density[2] += item.origin.z;
                    let (kind_id, fp, seed, local_slot) = unpack_kind_footprint_mat(s.cov1_kind[3]);
                    let mat = item
                        .materials
                        .get(local_slot as usize)
                        .copied()
                        .unwrap_or_default();
                    let mat_bytes = material_dedup_key(&mat);
                    let new_slot = if let Some(&slot) = mat_dedup.get(&mat_bytes) {
                        slot
                    } else if cell_mats.len() < 2048 {
                        let slot = cell_mats.len() as u16;
                        cell_mats.push(mat);
                        mat_dedup.insert(mat_bytes, slot);
                        slot
                    } else {
                        0u16
                    };
                    s.cov1_kind[3] = pack_kind_footprint_mat(kind_id, fp, seed, new_slot);
                    all_world_splats.push(s);
                    let pw = if item_has_pbr { item.pbr[si] } else { 0 };
                    if pw != 0 {
                        any_pbr = true;
                    }
                    all_pbr.push(pw);
                }
            }
            if all_world_splats.is_empty() {
                continue;
            }
            all_sources.sort_by_key(|id| id.0);
            all_sources.dedup();
            let (wmin, wmax) = compute_bounds(&all_world_splats);
            let origin = 0.5 * (wmin + wmax);
            for s in &mut all_world_splats {
                s.pos_density[0] -= origin.x;
                s.pos_density[1] -= origin.y;
                s.pos_density[2] -= origin.z;
            }
            let (coarse_splats, coarse_pbr) = coarsen_splats_to_budget(
                all_world_splats,
                if any_pbr { all_pbr } else { Vec::new() },
                layer_cfg.target_splats_per_cell as usize,
                all_oct12,
            );
            let cell_id = format!("{}_{}_{}", layer_cfg.name, nc[0], nc[1]);
            let proxy_file = format!("{cell_id}.spxg2");
            let proxy_path = out_dir.join(&proxy_file);
            let proxy_uri = format!("{prefix_trimmed}/{proxy_file}");
            let content_hash = compute_cell_content_hash(world, &all_sources, layer_cfg, config.refine_iters);

            let mut wb = WorldBuffer::from_splats(cell_id.clone(), coarse_splats.clone());
            wb.materials = cell_mats.clone();
            wb.oct12_normals = all_oct12;
            if coarse_pbr.len() == coarse_splats.len() && !coarse_pbr.is_empty() {
                wb.pbr = SplatPbrData { packed_u32: coarse_pbr.clone() };
            }
            // Build single-level compact tree for far HLOD proxy to keep VRAM minimal
            let _tree_check = build_boundary_aware_chunk_lod_with_pbr;
            let (bytes, stats) = encode_spxg_v2_from_world(
                &wb,
                ChunkLodConfig {
                    max_levels: 1,
                    ..ChunkLodConfig::default()
                },
            )?;
            std::fs::write(&proxy_path, &bytes)
                .map_err(|e| format!("Failed to write HLOD proxy '{}': {e}", proxy_path.display()))?;
            total_proxy_splats += stats.leaf_splat_count as u64;
            built_cell_ids.push(cell_id.clone());
            manifest_cells.push(HlodCellEntry {
                cell_id,
                tier: layer_cfg.tier,
                cell_coord: nc,
                origin: origin.to_array(),
                aabb_min: wmin.to_array(),
                aabb_max: wmax.to_array(),
                min_distance: layer_cfg.switch_distance,
                max_distance: next_dist,
                fade_width: layer_cfg.fade_width,
                proxy_uri,
                source_entity_ids: all_sources.clone(),
                splat_count: stats.leaf_splat_count,
                cast_shadows: layer_cfg.cast_shadows,
                contribute_gi: layer_cfg.contribute_gi,
                content_hash,
            });
            cells_built += 1;
            this_layer_cnt += 1;
            if li + 1 < layers.len() {
                next_tier_proxies.push((
                    nc,
                    BuiltProxyData {
                        origin,
                        splats: coarse_splats,
                        pbr: coarse_pbr,
                        materials: cell_mats,
                        oct12: all_oct12,
                        source_ids: all_sources,
                    },
                ));
            }
        }
        layer_counts.push((layer_cfg.name.clone(), this_layer_cnt));
        prev_tier_proxies = next_tier_proxies;
    }

    let manifest = HlodManifest {
        schema_version: HLOD_MANIFEST_SCHEMA_VERSION,
        scene_name: world.meta.name.clone(),
        layers,
        cells: manifest_cells,
    };
    manifest.save_to_path(&manifest_path)?;

    let compression_ratio = if total_proxy_splats > 0 {
        total_source_splats as f32 / total_proxy_splats as f32
    } else {
        1.0
    };
    let report = HlodBuildReport {
        manifest_uri: format!("{prefix_trimmed}/manifest.hlod.ron"),
        eligible_entities: eligible.len(),
        cells_built,
        cells_reused_incremental: cells_reused,
        total_source_splats,
        total_proxy_splats,
        compression_ratio,
        layer_cell_counts: layer_counts,
        built_cell_ids,
    };
    Ok((manifest, report))
}

/// Mount baked HLOD proxies from `manifest` onto an already-assembled `AssembledScene`,
/// emitting distance-based GPU `AssembledInstanceLodSpec` records for both proxies (`HLOD_ROLE_FLAG_PROXY`)
/// and covered source entities (`HLOD_ROLE_FLAG_SOURCE`) plus `HlodRuntimeCellBinding` records for Play Break-out.
pub fn mount_hlod_manifest_into_assembled(
    assembled: &mut AssembledScene,
    assets: &mut AssetServer,
    manifest: &HlodManifest,
) {
    let mut covered_sources: HashMap<EntityId, (f32, f32)> = HashMap::new();
    let mut cell_bindings: Vec<HlodRuntimeCellBinding> = Vec::new();
    let import_opts = AssetImportOptions::default();

    for cell in &manifest.cells {
        let Ok(aid) = assets.ensure_uri_loaded_with_options(&cell.proxy_uri, &import_opts) else {
            continue;
        };
        let Some(asset) = assets.get(aid) else {
            continue;
        };
        if asset.splats.is_empty() {
            continue;
        }
        let (mat_base, per_splat_mat) = if !asset.materials.is_empty() {
            let base = assembled.materials.len() as u32;
            assembled.materials.extend_from_slice(&asset.materials);
            (base, true)
        } else {
            (0u32, false)
        };
        let model = Mat4::from_translation(Vec3::from(cell.origin));
        let mut flags = INSTANCE_FLAG_ACTIVE;
        if per_splat_mat {
            flags |= INSTANCE_FLAG_PER_SPLAT_MAT;
        }
        if asset.oct12_normals {
            flags |= INSTANCE_FLAG_OCT12_NORMALS;
        }
        let has_pbr = !asset.pbr.is_empty() && asset.pbr.splat_count() == asset.splats.len();
        if has_pbr {
            flags |= INSTANCE_FLAG_HAS_PBR_SIDEBAND;
        }
        if !cell.cast_shadows {
            flags |= INSTANCE_FLAG_NO_SHADOW;
        }
        if !cell.contribute_gi {
            flags |= INSTANCE_FLAG_NO_GI;
        }
        // Synthetic high-bit entity ID (`0`) so picking never collides with authored EntityIds.
        let inst = GpuInstance {
            model: model.to_cols_array_2d(),
            entity_id_flags: [0, 0, flags, mat_base],
            tint_material: [1.0, 1.0, 1.0, 1.0],
        };
        let proxy_inst_idx = assembled.instances.len() as u32;
        assembled.instances.push(inst);
        assembled
            .instance_local_bounds
            .push((asset.bounds_min, asset.bounds_max));

        let splat_offset = assembled.local_splats.len() as u32;
        assembled.sh_instance_meta.push(ShInstanceMetaGpu {
            byte_offset: 0,
            degree: 0,
            scale: 1.0,
            base_splat: splat_offset,
        });
        if has_pbr {
            let word_offset = assembled.pbr_sideband_u32.len() as u32;
            assembled
                .pbr_sideband_u32
                .extend_from_slice(&asset.pbr.packed_u32);
            assembled.pbr_splat_count = assembled
                .pbr_splat_count
                .saturating_add(asset.splats.len() as u32);
            assembled.pbr_instance_meta.push(PbrInstanceMetaGpu {
                word_offset,
                splat_count: asset.splats.len() as u32,
                base_splat: splat_offset,
                flags: 1,
            });
        } else {
            assembled.pbr_instance_meta.push(PbrInstanceMetaGpu {
                word_offset: 0,
                splat_count: 0,
                base_splat: splat_offset,
                flags: 0,
            });
        }
        assembled
            .gstex_instance_meta
            .push(GstexInstanceMetaGpu::default());
        assembled.local_splats.extend_from_slice(&asset.splats);
        assembled
            .splat_instance_ids
            .resize(assembled.local_splats.len(), proxy_inst_idx);

        assembled.instance_lod_specs.push(AssembledInstanceLodSpec {
            instance_idx: proxy_inst_idx,
            min_thresh: cell.min_distance,
            max_thresh: cell.max_distance,
            fade_width: cell.fade_width,
            lod_level: cell.tier.min(7),
            fade_mode: if cell.fade_width > 1e-3 { 1 } else { 0 },
            hlod_tier: cell.tier.min(7),
            lod_bias: 1.0,
            is_distance_mode: true,
            hlod_role_flag: HLOD_ROLE_FLAG_PROXY,
        });

        let mut src_inst_indices = Vec::new();
        for &src_id in &cell.source_entity_ids {
            if let Some(&src_idx) = assembled.entity_to_instance.get(&src_id) {
                src_inst_indices.push(src_idx);
            }
            if cell.tier == 1 {
                let entry = covered_sources
                    .entry(src_id)
                    .or_insert((cell.min_distance, cell.fade_width));
                entry.0 = entry.0.min(cell.min_distance);
            }
        }
        cell_bindings.push(HlodRuntimeCellBinding {
            cell_id: cell.cell_id.clone(),
            tier: cell.tier,
            proxy_instance_idx: proxy_inst_idx,
            source_entity_ids: cell.source_entity_ids.clone(),
            source_instance_indices: src_inst_indices,
        });
    }

    // Apply HLOD_ROLE_FLAG_SOURCE distance cutoffs to covered source entities.
    let mut existing_lod_insts: HashSet<u32> = assembled
        .instance_lod_specs
        .iter()
        .map(|s| s.instance_idx)
        .collect();
    for (src_id, (switch_dist, fade_w)) in covered_sources {
        let Some(&src_idx) = assembled.entity_to_instance.get(&src_id) else {
            continue;
        };
        if !existing_lod_insts.insert(src_idx) {
            continue;
        }
        assembled.instance_lod_specs.push(AssembledInstanceLodSpec {
            instance_idx: src_idx,
            min_thresh: 0.0,
            max_thresh: switch_dist,
            fade_width: fade_w,
            lod_level: 0,
            fade_mode: if fade_w > 1e-3 { 1 } else { 0 },
            hlod_tier: 0,
            lod_bias: 1.0,
            is_distance_mode: true,
            hlod_role_flag: HLOD_ROLE_FLAG_SOURCE,
        });
    }
    assembled.hlod_cell_bindings = cell_bindings;
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::components::Transform;
    use engine_ecs::world::{EntityBlueprint, SceneMeta};
    use engine_splat::components::ProceduralSdfComp;
    use engine_splat::sdf::SdfShape;

    #[test]
    fn hlod_baker_merges_static_entities_skips_dynamic_and_supports_incremental_and_mount() {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta {
            name: "HlodTestWorld".into(),
            ..Default::default()
        });
        // Spawn 4 static SDF buildings across 2 cells (cell_size = 32m)
        for i in 0..4 {
            let x = if i < 2 { i as f32 * 4.0 } else { 40.0 + (i - 2) as f32 * 4.0 };
            let bp = EntityBlueprint {
                name: format!("Building_{i}"),
                transform: Transform {
                    pos: [x, 0.0, 0.0],
                    rot_deg: [0.0; 3],
                    scale: [1.0; 3],
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box { half_extents: [1.0, 1.5, 1.0] },
                    ..Default::default()
                },
            )
            .with_comp("material", &PixelMaterialComp::default());
            world.spawn_blueprint(bp);
        }
        // Spawn 1 dynamic MPM entity (must be excluded from HLOD!)
        let dyn_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "DynamicCrate".into(),
                transform: Transform { pos: [2.0, 0.0, 0.0], rot_deg: [0.0; 3], scale: [1.0; 3] },
                ..Default::default()
            }
            .with_comp("sdf", &ProceduralSdfComp::default())
            .with_comp("mpm_body", &MpmBodyComp::default()),
        );

        let tmp = std::env::temp_dir().join(format!("splax_hlod_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let mut assets = AssetServer::new();
        assets.set_base_dir(Some(tmp.clone()));

        let cfg = HlodBuildConfig {
            layers: vec![
                HlodLayerConfig {
                    name: "hlod0".into(),
                    tier: 1,
                    cell_size: 32.0,
                    switch_distance: 80.0,
                    fade_width: 8.0,
                    target_splats_per_cell: 512,
                    cast_shadows: true,
                    contribute_gi: true,
                },
                HlodLayerConfig {
                    name: "hlod1".into(),
                    tier: 2,
                    cell_size: 128.0,
                    switch_distance: 200.0,
                    fade_width: 16.0,
                    target_splats_per_cell: 256,
                    cast_shadows: false,
                    contribute_gi: false,
                },
            ],
            min_entities_per_cell: 2,
            bake_resolution: Some(0.25),
            incremental: true,
            refine_iters: 0,
        };

        let (manifest, report) =
            build_scene_hlod(&world, &mut assets, &tmp, tmp.to_str().unwrap(), &cfg)
                .expect("HLOD build must succeed");
        assert_eq!(report.eligible_entities, 4, "dynamic MPM entity must be excluded");
        assert_eq!(manifest.cells.len(), 3, "2 HLOD0 cells + 1 merged HLOD1 cell");
        assert!(manifest.cells.iter().all(|c| !c.source_entity_ids.contains(&dyn_id)));
        assert!(report.total_proxy_splats > 0 && report.total_source_splats > 0);

        // Incremental second build must reuse HLOD0 cells cleanly
        let (_m2, r2) = build_scene_hlod(&world, &mut assets, &tmp, tmp.to_str().unwrap(), &cfg)
            .expect("incremental HLOD rebuild");
        assert_eq!(r2.cells_reused_incremental, 2);

        // Mount into AssembledScene and verify GPU proxy + source specs & break-out bindings
        let mut assembled = assemble_scene_instances(&world, &mut assets, Some(0.25));
        let base_insts = assembled.instances.len();
        mount_hlod_manifest_into_assembled(&mut assembled, &mut assets, &manifest);
        assert_eq!(assembled.instances.len(), base_insts + 3);
        assert_eq!(assembled.hlod_cell_bindings.len(), 3);
        let proxy_specs = assembled
            .instance_lod_specs
            .iter()
            .filter(|s| (s.hlod_role_flag & HLOD_ROLE_FLAG_PROXY) != 0)
            .count();
        let src_specs = assembled
            .instance_lod_specs
            .iter()
            .filter(|s| (s.hlod_role_flag & HLOD_ROLE_FLAG_SOURCE) != 0)
            .count();
        assert_eq!(proxy_specs, 3);
        assert_eq!(src_specs, 4);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
