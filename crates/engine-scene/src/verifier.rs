//! Multi-Modal Programmatic & Structural Scene Verifier + Compact `SceneStateGraph`
//! (`arXiv:2611.01860v1` Sec. 3.3.2, 4.2.2, 7.1–7.3, 8).
//!
//! Inspired by `CADSmith`, `SceneSmith`, `L3GO`, `Artisan`, `MUSE`, and `CIT-CAD`:
//! Produces deterministic Binary Verdict + Quality Score (`0..=100`) + Actionable Diagnoses
//! across 6 verification families (`Geometry`, `Support`, `Clearance`, `Connectivity`,
//! `ScaleProportion`, and optional `PhysicsStability`), plus a compact token-efficient
//! `SceneStateGraph` JSON representation for VLM/LLM planning.

use crate::layout_solver::compute_entity_world_aabb;
use crate::scene_doc::{
    PrefabExpansionIssue, SceneDoc, TRANSIENT_PREFAB_CHILD_TAG,
    expand_prefab_refs_in_world_collecting,
};
use engine_assets::asset_server::AssetServer;
use engine_curve::SplineSweepComp;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    CameraComp, CsgGroupComp, CustomDataComp, DirectionalLightComp, EntityId, Name, Parent,
    PointLightComp, PrefabRefComp, RectLightComp, ScriptComp, SkyLightComp, SplatAssetRefComp,
    SpotLightComp, Tags, Transform,
};
use engine_ecs::world::GameWorld;
use engine_splat::MaterialPaletteComp;
use engine_splat::proc_generators::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, VegetationComp, VegetationKind,
};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_terrain::TerrainComp;
use engine_water::WaterBodyComp;
use engine_vfs::Vfs;
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerifyCheckKind {
    SceneIntegrity,
    Geometry,
    Support,
    Clearance,
    Connectivity,
    ScaleProportion,
    ResourceBudget,
    PhysicsStability,
}

impl VerifyCheckKind {
    pub const DEFAULT_FAST: &'static [VerifyCheckKind] = &[
        VerifyCheckKind::SceneIntegrity,
        VerifyCheckKind::Geometry,
        VerifyCheckKind::Support,
        VerifyCheckKind::Clearance,
        VerifyCheckKind::Connectivity,
        VerifyCheckKind::ScaleProportion,
        VerifyCheckKind::ResourceBudget,
    ];

    pub const ALL: &'static [VerifyCheckKind] = &[
        VerifyCheckKind::SceneIntegrity,
        VerifyCheckKind::Geometry,
        VerifyCheckKind::Support,
        VerifyCheckKind::Clearance,
        VerifyCheckKind::Connectivity,
        VerifyCheckKind::ScaleProportion,
        VerifyCheckKind::ResourceBudget,
        VerifyCheckKind::PhysicsStability,
    ];

    pub const INTEGRITY_ONLY: &'static [VerifyCheckKind] = &[
        VerifyCheckKind::SceneIntegrity,
        VerifyCheckKind::ResourceBudget,
    ];
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerifySeverity {
    Error,
    Warning,
    Info,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VerifyIssue {
    pub kind: VerifyCheckKind,
    pub severity: VerifySeverity,
    pub entity_ids: Vec<u64>,
    pub entity_names: Vec<String>,
    pub metric: f32,
    pub diagnosis: String,
    pub suggested_fix: String,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VerificationConfig {
    /// Active checks (defaults to fast deterministic suite; add `PhysicsStability` for final gate per `3A`).
    pub checks: Vec<VerifyCheckKind>,
    /// Maximum vertical gap before an unsupported entity is flagged as floating (meters, default `0.15`).
    pub float_tolerance_m: f32,
    /// Minimum overlap depth along ALL 3 axes to flag interpenetration (meters, default `0.08`).
    pub max_penetration_m: f32,
    /// Maximum gap between sibling/child parts in a composite assembly before flagging detachment (meters, default `0.25`).
    pub max_connectivity_gap_m: f32,
    /// Warning splat budget for the whole scene (default `2_500_000`).
    pub max_splat_budget: usize,
    /// Optional explicit ground plane Y fallback when no wide ground platform exists (default `0.0`).
    pub ground_y_fallback: f32,
    /// Recursively expand unexpanded `PrefabRefComp` references via VFS during verification (default `true`).
    #[serde(default = "default_true")]
    pub expand_prefabs: bool,
}

impl Default for VerificationConfig {
    fn default() -> Self {
        Self {
            checks: VerifyCheckKind::DEFAULT_FAST.to_vec(),
            float_tolerance_m: 0.15,
            max_penetration_m: 0.08,
            max_connectivity_gap_m: 0.25,
            max_splat_budget: 2_500_000,
            ground_y_fallback: 0.0,
            expand_prefabs: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct VerificationReport {
    pub passed: bool,
    pub score: f32,
    pub error_count: usize,
    pub warning_count: usize,
    pub total_entities: usize,
    #[serde(default)]
    pub authored_entities: usize,
    #[serde(default)]
    pub prefab_instances_expanded: usize,
    #[serde(default)]
    pub unique_splat_assets: usize,
    pub visual_entities: usize,
    pub total_splats: usize,
    pub issues: Vec<VerifyIssue>,
    pub summary: String,
}

/// Compact token-efficient node in `SceneStateGraph` (`arXiv:2611.01860v1` Sec. 3.4.5).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EntityStateNode {
    pub id: u64,
    pub name: String,
    pub parent: Option<u64>,
    pub active: bool,
    pub tags: Vec<String>,
    pub role: String,
    pub pos: [f32; 3],
    pub rot_deg: [f32; 3],
    pub scale: [f32; 3],
    pub aabb_min: Option<[f32; 3]>,
    pub aabb_max: Option<[f32; 3]>,
    pub size: Option<[f32; 3]>,
    pub splat_count: usize,
    pub sockets: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct InferredRelation {
    pub subject_id: u64,
    pub subject_name: String,
    pub relation: String,
    pub target_id: u64,
    pub target_name: String,
    pub distance_m: f32,
}

/// Compact structural snapshot of a SplaX scene for LLM/VLM spatial reasoning.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SceneStateGraph {
    pub scene_name: String,
    pub total_splats: usize,
    pub scene_bounds_min: [f32; 3],
    pub scene_bounds_max: [f32; 3],
    pub entities: Vec<EntityStateNode>,
    pub relations: Vec<InferredRelation>,
}

fn entity_name(world: &GameWorld, id: EntityId) -> String {
    world
        .hecs_entity(id)
        .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0.clone()))
        .unwrap_or_else(|| format!("Entity_{}", id.0))
}

fn entity_tags(world: &GameWorld, id: EntityId) -> Vec<String> {
    world
        .hecs_entity(id)
        .and_then(|e| world.ecs.get::<&Tags>(e).ok().map(|t| t.0.clone()))
        .unwrap_or_default()
}

fn is_non_physical_or_exempt_float(world: &GameWorld, id: EntityId, tags: &[String]) -> bool {
    let Some(e) = world.hecs_entity(id) else {
        return true;
    };
    if world.ecs.get::<&DirectionalLightComp>(e).is_ok()
        || world.ecs.get::<&PointLightComp>(e).is_ok()
        || world.ecs.get::<&SpotLightComp>(e).is_ok()
        || world.ecs.get::<&RectLightComp>(e).is_ok()
        || world.ecs.get::<&SkyLightComp>(e).is_ok()
        || world.ecs.get::<&CameraComp>(e).is_ok()
        || world.ecs.get::<&CableAndClothComp>(e).is_ok()
        || world.ecs.get::<&TerrainComp>(e).is_ok()
    {
        return true;
    }
    let name_l = entity_name(world, id).to_ascii_lowercase();
    if name_l.contains("sign")
        || name_l.contains("ground")
        || name_l.contains("plaza")
        || name_l.contains("floor")
        || name_l.contains("terrain")
        || name_l.contains("sky")
        || name_l.contains("banner")
        || name_l.contains("awning")
        || name_l.contains("light")
        || name_l.contains("cloud")
    {
        return true;
    }
    tags.iter().any(|t| {
        let tl = t.to_ascii_lowercase();
        matches!(
            tl.as_str(),
            "floating" | "buoyant" | "hanging" | "sky" | "ground" | "floor" | "terrain" | "light" | "camera" | "sign" | "cloth" | "cable"
        )
    })
}

fn terrain_surface_y_at(world: &GameWorld, oid: EntityId, wx: f32, wz: f32) -> Option<f32> {
    let e = world.hecs_entity(oid)?;
    let tc = world.ecs.get::<&TerrainComp>(e).ok()?;
    let gt = world
        .ecs
        .get::<&engine_ecs::components::GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(glam::Mat4::IDENTITY);
    let lp = gt.inverse().transform_point3(Vec3::new(wx, 0.0, wz));
    let grid = tc.materialize_grid();
    let ly = grid.sample_height(lp.x, lp.z);
    Some(gt.transform_point3(Vec3::new(lp.x, ly, lp.z)).y)
}

fn classify_role(world: &GameWorld, id: EntityId) -> &'static str {
    let Some(e) = world.hecs_entity(id) else {
        return "empty";
    };
    if world.ecs.get::<&CameraComp>(e).is_ok() {
        "camera"
    } else if world.ecs.get::<&DirectionalLightComp>(e).is_ok()
        || world.ecs.get::<&PointLightComp>(e).is_ok()
        || world.ecs.get::<&SpotLightComp>(e).is_ok()
        || world.ecs.get::<&RectLightComp>(e).is_ok()
        || world.ecs.get::<&SkyLightComp>(e).is_ok()
    {
        "light"
    } else if world.ecs.get::<&TerrainComp>(e).is_ok() {
        "terrain"
    } else if world.ecs.get::<&WaterBodyComp>(e).is_ok() {
        "water"
    } else if world.ecs.get::<&ArchBuildComp>(e).is_ok() {
        "arch"
    } else if world.ecs.get::<&VegetationComp>(e).is_ok() {
        "vegetation"
    } else if world.ecs.get::<&GeoFormComp>(e).is_ok() {
        "geo_form"
    } else if world.ecs.get::<&CableAndClothComp>(e).is_ok() {
        "cable_cloth"
    } else if world.ecs.get::<&CsgGroupComp>(e).is_ok() {
        "csg_group"
    } else {
        "geometry"
    }
}

fn world_has_unexpanded_prefabs(world: &GameWorld) -> bool {
    world.entity_ids().iter().copied().any(|id| {
        let Some(e) = world.hecs_entity(id) else {
            return false;
        };
        let has_ref = world
            .ecs
            .get::<&PrefabRefComp>(e)
            .ok()
            .is_some_and(|p| !p.source_uri.trim().is_empty());
        if !has_ref {
            return false;
        }
        let already_expanded = world.children_of(id).into_iter().any(|cid| {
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
        !already_expanded
    })
}

fn count_transient_prefab_children(world: &GameWorld) -> usize {
    world
        .entity_ids()
        .iter()
        .copied()
        .filter(|&id| {
            world
                .hecs_entity(id)
                .and_then(|e| {
                    world
                        .ecs
                        .get::<&Tags>(e)
                        .ok()
                        .map(|t| t.0.iter().any(|tag| tag == TRANSIENT_PREFAB_CHILD_TAG))
                })
                .unwrap_or(false)
        })
        .count()
}

/// Build a compact, LLM-friendly `SceneStateGraph` summarizing entity transforms, world AABBs,
/// sockets, and inferred `on_top_of` / `adjacent_to` spatial relationships.
pub fn build_scene_state_graph(world: &GameWorld, assets: &mut AssetServer) -> SceneStateGraph {
    build_scene_state_graph_with_vfs(world, assets, None)
}

/// Build a `SceneStateGraph`, transiently expanding any unexpanded `PrefabRefComp` references via `vfs`.
pub fn build_scene_state_graph_with_vfs(
    world: &GameWorld,
    assets: &mut AssetServer,
    vfs: Option<&dyn Vfs>,
) -> SceneStateGraph {
    let expanded_owned: Option<GameWorld> = if let Some(vfs_ref) = vfs {
        if world_has_unexpanded_prefabs(world) {
            let mut cloned = SceneDoc::from_world(world).to_world();
            let _ = expand_prefab_refs_in_world_collecting(&mut cloned, vfs_ref);
            Some(cloned)
        } else {
            None
        }
    } else {
        None
    };
    let world = expanded_owned.as_ref().unwrap_or(world);
    let default_res = world.meta.default_res;
    let mut nodes = Vec::new();
    let mut aabbs: HashMap<u64, (Vec3, Vec3, String)> = HashMap::new();
    let mut total_splats = 0usize;
    let mut smin = Vec3::splat(f32::INFINITY);
    let mut smax = Vec3::splat(f32::NEG_INFINITY);

    for &id in world.entity_ids() {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let name = entity_name(world, id);
        let tags = entity_tags(world, id);
        let parent = world.ecs.get::<&Parent>(e).ok().map(|p| p.0.0);
        let tr = world.ecs.get::<&Transform>(e).map(|t| *t).unwrap_or_default();
        let active = world.is_effective_active(id);
        let role = classify_role(world, id).to_string();
        let sockets = world
            .ecs
            .get::<&ArchBuildComp>(e)
            .ok()
            .map(|a| a.compute_sockets().into_iter().map(|s| s.name).collect())
            .unwrap_or_default();

        let (aabb_min, aabb_max, size, splat_count) =
            if active && !world.has_csg_group_parent(id) {
                if let Some((lo, hi, cnt)) = compute_entity_world_aabb(world, assets, id, default_res) {
                    total_splats += cnt;
                    smin = smin.min(lo);
                    smax = smax.max(hi);
                    aabbs.insert(id.0, (lo, hi, name.clone()));
                    (
                        Some(lo.to_array()),
                        Some(hi.to_array()),
                        Some((hi - lo).to_array()),
                        cnt,
                    )
                } else {
                    (None, None, None, 0)
                }
            } else {
                (None, None, None, 0)
            };

        let asset_error = if active && splat_count == 0 {
            world.ecs.get::<&SplatAssetRefComp>(e).ok().and_then(|aref| {
                if let Some(ref uri) = aref.source_uri {
                    assets
                        .last_load_error(uri)
                        .map(|s| s.to_string())
                        .or_else(|| Some(format!("SplatAssetRefComp '{uri}' produced 0 splats")))
                } else {
                    Some("SplatAssetRefComp has no source_uri and no loaded AssetId".to_string())
                }
            })
        } else {
            None
        };

        nodes.push(EntityStateNode {
            id: id.0,
            name,
            parent,
            active,
            tags,
            role,
            pos: tr.pos,
            rot_deg: tr.rot_deg,
            scale: tr.scale,
            aabb_min,
            aabb_max,
            size,
            splat_count,
            sockets,
            asset_error,
        });
    }

    if !smin.is_finite() {
        smin = Vec3::ZERO;
        smax = Vec3::ZERO;
    }

    // Infer concise `on_top_of` and close-proximity relations (deterministically sorted for Prefix-Cache stability)
    let mut relations = Vec::new();
    let mut ids: Vec<u64> = aabbs.keys().copied().collect();
    ids.sort_unstable();
    for &a in &ids {
        let (amin, amax, ref aname) = aabbs[&a];
        let ac = (amin + amax) * 0.5;
        // Find tightest support directly underneath `a`
        let mut best_sup: Option<(u64, String, f32)> = None;
        for &b in &ids {
            if a == b {
                continue;
            }
            let (bmin, bmax, ref bname) = aabbs[&b];
            if ac.x >= bmin.x && ac.x <= bmax.x && ac.z >= bmin.z && ac.z <= bmax.z {
                let gap = amin.y - bmax.y;
                if gap >= -0.08 && gap <= 0.12 {
                    if best_sup.as_ref().map(|x| gap.abs() < x.2.abs()).unwrap_or(true) {
                        best_sup = Some((b, bname.clone(), gap));
                    }
                }
            }
        }
        if let Some((bid, bname, gap)) = best_sup {
            relations.push(InferredRelation {
                subject_id: a,
                subject_name: aname.clone(),
                relation: "on_top_of".into(),
                target_id: bid,
                target_name: bname,
                distance_m: gap.max(0.0),
            });
        }
    }

    SceneStateGraph {
        scene_name: world.meta.name.clone(),
        total_splats,
        scene_bounds_min: smin.to_array(),
        scene_bounds_max: smax.to_array(),
        entities: nodes,
        relations,
    }
}

/// Run the deterministic multi-modal verification suite over `world`, returning binary verdict,
/// `0..=100` quality score, and actionable diagnoses for Agentic local patching.
pub fn verify_scene(
    world: &GameWorld,
    assets: &mut AssetServer,
    config: &VerificationConfig,
) -> VerificationReport {
    verify_scene_with_vfs(world, assets, None, config)
}

/// Full-stack deterministic verification with optional VFS (`res://` asset/script/prefab existence checks).
pub fn verify_scene_with_vfs(
    world: &GameWorld,
    assets: &mut AssetServer,
    vfs: Option<&dyn Vfs>,
    config: &VerificationConfig,
) -> VerificationReport {
    let enabled: HashSet<VerifyCheckKind> = config.checks.iter().copied().collect();
    let mut issues: Vec<VerifyIssue> = Vec::new();
    let mut reported_missing_prefabs: HashSet<(u64, String)> = HashSet::new();

    let mut expanded_owned: Option<GameWorld> = None;
    if config.expand_prefabs {
        if let Some(vfs_ref) = vfs {
            if world_has_unexpanded_prefabs(world) {
                let mut cloned = SceneDoc::from_world(world).to_world();
                let (_spawned, pref_issues) =
                    expand_prefab_refs_in_world_collecting(&mut cloned, vfs_ref);
                if enabled.contains(&VerifyCheckKind::SceneIntegrity) {
                    for PrefabExpansionIssue {
                        entity_id,
                        source_uri,
                        kind,
                        message,
                    } in pref_issues
                    {
                        let ename = entity_name(&cloned, entity_id);
                        if kind == "missing_prefab" {
                            reported_missing_prefabs.insert((entity_id.0, source_uri.clone()));
                        }
                        let suggested_fix = match kind {
                            "missing_prefab" => format!(
                                "Update `prefab_ref.source_uri` on Entity #{} to an existing `.prefab.ron` or `.prefab.json`.",
                                entity_id.0
                            ),
                            "cyclic_reference" => format!(
                                "Break the cyclic `prefab_ref` chain involving '{source_uri}' on Entity #{}.",
                                entity_id.0
                            ),
                            "depth_exceeded" => format!(
                                "Flatten nested `prefab_ref` depth (<= 8 levels) on Entity #{}.",
                                entity_id.0
                            ),
                            _ => format!(
                                "Fix malformed prefab asset '{source_uri}' referenced by Entity #{}.",
                                entity_id.0
                            ),
                        };
                        issues.push(VerifyIssue {
                            kind: VerifyCheckKind::SceneIntegrity,
                            severity: VerifySeverity::Error,
                            entity_ids: vec![entity_id.0],
                            entity_names: vec![ename],
                            metric: 1.0,
                            diagnosis: message,
                            suggested_fix,
                        });
                    }
                }
                expanded_owned = Some(cloned);
            }
        }
    }

    let world = expanded_owned.as_ref().unwrap_or(world);
    let prefab_instances_expanded = count_transient_prefab_children(world);
    let authored_entities = world.entity_count().saturating_sub(prefab_instances_expanded);
    let default_res = world.meta.default_res;
    let mut aabbs: HashMap<EntityId, (Vec3, Vec3, usize)> = HashMap::new();
    let mut unique_asset_keys: HashSet<String> = HashSet::new();
    let mut total_splats = 0usize;
    let mut has_camera = false;
    let mut has_light = false;

    for &id in world.entity_ids() {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let name = entity_name(world, id);
        let active = world.is_effective_active(id);

        if world.ecs.get::<&CameraComp>(e).is_ok() {
            has_camera = true;
        }
        if world.ecs.get::<&DirectionalLightComp>(e).is_ok()
            || world.ecs.get::<&PointLightComp>(e).is_ok()
            || world.ecs.get::<&SpotLightComp>(e).is_ok()
            || world.ecs.get::<&RectLightComp>(e).is_ok()
            || world.ecs.get::<&SkyLightComp>(e).is_ok()
        {
            has_light = true;
        }

        // 0. SceneIntegrity (unregistered ghost components, dangling parents, missing res:// refs, NaN/zero-scale)
        if enabled.contains(&VerifyCheckKind::SceneIntegrity) {
            if let Ok(cd) = world.ecs.get::<&CustomDataComp>(e) {
                for key in cd.values.keys() {
                    if let Some(ghost) = key.strip_prefix("__unregistered.") {
                        issues.push(VerifyIssue {
                            kind: VerifyCheckKind::SceneIntegrity,
                            severity: VerifySeverity::Error,
                            entity_ids: vec![id.0],
                            entity_names: vec![name.clone()],
                            metric: 1.0,
                            diagnosis: format!(
                                "Entity '{name}' (#{}) carries unregistered ghost component '{ghost}' (likely a typo from lenient loading).",
                                id.0
                            ),
                            suggested_fix: format!(
                                "Call splax_tool_search(query='{ghost}') or splax_describe to find the valid component type_id and patch Entity #{}.",
                                id.0
                            ),
                        });
                    }
                }
            }

            if let Ok(parent) = world.ecs.get::<&Parent>(e) {
                if world.hecs_entity(parent.0).is_none() {
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::SceneIntegrity,
                        severity: VerifySeverity::Error,
                        entity_ids: vec![id.0],
                        entity_names: vec![name.clone()],
                        metric: parent.0.0 as f32,
                        diagnosis: format!(
                            "Entity '{name}' (#{}) references missing parent Entity #{}.",
                            id.0, parent.0.0
                        ),
                        suggested_fix: format!("Patch Entity #{} parent to null or a valid EntityId.", id.0),
                    });
                }
            }

            if let Ok(tr) = world.ecs.get::<&Transform>(e) {
                let bad_tr = !tr.pos.iter().all(|v| v.is_finite())
                    || !tr.rot_deg.iter().all(|v| v.is_finite())
                    || !tr.scale.iter().all(|v| v.is_finite());
                if bad_tr && !enabled.contains(&VerifyCheckKind::Geometry) {
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::SceneIntegrity,
                        severity: VerifySeverity::Error,
                        entity_ids: vec![id.0],
                        entity_names: vec![name.clone()],
                        metric: f32::NAN,
                        diagnosis: format!("Entity '{name}' (#{}) has NaN/Inf transform values", id.0),
                        suggested_fix: "Patch transform pos/rot_deg/scale to finite numbers".into(),
                    });
                }
                if tr.scale.iter().any(|&s| s.abs() < 1e-6) && !enabled.contains(&VerifyCheckKind::ScaleProportion) {
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::SceneIntegrity,
                        severity: VerifySeverity::Error,
                        entity_ids: vec![id.0],
                        entity_names: vec![name.clone()],
                        metric: tr.scale[0].abs().min(tr.scale[1].abs()).min(tr.scale[2].abs()),
                        diagnosis: format!("Entity '{name}' (#{}) has zero scale {:?}", id.0, tr.scale),
                        suggested_fix: "Set non-zero positive scale (e.g. [1,1,1])".into(),
                    });
                }
            }

            if let Some(vfs_ref) = vfs {
                if let Ok(aref) = world.ecs.get::<&SplatAssetRefComp>(e) {
                    if let Some(ref uri) = aref.source_uri {
                        if uri.starts_with("res://") && !vfs_ref.exists_res(uri) {
                            issues.push(VerifyIssue {
                                kind: VerifyCheckKind::SceneIntegrity,
                                severity: VerifySeverity::Error,
                                entity_ids: vec![id.0],
                                entity_names: vec![name.clone()],
                                metric: 1.0,
                                diagnosis: format!(
                                    "Entity '{name}' (#{}) references missing SplatAsset URI '{uri}'.",
                                    id.0
                                ),
                                suggested_fix: format!("Fix `splat_asset.source_uri` on Entity #{} or import/bake the asset into VFS.", id.0),
                            });
                        }
                    }
                }
                if let Ok(pref) = world.ecs.get::<&PrefabRefComp>(e) {
                    if pref.source_uri.starts_with("res://")
                        && !vfs_ref.exists_res(&pref.source_uri)
                        && !reported_missing_prefabs.contains(&(id.0, pref.source_uri.trim().to_string()))
                    {
                        issues.push(VerifyIssue {
                            kind: VerifyCheckKind::SceneIntegrity,
                            severity: VerifySeverity::Error,
                            entity_ids: vec![id.0],
                            entity_names: vec![name.clone()],
                            metric: 1.0,
                            diagnosis: format!(
                                "Entity '{name}' (#{}) references missing Prefab URI '{}'.",
                                id.0, pref.source_uri
                            ),
                            suggested_fix: format!("Update `prefab_ref.source_uri` on Entity #{} to an existing `.prefab.ron`.", id.0),
                        });
                    }
                }
                if let Ok(sc) = world.ecs.get::<&ScriptComp>(e) {
                    if sc.enabled && !sc.script_path.trim().is_empty() {
                        let p = sc.script_path.trim();
                        let candidates: Vec<String> = if p.starts_with("res://") {
                            vec![p.to_string()]
                        } else {
                            let stem = p.trim_end_matches(".luau").trim_end_matches(".lua");
                            vec![
                                format!("res://scripts/{stem}.luau"),
                                format!("res://scripts/{stem}.lua"),
                                format!("res://{stem}.luau"),
                            ]
                        };
                        if !candidates.iter().any(|c| vfs_ref.exists_res(c)) {
                            issues.push(VerifyIssue {
                                kind: VerifyCheckKind::SceneIntegrity,
                                severity: VerifySeverity::Error,
                                entity_ids: vec![id.0],
                                entity_names: vec![name.clone()],
                                metric: 1.0,
                                diagnosis: format!(
                                    "Entity '{name}' (#{}) attaches missing Luau script '{}'.",
                                    id.0, sc.script_path
                                ),
                                suggested_fix: format!("Create '{}' or fix `script.script_path` on Entity #{}.", candidates[0], id.0),
                            });
                        }
                    }
                }
            }
        }

        // ResourceBudget per-entity checks
        if enabled.contains(&VerifyCheckKind::ResourceBudget) {
            if let Ok(mp) = world.ecs.get::<&MaterialPaletteComp>(e) {
                if mp.entries.len() > 2048 {
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::ResourceBudget,
                        severity: VerifySeverity::Error,
                        entity_ids: vec![id.0],
                        entity_names: vec![name.clone()],
                        metric: mp.entries.len() as f32,
                        diagnosis: format!(
                            "Entity '{name}' (#{}) MaterialPaletteComp has {} slots (GPU limit is 2048).",
                            id.0, mp.entries.len()
                        ),
                        suggested_fix: "Reduce MaterialPaletteComp slots to <= 2048.".into(),
                    });
                }
            }
        }

        // 1. Geometry & Transform Validity
        if let Ok(tr) = world.ecs.get::<&Transform>(e) {
            let bad_tr = !tr.pos.iter().all(|v| v.is_finite())
                || !tr.rot_deg.iter().all(|v| v.is_finite())
                || !tr.scale.iter().all(|v| v.is_finite());
            if enabled.contains(&VerifyCheckKind::Geometry) && bad_tr {
                issues.push(VerifyIssue {
                    kind: VerifyCheckKind::Geometry,
                    severity: VerifySeverity::Error,
                    entity_ids: vec![id.0],
                    entity_names: vec![name.clone()],
                    metric: f32::NAN,
                    diagnosis: format!("Entity '{name}' (#{}) has NaN/Inf transform values", id.0),
                    suggested_fix: "Patch transform pos/rot_deg/scale to finite numbers".into(),
                });
            }
            if enabled.contains(&VerifyCheckKind::ScaleProportion) {
                if tr.scale.iter().any(|&s| s <= 1e-4) {
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::ScaleProportion,
                        severity: VerifySeverity::Error,
                        entity_ids: vec![id.0],
                        entity_names: vec![name.clone()],
                        metric: tr.scale[0].min(tr.scale[1]).min(tr.scale[2]),
                        diagnosis: format!("Entity '{name}' (#{}) has degenerate <=0 scale {:?}", id.0, tr.scale),
                        suggested_fix: "Set positive non-zero scale (e.g. [1,1,1])".into(),
                    });
                }
                if Vec3::from(tr.pos).length() > 500.0 {
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::ScaleProportion,
                        severity: VerifySeverity::Warning,
                        entity_ids: vec![id.0],
                        entity_names: vec![name.clone()],
                        metric: Vec3::from(tr.pos).length(),
                        diagnosis: format!("Entity '{name}' (#{}) is >500m from world origin", id.0),
                        suggested_fix: "Move entity back into active scene bounds".into(),
                    });
                }
            }
        }

        if active && !world.has_csg_group_parent(id) {
            if let Some((lo, hi, cnt)) = compute_entity_world_aabb(world, assets, id, default_res) {
                total_splats += cnt;
                aabbs.insert(id, (lo, hi, cnt));
                if let Ok(aref) = world.ecs.get::<&SplatAssetRefComp>(e) {
                    if let Some(ref uri) = aref.source_uri {
                        let trimmed = uri.trim();
                        if !trimmed.is_empty() {
                            unique_asset_keys.insert(trimmed.to_string());
                        }
                    } else if aref.asset.0 != 0 {
                        unique_asset_keys.insert(format!("asset_id:{}", aref.asset.0));
                    }
                }
            } else if enabled.contains(&VerifyCheckKind::Geometry) {
                if let Ok(aref) = world.ecs.get::<&SplatAssetRefComp>(e) {
                    let (diagnosis, suggested_fix) = if let Some(ref uri) = aref.source_uri {
                        if let Some(err) = assets.last_load_error(uri) {
                            (
                                format!(
                                    "Active SplatAssetRefComp entity '{name}' (#{}) failed to load '{uri}' (0 splats): {err}",
                                    id.0
                                ),
                                "Verify the asset path exists under the project root and pass --project <dir> when running outside the project directory".into(),
                            )
                        } else {
                            (
                                format!(
                                    "Active SplatAssetRefComp entity '{name}' (#{}) loaded '{uri}' with 0 splats",
                                    id.0
                                ),
                                "Verify the source asset is valid and non-empty, or re-convert it with `splax asset convert`".into(),
                            )
                        }
                    } else {
                        (
                            format!(
                                "Active SplatAssetRefComp entity '{name}' (#{}) has no source_uri and resolved to 0 splats",
                                id.0
                            ),
                            "Set a valid source_uri (e.g. res://assets/splats/model.spxg2) on SplatAssetRefComp".into(),
                        )
                    };
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::Geometry,
                        severity: VerifySeverity::Error,
                        entity_ids: vec![id.0],
                        entity_names: vec![name.clone()],
                        metric: 0.0,
                        diagnosis,
                        suggested_fix,
                    });
                } else {
                    let is_geom_comp = world.ecs.get::<&engine_splat::ProceduralSdfComp>(e).is_ok()
                        || world.ecs.get::<&ArchBuildComp>(e).is_ok()
                        || world.ecs.get::<&VegetationComp>(e).is_ok()
                        || world.ecs.get::<&GeoFormComp>(e).is_ok()
                        || world.ecs.get::<&CableAndClothComp>(e).is_ok()
                        || world.ecs.get::<&SpriteExtrudeComp>(e).is_ok()
                        || world.ecs.get::<&CsgGroupComp>(e).is_ok()
                        || world.ecs.get::<&TerrainComp>(e).is_ok()
                        || world.ecs.get::<&SplineSweepComp>(e).is_ok()
                        || world.ecs.get::<&DestructibleVoxelComp>(e).is_ok();
                    if is_geom_comp {
                        issues.push(VerifyIssue {
                            kind: VerifyCheckKind::Geometry,
                            severity: VerifySeverity::Error,
                            entity_ids: vec![id.0],
                            entity_names: vec![name.clone()],
                            metric: 0.0,
                            diagnosis: format!("Active procedural/SDF entity '{name}' (#{}) produced 0 splats", id.0),
                            suggested_fix: "Check SDF dimensions/CSG Subtract order or splat resolution".into(),
                        });
                    }
                }
            }
        }
    }

    // Splat budget warning
    if enabled.contains(&VerifyCheckKind::Geometry) && total_splats > config.max_splat_budget {
        issues.push(VerifyIssue {
            kind: VerifyCheckKind::Geometry,
            severity: VerifySeverity::Warning,
            entity_ids: Vec::new(),
            entity_names: Vec::new(),
            metric: total_splats as f32,
            diagnosis: format!(
                "Scene splat count ({total_splats}) exceeds budget ({})",
                config.max_splat_budget
            ),
            suggested_fix: "Increase splat_res/default_res or freeze heavy subtrees to LOD SPXG v2".into(),
        });
    }

    // Determine scene ground floor baseline (lowest wide horizontal slab or fallback)
    let mut floor_ids: HashSet<EntityId> = HashSet::new();
    let mut lowest_floor_top = config.ground_y_fallback;
    for (&id, &(lo, hi, _)) in &aabbs {
        let ext = hi - lo;
        let name_l = entity_name(world, id).to_ascii_lowercase();
        let is_wide_slab = ext.x >= 4.0 && ext.z >= 4.0 && ext.y <= 1.2;
        if is_wide_slab
            || name_l.contains("ground")
            || name_l.contains("plaza")
            || name_l.contains("floor")
            || world
                .hecs_entity(id)
                .map(|e| world.ecs.get::<&TerrainComp>(e).is_ok())
                .unwrap_or(false)
        {
            floor_ids.insert(id);
            lowest_floor_top = hi.y;
        }
    }

    // 2. Support & Floating Check
    if enabled.contains(&VerifyCheckKind::Support) {
        for (&id, &(lo, hi, _)) in &aabbs {
            if floor_ids.contains(&id) {
                continue;
            }
            let tags = entity_tags(world, id);
            if is_non_physical_or_exempt_float(world, id, &tags) {
                continue;
            }
            let cx = (lo.x + hi.x) * 0.5;
            let cz = (lo.z + hi.z) * 0.5;
            let is_arch = world
                .hecs_entity(id)
                .and_then(|e| world.ecs.get::<&ArchBuildComp>(e).ok().map(|a| a.kind == engine_splat::proc_generators::ArchKind::Arch))
                .unwrap_or(false);
            let probe_pts: [(f32, f32); 2] = if is_arch {
                [(lo.x + 0.35, cz), (hi.x - 0.35, cz)]
            } else {
                [(cx, cz), (cx, cz)]
            };
            let mut best_gap = (lo.y - lowest_floor_top).max(0.0);
            for (px, pz) in probe_pts {
                for (&oid, &(olo, ohi, _)) in &aabbs {
                    if oid == id || world.is_same_or_descendant(oid, id) {
                        continue;
                    }
                    if px >= olo.x - 0.05 && px <= ohi.x + 0.05 && pz >= olo.z - 0.05 && pz <= ohi.z + 0.05 {
                        let sup_top = terrain_surface_y_at(world, oid, px, pz).unwrap_or(ohi.y);
                        if sup_top <= lo.y + 0.35 {
                            let gap = (lo.y - sup_top).max(0.0);
                            best_gap = best_gap.min(gap);
                        }
                    }
                }
            }
            if best_gap > config.float_tolerance_m {
                let name = entity_name(world, id);
                issues.push(VerifyIssue {
                    kind: VerifyCheckKind::Support,
                    severity: VerifySeverity::Error,
                    entity_ids: vec![id.0],
                    entity_names: vec![name.clone()],
                    metric: best_gap,
                    diagnosis: format!(
                        "Entity '{name}' (#{}) floats {:.2}m above nearest support (tolerance {:.2}m)",
                        id.0, best_gap, config.float_tolerance_m
                    ),
                    suggested_fix: format!(
                        "Run `GroundSnap` or `OnTopOf` spatial constraint on '{name}' (#{})",
                        id.0
                    ),
                });
            }
        }
    }

    // 3. Pairwise Interpenetration Check
    if enabled.contains(&VerifyCheckKind::Clearance) {
        let geom_ids: Vec<EntityId> = aabbs.keys().copied().collect();
        for i in 0..geom_ids.len() {
            let a = geom_ids[i];
            if floor_ids.contains(&a) {
                continue;
            }
            let a_exempt = world
                .hecs_entity(a)
                .map(|e| {
                    world.ecs.get::<&CableAndClothComp>(e).is_ok()
                        || world
                            .ecs
                            .get::<&VegetationComp>(e)
                            .ok()
                            .map(|v| v.kind == VegetationKind::SurfaceVine)
                            .unwrap_or(false)
                })
                .unwrap_or(false);
            if a_exempt {
                continue;
            }
            let (alo, ahi, _) = aabbs[&a];
            for &b in &geom_ids[i + 1..] {
                if floor_ids.contains(&b)
                    || world.is_same_or_descendant(a, b)
                    || world.is_same_or_descendant(b, a)
                {
                    continue;
                }
                let b_exempt = world
                    .hecs_entity(b)
                    .map(|e| {
                        world.ecs.get::<&CableAndClothComp>(e).is_ok()
                            || world
                                .ecs
                                .get::<&VegetationComp>(e)
                                .ok()
                                .map(|v| v.kind == VegetationKind::SurfaceVine)
                                .unwrap_or(false)
                    })
                    .unwrap_or(false);
                if b_exempt {
                    continue;
                }
                let (blo, bhi, _) = aabbs[&b];
                let ox = (ahi.x.min(bhi.x) - alo.x.max(blo.x)).max(0.0);
                let oy = (ahi.y.min(bhi.y) - alo.y.max(blo.y)).max(0.0);
                let oz = (ahi.z.min(bhi.z) - alo.z.max(blo.z)).max(0.0);
                let min_overlap = ox.min(oy).min(oz);
                if min_overlap > config.max_penetration_m {
                    let na = entity_name(world, a);
                    let nb = entity_name(world, b);
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::Clearance,
                        severity: VerifySeverity::Warning,
                        entity_ids: vec![a.0, b.0],
                        entity_names: vec![na.clone(), nb.clone()],
                        metric: min_overlap,
                        diagnosis: format!(
                            "Interpenetration ({:.2}m) between '{na}' (#{}) and '{nb}' (#{})",
                            min_overlap, a.0, b.0
                        ),
                        suggested_fix: format!(
                            "Run `MinClearance` or `FlushAgainst` between '{na}' and '{nb}'"
                        ),
                    });
                }
            }
        }
    }

    // 4. Composite Part Connectivity Check (catches detached child/cap parts like paper Fig. 9)
    if enabled.contains(&VerifyCheckKind::Connectivity) {
        for &id in world.entity_ids() {
            let Some(e) = world.hecs_entity(id) else {
                continue;
            };
            let Ok(parent) = world.ecs.get::<&Parent>(e) else {
                continue;
            };
            let pid = parent.0;
            if let (Some(&(clo, chi, _)), Some(&(plo, phi, _))) = (aabbs.get(&id), aabbs.get(&pid)) {
                let gx = (clo.x - phi.x).max(plo.x - chi.x).max(0.0);
                let gy = (clo.y - phi.y).max(plo.y - chi.y).max(0.0);
                let gz = (clo.z - phi.z).max(plo.z - chi.z).max(0.0);
                let gap = (gx * gx + gy * gy + gz * gz).sqrt();
                if gap > config.max_connectivity_gap_m {
                    let cname = entity_name(world, id);
                    let pname = entity_name(world, pid);
                    issues.push(VerifyIssue {
                        kind: VerifyCheckKind::Connectivity,
                        severity: VerifySeverity::Error,
                        entity_ids: vec![id.0, pid.0],
                        entity_names: vec![cname.clone(), pname.clone()],
                        metric: gap,
                        diagnosis: format!(
                            "Child part '{cname}' (#{}) is detached {:.2}m from parent '{pname}' (#{})",
                            id.0, gap, pid.0
                        ),
                        suggested_fix: format!(
                            "Snap '{cname}' onto '{pname}' with `OnTopOf` or `SnapSocket`"
                        ),
                    });
                }
            }
        }
    }

    // 5. Optional Lightweight Static Balance / Center-of-Mass Overhang Probe (`PhysicsStability`)
    if enabled.contains(&VerifyCheckKind::PhysicsStability) {
        for (&id, &(lo, hi, _)) in &aabbs {
            if floor_ids.contains(&id) {
                continue;
            }
            let tags = entity_tags(world, id);
            if is_non_physical_or_exempt_float(world, id, &tags) {
                continue;
            }
            let cx = (lo.x + hi.x) * 0.5;
            let cz = (lo.z + hi.z) * 0.5;
            // Verify center-of-mass XZ projection falls over a supporting footprint
            let is_arch = world
                .hecs_entity(id)
                .and_then(|e| world.ecs.get::<&ArchBuildComp>(e).ok().map(|a| a.kind == engine_splat::proc_generators::ArchKind::Arch))
                .unwrap_or(false);
            let supported_com = is_arch || aabbs.iter().any(|(&oid, &(olo, ohi, _))| {
                if oid == id || world.is_same_or_descendant(oid, id) {
                    return false;
                }
                if cx < olo.x || cx > ohi.x || cz < olo.z || cz > ohi.z {
                    return false;
                }
                let sup_top = terrain_surface_y_at(world, oid, cx, cz).unwrap_or(ohi.y);
                (lo.y - sup_top).abs() <= config.float_tolerance_m + 0.35
            }) || (lo.y - lowest_floor_top).abs() <= config.float_tolerance_m + 0.1;
            if !supported_com {
                let name = entity_name(world, id);
                issues.push(VerifyIssue {
                    kind: VerifyCheckKind::PhysicsStability,
                    severity: VerifySeverity::Warning,
                    entity_ids: vec![id.0],
                    entity_names: vec![name.clone()],
                    metric: lo.y - lowest_floor_top,
                    diagnosis: format!(
                        "Center of mass of '{name}' (#{}) overhangs its support (risk of tipping under gravity)",
                        id.0
                    ),
                    suggested_fix: format!("Center '{name}' over support using `OnTopOf` or `KeepInsideBounds`"),
                });
            }
        }
    }

    // Scene-level SceneIntegrity & ResourceBudget checks
    if enabled.contains(&VerifyCheckKind::SceneIntegrity) && world.entity_count() > 0 {
        if !has_camera {
            issues.push(VerifyIssue {
                kind: VerifyCheckKind::SceneIntegrity,
                severity: VerifySeverity::Info,
                entity_ids: Vec::new(),
                entity_names: Vec::new(),
                metric: 0.0,
                diagnosis: "Scene has no CameraComp entity (runtime Player will fall back to default orbit camera).".into(),
                suggested_fix: "Spawn a MainCamera entity with `camera: { is_primary: true }`.".into(),
            });
        }
        if !has_light {
            issues.push(VerifyIssue {
                kind: VerifyCheckKind::SceneIntegrity,
                severity: VerifySeverity::Info,
                entity_ids: Vec::new(),
                entity_names: Vec::new(),
                metric: 0.0,
                diagnosis: "Scene has no light entities (DirectionalLight/PointLight/SpotLight/RectLight/SkyLight).".into(),
                suggested_fix: "Spawn a DirectionalLightComp (SunLight) or SkyLightComp for proper lighting.".into(),
            });
        }
    }
    if enabled.contains(&VerifyCheckKind::ResourceBudget)
        && !enabled.contains(&VerifyCheckKind::Geometry)
        && total_splats > config.max_splat_budget
    {
        issues.push(VerifyIssue {
            kind: VerifyCheckKind::ResourceBudget,
            severity: VerifySeverity::Warning,
            entity_ids: Vec::new(),
            entity_names: Vec::new(),
            metric: total_splats as f32,
            diagnosis: format!(
                "Scene splat count {total_splats} exceeds budget {}",
                config.max_splat_budget
            ),
            suggested_fix: "Reduce bake resolution or decimate high-density procedural/imported splats.".into(),
        });
    }

    let error_count = issues
        .iter()
        .filter(|i| i.severity == VerifySeverity::Error)
        .count();
    let warning_count = issues
        .iter()
        .filter(|i| i.severity == VerifySeverity::Warning)
        .count();
    let penalty = (error_count as f32 * 18.0) + (warning_count as f32 * 5.0);
    let score = (100.0 - penalty).clamp(0.0, 100.0);
    let passed = error_count == 0;
    let summary = if passed && warning_count == 0 {
        format!(
            "PASS (score {score:.1}/100): {} visual entities, {total_splats} splats, 0 issues",
            aabbs.len()
        )
    } else {
        format!(
            "{} (score {score:.1}/100): {error_count} errors, {warning_count} warnings across {} visual entities ({total_splats} splats)",
            if passed { "PASS_WITH_WARNINGS" } else { "FAIL" },
            aabbs.len()
        )
    };

    VerificationReport {
        passed,
        score,
        error_count,
        warning_count,
        total_entities: world.entity_count(),
        authored_entities,
        prefab_instances_expanded,
        unique_splat_assets: unique_asset_keys.len(),
        visual_entities: aabbs.len(),
        total_splats,
        issues,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout_solver::{EntityRef, SpatialConstraint, solve_spatial_constraints};
    use engine_ecs::world::{EntityBlueprint, SceneMeta};
    use engine_splat::components::ProceduralSdfComp;
    use engine_splat::sdf::SdfShape;

    #[test]
    fn verifier_catches_floating_interpenetration_and_detached_cap_then_passes_after_solver() {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();

        // Ground floor
        let _floor = world.spawn_blueprint(
            EntityBlueprint {
                name: "Floor".into(),
                transform: Transform { pos: [0.0, -0.25, 0.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("sdf", &ProceduralSdfComp {
                shape: SdfShape::Box { half_extents: [5.0, 0.25, 5.0] },
                ..Default::default()
            }),
        );
        // Hydrant body resting on floor
        let body = world.spawn_blueprint(
            EntityBlueprint {
                name: "HydrantBody".into(),
                transform: Transform { pos: [0.0, 0.5, 0.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("sdf", &ProceduralSdfComp {
                shape: SdfShape::Cylinder { radius: 0.25, half_height: 0.5 },
                ..Default::default()
            }),
        );
        // Detached cap hovering 0.6m above parent HydrantBody (paper Fig. 9 classic failure!)
        let cap = world.spawn_blueprint(
            EntityBlueprint {
                name: "HydrantCap".into(),
                parent: Some(body),
                transform: Transform { pos: [0.0, 1.35, 0.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("sdf", &ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.22 },
                ..Default::default()
            }),
        );
        // Floating crate
        let crate_ent = world.spawn_blueprint(
            EntityBlueprint {
                name: "FloatingCrate".into(),
                transform: Transform { pos: [2.0, 2.0, 0.0], ..Default::default() },
                ..Default::default()
            }
            .with_comp("sdf", &ProceduralSdfComp {
                shape: SdfShape::Box { half_extents: [0.4, 0.4, 0.4] },
                ..Default::default()
            }),
        );
        world.rebuild_children_and_transforms();

        let before = verify_scene(&world, &mut assets, &VerificationConfig::default());
        assert!(!before.passed, "Verifier must fail on detached cap + floating crate");
        assert!(
            before.issues.iter().any(|i| i.kind == VerifyCheckKind::Connectivity && i.entity_ids.contains(&cap.0)),
            "Must catch detached HydrantCap: {:?}",
            before.issues
        );
        assert!(
            before.issues.iter().any(|i| i.kind == VerifyCheckKind::Support && i.entity_ids.contains(&crate_ent.0)),
            "Must catch FloatingCrate: {:?}",
            before.issues
        );

        // Agentic local repair using declarative SpatialConstraints!
        let solved = solve_spatial_constraints(
            &world,
            &mut assets,
            &[
                SpatialConstraint::OnTopOf {
                    subject: EntityRef::Id(cap.0),
                    support: EntityRef::Id(body.0),
                    offset_xz: [0.0, 0.0],
                    gap: 0.0,
                },
                SpatialConstraint::GroundSnap {
                    subject: EntityRef::Id(crate_ent.0),
                    margin: 0.0,
                    fallback_y: 0.0,
                },
            ],
            &HashSet::new(),
            8,
        );
        for (eid, patch) in solved.patches {
            world.patch_entity(eid, patch).unwrap();
        }
        world.rebuild_children_and_transforms();

        let after = verify_scene(
            &world,
            &mut assets,
            &VerificationConfig {
                checks: VerifyCheckKind::ALL.to_vec(),
                ..Default::default()
            },
        );
        assert!(
            after.passed && after.score >= 95.0,
            "Repaired scene must pass all 6 checks cleanly: {:?}",
            after
        );

        // State graph must infer `HydrantCap on_top_of HydrantBody`
        let graph = build_scene_state_graph(&world, &mut assets);
        assert!(
            graph
                .relations
                .iter()
                .any(|r| r.subject_id == cap.0 && r.target_id == body.0 && r.relation == "on_top_of"),
            "SceneStateGraph must infer on_top_of relation: {:?}",
            graph.relations
        );
    }

    #[test]
    fn verify_splat_asset_ref_missing_fails_with_geometry_error() {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();
        let eid = world.spawn_blueprint(
            EntityBlueprint {
                name: "BrokenMech".into(),
                ..Default::default()
            }
            .with_comp(
                "splat_asset",
                &SplatAssetRefComp {
                    source_uri: Some("res://assets/splats/does_not_exist.spz".to_string()),
                    ..Default::default()
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let report = verify_scene(
            &world,
            &mut assets,
            &VerificationConfig {
                checks: VerifyCheckKind::ALL.to_vec(),
                ..Default::default()
            },
        );
        assert!(!report.passed, "Missing SplatAssetRefComp must NOT pass verify");
        assert!(
            report.score < 100.0 && report.error_count >= 1,
            "Expected Geometry Error and score penalty, got: {:?}",
            report
        );
        assert!(
            report.issues.iter().any(|i| {
                i.kind == VerifyCheckKind::Geometry
                    && i.severity == VerifySeverity::Error
                    && i.entity_ids.contains(&eid.0)
                    && i.diagnosis.contains("does_not_exist.spz")
            }),
            "Expected Geometry Error diagnosing missing asset, got: {:?}",
            report.issues
        );

        let sg = build_scene_state_graph(&world, &mut assets);
        let node = sg.entities.iter().find(|n| n.id == eid.0).unwrap();
        assert_eq!(node.splat_count, 0);
        assert!(
            node.asset_error
                .as_deref()
                .is_some_and(|e| e.contains("does_not_exist.spz")),
            "State graph must expose asset_error for failed SplatAssetRefComp: {:?}",
            node
        );
    }

    #[test]
    fn scene_integrity_catches_unregistered_ghost_and_missing_vfs_refs() {
        crate::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();

        let mut bp = EntityBlueprint {
            name: "GhostEntity".into(),
            ..Default::default()
        };
        bp.components.insert("arch_builder_typo".into(), serde_json::json!({ "width": 3.0 }));
        bp.components.insert(
            "prefab_ref".into(),
            serde_json::json!({ "source_uri": "res://prefabs/missing.prefab.ron" }),
        );
        // Lenient spawn stores unknown key as __unregistered.arch_builder_typo
        let eid = world.spawn_blueprint(bp);
        let mem_vfs = engine_vfs::DirVfs::new(std::env::temp_dir(), std::env::temp_dir());

        let cfg = VerificationConfig {
            checks: VerifyCheckKind::INTEGRITY_ONLY.to_vec(),
            ..Default::default()
        };
        let rep = verify_scene_with_vfs(&world, &mut assets, Some(&mem_vfs), &cfg);
        assert!(!rep.passed, "SceneIntegrity must fail on ghost component + missing prefab URI");
        assert!(rep.issues.iter().any(|i| {
            i.kind == VerifyCheckKind::SceneIntegrity
                && i.entity_ids.contains(&eid.0)
                && i.diagnosis.contains("arch_builder_typo")
        }));
        assert!(rep.issues.iter().any(|i| {
            i.kind == VerifyCheckKind::SceneIntegrity
                && i.entity_ids.contains(&eid.0)
                && i.diagnosis.contains("missing.prefab.ron")
        }));
    }

    #[test]
    fn verifier_and_state_graph_expand_nested_prefabs_and_catch_cycles() {
        crate::plugins::ensure_builtin_components_registered();
        let tmp = std::env::temp_dir().join(format!(
            "splax_verifier_prefab_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("prefabs")).unwrap();

        // Leaf prefab containing one procedural box SDF
        let leaf_json = serde_json::json!({
            "entities": [{
                "name": "TowerBox",
                "active": true,
                "transform": { "pos": [0.0, 1.0, 0.0], "rot_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "sdf": {
                        "shape": { "Box": { "half_extents": [0.5, 1.0, 0.5] } },
                        "res": 6
                    }
                }
            }]
        });
        std::fs::write(
            tmp.join("prefabs/leaf.prefab.json"),
            serde_json::to_string(&leaf_json).unwrap(),
        )
        .unwrap();

        // Nested prefab referencing leaf prefab twice
        let nested_json = serde_json::json!({
            "entities": [
                {
                    "name": "ChildA",
                    "active": true,
                    "transform": { "pos": [-2.0, 0.0, 0.0], "rot_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "prefab_ref": { "source_uri": "res://prefabs/leaf.prefab.json" } }
                },
                {
                    "name": "ChildB",
                    "active": true,
                    "transform": { "pos": [2.0, 0.0, 0.0], "rot_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "prefab_ref": { "source_uri": "res://prefabs/leaf.prefab.json" } }
                }
            ]
        });
        std::fs::write(
            tmp.join("prefabs/nested.prefab.json"),
            serde_json::to_string(&nested_json).unwrap(),
        )
        .unwrap();

        // Cyclic prefab A -> B -> A
        let cyc_a = serde_json::json!({
            "entities": [{
                "name": "CycA",
                "active": true,
                "components": { "prefab_ref": { "source_uri": "res://prefabs/cyc_b.prefab.json" } }
            }]
        });
        let cyc_b = serde_json::json!({
            "entities": [{
                "name": "CycB",
                "active": true,
                "components": { "prefab_ref": { "source_uri": "res://prefabs/cyc_a.prefab.json" } }
            }]
        });
        std::fs::write(tmp.join("prefabs/cyc_a.prefab.json"), serde_json::to_string(&cyc_a).unwrap()).unwrap();
        std::fs::write(tmp.join("prefabs/cyc_b.prefab.json"), serde_json::to_string(&cyc_b).unwrap()).unwrap();

        let vfs = engine_vfs::DirVfs::new(tmp.clone(), tmp.clone());
        let mut world = GameWorld::new(SceneMeta::default());
        let mut assets = AssetServer::new();
        for i in 0..5 {
            world.spawn_blueprint(
                EntityBlueprint {
                    name: format!("Cluster_{i}"),
                    transform: Transform { pos: [i as f32 * 8.0, 0.0, 0.0], ..Default::default() },
                    ..Default::default()
                }
                .with_comp("prefab_ref", &PrefabRefComp {
                    source_uri: "res://prefabs/nested.prefab.json".into(),
                    ..Default::default()
                }),
            );
        }

        let cfg = VerificationConfig {
            checks: VerifyCheckKind::INTEGRITY_ONLY.to_vec(),
            ..Default::default()
        };
        let rep = verify_scene_with_vfs(&world, &mut assets, Some(&vfs), &cfg);
        assert!(rep.passed, "Nested prefab verification should pass: {:?}", rep.issues);
        assert_eq!(world.entity_count(), 5, "Verifier must NOT mutate caller's GameWorld");
        assert_eq!(rep.authored_entities, 5);
        assert_eq!(rep.visual_entities, 10, "5 clusters * 2 leaves = 10 visual entities");
        assert!(rep.total_splats > 0, "Expanded prefab leaves must contribute splats");
        assert_eq!(rep.prefab_instances_expanded, 20, "5 * (2 nested + 2 leaf) = 20 transient children");

        let sg = build_scene_state_graph_with_vfs(&world, &mut assets, Some(&vfs));
        assert_eq!(sg.total_splats, rep.total_splats);
        assert_eq!(sg.entities.len(), 25);

        // Opt-out `expand_prefabs: false` matches legacy authored-only behavior
        let mut cfg_no_exp = cfg.clone();
        cfg_no_exp.expand_prefabs = false;
        let rep_no_exp = verify_scene_with_vfs(&world, &mut assets, Some(&vfs), &cfg_no_exp);
        assert_eq!(rep_no_exp.visual_entities, 0);
        assert_eq!(rep_no_exp.total_splats, 0);

        // Add cyclic prefab alongside valid prefabs: must catch cycle AND still count valid siblings!
        world.spawn_blueprint(
            EntityBlueprint {
                name: "BadCycle".into(),
                ..Default::default()
            }
            .with_comp("prefab_ref", &PrefabRefComp {
                source_uri: "res://prefabs/cyc_a.prefab.json".into(),
                ..Default::default()
            }),
        );
        let rep_cyc = verify_scene_with_vfs(&world, &mut assets, Some(&vfs), &cfg);
        assert!(!rep_cyc.passed, "Cyclic prefab must fail SceneIntegrity");
        assert_eq!(rep_cyc.visual_entities, 10, "Valid sibling prefabs must still be counted");
        assert!(rep_cyc.issues.iter().any(|i| i.diagnosis.contains("Cyclic PrefabRefComp")));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
