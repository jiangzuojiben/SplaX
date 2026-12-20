//! Runtime bridge connecting `engine-cinematics` (`VirtualCameraComp`, `CameraBrainComp`, `SequencerComp`)
//! to `EngineHost` ECS worlds, `AnimPlayerComp`,
//! `DirectionalLightComp` / `RenderSettings`, `AudioEngine`, `LuauRuntime`, and offline trailer export.

use crate::host::EngineHost;
use engine_anim::AnimPlayerComp;
use engine_cinematics::{
    CameraAimMode, CameraBodyMode, CameraBrainComp, CameraBrainRuntime, CameraDebugTelemetry,
    CameraWorldInput, ExternalCameraPose, ResolvedCameraPose, SequenceAsset, SequenceEvalOutput,
    SequenceImpulse, SequencerComp, TrackBinding, VirtualCameraComp, VirtualCameraSnapshot,
    evaluate_sequence_scrub, step_sequencer,
};
use engine_curve::{ArcLengthLut, Easing, SplineComp};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, EffectiveActive, EntityId, GlobalTransform, Name,
    PointLightComp, RectLightComp, SpotLightComp, Tags, Transform,
};
use engine_ecs::world::GameWorld;
use crate::script_shim::{
    MAX_SPRING_ARM_PROBES_PER_FRAME, ScriptCameraAction, ScriptSequenceAction,
    SpringArmProbeProvider,
};
use engine_scene::spatial::WorldSpatialCache;
use engine_splat::PixelMaterialComp;
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

static NEXT_PROBE_CALL_GEN: AtomicU64 = AtomicU64::new(1);

/// Immutable read-only spatial probe snapshot published into `ACTIVE_PROBE_SNAPSHOT` (and injected
/// into `LuauRuntime`) before entering any script hook. Allows both Native `mlua` and Web WASM/JS
/// synchronous callbacks to query `WorldSpatialCache` without re-borrowing `&mut EngineHost` or
/// retaining stale references after script exit!
/// Cached read-only world surface snapshot (built lazily ONLY on `wasm32` when `play_spatial_cache_dirty`
/// is set — ZERO `TerrainComp` / `EnvironmentFieldComp` grid cloning on Native or clean frames!).
/// Matches Native 5-level surface priority including `DestructibleVoxelComp`.
pub struct WorldSurfaceSnapshot {
    pub explicit_entity_surfaces: HashMap<u64, String>,
    pub pixel_entity_surfaces: HashMap<u64, String>,
    pub destruct_volumes: HashMap<u64, (Mat4, engine_destruct::DestructibleVoxelComp)>,
    pub terrains: Vec<(u64, Mat4, engine_terrain::TerrainComp)>,
    pub chem_fields: Vec<(u64, engine_chemistry::EnvironmentFieldComp)>,
    pub custom_providers: Vec<Arc<dyn engine_contact::SurfaceProvider>>,
}

impl WorldSurfaceSnapshot {
    pub fn build(
        world: &GameWorld,
        custom_providers: Vec<Arc<dyn engine_contact::SurfaceProvider>>,
        metallic_fallback: Option<(f32, &str)>,
    ) -> Arc<Self> {
        let mut explicit_entity_surfaces = HashMap::new();
        for (_, (&id, sm)) in world
            .ecs
            .query::<(&EntityId, &engine_contact::SurfaceMaterialComp)>()
            .iter()
        {
            let s = sm.material.trim();
            if !s.is_empty() {
                explicit_entity_surfaces.insert(id.0, s.to_ascii_lowercase());
            }
        }
        let mut pixel_entity_surfaces = HashMap::new();
        for (_, (&id, pm)) in world.ecs.query::<(&EntityId, &PixelMaterialComp)>().iter() {
            if let Some(ref s) = pm.surface_material {
                let t = s.trim();
                if !t.is_empty() {
                    pixel_entity_surfaces.insert(id.0, t.to_ascii_lowercase());
                    continue;
                }
            }
            if let Some((thr, surf)) = metallic_fallback {
                if pm.metallic >= thr {
                    pixel_entity_surfaces.insert(id.0, surf.to_string());
                }
            }
        }
        let mut destruct_volumes = HashMap::new();
        for (_, (&id, dv, gt_opt, tr_opt)) in world
            .ecs
            .query::<(
                &EntityId,
                &engine_destruct::DestructibleVoxelComp,
                Option<&GlobalTransform>,
                Option<&Transform>,
            )>()
            .iter()
        {
            let global = gt_opt
                .map(|g| g.0)
                .or_else(|| tr_opt.map(|t| t.to_mat4()))
                .unwrap_or(Mat4::IDENTITY);
            destruct_volumes.insert(id.0, (global, dv.clone()));
        }
        let mut terrains: Vec<(u64, Mat4, engine_terrain::TerrainComp)> = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &engine_terrain::TerrainComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, &gt, tc))| eff.0.then(|| (id.0, gt.0, tc.clone())))
            .collect();
        terrains.sort_unstable_by_key(|(id, _, _)| *id);
        let mut chem_fields: Vec<(u64, engine_chemistry::EnvironmentFieldComp)> = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &engine_chemistry::EnvironmentFieldComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, ef))| eff.0.then(|| (id.0, ef.clone())))
            .collect();
        chem_fields.sort_unstable_by_key(|(id, _)| *id);

        Arc::new(Self {
            explicit_entity_surfaces,
            pixel_entity_surfaces,
            destruct_volumes,
            terrains,
            chem_fields,
            custom_providers,
        })
    }

    /// Resolve world surface material at `pos` with optional `entity_hint` matching Native 5-level priority
    /// (`CustomProvider -> ChemistryField -> explicit SurfaceMaterialComp -> solid DestructibleVoxelComp -> PixelMaterialComp/metallic -> Terrain -> "stone"`).
    pub fn resolve_surface(&self, pos: [f32; 3], entity_hint: Option<u64>) -> String {
        for prov in &self.custom_providers {
            if let Some(mat) = prov.resolve_surface(pos, entity_hint) {
                let t = mat.trim();
                if !t.is_empty() {
                    return t.to_ascii_lowercase();
                }
            }
        }
        for (_, ef) in &self.chem_fields {
            if let Some(ref grid) = ef.runtime_grid {
                let sample = grid.sample_world(pos[0], pos[2]);
                if sample.cell.frost > 0.35 {
                    return "ice".into();
                } else if sample.cell.moisture > 0.45 {
                    return "water".into();
                } else if sample.cell.oil > 0.35 {
                    return "oil".into();
                }
            }
        }
        if let Some(eid) = entity_hint {
            if let Some(mat) = self.explicit_entity_surfaces.get(&eid) {
                if !mat.is_empty() {
                    return mat.clone();
                }
            }
            if let Some((global, dv)) = self.destruct_volumes.get(&eid) {
                let local = global.inverse().transform_point3(Vec3::from(pos));
                let vol = dv.volume_cow();
                if let Some([vx, vy, vz]) = vol.local_to_voxel(local) {
                    let mat_kind = vol.get(vx, vy, vz);
                    if mat_kind.is_solid() {
                        return format!("{mat_kind:?}").to_ascii_lowercase();
                    }
                }
            }
            if let Some(mat) = self.pixel_entity_surfaces.get(&eid) {
                if !mat.is_empty() {
                    return mat.clone();
                }
            }
        }
        for (_, gt, tc) in &self.terrains {
            let sample = tc.sample_world(*gt, pos[0], pos[2]);
            if sample.is_underwater {
                return "water".into();
            }
            if let Some(layer) = tc.effective_biomes_slice().get(sample.biome_id as usize) {
                return layer.effective_surface_material().into();
            }
        }
        "stone".into()
    }
}

pub struct RuntimeSpatialProbeSnapshot {
    pub cache: Arc<WorldSpatialCache>,
    pub children_map: HashMap<u64, Vec<u64>>,
    pub call_gen: u64,
    /// Shared per-display-frame atomic probe counter owned by `EngineHost` so `on_frame`, `on_tick`,
    /// `on_late_frame`, Native, and Web all enforce ONE combined 16-probe display-frame budget.
    pub calls_used: Arc<AtomicU32>,
    /// Cached Web-only surface snapshot (`None` on Native — zero grid clones!).
    pub surface_snapshot: Option<Arc<WorldSurfaceSnapshot>>,
    /// Cached read-only ContactMatrixRegistry for Rust-exact Web `ctx.contact.preview`.
    pub contact_registry: Option<Arc<engine_contact::ContactMatrixRegistry>>,
}

impl RuntimeSpatialProbeSnapshot {
    pub fn build(
        world: &GameWorld,
        cache: Arc<WorldSpatialCache>,
        calls_used: Arc<AtomicU32>,
        surface_snapshot: Option<Arc<WorldSurfaceSnapshot>>,
        contact_registry: Option<Arc<engine_contact::ContactMatrixRegistry>>,
    ) -> Arc<Self> {
        let mut children_map = HashMap::new();
        for (_, (&id, ch)) in world
            .ecs
            .query::<(&EntityId, &engine_ecs::components::Children)>()
            .iter()
        {
            if !ch.0.is_empty() {
                children_map.insert(id.0, ch.0.iter().map(|c| c.0).collect());
            }
        }
        Arc::new(Self {
            cache,
            children_map,
            call_gen: NEXT_PROBE_CALL_GEN.fetch_add(1, Ordering::Relaxed),
            calls_used,
            surface_snapshot,
            contact_registry,
        })
    }

    pub fn resolve_surface(&self, pos: [f32; 3], entity_hint: Option<u64>) -> Option<String> {
        self.surface_snapshot
            .as_ref()
            .map(|s| s.resolve_surface(pos, entity_hint))
    }

    fn collect_ignore_subtrees(&self, roots: &[u64]) -> HashSet<EntityId> {
        let mut visited = HashSet::with_capacity(roots.len() * 4);
        let mut stack: Vec<u64> = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !visited.insert(EntityId(id)) {
                continue;
            }
            if let Some(children) = self.children_map.get(&id) {
                for &c in children {
                    if !visited.contains(&EntityId(c)) {
                        stack.push(c);
                    }
                }
            }
        }
        visited
    }

    /// Execute a quota-enforced probe against this immutable snapshot (used by Web WASM/JS callbacks).
    pub fn probe_with_quota(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        probe_radius: f32,
        collision_mask: u32,
        ignore_entities: &[u64],
    ) -> Option<f32> {
        let prev = self.calls_used.fetch_add(1, Ordering::Relaxed);
        if prev >= MAX_SPRING_ARM_PROBES_PER_FRAME {
            return None;
        }
        self.probe_spring_arm(
            origin,
            dir,
            max_dist,
            probe_radius,
            collision_mask,
            ignore_entities,
        )
    }
}

impl SpringArmProbeProvider for RuntimeSpatialProbeSnapshot {
    fn try_consume_frame_quota(&self) -> Option<bool> {
        let prev = self.calls_used.fetch_add(1, Ordering::Relaxed);
        Some(prev >= MAX_SPRING_ARM_PROBES_PER_FRAME)
    }

    fn probe_spring_arm(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        probe_radius: f32,
        collision_mask: u32,
        ignore_entities: &[u64],
    ) -> Option<f32> {
        let ignore = self.collect_ignore_subtrees(ignore_entities);
        self.cache.probe_spring_arm_safe_center_dist(
            Vec3::from(origin),
            Vec3::from(dir),
            max_dist,
            probe_radius,
            collision_mask,
            &ignore,
        )
    }
}

thread_local! {
    static ACTIVE_PROBE_SNAPSHOT: RefCell<Option<Arc<RuntimeSpatialProbeSnapshot>>> =
        const { RefCell::new(None) };
}

/// RAII guard publishing `ACTIVE_PROBE_SNAPSHOT` for the duration of a script hook call and
/// automatically revoking it on drop (including unwind), guaranteeing zero stale references!
pub struct ProbeSnapshotGuard {
    expected_gen: u64,
}

impl ProbeSnapshotGuard {
    pub fn install(snapshot: Arc<RuntimeSpatialProbeSnapshot>) -> Self {
        let expected_gen = snapshot.call_gen;
        ACTIVE_PROBE_SNAPSHOT.with(|slot| {
            *slot.borrow_mut() = Some(snapshot);
        });
        Self { expected_gen }
    }
}

impl Drop for ProbeSnapshotGuard {
    fn drop(&mut self) {
        ACTIVE_PROBE_SNAPSHOT.with(|slot| {
            let mut b = slot.borrow_mut();
            if b.as_ref().is_some_and(|s| s.call_gen == self.expected_gen) {
                *b = None;
            }
        });
    }
}

/// Synchronous read-only entry point for Web WASM/JS `globalThis.__splaxProbeSpringArm` callbacks.
/// Reads ONLY the independently published `ACTIVE_PROBE_SNAPSHOT` (never re-borrows `&mut EngineHost`),
/// enforces the per-frame 16-query quota, and returns `None` outside an active script hook!
pub fn probe_active_spring_arm_snapshot(
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    probe_radius: f32,
    collision_mask: u32,
    ignore_entities: &[u64],
) -> Option<f32> {
    let snap = ACTIVE_PROBE_SNAPSHOT.with(|slot| slot.borrow().clone())?;
    snap.probe_with_quota(
        origin,
        dir,
        max_dist,
        probe_radius,
        collision_mask,
        ignore_entities,
    )
}

/// Synchronous read-only entry point for Web WASM/JS `globalThis.__splaxSpatialCast` (`ctx.world.raycast`
/// & `ctx.world.sphere_cast`), using the exact same `WorldSpatialCache` SDF/Terrain/subtree/tag solver as Native!
/// Return `Some(Some(hit))` on hit, `Some(None)` on legitimate miss, or `None` when no active
/// spatial snapshot is published (allowing JS bridge to distinguish miss from unavailable).
pub fn cast_active_spatial_snapshot_checked(
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    radius: f32,
    ignore_entities: &[u64],
    ignore_subtrees: &[u64],
    ignore_tags: &[String],
) -> Option<Option<(Option<u64>, [f32; 3], [f32; 3], f32)>> {
    let snap = ACTIVE_PROBE_SNAPSHOT.with(|slot| slot.borrow().clone())?;
    let ign_ents: Vec<EntityId> = ignore_entities.iter().copied().map(EntityId).collect();
    let ign_subs: Vec<EntityId> = ignore_subtrees.iter().copied().map(EntityId).collect();
    let ignore = snap
        .cache
        .expand_exclusions(&ign_ents, &ign_subs, ignore_tags);
    let hit = snap
        .cache
        .sphere_cast_detailed(
            Vec3::from(origin),
            Vec3::from(dir),
            max_dist,
            radius.max(0.0),
            &ignore,
        )
        .map(|h| {
            (
                Some(h.entity_id.0),
                h.pos.to_array(),
                h.normal.to_array(),
                h.distance,
            )
        });
    Some(hit)
}

pub fn cast_active_spatial_snapshot(
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
    radius: f32,
    ignore_entities: &[u64],
    ignore_subtrees: &[u64],
    ignore_tags: &[String],
) -> Option<(Option<u64>, [f32; 3], [f32; 3], f32)> {
    cast_active_spatial_snapshot_checked(
        origin,
        dir,
        max_dist,
        radius,
        ignore_entities,
        ignore_subtrees,
        ignore_tags,
    )?
}

/// Synchronous read-only entry point for Web WASM/JS `globalThis.__splaxResolveSurface` (`ctx.contact.resolve_surface`).
pub fn resolve_active_surface_snapshot(pos: [f32; 3], entity_hint: Option<u64>) -> Option<String> {
    let snap = ACTIVE_PROBE_SNAPSHOT.with(|slot| slot.borrow().clone())?;
    snap.resolve_surface(pos, entity_hint)
}

/// Synchronous read-only entry point for Web WASM/JS `globalThis.__splaxPreviewContact` (`ctx.contact.preview`),
/// delegating directly to Rust `ContactMatrixRegistry::resolve` for exact Curve1D, [0.1, 2.0] clamp,
/// rumble scaling, and surface switch title-casing parity with Native.
pub fn preview_active_contact_snapshot(
    mut ev: engine_contact::ContactEvent,
) -> Option<Option<engine_contact::ContactResponsePlan>> {
    let snap = ACTIVE_PROBE_SNAPSHOT.with(|slot| slot.borrow().clone())?;
    let reg = snap.contact_registry.as_ref()?;
    if ev.surface_a.trim().is_empty() {
        ev.surface_a = snap
            .resolve_surface(ev.pos, ev.entity_a)
            .unwrap_or_else(|| "stone".to_string());
    }
    if ev.surface_b.trim().is_empty() {
        ev.surface_b = snap
            .resolve_surface(ev.pos, ev.entity_b)
            .unwrap_or_else(|| "stone".to_string());
    }
    Some(reg.resolve(&ev))
}

/// JSON wrapper around `preview_active_contact_snapshot` so L4 `splax-player-web` does not need a
/// direct dependency on `engine-contact` while still invoking exact Rust `ContactMatrixRegistry::resolve`.
pub fn preview_active_contact_snapshot_json(ev_json: &str) -> Option<String> {
    let ev: engine_contact::ContactEvent = serde_json::from_str(ev_json).ok()?;
    match preview_active_contact_snapshot(ev)? {
        Some(plan) => Some(
            serde_json::json!({
                "available": true,
                "plan": {
                    "matched_layer": plan.matched_layer,
                    "matched_rule_index": plan.matched_rule_index,
                    "surface_a": plan.surface_a,
                    "surface_b": plan.surface_b,
                    "kind": plan.kind.as_str(),
                    "intensity": plan.intensity,
                    "vfx_recipe": plan.vfx_recipe,
                    "audio_event": plan.audio_event,
                    "surface_switch_group": plan.surface_switch_group,
                    "surface_switch_state": plan.surface_switch_state,
                    "rumble": plan.rumble,
                    "gameplay_cue": plan.gameplay_cue,
                    "has_contact_mark": plan.contact_mark.is_some(),
                    "custom_params": plan.custom_params,
                    "tags": plan.tags,
                }
            })
            .to_string(),
        ),
        None => Some(r#"{"available":true,"plan":null}"#.to_string()),
    }
}

struct CachedSequenceEntry {
    mtime: Option<SystemTime>,
    file_len: Option<u64>,
    asset: Arc<SequenceAsset>,
}

static SEQUENCE_ASSET_CACHE: OnceLock<Mutex<HashMap<String, CachedSequenceEntry>>> =
    OnceLock::new();

/// Recorded impulse event emitted by a Level Sequencer (used for `sequence_manifest.json` & tests).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CinematicsEventRecord {
    pub sim_time: f32,
    pub seq_time: f32,
    pub kind: String,
    pub name: String,
    pub entity: Option<u64>,
    pub detail: serde_json::Value,
}

/// Per-frame telemetry entry written into `sequence_manifest.json` by `splax seq render`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SequenceManifestFrame {
    pub frame: u32,
    pub time: f32,
    pub file: String,
    pub active_camera: Option<u64>,
    pub camera_eye: [f32; 3],
    pub camera_target: [f32; 3],
    pub fov_y_deg: f32,
    pub roll_deg: f32,
    pub events: Vec<CinematicsEventRecord>,
}

/// Complete manifest exported alongside PNG frames / Contact Sheet / WAV sidecar.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SequenceManifest {
    pub sequence_name: String,
    pub duration: f32,
    pub fps: f32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub contact_sheet: Option<String>,
    pub audio_wav: Option<String>,
    pub frames: Vec<SequenceManifestFrame>,
}

/// Options for headless deterministic offline sequence trailer rendering (`splax seq render`).
#[derive(Clone, Debug)]
pub struct SequenceRenderOptions {
    pub sequencer_entity: Option<EntityId>,
    pub sequence_asset: Option<SequenceAsset>,
    pub out_dir: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub warmup_frames: u32,
    pub sheet_cols: Option<u32>,
    pub audio_wav: Option<PathBuf>,
    pub write_frames: bool,
}

impl Default for SequenceRenderOptions {
    fn default() -> Self {
        Self {
            sequencer_entity: None,
            sequence_asset: None,
            out_dir: PathBuf::from("out_seq"),
            width: 640,
            height: 360,
            fps: 12.0,
            warmup_frames: 2,
            sheet_cols: Some(4),
            audio_wav: None,
            write_frames: true,
        }
    }
}

/// Resolve a portable `TrackBinding` against any `GameWorld`.
pub fn resolve_track_binding(
    world: &GameWorld,
    self_entity: EntityId,
    binding: &TrackBinding,
) -> Option<EntityId> {
    match binding {
        TrackBinding::SelfEntity => Some(self_entity),
        TrackBinding::EntityId(id) => {
            let eid = EntityId(*id);
            world.hecs_entity(eid).map(|_| eid)
        }
        TrackBinding::EntityName(target_name) => {
            let mut best: Option<EntityId> = None;
            for (_, (&id, nm)) in world.ecs.query::<(&EntityId, &Name)>().iter() {
                if nm.0.eq_ignore_ascii_case(target_name)
                    && best.map(|b| id.0 < b.0).unwrap_or(true)
                {
                    best = Some(id);
                }
            }
            best
        }
        TrackBinding::Tag(tag) => {
            let mut best: Option<EntityId> = None;
            for (_, (&id, tags)) in world.ecs.query::<(&EntityId, &Tags)>().iter() {
                if tags.has(tag) && best.map(|b| id.0 < b.0).unwrap_or(true) {
                    best = Some(id);
                }
            }
            best
        }
    }
}

fn parse_easing_name(name: &str) -> Easing {
    match name.trim().to_ascii_lowercase().as_str() {
        "linear" => Easing::Linear,
        "ease_in" | "easein" | "quad_in" => Easing::EaseIn,
        "ease_out" | "easeout" | "quad_out" => Easing::EaseOut,
        "ease_in_out" | "easeinout" | "smoothstep" => Easing::EaseInOut,
        "step" | "cut" => Easing::Step,
        _ => Easing::EaseInOut,
    }
}

impl EngineHost {
    /// Load a `.seq.ron` asset from the sandboxed project VFS (`res://...`) or filesystem path,
    /// returning a cached `Arc<SequenceAsset>` keyed by `(vfs_root, uri, mtime, file_len)` so
    /// 60 Hz Sequencer ticks perform zero disk reads and zero RON parses!
    pub fn load_sequence_arc_from_vfs(&self, uri: &str) -> Option<Arc<SequenceAsset>> {
        let trimmed = uri.trim();
        if trimmed.is_empty() || trimmed.starts_with("inline://") {
            return None;
        }
        let vfs_key = self
            .project
            .vfs
            .project_root()
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| {
                self.project
                    .pak_path
                    .as_ref()
                    .map(|p| format!("pak:{}", p.display()))
            })
            .unwrap_or_else(|| format!("vfs:{:p}", Arc::as_ptr(&self.project.vfs) as *const ()));
        let cache_key = format!("{vfs_key}|{trimmed}");

        let meta_path = self
            .project
            .vfs
            .resolve_native_path(trimmed)
            .or_else(|| {
                let p = Path::new(trimmed);
                p.exists().then(|| p.to_path_buf())
            });
        let (cur_mtime, cur_len) = meta_path
            .as_deref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| (m.modified().ok(), Some(m.len())))
            .unwrap_or((None, None));

        let cache = SEQUENCE_ASSET_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(entry) = guard.get(&cache_key) {
                if entry.mtime == cur_mtime && entry.file_len == cur_len {
                    return Some(Arc::clone(&entry.asset));
                }
            }
        }

        let mut loaded: Option<SequenceAsset> = None;
        if let Ok(src) = self.project.vfs.read_res_string(trimmed) {
            if let Ok(mut asset) = SequenceAsset::from_ron(&src) {
                asset.sanitize();
                loaded = Some(asset);
            }
        }
        if loaded.is_none() {
            let p = Path::new(trimmed);
            if p.exists() {
                if let Ok(src) = std::fs::read_to_string(p) {
                    if let Ok(mut asset) = SequenceAsset::from_ron(&src) {
                        asset.sanitize();
                        loaded = Some(asset);
                    }
                }
            }
        }

        let arc = Arc::new(loaded?);
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 256 {
                guard.clear();
            }
            guard.insert(
                cache_key,
                CachedSequenceEntry {
                    mtime: cur_mtime,
                    file_len: cur_len,
                    asset: Arc::clone(&arc),
                },
            );
        }
        Some(arc)
    }

    /// Load a `.seq.ron` asset from the sandboxed project VFS (`res://...`) or filesystem path.
    pub fn load_sequence_from_vfs(&self, uri: &str) -> Option<SequenceAsset> {
        self.load_sequence_arc_from_vfs(uri).map(|a| (*a).clone())
    }

    fn resolve_sequencer_asset_arc(&self, comp: &SequencerComp) -> Option<Arc<SequenceAsset>> {
        if !comp.sequence_uri.trim().is_empty() {
            if let Some(a) = self.load_sequence_arc_from_vfs(&comp.sequence_uri) {
                return Some(a);
            }
        }
        comp.inline_asset.as_ref().map(|a| Arc::new(a.clone()))
    }

    /// Resolve a `SequencerComp`'s `SequenceAsset` (preferring VFS URI if present, else inline asset).
    pub fn resolve_sequencer_asset(&self, comp: &SequencerComp) -> Option<SequenceAsset> {
        self.resolve_sequencer_asset_arc(comp).map(|a| (*a).clone())
    }

    /// List all `VirtualCameraComp` entities (plus legacy `CameraComp` mapped as priority-0 fallback).
    pub fn list_virtual_cameras(&self) -> Vec<VirtualCameraSnapshot> {
        let world = self.active_world();
        let active_id = self.camera_brain.active_vcam;
        let mut out = Vec::new();
        for (_, (&id, &eff, nm, vc)) in world
            .ecs
            .query::<(&EntityId, &EffectiveActive, Option<&Name>, &VirtualCameraComp)>()
            .iter()
        {
            let name = nm
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Entity_{}", id.0));
            out.push(VirtualCameraSnapshot {
                entity_id: id.0,
                name,
                priority: vc.priority,
                enabled: vc.enabled && eff.0,
                is_active: active_id == Some(id.0),
                player_index: vc.player_index,
                projection: vc.lens.projection,
                fov_y_deg: vc.lens.fov_y_deg,
                roll_deg: vc.lens.roll_deg,
            });
        }
        for (_, (&id, &eff, nm, cc, vc_opt)) in world
            .ecs
            .query::<(
                &EntityId,
                &EffectiveActive,
                Option<&Name>,
                &CameraComp,
                Option<&VirtualCameraComp>,
            )>()
            .iter()
        {
            if vc_opt.is_some() {
                continue;
            }
            let name = nm
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Entity_{}", id.0));
            out.push(VirtualCameraSnapshot {
                entity_id: id.0,
                name,
                priority: 0,
                enabled: eff.0,
                is_active: active_id == Some(id.0),
                player_index: 0,
                projection: cc.projection,
                fov_y_deg: cc.fov_y_deg,
                roll_deg: 0.0,
            });
        }
        out.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.entity_id.cmp(&b.entity_id)));
        out
    }

    /// Activate auto-playing `SequencerComp` entities when entering Play mode.
    pub fn start_auto_play_sequencers(&mut self) {
        self.camera_brain.reset();
        self.cinematics_events.clear();
        self.edit_seq_preview_camera = None;
        self.edit_seq_preview_settings = None;
        if let Some(ref mut pw) = self.play_world {
            for (_, (&eff, seq)) in pw
                .ecs
                .query_mut::<(&EffectiveActive, &mut SequencerComp)>()
            {
                if !eff.0 {
                    continue;
                }
                seq.reset_runtime();
                if seq.auto_play {
                    seq.runtime.playing = true;
                    seq.runtime.direction = 1.0;
                }
            }
        }
    }

    /// Apply Luau `ctx.camera.*` virtual-camera actions and `ctx.sequence.*` actions.
    pub fn apply_script_cinematics_actions(
        &mut self,
        cam_actions: &[ScriptCameraAction],
        seq_actions: &[ScriptSequenceAction],
    ) {
        for act in cam_actions {
            match act {
                ScriptCameraAction::SetVirtualPriority { entity, priority } => {
                    if let Some(ref mut pw) = self.play_world {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut vc) = pw.ecs.get::<&mut VirtualCameraComp>(e) {
                                vc.priority = *priority;
                            }
                        }
                    }
                }
                ScriptCameraAction::BlendTo {
                    entity,
                    duration,
                    easing,
                } => {
                    self.camera_brain.request_blend(
                        entity.0,
                        *duration,
                        parse_easing_name(easing),
                    );
                }
                ScriptCameraAction::AddTrauma { amount } => {
                    self.camera_brain.add_trauma(*amount);
                }
                ScriptCameraAction::SetDolly { entity, path_t } => {
                    if let Some(ref mut pw) = self.play_world {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut vc) = pw.ecs.get::<&mut VirtualCameraComp>(e) {
                                if let CameraBodyMode::DollyOnSpline {
                                    path_t: ref mut pt, ..
                                } = vc.body
                                {
                                    *pt = path_t.clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                }
                ScriptCameraAction::SetVirtualPose {
                    entity,
                    eye,
                    target,
                    fov_y_deg,
                    roll_deg,
                } => {
                    let entity_gen = self
                        .play_world
                        .as_ref()
                        .and_then(|pw| pw.hecs_entity(*entity))
                        .map(|e| e.to_bits().get());
                    self.external_vcam_poses.insert(
                        entity.0,
                        ExternalCameraPose {
                            eye: *eye,
                            target: *target,
                            fov_y_deg: *fov_y_deg,
                            roll_deg: *roll_deg,
                        },
                    );
                    self.external_vcam_pose_meta
                        .insert(entity.0, (self.scene_epoch, entity_gen));
                }
                ScriptCameraAction::SetMoveBasisYaw { yaw_deg } => {
                    self.move_basis_yaw_override = *yaw_deg;
                }
                _ => {}
            }
        }

        if let Some(ref mut pw) = self.play_world {
            for act in seq_actions {
                match act {
                    ScriptSequenceAction::Play { entity } => {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(e) {
                                seq.runtime.playing = true;
                                seq.runtime.completed = false;
                                if seq.runtime.direction == 0.0 {
                                    seq.runtime.direction = 1.0;
                                }
                            }
                        }
                    }
                    ScriptSequenceAction::Pause { entity } => {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(e) {
                                seq.runtime.playing = false;
                            }
                        }
                    }
                    ScriptSequenceAction::Stop { entity } => {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(e) {
                                seq.reset_runtime();
                            }
                        }
                        self.camera_brain.clear_forced_vcam();
                    }
                    ScriptSequenceAction::Seek { entity, time } => {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(e) {
                                seq.runtime.time = time.max(0.0);
                                seq.runtime.prev_time = seq.runtime.time;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Step all active `SequencerComp`s and the Cinemachine `CameraBrainRuntime` in `play_world`
    /// using the same `dt` for both Sequencer and CameraBrain.
    pub fn step_sequencers_and_camera_brain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
    ) {
        self.step_sequencers_and_camera_brain_split(device, queue, dt, dt);
    }

    /// Step all active `SequencerComp`s at fixed `seq_dt` and `CameraBrainRuntime` by exact
    /// continuous-ledger `cam_dt` so high-refresh frames (120/144/240 Hz) never double-advance
    /// camera blend or trauma timers.
    pub fn step_sequencers_and_camera_brain_split(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        seq_dt: f32,
        cam_dt: f32,
    ) {
        let dt = seq_dt;
        let Some(mut pw) = self.play_world.take() else {
            return;
        };

        let mut any_transform_changed = false;
        let mut all_outputs: Vec<(EntityId, SequenceEvalOutput)> = Vec::new();

        // 1. Step all active SequencerComp entities via sparse hecs query (checking playing BEFORE loading .seq.ron!)
        let mut seq_ids: Vec<(EntityId, engine_ecs::hecs::Entity)> = pw
            .ecs
            .query::<(&EntityId, &EffectiveActive, &SequencerComp)>()
            .iter()
            .filter_map(|(e, (&id, &eff, seq))| {
                (eff.0 && (seq.runtime.playing || seq.runtime.time > 0.0 || seq.auto_play))
                    .then_some((id, e))
            })
            .collect();
        seq_ids.sort_unstable_by_key(|(id, _)| id.0);

        for (sid, se) in seq_ids {
            let asset_opt = pw
                .ecs
                .get::<&SequencerComp>(se)
                .ok()
                .and_then(|s| self.resolve_sequencer_asset_arc(&s));
            let Some(asset) = asset_opt else {
                continue;
            };
            let resolver = |uri: &str| self.load_sequence_from_vfs(uri);
            let eval_out = {
                let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(se) else {
                    continue;
                };
                if !seq.runtime.playing && seq.runtime.time <= 0.0 && !seq.auto_play {
                    continue;
                }
                step_sequencer(&mut seq, &asset, dt, &resolver)
            };
            all_outputs.push((sid, eval_out));
        }

        // 2. Apply State + Impulse outputs onto play_world, AudioEngine, CameraBrain, and RenderSettings
        let mut settings_changed = false;
        for (sid, out) in all_outputs {
            let mut cam_override_lens: Option<(EntityId, Option<f32>, Option<f32>)> = None;
            if let Some(ref cut) = out.camera_cut {
                if let Some(cam_eid) = resolve_track_binding(&pw, sid, &cut.camera_binding) {
                    self.camera_brain
                        .request_blend(cam_eid.0, cut.blend_in_sec, cut.blend_easing);
                    if cut.trauma_impulse > 1e-4 {
                        self.camera_brain.add_trauma(cut.trauma_impulse);
                    }
                    cam_override_lens =
                        Some((cam_eid, cut.fov_override, cut.roll_deg_override));
                }
            }
            if let Some((cam_eid, fov_o, roll_o)) = cam_override_lens {
                if let Some(ce) = pw.hecs_entity(cam_eid) {
                    if let Ok(mut vc) = pw.ecs.get::<&mut VirtualCameraComp>(ce) {
                        if let Some(fov) = fov_o {
                            vc.lens.fov_y_deg = fov.clamp(10.0, 140.0);
                        }
                        if let Some(roll) = roll_o {
                            vc.lens.roll_deg = roll.clamp(-180.0, 180.0);
                        }
                    }
                }
            }

            if self.apply_sequence_state_to_world(&mut pw, sid, &out, &mut settings_changed) {
                any_transform_changed = true;
            }

            // Dispatch forward-crossing impulses
            for imp in &out.impulses {
                self.dispatch_sequence_impulse(&mut pw, sid, out.evaluated_time, imp);
            }
        }

        if any_transform_changed {
            pw.rebuild_children_and_transforms();
            self.sync_play_world_instances_o1(queue, &pw);
            self.play_world_visuals_dirty = true;
            self.play_spatial_cache_dirty = true;
        }
        let _ = settings_changed;

        // 3. Step Cinemachine CameraBrainRuntime by exact ledger `cam_dt`
        self.step_camera_brain_for_world(&pw, cam_dt);

        self.play_world = Some(pw);
    }

    fn apply_sequence_state_to_world(
        &mut self,
        world: &mut GameWorld,
        seq_entity: EntityId,
        out: &SequenceEvalOutput,
        settings_changed: &mut bool,
    ) -> bool {
        let mut transform_changed = false;

        // Transform tracks (TRS keyframes or SplineRail progress)
        for tr_ev in &out.transforms {
            let Some(eid) = resolve_track_binding(world, seq_entity, &tr_ev.binding) else {
                continue;
            };
            let spline_sample = tr_ev
                .spline_rail_binding
                .as_ref()
                .zip(tr_ev.spline_t)
                .and_then(|(sb, st)| {
                    let sp_id = resolve_track_binding(world, seq_entity, sb)?;
                    let se = world.hecs_entity(sp_id)?;
                    let global = world
                        .ecs
                        .get::<&GlobalTransform>(se)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    let sp = world.ecs.get::<&SplineComp>(se).ok()?;
                    let lut = sp.lut_readonly();
                    Some(lut.sample_normalized(st).transform_world(global))
                });
            if let Some(e) = world.hecs_entity(eid) {
                if let Ok(mut tr) = world.ecs.get::<&mut Transform>(e) {
                    if let Some(ws) = spline_sample {
                        tr.pos = ws.pos;
                        transform_changed = true;
                    }
                    if let Some(p) = tr_ev.pos {
                        tr.pos = p;
                        transform_changed = true;
                    }
                    if let Some(r) = tr_ev.rot_deg {
                        tr.rot_deg = r;
                        transform_changed = true;
                    }
                    if let Some(s) = tr_ev.scale {
                        tr.scale = s;
                        transform_changed = true;
                    }
                }
            }
        }

        // Skeletal animation tracks (deterministic absolute clip time)
        for anim_ev in &out.skeletal_anims {
            let Some(eid) = resolve_track_binding(world, seq_entity, &anim_ev.binding) else {
                continue;
            };
            if let Some(e) = world.hecs_entity(eid) {
                if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                    ap.current_state = anim_ev.clip_name.clone();
                    ap.default_clip = Some(anim_ev.clip_name.clone());
                    ap.state_time = anim_ev.local_time;
                }
            }
        }

        // Lighting & RenderSettings tracks
        for ls in &out.lighting_styles {
            if let Some(ref b) = ls.binding {
                if let Some(eid) = resolve_track_binding(world, seq_entity, b) {
                    if let Some(e) = world.hecs_entity(eid) {
                        if let Ok(mut dl) = world.ecs.get::<&mut DirectionalLightComp>(e) {
                            if let Some(i) = ls.light_intensity {
                                dl.intensity = i.max(0.0);
                            }
                            if let Some(c) = ls.light_color {
                                dl.color = c;
                            }
                        }
                        if let Ok(mut pl) = world.ecs.get::<&mut PointLightComp>(e) {
                            if let Some(i) = ls.light_intensity {
                                pl.intensity = i.max(0.0);
                            }
                            if let Some(c) = ls.light_color {
                                pl.color = c;
                            }
                        }
                        if let Ok(mut sl) = world.ecs.get::<&mut SpotLightComp>(e) {
                            if let Some(i) = ls.light_intensity {
                                sl.intensity = i.max(0.0);
                            }
                            if let Some(c) = ls.light_color {
                                sl.color = c;
                            }
                        }
                        if let Ok(mut rl) = world.ecs.get::<&mut RectLightComp>(e) {
                            if let Some(i) = ls.light_intensity {
                                rl.intensity = i.max(0.0);
                            }
                            if let Some(c) = ls.light_color {
                                rl.color = c;
                            }
                        }
                        if ls.emissive_intensity.is_some() || ls.emissive_color.is_some() {
                            if let Ok(mut mat) = world.ecs.get::<&mut PixelMaterialComp>(e) {
                                if let Some(ei) = ls.emissive_intensity {
                                    mat.emissive_intensity = ei.max(0.0);
                                }
                                if let Some(ec) = ls.emissive_color {
                                    mat.emissive_color = [
                                        ec[0].max(0.0),
                                        ec[1].max(0.0),
                                        ec[2].max(0.0),
                                    ];
                                }
                                transform_changed = true;
                            }
                        }
                    }
                }
            }
            if let Some(ev) = ls.exposure_ev {
                self.state.settings.post.exposure_ev100 = ev;
                *settings_changed = true;
            }
            if let Some(bi) = ls.bloom_intensity {
                self.state.settings.post.bloom_intensity = bi.max(0.0);
                *settings_changed = true;
            }
            if let Some(fd) = ls.fog_density {
                self.state.settings.volumetric_fog.density = fd.max(0.0);
                *settings_changed = true;
            }
            if let Some(az) = ls.sun_azimuth_deg {
                self.state.settings.sun_azimuth_deg = az;
                *settings_changed = true;
            }
            if let Some(el) = ls.sun_elevation_deg {
                self.state.settings.sun_elevation_deg = el;
                *settings_changed = true;
            }
        }

        // Audio RTPC tracks
        for rtpc in &out.audio_rtpcs {
            let ent = rtpc
                .binding
                .as_ref()
                .and_then(|b| resolve_track_binding(world, seq_entity, b))
                .map(|id| id.0);
            let _ = self.audio.set_rtpc(&rtpc.rtpc_name, rtpc.value, ent);
        }

        transform_changed
    }

    fn dispatch_sequence_impulse(
        &mut self,
        world: &mut GameWorld,
        seq_entity: EntityId,
        seq_time: f32,
        imp: &SequenceImpulse,
    ) {
        let sim_time = self.clock.sim_time;
        match imp {
            SequenceImpulse::Vfx { binding, event } => {
                let target_eid = binding
                    .as_ref()
                    .and_then(|b| resolve_track_binding(world, seq_entity, b));
                let world_pos = target_eid
                    .and_then(|id| world.hecs_entity(id))
                    .and_then(|e| world.ecs.get::<&GlobalTransform>(e).ok())
                    .map(|g| g.0.transform_point3(Vec3::from(event.pos_offset)).to_array())
                    .unwrap_or(event.pos_offset);
                // M2+M3 Synergy: spawn live `.vfx.ron` recipe into `EngineHost::vfx`!
                if self.vfx.resolve_recipe(&event.recipe_uri).is_none() {
                    self.load_vfx_recipe_from_vfs(&event.recipe_uri);
                }
                if self
                    .vfx
                    .spawn_recipe(
                        &event.recipe_uri,
                        None,
                        Vec3::from(world_pos),
                        Vec3::from(event.normal),
                        event.scale,
                    )
                    .is_some()
                {
                    self.vfx_stats.recipes_spawned =
                        self.vfx_stats.recipes_spawned.saturating_add(1);
                    self.vfx_stats.last_vfx_recipe = Some(event.recipe_uri.clone());
                }
                self.cinematics_events.push(CinematicsEventRecord {
                    sim_time,
                    seq_time,
                    kind: "vfx".into(),
                    name: event.recipe_uri.clone(),
                    entity: target_eid.map(|id| id.0),
                    detail: serde_json::json!({
                        "pos": world_pos,
                        "normal": event.normal,
                        "scale": event.scale,
                    }),
                });
            }
            SequenceImpulse::Audio { binding, event } => {
                let target_eid = binding
                    .as_ref()
                    .and_then(|b| resolve_track_binding(world, seq_entity, b));
                let pos = target_eid
                    .and_then(|id| world.hecs_entity(id))
                    .and_then(|e| world.ecs.get::<&GlobalTransform>(e).ok())
                    .map(|g| g.0.w_axis.truncate().to_array())
                    .unwrap_or([0.0; 3]);
                let obj_id = target_eid.map(|id| id.0).unwrap_or(0);
                if let (Some(sg), Some(ss)) = (&event.switch_group, &event.switch_state) {
                    let _ = self.audio.set_switch(sg, ss, obj_id);
                }
                if let (Some(stg), Some(stv)) = (&event.state_group, &event.state_value) {
                    let _ = self.audio.set_state(stg, stv);
                }
                let spatial = engine_audio::VoiceSpatialParams {
                    is_3d: true,
                    transform: engine_audio::AudioTransform3D {
                        pos,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                // Post via event_map or synthesize an audible cue fallback so offline WAV always has real signal!
                let posted = self
                    .audio
                    .post_event(&event.event_name, Some(obj_id), Some(spatial.clone()));
                if posted.is_err() {
                    let _ = self.audio.play_native(engine_audio::PlayVoiceRequest {
                        entity_id: Some(obj_id),
                        label: event.event_name.clone(),
                        source: engine_audio::AudioStreamSource::Procedural {
                            preset: engine_audio::SynthPreset::GateRumble,
                        },
                        bus: "SFX".into(),
                        volume_db: -4.0,
                        pitch_scale: 0.92,
                        looping: false,
                        spatial,
                    });
                }
                self.cinematics_events.push(CinematicsEventRecord {
                    sim_time,
                    seq_time,
                    kind: "audio".into(),
                    name: event.event_name.clone(),
                    entity: target_eid.map(|id| id.0),
                    detail: serde_json::json!({ "pos": pos }),
                });
            }
            SequenceImpulse::EventMarker { binding, marker } => {
                let target_eid = binding
                    .as_ref()
                    .and_then(|b| resolve_track_binding(world, seq_entity, b));
                // M2+M3 Synergy: dispatch optional Material ContactEvent directly into ContactMatrix!
                if let (Some(sa), Some(sb)) =
                    (&marker.contact_surface_a, &marker.contact_surface_b)
                {
                    let pos = target_eid
                        .and_then(|id| world.hecs_entity(id))
                        .and_then(|e| world.ecs.get::<&GlobalTransform>(e).ok())
                        .map(|g| g.0.w_axis.truncate().to_array())
                        .unwrap_or([0.0; 3]);
                    let kind = marker
                        .contact_kind
                        .as_deref()
                        .and_then(engine_contact::ContactKind::parse)
                        .unwrap_or(engine_contact::ContactKind::Impact);
                    let mut cues = Vec::new();
                    let _ = self.dispatch_contact_event_in_world(
                        world,
                        sim_time,
                        engine_contact::ContactEvent {
                            pos,
                            normal: [0.0, 1.0, 0.0],
                            surface_a: sa.clone(),
                            surface_b: sb.clone(),
                            kind,
                            impulse: 7.5,
                            entity_a: target_eid.map(|id| id.0),
                            entity_b: None,
                            player_index: Some(0),
                            ..Default::default()
                        },
                        0,
                        &mut cues,
                    );
                    for cue in &cues {
                        crate::audio::dispatch_gameplay_cue_audio(
                            world,
                            &mut self.audio,
                            cue,
                            &self.project.manifest.audio.cue_routing,
                        );
                    }
                }
                self.cinematics_events.push(CinematicsEventRecord {
                    sim_time,
                    seq_time,
                    kind: "event_marker".into(),
                    name: marker.event_name.clone(),
                    entity: target_eid.map(|id| id.0),
                    detail: serde_json::json!({
                        "payload": marker.payload_json,
                        "contact_surface_a": marker.contact_surface_a,
                        "contact_surface_b": marker.contact_surface_b,
                        "contact_kind": marker.contact_kind,
                    }),
                });
            }
        }
    }

    /// Obtain a clean cached `Arc<WorldSpatialCache>` for Play mode (O(1) `Arc::clone` when clean;
    /// reuses unchanged `Arc<HeightfieldGrid>` allocations on rebuild).
    pub(crate) fn ensure_play_spatial_cache(&mut self, world: &GameWorld) -> Arc<WorldSpatialCache> {
        if !self.play_spatial_cache_dirty {
            if let Some(ref cached) = self.play_spatial_cache {
                return Arc::clone(cached);
            }
        }
        let rebuilt = Arc::new(WorldSpatialCache::build_reusing(
            world,
            self.play_spatial_cache.as_deref(),
        ));
        self.play_spatial_cache = Some(Arc::clone(&rebuilt));
        self.surface_data_revision = self.surface_data_revision.wrapping_add(1);
        self.play_surface_snapshot = None;
        self.play_spatial_cache_dirty = false;
        rebuilt
    }

    /// Build & install an immutable `RuntimeSpatialProbeSnapshot` for the duration of a script hook,
    /// returning an RAII guard that automatically revokes the active slot on drop.
    /// N05: On Native, skips building the Web-only `WorldSurfaceSnapshot` completely (zero grid clones!).
    /// On `wasm32`, caches `Arc<WorldSurfaceSnapshot>` behind `(contact_matrix_version, surface_data_revision)`
    /// so chemistry/voxel/terrain/spatial mutations invalidate cleanly without per-hook grid cloning.
    pub(crate) fn publish_probe_snapshot_for_world(
        &mut self,
        world: &GameWorld,
    ) -> ProbeSnapshotGuard {
        let cache = self.ensure_play_spatial_cache(world);
        #[cfg(target_arch = "wasm32")]
        let (surface_snap, contact_reg) = {
            let ver = self.contacts.registry.version();
            let surf_rev = self.surface_data_revision;
            let surf = match &self.play_surface_snapshot {
                Some((cached_ver, cached_rev, s))
                    if *cached_ver == ver && *cached_rev == surf_rev =>
                {
                    Arc::clone(s)
                }
                _ => {
                    let metallic_fb = self
                        .contacts
                        .registry
                        .metallic_fallback()
                        .map(|(thr, s)| (thr, s.to_string()));
                    let metallic_fb_ref = metallic_fb.as_ref().map(|(thr, s)| (*thr, s.as_str()));
                    let built = WorldSurfaceSnapshot::build(
                        world,
                        self.contacts.custom_providers.clone(),
                        metallic_fb_ref,
                    );
                    self.play_surface_snapshot = Some((ver, surf_rev, Arc::clone(&built)));
                    built
                }
            };
            let reg = match &self.cached_contact_registry_arc {
                Some((cached_ver, r)) if *cached_ver == ver => Arc::clone(r),
                _ => {
                    let built = Arc::new(self.contacts.registry.clone());
                    self.cached_contact_registry_arc = Some((ver, Arc::clone(&built)));
                    built
                }
            };
            (Some(surf), Some(reg))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (surface_snap, contact_reg): (
            Option<Arc<WorldSurfaceSnapshot>>,
            Option<Arc<engine_contact::ContactMatrixRegistry>>,
        ) = (None, None);

        let snap = RuntimeSpatialProbeSnapshot::build(
            world,
            cache,
            Arc::clone(&self.frame_probe_calls),
            surface_snap,
            contact_reg,
        );
        self.scripts
            .set_spring_arm_probe_provider(Some(snap.clone() as Arc<dyn SpringArmProbeProvider>));
        ProbeSnapshotGuard::install(snap)
    }

    /// Filter `external_vcam_poses` so stale poses from a previous `scene_epoch` or despawned/reused
    /// entity generation can never leak into `CameraBrainRuntime`.
    fn validated_external_vcam_poses(&self, world: &GameWorld) -> HashMap<u64, ExternalCameraPose> {
        let mut out = HashMap::with_capacity(self.external_vcam_poses.len());
        for (&eid, pose) in &self.external_vcam_poses {
            if let Some(&(pose_epoch, pose_gen)) = self.external_vcam_pose_meta.get(&eid) {
                if pose_epoch != self.scene_epoch {
                    continue;
                }
                if let Some(expected_gen) = pose_gen {
                    let cur_gen = world
                        .hecs_entity(EntityId(eid))
                        .map(|e| e.to_bits().get());
                    if cur_gen != Some(expected_gen) {
                        continue;
                    }
                }
            }
            out.insert(eid, pose.clone());
        }
        out
    }

    /// Step `CameraBrainRuntime` against `world` (collecting active `VirtualCameraComp`s,
    /// `CameraBrainComp`, referenced transforms + ECS generation tokens, splines, and external poses).
    pub fn step_camera_brain_for_world(
        &mut self,
        world: &GameWorld,
        dt: f32,
    ) -> Option<ResolvedCameraPose> {
        let valid_poses = self.validated_external_vcam_poses(world);
        eval_camera_brain_on_world(
            &mut self.camera_brain,
            world,
            dt,
            &valid_poses,
        )
    }

    /// Read-only Edit-mode preview of the highest-priority `VirtualCameraComp` without mutating
    /// `self.camera_brain`. Used by Studio's `RunTime` window and `preview_game_camera` in Edit mode.
    pub fn evaluate_camera_brain_preview(&self, world: &GameWorld) -> Option<ResolvedCameraPose> {
        let mut transient = CameraBrainRuntime::default();
        let valid_poses = self.validated_external_vcam_poses(world);
        eval_camera_brain_on_world(&mut transient, world, 0.0, &valid_poses)
    }

    /// Return the latest generic `CameraDebugTelemetry` recorded by `CameraBrainRuntime`.
    pub fn active_camera_telemetry(&self) -> Option<CameraDebugTelemetry> {
        self.camera_brain.last_telemetry.clone()
    }

    /// Non-destructive Edit-mode Sequencer scrub preview: clones `self.state.world` onto a transient
    /// preview world, evaluates pure State tracks `f(t)` (zero Impulse triggers, zero Undo mutation!),
    /// updates live GPU instances + transient preview camera & render settings.
    pub fn preview_sequence_scrub_edit(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        seq_entity: EntityId,
        time: f32,
    ) -> Result<SequenceEvalOutput, String> {
        let Some(se) = self.state.world.hecs_entity(seq_entity) else {
            return Err(format!("Sequencer entity {} not found", seq_entity.0));
        };
        let (seq_uri, asset) = {
            let Ok(seq) = self.state.world.ecs.get::<&SequencerComp>(se) else {
                return Err(format!("Entity {} has no SequencerComp", seq_entity.0));
            };
            let asset = self
                .resolve_sequencer_asset(&seq)
                .ok_or_else(|| "Sequencer has no resolved SequenceAsset".to_string())?;
            (seq.sequence_uri.clone(), asset)
        };
        let resolver = |uri: &str| self.load_sequence_from_vfs(uri);
        let eval_out = evaluate_sequence_scrub(&asset, &seq_uri, time, &resolver);

        // Clone world cleanly without mutating `self.state.world` or `self.state.settings`!
        let mut preview_world = self.state.world.clone_snapshot();
        let saved_settings = self.state.settings.clone();
        let mut settings_changed = false;
        let _ = self.apply_sequence_state_to_world(
            &mut preview_world,
            seq_entity,
            &eval_out,
            &mut settings_changed,
        );
        let preview_settings = if settings_changed {
            Some(self.state.settings.clone())
        } else {
            None
        };
        self.state.settings = saved_settings;
        preview_world.rebuild_children_and_transforms();
        self.sync_play_world_instances_o1(queue, &preview_world);

        // Evaluate preview camera pose if CameraCut or VirtualCamera exists
        if let Some(ref cut) = eval_out.camera_cut {
            if let Some(cam_eid) = resolve_track_binding(&preview_world, seq_entity, &cut.camera_binding) {
                let mut temp_brain = engine_cinematics::CameraBrainRuntime::default();
                temp_brain.request_blend(cam_eid.0, 0.0, Easing::Linear);
                let saved_brain = std::mem::replace(&mut self.camera_brain, temp_brain);
                let pose = self.step_camera_brain_for_world(&preview_world, 0.0);
                self.camera_brain = saved_brain;
                if let Some(mut p) = pose {
                    if let Some(fov) = cut.fov_override {
                        p.fov_y_deg = fov;
                    }
                    if let Some(roll) = cut.roll_deg_override {
                        p.roll_deg = roll;
                    }
                    self.edit_seq_preview_camera = Some(p.to_orbit_camera());
                }
            }
        }
        self.edit_seq_preview_settings = preview_settings;
        self.edit_anim_preview_active = true;
        Ok(eval_out)
    }

    /// Clear non-destructive Edit-mode Sequencer scrub preview and restore `self.state.world` instances in O(1).
    pub fn clear_edit_seq_preview(&mut self, queue: &wgpu::Queue) {
        self.edit_seq_preview_camera = None;
        self.edit_seq_preview_settings = None;
        if self.edit_anim_preview_active && !self.mode.is_playing() {
            self.edit_anim_preview_active = false;
            self.edit_anim_preview_bones.clear();
            let world_clone = self.state.world.clone_snapshot();
            self.sync_play_world_instances_o1(queue, &world_clone);
        }
    }

    /// Headless deterministic offline Level Sequencer trailer exporter (`splax seq render`):
    /// exports PNG frame sequence, optional Contact Sheet PNG, `sequence_manifest.json`,
    /// and optional synchronized offline-mixed `.wav` sidecar!
    pub fn render_sequence_offline(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        opts: &SequenceRenderOptions,
    ) -> Result<SequenceManifest, String> {
        std::fs::create_dir_all(&opts.out_dir)
            .map_err(|e| format!("Failed to create output dir: {e}"))?;

        let fps = opts.fps.clamp(1.0, 120.0);
        let dt = 1.0 / fps;
        let width = opts.width.clamp(64, 3840);
        let height = opts.height.clamp(64, 2160);
        let pscale = self.state.settings.effective_pixel_scale();
        self.renderer
            .ensure_virtual_size(device, width, height, pscale);

        // Locate target sequencer entity (or inject temporary one if an external SequenceAsset was supplied)
        let mut seq_entity = opts.sequencer_entity;
        if seq_entity.is_none() {
            let mut best: Option<EntityId> = None;
            for (_, (&id, _)) in self.state.world.ecs.query::<(&EntityId, &SequencerComp)>().iter()
            {
                if best.map(|b| id.0 < b.0).unwrap_or(true) {
                    best = Some(id);
                }
            }
            seq_entity = best;
        }

        let asset = if let Some(ref explicit) = opts.sequence_asset {
            explicit.clone()
        } else if let Some(sid) = seq_entity {
            let e = self
                .state
                .world
                .hecs_entity(sid)
                .ok_or_else(|| format!("Sequencer entity {} not found", sid.0))?;
            let sc = self
                .state
                .world
                .ecs
                .get::<&SequencerComp>(e)
                .map_err(|_| format!("Entity {} has no SequencerComp", sid.0))?;
            self.resolve_sequencer_asset(&sc)
                .ok_or_else(|| "Sequencer has no valid SequenceAsset".to_string())?
        } else {
            return Err("No SequencerComp found in scene and no --seq asset provided".into());
        };

        let duration = asset.duration.max(dt);
        let frame_count = ((duration * fps).ceil() as u32).max(1);

        let capture_audio = opts.audio_wav.is_some();
        if capture_audio {
            self.audio.begin_offline_capture();
        }

        // Enter Play mode cleanly for deterministic isolated rendering
        self.enter_play();
        if let Some(ref mut pw) = self.play_world {
            if let Some(sid) = seq_entity {
                if let Some(e) = pw.hecs_entity(sid) {
                    if let Ok(mut sc) = pw.ecs.get::<&mut SequencerComp>(e) {
                        sc.inline_asset = Some(asset.clone());
                        sc.reset_runtime();
                        sc.runtime.playing = true;
                        sc.runtime.direction = 1.0;
                    }
                }
            } else {
                let mut sc = SequencerComp {
                    sequence_uri: String::new(),
                    inline_asset: Some(asset.clone()),
                    auto_play: true,
                    play_rate: 1.0,
                    loop_mode_override: None,
                    runtime: Default::default(),
                };
                sc.runtime.playing = true;
                sc.runtime.direction = 1.0;
                let bp = engine_ecs::world::EntityBlueprint {
                    name: "__OfflineSequencer".into(),
                    ..Default::default()
                }
                .with_comp("sequencer", &sc);
                let _ = pw.spawn_blueprint(bp);
            }
        }

        // Optional warmup ticks for exposure / GI convergence
        for _ in 0..opts.warmup_frames {
            self.flush_pending_gpu_state(device, queue);
        }

        let sample_rate = self.audio.mix_rate().max(22_050);
        let total_audio_est = (((frame_count as f64) * (sample_rate as f64)) / (fps as f64))
            .round()
            .max(1.0) as usize;
        let mut all_audio_frames: Vec<engine_audio::AudioFrame> = if capture_audio {
            Vec::with_capacity(total_audio_est)
        } else {
            Vec::new()
        };

        let mut rendered_frames: Vec<(u32, u32, Vec<u8>)> = Vec::new();
        let mut manifest_frames: Vec<SequenceManifestFrame> = Vec::with_capacity(frame_count as usize);

        let loop_res: Result<(), String> = (|| {
            for f in 0..frame_count {
                let ev_start = self.cinematics_events.len();
                self.step_sim(1, Some(dt));
                self.flush_pending_gpu_state(device, queue);

                // Mix exact synchronized offline audio block for this frame when `--audio-wav` is requested
                if capture_audio {
                    let target_total =
                        (((f as u64 + 1) as f64) * (sample_rate as f64) / (fps as f64)).round()
                            as usize;
                    let block_len = target_total.saturating_sub(all_audio_frames.len()).max(1);
                    let start = all_audio_frames.len();
                    all_audio_frames.resize(start + block_len, engine_audio::AudioFrame::ZERO);
                    if let Ok(mut core) = self.audio.core.lock() {
                        core.mix_block(&mut all_audio_frames[start..start + block_len]);
                    }
                }

                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let (rw, rh, rgba) = self.renderer.render_frame_to_rgba8(
                    device,
                    queue,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    self.clock.sim_time,
                    2,
                );
                let fname = format!("frame_{:06}.png", f + 1);
                if opts.write_frames {
                    let fpath = opts.out_dir.join(&fname);
                    let img = image::RgbaImage::from_raw(rw, rh, rgba.clone())
                        .ok_or_else(|| "Invalid RGBA buffer size".to_string())?;
                    img.save(&fpath)
                        .map_err(|e| format!("Failed saving {}: {e}", fpath.display()))?;
                }
                if opts.sheet_cols.is_some() {
                    rendered_frames.push((rw, rh, rgba));
                }

                let frame_events = self.cinematics_events[ev_start..].to_vec();
                manifest_frames.push(SequenceManifestFrame {
                    frame: f + 1,
                    time: (f as f32) * dt,
                    file: fname,
                    active_camera: self.camera_brain.active_vcam,
                    camera_eye: eff_cam.eye_position().to_array(),
                    camera_target: eff_cam.target.to_array(),
                    fov_y_deg: eff_cam.fov_y_deg,
                    roll_deg: eff_cam.roll_rad.to_degrees(),
                    events: frame_events,
                });
            }
            Ok(())
        })();

        // Always restore Play state before resuming hardware audio, even if frame I/O failed
        self.stop_play();
        if capture_audio {
            self.audio.end_offline_capture();
        }
        loop_res?;

        // Stitch Contact Sheet PNG if `--sheet-cols` is specified
        let mut contact_sheet_path = None;
        if let Some(cols) = opts.sheet_cols {
            let cols = cols.clamp(1, 16);
            if !rendered_frames.is_empty() {
                let (fw, fh, _) = rendered_frames[0];
                let rows = ((rendered_frames.len() as u32) + cols - 1) / cols;
                let mut sheet = image::RgbaImage::from_pixel(
                    fw * cols,
                    fh * rows,
                    image::Rgba([14, 16, 22, 255]),
                );
                for (idx, (w, h, rgba)) in rendered_frames.iter().enumerate() {
                    let cx = (idx as u32 % cols) * fw;
                    let cy = (idx as u32 / cols) * fh;
                    if let Some(tile) = image::RgbaImage::from_raw(*w, *h, rgba.clone()) {
                        image::imageops::overlay(&mut sheet, &tile, cx as i64, cy as i64);
                    }
                }
                let spath = opts.out_dir.join("contact_sheet.png");
                sheet
                    .save(&spath)
                    .map_err(|e| format!("Failed saving contact_sheet.png: {e}"))?;
                contact_sheet_path = Some(spath.to_string_lossy().to_string());
            }
        }

        // Write synchronized offline-mixed WAV sidecar if requested
        let mut wav_out_str = None;
        if let Some(ref wav_path) = opts.audio_wav {
            if let Some(parent) = wav_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            engine_audio::codec::write_wav_file(wav_path, &all_audio_frames, sample_rate)?;
            wav_out_str = Some(wav_path.to_string_lossy().to_string());
        }

        let manifest = SequenceManifest {
            sequence_name: asset.name.clone(),
            duration,
            fps,
            width,
            height,
            frame_count,
            contact_sheet: contact_sheet_path,
            audio_wav: wav_out_str,
            frames: manifest_frames,
        };
        let manifest_path = opts.out_dir.join("sequence_manifest.json");
        let manifest_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("Failed to serialize sequence_manifest.json: {e}"))?;
        std::fs::write(&manifest_path, manifest_json)
            .map_err(|e| format!("Failed to write sequence_manifest.json: {e}"))?;

        Ok(manifest)
    }
}

fn eval_camera_brain_on_world(
    brain: &mut CameraBrainRuntime,
    world: &GameWorld,
    dt: f32,
    external_poses: &HashMap<u64, ExternalCameraPose>,
) -> Option<ResolvedCameraPose> {
    // O(1) immediate early-exit when no VirtualCameraComp exists in the scene; clear any stale pose!
    if world.ecs.query::<&VirtualCameraComp>().iter().next().is_none() {
        brain.clear_active_pose();
        return None;
    }

    let mut virtual_cameras: Vec<(u64, String, VirtualCameraComp)> = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, Option<&Name>, &VirtualCameraComp)>()
        .iter()
        .filter_map(|(_, (&id, &eff, nm, vc))| {
            if !eff.0 {
                return None;
            }
            let name = nm
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("VCam_{}", id.0));
            Some((id.0, name, vc.clone()))
        })
        .collect();
    if virtual_cameras.is_empty() {
        brain.clear_active_pose();
        return None;
    }
    virtual_cameras.sort_unstable_by_key(|(id, _, _)| *id);

    // Collect active CameraBrainComp (last by EntityId wins, matching entity_ids() order)
    let mut brain_cfg = CameraBrainComp::default();
    let mut best_brain_id: Option<u64> = None;
    for (_, (&id, &eff, bc)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &CameraBrainComp)>()
        .iter()
    {
        if eff.0 && best_brain_id.map(|b| id.0 >= b).unwrap_or(true) {
            best_brain_id = Some(id.0);
            brain_cfg = bc.clone();
        }
    }

    // Legacy `CameraComp` mapped as priority-0 fallback when VirtualCameras exist
    let mut legacy_cams: Vec<(u64, String, VirtualCameraComp)> = world
        .ecs
        .query::<(
            &EntityId,
            &EffectiveActive,
            Option<&Name>,
            &CameraComp,
            Option<&VirtualCameraComp>,
        )>()
        .iter()
        .filter_map(|(_, (&id, &eff, nm, cc, vc_opt))| {
            if !eff.0 || vc_opt.is_some() {
                return None;
            }
            let name = nm
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("LegacyCam_{}", id.0));
            let mut vc = VirtualCameraComp::default();
            vc.priority = 0;
            vc.lens.projection = cc.projection;
            vc.lens.fov_y_deg = cc.fov_y_deg;
            vc.lens.ortho_half_height = cc.ortho_half_height;
            vc.lens.near = cc.near;
            vc.lens.far = cc.far;
            vc.lens.pixel_snap = false;
            Some((id.0, name, vc))
        })
        .collect();
    legacy_cams.sort_unstable_by_key(|(id, _, _)| *id);
    virtual_cameras.extend(legacy_cams);

    // Populate ONLY transforms, ECS generation tokens & splines actually referenced by active virtual cameras!
    let mut entity_transforms: HashMap<u64, Mat4> =
        HashMap::with_capacity(virtual_cameras.len() * 3);
    let mut entity_generations: HashMap<u64, u64> =
        HashMap::with_capacity(virtual_cameras.len() * 3);
    let mut splines: HashMap<u64, (Mat4, ArcLengthLut)> = HashMap::new();

    let lookup_entity = |eid: u64| -> Option<(Mat4, u64)> {
        let e = world.hecs_entity(EntityId(eid))?;
        let mat = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|gt| gt.0)
            .or_else(|_| world.ecs.get::<&Transform>(e).map(|t| t.to_mat4()))
            .unwrap_or(Mat4::IDENTITY);
        Some((mat, e.to_bits().get()))
    };

    let mut insert_ref = |eid: u64| -> Option<Mat4> {
        if let Some(&m) = entity_transforms.get(&eid) {
            return Some(m);
        }
        let (m, generation) = lookup_entity(eid)?;
        entity_transforms.insert(eid, m);
        entity_generations.insert(eid, generation);
        Some(m)
    };

    for (cid, _, vc) in &virtual_cameras {
        insert_ref(*cid);
        match vc.body {
            CameraBodyMode::Fixed | CameraBodyMode::External => {}
            CameraBodyMode::FollowTarget { target_entity, .. } => {
                insert_ref(target_entity);
            }
            CameraBodyMode::DollyOnSpline {
                spline_entity,
                auto_dolly_target,
                ..
            } => {
                let sg = insert_ref(spline_entity).unwrap_or(Mat4::IDENTITY);
                if !splines.contains_key(&spline_entity)
                    && world.is_effective_active(EntityId(spline_entity))
                {
                    if let Some(se) = world.hecs_entity(EntityId(spline_entity)) {
                        if let Ok(sp) = world.ecs.get::<&SplineComp>(se) {
                            splines.insert(spline_entity, (sg, (*sp.lut_readonly()).clone()));
                        }
                    }
                }
                if let Some(tid) = auto_dolly_target {
                    insert_ref(tid);
                }
            }
        }
        if let CameraAimMode::LookAtTarget { target_entity, .. } = vc.aim {
            insert_ref(target_entity);
        }
    }

    let input = CameraWorldInput {
        entity_transforms: &entity_transforms,
        entity_generations: &entity_generations,
        splines: &splines,
        virtual_cameras: &virtual_cameras,
        external_poses,
    };
    brain.step(dt, &brain_cfg, &input)
}

/// `WorldSpatialCache`-backed implementation of `SpatialQueryProvider` injected into `LuauRuntime`
/// so logic-layer scripts (third-person cameras, AI sightlines, weapons) run exact SDF + Terrain
/// raycasts & sphere-casts with subtree and tag exclusions without coupling `engine-script` to `engine-scene`.
struct WorldSpatialQueryBridge {
    cache: engine_scene::spatial::WorldSpatialCache,
}

impl crate::script_shim::SpatialQueryProvider for WorldSpatialQueryBridge {
    fn raycast(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        filter: &crate::script_shim::SpatialCastFilter,
    ) -> Option<crate::script_shim::SpatialCastHit> {
        let ignore = self.cache.expand_exclusions(
            &filter.ignore_entities,
            &filter.ignore_subtrees,
            &filter.ignore_tags,
        );
        self.cache
            .sphere_cast_detailed(Vec3::from(origin), Vec3::from(dir), max_dist, 0.0, &ignore)
            .map(|h| crate::script_shim::SpatialCastHit {
                entity: Some(h.entity_id),
                pos: h.pos.to_array(),
                normal: h.normal.to_array(),
                distance: h.distance,
            })
    }

    fn sphere_cast(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        radius: f32,
        filter: &crate::script_shim::SpatialCastFilter,
    ) -> Option<crate::script_shim::SpatialCastHit> {
        let ignore = self.cache.expand_exclusions(
            &filter.ignore_entities,
            &filter.ignore_subtrees,
            &filter.ignore_tags,
        );
        self.cache
            .sphere_cast_detailed(Vec3::from(origin), Vec3::from(dir), max_dist, radius, &ignore)
            .map(|h| crate::script_shim::SpatialCastHit {
                entity: Some(h.entity_id),
                pos: h.pos.to_array(),
                normal: h.normal.to_array(),
                distance: h.distance,
            })
    }
}

pub(crate) fn make_world_spatial_query_factory() -> crate::script_shim::SpatialQueryFactory {
    Arc::new(|world: &GameWorld| -> Arc<dyn crate::script_shim::SpatialQueryProvider> {
        Arc::new(WorldSpatialQueryBridge {
            cache: engine_scene::spatial::WorldSpatialCache::build(world),
        })
    })
}
