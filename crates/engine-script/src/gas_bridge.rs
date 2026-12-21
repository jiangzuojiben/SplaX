use crate::commands::{ScriptCommand, ScriptLogEntry, ScriptLogLevel};
use crate::spatial::SpatialQueryProvider;
use mlua::FromLua;
use engine_anim::{
    AnimInspectSnapshot, AnimParamValue, AnimPlayerComp, BoneMask, LayerBlendMode, SkeletonComp,
};
use engine_chemistry::{ChemSample, ElementKind, EnvironmentFieldComp};
use engine_core::render_settings::{AnimMode, FootprintShape};
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    Children, CustomDataComp, EffectiveActive, EntityId, GlobalTransform, Name, Parent,
    ParticleVolumeComp, ProceduralAnimComp, ScriptValue, Tags, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_gameplay::{
    CharacterControllerComp, CharacterInspectSnapshot, GameplayCollisionWorld, NavAgentComp,
    NavAgentInspectSnapshot, NavGridComp, NavPathStatus, TriggerInspectSnapshot, TriggerVolumeComp,
};
use engine_gas::{
    AbilitySystemComp, DurationPolicy, GameplayCueEvent, GameplayCueOp, GameplayEffectDef,
    GameplayEffectModifier, GameplayEvent, GameplayTag, ModifierMagnitude, ModifierOp,
    StackingPolicy,
};
use engine_pcg::PcgWorldComp;
use engine_splat::PixelMaterialComp;
use engine_terrain::{TerrainComp, TerrainSample, TrailChannel};
use engine_volume::{VolumeComp, raycast_volumes_transmittance_cpu, sample_volumes_density_cpu};
use glam::{Mat4, Vec3};
use mlua::{Function, Lua, LuaSerdeExt, Result as LuaResult, Table, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};

pub use crate::snapshot::{EnhancedInputSnapshot, PlayerInputSnapshot};

/// Bitflags controlling which world subsystems are populated into `FrameBridge`.
/// Eliminates unconditional megabyte-scale Terrain / Voxel / Chemistry / NavGrid / Skeleton / UI deep clones
/// on every hook call when the executing script(s) never touch those APIs!
pub const BRIDGE_FEAT_WORLD: u32 = 1 << 0;
pub const BRIDGE_FEAT_GAS: u32 = 1 << 1;
pub const BRIDGE_FEAT_ANIM: u32 = 1 << 2;
pub const BRIDGE_FEAT_TERRAIN: u32 = 1 << 3;
pub const BRIDGE_FEAT_CHEM: u32 = 1 << 4;
pub const BRIDGE_FEAT_DESTRUCT: u32 = 1 << 5;
pub const BRIDGE_FEAT_CHAR: u32 = 1 << 6;
pub const BRIDGE_FEAT_NAV: u32 = 1 << 7;
pub const BRIDGE_FEAT_TRIGGER: u32 = 1 << 8;
pub const BRIDGE_FEAT_UI: u32 = 1 << 9;
pub const BRIDGE_FEAT_PCG: u32 = 1 << 10;
pub const BRIDGE_FEAT_VOLUME: u32 = 1 << 11;
pub const BRIDGE_FEAT_WIND: u32 = 1 << 12;
pub const BRIDGE_FEAT_SPLINE: u32 = 1 << 13;
pub const BRIDGE_FEAT_CINEMATICS: u32 = 1 << 14;
pub const BRIDGE_FEAT_INPUT: u32 = 1 << 15;
pub const BRIDGE_FEAT_AUDIO: u32 = 1 << 16;
pub const BRIDGE_FEAT_DEBUG: u32 = 1 << 17;
pub const BRIDGE_FEAT_SCENE: u32 = 1 << 18;
pub const BRIDGE_FEAT_SPATIAL: u32 = 1 << 19;
pub const BRIDGE_FEAT_SPRING_PROBE: u32 = 1 << 20;
pub const BRIDGE_FEAT_CONTACT: u32 = 1 << 21;
pub const BRIDGE_FEAT_ALL: u32 = u32::MAX;

/// Conservatively scan Luau module source ONCE at load time to detect which `FrameBridge`
/// subsystems this module may read.
pub fn scan_source_bridge_features(source: &str) -> u32 {
    if source.contains("ctx[") || source.contains("pairs(ctx") || source.contains("rawget(ctx") {
        return BRIDGE_FEAT_ALL;
    }
    let mut f = 0u32;
    if source.contains("probe_spring_arm") {
        f |= BRIDGE_FEAT_SPRING_PROBE;
    }
    if source.contains("world") {
        // Avoid triggering a full-world ECS entity snapshot when a script ONLY calls `ctx.world.probe_spring_arm`.
        let stripped = source.replace("world.probe_spring_arm", "");
        if stripped.contains("world") {
            f |= BRIDGE_FEAT_WORLD;
        }
    }
    if source.contains("gas") || source.contains("commit_ability") || source.contains("task") {
        f |= BRIDGE_FEAT_GAS;
    }
    if source.contains("anim") {
        f |= BRIDGE_FEAT_ANIM;
    }
    if source.contains("terrain") || source.contains("raycast") || source.contains("sphere_cast") {
        f |= BRIDGE_FEAT_TERRAIN;
    }
    if source.contains("raycast") || source.contains("sphere_cast") {
        f |= BRIDGE_FEAT_SPATIAL;
    }
    if source.contains("chem") {
        f |= BRIDGE_FEAT_CHEM;
    }
    if source.contains("destruct") {
        f |= BRIDGE_FEAT_DESTRUCT;
    }
    if source.contains("char") {
        f |= BRIDGE_FEAT_CHAR;
    }
    if source.contains("nav") {
        f |= BRIDGE_FEAT_NAV;
    }
    if source.contains("trigger") {
        f |= BRIDGE_FEAT_TRIGGER;
    }
    if source.contains("ui") {
        f |= BRIDGE_FEAT_UI;
    }
    if source.contains("pcg") {
        f |= BRIDGE_FEAT_PCG;
    }
    if source.contains("volume") {
        f |= BRIDGE_FEAT_VOLUME;
    }
    if source.contains("wind") {
        f |= BRIDGE_FEAT_WIND;
    }
    if source.contains("spline") {
        f |= BRIDGE_FEAT_SPLINE;
    }
    if source.contains("sequence") || source.contains("cinematics") {
        f |= BRIDGE_FEAT_CINEMATICS;
    }
    if source.contains("input") {
        f |= BRIDGE_FEAT_INPUT;
    }
    if source.contains("audio") {
        f |= BRIDGE_FEAT_AUDIO;
    }
    if source.contains("debug") || source.contains("cvar") || source.contains("profile") {
        f |= BRIDGE_FEAT_DEBUG;
    }
    if source.contains("scene") {
        f |= BRIDGE_FEAT_SCENE;
    }
    if source.contains("contact") {
        f |= BRIDGE_FEAT_CONTACT | BRIDGE_FEAT_CHEM | BRIDGE_FEAT_DESTRUCT | BRIDGE_FEAT_TERRAIN;
    }
    f
}

/// Lightweight read-only view of an entity's `SkeletonComp` snapshotted into `FrameBridge`,
/// avoiding per-step deep clones of authored rigs, clips, weight zones, and runtime caches.
#[derive(Clone, Debug)]
pub struct SkeletonReadView {
    pub bone_names: Vec<String>,
    pub bone_lookup: HashMap<String, usize>,
    pub sockets: Vec<engine_anim::SocketDef>,
    pub world_bones: Vec<Mat4>,
}

impl SkeletonReadView {
    pub fn from_skeleton(sk: &SkeletonComp) -> Self {
        let mut bone_names = Vec::with_capacity(sk.rig.bones.len());
        let mut bone_lookup = HashMap::with_capacity(sk.rig.bones.len() * 2);
        for (i, b) in sk.rig.bones.iter().enumerate() {
            bone_names.push(b.name.clone());
            bone_lookup.insert(b.name.clone(), i);
            let lower = b.name.to_ascii_lowercase();
            bone_lookup.entry(lower).or_insert(i);
        }
        let world_bones = if sk.world_bones.len() == sk.rig.bones.len() {
            sk.world_bones.clone()
        } else {
            sk.rig.compute_bind_and_inverse_bind().0
        };
        Self {
            bone_names,
            bone_lookup,
            sockets: sk.rig.sockets.clone(),
            world_bones,
        }
    }

    pub fn bone_index(&self, name: &str) -> Option<usize> {
        self.bone_lookup
            .get(name)
            .copied()
            .or_else(|| self.bone_lookup.get(&name.to_ascii_lowercase()).copied())
    }

    pub fn bone_world_matrix(&self, name: &str) -> Option<Mat4> {
        let idx = self.bone_index(name)?;
        self.world_bones.get(idx).copied()
    }

    pub fn socket_world_pos(&self, socket_name: &str) -> Option<[f32; 3]> {
        if let Some(sock) = self
            .sockets
            .iter()
            .find(|s| s.name == socket_name || s.name.eq_ignore_ascii_case(socket_name))
        {
            let bidx = self.bone_index(&sock.bone_name).unwrap_or(0);
            let bone_m = self.world_bones.get(bidx).copied().unwrap_or(Mat4::IDENTITY);
            let local = Mat4::from_translation(Vec3::from(sock.local_pos));
            return Some((bone_m * local).transform_point3(Vec3::ZERO).to_array());
        }
        self.bone_world_matrix(socket_name)
            .map(|m| m.transform_point3(Vec3::ZERO).to_array())
    }
}

/// Per-step read/write bridge stored temporarily in `Lua::app_data` during Luau callbacks & coroutine resumes.
/// Keeps `ctx` 100% safe across multi-frame `coroutine.yield()` boundaries with zero `unsafe` and zero dangling borrows.
pub struct FrameBridge {
    pub current_owner: EntityId,
    pub current_target: Option<EntityId>,
    pub current_ability_id: Option<String>,
    pub current_source_label: String,
    pub loaded_features: u32,
    pub positions: HashMap<EntityId, [f32; 3]>,
    pub rotations: HashMap<EntityId, [f32; 3]>,
    pub scales: HashMap<EntityId, [f32; 3]>,
    pub parents: HashMap<EntityId, Option<EntityId>>,
    pub children: HashMap<EntityId, Vec<EntityId>>,
    pub custom_data: HashMap<EntityId, BTreeMap<String, serde_json::Value>>,
    pub names: HashMap<EntityId, String>,
    pub entity_tags: HashMap<EntityId, Vec<String>>,
    pub active: HashMap<EntityId, bool>,
    pub colors: HashMap<EntityId, ([u8; 3], u8)>,
    pub ascs: HashMap<EntityId, AbilitySystemComp>,
    pub anim_snapshots: HashMap<EntityId, AnimInspectSnapshot>,
    pub skeleton_views: HashMap<EntityId, SkeletonReadView>,
    pub surface_materials: HashMap<EntityId, String>,
    pub pixel_surface_materials: HashMap<EntityId, String>,
    pub pixel_metallics: HashMap<EntityId, f32>,
    pub contact_registry: Option<std::sync::Arc<engine_contact::ContactMatrixRegistry>>,
    pub terrains: Vec<(EntityId, Mat4, TerrainComp)>,
    pub chem_fields: Vec<(EntityId, EnvironmentFieldComp)>,
    pub destruct_snapshots: HashMap<EntityId, (f32, usize)>,
    pub destruct_volumes: HashMap<EntityId, (Mat4, DestructibleVoxelComp)>,
    pub char_snapshots: HashMap<EntityId, CharacterInspectSnapshot>,
    pub nav_agent_snapshots: HashMap<EntityId, NavAgentInspectSnapshot>,
    pub nav_grids: Vec<(EntityId, NavGridComp)>,
    pub trigger_snapshots: HashMap<EntityId, TriggerInspectSnapshot>,
    pub ui_canvases: HashMap<EntityId, engine_ui::UiCanvasComp>,
    pub audio_backend_label: String,
    pub audio_bus_peaks_db: HashMap<String, f32>,
    pub pcg_seed: Option<u32>,
    pub volumes: Vec<(EntityId, Mat4, VolumeComp)>,
    pub wind_field: Option<engine_wind::WindFieldComp>,
    pub wind_motors: Vec<engine_wind::WindMotorInstance>,
    pub splines: HashMap<EntityId, (Mat4, engine_curve::SplineComp)>,
    pub sequencer_states: HashMap<EntityId, (bool, f32)>,
    pub keys_pressed: HashSet<String>,
    pub keys_just_pressed: HashSet<String>,
    pub keys_just_released: HashSet<String>,
    pub mouse_pos: [f32; 2],
    pub mouse_delta: [f32; 2],
    pub mouse_wheel: f32,
    pub mouse_pressed: [bool; 3],
    pub mouse_just_pressed: [bool; 3],
    pub cursor_locked: bool,
    pub spatial_query: Option<std::sync::Arc<dyn SpatialQueryProvider>>,
    pub cursor_capture_clicked: bool,
    pub input_actions: engine_vfs::InputActionMap,
    pub enhanced_input: EnhancedInputSnapshot,
    pub cvar_snapshot: HashMap<String, String>,
    pub profiler_stats: engine_debug::ProfilerStats,
    pub active_profile_scopes: Vec<(String, engine_core::time::Instant)>,
    pub camera_eye: [f32; 3],
    pub camera_target: [f32; 3],
    pub camera_fov_deg: f32,
    pub camera_forward_xz: [f32; 2],
    pub camera_right_xz: [f32; 2],
    pub spring_arm_probe: Option<std::sync::Arc<dyn crate::snapshot::SpringArmProbeProvider>>,
    pub spring_arm_probe_calls: u32,
    pub viewport_size: [u32; 2],
    pub clicked_ui_nodes: Vec<String>,
    pub current_scene_uri: String,
    pub vfs: Option<std::sync::Arc<dyn engine_vfs::Vfs>>,
    pub next_audio_playing_id: u32,
    pub next_timer_id: u64,
    pub next_bus_handle: u64,
    pub is_autoload_context: bool,
    pub new_timers: Vec<(u64, EntityId, f32, Option<f32>, mlua::RegistryKey)>,
    pub cancelled_timers: Vec<u64>,
    pub new_bus_listeners: Vec<(u64, String, mlua::RegistryKey, bool)>,
    pub removed_bus_listeners: Vec<u64>,
    pub dt: f32,
    pub sim_time: f32,
    pub commands: Vec<ScriptCommand>,
    pub logs: Vec<ScriptLogEntry>,
}

impl FrameBridge {
    pub fn set_invocation_context(
        &mut self,
        owner: EntityId,
        target: Option<EntityId>,
        ability_id: Option<&str>,
        source_label: &str,
    ) {
        self.current_owner = owner;
        self.current_target = target;
        self.current_ability_id = ability_id.map(str::to_owned);
        self.current_source_label.clear();
        self.current_source_label.push_str(source_label);
    }

    pub fn from_world(
        world: &GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
    ) -> Self {
        Self::from_world_filtered(
            world,
            dt,
            sim_time,
            keys_pressed,
            keys_just_pressed,
            BRIDGE_FEAT_ALL,
        )
    }

    /// Build a `FrameBridge` using sparse `hecs` archetype queries and feature-bitmask gating
    /// so heavy Terrain / Chemistry / Voxel / NavGrid / Skeleton / GAS / UI components are ONLY
    /// snapshotted when the executing script(s) actually reference those APIs!
    pub fn from_world_filtered(
        world: &GameWorld,
        dt: f32,
        sim_time: f32,
        keys_pressed: &HashSet<String>,
        keys_just_pressed: &HashSet<String>,
        features: u32,
    ) -> Self {
        let mut positions = HashMap::new();
        let mut rotations = HashMap::new();
        let mut scales = HashMap::new();
        let mut parents = HashMap::new();
        let mut children = HashMap::new();
        let mut custom_data = HashMap::new();
        let mut names = HashMap::new();
        let mut entity_tags = HashMap::new();
        let mut active = HashMap::new();
        let mut colors = HashMap::new();
        let mut ascs = HashMap::new();
        let mut anim_snapshots = HashMap::new();
        let mut skeleton_views = HashMap::new();
        let mut surface_materials = HashMap::new();
        let mut pixel_surface_materials = HashMap::new();
        let mut pixel_metallics = HashMap::new();
        let mut terrains = Vec::new();
        let mut chem_fields = Vec::new();
        let mut destruct_snapshots = HashMap::new();
        let mut destruct_volumes = HashMap::new();
        let mut char_snapshots = HashMap::new();
        let mut nav_agent_snapshots = HashMap::new();
        let mut nav_grids = Vec::new();
        let mut trigger_snapshots = HashMap::new();
        let mut ui_canvases = HashMap::new();
        let mut pcg_seed = None;
        let mut volumes = Vec::new();
        let mut wind_field: Option<engine_wind::WindFieldComp> = None;
        let mut wind_motors: Vec<engine_wind::WindMotorInstance> = Vec::new();
        let mut splines = HashMap::new();
        let mut sequencer_states = HashMap::new();

        if (features & BRIDGE_FEAT_WORLD) != 0 {
            let n_hint = world.entity_ids().len();
            positions.reserve(n_hint);
            rotations.reserve(n_hint);
            scales.reserve(n_hint);
            active.reserve(n_hint);
            names.reserve(n_hint);

            for (_, (&id, eff, gtr, tr)) in world
                .ecs
                .query::<(
                    &EntityId,
                    Option<&EffectiveActive>,
                    Option<&GlobalTransform>,
                    Option<&Transform>,
                )>()
                .iter()
            {
                let model = gtr
                    .map(|g| g.0)
                    .unwrap_or_else(|| tr.map(|t| t.to_mat4()).unwrap_or(Mat4::IDENTITY));
                positions.insert(id, model.transform_point3(Vec3::ZERO).to_array());
                if let Some(t) = tr {
                    rotations.insert(id, t.rot_deg);
                    scales.insert(id, t.scale);
                }
                active.insert(id, eff.map(|e| e.0).unwrap_or(false));
            }
            for (_, (&id, n)) in world.ecs.query::<(&EntityId, &Name)>().iter() {
                names.insert(id, n.0.clone());
            }
            for (_, (&id, p)) in world.ecs.query::<(&EntityId, &Parent)>().iter() {
                parents.insert(id, Some(p.0));
            }
            for (_, (&id, ch)) in world.ecs.query::<(&EntityId, &Children)>().iter() {
                if !ch.0.is_empty() {
                    children.insert(id, ch.0.clone());
                }
            }
            for (_, (&id, cd)) in world.ecs.query::<(&EntityId, &CustomDataComp)>().iter() {
                if !cd.values.is_empty() {
                    custom_data.insert(id, cd.values.clone());
                }
            }
            for (_, (&id, t)) in world.ecs.query::<(&EntityId, &Tags)>().iter() {
                if !t.0.is_empty() {
                    entity_tags.insert(id, t.0.clone());
                }
            }
            for (_, (&id, mat)) in world.ecs.query::<(&EntityId, &PixelMaterialComp)>().iter() {
                colors.insert(id, (mat.color, mat.ramp_id));
            }
        }

        if (features & BRIDGE_FEAT_GAS) != 0 {
            for (_, (&id, asc)) in world.ecs.query::<(&EntityId, &AbilitySystemComp)>().iter() {
                let mut copy = asc.clone();
                copy.ensure_runtime_init();
                ascs.insert(id, copy);
            }
        }

        if (features & BRIDGE_FEAT_ANIM) != 0 {
            for (_, (&id, sk)) in world.ecs.query::<(&EntityId, &SkeletonComp)>().iter() {
                skeleton_views.insert(id, SkeletonReadView::from_skeleton(sk));
            }
            for (_, (&id, ap, sk_opt)) in world
                .ecs
                .query::<(&EntityId, &AnimPlayerComp, Option<&SkeletonComp>)>()
                .iter()
            {
                anim_snapshots.insert(id, ap.inspect_snapshot(sk_opt));
            }
        }

        if (features & BRIDGE_FEAT_CONTACT) != 0 {
            for (_, (&id, sm)) in world
                .ecs
                .query::<(&EntityId, &engine_contact::SurfaceMaterialComp)>()
                .iter()
            {
                let trimmed = sm.material.trim();
                if !trimmed.is_empty() {
                    surface_materials.insert(id, trimmed.to_ascii_lowercase());
                }
            }
            for (_, (&id, pm)) in world.ecs.query::<(&EntityId, &PixelMaterialComp)>().iter() {
                if let Some(ref s) = pm.surface_material {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        pixel_surface_materials.insert(id, trimmed.to_ascii_lowercase());
                        continue;
                    }
                }
                if pm.metallic.is_finite() && pm.metallic > 0.0 {
                    pixel_metallics.insert(id, pm.metallic);
                }
            }
        }

        if (features & BRIDGE_FEAT_CHAR) != 0 {
            for (_, (&id, cc)) in world
                .ecs
                .query::<(&EntityId, &CharacterControllerComp)>()
                .iter()
            {
                char_snapshots.insert(id, cc.inspect_snapshot());
            }
        }

        if (features & BRIDGE_FEAT_NAV) != 0 {
            for (_, (&id, na)) in world.ecs.query::<(&EntityId, &NavAgentComp)>().iter() {
                nav_agent_snapshots.insert(id, na.inspect_snapshot());
            }
            for (_, (&id, ea, ng)) in world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &NavGridComp)>()
                .iter()
            {
                if ea.0 && ng.enabled && ng.runtime.width > 0 && ng.runtime.depth > 0 {
                    nav_grids.push((id, ng.clone()));
                }
            }
            nav_grids.sort_unstable_by_key(|(id, _)| id.0);
        }

        if (features & BRIDGE_FEAT_TRIGGER) != 0 {
            for (_, (&id, tv)) in world.ecs.query::<(&EntityId, &TriggerVolumeComp)>().iter() {
                trigger_snapshots.insert(id, tv.inspect_snapshot());
            }
        }

        if (features & BRIDGE_FEAT_UI) != 0 {
            for (_, (&id, uc)) in world
                .ecs
                .query::<(&EntityId, &engine_ui::UiCanvasComp)>()
                .iter()
            {
                ui_canvases.insert(id, uc.clone());
            }
        }

        if (features & BRIDGE_FEAT_TERRAIN) != 0 {
            for (_, (&id, ea, gtr, tc)) in world
                .ecs
                .query::<(
                    &EntityId,
                    &EffectiveActive,
                    Option<&GlobalTransform>,
                    &TerrainComp,
                )>()
                .iter()
            {
                if ea.0 {
                    let global = gtr.map(|g| g.0).unwrap_or(Mat4::IDENTITY);
                    terrains.push((id, global, tc.clone()));
                }
            }
            terrains.sort_unstable_by_key(|(id, _, _)| id.0);
        }

        if (features & BRIDGE_FEAT_CHEM) != 0 {
            for (_, (&id, ea, ef)) in world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &EnvironmentFieldComp)>()
                .iter()
            {
                if ea.0 {
                    chem_fields.push((id, ef.clone()));
                }
            }
            chem_fields.sort_unstable_by_key(|(id, _)| id.0);
        }

        if (features & BRIDGE_FEAT_DESTRUCT) != 0 {
            for (_, (&id, ea, gtr, dv)) in world
                .ecs
                .query::<(
                    &EntityId,
                    &EffectiveActive,
                    Option<&GlobalTransform>,
                    &DestructibleVoxelComp,
                )>()
                .iter()
            {
                if ea.0 {
                    let vol = dv.volume_cow();
                    destruct_snapshots.insert(id, (dv.integrity(), vol.solid_count()));
                    let global = gtr.map(|g| g.0).unwrap_or(Mat4::IDENTITY);
                    destruct_volumes.insert(id, (global, dv.clone()));
                }
            }
        }

        if (features & BRIDGE_FEAT_PCG) != 0 {
            let mut best_pcg: Option<(EntityId, u32)> = None;
            for (_, (&id, ea, pcg)) in world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &PcgWorldComp)>()
                .iter()
            {
                if ea.0 && best_pcg.map(|(bid, _)| id.0 < bid.0).unwrap_or(true) {
                    best_pcg = Some((id, pcg.recipe.seed));
                }
            }
            pcg_seed = best_pcg.map(|(_, s)| s);
        }

        if (features & BRIDGE_FEAT_VOLUME) != 0 {
            for (_, (&id, ea, gtr, tr, vc)) in world
                .ecs
                .query::<(
                    &EntityId,
                    &EffectiveActive,
                    Option<&GlobalTransform>,
                    Option<&Transform>,
                    &VolumeComp,
                )>()
                .iter()
            {
                if ea.0 && vc.enabled {
                    let model = gtr
                        .map(|g| g.0)
                        .unwrap_or_else(|| tr.map(|t| t.to_mat4()).unwrap_or(Mat4::IDENTITY));
                    volumes.push((id, model, vc.clone()));
                }
            }
            volumes.sort_unstable_by_key(|(id, _, _)| id.0);
        }

        if (features & BRIDGE_FEAT_WIND) != 0 {
            let mut best_wf: Option<(EntityId, engine_wind::WindFieldComp)> = None;
            for (_, (&id, ea, wf)) in world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &engine_wind::WindFieldComp)>()
                .iter()
            {
                if ea.0 && wf.enabled && best_wf.as_ref().map(|(bid, _)| id.0 < bid.0).unwrap_or(true)
                {
                    best_wf = Some((id, wf.sanitized()));
                }
            }
            wind_field = best_wf.map(|(_, w)| w);

            let mut motors_tagged: Vec<(EntityId, engine_wind::WindMotorInstance)> = Vec::new();
            for (_, (&id, ea, gtr, tr, wm)) in world
                .ecs
                .query::<(
                    &EntityId,
                    &EffectiveActive,
                    Option<&GlobalTransform>,
                    Option<&Transform>,
                    &engine_wind::WindMotorComp,
                )>()
                .iter()
            {
                if ea.0 && wm.enabled {
                    let model = gtr
                        .map(|g| g.0)
                        .unwrap_or_else(|| tr.map(|t| t.to_mat4()).unwrap_or(Mat4::IDENTITY));
                    motors_tagged.push((
                        id,
                        engine_wind::WindMotorInstance::from_component(wm, model, glam::Vec3::ZERO),
                    ));
                }
            }
            motors_tagged.sort_unstable_by_key(|(id, _)| id.0);
            wind_motors = motors_tagged.into_iter().map(|(_, m)| m).collect();
        }

        if (features & BRIDGE_FEAT_SPLINE) != 0 {
            for (_, (&id, ea, gtr, tr, sp)) in world
                .ecs
                .query::<(
                    &EntityId,
                    &EffectiveActive,
                    Option<&GlobalTransform>,
                    Option<&Transform>,
                    &engine_curve::SplineComp,
                )>()
                .iter()
            {
                if ea.0 {
                    let model = gtr
                        .map(|g| g.0)
                        .unwrap_or_else(|| tr.map(|t| t.to_mat4()).unwrap_or(Mat4::IDENTITY));
                    splines.insert(id, (model, sp.clone()));
                }
            }
        }

        if (features & BRIDGE_FEAT_CINEMATICS) != 0 {
            for (_, (&id, ea, seq)) in world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &engine_cinematics::SequencerComp)>()
                .iter()
            {
                if ea.0 {
                    sequencer_states.insert(id, (seq.runtime.playing, seq.runtime.time));
                }
            }
        }

        let (kp, kjp) = if (features & BRIDGE_FEAT_INPUT) != 0 {
            (keys_pressed.clone(), keys_just_pressed.clone())
        } else {
            (HashSet::new(), HashSet::new())
        };

        Self {
            current_owner: EntityId(0),
            current_target: None,
            current_ability_id: None,
            current_source_label: String::new(),
            loaded_features: features,
            positions,
            rotations,
            scales,
            parents,
            children,
            custom_data,
            names,
            entity_tags,
            active,
            colors,
            ascs,
            anim_snapshots,
            skeleton_views,
            surface_materials,
            pixel_surface_materials,
            pixel_metallics,
            contact_registry: None,
            terrains,
            chem_fields,
            destruct_snapshots,
            destruct_volumes,
            char_snapshots,
            nav_agent_snapshots,
            nav_grids,
            trigger_snapshots,
            ui_canvases,
            audio_backend_label: String::new(),
            audio_bus_peaks_db: HashMap::new(),
            pcg_seed,
            volumes,
            wind_field,
            wind_motors,
            splines,
            sequencer_states,
            keys_pressed: kp,
            keys_just_pressed: kjp,
            keys_just_released: HashSet::new(),
            mouse_pos: [0.0, 0.0],
            mouse_delta: [0.0, 0.0],
            mouse_wheel: 0.0,
            mouse_pressed: [false; 3],
            mouse_just_pressed: [false; 3],
            cursor_locked: false,
            spatial_query: None,
            cursor_capture_clicked: false,
            input_actions: engine_vfs::InputActionMap::default(),
            enhanced_input: EnhancedInputSnapshot::default(),
            cvar_snapshot: HashMap::new(),
            profiler_stats: engine_debug::ProfilerStats::default(),
            active_profile_scopes: Vec::new(),
            camera_eye: [0.0, 2.0, 6.0],
            camera_target: [0.0, 0.0, 0.0],
            camera_fov_deg: 45.0,
            camera_forward_xz: [0.0, -1.0],
            camera_right_xz: [1.0, 0.0],
            spring_arm_probe: None,
            spring_arm_probe_calls: 0,
            viewport_size: [640, 360],
            clicked_ui_nodes: Vec::new(),
            current_scene_uri: String::new(),
            vfs: None,
            next_audio_playing_id: 1,
            next_timer_id: 1,
            next_bus_handle: 1,
            is_autoload_context: false,
            new_timers: Vec::new(),
            cancelled_timers: Vec::new(),
            new_bus_listeners: Vec::new(),
            removed_bus_listeners: Vec::new(),
            dt,
            sim_time,
            commands: Vec::new(),
            logs: Vec::new(),
        }
    }

    /// Resolve the canonical lowercase surface material at `world_pos` with the exact same
    /// 5-level priority as `engine_runtime::contact_bridge::resolve_world_surface_material_detailed`:
    /// 1. Chemistry field coating (`frost > 0.35` -> `"ice"`, `moisture > 0.45` -> `"water"`, `oil > 0.35` -> `"oil"`, min EntityId)
    /// 2. `entity_hint` `SurfaceMaterialComp`
    /// 3. `entity_hint` `DestructibleVoxelComp` solid voxel hit
    /// 4. `entity_hint` `PixelMaterialComp` (`surface_material` or `metallic >= 0.65` -> `"metal"`)
    /// 5. Active `TerrainComp` water / biome surface (min EntityId)
    /// 6. Fallback `"stone"`.
    pub fn resolve_surface_material(
        &self,
        world_pos: Vec3,
        entity_hint: Option<EntityId>,
    ) -> String {
        // 1. Chemistry field coating (chem_fields is already sorted by EntityId ascending)
        for &(_id, ref ef) in &self.chem_fields {
            if let Some(ref grid) = ef.runtime_grid {
                let sample = grid.sample_world(world_pos.x, world_pos.z);
                if sample.cell.frost > 0.35 {
                    return "ice".into();
                } else if sample.cell.moisture > 0.45 {
                    return "water".into();
                } else if sample.cell.oil > 0.35 {
                    return "oil".into();
                }
            }
        }

        // 2-4. Entity-level SurfaceMaterialComp -> DestructibleVoxelComp -> PixelMaterialComp
        if let Some(eid) = entity_hint {
            if let Some(mat) = self.surface_materials.get(&eid) {
                if !mat.is_empty() {
                    return mat.clone();
                }
            }
            if let Some((global, dv)) = self.destruct_volumes.get(&eid) {
                let local = global.inverse().transform_point3(world_pos);
                let vol = dv.volume_cow();
                if let Some([vx, vy, vz]) = vol.local_to_voxel(local) {
                    let mat_kind = vol.get(vx, vy, vz);
                    if mat_kind.is_solid() {
                        return format!("{mat_kind:?}").to_ascii_lowercase();
                    }
                }
            }
            if let Some(mat) = self.pixel_surface_materials.get(&eid) {
                if !mat.is_empty() {
                    return mat.clone();
                }
            }
            if let (Some(&metallic), Some((thr, surf))) = (
                self.pixel_metallics.get(&eid),
                self.contact_registry
                    .as_deref()
                    .and_then(|reg| reg.metallic_fallback()),
            ) {
                if metallic >= thr {
                    return surf.to_string();
                }
            }
        }

        // 5. Terrain water / biome surface (terrains is already sorted by EntityId ascending)
        for &(_id, global, ref tc) in &self.terrains {
            let sample = tc.sample_world(global, world_pos.x, world_pos.z);
            if sample.is_underwater {
                return "water".into();
            }
            if let Some(layer) = tc.effective_biomes_slice().get(sample.biome_id as usize) {
                return layer.effective_surface_material().into();
            }
        }

        "stone".into()
    }

    /// Sample the active `TerrainComp` containing `(wx, wz)` (falling back to nearest terrain).
    pub fn sample_terrain_at(&self, wx: f32, wz: f32) -> Option<TerrainSample> {
        let mut best: Option<(TerrainSample, f32)> = None;
        for &(_id, global, ref tc) in &self.terrains {
            let s = tc.sample_world(global, wx, wz);
            let horiz = (wx - s.pos[0]).hypot(wz - s.pos[2]);
            if horiz <= 1e-3 {
                return Some(s);
            }
            if best.as_ref().map(|(_, d)| horiz < *d).unwrap_or(true) {
                best = Some((s, horiz));
            }
        }
        best.map(|(s, _)| s)
    }

    /// Apply a crater immediately onto the matching terrain snapshot so subsequent queries
    /// in the same Luau callback observe the freshly carved elevation.
    pub fn stamp_crater_snapshot(&mut self, wx: f32, wz: f32, radius: f32, depth: f32) {
        if !wx.is_finite() || !wz.is_finite() || !radius.is_finite() || radius <= 0.0 || !depth.is_finite() || depth <= 0.0 {
            return;
        }
        let mut best: Option<(usize, f32, f32)> = None;
        for (i, &(_id, global, ref tc)) in self.terrains.iter().enumerate() {
            let s = tc.sample_world(global, wx, wz);
            let horiz = (wx - s.pos[0]).hypot(wz - s.pos[2]);
            if horiz <= 1e-3 {
                best = Some((i, horiz, s.pos[1]));
                break;
            }
            if best.map(|(_, d, _)| horiz < d).unwrap_or(true) {
                best = Some((i, horiz, s.pos[1]));
            }
        }
        if let Some((idx, _, surface_y)) = best {
            let (_id, global, ref mut tc) = self.terrains[idx];
            let inv = if global.is_finite() && global.determinant().abs() > 1e-8 {
                global.inverse()
            } else {
                Mat4::IDENTITY
            };
            let lp = inv.transform_point3(Vec3::new(wx, surface_y, wz));
            let sx = global.x_axis.truncate().length().max(1e-3);
            let sy = global.y_axis.truncate().length().max(1e-3);
            let sz = global.z_axis.truncate().length().max(1e-3);
            tc.stamp_crater_local(lp.x, lp.z, radius / ((sx + sz) * 0.5), depth / sy);
        }
    }

    pub fn sample_chem_at(&mut self, wx: f32, wz: f32) -> Option<ChemSample> {
        if !wx.is_finite() || !wz.is_finite() {
            return None;
        }
        let (_, ef) = self.chem_fields.first_mut()?;
        Some(ef.ensure_grid().sample_world(wx, wz))
    }

    pub fn inject_chem_snapshot(
        &mut self,
        wx: f32,
        wz: f32,
        radius: f32,
        element: ElementKind,
        strength: f32,
    ) {
        if let Some((_, ef)) = self.chem_fields.first_mut() {
            ef.ensure_grid().inject(wx, wz, radius, element, strength);
        }
    }
}

pub(crate) fn finite_f32(v: f32, default: f32) -> f32 {
    if v.is_finite() { v } else { default }
}

/// Helper to read a finite `[f32; 3]` from a Luau array table `{x, y, z}` or `{x=..., y=..., z=...}`.
pub fn parse_vec3(val: &Value) -> LuaResult<[f32; 3]> {
    let Value::Table(tbl) = val else {
        return Err(mlua::Error::runtime("Expected Vec3 table {x, y, z}"));
    };
    let x: f32 = tbl.get(1).or_else(|_| tbl.get("x")).unwrap_or(0.0);
    let y: f32 = tbl.get(2).or_else(|_| tbl.get("y")).unwrap_or(0.0);
    let z: f32 = tbl.get(3).or_else(|_| tbl.get("z")).unwrap_or(0.0);
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(mlua::Error::runtime("Vec3 components must be finite numbers"));
    }
    Ok([x, y, z])
}

pub fn parse_rgb(val: &Value) -> LuaResult<[u8; 3]> {
    let v = parse_vec3(val)?;
    Ok([
        v[0].clamp(0.0, 255.0).round() as u8,
        v[1].clamp(0.0, 255.0).round() as u8,
        v[2].clamp(0.0, 255.0).round() as u8,
    ])
}

pub fn vec3_to_table(lua: &Lua, v: [f32; 3]) -> LuaResult<Table> {
    let t = lua.create_table()?;
    t.set(1, v[0])?;
    t.set(2, v[1])?;
    t.set(3, v[2])?;
    Ok(t)
}

pub fn script_params_to_table(
    lua: &Lua,
    params: &BTreeMap<String, ScriptValue>,
) -> LuaResult<Table> {
    let tbl = lua.create_table()?;
    for (k, v) in params {
        match v {
            ScriptValue::Bool(b) => tbl.set(k.as_str(), *b)?,
            ScriptValue::Number(n) => tbl.set(k.as_str(), *n)?,
            ScriptValue::String(s) => tbl.set(k.as_str(), s.as_str())?,
            ScriptValue::Vec3(arr) => tbl.set(k.as_str(), vec3_to_table(lua, *arr)?)?,
        }
    }
    Ok(tbl)
}

fn parse_string_vec(tbl: &Table, key: &str) -> Vec<GameplayTag> {
    let Ok(sub) = tbl.get::<Table>(key) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for pair in sub.sequence_values::<String>() {
        if let Ok(s) = pair {
            if !s.trim().is_empty() {
                out.push(GameplayTag::new(s));
            }
        }
    }
    out
}

/// Parse an ergonomic Luau `GameplayEffectSpec` table into a native `engine_gas::GameplayEffectDef`.
pub fn parse_luau_effect_def(tbl: &Table) -> LuaResult<GameplayEffectDef> {
    let id: String = tbl
        .get("id")
        .unwrap_or_else(|_| "GE.LuauDynamic".to_string());

    // Respect explicit `policy` first; fall back to `duration` field when `policy` is absent
    let duration_policy = if let Ok(p) = tbl.get::<Value>("policy") {
        match p {
            Value::String(s) => {
                let st = s.to_str()?;
                if st.eq_ignore_ascii_case("infinite") {
                    DurationPolicy::Infinite
                } else {
                    DurationPolicy::Instant
                }
            }
            Value::Table(pt) => {
                let d: f32 = pt
                    .get("Duration")
                    .or_else(|_| pt.get("duration"))
                    .unwrap_or(1.0);
                if d.is_finite() && d > 0.0 {
                    DurationPolicy::Duration(d)
                } else {
                    DurationPolicy::Instant
                }
            }
            Value::Nil => {
                if let Ok(dur) = tbl.get::<f32>("duration") {
                    if dur.is_finite() && dur > 0.0 {
                        DurationPolicy::Duration(dur)
                    } else {
                        DurationPolicy::Instant
                    }
                } else {
                    DurationPolicy::Instant
                }
            }
            _ => DurationPolicy::Instant,
        }
    } else if let Ok(dur) = tbl.get::<f32>("duration") {
        if dur.is_finite() && dur > 0.0 {
            DurationPolicy::Duration(dur)
        } else {
            DurationPolicy::Instant
        }
    } else {
        DurationPolicy::Instant
    };

    let period: Option<f32> = tbl
        .get::<f32>("period")
        .ok()
        .filter(|&p| p.is_finite() && p >= 1e-3);
    let execute_periodic_on_apply: bool = tbl.get("execute_periodic_on_apply").unwrap_or(false);
    let stacking = match tbl
        .get::<String>("stacking")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "aggregatebysource" | "aggregate_by_source" | "by_source" => {
            StackingPolicy::AggregateBySource
        }
        "aggregatebytarget" | "aggregate_by_target" | "by_target" => {
            StackingPolicy::AggregateByTarget
        }
        _ => StackingPolicy::None,
    };
    let max_stacks: u32 = tbl.get("max_stacks").unwrap_or(1).max(1);
    let refresh_duration_on_stack: bool = tbl.get("refresh_duration_on_stack").unwrap_or(true);
    let reset_period_on_stack: bool = tbl.get("reset_period_on_stack").unwrap_or(false);

    let mut modifiers = Vec::new();
    if let Ok(mods_tbl) = tbl.get::<Table>("modifiers") {
        for item in mods_tbl.sequence_values::<Table>() {
            let mt = item?;
            let attribute: String = mt
                .get("attr")
                .or_else(|_| mt.get("attribute"))
                .map_err(|_| mlua::Error::runtime("Modifier missing 'attr' field"))?;
            let op_str: String = mt.get("op").unwrap_or_else(|_| "Add".to_string());
            let op = match op_str.to_ascii_lowercase().as_str() {
                "multiply" | "mul" => ModifierOp::Multiply,
                "divide" | "div" => ModifierOp::Divide,
                "override" | "set" => ModifierOp::Override,
                _ => ModifierOp::Add,
            };
            let magnitude = if let Ok(fn_name) = mt.get::<String>("custom_calc") {
                ModifierMagnitude::CustomCalc {
                    function_name: fn_name,
                    fallback: finite_f32(mt.get("value").unwrap_or(0.0), 0.0),
                }
            } else if let Ok(sbc_tag) = mt.get::<String>("set_by_caller") {
                ModifierMagnitude::SetByCaller {
                    tag: GameplayTag::new(sbc_tag),
                    default_value: finite_f32(mt.get("value").unwrap_or(0.0), 0.0),
                }
            } else if let Ok(src_attr) = mt.get::<String>("source_attr") {
                ModifierMagnitude::AttributeBased {
                    source_attr: src_attr,
                    coeff: finite_f32(mt.get("coeff").unwrap_or(1.0), 1.0),
                    bias: finite_f32(mt.get("bias").unwrap_or(0.0), 0.0),
                    use_target: mt.get("use_target").unwrap_or(false),
                }
            } else {
                ModifierMagnitude::ScalableFloat {
                    value: finite_f32(mt.get("value").unwrap_or(0.0), 0.0),
                }
            };
            modifiers.push(GameplayEffectModifier {
                attribute,
                op,
                magnitude,
            });
        }
    }

    let granted_tags = parse_string_vec(tbl, "granted_tags");
    let asset_tags = parse_string_vec(tbl, "asset_tags");
    let application_required_tags = parse_string_vec(tbl, "application_required_tags");
    let application_blocked_tags = parse_string_vec(tbl, "application_blocked_tags");
    let ongoing_required_tags = parse_string_vec(tbl, "ongoing_required_tags");
    let remove_effects_with_tags = parse_string_vec(tbl, "remove_effects_with_tags");
    let gameplay_cues = {
        let mut c = parse_string_vec(tbl, "cues");
        if c.is_empty() {
            c = parse_string_vec(tbl, "gameplay_cues");
        }
        c
    };

    Ok(GameplayEffectDef {
        id,
        duration_policy,
        period,
        execute_periodic_on_apply,
        stacking,
        max_stacks,
        refresh_duration_on_stack,
        reset_period_on_stack,
        modifiers,
        granted_tags,
        asset_tags,
        application_required_tags,
        application_blocked_tags,
        ongoing_required_tags,
        remove_effects_with_tags,
        gameplay_cues,
    })
}

/// Cached stateless `ctx` SDK prototype & metatable stored once per `Lua` VM in `app_data`.
/// Eliminates allocating ~35 Luau tables and ~252 boxed Rust closures on every entity hook call!
struct CachedCtxProto {
    _proto_key: mlua::RegistryKey,
    ctx_mt_key: mlua::RegistryKey,
}

fn get_or_init_ctx_metatable(lua: &Lua) -> LuaResult<Table> {
    if let Some(cached) = lua.app_data_ref::<CachedCtxProto>() {
        return lua.registry_value::<Table>(&cached.ctx_mt_key);
    }
    let proto = build_stateless_ctx_prototype(lua)?;
    let ctx_mt = lua.create_table()?;
    ctx_mt.set("__index", proto.clone())?;
    let proto_key = lua.create_registry_value(proto)?;
    let ctx_mt_key = lua.create_registry_value(ctx_mt.clone())?;
    lua.set_app_data(CachedCtxProto {
        _proto_key: proto_key,
        ctx_mt_key,
    });
    Ok(ctx_mt)
}

/// Build the rich `ctx` table passed into Luau `ScriptComp` callbacks, `GameplayAbility` coroutines,
/// and `GameplayCue` handlers. Shares one pre-registered stateless SDK prototype table per `Lua` VM
/// via metatable `__index` (zero sub-table / 252-closure churn per hook!), while dynamic frame fields
/// (`dt`, `sim_time`) and invocation identity (`current_owner`, `current_source_label`) stay live
/// across multi-frame `coroutine.yield()` boundaries via `FrameBridge`!
pub fn build_script_context(
    lua: &Lua,
    owner: EntityId,
    target: Option<EntityId>,
    ability_id: Option<&str>,
    source_label: &str,
    params: &BTreeMap<String, ScriptValue>,
    task_factory: Option<&Function>,
) -> LuaResult<Table> {
    if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
        b.borrow_mut()
            .set_invocation_context(owner, target, ability_id, source_label);
    }
    let ctx_mt = get_or_init_ctx_metatable(lua)?;

    let ctx = lua.create_table()?;
    ctx.set("owner", owner.0)?;
    if let Some(tid) = target {
        ctx.set("target", tid.0)?;
    }
    if let Some(aid) = ability_id {
        ctx.set("ability_id", aid)?;
        let aid_str = aid.to_string();
        ctx.set(
            "commit_ability",
            lua.create_function(move |lua, ()| -> LuaResult<(bool, Option<String>)> {
                let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() else {
                    return Ok((false, Some("No active FrameBridge".to_string())));
                };
                let mut br = b.borrow_mut();
                let res = br
                    .ascs
                    .get_mut(&owner)
                    .ok_or_else(|| "Owner has no AbilitySystemComp".to_string())
                    .and_then(|asc| asc.commit_ability(&aid_str, owner.0));
                match res {
                    Ok(_) => {
                        br.commands.push(ScriptCommand::CommitAbility {
                            entity: owner,
                            ability_id: aid_str.clone(),
                        });
                        Ok((true, None))
                    }
                    Err(reason) => Ok((false, Some(reason))),
                }
            })?,
        )?;
    }
    ctx.set("params", script_params_to_table(lua, params)?)?;
    if let Some(tf) = task_factory {
        let task_api: Table = tf.call(())?;
        ctx.set("task", task_api)?;
    }
    let _ = ctx.set_metatable(Some(ctx_mt));
    Ok(ctx)
}

fn parse_chem_elem(s: &str) -> ElementKind {
    match s.to_ascii_lowercase().as_str() {
        "fire" | "heat" | "burn" => ElementKind::Fire,
        "water" | "rain" | "wet" => ElementKind::Water,
        "oil" | "sludge" => ElementKind::Oil,
        "frost" | "ice" | "cold" => ElementKind::Frost,
        "electricity" | "electric" | "lightning" | "shock" => ElementKind::Electricity,
        "wind" => ElementKind::Wind,
        "fuel" | "grass" => ElementKind::Fuel,
        "extinguish" | "douse" => ElementKind::Extinguish,
        _ => ElementKind::Fire,
    }
}

/// Build ONCE per `Lua` VM: stateless SDK prototype table holding all sub-tables (`ctx.world`, `ctx.gas`,
/// `ctx.anim`, `ctx.terrain`, `ctx.chem`, `ctx.input`, `ctx.ui`, `ctx.audio`, `ctx.debug`, etc.) plus
/// chained metatable `__index` serving live `dt` / `sim_time` from `FrameBridge`.
fn build_stateless_ctx_prototype(lua: &Lua) -> LuaResult<Table> {
    let ctx = lua.create_table()?;

    // Dynamic metatable for `ctx.dt` and `ctx.sim_time` so suspended coroutines never see stale frame times!
    let mt = lua.create_table()?;
    mt.set(
        "__index",
        lua.create_function(|lua, (_tbl, key): (Table, String)| -> LuaResult<Value> {
            match key.as_str() {
                "dt" => {
                    let dt = lua
                        .app_data_ref::<RefCell<FrameBridge>>()
                        .map(|b| b.borrow().dt)
                        .unwrap_or(1.0 / 60.0);
                    Ok(Value::Number(dt as f64))
                }
                "sim_time" => {
                    let st = lua
                        .app_data_ref::<RefCell<FrameBridge>>()
                        .map(|b| b.borrow().sim_time)
                        .unwrap_or(0.0);
                    Ok(Value::Number(st as f64))
                }
                _ => Ok(Value::Nil),
            }
        })?,
    )?;
    let _ = ctx.set_metatable(Some(mt));

    // Logging helpers (read current_source_label dynamically from FrameBridge)
    ctx.set(
        "log",
        lua.create_function(|lua, msg: String| {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let source = br.current_source_label.clone();
                br.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Info,
                    source,
                    message: msg,
                });
            }
            Ok(())
        })?,
    )?;
    ctx.set(
        "warn",
        lua.create_function(|lua, msg: String| {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let source = br.current_source_label.clone();
                br.logs.push(ScriptLogEntry {
                    level: ScriptLogLevel::Warn,
                    source,
                    message: msg,
                });
            }
            Ok(())
        })?,
    )?;

    // Cue emitter: ctx.cue(tag, payload?)
    ctx.set(
        "cue",
        lua.create_function(|lua, (tag, payload_opt): (String, Option<Value>)| {
            let (position, payload) = match payload_opt {
                Some(ref val) => {
                    let pos = if let Value::Table(ref t) = *val {
                        t.get::<Value>("pos").ok().and_then(|pv| parse_vec3(&pv).ok())
                    } else {
                        None
                    };
                    let json = lua
                        .from_value::<serde_json::Value>(val.clone())
                        .unwrap_or(serde_json::Value::Null);
                    (pos, json)
                }
                None => (None, serde_json::Value::Null),
            };
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let owner = br.current_owner;
                let target = br.current_target.unwrap_or(owner);
                br.commands.push(ScriptCommand::EmitGameplayCue {
                    cue: GameplayCueEvent {
                        cue_tag: GameplayTag::new(tag),
                        op: GameplayCueOp::Executed,
                        source_entity: owner.0,
                        target_entity: target.0,
                        magnitude: 0.0,
                        position,
                        payload,
                    },
                });
            }
            Ok(())
        })?,
    )?;

    // ── ctx.world ──
    let world_api = lua.create_table()?;
    world_api.set(
        "get_pos",
        lua.create_function(|lua, eid: u64| -> LuaResult<Value> {
            let pos = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().positions.get(&EntityId(eid)).copied());
            match pos {
                Some(p) => Ok(Value::Table(vec3_to_table(lua, p)?)),
                None => Ok(Value::Nil),
            }
        })?,
    )?;
    world_api.set(
        "set_pos",
        lua.create_function(|lua, (eid, v): (u64, Value)| {
            let pos = parse_vec3(&v)?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                br.positions.insert(EntityId(eid), pos);
                br.commands.push(ScriptCommand::SetPosition {
                    entity: EntityId(eid),
                    pos,
                });
            }
            Ok(())
        })?,
    )?;
    world_api.set(
        "translate",
        lua.create_function(|lua, (eid, v): (u64, Value)| {
            let delta = parse_vec3(&v)?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                if let Some(p) = br.positions.get_mut(&EntityId(eid)) {
                    p[0] += delta[0];
                    p[1] += delta[1];
                    p[2] += delta[2];
                }
                br.commands.push(ScriptCommand::Translate {
                    entity: EntityId(eid),
                    delta,
                });
            }
            Ok(())
        })?,
    )?;
    world_api.set(
        "set_active",
        lua.create_function(|lua, (eid, act): (u64, bool)| {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                br.active.insert(EntityId(eid), act);
                br.commands.push(ScriptCommand::SetActive {
                    entity: EntityId(eid),
                    active: act,
                });
            }
            Ok(())
        })?,
    )?;
    world_api.set(
        "get_color",
        lua.create_function(|lua, eid: u64| -> LuaResult<(Value, Value)> {
            let pair = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().colors.get(&EntityId(eid)).copied());
            match pair {
                Some((rgb, ramp)) => {
                    let t = lua.create_table()?;
                    t.set(1, rgb[0])?;
                    t.set(2, rgb[1])?;
                    t.set(3, rgb[2])?;
                    Ok((Value::Table(t), Value::Integer(ramp as i32)))
                }
                None => Ok((Value::Nil, Value::Nil)),
            }
        })?,
    )?;
    world_api.set(
        "set_color",
        lua.create_function(|lua, (eid, rgb_val, ramp): (u64, Value, Option<u8>)| {
            let color = parse_rgb(&rgb_val)?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let next_ramp = ramp.unwrap_or_else(|| {
                    br.colors
                        .get(&EntityId(eid))
                        .map(|(_, r)| *r)
                        .unwrap_or(0)
                });
                br.colors.insert(EntityId(eid), (color, next_ramp));
                br.commands.push(ScriptCommand::SetMaterialColor {
                    entity: EntityId(eid),
                    color,
                    ramp_id: ramp,
                });
            }
            Ok(())
        })?,
    )?;
    world_api.set(
        "flash_color",
        lua.create_function(
            |lua, (eid, rgb_val, duration, ramp): (u64, Value, Option<f32>, Option<u8>)| {
                let color = parse_rgb(&rgb_val)?;
                let dur = finite_f32(duration.unwrap_or(0.12), 0.12).clamp(0.016, 10.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut()
                        .commands
                        .push(ScriptCommand::FlashMaterialColor {
                            entity: EntityId(eid),
                            color,
                            ramp_id: ramp,
                            duration: dur,
                        });
                }
                Ok(())
            },
        )?,
    )?;
    world_api.set(
        "set_emissive",
        lua.create_function(
            |lua, (eid, intensity, color_val): (u64, Option<f32>, Option<Value>)| {
                let norm_color = match color_val {
                    Some(Value::Nil) | None => None,
                    Some(v) => {
                        let raw = parse_vec3(&v)?;
                        let peak = raw[0].max(raw[1]).max(raw[2]);
                        let scale = if peak > 1.5 { 1.0 / 255.0 } else { 1.0 };
                        Some([
                            (raw[0] * scale).max(0.0),
                            (raw[1] * scale).max(0.0),
                            (raw[2] * scale).max(0.0),
                        ])
                    }
                };
                let clean_i = intensity.map(|v| finite_f32(v, 0.0).max(0.0));
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut()
                        .commands
                        .push(ScriptCommand::SetMaterialEmissive {
                            entity: EntityId(eid),
                            intensity: clean_i,
                            color: norm_color,
                        });
                }
                Ok(())
            },
        )?,
    )?;
    world_api.set(
        "set_light",
        lua.create_function(
            |lua,
             (eid, intensity, color_val, enabled): (
                u64,
                Option<f32>,
                Option<Value>,
                Option<bool>,
            )| {
                let norm_color = match color_val {
                    Some(Value::Nil) | None => None,
                    Some(v) => {
                        let raw = parse_vec3(&v)?;
                        let peak = raw[0].max(raw[1]).max(raw[2]);
                        let scale = if peak > 1.5 { 1.0 / 255.0 } else { 1.0 };
                        Some([
                            (raw[0] * scale).clamp(0.0, 1.0),
                            (raw[1] * scale).clamp(0.0, 1.0),
                            (raw[2] * scale).clamp(0.0, 1.0),
                        ])
                    }
                };
                let clean_i = intensity.map(|v| finite_f32(v, 0.0).max(0.0));
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::SetLight {
                        entity: EntityId(eid),
                        intensity: clean_i,
                        color: norm_color,
                        enabled,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    world_api.set(
        "find_by_name",
        lua.create_function(|lua, name: String| -> LuaResult<Option<u64>> {
            let found = lua.app_data_ref::<RefCell<FrameBridge>>().and_then(|b| {
                let br = b.borrow();
                br.names
                    .iter()
                    .filter(|(id, n)| {
                        br.active.get(id).copied().unwrap_or(true) && n.eq_ignore_ascii_case(&name)
                    })
                    .map(|(id, _)| id.0)
                    .min()
            });
            Ok(found)
        })?,
    )?;
    world_api.set(
        "find_by_tag",
        lua.create_function(|lua, tag: String| -> LuaResult<Table> {
            let out = lua.create_table()?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let br = b.borrow();
                let mut ids: Vec<u64> = br
                    .entity_tags
                    .iter()
                    .filter(|(id, tags)| {
                        br.active.get(id).copied().unwrap_or(true)
                            && tags.iter().any(|t| t.eq_ignore_ascii_case(&tag))
                    })
                    .map(|(id, _)| id.0)
                    .collect();
                ids.sort_unstable();
                for (i, id) in ids.into_iter().enumerate() {
                    out.set(i + 1, id)?;
                }
            }
            Ok(out)
        })?,
    )?;
    world_api.set(
        "query_radius",
        lua.create_function(
            |lua, (origin_val, radius, exclude): (Value, f32, Option<u64>)| -> LuaResult<Table> {
                let origin = Vec3::from(parse_vec3(&origin_val)?);
                let r = finite_f32(radius, 0.0).max(0.0);
                let r2 = r * r;
                let out = lua.create_table()?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let br = b.borrow();
                    let mut hits: Vec<(u64, f32)> = br
                        .positions
                        .iter()
                        .filter(|&(id, _)| {
                            exclude != Some(id.0) && br.active.get(id).copied().unwrap_or(true)
                        })
                        .filter_map(|(&id, &pos)| {
                            let d2 = Vec3::from(pos).distance_squared(origin);
                            if d2 <= r2 { Some((id.0, d2)) } else { None }
                        })
                        .collect();
                    hits.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    for (i, (id, _)) in hits.into_iter().enumerate() {
                        out.set(i + 1, id)?;
                    }
                }
                Ok(out)
            },
        )?,
    )?;
    world_api.set(
        "spawn_particle_burst",
        lua.create_function(
            |lua,
             (a1, a2, a3, a4, a5, a6): (Value, Value, Value, Value, Value, Value)| {
                // Canonical 6-arg: (name, pos, rgb, count?, radius?, ttl?)
                // Shorthand 4-arg: (pos, rgb, count?, ttl?)
                let (name, pos_val, rgb_val, count, radius, ttl) = match a1 {
                    Value::String(s) => (
                        s.to_str()?.to_string(),
                        a2,
                        a3,
                        Option::<usize>::from_lua(a4, lua)?,
                        Option::<f32>::from_lua(a5, lua)?,
                        Option::<f32>::from_lua(a6, lua)?,
                    ),
                    Value::Table(_) => (
                        "ParticleBurst".to_string(),
                        a1,
                        a2,
                        Option::<usize>::from_lua(a3, lua)?,
                        None,
                        Option::<f32>::from_lua(a4, lua)?,
                    ),
                    other => {
                        return Err(mlua::Error::FromLuaConversionError {
                            from: other.type_name(),
                            to: "String or Vec3 table".to_string(),
                            message: Some(
                                "spawn_particle_burst expects (name, pos, rgb, count?, radius?, ttl?) or (pos, rgb, count?, ttl?)"
                                    .to_string(),
                            ),
                        });
                    }
                };
                let pos = parse_vec3(&pos_val)?;
                let color = parse_rgb(&rgb_val)?;
                let c = count.unwrap_or(64).clamp(4, 1024);
                let r = finite_f32(radius.unwrap_or(0.6), 0.6).clamp(0.1, 8.0);
                let ttl_opt = ttl.map(|t| finite_f32(t, 0.35).clamp(0.02, 60.0));
                let seed = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| {
                        let br = b.borrow();
                        let t_bits = (br.sim_time * 1000.0) as u32;
                        1337u32
                            .wrapping_add(t_bits)
                            .wrapping_add((br.commands.len() as u32).wrapping_mul(97))
                    })
                    .unwrap_or(1337);
                let bp = EntityBlueprint {
                    name,
                    tags: vec!["cue_vfx".into()],
                    transform: Transform {
                        pos,
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "particle_volume",
                    &ParticleVolumeComp {
                        half_extents: [r, r * 0.6, r],
                        count: c,
                        radius: 0.08,
                        seed,
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color,
                        ramp_id: 0,
                        footprint: FootprintShape::HardDisc,
                        opacity: 0.95,
                        outline_group_id: 40000,
                        ..Default::default()
                    },
                )
                .with_comp(
                    "anim",
                    &ProceduralAnimComp {
                        mode: AnimMode::OrbitSwirl,
                        speed: 3.5,
                        range: 0.35,
                    },
                );
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::SpawnBlueprint {
                        blueprint: bp,
                        ttl: ttl_opt,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    world_api.set(
        "despawn",
        lua.create_function(|lua, eid: u64| {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::DespawnEntity {
                    entity: EntityId(eid),
                });
            }
            Ok(())
        })?,
    )?;
    ctx.set("world", world_api)?;

    // ── ctx.physics ──
    let phys_api = lua.create_table()?;
    phys_api.set(
        "apply_impulse",
        lua.create_function(|lua, (pos_v, imp_v, radius): (Value, Value, f32)| {
            let pos = parse_vec3(&pos_v)?;
            let impulse = parse_vec3(&imp_v)?;
            let r = finite_f32(radius, 0.5).clamp(0.05, 50.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::ApplyImpulse {
                    pos,
                    impulse,
                    radius: r,
                });
            }
            Ok(())
        })?,
    )?;
    ctx.set("physics", phys_api)?;

    // ── ctx.gas ──
    let gas_api = lua.create_table()?;
    gas_api.set(
        "get_attr",
        lua.create_function(|lua, (eid, attr): (u64, String)| -> LuaResult<Option<f32>> {
            let v = lua.app_data_ref::<RefCell<FrameBridge>>().and_then(|b| {
                b.borrow()
                    .ascs
                    .get(&EntityId(eid))
                    .and_then(|asc| asc.attributes.get_current(&attr))
            });
            Ok(v)
        })?,
    )?;
    gas_api.set(
        "get_base_attr",
        lua.create_function(|lua, (eid, attr): (u64, String)| -> LuaResult<Option<f32>> {
            let v = lua.app_data_ref::<RefCell<FrameBridge>>().and_then(|b| {
                b.borrow()
                    .ascs
                    .get(&EntityId(eid))
                    .and_then(|asc| asc.attributes.get_base(&attr))
            });
            Ok(v)
        })?,
    )?;
    gas_api.set(
        "has_tag",
        lua.create_function(|lua, (eid, tag): (u64, String)| -> LuaResult<bool> {
            let gt = GameplayTag::new(tag);
            let res = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().ascs.get(&EntityId(eid)).map(|asc| asc.has_tag(&gt)))
                .unwrap_or(false);
            Ok(res)
        })?,
    )?;
    gas_api.set(
        "add_tag",
        lua.create_function(|lua, (eid, tag): (u64, String)| {
            let gt = GameplayTag::new(tag);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                if let Some(asc) = br.ascs.get_mut(&EntityId(eid)) {
                    asc.add_loose_tag(&gt);
                }
                br.commands.push(ScriptCommand::AddLooseTag {
                    entity: EntityId(eid),
                    tag: gt,
                });
            }
            Ok(())
        })?,
    )?;
    gas_api.set(
        "remove_tag",
        lua.create_function(|lua, (eid, tag): (u64, String)| {
            let gt = GameplayTag::new(tag);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                if let Some(asc) = br.ascs.get_mut(&EntityId(eid)) {
                    asc.remove_loose_tag(&gt);
                }
                br.commands.push(ScriptCommand::RemoveLooseTag {
                    entity: EntityId(eid),
                    tag: gt,
                });
            }
            Ok(())
        })?,
    )?;
    gas_api.set(
        "apply_effect",
        lua.create_function(
            |lua, (target_id, ge_tbl, sbc_opt): (u64, Table, Option<Table>)| {
                let def = parse_luau_effect_def(&ge_tbl)?;
                let mut sbc = BTreeMap::new();
                if let Some(st) = sbc_opt {
                    for pair in st.pairs::<String, f32>() {
                        if let Ok((k, v)) = pair {
                            if v.is_finite() {
                                sbc.insert(k, v);
                            }
                        }
                    }
                }
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let owner = br.current_owner;
                    // Keep bridge ASC snapshot in sync for non-CustomCalc effects so subsequent
                    // same-tick `get_attr`, `has_tag`, and `commit_ability` observe consistent state!
                    let has_custom = def
                        .modifiers
                        .iter()
                        .any(|m| matches!(m.magnitude, ModifierMagnitude::CustomCalc { .. }));
                    if !has_custom {
                        let src_attrs = br.ascs.get(&owner).map(|a| a.attributes.clone());
                        if let Some(t_asc) = br.ascs.get_mut(&EntityId(target_id)) {
                            t_asc.apply_effect(
                                def.clone(),
                                owner.0,
                                target_id,
                                src_attrs.as_ref(),
                                sbc.clone(),
                                &[],
                            );
                        }
                    }
                    br.commands.push(ScriptCommand::ApplyGameplayEffect {
                        source: owner,
                        target: EntityId(target_id),
                        def,
                        set_by_caller: sbc,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    gas_api.set(
        "activate",
        lua.create_function(|lua, (eid, ability_id, target_opt): (u64, String, Option<u64>)| {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::TryActivateAbility {
                        entity: EntityId(eid),
                        ability_id,
                        target: target_opt.map(EntityId),
                    });
            }
            Ok(())
        })?,
    )?;
    gas_api.set(
        "cancel_with_tags",
        lua.create_function(|lua, (eid, tags_tbl): (u64, Table)| {
            let mut tags = Vec::new();
            for s in tags_tbl.sequence_values::<String>() {
                if let Ok(tag) = s {
                    tags.push(GameplayTag::new(tag));
                }
            }
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::CancelAbilitiesWithTags {
                        entity: EntityId(eid),
                        tags,
                    });
            }
            Ok(())
        })?,
    )?;
    gas_api.set(
        "send_event",
        lua.create_function(
            |lua,
             (target_id, tag, mag_opt, payload_opt): (
                u64,
                String,
                Option<f32>,
                Option<Value>,
            )| {
                let payload = payload_opt
                    .and_then(|v| lua.from_value::<serde_json::Value>(v).ok())
                    .unwrap_or(serde_json::Value::Null);
                let mag = finite_f32(mag_opt.unwrap_or(0.0), 0.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let owner = br.current_owner;
                    br.commands.push(ScriptCommand::SendGameplayEvent {
                        event: GameplayEvent {
                            tag: GameplayTag::new(tag),
                            instigator: owner.0,
                            target: target_id,
                            magnitude: mag,
                            payload,
                        },
                    });
                }
                Ok(())
            },
        )?,
    )?;
    ctx.set("gas", gas_api)?;

    // ── ctx.anim ──
    let anim_api = lua.create_table()?;
    anim_api.set(
        "play",
        lua.create_function(
            |lua, (a1, a2, a3): (Value, Option<Value>, Option<Value>)| -> LuaResult<()> {
                // Supports BOTH `(entity, clip_or_state, crossfade?)` and legacy `(clip_or_state, crossfade?, entity?)`.
                let (ent_opt, clip_or_state, crossfade_opt) = match a1 {
                    Value::Integer(id) => {
                        let clip = match a2 {
                            Some(Value::String(s)) => s.to_str()?.to_string(),
                            _ => return Ok(()),
                        };
                        let cf = match a3 {
                            Some(Value::Number(n)) => Some(n as f32),
                            Some(Value::Integer(n)) => Some(n as f32),
                            _ => None,
                        };
                        (Some(id.max(0) as u64), clip, cf)
                    }
                    Value::Number(id) => {
                        let clip = match a2 {
                            Some(Value::String(s)) => s.to_str()?.to_string(),
                            _ => return Ok(()),
                        };
                        let cf = match a3 {
                            Some(Value::Number(n)) => Some(n as f32),
                            Some(Value::Integer(n)) => Some(n as f32),
                            _ => None,
                        };
                        (Some(id.max(0.0) as u64), clip, cf)
                    }
                    Value::String(s) => {
                        let cf = match a2 {
                            Some(Value::Number(n)) => Some(n as f32),
                            Some(Value::Integer(n)) => Some(n as f32),
                            _ => None,
                        };
                        let ent = match a3 {
                            Some(Value::Integer(id)) => Some(id.max(0) as u64),
                            Some(Value::Number(id)) => Some(id.max(0.0) as u64),
                            _ => None,
                        };
                        (ent, s.to_str()?.to_string(), cf)
                    }
                    _ => return Ok(()),
                };
                let crossfade = finite_f32(crossfade_opt.unwrap_or(0.0), 0.0).clamp(0.0, 5.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimPlay {
                        entity,
                        clip_or_state,
                        crossfade,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "play_layer",
        lua.create_function(
            |lua, (a1, a2, a3, a4): (Value, Value, Option<Value>, Option<Value>)| -> LuaResult<()> {
                // Supports BOTH `(entity, layer, clip, opts?)` and legacy `(layer, clip, opts?, entity?)`.
                let (ent_opt, layer_name, clip_name, opts_opt) = match a1 {
                    Value::Integer(id) => {
                        let Value::String(ls) = a2 else {
                            return Ok(());
                        };
                        let Some(Value::String(cs)) = a3 else {
                            return Ok(());
                        };
                        let opts = match a4 {
                            Some(Value::Table(t)) => Some(t),
                            _ => None,
                        };
                        (Some(id.max(0) as u64), ls.to_str()?.to_string(), cs.to_str()?.to_string(), opts)
                    }
                    Value::Number(id) => {
                        let Value::String(ls) = a2 else {
                            return Ok(());
                        };
                        let Some(Value::String(cs)) = a3 else {
                            return Ok(());
                        };
                        let opts = match a4 {
                            Some(Value::Table(t)) => Some(t),
                            _ => None,
                        };
                        (Some(id.max(0.0) as u64), ls.to_str()?.to_string(), cs.to_str()?.to_string(), opts)
                    }
                    Value::String(ls) => {
                        let Value::String(cs) = a2 else {
                            return Ok(());
                        };
                        let opts = match a3 {
                            Some(Value::Table(t)) => Some(t),
                            _ => None,
                        };
                        let ent = match a4 {
                            Some(Value::Integer(id)) => Some(id.max(0) as u64),
                            Some(Value::Number(id)) => Some(id.max(0.0) as u64),
                            _ => None,
                        };
                        (ent, ls.to_str()?.to_string(), cs.to_str()?.to_string(), opts)
                    }
                    _ => return Ok(()),
                };
                let mut mask: Option<BoneMask> = None;
                let mut mode: Option<LayerBlendMode> = None;
                let mut blend_in = 0.08f32;
                let mut blend_out = 0.12f32;
                let mut looping = false;
                if let Some(opts) = opts_opt {
                    if let Ok(m_tbl) = opts.get::<Table>("mask") {
                        let mut roots = Vec::new();
                        for item in m_tbl.sequence_values::<String>() {
                            if let Ok(s) = item {
                                if !s.trim().is_empty() {
                                    roots.push(s);
                                }
                            }
                        }
                        if !roots.is_empty() {
                            mask = Some(BoneMask::from_roots(roots));
                        }
                    }
                    if let Ok(m_str) = opts.get::<String>("mode") {
                        mode = match m_str.to_ascii_lowercase().as_str() {
                            "additive" => Some(LayerBlendMode::Additive),
                            _ => Some(LayerBlendMode::Override),
                        };
                    }
                    if let Ok(bi) = opts.get::<f32>("blend_in") {
                        blend_in = finite_f32(bi, 0.08).clamp(0.0, 10.0);
                    }
                    if let Ok(bo) = opts.get::<f32>("blend_out") {
                        blend_out = finite_f32(bo, 0.12).clamp(0.0, 10.0);
                    }
                    if let Ok(lp) = opts.get::<bool>("looping") {
                        looping = lp;
                    }
                }
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimPlayLayer {
                        entity,
                        layer_name,
                        clip_name,
                        mask,
                        mode,
                        blend_in,
                        blend_out,
                        looping,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "stop_layer",
        lua.create_function(
            |lua, (a1, a2): (Value, Option<Value>)| -> LuaResult<()> {
                let (ent_opt, layer_name) = match a1 {
                    Value::Integer(id) => {
                        let Some(Value::String(s)) = a2 else {
                            return Ok(());
                        };
                        (Some(id.max(0) as u64), s.to_str()?.to_string())
                    }
                    Value::Number(id) => {
                        let Some(Value::String(s)) = a2 else {
                            return Ok(());
                        };
                        (Some(id.max(0.0) as u64), s.to_str()?.to_string())
                    }
                    Value::String(s) => {
                        let ent = match a2 {
                            Some(Value::Integer(id)) => Some(id.max(0) as u64),
                            Some(Value::Number(id)) => Some(id.max(0.0) as u64),
                            _ => None,
                        };
                        (ent, s.to_str()?.to_string())
                    }
                    _ => return Ok(()),
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimStopLayer {
                        entity,
                        layer_name,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "set_param",
        lua.create_function(
            |lua, (a1, a2, a3): (Value, Value, Option<Value>)| -> LuaResult<()> {
                let (ent_opt, param, raw_val) = match a1 {
                    Value::Integer(id) => {
                        let Value::String(ps) = a2 else {
                            return Ok(());
                        };
                        let Some(v) = a3 else {
                            return Ok(());
                        };
                        (Some(id.max(0) as u64), ps.to_str()?.to_string(), v)
                    }
                    Value::Number(id) => {
                        let Value::String(ps) = a2 else {
                            return Ok(());
                        };
                        let Some(v) = a3 else {
                            return Ok(());
                        };
                        (Some(id.max(0.0) as u64), ps.to_str()?.to_string(), v)
                    }
                    Value::String(ps) => {
                        let ent = match a3 {
                            Some(Value::Integer(id)) => Some(id.max(0) as u64),
                            Some(Value::Number(id)) => Some(id.max(0.0) as u64),
                            _ => None,
                        };
                        (ent, ps.to_str()?.to_string(), a2)
                    }
                    _ => return Ok(()),
                };
                let value = match raw_val {
                    Value::Boolean(b) => AnimParamValue::Bool(b),
                    Value::Integer(n) => AnimParamValue::Float(finite_f32(n as f32, 0.0)),
                    Value::Number(n) => AnimParamValue::Float(finite_f32(n as f32, 0.0)),
                    _ => return Ok(()),
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimSetParam {
                        entity,
                        param,
                        value,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "set_float",
        lua.create_function(
            |lua, (param, val, ent_opt): (String, f32, Option<u64>)| -> LuaResult<()> {
                let v = finite_f32(val, 0.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimSetParam {
                        entity,
                        param,
                        value: AnimParamValue::Float(v),
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "set_bool",
        lua.create_function(
            |lua, (param, val, ent_opt): (String, bool, Option<u64>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimSetParam {
                        entity,
                        param,
                        value: AnimParamValue::Bool(val),
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "set_int",
        lua.create_function(
            |lua, (param, val, ent_opt): (String, i32, Option<u64>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimSetParam {
                        entity,
                        param,
                        value: AnimParamValue::Int(val),
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "set_trigger",
        lua.create_function(
            |lua, (param, ent_opt): (String, Option<u64>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimSetParam {
                        entity,
                        param,
                        value: AnimParamValue::Trigger(true),
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "set_ik_target",
        lua.create_function(
            |lua, (a1, a2, a3, a4, a5): (Value, Value, Option<Value>, Option<Value>, Option<Value>)| -> LuaResult<()> {
                // Supports BOTH `(entity, ik_name, pos, weight?, enabled?)` and legacy `(ik_name, pos, weight?, enabled?, entity?)`.
                let (ent_opt, ik_name, pos_val, weight_opt, enabled_opt) = match a1 {
                    Value::Integer(id) => {
                        let Value::String(s) = a2 else {
                            return Ok(());
                        };
                        let Some(pv) = a3 else {
                            return Ok(());
                        };
                        let w = match a4 {
                            Some(Value::Number(n)) => Some(n as f32),
                            Some(Value::Integer(n)) => Some(n as f32),
                            _ => None,
                        };
                        let en = match a5 {
                            Some(Value::Boolean(b)) => Some(b),
                            _ => None,
                        };
                        (Some(id.max(0) as u64), s.to_str()?.to_string(), pv, w, en)
                    }
                    Value::Number(id) => {
                        let Value::String(s) = a2 else {
                            return Ok(());
                        };
                        let Some(pv) = a3 else {
                            return Ok(());
                        };
                        let w = match a4 {
                            Some(Value::Number(n)) => Some(n as f32),
                            Some(Value::Integer(n)) => Some(n as f32),
                            _ => None,
                        };
                        let en = match a5 {
                            Some(Value::Boolean(b)) => Some(b),
                            _ => None,
                        };
                        (Some(id.max(0.0) as u64), s.to_str()?.to_string(), pv, w, en)
                    }
                    Value::String(s) => {
                        let w = match a3 {
                            Some(Value::Number(n)) => Some(n as f32),
                            Some(Value::Integer(n)) => Some(n as f32),
                            _ => None,
                        };
                        let en = match a4 {
                            Some(Value::Boolean(b)) => Some(b),
                            _ => None,
                        };
                        let ent = match a5 {
                            Some(Value::Integer(id)) => Some(id.max(0) as u64),
                            Some(Value::Number(id)) => Some(id.max(0.0) as u64),
                            _ => None,
                        };
                        (ent, s.to_str()?.to_string(), a2, w, en)
                    }
                    _ => return Ok(()),
                };
                let target_world = parse_vec3(&pos_val)?;
                let weight = weight_opt.map(|w| finite_f32(w, 1.0).clamp(0.0, 1.0));
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands.push(ScriptCommand::AnimSetIkTarget {
                        entity,
                        ik_name,
                        target_world,
                        weight,
                        enabled: enabled_opt,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "set_quantize_fps",
        lua.create_function(
            |lua, (fps_opt, ent_opt): (Option<f32>, Option<u64>)| -> LuaResult<()> {
                let fps = fps_opt
                    .filter(|&f| f.is_finite() && f >= 1.0)
                    .map(|f| f.clamp(1.0, 240.0));
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands
                        .push(ScriptCommand::AnimSetQuantizeFps { entity, fps });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "squash_stretch",
        lua.create_function(
            |lua, (scale_y, dur_opt, ent_opt): (f32, Option<f32>, Option<u64>)| -> LuaResult<()> {
                let sy = finite_f32(scale_y, 0.75).clamp(0.35, 2.2);
                let duration = finite_f32(dur_opt.unwrap_or(0.22), 0.22).clamp(0.02, 2.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.commands
                        .push(ScriptCommand::AnimSquashStretch {
                            entity,
                            scale_y: sy,
                            duration,
                        });
                }
                Ok(())
            },
        )?,
    )?;
    anim_api.set(
        "get_state",
        lua.create_function(|lua, ent_opt: Option<u64>| -> LuaResult<Option<String>> {
            let res = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    let br = b.borrow();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.anim_snapshots.get(&entity).map(|s| s.current_state.clone())
                });
            Ok(res)
        })?,
    )?;
    anim_api.set(
        "get_time",
        lua.create_function(|lua, ent_opt: Option<u64>| -> LuaResult<Option<f32>> {
            let res = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    let br = b.borrow();
                    let entity = ent_opt.map(EntityId).unwrap_or(br.current_owner);
                    br.anim_snapshots.get(&entity).map(|s| s.state_time)
                });
            Ok(res)
        })?,
    )?;
    ctx.set("anim", anim_api)?;

    // ── ctx.terrain ──
    let terrain_api = lua.create_table()?;
    terrain_api.set(
        "get_height",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<Option<f32>> {
            if !x.is_finite() || !z.is_finite() {
                return Ok(None);
            }
            let res = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().sample_terrain_at(x, z).map(|s| s.height));
            Ok(res)
        })?,
    )?;
    terrain_api.set(
        "get_normal",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<Option<Table>> {
            if !x.is_finite() || !z.is_finite() {
                return Ok(None);
            }
            let n_opt = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().sample_terrain_at(x, z).map(|s| s.normal));
            if let Some(n) = n_opt {
                let t = lua.create_table()?;
                t.set(1, n[0])?;
                t.set(2, n[1])?;
                t.set(3, n[2])?;
                t.set("x", n[0])?;
                t.set("y", n[1])?;
                t.set("z", n[2])?;
                Ok(Some(t))
            } else {
                Ok(None)
            }
        })?,
    )?;
    terrain_api.set(
        "get_biome",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<Option<String>> {
            if !x.is_finite() || !z.is_finite() {
                return Ok(None);
            }
            let res = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().sample_terrain_at(x, z).map(|s| s.biome_name));
            Ok(res)
        })?,
    )?;
    terrain_api.set(
        "is_underwater",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<bool> {
            if !x.is_finite() || !z.is_finite() {
                return Ok(false);
            }
            let res = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().sample_terrain_at(x, z).map(|s| s.is_underwater))
                .unwrap_or(false);
            Ok(res)
        })?,
    )?;
    terrain_api.set(
        "get_flow",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<Table> {
            let fl = if x.is_finite() && z.is_finite() {
                lua.app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| b.borrow().sample_terrain_at(x, z).map(|s| s.flow))
                    .unwrap_or([0.0, 0.0])
            } else {
                [0.0, 0.0]
            };
            let t = lua.create_table()?;
            t.set(1, fl[0])?;
            t.set(2, fl[1])?;
            t.set("x", fl[0])?;
            t.set("z", fl[1])?;
            Ok(t)
        })?,
    )?;
    terrain_api.set(
        "sample",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<Value> {
            if !x.is_finite() || !z.is_finite() {
                return Ok(Value::Nil);
            }
            let s_opt = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().sample_terrain_at(x, z));
            match s_opt {
                Some(s) => lua.to_value(&s),
                None => Ok(Value::Nil),
            }
        })?,
    )?;
    terrain_api.set(
        "stamp_crater",
        lua.create_function(|lua, (x, z, radius, depth): (f32, f32, f32, f32)| {
            if !x.is_finite()
                || !z.is_finite()
                || !radius.is_finite()
                || radius <= 0.0
                || !depth.is_finite()
                || depth <= 0.0
            {
                return Ok(());
            }
            let r = radius.clamp(0.1, 20.0);
            let d = depth.clamp(0.02, 8.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                br.stamp_crater_snapshot(x, z, r, d);
                br.commands.push(ScriptCommand::TerrainStampCrater {
                    x,
                    z,
                    radius: r,
                    depth: d,
                });
            }
            Ok(())
        })?,
    )?;
    terrain_api.set(
        "add_trail",
        lua.create_function(
            |lua,
             (x, z, channel_str, radius_opt, strength_opt): (
                f32,
                f32,
                Option<String>,
                Option<f32>,
                Option<f32>,
            )| {
                let r_in = radius_opt.unwrap_or(0.45);
                let s_in = strength_opt.unwrap_or(1.0);
                if !x.is_finite()
                    || !z.is_finite()
                    || !r_in.is_finite()
                    || r_in <= 0.0
                    || !s_in.is_finite()
                    || s_in <= 0.0
                {
                    return Ok(());
                }
                let channel = match channel_str
                    .as_deref()
                    .unwrap_or("print")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "press" | "grass" => TrailChannel::Press,
                    "ripple" | "water" => TrailChannel::Ripple,
                    _ => TrailChannel::Print,
                };
                let radius = r_in.clamp(0.05, 8.0);
                let strength = s_in.clamp(0.05, 4.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::TerrainAddTrail {
                        x,
                        z,
                        channel,
                        radius,
                        strength,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    ctx.set("terrain", terrain_api)?;

    // ── ctx.chem (Persistent Environment Field & Elemental Chemistry API) ──
    let chem_api = lua.create_table()?;
    chem_api.set(
        "sample",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<Value> {
            let s_opt = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow_mut().sample_chem_at(x, z));
            match s_opt {
                Some(s) => lua.to_value(&s),
                None => Ok(Value::Nil),
            }
        })?,
    )?;
    chem_api.set(
        "get_temp",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<Option<f32>> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow_mut().sample_chem_at(x, z).map(|s| s.cell.temperature)))
        })?,
    )?;
    chem_api.set(
        "get_moisture",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<f32> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow_mut().sample_chem_at(x, z).map(|s| s.cell.moisture))
                .unwrap_or(0.0))
        })?,
    )?;
    chem_api.set(
        "get_burn",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<f32> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow_mut().sample_chem_at(x, z).map(|s| s.cell.burn))
                .unwrap_or(0.0))
        })?,
    )?;
    chem_api.set(
        "get_frost",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<f32> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow_mut().sample_chem_at(x, z).map(|s| s.cell.frost))
                .unwrap_or(0.0))
        })?,
    )?;
    chem_api.set(
        "get_charge",
        lua.create_function(|lua, (x, z): (f32, f32)| -> LuaResult<f32> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow_mut().sample_chem_at(x, z).map(|s| s.cell.charge))
                .unwrap_or(0.0))
        })?,
    )?;
    chem_api.set(
        "inject",
        lua.create_function(
            move |lua, (x, z, element_str, radius_opt, strength_opt): (f32, f32, String, Option<f32>, Option<f32>)| {
                let r = radius_opt.unwrap_or(1.0);
                let s = strength_opt.unwrap_or(1.0);
                if !x.is_finite() || !z.is_finite() || !r.is_finite() || r <= 0.0 || !s.is_finite() || s <= 0.0 {
                    return Ok(());
                }
                let elem = parse_chem_elem(&element_str);
                let rc = r.clamp(0.05, 16.0);
                let sc = s.clamp(0.05, 4.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    br.inject_chem_snapshot(x, z, rc, elem, sc);
                    br.commands.push(ScriptCommand::ChemInject {
                        x,
                        z,
                        radius: rc,
                        element: elem,
                        strength: sc,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    for (fn_name, elem) in [
        ("inject_fire", ElementKind::Fire),
        ("inject_water", ElementKind::Water),
        ("inject_oil", ElementKind::Oil),
        ("inject_frost", ElementKind::Frost),
        ("inject_electricity", ElementKind::Electricity),
    ] {
        chem_api.set(
            fn_name,
            lua.create_function(move |lua, (x, z, radius_opt, strength_opt): (f32, f32, Option<f32>, Option<f32>)| {
                let r = radius_opt.unwrap_or(1.2);
                let s = strength_opt.unwrap_or(1.0);
                if !x.is_finite() || !z.is_finite() || !r.is_finite() || r <= 0.0 || !s.is_finite() || s <= 0.0 {
                    return Ok(());
                }
                let rc = r.clamp(0.05, 16.0);
                let sc = s.clamp(0.05, 4.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    br.inject_chem_snapshot(x, z, rc, elem, sc);
                    br.commands.push(ScriptCommand::ChemInject {
                        x,
                        z,
                        radius: rc,
                        element: elem,
                        strength: sc,
                    });
                }
                Ok(())
            })?,
        )?;
    }
    ctx.set("chem", chem_api)?;

    // ── ctx.destruct (Destructible Voxel & Teardown Debris API) ──
    let destruct_api = lua.create_table()?;
    destruct_api.set(
        "get_integrity",
        lua.create_function(|lua, entity_id: u64| -> LuaResult<Option<f32>> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().destruct_snapshots.get(&EntityId(entity_id)).map(|v| v.0)))
        })?,
    )?;
    destruct_api.set(
        "remaining_voxels",
        lua.create_function(|lua, entity_id: u64| -> LuaResult<Option<usize>> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().destruct_snapshots.get(&EntityId(entity_id)).map(|v| v.1)))
        })?,
    )?;
    destruct_api.set(
        "blast",
        lua.create_function(|lua, (pos_tbl, radius, power_opt, entity_opt): (Table, f32, Option<f32>, Option<u64>)| {
            let x: f32 = pos_tbl.get(1).or_else(|_| pos_tbl.get("x")).unwrap_or(0.0);
            let y: f32 = pos_tbl.get(2).or_else(|_| pos_tbl.get("y")).unwrap_or(0.0);
            let z: f32 = pos_tbl.get(3).or_else(|_| pos_tbl.get("z")).unwrap_or(0.0);
            let power = power_opt.unwrap_or(5.0);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() || !radius.is_finite() || radius <= 0.0 || !power.is_finite() || power <= 0.0 {
                return Ok(());
            }
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::DestructBlast {
                    entity: entity_opt.map(EntityId),
                    pos: [x, y, z],
                    radius: radius.clamp(0.1, 12.0),
                    power: power.clamp(0.1, 40.0),
                });
            }
            Ok(())
        })?,
    )?;
    ctx.set("destruct", destruct_api)?;

    // ── ctx.pcg ──
    let pcg_api = lua.create_table()?;
    pcg_api.set(
        "get_seed",
        lua.create_function(|lua, ()| -> LuaResult<Option<u32>> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().pcg_seed))
        })?,
    )?;
    ctx.set("pcg", pcg_api)?;

    // ── ctx.char (Kinematic Character Controller API) ──
    let char_api = lua.create_table()?;
    char_api.set(
        "move",
        lua.create_function(
            |lua, (eid, a2, a3, a4, a5): (u64, Value, Value, Value, Value)| {
                // Canonical 5-arg: (entity, dx, dz, jump?, sprint?)
                // Also accepts 4-arg Vec2 shorthand: (entity, {dx, dz}, jump?, sprint?)
                let (dx, dz, jump_opt, sprint_opt) = match a2 {
                    Value::Table(t) => {
                        let x = t
                            .get::<Option<f32>>(1)?
                            .or(t.get::<Option<f32>>("x")?)
                            .unwrap_or(0.0);
                        let z = t
                            .get::<Option<f32>>(2)?
                            .or(t.get::<Option<f32>>("z")?)
                            .or(t.get::<Option<f32>>("y")?)
                            .unwrap_or(0.0);
                        (
                            x,
                            z,
                            Option::<bool>::from_lua(a3, lua)?,
                            Option::<bool>::from_lua(a4, lua)?,
                        )
                    }
                    other => (
                        f32::from_lua(other, lua)?,
                        f32::from_lua(a3, lua)?,
                        Option::<bool>::from_lua(a4, lua)?,
                        Option::<bool>::from_lua(a5, lua)?,
                    ),
                };
                let wx = finite_f32(dx, 0.0).clamp(-1.0, 1.0);
                let wz = finite_f32(dz, 0.0).clamp(-1.0, 1.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::CharMove {
                        entity: EntityId(eid),
                        wish_xz: [wx, wz],
                        jump: jump_opt.unwrap_or(false),
                        sprint: sprint_opt.unwrap_or(false),
                    });
                }
                Ok(())
            },
        )?,
    )?;
    char_api.set(
        "teleport",
        lua.create_function(|lua, (eid, pos_val): (u64, Value)| {
            let pos = parse_vec3(&pos_val)?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                br.positions.insert(EntityId(eid), pos);
                br.commands.push(ScriptCommand::CharTeleport {
                    entity: EntityId(eid),
                    pos,
                });
            }
            Ok(())
        })?,
    )?;
    char_api.set(
        "state",
        lua.create_function(|lua, eid: u64| -> LuaResult<Value> {
            let snap_opt = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().char_snapshots.get(&EntityId(eid)).cloned());
            let Some(snap) = snap_opt else {
                return Ok(Value::Nil);
            };
            let t = lua.create_table()?;
            t.set("grounded", snap.grounded)?;
            t.set("vx", snap.velocity[0])?;
            t.set("vy", snap.velocity[1])?;
            t.set("vz", snap.velocity[2])?;
            t.set("speed", snap.horizontal_speed)?;
            t.set("ground_entity", snap.ground_entity)?;
            t.set("coyote_timer", snap.coyote_timer)?;
            t.set("jump_buffer_timer", snap.jump_buffer_timer)?;
            Ok(Value::Table(t))
        })?,
    )?;
    char_api.set(
        "is_grounded",
        lua.create_function(|lua, eid: u64| -> LuaResult<bool> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().char_snapshots.get(&EntityId(eid)).map(|s| s.grounded))
                .unwrap_or(false))
        })?,
    )?;
    char_api.set(
        "velocity",
        lua.create_function(|lua, eid: u64| -> LuaResult<Value> {
            let vel_opt = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().char_snapshots.get(&EntityId(eid)).map(|s| s.velocity));
            match vel_opt {
                Some(v) => Ok(Value::Table(vec3_to_table(lua, v)?)),
                None => Ok(Value::Nil),
            }
        })?,
    )?;
    ctx.set("char", char_api)?;

    // ── ctx.nav (2.5D Layered Navigation & AI Agent API) ──
    let nav_api = lua.create_table()?;
    nav_api.set(
        "set_point",
        lua.create_function(|lua, (eid, pos_val): (u64, Value)| {
            let pos = parse_vec3(&pos_val)?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::NavSetPoint {
                    entity: EntityId(eid),
                    pos,
                });
            }
            Ok(())
        })?,
    )?;
    nav_api.set(
        "follow",
        lua.create_function(|lua, (eid, target_id, repath_opt): (u64, u64, Option<f32>)| {
            let repath_distance = finite_f32(repath_opt.unwrap_or(0.65), 0.65).clamp(0.1, 20.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::NavFollowEntity {
                    entity: EntityId(eid),
                    target: EntityId(target_id),
                    repath_distance,
                });
            }
            Ok(())
        })?,
    )?;
    nav_api.set(
        "set_patrol",
        lua.create_function(
            |lua, (eid, wp_tbl, loop_opt, wait_opt): (u64, Table, Option<bool>, Option<f32>)| {
                let mut waypoints = Vec::new();
                for item in wp_tbl.sequence_values::<Value>() {
                    let v = item?;
                    if let Ok(p) = parse_vec3(&v) {
                        waypoints.push(p);
                    }
                }
                let wait_seconds = finite_f32(wait_opt.unwrap_or(0.5), 0.5).clamp(0.0, 60.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::NavSetPatrol {
                        entity: EntityId(eid),
                        waypoints,
                        loop_patrol: loop_opt.unwrap_or(true),
                        wait_seconds,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    nav_api.set(
        "stop",
        lua.create_function(|lua, eid: u64| {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::NavStop {
                    entity: EntityId(eid),
                });
            }
            Ok(())
        })?,
    )?;
    nav_api.set(
        "state",
        lua.create_function(|lua, eid: u64| -> LuaResult<Value> {
            let snap_opt = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().nav_agent_snapshots.get(&EntityId(eid)).cloned());
            let Some(snap) = snap_opt else {
                return Ok(Value::Nil);
            };
            let t = lua.create_table()?;
            let status_str = match snap.status {
                NavPathStatus::Idle => "idle",
                NavPathStatus::Moving => "moving",
                NavPathStatus::Arrived => "arrived",
                NavPathStatus::Unreachable => "unreachable",
            };
            t.set("status", status_str)?;
            t.set("remaining_waypoints", snap.remaining_waypoints)?;
            t.set("patrol_index", snap.patrol_index)?;
            t.set("path_len", snap.current_path.len())?;
            Ok(Value::Table(t))
        })?,
    )?;
    nav_api.set(
        "find_path",
        lua.create_function(
            |lua, (from_val, to_val, avoid_hazards_opt): (Value, Value, Option<bool>)| -> LuaResult<Value> {
                let from = Vec3::from(parse_vec3(&from_val)?);
                let to = Vec3::from(parse_vec3(&to_val)?);
                let avoid_hazards = avoid_hazards_opt.unwrap_or(true);
                let grid_opt = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| b.borrow().nav_grids.first().map(|(_, ng)| ng.clone()));
                let Some(ng) = grid_opt else {
                    return Ok(Value::Nil);
                };
                let empty_cw = GameplayCollisionWorld::new();
                let res = ng.find_path(&empty_cw, from, to, avoid_hazards);
                if !res.found {
                    return Ok(Value::Nil);
                }
                let out = lua.create_table()?;
                for (i, wp) in res.waypoints.into_iter().enumerate() {
                    out.set(i + 1, vec3_to_table(lua, wp)?)?;
                }
                Ok(Value::Table(out))
            },
        )?,
    )?;
    ctx.set("nav", nav_api)?;

    // ── ctx.trigger (Spatial Trigger Volume Query API) ──
    let trigger_api = lua.create_table()?;
    trigger_api.set(
        "overlapping",
        lua.create_function(|lua, eid: u64| -> LuaResult<Table> {
            let out = lua.create_table()?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                if let Some(snap) = b.borrow().trigger_snapshots.get(&EntityId(eid)) {
                    for (i, &oid) in snap.overlapping_entities.iter().enumerate() {
                        out.set(i + 1, oid)?;
                    }
                }
            }
            Ok(out)
        })?,
    )?;
    trigger_api.set(
        "state",
        lua.create_function(|lua, eid: u64| -> LuaResult<Value> {
            let snap_opt = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().trigger_snapshots.get(&EntityId(eid)).cloned());
            let Some(snap) = snap_opt else {
                return Ok(Value::Nil);
            };
            let t = lua.create_table()?;
            t.set("trigger_count", snap.trigger_count)?;
            t.set("cooldown_remaining", snap.cooldown_remaining)?;
            t.set("exhausted", snap.exhausted)?;
            t.set("overlapping_count", snap.overlapping_entities.len())?;
            Ok(Value::Table(t))
        })?,
    )?;
    ctx.set("trigger", trigger_api)?;

    // ── ctx.audio (Godot AudioServer + Native Wwise Middleware Scripting API) ──
    let audio_api = lua.create_table()?;
    audio_api.set(
        "post_event",
        lua.create_function(
            |lua, (event, entity_opt, pos_opt): (String, Option<u64>, Option<Value>)| -> LuaResult<u32> {
                if event.trim().is_empty() {
                    return Ok(0);
                }
                let pos = match pos_opt {
                    Some(Value::Nil) | None => None,
                    Some(v) => Some(parse_vec3(&v)?),
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let pid = br.next_audio_playing_id.max(1);
                    br.next_audio_playing_id = pid.saturating_add(1);
                    br.commands.push(ScriptCommand::AudioPostEvent {
                        event,
                        entity: entity_opt.map(EntityId),
                        pos,
                        assigned_playing_id: pid,
                    });
                    return Ok(pid);
                }
                Ok(0)
            },
        )?,
    )?;
    audio_api.set(
        "stop",
        lua.create_function(
            |lua, (playing_id, transition_ms): (u32, Option<i32>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::AudioStopPlaying {
                        playing_id,
                        transition_ms: transition_ms.unwrap_or(50).clamp(0, 10_000),
                    });
                }
                Ok(())
            },
        )?,
    )?;
    audio_api.set(
        "stop_all",
        lua.create_function(|lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::AudioStopAll);
            }
            Ok(())
        })?,
    )?;
    audio_api.set(
        "set_rtpc",
        lua.create_function(
            |lua, (name, value, entity_opt): (String, f32, Option<u64>)| -> LuaResult<bool> {
                if name.trim().is_empty() || !value.is_finite() {
                    return Ok(false);
                }
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::AudioSetRtpc {
                        name,
                        value,
                        entity: entity_opt.map(EntityId),
                    });
                    return Ok(true);
                }
                Ok(false)
            },
        )?,
    )?;
    audio_api.set(
        "set_switch",
        lua.create_function(
            |lua, (group, state, entity): (String, String, u64)| -> LuaResult<bool> {
                if group.trim().is_empty() || state.trim().is_empty() {
                    return Ok(false);
                }
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::AudioSetSwitch {
                        group,
                        state,
                        entity: EntityId(entity),
                    });
                    return Ok(true);
                }
                Ok(false)
            },
        )?,
    )?;
    audio_api.set(
        "set_state",
        lua.create_function(|lua, (group, state): (String, String)| -> LuaResult<bool> {
            if group.trim().is_empty() || state.trim().is_empty() {
                return Ok(false);
            }
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::AudioSetState { group, state });
                return Ok(true);
            }
            Ok(false)
        })?,
    )?;
    audio_api.set(
        "post_trigger",
        lua.create_function(|lua, (trigger, entity_opt): (String, Option<u64>)| -> LuaResult<bool> {
            if trigger.trim().is_empty() {
                return Ok(false);
            }
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::AudioPostTrigger {
                    trigger,
                    entity: entity_opt.map(EntityId),
                });
                return Ok(true);
            }
            Ok(false)
        })?,
    )?;
    audio_api.set(
        "load_bank",
        lua.create_function(|lua, bank: String| -> LuaResult<bool> {
            if bank.trim().is_empty() {
                return Ok(false);
            }
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::AudioLoadBank { bank });
                return Ok(true);
            }
            Ok(false)
        })?,
    )?;
    audio_api.set(
        "set_bus",
        lua.create_function(
            |lua, (bus, opts): (String, Table)| -> LuaResult<bool> {
                if bus.trim().is_empty() {
                    return Ok(false);
                }
                let volume_db: Option<f32> = opts.get("volume_db").ok();
                if volume_db.is_some_and(|v| !v.is_finite()) {
                    return Ok(false);
                }
                let mute: Option<bool> = opts.get("mute").ok();
                let solo: Option<bool> = opts.get("solo").ok();
                let bypass_fx: Option<bool> = opts.get("bypass_fx").ok();
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::AudioSetBus {
                        bus,
                        volume_db,
                        mute,
                        solo,
                        bypass_fx,
                    });
                    return Ok(true);
                }
                Ok(false)
            },
        )?,
    )?;
    audio_api.set(
        "backend_kind",
        lua.create_function(|lua, ()| -> LuaResult<String> {
            let label = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().audio_backend_label.clone())
                .unwrap_or_else(|| "Unknown".to_string());
            Ok(label)
        })?,
    )?;
    audio_api.set(
        "get_bus_peak_db",
        lua.create_function(|lua, bus: String| -> LuaResult<f32> {
            let key = bus.to_ascii_lowercase();
            let peak = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().audio_bus_peaks_db.get(&key).copied())
                .unwrap_or(engine_audio::SILENCE_DB);
            Ok(peak)
        })?,
    )?;
    ctx.set("audio", audio_api)?;

    // ── ctx.input ──
    let input_api = lua.create_table()?;
    input_api.set(
        "is_pressed",
        lua.create_function(|lua, key: String| -> LuaResult<bool> {
            let norm = key.to_ascii_lowercase();
            let res = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().keys_pressed.contains(&norm))
                .unwrap_or(false);
            Ok(res)
        })?,
    )?;
    input_api.set(
        "just_pressed",
        lua.create_function(|lua, key: String| -> LuaResult<bool> {
            let norm = key.to_ascii_lowercase();
            let res = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().keys_just_pressed.contains(&norm))
                .unwrap_or(false);
            Ok(res)
        })?,
    )?;
    ctx.set("input", input_api)?;

    // ── ctx.volume (Phase 6 Smolder Volumetric Gameplay & 007 Stealth LOS Query API) ──
    let volume_api = lua.create_table()?;
    volume_api.set(
        "set_density",
        lua.create_function(|lua, (eid, density): (u64, f32)| {
            let d = finite_f32(density, 1.0).clamp(0.0, 20.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                for (vid, _, vc) in &mut br.volumes {
                    if vid.0 == eid {
                        vc.density_scale = d;
                    }
                }
                br.commands.push(ScriptCommand::SetVolumeDensity {
                    entity: EntityId(eid),
                    density_scale: d,
                });
            }
            Ok(())
        })?,
    )?;
    volume_api.set(
        "set_emissive",
        lua.create_function(|lua, (eid, rgb_val, intensity): (u64, Value, f32)| {
            let c = parse_vec3(&rgb_val)?;
            let color = [c[0].clamp(0.0, 10.0), c[1].clamp(0.0, 10.0), c[2].clamp(0.0, 10.0)];
            let inten = finite_f32(intensity, 1.0).clamp(0.0, 50.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::SetVolumeEmissive {
                    entity: EntityId(eid),
                    color,
                    intensity: inten,
                });
            }
            Ok(())
        })?,
    )?;
    volume_api.set(
        "set_blackbody",
        lua.create_function(|lua, (eid, temp_k, intensity): (u64, f32, f32)| {
            let tk = finite_f32(temp_k, 0.0).clamp(0.0, 12000.0);
            let inten = finite_f32(intensity, 0.0).clamp(0.0, 50.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::SetVolumeBlackbody {
                    entity: EntityId(eid),
                    temp_k: tk,
                    intensity: inten,
                });
            }
            Ok(())
        })?,
    )?;
    volume_api.set(
        "add_fluid_impulse",
        lua.create_function(
            |lua, (pos_val, dir_val, radius, strength): (Value, Value, f32, f32)| {
                let pos = parse_vec3(&pos_val)?;
                let dir = parse_vec3(&dir_val)?;
                let rad = finite_f32(radius, 2.0).clamp(0.1, 40.0);
                let strg = finite_f32(strength, 3.0).clamp(-50.0, 50.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::AddFluidImpulse {
                        pos,
                        dir,
                        radius: rad,
                        strength: strg,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    volume_api.set(
        "query_density",
        lua.create_function(|lua, pos_val: Value| -> LuaResult<f32> {
            let pos = Vec3::from(parse_vec3(&pos_val)?);
            let d = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| sample_volumes_density_cpu(&b.borrow().volumes, pos))
                .unwrap_or(0.0);
            Ok(d)
        })?,
    )?;
    volume_api.set(
        "raycast_transmittance",
        lua.create_function(
            |lua, (from_val, to_val): (Value, Value)| -> LuaResult<(f32, f32, Option<u64>)> {
                let from = Vec3::from(parse_vec3(&from_val)?);
                let to = Vec3::from(parse_vec3(&to_val)?);
                let res = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| raycast_volumes_transmittance_cpu(&b.borrow().volumes, from, to))
                    .unwrap_or((1.0, 0.0, None));
                Ok((res.0, res.1, res.2.map(|e| e.0)))
            },
        )?,
    )?;
    volume_api.set(
        "spawn_smoke",
        lua.create_function(
            |lua,
             (name, pos_val, scale_val, density, ttl): (
                String,
                Value,
                Option<Value>,
                Option<f32>,
                Option<f32>,
            )| {
                let pos = parse_vec3(&pos_val)?;
                let scale = match scale_val {
                    Some(v) => parse_vec3(&v)?,
                    None => [2.6, 2.2, 2.6],
                };
                let mut vc = VolumeComp::smoke_preset();
                if let Some(d) = density {
                    vc.density_scale = finite_f32(d, 3.2).clamp(0.0, 20.0);
                }
                let bp = EntityBlueprint {
                    name,
                    tags: vec!["volume".into(), "smoke".into()],
                    transform: Transform {
                        pos,
                        rot_deg: [0.0; 3],
                        scale,
                    },
                    ..Default::default()
                }
                .with_comp("volume", &vc);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let model = bp.transform.to_mat4();
                    // Immediately reflect in same-tick bridge volume list for instant LOS queries!
                    br.volumes.push((EntityId(0), model, vc));
                    br.commands.push(ScriptCommand::SpawnBlueprint {
                        blueprint: bp,
                        ttl: ttl.map(|t| finite_f32(t, 6.0).clamp(0.1, 120.0)),
                    });
                }
                Ok(())
            },
        )?,
    )?;
    ctx.set("volume", volume_api)?;

    crate::sdk_bridge::attach_sdk_apis(lua, &ctx, EntityId(0), None, None)?;

    Ok(ctx)
}
