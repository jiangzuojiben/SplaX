use engine_audio::{
    AudioBankComp, AudioDriverMode, AudioEngine, AudioListenerComp, AudioRoomComp,
    AudioSourceComp, AudioTransform3D, PlayVoiceRequest, RtpcBindingRule, RtpcTargetKind,
    VoiceSpatialParams, WwiseManifest,
};
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{
    CameraComp, EffectiveActive, EntityId, GlobalTransform, Name, Transform,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::GameplayCollisionWorld;
use engine_gas::GameplayCueEvent;
use engine_scene::collision::build_gameplay_collision_world;
use crate::script_shim::{LuauRuntime, ScriptAudioAction};
use engine_terrain::TerrainComp;
use engine_vfs::{AudioCueRoute, ProjectAudioConfig};
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Copy, Clone, Debug)]
struct CachedObstructionEntry {
    listener_pos: Vec3,
    src_pos: Vec3,
    obstruction: f32,
}

#[derive(Default)]
struct EngineObstructionCache {
    tick: u64,
    entries: HashMap<u64, CachedObstructionEntry>,
}

static OBSTRUCTION_CACHE: OnceLock<Mutex<HashMap<usize, EngineObstructionCache>>> = OnceLock::new();

/// Apply data-driven `ProjectAudioConfig` RTPC bindings to `AudioEngine` (zero hardcoded RTPC names).
pub fn apply_manifest_audio_config(audio: &mut AudioEngine, cfg: &ProjectAudioConfig) {
    let mut rules = Vec::new();
    for b in &cfg.rtpc_bindings {
        let prop = b.property.to_ascii_lowercase();
        let target = match prop.as_str() {
            "bus_volume_db" => RtpcTargetKind::BusVolumeDb {
                bus_name: b.target.clone(),
                in_min: b.in_min,
                in_max: b.in_max,
                out_min_db: b.out_min,
                out_max_db: b.out_max,
            },
            "event_pitch" => {
                let span = (b.in_max - b.in_min).abs().max(1e-5);
                let slope = (b.out_max - b.out_min) / span;
                let base = b.out_min - b.in_min * slope;
                RtpcTargetKind::EventPitch {
                    event_pattern: b.target.clone(),
                    base,
                    slope,
                    min_val: b.out_min.min(b.out_max),
                    max_val: b.out_min.max(b.out_max),
                }
            }
            "event_volume_db" => {
                let center = 0.5 * (b.in_min + b.in_max);
                let span = (b.in_max - b.in_min).abs().max(1e-5);
                let scale_db = (b.out_max - b.out_min) / span;
                RtpcTargetKind::EventVolumeDb {
                    event_pattern: b.target.clone(),
                    center,
                    scale_db,
                    min_db: b.out_min.min(b.out_max),
                    max_db: b.out_min.max(b.out_max),
                }
            }
            _ => continue,
        };
        rules.push(RtpcBindingRule {
            rtpc_name: b.rtpc_name.clone(),
            target,
        });
    }
    audio.set_rtpc_bindings(rules);
}

/// Extract a sanitized 3D audio pose (pos, forward = -Z, up = +Y) from a `GlobalTransform` matrix.
pub(crate) fn mat4_to_audio_transform(m: Mat4, velocity: [f32; 3]) -> AudioTransform3D {
    let pos = m.w_axis.truncate();
    let forward = (-m.z_axis.truncate()).normalize_or_zero();
    let up = m.y_axis.truncate().normalize_or_zero();
    AudioTransform3D {
        pos: pos.to_array(),
        forward: if forward.length_squared() > 1e-6 {
            forward.to_array()
        } else {
            [0.0, 0.0, -1.0]
        },
        up: if up.length_squared() > 1e-6 {
            up.to_array()
        } else {
            [0.0, 1.0, 0.0]
        },
        velocity,
    }
    .sanitized()
}

/// Sync the scene's primary `AudioBankComp` (bus layout, Wwise backend preference, event map, banks, manifest).
pub fn sync_audio_bank_for_play(world: &mut GameWorld, audio: &mut AudioEngine) {
    let mut best_bank: Option<(u64, engine_ecs::hecs::Entity)> = None;
    for (e, (&id, &eff, _)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &AudioBankComp)>()
        .iter()
    {
        if eff.0 && best_bank.map(|(bid, _)| id.0 < bid).unwrap_or(true) {
            best_bank = Some((id.0, e));
        }
    }
    let Some((_, e)) = best_bank else {
        return;
    };
    let bank = match world.ecs.get::<&AudioBankComp>(e) {
        Ok(b) => (*b).clone(),
        Err(_) => return,
    };
    if !bank.enabled {
        return;
    }

    audio.set_bus_layout(bank.bus_layout.clone());
    if !bank.event_map.is_empty() {
        audio.set_event_map(bank.event_map.clone());
    }
    audio.select_backend(
        bank.backend_preference,
        &bank.soundbanks_root,
        bank.profiler_enabled,
        bank.profiler_port,
    );

    if let Some(ref mp) = bank.manifest_path {
        let p = Path::new(mp);
        if p.is_file() {
            if let Ok(parsed) = WwiseManifest::load_from_path(p) {
                audio.manifest = parsed;
            }
        }
    }

    if !bank.init_bank.trim().is_empty() {
        let _ = audio.load_bank(&bank.init_bank);
    }
    for bn in &bank.preload_banks {
        let _ = audio.load_bank(bn);
    }

    if let Ok(mut bmut) = world.ecs.get::<&mut AudioBankComp>(e) {
        bmut.runtime.loaded_banks = audio.loaded_banks.clone();
        bmut.runtime.manifest_event_count = audio.manifest.events.len();
        bmut.runtime.synced_on_play = true;
    }
}

#[inline]
fn segment_intersects_aabb(a: Vec3, delta: Vec3, bmin: Vec3, bmax: Vec3) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = 1.0f32;
    for axis in 0..3 {
        let d = delta[axis];
        if d.abs() < 1e-8 {
            if a[axis] < bmin[axis] || a[axis] > bmax[axis] {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (bmin[axis] - a[axis]) * inv_d;
            let mut t2 = (bmax[axis] - a[axis]) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

/// Compute 3-Source acoustic obstruction `[0.0, 1.0]` along the line segment `emitter -> listener`
/// against `GameplayCollisionWorld` (Terrain + SDF/CSG + DestructibleVoxel, excluding emitter/listener).
/// Uses ray-AABB slab broadphase pre-filtering and early saturation exit (`blocked >= 4` -> `0.96`).
pub(crate) fn compute_3source_obstruction(
    cw: &GameplayCollisionWorld,
    emitter_pos: Vec3,
    listener_pos: Vec3,
    exclude_emitter: u64,
    exclude_listener: u64,
) -> f32 {
    if !emitter_pos.is_finite() || !listener_pos.is_finite() {
        return 0.0;
    }
    // Elevate sample endpoints slightly above floor (ear height ~ 0.85m) so flat floor does not false-trigger
    let a = emitter_pos + Vec3::new(0.0, 0.35, 0.0);
    let b = listener_pos + Vec3::new(0.0, 0.75, 0.0);
    let delta = b - a;
    let dist = delta.length();
    if dist < 0.35 {
        return 0.0;
    }

    let probe_r = 0.14_f32;
    let r_vec = Vec3::splat(probe_r);

    // Ray-AABB slab broadphase pre-filter so non-intersecting colliders are never tested inside the sample loop
    let mut cand_sdfs: Vec<usize> = Vec::new();
    for (idx, grp) in cw.sdf_groups.iter().enumerate() {
        if grp.root_entity_id == exclude_emitter || grp.root_entity_id == exclude_listener {
            continue;
        }
        if segment_intersects_aabb(a, delta, grp.world_aabb_min - r_vec, grp.world_aabb_max + r_vec)
        {
            cand_sdfs.push(idx);
        }
    }

    let mut cand_voxels: Vec<usize> = Vec::new();
    for (idx, vox) in cw.voxels.iter().enumerate() {
        if vox.entity_id == exclude_emitter || vox.entity_id == exclude_listener {
            continue;
        }
        if segment_intersects_aabb(a, delta, vox.world_aabb_min - r_vec, vox.world_aabb_max + r_vec)
        {
            cand_voxels.push(idx);
        }
    }

    let seg_min = a.min(b);
    let seg_max = a.max(b);
    let mut cand_terrains: Vec<usize> = Vec::new();
    for (idx, tcol) in cw.terrains.iter().enumerate() {
        if seg_max.x >= tcol.world_aabb_min.x - 0.05
            && seg_min.x <= tcol.world_aabb_max.x + 0.05
            && seg_max.z >= tcol.world_aabb_min.z - 0.05
            && seg_min.z <= tcol.world_aabb_max.z + 0.05
            && seg_min.y < tcol.world_aabb_max.y - 0.15
        {
            cand_terrains.push(idx);
        }
    }

    if cand_sdfs.is_empty() && cand_voxels.is_empty() && cand_terrains.is_empty() {
        return 0.0;
    }

    let steps = ((dist / 0.22).ceil() as usize).clamp(4, 96);
    let total_interior = steps.saturating_sub(1);
    let mut blocked_samples = 0usize;

    let aabb_contains_sphere = |bmin: Vec3, bmax: Vec3, p: Vec3, r: f32| -> bool {
        p.x >= bmin.x - r
            && p.x <= bmax.x + r
            && p.y >= bmin.y - r
            && p.y <= bmax.y + r
            && p.z >= bmin.z - r
            && p.z <= bmax.z + r
    };

    for i in 1..steps {
        let t = i as f32 / steps as f32;
        let p = a + delta * t;

        let mut hit = false;
        // 1. Static SDF / CSG solids (walls, gates, pillars)
        for &idx in &cand_sdfs {
            let grp = &cw.sdf_groups[idx];
            if !aabb_contains_sphere(grp.world_aabb_min, grp.world_aabb_max, p, probe_r) {
                continue;
            }
            if grp.eval_distance_raw(p) < probe_r * 0.5 {
                hit = true;
                break;
            }
        }
        // 2. Destructible Voxel walls (BrickSoundWall, WoodenBridge, etc.)
        if !hit {
            for &idx in &cand_voxels {
                let vox = &cw.voxels[idx];
                if !aabb_contains_sphere(vox.world_aabb_min, vox.world_aabb_max, p, probe_r) {
                    continue;
                }
                let loc = vox.inv_global.transform_point3(p);
                let vs = vox.volume.voxel_size.max(0.02);
                let dims = vox.volume.dims;
                let ox = -0.5 * (dims[0] as f32) * vs;
                let oz = -0.5 * (dims[2] as f32) * vs;
                let cx = ((loc.x - ox) / vs).floor() as i32;
                let cy = (loc.y / vs).floor() as i32;
                let cz = ((loc.z - oz) / vs).floor() as i32;
                'vox_search: for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let vx = cx + dx;
                            let vy = cy + dy;
                            let vz = cz + dz;
                            if vx >= 0
                                && vy >= 0
                                && vz >= 0
                                && (vx as u32) < dims[0]
                                && (vy as u32) < dims[1]
                                && (vz as u32) < dims[2]
                                && vox.volume.get(vx as u32, vy as u32, vz as u32)
                                    != engine_destruct::VoxelMaterialKind::Empty
                            {
                                hit = true;
                                break 'vox_search;
                            }
                        }
                    }
                }
                if hit {
                    break;
                }
            }
        }
        // 3. Terrain hillcrests blocking line-of-sight
        if !hit {
            for &idx in &cand_terrains {
                let tcol = &cw.terrains[idx];
                if let Some((ty, _)) = tcol.sample_height_normal(p.x, p.z, 0.05) {
                    if p.y < ty - 0.15 {
                        hit = true;
                        break;
                    }
                }
            }
        }

        if hit {
            blocked_samples += 1;
            if blocked_samples >= 4 {
                return 0.96;
            }
        }
    }

    if total_interior == 0 || blocked_samples == 0 {
        0.0
    } else {
        // Even a thin solid door/wall (1–3 sample hits) produces strong noticeable obstruction (~0.68–0.92)
        let frac = blocked_samples as f32 / total_interior as f32;
        (0.55 + frac * 1.45).clamp(0.0, 0.96)
    }
}

struct RoomSnapshot {
    id: EntityId,
    inv_global: Mat4,
    priority: i32,
    room_size: f32,
    damping: f32,
    wet_mix: f32,
    wall_occlusion: f32,
    effective_portal_opening: f32,
    comp: AudioRoomComp,
}

/// Compute safe Doppler velocity from frame displacement, zeroing single-tick teleports (`> 4m`)
/// and clamping magnitude to `<= 40 m/s` so teleports never inject near-Mach pitch glitches.
fn safe_doppler_velocity(prev: Option<[f32; 3]>, cur: Vec3, dt: f32) -> [f32; 3] {
    let Some(p) = prev else {
        return [0.0; 3];
    };
    let pv = Vec3::from(p);
    if !pv.is_finite() || !cur.is_finite() || !dt.is_finite() || dt <= 1e-5 {
        return [0.0; 3];
    }
    let disp = cur - pv;
    // Single-frame jump > 4m is a teleport, not continuous motion
    if disp.length_squared() > 16.0 {
        return [0.0; 3];
    }
    (disp / dt).clamp_length_max(40.0).to_array()
}

fn find_containing_room(rooms: &[RoomSnapshot], world_pos: Vec3) -> Option<usize> {
    let mut best: Option<(usize, i32)> = None;
    for (idx, r) in rooms.iter().enumerate() {
        let local = r.inv_global.transform_point3(world_pos);
        if r.comp.contains_local(local) {
            if best.map(|(_, p)| r.priority > p).unwrap_or(true) {
                best = Some((idx, r.priority));
            }
        }
    }
    best.map(|(i, _)| i)
}

/// Mirror read-only audio backend & bus VU telemetry into `LuauRuntime` before executing Luau scripts.
/// Uses lightweight atomic bus peak reads (`bus_peaks_lowercase`) instead of full `inspect_snapshot()`.
pub(crate) fn sync_luau_audio_telemetry(audio: &AudioEngine, scripts: &mut LuauRuntime) {
    let peaks = audio
        .core
        .lock()
        .map(|g| g.bus_peaks_lowercase())
        .unwrap_or_default();
    scripts.set_audio_telemetry(audio.active_backend.label(), peaks);
}

struct SourceRuntimeWriteback {
    entity: engine_ecs::hecs::Entity,
    src_pos: [f32; 3],
    vel: [f32; 3],
    ray_obs: f32,
    cross_room_occ: f32,
    room_entity: Option<u64>,
    started_now: bool,
    new_playing_id: Option<engine_audio::PlayingId>,
}

/// Advance Play-mode Audio System: Listener sync, AudioRoom/Portal sync, 3-source Obstruction raycasts,
/// `AudioSourceComp` auto-start/spatial updates (batched into ONE `core.sync_tick_batch` lock), and
/// `AudioEngine::tick_frame(dt)`.
pub fn step_play_audio_tick(
    world: &mut GameWorld,
    audio: &mut AudioEngine,
    eff_cam: &OrbitCamera,
    dt: f32,
) {
    let dt = if dt.is_finite() && dt > 0.0 {
        dt.clamp(1e-4, 0.1)
    } else {
        1.0 / 60.0
    };

    // 0. Ensure AudioBankComp synced at Play entry (sparse hecs query)
    let needs_bank_sync = world
        .ecs
        .query::<(&EffectiveActive, &AudioBankComp)>()
        .iter()
        .any(|(_, (&eff, b))| eff.0 && b.enabled && !b.runtime.synced_on_play);
    if needs_bank_sync {
        sync_audio_bank_for_play(world, audio);
    }

    // 1. Resolve Primary Listener (AudioListenerComp -> primary CameraComp -> editor OrbitCamera)
    let mut listener_id: u64 = 1;
    let mut listener_tr = {
        let eye = eff_cam.eye_position();
        let (fwd, _, up) = eff_cam.basis();
        AudioTransform3D {
            pos: eye.to_array(),
            forward: if fwd.is_finite() && fwd.length_squared() > 1e-6 {
                fwd.to_array()
            } else {
                [0.0, 0.0, -1.0]
            },
            up: if up.is_finite() && up.length_squared() > 1e-6 {
                up.to_array()
            } else {
                [0.0, 1.0, 0.0]
            },
            velocity: [0.0; 3],
        }
        .sanitized()
    };

    let mut primary_listener: Option<(EntityId, engine_ecs::hecs::Entity)> = None;
    let mut fallback_listener: Option<(EntityId, engine_ecs::hecs::Entity)> = None;
    for (e, (&id, &eff, l)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &AudioListenerComp)>()
        .iter()
    {
        if !eff.0 || !l.enabled {
            continue;
        }
        if l.is_primary {
            if primary_listener.map(|(bid, _)| id.0 < bid.0).unwrap_or(true) {
                primary_listener = Some((id, e));
            }
        } else if fallback_listener.map(|(bid, _)| id.0 < bid.0).unwrap_or(true) {
            fallback_listener = Some((id, e));
        }
    }
    let explicit_listener = primary_listener.or(fallback_listener);

    if let Some((lid, e)) = explicit_listener {
        listener_id = lid.0;
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let cur_pos = global.w_axis.truncate();
        let mut vel = [0.0; 3];
        if let Ok(mut lcomp) = world.ecs.get::<&mut AudioListenerComp>(e) {
            if lcomp.doppler_tracking {
                vel = safe_doppler_velocity(lcomp.runtime.last_world_pos, cur_pos, dt);
            }
            lcomp.runtime.last_world_pos = Some(cur_pos.to_array());
            lcomp.runtime.velocity = vel;
            lcomp.runtime.registered_in_wwise = true;
        }
        listener_tr = mat4_to_audio_transform(global, vel);
    } else {
        // When an active Cinemachine VirtualCameraComp is driving the Play camera, preserve
        // `eff_cam`'s virtual pose instead of letting a legacy primary `CameraComp` override it.
        let has_active_vcam = world
            .ecs
            .query::<(&EffectiveActive, &engine_cinematics::VirtualCameraComp)>()
            .iter()
            .any(|(_, (&eff, _))| eff.0);
        if !has_active_vcam {
            let mut primary_cam: Option<(EntityId, Mat4)> = None;
            for (_, (&id, &eff, &gt, cc)) in world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &CameraComp)>()
                .iter()
            {
                if eff.0
                    && cc.is_primary
                    && primary_cam.map(|(bid, _)| id.0 < bid.0).unwrap_or(true)
                {
                    primary_cam = Some((id, gt.0));
                }
            }
            if let Some((cam_id, global)) = primary_cam {
                listener_id = cam_id.0;
                listener_tr = mat4_to_audio_transform(global, [0.0; 3]);
            }
        }
    }

    // Update listener ID & Wwise listener pose now; native `core.listener` updates in the single batched lock below!
    audio.primary_listener_id = listener_id;
    let clean_listener_tr = listener_tr.sanitized();
    if let Some(w) = audio.wwise.as_mut() {
        if audio.registered_objects.insert(listener_id) {
            let _ = w.register_game_obj(listener_id, "PrimaryListener");
        }
        let _ = w.set_default_listeners(&[listener_id]);
        w.set_position(listener_id, clean_listener_tr);
    } else {
        audio.registered_objects.insert(listener_id);
    }
    let listener_pos = Vec3::from(clean_listener_tr.pos);

    // 2 & 3. Collect & sync AudioRoomComp (Reverb zones + Spatial Portals) via sparse hecs query.
    // ONLY scan Name entities when an active room actually specifies `portal_linked_door_name`!
    let mut raw_rooms: Vec<(EntityId, engine_ecs::hecs::Entity, Mat4, AudioRoomComp)> = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &AudioRoomComp)>()
        .iter()
        .filter_map(|(e, (&id, &eff, &gt, r))| {
            (eff.0 && r.enabled).then(|| {
                let mut cloned = r.clone();
                cloned.sanitize();
                (id, e, gt.0, cloned)
            })
        })
        .collect();
    raw_rooms.sort_unstable_by_key(|(id, _, _, _)| id.0);

    let mut needed_doors: Vec<(String, Option<(u64, bool)>)> = Vec::new();
    for (_, _, _, rcomp) in &raw_rooms {
        if rcomp.portal_enabled {
            if let Some(door_name) = rcomp
                .portal_linked_door_name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if !needed_doors
                    .iter()
                    .any(|(d, _)| d.eq_ignore_ascii_case(door_name))
                {
                    needed_doors.push((door_name.to_string(), None));
                }
            }
        }
    }
    if !needed_doors.is_empty() {
        for (_, (&id, &eff, nm)) in world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &Name)>()
            .iter()
        {
            for (door_name, state) in &mut needed_doors {
                if nm.0.eq_ignore_ascii_case(door_name)
                    && state.map(|(prev_id, _)| id.0 >= prev_id).unwrap_or(true)
                {
                    *state = Some((id.0, eff.0));
                }
            }
        }
    }

    let mut rooms: Vec<RoomSnapshot> = Vec::with_capacity(raw_rooms.len());
    let mut room_entities: Vec<engine_ecs::hecs::Entity> = Vec::with_capacity(raw_rooms.len());
    for (rid, re, global, rcomp) in raw_rooms {
        let inv_global = if global.determinant().abs() > 1e-6 {
            global.inverse()
        } else {
            Mat4::IDENTITY
        };

        let effective_portal_opening = if rcomp.portal_enabled {
            if let Some(door_name) = rcomp
                .portal_linked_door_name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let door_closed = needed_doors
                    .iter()
                    .find(|(d, _)| d.eq_ignore_ascii_case(door_name))
                    .and_then(|(_, st)| st.map(|(_, active)| active))
                    .unwrap_or(false);
                if door_closed { 0.0 } else { 1.0 }
            } else {
                rcomp.portal_opening
            }
        } else {
            0.0
        };

        let room_tr = mat4_to_audio_transform(global, [0.0; 3]);
        audio.sync_room(
            rid.0,
            &rcomp.wwise_aux_bus,
            rcomp.wet_mix,
            rcomp.wall_occlusion,
            room_tr,
        );
        if rcomp.portal_enabled {
            let portal_world = global.transform_point3(Vec3::from(rcomp.portal_local_offset));
            audio.sync_portal(
                rid.0 | (1u64 << 48),
                rid.0,
                0,
                portal_world.to_array(),
                room_tr,
                rcomp.portal_half_extents,
                effective_portal_opening > 0.25,
            );
        }

        rooms.push(RoomSnapshot {
            id: rid,
            inv_global,
            priority: rcomp.priority,
            room_size: rcomp.room_size,
            damping: rcomp.damping,
            wet_mix: rcomp.wet_mix,
            wall_occlusion: rcomp.wall_occlusion,
            effective_portal_opening,
            comp: rcomp,
        });
        room_entities.push(re);
    }

    let listener_room_idx = find_containing_room(&rooms, listener_pos);
    let room_reverb = if let Some(lri) = listener_room_idx {
        audio.set_game_obj_in_room(listener_id, rooms[lri].id.0);
        Some((rooms[lri].room_size, rooms[lri].damping))
    } else {
        if !rooms.is_empty() {
            audio.set_game_obj_in_room(listener_id, 0);
        }
        rooms.first().map(|r| (r.room_size, r.damping))
    };
    if let Some((_, le)) = explicit_listener {
        if let Ok(mut lc) = world.ecs.get::<&mut AudioListenerComp>(le) {
            lc.runtime.active_room_entity = listener_room_idx.map(|i| rooms[i].id.0);
        }
    }

    // 4. Collect all AudioSourceComp entities (including inactive ones so deactivated voices stop cleanly)
    let mut source_entries: Vec<(
        EntityId,
        engine_ecs::hecs::Entity,
        bool,
        String,
        Mat4,
        AudioSourceComp,
    )> = world
        .ecs
        .query::<(
            &EntityId,
            &EffectiveActive,
            Option<&Name>,
            &GlobalTransform,
            &AudioSourceComp,
        )>()
        .iter()
        .map(|(e, (&id, &eff, nm, &gt, s))| {
            let name = nm
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("AudioSource#{}", id.0));
            (id, e, eff.0, name, gt.0, s.clone())
        })
        .collect();
    source_entries.sort_unstable_by_key(|(id, _, _, _, _, _)| id.0);

    let mut room_occupants = vec![0usize; rooms.len()];
    if let Some(lri) = listener_room_idx {
        room_occupants[lri] += 1;
    }

    // Lazily build 3-Source Collision World ONLY if at least one source needs an obstruction recompute this tick!
    let is_capture_offline =
        audio.driver_mode == AudioDriverMode::CaptureOffline || audio.is_offline_capturing();
    let engine_cache_key = Arc::as_ptr(&audio.core) as usize;
    let mut stagger_tick = 0u64;
    if !is_capture_offline && !source_entries.is_empty() {
        let cache = OBSTRUCTION_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut guard) = cache.lock() {
            let entry = guard.entry(engine_cache_key).or_default();
            entry.tick = entry.tick.wrapping_add(1);
            stagger_tick = entry.tick;
        }
    }
    let mut cw_opt: Option<GameplayCollisionWorld> = None;

    let mut batch_updates: Vec<(u64, AudioTransform3D, f32, f32, f32)> =
        Vec::with_capacity(source_entries.len());
    let mut writebacks: Vec<SourceRuntimeWriteback> = Vec::with_capacity(source_entries.len());
    let mut cached_obs_updates: Vec<(u64, CachedObstructionEntry)> = Vec::new();

    // 5. Sync every AudioSourceComp (auto-start, 3D pose, velocity, obstruction, room reverb send)
    for (sid, e, active, name, global, mut src) in source_entries {
        let src_pos = global.w_axis.truncate();
        let was_started = src.runtime.started_on_play;
        let prev_pos = src.runtime.last_world_pos;
        src.sanitize();

        if !active || !src.enabled {
            if src.runtime.is_playing {
                let mut stopped_via_wwise = false;
                if let Some(stop_ev) = src
                    .wwise_stop_event
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if audio.post_event(stop_ev, Some(sid.0), None).is_ok()
                        && audio.wwise.is_some()
                    {
                        stopped_via_wwise = true;
                    }
                }
                if !stopped_via_wwise {
                    if let Some(pid) = src.runtime.playing_id {
                        audio.stop_playing_id(pid, 40);
                    }
                }
                if let Ok(mut sm) = world.ecs.get::<&mut AudioSourceComp>(e) {
                    sm.runtime.is_playing = false;
                    sm.runtime.playing_id = None;
                }
            }
            continue;
        }

        let vel = safe_doppler_velocity(prev_pos, src_pos, dt);
        let src_tr = mat4_to_audio_transform(global, vel);
        audio.register_game_obj(sid.0, &name);

        let src_room_idx = if src.enable_spatial_audio {
            find_containing_room(&rooms, src_pos)
        } else {
            None
        };
        if src.enable_spatial_audio {
            if let Some(sri) = src_room_idx {
                room_occupants[sri] += 1;
                audio.set_game_obj_in_room(sid.0, rooms[sri].id.0);
            } else if !rooms.is_empty() {
                audio.set_game_obj_in_room(sid.0, 0);
            }
        }

        // Compute combined 3-source raycast obstruction + cross-room closed-portal occlusion.
        // CaptureOffline always computes 100% exact every tick; interactive modes cache & stagger
        // (recomputing immediately if listener/source moved > 0.15m or every 4th frame by sid.0 % 4).
        let dist_to_listener = src_pos.distance(listener_pos);
        let ray_obs = if src.is_3d && src.enable_obstruction && dist_to_listener <= src.max_distance
        {
            if is_capture_offline {
                let cw = cw_opt.get_or_insert_with(|| build_gameplay_collision_world(world));
                compute_3source_obstruction(cw, src_pos, listener_pos, sid.0, listener_id)
            } else {
                let cached = OBSTRUCTION_CACHE
                    .get()
                    .and_then(|m| m.lock().ok())
                    .and_then(|g| g.get(&engine_cache_key).and_then(|ec| ec.entries.get(&sid.0).copied()));
                let needs_recompute = !was_started
                    || (stagger_tick.wrapping_add(sid.0) & 3) == 0
                    || match cached {
                        None => true,
                        Some(c) => {
                            listener_pos.distance_squared(c.listener_pos) > 0.15 * 0.15
                                || src_pos.distance_squared(c.src_pos) > 0.15 * 0.15
                        }
                    };
                if needs_recompute {
                    let cw = cw_opt.get_or_insert_with(|| build_gameplay_collision_world(world));
                    let obs =
                        compute_3source_obstruction(cw, src_pos, listener_pos, sid.0, listener_id);
                    cached_obs_updates.push((
                        sid.0,
                        CachedObstructionEntry {
                            listener_pos,
                            src_pos,
                            obstruction: obs,
                        },
                    ));
                    obs
                } else {
                    cached.map(|c| c.obstruction).unwrap_or(0.0)
                }
            }
        } else {
            0.0
        };
        let (cross_room_occ, reverb_wet) = if !src.enable_spatial_audio {
            (0.0, 0.0)
        } else {
            match (src_room_idx, listener_room_idx) {
                (Some(sri), Some(lri)) if sri == lri => (0.0, rooms[sri].wet_mix),
                (Some(sri), Some(lri)) => {
                    let open_s = rooms[sri].effective_portal_opening;
                    let open_l = rooms[lri].effective_portal_opening;
                    let occ_s = rooms[sri].wall_occlusion * (1.0 - open_s);
                    let occ_l = rooms[lri].wall_occlusion * (1.0 - open_l);
                    let open_comb = open_s.min(open_l);
                    let wet = rooms[sri]
                        .wet_mix
                        .max(rooms[lri].wet_mix)
                        * (0.25 + 0.75 * open_comb);
                    (occ_s.max(occ_l), wet)
                }
                (Some(sri), None) => {
                    let open = rooms[sri].effective_portal_opening;
                    let occ = rooms[sri].wall_occlusion * (1.0 - open);
                    let wet = rooms[sri].wet_mix * (0.25 + 0.75 * open);
                    (occ, wet)
                }
                (None, Some(lri)) => {
                    let open = rooms[lri].effective_portal_opening;
                    let occ = rooms[lri].wall_occlusion * (1.0 - open);
                    let wet = rooms[lri].wet_mix * (0.25 + 0.75 * open);
                    (occ, wet)
                }
                (None, None) => (0.0, 0.0),
            }
        };

        let spatial = VoiceSpatialParams {
            is_3d: src.is_3d,
            transform: src_tr,
            attenuation: src.attenuation,
            min_distance: src.min_distance,
            max_distance: src.max_distance,
            rolloff: src.rolloff,
            cone_inner_deg: src.cone_inner_deg,
            cone_outer_deg: src.cone_outer_deg,
            cone_outer_gain_db: src.cone_outer_gain_db,
            doppler_factor: src.doppler_factor,
            obstruction: ray_obs,
            occlusion: cross_room_occ,
            room_reverb_wet: reverb_wet,
        };

        // Sync initial switches & RTPCs once on start
        let mut new_playing_id = src.runtime.playing_id;
        let mut started_now = was_started;
        if src.play_on_start && !was_started {
            for (g, s) in &src.wwise_switches {
                let _ = audio.set_switch(g, s, sid.0);
            }
            for (k, &v) in &src.wwise_rtpcs {
                let _ = audio.set_rtpc(k, v, Some(sid.0));
            }
            let play_res = if let Some(ref ev) = src.wwise_event {
                if !ev.trim().is_empty() {
                    audio.post_event(ev, Some(sid.0), Some(spatial.clone()))
                } else {
                    audio.play_native(PlayVoiceRequest {
                        entity_id: Some(sid.0),
                        label: name.clone(),
                        source: src.stream.clone(),
                        bus: src.bus.clone(),
                        volume_db: src.volume_db,
                        pitch_scale: src.pitch_scale,
                        looping: src.looping,
                        spatial: spatial.clone(),
                    })
                }
            } else {
                audio.play_native(PlayVoiceRequest {
                    entity_id: Some(sid.0),
                    label: name.clone(),
                    source: src.stream.clone(),
                    bus: src.bus.clone(),
                    volume_db: src.volume_db,
                    pitch_scale: src.pitch_scale,
                    looping: src.looping,
                    spatial: spatial.clone(),
                })
            };
            if let Ok(pid) = play_res {
                new_playing_id = Some(pid);
            }
            started_now = true;
        }

        if let Some(w) = audio.wwise.as_mut() {
            let clean_src_tr = src_tr.sanitized();
            w.set_position(sid.0, clean_src_tr);
            w.set_obstruction_occlusion(sid.0, audio.primary_listener_id, ray_obs, cross_room_occ);
        }

        batch_updates.push((sid.0, src_tr, ray_obs, cross_room_occ, reverb_wet));
        writebacks.push(SourceRuntimeWriteback {
            entity: e,
            src_pos: src_pos.to_array(),
            vel,
            ray_obs,
            cross_room_occ,
            room_entity: src_room_idx.map(|i| rooms[i].id.0),
            started_now,
            new_playing_id,
        });
    }

    if !cached_obs_updates.is_empty() {
        let cache = OBSTRUCTION_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(mut guard) = cache.lock() {
            let entry = guard.entry(engine_cache_key).or_default();
            if entry.entries.len() > 1024 {
                entry.entries.clear();
            }
            for (sid_u64, obs_entry) in cached_obs_updates {
                entry.entries.insert(sid_u64, obs_entry);
            }
        }
    }

    // Single batched lock for listener, room reverb params, all 3D source transforms, and active-voice checks!
    let mut active_flags = Vec::with_capacity(batch_updates.len());
    if let Ok(mut guard) = audio.core.lock() {
        guard.sync_tick_batch(
            clean_listener_tr,
            room_reverb,
            &batch_updates,
            &mut active_flags,
            None,
        );
    }

    let has_wwise = audio.wwise.is_some();
    for (idx, wb) in writebacks.into_iter().enumerate() {
        let live_playing = active_flags.get(idx).copied().unwrap_or(false)
            || (has_wwise && wb.new_playing_id.is_some());
        if let Ok(mut sm) = world.ecs.get::<&mut AudioSourceComp>(wb.entity) {
            sm.runtime.last_world_pos = Some(wb.src_pos);
            sm.runtime.velocity = wb.vel;
            sm.runtime.current_obstruction = wb.ray_obs;
            sm.runtime.current_occlusion = wb.cross_room_occ;
            sm.runtime.current_room_entity = wb.room_entity;
            sm.runtime.started_on_play = wb.started_now;
            sm.runtime.playing_id = wb.new_playing_id;
            sm.runtime.is_playing = live_playing;
            sm.runtime.registered_in_wwise = true;
        }
    }

    // Write back live Room runtime stats for Studio Inspector & Gizmos
    for (idx, (r, re)) in rooms.iter().zip(room_entities.into_iter()).enumerate() {
        if let Ok(mut rm) = world.ecs.get::<&mut AudioRoomComp>(re) {
            rm.runtime.occupant_count = room_occupants[idx];
            rm.runtime.effective_portal_opening = r.effective_portal_opening;
            rm.runtime.synced_to_wwise = true;
        }
    }

    // 6. Pump audio engine (Wwise RenderAudio + offline CaptureAudioDriver mix stepping)
    audio.tick_frame(dt);
}

/// Execute deferred Luau `ctx.audio.*` commands against `AudioEngine`.
pub(crate) fn apply_script_audio_actions(
    world: &GameWorld,
    audio: &mut AudioEngine,
    actions: &[ScriptAudioAction],
    playing_id_map: &mut std::collections::HashMap<u32, engine_audio::PlayingId>,
) {
    for act in actions {
        match act {
            ScriptAudioAction::PostEvent {
                event,
                entity,
                pos,
                assigned_playing_id,
            } => {
                let resolved_pos = pos.or_else(|| {
                    entity.and_then(|eid| {
                        world.hecs_entity(eid).and_then(|e| {
                            world
                                .ecs
                                .get::<&GlobalTransform>(e)
                                .ok()
                                .map(|g| g.0.w_axis.truncate().to_array())
                                .or_else(|| world.ecs.get::<&Transform>(e).ok().map(|t| t.pos))
                        })
                    })
                });
                let spatial = resolved_pos.map(|p| VoiceSpatialParams {
                    is_3d: true,
                    transform: AudioTransform3D {
                        pos: p,
                        ..Default::default()
                    },
                    ..Default::default()
                });
                if let Ok(real_pid) = audio.post_event(event, entity.map(|e| e.0), spatial) {
                    if *assigned_playing_id > 0 {
                        playing_id_map.insert(*assigned_playing_id, real_pid);
                    }
                }
            }
            ScriptAudioAction::PlayFile {
                path,
                entity,
                pos,
                volume,
                looping,
                assigned_playing_id,
            } => {
                let resolved_pos = pos.or_else(|| {
                    entity.and_then(|eid| {
                        world.hecs_entity(eid).and_then(|e| {
                            world
                                .ecs
                                .get::<&GlobalTransform>(e)
                                .ok()
                                .map(|g| g.0.w_axis.truncate().to_array())
                                .or_else(|| world.ecs.get::<&Transform>(e).ok().map(|t| t.pos))
                        })
                    })
                });
                let spatial = resolved_pos
                    .map(|p| VoiceSpatialParams {
                        is_3d: true,
                        transform: AudioTransform3D {
                            pos: p,
                            ..Default::default()
                        },
                        ..Default::default()
                    })
                    .unwrap_or_default();
                let req = engine_audio::PlayVoiceRequest {
                    entity_id: entity.map(|e| e.0),
                    label: path.clone(),
                    source: engine_audio::AudioStreamSource::File { uri: path.clone() },
                    bus: "SFX".to_string(),
                    volume_db: if *volume <= 1e-4 {
                        engine_audio::SILENCE_DB
                    } else {
                        20.0 * volume.log10()
                    },
                    pitch_scale: 1.0,
                    looping: *looping,
                    spatial,
                };
                if let Ok(real_pid) = audio.play_native(req) {
                    if *assigned_playing_id > 0 {
                        playing_id_map.insert(*assigned_playing_id, real_pid);
                    }
                }
            }
            ScriptAudioAction::StopPlaying {
                playing_id,
                transition_ms,
            } => {
                let real_pid = playing_id_map
                    .remove(playing_id)
                    .unwrap_or(engine_audio::PlayingId(*playing_id));
                audio.stop_playing_id(real_pid, *transition_ms);
            }
            ScriptAudioAction::StopEntity { entity } => {
                let to_stop: Vec<engine_audio::PlayingId> = audio
                    .inspect_snapshot()
                    .voices
                    .into_iter()
                    .filter(|v| v.entity_id == Some(entity.0))
                    .map(|v| engine_audio::PlayingId(v.playing_id))
                    .collect();
                for pid in to_stop {
                    audio.stop_playing_id(pid, 20);
                }
            }
            ScriptAudioAction::StopAll => {
                audio.stop_all();
            }
            ScriptAudioAction::SetRtpc {
                name,
                value,
                entity,
            } => {
                let _ = audio.set_rtpc(name, *value, entity.map(|e| e.0));
            }
            ScriptAudioAction::SetSwitch {
                group,
                state,
                entity,
            } => {
                let _ = audio.set_switch(group, state, entity.0);
            }
            ScriptAudioAction::SetState { group, state } => {
                let _ = audio.set_state(group, state);
            }
            ScriptAudioAction::PostTrigger { trigger, entity } => {
                let _ = audio.post_trigger(trigger, entity.map(|e| e.0));
            }
            ScriptAudioAction::LoadBank { bank } => {
                let _ = audio.load_bank(bank);
            }
            ScriptAudioAction::SetBus {
                bus,
                volume_db,
                mute,
                solo,
                bypass_fx,
            } => {
                let _ = audio.set_bus_params(bus, *volume_db, *mute, *solo, *bypass_fx);
            }
        }
    }
}

/// Route a `GameplayCueEvent` strictly via data-driven `ProjectManifest.audio.cue_routing` rules
/// (zero hardcoded RPG/demo event names in closed-source engine core!).
pub(crate) fn dispatch_gameplay_cue_audio(
    world: &GameWorld,
    audio: &mut AudioEngine,
    cue: &GameplayCueEvent,
    cue_routes: &[AudioCueRoute],
) {
    if cue_routes.is_empty() {
        return;
    }
    let tag_lower = cue.cue_tag.0.to_ascii_lowercase();
    let Some(route) = cue_routes.iter().find(|r| {
        let pat = r.cue_pattern.trim().to_ascii_lowercase();
        if pat.is_empty() {
            false
        } else if pat == "*" {
            true
        } else if let Some(sub) = pat.strip_prefix('*').and_then(|s| s.strip_suffix('*')) {
            tag_lower.contains(sub)
        } else if let Some(prefix) = pat.strip_suffix('*') {
            tag_lower.starts_with(prefix)
        } else {
            tag_lower == pat || tag_lower.contains(&pat)
        }
    }) else {
        return;
    };

    let entity_id = if cue.target_entity != 0 {
        Some(cue.target_entity)
    } else if cue.source_entity != 0 {
        Some(cue.source_entity)
    } else {
        None
    };

    let pos = cue.position.or_else(|| {
        entity_id.and_then(|id| {
            world.hecs_entity(EntityId(id)).and_then(|e| {
                world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .ok()
                    .map(|g| g.0.w_axis.truncate().to_array())
            })
        })
    });
    let spatial = pos.map(|p| VoiceSpatialParams {
        is_3d: true,
        transform: AudioTransform3D {
            pos: p,
            ..Default::default()
        },
        ..Default::default()
    });

    if let Some(ref switch_group) = route.surface_switch_group {
        let surface = probe_world_surface_material(world, pos);
        if let Some(eid) = entity_id {
            let _ = audio.set_switch(switch_group, surface, eid);
        }
    }
    let _ = audio.post_event(&route.event_name, entity_id, spatial);
}

fn probe_world_surface_material(world: &GameWorld, pos: Option<[f32; 3]>) -> &'static str {
    let Some(p) = pos else {
        return "Stone";
    };
    let cw = build_gameplay_collision_world(world);
    let chem = cw.sample_chem_hazard(p[0], p[2]);
    if chem.frost > 0.35 {
        return "Ice";
    }
    if chem.moisture > 0.45 {
        return "Water";
    }
    let foot = Vec3::new(p[0], p[1] - 0.12, p[2]);
    for v in &cw.voxels {
        if foot.x < v.world_aabb_min.x - 0.25
            || foot.x > v.world_aabb_max.x + 0.25
            || foot.y < v.world_aabb_min.y - 0.25
            || foot.y > v.world_aabb_max.y + 0.25
            || foot.z < v.world_aabb_min.z - 0.25
            || foot.z > v.world_aabb_max.z + 0.25
        {
            continue;
        }
        let loc = v.inv_global.transform_point3(foot);
        let vs = v.volume.voxel_size.max(0.02);
        let dims = v.volume.dims;
        let ox = -0.5 * (dims[0] as f32) * vs;
        let oz = -0.5 * (dims[2] as f32) * vs;
        let cx = ((loc.x - ox) / vs).floor() as i32;
        let cy = (loc.y / vs).floor() as i32;
        let cz = ((loc.z - oz) / vs).floor() as i32;
        for dy in [-1, 0, 1] {
            let vy = cy + dy;
            if cx >= 0
                && vy >= 0
                && cz >= 0
                && (cx as u32) < dims[0]
                && (vy as u32) < dims[1]
                && (cz as u32) < dims[2]
            {
                let mat = v.volume.get(cx as u32, vy as u32, cz as u32);
                if mat != engine_destruct::VoxelMaterialKind::Empty {
                    return match mat {
                        engine_destruct::VoxelMaterialKind::Wood => "Wood",
                        engine_destruct::VoxelMaterialKind::Ice => "Ice",
                        _ => "Stone",
                    };
                }
            }
        }
    }
    let mut terrain_q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp)>();
    let mut terrains: Vec<(u64, Mat4, &TerrainComp)> = terrain_q
        .iter()
        .filter_map(|(_, (&id, &eff, &gt, tc))| eff.0.then_some((id.0, gt.0, tc)))
        .collect();
    terrains.sort_unstable_by_key(|&(id, _, _)| id);
    for (_, g, tc) in terrains {
        if tc.sample_world(g, p[0], p[2]).is_underwater {
            return "Water";
        }
    }
    "Stone"
}
