use engine_audio::{
    AudioBankComp, AudioEngine, AudioListenerComp, AudioRoomComp, AudioSourceComp,
    AudioTransform3D, PlayVoiceRequest, RtpcBindingRule, RtpcTargetKind, VoiceSpatialParams,
    WwiseManifest,
};
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{CameraComp, EntityId, GlobalTransform, Name, Transform};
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
    let bank_id = world.entity_ids().iter().copied().find(|&id| {
        world.is_effective_active(id)
            && world
                .hecs_entity(id)
                .map(|e| world.ecs.get::<&AudioBankComp>(e).is_ok())
                .unwrap_or(false)
    });
    let Some(bid) = bank_id else {
        return;
    };
    let Some(e) = world.hecs_entity(bid) else {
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

/// Compute 3-Source acoustic obstruction `[0.0, 1.0]` along the line segment `emitter -> listener`
/// against `GameplayCollisionWorld` (Terrain + SDF/CSG + DestructibleVoxel, excluding emitter/listener).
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

    let steps = ((dist / 0.22).ceil() as usize).clamp(4, 96);
    let mut blocked_samples = 0usize;
    let mut total_interior = 0usize;
    let probe_r = 0.14_f32;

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
        total_interior += 1;

        let mut hit = false;
        // 1. Static SDF / CSG solids (walls, gates, pillars)
        for grp in &cw.sdf_groups {
            if grp.root_entity_id == exclude_emitter || grp.root_entity_id == exclude_listener {
                continue;
            }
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
            for vox in &cw.voxels {
                if vox.entity_id == exclude_emitter || vox.entity_id == exclude_listener {
                    continue;
                }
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
            for tcol in &cw.terrains {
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
pub(crate) fn sync_luau_audio_telemetry(audio: &AudioEngine, scripts: &mut LuauRuntime) {
    let snap = audio.inspect_snapshot();
    let mut peaks = HashMap::with_capacity(snap.buses.len());
    for b in &snap.buses {
        peaks.insert(b.name.to_ascii_lowercase(), b.peak_db_l.max(b.peak_db_r));
    }
    scripts.set_audio_telemetry(snap.active_backend.label(), peaks);
}

/// Advance Play-mode Audio System: Listener sync, AudioRoom/Portal sync, 3-source Obstruction raycasts,
/// `AudioSourceComp` auto-start/spatial updates, and `AudioEngine::tick_frame(dt)`.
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

    // 0. Ensure AudioBankComp synced at Play entry
    let needs_bank_sync = world.entity_ids().iter().any(|&id| {
        world.is_effective_active(id)
            && world
                .hecs_entity(id)
                .and_then(|e| world.ecs.get::<&AudioBankComp>(e).ok().map(|b| b.enabled && !b.runtime.synced_on_play))
                .unwrap_or(false)
    });
    if needs_bank_sync {
        sync_audio_bank_for_play(world, audio);
    }

    // 1. Resolve Primary Listener (AudioListenerComp -> primary CameraComp -> editor OrbitCamera)
    let mut listener_id: u64 = 1;
    let mut listener_tr = {
        let eye = eff_cam.eye_position();
        let fwd = (eff_cam.target - eye).normalize_or_zero();
        AudioTransform3D {
            pos: eye.to_array(),
            forward: if fwd.length_squared() > 1e-6 {
                fwd.to_array()
            } else {
                [0.0, 0.0, -1.0]
            },
            up: [0.0, 1.0, 0.0],
            velocity: [0.0; 3],
        }
        .sanitized()
    };

    let explicit_listener = world
        .entity_ids()
        .iter()
        .copied()
        .find(|&id| {
            world.is_effective_active(id)
                && world
                    .hecs_entity(id)
                    .and_then(|e| {
                        world
                            .ecs
                            .get::<&AudioListenerComp>(e)
                            .ok()
                            .map(|l| l.enabled && l.is_primary)
                    })
                    .unwrap_or(false)
        })
        .or_else(|| {
            world.entity_ids().iter().copied().find(|&id| {
                world.is_effective_active(id)
                    && world
                        .hecs_entity(id)
                        .and_then(|e| {
                            world
                                .ecs
                                .get::<&AudioListenerComp>(e)
                                .ok()
                                .map(|l| l.enabled)
                        })
                        .unwrap_or(false)
            })
        });

    if let Some(lid) = explicit_listener {
        listener_id = lid.0;
        if let Some(e) = world.hecs_entity(lid) {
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
        }
    } else if let Some(cam_id) = world.entity_ids().iter().copied().find(|&id| {
        world.is_effective_active(id)
            && world
                .hecs_entity(id)
                .and_then(|e| world.ecs.get::<&CameraComp>(e).ok().map(|c| c.is_primary))
                .unwrap_or(false)
    }) {
        listener_id = cam_id.0;
        if let Some(e) = world.hecs_entity(cam_id) {
            let global = world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            listener_tr = mat4_to_audio_transform(global, [0.0; 3]);
        }
    }
    audio.set_listener(listener_id, listener_tr);
    let listener_pos = Vec3::from(listener_tr.pos);

    // 2. Collect entity active-by-name table for dynamic Portal door linking (e.g. CrystalGate!)
    let mut active_by_name: HashMap<String, bool> = HashMap::new();
    for &id in world.entity_ids() {
        if let Some(e) = world.hecs_entity(id) {
            if let Ok(n) = world.ecs.get::<&Name>(e) {
                active_by_name.insert(n.0.to_ascii_lowercase(), world.is_effective_active(id));
            }
        }
    }

    // 3. Collect & sync AudioRoomComp (Reverb zones + Spatial Portals)
    let mut rooms: Vec<RoomSnapshot> = Vec::new();
    let room_ids: Vec<EntityId> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|&id| {
            world.is_effective_active(id)
                && world
                    .hecs_entity(id)
                    .map(|e| world.ecs.get::<&AudioRoomComp>(e).is_ok())
                    .unwrap_or(false)
        })
        .collect();

    for rid in room_ids {
        let Some(e) = world.hecs_entity(rid) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let inv_global = if global.determinant().abs() > 1e-6 {
            global.inverse()
        } else {
            Mat4::IDENTITY
        };
        let mut rcomp = match world.ecs.get::<&AudioRoomComp>(e) {
            Ok(r) => (*r).clone(),
            Err(_) => continue,
        };
        if !rcomp.enabled {
            continue;
        }
        rcomp.sanitize();

        let effective_portal_opening = if rcomp.portal_enabled {
            if let Some(door_name) = rcomp
                .portal_linked_door_name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let door_closed = active_by_name
                    .get(&door_name.to_ascii_lowercase())
                    .copied()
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
    }

    let listener_room_idx = find_containing_room(&rooms, listener_pos);
    if let Some(lri) = listener_room_idx {
        audio.set_room_reverb_params(rooms[lri].room_size, rooms[lri].damping);
        audio.set_game_obj_in_room(listener_id, rooms[lri].id.0);
    } else {
        if !rooms.is_empty() {
            audio.set_game_obj_in_room(listener_id, 0);
        }
        if let Some(first_room) = rooms.first() {
            audio.set_room_reverb_params(first_room.room_size, first_room.damping);
        }
    }
    if let Some(lid) = explicit_listener {
        if let Some(e) = world.hecs_entity(lid) {
            if let Ok(mut lc) = world.ecs.get::<&mut AudioListenerComp>(e) {
                lc.runtime.active_room_entity = listener_room_idx.map(|i| rooms[i].id.0);
            }
        }
    }

    // 4. Build 3-Source Collision World ONCE if any active 3D AudioSourceComp enables obstruction
    let source_ids: Vec<EntityId> = world
        .entity_ids()
        .iter()
        .copied()
        .filter(|&id| {
            world
                .hecs_entity(id)
                .map(|e| world.ecs.get::<&AudioSourceComp>(e).is_ok())
                .unwrap_or(false)
        })
        .collect();

    let needs_collision_world = source_ids.iter().any(|&sid| {
        world.is_effective_active(sid)
            && world
                .hecs_entity(sid)
                .and_then(|e| {
                    world
                        .ecs
                        .get::<&AudioSourceComp>(e)
                        .ok()
                        .map(|s| s.enabled && s.is_3d && s.enable_obstruction)
                })
                .unwrap_or(false)
    });
    let cw_opt = needs_collision_world.then(|| build_gameplay_collision_world(world));

    let mut room_occupants = vec![0usize; rooms.len()];
    if let Some(lri) = listener_room_idx {
        room_occupants[lri] += 1;
    }

    // 5. Sync every AudioSourceComp (auto-start, 3D pose, velocity, obstruction, room reverb send)
    for sid in source_ids {
        let Some(e) = world.hecs_entity(sid) else {
            continue;
        };
        let active = world.is_effective_active(sid);
        let name = world
            .ecs
            .get::<&Name>(e)
            .map(|n| n.0.clone())
            .unwrap_or_else(|_| format!("AudioSource#{}", sid.0));
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let src_pos = global.w_axis.truncate();

        let (mut src, was_started, prev_pos) = match world.ecs.get::<&AudioSourceComp>(e) {
            Ok(s) => (
                (*s).clone(),
                s.runtime.started_on_play,
                s.runtime.last_world_pos,
            ),
            Err(_) => continue,
        };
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

        // Compute combined 3-source raycast obstruction + cross-room closed-portal occlusion
        let dist_to_listener = src_pos.distance(listener_pos);
        let ray_obs = if src.is_3d && src.enable_obstruction && dist_to_listener <= src.max_distance
        {
            cw_opt
                .as_ref()
                .map(|cw| compute_3source_obstruction(cw, src_pos, listener_pos, sid.0, listener_id))
                .unwrap_or(0.0)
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

        audio.update_entity_spatial(sid.0, src_tr, ray_obs, cross_room_occ, reverb_wet);
        let live_playing = audio
            .core
            .lock()
            .map(|g| g.has_active_voice_for_entity(sid.0))
            .unwrap_or(false)
            || (audio.wwise.is_some() && new_playing_id.is_some());

        if let Ok(mut sm) = world.ecs.get::<&mut AudioSourceComp>(e) {
            sm.runtime.last_world_pos = Some(src_pos.to_array());
            sm.runtime.velocity = vel;
            sm.runtime.current_obstruction = ray_obs;
            sm.runtime.current_occlusion = cross_room_occ;
            sm.runtime.current_room_entity = src_room_idx.map(|i| rooms[i].id.0);
            sm.runtime.started_on_play = started_now;
            sm.runtime.playing_id = new_playing_id;
            sm.runtime.is_playing = live_playing;
            sm.runtime.registered_in_wwise = true;
        }
    }

    // Write back live Room runtime stats for Studio Inspector & Gizmos
    for (idx, r) in rooms.iter().enumerate() {
        if let Some(e) = world.hecs_entity(r.id) {
            if let Ok(mut rm) = world.ecs.get::<&mut AudioRoomComp>(e) {
                rm.runtime.occupant_count = room_occupants[idx];
                rm.runtime.effective_portal_opening = r.effective_portal_opening;
                rm.runtime.synced_to_wwise = true;
            }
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
    for &tid in world.entity_ids() {
        if !world.is_effective_active(tid) {
            continue;
        }
        if let Some(te) = world.hecs_entity(tid) {
            if let Ok(tc) = world.ecs.get::<&TerrainComp>(te) {
                let g = world
                    .ecs
                    .get::<&GlobalTransform>(te)
                    .map(|gt| gt.0)
                    .unwrap_or(Mat4::IDENTITY);
                if tc.sample_world(g, p[0], p[2]).is_underwater {
                    return "Water";
                }
            }
        }
    }
    "Stone"
}
