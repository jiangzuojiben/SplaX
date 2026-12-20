use engine_anim::AnimPlayerComp;
use engine_core::camera::OrbitCamera;
use engine_core::input::InputState;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    CsgGroupComp, EffectiveActive, EntityId, GlobalTransform, MpmBodyComp, Tags, Transform,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::nav::{NavPeerSpatialGrid, step_nav_agent_with_peer_grid};
use engine_gameplay::{
    CharacterControlMode, CharacterControllerComp, CharacterStepInput, NavAgentComp, NavGoal,
    NavGridComp, NavPeer, TriggerCandidate, TriggerVolumeComp, step_character_controller,
    step_trigger_volume,
};
use engine_gas::{AbilitySystemComp, GameplayTag};
use engine_scene::collision::build_gameplay_collision_world;
use crate::script_shim::{LuauRuntime, ScriptStepOutput};
use engine_splat::ProceduralSdfComp;
use engine_terrain::{TerrainComp, TrailChannel};
use engine_vfs::{GameplayConventions, InputActionMap};
use glam::{Mat4, Vec3};
use std::collections::HashMap;

/// Active timed movement hold queued via `EngineCommand::CharMove { duration: Some(t) }`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CharMoveHold {
    pub wish_xz: [f32; 2],
    pub jump: bool,
    pub sprint: bool,
    pub remaining: f32,
}

#[inline]
fn contains_ascii_ignore_case(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    h.windows(n.len())
        .any(|w| w.iter().zip(n.iter()).all(|(&a, &b)| a.to_ascii_lowercase() == b))
}

/// Auto-bake all active `NavGridComp`s with `auto_bake_on_play == true` when entering Play mode.
pub(crate) fn bake_auto_nav_grids(pw: &mut GameWorld) {
    let mut nav_entities: Vec<(u64, engine_ecs::hecs::Entity)> = pw
        .ecs
        .query::<(&EntityId, &EffectiveActive, &NavGridComp)>()
        .iter()
        .filter_map(|(e, (&id, &eff, ng))| {
            (eff.0 && ng.enabled && ng.auto_bake_on_play).then_some((id.0, e))
        })
        .collect();
    if nav_entities.is_empty() {
        return;
    }
    nav_entities.sort_unstable_by_key(|&(id, _)| id);
    let cw = build_gameplay_collision_world(pw);
    for (_, e) in nav_entities {
        if let Ok(mut ng) = pw.ecs.get::<&mut NavGridComp>(e) {
            ng.bake_full(&cw);
        }
    }
}

/// Incrementally rebuild affected cells on all active `NavGridComp`s in `pw` after a terrain crater
/// or destructible voxel blast (sub-millisecond local rebuild; bumps `generation` so active agents repath!).
pub(crate) fn rebuild_play_nav_region(pw: &mut GameWorld, min_xz: [f32; 2], max_xz: [f32; 2]) {
    let mut nav_entities: Vec<(u64, engine_ecs::hecs::Entity)> = pw
        .ecs
        .query::<(&EntityId, &EffectiveActive, &NavGridComp)>()
        .iter()
        .filter_map(|(e, (&id, &eff, ng))| (eff.0 && ng.enabled).then_some((id.0, e)))
        .collect();
    if nav_entities.is_empty() {
        return;
    }
    nav_entities.sort_unstable_by_key(|&(id, _)| id);
    let cw = build_gameplay_collision_world(pw);
    for (_, e) in nav_entities {
        if let Ok(mut ng) = pw.ecs.get::<&mut NavGridComp>(e) {
            ng.rebuild_region(&cw, min_xz, max_xz);
        }
    }
}

/// Refresh chemistry hazard weights across all active baked `NavGridComp`s in `pw` (`< 0.1 ms`).
pub(crate) fn refresh_play_nav_chemistry_costs(pw: &mut GameWorld) {
    let mut nav_entities: Vec<(u64, engine_ecs::hecs::Entity)> = pw
        .ecs
        .query::<(&EntityId, &EffectiveActive, &NavGridComp)>()
        .iter()
        .filter_map(|(e, (&id, &eff, ng))| {
            (eff.0 && ng.enabled && ng.runtime.width > 0 && ng.runtime.depth > 0)
                .then_some((id.0, e))
        })
        .collect();
    if nav_entities.is_empty() {
        return;
    }
    let cw = build_gameplay_collision_world(pw);
    if cw.chem_grids.is_empty() {
        return;
    }
    nav_entities.sort_unstable_by_key(|&(id, _)| id);
    for (_, e) in nav_entities {
        if let Ok(mut ng) = pw.ecs.get::<&mut NavGridComp>(e) {
            ng.refresh_chemistry_costs(&cw);
        }
    }
}

/// Incrementally rebuild `NavGridComp` spans whenever Luau scripts toggle, move, or remove
/// static solid obstacles (e.g. `GateSensorTrigger` deactivating `CrystalGate`).
pub(crate) fn rebuild_play_nav_for_dirty_static_entities(
    pw: &mut GameWorld,
    dirty_ids: &[EntityId],
) {
    if dirty_ids.is_empty() {
        return;
    }
    let has_baked_nav = pw
        .ecs
        .query::<(&EffectiveActive, &NavGridComp)>()
        .iter()
        .any(|(_, (&eff, ng))| eff.0 && ng.enabled && ng.runtime.width > 0 && ng.runtime.depth > 0);
    if !has_baked_nav {
        return;
    }
    let mut min_x = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut any_static = false;

    for &id in dirty_ids {
        let Some(e) = pw.hecs_entity(id) else {
            continue;
        };
        let is_dynamic_or_marker = pw.ecs.get::<&CharacterControllerComp>(e).is_ok()
            || pw.ecs.get::<&NavAgentComp>(e).is_ok()
            || pw.ecs.get::<&TriggerVolumeComp>(e).is_ok()
            || pw.ecs.get::<&MpmBodyComp>(e).is_ok()
            || pw
                .ecs
                .get::<&Tags>(e)
                .ok()
                .map(|t| {
                    t.0.iter().any(|tag| {
                        tag.eq_ignore_ascii_case("trigger_marker")
                            || tag.eq_ignore_ascii_case("non_solid")
                            || tag.eq_ignore_ascii_case("cue_vfx")
                            || tag.eq_ignore_ascii_case("player_visual")
                            || tag.eq_ignore_ascii_case("npc_visual")
                    })
                })
                .unwrap_or(false);
        if is_dynamic_or_marker {
            continue;
        }
        let is_static_collider = pw.ecs.get::<&ProceduralSdfComp>(e).is_ok()
            || pw.ecs.get::<&CsgGroupComp>(e).is_ok()
            || pw.ecs.get::<&DestructibleVoxelComp>(e).is_ok()
            || pw.ecs.get::<&TerrainComp>(e).is_ok();
        if !is_static_collider {
            continue;
        }
        let global = pw
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let pos = global.transform_point3(Vec3::ZERO);
        if !pos.is_finite() {
            continue;
        }
        let sx = global.x_axis.truncate().length().max(1.0);
        let sz = global.z_axis.truncate().length().max(1.0);
        let pad = 2.0 * sx.max(sz);
        min_x = min_x.min(pos.x - pad);
        min_z = min_z.min(pos.z - pad);
        max_x = max_x.max(pos.x + pad);
        max_z = max_z.max(pos.z + pad);
        any_static = true;
    }

    if any_static && min_x.is_finite() && max_x.is_finite() {
        rebuild_play_nav_region(pw, [min_x, min_z], [max_x, max_z]);
    }
}

/// Returns true if `pw` contains any Gameplay component that should participate in Play stepping (O(1) archetype check).
pub(crate) fn world_has_gameplay_components(pw: &GameWorld) -> bool {
    pw.ecs
        .query::<&CharacterControllerComp>()
        .iter()
        .next()
        .is_some()
        || pw.ecs.query::<&NavAgentComp>().iter().next().is_some()
        || pw.ecs.query::<&TriggerVolumeComp>().iter().next().is_some()
        || pw.ecs.query::<&NavGridComp>().iter().next().is_some()
        || pw
            .ecs
            .query::<&engine_curve::SplineFollowerComp>()
            .iter()
            .next()
            .is_some()
}

fn mark_entity_and_descendants_dirty(
    pw: &GameWorld,
    root: EntityId,
    dirty_instances: &mut Vec<EntityId>,
) {
    dirty_instances.push(root);
    let mut stack: Vec<EntityId> = pw.children_of(root).to_vec();
    while let Some(cid) = stack.pop() {
        dirty_instances.push(cid);
        stack.extend(pw.children_of(cid));
    }
}

pub(crate) fn camera_horizontal_basis(
    cam: &OrbitCamera,
    move_basis_yaw_override: Option<f32>,
) -> ([f32; 2], [f32; 2]) {
    if let Some(yaw_deg) = move_basis_yaw_override.filter(|v| v.is_finite()) {
        let (sy, cy) = yaw_deg.to_radians().sin_cos();
        let fwd = [-sy, -cy];
        let right = [-fwd[1], fwd[0]];
        return (fwd, right);
    }
    let (fwd3, _, _) = cam.basis();
    let mut fwd = Vec3::new(fwd3.x, 0.0, fwd3.z);
    if fwd.length_squared() < 1e-6 {
        // Fallback smoothly to camera yaw when looking nearly straight down/up (even at distance == 0).
        let sy = cam.yaw.sin();
        let cy = cam.yaw.cos();
        fwd = Vec3::new(-sy, 0.0, -cy).normalize_or_zero();
        if fwd.length_squared() < 1e-6 {
            fwd = Vec3::new(0.0, 0.0, -1.0);
        }
    } else {
        fwd = fwd.normalize();
    }
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);
    ([fwd.x, fwd.z], [right.x, right.z])
}

/// Execute one fixed-timestep Gameplay tick on `play_world`:
/// `NavGrid hazard refresh -> NavAgent RVO steering -> CharacterController (3-source KCC + GAS + Chem + Anim sync)
///  -> Hierarchy transform update -> TriggerVolume Enter/Stay/Exit -> Luau trigger callbacks`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_play_gameplay_tick(
    pw: &mut GameWorld,
    scripts: &mut LuauRuntime,
    input: &InputState,
    enhanced_input: &mut engine_input::EnhancedInputEngine,
    input_actions: &InputActionMap,
    conventions: &GameplayConventions,
    effective_cam: &OrbitCamera,
    move_basis_yaw_override: Option<f32>,
    char_move_holds: &mut HashMap<EntityId, CharMoveHold>,
    dt: f32,
    sim_time: f32,
    out: &mut ScriptStepOutput,
    contact_events_out: &mut Vec<engine_contact::ContactEvent>,
) {
    if !world_has_gameplay_components(pw) {
        return;
    }

    // 1. Build unified 3-source collision world (Terrain + Static SDF/CSG + Destructible Voxels + Chemistry)
    let cw = build_gameplay_collision_world(pw);

    // 2. Ensure auto-bake NavGrids are baked and chemistry hazard costs are up to date (sparse hecs query)
    let mut first_baked_nav_entity: Option<engine_ecs::hecs::Entity> = None;
    let mut nav_entities: Vec<(u64, engine_ecs::hecs::Entity)> = pw
        .ecs
        .query::<(&EntityId, &EffectiveActive, &NavGridComp)>()
        .iter()
        .filter_map(|(e, (&id, &eff, _))| eff.0.then_some((id.0, e)))
        .collect();
    nav_entities.sort_unstable_by_key(|&(id, _)| id);
    let has_chem_grids = !cw.chem_grids.is_empty();
    for (_, e) in nav_entities {
        if let Ok(mut ng) = pw.ecs.get::<&mut NavGridComp>(e) {
            if !ng.enabled {
                continue;
            }
            if (ng.runtime.width == 0 || ng.runtime.depth == 0) && ng.auto_bake_on_play {
                ng.bake_full(&cw);
            } else if has_chem_grids && ng.runtime.width > 0 && ng.runtime.depth > 0 {
                ng.refresh_chemistry_costs(&cw);
            }
            if first_baked_nav_entity.is_none() && ng.runtime.width > 0 && ng.runtime.depth > 0 {
                first_baked_nav_entity = Some(e);
            }
        }
    }

    // 3 & 4. Step all active NavAgentComps against the first baked NavGrid (ZERO NavGridComp clone!)
    let mut nav_wish_xz: HashMap<EntityId, [f32; 2]> = HashMap::new();
    let mut any_transform_changed = false;
    if let Some(nav_e) = first_baked_nav_entity {
        let mut agent_entries: Vec<(EntityId, engine_ecs::hecs::Entity)> = pw
            .ecs
            .query::<(&EntityId, &EffectiveActive, &NavAgentComp)>()
            .iter()
            .filter_map(|(e, (&id, &eff, na))| (eff.0 && na.enabled).then_some((id, e)))
            .collect();
        if !agent_entries.is_empty() {
            agent_entries.sort_unstable_by_key(|(id, _)| id.0);

            // Collect RVO peers ONLY via sparse queries for KCC + NavAgent (ZERO 2,000-entity scan!)
            let mut peers: Vec<NavPeer> = Vec::new();
            for (_, (&id, &eff, &gt, cc)) in pw
                .ecs
                .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &CharacterControllerComp)>()
                .iter()
            {
                if eff.0 && cc.enabled {
                    peers.push(NavPeer {
                        entity_id: id.0,
                        pos: gt.0.transform_point3(Vec3::ZERO).to_array(),
                        vel_xz: [cc.runtime.velocity[0], cc.runtime.velocity[2]],
                        radius: cc.radius,
                    });
                }
            }
            for (_, (&id, &eff, &gt, na, cc_opt)) in pw
                .ecs
                .query::<(
                    &EntityId,
                    &EffectiveActive,
                    &GlobalTransform,
                    &NavAgentComp,
                    Option<&CharacterControllerComp>,
                )>()
                .iter()
            {
                let has_enabled_kcc = cc_opt.is_some_and(|c| c.enabled);
                if eff.0 && na.enabled && !has_enabled_kcc {
                    peers.push(NavPeer {
                        entity_id: id.0,
                        pos: gt.0.transform_point3(Vec3::ZERO).to_array(),
                        vel_xz: na.runtime.desired_velocity_xz,
                        radius: na.avoidance_radius,
                    });
                }
            }
            peers.sort_unstable_by_key(|p| p.entity_id);

            // Borrow `&NavGridComp` directly from hecs while mutating disjoint `NavAgentComp`/`Transform`!
            if let Ok(nav_grid) = pw.ecs.get::<&NavGridComp>(nav_e) {
                let peer_grid = if peers.len() > NavPeerSpatialGrid::BROADPHASE_THRESHOLD {
                    Some(NavPeerSpatialGrid::build(
                        &peers,
                        (nav_grid.agent_radius * 4.0).clamp(1.5, 6.0),
                    ))
                } else {
                    None
                };

                for (aid, e) in agent_entries {
                    let agent_pos = pw
                        .ecs
                        .get::<&GlobalTransform>(e)
                        .map(|g| g.0.transform_point3(Vec3::ZERO).to_array())
                        .or_else(|_| pw.ecs.get::<&Transform>(e).map(|t| t.pos))
                        .unwrap_or([0.0; 3]);
                    let follow_target_pos = pw
                        .ecs
                        .get::<&NavAgentComp>(e)
                        .ok()
                        .and_then(|na| match na.goal {
                            NavGoal::FollowEntity { target_entity, .. } => {
                                let teid = EntityId(target_entity);
                                if !pw.is_effective_active(teid) {
                                    return None;
                                }
                                let te = pw.hecs_entity(teid)?;
                                Some(
                                    pw.ecs
                                        .get::<&GlobalTransform>(te)
                                        .map(|g| g.0.transform_point3(Vec3::ZERO).to_array())
                                        .or_else(|_| pw.ecs.get::<&Transform>(te).map(|t| t.pos))
                                        .unwrap_or([0.0; 3]),
                                )
                            }
                            NavGoal::FollowSpline {
                                spline_entity,
                                loop_spline,
                                lookahead_dist,
                            } => pw.hecs_entity(EntityId(spline_entity)).and_then(|se| {
                                let global = pw
                                    .ecs
                                    .get::<&GlobalTransform>(se)
                                    .map(|g| g.0)
                                    .unwrap_or(Mat4::IDENTITY);
                                let sp = pw.ecs.get::<&engine_curve::SplineComp>(se).ok()?;
                                let lut = sp.lut_readonly();
                                if lut.total_length <= 1e-4 {
                                    return None;
                                }
                                let local_q =
                                    global.inverse().transform_point3(Vec3::from(agent_pos));
                                let cp = lut.closest_point(local_q);
                                let next_d = if loop_spline || lut.closed {
                                    (cp.distance + lookahead_dist).rem_euclid(lut.total_length)
                                } else {
                                    (cp.distance + lookahead_dist).min(lut.total_length)
                                };
                                let ws = lut.sample_by_distance(next_d).transform_world(global);
                                Some(ws.pos)
                            }),
                            _ => None,
                        });
                    let has_kcc = pw
                        .ecs
                        .get::<&CharacterControllerComp>(e)
                        .ok()
                        .map(|c| c.enabled)
                        .unwrap_or(false);

                    let step_out = {
                        let Ok(mut na) = pw.ecs.get::<&mut NavAgentComp>(e) else {
                            continue;
                        };
                        if !na.enabled {
                            continue;
                        }
                        step_nav_agent_with_peer_grid(
                            aid.0,
                            &mut na,
                            agent_pos,
                            &nav_grid,
                            &cw,
                            follow_target_pos,
                            &peers,
                            peer_grid.as_ref(),
                            dt,
                        )
                    };

                    nav_wish_xz.insert(aid, step_out.wish_move_xz);

                    // Standalone NavAgent (no KCC): advance Transform with slope & wall penetration guards
                    if !has_kcc {
                        let vx = step_out.desired_velocity_xz[0];
                        let vz = step_out.desired_velocity_xz[1];
                        if vx.hypot(vz) > 1e-4 {
                            let slope_cos = nav_grid.max_slope_deg.to_radians().cos();
                            let agent_r = nav_grid.agent_radius.clamp(0.12, 1.5);
                            let agent_h = nav_grid.agent_height.clamp(0.5, 4.0);
                            let mut moved_standalone = false;
                            if let Ok(mut tr) = pw.ecs.get::<&mut Transform>(e) {
                                let next_x = tr.pos[0] + vx * dt;
                                let next_z = tr.pos[2] + vz * dt;
                                let probe = cw
                                    .ground_probe(
                                        Vec3::new(
                                            next_x,
                                            tr.pos[1] + nav_grid.max_step_height,
                                            next_z,
                                        ),
                                        agent_r,
                                        nav_grid.max_step_height + nav_grid.max_drop_height,
                                        Some(aid.0),
                                    )
                                    .filter(|gh| gh.normal.y >= slope_cos);
                                if let Some(gh) = probe {
                                    let cand = Vec3::new(next_x, gh.y, next_z);
                                    if cw
                                        .capsule_penetration(
                                            cand + Vec3::Y * 0.04,
                                            agent_r * 0.9,
                                            agent_h,
                                            Some(aid.0),
                                        )
                                        .is_none()
                                    {
                                        tr.pos = cand.to_array();
                                        tr.rot_deg[1] = vx.atan2(vz).to_degrees();
                                        any_transform_changed = true;
                                        moved_standalone = true;
                                    }
                                }
                            }
                            if moved_standalone {
                                mark_entity_and_descendants_dirty(
                                    pw,
                                    aid,
                                    &mut out.dirty_instances,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Step all active CharacterControllerComps (PlayerInput / NavAgent / ScriptOnly) via sparse hecs query
    let (cam_fwd, cam_right) = camera_horizontal_basis(effective_cam, move_basis_yaw_override);
    let mut kcc_entries: Vec<(EntityId, engine_ecs::hecs::Entity)> = pw
        .ecs
        .query::<(&EntityId, &EffectiveActive, &CharacterControllerComp)>()
        .iter()
        .filter_map(|(e, (&id, &eff, _))| eff.0.then_some((id, e)))
        .collect();
    kcc_entries.sort_unstable_by_key(|(id, _)| id.0);

    for (cid, e) in kcc_entries {
        let (cur_pos, cur_yaw) = pw
            .ecs
            .get::<&Transform>(e)
            .map(|t| (t.pos, t.rot_deg[1]))
            .unwrap_or(([0.0; 3], 0.0));

        // Read GAS movement modifiers & status gates using configurable `GameplayConventions`
        let (gas_speed_mult, gas_blocked, gas_frozen) = pw
            .ecs
            .get::<&AbilitySystemComp>(e)
            .ok()
            .map(|asc| {
                let speed_attr = conventions.kcc_speed_attribute.as_str();
                let speed = if speed_attr.is_empty() {
                    1.0
                } else {
                    match (
                        asc.attributes.get_base(speed_attr),
                        asc.attributes.get_current(speed_attr),
                    ) {
                        (Some(base), Some(cur))
                            if base.is_finite() && base > 1e-4 && cur.is_finite() =>
                        {
                            (cur / base).clamp(0.0, 4.0)
                        }
                        (_, Some(cur)) if cur.is_finite() => cur.clamp(0.0, 4.0),
                        _ => 1.0,
                    }
                };
                let blocked = conventions
                    .kcc_immobile_tags
                    .iter()
                    .filter(|t| !contains_ascii_ignore_case(t, "frozen"))
                    .any(|t| asc.has_tag(&GameplayTag::new(t.as_str())));
                let frozen = conventions
                    .kcc_immobile_tags
                    .iter()
                    .filter(|t| contains_ascii_ignore_case(t, "frozen"))
                    .any(|t| asc.has_tag(&GameplayTag::new(t.as_str())));
                (speed, blocked, frozen)
            })
            .unwrap_or((1.0, false, false));

        // Check active timed CharMove hold (from CLI / RPC `duration`)
        let hold_input = if let Some(h) = char_move_holds.get_mut(&cid) {
            let snap = (h.wish_xz, h.jump, h.sprint);
            h.jump = false; // edge-trigger jump on first tick of hold
            h.remaining -= dt;
            if h.remaining <= 1e-5 {
                char_move_holds.remove(&cid);
            }
            Some(snap)
        } else {
            None
        };

        let (step_out, auto_drive_anim) = {
            let Ok(mut cc) = pw.ecs.get::<&mut CharacterControllerComp>(e) else {
                continue;
            };
            if !cc.enabled {
                continue;
            }
            let scripted_wish = cc.runtime.scripted_wish_xz;
            let scripted_jump = cc.runtime.scripted_jump;
            let scripted_sprint = cc.runtime.scripted_sprint;
            // Consume 1-tick scripted impulse cleanly
            cc.runtime.scripted_wish_xz = [0.0; 2];
            cc.runtime.scripted_jump = false;
            cc.runtime.scripted_sprint = false;

            let player_idx = pw
                .ecs
                .get::<&engine_input::PlayerInputComp>(e)
                .map(|pi| pi.player_index)
                .unwrap_or(0);

            let (wish_move_xz, jump_pressed, mut jump_held, sprint) = match cc.control_mode {
                CharacterControlMode::PlayerInput => {
                    // 1. Prefer Enhanced Input analog 2D `move` + buffered `jump` + `sprint`
                    let mut fwd_in = 0.0f32;
                    let mut right_in = 0.0f32;
                    let mut used_enhanced_move = false;
                    if let Some(move_st) = enhanced_input.player(player_idx).action_state("move") {
                        let mv = move_st.value.as_axis2d();
                        if mv[0].hypot(mv[1]) > 1e-3 {
                            right_in = mv[0];
                            fwd_in = mv[1];
                            used_enhanced_move = true;
                        }
                    }
                    if !used_enhanced_move {
                        if input_actions.is_any_active("move_forward", &input.pressed) {
                            fwd_in += 1.0;
                        }
                        if input_actions.is_any_active("move_back", &input.pressed) {
                            fwd_in -= 1.0;
                        }
                        if input_actions.is_any_active("move_right", &input.pressed) {
                            right_in += 1.0;
                        }
                        if input_actions.is_any_active("move_left", &input.pressed) {
                            right_in -= 1.0;
                        }
                    }
                    let mut wx = cam_fwd[0] * fwd_in + cam_right[0] * right_in;
                    let mut wz = cam_fwd[1] * fwd_in + cam_right[1] * right_in;

                    // Jump: consume Enhanced Input buffer when grounded/coyote-ready, or immediate trigger
                    let enh_jump_triggered = enhanced_input
                        .player(player_idx)
                        .action_state("jump")
                        .map(|s| s.triggered || s.started)
                        .unwrap_or(false);
                    let enh_jump_buffered = if cc.runtime.grounded || cc.runtime.coyote_timer > 0.0 {
                        enhanced_input
                            .player_mut(player_idx)
                            .consume_buffered_action("jump")
                    } else {
                        false
                    };
                    let enh_jump_held = enhanced_input
                        .player(player_idx)
                        .action_state("jump")
                        .map(|s| s.value.as_bool())
                        .unwrap_or(false);
                    let enh_sprint = enhanced_input
                        .player(player_idx)
                        .action_state("sprint")
                        .map(|s| s.triggered || s.value.as_bool())
                        .unwrap_or(false);

                    let mut jp = enh_jump_triggered
                        || enh_jump_buffered
                        || input_actions.is_any_active("jump", &input.just_pressed)
                        || scripted_jump;
                    let mut jh = enh_jump_held
                        || input_actions.is_any_active("jump", &input.pressed)
                        || scripted_jump;
                    let mut sp = enh_sprint
                        || input_actions.is_any_active("sprint", &input.pressed)
                        || scripted_sprint;

                    if scripted_jump {
                        cc.runtime.scripted_jump_rising = true;
                    }
                    if wx.hypot(wz) < 1e-4 {
                        if scripted_wish[0].hypot(scripted_wish[1]) > 1e-4 {
                            wx = scripted_wish[0];
                            wz = scripted_wish[1];
                        } else if let Some((hw, hj, hs)) = hold_input {
                            wx = hw[0];
                            wz = hw[1];
                            if hj {
                                cc.runtime.scripted_jump_rising = true;
                            }
                            jp |= hj;
                            jh |= hj;
                            sp |= hs;
                        }
                    }
                    ([wx, wz], jp, jh, sp)
                }
                CharacterControlMode::NavAgent => {
                    let mut wish = nav_wish_xz.get(&cid).copied().unwrap_or([0.0; 2]);
                    let mut jp = scripted_jump;
                    let mut sp = scripted_sprint;
                    if scripted_wish[0].hypot(scripted_wish[1]) > 1e-4 {
                        wish = scripted_wish;
                    } else if let Some((hw, hj, hs)) = hold_input {
                        wish = hw;
                        jp |= hj;
                        sp |= hs;
                    }
                    if jp {
                        cc.runtime.scripted_jump_rising = true;
                    }
                    (wish, jp, jp, sp)
                }
                CharacterControlMode::ScriptOnly => {
                    let (wish, jp, sp) = if scripted_wish[0].hypot(scripted_wish[1]) > 1e-4
                        || scripted_jump
                        || scripted_sprint
                    {
                        (scripted_wish, scripted_jump, scripted_sprint)
                    } else if let Some(h) = hold_input {
                        h
                    } else {
                        ([0.0; 2], false, false)
                    };
                    if jp {
                        cc.runtime.scripted_jump_rising = true;
                    }
                    (wish, jp, jp, sp)
                }
            };

            // Keep programmatic jumps (`CharMove` / `ctx.char.move`) at full height while ascending!
            if cc.runtime.scripted_jump_rising {
                jump_held = true;
            }

            let step_in = CharacterStepInput {
                dt,
                wish_move_xz,
                jump_pressed,
                jump_held,
                sprint,
                gas_speed_mult,
                gas_movement_blocked: gas_blocked,
                gas_frozen,
                ignore_entity_id: Some(cid.0),
            };
            let res = step_character_controller(&mut cc, cur_pos, cur_yaw, &cw, &step_in);
            if cc.runtime.scripted_jump_rising && (res.grounded || res.vertical_speed <= 0.0) {
                cc.runtime.scripted_jump_rising = false;
            }
            (res, cc.auto_drive_anim)
        };

        let moved = (step_out.new_pos[0] - cur_pos[0]).abs() > 1e-5
            || (step_out.new_pos[1] - cur_pos[1]).abs() > 1e-5
            || (step_out.new_pos[2] - cur_pos[2]).abs() > 1e-5;
        let rotated = step_out
            .new_yaw_deg
            .map(|y| (y - cur_yaw).abs() > 1e-3)
            .unwrap_or(false);

        if moved || rotated {
            if let Ok(mut tr) = pw.ecs.get::<&mut Transform>(e) {
                tr.pos = step_out.new_pos;
                if let Some(yaw) = step_out.new_yaw_deg {
                    tr.rot_deg[1] = yaw;
                }
                any_transform_changed = true;
            }
            mark_entity_and_descendants_dirty(pw, cid, &mut out.dirty_instances);
        }

        // Emit interactive Terrain footprint trail when walking on TerrainComp
        if let Some(trail_xz) = step_out.emit_trail_xz {
            if !cw.terrains.is_empty() {
                out.terrain_trails
                    .push((trail_xz, TrailChannel::Print, 0.30, 0.75));
            }
        }

        // Emit automatic Material Contact event when the character lands on a surface
        if step_out.landed_this_tick {
            let pos = Vec3::from(step_out.new_pos);
            let surface_a = crate::vfx_bridge::resolve_world_surface_material(pw, Some(cid), pos);
            let ground_eid = step_out.ground_entity.map(EntityId);
            let surface_b = crate::vfx_bridge::resolve_world_surface_material(pw, ground_eid, pos);
            let impulse = (step_out.vertical_speed.abs()).clamp(2.0, 20.0);
            contact_events_out.push(engine_contact::ContactEvent {
                pos: step_out.new_pos,
                normal: [0.0, 1.0, 0.0],
                surface_a,
                surface_b,
                kind: engine_contact::ContactKind::Land,
                impulse,
                entity_a: Some(cid.0),
                entity_b: step_out.ground_entity,
                player_index: Some(0),
                ..Default::default()
            });
        }

        // Automatically drive AnimPlayerComp locomotion parameters using configurable `GameplayConventions`
        if auto_drive_anim {
            if let Ok(mut ap) = pw.ecs.get::<&mut AnimPlayerComp>(e) {
                if !conventions.anim_param_speed.is_empty() {
                    ap.set_float(conventions.anim_param_speed.clone(), step_out.horizontal_speed);
                }
                if !conventions.anim_param_grounded.is_empty() {
                    ap.set_bool(conventions.anim_param_grounded.clone(), step_out.grounded);
                }
                if !conventions.anim_param_vertical_vel.is_empty() {
                    ap.set_float(conventions.anim_param_vertical_vel.clone(), step_out.vertical_speed);
                }
                if !conventions.anim_param_moving.is_empty() {
                    ap.set_bool(conventions.anim_param_moving.clone(), step_out.horizontal_speed > 0.15);
                }
            }
        }
    }

    // 5b. Step all active `SplineFollowerComp` entities along their referenced `SplineComp` arc-length LUT
    let mut follower_entries: Vec<(EntityId, engine_ecs::hecs::Entity, EntityId)> = pw
        .ecs
        .query::<(&EntityId, &EffectiveActive, &engine_curve::SplineFollowerComp)>()
        .iter()
        .filter_map(|(fe, (&fid, &eff, fol))| {
            (eff.0 && fol.enabled).then_some((fid, fe, EntityId(fol.spline_entity_id)))
        })
        .collect();
    follower_entries.sort_unstable_by_key(|(fid, _, _)| fid.0);
    for (fid, fe, spline_eid) in follower_entries {
        let Some(se) = pw.hecs_entity(spline_eid) else {
            continue;
        };
        let spline_world = pw
            .ecs
            .get::<&GlobalTransform>(se)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let lut_opt = pw
            .ecs
            .get::<&engine_curve::SplineComp>(se)
            .ok()
            .map(|s| s.lut_readonly());
        let Some(lut) = lut_opt else {
            continue;
        };
        if lut.total_length <= 1e-4 {
            continue;
        }
        let sample_opt = pw
            .ecs
            .get::<&mut engine_curve::SplineFollowerComp>(fe)
            .ok()
            .map(|mut fol| {
                let d = fol.step_distance(lut.total_length, lut.closed, dt);
                let sp = lut.sample_by_distance(d).transform_world(spline_world);
                (sp, fol.orient_to_tangent, fol.apply_bank, fol.offset)
            });
        if let Some((sp, orient, apply_bank, offset)) = sample_opt {
            let world_pos = sp.pos_vec()
                + sp.binormal_vec() * offset[0]
                + sp.normal_vec() * offset[1]
                + sp.tangent_vec() * offset[2];
            if let Ok(mut tr) = pw.ecs.get::<&mut Transform>(fe) {
                tr.pos = world_pos.to_array();
                if orient {
                    let mut rot = sp.euler_deg();
                    if !apply_bank {
                        rot[2] = 0.0;
                    }
                    tr.rot_deg = rot;
                }
                any_transform_changed = true;
                out.dirty_instances.push(fid);
            }
        }
    }

    // 6. Rebuild hierarchy transforms so children & moved characters have exact GlobalTransforms before triggers!
    if any_transform_changed {
        pw.rebuild_children_and_transforms();
    }

    // 7. Evaluate TriggerVolumeComps -> emit deterministic Enter / Stay / Exit events -> Luau callbacks!
    let mut trigger_entries: Vec<(EntityId, engine_ecs::hecs::Entity, bool, Mat4)> = Vec::new();
    let mut union_min = Vec3::splat(f32::INFINITY);
    let mut union_max = Vec3::splat(f32::NEG_INFINITY);
    let mut any_needs_all_or_tagged = false;
    for (e, (&id, &eff, &gt, tv)) in pw
        .ecs
        .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TriggerVolumeComp)>()
        .iter()
    {
        if (eff.0 && tv.enabled) || !tv.runtime.overlapping.is_empty() {
            if eff.0 && tv.enabled {
                if let Some((tmin, tmax)) = tv.world_aabb(gt.0) {
                    union_min = union_min.min(tmin);
                    union_max = union_max.max(tmax);
                }
                if !tv.filter_tags.is_empty() || tv.detect_all_entities {
                    any_needs_all_or_tagged = true;
                }
            }
            trigger_entries.push((id, e, eff.0, gt.0));
        }
    }

    if !trigger_entries.is_empty() {
        trigger_entries.sort_unstable_by_key(|(id, _, _, _)| id.0);

        let mut candidates: Vec<TriggerCandidate> = Vec::new();
        if union_min.is_finite() && union_max.is_finite() {
            let push_if_in_union = |id: EntityId,
                                    e: engine_ecs::hecs::Entity,
                                    pos: Vec3,
                                    radius: f32,
                                    height: f32,
                                    known_dynamic_actor: bool,
                                    out_cands: &mut Vec<TriggerCandidate>| {
                let r = if radius.is_finite() {
                    radius.clamp(0.0, 4.0)
                } else {
                    0.25
                };
                let h = if height.is_finite() {
                    height.clamp(0.0, 12.0)
                } else {
                    0.0
                };
                let pad = r + 1e-3;
                if !pos.is_finite()
                    || pos.x + pad < union_min.x
                    || pos.x - pad > union_max.x
                    || pos.z + pad < union_min.z
                    || pos.z - pad > union_max.z
                    || pos.y + h + pad < union_min.y
                    || pos.y - pad > union_max.y
                {
                    return;
                }
                let asc_opt = pw.ecs.get::<&AbilitySystemComp>(e).ok();
                let is_dynamic_actor = known_dynamic_actor
                    || asc_opt.is_some()
                    || pw.ecs.get::<&NavAgentComp>(e).is_ok()
                    || pw.ecs.get::<&MpmBodyComp>(e).is_ok();
                let mut tags: Vec<String> = if any_needs_all_or_tagged {
                    pw.ecs
                        .get::<&Tags>(e)
                        .ok()
                        .map(|t| t.0.clone())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                if any_needs_all_or_tagged {
                    if let Some(asc) = asc_opt {
                        asc.for_each_active_tag(|gt_name| {
                            tags.push(gt_name.to_owned());
                        });
                    }
                }
                out_cands.push(TriggerCandidate {
                    entity_id: id.0,
                    pos,
                    radius,
                    height,
                    tags,
                    is_dynamic_actor,
                });
            };

            if !any_needs_all_or_tagged {
                // Fast sparse path: only dynamic actor archetypes can match when no trigger uses filter_tags/detect_all_entities!
                let mut actor_ids: Vec<(EntityId, engine_ecs::hecs::Entity)> = Vec::new();
                macro_rules! collect_actor_arch {
                    ($comp:ty) => {
                        for (e, (&id, &eff, _)) in
                            pw.ecs.query::<(&EntityId, &EffectiveActive, &$comp)>().iter()
                        {
                            if eff.0 {
                                actor_ids.push((id, e));
                            }
                        }
                    };
                }
                collect_actor_arch!(CharacterControllerComp);
                collect_actor_arch!(NavAgentComp);
                collect_actor_arch!(MpmBodyComp);
                collect_actor_arch!(AbilitySystemComp);
                actor_ids.sort_unstable_by_key(|(id, _)| id.0);
                actor_ids.dedup_by_key(|(id, _)| id.0);

                for (id, e) in actor_ids {
                    let pos = pw
                        .ecs
                        .get::<&GlobalTransform>(e)
                        .map(|g| g.0.transform_point3(Vec3::ZERO))
                        .or_else(|_| pw.ecs.get::<&Transform>(e).map(|t| Vec3::from(t.pos)))
                        .unwrap_or(Vec3::ZERO);
                    let (radius, height) = pw
                        .ecs
                        .get::<&CharacterControllerComp>(e)
                        .ok()
                        .map(|c| (c.radius, c.height))
                        .unwrap_or((0.30, 1.20));
                    push_if_in_union(id, e, pos, radius, height, true, &mut candidates);
                }
            } else {
                // Union-AABB broadphase rejects out-of-range entities BEFORE cloning Tags or inspecting GAS!
                for (e, (&id, &eff, &gt, cc_opt)) in pw
                    .ecs
                    .query::<(
                        &EntityId,
                        &EffectiveActive,
                        &GlobalTransform,
                        Option<&CharacterControllerComp>,
                    )>()
                    .iter()
                {
                    if !eff.0 {
                        continue;
                    }
                    let pos = gt.0.transform_point3(Vec3::ZERO);
                    let (radius, height, has_kcc) = cc_opt
                        .map(|c| (c.radius, c.height, true))
                        .unwrap_or((0.30, 1.20, false));
                    push_if_in_union(id, e, pos, radius, height, has_kcc, &mut candidates);
                }
                candidates.sort_unstable_by_key(|c| c.entity_id);
            }
        }

        let mut all_events = Vec::new();
        for (tid, e, active, global) in trigger_entries {
            if let Ok(mut tv) = pw.ecs.get::<&mut TriggerVolumeComp>(e) {
                if !active {
                    // Entity deactivated: temporarily treat as disabled to emit clean Exit events
                    let prev_enabled = tv.enabled;
                    tv.enabled = false;
                    let evs = step_trigger_volume(tid.0, &mut tv, global, &candidates, dt);
                    tv.enabled = prev_enabled;
                    all_events.extend(evs);
                } else {
                    let evs = step_trigger_volume(tid.0, &mut tv, global, &candidates, dt);
                    all_events.extend(evs);
                }
            }
        }

        if !all_events.is_empty() {
            let trig_out = scripts.dispatch_trigger_events(
                pw,
                &all_events,
                dt,
                sim_time,
                &input.pressed,
                &input.just_pressed,
            );
            out.impulses.extend(trig_out.impulses);
            out.cues.extend(trig_out.cues);
            out.dirty_instances.extend(trig_out.dirty_instances);
            out.structure_changed |= trig_out.structure_changed;
            out.terrain_craters.extend(trig_out.terrain_craters);
            out.terrain_trails.extend(trig_out.terrain_trails);
            out.chem_injects.extend(trig_out.chem_injects);
            out.destruct_blasts.extend(trig_out.destruct_blasts);
            out.audio_actions.extend(trig_out.audio_actions);
            out.logs.extend(trig_out.logs);
        }
    }
}
