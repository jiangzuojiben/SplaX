//! Bridge connecting headless `engine-element` simulation, GAS cues/events, Luau `ctx.element.*`
//! actions, and `EngineHost`'s Play-mode tick & GPU material/topology synchronization.

use crate::script_shim::{ScriptElementAction, ScriptStepOutput};
use engine_assets::asset_server::AssetServer;
use engine_ecs::components::EntityId;
use engine_ecs::world::GameWorld;
use engine_element::{
    ElementBrushComp, ElementType, ElementalComp, ElementalRayHit, ElementalRuntimeState,
    ElementalStepOutput, apply_element_to_entity, brush_cast, brush_dip, entity_world_pos,
    refresh_entity_visual_and_gas, spawn_element_projectile_burst, step_elemental_world,
    sync_brush_to_gas,
};
use engine_gas::AbilitySystemComp;
use engine_scene::spatial::{collect_entity_subtree_ids, raycast_world_with_assets_excluding};
use glam::Vec3;
use std::collections::HashSet;

/// Execute deferred Luau `ctx.element.*` actions on `play_world` and collect side effects.
pub fn apply_script_element_actions(
    world: &mut GameWorld,
    assets: &mut AssetServer,
    state: &mut ElementalRuntimeState,
    actions: &[ScriptElementAction],
    script_out: &mut ScriptStepOutput,
) {
    if actions.is_empty() {
        return;
    }
    let mut elem_out = ElementalStepOutput::default();

    for act in actions {
        match act {
            ScriptElementAction::SetPrimary {
                entity,
                element,
                reset_defaults,
            } => {
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(*entity) {
                    if *reset_defaults {
                        e.set_primary_with_defaults(*element);
                    } else {
                        e.primary = *element;
                    }
                } else {
                    let comp = ElementalComp::preset(*element);
                    world.insert_comp(*entity, comp);
                }
                refresh_entity_visual_and_gas(world, state, *entity, &mut elem_out);
            }
            ScriptElementAction::SetSecondary {
                entity,
                element,
                duration_sec,
            } => {
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(*entity) {
                    e.secondary = element.filter(|el| *el != ElementType::Default);
                    e.secondary_remaining_sec = if e.secondary.is_some() {
                        *duration_sec
                    } else {
                        None
                    };
                }
                refresh_entity_visual_and_gas(world, state, *entity, &mut elem_out);
            }
            ScriptElementAction::SetTraits {
                entity,
                weight,
                solidified,
                combustible,
                conductive,
                wind_dir,
                wind_strength,
                wind_radius,
            } => {
                if let Some(mut e) = world.get_comp_mut::<ElementalComp>(*entity) {
                    if let Some(w) = weight {
                        e.weight = *w;
                    }
                    if let Some(s) = solidified {
                        e.solidified = *s;
                    }
                    if let Some(c) = combustible {
                        e.combustible = *c;
                    }
                    if let Some(c) = conductive {
                        e.conductive = *c;
                    }
                    if let Some(d) = wind_dir {
                        e.wind_dir = *d;
                    }
                    if let Some(s) = wind_strength {
                        e.wind_strength = *s;
                    }
                    if let Some(r) = wind_radius {
                        e.wind_radius = *r;
                    }
                    e.sanitize();
                }
                refresh_entity_visual_and_gas(world, state, *entity, &mut elem_out);
            }
            ScriptElementAction::Apply {
                target,
                applied,
                hit_pos,
                source,
                wind_dir,
            } => {
                apply_element_to_entity(
                    world,
                    state,
                    *target,
                    *applied,
                    hit_pos.map(Vec3::from_array),
                    *source,
                    wind_dir.map(Vec3::from_array),
                    &mut elem_out,
                );
            }
            ScriptElementAction::DipEntity {
                caster,
                target,
                hit_pos,
            } => {
                let _ = brush_dip(
                    world,
                    state,
                    *caster,
                    *target,
                    hit_pos.map(Vec3::from_array),
                    &mut elem_out,
                );
            }
            ScriptElementAction::DipRay {
                caster,
                origin,
                dir,
                max_range,
            } => {
                let range = max_range.unwrap_or_else(|| {
                    world
                        .get_comp::<ElementBrushComp>(*caster)
                        .map(|b| b.dip_range)
                        .unwrap_or(6.5)
                });
                let excluded = collect_entity_subtree_ids(world, *caster);
                let orig = Vec3::from_array(*origin);
                let d = Vec3::from_array(*dir);
                let dir_norm = if d.length_squared() > 1e-6 {
                    d.normalize()
                } else {
                    Vec3::NEG_Z
                };
                let hit = raycast_world_with_assets_excluding(
                    world,
                    assets,
                    orig,
                    dir_norm,
                    range,
                    &excluded,
                );
                if hit.hit {
                    if let Some(eid) = hit.entity_id {
                        let _ = brush_dip(
                            world,
                            state,
                            *caster,
                            eid,
                            Some(Vec3::from_array(hit.position)),
                            &mut elem_out,
                        );
                        continue;
                    }
                }
                // Ergonomic proximity fallback if aiming near a small elemental entity (e.g., flame/wind node)
                let caster_pos = entity_world_pos(world, *caster);
                let mut best: Option<(EntityId, f32, Vec3)> = None;
                for &id in world.entity_ids() {
                    if excluded.contains(&id) || !world.is_self_active(id) {
                        continue;
                    }
                    if let Some(el) = world.get_comp::<ElementalComp>(id) {
                        if el.primary == ElementType::Default && el.secondary.is_none() {
                            continue;
                        }
                        let pos = entity_world_pos(world, id);
                        let dist = pos.distance(caster_pos);
                        if dist <= range * 0.75 && best.map(|b| dist < b.1).unwrap_or(true) {
                            best = Some((id, dist, pos));
                        }
                    }
                }
                if let Some((eid, _, pos)) = best {
                    let _ = brush_dip(world, state, *caster, eid, Some(pos), &mut elem_out);
                }
            }
            ScriptElementAction::Cast {
                caster,
                origin,
                dir,
            } => {
                let _ = brush_cast(
                    world,
                    state,
                    *caster,
                    Vec3::from_array(*origin),
                    Vec3::from_array(*dir),
                    &mut elem_out,
                );
            }
            ScriptElementAction::ClearBrush { caster } => {
                if let Some(mut b) = world.get_comp_mut::<ElementBrushComp>(*caster) {
                    b.dipped_element = ElementType::Default;
                    b.charge = 0.0;
                }
                if let Some(b) = world
                    .get_comp::<ElementBrushComp>(*caster)
                    .map(|v| (*v).clone())
                {
                    if let Some(mut asc) = world.get_comp_mut::<AbilitySystemComp>(*caster) {
                        sync_brush_to_gas(&mut asc, &b);
                    }
                }
            }
            ScriptElementAction::Spray {
                element,
                origin,
                dir,
                count,
                speed,
                caster,
            } => {
                let fwd = Vec3::from_array(*dir);
                let wind_dir = if *element == ElementType::Wind && fwd.length_squared() > 1e-6 {
                    Some(fwd.normalize())
                } else {
                    None
                };
                spawn_element_projectile_burst(
                    world,
                    state,
                    *caster,
                    *element,
                    Vec3::from_array(*origin),
                    fwd,
                    *speed,
                    9.5,
                    0.26,
                    *count,
                    6.0,
                    wind_dir,
                    false,
                    &mut elem_out,
                );
            }
        }
    }

    merge_elemental_output_into_script_output(elem_out, script_out);
}

/// Advance the Elemental Reaction & Brush simulation for one Play tick and merge outputs.
pub fn step_play_element_system(
    world: &mut GameWorld,
    assets: &mut AssetServer,
    state: &mut ElementalRuntimeState,
    wind_state: &engine_wind::WindFieldState,
    dt: f32,
    script_out: &mut ScriptStepOutput,
) {
    // Check if there is any elemental activity in the scene at all (fast O(1) skip for unrelated scenes)
    let has_any = !state.projectiles.is_empty()
        || world
            .ecs
            .query::<&ElementalComp>()
            .iter()
            .next()
            .is_some()
        || world
            .ecs
            .query::<&ElementBrushComp>()
            .iter()
            .next()
            .is_some();
    if !has_any {
        return;
    }

    let sampled = wind_state.sample_world(Vec3::ZERO);
    let global_wind = if sampled.speed() > 0.05 {
        Vec3::from_array(sampled.velocity) * 0.25
    } else {
        Vec3::ZERO
    };

    // Build projectile visual entity exclusion set so projectiles never collide with each other!
    let proj_visuals: HashSet<EntityId> = state
        .projectiles
        .iter()
        .filter_map(|p| p.visual_entity)
        .collect();

    let elem_out = step_elemental_world(
        world,
        state,
        dt,
        global_wind,
        |w, origin, dir, max_dist, exclude_caster| {
            let mut excluded = proj_visuals.clone();
            if let Some(cid) = exclude_caster {
                for id in collect_entity_subtree_ids(w, cid) {
                    excluded.insert(id);
                }
            }
            let hit = raycast_world_with_assets_excluding(w, assets, origin, dir, max_dist, &excluded);
            if hit.hit {
                if let Some(eid) = hit.entity_id {
                    return Some(ElementalRayHit {
                        entity: eid,
                        point: Vec3::from_array(hit.position),
                        normal: Vec3::from_array(hit.normal),
                        distance: hit.distance,
                    });
                }
            }
            None
        },
    );

    merge_elemental_output_into_script_output(elem_out, script_out);
}

/// Merge `ElementalStepOutput` into `ScriptStepOutput` so GPU instance transforms, material tints,
/// topology rebuilds, MPM blast impulses, and GAS cues flow seamlessly through `EngineHost`.
pub fn merge_elemental_output_into_script_output(
    elem_out: ElementalStepOutput,
    script_out: &mut ScriptStepOutput,
) {
    script_out.dirty_instances.extend(elem_out.dirty_visual_entities);
    script_out.structure_changed |= elem_out.topology_changed;
    script_out.cues.extend(elem_out.gas_cues);
    for blast in elem_out.blast_impulses {
        script_out
            .impulses
            .push((blast.center, [0.0, blast.strength, 0.0], blast.radius));
    }
}
