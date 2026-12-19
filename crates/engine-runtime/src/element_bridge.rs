//! Bridge connecting headless `engine-element` simulation, GAS cues/events, Luau `ctx.element.*`
//! actions, and `EngineHost`'s Play-mode tick & GPU material/topology synchronization.

use crate::host::EngineHost;
use crate::script_shim::{ScriptElementAction, ScriptStepOutput};
use engine_assets::asset_server::AssetServer;
use engine_ecs::components::EntityId;
use engine_ecs::world::GameWorld;
use engine_element::{
    ElementBrushComp, ElementSkillConfig, ElementType, ElementalComp, ElementalRayHit,
    ElementalRuntimeState, ElementalStepOutput, ReactionKind, apply_element_to_entity, brush_cast,
    brush_dip, entity_world_pos, refresh_entity_visual_and_gas, spawn_element_projectile_burst,
    step_elemental_world_spatial, sync_brush_to_gas, trigger_reaction_preview,
};
use engine_gas::AbilitySystemComp;
use engine_scene::spatial::{collect_entity_subtree_ids, raycast_world_with_assets_excluding};
use glam::Vec3;
use std::collections::HashSet;
use std::path::PathBuf;

/// Relative VFS URI for project-owned elemental skills & GAS reaction orchestration rules.
pub const ELEMENT_SKILLS_CONFIG_URI: &str = "res://data/element_skills.ron";

/// Execute deferred Luau `ctx.element.*` actions on `play_world` and return all elemental side effects.
pub fn apply_script_element_actions(
    world: &mut GameWorld,
    assets: &mut AssetServer,
    state: &mut ElementalRuntimeState,
    actions: &[ScriptElementAction],
) -> ElementalStepOutput {
    let mut elem_out = ElementalStepOutput::default();
    if actions.is_empty() {
        return elem_out;
    }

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
                        let dip_el = el.element_for_dip(None);
                        if dip_el == ElementType::Default || !el.can_dip_element(dip_el) {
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

    elem_out
}

/// Advance the Elemental Reaction & Brush simulation for one Play tick and return all side effects
/// (dispatched through `EngineHost::dispatch_elemental_output`).
#[allow(clippy::too_many_arguments)]
pub fn step_play_element_system(
    world: &mut GameWorld,
    assets: &mut AssetServer,
    state: &mut ElementalRuntimeState,
    strand_entity_ids: &HashSet<EntityId>,
    wind_state: &engine_wind::WindFieldState,
    dt: f32,
) -> ElementalStepOutput {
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
        return ElementalStepOutput::default();
    }

    // Build projectile visual entity exclusion set so projectiles never collide with each other!
    let proj_visuals: HashSet<EntityId> = state
        .projectiles
        .iter()
        .filter_map(|p| p.visual_entity)
        .collect();

    step_elemental_world_spatial(
        world,
        state,
        dt,
        |pos| {
            let sampled = wind_state.sample_world(pos);
            if sampled.speed() > 0.05 {
                Vec3::from_array(sampled.velocity) * 0.42
            } else {
                Vec3::ZERO
            }
        },
        strand_entity_ids,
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
    )
}

/// Merge `ElementalStepOutput` visual/topology/cue/impulse deltas into `ScriptStepOutput`.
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

impl EngineHost {
    /// Load `res://data/element_skills.ron` into persistent `element_skill_config` & live runtime.
    pub fn load_project_element_skill_config(&mut self) {
        match self.project.vfs.read_res_string(ELEMENT_SKILLS_CONFIG_URI) {
            Ok(src) => match ElementSkillConfig::from_ron_str(&src) {
                Ok(cfg) => {
                    self.element_skill_config = cfg.clone();
                    self.element_runtime.skill_config = cfg;
                    self.element_skill_config_dirty = false;
                }
                Err(err) => {
                    eprintln!("[splax][element] Ignoring invalid {ELEMENT_SKILLS_CONFIG_URI}: {err}");
                    self.element_skill_config = ElementSkillConfig::default();
                    self.element_runtime.skill_config = ElementSkillConfig::default();
                    self.element_skill_config_dirty = false;
                }
            },
            Err(_) => {
                self.element_skill_config = ElementSkillConfig::default();
                self.element_runtime.skill_config = ElementSkillConfig::default();
                self.element_skill_config_dirty = false;
            }
        }
    }

    /// Apply an updated `ElementSkillConfig` immediately to BOTH persistent Edit config and live Play runtime.
    pub fn set_element_skill_config(&mut self, mut cfg: ElementSkillConfig) {
        for spec in cfg.reactions.values_mut() {
            spec.sanitize();
        }
        self.element_skill_config = cfg.clone();
        self.element_runtime.skill_config = cfg;
        self.element_skill_config_dirty = true;
    }

    /// Reset all elemental reaction & projectile specs back to canonical engine defaults.
    pub fn reset_element_skill_config(&mut self) {
        self.element_skill_config = ElementSkillConfig::default();
        self.element_runtime.skill_config = ElementSkillConfig::default();
        self.element_skill_config_dirty = true;
    }

    /// Save `element_skill_config` to `<project_root>/data/element_skills.ron`.
    pub fn save_element_skill_config(&mut self) -> Result<PathBuf, String> {
        let root = self
            .project
            .vfs
            .project_root()
            .ok_or_else(|| "No writable project root directory".to_string())?
            .to_path_buf();
        let data_dir = root.join("data");
        std::fs::create_dir_all(&data_dir)
            .map_err(|e| format!("Failed to create {}: {e}", data_dir.display()))?;
        let target_path = data_dir.join("element_skills.ron");
        let ron_text = self.element_skill_config.to_ron_pretty()?;
        std::fs::write(&target_path, ron_text)
            .map_err(|e| format!("Failed to write {}: {e}", target_path.display()))?;
        self.element_skill_config_dirty = false;
        self.status_message = format!("Saved {}", target_path.display());
        Ok(target_path)
    }

    /// Unified multi-modal presentation & gameplay dispatcher for every `ElementalStepOutput`:
    /// couples `PhysicsWorld`, `WindFieldState`, `VfxSimulator` (recipes + 3D lightning arcs +
    /// bouncing micro-debris), `AudioEngine` (events + files), Camera Shake, Gamepad Rumble,
    /// and Luau GAS `on_cue` / `on_event` callbacks!
    pub(crate) fn dispatch_elemental_output(
        &mut self,
        pw: &mut GameWorld,
        elem_out: ElementalStepOutput,
        script_out: &mut ScriptStepOutput,
    ) {
        if elem_out.reactions.is_empty()
            && elem_out.vfx_cues.is_empty()
            && elem_out.lightning_arcs.is_empty()
            && elem_out.debris_bursts.is_empty()
            && elem_out.blast_impulses.is_empty()
            && elem_out.spark_emits.is_empty()
            && elem_out.water_splashes.is_empty()
            && elem_out.wind_impulses.is_empty()
            && elem_out.audio_cues.is_empty()
            && elem_out.camera_shakes.is_empty()
            && elem_out.rumbles.is_empty()
            && elem_out.gas_cues.is_empty()
            && elem_out.gas_events.is_empty()
            && elem_out.dirty_visual_entities.is_empty()
            && !elem_out.topology_changed
        {
            return;
        }

        // 1. Physics blasts, embers, water flow & transient 3D wind impulses
        for blast in &elem_out.blast_impulses {
            let center = Vec3::from_array(blast.center);
            self.physics
                .apply_blast_impulse(center, blast.radius, blast.strength);
            self.wind_state.add_transient_impulse(
                center,
                Vec3::Y,
                blast.strength * 0.65,
                blast.radius * 1.3,
                0.45,
            );
        }
        for spark in &elem_out.spark_emits {
            self.physics.particles.spawn_fire_embers(
                Vec3::from_array(spark.pos),
                spark.count,
                spark.burn_level,
                if spark.source_entity.0 != 0 {
                    Some(spark.source_entity)
                } else {
                    None
                },
            );
        }
        for splash in &elem_out.water_splashes {
            let p = Vec3::from_array(splash.pos);
            let v = Vec3::from_array(splash.vel);
            self.physics
                .water_flow
                .pour_water(p, splash.radius, splash.volume, [v.x * 0.2, v.z * 0.2]);
            self.physics.particles.spawn_water_splashes(p, 5, v, None);
        }
        for wind in &elem_out.wind_impulses {
            self.wind_state.add_transient_impulse(
                Vec3::from_array(wind.center),
                Vec3::from_array(wind.dir),
                wind.strength,
                wind.radius,
                wind.ttl,
            );
        }

        // 2. VFX Recipes, 3D Jagged Lightning Arcs & Physical Bouncing Micro-Debris
        for vfx in &elem_out.vfx_cues {
            let recipe = vfx.recipe.trim();
            if recipe.is_empty() {
                continue;
            }
            if self.vfx.resolve_recipe(recipe).is_none() && !self.vfx.systems.contains_key(recipe) {
                self.load_vfx_recipe_from_vfs(recipe);
            }
            let pos = Vec3::from_array(vfx.pos);
            let nrm = Vec3::from_array(vfx.normal);
            let spawned = self
                .vfx
                .spawn_recipe(recipe, None, pos, nrm, vfx.scale)
                .or_else(|| self.vfx.spawn_system(recipe, None, pos, nrm, vfx.scale));
            if spawned.is_some() {
                self.vfx_stats.recipes_spawned = self.vfx_stats.recipes_spawned.saturating_add(1);
                self.vfx_stats.last_vfx_recipe = Some(recipe.to_string());
            }
        }
        for arc in &elem_out.lightning_arcs {
            self.vfx.spawn_lightning_bolt(
                Vec3::from_array(arc.start),
                Vec3::from_array(arc.end),
                arc.ttl,
                arc.jitter,
            );
        }
        for (bi, burst) in elem_out.debris_bursts.iter().enumerate() {
            let center = Vec3::from_array(burst.pos);
            let count = burst.count.min(48) as usize;
            for i in 0..count {
                let ang = (i as f32) * 2.399_963_2 + (bi as f32) * 1.13 + self.clock.sim_time as f32;
                let elev = 0.45 + 0.45 * ((i % 4) as f32 / 3.0);
                let spd = burst.speed * (0.65 + 0.55 * ((i % 5) as f32 / 4.0));
                let vel = Vec3::new(ang.cos() * spd, elev * spd, ang.sin() * spd);
                self.vfx
                    .spawn_micro_debris(center, vel, burst.color, burst.size);
            }
        }

        // 3. Spatial Audio (Event -> Procedural Fallback + Direct File)
        for ac in &elem_out.audio_cues {
            let spatial = engine_audio::VoiceSpatialParams {
                is_3d: true,
                transform: engine_audio::AudioTransform3D {
                    pos: ac.pos,
                    ..Default::default()
                },
                ..Default::default()
            };
            self.play_element_audio_cue(
                &ac.event,
                &ac.file,
                ac.volume,
                ac.entity.map(|e| e.0),
                spatial,
            );
        }

        // 4. Camera Shake (stack taking strongest amplitude)
        for sh in &elem_out.camera_shakes {
            let replace = match self.camera_shake {
                None => true,
                Some((cur_amp, cur_rem, _, _)) => sh.amplitude >= cur_amp || cur_rem <= 0.02,
            };
            if replace {
                self.camera_shake = Some((sh.amplitude, sh.duration, sh.duration, sh.frequency));
            }
        }

        // 5. Dual-Motor Gamepad Rumble
        for r in &elem_out.rumbles {
            self.enhanced_input.play_rumble(0, r.low, r.high, r.duration);
            self.vfx_stats.rumbles_dispatched = self.vfx_stats.rumbles_dispatched.saturating_add(1);
        }

        // 6. GAS GameplayEvents & Luau GameplayCue Handlers
        let sim_t = self.clock.sim_time as f32;
        for ev in &elem_out.gas_events {
            self.scripts.send_gameplay_event(ev.clone());
        }
        for cue in &elem_out.gas_cues {
            let cue_out = self.scripts.dispatch_gameplay_cue(pw, cue.clone(), sim_t);
            script_out.impulses.extend(cue_out.impulses);
            script_out.dirty_instances.extend(cue_out.dirty_instances);
            script_out.structure_changed |= cue_out.structure_changed;
            script_out.terrain_craters.extend(cue_out.terrain_craters);
            script_out.terrain_trails.extend(cue_out.terrain_trails);
            script_out.audio_actions.extend(cue_out.audio_actions);
            script_out.vfx_actions.extend(cue_out.vfx_actions);
            script_out.camera_actions.extend(cue_out.camera_actions);
            script_out.wind_actions.extend(cue_out.wind_actions);
        }

        merge_elemental_output_into_script_output(elem_out, script_out);
    }

    /// Dispatch a single elemental audio cue via project-configured Wwise/AudioBank event
    /// and/or project audio file URI (`res://audio/...`).
    pub fn play_element_audio_cue(
        &mut self,
        event_name: &str,
        file_uri: &str,
        volume: f32,
        entity_id: Option<u64>,
        spatial: engine_audio::VoiceSpatialParams,
    ) {
        let vol = volume.clamp(0.0, 2.0);
        let vol_db = if vol <= 1e-4 {
            engine_audio::SILENCE_DB
        } else {
            20.0 * vol.log10()
        };
        let ev = event_name.trim();
        if !ev.is_empty() && self.audio.post_event(ev, entity_id, Some(spatial.clone())).is_ok() {
            self.vfx_stats.audio_events_dispatched =
                self.vfx_stats.audio_events_dispatched.saturating_add(1);
            self.vfx_stats.last_audio_event = Some(ev.to_string());
        }
        let uri = file_uri.trim();
        if !uri.is_empty() {
            let req = engine_audio::PlayVoiceRequest {
                entity_id,
                label: uri.to_string(),
                source: engine_audio::AudioStreamSource::File {
                    uri: uri.to_string(),
                },
                bus: "SFX".to_string(),
                volume_db: vol_db,
                pitch_scale: 1.0,
                looping: false,
                spatial,
            };
            if self.audio.play_native(req).is_ok() {
                self.vfx_stats.audio_events_dispatched =
                    self.vfx_stats.audio_events_dispatched.saturating_add(1);
                self.vfx_stats.last_audio_event = Some(uri.to_string());
            }
        }
    }

    /// Studio Element Workbench 2D audition helper (works in BOTH Edit and Play mode).
    pub fn audition_element_audio(&mut self, event_name: &str, file_uri: &str, volume: f32) {
        self.play_element_audio_cue(
            event_name,
            file_uri,
            volume,
            None,
            engine_audio::VoiceSpatialParams::default(),
        );
    }

    /// Studio 1-click GAS Reaction & Presentation live preview in Play mode.
    pub fn debug_trigger_reaction_preview(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        reaction: ReactionKind,
        target_entity: Option<EntityId>,
    ) -> ReactionKind {
        let Some(mut pw) = self.play_world.take() else {
            return ReactionKind::None;
        };
        let valid_target = target_entity.filter(|tid| pw.hecs_entity(*tid).is_some());
        let fallback_pos = {
            let cam = self.effective_camera();
            let eye = cam.eye_position();
            let fwd = (cam.target - eye).normalize_or_zero();
            let dist = eye.distance(cam.target).clamp(2.0, 5.5);
            let p = eye + fwd * dist;
            Vec3::new(p.x, p.y.max(0.45), p.z)
        };
        let mut elem_out = ElementalStepOutput::default();
        let fired = trigger_reaction_preview(
            &mut pw,
            &mut self.element_runtime,
            reaction,
            valid_target,
            fallback_pos,
            &mut elem_out,
        );
        let mut script_out = ScriptStepOutput::default();
        self.dispatch_elemental_output(&mut pw, elem_out, &mut script_out);
        self.play_world = Some(pw);
        self.apply_play_world_script_output(device, queue, &script_out);
        fired
    }

    /// Live-edit an entity's `ElementalComp` from Studio's Element Workbench (with optional Edit-world persistence).
    pub fn patch_live_elemental_comp(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: EntityId,
        mut comp: ElementalComp,
        persist_to_edit_world: bool,
    ) {
        comp.sanitize();
        if let Some(mut pw) = self.play_world.take() {
            if let Some(e) = pw.hecs_entity(id) {
                if let Ok(mut existing) = pw.ecs.get::<&mut ElementalComp>(e) {
                    *existing = comp.clone();
                } else {
                    pw.insert_comp(id, comp.clone());
                }
            }
            let mut elem_out = ElementalStepOutput::default();
            refresh_entity_visual_and_gas(&mut pw, &mut self.element_runtime, id, &mut elem_out);
            let mut script_out = ScriptStepOutput::default();
            self.dispatch_elemental_output(&mut pw, elem_out, &mut script_out);
            self.play_world = Some(pw);
            self.apply_play_world_script_output(device, queue, &script_out);
        }
        if persist_to_edit_world || !self.mode.is_playing() {
            if let Some(e) = self.state.world.hecs_entity(id) {
                if let Ok(mut existing) = self.state.world.ecs.get::<&mut ElementalComp>(e) {
                    *existing = comp;
                } else {
                    self.state.world.insert_comp(id, comp);
                }
            }
            self.state.world.bump_metadata_version();
        }
    }
}
