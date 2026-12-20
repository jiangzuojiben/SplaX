//! Runtime Material Contact Matrix Dispatcher & World Surface Resolver (`contact_bridge`).
//!
//! Connects L1 `engine-contact` (`ContactMatrixRegistry`) to `GameWorld`, `VfxSimulator`,
//! `AudioEngine`, `EnhancedInputEngine` rumble, `TerrainComp` trails, Play-mode incremental
//! `SplatPaintLayerComp`, GAS `GameplayCueEvent`s, and non-reentrant `contact.dispatched` script events.

use crate::host::EngineHost;
use engine_chemistry::EnvironmentFieldComp;
use engine_contact::{
    ContactEvent, ContactMarkTier, ContactMatrixAsset, ContactMatrixRegistry, ContactResponsePlan,
    ContactRule, LAYER_ENGINE_DEFAULT, LAYER_PROJECT, LAYER_RUNTIME, PRIORITY_ENGINE_DEFAULT,
    PRIORITY_PROJECT, PRIORITY_RUNTIME, SurfaceMaterialComp, SurfaceProvider, SurfaceQueryResult,
    SurfaceSource, TrailChannelSpec,
};
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{EffectiveActive, EntityId, GlobalTransform};
use engine_ecs::world::GameWorld;
use engine_gas::{GameplayCueEvent, GameplayCueOp, GameplayEvent, GameplayTag};
use engine_splat::PixelMaterialComp;
use engine_splat::paint::{PaintDab, PaintOp, PaintStrokeStyle, SplatPaintLayerComp};
use engine_terrain::{TerrainComp, TrailChannel};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Maximum recursion depth for `contact.dispatched` script events re-emitting contacts.
pub const MAX_CONTACT_CHAIN_DEPTH: u8 = 2;
/// Maximum deferred `contact.dispatched` events queued per tick to prevent runaway flooding.
pub const MAX_CONTACT_EVENTS_PER_TICK: usize = 128;

/// Deferred non-reentrant `contact.dispatched` event delivered to Luau scripts on the next tick.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PendingContactScriptEvent {
    pub chain_depth: u8,
    pub event: GameplayEvent,
}

/// Incremental Play-mode `PersistentPaint` dab queued for end-of-deformation-stage GPU application.
/// Applied strictly in-place onto `live_splats_buf` color/material bits (never mutating `rest_splats_buf`
/// and never triggering a full `rebuild_play_gpu_world`).
#[derive(Clone, Debug)]
pub struct PlayContactPaintOp {
    pub entity: EntityId,
    pub local_pos: [f32; 3],
    pub local_normal: [f32; 3],
    pub radius: f32,
    pub color: [u8; 3],
}

/// Runtime contact matrix state owned directly by `EngineHost`.
#[derive(Clone)]
pub struct ContactRuntime {
    pub registry: ContactMatrixRegistry,
    pub custom_providers: Vec<Arc<dyn SurfaceProvider>>,
    /// Pending non-reentrant `contact.dispatched` script events delivered on next tick.
    pub pending_script_events: Vec<PendingContactScriptEvent>,
    /// Active recursion depth while executing a tick that received `contact.dispatched` events.
    pub active_dispatch_chain_depth: u8,
    /// Active Play-mode incremental paint ops applied after GPU deformation (cleared on `stop_play`).
    pub play_paint_ops: Vec<PlayContactPaintOp>,
    /// Dirty flag set when new Play paint ops were appended or `rest_to_live_copy` needs replay.
    pub play_paint_dirty: bool,
    /// Diagnostic counter for `GameplayCue` emissions routed from Contact rules.
    pub gameplay_cues_dispatched: u64,
    /// Diagnostic counter for `PersistentPaint` hits applied incrementally in Play mode.
    pub persistent_paints_applied: u64,
}

impl Default for ContactRuntime {
    fn default() -> Self {
        Self {
            // Blank projects start clean (zero hardcoded gameplay audio/VFX rules).
            // Projects opt in via `splax.project.ron` (`vfx.contact_matrix` or `vfx.use_starter_contact_matrix`).
            registry: ContactMatrixRegistry::new_empty(),
            custom_providers: Vec::new(),
            pending_script_events: Vec::new(),
            active_dispatch_chain_depth: 0,
            play_paint_ops: Vec::new(),
            play_paint_dirty: false,
            gameplay_cues_dispatched: 0,
            persistent_paints_applied: 0,
        }
    }
}

impl ContactRuntime {
    /// Reset Play-only runtime layers, cooldowns, deferred script events, and Play paint state.
    pub fn reset_runtime(&mut self) {
        self.registry.reset_runtime();
        self.pending_script_events.clear();
        self.active_dispatch_chain_depth = 0;
        self.play_paint_ops.clear();
        self.play_paint_dirty = false;
    }

    pub fn register_surface_provider(&mut self, provider: Arc<dyn SurfaceProvider>) {
        self.custom_providers.push(provider);
    }
}

/// Unified physical surface material resolver across the ECS world (zero `Vec::collect()+sort()`!):
/// `CustomProvider` -> `EnvironmentFieldComp (frost/moisture/oil)` -> `SurfaceMaterialComp`
/// -> `DestructibleVoxelComp` -> `PixelMaterialComp (explicit surface_material or optional data-driven metallic fallback)`
/// -> `TerrainComp (water / BiomeLayer)` -> `"stone"`.
///
/// Selects the deterministic minimum `EntityId` when multiple chemistry fields or terrains exist.
pub fn resolve_world_surface_material_detailed(
    world: &GameWorld,
    custom_providers: &[Arc<dyn SurfaceProvider>],
    entity_opt: Option<EntityId>,
    world_pos: Vec3,
) -> SurfaceQueryResult {
    resolve_world_surface_material_with_fallback(world, custom_providers, entity_opt, world_pos, None)
}

/// Variant of `resolve_world_surface_material_detailed` accepting an optional data-driven
/// `(metallic_threshold, surface_name)` fallback configured by the active `ContactMatrixRegistry`.
pub fn resolve_world_surface_material_with_fallback(
    world: &GameWorld,
    custom_providers: &[Arc<dyn SurfaceProvider>],
    entity_opt: Option<EntityId>,
    world_pos: Vec3,
    metallic_fallback: Option<(f32, &str)>,
) -> SurfaceQueryResult {
    // 0. Custom pluggable SurfaceProviders
    for prov in custom_providers {
        if let Some(mat) = prov.resolve_surface(world_pos.to_array(), entity_opt.map(|e| e.0)) {
            let trimmed = mat.trim();
            if !trimmed.is_empty() {
                return SurfaceQueryResult {
                    material: trimmed.to_ascii_lowercase(),
                    source: SurfaceSource::CustomProvider,
                };
            }
        }
    }

    // 1. Dynamic Chemistry surface coating override (ice/water/oil) — single-pass min EntityId (no Vec alloc!)
    {
        let mut best_chem: Option<(u64, &'static str)> = None;
        for (_, (&id, &eff, ef)) in world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &EnvironmentFieldComp)>()
            .iter()
        {
            if !eff.0 {
                continue;
            }
            if best_chem.is_some_and(|(best_id, _)| id.0 >= best_id) {
                continue;
            }
            if let Some(ref grid) = ef.runtime_grid {
                let sample = grid.sample_world(world_pos.x, world_pos.z);
                let mat_opt = if sample.cell.frost > 0.35 {
                    Some("ice")
                } else if sample.cell.moisture > 0.45 {
                    Some("water")
                } else if sample.cell.oil > 0.35 {
                    Some("oil")
                } else {
                    None
                };
                if let Some(m) = mat_opt {
                    best_chem = Some((id.0, m));
                }
            }
        }
        if let Some((_, m)) = best_chem {
            return SurfaceQueryResult {
                material: m.to_string(),
                source: SurfaceSource::ChemistryField,
            };
        }
    }

    // 2. Explicit entity-level SurfaceMaterialComp / DestructibleVoxelComp / PixelMaterialComp
    if let Some(eid) = entity_opt {
        if let Some(e) = world.hecs_entity(eid) {
            if let Ok(sm) = world.ecs.get::<&SurfaceMaterialComp>(e) {
                let s = sm.material.trim();
                if !s.is_empty() {
                    return SurfaceQueryResult {
                        material: s.to_ascii_lowercase(),
                        source: SurfaceSource::SurfaceMaterialComp,
                    };
                }
            }
            if let Ok(dv) = world.ecs.get::<&DestructibleVoxelComp>(e) {
                let global = world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                let local = global.inverse().transform_point3(world_pos);
                let vol = dv.volume_cow();
                if let Some([vx, vy, vz]) = vol.local_to_voxel(local) {
                    let mat_kind = vol.get(vx, vy, vz);
                    if mat_kind.is_solid() {
                        return SurfaceQueryResult {
                            material: format!("{mat_kind:?}").to_ascii_lowercase(),
                            source: SurfaceSource::DestructibleVoxel,
                        };
                    }
                }
            }
            if let Ok(pm) = world.ecs.get::<&PixelMaterialComp>(e) {
                if let Some(ref s) = pm.surface_material {
                    if !s.trim().is_empty() {
                        return SurfaceQueryResult {
                            material: s.trim().to_ascii_lowercase(),
                            source: SurfaceSource::PixelMaterial,
                        };
                    }
                }
                if let Some((thr, surf)) = metallic_fallback {
                    if pm.metallic >= thr {
                        return SurfaceQueryResult {
                            material: surf.to_string(),
                            source: SurfaceSource::PixelMaterial,
                        };
                    }
                }
            }
        }
    }

    // 3. Terrain water / biome surface fallback — single-pass min EntityId (no Vec alloc!)
    {
        let mut best_terrain: Option<(u64, String)> = None;
        for (_, (&id, &eff, &gt, tc)) in world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp)>()
            .iter()
        {
            if !eff.0 {
                continue;
            }
            if best_terrain.as_ref().is_some_and(|(best_id, _)| id.0 >= *best_id) {
                continue;
            }
            let sample = tc.sample_world(gt.0, world_pos.x, world_pos.z);
            if sample.is_underwater {
                best_terrain = Some((id.0, "water".into()));
            } else if let Some(layer) = tc.effective_biomes_slice().get(sample.biome_id as usize) {
                best_terrain = Some((id.0, layer.effective_surface_material().into()));
            }
        }
        if let Some((_, m)) = best_terrain {
            return SurfaceQueryResult {
                material: m,
                source: SurfaceSource::TerrainBiome,
            };
        }
    }

    SurfaceQueryResult::default()
}

/// Convenience wrapper returning only the canonical lowercase surface material name.
pub fn resolve_world_surface_material(
    world: &GameWorld,
    entity_opt: Option<EntityId>,
    world_pos: Vec3,
) -> String {
    resolve_world_surface_material_detailed(world, &[], entity_opt, world_pos).material
}

impl EngineHost {
    /// Load (or reload) the project contact matrix configuration declared in `splax.project.ron`:
    /// - When `vfx.contact_matrix` is `Some(uri)`, reads and parses the file FIRST before mutating
    ///   any mounted layer so a same-project reload failure never drops the previous valid `project`
    ///   or `engine_default` layer (N04).
    /// - Switching projects (`apply_project_context`) calls `clear_all_layers()` beforehand so a
    ///   missing or broken matrix in Project B still starts clean with zero rules from Project A (H06).
    pub fn load_project_contact_matrix(&mut self) -> Result<usize, String> {
        let parsed_project_asset = if let Some(ref mat_uri) =
            self.project.manifest.vfx.contact_matrix.clone()
        {
            let src = self
                .project
                .vfs
                .read_res_string(mat_uri)
                .map_err(|e| format!("Failed to read contact matrix '{mat_uri}': {e}"))?;
            let asset = ContactMatrixAsset::from_ron(&src)
                .map_err(|e| format!("Failed to parse contact matrix '{mat_uri}': {e}"))?;
            Some(asset)
        } else {
            None
        };

        if self.project.manifest.vfx.use_starter_contact_matrix {
            self.contacts.registry.mount_layer(
                LAYER_ENGINE_DEFAULT,
                PRIORITY_ENGINE_DEFAULT,
                false,
                ContactMatrixAsset::default_gameplay_matrix(),
            );
        } else {
            self.contacts.registry.unmount_layer(LAYER_ENGINE_DEFAULT);
        }

        if let Some(asset) = parsed_project_asset {
            self.contacts
                .registry
                .mount_layer(LAYER_PROJECT, PRIORITY_PROJECT, false, asset);
        } else {
            self.contacts.registry.unmount_layer(LAYER_PROJECT);
        }
        Ok(self.contacts.registry.total_active_rules())
    }

    /// Resolve the physical surface material at `world_pos` (and optional `entity`) in the active world.
    pub fn resolve_surface_at(
        &self,
        world_pos: Vec3,
        entity: Option<EntityId>,
    ) -> SurfaceQueryResult {
        resolve_world_surface_material_with_fallback(
            self.active_world(),
            &self.contacts.custom_providers,
            entity,
            world_pos,
            self.contacts.registry.metallic_fallback(),
        )
    }

    /// Pure read-only preview of how a `ContactEvent` would resolve against the active matrix stack.
    /// Does not trigger side effects or mutate cooldowns.
    pub fn preview_contact(&self, mut ev: ContactEvent) -> Option<ContactResponsePlan> {
        let pos = Vec3::from(ev.pos);
        let normal = Vec3::from(ev.normal).normalize_or_zero();
        let normal = if normal.length_squared() > 1e-5 {
            normal
        } else {
            Vec3::Y
        };
        if ev.surface_a.trim().is_empty() {
            ev.surface_a = self
                .resolve_surface_at(pos, ev.entity_a.map(EntityId))
                .material;
        }
        if ev.surface_b.trim().is_empty() {
            ev.surface_b = self
                .resolve_surface_at(pos - normal * 0.08, ev.entity_b.map(EntityId))
                .material;
        }
        self.contacts.registry.resolve(&ev)
    }

    pub fn mount_contact_matrix_layer(
        &mut self,
        layer_id: impl Into<String>,
        priority: i32,
        is_runtime: bool,
        asset: ContactMatrixAsset,
    ) {
        self.contacts
            .registry
            .mount_layer(layer_id, priority, is_runtime, asset);
    }

    pub fn unmount_contact_matrix_layer(&mut self, layer_id: &str) -> bool {
        self.contacts.registry.unmount_layer(layer_id)
    }

    pub fn upsert_contact_rule(
        &mut self,
        layer_id: impl Into<String>,
        priority: i32,
        is_runtime: bool,
        rule: ContactRule,
    ) {
        self.contacts
            .registry
            .upsert_rule(layer_id, priority, is_runtime, rule);
    }

    pub fn register_surface_parent(
        &mut self,
        layer_id: impl Into<String>,
        priority: i32,
        is_runtime: bool,
        child: impl Into<String>,
        parent: impl Into<String>,
    ) {
        self.contacts
            .registry
            .set_surface_parent(layer_id, priority, is_runtime, child, parent);
    }

    /// Resolve and dispatch a `ContactEvent` strictly against the provided `world` and `sim_time`.
    /// Passing `&mut GameWorld` explicitly prevents `play_world.take()` Edit-world fallback bugs.
    /// Any matched `gameplay_cue` is pushed ONCE into `cues_out` so the caller routes it cleanly.
    pub fn dispatch_contact_event_in_world(
        &mut self,
        world: &mut GameWorld,
        sim_time: f32,
        mut ev: ContactEvent,
        chain_depth: u8,
        cues_out: &mut Vec<GameplayCueEvent>,
    ) -> Option<ContactResponsePlan> {
        self.vfx_stats.contacts_received = self.vfx_stats.contacts_received.saturating_add(1);
        let pos = Vec3::from(ev.pos);
        let normal = Vec3::from(ev.normal).normalize_or_zero();
        let normal = if normal.length_squared() > 1e-5 {
            normal
        } else {
            Vec3::Y
        };

        // Auto-resolve omitted surface tags strictly from the explicit target `world`!
        let metallic_fb = self
            .contacts
            .registry
            .metallic_fallback()
            .map(|(thr, surf)| (thr, surf.to_string()));
        let metallic_fb_ref = metallic_fb.as_ref().map(|(thr, s)| (*thr, s.as_str()));
        if ev.surface_a.trim().is_empty() {
            ev.surface_a = resolve_world_surface_material_with_fallback(
                world,
                &self.contacts.custom_providers,
                ev.entity_a.map(EntityId),
                pos,
                metallic_fb_ref,
            )
            .material;
        }
        if ev.surface_b.trim().is_empty() {
            ev.surface_b = resolve_world_surface_material_with_fallback(
                world,
                &self.contacts.custom_providers,
                ev.entity_b.map(EntityId),
                pos - normal * 0.08,
                metallic_fb_ref,
            )
            .material;
        }

        let plan = self.contacts.registry.resolve(&ev)?;
        if !self
            .contacts
            .registry
            .check_and_record_cooldown(&plan, &ev, sim_time)
        {
            return None;
        }
        self.vfx_stats.contacts_matched = self.vfx_stats.contacts_matched.saturating_add(1);

        // 1. VFX Recipe / System
        if let Some(ref recipe_uri) = plan.vfx_recipe {
            if self.vfx.resolve_system(recipe_uri).is_none()
                && self.vfx.resolve_recipe(recipe_uri).is_none()
            {
                self.load_vfx_recipe_from_vfs(recipe_uri);
            }
            let scale = (0.75 + 0.45 * plan.intensity).clamp(0.4, 2.5);
            let spawned = if self.vfx.resolve_system(recipe_uri).is_some() {
                self.vfx
                    .spawn_system(recipe_uri, None, pos + normal * 0.02, normal, scale)
            } else {
                self.vfx
                    .spawn_recipe(recipe_uri, None, pos + normal * 0.02, normal, scale)
            };
            if spawned.is_some() {
                self.vfx_stats.recipes_spawned = self.vfx_stats.recipes_spawned.saturating_add(1);
                self.vfx_stats.last_vfx_recipe = Some(recipe_uri.clone());
            }
        }

        // 2. 3-Tier Contact Mark
        if let Some(ref mark) = plan.contact_mark {
            match mark.tier {
                ContactMarkTier::TerrainTrail => {
                    let ch = match mark.trail_channel {
                        TrailChannelSpec::Print => TrailChannel::Print,
                        TrailChannelSpec::Press => TrailChannel::Press,
                        TrailChannelSpec::Ripple => TrailChannel::Ripple,
                        TrailChannelSpec::Auto => {
                            match self.contacts.registry.resolve_trail_channel(&plan.surface_b) {
                                TrailChannelSpec::Press => TrailChannel::Press,
                                TrailChannelSpec::Ripple => TrailChannel::Ripple,
                                TrailChannelSpec::Print | TrailChannelSpec::Auto => {
                                    TrailChannel::Print
                                }
                            }
                        }
                    };
                    for (_, tc) in world.ecs.query_mut::<&mut TerrainComp>() {
                        tc.add_trail_contact(engine_terrain::TerrainTrailContact {
                            pos_xz: [pos.x, pos.z],
                            radius: mark.radius,
                            strength: plan.intensity.clamp(0.25, 1.5),
                            channel: ch,
                            age: 0.0,
                            duration: mark.ttl_sec.clamp(0.5, 15.0),
                        });
                    }
                    self.vfx_stats.marks_placed = self.vfx_stats.marks_placed.saturating_add(1);
                }
                ContactMarkTier::TransientSplat => {
                    self.vfx.spawn_contact_mark(pos, normal, mark, plan.intensity);
                    self.vfx_stats.marks_placed = self.vfx_stats.marks_placed.saturating_add(1);
                }
                ContactMarkTier::PersistentPaint => {
                    // Only apply incremental Play paint if target entity already owns SplatPaintLayerComp
                    // and has an active GPU instance slice (NEVER auto-create layers, NEVER rebuild GPU world,
                    // NEVER write into immutable Edit `rest_splats_buf`). Otherwise fall back to TransientSplat.
                    let mut painted = false;
                    if self.mode.is_playing() {
                        if let Some(eid_raw) = ev.entity_b {
                            let eid = EntityId(eid_raw);
                            if self.entity_to_instance.contains_key(&eid) {
                                if let Some(he) = world.hecs_entity(eid) {
                                    let has_layer =
                                        world.ecs.get::<&SplatPaintLayerComp>(he).is_ok();
                                    if has_layer {
                                        let global = world
                                            .ecs
                                            .get::<&GlobalTransform>(he)
                                            .map(|g| g.0)
                                            .unwrap_or(Mat4::IDENTITY);
                                        let inv = if global.determinant().abs() > 1e-8 {
                                            global.inverse()
                                        } else {
                                            Mat4::IDENTITY
                                        };
                                        let local_pos = inv.transform_point3(pos);
                                        let local_nrm =
                                            inv.transform_vector3(normal).normalize_or_zero();
                                        let local_nrm = if local_nrm.length_squared() > 1e-5 {
                                            local_nrm
                                        } else {
                                            Vec3::Y
                                        };
                                        let rad = (mark.radius * (0.7 + 0.45 * plan.intensity))
                                            .clamp(0.04, 4.0);
                                        if let Ok(mut layer) =
                                            world.ecs.get::<&mut SplatPaintLayerComp>(he)
                                        {
                                            layer.ops.push(PaintOp::Stroke {
                                                dabs: vec![PaintDab {
                                                    pos: local_pos.to_array(),
                                                    normal: local_nrm.to_array(),
                                                    radius: rad,
                                                }],
                                                style: PaintStrokeStyle {
                                                    color: mark.color,
                                                    opacity: 1.0,
                                                    hardness: 0.85,
                                                    ..Default::default()
                                                },
                                            });
                                        }
                                        self.contacts.play_paint_ops.push(PlayContactPaintOp {
                                            entity: eid,
                                            local_pos: local_pos.to_array(),
                                            local_normal: local_nrm.to_array(),
                                            radius: rad,
                                            color: mark.color,
                                        });
                                        self.contacts.play_paint_dirty = true;
                                        self.contacts.persistent_paints_applied = self
                                            .contacts
                                            .persistent_paints_applied
                                            .saturating_add(1);
                                        self.vfx_stats.marks_placed =
                                            self.vfx_stats.marks_placed.saturating_add(1);
                                        painted = true;
                                    }
                                }
                            }
                        }
                    }
                    if !painted {
                        self.vfx.spawn_contact_mark(pos, normal, mark, plan.intensity);
                        self.vfx_stats.marks_placed = self.vfx_stats.marks_placed.saturating_add(1);
                    }
                }
            }
        }

        // 3. Wwise / Native Audio Switch + Event
        if let Some(ref audio_ev) = plan.audio_event {
            let emitter_id = ev.entity_a.or(ev.entity_b).unwrap_or(0);
            if !plan.surface_switch_group.is_empty() {
                let _ = self.audio.set_switch(
                    &plan.surface_switch_group,
                    &plan.surface_switch_state,
                    emitter_id,
                );
                self.vfx_stats.last_surface_switch = Some((
                    plan.surface_switch_group.clone(),
                    plan.surface_switch_state.clone(),
                ));
            }
            let spatial = engine_audio::VoiceSpatialParams {
                is_3d: true,
                transform: engine_audio::AudioTransform3D {
                    pos: ev.pos,
                    ..Default::default()
                },
                ..Default::default()
            };
            let _ = self
                .audio
                .post_event(audio_ev, Some(emitter_id), Some(spatial));
            self.vfx_stats.audio_events_dispatched =
                self.vfx_stats.audio_events_dispatched.saturating_add(1);
            self.vfx_stats.last_audio_event = Some(audio_ev.clone());
        }

        // 4. Dual-Motor Gamepad Rumble
        if let Some(rumble) = plan.rumble {
            let pidx = ev.player_index.unwrap_or(0);
            self.enhanced_input
                .play_rumble(pidx, rumble[0], rumble[1], rumble[2]);
            self.vfx_stats.rumbles_dispatched = self.vfx_stats.rumbles_dispatched.saturating_add(1);
        }

        // 5. GameplayCue (pushed ONCE into `cues_out` for single-pass routing by caller)
        if let Some(ref cue_tag) = plan.gameplay_cue {
            if !cue_tag.trim().is_empty() {
                let cue = GameplayCueEvent {
                    cue_tag: GameplayTag::new(cue_tag),
                    op: GameplayCueOp::Executed,
                    source_entity: ev.entity_a.unwrap_or(0),
                    target_entity: ev.entity_b.or(ev.entity_a).unwrap_or(0),
                    magnitude: plan.intensity,
                    position: Some(ev.pos),
                    payload: serde_json::json!({
                        "surface_a": plan.surface_a,
                        "surface_b": plan.surface_b,
                        "kind": plan.kind.as_str(),
                        "layer": plan.matched_layer,
                        "custom_params": plan.custom_params,
                        "tags": plan.tags,
                    }),
                };
                cues_out.push(cue);
                self.contacts.gameplay_cues_dispatched =
                    self.contacts.gameplay_cues_dispatched.saturating_add(1);
            }
        }

        // 6. Non-reentrant `contact.dispatched` script event (queued for next tick with recursion cap)
        if self.mode.is_playing()
            && chain_depth < MAX_CONTACT_CHAIN_DEPTH
            && self.contacts.pending_script_events.len() < MAX_CONTACT_EVENTS_PER_TICK
        {
            let target_e = ev.entity_a.or(ev.entity_b).unwrap_or(0);
            let ge = GameplayEvent {
                tag: GameplayTag::new("contact.dispatched"),
                instigator: ev.entity_a.unwrap_or(0),
                target: target_e,
                magnitude: plan.intensity,
                payload: serde_json::json!({
                    "pos": ev.pos,
                    "normal": ev.normal,
                    "surface_a": plan.surface_a,
                    "surface_b": plan.surface_b,
                    "kind": plan.kind.as_str(),
                    "intensity": plan.intensity,
                    "layer": plan.matched_layer,
                    "entity_a": ev.entity_a,
                    "entity_b": ev.entity_b,
                    "custom_params": plan.custom_params,
                    "tags": plan.tags,
                    "chain_depth": chain_depth,
                }),
            };
            self.contacts
                .pending_script_events
                .push(PendingContactScriptEvent {
                    chain_depth: chain_depth.saturating_add(1),
                    event: ge,
                });
        }

        Some(plan)
    }

    /// Execute deferred `ScriptContactAction`s in strict FIFO order against the explicit `world` & `sim_time`.
    pub fn apply_script_contact_actions_in_world(
        &mut self,
        world: &mut GameWorld,
        sim_time: f32,
        actions: &[crate::script_shim::ScriptContactAction],
        cues_out: &mut Vec<GameplayCueEvent>,
    ) {
        use crate::script_shim::ScriptContactAction;
        for act in actions {
            match act {
                ScriptContactAction::Emit { event, chain_depth } => {
                    let eff_depth = (*chain_depth).max(self.contacts.active_dispatch_chain_depth);
                    let _ = self.dispatch_contact_event_in_world(
                        world,
                        sim_time,
                        event.clone(),
                        eff_depth,
                        cues_out,
                    );
                }
                ScriptContactAction::MountMatrixUri {
                    layer,
                    uri,
                    priority,
                } => match self.project.vfs.read_res_string(uri) {
                    Ok(src) => match ContactMatrixAsset::from_ron(&src) {
                        Ok(asset) => {
                            if let Err(err) = self.contacts.registry.try_mount_runtime_layer(
                                layer,
                                *priority,
                                asset,
                            ) {
                                log::warn!("[contact] {err}");
                            }
                        }
                        Err(e) => {
                            log::warn!("[contact] Failed to parse matrix '{uri}': {e}");
                        }
                    },
                    Err(e) => {
                        log::warn!("[contact] Failed to read matrix '{uri}': {e}");
                    }
                },
                ScriptContactAction::MountMatrixAsset {
                    layer,
                    asset,
                    priority,
                } => {
                    if let Err(err) = self.contacts.registry.try_mount_runtime_layer(
                        layer,
                        *priority,
                        asset.clone(),
                    ) {
                        log::warn!("[contact] {err}");
                    }
                }
                ScriptContactAction::UnmountMatrix { layer } => {
                    if let Err(err) = self.contacts.registry.try_unmount_runtime_layer(layer) {
                        log::warn!("[contact] {err}");
                    }
                }
                ScriptContactAction::SetRule {
                    layer,
                    rule,
                    priority,
                } => {
                    let eff_layer = if layer.trim().is_empty() {
                        LAYER_RUNTIME
                    } else {
                        layer.as_str()
                    };
                    let eff_prio = if *priority == 0 && eff_layer == LAYER_RUNTIME {
                        PRIORITY_RUNTIME
                    } else {
                        *priority
                    };
                    if let Err(err) = self.contacts.registry.try_upsert_runtime_rule(
                        eff_layer,
                        eff_prio,
                        rule.clone(),
                    ) {
                        log::warn!("[contact] {err}");
                    }
                }
                ScriptContactAction::SetSurfaceParent {
                    layer,
                    child,
                    parent,
                    priority,
                } => {
                    let eff_layer = if layer.trim().is_empty() {
                        LAYER_RUNTIME
                    } else {
                        layer.as_str()
                    };
                    let eff_prio = if *priority == 0 && eff_layer == LAYER_RUNTIME {
                        PRIORITY_RUNTIME
                    } else {
                        *priority
                    };
                    if let Err(err) = self.contacts.registry.try_set_runtime_surface_parent(
                        eff_layer,
                        eff_prio,
                        child.clone(),
                        parent.clone(),
                    ) {
                        log::warn!("[contact] {err}");
                    }
                }
            }
        }
        self.contacts.active_dispatch_chain_depth = 0;
    }

    /// Route `GameplayCueEvent`s produced by `ContactRuntime` to Luau cue handlers (`on_cue`)
    /// exactly once, and forward them either to `audio_cues_out` (when the caller already runs
    /// `dispatch_gameplay_cue_audio` on `out.cues`) or directly to `dispatch_gameplay_cue_audio`.
    pub(crate) fn route_contact_gameplay_cues_in_world(
        &mut self,
        world: &mut GameWorld,
        sim_time: f32,
        contact_cues: Vec<GameplayCueEvent>,
        mut audio_cues_out: Option<&mut Vec<GameplayCueEvent>>,
    ) {
        if contact_cues.is_empty() {
            return;
        }
        let _cue_probe_guard = self.publish_probe_snapshot_for_world(world);
        for cue in contact_cues {
            let _ = self.scripts.dispatch_gameplay_cue(world, cue.clone(), sim_time);
            if let Some(ref mut dst) = audio_cues_out {
                dst.push(cue);
            } else {
                crate::audio::dispatch_gameplay_cue_audio(
                    world,
                    &mut self.audio,
                    &cue,
                    &self.project.manifest.audio.cue_routing,
                );
            }
        }
        drop(_cue_probe_guard);
        self.scripts.clear_spring_arm_probe_provider();
    }

    /// Public entry point for RPC / external callers: dispatches against `play_world` if playing
    /// (else `state.world`) and routes any resulting `GameplayCueEvent` exactly once.
    pub fn dispatch_contact_event(&mut self, ev: ContactEvent) -> Option<ContactResponsePlan> {
        let sim_time = self.clock.sim_time as f32;
        let mut cues = Vec::new();
        let plan = if let Some(mut pw) = self.play_world.take() {
            let p = self.dispatch_contact_event_in_world(&mut pw, sim_time, ev, 0, &mut cues);
            self.route_contact_gameplay_cues_in_world(&mut pw, sim_time, cues, None);
            self.play_world = Some(pw);
            p
        } else {
            let mut tmp = std::mem::take(&mut self.state.world);
            let p = self.dispatch_contact_event_in_world(&mut tmp, sim_time, ev, 0, &mut cues);
            self.route_contact_gameplay_cues_in_world(&mut tmp, sim_time, cues, None);
            self.state.world = tmp;
            p
        };
        plan
    }

    /// Drain deferred `contact.dispatched` events into Luau scripts at the start of the next tick.
    pub(crate) fn drain_pending_contact_script_events(&mut self) {
        self.contacts.active_dispatch_chain_depth = 0;
        if self.contacts.pending_script_events.is_empty() {
            return;
        }
        let queued = std::mem::take(&mut self.contacts.pending_script_events);
        let mut max_depth = 0u8;
        for item in queued {
            max_depth = max_depth.max(item.chain_depth);
            self.scripts.send_gameplay_event(item.event);
        }
        self.contacts.active_dispatch_chain_depth = max_depth;
    }
}
