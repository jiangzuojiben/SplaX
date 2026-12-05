//! Runtime VFX Recipes, Dual-Track Ribbon Trails & Multi-Modal Material Contact Dispatcher.
//! Connects `engine-vfx` to `GpuSplatPool` Live Overlay, `AudioEngine`, `EnhancedInputEngine` rumble,
//! `GpuTerrainTrails`, and `SplatPaintLayerComp`.

use crate::host::EngineHost;
use engine_chemistry::EnvironmentFieldComp;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{EntityId, GlobalTransform, Transform};
use engine_ecs::world::GameWorld;
use engine_scene::spatial::eval_world_sdf;
use engine_splat::PixelMaterialComp;
use engine_terrain::{TerrainComp, TrailChannel};
use engine_vfx::{
    ContactEvent, ContactMarkTier, ContactMatrixAsset, ContactResponsePlan, RibbonTrailComp,
    SurfaceMaterialComp, VfxEmitterComp, VfxRecipeAsset,
};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Observable runtime counters for OpenRPC `engine.contact_inspect` & automated tests.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VfxDispatchStats {
    pub recipes_spawned: u64,
    pub contacts_received: u64,
    pub contacts_matched: u64,
    pub marks_placed: u64,
    pub audio_events_dispatched: u64,
    pub rumbles_dispatched: u64,
    pub last_surface_switch: Option<(String, String)>,
    pub last_audio_event: Option<String>,
    pub last_vfx_recipe: Option<String>,
}

/// Unified physical surface material resolver across the entire ECS world:
/// `EnvironmentFieldComp (frost/moisture/oil)` -> `SurfaceMaterialComp` -> `DestructibleVoxelComp`
/// -> `TerrainComp (water / BiomeLayer)` -> `PixelMaterialComp.surface_material` -> `"stone"`.
pub fn resolve_world_surface_material(
    world: &GameWorld,
    entity_opt: Option<EntityId>,
    world_pos: Vec3,
) -> String {
    // 1. Dynamic Chemistry surface coating override (ice/water/oil)
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(ef) = world.ecs.get::<&EnvironmentFieldComp>(e) {
            if let Some(ref grid) = ef.runtime_grid {
                let sample = grid.sample_world(world_pos.x, world_pos.z);
                if sample.cell.frost > 0.35 {
                    return "ice".into();
                }
                if sample.cell.moisture > 0.45 {
                    return "water".into();
                }
                if sample.cell.oil > 0.35 {
                    return "oil".into();
                }
            }
        }
    }

    // 2. Explicit entity-level SurfaceMaterialComp / DestructibleVoxelComp / PixelMaterialComp
    if let Some(eid) = entity_opt {
        if let Some(e) = world.hecs_entity(eid) {
            if let Ok(sm) = world.ecs.get::<&SurfaceMaterialComp>(e) {
                let s = sm.material.trim();
                if !s.is_empty() {
                    return s.to_ascii_lowercase();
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
                        return format!("{mat_kind:?}").to_ascii_lowercase();
                    }
                }
            }
            if let Ok(pm) = world.ecs.get::<&PixelMaterialComp>(e) {
                if let Some(ref s) = pm.surface_material {
                    if !s.trim().is_empty() {
                        return s.trim().to_ascii_lowercase();
                    }
                }
                if pm.metallic >= 0.65 {
                    return "metal".into();
                }
            }
        }
    }

    // 3. Terrain water / biome surface fallback
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(tc) = world.ecs.get::<&TerrainComp>(e) {
            let global = world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            let sample = tc.sample_world(global, world_pos.x, world_pos.z);
            if sample.is_underwater {
                return "water".into();
            }
            if let Some(layer) = tc.biomes.get(sample.biome_id as usize) {
                return layer.effective_surface_material().into();
            }
        }
    }

    "stone".into()
}

impl EngineHost {
    /// Load `.contacts.ron` and preload `.vfx.ron` recipes declared in `splax.project.ron`.
    pub fn load_project_vfx_assets(&mut self) {
        self.vfx.max_particles = self.project.manifest.vfx.max_particles.clamp(256, 32_768) as usize;
        self.vfx.max_contact_marks =
            self.project.manifest.vfx.max_contact_marks.clamp(32, 4096) as usize;

        if let Some(ref mat_uri) = self.project.manifest.vfx.contact_matrix {
            match self.project.vfs.read_res_string(mat_uri) {
                Ok(src) => match ContactMatrixAsset::from_ron(&src) {
                    Ok(asset) => self.vfx.contact_matrix = asset,
                    Err(e) => log::warn!("[vfx] Failed to parse contact matrix '{mat_uri}': {e}"),
                },
                Err(e) => log::warn!("[vfx] Failed to read contact matrix '{mat_uri}': {e}"),
            }
        }

        let preload = self.project.manifest.vfx.preload_recipes.clone();
        for uri in preload {
            self.load_vfx_recipe_from_vfs(&uri);
        }
    }

    pub fn load_vfx_recipe_from_vfs(&mut self, uri: &str) -> bool {
        if let Ok(src) = self.project.vfs.read_res_string(uri) {
            if let Ok(rec) = VfxRecipeAsset::from_ron(&src) {
                self.vfx.register_recipe(uri.to_string(), rec);
                return true;
            }
        }
        false
    }

    /// Resolve a `ContactEvent` against `.contacts.ron` and automatically dispatch all 5 feedback modalities:
    /// VFX Recipe + 3-Tier Contact Mark + Wwise Surface Switch/Audio + Gamepad Rumble + GameplayCue.
    pub fn dispatch_contact_event(&mut self, mut ev: ContactEvent) -> Option<ContactResponsePlan> {
        self.vfx_stats.contacts_received = self.vfx_stats.contacts_received.saturating_add(1);
        let pos = Vec3::from(ev.pos);
        let normal = Vec3::from(ev.normal).normalize_or_zero();
        let normal = if normal.length_squared() > 1e-5 {
            normal
        } else {
            Vec3::Y
        };

        // Auto-resolve omitted surface tags from ECS world!
        if ev.surface_a.trim().is_empty() {
            ev.surface_a = resolve_world_surface_material(
                self.active_world(),
                ev.entity_a.map(EntityId),
                pos,
            );
        }
        if ev.surface_b.trim().is_empty() {
            ev.surface_b = resolve_world_surface_material(
                self.active_world(),
                ev.entity_b.map(EntityId),
                pos - normal * 0.08,
            );
        }

        let plan = self.vfx.contact_matrix.resolve(&ev)?;
        let rule_cd = self
            .vfx
            .contact_matrix
            .rules
            .get(plan.matched_rule_index)
            .map(|r| r.cooldown_sec)
            .unwrap_or(0.04);
        if !self.vfx.check_and_record_contact_cooldown(
            &plan.surface_a,
            &plan.surface_b,
            plan.kind as u8,
            self.clock.sim_time as f32,
            rule_cd,
        ) {
            return None;
        }
        self.vfx_stats.contacts_matched = self.vfx_stats.contacts_matched.saturating_add(1);

        // 1. VFX Recipe
        if let Some(ref recipe_uri) = plan.vfx_recipe {
            if self.vfx.resolve_recipe(recipe_uri).is_none() {
                self.load_vfx_recipe_from_vfs(recipe_uri);
            }
            let scale = (0.75 + 0.45 * plan.intensity).clamp(0.4, 2.5);
            if self
                .vfx
                .spawn_recipe(recipe_uri, None, pos + normal * 0.02, normal, scale)
                .is_some()
            {
                self.vfx_stats.recipes_spawned = self.vfx_stats.recipes_spawned.saturating_add(1);
                self.vfx_stats.last_vfx_recipe = Some(recipe_uri.clone());
            }
        }

        // 2. 3-Tier Contact Mark
        if let Some(ref mark) = plan.contact_mark {
            match mark.tier {
                ContactMarkTier::TerrainTrail => {
                    let ch = if plan.surface_b == "water" {
                        TrailChannel::Ripple
                    } else if plan.surface_b == "grass" {
                        TrailChannel::Press
                    } else {
                        TrailChannel::Print
                    };
                    if let Some(ref mut pw) = self.play_world {
                        for &tid in pw.entity_ids() {
                            if let Some(te) = pw.hecs_entity(tid) {
                                if let Ok(mut tc) = pw.ecs.get::<&mut TerrainComp>(te) {
                                    tc.add_trail_contact(engine_terrain::TerrainTrailContact {
                                        pos_xz: [pos.x, pos.z],
                                        radius: mark.radius,
                                        strength: plan.intensity.clamp(0.25, 1.5),
                                        channel: ch,
                                        age: 0.0,
                                        duration: mark.ttl_sec.clamp(0.5, 15.0),
                                    });
                                }
                            }
                        }
                    }
                    self.vfx_stats.marks_placed = self.vfx_stats.marks_placed.saturating_add(1);
                }
                ContactMarkTier::TransientSplat | ContactMarkTier::PersistentPaint => {
                    // Always place crisp zero-rebake surface-aligned transient splat mark
                    self.vfx.spawn_contact_mark(pos, normal, mark, plan.intensity);
                    self.vfx_stats.marks_placed = self.vfx_stats.marks_placed.saturating_add(1);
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

        Some(plan)
    }

    pub fn apply_script_vfx_actions(&mut self, actions: &[crate::script_shim::ScriptVfxAction]) {
        use crate::script_shim::ScriptVfxAction;
        for act in actions {
            match act {
                ScriptVfxAction::Spawn {
                    recipe,
                    pos,
                    normal,
                    scale,
                } => {
                    if self.vfx.resolve_recipe(recipe).is_none() {
                        self.load_vfx_recipe_from_vfs(recipe);
                    }
                    if self
                        .vfx
                        .spawn_recipe(recipe, None, Vec3::from(*pos), Vec3::from(*normal), *scale)
                        .is_some()
                    {
                        self.vfx_stats.recipes_spawned =
                            self.vfx_stats.recipes_spawned.saturating_add(1);
                        self.vfx_stats.last_vfx_recipe = Some(recipe.clone());
                    }
                }
                ScriptVfxAction::Stop { handle } => {
                    self.vfx.stop_instance(*handle);
                }
                ScriptVfxAction::SetRibbonEmitting { entity, emitting } => {
                    if let Some(ref mut pw) = self.play_world {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut rib) = pw.ecs.get::<&mut RibbonTrailComp>(e) {
                                rib.emitting = *emitting;
                            }
                        }
                    }
                }
                ScriptVfxAction::EmitContact(ev) => {
                    let _ = self.dispatch_contact_event(ev.clone());
                }
            }
        }
    }

    /// Real-time frame stage (`Animation -> Sequencer/CameraBrain -> VfxRuntime -> Physics -> Render`)
    /// executed by `EngineSchedule::run_gpu_frame_stages` so Studio & Player advance VFX particles,
    /// lightning bolts, micro-debris, and Level Sequencers identically to headless `flush_pending_gpu_state`!
    pub(crate) fn run_cinematics_and_vfx_stage(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        if !self.mode.is_playing() {
            self.pending_vfx_ticks = 0;
            return;
        }
        let ticks = self.pending_vfx_ticks;
        self.pending_vfx_ticks = 0;
        let dt = self.pending_sim_dt;
        if ticks > 0 {
            for _ in 0..ticks {
                self.step_sequencers_and_camera_brain(device, queue, dt);
                self.step_vfx_and_upload_overlay(device, queue, dt);
            }
        } else if !self.vfx.instances.is_empty()
            || self.vfx.particle_count() > 0
            || self.vfx.lightning_bolt_count() > 0
            || self.vfx.contact_mark_count() > 0
        {
            // Keep live overlay synced even on paused/render-only frames after RPC spawns
            self.upload_unified_play_overlay(device, queue);
        }
    }

    /// Step all `VfxEmitterComp`s, `RibbonTrailComp`s (using post-animation `GlobalTransform`),
    /// and `VfxSimulator`, then upload the combined overlay into `GpuSplatPool`.
    pub fn step_vfx_and_upload_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
    ) {
        let sim_time = self.clock.sim_time as f32;
        self.step_living_fx_runtime(dt);

        // 1. Sync entity-attached VfxEmitterComp & record RibbonTrailComp world samples
        if let Some(pw) = self.play_world.take() {
            let ids = pw.entity_ids().to_vec();
            for id in ids {
                if !pw.is_effective_active(id) {
                    continue;
                }
                let Some(e) = pw.hecs_entity(id) else {
                    continue;
                };
                let global = pw
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .or_else(|_| {
                        pw.ecs
                            .get::<&Transform>(e)
                            .map(|t| t.to_mat4())
                    })
                    .unwrap_or(Mat4::IDENTITY);

                // VfxEmitterComp auto-play & pose tracking
                let emitter_sync = pw
                    .ecs
                    .get::<&VfxEmitterComp>(e)
                    .ok()
                    .map(|em| (em.enabled, em.auto_play, em.runtime_handle, em.recipe_uri.clone(), em.inline_recipe.clone(), em.scale, em.local_offset));
                if let Some((enabled, auto_play, handle_opt, uri, inline, scale, off)) = emitter_sync {
                    if enabled {
                        let wpos = global.transform_point3(Vec3::from(off));
                        let wnrm = global.y_axis.truncate().normalize_or_zero();
                        let wnrm = if wnrm.length_squared() > 1e-5 { wnrm } else { Vec3::Y };
                        if let Some(h) = handle_opt {
                            self.vfx.update_instance_pose(h, wpos, wnrm);
                        } else if auto_play {
                            if inline.is_none() && self.vfx.resolve_recipe(&uri).is_none() {
                                self.load_vfx_recipe_from_vfs(&uri);
                            }
                            if let Some(h) = self.vfx.spawn_recipe(&uri, inline, wpos, wnrm, scale) {
                                if let Ok(mut em) = pw.ecs.get::<&mut VfxEmitterComp>(e) {
                                    em.runtime_handle = Some(h);
                                }
                                self.vfx_stats.recipes_spawned =
                                    self.vfx_stats.recipes_spawned.saturating_add(1);
                                self.vfx_stats.last_vfx_recipe = Some(uri);
                            }
                        }
                    }
                }

                // RibbonTrailComp world-space sample recording
                if let Ok(mut rib) = pw.ecs.get::<&mut RibbonTrailComp>(e) {
                    if rib.enabled {
                        let base_w = global.transform_point3(Vec3::from(rib.base_offset_local));
                        let tip_w = global.transform_point3(Vec3::from(rib.tip_offset_local));
                        rib.record_world_sample(base_w, tip_w, sim_time);
                    }
                }
            }

            // 2. Step VfxSimulator with deterministic world SDF collision probe + Unified 3D Wind Field!
            let world_ref = &pw;
            let wind_drag = if self.wind_state.config.enabled {
                self.wind_state.config.vfx_drag_strength
            } else {
                0.0
            };
            let wind_ref = &self.wind_state;
            self.vfx.step_with_wind(
                dt,
                |p| {
                    let res = eval_world_sdf(world_ref, p);
                    if res.distance < 0.25 {
                        let n = Vec3::from(res.normal).normalize_or_zero();
                        let n = if n.length_squared() > 1e-5 { n } else { Vec3::Y };
                        Some((res.distance, n))
                    } else {
                        None
                    }
                },
                |p| {
                    let s = wind_ref.sample_world(p);
                    (s.vel_vec3(), s.turbulence)
                },
                wind_drag,
            );

            self.play_world = Some(pw);
        }

        // 3. Upload unified live overlay (dynamic ECS entities + VFX particles + Ribbons + Contact Marks)
        self.upload_unified_play_overlay(device, queue);
    }

    pub fn upload_unified_play_overlay(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some(ref pw) = self.play_world else {
            return;
        };
        let active_pal = self.state.palettes.get(self.state.selected_palette).cloned();
        let sim_time = self.clock.sim_time as f32;

        // Collect all active RibbonTrailComps
        let mut ribbons_owned: Vec<RibbonTrailComp> = Vec::new();
        for &id in pw.entity_ids() {
            if !pw.is_effective_active(id) {
                continue;
            }
            if let Some(e) = pw.hecs_entity(id) {
                if let Ok(rib) = pw.ecs.get::<&RibbonTrailComp>(e) {
                    if rib.enabled && rib.runtime.samples.len() >= 2 {
                        ribbons_owned.push((*rib).clone());
                    }
                }
            }
        }
        let ribbon_refs: Vec<&RibbonTrailComp> = ribbons_owned.iter().collect();

        // First collect dynamic ECS overlay entities (same logic as sync_play_mpm_live_overlay_fields)
        let res = self.state.bake_resolution.clamp(0.05, 0.35);
        let base_i = self.pool.base_instance_count;
        let base_m = self.pool.base_material_count.max(1) as u16;
        let mut overlay_splats: Vec<engine_splat::types::SplatGpu> = Vec::new();
        let mut overlay_inst_ids: Vec<u32> = Vec::new();
        let mut overlay_instances: Vec<engine_splat::types::GpuInstance> = Vec::new();
        let mut overlay_world_cpu: Vec<engine_splat::types::SplatGpu> = Vec::new();

        for &id in pw.entity_ids() {
            if self.entity_to_instance.contains_key(&id) || !pw.is_effective_active(id) {
                continue;
            }
            let Some((aid, model, ext_mat, is_external)) =
                engine_scene::scene_doc::resolve_entity_local_asset(pw, id, &mut self.state.assets, res)
            else {
                continue;
            };
            let Some(asset) = self.state.assets.get(aid) else {
                continue;
            };
            if asset.splats.is_empty() {
                continue;
            }
            let inst_slot = base_i + overlay_instances.len() as u32;
            let mut inst = engine_splat::types::GpuInstance::from_transform(id.0, model, true);
            if is_external {
                if let Some(ref m) = ext_mat {
                    inst = inst.with_tint_override(m.color, m.opacity, m.tint_override);
                }
            }
            overlay_instances.push(inst);
            let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            for &ls in &asset.splats {
                overlay_splats.push(ls);
                overlay_inst_ids.push(inst_slot);
                overlay_world_cpu.push(if is_identity { ls } else { ls.transformed(model) });
            }
        }

        // Append VFX particles, Ribbon Trails, Tier-2 Transient Contact Marks & Stylized Wind Streaks
        let vfx_inst_base = base_i + overlay_instances.len() as u32;
        let vfx_out = self.vfx.build_overlay_splats_with_wind(
            active_pal.as_ref(),
            base_m,
            vfx_inst_base,
            &ribbon_refs,
            &self.wind_streaks.lines,
            self.wind_state.config.streak_color,
            sim_time,
        );
        overlay_world_cpu.extend_from_slice(&vfx_out.splats);
        overlay_splats.extend(vfx_out.splats);
        overlay_inst_ids.extend(vfx_out.inst_ids);
        overlay_instances.extend(vfx_out.instances);

        if overlay_splats.is_empty() && self.pool.splat_count == self.pool.base_splat_count {
            return;
        }
        self.pool.update_live_overlay_with_materials(
            device,
            queue,
            &overlay_splats,
            &overlay_inst_ids,
            &overlay_instances,
            &vfx_out.materials,
        );
        self.pool_splats_cpu
            .truncate(self.pool.base_splat_count as usize);
        self.pool_splats_cpu.extend_from_slice(&overlay_world_cpu);
    }
}
