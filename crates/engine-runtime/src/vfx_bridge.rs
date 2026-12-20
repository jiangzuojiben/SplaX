//! Runtime VFX Recipes, Dual-Track Ribbon Trails & Multi-Modal Material Contact Dispatcher.
//! Connects `engine-vfx` to `GpuSplatPool` Live Overlay, `AudioEngine`, `EnhancedInputEngine` rumble,
//! `GpuTerrainTrails`, and `SplatPaintLayerComp`.

use crate::host::EngineHost;
use engine_chemistry::EnvironmentFieldComp;
use engine_render_config::render_settings::SortMode;
use engine_curve::SplineSweepComp;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    ClothSheetComp, CsgGroupComp, EffectiveActive, EntityId, GlobalTransform, ParticleVolumeComp,
    SplatAssetRefComp,
};
use engine_ecs::world::GameWorld;
use engine_gpu::vfx_gpu::{GpuVfxEmitterBinding, GpuVfxFrameParams};
use engine_scene::spatial::WorldSpatialCache;
use engine_splat::proc_generators::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, VegetationComp,
};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_splat::types::{GpuInstance, MaterialGpu};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::{TerrainComp, TrailChannel};
use engine_vfx::{
    ContactEvent, ContactMarkTier, ContactMatrixAsset, ContactResponsePlan, EmitterShape,
    RibbonTrailComp, SimTarget, SurfaceMaterialComp, VfxEmitterComp, VfxRecipeAsset,
    VfxRendererDef, VfxShadingMode, VfxSpawnModule, VfxSystemAsset, VfxUpdateModule,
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
    // 1. Dynamic Chemistry surface coating override (ice/water/oil) via sparse hecs query
    {
        let mut chem_q = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &EnvironmentFieldComp)>();
        let mut chems: Vec<(u64, &EnvironmentFieldComp)> = chem_q
            .iter()
            .filter_map(|(_, (&id, &eff, ef))| eff.0.then_some((id.0, ef)))
            .collect();
        chems.sort_unstable_by_key(|&(id, _)| id);
        for (_, ef) in chems {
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

    // 3. Terrain water / biome surface fallback via sparse hecs query
    {
        let mut terrain_q = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp)>();
        let mut terrains: Vec<(u64, Mat4, &TerrainComp)> = terrain_q
            .iter()
            .filter_map(|(_, (&id, &eff, &gt, tc))| eff.0.then_some((id.0, gt.0, tc)))
            .collect();
        terrains.sort_unstable_by_key(|&(id, _, _)| id);
        for (_, global, tc) in terrains {
            let sample = tc.sample_world(global, world_pos.x, world_pos.z);
            if sample.is_underwater {
                return "water".into();
            }
            if let Some(layer) = tc.effective_biomes_slice().get(sample.biome_id as usize) {
                return layer.effective_surface_material().into();
            }
        }
    }

    "stone".into()
}

/// Helper: convert one `VfxSystemAsset` whose emitters run on `SimTarget::GpuCompute`
/// into `GpuVfxEmitterBinding`s + custom `MaterialGpu` entries for zero-copy GPU dispatch.
fn build_gpu_vfx_bindings_for_system(
    entity_id: u32,
    sys: &VfxSystemAsset,
    sim_override: Option<SimTarget>,
    origin: Vec3,
    scale: f32,
    mut splat_cursor: u32,
    base_mat_slot: u16,
    materials: &mut Vec<MaterialGpu>,
) -> Vec<GpuVfxEmitterBinding> {
    let mut out = Vec::new();
    let prewarm_steps = if sys.prewarm_time > 1e-4 {
        (sys.prewarm_time / 0.08).round().clamp(1.0, 32.0) as u32
    } else {
        0
    };
    for (ei, edef) in sys.emitters.iter().enumerate() {
        let target = sim_override.unwrap_or(edef.sim_target);
        if target != SimTarget::GpuCompute {
            continue;
        }
        let mut count = edef.max_particles.clamp(1, 8192);
        for sm in &edef.spawn_modules {
            if let VfxSpawnModule::AmbientVolumeFill { target_count } = sm {
                count = (*target_count).clamp(1, edef.max_particles.max(1)).min(8192);
            }
        }
        let mut half_extents = match edef.shape {
            EmitterShape::Box { half_extents } => half_extents,
            EmitterShape::Sphere { radius, .. } => [radius, radius, radius],
            EmitterShape::Cone { radius, .. } => [radius.max(0.5), radius.max(0.5), radius.max(0.5)],
            EmitterShape::Point | EmitterShape::Spline { .. } => [1.5, 1.0, 1.5],
        };
        let mut edge_fade_frac = 0.16f32;
        let mut box_wrap = false;
        let mut gravity_scale = 0.0f32;
        let mut drag = 0.5f32;
        let mut wind_coupling = 0.8f32;
        let mut curl_strength = 0.35f32;
        let mut curl_freq = 0.75f32;
        let mut twinkle_min = 0.55f32;
        let mut twinkle_hz = 1.6f32;

        for um in &edef.update_modules {
            match um {
                VfxUpdateModule::Gravity { scale: g } => gravity_scale += *g,
                VfxUpdateModule::Drag { linear } => drag = linear.max(0.0),
                VfxUpdateModule::WindField { coupling, .. } => wind_coupling = *coupling,
                VfxUpdateModule::CurlNoiseForce {
                    strength,
                    frequency,
                    ..
                } => {
                    curl_strength = *strength;
                    curl_freq = *frequency;
                }
                VfxUpdateModule::BoxWrapVolume {
                    half_extents: he,
                    edge_fade_frac: ef,
                } => {
                    half_extents = *he;
                    edge_fade_frac = *ef;
                    box_wrap = true;
                }
                VfxUpdateModule::TwinkleAlpha {
                    freq_range,
                    min_brightness,
                } => {
                    twinkle_hz = 0.5 * (freq_range[0] + freq_range[1]);
                    twinkle_min = *min_brightness;
                }
                _ => {}
            }
        }

        let sdef = edef
            .renderers
            .iter()
            .find_map(|r| match r {
                VfxRendererDef::Splat(s) => Some(s),
                _ => None,
            })
            .cloned()
            .unwrap_or_default();

        let mat_slot = base_mat_slot.saturating_add(materials.len() as u16);
        let mat = match sdef.shading {
            VfxShadingMode::OpaqueEmissive | VfxShadingMode::OpaqueUnlit => PixelMaterialComp {
                shading_model: engine_splat::ShadingModel::Unlit,
                emissive_color: sdef.emissive_color,
                emissive_intensity: sdef.emissive_intensity.max(0.0),
                roughness: 0.9,
                ..Default::default()
            }
            .to_gpu(false),
            VfxShadingMode::VolumetricGlow => PixelMaterialComp {
                shading_model: engine_splat::ShadingModel::VolumetricMedia,
                emissive_color: sdef.emissive_color,
                emissive_intensity: sdef.emissive_intensity.max(0.5),
                ..Default::default()
            }
            .to_gpu(false),
            VfxShadingMode::OpaqueLit => PixelMaterialComp::default().to_gpu(false),
        };
        materials.push(mat);

        let c0 = sdef.color_over_life.eval_rgba8(0.5);
        let color_rgb = [
            c0[0] as f32 / 255.0,
            c0[1] as f32 / 255.0,
            c0[2] as f32 / 255.0,
        ];
        let seed_base = entity_id
            .wrapping_mul(2654435761)
            .wrapping_add((ei as u32).wrapping_mul(1013904223))
            .max(1);

        out.push(GpuVfxEmitterBinding {
            origin: origin.to_array(),
            scale: scale.max(0.05),
            half_extents,
            edge_fade_frac,
            lifetime_range: edef.lifetime_range,
            speed_range: edef.speed_range,
            gravity_scale,
            drag,
            wind_coupling,
            curl_strength,
            curl_freq,
            twinkle_min,
            twinkle_hz,
            base_size: sdef.base_size,
            min_world_radius: sdef.min_world_radius,
            color_rgb,
            trail_color: sdef.trail_color,
            box_wrap,
            footprint: sdef.footprint,
            outline_group_id: sdef.outline_group_id,
            material_slot: mat_slot,
            splat_offset: splat_cursor,
            particle_count: count,
            prewarm_steps,
            seed_base,
        });
        splat_cursor = splat_cursor.saturating_add(count);
    }
    out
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
            if let Ok(sys) = VfxSystemAsset::from_ron(&src) {
                self.vfx.register_system(uri.to_string(), sys);
                return true;
            }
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
                        for (_, tc) in pw.ecs.query_mut::<&mut TerrainComp>() {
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
            self.step_edit_preview_vfx_and_upload(device, queue, 1.0 / 60.0);
            return;
        }
        let ticks = self.pending_vfx_ticks;
        self.pending_vfx_ticks = 0;
        let rem_cin = self.pending_cinematics_ticks;
        self.pending_cinematics_ticks = 0;
        let dt = self.pending_sim_dt;
        if ticks > 0 || rem_cin > 0 {
            let max_n = ticks.max(rem_cin);
            for i in 0..max_n {
                if i < rem_cin {
                    self.step_sequencers_and_camera_brain(device, queue, dt);
                }
                if i < ticks {
                    self.step_vfx_cpu_only(dt);
                }
            }
            // Top up remaining sub-tick accumulator tail for camera ledger before render (144Hz/240Hz smooth curve).
            self.reconcile_camera_subframe_tail();
            // Upload unified live overlay ONCE per frame after advancing all fixed ticks
            self.upload_unified_play_overlay(device, queue);
        } else {
            self.reconcile_camera_subframe_tail();
            if !self.vfx.instances.is_empty()
                || !self.vfx.system_instances.is_empty()
                || self.vfx.particle_count() > 0
                || self.vfx.lightning_bolt_count() > 0
                || self.vfx.contact_mark_count() > 0
            {
                // Keep live overlay synced even on paused/render-only frames after RPC spawns
                self.upload_unified_play_overlay(device, queue);
            }
        }
    }

    fn resolve_gpu_vfx_system(
        &mut self,
        uri: &str,
        inline_sys: &Option<VfxSystemAsset>,
        sim_override: Option<SimTarget>,
    ) -> Option<VfxSystemAsset> {
        let sys = if let Some(s) = inline_sys {
            Some(s.clone())
        } else {
            if self.vfx.resolve_system(uri).is_none() && self.vfx.resolve_recipe(uri).is_none() {
                self.load_vfx_recipe_from_vfs(uri);
            }
            self.vfx.resolve_system(uri)
        }?;
        let any_gpu = sys
            .emitters
            .iter()
            .any(|ed| sim_override.unwrap_or(ed.sim_target) == SimTarget::GpuCompute);
        any_gpu.then_some(sys)
    }

    fn dispatch_gpu_vfx_now(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gpu_bindings: &[GpuVfxEmitterBinding],
        dt: f32,
        sim_time: f32,
    ) {
        if gpu_bindings.is_empty() {
            self.gpu_vfx.clear();
            return;
        }
        self.pool.ensure_live_allocated(device, queue);
        self.pool.use_live = true;
        self.gpu_vfx.sync_emitters(device, queue, gpu_bindings);
        let cfg = &self.wind_state.config;
        let params = GpuVfxFrameParams {
            origin_min: self.wind_state.origin_min().to_array(),
            voxel_size: cfg.voxel_size,
            grid_dims: cfg.grid_dims,
            dt: dt.clamp(1.0 / 240.0, 0.05),
            global_direction: cfg.global_direction,
            global_speed: cfg.global_speed,
            sim_time,
            gust_strength: cfg.gust_strength,
            gust_frequency: cfg.gust_frequency,
            gust_wavelength: cfg.gust_wavelength,
        };
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vfx_gpu_sim_dispatch"),
        });
        self.gpu_vfx.dispatch(
            device,
            queue,
            &mut enc,
            &self.pool,
            &self.gpu_wind,
            &params,
        );
        queue.submit(Some(enc.finish()));
    }

    /// Step Edit-mode live preview for ambient `VfxEmitterComp { preview_in_edit: true }` (e.g., 3D floating dust motes).
    pub fn step_edit_preview_vfx_and_upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
    ) {
        let mut any_cpu_preview = false;
        let mut gpu_preview_requests: Vec<(u32, VfxSystemAsset, Option<SimTarget>, Vec3, f32)> =
            Vec::new();
        let mut preview_emitters: Vec<(
            EntityId,
            engine_ecs::hecs::Entity,
            Mat4,
            Option<u64>,
            String,
            Option<VfxRecipeAsset>,
            Option<VfxSystemAsset>,
            Option<SimTarget>,
            f32,
            [f32; 3],
        )> = self
            .state
            .world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &VfxEmitterComp)>()
            .iter()
            .filter_map(|(e, (&id, &eff, &gt, em))| {
                (eff.0 && em.enabled && em.preview_in_edit).then(|| {
                    (
                        id,
                        e,
                        gt.0,
                        em.runtime_handle,
                        em.recipe_uri.clone(),
                        em.inline_recipe.clone(),
                        em.inline_system.clone(),
                        em.sim_target_override,
                        em.scale,
                        em.local_offset,
                    )
                })
            })
            .collect();
        preview_emitters.sort_unstable_by_key(|item| item.0.0);

        for (id, e, global, handle_opt, uri, inline_rec, inline_sys, sim_ov, scale, off) in
            preview_emitters
        {
            let wpos = global.transform_point3(Vec3::from(off));
            let wnrm = global.y_axis.truncate().normalize_or_zero();
            let wnrm = if wnrm.length_squared() > 1e-5 { wnrm } else { Vec3::Y };
            if let Some(gpu_sys) = self.resolve_gpu_vfx_system(&uri, &inline_sys, sim_ov) {
                gpu_preview_requests.push((id.0 as u32, gpu_sys, sim_ov, wpos, scale));
                continue;
            }
            any_cpu_preview = true;
            if let Some(h) = handle_opt {
                self.vfx.update_instance_pose(h, wpos, wnrm);
            } else {
                if inline_sys.is_none()
                    && inline_rec.is_none()
                    && self.vfx.resolve_system(&uri).is_none()
                    && self.vfx.resolve_recipe(&uri).is_none()
                {
                    self.load_vfx_recipe_from_vfs(&uri);
                }
                let spawned = if inline_sys.is_some() || self.vfx.resolve_system(&uri).is_some() {
                    self.vfx.spawn_system(&uri, inline_sys, wpos, wnrm, scale)
                } else {
                    self.vfx.spawn_recipe(&uri, inline_rec, wpos, wnrm, scale)
                };
                if let Some(h) = spawned {
                    if let Ok(mut em) = self.state.world.ecs.get::<&mut VfxEmitterComp>(e) {
                        em.runtime_handle = Some(h);
                    }
                }
            }
        }
        if !any_cpu_preview && gpu_preview_requests.is_empty() {
            self.gpu_vfx.clear();
            return;
        }
        let wind_drag = if self.wind_state.config.enabled {
            self.wind_state.config.vfx_drag_strength
        } else {
            0.5
        };
        if any_cpu_preview {
            let wind_ref = &self.wind_state;
            self.vfx.step_with_wind(
                dt,
                |_| None,
                |p| {
                    let s = wind_ref.sample_world(p);
                    (s.vel_vec3(), s.turbulence)
                },
                wind_drag,
            );
        }

        let active_pal = self.state.palettes.get(self.state.selected_palette);
        let base_i = self.pool.base_instance_count;
        let base_m = self.pool.base_material_count.max(1) as u16;
        let mut vfx_out = self.vfx.build_overlay_splats_with_wind(
            active_pal,
            base_m,
            base_i,
            &[],
            &[],
            self.wind_state.config.streak_color,
            self.elapsed_anim,
        );

        let mut gpu_bindings: Vec<GpuVfxEmitterBinding> = Vec::new();
        if !gpu_preview_requests.is_empty() {
            if vfx_out.instances.is_empty() {
                vfx_out.instances.push(
                    GpuInstance::from_transform(0, Mat4::IDENTITY, true)
                        .with_material_id(base_m as u32, true),
                );
            }
            let gpu_inst_slot = base_i;
            let mut splat_cursor = self.pool.base_splat_count + vfx_out.splats.len() as u32;
            for (eid, sys, sim_ov, wpos, scale) in &gpu_preview_requests {
                let mut bs = build_gpu_vfx_bindings_for_system(
                    *eid,
                    sys,
                    *sim_ov,
                    *wpos,
                    *scale,
                    splat_cursor,
                    base_m,
                    &mut vfx_out.materials,
                );
                for b in &bs {
                    let n = b.particle_count as usize;
                    splat_cursor = splat_cursor.saturating_add(b.particle_count);
                    vfx_out
                        .splats
                        .resize(vfx_out.splats.len() + n, bytemuck::Zeroable::zeroed());
                    vfx_out
                        .inst_ids
                        .resize(vfx_out.inst_ids.len() + n, gpu_inst_slot);
                    vfx_out
                        .motion_deltas
                        .resize(vfx_out.motion_deltas.len() + n, [0.0; 4]);
                }
                gpu_bindings.append(&mut bs);
            }
        }

        if vfx_out.splats.is_empty() && self.pool.splat_count == self.pool.base_splat_count {
            self.gpu_vfx.clear();
            return;
        }
        self.pool.use_live = true;
        self.pool.update_live_overlay_with_materials(
            device,
            queue,
            &vfx_out.splats,
            &vfx_out.inst_ids,
            &vfx_out.instances,
            &vfx_out.materials,
        );
        self.pool
            .write_overlay_motion_deltas(queue, &vfx_out.motion_deltas);
        self.pool_splats_cpu
            .truncate(self.pool.base_splat_count as usize);
        self.pool_splats_cpu.extend_from_slice(&vfx_out.splats);
        self.dispatch_gpu_vfx_now(device, queue, &gpu_bindings, dt, self.elapsed_anim);
    }

    /// Step CPU-side VFX emitters, ribbon trail sample recording, and `VfxSimulator` without uploading GPU overlay.
    fn step_vfx_cpu_only(&mut self, dt: f32) {
        let sim_time = self.clock.sim_time as f32;
        self.step_living_fx_runtime(dt);

        // 1. Sync entity-attached VfxEmitterComp & record RibbonTrailComp world samples via sparse hecs queries
        if let Some(mut pw) = self.play_world.take() {
            let mut active_emitters: Vec<(
                EntityId,
                engine_ecs::hecs::Entity,
                Mat4,
                bool,
                Option<u64>,
                String,
                Option<VfxRecipeAsset>,
                Option<VfxSystemAsset>,
                Option<SimTarget>,
                f32,
                [f32; 3],
            )> = pw
                .ecs
                .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &VfxEmitterComp)>()
                .iter()
                .filter_map(|(e, (&id, &eff, &gt, em))| {
                    (eff.0 && em.enabled).then(|| {
                        (
                            id,
                            e,
                            gt.0,
                            em.auto_play,
                            em.runtime_handle,
                            em.recipe_uri.clone(),
                            em.inline_recipe.clone(),
                            em.inline_system.clone(),
                            em.sim_target_override,
                            em.scale,
                            em.local_offset,
                        )
                    })
                })
                .collect();
            active_emitters.sort_unstable_by_key(|item| item.0.0);

            for (
                _id,
                e,
                global,
                auto_play,
                handle_opt,
                uri,
                inline,
                inline_sys,
                sim_ov,
                scale,
                off,
            ) in active_emitters
            {
                if self
                    .resolve_gpu_vfx_system(&uri, &inline_sys, sim_ov)
                    .is_some()
                {
                    // Handled by zero-copy GpuVfxSim in `upload_unified_play_overlay`.
                    continue;
                }
                let wpos = global.transform_point3(Vec3::from(off));
                let wnrm = global.y_axis.truncate().normalize_or_zero();
                let wnrm = if wnrm.length_squared() > 1e-5 { wnrm } else { Vec3::Y };
                if let Some(h) = handle_opt {
                    self.vfx.update_instance_pose(h, wpos, wnrm);
                } else if auto_play {
                    if inline_sys.is_none()
                        && inline.is_none()
                        && self.vfx.resolve_system(&uri).is_none()
                        && self.vfx.resolve_recipe(&uri).is_none()
                    {
                        self.load_vfx_recipe_from_vfs(&uri);
                    }
                    let spawned =
                        if inline_sys.is_some() || self.vfx.resolve_system(&uri).is_some() {
                            self.vfx.spawn_system(&uri, inline_sys, wpos, wnrm, scale)
                        } else {
                            self.vfx.spawn_recipe(&uri, inline, wpos, wnrm, scale)
                        };
                    if let Some(h) = spawned {
                        if let Ok(mut em) = pw.ecs.get::<&mut VfxEmitterComp>(e) {
                            em.runtime_handle = Some(h);
                        }
                        self.vfx_stats.recipes_spawned =
                            self.vfx_stats.recipes_spawned.saturating_add(1);
                        self.vfx_stats.last_vfx_recipe = Some(uri);
                    }
                }
            }

            // RibbonTrailComp world-space sample recording (sparse archetype query)
            for (_, (&eff, &gt, rib)) in pw
                .ecs
                .query_mut::<(&EffectiveActive, &GlobalTransform, &mut RibbonTrailComp)>()
            {
                if eff.0 && rib.enabled {
                    let base_w = gt.0.transform_point3(Vec3::from(rib.base_offset_local));
                    let tip_w = gt.0.transform_point3(Vec3::from(rib.tip_offset_local));
                    rib.record_world_sample(base_w, tip_w, sim_time);
                }
            }

            // 2. Step VfxSimulator with lazily built WorldSpatialCache (AABB-culled, zero per-particle heap alloc!)
            let world_ref = &pw;
            let mut spatial_cache: Option<WorldSpatialCache> = None;
            let wind_drag = if self.wind_state.config.enabled {
                self.wind_state.config.vfx_drag_strength
            } else {
                0.0
            };
            let wind_ref = &self.wind_state;
            self.vfx.step_with_wind(
                dt,
                |p| {
                    let cache =
                        spatial_cache.get_or_insert_with(|| WorldSpatialCache::build(world_ref));
                    cache.probe_sdf_and_normal(p, 0.25)
                },
                |p| {
                    let s = wind_ref.sample_world(p);
                    (s.vel_vec3(), s.turbulence)
                },
                wind_drag,
            );

            self.play_world = Some(pw);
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
        self.step_vfx_cpu_only(dt);
        // 3. Upload unified live overlay (dynamic ECS entities + VFX particles + Ribbons + Contact Marks)
        self.upload_unified_play_overlay(device, queue);
    }

    pub fn upload_unified_play_overlay(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.play_world.is_none() {
            return;
        }
        let sim_time = self.clock.sim_time as f32;
        let res = self.state.bake_resolution.clamp(0.05, 0.35);
        let base_i = self.pool.base_instance_count;
        let base_m = self.pool.base_material_count.max(1) as u16;
        let need_cpu_splats = self.state.settings.sort_mode == SortMode::CpuCounting;

        let mut overlay_splats: Vec<engine_splat::types::SplatGpu> = Vec::new();
        let mut overlay_inst_ids: Vec<u32> = Vec::new();
        let mut overlay_instances: Vec<engine_splat::types::GpuInstance> = Vec::new();
        let mut overlay_world_cpu: Vec<engine_splat::types::SplatGpu> = Vec::new();
        let mut gpu_raw_emitters: Vec<(
            u32,
            String,
            Option<VfxSystemAsset>,
            Option<SimTarget>,
            Vec3,
            f32,
        )> = Vec::new();

        let mut vfx_out = {
            let Some(ref pw) = self.play_world else {
                return;
            };

            // 1. Collect dynamic ECS overlay entities ONLY from archetypes carrying a renderable
            //    geometry component handled by `resolve_entity_local_asset` (skips empty transforms!).
            let mut dyn_overlay_ids: Vec<EntityId> = Vec::new();
            macro_rules! collect_dyn_geom {
                ($comp:ty) => {
                    for (_, (&id, &eff, _)) in
                        pw.ecs.query::<(&EntityId, &EffectiveActive, &$comp)>().iter()
                    {
                        if eff.0 && !self.entity_to_instance.contains_key(&id) {
                            dyn_overlay_ids.push(id);
                        }
                    }
                };
            }
            collect_dyn_geom!(SplatAssetRefComp);
            collect_dyn_geom!(CsgGroupComp);
            collect_dyn_geom!(ProceduralSdfComp);
            collect_dyn_geom!(SpriteExtrudeComp);
            collect_dyn_geom!(SplineSweepComp);
            collect_dyn_geom!(VegetationComp);
            collect_dyn_geom!(GeoFormComp);
            collect_dyn_geom!(ArchBuildComp);
            collect_dyn_geom!(CableAndClothComp);
            collect_dyn_geom!(ParticleVolumeComp);
            collect_dyn_geom!(ClothSheetComp);

            if !dyn_overlay_ids.is_empty() {
                dyn_overlay_ids.sort_unstable_by_key(|id| id.0);
                dyn_overlay_ids.dedup();
                for id in dyn_overlay_ids {
                    let Some((aid, model, ext_mat, is_external)) =
                        engine_scene::scene_doc::resolve_entity_local_asset(
                            pw,
                            id,
                            &mut self.state.assets,
                            res,
                        )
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
                    let mut inst =
                        engine_splat::types::GpuInstance::from_transform(id.0, model, true);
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
                        if need_cpu_splats {
                            overlay_world_cpu.push(if is_identity {
                                ls
                            } else {
                                ls.transformed(model)
                            });
                        }
                    }
                }
            }

            // 2. Collect GPU-compute VFX emitter descriptors from play_world via sparse hecs query
            let mut raw_em_pairs: Vec<(
                u64,
                (u32, String, Option<VfxSystemAsset>, Option<SimTarget>, Vec3, f32),
            )> = pw
                .ecs
                .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &VfxEmitterComp)>()
                .iter()
                .filter_map(|(_, (&id, &eff, &gt, em))| {
                    if !eff.0 || !em.enabled || !em.auto_play {
                        return None;
                    }
                    let wpos = gt.0.transform_point3(Vec3::from(em.local_offset));
                    Some((
                        id.0,
                        (
                            id.0 as u32,
                            em.recipe_uri.clone(),
                            em.inline_system.clone(),
                            em.sim_target_override,
                            wpos,
                            em.scale,
                        ),
                    ))
                })
                .collect();
            raw_em_pairs.sort_unstable_by_key(|(id, _)| *id);
            gpu_raw_emitters.extend(raw_em_pairs.into_iter().map(|(_, item)| item));

            // 3. Borrow active RibbonTrailComps directly via sparse hecs query (zero clones!)
            let mut ribbon_q = pw
                .ecs
                .query::<(&EntityId, &EffectiveActive, &RibbonTrailComp)>();
            let mut ribbon_pairs: Vec<(u64, &RibbonTrailComp)> = ribbon_q
                .iter()
                .filter_map(|(_, (&id, &eff, rib))| {
                    (eff.0 && rib.enabled && rib.runtime.samples.len() >= 2)
                        .then_some((id.0, rib))
                })
                .collect();
            ribbon_pairs.sort_unstable_by_key(|&(id, _)| id);
            let ribbon_refs: Vec<&RibbonTrailComp> =
                ribbon_pairs.into_iter().map(|(_, r)| r).collect();

            // 4. Append VFX particles, Ribbon Trails, Tier-2 Transient Contact Marks & Stylized Wind Streaks
            let active_pal = self.state.palettes.get(self.state.selected_palette);
            let vfx_inst_base = base_i + overlay_instances.len() as u32;
            self.vfx.build_overlay_splats_with_wind(
                active_pal,
                base_m,
                vfx_inst_base,
                &ribbon_refs,
                &self.wind_streaks.lines,
                self.wind_state.config.streak_color,
                sim_time,
            )
        };

        let dyn_ecs_splat_count = overlay_splats.len();
        if need_cpu_splats {
            overlay_world_cpu.extend_from_slice(&vfx_out.splats);
        }
        overlay_splats.extend(vfx_out.splats);
        overlay_inst_ids.extend(vfx_out.inst_ids);
        overlay_instances.extend(vfx_out.instances);
        let mut full_deltas = vec![[0.0f32; 4]; dyn_ecs_splat_count];
        full_deltas.extend_from_slice(&vfx_out.motion_deltas);

        let mut gpu_bindings: Vec<GpuVfxEmitterBinding> = Vec::new();
        let mut resolved_gpu_reqs: Vec<(u32, VfxSystemAsset, Option<SimTarget>, Vec3, f32)> =
            Vec::new();
        for (eid, uri, inline_sys, sim_ov, wpos, scale) in gpu_raw_emitters {
            if let Some(sys) = self.resolve_gpu_vfx_system(&uri, &inline_sys, sim_ov) {
                resolved_gpu_reqs.push((eid, sys, sim_ov, wpos, scale));
            }
        }
        if !resolved_gpu_reqs.is_empty() {
            let gpu_inst_slot = base_i + overlay_instances.len() as u32;
            overlay_instances.push(
                GpuInstance::from_transform(0, Mat4::IDENTITY, true)
                    .with_material_id(base_m as u32, true),
            );
            let mut splat_cursor = self.pool.base_splat_count + overlay_splats.len() as u32;
            for (eid, sys, sim_ov, wpos, scale) in &resolved_gpu_reqs {
                let mut bs = build_gpu_vfx_bindings_for_system(
                    *eid,
                    sys,
                    *sim_ov,
                    *wpos,
                    *scale,
                    splat_cursor,
                    base_m,
                    &mut vfx_out.materials,
                );
                for b in &bs {
                    let n = b.particle_count as usize;
                    splat_cursor = splat_cursor.saturating_add(b.particle_count);
                    overlay_splats.resize(overlay_splats.len() + n, bytemuck::Zeroable::zeroed());
                    if need_cpu_splats {
                        overlay_world_cpu
                            .resize(overlay_world_cpu.len() + n, bytemuck::Zeroable::zeroed());
                    }
                    overlay_inst_ids.resize(overlay_inst_ids.len() + n, gpu_inst_slot);
                    full_deltas.resize(full_deltas.len() + n, [0.0; 4]);
                }
                gpu_bindings.append(&mut bs);
            }
        }

        if overlay_splats.is_empty() && self.pool.splat_count == self.pool.base_splat_count {
            self.gpu_vfx.clear();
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
        if !full_deltas.is_empty() {
            self.pool.write_overlay_motion_deltas(queue, &full_deltas);
        }
        if need_cpu_splats {
            self.pool_splats_cpu
                .truncate(self.pool.base_splat_count as usize);
            self.pool_splats_cpu.extend_from_slice(&overlay_world_cpu);
        } else if self.pool_splats_cpu.len() > self.pool.base_splat_count as usize {
            self.pool_splats_cpu
                .truncate(self.pool.base_splat_count as usize);
        }
        let dt = self.pending_sim_dt.clamp(1.0 / 240.0, 0.05);
        self.dispatch_gpu_vfx_now(device, queue, &gpu_bindings, dt, sim_time);
    }
}
