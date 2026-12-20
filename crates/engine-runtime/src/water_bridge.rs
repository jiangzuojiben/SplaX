//! Unified Runtime Water Bridge (`water_bridge.rs`).
//!
//! Orchestrates the 100% Splat-Native Water Ecosystem:
//! - GPU 3-Cascade Stockham FFT Ocean (`GpuOceanFft`) coupled to `WindFieldComp`
//! - GPU Water Surface Splat Emitter (`GpuWaterSplats`) writing zero-copy Track A `SHADING_CLEAR_COAT`
//!   splats directly into `GpuSplatPool::live_splats_buf` for Ocean Clipmap, Lake/Pond, and River
//! - Continuous MLS-MPM Waterfall Stream & Fluid Wake Impulses (`MpmSolver` + Track B Volumetric Splats)
//! - Multi-probe Archimedes Buoyancy (`BuoyancyComp`) fed by async 32x32 FFT height readback
//! - KCC Wading & Swimming support (`CharacterControllerComp`)
//! - Chemistry Water/Moisture coupling (`EnvironmentFieldComp`)
//! - Spatial Audio Underwater Muffle & Water RTPCs (`AudioEngine`)

use crate::host::EngineHost;
use engine_chemistry::{ElementKind, EnvironmentFieldComp};
use engine_core::camera::OrbitCamera;
use engine_render_config::render_settings::RenderSettings;
use engine_ecs::components::{EffectiveActive, EntityId, GlobalTransform, Transform};
use engine_splat::PixelMaterialComp;
use engine_ecs::world::GameWorld;
use engine_gameplay::CharacterControllerComp;
use engine_gpu::ocean_fft::OceanFftParams;
use engine_gpu::water_splats::{
    RiverLutSampleGpu, WaterSplatBodyDispatch, WaterSplatMode, WaterSplatsFrameContext,
};
use engine_render::water::WaterBodyDrawSpec;
use engine_scene::scene_doc::water_surface_splat_grid;
use engine_water::{
    BuoyancyComp, FftHeightReadback, WaterBodyComp, WaterKind, WaterQueryEntry, WaterQueryWorld,
    step_buoyancy,
};
use glam::{EulerRot, Quat, Vec3};

#[inline]
fn lin_to_srgb255(c: [f32; 3]) -> [f32; 3] {
    [
        c[0].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0,
        c[1].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0,
        c[2].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0,
    ]
}

impl EngineHost {
    /// Pre-warm active MLS-MPM waterfall streams cleanly for offline shots / thumbnails.
    pub fn prewarm_mpm_waterfalls(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        steps: u32,
    ) {
        if self.mpm.fluid_emitter_count() == 0 || steps == 0 {
            return;
        }
        self.pool.ensure_live_allocated(device, queue);
        self.pool.set_use_live(true);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("prewarm_mpm_waterfalls"),
        });
        for i in 0..steps {
            self.mpm.encode_step(
                device,
                queue,
                &mut enc,
                &self.pool,
                1,
                1.0 / 60.0,
                (i as f32) / 60.0,
                0,
            );
        }
        queue.submit(Some(enc.finish()));
    }

    /// Queue a dynamic fluid wake / splash impulse routed directly to `MpmSolver` (`MAT_FLUID`).
    pub fn inject_water_wave(
        &mut self,
        x: f32,
        z: f32,
        radius: f32,
        amplitude: f32,
        dir_xz: Option<[f32; 2]>,
    ) {
        if !x.is_finite() || !z.is_finite() || !amplitude.is_finite() || amplitude <= 1e-4 {
            return;
        }
        let wy = self
            .water_query
            .sample_point(Vec3::new(x, 0.0, z), self.elapsed_anim)
            .surface_y;
        let vel = match dir_xz {
            Some([dx, dz]) if dx * dx + dz * dz > 1e-4 => {
                let len = (dx * dx + dz * dz).sqrt();
                let spd = (amplitude * 3.5).clamp(0.3, 6.0);
                [dx / len * spd, (amplitude * 1.4).clamp(0.15, 2.5), dz / len * spd]
            }
            _ => [0.0, (amplitude * 2.2).clamp(0.2, 4.0), 0.0],
        };
        if self.pending_water_splat_impulses.len() < 16 {
            self.pending_water_splat_impulses
                .push(([x, wy, z], vel, radius.clamp(0.2, 8.0)));
        }
    }

    /// Synchronize active `WaterBodyComp` entities, run GPU Ocean FFT, emit surface splats via
    /// `GpuWaterSplats`, route queued fluid impulses to `MpmSolver`, and sync wet-shore/underwater FX.
    pub(crate) fn sync_and_dispatch_gpu_water(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        eff_cam: &OrbitCamera,
        eff_settings: &RenderSettings,
    ) {
        let mut draws: Vec<WaterBodyDrawSpec> = Vec::new();
        let mut entity_kinds: Vec<(EntityId, u16)> = Vec::new();
        let mut query = WaterQueryWorld::new();
        {
            let world = self.active_world();
            for (_, (&id, &eff, &gt, wb)) in world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &WaterBodyComp)>()
                .iter()
            {
                if !eff.0 || !wb.enabled {
                    continue;
                }
                let kind_id = world
                    .hecs_entity(id)
                    .and_then(|e| {
                        world
                            .ecs
                            .get::<&PixelMaterialComp>(e)
                            .ok()
                            .map(|m| m.outline_group_id)
                    })
                    .unwrap_or(1);
                entity_kinds.push((id, kind_id));
                query.push(WaterQueryEntry::from_comp(id.0, wb, gt.0));
                draws.push(WaterBodyDrawSpec {
                    entity_id: id.0,
                    model: gt.0,
                    comp: wb.clone(),
                });
            }
        }
        draws.sort_by_key(|d| d.entity_id);

        if draws.is_empty() {
            self.water_query = query;
            self.renderer.clear_water_frame();
            self.pending_water_splat_impulses.clear();
            return;
        }

        let primary_tier = draws
            .iter()
            .map(|d| d.comp.quality_tier)
            .max_by_key(|t| t.fft_cascades())
            .unwrap_or_default();

        let primary_fft_body = draws
            .iter()
            .find(|d| d.comp.kind == WaterKind::Ocean)
            .or_else(|| {
                draws
                    .iter()
                    .find(|d| matches!(d.comp.kind, WaterKind::Lake | WaterKind::Pond))
            });

        let mut use_fft = false;
        if let Some(pb) = primary_fft_body {
            let mut spec = pb.comp.ocean_spectrum.sanitized();

            if self.wind_state.config.enabled && spec.wind_field_coupling > 1e-3 {
                let wcfg = &self.wind_state.config;
                let w_spd = wcfg.global_speed.clamp(0.5, 35.0);
                let w_ang = wcfg.global_direction[2].atan2(wcfg.global_direction[0]);
                let k = spec.wind_field_coupling;
                spec.wind_speed = spec.wind_speed * (1.0 - k) + (w_spd * 2.1).clamp(1.0, 35.0) * k;
                spec.wind_angle_deg =
                    spec.wind_angle_deg * (1.0 - k) + w_ang.to_degrees().rem_euclid(360.0) * k;
            }

            let fft_params = OceanFftParams {
                resolution: primary_tier.fft_resolution(),
                cascades: primary_tier.fft_cascades(),
                cascade_lengths: spec.cascade_lengths,
                wind_speed: spec.wind_speed,
                wind_angle_rad: spec.wind_angle_deg.to_radians(),
                fetch: spec.fetch,
                swell: spec.swell,
                choppiness: spec.choppiness,
                wave_scale: spec.wave_scale,
                foam_bias: spec.foam_bias,
            };

            let mut fft_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("water_ocean_fft_enc"),
            });
            self.gpu_ocean_fft.dispatch(
                device,
                queue,
                &mut fft_enc,
                &fft_params,
                self.elapsed_anim,
                1.0 / 60.0,
            );
            queue.submit(Some(fft_enc.finish()));
            self.gpu_ocean_fft
                .post_submit_mips_and_readback(device, queue);
            use_fft = true;

            if let Some(rb) = self.gpu_ocean_fft.latest_readback32() {
                query.set_fft_readback(Some(FftHeightReadback::new(
                    32,
                    spec.cascade_lengths[0],
                    rb.to_vec(),
                )));
            }
        }
        self.water_query = query;

        // Route any pending wake/splash impulses directly into unified `MpmSolver` (`MAT_FLUID`)
        for (pos, vel, rad) in self.pending_water_splat_impulses.drain(..) {
            self.mpm.queue_fluid_impulse(pos, vel, rad);
        }

        // Emit surface 3D Gaussian Splats zero-copy into `GpuSplatPool::live_splats_buf`
        let mut splat_dispatches: Vec<WaterSplatBodyDispatch> = Vec::new();
        let mut dirty_clusters = false;
        for d in &draws {
            if d.comp.kind == WaterKind::Waterfall {
                continue;
            }
            let eid = EntityId(d.entity_id);
            let Some(&inst_idx) = self.entity_to_instance.get(&eid) else {
                continue;
            };
            let Some((slice_offset, slice_capacity)) = self.pool.instance_splat_range(inst_idx)
            else {
                continue;
            };
            if slice_capacity == 0 {
                continue;
            }
            self.pool.mark_instance_dynamic_shadow(inst_idx);
            dirty_clusters = true;

            let kind_id = entity_kinds
                .iter()
                .find(|(id, _)| *id == eid)
                .map(|(_, k)| *k)
                .unwrap_or(1);

            let mat = d.comp.material.sanitized();
            let spec = d.comp.ocean_spectrum.sanitized();
            let (grid_primary, grid_secondary) = water_surface_splat_grid(&d.comp);
            let shallow_lin = [
                (mat.scatter_rgb[0] * 0.45 + 0.004).min(1.0),
                (mat.scatter_rgb[1] * 1.35 + 0.04).min(1.0),
                (mat.scatter_rgb[2] * 1.65 + 0.09).min(1.0),
            ];
            let deep_lin = [
                (mat.scatter_rgb[0] * 0.18).min(1.0),
                (mat.scatter_rgb[1] * 0.42 + 0.005).min(1.0),
                (mat.scatter_rgb[2] * 0.72 + 0.025).min(1.0),
            ];

            let (mode, size_xz, river_lut) = match d.comp.kind {
                WaterKind::Ocean => (WaterSplatMode::Ocean, [200.0, 200.0], Vec::new()),
                WaterKind::Lake | WaterKind::Pond => {
                    (WaterSplatMode::Lake, d.comp.size_xz, Vec::new())
                }
                WaterKind::River => {
                    let mut lut_out = Vec::new();
                    let mut total_len = d.comp.size_xz[0].max(16.0);
                    if let Some(ref sp) = d.comp.spline3d {
                        let lut = sp.build_lut();
                        total_len = lut.total_length.max(2.0);
                        let n_samples = (grid_primary / 2).clamp(16, 128);
                        lut_out.reserve(n_samples as usize);
                        for i in 0..n_samples {
                            let t = i as f32 / (n_samples - 1) as f32;
                            let samp = lut.sample_normalized(t);
                            let wp = d.model.transform_point3(Vec3::from(samp.pos));
                            let wt = d
                                .model
                                .transform_vector3(Vec3::from(samp.tangent))
                                .normalize_or(Vec3::Z);
                            let hw = (samp.width.max(0.5) * 0.5).max(d.comp.river_width * 0.25);
                            lut_out.push(RiverLutSampleGpu {
                                pos_half_width: [wp.x, wp.y, wp.z, hw],
                                tangent_speed: [wt.x, wt.y, wt.z, d.comp.flow_speed.max(0.1)],
                            });
                        }
                    }
                    (WaterSplatMode::River, [total_len, d.comp.river_width], lut_out)
                }
                WaterKind::Waterfall => unreachable!(),
            };

            let clarity = (1.15 - mat.underwater_fog_density * 0.65).clamp(0.2, 1.5);
            let foam_strength = if d.comp.enable_splat_spray {
                (mat.foam_depth / 0.55).clamp(0.25, 2.0)
            } else {
                0.0
            };

            splat_dispatches.push(WaterSplatBodyDispatch {
                mode,
                slice_offset,
                slice_capacity,
                center_xz: [d.model.w_axis.x, d.model.w_axis.z],
                water_y: d.model.w_axis.y,
                default_depth: if d.comp.kind == WaterKind::Ocean {
                    8.0
                } else {
                    3.2
                },
                size_xz,
                inner_step: (0.45 / d.comp.splat_density.clamp(0.25, 2.0)).clamp(0.18, 1.5),
                flow_speed: d.comp.flow_speed,
                grid_primary,
                grid_secondary,
                circular: d.comp.circular,
                cull_under_terrain: d.comp.terrain_sync || d.comp.kind == WaterKind::Ocean,
                enable_foam: d.comp.enable_splat_spray,
                shallow_rgb_255: lin_to_srgb255(shallow_lin),
                deep_rgb_255: lin_to_srgb255(deep_lin),
                foam_rgb_255: lin_to_srgb255(mat.foam_color),
                absorption_rgb: mat.absorption_rgb,
                clarity,
                foam_strength,
                wave_scale: spec.wave_scale,
                ripple_strength: (spec.choppiness * 0.65 + 0.25).clamp(0.15, 2.0),
                splat_scale: eff_settings.splat_scale.clamp(0.5, 2.0),
                fft_cascade_lengths: spec.cascade_lengths,
                kind_id,
                footprint: 0, // SoftGaussian planar elliptical disc
                mat_slot: 0,
                river_lut,
            });
        }

        if dirty_clusters {
            self.pool.flush_dirty_clusters(queue);
            self.pool.ensure_live_allocated(device, queue);
            self.pool.use_live = true;
        }

        let cam_pos = eff_cam.eye_position();
        if !splat_dispatches.is_empty() {
            self.gpu_water_splats.dispatch_all(
                device,
                queue,
                encoder,
                &self.pool,
                &self.gpu_ocean_fft,
                &self.gpu_terrain_field,
                &WaterSplatsFrameContext {
                    camera_pos: cam_pos.to_array(),
                    elapsed_time: self.elapsed_anim,
                    use_fft,
                },
                &splat_dispatches,
            );
        }

        // Compute normalized sun direction & linear sun color matching renderer
        let az = eff_settings.sun_azimuth_deg.to_radians();
        let el = eff_settings.sun_elevation_deg.to_radians();
        let sun_dir =
            Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize_or_zero();
        let sun_col = Vec3::from(eff_settings.sun_color_srgb) * eff_settings.sun_intensity;

        self.renderer
            .sync_water_frame(queue, draws, cam_pos, sun_dir, sun_col);
    }

    /// Update only the per-viewport camera underwater meniscus uniform before rendering a viewport,
    /// without re-dispatching world-level Ocean FFT or Water Splat compute passes.
    pub(crate) fn sync_water_view_camera(
        &mut self,
        queue: &wgpu::Queue,
        cam: &OrbitCamera,
        eff_settings: &RenderSettings,
    ) {
        let az = eff_settings.sun_azimuth_deg.to_radians();
        let el = eff_settings.sun_elevation_deg.to_radians();
        let sun_dir =
            Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize_or_zero();
        let sun_col = Vec3::from(eff_settings.sun_color_srgb) * eff_settings.sun_intensity;
        self.renderer
            .sync_water_view_camera(queue, cam.eye_position(), sun_dir, sun_col);
    }

    /// Play-mode fixed-timestep Living World water physics & ecology coupling:
    /// - Multi-probe Archimedes Buoyancy (`BuoyancyComp`) + MPM wake impulses
    /// - KCC Wading drag, ripples & deep-water swimming buoyancy (`CharacterControllerComp`)
    /// - Chemistry Water moisture injection (extinguishes fire in water!)
    /// - Spatial Audio underwater submersion RTPC
    pub(crate) fn step_play_water_ecosystem(
        &mut self,
        pw: &mut GameWorld,
        eff_cam: &OrbitCamera,
        dt: f32,
        sim_time: f32,
    ) {
        if self.water_query.is_empty() {
            return;
        }

        // 1. Multi-probe BuoyancyComp integration -> updates Transform + emits MPM wake impulses!
        let buoyant_ids: Vec<EntityId> = pw
            .ecs
            .query::<(&EntityId, &EffectiveActive, &BuoyancyComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, bc))| (eff.0 && bc.enabled).then_some(id))
            .collect();

        let mut moved_any = false;
        for bid in buoyant_ids {
            let Some(e) = pw.hecs_entity(bid) else {
                continue;
            };
            let cur_tf = pw
                .ecs
                .get::<&Transform>(e)
                .map(|t| *t)
                .unwrap_or_default();
            let cur_pos = Vec3::from(cur_tf.pos);
            let cur_rot = Quat::from_euler(
                EulerRot::YXZ,
                cur_tf.rot_deg[1].to_radians(),
                cur_tf.rot_deg[0].to_radians(),
                cur_tf.rot_deg[2].to_radians(),
            );
            let step_out = {
                let Ok(bc) = pw.ecs.get::<&BuoyancyComp>(e) else {
                    continue;
                };
                step_buoyancy(
                    &bc,
                    cur_pos,
                    cur_rot,
                    dt,
                    sim_time,
                    9.81,
                    &self.water_query,
                )
            };
            if let Ok(mut bc) = pw.ecs.get::<&mut BuoyancyComp>(e) {
                bc.velocity = step_out.new_vel.to_array();
                bc.angular_velocity = step_out.new_ang_vel.to_array();
            }
            if let Ok(mut tf) = pw.ecs.get::<&mut Transform>(e) {
                tf.pos = step_out.new_pos.to_array();
                let (ry, rx, rz) = step_out.new_rot.to_euler(EulerRot::YXZ);
                tf.rot_deg = [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()];
                moved_any = true;
            }
            for wk in step_out.wake_impulses {
                self.inject_water_wave(
                    wk.world_xz[0],
                    wk.world_xz[1],
                    wk.radius,
                    wk.amplitude,
                    Some(wk.dir_xz),
                );
            }
        }
        if moved_any {
            pw.rebuild_children_and_transforms();
            self.play_world_visuals_dirty = true;
        }

        // 2. KCC Wading & Swimming coupling
        let kcc_ids: Vec<EntityId> = pw
            .ecs
            .query::<(&EntityId, &EffectiveActive, &CharacterControllerComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, c))| (eff.0 && c.enabled).then_some(id))
            .collect();
        for cid in kcc_ids {
            let Some(e) = pw.hecs_entity(cid) else {
                continue;
            };
            let pos = pw
                .ecs
                .get::<&Transform>(e)
                .map(|t| Vec3::from(t.pos))
                .unwrap_or(Vec3::ZERO);
            let ws = self.water_query.sample_point(pos, sim_time);
            if !ws.hit || ws.submersion_depth <= 0.10 {
                continue;
            }
            let mut emit_ripple = false;
            let mut h_spd = 0.0f32;
            if let Ok(mut kcc) = pw.ecs.get::<&mut CharacterControllerComp>(e) {
                let vx = kcc.runtime.velocity[0];
                let vz = kcc.runtime.velocity[2];
                h_spd = (vx * vx + vz * vz).sqrt();
                let drag = (-2.6 * ws.submersion_depth.min(1.2) * dt).exp();
                kcc.runtime.velocity[0] *= drag;
                kcc.runtime.velocity[2] *= drag;
                kcc.runtime.velocity[0] += ws.flow_xz.x * 1.4 * dt;
                kcc.runtime.velocity[2] += ws.flow_xz.y * 1.4 * dt;
                if ws.submersion_depth > 0.85 {
                    let target_vy = ((ws.submersion_depth - 0.90) * 6.5).clamp(-2.0, 4.5);
                    kcc.runtime.velocity[1] +=
                        (target_vy - kcc.runtime.velocity[1]) * (6.0 * dt).min(1.0);
                }
                if h_spd > 0.35 || kcc.runtime.velocity[1].abs() > 1.2 {
                    emit_ripple = true;
                }
            }
            if emit_ripple {
                self.inject_water_wave(
                    pos.x,
                    pos.z,
                    0.45,
                    (0.06 + h_spd * 0.04).clamp(0.05, 0.25),
                    None,
                );
            }
        }

        // 3. Chemistry Field coupling: hydrate submerged shore cells & extinguish active fire
        if let Some((_, ef)) = pw
            .ecs
            .query_mut::<&mut EnvironmentFieldComp>()
            .into_iter()
            .find(|(_, ef)| ef.enabled)
        {
            let cam_xz = eff_cam.target;
            let ws = self.water_query.sample_point(cam_xz, sim_time);
            if ws.hit {
                ef.ensure_grid()
                    .inject(cam_xz.x, cam_xz.z, 2.5, ElementKind::Water, 0.35 * dt);
                ef.dirty_texture = true;
            }
        }

        // 4. Spatial Audio Underwater Muffle RTPC
        let eye = eff_cam.eye_position();
        let eye_ws = self.water_query.sample_point(eye, sim_time);
        let sub_01 = if eye_ws.hit && eye_ws.is_underwater {
            (eye_ws.submersion_depth / 1.5).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let _ = self.audio.set_rtpc("water_underwater", sub_01, None);
        let _ = self
            .audio
            .set_rtpc("water_flow_speed", eye_ws.flow_xz.length(), None);
    }
}
