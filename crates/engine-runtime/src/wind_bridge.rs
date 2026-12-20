//! Runtime Unified 3D Wind Field Bridge (`wind_bridge.rs`).
//! Connects `engine-wind` (CPU mirror + Wind Streak streamlines) and `engine-gpu` (`GpuWindField` +
//! `GpuWindFoliage`) to MLS-MPM, VFX, Chemistry (bidirectional fire advection + BotW thermal updrafts),
//! spatial Audio RTPCs, and Studio 3D Debug Vector Field visualization.

use crate::host::EngineHost;
use engine_audio::AudioEngine;
use engine_chemistry::EnvironmentFieldComp;
use engine_curve::SplineComp;
use engine_debug::DebugDrawQueue;
use engine_ecs::components::{
    EffectiveActive, EntityId, ForceFieldComp, ForceFieldKind, GlobalTransform,
};
use engine_ecs::world::GameWorld;
use engine_gameplay::CharacterControllerComp;
use engine_gpu::wind_field::{
    GpuWindStepInput, MAX_GPU_WIND_MOTORS, MAX_GPU_WIND_OBSTACLES, WindMotorGpu, WindObstacleGpu,
};
use engine_gpu::wind_foliage::{WindFoliageEntityBinding, WindFoliageFrameParams};
use engine_physics_mpm::solver::MpmWindParams;
use engine_scene::scene_doc::WindFoliageBinding;
use engine_splat::ProceduralSdfComp;
use engine_splat::sdf::SdfShape;
use engine_wind::{
    WindFieldComp, WindFieldState, WindFieldStats, WindMotorComp, WindMotorInstance, WindMotorKind,
    WindMotorShape, WindSample, WindSolverMode,
};
use glam::{Mat4, Vec3};
use std::collections::HashMap;

/// Find the first active `WindFieldComp` in `world` via sparse `hecs` archetype query.
pub fn find_active_wind_field(world: &GameWorld) -> Option<(EntityId, WindFieldComp)> {
    let mut best: Option<(EntityId, &WindFieldComp)> = None;
    let mut q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &WindFieldComp)>();
    for (_, (&id, &eff, wf)) in q.iter() {
        if eff.0 && wf.enabled && best.map(|(bid, _)| id.0 < bid.0).unwrap_or(true) {
            best = Some((id, wf));
        }
    }
    best.map(|(id, wf)| (id, wf.sanitized()))
}

/// Resolve the focus position for the floating God-of-War 3D wind volume:
/// prefers the first active `CharacterControllerComp` entity, falling back to camera target / origin.
pub fn resolve_wind_focus_pos(world: &GameWorld, camera_target: Vec3) -> Vec3 {
    let mut best: Option<(u64, Vec3)> = None;
    for (_, (&id, &eff, &gt, _)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &CharacterControllerComp)>()
        .iter()
    {
        if !eff.0 {
            continue;
        }
        let p = gt.0.w_axis.truncate();
        if p.is_finite() && best.map(|(bid, _)| id.0 < bid).unwrap_or(true) {
            best = Some((id.0, p));
        }
    }
    if let Some((_, p)) = best {
        return p;
    }
    if camera_target.is_finite() {
        camera_target
    } else {
        Vec3::ZERO
    }
}

/// Convert a runtime `WindMotorInstance` into its 80-byte GPU POD representation.
pub fn motor_instance_to_gpu(m: &WindMotorInstance) -> WindMotorGpu {
    let (shape_code, sx, sy, sz) = match m.shape {
        WindMotorShape::Sphere { radius } => (0u32, radius.max(0.1), 0.0, 0.0),
        WindMotorShape::Box { half_extents } => (
            1u32,
            half_extents[0].max(0.1),
            half_extents[1].max(0.1),
            half_extents[2].max(0.1),
        ),
        WindMotorShape::Cylinder { radius, height } => {
            (2u32, radius.max(0.1), (0.5 * height).max(0.1), 0.0)
        }
        WindMotorShape::Capsule {
            radius,
            half_height,
        } => (3u32, radius.max(0.1), half_height.max(0.0), 0.0),
    };
    WindMotorGpu {
        pos_strength: [m.position.x, m.position.y, m.position.z, m.strength],
        dir_falloff: [m.direction.x, m.direction.y, m.direction.z, m.falloff_exp],
        shape_turb: [sx, sy, sz, m.turbulence_inject],
        vel_inward: [
            m.body_velocity.x,
            m.body_velocity.y,
            m.body_velocity.z,
            m.vortex_inward_pull,
        ],
        extra_meta: [
            m.vortex_updraft,
            m.pulse_freq,
            m.pulse_amp,
            WindMotorGpu::pack_kind_shape(m.kind as u32, shape_code),
        ],
    }
}

/// Collect all active scene Wind Motors (explicit `WindMotorComp`, spline flow segments,
/// legacy `ForceFieldComp` bridge, automatic moving-body Wake motors, and BotW Chemistry fire thermal updrafts)
/// plus SDF wind obstacles for GPU flow deflection.
pub fn collect_wind_motors_and_obstacles(
    world: &GameWorld,
    cfg: &WindFieldComp,
    prev_positions: &mut HashMap<EntityId, Vec3>,
    dt: f32,
) -> (Vec<WindMotorInstance>, Vec<WindObstacleGpu>, usize) {
    let mut keyed_motors: Vec<(u64, u8, WindMotorInstance)> = Vec::new();
    let mut keyed_obstacles: Vec<(u64, WindObstacleGpu)> = Vec::new();
    let mut thermal_count = 0usize;
    let inv_dt = if dt > 1e-4 { 1.0 / dt } else { 0.0 };

    // 1. Explicit WindMotorComp (sparse hecs query)
    {
        let mut q = world.ecs.query::<(
            &EntityId,
            &EffectiveActive,
            &GlobalTransform,
            &WindMotorComp,
            Option<&SplineComp>,
        )>();
        let mut entries: Vec<(EntityId, Mat4, &WindMotorComp, Option<&SplineComp>)> = q
            .iter()
            .filter_map(|(_, (&id, &eff, &gt, wm, sp))| {
                (eff.0 && wm.enabled).then_some((id, gt.0, wm, sp))
            })
            .collect();
        entries.sort_unstable_by_key(|(id, _, _, _)| id.0);
        for (id, global, wm, sp_opt) in entries {
            let pos = global.w_axis.truncate();
            let prev_p = prev_positions.insert(id, pos).unwrap_or(pos);
            let body_vel = if wm.auto_wake_from_motion || wm.kind == WindMotorKind::Wake {
                ((pos - prev_p) * inv_dt).clamp(Vec3::splat(-30.0), Vec3::splat(30.0))
            } else {
                Vec3::ZERO
            };

            if wm.kind == WindMotorKind::SplineFlow {
                if let Some(sp) = sp_opt {
                    let lut = sp.lut_readonly();
                    let segs = 6usize;
                    let r = wm.shape.bounding_radius().clamp(0.5, 8.0);
                    for k in 0..segs {
                        let t = (k as f32 + 0.5) / segs as f32;
                        let sample = lut.sample_normalized(t).transform_world(global);
                        let wp = sample.pos_vec();
                        let wt = sample.tangent_vec().normalize_or_zero();
                        keyed_motors.push((
                            id.0,
                            0,
                            WindMotorInstance {
                                kind: WindMotorKind::SplineFlow,
                                shape: WindMotorShape::Sphere { radius: r },
                                position: wp,
                                direction: if wt.length_squared() > 1e-4 { wt } else { Vec3::X },
                                body_velocity: Vec3::ZERO,
                                strength: wm.strength,
                                falloff_exp: wm.falloff_exp,
                                vortex_inward_pull: 0.0,
                                vortex_updraft: 0.0,
                                turbulence_inject: wm.turbulence_inject,
                                pulse_freq: wm.pulse_freq,
                                pulse_amp: wm.pulse_amp,
                            },
                        ));
                    }
                } else {
                    keyed_motors.push((id.0, 0, WindMotorInstance::from_component(wm, global, body_vel)));
                }
            } else {
                if wm.kind == WindMotorKind::ThermalUpdraft {
                    thermal_count += 1;
                }
                keyed_motors.push((id.0, 0, WindMotorInstance::from_component(wm, global, body_vel)));
            }
        }
    }

    // 2. Legacy ForceFieldComp backward-compatible bridge (sparse hecs query)
    for (_, (&id, &eff, &gt, ff)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &ForceFieldComp)>()
        .iter()
    {
        if eff.0 && ff.enabled && ff.strength.abs() > 1e-4 && ff.kind != ForceFieldKind::GravityZone
        {
            let pos = gt.0.w_axis.truncate();
            let kind = match ff.kind {
                ForceFieldKind::Wind => WindMotorKind::Directional,
                ForceFieldKind::Vortex => WindMotorKind::Vortex,
                ForceFieldKind::RadialExplosion => WindMotorKind::Omni,
                ForceFieldKind::GravityZone => WindMotorKind::Directional,
            };
            let d = Vec3::from(ff.direction).normalize_or_zero();
            keyed_motors.push((
                id.0,
                1,
                WindMotorInstance {
                    kind,
                    shape: WindMotorShape::Sphere {
                        radius: ff.radius.max(0.5),
                    },
                    position: pos,
                    direction: if d.length_squared() > 1e-4 {
                        d
                    } else if kind == WindMotorKind::Vortex {
                        Vec3::Y
                    } else {
                        Vec3::X
                    },
                    body_velocity: Vec3::ZERO,
                    strength: ff.strength,
                    falloff_exp: 1.2,
                    vortex_inward_pull: 0.15,
                    vortex_updraft: 0.2,
                    turbulence_inject: 0.5,
                    pulse_freq: 0.0,
                    pulse_amp: 0.0,
                },
            ));
        }
    }

    // 3. Auto-wake from CharacterControllerComp without explicit WindMotorComp (sparse hecs query)
    {
        let mut wakes: Vec<(EntityId, Vec3)> = world
            .ecs
            .query::<(
                &EntityId,
                &EffectiveActive,
                &GlobalTransform,
                &CharacterControllerComp,
                Option<&WindMotorComp>,
            )>()
            .iter()
            .filter_map(|(_, (&id, &eff, &gt, _, wm))| {
                (eff.0 && wm.is_none()).then_some((id, gt.0.w_axis.truncate()))
            })
            .collect();
        wakes.sort_unstable_by_key(|(id, _)| id.0);
        for (id, pos) in wakes {
            let prev_p = prev_positions.insert(id, pos).unwrap_or(pos);
            let body_vel = ((pos - prev_p) * inv_dt).clamp(Vec3::splat(-25.0), Vec3::splat(25.0));
            if body_vel.length_squared() > 0.08 {
                keyed_motors.push((
                    id.0,
                    2,
                    WindMotorInstance {
                        kind: WindMotorKind::Wake,
                        shape: WindMotorShape::Capsule {
                            radius: 1.35,
                            half_height: 0.9,
                        },
                        position: pos + Vec3::new(0.0, 0.85, 0.0),
                        direction: Vec3::Y,
                        body_velocity: body_vel,
                        strength: 12.0,
                        falloff_exp: 1.3,
                        vortex_inward_pull: 0.0,
                        vortex_updraft: 0.0,
                        turbulence_inject: 1.1,
                        pulse_freq: 0.0,
                        pulse_amp: 0.0,
                    },
                ));
            }
        }
    }

    // 4. BotW-style Thermal Updrafts automatically spawned from hot fire clusters in EnvironmentFieldComp
    if cfg.chemistry_coupling {
        let mut q = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &EnvironmentFieldComp)>();
        let mut fields: Vec<(u64, &EnvironmentFieldComp)> = q
            .iter()
            .filter_map(|(_, (&id, &eff, ef))| (eff.0 && ef.enabled).then_some((id.0, ef)))
            .collect();
        fields.sort_unstable_by_key(|&(id, _)| id);
        for (eid, ef) in fields {
            if let Some(ref grid) = ef.runtime_grid {
                // Cluster hot burning cells into up to 6 strong updraft columns
                let gx = grid.grid_x();
                let gz = grid.grid_z();
                let stride = (gx.max(gz) / 8).max(1);
                let mut emitted = 0usize;
                let mut iz = 0;
                while iz < gz && emitted < 6 {
                    let mut ix = 0;
                    while ix < gx && emitted < 6 {
                        if let Some(cell) = grid.cell_at(ix, iz) {
                            if cell.temperature > 240.0 {
                                let [wx, wz] = grid.cell_to_world(ix, iz);
                                let intensity =
                                    ((cell.temperature - 200.0) / 450.0).clamp(0.2, 2.0);
                                keyed_motors.push((
                                    eid,
                                    3,
                                    WindMotorInstance {
                                        kind: WindMotorKind::ThermalUpdraft,
                                        shape: WindMotorShape::Cylinder {
                                            radius: (grid.cell_size() * 3.5).clamp(1.2, 3.8),
                                            height: 7.5,
                                        },
                                        position: Vec3::new(wx, 2.2, wz),
                                        direction: Vec3::Y,
                                        body_velocity: Vec3::ZERO,
                                        strength: 9.5 * intensity,
                                        falloff_exp: 1.3,
                                        vortex_inward_pull: 0.18,
                                        vortex_updraft: 0.0,
                                        turbulence_inject: 1.2 * intensity,
                                        pulse_freq: 1.4,
                                        pulse_amp: 0.18,
                                    },
                                ));
                                emitted += 1;
                                thermal_count += 1;
                            }
                        }
                        ix += stride;
                    }
                    iz += stride;
                }
            }
        }
    }

    // 5. Large static/kinematic SDF obstacles for GPU wind deflection (skip wind-bending foliage)
    for (_, (&id, &eff, &gt, sdf, wr)) in world
        .ecs
        .query::<(
            &EntityId,
            &EffectiveActive,
            &GlobalTransform,
            &ProceduralSdfComp,
            Option<&engine_wind::WindResponderComp>,
        )>()
        .iter()
    {
        if !eff.0 || wr.is_some() {
            continue;
        }
        let global = gt.0;
        let pos = global.w_axis.truncate();
        let scale = Vec3::new(
            global.x_axis.truncate().length(),
            global.y_axis.truncate().length(),
            global.z_axis.truncate().length(),
        );
        match sdf.shape {
            SdfShape::Sphere { radius } => {
                let r = radius * scale.max_element();
                if r >= 0.45 && r <= 12.0 {
                    keyed_obstacles.push((
                        id.0,
                        WindObstacleGpu {
                            pos_shape: [pos.x, pos.y, pos.z, 1.0],
                            extents_pad: [r, 0.0, 0.0, 0.0],
                            vel_pad: [0.0; 4],
                        },
                    ));
                }
            }
            SdfShape::Box { half_extents } | SdfShape::RoundBox { half_extents, .. } => {
                let he = Vec3::from(half_extents) * scale;
                // Skip thin floors/planes so wind still blows smoothly over ground
                if he.y >= 0.4 && he.max_element() <= 14.0 {
                    keyed_obstacles.push((
                        id.0,
                        WindObstacleGpu {
                            pos_shape: [pos.x, pos.y, pos.z, 2.0],
                            extents_pad: [he.x, he.y, he.z, 0.0],
                            vel_pad: [0.0; 4],
                        },
                    ));
                }
            }
            _ => {}
        }
    }

    keyed_motors.sort_by_key(|&(id, ord, _)| (id, ord));
    keyed_obstacles.sort_unstable_by_key(|&(id, _)| id);
    keyed_obstacles.truncate(MAX_GPU_WIND_OBSTACLES);

    let motors = keyed_motors.into_iter().map(|(_, _, m)| m).collect();
    let obstacles = keyed_obstacles.into_iter().map(|(_, o)| o).collect();
    (motors, obstacles, thermal_count)
}

/// Feed unified 3D Wind Field horizontal velocity into `EnvironmentFieldComp` so wildfire & smoke
/// propagate realistically downwind!
pub fn couple_wind_into_chemistry(world: &mut GameWorld, wind: &WindFieldState) {
    if !wind.config.enabled || !wind.config.chemistry_coupling {
        return;
    }
    for (_, (&eff, ef)) in world
        .ecs
        .query_mut::<(&EffectiveActive, &mut EnvironmentFieldComp)>()
    {
        if !eff.0 || !ef.enabled {
            continue;
        }
        let grid = ef.ensure_grid();
        let center = Vec3::new(
            grid.origin_x() + 0.5 * grid.grid_x() as f32 * grid.cell_size(),
            0.5,
            grid.origin_z() + 0.5 * grid.grid_z() as f32 * grid.cell_size(),
        );
        let sample = wind.sample_world(center);
        let wx = sample.velocity[0].clamp(-12.0, 12.0);
        let wz = sample.velocity[2].clamp(-12.0, 12.0);
        grid.config.base_wind_xz = [wx, wz];
        ef.config.base_wind_xz = [wx, wz];
    }
}

/// Push local wind speed & turbulence at listener position to `AudioEngine` RTPCs (`WindSpeed`, `WindTurbulence`).
pub fn couple_wind_into_audio(
    audio: &mut AudioEngine,
    wind: &WindFieldState,
    listener_pos: Vec3,
) {
    if !wind.config.enabled || !wind.config.audio_coupling {
        return;
    }
    let s = wind.sample_world(listener_pos);
    let _ = audio.set_rtpc("WindSpeed", s.speed().clamp(0.0, 30.0), None);
    let _ = audio.set_rtpc("WindTurbulence", (s.turbulence / 6.0).clamp(0.0, 1.0), None);
}

/// Emit 3D color-coded Wind Vector Field arrows and Motor wireframe gizmos into `DebugDrawQueue`.
pub fn emit_wind_debug_vectors(
    debug_draw: &mut DebugDrawQueue,
    wind: &WindFieldState,
    focus_pos: Vec3,
) {
    if !wind.config.enabled || !wind.config.debug_draw_vectors {
        return;
    }
    let center = if focus_pos.is_finite() {
        focus_pos
    } else {
        Vec3::ZERO
    };
    let step = (wind.config.voxel_size * 2.0).clamp(1.2, 3.0);
    let half_n = 3i32;

    for iz in -half_n..=half_n {
        for iy in 0..=2i32 {
            for ix in -half_n..=half_n {
                let p = Vec3::new(
                    center.x + ix as f32 * step,
                    (center.y + 0.6 + iy as f32 * step).max(0.35),
                    center.z + iz as f32 * step,
                );
                let s = wind.sample_world(p);
                let v = s.vel_vec3();
                let spd = v.length();
                if spd < 0.15 {
                    continue;
                }
                let dir = v / spd;
                let arrow_len = (spd * 0.12).clamp(0.25, step * 0.85);
                let t = (spd / 14.0).clamp(0.0, 1.0);
                let color = if t < 0.35 {
                    [72, 224, 245, 220] // cool cyan breeze
                } else if t < 0.70 {
                    [110, 245, 130, 235] // fresh green gust
                } else {
                    [255, 168, 64, 255] // strong amber/gale
                };
                debug_draw.arrow(p.to_array(), (p + dir * arrow_len).to_array(), color, 0.0);
            }
        }
    }

    // Draw motor influence bounds
    for m in &wind.active_motors {
        let col = match m.kind {
            WindMotorKind::Directional | WindMotorKind::SplineFlow => [90, 220, 255, 220],
            WindMotorKind::Omni => [255, 140, 64, 230],
            WindMotorKind::Vortex => [210, 110, 255, 240],
            WindMotorKind::Wake => [120, 255, 160, 230],
            WindMotorKind::ThermalUpdraft => [255, 92, 56, 235],
        };
        match m.shape {
            WindMotorShape::Sphere { radius } => {
                debug_draw.sphere(m.position.to_array(), radius, col, 0.0);
            }
            WindMotorShape::Box { half_extents } => {
                debug_draw.box_wire(m.position.to_array(), half_extents, col, 0.0);
            }
            WindMotorShape::Cylinder { radius, height } => {
                debug_draw.box_wire(m.position.to_array(), [radius, height * 0.5, radius], col, 0.0);
            }
            WindMotorShape::Capsule {
                radius,
                half_height,
            } => {
                debug_draw.sphere(m.position.to_array(), radius + half_height * 0.5, col, 0.0);
            }
        }
    }
}

impl EngineHost {
    fn map_wind_foliage_bindings(bindings: &[WindFoliageBinding]) -> Vec<WindFoliageEntityBinding> {
        bindings
            .iter()
            .map(|b| WindFoliageEntityBinding {
                entity_id: b.entity_id.0,
                model: b.model,
                pivot_y_local: b.pivot_y_local,
                height_extent: b.height_extent,
                stiffness: b.stiffness,
                damping: b.damping,
                bend_scale: b.bend_scale,
                flutter_scale: b.flutter_scale,
                height_exp: b.height_exp,
                preserve_length: b.preserve_length,
                splat_start: b.splat_offset,
                splat_count: b.splat_count,
            })
            .collect()
    }

    pub fn upload_wind_foliage_bindings(
        &mut self,
        device: &wgpu::Device,
        bindings: &[WindFoliageBinding],
    ) {
        if bindings.is_empty() {
            self.gpu_wind_foliage.clear();
            return;
        }
        let gpu_bindings = Self::map_wind_foliage_bindings(bindings);
        self.gpu_wind_foliage.upload_bindings(device, &gpu_bindings);
    }

    /// Optimized foliage binding upload that passes authoritative `rest_splats` to
    /// `GpuWindFoliage::upload_bindings_filtered` so rigid trunk/base splats are skipped on GPU.
    pub fn upload_wind_foliage_bindings_filtered(
        &mut self,
        device: &wgpu::Device,
        bindings: &[WindFoliageBinding],
        rest_splats: &[engine_splat::types::SplatGpu],
    ) {
        if bindings.is_empty() {
            self.gpu_wind_foliage.clear();
            return;
        }
        let skinned_slices = self.skinner.slices();
        let filtered: Vec<WindFoliageBinding> = bindings
            .iter()
            .filter(|b| {
                let b_start = b.splat_offset;
                let b_end = b.splat_offset.saturating_add(b.splat_count);
                let overlaps_skin = skinned_slices.iter().any(|s| {
                    let s_start = s.splat_offset;
                    let s_end = s.splat_offset.saturating_add(s.splat_count);
                    s.entity_id == b.entity_id.0 || (b_start < s_end && s_start < b_end)
                });
                if overlaps_skin {
                    log::warn!(
                        "[skinning] Skipping wind foliage binding for entity #{} range [{}..{}) because GPU skinning owns that range",
                        b.entity_id.0,
                        b_start,
                        b_end
                    );
                }
                !overlaps_skin
            })
            .cloned()
            .collect();
        if filtered.is_empty() {
            self.gpu_wind_foliage.clear();
            return;
        }
        let gpu_bindings = Self::map_wind_foliage_bindings(&filtered);
        self.gpu_wind_foliage
            .upload_bindings_filtered(device, &gpu_bindings, rest_splats);
    }

    /// Inject a transient decaying wind impulse into the unified 3D Wind Field (CLI / Luau / Explosions).
    pub fn add_wind_impulse(
        &mut self,
        position: [f32; 3],
        direction: [f32; 3],
        strength: f32,
        radius: f32,
        ttl: f32,
    ) {
        self.wind_state.add_transient_impulse(
            Vec3::from(position),
            Vec3::from(direction),
            strength,
            radius,
            ttl,
        );
    }

    /// Sample instantaneous wind velocity & turbulence at a world-space point.
    pub fn sample_wind_world(&self, position: [f32; 3]) -> WindSample {
        self.wind_state.sample_world(Vec3::from(position))
    }

    /// Return structured wind telemetry snapshot for CLI `splax wind inspect` & OpenRPC `engine.wind_inspect`.
    pub fn inspect_wind_stats(&self) -> WindFieldStats {
        self.wind_state.stats(
            self.wind_streaks.lines.len(),
            self.gpu_wind.dispatch_count(),
            self.gpu_wind_foliage.entity_count(),
            self.gpu_wind_foliage.total_splats(),
        )
    }

    /// Step CPU wind mirror, Wind Streak streamlines, Chemistry advection coupling, Audio RTPC coupling,
    /// and cache GPU motor/obstacle payloads for the upcoming compute step.
    pub fn step_wind_cpu_for_world(
        &mut self,
        world: &mut GameWorld,
        focus_pos: Vec3,
        listener_pos: Vec3,
        dt: f32,
    ) -> bool {
        let Some((_wid, cfg)) = find_active_wind_field(world) else {
            self.wind_state.config.enabled = false;
            self.wind_streaks.lines.clear();
            self.gpu_wind_foliage.deactivate_and_restore();
            self.cached_wind_motors_gpu.clear();
            self.cached_wind_obstacles_gpu.clear();
            return false;
        };

        let (motors, obstacles, thermal_count) = collect_wind_motors_and_obstacles(
            world,
            &cfg,
            &mut self.prev_wind_motor_pos,
            dt,
        );
        self.wind_state
            .step(&cfg, focus_pos, motors, thermal_count, dt);
        self.wind_streaks.step(&self.wind_state, focus_pos, dt);

        // Cache GPU POD arrays (including decaying transient impulses merged into `wind_state.active_motors`!)
        self.cached_wind_motors_gpu = self
            .wind_state
            .active_motors
            .iter()
            .take(MAX_GPU_WIND_MOTORS)
            .map(motor_instance_to_gpu)
            .collect();
        self.cached_wind_obstacles_gpu = obstacles;

        // Bidirectional couplings
        couple_wind_into_chemistry(world, &self.wind_state);
        couple_wind_into_audio(&mut self.audio, &self.wind_state, listener_pos);
        emit_wind_debug_vectors(&mut self.debug_draw, &self.wind_state, focus_pos);

        self.gpu_wind_foliage.set_active(true);
        true
    }

    /// Encode GPU 3D Wind Fluid step (`GpuWindField`) and bind its output 3D texture to `MpmSolver`.
    pub fn encode_wind_gpu_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
    ) -> bool {
        if !self.wind_state.config.enabled {
            self.mpm.clear_wind_field(device);
            return false;
        }
        let cfg = &self.wind_state.config;
        let input = GpuWindStepInput {
            grid_dims: cfg.grid_dims,
            origin_min: self.wind_state.origin_min().to_array(),
            voxel_size: cfg.voxel_size,
            scroll_delta: self.wind_state.last_scroll_delta,
            global_direction: cfg.global_direction,
            global_speed: cfg.global_speed,
            gust_strength: cfg.gust_strength,
            gust_frequency: cfg.gust_frequency,
            gust_wavelength: cfg.gust_wavelength,
            sim_time: self.wind_state.sim_time,
            turbulence_strength: cfg.turbulence_strength,
            turbulence_scale: cfg.turbulence_scale,
            dt: dt.clamp(0.002, 0.05),
            dissipation: cfg.dissipation,
            guiding_target: cfg.guiding_target,
            guiding_weight: cfg.guiding_weight,
            advection_rate: cfg.advection_rate,
            vorticity: cfg.vorticity,
            jacobi_iterations: cfg.jacobi_iterations,
            analytical_only: cfg.solver_mode == WindSolverMode::AnalyticalFast,
        };
        self.gpu_wind.encode_step(
            device,
            queue,
            encoder,
            &input,
            &self.cached_wind_motors_gpu,
            &self.cached_wind_obstacles_gpu,
        );
        self.wind_state.last_scroll_delta = [0, 0, 0];

        if self.mpm.particle_count() > 0 && cfg.mpm_drag_strength > 1e-4 {
            self.mpm.bind_wind_field(
                device,
                &self.gpu_wind,
                MpmWindParams {
                    origin_min: input.origin_min,
                    voxel_size: input.voxel_size,
                    grid_dims: self.gpu_wind.dims(),
                    drag_strength: cfg.mpm_drag_strength,
                    global_direction: input.global_direction,
                    global_speed: input.global_speed,
                },
            );
        } else {
            self.mpm.clear_wind_field(device);
        }
        true
    }

    /// Apply deferred `ctx.wind.*` actions emitted by Luau scripts during Play mode.
    pub fn apply_script_wind_actions(&mut self, actions: &[crate::script_shim::ScriptWindAction]) {
        use crate::script_shim::ScriptWindAction;
        if actions.is_empty() {
            return;
        }
        for act in actions {
            match *act {
                ScriptWindAction::SetGlobal { direction, speed } => {
                    if let Some(ref mut pw) = self.play_world {
                        if let Some((wid, _)) = find_active_wind_field(pw) {
                            if let Some(e) = pw.hecs_entity(wid) {
                                if let Ok(mut wf) = pw.ecs.get::<&mut WindFieldComp>(e) {
                                    wf.global_direction = direction;
                                    wf.global_speed = speed;
                                    wf.sanitize();
                                }
                            }
                        }
                    }
                    self.wind_state.config.global_direction = direction;
                    self.wind_state.config.global_speed = speed;
                    self.wind_state.config.sanitize();
                }
                ScriptWindAction::SetGuidingTarget { target, weight } => {
                    if let Some(ref mut pw) = self.play_world {
                        if let Some((wid, _)) = find_active_wind_field(pw) {
                            if let Some(e) = pw.hecs_entity(wid) {
                                if let Ok(mut wf) = pw.ecs.get::<&mut WindFieldComp>(e) {
                                    wf.guiding_target = target;
                                    wf.guiding_weight = weight;
                                    wf.sanitize();
                                }
                            }
                        }
                    }
                    self.wind_state.config.guiding_target = target;
                    self.wind_state.config.guiding_weight = weight;
                    self.wind_state.config.sanitize();
                }
                ScriptWindAction::AddImpulse {
                    pos,
                    dir,
                    strength,
                    radius,
                    ttl,
                } => {
                    self.add_wind_impulse(pos, dir, strength, radius, ttl);
                }
            }
        }
    }

    /// Encode God-of-War Spring-Damper foliage bending pre-pass into `encoder`.
    pub fn encode_wind_foliage_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
    ) -> bool {
        if !self.gpu_wind_foliage.needs_pass() {
            return false;
        }
        let cfg = &self.wind_state.config;
        let params = WindFoliageFrameParams {
            origin_min: self.wind_state.origin_min().to_array(),
            voxel_size: cfg.voxel_size,
            grid_dims: self.gpu_wind.dims(),
            dt: dt.clamp(0.001, 0.05),
            global_direction: cfg.global_direction,
            global_speed: cfg.global_speed,
            sim_time: self.wind_state.sim_time,
            gust_strength: cfg.gust_strength,
            gust_frequency: cfg.gust_frequency,
            gust_wavelength: cfg.gust_wavelength,
        };
        self.gpu_wind_foliage
            .encode_pass(device, queue, encoder, &self.pool, &self.gpu_wind, &params)
    }
}
