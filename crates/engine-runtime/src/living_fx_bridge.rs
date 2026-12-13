//! Live Destruction & Elemental Chemistry Visual Bridge (`LivingFxRuntime`).
//! Translates voxel fracture debris, secondary explosions, falling debris ground impacts,
//! and all 10 `ChemistryEventKind` phase transitions into:
//! - Physical bouncing voxel micro-debris chunks (`VfxSimulator::spawn_micro_debris`)
//! - Stylized BotW/HD-2D multi-layer elemental VFX (`blast_fireball`, `chem_flame_plume`,
//!   `chem_steam_burst`, `chem_frost_shatter`, `chem_electric_burst`, `wood_splinters`, `dust_puff`)
//! - Procedural 3D jagged lightning bolts (`VfxSimulator::spawn_lightning_bolt`)
//! - Transient flickering dynamic `PointLight`s (fire glow, blast flash, lightning flash)
//! - Transient procedural Smolder volumetric smoke/fire/steam plumes (`SceneVolumeItem`)

use crate::host::EngineHost;
use engine_chemistry::{ChemistryEvent, ChemistryEventKind, EnvironmentFieldGrid};
use engine_core::lighting::{LocalLightKind, SceneLightingInput, SceneLocalLight};
use engine_destruct::{MicroDebrisSpec, VoxelMaterialKind};
use engine_ecs::components::{EffectiveActive, EntityId, GlobalTransform};
use engine_ecs::world::GameWorld;
use engine_gas::AbilitySystemComp;
use engine_render::volume::{SceneVolumeInput, SceneVolumeItem, VOL_SOURCE_PROCEDURAL};
use engine_terrain::TerrainComp;
use engine_volume::VolumeStylizeMode;
use glam::{Mat4, Vec3};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

const MAX_TRANSIENT_LIGHTS: usize = 6;
const MAX_TRANSIENT_VOLUMES: usize = 4;
const MAX_PENDING_IMPACTS: usize = 24;

#[derive(Clone, Debug)]
pub struct TransientFxLight {
    pub pos: Vec3,
    pub color_srgb: [f32; 3],
    pub peak_intensity: f32,
    pub radius: f32,
    pub age: f32,
    pub ttl: f32,
    pub flicker_hz: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TransientVolumeKind {
    FireSmokePlume,
    SteamCloud,
}

#[derive(Clone, Debug)]
pub struct TransientFxVolume {
    pub id: u64,
    pub pos: Vec3,
    pub base_scale: Vec3,
    pub kind: TransientVolumeKind,
    pub age: f32,
    pub ttl: f32,
}

#[derive(Clone, Debug)]
pub struct ScheduledDebrisImpact {
    pub land_pos: Vec3,
    pub remaining_sec: f32,
    pub color: [u8; 3],
    pub scale: f32,
}

/// World-space destruction visual payload emitted by `apply_destruct_blasts_cpu`.
#[derive(Clone, Debug, Default)]
pub struct DestructFxBatch {
    pub blast_sites: Vec<(Vec3, f32, Option<VoxelMaterialKind>, bool)>,
    pub debris_chunks: Vec<(Vec3, Vec3, [u8; 3], f32)>,
    pub secondary_sites: Vec<Vec3>,
    pub falling_islands: Vec<(Vec3, Vec3, usize, [u8; 3])>,
}

#[derive(Clone, Debug, Default)]
pub struct LivingFxRuntime {
    pub lights: Vec<TransientFxLight>,
    pub volumes: Vec<TransientFxVolume>,
    pub pending_impacts: Vec<ScheduledDebrisImpact>,
    pub fire_plume_accum: f32,
    pub electric_arc_accum: f32,
    next_vol_id: u64,
}

impl LivingFxRuntime {
    pub fn reset(&mut self) {
        self.lights.clear();
        self.volumes.clear();
        self.pending_impacts.clear();
        self.fire_plume_accum = 0.0;
        self.electric_arc_accum = 0.0;
        self.next_vol_id = 0x7F00_0001;
    }

    pub fn push_light(
        &mut self,
        pos: Vec3,
        color_srgb: [f32; 3],
        peak_intensity: f32,
        radius: f32,
        ttl: f32,
        flicker_hz: f32,
    ) {
        if !pos.is_finite() || ttl <= 0.0 {
            return;
        }
        // Coalesce nearby lights of similar position to avoid crowding the 6-light budget
        for l in &mut self.lights {
            if l.pos.distance_squared(pos) < 1.8 * 1.8 {
                l.pos = l.pos.lerp(pos, 0.45);
                l.peak_intensity = l.peak_intensity.max(peak_intensity);
                l.radius = l.radius.max(radius);
                l.age = 0.0;
                l.ttl = l.ttl.max(ttl);
                return;
            }
        }
        if self.lights.len() >= MAX_TRANSIENT_LIGHTS {
            // Evict the oldest / most faded light
            if let Some((idx, _)) = self
                .lights
                .iter()
                .enumerate()
                .max_by(|a, b| (a.1.age / a.1.ttl).total_cmp(&(b.1.age / b.1.ttl)))
            {
                self.lights.remove(idx);
            }
        }
        self.lights.push(TransientFxLight {
            pos,
            color_srgb,
            peak_intensity,
            radius,
            age: 0.0,
            ttl,
            flicker_hz,
        });
    }

    pub fn push_volume(&mut self, pos: Vec3, base_scale: Vec3, kind: TransientVolumeKind, ttl: f32) {
        if !pos.is_finite() || ttl <= 0.0 {
            return;
        }
        for v in &mut self.volumes {
            if v.kind == kind && v.pos.distance_squared(pos) < 2.2 * 2.2 {
                v.age = (v.age * 0.4).min(v.ttl * 0.35);
                v.ttl = v.ttl.max(ttl);
                return;
            }
        }
        if self.volumes.len() >= MAX_TRANSIENT_VOLUMES {
            self.volumes.remove(0);
        }
        self.next_vol_id = self.next_vol_id.saturating_add(1).max(0x7F00_0001);
        self.volumes.push(TransientFxVolume {
            id: self.next_vol_id,
            pos,
            base_scale,
            kind,
            age: 0.0,
            ttl,
        });
    }

    pub fn schedule_impact(&mut self, land_pos: Vec3, remaining_sec: f32, color: [u8; 3], scale: f32) {
        if !land_pos.is_finite() || self.pending_impacts.len() >= MAX_PENDING_IMPACTS {
            return;
        }
        self.pending_impacts.push(ScheduledDebrisImpact {
            land_pos,
            remaining_sec: remaining_sec.clamp(0.18, 2.2),
            color,
            scale: scale.clamp(0.8, 2.8),
        });
    }

    pub fn step(&mut self, dt: f32) -> Vec<ScheduledDebrisImpact> {
        let h = dt.clamp(0.0, 0.1);
        for l in &mut self.lights {
            l.age += h;
        }
        self.lights.retain(|l| l.age < l.ttl);

        for v in &mut self.volumes {
            v.age += h;
        }
        self.volumes.retain(|v| v.age < v.ttl);

        let mut triggered = Vec::new();
        let mut keep = Vec::with_capacity(self.pending_impacts.len());
        for mut imp in self.pending_impacts.drain(..) {
            imp.remaining_sec -= h;
            if imp.remaining_sec <= 0.0 {
                triggered.push(imp);
            } else {
                keep.push(imp);
            }
        }
        self.pending_impacts = keep;
        triggered
    }

    pub fn append_lights(&self, input: &mut SceneLightingInput, sim_time: f32) {
        for l in &self.lights {
            let t = (l.age / l.ttl).clamp(0.0, 1.0);
            let env = if t < 0.12 {
                t / 0.12
            } else {
                (1.0 - (t - 0.12) / 0.88).powf(1.35)
            };
            let flicker = if l.flicker_hz > 0.1 {
                0.82 + 0.18 * (sim_time * l.flicker_hz * std::f32::consts::TAU + l.pos.x * 3.1).sin()
            } else {
                1.0
            };
            let intensity = (l.peak_intensity * env * flicker).max(0.0);
            if intensity < 0.08 {
                continue;
            }
            input.local_lights.push(SceneLocalLight {
                kind: LocalLightKind::Point,
                position: l.pos.to_array(),
                color_srgb: l.color_srgb,
                intensity,
                radius: l.radius,
                source_radius: 0.25,
                cast_shadows: false,
                ..SceneLocalLight::default()
            });
        }
    }

    pub fn append_volumes(&self, vol_input: &mut SceneVolumeInput) {
        if self.volumes.is_empty() {
            return;
        }
        let mut hasher = DefaultHasher::new();
        vol_input.signature.hash(&mut hasher);
        for v in &self.volumes {
            let t = (v.age / v.ttl).clamp(0.0, 1.0);
            let fade = if t < 0.15 {
                t / 0.15
            } else {
                (1.0 - (t - 0.15) / 0.85).clamp(0.0, 1.0)
            };
            if fade < 0.04 {
                continue;
            }
            let rise_y = match v.kind {
                TransientVolumeKind::FireSmokePlume => t * 2.1,
                TransientVolumeKind::SteamCloud => t * 1.5,
            };
            let grow = 0.72 + 0.68 * t;
            let scale = v.base_scale * grow;
            let center = v.pos + Vec3::Y * (rise_y + scale.y * 0.35);
            let model = Mat4::from_scale_rotation_translation(scale, glam::Quat::IDENTITY, center);

            let item = match v.kind {
                TransientVolumeKind::FireSmokePlume => SceneVolumeItem {
                    entity_id: v.id,
                    model,
                    source_kind: VOL_SOURCE_PROCEDURAL,
                    shape_or_sim_slot: 1, // Billowing plume shape
                    fbm_octaves: 3,
                    fbm_scale: 3.4,
                    scroll_vel: [0.35, -1.6, 0.15],
                    edge_softness: 0.28,
                    albedo: [0.16, 0.14, 0.15],
                    density_scale: 1.55 * fade,
                    absorption_scale: 0.85,
                    emissive_color: [1.0, 0.38, 0.06],
                    emissive_intensity: 0.85 * (1.0 - t).max(0.0),
                    blackbody_temp_k: 1650.0,
                    blackbody_intensity: 0.9 * (1.0 - t * 0.7).max(0.0),
                    phase_g_forward: 0.35,
                    phase_g_back: -0.15,
                    phase_lobe_blend: 0.7,
                    multi_scatter_strength: 0.45,
                    cast_volumetric_shadow: false,
                    receive_shadows: false,
                    stylize_mode: VolumeStylizeMode::default(),
                    sparse_frame: None,
                    voxel_size_local: 1.0 / 24.0,
                    sim_buoyancy: 2.0,
                    sim_vorticity: 1.5,
                    sim_dissipation: 0.95,
                    sim_fuel_rate: 0.0,
                    sim_emitter_radius: 0.25,
                    is_mpm_inject: false,
                    mpm_splat_radius: 0.25,
                    mpm_inject_density: 1.0,
                    ..Default::default()
                },
                TransientVolumeKind::SteamCloud => SceneVolumeItem {
                    entity_id: v.id,
                    model,
                    source_kind: VOL_SOURCE_PROCEDURAL,
                    shape_or_sim_slot: 0, // Soft puffy cloud sphere
                    fbm_octaves: 3,
                    fbm_scale: 2.8,
                    scroll_vel: [0.22, -1.1, 0.12],
                    edge_softness: 0.34,
                    albedo: [0.92, 0.96, 1.0],
                    density_scale: 1.35 * fade,
                    absorption_scale: 0.18,
                    emissive_color: [0.78, 0.90, 1.0],
                    emissive_intensity: 0.18 * fade,
                    blackbody_temp_k: 0.0,
                    blackbody_intensity: 0.0,
                    phase_g_forward: 0.45,
                    phase_g_back: -0.1,
                    phase_lobe_blend: 0.75,
                    multi_scatter_strength: 0.75,
                    cast_volumetric_shadow: false,
                    receive_shadows: false,
                    stylize_mode: VolumeStylizeMode::default(),
                    sparse_frame: None,
                    voxel_size_local: 1.0 / 24.0,
                    sim_buoyancy: 1.6,
                    sim_vorticity: 1.1,
                    sim_dissipation: 0.94,
                    sim_fuel_rate: 0.0,
                    sim_emitter_radius: 0.25,
                    is_mpm_inject: false,
                    mpm_splat_radius: 0.25,
                    mpm_inject_density: 1.0,
                    ..Default::default()
                },
            };

            v.id.hash(&mut hasher);
            ((t * 100.0) as u32).hash(&mut hasher);
            vol_input.volumes.push(item);
        }
        vol_input.signature = hasher.finish();
    }
}

fn find_primary_active_terrain(world: &GameWorld) -> Option<(engine_ecs::hecs::Entity, Mat4)> {
    let mut best: Option<(u64, engine_ecs::hecs::Entity, Mat4)> = None;
    for (e, (&id, &eff, &gt, _)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp)>()
        .iter()
    {
        if eff.0 && best.map(|(bid, _, _)| id.0 < bid).unwrap_or(true) {
            best = Some((id.0, e, gt.0));
        }
    }
    best.map(|(_, e, g)| (e, g))
}

#[inline]
fn safe_mat_and_inv(g: Mat4) -> (Mat4, Mat4) {
    if g.is_finite() && g.determinant().abs() > 1e-8 {
        (g, g.inverse())
    } else {
        (Mat4::IDENTITY, Mat4::IDENTITY)
    }
}

pub fn sample_terrain_y(world: &GameWorld, x: f32, z: f32) -> f32 {
    let Some((e, g)) = find_primary_active_terrain(world) else {
        return 0.0;
    };
    let Ok(tc) = world.ecs.get::<&TerrainComp>(e) else {
        return 0.0;
    };
    let grid = tc.grid_cow();
    let (m, inv) = safe_mat_and_inv(g);
    TerrainComp::sample_world_surface_with_grid(&grid, m, inv, x, z).0
}

pub fn push_local_debris_to_batch(
    batch: &mut DestructFxBatch,
    global: Mat4,
    specs: &[MicroDebrisSpec],
) {
    let sx = global.x_axis.truncate().length();
    let sy = global.y_axis.truncate().length();
    let sz = global.z_axis.truncate().length();
    let scale_avg = ((sx + sy + sz) / 3.0).max(0.25);
    for d in specs {
        let wp = global.transform_point3(Vec3::from(d.local_pos));
        let wv = global.transform_vector3(Vec3::from(d.vel));
        if wp.is_finite() && wv.is_finite() {
            batch.debris_chunks.push((
                wp,
                wv,
                d.color,
                (d.size * scale_avg * 1.15).clamp(0.10, 0.36),
            ));
        }
    }
}

impl EngineHost {
    /// Emit layered destruction visuals (flying micro-debris, material VFX, blast flash lights,
    /// Smolder smoke plumes, and scheduled landing dust/rubble impacts for falling rigid chunks).
    pub(crate) fn emit_destruct_fx_batch(&mut self, pw: &GameWorld, batch: &DestructFxBatch) {
        // 1. Spawn all flying voxel debris chunks with physical bounce
        for &(pos, vel, color, size) in &batch.debris_chunks {
            self.vfx.spawn_micro_debris(pos, vel, color, size);
        }

        // 2. Material-specific blast VFX + lights
        for &(center, radius, mat_opt, has_secondary) in &batch.blast_sites {
            let scale = (0.72 + radius * 0.24).clamp(0.75, 1.35);
            if has_secondary || mat_opt == Some(VoxelMaterialKind::Explosive) {
                let _ = self.vfx.spawn_recipe("blast_fireball", None, center, Vec3::Y, scale * 1.15);
                let _ = self.vfx.spawn_recipe("metal_sparks", None, center, Vec3::Y, scale);
                self.living_fx.push_light(
                    center + Vec3::Y * 0.6,
                    [1.0, 0.58, 0.16],
                    14.0,
                    7.5,
                    0.85,
                    22.0,
                );
                self.living_fx.push_volume(
                    center,
                    Vec3::new(1.8, 2.4, 1.8),
                    TransientVolumeKind::FireSmokePlume,
                    3.2,
                );
            } else {
                match mat_opt.unwrap_or(VoxelMaterialKind::Stone) {
                    VoxelMaterialKind::Wood => {
                        let _ = self.vfx.spawn_recipe("wood_splinters", None, center, Vec3::Y, scale * 1.25);
                        let _ = self.vfx.spawn_recipe("dust_puff", None, center, Vec3::Y, scale * 1.2);
                    }
                    VoxelMaterialKind::Ice | VoxelMaterialKind::Glass => {
                        let _ = self.vfx.spawn_recipe("chem_frost_shatter", None, center, Vec3::Y, scale * 1.1);
                    }
                    VoxelMaterialKind::Metal => {
                        let _ = self.vfx.spawn_recipe("metal_sparks", None, center, Vec3::Y, scale * 1.2);
                        let _ = self.vfx.spawn_recipe("dust_puff", None, center, Vec3::Y, scale);
                    }
                    _ => {
                        let _ = self.vfx.spawn_recipe("dust_puff", None, center, Vec3::Y, scale * 1.35);
                        let _ = self.vfx.spawn_recipe("metal_sparks", None, center, Vec3::Y, scale * 0.85);
                    }
                }
                self.living_fx.push_light(
                    center + Vec3::Y * 0.4,
                    [1.0, 0.78, 0.42],
                    7.5,
                    5.2,
                    0.35,
                    0.0,
                );
            }
        }

        // 3. Secondary explosive chain detonations (oil barrels!)
        for &sec_pos in batch.secondary_sites.iter().take(6) {
            let _ = self.vfx.spawn_recipe("blast_fireball", None, sec_pos, Vec3::Y, 1.45);
            self.living_fx.push_light(
                sec_pos + Vec3::Y * 0.7,
                [1.0, 0.52, 0.12],
                16.0,
                8.0,
                1.0,
                20.0,
            );
            self.living_fx.push_volume(
                sec_pos,
                Vec3::new(2.0, 2.8, 2.0),
                TransientVolumeKind::FireSmokePlume,
                3.6,
            );
        }

        // 4. Schedule ground-impact dust + secondary rubble splash for heavy falling Voronoi islands
        if !batch.falling_islands.is_empty() {
            let primary_terrain = find_primary_active_terrain(pw);
            let tc_guard = primary_terrain
                .and_then(|(e, _)| pw.ecs.get::<&TerrainComp>(e).ok());
            let cached_grid = tc_guard.as_ref().map(|tc| tc.grid_cow());
            let (tm, tinv) = primary_terrain
                .map(|(_, g)| safe_mat_and_inv(g))
                .unwrap_or((Mat4::IDENTITY, Mat4::IDENTITY));
            let sample_y = |wx: f32, wz: f32| -> f32 {
                cached_grid
                    .as_deref()
                    .map(|g| TerrainComp::sample_world_surface_with_grid(g, tm, tinv, wx, wz).0)
                    .unwrap_or(0.0)
            };
            for &(start_pos, vel, vox_count, color) in &batch.falling_islands {
                if vox_count < 18 {
                    continue;
                }
                let ground_y = sample_y(start_pos.x, start_pos.z);
                let h = (start_pos.y - ground_y).max(0.25);
                // Solve y(t) = h + vy*t - 0.5*g*t^2 = 0 with g = 9.81
                let vy = vel.y.max(0.0);
                let t_land = ((vy + (vy * vy + 2.0 * 9.81 * h).sqrt()) / 9.81).clamp(0.28, 1.6);
                let land_x = start_pos.x + vel.x * t_land * 0.75;
                let land_z = start_pos.z + vel.z * t_land * 0.75;
                let land_y = sample_y(land_x, land_z) + 0.15;
                let scale = (1.0 + (vox_count as f32 / 140.0)).clamp(1.1, 2.4);
                self.living_fx
                    .schedule_impact(Vec3::new(land_x, land_y, land_z), t_land, color, scale);
            }
        }
    }

    /// Consume all `ChemistryEvent`s + drive continuous 3D flame plumes, electric lightning bolts,
    /// billowing steam clouds, frost crystals, and flickering dynamic lights!
    pub(crate) fn emit_chemistry_visual_fx(
        &mut self,
        pw: &GameWorld,
        grid: &EnvironmentFieldGrid,
        events: &[ChemistryEvent],
        dt: f32,
    ) {
        let mut oil_flashes = 0usize;
        let mut ignitions = 0usize;
        let mut steam_bursts = 0usize;
        let mut frost_bursts = 0usize;
        let mut electric_arcs = 0usize;

        // Collect GAS target positions via sparse hecs query for dramatic lightning bolt chaining (e.g. RiverTargetSlime)
        let mut gas_pairs: Vec<(u64, Vec3)> = pw
            .ecs
            .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &AbilitySystemComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, &gt, _))| eff.0.then_some((id.0, gt.0.w_axis.truncate())))
            .collect();
        gas_pairs.sort_unstable_by_key(|&(id, _)| id);
        let gas_targets: Vec<Vec3> = gas_pairs.into_iter().map(|(_, p)| p).collect();

        // Cache primary active terrain ONCE for all reaction/plume/arc ground-height samples this tick
        let primary_terrain = find_primary_active_terrain(pw);
        let tc_guard = primary_terrain
            .and_then(|(e, _)| pw.ecs.get::<&TerrainComp>(e).ok());
        let cached_grid = tc_guard.as_ref().map(|tc| tc.grid_cow());
        let (tm, tinv) = primary_terrain
            .map(|(_, g)| safe_mat_and_inv(g))
            .unwrap_or((Mat4::IDENTITY, Mat4::IDENTITY));
        let sample_y = |wx: f32, wz: f32| -> f32 {
            cached_grid
                .as_deref()
                .map(|g| TerrainComp::sample_world_surface_with_grid(g, tm, tinv, wx, wz).0)
                .unwrap_or(0.0)
        };

        // 1. Discrete reaction events (all phase transitions!)
        for ev in events {
            let gy = sample_y(ev.pos_xz[0], ev.pos_xz[1]);
            let wpos = Vec3::new(ev.pos_xz[0], gy + 0.18, ev.pos_xz[1]);
            let sc = (0.85 + ev.intensity * 0.75).clamp(0.8, 1.8);

            match ev.kind {
                ChemistryEventKind::OilFlash if oil_flashes < 3 => {
                    oil_flashes += 1;
                    let _ = self.vfx.spawn_recipe("blast_fireball", None, wpos, Vec3::Y, sc * 1.15);
                    self.living_fx.push_light(
                        wpos + Vec3::Y * 0.7,
                        [1.0, 0.50, 0.10],
                        15.0,
                        8.0,
                        1.1,
                        20.0,
                    );
                    self.living_fx.push_volume(
                        wpos,
                        Vec3::new(1.9, 2.6, 1.9),
                        TransientVolumeKind::FireSmokePlume,
                        3.0,
                    );
                }
                ChemistryEventKind::Ignited if ignitions < 4 => {
                    ignitions += 1;
                    let _ = self.vfx.spawn_recipe("chem_flame_plume", None, wpos, Vec3::Y, sc);
                    self.living_fx.push_light(
                        wpos + Vec3::Y * 0.5,
                        [1.0, 0.48, 0.10],
                        9.0,
                        6.0,
                        0.9,
                        15.0,
                    );
                }
                ChemistryEventKind::SteamBurst if steam_bursts < 4 => {
                    steam_bursts += 1;
                    let _ = self.vfx.spawn_recipe("chem_steam_burst", None, wpos, Vec3::Y, sc * 1.15);
                    self.living_fx.push_volume(
                        wpos,
                        Vec3::new(1.8, 2.0, 1.8),
                        TransientVolumeKind::SteamCloud,
                        2.6,
                    );
                }
                ChemistryEventKind::Frozen if frost_bursts < 4 => {
                    frost_bursts += 1;
                    let _ = self.vfx.spawn_recipe("chem_frost_shatter", None, wpos, Vec3::Y, sc * 1.05);
                    self.living_fx.push_light(
                        wpos + Vec3::Y * 0.45,
                        [0.45, 0.90, 1.0],
                        7.0,
                        5.5,
                        0.7,
                        0.0,
                    );
                }
                ChemistryEventKind::IceMelted if steam_bursts < 4 => {
                    steam_bursts += 1;
                    let _ = self.vfx.spawn_recipe("chem_steam_burst", None, wpos, Vec3::Y, sc * 0.9);
                    let _ = self.vfx.spawn_recipe("water_splash", None, wpos, Vec3::Y, sc * 0.85);
                }
                ChemistryEventKind::ElectricArc if electric_arcs < 4 => {
                    electric_arcs += 1;
                    let _ = self.vfx.spawn_recipe("chem_electric_burst", None, wpos, Vec3::Y, sc * 1.15);
                    self.living_fx.push_light(
                        wpos + Vec3::Y * 0.65,
                        [0.32, 0.92, 1.0],
                        16.0,
                        8.5,
                        0.45,
                        32.0,
                    );
                    // Strike downward from air or arc to nearby GAS target!
                    let sky_start = wpos + Vec3::new(0.2, 2.8, -0.15);
                    self.vfx.spawn_lightning_bolt(sky_start, wpos, 0.32, 0.036);
                    for &tp in &gas_targets {
                        let d = tp.distance(wpos);
                        if d > 0.35 && d < 6.5 {
                            self.vfx.spawn_lightning_bolt(wpos + Vec3::Y * 0.25, tp + Vec3::Y * 0.45, 0.35, 0.032);
                        }
                    }
                }
                _ => {}
            }
        }

        // 2. Continuous 3D flame plumes + smoke + firelight over active burning zones
        self.living_fx.fire_plume_accum += dt;
        if self.living_fx.fire_plume_accum >= 0.11 {
            self.living_fx.fire_plume_accum = 0.0;
            let gx = grid.grid_x() as usize;
            let gz = grid.grid_z() as usize;
            let cs = grid.cell_size();
            let ox = grid.origin_x();
            let oz = grid.origin_z();
            let stride = ((gx.max(gz)) / 10).max(3);
            let mut burn_anchors: Vec<(Vec3, f32)> = Vec::new();
            let mut steam_anchors: Vec<Vec3> = Vec::new();

            let phase_x = ((grid.step_count as usize) * 3) % stride;
            let phase_z = ((grid.step_count as usize) * 5) % stride;
            for iz in (phase_z..gz).step_by(stride) {
                for ix in (phase_x..gx).step_by(stride) {
                    let c = grid.cells[iz * gx + ix];
                    let wx = ox + (ix as f32) * cs;
                    let wz = oz + (iz as f32) * cs;
                    if c.burn > 0.28 {
                        let gy = sample_y(wx, wz);
                        burn_anchors.push((Vec3::new(wx, gy + 0.14, wz), c.burn));
                    } else if c.temperature > 95.0 && (c.moisture > 0.30 || c.frost > 0.15) {
                        let gy = sample_y(wx, wz);
                        steam_anchors.push(Vec3::new(wx, gy + 0.18, wz));
                    }
                }
            }
            // Emit up to 8 lively 3D flame plumes + flickering warm firelight
            burn_anchors.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (idx, &(pos, burn_val)) in burn_anchors.iter().take(8).enumerate() {
                let sc = (0.85 + burn_val * 0.75).clamp(0.8, 1.6);
                let _ = self.vfx.spawn_recipe("chem_flame_plume", None, pos, Vec3::Y, sc);
                if idx < 2 {
                    self.living_fx.push_light(
                        pos + Vec3::Y * 0.75,
                        [1.0, 0.46, 0.08],
                        10.5 * burn_val.clamp(0.5, 1.0),
                        6.8,
                        0.45,
                        16.0,
                    );
                }
                if idx == 0 && burn_val > 0.62 {
                    self.living_fx.push_volume(
                        pos,
                        Vec3::new(1.7, 2.3, 1.7),
                        TransientVolumeKind::FireSmokePlume,
                        2.0,
                    );
                }
            }
            // Emit rising white steam at active hot-water / fire-vs-ice boundaries!
            for &spos in steam_anchors.iter().take(3) {
                let _ = self.vfx.spawn_recipe("chem_steam_burst", None, spos, Vec3::Y, 1.05);
                self.living_fx.push_volume(
                    spos,
                    Vec3::new(1.5, 1.8, 1.5),
                    TransientVolumeKind::SteamCloud,
                    1.8,
                );
            }
        }

        // 3. Continuous 3D crackling lightning arcs across active charged river/metal cells
        self.living_fx.electric_arc_accum += dt;
        if self.living_fx.electric_arc_accum >= 0.09 {
            self.living_fx.electric_arc_accum = 0.0;
            let gx = grid.grid_x() as usize;
            let gz = grid.grid_z() as usize;
            let cs = grid.cell_size();
            let ox = grid.origin_x();
            let oz = grid.origin_z();
            let stride = ((gx.max(gz)) / 12).max(2);
            let mut charged_pts: Vec<Vec3> = Vec::new();
            for iz in (0..gz).step_by(stride) {
                for ix in (0..gx).step_by(stride) {
                    let c = grid.cells[iz * gx + ix];
                    if c.charge > 0.22 {
                        let wx = ox + (ix as f32) * cs;
                        let wz = oz + (iz as f32) * cs;
                        let gy = sample_y(wx, wz);
                        charged_pts.push(Vec3::new(wx, gy + 0.30, wz));
                    }
                }
            }
            if charged_pts.len() >= 2 {
                let step_len = (charged_pts.len() / 4).max(1);
                let mut bolts_spawned = 0usize;
                for i in (0..charged_pts.len()).step_by(step_len) {
                    if bolts_spawned >= 3 {
                        break;
                    }
                    let a = charged_pts[i];
                    let b = charged_pts[(i + step_len) % charged_pts.len()];
                    if a.distance(b) > 0.5 && a.distance(b) < 7.5 {
                        self.vfx.spawn_lightning_bolt(a, b, 0.24, 0.032);
                        bolts_spawned += 1;
                    }
                }
                if let Some(&anchor) = charged_pts.first() {
                    let _ = self.vfx.spawn_recipe("chem_electric_burst", None, anchor, Vec3::Y, 0.95);
                    self.living_fx.push_light(
                        anchor + Vec3::Y * 0.6,
                        [0.28, 0.90, 1.0],
                        13.0,
                        7.5,
                        0.32,
                        36.0,
                    );
                    for &tp in &gas_targets {
                        let d = tp.distance(anchor);
                        if d > 0.3 && d < 6.5 {
                            self.vfx.spawn_lightning_bolt(anchor, tp + Vec3::Y * 0.5, 0.26, 0.036);
                        }
                    }
                }
            }
        }
    }

    /// Advance transient FX lights, volumes, and trigger ground-impact dust + secondary rubble.
    pub(crate) fn step_living_fx_runtime(&mut self, dt: f32) {
        let impacts = self.living_fx.step(dt);
        for imp in impacts {
            let _ = self.vfx.spawn_recipe("dust_puff", None, imp.land_pos, Vec3::Y, imp.scale * 1.35);
            // Burst 10 secondary ground-impact rubble chips radially outward
            for k in 0..10 {
                let ang = (k as f32) * (std::f32::consts::TAU / 10.0) + imp.land_pos.x * 1.7;
                let spd = 2.0 + ((k % 3) as f32) * 1.1;
                let vel = Vec3::new(ang.cos() * spd, 2.2 + ((k % 2) as f32) * 1.2, ang.sin() * spd);
                self.vfx.spawn_micro_debris(
                    imp.land_pos + Vec3::new(ang.cos() * 0.2, 0.12, ang.sin() * 0.2),
                    vel,
                    imp.color,
                    0.14 + ((k % 3) as f32) * 0.04,
                );
            }
        }
    }
}
