//! Pure-CPU deterministic VFX particle simulator + Tier-2 Transient Contact Mark ring pool.
//! Emits Dual-Track `SplatGpu` + `MaterialGpu` templates ready for `GpuSplatPool::update_live_overlay_with_materials`.

use crate::contacts::{ContactMarkDef, ContactMatrixAsset};
use crate::recipe::{
    AppearanceDef, EmitterShape, KinematicsDef, MAX_SUB_EMITTER_DEPTH, PaletteAlignMode,
    SubEmitterDef, SubEmitterTrigger, VfxRecipeAsset, VfxShadingMode,
};
use crate::ribbon::snap_rgb_if_needed;
use crate::system::{
    ParticleOrientation, SimTarget, VfxRendererDef, VfxSpawnModule, VfxSystemAsset,
    VfxUpdateModule,
};
use engine_core::palette::PalettePreset;
use engine_splat::components::{MaterialComp, ShadingModel};
use engine_splat::types::{
    AnimMode, FootprintShape, GpuInstance, MaterialGpu, SPLAT_KIND_VOLUMETRIC_MEDIA, SplatGpu,
    covariance_from_basis, pack_kind_footprint_mat, tangent_basis,
};
use glam::{Mat4, Vec3};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
struct FastRng(u32);

impl FastRng {
    fn new(seed: u32) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9).max(1))
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0
    }
    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        a + (b - a) * self.next_f32()
    }
}

/// Shared immutable runtime behavior per emitter/layer so spawning a particle performs a single
/// O(1) `Arc::clone` instead of deep-cloning curves, gradients, sub-emitters, and module lists.
#[derive(Clone, Debug)]
enum ParticleBehavior {
    Legacy {
        kin: KinematicsDef,
        app: AppearanceDef,
        sub_emitters: Vec<SubEmitterDef>,
    },
    Niagara {
        sub_emitters: Vec<SubEmitterDef>,
        update: Vec<VfxUpdateModule>,
        renderers: Vec<VfxRendererDef>,
        /// Precomputed `(max_points, sample_interval)` if a `ParticleTrailRendererDef` is attached.
        trail_spec: Option<(usize, f32)>,
        /// Precomputed `(freq_range, min_brightness)` if a `TwinkleAlpha` update module is attached.
        twinkle_spec: Option<([f32; 2], f32)>,
    },
}

impl ParticleBehavior {
    #[inline]
    fn sub_emitters(&self) -> &[SubEmitterDef] {
        match self {
            Self::Legacy { sub_emitters, .. } | Self::Niagara { sub_emitters, .. } => sub_emitters,
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveLayerState {
    elapsed: f32,
    rate_accum: f32,
    burst_cycles_fired: Vec<u32>,
    behavior: Arc<ParticleBehavior>,
}

#[derive(Clone, Debug)]
pub struct ActiveVfxInstance {
    pub handle: u64,
    pub recipe_name: String,
    pub recipe: VfxRecipeAsset,
    pub pos: Vec3,
    pub normal: Vec3,
    pub scale: f32,
    pub depth: u8,
    pub stopped: bool,
    layer_states: Vec<ActiveLayerState>,
}

#[derive(Clone, Debug)]
struct ActiveEmitterState {
    elapsed: f32,
    rate_accum: f32,
    burst_cycles_fired: Vec<u32>,
    live_count: u32,
    behavior: Arc<ParticleBehavior>,
}

#[derive(Clone, Debug)]
pub struct ActiveVfxSystemInstance {
    pub handle: u64,
    pub system_name: String,
    pub system: VfxSystemAsset,
    pub pos: Vec3,
    pub normal: Vec3,
    pub scale: f32,
    pub depth: u8,
    pub stopped: bool,
    emitter_states: Vec<ActiveEmitterState>,
}

#[derive(Clone, Debug)]
struct LiveParticle {
    pos: Vec3,
    prev_pos: Vec3,
    vel: Vec3,
    origin: Vec3,
    scale: f32,
    age: f32,
    lifetime: f32,
    base_size: f32,
    seed: u8,
    depth: u8,
    owner_handle: u64,
    owner_emitter_idx: u16,
    behavior: Arc<ParticleBehavior>,
    /// Smooth BoxWrapVolume boundary alpha attenuation `[0..1]`
    wrap_alpha: f32,
    /// Per-particle 3D trail history ring (O(1) `pop_front` / `push_back`)
    trail_points: VecDeque<Vec3>,
    trail_accum: f32,
}

#[derive(Clone, Debug)]
pub struct LiveLightningBolt {
    pub segments: Vec<(Vec3, Vec3, f32)>,
    pub age: f32,
    pub ttl: f32,
    pub seed: u32,
}

#[derive(Clone, Debug)]
pub struct TransientContactMark {
    pub pos: Vec3,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub radius: f32,
    pub streak_aspect: f32,
    pub color: [u8; 3],
    pub age: f32,
    pub ttl: f32,
    pub splat_count: u8,
    pub seed: u32,
}

#[derive(Clone, Debug, Default)]
pub struct VfxOverlayOutput {
    pub splats: Vec<SplatGpu>,
    pub inst_ids: Vec<u32>,
    pub instances: Vec<GpuInstance>,
    pub materials: Vec<MaterialGpu>,
    /// Per-splat world-space motion deltas `[prev_wp - cur_wp, bitcast(trail_rgb24 | (1<<24))]`, 1:1 with `splats`.
    pub motion_deltas: Vec<[f32; 4]>,
}

#[derive(Clone, Debug)]
pub struct VfxSimulator {
    pub recipes: HashMap<String, VfxRecipeAsset>,
    pub systems: HashMap<String, VfxSystemAsset>,
    pub contact_matrix: ContactMatrixAsset,
    pub max_particles: usize,
    pub max_contact_marks: usize,
    pub instances: Vec<ActiveVfxInstance>,
    pub system_instances: Vec<ActiveVfxSystemInstance>,
    particles: Vec<LiveParticle>,
    scratch_particles: Vec<LiveParticle>,
    scratch_new_particles: Vec<LiveParticle>,
    sys_handle_to_idx: HashMap<u64, usize>,
    pub lightning_bolts: Vec<LiveLightningBolt>,
    pub transient_marks: VecDeque<TransientContactMark>,
    contact_cooldowns: HashMap<(String, String, u8), f32>,
    next_handle: u64,
    rng: FastRng,
}

impl Default for VfxSimulator {
    fn default() -> Self {
        let mut recipes = HashMap::new();
        for p in VfxRecipeAsset::builtin_presets() {
            recipes.insert(p.name.clone(), p);
        }
        let mut systems = HashMap::new();
        for s in VfxSystemAsset::builtin_presets() {
            systems.insert(s.name.clone(), s);
        }
        Self {
            recipes,
            systems,
            contact_matrix: ContactMatrixAsset::default_gameplay_matrix(),
            max_particles: 8192,
            max_contact_marks: 512,
            instances: Vec::new(),
            system_instances: Vec::new(),
            particles: Vec::new(),
            scratch_particles: Vec::new(),
            scratch_new_particles: Vec::new(),
            sys_handle_to_idx: HashMap::new(),
            lightning_bolts: Vec::new(),
            transient_marks: VecDeque::new(),
            contact_cooldowns: HashMap::new(),
            next_handle: 1,
            rng: FastRng::new(0xC0DE_C1A0),
        }
    }
}

impl VfxSimulator {
    pub fn reset_runtime(&mut self) {
        self.instances.clear();
        self.system_instances.clear();
        self.particles.clear();
        self.scratch_particles.clear();
        self.scratch_new_particles.clear();
        self.sys_handle_to_idx.clear();
        self.lightning_bolts.clear();
        self.transient_marks.clear();
        self.contact_cooldowns.clear();
        self.next_handle = 1;
        self.rng = FastRng::new(0xC0DE_C1A0);
    }

    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    pub fn lightning_bolt_count(&self) -> usize {
        self.lightning_bolts.len()
    }

    /// Directly inject a physical bouncing voxel debris chunk (e.g. from `BlastResult::blast_debris`
    /// or `micro_debris`) into the live VFX simulator with world SDF bounce & friction.
    pub fn spawn_micro_debris(
        &mut self,
        world_pos: Vec3,
        world_vel: Vec3,
        color: [u8; 3],
        size: f32,
    ) {
        if self.particles.len() >= self.max_particles || !world_pos.is_finite() {
            return;
        }
        let vel = if world_vel.is_finite() {
            world_vel.clamp(Vec3::splat(-22.0), Vec3::splat(22.0))
        } else {
            Vec3::Y * 2.5
        };
        let life = self.rng.range(1.6, 2.9);
        let seed = (self.rng.next_u32() & 0xFF) as u8;
        let dark = [
            ((color[0] as f32) * 0.72) as u8,
            ((color[1] as f32) * 0.72) as u8,
            ((color[2] as f32) * 0.72) as u8,
            255,
        ];
        let chip_sigma = (size * 0.28).clamp(0.028, 0.068);
        self.particles.push(LiveParticle {
            pos: world_pos,
            prev_pos: world_pos,
            vel,
            origin: world_pos,
            scale: 1.0,
            age: 0.0,
            lifetime: life,
            base_size: chip_sigma,
            seed,
            depth: 0,
            owner_handle: 0,
            owner_emitter_idx: 0,
            behavior: Arc::new(ParticleBehavior::Legacy {
                kin: KinematicsDef {
                    lifetime_range: [life, life],
                    speed_range: [0.0, 0.0],
                    gravity_mult: 1.45,
                    drag: 0.25,
                    speed_over_life: engine_curve::Curve1D::constant(1.0),
                    curl_noise_strength: 0.0,
                    collide_world: true,
                    bounce: 0.36,
                    friction: 0.48,
                    kill_on_hit: false,
                    wind_influence: 0.35,
                },
                app: AppearanceDef {
                    base_size: chip_sigma,
                    size_over_life: engine_curve::Curve1D::linear(1.0, 0.85),
                    stretch_by_velocity: 0.0,
                    color_over_life: engine_curve::ColorGradient::two_tone(
                        [color[0], color[1], color[2], 255],
                        dark,
                    ),
                    alpha_over_life: engine_curve::Curve1D::linear(1.0, 0.92),
                    footprint: FootprintShape::Square,
                    shading: VfxShadingMode::OpaqueLit,
                    emissive_intensity: 0.0,
                    palette_align: PaletteAlignMode::SceneQuantize,
                    outline_group_id: 243,
                },
                sub_emitters: Vec::new(),
            }),
            wrap_alpha: 1.0,
            trail_points: VecDeque::new(),
            trail_accum: 0.0,
        });
    }

    /// Spawn a stylized 3D jagged lightning bolt (main trunk + side forks) rendered as bright
    /// cyan-white HDR bloom splat segments between `start` and `end`.
    pub fn spawn_lightning_bolt(&mut self, start: Vec3, end: Vec3, ttl: f32, thickness: f32) {
        if !start.is_finite() || !end.is_finite() {
            return;
        }
        let delta = end - start;
        let dist = delta.length();
        if dist < 0.08 {
            return;
        }
        if self.lightning_bolts.len() >= 48 {
            self.lightning_bolts.remove(0);
        }
        let dir = delta / dist;
        let (t1, t2) = tangent_basis(dir);
        let segs = ((dist * 3.8).ceil() as usize).clamp(6, 16);
        let jitter = (dist * 0.14).clamp(0.12, 0.65);
        let thick = thickness.clamp(0.016, 0.065);

        let mut pts = Vec::with_capacity(segs + 1);
        pts.push(start);
        for i in 1..segs {
            let u = i as f32 / segs as f32;
            let env = (u * std::f32::consts::PI).sin();
            let base = start.lerp(end, u);
            let j1 = self.rng.range(-1.0, 1.0) * jitter * env;
            let j2 = self.rng.range(-1.0, 1.0) * jitter * env;
            pts.push(base + t1 * j1 + t2 * j2 + Vec3::Y * (env * 0.25));
        }
        pts.push(end);

        let mut segments = Vec::with_capacity(segs + 6);
        for w in pts.windows(2) {
            segments.push((w[0], w[1], thick));
        }
        // Add 2 jagged side forks branching off the main lightning trunk
        for fork_i in [segs / 3, (segs * 2) / 3] {
            if let Some(&root) = pts.get(fork_i) {
                let fdir = (dir * 0.45
                    + t1 * self.rng.range(-1.0, 1.0)
                    + t2 * self.rng.range(-1.0, 1.0)
                    + Vec3::Y * self.rng.range(-0.3, 0.5))
                .normalize_or_zero();
                let flen = dist * self.rng.range(0.18, 0.34);
                let mid = root
                    + fdir * (flen * 0.5)
                    + t1 * self.rng.range(-0.18, 0.18)
                    + t2 * self.rng.range(-0.18, 0.18);
                let tip = root + fdir * flen;
                segments.push((root, mid, thick * 0.65));
                segments.push((mid, tip, thick * 0.48));
            }
        }

        let seed = self.rng.next_u32();
        self.lightning_bolts.push(LiveLightningBolt {
            segments,
            age: 0.0,
            ttl: ttl.clamp(0.08, 1.5),
            seed,
        });
    }

    pub fn contact_mark_count(&self) -> usize {
        self.transient_marks.len()
    }

    pub fn register_recipe(&mut self, key: impl Into<String>, recipe: VfxRecipeAsset) {
        let k = key.into();
        self.recipes.insert(recipe.name.clone(), recipe.clone());
        self.recipes.insert(k, recipe);
    }

    pub fn register_system(&mut self, key: impl Into<String>, system: VfxSystemAsset) {
        let k = key.into();
        self.systems.insert(system.name.clone(), system.clone());
        self.systems.insert(k, system);
    }

    pub fn resolve_system(&self, uri_or_name: &str) -> Option<VfxSystemAsset> {
        let trimmed = uri_or_name.trim();
        if let Some(s) = self.systems.get(trimmed) {
            return Some(s.clone());
        }
        let stem = trimmed
            .rsplit('/')
            .next()
            .unwrap_or(trimmed)
            .trim_end_matches(".vfx.ron")
            .trim_end_matches(".ron");
        self.systems.get(stem).cloned()
    }

    /// Spawn a Niagara-style `VfxSystemAsset` (automatically executes deterministic Prewarm if `prewarm_time > 0`).
    pub fn spawn_system(
        &mut self,
        uri_or_name: &str,
        inline: Option<VfxSystemAsset>,
        pos: Vec3,
        normal: Vec3,
        scale: f32,
    ) -> Option<u64> {
        let system = inline.or_else(|| self.resolve_system(uri_or_name))?;
        let prewarm = system.prewarm_time.clamp(0.0, 30.0);
        let step_dt = system.prewarm_step_dt.clamp(0.02, 0.25);
        let handle = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1);
        let nrm = normal.normalize_or_zero();
        let nrm = if nrm.length_squared() > 1e-5 { nrm } else { Vec3::Y };
        let emitter_states = system
            .emitters
            .iter()
            .map(|em| {
                let burst_count = em
                    .spawn_modules
                    .iter()
                    .filter(|m| matches!(m, VfxSpawnModule::Burst(_)))
                    .count();
                let trail_spec = em.renderers.iter().find_map(|r| match r {
                    VfxRendererDef::ParticleTrail(tr) => Some((
                        tr.max_points.clamp(2, 16) as usize,
                        tr.sample_interval.max(0.01),
                    )),
                    _ => None,
                });
                let twinkle_spec = em.update_modules.iter().find_map(|m| match m {
                    VfxUpdateModule::TwinkleAlpha {
                        freq_range,
                        min_brightness,
                    } => Some((*freq_range, *min_brightness)),
                    _ => None,
                });
                let behavior = if em.update_modules.is_empty() && em.renderers.is_empty() {
                    Arc::new(ParticleBehavior::Legacy {
                        kin: KinematicsDef::default(),
                        app: AppearanceDef::default(),
                        sub_emitters: em.sub_emitters.clone(),
                    })
                } else {
                    Arc::new(ParticleBehavior::Niagara {
                        sub_emitters: em.sub_emitters.clone(),
                        update: em.update_modules.clone(),
                        renderers: em.renderers.clone(),
                        trail_spec,
                        twinkle_spec,
                    })
                };
                ActiveEmitterState {
                    elapsed: 0.0,
                    rate_accum: 0.0,
                    burst_cycles_fired: vec![0; burst_count],
                    live_count: 0,
                    behavior,
                }
            })
            .collect();
        self.system_instances.push(ActiveVfxSystemInstance {
            handle,
            system_name: system.name.clone(),
            system,
            pos,
            normal: nrm,
            scale: if scale.is_finite() {
                scale.clamp(0.05, 50.0)
            } else {
                1.0
            },
            depth: 0,
            stopped: false,
            emitter_states,
        });
        // Deterministic prewarm so ambient 3D floating dust motes start at steady-state distribution on frame 0!
        if prewarm > 1e-3 {
            let steps = (prewarm / step_dt).ceil().min(120.0) as u32;
            for _ in 0..steps {
                self.step_with_wind(step_dt, |_| None, |_| (Vec3::ZERO, 0.0), 0.0);
            }
        }
        Some(handle)
    }

    pub fn resolve_recipe(&self, uri_or_name: &str) -> Option<VfxRecipeAsset> {
        let trimmed = uri_or_name.trim();
        if let Some(r) = self.recipes.get(trimmed) {
            return Some(r.clone());
        }
        // Try stem lookup (e.g. `res://vfx/metal_sparks.vfx.ron` -> `metal_sparks`)
        let stem = trimmed
            .rsplit('/')
            .next()
            .unwrap_or(trimmed)
            .trim_end_matches(".vfx.ron")
            .trim_end_matches(".ron");
        self.recipes.get(stem).cloned()
    }

    pub fn check_and_record_contact_cooldown(
        &mut self,
        surface_a: &str,
        surface_b: &str,
        kind_disc: u8,
        sim_time: f32,
        cooldown_sec: f32,
    ) -> bool {
        if cooldown_sec <= 0.0 {
            return true;
        }
        let key = (
            surface_a.to_ascii_lowercase(),
            surface_b.to_ascii_lowercase(),
            kind_disc,
        );
        if let Some(&last_t) = self.contact_cooldowns.get(&key) {
            if sim_time - last_t < cooldown_sec {
                return false;
            }
        }
        self.contact_cooldowns.insert(key, sim_time);
        true
    }

    pub fn spawn_recipe(
        &mut self,
        uri_or_name: &str,
        inline: Option<VfxRecipeAsset>,
        pos: Vec3,
        normal: Vec3,
        scale: f32,
    ) -> Option<u64> {
        let recipe = inline.or_else(|| self.resolve_recipe(uri_or_name))?;
        Some(self.spawn_recipe_internal(recipe, pos, normal, scale, 0))
    }

    fn spawn_recipe_internal(
        &mut self,
        recipe: VfxRecipeAsset,
        pos: Vec3,
        normal: Vec3,
        scale: f32,
        depth: u8,
    ) -> u64 {
        let handle = self.next_handle;
        self.next_handle = self.next_handle.saturating_add(1);
        let nrm = normal.normalize_or_zero();
        let nrm = if nrm.length_squared() > 1e-5 { nrm } else { Vec3::Y };
        let layer_states = recipe
            .layers
            .iter()
            .map(|l| ActiveLayerState {
                elapsed: 0.0,
                rate_accum: 0.0,
                burst_cycles_fired: vec![0; l.emission.bursts.len()],
                behavior: Arc::new(ParticleBehavior::Legacy {
                    kin: l.kinematics.clone(),
                    app: l.appearance.clone(),
                    sub_emitters: l.sub_emitters.clone(),
                }),
            })
            .collect();
        self.instances.push(ActiveVfxInstance {
            handle,
            recipe_name: recipe.name.clone(),
            recipe,
            pos,
            normal: nrm,
            scale: if scale.is_finite() {
                scale.clamp(0.05, 50.0)
            } else {
                1.0
            },
            depth,
            stopped: false,
            layer_states,
        });
        handle
    }

    pub fn update_instance_pose(&mut self, handle: u64, pos: Vec3, normal: Vec3) {
        if let Some(inst) = self.instances.iter_mut().find(|i| i.handle == handle) {
            inst.pos = pos;
            let n = normal.normalize_or_zero();
            if n.length_squared() > 1e-5 {
                inst.normal = n;
            }
        }
        if let Some(inst) = self.system_instances.iter_mut().find(|i| i.handle == handle) {
            inst.pos = pos;
            let n = normal.normalize_or_zero();
            if n.length_squared() > 1e-5 {
                inst.normal = n;
            }
        }
    }

    pub fn stop_instance(&mut self, handle: u64) {
        if let Some(inst) = self.instances.iter_mut().find(|i| i.handle == handle) {
            inst.stopped = true;
        }
        if let Some(inst) = self.system_instances.iter_mut().find(|i| i.handle == handle) {
            inst.stopped = true;
        }
    }

    pub fn spawn_contact_mark(
        &mut self,
        pos: Vec3,
        normal: Vec3,
        def: &ContactMarkDef,
        intensity: f32,
    ) {
        if !pos.is_finite() {
            return;
        }
        let nrm = normal.normalize_or_zero();
        let nrm = if nrm.length_squared() > 1e-5 { nrm } else { Vec3::Y };
        let (t1, t2) = tangent_basis(nrm);
        let ang = self.rng.range(0.0, std::f32::consts::TAU);
        let tan = (t1 * ang.cos() + t2 * ang.sin()).normalize_or_zero();
        if self.transient_marks.len() >= self.max_contact_marks {
            self.transient_marks.pop_front();
        }
        self.transient_marks.push_back(TransientContactMark {
            pos: pos + nrm * 0.018,
            normal: nrm,
            tangent: tan,
            radius: (def.radius * (0.7 + 0.45 * intensity)).clamp(0.04, 4.0),
            streak_aspect: def.streak_aspect.clamp(1.0, 8.0),
            color: def.color,
            age: 0.0,
            ttl: def.ttl_sec.clamp(0.5, 120.0),
            splat_count: def.splat_count.clamp(1, 32),
            seed: self.rng.next_u32(),
        });
    }

    /// Step all active VFX instances, particles, sub-emitters, and transient contact marks.
    /// `probe_solid(p)` optionally returns `(signed_dist, outward_normal)` for world particle bounces.
    pub fn step<F>(&mut self, dt: f32, probe_solid: F)
    where
        F: FnMut(Vec3) -> Option<(f32, Vec3)>,
    {
        self.step_with_wind(dt, probe_solid, |_| (Vec3::ZERO, 0.0), 0.0);
    }

    /// Step all active VFX instances & particles with unified 3D Wind Field coupling.
    /// `sample_wind(p)` returns `(wind_velocity, turbulence_intensity)`.
    pub fn step_with_wind<F, W>(
        &mut self,
        dt: f32,
        mut probe_solid: F,
        mut sample_wind: W,
        wind_drag: f32,
    ) where
        F: FnMut(Vec3) -> Option<(f32, Vec3)>,
        W: FnMut(Vec3) -> (Vec3, f32),
    {
        let dt = if dt.is_finite() { dt.clamp(0.0, 0.1) } else { 0.0 };
        if dt <= 0.0 {
            return;
        }

        let mut pending_sub_spawns: Vec<(String, Vec3, Vec3, f32, u8)> = Vec::new();
        let mut new_particles = std::mem::take(&mut self.scratch_new_particles);
        new_particles.clear();

        // 1. Emit new particles from active instances
        let max_p = self.max_particles;
        let current_p = self.particles.len();
        let mut rng = self.rng;

        for inst in &mut self.instances {
            if inst.stopped {
                continue;
            }
            for (li, layer) in inst.recipe.layers.iter().enumerate() {
                let st = &mut inst.layer_states[li];
                let prev_t = st.elapsed;
                st.elapsed += dt;
                let dur = layer.emission.duration.max(0.05);
                if st.elapsed > dur {
                    if layer.emission.looping {
                        st.elapsed %= dur;
                        st.burst_cycles_fired.fill(0);
                    } else if prev_t > dur {
                        continue;
                    }
                }

                let mut emit_count = 0usize;
                for (bi, burst) in layer.emission.bursts.iter().enumerate() {
                    let fired = st.burst_cycles_fired[bi];
                    if fired < burst.cycles {
                        let next_fire_t = burst.time + (fired as f32) * burst.interval.max(0.01);
                        if st.elapsed >= next_fire_t {
                            let c = if burst.count_max > burst.count_min {
                                burst.count_min
                                    + (rng.next_u32() % (burst.count_max - burst.count_min + 1))
                            } else {
                                burst.count_min
                            };
                            emit_count += c as usize;
                            st.burst_cycles_fired[bi] += 1;
                        }
                    }
                }
                if layer.emission.rate_over_time > 0.0 && (layer.emission.looping || st.elapsed <= dur)
                {
                    st.rate_accum += layer.emission.rate_over_time * dt;
                    let n = st.rate_accum.floor() as usize;
                    st.rate_accum -= n as f32;
                    emit_count += n;
                }

                let room = max_p.saturating_sub(current_p + new_particles.len());
                let to_spawn = emit_count.min(room);
                for _ in 0..to_spawn {
                    let (offset, dir) = sample_emitter_shape(&layer.shape, inst.normal, &mut rng);
                    let pos = inst.pos + offset * inst.scale;
                    let spd = rng.range(
                        layer.kinematics.speed_range[0],
                        layer.kinematics.speed_range[1],
                    ) * inst.scale;
                    let life = rng
                        .range(
                            layer.kinematics.lifetime_range[0],
                            layer.kinematics.lifetime_range[1],
                        )
                        .max(0.05);
                    if inst.depth < MAX_SUB_EMITTER_DEPTH {
                        for sub in &layer.sub_emitters {
                            if sub.trigger == SubEmitterTrigger::OnBirth
                                && rng.next_f32() <= sub.probability
                            {
                                pending_sub_spawns.push((
                                    sub.recipe_uri.clone(),
                                    pos,
                                    dir,
                                    inst.scale * 0.75,
                                    inst.depth + 1,
                                ));
                            }
                        }
                    }
                    new_particles.push(LiveParticle {
                        pos,
                        prev_pos: pos,
                        vel: dir * spd,
                        origin: inst.pos,
                        scale: inst.scale,
                        age: 0.0,
                        lifetime: life,
                        base_size: layer.appearance.base_size * inst.scale,
                        seed: (rng.next_u32() & 0xFF) as u8,
                        depth: inst.depth,
                        owner_handle: inst.handle,
                        owner_emitter_idx: li as u16,
                        behavior: Arc::clone(&st.behavior),
                        wrap_alpha: 1.0,
                        trail_points: VecDeque::new(),
                        trail_accum: 0.0,
                    });
                }
            }
        }

        // 1b. Emit new particles from Niagara-style `system_instances` (CPU emitters)
        for s_inst in &mut self.system_instances {
            if s_inst.stopped {
                continue;
            }
            for (ei, em) in s_inst.system.emitters.iter().enumerate() {
                if em.sim_target == SimTarget::GpuCompute {
                    continue;
                }
                let st = &mut s_inst.emitter_states[ei];
                let prev_t = st.elapsed;
                st.elapsed += dt;
                let dur = em.duration.max(0.05);
                if st.elapsed > dur {
                    if em.looping {
                        st.elapsed %= dur;
                        st.burst_cycles_fired.fill(0);
                    } else if prev_t > dur {
                        continue;
                    }
                }
                let mut emit_count = 0usize;
                let mut burst_cursor = 0usize;
                let mut ambient_fill = false;
                for sm in &em.spawn_modules {
                    match sm {
                        VfxSpawnModule::Rate { rate_per_sec } => {
                            if *rate_per_sec > 0.0 && (em.looping || st.elapsed <= dur) {
                                st.rate_accum += *rate_per_sec * dt;
                                let n = st.rate_accum.floor() as usize;
                                st.rate_accum -= n as f32;
                                emit_count += n;
                            }
                        }
                        VfxSpawnModule::Burst(burst) => {
                            if let Some(fired) = st.burst_cycles_fired.get_mut(burst_cursor) {
                                if *fired < burst.cycles {
                                    let next_fire_t =
                                        burst.time + (*fired as f32) * burst.interval.max(0.01);
                                    if st.elapsed >= next_fire_t {
                                        let c = if burst.count_max > burst.count_min {
                                            burst.count_min
                                                + (rng.next_u32()
                                                    % (burst.count_max - burst.count_min + 1))
                                        } else {
                                            burst.count_min
                                        };
                                        emit_count += c as usize;
                                        *fired += 1;
                                    }
                                }
                            }
                            burst_cursor += 1;
                        }
                        VfxSpawnModule::AmbientVolumeFill { target_count } => {
                            let target = (*target_count).min(em.max_particles);
                            if st.live_count < target {
                                emit_count += (target - st.live_count) as usize;
                                ambient_fill = true;
                            }
                        }
                    }
                }
                let emitter_room = (em.max_particles as usize).saturating_sub(st.live_count as usize);
                let global_room = max_p.saturating_sub(current_p + new_particles.len());
                let to_spawn = emit_count.min(emitter_room).min(global_room);
                let has_trail = matches!(
                    st.behavior.as_ref(),
                    ParticleBehavior::Niagara {
                        trail_spec: Some(_),
                        ..
                    }
                );
                let base_size = em
                    .renderers
                    .iter()
                    .find_map(|r| match r {
                        VfxRendererDef::Splat(s) => Some(s.base_size),
                        _ => None,
                    })
                    .unwrap_or(0.024);

                for _ in 0..to_spawn {
                    let (offset, dir) = sample_emitter_shape(&em.shape, s_inst.normal, &mut rng);
                    let pos = s_inst.pos + offset * s_inst.scale;
                    let spd = rng.range(em.speed_range[0], em.speed_range[1]) * s_inst.scale;
                    let life = rng.range(em.lifetime_range[0], em.lifetime_range[1]).max(0.1);
                    let init_age = if ambient_fill && prev_t <= 1e-4 {
                        rng.range(0.0, life * 0.85)
                    } else {
                        0.0
                    };
                    let trail_pts = if has_trail {
                        let mut d = VecDeque::with_capacity(8);
                        d.push_back(pos);
                        d
                    } else {
                        VecDeque::new()
                    };
                    st.live_count = st.live_count.saturating_add(1);
                    new_particles.push(LiveParticle {
                        pos,
                        prev_pos: pos,
                        vel: dir * spd,
                        origin: s_inst.pos,
                        scale: s_inst.scale,
                        age: init_age,
                        lifetime: life,
                        base_size: base_size * s_inst.scale,
                        seed: (rng.next_u32() & 0xFF) as u8,
                        depth: s_inst.depth,
                        owner_handle: s_inst.handle,
                        owner_emitter_idx: ei as u16,
                        behavior: Arc::clone(&st.behavior),
                        wrap_alpha: 1.0,
                        trail_points: trail_pts,
                        trail_accum: 0.0,
                    });
                }
            }
        }
        self.rng = rng;
        self.particles.extend(new_particles.drain(..));
        self.scratch_new_particles = new_particles;

        // Prune finished non-looping instances
        self.instances.retain(|inst| {
            !inst.stopped
                && inst.recipe.layers.iter().enumerate().any(|(i, l)| {
                    l.emission.looping || inst.layer_states[i].elapsed <= l.emission.duration + 0.05
                })
        });
        self.system_instances.retain(|inst| {
            !inst.stopped
                && inst.system.emitters.iter().enumerate().any(|(i, em)| {
                    em.looping || inst.emitter_states[i].elapsed <= em.duration + 0.05
                })
        });

        // Build O(1) handle -> system_instances index map & reset live counts before particle integration
        let mut handle_map = std::mem::take(&mut self.sys_handle_to_idx);
        handle_map.clear();
        for (idx, s_inst) in self.system_instances.iter_mut().enumerate() {
            handle_map.insert(s_inst.handle, idx);
            for st in &mut s_inst.emitter_states {
                st.live_count = 0;
            }
        }

        // 2. Integrate live particles (legacy kinematics OR Niagara composable update stack)
        let mut alive = std::mem::take(&mut self.scratch_particles);
        alive.clear();
        let mut rng2 = self.rng;
        for mut p in self.particles.drain(..) {
            p.age += dt;
            if p.age >= p.lifetime {
                if p.depth < MAX_SUB_EMITTER_DEPTH {
                    for sub in p.behavior.sub_emitters() {
                        if sub.trigger == SubEmitterTrigger::OnDeath
                            && rng2.next_f32() <= sub.probability
                        {
                            pending_sub_spawns.push((
                                sub.recipe_uri.clone(),
                                p.pos,
                                Vec3::Y,
                                0.7,
                                p.depth + 1,
                            ));
                        }
                    }
                }
                continue;
            }
            p.prev_pos = p.pos;
            let age_t = (p.age / p.lifetime).clamp(0.0, 1.0);
            let mut alive_this = true;
            match &*p.behavior {
                ParticleBehavior::Niagara {
                    update, trail_spec, ..
                } => {
                    // Keep emitter origin synced in O(1) if owner instance moved
                    let owner_idx = handle_map.get(&p.owner_handle).copied();
                    if let Some(oi) = owner_idx {
                        p.origin = self.system_instances[oi].pos;
                    }
                    let mut speed_scale = 1.0f32;
                    let mut wrap_box: Option<(Vec3, f32)> = None;
                    let mut sdf_col: Option<(f32, f32, bool)> = None;
                    for m in update {
                        match m {
                            VfxUpdateModule::Gravity { scale } => {
                                p.vel.y -= 9.81 * scale * dt;
                            }
                            VfxUpdateModule::Drag { linear } => {
                                let damp = (1.0 - linear * dt).clamp(0.0, 1.0);
                                p.vel *= damp;
                            }
                            VfxUpdateModule::WindField {
                                coupling,
                                turbulence_gain,
                            } => {
                                if *coupling > 1e-4 {
                                    let (w_vel, w_turb) = sample_wind(p.pos);
                                    let eff_drag = wind_drag.max(0.45);
                                    let c = (coupling * eff_drag * dt).clamp(0.0, 0.85);
                                    p.vel += (w_vel - p.vel) * c;
                                    if w_turb > 1e-3 && *turbulence_gain > 1e-4 {
                                        let ph = p.age * 5.2 + p.seed as f32 * 0.27;
                                        let jit = Vec3::new(
                                            ph.sin(),
                                            (ph * 0.85).cos() * 0.5,
                                            (ph * 1.17).cos(),
                                        );
                                        p.vel += jit * (w_turb * turbulence_gain * 0.35 * dt);
                                    }
                                }
                            }
                            VfxUpdateModule::CurlNoiseForce {
                                strength,
                                frequency,
                                pan_speed,
                            } => {
                                if *strength > 1e-5 {
                                    let sp = (p.pos - p.origin) * frequency.max(0.05)
                                        + Vec3::from(*pan_speed) * p.age
                                        + Vec3::splat(p.seed as f32 * 0.037);
                                    let cx = sp.y.sin() * sp.z.cos()
                                        - (sp.y * 1.37 + 1.1).cos() * (sp.x * 0.83).sin();
                                    let cy = sp.z.sin() * sp.x.cos()
                                        - (sp.z * 1.29 + 2.3).cos() * (sp.y * 0.91).sin();
                                    let cz = sp.x.sin() * sp.y.cos()
                                        - (sp.x * 1.19 + 3.7).cos() * (sp.z * 0.79).sin();
                                    p.vel += Vec3::new(cx, cy * 0.65, cz) * (*strength * dt);
                                }
                            }
                            VfxUpdateModule::VortexForce {
                                axis,
                                pull_strength,
                                swirl_strength,
                                radius,
                            } => {
                                let ax = Vec3::from(*axis).normalize_or_zero();
                                let ax = if ax.length_squared() > 1e-4 { ax } else { Vec3::Y };
                                let rel = p.pos - p.origin;
                                let radial = rel - ax * rel.dot(ax);
                                let d = radial.length();
                                if d > 1e-4 && d < radius.max(0.1) {
                                    let atten = 1.0 - d / radius.max(0.1);
                                    let r_dir = radial / d;
                                    let tang = ax.cross(r_dir).normalize_or_zero();
                                    p.vel += (tang * *swirl_strength - r_dir * *pull_strength)
                                        * (atten * dt);
                                }
                            }
                            VfxUpdateModule::PointAttractor {
                                local_offset,
                                strength,
                                falloff_radius,
                            } => {
                                let target = p.origin + Vec3::from(*local_offset) * p.scale;
                                let to_t = target - p.pos;
                                let d = to_t.length();
                                let r = falloff_radius.max(0.1);
                                if d > 1e-4 && d < r {
                                    let atten = 1.0 - d / r;
                                    p.vel += (to_t / d) * (*strength * atten * dt);
                                }
                            }
                            VfxUpdateModule::BoxWrapVolume {
                                half_extents,
                                edge_fade_frac,
                            } => {
                                wrap_box = Some((
                                    Vec3::from(*half_extents).max(Vec3::splat(0.1)) * p.scale,
                                    edge_fade_frac.clamp(0.02, 0.48),
                                ));
                            }
                            VfxUpdateModule::TwinkleAlpha { .. } => {}
                            VfxUpdateModule::SpeedOverLife { curve } => {
                                speed_scale *= curve.eval(age_t).clamp(0.0, 4.0);
                            }
                            VfxUpdateModule::SdfWorldCollision {
                                bounce,
                                friction,
                                kill_on_hit,
                            } => {
                                sdf_col = Some((*bounce, *friction, *kill_on_hit));
                            }
                        }
                    }
                    p.pos += p.vel * (speed_scale * dt);

                    // Apply BoxWrapVolume toroidal wrap + smooth edge fade (prevents trail jump across seam!)
                    p.wrap_alpha = 1.0;
                    if let Some((he, fade_frac)) = wrap_box {
                        let mut rel = p.pos - p.origin;
                        let mut wrapped = false;
                        for a in 0..3 {
                            let span = he[a] * 2.0;
                            if rel[a] > he[a] {
                                rel[a] -= span;
                                wrapped = true;
                            } else if rel[a] < -he[a] {
                                rel[a] += span;
                                wrapped = true;
                            }
                        }
                        if wrapped {
                            p.pos = p.origin + rel;
                            p.prev_pos = p.pos;
                            p.trail_points.clear();
                            p.trail_points.push_back(p.pos);
                        }
                        let mut min_edge = 1.0f32;
                        for a in 0..3 {
                            let norm_dist =
                                1.0 - (rel[a].abs() / he[a].max(1e-4)).clamp(0.0, 1.0);
                            let f = (norm_dist / fade_frac).clamp(0.0, 1.0);
                            min_edge = min_edge.min(f * f * (3.0 - 2.0 * f));
                        }
                        p.wrap_alpha = min_edge;
                    }

                    if let Some((bounce, friction, kill_on_hit)) = sdf_col {
                        if let Some((sd, nrm)) = probe_solid(p.pos) {
                            if sd < p.base_size * 0.5 {
                                p.pos += nrm * (p.base_size * 0.5 - sd + 0.01);
                                let vn = p.vel.dot(nrm);
                                if vn < 0.0 {
                                    let v_n = nrm * vn;
                                    let v_t = p.vel - v_n;
                                    p.vel = v_t * (1.0 - friction.clamp(0.0, 1.0))
                                        - v_n * bounce.clamp(0.0, 1.0);
                                    if kill_on_hit {
                                        alive_this = false;
                                    }
                                }
                            }
                        }
                    }

                    if alive_this {
                        // Record per-particle 3D trail history ring in O(1) via VecDeque
                        if let Some((max_pts, interval)) = *trail_spec {
                            p.trail_accum += dt;
                            if p.trail_accum >= interval {
                                p.trail_accum = 0.0;
                                p.trail_points.push_back(p.pos);
                                if p.trail_points.len() > max_pts {
                                    p.trail_points.pop_front();
                                }
                            } else if let Some(last) = p.trail_points.back_mut() {
                                *last = p.pos;
                            } else {
                                p.trail_points.push_back(p.pos);
                            }
                        }

                        if let Some(oi) = owner_idx {
                            if let Some(st) = self.system_instances[oi]
                                .emitter_states
                                .get_mut(p.owner_emitter_idx as usize)
                            {
                                st.live_count = st.live_count.saturating_add(1);
                            }
                        }
                    }
                }
                ParticleBehavior::Legacy {
                    kin, sub_emitters, ..
                } => {
                    p.vel.y -= 9.81 * kin.gravity_mult * dt;
                    if kin.drag > 0.0 {
                        let damp = (1.0 - kin.drag * dt).clamp(0.0, 1.0);
                        p.vel *= damp;
                    }
                    if kin.curl_noise_strength > 0.0 {
                        let phase = p.age * 4.5 + p.seed as f32 * 0.13;
                        let swirl =
                            Vec3::new(phase.sin(), (phase * 0.7).cos() * 0.4, (phase * 1.3).cos());
                        p.vel += swirl * (kin.curl_noise_strength * dt);
                    }
                    if wind_drag > 1e-4 && kin.wind_influence > 1e-4 {
                        let (w_vel, w_turb) = sample_wind(p.pos);
                        let couple = (kin.wind_influence * wind_drag * dt).clamp(0.0, 0.85);
                        p.vel += (w_vel - p.vel) * couple;
                        if w_turb > 1e-3 {
                            let phase = p.age * 6.8 + p.seed as f32 * 0.27;
                            let jitter = Vec3::new(
                                phase.sin(),
                                (phase * 0.9).cos() * 0.45,
                                (phase * 1.2).cos(),
                            );
                            p.vel += jitter * (w_turb * kin.wind_influence * 0.35 * dt);
                        }
                    }
                    let speed_scale = kin.speed_over_life.eval(age_t).clamp(0.0, 4.0);
                    p.pos += p.vel * (speed_scale * dt);

                    if kin.collide_world {
                        if let Some((sd, nrm)) = probe_solid(p.pos) {
                            if sd < p.base_size * 0.5 {
                                p.pos += nrm * (p.base_size * 0.5 - sd + 0.01);
                                let vn = p.vel.dot(nrm);
                                if vn < 0.0 {
                                    let v_n = nrm * vn;
                                    let v_t = p.vel - v_n;
                                    p.vel = v_t * (1.0 - kin.friction.clamp(0.0, 1.0))
                                        - v_n * kin.bounce.clamp(0.0, 1.0);
                                    if p.depth < MAX_SUB_EMITTER_DEPTH {
                                        for sub in sub_emitters {
                                            if sub.trigger == SubEmitterTrigger::OnCollision
                                                && rng2.next_f32() <= sub.probability
                                            {
                                                pending_sub_spawns.push((
                                                    sub.recipe_uri.clone(),
                                                    p.pos,
                                                    nrm,
                                                    0.65,
                                                    p.depth + 1,
                                                ));
                                            }
                                        }
                                    }
                                    if kin.kill_on_hit {
                                        alive_this = false;
                                    }
                                }
                            }
                        }
                    }
                    if alive_this {
                        if let Some(&oi) = handle_map.get(&p.owner_handle) {
                            if let Some(st) = self.system_instances[oi]
                                .emitter_states
                                .get_mut(p.owner_emitter_idx as usize)
                            {
                                st.live_count = st.live_count.saturating_add(1);
                            }
                        }
                    }
                }
            }
            if alive_this {
                alive.push(p);
            }
        }
        self.scratch_particles = std::mem::replace(&mut self.particles, alive);
        self.sys_handle_to_idx = handle_map;
        self.rng = rng2;

        // 3. Fire queued sub-emitters
        for (uri, pos, nrm, scale, depth) in pending_sub_spawns {
            if let Some(rec) = self.resolve_recipe(&uri) {
                self.spawn_recipe_internal(rec, pos, nrm, scale, depth);
            }
        }

        // 4. Age & expire 3D lightning bolts
        for b in &mut self.lightning_bolts {
            b.age += dt;
        }
        self.lightning_bolts.retain(|b| b.age < b.ttl);

        // 5. Age & expire Tier-2 transient contact marks
        for m in &mut self.transient_marks {
            m.age += dt;
        }
        while let Some(front) = self.transient_marks.front() {
            if front.age >= front.ttl {
                self.transient_marks.pop_front();
            } else {
                break;
            }
        }
    }

    /// Build overlay splats + dedicated Track A / Track B `MaterialGpu` templates for particles,
    /// 3D lightning bolts, transient contact marks, ribbon trails, and optional stylized Wind Streaks.
    pub fn build_overlay_splats(
        &self,
        palette: Option<&PalettePreset>,
        base_material_count: u16,
        base_instance_count: u32,
        ribbons: &[&crate::ribbon::RibbonTrailComp],
        sim_time: f32,
    ) -> VfxOverlayOutput {
        self.build_overlay_splats_with_wind(
            palette,
            base_material_count,
            base_instance_count,
            ribbons,
            &[],
            [224, 244, 255],
            sim_time,
        )
    }

    /// Build overlay splats including stylized Ghost-of-Tsushima Wind Streak streamlines.
    #[allow(clippy::too_many_arguments)]
    pub fn build_overlay_splats_with_wind(
        &self,
        palette: Option<&PalettePreset>,
        base_material_count: u16,
        base_instance_count: u32,
        ribbons: &[&crate::ribbon::RibbonTrailComp],
        wind_streaks: &[engine_wind::WindStreakLine],
        streak_color: [u8; 3],
        sim_time: f32,
    ) -> VfxOverlayOutput {
        let mut out = VfxOverlayOutput::default();
        let has_ribbons = ribbons
            .iter()
            .any(|r| r.enabled && r.runtime.samples.len() >= 2);
        let has_streaks = wind_streaks.iter().any(|s| s.points.len() >= 2 && s.alpha() > 0.04);
        if self.particles.is_empty()
            && self.lightning_bolts.is_empty()
            && self.transient_marks.is_empty()
            && !has_ribbons
            && !has_streaks
        {
            return out;
        }

        // Reserve 6 lightweight overlay MaterialGpu slots for crisp Stylized + HDR Bloom separation:
        // [0] = Track A OpaqueUnlit    (neutral crisp unlit pixels)
        // [1] = Track A OpaqueLit      (rubble debris / dust / wood splinters / smoke / steam / contact marks)
        // [2] = Track B VolumetricGlow (translucent glowing wisps)
        // [3] = Track A FireHot        (golden-orange HDR bloom for flames / blasts / embers)
        // [4] = Track A ElecHot        (high-voltage cyan-white HDR bloom for 3D lightning & sparks)
        // [5] = Track A FrostHot       (shimmering icy-cyan HDR bloom for frost crystals & shatter)
        let mat_unlit = MaterialComp {
            shading_model: ShadingModel::Unlit,
            emissive_color: [0.35, 0.35, 0.35],
            emissive_intensity: 0.45,
            roughness: 0.9,
            ..Default::default()
        }
        .to_gpu(false);
        let mat_lit = MaterialComp {
            shading_model: ShadingModel::DefaultLit,
            roughness: 0.85,
            ..Default::default()
        }
        .to_gpu(false);
        let mat_vol = MaterialComp {
            shading_model: ShadingModel::VolumetricMedia,
            emissive_color: [1.0, 0.92, 0.78],
            emissive_intensity: 1.9,
            vol_density: 1.6,
            vol_absorption: 0.25,
            vol_cast_shadow: false,
            vol_receive_shadows: false,
            ..Default::default()
        }
        .to_gpu(false);
        let mat_fire_hot = MaterialComp {
            shading_model: ShadingModel::Unlit,
            emissive_color: [1.0, 0.46, 0.08],
            emissive_intensity: 2.75,
            roughness: 0.9,
            ..Default::default()
        }
        .to_gpu(false);
        let mat_elec_hot = MaterialComp {
            shading_model: ShadingModel::Unlit,
            emissive_color: [0.24, 0.90, 1.0],
            emissive_intensity: 3.6,
            roughness: 0.9,
            ..Default::default()
        }
        .to_gpu(false);
        let mat_frost_hot = MaterialComp {
            shading_model: ShadingModel::Unlit,
            emissive_color: [0.48, 0.92, 1.0],
            emissive_intensity: 1.55,
            roughness: 0.9,
            ..Default::default()
        }
        .to_gpu(false);

        let slot_unlit = base_material_count;
        let slot_lit = base_material_count.saturating_add(1);
        let slot_vol = base_material_count.saturating_add(2);
        let slot_fire_hot = base_material_count.saturating_add(3);
        let slot_elec_hot = base_material_count.saturating_add(4);
        let slot_frost_hot = base_material_count.saturating_add(5);
        out.materials = vec![
            mat_unlit,
            mat_lit,
            mat_vol,
            mat_fire_hot,
            mat_elec_hot,
            mat_frost_hot,
        ];

        // One shared identity GpuInstance with per-splat material slot flag enabled
        let inst_id = base_instance_count;
        let inst = GpuInstance::from_transform(0, Mat4::IDENTITY, true)
            .with_material_id(slot_lit as u32, true);
        out.instances.push(inst);

        // 1. Live VFX Particles (both legacy recipes and Niagara modular renderers)
        let est_p = self.particles.len();
        out.splats.reserve(est_p);
        out.inst_ids.reserve(est_p);
        out.motion_deltas.reserve(est_p);
        let mut custom_mat_cache: HashMap<(u8, u32, u32, u32, u32), u16> = HashMap::new();
        let pack_trail_tag = |rgb: [u8; 3]| -> f32 {
            let bits = (rgb[0] as u32)
                | ((rgb[1] as u32) << 8)
                | ((rgb[2] as u32) << 16)
                | (1u32 << 24);
            f32::from_bits(bits)
        };

        for p in &self.particles {
            let t = (p.age / p.lifetime).clamp(0.0, 1.0);
            match p.behavior.as_ref() {
                ParticleBehavior::Niagara {
                    renderers,
                    twinkle_spec,
                    ..
                } => {
                    // Evaluate optional precomputed TwinkleAlpha shimmer
                    let twinkle = match *twinkle_spec {
                        Some((freq_range, min_brightness)) => {
                            let u_seed = (p.seed as f32) / 255.0;
                            let hz = freq_range[0] + (freq_range[1] - freq_range[0]) * u_seed;
                            let ph = u_seed * std::f32::consts::TAU;
                            let s = 0.5 + 0.5 * (p.age * hz * std::f32::consts::TAU + ph).sin();
                            let min_b = min_brightness.clamp(0.05, 1.0);
                            min_b + (1.0 - min_b) * s
                        }
                        None => 1.0,
                    };
                    let delta_wp = p.prev_pos - p.pos;

                    for renderer in renderers {
                        match renderer {
                            VfxRendererDef::Splat(sr) => {
                                let sz = (p.base_size * sr.size_over_life.eval(t))
                                    .clamp(sr.min_world_radius.max(0.004), 3.0);
                                let alpha_curve = sr.alpha_over_life.eval(t).clamp(0.0, 1.0);
                                let rgba = sr.color_over_life.eval_rgba8(t);
                                let alpha = ((rgba[3] as f32 / 255.0)
                                    * alpha_curve
                                    * p.wrap_alpha
                                    * twinkle)
                                    .clamp(0.0, 1.0);
                                if alpha < 0.04 {
                                    continue;
                                }
                                let rgb = snap_rgb_if_needed(
                                    [rgba[0], rgba[1], rgba[2]],
                                    sr.palette_align,
                                    palette,
                                );
                                let is_vol = sr.shading == VfxShadingMode::VolumetricGlow;
                                let mat_slot = match sr.shading {
                                    VfxShadingMode::OpaqueLit => slot_lit,
                                    VfxShadingMode::VolumetricGlow => slot_vol,
                                    VfxShadingMode::OpaqueUnlit | VfxShadingMode::OpaqueEmissive => {
                                        let key = (
                                            sr.shading as u8,
                                            (sr.emissive_color[0] * 100.0) as u32,
                                            (sr.emissive_color[1] * 100.0) as u32,
                                            (sr.emissive_color[2] * 100.0) as u32,
                                            (sr.emissive_intensity * 100.0) as u32,
                                        );
                                        if let Some(&slot) = custom_mat_cache.get(&key) {
                                            slot
                                        } else {
                                            let slot = base_material_count
                                                .saturating_add(out.materials.len() as u16);
                                            let custom_mat = MaterialComp {
                                                shading_model: ShadingModel::Unlit,
                                                emissive_color: sr.emissive_color,
                                                emissive_intensity: sr.emissive_intensity,
                                                roughness: 0.9,
                                                ..Default::default()
                                            }
                                            .to_gpu(false);
                                            out.materials.push(custom_mat);
                                            custom_mat_cache.insert(key, slot);
                                            slot
                                        }
                                    }
                                };
                                let ramp_id = match sr.palette_align {
                                    PaletteAlignMode::LockColorRamp { ramp_id } => ramp_id.clamp(1, 7),
                                    _ => 0,
                                };
                                let kind_id = if is_vol {
                                    (sr.outline_group_id & 0x7FFF) | SPLAT_KIND_VOLUMETRIC_MEDIA
                                } else {
                                    sr.outline_group_id & 0x7FFF
                                };
                                let speed = p.vel.length();
                                let (t1, t2, nrm, s1, s2, sn) = match sr.orientation {
                                    ParticleOrientation::VelocityStretched { factor, max_aspect }
                                        if factor > 0.0 && speed > 0.05 =>
                                    {
                                        let dir = p.vel / speed;
                                        let (b1, b2) = tangent_basis(dir);
                                        let stretch = (sz + speed * factor)
                                            .clamp(sz, sz * max_aspect.max(1.0));
                                        (dir, b1, b2, stretch, sz * 0.72, sz * 0.72)
                                    }
                                    ParticleOrientation::SpinningLeaf {
                                        spin_speed,
                                        flatness,
                                    } => {
                                        let a = p.age * spin_speed + p.seed as f32 * 0.37;
                                        let n = Vec3::new(a.cos(), (a * 0.7).sin(), a.sin())
                                            .normalize_or_zero();
                                        let n = if n.length_squared() > 1e-4 { n } else { Vec3::Y };
                                        let (b1, b2) = tangent_basis(n);
                                        (b1, b2, n, sz, sz * 0.82, sz * flatness.clamp(0.1, 1.0))
                                    }
                                    _ => (Vec3::X, Vec3::Z, Vec3::Y, sz, sz, sz),
                                };
                                let cov = covariance_from_basis(t1, t2, nrm, s1, s2, sn);
                                let mut sp = SplatGpu::new(
                                    p.pos,
                                    alpha.clamp(0.06, 1.0),
                                    cov,
                                    rgb,
                                    ramp_id,
                                    kind_id,
                                    sr.footprint,
                                    p.seed,
                                    nrm,
                                    AnimMode::Static,
                                    0.0,
                                    0.0,
                                    0.0,
                                );
                                sp.cov1_kind[3] =
                                    pack_kind_footprint_mat(kind_id, sr.footprint, p.seed, mat_slot);
                                out.splats.push(sp);
                                out.inst_ids.push(inst_id);
                                let md = if sr.write_velocity {
                                    [
                                        delta_wp.x,
                                        delta_wp.y,
                                        delta_wp.z,
                                        pack_trail_tag(sr.trail_color),
                                    ]
                                } else {
                                    [0.0; 4]
                                };
                                out.motion_deltas.push(md);
                            }
                            VfxRendererDef::ParticleTrail(tr) => {
                                if p.trail_points.len() < 2 || p.wrap_alpha < 0.05 {
                                    continue;
                                }
                                let n_segs = p.trail_points.len() - 1;
                                let t_rgb = snap_rgb_if_needed(
                                    tr.color_tint,
                                    PaletteAlignMode::SceneQuantize,
                                    palette,
                                );
                                let tr_slot = if tr.volumetric { slot_vol } else { slot_unlit };
                                for seg in 0..n_segs {
                                    let a = p.trail_points[seg];
                                    let b = p.trail_points[seg + 1];
                                    let seg_d = b - a;
                                    let len = seg_d.length();
                                    if len < 0.005 {
                                        continue;
                                    }
                                    let dir = seg_d / len;
                                    let (b1, b2) = tangent_basis(dir);
                                    let u = (seg as f32 + 0.5) / (n_segs as f32);
                                    let taper = if tr.taper_tail { u.clamp(0.15, 1.0) } else { 1.0 };
                                    let w_r = (p.base_size * tr.width_scale * taper).clamp(0.006, 0.25);
                                    let along = (len * 0.58).clamp(w_r, 0.45);
                                    let mid = (a + b) * 0.5;
                                    let cov = covariance_from_basis(dir, b1, b2, along, w_r, w_r * 0.8);
                                    let alpha = (0.72 * p.wrap_alpha * twinkle * taper).clamp(0.05, 1.0);
                                    let mut sp = if tr.volumetric {
                                        let mut vs = SplatGpu::new_volumetric(
                                            mid,
                                            alpha,
                                            cov,
                                            t_rgb,
                                            0,
                                            SPLAT_KIND_VOLUMETRIC_MEDIA,
                                            p.seed.wrapping_add(seg as u8 * 7),
                                            0.0,
                                            0.0,
                                            0.0,
                                            AnimMode::Static,
                                            0.0,
                                            0.0,
                                            0.0,
                                        );
                                        vs.cov1_kind[3] = pack_kind_footprint_mat(
                                            SPLAT_KIND_VOLUMETRIC_MEDIA,
                                            FootprintShape::SoftGaussian,
                                            p.seed.wrapping_add(seg as u8 * 7),
                                            tr_slot,
                                        );
                                        vs
                                    } else {
                                        let mut os = SplatGpu::new(
                                            mid,
                                            alpha,
                                            cov,
                                            t_rgb,
                                            0,
                                            248,
                                            FootprintShape::HardDisc,
                                            p.seed.wrapping_add(seg as u8 * 7),
                                            b2,
                                            AnimMode::Static,
                                            0.0,
                                            0.0,
                                            0.0,
                                        );
                                        os.cov1_kind[3] = pack_kind_footprint_mat(
                                            248,
                                            FootprintShape::HardDisc,
                                            p.seed.wrapping_add(seg as u8 * 7),
                                            tr_slot,
                                        );
                                        os
                                    };
                                    let _ = &mut sp;
                                    out.splats.push(sp);
                                    out.inst_ids.push(inst_id);
                                    out.motion_deltas.push([
                                        delta_wp.x,
                                        delta_wp.y,
                                        delta_wp.z,
                                        pack_trail_tag(tr.color_tint),
                                    ]);
                                }
                            }
                        }
                    }
                }
                ParticleBehavior::Legacy { app, .. } => {
                    let sz = (p.base_size * app.size_over_life.eval(t)).clamp(0.012, 3.0);
                    let alpha_curve = app.alpha_over_life.eval(t).clamp(0.0, 1.0);
                    let rgba = app.color_over_life.eval_rgba8(t);
                    let alpha = ((rgba[3] as f32 / 255.0) * alpha_curve).clamp(0.0, 1.0);
                    if alpha < 0.04 {
                        continue;
                    }
                    let rgb =
                        snap_rgb_if_needed([rgba[0], rgba[1], rgba[2]], app.palette_align, palette);
                    let is_vol = app.shading == VfxShadingMode::VolumetricGlow;
                    let mat_slot = match app.shading {
                        VfxShadingMode::OpaqueUnlit | VfxShadingMode::OpaqueEmissive => {
                            if app.emissive_intensity >= 1.8 {
                                if rgb[0] > rgb[2].saturating_add(35) {
                                    slot_fire_hot
                                } else if app.emissive_intensity >= 2.6 {
                                    slot_elec_hot
                                } else {
                                    slot_frost_hot
                                }
                            } else {
                                slot_unlit
                            }
                        }
                        VfxShadingMode::OpaqueLit => slot_lit,
                        VfxShadingMode::VolumetricGlow => slot_vol,
                    };
                    let ramp_id = match app.palette_align {
                        PaletteAlignMode::LockColorRamp { ramp_id } => ramp_id.clamp(1, 7),
                        _ => 0,
                    };
                    let kind_id = if is_vol {
                        (app.outline_group_id & 0x7FFF) | SPLAT_KIND_VOLUMETRIC_MEDIA
                    } else {
                        app.outline_group_id & 0x7FFF
                    };
                    let speed = p.vel.length();
                    let (t1, t2, nrm, s1, s2, sn) = if app.stretch_by_velocity > 0.0 && speed > 0.25 {
                        let dir = p.vel / speed;
                        let (b1, b2) = tangent_basis(dir);
                        let stretch = (sz + speed * app.stretch_by_velocity).clamp(sz, sz * 6.0);
                        (dir, b1, b2, stretch, sz * 0.72, sz * 0.72)
                    } else {
                        (Vec3::X, Vec3::Z, Vec3::Y, sz, sz, sz)
                    };
                    let cov = covariance_from_basis(t1, t2, nrm, s1, s2, sn);
                    let mut sp = SplatGpu::new(
                        p.pos,
                        alpha.clamp(0.06, 1.0),
                        cov,
                        rgb,
                        ramp_id,
                        kind_id,
                        app.footprint,
                        p.seed,
                        nrm,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    );
                    sp.cov1_kind[3] =
                        pack_kind_footprint_mat(kind_id, app.footprint, p.seed, mat_slot);
                    out.splats.push(sp);
                    out.inst_ids.push(inst_id);
                    let delta_wp = p.prev_pos - p.pos;
                    out.motion_deltas
                        .push([delta_wp.x, delta_wp.y, delta_wp.z, pack_trail_tag(rgb)]);
                }
            }
        }

        // 1b. Procedural 3D Jagged Lightning Bolts (crisp cyan-white HDR bloom segments)
        for bolt in &self.lightning_bolts {
            let life_t = (bolt.age / bolt.ttl).clamp(0.0, 1.0);
            let fade = (1.0 - life_t * life_t).clamp(0.0, 1.0);
            if fade < 0.08 {
                continue;
            }
            // High-frequency crackle flicker
            let flicker = 0.78 + 0.22 * ((sim_time * 62.0 + (bolt.seed & 0xFF) as f32).sin());
            let mut brng = FastRng::new(bolt.seed ^ ((sim_time * 30.0) as u32).wrapping_mul(1664525));
            for (seg_idx, &(a, b, thick)) in bolt.segments.iter().enumerate() {
                let delta = b - a;
                let len = delta.length();
                if len < 1e-4 {
                    continue;
                }
                let dir = delta / len;
                let (t1, t2) = tangent_basis(dir);
                let jitter = (t1 * brng.range(-1.0, 1.0) + t2 * brng.range(-1.0, 1.0)) * (thick * 0.35);
                let mid = (a + b) * 0.5 + jitter;
                let r_along = (len * 0.22).clamp(thick, 0.36);
                let r_perp = (thick * (0.75 + 0.35 * fade) * flicker).clamp(0.014, 0.055);
                let cov = covariance_from_basis(dir, t1, t2, r_along, r_perp, r_perp);
                let rgb = if (seg_idx & 1) == 0 {
                    [236, 252, 255]
                } else {
                    [110, 236, 255]
                };
                let seed = ((bolt.seed.wrapping_add(seg_idx as u32 * 29)) & 0xFF) as u8;
                let kind_id = 250u16;
                let mut sp = SplatGpu::new(
                    mid,
                    (0.98 * fade).clamp(0.15, 1.0),
                    cov,
                    rgb,
                    0,
                    kind_id,
                    FootprintShape::HardDisc,
                    seed,
                    t2,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                sp.cov1_kind[3] =
                    pack_kind_footprint_mat(kind_id, FootprintShape::HardDisc, seed, slot_elec_hot);
                out.splats.push(sp);
                out.inst_ids.push(inst_id);
            }
        }

        // 2. Dual-Track Ribbon Trails
        for rib in ribbons {
            let mat_slot = match rib.render_mode {
                crate::ribbon::RibbonRenderMode::OpaquePixelSlash => slot_unlit,
                crate::ribbon::RibbonRenderMode::VolumetricGlow => slot_vol,
            };
            let before = out.splats.len();
            rib.emit_splats(sim_time, palette, mat_slot, &mut out.splats);
            let added = out.splats.len() - before;
            out.inst_ids.extend(std::iter::repeat_n(inst_id, added));
        }

        // 3. Tier-2 Transient Contact Marks (surface-aligned scorch / scratch / footprint decals)
        for m in &self.transient_marks {
            let fade = if m.age > m.ttl * 0.75 {
                (1.0 - (m.age - m.ttl * 0.75) / (m.ttl * 0.25).max(0.05)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            if fade < 0.05 {
                continue;
            }
            let nrm = m.normal;
            let tan = m.tangent;
            let bitan = nrm.cross(tan).normalize_or_zero();
            let mut mrng = FastRng::new(m.seed);
            let count = m.splat_count as usize;
            let sub_r = (m.radius * 0.32).clamp(0.025, 0.45);
            for k in 0..count {
                let u = if count > 1 {
                    (k as f32 / (count - 1) as f32) * 2.0 - 1.0
                } else {
                    0.0
                };
                let along = u * m.radius * m.streak_aspect * 0.65;
                let across = mrng.range(-0.35, 0.35) * m.radius;
                let p = m.pos + tan * along + bitan * across;
                let s_along = sub_r * (0.9 + 0.35 * m.streak_aspect.min(3.0));
                let cov = covariance_from_basis(tan, bitan, nrm, s_along, sub_r, 0.012);
                let seed = ((m.seed.wrapping_add(k as u32 * 19)) & 0xFF) as u8;
                let kind_id = 247u16;
                let mut sp = SplatGpu::new(
                    p,
                    (0.92 * fade).clamp(0.08, 1.0),
                    cov,
                    m.color,
                    0,
                    kind_id,
                    FootprintShape::HardDisc,
                    seed,
                    nrm,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                sp.cov1_kind[3] =
                    pack_kind_footprint_mat(kind_id, FootprintShape::HardDisc, seed, slot_lit);
                out.splats.push(sp);
                out.inst_ids.push(inst_id);
            }
        }

        // 5. Ghost-of-Tsushima Stylized Wind Streak Ribbons (slender translucent glowing streamlines)
        let streak_rgb =
            snap_rgb_if_needed(streak_color, PaletteAlignMode::SceneQuantize, palette);
        for (si, line) in wind_streaks.iter().enumerate() {
            let line_alpha = line.alpha();
            if line.points.len() < 2 || line_alpha < 0.04 {
                continue;
            }
            let n_segs = line.points.len() - 1;
            for seg in 0..n_segs {
                let a = line.points[seg];
                let b = line.points[seg + 1];
                let delta = b - a;
                let len = delta.length();
                if len < 0.015 {
                    continue;
                }
                let dir = delta / len;
                let (t1, t2) = tangent_basis(dir);
                let u = (seg as f32 + 0.5) / (n_segs as f32);
                // Taper gracefully at tail & tip
                let taper = (u * std::f32::consts::PI).sin().clamp(0.18, 1.0);
                let w_r = (line.width * taper).clamp(0.014, 0.09);
                let along = (len * 0.62).clamp(w_r * 1.4, 0.55);
                let mid = (a + b) * 0.5;
                let cov = covariance_from_basis(dir, t1, t2, along, w_r, w_r * 0.7);
                let seed = ((si * 37 + seg * 13) & 0xFF) as u8;
                let mut sp = SplatGpu::new_volumetric(
                    mid,
                    (0.75 * line_alpha * taper).clamp(0.05, 1.4),
                    cov,
                    streak_rgb,
                    0,
                    SPLAT_KIND_VOLUMETRIC_MEDIA,
                    seed,
                    0.0,
                    0.0,
                    0.0,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                sp.cov1_kind[3] = pack_kind_footprint_mat(
                    SPLAT_KIND_VOLUMETRIC_MEDIA,
                    FootprintShape::SoftGaussian,
                    seed,
                    slot_vol,
                );
                out.splats.push(sp);
                out.inst_ids.push(inst_id);
            }
        }

        // Pad motion_deltas 1:1 for trailing bolts/ribbons/marks/wind streaks
        if out.motion_deltas.len() < out.splats.len() {
            out.motion_deltas.resize(out.splats.len(), [0.0; 4]);
        }

        out
    }
}

fn sample_emitter_shape(shape: &EmitterShape, normal: Vec3, rng: &mut FastRng) -> (Vec3, Vec3) {
    let nrm = normal.normalize_or_zero();
    let nrm = if nrm.length_squared() > 1e-5 { nrm } else { Vec3::Y };
    let (t1, t2) = tangent_basis(nrm);

    match shape {
        EmitterShape::Point | EmitterShape::Spline { .. } => {
            let dir = random_unit_vec(rng);
            (Vec3::ZERO, (dir + nrm * 0.35).normalize_or_zero())
        }
        EmitterShape::Sphere { radius, shell_only } => {
            let dir = random_unit_vec(rng);
            let r = if *shell_only {
                radius.max(0.01)
            } else {
                radius.max(0.01) * rng.next_f32().cbrt()
            };
            (dir * r, dir)
        }
        EmitterShape::Cone { angle_deg, radius } => {
            let max_rad = angle_deg.clamp(1.0, 175.0).to_radians() * 0.5;
            let phi = rng.range(0.0, std::f32::consts::TAU);
            let cos_a = rng.range(max_rad.cos(), 1.0);
            let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
            let dir = (nrm * cos_a + (t1 * phi.cos() + t2 * phi.sin()) * sin_a).normalize_or_zero();
            let r_off = radius.max(0.0) * rng.next_f32().sqrt();
            let off = (t1 * phi.cos() + t2 * phi.sin()) * r_off;
            (off, dir)
        }
        EmitterShape::Box { half_extents } => {
            let off = Vec3::new(
                rng.range(-half_extents[0], half_extents[0]),
                rng.range(-half_extents[1], half_extents[1]),
                rng.range(-half_extents[2], half_extents[2]),
            );
            (off, nrm)
        }
    }
}

fn random_unit_vec(rng: &mut FastRng) -> Vec3 {
    let z = rng.range(-1.0, 1.0);
    let a = rng.range(0.0, std::f32::consts::TAU);
    let r = (1.0 - z * z).max(0.0).sqrt();
    Vec3::new(r * a.cos(), z, r * a.sin())
}
