//! Pure-CPU deterministic VFX particle simulator + Tier-2 Transient Contact Mark ring pool.
//! Emits Dual-Track `SplatGpu` + `MaterialGpu` templates ready for `GpuSplatPool::update_live_overlay_with_materials`.

use crate::contacts::{ContactMarkDef, ContactMatrixAsset};
use crate::recipe::{
    AppearanceDef, EmitterShape, KinematicsDef, MAX_SUB_EMITTER_DEPTH, PaletteAlignMode,
    SubEmitterDef, SubEmitterTrigger, VfxRecipeAsset, VfxShadingMode,
};
use crate::ribbon::snap_rgb_if_needed;
use engine_core::palette::PalettePreset;
use engine_splat::components::{MaterialComp, ShadingModel};
use engine_splat::types::{
    AnimMode, FootprintShape, GpuInstance, MaterialGpu, SPLAT_KIND_VOLUMETRIC_MEDIA, SplatGpu,
    covariance_from_basis, pack_kind_footprint_mat, tangent_basis,
};
use glam::{Mat4, Vec3};
use std::collections::{HashMap, VecDeque};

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

#[derive(Clone, Debug)]
struct ActiveLayerState {
    elapsed: f32,
    rate_accum: f32,
    burst_cycles_fired: Vec<u32>,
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
struct LiveParticle {
    pos: Vec3,
    vel: Vec3,
    age: f32,
    lifetime: f32,
    base_size: f32,
    seed: u8,
    depth: u8,
    kin: KinematicsDef,
    app: AppearanceDef,
    sub_emitters: Vec<SubEmitterDef>,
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
}

#[derive(Clone, Debug)]
pub struct VfxSimulator {
    pub recipes: HashMap<String, VfxRecipeAsset>,
    pub contact_matrix: ContactMatrixAsset,
    pub max_particles: usize,
    pub max_contact_marks: usize,
    pub instances: Vec<ActiveVfxInstance>,
    particles: Vec<LiveParticle>,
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
        Self {
            recipes,
            contact_matrix: ContactMatrixAsset::default_gameplay_matrix(),
            max_particles: 8192,
            max_contact_marks: 512,
            instances: Vec::new(),
            particles: Vec::new(),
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
        self.particles.clear();
        self.transient_marks.clear();
        self.contact_cooldowns.clear();
        self.next_handle = 1;
        self.rng = FastRng::new(0xC0DE_C1A0);
    }

    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    pub fn contact_mark_count(&self) -> usize {
        self.transient_marks.len()
    }

    pub fn register_recipe(&mut self, key: impl Into<String>, recipe: VfxRecipeAsset) {
        let k = key.into();
        self.recipes.insert(recipe.name.clone(), recipe.clone());
        self.recipes.insert(k, recipe);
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
    }

    pub fn stop_instance(&mut self, handle: u64) {
        if let Some(inst) = self.instances.iter_mut().find(|i| i.handle == handle) {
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
    pub fn step<F>(&mut self, dt: f32, mut probe_solid: F)
    where
        F: FnMut(Vec3) -> Option<(f32, Vec3)>,
    {
        let dt = if dt.is_finite() { dt.clamp(0.0, 0.1) } else { 0.0 };
        if dt <= 0.0 {
            return;
        }

        let mut pending_sub_spawns: Vec<(String, Vec3, Vec3, f32, u8)> = Vec::new();
        let mut new_particles: Vec<LiveParticle> = Vec::new();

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
                        vel: dir * spd,
                        age: 0.0,
                        lifetime: life,
                        base_size: layer.appearance.base_size * inst.scale,
                        seed: (rng.next_u32() & 0xFF) as u8,
                        depth: inst.depth,
                        kin: layer.kinematics.clone(),
                        app: layer.appearance.clone(),
                        sub_emitters: layer.sub_emitters.clone(),
                    });
                }
            }
        }
        self.rng = rng;
        self.particles.extend(new_particles);

        // Prune finished non-looping instances
        self.instances.retain(|inst| {
            !inst.stopped
                && inst.recipe.layers.iter().enumerate().any(|(i, l)| {
                    l.emission.looping || inst.layer_states[i].elapsed <= l.emission.duration + 0.05
                })
        });

        // 2. Integrate live particles (gravity, drag, curl noise, world bounce, sub-emitters)
        let mut alive = Vec::with_capacity(self.particles.len());
        let mut rng2 = self.rng;
        for mut p in self.particles.drain(..) {
            p.age += dt;
            if p.age >= p.lifetime {
                if p.depth < MAX_SUB_EMITTER_DEPTH {
                    for sub in &p.sub_emitters {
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
            let age_t = (p.age / p.lifetime).clamp(0.0, 1.0);
            p.vel.y -= 9.81 * p.kin.gravity_mult * dt;
            if p.kin.drag > 0.0 {
                let damp = (1.0 - p.kin.drag * dt).clamp(0.0, 1.0);
                p.vel *= damp;
            }
            if p.kin.curl_noise_strength > 0.0 {
                let phase = p.age * 4.5 + p.seed as f32 * 0.13;
                let swirl = Vec3::new(phase.sin(), (phase * 0.7).cos() * 0.4, (phase * 1.3).cos());
                p.vel += swirl * (p.kin.curl_noise_strength * dt);
            }
            let speed_scale = p.kin.speed_over_life.eval(age_t).clamp(0.0, 4.0);
            p.pos += p.vel * (speed_scale * dt);

            if p.kin.collide_world {
                if let Some((sd, nrm)) = probe_solid(p.pos) {
                    if sd < p.base_size * 0.5 {
                        p.pos += nrm * (p.base_size * 0.5 - sd + 0.01);
                        let vn = p.vel.dot(nrm);
                        if vn < 0.0 {
                            let v_n = nrm * vn;
                            let v_t = p.vel - v_n;
                            p.vel = v_t * (1.0 - p.kin.friction.clamp(0.0, 1.0))
                                - v_n * p.kin.bounce.clamp(0.0, 1.0);
                            if p.depth < MAX_SUB_EMITTER_DEPTH {
                                for sub in &p.sub_emitters {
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
                            if p.kin.kill_on_hit {
                                continue;
                            }
                        }
                    }
                }
            }
            alive.push(p);
        }
        self.particles = alive;
        self.rng = rng2;

        // 3. Fire queued sub-emitters
        for (uri, pos, nrm, scale, depth) in pending_sub_spawns {
            if let Some(rec) = self.resolve_recipe(&uri) {
                self.spawn_recipe_internal(rec, pos, nrm, scale, depth);
            }
        }

        // 4. Age & expire Tier-2 transient contact marks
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
    /// transient contact marks, and caller-provided ribbon trails.
    pub fn build_overlay_splats(
        &self,
        palette: Option<&PalettePreset>,
        base_material_count: u16,
        base_instance_count: u32,
        ribbons: &[&crate::ribbon::RibbonTrailComp],
        sim_time: f32,
    ) -> VfxOverlayOutput {
        let mut out = VfxOverlayOutput::default();
        let has_ribbons = ribbons
            .iter()
            .any(|r| r.enabled && r.runtime.samples.len() >= 2);
        if self.particles.is_empty() && self.transient_marks.is_empty() && !has_ribbons {
            return out;
        }

        // Reserve 3 lightweight overlay MaterialGpu slots:
        // [0] = Track A OpaqueUnlit (bright pixel particles / opaque pixel slashes)
        // [1] = Track A OpaqueLit   (dust / wood splinters / transient contact marks)
        // [2] = Track B VolumetricGlow (translucent glowing sparks / embers / energy slashes)
        let mat_unlit = MaterialComp {
            shading_model: ShadingModel::Unlit,
            emissive_color: [1.0, 1.0, 1.0],
            emissive_intensity: 1.35,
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

        let slot_unlit = base_material_count;
        let slot_lit = base_material_count.saturating_add(1);
        let slot_vol = base_material_count.saturating_add(2);
        out.materials = vec![mat_unlit, mat_lit, mat_vol];

        // One shared identity GpuInstance with per-splat material slot flag enabled
        let inst_id = base_instance_count;
        let inst = GpuInstance::from_transform(0, Mat4::IDENTITY, true)
            .with_material_id(slot_lit as u32, true);
        out.instances.push(inst);

        // 1. Live VFX Particles
        for p in &self.particles {
            let t = (p.age / p.lifetime).clamp(0.0, 1.0);
            let sz = (p.base_size * p.app.size_over_life.eval(t)).clamp(0.012, 3.0);
            let alpha_curve = p.app.alpha_over_life.eval(t).clamp(0.0, 1.0);
            let rgba = p.app.color_over_life.eval_rgba8(t);
            let alpha = ((rgba[3] as f32 / 255.0) * alpha_curve).clamp(0.0, 1.0);
            if alpha < 0.04 {
                continue;
            }
            let rgb = snap_rgb_if_needed([rgba[0], rgba[1], rgba[2]], p.app.palette_align, palette);
            let is_vol = p.app.shading == VfxShadingMode::VolumetricGlow;
            let mat_slot = match p.app.shading {
                VfxShadingMode::OpaqueUnlit => slot_unlit,
                VfxShadingMode::OpaqueLit => slot_lit,
                VfxShadingMode::VolumetricGlow => slot_vol,
            };
            let ramp_id = match p.app.palette_align {
                PaletteAlignMode::LockColorRamp { ramp_id } => ramp_id.clamp(1, 7),
                _ => 0,
            };
            let kind_id = if is_vol {
                (p.app.outline_group_id & 0x7FFF) | SPLAT_KIND_VOLUMETRIC_MEDIA
            } else {
                p.app.outline_group_id & 0x7FFF
            };
            let speed = p.vel.length();
            let (t1, t2, nrm, s1, s2, sn) = if p.app.stretch_by_velocity > 0.0 && speed > 0.25 {
                let dir = p.vel / speed;
                let (b1, b2) = tangent_basis(dir);
                let stretch = (sz + speed * p.app.stretch_by_velocity).clamp(sz, sz * 6.0);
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
                p.app.footprint,
                p.seed,
                nrm,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            );
            sp.cov1_kind[3] = pack_kind_footprint_mat(kind_id, p.app.footprint, p.seed, mat_slot);
            out.splats.push(sp);
            out.inst_ids.push(inst_id);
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
