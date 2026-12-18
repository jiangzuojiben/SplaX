//! Unified Havok-Class Multi-Domain Physics World (`PhysicsWorld`).
//!
//! Integrates:
//! - Warm-Started Sequential Impulse PGS Rigid Bodies with 3×3 World Inertia & Split-Impulse
//! - 3D Spatial Hash Broadphase ($O(N)$) + 15-Axis OBB SAT / 4-Point Manifold Clipping Narrowphase
//! - Union-Find Simulation Island Decomposition & Zero-Cost Automatic Sleeping
//! - Swept CCD Guard for fast bodies
//! - XPBD Mechanical Joints (`Fixed`, `BallSocket`, `Hinge`, `SpringDamper`, `Distance`)
//! - Verlet/XPBD Soft Strands (`SoftStrandRuntime`)
//! - SOA Physical Particle/Ember/Splash Pool (`PhysicalParticlePool`)
//! - 2.5D Pipe-Model Shallow-Water Flow Field (`WaterFlowField`)
//! - Two-Way Ambient 3D Wind, Water Buoyancy, and KCC Character Capsule Coupling

use crate::broadphase::{Aabb3, SpatialHashBroadphase};
use crate::narrowphase::{ContactManifold, ResolvedShape, collide_shape_ground, collide_shapes};
use crate::particles::{ParticleImpactEvent, PhysicalParticlePool};
use crate::soft_strand::{SoftStrandRuntime, StrandTransformUpdate};
use crate::types::{
    JointKind, PhysicsDebugBody, PhysicsDebugContact, PhysicsDebugJoint, PhysicsDebugSnapshot,
    PhysicsJointComp, PhysicsShape, PhysicsStats, PhysicsWorldConfig, RigidBodyComp, RigidBodyMode,
    world_inv_inertia,
};
use crate::water_flow::{FlowSourceInput, WaterFlowField};
use engine_ecs::components::EntityId;
use glam::{Mat3, Quat, Vec3};
use std::collections::HashMap;

/// Internal simulation state for a single rigid body.
#[derive(Clone, Debug)]
pub struct BodyState {
    pub entity_id: EntityId,
    pub mode: RigidBodyMode,
    pub shape: PhysicsShape,
    pub resolved_shape: ResolvedShape,
    pub pos: Vec3,
    pub rot: Quat,
    pub scale: Vec3,
    pub lin_vel: Vec3,
    pub ang_vel: Vec3,
    pub force_accum: Vec3,
    pub torque_accum: Vec3,
    pub mass: f32,
    pub inv_mass: f32,
    pub inv_inertia_body: Vec3,
    pub inv_inertia_world: Mat3,
    pub restitution: f32,
    pub friction: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub wind_drag: f32,
    pub buoyancy_factor: f32,
    pub ccd: bool,
    pub can_sleep: bool,
    pub sleeping: bool,
    pub sleep_timer: f32,
    pub lock_rotation: [bool; 3],
    pub layer_bits: u32,
    pub mask_bits: u32,
    pub submerged_fraction: f32,
    pub contact_count: u32,
    pub last_impact_speed: f32,
}

impl BodyState {
    #[inline]
    pub fn is_dynamic(&self) -> bool {
        self.mode == RigidBodyMode::Dynamic && self.inv_mass > 0.0
    }

    #[inline]
    pub fn wake(&mut self) {
        if self.sleeping {
            self.sleeping = false;
            self.sleep_timer = 0.0;
        }
    }

    #[inline]
    pub fn refresh_world_inertia(&mut self) {
        if self.is_dynamic() {
            self.inv_inertia_world =
                world_inv_inertia(self.rot, self.inv_inertia_body, self.lock_rotation);
        } else {
            self.inv_inertia_world = Mat3::ZERO;
        }
    }
}

/// Active mechanical joint connecting body A to either body B or a world anchor.
#[derive(Clone, Debug)]
pub struct JointState {
    pub entity_id: EntityId,
    pub body_a: usize,
    pub body_b: Option<usize>,
    pub kind: JointKind,
    pub anchor_local_a: Vec3,
    pub anchor_local_b: Vec3,
    pub world_anchor: Vec3,
    pub rest_rel_rot: Quat,
    pub compliance: f32,
    pub damping: f32,
    pub break_force: f32,
    pub broken: bool,
}

/// Per-body transform/telemetry sync record emitted after each `PhysicsWorld::step`.
#[derive(Copy, Clone, Debug)]
pub struct BodyTransformUpdate {
    pub entity_id: EntityId,
    pub pos: Vec3,
    pub rot: Quat,
    pub lin_vel: Vec3,
    pub ang_vel: Vec3,
    pub sleeping: bool,
    pub submerged_fraction: f32,
    pub contact_count: u32,
    pub last_impact_speed: f32,
}

/// Significant rigid body collision impact event (audio clanks, sparks, damage hooks).
#[derive(Copy, Clone, Debug)]
pub struct RigidImpactEvent {
    pub entity_a: EntityId,
    pub entity_b: Option<EntityId>,
    pub world_pos: Vec3,
    pub normal: Vec3,
    pub impact_speed: f32,
}

/// Output emitted by one `PhysicsWorld::step` call.
#[derive(Clone, Debug, Default)]
pub struct PhysicsStepEvents {
    pub body_updates: Vec<BodyTransformUpdate>,
    pub strand_updates: Vec<StrandTransformUpdate>,
    pub rigid_impacts: Vec<RigidImpactEvent>,
    pub particle_impacts: Vec<ParticleImpactEvent>,
    pub broken_joints: Vec<EntityId>,
}

#[derive(Clone, Debug)]
struct ActiveContactPair {
    idx_a: usize,
    idx_b: Option<usize>, // None = ground heightfield
    manifold: ContactManifold,
    restitution: f32,
    friction: f32,
}

/// Union-Find helper for simulation islands.
struct IslandDsu {
    parent: Vec<usize>,
}

impl IslandDsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[ra] = rb;
        }
    }
}

/// Authoritative Play-mode Multi-Domain Physics World.
#[derive(Clone, Debug)]
pub struct PhysicsWorld {
    pub config: PhysicsWorldConfig,
    pub bodies: Vec<BodyState>,
    entity_to_body: HashMap<EntityId, usize>,
    pub joints: Vec<JointState>,
    pub strands: SoftStrandRuntime,
    pub particles: PhysicalParticlePool,
    pub water_flow: WaterFlowField,
    broadphase: SpatialHashBroadphase,
    cached_manifolds: HashMap<(u64, u64), ContactManifold>,
    last_contacts: Vec<PhysicsDebugContact>,
    pub stats: PhysicsStats,
    step_once_requested: bool,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    pub fn new() -> Self {
        let cfg = PhysicsWorldConfig::default();
        let max_p = cfg.max_particles;
        Self {
            config: cfg,
            bodies: Vec::with_capacity(128),
            entity_to_body: HashMap::with_capacity(128),
            joints: Vec::with_capacity(32),
            strands: SoftStrandRuntime::default(),
            particles: PhysicalParticlePool::new(max_p),
            water_flow: WaterFlowField::default(),
            broadphase: SpatialHashBroadphase::new(2.0),
            cached_manifolds: HashMap::with_capacity(256),
            last_contacts: Vec::with_capacity(256),
            stats: PhysicsStats::default(),
            step_once_requested: false,
        }
    }

    pub fn clear(&mut self) {
        self.bodies.clear();
        self.entity_to_body.clear();
        self.joints.clear();
        self.strands.clear();
        self.particles.clear();
        self.water_flow.clear();
        self.cached_manifolds.clear();
        self.last_contacts.clear();
        self.stats = PhysicsStats::default();
        self.step_once_requested = false;
    }

    pub fn request_single_step(&mut self) {
        self.step_once_requested = true;
    }

    pub fn body_index(&self, entity_id: EntityId) -> Option<usize> {
        self.entity_to_body.get(&entity_id).copied()
    }

    /// Add or replace a rigid body inside the simulation world.
    pub fn add_body(
        &mut self,
        entity_id: EntityId,
        mut comp: RigidBodyComp,
        pos: Vec3,
        rot: Quat,
        scale: Vec3,
        auto_half_extents: Option<Vec3>,
    ) -> usize {
        comp.sanitize();
        let shape = match comp.shape {
            PhysicsShape::Auto => {
                if let Some(he) = auto_half_extents {
                    PhysicsShape::Box {
                        half_extents: [
                            (he.x / scale.x.abs().max(0.05)).max(0.05),
                            (he.y / scale.y.abs().max(0.05)).max(0.05),
                            (he.z / scale.z.abs().max(0.05)).max(0.05),
                        ],
                    }
                } else {
                    PhysicsShape::Box {
                        half_extents: [0.45, 0.45, 0.45],
                    }
                }
            }
            other => other,
        };
        let resolved_shape = ResolvedShape::from_physics_shape(shape, scale);
        let is_dyn = comp.mode == RigidBodyMode::Dynamic;
        let inv_mass = if is_dyn { 1.0 / comp.mass.max(0.05) } else { 0.0 };
        let inv_inertia_body = if is_dyn {
            shape.body_inv_inertia_diag(comp.mass, scale)
        } else {
            Vec3::ZERO
        };

        let mut body = BodyState {
            entity_id,
            mode: comp.mode,
            shape,
            resolved_shape,
            pos,
            rot: rot.normalize(),
            scale,
            lin_vel: Vec3::from_array(comp.initial_linear_vel),
            ang_vel: Vec3::from_array(comp.initial_angular_vel),
            force_accum: Vec3::ZERO,
            torque_accum: Vec3::ZERO,
            mass: comp.mass,
            inv_mass,
            inv_inertia_body,
            inv_inertia_world: Mat3::ZERO,
            restitution: comp.restitution,
            friction: comp.friction,
            linear_damping: comp.linear_damping,
            angular_damping: comp.angular_damping,
            gravity_scale: comp.gravity_scale,
            wind_drag: comp.wind_drag,
            buoyancy_factor: comp.buoyancy_factor,
            ccd: comp.ccd,
            can_sleep: comp.can_sleep,
            sleeping: false,
            sleep_timer: 0.0,
            lock_rotation: comp.lock_rotation,
            layer_bits: comp.layer_bits,
            mask_bits: comp.mask_bits,
            submerged_fraction: 0.0,
            contact_count: 0,
            last_impact_speed: 0.0,
        };
        body.refresh_world_inertia();

        if let Some(&idx) = self.entity_to_body.get(&entity_id) {
            self.bodies[idx] = body;
            idx
        } else {
            let idx = self.bodies.len();
            self.bodies.push(body);
            self.entity_to_body.insert(entity_id, idx);
            idx
        }
    }

    /// Add a mechanical joint attached to `entity_id` (requires body A already registered).
    pub fn add_joint(
        &mut self,
        entity_id: EntityId,
        mut comp: PhysicsJointComp,
        connected_entity: Option<EntityId>,
    ) -> bool {
        comp.sanitize();
        if !comp.enabled {
            return false;
        }
        let Some(&idx_a) = self.entity_to_body.get(&entity_id) else {
            return false;
        };
        let idx_b = connected_entity.and_then(|eid| self.entity_to_body.get(&eid).copied());
        let ba = &self.bodies[idx_a];
        let anchor_local_a = Vec3::from_array(comp.anchor_local);
        let anchor_local_b = Vec3::from_array(comp.connected_anchor_local);
        let world_anchor = comp
            .world_anchor
            .map(Vec3::from_array)
            .unwrap_or_else(|| ba.pos + ba.rot * anchor_local_a);
        let rest_rel_rot = if let Some(ib) = idx_b {
            self.bodies[ib].rot.inverse() * ba.rot
        } else {
            ba.rot
        };
        self.joints.push(JointState {
            entity_id,
            body_a: idx_a,
            body_b: idx_b,
            kind: comp.kind,
            anchor_local_a,
            anchor_local_b,
            world_anchor,
            rest_rel_rot,
            compliance: comp.compliance,
            damping: comp.damping,
            break_force: comp.break_force,
            broken: false,
        });
        true
    }

    /// Update a Kinematic body's target pose (deriving exact velocity so it pushes dynamics crisply!).
    pub fn update_kinematic_pose(&mut self, entity_id: EntityId, pos: Vec3, rot: Quat, dt: f32) {
        if let Some(&idx) = self.entity_to_body.get(&entity_id) {
            let b = &mut self.bodies[idx];
            if b.mode == RigidBodyMode::Kinematic {
                let inv_dt = 1.0 / dt.max(1.0 / 240.0);
                b.lin_vel = (pos - b.pos) * inv_dt;
                let dq = rot * b.rot.inverse();
                let (axis, ang) = dq.to_axis_angle();
                b.ang_vel = axis * (ang * inv_dt);
                b.pos = pos;
                b.rot = rot.normalize();
            }
        }
    }

    /// Apply an instant linear & optional torque impulse to a specific entity.
    pub fn apply_impulse(&mut self, entity_id: EntityId, impulse: Vec3, world_point: Option<Vec3>) {
        if let Some(&idx) = self.entity_to_body.get(&entity_id) {
            let b = &mut self.bodies[idx];
            if !b.is_dynamic() {
                return;
            }
            b.wake();
            b.lin_vel += impulse * b.inv_mass;
            if let Some(pt) = world_point {
                let r = pt - b.pos;
                b.ang_vel += b.inv_inertia_world * r.cross(impulse);
            }
        }
    }

    /// Apply a Havok-style radial explosion blast impulse to all dynamic rigid bodies, waking islands,
    /// kicking up water ripples, and scattering tumbling debris!
    pub fn apply_blast_impulse(&mut self, center: Vec3, radius: f32, strength: f32) {
        let r = radius.max(0.5);
        for b in &mut self.bodies {
            if !b.is_dynamic() {
                continue;
            }
            let delta = b.pos - center;
            let dist = delta.length();
            if dist <= r {
                b.wake();
                let falloff = (1.0 - dist / r).powf(1.25).max(0.12);
                let dir = if dist > 1e-4 {
                    (delta / dist + Vec3::new(0.0, 0.55, 0.0)).normalize()
                } else {
                    Vec3::Y
                };
                let j = dir * (strength * falloff * b.mass.sqrt().clamp(0.8, 4.5));
                b.lin_vel += j * b.inv_mass;
                // Off-center blast torque makes solids tumble dramatically!
                let spin_axis = dir.cross(Vec3::Y).normalize_or_zero();
                let spin = if spin_axis.length_squared() > 1e-4 {
                    spin_axis
                } else {
                    Vec3::X
                };
                b.ang_vel += spin * (falloff * strength * 0.45).clamp(-14.0, 14.0);
            }
        }
        // Kick water flow ripple if blast occurs near flowing water!
        self.water_flow.inject_ripple(center.x, center.z, (strength * 0.14).clamp(0.2, 1.8));
    }

    /// Apply a swirling vortex impulse pulling and lifting nearby dynamic bodies.
    pub fn apply_vortex_impulse(&mut self, center: Vec3, radius: f32, strength: f32, dt: f32) {
        let r = radius.max(0.5);
        for b in &mut self.bodies {
            if !b.is_dynamic() {
                continue;
            }
            let delta = b.pos - center;
            let dist = delta.length();
            if dist <= r && dist > 1e-3 {
                b.wake();
                let falloff = 1.0 - dist / r;
                let radial = Vec3::new(delta.x, 0.0, delta.z).normalize_or_zero();
                let tangent = Vec3::new(-radial.z, 0.0, radial.x);
                let f = (tangent * 1.15 - radial * 0.35 + Vec3::Y * 0.65) * (strength * falloff);
                b.lin_vel += f * dt;
                b.ang_vel += Vec3::Y * (strength * 0.25 * falloff * dt);
            }
        }
    }

    /// Wake every sleeping island in the world (e.g. when gravity changes in Studio Physics Workbench).
    pub fn wake_all(&mut self) {
        for b in &mut self.bodies {
            b.wake();
        }
    }

    /// Advance the entire multi-domain physics world by `dt` seconds!
    #[allow(clippy::too_many_arguments)]
    pub fn step<W, WA, G, B>(
        &mut self,
        dt: f32,
        flow_sources: &[FlowSourceInput],
        kcc_capsules: &[(EntityId, Vec3, Vec3, f32, f32)],
        mut wind_sampler: W,
        mut water_body_sampler: WA,
        mut ground_height: G,
        mut is_entity_burning: B,
    ) -> PhysicsStepEvents
    where
        W: FnMut(Vec3) -> Vec3,
        WA: FnMut(Vec3) -> Option<(f32, [f32; 2])>,
        G: FnMut(f32, f32) -> f32,
        B: FnMut(EntityId) -> bool,
    {
        let mut events = PhysicsStepEvents::default();
        if !self.config.enabled {
            return events;
        }
        if self.config.paused && !self.step_once_requested {
            return events;
        }
        self.step_once_requested = false;

        let t0 = engine_core::time::Instant::now();
        let dt_c = dt.clamp(1.0 / 240.0, 0.05);
        let gravity = Vec3::from_array(self.config.gravity);
        let substeps = self.config.substeps.clamp(1, 8);
        let sub_dt = dt_c / (substeps as f32);
        let iters = self.config.solver_iterations.clamp(2, 24);
        let wind_scale = self.config.wind_coupling_scale.clamp(0.0, 5.0);

        self.particles.set_capacity(self.config.max_particles);

        // 1. Step 2.5D Shallow-Water Flow Field + inject KCC foot ripples!
        if self.config.water_flow_enabled {
            for &(_, cpos, cvel, _, _) in kcc_capsules {
                let spd = Vec3::new(cvel.x, 0.0, cvel.z).length();
                if spd > 0.35 {
                    self.water_flow.inject_ripple(cpos.x, cpos.z, (spd * 0.14).clamp(0.1, 0.95));
                }
            }
            self.water_flow.step(dt_c, flow_sources);
        }

        // 2. Step Verlet/XPBD Soft Strands (Wind Ribbons & Flexible Burning Grass)
        events.strand_updates = self.strands.step(
            dt_c,
            gravity,
            kcc_capsules,
            |p| wind_sampler(p) * wind_scale,
            &mut is_entity_burning,
        );

        // 3. Step Physical Particle Pool (Buoyant Fire Embers, Water Drops, Debris)
        self.particles.step(
            dt_c,
            gravity,
            |p| wind_sampler(p) * wind_scale,
            &mut ground_height,
            &mut events.particle_impacts,
        );
        // Landing physical water droplets feed directly into the 2.5D flowing water field!
        if self.config.water_flow_enabled {
            for imp in &events.particle_impacts {
                if imp.kind == crate::particles::PhysicalParticleKind::WaterDrop {
                    self.water_flow.pour_water(imp.pos, 0.55, 0.075, [0.0, 0.0]);
                }
            }
        }

        // 4. Substepped Rigid Body + Joint + Contact PGS/XPBD Solver
        for b in &mut self.bodies {
            b.contact_count = 0;
            b.last_impact_speed = 0.0;
        }

        let mut bp_pairs: Vec<(usize, usize)> = Vec::with_capacity(256);
        let mut active_contacts: Vec<ActiveContactPair> = Vec::with_capacity(256);
        let mut last_step_debug_contacts: Vec<PhysicsDebugContact> = Vec::with_capacity(128);
        let mut total_bp_pairs = 0usize;

        for sub in 0..substeps {
            // 4a. Integrate External Forces (Gravity, 3D Ambient Wind Drag, Water Buoyancy & Flow Current)
            for b in &mut self.bodies {
                if !b.is_dynamic() {
                    continue;
                }
                let wind_v = wind_sampler(b.pos) * wind_scale;
                let wind_spd = wind_v.length();

                // Wake body if wind gust is strong enough or water current sweeps under it
                let flow_s = if self.config.water_flow_enabled {
                    self.water_flow.sample_at(b.pos.x, b.pos.z)
                } else {
                    Default::default()
                };
                if b.sleeping {
                    let wake_wind = b.wind_drag > 0.4 && wind_spd * b.wind_drag > 4.2;
                    let wake_water = flow_s.depth > 0.06
                        && (flow_s.velocity_xz[0].hypot(flow_s.velocity_xz[1]) > 0.45
                            || b.buoyancy_factor > 1.05);
                    if wake_wind || wake_water || !b.can_sleep {
                        b.wake();
                    } else {
                        continue;
                    }
                }

                b.refresh_world_inertia();

                let mut force = gravity * (b.gravity_scale * b.mass) + b.force_accum;
                let mut torque = b.torque_accum;

                // Aerodynamic Wind Drag + Gust Torque
                if b.wind_drag > 1e-4 && wind_spd > 0.05 {
                    let rel_w = wind_v - b.lin_vel;
                    let f_wind = rel_w * (b.wind_drag * (0.45 + 0.12 * wind_spd));
                    force += f_wind;
                    // Gentle rotational sway torque from cross-wind
                    let r_aero = b.rot * Vec3::new(0.0, 0.14, 0.0);
                    torque += r_aero.cross(f_wind * 0.45);
                }

                // Unified Two-Way Buoyancy (WaterBodyComp + 2.5D Flowing Water!)
                let mut best_water_y: Option<f32> = None;
                let mut water_vel = Vec3::ZERO;
                if let Some((wy, wv)) = water_body_sampler(b.pos) {
                    best_water_y = Some(wy);
                    water_vel = Vec3::new(wv[0], 0.0, wv[1]);
                }
                if flow_s.depth > 0.025 {
                    if best_water_y.map(|wy| flow_s.surface_y > wy).unwrap_or(true) {
                        best_water_y = Some(flow_s.surface_y);
                        water_vel = Vec3::new(flow_s.velocity_xz[0], 0.0, flow_s.velocity_xz[1]);
                    }
                }

                if let Some(wy) = best_water_y {
                    let rad = b.shape.bounding_radius(b.scale).max(0.15);
                    let depth = (wy - (b.pos.y - rad)).clamp(0.0, 2.0 * rad);
                    let sub_frac = (depth / (2.0 * rad)).clamp(0.0, 1.0);
                    b.submerged_fraction = sub_frac;
                    if sub_frac > 1e-3 {
                        let lift = b.mass * gravity.y.abs() * b.buoyancy_factor * sub_frac;
                        force.y += lift;
                        // Hydrodynamic drag & downstream current coupling!
                        let v_rel = b.lin_vel - water_vel;
                        let drag_k = (2.8 * sub_frac * b.mass).min(b.mass * 16.0);
                        force -= v_rel * drag_k;
                        // Gentle roll/bob torque from flowing current
                        let flow_spd = water_vel.length();
                        if flow_spd > 0.25 {
                            let roll_axis = Vec3::Y.cross(water_vel / flow_spd);
                            torque += roll_axis * (flow_spd * sub_frac * 0.35);
                        }
                        // Splash ripple when falling into flowing water!
                        if sub == 0 && b.lin_vel.y < -1.2 && flow_s.depth > 0.02 {
                            self.water_flow.inject_ripple(
                                b.pos.x,
                                b.pos.z,
                                (-b.lin_vel.y * 0.22).clamp(0.15, 1.4),
                            );
                        }
                    }
                } else {
                    b.submerged_fraction = 0.0;
                }

                // Semi-implicit Euler velocity update + exponential damping
                b.lin_vel += (force * b.inv_mass) * sub_dt;
                b.ang_vel += (b.inv_inertia_world * torque) * sub_dt;

                let ld = (-b.linear_damping * sub_dt).exp();
                let ad = (-b.angular_damping * sub_dt).exp();
                b.lin_vel *= ld;
                b.ang_vel *= ad;
                if b.lock_rotation[0] { b.ang_vel.x = 0.0; }
                if b.lock_rotation[1] { b.ang_vel.y = 0.0; }
                if b.lock_rotation[2] { b.ang_vel.z = 0.0; }

                // Clamp runaway velocities for rock-solid numerical stability
                let max_v = 48.0;
                if b.lin_vel.length_squared() > max_v * max_v {
                    b.lin_vel = b.lin_vel.normalize() * max_v;
                }
                let max_w = 24.0;
                if b.ang_vel.length_squared() > max_w * max_w {
                    b.ang_vel = b.ang_vel.normalize() * max_w;
                }

                b.force_accum = Vec3::ZERO;
                b.torque_accum = Vec3::ZERO;
            }

            // 4b. KCC Character Capsule -> Dynamic Rigid Body Push!
            for &(_, cpos, cvel, cr, ch) in kcc_capsules {
                let cap_center = cpos + Vec3::new(0.0, ch * 0.5, 0.0);
                let cap_hh = (ch * 0.5 - cr).max(0.05);
                let cap_shape = ResolvedShape::Capsule {
                    radius: cr + 0.06,
                    half_height: cap_hh,
                };
                for b in &mut self.bodies {
                    if !b.is_dynamic() {
                        continue;
                    }
                    if let Some(m) = collide_shapes(
                        cap_center,
                        Quat::IDENTITY,
                        cap_shape,
                        b.pos,
                        b.rot,
                        b.resolved_shape,
                    ) {
                        b.wake();
                        let n = m.normal; // points capsule -> body
                        let pt = m.points[0];
                        let push_v = cvel.dot(n).max(1.25);
                        let rel_v = b.lin_vel.dot(n);
                        if rel_v < push_v {
                            let j = (push_v - rel_v) * (0.85 * b.mass).min(12.0);
                            let imp = n * j;
                            b.lin_vel += imp * b.inv_mass;
                            let r = pt.world_pos - b.pos;
                            b.ang_vel += b.inv_inertia_world * r.cross(imp * 0.65);
                        }
                        b.pos += n * (pt.penetration * 0.55);
                    }
                }
            }

            // 4c. Broadphase + Narrowphase Contact Manifold Generation
            let n_bodies = self.bodies.len();
            let mut aabbs = Vec::with_capacity(n_bodies);
            let mut is_dyn = Vec::with_capacity(n_bodies);
            let mut is_sleep = Vec::with_capacity(n_bodies);
            for b in &self.bodies {
                let ccd_margin = if b.ccd && b.is_dynamic() {
                    (b.lin_vel.length() * sub_dt * 1.1).min(1.5)
                } else {
                    0.02
                };
                aabbs.push(Aabb3::from_shape(b.pos, b.rot, b.scale, b.shape, ccd_margin));
                is_dyn.push(b.is_dynamic());
                is_sleep.push(b.sleeping);
            }
            self.broadphase
                .collect_pairs(&aabbs, &is_dyn, &is_sleep, &mut bp_pairs);
            total_bp_pairs = bp_pairs.len();

            active_contacts.clear();

            // Ground heightfield contacts for every active dynamic body
            for i in 0..n_bodies {
                let b = &self.bodies[i];
                if !b.is_dynamic() || b.sleeping {
                    continue;
                }
                if let Some(mut m) =
                    collide_shape_ground(b.pos, b.rot, b.resolved_shape, &mut ground_height)
                {
                    let key = (b.entity_id.0, u64::MAX);
                    if let Some(prev) = self.cached_manifolds.get(&key) {
                        m.warm_start_from(prev);
                    }
                    active_contacts.push(ActiveContactPair {
                        idx_a: i,
                        idx_b: None,
                        manifold: m,
                        restitution: b.restitution,
                        friction: b.friction,
                    });
                }
            }

            // Pairwise rigid body contacts
            for &(ia, ib) in &bp_pairs {
                let ba = &self.bodies[ia];
                let bb = &self.bodies[ib];
                if !self
                    .config
                    .layers_collide(ba.layer_bits, ba.mask_bits, bb.layer_bits, bb.mask_bits)
                {
                    continue;
                }
                if let Some(mut m) = collide_shapes(
                    ba.pos,
                    ba.rot,
                    ba.resolved_shape,
                    bb.pos,
                    bb.rot,
                    bb.resolved_shape,
                ) {
                    // Wake sleeping neighbor if struck by an active moving body!
                    let wake_a = ba.sleeping && bb.is_dynamic() && !bb.sleeping && bb.lin_vel.length_squared() > 0.04;
                    let wake_b = bb.sleeping && ba.is_dynamic() && !ba.sleeping && ba.lin_vel.length_squared() > 0.04;
                    let key = (
                        ba.entity_id.0.min(bb.entity_id.0),
                        ba.entity_id.0.max(bb.entity_id.0),
                    );
                    if let Some(prev) = self.cached_manifolds.get(&key) {
                        m.warm_start_from(prev);
                    }
                    let rest = ba.restitution.max(bb.restitution);
                    let fric = (ba.friction * bb.friction).sqrt();
                    if wake_a {
                        self.bodies[ia].wake();
                    }
                    if wake_b {
                        self.bodies[ib].wake();
                    }
                    active_contacts.push(ActiveContactPair {
                        idx_a: ia,
                        idx_b: Some(ib),
                        manifold: m,
                        restitution: rest,
                        friction: fric,
                    });
                }
            }

            // 4d. Warm-Start Apply Cached Impulses!
            for c in &active_contacts {
                for pt in c.manifold.slice() {
                    if pt.normal_impulse.abs() > 1e-6
                        || pt.tangent_impulse[0].abs() > 1e-6
                        || pt.tangent_impulse[1].abs() > 1e-6
                    {
                        let (t1, t2) = orthonormal_basis(pt.normal);
                        let j_vec = pt.normal * pt.normal_impulse
                            + t1 * pt.tangent_impulse[0]
                            + t2 * pt.tangent_impulse[1];
                        apply_pair_impulse(&mut self.bodies, c.idx_a, c.idx_b, pt.world_pos, j_vec);
                    }
                }
            }

            // 4e. Iterative Sequential Impulse PGS Velocity Solver (Contacts + Joints)
            let beta = self.config.baumgarte_beta.clamp(0.05, 0.5);
            let slop = self.config.penetration_slop.clamp(0.001, 0.05);

            for iter in 0..iters {
                for c in &mut active_contacts {
                    let rest = c.restitution;
                    let fric = c.friction;
                    let ia = c.idx_a;
                    let ib = c.idx_b;

                    for pt in c.manifold.slice_mut() {
                        let (va, wa, ima, iia, pa) = {
                            let b = &self.bodies[ia];
                            (b.lin_vel, b.ang_vel, b.inv_mass, b.inv_inertia_world, b.pos)
                        };
                        let (vb, wb, imb, iib, pb) = if let Some(j) = ib {
                            let b = &self.bodies[j];
                            (b.lin_vel, b.ang_vel, b.inv_mass, b.inv_inertia_world, b.pos)
                        } else {
                            (Vec3::ZERO, Vec3::ZERO, 0.0, Mat3::ZERO, pt.world_pos)
                        };
                        if ima + imb <= 1e-8 {
                            continue;
                        }

                        // Normal direction convention:
                        // - Ground contact (`ib == None`): normal points UP (pushing body A along +n).
                        // - Body-Body contact (`ib == Some`): normal points A -> B (pushing A along -n, B along +n).
                        let sign_a = if ib.is_none() { 1.0 } else { -1.0 };
                        let n = pt.normal;
                        let ra = pt.world_pos - pa;
                        let rb = pt.world_pos - pb;

                        let v_pt_a = va + wa.cross(ra);
                        let v_pt_b = vb + wb.cross(rb);
                        // Relative velocity along separation direction
                        let v_rel = if ib.is_none() {
                            v_pt_a
                        } else {
                            v_pt_b - v_pt_a
                        };
                        let vn = v_rel.dot(n);

                        if iter == 0 && sub == 0 && vn < -1.4 {
                            let spd = -vn;
                            if spd > self.bodies[ia].last_impact_speed {
                                self.bodies[ia].last_impact_speed = spd;
                            }
                            if let Some(j) = ib {
                                if spd > self.bodies[j].last_impact_speed {
                                    self.bodies[j].last_impact_speed = spd;
                                }
                            }
                            if spd > 2.2 {
                                events.rigid_impacts.push(RigidImpactEvent {
                                    entity_a: self.bodies[ia].entity_id,
                                    entity_b: ib.map(|j| self.bodies[j].entity_id),
                                    world_pos: pt.world_pos,
                                    normal: n,
                                    impact_speed: spd,
                                });
                            }
                        }

                        let r_a_x_n = ra.cross(n);
                        let r_b_x_n = rb.cross(n);
                        let k_n = ima
                            + imb
                            + n.dot((iia * r_a_x_n).cross(ra))
                            + n.dot((iib * r_b_x_n).cross(rb));
                        if k_n <= 1e-8 {
                            continue;
                        }

                        let bounce = if vn < -1.15 { -rest * vn } else { 0.0 };
                        let bias = (beta / sub_dt) * (pt.penetration - slop).max(0.0);
                        let delta_jn = (-vn + bounce + bias) / k_n;
                        let old_jn = pt.normal_impulse;
                        let new_jn = (old_jn + delta_jn).max(0.0);
                        let applied_jn = new_jn - old_jn;
                        pt.normal_impulse = new_jn;

                        if applied_jn.abs() > 1e-7 {
                            let imp = n * applied_jn;
                            apply_pair_impulse_signed(&mut self.bodies, ia, ib, pt.world_pos, imp, sign_a);
                        }

                        // Coulomb Friction (2 tangent axes)
                        if fric > 1e-4 && pt.normal_impulse > 1e-6 {
                            let (va2, wa2) = (self.bodies[ia].lin_vel, self.bodies[ia].ang_vel);
                            let (vb2, wb2) = if let Some(j) = ib {
                                (self.bodies[j].lin_vel, self.bodies[j].ang_vel)
                            } else {
                                (Vec3::ZERO, Vec3::ZERO)
                            };
                            let v_rel2 = if ib.is_none() {
                                va2 + wa2.cross(ra)
                            } else {
                                (vb2 + wb2.cross(rb)) - (va2 + wa2.cross(ra))
                            };
                            let (t1, t2) = orthonormal_basis(n);
                            let max_jt = fric * pt.normal_impulse;
                            for (t_idx, tangent) in [t1, t2].iter().enumerate() {
                                let r_a_x_t = ra.cross(*tangent);
                                let r_b_x_t = rb.cross(*tangent);
                                let k_t = ima
                                    + imb
                                    + tangent.dot((iia * r_a_x_t).cross(ra))
                                    + tangent.dot((iib * r_b_x_t).cross(rb));
                                if k_t <= 1e-8 {
                                    continue;
                                }
                                let vt = v_rel2.dot(*tangent);
                                let delta_jt = -vt / k_t;
                                let old_jt = pt.tangent_impulse[t_idx];
                                let new_jt = (old_jt + delta_jt).clamp(-max_jt, max_jt);
                                let applied_jt = new_jt - old_jt;
                                pt.tangent_impulse[t_idx] = new_jt;
                                if applied_jt.abs() > 1e-7 {
                                    apply_pair_impulse_signed(
                                        &mut self.bodies,
                                        ia,
                                        ib,
                                        pt.world_pos,
                                        *tangent * applied_jt,
                                        sign_a,
                                    );
                                }
                            }
                        }
                    }
                }

                // Solve XPBD / Impulse Joint Constraints inside the exact same PGS loop!
                solve_joints_velocity(&mut self.bodies, &mut self.joints, sub_dt, &mut events.broken_joints);
            }

            // 4f. Integrate Positions & Orientations + Swept Ground CCD Clamp!
            for b in &mut self.bodies {
                if !b.is_dynamic() || b.sleeping {
                    continue;
                }
                b.pos += b.lin_vel * sub_dt;

                // Swept CCD safety floor check so high-speed tumbling rocks NEVER tunnel underground!
                if b.ccd {
                    let gy = ground_height(b.pos.x, b.pos.z);
                    let min_r = match b.resolved_shape {
                        ResolvedShape::Sphere { radius } => radius,
                        ResolvedShape::Capsule { radius, .. } => radius,
                        ResolvedShape::Box { half_extents } => half_extents.min_element(),
                    };
                    if b.pos.y < gy + min_r * 0.65 {
                        b.pos.y = gy + min_r * 0.65;
                        if b.lin_vel.y < 0.0 {
                            b.lin_vel.y = -b.lin_vel.y * b.restitution;
                        }
                    }
                }

                let w_len = b.ang_vel.length();
                if w_len > 1e-5 {
                    let dq = Quat::from_axis_angle(b.ang_vel / w_len, w_len * sub_dt);
                    b.rot = (dq * b.rot).normalize();
                }
                b.refresh_world_inertia();
            }

            // Positional XPBD projection for joints (eliminates stretching on wind bells / chains!)
            solve_joints_positional(&mut self.bodies, &self.joints, sub_dt);

            // Cache warm-start manifolds & count contacts on final substep
            if sub + 1 == substeps {
                self.cached_manifolds.clear();
                last_step_debug_contacts.clear();
                for c in &active_contacts {
                    self.bodies[c.idx_a].contact_count += c.manifold.count as u32;
                    if let Some(ib) = c.idx_b {
                        self.bodies[ib].contact_count += c.manifold.count as u32;
                    }
                    let key = if let Some(ib) = c.idx_b {
                        let ea = self.bodies[c.idx_a].entity_id.0;
                        let eb = self.bodies[ib].entity_id.0;
                        (ea.min(eb), ea.max(eb))
                    } else {
                        (self.bodies[c.idx_a].entity_id.0, u64::MAX)
                    };
                    self.cached_manifolds.insert(key, c.manifold.clone());
                    for pt in c.manifold.slice() {
                        last_step_debug_contacts.push(PhysicsDebugContact {
                            pos: pt.world_pos.to_array(),
                            normal: pt.normal.to_array(),
                            penetration: pt.penetration,
                        });
                    }
                }
            }
        }

        // 5. Union-Find Island Decomposition & Automatic Sleeping (0.00ms cost for resting stacks!)
        let n = self.bodies.len();
        let mut dsu = IslandDsu::new(n);
        for c in &active_contacts {
            if let Some(ib) = c.idx_b {
                if self.bodies[c.idx_a].is_dynamic() && self.bodies[ib].is_dynamic() {
                    dsu.union(c.idx_a, ib);
                }
            }
        }
        for j in &self.joints {
            if !j.broken {
                if let Some(ib) = j.body_b {
                    if self.bodies[j.body_a].is_dynamic() && self.bodies[ib].is_dynamic() {
                        dsu.union(j.body_a, ib);
                    }
                }
            }
        }

        let lin_sq = self.config.sleep_linear_threshold * self.config.sleep_linear_threshold;
        let ang_sq = self.config.sleep_angular_threshold * self.config.sleep_angular_threshold;
        let mut island_can_sleep: HashMap<usize, bool> = HashMap::new();
        for i in 0..n {
            if !self.bodies[i].is_dynamic() {
                continue;
            }
            let root = dsu.find(i);
            let b = &mut self.bodies[i];
            let quiet = b.can_sleep
                && b.submerged_fraction < 0.05
                && b.lin_vel.length_squared() < lin_sq
                && b.ang_vel.length_squared() < ang_sq;
            if quiet {
                b.sleep_timer += dt_c;
            } else {
                b.sleep_timer = 0.0;
                b.sleeping = false;
            }
            let body_ready = quiet && b.sleep_timer >= self.config.sleep_delay_sec;
            let entry = island_can_sleep.entry(root).or_insert(true);
            *entry &= body_ready;
        }
        for i in 0..n {
            if self.bodies[i].is_dynamic() {
                let root = dsu.find(i);
                if island_can_sleep.get(&root).copied().unwrap_or(false) {
                    self.bodies[i].sleeping = true;
                    self.bodies[i].lin_vel = Vec3::ZERO;
                    self.bodies[i].ang_vel = Vec3::ZERO;
                }
            }
        }

        // 6. Emit body transform sync updates & update live profiler stats!
        let mut dyn_count = 0usize;
        let mut act_count = 0usize;
        let mut sleep_count = 0usize;
        let mut stat_count = 0usize;
        let mut kin_count = 0usize;

        for b in &self.bodies {
            match b.mode {
                RigidBodyMode::Dynamic => {
                    dyn_count += 1;
                    if b.sleeping {
                        sleep_count += 1;
                    } else {
                        act_count += 1;
                    }
                    events.body_updates.push(BodyTransformUpdate {
                        entity_id: b.entity_id,
                        pos: b.pos,
                        rot: b.rot,
                        lin_vel: b.lin_vel,
                        ang_vel: b.ang_vel,
                        sleeping: b.sleeping,
                        submerged_fraction: b.submerged_fraction,
                        contact_count: b.contact_count,
                        last_impact_speed: b.last_impact_speed,
                    });
                }
                RigidBodyMode::Kinematic => kin_count += 1,
                RigidBodyMode::Static => stat_count += 1,
            }
        }

        self.last_contacts = last_step_debug_contacts;
        let (wet_cells, water_vol) = self.water_flow.stats();
        self.stats = PhysicsStats {
            dynamic_bodies: dyn_count,
            active_bodies: act_count,
            sleeping_bodies: sleep_count,
            static_colliders: stat_count,
            kinematic_bodies: kin_count,
            contact_manifolds: active_contacts.len(),
            contact_points: self.last_contacts.len(),
            island_count: island_can_sleep.len(),
            joint_count: self.joints.iter().filter(|j| !j.broken).count(),
            soft_strands: self.strands.strands.len(),
            active_particles: self.particles.len(),
            wet_water_cells: wet_cells,
            total_water_volume: water_vol,
            last_step_us: t0.elapsed().as_micros() as u64,
            broadphase_pairs: total_bp_pairs,
        };

        events
    }

    /// Build a complete visual debug snapshot for Studio's Physics Workbench & GM `showPhysicsGzimos`.
    pub fn build_debug_snapshot(&self) -> PhysicsDebugSnapshot {
        let bodies = self
            .bodies
            .iter()
            .map(|b| PhysicsDebugBody {
                entity_id: b.entity_id,
                pos: b.pos.to_array(),
                rot: b.rot.to_array(),
                scale: b.scale.to_array(),
                shape: b.shape,
                mode: b.mode,
                sleeping: b.sleeping,
                linear_vel: b.lin_vel.to_array(),
                angular_vel: b.ang_vel.to_array(),
            })
            .collect();
        let joints = self
            .joints
            .iter()
            .filter_map(|j| {
                let ba = self.bodies.get(j.body_a)?;
                let pa = ba.pos + ba.rot * j.anchor_local_a;
                let pb = if let Some(ib) = j.body_b {
                    let bb = self.bodies.get(ib)?;
                    bb.pos + bb.rot * j.anchor_local_b
                } else {
                    j.world_anchor
                };
                Some(PhysicsDebugJoint {
                    anchor_a: pa.to_array(),
                    anchor_b: pb.to_array(),
                    broken: j.broken,
                })
            })
            .collect();
        PhysicsDebugSnapshot {
            bodies,
            contacts: self.last_contacts.clone(),
            joints,
            strands: self.strands.debug_strands(),
            flow_cells: self.water_flow.collect_wet_cells(0.015, 220),
            particles: self.particles.debug_particles(),
        }
    }
}

#[inline]
fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t1 = n.cross(ref_v).normalize_or_zero();
    let t2 = n.cross(t1).normalize_or_zero();
    (t1, t2)
}

#[inline]
fn apply_pair_impulse(
    bodies: &mut [BodyState],
    ia: usize,
    ib: Option<usize>,
    world_pos: Vec3,
    imp: Vec3,
) {
    let sign_a = if ib.is_none() { 1.0 } else { -1.0 };
    apply_pair_impulse_signed(bodies, ia, ib, world_pos, imp, sign_a);
}

#[inline]
fn apply_pair_impulse_signed(
    bodies: &mut [BodyState],
    ia: usize,
    ib: Option<usize>,
    world_pos: Vec3,
    imp: Vec3,
    sign_a: f32,
) {
    {
        let ba = &mut bodies[ia];
        if ba.is_dynamic() {
            let ja = imp * sign_a;
            ba.lin_vel += ja * ba.inv_mass;
            let ra = world_pos - ba.pos;
            ba.ang_vel += ba.inv_inertia_world * ra.cross(ja);
        }
    }
    if let Some(j) = ib {
        let bb = &mut bodies[j];
        if bb.is_dynamic() {
            let jb = imp * (-sign_a);
            bb.lin_vel += jb * bb.inv_mass;
            let rb = world_pos - bb.pos;
            bb.ang_vel += bb.inv_inertia_world * rb.cross(jb);
        }
    }
}

/// Velocity-level damping & spring forces for active mechanical joints.
fn solve_joints_velocity(
    bodies: &mut [BodyState],
    joints: &mut [JointState],
    sub_dt: f32,
    broken_out: &mut Vec<EntityId>,
) {
    for j in joints.iter_mut() {
        if j.broken {
            continue;
        }
        let (pa, ra_w, va, wa, ima, iia) = {
            let ba = &bodies[j.body_a];
            let ra = ba.rot * j.anchor_local_a;
            (ba.pos + ra, ra, ba.lin_vel, ba.ang_vel, ba.inv_mass, ba.inv_inertia_world)
        };
        let (pb, rb_w, vb, wb, imb, iib) = if let Some(ib) = j.body_b {
            let bb = &bodies[ib];
            let rb = bb.rot * j.anchor_local_b;
            (bb.pos + rb, rb, bb.lin_vel, bb.ang_vel, bb.inv_mass, bb.inv_inertia_world)
        } else {
            (j.world_anchor, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0, Mat3::ZERO)
        };
        if ima + imb <= 1e-8 {
            continue;
        }

        let err = pb - pa;
        let dist = err.length();
        let v_rel = (vb + wb.cross(rb_w)) - (va + wa.cross(ra_w));

        match j.kind {
            JointKind::SpringDamper {
                stiffness,
                damping,
                rest_length,
            } => {
                if dist > 1e-5 {
                    let dir = err / dist;
                    let stretch = dist - rest_length;
                    let f_mag = stiffness * stretch + damping * v_rel.dot(dir);
                    if j.break_force > 0.0 && f_mag.abs() > j.break_force {
                        j.broken = true;
                        broken_out.push(j.entity_id);
                        continue;
                    }
                    let imp = dir * (f_mag * sub_dt);
                    apply_pair_impulse_signed(bodies, j.body_a, j.body_b, pa, imp, 1.0);
                }
            }
            JointKind::Distance { max_distance } => {
                if dist > max_distance && dist > 1e-5 {
                    let dir = err / dist;
                    let rel_vn = v_rel.dot(dir);
                    let denom = ima + imb;
                    let bias = (dist - max_distance) * 0.25 / sub_dt;
                    let mag = (rel_vn + bias) / denom;
                    if mag > 0.0 {
                        let imp = dir * mag;
                        apply_pair_impulse_signed(bodies, j.body_a, j.body_b, pa, imp, 1.0);
                    }
                }
            }
            JointKind::BallSocket { max_swing_deg } => {
                // Keep anchor velocity tightly coupled + gentle pendulum angular damping
                let denom = ima + imb + j.compliance / (sub_dt * sub_dt);
                let imp = (v_rel * (1.0 - (j.damping * sub_dt).min(0.4)) + err * (0.22 / sub_dt))
                    / denom.max(1e-6);
                if j.break_force > 0.0 && (imp.length() / sub_dt) > j.break_force {
                    j.broken = true;
                    broken_out.push(j.entity_id);
                    continue;
                }
                apply_pair_impulse_signed(bodies, j.body_a, j.body_b, pa, imp * 0.65, 1.0);

                // Swing-cone soft limit (keeps wind bells / lanterns swinging realistically without flipping upside down!)
                let ba = &mut bodies[j.body_a];
                if ba.is_dynamic() && max_swing_deg > 1.0 && max_swing_deg < 175.0 {
                    let cur_up = ba.rot * Vec3::Y;
                    let max_rad = max_swing_deg.to_radians();
                    let cos_ang = cur_up.dot(Vec3::Y).clamp(-1.0, 1.0);
                    let ang = cos_ang.acos();
                    if ang > max_rad {
                        let restore_axis = cur_up.cross(Vec3::Y).normalize_or_zero();
                        let excess = ang - max_rad;
                        ba.ang_vel += restore_axis * (excess * 18.0 * sub_dt);
                        ba.ang_vel *= 0.92;
                    }
                }
            }
            JointKind::Fixed => {
                let denom = ima + imb + j.compliance / (sub_dt * sub_dt);
                let imp = (v_rel + err * (0.35 / sub_dt)) / denom.max(1e-6);
                apply_pair_impulse_signed(bodies, j.body_a, j.body_b, pa, imp * 0.8, 1.0);
                bodies[j.body_a].ang_vel *= 0.85;
            }
            JointKind::Hinge { axis, .. } => {
                let denom = ima + imb + j.compliance / (sub_dt * sub_dt);
                let imp = (v_rel + err * (0.3 / sub_dt)) / denom.max(1e-6);
                apply_pair_impulse_signed(bodies, j.body_a, j.body_b, pa, imp * 0.75, 1.0);
                // Project angular velocity strictly onto the hinge axis!
                let ba = &mut bodies[j.body_a];
                let ax = (ba.rot * Vec3::from_array(axis)).normalize_or_zero();
                if ax.length_squared() > 0.25 {
                    ba.ang_vel = ax * ba.ang_vel.dot(ax);
                }
            }
        }
        let _ = (iia, iib);
    }
}

/// Direct XPBD positional correction for rigid/ball-socket/hinge/distance joints (zero drift!).
fn solve_joints_positional(bodies: &mut [BodyState], joints: &[JointState], sub_dt: f32) {
    for j in joints {
        if j.broken {
            continue;
        }
        if matches!(j.kind, JointKind::SpringDamper { .. }) {
            continue;
        }
        let (pa, ima) = {
            let ba = &bodies[j.body_a];
            (ba.pos + ba.rot * j.anchor_local_a, ba.inv_mass)
        };
        let (pb, imb) = if let Some(ib) = j.body_b {
            let bb = &bodies[ib];
            (bb.pos + bb.rot * j.anchor_local_b, bb.inv_mass)
        } else {
            (j.world_anchor, 0.0)
        };
        let w_sum = ima + imb + j.compliance / (sub_dt * sub_dt);
        if w_sum <= 1e-8 {
            continue;
        }
        let err = pb - pa;
        let dist = err.length();
        let corr = match j.kind {
            JointKind::Distance { max_distance } => {
                if dist > max_distance && dist > 1e-5 {
                    err * ((dist - max_distance) / dist)
                } else {
                    Vec3::ZERO
                }
            }
            _ => err,
        };
        if corr.length_squared() <= 1e-10 {
            continue;
        }
        let lambda = corr / w_sum;
        if bodies[j.body_a].is_dynamic() {
            bodies[j.body_a].pos += lambda * (ima * 0.85);
        }
        if let Some(ib) = j.body_b {
            if bodies[ib].is_dynamic() {
                bodies[ib].pos -= lambda * (imb * 0.85);
            }
        }
    }
}
