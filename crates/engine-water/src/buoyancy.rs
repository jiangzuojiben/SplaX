//! Multi-Probe Archimedes Buoyancy & Kelvin Wake Impulse Solver (`solve_buoyancy`).

use crate::components::BuoyancyComp;
use crate::query::WaterQueryWorld;
use glam::{Quat, Vec3};

/// Wave Particle wake impulse emitted by a moving submerged hull/probe.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WakeImpulse {
    pub world_xz: [f32; 2],
    pub dir_xz: [f32; 2],
    pub radius: f32,
    pub amplitude: f32,
}

/// Integrated single-step output for a buoyant rigid body / raft / crate.
#[derive(Clone, Debug)]
pub struct BuoyancyStepOutput {
    pub new_pos: Vec3,
    pub new_rot: Quat,
    pub new_vel: Vec3,
    pub new_ang_vel: Vec3,
    pub submerged_fraction: f32,
    pub wake_impulses: Vec<WakeImpulse>,
}

/// Advance a buoyant entity by `dt` seconds against `water_world` using multi-probe Archimedes lift,
/// hydrodynamic linear/angular drag, river/ocean current advection, and Kelvin wake emission.
pub fn step_buoyancy(
    comp: &BuoyancyComp,
    pos: Vec3,
    rot: Quat,
    dt: f32,
    time: f32,
    gravity: f32,
    water_world: &WaterQueryWorld,
) -> BuoyancyStepOutput {
    let dt_c = dt.clamp(1.0 / 240.0, 0.05);
    let mass = comp.mass.clamp(0.5, 100_000.0);
    let inv_mass = 1.0 / mass;
    let inv_inertia = 1.0 / (mass * 0.85);

    let mut vel = Vec3::from(comp.velocity);
    let mut ang_vel = Vec3::from(comp.angular_velocity);
    let mut force = Vec3::new(0.0, -gravity * mass, 0.0);
    let mut torque = Vec3::ZERO;
    let mut wake_impulses = Vec::new();

    let default_probe = crate::components::BuoyancyProbe::default();
    let probes = if comp.probes.is_empty() {
        std::slice::from_ref(&default_probe)
    } else {
        comp.probes.as_slice()
    };
    let per_probe_weight = (mass * gravity) / (probes.len() as f32);
    let mut submerged_sum = 0.0f32;

    for probe in probes {
        let r_world = rot * Vec3::from(probe.local_offset);
        let p_world = pos + r_world;
        let sample = water_world.sample_point(p_world, time);
        if !sample.hit {
            continue;
        }
        let rad = probe.radius.clamp(0.05, 8.0);
        let depth = (sample.surface_y - (p_world.y - rad)).clamp(0.0, 2.0 * rad);
        let sub_frac = (depth / (2.0 * rad)).clamp(0.0, 1.0);
        if sub_frac <= 1e-4 {
            continue;
        }
        submerged_sum += sub_frac;

        // Archimedes upward lift + gentle surface-normal alignment
        let lift_mag = per_probe_weight * probe.lift_factor.clamp(0.1, 8.0) * sub_frac;
        let lift_dir = Vec3::Y.lerp(sample.normal, 0.35).normalize_or_zero();
        let f_buoy = lift_dir * lift_mag;

        // Probe velocity relative to local river/ocean flow
        let v_probe = vel + ang_vel.cross(r_world);
        let v_water = Vec3::new(sample.flow_xz.x, 0.0, sample.flow_xz.y) * comp.flow_coupling;
        let v_rel = v_probe - v_water;
        let f_drag = -v_rel * (comp.linear_drag.clamp(0.0, 20.0) * sub_frac * mass / probes.len() as f32);

        let f_total = f_buoy + f_drag;
        force += f_total;
        torque += r_world.cross(f_total);

        // Emit Kelvin wake / splash Wave Particle when hull moves relative to water surface
        let rel_spd = v_rel.length();
        if comp.emit_wake_particles && sub_frac > 0.05 && sub_frac < 0.98 && rel_spd > 0.35 {
            let dir_xz = glam::Vec2::new(v_rel.x, v_rel.z).normalize_or_zero();
            wake_impulses.push(WakeImpulse {
                world_xz: [p_world.x, p_world.z],
                dir_xz: [dir_xz.x, dir_xz.y],
                radius: (rad * 1.4).clamp(0.25, 3.0),
                amplitude: (rel_spd * 0.06 * sub_frac).clamp(0.015, 0.35),
            });
        }
    }

    let submerged_fraction = (submerged_sum / probes.len() as f32).clamp(0.0, 1.0);

    // Semi-implicit Euler integration + rotational hydrodynamic damping
    vel += force * inv_mass * dt_c;
    ang_vel += torque * inv_inertia * dt_c;
    let ang_damp = (-comp.angular_drag.clamp(0.0, 20.0) * (0.2 + 0.8 * submerged_fraction) * dt_c).exp();
    ang_vel *= ang_damp;

    let new_pos = pos + vel * dt_c;
    let ang_spd = ang_vel.length();
    let new_rot = if ang_spd > 1e-5 {
        (Quat::from_axis_angle(ang_vel / ang_spd, ang_spd * dt_c) * rot).normalize()
    } else {
        rot
    };

    BuoyancyStepOutput {
        new_pos,
        new_rot,
        new_vel: vel,
        new_ang_vel: ang_vel,
        submerged_fraction,
        wake_impulses,
    }
}
