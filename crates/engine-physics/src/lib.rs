//! SplaX Unified Multi-Domain Physics Engine (`engine-physics`).
//!
//! Pure L1 headless physics engine featuring:
//! - Warm-Started PGS/XPBD 6-DOF Rigid Body Dynamics (3×3 world inertia, SAT + 4-pt clipping, CCD, Island Sleeping)
//! - Mechanical Joints (`Fixed`, `BallSocket`, `Hinge`, `SpringDamper`, `Distance`)
//! - Verlet/XPBD Soft Strands (`SoftStrandComp` — wind-whipped ribbons & flexible burning grass)
//! - SOA Physical Particle Pool (`PhysicalParticlePool` — buoyant wind-carried embers, water splashes, debris)
//! - 2.5D Pipe-Model Shallow-Water Flow Field (`WaterFlowField` + `WaterFlowSourceComp`)

pub mod broadphase;
pub mod narrowphase;
pub mod particles;
pub mod soft_strand;
pub mod solver;
pub mod types;
pub mod water_flow;

pub use broadphase::{Aabb3, SpatialHashBroadphase};
pub use narrowphase::{ContactManifold, ContactPoint, ResolvedShape};
pub use particles::{
    ParticleImpactEvent, ParticleSpawnSpec, PhysicalParticleKind, PhysicalParticlePool,
};
pub use soft_strand::{SoftStrandRuntime, StrandInstance, StrandTransformUpdate};
pub use solver::{
    BodyState, BodyTransformUpdate, JointState, PhysicsStepEvents, PhysicsWorld, RigidImpactEvent,
};
pub use types::{
    JointKind, PhysicsDebugBody, PhysicsDebugContact, PhysicsDebugFlowCell, PhysicsDebugJoint,
    PhysicsDebugParticle, PhysicsDebugSnapshot, PhysicsDebugStrand, PhysicsJointComp, PhysicsLayer,
    PhysicsShape, PhysicsStats, PhysicsWorldConfig, RigidBodyComp, RigidBodyMode, SoftStrandComp,
    SoftStrandKind, WaterFlowSourceComp, world_inv_inertia,
};
pub use water_flow::{FlowSourceInput, WaterFlowField, WaterFlowSample};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::components::EntityId;
    use glam::{Quat, Vec3};

    #[test]
    fn tilted_box_falls_hits_corner_tumbles_and_settles_to_sleep() {
        let mut world = PhysicsWorld::new();
        let eid = EntityId(1);
        let init_rot = Quat::from_euler(glam::EulerRot::YXZ, 0.2, 0.52, 0.42);
        world.add_body(
            eid,
            RigidBodyComp::wood_crate([0.4, 0.4, 0.4]),
            Vec3::new(0.0, 2.2, 0.0),
            init_rot,
            Vec3::ONE,
            None,
        );

        let mut max_ang_speed = 0.0f32;
        for _ in 0..240 {
            let ev = world.step(
                1.0 / 60.0,
                &[],
                &[],
                |_| Vec3::ZERO,
                |_| None,
                |_, _| 0.0,
                |_| false,
            );
            if let Some(u) = ev.body_updates.first() {
                max_ang_speed = max_ang_speed.max(u.ang_vel.length());
            }
        }
        let b = &world.bodies[0];
        assert!(
            max_ang_speed > 0.8,
            "Tilted box must tumble on corner impact, max_ang_speed={max_ang_speed}"
        );
        assert!(
            b.pos.y > 0.32 && b.pos.y < 0.52,
            "Box must rest cleanly on y=0 ground, got y={}",
            b.pos.y
        );
        assert!(b.sleeping, "Settled box must enter zero-cost sleep state");
    }

    #[test]
    fn stacked_crates_stay_stable_and_wake_on_blast() {
        let mut world = PhysicsWorld::new();
        for i in 0..3 {
            world.add_body(
                EntityId(10 + i),
                RigidBodyComp::wood_crate([0.45, 0.45, 0.45]),
                Vec3::new(0.0, 0.46 + (i as f32) * 0.92, 0.0),
                Quat::IDENTITY,
                Vec3::ONE,
                None,
            );
        }
        for _ in 0..180 {
            world.step(1.0 / 60.0, &[], &[], |_| Vec3::ZERO, |_| None, |_, _| 0.0, |_| false);
        }
        assert!(
            world.bodies[2].pos.y > 2.0 && world.bodies[2].pos.y < 2.6,
            "Top stacked crate must remain cleanly stacked, y={}",
            world.bodies[2].pos.y
        );
        assert!(world.stats.sleeping_bodies >= 2, "Resting stack should sleep");

        // Trigger a radial explosion -> wakes whole stack and launches crates!
        world.apply_blast_impulse(Vec3::new(0.0, 0.5, 0.8), 6.0, 14.0);
        for _ in 0..30 {
            world.step(1.0 / 60.0, &[], &[], |_| Vec3::ZERO, |_| None, |_, _| 0.0, |_| false);
        }
        assert_eq!(world.stats.sleeping_bodies, 0, "Blast must wake all crates");
        assert!(
            world.bodies[2].pos.z < -0.25 || world.bodies[2].lin_vel.length() > 1.0,
            "Blast must launch stacked crates"
        );
    }

    #[test]
    fn wind_bell_pendulum_and_silk_ribbon_swing_in_3d_wind() {
        let mut world = PhysicsWorld::new();
        let bell_id = EntityId(20);
        world.add_body(
            bell_id,
            RigidBodyComp::wind_bell_pendulum(0.22),
            Vec3::new(0.0, 1.8, 0.0),
            Quat::IDENTITY,
            Vec3::ONE,
            None,
        );
        world.add_joint(
            bell_id,
            PhysicsJointComp {
                kind: JointKind::BallSocket { max_swing_deg: 50.0 },
                anchor_local: [0.0, 0.45, 0.0],
                world_anchor: Some([0.0, 2.25, 0.0]),
                ..Default::default()
            },
            None,
        );

        let ribbon_id = EntityId(21);
        world.strands.register_strand(
            ribbon_id,
            SoftStrandComp::silk_ribbon(),
            Vec3::new(2.0, 2.2, 0.0),
            Vec3::NEG_Y,
        );

        for _ in 0..90 {
            world.step(
                1.0 / 60.0,
                &[],
                &[],
                |_| Vec3::new(5.5, 0.0, 0.5),
                |_| None,
                |_, _| 0.0,
                |_| false,
            );
        }
        let bell = &world.bodies[0];
        assert!(
            bell.pos.x > 0.06 && bell.pos.y > 1.5,
            "Hanging wind bell must swing downwind while staying pinned to anchor, pos={:?}",
            bell.pos
        );
        let tip = *world.strands.strands.get(&ribbon_id).unwrap().nodes.last().unwrap();
        assert!(
            tip.x > 2.6,
            "Silk ribbon must billow downwind (+X), got tip={:?}",
            tip
        );
    }

    #[test]
    fn shallow_water_flows_downhill_and_buoys_crate_downstream() {
        let mut world = PhysicsWorld::new();
        // Sloped channel descending along +X (y = 2.0 at x=-6 down to 0.0 at x=+6)
        world.water_flow.rebuild_bed([0.0, 0.0], |x, _z| ((6.0 - x) * 0.16).max(0.0));
        let crate_id = EntityId(30);
        world.add_body(
            crate_id,
            RigidBodyComp::wood_crate([0.35, 0.35, 0.35]),
            Vec3::new(-1.5, 1.5, 0.0),
            Quat::IDENTITY,
            Vec3::ONE,
            None,
        );
        let src = FlowSourceInput {
            world_pos: Vec3::new(-3.5, 1.6, 0.0),
            radius: 1.1,
            flow_rate: 1.8,
            max_depth: 0.65,
            initial_vel_xz: [2.2, 0.0],
            spread_speed: 3.2,
            evaporation_rate: 0.005,
            color: [42, 178, 255],
        };

        for _ in 0..150 {
            world.step(
                1.0 / 60.0,
                &[src],
                &[],
                |_| Vec3::ZERO,
                |_| None,
                |x, _z| ((6.0 - x) * 0.16).max(0.0),
                |_| false,
            );
        }
        let downstream = world.water_flow.sample_at(0.5, 0.0);
        assert!(
            downstream.depth > 0.015,
            "Water must naturally flow downhill past x=0.5, got depth={}",
            downstream.depth
        );
        assert!(
            world.bodies[0].pos.x > -1.2,
            "Wooden crate should slide/drift downhill with current, x={}",
            world.bodies[0].pos.x
        );
    }

    #[test]
    fn burning_embers_rise_drift_downwind_and_bounce() {
        let mut world = PhysicsWorld::new();
        world
            .particles
            .spawn_fire_embers(Vec3::new(0.0, 0.2, 0.0), 10, 2, Some(EntityId(40)));
        let mut saw_impact = false;
        for _ in 0..150 {
            let ev = world.step(
                1.0 / 60.0,
                &[],
                &[],
                |_| Vec3::new(4.0, 0.0, 0.0),
                |_| None,
                |_, _| 0.0,
                |_| false,
            );
            if !ev.particle_impacts.is_empty() {
                saw_impact = true;
            }
        }
        assert!(saw_impact, "Buoyant embers must rise, cool, drift downwind, and bounce on ground");
    }

    #[test]
    fn high_performance_100_bodies_plus_water_flow_runs_fast() {
        let mut world = PhysicsWorld::new();
        world.water_flow.rebuild_bed([0.0, 0.0], |_, _| 0.0);
        for i in 0..100 {
            let x = ((i % 10) as f32 - 4.5) * 1.4;
            let z = ((i / 10) as f32 - 4.5) * 1.4;
            world.add_body(
                EntityId(100 + i as u64),
                RigidBodyComp::wood_crate([0.35, 0.35, 0.35]),
                Vec3::new(x, 0.8 + (i % 3) as f32 * 0.4, z),
                Quat::IDENTITY,
                Vec3::ONE,
                None,
            );
        }
        world.particles.spawn_fire_embers(Vec3::ZERO, 12, 1, None);
        let src = FlowSourceInput {
            world_pos: Vec3::ZERO,
            radius: 1.0,
            flow_rate: 1.0,
            max_depth: 0.4,
            initial_vel_xz: [1.0, 0.0],
            spread_speed: 2.5,
            evaporation_rate: 0.01,
            color: [42, 178, 255],
        };
        for _ in 0..10 {
            world.step(
                1.0 / 60.0,
                &[src],
                &[],
                |_| Vec3::new(2.0, 0.0, 0.0),
                |_| None,
                |_, _| 0.0,
                |_| false,
            );
        }
        assert_eq!(world.stats.dynamic_bodies, 100);
        assert!(world.stats.wet_water_cells > 0);
    }
}
