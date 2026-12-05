//! CPU Beer-Lambert volumetric density & line-of-sight transmittance queries over `GameWorld`.
//! Lives in `engine-scene` so `engine-ecs` remains strictly L1 (`Fan-Out = 1`: ONLY `engine-core`).

use engine_ecs::components::{EntityId, GlobalTransform};
use engine_ecs::world::GameWorld;
use engine_volume::{VolumeComp, VolumeProceduralShape, VolumeSourceKind};
use glam::{Mat4, Vec2, Vec3};

/// CPU Beer-Lambert volumetric density query at `world_pos` across all active `VolumeComp` entities.
pub fn sample_world_volume_density(world: &GameWorld, world_pos: Vec3) -> f32 {
    let vols: Vec<(EntityId, Mat4, VolumeComp)> = world
        .entity_ids()
        .iter()
        .filter(|&&id| world.is_effective_active(id))
        .filter_map(|&id| {
            let e = world.hecs_entity(id)?;
            let vc = world.ecs.get::<&VolumeComp>(e).ok()?;
            if !vc.enabled {
                return None;
            }
            let model = world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            Some((id, model, (*vc).clone()))
        })
        .collect();
    sample_volumes_density_cpu(&vols, world_pos)
}

/// CPU Beer-Lambert line-of-sight transmittance raycast between `from` and `to` across all active
/// `VolumeComp` entities (007-style stealth smoke LOS blocking, Smolder Slide 24).
/// Returns `(transmittance_0_to_1, total_optical_depth, densest_hit_entity)`.
pub fn raycast_world_volume_transmittance(
    world: &GameWorld,
    from: Vec3,
    to: Vec3,
) -> (f32, f32, Option<EntityId>) {
    let vols: Vec<(EntityId, Mat4, VolumeComp)> = world
        .entity_ids()
        .iter()
        .filter(|&&id| world.is_effective_active(id))
        .filter_map(|&id| {
            let e = world.hecs_entity(id)?;
            let vc = world.ecs.get::<&VolumeComp>(e).ok()?;
            if !vc.enabled {
                return None;
            }
            let model = world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .unwrap_or(Mat4::IDENTITY);
            Some((id, model, (*vc).clone()))
        })
        .collect();
    raycast_volumes_transmittance_cpu(&vols, from, to)
}

/// Evaluate smooth analytical CPU density in `[0, 1]` inside a volume's local `[-0.5, 0.5]^3` OBB.
pub fn eval_volume_local_density_cpu(vc: &VolumeComp, lp: Vec3) -> f32 {
    if lp.x.abs() > 0.5 || lp.y.abs() > 0.5 || lp.z.abs() > 0.5 {
        return 0.0;
    }
    match &vc.source {
        VolumeSourceKind::Procedural {
            shape,
            edge_softness,
            ..
        } => {
            let soft = edge_softness.clamp(0.02, 0.48);
            let sdf = match shape {
                VolumeProceduralShape::Sphere => lp.length() - 0.46,
                VolumeProceduralShape::Box => {
                    let q = lp.abs() - Vec3::splat(0.45);
                    q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
                }
                VolumeProceduralShape::Cylinder => {
                    let r = Vec2::new(lp.x, lp.z).length() - 0.44;
                    let y = lp.y.abs() - 0.46;
                    r.max(y)
                }
                VolumeProceduralShape::Plume => {
                    let h = (lp.y + 0.5).clamp(0.0, 1.0);
                    let r_max = 0.46 * (1.0 - 0.72 * h);
                    Vec2::new(lp.x, lp.z).length() - r_max
                }
            };
            let t = ((-sdf) / soft).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        VolumeSourceKind::SparseAsset { .. }
        | VolumeSourceKind::FluidSim { .. }
        | VolumeSourceKind::MpmInject { .. } => {
            let r = (lp.length() / 0.48).clamp(0.0, 1.0);
            let falloff = 1.0 - r * r;
            falloff * falloff
        }
    }
}

/// Sample total volumetric density at `world_pos` across a list of `(EntityId, ModelMatrix, VolumeComp)`.
pub fn sample_volumes_density_cpu(vols: &[(EntityId, Mat4, VolumeComp)], world_pos: Vec3) -> f32 {
    let mut total = 0.0f32;
    for (_, model, vc) in vols {
        if !vc.enabled || vc.density_scale <= 1e-5 || model.determinant().abs() <= 1e-8 {
            continue;
        }
        let lp = model.inverse().transform_point3(world_pos);
        total += eval_volume_local_density_cpu(vc, lp) * vc.density_scale;
    }
    total
}

/// Integrate Beer-Lambert transmittance `T = exp(-tau)` along segment `from -> to` across active volumes.
pub fn raycast_volumes_transmittance_cpu(
    vols: &[(EntityId, Mat4, VolumeComp)],
    from: Vec3,
    to: Vec3,
) -> (f32, f32, Option<EntityId>) {
    let delta = to - from;
    let seg_len = delta.length();
    if seg_len <= 1e-5 {
        return (1.0, 0.0, None);
    }
    let rd = delta / seg_len;
    let mut total_tau = 0.0f32;
    let mut max_tau = 0.0f32;
    let mut hit_entity = None;

    for (eid, model, vc) in vols {
        if !vc.enabled || vc.density_scale <= 1e-5 || model.determinant().abs() <= 1e-8 {
            continue;
        }
        let inv = model.inverse();
        let l_ro = inv.transform_point3(from);
        let l_rd = inv.transform_vector3(rd);

        let safe = Vec3::new(
            if l_rd.x.abs() < 1e-7 { 1e-7 } else { l_rd.x },
            if l_rd.y.abs() < 1e-7 { 1e-7 } else { l_rd.y },
            if l_rd.z.abs() < 1e-7 { 1e-7 } else { l_rd.z },
        );
        let inv_rd = Vec3::ONE / safe;
        let t0 = (Vec3::splat(-0.5) - l_ro) * inv_rd;
        let t1 = (Vec3::splat(0.5) - l_ro) * inv_rd;
        let tmin = t0.min(t1).max_element().max(0.0);
        let tmax = t0.max(t1).min_element().min(seg_len);
        if tmax <= tmin + 1e-4 {
            continue;
        }
        let steps = 24usize;
        let dt = (tmax - tmin) / (steps as f32);
        let sigma_mul = vc.density_scale * vc.absorption_scale.max(0.2);
        let mut tau = 0.0f32;
        for s in 0..steps {
            let t = tmin + (s as f32 + 0.5) * dt;
            let lp = l_ro + l_rd * t;
            tau += eval_volume_local_density_cpu(vc, lp) * sigma_mul * dt;
        }
        if tau > 1e-4 {
            total_tau += tau;
            if tau > max_tau {
                max_tau = tau;
                hit_entity = Some(*eid);
            }
        }
    }

    ((-total_tau).exp().clamp(0.0, 1.0), total_tau, hit_entity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::components::Transform;
    use engine_ecs::world::{EntityBlueprint, SceneMeta};

    fn procedural_volume(shape: VolumeProceduralShape, density_scale: f32) -> VolumeComp {
        VolumeComp {
            source: VolumeSourceKind::Procedural {
                shape,
                fbm_octaves: 3,
                fbm_scale: 3.5,
                scroll_vel: [0.0, -0.45, 0.0],
                edge_softness: 0.15,
            },
            density_scale,
            absorption_scale: 1.0,
            enabled: true,
            ..Default::default()
        }
    }

    #[test]
    fn eval_volume_local_density_covers_all_procedural_shapes_and_bounds() {
        let sphere = procedural_volume(VolumeProceduralShape::Sphere, 1.0);
        assert!(eval_volume_local_density_cpu(&sphere, Vec3::ZERO) > 0.99);
        assert_eq!(eval_volume_local_density_cpu(&sphere, Vec3::new(0.49, 0.49, 0.0)), 0.0);
        assert_eq!(eval_volume_local_density_cpu(&sphere, Vec3::new(0.51, 0.0, 0.0)), 0.0);

        let box_vol = procedural_volume(VolumeProceduralShape::Box, 1.0);
        assert!(eval_volume_local_density_cpu(&box_vol, Vec3::ZERO) > 0.99);
        // Corner inside [-0.45, 0.45]^3 is positive for Box, whereas outside sphere radius 0.46
        let corner = Vec3::new(0.35, 0.35, 0.35);
        assert!(eval_volume_local_density_cpu(&box_vol, corner) > 0.2);
        assert_eq!(eval_volume_local_density_cpu(&sphere, corner), 0.0);

        let cyl = procedural_volume(VolumeProceduralShape::Cylinder, 1.0);
        assert!(eval_volume_local_density_cpu(&cyl, Vec3::ZERO) > 0.99);
        assert!(eval_volume_local_density_cpu(&cyl, Vec3::new(0.0, 0.40, 0.0)) > 0.2);
        assert_eq!(eval_volume_local_density_cpu(&cyl, Vec3::new(0.47, 0.0, 0.0)), 0.0);

        let plume = procedural_volume(VolumeProceduralShape::Plume, 1.0);
        // Rising plume is wide near the bottom (y = -0.45) and narrows sharply near the top (y = +0.45)
        let d_base = eval_volume_local_density_cpu(&plume, Vec3::new(0.30, -0.45, 0.0));
        let d_top = eval_volume_local_density_cpu(&plume, Vec3::new(0.30, 0.45, 0.0));
        assert!(d_base > 0.5, "plume base at r=0.30 should be dense (got {d_base})");
        assert_eq!(d_top, 0.0, "plume top at r=0.30 should narrow to zero");
    }

    #[test]
    fn sample_world_volume_density_and_multi_volume_beer_lambert_transmittance() {
        crate::plugins::ensure_builtin_components_registered();

        // Single-volume worlds vs combined two-volume world to verify multiplicative Beer-Lambert T1 * T2
        let mut w1 = GameWorld::new(SceneMeta::default());
        let v1_comp = procedural_volume(VolumeProceduralShape::Sphere, 1.2);
        let v1_tr = Transform {
            pos: [-1.5, 0.0, 0.0],
            scale: [2.0, 2.0, 2.0],
            ..Default::default()
        };
        w1.spawn_blueprint(
            EntityBlueprint {
                name: "SmokeA".into(),
                transform: v1_tr,
                ..Default::default()
            }
            .with_comp("volume", &v1_comp),
        );

        let mut w2 = GameWorld::new(SceneMeta::default());
        let v2_comp = procedural_volume(VolumeProceduralShape::Box, 3.0);
        let v2_tr = Transform {
            pos: [1.5, 0.0, 0.0],
            scale: [2.0, 2.0, 2.0],
            ..Default::default()
        };
        w2.spawn_blueprint(
            EntityBlueprint {
                name: "SmokeB".into(),
                transform: v2_tr,
                ..Default::default()
            }
            .with_comp("volume", &v2_comp),
        );

        let mut w_both = GameWorld::new(SceneMeta::default());
        let id1 = w_both.spawn_blueprint(
            EntityBlueprint {
                name: "SmokeA".into(),
                transform: v1_tr,
                ..Default::default()
            }
            .with_comp("volume", &v1_comp),
        );
        let id2 = w_both.spawn_blueprint(
            EntityBlueprint {
                name: "SmokeB".into(),
                transform: v2_tr,
                ..Default::default()
            }
            .with_comp("volume", &v2_comp),
        );
        // Disabled volume & inactive volume along the same ray must contribute zero optical depth
        let mut disabled_comp = procedural_volume(VolumeProceduralShape::Box, 8.0);
        disabled_comp.enabled = false;
        w_both.spawn_blueprint(
            EntityBlueprint {
                name: "DisabledSmoke".into(),
                transform: Transform {
                    pos: [0.0, 0.0, 0.0],
                    scale: [2.0, 2.0, 2.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("volume", &disabled_comp),
        );
        w_both.spawn_blueprint(
            EntityBlueprint {
                name: "InactiveSmoke".into(),
                active: false,
                transform: Transform {
                    pos: [0.0, 0.0, 0.0],
                    scale: [2.0, 2.0, 2.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("volume", &procedural_volume(VolumeProceduralShape::Box, 8.0)),
        );

        // World density sampling honors active & enabled flags
        assert!((sample_world_volume_density(&w_both, Vec3::new(-1.5, 0.0, 0.0)) - 1.2).abs() < 0.02);
        assert!((sample_world_volume_density(&w_both, Vec3::new(1.5, 0.0, 0.0)) - 3.0).abs() < 0.02);
        assert_eq!(sample_world_volume_density(&w_both, Vec3::ZERO), 0.0);

        let from = Vec3::new(-4.0, 0.0, 0.0);
        let to = Vec3::new(4.0, 0.0, 0.0);

        let (t1, tau1, _) = raycast_world_volume_transmittance(&w1, from, to);
        let (t2, tau2, _) = raycast_world_volume_transmittance(&w2, from, to);
        let (t_both, tau_both, hit_both) = raycast_world_volume_transmittance(&w_both, from, to);

        assert!(t1 > 0.0 && t1 < 1.0 && tau1 > 0.5);
        assert!(t2 > 0.0 && t2 < t1 && tau2 > tau1);
        assert!(
            (tau_both - (tau1 + tau2)).abs() < 1e-4,
            "optical depths must add: tau_both={tau_both} vs {}",
            tau1 + tau2
        );
        assert!(
            (t_both - t1 * t2).abs() < 1e-4,
            "Beer-Lambert transmittances must multiply: t_both={t_both} vs {}",
            t1 * t2
        );
        assert!(
            (t_both - (-tau_both).exp()).abs() < 1e-4,
            "transmittance must equal exp(-tau)"
        );
        assert_eq!(hit_both, Some(id2), "densest hit must be SmokeB (#{})", id2.0);
        assert_ne!(hit_both, Some(id1));

        // Ray missing all volumes and zero-length ray return clear transmittance = 1.0
        let (t_miss, tau_miss, hit_miss) =
            raycast_world_volume_transmittance(&w_both, Vec3::new(-4.0, 5.0, 0.0), Vec3::new(4.0, 5.0, 0.0));
        assert_eq!((t_miss, tau_miss, hit_miss), (1.0, 0.0, None));
        let (t_zero, tau_zero, hit_zero) =
            raycast_world_volume_transmittance(&w_both, Vec3::ZERO, Vec3::ZERO);
        assert_eq!((t_zero, tau_zero, hit_zero), (1.0, 0.0, None));
    }
}
