//! Pure Headless L1 Water & Buoyancy Subsystem (`engine-water`).
//! Zero `wgpu`, zero `egui`, zero `mlua` — deterministic CPU surface queries, Splat/MPM config,
//! and Archimedes buoyancy shared by runtime, gameplay, chemistry, audio, script, and editor.

pub mod buoyancy;
pub mod components;
pub mod query;

pub use buoyancy::{BuoyancyStepOutput, WakeImpulse, step_buoyancy};
pub use components::{
    BuoyancyComp, BuoyancyProbe, OceanSpectrumConfig, WaterBodyComp, WaterKind, WaterMaterial,
    WaterMaterialPreset, WaterQualityTier, WaterStylizeMode, WaterfallParams,
};
pub use query::{
    FftHeightReadback, WaterQueryEntry, WaterQueryWorld, WaterSurfaceSample, eval_analytic_swell,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_curve::{ControlPoint, Spline3D};
    use glam::{Mat4, Quat, Vec3};

    #[test]
    fn water_quality_tiers_and_mpm_splat_configs_are_valid() {
        assert_eq!(WaterQualityTier::Low.splat_clipmap_rings(), 4);
        assert_eq!(WaterQualityTier::Medium.splat_clipmap_rings(), 5);
        assert_eq!(WaterQualityTier::High.splat_clipmap_rings(), 6);
        assert_eq!(WaterQualityTier::High.splat_ring_grid(), 48);
        assert_eq!(WaterQualityTier::High.mpm_waterfall_particles(), 16_384);

        let ocean = WaterBodyComp::ocean(WaterMaterialPreset::ClearTropical);
        assert_eq!(ocean.kind, WaterKind::Ocean);
        assert_eq!(ocean.splat_density, 1.0);

        let mut p0 = ControlPoint::at([0.0, 5.0, 0.0]);
        p0.width = 3.0;
        let mut p1 = ControlPoint::at([6.0, 3.0, 8.0]);
        p1.width = 4.5;
        let river_spline = Spline3D {
            points: vec![p0, p1],
            ..Default::default()
        };
        let river = WaterBodyComp::river(river_spline, 3.5, 2.2);
        assert_eq!(river.kind, WaterKind::River);
        assert!(river.spline3d.is_some());

        let wf = WaterBodyComp::waterfall(WaterfallParams::default());
        assert_eq!(wf.kind, WaterKind::Waterfall);
        assert!(wf.mpm_fluid_budget > 0);
        assert!((wf.waterfall.plunge_splash_strength - 1.0).abs() < 1e-6);
    }

    #[test]
    fn water_query_fft_readback_and_buoyancy_float_equilibrium() {
        let mut world = WaterQueryWorld::new();
        let ocean = WaterBodyComp::ocean(WaterMaterialPreset::DeepOcean);
        world.push(WaterQueryEntry::from_comp(1, &ocean, Mat4::IDENTITY));

        // Feed a flat +1.0m FFT height readback and verify raft rises toward equilibrium near y = 1.0
        let rb = FftHeightReadback::new(8, 64.0, vec![[0.0, 1.0, 0.0, 0.2]; 64]);
        world.set_fft_readback(Some(rb));

        let s = world.sample_point(Vec3::new(10.0, 0.2, -5.0), 0.0);
        assert!(s.hit && s.is_underwater);
        assert!((s.surface_y - 1.0).abs() < 1e-4);

        let mut comp = BuoyancyComp::default();
        let mut pos = Vec3::new(0.0, 0.0, 0.0);
        let mut rot = Quat::IDENTITY;
        for step in 0..240 {
            let out = step_buoyancy(&comp, pos, rot, 1.0 / 60.0, step as f32 / 60.0, 9.81, &world);
            pos = out.new_pos;
            rot = out.new_rot;
            comp.velocity = out.new_vel.to_array();
            comp.angular_velocity = out.new_ang_vel.to_array();
        }
        assert!(
            pos.y > 0.7 && pos.y < 1.5,
            "Buoyant raft should float stably near y=1.0, got y={}",
            pos.y
        );
    }

    #[test]
    fn water_body_comp_ron_roundtrip() {
        let wb = WaterBodyComp::waterfall(WaterfallParams {
            width: 5.0,
            drop_height: 12.0,
            ..Default::default()
        });
        let s = ron::ser::to_string_pretty(&wb, ron::ser::PrettyConfig::default()).unwrap();
        let rt: WaterBodyComp = ron::from_str(&s).unwrap();
        assert_eq!(wb, rt);
    }
}
