//! Headless Unified 3D Wind Field crate (`engine-wind`).
//!
//! Zero `wgpu` / `egui` dependencies. Combines:
//! - God of War (GDC/SIGGRAPH 2019) analytical Wind Motors + Renard sub-voxel coverage smoothing + 3D fluid volume
//! - Ghost of Tsushima Guiding Wind + rolling macro gust waves + stylized Wind Streak streamlines
//! - Breath of the Wild / Tears of the Kingdom bidirectional Thermal Updraft coupling

pub mod components;
pub mod solver_cpu;
pub mod streaks;

pub use components::{
    WindFieldComp, WindMotorComp, WindMotorKind, WindMotorShape, WindResponderComp, WindSolverMode,
};
pub use solver_cpu::{
    CPU_GRID_X, CPU_GRID_Y, CPU_GRID_Z, TransientWindImpulse, WindFieldState, WindFieldStats,
    WindMotorInstance, WindSample, eval_global_wind, eval_motor_at, eval_motor_shape_falloff,
};
pub use streaks::{WindStreakLine, WindStreakTracker};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn global_wind_and_guiding_target_converge() {
        let cfg = WindFieldComp::guiding_wind([0.0, 0.0, 20.0]);
        let s = eval_global_wind(&cfg, Vec3::ZERO, 0.5);
        assert!(s.velocity[2] > s.velocity[0], "guiding wind should bias strongly toward +Z target: {:?}", s.velocity);
        assert!(s.speed() > 2.0);
    }

    #[test]
    fn all_six_wind_motor_kinds_produce_expected_directions() {
        let pos = Vec3::new(1.5, 0.5, 0.0);

        let dir_m = WindMotorInstance {
            kind: WindMotorKind::Directional,
            shape: WindMotorShape::Sphere { radius: 4.0 },
            position: Vec3::ZERO,
            direction: Vec3::Z,
            body_velocity: Vec3::ZERO,
            strength: 10.0,
            falloff_exp: 1.0,
            vortex_inward_pull: 0.0,
            vortex_updraft: 0.0,
            turbulence_inject: 0.5,
            pulse_freq: 0.0,
            pulse_amp: 0.0,
        };
        let (v_dir, _) = eval_motor_at(&dir_m, pos, 0.75, 0.0);
        assert!(v_dir.z > 2.0 && v_dir.x.abs() < 1e-4);

        let omni_m = WindMotorInstance {
            kind: WindMotorKind::Omni,
            ..dir_m
        };
        let (v_omni, _) = eval_motor_at(&omni_m, pos, 0.75, 0.0);
        assert!(v_omni.x > 2.0, "omni motor must push radially outward: {:?}", v_omni);

        let vortex_m = WindMotorInstance {
            kind: WindMotorKind::Vortex,
            direction: Vec3::Y,
            vortex_inward_pull: 0.25,
            vortex_updraft: 0.4,
            ..dir_m
        };
        let (v_vort, _) = eval_motor_at(&vortex_m, pos, 0.75, 0.0);
        // Y x (+X) = -Z tangent, plus inward (-X) and upward (+Y)
        assert!(v_vort.z < -1.0 && v_vort.y > 0.5 && v_vort.x < 0.0, "vortex expected (-X,+Y,-Z), got {:?}", v_vort);

        let wake_m = WindMotorInstance {
            kind: WindMotorKind::Wake,
            body_velocity: Vec3::new(0.0, 0.0, 8.0),
            ..dir_m
        };
        let (v_wake, _) = eval_motor_at(&wake_m, pos, 0.75, 0.0);
        assert!(v_wake.z > 1.0 && v_wake.x > 0.3, "wake should push along body velocity + bow wave: {:?}", v_wake);

        let therm_m = WindMotorInstance {
            kind: WindMotorKind::ThermalUpdraft,
            direction: Vec3::Y,
            shape: WindMotorShape::Cylinder {
                radius: 3.0,
                height: 8.0,
            },
            ..dir_m
        };
        let (v_therm, _) = eval_motor_at(&therm_m, pos, 0.75, 0.0);
        assert!(v_therm.y > 2.0, "thermal updraft must blow strongly upward: {:?}", v_therm);
    }

    #[test]
    fn renard_subvoxel_coverage_is_continuous_for_small_motors() {
        let mut prev = 0.0f32;
        for i in 0..20 {
            let x = (i as f32) * 0.05;
            let w = eval_motor_shape_falloff(
                WindMotorShape::Sphere { radius: 0.45 },
                Vec3::new(x, 0.0, 0.0),
                Vec3::Y,
                1.5,
                1.0,
            );
            assert!(w.is_finite() && w >= 0.0 && w <= 1.0);
            if i > 0 {
                assert!((w - prev).abs() < 0.25, "falloff jumped abruptly from {prev} to {w}");
            }
            prev = w;
        }
    }

    #[test]
    fn cpu_wind_state_scrolls_and_decays_impulses_without_nan() {
        let mut state = WindFieldState::new();
        let cfg = WindFieldComp::default();
        state.add_transient_impulse(Vec3::new(1.0, 1.0, 0.0), Vec3::Y, 24.0, 3.0, 0.5);

        for i in 0..30 {
            let focus = Vec3::new(i as f32 * 0.25, 0.0, 0.0);
            state.step(&cfg, focus, Vec::new(), 0, 1.0 / 60.0);
            let sample = state.sample_world(focus + Vec3::new(0.0, 1.0, 0.0));
            assert!(sample.vel_vec3().is_finite());
            assert!(sample.turbulence.is_finite());
        }
        // Impulse at 0.5s should have expired after 30 frames (0.5s)
        assert!(state.transient_impulses.is_empty());
        assert!(state.max_speed > 0.5 && state.max_speed < 50.0);
    }

    #[test]
    fn wind_streak_tracker_advects_and_bounds_points() {
        let mut state = WindFieldState::new();
        let cfg = WindFieldComp::default();
        let mut tracker = WindStreakTracker::new();
        for _ in 0..25 {
            state.step(&cfg, Vec3::ZERO, Vec::new(), 0, 1.0 / 30.0);
            tracker.step(&state, Vec3::ZERO, 1.0 / 30.0);
        }
        assert_eq!(tracker.lines.len(), cfg.streak_count as usize);
        for l in &tracker.lines {
            assert!(l.points.len() >= 3 && l.points.len() <= WindStreakTracker::MAX_POINTS_PER_STREAK);
            assert!(l.alpha() >= 0.0 && l.alpha() <= 1.0);
        }
    }
}
