//! `engine-curve`: L1 headless parametric 1D curves, easing, color gradients, and 3D splines
//! with arc-length LUTs and Parallel Transport frames.
//!
//! Shared foundation for SDF sweeps, terrain spline roads/rivers, AI/camera rails,
//! VFX lifetime curves/ribbons, and Level Sequencer tracks.

pub mod components;
pub mod curve1d;
pub mod spline3d;

pub use components::{
    ProfileStation, SplineComp, SplineFollowerComp, SplineFollowerRuntime, SplineLoopMode,
    SplineSweepComp, SweepProfile,
};
pub use curve1d::{
    ColorGradient, Curve1D, CurveKey, Easing, GradientBlendMode, GradientStop, KeyInterp,
    MAX_CURVE1D_KEYS, MAX_GRADIENT_STOPS, eval_cubic_bezier,
};
pub use spline3d::{
    ArcLengthLut, ClosestPointResult, ControlPoint, CurveKind, FrameMode, LutSegmentAabb,
    MAX_LUT_SAMPLES, MAX_SPLINE_POINTS, Spline3D, SplineSample, TangentMode,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn curve1d_easing_hermite_gradient_and_nan_guards() {
        assert!((Easing::Linear.eval(0.5) - 0.5).abs() < 1e-5);
        assert!((Easing::EaseInOut.eval(0.5) - 0.5).abs() < 1e-5);
        let bez = Easing::CubicBezier {
            x1: 0.42,
            y1: 0.0,
            x2: 0.58,
            y2: 1.0,
        };
        assert!((bez.eval(0.0) - 0.0).abs() < 1e-4);
        assert!((bez.eval(0.5) - 0.5).abs() < 0.02);
        assert!((bez.eval(1.0) - 1.0).abs() < 1e-4);
        assert_eq!(Easing::Linear.eval(f32::NAN), 0.0);

        let c = Curve1D::from_keys(vec![
            CurveKey::hermite(0.0, 0.0, 0.0, 3.0),
            CurveKey::hermite(1.0, 1.0, 0.0, 0.0),
        ]);
        let mid = c.eval(0.5);
        assert!(mid.is_finite() && mid > 0.6, "Hermite curve with positive out_tangent overshoots midpoint: {mid}");

        let mut dirty = Curve1D::from_keys(vec![
            CurveKey::linear(f32::NAN, f32::INFINITY),
            CurveKey::linear(1.0, 2.0),
        ]);
        dirty.sanitize();
        assert!(dirty.eval(0.5).is_finite());

        let grad = ColorGradient::two_tone([255, 0, 0, 255], [0, 0, 255, 0]);
        let gmid = grad.eval_rgba8(0.5);
        assert!((gmid[0] as i32 - 128).abs() <= 1);
        assert!((gmid[2] as i32 - 128).abs() <= 1);
        assert!((gmid[3] as i32 - 128).abs() <= 1);
    }

    #[test]
    fn spline3d_arc_length_parallel_transport_closure_and_closest_point() {
        // 1. Closed circle radius=3.0 -> circumference ~ 6*pi ~= 18.8495
        let circle = Spline3D::circle_xz(3.0, 0.5, 16);
        let lut = circle.build_lut();
        let expected_len = std::f32::consts::TAU * 3.0;
        assert!(
            (lut.total_length - expected_len).abs() < 0.15,
            "circle arc length {} vs {}",
            lut.total_length,
            expected_len
        );
        // Closed-loop Parallel Transport seam must be twist-free!
        let s0 = lut.samples.first().unwrap();
        let s1 = lut.samples.last().unwrap();
        assert!(
            s0.normal_vec().dot(s1.normal_vec()) > 0.99,
            "closed-loop Parallel Transport normals must align seamlessly"
        );

        // 2. S-curve inflection point (p'' = 0 at origin): Parallel Transport never flips or NaNs
        let s_curve = Spline3D::from_points(
            CurveKind::CubicBezier,
            false,
            [
                [-4.0, 0.0, -2.0],
                [-1.5, 0.5, 1.5],
                [1.5, 0.5, -1.5],
                [4.0, 0.0, 2.0],
            ],
        );
        let s_lut = s_curve.build_lut();
        for win in s_lut.samples.windows(2) {
            assert!(win[0].normal_vec().is_finite());
            assert!(
                win[0].normal_vec().dot(win[1].normal_vec()) > 0.85,
                "inflection point frame must remain continuous"
            );
        }

        // 3. Closest point & follower ping-pong
        let cp = lut.closest_point(Vec3::new(5.0, 0.5, 0.0));
        assert!((cp.pos[0] - 3.0).abs() < 0.08 && cp.pos[2].abs() < 0.08);
        assert!((cp.dist_sq.sqrt() - 2.0).abs() < 0.08);

        let mut fol = SplineFollowerComp {
            spline_entity_id: 1,
            speed: 4.0,
            loop_mode: SplineLoopMode::PingPong,
            ..Default::default()
        };
        let d1 = fol.step_distance(10.0, false, 0.5);
        assert!((d1 - 2.0).abs() < 1e-4);
        let d2 = fol.step_distance(10.0, false, 0.5);
        let d3 = fol.step_distance(10.0, false, 0.5);
        let d4 = fol.step_distance(10.0, false, 0.5);
        let d5 = fol.step_distance(10.0, false, 0.5);
        let d6 = fol.step_distance(10.0, false, 0.5); // crosses 10.0 and bounces back to 8.0
        assert!((d2 - 4.0).abs() < 1e-4 && (d5 - 10.0).abs() < 1e-4 && (d6 - 8.0).abs() < 1e-4);
        let _ = (d3, d4);
    }

    #[test]
    fn spline_components_ron_and_json_roundtrip() {
        let comp = SplineComp::from_spline(Spline3D::circle_xz(2.5, 0.0, 8));
        let ron_s = ron::ser::to_string_pretty(&comp, Default::default()).unwrap();
        let back: SplineComp = ron::from_str(&ron_s).unwrap();
        assert_eq!(comp.spline.points.len(), back.spline.points.len());

        let sweep = SplineSweepComp {
            profile: SweepProfile::RoundedRect {
                aspect: 2.0,
                corner_radius: 0.15,
            },
            ..Default::default()
        };
        let jv = serde_json::to_value(&sweep).unwrap();
        let back_s: SplineSweepComp = serde_json::from_value(jv).unwrap();
        assert_eq!(sweep, back_s);
    }
}
