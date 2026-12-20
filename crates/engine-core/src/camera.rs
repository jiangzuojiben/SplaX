use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
#[cfg(test)]
use glam::{Mat3, Vec2, Vec4};
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProjectionMode {
    Perspective,
    #[default]
    Orthographic,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniform {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    /// [eye.x, eye.y, eye.z, elapsed_time]
    pub eye_time: [f32; 4],
    /// [virt_w, virt_h, focal_x_or_sx, focal_y_or_sy]
    pub viewport_focal: [f32; 4],
    /// [is_ortho, near, far, pixel_snap_enabled]
    pub params: [f32; 4],
}

/// Low-discrepancy Halton(2, 3) sub-pixel jitter in `(-0.5, 0.5)` pixels over a configurable cycle.
/// For temporal upscaling at `render_scale < 1.0`, pass `phase_count = ceil(8 / scale^2).clamp(8, 32)`.
pub fn halton_jitter_23_cycle(frame_index: u32, phase_count: u32) -> [f32; 2] {
    fn halton(mut idx: u32, base: u32) -> f32 {
        let mut f = 1.0_f32;
        let mut r = 0.0_f32;
        while idx > 0 {
            f /= base as f32;
            r += f * (idx % base) as f32;
            idx /= base;
        }
        r
    }
    let cycle = phase_count.clamp(1, 64);
    let idx = (frame_index % cycle) + 1;
    [halton(idx, 2) - 0.5, halton(idx, 3) - 0.5]
}

/// Low-discrepancy Halton(2, 3) sub-pixel jitter in `(-0.5, 0.5)` pixels over a 16-frame cycle.
pub fn halton_jitter_23(frame_index: u32) -> [f32; 2] {
    halton_jitter_23_cycle(frame_index, 16)
}

/// Shared pitch limit (`±84.8°`) used across orbit, FPS free-look, `CameraPatch`, and scene cameras.
pub const MAX_CAMERA_PITCH_RAD: f32 = 1.48;
/// Maximum interactive orbit/patch distance for large architectural levels / whiteboxes (meters).
pub const MAX_CAMERA_DISTANCE: f32 = 4000.0;
/// Maximum interactive orthographic half-height for large levels (meters).
pub const MAX_CAMERA_ORTHO_HALF_HEIGHT: f32 = 2000.0;
/// Safe far-plane ceiling strictly below the renderer's 50,000m WGSL sky/background depth sentinel.
pub const MAX_CAMERA_FAR: f32 = 45_000.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct OrbitCamera {
    #[cfg_attr(feature = "schema", schemars(with = "[f32; 3]"))]
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    /// Optional camera roll around forward axis in radians (Dutch angle / spline banking / trauma shake).
    #[serde(default)]
    pub roll_rad: f32,
    pub distance: f32,
    pub fov_y_deg: f32,
    pub ortho_half_height: f32,
    pub near: f32,
    pub far: f32,
    pub projection: ProjectionMode,
    pub pixel_snap: bool,
    pub auto_turntable: bool,
    pub turntable_speed: f32,
}

impl OrbitCamera {
    pub fn new_isometric() -> Self {
        Self {
            target: Vec3::new(0.0, 0.35, 0.0),
            yaw: std::f32::consts::FRAC_PI_4,
            pitch: (1.0f32 / 2.0f32.sqrt()).atan(),
            roll_rad: 0.0,
            distance: 9.0,
            fov_y_deg: 42.0,
            ortho_half_height: 3.1,
            near: 0.1,
            far: 120.0,
            projection: ProjectionMode::Orthographic,
            pixel_snap: true,
            auto_turntable: false,
            turntable_speed: 0.45,
        }
    }

    pub fn set_isometric_preset(&mut self) {
        self.projection = ProjectionMode::Orthographic;
        self.yaw = std::f32::consts::FRAC_PI_4;
        self.pitch = (1.0f32 / 2.0f32.sqrt()).atan();
        self.pixel_snap = true;
    }

    pub fn set_perspective_preset(&mut self) {
        self.projection = ProjectionMode::Perspective;
        self.fov_y_deg = 45.0;
        self.pixel_snap = false;
    }

    pub fn frame_bounds(&mut self, center: Vec3, radius: f32) {
        self.target = center;
        let r = if radius.is_finite() {
            radius.max(0.6)
        } else {
            0.6
        };
        self.distance = (r * 2.75).min(MAX_CAMERA_FAR * 0.5);
        self.ortho_half_height = r * 1.15;
        // Scale clip planes for large architectural levels / whiteboxes (100m–4000m+)
        // while keeping normal scenes (< 20m radius) at the exact 0.1 / 120.0 defaults.
        let required_far = self.distance + r * 4.0;
        self.far = required_far.clamp(120.0, MAX_CAMERA_FAR);
        self.sync_near_plane();
    }

    /// Keep `far` covering the active orbit distance (capped safely below the GPU sky sentinel)
    /// and dynamically adjust `near` so macro views preserve depth precision while close-up
    /// inspection never clips the target.
    pub fn sync_clip_planes(&mut self) {
        let needed_far = (self.distance * 3.5).max(120.0);
        if !self.far.is_finite() || self.far < needed_far {
            self.far = needed_far;
        }
        self.far = self.far.clamp(120.0, MAX_CAMERA_FAR);
        self.sync_near_plane();
    }

    fn sync_near_plane(&mut self) {
        let far_based_near = if self.far > 400.0 {
            (self.far / 8000.0).clamp(0.1, 2.0)
        } else {
            0.1
        };
        let dist_cap = (self.distance * 0.2).max(0.1);
        self.near = far_based_near.min(dist_cap).max(0.1);
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.0075;
        self.pitch = (self.pitch + dy * 0.0075).clamp(-MAX_CAMERA_PITCH_RAD, MAX_CAMERA_PITCH_RAD);
    }

    /// Unity Scene View style first-person free-look: rotates yaw/pitch in place around the
    /// camera's current `eye_position()`, shifting `target` along the new forward ray.
    pub fn fps_look(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let eye = self.eye_position();
        self.yaw -= dx * 0.0055;
        self.pitch = (self.pitch + dy * 0.0055).clamp(-MAX_CAMERA_PITCH_RAD, MAX_CAMERA_PITCH_RAD);
        let (forward, _, _) = self.basis();
        self.target = eye + forward * self.distance;
    }

    /// Translate both the camera eye and orbit target together in world space (free-fly preview).
    pub fn fly_translate(&mut self, delta: Vec3) {
        if !delta.is_finite() {
            return;
        }
        self.target += delta;
    }

    pub fn pan(&mut self, dx: f32, dy: f32, viewport_h: f32) {
        let (_, right, up) = self.basis();
        let world_per_px = match self.projection {
            ProjectionMode::Orthographic => (2.0 * self.ortho_half_height) / viewport_h.max(1.0),
            ProjectionMode::Perspective => {
                (2.0 * self.distance * (self.fov_y_deg.to_radians() * 0.5).tan())
                    / viewport_h.max(1.0)
            }
        };
        self.target += (-right * dx + up * dy) * world_per_px;
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (1.0 - scroll_delta * 0.12).clamp(0.5, 1.8);
        self.distance = (self.distance * factor).clamp(0.5, MAX_CAMERA_DISTANCE);
        self.ortho_half_height =
            (self.ortho_half_height * factor).clamp(0.2, MAX_CAMERA_ORTHO_HALF_HEIGHT);
        self.sync_clip_planes();
    }

    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let forward_from_target = Vec3::new(cp * sy, sp, cp * cy).normalize_or_zero();
        let forward = if forward_from_target.length_squared() > 1e-6 {
            -forward_from_target
        } else {
            Vec3::NEG_Z
        };
        let mut right0 = forward.cross(Vec3::Y).normalize_or_zero();
        if right0.length_squared() < 1e-6 {
            // Preserve valid orthonormal basis even at vertical pitch singularities (`pitch = ±π/2`).
            right0 = Vec3::new(cy, 0.0, -sy).normalize_or_zero();
            if right0.length_squared() < 1e-6 {
                right0 = Vec3::X;
            }
        }
        let up0 = right0.cross(forward).normalize_or_zero();
        let up0 = if up0.length_squared() > 1e-6 {
            up0
        } else {
            Vec3::Y
        };
        if self.roll_rad.is_finite() && self.roll_rad.abs() > 1e-6 {
            let (sr, cr) = self.roll_rad.sin_cos();
            let right = (right0 * cr + up0 * sr).normalize_or_zero();
            let up = (-right0 * sr + up0 * cr).normalize_or_zero();
            (forward, right, up)
        } else {
            (forward, right0, up0)
        }
    }

    pub fn eye_position(&self) -> Vec3 {
        let (forward, _, _) = self.basis();
        self.target - forward * self.distance
    }

    /// Compute a world-space ray `(origin, dir)` from normalized screen UV `(u, v) in [0, 1]^2`.
    pub fn screen_uv_ray(&self, uv_x: f32, uv_y: f32, aspect: f32) -> (Vec3, Vec3) {
        let ndc_x = uv_x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv_y * 2.0;
        let (forward, right, up) = self.basis();
        let eye = self.eye_position();
        match self.projection {
            ProjectionMode::Orthographic => {
                let hh = self.ortho_half_height;
                let hw = hh * aspect.max(0.01);
                let origin = eye + right * (ndc_x * hw) + up * (ndc_y * hh);
                (origin, forward.normalize())
            }
            ProjectionMode::Perspective => {
                let tan_half = (self.fov_y_deg.to_radians() * 0.5).tan();
                let dir = (forward
                    + right * (ndc_x * tan_half * aspect.max(0.01))
                    + up * (ndc_y * tan_half))
                    .normalize();
                (eye, dir)
            }
        }
    }

    /// Project a 3D world position to normalized screen UV `(u, v) in [0, 1]^2` and linear camera depth,
    /// using the exact same snapped `view` / `proj` matrices as `build_uniform`.
    pub fn world_to_screen_uv(
        &self,
        world_pos: Vec3,
        virt_w: u32,
        virt_h: u32,
    ) -> Option<(glam::Vec2, f32)> {
        let u = self.build_uniform(virt_w, virt_h, 0.0);
        let view = Mat4::from_cols_array_2d(&u.view);
        let view_proj = Mat4::from_cols_array_2d(&u.view_proj);
        let vpos = view * glam::Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        let depth = -vpos.z;
        if depth <= self.near * 0.5 || depth >= self.far {
            return None;
        }
        let clip = view_proj * glam::Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        if clip.w.abs() < 1e-5 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        let uv_x = ndc.x * 0.5 + 0.5;
        let uv_y = 0.5 - ndc.y * 0.5;
        Some((glam::Vec2::new(uv_x, uv_y), depth))
    }

    pub fn build_uniform(&self, virt_w: u32, virt_h: u32, elapsed_time: f32) -> CameraUniform {
        self.build_uniform_jittered(virt_w, virt_h, elapsed_time, [0.0, 0.0])
    }

    pub fn build_uniform_jittered(
        &self,
        virt_w: u32,
        virt_h: u32,
        elapsed_time: f32,
        jitter_px: [f32; 2],
    ) -> CameraUniform {
        let vw = virt_w.max(1) as f32;
        let vh = virt_h.max(1) as f32;
        let aspect = vw / vh;

        let (_, right, up) = self.basis();
        let mut target = self.target;
        let jitter_active = jitter_px[0] != 0.0 || jitter_px[1] != 0.0;
        // Disable integer pixel snapping whenever sub-pixel temporal jitter is active;
        // otherwise `floor(center_px) + 0.5` snaps splats across full integer pixels every frame.
        let effective_pixel_snap = self.pixel_snap && !jitter_active;

        if self.projection == ProjectionMode::Orthographic && effective_pixel_snap {
            let world_per_px = (2.0 * self.ortho_half_height) / vh;
            if world_per_px > 1e-6 {
                let rx = target.dot(right);
                let uy = target.dot(up);
                let snap_rx = (rx / world_per_px).round() * world_per_px;
                let snap_uy = (uy / world_per_px).round() * world_per_px;
                target += right * (snap_rx - rx) + up * (snap_uy - uy);
            }
        }

        let (forward, _, view_up) = self.basis();
        let eye = target - forward * self.distance.max(0.0);
        let up_arg = if view_up.is_finite() && view_up.length_squared() > 0.25 {
            view_up
        } else {
            Vec3::Y
        };
        // Use `look_to_rh` with explicit orthonormal `forward` so `distance == 0.0` (eye == target)
        // never produces a degenerate or NaN view matrix.
        let view = Mat4::look_to_rh(eye, forward, up_arg);

        let (mut proj, focal_x, focal_y, is_ortho) = match self.projection {
            ProjectionMode::Perspective => {
                let fov_rad = self.fov_y_deg.to_radians();
                let proj = Mat4::perspective_rh(fov_rad, aspect, self.near, self.far);
                let fy = 0.5 * vh / (fov_rad * 0.5).tan();
                let fx = fy;
                (proj, fx, fy, 0.0)
            }
            ProjectionMode::Orthographic => {
                let hh = self.ortho_half_height;
                let hw = hh * aspect;
                let proj = Mat4::orthographic_rh(-hw, hw, -hh, hh, self.near, self.far);
                let sx = vw / (2.0 * hw);
                let sy = vh / (2.0 * hh);
                (proj, sx, sy, 1.0)
            }
        };

        if jitter_active {
            let jitter_ndc_x = 2.0 * jitter_px[0] / vw;
            let jitter_ndc_y = -2.0 * jitter_px[1] / vh;
            let jitter_mat = Mat4::from_translation(Vec3::new(jitter_ndc_x, jitter_ndc_y, 0.0));
            proj = jitter_mat * proj;
        }

        let view_proj = proj * view;
        CameraUniform {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            eye_time: [eye.x, eye.y, eye.z, elapsed_time],
            viewport_focal: [vw, vh, focal_x, focal_y],
            params: [
                is_ortho,
                self.near,
                self.far,
                if effective_pixel_snap { 1.0 } else { 0.0 },
            ],
        }
    }

    #[cfg(test)]
    pub fn project_cov_2d(
        &self,
        world_pos: Vec3,
        cov3d: [f32; 6],
        virt_w: u32,
        virt_h: u32,
    ) -> Option<(Vec2, [f32; 3], f32)> {
        let u = self.build_uniform(virt_w, virt_h, 0.0);
        let view = Mat4::from_cols_array_2d(&u.view);
        let t = view * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        let depth = -t.z;
        if depth <= self.near || depth >= self.far {
            return None;
        }
        let fx = u.viewport_focal[2];
        let fy = u.viewport_focal[3];
        let is_ortho = u.params[0] > 0.5;

        let sigma = Mat3::from_cols(
            Vec3::new(cov3d[0], cov3d[1], cov3d[2]),
            Vec3::new(cov3d[1], cov3d[3], cov3d[4]),
            Vec3::new(cov3d[2], cov3d[4], cov3d[5]),
        );
        let w = Mat3::from_mat4(view);
        let cov_view = w * sigma * w.transpose();

        let (j0, j1) = if is_ortho {
            (Vec3::new(fx, 0.0, 0.0), Vec3::new(0.0, -fy, 0.0))
        } else {
            let inv_z = 1.0 / depth;
            let inv_z2 = inv_z * inv_z;
            (
                Vec3::new(fx * inv_z, 0.0, fx * t.x * inv_z2),
                Vec3::new(0.0, -fy * inv_z, -fy * t.y * inv_z2),
            )
        };

        let a = j0.dot(cov_view * j0) + 0.3;
        let b = j0.dot(cov_view * j1);
        let c = j1.dot(cov_view * j1) + 0.3;

        let vp = Mat4::from_cols_array_2d(&u.view_proj);
        let clip = vp * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
        let ndc = clip.truncate() / clip.w;
        let px = Vec2::new(
            (ndc.x * 0.5 + 0.5) * virt_w as f32,
            (0.5 - ndc.y * 0.5) * virt_h as f32,
        );
        Some((px, [a, b, c], depth))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perspective_and_ortho_covariance_projection_are_positive_definite() {
        let cov = [0.02, 0.002, -0.001, 0.018, 0.001, 0.005];
        for mode in [ProjectionMode::Orthographic, ProjectionMode::Perspective] {
            let mut cam = OrbitCamera::new_isometric();
            cam.projection = mode;
            let (_, [a, b, c], depth) = cam
                .project_cov_2d(Vec3::new(0.3, 0.4, -0.2), cov, 480, 270)
                .expect("should be visible");
            assert!(depth > 0.0);
            let det = a * c - b * b;
            assert!(det > 0.0, "mode={mode:?} det={det}");
            let inv_a = c / det;
            let inv_b = -b / det;
            let inv_c = a / det;
            assert!((a * inv_a + b * inv_b - 1.0).abs() < 1e-4);
            assert!((a * inv_b + b * inv_c).abs() < 1e-4);
            assert!((b * inv_b + c * inv_c - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn world_to_screen_uv_roundtrips_with_screen_uv_ray() {
        for mode in [ProjectionMode::Orthographic, ProjectionMode::Perspective] {
            let mut cam = OrbitCamera::new_isometric();
            cam.projection = mode;
            cam.pixel_snap = false;
            let p = Vec3::new(0.6, 0.4, -0.5);
            let (uv, depth) = cam.world_to_screen_uv(p, 320, 200).expect("visible");
            assert!(depth > 0.0);
            let (ro, rd) = cam.screen_uv_ray(uv.x, uv.y, 320.0 / 200.0);
            let to_p = p - ro;
            let closest = ro + rd * to_p.dot(rd);
            assert!(
                (closest - p).length() < 1e-3,
                "mode={mode:?} err={}",
                (closest - p).length()
            );
        }
    }

    #[test]
    fn jittered_uniform_disables_pixel_snap_and_embeds_exact_ndc_offset() {
        for mode in [ProjectionMode::Orthographic, ProjectionMode::Perspective] {
            let mut cam = OrbitCamera::new_isometric();
            cam.projection = mode;
            cam.pixel_snap = true;
            let jpx = [0.25, -0.375];
            let u = cam.build_uniform_jittered(640, 360, 0.0, jpx);
            assert_eq!(u.params[3], 0.0, "jittered frame must disable GPU pixel_snap");
            assert!(cam.pixel_snap, "camera.pixel_snap user setting must stay untouched");

            let is_ortho = u.params[0] > 0.5;
            let extracted_ndc = if is_ortho {
                [u.proj[3][0], u.proj[3][1]]
            } else {
                [-u.proj[2][0], -u.proj[2][1]]
            };
            let expected_x = 2.0 * jpx[0] / 640.0;
            let expected_y = -2.0 * jpx[1] / 360.0;
            assert!((extracted_ndc[0] - expected_x).abs() < 1e-6);
            assert!((extracted_ndc[1] - expected_y).abs() < 1e-6);
        }

        let mut cam_p = OrbitCamera::new_isometric();
        cam_p.set_perspective_preset();
        assert!(!cam_p.pixel_snap, "perspective preset should disable pixel_snap");

        // Dynamic Halton cycle covers (-0.5, 0.5) and wraps at phase_count
        let j0 = halton_jitter_23_cycle(0, 32);
        let j32 = halton_jitter_23_cycle(32, 32);
        assert_eq!(j0, j32);
        assert!(j0[0] > -0.5 && j0[0] < 0.5 && j0[1] > -0.5 && j0[1] < 0.5);
    }

    #[test]
    fn fps_look_keeps_eye_position_fixed_and_turns_intuitively() {
        let mut cam = OrbitCamera::new_isometric();
        cam.set_perspective_preset();
        cam.yaw = 0.0;
        cam.pitch = 0.0;
        let eye_before = cam.eye_position();
        let (_, right_before, _) = cam.basis();

        cam.fps_look(20.0, -15.0);
        let eye_after = cam.eye_position();
        assert!(
            (eye_after - eye_before).length() < 1e-4,
            "fps_look must rotate around eye_position without translating eye"
        );
        let (fwd_after, _, _) = cam.basis();
        assert!(
            fwd_after.dot(right_before) > 0.0,
            "dragging mouse right must turn forward toward right"
        );
        assert!(
            fwd_after.y > 0.0,
            "dragging mouse up (dy < 0) must pitch forward upward"
        );

        // Pitch limit matches orbit() / CameraPatch (±MAX_CAMERA_PITCH_RAD)
        cam.fps_look(0.0, 10_000.0);
        assert_eq!(cam.pitch, MAX_CAMERA_PITCH_RAD);
        cam.fps_look(0.0, -20_000.0);
        assert_eq!(cam.pitch, -MAX_CAMERA_PITCH_RAD);

        // Non-finite input must be ignored cleanly
        let target_before_nan = cam.target;
        let yaw_before_nan = cam.yaw;
        cam.fps_look(f32::NAN, f32::INFINITY);
        cam.fly_translate(Vec3::new(f32::NAN, 1.0, 0.0));
        assert_eq!(cam.target, target_before_nan);
        assert_eq!(cam.yaw, yaw_before_nan);

        // fly_translate shifts eye and target identically while keeping distance invariant
        let eye_pre_fly = cam.eye_position();
        let dist_pre_fly = cam.distance;
        let delta = Vec3::new(1.5, -0.5, 2.25);
        cam.fly_translate(delta);
        assert!((cam.eye_position() - (eye_pre_fly + delta)).length() < 1e-4);
        assert_eq!(cam.distance, dist_pre_fly);
    }

    #[test]
    fn adaptive_clip_planes_preserve_small_defaults_and_scale_for_large_whiteboxes() {
        // 1. Conventional small scenes stay on exact 0.1 / 120.0 defaults
        let mut small = OrbitCamera::new_isometric();
        small.frame_bounds(Vec3::ZERO, 3.0);
        assert_eq!(small.near, 0.1);
        assert_eq!(small.far, 120.0);
        small.zoom(1.0);
        assert_eq!(small.near, 0.1);
        assert_eq!(small.far, 120.0);

        // 2. Large architectural levels (100m - 2000m radius) expand far & near safely
        for radius in [100.0_f32, 500.0, 2000.0, 10_000.0] {
            let mut cam = OrbitCamera::new_isometric();
            cam.frame_bounds(Vec3::ZERO, radius);
            assert!(
                cam.far <= MAX_CAMERA_FAR,
                "far={} must stay below 50,000m GPU sky sentinel",
                cam.far
            );
            assert!(
                cam.far > cam.distance,
                "target at distance={} must remain inside far={}",
                cam.distance,
                cam.far
            );
            assert!(
                cam.near >= 0.1 && cam.near <= 2.0,
                "near={} out of expected range for radius={radius}",
                cam.near
            );
            if cam.far <= 16_000.0 {
                assert!(
                    cam.far / cam.near <= 8000.5,
                    "depth ratio far/near={} exceeded 8000 for radius={radius}",
                    cam.far / cam.near
                );
            }
        }

        // 3. Zooming out to 4000m expands far/near, and zooming back in pulls near down without clipping target
        let mut cam = OrbitCamera::new_isometric();
        cam.distance = 3500.0;
        cam.zoom(-10.0); // zooms out to max clamp 4000.0
        assert_eq!(cam.distance, MAX_CAMERA_DISTANCE);
        assert_eq!(cam.far, 14_000.0);
        assert!((cam.near - 1.75).abs() < 1e-4);

        // Zoom all the way in to 0.5m close-up inspection
        for _ in 0..40 {
            cam.zoom(5.0);
        }
        assert_eq!(cam.distance, 0.5);
        assert_eq!(
            cam.far, 14_000.0,
            "far should remain wide so distant level walls stay visible"
        );
        assert!(
            cam.near <= 0.15 && cam.near < cam.distance,
            "near={} must pull back to avoid clipping target at distance={}",
            cam.near,
            cam.distance
        );
    }

    #[test]
    fn orbit_camera_ron_and_json_serialization_roundtrip_remains_compatible() {
        // Legacy RON payload without optional `roll_rad` and with custom near/far (e.g. cornell_box)
        let legacy_ron = r#"(
            target: (0.0, 0.5, 0.0),
            yaw: 0.7853982,
            pitch: 0.6154797,
            distance: 9.0,
            fov_y_deg: 42.0,
            ortho_half_height: 3.1,
            near: 0.1,
            far: 60.0,
            projection: perspective,
            pixel_snap: false,
            auto_turntable: false,
            turntable_speed: 0.45,
        )"#;
        let parsed: OrbitCamera = ron::from_str(legacy_ron).expect("legacy RON must deserialize");
        assert_eq!(parsed.roll_rad, 0.0);
        assert_eq!(parsed.near, 0.1);
        assert_eq!(parsed.far, 60.0);

        let json = serde_json::to_string(&parsed).expect("serialize JSON");
        let roundtrip: OrbitCamera = serde_json::from_str(&json).expect("deserialize JSON");
        assert_eq!(roundtrip.near, 0.1);
        assert_eq!(roundtrip.far, 60.0);
        assert_eq!(roundtrip.projection, ProjectionMode::Perspective);
    }

    #[test]
    fn zero_arm_and_ultra_close_camera_produce_finite_matrices_and_consistent_center_ray() {
        for dist in [0.0f32, 0.03f32] {
            let mut cam = OrbitCamera::new_isometric();
            cam.set_perspective_preset();
            cam.target = Vec3::new(3.5, 2.0, -4.2);
            cam.yaw = 1.23;
            cam.pitch = 0.42;
            cam.roll_rad = 12.0f32.to_radians();
            cam.distance = dist;

            let (fwd, right, up) = cam.basis();
            assert!(fwd.is_finite() && (fwd.length() - 1.0).abs() < 1e-4);
            assert!(right.is_finite() && (right.length() - 1.0).abs() < 1e-4);
            assert!(up.is_finite() && (up.length() - 1.0).abs() < 1e-4);
            assert!(fwd.dot(right).abs() < 1e-4 && fwd.dot(up).abs() < 1e-4);

            for jitter in [[0.0, 0.0], [0.25, -0.375]] {
                let u = cam.build_uniform_jittered(1280, 720, 1.0, jitter);
                assert!(u.view.iter().flatten().all(|v| v.is_finite()));
                assert!(u.proj.iter().flatten().all(|v| v.is_finite()));
                assert!(u.view_proj.iter().flatten().all(|v| v.is_finite()));
            }

            let eye = cam.eye_position();
            let front_pt = eye + fwd * 5.0;
            let (uv, depth) = cam
                .world_to_screen_uv(front_pt, 1280, 720)
                .expect("point directly ahead must project cleanly even at zero arm");
            assert!(depth > 0.0);
            assert!(
                (uv.x - 0.5).abs() < 1e-3 && (uv.y - 0.5).abs() < 1e-3,
                "dist={dist} projected uv={uv:?} expected (0.5, 0.5)"
            );

            let (ro, rd) = cam.screen_uv_ray(0.5, 0.5, 1280.0 / 720.0);
            assert!((ro - eye).length() < 1e-4);
            assert!(
                (rd - fwd).length() < 1e-3,
                "dist={dist} center ray {rd:?} must match forward {fwd:?}"
            );
        }

        // Extreme vertical pitch singularities must still yield finite orthonormal bases.
        for pitch in [std::f32::consts::FRAC_PI_2, -std::f32::consts::FRAC_PI_2] {
            let mut cam = OrbitCamera::new_isometric();
            cam.set_perspective_preset();
            cam.pitch = pitch;
            cam.distance = 0.0;
            let (fwd, right, up) = cam.basis();
            assert!(fwd.is_finite() && right.is_finite() && up.is_finite());
            let u = cam.build_uniform(640, 360, 0.0);
            assert!(u.view.iter().flatten().all(|v| v.is_finite()));
            assert!(u.view_proj.iter().flatten().all(|v| v.is_finite()));
        }
    }
}
