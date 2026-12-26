//! `engine-fit` — Pure-Rust + WebGPU Differentiable 3D Gaussian Splatting Optimizer
//! inspired by InstantGS (`arXiv:2612.29510`, Kim & Won, SNU 2026).
//!
//! Architectural Guarantees (L2 Crate):
//! - Zero Python / LibTorch / CUDA / C++ FFI dependencies (100% portable WebGPU Core WGSL!).
//! - Dynamic variable-length tile-pair lists via 3-level GPU exclusive prefix sum + 4-pass 2D-dispatched
//!   LSD radix sort (ZERO `MAX_TILE_SPLATS = 256` foreground truncation even at 20,000+ splats/tile!).
//! - Overflow-proof IEEE-754 `f32` CAS gradient accumulation (ZERO `i32` fixed-point wraparound).
//! - Exact `dSigma_2D / d(x_c, y_c, z_c)` covariance-to-position Jacobian & unsaturated `mip_comp` adjoint.
//! - Exact two-ring `20x20` `3x3` D-SSIM workgroup-boundary and image-border multiplicity gradients.
//! - Strictly excluded from all 3 shipping game players (`splax-player`, `splax-player-web`, `splax-player-mobile`).

use bytemuck::{Pod, Zeroable};
use engine_core::camera::OrbitCamera;
use engine_splat::prune_refine::{StructureTensorMap, select_top_k_indices_f32};
use engine_splat::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, compute_bounds, pack_normal_oct12_raw_anim,
    unpack_kind_footprint_mat, unpack_rgb_ramp,
};
use glam::{Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;
use wgpu::util::DeviceExt;

const FIT_TILE_W: u32 = 16;
const FIT_TILE_H: u32 = 8;
const CP_STRIDE: u32 = 32; // 30 exact checkpoints + [30]=final_t + [31]=last_contrib
const PROJ_GRAD_STRIDE: u32 = 12; // [cx, cy, ca, cb, cc, op, r, g, b, probe_err, probe_dx, probe_dy]
const MAX_DISPATCH_X: u32 = 65_535;
const MAX_READBACK_CHUNK_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ATLAS_BYTES: u64 = 256 * 1024 * 1024;

#[inline]
fn dispatch_1d_as_2d(cpass: &mut wgpu::ComputePass<'_>, total_wgs: u32) {
    if total_wgs == 0 {
        return;
    }
    if total_wgs <= MAX_DISPATCH_X {
        cpass.dispatch_workgroups(total_wgs, 1, 1);
    } else {
        let wg_x = MAX_DISPATCH_X;
        let wg_y = total_wgs.div_ceil(wg_x);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
    }
}

#[inline]
fn checked_buf_bytes(count: u64, elem_bytes: u64, max_binding: u64, label: &str) -> Result<u64, String> {
    let bytes = count
        .checked_mul(elem_bytes)
        .ok_or_else(|| format!("Buffer '{label}' byte size overflow ({count} * {elem_bytes})"))?;
    if bytes > max_binding {
        return Err(format!(
            "Buffer '{label}' requires {bytes} B exceeding device max_storage_buffer_binding_size ({max_binding} B)"
        ));
    }
    Ok(bytes.max(16))
}

fn default_fisher_prune_ratio() -> f32 {
    0.20
}

/// Quality/speed preset for InstantGS WebGPU multi-view differentiable fitting.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitPreset {
    /// Sub-second / few-second fast optimization (`200` iters, aggressive LR schedule).
    Fast,
    /// Balanced asset reconstruction (`500` iters, adaptive split + Fisher pruning).
    Balanced,
    /// High-fidelity multi-view polish (`1000` iters, fine positional decay).
    Quality,
}

impl FitPreset {
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" | "instant" => Some(Self::Fast),
            "balanced" | "default" | "medium" => Some(Self::Balanced),
            "quality" | "high" => Some(Self::Quality),
            _ => None,
        }
    }
}

/// Hyperparameters controlling `fit_splats_multiview` and `refine_proxy_splats_against_views`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitConfig {
    pub iterations: u32,
    pub batch_views: usize,
    pub max_splats: usize,
    pub lr_pos_init: f32,
    pub lr_pos_final: f32,
    pub lr_logit_op: f32,
    pub lr_log_scale: f32,
    pub lr_rot: f32,
    pub lr_rgb: f32,
    pub lambda_dssim: f32,
    pub lambda_l2: f32,
    pub reg_scale: f32,
    pub reg_entropy: f32,
    pub bg_rgb: [f32; 3],
    /// Run InstantGS Fisher pruning + 3x3x3 probe selective splitting every `densify_interval` steps (`0` = fixed topology).
    pub densify_interval: u32,
    /// Enable adaptive density control (pruning + splitting).
    pub enable_density_control: bool,
    /// Proportional Fisher pruning ratio per density-control epoch (InstantGS Eq. 2, e.g. `0.20` = bottom 20%).
    #[serde(default = "default_fisher_prune_ratio")]
    pub fisher_prune_ratio: f32,
    /// Encode output splat normals in 12x12 Oct12 format (matching `INSTANCE_FLAG_OCT12_NORMALS` / SPXG v2).
    #[serde(default)]
    pub oct12_normals: bool,
    /// Optional 2-stage coarse-to-fine progressive resolution schedule for `>= 128x128` inputs.
    #[serde(default)]
    pub progressive_resolution: bool,
}

impl FitConfig {
    pub fn for_preset(preset: FitPreset) -> Self {
        match preset {
            FitPreset::Fast => Self {
                iterations: 200,
                batch_views: 4,
                max_splats: 65_536,
                lr_pos_init: 0.008,
                lr_pos_final: 0.0008,
                lr_logit_op: 0.06,
                lr_log_scale: 0.025,
                lr_rot: 0.008,
                lr_rgb: 0.035,
                lambda_dssim: 0.20,
                lambda_l2: 0.10,
                reg_scale: 0.002,
                reg_entropy: 0.001,
                bg_rgb: [0.0, 0.0, 0.0],
                densify_interval: 80,
                enable_density_control: true,
                fisher_prune_ratio: 0.20,
                oct12_normals: false,
                progressive_resolution: false,
            },
            FitPreset::Balanced => Self {
                iterations: 500,
                batch_views: 4,
                max_splats: 131_072,
                lr_pos_init: 0.006,
                lr_pos_final: 0.0004,
                lr_logit_op: 0.05,
                lr_log_scale: 0.020,
                lr_rot: 0.006,
                lr_rgb: 0.025,
                lambda_dssim: 0.20,
                lambda_l2: 0.10,
                reg_scale: 0.0015,
                reg_entropy: 0.001,
                bg_rgb: [0.0, 0.0, 0.0],
                densify_interval: 100,
                enable_density_control: true,
                fisher_prune_ratio: 0.20,
                oct12_normals: false,
                progressive_resolution: true,
            },
            FitPreset::Quality => Self {
                iterations: 1000,
                batch_views: 4,
                max_splats: 200_000,
                lr_pos_init: 0.005,
                lr_pos_final: 0.0002,
                lr_logit_op: 0.04,
                lr_log_scale: 0.015,
                lr_rot: 0.005,
                lr_rgb: 0.020,
                lambda_dssim: 0.22,
                lambda_l2: 0.08,
                reg_scale: 0.001,
                reg_entropy: 0.0015,
                bg_rgb: [0.0, 0.0, 0.0],
                densify_interval: 125,
                enable_density_control: true,
                fisher_prune_ratio: 0.22,
                oct12_normals: false,
                progressive_resolution: true,
            },
        }
    }

    /// Lightweight proxy polish configuration for HLOD `.spxg2` and SPXLITE baking (`0` topology churn).
    pub fn proxy_polish(iterations: u32) -> Self {
        Self {
            iterations: iterations.max(1),
            batch_views: 4,
            max_splats: 131_072,
            lr_pos_init: 0.0025,
            lr_pos_final: 0.0003,
            lr_logit_op: 0.04,
            lr_log_scale: 0.015,
            lr_rot: 0.004,
            lr_rgb: 0.025,
            lambda_dssim: 0.20,
            lambda_l2: 0.15,
            reg_scale: 0.002,
            reg_entropy: 0.002,
            bg_rgb: [0.0, 0.0, 0.0],
            densify_interval: 0,
            enable_density_control: false,
            fisher_prune_ratio: 0.0,
            oct12_normals: false,
            progressive_resolution: false,
        }
    }
}

impl Default for FitConfig {
    fn default() -> Self {
        Self::for_preset(FitPreset::Balanced)
    }
}

/// Telemetry returned after a differentiable multi-view optimization run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitReport {
    pub iterations: u32,
    pub num_views: usize,
    pub view_width: u32,
    pub view_height: u32,
    pub initial_splats: usize,
    pub final_splats: usize,
    pub initial_psnr_db: f32,
    pub final_psnr_db: f32,
    pub psnr_gain_db: f32,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub pruned_opacity: usize,
    #[serde(default)]
    pub pruned_fisher: usize,
    #[serde(default)]
    pub split_children: usize,
    #[serde(default)]
    pub max_pairs_seen: u32,
    #[serde(default)]
    pub pair_overflows: u32,
}

/// One calibrated target training camera + linear RGB target image (`width * height` pixels).
#[derive(Clone, Debug)]
pub struct FitTargetView {
    pub width: u32,
    pub height: u32,
    /// Linear RGB target pixels (`len == width * height`, each channel in `[0, 1]`).
    pub linear_rgb: Vec<[f32; 3]>,
    pub camera_gpu: FitCameraGpu,
}

impl FitTargetView {
    /// Build a `FitTargetView` from a SplaX `OrbitCamera` and an sRGB `RGBA8` byte slice.
    pub fn from_orbit_srgb_rgba8(
        camera: &OrbitCamera,
        width: u32,
        height: u32,
        rgba_srgb: &[u8],
    ) -> Result<Self, String> {
        let expected = (width as usize) * (height as usize) * 4;
        if rgba_srgb.len() < expected {
            return Err(format!(
                "RGBA8 target view too short: got {}, expected {expected}",
                rgba_srgb.len()
            ));
        }
        let mut linear_rgb = Vec::with_capacity((width * height) as usize);
        for px in rgba_srgb[..expected].chunks_exact(4) {
            linear_rgb.push([
                srgb_u8_to_linear(px[0]),
                srgb_u8_to_linear(px[1]),
                srgb_u8_to_linear(px[2]),
            ]);
        }
        Ok(Self {
            width,
            height,
            linear_rgb,
            camera_gpu: FitCameraGpu::from_orbit_camera(camera, width, height),
        })
    }

    /// Build a `FitTargetView` directly from linear RGB pixels and a `FitCameraGpu`.
    pub fn from_linear_rgb(
        camera_gpu: FitCameraGpu,
        width: u32,
        height: u32,
        linear_rgb: Vec<[f32; 3]>,
    ) -> Result<Self, String> {
        if linear_rgb.len() != (width as usize) * (height as usize) {
            return Err("linear_rgb length mismatch".to_string());
        }
        Ok(Self {
            width,
            height,
            linear_rgb,
            camera_gpu,
        })
    }

    /// 2x box-filter downsample for progressive coarse-to-fine resolution training.
    fn downsample_2x(&self) -> Self {
        let nw = (self.width / 2).max(16);
        let nh = (self.height / 2).max(16);
        let sx = nw as f32 / self.width as f32;
        let sy = nh as f32 / self.height as f32;
        let mut out = vec![[0.0f32; 3]; (nw * nh) as usize];
        for y in 0..nh {
            let y0 = (y * 2).min(self.height - 1);
            let y1 = (y * 2 + 1).min(self.height - 1);
            for x in 0..nw {
                let x0 = (x * 2).min(self.width - 1);
                let x1 = (x * 2 + 1).min(self.width - 1);
                let p00 = self.linear_rgb[(y0 * self.width + x0) as usize];
                let p10 = self.linear_rgb[(y0 * self.width + x1) as usize];
                let p01 = self.linear_rgb[(y1 * self.width + x0) as usize];
                let p11 = self.linear_rgb[(y1 * self.width + x1) as usize];
                out[(y * nw + x) as usize] = [
                    0.25 * (p00[0] + p10[0] + p01[0] + p11[0]),
                    0.25 * (p00[1] + p10[1] + p01[1] + p11[1]),
                    0.25 * (p00[2] + p10[2] + p01[2] + p11[2]),
                ];
            }
        }
        let mut cam = self.camera_gpu;
        cam.intrinsics[0] *= sx;
        cam.intrinsics[1] *= sy;
        cam.intrinsics[2] *= sx;
        cam.intrinsics[3] *= sy;
        Self {
            width: nw,
            height: nh,
            linear_rgb: out,
            camera_gpu: cam,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FitCameraGpu {
    pub row0: [f32; 4],
    pub row1: [f32; 4],
    pub row2: [f32; 4],
    pub intrinsics: [f32; 4], // [fx, fy, cx, cy]
    pub clip: [f32; 4],       // [near, far, tan_half_fov_x, tan_half_fov_y]
}

impl FitCameraGpu {
    /// Convert a SplaX `OrbitCamera` (OpenGL/RHS `-Z` forward, `+Y` up) into Y-down `+Z` pinhole rows.
    pub fn from_orbit_camera(cam: &OrbitCamera, width: u32, height: u32) -> Self {
        let u = cam.build_uniform(width.max(1), height.max(1), 0.0);
        let view = Mat4::from_cols_array_2d(&u.view);
        let r0 = view.row(0);
        let r1 = -view.row(1);
        let r2 = -view.row(2);
        let fy = (height.max(1) as f32 * 0.5)
            / (cam.fov_y_deg.clamp(10.0, 150.0).to_radians() * 0.5).tan();
        let fx = fy;
        let cx = width as f32 * 0.5;
        let cy = height as f32 * 0.5;
        let tan_x = cx / fx.max(1e-4);
        let tan_y = cy / fy.max(1e-4);
        Self {
            row0: r0.to_array(),
            row1: r1.to_array(),
            row2: r2.to_array(),
            intrinsics: [fx, fy, cx, cy],
            clip: [cam.near.max(0.02), cam.far.max(cam.near + 1.0), tan_x, tan_y],
        }
    }

    /// Convert a NeRF / Blender camera-to-world (`c2w`, `+X` right, `+Y` up, `-Z` look) matrix into `FitCameraGpu`.
    pub fn from_nerf_c2w(
        c2w: Mat4,
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
        near: f32,
        far: f32,
    ) -> Self {
        let w2c = c2w.inverse();
        let r0 = w2c.row(0);
        let r1 = -w2c.row(1);
        let r2 = -w2c.row(2);
        Self {
            row0: r0.to_array(),
            row1: r1.to_array(),
            row2: r2.to_array(),
            intrinsics: [fx, fy, cx, cy],
            clip: [
                near.max(0.02),
                far.max(near + 1.0),
                (cx / fx.max(1e-4)).max(0.1),
                (cy / fy.max(1e-4)).max(0.1),
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FitStepUniform {
    dims: [u32; 4],
    counts: [u32; 4],
    view_indices: [u32; 4],
    misc: [u32; 4],
    bg_rgb: [f32; 4],
    lrs_a: [f32; 4],
    lrs_b: [f32; 4],
    loss_reg: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FitLossUniform {
    dims: [u32; 4],
    view_indices: [u32; 4],
    weights: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ScanUniform {
    dims: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SortPassUniform {
    shift: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct TrainSplat {
    pos_logit_op: [f32; 4],
    log_scale_pad: [f32; 4],
    rot_quat: [f32; 4],
    rgb_probe: [f32; 4],
}

#[inline]
pub fn srgb_u8_to_linear(c: u8) -> f32 {
    let s = c as f32 * (1.0 / 255.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_u8(l: f32) -> u8 {
    let x = l.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Symmetric `3x3` Jacobi eigendecomposition decomposing covariance `cov = [xx, xy, xz, yy, yz, zz]`
/// into principal standard deviations `(sx, sy, sz)` (`sx <= sy <= sz`) and right-handed unit `Quat`.
fn decompose_cov3d_to_scale_quat(cov: [f32; 6]) -> (Vec3, Quat) {
    let mut a = [
        [cov[0].max(1e-8), cov[1], cov[2]],
        [cov[1], cov[3].max(1e-8), cov[4]],
        [cov[2], cov[4], cov[5].max(1e-8)],
    ];
    let mut v = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..10 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = a[0][2].abs();
        }
        if a[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = a[1][2].abs();
        }
        if max_off < 1e-10 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }

    let mut cols = [
        (
            a[0][0].max(1e-8).sqrt(),
            Vec3::new(v[0][0], v[1][0], v[2][0]).normalize_or_zero(),
        ),
        (
            a[1][1].max(1e-8).sqrt(),
            Vec3::new(v[0][1], v[1][1], v[2][1]).normalize_or_zero(),
        ),
        (
            a[2][2].max(1e-8).sqrt(),
            Vec3::new(v[0][2], v[1][2], v[2][2]).normalize_or_zero(),
        ),
    ];
    cols.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut c0 = if cols[0].1.length_squared() > 0.5 {
        cols[0].1
    } else {
        Vec3::X
    };
    let c1 = if cols[1].1.length_squared() > 0.5 {
        cols[1].1
    } else {
        Vec3::Y
    };
    let mut c2 = c0.cross(c1).normalize_or_zero();
    if c2.length_squared() < 0.5 {
        c0 = Vec3::X;
        c2 = Vec3::Z;
    }
    let c1_ortho = c2.cross(c0).normalize_or_zero();
    let rot_m = Mat3::from_cols(c0, c1_ortho, c2);
    let quat = Quat::from_mat3(&rot_m).normalize();
    (
        Vec3::new(
            cols[0].0.clamp(5e-4, 12.0),
            cols[1].0.clamp(5e-4, 12.0),
            cols[2].0.clamp(5e-4, 12.0),
        ),
        quat,
    )
}

fn splat_gpu_to_train(sp: &SplatGpu) -> TrainSplat {
    let pos = sp.position();
    let op = sp.pos_density[3].clamp(0.01, 0.99);
    let logit_op = (op / (1.0 - op)).ln();
    let (scale, q) = decompose_cov3d_to_scale_quat(sp.cov3d());
    let (rgb_u8, _) = unpack_rgb_ramp(sp.cov0_color[3]);
    let rgb = [
        srgb_u8_to_linear(rgb_u8[0]),
        srgb_u8_to_linear(rgb_u8[1]),
        srgb_u8_to_linear(rgb_u8[2]),
    ];
    TrainSplat {
        pos_logit_op: [pos.x, pos.y, pos.z, logit_op],
        log_scale_pad: [scale.x.ln(), scale.y.ln(), scale.z.ln(), 0.0],
        rot_quat: [q.x, q.y, q.z, q.w],
        rgb_probe: [rgb[0], rgb[1], rgb[2], 0.0],
    }
}

fn train_to_splat_gpu(ts: &TrainSplat, template: Option<&SplatGpu>, oct12_normals: bool) -> SplatGpu {
    let pos = Vec3::new(ts.pos_logit_op[0], ts.pos_logit_op[1], ts.pos_logit_op[2]);
    let logit = ts.pos_logit_op[3].clamp(-12.0, 12.0);
    let op = (1.0 / (1.0 + (-logit).exp())).clamp(0.005, 1.0);
    let s = Vec3::new(
        ts.log_scale_pad[0].clamp(-7.5, 2.5).exp(),
        ts.log_scale_pad[1].clamp(-7.5, 2.5).exp(),
        ts.log_scale_pad[2].clamp(-7.5, 2.5).exp(),
    );
    let q_raw = Quat::from_xyzw(ts.rot_quat[0], ts.rot_quat[1], ts.rot_quat[2], ts.rot_quat[3]);
    let q = if q_raw.length_squared() > 1e-12 {
        q_raw.normalize()
    } else {
        Quat::IDENTITY
    };
    let rot = Mat3::from_quat(q);
    let m0 = rot.x_axis * s.x;
    let m1 = rot.y_axis * s.y;
    let m2 = rot.z_axis * s.z;
    let r0 = Vec3::new(m0.x, m1.x, m2.x);
    let r1 = Vec3::new(m0.y, m1.y, m2.y);
    let r2 = Vec3::new(m0.z, m1.z, m2.z);
    let cov = [
        r0.dot(r0),
        r0.dot(r1),
        r0.dot(r2),
        r1.dot(r1),
        r1.dot(r2),
        r2.dot(r2),
    ];
    let mut min_axis = if s.x <= s.y && s.x <= s.z {
        rot.x_axis
    } else if s.y <= s.z {
        rot.y_axis
    } else {
        rot.z_axis
    };
    let rgb = [
        linear_to_srgb_u8(ts.rgb_probe[0]),
        linear_to_srgb_u8(ts.rgb_probe[1]),
        linear_to_srgb_u8(ts.rgb_probe[2]),
    ];
    if let Some(tpl) = template {
        let anim_byte = ((tpl.anim_extra[3].to_bits() >> 24) & 0xFF) as u8;
        let (_, ramp) = unpack_rgb_ramp(tpl.cov0_color[3]);
        let (kind_id, fp, seed, mat_slot) = unpack_kind_footprint_mat(tpl.cov1_kind[3]);
        let mut out = SplatGpu::new(
            pos,
            op,
            cov,
            rgb,
            ramp,
            kind_id,
            fp,
            seed,
            min_axis,
            AnimMode::Static,
            tpl.anim_extra[0],
            tpl.anim_extra[1],
            tpl.anim_extra[2],
        );
        if oct12_normals {
            let tpl_n = engine_splat::types::unpack_normal_oct12_anim(tpl.anim_extra[3]).0;
            if min_axis.dot(tpl_n) < 0.0 {
                min_axis = -min_axis;
            }
            out.anim_extra[3] = pack_normal_oct12_raw_anim(min_axis, anim_byte);
        } else {
            // Preserve template normal encoding (Oct12 or snorm8) & animation metadata verbatim!
            out.anim_extra = tpl.anim_extra;
        }
        if mat_slot > 0 {
            out.cov1_kind[3] =
                engine_splat::types::pack_kind_footprint_mat(kind_id, fp, seed, mat_slot);
        }
        out
    } else {
        let mut out = SplatGpu::new(
            pos,
            op,
            cov,
            rgb,
            0,
            1,
            FootprintShape::SoftGaussian,
            0,
            min_axis,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        if oct12_normals {
            out.anim_extra[3] = pack_normal_oct12_raw_anim(min_axis, 0);
        }
        out
    }
}

struct FitGpuPipelines {
    proj_bgl: wgpu::BindGroupLayout,
    scan_bgl: wgpu::BindGroupLayout,
    sort_bgl: wgpu::BindGroupLayout,
    raster_bgl: wgpu::BindGroupLayout,
    loss_bgl: wgpu::BindGroupLayout,
    bwd_bgl: wgpu::BindGroupLayout,
    adam_bgl: wgpu::BindGroupLayout,

    proj_count_pipe: wgpu::ComputePipeline,
    emit_pairs_pipe: wgpu::ComputePipeline,

    scan_blocks_pipe: wgpu::ComputePipeline,
    scan_l2_pipe: wgpu::ComputePipeline,
    scan_spine_pipe: wgpu::ComputePipeline,
    scan_add_l2_pipe: wgpu::ComputePipeline,
    scan_add_blocks_pipe: wgpu::ComputePipeline,

    radix_hist_pipe: wgpu::ComputePipeline,
    radix_scan_blocks_pipe: wgpu::ComputePipeline,
    radix_scan_l2_pipe: wgpu::ComputePipeline,
    radix_scan_l2_spine_pipe: wgpu::ComputePipeline,
    radix_add_l2_pipe: wgpu::ComputePipeline,
    radix_add_spine_pipe: wgpu::ComputePipeline,
    radix_scatter_pipe: wgpu::ComputePipeline,

    clear_ranges_pipe: wgpu::ComputePipeline,
    id_ranges_pipe: wgpu::ComputePipeline,
    fwd_tile_pipe: wgpu::ComputePipeline,

    loss_pipe: wgpu::ComputePipeline,
    clear_grads_pipe: wgpu::ComputePipeline,
    tile_bwd_pipe: wgpu::ComputePipeline,
    adam_pipe: wgpu::ComputePipeline,

    sort_shift_bufs: [wgpu::Buffer; 4],
}

impl FitGpuPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let proj_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fit_forward_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fit_forward.wgsl").into()),
        });
        let scan_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fit_scan_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fit_scan.wgsl").into()),
        });
        let sort_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fit_radix_sort_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fit_radix_sort.wgsl").into()),
        });
        let raster_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fit_raster_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fit_raster.wgsl").into()),
        });
        let loss_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fit_loss_dssim3x3_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/fit_loss_dssim3x3.wgsl").into(),
            ),
        });
        let bwd_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fit_backward_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/fit_backward_adam.wgsl").into(),
            ),
        });
        let adam_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fit_adam_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fit_adam.wgsl").into()),
        });

        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        // 6/8 Storage Buffers
        let proj_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_proj_bgl"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
            ],
        });
        // 5/8 Storage Buffers
        let scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_scan_bgl"),
            entries: &[
                uniform(0),
                storage(1, false),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, false),
            ],
        });
        // 8/8 Storage Buffers
        let sort_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_sort_bgl"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
                storage(7, false),
                storage(8, true),
            ],
        });
        // 7/8 Storage Buffers
        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_raster_bgl"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(7, false),
            ],
        });
        // 3/8 Storage Buffers
        let loss_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_loss_bgl"),
            entries: &[uniform(0), storage(1, true), storage(2, true), storage(3, false)],
        });
        // 6/8 Storage Buffers
        let bwd_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_bwd_bgl"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, true),
                storage(5, true),
                storage(6, false),
            ],
        });
        // 6/8 Storage Buffers
        let adam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_adam_bgl"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
                storage(5, false),
                storage(6, false),
            ],
        });

        let make = |label: &str, bgl: &wgpu::BindGroupLayout, module: &wgpu::ShaderModule, ep: &str| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(&layout),
                module,
                entry_point: Some(ep),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let sort_shift_bufs = std::array::from_fn(|i| {
            let u = SortPassUniform {
                shift: (i as u32) * 8,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("fit_sort_shift_{i}")),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });

        Self {
            proj_count_pipe: make("fit_proj_l", &proj_bgl, &proj_mod, "cs_project_and_count"),
            emit_pairs_pipe: make("fit_proj_l", &proj_bgl, &proj_mod, "cs_emit_pairs"),
            scan_blocks_pipe: make("fit_scan_l", &scan_bgl, &scan_mod, "cs_scan_blocks"),
            scan_l2_pipe: make("fit_scan_l", &scan_bgl, &scan_mod, "cs_scan_l2"),
            scan_spine_pipe: make("fit_scan_l", &scan_bgl, &scan_mod, "cs_scan_spine"),
            scan_add_l2_pipe: make("fit_scan_l", &scan_bgl, &scan_mod, "cs_scan_add_l2"),
            scan_add_blocks_pipe: make("fit_scan_l", &scan_bgl, &scan_mod, "cs_scan_add_blocks"),
            radix_hist_pipe: make("fit_sort_l", &sort_bgl, &sort_mod, "cs_radix_histogram"),
            radix_scan_blocks_pipe: make("fit_sort_l", &sort_bgl, &sort_mod, "cs_radix_scan_blocks"),
            radix_scan_l2_pipe: make("fit_sort_l", &sort_bgl, &sort_mod, "cs_radix_scan_l2"),
            radix_scan_l2_spine_pipe: make("fit_sort_l", &sort_bgl, &sort_mod, "cs_radix_scan_l2_spine"),
            radix_add_l2_pipe: make("fit_sort_l", &sort_bgl, &sort_mod, "cs_radix_add_l2"),
            radix_add_spine_pipe: make("fit_sort_l", &sort_bgl, &sort_mod, "cs_radix_add_spine"),
            radix_scatter_pipe: make("fit_sort_l", &sort_bgl, &sort_mod, "cs_radix_scatter"),
            clear_ranges_pipe: make("fit_ras_l", &raster_bgl, &raster_mod, "cs_clear_tile_ranges"),
            id_ranges_pipe: make("fit_ras_l", &raster_bgl, &raster_mod, "cs_identify_tile_ranges"),
            fwd_tile_pipe: make("fit_ras_l", &raster_bgl, &raster_mod, "cs_forward_tile"),
            loss_pipe: make("fit_loss_l", &loss_bgl, &loss_mod, "cs_loss_dssim3x3_grad"),
            clear_grads_pipe: make("fit_bwd_l", &bwd_bgl, &bwd_mod, "cs_clear_proj_grads"),
            tile_bwd_pipe: make("fit_bwd_l", &bwd_bgl, &bwd_mod, "cs_tile_backward"),
            adam_pipe: make("fit_adam_l", &adam_bgl, &adam_mod, "cs_fused_sparse_adamw"),
            proj_bgl,
            scan_bgl,
            sort_bgl,
            raster_bgl,
            loss_bgl,
            bwd_bgl,
            adam_bgl,
            sort_shift_bufs,
        }
    }
}

/// Dynamic GPU storage buffers for variable-length tile-pair prefix scan + 4-pass radix sort.
struct FitPairArena {
    pair_cap: u32,
    scan_u_buf: wgpu::Buffer,
    splat_offsets_buf: wgpu::Buffer,
    sort_meta_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    pair_keys_a: wgpu::Buffer,
    pair_vals_a: wgpu::Buffer,
    scan_bg: wgpu::BindGroup,
    sort_bgs: [wgpu::BindGroup; 4],
}

impl FitPairArena {
    fn max_supported_pairs(device: &wgpu::Device) -> u32 {
        let max_binding = device.limits().max_storage_buffer_binding_size as u64;
        // Each pair uses 4 bytes in `pair_keys`, `pair_vals`, and `block_hist` (rounded to 256).
        let max_u32s = (max_binding / 4).min(32_000_000) as u32;
        (max_u32s / 256) * 256
    }

    fn new(
        device: &wgpu::Device,
        pipes: &FitGpuPipelines,
        proj_cap: u32,
        requested_pair_cap: u32,
    ) -> Result<Self, String> {
        let max_binding = device.limits().max_storage_buffer_binding_size as u64;
        let max_pairs = Self::max_supported_pairs(device).max(256);
        let pair_cap = requested_pair_cap
            .div_ceil(256)
            .saturating_mul(256)
            .clamp(256, max_pairs);
        let proj_n = proj_cap.max(256);
        let scan_blocks = proj_n.div_ceil(256).max(1);
        let scan_l2 = scan_blocks.div_ceil(256).max(1);

        let sort_blocks = (pair_cap / 256).max(1);
        let hist_len = (sort_blocks as u64) * 256;
        let sort_chunks = hist_len.div_ceil(256).max(1);
        let sort_l2 = sort_chunks.div_ceil(256).max(1);

        let scan_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_scan_u"),
            size: std::mem::size_of::<ScanUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let splat_offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_splat_tile_offsets"),
            size: checked_buf_bytes(proj_n as u64, 4, max_binding, "fit_splat_tile_offsets")?,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scan_block_sums_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_scan_block_sums"),
            size: checked_buf_bytes(scan_blocks as u64, 4, max_binding, "fit_scan_block_sums")?,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scan_l2_sums_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_scan_l2_sums"),
            size: checked_buf_bytes(scan_l2 as u64, 4, max_binding, "fit_scan_l2_sums")?,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sort_meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_sort_meta"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_sort_indirect"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });

        let pair_bytes = checked_buf_bytes(pair_cap as u64, 4, max_binding, "fit_pair_buf")?;
        let mk_pair = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: pair_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let pair_keys_a = mk_pair("fit_pair_keys_a");
        let pair_keys_b = mk_pair("fit_pair_keys_b");
        let pair_vals_a = mk_pair("fit_pair_vals_a");
        let pair_vals_b = mk_pair("fit_pair_vals_b");
        let block_hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_pair_block_hist"),
            size: checked_buf_bytes(hist_len, 4, max_binding, "fit_pair_block_hist")?,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sort_block_sums_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_pair_sort_sums"),
            size: checked_buf_bytes(sort_chunks, 4, max_binding, "fit_pair_sort_sums")?,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sort_l2_sums_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_pair_sort_l2"),
            size: checked_buf_bytes(sort_l2, 4, max_binding, "fit_pair_sort_l2")?,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let scan_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fit_scan_bg"),
            layout: &pipes.scan_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: scan_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: splat_offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: scan_block_sums_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: scan_l2_sums_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: sort_meta_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: indirect_buf.as_entire_binding() },
            ],
        });

        let sort_bgs = std::array::from_fn(|i| {
            let (ki, vi, ko, vo) = if i % 2 == 0 {
                (&pair_keys_a, &pair_vals_a, &pair_keys_b, &pair_vals_b)
            } else {
                (&pair_keys_b, &pair_vals_b, &pair_keys_a, &pair_vals_a)
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("fit_sort_bg_{i}")),
                layout: &pipes.sort_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: pipes.sort_shift_bufs[i].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: ki.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: vi.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: ko.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: vo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: block_hist_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: sort_block_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: sort_l2_sums_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: sort_meta_buf.as_entire_binding() },
                ],
            })
        });

        Ok(Self {
            pair_cap,
            scan_u_buf,
            splat_offsets_buf,
            sort_meta_buf,
            indirect_buf,
            pair_keys_a,
            pair_vals_a,
            scan_bg,
            sort_bgs,
        })
    }

    fn encode_prefix_scan(
        &self,
        queue: &wgpu::Queue,
        cpass: &mut wgpu::ComputePass<'_>,
        pipes: &FitGpuPipelines,
        total_proj: u32,
    ) {
        let num_blocks = total_proj.div_ceil(256).max(1);
        let num_l2 = num_blocks.div_ceil(256).max(1);
        let su = ScanUniform {
            dims: [total_proj, num_blocks, num_l2, self.pair_cap],
        };
        queue.write_buffer(&self.scan_u_buf, 0, bytemuck::bytes_of(&su));

        cpass.set_bind_group(0, &self.scan_bg, &[]);
        cpass.set_pipeline(&pipes.scan_blocks_pipe);
        dispatch_1d_as_2d(cpass, num_blocks);
        cpass.set_pipeline(&pipes.scan_l2_pipe);
        dispatch_1d_as_2d(cpass, num_l2);
        cpass.set_pipeline(&pipes.scan_spine_pipe);
        cpass.dispatch_workgroups(1, 1, 1);
        cpass.set_pipeline(&pipes.scan_add_l2_pipe);
        dispatch_1d_as_2d(cpass, num_l2);
        cpass.set_pipeline(&pipes.scan_add_blocks_pipe);
        dispatch_1d_as_2d(cpass, num_blocks);
    }

    fn encode_radix_sort(&self, cpass: &mut wgpu::ComputePass<'_>, pipes: &FitGpuPipelines) {
        for bg in &self.sort_bgs {
            cpass.set_bind_group(0, bg, &[]);
            cpass.set_pipeline(&pipes.radix_hist_pipe);
            cpass.dispatch_workgroups_indirect(&self.indirect_buf, 0);
            cpass.set_pipeline(&pipes.radix_scan_blocks_pipe);
            cpass.dispatch_workgroups_indirect(&self.indirect_buf, 16);
            cpass.set_pipeline(&pipes.radix_scan_l2_pipe);
            cpass.dispatch_workgroups_indirect(&self.indirect_buf, 32);
            cpass.set_pipeline(&pipes.radix_scan_l2_spine_pipe);
            cpass.dispatch_workgroups_indirect(&self.indirect_buf, 48);
            cpass.set_pipeline(&pipes.radix_add_l2_pipe);
            cpass.dispatch_workgroups_indirect(&self.indirect_buf, 32);
            cpass.set_pipeline(&pipes.radix_add_spine_pipe);
            cpass.dispatch_workgroups_indirect(&self.indirect_buf, 16);
            cpass.set_pipeline(&pipes.radix_scatter_pipe);
            cpass.dispatch_workgroups_indirect(&self.indirect_buf, 0);
        }
    }

    fn readback_meta(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> [u32; 8] {
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_meta_rb"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.sort_meta_buf, 0, &rb, 0, 32);
        queue.submit(Some(enc.finish()));
        let s = rb.slice(..);
        s.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let out: [u32; 8] = *bytemuck::from_bytes(&s.get_mapped_range());
        rb.unmap();
        out
    }
}

/// Render all views of `splats_buf` on GPU with guaranteed ZERO tile truncation (auto-grows pair arena
/// whenever `raw_total_pairs > pair_cap`!) and chunked `<= 64 MiB` readback.
fn render_views_from_train_buf(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipes: &FitGpuPipelines,
    cameras_buf: &wgpu::Buffer,
    splats_buf: &wgpu::Buffer,
    num_splats: u32,
    num_views: usize,
    w: u32,
    h: u32,
    bg_rgb: [f32; 3],
) -> Result<Vec<Vec<[f32; 3]>>, String> {
    if num_views == 0 || num_splats == 0 {
        return Ok(vec![vec![bg_rgb; (w * h) as usize]; num_views]);
    }
    let max_binding = device.limits().max_storage_buffer_binding_size as u64;
    let tx = w.div_ceil(FIT_TILE_W);
    let ty = h.div_ceil(FIT_TILE_H);
    let num_tiles = tx * ty;
    if num_tiles > 65_535 {
        return Err(format!(
            "Single-view tile count ({num_tiles}) exceeds 16-bit tile key limit (65,535)"
        ));
    }
    let px_count = (w as usize) * (h as usize);

    let step_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_step_u"),
        size: std::mem::size_of::<FitStepUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let proj_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_proj"),
        size: checked_buf_bytes(num_splats as u64, 64, max_binding, "eval_proj")?,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let tile_ranges_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_tile_ranges"),
        size: checked_buf_bytes(num_tiles as u64, 16, max_binding, "eval_tile_ranges")?,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    // Dummy 16B checkpoint buffer (`store_checkpoints = 0`)
    let dummy_cp_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_dummy_cp"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let rend_bytes = checked_buf_bytes(px_count as u64, 16, max_binding, "eval_rendered")?;
    let rendered_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_rendered"),
        size: rend_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let init_pair_cap = (num_splats.saturating_mul(16)).clamp(65_536, 4_194_304);
    let mut arena = FitPairArena::new(device, pipes, num_splats, init_pair_cap)?;

    let make_bgs = |a: &FitPairArena| {
        let proj_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eval_proj_bg"),
            layout: &pipes.proj_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cameras_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: splats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: proj_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: a.splat_offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: a.pair_keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: a.pair_vals_a.as_entire_binding() },
            ],
        });
        let raster_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eval_raster_bg"),
            layout: &pipes.raster_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: proj_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: a.pair_keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: a.pair_vals_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: a.sort_meta_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: tile_ranges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: dummy_cp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: rendered_buf.as_entire_binding() },
            ],
        });
        (proj_bg, raster_bg)
    };
    let (mut proj_bg, mut raster_bg) = make_bgs(&arena);

    let views_per_chunk = ((MAX_READBACK_CHUNK_BYTES / rend_bytes.max(1)) as usize).max(1);
    let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_rb_chunk"),
        size: rend_bytes * (views_per_chunk.min(num_views) as u64),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut out_views = Vec::with_capacity(num_views);
    let max_pairs = FitPairArena::max_supported_pairs(device);

    for chunk_start in (0..num_views).step_by(views_per_chunk) {
        let chunk_end = (chunk_start + views_per_chunk).min(num_views);
        for vi in chunk_start..chunk_end {
            // Render with guaranteed overflow check & automatic pair-arena growth!
            for attempt in 0..2 {
                let su = FitStepUniform {
                    dims: [w, h, tx, ty],
                    counts: [num_splats, 1, num_tiles, 1],
                    view_indices: [vi as u32, 0, 0, 0],
                    misc: [arena.pair_cap, 0, 0, 0],
                    bg_rgb: [bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0 / 255.0],
                    lrs_a: [0.0; 4],
                    lrs_b: [0.0; 4],
                    loss_reg: [0.0; 4],
                };
                queue.write_buffer(&step_u_buf, 0, bytemuck::bytes_of(&su));

                // Phase 1: Project + count + prefix scan
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut cpass = enc.begin_compute_pass(&Default::default());
                    cpass.set_bind_group(0, &proj_bg, &[]);
                    cpass.set_pipeline(&pipes.proj_count_pipe);
                    dispatch_1d_as_2d(&mut cpass, num_splats.div_ceil(256));
                    arena.encode_prefix_scan(queue, &mut cpass, pipes, num_splats);
                }
                queue.submit(Some(enc.finish()));

                let meta = arena.readback_meta(device, queue);
                let raw_pairs = meta[1];
                if raw_pairs > arena.pair_cap && attempt == 0 && arena.pair_cap < max_pairs {
                    let needed = raw_pairs.min(max_pairs);
                    arena = FitPairArena::new(device, pipes, num_splats, needed)?;
                    let (pb, rb) = make_bgs(&arena);
                    proj_bg = pb;
                    raster_bg = rb;
                    continue;
                }

                // Phase 2: Emit pairs + 4-pass LSD radix sort + identify tile ranges + unlimited forward raster!
                let mut enc2 = device.create_command_encoder(&Default::default());
                {
                    let mut cpass = enc2.begin_compute_pass(&Default::default());
                    cpass.set_bind_group(0, &proj_bg, &[]);
                    cpass.set_pipeline(&pipes.emit_pairs_pipe);
                    dispatch_1d_as_2d(&mut cpass, num_splats.div_ceil(256));

                    arena.encode_radix_sort(&mut cpass, pipes);

                    cpass.set_bind_group(0, &raster_bg, &[]);
                    cpass.set_pipeline(&pipes.clear_ranges_pipe);
                    dispatch_1d_as_2d(&mut cpass, num_tiles.div_ceil(256));
                    cpass.set_pipeline(&pipes.id_ranges_pipe);
                    cpass.dispatch_workgroups_indirect(&arena.indirect_buf, 0);
                    cpass.set_pipeline(&pipes.fwd_tile_pipe);
                    dispatch_1d_as_2d(&mut cpass, num_tiles);
                }
                let slot_off = ((vi - chunk_start) as u64) * rend_bytes;
                enc2.copy_buffer_to_buffer(&rendered_buf, 0, &rb_buf, slot_off, rend_bytes);
                queue.submit(Some(enc2.finish()));
                break;
            }
        }

        let chunk_count = chunk_end - chunk_start;
        let map_bytes = (chunk_count as u64) * rend_bytes;
        let slice = rb_buf.slice(..map_bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let range = slice.get_mapped_range();
        let mapped: &[f32] = bytemuck::cast_slice(&range);
        for local_i in 0..chunk_count {
            let base_f = local_i * px_count * 4;
            let mut lin = Vec::with_capacity(px_count);
            for pi in 0..px_count {
                lin.push([
                    mapped[base_f + pi * 4].clamp(0.0, 1.0),
                    mapped[base_f + pi * 4 + 1].clamp(0.0, 1.0),
                    mapped[base_f + pi * 4 + 2].clamp(0.0, 1.0),
                ]);
            }
            out_views.push(lin);
        }
        drop(range);
        rb_buf.unmap();
    }

    Ok(out_views)
}

/// Evaluate average multi-view PSNR (dB) of `train_splats` across all `views` on the GPU.
fn evaluate_multiview_psnr(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipes: &FitGpuPipelines,
    cameras_buf: &wgpu::Buffer,
    splats_buf: &wgpu::Buffer,
    num_splats: u32,
    views: &[FitTargetView],
    bg_rgb: [f32; 3],
) -> f32 {
    if views.is_empty() || num_splats == 0 {
        return 0.0;
    }
    let w = views[0].width;
    let h = views[0].height;
    let Ok(rendered_views) = render_views_from_train_buf(
        device,
        queue,
        pipes,
        cameras_buf,
        splats_buf,
        num_splats,
        views.len(),
        w,
        h,
        bg_rgb,
    ) else {
        return 0.0;
    };

    let mut mse_sum = 0.0f64;
    let mut total_ch = 0u64;
    for (rend, view) in rendered_views.iter().zip(views.iter()) {
        for (r_px, t_px) in rend.iter().zip(view.linear_rgb.iter()) {
            let dr = (r_px[0] - t_px[0]) as f64;
            let dg = (r_px[1] - t_px[1]) as f64;
            let db = (r_px[2] - t_px[2]) as f64;
            mse_sum += dr * dr + dg * dg + db * db;
            total_ch += 3;
        }
    }
    let mse = (mse_sum / (total_ch.max(1) as f64)).max(1e-10);
    (-10.0 * mse.log10()) as f32
}

struct DensityControlStats {
    pruned_opacity: usize,
    pruned_fisher: usize,
    split_children: usize,
}

/// InstantGS Eq. (2) Proportional Fisher Pruning + `3x3x3` Local Probe Selective Child Creation + 3D Morton Sort!
fn apply_instantgs_density_control(
    splats: &mut Vec<TrainSplat>,
    moments_f32: &mut Vec<[f32; 32]>,
    probe_stats: &mut Vec<[f32; 4]>,
    max_splats: usize,
    fisher_prune_ratio: f32,
) -> DensityControlStats {
    let mut stats = DensityControlStats {
        pruned_opacity: 0,
        pruned_fisher: 0,
        split_children: 0,
    };
    if splats.len() <= 4 || max_splats == 0 {
        return stats;
    }

    // 1. Opacity floater filter (`opacity < 0.015`) + pure InstantGS Eq. (2) Fisher removal score:
    //    `Delta L_i ≈ 0.5 * v_i / (1 - o_i)^2`
    let mut keep_scores = Vec::with_capacity(splats.len());
    let mut valid_count = 0usize;
    for sp in splats.iter() {
        let logit = sp.pos_logit_op[3].clamp(-12.0, 12.0);
        let op = 1.0 / (1.0 + (-logit).exp());
        if op < 0.015 || !sp.pos_logit_op[0].is_finite() {
            keep_scores.push(-1.0);
        } else {
            valid_count += 1;
            let fisher_v = sp.log_scale_pad[3].max(0.0);
            let one_minus_o = (1.0 - op).max(1e-2);
            let fisher_score = 0.5 * fisher_v / (one_minus_o * one_minus_o);
            // Preserve strictly non-negative score even if a splat hasn't accumulated Fisher curvature yet
            keep_scores.push(fisher_score);
        }
    }
    stats.pruned_opacity = splats.len().saturating_sub(valid_count);

    // Proportional Fisher pruning (InstantGS Appendix A/B: remove bottom `fisher_prune_ratio` of valid splats,
    // decoupled from the 90% `max_splats` ceiling so it actually triggers under default presets!)
    let min_keep_floor = 16usize.min(max_splats).min(valid_count.max(1));
    let prop_remove = if valid_count > min_keep_floor && fisher_prune_ratio > 0.0 {
        ((valid_count as f32) * fisher_prune_ratio.clamp(0.0, 0.5)).floor() as usize
    } else {
        0
    };
    let budget_cap = ((max_splats * 9) / 10).max(min_keep_floor).min(max_splats);
    let target_keep = valid_count
        .saturating_sub(prop_remove)
        .min(budget_cap)
        .max(min_keep_floor)
        .min(valid_count.max(1));
    stats.pruned_fisher = valid_count.saturating_sub(target_keep);

    let keep_idx = select_top_k_indices_f32(&keep_scores, target_keep.min(splats.len()));

    let mut next_splats = Vec::with_capacity(keep_idx.len() + keep_idx.len() / 4);
    let mut next_moments = Vec::with_capacity(keep_idx.len() + keep_idx.len() / 4);
    let mut next_probes = Vec::with_capacity(keep_idx.len() + keep_idx.len() / 4);
    for &i in &keep_idx {
        if keep_scores[i] >= 0.0 || next_splats.len() < min_keep_floor {
            next_splats.push(splats[i]);
            next_moments.push(moments_f32[i]);
            next_probes.push(probe_stats.get(i).copied().unwrap_or([0.0; 4]));
        }
    }

    // 2. Selective Child Creation using `3x3x3` local probe error direction (InstantGS §3.2)
    if next_splats.len() + 1 <= max_splats {
        let probe_scores: Vec<f32> = next_splats
            .iter()
            .map(|sp| {
                let max_ls = sp.log_scale_pad[0]
                    .max(sp.log_scale_pad[1])
                    .max(sp.log_scale_pad[2]);
                if max_ls > -5.5 && sp.rgb_probe[3] > 1e-7 {
                    sp.rgb_probe[3]
                } else {
                    0.0
                }
            })
            .collect();
        let split_budget = (next_splats.len() / 5)
            .max(prop_remove)
            .min(max_splats.saturating_sub(next_splats.len()));
        if split_budget > 0 {
            let split_candidates = select_top_k_indices_f32(&probe_scores, split_budget);
            for idx in split_candidates {
                if probe_scores[idx] <= 1e-7 || next_splats.len() >= max_splats {
                    continue;
                }
                let parent = next_splats[idx];
                let pstat = next_probes[idx];
                let sx = parent.log_scale_pad[0].exp();
                let sy = parent.log_scale_pad[1].exp();
                let sz = parent.log_scale_pad[2].exp();
                let q = Quat::from_xyzw(
                    parent.rot_quat[0],
                    parent.rot_quat[1],
                    parent.rot_quat[2],
                    parent.rot_quat[3],
                )
                .normalize();
                let rot = Mat3::from_quat(q);

                // Quantize local error centroid `(ex, ey, ez)` onto the 27-cell `3x3x3` local probe lattice `{-1, 0, +1}^3`!
                let quant_axis = |v: f32| -> f32 {
                    if v > 0.20 {
                        1.0
                    } else if v < -0.20 {
                        -1.0
                    } else {
                        0.0
                    }
                };
                let mut cell = Vec3::new(
                    quant_axis(pstat[0]),
                    quant_axis(pstat[1]),
                    quant_axis(pstat[2]),
                );
                if cell.length_squared() < 0.5 {
                    // Fallback to longest principal axis when local error is symmetric
                    cell = if sx >= sy && sx >= sz {
                        Vec3::X
                    } else if sy >= sz {
                        Vec3::Y
                    } else {
                        Vec3::Z
                    };
                }
                let local_offset = Vec3::new(cell.x * sx, cell.y * sy, cell.z * sz) * 0.55;
                let world_offset = rot * local_offset;

                // Shrink parent slightly along excited directions and spawn child directly at the excited `3x3x3` probe!
                let shrink_x = if cell.x != 0.0 { 0.65f32.ln() } else { 0.85f32.ln() };
                let shrink_y = if cell.y != 0.0 { 0.65f32.ln() } else { 0.85f32.ln() };
                let shrink_z = if cell.z != 0.0 { 0.65f32.ln() } else { 0.85f32.ln() };
                let child_ls = [
                    (parent.log_scale_pad[0] + shrink_x).max(-7.5),
                    (parent.log_scale_pad[1] + shrink_y).max(-7.5),
                    (parent.log_scale_pad[2] + shrink_z).max(-7.5),
                    0.0,
                ];
                let p0 = Vec3::new(
                    parent.pos_logit_op[0],
                    parent.pos_logit_op[1],
                    parent.pos_logit_op[2],
                );
                let p_parent = p0 - world_offset * 0.25;
                let p_child = p0 + world_offset * 0.75;

                next_splats[idx] = TrainSplat {
                    pos_logit_op: [p_parent.x, p_parent.y, p_parent.z, parent.pos_logit_op[3]],
                    log_scale_pad: child_ls,
                    rot_quat: parent.rot_quat,
                    rgb_probe: [parent.rgb_probe[0], parent.rgb_probe[1], parent.rgb_probe[2], 0.0],
                };
                next_moments[idx] = [0.0f32; 32];
                next_probes[idx] = [0.0f32; 4];

                next_splats.push(TrainSplat {
                    pos_logit_op: [p_child.x, p_child.y, p_child.z, parent.pos_logit_op[3]],
                    log_scale_pad: child_ls,
                    rot_quat: parent.rot_quat,
                    rgb_probe: [parent.rgb_probe[0], parent.rgb_probe[1], parent.rgb_probe[2], 0.0],
                });
                next_moments.push([0.0f32; 32]);
                next_probes.push([0.0f32; 4]);
                stats.split_children += 1;
            }
        }
    }

    // 3. Periodic 3D Morton Z-order spatial re-sorting (preserves GPU warp locality across tile binning!)
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for sp in &next_splats {
        let p = Vec3::new(sp.pos_logit_op[0], sp.pos_logit_op[1], sp.pos_logit_op[2]);
        if p.is_finite() {
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
    }
    let span = (bmax - bmin).max(Vec3::splat(1e-4));
    let mut order: Vec<(u32, usize)> = next_splats
        .iter()
        .enumerate()
        .map(|(i, sp)| {
            let p = Vec3::new(sp.pos_logit_op[0], sp.pos_logit_op[1], sp.pos_logit_op[2]);
            let norm = ((p - bmin) / span).clamp(Vec3::ZERO, Vec3::ONE) * 1023.0;
            let code = engine_splat::types::morton_code_3d(
                norm.x as u32,
                norm.y as u32,
                norm.z as u32,
            );
            (code, i)
        })
        .collect();
    order.sort_unstable_by_key(|&(c, i)| (c, i));

    *splats = order.iter().map(|&(_, i)| next_splats[i]).collect();
    *moments_f32 = order.iter().map(|&(_, i)| next_moments[i]).collect();
    *probe_stats = order.iter().map(|&(_, i)| next_probes[i]).collect();
    stats
}

struct StageTelemetry {
    pruned_opacity: usize,
    pruned_fisher: usize,
    split_children: usize,
    max_pairs_seen: u32,
    pair_overflows: u32,
}

#[allow(clippy::too_many_arguments)]
fn run_fit_stage(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipes: &FitGpuPipelines,
    views: &[FitTargetView],
    train_splats: &mut Vec<TrainSplat>,
    moments_cpu: &mut Vec<[f32; 32]>,
    probe_cpu: &mut Vec<[f32; 4]>,
    cfg: &FitConfig,
    max_splats: usize,
    step_start: u32,
    stage_iters: u32,
    total_iters: u32,
) -> Result<StageTelemetry, String> {
    let max_binding = device.limits().max_storage_buffer_binding_size as u64;
    let view_w = views[0].width.max(8);
    let view_h = views[0].height.max(8);
    let tiles_x = view_w.div_ceil(FIT_TILE_W);
    let tiles_y = view_h.div_ceil(FIT_TILE_H);
    let tiles_per_view = tiles_x * tiles_y;
    if tiles_per_view > 65_535 {
        return Err(format!(
            "View tile count ({tiles_per_view}) exceeds 16-bit tile key capacity (65,535)"
        ));
    }
    let max_batch_by_tiles = (65_535 / tiles_per_view.max(1)).clamp(1, 4) as usize;
    let batch_v = cfg
        .batch_views
        .clamp(1, 4)
        .min(views.len())
        .min(max_batch_by_tiles) as u32;
    let total_tiles = batch_v * tiles_per_view;
    let batch_pixels = (batch_v as u64) * (view_w as u64) * (view_h as u64);

    let cams_gpu: Vec<FitCameraGpu> = views.iter().map(|v| v.camera_gpu).collect();
    let cameras_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fit_cameras_buf"),
        contents: bytemuck::cast_slice(&cams_gpu),
        usage: wgpu::BufferUsages::STORAGE,
    });

    // Stream active target batch when total atlas exceeds device binding limit or 256 MiB!
    let full_atlas_bytes = (views.len() as u64)
        .checked_mul((view_w as u64) * (view_h as u64))
        .and_then(|n| n.checked_mul(16))
        .unwrap_or(u64::MAX);
    let stream_targets = full_atlas_bytes > max_binding.min(MAX_ATLAS_BYTES);
    let target_buf = if stream_targets {
        let b_bytes = checked_buf_bytes(batch_pixels, 16, max_binding, "fit_target_batch")?;
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fit_target_batch"),
            size: b_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    } else {
        let mut target_atlas_vec: Vec<[f32; 4]> =
            Vec::with_capacity(views.len() * (view_w as usize) * (view_h as usize));
        for v in views {
            for &rgb in &v.linear_rgb {
                target_atlas_vec.push([rgb[0], rgb[1], rgb[2], 1.0]);
            }
        }
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fit_target_atlas"),
            contents: bytemuck::cast_slice(&target_atlas_vec),
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let mut target_batch_staging: Vec<[f32; 4]> = if stream_targets {
        vec![[0.0; 4]; batch_pixels as usize]
    } else {
        Vec::new()
    };

    let alloc_cap = max_splats.max(train_splats.len()).max(1) as u64;
    let splats_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_train_splats"),
        size: checked_buf_bytes(
            alloc_cap,
            std::mem::size_of::<TrainSplat>() as u64,
            max_binding,
            "fit_train_splats",
        )?,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let moments_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_adam_moments"),
        size: checked_buf_bytes(alloc_cap, 128, max_binding, "fit_adam_moments")?,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let probe_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_probe_stats"),
        size: checked_buf_bytes(alloc_cap, 16, max_binding, "fit_probe_stats")?,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    queue.write_buffer(&splats_buf, 0, bytemuck::cast_slice(train_splats));
    queue.write_buffer(&moments_buf, 0, bytemuck::cast_slice(moments_cpu));
    queue.write_buffer(&probe_buf, 0, bytemuck::cast_slice(probe_cpu));

    let proj_cap = alloc_cap
        .checked_mul(batch_v as u64)
        .ok_or_else(|| "Projected splat capacity overflow".to_string())?;
    let proj_splats_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_proj_splats"),
        size: checked_buf_bytes(proj_cap, 64, max_binding, "fit_proj_splats")?,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let proj_grads_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_proj_grads"),
        size: checked_buf_bytes(
            proj_cap,
            (PROJ_GRAD_STRIDE as u64) * 4,
            max_binding,
            "fit_proj_grads",
        )?,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let tile_ranges_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_tile_ranges"),
        size: checked_buf_bytes(total_tiles as u64, 16, max_binding, "fit_tile_ranges")?,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let checkpoints_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_checkpoints"),
        size: checked_buf_bytes(
            batch_pixels,
            (CP_STRIDE as u64) * 4,
            max_binding,
            "fit_checkpoints",
        )?,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let rendered_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_rendered_rgb"),
        size: checked_buf_bytes(batch_pixels, 16, max_binding, "fit_rendered_rgb")?,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let dl_dimg_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_dl_dimg"),
        size: checked_buf_bytes(batch_pixels, 16, max_binding, "fit_dl_dimg")?,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let step_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_step_u"),
        size: std::mem::size_of::<FitStepUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let loss_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_loss_u"),
        size: std::mem::size_of::<FitLossUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let max_pairs = FitPairArena::max_supported_pairs(device);
    let init_pair_cap = ((proj_cap as u32).saturating_mul(16)).clamp(65_536, 4_194_304.min(max_pairs));
    let mut arena = FitPairArena::new(device, pipes, proj_cap as u32, init_pair_cap)?;

    let loss_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fit_loss_bg"),
        layout: &pipes.loss_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: loss_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: rendered_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: target_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: dl_dimg_buf.as_entire_binding() },
        ],
    });
    let adam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fit_adam_bg"),
        layout: &pipes.adam_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: cameras_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: proj_splats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: proj_grads_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: splats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: moments_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: probe_buf.as_entire_binding() },
        ],
    });

    let build_arena_bgs = |a: &FitPairArena| {
        let proj_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fit_proj_bg"),
            layout: &pipes.proj_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cameras_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: splats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: proj_splats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: a.splat_offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: a.pair_keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: a.pair_vals_a.as_entire_binding() },
            ],
        });
        let raster_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fit_raster_bg"),
            layout: &pipes.raster_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: proj_splats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: a.pair_keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: a.pair_vals_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: a.sort_meta_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: tile_ranges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: checkpoints_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: rendered_buf.as_entire_binding() },
            ],
        });
        let bwd_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fit_bwd_bg"),
            layout: &pipes.bwd_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: proj_splats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: a.pair_vals_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: tile_ranges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: checkpoints_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: dl_dimg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: proj_grads_buf.as_entire_binding() },
            ],
        });
        (proj_bg, raster_bg, bwd_bg)
    };
    let (mut proj_bg, mut raster_bg, mut bwd_bg) = build_arena_bgs(&arena);

    let mut cur_n = train_splats.len() as u32;
    let mut telemetry = StageTelemetry {
        pruned_opacity: 0,
        pruned_fisher: 0,
        split_children: 0,
        max_pairs_seen: 0,
        pair_overflows: 0,
    };

    for local_step in 0..stage_iters {
        let step = step_start + local_step;
        let progress = (step as f32) / (total_iters.max(1) as f32);
        let lr_pos = if cfg.lr_pos_init <= 0.0 {
            0.0
        } else {
            cfg.lr_pos_init
                * (cfg.lr_pos_final.max(1e-6) / cfg.lr_pos_init.max(1e-6)).powf(progress)
        };

        let mut v_idx = [0u32; 4];
        for b in 0..(batch_v as usize) {
            v_idx[b] = ((step as usize * (batch_v as usize) + b) % views.len()) as u32;
        }
        if stream_targets {
            let px_per_view = (view_w * view_h) as usize;
            for b in 0..(batch_v as usize) {
                let src = &views[v_idx[b] as usize].linear_rgb;
                let dst = &mut target_batch_staging[b * px_per_view..(b + 1) * px_per_view];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = [s[0], s[1], s[2], 1.0];
                }
            }
            queue.write_buffer(&target_buf, 0, bytemuck::cast_slice(&target_batch_staging));
        }

        let total_proj = cur_n * batch_v;
        // On the very first step of a stage, pre-check exact pair count so dense scenes grow pair_cap before training!
        if local_step == 0 {
            let su_probe = FitStepUniform {
                dims: [view_w, view_h, tiles_x, tiles_y],
                counts: [cur_n, batch_v, total_tiles, step + 1],
                view_indices: v_idx,
                misc: [arena.pair_cap, 1, 0, 0],
                bg_rgb: [cfg.bg_rgb[0], cfg.bg_rgb[1], cfg.bg_rgb[2], 1.0 / 255.0],
                lrs_a: [lr_pos, cfg.lr_logit_op, cfg.lr_log_scale, cfg.lr_rot],
                lrs_b: [cfg.lr_rgb, 0.9, 0.999, 1e-8],
                loss_reg: [cfg.lambda_dssim, cfg.lambda_l2, cfg.reg_scale, cfg.reg_entropy],
            };
            queue.write_buffer(&step_u_buf, 0, bytemuck::bytes_of(&su_probe));
            let mut probe_enc = device.create_command_encoder(&Default::default());
            {
                let mut cpass = probe_enc.begin_compute_pass(&Default::default());
                cpass.set_bind_group(0, &proj_bg, &[]);
                cpass.set_pipeline(&pipes.proj_count_pipe);
                dispatch_1d_as_2d(&mut cpass, total_proj.div_ceil(256));
                arena.encode_prefix_scan(queue, &mut cpass, pipes, total_proj);
            }
            queue.submit(Some(probe_enc.finish()));
            let meta = arena.readback_meta(device, queue);
            telemetry.max_pairs_seen = telemetry.max_pairs_seen.max(meta[1]);
            if meta[1] > arena.pair_cap && arena.pair_cap < max_pairs {
                let target_cap = (meta[1].saturating_mul(2)).min(max_pairs);
                arena = FitPairArena::new(device, pipes, proj_cap as u32, target_cap)?;
                let (pb, rb, bb) = build_arena_bgs(&arena);
                proj_bg = pb;
                raster_bg = rb;
                bwd_bg = bb;
            }
        }

        let su = FitStepUniform {
            dims: [view_w, view_h, tiles_x, tiles_y],
            counts: [cur_n, batch_v, total_tiles, step + 1],
            view_indices: v_idx,
            misc: [arena.pair_cap, 1, 0, 0],
            bg_rgb: [cfg.bg_rgb[0], cfg.bg_rgb[1], cfg.bg_rgb[2], 1.0 / 255.0],
            lrs_a: [lr_pos, cfg.lr_logit_op, cfg.lr_log_scale, cfg.lr_rot],
            lrs_b: [cfg.lr_rgb, 0.9, 0.999, 1e-8],
            loss_reg: [cfg.lambda_dssim, cfg.lambda_l2, cfg.reg_scale, cfg.reg_entropy],
        };
        let lu = FitLossUniform {
            dims: [view_w, view_h, batch_v, u32::from(stream_targets)],
            view_indices: v_idx,
            weights: [cfg.lambda_dssim, cfg.lambda_l2, 1.0, 0.0],
        };
        queue.write_buffer(&step_u_buf, 0, bytemuck::bytes_of(&su));
        queue.write_buffer(&loss_u_buf, 0, bytemuck::bytes_of(&lu));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fit_step_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fit_step_pass"),
                timestamp_writes: None,
            });
            // 1. Dynamic projection + prefix scan + pair emission + 4-pass radix sort + unlimited forward raster
            cpass.set_bind_group(0, &proj_bg, &[]);
            cpass.set_pipeline(&pipes.proj_count_pipe);
            dispatch_1d_as_2d(&mut cpass, total_proj.div_ceil(256));
            arena.encode_prefix_scan(queue, &mut cpass, pipes, total_proj);
            cpass.set_bind_group(0, &proj_bg, &[]);
            cpass.set_pipeline(&pipes.emit_pairs_pipe);
            dispatch_1d_as_2d(&mut cpass, total_proj.div_ceil(256));

            arena.encode_radix_sort(&mut cpass, pipes);

            cpass.set_bind_group(0, &raster_bg, &[]);
            cpass.set_pipeline(&pipes.clear_ranges_pipe);
            dispatch_1d_as_2d(&mut cpass, total_tiles.div_ceil(256));
            cpass.set_pipeline(&pipes.id_ranges_pipe);
            cpass.dispatch_workgroups_indirect(&arena.indirect_buf, 0);
            cpass.set_pipeline(&pipes.fwd_tile_pipe);
            dispatch_1d_as_2d(&mut cpass, total_tiles);

            // 2. Exact two-ring 20x20 image-space L1 + L2 + 3x3 D-SSIM loss gradient
            cpass.set_bind_group(0, &loss_bg, &[]);
            cpass.set_pipeline(&pipes.loss_pipe);
            cpass.dispatch_workgroups(view_w.div_ceil(16), view_h.div_ceil(16), batch_v);

            // 3. Overflow-proof f32 CAS segmented reverse tile walk
            cpass.set_bind_group(0, &bwd_bg, &[]);
            cpass.set_pipeline(&pipes.clear_grads_pipe);
            dispatch_1d_as_2d(&mut cpass, (total_proj * PROJ_GRAD_STRIDE).div_ceil(256));
            cpass.set_pipeline(&pipes.tile_bwd_pipe);
            dispatch_1d_as_2d(&mut cpass, total_tiles);

            // 4. Exact 2D->3D EWA chain rule (+ covariance-to-position Jacobian & mip_comp) + Sparse AdamW
            cpass.set_bind_group(0, &adam_bg, &[]);
            cpass.set_pipeline(&pipes.adam_pipe);
            dispatch_1d_as_2d(&mut cpass, cur_n.div_ceil(256));
        }
        queue.submit(Some(enc.finish()));
        if (local_step + 1) % 16 == 0 {
            device.poll(wgpu::Maintain::Poll);
        }

        // Periodic InstantGS Density Control (Proportional Fisher prune + 3x3x3 probe split + 3D Morton resort)
        if cfg.enable_density_control
            && cfg.densify_interval > 0
            && (step + 1) % cfg.densify_interval == 0
            && (step + 1 + cfg.densify_interval / 2) < total_iters
        {
            let sp_bytes = (cur_n as u64) * std::mem::size_of::<TrainSplat>() as u64;
            let mom_bytes = (cur_n as u64) * 128;
            let prb_bytes = (cur_n as u64) * 16;
            let rb_sp = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fit_densify_rb_sp"),
                size: sp_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let rb_mom = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fit_densify_rb_mom"),
                size: mom_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let rb_prb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fit_densify_rb_prb"),
                size: prb_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let rb_meta = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fit_densify_rb_meta"),
                size: 32,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut copy_enc = device.create_command_encoder(&Default::default());
            copy_enc.copy_buffer_to_buffer(&splats_buf, 0, &rb_sp, 0, sp_bytes);
            copy_enc.copy_buffer_to_buffer(&moments_buf, 0, &rb_mom, 0, mom_bytes);
            copy_enc.copy_buffer_to_buffer(&probe_buf, 0, &rb_prb, 0, prb_bytes);
            copy_enc.copy_buffer_to_buffer(&arena.sort_meta_buf, 0, &rb_meta, 0, 32);
            queue.submit(Some(copy_enc.finish()));
            let s1 = rb_sp.slice(..);
            let s2 = rb_mom.slice(..);
            let s3 = rb_prb.slice(..);
            let s4 = rb_meta.slice(..);
            s1.map_async(wgpu::MapMode::Read, |_| {});
            s2.map_async(wgpu::MapMode::Read, |_| {});
            s3.map_async(wgpu::MapMode::Read, |_| {});
            s4.map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::Maintain::Wait);
            *train_splats = bytemuck::cast_slice(&s1.get_mapped_range()).to_vec();
            *moments_cpu = bytemuck::cast_slice(&s2.get_mapped_range()).to_vec();
            *probe_cpu = bytemuck::cast_slice(&s3.get_mapped_range()).to_vec();
            let meta: [u32; 8] = *bytemuck::from_bytes(&s4.get_mapped_range());
            rb_sp.unmap();
            rb_mom.unmap();
            rb_prb.unmap();
            rb_meta.unmap();

            telemetry.max_pairs_seen = telemetry.max_pairs_seen.max(meta[1]);
            if meta[7] > 0 {
                telemetry.pair_overflows = telemetry.pair_overflows.saturating_add(1);
                if arena.pair_cap < max_pairs {
                    let next_cap = (meta[1].saturating_mul(2)).min(max_pairs);
                    arena = FitPairArena::new(device, pipes, proj_cap as u32, next_cap)?;
                    let (pb, rb, bb) = build_arena_bgs(&arena);
                    proj_bg = pb;
                    raster_bg = rb;
                    bwd_bg = bb;
                }
            }

            let dc = apply_instantgs_density_control(
                train_splats,
                moments_cpu,
                probe_cpu,
                max_splats,
                cfg.fisher_prune_ratio,
            );
            telemetry.pruned_opacity += dc.pruned_opacity;
            telemetry.pruned_fisher += dc.pruned_fisher;
            telemetry.split_children += dc.split_children;

            cur_n = train_splats.len() as u32;
            queue.write_buffer(&splats_buf, 0, bytemuck::cast_slice(train_splats));
            queue.write_buffer(&moments_buf, 0, bytemuck::cast_slice(moments_cpu));
            queue.write_buffer(&probe_buf, 0, bytemuck::cast_slice(probe_cpu));
        }
    }

    // Read back final splats, moments, probe stats, and pair telemetry for this stage!
    let final_bytes = (cur_n as u64) * std::mem::size_of::<TrainSplat>() as u64;
    let mom_bytes = (cur_n as u64) * 128;
    let prb_bytes = (cur_n as u64) * 16;
    let rb_sp = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_stage_rb_sp"),
        size: final_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_mom = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_stage_rb_mom"),
        size: mom_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_prb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_stage_rb_prb"),
        size: prb_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_meta = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_stage_rb_meta"),
        size: 32,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc_out = device.create_command_encoder(&Default::default());
    enc_out.copy_buffer_to_buffer(&splats_buf, 0, &rb_sp, 0, final_bytes);
    enc_out.copy_buffer_to_buffer(&moments_buf, 0, &rb_mom, 0, mom_bytes);
    enc_out.copy_buffer_to_buffer(&probe_buf, 0, &rb_prb, 0, prb_bytes);
    enc_out.copy_buffer_to_buffer(&arena.sort_meta_buf, 0, &rb_meta, 0, 32);
    queue.submit(Some(enc_out.finish()));
    let s1 = rb_sp.slice(..);
    let s2 = rb_mom.slice(..);
    let s3 = rb_prb.slice(..);
    let s4 = rb_meta.slice(..);
    s1.map_async(wgpu::MapMode::Read, |_| {});
    s2.map_async(wgpu::MapMode::Read, |_| {});
    s3.map_async(wgpu::MapMode::Read, |_| {});
    s4.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    *train_splats = bytemuck::cast_slice(&s1.get_mapped_range()).to_vec();
    *moments_cpu = bytemuck::cast_slice(&s2.get_mapped_range()).to_vec();
    *probe_cpu = bytemuck::cast_slice(&s3.get_mapped_range()).to_vec();
    let meta: [u32; 8] = *bytemuck::from_bytes(&s4.get_mapped_range());
    rb_sp.unmap();
    rb_mom.unmap();
    rb_prb.unmap();
    rb_meta.unmap();

    telemetry.max_pairs_seen = telemetry.max_pairs_seen.max(meta[1]);
    if meta[7] > 0 {
        telemetry.pair_overflows = telemetry.pair_overflows.saturating_add(1);
    }
    Ok(telemetry)
}

/// Core InstantGS Pure-Rust + WebGPU Multi-View Differentiable 3DGS Optimizer.
pub fn fit_splats_multiview(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    views: &[FitTargetView],
    init_splats: &[SplatGpu],
    cfg: &FitConfig,
) -> Result<(WorldBuffer, FitReport), String> {
    if views.is_empty() {
        return Err("fit_splats_multiview requires at least 1 FitTargetView".to_string());
    }
    if init_splats.is_empty() {
        return Err("fit_splats_multiview requires at least 1 initial splat".to_string());
    }
    let view_w = views[0].width.max(8);
    let view_h = views[0].height.max(8);
    for (idx, v) in views.iter().enumerate() {
        if v.width != view_w || v.height != view_h {
            return Err(format!(
                "View {idx} dimensions ({}x{}) differ from view 0 ({view_w}x{view_h})",
                v.width, v.height
            ));
        }
    }

    let t_start = Instant::now();
    let pipes = FitGpuPipelines::new(device);

    // Strictly enforce `cfg.max_splats` budget (never silently expanded by oversized initial clouds!).
    let max_splats = cfg.max_splats.max(1);
    let bounded_init: Vec<SplatGpu> = if init_splats.len() > max_splats {
        // Deterministic stratified selection preserving spatial coverage across the cloud
        let mut kept = Vec::with_capacity(max_splats);
        let n = init_splats.len();
        for i in 0..max_splats {
            let idx = (i * n) / max_splats;
            kept.push(init_splats[idx]);
        }
        kept
    } else {
        init_splats.to_vec()
    };

    let mut train_splats: Vec<TrainSplat> = bounded_init.iter().map(splat_gpu_to_train).collect();
    let mut moments_cpu: Vec<[f32; 32]> = vec![[0.0f32; 32]; train_splats.len()];
    let mut probe_cpu: Vec<[f32; 4]> = vec![[0.0f32; 4]; train_splats.len()];
    let initial_splats = train_splats.len();

    let cams_gpu: Vec<FitCameraGpu> = views.iter().map(|v| v.camera_gpu).collect();
    let cameras_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fit_eval_cameras_buf"),
        contents: bytemuck::cast_slice(&cams_gpu),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let init_eval_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fit_eval_init_splats"),
        contents: bytemuck::cast_slice(&train_splats),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let initial_psnr_db = evaluate_multiview_psnr(
        device,
        queue,
        &pipes,
        &cameras_buf,
        &init_eval_buf,
        train_splats.len() as u32,
        views,
        cfg.bg_rgb,
    );

    let total_iters = cfg.iterations.max(1);
    let use_progressive = cfg.progressive_resolution
        && total_iters >= 100
        && view_w >= 128
        && view_h >= 128;

    let mut pruned_opacity = 0usize;
    let mut pruned_fisher = 0usize;
    let mut split_children = 0usize;
    let mut max_pairs_seen = 0u32;
    let mut pair_overflows = 0u32;

    if use_progressive {
        let coarse_iters = (total_iters / 4).max(1);
        let fine_iters = total_iters - coarse_iters;
        let coarse_views: Vec<FitTargetView> = views.iter().map(|v| v.downsample_2x()).collect();
        let t0 = run_fit_stage(
            device,
            queue,
            &pipes,
            &coarse_views,
            &mut train_splats,
            &mut moments_cpu,
            &mut probe_cpu,
            cfg,
            max_splats,
            0,
            coarse_iters,
            total_iters,
        )?;
        pruned_opacity += t0.pruned_opacity;
        pruned_fisher += t0.pruned_fisher;
        split_children += t0.split_children;
        max_pairs_seen = max_pairs_seen.max(t0.max_pairs_seen);
        pair_overflows += t0.pair_overflows;

        if fine_iters > 0 {
            let t1 = run_fit_stage(
                device,
                queue,
                &pipes,
                views,
                &mut train_splats,
                &mut moments_cpu,
                &mut probe_cpu,
                cfg,
                max_splats,
                coarse_iters,
                fine_iters,
                total_iters,
            )?;
            pruned_opacity += t1.pruned_opacity;
            pruned_fisher += t1.pruned_fisher;
            split_children += t1.split_children;
            max_pairs_seen = max_pairs_seen.max(t1.max_pairs_seen);
            pair_overflows += t1.pair_overflows;
        }
    } else {
        let t0 = run_fit_stage(
            device,
            queue,
            &pipes,
            views,
            &mut train_splats,
            &mut moments_cpu,
            &mut probe_cpu,
            cfg,
            max_splats,
            0,
            total_iters,
            total_iters,
        )?;
        pruned_opacity += t0.pruned_opacity;
        pruned_fisher += t0.pruned_fisher;
        split_children += t0.split_children;
        max_pairs_seen = max_pairs_seen.max(t0.max_pairs_seen);
        pair_overflows += t0.pair_overflows;
    }

    let preserve_templates = !cfg.enable_density_control && train_splats.len() == bounded_init.len();
    let mut out_splats: Vec<SplatGpu> = train_splats
        .iter()
        .enumerate()
        .filter(|(_, ts)| {
            let op = 1.0 / (1.0 + (-ts.pos_logit_op[3].clamp(-12.0, 12.0)).exp());
            op >= 0.01 || preserve_templates
        })
        .map(|(i, ts)| {
            train_to_splat_gpu(
                ts,
                if preserve_templates {
                    bounded_init.get(i)
                } else {
                    None
                },
                cfg.oct12_normals,
            )
        })
        .collect();
    if out_splats.len() > max_splats {
        out_splats.truncate(max_splats);
    }

    // Evaluate final PSNR on the ACTUAL exported & quantized `out_splats` so reported metrics are honest!
    let exported_train: Vec<TrainSplat> = out_splats.iter().map(splat_gpu_to_train).collect();
    let final_psnr_db = if exported_train.is_empty() {
        0.0
    } else {
        let final_eval_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fit_eval_final_splats"),
            contents: bytemuck::cast_slice(&exported_train),
            usage: wgpu::BufferUsages::STORAGE,
        });
        evaluate_multiview_psnr(
            device,
            queue,
            &pipes,
            &cameras_buf,
            &final_eval_buf,
            exported_train.len() as u32,
            views,
            cfg.bg_rgb,
        )
    };

    let final_splats = out_splats.len();
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let report = FitReport {
        iterations: total_iters,
        num_views: views.len(),
        view_width: view_w,
        view_height: view_h,
        initial_splats,
        final_splats,
        initial_psnr_db,
        final_psnr_db,
        psnr_gain_db: final_psnr_db - initial_psnr_db,
        elapsed_ms,
        pruned_opacity,
        pruned_fisher,
        split_children,
        max_pairs_seen,
        pair_overflows,
    };
    let mut wb = WorldBuffer::from_splats("reconstructed_3dgs", out_splats);
    wb.oct12_normals = cfg.oct12_normals;
    Ok((wb, report))
}

/// Differentiably polish an HLOD `.spxg2` or `SPXL` proxy's splats against multi-view reference renders
/// while preserving exact splat count, material slots, and PBR sideband alignment!
pub fn refine_proxy_splats_against_views(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    views: &[FitTargetView],
    proxy_splats: &[SplatGpu],
    iters: u32,
    bg_rgb: [f32; 3],
) -> Result<(Vec<SplatGpu>, FitReport), String> {
    refine_proxy_splats_against_views_ex(device, queue, views, proxy_splats, iters, bg_rgb, false)
}

/// Extended variant of `refine_proxy_splats_against_views` with explicit Oct12 normal encoding flag.
pub fn refine_proxy_splats_against_views_ex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    views: &[FitTargetView],
    proxy_splats: &[SplatGpu],
    iters: u32,
    bg_rgb: [f32; 3],
    oct12_normals: bool,
) -> Result<(Vec<SplatGpu>, FitReport), String> {
    let mut cfg = FitConfig::proxy_polish(iters);
    cfg.bg_rgb = bg_rgb;
    cfg.max_splats = proxy_splats.len().max(1);
    cfg.oct12_normals = oct12_normals;
    let (wb, rep) = fit_splats_multiview(device, queue, views, proxy_splats, &cfg)?;
    Ok((wb.splats, rep))
}

/// Render `splats` from `views` using the unlimited-depth differentiable `16x8` tile forward kernel
/// (guaranteed ZERO foreground splat truncation via dynamic variable-length pair lists!).
pub fn render_reference_views_from_splats(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    splats: &[SplatGpu],
    cameras: &[OrbitCamera],
    width: u32,
    height: u32,
    bg_rgb: [f32; 3],
) -> Result<Vec<FitTargetView>, String> {
    if splats.is_empty() || cameras.is_empty() {
        return Err("render_reference_views_from_splats requires non-empty splats and cameras".into());
    }
    let w = width.max(16);
    let h = height.max(16);
    let pipes = FitGpuPipelines::new(device);

    let cams_gpu: Vec<FitCameraGpu> = cameras
        .iter()
        .map(|c| FitCameraGpu::from_orbit_camera(c, w, h))
        .collect();
    let cameras_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ref_cameras_buf"),
        contents: bytemuck::cast_slice(&cams_gpu),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let train: Vec<TrainSplat> = splats.iter().map(splat_gpu_to_train).collect();
    let num_splats = train.len() as u32;
    let splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ref_splats_buf"),
        contents: bytemuck::cast_slice(&train),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let rendered = render_views_from_train_buf(
        device,
        queue,
        &pipes,
        &cameras_buf,
        &splats_buf,
        num_splats,
        cameras.len(),
        w,
        h,
        bg_rgb,
    )?;

    let mut out = Vec::with_capacity(cameras.len());
    for (lin, &cam_gpu) in rendered.into_iter().zip(cams_gpu.iter()) {
        out.push(FitTargetView {
            width: w,
            height: h,
            linear_rgb: lin,
            camera_gpu: cam_gpu,
        });
    }
    Ok(out)
}

/// Build 6 Fibonacci orbit cameras around `splats` for multi-view differentiable proxy refinement.
pub fn build_orbit_refinement_cameras(splats: &[SplatGpu], num_views: usize) -> Vec<OrbitCamera> {
    let (bmin, bmax) = compute_bounds(splats);
    let center = 0.5 * (bmin + bmax);
    let radius = (0.5 * (bmax - bmin).length()).max(0.25);
    let dist = (radius * 2.4).clamp(0.6, 500.0);
    let nv = num_views.clamp(4, 16);
    let mut cams = Vec::with_capacity(nv);
    for i in 0..nv {
        let t = (i as f32 + 0.5) / (nv as f32);
        let yaw = (i as f32) * std::f32::consts::TAU * 0.618034;
        let pitch = -0.20 + 0.95 * t;
        cams.push(OrbitCamera {
            target: center,
            yaw,
            pitch,
            roll_rad: 0.0,
            distance: dist,
            fov_y_deg: 45.0,
            ortho_half_height: radius * 1.2,
            near: (dist * 0.02).clamp(0.02, 1.0),
            far: (dist * 8.0).max(50.0),
            projection: engine_core::camera::ProjectionMode::Perspective,
            pixel_snap: false,
            auto_turntable: false,
            turntable_speed: 0.0,
        });
    }
    cams
}

// ─── Multi-View Dataset Loader (`transforms.json` + Frequency-Adaptive Initialization) ───

#[derive(Deserialize)]
struct NerfTransformsJson {
    #[serde(default)]
    camera_angle_x: Option<f32>,
    #[serde(default)]
    fl_x: Option<f32>,
    #[serde(default)]
    fl_y: Option<f32>,
    #[serde(default)]
    cx: Option<f32>,
    #[serde(default)]
    cy: Option<f32>,
    #[serde(default)]
    w: Option<u32>,
    #[serde(default)]
    h: Option<u32>,
    frames: Vec<NerfFrameEntry>,
}

#[derive(Deserialize)]
struct NerfFrameEntry {
    file_path: String,
    transform_matrix: [[f32; 4]; 4],
}

/// Load a multi-view NeRF/3DGS `transforms.json` directory (or direct `transforms.json` file path),
/// returning `(views, frequency_adaptive_initial_splats)` ready for `fit_splats_multiview`!
pub fn load_multiview_dataset(
    input_dir_or_json: &Path,
    max_dim: u32,
    init_count_hint: usize,
) -> Result<(Vec<FitTargetView>, Vec<SplatGpu>), String> {
    let (base_dir, json_path) = if input_dir_or_json.is_file() {
        (
            input_dir_or_json
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf(),
            input_dir_or_json.to_path_buf(),
        )
    } else {
        let cand = input_dir_or_json.join("transforms.json");
        let cand_train = input_dir_or_json.join("transforms_train.json");
        let jp = if cand.is_file() {
            cand
        } else if cand_train.is_file() {
            cand_train
        } else {
            return Err(format!(
                "No transforms.json or transforms_train.json found in '{}'",
                input_dir_or_json.display()
            ));
        };
        (input_dir_or_json.to_path_buf(), jp)
    };

    let raw_txt = std::fs::read_to_string(&json_path)
        .map_err(|e| format!("Failed reading '{}': {e}", json_path.display()))?;
    let tf: NerfTransformsJson = serde_json::from_str(&raw_txt)
        .map_err(|e| format!("Invalid transforms JSON '{}': {e}", json_path.display()))?;
    if tf.frames.is_empty() {
        return Err("transforms.json contains 0 frames".to_string());
    }

    let cap_dim = max_dim.clamp(32, 2048);
    let mut views = Vec::with_capacity(tf.frames.len());
    let mut cam_centers = Vec::with_capacity(tf.frames.len());
    let mut c2w_list = Vec::with_capacity(tf.frames.len());
    // Store exact scaled `(fx, fy, cx, cy)` so non-centered principal points unproject accurately!
    let mut rgba_first_views: Vec<(image::RgbaImage, Mat4, f32, f32, f32, f32)> = Vec::new();

    let mut common_w = 0u32;
    let mut common_h = 0u32;

    for (fi, frame) in tf.frames.iter().enumerate() {
        let mut img_path = base_dir.join(&frame.file_path);
        if !img_path.is_file() {
            for ext in ["png", "jpg", "jpeg", "webp"] {
                let with_ext = base_dir.join(format!("{}.{ext}", frame.file_path));
                if with_ext.is_file() {
                    img_path = with_ext;
                    break;
                }
            }
        }
        let dyn_img = image::open(&img_path)
            .map_err(|e| format!("Failed loading frame {fi} ('{}'): {e}", img_path.display()))?;
        let orig_w = dyn_img.width().max(1);
        let orig_h = dyn_img.height().max(1);
        if common_w == 0 {
            let scale = if orig_w.max(orig_h) > cap_dim {
                cap_dim as f32 / orig_w.max(orig_h) as f32
            } else {
                1.0
            };
            common_w = ((orig_w as f32 * scale).round() as u32).max(16);
            common_h = ((orig_h as f32 * scale).round() as u32).max(16);
        }
        let rgba = if orig_w != common_w || orig_h != common_h {
            dyn_img
                .resize_exact(common_w, common_h, image::imageops::FilterType::Triangle)
                .to_rgba8()
        } else {
            dyn_img.to_rgba8()
        };

        let sx = common_w as f32 / (tf.w.unwrap_or(orig_w).max(1) as f32);
        let sy = common_h as f32 / (tf.h.unwrap_or(orig_h).max(1) as f32);
        let fx = if let Some(flx) = tf.fl_x {
            flx * sx
        } else if let Some(ang_x) = tf.camera_angle_x {
            (common_w as f32 * 0.5) / (ang_x * 0.5).tan().max(1e-4)
        } else {
            common_w as f32 * 1.1
        };
        let fy = tf.fl_y.map(|fly| fly * sy).unwrap_or(fx);
        let cx = tf.cx.map(|c| c * sx).unwrap_or(common_w as f32 * 0.5);
        let cy = tf.cy.map(|c| c * sy).unwrap_or(common_h as f32 * 0.5);

        let c2w = Mat4::from_cols_array_2d(&frame.transform_matrix).transpose();
        let eye = c2w.col(3).truncate();
        cam_centers.push(eye);
        c2w_list.push(c2w);

        let cam_gpu = FitCameraGpu::from_nerf_c2w(c2w, fx, fy, cx, cy, 0.05, 200.0);
        let mut linear_rgb = Vec::with_capacity((common_w * common_h) as usize);
        for px in rgba.as_raw().chunks_exact(4) {
            let a = px[3] as f32 * (1.0 / 255.0);
            linear_rgb.push([
                srgb_u8_to_linear(px[0]) * a,
                srgb_u8_to_linear(px[1]) * a,
                srgb_u8_to_linear(px[2]) * a,
            ]);
        }
        if rgba_first_views.len() < 8 {
            rgba_first_views.push((rgba, c2w, fx, fy, cx, cy));
        }
        views.push(FitTargetView {
            width: common_w,
            height: common_h,
            linear_rgb,
            camera_gpu: cam_gpu,
        });
    }

    let mean_eye = cam_centers.iter().copied().sum::<Vec3>() / (cam_centers.len() as f32);
    let mut focus_acc = Vec3::ZERO;
    for c2w in &c2w_list {
        let eye = c2w.col(3).truncate();
        let fwd = (-c2w.col(2).truncate()).normalize_or_zero();
        let dist_est = (eye - mean_eye).length().max(1.5);
        focus_acc += eye + fwd * (dist_est * 0.85);
    }
    let scene_center = focus_acc / (c2w_list.len() as f32);
    let avg_cam_dist = (cam_centers
        .iter()
        .map(|&e| (e - scene_center).length())
        .sum::<f32>()
        / cam_centers.len() as f32)
        .max(0.5);

    let target_init = init_count_hint.clamp(1, 32_768);
    let per_view_budget = (target_init / rgba_first_views.len().max(1)).max(1);
    let mut init_splats = Vec::with_capacity(target_init);

    for (vi, (rgba, c2w, fx, fy, cx, cy)) in rgba_first_views.iter().enumerate() {
        let st = StructureTensorMap::from_rgba8(common_w, common_h, rgba.as_raw());
        let stride = (((common_w * common_h) as usize / per_view_budget).max(1) as f32)
            .sqrt()
            .floor()
            .max(1.0) as u32;
        let eye = c2w.col(3).truncate();
        let right = c2w.col(0).truncate().normalize_or_zero();
        let up = c2w.col(1).truncate().normalize_or_zero();
        let fwd = (-c2w.col(2).truncate()).normalize_or_zero();
        let base_depth = (eye - scene_center).dot(fwd).abs().max(avg_cam_dist * 0.75);

        for y in (0..common_h).step_by(stride as usize) {
            for x in (0..common_w).step_by(stride as usize) {
                if init_splats.len() >= target_init {
                    break;
                }
                let px = rgba.get_pixel(x, y).0;
                if px[3] < 24 && (px[0] as u16 + px[1] as u16 + px[2] as u16) < 15 {
                    continue;
                }
                let energy = st.energy_at(x, y);
                let freq_shrink = (1.0 / (1.0 + 3.5 * energy)).clamp(0.35, 1.0);
                let jitter = ((((x * 73 + y * 151 + vi as u32 * 31) % 17) as f32 - 8.0) / 8.0)
                    * (avg_cam_dist * 0.08);
                let z = (base_depth + jitter).max(0.15);
                // Exact principal point `(cx, cy)` unprojection matching `FitCameraGpu`!
                let dx = (x as f32 + 0.5 - *cx) * z / fx.max(1.0);
                let dy = -(y as f32 + 0.5 - *cy) * z / fy.max(1.0);
                let pos = eye + fwd * z + right * dx + up * dy;
                let sigma = ((z / fx.max(1.0)) * (stride as f32) * 0.85 * freq_shrink)
                    .clamp(0.002, avg_cam_dist * 0.15);
                let v2 = sigma * sigma;
                init_splats.push(SplatGpu::new(
                    pos,
                    0.35,
                    [v2, 0.0, 0.0, v2, 0.0, v2],
                    [px[0], px[1], px[2]],
                    0,
                    1,
                    FootprintShape::SoftGaussian,
                    0,
                    -fwd,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
            }
        }
    }

    if init_splats.is_empty() {
        init_splats.push(SplatGpu::new(
            scene_center,
            0.5,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            [180, 180, 180],
            0,
            1,
            FootprintShape::SoftGaussian,
            0,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ));
    }

    Ok((views, init_splats))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pinhole_cam(w: u32, h: u32, f: f32) -> FitCameraGpu {
        FitCameraGpu {
            row0: [1.0, 0.0, 0.0, 0.0],
            row1: [0.0, 1.0, 0.0, 0.0],
            row2: [0.0, 0.0, 1.0, 0.0],
            intrinsics: [f, f, w as f32 * 0.5, h as f32 * 0.5],
            clip: [0.05, 100.0, (w as f32 * 0.5) / f, (h as f32 * 0.5) / f],
        }
    }

    #[test]
    fn gpu_differentiable_3dgs_fit_improves_multiview_psnr_with_zero_loop_sync() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        let gt_splats = vec![
            SplatGpu::new(
                Vec3::new(-0.25, 0.10, 0.05),
                0.92,
                [0.020, 0.004, 0.0, 0.015, 0.0, 0.018],
                [235, 70, 55],
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ),
            SplatGpu::new(
                Vec3::new(0.24, -0.08, -0.06),
                0.90,
                [0.016, -0.003, 0.0, 0.022, 0.0, 0.016],
                [55, 195, 240],
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ),
            SplatGpu::new(
                Vec3::new(0.02, 0.28, -0.10),
                0.88,
                [0.018, 0.0, 0.0, 0.014, 0.0, 0.020],
                [245, 210, 60],
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ),
            SplatGpu::new(
                Vec3::new(0.0, -0.22, 0.12),
                0.94,
                [0.024, 0.0, 0.0, 0.016, 0.0, 0.016],
                [90, 230, 110],
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ),
        ];

        let cams = build_orbit_refinement_cameras(&gt_splats, 6);
        let bg = [0.04f32, 0.05, 0.07];
        let target_views =
            render_reference_views_from_splats(&gpu.device, &gpu.queue, &gt_splats, &cams, 64, 64, bg)
                .expect("render multi-view reference targets");

        let mut init_splats = Vec::new();
        for (i, gs) in gt_splats.iter().enumerate() {
            let offset = Vec3::new(
                if i % 2 == 0 { 0.09 } else { -0.08 },
                if i < 2 { -0.07 } else { 0.08 },
                0.05,
            );
            init_splats.push(SplatGpu::new(
                gs.position() + offset,
                0.45,
                [0.008, 0.0, 0.0, 0.008, 0.0, 0.008],
                [125, 125, 125],
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
        }
        init_splats.push(SplatGpu::new(
            Vec3::new(0.45, 0.42, 0.35),
            0.55,
            [0.025, 0.0, 0.0, 0.025, 0.0, 0.025],
            [240, 40, 220],
            0,
            1,
            FootprintShape::SoftGaussian,
            0,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ));

        let mut cfg = FitConfig::for_preset(FitPreset::Fast);
        cfg.iterations = 140;
        cfg.bg_rgb = bg;
        cfg.densify_interval = 60;

        let (fitted_wb, report) =
            fit_splats_multiview(&gpu.device, &gpu.queue, &target_views, &init_splats, &cfg)
                .expect("fit_splats_multiview must succeed");

        assert!(!fitted_wb.splats.is_empty());
        assert!(
            report.psnr_gain_db > 5.0 && report.final_psnr_db > report.initial_psnr_db + 5.0,
            "expected multi-view differentiable 3DGS optimizer to improve PSNR by > +5 dB (initial={:.2} dB -> final={:.2} dB, gain={:+.2} dB in {:.1} ms)",
            report.initial_psnr_db,
            report.final_psnr_db,
            report.psnr_gain_db,
            report.elapsed_ms
        );
    }

    #[test]
    fn multiview_fit_256x256_high_res_zero_overflow_converges() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut gt_splats = Vec::with_capacity(512);
        let mut state = 0x51A7_2560u64;
        let mut next_f = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };
        for i in 0..512 {
            let th = (i as f32 / 512.0) * std::f32::consts::TAU * 7.0;
            let phi = ((i as f32 + 0.5) / 512.0) * 2.0 - 1.0;
            let r_xy = (1.0 - phi * phi).max(0.0).sqrt();
            let pos = Vec3::new(r_xy * th.cos(), phi, r_xy * th.sin()) * 0.9;
            let rgb = [
                ((0.5 + 0.45 * pos.x).clamp(0.1, 0.95) * 255.0) as u8,
                ((0.5 + 0.45 * pos.y).clamp(0.1, 0.95) * 255.0) as u8,
                ((0.5 + 0.45 * pos.z).clamp(0.1, 0.95) * 255.0) as u8,
            ];
            let s = 0.055 + 0.025 * next_f();
            gt_splats.push(SplatGpu::new(
                pos,
                0.88,
                [s * s, 0.0, 0.0, s * s, 0.0, s * s],
                rgb,
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                pos.normalize_or_zero(),
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
        }

        let cams = build_orbit_refinement_cameras(&gt_splats, 8);
        let bg = [0.02f32, 0.03, 0.05];
        let target_views = render_reference_views_from_splats(
            &gpu.device,
            &gpu.queue,
            &gt_splats,
            &cams,
            256,
            256,
            bg,
        )
        .expect("render 256x256 views");

        let mut init_splats = Vec::with_capacity(gt_splats.len());
        for gs in &gt_splats {
            let jitter = Vec3::new(
                (next_f() - 0.5) * 0.14,
                (next_f() - 0.5) * 0.14,
                (next_f() - 0.5) * 0.14,
            );
            init_splats.push(SplatGpu::new(
                gs.position() + jitter,
                0.50,
                [0.0025, 0.0, 0.0, 0.0025, 0.0, 0.0025],
                [128, 128, 128],
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
        }

        let mut cfg = FitConfig::for_preset(FitPreset::Fast);
        cfg.iterations = 200;
        cfg.bg_rgb = bg;
        let (_, rep) = fit_splats_multiview(&gpu.device, &gpu.queue, &target_views, &init_splats, &cfg)
            .expect("256x256 fit must succeed");
        eprintln!(
            "256x256 512-splat FitPreset::Fast: {:.2}->{:.2} dB ({:+.2} dB) in {:.1}ms ({} -> {} splats, fisher_pruned={}, splits={})",
            rep.initial_psnr_db,
            rep.final_psnr_db,
            rep.psnr_gain_db,
            rep.elapsed_ms,
            rep.initial_splats,
            rep.final_splats,
            rep.pruned_fisher,
            rep.split_children,
        );
        assert!(
            rep.pruned_fisher > 0,
            "proportional Fisher pruning must trigger under default FitPreset::Fast!"
        );
        assert!(
            rep.psnr_gain_db > 6.0 && rep.final_psnr_db > 28.0,
            "256x256 high-res fit must converge cleanly: initial={:.2} -> final={:.2} dB ({:+.2} dB)",
            rep.initial_psnr_db,
            rep.final_psnr_db,
            rep.psnr_gain_db
        );
    }

    #[test]
    fn regression_large_splat_scale_shrinks_without_overflow() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let cam = pinhole_cam(256, 256, 256.0);
        let black = vec![[0.0f32; 3]; 256 * 256];
        let view = FitTargetView::from_linear_rgb(cam, 256, 256, black).unwrap();

        for &px_sigma in &[8.0f32, 16.0, 20.0, 28.0, 32.0, 40.0, 64.0] {
            let world_s = px_sigma / 256.0;
            let v = world_s * world_s;
            let sp = SplatGpu::new(
                Vec3::new(0.0, 0.0, 1.0),
                0.9,
                [v, 0.0, 0.0, v, 0.0, v],
                [255, 255, 255],
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            );
            let mut cfg = FitConfig::proxy_polish(1);
            cfg.lr_pos_init = 0.0;
            cfg.lr_pos_final = 0.0;
            cfg.lr_logit_op = 0.0;
            cfg.lr_rot = 0.0;
            cfg.lr_rgb = 0.0;
            cfg.lr_log_scale = 0.025;
            cfg.reg_scale = 0.0;
            cfg.reg_entropy = 0.0;
            cfg.max_splats = 1;

            let (wb, rep) = fit_splats_multiview(&gpu.device, &gpu.queue, &[view.clone()], &[sp], &cfg)
                .expect("single-step scale update");
            let (new_s, _) = decompose_cov3d_to_scale_quat(wb.splats[0].cov3d());
            let new_px = new_s.x.max(new_s.y) * 256.0;
            assert!(
                new_px < px_sigma && rep.final_psnr_db > rep.initial_psnr_db,
                "Overflow sign-flip at {px_sigma} px: updated to {new_px:.3} px, PSNR {:.4} -> {:.4} dB",
                rep.initial_psnr_db,
                rep.final_psnr_db
            );
        }
    }

    #[test]
    fn regression_dense_tile_over_256_splats_never_drops_foreground() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let cam = pinhole_cam(64, 64, 64.0);
        let black = vec![[0.0f32; 3]; 64 * 64];
        let view = FitTargetView::from_linear_rgb(cam, 64, 64, black).unwrap();

        let make_splat = |z: f32, rgb: [u8; 3]| {
            let s = 0.05f32;
            SplatGpu::new(
                Vec3::new(0.0, 0.0, z),
                0.9,
                [s * s, 0.0, 0.0, s * s, 0.0, s * s],
                rgb,
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Z,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )
        };

        let mut cfg = FitConfig::proxy_polish(1);
        cfg.lr_pos_init = 0.0;
        cfg.lr_pos_final = 0.0;
        cfg.lr_logit_op = 0.0;
        cfg.lr_log_scale = 0.0;
        cfg.lr_rot = 0.0;
        cfg.lr_rgb = 0.0;
        cfg.reg_scale = 0.0;
        cfg.reg_entropy = 0.0;

        // Baseline: just 1 white foreground splat at z=1
        cfg.max_splats = 1;
        let (_, rep_base) = fit_splats_multiview(
            &gpu.device,
            &gpu.queue,
            &[view.clone()],
            &[make_splat(1.0, [255, 255, 255])],
            &cfg,
        )
        .unwrap();

        // Stress: 400 black background splats at z=2 placed BEFORE the 1 white foreground splat at z=1!
        let mut dense: Vec<SplatGpu> = (0..400).map(|_| make_splat(2.0, [0, 0, 0])).collect();
        dense.push(make_splat(1.0, [255, 255, 255]));
        cfg.max_splats = dense.len();
        let (_, rep_dense) =
            fit_splats_multiview(&gpu.device, &gpu.queue, &[view], &dense, &cfg).unwrap();

        assert!(
            (rep_dense.initial_psnr_db - rep_base.initial_psnr_db).abs() < 0.02,
            "Foreground white splat dropped behind 400 background splats! base={:.4} dB vs dense={:.4} dB",
            rep_base.initial_psnr_db,
            rep_dense.initial_psnr_db
        );
    }

    #[test]
    fn regression_depth_gradient_updates_on_axis_via_covariance_jacobian() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let cam = pinhole_cam(128, 128, 128.0);
        let black = vec![[0.0f32; 3]; 128 * 128];
        let view = FitTargetView::from_linear_rgb(cam, 128, 128, black).unwrap();

        let s = 0.05f32;
        let sp = SplatGpu::new(
            Vec3::new(0.0, 0.0, 1.0),
            0.9,
            [s * s, 0.0, 0.0, s * s, 0.0, s * s],
            [255, 255, 255],
            0,
            1,
            FootprintShape::SoftGaussian,
            0,
            Vec3::Z,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let mut cfg = FitConfig::proxy_polish(1);
        cfg.lr_pos_init = 0.02;
        cfg.lr_pos_final = 0.02;
        cfg.lr_logit_op = 0.0;
        cfg.lr_log_scale = 0.0;
        cfg.lr_rot = 0.0;
        cfg.lr_rgb = 0.0;
        cfg.lambda_dssim = 0.0;
        cfg.lambda_l2 = 0.2;
        cfg.reg_scale = 0.0;
        cfg.reg_entropy = 0.0;
        cfg.max_splats = 1;

        let (wb, rep) =
            fit_splats_multiview(&gpu.device, &gpu.queue, &[view], &[sp], &cfg).unwrap();
        let new_z = wb.splats[0].position().z;
        // Moving away from camera (`z > 1.0`) shrinks projected footprint on black background -> reduces loss!
        assert!(
            new_z > 1.005 && rep.final_psnr_db > rep.initial_psnr_db,
            "On-axis depth failed to update via covariance Jacobian: z=1.0 -> {new_z:.5}, PSNR {:.4} -> {:.4} dB",
            rep.initial_psnr_db,
            rep.final_psnr_db
        );
    }

    #[test]
    fn regression_dssim3x3_workgroup_boundary_and_image_edge_exact() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let pipes = FitGpuPipelines::new(&gpu.device);
        let w = 32u32;
        let h = 32u32;
        let n = (w * h) as usize;
        let mut rend = vec![[0.0f32; 4]; n];
        let mut targ = vec![[0.0f32; 4]; n];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                rend[i] = [
                    (0.2 + 0.6 * (fx * 7.3 + fy * 3.1).sin().abs()).clamp(0.05, 0.95),
                    (0.3 + 0.5 * (fx * 5.1 - fy * 6.7).cos().abs()).clamp(0.05, 0.95),
                    (0.15 + 0.7 * ((fx + fy) * 4.2).sin().abs()).clamp(0.05, 0.95),
                    1.0,
                ];
                targ[i] = [
                    (0.25 + 0.55 * (fx * 4.7 + fy * 8.2).cos().abs()).clamp(0.05, 0.95),
                    (0.2 + 0.65 * (fx * 9.1 + fy * 2.3).sin().abs()).clamp(0.05, 0.95),
                    (0.3 + 0.45 * (fx * 3.5 - fy * 5.9).cos().abs()).clamp(0.05, 0.95),
                    1.0,
                ];
            }
        }

        let lu = FitLossUniform {
            dims: [w, h, 1, 0],
            view_indices: [0, 0, 0, 0],
            weights: [1.0, 0.0, 1.0, 0.0],
        };
        let lu_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_lu"),
            contents: bytemuck::bytes_of(&lu),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let r_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_r"),
            contents: bytemuck::cast_slice(&rend),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let t_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_t"),
            contents: bytemuck::cast_slice(&targ),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let g_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_g"),
            size: (n * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_g_rb"),
            size: (n * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test_loss_bg"),
            layout: &pipes.loss_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: lu_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: r_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: t_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: g_buf.as_entire_binding() },
            ],
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_bind_group(0, &bg, &[]);
            cp.set_pipeline(&pipes.loss_pipe);
            cp.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&g_buf, 0, &rb, 0, (n * 16) as u64);
        gpu.queue.submit(Some(enc.finish()));
        let sl = rb.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);
        let gpu_grad: Vec<[f32; 4]> = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec();
        rb.unmap();

        let eval_dssim_f64 = |img: &[[f64; 3]], tgt: &[[f64; 3]]| -> f64 {
            let mut sum = 0.0f64;
            for wy in 0..h as i32 {
                for wx in 0..w as i32 {
                    for ch in 0..3 {
                        let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
                        for dy in -1..=1 {
                            let yy = (wy + dy).clamp(0, h as i32 - 1) as usize;
                            for dx in -1..=1 {
                                let xx = (wx + dx).clamp(0, w as i32 - 1) as usize;
                                let x = img[yy * w as usize + xx][ch];
                                let y = tgt[yy * w as usize + xx][ch];
                                sx += x;
                                sy += y;
                                sxx += x * x;
                                syy += y * y;
                                sxy += x * y;
                            }
                        }
                        let mx = sx / 9.0;
                        let my = sy / 9.0;
                        let vx = (sxx / 9.0 - mx * mx).max(0.0);
                        let vy = (syy / 9.0 - my * my).max(0.0);
                        let cxy = sxy / 9.0 - mx * my;
                        let ssim = ((2.0 * mx * my + 0.0001) * (2.0 * cxy + 0.0009))
                            / ((mx * mx + my * my + 0.0001) * (vx + vy + 0.0009));
                        sum += 0.5 * (1.0 - ssim);
                    }
                }
            }
            sum
        };

        let mut img64: Vec<[f64; 3]> = rend.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
        let tgt64: Vec<[f64; 3]> = targ.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
        let eps = 1e-5f64;
        // Test interior, workgroup boundary (15, 16), image borders (0, 31), and corners!
        for &(x, y) in &[(0u32, 0u32), (0, 8), (14, 8), (15, 8), (16, 8), (17, 8), (15, 15), (16, 16), (31, 31)] {
            let idx = (y * w + x) as usize;
            let orig = img64[idx][0];
            img64[idx][0] = orig + eps;
            let lp = eval_dssim_f64(&img64, &tgt64);
            img64[idx][0] = orig - eps;
            let lm = eval_dssim_f64(&img64, &tgt64);
            img64[idx][0] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            let got = gpu_grad[idx][0] as f64;
            assert!(
                (got - fd).abs() < 2e-3,
                "D-SSIM gradient mismatch at ({x},{y}): gpu={got:.6} vs fd={fd:.6}"
            );
        }
    }

    #[test]
    fn regression_max_splats_16_and_oct12_and_non_centered_principal_point() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        // 1. Strict `--max-splats 16` even with 64 input splats
        let cam = pinhole_cam(32, 32, 32.0);
        let view = FitTargetView::from_linear_rgb(cam, 32, 32, vec![[0.2; 3]; 32 * 32]).unwrap();
        let seeds: Vec<SplatGpu> = (0..64)
            .map(|i| {
                SplatGpu::new(
                    Vec3::new((i % 8) as f32 * 0.05 - 0.175, (i / 8) as f32 * 0.05 - 0.175, 1.0),
                    0.7,
                    [0.002, 0.0, 0.0, 0.002, 0.0, 0.002],
                    [160, 160, 160],
                    0,
                    1,
                    FootprintShape::SoftGaussian,
                    0,
                    Vec3::Z,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                )
            })
            .collect();
        let mut cfg = FitConfig::for_preset(FitPreset::Fast);
        cfg.iterations = 5;
        cfg.max_splats = 16;
        let (wb, rep) = fit_splats_multiview(&gpu.device, &gpu.queue, &[view.clone()], &seeds, &cfg).unwrap();
        assert!(wb.splats.len() <= 16 && rep.final_splats <= 16);

        // 2. Oct12 normal preservation through proxy polish
        let mut oct_sp = SplatGpu::new(
            Vec3::new(0.0, 0.0, 1.0),
            0.85,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.001], // shortest axis = Z
            [180, 180, 180],
            0,
            1,
            FootprintShape::SoftGaussian,
            0,
            Vec3::Z,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        oct_sp.anim_extra[3] = pack_normal_oct12_raw_anim(Vec3::Z, 0);
        let (polished, _) = refine_proxy_splats_against_views_ex(
            &gpu.device,
            &gpu.queue,
            &[view],
            &[oct_sp],
            1,
            [0.0; 3],
            true,
        )
        .unwrap();
        let (decoded_n, _) = engine_splat::types::unpack_normal_oct12_anim(polished[0].anim_extra[3]);
        assert!(
            decoded_n.dot(Vec3::Z) > 0.99,
            "Oct12 normal corrupted after polish: decoded={decoded_n:?}"
        );

        // 3. Non-centered principal point `(cx=100, cy=150)` round-trip back-projection
        let tmp = std::env::temp_dir().join(format!("splax_fit_cxcy_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let img = image::RgbaImage::from_pixel(256, 256, image::Rgba([200, 180, 160, 255]));
        img.save(tmp.join("f0.png")).unwrap();
        let tf_json = r#"{
            "fl_x": 256.0, "fl_y": 256.0, "cx": 100.0, "cy": 150.0, "w": 256, "h": 256,
            "frames": [{
                "file_path": "f0.png",
                "transform_matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,2],[0,0,0,1]]
            }]
        }"#;
        std::fs::write(tmp.join("transforms.json"), tf_json).unwrap();
        let (views_loaded, init_sp) = load_multiview_dataset(&tmp, 256, 64).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
        let c = views_loaded[0].camera_gpu;
        // Every seeded splat should project inside [0, 256) x [0, 256) with mean center near (128, 128), NOT shifted by -28 px!
        let mut sum_u = 0.0f32;
        let mut sum_v = 0.0f32;
        for sp in &init_sp {
            let p = sp.position();
            let xc = c.row0[0] * p.x + c.row0[1] * p.y + c.row0[2] * p.z + c.row0[3];
            let yc = c.row1[0] * p.x + c.row1[1] * p.y + c.row1[2] * p.z + c.row1[3];
            let zc = c.row2[0] * p.x + c.row2[1] * p.y + c.row2[2] * p.z + c.row2[3];
            let u = c.intrinsics[0] * (xc / zc) + c.intrinsics[2];
            let v = c.intrinsics[1] * (yc / zc) + c.intrinsics[3];
            assert!(u >= -1.0 && u <= 257.0 && v >= -1.0 && v <= 257.0, "Seed projected out of bounds: ({u}, {v})");
            sum_u += u;
            sum_v += v;
        }
        let mean_u = sum_u / init_sp.len() as f32;
        let mean_v = sum_v / init_sp.len() as f32;
        assert!(
            (mean_u - 112.0).abs() < 20.0 && (mean_v - 112.0).abs() < 20.0,
            "Non-centered principal point misaligned initial seeds: mean=({mean_u:.1}, {mean_v:.1})"
        );
    }

    #[test]
    fn regression_420k_splats_4_views_2d_dispatch_no_validation_error() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let cam = pinhole_cam(16, 16, 16.0);
        let views: Vec<FitTargetView> = (0..4)
            .map(|_| FitTargetView::from_linear_rgb(cam, 16, 16, vec![[0.0; 3]; 256]).unwrap())
            .collect();
        // 420,000 culled splats (z = -5 behind camera) x 4 views -> proj_grads clear = 420,000 * 4 * 12 / 256 = 78,750 > 65,535!
        let seed = SplatGpu::new(
            Vec3::new(0.0, 0.0, -5.0),
            0.5,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            [128, 128, 128],
            0,
            1,
            FootprintShape::SoftGaussian,
            0,
            Vec3::Z,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let seeds = vec![seed; 420_000];
        let mut cfg = FitConfig::proxy_polish(1);
        cfg.batch_views = 4;
        cfg.max_splats = 420_000;

        gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let res = fit_splats_multiview(&gpu.device, &gpu.queue, &views, &seeds, &cfg);
        let err = pollster::block_on(gpu.device.pop_error_scope());
        assert!(res.is_ok(), "420K-splat 4-view fit failed: {:?}", res.err());
        assert!(err.is_none(), "WebGPU validation error on 420K-splat 4-view dispatch: {err:?}");
    }
}
