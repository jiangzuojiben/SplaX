//! `engine-fit` — Pure-Rust + WebGPU Differentiable 3D Gaussian Splatting Optimizer
//! inspired by InstantGS (`arXiv:2612.29510`, Kim & Won, SNU 2026).
//!
//! Architectural Guarantees (L2 Crate):
//! - Zero Python / LibTorch / CUDA / C++ FFI dependencies (100% portable WebGPU Core WGSL!).
//! - Zero per-step CPU-GPU readback inside the training loop: batches multi-view forward projection,
//!   closed-form `16x8` scanline ellipse-tile walk, `3x3` fused `L1 + L2 + D-SSIM` image-space loss
//!   gradients, division-free segmented reverse tile walk, and in-kernel Sparse AdamW (`f16x2` moments)
//!   directly on the GPU!
//! - Strictly excluded from all 3 shipping game players (`splax-player`, `splax-player-web`, `splax-player-mobile`).

use bytemuck::{Pod, Zeroable};
use engine_core::camera::OrbitCamera;
use engine_splat::prune_refine::{StructureTensorMap, select_top_k_indices_f32};
use engine_splat::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, compute_bounds, unpack_kind_footprint_mat,
    unpack_rgb_ramp,
};
use glam::{Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;
use wgpu::util::DeviceExt;

const FIT_TILE_W: u32 = 16;
const FIT_TILE_H: u32 = 8;
const MAX_TILE_SPLATS: u32 = 256;
const MAX_SEGMENTS: u32 = 8;
const PROJ_GRAD_STRIDE: u32 = 10;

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
    /// Run InstantGS Fisher pruning + probe-error selective splitting every `densify_interval` steps (`0` = fixed topology polish).
    pub densify_interval: u32,
    /// Freeze positions & rotations (`lr_pos = lr_rot = 0`) when polishing already-placed proxy splats if desired.
    pub enable_density_control: bool,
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
        let r1 = -view.row(1); // Y-down pixel coordinates
        let r2 = -view.row(2); // +Z forward depth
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

fn train_to_splat_gpu(ts: &TrainSplat, template: Option<&SplatGpu>) -> SplatGpu {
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
    // Shortest local axis is the natural surface normal
    let min_axis = if s.x <= s.y && s.x <= s.z {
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
            0.0,
            0.0,
            0.0,
        );
        if mat_slot > 0 {
            out.cov1_kind[3] =
                engine_splat::types::pack_kind_footprint_mat(kind_id, fp, seed, mat_slot);
        }
        out
    } else {
        SplatGpu::new(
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
        )
    }
}

struct FitGpuPipelines {
    fwd_bgl: wgpu::BindGroupLayout,
    loss_bgl: wgpu::BindGroupLayout,
    bwd_bgl: wgpu::BindGroupLayout,
    adam_bgl: wgpu::BindGroupLayout,
    clear_tiles_pipe: wgpu::ComputePipeline,
    proj_bin_pipe: wgpu::ComputePipeline,
    sort_fwd_pipe: wgpu::ComputePipeline,
    loss_pipe: wgpu::ComputePipeline,
    clear_grads_pipe: wgpu::ComputePipeline,
    tile_bwd_pipe: wgpu::ComputePipeline,
    adam_pipe: wgpu::ComputePipeline,
}

impl FitGpuPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let fwd_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fit_forward_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fit_forward.wgsl").into()),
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

        // 7/8 Storage Buffers
        let fwd_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_fwd_bgl"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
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
        // 7/8 Storage Buffers
        let bwd_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_bwd_bgl"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, true),
                storage(5, true),
                storage(6, true),
                storage(7, false),
            ],
        });
        // 5/8 Storage Buffers
        let adam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fit_adam_bgl"),
            entries: &[
                uniform(0),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
                storage(5, false),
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

        Self {
            clear_tiles_pipe: make("fit_fwd_l", &fwd_bgl, &fwd_mod, "cs_clear_tiles"),
            proj_bin_pipe: make("fit_fwd_l", &fwd_bgl, &fwd_mod, "cs_project_and_bin"),
            sort_fwd_pipe: make("fit_fwd_l", &fwd_bgl, &fwd_mod, "cs_sort_and_forward_tile"),
            loss_pipe: make("fit_loss_l", &loss_bgl, &loss_mod, "cs_loss_dssim3x3_grad"),
            clear_grads_pipe: make("fit_bwd_l", &bwd_bgl, &bwd_mod, "cs_clear_proj_grads"),
            tile_bwd_pipe: make("fit_bwd_l", &bwd_bgl, &bwd_mod, "cs_tile_backward"),
            adam_pipe: make("fit_adam_l", &adam_bgl, &adam_mod, "cs_fused_sparse_adamw"),
            fwd_bgl,
            loss_bgl,
            bwd_bgl,
            adam_bgl,
        }
    }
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
    let tx = w.div_ceil(FIT_TILE_W);
    let ty = h.div_ceil(FIT_TILE_H);
    let num_tiles = tx * ty;
    let px_count = (w * h) as usize;

    let step_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_step_u"),
        size: std::mem::size_of::<FitStepUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let proj_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_proj"),
        size: (num_splats as u64) * 64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let tile_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_tile_counts"),
        size: ((num_tiles as u64) * 4).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let tile_entries_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_tile_entries"),
        size: ((num_tiles as u64) * (MAX_TILE_SPLATS as u64) * 8).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let checkpoints_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_checkpoints"),
        size: ((px_count as u64) * (MAX_SEGMENTS as u64) * 16).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let rend_bytes = ((px_count as u64) * 16).max(16);
    let rendered_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_rendered"),
        size: rend_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("eval_rb"),
        size: rend_bytes * (views.len() as u64),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let fwd_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("eval_fwd_bg"),
        layout: &pipes.fwd_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: cameras_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: splats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: proj_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: tile_counts_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: tile_entries_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: checkpoints_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: rendered_buf.as_entire_binding() },
        ],
    });

    // Pipeline all V evaluations back-to-back into `rb_buf` and poll ONCE!
    for (vi, _) in views.iter().enumerate() {
        let su = FitStepUniform {
            dims: [w, h, tx, ty],
            counts: [num_splats, 1, num_tiles, 1],
            view_indices: [vi as u32, 0, 0, 0],
            bg_rgb: [bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0 / 255.0],
            lrs_a: [0.0; 4],
            lrs_b: [0.0; 4],
            loss_reg: [0.0; 4],
        };
        queue.write_buffer(&step_u_buf, 0, bytemuck::bytes_of(&su));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cpass = enc.begin_compute_pass(&Default::default());
            cpass.set_bind_group(0, &fwd_bg, &[]);
            cpass.set_pipeline(&pipes.clear_tiles_pipe);
            cpass.dispatch_workgroups(num_tiles.div_ceil(256), 1, 1);
            cpass.set_pipeline(&pipes.proj_bin_pipe);
            cpass.dispatch_workgroups(num_splats.div_ceil(256), 1, 1);
            cpass.set_pipeline(&pipes.sort_fwd_pipe);
            cpass.dispatch_workgroups(num_tiles, 1, 1);
        }
        enc.copy_buffer_to_buffer(&rendered_buf, 0, &rb_buf, (vi as u64) * rend_bytes, rend_bytes);
        queue.submit(Some(enc.finish()));
    }

    let slice = rb_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let range = slice.get_mapped_range();
    let mapped: &[f32] = bytemuck::cast_slice(&range);

    let mut mse_sum = 0.0f64;
    let mut total_ch = 0u64;
    for (vi, view) in views.iter().enumerate() {
        let base_f = vi * px_count * 4;
        for (pi, targ) in view.linear_rgb.iter().enumerate() {
            let r = mapped[base_f + pi * 4].clamp(0.0, 1.0);
            let g = mapped[base_f + pi * 4 + 1].clamp(0.0, 1.0);
            let b = mapped[base_f + pi * 4 + 2].clamp(0.0, 1.0);
            let dr = (r - targ[0]) as f64;
            let dg = (g - targ[1]) as f64;
            let db = (b - targ[2]) as f64;
            mse_sum += dr * dr + dg * dg + db * db;
            total_ch += 3;
        }
    }
    drop(range);
    rb_buf.unmap();
    let mse = (mse_sum / (total_ch.max(1) as f64)).max(1e-10);
    (-10.0 * mse.log10()) as f32
}

/// InstantGS Fisher Pruning + Probe-Error Selective Child Splitting + 3D Morton Re-ordering!
fn apply_instantgs_density_control(
    splats: &mut Vec<TrainSplat>,
    moments_f32: &mut Vec<[f32; 32]>,
    max_splats: usize,
) {
    if splats.len() <= 8 {
        return;
    }

    // 1. Prune near-transparent floaters (`opacity < 0.015`) and Fisher low-evidence splats when over 90% budget
    let mut keep_scores = Vec::with_capacity(splats.len());
    for sp in splats.iter() {
        let logit = sp.pos_logit_op[3].clamp(-12.0, 12.0);
        let op = 1.0 / (1.0 + (-logit).exp());
        if op < 0.015 || !sp.pos_logit_op[0].is_finite() {
            keep_scores.push(-1.0);
        } else {
            // InstantGS Fisher removal error proxy: `0.5 * v_op / (1 - op)^2 + op^2`
            let fisher_v = sp.log_scale_pad[3].max(0.0);
            let denom = (1.0 - op).max(0.05);
            let score = 0.5 * fisher_v / (denom * denom) + 0.05 * op * op;
            keep_scores.push(score);
        }
    }

    let valid_count = keep_scores.iter().filter(|&&s| s >= 0.0).count().max(8);
    let prune_cap = valid_count.min((max_splats * 9) / 10).max(8);
    let keep_idx = select_top_k_indices_f32(&keep_scores, prune_cap.min(splats.len()));

    let mut next_splats = Vec::with_capacity(keep_idx.len() + keep_idx.len() / 5);
    let mut next_moments = Vec::with_capacity(keep_idx.len() + keep_idx.len() / 5);
    for &i in &keep_idx {
        if keep_scores[i] >= 0.0 || next_splats.len() < 8 {
            next_splats.push(splats[i]);
            next_moments.push(moments_f32[i]);
        }
    }

    // 2. Selective Child Split on top 10% probe-error oversized Gaussians (up to `max_splats`)
    if next_splats.len() + 2 <= max_splats {
        let probe_scores: Vec<f32> = next_splats
            .iter()
            .map(|sp| {
                let max_ls = sp.log_scale_pad[0]
                    .max(sp.log_scale_pad[1])
                    .max(sp.log_scale_pad[2]);
                // Only split splats that are both high-error and larger than fine minimum scale (`exp(-5.0) ~ 0.0067`)
                if max_ls > -5.0 && sp.rgb_probe[3] > 1e-6 {
                    sp.rgb_probe[3]
                } else {
                    0.0
                }
            })
            .collect();
        let split_budget = (next_splats.len() / 10)
            .min(max_splats.saturating_sub(next_splats.len()))
            .max(1);
        let split_candidates = select_top_k_indices_f32(&probe_scores, split_budget);
        for idx in split_candidates {
            if probe_scores[idx] <= 1e-6 || next_splats.len() >= max_splats {
                continue;
            }
            let parent = next_splats[idx];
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
            let (axis, half_step) = if sx >= sy && sx >= sz {
                (rot.x_axis, 0.45 * sx)
            } else if sy >= sz {
                (rot.y_axis, 0.45 * sy)
            } else {
                (rot.z_axis, 0.45 * sz)
            };
            let shrink = 0.62f32.ln();
            let child_ls = [
                (parent.log_scale_pad[0] + shrink).max(-7.5),
                (parent.log_scale_pad[1] + shrink).max(-7.5),
                (parent.log_scale_pad[2] + shrink).max(-7.5),
                0.0,
            ];
            let p0 = Vec3::new(
                parent.pos_logit_op[0],
                parent.pos_logit_op[1],
                parent.pos_logit_op[2],
            );
            let p_a = p0 - axis * half_step;
            let p_b = p0 + axis * half_step;
            next_splats[idx] = TrainSplat {
                pos_logit_op: [p_a.x, p_a.y, p_a.z, parent.pos_logit_op[3]],
                log_scale_pad: child_ls,
                rot_quat: parent.rot_quat,
                rgb_probe: [parent.rgb_probe[0], parent.rgb_probe[1], parent.rgb_probe[2], 0.0],
            };
            next_moments[idx] = [0.0f32; 32];
            next_splats.push(TrainSplat {
                pos_logit_op: [p_b.x, p_b.y, p_b.z, parent.pos_logit_op[3]],
                log_scale_pad: child_ls,
                rot_quat: parent.rot_quat,
                rgb_probe: [parent.rgb_probe[0], parent.rgb_probe[1], parent.rgb_probe[2], 0.0],
            });
            next_moments.push([0.0f32; 32]);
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
    let max_splats = cfg.max_splats.max(init_splats.len()).max(16);

    let cams_gpu: Vec<FitCameraGpu> = views.iter().map(|v| v.camera_gpu).collect();
    let cameras_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fit_cameras_buf"),
        contents: bytemuck::cast_slice(&cams_gpu),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let mut target_atlas_vec: Vec<[f32; 4]> =
        Vec::with_capacity(views.len() * (view_w as usize) * (view_h as usize));
    for v in views {
        for &rgb in &v.linear_rgb {
            target_atlas_vec.push([rgb[0], rgb[1], rgb[2], 1.0]);
        }
    }
    let target_atlas_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fit_target_atlas"),
        contents: bytemuck::cast_slice(&target_atlas_vec),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let mut train_splats: Vec<TrainSplat> = init_splats.iter().map(splat_gpu_to_train).collect();
    let mut moments_cpu: Vec<[f32; 32]> = vec![[0.0f32; 32]; train_splats.len()];
    let initial_splats = train_splats.len();

    let batch_v = cfg.batch_views.clamp(1, 4).min(views.len()) as u32;
    let tiles_x = view_w.div_ceil(FIT_TILE_W);
    let tiles_y = view_h.div_ceil(FIT_TILE_H);
    let total_tiles = batch_v * tiles_x * tiles_y;
    let batch_pixels = batch_v * view_w * view_h;

    let alloc_cap = max_splats as u64;
    let splats_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_train_splats"),
        size: alloc_cap * std::mem::size_of::<TrainSplat>() as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let moments_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_adam_moments"),
        size: alloc_cap * 128,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    queue.write_buffer(&splats_buf, 0, bytemuck::cast_slice(&train_splats));
    queue.write_buffer(&moments_buf, 0, bytemuck::cast_slice(&moments_cpu));

    let initial_psnr_db = evaluate_multiview_psnr(
        device,
        queue,
        &pipes,
        &cameras_buf,
        &splats_buf,
        train_splats.len() as u32,
        views,
        cfg.bg_rgb,
    );

    let proj_cap = alloc_cap * (batch_v as u64);
    let proj_splats_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_proj_splats"),
        size: (proj_cap * 64).max(64),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let proj_grads_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_proj_grads"),
        size: (proj_cap * (PROJ_GRAD_STRIDE as u64) * 4).max(64),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let tile_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_tile_counts"),
        size: ((total_tiles as u64) * 4).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let tile_entries_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_tile_entries"),
        size: ((total_tiles as u64) * (MAX_TILE_SPLATS as u64) * 8).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let checkpoints_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_checkpoints"),
        size: ((batch_pixels as u64) * (MAX_SEGMENTS as u64) * 16).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let rendered_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_rendered_rgb"),
        size: ((batch_pixels as u64) * 16).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let dl_dimg_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_dl_dimg"),
        size: ((batch_pixels as u64) * 16).max(16),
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

    let fwd_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fit_fwd_bg"),
        layout: &pipes.fwd_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: cameras_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: splats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: proj_splats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: tile_counts_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: tile_entries_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: checkpoints_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: rendered_buf.as_entire_binding() },
        ],
    });
    let loss_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fit_loss_bg"),
        layout: &pipes.loss_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: loss_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: rendered_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: target_atlas_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: dl_dimg_buf.as_entire_binding() },
        ],
    });
    let bwd_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fit_bwd_bg"),
        layout: &pipes.bwd_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: cameras_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: proj_splats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: tile_counts_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: tile_entries_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: checkpoints_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: dl_dimg_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: proj_grads_buf.as_entire_binding() },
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
        ],
    });

    let total_iters = cfg.iterations.max(1);
    let mut cur_n = train_splats.len() as u32;

    // Asynchronous GPU Optimization Loop (ZERO CPU-GPU sync inside the loop except optional density control epochs!)
    for step in 0..total_iters {
        let progress = (step as f32) / (total_iters.max(1) as f32);
        // Log-linear exponential decay on position LR
        let lr_pos = cfg.lr_pos_init
            * (cfg.lr_pos_final.max(1e-6) / cfg.lr_pos_init.max(1e-6)).powf(progress);

        let mut v_idx = [0u32; 4];
        for b in 0..(batch_v as usize) {
            v_idx[b] = ((step as usize * (batch_v as usize) + b) % views.len()) as u32;
        }

        let su = FitStepUniform {
            dims: [view_w, view_h, tiles_x, tiles_y],
            counts: [cur_n, batch_v, total_tiles, step + 1],
            view_indices: v_idx,
            bg_rgb: [cfg.bg_rgb[0], cfg.bg_rgb[1], cfg.bg_rgb[2], 1.0 / 255.0],
            lrs_a: [lr_pos, cfg.lr_logit_op, cfg.lr_log_scale, cfg.lr_rot],
            lrs_b: [cfg.lr_rgb, 0.9, 0.999, 1e-8],
            loss_reg: [cfg.lambda_dssim, cfg.lambda_l2, cfg.reg_scale, cfg.reg_entropy],
        };
        let lu = FitLossUniform {
            dims: [view_w, view_h, batch_v, 0],
            view_indices: v_idx,
            // Keep per-pixel loss gradients O(1) for resolution-invariant `i32` fixed-point accumulation;
            // `fit_adam.wgsl` applies `1 / (3 * batch_pixels)` normalization after converting back to `f32`.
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
            // 1. Forward projection + 16x8 scanline tile walk + shared-mem bitonic sort + checkpoint raster
            cpass.set_bind_group(0, &fwd_bg, &[]);
            cpass.set_pipeline(&pipes.clear_tiles_pipe);
            cpass.dispatch_workgroups(total_tiles.div_ceil(256), 1, 1);
            cpass.set_pipeline(&pipes.proj_bin_pipe);
            cpass.dispatch_workgroups((cur_n * batch_v).div_ceil(256), 1, 1);
            cpass.set_pipeline(&pipes.sort_fwd_pipe);
            cpass.dispatch_workgroups(total_tiles, 1, 1);

            // 2. Direct image-space L1 + L2 + 3x3 D-SSIM loss gradient
            cpass.set_bind_group(0, &loss_bg, &[]);
            cpass.set_pipeline(&pipes.loss_pipe);
            cpass.dispatch_workgroups(view_w.div_ceil(16), view_h.div_ceil(16), batch_v);

            // 3. Division-free segmented reverse tile walk
            cpass.set_bind_group(0, &bwd_bg, &[]);
            cpass.set_pipeline(&pipes.clear_grads_pipe);
            cpass.dispatch_workgroups((cur_n * batch_v * PROJ_GRAD_STRIDE).div_ceil(256), 1, 1);
            cpass.set_pipeline(&pipes.tile_bwd_pipe);
            cpass.dispatch_workgroups(total_tiles, 1, 1);

            // 4. Fused 2D->3D EWA chain rule + Sparse AdamW (`f16x2` moments)
            cpass.set_bind_group(0, &adam_bg, &[]);
            cpass.set_pipeline(&pipes.adam_pipe);
            cpass.dispatch_workgroups(cur_n.div_ceil(256), 1, 1);
        }
        queue.submit(Some(enc.finish()));
        if (step + 1) % 16 == 0 {
            // Non-blocking driver queue maintenance (zero CPU stall, recycles DX12 command allocators!)
            device.poll(wgpu::Maintain::Poll);
        }

        // Optional InstantGS Density Control (Fisher prune + probe split + 3D Morton resort)
        if cfg.enable_density_control
            && cfg.densify_interval > 0
            && (step + 1) % cfg.densify_interval == 0
            && (step + 1 + cfg.densify_interval / 2) < total_iters
        {
            let sp_bytes = (cur_n as u64) * std::mem::size_of::<TrainSplat>() as u64;
            let mom_bytes = (cur_n as u64) * 128;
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
            let mut copy_enc = device.create_command_encoder(&Default::default());
            copy_enc.copy_buffer_to_buffer(&splats_buf, 0, &rb_sp, 0, sp_bytes);
            copy_enc.copy_buffer_to_buffer(&moments_buf, 0, &rb_mom, 0, mom_bytes);
            queue.submit(Some(copy_enc.finish()));
            let s1 = rb_sp.slice(..);
            let s2 = rb_mom.slice(..);
            s1.map_async(wgpu::MapMode::Read, |_| {});
            s2.map_async(wgpu::MapMode::Read, |_| {});
            device.poll(wgpu::Maintain::Wait);
            train_splats = bytemuck::cast_slice(&s1.get_mapped_range()).to_vec();
            moments_cpu = bytemuck::cast_slice(&s2.get_mapped_range()).to_vec();
            rb_sp.unmap();
            rb_mom.unmap();

            apply_instantgs_density_control(&mut train_splats, &mut moments_cpu, max_splats);
            cur_n = train_splats.len() as u32;
            queue.write_buffer(&splats_buf, 0, bytemuck::cast_slice(&train_splats));
            queue.write_buffer(&moments_buf, 0, bytemuck::cast_slice(&moments_cpu));
        }
    }

    // Final readback of optimized splats (`1` readback after all iterations complete!)
    let final_bytes = (cur_n as u64) * std::mem::size_of::<TrainSplat>() as u64;
    let final_rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fit_final_rb"),
        size: final_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc_out = device.create_command_encoder(&Default::default());
    enc_out.copy_buffer_to_buffer(&splats_buf, 0, &final_rb, 0, final_bytes);
    queue.submit(Some(enc_out.finish()));
    let f_slice = final_rb.slice(..);
    f_slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let final_train: Vec<TrainSplat> = bytemuck::cast_slice(&f_slice.get_mapped_range()).to_vec();
    final_rb.unmap();

    let final_psnr_db = evaluate_multiview_psnr(
        device,
        queue,
        &pipes,
        &cameras_buf,
        &splats_buf,
        cur_n,
        views,
        cfg.bg_rgb,
    );

    let preserve_templates = !cfg.enable_density_control && final_train.len() == init_splats.len();
    let out_splats: Vec<SplatGpu> = final_train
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
                    init_splats.get(i)
                } else {
                    None
                },
            )
        })
        .collect();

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
    };
    Ok((WorldBuffer::from_splats("reconstructed_3dgs", out_splats), report))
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
    let mut cfg = FitConfig::proxy_polish(iters);
    cfg.bg_rgb = bg_rgb;
    let (wb, rep) = fit_splats_multiview(device, queue, views, proxy_splats, &cfg)?;
    Ok((wb.splats, rep))
}

/// Render `splats` from `views` using the differentiable `16x8` tile forward kernel (handy for
/// generating multi-view ground-truth targets from high-detail source splats before HLOD/SPXL proxy polish!).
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
    let tx = w.div_ceil(FIT_TILE_W);
    let ty = h.div_ceil(FIT_TILE_H);
    let num_tiles = tx * ty;
    let px_count = (w * h) as usize;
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
    let step_u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ref_step_u"),
        size: std::mem::size_of::<FitStepUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let proj_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ref_proj"),
        size: (num_splats as u64) * 64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let tile_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ref_tile_counts"),
        size: ((num_tiles as u64) * 4).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let tile_entries_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ref_tile_entries"),
        size: ((num_tiles as u64) * (MAX_TILE_SPLATS as u64) * 8).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let checkpoints_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ref_checkpoints"),
        size: ((px_count as u64) * (MAX_SEGMENTS as u64) * 16).max(16),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let rend_bytes = ((px_count as u64) * 16).max(16);
    let rendered_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ref_rendered"),
        size: rend_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ref_rb"),
        size: rend_bytes * (cameras.len() as u64),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let fwd_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ref_fwd_bg"),
        layout: &pipes.fwd_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: step_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: cameras_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: splats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: proj_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: tile_counts_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: tile_entries_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: checkpoints_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: rendered_buf.as_entire_binding() },
        ],
    });

    for vi in 0..cameras.len() {
        let su = FitStepUniform {
            dims: [w, h, tx, ty],
            counts: [num_splats, 1, num_tiles, 1],
            view_indices: [vi as u32, 0, 0, 0],
            bg_rgb: [bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0 / 255.0],
            lrs_a: [0.0; 4],
            lrs_b: [0.0; 4],
            loss_reg: [0.0; 4],
        };
        queue.write_buffer(&step_u_buf, 0, bytemuck::bytes_of(&su));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cpass = enc.begin_compute_pass(&Default::default());
            cpass.set_bind_group(0, &fwd_bg, &[]);
            cpass.set_pipeline(&pipes.clear_tiles_pipe);
            cpass.dispatch_workgroups(num_tiles.div_ceil(256), 1, 1);
            cpass.set_pipeline(&pipes.proj_bin_pipe);
            cpass.dispatch_workgroups(num_splats.div_ceil(256), 1, 1);
            cpass.set_pipeline(&pipes.sort_fwd_pipe);
            cpass.dispatch_workgroups(num_tiles, 1, 1);
        }
        enc.copy_buffer_to_buffer(&rendered_buf, 0, &rb_buf, (vi as u64) * rend_bytes, rend_bytes);
        queue.submit(Some(enc.finish()));
    }

    let slice = rb_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::Maintain::Wait);
    let range = slice.get_mapped_range();
    let mapped: &[f32] = bytemuck::cast_slice(&range);
    let mut out = Vec::with_capacity(cameras.len());
    for (vi, &cam_gpu) in cams_gpu.iter().enumerate() {
        let base_f = vi * px_count * 4;
        let mut lin = Vec::with_capacity(px_count);
        for pi in 0..px_count {
            lin.push([
                mapped[base_f + pi * 4].clamp(0.0, 1.0),
                mapped[base_f + pi * 4 + 1].clamp(0.0, 1.0),
                mapped[base_f + pi * 4 + 2].clamp(0.0, 1.0),
            ]);
        }
        out.push(FitTargetView {
            width: w,
            height: h,
            linear_rgb: lin,
            camera_gpu: cam_gpu,
        });
    }
    drop(range);
    rb_buf.unmap();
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
    let mut rgba_first_views: Vec<(image::RgbaImage, Mat4, f32, f32)> = Vec::new();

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
        let cx = tf
            .cx
            .map(|c| c * sx)
            .unwrap_or(common_w as f32 * 0.5);
        let cy = tf
            .cy
            .map(|c| c * sy)
            .unwrap_or(common_h as f32 * 0.5);

        // JSON `transform_matrix` is row-major `[[r00, r01, r02, tx], ...]` -> transpose to column-major `Mat4`!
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
            rgba_first_views.push((rgba, c2w, fx, fy));
        }
        views.push(FitTargetView {
            width: common_w,
            height: common_h,
            linear_rgb,
            camera_gpu: cam_gpu,
        });
    }

    // Estimate focal convergence center & radius from camera ring, and seed frequency-adaptive initial splats
    // via 2D Structure-Tensor importance back-projection (InstantGS Section 3.3)!
    let mean_eye = cam_centers.iter().copied().sum::<Vec3>() / (cam_centers.len() as f32);
    // Intersect look rays `-c2w.col(2)` toward scene center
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

    let target_init = init_count_hint.clamp(256, 32_768);
    let per_view_budget = (target_init / rgba_first_views.len().max(1)).max(64);
    let mut init_splats = Vec::with_capacity(target_init);

    for (vi, (rgba, c2w, fx, fy)) in rgba_first_views.iter().enumerate() {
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
                // Structure-tensor local wavelength sizing: high-frequency edges get tighter initial sigma!
                let freq_shrink = (1.0 / (1.0 + 3.5 * energy)).clamp(0.35, 1.0);
                let jitter = ((((x * 73 + y * 151 + vi as u32 * 31) % 17) as f32 - 8.0) / 8.0)
                    * (avg_cam_dist * 0.08);
                let z = (base_depth + jitter).max(0.15);
                let dx = (x as f32 + 0.5 - common_w as f32 * 0.5) * z / fx.max(1.0);
                let dy = -(y as f32 + 0.5 - common_h as f32 * 0.5) * z / fy.max(1.0);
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

    #[test]
    fn gpu_differentiable_3dgs_fit_improves_multiview_psnr_with_zero_loop_sync() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };

        // Ground-truth 3D Gaussian object (colorful multi-part sculpture)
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

        // Perturbed + wrong-color + wrong-scale + wrong-opacity initialization (+ bogus floater!)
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
        // Add an off-center distractor floater that density control / opacity decay should suppress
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
            "256x256 512-splat FitPreset::Fast: {:.2}->{:.2} dB ({:+.2} dB) in {:.1}ms ({} -> {} splats)",
            rep.initial_psnr_db,
            rep.final_psnr_db,
            rep.psnr_gain_db,
            rep.elapsed_ms,
            rep.initial_splats,
            rep.final_splats
        );
        assert!(
            rep.psnr_gain_db > 6.0 && rep.final_psnr_db > 28.0,
            "256x256 high-res fit must converge cleanly without i32 overflow or f16 Adam underflow: initial={:.2} -> final={:.2} dB ({:+.2} dB)",
            rep.initial_psnr_db,
            rep.final_psnr_db,
            rep.psnr_gain_db
        );
    }
}
