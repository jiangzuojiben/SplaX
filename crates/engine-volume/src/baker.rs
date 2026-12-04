//! Built-in Procedural `.cvol` Baker (Smoke Plume, Cumulus Cloud, Explosion Fireball, Toxic Mist)
//! & External Dense JSON/Grid Converter.

use crate::brick::{DenseVolumeGrid, compile_dense_to_sparse_frame};
use crate::format::{VolumeAsset, VolumeMipLevel};
use crate::query::fbm3_animated;
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VolumePresetKind {
    #[default]
    SmokePlume,
    CumulusCloud,
    ExplosionFireball,
    ToxicMist,
}

impl VolumePresetKind {
    pub const ALL: [VolumePresetKind; 4] = [
        VolumePresetKind::SmokePlume,
        VolumePresetKind::CumulusCloud,
        VolumePresetKind::ExplosionFireball,
        VolumePresetKind::ToxicMist,
    ];

    pub fn label(self) -> &'static str {
        match self {
            VolumePresetKind::SmokePlume => "Smoke Plume",
            VolumePresetKind::CumulusCloud => "Cumulus Cloud",
            VolumePresetKind::ExplosionFireball => "Explosion Fireball",
            VolumePresetKind::ToxicMist => "Toxic Mist",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "smoke" | "smoke_plume" => Some(Self::SmokePlume),
            "cloud" | "cumulus" | "cumulus_cloud" => Some(Self::CumulusCloud),
            "fire" | "explosion" | "explosion_fireball" | "fireball" => {
                Some(Self::ExplosionFireball)
            }
            "toxic" | "toxic_mist" | "poison" => Some(Self::ToxicMist),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VolumeBakeConfig {
    pub name: String,
    pub preset: VolumePresetKind,
    pub resolution: u32,
    pub frames: u32,
    pub frame_rate: f32,
    pub empty_threshold: f32,
    pub generate_mip1: bool,
}

impl Default for VolumeBakeConfig {
    fn default() -> Self {
        Self {
            name: "SmokePlume".into(),
            preset: VolumePresetKind::SmokePlume,
            resolution: 32,
            frames: 8,
            frame_rate: 12.0,
            empty_threshold: 0.02,
            generate_mip1: true,
        }
    }
}

/// Bake a multi-frame, multi-mip `.cvol` sparse brick `VolumeAsset` from a procedural preset.
pub fn bake_preset_volume(cfg: &VolumeBakeConfig) -> VolumeAsset {
    let res = cfg.resolution.clamp(8, 128);
    let frame_count = cfg.frames.clamp(1, 64);
    let with_temp = matches!(cfg.preset, VolumePresetKind::ExplosionFireball);

    let mut mip0_frames = Vec::with_capacity(frame_count as usize);
    let mut mip1_frames = Vec::with_capacity(frame_count as usize);
    let mut global_min = Vec3::splat(0.5);
    let mut global_max = Vec3::splat(-0.5);

    for f_idx in 0..frame_count {
        let phase = (f_idx as f32) / (frame_count as f32);
        let mut dense = DenseVolumeGrid::new([res, res, res], with_temp);
        for z in 0..res {
            for y in 0..res {
                for x in 0..res {
                    let p = Vec3::new(
                        (x as f32 + 0.5) / res as f32 - 0.5,
                        (y as f32 + 0.5) / res as f32 - 0.5,
                        (z as f32 + 0.5) / res as f32 - 0.5,
                    );
                    let (d, t) = eval_preset_voxel(cfg.preset, p, phase);
                    let i = dense.idx(x, y, z);
                    dense.density[i] = d;
                    if let Some(ref mut temp_buf) = dense.temperature {
                        temp_buf[i] = t;
                    }
                }
            }
        }
        let sp0 = compile_dense_to_sparse_frame(&dense, cfg.empty_threshold);
        if sp0.brick_count > 0 {
            global_min = global_min.min(Vec3::from(sp0.bounds_min));
            global_max = global_max.max(Vec3::from(sp0.bounds_max));
        }
        if cfg.generate_mip1 && res >= 16 {
            let half = dense.downsample_half();
            let sp1 = compile_dense_to_sparse_frame(&half, cfg.empty_threshold);
            mip1_frames.push(sp1);
        }
        mip0_frames.push(sp0);
    }

    if global_min.x > global_max.x {
        global_min = Vec3::splat(-0.5);
        global_max = Vec3::splat(0.5);
    }

    let mut mips = vec![VolumeMipLevel {
        voxel_size: 1.0 / res as f32,
        frames: mip0_frames,
    }];
    if !mip1_frames.is_empty() {
        mips.push(VolumeMipLevel {
            voxel_size: 2.0 / res as f32,
            frames: mip1_frames,
        });
    }

    VolumeAsset {
        name: cfg.name.clone(),
        frame_rate: cfg.frame_rate,
        bounds_min: global_min.to_array(),
        bounds_max: global_max.to_array(),
        mips,
    }
}

fn eval_preset_voxel(preset: VolumePresetKind, p: Vec3, phase: f32) -> (f32, f32) {
    // Periodic time angle for seamless looping animation
    let ang = phase * std::f32::consts::TAU;
    let drift = Vec3::new(ang.cos() * 0.22, -phase * 1.4, ang.sin() * 0.22);
    match preset {
        VolumePresetKind::SmokePlume => {
            // Rising billowing smoke column widening upward
            let h = (p.y + 0.5).clamp(0.0, 1.0);
            let col_r = 0.14 + 0.28 * h.powf(0.75);
            let sway = Vec3::new((h * 4.5 + ang).sin() * 0.06, 0.0, (h * 3.8 + ang).cos() * 0.05);
            let radial = Vec3::new(p.x - sway.x, 0.0, p.z - sway.z).length();
            let base_shape = (1.0 - radial / col_r).clamp(0.0, 1.0)
                * smoothstep(0.0, 0.12, h)
                * smoothstep(1.0, 0.72, h);
            let n = fbm3_animated(p * 4.2 + drift, 4);
            let d = (base_shape * (0.55 + 0.95 * n) - 0.14).clamp(0.0, 1.0);
            (d, 0.0)
        }
        VolumePresetKind::CumulusCloud => {
            // Fluffy multi-lobed cumulus cloud with flat bottom and billowy crown
            let lobes = [
                (Vec3::new(0.0, 0.02, 0.0), Vec3::new(0.30, 0.24, 0.24)),
                (Vec3::new(-0.22, -0.05, 0.04), Vec3::new(0.22, 0.18, 0.20)),
                (Vec3::new(0.24, -0.04, -0.03), Vec3::new(0.22, 0.19, 0.20)),
                (Vec3::new(0.04, 0.14, 0.02), Vec3::new(0.21, 0.18, 0.19)),
            ];
            let mut shape = 0.0f32;
            for (c, r) in lobes {
                let q = (p - c) / r;
                shape = shape.max((1.0 - q.length()).clamp(0.0, 1.0));
            }
            let flat_bottom = smoothstep(-0.26, -0.10, p.y);
            let n = fbm3_animated(p * 5.0 + Vec3::new(ang.cos() * 0.15, 0.0, ang.sin() * 0.15), 4);
            let d = (shape * flat_bottom * (0.65 + 0.85 * n) - 0.15).clamp(0.0, 1.0);
            (d, 0.0)
        }
        VolumePresetKind::ExplosionFireball => {
            // Hot core + billowing smoke outer shell with blackbody temperature field
            let r = p.length();
            let n = fbm3_animated(p * 5.5 + drift * 0.8, 4);
            let warped_r = r - (n - 0.5) * 0.20;
            let shell = smoothstep(0.46, 0.10, warped_r);
            let core_temp = smoothstep(0.32, 0.02, warped_r) * (0.7 + 0.4 * n);
            let density = (shell * (0.65 + 0.75 * n)).clamp(0.0, 1.0);
            let temp = core_temp.clamp(0.0, 1.0);
            (density, temp)
        }
        VolumePresetKind::ToxicMist => {
            // Low-lying swirling ground mist bank
            let h = (p.y + 0.5).clamp(0.0, 1.0);
            let disc = (1.0 - Vec3::new(p.x, 0.0, p.z).length() / 0.46).clamp(0.0, 1.0);
            let vert = smoothstep(0.0, 0.12, h) * smoothstep(0.75, 0.22, h);
            let swirl = Vec3::new(ang.cos() * 0.35, 0.0, ang.sin() * 0.35);
            let n = fbm3_animated(p * 4.8 + swirl, 4);
            let d = (disc * vert * (0.45 + 1.1 * n) - 0.10).clamp(0.0, 1.0);
            (d, 0.0)
        }
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Interchange JSON format allowing Houdini / EmberGen / Python OpenVDB scripts
/// to convert any `.vdb` sequence into a `.cvol` sparse brick asset without native C++ FFI dependencies.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DenseVolumeJsonDoc {
    pub name: String,
    #[serde(default = "default_fps")]
    pub frame_rate: f32,
    pub dims: [u32; 3],
    pub frames: Vec<DenseVolumeJsonFrame>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DenseVolumeJsonFrame {
    pub density: Vec<f32>,
    #[serde(default)]
    pub temperature: Option<Vec<f32>>,
}

fn default_fps() -> f32 {
    24.0
}

pub fn import_dense_json_volume(path: &Path, empty_threshold: f32) -> Result<VolumeAsset, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read volume JSON {}: {e}", path.display()))?;
    let doc: DenseVolumeJsonDoc = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid volume JSON {}: {e}", path.display()))?;
    let expected = (doc.dims[0] as usize) * (doc.dims[1] as usize) * (doc.dims[2] as usize);
    if expected == 0 || doc.frames.is_empty() {
        return Err("Volume JSON has zero voxels or frames".into());
    }
    let mut mip0_frames = Vec::with_capacity(doc.frames.len());
    let mut mip1_frames = Vec::with_capacity(doc.frames.len());
    let mut gmin = Vec3::splat(0.5);
    let mut gmax = Vec3::splat(-0.5);

    for f in doc.frames {
        if f.density.len() != expected {
            return Err(format!(
                "Density length {} != dims product {}",
                f.density.len(),
                expected
            ));
        }
        if let Some(ref t) = f.temperature {
            if t.len() != expected {
                return Err(format!(
                    "Temperature length {} != dims product {}",
                    t.len(),
                    expected
                ));
            }
        }
        let grid = DenseVolumeGrid {
            dims: doc.dims,
            density: f.density,
            temperature: f.temperature,
        };
        let sp0 = compile_dense_to_sparse_frame(&grid, empty_threshold);
        if sp0.brick_count > 0 {
            gmin = gmin.min(Vec3::from(sp0.bounds_min));
            gmax = gmax.max(Vec3::from(sp0.bounds_max));
        }
        if doc.dims[0] >= 16 && doc.dims[1] >= 16 && doc.dims[2] >= 16 {
            let half = grid.downsample_half();
            mip1_frames.push(compile_dense_to_sparse_frame(&half, empty_threshold));
        }
        mip0_frames.push(sp0);
    }
    if gmin.x > gmax.x {
        gmin = Vec3::splat(-0.5);
        gmax = Vec3::splat(0.5);
    }
    let max_dim = doc.dims[0].max(doc.dims[1]).max(doc.dims[2]) as f32;
    let mut mips = vec![VolumeMipLevel {
        voxel_size: 1.0 / max_dim,
        frames: mip0_frames,
    }];
    if !mip1_frames.is_empty() {
        mips.push(VolumeMipLevel {
            voxel_size: 2.0 / max_dim,
            frames: mip1_frames,
        });
    }
    Ok(VolumeAsset {
        name: doc.name,
        frame_rate: doc.frame_rate,
        bounds_min: gmin.to_array(),
        bounds_max: gmax.to_array(),
        mips,
    })
}
