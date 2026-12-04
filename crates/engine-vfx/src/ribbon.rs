//! Dual-Track Anisotropic Splat Ribbon Trails (weapon slashes, projectile trails, energy arcs).
//! Renders cleanly via `GpuSplatPool` Live Overlay in both Track A (crisp 1px pixel outline + 4-step ramp)
//! and Track B (premultiplied alpha + analytical `gbuf_depth` clipping + HDR bloom).

use crate::recipe::PaletteAlignMode;
use engine_core::palette::PalettePreset;
use engine_curve::{ColorGradient, Curve1D, GradientStop};
use engine_splat::types::{
    AnimMode, FootprintShape, SPLAT_KIND_VOLUMETRIC_MEDIA, SplatGpu, covariance_from_basis,
    pack_kind_footprint_mat,
};
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const MAX_RIBBON_HISTORY: usize = 64;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RibbonRenderMode {
    /// Track A opaque/Bayer-dithered pixel slash with crisp 1px G-Buffer silhouette outline.
    #[default]
    OpaquePixelSlash,
    /// Track B translucent glowing energy ribbon with analytical `gbuf_depth` clipping & HDR bloom.
    VolumetricGlow,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RibbonSamplePoint {
    pub base_pos: [f32; 3],
    pub tip_pos: [f32; 3],
    pub normal: [f32; 3],
    pub birth_time: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RibbonTrailRuntime {
    pub samples: VecDeque<RibbonSamplePoint>,
}

/// Dynamic 3D Ribbon Trail component (`type_id = "ribbon_trail"`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RibbonTrailComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub emitting: bool,
    #[serde(default)]
    pub render_mode: RibbonRenderMode,
    #[serde(default = "default_lifetime")]
    pub lifetime_sec: f32,
    #[serde(default = "default_min_dist")]
    pub min_vertex_dist: f32,
    #[serde(default = "default_base_off")]
    pub base_offset_local: [f32; 3],
    #[serde(default = "default_tip_off")]
    pub tip_offset_local: [f32; 3],
    #[serde(default = "default_thickness")]
    pub thickness: f32,
    #[serde(default = "default_slash_gradient")]
    pub color_over_life: ColorGradient,
    #[serde(default = "Curve1D::fade_out")]
    pub width_over_life: Curve1D,
    #[serde(default = "default_emissive")]
    pub emissive_intensity: f32,
    #[serde(default)]
    pub palette_align: PaletteAlignMode,
    #[serde(default = "default_subdivisions")]
    pub subdivisions_per_seg: u8,
    #[serde(default = "default_outline_id")]
    pub outline_group_id: u16,
    #[serde(skip)]
    #[schemars(skip)]
    pub runtime: RibbonTrailRuntime,
}

fn default_true() -> bool {
    true
}
fn default_lifetime() -> f32 {
    0.26
}
fn default_min_dist() -> f32 {
    0.04
}
fn default_base_off() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}
fn default_tip_off() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}
fn default_thickness() -> f32 {
    0.045
}
fn default_emissive() -> f32 {
    1.8
}
fn default_subdivisions() -> u8 {
    3
}
fn default_outline_id() -> u16 {
    246
}
fn default_slash_gradient() -> ColorGradient {
    ColorGradient {
        stops: vec![
            GradientStop::new(0.0, [255, 252, 235, 255]),
            GradientStop::new(0.35, [110, 224, 255, 240]),
            GradientStop::new(1.0, [48, 92, 220, 0]),
        ],
        ..Default::default()
    }
}

impl Default for RibbonTrailComp {
    fn default() -> Self {
        Self {
            enabled: true,
            emitting: true,
            render_mode: RibbonRenderMode::OpaquePixelSlash,
            lifetime_sec: default_lifetime(),
            min_vertex_dist: default_min_dist(),
            base_offset_local: default_base_off(),
            tip_offset_local: default_tip_off(),
            thickness: default_thickness(),
            color_over_life: default_slash_gradient(),
            width_over_life: Curve1D::fade_out(),
            emissive_intensity: default_emissive(),
            palette_align: PaletteAlignMode::SnapToActivePalette,
            subdivisions_per_seg: default_subdivisions(),
            outline_group_id: default_outline_id(),
            runtime: RibbonTrailRuntime::default(),
        }
    }
}

impl PartialEq for RibbonTrailComp {
    fn eq(&self, other: &Self) -> bool {
        self.enabled == other.enabled
            && self.emitting == other.emitting
            && self.render_mode == other.render_mode
            && self.lifetime_sec == other.lifetime_sec
            && self.min_vertex_dist == other.min_vertex_dist
            && self.base_offset_local == other.base_offset_local
            && self.tip_offset_local == other.tip_offset_local
            && self.thickness == other.thickness
            && self.color_over_life == other.color_over_life
            && self.width_over_life == other.width_over_life
            && self.emissive_intensity == other.emissive_intensity
            && self.palette_align == other.palette_align
            && self.subdivisions_per_seg == other.subdivisions_per_seg
            && self.outline_group_id == other.outline_group_id
    }
}

impl RibbonTrailComp {
    pub fn sanitize(&mut self) {
        self.lifetime_sec = if self.lifetime_sec.is_finite() {
            self.lifetime_sec.clamp(0.03, 5.0)
        } else {
            default_lifetime()
        };
        self.min_vertex_dist = if self.min_vertex_dist.is_finite() {
            self.min_vertex_dist.clamp(0.005, 2.0)
        } else {
            default_min_dist()
        };
        self.thickness = if self.thickness.is_finite() {
            self.thickness.clamp(0.01, 1.0)
        } else {
            default_thickness()
        };
        self.subdivisions_per_seg = self.subdivisions_per_seg.clamp(1, 8);
        self.color_over_life.sanitize();
        self.width_over_life.sanitize();
    }

    pub fn reset_runtime(&mut self) {
        self.runtime.samples.clear();
    }

    /// Push a new world-space ribbon edge sample (typically from `GlobalTransform` of weapon/socket/projectile).
    pub fn record_world_sample(&mut self, base_w: Vec3, tip_w: Vec3, sim_time: f32) {
        if !self.enabled {
            return;
        }
        // Prune expired samples first
        while let Some(front) = self.runtime.samples.front() {
            if sim_time - front.birth_time > self.lifetime_sec {
                self.runtime.samples.pop_front();
            } else {
                break;
            }
        }
        if !self.emitting || !base_w.is_finite() || !tip_w.is_finite() {
            return;
        }
        let should_push = self
            .runtime
            .samples
            .back()
            .map(|last| {
                let d_tip = Vec3::from(last.tip_pos).distance(tip_w);
                let d_base = Vec3::from(last.base_pos).distance(base_w);
                d_tip.max(d_base) >= self.min_vertex_dist
            })
            .unwrap_or(true);
        if should_push {
            let edge = (tip_w - base_w).normalize_or_zero();
            let prev_move = self
                .runtime
                .samples
                .back()
                .map(|last| (tip_w - Vec3::from(last.tip_pos)).normalize_or_zero())
                .unwrap_or(Vec3::Z);
            let n = edge.cross(prev_move).normalize_or_zero();
            let n = if n.length_squared() > 1e-5 { n } else { Vec3::Y };
            if self.runtime.samples.len() >= MAX_RIBBON_HISTORY {
                self.runtime.samples.pop_front();
            }
            self.runtime.samples.push_back(RibbonSamplePoint {
                base_pos: base_w.to_array(),
                tip_pos: tip_w.to_array(),
                normal: n.to_array(),
                birth_time: sim_time,
            });
        }
    }

    /// Emit elongated anisotropic `SplatGpu` surfels along the active trail polyline (Catmull-Rom smoothed).
    pub fn emit_splats(
        &self,
        sim_time: f32,
        palette: Option<&PalettePreset>,
        mat_slot: u16,
        out: &mut Vec<SplatGpu>,
    ) {
        let n = self.runtime.samples.len();
        if !self.enabled || n < 2 {
            return;
        }
        let subs = self.subdivisions_per_seg.clamp(1, 8) as usize;
        let is_vol = self.render_mode == RibbonRenderMode::VolumetricGlow;
        let (ramp_id, base_kind) = match self.palette_align {
            PaletteAlignMode::LockColorRamp { ramp_id } => (ramp_id.clamp(1, 7), self.outline_group_id),
            _ => (0, self.outline_group_id),
        };
        let kind_id = if is_vol {
            (base_kind & 0x7FFF) | SPLAT_KIND_VOLUMETRIC_MEDIA
        } else {
            base_kind & 0x7FFF
        };
        let footprint = if is_vol {
            FootprintShape::SoftGaussian
        } else {
            FootprintShape::Square
        };

        for i in 0..(n - 1) {
            let s0 = &self.runtime.samples[i.saturating_sub(1)];
            let s1 = &self.runtime.samples[i];
            let s2 = &self.runtime.samples[i + 1];
            let s3 = &self.runtime.samples[(i + 2).min(n - 1)];

            let b0 = Vec3::from(s0.base_pos);
            let b1 = Vec3::from(s1.base_pos);
            let b2 = Vec3::from(s2.base_pos);
            let b3 = Vec3::from(s3.base_pos);
            let t0 = Vec3::from(s0.tip_pos);
            let t1 = Vec3::from(s1.tip_pos);
            let t2 = Vec3::from(s2.tip_pos);
            let t3 = Vec3::from(s3.tip_pos);

            for k in 0..subs {
                let u0 = k as f32 / subs as f32;
                let u1 = (k + 1) as f32 / subs as f32;
                let um = 0.5 * (u0 + u1);

                let bp0 = cr(b0, b1, b2, b3, u0);
                let bp1 = cr(b0, b1, b2, b3, u1);
                let tp0 = cr(t0, t1, t2, t3, u0);
                let tp1 = cr(t0, t1, t2, t3, u1);

                let mid_b = 0.5 * (bp0 + bp1);
                let mid_t = 0.5 * (tp0 + tp1);
                let center_mid = 0.5 * (mid_b + mid_t);
                let age_t = s1.birth_time + (s2.birth_time - s1.birth_time) * um;
                let age_norm = ((sim_time - age_t) / self.lifetime_sec.max(1e-3)).clamp(0.0, 1.0);
                let w_scale = self.width_over_life.eval(age_norm).clamp(0.05, 4.0);

                let width_vec = (mid_t - mid_b) * w_scale;
                let width_len = width_vec.length().max(0.02);
                let width_dir = width_vec / width_len;

                let move_vec = 0.5 * ((tp1 - tp0) + (bp1 - bp0));
                let seg_len = move_vec.length().max(0.02);
                let tan_dir = move_vec / seg_len;
                let nrm = tan_dir.cross(width_dir).normalize_or_zero();
                let nrm = if nrm.length_squared() > 1e-5 { nrm } else { Vec3::Y };

                let rgba = self.color_over_life.eval_rgba8(age_norm);
                let alpha = (rgba[3] as f32 / 255.0).clamp(0.0, 1.0);
                if alpha < 0.05 {
                    continue;
                }
                let rgb = snap_rgb_if_needed([rgba[0], rgba[1], rgba[2]], self.palette_align, palette);

                // Emit 2 span splats across blade width for crisp ribbon continuity
                let span_count = if width_len > 0.45 { 2usize } else { 1usize };
                let sub_hw = (width_len / span_count as f32) * 0.58;
                let s_tan = (seg_len * 0.72).clamp(0.02, 1.2);
                let cov = covariance_from_basis(tan_dir, width_dir, nrm, s_tan, sub_hw, self.thickness);

                for si in 0..span_count {
                    let frac = (si as f32 + 0.5) / span_count as f32 - 0.5;
                    let pos = center_mid + width_dir * (frac * width_len);
                    let seed = ((i * 31 + k * 7 + si * 13) & 0xFF) as u8;
                    let mut sp = SplatGpu::new(
                        pos,
                        alpha.clamp(0.08, 1.0),
                        cov,
                        rgb,
                        ramp_id,
                        kind_id,
                        footprint,
                        seed,
                        nrm,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    );
                    sp.cov1_kind[3] = pack_kind_footprint_mat(kind_id, footprint, seed, mat_slot);
                    out.push(sp);
                }
            }
        }
    }
}

#[inline]
fn cr(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

pub(crate) fn snap_rgb_if_needed(
    rgb: [u8; 3],
    align: PaletteAlignMode,
    palette: Option<&PalettePreset>,
) -> [u8; 3] {
    if let (PaletteAlignMode::SnapToActivePalette, Some(pal)) = (align, palette) {
        let lin = [
            engine_core::palette::srgb_u8_to_linear(rgb[0]),
            engine_core::palette::srgb_u8_to_linear(rgb[1]),
            engine_core::palette::srgb_u8_to_linear(rgb[2]),
        ];
        let idx = pal.nearest_index(lin);
        pal.colors.get(idx).copied().unwrap_or(rgb)
    } else {
        rgb
    }
}
