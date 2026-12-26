//! InstantGS (`arXiv:2612.29510`)-inspired Pure-CPU Splat Simplification & Frequency-Adaptive Refinement:
//! - O(N) 3-Pass `11 + 11 + 10`-bit Histogram Radix Selection (`select_top_k_indices_f32` / `radix_select_kth_f32`)
//!   with deterministic index-order tie-breaking (zero `O(N log N)` full sorting!).
//! - Multi-view virtual Fibonacci-camera transmittance & second-order opacity sensitivity scoring
//!   (`prune_splats_evidence_guided` / `prune_indices_evidence_guided`) + SuGaR binary-entropy opacity sharpening.
//! - Separable 2D RGB Structure-Tensor local frequency / dominant edge-axis analyzer (`StructureTensorMap`)
//!   and `3x3` probe-point error selective `2x2` child subdivision for RGB-D and textured mesh baking.

use crate::types::{SplatGpu, compute_bounds, unpack_rgb_ramp};
use glam::Vec3;

/// Convert a finite `f32` score (`NaN` mapped to `-Inf`) into a strictly monotonic unsigned `u32`
/// where larger floats map to larger `u32` integers.
#[inline]
pub fn f32_to_sortable_u32(v: f32) -> u32 {
    if v.is_nan() {
        return 0;
    }
    let bits = v.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// Convert a monotonic unsigned `u32` produced by `f32_to_sortable_u32` back to `f32`.
#[inline]
pub fn sortable_u32_to_f32(key: u32) -> f32 {
    let bits = if (key & 0x8000_0000) != 0 {
        key ^ 0x8000_0000
    } else {
        !key
    };
    f32::from_bits(bits)
}

/// O(N) 3-Pass (`11 + 11 + 10`-bit) stack-resident histogram radix select returning:
/// `(threshold_desc_key, strict_count, ties_needed)` for the `k` largest scores in `scores`.
///
/// Mirrors InstantGS `prune_select.cuh`:
/// - `desc_key = !f32_to_sortable_u32(score)` (so larger scores have smaller `desc_key`).
/// - All indices with `desc_key < threshold_desc_key` are strictly in the Top-K (`strict_count` items),
///   plus the first `ties_needed = k - strict_count` indices with `desc_key == threshold_desc_key`
///   in ascending index order `0..N` (100% bit-identical to stable `sort_by` descending!).
pub fn radix_select_top_k_threshold_desc(scores: &[f32], k: usize) -> (u32, usize, usize) {
    let n = scores.len();
    if k == 0 || n == 0 {
        return (0, 0, 0);
    }
    if k >= n {
        return (u32::MAX, n, 0);
    }

    // Pass 0: top 11 bits [31..21] (2048 buckets = 8 KB on stack)
    let mut hist0 = [0u32; 2048];
    for &s in scores {
        let dk = !f32_to_sortable_u32(s);
        hist0[(dk >> 21) as usize] += 1;
    }
    let mut acc = 0usize;
    let mut b0_target = 0u32;
    for (b, &cnt) in hist0.iter().enumerate() {
        let next = acc + cnt as usize;
        if next >= k {
            b0_target = b as u32;
            break;
        }
        acc = next;
    }

    // Pass 1: middle 11 bits [20..10] over elements matching `b0_target` (~N/2048 elements)
    let mut hist1 = [0u32; 2048];
    for &s in scores {
        let dk = !f32_to_sortable_u32(s);
        if (dk >> 21) == b0_target {
            hist1[((dk >> 10) & 0x7FF) as usize] += 1;
        }
    }
    let mut b1_target = 0u32;
    for (b, &cnt) in hist1.iter().enumerate() {
        let next = acc + cnt as usize;
        if next >= k {
            b1_target = b as u32;
            break;
        }
        acc = next;
    }

    // Pass 2: bottom 10 bits [9..0] over elements matching `(b0_target, b1_target)`
    let prefix22 = (b0_target << 11) | b1_target;
    let mut hist2 = [0u32; 1024];
    for &s in scores {
        let dk = !f32_to_sortable_u32(s);
        if (dk >> 10) == prefix22 {
            hist2[(dk & 0x3FF) as usize] += 1;
        }
    }
    let mut b2_target = 0u32;
    for (b, &cnt) in hist2.iter().enumerate() {
        let next = acc + cnt as usize;
        if next >= k {
            b2_target = b as u32;
            break;
        }
        acc = next;
    }

    let thresh_dk = (prefix22 << 10) | b2_target;
    let ties_needed = k - acc;
    (thresh_dk, acc, ties_needed)
}

/// Return the `k`-th largest `f32` value (`1`-indexed: `k = 1` returns maximum) in O(N) time.
pub fn radix_select_kth_largest_f32(scores: &[f32], k: usize) -> f32 {
    if scores.is_empty() {
        return 0.0;
    }
    let k_clamped = k.clamp(1, scores.len());
    let (thresh_dk, _, _) = radix_select_top_k_threshold_desc(scores, k_clamped);
    sortable_u32_to_f32(!thresh_dk)
}

/// Deterministically select the exact `k` indices with the largest `scores` in O(N) time,
/// returned in strictly ascending index order (`0..scores.len()`) to preserve spatial/Morton coherence!
/// Ties are broken deterministically in favor of smaller indices (identical to stable `sort_by`).
pub fn select_top_k_indices_f32(scores: &[f32], k: usize) -> Vec<usize> {
    let n = scores.len();
    if k == 0 || n == 0 {
        return Vec::new();
    }
    if k >= n {
        return (0..n).collect();
    }
    let (thresh_dk, _strict, mut ties_rem) = radix_select_top_k_threshold_desc(scores, k);
    let mut out = Vec::with_capacity(k);
    for (idx, &s) in scores.iter().enumerate() {
        let dk = !f32_to_sortable_u32(s);
        if dk < thresh_dk {
            out.push(idx);
        } else if dk == thresh_dk && ties_rem > 0 {
            out.push(idx);
            ties_rem -= 1;
        }
    }
    out
}

/// Configuration for InstantGS evidence-guided multi-view splat pruning & binary-entropy cleanup.
#[derive(Clone, Debug)]
pub struct PruneConfig {
    /// Number of virtual Fibonacci orbit views used to estimate transmittance & visibility (`4..=24`).
    pub num_views: usize,
    /// Virtual screen grid resolution per view (`24..=96`, default `48`).
    pub grid_res: u32,
    /// Apply SuGaR binary-entropy opacity sharpening with covariance cross-section conservation.
    pub entropy_opacity_sharpen: bool,
    /// Minimum non-volumetric opacity floor below which nearly-invisible ghost floaters are dropped.
    pub min_opacity_floor: f32,
}

impl Default for PruneConfig {
    fn default() -> Self {
        Self {
            num_views: 8,
            grid_res: 48,
            entropy_opacity_sharpen: true,
            min_opacity_floor: 0.02,
        }
    }
}

/// Apply SuGaR-inspired binary-entropy opacity polarization to surface splats:
/// - High-opacity surface splats (`opacity >= 0.80`) sharpen smoothly toward `1.0` while scaling covariance
///   by `old_op / new_op` so integrated 2D optical cross-section `opacity * sqrt(det(Sigma_2D))` is preserved!
/// - Faint boundary floaters (`opacity < 0.18`) attenuate softly along `-dH/do` without creating surface holes.
pub fn sharpen_splat_opacities_entropy(splats: &mut [SplatGpu], strength: f32) {
    let s = strength.clamp(0.0, 1.0);
    if s <= 1e-4 {
        return;
    }
    for sp in splats.iter_mut() {
        if sp.is_volumetric_media() {
            continue;
        }
        let op = sp.pos_density[3];
        if !op.is_finite() || op <= 0.0 {
            sp.pos_density[3] = 0.0;
            continue;
        }
        let op_c = op.clamp(0.001, 1.0);
        if op_c >= 0.80 && op_c < 0.999 {
            let new_op = (op_c + (1.0 - op_c) * 0.45 * s).clamp(op_c, 1.0);
            // Preserve 2D optical mass `o * sigma_x * sigma_y`: scale 3D covariance entries by `(op_c / new_op)`.
            let cov_scale = (op_c / new_op).clamp(0.65, 1.0);
            sp.cov0_color[0] *= cov_scale;
            sp.cov0_color[1] *= cov_scale;
            sp.cov0_color[2] *= cov_scale;
            sp.cov1_kind[0] *= cov_scale;
            sp.cov1_kind[1] *= cov_scale;
            sp.cov1_kind[2] *= cov_scale;
            sp.pos_density[3] = new_op;
        } else if op_c < 0.16 {
            sp.pos_density[3] = (op_c * (1.0 - 0.30 * s)).max(0.0);
        }
    }
}

/// Compute per-splat multi-view transmittance & second-order opacity removal sensitivity scores
/// ($\Delta\mathcal{L}_i \approx \sum_v T_{i,v}^2 \cdot A_{i,v} \cdot C_{i,v} \cdot \frac{o_i^2}{(1 - 0.5 o_i)^2}$).
///
/// Compared to naive `opacity * max_axis_radius`:
/// 1. **Occluded interior splats** hidden behind opaque outer walls receive low transmittance $T_{i,v} \ll 1$ and are pruned first.
/// 2. **Large translucent floaters** (`low opacity, huge radius`) are penalized quadratically by $o_i^2$ and capped footprint area.
/// 3. **Crisp exterior silhouettes & high-contrast surface features** seen across views receive maximal evidence scores.
pub fn compute_multiview_sensitivity_scores(splats: &[SplatGpu], cfg: &PruneConfig) -> Vec<f32> {
    let n = splats.len();
    if n == 0 {
        return Vec::new();
    }
    let (bmin, bmax) = compute_bounds(splats);
    let center = 0.5 * (bmin + bmax);
    let ext = (bmax - bmin).max(Vec3::splat(1e-3));
    let scene_radius = (0.5 * ext.length()).max(1e-2);

    let num_views = cfg.num_views.clamp(4, 24);
    let g = cfg.grid_res.clamp(16, 96) as usize;
    let num_cells = g * g;
    const DEPTH_BINS: usize = 16;

    // Pre-extract splat geometry & linear luma once (`O(N)`)
    let mut pos_rad_op_luma: Vec<(Vec3, f32, f32, [f32; 3], bool)> = Vec::with_capacity(n);
    for sp in splats {
        let p = sp.position();
        let is_vol = sp.is_volumetric_media();
        let op = if is_vol {
            sp.pos_density[3].clamp(0.0, 1.0)
        } else if sp.pos_density[3] < cfg.min_opacity_floor {
            0.0
        } else {
            sp.pos_density[3].clamp(0.0, 1.0)
        };
        let cov = sp.cov3d();
        // Geometric mean of top-2 variances avoids rewarding 1D degenerate needle floaters
        let mut diag = [cov[0].max(1e-8), cov[3].max(1e-8), cov[5].max(1e-8)];
        diag.sort_by(|a, b| a.total_cmp(b));
        let eff_area_3d = (diag[1] * diag[2]).sqrt();
        let (rgb_u8, _) = unpack_rgb_ramp(sp.cov0_color[3]);
        let rgb = [
            rgb_u8[0] as f32 * (1.0 / 255.0),
            rgb_u8[1] as f32 * (1.0 / 255.0),
            rgb_u8[2] as f32 * (1.0 / 255.0),
        ];
        pos_rad_op_luma.push((
            if p.is_finite() { p } else { center },
            eff_area_3d,
            op,
            rgb,
            is_vol,
        ));
    }

    let mut scores = vec![0.0f32; n];
    // Per-cell 16-depth-bin log-transmittance decay & weighted color mean
    let mut cell_bin_occ = vec![0.0f32; num_cells * DEPTH_BINS];
    let mut cell_rgb_w = vec![[0.0f32; 4]; num_cells];
    let golden_angle = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    let cam_dist = scene_radius * 2.4;
    let z_near = (cam_dist - scene_radius * 1.15).max(1e-3);
    let z_span = (scene_radius * 2.30).max(1e-3);
    let half_extent = scene_radius * 1.08;

    for v in 0..num_views {
        cell_bin_occ.fill(0.0);
        cell_rgb_w.fill([0.0; 4]);

        // Upper-hemisphere-biased Fibonacci sphere directions (`y in [-0.35, 0.95]`)
        let t = (v as f32 + 0.5) / (num_views as f32);
        let dir_y = -0.35 + 1.30 * t;
        let r_xz = (1.0 - dir_y * dir_y).max(0.0).sqrt();
        let phi = (v as f32) * golden_angle;
        let fwd_out = Vec3::new(r_xz * phi.cos(), dir_y, r_xz * phi.sin()).normalize_or_zero();
        let eye = center + fwd_out * cam_dist;
        let fwd = (center - eye).normalize_or_zero();
        let up_ref = if fwd.y.abs() > 0.92 { Vec3::Z } else { Vec3::Y };
        let right = fwd.cross(up_ref).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();

        // Pass A (O(N)): accumulate per-(cell, depth_bin) optical thickness & cell mean color
        for &(p, area_3d, op, rgb, _is_vol) in &pos_rad_op_luma {
            if op <= 1e-4 {
                continue;
            }
            let rel = p - eye;
            let z = rel.dot(fwd);
            if z <= 1e-4 {
                continue;
            }
            // Perspective-scaled screen projection into `[0..g)`
            let scale_persp = cam_dist / z.max(z_near * 0.5);
            let sx = rel.dot(right) * scale_persp;
            let sy = rel.dot(up) * scale_persp;
            let u = ((sx / half_extent) * 0.5 + 0.5) * (g as f32);
            let vf = ((sy / half_extent) * 0.5 + 0.5) * (g as f32);
            if u < 0.0 || u >= g as f32 || vf < 0.0 || vf >= g as f32 {
                continue;
            }
            let cx = (u as usize).min(g - 1);
            let cy = (vf as usize).min(g - 1);
            let cid = cy * g + cx;
            let d_norm = ((z - z_near) / z_span).clamp(0.0, 0.999);
            let dbin = ((d_norm * DEPTH_BINS as f32) as usize).min(DEPTH_BINS - 1);

            let cell_world_area = (2.0 * half_extent / g as f32).powi(2).max(1e-8);
            let cov_frac = ((area_3d * scale_persp * scale_persp * std::f32::consts::PI)
                / cell_world_area)
                .clamp(0.02, 1.5);
            let optical_thick = (-((1.0 - (op * 0.92).min(0.98)).ln())) * cov_frac.min(1.0);
            cell_bin_occ[cid * DEPTH_BINS + dbin] += optical_thick;

            let cw = op * cov_frac;
            cell_rgb_w[cid][0] += rgb[0] * cw;
            cell_rgb_w[cid][1] += rgb[1] * cw;
            cell_rgb_w[cid][2] += rgb[2] * cw;
            cell_rgb_w[cid][3] += cw;
        }

        // Convert per-cell depth bins into exclusive prefix optical thickness (front-to-back transmittance!)
        for cid in 0..num_cells {
            let base = cid * DEPTH_BINS;
            let mut prefix = 0.0f32;
            for b in 0..DEPTH_BINS {
                let cur = cell_bin_occ[base + b];
                // Include 35% of same-bin self-layer occlusion plus 100% of strictly nearer bins
                cell_bin_occ[base + b] = prefix + 0.25 * cur;
                prefix += cur;
            }
        }

        // Pass B (O(N)): accumulate InstantGS second-order removal error proxy per splat
        for (idx, &(p, area_3d, op, rgb, is_vol)) in pos_rad_op_luma.iter().enumerate() {
            if op <= 1e-4 {
                continue;
            }
            let rel = p - eye;
            let z = rel.dot(fwd);
            if z <= 1e-4 {
                continue;
            }
            let scale_persp = cam_dist / z.max(z_near * 0.5);
            let sx = rel.dot(right) * scale_persp;
            let sy = rel.dot(up) * scale_persp;
            let u = ((sx / half_extent) * 0.5 + 0.5) * (g as f32);
            let vf = ((sy / half_extent) * 0.5 + 0.5) * (g as f32);
            if u < 0.0 || u >= g as f32 || vf < 0.0 || vf >= g as f32 {
                continue;
            }
            let cx = (u as usize).min(g - 1);
            let cy = (vf as usize).min(g - 1);
            let cid = cy * g + cx;
            let d_norm = ((z - z_near) / z_span).clamp(0.0, 0.999);
            let dbin = ((d_norm * DEPTH_BINS as f32) as usize).min(DEPTH_BINS - 1);

            let tau_before = cell_bin_occ[cid * DEPTH_BINS + dbin];
            let transmittance = (-tau_before).exp();

            let cw_sum = cell_rgb_w[cid][3];
            let contrast_boost = if cw_sum > 1e-5 {
                let mr = cell_rgb_w[cid][0] / cw_sum;
                let mg = cell_rgb_w[cid][1] / cw_sum;
                let mb = cell_rgb_w[cid][2] / cw_sum;
                let diff2 = (rgb[0] - mr).powi(2) + (rgb[1] - mg).powi(2) + (rgb[2] - mb).powi(2);
                0.25 + 1.75 * diff2.sqrt()
            } else {
                0.5
            };

            // Cap giant floater area contribution (`soft-saturation` above 4 cells) while quadratic `op^2 / (1 - 0.5*op)^2`
            // rewards crisp opaque surface support and suppresses huge faint mist floaters!
            let cell_world_area = (2.0 * half_extent / g as f32).powi(2).max(1e-8);
            let norm_area = ((area_3d * scale_persp * scale_persp) / cell_world_area).max(1e-5);
            let capped_area = norm_area / (1.0 + 0.35 * norm_area);
            let fisher_op = if is_vol {
                op * capped_area
            } else {
                let denom = (1.0 - 0.5 * op).max(0.25);
                (op * op) / (denom * denom) * capped_area
            };
            scores[idx] += (transmittance * transmittance) * contrast_boost * fisher_op;
        }
    }

    scores
}

/// Return the selected ascending splat indices (`len <= target_count`) via O(N) multi-view
/// evidence scoring + 3-pass `11 + 11 + 10`-bit histogram radix selection.
pub fn prune_indices_evidence_guided(
    splats: &[SplatGpu],
    target_count: usize,
    cfg: &PruneConfig,
) -> Vec<usize> {
    if target_count == 0 || splats.is_empty() {
        return Vec::new();
    }
    if splats.len() <= target_count {
        return (0..splats.len()).collect();
    }
    let scores = compute_multiview_sensitivity_scores(splats, cfg);
    select_top_k_indices_f32(&scores, target_count)
}

/// Prune and optionally entropy-sharpen `splats` down to `target_count` in O(N) time,
/// preserving original spatial/Morton index order.
pub fn prune_splats_evidence_guided(
    splats: &[SplatGpu],
    target_count: usize,
    cfg: &PruneConfig,
) -> Vec<SplatGpu> {
    if target_count == 0 || splats.is_empty() {
        return Vec::new();
    }
    let mut work: Vec<SplatGpu> = splats.to_vec();
    if cfg.entropy_opacity_sharpen {
        sharpen_splat_opacities_entropy(&mut work, 0.75);
    }
    if work.len() <= target_count {
        return work;
    }
    let keep = prune_indices_evidence_guided(&work, target_count, cfg);
    keep.into_iter().map(|i| work[i]).collect()
}

// ─── 2D Structure-Tensor Local Wavelength & `3x3` Probe Selective Subdivision ───

/// Precomputed 2D RGB Structure-Tensor map (`[J_xx, J_xy, J_yy]` smoothed with separable `[1, 2, 1]` binomial filter)
/// for InstantGS Section 3.3 frequency-adaptive initialization and `3x3` probe selective child subdivision.
pub struct StructureTensorMap {
    pub width: u32,
    pub height: u32,
    /// Smoothed major eigenvalue square-root (`sqrt(lambda_1)`, local directional edge energy in `[0, ~1.5]`).
    pub grad_energy: Vec<f32>,
    /// Dominant unit gradient normal `(nx, ny)` per pixel (isophote tangent is `(-ny, nx)`).
    pub edge_normal: Vec<[f32; 2]>,
}

impl StructureTensorMap {
    /// Build a separable smoothed RGB structure tensor over a tightly packed `width x height` RGBA8 image.
    pub fn from_rgba8(width: u32, height: u32, rgba: &[u8]) -> Self {
        let w = width as usize;
        let h = height as usize;
        let n = w * h;
        if w < 2 || h < 2 || rgba.len() < n * 4 {
            return Self {
                width,
                height,
                grad_energy: vec![0.0; n],
                edge_normal: vec![[1.0, 0.0]; n],
            };
        }

        let px_rgb = |x: usize, y: usize| -> [f32; 3] {
            let i = (y * w + x) * 4;
            [
                rgba[i] as f32 * (1.0 / 255.0),
                rgba[i + 1] as f32 * (1.0 / 255.0),
                rgba[i + 2] as f32 * (1.0 / 255.0),
            ]
        };

        // 1. Multi-channel Sobel tensor raw components `(jxx, jxy, jyy)` (captures chromatic edges even at isoluminance!)
        let mut raw = vec![[0.0f32; 3]; n];
        for y in 0..h {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for x in 0..w {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let tl = px_rgb(xm, ym);
                let tc = px_rgb(x, ym);
                let tr = px_rgb(xp, ym);
                let ml = px_rgb(xm, y);
                let mr = px_rgb(xp, y);
                let bl = px_rgb(xm, yp);
                let bc = px_rgb(x, yp);
                let br = px_rgb(xp, yp);

                let mut jxx = 0.0f32;
                let mut jxy = 0.0f32;
                let mut jyy = 0.0f32;
                for c in 0..3 {
                    let gx = ((tr[c] + 2.0 * mr[c] + br[c]) - (tl[c] + 2.0 * ml[c] + bl[c])) * 0.125;
                    let gy = ((bl[c] + 2.0 * bc[c] + br[c]) - (tl[c] + 2.0 * tc[c] + tr[c])) * 0.125;
                    jxx += gx * gx;
                    jxy += gx * gy;
                    jyy += gy * gy;
                }
                raw[y * w + x] = [jxx, jxy, jyy];
            }
        }

        // 2. Separable `[1, 2, 1] / 4` horizontal + vertical smoothing
        let mut tmp = vec![[0.0f32; 3]; n];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let a = raw[row + x.saturating_sub(1)];
                let b = raw[row + x];
                let c = raw[row + (x + 1).min(w - 1)];
                tmp[row + x] = [
                    0.25 * (a[0] + 2.0 * b[0] + c[0]),
                    0.25 * (a[1] + 2.0 * b[1] + c[1]),
                    0.25 * (a[2] + 2.0 * b[2] + c[2]),
                ];
            }
        }

        let mut grad_energy = vec![0.0f32; n];
        let mut edge_normal = vec![[1.0f32, 0.0]; n];
        for y in 0..h {
            let ym = y.saturating_sub(1) * w;
            let yc = y * w;
            let yp = (y + 1).min(h - 1) * w;
            for x in 0..w {
                let a = tmp[ym + x];
                let b = tmp[yc + x];
                let c = tmp[yp + x];
                let jxx = 0.25 * (a[0] + 2.0 * b[0] + c[0]);
                let jxy = 0.25 * (a[1] + 2.0 * b[1] + c[1]);
                let jyy = 0.25 * (a[2] + 2.0 * b[2] + c[2]);

                let tr = jxx + jyy;
                let diff = jxx - jyy;
                let disc = (diff * diff + 4.0 * jxy * jxy).max(0.0).sqrt();
                let lambda1 = (0.5 * (tr + disc)).max(0.0);
                grad_energy[yc + x] = lambda1.sqrt();

                let vx = lambda1 - jyy;
                let vy = jxy;
                let len2 = vx * vx + vy * vy;
                if len2 > 1e-10 {
                    let inv = len2.sqrt().recip();
                    edge_normal[yc + x] = [vx * inv, vy * inv];
                } else if jxx >= jyy {
                    edge_normal[yc + x] = [1.0, 0.0];
                } else {
                    edge_normal[yc + x] = [0.0, 1.0];
                }
            }
        }

        Self {
            width,
            height,
            grad_energy,
            edge_normal,
        }
    }

    #[inline]
    pub fn energy_at(&self, x: u32, y: u32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let cx = x.min(self.width - 1) as usize;
        let cy = y.min(self.height - 1) as usize;
        self.grad_energy[cy * (self.width as usize) + cx]
    }

    /// InstantGS `3x3` probe-point error check around coarse pixel `(x, y)` with step `stride`:
    /// Returns `true` when BOTH local structure-tensor frequency AND `3x3` RGB probe reconstruction
    /// error against the center pixel exceed `error_thresh` (triggering selective `2x2` child split!).
    pub fn should_subdivide_3x3_rgba8(
        &self,
        rgba: &[u8],
        x: u32,
        y: u32,
        stride: u32,
        error_thresh: f32,
    ) -> bool {
        if stride < 2 || self.width < 2 || self.height < 2 {
            return false;
        }
        if self.energy_at(x, y) < error_thresh * 0.30 {
            return false;
        }
        let w = self.width;
        let h = self.height;
        let half = (stride / 2).max(1);
        let sample = |px: u32, py: u32| -> [f32; 3] {
            let i = ((py.min(h - 1) * w + px.min(w - 1)) * 4) as usize;
            [
                rgba[i] as f32 * (1.0 / 255.0),
                rgba[i + 1] as f32 * (1.0 / 255.0),
                rgba[i + 2] as f32 * (1.0 / 255.0),
            ]
        };
        let c0 = sample(x, y);
        let xs = [x.saturating_sub(half), x, (x + half).min(w - 1)];
        let ys = [y.saturating_sub(half), y, (y + half).min(h - 1)];
        let mut max_l1 = 0.0f32;
        for &py in &ys {
            for &px in &xs {
                if px == x && py == y {
                    continue;
                }
                let p = sample(px, py);
                let l1 = ((p[0] - c0[0]).abs() + (p[1] - c0[1]).abs() + (p[2] - c0[2]).abs())
                    * (1.0 / 3.0);
                max_l1 = max_l1.max(l1);
            }
        }
        max_l1 > error_thresh
    }
}

/// Evaluate a local `3x3` RGB structure tensor from `9` linear RGB samples (`row-major 3x3: [tl, tc, tr, ml, mc, mr, bl, bc, br]`),
/// returning `(grad_nx, grad_ny, sqrt_lambda1)` for noise-robust texture isophote alignment and triangle frequency scoring!
#[inline]
pub fn structure_tensor_principal_axis_3x3(taps: &[[f32; 3]; 9]) -> (f32, f32, f32) {
    // Compute 4 Quadrant 2x2 finite-difference gradients so even 1-period checkerboard / stripe patterns
    // never cancel out across central differences!
    const QUADS: [(usize, usize, usize, usize); 4] = [
        (0, 1, 3, 4),
        (1, 2, 4, 5),
        (3, 4, 6, 7),
        (4, 5, 7, 8),
    ];
    let mut jxx = 0.0f32;
    let mut jxy = 0.0f32;
    let mut jyy = 0.0f32;
    for &(i00, i10, i01, i11) in &QUADS {
        for c in 0..3 {
            let gx = 0.5 * ((taps[i10][c] - taps[i00][c]) + (taps[i11][c] - taps[i01][c]));
            let gy = 0.5 * ((taps[i01][c] - taps[i00][c]) + (taps[i11][c] - taps[i10][c]));
            jxx += 0.25 * gx * gx;
            jxy += 0.25 * gx * gy;
            jyy += 0.25 * gy * gy;
        }
    }
    let tr = jxx + jyy;
    let diff = jxx - jyy;
    let disc = (diff * diff + 4.0 * jxy * jxy).max(0.0).sqrt();
    let lambda1 = (0.5 * (tr + disc)).max(0.0);
    let vx = lambda1 - jyy;
    let vy = jxy;
    let len2 = vx * vx + vy * vy;
    let (nx, ny) = if len2 > 1e-10 {
        let inv = len2.sqrt().recip();
        (vx * inv, vy * inv)
    } else if jxx >= jyy {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    (nx, ny, lambda1.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AnimMode, FootprintShape};

    #[test]
    fn o_n_histogram_radix_select_matches_exact_stable_sort_with_ties() {
        let mut scores = Vec::with_capacity(10_000);
        let mut rng = 0x9E37_79B9u32;
        for i in 0..10_000 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            // Inject heavy duplicate ties, negatives, zeros, and extremes
            let val = match i % 9 {
                0 => 0.42,
                1 => -1.25,
                2 => 0.0,
                3 => -0.0,
                _ => ((rng % 500) as f32 - 250.0) * 0.03125,
            };
            scores.push(val);
        }

        for &k in &[1usize, 7, 256, 4096, 9999] {
            let got = select_top_k_indices_f32(&scores, k);
            assert_eq!(got.len(), k);
            // Verify strictly ascending output index order
            for w in got.windows(2) {
                assert!(w[0] < w[1]);
            }

            let mut expected: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
            expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            expected.truncate(k);
            let kth_expected = expected[k - 1].1;
            let kth_got = radix_select_kth_largest_f32(&scores, k);
            assert_eq!(kth_got.to_bits(), kth_expected.to_bits());

            expected.sort_unstable_by_key(|&(idx, _)| idx);
            let exp_indices: Vec<usize> = expected.into_iter().map(|(idx, _)| idx).collect();
            assert_eq!(got, exp_indices, "mismatch at k={k}");
        }
    }

    #[test]
    fn evidence_guided_pruning_eliminates_huge_floaters_and_occluded_clutter() {
        let mut splats = Vec::new();
        // 1. 32 crisp opaque exterior shell splats (radius ~ 0.08, opacity = 0.95)
        for i in 0..32 {
            let ang = (i as f32 / 32.0) * std::f32::consts::TAU;
            let p = Vec3::new(ang.cos() * 1.2, ((i % 4) as f32 - 1.5) * 0.3, ang.sin() * 1.2);
            splats.push(SplatGpu::new(
                p,
                0.95,
                [0.0064, 0.0, 0.0, 0.0064, 0.0, 0.0064],
                [230, ((i * 37) % 255) as u8, 80],
                0,
                1,
                FootprintShape::SoftGaussian,
                0,
                p.normalize_or_zero(),
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
        }
        // 2. 16 huge faint mist floaters (`opacity = 0.06`, `radius = 2.0` -> naive `opacity * radius = 0.12` > shell `0.95 * 0.08 = 0.076`!)
        // Naive `opacity * max_axis_radius` would mistakenly pick ALL 16 floaters over the crisp exterior shell!
        for i in 0..16 {
            let p = Vec3::new((i as f32 - 8.0) * 0.15, 0.0, 0.0);
            splats.push(SplatGpu::new(
                p,
                0.06,
                [4.0, 0.0, 0.0, 4.0, 0.0, 4.0],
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

        let keep = prune_indices_evidence_guided(&splats, 32, &PruneConfig::default());
        let shell_kept = keep.iter().filter(|&&idx| idx < 32).count();
        assert!(
            shell_kept >= 28,
            "evidence-guided pruning must preserve crisp exterior shell over huge low-opacity floaters (kept {shell_kept}/32)"
        );
    }

    #[test]
    fn structure_tensor_selective_3x3_probe_triggers_only_on_high_frequency_edges() {
        let w = 32u32;
        let h = 32u32;
        let mut rgba = vec![40u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        // Sharp bright vertical edge at x >= 16
        for y in 0..h {
            for x in 16..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = 240;
                rgba[i + 1] = 220;
                rgba[i + 2] = 60;
            }
        }
        let st = StructureTensorMap::from_rgba8(w, h, &rgba);
        assert!(
            !st.should_subdivide_3x3_rgba8(&rgba, 6, 16, 4, 0.12),
            "smooth background must NOT subdivide"
        );
        assert!(
            st.should_subdivide_3x3_rgba8(&rgba, 16, 16, 4, 0.12),
            "sharp texture edge MUST trigger 3x3 probe subdivision"
        );
    }
}
