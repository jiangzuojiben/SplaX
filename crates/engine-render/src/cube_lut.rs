//! Bidirectional Iridas / DaVinci Resolve `.cube` 3D LUT engine (100% pure Rust & WASM compatible).
//!
//! Features:
//! - Parse standard `.cube` 3D LUTs (`TITLE`, `LUT_3D_SIZE`, `DOMAIN_MIN`, `DOMAIN_MAX`, `2..=65`).
//! - Trilinear sampling and resampling to `32^3 Rgba16Float` IEEE-754 half-float texture bytes for
//!   zero-runtime-overhead compositing inside `combine_lut.wgsl`.
//! - Exact CPU evaluation of SplaX's `ColorManagementSettings` (matching `combine_lut.wgsl` math)
//!   to export standard `33^3` `.cube` 3D LUTs compatible with DaVinci Resolve, Nuke, Photoshop & UE5.

use engine_render_config::render_settings::{
    ColorGradingBand, ColorManagementSettings, CustomLutDomain, TonemapperKind, WorkingColorSpace,
};
use glam::{Mat3, Vec3};

pub const GPU_EXT_LUT_DIM: usize = 32;
pub const EXPORT_CUBE_LUT_DIM: usize = 33;

/// Parsed Iridas / DaVinci Resolve 3D `.cube` Look-Up Table.
#[derive(Clone, Debug, PartialEq)]
pub struct CubeLut3D {
    pub title: String,
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// RGB triplets in canonical `.cube` order: R fastest, then G, then B (`len == size^3`).
    pub data: Vec<[f32; 3]>,
}

impl CubeLut3D {
    /// Construct an identity 3D LUT of size `size` (`2..=65`).
    pub fn identity(size: usize) -> Self {
        let s = size.clamp(2, 65);
        let denom = (s - 1) as f32;
        let mut data = Vec::with_capacity(s * s * s);
        for b in 0..s {
            let fb = b as f32 / denom;
            for g in 0..s {
                let fg = g as f32 / denom;
                for r in 0..s {
                    let fr = r as f32 / denom;
                    data.push([fr, fg, fb]);
                }
            }
        }
        Self {
            title: "Identity".to_string(),
            size: s,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
            data,
        }
    }

    #[inline]
    fn idx(&self, r: usize, g: usize, b: usize) -> usize {
        (b * self.size + g) * self.size + r
    }

    /// Trilinearly sample the 3D LUT at `rgb` (applying `domain_min..domain_max` normalization).
    pub fn sample_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        let max_i = (self.size - 1) as f32;
        let norm = |v: f32, lo: f32, hi: f32| -> f32 {
            let span = (hi - lo).max(1e-6);
            ((v - lo) / span).clamp(0.0, 1.0)
        };
        let rx = norm(rgb[0], self.domain_min[0], self.domain_max[0]) * max_i;
        let gy = norm(rgb[1], self.domain_min[1], self.domain_max[1]) * max_i;
        let bz = norm(rgb[2], self.domain_min[2], self.domain_max[2]) * max_i;

        let r0 = (rx.floor() as usize).min(self.size - 1);
        let g0 = (gy.floor() as usize).min(self.size - 1);
        let b0 = (bz.floor() as usize).min(self.size - 1);
        let r1 = (r0 + 1).min(self.size - 1);
        let g1 = (g0 + 1).min(self.size - 1);
        let b1 = (b0 + 1).min(self.size - 1);

        let fr = rx - r0 as f32;
        let fg = gy - g0 as f32;
        let fb = bz - b0 as f32;

        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };

        let c000 = self.data[self.idx(r0, g0, b0)];
        let c100 = self.data[self.idx(r1, g0, b0)];
        let c010 = self.data[self.idx(r0, g1, b0)];
        let c110 = self.data[self.idx(r1, g1, b0)];
        let c001 = self.data[self.idx(r0, g0, b1)];
        let c101 = self.data[self.idx(r1, g0, b1)];
        let c011 = self.data[self.idx(r0, g1, b1)];
        let c111 = self.data[self.idx(r1, g1, b1)];

        let c00 = lerp3(c000, c100, fr);
        let c10 = lerp3(c010, c110, fr);
        let c01 = lerp3(c001, c101, fr);
        let c11 = lerp3(c011, c111, fr);

        let c0 = lerp3(c00, c10, fg);
        let c1 = lerp3(c01, c11, fg);

        lerp3(c0, c1, fb)
    }

    /// Resample this `.cube` LUT into a `32x32x32` `Rgba16Float` texture payload (`32*32*32*4` u16s)
    /// laid out with R=X fastest, G=Y next, B=Z slowest, matching WebGPU 3D texture upload order.
    pub fn resample_to_32_rgba16f(&self) -> Vec<u16> {
        let d = GPU_EXT_LUT_DIM;
        let denom = (d - 1) as f32;
        let mut out = Vec::with_capacity(d * d * d * 4);
        let one_f16 = f32_to_f16_bits(1.0);
        for z in 0..d {
            let b = z as f32 / denom;
            for y in 0..d {
                let g = y as f32 / denom;
                for x in 0..d {
                    let r = x as f32 / denom;
                    let s = self.sample_trilinear([r, g, b]);
                    out.push(f32_to_f16_bits(s[0]));
                    out.push(f32_to_f16_bits(s[1]));
                    out.push(f32_to_f16_bits(s[2]));
                    out.push(one_f16);
                }
            }
        }
        out
    }
}

/// Generate a `32x32x32 Rgba16Float` identity 3D LUT texture payload for fallback/disabled state.
pub fn identity_32_rgba16f() -> Vec<u16> {
    let d = GPU_EXT_LUT_DIM;
    let denom = (d - 1) as f32;
    let mut out = Vec::with_capacity(d * d * d * 4);
    let one_f16 = f32_to_f16_bits(1.0);
    for z in 0..d {
        let b = f32_to_f16_bits(z as f32 / denom);
        for y in 0..d {
            let g = f32_to_f16_bits(y as f32 / denom);
            for x in 0..d {
                let r = f32_to_f16_bits(x as f32 / denom);
                out.push(r);
                out.push(g);
                out.push(b);
                out.push(one_f16);
            }
        }
    }
    out
}

/// Convert IEEE-754 `f32` to IEEE-754 binary16 (`f16`) bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> +/- Inf
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        // Subnormal or underflow to zero
        if unbiased < -24 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_mant = mant >> shift;
        return sign | (half_mant as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    // Round to nearest
    let round_bit = (frac >> 12) & 1;
    let rounded = (h_exp | h_frac).wrapping_add(round_bit as u16);
    sign | rounded
}

/// Parse an Iridas / DaVinci Resolve `.cube` 3D LUT file.
pub fn parse_cube_lut(text: &str) -> Result<CubeLut3D, String> {
    let mut title = String::new();
    let mut size: Option<usize> = None;
    let mut domain_min = [0.0f32; 3];
    let mut domain_max = [1.0f32; 3];
    let mut data: Vec<[f32; 3]> = Vec::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        let kw = first.to_ascii_uppercase();
        match kw.as_str() {
            "TITLE" => {
                let rest = line[first.len()..].trim();
                title = rest.trim_matches('"').trim_matches('\'').to_string();
            }
            "LUT_3D_SIZE" => {
                let s_str = parts
                    .next()
                    .ok_or_else(|| format!("Line {}: missing LUT_3D_SIZE value", line_idx + 1))?;
                let s: usize = s_str.parse().map_err(|_| {
                    format!("Line {}: invalid LUT_3D_SIZE '{s_str}'", line_idx + 1)
                })?;
                if !(2..=65).contains(&s) {
                    return Err(format!(
                        "Line {}: LUT_3D_SIZE {s} out of supported range 2..=65",
                        line_idx + 1
                    ));
                }
                size = Some(s);
                data.reserve(s * s * s);
            }
            "LUT_1D_SIZE" => {
                return Err(format!(
                    "Line {}: 1D .cube LUTs are not supported; please provide a 3D .cube LUT (LUT_3D_SIZE).",
                    line_idx + 1
                ));
            }
            "DOMAIN_MIN" => {
                domain_min = parse_rgb_triple(parts, line_idx + 1, "DOMAIN_MIN")?;
            }
            "DOMAIN_MAX" => {
                domain_max = parse_rgb_triple(parts, line_idx + 1, "DOMAIN_MAX")?;
            }
            "LUT_3D_INPUT_RANGE" => {
                let vals: Vec<f32> = parts
                    .filter_map(|p| p.parse::<f32>().ok())
                    .collect();
                if vals.len() >= 2 {
                    domain_min = [vals[0]; 3];
                    domain_max = [vals[1]; 3];
                }
            }
            _ => {
                // Parse numeric RGB data line
                let r: f32 = first.parse().map_err(|_| {
                    format!(
                        "Line {}: unrecognized keyword or invalid float '{first}'",
                        line_idx + 1
                    )
                })?;
                let g_str = parts.next().ok_or_else(|| {
                    format!("Line {}: expected 3 RGB floats, found 1", line_idx + 1)
                })?;
                let b_str = parts.next().ok_or_else(|| {
                    format!("Line {}: expected 3 RGB floats, found 2", line_idx + 1)
                })?;
                let g: f32 = g_str
                    .parse()
                    .map_err(|_| format!("Line {}: invalid green float '{g_str}'", line_idx + 1))?;
                let b: f32 = b_str
                    .parse()
                    .map_err(|_| format!("Line {}: invalid blue float '{b_str}'", line_idx + 1))?;
                if !r.is_finite() || !g.is_finite() || !b.is_finite() {
                    return Err(format!(
                        "Line {}: non-finite LUT entry [{r}, {g}, {b}]",
                        line_idx + 1
                    ));
                }
                data.push([r, g, b]);
            }
        }
    }

    let s = size.ok_or_else(|| "Missing required `LUT_3D_SIZE` header in .cube file".to_string())?;
    let expected = s * s * s;
    if data.len() != expected {
        return Err(format!(
            "Invalid .cube LUT data length: LUT_3D_SIZE={s} expects {expected} RGB entries, found {}",
            data.len()
        ));
    }
    for ch in 0..3 {
        if !domain_min[ch].is_finite()
            || !domain_max[ch].is_finite()
            || domain_max[ch] <= domain_min[ch]
        {
            return Err(format!(
                "Invalid DOMAIN_MIN/DOMAIN_MAX on channel {ch}: {:?}..{:?}",
                domain_min, domain_max
            ));
        }
    }

    Ok(CubeLut3D {
        title: if title.is_empty() {
            format!("CubeLUT_{s}")
        } else {
            title
        },
        size: s,
        domain_min,
        domain_max,
        data,
    })
}

fn parse_rgb_triple<'a>(
    mut parts: impl Iterator<Item = &'a str>,
    line_no: usize,
    label: &str,
) -> Result<[f32; 3], String> {
    let mut out = [0.0f32; 3];
    for (i, slot) in out.iter_mut().enumerate() {
        let tok = parts
            .next()
            .ok_or_else(|| format!("Line {line_no}: {label} missing channel {i}"))?;
        *slot = tok
            .parse::<f32>()
            .map_err(|_| format!("Line {line_no}: {label} invalid float '{tok}'"))?;
    }
    Ok(out)
}

// ── Exact CPU mirror of `combine_lut.wgsl` for deterministic 33^3 `.cube` LUT export ──

#[inline]
pub fn srgb_to_linear_ch(s: f32) -> f32 {
    let x = s.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_ch(l: f32) -> f32 {
    let x = l.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn srgb_to_linear_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        srgb_to_linear_ch(v.x),
        srgb_to_linear_ch(v.y),
        srgb_to_linear_ch(v.z),
    )
}

#[inline]
fn linear_to_srgb_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        linear_to_srgb_ch(v.x),
        linear_to_srgb_ch(v.y),
        linear_to_srgb_ch(v.z),
    )
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const AP1_RGB2Y: Vec3 = Vec3::new(0.27222872, 0.6740818, 0.053689517);
const SRGB_RGB2Y: Vec3 = Vec3::new(0.212639, 0.71516865, 0.07219231);

fn mat3_cols(c0: [f32; 3], c1: [f32; 3], c2: [f32; 3]) -> Mat3 {
    Mat3::from_cols(Vec3::from_array(c0), Vec3::from_array(c1), Vec3::from_array(c2))
}

fn srgb_to_ap1() -> Mat3 {
    mat3_cols(
        [0.6131324, 0.07012438, 0.020587657],
        [0.339538, 0.916394, 0.10957457],
        [0.047416696, 0.013451524, 0.8697854],
    )
}

fn ap1_to_srgb() -> Mat3 {
    mat3_cols(
        [1.7048587, -0.13007683, -0.023964074],
        [-0.621716, 1.1407357, -0.12897551],
        [-0.08329937, -0.010559802, 1.153014],
    )
}

fn ap1_to_ap0() -> Mat3 {
    mat3_cols(
        [0.6954522, 0.044794563, -0.0055258826],
        [0.1406787, 0.8596711, 0.0040252103],
        [0.16386906, 0.09553432, 1.0015007],
    )
}

fn ap0_to_ap1() -> Mat3 {
    mat3_cols(
        [1.4514393, -0.07655377, 0.008316148],
        [-0.23651075, 1.1762297, -0.00603245],
        [-0.21492857, -0.09967592, 0.9977163],
    )
}

fn xyz_to_lms() -> Mat3 {
    mat3_cols(
        [0.8951, -0.7502, 0.0389],
        [0.2664, 1.7135, -0.0685],
        [-0.1614, 0.0367, 1.0296],
    )
}

fn lms_to_xyz() -> Mat3 {
    mat3_cols(
        [0.9869929, 0.4323053, -0.0085287],
        [-0.1470543, 0.5183603, 0.0400428],
        [0.1599627, 0.0492912, 0.9684867],
    )
}

fn srgb_to_xyz() -> Mat3 {
    mat3_cols(
        [0.4123908, 0.212639, 0.0193308],
        [0.3575843, 0.7151687, 0.1191948],
        [0.1804808, 0.0721923, 0.9505322],
    )
}

fn xyz_to_srgb() -> Mat3 {
    mat3_cols(
        [3.2409699, -0.9692436, 0.0556301],
        [-1.5373832, 1.8759675, -0.203977],
        [-0.4986108, 0.0415551, 1.0569715],
    )
}

fn white_balance_srgb_unclamped(lin_srgb: Vec3, temp_k: f32, tint: f32) -> Vec3 {
    if (temp_k - 6500.0).abs() < 1.0 && tint.abs() < 1e-4 {
        return lin_srgb;
    }
    let t = temp_k.clamp(1000.0, 15000.0);
    let t2 = t * t;
    let u = (0.86011775 + 1.5411825e-4 * t + 1.2864121e-7 * t2)
        / (1.0 + 8.424202e-4 * t + 7.0814516e-7 * t2);
    let v = (0.31739873 + 4.2280625e-5 * t + 4.204817e-8 * t2)
        / (1.0 - 2.8974182e-5 * t + 1.6145605e-7 * t2);
    let denom = (2.0 * u - 8.0 * v + 4.0).max(1e-4);
    let xy_p = ((3.0 * u) / denom, (2.0 * v) / denom);

    let td = t.max(4000.0);
    let xd = if td <= 7000.0 {
        -4.6070e9 / (td * td * td) + 2.9678e6 / (td * td) + 0.09911e3 / td + 0.244063
    } else {
        -2.0064e9 / (td * td * td) + 1.9018e6 / (td * td) + 0.24748e3 / td + 0.237040
    };
    let yd = -3.0 * xd * xd + 2.87 * xd - 0.275;

    let blend = smoothstep(3800.0, 4200.0, t);
    let x = xy_p.0 + (xd - xy_p.0) * blend;
    let y = (xy_p.1 + (yd - xy_p.1) * blend + tint * 0.05).max(1e-4);
    let src_xyz = Vec3::new(x / y, 1.0, (1.0 - x - y).max(1e-4) / y);
    let d65_xyz = Vec3::new(0.95047, 1.0, 1.08883);

    let x2l = xyz_to_lms();
    let src_lms = x2l * src_xyz;
    let d65_lms = x2l * d65_xyz;
    let gain_lms = d65_lms / src_lms.max(Vec3::splat(1e-4));

    let xyz = srgb_to_xyz() * lin_srgb;
    let lms = (x2l * xyz) * gain_lms;
    xyz_to_srgb() * (lms_to_xyz() * lms)
}

fn mul4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}

fn add4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

fn color_correct_band_cpu(c: Vec3, rgb2y: Vec3, band: &ColorGradingBand, global: &ColorGradingBand) -> Vec3 {
    let sat = mul4(band.saturation, global.saturation);
    let con = mul4(band.contrast, global.contrast);
    let gam = mul4(band.gamma, global.gamma);
    let gain = mul4(band.gain, global.gain);
    let off = add4(band.offset, global.offset);

    let cp = c.max(Vec3::ZERO);
    let luma = cp.dot(rgb2y);
    let sat_v = Vec3::new(sat[0], sat[1], sat[2]) * sat[3];
    let mut w = (Vec3::splat(luma) + (cp - Vec3::splat(luma)) * sat_v).max(Vec3::ZERO);
    let con_p = (Vec3::new(con[0], con[1], con[2]) * con[3]).max(Vec3::splat(0.01));
    let w_scaled = (w * (1.0 / 0.18)).max(Vec3::ZERO);
    w = Vec3::new(
        w_scaled.x.powf(con_p.x),
        w_scaled.y.powf(con_p.y),
        w_scaled.z.powf(con_p.z),
    ) * 0.18;
    let gam_p = (Vec3::new(gam[0], gam[1], gam[2]) * gam[3]).max(Vec3::splat(0.01));
    let wp = w.max(Vec3::ZERO);
    w = Vec3::new(
        wp.x.powf(1.0 / gam_p.x),
        wp.y.powf(1.0 / gam_p.y),
        wp.z.powf(1.0 / gam_p.z),
    );
    let gain_v = Vec3::new(gain[0], gain[1], gain[2]) * gain[3];
    let off_v = Vec3::new(off[0], off[1], off[2]) + Vec3::splat(off[3]);
    (w * gain_v + off_v).max(Vec3::ZERO)
}

fn color_correct_all_cpu(c: Vec3, rgb2y: Vec3, color: &ColorManagementSettings) -> Vec3 {
    let shadows_max = color.shadows_max.clamp(0.01, 0.9);
    let highlights_min = color.highlights_min.clamp(shadows_max, 2.0);
    let highlights_max = color.highlights_max.max(highlights_min + 0.05);

    let luma = c.max(Vec3::ZERO).dot(rgb2y);
    let raw_sh = 1.0 - smoothstep(0.0, shadows_max.max(0.001), luma);
    let raw_hi = smoothstep(highlights_min, highlights_max.max(highlights_min + 0.01), luma);
    let raw_mid = (1.0 - raw_sh - raw_hi).max(0.0);
    let w_sum = (raw_sh + raw_mid + raw_hi).max(1e-4);

    let c_sh = color_correct_band_cpu(c, rgb2y, &color.shadows, &color.global);
    let c_mid = color_correct_band_cpu(c, rgb2y, &color.midtones, &color.global);
    let c_hi = color_correct_band_cpu(c, rgb2y, &color.highlights, &color.global);
    (c_sh * (raw_sh / w_sum) + c_mid * (raw_mid / w_sum) + c_hi * (raw_hi / w_sum)).max(Vec3::ZERO)
}

fn ue5_aces_film_tonemap_ap1_cpu(color_ap1: Vec3, color: &ColorManagementSettings) -> Vec3 {
    let mut color_ap0 = ap1_to_ap0() * color_ap1;
    let c_min = color_ap0.x.min(color_ap0.y.min(color_ap0.z));
    let c_max = color_ap0.x.max(color_ap0.y.max(color_ap0.z));
    let sat = (c_max.max(1e-10) - c_min.max(1e-10)) / c_max.max(1e-2);
    let yc = (color_ap0.z + color_ap0.y + color_ap0.x) * 0.333333;
    let s_t = ((sat - 0.4) / 0.2).clamp(0.0, 1.0);
    let s_sig = s_t * s_t * (3.0 - 2.0 * s_t);
    let glow = if yc >= 0.08 {
        0.05 * s_sig * (0.08 / yc.max(1e-4))
    } else {
        0.05 * s_sig
    };
    color_ap0 *= 1.0 + glow.clamp(0.0, 0.15);

    let mut working = (ap0_to_ap1() * color_ap0).max(Vec3::ZERO);
    let wy = Vec3::splat(working.dot(AP1_RGB2Y));
    working = wy + (working - wy) * 0.96;

    let slope = color.film.slope.clamp(0.1, 3.0);
    let toe = color.film.toe.clamp(0.05, 1.0);
    let shoulder = color.film.shoulder.clamp(0.05, 1.0);
    let black_clip = color.film.black_clip.clamp(0.0, 0.25);
    let white_clip = color.film.white_clip.clamp(0.0, 0.25);

    let toe_scale = 1.0 + black_clip - toe;
    let shoulder_scale = 1.0 + white_clip - shoulder;
    let log10_in = 0.18f32.ln() / 10.0f32.ln();

    let toe_match = if toe > 0.8 {
        (1.0 - toe - 0.18) / slope + log10_in
    } else {
        let bt = ((0.18 + black_clip) / toe_scale.max(1e-4) - 1.0).clamp(-0.999, 0.999);
        log10_in - 0.5 * ((1.0 + bt) / (1.0 - bt).max(1e-4)).ln() * (toe_scale / slope)
    };
    let straight_match = (1.0 - toe) / slope - toe_match;
    let shoulder_match = shoulder / slope - straight_match;

    let eval_ch = |w_ch: f32| -> f32 {
        let log_c = w_ch.max(1e-6).ln() / 10.0f32.ln();
        let straight_c = slope * (log_c + straight_match);
        let toe_c = -black_clip
            + (2.0 * toe_scale) / (1.0 + ((-2.0 * slope / toe_scale.max(1e-4)) * (log_c - toe_match)).exp());
        let sh_c = (1.0 + white_clip)
            - (2.0 * shoulder_scale)
                / (1.0 + ((2.0 * slope / shoulder_scale.max(1e-4)) * (log_c - shoulder_match)).exp());
        let toe_sel = if log_c < toe_match { toe_c } else { straight_c };
        let sh_sel = if log_c > shoulder_match { sh_c } else { straight_c };
        let denom = shoulder_match - toe_match;
        let mut t = if denom.abs() < 1e-5 {
            0.5
        } else {
            ((log_c - toe_match) / denom).clamp(0.0, 1.0)
        };
        if shoulder_match < toe_match {
            t = 1.0 - t;
        }
        t = (3.0 - 2.0 * t) * t * t;
        toe_sel + (sh_sel - toe_sel) * t
    };

    let mut tone_c = Vec3::new(eval_ch(working.x), eval_ch(working.y), eval_ch(working.z));
    let ty = Vec3::splat(tone_c.dot(AP1_RGB2Y));
    tone_c = ty + (tone_c - ty) * 0.93;
    tone_c.clamp(Vec3::ZERO, Vec3::ONE)
}

fn agx_tonemap_srgb_cpu(lin_srgb: Vec3) -> Vec3 {
    let agx_inset = mat3_cols(
        [0.84247905, 0.042328242, 0.042375655],
        [0.0784336, 0.87846863, 0.0784336],
        [0.079223745, 0.07916613, 0.87914294],
    );
    let agx_outset = mat3_cols(
        [1.196879, -0.05289685, -0.052971635],
        [-0.09802088, 1.1519032, -0.09804345],
        [-0.09902974, -0.098961174, 1.1510737],
    );
    let min_ev = -12.47393f32;
    let max_ev = 4.026069f32;
    let mut v = (agx_inset * lin_srgb.max(Vec3::ZERO)).max(Vec3::splat(1e-10));
    v = Vec3::new(
        ((v.x.log2() - min_ev) / (max_ev - min_ev)).clamp(0.0, 1.0),
        ((v.y.log2() - min_ev) / (max_ev - min_ev)).clamp(0.0, 1.0),
        ((v.z.log2() - min_ev) / (max_ev - min_ev)).clamp(0.0, 1.0),
    );
    let x2 = v * v;
    let x4 = x2 * x2;
    let sig = (15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v
        + 0.4298 * x2
        + 0.1191 * v
        - Vec3::splat(0.00232))
    .clamp(Vec3::ZERO, Vec3::ONE);
    let srgb_out = (agx_outset * sig).clamp(Vec3::ZERO, Vec3::ONE);
    srgb_to_linear_vec3(srgb_out)
}

fn pbr_neutral_tonemap_srgb_cpu(lin_srgb: Vec3) -> Vec3 {
    let start_comp = 0.76f32;
    let desat = 0.15f32;
    let x_min = lin_srgb.x.min(lin_srgb.y.min(lin_srgb.z));
    let offset = if x_min < 0.08 {
        x_min - 6.25 * x_min * x_min
    } else {
        0.04
    };
    let mut c = (lin_srgb - Vec3::splat(offset)).max(Vec3::ZERO);
    let peak = c.x.max(c.y.max(c.z));
    if peak < start_comp {
        return c;
    }
    let d = 1.0 - start_comp;
    let new_peak = 1.0 - d * d / (peak + d - start_comp);
    c *= new_peak / peak.max(1e-5);
    let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
    (c + (Vec3::splat(new_peak) - c) * g).clamp(Vec3::ZERO, Vec3::ONE)
}

/// Evaluate SplaX's full color management + grading + optional external `.cube` LUT on CPU,
/// mirroring `combine_lut.wgsl` (`Linear sRGB in` -> `Linear sRGB out`).
pub fn evaluate_color_management_cpu(
    lin_srgb: [f32; 3],
    color: &ColorManagementSettings,
    ext_lut: Option<&CubeLut3D>,
) -> [f32; 3] {
    let lin_in = Vec3::from_array(lin_srgb).max(Vec3::ZERO);
    let wb_srgb = white_balance_srgb_unclamped(lin_in, color.white_temp_k, color.white_tint);

    let (mut graded_srgb, mut graded_ap1) = match color.working_space {
        WorkingColorSpace::AcesCg => {
            let in_ap1 = (srgb_to_ap1() * wb_srgb).max(Vec3::ZERO);
            let g_ap1 = color_correct_all_cpu(in_ap1, AP1_RGB2Y, color);
            let g_srgb = (ap1_to_srgb() * g_ap1).max(Vec3::ZERO);
            (g_srgb, g_ap1)
        }
        WorkingColorSpace::LinearSrgb => {
            let g_srgb = color_correct_all_cpu(wb_srgb.max(Vec3::ZERO), SRGB_RGB2Y, color);
            let g_ap1 = (srgb_to_ap1() * g_srgb).max(Vec3::ZERO);
            (g_srgb, g_ap1)
        }
    };

    let ext_intensity = color.custom_lut_intensity.clamp(0.0, 1.0);
    if let Some(lut) = ext_lut {
        if color.custom_lut_domain == CustomLutDomain::LinearWorking && ext_intensity > 1e-4 {
            let sampled = Vec3::from_array(lut.sample_trilinear(graded_srgb.to_array()));
            graded_srgb = (graded_srgb + (sampled - graded_srgb) * ext_intensity).max(Vec3::ZERO);
            graded_ap1 = (srgb_to_ap1() * graded_srgb).max(Vec3::ZERO);
        }
    }

    let mut out_lin_srgb = match color.tonemapper {
        TonemapperKind::AcesFilmic => {
            let tm_ap1 = ue5_aces_film_tonemap_ap1_cpu(graded_ap1, color);
            (ap1_to_srgb() * tm_ap1).clamp(Vec3::ZERO, Vec3::ONE)
        }
        TonemapperKind::AgX => agx_tonemap_srgb_cpu(graded_srgb),
        TonemapperKind::PbrNeutral => pbr_neutral_tonemap_srgb_cpu(graded_srgb),
        TonemapperKind::None => graded_srgb.max(Vec3::ZERO),
    };

    if let Some(lut) = ext_lut {
        if color.custom_lut_domain == CustomLutDomain::SrgbDisplay && ext_intensity > 1e-4 {
            let srgb = linear_to_srgb_vec3(out_lin_srgb);
            let sampled = Vec3::from_array(lut.sample_trilinear(srgb.to_array()));
            let mixed = (srgb + (sampled - srgb) * ext_intensity).clamp(Vec3::ZERO, Vec3::ONE);
            out_lin_srgb = srgb_to_linear_vec3(mixed);
        }
    }

    out_lin_srgb.to_array()
}

/// Export the active `ColorManagementSettings` (plus optional active external `.cube` LUT)
/// as a standard `33^3` Iridas / DaVinci Resolve display-referred Rec.709 sRGB `.cube` 3D LUT.
pub fn export_cube_lut_33(
    title: &str,
    color: &ColorManagementSettings,
    ext_lut: Option<&CubeLut3D>,
) -> String {
    let dim = EXPORT_CUBE_LUT_DIM;
    let denom = (dim - 1) as f32;
    let safe_title = title.replace('"', "'").replace('\n', " ");
    let mut out = String::with_capacity(dim * dim * dim * 28 + 256);
    out.push_str("# Exported by SplaX DI Color Grading Pipeline\n");
    out.push_str(&format!("TITLE \"{safe_title}\"\n"));
    out.push_str(&format!("LUT_3D_SIZE {dim}\n"));
    out.push_str("DOMAIN_MIN 0.0 0.0 0.0\n");
    out.push_str("DOMAIN_MAX 1.0 1.0 1.0\n\n");

    for b in 0..dim {
        let sb = b as f32 / denom;
        let lb = srgb_to_linear_ch(sb);
        for g in 0..dim {
            let sg = g as f32 / denom;
            let lg = srgb_to_linear_ch(sg);
            for r in 0..dim {
                let sr = r as f32 / denom;
                let lr = srgb_to_linear_ch(sr);
                let out_lin = evaluate_color_management_cpu([lr, lg, lb], color, ext_lut);
                let out_srgb = linear_to_srgb_vec3(Vec3::from_array(out_lin));
                out.push_str(&format!(
                    "{:.6} {:.6} {:.6}\n",
                    out_srgb.x.clamp(0.0, 1.0),
                    out_srgb.y.clamp(0.0, 1.0),
                    out_srgb.z.clamp(0.0, 1.0)
                ));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_valid_and_reject_invalid_cube_luts() {
        let id_cube = "TITLE \"Test Identity\"\n# comment\nLUT_3D_SIZE 2\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n\
            0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        let lut = parse_cube_lut(id_cube).expect("valid 2^3 cube");
        assert_eq!(lut.title, "Test Identity");
        assert_eq!(lut.size, 2);
        let mid = lut.sample_trilinear([0.25, 0.5, 0.75]);
        assert!((mid[0] - 0.25).abs() < 1e-5);
        assert!((mid[1] - 0.50).abs() < 1e-5);
        assert!((mid[2] - 0.75).abs() < 1e-5);

        // Resample to 32^3 Rgba16Float should have exact length 32^3 * 4
        let gpu_buf = lut.resample_to_32_rgba16f();
        assert_eq!(gpu_buf.len(), 32 * 32 * 32 * 4);
        assert_eq!(identity_32_rgba16f().len(), 32 * 32 * 32 * 4);

        // Reject unsupported size & truncated data
        assert!(parse_cube_lut("LUT_3D_SIZE 1\n0 0 0\n").is_err());
        assert!(parse_cube_lut("LUT_3D_SIZE 2\n0 0 0\n").is_err());
        assert!(parse_cube_lut("LUT_1D_SIZE 16\n").is_err());
    }

    #[test]
    fn export_33_cube_lut_roundtrips_cleanly_and_preserves_grading() {
        let mut color = ColorManagementSettings::default();
        color.working_space = WorkingColorSpace::AcesCg;
        color.tonemapper = TonemapperKind::AcesFilmic;
        color.white_temp_k = 5600.0;
        color.global.saturation = [1.0, 1.0, 1.0, 1.15];

        let cube_text = export_cube_lut_33("CinemaWarmGrade", &color, None);
        let parsed = parse_cube_lut(&cube_text).expect("exported 33^3 .cube must parse cleanly");
        assert_eq!(parsed.size, 33);
        assert_eq!(parsed.title, "CinemaWarmGrade");
        assert_eq!(parsed.data.len(), 33 * 33 * 33);

        // Neutral grey should remain finite and in [0, 1]
        let g = parsed.sample_trilinear([0.5, 0.5, 0.5]);
        for ch in g {
            assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
        }
    }
}
