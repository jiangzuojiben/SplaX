//! Niantic SPZ (v2 & v3) compressed 3D Gaussian Splat codec (GZip-wrapped fixed-point binary).
//!
//! Layout follows Niantic `nianticlabs/spz` (`load-spz.cc`):
//! - 16-byte header: `magic = 0x5053474E ("NGSP")`, `version` (`2` or `3`), `num_points`,
//!   `sh_degree` (`0..=3`), `fractional_bits` (default 12), `flags`, `reserved`.
//! - Non-interleaved streams:
//!   1. `positions`: `num_points * 9` bytes (3 × 24-bit signed LE fixed-point, scaled by `2^fractional_bits`)
//!   2. `alphas`:    `num_points * 1` byte  (u8 `[0..255]`, `alpha = byte / 255.0`)
//!   3. `colors`:    `num_points * 3` bytes (u8 RGB via SPZ `color_scale = 0.15` DC mapping)
//!   4. `scales`:    `num_points * 3` bytes (u8 log-scale `(ln(s) + 10.0) * 16.0`)
//!   5. `rotations`: v2 = `num_points * 3` bytes (8-bit `x, y, z`, positive `w` reconstructed),
//!                   v3 = `num_points * 4` bytes (Smallest Three: 2-bit largest index + 3 × 10-bit signed)
//!   6. `sh`:        `num_points * sh_dim(sh_degree) * 3` bytes (validated & skipped when degree > 0).

use crate::codecs::{
    CoordSystem, MAX_IMPORT_SPLATS, convert_pos, convert_quat, splat_from_gaussian,
    splat_to_gaussian,
};
use engine_splat::types::{FootprintShape, SplatGpu, SplatShData, WorldBuffer};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use glam::{Quat, Vec3};
use std::io::{Read, Write};

const OPENCV_YDOWN_SH_SIGNS: [f32; 15] = [
    -1.0, -1.0, 1.0,
    -1.0, 1.0, 1.0, -1.0, 1.0,
    -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0,
];

const SPZ_MAGIC: u32 = 0x5053_474E; // "NGSP" little-endian
const SH_C0: f32 = 0.28209479177387814;
const SPZ_COLOR_SCALE: f32 = 0.15;
const SQRT1_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// Hard cap on decompressed SPZ payload size to prevent gzip zip-bomb OOM (256 MiB).
const MAX_DECOMPRESSED_SPZ_BYTES: usize = 256 * 1024 * 1024;

#[inline]
fn sh_coeffs_for_degree(deg: u8) -> Option<usize> {
    match deg {
        0 => Some(0),
        1 => Some(3),
        2 => Some(8),
        3 => Some(15),
        _ => None,
    }
}

/// Encode `splats` (SH0 only) to Niantic SPZ binary (v2 or v3, GZip-compressed).
pub fn encode_spz(
    splats: &[SplatGpu],
    version: u32,
    fractional_bits: u8,
    coord: CoordSystem,
    morton_sort: bool,
) -> Result<Vec<u8>, String> {
    encode_spz_with_sh(splats, None, version, fractional_bits, coord, morton_sort)
}

/// Encode `splats` plus optional quantized `SplatShData` (SH1-3) to Niantic SPZ binary (v2 or v3).
pub fn encode_spz_with_sh(
    splats: &[SplatGpu],
    sh: Option<&SplatShData>,
    version: u32,
    fractional_bits: u8,
    coord: CoordSystem,
    morton_sort: bool,
) -> Result<Vec<u8>, String> {
    if splats.is_empty() {
        return Err("Cannot encode empty splat buffer to SPZ".to_string());
    }
    let ver = match version {
        2 => 2u32,
        3 => 3u32,
        other => return Err(format!("Unsupported SPZ export version {other} (supported: 2 or 3)")),
    };
    let frac_bits = fractional_bits.clamp(4, 16);
    let scale_pos = (1u32 << frac_bits) as f32;

    let sh_active = sh.filter(|s| s.degree > 0 && s.splat_count() == splats.len());
    let sh_degree = sh_active.map(|s| s.degree.min(3)).unwrap_or(0);
    let sh_dim = sh_coeffs_for_degree(sh_degree).unwrap_or(0);
    let sh_bps = sh_dim * 3;

    // Track original indices when sorting so SH rows follow the exact Morton permutation.
    let mut order: Vec<usize> = (0..splats.len()).collect();
    if morton_sort {
        let (bmin, bmax) = engine_splat::types::compute_bounds(splats);
        let span = (bmax - bmin).max(Vec3::splat(1e-4));
        let mut keyed: Vec<(u64, usize)> = splats
            .iter()
            .enumerate()
            .map(|(idx, sp)| {
                let p = ((sp.position() - bmin) / span).clamp(Vec3::ZERO, Vec3::ONE);
                let x = (p.x * 1023.0).round() as u32;
                let y = (p.y * 1023.0).round() as u32;
                let z = (p.z * 1023.0).round() as u32;
                let part = |n: u32| -> u64 {
                    let n = n & 0x3FF;
                    let mut res = 0u64;
                    for b in 0..10 {
                        res |= (((n >> b) & 1) as u64) << (3 * b);
                    }
                    res
                };
                (part(x) | (part(y) << 1) | (part(z) << 2), idx)
            })
            .collect();
        keyed.sort_unstable_by_key(|&(k, i)| (k, i));
        order = keyed.into_iter().map(|(_, i)| i).collect();
    }
    let work: Vec<SplatGpu> = if morton_sort {
        order.iter().map(|&i| splats[i]).collect()
    } else {
        splats.to_vec()
    };
    let n = work.len();
    let rot_stride = if ver == 2 { 3 } else { 4 };
    let total_raw = 16usize
        .saturating_add(n.saturating_mul(9 + 1 + 3 + 3 + rot_stride + sh_bps));
    let mut raw = Vec::with_capacity(total_raw);

    // 16-byte header
    raw.extend_from_slice(&SPZ_MAGIC.to_le_bytes());
    raw.extend_from_slice(&ver.to_le_bytes());
    raw.extend_from_slice(&(n as u32).to_le_bytes());
    raw.push(sh_degree);
    raw.push(frac_bits);
    raw.push(0u8); // flags
    raw.push(0u8); // reserved

    let mut positions = Vec::with_capacity(n * 9);
    let mut alphas = Vec::with_capacity(n);
    let mut colors = Vec::with_capacity(n * 3);
    let mut scales = Vec::with_capacity(n * 3);
    let mut rotations = Vec::with_capacity(n * rot_stride);

    for s in &work {
        let (pos, sc, mut q, rgb, op) = splat_to_gaussian(s, coord);

        // 1. Positions: 24-bit signed fixed point
        for c in [pos.x, pos.y, pos.z] {
            let fixed = (c * scale_pos).round().clamp(-8_388_607.0, 8_388_607.0) as i32;
            let bytes = fixed.to_le_bytes();
            positions.extend_from_slice(&bytes[0..3]);
        }

        // 2. Alpha: u8 [0..255]
        alphas.push((op.clamp(0.0, 1.0) * 255.0).round() as u8);

        // 3. Color: SPZ DC encoding `(f_dc * 0.15 + 0.5) * 255`
        for ch in rgb {
            let rgb01 = ch as f32 / 255.0;
            let f_dc = (rgb01 - 0.5) / SH_C0;
            let enc = ((f_dc * SPZ_COLOR_SCALE + 0.5) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            colors.push(enc);
        }

        // 4. Scales: 8-bit log scale `(ln(s) + 10.0) * 16.0`
        for c in [sc.x, sc.y, sc.z] {
            let log_s = c.max(1e-5).ln();
            let enc = ((log_s + 10.0) * 16.0).round().clamp(0.0, 255.0) as u8;
            scales.push(enc);
        }

        // 5. Rotations
        q = q.normalize();
        if !q.is_finite() {
            q = Quat::IDENTITY;
        }
        if ver == 2 {
            if q.w < 0.0 {
                q = -q;
            }
            for c in [q.x, q.y, q.z] {
                let b = ((c.clamp(-1.0, 1.0) + 1.0) * 127.5)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                rotations.push(b);
            }
        } else {
            let packed = pack_quat_smallest_three_v3(q);
            rotations.extend_from_slice(&packed.to_le_bytes());
        }
    }

    raw.extend_from_slice(&positions);
    raw.extend_from_slice(&alphas);
    raw.extend_from_slice(&colors);
    raw.extend_from_slice(&scales);
    raw.extend_from_slice(&rotations);

    if let Some(sh_data) = sh_active {
        let mut sh_out = Vec::with_capacity(n * sh_bps);
        let flip = coord == CoordSystem::OpenCvYDown;
        for &src_idx in &order {
            let row = &sh_data.coeffs_u8[src_idx * sh_bps..(src_idx + 1) * sh_bps];
            for j in 0..sh_dim {
                let sign = if flip { OPENCV_YDOWN_SH_SIGNS[j] } else { 1.0 };
                for c in 0..3 {
                    let q = row[j * 3 + c];
                    let f = SplatShData::dequantize_coeff(q, sh_data.scale) * sign;
                    sh_out.push(SplatShData::quantize_coeff(f, 1.0));
                }
            }
        }
        raw.extend_from_slice(&sh_out);
    }

    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw)
        .map_err(|e| format!("Failed to gzip-compress SPZ payload: {e}"))?;
    enc.finish()
        .map_err(|e| format!("Failed to finalize SPZ gzip stream: {e}"))
}

/// Decode a Niantic SPZ binary stream (supports gzip-compressed or raw uncompressed v2 & v3).
pub fn decode_spz(
    name: impl Into<String>,
    bytes: &[u8],
    coord: CoordSystem,
) -> Result<WorldBuffer, String> {
    if bytes.len() < 16 {
        return Err("SPZ file too small (< 16 bytes)".to_string());
    }

    // Automatically handle gzip-wrapped SPZ (standard) or raw uncompressed NGSP buffer
    let decompressed: Vec<u8> = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut decoder = GzDecoder::new(bytes);
        let mut out = Vec::new();
        let mut limited = (&mut decoder).take((MAX_DECOMPRESSED_SPZ_BYTES + 1) as u64);
        limited
            .read_to_end(&mut out)
            .map_err(|e| format!("Failed to decompress SPZ gzip stream: {e}"))?;
        if out.len() > MAX_DECOMPRESSED_SPZ_BYTES {
            return Err("SPZ decompressed payload exceeds 256 MiB safety limit".to_string());
        }
        out
    } else {
        bytes.to_vec()
    };

    decode_spz_uncompressed(name, &decompressed, coord)
}

pub(crate) fn decode_spz_uncompressed(
    name: impl Into<String>,
    raw: &[u8],
    coord: CoordSystem,
) -> Result<WorldBuffer, String> {
    if raw.len() < 16 {
        return Err("SPZ payload truncated before 16-byte header".to_string());
    }
    let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    if magic != SPZ_MAGIC {
        return Err(format!(
            "Invalid SPZ magic 0x{magic:08X} (expected 0x{SPZ_MAGIC:08X} 'NGSP')"
        ));
    }
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    if version != 2 && version != 3 {
        return Err(format!(
            "Unsupported SPZ version {version} (supported: v2 and v3)"
        ));
    }
    let num_points = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    if num_points == 0 {
        return Err("SPZ contains zero points".to_string());
    }
    if num_points > MAX_IMPORT_SPLATS {
        return Err(format!(
            "SPZ num_points {num_points} exceeds safety cap {MAX_IMPORT_SPLATS}"
        ));
    }
    let sh_degree = raw[12];
    let sh_dim = sh_coeffs_for_degree(sh_degree)
        .ok_or_else(|| format!("Invalid SPZ sh_degree {sh_degree} (expected 0..=3)"))?;
    let fractional_bits = raw[13];
    if fractional_bits > 24 {
        return Err(format!("Invalid SPZ fractional_bits {fractional_bits}"));
    }
    let inv_scale_pos = 1.0f32 / ((1u32 << fractional_bits) as f32);

    let rot_stride = if version == 2 { 3usize } else { 4usize };
    let pos_bytes = num_points.checked_mul(9).ok_or("SPZ size overflow")?;
    let alpha_bytes = num_points;
    let color_bytes = num_points.checked_mul(3).ok_or("SPZ size overflow")?;
    let scale_bytes = num_points.checked_mul(3).ok_or("SPZ size overflow")?;
    let rot_bytes = num_points
        .checked_mul(rot_stride)
        .ok_or("SPZ size overflow")?;
    let sh_bytes = num_points
        .checked_mul(sh_dim)
        .and_then(|v| v.checked_mul(3))
        .ok_or("SPZ size overflow")?;

    let expected_len = 16usize
        .checked_add(pos_bytes)
        .and_then(|v| v.checked_add(alpha_bytes))
        .and_then(|v| v.checked_add(color_bytes))
        .and_then(|v| v.checked_add(scale_bytes))
        .and_then(|v| v.checked_add(rot_bytes))
        .and_then(|v| v.checked_add(sh_bytes))
        .ok_or("SPZ total byte length overflow")?;

    if raw.len() < expected_len {
        return Err(format!(
            "SPZ payload truncated: got {} bytes, expected at least {expected_len}",
            raw.len()
        ));
    }

    let mut cur = 16usize;
    let pos_slice = &raw[cur..cur + pos_bytes];
    cur += pos_bytes;
    let alpha_slice = &raw[cur..cur + alpha_bytes];
    cur += alpha_bytes;
    let color_slice = &raw[cur..cur + color_bytes];
    cur += color_bytes;
    let scale_slice = &raw[cur..cur + scale_bytes];
    cur += scale_bytes;
    let rot_slice = &raw[cur..cur + rot_bytes];
    cur += rot_bytes;
    let sh_slice = &raw[cur..cur + sh_bytes];

    let mut splats = Vec::with_capacity(num_points);
    let mut decoded_scales = Vec::with_capacity(num_points);
    for i in 0..num_points {
        // 1. Positions (signed 24-bit LE fixed-point)
        let pb = i * 9;
        let px = read_i24_le(&pos_slice[pb..pb + 3]) as f32 * inv_scale_pos;
        let py = read_i24_le(&pos_slice[pb + 3..pb + 6]) as f32 * inv_scale_pos;
        let pz = read_i24_le(&pos_slice[pb + 6..pb + 9]) as f32 * inv_scale_pos;
        let pos = convert_pos(Vec3::new(px, py, pz), coord);

        // 2. Alpha
        let opacity = alpha_slice[i] as f32 / 255.0;

        // 3. Colors (SPZ DC -> sRGB u8)
        let cb = i * 3;
        let mut rgb = [0u8; 3];
        for c in 0..3 {
            let f_dc = (color_slice[cb + c] as f32 / 255.0 - 0.5) / SPZ_COLOR_SCALE;
            let rgb01 = (0.5 + SH_C0 * f_dc).clamp(0.0, 1.0);
            rgb[c] = (rgb01 * 255.0).round() as u8;
        }

        // 4. Scales
        let sb = i * 3;
        let scale = Vec3::new(
            (scale_slice[sb] as f32 / 16.0 - 10.0).exp(),
            (scale_slice[sb + 1] as f32 / 16.0 - 10.0).exp(),
            (scale_slice[sb + 2] as f32 / 16.0 - 10.0).exp(),
        )
        .clamp(Vec3::splat(1e-4), Vec3::splat(20.0));

        // 5. Rotations
        let rb = i * rot_stride;
        let q_raw = if version == 2 {
            let qx = (rot_slice[rb] as f32 / 127.5) - 1.0;
            let qy = (rot_slice[rb + 1] as f32 / 127.5) - 1.0;
            let qz = (rot_slice[rb + 2] as f32 / 127.5) - 1.0;
            let qw = (1.0 - (qx * qx + qy * qy + qz * qz)).max(0.0).sqrt();
            Quat::from_xyzw(qx, qy, qz, qw).normalize()
        } else {
            let packed = u32::from_le_bytes(rot_slice[rb..rb + 4].try_into().unwrap());
            unpack_quat_smallest_three_v3(packed)
        };
        let quat = convert_quat(q_raw, coord);

        decoded_scales.push(scale);
        splats.push(splat_from_gaussian(
            pos,
            scale,
            quat,
            rgb,
            opacity,
            FootprintShape::SoftGaussian,
            (i & 0xFF) as u8,
        ));
    }

    crate::codecs::normal_orient::orient_and_denoise_inferred_normals(&mut splats, &decoded_scales);

    let mut wb = WorldBuffer::from_splats(name, splats);
    if sh_degree > 0 && sh_bytes > 0 {
        let bps = sh_dim * 3;
        let mut coeffs = sh_slice.to_vec();
        if coord == CoordSystem::OpenCvYDown {
            for row in coeffs.chunks_exact_mut(bps) {
                for j in 0..sh_dim {
                    if OPENCV_YDOWN_SH_SIGNS[j] < 0.0 {
                        for c in 0..3 {
                            let val = -SplatShData::dequantize_coeff(row[j * 3 + c], 1.0);
                            row[j * 3 + c] = SplatShData::quantize_coeff(val, 1.0);
                        }
                    }
                }
            }
        }
        wb.sh = SplatShData {
            degree: sh_degree,
            scale: 1.0,
            coeffs_u8: coeffs,
        };
    }
    Ok(wb)
}

#[inline]
fn read_i24_le(b: &[u8]) -> i32 {
    let raw = (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16);
    if (raw & 0x0080_0000) != 0 {
        (raw | 0xFF00_0000) as i32
    } else {
        raw as i32
    }
}

/// Official Niantic SPZ v3 "Smallest Three" 32-bit quaternion packer.
///
/// Exact `nianticlabs/spz` bit layout:
/// - Bits `30..31`: `largest` component index (`0=x, 1=y, 2=z, 3=w`)
/// - Bits `20..29`: first remaining component (`i != largest`, lowest `i`) — `[sign:1 | mag:9]`
/// - Bits `10..19`: second remaining component — `[sign:1 | mag:9]`
/// - Bits `0..9`:   third remaining component (highest `i != largest`) — `[sign:1 | mag:9]`
#[inline]
pub fn pack_quat_smallest_three_v3(q_in: Quat) -> u32 {
    let q = crate::codecs::safe_normalize_quat(q_in);
    let mut comps = [q.x, q.y, q.z, q.w];
    let mut largest = 0usize;
    for i in 1..4 {
        if comps[i].abs() > comps[largest].abs() {
            largest = i;
        }
    }
    if comps[largest] < 0.0 {
        for c in &mut comps {
            *c = -*c;
        }
    }
    let mut packed: u32 = largest as u32;
    for (i, &c) in comps.iter().enumerate() {
        if i == largest {
            continue;
        }
        let neg = u32::from(c < 0.0);
        let mag = ((c.abs() / SQRT1_2) * 511.0).round().clamp(0.0, 511.0) as u32;
        let field = (neg << 9) | (mag & 0x1ff);
        packed = (packed << 10) | field;
    }
    packed
}

/// Official Niantic SPZ v3 "Smallest Three" 32-bit quaternion unpacker.
#[inline]
pub fn unpack_quat_smallest_three_v3(packed: u32) -> Quat {
    let largest = ((packed >> 30) & 0x3) as usize;
    let mut comps = [0.0f32; 4];
    let mut sum_sq = 0.0f32;
    let mut comp = packed;
    for i in (0..4).rev() {
        if i == largest {
            continue;
        }
        let field = comp & 0x3ff;
        comp >>= 10;
        let neg = (field >> 9) != 0;
        let mag = (field & 0x1ff) as f32 / 511.0 * SQRT1_2;
        let val = if neg { -mag } else { mag };
        comps[i] = val;
        sum_sq += val * val;
    }
    comps[largest] = (1.0 - sum_sq).max(0.0).sqrt();
    crate::codecs::safe_normalize_quat(Quat::from_xyzw(comps[0], comps[1], comps[2], comps[3]))
}
