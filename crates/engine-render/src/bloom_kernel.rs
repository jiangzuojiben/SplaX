//! Fab / UE5-compatible HDR Convolution Bloom PSF kernel texture asset loader & built-in EXR generator.
//!
//! Supports:
//! - Linear 32-bit / 16-bit HDR OpenEXR (`.exr`) — Fab & Unreal Engine Convolution Bloom standard
//! - Linear Radiance RGBE HDR (`.hdr`)
//! - LDR `.png` / `.webp` / `.jpg` / `.bmp` (decoded sRGB -> linear `f32`)
//! - Energy-preserving area box downsampling for oversized Fab kernels (`> 1024x1024`) so
//!   WebGPU `Limits::default()` storage buffer bounds are always respected without aliasing central peaks.

use image::{DynamicImage, ImageFormat, Rgb32FImage};
use std::collections::hash_map::DefaultHasher;
use std::f32::consts::PI;
use std::hash::{Hash, Hasher};
use std::path::Path;

/// Maximum GPU-uploaded source kernel dimension (matches `BloomFftSize::High1024`).
/// Larger Fab `.exr` assets (e.g. `2048x2048` / `4096x4096`) are downsampled using
/// energy-preserving area averaging so the central Dirac peak flux is never lost.
pub const MAX_BLOOM_KERNEL_DIM: u32 = 1024;

/// Default authored resolution for the 5 built-in Fab-style OpenEXR kernel assets.
pub const BUILTIN_KERNEL_EXR_DIM: u32 = 256;

/// Decoded linear HDR RGBA32F convolution kernel ready for GPU upload.
#[derive(Clone, Debug)]
pub struct BloomKernelData {
    pub width: u32,
    pub height: u32,
    /// Row-major linear HDR `[r, g, b, 1.0]` texels (all finite & `>= 0.0`).
    pub rgba_f32: Vec<[f32; 4]>,
    /// Stable 64-bit content hash used to dirty-cache the GPU frequency spectrum.
    pub signature: u64,
    /// Human-readable asset URI or label.
    pub label: String,
}

impl BloomKernelData {
    pub fn from_rgba_f32(
        width: u32,
        height: u32,
        mut rgba_f32: Vec<[f32; 4]>,
        label: impl Into<String>,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let expected = (w as usize) * (h as usize);
        rgba_f32.resize(expected, [0.0, 0.0, 0.0, 1.0]);
        for px in &mut rgba_f32 {
            px[0] = sanitize_non_neg(px[0]);
            px[1] = sanitize_non_neg(px[1]);
            px[2] = sanitize_non_neg(px[2]);
            px[3] = 1.0;
        }
        let (final_w, final_h, final_pixels) = if w > MAX_BLOOM_KERNEL_DIM || h > MAX_BLOOM_KERNEL_DIM
        {
            downsample_energy_preserving(w, h, &rgba_f32, MAX_BLOOM_KERNEL_DIM)
        } else {
            (w, h, rgba_f32)
        };
        let signature = compute_kernel_signature(final_w, final_h, &final_pixels);
        Self {
            width: final_w,
            height: final_h,
            rgba_f32: final_pixels,
            signature,
            label: label.into(),
        }
    }

    /// Encode this linear HDR kernel to an OpenEXR byte buffer (32-bit float RGB).
    pub fn encode_openexr_bytes(&self) -> Result<Vec<u8>, String> {
        let mut img = Rgb32FImage::new(self.width, self.height);
        for (i, px) in self.rgba_f32.iter().enumerate() {
            let x = (i as u32) % self.width;
            let y = (i as u32) / self.width;
            img.put_pixel(x, y, image::Rgb([px[0], px[1], px[2]]));
        }
        let mut cursor = std::io::Cursor::new(Vec::new());
        DynamicImage::ImageRgb32F(img)
            .write_to(&mut cursor, ImageFormat::OpenExr)
            .map_err(|e| format!("Failed to encode OpenEXR bloom kernel: {e}"))?;
        Ok(cursor.into_inner())
    }
}

/// Built-in Fab-style optical PSF kernel presets shipped in `assets/bloom_kernels/`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinKernelKind {
    OpticalAiry,
    Starburst6Blade,
    Starburst8Blade,
    AnamorphicStreak,
    FilmHalation,
}

impl BuiltinKernelKind {
    pub const ALL: [Self; 5] = [
        Self::OpticalAiry,
        Self::Starburst6Blade,
        Self::Starburst8Blade,
        Self::AnamorphicStreak,
        Self::FilmHalation,
    ];

    pub fn filename(self) -> &'static str {
        match self {
            Self::OpticalAiry => "optical_airy.exr",
            Self::Starburst6Blade => "starburst_6blade.exr",
            Self::Starburst8Blade => "starburst_8blade.exr",
            Self::AnamorphicStreak => "anamorphic_streak.exr",
            Self::FilmHalation => "film_halation.exr",
        }
    }

    pub fn res_uri(self) -> &'static str {
        match self {
            Self::OpticalAiry => "res://assets/bloom_kernels/optical_airy.exr",
            Self::Starburst6Blade => "res://assets/bloom_kernels/starburst_6blade.exr",
            Self::Starburst8Blade => "res://assets/bloom_kernels/starburst_8blade.exr",
            Self::AnamorphicStreak => "res://assets/bloom_kernels/anamorphic_streak.exr",
            Self::FilmHalation => "res://assets/bloom_kernels/film_halation.exr",
        }
    }

    pub fn from_uri(uri: &str) -> Option<Self> {
        let norm = uri.trim().replace('\\', "/").to_ascii_lowercase();
        for kind in Self::ALL {
            if norm.ends_with(kind.filename()) {
                return Some(kind);
            }
        }
        None
    }
}

#[inline]
fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = (v as f32) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn compute_kernel_signature(width: u32, height: u32, pixels: &[[f32; 4]]) -> u64 {
    let mut h = DefaultHasher::new();
    width.hash(&mut h);
    height.hash(&mut h);
    bytemuck::cast_slice::<[f32; 4], u8>(pixels).hash(&mut h);
    h.finish()
}

/// Area-averaged energy-preserving downsample so huge Fab EXR assets (`2048x2048` / `4096x4096`)
/// fit within `max_dim` without aliasing away the central high-dynamic-range spike.
fn downsample_energy_preserving(
    src_w: u32,
    src_h: u32,
    src: &[[f32; 4]],
    max_dim: u32,
) -> (u32, u32, Vec<[f32; 4]>) {
    let scale = (src_w.max(src_h) as f32) / (max_dim.max(1) as f32);
    let dst_w = ((src_w as f32) / scale).round().clamp(1.0, max_dim as f32) as u32;
    let dst_h = ((src_h as f32) / scale).round().clamp(1.0, max_dim as f32) as u32;
    let mut dst = vec![[0.0f32, 0.0, 0.0, 1.0]; (dst_w as usize) * (dst_h as usize)];

    let sx_ratio = (src_w as f32) / (dst_w as f32);
    let sy_ratio = (src_h as f32) / (dst_h as f32);

    for dy in 0..dst_h {
        let y0 = ((dy as f32) * sy_ratio).floor() as u32;
        let y1 = (((dy + 1) as f32) * sy_ratio).ceil() as u32;
        let y1 = y1.clamp(y0 + 1, src_h);
        for dx in 0..dst_w {
            let x0 = ((dx as f32) * sx_ratio).floor() as u32;
            let x1 = (((dx + 1) as f32) * sx_ratio).ceil() as u32;
            let x1 = x1.clamp(x0 + 1, src_w);

            let mut acc = [0.0f64; 3];
            let mut cnt = 0.0f64;
            for sy in y0..y1 {
                let row = (sy as usize) * (src_w as usize);
                for sx in x0..x1 {
                    let p = src[row + (sx as usize)];
                    acc[0] += p[0] as f64;
                    acc[1] += p[1] as f64;
                    acc[2] += p[2] as f64;
                    cnt += 1.0;
                }
            }
            let inv = if cnt > 0.0 { 1.0 / cnt } else { 0.0 };
            dst[(dy as usize) * (dst_w as usize) + (dx as usize)] = [
                (acc[0] * inv) as f32,
                (acc[1] * inv) as f32,
                (acc[2] * inv) as f32,
                1.0,
            ];
        }
    }
    (dst_w, dst_h, dst)
}

/// Decode an OpenEXR (`.exr`), Radiance HDR (`.hdr`), or standard LDR image (`.png`/`.webp`/`.jpg`/`.bmp`)
/// from raw bytes into linear HDR `BloomKernelData`.
pub fn decode_bloom_kernel_bytes(bytes: &[u8], hint_name: &str) -> Result<BloomKernelData, String> {
    if bytes.is_empty() {
        return Err(format!("Bloom kernel asset '{hint_name}' is empty"));
    }

    let lower = hint_name.to_ascii_lowercase();
    let is_exr_magic = bytes.len() >= 4 && bytes[0..4] == [0x76, 0x2F, 0x31, 0x01];
    let is_hdr_magic = bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE");

    let (dyn_img, is_linear_hdr) = if is_exr_magic || lower.ends_with(".exr") {
        let img = image::load_from_memory_with_format(bytes, ImageFormat::OpenExr)
            .map_err(|e| format!("Failed to decode OpenEXR bloom kernel '{hint_name}': {e}"))?;
        (img, true)
    } else if is_hdr_magic || lower.ends_with(".hdr") {
        let img = image::load_from_memory_with_format(bytes, ImageFormat::Hdr)
            .map_err(|e| format!("Failed to decode Radiance HDR bloom kernel '{hint_name}': {e}"))?;
        (img, true)
    } else {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode bloom kernel image '{hint_name}': {e}"))?;
        let linear_hint = matches!(
            img,
            DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
        );
        (img, linear_hint)
    };

    if is_linear_hdr {
        let rgb = dyn_img.into_rgb32f();
        let (w, h) = rgb.dimensions();
        let rgba_f32: Vec<[f32; 4]> = rgb
            .pixels()
            .map(|p| [p[0], p[1], p[2], 1.0])
            .collect();
        Ok(BloomKernelData::from_rgba_f32(w, h, rgba_f32, hint_name))
    } else {
        let rgb = dyn_img.into_rgb8();
        let (w, h) = rgb.dimensions();
        let rgba_f32: Vec<[f32; 4]> = rgb
            .pixels()
            .map(|p| {
                [
                    srgb_u8_to_linear(p[0]),
                    srgb_u8_to_linear(p[1]),
                    srgb_u8_to_linear(p[2]),
                    1.0,
                ]
            })
            .collect();
        Ok(BloomKernelData::from_rgba_f32(w, h, rgba_f32, hint_name))
    }
}

/// Load a convolution bloom kernel texture directly from a filesystem path.
pub fn load_bloom_kernel_from_path(path: &Path) -> Result<BloomKernelData, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read bloom kernel '{}': {e}", path.display()))?;
    decode_bloom_kernel_bytes(&bytes, &path.to_string_lossy())
}

/// Deterministically synthesize one of the 5 Fab-standard linear HDR optical PSF kernels.
///
/// Every kernel features:
/// - Exact optical peak centered at UV `(0.5, 0.5)`
/// - High dynamic range (`> 10,000:1` core-to-skirt ratio) matching UE5 / Fab EXR packs
/// - Smooth cosine edge taper to `0.0` at the outer 6% margin to eliminate FFT truncation ringing
pub fn generate_builtin_kernel(kind: BuiltinKernelKind, dim: u32) -> BloomKernelData {
    let dim = dim.max(32);
    let mut pixels = vec![[0.0f32, 0.0, 0.0, 1.0]; (dim as usize) * (dim as usize)];
    let inv_dim = 1.0 / (dim as f32);

    for y in 0..dim {
        let v = (y as f32 + 0.5) * inv_dim;
        let dy = (v - 0.5) * 2.0; // [-1, 1]
        for x in 0..dim {
            let u = (x as f32 + 0.5) * inv_dim;
            let dx = (u - 0.5) * 2.0; // [-1, 1]
            let r = (dx * dx + dy * dy).sqrt();
            let theta = dy.atan2(dx);
            let box_d = dx.abs().max(dy.abs());
            let edge_taper = smoothstep(1.0, 0.90, box_d) * smoothstep(1.18, 0.92, r);

            let rgb = match kind {
                BuiltinKernelKind::OpticalAiry => eval_optical_airy(dx, dy, r, theta),
                BuiltinKernelKind::Starburst6Blade => eval_starburst_6(dx, dy, r, theta),
                BuiltinKernelKind::Starburst8Blade => eval_starburst_8(dx, dy, r, theta),
                BuiltinKernelKind::AnamorphicStreak => eval_anamorphic(dx, dy, r),
                BuiltinKernelKind::FilmHalation => eval_film_halation(r),
            };

            pixels[(y as usize) * (dim as usize) + (x as usize)] = [
                rgb[0] * edge_taper,
                rgb[1] * edge_taper,
                rgb[2] * edge_taper,
                1.0,
            ];
        }
    }

    BloomKernelData::from_rgba_f32(dim, dim, pixels, kind.res_uri())
}

fn eval_optical_airy(_dx: f32, _dy: f32, r: f32, theta: f32) -> [f32; 3] {
    // 1. Intense HDR central optical peak (Dirac-like focal core)
    let core = 520.0 * (-r * r / (2.0 * 0.011 * 0.011)).exp();
    // 2. Smooth inverse-power atmospheric scatter skirt
    let skirt = 1.35 / (1.0 + (r / 0.052).powf(2.35));
    let mid_glow = 14.0 * (-r * r / (2.0 * 0.042 * 0.042)).exp();
    // 3. Subtle chromatic Airy diffraction rings (R/G/B wavelength shift)
    let airy_r = ((r * 36.0 * 0.93).cos().powi(2)) * (-r * 5.8).exp() * 0.14;
    let airy_g = ((r * 36.0 * 1.00).cos().powi(2)) * (-r * 5.8).exp() * 0.13;
    let airy_b = ((r * 36.0 * 1.08).cos().powi(2)) * (-r * 5.8).exp() * 0.14;
    // 4. Delicate 6-blade lens micro-diffraction rays
    let star6 = (3.0 * theta).cos().abs().powf(32.0) * (-r * 4.4).exp() * 0.42;
    [
        core + mid_glow + skirt * 1.02 + airy_r + star6 * 1.04,
        core + mid_glow + skirt * 1.00 + airy_g + star6 * 1.00,
        core + mid_glow + skirt * 0.98 + airy_b + star6 * 0.96,
    ]
}

fn eval_starburst_6(dx: f32, dy: f32, r: f32, _theta: f32) -> [f32; 3] {
    let core = 480.0 * (-r * r / (2.0 * 0.010 * 0.010)).exp();
    let halo = 1.05 / (1.0 + (r / 0.045).powf(2.45)) + 9.0 * (-r * r / (2.0 * 0.034 * 0.034)).exp();

    // 3 symmetric axes -> 6 crisp diffraction rays with subtle spectral dispersion
    let mut ray_rgb = [0.0f32; 3];
    for i in 0..3 {
        let a = (i as f32) * (PI / 3.0) + PI / 6.0;
        let ca = a.cos();
        let sa = a.sin();
        let along = (dx * ca + dy * sa).abs();
        let perp = (-dx * sa + dy * ca).abs();
        let width = 0.0042 + along * 0.014;
        let line = (-perp / width).exp() * (-along * 2.55).exp();
        // Spectral dispersion shimmer along each spike
        let disp_r = 0.85 + 0.35 * (along * 22.0 + 0.0).cos().powi(2);
        let disp_g = 0.85 + 0.35 * (along * 22.0 + 0.8).cos().powi(2);
        let disp_b = 0.85 + 0.35 * (along * 22.0 + 1.6).cos().powi(2);
        ray_rgb[0] += line * 2.4 * disp_r;
        ray_rgb[1] += line * 2.2 * disp_g;
        ray_rgb[2] += line * 2.3 * disp_b;
    }

    [
        core + halo + ray_rgb[0],
        core + halo + ray_rgb[1],
        core + halo + ray_rgb[2],
    ]
}

fn eval_starburst_8(dx: f32, dy: f32, r: f32, _theta: f32) -> [f32; 3] {
    let core = 510.0 * (-r * r / (2.0 * 0.0095 * 0.0095)).exp();
    let halo = 0.95 / (1.0 + (r / 0.042).powf(2.4)) + 10.0 * (-r * r / (2.0 * 0.032 * 0.032)).exp();
    // Subtle aperture ring bokeh at r ~= 0.24
    let ring = (-((r - 0.24) / 0.038).powi(2)).exp() * 0.055;

    let mut ray_rgb = [0.0f32; 3];
    for i in 0..4 {
        let a = (i as f32) * (PI / 4.0);
        let ca = a.cos();
        let sa = a.sin();
        let along = (dx * ca + dy * sa).abs();
        let perp = (-dx * sa + dy * ca).abs();
        let axis_gain = if i % 2 == 0 { 2.35 } else { 1.75 };
        let width = 0.0038 + along * 0.011;
        let line = (-perp / width).exp() * (-along * 2.75).exp() * axis_gain;
        ray_rgb[0] += line * 1.05;
        ray_rgb[1] += line * 1.00;
        ray_rgb[2] += line * 0.96;
    }

    [
        core + halo + ring * 1.08 + ray_rgb[0],
        core + halo + ring * 1.00 + ray_rgb[1],
        core + halo + ring * 0.95 + ray_rgb[2],
    ]
}

fn eval_anamorphic(dx: f32, dy: f32, r: f32) -> [f32; 3] {
    let core = 460.0 * (-r * r / (2.0 * 0.010 * 0.010)).exp();
    let tight_halo = 8.0 * (-r * r / (2.0 * 0.030 * 0.030)).exp()
        + 0.45 / (1.0 + (r / 0.048).powf(2.6));

    // Classic cinema anamorphic horizontal flare streak with cool cyan-blue coating
    let ax = dx.abs();
    let ay = dy.abs();
    let streak_w = 0.0052 + ax * 0.011;
    let streak = (-ay / streak_w).exp() * (-ax * 1.95).exp() * 3.8;
    let wide_glow = (-ay / 0.036).exp() * (-ax * 1.55).exp() * 0.55;
    // Secondary anamorphic ghost nodes along horizontal axis
    let ghost_a = (-((ax - 0.30) / 0.055).powi(2) - (ay / 0.022).powi(2)).exp() * 0.32;
    let ghost_b = (-((ax - 0.56) / 0.075).powi(2) - (ay / 0.028).powi(2)).exp() * 0.16;
    let flare = streak + wide_glow + ghost_a + ghost_b;

    [
        core + tight_halo + flare * 0.28,
        core + tight_halo + flare * 0.72,
        core + tight_halo + flare * 1.38,
    ]
}

fn eval_film_halation(r: f32) -> [f32; 3] {
    // Crisp neutral film core
    let core = 620.0 * (-r * r / (2.0 * 0.0085 * 0.0085)).exp();
    let inner = 12.0 * (-r * r / (2.0 * 0.025 * 0.025)).exp();
    // 35mm emulsion back-reflection red-orange halation ring & scatter skirt
    let halation_shoulder = (-((r - 0.065) / 0.055).powi(2)).exp() * 1.35;
    let halation_skirt = 1.65 / (1.0 + (r / 0.068).powf(2.15));
    let hal = halation_shoulder + halation_skirt;

    [
        core + inner * 1.05 + hal * 1.85,
        core + inner * 0.96 + hal * 0.36,
        core + inner * 0.90 + hal * 0.07,
    ]
}

/// Write all 5 built-in Fab-standard OpenEXR kernel textures into `dir` (creating it if needed).
pub fn write_builtin_exr_kernels(dir: &Path) -> Result<Vec<std::path::PathBuf>, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create '{}': {e}", dir.display()))?;
    let mut written = Vec::with_capacity(BuiltinKernelKind::ALL.len());
    for kind in BuiltinKernelKind::ALL {
        let kernel = generate_builtin_kernel(kind, BUILTIN_KERNEL_EXR_DIM);
        let bytes = kernel.encode_openexr_bytes()?;
        let out_path = dir.join(kind.filename());
        std::fs::write(&out_path, bytes)
            .map_err(|e| format!("Failed to write '{}': {e}", out_path.display()))?;
        written.push(out_path);
    }
    Ok(written)
}

#[cfg(not(target_arch = "wasm32"))]
const EMBEDDED_DEFAULT_EXR: &[u8] =
    include_bytes!("../../../assets/bloom_kernels/optical_airy.exr");

/// Return the default built-in Fab-standard OpenEXR kernel (`optical_airy.exr`).
/// On native targets, decodes the real embedded OpenEXR asset; on `wasm32`, synthesizes
/// identically to keep the shipping WASM payload lean when `.pak` VFS is not used.
pub fn default_embedded_kernel() -> BloomKernelData {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(k) = decode_bloom_kernel_bytes(
            EMBEDDED_DEFAULT_EXR,
            BuiltinKernelKind::OpticalAiry.res_uri(),
        ) {
            return k;
        }
    }
    generate_builtin_kernel(BuiltinKernelKind::OpticalAiry, BUILTIN_KERNEL_EXR_DIM)
}

/// Resolve one of the 5 built-in kernels directly.
pub fn resolve_builtin_kernel(kind: BuiltinKernelKind) -> BloomKernelData {
    if kind == BuiltinKernelKind::OpticalAiry {
        return default_embedded_kernel();
    }
    generate_builtin_kernel(kind, BUILTIN_KERNEL_EXR_DIM)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_exr_kernels_roundtrip_hdr_dynamic_range_and_center_peak() {
        for kind in BuiltinKernelKind::ALL {
            let k = generate_builtin_kernel(kind, 128);
            let exr_bytes = k
                .encode_openexr_bytes()
                .expect("OpenEXR encoding must succeed");
            let decoded =
                decode_bloom_kernel_bytes(&exr_bytes, kind.filename()).expect("OpenEXR decode");
            assert_eq!(decoded.width, 128);
            assert_eq!(decoded.height, 128);
            assert!(decoded
                .rgba_f32
                .iter()
                .all(|p| p.iter().all(|v| v.is_finite() && *v >= 0.0)));

            // Peak must sit at optical center (0.5, 0.5) and exceed HDR dynamic range (> 100:1)
            let center_idx = 64 * 128 + 64;
            let center_luma = decoded.rgba_f32[center_idx][1];
            let corner_luma = decoded.rgba_f32[0][1];
            assert!(
                center_luma > 100.0,
                "{:?} center peak must be HDR (>100), got {center_luma}",
                kind
            );
            assert!(
                corner_luma < 1e-3,
                "{:?} corner must taper cleanly to 0, got {corner_luma}",
                kind
            );
        }
    }

    #[test]
    fn oversized_fab_kernel_downsamples_preserving_energy_and_center() {
        let w = 2048u32;
        let h = 2048u32;
        let mut src = vec![[0.01f32, 0.01, 0.01, 1.0]; (w as usize) * (h as usize)];
        src[(h as usize / 2) * (w as usize) + (w as usize / 2)] = [10000.0, 10000.0, 10000.0, 1.0];
        let src_sum: f64 = src.iter().map(|p| p[0] as f64).sum();

        let k = BloomKernelData::from_rgba_f32(w, h, src, "fab_2k_test.exr");
        assert_eq!(k.width, MAX_BLOOM_KERNEL_DIM);
        assert_eq!(k.height, MAX_BLOOM_KERNEL_DIM);
        // Area average reduces pixel count by 4x, so sum * 4 must match original total flux
        let dst_sum: f64 = k.rgba_f32.iter().map(|p| p[0] as f64).sum();
        let rel_err = ((dst_sum * 4.0) - src_sum).abs() / src_sum;
        assert!(
            rel_err < 1e-4,
            "Energy-preserving downsample flux mismatch: rel_err={rel_err}"
        );
        let center_px = k.rgba_f32[512 * 1024 + 512][0];
        assert!(
            center_px > 2000.0,
            "Central HDR peak must survive 2K->1K area downsample, got {center_px}"
        );
    }

    #[test]
    fn ldr_png_kernel_decodes_srgb_to_linear() {
        let mut img = image::RgbaImage::from_pixel(16, 16, image::Rgba([0, 0, 0, 255]));
        img.put_pixel(8, 8, image::Rgba([255, 188, 128, 255]));
        let mut png_bytes = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();
        let decoded = decode_bloom_kernel_bytes(&png_bytes, "test_kernel.png").unwrap();
        let c = decoded.rgba_f32[8 * 16 + 8];
        assert!((c[0] - 1.0).abs() < 1e-4);
        assert!(c[2] < 0.25 && c[2] > 0.18, "sRGB 128 must linearize to ~0.215, got {}", c[2]);
    }

    #[test]
    fn builtin_exr_files_on_disk_are_valid_hdr_kernels() {
        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let dir = workspace_root.join("assets").join("bloom_kernels");
        for kind in BuiltinKernelKind::ALL {
            let path = dir.join(kind.filename());
            assert!(path.is_file(), "Missing built-in EXR kernel: {}", path.display());
            let decoded = load_bloom_kernel_from_path(&path).expect("decode shipped EXR");
            assert_eq!(decoded.width, BUILTIN_KERNEL_EXR_DIM);
            assert_eq!(decoded.height, BUILTIN_KERNEL_EXR_DIM);
            let c_idx = ((decoded.height / 2) * decoded.width + (decoded.width / 2)) as usize;
            let peak = decoded.rgba_f32[c_idx][1];
            let corner = decoded.rgba_f32[0][1];
            assert!(peak > 200.0, "{:?} shipped EXR center peak={peak}", kind);
            assert!(corner < 1e-3, "{:?} shipped EXR corner={corner}", kind);
        }
        // Verify embedded default EXR decodes cleanly
        let emb = default_embedded_kernel();
        assert_eq!(emb.width, BUILTIN_KERNEL_EXR_DIM);
        assert_eq!(emb.height, BUILTIN_KERNEL_EXR_DIM);
    }

    #[test]
    #[ignore = "Manual asset regeneration helper for assets/bloom_kernels/*.exr"]
    fn generate_builtin_exr_assets() {
        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let dir = workspace_root.join("assets").join("bloom_kernels");
        let files = write_builtin_exr_kernels(&dir).expect("write built-in EXR kernels");
        assert_eq!(files.len(), 5);
        for f in files {
            let meta = std::fs::metadata(&f).expect("stat written EXR");
            println!("Generated {} ({} bytes)", f.display(), meta.len());
        }
    }
}
