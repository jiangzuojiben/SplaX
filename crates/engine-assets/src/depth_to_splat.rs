//! Ink Studio `depth`-inspired RGB + Depth Map -> 3D Gaussian Splat reconstruction.
//!
//! Supports 8-bit & 16-bit grayscale PNG/JPEG/WebP depth maps paired with RGB albedo images.
//! Performs perspective (or orthographic) back-projection, depth-discontinuity flying-pixel culling,
//! central-difference surface normal estimation, and footprint-adaptive Gaussian covariance fitting.

use crate::normal_map_apply::{
    apply_object_space_normal, apply_tangent_space_normal, decode_rgb_normal,
    pack_normal_raw_anim_byte,
};
use engine_core::render_settings::{NormalMapSpace, encode_semantic_motion_slot};
use engine_splat::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, covariance_from_basis, tangent_basis,
};
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Parameters controlling RGB-D image back-projection into 3D splats.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DepthImportOptions {
    /// Vertical perspective field-of-view in degrees (default `50.0`). Set `<= 0.0` for orthographic relief!
    pub fov_y_deg: f32,
    /// Near depth plane in meters (default `0.4`).
    pub near: f32,
    /// Far depth plane in meters (default `6.0`).
    pub far: f32,
    /// If true, bright pixels (`1.0`) are NEAR and dark pixels (`0.0`) are FAR (standard AI depth maps like Depth Anything / MiDaS; default `true`).
    pub invert_depth: bool,
    /// Pixel sampling stride (`1` = every pixel, `2` = every 2nd pixel; default `2`).
    pub stride: u32,
    /// Skip splats whose neighbor depth jump exceeds `discontinuity_threshold * (far - near)` (eliminates flying pixels; default `0.08`).
    pub discontinuity_threshold: f32,
    /// Apply SplaX crisp pixel-art `HardDisc` footprint (default `true`).
    pub stylize_pixel: bool,
    /// Coordinate space of optional external normal map (`ObjectSpace` = DSINE/Marigold direct normals; `TangentSpace` = bump/detail perturbation).
    #[serde(default)]
    pub normal_space: NormalMapSpace,
    /// Flip green channel on external normal maps (DirectX `-Y` convention).
    #[serde(default)]
    pub normal_flip_y: bool,
    /// Blend/perturbation strength for external normal maps (default `1.0`).
    #[serde(default = "default_depth_normal_strength")]
    pub normal_strength: f32,
    /// InstantGS frequency-adaptive `3x3` probe + 2D structure-tensor selective `2x2` child subdivision
    /// on high-contrast RGB texture edges when `stride >= 2` (default `true`).
    #[serde(default = "default_depth_adaptive_subdivide")]
    pub adaptive_subdivide: bool,
}

fn default_depth_normal_strength() -> f32 {
    1.0
}

fn default_depth_adaptive_subdivide() -> bool {
    true
}

impl Default for DepthImportOptions {
    fn default() -> Self {
        Self {
            fov_y_deg: 50.0,
            near: 0.4,
            far: 6.0,
            invert_depth: true,
            stride: 2,
            discontinuity_threshold: 0.08,
            stylize_pixel: true,
            normal_space: NormalMapSpace::ObjectSpace,
            normal_flip_y: false,
            normal_strength: 1.0,
            adaptive_subdivide: true,
        }
    }
}

/// Decode an RGB image + Depth map image into a 3D `WorldBuffer` of oriented surface splats.
pub fn decode_depth_rgbd_to_splats(
    name: impl Into<String>,
    rgb_bytes: &[u8],
    depth_bytes: &[u8],
    opts: &DepthImportOptions,
) -> Result<WorldBuffer, String> {
    decode_depth_rgbd_extended_to_splats(name, rgb_bytes, depth_bytes, None, None, opts)
}

/// Decode an RGB image + Depth map + optional pixel-aligned AI NormalMap + optional Semantic Motion Mask
/// into a 3D `WorldBuffer` of oriented surface splats.
///
/// - `normal_bytes`: pixel-aligned RGB normal map (e.g. DSINE / Marigold / StableNormal), directly injected
///   into each splat's normal and covariance orientation instead of finite-difference depth derivatives.
/// - `semantic_mask_bytes`: optional RGBA mask encoding per-splat semantic micro-motion:
///   - `R`: semantic slot (`0` = rigid Static, `1..=15` -> encoded as `64 + slot` in `anim_extra.w`)
///   - `G`: per-splat motion amplitude weight `[0..1]` stored in `anim_extra.z` (`range`)
///   - `B`: local cluster/phase seed `[0..TAU]` stored in `anim_extra.x` (`phase`)
pub fn decode_depth_rgbd_extended_to_splats(
    name: impl Into<String>,
    rgb_bytes: &[u8],
    depth_bytes: &[u8],
    normal_bytes: Option<&[u8]>,
    semantic_mask_bytes: Option<&[u8]>,
    opts: &DepthImportOptions,
) -> Result<WorldBuffer, String> {
    let rgb_img = image::load_from_memory(rgb_bytes)
        .map_err(|e| format!("Failed to decode RGB image: {e}"))?
        .to_rgba8();
    let depth_dyn = image::load_from_memory(depth_bytes)
        .map_err(|e| format!("Failed to decode Depth map image: {e}"))?;

    let w = rgb_img.width();
    let h = rgb_img.height();
    if w < 2 || h < 2 {
        return Err("RGB image too small for depth reconstruction".to_string());
    }

    // Resize depth map if dimensions differ from RGB; preserve 16-bit precision when available!
    let depth_resized = if depth_dyn.width() != w || depth_dyn.height() != h {
        depth_dyn.resize_exact(w, h, image::imageops::FilterType::Triangle)
    } else {
        depth_dyn
    };
    let depth_luma16 = depth_resized.to_luma16();

    // Optional pixel-aligned custom normal map
    let normal_rgba = if let Some(nb) = normal_bytes {
        let dyn_n = image::load_from_memory(nb)
            .map_err(|e| format!("Failed to decode Normal map image: {e}"))?;
        let resized = if dyn_n.width() != w || dyn_n.height() != h {
            dyn_n.resize_exact(w, h, image::imageops::FilterType::Triangle)
        } else {
            dyn_n
        };
        Some(resized.to_rgba8())
    } else {
        None
    };

    // Optional pixel-aligned semantic micro-motion mask (R=slot 0..15, G=weight 0..255, B=phase/cluster)
    let mask_rgba = if let Some(mb) = semantic_mask_bytes {
        let dyn_m = image::load_from_memory(mb)
            .map_err(|e| format!("Failed to decode Semantic mask image: {e}"))?;
        let resized = if dyn_m.width() != w || dyn_m.height() != h {
            dyn_m.resize_exact(w, h, image::imageops::FilterType::Nearest)
        } else {
            dyn_m
        };
        Some(resized.to_rgba8())
    } else {
        None
    };

    let near = opts.near.clamp(0.05, 100.0);
    let far = opts.far.max(near + 0.05).min(500.0);
    let depth_span = far - near;
    let stride = opts.stride.clamp(1, 32) as usize;
    let disc_limit = (opts.discontinuity_threshold.clamp(0.005, 1.0)) * depth_span;
    let ortho = opts.fov_y_deg <= 0.1;
    let fy = if ortho {
        1.0
    } else {
        (h as f32 * 0.5) / (opts.fov_y_deg.clamp(10.0, 140.0).to_radians() * 0.5).tan()
    };
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;

    let sample_z = |x: u32, y: u32| -> f32 {
        let v = depth_luma16.get_pixel(x.min(w - 1), y.min(h - 1)).0[0] as f32 / 65535.0;
        let t = if opts.invert_depth { 1.0 - v } else { v };
        near + t * depth_span
    };

    let unproject = |x: u32, y: u32, z: f32| -> Vec3 {
        if ortho {
            let scale = 2.0 / (h as f32);
            Vec3::new((x as f32 - cx) * scale, (cy - y as f32) * scale, -z)
        } else {
            Vec3::new((x as f32 - cx) * z / fy, (cy - y as f32) * z / fy, -z)
        }
    };

    let footprint = if opts.stylize_pixel {
        FootprintShape::HardDisc
    } else {
        FootprintShape::SoftGaussian
    };
    let est = ((w as usize / stride) + 1) * ((h as usize / stride) + 1);
    let mut splats = Vec::with_capacity(est.min(500_000));
    let step_u = stride as u32;
    let structure_tensor = if opts.adaptive_subdivide && stride >= 2 {
        Some(engine_splat::prune_refine::StructureTensorMap::from_rgba8(
            w,
            h,
            rgb_img.as_raw(),
        ))
    } else {
        None
    };

    for y in (0..h).step_by(stride) {
        for x in (0..w).step_by(stride) {
            let px = rgb_img.get_pixel(x, y).0;
            if px[3] < 20 {
                continue;
            }
            let z = sample_z(x, y);
            let zl = sample_z(x.saturating_sub(step_u), y);
            let zr = sample_z((x + step_u).min(w - 1), y);
            let zu = sample_z(x, y.saturating_sub(step_u));
            let zd = sample_z(x, (y + step_u).min(h - 1));

            // Discontinuity guard: skip flying pixels sitting on steep occlusion cliffs!
            let max_jump = (z - zl)
                .abs()
                .max((z - zr).abs())
                .max((z - zu).abs())
                .max((z - zd).abs());
            if max_jump > disc_limit {
                continue;
            }

            let p = unproject(x, y, z);
            let pl = unproject(x.saturating_sub(step_u), y, zl);
            let pr = unproject((x + step_u).min(w - 1), y, zr);
            let pu = unproject(x, y.saturating_sub(step_u), zu);
            let pd = unproject(x, (y + step_u).min(h - 1), zd);

            let dx_v = pr - pl;
            let dy_v = pu - pd;
            let mut n = dx_v.cross(dy_v).normalize_or_zero();
            if n.length_squared() < 1e-4 {
                n = Vec3::Z;
            } else if n.z < 0.0 {
                n = -n;
            }

            if let Some(ref n_img) = normal_rgba {
                let np = n_img.get_pixel(x, y).0;
                if np[3] >= 12 {
                    let decoded = decode_rgb_normal(
                        [
                            np[0] as f32 / 255.0,
                            np[1] as f32 / 255.0,
                            np[2] as f32 / 255.0,
                        ],
                        opts.normal_flip_y,
                    );
                    n = match opts.normal_space {
                        NormalMapSpace::ObjectSpace => {
                            apply_object_space_normal(n, decoded, opts.normal_strength)
                        }
                        NormalMapSpace::TangentSpace => {
                            apply_tangent_space_normal(n, decoded, opts.normal_strength)
                        }
                    };
                }
            }

            let pixel_world_sz = if ortho {
                (2.0 / h as f32) * (stride as f32)
            } else {
                (z / fy) * (stride as f32)
            };
            let sigma_t = (pixel_world_sz * 0.72).clamp(0.002, 0.5);
            let sigma_n = (sigma_t * 0.25).clamp(0.001, 0.15);
            let (t1, t2) = tangent_basis(n);
            let cov = covariance_from_basis(t1, t2, n, sigma_t, sigma_t, sigma_n);

            let sample_motion_mask = |sx: u32, sy: u32| -> (u8, f32, f32, f32) {
                if let Some(ref m_img) = mask_rgba {
                    let mp = m_img.get_pixel(sx, sy).0;
                    let slot = mp[0].min(15);
                    if slot > 0 && mp[1] > 4 {
                        let w_norm = mp[1] as f32 / 255.0;
                        let ph = (mp[2] as f32 / 255.0) * std::f32::consts::TAU;
                        return (encode_semantic_motion_slot(slot), ph, 1.0, w_norm);
                    }
                }
                (0u8, 0.0, 0.0, 0.0)
            };

            let do_subdivide = structure_tensor.as_ref().is_some_and(|st| {
                st.should_subdivide_3x3_rgba8(rgb_img.as_raw(), x, y, step_u, 0.14)
            });

            if do_subdivide {
                // Selective 2x2 half-stride child subdivision on high-frequency RGB texture edges!
                let half_s = (step_u / 2).max(1);
                let child_sigma_t = (sigma_t * 0.52).clamp(0.001, 0.5);
                let child_sigma_n = (child_sigma_t * 0.25).clamp(0.0005, 0.15);
                let child_cov =
                    covariance_from_basis(t1, t2, n, child_sigma_t, child_sigma_t, child_sigma_n);
                let offsets: [(i32, i32); 4] = [
                    (-(half_s as i32) / 2, -(half_s as i32) / 2),
                    (half_s.div_ceil(2) as i32, -(half_s as i32) / 2),
                    (-(half_s as i32) / 2, half_s.div_ceil(2) as i32),
                    (half_s.div_ceil(2) as i32, half_s.div_ceil(2) as i32),
                ];
                for (dx_i, dy_i) in offsets {
                    let cx_u = (x as i32 + dx_i).clamp(0, w as i32 - 1) as u32;
                    let cy_u = (y as i32 + dy_i).clamp(0, h as i32 - 1) as u32;
                    let cpx = rgb_img.get_pixel(cx_u, cy_u).0;
                    if cpx[3] < 20 {
                        continue;
                    }
                    let cz = sample_z(cx_u, cy_u);
                    if (cz - z).abs() > disc_limit {
                        continue;
                    }
                    let cp = unproject(cx_u, cy_u, cz);
                    // Sample motion mask at the child's own pixel coordinates `(cx_u, cy_u)`!
                    let (c_anim_byte, c_phase, c_speed, c_weight) = sample_motion_mask(cx_u, cy_u);
                    let mut sp = SplatGpu::new(
                        cp,
                        (cpx[3] as f32 / 255.0).clamp(0.05, 1.0),
                        child_cov,
                        [cpx[0], cpx[1], cpx[2]],
                        0,
                        1,
                        footprint,
                        ((cx_u.wrapping_mul(31) ^ cy_u.wrapping_mul(17)) & 0xFF) as u8,
                        n,
                        AnimMode::Static,
                        c_phase,
                        c_speed,
                        c_weight,
                    );
                    if c_anim_byte != 0 {
                        sp.anim_extra[3] = pack_normal_raw_anim_byte(n, c_anim_byte);
                    }
                    splats.push(sp);
                }
            } else {
                let (anim_byte, phase, speed, weight) = sample_motion_mask(x, y);
                let mut sp = SplatGpu::new(
                    p,
                    (px[3] as f32 / 255.0).clamp(0.05, 1.0),
                    cov,
                    [px[0], px[1], px[2]],
                    0,
                    1,
                    footprint,
                    ((x.wrapping_mul(31) ^ y.wrapping_mul(17)) & 0xFF) as u8,
                    n,
                    AnimMode::Static,
                    phase,
                    speed,
                    weight,
                );
                if anim_byte != 0 {
                    sp.anim_extra[3] = pack_normal_raw_anim_byte(n, anim_byte);
                }
                splats.push(sp);
            }
        }
    }

    if splats.is_empty() {
        return Err("Depth reconstruction produced 0 valid splats".to_string());
    }
    // Center around origin for ergonomic scene placement
    let (bmin, bmax) = engine_splat::types::compute_bounds(&splats);
    let center = (bmin + bmax) * 0.5;
    for s in &mut splats {
        s.pos_density[0] -= center.x;
        s.pos_density[1] -= center.y;
        s.pos_density[2] -= center.z;
    }
    Ok(WorldBuffer::from_splats(name, splats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_subdivide_refines_sharp_edges_without_uniform_grid_bloat() {
        let w = 48u32;
        let h = 48u32;
        let mut rgb = image::RgbaImage::new(w, h);
        let mut depth = image::GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let col = if (16..32).contains(&x) && (16..32).contains(&y) {
                    [245, 210, 50, 255]
                } else {
                    [35, 45, 60, 255]
                };
                rgb.put_pixel(x, y, image::Rgba(col));
                depth.put_pixel(x, y, image::Luma([180]));
            }
        }
        let mut rgb_png = Vec::new();
        image::DynamicImage::ImageRgba8(rgb)
            .write_to(&mut std::io::Cursor::new(&mut rgb_png), image::ImageFormat::Png)
            .unwrap();
        let mut depth_png = Vec::new();
        image::DynamicImage::ImageLuma8(depth)
            .write_to(&mut std::io::Cursor::new(&mut depth_png), image::ImageFormat::Png)
            .unwrap();

        let wb_coarse = decode_depth_rgbd_to_splats(
            "coarse",
            &rgb_png,
            &depth_png,
            &DepthImportOptions {
                stride: 4,
                adaptive_subdivide: false,
                ..Default::default()
            },
        )
        .unwrap();
        let wb_adapt = decode_depth_rgbd_to_splats(
            "adapt",
            &rgb_png,
            &depth_png,
            &DepthImportOptions {
                stride: 4,
                adaptive_subdivide: true,
                ..Default::default()
            },
        )
        .unwrap();
        let full_stride2_count = ((w / 2) * (h / 2)) as usize;
        assert!(
            wb_adapt.splats.len() > wb_coarse.splats.len()
                && wb_adapt.splats.len() < full_stride2_count,
            "selective 3x3 subdivision ({}) must refine sharp border above coarse ({}) while staying well below uniform stride=2 grid ({})",
            wb_adapt.splats.len(),
            wb_coarse.splats.len(),
            full_stride2_count
        );
    }

    #[test]
    fn adaptive_subdivide_samples_child_motion_mask_at_child_coordinates() {
        let w = 16u32;
        let h = 16u32;
        let mut rgb = image::RgbaImage::new(w, h);
        let mut depth = image::GrayImage::new(w, h);
        let mut mask = image::RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                // Left half: dark static border (slot 0); Right half: bright dynamic cloth (slot 3)
                if x < 8 {
                    rgb.put_pixel(x, y, image::Rgba([20, 20, 20, 255]));
                    mask.put_pixel(x, y, image::Rgba([0, 0, 0, 255]));
                } else {
                    rgb.put_pixel(x, y, image::Rgba([240, 220, 40, 255]));
                    mask.put_pixel(x, y, image::Rgba([3, 255, 64, 255]));
                }
                depth.put_pixel(x, y, image::Luma([180]));
            }
        }
        let mut rgb_png = Vec::new();
        image::DynamicImage::ImageRgba8(rgb)
            .write_to(&mut std::io::Cursor::new(&mut rgb_png), image::ImageFormat::Png)
            .unwrap();
        let mut depth_png = Vec::new();
        image::DynamicImage::ImageLuma8(depth)
            .write_to(&mut std::io::Cursor::new(&mut depth_png), image::ImageFormat::Png)
            .unwrap();
        let mut mask_png = Vec::new();
        image::DynamicImage::ImageRgba8(mask)
            .write_to(&mut std::io::Cursor::new(&mut mask_png), image::ImageFormat::Png)
            .unwrap();

        let wb = decode_depth_rgbd_extended_to_splats(
            "masked",
            &rgb_png,
            &depth_png,
            None,
            Some(&mask_png),
            &DepthImportOptions {
                stride: 2,
                adaptive_subdivide: true,
                ..Default::default()
            },
        )
        .unwrap();

        for sp in &wb.splats {
            let (c, _) = engine_splat::types::unpack_rgb_ramp(sp.cov0_color[3]);
            let anim_byte = ((sp.anim_extra[3].to_bits() >> 24) & 0xFF) as u8;
            if c[0] < 50 {
                assert_eq!(
                    anim_byte, 0,
                    "dark static border child splat must NOT inherit dynamic cloth motion mask!"
                );
            } else {
                assert_ne!(
                    anim_byte, 0,
                    "bright dynamic cloth child splat must carry motion slot 3!"
                );
            }
        }
    }
}
