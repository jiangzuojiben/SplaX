//! Non-destructive per-object custom NormalMap override for 3DGS splat clouds.
//!
//! Replaces or perturbs splat normals directly from an authored or AI-predicted 2D normal map
//! (e.g., DSINE / Marigold / StableNormal object-space normals, or hand-authored tangent-space
//! bump/relief maps) instead of deriving normals from splat covariance or depth finite differences.
//!
//! Zero runtime GPU overhead: evaluated once into an `AssetServer` cached derivative buffer,
//! preserving `SplatGpu` 64-byte layout and existing per-splat `anim_mode` bits!

use engine_core::render_settings::{NormalMapProjection, NormalMapSpace};
use engine_splat::components::CustomNormalMapComp;
use engine_splat::types::{
    SplatGpu, compute_bounds, tangent_basis, unpack_normal_anim,
};
use glam::{Mat3, Quat, Vec2, Vec3};

/// Pack a signed unit normal while preserving the raw 8-bit `anim_mode` byte (including semantic slots `64..=79`).
#[inline]
pub fn pack_normal_raw_anim_byte(normal: Vec3, anim_mode_byte: u8) -> f32 {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() > 1e-4 { n } else { Vec3::Y };
    let nx = (n.x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let ny = (n.y.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let nz = (n.z.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let bits = nx | (ny << 8) | (nz << 16) | ((anim_mode_byte as u32) << 24);
    f32::from_bits(bits)
}

/// Decode an RGB8 texel (`[0..255]`) into a normalized normal vector in `[-1, 1]`.
#[inline]
pub fn decode_rgb_normal(rgb: [f32; 3], flip_y: bool) -> Vec3 {
    let nx = rgb[0] * 2.0 - 1.0;
    let mut ny = rgb[1] * 2.0 - 1.0;
    if flip_y {
        ny = -ny;
    }
    let nz = rgb[2] * 2.0 - 1.0;
    let v = Vec3::new(nx, ny, nz);
    if v.length_squared() > 1e-6 {
        v.normalize()
    } else {
        Vec3::Z
    }
}

/// Bilinear RGBA sample with repeat (`wrap = true`) or clamp (`wrap = false`) addressing.
fn sample_rgba_bilinear(img: &image::RgbaImage, uv: Vec2, wrap: bool) -> [f32; 4] {
    let w = img.width().max(1);
    let h = img.height().max(1);
    let u = if wrap {
        uv.x.rem_euclid(1.0)
    } else {
        uv.x.clamp(0.0, 1.0)
    };
    let v = if wrap {
        uv.y.rem_euclid(1.0)
    } else {
        uv.y.clamp(0.0, 1.0)
    };

    let fx = u * (w.saturating_sub(1)) as f32;
    let fy = v * (h.saturating_sub(1)) as f32;
    let x0 = (fx.floor() as u32).min(w - 1);
    let y0 = (fy.floor() as u32).min(h - 1);
    let x1 = if wrap { (x0 + 1) % w } else { (x0 + 1).min(w - 1) };
    let y1 = if wrap { (y0 + 1) % h } else { (y0 + 1).min(h - 1) };
    let tx = fx - fx.floor();
    let ty = fy - fy.floor();

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let a = (p00[c] as f32) * (1.0 - tx) + (p10[c] as f32) * tx;
        let b = (p01[c] as f32) * (1.0 - tx) + (p11[c] as f32) * tx;
        out[c] = (a * (1.0 - ty) + b * ty) / 255.0;
    }
    out
}

/// Perturb a base surface normal with a tangent-space normal sample `(tx, ty, tz)`.
#[inline]
pub fn apply_tangent_space_normal(base_n: Vec3, ts_n: Vec3, strength: f32) -> Vec3 {
    let n0 = if base_n.length_squared() > 1e-6 {
        base_n.normalize()
    } else {
        Vec3::Y
    };
    let (t1, t2) = tangent_basis(n0);
    let s = strength.clamp(0.0, 4.0);
    let tx = ts_n.x * s;
    let ty = ts_n.y * s;
    let tz = ts_n.z.max(0.05);
    let n = t1 * tx + t2 * ty + n0 * tz;
    if n.length_squared() > 1e-6 {
        n.normalize()
    } else {
        n0
    }
}

/// Blend an object/camera-space direct normal override onto `base_n`.
#[inline]
pub fn apply_object_space_normal(base_n: Vec3, obj_n: Vec3, strength: f32) -> Vec3 {
    let n0 = if base_n.length_squared() > 1e-6 {
        base_n.normalize()
    } else {
        Vec3::Y
    };
    let n1 = if obj_n.length_squared() > 1e-6 {
        obj_n.normalize()
    } else {
        n0
    };
    let t = strength.clamp(0.0, 1.0);
    if t >= 0.999 {
        return n1;
    }
    if t <= 1e-4 {
        return n0;
    }
    let blended = n0.lerp(n1, t);
    if blended.length_squared() > 1e-6 {
        blended.normalize()
    } else {
        n1
    }
}

/// Rotate a splat's symmetric 3x3 covariance matrix so its shortest axis aligns from `n_old` to `n_new`.
#[inline]
pub fn align_splat_covariance_to_normal(s: &mut SplatGpu, n_old: Vec3, n_new: Vec3) {
    let a = if n_old.length_squared() > 1e-6 {
        n_old.normalize()
    } else {
        return;
    };
    let b = if n_new.length_squared() > 1e-6 {
        n_new.normalize()
    } else {
        return;
    };
    if a.dot(b) > 0.9999 {
        return;
    }
    let rot = Mat3::from_quat(Quat::from_rotation_arc(a, b));
    let c = s.cov3d();
    let sigma = Mat3::from_cols(
        Vec3::new(c[0], c[1], c[2]),
        Vec3::new(c[1], c[3], c[4]),
        Vec3::new(c[2], c[4], c[5]),
    );
    let s2 = rot * sigma * rot.transpose();
    s.cov0_color[0] = s2.x_axis.x;
    s.cov0_color[1] = s2.y_axis.x;
    s.cov0_color[2] = s2.z_axis.x;
    s.cov1_kind[0] = s2.y_axis.y;
    s.cov1_kind[1] = s2.z_axis.y;
    s.cov1_kind[2] = s2.z_axis.z;
}

/// Decode raw PNG/JPEG/WebP normal map bytes and apply `CustomNormalMapComp` onto `splats`.
pub fn apply_custom_normal_map_bytes_to_splats(
    splats: &mut [SplatGpu],
    normal_bytes: &[u8],
    comp: &CustomNormalMapComp,
) -> Result<(), String> {
    let img = image::load_from_memory(normal_bytes)
        .map_err(|e| format!("Failed to decode custom normal map image: {e}"))?
        .to_rgba8();
    apply_custom_normal_map_to_splats(splats, &img, comp);
    Ok(())
}

/// Apply a `CustomNormalMapComp` non-destructively onto a cloned slice of local-space `SplatGpu`s.
pub fn apply_custom_normal_map_to_splats(
    splats: &mut [SplatGpu],
    normal_img: &image::RgbaImage,
    comp: &CustomNormalMapComp,
) {
    if !comp.enabled || splats.is_empty() || normal_img.width() == 0 || normal_img.height() == 0 {
        return;
    }
    let (bmin, bmax) = compute_bounds(splats);
    let extent = (bmax - bmin).max(Vec3::splat(1e-4));
    let strength = comp.strength.clamp(0.0, 4.0);
    if strength <= 1e-5 {
        return;
    }

    for s in splats.iter_mut() {
        if s.is_volumetric_media() {
            continue;
        }
        let p = s.position();
        let (base_n, anim_byte) = unpack_normal_anim(s.anim_extra[3]);

        let final_n = match &comp.projection {
            NormalMapProjection::BoxPlanar {
                axis,
                uv_scale,
                uv_offset,
            } => {
                let rel = (p - bmin) / extent;
                let (u_raw, v_raw) = match *axis {
                    0 => (rel.z, 1.0 - rel.y), // +X face
                    1 => (rel.x, rel.z),       // +Y face
                    _ => (rel.x, 1.0 - rel.y), // +Z front face (standard image Y-down)
                };
                let uv = Vec2::new(
                    u_raw * uv_scale[0] + uv_offset[0],
                    v_raw * uv_scale[1] + uv_offset[1],
                );
                let wrap = uv_scale[0].abs() > 1.001 || uv_scale[1].abs() > 1.001;
                let sample = sample_rgba_bilinear(normal_img, uv, wrap);
                if sample[3] < 0.05 {
                    continue;
                }
                let decoded = decode_rgb_normal([sample[0], sample[1], sample[2]], comp.flip_y);
                match comp.space {
                    NormalMapSpace::ObjectSpace => apply_object_space_normal(base_n, decoded, strength),
                    NormalMapSpace::TangentSpace => apply_tangent_space_normal(base_n, decoded, strength),
                }
            }
            NormalMapProjection::PlanarCamera {
                fov_y_deg,
                aspect,
                ortho,
                uv_scale,
                center_offset,
            } => {
                let c_off = Vec3::from(*center_offset);
                let q = p - c_off;
                let asp = aspect.max(0.1);
                let sc = uv_scale.max(0.05);
                let (nx_ndc, ny_ndc) = if *ortho || *fov_y_deg <= 0.1 {
                    let half_h = (extent.y * 0.5).max(1e-4);
                    let half_w = half_h * asp;
                    (q.x / (half_w * sc), q.y / (half_h * sc))
                } else {
                    let half_tan = (fov_y_deg.clamp(5.0, 150.0).to_radians() * 0.5).tan();
                    let depth = (-q.z).max(0.05);
                    let half_h = depth * half_tan * sc;
                    let half_w = half_h * asp;
                    (q.x / half_w.max(1e-4), q.y / half_h.max(1e-4))
                };
                let uv = Vec2::new(nx_ndc * 0.5 + 0.5, 0.5 - ny_ndc * 0.5);
                let sample = sample_rgba_bilinear(normal_img, uv, false);
                if sample[3] < 0.05 {
                    continue;
                }
                let decoded = decode_rgb_normal([sample[0], sample[1], sample[2]], comp.flip_y);
                match comp.space {
                    NormalMapSpace::ObjectSpace => apply_object_space_normal(base_n, decoded, strength),
                    NormalMapSpace::TangentSpace => apply_tangent_space_normal(base_n, decoded, strength),
                }
            }
            NormalMapProjection::Triplanar {
                tile_scale,
                sharpness,
            } => {
                let ts = tile_scale.max(0.01);
                let sh = sharpness.clamp(1.0, 16.0);
                let w_raw = Vec3::new(
                    base_n.x.abs().powf(sh),
                    base_n.y.abs().powf(sh),
                    base_n.z.abs().powf(sh),
                );
                let w_sum = (w_raw.x + w_raw.y + w_raw.z).max(1e-5);
                let w = w_raw / w_sum;

                let sx = sample_rgba_bilinear(normal_img, Vec2::new(p.z * ts, -p.y * ts), true);
                let sy = sample_rgba_bilinear(normal_img, Vec2::new(p.x * ts, p.z * ts), true);
                let sz = sample_rgba_bilinear(normal_img, Vec2::new(p.x * ts, -p.y * ts), true);

                let nx_s = decode_rgb_normal([sx[0], sx[1], sx[2]], comp.flip_y);
                let ny_s = decode_rgb_normal([sy[0], sy[1], sy[2]], comp.flip_y);
                let nz_s = decode_rgb_normal([sz[0], sz[1], sz[2]], comp.flip_y);

                match comp.space {
                    NormalMapSpace::ObjectSpace => {
                        let mixed = (nx_s * w.x + ny_s * w.y + nz_s * w.z).normalize_or_zero();
                        apply_object_space_normal(base_n, mixed, strength)
                    }
                    NormalMapSpace::TangentSpace => {
                        // Whiteout triplanar tangent-space blend
                        let sign_x = if base_n.x >= 0.0 { 1.0 } else { -1.0 };
                        let sign_y = if base_n.y >= 0.0 { 1.0 } else { -1.0 };
                        let sign_z = if base_n.z >= 0.0 { 1.0 } else { -1.0 };
                        let wx = Vec3::new(
                            nx_s.z.abs() * sign_x,
                            nx_s.y * strength + base_n.y,
                            nx_s.x * strength + base_n.z,
                        );
                        let wy = Vec3::new(
                            ny_s.x * strength + base_n.x,
                            ny_s.z.abs() * sign_y,
                            ny_s.y * strength + base_n.z,
                        );
                        let wz = Vec3::new(
                            nz_s.x * strength + base_n.x,
                            nz_s.y * strength + base_n.y,
                            nz_s.z.abs() * sign_z,
                        );
                        let combined = wx * w.x + wy * w.y + wz * w.z;
                        if combined.length_squared() > 1e-6 {
                            combined.normalize()
                        } else {
                            base_n
                        }
                    }
                }
            }
        };

        if comp.align_covariance {
            align_splat_covariance_to_normal(s, base_n, final_n);
        }
        s.anim_extra[3] = pack_normal_raw_anim_byte(final_n, anim_byte);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::render_settings::encode_semantic_motion_slot;
    use engine_splat::types::{AnimMode, FootprintShape, covariance_from_basis};

    #[test]
    fn object_space_box_planar_replaces_normal_and_preserves_semantic_slot() {
        let mut img = image::RgbaImage::new(4, 4);
        // Solid magenta-ish +X normal: RGB = (255, 128, 128) -> (+1, 0, 0)
        for px in img.pixels_mut() {
            *px = image::Rgba([255, 128, 128, 255]);
        }
        let n_init = Vec3::Z;
        let (t1, t2) = tangent_basis(n_init);
        let cov = covariance_from_basis(t1, t2, n_init, 0.1, 0.1, 0.02);
        let mut s = SplatGpu::new(
            Vec3::ZERO,
            1.0,
            cov,
            [200, 180, 160],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            n_init,
            AnimMode::Static,
            0.5,
            1.2,
            0.8,
        );
        // Stamp semantic slot 3 into high byte of anim_extra.w
        let sem_byte = encode_semantic_motion_slot(3);
        s.anim_extra[3] = pack_normal_raw_anim_byte(n_init, sem_byte);
        let mut splats = vec![s];

        let comp = CustomNormalMapComp {
            enabled: true,
            normal_map_uri: "res://test_nrm.png".into(),
            space: NormalMapSpace::ObjectSpace,
            projection: NormalMapProjection::BoxPlanar {
                axis: 2,
                uv_scale: [1.0, 1.0],
                uv_offset: [0.0, 0.0],
            },
            strength: 1.0,
            flip_y: false,
            align_covariance: true,
            preserve_crisp_normals: true,
        };
        apply_custom_normal_map_to_splats(&mut splats, &img, &comp);

        let (n_out, anim_out) = unpack_normal_anim(splats[0].anim_extra[3]);
        assert!(
            n_out.x > 0.95 && n_out.y.abs() < 0.08 && n_out.z.abs() < 0.08,
            "expected +X normal from ObjectSpace map, got {n_out:?}"
        );
        assert_eq!(anim_out, sem_byte, "semantic motion slot byte must be preserved");
        // Verify covariance shortest axis rotated from Z to X: c00 (X variance) should now be ~0.0004 (0.02^2)
        let c = splats[0].cov3d();
        assert!(
            c[0] < 0.001 && c[5] > 0.008,
            "expected covariance aligned to +X normal, got cov={c:?}"
        );
    }

    #[test]
    fn tangent_space_triplanar_perturbs_without_nan() {
        let mut img = image::RgbaImage::new(8, 8);
        // Tilted tangent-space normal (+X slope, +Z up)
        for px in img.pixels_mut() {
            *px = image::Rgba([210, 128, 220, 255]);
        }
        let n_init = Vec3::Y;
        let (t1, t2) = tangent_basis(n_init);
        let cov = covariance_from_basis(t1, t2, n_init, 0.08, 0.08, 0.02);
        let mut splats = vec![SplatGpu::new(
            Vec3::new(0.2, 0.3, 0.1),
            1.0,
            cov,
            [180, 180, 180],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            n_init,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        )];
        let comp = CustomNormalMapComp {
            space: NormalMapSpace::TangentSpace,
            projection: NormalMapProjection::Triplanar {
                tile_scale: 2.0,
                sharpness: 4.0,
            },
            strength: 1.0,
            ..Default::default()
        };
        apply_custom_normal_map_to_splats(&mut splats, &img, &comp);
        let (n_out, _) = unpack_normal_anim(splats[0].anim_extra[3]);
        assert!(n_out.is_finite() && (n_out.length() - 1.0).abs() < 0.03);
        assert!(n_out.x.abs() > 0.15, "tangent perturbation should tilt normal: {n_out:?}");
    }
}
