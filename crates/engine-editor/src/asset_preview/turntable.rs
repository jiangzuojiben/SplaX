//! Fast, self-contained CPU 3DGS / Splat / Voxel / Prefab interactive turntable rasterizer.
//!
//! Renders up to 24,000 downsampled splats with Z-buffer occlusion, studio 3-point directional
//! shading (from unpacked `SplatGpu` normals), optional ground grid & wireframe AABB, and
//! selectable backgrounds into an `egui::ColorImage` — zero extra GPU render-target plumbing
//! and 100% compatible with both `DirVfs` and read-only `.splaxpak` byte streams.

use crate::i18n::t;
use egui::{Color32, ColorImage};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_splat::types::{WorldBuffer, unpack_normal_anim, unpack_rgb_ramp};
use glam::{Mat4, Vec3, Vec4};

const MAX_TURNTABLE_POINTS: usize = 24_000;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TurntableBg {
    DarkSlate,
    Checkerboard,
    StudioLight,
}

impl TurntableBg {
    pub fn label(self) -> &'static str {
        match self {
            Self::DarkSlate => t("preview.turntable.dark") /* Dark */,
            Self::Checkerboard => t("preview.turntable.checker") /* Checker */,
            Self::StudioLight => t("preview.turntable.light") /* Light */,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::DarkSlate => Self::Checkerboard,
            Self::Checkerboard => Self::StudioLight,
            Self::StudioLight => Self::DarkSlate,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TurntableCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub auto_rotate: bool,
    pub show_bounds: bool,
    pub show_grid: bool,
    pub bg: TurntableBg,
}

impl Default for TurntableCamera {
    fn default() -> Self {
        Self {
            yaw: 0.65,
            pitch: 0.42,
            zoom: 1.0,
            auto_rotate: false,
            show_bounds: false,
            show_grid: true,
            bg: TurntableBg::DarkSlate,
        }
    }
}

impl TurntableCamera {
    /// Thumbnail-friendly isometric-ish hero angle.
    pub fn thumbnail_default() -> Self {
        Self {
            yaw: 0.68,
            pitch: 0.44,
            zoom: 1.08,
            auto_rotate: false,
            show_bounds: false,
            show_grid: false,
            bg: TurntableBg::DarkSlate,
        }
    }

    /// Keep the +Z front visible while fitting both tall towers and wide prop assemblies.
    pub(crate) fn prefab_thumbnail(model: &TurntableModel) -> Self {
        let mut cam = Self { yaw: 1.08, pitch: 0.28, ..Self::thumbnail_default() };
        let toward_eye = Vec3::new(
            cam.yaw.cos() * cam.pitch.cos(), cam.pitch.sin(), cam.yaw.sin() * cam.pitch.cos(),
        );
        let right = Vec3::Y.cross(toward_eye).normalize();
        let up = toward_eye.cross(right);
        let center = model.center();
        let tangent = 21.0_f32.to_radians().tan() * 0.87;
        let mut distance = 0.01_f32;
        for p in &model.points {
            let delta = p.pos - center;
            let extent = delta.dot(right).abs().max(delta.dot(up).abs()) + p.radius;
            distance = distance.max(delta.dot(toward_eye) + extent / tangent);
        }
        let radius = (model.bounds_size().length() * 0.5).max(0.25);
        cam.zoom = (radius * 2.55 / distance).clamp(0.25, 4.0);
        cam
    }

    pub fn quantize_key(&self) -> (i32, i32, i32, bool, bool, u8) {
        (
            (self.yaw * 100.0).round() as i32,
            (self.pitch * 100.0).round() as i32,
            (self.zoom * 100.0).round() as i32,
            self.show_bounds,
            self.show_grid,
            self.bg as u8,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PreviewPoint {
    pub pos: Vec3,
    pub normal: Vec3,
    pub rgb: [u8; 3],
    pub radius: f32,
}

/// Compact CPU-cached representation of a 3D / 3DGS / Voxel / Prefab asset for instant turntable rotation.
#[derive(Clone, Debug)]
pub struct TurntableModel {
    pub points: Vec<PreviewPoint>,
    pub total_splats: usize,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub format_label: String,
}

impl TurntableModel {
    pub fn from_world_buffer(wb: &WorldBuffer, format_label: impl Into<String>) -> Self {
        let total = wb.splats.len();
        let stride = (total / MAX_TURNTABLE_POINTS).max(1);
        let mut points = Vec::with_capacity(total.min(MAX_TURNTABLE_POINTS));
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);

        for (idx, s) in wb.splats.iter().enumerate() {
            let p = s.position();
            if !p.is_finite() {
                continue;
            }
            aabb_min = aabb_min.min(p);
            aabb_max = aabb_max.max(p);
            if idx % stride != 0 {
                continue;
            }
            let (rgb, _ramp) = unpack_rgb_ramp(s.cov0_color[3]);
            let (normal, _anim) = unpack_normal_anim(s.anim_extra[3]);
            let n = if normal.length_squared() > 1e-4 {
                normal.normalize()
            } else {
                Vec3::Y
            };
            let cov = s.cov3d();
            let trace = (cov[0] + cov[3] + cov[5]).max(1e-6);
            let radius = (trace / 3.0).sqrt().clamp(0.015, 0.45);
            points.push(PreviewPoint {
                pos: p,
                normal: n,
                rgb,
                radius,
            });
        }

        if !aabb_min.is_finite() || !aabb_max.is_finite() {
            aabb_min = Vec3::splat(-0.5);
            aabb_max = Vec3::splat(0.5);
        }

        Self {
            points,
            total_splats: total,
            aabb_min,
            aabb_max,
            format_label: format_label.into(),
        }
    }

    /// Bake a Prefab `EntityBlueprint` into a turntable preview model if it produces geometry splats.
    pub fn from_blueprint(bp: &EntityBlueprint) -> Option<Self> {
        let mut world = GameWorld::new(SceneMeta::default());
        let mut clean = bp.clone();
        clean.id = None;
        clean.parent = None;
        clean.transform.pos = [0.0, 0.0, 0.0];
        let _ = world.spawn_blueprint(clean);
        let wb = engine_scene::scene_doc::bake_world(&world, Some(0.08));
        if wb.splats.is_empty() {
            return None;
        }
        Some(Self::from_world_buffer(&wb, "Prefab Baked Splats"))
    }

    /// Resolve the preview's own copy of each asset, keeping the live scene cache untouched.
    /// The local asset ID takes precedence over a collision SDF on the same entity.
    pub(super) fn from_prefab(world: &mut GameWorld, vfs: &dyn engine_vfs::Vfs) -> Option<Self> {
        use engine_assets::asset_server::AssetServer;
        use engine_assets::codecs::{AssetFormat, import_splats_from_bytes};
        use engine_ecs::components::SplatAssetRefComp;
        use engine_scene::scene_doc::{bake_world_with_assets, import_options_from_asset_ref};

        let mut assets = AssetServer::new();
        let mut loaded = std::collections::HashMap::new();
        let mut bytes_left = super::MAX_PREVIEW_FILE_BYTES;
        let mut points_left = super::MAX_PREVIEW_FILE_BYTES / std::mem::size_of::<engine_splat::types::SplatGpu>();
        for id in world.entity_ids().to_vec() {
            let Some(mut reference) = world.get_comp_mut::<SplatAssetRefComp>(id) else {
                continue;
            };
            let uri = reference.source_uri.take()?;
            let mut opts = import_options_from_asset_ref(&reference);
            let key = (uri.clone(), opts.cache_hash());
            let (asset, count) = if let Some(&cached) = loaded.get(&key) {
                cached
            } else {
                let format = AssetFormat::from_path(std::path::Path::new(&uri))?;
                let bytes = vfs.read_res_bytes(&uri).ok()?;
                bytes_left = bytes_left.checked_sub(bytes.len())?;
                opts.max_splats = opts.max_splats.min(points_left as u32);
                opts.base_dir = vfs.resolve_native_path(&uri)
                    .and_then(|p| p.parent().map(|d| d.to_path_buf()));
                let (wb, _) = import_splats_from_bytes(&uri, &bytes, format, &opts).ok()?;
                let count = wb.splats.len();
                let asset = assets.insert_world_buffer(wb, None);
                loaded.insert(key, (asset, count));
                (asset, count)
            };
            points_left = points_left.checked_sub(count)?;
            reference.asset = asset;
        }
        let wb = bake_world_with_assets(world, &mut assets, Some(0.08));
        if wb.splats.is_empty() {
            return None;
        }
        let mut model = Self::from_world_buffer(&wb, "Prefab Baked Splats");
        // This CPU rasterizer draws hard discs. Include part of the Gaussian falloff at
        // seams, especially on thin roofs and walls viewed from oblique angles.
        for point in &mut model.points {
            point.radius *= 1.35;
        }
        Some(model)
    }

    /// Decode a `.cvol` sparse brick volume asset into density/temperature preview points.
    pub fn from_cvol_bytes(bytes: &[u8]) -> Result<Self, String> {
        let asset = engine_volume::VolumeAsset::from_bytes(bytes)?;
        let Some(frame) = asset.frame_at(0, 0) else {
            return Err(t("preview.turntable.cvol_asset_contains_no_frames") /* CVOL asset contains no frames */.into());
        };
        let [bx, by, bz] = frame.brick_dims;
        let [dx, dy, dz] = frame.voxel_dims;
        let mut points = Vec::new();
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let mut non_empty = 0usize;

        for z in 0..bz {
            for y in 0..by {
                for x in 0..bx {
                    let gidx = ((z * by + y) * bx + x) as usize;
                    let bidx = frame
                        .indirection_grid
                        .get(gidx)
                        .copied()
                        .unwrap_or(u32::MAX);
                    if bidx == u32::MAX || (bidx as usize) >= frame.brick_meta.len() {
                        continue;
                    }
                    non_empty += 1;
                    let p = Vec3::new(
                        ((x as f32 + 0.5) / bx.max(1) as f32) - 0.5,
                        ((y as f32 + 0.5) / by.max(1) as f32) - 0.5,
                        ((z as f32 + 0.5) / bz.max(1) as f32) - 0.5,
                    );
                    aabb_min = aabb_min.min(p);
                    aabb_max = aabb_max.max(p);
                    let meta = frame.brick_meta[bidx as usize];
                    let max_d = ((meta.density_min_max >> 16) as f32 / 65535.0).clamp(0.0, 1.0);
                    let max_t = ((meta.temp_min_max >> 16) as f32 / 65535.0).clamp(0.0, 1.0);
                    let rgb = if frame.has_temperature && max_t > 0.2 {
                        [255, (115.0 + max_t * 125.0) as u8, (40.0 + max_t * 65.0) as u8]
                    } else {
                        let v = (140.0 + max_d * 105.0) as u8;
                        [v, v.saturating_add(4), v.saturating_add(10)]
                    };
                    points.push(PreviewPoint {
                        pos: p,
                        normal: Vec3::Y,
                        rgb,
                        radius: (0.9 / bx.max(by).max(bz).max(1) as f32).clamp(0.02, 0.25),
                    });
                }
            }
        }
        if !aabb_min.is_finite() {
            let (bmin, bmax) = asset.bounds_vec3();
            aabb_min = bmin;
            aabb_max = bmax;
        }
        Ok(Self {
            points,
            total_splats: non_empty,
            aabb_min,
            aabb_max,
            format_label: format!(
                "Volume .cvol ({dx}x{dy}x{dz}, {}f)",
                asset.frame_count()
            ),
        })
    }

    pub fn bounds_size(&self) -> Vec3 {
        (self.aabb_max - self.aabb_min).max(Vec3::splat(0.001))
    }

    pub fn center(&self) -> Vec3 {
        (self.aabb_min + self.aabb_max) * 0.5
    }

    pub fn estimated_memory_bytes(&self) -> usize {
        self.total_splats * 64
    }
}

/// Rasterize `model` into a `width × height` `ColorImage` using a studio 3-point shaded Z-buffer.
pub fn rasterize_turntable(
    model: &TurntableModel,
    cam: &TurntableCamera,
    width: u32,
    height: u32,
) -> ColorImage {
    let w = width.clamp(32, 512) as usize;
    let h = height.clamp(32, 512) as usize;
    let mut pixels = vec![Color32::TRANSPARENT; w * h];
    let mut zbuf = vec![f32::INFINITY; w * h];

    // 1. Fill studio background
    for y in 0..h {
        let grad = y as f32 / h.max(1) as f32;
        for x in 0..w {
            pixels[y * w + x] = match cam.bg {
                TurntableBg::DarkSlate => {
                    let r = (18.0 + (1.0 - grad) * 14.0) as u8;
                    let g = (21.0 + (1.0 - grad) * 16.0) as u8;
                    let b = (28.0 + (1.0 - grad) * 20.0) as u8;
                    Color32::from_rgb(r, g, b)
                }
                TurntableBg::Checkerboard => {
                    let odd = ((x / 10) + (y / 10)) % 2 == 1;
                    if odd {
                        Color32::from_rgb(46, 50, 58)
                    } else {
                        Color32::from_rgb(34, 37, 44)
                    }
                }
                TurntableBg::StudioLight => {
                    let v = (205.0 + (1.0 - grad) * 30.0) as u8;
                    Color32::from_rgb(v, v, v.saturating_add(4))
                }
            };
        }
    }

    // 2. Build orbiting perspective camera framing model AABB cleanly
    let center = model.center();
    let radius = (model.bounds_size().length() * 0.5).max(0.25);
    let pitch = cam.pitch.clamp(-1.35, 1.35);
    let dist = (radius * 2.55) / cam.zoom.clamp(0.25, 4.0);
    let eye = center
        + Vec3::new(
            cam.yaw.cos() * pitch.cos(),
            pitch.sin(),
            cam.yaw.sin() * pitch.cos(),
        ) * dist;

    let view = Mat4::look_at_rh(eye, center, Vec3::Y);
    let aspect = w as f32 / h.max(1) as f32;
    let proj = Mat4::perspective_rh(42.0_f32.to_radians(), aspect, (dist * 0.02).max(0.01), dist * 10.0);
    let vp = proj * view;

    // 3. Optional ground reference grid at aabb_min.y
    if cam.show_grid {
        let grid_y = model.aabb_min.y;
        let extent = (radius * 1.4).max(0.5);
        let grid_col = match cam.bg {
            TurntableBg::StudioLight => Color32::from_rgb(165, 170, 180),
            _ => Color32::from_rgb(44, 52, 66),
        };
        for i in -4..=4 {
            let t = i as f32 * (extent * 0.25);
            draw_3d_line(
                &mut pixels,
                &mut zbuf,
                w,
                h,
                &vp,
                Vec3::new(center.x - extent, grid_y, center.z + t),
                Vec3::new(center.x + extent, grid_y, center.z + t),
                grid_col,
            );
            draw_3d_line(
                &mut pixels,
                &mut zbuf,
                w,
                h,
                &vp,
                Vec3::new(center.x + t, grid_y, center.z - extent),
                Vec3::new(center.x + t, grid_y, center.z + extent),
                grid_col,
            );
        }
    }

    // 4. Studio 3-point lighting vectors
    let key_dir = Vec3::new(0.55, 0.78, 0.42).normalize();
    let fill_dir = Vec3::new(-0.65, 0.25, -0.45).normalize();
    let view_dir = (eye - center).normalize_or_zero();
    let focal_px = (h as f32) / (2.0 * (21.0_f32.to_radians()).tan());

    // 5. Z-buffered splat disc rasterization
    for pt in &model.points {
        let clip = vp * Vec4::new(pt.pos.x, pt.pos.y, pt.pos.z, 1.0);
        if clip.w <= 1e-4 {
            continue;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x < -1.15 || ndc.x > 1.15 || ndc.y < -1.15 || ndc.y > 1.15 || ndc.z < 0.0 || ndc.z > 1.0 {
            continue;
        }
        let sx = (ndc.x * 0.5 + 0.5) * w as f32;
        let sy = (0.5 - ndc.y * 0.5) * h as f32;
        let px_rad = ((pt.radius * focal_px / clip.w).clamp(1.0, 9.0)).round() as i32;

        // 3-point cel/studio shading so pixel-art splats read cleanly with depth
        let key = pt.normal.dot(key_dir).max(0.0);
        let fill = pt.normal.dot(fill_dir).max(0.0) * 0.30;
        let rim = (1.0 - pt.normal.dot(view_dir).abs()).powf(2.4) * 0.22;
        let lit = (0.36 + key * 0.76 + fill + rim).clamp(0.24, 1.25);
        let col = Color32::from_rgb(
            (pt.rgb[0] as f32 * lit).clamp(0.0, 255.0) as u8,
            (pt.rgb[1] as f32 * lit).clamp(0.0, 255.0) as u8,
            (pt.rgb[2] as f32 * lit).clamp(0.0, 255.0) as u8,
        );

        let cx = sx as i32;
        let cy = sy as i32;
        let r2 = px_rad * px_rad;
        let min_y = (cy - px_rad).max(0);
        let max_y = (cy + px_rad).min(h as i32 - 1);
        let min_x = (cx - px_rad).max(0);
        let max_x = (cx + px_rad).min(w as i32 - 1);
        for py in min_y..=max_y {
            let dy = py - cy;
            let row = py as usize * w;
            for px in min_x..=max_x {
                let dx = px - cx;
                if px_rad > 1 && dx * dx + dy * dy > r2 {
                    continue;
                }
                let idx = row + px as usize;
                if ndc.z < zbuf[idx] {
                    zbuf[idx] = ndc.z;
                    pixels[idx] = col;
                }
            }
        }
    }

    // 6. Optional wireframe AABB overlay
    if cam.show_bounds {
        let mn = model.aabb_min;
        let mx = model.aabb_max;
        let c = [
            Vec3::new(mn.x, mn.y, mn.z),
            Vec3::new(mx.x, mn.y, mn.z),
            Vec3::new(mx.x, mx.y, mn.z),
            Vec3::new(mn.x, mx.y, mn.z),
            Vec3::new(mn.x, mn.y, mx.z),
            Vec3::new(mx.x, mn.y, mx.z),
            Vec3::new(mx.x, mx.y, mx.z),
            Vec3::new(mn.x, mx.y, mx.z),
        ];
        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        let box_col = Color32::from_rgb(80, 180, 255);
        for (a, b) in edges {
            draw_3d_line(&mut pixels, &mut zbuf, w, h, &vp, c[a], c[b], box_col);
        }
    }

    ColorImage {
        size: [w, h],
        pixels,
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_3d_line(
    pixels: &mut [Color32],
    zbuf: &mut [f32],
    w: usize,
    h: usize,
    vp: &Mat4,
    a: Vec3,
    b: Vec3,
    col: Color32,
) {
    let ca = *vp * Vec4::new(a.x, a.y, a.z, 1.0);
    let cb = *vp * Vec4::new(b.x, b.y, b.z, 1.0);
    if ca.w <= 1e-4 || cb.w <= 1e-4 {
        return;
    }
    let na = ca.truncate() / ca.w;
    let nb = cb.truncate() / cb.w;
    let x0 = (na.x * 0.5 + 0.5) * w as f32;
    let y0 = (0.5 - na.y * 0.5) * h as f32;
    let x1 = (nb.x * 0.5 + 0.5) * w as f32;
    let y1 = (0.5 - nb.y * 0.5) * h as f32;
    let steps = ((x1 - x0).abs().max((y1 - y0).abs()).ceil() as usize).clamp(1, 512);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (x0 + (x1 - x0) * t).round() as i32;
        let y = (y0 + (y1 - y0) * t).round() as i32;
        let z = na.z + (nb.z - na.z) * t;
        if x >= 0 && x < w as i32 && y >= 0 && y < h as i32 && z >= 0.0 && z <= 1.0 {
            let idx = y as usize * w + x as usize;
            if z <= zbuf[idx] + 0.002 {
                pixels[idx] = col;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_render_config::render_settings::{AnimMode, FootprintShape};
    use engine_splat::types::SplatGpu;

    #[test]
    fn rasterize_splats_turntable_produces_non_empty_pixels_and_rotates() {
        let mut splats = Vec::new();
        for i in 0..64 {
            let ang = i as f32 * 0.35;
            let p = Vec3::new(ang.cos() * 0.6, (i as f32 / 64.0) - 0.5, ang.sin() * 0.6);
            splats.push(SplatGpu::new(
                p,
                1.0,
                [0.015, 0.0, 0.0, 0.015, 0.0, 0.015],
                [230, 95, 70],
                0,
                1,
                FootprintShape::HardDisc,
                0,
                p.normalize_or_zero(),
                AnimMode::default(),
                0.0,
                0.0,
                0.0,
            ));
        }
        let wb = WorldBuffer::from_splats("test", splats);

        let model = TurntableModel::from_world_buffer(&wb, "Test Splats");
        assert_eq!(model.total_splats, 64);
        assert_eq!(model.points.len(), 64);

        let mut cam = TurntableCamera::default();
        let img_a = rasterize_turntable(&model, &cam, 96, 96);
        assert_eq!(img_a.size, [96, 96]);

        // Ensure warm reddish splat pixels were actually drawn over dark slate bg
        let warm_pixels = img_a
            .pixels
            .iter()
            .filter(|c| c.r() > c.b().saturating_add(40))
            .count();
        assert!(warm_pixels > 20, "expected shaded splat pixels, got {warm_pixels}");

        // Rotate camera and ensure rendered image changes
        cam.yaw += 1.2;
        cam.show_bounds = true;
        let img_b = rasterize_turntable(&model, &cam, 96, 96);
        assert_ne!(img_a.pixels, img_b.pixels);
    }
}
