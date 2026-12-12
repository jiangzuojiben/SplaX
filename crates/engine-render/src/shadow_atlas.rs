//! Dynamic 2048x2048 Buddy Shadow Atlas Allocator, Camera Frustum Extraction,
//! Point-Light Cube-Face Culling, Area-Light Virtual Perspective Frustum, and Per-Tile Dirty Cache.

use glam::{Mat4, Vec3, Vec4};
use std::collections::HashMap;

pub const SHADOW_ATLAS_SIZE: u32 = 2048;
pub const SHADOW_ATLAS_COLS: u32 = 4;
pub const SHADOW_ATLAS_TILE: u32 = SHADOW_ATLAS_SIZE / SHADOW_ATLAS_COLS; // 512
pub const SHADOW_ATLAS_LEAF_PX: u32 = 128;
const LEAF_GRID: usize = (SHADOW_ATLAS_SIZE / SHADOW_ATLAS_LEAF_PX) as usize; // 16

/// Allocated pixel rectangle inside the 2048x2048 local shadow atlas.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AtlasTileRect {
    pub x: u32,
    pub y: u32,
    pub size: u32,
}

impl AtlasTileRect {
    #[inline]
    pub fn viewport(&self) -> [f32; 4] {
        [
            self.x as f32,
            self.y as f32,
            self.size as f32,
            self.size as f32,
        ]
    }

    #[inline]
    pub fn uv_rect(&self) -> [f32; 4] {
        let inv = 1.0 / (SHADOW_ATLAS_SIZE as f32);
        [
            (self.x as f32) * inv,
            (self.y as f32) * inv,
            (self.size as f32) * inv,
            (self.size as f32) * inv,
        ]
    }
}

/// Fast zero-heap 16x16 bitmask Buddy Allocator over the 2048x2048 local shadow atlas.
/// Supports power-of-two tile sizes: 512x512 (4x4 leaves), 256x256 (2x2 leaves), 128x128 (1x1 leaf).
#[derive(Clone, Debug, Default)]
pub struct BuddyShadowAtlas {
    rows: [u16; LEAF_GRID],
}

impl BuddyShadowAtlas {
    pub fn new() -> Self {
        Self {
            rows: [0u16; LEAF_GRID],
        }
    }

    pub fn clear(&mut self) {
        self.rows = [0u16; LEAF_GRID];
    }

    /// Try to allocate an aligned square tile of `size_px` (512, 256, or 128).
    /// If the requested size does not fit, optionally falls back to smaller tiers (`512 -> 256 -> 128`).
    pub fn allocate_with_fallback(&mut self, desired_px: u32, min_px: u32) -> Option<AtlasTileRect> {
        let mut sz = desired_px.clamp(SHADOW_ATLAS_LEAF_PX, SHADOW_ATLAS_TILE);
        // Snap down to supported power-of-two tier
        sz = if sz >= 512 {
            512
        } else if sz >= 256 {
            256
        } else {
            128
        };
        let min_tier = min_px.clamp(SHADOW_ATLAS_LEAF_PX, SHADOW_ATLAS_TILE);
        loop {
            if let Some(rect) = self.allocate_exact(sz) {
                return Some(rect);
            }
            if sz <= min_tier || sz <= SHADOW_ATLAS_LEAF_PX {
                return None;
            }
            sz /= 2;
        }
    }

    /// Try to allocate an exact aligned tile of size `512`, `256`, or `128`.
    pub fn allocate_exact(&mut self, size_px: u32) -> Option<AtlasTileRect> {
        let span = match size_px {
            512 => 4usize,
            256 => 2usize,
            128 => 1usize,
            _ => return None,
        };
        let row_mask_base: u16 = (1u16 << span) - 1;
        let mut y = 0usize;
        while y + span <= LEAF_GRID {
            let mut x = 0usize;
            while x + span <= LEAF_GRID {
                let mask = row_mask_base << x;
                let mut free = true;
                for r in 0..span {
                    if (self.rows[y + r] & mask) != 0 {
                        free = false;
                        break;
                    }
                }
                if free {
                    for r in 0..span {
                        self.rows[y + r] |= mask;
                    }
                    return Some(AtlasTileRect {
                        x: (x as u32) * SHADOW_ATLAS_LEAF_PX,
                        y: (y as u32) * SHADOW_ATLAS_LEAF_PX,
                        size: size_px,
                    });
                }
                x += span;
            }
            y += span;
        }
        None
    }

    pub fn used_leaf_cells(&self) -> u32 {
        self.rows.iter().map(|r| r.count_ones()).sum()
    }
}

/// Choose desired shadow tile resolution (512 / 256 / 128) from projected screen coverage
/// with ±15% hysteresis against `prev_res` to prevent resolution thrashing during slow camera moves.
pub fn select_shadow_tile_resolution(
    projected_coverage: f32,
    is_point_face: bool,
    prev_res: Option<u32>,
) -> u32 {
    if is_point_face {
        let thresh_256 = if prev_res == Some(256) { 0.24 } else { 0.30 };
        if projected_coverage >= thresh_256 {
            256
        } else {
            128
        }
    } else {
        let thresh_512 = if prev_res == Some(512) { 0.36 } else { 0.44 };
        let thresh_256 = if prev_res == Some(256) { 0.11 } else { 0.14 };
        if projected_coverage >= thresh_512 {
            512
        } else if projected_coverage >= thresh_256 {
            256
        } else {
            128
        }
    }
}

/// Persistent per-tile signature & resolution-hysteresis tracker for the Local Shadow Atlas.
/// Allows incremental static shadow updates when only a single local light moves, and 0 redraws
/// when only the camera moves (while static local lights remain unchanged).
#[derive(Clone, Debug, Default)]
pub struct LocalShadowTileCache {
    /// Last rendered `(AtlasTileRect -> static_job_signature)` inside `local_shadow_static_tex`.
    pub rendered_tiles: HashMap<AtlasTileRect, u64>,
    /// Last allocated resolution tier per light hash (for ±15% hysteresis).
    pub light_res_history: HashMap<u64, u32>,
}

impl LocalShadowTileCache {
    pub fn invalidate_all(&mut self) {
        self.rendered_tiles.clear();
    }

    pub fn prev_resolution(&self, light_key: u64) -> Option<u32> {
        self.light_res_history.get(&light_key).copied()
    }

    pub fn record_resolution(&mut self, light_key: u64, res: u32) {
        self.light_res_history.insert(light_key, res);
    }

    /// Given the current frame's `(rect, job_sig)` list, return which job indices are dirty
    /// (missing from cache or signature mismatch) and whether a full clear is required.
    pub fn diff_dirty_jobs(&self, jobs: &[(AtlasTileRect, u64)], force_full: bool) -> (bool, Vec<usize>) {
        if force_full {
            return (true, (0..jobs.len()).collect());
        }
        // If any previously rendered tile no longer matches the current tile partitioning
        // (e.g. a 512 tile split into 256s or vice versa), trigger a clean full rebuild once.
        if self.rendered_tiles.len() != jobs.len() {
            return (true, (0..jobs.len()).collect());
        }
        let mut dirty = Vec::new();
        for (idx, &(rect, sig)) in jobs.iter().enumerate() {
            match self.rendered_tiles.get(&rect) {
                Some(&prev_sig) if prev_sig == sig => {}
                Some(_) => dirty.push(idx),
                None => {
                    // Tile layout shifted -> clean full rebuild
                    return (true, (0..jobs.len()).collect());
                }
            }
        }
        (false, dirty)
    }

    pub fn commit(&mut self, jobs: &[(AtlasTileRect, u64)]) {
        self.rendered_tiles.clear();
        for &(rect, sig) in jobs {
            self.rendered_tiles.insert(rect, sig);
        }
    }
}

/// 6-plane world-space camera frustum extracted via Gribb-Hartmann from `view_proj`
/// (exact for both Perspective and Orthographic wgpu `[0, 1]` Z clip space).
#[derive(Copy, Clone, Debug)]
pub struct CameraFrustum {
    /// Planes `(nx, ny, nz, d)` where `dot(n, p) + d >= 0` is inside the frustum.
    pub planes: [Vec4; 6],
}

impl CameraFrustum {
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let raw = [
            r3 + r0, // Left:   x + w >= 0
            r3 - r0, // Right:  w - x >= 0
            r3 + r1, // Bottom: y + w >= 0
            r3 - r1, // Top:    w - y >= 0
            r2,      // Near:   z >= 0 (wgpu NDC Z in [0, 1])
            r3 - r2, // Far:    w - z >= 0
        ];
        let mut planes = [Vec4::ZERO; 6];
        for (i, p) in raw.iter().enumerate() {
            let len = Vec3::new(p.x, p.y, p.z).length();
            planes[i] = if len > 1e-6 { *p / len } else { Vec4::new(0.0, 0.0, 0.0, 1.0) };
        }
        Self { planes }
    }

    #[inline]
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        let r = radius.max(0.0);
        for p in &self.planes {
            let dist = p.x * center.x + p.y * center.y + p.z * center.z + p.w;
            if dist < -r {
                return false;
            }
        }
        true
    }

    /// Test whether a PointLight's 90-degree cube-face pyramid (apex `pos`, range `radius`,
    /// forward axis `face_dir`) can possibly affect the camera frustum AND intersects the scene AABB.
    pub fn intersects_point_face(
        &self,
        pos: Vec3,
        radius: f32,
        face_dir: Vec3,
        scene_min: Vec3,
        scene_max: Vec3,
    ) -> bool {
        // 1. Tight bounding sphere of the 90-deg square pyramid of height `radius`:
        //    Base corners are at `pos + radius * (face_dir ± u ± v)` (dist = sqrt(3)*r, clamped to sphere radius `r`).
        //    Since the point light cuts off at sphere `radius`, the cube-face sector is a spherical pyramid of radius `r`,
        //    bounded tightly by sphere centered at `pos + face_dir * (0.5 * r)` with radius `0.866 * r`.
        let sector_center = pos + face_dir * (0.5 * radius);
        let sector_radius = 0.87 * radius;
        if !self.intersects_sphere(sector_center, sector_radius) {
            return false;
        }
        // 2. Scene AABB half-space check: if entire scene is strictly behind the face plane, skip!
        let max_corner = Vec3::new(
            if face_dir.x >= 0.0 { scene_max.x } else { scene_min.x },
            if face_dir.y >= 0.0 { scene_max.y } else { scene_min.y },
            if face_dir.z >= 0.0 { scene_max.z } else { scene_min.z },
        );
        if (max_corner - pos).dot(face_dir) < -0.1 {
            return false;
        }
        // Also check sphere vs scene AABB
        let clamped = sector_center.clamp(scene_min, scene_max);
        (sector_center - clamped).length_squared() <= sector_radius * sector_radius
    }
}

/// Build a virtual perspective shadow frustum positioned behind a Rect/Disk Area Light emitter
/// so the emitter plane sits cleanly inside the frustum cross-section (near plane at emitter).
pub struct AreaShadowFrustum {
    pub view: Mat4,
    pub proj: Mat4,
    pub view_proj: Mat4,
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub aspect: f32,
    pub focal_x_px: f32,
    pub focal_y_px: f32,
    pub focal_px: f32,
}

pub fn build_area_light_shadow_frustum(
    pos: Vec3,
    normal: Vec3,
    up: Vec3,
    half_w: f32,
    half_h: f32,
    radius: f32,
    barn_door_angle_deg: f32,
    tile_px: f32,
) -> AreaShadowFrustum {
    let hw = half_w.max(0.025);
    let hh = half_h.max(0.025);
    let aspect = (hw / hh).clamp(0.35, 2.85);
    let fov_y = (barn_door_angle_deg * 2.0).clamp(40.0, 126.0).to_radians();
    let tan_half_y = (fov_y * 0.5).tan().max(0.15);
    let tan_half_x = (tan_half_y * aspect).max(0.15);
    let d_back_y = hh * 1.15 / tan_half_y;
    let d_back_x = hw * 1.15 / tan_half_x;
    let d_back = d_back_y
        .max(d_back_x)
        .clamp(0.12, (radius * 0.65).max(0.2));
    let eye = pos - normal * d_back;
    let safe_up = if up.cross(normal).length_squared() > 1e-4 {
        up
    } else if normal.y.abs() > 0.96 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let view = Mat4::look_at_rh(eye, pos + normal, safe_up);
    let near = (d_back * 0.85).max(0.05);
    let far = (d_back + radius).max(near + 0.25);
    let proj = Mat4::perspective_rh(fov_y, aspect, near, far);
    let view_proj = proj * view;
    let focal_y_px = 0.5 * tile_px / tan_half_y;
    let focal_x_px = 0.5 * tile_px / tan_half_x;
    AreaShadowFrustum {
        view,
        proj,
        view_proj,
        near,
        far,
        fov_y,
        aspect,
        focal_x_px,
        focal_y_px,
        focal_px: focal_y_px,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buddy_allocator_packs_mixed_tiers_without_overlap() {
        let mut atlas = BuddyShadowAtlas::new();
        // 16 macro 512x512 tiles = 256 leaf cells
        let t512 = atlas.allocate_exact(512).unwrap();
        assert_eq!(t512, AtlasTileRect { x: 0, y: 0, size: 512 });
        let t256_a = atlas.allocate_exact(256).unwrap();
        let t256_b = atlas.allocate_exact(256).unwrap();
        assert_eq!(t256_a.size, 256);
        assert_eq!(t256_b.size, 256);
        assert_ne!(t256_a, t256_b);
        let t128 = atlas.allocate_exact(128).unwrap();
        assert_eq!(t128.size, 128);
        assert_eq!(atlas.used_leaf_cells(), 16 + 4 + 4 + 1);

        // Fill remaining space with 128 tiles (should allocate 256 - 25 = 231 more)
        let mut extra = 0;
        while atlas.allocate_exact(128).is_some() {
            extra += 1;
        }
        assert_eq!(extra, 256 - 25);
        assert!(atlas.allocate_with_fallback(512, 128).is_none());
    }

    #[test]
    fn resolution_hysteresis_prevents_oscillation() {
        // Without history, 0.40 -> 256; with prev 512, 0.40 stays 512!
        assert_eq!(select_shadow_tile_resolution(0.40, false, None), 256);
        assert_eq!(select_shadow_tile_resolution(0.40, false, Some(512)), 512);
        assert_eq!(select_shadow_tile_resolution(0.30, false, Some(512)), 256);
    }

    #[test]
    fn local_tile_cache_reports_single_dirty_tile() {
        let mut cache = LocalShadowTileCache::default();
        let r0 = AtlasTileRect { x: 0, y: 0, size: 512 };
        let r1 = AtlasTileRect { x: 512, y: 0, size: 512 };
        let jobs0 = vec![(r0, 1001u64), (r1, 2002u64)];
        let (full, dirty) = cache.diff_dirty_jobs(&jobs0, false);
        assert!(full);
        assert_eq!(dirty, vec![0, 1]);
        cache.commit(&jobs0);

        // Identical frame -> 0 dirty jobs!
        let (full2, dirty2) = cache.diff_dirty_jobs(&jobs0, false);
        assert!(!full2);
        assert!(dirty2.is_empty());

        // Only tile 1 changes signature -> incremental single-tile redraw!
        let jobs1 = vec![(r0, 1001u64), (r1, 9999u64)];
        let (full3, dirty3) = cache.diff_dirty_jobs(&jobs1, false);
        assert!(!full3);
        assert_eq!(dirty3, vec![1]);
    }

    #[test]
    fn frustum_culls_behind_camera_and_keeps_in_front() {
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(60f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let fr = CameraFrustum::from_view_proj(proj * view);
        assert!(fr.intersects_sphere(Vec3::ZERO, 1.0));
        assert!(!fr.intersects_sphere(Vec3::new(0.0, 0.0, 15.0), 1.0));
        assert!(!fr.intersects_sphere(Vec3::new(50.0, 0.0, 0.0), 1.0));
    }

    #[test]
    fn wide_area_light_frustum_matches_emitter_aspect_and_bounds() {
        let fr = build_area_light_shadow_frustum(
            Vec3::new(0.0, 2.0, -4.0),
            Vec3::Z,
            Vec3::Y,
            3.2, // 6.4m wide LED wall
            1.6, // 3.2m tall -> 2:1 aspect
            14.0,
            60.0,
            512.0,
        );
        assert!((fr.aspect - 2.0).abs() < 1e-4);
        assert!((fr.focal_y_px / fr.focal_x_px - 2.0).abs() < 1e-4);
        // Corners of the emitter rectangle must stay inside NDC [-1, 1] and in front of near plane
        for sx in [-3.2f32, 3.2] {
            for sy in [-1.6f32, 1.6] {
                let corner = Vec3::new(sx, 2.0 + sy, -4.0);
                let ndc = fr.view_proj.project_point3(corner);
                assert!(
                    ndc.x.abs() <= 1.0 && ndc.y.abs() <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0,
                    "Emitter corner {corner:?} fell outside shadow frustum: {ndc:?}"
                );
            }
        }
    }
}
