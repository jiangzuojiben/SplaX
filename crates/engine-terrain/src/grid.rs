use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

pub const MIN_GRID_DIM: u32 = 2;
pub const MAX_GRID_DIM: u32 = 2048;
pub const MIN_CHUNK_SIZE: u32 = 4;
pub const MAX_CHUNK_SIZE: u32 = 64;
pub const MIN_CELL_SIZE: f32 = 0.04;
pub const MAX_CELL_SIZE: f32 = 16.0;

/// Inclusive vertex-coordinate rectangle `[min_x..=max_x, min_z..=max_z]` marking a modified
/// region of a `HeightfieldGrid` for O(brush_area) incremental `GpuTerrainField` texture uploads.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct DirtyRect {
    pub min_x: u32,
    pub min_z: u32,
    pub max_x: u32,
    pub max_z: u32,
}

impl DirtyRect {
    #[inline]
    pub fn new(min_x: u32, min_z: u32, max_x: u32, max_z: u32) -> Self {
        Self {
            min_x: min_x.min(max_x),
            min_z: min_z.min(max_z),
            max_x: max_x.max(min_x),
            max_z: max_z.max(min_z),
        }
    }

    #[inline]
    pub fn width(self) -> u32 {
        self.max_x.saturating_sub(self.min_x) + 1
    }

    #[inline]
    pub fn height(self) -> u32 {
        self.max_z.saturating_sub(self.min_z) + 1
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_z: self.min_z.min(other.min_z),
            max_x: self.max_x.max(other.max_x),
            max_z: self.max_z.max(other.max_z),
        }
    }

    #[inline]
    pub fn expand_halo(self, halo: u32, grid_x: u32, grid_z: u32) -> Self {
        let max_ix = grid_x.saturating_sub(1);
        let max_iz = grid_z.saturating_sub(1);
        Self {
            min_x: self.min_x.saturating_sub(halo).min(max_ix),
            min_z: self.min_z.saturating_sub(halo).min(max_iz),
            max_x: self.max_x.saturating_add(halo).min(max_ix),
            max_z: self.max_z.saturating_add(halo).min(max_iz),
        }
    }
}

/// Shared CPU-packed world-space terrain field consumed by `GpuTerrainField` (for GPU Clipmap
/// terrain rendering, Water shoaling / shoreline reflection / river flow, MPM collision & Chemistry).
#[derive(Clone, Debug)]
pub struct TerrainFieldPack {
    pub grid_x: u32,
    pub grid_z: u32,
    pub world_min_x: f32,
    pub world_min_z: f32,
    pub world_size_x: f32,
    pub world_size_z: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub water_level: Option<f32>,
    /// Row-major `grid_x * grid_z`: `[world_height, nx, ny, nz]`.
    pub height_normal_rgba: Vec<[f32; 4]>,
    /// Row-major `grid_x * grid_z`: `[biome_id_f32, moisture_01, flow_x, flow_z]`.
    pub biome_flow_rgba: Vec<[f32; 4]>,
}

/// Incremental sub-rectangle payload for `GpuTerrainField::upload_dirty_rect`.
#[derive(Clone, Debug)]
pub struct TerrainFieldSubRect {
    pub rect: DirtyRect,
    /// Row-major `rect.width() * rect.height()`: `[world_height, nx, ny, nz]`.
    pub height_normal_rgba: Vec<[f32; 4]>,
    /// Row-major `rect.width() * rect.height()`: `[biome_id_f32, moisture_01, flow_x, flow_z]`.
    pub biome_flow_rgba: Vec<[f32; 4]>,
}

#[inline]
pub fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Structured query result returned by `HeightfieldGrid::sample` / CLI `splax terrain query`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerrainSample {
    pub pos: [f32; 3],
    pub height: f32,
    pub normal: [f32; 3],
    pub slope_deg: f32,
    pub biome_id: u8,
    pub biome_name: String,
    pub water_depth: f32,
    pub is_underwater: bool,
    pub flow: [f32; 2],
}

/// Result of an analytic raycast against a `HeightfieldGrid`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TerrainRaycastHit {
    pub distance: f32,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub biome_id: u8,
}

/// Row-major 2.5D heightfield + per-cell byte biome ID + moisture + 2D flow vector field.
/// Centered in local space around XZ `(0, 0)`.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightfieldGrid {
    pub grid_x: u32,
    pub grid_z: u32,
    pub cell_size: f32,
    pub chunk_size: u32,
    pub heights: Vec<f32>,
    pub biomes: Vec<u8>,
    pub moisture: Vec<u8>,
    pub flow: Vec<[f32; 2]>,
    pub water_level: Option<f32>,
}

impl HeightfieldGrid {
    pub fn new(grid_x: u32, grid_z: u32, cell_size: f32, chunk_size: u32) -> Self {
        let gx = grid_x.clamp(MIN_GRID_DIM, MAX_GRID_DIM);
        let gz = grid_z.clamp(MIN_GRID_DIM, MAX_GRID_DIM);
        let cs = sanitize_f32(cell_size, 0.15).clamp(MIN_CELL_SIZE, MAX_CELL_SIZE);
        let ck = chunk_size.clamp(MIN_CHUNK_SIZE, MAX_CHUNK_SIZE);
        let len = (gx as usize) * (gz as usize);
        Self {
            grid_x: gx,
            grid_z: gz,
            cell_size: cs,
            chunk_size: ck,
            heights: vec![0.0; len],
            biomes: vec![0u8; len],
            moisture: vec![128u8; len],
            flow: vec![[0.0, 0.0]; len],
            water_level: None,
        }
    }

    #[inline]
    pub fn cell_count(&self) -> usize {
        (self.grid_x as usize) * (self.grid_z as usize)
    }

    #[inline]
    pub fn world_size_x(&self) -> f32 {
        (self.grid_x.saturating_sub(1) as f32) * self.cell_size
    }

    #[inline]
    pub fn world_size_z(&self) -> f32 {
        (self.grid_z.saturating_sub(1) as f32) * self.cell_size
    }

    #[inline]
    pub fn origin_x(&self) -> f32 {
        -0.5 * self.world_size_x()
    }

    #[inline]
    pub fn origin_z(&self) -> f32 {
        -0.5 * self.world_size_z()
    }

    #[inline]
    pub fn idx(&self, ix: u32, iz: u32) -> usize {
        let x = ix.min(self.grid_x - 1) as usize;
        let z = iz.min(self.grid_z - 1) as usize;
        z * (self.grid_x as usize) + x
    }

    #[inline]
    pub fn vertex_local_xz(&self, ix: u32, iz: u32) -> (f32, f32) {
        (
            self.origin_x() + (ix as f32) * self.cell_size,
            self.origin_z() + (iz as f32) * self.cell_size,
        )
    }

    #[inline]
    pub fn height_at_vertex(&self, ix: u32, iz: u32) -> f32 {
        let h = self.heights[self.idx(ix, iz)];
        sanitize_f32(h, 0.0)
    }

    #[inline]
    pub fn contains_local_xz(&self, x: f32, z: f32) -> bool {
        if !x.is_finite() || !z.is_finite() {
            return false;
        }
        let min_x = self.origin_x();
        let min_z = self.origin_z();
        let max_x = min_x + self.world_size_x();
        let max_z = min_z + self.world_size_z();
        x >= min_x && x <= max_x && z >= min_z && z <= max_z
    }

    /// Number of spatial chunks `(chunks_x, chunks_z)` partitioning the `(grid_x - 1) x (grid_z - 1)` cells.
    pub fn chunk_counts(&self) -> (u32, u32) {
        let cells_x = self.grid_x.saturating_sub(1).max(1);
        let cells_z = self.grid_z.saturating_sub(1).max(1);
        let ck = self.chunk_size.clamp(MIN_CHUNK_SIZE, MAX_CHUNK_SIZE);
        (cells_x.div_ceil(ck), cells_z.div_ceil(ck))
    }

    /// Inclusive-exclusive cell range `(x0, x1, z0, z1)` for chunk `(cx, cz)` within `[0, grid_x - 1]`.
    pub fn chunk_cell_range(&self, cx: u32, cz: u32) -> (u32, u32, u32, u32) {
        let ck = self.chunk_size.clamp(MIN_CHUNK_SIZE, MAX_CHUNK_SIZE);
        let max_cx = self.grid_x.saturating_sub(1);
        let max_cz = self.grid_z.saturating_sub(1);
        let x0 = (cx * ck).min(max_cx);
        let x1 = ((cx + 1) * ck).min(max_cx);
        let z0 = (cz * ck).min(max_cz);
        let z1 = ((cz + 1) * ck).min(max_cz);
        (x0, x1, z0, z1)
    }

    /// Compute tight local-space AABB `(min, max)` including optional `water_level`.
    pub fn local_bounds(&self) -> (Vec3, Vec3) {
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &h in &self.heights {
            if h.is_finite() {
                min_y = min_y.min(h);
                max_y = max_y.max(h);
            }
        }
        if let Some(wl) = self.water_level {
            if wl.is_finite() {
                min_y = min_y.min(wl);
                max_y = max_y.max(wl);
            }
        }
        if !min_y.is_finite() || !max_y.is_finite() {
            min_y = -0.5;
            max_y = 0.5;
        }
        let ox = self.origin_x();
        let oz = self.origin_z();
        (
            Vec3::new(ox, min_y - 0.1, oz),
            Vec3::new(ox + self.world_size_x(), max_y + 0.5, oz + self.world_size_z()),
        )
    }

    /// Triangle-interpolated height lookup in local space (clamped safely at terrain borders,
    /// matching Ink Studio `TexturedSurface.heightfield().height(x, z)`).
    pub fn sample_height(&self, local_x: f32, local_z: f32) -> f32 {
        let x = sanitize_f32(local_x, 0.0);
        let z = sanitize_f32(local_z, 0.0);
        let fx = ((x - self.origin_x()) / self.cell_size).clamp(0.0, (self.grid_x - 1) as f32);
        let fz = ((z - self.origin_z()) / self.cell_size).clamp(0.0, (self.grid_z - 1) as f32);

        let ix = (fx.floor() as u32).min(self.grid_x - 2);
        let iz = (fz.floor() as u32).min(self.grid_z - 2);
        let u = (fx - ix as f32).clamp(0.0, 1.0);
        let v = (fz - iz as f32).clamp(0.0, 1.0);

        let h00 = self.height_at_vertex(ix, iz);
        let h10 = self.height_at_vertex(ix + 1, iz);
        let h01 = self.height_at_vertex(ix, iz + 1);
        let h11 = self.height_at_vertex(ix + 1, iz + 1);

        if u + v <= 1.0 {
            h00 + u * (h10 - h00) + v * (h01 - h00)
        } else {
            h11 + (1.0 - u) * (h01 - h11) + (1.0 - v) * (h10 - h11)
        }
    }

    /// Central-difference unit surface normal in local space (always finite, pointing `+Y`,
    /// dividing by actual clamped span so outer border normals stay exact).
    pub fn sample_normal(&self, local_x: f32, local_z: f32) -> Vec3 {
        let x = sanitize_f32(local_x, 0.0);
        let z = sanitize_f32(local_z, 0.0);
        let min_x = self.origin_x();
        let max_x = min_x + self.world_size_x();
        let min_z = self.origin_z();
        let max_z = min_z + self.world_size_z();
        let eps = (self.cell_size * 0.5).max(1e-3);
        let x_l = (x - eps).clamp(min_x, max_x);
        let x_r = (x + eps).clamp(min_x, max_x);
        let z_d = (z - eps).clamp(min_z, max_z);
        let z_u = (z + eps).clamp(min_z, max_z);
        let dx_span = (x_r - x_l).max(1e-5);
        let dz_span = (z_u - z_d).max(1e-5);
        let dhdx = (self.sample_height(x_r, z) - self.sample_height(x_l, z)) / dx_span;
        let dhdz = (self.sample_height(x, z_u) - self.sample_height(x, z_d)) / dz_span;
        let n = Vec3::new(-dhdx, 1.0, -dhdz).normalize_or_zero();
        if n.is_finite() && n.length_squared() > 0.25 {
            n
        } else {
            Vec3::Y
        }
    }

    /// Slope angle in degrees `[0, 90]` at local `(x, z)`.
    pub fn sample_slope_deg(&self, local_x: f32, local_z: f32) -> f32 {
        let n = self.sample_normal(local_x, local_z);
        n.y.clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// Nearest-vertex byte biome material ID at local `(x, z)`.
    pub fn sample_biome(&self, local_x: f32, local_z: f32) -> u8 {
        let x = sanitize_f32(local_x, 0.0);
        let z = sanitize_f32(local_z, 0.0);
        let fx = ((x - self.origin_x()) / self.cell_size).clamp(0.0, (self.grid_x - 1) as f32);
        let fz = ((z - self.origin_z()) / self.cell_size).clamp(0.0, (self.grid_z - 1) as f32);
        let ix = (fx.round() as u32).min(self.grid_x - 1);
        let iz = (fz.round() as u32).min(self.grid_z - 1);
        self.biomes[self.idx(ix, iz)]
    }

    /// Bilinearly interpolated 2D flow vector `(fx, fz)` at local `(x, z)`.
    pub fn sample_flow(&self, local_x: f32, local_z: f32) -> [f32; 2] {
        let x = sanitize_f32(local_x, 0.0);
        let z = sanitize_f32(local_z, 0.0);
        let fx = ((x - self.origin_x()) / self.cell_size).clamp(0.0, (self.grid_x - 1) as f32);
        let fz = ((z - self.origin_z()) / self.cell_size).clamp(0.0, (self.grid_z - 1) as f32);
        let ix = (fx.floor() as u32).min(self.grid_x - 2);
        let iz = (fz.floor() as u32).min(self.grid_z - 2);
        let u = (fx - ix as f32).clamp(0.0, 1.0);
        let v = (fz - iz as f32).clamp(0.0, 1.0);

        let f00 = self.flow[self.idx(ix, iz)];
        let f10 = self.flow[self.idx(ix + 1, iz)];
        let f01 = self.flow[self.idx(ix, iz + 1)];
        let f11 = self.flow[self.idx(ix + 1, iz + 1)];

        let vx0 = f00[0] + (f10[0] - f00[0]) * u;
        let vx1 = f01[0] + (f11[0] - f01[0]) * u;
        let vz0 = f00[1] + (f10[1] - f00[1]) * u;
        let vz1 = f01[1] + (f11[1] - f01[1]) * u;
        [
            sanitize_f32(vx0 + (vx1 - vx0) * v, 0.0),
            sanitize_f32(vz0 + (vz1 - vz0) * v, 0.0),
        ]
    }

    /// Analytic local-space raycast against the heightfield with AABB culling + binary refinement.
    pub fn raycast_local(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<TerrainRaycastHit> {
        if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist <= 0.0 {
            return None;
        }
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return None;
        }
        let (bmin, bmax) = self.local_bounds();
        let (t_enter, t_exit) = intersect_aabb(origin, dir, bmin, bmax)?;
        let t_start = t_enter.max(0.0);
        let t_end = t_exit.min(max_dist);
        if t_end <= t_start {
            return None;
        }

        let base_step = (self.cell_size * 0.45).max(0.025);
        let span = (t_end - t_start).max(1e-5);
        // Adapt step so tall/fine grids ALWAYS march all the way to `t_end` without truncation
        let step = (span / 2048.0).max(base_step);
        let eps_xz = 1e-4f32;
        let in_xz = |x: f32, z: f32| -> bool {
            let min_x = self.origin_x() - eps_xz;
            let max_x = self.origin_x() + self.world_size_x() + eps_xz;
            let min_z = self.origin_z() - eps_xz;
            let max_z = self.origin_z() + self.world_size_z() + eps_xz;
            x >= min_x && x <= max_x && z >= min_z && z <= max_z
        };

        let mut t_prev = t_start;
        let p0 = origin + dir * t_prev;
        let mut diff_prev = p0.y - self.sample_height(p0.x, p0.z);

        // Exact surface start (on-ray!)
        if diff_prev.abs() <= 1e-4 && in_xz(p0.x, p0.z) {
            let n = self.sample_normal(p0.x, p0.z);
            let b = self.sample_biome(p0.x, p0.z);
            return Some(TerrainRaycastHit {
                distance: t_prev,
                position: p0.to_array(),
                normal: n.to_array(),
                biome_id: b,
            });
        }
        // Entering terrain volume through AABB side skirt below surface (`t_prev > 0`): return exact on-ray entry point
        if diff_prev < 0.0 && t_prev > 1e-5 && in_xz(p0.x, p0.z) {
            let n = self.sample_normal(p0.x, p0.z);
            let b = self.sample_biome(p0.x, p0.z);
            return Some(TerrainRaycastHit {
                distance: t_prev,
                position: p0.to_array(),
                normal: n.to_array(),
                biome_id: b,
            });
        }

        let mut t = (t_start + step).min(t_end);
        let max_steps = ((span / step).ceil() as usize).clamp(1, 2050);
        for _ in 0..max_steps {
            let p = origin + dir * t;
            let h = self.sample_height(p.x, p.z);
            let diff = p.y - h;
            if diff <= 0.0 && diff_prev >= 0.0 {
                // Binary search refinement inside [t_prev, t]
                let mut lo = t_prev;
                let mut hi = t;
                for _ in 0..8 {
                    let mid = 0.5 * (lo + hi);
                    let pm = origin + dir * mid;
                    if pm.y - self.sample_height(pm.x, pm.z) <= 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let hit_t = hi;
                let hit_p = origin + dir * hit_t;
                if in_xz(hit_p.x, hit_p.z) {
                    let n = self.sample_normal(hit_p.x, hit_p.z);
                    let b = self.sample_biome(hit_p.x, hit_p.z);
                    return Some(TerrainRaycastHit {
                        distance: hit_t,
                        position: hit_p.to_array(),
                        normal: n.to_array(),
                        biome_id: b,
                    });
                }
            }
            if t >= t_end {
                break;
            }
            t_prev = t;
            diff_prev = diff;
            t = (t + step).min(t_end);
        }
        None
    }

    /// Deterministic per-chunk content hash covering all vertices in chunk `(cx, cz)` plus a 1-ring
    /// neighbor halo (so cliff fill & normals at chunk borders invalidate cleanly when adjacent cells edit!).
    pub fn chunk_content_hash(&self, cx: u32, cz: u32, extra_salt: u64) -> u64 {
        let mut h = DefaultHasher::new();
        "terrain_chunk_v1".hash(&mut h);
        extra_salt.hash(&mut h);
        cx.hash(&mut h);
        cz.hash(&mut h);
        self.grid_x.hash(&mut h);
        self.grid_z.hash(&mut h);
        self.cell_size.to_bits().hash(&mut h);
        self.water_level.map(|w| w.to_bits()).hash(&mut h);

        let (x0, x1, z0, z1) = self.chunk_cell_range(cx, cz);
        let hx0 = x0.saturating_sub(1);
        let hx1 = (x1 + 1).min(self.grid_x - 1);
        let hz0 = z0.saturating_sub(1);
        let hz1 = (z1 + 1).min(self.grid_z - 1);
        for iz in hz0..=hz1 {
            for ix in hx0..=hx1 {
                let i = self.idx(ix, iz);
                self.heights[i].to_bits().hash(&mut h);
                self.biomes[i].hash(&mut h);
                self.moisture[i].hash(&mut h);
                self.flow[i][0].to_bits().hash(&mut h);
                self.flow[i][1].to_bits().hash(&mut h);
            }
        }
        h.finish()
    }

    /// Pack `(height, nx, ny, nz)` into `Rgba32Float` / `Rgba16Float`-ready `[f32; 4]` rows
    /// for zero-storage-buffer GPU MPM heightfield collision (`texture_2d<f32>`).
    pub fn build_height_normal_pixels(&self, world_y_offset: f32, world_y_scale: f32) -> Vec<[f32; 4]> {
        let gx = self.grid_x as usize;
        let gz = self.grid_z as usize;
        let mut out = Vec::with_capacity(gx * gz);
        let sy = if world_y_scale.is_finite() && world_y_scale.abs() > 1e-4 {
            world_y_scale
        } else {
            1.0
        };
        let oy = sanitize_f32(world_y_offset, 0.0);
        for iz in 0..self.grid_z {
            for ix in 0..self.grid_x {
                let (lx, lz) = self.vertex_local_xz(ix, iz);
                let h = self.height_at_vertex(ix, iz) * sy + oy;
                let ln = self.sample_normal(lx, lz);
                // Adjust normal accurately for non-unit vertical scale `sy` (n' ∝ (nx*sy, ny, nz*sy))
                let wn = Vec3::new(ln.x * sy, ln.y, ln.z * sy).normalize_or_zero();
                let n = if wn.is_finite() && wn.length_squared() > 0.25 {
                    wn
                } else {
                    Vec3::Y
                };
                out.push([h, n.x, n.y, n.z]);
            }
        }
        out
    }

    /// Pack `(biome_id as f32, moisture_01, flow_x, flow_z)` rows for shared `GpuTerrainField`.
    pub fn build_biome_flow_pixels(&self) -> Vec<[f32; 4]> {
        let gx = self.grid_x as usize;
        let gz = self.grid_z as usize;
        let mut out = Vec::with_capacity(gx * gz);
        for iz in 0..self.grid_z {
            for ix in 0..self.grid_x {
                let i = self.idx(ix, iz);
                let b = self.biomes[i] as f32;
                let m = (self.moisture[i] as f32) * (1.0 / 255.0);
                let f = self.flow[i];
                out.push([
                    b,
                    m,
                    sanitize_f32(f[0], 0.0),
                    sanitize_f32(f[1], 0.0),
                ]);
            }
        }
        out
    }

    /// Build a compact sub-rectangle payload for incremental `GpuTerrainField` updates after brush/spline edits.
    pub fn build_subrect_field(
        &self,
        rect: DirtyRect,
        world_y_offset: f32,
        world_y_scale: f32,
    ) -> TerrainFieldSubRect {
        let r = rect.expand_halo(0, self.grid_x, self.grid_z);
        let w = r.width() as usize;
        let h = r.height() as usize;
        let mut hn = Vec::with_capacity(w * h);
        let mut bf = Vec::with_capacity(w * h);
        let sy = if world_y_scale.is_finite() && world_y_scale.abs() > 1e-4 {
            world_y_scale
        } else {
            1.0
        };
        let oy = sanitize_f32(world_y_offset, 0.0);
        for iz in r.min_z..=r.max_z {
            for ix in r.min_x..=r.max_x {
                let i = self.idx(ix, iz);
                let (lx, lz) = self.vertex_local_xz(ix, iz);
                let wy = self.height_at_vertex(ix, iz) * sy + oy;
                let ln = self.sample_normal(lx, lz);
                let wn = Vec3::new(ln.x * sy, ln.y, ln.z * sy).normalize_or_zero();
                let n = if wn.is_finite() && wn.length_squared() > 0.25 {
                    wn
                } else {
                    Vec3::Y
                };
                hn.push([wy, n.x, n.y, n.z]);
                let b = self.biomes[i] as f32;
                let m = (self.moisture[i] as f32) * (1.0 / 255.0);
                let f = self.flow[i];
                bf.push([b, m, sanitize_f32(f[0], 0.0), sanitize_f32(f[1], 0.0)]);
            }
        }
        TerrainFieldSubRect {
            rect: r,
            height_normal_rgba: hn,
            biome_flow_rgba: bf,
        }
    }

    /// Pack full axis-aligned world-space `TerrainFieldPack` for `GpuTerrainField`.
    pub fn build_full_field_pack(
        &self,
        world_origin_offset: Vec3,
        world_scale: Vec3,
    ) -> TerrainFieldPack {
        let sx = if world_scale.x.is_finite() && world_scale.x.abs() > 1e-4 {
            world_scale.x.abs()
        } else {
            1.0
        };
        let sy = if world_scale.y.is_finite() && world_scale.y.abs() > 1e-4 {
            world_scale.y
        } else {
            1.0
        };
        let sz = if world_scale.z.is_finite() && world_scale.z.abs() > 1e-4 {
            world_scale.z.abs()
        } else {
            1.0
        };
        let hn = self.build_height_normal_pixels(world_origin_offset.y, sy);
        let bf = self.build_biome_flow_pixels();
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for px in &hn {
            min_y = min_y.min(px[0]);
            max_y = max_y.max(px[0]);
        }
        if !min_y.is_finite() || !max_y.is_finite() {
            min_y = -1.0;
            max_y = 1.0;
        }
        TerrainFieldPack {
            grid_x: self.grid_x,
            grid_z: self.grid_z,
            world_min_x: self.origin_x() * sx + world_origin_offset.x,
            world_min_z: self.origin_z() * sz + world_origin_offset.z,
            world_size_x: (self.world_size_x() * sx).max(1e-3),
            world_size_z: (self.world_size_z() * sz).max(1e-3),
            min_y,
            max_y,
            water_level: self.water_level.map(|w| w * sy + world_origin_offset.y),
            height_normal_rgba: hn,
            biome_flow_rgba: bf,
        }
    }

    /// Pack normalized grayscale heightmap RGBA8 bytes (`grid_x * grid_z * 4`) for CLI export.
    pub fn export_heightmap_rgba8(&self) -> (u32, u32, Vec<u8>, f32, f32) {
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for &h in &self.heights {
            if h.is_finite() {
                min_h = min_h.min(h);
                max_h = max_h.max(h);
            }
        }
        if !min_h.is_finite() || !max_h.is_finite() {
            min_h = 0.0;
            max_h = 1.0;
        }
        let span = (max_h - min_h).max(1e-4);
        let mut rgba = Vec::with_capacity(self.cell_count() * 4);
        for &h in &self.heights {
            let v = ((sanitize_f32(h, min_h) - min_h) / span).clamp(0.0, 1.0);
            let b = (v * 255.0).round() as u8;
            rgba.extend_from_slice(&[b, b, b, 255]);
        }
        (self.grid_x, self.grid_z, rgba, min_h, max_h)
    }
}

fn intersect_aabb(origin: Vec3, dir: Vec3, bmin: Vec3, bmax: Vec3) -> Option<(f32, f32)> {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let lo = bmin[axis];
        let hi = bmax[axis];
        if d.abs() < 1e-7 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (lo - o) * inv;
            let mut t1 = (hi - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    if tmax < 0.0 {
        None
    } else {
        Some((tmin, tmax))
    }
}
