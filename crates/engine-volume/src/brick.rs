//! Sparse Brick Compiler: Dense 3D Grid -> Smolder `.cvol` `5x5x5` 4-Bit Compressed Bricks,
//! `4x4x2` Occupancy Bitmask Grid, `8x8x8` GI Occlusion Grid, Half-Res Mip 1, and CPU Reference Sampler.

use crate::format::{
    BITMASK_GROUP_X, BITMASK_GROUP_Y, BITMASK_GROUP_Z, BRICK_DATA_U32S_4BIT, BRICK_LOGICAL_DIM,
    BRICK_PADDED_DIM, BRICK_VOXELS_PADDED, BrickMetaGpu, EMPTY_BRICK_INDEX, GI_OCC_BRICKS_PER_CELL,
};
pub use crate::format::SparseVolumeFrame;
use glam::Vec3;

/// Dense 3D float volume grid (density in `[0, 1]`, optional normalized temperature in `[0, 1]`).
#[derive(Clone, Debug)]
pub struct DenseVolumeGrid {
    pub dims: [u32; 3],
    pub density: Vec<f32>,
    pub temperature: Option<Vec<f32>>,
}

impl DenseVolumeGrid {
    pub fn new(dims: [u32; 3], with_temperature: bool) -> Self {
        let len = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
        Self {
            dims,
            density: vec![0.0; len],
            temperature: if with_temperature {
                Some(vec![0.0; len])
            } else {
                None
            },
        }
    }

    #[inline]
    pub fn idx(&self, x: u32, y: u32, z: u32) -> usize {
        let cx = x.min(self.dims[0].saturating_sub(1));
        let cy = y.min(self.dims[1].saturating_sub(1));
        let cz = z.min(self.dims[2].saturating_sub(1));
        ((cz * self.dims[1] + cy) * self.dims[0] + cx) as usize
    }

    #[inline]
    pub fn get_density(&self, x: u32, y: u32, z: u32) -> f32 {
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return 0.0;
        }
        self.density[((z * self.dims[1] + y) * self.dims[0] + x) as usize]
    }

    #[inline]
    pub fn get_temp(&self, x: u32, y: u32, z: u32) -> f32 {
        let Some(ref temp) = self.temperature else {
            return 0.0;
        };
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return 0.0;
        }
        temp[((z * self.dims[1] + y) * self.dims[0] + x) as usize]
    }

    /// Downsample by 2x along each axis (Smolder Slide 95-96 Mip 1 generation, ~80-85% VRAM reduction).
    pub fn downsample_half(&self) -> Self {
        let nx = self.dims[0].div_ceil(2).max(4);
        let ny = self.dims[1].div_ceil(2).max(4);
        let nz = self.dims[2].div_ceil(2).max(4);
        let mut out = Self::new([nx, ny, nz], self.temperature.is_some());
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let mut d_sum = 0.0f32;
                    let mut t_sum = 0.0f32;
                    let mut count = 0.0f32;
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let sx = x * 2 + dx;
                                let sy = y * 2 + dy;
                                let sz = z * 2 + dz;
                                if sx < self.dims[0] && sy < self.dims[1] && sz < self.dims[2] {
                                    d_sum += self.get_density(sx, sy, sz);
                                    t_sum += self.get_temp(sx, sy, sz);
                                    count += 1.0;
                                }
                            }
                        }
                    }
                    let inv = if count > 0.0 { 1.0 / count } else { 0.0 };
                    let i = out.idx(x, y, z);
                    out.density[i] = d_sum * inv;
                    if let Some(ref mut t_out) = out.temperature {
                        t_out[i] = t_sum * inv;
                    }
                }
            }
        }
        out
    }

    /// Trilinear reference lookup in normalized `[0, 1]^3` UVW space.
    pub fn sample_trilinear(&self, uvw: Vec3) -> (f32, f32) {
        if uvw.x < 0.0 || uvw.y < 0.0 || uvw.z < 0.0 || uvw.x > 1.0 || uvw.y > 1.0 || uvw.z > 1.0 {
            return (0.0, 0.0);
        }
        let fx = (uvw.x * (self.dims[0] as f32) - 0.5).clamp(0.0, (self.dims[0] - 1) as f32);
        let fy = (uvw.y * (self.dims[1] as f32) - 0.5).clamp(0.0, (self.dims[1] - 1) as f32);
        let fz = (uvw.z * (self.dims[2] as f32) - 0.5).clamp(0.0, (self.dims[2] - 1) as f32);
        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let z0 = fz.floor() as u32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let mut d = 0.0f32;
        let mut t = 0.0f32;
        for dz in 0..2u32 {
            let wz = if dz == 0 { 1.0 - tz } else { tz };
            for dy in 0..2u32 {
                let wy = if dy == 0 { 1.0 - ty } else { ty };
                for dx in 0..2u32 {
                    let wx = if dx == 0 { 1.0 - tx } else { tx };
                    let w = wx * wy * wz;
                    d += self.get_density(x0 + dx, y0 + dy, z0 + dz) * w;
                    t += self.get_temp(x0 + dx, y0 + dy, z0 + dz) * w;
                }
            }
        }
        (d, t)
    }
}

/// Compile a `DenseVolumeGrid` into a Smolder-style sparse `SparseVolumeFrame`.
pub fn compile_dense_to_sparse_frame(
    grid: &DenseVolumeGrid,
    empty_threshold: f32,
) -> SparseVolumeFrame {
    let [vx, vy, vz] = grid.dims;
    let bx = vx.div_ceil(BRICK_LOGICAL_DIM).max(1);
    let by = vy.div_ceil(BRICK_LOGICAL_DIM).max(1);
    let bz = vz.div_ceil(BRICK_LOGICAL_DIM).max(1);

    let bmx = bx.div_ceil(BITMASK_GROUP_X).max(1);
    let bmy = by.div_ceil(BITMASK_GROUP_Y).max(1);
    let bmz = bz.div_ceil(BITMASK_GROUP_Z).max(1);

    let gx = bx.div_ceil(GI_OCC_BRICKS_PER_CELL).max(1);
    let gy = by.div_ceil(GI_OCC_BRICKS_PER_CELL).max(1);
    let gz = bz.div_ceil(GI_OCC_BRICKS_PER_CELL).max(1);

    let mut bitmask_grid = vec![0u32; (bmx * bmy * bmz) as usize];
    let mut indirection_grid = vec![EMPTY_BRICK_INDEX; (bx * by * bz) as usize];
    let mut brick_meta = Vec::new();
    let mut density_bricks: Vec<[u32; BRICK_DATA_U32S_4BIT]> = Vec::new();
    let mut temp_bricks: Vec<[u32; BRICK_DATA_U32S_4BIT]> = Vec::new();
    let has_temp = grid.temperature.is_some();

    let mut active_min = [u32::MAX; 3];
    let mut active_max = [0u32; 3];

    let mut d_vals = [0.0f32; BRICK_VOXELS_PADDED];
    let mut t_vals = [0.0f32; BRICK_VOXELS_PADDED];

    for bkz in 0..bz {
        for bky in 0..by {
            for bkx in 0..bx {
                let mut d_min = f32::MAX;
                let mut d_max = 0.0f32;
                let mut t_min = f32::MAX;
                let mut t_max = 0.0f32;

                // Gather 5x5x5 padded brick (+1 positive border halo for in-brick trilinear filtering!)
                for lz in 0..BRICK_PADDED_DIM {
                    let sz = bkz * BRICK_LOGICAL_DIM + lz;
                    for ly in 0..BRICK_PADDED_DIM {
                        let sy = bky * BRICK_LOGICAL_DIM + ly;
                        for lx in 0..BRICK_PADDED_DIM {
                            let sx = bkx * BRICK_LOGICAL_DIM + lx;
                            let li = ((lz * BRICK_PADDED_DIM + ly) * BRICK_PADDED_DIM + lx) as usize;
                            let d = grid.get_density(sx, sy, sz).clamp(0.0, 1.0);
                            let t = grid.get_temp(sx, sy, sz).clamp(0.0, 1.0);
                            d_vals[li] = d;
                            t_vals[li] = t;
                            d_min = d_min.min(d);
                            d_max = d_max.max(d);
                            t_min = t_min.min(t);
                            t_max = t_max.max(t);
                        }
                    }
                }

                if d_max <= empty_threshold && (!has_temp || t_max <= empty_threshold) {
                    continue;
                }

                let brick_idx = brick_meta.len() as u32;
                let ind_i = ((bkz * by + bky) * bx + bkx) as usize;
                indirection_grid[ind_i] = brick_idx;

                // Set bit in 4x4x2 Occupancy Bitmask Grid
                let mgx = bkx / BITMASK_GROUP_X;
                let mgy = bky / BITMASK_GROUP_Y;
                let mgz = bkz / BITMASK_GROUP_Z;
                let lbx = bkx % BITMASK_GROUP_X;
                let lby = bky % BITMASK_GROUP_Y;
                let lbz = bkz % BITMASK_GROUP_Z;
                let bit = lbz * (BITMASK_GROUP_X * BITMASK_GROUP_Y) + lby * BITMASK_GROUP_X + lbx;
                let bm_i = ((mgz * bmy + mgy) * bmx + mgx) as usize;
                bitmask_grid[bm_i] |= 1u32 << bit;

                active_min[0] = active_min[0].min(bkx * BRICK_LOGICAL_DIM);
                active_min[1] = active_min[1].min(bky * BRICK_LOGICAL_DIM);
                active_min[2] = active_min[2].min(bkz * BRICK_LOGICAL_DIM);
                active_max[0] = active_max[0].max(((bkx + 1) * BRICK_LOGICAL_DIM).min(vx));
                active_max[1] = active_max[1].max(((bky + 1) * BRICK_LOGICAL_DIM).min(vy));
                active_max[2] = active_max[2].max(((bkz + 1) * BRICK_LOGICAL_DIM).min(vz));

                brick_meta.push(BrickMetaGpu {
                    density_min_max: BrickMetaGpu::pack_unorm16_pair(d_min, d_max),
                    temp_min_max: if has_temp && t_max > empty_threshold {
                        BrickMetaGpu::pack_unorm16_pair(t_min, t_max)
                    } else {
                        0
                    },
                });
                density_bricks.push(pack_brick_4bit(&d_vals, d_min, d_max));
                if has_temp {
                    temp_bricks.push(pack_brick_4bit(&t_vals, t_min, t_max));
                }
            }
        }
    }

    let brick_count = brick_meta.len() as u32;
    let mut brick_data = Vec::with_capacity(
        (brick_count as usize) * BRICK_DATA_U32S_4BIT * if has_temp { 2 } else { 1 },
    );
    for b in &density_bricks {
        brick_data.extend_from_slice(b);
    }
    if has_temp {
        for b in &temp_bricks {
            brick_data.extend_from_slice(b);
        }
    }

    // Tight active bounds in local [-0.5, 0.5]^3 volume space
    let (bounds_min, bounds_max) = if brick_count == 0 {
        ([0.0; 3], [0.0; 3])
    } else {
        (
            [
                active_min[0] as f32 / vx as f32 - 0.5,
                active_min[1] as f32 / vy as f32 - 0.5,
                active_min[2] as f32 / vz as f32 - 0.5,
            ],
            [
                active_max[0] as f32 / vx as f32 - 0.5,
                active_max[1] as f32 / vy as f32 - 0.5,
                active_max[2] as f32 / vz as f32 - 0.5,
            ],
        )
    };

    // Offline GI Occlusion Grid (Smolder Slide 58-59: 1 byte per 8x8x8 bricks via Fibonacci sphere rays)
    let gi_occlusion_grid = bake_gi_occlusion_grid(grid, [gx, gy, gz]);

    SparseVolumeFrame {
        bounds_min,
        bounds_max,
        voxel_dims: [vx, vy, vz],
        brick_dims: [bx, by, bz],
        bitmask_dims: [bmx, bmy, bmz],
        gi_occ_dims: [gx, gy, gz],
        brick_count,
        has_temperature: has_temp,
        bitmask_grid,
        indirection_grid,
        gi_occlusion_grid,
        brick_meta,
        brick_data,
    }
}

fn pack_brick_4bit(vals: &[f32; BRICK_VOXELS_PADDED], v_min: f32, v_max: f32) -> [u32; BRICK_DATA_U32S_4BIT] {
    let mut words = [0u32; BRICK_DATA_U32S_4BIT];
    let inv_span = if v_max - v_min > 1e-6 {
        15.0 / (v_max - v_min)
    } else {
        0.0
    };
    for (i, &v) in vals.iter().enumerate() {
        let q = ((v - v_min) * inv_span).round().clamp(0.0, 15.0) as u32;
        let word_idx = i >> 3; // 8 nibbles per u32
        let shift = (i & 7) * 4;
        words[word_idx] |= q << shift;
    }
    words
}

#[inline]
fn unpack_nibble(brick_words: &[u32], li: usize) -> f32 {
    let w = brick_words[li >> 3];
    ((w >> ((li & 7) * 4)) & 0xF) as f32 / 15.0
}

/// Bake 1-byte per `8x8x8`-brick GI Occlusion Grid using 16 uniform Fibonacci sphere directions
/// (matching Smolder Slide 58-59: darkens interior of thick smoke/clouds under ambient GI).
fn bake_gi_occlusion_grid(grid: &DenseVolumeGrid, gi_dims: [u32; 3]) -> Vec<u8> {
    let [gx, gy, gz] = gi_dims;
    let mut occ = vec![255u8; (gx * gy * gz) as usize];
    const DIRS: usize = 16;
    const STEPS: usize = 6;
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());

    let mut ray_dirs = [Vec3::ZERO; DIRS];
    for i in 0..DIRS {
        let y = 1.0 - (i as f32 + 0.5) * (2.0 / DIRS as f32);
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * i as f32;
        ray_dirs[i] = Vec3::new(theta.cos() * r, y, theta.sin() * r);
    }

    for z in 0..gz {
        for y in 0..gy {
            for x in 0..gx {
                let uvw = Vec3::new(
                    (x as f32 + 0.5) / gx as f32,
                    (y as f32 + 0.5) / gy as f32,
                    (z as f32 + 0.5) / gz as f32,
                );
                let mut vis_sum = 0.0f32;
                for &dir in &ray_dirs {
                    let mut tau = 0.0f32;
                    for s in 1..=STEPS {
                        let p = uvw + dir * (s as f32 * 0.085);
                        if p.x < 0.0 || p.y < 0.0 || p.z < 0.0 || p.x > 1.0 || p.y > 1.0 || p.z > 1.0
                        {
                            break;
                        }
                        let (d, _) = grid.sample_trilinear(p);
                        tau += d * 0.65;
                    }
                    vis_sum += (-tau).exp();
                }
                let visibility = (vis_sum / DIRS as f32).clamp(0.08, 1.0);
                let idx = ((z * gy + y) * gx + x) as usize;
                occ[idx] = (visibility * 255.0).round() as u8;
            }
        }
    }
    occ
}

impl SparseVolumeFrame {
    /// Check if brick `(bkx, bky, bkz)` is occupied using the `4x4x2` Occupancy Bitmask Grid.
    #[inline]
    pub fn is_brick_occupied(&self, bkx: u32, bky: u32, bkz: u32) -> bool {
        if bkx >= self.brick_dims[0] || bky >= self.brick_dims[1] || bkz >= self.brick_dims[2] {
            return false;
        }
        let mgx = bkx / BITMASK_GROUP_X;
        let mgy = bky / BITMASK_GROUP_Y;
        let mgz = bkz / BITMASK_GROUP_Z;
        let lbx = bkx % BITMASK_GROUP_X;
        let lby = bky % BITMASK_GROUP_Y;
        let lbz = bkz % BITMASK_GROUP_Z;
        let bit = lbz * (BITMASK_GROUP_X * BITMASK_GROUP_Y) + lby * BITMASK_GROUP_X + lbx;
        let bm_i = ((mgz * self.bitmask_dims[1] + mgy) * self.bitmask_dims[0] + mgx) as usize;
        (self.bitmask_grid[bm_i] & (1u32 << bit)) != 0
    }

    /// Exact CPU replica of GPU in-brick `5x5x5` trilinear sampling (`uvw` in `[0, 1]^3`).
    /// Returns `(density, temperature)`.
    pub fn sample_trilinear(&self, uvw: Vec3) -> (f32, f32) {
        if self.brick_count == 0
            || uvw.x < 0.0
            || uvw.y < 0.0
            || uvw.z < 0.0
            || uvw.x > 1.0
            || uvw.y > 1.0
            || uvw.z > 1.0
        {
            return (0.0, 0.0);
        }
        let vx = self.voxel_dims[0] as f32;
        let vy = self.voxel_dims[1] as f32;
        let vz = self.voxel_dims[2] as f32;
        let fx = (uvw.x * vx - 0.5).clamp(0.0, (self.voxel_dims[0] - 1) as f32);
        let fy = (uvw.y * vy - 0.5).clamp(0.0, (self.voxel_dims[1] - 1) as f32);
        let fz = (uvw.z * vz - 0.5).clamp(0.0, (self.voxel_dims[2] - 1) as f32);

        let ix = fx.floor() as u32;
        let iy = fy.floor() as u32;
        let iz = fz.floor() as u32;
        let tx = fx - ix as f32;
        let ty = fy - iy as f32;
        let tz = fz - iz as f32;

        let bkx = (ix / BRICK_LOGICAL_DIM).min(self.brick_dims[0] - 1);
        let bky = (iy / BRICK_LOGICAL_DIM).min(self.brick_dims[1] - 1);
        let bkz = (iz / BRICK_LOGICAL_DIM).min(self.brick_dims[2] - 1);
        let ind_i = ((bkz * self.brick_dims[1] + bky) * self.brick_dims[0] + bkx) as usize;
        let brick_idx = self.indirection_grid[ind_i];
        if brick_idx == EMPTY_BRICK_INDEX {
            return (0.0, 0.0);
        }

        let lx = ix % BRICK_LOGICAL_DIM;
        let ly = iy % BRICK_LOGICAL_DIM;
        let lz = iz % BRICK_LOGICAL_DIM;

        let meta = self.brick_meta[brick_idx as usize];
        let (d_min, d_max) = meta.density_range();
        let d_base = (brick_idx as usize) * BRICK_DATA_U32S_4BIT;
        let d_words = &self.brick_data[d_base..d_base + BRICK_DATA_U32S_4BIT];

        let mut d_q = 0.0f32;
        for dz in 0..2u32 {
            let wz = if dz == 0 { 1.0 - tz } else { tz };
            for dy in 0..2u32 {
                let wy = if dy == 0 { 1.0 - ty } else { ty };
                for dx in 0..2u32 {
                    let wx = if dx == 0 { 1.0 - tx } else { tx };
                    let li = (((lz + dz) * BRICK_PADDED_DIM + (ly + dy)) * BRICK_PADDED_DIM
                        + (lx + dx)) as usize;
                    d_q += unpack_nibble(d_words, li) * (wx * wy * wz);
                }
            }
        }
        let density = d_min + d_q * (d_max - d_min);

        let temp = if self.has_temperature && meta.temp_min_max != 0 {
            let (t_min, t_max) = meta.temp_range();
            let t_base = ((self.brick_count + brick_idx) as usize) * BRICK_DATA_U32S_4BIT;
            let t_words = &self.brick_data[t_base..t_base + BRICK_DATA_U32S_4BIT];
            let mut t_q = 0.0f32;
            for dz in 0..2u32 {
                let wz = if dz == 0 { 1.0 - tz } else { tz };
                for dy in 0..2u32 {
                    let wy = if dy == 0 { 1.0 - ty } else { ty };
                    for dx in 0..2u32 {
                        let wx = if dx == 0 { 1.0 - tx } else { tx };
                        let li = (((lz + dz) * BRICK_PADDED_DIM + (ly + dy)) * BRICK_PADDED_DIM
                            + (lx + dx)) as usize;
                        t_q += unpack_nibble(t_words, li) * (wx * wy * wz);
                    }
                }
            }
            t_min + t_q * (t_max - t_min)
        } else {
            0.0
        };

        (density, temp)
    }

    /// Amanatides-Woo 3D DDA traversal over the `4x4x2` Occupancy Bitmask Grid in local `[-0.5, 0.5]^3` space.
    /// Returns tightened `(t_enter, t_exit)` hitting the first and last non-empty bitmask cells, or `None` if ray misses all occupied bricks.
    pub fn dda_tighten_ray(&self, ro: Vec3, rd: Vec3, t_min: f32, t_max: f32) -> Option<(f32, f32)> {
        if self.brick_count == 0 || t_max <= t_min {
            return None;
        }
        let [gx, gy, gz] = self.bitmask_dims;
        let gdims = Vec3::new(gx as f32, gy as f32, gz as f32);
        let p_start = (ro + rd * (t_min + 1e-4) + Vec3::splat(0.5)) * gdims;

        let mut cell = [
            (p_start.x.floor() as i32).clamp(0, gx as i32 - 1),
            (p_start.y.floor() as i32).clamp(0, gy as i32 - 1),
            (p_start.z.floor() as i32).clamp(0, gz as i32 - 1),
        ];
        let step = [
            if rd.x >= 0.0 { 1 } else { -1 },
            if rd.y >= 0.0 { 1 } else { -1 },
            if rd.z >= 0.0 { 1 } else { -1 },
        ];
        let rd_arr = [rd.x, rd.y, rd.z];
        let ro_arr = [ro.x + 0.5, ro.y + 0.5, ro.z + 0.5];
        let gd_arr = [gx as f32, gy as f32, gz as f32];

        let mut t_next = [f32::INFINITY; 3];
        let mut t_delta = [f32::INFINITY; 3];
        for axis in 0..3 {
            if rd_arr[axis].abs() > 1e-6 {
                let next_boundary =
                    (cell[axis] + if step[axis] > 0 { 1 } else { 0 }) as f32 / gd_arr[axis];
                t_next[axis] = (next_boundary - ro_arr[axis]) / rd_arr[axis];
                t_delta[axis] = (1.0 / gd_arr[axis]) / rd_arr[axis].abs();
            }
        }

        let mut cur_t = t_min;
        let mut hit_enter: Option<f32> = None;
        let mut hit_exit = t_min;
        let max_steps = (gx + gy + gz + 4) as usize;

        for _ in 0..max_steps {
            let next_t = t_next[0].min(t_next[1]).min(t_next[2]).min(t_max);
            let bm_i = ((cell[2] as u32 * gy + cell[1] as u32) * gx + cell[0] as u32) as usize;
            if self.bitmask_grid[bm_i] != 0 {
                if hit_enter.is_none() {
                    hit_enter = Some(cur_t.max(t_min));
                }
                hit_exit = next_t.max(hit_exit);
            }
            if next_t >= t_max {
                break;
            }
            cur_t = next_t;
            if t_next[0] <= t_next[1] && t_next[0] <= t_next[2] {
                cell[0] += step[0];
                t_next[0] += t_delta[0];
                if cell[0] < 0 || cell[0] >= gx as i32 {
                    break;
                }
            } else if t_next[1] <= t_next[2] {
                cell[1] += step[1];
                t_next[1] += t_delta[1];
                if cell[1] < 0 || cell[1] >= gy as i32 {
                    break;
                }
            } else {
                cell[2] += step[2];
                t_next[2] += t_delta[2];
                if cell[2] < 0 || cell[2] >= gz as i32 {
                    break;
                }
            }
        }

        hit_enter.map(|e| (e, hit_exit.min(t_max)))
    }
}
