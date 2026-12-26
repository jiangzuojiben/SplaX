//! InstantGS-inspired `16x8` Closed-Form Scanline Tile-Walk + Log-Bucket Heavy-First
//! Front-to-Back Early-Stop Compute Forward Rasterizer (`<= 8` Storage Buffers, WebGPU Core).

use crate::radix_sort::GpuRadixSorter;
use bytemuck::{Pod, Zeroable};
use engine_splat::types::ProjectedSplat;
use wgpu::util::DeviceExt;

pub const TILE_RASTER_W: u32 = 16;
pub const TILE_RASTER_H: u32 = 8;

const PROJECTED_SPLAT_COMMON_WGSL: &str = include_str!("../shaders/common/projected_splat.wgsl");
const TILE_SPLAT_FORWARD_WGSL: &str = include_str!("../shaders/tile_splat_forward.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TileRasterUniform {
    pub dims: [u32; 4],
    pub counts: [u32; 4],
    pub bg_color_t: [f32; 4],
}

/// CPU mirror of the exact closed-form `16x8` scanline ellipse-tile intersection in `tile_splat_forward.wgsl`
/// (ported from InstantGS `tile_walk.cuh`) for deterministic verification and offline pair-budget sizing.
pub fn count_exact_scanline_tiles_cpu(
    cx: f32,
    cy: f32,
    conic: [f32; 3],
    opacity: f32,
    tiles_x: u32,
    tiles_y: u32,
) -> u32 {
    let (a, b, c) = (conic[0], conic[1], conic[2]);
    let det = a * c - b * b;
    if opacity < (1.0 / 255.0)
        || a <= 1e-8
        || c <= 1e-8
        || det <= 1e-12
        || tiles_x == 0
        || tiles_y == 0
    {
        return 0;
    }
    let two_tau = (2.0 * (opacity * 255.0).max(1.0).ln()).min(18.0);
    if two_tau <= 0.0 {
        return 0;
    }
    let dy_max = (two_tau * a / det).max(0.0).sqrt();
    let y_lo_px = (cy - dy_max - 0.5).ceil();
    let y_hi_px = (cy + dy_max - 0.5).floor();
    let max_py = (tiles_y * TILE_RASTER_H) as f32 - 1.0;
    if y_hi_px < 0.0 || y_lo_px > max_py || y_lo_px > y_hi_px {
        return 0;
    }
    let ty0 = ((y_lo_px.max(0.0) / TILE_RASTER_H as f32).floor() as i32).clamp(0, tiles_y as i32 - 1);
    let ty1 = ((y_hi_px.min(max_py) / TILE_RASTER_H as f32).floor() as i32).clamp(0, tiles_y as i32 - 1);
    if ty0 > ty1 {
        return 0;
    }
    let inv_a = 1.0 / a;
    let dy_star = -b * (two_tau / (c * det).max(1e-12)).max(0.0).sqrt();
    let max_px = (tiles_x * TILE_RASTER_W) as f32 - 1.0;
    let mut total = 0u32;
    for ty in (ty0 as u32)..=(ty1 as u32) {
        let dy_lo = (ty * TILE_RASTER_H) as f32 + 0.5 - cy;
        let dy_hi = (ty * TILE_RASTER_H + TILE_RASTER_H - 1) as f32 + 0.5 - cy;
        let dy_r = dy_star.clamp(dy_lo, dy_hi);
        let disc_r = two_tau * a - det * dy_r * dy_r;
        let dy_l = (-dy_star).clamp(dy_lo, dy_hi);
        let disc_l = two_tau * a - det * dy_l * dy_l;
        if disc_r < 0.0 || disc_l < 0.0 {
            continue;
        }
        let x_max = cx + (-b * dy_r + disc_r.max(0.0).sqrt()) * inv_a;
        let x_min = cx + (-b * dy_l - disc_l.max(0.0).sqrt()) * inv_a;
        let px_lo = (x_min - 0.5).ceil();
        let px_hi = (x_max - 0.5).floor();
        if px_hi < 0.0 || px_lo > max_px || px_lo > px_hi {
            continue;
        }
        let tx0 = ((px_lo.max(0.0) / TILE_RASTER_W as f32).floor() as i32).clamp(0, tiles_x as i32 - 1);
        let tx1 = ((px_hi.min(max_px) / TILE_RASTER_W as f32).floor() as i32).clamp(0, tiles_x as i32 - 1);
        if tx0 <= tx1 {
            total += (tx1 - tx0 + 1) as u32;
        }
    }
    total
}

/// Pure-WGSL `16x8` Tile-Based Front-to-Back Compute Forward Splat Rasterizer.
pub struct GpuTileSplatRasterizer {
    bgl: wgpu::BindGroupLayout,
    count_pipeline: wgpu::ComputePipeline,
    emit_pipeline: wgpu::ComputePipeline,
    ranges_pipeline: wgpu::ComputePipeline,
    schedule_pipeline: wgpu::ComputePipeline,
    forward_pipeline: wgpu::ComputePipeline,
    cfg_buf: wgpu::Buffer,
    pair_sorter: GpuRadixSorter,
}

impl GpuTileSplatRasterizer {
    pub fn new(device: &wgpu::Device) -> Self {
        let src = format!("{PROJECTED_SPLAT_COMMON_WGSL}\n{TILE_SPLAT_FORWARD_WGSL}");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tile_splat_forward_wgsl"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // Exact 8/8 WebGPU Core Storage Buffers (bindings 1..=8) + 1 Uniform Buffer (binding 0)!
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile_splat_forward_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
                storage(7, false),
                storage(8, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tile_splat_forward_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let cfg_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_splat_forward_cfg"),
            size: std::mem::size_of::<TileRasterUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            bgl,
            count_pipeline: make_pipe("cs_count_splat_tiles"),
            emit_pipeline: make_pipe("cs_emit_splat_tiles"),
            ranges_pipeline: make_pipe("cs_build_tile_ranges"),
            schedule_pipeline: make_pipe("cs_schedule_tiles_heavy_first"),
            forward_pipeline: make_pipe("cs_tile_raster_forward"),
            cfg_buf,
            pair_sorter: GpuRadixSorter::new(device),
        }
    }

    /// Rasterize front-to-back ordered `ProjectedSplat` records into linear `vec4<f32>` RGBA (`[rgb, alpha]`).
    pub fn rasterize_projected_to_rgba_f32(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        projected: &[ProjectedSplat],
        front_to_back_slots: &[u32],
        width: u32,
        height: u32,
        bg_rgb: [f32; 3],
    ) -> Vec<[f32; 4]> {
        let width = width.max(1);
        let height = height.max(1);
        let tiles_x = width.div_ceil(TILE_RASTER_W);
        let tiles_y = height.div_ceil(TILE_RASTER_H);
        let num_tiles = tiles_x * tiles_y;
        let splat_count = front_to_back_slots.len() as u32;
        if splat_count == 0 || projected.is_empty() {
            return vec![[bg_rgb[0], bg_rgb[1], bg_rgb[2], 0.0]; (width * height) as usize];
        }

        let proj_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile_proj_buf"),
            contents: bytemuck::cast_slice(projected),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let slots_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile_ftb_slots_buf"),
            contents: bytemuck::cast_slice(front_to_back_slots),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_splat_offsets"),
            size: ((splat_count.max(1) as u64) * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Step 1: Count exact scanline tiles on GPU and compute prefix sum
        let dummy_pair = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_dummy_pair"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ranges_zero = vec![[0u32; 2]; num_tiles as usize];
        let tile_ranges_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile_ranges_buf"),
            contents: bytemuck::cast_slice(&ranges_zero),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let ordered_tiles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_ordered_buf"),
            size: ((num_tiles as u64) * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_bytes = (width as u64) * (height as u64) * 16;
        let out_rgba_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_out_rgba"),
            size: out_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let init_cfg = TileRasterUniform {
            dims: [width, height, tiles_x, tiles_y],
            counts: [splat_count, 0, num_tiles, 0],
            bg_color_t: [bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0 / 255.0],
        };
        queue.write_buffer(&self.cfg_buf, 0, bytemuck::bytes_of(&init_cfg));

        let count_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile_count_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: proj_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: slots_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dummy_pair.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: dummy_pair.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: tile_ranges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ordered_tiles_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: out_rgba_buf.as_entire_binding() },
            ],
        });

        let counts_rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_counts_rb"),
            size: (splat_count as u64) * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut cpass = enc.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.count_pipeline);
            cpass.set_bind_group(0, &count_bg, &[]);
            cpass.dispatch_workgroups(splat_count.div_ceil(256), 1, 1);
        }
        enc.copy_buffer_to_buffer(&offsets_buf, 0, &counts_rb, 0, (splat_count as u64) * 4);
        queue.submit(Some(enc.finish()));

        let c_slice = counts_rb.slice(..);
        c_slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let counts_vec: Vec<u32> = bytemuck::cast_slice(&c_slice.get_mapped_range()).to_vec();
        counts_rb.unmap();

        let mut offsets = Vec::with_capacity(counts_vec.len());
        let mut total_pairs = 0u32;
        for c in counts_vec {
            offsets.push(total_pairs);
            total_pairs = total_pairs.saturating_add(c);
        }
        if total_pairs == 0 {
            return vec![[bg_rgb[0], bg_rgb[1], bg_rgb[2], 0.0]; (width * height) as usize];
        }

        queue.write_buffer(&offsets_buf, 0, bytemuck::cast_slice(&offsets));
        let padded_pairs = GpuRadixSorter::padded_count(total_pairs as usize);
        let pair_init = vec![0xFFFF_FFFFu32; padded_pairs as usize];
        let pair_tiles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile_pair_tiles_buf"),
            contents: bytemuck::cast_slice(&pair_init),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let pair_splats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_pair_splats_buf"),
            size: (padded_pairs as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let full_cfg = TileRasterUniform {
            dims: [width, height, tiles_x, tiles_y],
            counts: [splat_count, total_pairs, num_tiles, 0],
            bg_color_t: [bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0 / 255.0],
        };
        queue.write_buffer(&self.cfg_buf, 0, bytemuck::bytes_of(&full_cfg));

        self.pair_sorter.prepare(
            device,
            queue,
            &pair_tiles_buf,
            &pair_splats_buf,
            padded_pairs,
            None,
        );

        let full_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile_full_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: proj_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: slots_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: offsets_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pair_tiles_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: pair_splats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: tile_ranges_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: ordered_tiles_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: out_rgba_buf.as_entire_binding() },
            ],
        });

        let out_rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_out_rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc2 = device.create_command_encoder(&Default::default());
        {
            let mut cpass = enc2.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.emit_pipeline);
            cpass.set_bind_group(0, &full_bg, &[]);
            cpass.dispatch_workgroups(splat_count.div_ceil(256), 1, 1);
        }
        // Stable LSD radix sort on `tile_id` preserves exact front-to-back splat order within every tile!
        self.pair_sorter
            .encode_sort(&mut enc2, padded_pairs, false, false, None);
        {
            let mut cpass = enc2.begin_compute_pass(&Default::default());
            cpass.set_bind_group(0, &full_bg, &[]);
            cpass.set_pipeline(&self.ranges_pipeline);
            cpass.dispatch_workgroups(total_pairs.div_ceil(256), 1, 1);
            cpass.set_pipeline(&self.schedule_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);
            cpass.set_pipeline(&self.forward_pipeline);
            cpass.dispatch_workgroups(num_tiles, 1, 1);
        }
        enc2.copy_buffer_to_buffer(&out_rgba_buf, 0, &out_rb, 0, out_bytes);
        queue.submit(Some(enc2.finish()));

        let o_slice = out_rb.slice(..);
        o_slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::Maintain::Wait);
        let out_px: Vec<[f32; 4]> = bytemuck::cast_slice(&o_slice.get_mapped_range()).to_vec();
        out_rb.unmap();
        out_px
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_f16(v: f32) -> u16 {
        engine_gpu::splat_pool::f32_to_f16_nonneg(v.abs())
            | if v.is_sign_negative() && v != 0.0 {
                0x8000
            } else {
                0
            }
    }

    fn unpack_f16(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let mant = (bits & 0x03FF) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            return f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
        }
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (mant << 13))
    }

    fn pack_f16x2(x: f32, y: f32) -> u32 {
        (pack_f16(x) as u32) | ((pack_f16(y) as u32) << 16)
    }

    fn make_test_surface_projected(
        cx: f32,
        cy: f32,
        depth: f32,
        conic: [f32; 3],
        opacity: f32,
        rgb: [f32; 3],
    ) -> ProjectedSplat {
        ProjectedSplat {
            center_depth_radius: [cx, cy, depth, 64.0],
            shape_packed: [
                pack_f16x2(conic[0], conic[1]),
                pack_f16x2(conic[2], opacity),
                pack_f16x2(1.0, 0.0),
                pack_f16x2(0.0, 1.0),
            ],
            shading_packed: [
                pack_f16x2(rgb[0], rgb[1]),
                pack_f16(rgb[2]) as u32,
                0,
                0,
            ],
            entity_meta: [1, 0, 0, 0],
        }
    }

    #[test]
    fn closed_form_scanline_tile_walk_eliminates_false_aabb_tiles_on_diagonal_needle() {
        // 45-degree rotated anisotropic needle splat (`sigma_major = 28 px`, `sigma_minor = 1.5 px`)
        let s_maj2 = 28.0f32 * 28.0;
        let s_min2 = 1.5f32 * 1.5;
        // R(45 deg) * diag(s_maj2, s_min2) * R(45 deg)^T:
        let cov_xx = 0.5 * (s_maj2 + s_min2);
        let cov_xy = 0.5 * (s_maj2 - s_min2);
        let cov_yy = cov_xx;
        let det = cov_xx * cov_yy - cov_xy * cov_xy;
        let conic = [cov_yy / det, -cov_xy / det, cov_xx / det];

        let tiles_x = 12u32; // 192 px
        let tiles_y = 16u32; // 128 px
        let cx = 96.0f32;
        let cy = 64.0f32;
        let opacity = 0.95f32;

        let exact_tiles = count_exact_scanline_tiles_cpu(cx, cy, conic, opacity, tiles_x, tiles_y);
        // Conservative AABB around 3*28 = 84 px radius spans [12..180] x [-20..148] -> 12 * 16 = 192 tiles (or 3*sigma_xy ~ 60px -> ~9*16 = 144 tiles)!
        let two_tau = (2.0 * (opacity * 255.0).ln()).min(18.0);
        let dx_aabb = (two_tau * cov_xx).sqrt();
        let dy_aabb = (two_tau * cov_yy).sqrt();
        let aabb_tx0 = (((cx - dx_aabb).max(0.0)) as u32) / TILE_RASTER_W;
        let aabb_tx1 = (((cx + dx_aabb).min(191.0)) as u32) / TILE_RASTER_W;
        let aabb_ty0 = (((cy - dy_aabb).max(0.0)) as u32) / TILE_RASTER_H;
        let aabb_ty1 = (((cy + dy_aabb).min(127.0)) as u32) / TILE_RASTER_H;
        let aabb_tiles = (aabb_tx1 - aabb_tx0 + 1) * (aabb_ty1 - aabb_ty0 + 1);

        assert!(
            exact_tiles > 0 && exact_tiles * 2 < aabb_tiles,
            "expected scanline tile walk ({exact_tiles}) to cut diagonal needle tiles by >50% vs tight ellipse AABB ({aabb_tiles})"
        );
    }

    #[test]
    fn gpu_tile_splat_rasterizer_matches_analytic_front_to_back_blending() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let w = 48u32;
        let h = 32u32;
        // Front red splat overlapping back blue splat + tilted green needle splat
        let splats = vec![
            make_test_surface_projected(20.5, 16.5, 2.0, [0.06, 0.0, 0.06], 0.75, [0.9, 0.1, 0.1]),
            make_test_surface_projected(24.5, 16.5, 4.0, [0.04, 0.02, 0.05], 0.85, [0.1, 0.2, 0.95]),
            make_test_surface_projected(30.0, 12.0, 6.0, [0.12, -0.09, 0.10], 0.90, [0.1, 0.85, 0.2]),
        ];
        let ftb_slots = vec![0u32, 1u32, 2u32];
        let bg = [0.05f32, 0.06, 0.08];

        let mut rast = GpuTileSplatRasterizer::new(&gpu.device);
        let gpu_px = rast.rasterize_projected_to_rgba_f32(
            &gpu.device,
            &gpu.queue,
            &splats,
            &ftb_slots,
            w,
            h,
            bg,
        );
        assert_eq!(gpu_px.len(), (w * h) as usize);

        // Compare against exact CPU front-to-back reference across all 48x32 pixels!
        let mut max_err = 0.0f32;
        for py in 0..h {
            for px in 0..w {
                let x = px as f32 + 0.5;
                let y = py as f32 + 0.5;
                let mut t = 1.0f32;
                let mut rgb = [0.0f32; 3];
                for &slot in &ftb_slots {
                    let ps = &splats[slot as usize];
                    let c0 = unpack_f16(ps.shape_packed[0] as u16);
                    let c1 = unpack_f16((ps.shape_packed[0] >> 16) as u16);
                    let c2 = unpack_f16(ps.shape_packed[1] as u16);
                    let op = unpack_f16((ps.shape_packed[1] >> 16) as u16);
                    let sr = unpack_f16(ps.shading_packed[0] as u16);
                    let sg = unpack_f16((ps.shading_packed[0] >> 16) as u16);
                    let sb = unpack_f16(ps.shading_packed[1] as u16);
                    let dx = x - ps.center_depth_radius[0];
                    let dy = y - ps.center_depth_radius[1];
                    let power = -0.5 * (c0 * dx * dx + 2.0 * c1 * dx * dy + c2 * dy * dy);
                    if power <= 0.0 && power > -9.0 {
                        let alpha = (op * power.exp()).min(0.99);
                        if alpha >= 1.0 / 255.0 {
                            rgb[0] += t * alpha * sr;
                            rgb[1] += t * alpha * sg;
                            rgb[2] += t * alpha * sb;
                            t *= 1.0 - alpha;
                            if t < 1.0 / 255.0 {
                                break;
                            }
                        }
                    }
                }
                let ref_px = [
                    rgb[0] + t * bg[0],
                    rgb[1] + t * bg[1],
                    rgb[2] + t * bg[2],
                    1.0 - t,
                ];
                let got = gpu_px[(py * w + px) as usize];
                for ch in 0..4 {
                    max_err = max_err.max((got[ch] - ref_px[ch]).abs());
                }
            }
        }
        assert!(
            max_err < 1e-3,
            "GPU 16x8 scanline tile forward rasterizer must match analytic front-to-back reference (max_err={max_err})"
        );
    }
}
