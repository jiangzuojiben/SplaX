use bytemuck::{Pod, Zeroable};
use engine_splat::types::{ProjectedSplat, SplatGpu, SplatSliceHandle};
use std::sync::atomic::{AtomicU64, Ordering};

pub const POOL_BLOCK_ALIGN: u32 = 256;

static NEXT_POOL_GEN: AtomicU64 = AtomicU64::new(1);

fn next_generation() -> u64 {
    NEXT_POOL_GEN.fetch_add(1, Ordering::Relaxed)
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct DrawIndirectArgs {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// Centralized GPU storage pool shared zero-copy between `engine-physics-mpm` and `engine-render`.
///
/// Maintains a Two-Tier Rest/Live snapshot architecture:
/// - `rest_splats_buf`: Authoritative Edit-mode splat buffer (untouched during Play mode).
/// - `live_splats_buf`: Play-mode working buffer mutated in-place by MPM compute shaders.
///
/// Entering Play mode copies `rest -> live` entirely on the GPU (<0.5 ms); stopping Play
/// switches `use_live = false` for O(1) instant lossless rollback.
pub struct GpuSplatPool {
    pub rest_splats_buf: wgpu::Buffer,
    pub live_splats_buf: wgpu::Buffer,
    pub projected_buf: wgpu::Buffer,
    pub sort_keys_buf: wgpu::Buffer,
    pub sort_vals_buf: wgpu::Buffer,
    pub draw_indirect_buf: wgpu::Buffer,

    pub splat_count: u32,
    pub padded_count: u32,
    pub capacity_padded: u32,
    pub use_live: bool,
    /// Incremented whenever buffers reallocate OR active buffer toggles (`rest` <-> `live`),
    /// signaling downstream passes to refresh their cached BindGroups.
    pub generation: u64,
}

impl GpuSplatPool {
    pub fn padded_for(n: usize) -> u32 {
        let n = n.max(1) as u32;
        n.div_ceil(POOL_BLOCK_ALIGN) * POOL_BLOCK_ALIGN
    }

    pub fn new(device: &wgpu::Device, initial_count: usize) -> Self {
        let padded = Self::padded_for(initial_count);
        let (rest, live, proj, keys, vals) = allocate_buffers(device, padded);
        let draw_indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool_draw_indirect"),
            size: std::mem::size_of::<DrawIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            rest_splats_buf: rest,
            live_splats_buf: live,
            projected_buf: proj,
            sort_keys_buf: keys,
            sort_vals_buf: vals,
            draw_indirect_buf,
            splat_count: initial_count as u32,
            padded_count: padded,
            capacity_padded: padded,
            use_live: false,
            generation: next_generation(),
        }
    }

    /// Active splat buffer read by `engine-render::project_splats`.
    pub fn active_splats_buf(&self) -> &wgpu::Buffer {
        if self.use_live {
            &self.live_splats_buf
        } else {
            &self.rest_splats_buf
        }
    }

    /// Switch whether the renderer reads `live_splats_buf` (Play mode) or `rest_splats_buf` (Edit mode).
    pub fn set_use_live(&mut self, use_live: bool) {
        if self.use_live != use_live {
            self.use_live = use_live;
            self.generation = next_generation();
        }
    }

    /// Upload full rest-state splat slice (reallocating GPU buffers if capacity grows) and return its handle.
    pub fn upload_rest(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[SplatGpu],
    ) -> SplatSliceHandle {
        let padded = Self::padded_for(splats.len());
        self.splat_count = splats.len() as u32;
        self.padded_count = padded;

        let reallocated = padded > self.capacity_padded;
        if reallocated {
            let (rest, live, proj, keys, vals) = allocate_buffers(device, padded);
            self.rest_splats_buf = rest;
            self.live_splats_buf = live;
            self.projected_buf = proj;
            self.sort_keys_buf = keys;
            self.sort_vals_buf = vals;
            self.capacity_padded = padded;
            self.generation = next_generation();
        }

        if !splats.is_empty() {
            let bytes = bytemuck::cast_slice(splats);
            queue.write_buffer(&self.rest_splats_buf, 0, bytes);
            if !self.use_live || reallocated {
                queue.write_buffer(&self.live_splats_buf, 0, bytes);
            }
        }

        SplatSliceHandle {
            offset: 0,
            count: self.splat_count,
            generation: self.generation,
        }
    }

    /// GPU-side zero-stall copy from `rest_splats_buf` into `live_splats_buf` on Play / Reset.
    pub fn copy_rest_to_live(&self, encoder: &mut wgpu::CommandEncoder) {
        let byte_len = (self.splat_count as u64) * std::mem::size_of::<SplatGpu>() as u64;
        if byte_len > 0 {
            encoder.copy_buffer_to_buffer(
                &self.rest_splats_buf,
                0,
                &self.live_splats_buf,
                0,
                byte_len,
            );
        }
    }

    pub fn reset_draw_indirect(&self, queue: &wgpu::Queue) {
        let reset_args = DrawIndirectArgs {
            vertex_count: 6,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };
        queue.write_buffer(&self.draw_indirect_buf, 0, bytemuck::bytes_of(&reset_args));
    }
}

fn allocate_buffers(
    device: &wgpu::Device,
    padded_n: u32,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
) {
    let n = padded_n.max(POOL_BLOCK_ALIGN) as u64;
    let splat_bytes = n * std::mem::size_of::<SplatGpu>() as u64;
    let splat_usage = wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::COPY_DST
        | wgpu::BufferUsages::COPY_SRC;

    let rest = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_rest_splats"),
        size: splat_bytes,
        usage: splat_usage,
        mapped_at_creation: false,
    });
    let live = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_live_splats"),
        size: splat_bytes,
        usage: splat_usage,
        mapped_at_creation: false,
    });
    let proj = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_projected_splats"),
        size: n * std::mem::size_of::<ProjectedSplat>() as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let keys = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_sort_keys"),
        size: n * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let vals = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_sort_vals"),
        size: n * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (rest, live, proj, keys, vals)
}
