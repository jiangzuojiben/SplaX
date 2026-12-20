//! End-of-deformation-stage Play-mode incremental `PersistentPaint` GPU overlay pass.
//!
//! Runs inside the same frame `CommandEncoder` AFTER `copy_rest_to_live`, `GpuSplatSkinner`,
//! `TerrainTrails`, `ChemistrySurface`, `GpuWindFoliage`, and `GpuSemanticMotion` so deformed
//! splat geometry/covariance/normals are 100% preserved while only color (`cov0_color.w` bits 0..24)
//! and optional material-slot bits (`cov1_kind.w`) are updated bitwise on `live_splats_buf`.
//! `rest_splats_buf` is NEVER mutated, preserving O(1) Play->Stop rollback.

use crate::splat_pool::GpuSplatPool;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct PlayPaintUniform {
    patch_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PlayPaintPatchGpu {
    pub splat_idx: u32,
    pub rgb24: u32,
    pub mat_slot_encoded: u32,
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<PlayPaintPatchGpu>() == 16);

impl PlayPaintPatchGpu {
    pub fn new(splat_idx: u32, rgb: [u8; 3], mat_slot: Option<u16>) -> Self {
        let rgb24 = (rgb[0] as u32) | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16);
        let mat_slot_encoded = match mat_slot {
            Some(slot) => 0x8000_0000u32 | ((slot as u32) & 0x7FF),
            None => 0,
        };
        Self {
            splat_idx,
            rgb24,
            mat_slot_encoded,
            _pad0: 0,
        }
    }
}

pub struct GpuPlayPaintOverlay {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    patches_buf: wgpu::Buffer,
    patches_cap: usize,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,
    patches_cpu: Vec<PlayPaintPatchGpu>,
    upload_dirty: bool,
}

impl GpuPlayPaintOverlay {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("play_paint_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/play_paint.wgsl").into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_play_paint_bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_play_paint_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_apply_play_paint"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_apply_play_paint"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("play_paint_uniform"),
            contents: bytemuck::bytes_of(&PlayPaintUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let patches_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("play_paint_patches"),
            contents: bytemuck::bytes_of(&PlayPaintPatchGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            bgl,
            pipeline,
            uniform_buf,
            patches_buf,
            patches_cap: 1,
            bg: None,
            bound_pool_gen: 0,
            patches_cpu: Vec::new(),
            upload_dirty: false,
        }
    }

    pub fn clear(&mut self) {
        self.patches_cpu.clear();
        self.upload_dirty = false;
    }

    pub fn has_patches(&self) -> bool {
        !self.patches_cpu.is_empty()
    }

    pub fn patch_count(&self) -> usize {
        self.patches_cpu.len()
    }

    pub fn set_patches(&mut self, patches: Vec<PlayPaintPatchGpu>) {
        self.patches_cpu = patches;
        self.upload_dirty = !self.patches_cpu.is_empty();
    }

    pub fn extend_patches(&mut self, patches: &[PlayPaintPatchGpu]) {
        if patches.is_empty() {
            return;
        }
        self.patches_cpu.extend_from_slice(patches);
        self.upload_dirty = true;
    }

    fn rebuild_bg(&mut self, device: &wgpu::Device, pool: &GpuSplatPool) {
        self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_play_paint_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.patches_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pool.live_splats_buf.as_entire_binding(),
                },
            ],
        }));
        self.bound_pool_gen = pool.generation;
    }

    /// Encode the bitwise Play-paint overlay pass into `encoder`.
    /// Call with `force_replay = true` whenever `rest_to_live_copy` or `skin_splats` overwrote `live_splats`.
    pub fn encode_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
        force_replay: bool,
    ) -> bool {
        if self.patches_cpu.is_empty() || !pool.is_live_allocated() {
            return false;
        }
        let gen_changed = self.bound_pool_gen != pool.generation || self.bg.is_none();
        if !self.upload_dirty && !force_replay && !gen_changed {
            return false;
        }

        let count = self.patches_cpu.len();
        let mut need_rebind = gen_changed;
        if count > self.patches_cap {
            let new_cap = count.next_power_of_two().max(64);
            let mut init = Vec::with_capacity(new_cap);
            init.extend_from_slice(&self.patches_cpu);
            init.resize(new_cap, PlayPaintPatchGpu::default());
            self.patches_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("play_paint_patches"),
                contents: bytemuck::cast_slice(&init),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            self.patches_cap = new_cap;
            need_rebind = true;
        } else if self.upload_dirty {
            queue.write_buffer(
                &self.patches_buf,
                0,
                bytemuck::cast_slice(&self.patches_cpu),
            );
        }
        self.upload_dirty = false;

        let u = PlayPaintUniform {
            patch_count: count as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        if need_rebind {
            self.rebuild_bg(device, pool);
        }
        let Some(ref bg) = self.bg else {
            return false;
        };
        let wg = (count as u32).div_ceil(64);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_play_paint_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        cpass.set_bind_group(0, bg, &[]);
        cpass.dispatch_workgroups(wg, 1, 1);
        true
    }
}
