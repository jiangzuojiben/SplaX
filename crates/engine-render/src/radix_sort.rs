use bytemuck::{Pod, Zeroable};
use engine_core::camera::OrbitCamera;
use engine_splat::types::{GpuInstance, MaterialGpu, SplatGpu};
use glam::{Mat4, Vec4};

pub const RADIX_BLOCK_SIZE: u32 = 256;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SortParams {
    num_elements: u32,
    num_blocks: u32,
    shift: u32,
    hist_len: u32,
}

/// Fast O(N) 12-bit CPU Counting Sort (back-to-front), respecting GPU instance transforms,
/// Active flags, and Track A/B partitioning:
/// - `[0 .. opaque_count)`: visible opaque surface splats sorted back-to-front
/// - `[opaque_count .. opaque_count + vol_count)`: visible `VolumetricMedia` splats sorted back-to-front
/// Returns `(opaque_count, vol_count)`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_counting_sort_back_to_front(
    splats: &[SplatGpu],
    instances: &[GpuInstance],
    materials: &[MaterialGpu],
    splat_instance_ids: &[u32],
    camera: &OrbitCamera,
    virt_w: u32,
    virt_h: u32,
    out_indices: &mut Vec<u32>,
) -> (u32, u32) {
    const BUCKETS: usize = 4096;
    let u = camera.build_uniform(virt_w, virt_h, 0.0);
    let view = Mat4::from_cols_array_2d(&u.view);
    let near = camera.near;
    let inv_range = 1.0 / (camera.far - camera.near).max(1e-4);

    let mut counts_op = [0u32; BUCKETS];
    let mut counts_vol = [0u32; BUCKETS];
    let mut keys_op = Vec::with_capacity(splats.len());
    let mut keys_vol = Vec::new();

    for (idx, s) in splats.iter().enumerate() {
        if s.pos_density[3] <= 0.001 {
            continue;
        }
        let mut world_p = Vec4::new(s.pos_density[0], s.pos_density[1], s.pos_density[2], 1.0);
        let mut is_vol = s.is_volumetric_media();
        if let Some(&inst_idx) = splat_instance_ids.get(idx) {
            if let Some(inst) = instances.get(inst_idx as usize) {
                if !inst.is_active() {
                    continue;
                }
                if inst.is_volumetric_media() {
                    is_vol = true;
                } else if let Some(mat) = materials.get(inst.material_id() as usize) {
                    if mat.is_volumetric_media() {
                        is_vol = true;
                    }
                }
                if !inst.is_world_space_live() {
                    let m = Mat4::from_cols_array_2d(&inst.model);
                    world_p = m * world_p;
                }
            }
        }
        let p = view * world_p;
        let depth = -p.z;
        if depth <= near || depth >= camera.far {
            continue;
        }
        let norm = ((depth - near) * inv_range).clamp(0.0, 1.0);
        let bucket = ((1.0 - norm) * (BUCKETS - 1) as f32) as usize;
        if is_vol {
            counts_vol[bucket] += 1;
            keys_vol.push((bucket as u16, idx as u32));
        } else {
            counts_op[bucket] += 1;
            keys_op.push((bucket as u16, idx as u32));
        }
    }

    let op_count = keys_op.len();
    let vol_count = keys_vol.len();
    out_indices.resize(op_count + vol_count, 0);

    let mut offsets = [0u32; BUCKETS];
    let mut sum = 0u32;
    for b in 0..BUCKETS {
        offsets[b] = sum;
        sum += counts_op[b];
    }
    for (bucket, idx) in keys_op {
        let dst = offsets[bucket as usize] as usize;
        out_indices[dst] = idx;
        offsets[bucket as usize] += 1;
    }

    let mut vsum = op_count as u32;
    for b in 0..BUCKETS {
        offsets[b] = vsum;
        vsum += counts_vol[b];
    }
    for (bucket, idx) in keys_vol {
        let dst = offsets[bucket as usize] as usize;
        out_indices[dst] = idx;
        offsets[bucket as usize] += 1;
    }

    (op_count as u32, vol_count as u32)
}

/// Full-GPU 2-pass 8-bit LSD Radix Sort (16-bit depth keys, 256 buckets, 100% stable).
pub struct GpuRadixSorter {
    bgl: wgpu::BindGroupLayout,
    histogram_pipeline: wgpu::ComputePipeline,
    scan_blocks_pipeline: wgpu::ComputePipeline,
    scan_spine_pipeline: wgpu::ComputePipeline,
    add_spine_pipeline: wgpu::ComputePipeline,
    scatter_pipeline: wgpu::ComputePipeline,
    params_pass0_buf: wgpu::Buffer,
    params_pass1_buf: wgpu::Buffer,
    keys_b_buf: wgpu::Buffer,
    vals_b_buf: wgpu::Buffer,
    block_hist_buf: wgpu::Buffer,
    block_sums_buf: wgpu::Buffer,
    bg_pass0: Option<wgpu::BindGroup>,
    bg_pass1: Option<wgpu::BindGroup>,
    capacity_padded: u32,
}

impl GpuRadixSorter {
    pub fn padded_count(n: usize) -> u32 {
        let n = n.max(1) as u32;
        n.div_ceil(RADIX_BLOCK_SIZE) * RADIX_BLOCK_SIZE
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radix_sort_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/radix_sort.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("radix_sort_bgl"),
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
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("radix_sort_layout"),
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

        let histogram_pipeline = make_pipe("cs_histogram");
        let scan_blocks_pipeline = make_pipe("cs_scan_blocks");
        let scan_spine_pipeline = make_pipe("cs_scan_spine");
        let add_spine_pipeline = make_pipe("cs_add_spine");
        let scatter_pipeline = make_pipe("cs_scatter");

        let make_uniform = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<SortParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let make_scratch = |label: &str, bytes: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(256),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };

        Self {
            bgl,
            histogram_pipeline,
            scan_blocks_pipeline,
            scan_spine_pipeline,
            add_spine_pipeline,
            scatter_pipeline,
            params_pass0_buf: make_uniform("radix_params_0"),
            params_pass1_buf: make_uniform("radix_params_1"),
            keys_b_buf: make_scratch("radix_keys_b", 1024),
            vals_b_buf: make_scratch("radix_vals_b", 1024),
            block_hist_buf: make_scratch("radix_block_hist", 256 * 4),
            block_sums_buf: make_scratch("radix_block_sums", 256),
            bg_pass0: None,
            bg_pass1: None,
            capacity_padded: 0,
        }
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        keys_a: &wgpu::Buffer,
        vals_a: &wgpu::Buffer,
        padded_n: u32,
    ) {
        let num_blocks = (padded_n / RADIX_BLOCK_SIZE).max(1);
        let hist_len = 256 * num_blocks;
        let num_chunks = hist_len.div_ceil(RADIX_BLOCK_SIZE);

        if padded_n > self.capacity_padded || self.bg_pass0.is_none() {
            let elem_bytes = (padded_n as u64) * 4;
            let hist_bytes = (hist_len as u64) * 4;
            let sums_bytes = (num_chunks.max(1) as u64) * 4;

            self.keys_b_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radix_keys_b"),
                size: elem_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.vals_b_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radix_vals_b"),
                size: elem_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.block_hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radix_block_hist"),
                size: hist_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.block_sums_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radix_block_sums"),
                size: sums_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.capacity_padded = padded_n;
        }

        let p0 = SortParams {
            num_elements: padded_n,
            num_blocks,
            shift: 0,
            hist_len,
        };
        let p1 = SortParams {
            num_elements: padded_n,
            num_blocks,
            shift: 8,
            hist_len,
        };
        queue.write_buffer(&self.params_pass0_buf, 0, bytemuck::bytes_of(&p0));
        queue.write_buffer(&self.params_pass1_buf, 0, bytemuck::bytes_of(&p1));

        self.bg_pass0 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radix_bg_pass0"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params_pass0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: vals_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.keys_b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.vals_b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
            ],
        }));

        self.bg_pass1 = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radix_bg_pass1"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params_pass1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.keys_b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.vals_b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: keys_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: vals_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.block_hist_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.block_sums_buf.as_entire_binding() },
            ],
        }));
    }

    pub fn encode_sort(&self, encoder: &mut wgpu::CommandEncoder, padded_n: u32) {
        let (Some(bg0), Some(bg1)) = (&self.bg_pass0, &self.bg_pass1) else {
            return;
        };
        let num_blocks = (padded_n / RADIX_BLOCK_SIZE).max(1);
        let hist_len = 256 * num_blocks;
        let num_chunks = hist_len.div_ceil(RADIX_BLOCK_SIZE);

        for bg in [bg0, bg1] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radix_sort_pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg, &[]);

            pass.set_pipeline(&self.histogram_pipeline);
            pass.dispatch_workgroups(num_blocks, 1, 1);

            pass.set_pipeline(&self.scan_blocks_pipeline);
            pass.dispatch_workgroups(num_chunks, 1, 1);

            pass.set_pipeline(&self.scan_spine_pipeline);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.add_spine_pipeline);
            pass.dispatch_workgroups(num_chunks, 1, 1);

            pass.set_pipeline(&self.scatter_pipeline);
            pass.dispatch_workgroups(num_blocks, 1, 1);
        }
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::util::DeviceExt;

    #[test]
    fn gpu_radix_sort_sorts_65536_random_pairs() {
        let gpu = match engine_gpu::context::GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let n = 65_536usize;
        let padded = GpuRadixSorter::padded_count(n);
        let mut keys = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        let mut x = 0x1234_5678u32;
        for i in 0..n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            keys.push(x & 0xFFFF);
            vals.push(i as u32);
        }

        let keys_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_keys"),
            contents: bytemuck::cast_slice(&keys),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let vals_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test_vals"),
            contents: bytemuck::cast_slice(&vals),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let mut sorter = GpuRadixSorter::new(&gpu.device);
        sorter.prepare(&gpu.device, &gpu.queue, &keys_buf, &vals_buf, padded);

        let rb_k = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_k"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rb_v = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rb_v"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        sorter.encode_sort(&mut encoder, padded);
        encoder.copy_buffer_to_buffer(&keys_buf, 0, &rb_k, 0, (n * 4) as u64);
        encoder.copy_buffer_to_buffer(&vals_buf, 0, &rb_v, 0, (n * 4) as u64);
        gpu.queue.submit(Some(encoder.finish()));

        let sk = rb_k.slice(..);
        let sv = rb_v.slice(..);
        sk.map_async(wgpu::MapMode::Read, |_| {});
        sv.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::Maintain::Wait);

        let ok: Vec<u32> = bytemuck::cast_slice(&sk.get_mapped_range()).to_vec();
        let ov: Vec<u32> = bytemuck::cast_slice(&sv.get_mapped_range()).to_vec();
        for i in 0..n {
            if i > 0 {
                assert!(ok[i - 1] <= ok[i]);
            }
            assert_eq!(keys[ov[i] as usize], ok[i]);
        }
    }
}
