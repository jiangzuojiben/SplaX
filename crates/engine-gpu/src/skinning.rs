use crate::splat_pool::GpuSplatPool;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;

/// 16-byte packed 4-bone Linear Blend Skinning weights (`[u16; 4]` global bone indices + `[u16; 4]` UNORM16 weights).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SplatSkinWeightGpu {
    pub bone_indices_packed: [u32; 2],
    pub weights_packed: [u32; 2],
}

impl SplatSkinWeightGpu {
    /// Pack 4 global bone indices and 4 floating-point weights into 16 bytes with automatic
    /// finite-clamping and sum-to-1.0 normalization.
    pub fn from_influences(indices: [u16; 4], weights: [f32; 4]) -> Self {
        let mut clean = [0.0f32; 4];
        let mut sum = 0.0f32;
        for i in 0..4 {
            let w = if weights[i].is_finite() && weights[i] > 0.0 {
                weights[i]
            } else {
                0.0
            };
            clean[i] = w;
            sum += w;
        }
        if sum > 1e-6 {
            for w in &mut clean {
                *w /= sum;
            }
        } else {
            clean = [1.0, 0.0, 0.0, 0.0];
        }
        let w_u16 = [
            (clean[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (clean[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (clean[2].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (clean[3].clamp(0.0, 1.0) * 65535.0).round() as u16,
        ];
        Self {
            bone_indices_packed: [
                (indices[0] as u32) | ((indices[1] as u32) << 16),
                (indices[2] as u32) | ((indices[3] as u32) << 16),
            ],
            weights_packed: [
                (w_u16[0] as u32) | ((w_u16[1] as u32) << 16),
                (w_u16[2] as u32) | ((w_u16[3] as u32) << 16),
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct SkinPassUniform {
    total_skinned_splats: u32,
    total_bones: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Per-entity slice metadata registered inside `GpuSplatSkinner`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SkinnedEntitySlice {
    pub entity_id: u64,
    pub splat_offset: u32,
    pub splat_count: u32,
    pub bone_offset: u32,
    pub bone_count: u32,
}

/// Dedicated GPU Linear Blend Skinning pass writing deformed local-space splats from
/// `pool.rest_splats_buf` into `pool.live_splats_buf` BEFORE `project_splats.wgsl`.
/// Uses 5 storage buffers (leaving `project_splats.wgsl` untouched at 8/8 WebGPU limit!).
pub struct GpuSplatSkinner {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    skin_weights_buf: wgpu::Buffer,
    skin_splat_indices_buf: wgpu::Buffer,
    bone_matrices_buf: wgpu::Buffer,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,

    total_skinned_splats: u32,
    total_bones: u32,
    slices: Vec<SkinnedEntitySlice>,
    bone_matrices_cpu: Vec<[[f32; 4]; 4]>,
    bones_dirty: bool,
    dispatch_count: u64,
}

#[inline]
fn mat4_cols_differ(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> bool {
    for c in 0..4 {
        for r in 0..4 {
            if (a[c][r] - b[c][r]).abs() > 1e-6 {
                return true;
            }
        }
    }
    false
}

impl GpuSplatSkinner {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skin_splats_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/skin_splats.wgsl").into()),
        });

        let s_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_splat_skinner_bgl"),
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
                s_entry(1, true),
                s_entry(2, true),
                s_entry(3, true),
                s_entry(4, true),
                s_entry(5, false),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_splat_skinner_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_skin_splats"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_skin_splats"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_pass_uniform"),
            contents: bytemuck::bytes_of(&SkinPassUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let skin_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_weights_buf"),
            contents: bytemuck::bytes_of(&SplatSkinWeightGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let skin_splat_indices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_splat_indices_buf"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let id_mat = Mat4::IDENTITY.to_cols_array_2d();
        let bone_matrices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_bone_matrices_buf"),
            contents: bytemuck::bytes_of(&id_mat),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            bgl,
            pipeline,
            uniform_buf,
            skin_weights_buf,
            skin_splat_indices_buf,
            bone_matrices_buf,
            bg: None,
            bound_pool_gen: 0,
            total_skinned_splats: 0,
            total_bones: 0,
            slices: Vec::new(),
            bone_matrices_cpu: Vec::new(),
            bones_dirty: false,
            dispatch_count: 0,
        }
    }

    pub fn has_skinned_splats(&self) -> bool {
        self.total_skinned_splats > 0 && self.total_bones > 0
    }

    pub fn total_skinned_splats(&self) -> u32 {
        self.total_skinned_splats
    }

    pub fn total_bones(&self) -> u32 {
        self.total_bones
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn slices(&self) -> &[SkinnedEntitySlice] {
        &self.slices
    }

    pub fn clear(&mut self) {
        self.total_skinned_splats = 0;
        self.total_bones = 0;
        self.slices.clear();
        self.bone_matrices_cpu.clear();
        self.bones_dirty = false;
    }

    /// Upload all skinned entity slices, per-splat weights (with global bone indices already offset),
    /// per-skinned-splat destination indices inside `pool`, and initial bone palette.
    pub fn upload_bindings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &GpuSplatPool,
        slices: Vec<SkinnedEntitySlice>,
        weights: &[SplatSkinWeightGpu],
        splat_indices: &[u32],
        total_bones: u32,
    ) {
        let count = weights.len().min(splat_indices.len());
        debug_assert_eq!(weights.len(), splat_indices.len());
        self.slices = slices;
        self.total_skinned_splats = count as u32;
        self.total_bones = total_bones;
        self.bone_matrices_cpu =
            vec![Mat4::IDENTITY.to_cols_array_2d(); total_bones.max(1) as usize];
        self.bones_dirty = true;

        let u = SkinPassUniform {
            total_skinned_splats: self.total_skinned_splats,
            total_bones: self.total_bones,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        if self.total_skinned_splats == 0 || self.total_bones == 0 {
            self.bones_dirty = false;
            return;
        }

        self.skin_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_weights_buf"),
            contents: bytemuck::cast_slice(&weights[..count]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.skin_splat_indices_buf =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skin_splat_indices_buf"),
                contents: bytemuck::cast_slice(&splat_indices[..count]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        self.bone_matrices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_bone_matrices_buf"),
            contents: bytemuck::cast_slice(&self.bone_matrices_cpu),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.rebuild_bind_group(device, pool);
    }

    /// Update the local-space GPU skinning matrix palette for a single skinned entity.
    /// Non-finite matrices are safely replaced with `Mat4::IDENTITY`.
    /// Diffs against `bone_matrices_cpu` (epsilon `1e-6`) so static/paused rigs do not
    /// trigger redundant uploads, skin compute dispatches, or dynamic shadow invalidations.
    pub fn update_entity_bones(&mut self, entity_id: u64, skin_matrices: &[Mat4]) -> bool {
        let Some(slice) = self.slices.iter().find(|s| s.entity_id == entity_id).copied() else {
            return false;
        };
        let base = slice.bone_offset as usize;
        let count = slice.bone_count as usize;
        let mut any_changed = false;
        for i in 0..count {
            let dst = base + i;
            if dst >= self.bone_matrices_cpu.len() {
                break;
            }
            let m = skin_matrices
                .get(i)
                .copied()
                .filter(|m| m.is_finite())
                .unwrap_or(Mat4::IDENTITY)
                .to_cols_array_2d();
            if mat4_cols_differ(&self.bone_matrices_cpu[dst], &m) {
                self.bone_matrices_cpu[dst] = m;
                any_changed = true;
            }
        }
        if any_changed {
            self.bones_dirty = true;
        }
        true
    }

    /// Reset all registered bone palettes back to `Mat4::IDENTITY` (exact bind pose).
    pub fn reset_bones_to_identity(&mut self) {
        let id = Mat4::IDENTITY.to_cols_array_2d();
        let mut any_changed = false;
        for m in &mut self.bone_matrices_cpu {
            if mat4_cols_differ(m, &id) {
                *m = id;
                any_changed = true;
            }
        }
        if any_changed {
            self.bones_dirty = true;
        }
    }

    /// Whether any bone matrices are pending GPU upload & skinning dispatch.
    pub fn is_dirty(&self) -> bool {
        self.bones_dirty
    }

    fn rebuild_bind_group(&mut self, device: &wgpu::Device, pool: &GpuSplatPool) {
        self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_splat_skinner_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pool.rest_splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.skin_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.skin_splat_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.bone_matrices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: pool.live_splats_buf.as_entire_binding(),
                },
            ],
        }));
        self.bound_pool_gen = pool.generation;
    }

    /// Mark bone buffers dirty (e.g. after `copy_rest_to_live` overwrote `live_splats_buf`).
    pub fn mark_dirty(&mut self) {
        if self.has_skinned_splats() {
            self.bones_dirty = true;
        }
    }

    /// Upload dirty bone matrices and encode the single-dispatch GPU skinning compute pass
    /// into `encoder` (must execute AFTER `copy_rest_to_live` and BEFORE `project_splats`).
    /// Skips redundant dispatches when bone matrices and pool buffers are unchanged (e.g. while paused).
    pub fn encode_skin_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
    ) -> bool {
        if !self.has_skinned_splats() {
            return false;
        }
        let gen_changed = self.bound_pool_gen != pool.generation || self.bg.is_none();
        if !self.bones_dirty && !gen_changed {
            return false;
        }
        if self.bones_dirty && !self.bone_matrices_cpu.is_empty() {
            queue.write_buffer(
                &self.bone_matrices_buf,
                0,
                bytemuck::cast_slice(&self.bone_matrices_cpu),
            );
            self.bones_dirty = false;
        }
        if gen_changed {
            self.rebuild_bind_group(device, pool);
        }
        let Some(ref bg) = self.bg else {
            return false;
        };
        let wg = self.total_skinned_splats.div_ceil(64);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu_splat_skinning_pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        cpass.set_bind_group(0, bg, &[]);
        cpass.dispatch_workgroups(wg, 1, 1);
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use engine_splat::types::{
        AnimMode, FootprintShape, SplatGpu, covariance_from_basis, tangent_basis,
        unpack_normal_anim,
    };
    use glam::{Mat3, Quat, Vec3};

    #[test]
    fn gpu_skinning_transforms_pos_covariance_and_normal_preserving_unskinned_splats() {
        let gpu = GpuContext::new_headless().expect("headless wgpu");
        let mut pool = GpuSplatPool::new(&gpu.device, 4);

        let n0 = Vec3::new(0.0, 1.0, 0.0);
        let (t1, t2) = tangent_basis(n0);
        let cov0 = covariance_from_basis(t1, t2, n0, 0.2, 0.1, 0.05);

        let s_skinned = SplatGpu::new(
            Vec3::new(1.0, 0.5, 0.0),
            0.95,
            cov0,
            [200, 100, 50],
            2,
            7,
            FootprintShape::HardDisc,
            1,
            n0,
            AnimMode::BobFloat,
            0.5,
            1.0,
            0.2,
        );
        let s_unskinned = SplatGpu::new(
            Vec3::new(-2.0, 0.25, 3.0),
            0.9,
            cov0,
            [50, 200, 150],
            1,
            3,
            FootprintShape::Square,
            0,
            Vec3::X,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );

        pool.upload_rest(&gpu.device, &gpu.queue, &[s_skinned, s_unskinned]);
        pool.set_use_live(true);

        let mut skinner = GpuSplatSkinner::new(&gpu.device);
        let slices = vec![SkinnedEntitySlice {
            entity_id: 42,
            splat_offset: 0,
            splat_count: 1,
            bone_offset: 0,
            bone_count: 2,
        }];
        // 50/50 blend between Bone 0 (90° around Z + translate) and Bone 1 (same rot + non-uniform scale)
        let weights = [SplatSkinWeightGpu::from_influences([0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0])];
        let indices = [0u32];
        skinner.upload_bindings(&gpu.device, &gpu.queue, &pool, slices, &weights, &indices, 2);

        let rot_z90 = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let m0 = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 2.0, 1.0),
            rot_z90,
            Vec3::new(0.0, 1.0, 0.0),
        );
        let m1 = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 2.0, 1.0),
            rot_z90,
            Vec3::new(0.0, 3.0, 0.0),
        );
        assert!(skinner.update_entity_bones(42, &[m0, m1]));

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_skin_enc"),
            });
        pool.copy_rest_to_live(&mut enc);
        assert!(skinner.encode_skin_pass(&gpu.device, &gpu.queue, &mut enc, &pool));

        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skin_readback"),
            size: (2 * std::mem::size_of::<SplatGpu>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &readback, 0, readback.size());
        gpu.queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let out: &[SplatGpu] = bytemuck::cast_slice(&data);

        // Expected blended matrix: M = 0.5 * m0 + 0.5 * m1
        let m_expected = Mat4::from_cols(
            m0.x_axis * 0.5 + m1.x_axis * 0.5,
            m0.y_axis * 0.5 + m1.y_axis * 0.5,
            m0.z_axis * 0.5 + m1.z_axis * 0.5,
            m0.w_axis * 0.5 + m1.w_axis * 0.5,
        );
        let cpu_ref = s_skinned.transformed(m_expected);

        assert!(
            out[0].position().distance(cpu_ref.position()) < 1e-4,
            "pos mismatch: gpu={:?}, cpu={:?}",
            out[0].position(),
            cpu_ref.position()
        );
        let gc = out[0].cov3d();
        let cc = cpu_ref.cov3d();
        for k in 0..6 {
            assert!(
                (gc[k] - cc[k]).abs() < 1e-4,
                "cov[{k}] mismatch: gpu={}, cpu={}",
                gc[k],
                cc[k]
            );
        }
        // Check covariance positive definiteness
        let gmat = Mat3::from_cols(
            Vec3::new(gc[0], gc[1], gc[2]),
            Vec3::new(gc[1], gc[3], gc[4]),
            Vec3::new(gc[2], gc[4], gc[5]),
        );
        assert!(gmat.determinant() > 0.0);

        // Check normal & preserved AnimMode::Bob
        let (gn, ganim) = unpack_normal_anim(out[0].anim_extra[3]);
        let (cn, canim) = unpack_normal_anim(cpu_ref.anim_extra[3]);
        assert_eq!(ganim, canim);
        assert!(gn.dot(cn) > 0.98, "normal mismatch: gpu={gn:?}, cpu={cn:?}");

        // Unskinned splat #1 must be byte-for-byte identical to rest!
        assert_eq!(out[1].pos_density, s_unskinned.pos_density);
        assert_eq!(out[1].cov0_color, s_unskinned.cov0_color);
        assert_eq!(out[1].cov1_kind, s_unskinned.cov1_kind);
    }
}
