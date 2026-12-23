use crate::splat_pool::GpuSplatPool;
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat};
use wgpu::util::DeviceExt;

const FLAG_HAS_PREV_POSE: u32 = 1;
const FLAG_CLEAR_DELTA_ONLY: u32 = 2;

/// 16-byte packed 4-bone skinning weights (`[u16; 4]` global bone indices + `[u16; 4]` UNORM16 weights).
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

/// 112-byte 16-byte-aligned bone payload carrying BOTH 4x4 LBS matrix and DQS dual quaternion + scale.
/// Offsets: `skin_mat: 0`, `dq_real: 64`, `dq_dual: 80`, `scale_mode: 96` (`w: 0.0 = DQS, 1.0 = LBS`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SkinBoneGpu {
    pub skin_mat: [[f32; 4]; 4],
    pub dq_real: [f32; 4],
    pub dq_dual: [f32; 4],
    pub scale_mode: [f32; 4],
}

/// 224-byte render-committed bone pair (`cur` + `prev_rendered`) stored in a single `@binding(4)` buffer.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SkinBonePairGpu {
    pub cur: SkinBoneGpu,
    pub prev: SkinBoneGpu,
}

const _: () = assert!(std::mem::size_of::<SkinBoneGpu>() == 112);
const _: () = assert!(std::mem::size_of::<SkinBonePairGpu>() == 224);

impl Default for SkinBoneGpu {
    fn default() -> Self {
        Self::identity(false)
    }
}

impl Default for SkinBonePairGpu {
    fn default() -> Self {
        let id = SkinBoneGpu::identity(false);
        Self { cur: id, prev: id }
    }
}

impl SkinBoneGpu {
    pub fn identity(prefer_dqs: bool) -> Self {
        Self {
            skin_mat: Mat4::IDENTITY.to_cols_array_2d(),
            dq_real: [0.0, 0.0, 0.0, 1.0],
            dq_dual: [0.0, 0.0, 0.0, 0.0],
            scale_mode: [1.0, 1.0, 1.0, if prefer_dqs { 0.0 } else { 1.0 }],
        }
    }

    /// Decompose a local-space skinning matrix `model[i] * inv_bind[i]` into `SkinBoneGpu`.
    /// Automatically flags `LBS` fallback (`scale_mode[3] = 1.0`) when `!prefer_dqs`, negative determinant
    /// (mirror), strong shear, or near-zero scale (`< 1e-4`) is detected.
    pub fn from_mat4(raw: Mat4, prefer_dqs: bool) -> Self {
        let m = if raw.is_finite() { raw } else { Mat4::IDENTITY };
        let cols = m.to_cols_array_2d();
        let c0 = m.x_axis.truncate();
        let c1 = m.y_axis.truncate();
        let c2 = m.z_axis.truncate();
        let t = m.w_axis.truncate();

        let sx = c0.length();
        let sy = c1.length();
        let sz = c2.length();
        let det = Mat3::from_cols(c0, c1, c2).determinant();

        if !prefer_dqs
            || !det.is_finite()
            || det <= 1e-6
            || sx < 1e-4
            || sy < 1e-4
            || sz < 1e-4
        {
            return Self {
                skin_mat: cols,
                dq_real: [0.0, 0.0, 0.0, 1.0],
                dq_dual: [0.0, 0.0, 0.0, 0.0],
                scale_mode: [sx.max(1e-4), sy.max(1e-4), sz.max(1e-4), 1.0],
            };
        }

        let u0 = c0 / sx;
        let u1 = c1 / sy;
        let u2 = c2 / sz;
        // Detect non-orthogonal shear; fall back to LBS cleanly for sheared bones
        if u0.dot(u1).abs() > 1e-2 || u0.dot(u2).abs() > 1e-2 || u1.dot(u2).abs() > 1e-2 {
            return Self {
                skin_mat: cols,
                dq_real: [0.0, 0.0, 0.0, 1.0],
                dq_dual: [0.0, 0.0, 0.0, 0.0],
                scale_mode: [sx, sy, sz, 1.0],
            };
        }

        let rot_m = Mat3::from_cols(u0, u1, u2);
        let q = Quat::from_mat3(&rot_m);
        let q_r = if q.is_finite() && q.length_squared() > 1e-10 {
            q.normalize()
        } else {
            Quat::IDENTITY
        };
        // Dual part: q_d = 0.5 * (t, 0) * q_r
        let qt = Quat::from_xyzw(t.x, t.y, t.z, 0.0);
        let q_d = (qt * q_r) * 0.5;

        Self {
            skin_mat: cols,
            dq_real: [q_r.x, q_r.y, q_r.z, q_r.w],
            dq_dual: [q_d.x, q_d.y, q_d.z, q_d.w],
            scale_mode: [sx, sy, sz, 0.0],
        }
    }
}

#[inline]
fn skin_bone_differs(a: &SkinBoneGpu, b: &SkinBoneGpu) -> bool {
    if (a.scale_mode[3] - b.scale_mode[3]).abs() > 0.25 {
        return true;
    }
    for c in 0..4 {
        for r in 0..4 {
            if (a.skin_mat[c][r] - b.skin_mat[c][r]).abs() > 1e-6 {
                return true;
            }
        }
    }
    false
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct SkinPassUniform {
    total_skinned_splats: u32,
    total_bones: u32,
    flags: u32,
    _pad0: u32,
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

/// Dedicated GPU Splat Skinning pass (DQS + LBS + Render-Committed Motion Delta) writing deformed
/// local-space splats from `pool.rest_splats_buf` into `pool.live_splats_buf` and world-space
/// deformation deltas into `pool.motion_delta_buf` BEFORE `project_splats.wgsl`.
/// Uses 8/8 storage buffers when `max_storage_buffers_per_shader_stage >= 8`, or falls back to
/// 5 storage buffers (no motion delta) on degraded devices.
pub struct GpuSplatSkinner {
    supports_motion_delta: bool,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    skin_weights_buf: wgpu::Buffer,
    skin_splat_indices_buf: wgpu::Buffer,
    bone_pairs_buf: wgpu::Buffer,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,

    total_skinned_splats: u32,
    total_bones: u32,
    slices: Vec<SkinnedEntitySlice>,
    cur_bones_cpu: Vec<SkinBoneGpu>,
    prev_rendered_bones_cpu: Vec<SkinBoneGpu>,
    pairs_upload_scratch: Vec<SkinBonePairGpu>,
    has_prev_rendered_pose: bool,
    live_matches_cur_bones: bool,
    had_motion_last_render: bool,
    bones_dirty: bool,
    dirty_splat_offsets: Vec<u32>,
    dispatch_count: u64,
}

impl GpuSplatSkinner {
    pub fn new(device: &wgpu::Device) -> Self {
        let max_sb = device.limits().max_storage_buffers_per_shader_stage;
        let supports_motion_delta = max_sb >= 8;
        if !supports_motion_delta {
            log::warn!(
                "[skinning] Device max_storage_buffers_per_shader_stage={max_sb} < 8; falling back to 5-SB skinning without motion_delta (note: project_splats.wgsl still requires 8 SB)"
            );
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if supports_motion_delta {
                "skin_splats_wgsl"
            } else {
                "skin_splats_no_delta_wgsl"
            }),
            source: wgpu::ShaderSource::Wgsl(
                if supports_motion_delta {
                    include_str!("../shaders/skin_splats.wgsl")
                } else {
                    include_str!("../shaders/skin_splats_no_delta.wgsl")
                }
                .into(),
            ),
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

        let mut entries = vec![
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
        ];
        if supports_motion_delta {
            entries.push(s_entry(6, false)); // splat_motion_delta
            entries.push(s_entry(7, true)); // splat_instance_ids
            entries.push(s_entry(8, true)); // prev_instances
        }

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_splat_skinner_bgl"),
            entries: &entries,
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
        let bone_pairs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_bone_pairs_buf"),
            contents: bytemuck::bytes_of(&SkinBonePairGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            supports_motion_delta,
            bgl,
            pipeline,
            uniform_buf,
            skin_weights_buf,
            skin_splat_indices_buf,
            bone_pairs_buf,
            bg: None,
            bound_pool_gen: 0,
            total_skinned_splats: 0,
            total_bones: 0,
            slices: Vec::new(),
            cur_bones_cpu: Vec::new(),
            prev_rendered_bones_cpu: Vec::new(),
            pairs_upload_scratch: Vec::new(),
            has_prev_rendered_pose: false,
            live_matches_cur_bones: false,
            had_motion_last_render: false,
            bones_dirty: false,
            dirty_splat_offsets: Vec::new(),
            dispatch_count: 0,
        }
    }

    pub fn supports_motion_delta(&self) -> bool {
        self.supports_motion_delta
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

    pub fn bound_pool_gen(&self) -> u64 {
        self.bound_pool_gen
    }

    pub fn slices(&self) -> &[SkinnedEntitySlice] {
        &self.slices
    }

    pub fn clear(&mut self) {
        self.total_skinned_splats = 0;
        self.total_bones = 0;
        self.slices.clear();
        self.cur_bones_cpu.clear();
        self.prev_rendered_bones_cpu.clear();
        self.pairs_upload_scratch.clear();
        self.has_prev_rendered_pose = false;
        self.live_matches_cur_bones = false;
        self.had_motion_last_render = false;
        self.bones_dirty = false;
        self.dirty_splat_offsets.clear();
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
        let nb = total_bones.max(1) as usize;
        self.cur_bones_cpu = vec![SkinBoneGpu::identity(false); nb];
        self.prev_rendered_bones_cpu = vec![SkinBoneGpu::identity(false); nb];
        self.pairs_upload_scratch = vec![SkinBonePairGpu::default(); nb];
        self.has_prev_rendered_pose = false;
        self.live_matches_cur_bones = false;
        self.had_motion_last_render = false;
        self.bones_dirty = true;
        self.dirty_splat_offsets.clear();
        self.dirty_splat_offsets
            .extend(self.slices.iter().map(|s| s.splat_offset));

        let u = SkinPassUniform {
            total_skinned_splats: self.total_skinned_splats,
            total_bones: self.total_bones,
            flags: 0,
            _pad0: 0,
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
        self.bone_pairs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("skin_bone_pairs_buf"),
            contents: bytemuck::cast_slice(&self.pairs_upload_scratch),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.rebuild_bind_group(device, pool);
    }

    /// Update the local-space GPU skinning palette for a single skinned entity using explicit `prefer_dqs`.
    /// Diffs both matrix entries (`1e-6`) and skin mode bit so toggling `LBS <-> DQS` on a static pose
    /// immediately triggers re-skinning.
    pub fn update_entity_bones_with_mode(
        &mut self,
        entity_id: u64,
        skin_matrices: &[Mat4],
        prefer_dqs: bool,
    ) -> bool {
        let Some(slice) = self
            .slices
            .iter()
            .find(|s| s.entity_id == entity_id)
            .copied()
        else {
            return false;
        };
        let base = slice.bone_offset as usize;
        let count = slice.bone_count as usize;
        let mut any_changed = false;
        for i in 0..count {
            let dst = base + i;
            if dst >= self.cur_bones_cpu.len() {
                break;
            }
            let mat = skin_matrices
                .get(i)
                .copied()
                .filter(|m| m.is_finite())
                .unwrap_or(Mat4::IDENTITY);
            let next_bone = SkinBoneGpu::from_mat4(mat, prefer_dqs);
            if skin_bone_differs(&self.cur_bones_cpu[dst], &next_bone) {
                self.cur_bones_cpu[dst] = next_bone;
                any_changed = true;
            }
        }
        if any_changed {
            self.bones_dirty = true;
            self.live_matches_cur_bones = false;
            if !self.dirty_splat_offsets.contains(&slice.splat_offset) {
                self.dirty_splat_offsets.push(slice.splat_offset);
            }
        }
        true
    }

    /// Legacy convenience wrapper defaulting to LBS (`prefer_dqs = false`).
    pub fn update_entity_bones(&mut self, entity_id: u64, skin_matrices: &[Mat4]) -> bool {
        self.update_entity_bones_with_mode(entity_id, skin_matrices, false)
    }

    /// Reset all registered bone palettes back to `Mat4::IDENTITY` (exact bind pose) and clear history.
    pub fn reset_bones_to_identity(&mut self) {
        let mut any_changed = false;
        for m in &mut self.cur_bones_cpu {
            let prefer_dqs = m.scale_mode[3] < 0.5;
            let id = SkinBoneGpu::identity(prefer_dqs);
            if skin_bone_differs(m, &id) {
                *m = id;
                any_changed = true;
            }
        }
        for m in &mut self.prev_rendered_bones_cpu {
            let prefer_dqs = m.scale_mode[3] < 0.5;
            *m = SkinBoneGpu::identity(prefer_dqs);
        }
        self.has_prev_rendered_pose = false;
        self.had_motion_last_render = false;
        if any_changed {
            self.bones_dirty = true;
            self.live_matches_cur_bones = false;
            self.dirty_splat_offsets.clear();
            self.dirty_splat_offsets
                .extend(self.slices.iter().map(|s| s.splat_offset));
        }
    }

    /// Splat offsets of skinned entities whose bone palette changed since the last `encode_skin_pass`.
    #[inline]
    pub fn dirty_splat_offsets(&self) -> &[u32] {
        &self.dirty_splat_offsets
    }

    /// Commit the current bone palette as the previous rendered pose ONCE per world render frame
    /// (must be called at the exact same render-frame boundary as `pool.encode_snapshot_prev_instances`).
    pub fn commit_rendered_pose(&mut self) {
        if !self.has_skinned_splats() {
            self.has_prev_rendered_pose = false;
            self.had_motion_last_render = false;
            return;
        }
        if self.prev_rendered_bones_cpu.len() != self.cur_bones_cpu.len() {
            self.prev_rendered_bones_cpu = self.cur_bones_cpu.clone();
        } else {
            self.prev_rendered_bones_cpu
                .copy_from_slice(&self.cur_bones_cpu);
        }
        self.has_prev_rendered_pose = true;
        // If the previous frame had non-zero skin motion deltas, force one delta-clear check on the next frame
        // even if bones become completely stationary!
        if self.had_motion_last_render {
            self.bones_dirty = true;
        }
    }

    /// Whether any bone matrices or stale deltas are pending GPU dispatch.
    pub fn is_dirty(&self) -> bool {
        self.bones_dirty || !self.live_matches_cur_bones || self.had_motion_last_render
    }

    fn cur_equals_prev(&self) -> bool {
        if !self.has_prev_rendered_pose
            || self.cur_bones_cpu.len() != self.prev_rendered_bones_cpu.len()
        {
            return false;
        }
        for (a, b) in self
            .cur_bones_cpu
            .iter()
            .zip(self.prev_rendered_bones_cpu.iter())
        {
            if skin_bone_differs(a, b) {
                return false;
            }
        }
        true
    }

    fn rebuild_bind_group(&mut self, device: &wgpu::Device, pool: &GpuSplatPool) {
        let mut entries = vec![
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
                resource: self.bone_pairs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: pool.live_splats_buf.as_entire_binding(),
            },
        ];
        if self.supports_motion_delta {
            entries.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: pool.motion_delta_buf.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 7,
                resource: pool.splat_instance_ids_buf.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: pool.prev_instances_buf.as_entire_binding(),
            });
        }

        self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_splat_skinner_bg"),
            layout: &self.bgl,
            entries: &entries,
        }));
        self.bound_pool_gen = pool.generation;
    }

    /// Mark live splat pose dirty (e.g. after `copy_rest_to_live` overwrote `live_splats_buf`).
    /// Does NOT clobber `prev_rendered_bones_cpu`, so render-committed motion vectors stay exact!
    pub fn mark_dirty(&mut self) {
        if self.has_skinned_splats() {
            self.bones_dirty = true;
            self.live_matches_cur_bones = false;
            self.dirty_splat_offsets.clear();
            self.dirty_splat_offsets
                .extend(self.slices.iter().map(|s| s.splat_offset));
        }
    }

    /// Upload dirty bone pairs and encode the single-dispatch GPU skinning compute pass into `encoder`
    /// (must execute AFTER `copy_rest_to_live` and Stage 3b pool reallocations, and BEFORE `project_splats`).
    /// Skips redundant dispatches when `live_splats` already matches `cur`, `cur == prev`, and no stale
    /// motion deltas remain to be cleared.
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
        let cur_eq_prev = self.cur_equals_prev();

        // Truly sleep ONLY when live_splats matches cur_bones, pool generation unchanged,
        // no dirty bones pending, AND no stale motion deltas from previous render remain!
        if !gen_changed && self.live_matches_cur_bones && !self.bones_dirty && !self.had_motion_last_render {
            return false;
        }

        if gen_changed {
            self.rebuild_bind_group(device, pool);
        }

        // Motion -> Static transition: live_splats already matches cur_bones AND cur == prev,
        // so emit one lightweight delta-zeroing pass and go to sleep!
        let clear_only = !gen_changed
            && self.live_matches_cur_bones
            && cur_eq_prev
            && self.had_motion_last_render;

        let flags = if clear_only {
            FLAG_CLEAR_DELTA_ONLY
        } else if self.supports_motion_delta && self.has_prev_rendered_pose && !cur_eq_prev {
            FLAG_HAS_PREV_POSE
        } else {
            0
        };

        if !clear_only && !self.cur_bones_cpu.is_empty() {
            let n = self.cur_bones_cpu.len();
            if self.pairs_upload_scratch.len() != n {
                self.pairs_upload_scratch
                    .resize(n, SkinBonePairGpu::default());
            }
            for i in 0..n {
                let cur = self.cur_bones_cpu[i];
                let prev = self
                    .prev_rendered_bones_cpu
                    .get(i)
                    .copied()
                    .unwrap_or(cur);
                self.pairs_upload_scratch[i] = SkinBonePairGpu { cur, prev };
            }
            queue.write_buffer(
                &self.bone_pairs_buf,
                0,
                bytemuck::cast_slice(&self.pairs_upload_scratch),
            );
        }

        let u = SkinPassUniform {
            total_skinned_splats: self.total_skinned_splats,
            total_bones: self.total_bones,
            flags,
            _pad0: 0,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        let Some(ref bg) = self.bg else {
            return false;
        };
        let wg = self.total_skinned_splats.div_ceil(64);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(if clear_only {
                "gpu_splat_skin_clear_delta_pass"
            } else {
                "gpu_splat_skinning_pass"
            }),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        cpass.set_bind_group(0, bg, &[]);
        cpass.dispatch_workgroups(wg, 1, 1);

        self.bones_dirty = false;
        self.dirty_splat_offsets.clear();
        if clear_only {
            self.had_motion_last_render = false;
        } else {
            self.live_matches_cur_bones = true;
            self.had_motion_last_render = (flags & FLAG_HAS_PREV_POSE) != 0;
        }
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use engine_splat::types::{
        AnimMode, FootprintShape, GpuInstance, SplatGpu, covariance_from_basis, tangent_basis,
        unpack_normal_anim,
    };
    use glam::{Mat3, Quat, Vec3};

    fn readback_slice<T: Pod>(
        gpu: &GpuContext,
        src: &wgpu::Buffer,
        count: usize,
    ) -> Vec<T> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        let rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skin_test_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("skin_test_rb_enc"),
            });
        enc.copy_buffer_to_buffer(src, 0, &rb, 0, byte_len);
        gpu.queue.submit(Some(enc.finish()));
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        rb.unmap();
        out
    }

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
        let weights = [SplatSkinWeightGpu::from_influences(
            [0, 1, 0, 0],
            [0.5, 0.5, 0.0, 0.0],
        )];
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
        gpu.queue.submit(Some(enc.finish()));

        let out: Vec<SplatGpu> = readback_slice(&gpu, &pool.live_splats_buf, 2);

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
        let gmat = Mat3::from_cols(
            Vec3::new(gc[0], gc[1], gc[2]),
            Vec3::new(gc[1], gc[3], gc[4]),
            Vec3::new(gc[2], gc[4], gc[5]),
        );
        assert!(gmat.determinant() > 0.0);

        let (gn, ganim) = unpack_normal_anim(out[0].anim_extra[3]);
        let (cn, canim) = unpack_normal_anim(cpu_ref.anim_extra[3]);
        assert_eq!(ganim, canim);
        assert!(gn.dot(cn) > 0.98, "normal mismatch: gpu={gn:?}, cpu={cn:?}");

        assert_eq!(out[1].pos_density, s_unskinned.pos_density);
        assert_eq!(out[1].cov0_color, s_unskinned.cov0_color);
        assert_eq!(out[1].cov1_kind, s_unskinned.cov1_kind);
    }

    #[test]
    fn gpu_dqs_prevents_180_twist_covariance_collapse_and_handles_unsorted_sparse_weights() {
        let gpu = GpuContext::new_headless().expect("headless wgpu");
        let mut pool = GpuSplatPool::new(&gpu.device, 4);

        let n0 = Vec3::new(0.0, 1.0, 0.0);
        let (t1, t2) = tangent_basis(n0);
        let cov0 = covariance_from_basis(t1, t2, n0, 0.25, 0.15, 0.08);
        let rest_det = Mat3::from_cols(
            Vec3::new(cov0[0], cov0[1], cov0[2]),
            Vec3::new(cov0[1], cov0[3], cov0[4]),
            Vec3::new(cov0[2], cov0[4], cov0[5]),
        )
        .determinant();

        let s_twist = SplatGpu::new(
            Vec3::new(0.0, 0.4, 0.0),
            1.0,
            cov0,
            [220, 180, 140],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            n0,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let s_sparse = SplatGpu::new(
            Vec3::new(1.0, 0.0, 0.0),
            1.0,
            cov0,
            [140, 220, 180],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            n0,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );

        pool.upload_rest(&gpu.device, &gpu.queue, &[s_twist, s_sparse]);
        pool.set_use_live(true);

        let mut skinner = GpuSplatSkinner::new(&gpu.device);
        let slices = vec![SkinnedEntitySlice {
            entity_id: 7,
            splat_offset: 0,
            splat_count: 2,
            bone_offset: 0,
            bone_count: 2,
        }];
        // Splat 0: 50/50 blend between Bone 0 (identity) and Bone 1 (170° twist around X)
        // Splat 1: UNSORTED single-bone weight sitting in slot 2 (`[0.0, 0.0, 1.0, 0.0]`) pointing to Bone 1!
        let weights = [
            SplatSkinWeightGpu::from_influences([0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0]),
            SplatSkinWeightGpu::from_influences([0, 0, 1, 0], [0.0, 0.0, 1.0, 0.0]),
        ];
        let indices = [0u32, 1u32];
        skinner.upload_bindings(&gpu.device, &gpu.queue, &pool, slices, &weights, &indices, 2);

        let m0 = Mat4::IDENTITY;
        let twist_angle = 170.0_f32.to_radians();
        let m1 = Mat4::from_rotation_x(twist_angle);

        // 1. Verify DQS preserves ellipsoid covariance determinant (volume) under 170° twist!
        assert!(skinner.update_entity_bones_with_mode(7, &[m0, m1], true));
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        pool.copy_rest_to_live(&mut enc);
        assert!(skinner.encode_skin_pass(&gpu.device, &gpu.queue, &mut enc, &pool));
        gpu.queue.submit(Some(enc.finish()));

        let out_dqs: Vec<SplatGpu> = readback_slice(&gpu, &pool.live_splats_buf, 2);
        let gc = out_dqs[0].cov3d();
        let dqs_det = Mat3::from_cols(
            Vec3::new(gc[0], gc[1], gc[2]),
            Vec3::new(gc[1], gc[3], gc[4]),
            Vec3::new(gc[2], gc[4], gc[5]),
        )
        .determinant();
        assert!(
            (dqs_det - rest_det).abs() / rest_det < 0.05,
            "DQS must preserve covariance volume under 170° twist (rest_det={rest_det}, dqs_det={dqs_det})"
        );
        // Unsorted single-bone slot 2 must transform Splat 1 by m1!
        let expected_s1 = m1.transform_point3(s_sparse.position());
        assert!(
            out_dqs[1].position().distance(expected_s1) < 1e-4,
            "Unsorted sparse weight in slot 2 failed: gpu={:?}, expected={:?}",
            out_dqs[1].position(),
            expected_s1
        );

        // 2. Switching mode ONLY (DQS -> LBS on identical matrices!) must re-skin and show LBS collapse!
        let prev_dispatches = skinner.dispatch_count();
        assert!(skinner.update_entity_bones_with_mode(7, &[m0, m1], false));
        let mut enc2 = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(skinner.encode_skin_pass(&gpu.device, &gpu.queue, &mut enc2, &pool));
        gpu.queue.submit(Some(enc2.finish()));
        assert!(skinner.dispatch_count() > prev_dispatches);

        let out_lbs: Vec<SplatGpu> = readback_slice(&gpu, &pool.live_splats_buf, 1);
        let lc = out_lbs[0].cov3d();
        let lbs_det = Mat3::from_cols(
            Vec3::new(lc[0], lc[1], lc[2]),
            Vec3::new(lc[1], lc[3], lc[4]),
            Vec3::new(lc[2], lc[4], lc[5]),
        )
        .determinant();
        assert!(
            lbs_det < rest_det * 0.02,
            "LBS reference under 170° twist should collapse determinant (rest={rest_det}, lbs={lbs_det})"
        );
    }

    #[test]
    fn gpu_skinning_render_committed_motion_delta_multi_flush_and_static_sleep() {
        let gpu = GpuContext::new_headless().expect("headless wgpu");
        let mut pool = GpuSplatPool::new(&gpu.device, 4);

        let s0 = SplatGpu::new(
            Vec3::new(1.0, 0.0, 0.0),
            1.0,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            [255, 255, 255],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let prev_root = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2)
            * Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0));
        let cur_root = Mat4::from_translation(Vec3::new(5.0, 1.0, 0.0));
        let inst_prev = GpuInstance::from_transform(99, prev_root, true);
        let inst_cur = GpuInstance::from_transform(99, cur_root, true);

        pool.upload_rest_instanced(&gpu.device, &gpu.queue, &[s0], &[0], &[inst_prev]);
        pool.set_use_live(true);
        pool.ensure_live_allocated(&gpu.device, &gpu.queue);
        // Move instance to cur_root while prev_instances_buf still holds prev_root!
        pool.update_single_instance(&gpu.queue, 0, inst_cur);

        let mut skinner = GpuSplatSkinner::new(&gpu.device);
        assert!(skinner.supports_motion_delta());
        skinner.upload_bindings(
            &gpu.device,
            &gpu.queue,
            &pool,
            vec![SkinnedEntitySlice {
                entity_id: 99,
                splat_offset: 0,
                splat_count: 1,
                bone_offset: 0,
                bone_count: 1,
            }],
            &[SplatSkinWeightGpu::from_influences([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])],
            &[0],
            1,
        );

        // Frame 0 (pose A): first frame has NO prev pose -> delta MUST be 0!
        let pose_a = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
        skinner.update_entity_bones_with_mode(99, &[pose_a], true);
        {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            pool.copy_rest_to_live(&mut enc);
            assert!(skinner.encode_skin_pass(&gpu.device, &gpu.queue, &mut enc, &pool));
            gpu.queue.submit(Some(enc.finish()));
        }
        let d0: Vec<[f32; 4]> = readback_slice(&gpu, &pool.motion_delta_buf, 1);
        assert_eq!(d0[0], [0.0; 4], "Frame 0 must emit zero motion delta");
        skinner.commit_rendered_pose();

        // Between renders: flush pose B, THEN flush pose C before rendering once!
        let pose_b = Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0));
        let pose_c = Mat4::from_translation(Vec3::new(0.0, 4.0, 0.0));
        for pose in [pose_b, pose_c] {
            skinner.update_entity_bones_with_mode(99, &[pose], true);
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            assert!(skinner.encode_skin_pass(&gpu.device, &gpu.queue, &mut enc, &pool));
            gpu.queue.submit(Some(enc.finish()));
        }
        // Motion delta MUST reflect full render-frame delta (A -> C), transformed by prev_root!
        let d1: Vec<[f32; 4]> = readback_slice(&gpu, &pool.motion_delta_buf, 1);
        let p_prev = pose_a.transform_point3(s0.position());
        let p_cur = pose_c.transform_point3(s0.position());
        let expected_skin_delta = prev_root.transform_vector3(p_prev - p_cur);
        // Combined with splat_gbuf_resolve rigid term (M_prev*p_cur - M_cur*p_cur) == M_prev*p_prev - M_cur*p_cur!
        let rigid_delta = prev_root.transform_point3(p_cur) - cur_root.transform_point3(p_cur);
        let total_delta = rigid_delta + Vec3::new(d1[0][0], d1[0][1], d1[0][2]);
        let exact_world_delta =
            prev_root.transform_point3(p_prev) - cur_root.transform_point3(p_cur);
        assert!(
            Vec3::new(d1[0][0], d1[0][1], d1[0][2]).distance(expected_skin_delta) < 1e-4,
            "Multi-flush delta must span full A->C render frame: got {:?}, expected {:?}",
            d1[0],
            expected_skin_delta
        );
        assert!(total_delta.distance(exact_world_delta) < 1e-4);

        // Commit render Frame 1 -> Frame 2 stays stationary (pose C): 1 zero-delta clear pass, then sleep!
        skinner.commit_rendered_pose();
        let mut enc_stop = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(
            skinner.encode_skin_pass(&gpu.device, &gpu.queue, &mut enc_stop, &pool),
            "First stationary frame after motion must clear stale motion_delta"
        );
        gpu.queue.submit(Some(enc_stop.finish()));
        let d2: Vec<[f32; 4]> = readback_slice(&gpu, &pool.motion_delta_buf, 1);
        assert_eq!(d2[0], [0.0; 4], "Stationary frame must zero stale motion_delta");

        // Next stationary frame MUST truly sleep (zero GPU dispatch)!
        let dispatches_before = skinner.dispatch_count();
        let mut enc_sleep = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        assert!(
            !skinner.encode_skin_pass(&gpu.device, &gpu.queue, &mut enc_sleep, &pool),
            "Subsequent stationary frames must sleep with zero GPU dispatch"
        );
        assert_eq!(skinner.dispatch_count(), dispatches_before);
    }
}
