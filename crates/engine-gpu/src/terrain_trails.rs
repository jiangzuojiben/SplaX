use crate::splat_pool::GpuSplatPool;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;

pub const MAX_GPU_TRAIL_CONTACTS: usize = 64;
pub const MAX_GPU_TRAIL_TERRAINS: usize = 8;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct TrailSplatMetaGpu {
    pub splat_idx: u32,
    pub reaction: u32,
    pub is_world_space: u32,
    /// Terrain transform slot index (`0..MAX_GPU_TRAIL_TERRAINS`).
    pub terrain_slot: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct TrailContactGpu {
    pub pos_rad_str: [f32; 4],
    pub age_dur_chan: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TrailTerrainTransformGpu {
    pub model: [[f32; 4]; 4],
    pub inv_model: [[f32; 4]; 4],
    pub params: [f32; 4],
}

impl Default for TrailTerrainTransformGpu {
    fn default() -> Self {
        Self {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            inv_model: Mat4::IDENTITY.to_cols_array_2d(),
            params: [1.6, 0.045, 0.16, 0.0],
        }
    }
}

impl TrailTerrainTransformGpu {
    pub fn from_model_params(
        model: Mat4,
        ripple_speed: f32,
        print_depth: f32,
        press_displacement: f32,
    ) -> Self {
        let m = if model.is_finite() { model } else { Mat4::IDENTITY };
        let inv = if m.determinant().abs() > 1e-8 {
            m.inverse()
        } else {
            Mat4::IDENTITY
        };
        Self {
            model: m.to_cols_array_2d(),
            inv_model: inv.to_cols_array_2d(),
            params: [
                if ripple_speed.is_finite() {
                    ripple_speed.clamp(0.1, 12.0)
                } else {
                    1.6
                },
                if print_depth.is_finite() {
                    print_depth.clamp(0.0, 0.5)
                } else {
                    0.045
                },
                if press_displacement.is_finite() {
                    press_displacement.clamp(0.0, 1.0)
                } else {
                    0.16
                },
                0.0,
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct TrailPassUniform {
    counts: [u32; 4],
    /// `[min_x, min_z, max_x, max_z]` world XZ AABB union of current + previous frame's active contacts.
    active_aabb_xz: [f32; 4],
    terrains: [TrailTerrainTransformGpu; MAX_GPU_TRAIL_TERRAINS],
}

/// Dedicated GPU Compute Pass for Ink Studio-inspired interactive `TerrainTrails`
/// (`Print` footprints, `Press` grass displacement, `Ripple` water rings).
/// Uses strictly 4/8 storage buffers, writing into `pool.live_splats_buf` BEFORE `project_splats.wgsl`.
pub struct GpuTerrainTrails {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniform_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    contacts_buf: wgpu::Buffer,
    bg: Option<wgpu::BindGroup>,
    bound_pool_gen: u64,

    total_trail_splats: u32,
    terrains: [TrailTerrainTransformGpu; MAX_GPU_TRAIL_TERRAINS],
    terrain_entity_ids: [u64; MAX_GPU_TRAIL_TERRAINS],
    terrain_count: u32,
    contacts_cpu: Vec<TrailContactGpu>,
    contacts_dirty: bool,
    had_active_contacts_last_dispatch: bool,
    prev_active_aabb_xz: [f32; 4],
    has_prev_aabb: bool,
    force_full_restore_aabb: bool,
    dispatch_count: u64,
}

impl GpuTerrainTrails {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_trails_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/terrain_trails.wgsl").into(),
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

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_terrain_trails_bgl"),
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
                s_entry(2, false),
                s_entry(3, true),
                s_entry(4, true),
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_terrain_trails_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_terrain_trails"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_terrain_trails"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_trails_uniform"),
            contents: bytemuck::bytes_of(&TrailPassUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_trails_meta"),
            contents: bytemuck::bytes_of(&TrailSplatMetaGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let contacts_init = vec![TrailContactGpu::default(); MAX_GPU_TRAIL_CONTACTS];
        let contacts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_trails_contacts"),
            contents: bytemuck::cast_slice(&contacts_init),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            bgl,
            pipeline,
            uniform_buf,
            meta_buf,
            contacts_buf,
            bg: None,
            bound_pool_gen: 0,
            total_trail_splats: 0,
            terrains: [TrailTerrainTransformGpu::default(); MAX_GPU_TRAIL_TERRAINS],
            terrain_entity_ids: [0; MAX_GPU_TRAIL_TERRAINS],
            terrain_count: 0,
            contacts_cpu: Vec::new(),
            contacts_dirty: false,
            had_active_contacts_last_dispatch: false,
            prev_active_aabb_xz: [-1e9, -1e9, 1e9, 1e9],
            has_prev_aabb: false,
            force_full_restore_aabb: false,
            dispatch_count: 0,
        }
    }

    pub fn has_terrain_splats(&self) -> bool {
        self.total_trail_splats > 0
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatch_count
    }

    pub fn clear(&mut self) {
        self.total_trail_splats = 0;
        self.terrain_count = 0;
        self.terrain_entity_ids = [0; MAX_GPU_TRAIL_TERRAINS];
        self.contacts_cpu.clear();
        self.contacts_dirty = false;
        self.had_active_contacts_last_dispatch = false;
        self.has_prev_aabb = false;
        self.force_full_restore_aabb = false;
        self.bg = None;
    }

    pub fn clear_contacts(&mut self) {
        if !self.contacts_cpu.is_empty() || self.had_active_contacts_last_dispatch {
            self.contacts_cpu.clear();
            self.contacts_dirty = true;
        }
    }

    /// Single-terrain convenience upload wrapper.
    pub fn upload_bindings(
        &mut self,
        device: &wgpu::Device,
        meta: &[TrailSplatMetaGpu],
        terrain_model: Mat4,
        ripple_speed: f32,
        print_depth: f32,
        press_displacement: f32,
    ) {
        let t = TrailTerrainTransformGpu::from_model_params(
            terrain_model,
            ripple_speed,
            print_depth,
            press_displacement,
        );
        self.upload_bindings_multi(device, meta, &[t], &[0]);
    }

    /// Upload reactive terrain splat indices & per-terrain transforms (up to 8 terrains).
    pub fn upload_bindings_multi(
        &mut self,
        device: &wgpu::Device,
        meta: &[TrailSplatMetaGpu],
        terrains: &[TrailTerrainTransformGpu],
        entity_ids: &[u64],
    ) {
        self.terrains = [TrailTerrainTransformGpu::default(); MAX_GPU_TRAIL_TERRAINS];
        self.terrain_entity_ids = [0; MAX_GPU_TRAIL_TERRAINS];
        let count = terrains.len().min(MAX_GPU_TRAIL_TERRAINS);
        for i in 0..count {
            self.terrains[i] = terrains[i];
            self.terrain_entity_ids[i] = entity_ids.get(i).copied().unwrap_or(0);
        }
        self.terrain_count = count as u32;

        if meta.is_empty() || count == 0 {
            self.clear();
            return;
        }
        self.total_trail_splats = meta.len() as u32;
        self.meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain_trails_meta"),
            contents: bytemuck::cast_slice(meta),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.bg = None;
        self.has_prev_aabb = false;
        self.force_full_restore_aabb = false;
        self.contacts_dirty = true;
    }

    /// Update a bound terrain entity's world transform in O(1) (called on Edit-mode Transform edits!).
    pub fn update_terrain_transform(&mut self, entity_id: u64, model: Mat4) {
        if entity_id == 0 || self.terrain_count == 0 {
            return;
        }
        let m = if model.is_finite() { model } else { Mat4::IDENTITY };
        let inv = if m.determinant().abs() > 1e-8 {
            m.inverse()
        } else {
            Mat4::IDENTITY
        };
        let m_arr = m.to_cols_array_2d();
        let inv_arr = inv.to_cols_array_2d();
        for i in 0..(self.terrain_count as usize) {
            if self.terrain_entity_ids[i] == entity_id {
                if self.terrains[i].model != m_arr {
                    self.terrains[i].model = m_arr;
                    self.terrains[i].inv_model = inv_arr;
                    self.force_full_restore_aabb = true;
                    self.contacts_dirty = true;
                }
            }
        }
    }

    /// Update active Play-mode trail contacts (capped to `MAX_GPU_TRAIL_CONTACTS = 64`).
    pub fn set_contacts(&mut self, contacts: &[TrailContactGpu]) {
        let take = contacts.len().min(MAX_GPU_TRAIL_CONTACTS);
        let new_slice = &contacts[..take];
        let changed = self.contacts_cpu.len() != take
            || self
                .contacts_cpu
                .iter()
                .zip(new_slice.iter())
                .any(|(a, b)| {
                    bytemuck::bytes_of(a) != bytemuck::bytes_of(b)
                });
        if changed {
            self.contacts_cpu.clear();
            self.contacts_cpu.extend_from_slice(new_slice);
            self.contacts_dirty = true;
        }
    }

    pub fn mark_dirty(&mut self) {
        self.contacts_dirty = true;
    }

    fn ensure_bind_group(&mut self, device: &wgpu::Device, pool: &GpuSplatPool) {
        if self.bg.is_some() && self.bound_pool_gen == pool.generation {
            return;
        }
        self.bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_terrain_trails_bg"),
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
                    resource: pool.live_splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.contacts_buf.as_entire_binding(),
                },
            ],
        }));
        self.bound_pool_gen = pool.generation;
    }

    /// Encode `cs_terrain_trails` compute pass if contacts are active (or just cleared to restore rest).
    pub fn encode_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &GpuSplatPool,
    ) -> bool {
        if self.total_trail_splats == 0 || !pool.use_live {
            return false;
        }
        if !self.contacts_dirty
            && self.contacts_cpu.is_empty()
            && !self.had_active_contacts_last_dispatch
        {
            return false;
        }
        if !self.contacts_dirty && self.bound_pool_gen == pool.generation {
            return false;
        }

        self.ensure_bind_group(device, pool);
        let nc = self.contacts_cpu.len().min(MAX_GPU_TRAIL_CONTACTS);
        if nc > 0 {
            queue.write_buffer(&self.contacts_buf, 0, bytemuck::cast_slice(&self.contacts_cpu[..nc]));
        }

        // Compute tight world XZ AABB across all active contacts (unioned with previous dispatch's AABB
        // so faded/moved trails restore cleanly to rest_splats while untouched splats reject in 1 branch!).
        let max_ripple_speed = self.terrains[..(self.terrain_count as usize).min(MAX_GPU_TRAIL_TERRAINS)]
            .iter()
            .map(|t| t.params[0].max(0.1))
            .fold(0.1f32, f32::max);
        let mut cur_min_x = f32::INFINITY;
        let mut cur_min_z = f32::INFINITY;
        let mut cur_max_x = f32::NEG_INFINITY;
        let mut cur_max_z = f32::NEG_INFINITY;
        let mut has_cur_aabb = false;
        for c in &self.contacts_cpu[..nc] {
            let cx = c.pos_rad_str[0];
            let cz = c.pos_rad_str[1];
            let rad = c.pos_rad_str[2].max(0.05);
            let strength = c.pos_rad_str[3].max(0.0);
            let age = c.age_dur_chan[0].max(0.0);
            let dur = c.age_dur_chan[1].max(0.05);
            if !cx.is_finite() || !cz.is_finite() || age >= dur || strength <= 1e-4 {
                continue;
            }
            let chan = (c.age_dur_chan[2] + 0.5) as u32;
            let r_bound = match chan {
                0 => rad,
                1 => rad * 1.25,
                2 => {
                    let ring_r = rad * 0.35 + age * max_ripple_speed;
                    let band_w = (rad * 0.42).max(0.14);
                    ring_r + band_w * 2.5
                }
                _ => rad * 1.25,
            } + 0.05;
            cur_min_x = cur_min_x.min(cx - r_bound);
            cur_min_z = cur_min_z.min(cz - r_bound);
            cur_max_x = cur_max_x.max(cx + r_bound);
            cur_max_z = cur_max_z.max(cz + r_bound);
            has_cur_aabb = true;
        }

        let active_aabb_xz = if self.force_full_restore_aabb {
            [-1e9, -1e9, 1e9, 1e9]
        } else if has_cur_aabb && self.has_prev_aabb {
            [
                cur_min_x.min(self.prev_active_aabb_xz[0]),
                cur_min_z.min(self.prev_active_aabb_xz[1]),
                cur_max_x.max(self.prev_active_aabb_xz[2]),
                cur_max_z.max(self.prev_active_aabb_xz[3]),
            ]
        } else if has_cur_aabb {
            [cur_min_x, cur_min_z, cur_max_x, cur_max_z]
        } else if self.has_prev_aabb {
            self.prev_active_aabb_xz
        } else {
            [-1e9, -1e9, 1e9, 1e9]
        };

        let u = TrailPassUniform {
            counts: [self.total_trail_splats, nc as u32, self.terrain_count, 0],
            active_aabb_xz,
            terrains: self.terrains,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        let wg = self.total_trail_splats.div_ceil(64);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_terrain_trails_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, self.bg.as_ref().unwrap(), &[]);
            cpass.dispatch_workgroups(wg, 1, 1);
        }

        self.contacts_dirty = false;
        self.had_active_contacts_last_dispatch = nc > 0;
        self.force_full_restore_aabb = false;
        if has_cur_aabb {
            self.prev_active_aabb_xz = [cur_min_x, cur_min_z, cur_max_x, cur_max_z];
            self.has_prev_aabb = true;
        } else {
            self.has_prev_aabb = false;
        }
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::GpuContext;
    use engine_core::render_settings::{AnimMode, FootprintShape};
    use engine_splat::types::{GpuInstance, SplatGpu, unpack_rgb_ramp};
    use glam::Vec3;

    #[test]
    fn gpu_terrain_trails_applies_print_press_ripple_and_preserves_untagged_splats() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let make_splat = |pos: Vec3, col: [u8; 3]| {
            SplatGpu::new(
                pos,
                1.0,
                [0.02, 0.0, 0.0, 0.02, 0.0, 0.02],
                col,
                1,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )
        };
        // 0 = Footprint ground, 1 = Grass tuft, 2 = Water surface, 3 = Non-terrain prop (must stay untouched!)
        let splats = vec![
            make_splat(Vec3::new(0.0, 1.0, 0.0), [200, 200, 200]),
            make_splat(Vec3::new(0.2, 1.0, 0.0), [80, 200, 80]),
            make_splat(Vec3::new(2.0, 0.0, 0.0), [60, 140, 210]),
            make_splat(Vec3::new(0.0, 1.0, 0.0), [250, 100, 50]),
        ];

        let mut pool = GpuSplatPool::new(&gpu.device, 16);
        pool.upload_rest_instanced(
            &gpu.device,
            &gpu.queue,
            &splats,
            &[0, 0, 0, 0],
            &[GpuInstance::identity_live(1)],
        );
        pool.set_use_live(true);

        let mut trails = GpuTerrainTrails::new(&gpu.device);
        let meta = vec![
            TrailSplatMetaGpu { splat_idx: 0, reaction: 1, is_world_space: 1, terrain_slot: 0 },
            TrailSplatMetaGpu { splat_idx: 1, reaction: 2, is_world_space: 1, terrain_slot: 0 },
            TrailSplatMetaGpu { splat_idx: 2, reaction: 3, is_world_space: 1, terrain_slot: 0 },
        ];
        trails.upload_bindings(&gpu.device, &meta, Mat4::IDENTITY, 1.5, 0.08, 0.25);
        trails.set_contacts(&[
            TrailContactGpu {
                pos_rad_str: [0.0, 0.0, 0.5, 1.0],
                age_dur_chan: [0.0, 4.0, 0.0, 0.0], // Print
            },
            TrailContactGpu {
                pos_rad_str: [0.0, 0.0, 0.6, 1.0],
                age_dur_chan: [0.0, 4.0, 1.0, 0.0], // Press
            },
            TrailContactGpu {
                pos_rad_str: [2.0, 0.0, 0.5, 1.0],
                age_dur_chan: [0.0, 4.0, 2.0, 0.0], // Ripple centered right on splat 2!
            },
        ]);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut enc);
        assert!(trails.encode_pass(&gpu.device, &gpu.queue, &mut enc, &pool));

        // Read back live_splats_buf[0..4]
        let byte_len = (4 * std::mem::size_of::<SplatGpu>()) as u64;
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trails_readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &staging, 0, byte_len);
        gpu.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let out: &[SplatGpu] = bytemuck::cast_slice(&data);

        // 0: Print must depress Y and darken RGB
        assert!(out[0].pos_density[1] < 0.95, "Print must depress Y, got {}", out[0].pos_density[1]);
        let (rgb0, _) = unpack_rgb_ramp(out[0].cov0_color[3]);
        assert!(rgb0[0] < 180, "Print must darken RGB, got {rgb0:?}");

        // 1: Press must push X radially outward from contact at (0,0)
        assert!(out[1].pos_density[0] > 0.25, "Press must displace grass radially outward, got {}", out[1].pos_density[0]);

        // 2: Ripple must displace water Y or brighten foam crest
        let (rgb2, _) = unpack_rgb_ramp(out[2].cov0_color[3]);
        assert!(
            (out[2].pos_density[1] - 0.0).abs() > 1e-3 || rgb2[0] > 65,
            "Ripple must affect water splat: y={}, rgb={rgb2:?}",
            out[2].pos_density[1]
        );

        // 3: Non-terrain prop must remain bit-exact!
        assert_eq!(out[3].pos_density, splats[3].pos_density);
        assert_eq!(out[3].cov0_color, splats[3].cov0_color);
    }

    #[test]
    fn gpu_terrain_trails_local_space_rotated_and_scaled_inverse_transforms_delta() {
        let gpu = match GpuContext::new_headless() {
            Ok(g) => g,
            Err(_) => return,
        };
        let make_splat = |pos: Vec3| {
            SplatGpu::new(
                pos,
                1.0,
                [0.02, 0.0, 0.0, 0.02, 0.0, 0.02],
                [120, 200, 90],
                1,
                1,
                FootprintShape::HardDisc,
                0,
                Vec3::Y,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            )
        };
        // Terrain rotated +90 deg around Y and scaled 2x: local (0.1, 0, 0) -> world (0, 0, -0.2)
        let model = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.0),
            glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec3::ZERO,
        );
        let splats = vec![make_splat(Vec3::new(0.1, 0.0, 0.0))];
        let mut pool = GpuSplatPool::new(&gpu.device, 8);
        pool.upload_rest_instanced(
            &gpu.device,
            &gpu.queue,
            &splats,
            &[0],
            &[GpuInstance::from_transform(1, model, true)],
        );
        pool.set_use_live(true);

        let mut trails = GpuTerrainTrails::new(&gpu.device);
        let meta = vec![TrailSplatMetaGpu {
            splat_idx: 0,
            reaction: 2, // PressGrass
            is_world_space: 0,
            terrain_slot: 0,
        }];
        trails.upload_bindings(&gpu.device, &meta, model, 1.5, 0.08, 0.4);
        // Contact at world (0, 0): world_pos = (0, 0, -0.2) -> radial world push along -Z!
        // Transformed back into local space via inv_model (rot -90 deg Y, scale 0.5): -Z_world -> +X_local!
        trails.set_contacts(&[TrailContactGpu {
            pos_rad_str: [0.0, 0.0, 1.0, 1.0],
            age_dur_chan: [0.0, 4.0, 1.0, 0.0], // Press
        }]);

        let mut enc = gpu.device.create_command_encoder(&Default::default());
        pool.copy_rest_to_live(&mut enc);
        assert!(trails.encode_pass(&gpu.device, &gpu.queue, &mut enc, &pool));

        let byte_len = std::mem::size_of::<SplatGpu>() as u64;
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trails_rot_rb"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&pool.live_splats_buf, 0, &staging, 0, byte_len);
        gpu.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let out: &[SplatGpu] = bytemuck::cast_slice(&data);

        let displaced_world = model.transform_point3(out[0].position());
        assert!(
            displaced_world.z < -0.35 && displaced_world.x.abs() < 0.05,
            "Rotated+scaled Press must displace radially along -Z in world space, got world={displaced_world:?}, local={:?}",
            out[0].position()
        );
    }
}
