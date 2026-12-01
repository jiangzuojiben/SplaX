//! Phase 5 Real-Time GPU 3D Fluid/Smoke Simulation & MLS-MPM Particle Volume Injection.
//! Packs up to `MAX_SIM_SLOTS = 4` independent `32^3` simulation domains into a stacked
//! `32 x 32 x 128` `Rgba16Float` ping-pong 3D atlas (zero extra texture bindings!).

use bytemuck::{Pod, Zeroable};

pub const MAX_SIM_SLOTS: usize = 4;
pub const SIM_GRID_DIM: u32 = 32;
pub const SIM_ATLAS_DEPTH: u32 = SIM_GRID_DIM * (MAX_SIM_SLOTS as u32); // 128
pub const MAX_SIM_FORCES: usize = 16;

pub const SIM_SLOT_INACTIVE: u32 = 0;
pub const SIM_SLOT_FLUID: u32 = 1;
pub const SIM_SLOT_MPM_INJECT: u32 = 2;

/// CPU-collected force field or gameplay impulse coupled into GPU fluid simulation.
#[derive(Clone, Copy, Debug)]
pub struct SceneVolumeForce {
    pub position: [f32; 3],
    pub radius: f32,
    pub direction: [f32; 3],
    pub strength: f32,
    /// `0 = Wind (directional)`, `1 = Radial`, `2 = Vortex`, `3 = One-Shot Impulse`.
    pub kind: u32,
}

/// 160-byte per-slot GPU simulation parameters (10 x vec4, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FluidSimSlotGpu {
    pub local_to_world: [[f32; 4]; 4],
    pub world_to_local: [[f32; 4]; 4],
    /// `x = dt`, `y = buoyancy`, `z = vorticity`, `w = dissipation`.
    pub params_a: [f32; 4],
    /// `x = fuel_rate`, `y = emitter_radius`, `z = mpm_splat_radius`, `w = mpm_inject_density`.
    pub params_b: [f32; 4],
    /// `x = slot_idx`, `y = mode (0=off, 1=fluid, 2=mpm_inject)`, `z = force_count`, `w = step_counter`.
    pub meta: [u32; 4],
}

/// 48-byte GPU force field / impulse descriptor (3 x vec4, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FluidForceGpu {
    pub pos_radius: [f32; 4],
    pub dir_strength: [f32; 4],
    pub kind_pad: [u32; 4],
}

impl From<SceneVolumeForce> for FluidForceGpu {
    fn from(f: SceneVolumeForce) -> Self {
        Self {
            pos_radius: [f.position[0], f.position[1], f.position[2], f.radius.max(0.1)],
            dir_strength: [f.direction[0], f.direction[1], f.direction[2], f.strength],
            kind_pad: [f.kind, 0, 0, 0],
        }
    }
}

/// Persistent GPU 3D ping-pong atlas (`32 x 32 x 128` `Rgba16Float`) backing up to 4 live FluidSim / MpmInject volumes.
pub struct DynamicVolumePool {
    _vel_a: wgpu::Texture,
    pub vel_a_view: wgpu::TextureView,
    _vel_b: wgpu::Texture,
    pub vel_b_view: wgpu::TextureView,

    _scalar_a: wgpu::Texture,
    pub scalar_a_view: wgpu::TextureView,
    _scalar_b: wgpu::Texture,
    pub scalar_b_view: wgpu::TextureView,

    pub slots_buf: wgpu::Buffer,
    pub forces_buf: wgpu::Buffer,
    /// Fixed-point `u32` density accumulator (`32 * 32 * 128` words) for atomic MLS-MPM particle splatting.
    pub mpm_accum_buf: wgpu::Buffer,
}

impl DynamicVolumePool {
    pub fn new(device: &wgpu::Device) -> Self {
        let make_3d = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: SIM_GRID_DIM,
                    height: SIM_GRID_DIM,
                    depth_or_array_layers: SIM_ATLAS_DEPTH,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (vel_a, vel_a_view) = make_3d("smolder_sim_vel_a");
        let (vel_b, vel_b_view) = make_3d("smolder_sim_vel_b");
        let (scalar_a, scalar_a_view) = make_3d("smolder_sim_scalar_a");
        let (scalar_b, scalar_b_view) = make_3d("smolder_sim_scalar_b");

        let slots_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smolder_sim_slots_buf"),
            size: (MAX_SIM_SLOTS * std::mem::size_of::<FluidSimSlotGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let forces_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smolder_sim_forces_buf"),
            size: (MAX_SIM_FORCES * std::mem::size_of::<FluidForceGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mpm_accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smolder_sim_mpm_accum_buf"),
            size: (SIM_GRID_DIM * SIM_GRID_DIM * SIM_ATLAS_DEPTH * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            _vel_a: vel_a,
            vel_a_view,
            _vel_b: vel_b,
            vel_b_view,
            _scalar_a: scalar_a,
            scalar_a_view,
            _scalar_b: scalar_b,
            scalar_b_view,
            slots_buf,
            forces_buf,
            mpm_accum_buf,
        }
    }

    pub fn upload_state(
        &self,
        queue: &wgpu::Queue,
        slots: &[FluidSimSlotGpu; MAX_SIM_SLOTS],
        forces: &[FluidForceGpu],
    ) {
        queue.write_buffer(&self.slots_buf, 0, bytemuck::cast_slice(slots));
        let mut padded_forces = [FluidForceGpu::zeroed(); MAX_SIM_FORCES];
        let nf = forces.len().min(MAX_SIM_FORCES);
        padded_forces[..nf].copy_from_slice(&forces[..nf]);
        queue.write_buffer(&self.forces_buf, 0, bytemuck::cast_slice(&padded_forces));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_fluid_sim_structs_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<FluidSimSlotGpu>(), 176);
        assert_eq!(std::mem::size_of::<FluidForceGpu>(), 48);
    }
}
