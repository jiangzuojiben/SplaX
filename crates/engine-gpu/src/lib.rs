pub mod chemistry_surface;
pub mod context;
pub mod semantic_motion;
pub mod skinning;
pub mod splat_pool;
pub mod terrain_trails;
pub mod vfx_gpu;
pub mod wind_field;
pub mod wind_foliage;

/// Pluggable pre-projection GPU compute pass trait (enables domain plugins to register
/// custom WGSL compute passes operating on `GpuSplatPool` without hardcoding into `EngineHost`).
pub trait PreRenderComputePass: Send + Sync {
    fn name(&self) -> &'static str;
    fn is_active(&self) -> bool;
    fn dispatch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &splat_pool::GpuSplatPool,
    );
}
