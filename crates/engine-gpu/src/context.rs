use std::sync::Arc;

/// The iOS Simulator Metal profile rejects INDIRECT even on buffers that
/// are only bound as storage. Physical iOS devices keep the GPU-driven path.
pub const INDIRECT_USAGE: wgpu::BufferUsages = if cfg!(all(target_os = "ios", target_abi = "sim")) {
    wgpu::BufferUsages::empty()
} else {
    wgpu::BufferUsages::INDIRECT
};

/// Shared WebGPU device & queue wrapper supporting headless (CLI / tests),
/// desktop windowed (Studio / Player), mobile (Android Vulkan / iOS Metal),
/// and browser WebGPU (`wasm32-unknown-unknown` via `new_windowed_async`).
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Negotiate up to 1 GiB storage/buffer limits when the adapter supports it, while keeping
    /// shader stage binding counts at WebGPU Core defaults and safely clamping every limit to
    /// `adapter.limits()` so constrained Mobile Vulkan / iOS Simulator / SwiftShader adapters
    /// never fail `request_device`.
    fn preferred_device_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
        const TARGET_STORAGE_BINDING_BYTES: u32 = 1024 * 1024 * 1024;
        const TARGET_BUFFER_BYTES: u64 = 1024 * 1024 * 1024;

        let supported = adapter.limits();
        let mut limits = wgpu::Limits::default()
            .using_resolution(supported.clone())
            .using_alignment(supported.clone());
        limits.max_storage_buffer_binding_size =
            TARGET_STORAGE_BINDING_BYTES.min(supported.max_storage_buffer_binding_size);
        limits.max_buffer_size = TARGET_BUFFER_BYTES.min(supported.max_buffer_size);
        limits.max_uniform_buffer_binding_size = limits
            .max_uniform_buffer_binding_size
            .min(supported.max_uniform_buffer_binding_size);
        limits.max_storage_buffers_per_shader_stage = limits
            .max_storage_buffers_per_shader_stage
            .min(supported.max_storage_buffers_per_shader_stage);
        limits.max_sampled_textures_per_shader_stage = limits
            .max_sampled_textures_per_shader_stage
            .min(supported.max_sampled_textures_per_shader_stage);
        limits.max_samplers_per_shader_stage = limits
            .max_samplers_per_shader_stage
            .min(supported.max_samplers_per_shader_stage);
        limits.max_storage_textures_per_shader_stage = limits
            .max_storage_textures_per_shader_stage
            .min(supported.max_storage_textures_per_shader_stage);
        limits.max_compute_invocations_per_workgroup = limits
            .max_compute_invocations_per_workgroup
            .min(supported.max_compute_invocations_per_workgroup);
        limits.max_compute_workgroup_size_x = limits
            .max_compute_workgroup_size_x
            .min(supported.max_compute_workgroup_size_x);
        limits.max_compute_workgroup_size_y = limits
            .max_compute_workgroup_size_y
            .min(supported.max_compute_workgroup_size_y);
        limits.max_compute_workgroup_size_z = limits
            .max_compute_workgroup_size_z
            .min(supported.max_compute_workgroup_size_z);
        limits.max_compute_workgroups_per_dimension = limits
            .max_compute_workgroups_per_dimension
            .min(supported.max_compute_workgroups_per_dimension);
        limits.max_compute_workgroup_storage_size = limits
            .max_compute_workgroup_storage_size
            .min(supported.max_compute_workgroup_storage_size);
        limits.max_color_attachments = limits
            .max_color_attachments
            .min(supported.max_color_attachments);
        limits.max_color_attachment_bytes_per_sample = limits
            .max_color_attachment_bytes_per_sample
            .min(supported.max_color_attachment_bytes_per_sample);
        limits
    }

    async fn request_adapter_with_fallback(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Option<wgpu::Adapter> {
        if let Some(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface,
                force_fallback_adapter: false,
            })
            .await
        {
            return Some(adapter);
        }
        log::warn!("Primary GPU adapter unavailable; retrying with software fallback adapter...");
        instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface,
                force_fallback_adapter: true,
            })
            .await
    }

    fn create_instance() -> wgpu::Instance {
        #[cfg(target_arch = "wasm32")]
        {
            wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::BROWSER_WEBGPU,
                ..Default::default()
            })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            wgpu::Instance::default()
        }
    }

    /// Async headless WebGPU adapter & device initialization (portable across native & Web).
    pub async fn new_headless_async() -> Result<Self, String> {
        let instance = Self::create_instance();
        let adapter = Self::request_adapter_with_fallback(&instance, None)
            .await
            .ok_or_else(|| "No suitable WebGPU adapter found".to_string())?;

        log::info!("Headless GPU adapter: {:?}", adapter.get_info());
        let required_limits = Self::preferred_device_limits(&adapter);
        log::info!(
            "Negotiated GPU limits: max_storage_buffer_binding_size={} MiB, max_buffer_size={} MiB",
            required_limits.max_storage_buffer_binding_size / (1024 * 1024),
            required_limits.max_buffer_size / (1024 * 1024),
        );
        let mut required_features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("splax_headless_device"),
                    required_features,
                    required_limits,
                    memory_hints: Default::default(),
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }

    /// Synchronous headless wrapper for native CLI & test callers.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_headless() -> Result<Self, String> {
        pollster::block_on(Self::new_headless_async())
    }

    /// Async windowed WebGPU initialization (required on `wasm32` WebGPU and usable on native/mobile).
    pub async fn new_windowed_async<W>(
        window: Arc<W>,
        width: u32,
        height: u32,
    ) -> Result<(Self, wgpu::Surface<'static>, wgpu::SurfaceConfiguration), String>
    where
        W: wgpu::WindowHandle + 'static,
    {
        let instance = Self::create_instance();
        let surface = instance
            .create_surface(window)
            .map_err(|e| format!("create_surface failed: {e}"))?;

        let adapter = Self::request_adapter_with_fallback(&instance, Some(&surface))
            .await
            .ok_or_else(|| {
                "No suitable WebGPU adapter found (ensure WebGPU is enabled in your browser/GPU driver)"
                    .to_string()
            })?;

        log::info!("Windowed GPU adapter: {:?}", adapter.get_info());
        let required_limits = Self::preferred_device_limits(&adapter);
        log::info!(
            "Negotiated GPU limits: max_storage_buffer_binding_size={} MiB, max_buffer_size={} MiB",
            required_limits.max_storage_buffer_binding_size / (1024 * 1024),
            required_limits.max_buffer_size / (1024 * 1024),
        );
        let mut required_features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("splax_windowed_device"),
                    required_features,
                    required_limits,
                    memory_hints: Default::default(),
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "Surface reports zero supported texture formats".to_string())?;
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            caps.present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo)
        };
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        Ok((
            Self {
                instance,
                adapter,
                device,
                queue,
            },
            surface,
            config,
        ))
    }

    /// Synchronous windowed wrapper for native desktop & mobile hosts.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_windowed<W>(
        window: Arc<W>,
        width: u32,
        height: u32,
    ) -> Result<(Self, wgpu::Surface<'static>, wgpu::SurfaceConfiguration), String>
    where
        W: wgpu::WindowHandle + 'static,
    {
        pollster::block_on(Self::new_windowed_async(window, width, height))
    }

    /// Re-create and configure a surface on mobile `Event::Resumed` without tearing down the GPU device.
    pub fn recreate_surface<W>(
        &self,
        window: Arc<W>,
        width: u32,
        height: u32,
    ) -> Result<(wgpu::Surface<'static>, wgpu::SurfaceConfiguration), String>
    where
        W: wgpu::WindowHandle + 'static,
    {
        let surface = self
            .instance
            .create_surface(window)
            .map_err(|e| format!("recreate_surface failed: {e}"))?;
        let caps = surface.get_capabilities(&self.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "Surface reports zero supported texture formats".to_string())?;
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            caps.present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo)
        };
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&self.device, &config);
        Ok((surface, config))
    }
}
