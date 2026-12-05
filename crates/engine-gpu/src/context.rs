use std::sync::Arc;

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
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No suitable WebGPU adapter found".to_string())?;

        log::info!("Headless GPU adapter: {:?}", adapter.get_info());
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("splax_headless_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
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

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| {
                "No suitable WebGPU adapter found (ensure WebGPU is enabled in your browser/GPU driver)"
                    .to_string()
            })?;

        log::info!("Windowed GPU adapter: {:?}", adapter.get_info());
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("splax_windowed_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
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
