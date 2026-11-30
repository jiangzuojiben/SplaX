/// Offscreen low-resolution virtual pixel canvas MRT targets.
/// - RT0: Rgba16Float (accumulated color + alpha, blendable)
/// - RT1: Rgba16Float (world normal xyz + semantic kind_id, replace)
/// - RT2: Rg32Float   (linear depth + material ramp_id, replace)
pub struct VirtualTargets {
    pub width: u32,
    pub height: u32,
    pub _color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub _normal_kind_tex: wgpu::Texture,
    pub normal_kind_view: wgpu::TextureView,
    pub _depth_ramp_tex: wgpu::Texture,
    pub depth_ramp_view: wgpu::TextureView,
}

impl VirtualTargets {
    pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
    pub const NORMAL_KIND_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
    pub const DEPTH_RAMP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let w = width.max(16);
        let h = height.max(16);
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

        let make_tex = |label: &str, format: wgpu::TextureFormat| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };

        let (color_tex, color_view) = make_tex("rt_color", Self::COLOR_FORMAT);
        let (normal_kind_tex, normal_kind_view) =
            make_tex("rt_normal_kind", Self::NORMAL_KIND_FORMAT);
        let (depth_ramp_tex, depth_ramp_view) = make_tex("rt_depth_ramp", Self::DEPTH_RAMP_FORMAT);

        Self {
            width: w,
            height: h,
            _color_tex: color_tex,
            color_view,
            _normal_kind_tex: normal_kind_tex,
            normal_kind_view,
            _depth_ramp_tex: depth_ramp_tex,
            depth_ramp_view,
        }
    }
}
