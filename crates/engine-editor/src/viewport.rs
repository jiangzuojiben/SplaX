/// Offscreen sRGB render target displayed inside a docked `egui_dock` Viewport / RunTime pane
/// with `FilterMode::Nearest` so pixel-art splats remain 100% razor-sharp.
pub struct EditorViewport {
    pub width: u32,
    pub height: u32,
    /// Monotonically incremented whenever the backing `wgpu::Texture` is recreated on resize
    /// so per-viewport `BindGroupCache` keys never alias a recycled physical allocation.
    pub generation: u64,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub texture_id: egui::TextureId,
}

impl EditorViewport {
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

    pub fn new(
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) -> Self {
        let w = width.max(64);
        let h = height.max(64);
        let (texture, view) = create_viewport_tex(device, w, h);
        let texture_id =
            egui_renderer.register_native_texture(device, &view, wgpu::FilterMode::Nearest);
        Self {
            width: w,
            height: h,
            generation: 1,
            texture,
            view,
            texture_id,
        }
    }

    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) {
        let w = width.max(64);
        let h = height.max(64);
        if w == self.width && h == self.height {
            return;
        }
        let (texture, view) = create_viewport_tex(device, w, h);
        egui_renderer.update_egui_texture_from_wgpu_texture(
            device,
            &view,
            wgpu::FilterMode::Nearest,
            self.texture_id,
        );
        self.width = w;
        self.height = h;
        self.generation = self.generation.wrapping_add(1).max(1);
        self.texture = texture;
        self.view = view;
    }
}

fn create_viewport_tex(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("editor_viewport_tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: EditorViewport::FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}
