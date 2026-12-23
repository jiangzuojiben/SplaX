/// Format definitions for the 7-RT Hybrid Material-ID Virtual G-Buffer.
///
/// Exact WebGPU (`wgpu 24` `Limits::default()` + `Features::empty()`) color-attachment byte budget:
/// - RT0 `gbuf_albedo`:   `Rgba16Float` (8B, align 2, offset 0  -> 8)  [ALPHA_BLENDING]
/// - RT1 `gbuf_normal`:   `Rg16Float`   (4B, align 2, offset 8  -> 12) [Octahedral WorldNormal]
/// - RT2 `gbuf_depth`:    `R32Float`    (4B, align 4, offset 12 -> 16) [Linear view depth `-view_pos.z`]
/// - RT3 `gbuf_pbr`:      `Rgba8Uint`   (4B, align 1, offset 16 -> 20) [rough, metal, ao, model:4|ramp:4]
/// - RT4 `gbuf_mat_kind`: `Rg16Uint`    (4B, align 2, offset 20 -> 24) [material_id, outline_group_id]
/// - RT5 `gbuf_instance`: `R32Uint`     (4B, align 4, offset 24 -> 28) [instance_idx + 1]
/// - RT6 `gbuf_velocity`: `Rg16Float`   (4B, align 2, offset 28 -> 32) [Screen-space motion vector]
/// Total: 7 attachments (<= 8), EXACT 32 bytes/sample (<= 32).
pub struct VirtualTargets;

impl VirtualTargets {
    /// Separate visibility pass: projected ID + two half-float oct coordinates.
    pub const VISIBILITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
    pub const GBUF_ALBEDO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
    pub const GBUF_NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
    pub const GBUF_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
    pub const GBUF_PBR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Uint;
    pub const GBUF_MAT_KIND_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Uint;
    pub const GBUF_INSTANCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
    pub const GBUF_VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
    pub const SCENE_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
}
