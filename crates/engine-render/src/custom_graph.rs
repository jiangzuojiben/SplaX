use crate::dynamic_textures::{DynamicTexturePool, dynamic_format_to_wgpu};
use crate::graph::{
    ExternalTexture, LayoutKey, PhysicalBindingKey, PhysicalId, RenderGraphBuilder, RgBufferId,
    RgPassFlags, RgTextureDesc, RgTextureId,
};
use crate::targets::VirtualTargets;
use crate::viewport_state::ViewportId;
use bytemuck::{Pod, Zeroable};
use engine_render_config::render_ext::{
    CustomBindingRef, CustomBufKind, CustomPassKind, CustomRenderGraphSpec, CustomRenderHook,
    CustomTexSize, CustomWorkgroupMode,
};
use glam::Mat4;
use std::collections::{HashMap, HashSet};

pub const SPLAX_COMMON_WGSL: &str = r#"
struct CustomFrameUniform {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    params: vec4<f32>,        // x=time, y=dt, z=virtual_w, w=virtual_h
    output_params: vec4<f32>, // x=output_w, y=output_h, z=pixel_scale, w=frame_index
};

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

fn oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0)
    );
}

fn encode_octahedral_normal(n_in: vec3<f32>) -> vec2<f32> {
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_in), dot(n_in, n_in) > 1e-6);
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z <= 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return p;
}

fn decode_octahedral_normal(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let folded = (vec2<f32>(1.0) - abs(v.yx)) * oct_sign_not_zero(v.xy);
        v.x = folded.x;
        v.y = folded.y;
    }
    return normalize(v);
}

fn bayer4x4(p: vec2<u32>) -> f32 {
    let idx = (p.y & 3u) * 4u + (p.x & 3u);
    let m = array<f32, 16>(
        0.0,  8.0,  2.0, 10.0,
        12.0, 4.0, 14.0,  6.0,
        3.0, 11.0,  1.0,  9.0,
        15.0, 7.0, 13.0,  5.0
    );
    return (m[idx] + 0.5) / 16.0;
}

fn mixbox_rgb_to_ks(c: vec3<f32>) -> vec3<f32> {
    let r = clamp(c, vec3<f32>(0.002), vec3<f32>(0.998));
    return ((vec3<f32>(1.0) - r) * (vec3<f32>(1.0) - r)) / (2.0 * r);
}

fn mixbox_ks_to_rgb(ks: vec3<f32>) -> vec3<f32> {
    let k = max(ks, vec3<f32>(0.0));
    return clamp(vec3<f32>(1.0) + k - sqrt(k * k + 2.0 * k), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Kubelka-Munk / subtractive pigment mixing (blue + yellow -> vibrant natural green).
fn mixbox_lerp(a: vec3<f32>, b: vec3<f32>, t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let ks = mix(mixbox_rgb_to_ks(a), mixbox_rgb_to_ks(b), t);
    let km = mixbox_ks_to_rgb(ks);
    let lin = mix(a, b, t);
    return mix(lin, km, 0.78);
}
"#;

const DEFAULT_FULLSCREEN_VS_WGSL: &str = r#"
@vertex
fn vs_splax_fullscreen(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    let p = pos[vid];
    return vec4<f32>(p, 0.0, 1.0);
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct CustomFrameUniformGpu {
    pub view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub params: [f32; 4],
    pub output_params: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct CustomShaderInfo {
    pub expanded_wgsl: String,
    pub vertex_entry: Option<String>,
    pub entry_points: Vec<(String, naga::ShaderStage, [u32; 3])>,
    pub storage_binding_count: usize,
}

pub fn expand_custom_wgsl_includes(source: &str) -> String {
    let mut out = String::with_capacity(source.len() + SPLAX_COMMON_WGSL.len());
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed == "#include \"splax/common.wgsl\"" || trimmed == "#include 'splax/common.wgsl'"
        {
            out.push_str(SPLAX_COMMON_WGSL);
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub fn validate_custom_wgsl(source: &str) -> Result<CustomShaderInfo, String> {
    let mut expanded = expand_custom_wgsl_includes(source);
    let parsed = naga::front::wgsl::parse_str(&expanded)
        .map_err(|e| format!("WGSL parse error:\n{}", e.emit_to_string(&expanded)))?;

    let has_vertex = parsed
        .entry_points
        .iter()
        .any(|ep| ep.stage == naga::ShaderStage::Vertex);
    if !has_vertex
        && parsed
            .entry_points
            .iter()
            .any(|ep| ep.stage == naga::ShaderStage::Fragment)
    {
        expanded.push('\n');
        expanded.push_str(DEFAULT_FULLSCREEN_VS_WGSL);
    }

    let module = naga::front::wgsl::parse_str(&expanded)
        .map_err(|e| format!("WGSL parse error:\n{}", e.emit_to_string(&expanded)))?;

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("WGSL WebGPU validation error:\n{}", e.emit_to_string(&expanded)))?;

    let mut storage_count = 0usize;
    for (_, var) in module.global_variables.iter() {
        if matches!(var.space, naga::AddressSpace::Storage { .. }) {
            storage_count += 1;
        }
    }
    if storage_count > 8 {
        return Err(format!(
            "WGSL uses {storage_count} storage buffers, exceeding WebGPU Core limit of 8 per stage"
        ));
    }

    let mut vertex_entry = None;
    let mut entry_points = Vec::new();
    for ep in &module.entry_points {
        if ep.stage == naga::ShaderStage::Vertex && vertex_entry.is_none() {
            vertex_entry = Some(ep.name.clone());
        }
        if ep.stage == naga::ShaderStage::Compute {
            let wg = ep.workgroup_size;
            let total = (wg[0] as u64) * (wg[1] as u64) * (wg[2] as u64);
            if total > 256 || wg[0] > 256 || wg[1] > 256 || wg[2] > 64 {
                return Err(format!(
                    "Compute entry '{}' workgroup_size {:?} exceeds WebGPU Core limit (<=256 invocations)",
                    ep.name, wg
                ));
            }
        }
        entry_points.push((ep.name.clone(), ep.stage, ep.workgroup_size));
    }

    Ok(CustomShaderInfo {
        expanded_wgsl: expanded,
        vertex_entry,
        entry_points,
        storage_binding_count: storage_count,
    })
}

fn resolve_tex_dims(size: CustomTexSize, vw: u32, vh: u32, ow: u32, oh: u32) -> (u32, u32) {
    match size {
        CustomTexSize::Virtual => (vw.max(1), vh.max(1)),
        CustomTexSize::VirtualDiv(d) => {
            let d = d.max(1);
            (vw.div_ceil(d).max(1), vh.div_ceil(d).max(1))
        }
        CustomTexSize::Output => (ow.max(1), oh.max(1)),
        CustomTexSize::Fixed(w, h) => (w.clamp(1, 4096), h.clamp(1, 4096)),
    }
}

fn engine_tex_sample_type(name: &str) -> wgpu::TextureSampleType {
    match name {
        "gbuf_depth" => wgpu::TextureSampleType::Float { filterable: false },
        "gbuf_pbr" | "gbuf_mat_kind" | "gbuf_instance" => wgpu::TextureSampleType::Uint,
        _ => wgpu::TextureSampleType::Float { filterable: true },
    }
}

struct PersistentTexPair {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    flip: bool,
    _tex_a: wgpu::Texture,
    view_a: wgpu::TextureView,
    id_a: PhysicalId,
    _tex_b: wgpu::Texture,
    view_b: wgpu::TextureView,
    id_b: PhysicalId,
    tex_gen: u64,
}

impl PersistentTexPair {
    fn create(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Self {
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT;
        if matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba16Float
                | wgpu::TextureFormat::R32Float
        ) {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let make = |suffix: &str| {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("custom_pingpong_{label}_{suffix}")),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let v = t.create_view(&wgpu::TextureViewDescriptor::default());
            (t, v, PhysicalId::next())
        };
        let (tex_a, view_a, id_a) = make("a");
        let (tex_b, view_b, id_b) = make("b");
        Self {
            width: width.max(1),
            height: height.max(1),
            format,
            flip: false,
            _tex_a: tex_a,
            view_a,
            id_a,
            _tex_b: tex_b,
            view_b,
            id_b,
            tex_gen: 1,
        }
    }

    fn current_write(&self) -> (&wgpu::TextureView, PhysicalId, u64) {
        if self.flip {
            (&self.view_b, self.id_b, self.tex_gen)
        } else {
            (&self.view_a, self.id_a, self.tex_gen)
        }
    }

    fn prev_read(&self) -> (&wgpu::TextureView, PhysicalId, u64) {
        if self.flip {
            (&self.view_a, self.id_a, self.tex_gen)
        } else {
            (&self.view_b, self.id_b, self.tex_gen)
        }
    }

    fn clear_both(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("custom_pingpong_clear"),
        });
        for v in [&self.view_a, &self.view_b] {
            let _rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("custom_pingpong_clear_rp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: v,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }
        queue.submit(Some(enc.finish()));
    }
}

struct CompiledParamBuf {
    kind: CustomBufKind,
    size_bytes: u64,
    buffer: wgpu::Buffer,
    id: PhysicalId,
}

enum CompiledPassPipeline {
    Compute {
        pipeline: wgpu::ComputePipeline,
        workgroup_mode: CustomWorkgroupMode,
    },
    Fragment {
        shader: wgpu::ShaderModule,
        vertex_entry: String,
        frag_entry: String,
        target_formats: Vec<wgpu::TextureFormat>,
        pipeline_layout: wgpu::PipelineLayout,
        pipelines: HashMap<Vec<wgpu::TextureFormat>, wgpu::RenderPipeline>,
    },
}

struct CompiledCustomPass {
    id: String,
    bindings: Vec<CustomBindingRef>,
    color_targets: Vec<CustomBindingRef>,
    bgl: wgpu::BindGroupLayout,
    layout_key: LayoutKey,
    pipeline: CompiledPassPipeline,
}

pub struct CompiledCustomGraph {
    pub spec: CustomRenderGraphSpec,
    local_tex_descs: HashMap<String, (CustomTexSize, wgpu::TextureFormat, bool)>,
    persistent_texs: HashMap<(ViewportId, String), PersistentTexPair>,
    param_bufs: HashMap<String, CompiledParamBuf>,
    passes: Vec<CompiledCustomPass>,
}

/// Engine-owned runtime host executing validated `.rgraph.ron` + `.wgsl` project extensions.
pub struct CustomRenderGraphRuntime {
    frame_buf: wgpu::Buffer,
    frame_buf_id: PhysicalId,
    linear_sampler: wgpu::Sampler,
    linear_sampler_id: PhysicalId,
    nearest_sampler: wgpu::Sampler,
    nearest_sampler_id: PhysicalId,
    graphs: Vec<CompiledCustomGraph>,
}

#[derive(Default)]
pub struct HookTexSlots {
    pub scene_hdr: Option<RgTextureId>,
    pub stylized_virtual: Option<RgTextureId>,
    pub bloom_tex: Option<RgTextureId>,
    pub final_composite_src: Option<RgTextureId>,
    pub output_view: Option<RgTextureId>,
    pub final_output_format: Option<wgpu::TextureFormat>,
    pub gbuf_albedo: Option<RgTextureId>,
    pub gbuf_normal: Option<RgTextureId>,
    pub gbuf_depth: Option<RgTextureId>,
    pub gbuf_pbr: Option<RgTextureId>,
    pub gbuf_mat_kind: Option<RgTextureId>,
    pub gbuf_instance: Option<RgTextureId>,
    pub gbuf_velocity: Option<RgTextureId>,
    pub active_splats: Option<RgBufferId>,
    pub splat_count: u32,
}

impl CustomRenderGraphRuntime {
    pub fn new(device: &wgpu::Device) -> Self {
        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("custom_rgraph_frame_uniform"),
            size: std::mem::size_of::<CustomFrameUniformGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("custom_rgraph_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("custom_rgraph_nearest_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        Self {
            frame_buf,
            frame_buf_id: PhysicalId::next(),
            linear_sampler,
            linear_sampler_id: PhysicalId::next(),
            nearest_sampler,
            nearest_sampler_id: PhysicalId::next(),
            graphs: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    pub fn has_enabled_hook(&self, hook: CustomRenderHook) -> bool {
        self.graphs
            .iter()
            .any(|g| g.spec.enabled && g.spec.hook == hook && !g.passes.is_empty())
    }

    pub fn has_any_enabled(&self) -> bool {
        self.graphs
            .iter()
            .any(|g| g.spec.enabled && !g.passes.is_empty())
    }

    pub fn has_graph(&self, name: &str) -> bool {
        self.graphs.iter().any(|g| g.spec.name == name)
    }

    pub fn set_graph_enabled(&mut self, name: &str, enabled: bool) -> bool {
        if let Some(g) = self.graphs.iter_mut().find(|g| g.spec.name == name) {
            g.spec.enabled = enabled;
            true
        } else {
            false
        }
    }

    pub fn remove_graph(&mut self, name: &str) -> bool {
        let before = self.graphs.len();
        self.graphs.retain(|g| g.spec.name != name);
        self.graphs.len() != before
    }

    pub fn clear_all(&mut self) {
        self.graphs.clear();
    }

    pub fn reset_persistent(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        for g in &mut self.graphs {
            for p in g.persistent_texs.values_mut() {
                p.flip = false;
                p.clear_both(device, queue);
            }
        }
    }

    pub fn release_viewport(&mut self, viewport_id: ViewportId) {
        for g in &mut self.graphs {
            g.persistent_texs.retain(|(vid, _), _| *vid != viewport_id);
        }
    }

    pub fn set_param_floats(
        &mut self,
        queue: &wgpu::Queue,
        graph_name: &str,
        buf_name: &str,
        floats: &[f32],
    ) -> Result<(), String> {
        let graph = self
            .graphs
            .iter()
            .find(|g| g.spec.name == graph_name)
            .ok_or_else(|| format!("Custom RenderGraph '{graph_name}' is not registered"))?;
        let pb = graph.param_bufs.get(buf_name).ok_or_else(|| {
            format!("Buffer '{buf_name}' not found in Custom RenderGraph '{graph_name}'")
        })?;
        let raw = bytemuck::cast_slice(floats);
        let len = raw.len().min(pb.size_bytes as usize);
        if len > 0 {
            queue.write_buffer(&pb.buffer, 0, &raw[..len]);
        }
        Ok(())
    }

    pub fn write_frame_uniform(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport_id: ViewportId,
        view_proj: Mat4,
        prev_view_proj: Mat4,
        time: f32,
        dt: f32,
        vw: u32,
        vh: u32,
        ow: u32,
        oh: u32,
        pixel_scale: u32,
        frame_index: u32,
    ) {
        if self.graphs.is_empty() {
            return;
        }
        let u = CustomFrameUniformGpu {
            view_proj: view_proj.to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            params: [time, dt, vw as f32, vh as f32],
            output_params: [ow as f32, oh as f32, pixel_scale.max(1) as f32, frame_index as f32],
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&u));

        // Resize any persistent ping-pong textures for THIS viewport whose resolved dimensions changed,
        // then advance its flip bit without disturbing any other viewport's persistent pairs.
        for g in &mut self.graphs {
            if !g.spec.enabled {
                continue;
            }
            for (name, (size, fmt, is_pers)) in &g.local_tex_descs {
                if !*is_pers {
                    continue;
                }
                let (rw, rh) = resolve_tex_dims(*size, vw, vh, ow, oh);
                let key = (viewport_id, name.clone());
                let recreate = match g.persistent_texs.get(&key) {
                    Some(p) => p.width != rw || p.height != rh || p.format != *fmt,
                    None => true,
                };
                if recreate {
                    let pair = PersistentTexPair::create(device, name, rw, rh, *fmt);
                    pair.clear_both(device, queue);
                    g.persistent_texs.insert(key, pair);
                } else if let Some(p) = g.persistent_texs.get_mut(&key) {
                    p.flip = !p.flip;
                }
            }
        }
    }

    pub fn register_graph(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        spec: CustomRenderGraphSpec,
        shaders_by_uri: &HashMap<String, String>,
    ) -> Result<(), String> {
        let warnings = spec.validate_splat_first_contract()?;
        for w in warnings {
            log::warn!("[custom-rgraph] {w}");
        }
        let mut local_tex_descs = HashMap::new();
        for t in &spec.textures {
            let fmt = dynamic_format_to_wgpu(t.format);
            local_tex_descs.insert(t.name.clone(), (t.size, fmt, t.persistent));
        }

        let mut param_bufs = HashMap::new();
        for b in &spec.buffers {
            let size = (b.size_bytes as u64).max((b.initial_floats.len() * 4) as u64).max(16);
            let padded = size.div_ceil(16) * 16;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("custom_param_{}_{}", spec.name, b.name)),
                size: padded,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !b.initial_floats.is_empty() {
                let raw = bytemuck::cast_slice(&b.initial_floats);
                let n = raw.len().min(padded as usize);
                queue.write_buffer(&buffer, 0, &raw[..n]);
            }
            param_bufs.insert(
                b.name.clone(),
                CompiledParamBuf {
                    kind: b.kind,
                    size_bytes: padded,
                    buffer,
                    id: PhysicalId::next(),
                },
            );
        }

        let mut compiled_passes = Vec::with_capacity(spec.passes.len());
        for p in &spec.passes {
            let raw_wgsl = if let Some(ref inline) = p.inline_wgsl {
                inline.as_str()
            } else {
                shaders_by_uri
                    .get(p.shader_uri.trim())
                    .map(|s| s.as_str())
                    .ok_or_else(|| {
                        format!(
                            "Shader '{}' for custom pass '{}' in graph '{}' was not loaded",
                            p.shader_uri, p.id, spec.name
                        )
                    })?
            };
            let info = validate_custom_wgsl(raw_wgsl)?;
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("custom_wgsl:{}:{}", spec.name, p.id)),
                source: wgpu::ShaderSource::Wgsl(info.expanded_wgsl.into()),
            });

            let is_compute = matches!(p.kind, CustomPassKind::Compute { .. });
            let visibility = if is_compute {
                wgpu::ShaderStages::COMPUTE
            } else {
                wgpu::ShaderStages::VERTEX_FRAGMENT
            };

            let mut entries = Vec::with_capacity(p.bindings.len());
            for (bi, b) in p.bindings.iter().enumerate() {
                let ty = match b {
                    CustomBindingRef::EngineFrameUniform
                    | CustomBindingRef::EngineCameraUniform => wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    CustomBindingRef::ParamBuf(name) => {
                        let pb = param_bufs.get(name).ok_or_else(|| {
                            format!("Unknown ParamBuf '{name}' in pass '{}'", p.id)
                        })?;
                        wgpu::BindingType::Buffer {
                            ty: match pb.kind {
                                CustomBufKind::Uniform => wgpu::BufferBindingType::Uniform,
                                CustomBufKind::Storage => wgpu::BufferBindingType::Storage {
                                    read_only: true,
                                },
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        }
                    }
                    CustomBindingRef::ActiveSplatsRead => wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    CustomBindingRef::ActiveSplatsReadWrite => wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    CustomBindingRef::EngineTex(name) => wgpu::BindingType::Texture {
                        sample_type: engine_tex_sample_type(name),
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    CustomBindingRef::DynamicTex(_) => wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    CustomBindingRef::LocalTex(name) | CustomBindingRef::LocalPrevTex(name) => {
                        let (_, fmt, _) = local_tex_descs.get(name).ok_or_else(|| {
                            format!("Unknown local texture '{name}' in pass '{}'", p.id)
                        })?;
                        let sample_type = if *fmt == wgpu::TextureFormat::R32Float {
                            wgpu::TextureSampleType::Float { filterable: false }
                        } else {
                            wgpu::TextureSampleType::Float { filterable: true }
                        };
                        wgpu::BindingType::Texture {
                            sample_type,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        }
                    }
                    CustomBindingRef::LocalTarget(name) => {
                        let (_, fmt, _) = local_tex_descs.get(name).ok_or_else(|| {
                            format!("Unknown local target '{name}' in pass '{}'", p.id)
                        })?;
                        wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: *fmt,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        }
                    }
                    CustomBindingRef::EngineTarget(name) => {
                        let fmt = match name.as_str() {
                            "scene_hdr" | "stylized_virtual" | "bloom_tex" => {
                                VirtualTargets::SCENE_HDR_FORMAT
                            }
                            _ => wgpu::TextureFormat::Rgba16Float,
                        };
                        wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: fmt,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        }
                    }
                    CustomBindingRef::LinearSampler => {
                        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
                    }
                    CustomBindingRef::NearestSampler => {
                        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering)
                    }
                };
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: bi as u32,
                    visibility,
                    ty,
                    count: None,
                });
            }

            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&format!("custom_bgl:{}:{}", spec.name, p.id)),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("custom_pl:{}:{}", spec.name, p.id)),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

            let pipeline = match p.kind {
                CustomPassKind::Compute { workgroup_mode } => {
                    let cp = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(&format!("custom_cs:{}:{}", spec.name, p.id)),
                        layout: Some(&pipeline_layout),
                        module: &shader,
                        entry_point: Some(p.entry_point.as_str()),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                    CompiledPassPipeline::Compute {
                        pipeline: cp,
                        workgroup_mode,
                    }
                }
                CustomPassKind::FullscreenFragment => {
                    let v_entry = info
                        .vertex_entry
                        .clone()
                        .unwrap_or_else(|| "vs_splax_fullscreen".to_string());
                    let frag_entry = if info
                        .entry_points
                        .iter()
                        .any(|(n, st, _)| n == &p.entry_point && *st == naga::ShaderStage::Fragment)
                    {
                        p.entry_point.clone()
                    } else if let Some((n, _, _)) = info
                        .entry_points
                        .iter()
                        .find(|(_, st, _)| *st == naga::ShaderStage::Fragment)
                    {
                        n.clone()
                    } else {
                        return Err(format!(
                            "Pass '{}' in graph '{}' has no @fragment entry point",
                            p.id, spec.name
                        ));
                    };
                    CompiledPassPipeline::Fragment {
                        shader,
                        vertex_entry: v_entry,
                        frag_entry,
                        target_formats: Vec::new(),
                        pipeline_layout,
                        pipelines: HashMap::new(),
                    }
                }
            };

            compiled_passes.push(CompiledCustomPass {
                id: p.id.clone(),
                bindings: p.bindings.clone(),
                color_targets: p.color_targets.clone(),
                bgl,
                layout_key: LayoutKey::next(),
                pipeline,
            });
        }

        self.remove_graph(&spec.name);
        self.graphs.push(CompiledCustomGraph {
            spec,
            local_tex_descs,
            persistent_texs: HashMap::new(),
            param_bufs,
            passes: compiled_passes,
        });
        self.graphs
            .sort_by(|a, b| a.spec.priority.cmp(&b.spec.priority).then(a.spec.name.cmp(&b.spec.name)));
        Ok(())
    }

    pub fn prepare_fragment_pipelines_for_hook(
        &mut self,
        device: &wgpu::Device,
        hook: CustomRenderHook,
        output_format: wgpu::TextureFormat,
    ) {
        for g in &mut self.graphs {
            if !g.spec.enabled || g.spec.hook != hook {
                continue;
            }
            for pass in &mut g.passes {
                if let CompiledPassPipeline::Fragment {
                    shader,
                    vertex_entry,
                    frag_entry,
                    target_formats,
                    pipeline_layout,
                    pipelines,
                } = &mut pass.pipeline
                {
                    let mut fmts = Vec::with_capacity(pass.color_targets.len().max(1));
                    if pass.color_targets.is_empty() {
                        fmts.push(VirtualTargets::SCENE_HDR_FORMAT);
                    } else {
                        for ct in &pass.color_targets {
                            let fmt = match ct {
                                CustomBindingRef::LocalTarget(n) | CustomBindingRef::LocalTex(n) => {
                                    g.local_tex_descs
                                        .get(n)
                                        .map(|x| x.1)
                                        .unwrap_or(VirtualTargets::SCENE_HDR_FORMAT)
                                }
                                CustomBindingRef::EngineTarget(n) => match n.as_str() {
                                    "output_view" | "final_composite" => output_format,
                                    _ => VirtualTargets::SCENE_HDR_FORMAT,
                                },
                                _ => VirtualTargets::SCENE_HDR_FORMAT,
                            };
                            fmts.push(fmt);
                        }
                    }
                    if !pipelines.contains_key(&fmts) {
                        let color_states: Vec<Option<wgpu::ColorTargetState>> = fmts
                            .iter()
                            .map(|f| {
                                Some(wgpu::ColorTargetState {
                                    format: *f,
                                    blend: None,
                                    write_mask: wgpu::ColorWrites::ALL,
                                })
                            })
                            .collect();
                        let rp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                            label: Some(&format!("custom_rp:{}:{}", g.spec.name, pass.id)),
                            layout: Some(pipeline_layout),
                            vertex: wgpu::VertexState {
                                module: shader,
                                entry_point: Some(vertex_entry.as_str()),
                                compilation_options: Default::default(),
                                buffers: &[],
                            },
                            fragment: Some(wgpu::FragmentState {
                                module: shader,
                                entry_point: Some(frag_entry.as_str()),
                                compilation_options: Default::default(),
                                targets: &color_states,
                            }),
                            primitive: wgpu::PrimitiveState::default(),
                            depth_stencil: None,
                            multisample: wgpu::MultisampleState::default(),
                            multiview: None,
                            cache: None,
                        });
                        *target_formats = fmts.clone();
                        pipelines.insert(fmts, rp);
                    } else {
                        *target_formats = fmts;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inject_hook_passes<'a>(
        &'a self,
        graph: &mut RenderGraphBuilder<'a>,
        viewport_id: ViewportId,
        hook: CustomRenderHook,
        slots: &mut HookTexSlots,
        cam_buf: &'a wgpu::Buffer,
        cam_buf_id: PhysicalId,
        dyn_tex: &'a DynamicTexturePool,
        vw: u32,
        vh: u32,
        ow: u32,
        oh: u32,
    ) {
        if !self.has_enabled_hook(hook) {
            return;
        }
        for cg in &self.graphs {
            if !cg.spec.enabled || cg.spec.hook != hook {
                continue;
            }
            let mut transient_locals: HashMap<String, RgTextureId> = HashMap::new();
            let mut prev_imports: HashMap<String, RgTextureId> = HashMap::new();
            let mut local_dims: HashMap<String, (u32, u32)> = HashMap::new();

            for (name, (sz, fmt, is_pers)) in &cg.local_tex_descs {
                let (rw, rh) = resolve_tex_dims(*sz, vw, vh, ow, oh);
                local_dims.insert(name.clone(), (rw, rh));
                if *is_pers {
                    if let Some(pair) = cg.persistent_texs.get(&(viewport_id, name.clone())) {
                        let (wv, wid, wgen) = pair.current_write();
                        let (rv, rid, rgen) = pair.prev_read();
                        transient_locals.insert(
                            name.clone(),
                            graph.import_texture(
                                "custom_pers_cur",
                                ExternalTexture::view_only(wv, wid, rw, rh, *fmt)
                                    .with_generation(wgen),
                            ),
                        );
                        prev_imports.insert(
                            name.clone(),
                            graph.import_texture(
                                "custom_pers_prev",
                                ExternalTexture::view_only(rv, rid, rw, rh, *fmt)
                                    .with_generation(rgen),
                            ),
                        );
                    }
                } else {
                    transient_locals.insert(
                        name.clone(),
                        graph.create_texture(RgTextureDesc::d2("custom_local_tex", rw, rh, *fmt)),
                    );
                }
            }

            let resolve_engine_tex = |name: &str, s: &HookTexSlots| -> Option<RgTextureId> {
                match name {
                    "scene_hdr" => s.scene_hdr,
                    "stylized_virtual" => s.stylized_virtual,
                    "bloom_tex" => s.bloom_tex,
                    "output_view" | "final_composite" => s.final_composite_src,
                    "gbuf_albedo" => s.gbuf_albedo,
                    "gbuf_normal" => s.gbuf_normal,
                    "gbuf_depth" => s.gbuf_depth,
                    "gbuf_pbr" => s.gbuf_pbr,
                    "gbuf_mat_kind" => s.gbuf_mat_kind,
                    "gbuf_instance" => s.gbuf_instance,
                    "gbuf_velocity" => s.gbuf_velocity,
                    _ => None,
                }
            };

            for pass in &cg.passes {
                // Collect write targets (both storage writes in bindings and Fragment color_targets).
                let mut write_engine_names: HashSet<String> = HashSet::new();
                for b in pass.bindings.iter().chain(pass.color_targets.iter()) {
                    if let CustomBindingRef::EngineTarget(n) = b {
                        write_engine_names.insert(n.clone());
                    }
                }
                // Snapshot pre-write engine textures if the pass both reads and writes the same engine slot.
                let mut engine_read_map: HashMap<String, RgTextureId> = HashMap::new();
                for b in &pass.bindings {
                    if let CustomBindingRef::EngineTex(n) = b {
                        if let Some(tid) = resolve_engine_tex(n, slots) {
                            engine_read_map.insert(n.clone(), tid);
                        }
                    }
                }
                let mut engine_write_map: HashMap<String, RgTextureId> = HashMap::new();
                for wn in &write_engine_names {
                    let existing = resolve_engine_tex(wn, slots);
                    let need_fresh_target = existing.is_some()
                        && (engine_read_map.contains_key(wn) || wn == "final_composite");
                    let target_tid = if wn == "output_view" {
                        if let Some(id) = slots.output_view {
                            id
                        } else {
                            continue;
                        }
                    } else if need_fresh_target {
                        let (tw, th, tfmt) = match wn.as_str() {
                            "scene_hdr" => (vw, vh, VirtualTargets::SCENE_HDR_FORMAT),
                            "stylized_virtual" => (vw, vh, VirtualTargets::SCENE_HDR_FORMAT),
                            "bloom_tex" => (vw, vh, VirtualTargets::SCENE_HDR_FORMAT),
                            "final_composite" => (
                                ow,
                                oh,
                                slots
                                    .final_output_format
                                    .unwrap_or(wgpu::TextureFormat::Rgba8UnormSrgb),
                            ),
                            _ => (vw, vh, VirtualTargets::SCENE_HDR_FORMAT),
                        };
                        let fresh = graph.create_texture(RgTextureDesc::d2("custom_eng_out", tw, th, tfmt));
                        match wn.as_str() {
                            "scene_hdr" => slots.scene_hdr = Some(fresh),
                            "stylized_virtual" => slots.stylized_virtual = Some(fresh),
                            "bloom_tex" => slots.bloom_tex = Some(fresh),
                            "final_composite" => slots.final_composite_src = Some(fresh),
                            _ => {}
                        }
                        fresh
                    } else if let Some(id) = existing {
                        id
                    } else {
                        continue;
                    };
                    engine_write_map.insert(wn.clone(), target_tid);
                }

                let frame_buf = &self.frame_buf;
                let frame_buf_id = self.frame_buf_id;
                let lin_samp = &self.linear_sampler;
                let lin_samp_id = self.linear_sampler_id;
                let near_samp = &self.nearest_sampler;
                let near_samp_id = self.nearest_sampler_id;
                let active_splats_id = slots.active_splats;
                let splat_count = slots.splat_count;

                let mut resolved_bindings: Vec<ResolvedBinding<'a>> =
                    Vec::with_capacity(pass.bindings.len());
                let mut wg_ref_dims = if hook == CustomRenderHook::AfterFinalComposite {
                    (ow, oh)
                } else {
                    (vw, vh)
                };

                for b in &pass.bindings {
                    let rb = match b {
                        CustomBindingRef::EngineFrameUniform => ResolvedBinding::FrameBuf,
                        CustomBindingRef::EngineCameraUniform => ResolvedBinding::CamBuf,
                        CustomBindingRef::ParamBuf(n) => {
                            let Some(pb) = cg.param_bufs.get(n) else {
                                break;
                            };
                            ResolvedBinding::ParamBuf(&pb.buffer, pb.id)
                        }
                        CustomBindingRef::ActiveSplatsRead => {
                            let Some(id) = active_splats_id else {
                                break;
                            };
                            ResolvedBinding::BufRead(id)
                        }
                        CustomBindingRef::ActiveSplatsReadWrite => {
                            let Some(id) = active_splats_id else {
                                break;
                            };
                            ResolvedBinding::BufReadWrite(id)
                        }
                        CustomBindingRef::EngineTex(n) => {
                            let Some(&tid) = engine_read_map.get(n) else {
                                break;
                            };
                            ResolvedBinding::TexSampled(tid)
                        }
                        CustomBindingRef::EngineTarget(n) => {
                            let Some(&tid) = engine_write_map.get(n) else {
                                break;
                            };
                            ResolvedBinding::TexStorageWrite(tid)
                        }
                        CustomBindingRef::LocalTex(n) => {
                            let Some(&tid) = transient_locals.get(n) else {
                                break;
                            };
                            ResolvedBinding::TexSampled(tid)
                        }
                        CustomBindingRef::LocalPrevTex(n) => {
                            let Some(&tid) = prev_imports.get(n) else {
                                break;
                            };
                            ResolvedBinding::TexSampled(tid)
                        }
                        CustomBindingRef::LocalTarget(n) => {
                            let Some(&tid) = transient_locals.get(n) else {
                                break;
                            };
                            if let Some(&d) = local_dims.get(n) {
                                wg_ref_dims = d;
                            }
                            ResolvedBinding::TexStorageWrite(tid)
                        }
                        CustomBindingRef::DynamicTex(n) => {
                            ResolvedBinding::DynTex(n.clone())
                        }
                        CustomBindingRef::LinearSampler => ResolvedBinding::LinearSampler,
                        CustomBindingRef::NearestSampler => ResolvedBinding::NearestSampler,
                    };
                    resolved_bindings.push(rb);
                }
                if resolved_bindings.len() != pass.bindings.len() {
                    continue;
                }

                let mut resolved_color_targets: Vec<RgTextureId> = Vec::new();
                for ct in &pass.color_targets {
                    match ct {
                        CustomBindingRef::LocalTarget(n) | CustomBindingRef::LocalTex(n) => {
                            if let Some(&tid) = transient_locals.get(n) {
                                resolved_color_targets.push(tid);
                            }
                        }
                        CustomBindingRef::EngineTarget(n) => {
                            if let Some(&tid) = engine_write_map.get(n) {
                                resolved_color_targets.push(tid);
                            }
                        }
                        _ => {}
                    }
                }

                let bgl = &pass.bgl;
                let layout_key = pass.layout_key;
                let pipe = &pass.pipeline;

                let setup_bindings = resolved_bindings.clone();
                let setup_targets = resolved_color_targets.clone();

                graph.add_pass(
                    "custom_rgraph_pass",
                    RgPassFlags::NONE,
                    |pb| {
                        for rb in &setup_bindings {
                            match rb {
                                ResolvedBinding::BufRead(id) => {
                                    pb.read_buf(*id);
                                }
                                ResolvedBinding::BufReadWrite(id) => {
                                    pb.read_write_buf(*id);
                                }
                                ResolvedBinding::TexSampled(id) => {
                                    pb.sample_tex(*id);
                                }
                                ResolvedBinding::TexStorageWrite(id) => {
                                    pb.storage_tex_write(*id);
                                }
                                _ => {}
                            }
                        }
                        for &ct in &setup_targets {
                            pb.color_target(ct);
                        }
                    },
                    move |ctx| {
                        let mut keys = Vec::with_capacity(resolved_bindings.len());
                        for rb in &resolved_bindings {
                            let k = match rb {
                                ResolvedBinding::FrameBuf => PhysicalBindingKey::buffer(frame_buf_id, 0),
                                ResolvedBinding::CamBuf => PhysicalBindingKey::buffer(cam_buf_id, 0),
                                ResolvedBinding::ParamBuf(_, pid) => PhysicalBindingKey::buffer(*pid, 0),
                                ResolvedBinding::BufRead(id) | ResolvedBinding::BufReadWrite(id) => {
                                    ctx.resources.buf_binding_key(*id)
                                }
                                ResolvedBinding::TexSampled(id)
                                | ResolvedBinding::TexStorageWrite(id) => {
                                    ctx.resources.tex_binding_key(*id)
                                }
                                ResolvedBinding::DynTex(name) => {
                                    let (_, pid, dyn_gen) = dyn_tex
                                        .get_view_or_white(Some(name.as_str()))
                                        .expect("DynamicTexturePool fallbacks required");
                                    PhysicalBindingKey::texture(pid, dyn_gen)
                                }
                                ResolvedBinding::LinearSampler => {
                                    PhysicalBindingKey::sampler(lin_samp_id)
                                }
                                ResolvedBinding::NearestSampler => {
                                    PhysicalBindingKey::sampler(near_samp_id)
                                }
                            };
                            keys.push(k);
                        }

                        let bg = ctx.bind_cache.get_or_create(layout_key, &keys, || {
                            let mut entries = Vec::with_capacity(resolved_bindings.len());
                            for (bi, rb) in resolved_bindings.iter().enumerate() {
                                let res = match rb {
                                    ResolvedBinding::FrameBuf => frame_buf.as_entire_binding(),
                                    ResolvedBinding::CamBuf => cam_buf.as_entire_binding(),
                                    ResolvedBinding::ParamBuf(buf, _) => buf.as_entire_binding(),
                                    ResolvedBinding::BufRead(id)
                                    | ResolvedBinding::BufReadWrite(id) => {
                                        ctx.resources.buffer(*id).as_entire_binding()
                                    }
                                    ResolvedBinding::TexSampled(id)
                                    | ResolvedBinding::TexStorageWrite(id) => {
                                        wgpu::BindingResource::TextureView(
                                            ctx.resources.texture_view(*id),
                                        )
                                    }
                                    ResolvedBinding::DynTex(name) => {
                                        let (v, _, _) = dyn_tex
                                            .get_view_or_white(Some(name.as_str()))
                                            .expect("DynamicTexturePool fallbacks required");
                                        wgpu::BindingResource::TextureView(v)
                                    }
                                    ResolvedBinding::LinearSampler => {
                                        wgpu::BindingResource::Sampler(lin_samp)
                                    }
                                    ResolvedBinding::NearestSampler => {
                                        wgpu::BindingResource::Sampler(near_samp)
                                    }
                                };
                                entries.push(wgpu::BindGroupEntry {
                                    binding: bi as u32,
                                    resource: res,
                                });
                            }
                            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("custom_rgraph_bg"),
                                layout: bgl,
                                entries: &entries,
                            })
                        });

                        match pipe {
                            CompiledPassPipeline::Compute {
                                pipeline,
                                workgroup_mode,
                            } => {
                                let mut cpass =
                                    ctx.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                        label: Some("custom_rgraph_compute"),
                                        timestamp_writes: None,
                                    });
                                cpass.set_pipeline(pipeline);
                                cpass.set_bind_group(0, bg.as_ref(), &[]);
                                let (wx, wy, wz) = match *workgroup_mode {
                                    CustomWorkgroupMode::TextureTiles8x8 => {
                                        (wg_ref_dims.0.div_ceil(8), wg_ref_dims.1.div_ceil(8), 1)
                                    }
                                    CustomWorkgroupMode::TextureTiles16x16 => {
                                        (wg_ref_dims.0.div_ceil(16), wg_ref_dims.1.div_ceil(16), 1)
                                    }
                                    CustomWorkgroupMode::ActiveSplats64 => {
                                        (splat_count.max(1).div_ceil(64), 1, 1)
                                    }
                                    CustomWorkgroupMode::Fixed(x, y, z) => (x.max(1), y.max(1), z.max(1)),
                                };
                                cpass.dispatch_workgroups(wx, wy, wz);
                            }
                            CompiledPassPipeline::Fragment {
                                target_formats,
                                pipelines,
                                ..
                            } => {
                                let Some(rp) = pipelines.get(target_formats) else {
                                    return;
                                };
                                if resolved_color_targets.is_empty() {
                                    return;
                                }
                                let color_attachments: Vec<Option<wgpu::RenderPassColorAttachment>> =
                                    resolved_color_targets
                                        .iter()
                                        .map(|&ct| {
                                            Some(wgpu::RenderPassColorAttachment {
                                                view: ctx.resources.texture_view(ct),
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Load,
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            })
                                        })
                                        .collect();
                                let mut rpass =
                                    ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("custom_rgraph_frag"),
                                        color_attachments: &color_attachments,
                                        depth_stencil_attachment: None,
                                        timestamp_writes: None,
                                        occlusion_query_set: None,
                                    });
                                rpass.set_pipeline(rp);
                                rpass.set_bind_group(0, bg.as_ref(), &[]);
                                rpass.draw(0..3, 0..1);
                            }
                        }
                    },
                );
            }
        }
    }
}

#[derive(Clone)]
enum ResolvedBinding<'a> {
    FrameBuf,
    CamBuf,
    ParamBuf(&'a wgpu::Buffer, PhysicalId),
    BufRead(RgBufferId),
    BufReadWrite(RgBufferId),
    TexSampled(RgTextureId),
    TexStorageWrite(RgTextureId),
    DynTex(String),
    LinearSampler,
    NearestSampler,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_wgsl_validator_accepts_common_include_and_rejects_bad_shaders() {
        let valid = r#"
#include "splax/common.wgsl"
@group(0) @binding(0) var<uniform> frame: CustomFrameUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = vec2<i32>(gid.xy);
    let c = textureLoad(src_tex, px, 0).rgb;
    let mixed = mixbox_lerp(c, vec3<f32>(0.2, 0.8, 0.1), 0.5);
    let _b = bayer4x4(gid.xy);
    textureStore(dst_tex, px, vec4<f32>(mixed, 1.0));
}
"#;
        let ok = validate_custom_wgsl(valid).expect("Valid shader with splax/common.wgsl must pass");
        assert_eq!(ok.storage_binding_count, 0);
        assert!(ok.entry_points.iter().any(|(n, _, _)| n == "cs_main"));

        let syntax_err = validate_custom_wgsl("@fragment fn broken( -> vec4<f32> { return vec4(1.0); }");
        assert!(syntax_err.is_err(), "Syntax error must return Err cleanly");

        let too_many_storage = (0..9)
            .map(|i| format!("@group(0) @binding({i}) var<storage, read> b{i}: array<u32>;\n"))
            .collect::<String>()
            + "@compute @workgroup_size(1) fn main() { let _x = b0[0]; }\n";
        let storage_err = validate_custom_wgsl(&too_many_storage);
        assert!(
            storage_err.is_err(),
            "Exceeding 8 storage buffers per stage must be rejected for WebGPU compliance"
        );
    }
}
