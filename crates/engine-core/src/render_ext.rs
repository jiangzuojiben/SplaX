use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}
fn default_fps_24() -> f32 {
    24.0
}
fn default_one() -> f32 {
    1.0
}

/// Texture pixel format for runtime `DynamicTexturePool` & Custom RenderGraph transient textures.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DynamicTextureFormat {
    #[default]
    Rgba8UnormSrgb,
    Rgba8Unorm,
    Rgba16Float,
    R8Unorm,
    R32Float,
}

impl DynamicTextureFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Rgba8UnormSrgb => "RGBA8 sRGB",
            Self::Rgba8Unorm => "RGBA8 Linear",
            Self::Rgba16Float => "RGBA16F HDR",
            Self::R8Unorm => "R8 Mask/Atlas",
            Self::R32Float => "R32F Scalar/Depth",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rgba8" | "rgba8_srgb" | "rgba8unormsrgb" => Some(Self::Rgba8UnormSrgb),
            "rgba8_unorm" | "rgba8_linear" | "rgba8unorm" => Some(Self::Rgba8Unorm),
            "rgba16f" | "rgba16_float" | "rgba16float" | "hdr" => Some(Self::Rgba16Float),
            "r8" | "r8_unorm" | "r8unorm" => Some(Self::R8Unorm),
            "r32f" | "r32_float" | "r32float" => Some(Self::R32Float),
            _ => None,
        }
    }
}

/// Deterministic video / animated frame source driving `VideoSourceComp` into `DynamicTexturePool`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VideoSourceKind {
    /// Deterministic numbered image sequence (`res://video/frame_{:04}.png` or `{index}` placeholder).
    ImageSequence {
        uri_pattern: String,
        #[serde(default = "default_seq_count")]
        frame_count: u32,
        #[serde(default = "default_fps_24")]
        fps: f32,
        #[serde(default = "default_true")]
        looping: bool,
    },
    /// Multi-frame animated image (`.gif` or `.png` APNG) decoded from VFS/disk bytes.
    AnimatedImage {
        uri: String,
        #[serde(default = "default_fps_24")]
        fps: f32,
        #[serde(default = "default_true")]
        looping: bool,
    },
    /// Native desktop external `ffmpeg` stream decoder (requires `ffmpeg` in PATH).
    FfmpegFile {
        uri: String,
        #[serde(default = "default_fps_24")]
        fps: f32,
        #[serde(default = "default_true")]
        looping: bool,
    },
    /// Browser WebGPU `<video>` / `HTMLVideoElement` DOM selector synced via `copyExternalImageToTexture`.
    WebVideoElement {
        element_id: String,
    },
}

fn default_seq_count() -> u32 {
    1
}

impl Default for VideoSourceKind {
    fn default() -> Self {
        Self::ImageSequence {
            uri_pattern: String::new(),
            frame_count: 1,
            fps: 24.0,
            looping: true,
        }
    }
}

/// Procedural triangle mesh primitive for `TexturedSurfaceComp`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TexturedSurfaceMeshKind {
    Quad {
        #[serde(default = "default_one")]
        width: f32,
        #[serde(default = "default_one")]
        height: f32,
    },
    PlaneGrid {
        #[serde(default = "default_two")]
        width: f32,
        #[serde(default = "default_two")]
        height: f32,
        #[serde(default = "default_segs")]
        segs_x: u32,
        #[serde(default = "default_segs")]
        segs_y: u32,
    },
    BoxCube {
        #[serde(default = "default_cube")]
        size: [f32; 3],
    },
}

fn default_two() -> f32 {
    2.0
}
fn default_segs() -> u32 {
    8
}
fn default_cube() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

impl Default for TexturedSurfaceMeshKind {
    fn default() -> Self {
        Self::Quad {
            width: 1.6,
            height: 1.0,
        }
    }
}

/// Standard RenderGraph hook stages where project-level `.rgraph.ron` pipelines may inject passes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CustomRenderHook {
    /// Before `project_splats` — may run compute passes reading/modifying `active_splats`.
    PreSplatCompute,
    /// After G-Buffer splat & surface passes, before deferred lighting.
    AfterGeometry,
    /// After deferred PBR + GI + Volumetrics -> `scene_hdr`, before stylization.
    AfterLighting,
    /// Replaces built-in `pixel_stylize` / `painterly_resolve` when writing `stylized_virtual`.
    ReplaceStylize,
    /// Immediately after `stylized_virtual` is produced.
    #[default]
    AfterStylize,
    /// Before Bloom pass (controls Glyphoras glyph/cell order relative to optical bloom).
    BeforeBloom,
    /// After Bloom pass, before final output composite (ideal for directional/masked scanline CA).
    AfterBloom,
    /// Output-resolution post-composite pass.
    AfterFinalComposite,
}

impl CustomRenderHook {
    pub const ALL: [Self; 8] = [
        Self::PreSplatCompute,
        Self::AfterGeometry,
        Self::AfterLighting,
        Self::ReplaceStylize,
        Self::AfterStylize,
        Self::BeforeBloom,
        Self::AfterBloom,
        Self::AfterFinalComposite,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::PreSplatCompute => "Pre-Splat Compute",
            Self::AfterGeometry => "After Geometry (G-Buffer)",
            Self::AfterLighting => "After Lighting (Scene HDR)",
            Self::ReplaceStylize => "Replace Stylize",
            Self::AfterStylize => "After Stylize (Virtual)",
            Self::BeforeBloom => "Before Bloom",
            Self::AfterBloom => "After Bloom",
            Self::AfterFinalComposite => "After Final Composite",
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CustomTexSize {
    #[default]
    Virtual,
    VirtualDiv(u32),
    Output,
    Fixed(u32, u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CustomTexDesc {
    pub name: String,
    #[serde(default)]
    pub size: CustomTexSize,
    #[serde(default)]
    pub format: DynamicTextureFormat,
    /// Retain previous frame's content for ping-pong (`LocalPrevTex("name")`).
    #[serde(default)]
    pub persistent: bool,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CustomBufKind {
    #[default]
    Uniform,
    Storage,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CustomBufDesc {
    pub name: String,
    #[serde(default)]
    pub kind: CustomBufKind,
    #[serde(default = "default_buf_bytes")]
    pub size_bytes: u32,
    #[serde(default)]
    pub initial_floats: Vec<f32>,
}

fn default_buf_bytes() -> u32 {
    64
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CustomWorkgroupMode {
    #[default]
    TextureTiles8x8,
    TextureTiles16x16,
    ActiveSplats64,
    Fixed(u32, u32, u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CustomPassKind {
    Compute {
        #[serde(default)]
        workgroup_mode: CustomWorkgroupMode,
    },
    FullscreenFragment,
}

impl Default for CustomPassKind {
    fn default() -> Self {
        Self::FullscreenFragment
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CustomBindingRef {
    /// Standard 48-byte `CustomFrameUniform` (time, dt, virtual_dims, output_dims, view_proj, prev_view_proj).
    EngineFrameUniform,
    /// Engine camera uniform (`cam`).
    EngineCameraUniform,
    /// Read-only built-in engine texture:
    /// `"scene_hdr"`, `"stylized_virtual"`, `"bloom_tex"`, `"gbuf_albedo"`, `"gbuf_normal"`, `"gbuf_depth"`, `"gbuf_pbr"`, `"gbuf_mat_kind"`.
    EngineTex(String),
    /// Output render target / storage write back into an engine texture: `"scene_hdr"` or `"stylized_virtual"` or `"output_view"`.
    EngineTarget(String),
    /// Project-local transient or persistent texture declared in `textures`.
    LocalTex(String),
    /// Previous frame of a `persistent: true` local texture (Ping-Pong history!).
    LocalPrevTex(String),
    /// Write into a project-local texture via `Storage` (Compute) or `ColorTarget` (FullscreenFragment).
    LocalTarget(String),
    /// Named texture from `DynamicTexturePool` (uploaded by video, UI RTT, or script/plugin).
    DynamicTex(String),
    /// Typed uniform / storage parameter buffer declared in `buffers`.
    ParamBuf(String),
    /// Linear filtering sampler for `textureSampleLevel`.
    LinearSampler,
    /// Nearest-neighbor filtering sampler.
    NearestSampler,
    /// Read-only `active_splats` buffer (for `PreSplatCompute`).
    ActiveSplatsRead,
    /// Read-write `active_splats` buffer (for `PreSplatCompute` custom GPU deformation!).
    ActiveSplatsReadWrite,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CustomPassDesc {
    pub id: String,
    #[serde(default)]
    pub kind: CustomPassKind,
    /// Path URI (`res://shaders/...wgsl`) or inline WGSL source (when `inline_wgsl` is `Some`).
    #[serde(default)]
    pub shader_uri: String,
    #[serde(default)]
    pub inline_wgsl: Option<String>,
    #[serde(default = "default_entry_point")]
    pub entry_point: String,
    /// Ordered `@group(0) @binding(i)` inputs + outputs.
    #[serde(default)]
    pub bindings: Vec<CustomBindingRef>,
    /// Render targets for `FullscreenFragment` passes (bound as `@location(0..N)`).
    #[serde(default)]
    pub color_targets: Vec<CustomBindingRef>,
}

fn default_entry_point() -> String {
    "main".to_string()
}

/// Declarative, WebGPU-verified project render graph asset (`.rgraph.ron`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CustomRenderGraphSpec {
    pub name: String,
    #[serde(default)]
    pub hook: CustomRenderHook,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub textures: Vec<CustomTexDesc>,
    #[serde(default)]
    pub buffers: Vec<CustomBufDesc>,
    #[serde(default)]
    pub passes: Vec<CustomPassDesc>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_render_graph_spec_roundtrips_ron_and_json() {
        let spec = CustomRenderGraphSpec {
            name: "roundtrip_test".to_string(),
            hook: CustomRenderHook::BeforeBloom,
            enabled: true,
            priority: 1,
            textures: vec![CustomTexDesc {
                name: "hist".to_string(),
                size: CustomTexSize::Virtual,
                format: DynamicTextureFormat::Rgba16Float,
                persistent: true,
            }],
            buffers: vec![CustomBufDesc {
                name: "params".to_string(),
                kind: CustomBufKind::Uniform,
                size_bytes: 16,
                initial_floats: vec![0.5, 0.0, 0.0, 0.0],
            }],
            passes: vec![CustomPassDesc {
                id: "pass0".to_string(),
                kind: CustomPassKind::Compute {
                    workgroup_mode: CustomWorkgroupMode::TextureTiles8x8,
                },
                shader_uri: "res://shaders/test.wgsl".to_string(),
                inline_wgsl: None,
                entry_point: "main".to_string(),
                bindings: vec![
                    CustomBindingRef::EngineFrameUniform,
                    CustomBindingRef::EngineTex("scene_hdr".to_string()),
                    CustomBindingRef::LocalPrevTex("hist".to_string()),
                    CustomBindingRef::ParamBuf("params".to_string()),
                    CustomBindingRef::EngineTarget("scene_hdr".to_string()),
                ],
                color_targets: Vec::new(),
            }],
        };

        let ron_text = ron::ser::to_string_pretty(&spec, Default::default()).unwrap();
        let ron_back: CustomRenderGraphSpec = ron::from_str(&ron_text).unwrap();
        assert_eq!(ron_back, spec);

        let json_text = serde_json::to_string(&spec).unwrap();
        let json_back: CustomRenderGraphSpec = serde_json::from_str(&json_text).unwrap();
        assert_eq!(json_back, spec);
    }
}
