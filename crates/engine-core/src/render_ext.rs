use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}
fn default_fps_24() -> f32 {
    24.0
}

/// Texture pixel format for runtime `DynamicTexturePool` & Custom RenderGraph transient textures.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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

