//! Cross-platform target descriptors, display safe-area metrics, and GPU quality tiers.

use serde::{Deserialize, Serialize};

/// Canonical runtime / export target platform.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PlatformKind {
    Windows,
    MacOs,
    Linux,
    Web,
    Android,
    Ios,
}

impl PlatformKind {
    /// Detect the compiled host/target platform at compile time.
    pub const fn current() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self::Web
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "windows"))]
        {
            Self::Windows
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
        {
            Self::MacOs
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "android"))]
        {
            Self::Android
        }
        #[cfg(all(not(target_arch = "wasm32"), target_os = "ios"))]
        {
            Self::Ios
        }
        #[cfg(all(
            not(target_arch = "wasm32"),
            not(target_os = "windows"),
            not(target_os = "macos"),
            not(target_os = "android"),
            not(target_os = "ios")
        ))]
        {
            Self::Linux
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::MacOs => "macos",
            Self::Linux => "linux",
            Self::Web => "web",
            Self::Android => "android",
            Self::Ios => "ios",
        }
    }

    pub const fn is_mobile(self) -> bool {
        matches!(self, Self::Android | Self::Ios)
    }

    pub const fn is_web(self) -> bool {
        matches!(self, Self::Web)
    }
}

/// GPU rendering quality tier for scaling gracefully across Desktop, WebGPU, and Mobile GPUs.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RenderQualityTier {
    /// Full desktop fidelity (full-res shadows, full volumetric pass, full MPM particle cap).
    #[default]
    High,
    /// Balanced WebGPU / integrated GPU tier (moderate shadow res, tuned volume marching).
    Medium,
    /// Bandwidth-conscious mobile GPU tier (half-res volume/shadows, reduced MPM particle budget).
    Mobile,
}

impl RenderQualityTier {
    pub const fn default_for_platform(platform: PlatformKind) -> Self {
        match platform {
            PlatformKind::Android | PlatformKind::Ios => Self::Mobile,
            PlatformKind::Web => Self::Medium,
            PlatformKind::Windows | PlatformKind::MacOs | PlatformKind::Linux => Self::High,
        }
    }

    /// Recommended maximum MPM particle count budget for this quality tier.
    pub const fn max_mpm_particles(self) -> u32 {
        match self {
            Self::High => 131_072,
            Self::Medium => 49_152,
            Self::Mobile => 16_384,
        }
    }

    /// Scale factor applied to internal volumetric raymarch resolution.
    pub const fn volume_resolution_scale(self) -> f32 {
        match self {
            Self::High => 1.0,
            Self::Medium => 0.75,
            Self::Mobile => 0.5,
        }
    }
}

/// Display safe-area insets in logical pixels (notch / dynamic island / gesture bar).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SafeAreaInsets {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

/// Live platform metrics passed from the windowing host (Desktop / Web / Mobile) to runtime & UI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PlatformMetrics {
    pub platform: PlatformKind,
    pub quality_tier: RenderQualityTier,
    pub scale_factor: f32,
    pub safe_area: SafeAreaInsets,
    pub is_touch_primary: bool,
    pub supports_pointer_lock: bool,
}

impl Default for PlatformMetrics {
    fn default() -> Self {
        let platform = PlatformKind::current();
        Self {
            platform,
            quality_tier: RenderQualityTier::default_for_platform(platform),
            scale_factor: 1.0,
            safe_area: SafeAreaInsets::default(),
            is_touch_primary: platform.is_mobile(),
            supports_pointer_lock: !platform.is_mobile(),
        }
    }
}
