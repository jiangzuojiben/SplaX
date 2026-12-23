use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

pub use engine_core::render_settings::{
    AnimMode, AssetId, FootprintShape, LitEdgeMode, MAX_SEMANTIC_MOTION_SLOTS,
    MaterialDitherRule, NormalMapProjection, NormalMapSpace, SEMANTIC_MOTION_SLOT_BASE,
    SemanticMotionKind, VolumeStylizeMode, VolumetricFogSettings, decode_semantic_motion_slot,
    encode_semantic_motion_slot,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SortMode {
    CpuCounting,
    GpuRadix,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DitherMode {
    None = 0,
    Bayer4x4 = 1,
    Bayer8x8 = 2,
    Checker = 3,
    Diagonal = 4,
    BlueNoise = 5,
}

impl DitherMode {
    pub const ALL: [DitherMode; 6] = [
        DitherMode::None,
        DitherMode::Bayer4x4,
        DitherMode::Bayer8x8,
        DitherMode::Checker,
        DitherMode::Diagonal,
        DitherMode::BlueNoise,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DitherMode::None => "None",
            DitherMode::Bayer4x4 => "Bayer 4x4",
            DitherMode::Bayer8x8 => "Bayer 8x8",
            DitherMode::Checker => "Checkerboard",
            DitherMode::Diagonal => "Diagonal Hatch",
            DitherMode::BlueNoise => "Blue Noise 64x64",
        }
    }
}

/// High-level UE5/Unity category grouping for `DebugView` menus & CLI help.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DebugViewCategory {
    Composite,
    DirectLighting,
    IndirectGi,
    Lookdev,
    GBufferMaterial,
    DiagnosticsAndVolume,
}

impl DebugViewCategory {
    pub const ALL: &'static [Self] = &[
        Self::Composite,
        Self::DirectLighting,
        Self::IndirectGi,
        Self::Lookdev,
        Self::GBufferMaterial,
        Self::DiagnosticsAndVolume,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Composite => "Composite & PostFX",
            Self::DirectLighting => "Direct Lighting",
            Self::IndirectGi => "Indirect Lighting & GI",
            Self::Lookdev => "Lighting Lookdev",
            Self::GBufferMaterial => "G-Buffer & Material",
            Self::DiagnosticsAndVolume => "Exposure, Sim & Volume",
        }
    }
}

/// Optional color-ramp legend item for Viewport overlay legends.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DebugLegendEntry {
    pub rgb: [u8; 3],
    pub label: &'static str,
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DebugView {
    // ── Legacy 0..=17 (preserved 1:1 for backward compatibility) ──
    Final = 0,
    RawSplats = 1,
    Normals = 2,
    Depth = 3,
    KindId = 4,
    MpmVelocity = 5,
    MpmStress = 6,
    Shadows = 7,
    Ao = 8,
    IndirectGi = 9,
    Reflections = 10,
    VolumeSegments = 11,
    VolumeShadows = 12,
    VolumeAdaptiveGroups = 13,
    VolumeDensity = 14,
    VolSplatTransmittance = 15,
    VolSplatOverdraw = 16,
    Clay = 17,

    // ── Direct Lighting (18..=22) ──
    DirectLighting = 18,
    DirectDiffuse = 19,
    DirectSpecular = 20,
    ShadowCascades = 21,
    LightComplexity = 22,

    // ── Indirect Lighting & GI Breakdown (23..=28; discriminant 26 reserved legacy Ssgi) ──
    IndirectLighting = 23,
    SkyIbl = 24,
    SurfelVct = 25,
    Ssr = 27,
    BentNormals = 28,

    // ── Lighting Lookdev (29..=30) ──
    LightingOnly = 29,
    DetailLighting = 30,

    // ── G-Buffer & Material Channels (31..=37) ──
    BaseColor = 31,
    Roughness = 32,
    Metallic = 33,
    MaterialAo = 34,
    Emissive = 35,
    ShadingModel = 36,
    PbrValidator = 37,

    // ── PostFX, Exposure & Safety (38..=42) ──
    PreTonemapHdr = 38,
    Bloom = 39,
    FalseColorExposure = 40,
    NanInfDetector = 41,
    #[serde(alias = "ssrc", alias = "ssgi")]
    WorldRc = 42,

    // ── Water Diagnostics (43..=46) ──
    WaterDepth = 43,
    WaterNormals = 44,
    WaterRefraction = 45,
    WaterReflection = 46,

    // ── Environment Chemistry Diagnostics (47) ──
    ChemistryField = 47,

    // ── LOD & HLOD Diagnostics (48..=49) ──
    LodLevel = 48,
    HlodClusters = 49,

    // ── World RC / GI Diagnostics (50..=55) ──
    GiSkyTransmittance = 50,
    GiProbeConfidence = 51,
    GiVariance = 52,
    GiBvhExhaustion = 53,
    GiBounceCacheMiss = 54,
    GiSurfacePatchId = 55,

    // ── RT Shadow Adaptive Ray Diagnostics (56) ──
    ShadowAdaptiveSpp = 56,
}

impl DebugView {
    pub const ALL: [DebugView; 56] = [
        DebugView::Final,
        DebugView::RawSplats,
        DebugView::PreTonemapHdr,
        DebugView::Bloom,
        DebugView::DirectLighting,
        DebugView::DirectDiffuse,
        DebugView::DirectSpecular,
        DebugView::Shadows,
        DebugView::ShadowCascades,
        DebugView::ShadowAdaptiveSpp,
        DebugView::LightComplexity,
        DebugView::IndirectLighting,
        DebugView::IndirectGi,
        DebugView::Reflections,
        DebugView::SkyIbl,
        DebugView::SurfelVct,
        DebugView::WorldRc,
        DebugView::GiSkyTransmittance,
        DebugView::GiProbeConfidence,
        DebugView::GiVariance,
        DebugView::GiBvhExhaustion,
        DebugView::GiBounceCacheMiss,
        DebugView::GiSurfacePatchId,
        DebugView::Ssr,
        DebugView::Ao,
        DebugView::BentNormals,
        DebugView::Clay,
        DebugView::LightingOnly,
        DebugView::DetailLighting,
        DebugView::BaseColor,
        DebugView::Normals,
        DebugView::Roughness,
        DebugView::Metallic,
        DebugView::MaterialAo,
        DebugView::Emissive,
        DebugView::ShadingModel,
        DebugView::PbrValidator,
        DebugView::Depth,
        DebugView::KindId,
        DebugView::FalseColorExposure,
        DebugView::NanInfDetector,
        DebugView::MpmVelocity,
        DebugView::MpmStress,
        DebugView::VolumeSegments,
        DebugView::VolumeShadows,
        DebugView::VolumeAdaptiveGroups,
        DebugView::VolumeDensity,
        DebugView::VolSplatTransmittance,
        DebugView::VolSplatOverdraw,
        DebugView::WaterDepth,
        DebugView::WaterNormals,
        DebugView::WaterRefraction,
        DebugView::WaterReflection,
        DebugView::ChemistryField,
        DebugView::LodLevel,
        DebugView::HlodClusters,
    ];

    pub fn category(self) -> DebugViewCategory {
        match self {
            Self::Final | Self::RawSplats | Self::PreTonemapHdr | Self::Bloom => {
                DebugViewCategory::Composite
            }
            Self::DirectLighting
            | Self::DirectDiffuse
            | Self::DirectSpecular
            | Self::Shadows
            | Self::ShadowCascades
            | Self::ShadowAdaptiveSpp
            | Self::LightComplexity => DebugViewCategory::DirectLighting,
            Self::IndirectLighting
            | Self::IndirectGi
            | Self::Reflections
            | Self::SkyIbl
            | Self::SurfelVct
            | Self::WorldRc
            | Self::GiSkyTransmittance
            | Self::GiProbeConfidence
            | Self::GiVariance
            | Self::GiBvhExhaustion
            | Self::GiBounceCacheMiss
            | Self::GiSurfacePatchId
            | Self::Ssr
            | Self::Ao
            | Self::BentNormals => DebugViewCategory::IndirectGi,
            Self::Clay | Self::LightingOnly | Self::DetailLighting => DebugViewCategory::Lookdev,
            Self::BaseColor
            | Self::Normals
            | Self::Roughness
            | Self::Metallic
            | Self::MaterialAo
            | Self::Emissive
            | Self::ShadingModel
            | Self::PbrValidator
            | Self::Depth
            | Self::KindId => DebugViewCategory::GBufferMaterial,
            Self::FalseColorExposure
            | Self::NanInfDetector
            | Self::MpmVelocity
            | Self::MpmStress
            | Self::VolumeSegments
            | Self::VolumeShadows
            | Self::VolumeAdaptiveGroups
            | Self::VolumeDensity
            | Self::VolSplatTransmittance
            | Self::VolSplatOverdraw
            | Self::WaterDepth
            | Self::WaterNormals
            | Self::WaterRefraction
            | Self::WaterReflection
            | Self::ChemistryField
            | Self::LodLevel
            | Self::HlodClusters => DebugViewCategory::DiagnosticsAndVolume,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Final => "Final Pixel Art",
            Self::RawSplats => "Raw Splats (No Post)",
            Self::PreTonemapHdr => "Pre-Tonemap HDR",
            Self::Bloom => "Bloom Contribution",
            Self::DirectLighting => "Direct Lighting (Total)",
            Self::DirectDiffuse => "Direct Diffuse",
            Self::DirectSpecular => "Direct Specular",
            Self::Shadows => "Shadow Visibility",
            Self::ShadowCascades => "CSM Shadow Cascades",
            Self::ShadowAdaptiveSpp => "Shadow Adaptive SPP Heatmap",
            Self::LightComplexity => "Light Complexity (Froxel)",
            Self::IndirectLighting => "Indirect Lighting (Total)",
            Self::IndirectGi => "Indirect Diffuse (GI)",
            Self::Reflections => "Indirect Specular (Reflections)",
            Self::SkyIbl => "Sky IBL Only",
            Self::SurfelVct => "Near GI (SSILVB)",
            Self::WorldRc => "World 3D RC (Radiance Cascades)",
            Self::GiSkyTransmittance => "GI Sky Transmittance",
            Self::GiProbeConfidence => "GI Probe Confidence & Sky Fallback",
            Self::GiVariance => "GI Temporal Luminance Variance",
            Self::GiBvhExhaustion => "GI BVH Traversal Exhaustion",
            Self::GiBounceCacheMiss => "GI Multi-Bounce Cache Miss",
            Self::GiSurfacePatchId => "GI Surface Cache Patch ID",
            Self::Ssr => "Hi-Z SSR Only",
            Self::Ao => "Hybrid AO (Voxel + GTAO)",
            Self::BentNormals => "Bent Normals",
            Self::Clay => "Clay Lighting (No Albedo)",
            Self::LightingOnly => "Lighting Only (Pure Irradiance)",
            Self::DetailLighting => "Detail Lighting (0.18 Grey)",
            Self::BaseColor => "Base Color (Albedo)",
            Self::Normals => "Surface Normals",
            Self::Roughness => "Roughness",
            Self::Metallic => "Metallic",
            Self::MaterialAo => "Material AO",
            Self::Emissive => "Emissive",
            Self::ShadingModel => "Shading Model ID",
            Self::PbrValidator => "PBR Albedo Validator",
            Self::Depth => "Linear Depth",
            Self::KindId => "Entity / Kind ID",
            Self::FalseColorExposure => "False Color Exposure (EV)",
            Self::NanInfDetector => "NaN / Inf Detector",
            Self::MpmVelocity => "MPM Velocity Heatmap",
            Self::MpmStress => "MPM Stress / J Heatmap",
            Self::VolumeSegments => "Volume Segments (Smolder)",
            Self::VolumeShadows => "Volumetric Shadows (4-Moment)",
            Self::VolumeAdaptiveGroups => "Volume Adaptive Groups",
            Self::VolumeDensity => "Volume Integrated Density",
            Self::VolSplatTransmittance => "Volumetric Gaussian Transmittance",
            Self::VolSplatOverdraw => "Volumetric Gaussian Overdraw",
            Self::WaterDepth => "Water Optical Depth & Shoreline",
            Self::WaterNormals => "Water Wave Normals (FFT + Ripples)",
            Self::WaterRefraction => "Water Refraction & Caustics",
            Self::WaterReflection => "Water Reflections (SSR + Surfel + Sky)",
            Self::ChemistryField => "Chemistry Field Heatmap (8-Ch)",
            Self::LodLevel => "LOD Level & Density Heatmap",
            Self::HlodClusters => "HLOD Clusters & Proxies",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Final => "Final",
            Self::RawSplats => "Raw",
            Self::PreTonemapHdr => "Pre-TM HDR",
            Self::Bloom => "Bloom",
            Self::DirectLighting => "Direct",
            Self::DirectDiffuse => "Direct Diff",
            Self::DirectSpecular => "Direct Spec",
            Self::Shadows => "Shadows",
            Self::ShadowCascades => "CSM Cascades",
            Self::ShadowAdaptiveSpp => "Shadow SPP",
            Self::LightComplexity => "Light Cplx",
            Self::IndirectLighting => "Indirect",
            Self::IndirectGi => "Indirect GI",
            Self::Reflections => "Reflections",
            Self::SkyIbl => "Sky IBL",
            Self::SurfelVct => "Near GI (SSIL)",
            Self::WorldRc => "World 3D RC",
            Self::GiSkyTransmittance => "GI Sky Trans",
            Self::GiProbeConfidence => "GI Conf",
            Self::GiVariance => "GI Variance",
            Self::GiBvhExhaustion => "GI BVH Exh",
            Self::GiBounceCacheMiss => "GI Bounce Miss",
            Self::GiSurfacePatchId => "GI Patch ID",
            Self::Ssr => "SSR",
            Self::Ao => "Hybrid AO",
            Self::BentNormals => "Bent Norm",
            Self::Clay => "Clay",
            Self::LightingOnly => "Lighting Only",
            Self::DetailLighting => "Detail Light",
            Self::BaseColor => "Base Color",
            Self::Normals => "Normals",
            Self::Roughness => "Roughness",
            Self::Metallic => "Metallic",
            Self::MaterialAo => "Mat AO",
            Self::Emissive => "Emissive",
            Self::ShadingModel => "Shading ID",
            Self::PbrValidator => "PBR Valid",
            Self::Depth => "Depth",
            Self::KindId => "Kind ID",
            Self::FalseColorExposure => "EV Heatmap",
            Self::NanInfDetector => "NaN / Inf",
            Self::MpmVelocity => "MPM Vel",
            Self::MpmStress => "MPM Stress",
            Self::VolumeSegments => "Vol Seg",
            Self::VolumeShadows => "Vol Shadow",
            Self::VolumeAdaptiveGroups => "Vol Groups",
            Self::VolumeDensity => "Vol Density",
            Self::VolSplatTransmittance => "Vol Trans",
            Self::VolSplatOverdraw => "Vol Overdraw",
            Self::WaterDepth => "Water Depth",
            Self::WaterNormals => "Water Norm",
            Self::WaterRefraction => "Water Refr",
            Self::WaterReflection => "Water Refl",
            Self::ChemistryField => "Chem Field",
            Self::LodLevel => "LOD Level",
            Self::HlodClusters => "HLOD Cells",
        }
    }

    /// Parse canonical name or ergonomic CVar/CLI alias (case-insensitive).
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "final" | "lit" => Some(Self::Final),
            "raw" | "raw_splats" | "unlit" => Some(Self::RawSplats),
            "pre_tonemap" | "pre_tonemap_hdr" | "hdr" => Some(Self::PreTonemapHdr),
            "bloom" => Some(Self::Bloom),
            "direct" | "direct_lighting" | "direct_light" => Some(Self::DirectLighting),
            "direct_diffuse" | "direct_diff" => Some(Self::DirectDiffuse),
            "direct_specular" | "direct_spec" => Some(Self::DirectSpecular),
            "shadows" | "shadow" => Some(Self::Shadows),
            "cascades" | "csm" | "shadow_cascades" => Some(Self::ShadowCascades),
            "shadow_spp" | "shadow_adaptive_spp" | "adaptive_spp" | "rt_shadow_spp" => {
                Some(Self::ShadowAdaptiveSpp)
            }
            "light_complexity" | "complexity" | "froxel" => Some(Self::LightComplexity),
            "indirect" | "indirect_lighting" | "indirect_light" => Some(Self::IndirectLighting),
            "gi" | "indirect_gi" | "indirect_diffuse" => Some(Self::IndirectGi),
            "reflections" | "indirect_specular" | "refl" => Some(Self::Reflections),
            "sky" | "sky_ibl" | "ibl" => Some(Self::SkyIbl),
            "vct" | "surfel_vct" | "surfel" | "ssil" | "near_gi" => Some(Self::SurfelVct),
            "world_rc" | "world_3d_rc" | "wrc" | "radiance_cascades" | "rc" | "ssrc"
            | "2.5d_ssrc" | "ssgi" => Some(Self::WorldRc),
            "gi_sky_transmittance" | "gi_sky_trans" | "sky_trans" => Some(Self::GiSkyTransmittance),
            "gi_probe_confidence" | "gi_conf" | "probe_conf" => Some(Self::GiProbeConfidence),
            "gi_variance" | "gi_var" => Some(Self::GiVariance),
            "gi_bvh_exhaustion" | "gi_bvh_exh" | "bvh_exh" => Some(Self::GiBvhExhaustion),
            "gi_bounce_cache_miss" | "gi_bounce_miss" | "bounce_miss" => {
                Some(Self::GiBounceCacheMiss)
            }
            "gi_surface_patch_id" | "gi_patch_id" | "surface_patch_id" | "patch_id" => {
                Some(Self::GiSurfacePatchId)
            }
            "ssr" => Some(Self::Ssr),
            "ao" | "hybrid_ao" => Some(Self::Ao),
            "bent" | "bent_normals" | "bent_normal" => Some(Self::BentNormals),
            "clay" => Some(Self::Clay),
            "lighting_only" => Some(Self::LightingOnly),
            "detail_lighting" | "detail" => Some(Self::DetailLighting),
            "base_color" | "albedo" => Some(Self::BaseColor),
            "normals" | "normal" => Some(Self::Normals),
            "roughness" | "rough" => Some(Self::Roughness),
            "metallic" | "metal" => Some(Self::Metallic),
            "material_ao" | "mat_ao" => Some(Self::MaterialAo),
            "emissive" => Some(Self::Emissive),
            "shading_model" | "shading" => Some(Self::ShadingModel),
            "pbr_validator" | "validator" => Some(Self::PbrValidator),
            "depth" => Some(Self::Depth),
            "kind" | "kind_id" => Some(Self::KindId),
            "ev" | "exposure" | "false_color" | "false_color_exposure" => {
                Some(Self::FalseColorExposure)
            }
            "nan" | "nan_inf" | "nan_inf_detector" => Some(Self::NanInfDetector),
            "mpm_vel" | "mpm_velocity" => Some(Self::MpmVelocity),
            "mpm_stress" => Some(Self::MpmStress),
            "volume_segments" => Some(Self::VolumeSegments),
            "volume_shadows" => Some(Self::VolumeShadows),
            "volume_groups" | "volume_adaptive_groups" => Some(Self::VolumeAdaptiveGroups),
            "volume_density" => Some(Self::VolumeDensity),
            "vol_splat_transmittance" | "vol_trans" => Some(Self::VolSplatTransmittance),
            "vol_splat_overdraw" | "vol_overdraw" => Some(Self::VolSplatOverdraw),
            "water_depth" => Some(Self::WaterDepth),
            "water_normals" | "water_normal" => Some(Self::WaterNormals),
            "water_refraction" | "water_caustics" => Some(Self::WaterRefraction),
            "water_reflection" | "water_ssr" => Some(Self::WaterReflection),
            "lod" | "lod_level" | "lod_heatmap" => Some(Self::LodLevel),
            "hlod" | "hlod_clusters" | "hlod_cells" => Some(Self::HlodClusters),
            "chemistry" | "chem" | "chem_field" | "chemistry_field" | "chem_heatmap" => {
                Some(Self::ChemistryField)
            }
            _ => None,
        }
    }

    /// True if this view is resolved purely from G-Buffer and allows RenderGraph to cull
    /// Shadows / AO / Deferred PBR / GI / SSR / Bloom passes!
    pub fn is_gbuffer_only(self) -> bool {
        matches!(
            self,
            Self::RawSplats
                | Self::Normals
                | Self::Depth
                | Self::KindId
                | Self::MpmVelocity
                | Self::MpmStress
                | Self::BaseColor
                | Self::Roughness
                | Self::Metallic
                | Self::MaterialAo
                | Self::ShadingModel
                | Self::PbrValidator
                | Self::ChemistryField
                | Self::LodLevel
                | Self::HlodClusters
        )
    }

    /// True if this view needs ONLY `deferred_pbr` (`direct_hdr`) and can cull GI / SSR / Bloom!
    pub fn is_direct_only(self) -> bool {
        matches!(
            self,
            Self::Shadows
                | Self::DirectLighting
                | Self::DirectDiffuse
                | Self::DirectSpecular
                | Self::ShadowCascades
                | Self::ShadowAdaptiveSpp
                | Self::LightComplexity
                | Self::Emissive
        )
    }

    /// True if this view needs ONLY `hybrid_ao` (`ao_bent`) and can cull Direct / GI / Bloom!
    pub fn is_ao_only(self) -> bool {
        matches!(self, Self::Ao | Self::BentNormals)
    }

    /// True if this view visualizes water optical channels.
    pub fn is_water_debug(self) -> bool {
        matches!(
            self,
            Self::WaterDepth
                | Self::WaterNormals
                | Self::WaterRefraction
                | Self::WaterReflection
        )
    }

    /// True if this view reads the Smolder / Volumetric debug texture.
    pub fn is_volume_debug(self) -> bool {
        matches!(
            self,
            Self::VolumeSegments
                | Self::VolumeShadows
                | Self::VolumeAdaptiveGroups
                | Self::VolumeDensity
                | Self::VolSplatTransmittance
                | Self::VolSplatOverdraw
        )
    }

    /// Optional viewport legend color swatches explaining heatmap / diagnostic colors.
    pub fn legend(self) -> &'static [DebugLegendEntry] {
        match self {
            Self::LightComplexity => &[
                DebugLegendEntry { rgb: [20, 40, 120], label: "0 Lights" },
                DebugLegendEntry { rgb: [30, 175, 95], label: "1-2 Lights" },
                DebugLegendEntry { rgb: [235, 200, 45], label: "3-5 Lights" },
                DebugLegendEntry { rgb: [235, 75, 40], label: "6-10 Lights" },
                DebugLegendEntry { rgb: [255, 240, 255], label: "12+ Hotspot" },
            ],
            Self::ShadowCascades => &[
                DebugLegendEntry { rgb: [65, 225, 110], label: "Cascade 0 (Near)" },
                DebugLegendEntry { rgb: [70, 155, 255], label: "Cascade 1 (Far)" },
                DebugLegendEntry { rgb: [235, 75, 75], label: "Outside CSM" },
            ],
            Self::ShadowAdaptiveSpp => &[
                DebugLegendEntry { rgb: [45, 72, 130], label: "0 spp (Back-face)" },
                DebugLegendEntry { rgb: [52, 196, 110], label: "1 spp (Converged)" },
                DebugLegendEntry { rgb: [245, 200, 50], label: "2 spp (Penumbra)" },
                DebugLegendEntry { rgb: [240, 110, 42], label: "4 spp (Boost / Disocc)" },
                DebugLegendEntry { rgb: [245, 45, 195], label: "8 spp (Burst / Offline)" },
            ],
            Self::PbrValidator => &[
                DebugLegendEntry { rgb: [55, 115, 255], label: "Too Dark (<0.02)" },
                DebugLegendEntry { rgb: [135, 135, 135], label: "Physically Valid" },
                DebugLegendEntry { rgb: [255, 55, 55], label: "Too Bright (>0.90)" },
            ],
            Self::ShadingModel => &[
                DebugLegendEntry { rgb: [185, 195, 210], label: "DefaultLit" },
                DebugLegendEntry { rgb: [255, 150, 130], label: "Subsurface" },
                DebugLegendEntry { rgb: [85, 215, 100], label: "Foliage" },
                DebugLegendEntry { rgb: [85, 195, 255], label: "ClearCoat" },
                DebugLegendEntry { rgb: [220, 150, 255], label: "Cloth" },
                DebugLegendEntry { rgb: [255, 230, 90], label: "Unlit" },
                DebugLegendEntry { rgb: [110, 240, 220], label: "VolMedia" },
            ],
            Self::FalseColorExposure => &[
                DebugLegendEntry { rgb: [35, 25, 120], label: "-4 EV (Shadow)" },
                DebugLegendEntry { rgb: [40, 145, 235], label: "-2 EV" },
                DebugLegendEntry { rgb: [65, 210, 105], label: "0 EV (18% Mid)" },
                DebugLegendEntry { rgb: [245, 215, 55], label: "+2 EV" },
                DebugLegendEntry { rgb: [245, 85, 35], label: "+4 EV" },
                DebugLegendEntry { rgb: [255, 255, 255], label: "+6 EV (Clip)" },
            ],
            Self::NanInfDetector => &[
                DebugLegendEntry { rgb: [255, 0, 255], label: "NaN / Inf Detected!" },
                DebugLegendEntry { rgb: [90, 96, 108], label: "Finite (Clean)" },
            ],
            Self::LodLevel => &[
                DebugLegendEntry { rgb: [52, 196, 110], label: "LOD 0 (Full)" },
                DebugLegendEntry { rgb: [72, 164, 250], label: "LOD 1 (4x)" },
                DebugLegendEntry { rgb: [245, 200, 58], label: "LOD 2 (16x)" },
                DebugLegendEntry { rgb: [238, 92, 54], label: "LOD 3+ (64x)" },
                DebugLegendEntry { rgb: [185, 110, 245], label: "Prefix Sparse" },
            ],
            Self::HlodClusters => &[
                DebugLegendEntry { rgb: [115, 130, 148], label: "Source Entity" },
                DebugLegendEntry { rgb: [64, 214, 152], label: "HLOD 0 Proxy" },
                DebugLegendEntry { rgb: [250, 178, 55], label: "HLOD 1 Proxy" },
                DebugLegendEntry { rgb: [240, 82, 122], label: "HLOD 2+ Proxy" },
            ],
            Self::GiSkyTransmittance => &[
                DebugLegendEntry { rgb: [18, 22, 34], label: "0% Sky (Occluded)" },
                DebugLegendEntry { rgb: [75, 155, 220], label: "50% Sky" },
                DebugLegendEntry { rgb: [235, 248, 255], label: "100% Open Sky" },
            ],
            Self::GiProbeConfidence => &[
                DebugLegendEntry { rgb: [255, 45, 215], label: "Sky Fallback (No Probe)" },
                DebugLegendEntry { rgb: [245, 165, 45], label: "Low Confidence / Atlas" },
                DebugLegendEntry { rgb: [55, 210, 125], label: "Valid Sparse Probe" },
                DebugLegendEntry { rgb: [70, 175, 255], label: "Converged Static Probe" },
            ],
            Self::GiVariance => &[
                DebugLegendEntry { rgb: [22, 42, 118], label: "Low Variance (Converged)" },
                DebugLegendEntry { rgb: [42, 195, 110], label: "Moderate Variance" },
                DebugLegendEntry { rgb: [245, 200, 50], label: "High Variance" },
                DebugLegendEntry { rgb: [245, 65, 45], label: "Aperture / Firefly Hotspot" },
            ],
            Self::GiBvhExhaustion => &[
                DebugLegendEntry { rgb: [30, 155, 90], label: "0% Truncated" },
                DebugLegendEntry { rgb: [245, 195, 45], label: "25% Truncated" },
                DebugLegendEntry { rgb: [245, 55, 45], label: "50%+ Budget Exhausted" },
            ],
            Self::GiBounceCacheMiss => &[
                DebugLegendEntry { rgb: [35, 165, 110], label: "0% Miss (Cache Hit)" },
                DebugLegendEntry { rgb: [245, 185, 50], label: "50% Miss" },
                DebugLegendEntry { rgb: [240, 55, 95], label: "100% Off-Screen Miss" },
            ],
            Self::GiSurfacePatchId => &[
                DebugLegendEntry { rgb: [90, 210, 175], label: "SC0 / SC1 Patch ID (Hash)" },
                DebugLegendEntry { rgb: [42, 48, 64], label: "World RC Far-Field Fallback" },
            ],
            Self::ChemistryField => &[
                DebugLegendEntry { rgb: [76, 168, 82], label: "Fuel (Grass)" },
                DebugLegendEntry { rgb: [82, 48, 102], label: "Oil Slick" },
                DebugLegendEntry { rgb: [28, 108, 218], label: "Water (Wet)" },
                DebugLegendEntry { rgb: [182, 244, 255], label: "Frost / Ice" },
                DebugLegendEntry { rgb: [255, 190, 56], label: "Fire / Heat" },
                DebugLegendEntry { rgb: [24, 22, 24], label: "Char / Ash" },
                DebugLegendEntry { rgb: [152, 224, 255], label: "Electric Arc" },
                DebugLegendEntry { rgb: [112, 122, 136], label: "Metal Cond." },
            ],
            _ => &[],
        }
    }
}

fn default_true() -> bool {
    true
}

/// Real-time Lighting & PostFX channel isolation switches (Unity/UE5 Show Flags).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RenderShowFlags {
    #[serde(default = "default_true")]
    pub direct_sun: bool,
    #[serde(default = "default_true")]
    pub local_lights: bool,
    #[serde(default = "default_true")]
    pub sky_ibl: bool,
    #[serde(default = "default_true")]
    pub surfel_vct: bool,
    #[serde(default = "default_true")]
    pub ssr: bool,
    #[serde(default = "default_true", alias = "ssrc")]
    pub world_rc: bool,
    #[serde(default = "default_true")]
    pub hybrid_ao: bool,
    #[serde(default = "default_true")]
    pub emissive: bool,
    #[serde(default = "default_true")]
    pub bloom: bool,
    #[serde(default = "default_true")]
    pub volumetrics: bool,
}

impl Default for RenderShowFlags {
    fn default() -> Self {
        Self {
            direct_sun: true,
            local_lights: true,
            sky_ibl: true,
            surfel_vct: true,
            ssr: true,
            world_rc: true,
            hybrid_ao: true,
            emissive: true,
            bloom: true,
            volumetrics: true,
        }
    }
}

impl RenderShowFlags {
    pub const BIT_DIRECT_SUN: u32 = 1 << 0;
    pub const BIT_LOCAL_LIGHTS: u32 = 1 << 1;
    pub const BIT_SKY_IBL: u32 = 1 << 2;
    pub const BIT_SURFEL_VCT: u32 = 1 << 3;
    // Bit `1 << 4` reserved legacy `SSGI` (keep bit layout intact for GPU shaders).
    pub const BIT_SSR: u32 = 1 << 5;
    pub const BIT_HYBRID_AO: u32 = 1 << 6;
    pub const BIT_EMISSIVE: u32 = 1 << 7;
    pub const BIT_BLOOM: u32 = 1 << 8;
    pub const BIT_VOLUMETRICS: u32 = 1 << 9;
    pub const BIT_WORLD_RC: u32 = 1 << 10;
    pub const ALL_MASK: u32 = Self::BIT_DIRECT_SUN
        | Self::BIT_LOCAL_LIGHTS
        | Self::BIT_SKY_IBL
        | Self::BIT_SURFEL_VCT
        | Self::BIT_SSR
        | Self::BIT_HYBRID_AO
        | Self::BIT_EMISSIVE
        | Self::BIT_BLOOM
        | Self::BIT_VOLUMETRICS
        | Self::BIT_WORLD_RC;

    pub fn to_bitmask(self) -> u32 {
        let mut m = 0u32;
        if self.direct_sun { m |= Self::BIT_DIRECT_SUN; }
        if self.local_lights { m |= Self::BIT_LOCAL_LIGHTS; }
        if self.sky_ibl { m |= Self::BIT_SKY_IBL; }
        if self.surfel_vct { m |= Self::BIT_SURFEL_VCT; }
        if self.ssr { m |= Self::BIT_SSR; }
        if self.hybrid_ao { m |= Self::BIT_HYBRID_AO; }
        if self.emissive { m |= Self::BIT_EMISSIVE; }
        if self.bloom { m |= Self::BIT_BLOOM; }
        if self.volumetrics { m |= Self::BIT_VOLUMETRICS; }
        if self.world_rc { m |= Self::BIT_WORLD_RC; }
        m
    }

    pub fn all_enabled(self) -> bool {
        self.to_bitmask() == Self::ALL_MASK
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DebugQuadPreset {
    #[default]
    Lighting = 0,
    Material = 1,
    GiBreakdown = 2,
}

impl DebugQuadPreset {
    pub const ALL: &'static [Self] = &[Self::Lighting, Self::Material, Self::GiBreakdown];

    pub fn label(self) -> &'static str {
        match self {
            Self::Lighting => "Lighting (Final | Direct | Indirect | Hybrid AO)",
            Self::Material => "Material (BaseColor | Normals | Roughness | Metallic)",
            Self::GiBreakdown => "GI Breakdown (Final | Shadows | Indirect GI | Reflections)",
        }
    }

    pub fn quadrant_labels(self) -> [&'static str; 4] {
        match self {
            Self::Lighting => ["Final", "Direct Lighting", "Indirect Lighting", "Hybrid AO"],
            Self::Material => ["Base Color", "Surface Normals", "Roughness", "Metallic"],
            Self::GiBreakdown => ["Final", "Shadow Visibility", "Indirect GI", "Reflections"],
        }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DebugCompareMode {
    #[default]
    Single = 0,
    SplitScreen = 1,
    QuadOverview = 2,
}

/// Interactive Render Debugger state (UE5 Show Flags + Unity Material Overrides + Split/Quad Compare).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RenderDebugConfig {
    #[serde(default)]
    pub show_flags: RenderShowFlags,
    #[serde(default)]
    pub override_neutral_albedo: bool,
    #[serde(default)]
    pub override_roughness: Option<f32>,
    #[serde(default)]
    pub override_metallic: Option<f32>,
    #[serde(default)]
    pub compare_mode: DebugCompareMode,
    #[serde(default = "default_split_x")]
    pub split_x: f32,
    #[serde(default)]
    pub quad_preset: DebugQuadPreset,
    #[serde(default)]
    pub ev_bias: f32,
}

fn default_split_x() -> f32 {
    0.5
}

impl Default for RenderDebugConfig {
    fn default() -> Self {
        Self {
            show_flags: RenderShowFlags::default(),
            override_neutral_albedo: false,
            override_roughness: None,
            override_metallic: None,
            compare_mode: DebugCompareMode::Single,
            split_x: 0.5,
            quad_preset: DebugQuadPreset::Lighting,
            ev_bias: 0.0,
        }
    }
}

impl RenderDebugConfig {
    pub fn is_default_clean(&self) -> bool {
        self.show_flags.all_enabled()
            && !self.override_neutral_albedo
            && self.override_roughness.is_none()
            && self.override_metallic.is_none()
            && self.compare_mode == DebugCompareMode::Single
            && self.ev_bias.abs() < 1e-4
    }

    pub fn override_mask(&self) -> u32 {
        let mut m = 0u32;
        if self.override_neutral_albedo {
            m |= 1 << 0;
        }
        if self.override_roughness.is_some() {
            m |= 1 << 1;
        }
        if self.override_metallic.is_some() {
            m |= 1 << 2;
        }
        m
    }

    pub fn to_uniform_pair(&self) -> ([u32; 4], [f32; 4]) {
        let flags = [
            self.show_flags.to_bitmask(),
            self.override_mask(),
            self.compare_mode as u32,
            self.quad_preset as u32,
        ];
        let params = [
            self.split_x.clamp(0.05, 0.95),
            self.override_roughness.unwrap_or(0.5).clamp(0.04, 1.0),
            self.override_metallic.unwrap_or(0.0).clamp(0.0, 1.0),
            self.ev_bias.clamp(-6.0, 6.0),
        ];
        (flags, params)
    }
}

/// Compact 32-byte GPU uniform consumed by debug resolve passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RenderDebugUniform {
    pub flags: [u32; 4],
    pub params: [f32; 4],
}

/// Blending & anti-popping mode for Track B Native Volumetric Gaussian Splats.
/// Global Smolder Volumetric Rendering configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct VolumeSettings {
    pub enabled: bool,
    /// Raymarch step multiplier (`1.0` = nominal voxel step, `< 1.0` = finer, `> 1.0` = faster).
    pub step_scale: f32,
    /// Max raymarch steps per segment pass.
    pub max_steps: u32,
    /// Use Blue-Noise per-pixel jitter (false = Bayer 4x4 ordered jitter for retro pixel-art look).
    pub blue_noise_jitter: bool,
    /// Enable 4x4 workgroup Adaptive Sampling Groups (Full -> Half -> Quarter lighting share).
    pub adaptive_sampling: bool,
    /// Transmittance threshold below which a 4x4 group drops from Full to Half lighting rate.
    pub adaptive_half_threshold: f32,
    /// Transmittance threshold below which a 4x4 group drops from Half to Quarter lighting rate.
    pub adaptive_quarter_threshold: f32,
    /// Enable Smolder 4-Moment MBOIT Volumetric Shadow Maps (self-shadowing + scene soft shadows).
    pub volumetric_shadows: bool,
    /// Volumetric shadow atlas resolution (512 or 1024).
    pub shadow_atlas_res: u32,
    /// Use Mip 1 half-res bricks when available (low-VRAM scaling mode).
    pub use_mip1: bool,
    /// Multi-scattering GI intensity multiplier on volumes.
    pub gi_intensity: f32,
    /// Global optical extinction multiplier for Volumetric Gaussian Splats.
    pub vol_splat_density_scale: f32,
}

impl Default for VolumeSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            step_scale: 1.0,
            max_steps: 64,
            blue_noise_jitter: true,
            adaptive_sampling: true,
            adaptive_half_threshold: 0.55,
            adaptive_quarter_threshold: 0.22,
            volumetric_shadows: true,
            shadow_atlas_res: 1024,
            use_mip1: false,
            gi_intensity: 1.0,
            vol_splat_density_scale: 1.0,
        }
    }
}

/// Shadow filtering mode tailored to Pixel Gaussian Splatting & HD-2D.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ShadowFilterMode {
    CrispPixelSnapped = 0,
    BayerDithered = 1,
    /// Deterministic 16-tap Vogel Disk Soft PCF (zero blue-noise grain) + Voxel Cone Soft Shadow.
    #[default]
    SmoothPcf = 2,
    /// Percentage-Closer Soft Shadows (Blocker search -> Contact-hardening variable penumbra -> Soft Vogel PCF).
    Pcss = 3,
}

impl ShadowFilterMode {
    pub const ALL: [ShadowFilterMode; 4] = [
        ShadowFilterMode::CrispPixelSnapped,
        ShadowFilterMode::BayerDithered,
        ShadowFilterMode::SmoothPcf,
        ShadowFilterMode::Pcss,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::CrispPixelSnapped => "Crisp Pixel-Snapped",
            Self::BayerDithered => "Bayer 4x4 Dithered",
            Self::SmoothPcf => "Soft RT (Smooth)",
            Self::Pcss => "Soft RT (PCSS)",
        }
    }
}

/// Multi-tier real-time Global Illumination & Reflection quality level.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum GiTier {
    /// Tier 1 only: Sky L2 SH diffuse + Split-Sum GGX specular IBL.
    SkyShOnly = 0,
    /// Tier 1 + Tier 2: 3DGS Surfel Radiance Volume + 5-Cone Voxel Cone Tracing (zero noise, multi-bounce).
    SurfelVct = 1,
    /// Full stack: Sky SH/IBL + Anisotropic Surfel Clipmap VCT + World-Space 3D Radiance Cascades + Hi-Z SSR.
    #[default]
    #[serde(alias = "full_vct_ssgi_ssr", alias = "radiance_cascades")]
    WorldRcVctSsr = 2,
}

impl GiTier {
    pub const ALL: [GiTier; 3] = [
        GiTier::SkyShOnly,
        GiTier::SurfelVct,
        GiTier::WorldRcVctSsr,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SkyShOnly => "Tier 1: Sky SH + IBL",
            Self::SurfelVct => "Tier 1: Near SSILVB + World RC (No SSR)",
            Self::WorldRcVctSsr => "Tier 2: SSILVB + World RC + SSR",
        }
    }
}

/// Real-time Shadows, Hybrid AO, and Multi-Tier GI settings (backwards-compatible via `#[serde(default)]`).
fn default_gi_diffuse_color_boost() -> f32 {
    1.25
}
fn default_ssr_max_roughness() -> f32 {
    0.45
}
fn default_pcss_light_size() -> f32 {
    0.04
}
fn default_pcss_min_penumbra_texels() -> f32 {
    1.0
}
fn default_pcss_max_penumbra_texels() -> f32 {
    12.0
}
fn default_dir_cookie_scale() -> [f32; 2] {
    [0.08, 0.08]
}
fn default_dir_cookie_strength() -> f32 {
    1.0
}
fn default_ao_radius() -> f32 {
    1.25
}
fn default_ao_intensity() -> f32 {
    0.75
}
fn default_ao_min_floor() -> f32 {
    0.28
}
fn default_env_hdri_intensity() -> f32 {
    1.0
}
fn default_specular_aa_strength() -> f32 {
    0.5
}
fn default_split_shading_normal() -> bool {
    true
}
fn default_rt_glossy_max_roughness() -> f32 {
    0.42
}
fn default_restir_di_enabled() -> bool {
    true
}
fn default_gi_atrous_iterations() -> u32 {
    2
}
fn default_gi_bounce_alloc_enabled() -> bool {
    true
}
fn default_gi_emissive_mis_enabled() -> bool {
    true
}
fn default_shadow_adaptive_rays() -> bool {
    true
}

/// Cross-platform GI quality & ray-budget tier controlling Surface Cache + World RC budgets,
/// spatial À-Trous iterations, Rank-1 off-screen bounce allocation, and Emissive Cluster MIS.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum GiQualityPreset {
    /// Low-power mobile / integrated GPU (8K SC pool, 16-ray forced, 1 À-Trous pass, bounce/MIS off).
    Mobile,
    /// Browser WebGPU balanced profile (16K SC pool, adaptive 16/32 rays, 2 À-Trous passes).
    WebGpu,
    /// Default desktop high-FPS profile (32K SC pool, 65K peak ray budget, 2 À-Trous passes, MIS on).
    #[default]
    DesktopHigh,
    /// Ultra desktop lookdev profile (32K SC pool, max trace budget, 3 À-Trous passes, MIS on).
    DesktopUltra,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct LightingSettings {
    pub shadows_enabled: bool,
    pub shadow_filter: ShadowFilterMode,
    pub shadow_resolution: u32,
    pub shadow_alpha_cutoff: f32,
    pub shadow_bias: f32,
    pub shadow_normal_bias: f32,
    pub voxel_soft_shadow_strength: f32,
    pub shadow_tint: [f32; 3],
    #[serde(default = "default_pcss_light_size")]
    pub pcss_light_size: f32,
    #[serde(default = "default_pcss_min_penumbra_texels")]
    pub pcss_min_penumbra_texels: f32,
    #[serde(default = "default_pcss_max_penumbra_texels")]
    pub pcss_max_penumbra_texels: f32,
    #[serde(default)]
    pub dir_cookie_uri: String,
    #[serde(default = "default_dir_cookie_scale")]
    pub dir_cookie_scale: [f32; 2],
    #[serde(default)]
    pub dir_cookie_scroll: [f32; 2],
    #[serde(default)]
    pub dir_cookie_rotation_deg: f32,
    #[serde(default = "default_dir_cookie_strength")]
    pub dir_cookie_strength: f32,
    pub ao_enabled: bool,
    /// World-space cone tracing radius (meters) for Anisotropic Surfel Voxel Cone AO (VCAO).
    #[serde(default = "default_ao_radius")]
    pub ao_radius: f32,
    /// Overall strength of Anisotropic Surfel Voxel Cone AO (VCAO).
    #[serde(default = "default_ao_intensity")]
    pub ao_intensity: f32,
    /// Minimum AO floor preventing dark crevices from crushing into black dots during pixel quantization.
    #[serde(default = "default_ao_min_floor")]
    pub ao_min_floor: f32,
    pub gi_tier: GiTier,
    pub surfel_gi_intensity: f32,
    pub ssr_intensity: f32,
    pub gi_bounce_saturation: f32,
    pub sky_intensity: f32,
    #[serde(default = "default_gi_diffuse_color_boost")]
    pub gi_diffuse_color_boost: f32,
    #[serde(default = "default_ssr_max_roughness")]
    pub ssr_max_roughness: f32,
    /// Optional equirectangular HDRI / environment texture URI (VFS path or file path) for Octahedral PMREM IBL.
    #[serde(default)]
    pub env_hdri_uri: String,
    /// Azimuthal yaw rotation (degrees) applied to `env_hdri_uri` IBL lookups.
    #[serde(default)]
    pub env_hdri_rotation_deg: f32,
    /// Exposure/radiance multiplier for `env_hdri_uri` specular & diffuse IBL.
    #[serde(default = "default_env_hdri_intensity")]
    pub env_hdri_intensity: f32,
    /// Kaplanyan / Toksvig specular normal-variance anti-aliasing strength (`0.0 = off`, default `0.5`).
    #[serde(default = "default_specular_aa_strength")]
    pub specular_aa_strength: f32,
    /// Separate crisp micro-detail Shading Normal (GGX specular) from bilateral-smoothed Geometric Normal (shadows/AO/GI).
    #[serde(default = "default_split_shading_normal")]
    pub split_shading_normal: bool,
    /// P2: Enable Cluster-BVH 1-spp Ray-Gaussian Glossy Reflections for smooth/metallic surfaces (`eff_rough < rt_glossy_max_roughness`).
    #[serde(default)]
    pub rt_glossy_reflections: bool,
    /// P2: Maximum effective roughness threshold for Ray-Gaussian Glossy Reflections (`0.05..=0.75`, default `0.42`).
    #[serde(default = "default_rt_glossy_max_roughness")]
    pub rt_glossy_max_roughness: f32,
    /// P2: Enable MegaLights ReSTIR DI (Temporal + 1-pass Spatial Reservoir Reuse) for low-variance multi-light shadows.
    #[serde(default = "default_restir_di_enabled")]
    pub restir_di_enabled: bool,
    /// Number of half-resolution edge-avoiding À-Trous SH spatial denoise passes for World RC GI (`0..=3`, default `2`).
    #[serde(default = "default_gi_atrous_iterations")]
    pub gi_atrous_iterations: u32,
    /// Enable budgeted off-screen Rank-1 Bounce Allocation for World RC multi-bounce coverage (`default: true`).
    #[serde(default = "default_gi_bounce_alloc_enabled")]
    pub gi_bounce_alloc_enabled: bool,
    /// Cross-platform GI quality tier scaling Surface Cache + World RC ray budgets (`default: DesktopHigh`).
    #[serde(default)]
    pub gi_quality_preset: GiQualityPreset,
    /// Enable explicit Emissive Cluster NEE + Balance-Heuristic MIS for firefly-free neon/torch GI (`default: true`).
    #[serde(default = "default_gi_emissive_mis_enabled")]
    pub gi_emissive_mis_enabled: bool,
    /// Enable history-variance & tile-coherent adaptive ray count for directional RT soft shadows (`default: true`).
    #[serde(default = "default_shadow_adaptive_rays")]
    pub shadow_adaptive_rays: bool,
}

impl Default for LightingSettings {
    fn default() -> Self {
        Self {
            shadows_enabled: true,
            shadow_filter: ShadowFilterMode::SmoothPcf,
            shadow_resolution: 1024,
            shadow_alpha_cutoff: 0.35,
            shadow_bias: 0.0025,
            shadow_normal_bias: 0.045,
            voxel_soft_shadow_strength: 0.45,
            shadow_tint: [1.0, 1.0, 1.0],
            pcss_light_size: default_pcss_light_size(),
            pcss_min_penumbra_texels: default_pcss_min_penumbra_texels(),
            pcss_max_penumbra_texels: default_pcss_max_penumbra_texels(),
            dir_cookie_uri: String::new(),
            dir_cookie_scale: default_dir_cookie_scale(),
            dir_cookie_scroll: [0.0, 0.0],
            dir_cookie_rotation_deg: 0.0,
            dir_cookie_strength: default_dir_cookie_strength(),
            ao_enabled: true,
            ao_radius: default_ao_radius(),
            ao_intensity: default_ao_intensity(),
            ao_min_floor: default_ao_min_floor(),
            gi_tier: GiTier::WorldRcVctSsr,
            surfel_gi_intensity: 1.0,
            ssr_intensity: 0.75,
            gi_bounce_saturation: 1.15,
            sky_intensity: 1.0,
            gi_diffuse_color_boost: default_gi_diffuse_color_boost(),
            ssr_max_roughness: default_ssr_max_roughness(),
            env_hdri_uri: String::new(),
            env_hdri_rotation_deg: 0.0,
            env_hdri_intensity: default_env_hdri_intensity(),
            specular_aa_strength: default_specular_aa_strength(),
            split_shading_normal: default_split_shading_normal(),
            rt_glossy_reflections: false,
            rt_glossy_max_roughness: default_rt_glossy_max_roughness(),
            restir_di_enabled: default_restir_di_enabled(),
            gi_atrous_iterations: default_gi_atrous_iterations(),
            gi_bounce_alloc_enabled: default_gi_bounce_alloc_enabled(),
            gi_quality_preset: GiQualityPreset::default(),
            gi_emissive_mis_enabled: default_gi_emissive_mis_enabled(),
            shadow_adaptive_rays: default_shadow_adaptive_rays(),
        }
    }
}

/// Active stylization rendering pipeline mode: None (Raw HDR PBR), Pixel Art, Painterly Impasto, or 3DGS Glyph/ASCII.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum StylizationPipelineMode {
    /// Full HDR PBR + Lighting/Shadows/GI -> Exposure & 32^3 Tonemap LUT -> Dither + Ramp/OKLab + 1px Outlines -> Nearest + Bloom.
    #[default]
    #[serde(alias = "pixel")]
    StylizedHdrToPixel = 0,
    /// 3DGS-Native Procedural Layered Impasto Painting (Structure Tensor + 3D Splat Brushstrokes + Impasto Relief + Paper/Ink/Frame).
    #[serde(alias = "painterly")]
    PainterlyImpasto = 1,
    /// 3DGS-Native Screen-Space Glyph / ASCII Cell Stylization (reads 3DGS `scene_hdr` + G-Buffer depth/normal + optional custom atlas).
    #[serde(alias = "glyph", alias = "ascii")]
    GlyphAscii = 2,
    /// Raw HDR PBR pass-through (zero stylization, native 1:1 resolution -> Exposure -> Bloom -> 32^3 Grading/Tonemap LUT -> Lens FX).
    #[serde(alias = "off", alias = "pbr", alias = "realistic", alias = "passthrough")]
    None = 3,
}

impl StylizationPipelineMode {
    pub const ALL: [StylizationPipelineMode; 4] = [
        StylizationPipelineMode::None,
        StylizationPipelineMode::StylizedHdrToPixel,
        StylizationPipelineMode::PainterlyImpasto,
        StylizationPipelineMode::GlyphAscii,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None (Raw HDR PBR)",
            Self::StylizedHdrToPixel => "Pixel Art (HDR -> Pixel)",
            Self::PainterlyImpasto => "Painterly Impasto (3DGS)",
            Self::GlyphAscii => "Glyph / ASCII (3DGS)",
        }
    }
}

/// Built-in procedural charset or custom `DynamicTexturePool` atlas for `StylizationPipelineMode::GlyphAscii`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum GlyphCharsetMode {
    #[default]
    AsciiDensity = 0,
    BlockShade = 1,
    BotanicalGlyph = 2,
    CustomAtlas = 3,
}

impl GlyphCharsetMode {
    pub const ALL: [Self; 4] = [
        Self::AsciiDensity,
        Self::BlockShade,
        Self::BotanicalGlyph,
        Self::CustomAtlas,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AsciiDensity => "ASCII Density (. : - = + * # % @)",
            Self::BlockShade => "Block / Stipple Shade",
            Self::BotanicalGlyph => "Botanical / Organic Glyphs",
            Self::CustomAtlas => "Custom DynamicTexture Atlas",
        }
    }
}

/// Colorization rule for `StylizationPipelineMode::GlyphAscii`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum GlyphColorMode {
    #[default]
    QuantizedSplatColor = 0,
    MonochromeTinted = 1,
    TerminalDuotone = 2,
}

impl GlyphColorMode {
    pub const ALL: [Self; 3] = [
        Self::QuantizedSplatColor,
        Self::MonochromeTinted,
        Self::TerminalDuotone,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::QuantizedSplatColor => "Quantized 3DGS Scene Color",
            Self::MonochromeTinted => "Monochrome Tinted",
            Self::TerminalDuotone => "Terminal Duotone",
        }
    }
}

/// Configuration for the 3DGS-Native Screen-Space Glyph / ASCII stylization pipeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct GlyphAsciiSettings {
    /// Virtual pixel cell size per glyph (`4..=24`, default `8`).
    pub cell_size_px: u32,
    pub charset_mode: GlyphCharsetMode,
    pub color_mode: GlyphColorMode,
    /// Foreground glyph tint in sRGB `[0..1]^3` (matching Studio color picker, linearized on upload).
    pub fg_tint: [f32; 3],
    /// Cell background fill color in sRGB `[0..1]^3` (matching Studio color picker, linearized on upload).
    pub bg_color: [f32; 3],
    /// HDR luminance boost before glyph density mapping (`0.2..=4.0`).
    pub fg_boost: f32,
    /// Background color mix behind empty/dark pixels (`0.0..=1.0`).
    pub bg_mix: f32,
    /// G-Buffer depth/normal silhouette boost for rim/edge glyph selection (`0.0..=2.0`).
    pub depth_edge_weight: f32,
    /// Multi-tap temporal stability weight inside each cell (`0.0..=1.0`).
    pub jitter_stability: f32,
    /// Optional `DynamicTexturePool` slot name when `charset_mode == CustomAtlas`.
    pub custom_atlas_slot: String,
    /// Columns in `custom_atlas_slot` (`1..=64`).
    pub atlas_cols: u32,
    /// Rows in `custom_atlas_slot` (`1..=64`).
    pub atlas_rows: u32,
}

impl Default for GlyphAsciiSettings {
    fn default() -> Self {
        Self {
            cell_size_px: 8,
            charset_mode: GlyphCharsetMode::AsciiDensity,
            color_mode: GlyphColorMode::QuantizedSplatColor,
            fg_tint: [0.55, 1.0, 0.72],
            bg_color: [0.03, 0.03, 0.035],
            fg_boost: 1.25,
            bg_mix: 0.55,
            depth_edge_weight: 0.45,
            jitter_stability: 0.85,
            custom_atlas_slot: String::new(),
            atlas_cols: 16,
            atlas_rows: 8,
        }
    }
}

/// Painting medium profile driving underpainting, stroke physics, and resolve lighting.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PainterlyMedium {
    /// Arcane/Fortiche-inspired sculpted oil painting (planar Kuwahara block-in, crisp silhouette control, warm/cool shifts).
    #[default]
    Oil = 0,
    /// Heavy-body impasto oil with pronounced paint ridges, bristle load & exposure-calibrated varnish catchlights.
    Impasto = 1,
    /// Luminous cold-press watercolor wash (wet-on-wet diffusion, highlight paper reserve, edge darkening, granulation & matte pen ink).
    Watercolor = 2,
    /// Japanese anime cel-shading + crisp tapered hand-painted marker/G-Pen strokes,
    /// stepped backlit rim band, colored pressure-tapered ink lines & optional shadow hatching.
    #[serde(alias = "anime", alias = "manga", alias = "cel")]
    AnimeCel = 3,
}

impl PainterlyMedium {
    pub const ALL: [Self; 4] = [Self::Oil, Self::Impasto, Self::Watercolor, Self::AnimeCel];

    pub fn label(self) -> &'static str {
        match self {
            Self::Oil => "Oil Painting (Sculpted)",
            Self::Impasto => "Thick Impasto (Heavy-Body)",
            Self::Watercolor => "Watercolor (Cold-Press Wash)",
            Self::AnimeCel => "Anime Cel (Hand-Painted)",
        }
    }

    /// Per-medium coarse-to-fine brushstroke tile pyramid sizes `[L0, L1, L2]` in virtual pixels.
    pub const fn tile_sizes(self) -> [u32; 3] {
        match self {
            Self::Oil => [28, 14, 7],
            Self::Impasto => [24, 12, 6],
            Self::Watercolor => [40, 20, 10],
            Self::AnimeCel => [24, 12, 6],
        }
    }
}

/// Impasto relief lighting source mode for `PainterlyImpasto`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PainterlyReliefLightMode {
    #[default]
    SceneSun = 0,
    Point2D = 1,
}

impl PainterlyReliefLightMode {
    pub const ALL: [Self; 2] = [Self::SceneSun, Self::Point2D];

    pub fn label(self) -> &'static str {
        match self {
            Self::SceneSun => "Scene Sun Direction",
            Self::Point2D => "Movable 2D Point Light",
        }
    }
}

/// Color/value zone brush override (`hue_range`, `sat_min`, `val_min`) for `PainterlySettings`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct PainterlyBrushZone {
    pub enabled: bool,
    pub hue_range: [f32; 2],
    pub sat_min: f32,
    pub val_min: f32,
    pub brush_size_mult: f32,
    pub bristle_density_mult: f32,
    pub grain_mult: f32,
    pub paint_opacity_mult: f32,
}

impl Default for PainterlyBrushZone {
    fn default() -> Self {
        Self {
            enabled: false,
            hue_range: [0.0, 1.0],
            sat_min: 0.0,
            val_min: 0.0,
            brush_size_mult: 1.0,
            bristle_density_mult: 1.0,
            grain_mult: 1.0,
            paint_opacity_mult: 1.0,
        }
    }
}

/// Configuration for the 3DGS-Native Procedural Layered Impasto Painting pipeline
/// (inspired by Maxime Heckel's `painting9` shader, adapted for 3D-coherent Gaussian splats).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct PainterlySettings {
    // ── Brush Geometry ──
    /// Global brush dilation multiplier over projected 3D splat radius (`0.5..=3.0`).
    pub brush_size: f32,
    /// Brush stroke elongation along its major axis (`0.5..=2.5`).
    pub brush_length: f32,
    /// Brush stroke narrowing perpendicular to its major axis (`0.5..=2.5`).
    pub brush_thinness: f32,
    /// Cross-section roundness (`0.0` = flat rectangular oil brush, `1.0` = rounded oval/filbert dab).
    pub brush_roundness: f32,
    /// Parabolic centerline bend curvature (`0.0..=0.8`).
    pub brush_bend: f32,
    /// Feathered edge softness (`0.02..=0.45`).
    pub brush_softness: f32,

    // ── Procedural Bristles & Pigment ──
    /// Bristle track frequency across the brush width (`4.0..=64.0`).
    pub bristle_density: f32,
    /// Bristle groove contrast & texture strength (`0.0..=2.0`).
    pub grain_strength: f32,
    /// Bristle streak length coherence along stroke axis (`0.2..=4.0`).
    pub streak_length: f32,
    /// Thick paint buildup rim along stroke borders (`0.0..=1.0`).
    pub edge_paint_load: f32,
    /// Per-stroke paint opacity for layered blending (`0.15..=1.0`).
    pub paint_opacity: f32,
    /// Per-splat painterly HSV hue jitter (`0.0..=0.15`).
    pub hue_variation: f32,
    /// Per-splat lightness / warm-cool temperature shift (`0.0..=0.25`).
    pub value_variation: f32,
    /// Pigment saturation vibrancy multiplier (`0.6..=1.8`).
    pub saturation_boost: f32,

    // ── Orientation Flow & Depth-Adaptive Sizing ──
    /// Blend strength from 3D splat principal axis toward 3x3 Structure Tensor edge tangent (`0.0..=1.0`).
    pub flow_align_strength: f32,
    /// Enable depth & edge-detail adaptive brush scaling.
    pub depth_adaptive_enabled: bool,
    /// Depth influence on brush scale (`0.0..=1.0`, farther = broader strokes).
    pub depth_influence: f32,
    /// Color/depth edge detail influence on brush scale (`0.0..=1.0`, edges = crisper strokes).
    pub detail_influence: f32,
    /// Minimum adaptive size multiplier at high-detail/near regions (`0.3..=1.0`).
    pub min_size_mult: f32,
    /// Maximum adaptive size multiplier at flat/far regions (`1.0..=2.8`).
    pub max_size_mult: f32,

    // ── Impasto Relief Lighting & Paper Ground ──
    /// Physical paint height-field normal strength for impasto relief lighting (`0.0..=1.5`).
    pub relief_strength: f32,
    /// Specular catchlight intensity on raised oil paint ridges (`0.0..=0.8`).
    pub impasto_specular: f32,
    /// Cold-press canvas/watercolor paper tooth visibility (`0.0..=1.0`, damped under thick paint).
    pub paper_strength: f32,
    /// Paper texture tiling scale (`0.25..=4.0`).
    pub paper_scale: f32,
    /// Optional 2D directional offset `[x, y]` applied to the impasto relief light relative to scene sun.
    pub light_offset_xy: [f32; 2],
    /// Relief light elevation height (`0.1..=2.5`).
    pub light_height: f32,

    // ── Handmade Wobbly Ink Outlines & Deckled Gallery Frame ──
    /// Enable handmade wobbly ink outlines over/under paint.
    pub ink_outline_enabled: bool,
    /// Ink outline color in sRGB (`[0..1]^3`).
    pub ink_outline_color_srgb: [f32; 3],
    /// Ink outline opacity (`0.0..=1.0`).
    pub ink_outline_opacity: f32,
    /// Ink outline thickness (`0.15..=3.0`).
    pub ink_outline_thickness: f32,
    /// Handmade wobble & pressure breakup amount (`0.0..=1.0`).
    pub ink_outline_handmade: f32,
    /// Draw ink outlines over thick paint (`true`) or let thick paint partially bury them (`false`).
    pub ink_over_paint: bool,

    /// Enable off-white gallery rag-paper margin with organic brushstroke spillover.
    pub frame_enabled: bool,
    /// Gallery frame border width in pixels (`0.0..=200.0`).
    pub frame_margin_px: f32,
    /// Rag-paper frame color in sRGB (`[0..1]^3`).
    pub frame_color_srgb: [f32; 3],

    // ── Painterly 2.0 (Cross-Frame History, Mixbox, 4-Zone Brushes, Point Relief) ──
    /// Retain previous frame pigment & height ping-pong buffers and selectively repaint moving regions.
    pub history_enabled: bool,
    /// Cross-frame pigment & impasto height retention strength (`0.0..=0.98`).
    pub history_retention: f32,
    /// Normalized color difference threshold above which pixels repaint aggressively (`0.005..=0.5`).
    pub motion_repaint_threshold: f32,
    /// Hint for camera motion awareness during temporal retention.
    pub camera_reproject: bool,
    /// Blend factor from linear RGB lerp to subtractive Kubelka-Munk Mixbox pigment mixing (`0.0..=1.0`).
    pub mixbox_blend: f32,
    /// Impasto relief lighting source (`SceneSun` vs movable `Point2D`).
    pub relief_light_mode: PainterlyReliefLightMode,
    /// Normalized viewport UV `[0..1]^2` of movable `Point2D` relief light.
    pub relief_point_uv: [f32; 2],
    /// Up to 4 HSV-zoned brush parameter multipliers (`hue_range`, `sat_min`, `val_min`).
    pub brush_zones: [PainterlyBrushZone; 4],

    // ── Painterly 3.0 (Medium Differentiation, Silhouette Overhang & Watercolor Physics) ──
    /// Active painting medium (`Oil` / `Impasto` / `Watercolor` / `AnimeCel`).
    pub medium: PainterlyMedium,
    /// Maximum organic brushstroke overhang past depth/object silhouettes in pixels (`0.0..=10.0`).
    pub edge_overhang_px: f32,
    /// Watercolor pigment pooling / darkening along drying wash contours (`0.0..=1.0`).
    pub watercolor_edge_darkening: f32,
    /// Watercolor mineral pigment settling into cold-press paper valleys (`0.0..=1.0`).
    pub watercolor_granulation: f32,
    /// Watercolor sunlit highlight paper reserve / breathing white (`0.0..=1.0`).
    pub watercolor_paper_reserve: f32,

    // ── Anime Cel (Hand-Painted Japanese Anime Brushstrokes, Rim & Shadow Hatching) ──
    /// Number of stepped luminance cel bands (`2..=5`, default `3`).
    pub anime_cel_steps: u32,
    /// Transition softness between stepped cel bands (`0.02..=0.50`, default `0.14`).
    pub anime_cel_softness: f32,
    /// Crisp backlit anime silhouette rim band intensity (`0.0..=1.5`, default `0.55`).
    pub anime_rim_strength: f32,
    /// Optional diagonal manga/anime pen-hatching strength inside shadow bands (`0.0..=1.0`, default `0.25`).
    pub anime_shadow_hatch: f32,
    /// Cool shadow color tint in sRGB (`[0..1]^3`, default luminous lavender-indigo `[0.56, 0.62, 0.88]`).
    pub anime_shadow_tint_srgb: [f32; 3],
}

impl Default for PainterlySettings {
    fn default() -> Self {
        Self::oil_default()
    }
}

impl PainterlySettings {
    /// Arcane/Fortiche-inspired sculpted oil painting preset (crisp planar forms, smooth ETF flow & warm/cool shadows).
    pub fn oil_default() -> Self {
        Self {
            brush_size: 1.00,
            brush_length: 1.35,
            brush_thinness: 1.18,
            brush_roundness: 0.48,
            brush_bend: 0.16,
            brush_softness: 0.11,
            bristle_density: 26.0,
            grain_strength: 0.52,
            streak_length: 1.65,
            edge_paint_load: 0.32,
            paint_opacity: 0.84,
            hue_variation: 0.025,
            value_variation: 0.065,
            saturation_boost: 1.14,
            flow_align_strength: 0.88,
            depth_adaptive_enabled: true,
            depth_influence: 0.35,
            detail_influence: 0.92,
            min_size_mult: 0.42,
            max_size_mult: 1.35,
            relief_strength: 0.25,
            impasto_specular: 0.06,
            paper_strength: 0.28,
            paper_scale: 1.0,
            light_offset_xy: [0.0, 0.0],
            light_height: 0.65,
            ink_outline_enabled: false,
            ink_outline_color_srgb: [0.09, 0.08, 0.10],
            ink_outline_opacity: 0.72,
            ink_outline_thickness: 0.45,
            ink_outline_handmade: 0.80,
            ink_over_paint: true,
            frame_enabled: false,
            frame_margin_px: 48.0,
            frame_color_srgb: [0.97, 0.96, 0.94],
            history_enabled: false,
            history_retention: 0.85,
            motion_repaint_threshold: 0.04,
            camera_reproject: true,
            mixbox_blend: 0.35,
            relief_light_mode: PainterlyReliefLightMode::SceneSun,
            relief_point_uv: [0.5, 0.5],
            brush_zones: std::array::from_fn(|_| PainterlyBrushZone::default()),
            medium: PainterlyMedium::Oil,
            edge_overhang_px: 2.0,
            watercolor_edge_darkening: 0.0,
            watercolor_granulation: 0.0,
            watercolor_paper_reserve: 0.0,
            anime_cel_steps: 3,
            anime_cel_softness: 0.14,
            anime_rim_strength: 0.55,
            anime_shadow_hatch: 0.25,
            anime_shadow_tint_srgb: [0.56, 0.62, 0.88],
        }
    }

    /// Thick, expressive palette-knife & heavy-body oil impasto preset (sculpted paint ridges & exposure-calibrated catchlights).
    pub fn impasto_default() -> Self {
        Self {
            brush_size: 1.15,
            brush_length: 1.45,
            brush_thinness: 1.05,
            brush_roundness: 0.36,
            brush_bend: 0.24,
            brush_softness: 0.08,
            bristle_density: 32.0,
            grain_strength: 0.85,
            streak_length: 1.85,
            edge_paint_load: 0.85,
            paint_opacity: 0.92,
            hue_variation: 0.038,
            value_variation: 0.09,
            saturation_boost: 1.20,
            flow_align_strength: 0.90,
            depth_adaptive_enabled: true,
            depth_influence: 0.30,
            detail_influence: 0.90,
            min_size_mult: 0.45,
            max_size_mult: 1.50,
            relief_strength: 1.05,
            impasto_specular: 0.58,
            paper_strength: 0.32,
            paper_scale: 1.0,
            light_offset_xy: [0.25, 0.28],
            light_height: 0.32,
            ink_outline_enabled: false,
            ink_outline_color_srgb: [0.09, 0.08, 0.10],
            ink_outline_opacity: 0.78,
            ink_outline_thickness: 0.50,
            ink_outline_handmade: 0.85,
            ink_over_paint: true,
            frame_enabled: false,
            frame_margin_px: 48.0,
            frame_color_srgb: [0.97, 0.96, 0.94],
            history_enabled: false,
            history_retention: 0.85,
            motion_repaint_threshold: 0.04,
            camera_reproject: true,
            mixbox_blend: 0.40,
            relief_light_mode: PainterlyReliefLightMode::SceneSun,
            relief_point_uv: [0.5, 0.5],
            brush_zones: std::array::from_fn(|_| PainterlyBrushZone::default()),
            medium: PainterlyMedium::Impasto,
            edge_overhang_px: 3.5,
            watercolor_edge_darkening: 0.0,
            watercolor_granulation: 0.0,
            watercolor_paper_reserve: 0.0,
            anime_cel_steps: 3,
            anime_cel_softness: 0.14,
            anime_rim_strength: 0.55,
            anime_shadow_hatch: 0.25,
            anime_shadow_tint_srgb: [0.56, 0.62, 0.88],
        }
    }

    /// Luminous cold-press paper watercolor wash (wet-on-wet pigment pooling, highlight paper reserve, granulation & fine pen ink).
    pub fn watercolor_default() -> Self {
        Self {
            brush_size: 1.12,
            brush_length: 1.25,
            brush_thinness: 0.98,
            brush_roundness: 0.88,
            brush_bend: 0.14,
            brush_softness: 0.32,
            bristle_density: 12.0,
            grain_strength: 0.20,
            streak_length: 1.15,
            edge_paint_load: 0.52,
            paint_opacity: 0.62,
            hue_variation: 0.022,
            value_variation: 0.055,
            saturation_boost: 1.12,
            flow_align_strength: 0.72,
            depth_adaptive_enabled: true,
            depth_influence: 0.40,
            detail_influence: 0.82,
            min_size_mult: 0.48,
            max_size_mult: 1.45,
            relief_strength: 0.0,
            impasto_specular: 0.0,
            paper_strength: 0.72,
            paper_scale: 1.15,
            light_offset_xy: [0.0, 0.0],
            light_height: 0.85,
            ink_outline_enabled: true,
            ink_outline_color_srgb: [0.14, 0.12, 0.15],
            ink_outline_opacity: 0.58,
            ink_outline_thickness: 0.45,
            ink_outline_handmade: 0.88,
            ink_over_paint: true,
            frame_enabled: false,
            frame_margin_px: 54.0,
            frame_color_srgb: [0.98, 0.965, 0.935],
            history_enabled: false,
            history_retention: 0.85,
            motion_repaint_threshold: 0.04,
            camera_reproject: true,
            mixbox_blend: 0.78,
            relief_light_mode: PainterlyReliefLightMode::SceneSun,
            relief_point_uv: [0.5, 0.5],
            brush_zones: std::array::from_fn(|_| PainterlyBrushZone::default()),
            medium: PainterlyMedium::Watercolor,
            edge_overhang_px: 6.0,
            watercolor_edge_darkening: 0.78,
            watercolor_granulation: 0.62,
            watercolor_paper_reserve: 0.52,
            anime_cel_steps: 3,
            anime_cel_softness: 0.14,
            anime_rim_strength: 0.55,
            anime_shadow_hatch: 0.25,
            anime_shadow_tint_srgb: [0.56, 0.62, 0.88],
        }
    }

    /// Japanese anime cel-shading + hand-painted tapered marker/G-Pen brushstroke preset
    /// (clean stepped value bands, cool luminous shadows, tapered nib sweeps, light-aware colored G-Pen ink & rim band).
    pub fn anime_cel_default() -> Self {
        Self {
            brush_size: 1.05,
            brush_length: 1.55,
            brush_thinness: 1.35,
            brush_roundness: 0.25,
            brush_bend: 0.18,
            brush_softness: 0.05,
            bristle_density: 18.0,
            grain_strength: 0.22,
            streak_length: 2.20,
            edge_paint_load: 0.0,
            paint_opacity: 0.90,
            hue_variation: 0.012,
            value_variation: 0.035,
            saturation_boost: 1.22,
            flow_align_strength: 0.92,
            depth_adaptive_enabled: true,
            depth_influence: 0.28,
            detail_influence: 0.92,
            min_size_mult: 0.42,
            max_size_mult: 1.35,
            relief_strength: 0.0,
            impasto_specular: 0.0,
            paper_strength: 0.08,
            paper_scale: 1.20,
            light_offset_xy: [0.0, 0.0],
            light_height: 0.80,
            ink_outline_enabled: true,
            ink_outline_color_srgb: [0.11, 0.09, 0.16],
            ink_outline_opacity: 0.85,
            ink_outline_thickness: 0.70,
            ink_outline_handmade: 0.45,
            ink_over_paint: true,
            frame_enabled: false,
            frame_margin_px: 48.0,
            frame_color_srgb: [0.98, 0.975, 0.96],
            history_enabled: false,
            history_retention: 0.85,
            motion_repaint_threshold: 0.04,
            camera_reproject: true,
            mixbox_blend: 0.0,
            relief_light_mode: PainterlyReliefLightMode::SceneSun,
            relief_point_uv: [0.5, 0.5],
            brush_zones: std::array::from_fn(|_| PainterlyBrushZone::default()),
            medium: PainterlyMedium::AnimeCel,
            edge_overhang_px: 1.5,
            watercolor_edge_darkening: 0.0,
            watercolor_granulation: 0.0,
            watercolor_paper_reserve: 0.0,
            anime_cel_steps: 3,
            anime_cel_softness: 0.12,
            anime_rim_strength: 0.65,
            anime_shadow_hatch: 0.28,
            anime_shadow_tint_srgb: [0.56, 0.62, 0.88],
        }
    }
}

/// Working linear color space for grading & tonemapping (UE 5.9 ColorSpace.ush).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum WorkingColorSpace {
    #[default]
    LinearSrgb = 0,
    AcesCg = 1,
}

impl WorkingColorSpace {
    pub const ALL: [WorkingColorSpace; 2] = [
        WorkingColorSpace::LinearSrgb,
        WorkingColorSpace::AcesCg,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LinearSrgb => "Linear sRGB (Rec.709)",
            Self::AcesCg => "ACEScg (AP1)",
        }
    }
}

/// HDR-to-SDR tone mapping operator baked into the 32^3 3D LUT.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TonemapperKind {
    /// UE 5.9 ACES Filmic (`FilmToneMap` with RRT Glow, Red Modifier & customizable Slope/Toe/Shoulder).
    AcesFilmic = 0,
    /// Troy Sobotka AgX (smooth highlight desaturation without hue skew).
    AgX = 1,
    /// Khronos PBR Neutral (exact linear identity below 0.8, ideal default for pixel-art palette fidelity).
    #[default]
    PbrNeutral = 2,
    /// Linear clamp pass-through (no tone curve).
    None = 3,
}

impl TonemapperKind {
    pub const ALL: [TonemapperKind; 4] = [
        TonemapperKind::AcesFilmic,
        TonemapperKind::AgX,
        TonemapperKind::PbrNeutral,
        TonemapperKind::None,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AcesFilmic => "ACES Filmic (UE 5.9)",
            Self::AgX => "AgX",
            Self::PbrNeutral => "PBR Neutral",
            Self::None => "None (Linear Clamp)",
        }
    }
}

/// UE 5.9 `TonemapCommon.ush` filmic tone curve parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct FilmCurveParams {
    pub slope: f32,
    pub toe: f32,
    pub shoulder: f32,
    pub black_clip: f32,
    pub white_clip: f32,
}

impl Default for FilmCurveParams {
    fn default() -> Self {
        Self {
            slope: 0.88,
            toe: 0.55,
            shoulder: 0.26,
            black_clip: 0.0,
            white_clip: 0.04,
        }
    }
}

/// Nuke-style color grading controls for Global / Shadows / Midtones / Highlights (UE 5.9 `ColorCorrect`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct ColorGradingBand {
    /// `[r, g, b, master]` saturation multiplier (default `[1, 1, 1, 1]`).
    pub saturation: [f32; 4],
    /// `[r, g, b, master]` contrast exponent around 0.18 mid-grey (default `[1, 1, 1, 1]`).
    pub contrast: [f32; 4],
    /// `[r, g, b, master]` gamma divisor (default `[1, 1, 1, 1]`).
    pub gamma: [f32; 4],
    /// `[r, g, b, master]` linear gain multiplier (default `[1, 1, 1, 1]`).
    pub gain: [f32; 4],
    /// `[r, g, b, master]` linear offset (default `[0, 0, 0, 0]`).
    pub offset: [f32; 4],
}

impl Default for ColorGradingBand {
    fn default() -> Self {
        Self {
            saturation: [1.0, 1.0, 1.0, 1.0],
            contrast: [1.0, 1.0, 1.0, 1.0],
            gamma: [1.0, 1.0, 1.0, 1.0],
            gain: [1.0, 1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Domain in which an external `.cube` 3D LUT is composited inside the GPU 32^3 LUT baker.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CustomLutDomain {
    /// Post-tonemap display-referred Rec.709 sRGB `.cube` (DaVinci Resolve / Photoshop / UE5 standard).
    #[default]
    SrgbDisplay = 0,
    /// Pre-tonemap working-space linear `.cube` (applied before filmic tone mapping).
    LinearWorking = 1,
}

impl CustomLutDomain {
    pub const ALL: [CustomLutDomain; 2] = [
        CustomLutDomain::SrgbDisplay,
        CustomLutDomain::LinearWorking,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SrgbDisplay => "Display sRGB (Post-Tonemap)",
            Self::LinearWorking => "Linear Working (Pre-Tonemap)",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "srgb" | "srgb_display" | "display" | "rec709" | "post" => Some(Self::SrgbDisplay),
            "linear" | "linear_working" | "working" | "pre" | "acescg" => Some(Self::LinearWorking),
            _ => None,
        }
    }
}

/// UE 5.9 Color Management & 32^3 3D LUT Grading settings (`#[serde(default)]` backwards compatible).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct ColorManagementSettings {
    pub working_space: WorkingColorSpace,
    pub tonemapper: TonemapperKind,
    pub film: FilmCurveParams,
    /// White balance color temperature in Kelvin (default `6500.0` D65).
    pub white_temp_k: f32,
    /// Green-magenta tint shift (`[-1.0, 1.0]`, default `0.0`).
    pub white_tint: f32,
    pub global: ColorGradingBand,
    pub shadows: ColorGradingBand,
    pub midtones: ColorGradingBand,
    pub highlights: ColorGradingBand,
    pub shadows_max: f32,
    pub highlights_min: f32,
    pub highlights_max: f32,
    /// Optional external `.cube` 3D LUT path (`res://...` or local file path; empty = disabled).
    pub custom_lut_uri: String,
    /// Blend intensity for the external `.cube` 3D LUT (`0.0..=1.0`, default `1.0`).
    pub custom_lut_intensity: f32,
    /// Application domain for the external `.cube` 3D LUT (`SrgbDisplay` post-tonemap or `LinearWorking` pre-tonemap).
    pub custom_lut_domain: CustomLutDomain,
}

impl Default for ColorManagementSettings {
    fn default() -> Self {
        Self {
            working_space: WorkingColorSpace::LinearSrgb,
            tonemapper: TonemapperKind::PbrNeutral,
            film: FilmCurveParams::default(),
            white_temp_k: 6500.0,
            white_tint: 0.0,
            global: ColorGradingBand::default(),
            shadows: ColorGradingBand::default(),
            midtones: ColorGradingBand::default(),
            highlights: ColorGradingBand::default(),
            shadows_max: 0.09,
            highlights_min: 0.50,
            highlights_max: 1.00,
            custom_lut_uri: String::new(),
            custom_lut_intensity: 1.0,
            custom_lut_domain: CustomLutDomain::SrgbDisplay,
        }
    }
}

/// Exposure control mode (Manual EV100 or UE 5.9 64-bin Log2 Histogram Auto-Exposure).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExposureMode {
    #[default]
    Manual = 0,
    AutoHistogram = 1,
}

impl ExposureMode {
    pub const ALL: [ExposureMode; 2] = [ExposureMode::Manual, ExposureMode::AutoHistogram];

    pub fn label(self) -> &'static str {
        match self {
            Self::Manual => "Manual (EV100)",
            Self::AutoHistogram => "Auto Histogram (64-bin)",
        }
    }
}

/// Default built-in Fab-standard linear HDR OpenEXR convolution bloom kernel URI.
pub const DEFAULT_BLOOM_KERNEL_ASSET: &str = "res://assets/bloom_kernels/optical_airy.exr";

/// Curated built-in Fab-style linear HDR OpenEXR convolution bloom kernel presets `(label, res_uri)`.
pub const BUILTIN_BLOOM_KERNELS: &[(&str, &str)] = &[
    (
        "Optical Airy (Default)",
        "res://assets/bloom_kernels/optical_airy.exr",
    ),
    (
        "6-Blade Starburst",
        "res://assets/bloom_kernels/starburst_6blade.exr",
    ),
    (
        "8-Blade Starburst",
        "res://assets/bloom_kernels/starburst_8blade.exr",
    ),
    (
        "Anamorphic Streak",
        "res://assets/bloom_kernels/anamorphic_streak.exr",
    ),
    (
        "35mm Film Halation",
        "res://assets/bloom_kernels/film_halation.exr",
    ),
];

/// Square FFT grid resolution tier for GPU FFT Convolution Bloom (WebGPU `Limits::default()` safe).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BloomFftSize {
    /// 256×256 FFT grid (2 KB workgroup smem, 0.75 MB transient buffer — ultra-fast / mobile & web).
    Low256 = 256,
    /// 512×512 FFT grid (4 KB workgroup smem, 3.0 MB transient buffer — balanced default).
    #[default]
    Medium512 = 512,
    /// 1024×1024 FFT grid (8 KB workgroup smem, 12.0 MB transient buffer — crisp cinema kernels).
    High1024 = 1024,
}

impl BloomFftSize {
    pub const ALL: [BloomFftSize; 3] = [
        BloomFftSize::Low256,
        BloomFftSize::Medium512,
        BloomFftSize::High1024,
    ];

    #[inline]
    pub const fn dim(self) -> u32 {
        self as u32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Low256 => "256×256 (Fast)",
            Self::Medium512 => "512×512 (Balanced)",
            Self::High1024 => "1024×1024 (Ultra)",
        }
    }
}

/// Resolution domain in which FFT Convolution Bloom is composited.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BloomSpace {
    /// Snapped to virtual pixel grid for authentic chunky pixel-art glow.
    PixelGrid = 0,
    /// Smooth bilinear full-resolution optical bloom (classic HD-2D look).
    #[default]
    FullRes = 1,
}

impl BloomSpace {
    pub const ALL: [BloomSpace; 2] = [BloomSpace::PixelGrid, BloomSpace::FullRes];

    pub fn label(self) -> &'static str {
        match self {
            Self::PixelGrid => "Pixel Grid",
            Self::FullRes => "Smooth Full-Res",
        }
    }
}

/// Chromatic aberration geometry & masking mode (`PostProcessSettings::ca_mode`).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ChromaticAberrationMode {
    #[default]
    Radial = 0,
    DirectionalScanline = 1,
}

impl ChromaticAberrationMode {
    pub const ALL: [Self; 2] = [Self::Radial, Self::DirectionalScanline];

    pub fn label(self) -> &'static str {
        match self {
            Self::Radial => "Radial Lens Dispersion",
            Self::DirectionalScanline => "Directional Scanline Streaks",
        }
    }
}

/// Anti-aliasing and spatial/temporal upscaling mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum UpscalerMode {
    /// Disabled: native 1.0x resolution, zero jitter, zero temporal pass.
    #[default]
    Off = 0,
    /// Native-resolution Temporal Anti-Aliasing with Halton(2, 3) jitter and variance clipping.
    Taa = 1,
    /// AMD FidelityFX Super Resolution 1.0 spatial EASU + RCAS sharpening from `render_scale`.
    Fsr1Spatial = 2,
    /// FSR 2-style temporal accumulation + reactive mask + EASU/RCAS upscaling from `render_scale`.
    Fsr2Temporal = 3,
}

impl UpscalerMode {
    pub const ALL: [Self; 4] = [
        Self::Off,
        Self::Taa,
        Self::Fsr1Spatial,
        Self::Fsr2Temporal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off (Native)",
            Self::Taa => "TAA (Temporal AA)",
            Self::Fsr1Spatial => "FSR 1.0 (Spatial)",
            Self::Fsr2Temporal => "FSR 2 (Temporal Upscale)",
        }
    }
}

/// Depth of Field projection mode (`PhysicalLens` thin-lens telephoto/macro OR `TiltShift` miniature band).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DofMode {
    #[default]
    Off = 0,
    PhysicalLens = 1,
    TiltShift = 2,
}

impl DofMode {
    pub const ALL: [Self; 3] = [Self::Off, Self::PhysicalLens, Self::TiltShift];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::PhysicalLens => "Physical Lens (Telephoto)",
            Self::TiltShift => "Tilt-Shift (Miniature)",
        }
    }
}

/// Where Depth of Field runs relative to pixel/painterly stylization.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DofStage {
    /// Optical HDR bokeh before auto-exposure, bloom, and stylization.
    #[default]
    PreStylizeHdr = 0,
    /// Virtual-canvas DoF after stylization so crisp pixels themselves blur into soft bokeh.
    PostStylizeVirtual = 1,
}

impl DofStage {
    pub const ALL: [Self; 2] = [Self::PreStylizeHdr, Self::PostStylizeVirtual];

    pub fn label(self) -> &'static str {
        match self {
            Self::PreStylizeHdr => "Pre-Stylize HDR (Optical)",
            Self::PostStylizeVirtual => "Post-Stylize Virtual",
        }
    }
}

/// Depth of Field configuration supporting `PhysicalLens` (telephoto/macro) and `TiltShift`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct DepthOfFieldSettings {
    pub mode: DofMode,
    pub stage: DofStage,
    /// Focal plane distance in meters (`PhysicalLens`).
    pub focus_distance: f32,
    /// Lens focal length in millimeters (`PhysicalLens`, e.g. `85.0` telephoto).
    pub focal_length_mm: f32,
    /// Lens f-stop aperture (`PhysicalLens`, e.g. `2.8`).
    pub aperture_f_stop: f32,
    /// Virtual camera sensor height in millimeters (`24.0` full-frame vertical).
    pub sensor_height_mm: f32,
    /// Maximum Circle of Confusion blur radius in pixels.
    pub max_blur_radius_px: f32,
    /// Aperture iris blade count (`0` = circular, `5..=9` = polygonal bokeh).
    pub bokeh_blades: u32,
    /// Extra energy weight multiplier on HDR specular highlights (`> 1.0`).
    pub bokeh_highlight_boost: f32,
    /// Normalized screen-space focus center `[u, v]` (`TiltShift`).
    pub tilt_focus_center: [f32; 2],
    /// Focus band orientation angle in degrees (`TiltShift`, `0` = horizontal band).
    pub tilt_angle_deg: f32,
    /// Sharp in-focus band width as fraction of screen height (`TiltShift`).
    pub tilt_band_width: f32,
    /// Smooth transition falloff width outside the focus band (`TiltShift`).
    pub tilt_falloff: f32,
    /// Maximum blur radius in pixels outside the tilt-shift band.
    pub tilt_max_blur_px: f32,
    /// Near-field CoC multiplier (`PhysicalLens`).
    pub near_blur_scale: f32,
    /// Far-field CoC multiplier (`PhysicalLens`).
    pub far_blur_scale: f32,
}

impl Default for DepthOfFieldSettings {
    fn default() -> Self {
        Self {
            mode: DofMode::Off,
            stage: DofStage::PreStylizeHdr,
            focus_distance: 8.0,
            focal_length_mm: 85.0,
            aperture_f_stop: 2.8,
            sensor_height_mm: 24.0,
            max_blur_radius_px: 16.0,
            bokeh_blades: 6,
            bokeh_highlight_boost: 1.5,
            tilt_focus_center: [0.5, 0.5],
            tilt_angle_deg: 0.0,
            tilt_band_width: 0.18,
            tilt_falloff: 0.22,
            tilt_max_blur_px: 14.0,
            near_blur_scale: 1.0,
            far_blur_scale: 1.0,
        }
    }
}

/// HDR Post-Processing settings: EV100 Exposure, UE5-style FFT Convolution Bloom, Lens FX & 8-bit Dither.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct PostProcessSettings {
    pub exposure_mode: ExposureMode,
    /// Exposure compensation in EV100 stops (`0.0` = neutral 1.0x gain).
    pub exposure_ev100: f32,
    pub auto_min_ev100: f32,
    pub auto_max_ev100: f32,
    pub auto_speed_up: f32,
    pub auto_speed_down: f32,
    pub auto_low_percent: f32,
    pub auto_high_percent: f32,

    pub bloom_enabled: bool,
    pub bloom_space: BloomSpace,
    /// GPU FFT Convolution Bloom working grid resolution (`256`, `512`, or `1024`).
    pub bloom_fft_size: BloomFftSize,
    /// Logical URI (`res://...`) or local file path to an HDR `.exr` / `.hdr` (or LDR `.png`) Fab-style PSF kernel texture.
    pub bloom_kernel_asset: String,
    /// Soft brightness threshold (`0.0` enables UE5-style full-HDR physical convolution).
    pub bloom_threshold: f32,
    pub bloom_soft_knee: f32,
    pub bloom_intensity: f32,
    /// Convolution kernel spatial scale multiplier (UE5 `ConvolutionScale`, `1.0` = nominal viewport coverage).
    pub bloom_radius: f32,
    /// Optical center UV of the convolution kernel texture (UE5 `ConvolutionCenter`, default `[0.5, 0.5]`).
    pub bloom_convolution_center: [f32; 2],
    /// Energy dispersion shaping exponent on the kernel skirt (UE5 `ConvolutionScatterDispersion`, `1.0` = raw kernel).
    pub bloom_scatter_dispersion: f32,
    /// UE5 `ConvolutionBoostMin`: minimum exposed luminance where highlight pre-filter boost begins.
    pub bloom_pre_filter_min: f32,
    /// UE5 `ConvolutionBoostMax`: exposed luminance where highlight pre-filter boost reaches full `bloom_pre_filter_mult`.
    pub bloom_pre_filter_max: f32,
    /// UE5 `ConvolutionBoostMult`: bright highlight multiplier prior to FFT convolution (`<= 1.0` disables boost).
    pub bloom_pre_filter_mult: f32,

    pub vignette_intensity: f32,
    pub chromatic_aberration: f32,
    pub ca_mode: ChromaticAberrationMode,
    /// Directional CA streak vector `[x, y]` in screen UV space.
    pub ca_dir_xy: [f32; 2],
    /// Optional `outline_group_id` mask (`0` = full screen, `> 0` = pull streaks only from matching pixels).
    pub ca_mask_outline_group_id: u16,
    /// One-sided streak displacement (`+delta` only, ideal for horizontal tower streaks).
    pub ca_one_sided: bool,
    pub sharpen_strength: f32,
    pub film_grain: f32,
    pub dither_8bit: bool,

    /// Anti-aliasing / upscaling mode (`Off` | `Taa` | `Fsr1Spatial` | `Fsr2Temporal`).
    pub upscaler_mode: UpscalerMode,
    /// Internal geometry/lighting render scale (`0.5..=1.0`) used when FSR 1.0 or FSR 2 is active.
    pub render_scale: f32,
    /// Steady-state history blend factor for TAA / FSR 2 (`0.05..=0.98`, typical `0.90`).
    pub taa_blend_factor: f32,
    /// YCoCg neighborhood variance clamp gamma (`0.5..=3.0`, typical `1.25`).
    pub taa_variance_clamp_gamma: f32,
    /// Reactive mask suppression weight for particles/high-motion/specular pixels (`0.0..=1.0`).
    pub taa_reactive_weight: f32,
    /// FidelityFX RCAS edge-aware sharpening strength (`0.0..=1.0`) applied after EASU / temporal resolve.
    pub fsr_rcas_sharpness: f32,
    /// Depth of Field (`PhysicalLens` telephoto/macro + `TiltShift` miniature band).
    pub dof: DepthOfFieldSettings,
}

impl Default for PostProcessSettings {
    fn default() -> Self {
        Self {
            exposure_mode: ExposureMode::Manual,
            exposure_ev100: 0.0,
            auto_min_ev100: -3.0,
            auto_max_ev100: 6.0,
            auto_speed_up: 3.0,
            auto_speed_down: 1.0,
            auto_low_percent: 0.10,
            auto_high_percent: 0.90,
            bloom_enabled: true,
            bloom_space: BloomSpace::FullRes,
            bloom_fft_size: BloomFftSize::Medium512,
            bloom_kernel_asset: DEFAULT_BLOOM_KERNEL_ASSET.to_string(),
            bloom_threshold: 1.0,
            bloom_soft_knee: 0.5,
            bloom_intensity: 0.25,
            bloom_radius: 1.0,
            bloom_convolution_center: [0.5, 0.5],
            bloom_scatter_dispersion: 1.0,
            bloom_pre_filter_min: 4.0,
            bloom_pre_filter_max: 16.0,
            bloom_pre_filter_mult: 1.0,
            vignette_intensity: 0.0,
            chromatic_aberration: 0.0,
            ca_mode: ChromaticAberrationMode::Radial,
            ca_dir_xy: [1.0, 0.0],
            ca_mask_outline_group_id: 0,
            ca_one_sided: false,
            sharpen_strength: 0.0,
            film_grain: 0.0,
            dither_8bit: true,
            upscaler_mode: UpscalerMode::Off,
            render_scale: 1.0,
            taa_blend_factor: 0.90,
            taa_variance_clamp_gamma: 1.25,
            taa_reactive_weight: 0.50,
            fsr_rcas_sharpness: 0.25,
            dof: DepthOfFieldSettings::default(),
        }
    }
}

impl PostProcessSettings {
    /// Returns the effective internal render scale in `[0.5, 1.0]`.
    /// When `upscaler_mode` is `Off` or `Taa`, internal render scale is fixed at `1.0`.
    pub fn effective_render_scale(&self) -> f32 {
        match self.upscaler_mode {
            UpscalerMode::Off | UpscalerMode::Taa => 1.0,
            UpscalerMode::Fsr1Spatial | UpscalerMode::Fsr2Temporal => {
                if self.render_scale.is_finite() {
                    self.render_scale.clamp(0.5, 1.0)
                } else {
                    1.0
                }
            }
        }
    }
}

fn default_sun_color() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_sun_intensity() -> f32 {
    1.0
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(default)]
pub struct LightingAtmospherePreset {
    pub sun_azimuth_deg: Option<f32>,
    pub sun_elevation_deg: Option<f32>,
    pub sun_color_srgb: Option<[f32; 3]>,
    pub sun_intensity: Option<f32>,
    pub relight_strength: Option<f32>,
    pub ambient_strength: Option<f32>,
    pub background_srgb: Option<[f32; 3]>,
    pub pipeline_mode: Option<StylizationPipelineMode>,
    pub lighting: Option<LightingSettings>,
    pub color: Option<ColorManagementSettings>,
    pub post: Option<PostProcessSettings>,
    pub volumetric_fog: Option<VolumetricFogSettings>,
    pub glyph_ascii: Option<GlyphAsciiSettings>,
}

impl LightingAtmospherePreset {
    /// Applies all present overrides in-place onto `settings` with zero splat geometry rebuild.
    pub fn apply_to(&self, settings: &mut RenderSettings) {
        if let Some(v) = self.sun_azimuth_deg {
            settings.sun_azimuth_deg = v;
        }
        if let Some(v) = self.sun_elevation_deg {
            settings.sun_elevation_deg = v;
        }
        if let Some(v) = self.sun_color_srgb {
            settings.sun_color_srgb = v;
        }
        if let Some(v) = self.sun_intensity {
            settings.sun_intensity = v.max(0.0);
        }
        if let Some(v) = self.relight_strength {
            settings.relight_strength = v;
        }
        if let Some(v) = self.ambient_strength {
            settings.ambient_strength = v;
        }
        if let Some(v) = self.background_srgb {
            settings.background_srgb = v;
        }
        if let Some(v) = self.pipeline_mode {
            settings.pipeline_mode = v;
        }
        if let Some(ref v) = self.lighting {
            settings.lighting = v.clone();
        }
        if let Some(ref v) = self.color {
            settings.color = v.clone();
        }
        if let Some(ref v) = self.post {
            settings.post = v.clone();
        }
        if let Some(ref v) = self.volumetric_fog {
            settings.volumetric_fog = v.clone();
        }
        if let Some(ref v) = self.glyph_ascii {
            settings.glyph_ascii = v.clone();
        }
    }
}

fn default_sh_max_degree() -> u8 {
    3
}
fn default_sh_strength() -> f32 {
    1.0
}

/// Edge-only 2×2 supersampling & majority voting mode applied exclusively to visible silhouette/ID/depth edges.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EdgeSupersampleMode {
    Off,
    #[default]
    Auto,
    EdgeVote2x2,
    EdgeCoverage2x2,
}

impl EdgeSupersampleMode {
    pub const ALL: [EdgeSupersampleMode; 4] = [
        EdgeSupersampleMode::Off,
        EdgeSupersampleMode::Auto,
        EdgeSupersampleMode::EdgeVote2x2,
        EdgeSupersampleMode::EdgeCoverage2x2,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Auto => "Auto (Pixel=Vote, 1x=Coverage)",
            Self::EdgeVote2x2 => "2x2 Majority Vote",
            Self::EdgeCoverage2x2 => "2x2 Smooth Coverage",
        }
    }

    /// Resolve `Auto` into discrete majority vote for Pixel Art (`pixel_scale > 1`)
    /// or fractional 4× coverage AA for Smooth (`pixel_scale == 1`).
    pub fn resolve(self, pixel_scale: u32) -> u32 {
        match self {
            Self::Off => 0,
            Self::Auto => {
                if pixel_scale > 1 {
                    1
                } else {
                    2
                }
            }
            Self::EdgeVote2x2 => 1,
            Self::EdgeCoverage2x2 => 2,
        }
    }
}

fn default_lod_one() -> f32 {
    1.0
}
fn default_lod_error_px() -> f32 {
    1.5
}
fn default_lod_density_mult() -> f32 {
    0.85
}
fn default_subpixel_cull_px() -> f32 {
    0.18
}
fn default_lod_hysteresis() -> f32 {
    0.10
}

/// Global GPU LOD & HLOD rendering controls (`RenderSettings::lod`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct LodSettings {
    /// Master switch for GPU cluster-tree LOD, in-cluster prefix LOD, and entity `LodGroupComp`.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Enable GPU hierarchical Cluster-Tree Cut over `SPXG v2` multi-LOD hierarchies.
    #[serde(default = "default_true")]
    pub cluster_tree_lod: bool,
    /// Global LOD detail bias (`> 1.0` = finer detail, `< 1.0` = coarser; clamped `0.1..=4.0`).
    #[serde(default = "default_lod_one")]
    pub lod_bias: f32,
    /// Screen-space geometric error threshold in pixels for Cluster-Tree Cut (`0.25..=16.0`, default `1.5`).
    #[serde(default = "default_lod_error_px")]
    pub pixel_error_threshold: f32,
    /// In-cluster prefix LOD density multiplier (`area_px * lod_density_mult`, default `0.85`).
    #[serde(default = "default_lod_density_mult")]
    pub lod_density_mult: f32,
    /// Sub-pixel cluster/instance rejection threshold in pixels (default `0.18`).
    #[serde(default = "default_subpixel_cull_px")]
    pub subpixel_cull_px: f32,
    /// Hysteresis fraction (`0.0..=0.35`, default `0.10`) preventing frame-to-frame LOD oscillation.
    #[serde(default = "default_lod_hysteresis")]
    pub hysteresis: f32,
    /// Master switch for scene-level HLOD proxy switching.
    #[serde(default = "default_true")]
    pub hlod_enabled: bool,
    /// In Studio Edit mode, preview HLOD proxy replacement (default `false` so picking hits source entities).
    #[serde(default)]
    pub hlod_preview_in_edit: bool,
    /// Optional forced global LOD override (`None` = automatic, `Some(0..=3)` = pin to level).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forced_lod: Option<u8>,
}

impl Default for LodSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            cluster_tree_lod: true,
            lod_bias: default_lod_one(),
            pixel_error_threshold: default_lod_error_px(),
            lod_density_mult: default_lod_density_mult(),
            subpixel_cull_px: default_subpixel_cull_px(),
            hysteresis: default_lod_hysteresis(),
            hlod_enabled: true,
            hlod_preview_in_edit: false,
            forced_lod: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RenderSettings {
    pub pixel_scale: u32,
    pub sort_mode: SortMode,
    /// P2: Use 32-byte compact static splat storage (`SplatCompact32B`, 50% VRAM) during GPU projection when available.
    #[serde(default)]
    pub use_compact_32b_static: bool,
    pub splat_scale: f32,
    #[serde(default = "default_sh_max_degree")]
    pub sh_max_degree: u8,
    #[serde(default = "default_sh_strength")]
    pub sh_strength: f32,
    pub footprint_override: Option<FootprintShape>,
    pub footprint_softness: f32,
    pub use_color_ramps: bool,
    pub dither_mode: DitherMode,
    pub dither_strength: f32,
    pub outline_enabled: bool,
    pub outline_depth_thresh: f32,
    pub outline_normal_thresh: f32,
    pub outline_color_srgb: [f32; 3],
    #[serde(default)]
    pub edge_supersample: EdgeSupersampleMode,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    #[serde(default = "default_sun_color")]
    pub sun_color_srgb: [f32; 3],
    #[serde(default = "default_sun_intensity")]
    pub sun_intensity: f32,
    pub relight_strength: f32,
    pub ambient_strength: f32,
    pub background_srgb: [f32; 3],
    pub animate: bool,
    pub anim_speed: f32,
    pub debug_view: DebugView,
    #[serde(default)]
    pub pipeline_mode: StylizationPipelineMode,
    #[serde(default)]
    pub lighting: LightingSettings,
    #[serde(default)]
    pub color: ColorManagementSettings,
    #[serde(default)]
    pub post: PostProcessSettings,
    #[serde(default)]
    pub volume: VolumeSettings,
    #[serde(default)]
    pub volumetric_fog: VolumetricFogSettings,
    #[serde(default)]
    pub painterly: PainterlySettings,
    #[serde(default)]
    pub glyph_ascii: GlyphAsciiSettings,
    #[serde(default)]
    pub debug_config: RenderDebugConfig,
    #[serde(default)]
    pub lod: LodSettings,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            pixel_scale: 3,
            sort_mode: SortMode::GpuRadix,
            use_compact_32b_static: false,
            splat_scale: 1.0,
            sh_max_degree: default_sh_max_degree(),
            sh_strength: default_sh_strength(),
            footprint_override: None,
            footprint_softness: 0.04,
            use_color_ramps: true,
            dither_mode: DitherMode::Bayer4x4,
            dither_strength: 0.72,
            outline_enabled: true,
            outline_depth_thresh: 0.55,
            outline_normal_thresh: -1.0,
            outline_color_srgb: [0.08, 0.06, 0.12],
            edge_supersample: EdgeSupersampleMode::Auto,
            sun_azimuth_deg: 38.0,
            sun_elevation_deg: 54.0,
            sun_color_srgb: default_sun_color(),
            sun_intensity: default_sun_intensity(),
            relight_strength: 1.0,
            ambient_strength: 0.36,
            background_srgb: [0.11, 0.15, 0.26],
            animate: true,
            anim_speed: 1.0,
            debug_view: DebugView::Final,
            pipeline_mode: StylizationPipelineMode::StylizedHdrToPixel,
            lighting: LightingSettings::default(),
            color: ColorManagementSettings::default(),
            post: PostProcessSettings::default(),
            volume: VolumeSettings::default(),
            volumetric_fog: VolumetricFogSettings::default(),
            painterly: PainterlySettings::default(),
            glyph_ascii: GlyphAsciiSettings::default(),
            debug_config: RenderDebugConfig::default(),
            lod: LodSettings::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct StyleUniform {
    pub splat_params: [f32; 4],
    pub sun_relight: [f32; 4],
    pub bg_ambient: [f32; 4],
    pub post_params: [f32; 4],
    pub outline_color_norm: [f32; 4],
    pub counts_debug: [u32; 4],
    /// Linear RGB directional sun tint (xyz) + padding (w = 1.0).
    pub sun_color: [f32; 4],
}

fn srgb_f32_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl RenderSettings {
    /// Effective virtual pixel downscale factor for the active `pipeline_mode`.
    /// Non-pixel modes (`None`, `PainterlyImpasto`, `GlyphAscii`) always run at native `1x`
    /// while preserving the user's saved `pixel_scale` for when they return to `StylizedHdrToPixel`.
    #[inline]
    pub fn effective_pixel_scale(&self) -> u32 {
        match self.pipeline_mode {
            StylizationPipelineMode::StylizedHdrToPixel => self.pixel_scale.clamp(1, 8),
            StylizationPipelineMode::None
            | StylizationPipelineMode::PainterlyImpasto
            | StylizationPipelineMode::GlyphAscii => 1,
        }
    }

    pub fn sun_direction(&self) -> Vec3 {
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elevation_deg.to_radians();
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize()
    }

    pub fn to_uniform(&self, total_splats: u32, padded_splats: u32) -> StyleUniform {
        let sun = self.sun_direction();
        let fp_override = match self.footprint_override {
            None => 0.0,
            Some(fp) => (fp as u8 + 1) as f32,
        };
        StyleUniform {
            splat_params: [
                self.splat_scale,
                fp_override,
                self.footprint_softness,
                0.0,
            ],
            sun_relight: [sun.x, sun.y, sun.z, self.relight_strength.clamp(0.0, 1.0)],
            bg_ambient: [
                srgb_f32_to_linear(self.background_srgb[0]),
                srgb_f32_to_linear(self.background_srgb[1]),
                srgb_f32_to_linear(self.background_srgb[2]),
                self.ambient_strength,
            ],
            post_params: [
                self.dither_mode as u32 as f32,
                self.dither_strength,
                if self.outline_enabled { 1.0 } else { 0.0 },
                self.outline_depth_thresh,
            ],
            outline_color_norm: [
                srgb_f32_to_linear(self.outline_color_srgb[0]),
                srgb_f32_to_linear(self.outline_color_srgb[1]),
                srgb_f32_to_linear(self.outline_color_srgb[2]),
                self.outline_normal_thresh,
            ],
            counts_debug: [
                total_splats,
                padded_splats,
                self.debug_view as u32,
                if self.animate { 1u32 } else { 0u32 },
            ],
            sun_color: [
                srgb_f32_to_linear(self.sun_color_srgb[0]),
                srgb_f32_to_linear(self.sun_color_srgb[1]),
                srgb_f32_to_linear(self.sun_color_srgb[2]),
                self.sun_intensity.max(0.0),
            ],
        }
    }

    /// Preset 0: Desktop Realistic PBR (`None`, zero stylization, native 1:1 resolution, ACES Filmic,
    /// Cluster-BVH Glossy RT Reflections enabled with `max_roughness = 0.38`, ReSTIR DI enabled).
    pub fn apply_none_pbr_preset(&mut self) {
        self.pipeline_mode = StylizationPipelineMode::None;
        self.pixel_scale = 1;
        self.outline_enabled = false;
        self.dither_mode = DitherMode::None;
        self.dither_strength = 0.0;
        self.use_compact_32b_static = false;
        self.lighting.shadow_filter = ShadowFilterMode::SmoothPcf;
        self.lighting.split_shading_normal = true;
        self.lighting.rt_glossy_reflections = true;
        self.lighting.rt_glossy_max_roughness = 0.38;
        self.lighting.restir_di_enabled = true;
        self.color.tonemapper = TonemapperKind::AcesFilmic;
        self.post.bloom_enabled = true;
        self.post.bloom_space = BloomSpace::FullRes;
        self.post.bloom_intensity = 0.20;
        self.post.vignette_intensity = 0.0;
    }

    /// Preset 1: Stylized PBR Pixel Art (`StylizedHdrToPixel`, crisp Bayer/OKLab/Ramp quantization;
    /// keeps `rt_glossy_reflections = false` for free Hi-Z SSR + VCT + HDRI PMREM).
    pub fn apply_stylized_pbr_pixel_preset(&mut self) {
        self.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        self.pixel_scale = 3;
        self.outline_enabled = true;
        self.dither_mode = DitherMode::Bayer4x4;
        self.dither_strength = 0.72;
        self.use_color_ramps = true;
        self.use_compact_32b_static = false;
        self.lighting.shadow_filter = ShadowFilterMode::BayerDithered;
        self.lighting.rt_glossy_reflections = false;
        self.color.tonemapper = TonemapperKind::PbrNeutral;
        self.post.bloom_enabled = true;
        self.post.bloom_space = BloomSpace::PixelGrid;
        self.post.bloom_intensity = 0.22;
        self.post.vignette_intensity = 0.0;
    }

    /// Preset 2: Painterly Oil Painting (3DGS layered procedural brushstrokes + balanced impasto relief;
    /// keeps `rt_glossy_reflections = false` for free Hi-Z SSR + VCT + HDRI PMREM).
    pub fn apply_painterly_oil_preset(&mut self) {
        self.pipeline_mode = StylizationPipelineMode::PainterlyImpasto;
        self.pixel_scale = 1;
        self.outline_enabled = false;
        self.dither_mode = DitherMode::None;
        self.dither_strength = 0.0;
        self.use_compact_32b_static = false;
        self.lighting.shadow_filter = ShadowFilterMode::SmoothPcf;
        self.lighting.rt_glossy_reflections = false;
        self.color.tonemapper = TonemapperKind::AgX;
        self.post.bloom_enabled = true;
        self.post.bloom_space = BloomSpace::FullRes;
        self.post.bloom_intensity = 0.10;
        self.post.vignette_intensity = 0.08;
        self.painterly = PainterlySettings::oil_default();
    }

    /// Preset 3: Thick Impasto (heavy-body oil ridges, strong edge paint load & specular catchlights).
    pub fn apply_painterly_impasto_preset(&mut self) {
        self.apply_painterly_oil_preset();
        self.painterly = PainterlySettings::impasto_default();
        self.post.bloom_intensity = 0.14;
    }

    /// Preset 4: Watercolor Wash (translucent layered pigment, strong cold-press paper tooth & handmade ink lines).
    pub fn apply_painterly_watercolor_preset(&mut self) {
        self.apply_painterly_oil_preset();
        self.color.tonemapper = TonemapperKind::PbrNeutral;
        self.post.bloom_intensity = 0.02;
        self.post.vignette_intensity = 0.04;
        self.painterly = PainterlySettings::watercolor_default();
    }

    /// Preset 5: Anime Cel (Japanese anime cel-shaded hand-painted tapered brushstrokes,
    /// stepped backlit rim band, colored pressure-tapered G-Pen ink & optional shadow pen-hatching).
    pub fn apply_painterly_anime_cel_preset(&mut self) {
        self.apply_painterly_oil_preset();
        self.color.tonemapper = TonemapperKind::PbrNeutral;
        self.post.bloom_enabled = true;
        self.post.bloom_space = BloomSpace::FullRes;
        self.post.bloom_intensity = 0.14;
        self.post.vignette_intensity = 0.04;
        self.painterly = PainterlySettings::anime_cel_default();
    }

    /// Preset 5: WebGPU / Mobile Balanced Profile (disables RT Glossy ray-tracing in favor of
    /// free Hi-Z SSR + Surfel VCT + HDRI PMREM; keeps ReSTIR DI enabled and 32B compact static off).
    pub fn apply_web_mobile_preset(&mut self) {
        self.use_compact_32b_static = false;
        self.lighting.rt_glossy_reflections = false;
        self.lighting.restir_di_enabled = true;
        self.lighting.gi_quality_preset = GiQualityPreset::WebGpu;
        self.lighting.gi_atrous_iterations = 2;
        self.lighting.gi_bounce_alloc_enabled = true;
        self.lighting.gi_emissive_mis_enabled = true;
    }

    /// Apply platform/GPU quality tier guardrails (`High` Desktop Realistic enables RT Glossy at
    /// `max_roughness = 0.38`; `Medium` WebGPU & `Mobile` keep RT Glossy off for free SSR+VCT+PMREM).
    pub fn apply_quality_tier(&mut self, tier: engine_core::platform::RenderQualityTier) {
        self.use_compact_32b_static = false;
        match tier {
            engine_core::platform::RenderQualityTier::High => {
                if self.pipeline_mode == StylizationPipelineMode::None {
                    self.lighting.rt_glossy_reflections = true;
                    self.lighting.rt_glossy_max_roughness = 0.38;
                } else {
                    self.lighting.rt_glossy_reflections = false;
                }
                self.lighting.restir_di_enabled = true;
                self.lighting.gi_quality_preset = GiQualityPreset::DesktopHigh;
                self.lighting.gi_atrous_iterations = 2;
                self.lighting.gi_bounce_alloc_enabled = true;
                self.lighting.gi_emissive_mis_enabled = true;
            }
            engine_core::platform::RenderQualityTier::Medium => {
                self.lighting.rt_glossy_reflections = false;
                self.lighting.restir_di_enabled = true;
                self.lighting.gi_quality_preset = GiQualityPreset::WebGpu;
                self.lighting.gi_atrous_iterations = 2;
                self.lighting.gi_bounce_alloc_enabled = true;
                self.lighting.gi_emissive_mis_enabled = true;
            }
            engine_core::platform::RenderQualityTier::Mobile => {
                self.lighting.rt_glossy_reflections = false;
                self.lighting.restir_di_enabled = true;
                self.lighting.gi_quality_preset = GiQualityPreset::Mobile;
                self.lighting.gi_atrous_iterations = 1;
                self.lighting.gi_bounce_alloc_enabled = false;
                self.lighting.gi_emissive_mis_enabled = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::camera::{OrbitCamera, ProjectionMode};

    #[test]
    fn style_presets_and_uniform_packing_are_valid_and_deterministic() {
        // 1. Stylized PBR Pixel preset
        let mut s_pixel = RenderSettings::default();
        s_pixel.apply_stylized_pbr_pixel_preset();
        assert_eq!(s_pixel.pipeline_mode, StylizationPipelineMode::StylizedHdrToPixel);
        assert_eq!(s_pixel.pixel_scale, 3);
        assert!(s_pixel.outline_enabled);
        assert_eq!(s_pixel.dither_mode, DitherMode::Bayer4x4);
        assert_eq!(s_pixel.color.tonemapper, TonemapperKind::PbrNeutral);
        assert_eq!(s_pixel.post.bloom_space, BloomSpace::PixelGrid);

        // 2. Painterly Oil Painting preset
        let mut s_oil = RenderSettings::default();
        s_oil.apply_painterly_oil_preset();
        assert_eq!(s_oil.pipeline_mode, StylizationPipelineMode::PainterlyImpasto);
        assert_eq!(s_oil.pixel_scale, 1);
        assert_eq!(s_oil.color.tonemapper, TonemapperKind::AgX);
        assert_eq!(s_oil.post.bloom_space, BloomSpace::FullRes);

        // 3. Painterly Thick Impasto preset
        let mut s_impasto = RenderSettings::default();
        s_impasto.apply_painterly_impasto_preset();
        assert_eq!(s_impasto.pipeline_mode, StylizationPipelineMode::PainterlyImpasto);
        assert!(s_impasto.painterly.relief_strength > s_oil.painterly.relief_strength);
        assert!(s_impasto.painterly.edge_paint_load > s_oil.painterly.edge_paint_load);

        // 4. Painterly Watercolor preset
        let mut s_wc = RenderSettings::default();
        s_wc.apply_painterly_watercolor_preset();
        assert_eq!(s_wc.pipeline_mode, StylizationPipelineMode::PainterlyImpasto);
        assert_eq!(s_oil.painterly.medium, PainterlyMedium::Oil);
        assert_eq!(s_impasto.painterly.medium, PainterlyMedium::Impasto);
        assert_eq!(s_wc.painterly.medium, PainterlyMedium::Watercolor);
        assert!(s_wc.painterly.paper_strength > s_oil.painterly.paper_strength);
        assert!(s_wc.painterly.paint_opacity < s_oil.painterly.paint_opacity);
        assert!(s_wc.painterly.watercolor_edge_darkening > 0.5);
        assert!(s_wc.painterly.watercolor_granulation > 0.3);
        assert!(s_wc.painterly.watercolor_paper_reserve > 0.2);
        assert!(s_wc.painterly.ink_outline_enabled);

        // 5. Painterly Anime Cel preset
        let mut s_anime = RenderSettings::default();
        s_anime.apply_painterly_anime_cel_preset();
        assert_eq!(s_anime.pipeline_mode, StylizationPipelineMode::PainterlyImpasto);
        assert_eq!(s_anime.color.tonemapper, TonemapperKind::PbrNeutral);
        assert_eq!(s_anime.painterly.medium, PainterlyMedium::AnimeCel);
        assert_eq!(s_anime.painterly.anime_cel_steps, 3);
        assert!(s_anime.painterly.anime_rim_strength > 0.3);
        assert!(s_anime.painterly.ink_outline_enabled);
        assert_eq!(s_anime.painterly.relief_strength, 0.0);
        assert_eq!(PainterlyMedium::Oil.tile_sizes(), [28, 14, 7]);
        assert_eq!(PainterlyMedium::Impasto.tile_sizes(), [24, 12, 6]);
        assert_eq!(PainterlyMedium::Watercolor.tile_sizes(), [40, 20, 10]);
        assert_eq!(PainterlyMedium::AnimeCel.tile_sizes(), [24, 12, 6]);
        assert!(s_impasto.painterly.impasto_specular > s_oil.painterly.impasto_specular * 4.0);
        assert!(s_wc.post.bloom_intensity < s_oil.post.bloom_intensity);

        let legacy_paint: PainterlySettings = serde_json::from_str(r#"{"brush_size":1.2}"#).unwrap();
        assert_eq!(legacy_paint.medium, PainterlyMedium::Oil);
        assert!((legacy_paint.edge_overhang_px - 2.0).abs() < 1e-5);
        assert_eq!(legacy_paint.anime_cel_steps, 3);
        assert!((legacy_paint.anime_cel_softness - 0.14).abs() < 1e-5);

        // 4. StyleUniform packing via to_uniform + Pod byte representation
        s_pixel.footprint_override = Some(FootprintShape::Diamond);
        s_pixel.debug_view = DebugView::Normals;
        let u = s_pixel.to_uniform(1234, 2048);
        assert_eq!(std::mem::size_of::<StyleUniform>(), 7 * 16);
        assert_eq!(bytemuck::bytes_of(&u).len(), 112);
        assert!((u.splat_params[0] - s_pixel.splat_scale).abs() < 1e-6);
        assert_eq!(u.splat_params[1], (FootprintShape::Diamond as u8 + 1) as f32);
        assert_eq!(u.splat_params[3], 0.0);
        let sun = Vec3::new(u.sun_relight[0], u.sun_relight[1], u.sun_relight[2]);
        assert!((sun.length() - 1.0).abs() < 1e-5, "sun dir must be normalized");
        assert_eq!(u.post_params[0], DitherMode::Bayer4x4 as u32 as f32);
        assert_eq!(u.post_params[2], 1.0);
        assert_eq!(u.counts_debug, [1234, 2048, DebugView::Normals as u32, 1]);
        assert_eq!(u.sun_color[3], 1.0);

        assert_eq!(StylizationPipelineMode::ALL.len(), 4);
        let mut s_none = RenderSettings::default();
        s_none.pixel_scale = 4;
        s_none.pipeline_mode = StylizationPipelineMode::None;
        assert_eq!(s_none.effective_pixel_scale(), 1);
        assert_eq!(s_none.to_uniform(10, 16).splat_params[3], 0.0);
        s_none.pipeline_mode = StylizationPipelineMode::StylizedHdrToPixel;
        assert_eq!(s_none.effective_pixel_scale(), 4);
        s_none.apply_none_pbr_preset();
        assert_eq!(s_none.pipeline_mode, StylizationPipelineMode::None);
        assert_eq!(s_none.color.tonemapper, TonemapperKind::AcesFilmic);
        assert!(s_none.lighting.rt_glossy_reflections);
        assert!(
            (0.35..=0.42).contains(&s_none.lighting.rt_glossy_max_roughness),
            "Desktop realistic preset rt_glossy_max_roughness must be within 0.35..=0.42"
        );
        assert!(s_none.lighting.restir_di_enabled);
        assert!(!s_none.use_compact_32b_static);
        // Stylized & Web/Mobile presets must keep rt_glossy_reflections = false & compact32 = false
        assert!(!s_pixel.lighting.rt_glossy_reflections);
        assert!(!s_oil.lighting.rt_glossy_reflections);
        assert!(!s_impasto.lighting.rt_glossy_reflections);
        assert!(!s_wc.lighting.rt_glossy_reflections);
        s_none.apply_web_mobile_preset();
        assert!(!s_none.lighting.rt_glossy_reflections);
        assert!(s_none.lighting.restir_di_enabled);
        assert!(!s_none.use_compact_32b_static);
        s_none.apply_quality_tier(engine_core::platform::RenderQualityTier::High);
        assert!(s_none.lighting.rt_glossy_reflections);
        s_none.apply_quality_tier(engine_core::platform::RenderQualityTier::Medium);
        assert!(!s_none.lighting.rt_glossy_reflections);
        s_none.apply_quality_tier(engine_core::platform::RenderQualityTier::Mobile);
        assert!(!s_none.lighting.rt_glossy_reflections);
        assert_eq!(
            serde_json::from_str::<StylizationPipelineMode>("\"none\"").unwrap(),
            StylizationPipelineMode::None
        );
        assert_eq!(
            serde_json::from_str::<StylizationPipelineMode>("\"off\"").unwrap(),
            StylizationPipelineMode::None
        );
        let g = GlyphAsciiSettings::default();
        assert_eq!(g.cell_size_px, 8);

        // Enum u8 roundtrips & JsonSchema generation stability
        for fp in FootprintShape::ALL {
            assert_eq!(FootprintShape::from_u8(fp as u8), fp);
        }
        for mode in [
            AnimMode::Static,
            AnimMode::WindSway,
            AnimMode::BobFloat,
            AnimMode::WaterFall,
            AnimMode::OrbitSwirl,
            AnimMode::PulseBreath,
        ] {
            assert_eq!(AnimMode::from_u8(mode as u8), mode);
        }
        #[cfg(feature = "schema")]
        {
        let schema = schemars::schema_for!(RenderSettings);
        assert_eq!(
            schema.schema.metadata.as_ref().and_then(|m| m.title.as_deref()),
            Some("RenderSettings")
        );
        }

        // Convolution Bloom FFT tier defaults + legacy PostProcessSettings JSON backwards compatibility
        for tier in BloomFftSize::ALL {
            assert!(tier.dim().is_power_of_two());
            assert!(!tier.label().is_empty());
        }
        assert_eq!(BUILTIN_BLOOM_KERNELS.len(), 5);
        assert_eq!(BUILTIN_BLOOM_KERNELS[0].1, DEFAULT_BLOOM_KERNEL_ASSET);
        let legacy_post: PostProcessSettings = serde_json::from_str(
            r#"{"bloom_enabled":true,"bloom_threshold":1.2,"bloom_intensity":0.4,"bloom_radius":1.25}"#,
        )
        .expect("legacy PostProcessSettings JSON must deserialize cleanly");
        assert_eq!(legacy_post.bloom_fft_size, BloomFftSize::Medium512);
        assert_eq!(legacy_post.bloom_kernel_asset, DEFAULT_BLOOM_KERNEL_ASSET);
        assert_eq!(legacy_post.bloom_convolution_center, [0.5, 0.5]);
        assert_eq!(legacy_post.bloom_scatter_dispersion, 1.0);
        assert_eq!(legacy_post.bloom_pre_filter_mult, 1.0);
    }

    #[test]
    fn rolled_orbit_camera_maintains_orthonormal_basis_and_ray_projection_parity() {
        for mode in [ProjectionMode::Orthographic, ProjectionMode::Perspective] {
            let mut cam = OrbitCamera::new_isometric();
            cam.projection = mode;
            cam.pixel_snap = false;
            cam.roll_rad = 0.42; // Dutch angle / spline banking roll

            let (fwd, right, up) = cam.basis();
            assert!((fwd.length() - 1.0).abs() < 1e-5);
            assert!((right.length() - 1.0).abs() < 1e-5);
            assert!((up.length() - 1.0).abs() < 1e-5);
            assert!(fwd.dot(right).abs() < 1e-5);
            assert!(fwd.dot(up).abs() < 1e-5);
            assert!(right.dot(up).abs() < 1e-5);

            // Roll tilts `up` away from unrolled world Y projection
            let mut unrolled = cam.clone();
            unrolled.roll_rad = 0.0;
            let (_, _, up0) = unrolled.basis();
            assert!(
                up.dot(up0) < 0.96,
                "roll_rad=0.42 must visibly rotate camera up vector"
            );

            // Projection <-> ray roundtrip stays consistent under non-zero roll
            let p = Vec3::new(0.75, 0.35, -0.45);
            let (uv, depth) = cam.world_to_screen_uv(p, 320, 200).expect("visible");
            assert!(depth > 0.0);
            let (ro, rd) = cam.screen_uv_ray(uv.x, uv.y, 320.0 / 200.0);
            let closest = ro + rd * (p - ro).dot(rd);
            assert!(
                (closest - p).length() < 1e-3,
                "rolled camera ray mismatch ({mode:?}): {}",
                (closest - p).length()
            );

            let uniform = cam.build_uniform(320, 200, 1.5);
            assert!(uniform.view.iter().flatten().all(|v| v.is_finite()));
            assert!(uniform.proj.iter().flatten().all(|v| v.is_finite()));
            assert!(uniform.view_proj.iter().flatten().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn extended_debug_view_and_render_debug_config_roundtrip_and_uniform_packing() {
        use std::collections::HashSet;
        assert_eq!(DebugView::ALL.len(), 56);
        let ids: HashSet<u32> = DebugView::ALL.iter().map(|v| *v as u32).collect();
        assert_eq!(ids.len(), 56, "all DebugView discriminants must be unique");

        for &dv in &DebugView::ALL {
            assert!(!dv.label().is_empty());
            assert!(!dv.short_label().is_empty());
            assert_eq!(DebugView::from_name(&format!("{:?}", dv)).is_some() || dv.label().len() > 0, true);
        }
        assert_eq!(DebugView::from_name("direct"), Some(DebugView::DirectLighting));
        assert_eq!(DebugView::from_name("direct_diff"), Some(DebugView::DirectDiffuse));
        assert_eq!(DebugView::from_name("direct_spec"), Some(DebugView::DirectSpecular));
        assert_eq!(DebugView::from_name("shadow_spp"), Some(DebugView::ShadowAdaptiveSpp));
        assert_eq!(
            DebugView::from_name("shadow_adaptive_spp"),
            Some(DebugView::ShadowAdaptiveSpp)
        );
        assert!(DebugView::ShadowAdaptiveSpp.is_direct_only());
        assert_eq!(DebugView::ShadowAdaptiveSpp.legend().len(), 5);
        assert!(LightingSettings::default().shadow_adaptive_rays);
        assert_eq!(DebugView::from_name("indirect"), Some(DebugView::IndirectLighting));
        assert_eq!(DebugView::from_name("sky_ibl"), Some(DebugView::SkyIbl));
        assert_eq!(DebugView::from_name("vct"), Some(DebugView::SurfelVct));
        assert_eq!(DebugView::from_name("world_rc"), Some(DebugView::WorldRc));
        assert_eq!(DebugView::from_name("ssrc"), Some(DebugView::WorldRc));
        assert_eq!(DebugView::from_name("ssgi"), Some(DebugView::WorldRc));
        assert_eq!(DebugView::from_name("lighting_only"), Some(DebugView::LightingOnly));
        assert_eq!(DebugView::from_name("ev"), Some(DebugView::FalseColorExposure));
        assert_eq!(DebugView::from_name("nan"), Some(DebugView::NanInfDetector));
        assert_eq!(DebugView::from_name("chemistry"), Some(DebugView::ChemistryField));
        assert_eq!(DebugView::from_name("chem_field"), Some(DebugView::ChemistryField));
        assert_eq!(DebugView::ChemistryField.legend().len(), 8);
        assert_eq!(DebugView::from_name("lod"), Some(DebugView::LodLevel));
        assert_eq!(DebugView::from_name("hlod"), Some(DebugView::HlodClusters));
        assert_eq!(DebugView::LodLevel.legend().len(), 5);
        assert_eq!(DebugView::HlodClusters.legend().len(), 4);

        let mut cfg = RenderDebugConfig::default();
        assert!(cfg.is_default_clean());
        assert_eq!(cfg.show_flags.to_bitmask(), RenderShowFlags::ALL_MASK);
        cfg.show_flags.direct_sun = false;
        cfg.show_flags.world_rc = false;
        cfg.override_neutral_albedo = true;
        cfg.override_roughness = Some(0.25);
        cfg.compare_mode = DebugCompareMode::SplitScreen;
        cfg.split_x = 0.62;
        assert!(!cfg.is_default_clean());
        let (flags, params) = cfg.to_uniform_pair();
        assert_eq!(flags[0] & RenderShowFlags::BIT_DIRECT_SUN, 0);
        assert_eq!(flags[0] & RenderShowFlags::BIT_WORLD_RC, 0);
        assert_eq!(flags[1], 0b011);
        assert_eq!(flags[2], DebugCompareMode::SplitScreen as u32);
        assert!((params[0] - 0.62).abs() < 1e-5);
        assert!((params[1] - 0.25).abs() < 1e-5);
        assert_eq!(std::mem::size_of::<RenderDebugUniform>(), 32);
    }

    #[test]
    fn legacy_ron_gi_aliases_deserialize_cleanly() {
        assert_eq!(ron::from_str::<DebugView>("ssrc").unwrap(), DebugView::WorldRc);
        assert_eq!(ron::from_str::<DebugView>("ssgi").unwrap(), DebugView::WorldRc);
        assert_eq!(
            ron::from_str::<GiTier>("full_vct_ssgi_ssr").unwrap(),
            GiTier::WorldRcVctSsr
        );
        assert_eq!(
            ron::from_str::<GiTier>("radiance_cascades").unwrap(),
            GiTier::WorldRcVctSsr
        );

        let flags: RenderShowFlags = ron::from_str("(ssrc: false, ssgi: false)").unwrap();
        assert!(!flags.world_rc);
        assert!(flags.direct_sun);

        let lighting: LightingSettings =
            ron::from_str("(gi_tier: full_vct_ssgi_ssr, ssgi_intensity: 1.05)").unwrap();
        assert_eq!(lighting.gi_tier, GiTier::WorldRcVctSsr);

        let legacy_full_ron: RenderSettings = ron::from_str(
            r#"(
                pixel_scale: 1,
                sort_mode: gpu_radix,
                raster_mode: legacy_early_z,
                normal_filter_mode: object_ewa,
                stochastic_alpha: true,
                splat_scale: 1.0,
                footprint_override: None,
                footprint_softness: 0.04,
                bayer_alpha_dither: false,
                use_color_ramps: false,
                dither_mode: none,
                dither_strength: 0.0,
                outline_enabled: false,
                outline_depth_thresh: 0.55,
                outline_normal_thresh: -1.0,
                outline_color_srgb: (0.08, 0.06, 0.12),
                sun_azimuth_deg: 45.0,
                sun_elevation_deg: 45.0,
                relight_strength: 1.0,
                ambient_strength: 0.25,
                background_srgb: (0.1, 0.1, 0.1),
                animate: true,
                anim_speed: 1.0,
                debug_view: final,
            )"#,
        )
        .expect("legacy RON with removed raster_mode/normal_filter_mode/stochastic_alpha fields must deserialize cleanly");
        assert_eq!(legacy_full_ron.pixel_scale, 1);

        let mut legacy_json_val = serde_json::to_value(RenderSettings::default()).unwrap();
        legacy_json_val
            .as_object_mut()
            .unwrap()
            .insert("stochastic_alpha".to_string(), serde_json::json!(true));
        let legacy_json: RenderSettings = serde_json::from_value(legacy_json_val)
            .expect("legacy JSON with removed stochastic_alpha field must deserialize cleanly");
        assert_eq!(legacy_json.pixel_scale, RenderSettings::default().pixel_scale);
    }

    #[test]
    fn render_settings_presets_ron_json_roundtrip() {
        let mut presets = [
            RenderSettings::default(),
            RenderSettings::default(),
            RenderSettings::default(),
            RenderSettings::default(),
            RenderSettings::default(),
        ];
        presets[0].apply_stylized_pbr_pixel_preset();
        presets[1].apply_painterly_oil_preset();
        presets[2].apply_painterly_impasto_preset();
        presets[3].apply_painterly_watercolor_preset();
        presets[4].apply_painterly_anime_cel_preset();
        for rs in &presets {
            let j = serde_json::to_string(rs).unwrap();
            let j_back: RenderSettings = serde_json::from_str(&j).unwrap();
            assert_eq!(j_back.pipeline_mode, rs.pipeline_mode);
            assert_eq!(j_back.pixel_scale, rs.pixel_scale);
            assert_eq!(j_back.dither_mode, rs.dither_mode);
            assert_eq!(j_back.color, rs.color);
            assert_eq!(j_back.post, rs.post);
            assert_eq!(j_back.painterly, rs.painterly);

            let r = ron::ser::to_string_pretty(rs, Default::default()).unwrap();
            let r_back: RenderSettings = ron::from_str(&r).unwrap();
            assert_eq!(r_back.pipeline_mode, rs.pipeline_mode);
            assert_eq!(r_back.pixel_scale, rs.pixel_scale);
            assert_eq!(r_back.lighting, rs.lighting);
            assert_eq!(r_back.volume, rs.volume);
            assert_eq!(r_back.painterly, rs.painterly);
        }
    }
}
