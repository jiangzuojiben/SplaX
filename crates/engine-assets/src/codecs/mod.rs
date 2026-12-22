pub mod compressed_ply;
pub mod fbx_bridge;
pub mod gltf_codec;
pub mod mesh_to_splats;
pub mod normal_orient;
pub mod obj_codec;
pub mod ply_codec;
pub mod skp_codec;
pub mod spz_codec;
pub mod stl_codec;
pub mod vox_codec;

use engine_splat::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, compute_bounds, covariance_from_quat_scale,
    decompose_covariance_jacobi_oriented, unpack_normal_anim,
};
use glam::{Mat3, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Hard upper bound on imported splats to prevent OOM attacks from malformed headers.
pub const MAX_IMPORT_SPLATS: usize = 10_000_000;

/// Supported standard 3D & 3DGS interchange formats.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AssetFormat {
    Ply,
    CompressedPly,
    Spz,
    DotSplat,
    InkRaw,
    SpxgV2,
    Glb,
    Gltf,
    Obj,
    Stl,
    Skp,
    Vox,
}

impl AssetFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if fname.ends_with(".compressed.ply") {
            return Some(AssetFormat::CompressedPly);
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        Self::from_str_name(&ext)
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ply" => Some(AssetFormat::Ply),
            "compressed.ply" | "compressed-ply" | "compressed_ply" | "cply" => {
                Some(AssetFormat::CompressedPly)
            }
            "spz" | "gsz" => Some(AssetFormat::Spz),
            "splat" | "dot-splat" | "dot_splat" => Some(AssetFormat::DotSplat),
            "bin" | "f32" | "ink" | "raw" | "spxg" => Some(AssetFormat::InkRaw),
            "spxg2" | "spxg_v2" | "spxg-v2" => Some(AssetFormat::SpxgV2),
            "glb" => Some(AssetFormat::Glb),
            "gltf" => Some(AssetFormat::Gltf),
            "obj" => Some(AssetFormat::Obj),
            "stl" => Some(AssetFormat::Stl),
            "skp" => Some(AssetFormat::Skp),
            "vox" => Some(AssetFormat::Vox),
            _ => None,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            AssetFormat::Ply => "ply",
            AssetFormat::CompressedPly => "compressed.ply",
            AssetFormat::Spz => "spz",
            AssetFormat::DotSplat => "splat",
            AssetFormat::InkRaw => "bin",
            AssetFormat::SpxgV2 => "spxg2",
            AssetFormat::Glb => "glb",
            AssetFormat::Gltf => "gltf",
            AssetFormat::Obj => "obj",
            AssetFormat::Stl => "stl",
            AssetFormat::Skp => "skp",
            AssetFormat::Vox => "vox",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            AssetFormat::Ply => "3DGS / Mesh PLY",
            AssetFormat::CompressedPly => "PlayCanvas Compressed PLY",
            AssetFormat::Spz => "Niantic SPZ",
            AssetFormat::DotSplat => "Antimatter15 .splat",
            AssetFormat::InkRaw => "SplaX/Ink 64B Raw",
            AssetFormat::SpxgV2 => "SplaX SPXG v2 Streamable",
            AssetFormat::Glb => "glTF 2.0 Binary (.glb)",
            AssetFormat::Gltf => "glTF 2.0 (.gltf)",
            AssetFormat::Obj => "Wavefront OBJ",
            AssetFormat::Stl => "STL Triangle Mesh (.stl)",
            AssetFormat::Skp => "SketchUp Model (.skp)",
            AssetFormat::Vox => "MagicaVoxel VOX",
        }
    }
}

/// Pivot recentering policy applied after decoding an external 3D asset.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PivotMode {
    /// Keep the asset's authored local origin untouched.
    #[default]
    KeepOrigin,
    /// Shift the asset so its bounding box center sits at `(0, 0, 0)`.
    Center,
    /// Shift the asset so its horizontal center sits at `(0, _, 0)` and its bottom sits at `y = 0`.
    BottomCenter,
}

/// Source up-axis override for CAD / DCC exports (e.g. Blender/Z-up STL/OBJ/FBX).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UpAxis {
    /// Keep the codec's native convention (`Y-up` for glTF/OBJ/STL/VOX, `OpenCV` for 3DGS PLY/SPZ).
    #[default]
    Auto,
    /// Asset is already Y-up.
    YUp,
    /// Asset is Z-up (rotates `-90°` around X so `+Z` becomes `+Y`).
    ZUp,
}

/// Structured diagnostics produced when importing or previewing an external 3D asset.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ImportDiagnostics {
    pub splat_count: usize,
    pub material_count: usize,
    pub bone_count: usize,
    pub animation_count: usize,
    pub sh_degree: u8,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub warnings: Vec<String>,
}

impl ImportDiagnostics {
    pub fn from_world(wb: &WorldBuffer) -> Self {
        Self {
            splat_count: wb.splats.len(),
            material_count: wb.materials.len(),
            bone_count: wb.skeleton.as_ref().map(|s| s.bones.len()).unwrap_or(0),
            animation_count: wb.animations.len(),
            sh_degree: wb.sh.degree,
            bounds_min: wb.bounds_min.to_array(),
            bounds_max: wb.bounds_max.to_array(),
            warnings: wb.import_warnings.clone(),
        }
    }
}

/// Coordinate system convention for external 3D / 3DGS assets.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CoordSystem {
    /// Automatic per-format default: `OpenCvYDown` for PLY/.splat/SPZ, `SplaxYUp` for glTF/OBJ/STL/VOX.
    #[default]
    Auto,
    /// Right-handed Y-up, -Z forward (SplaX / glTF / OBJ / STL).
    SplaxYUp,
    /// Right-handed Y-down, +Z forward (COLMAP / 3DGS PLY / Scaniverse SPZ).
    OpenCvYDown,
}

impl CoordSystem {
    pub fn resolve_for(self, format: AssetFormat) -> Self {
        match self {
            CoordSystem::Auto => match format {
                AssetFormat::Ply | AssetFormat::CompressedPly | AssetFormat::Spz | AssetFormat::DotSplat => {
                    CoordSystem::OpenCvYDown
                }
                AssetFormat::Glb
                | AssetFormat::Gltf
                | AssetFormat::Obj
                | AssetFormat::Stl
                | AssetFormat::Skp
                | AssetFormat::Vox
                | AssetFormat::InkRaw
                | AssetFormat::SpxgV2 => CoordSystem::SplaxYUp,
            },
            other => other,
        }
    }
}

/// glTF 2.0 / GLB export representation mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GltfExportMode {
    /// Export each splat as a lightweight normal-aligned micro-mesh (8 triangles/splat) with
    /// vertex colors + PBR material so Blender / Unity / Godot / OS viewers render out-of-the-box.
    #[default]
    TriangleMesh,
    /// Reconstruct a watertight single-shell triangle mesh via Surface Nets (ideal for SDF/CSG/Voxel & DCC import!).
    SurfaceNetsMesh,
    /// Export ratified Khronos `KHR_gaussian_splatting` `POINTS` primitive with `COLOR_0` fallback.
    GaussianSplat,
    /// Export `KHR_gaussian_splatting` + `KHR_gaussian_splatting_compression_spz` (embedded SPZ v3 stream).
    GaussianSplatSpz,
}

/// Options controlling external 3D / 3DGS import & mesh-to-splat baking.
#[derive(Clone, Serialize, Deserialize, JsonSchema)]
pub struct AssetImportOptions {
    /// Optional target sampling spacing (in asset units) for triangle meshes & `.vox` voxels.
    #[serde(default)]
    pub res: Option<f32>,
    /// Upper cap on splats generated when sampling dense meshes (default 50,000).
    #[serde(default = "default_max_mesh_splats")]
    pub max_splats: u32,
    /// When true, applies SplaX/Ink stylized pixel-art disc footprint (`HardDisc`) on sampled meshes.
    #[serde(default = "default_true")]
    pub stylize_pixel: bool,
    /// Coordinate convention override (`Auto` picks the spec default for each format).
    #[serde(default)]
    pub coord_system: CoordSystem,
    /// Maximum texture dimension (width/height) before downscaling on import (default `1024`).
    #[serde(default = "default_max_texture_dim")]
    pub max_texture_dim: u32,
    /// Curvature-adaptive triangle sampling boost (`0.0` = pure area uniform, default `1.0`).
    #[serde(default = "default_adaptive_detail")]
    pub adaptive_detail: f32,
    /// Relative sample density per glTF material index, within the global budget.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub material_weights: std::collections::BTreeMap<usize, f32>,
    /// Minimum spacing fraction on undersampled triangles. Zero disables dilation.
    #[serde(default)]
    pub coverage_floor: f32,
    /// Treat glTF BLEND surfaces as alpha cutouts for opaque visibility buffers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend_cutoff: Option<f32>,
    /// Emit paired opposing-normal splats for `doubleSided` glTF materials (default `true`).
    #[serde(default = "default_true")]
    pub bake_double_sided: bool,
    /// Assign distinct `outline_group_id` per glTF material for sharper pixel outlines (default `true`).
    #[serde(default = "default_true")]
    pub material_outline_groups: bool,
    /// Uniform scale multiplier applied after import (e.g. `0.01` for cm-authored assets; default `1.0`).
    #[serde(default = "default_unit_scale")]
    pub unit_scale: f32,
    /// Optional target maximum AABB extent (e.g. `Some(2.0)` normalizes any asset to fit a 2m cube).
    #[serde(default)]
    pub normalize_extent: Option<f32>,
    /// Pivot recentering mode applied after decoding (`KeepOrigin`, `Center`, `BottomCenter`).
    #[serde(default)]
    pub pivot_mode: PivotMode,
    /// Source up-axis override (`Auto`, `YUp`, `ZUp` rotates `-90°` around X).
    #[serde(default)]
    pub up_axis: UpAxis,
    /// Fit anisotropic ellipse covariance aligned to triangle longest edges (default `true`).
    #[serde(default = "default_true")]
    pub anisotropic_fit: bool,
    /// Unify connected-component triangle winding and align outward orientation before mesh sampling (default `false`).
    #[serde(default)]
    pub fix_winding: bool,
    /// Recompute area- and angle-weighted vertex normals from triangle geometry before sampling (default `false`).
    #[serde(default)]
    pub recompute_normals: bool,
    /// Ignore material `normalTexture` perturbation during mesh sampling (default `false`).
    #[serde(default)]
    pub ignore_normal_map: bool,
    /// P0: Encode baked splat normals using 12+12-bit octahedral coordinates (~10x higher precision than snorm8x3).
    #[serde(default)]
    pub oct12_normals: bool,
    /// P1: Bake GStex per-splat local UV derivatives and PBR texture atlas layers (default `false`).
    #[serde(default)]
    pub bake_gstex: bool,
    /// P1: Uniform square resolution for GStex PBR texture array layers (default `512`, range `64..=1024`).
    #[serde(default = "default_gstex_atlas_dim")]
    pub gstex_atlas_dim: u32,
    /// For MagicaVoxel `.vox` destructible import: preserve original 255-color palette & MATL/SPXM (default `true`).
    #[serde(default = "default_true")]
    pub vox_preserve_palette: bool,
    /// For MagicaVoxel `.vox` destructible import: link external `.vox` URI (`VoxelRecipe::AssetRef`)
    /// instead of embedding compressed sparse bricks inline (default `false`).
    #[serde(default)]
    pub vox_link_asset: bool,
    /// Optional base directory for resolving sidecar files (`.mtl`, external `.bin`, PNG textures).
    #[serde(skip)]
    pub base_dir: Option<std::path::PathBuf>,
    /// Optional VFS-backed byte source for reading companion `.bin`/`.mtl`/texture URIs inside `.splaxpak`.
    #[serde(skip)]
    pub byte_source: Option<std::sync::Arc<dyn crate::asset_server::AssetByteSource>>,
    /// Optional base URI (e.g. `res://assets/props`) paired with `byte_source`.
    #[serde(skip)]
    pub base_uri: Option<String>,
}

impl std::fmt::Debug for AssetImportOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssetImportOptions")
            .field("res", &self.res)
            .field("max_splats", &self.max_splats)
            .field("stylize_pixel", &self.stylize_pixel)
            .field("coord_system", &self.coord_system)
            .field("max_texture_dim", &self.max_texture_dim)
            .field("adaptive_detail", &self.adaptive_detail)
            .field("coverage_floor", &self.coverage_floor)
            .field("blend_cutoff", &self.blend_cutoff)
            .field("material_weights", &self.material_weights)
            .field("bake_double_sided", &self.bake_double_sided)
            .field("material_outline_groups", &self.material_outline_groups)
            .field("unit_scale", &self.unit_scale)
            .field("normalize_extent", &self.normalize_extent)
            .field("pivot_mode", &self.pivot_mode)
            .field("up_axis", &self.up_axis)
            .field("anisotropic_fit", &self.anisotropic_fit)
            .field("fix_winding", &self.fix_winding)
            .field("recompute_normals", &self.recompute_normals)
            .field("ignore_normal_map", &self.ignore_normal_map)
            .field("oct12_normals", &self.oct12_normals)
            .field("bake_gstex", &self.bake_gstex)
            .field("gstex_atlas_dim", &self.gstex_atlas_dim)
            .field("vox_preserve_palette", &self.vox_preserve_palette)
            .field("vox_link_asset", &self.vox_link_asset)
            .field("base_dir", &self.base_dir)
            .field("has_byte_source", &self.byte_source.is_some())
            .field("base_uri", &self.base_uri)
            .finish()
    }
}

impl PartialEq for AssetImportOptions {
    fn eq(&self, other: &Self) -> bool {
        self.res == other.res
            && self.max_splats == other.max_splats
            && self.stylize_pixel == other.stylize_pixel
            && self.coord_system == other.coord_system
            && self.max_texture_dim == other.max_texture_dim
            && self.adaptive_detail == other.adaptive_detail
            && self.coverage_floor == other.coverage_floor
            && self.blend_cutoff == other.blend_cutoff
            && self.material_weights == other.material_weights
            && self.bake_double_sided == other.bake_double_sided
            && self.material_outline_groups == other.material_outline_groups
            && self.unit_scale == other.unit_scale
            && self.normalize_extent == other.normalize_extent
            && self.pivot_mode == other.pivot_mode
            && self.up_axis == other.up_axis
            && self.anisotropic_fit == other.anisotropic_fit
            && self.fix_winding == other.fix_winding
            && self.recompute_normals == other.recompute_normals
            && self.ignore_normal_map == other.ignore_normal_map
            && self.oct12_normals == other.oct12_normals
            && self.bake_gstex == other.bake_gstex
            && self.gstex_atlas_dim == other.gstex_atlas_dim
            && self.vox_preserve_palette == other.vox_preserve_palette
            && self.vox_link_asset == other.vox_link_asset
            && self.base_dir == other.base_dir
            && self.base_uri == other.base_uri
    }
}

fn default_max_mesh_splats() -> u32 {
    50_000
}
fn default_max_texture_dim() -> u32 {
    1024
}
fn default_adaptive_detail() -> f32 {
    1.0
}
fn default_unit_scale() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_gstex_atlas_dim() -> u32 {
    512
}

impl Default for AssetImportOptions {
    fn default() -> Self {
        Self {
            res: None,
            max_splats: default_max_mesh_splats(),
            stylize_pixel: true,
            coord_system: CoordSystem::Auto,
            max_texture_dim: default_max_texture_dim(),
            adaptive_detail: default_adaptive_detail(),
            material_weights: Default::default(),
            coverage_floor: 0.0,
            blend_cutoff: None,
            bake_double_sided: true,
            material_outline_groups: true,
            unit_scale: default_unit_scale(),
            normalize_extent: None,
            pivot_mode: PivotMode::KeepOrigin,
            up_axis: UpAxis::Auto,
            anisotropic_fit: true,
            fix_winding: false,
            recompute_normals: false,
            ignore_normal_map: false,
            oct12_normals: false,
            bake_gstex: false,
            gstex_atlas_dim: default_gstex_atlas_dim(),
            vox_preserve_palette: true,
            vox_link_asset: false,
            base_dir: None,
            byte_source: None,
            base_uri: None,
        }
    }
}

impl AssetImportOptions {
    pub fn sanitized(&self) -> Self {
        Self {
            res: self.res.and_then(|v| {
                if v.is_finite() && v > 0.0 {
                    Some(v.clamp(0.005, 4.0))
                } else {
                    None
                }
            }),
            max_splats: self.max_splats.clamp(64, MAX_IMPORT_SPLATS as u32),
            stylize_pixel: self.stylize_pixel,
            coord_system: self.coord_system,
            max_texture_dim: self.max_texture_dim.clamp(64, 4096),
            adaptive_detail: if self.adaptive_detail.is_finite() {
                self.adaptive_detail.clamp(0.0, 8.0)
            } else {
                1.0
            },
            material_weights: self
                .material_weights
                .iter()
                .filter(|(_, w)| w.is_finite() && **w > 0.0)
                .map(|(&idx, &w)| (idx, w.clamp(0.01, 256.0)))
                .collect(),
            coverage_floor: self.coverage_floor.max(0.0).min(1.0),
            blend_cutoff: self.blend_cutoff.filter(|v| (0.01..=0.99).contains(v)),
            bake_double_sided: self.bake_double_sided,
            material_outline_groups: self.material_outline_groups,
            unit_scale: if self.unit_scale.is_finite() && self.unit_scale > 0.0 {
                self.unit_scale.clamp(0.0001, 1000.0)
            } else {
                1.0
            },
            normalize_extent: self.normalize_extent.and_then(|v| {
                if v.is_finite() && v > 0.0 {
                    Some(v.clamp(0.05, 1000.0))
                } else {
                    None
                }
            }),
            pivot_mode: self.pivot_mode,
            up_axis: self.up_axis,
            anisotropic_fit: self.anisotropic_fit,
            fix_winding: self.fix_winding,
            recompute_normals: self.recompute_normals,
            ignore_normal_map: self.ignore_normal_map,
            oct12_normals: self.oct12_normals,
            bake_gstex: self.bake_gstex,
            gstex_atlas_dim: self.gstex_atlas_dim.clamp(64, 1024).next_power_of_two().min(1024),
            vox_preserve_palette: self.vox_preserve_palette,
            vox_link_asset: self.vox_link_asset,
            base_dir: self.base_dir.clone(),
            byte_source: self.byte_source.clone(),
            base_uri: self.base_uri.clone(),
        }
    }

    pub fn read_sidecar_bytes(&self, rel_uri: &str) -> Result<Vec<u8>, String> {
        let mut candidates = Vec::with_capacity(2);
        candidates.push(rel_uri.to_string());
        let decoded = percent_decode_uri(rel_uri);
        if decoded != rel_uri {
            candidates.push(decoded);
        }
        if let Some(ref src) = self.byte_source {
            for cand in &candidates {
                let norm = cand.replace('\\', "/");
                let stripped = norm.trim_start_matches("./");
                let joined = crate::asset_server::join_uri(self.base_uri.as_deref(), stripped);
                if src.exists(&joined) {
                    return src.read_bytes(&joined);
                }
                if src.exists(stripped) {
                    return src.read_bytes(stripped);
                }
            }
        }
        if let Some(ref dir) = self.base_dir {
            let mut last_err = None;
            for cand in &candidates {
                let p = dir.join(cand);
                match std::fs::read(&p) {
                    Ok(bytes) => return Ok(bytes),
                    Err(e) => last_err = Some(format!("Failed to read sidecar '{}': {e}", p.display())),
                }
            }
            if let Some(err) = last_err {
                return Err(err);
            }
        }
        Err(format!(
            "Cannot resolve companion URI '{rel_uri}' without byte_source or base_dir"
        ))
    }

    pub fn cache_hash(&self) -> u64 {
        let s = self.sanitized();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut h, s.res.map(|v| v.to_bits() as u64).unwrap_or(0));
        mix(&mut h, s.max_splats as u64);
        mix(&mut h, u64::from(s.stylize_pixel));
        mix(
            &mut h,
            match s.coord_system {
                CoordSystem::Auto => 0,
                CoordSystem::SplaxYUp => 1,
                CoordSystem::OpenCvYDown => 2,
            },
        );
        mix(&mut h, s.max_texture_dim as u64);
        mix(&mut h, s.adaptive_detail.to_bits() as u64);
        mix(&mut h, u64::from(s.bake_double_sided));
        mix(&mut h, u64::from(s.material_outline_groups));
        mix(&mut h, s.unit_scale.to_bits() as u64);
        mix(
            &mut h,
            s.normalize_extent.map(|v| v.to_bits() as u64).unwrap_or(0),
        );
        mix(
            &mut h,
            match s.pivot_mode {
                PivotMode::KeepOrigin => 0,
                PivotMode::Center => 1,
                PivotMode::BottomCenter => 2,
            },
        );
        mix(
            &mut h,
            match s.up_axis {
                UpAxis::Auto => 0,
                UpAxis::YUp => 1,
                UpAxis::ZUp => 2,
            },
        );
        mix(&mut h, u64::from(s.anisotropic_fit));
        mix(&mut h, u64::from(s.fix_winding));
        mix(&mut h, u64::from(s.recompute_normals));
        mix(&mut h, u64::from(s.ignore_normal_map));
        mix(&mut h, u64::from(s.oct12_normals));
        mix(&mut h, u64::from(s.bake_gstex));
        mix(&mut h, s.gstex_atlas_dim as u64);
        h
    }
}

/// Produce friendly, actionable warnings when exporting a rich mesh/PBR/skinned `WorldBuffer`
/// into a lossy 3DGS interchange format (such as `.spz`, `.ply`, `.compressed.ply`, or `.splat`).
pub fn export_lossiness_warnings(
    src_fmt: Option<AssetFormat>,
    world: &WorldBuffer,
    out_fmt: AssetFormat,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let is_mesh_src = matches!(
        src_fmt,
        Some(
            AssetFormat::Glb
                | AssetFormat::Gltf
                | AssetFormat::Obj
                | AssetFormat::Stl
                | AssetFormat::Skp
        )
    );
    let is_lossy_3dgs = matches!(
        out_fmt,
        AssetFormat::Spz | AssetFormat::Ply | AssetFormat::CompressedPly | AssetFormat::DotSplat
    );
    if !is_lossy_3dgs {
        return warnings;
    }

    let mut dropped: Vec<String> = Vec::new();
    if !world.materials.is_empty() {
        dropped.push(format!(
            "PBR material table ({} materials: metallic/roughness/emissive/shading model)",
            world.materials.len()
        ));
    }
    if world.skeleton.is_some() || !world.skin_weights.is_empty() {
        dropped.push("skeleton/skinning weights".to_string());
    }
    if is_mesh_src || !world.materials.is_empty() {
        if out_fmt == AssetFormat::Spz {
            dropped.push(
                "explicit signed normal channel (normals are reconstructed from canonicalized shortest Z axis on load)"
                    .to_string(),
            );
        } else if out_fmt != AssetFormat::Ply {
            dropped.push("explicit signed normal channel".to_string());
        }
    }

    if !dropped.is_empty() {
        warnings.push(format!(
            "Exporting to '{}' drops {}. For lossless explicit normals, PBR materials, and LOD streaming inside SplaX, prefer native '--format spxg2' (.spxg2) or '--format spxg' (.spxg/.bin).",
            out_fmt.label(),
            dropped.join(", ")
        ));
    }
    warnings
}

fn percent_decode_uri(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| input.to_string())
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Options controlling standard 3D / compressed 3DGS asset export.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssetExportOptions {
    pub format: AssetFormat,
    /// SPZ version (`2` = 3-byte rotation, `3` = 4-byte Smallest Three rotation; default `3`).
    #[serde(default = "default_spz_version")]
    pub spz_version: u32,
    /// SPZ fixed-point fractional bits (default `12`, ~0.24 mm precision).
    #[serde(default = "default_spz_frac_bits")]
    pub spz_fractional_bits: u8,
    /// glTF/GLB export mode (`TriangleMesh`, `GaussianSplat`, or `GaussianSplatSpz`).
    #[serde(default)]
    pub gltf_mode: GltfExportMode,
    /// Sort splats by 3D Morton Z-order before `.compressed.ply` / `.spz` encoding (default `true`).
    #[serde(default = "default_true")]
    pub morton_sort: bool,
    /// Coordinate convention override (`Auto` picks the spec default for each format).
    #[serde(default)]
    pub coord_system: CoordSystem,
    /// Optional voxel size for `.vox` splat voxelization (`None` = auto-fit to <= 126³).
    #[serde(default)]
    pub vox_voxel_size: Option<f32>,
}

fn default_spz_version() -> u32 {
    3
}
fn default_spz_frac_bits() -> u8 {
    12
}

impl Default for AssetExportOptions {
    fn default() -> Self {
        Self {
            format: AssetFormat::Glb,
            spz_version: default_spz_version(),
            spz_fractional_bits: default_spz_frac_bits(),
            gltf_mode: GltfExportMode::TriangleMesh,
            morton_sort: true,
            coord_system: CoordSystem::Auto,
            vox_voxel_size: None,
        }
    }
}

/// Structured inspection summary returned by `inspect_asset_file` & `splax asset stats`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AssetFileStats {
    pub path: String,
    pub format: AssetFormat,
    pub format_label: String,
    pub splat_count: usize,
    pub file_bytes: usize,
    pub raw_64b_bytes: usize,
    pub compression_ratio: f32,
    pub bytes_per_splat: f32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Exact coordinate involution between SplaX Y-up and OpenCV Y-down (+Z forward).
#[inline]
pub fn convert_pos(p: Vec3, coord: CoordSystem) -> Vec3 {
    match coord {
        CoordSystem::OpenCvYDown => Vec3::new(p.x, -p.y, -p.z),
        CoordSystem::SplaxYUp | CoordSystem::Auto => p,
    }
}

/// Safe quaternion normalization that never panics on zero or non-finite untrusted inputs.
#[inline]
pub fn safe_normalize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if q.is_finite() && len_sq.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

/// Exact quaternion conjugation for `C = diag(1, -1, -1)` (its own inverse!).
#[inline]
pub fn convert_quat(q: Quat, coord: CoordSystem) -> Quat {
    let qn = safe_normalize_quat(q);
    let out = match coord {
        CoordSystem::OpenCvYDown => safe_normalize_quat(Quat::from_xyzw(qn.x, -qn.y, -qn.z, qn.w)),
        CoordSystem::SplaxYUp | CoordSystem::Auto => qn,
    };
    if out.w < 0.0 { -out } else { out }
}

/// Compute surface-aligned normal from the shortest principal axis of `(quat, scale)`.
///
/// Tie-breaks local `+Z` first so canonicalized exports (`s_x >= s_y >= s_z`, `R * +Z == +n_out`)
/// recover the exact authored normal even when quantized log-scales round two axes to equal values.
#[inline]
pub fn shortest_axis_normal(quat: Quat, scale: Vec3) -> Vec3 {
    let m = Mat3::from_quat(quat);
    let n = if scale.z <= scale.x && scale.z <= scale.y {
        m.z_axis
    } else if scale.y <= scale.x {
        m.y_axis
    } else {
        m.x_axis
    };
    let n = n.normalize_or_zero();
    if n.length_squared() > 1e-4 { n } else { Vec3::Y }
}

/// Construct a sanitized `SplatGpu` from canonical 3DGS attributes in SplaX Y-up space.
#[inline]
pub fn splat_from_gaussian(
    pos: Vec3,
    scale: Vec3,
    quat: Quat,
    rgb: [u8; 3],
    opacity: f32,
    footprint: FootprintShape,
    seed: u8,
) -> SplatGpu {
    let p = Vec3::new(
        if pos.x.is_finite() { pos.x } else { 0.0 },
        if pos.y.is_finite() { pos.y } else { 0.0 },
        if pos.z.is_finite() { pos.z } else { 0.0 },
    );
    let s = Vec3::new(
        if scale.x.is_finite() { scale.x.abs() } else { 0.04 },
        if scale.y.is_finite() { scale.y.abs() } else { 0.04 },
        if scale.z.is_finite() { scale.z.abs() } else { 0.04 },
    )
    .clamp(Vec3::splat(1e-4), Vec3::splat(20.0));
    let q = if quat.is_finite() && quat.length_squared() > 1e-8 {
        quat.normalize()
    } else {
        Quat::IDENTITY
    };
    let op = if opacity.is_finite() {
        opacity.clamp(0.01, 1.0)
    } else {
        0.95
    };
    let cov = covariance_from_quat_scale(q, s);
    let normal = shortest_axis_normal(q, s);
    SplatGpu::new(
        p,
        op,
        cov,
        rgb,
        0,
        1,
        footprint,
        seed,
        normal,
        AnimMode::Static,
        0.0,
        0.0,
        0.0,
    )
}

/// Extract canonical 3DGS `(pos, scale, quat, rgb, opacity)` from a `SplatGpu` in target coordinate space.
///
/// Guarantees `scale.x >= scale.y >= scale.z` (local `+Z` is shortest axis) and aligns `R * +Z`
/// with the splat's authored outward normal in `anim_extra[3]` so round-tripping through SPZ/PLY/SPLAT
/// preserves signed normal orientation with 0% flips.
#[inline]
pub fn splat_to_gaussian(s: &SplatGpu, coord: CoordSystem) -> (Vec3, Vec3, Quat, [u8; 3], f32) {
    let (ref_n, _) = unpack_normal_anim(s.anim_extra[3]);
    let ref_opt = (ref_n.is_finite() && ref_n.length_squared() > 1e-4).then_some(ref_n);
    let (q_local, scale) = decompose_covariance_jacobi_oriented(s.cov3d(), ref_opt);
    let pos = convert_pos(s.position(), coord);
    let quat = convert_quat(q_local, coord);
    let (rgb, _) = engine_splat::types::unpack_rgb_ramp(s.cov0_color[3]);
    let op = if s.pos_density[3].is_finite() {
        s.pos_density[3].clamp(0.005, 0.9999)
    } else {
        0.95
    };
    (pos, scale, quat, rgb, op)
}

/// Apply post-decode up-axis rotation, uniform scale / target extent normalization, and pivot recentering
/// cleanly to splats, bounds, and any attached skeleton.
pub fn apply_import_normalization(wb: &mut WorldBuffer, opts: &AssetImportOptions) {
    let s = opts.sanitized();
    let do_z_up = s.up_axis == UpAxis::ZUp;
    let has_scale = (s.unit_scale - 1.0).abs() > 1e-5;
    let has_norm = s.normalize_extent.is_some();
    let has_pivot = s.pivot_mode != PivotMode::KeepOrigin;
    if !do_z_up && !has_scale && !has_norm && !has_pivot {
        return;
    }

    let rot = if do_z_up {
        Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2)
    } else {
        Mat4::IDENTITY
    };
    let mut pre_xf = Mat4::from_scale(Vec3::splat(s.unit_scale)) * rot;

    if let Some(target_ext) = s.normalize_extent {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for sp in &wb.splats {
            let p = pre_xf.transform_point3(sp.position());
            if p.is_finite() {
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
        }
        let max_ext = (bmax - bmin).max_element();
        if max_ext.is_finite() && max_ext > 1e-5 {
            pre_xf = Mat4::from_scale(Vec3::splat(target_ext / max_ext)) * pre_xf;
        }
    }

    let mut shift = Vec3::ZERO;
    if has_pivot {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for sp in &wb.splats {
            let p = pre_xf.transform_point3(sp.position());
            if p.is_finite() {
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
        }
        if bmin.is_finite() && bmax.is_finite() {
            let center = (bmin + bmax) * 0.5;
            shift = match s.pivot_mode {
                PivotMode::KeepOrigin => Vec3::ZERO,
                PivotMode::Center => -center,
                PivotMode::BottomCenter => Vec3::new(-center.x, -bmin.y, -center.z),
            };
        }
    }

    let total_xf = Mat4::from_translation(shift) * pre_xf;
    let lin3 = glam::Mat3::from_mat4(total_xf);
    let inv_t_lin3 = lin3.inverse().transpose();
    let has_gstex = wb.gstex.uvs.len() == wb.splats.len() && !wb.gstex.is_empty();
    for (i, sp) in wb.splats.iter_mut().enumerate() {
        let old_n = if wb.oct12_normals {
            engine_splat::types::unpack_normal_oct12_anim(sp.anim_extra[3]).0
        } else {
            engine_splat::types::unpack_normal_anim(sp.anim_extra[3]).0
        };
        *sp = sp.transformed_ex(total_xf, wb.oct12_normals);
        if has_gstex {
            let new_n = if wb.oct12_normals {
                engine_splat::types::unpack_normal_oct12_anim(sp.anim_extra[3]).0
            } else {
                engine_splat::types::unpack_normal_anim(sp.anim_extra[3]).0
            };
            let uv = &mut wb.gstex.uvs[i];
            if uv.flags() != 0 {
                let (ob1, ob2) = engine_splat::types::canonical_splat_onb(old_n);
                let (nb1, nb2) = engine_splat::types::canonical_splat_onb(new_n);
                let grad_u_old = ob1 * uv.uv_du[2] + ob2 * uv.dv_meta[0];
                let grad_v_old = ob1 * uv.uv_du[3] + ob2 * uv.dv_meta[1];
                let grad_u_new = inv_t_lin3 * grad_u_old;
                let grad_v_new = inv_t_lin3 * grad_v_old;
                uv.uv_du[2] = grad_u_new.dot(nb1);
                uv.uv_du[3] = grad_v_new.dot(nb1);
                uv.dv_meta[0] = grad_u_new.dot(nb2);
                uv.dv_meta[1] = grad_v_new.dot(nb2);
            }
        }
    }
    if let Some(ref mut skel) = wb.skeleton {
        let inv_xf = total_xf.inverse();
        let (ts, tr, tt) = total_xf.to_scale_rotation_translation();
        for bone in &mut skel.bones {
            bone.inverse_bind_matrix = bone.inverse_bind_matrix * inv_xf;
            if bone.parent.is_none() {
                bone.rest_translation = total_xf.transform_point3(bone.rest_translation);
                bone.rest_rotation = (tr * bone.rest_rotation).normalize();
                bone.rest_scale *= ts;
            }
        }
        let _ = tt;
    }
    let (bmin, bmax) = compute_bounds(&wb.splats);
    wb.bounds_min = bmin;
    wb.bounds_max = bmax;
}

/// Import any supported external 3D or 3DGS file from disk into a `WorldBuffer`.
pub fn import_splats_from_path(
    path: &Path,
    opts: &AssetImportOptions,
) -> Result<(WorldBuffer, AssetFormat), String> {
    let ext_lower = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext_lower == "fbx" {
        let mut resolved_opts = opts.sanitized();
        if resolved_opts.base_dir.is_none() {
            resolved_opts.base_dir = path.parent().map(|p| p.to_path_buf());
        }
        let mut wb = fbx_bridge::import_fbx_via_bridge(path, &resolved_opts)?;
        apply_import_normalization(&mut wb, &resolved_opts);
        wb.source_path = Some(path.to_path_buf());
        return Ok((wb, AssetFormat::Glb));
    }

    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read asset '{}': {e}", path.display()))?;
    let mut format = AssetFormat::from_path(path).ok_or_else(|| {
        format!(
            "Unsupported 3D asset extension on '{}'. Supported: .ply, .compressed.ply, .spz, .splat, .bin, .spxg2, .glb, .gltf, .obj, .stl, .skp, .vox, .fbx",
            path.display()
        )
    })?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported Asset");
    let mut resolved_opts = opts.sanitized();
    if resolved_opts.base_dir.is_none() {
        resolved_opts.base_dir = path.parent().map(|p| p.to_path_buf());
    }
    let (mut wb, actual_fmt) = import_splats_from_bytes(name, &bytes, format, &resolved_opts)?;
    format = actual_fmt;
    wb.source_path = Some(path.to_path_buf());
    Ok((wb, format))
}

/// Import any supported external 3D or 3DGS byte slice into a `WorldBuffer`.
pub fn import_splats_from_bytes(
    name: &str,
    bytes: &[u8],
    format: AssetFormat,
    opts: &AssetImportOptions,
) -> Result<(WorldBuffer, AssetFormat), String> {
    let s_opts = opts.sanitized();
    let (mut wb, actual_fmt) = match format {
        AssetFormat::Ply | AssetFormat::CompressedPly => {
            if compressed_ply::is_compressed_ply(bytes) {
                let wb = compressed_ply::decode_compressed_ply(
                    name,
                    bytes,
                    s_opts.coord_system.resolve_for(AssetFormat::CompressedPly),
                )?;
                (wb, AssetFormat::CompressedPly)
            } else if ply_codec::is_mesh_ply(bytes) {
                let wb = ply_codec::decode_mesh_ply(name, bytes, &s_opts)?;
                (wb, AssetFormat::Ply)
            } else {
                let wb = ply_codec::decode_3dgs_ply(
                    name,
                    bytes,
                    s_opts.coord_system.resolve_for(AssetFormat::Ply),
                )?;
                (wb, AssetFormat::Ply)
            }
        }
        AssetFormat::Spz => {
            let wb = spz_codec::decode_spz(
                name,
                bytes,
                s_opts.coord_system.resolve_for(AssetFormat::Spz),
            )?;
            (wb, AssetFormat::Spz)
        }
        AssetFormat::DotSplat => {
            let wb = ply_codec::decode_dot_splat(
                name,
                bytes,
                s_opts.coord_system.resolve_for(AssetFormat::DotSplat),
            )?;
            (wb, AssetFormat::DotSplat)
        }
        AssetFormat::InkRaw => {
            if crate::spxg_v2::is_spxg_v2_bytes(bytes) {
                let wb = crate::spxg_v2::decode_spxg_v2_full_leaf_world(name, bytes)?;
                (wb, AssetFormat::SpxgV2)
            } else {
                let wb = crate::loader::parse_ink_raw_bytes(name, bytes)?;
                (wb, AssetFormat::InkRaw)
            }
        }
        AssetFormat::SpxgV2 => {
            let wb = crate::spxg_v2::decode_spxg_v2_full_leaf_world(name, bytes)?;
            (wb, AssetFormat::SpxgV2)
        }
        AssetFormat::Glb => {
            let wb = gltf_codec::decode_glb(name, bytes, &s_opts)?;
            (wb, AssetFormat::Glb)
        }
        AssetFormat::Gltf => {
            let wb = gltf_codec::decode_gltf(name, bytes, &s_opts)?;
            (wb, AssetFormat::Gltf)
        }
        AssetFormat::Obj => {
            let wb = obj_codec::decode_obj(name, bytes, &s_opts)?;
            (wb, AssetFormat::Obj)
        }
        AssetFormat::Stl => {
            let wb = stl_codec::decode_stl(name, bytes, &s_opts)?;
            (wb, AssetFormat::Stl)
        }
        AssetFormat::Skp => {
            let wb = skp_codec::decode_skp(name, bytes, &s_opts)?;
            (wb, AssetFormat::Skp)
        }
        AssetFormat::Vox => {
            let wb = vox_codec::decode_vox_to_splats(name, bytes, &s_opts)?;
            (wb, AssetFormat::Vox)
        }
    };
    let mut norm_opts = s_opts;
    if actual_fmt == AssetFormat::Skp {
        // `skp_codec::decode_skp` natively applies SketchUp Z-Up -> Y-Up conversion unless
        // `UpAxis::YUp` was requested; prevent double-rotating when `UpAxis::ZUp` is set.
        norm_opts.up_axis = UpAxis::Auto;
    }
    apply_import_normalization(&mut wb, &norm_opts);
    Ok((wb, actual_fmt))
}

/// Export a slice of `SplatGpu` into bytes in the requested standard 3D or compressed 3DGS format.
pub fn export_splats_to_bytes(
    splats: &[SplatGpu],
    opts: &AssetExportOptions,
) -> Result<Vec<u8>, String> {
    if splats.is_empty() {
        return Err("Cannot export 0 splats".to_string());
    }
    let coord = opts.coord_system.resolve_for(opts.format);
    match opts.format {
        AssetFormat::Ply => Ok(ply_codec::encode_3dgs_ply(splats, coord)),
        AssetFormat::CompressedPly => {
            compressed_ply::encode_compressed_ply(splats, coord, opts.morton_sort)
        }
        AssetFormat::Spz => spz_codec::encode_spz(
            splats,
            opts.spz_version,
            opts.spz_fractional_bits,
            coord,
            opts.morton_sort,
        ),
        AssetFormat::DotSplat => Ok(ply_codec::encode_dot_splat(splats, coord)),
        AssetFormat::InkRaw => Ok(bytemuck::cast_slice(splats).to_vec()),
        AssetFormat::SpxgV2 => {
            let wb = WorldBuffer::from_splats("SpxgV2Export", splats.to_vec());
            let (bytes, _) = crate::spxg_v2::encode_spxg_v2_from_world(
                &wb,
                engine_splat::chunk_lod::ChunkLodConfig::default(),
            )?;
            Ok(bytes)
        }
        AssetFormat::Glb => gltf_codec::encode_glb(splats, opts),
        AssetFormat::Gltf => gltf_codec::encode_gltf_embedded(splats, opts),
        AssetFormat::Obj => Ok(obj_codec::encode_obj(splats, coord)),
        AssetFormat::Stl => Ok(stl_codec::encode_stl(splats, coord)),
        AssetFormat::Skp => Err(
            "SketchUp (.skp) export is not supported; export as .glb, .obj, .stl, or .spxg2 instead"
                .to_string(),
        ),
        AssetFormat::Vox => vox_codec::encode_splats_to_vox(splats, opts.vox_voxel_size),
    }
}

/// Export a full `WorldBuffer` (preserving embedded `materials`, SH1-3 & skinning sidebands when supported).
pub fn export_world_buffer_to_bytes(
    world: &WorldBuffer,
    opts: &AssetExportOptions,
) -> Result<Vec<u8>, String> {
    if world.splats.is_empty() {
        return Err("Cannot export 0 splats".to_string());
    }
    let coord = opts.coord_system.resolve_for(opts.format);
    let sh_opt = (world.sh.degree > 0 && world.sh.splat_count() == world.splats.len())
        .then_some(&world.sh);
    match opts.format {
        AssetFormat::InkRaw => crate::loader::encode_spxg_bundle(world, opts.morton_sort),
        AssetFormat::SpxgV2 => {
            let (bytes, _) = crate::spxg_v2::encode_spxg_v2_from_world(
                world,
                engine_splat::chunk_lod::ChunkLodConfig::default(),
            )?;
            Ok(bytes)
        }
        AssetFormat::Spz => spz_codec::encode_spz_with_sh(
            &world.splats,
            sh_opt,
            opts.spz_version,
            opts.spz_fractional_bits,
            coord,
            opts.morton_sort,
        ),
        AssetFormat::Ply => Ok(ply_codec::encode_3dgs_ply_with_sh(&world.splats, sh_opt, coord)),
        _ => export_splats_to_bytes(&world.splats, opts),
    }
}

/// Export a full `WorldBuffer` directly to disk (preserving `materials` & SH1-3 when supported).
pub fn export_world_buffer_to_path(
    path: &Path,
    world: &WorldBuffer,
    opts: &AssetExportOptions,
) -> Result<AssetFileStats, String> {
    let bytes = export_world_buffer_to_bytes(world, opts)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create export directory '{}': {e}", parent.display()))?;
        }
    }
    std::fs::write(path, &bytes)
        .map_err(|e| format!("Failed to write exported asset '{}': {e}", path.display()))?;
    let (bmin, bmax) = compute_bounds(&world.splats);
    let raw_64b = world.splats.len().saturating_mul(64);
    let file_bytes = bytes.len();
    let ratio = if file_bytes > 0 {
        raw_64b as f32 / file_bytes as f32
    } else {
        0.0
    };
    Ok(AssetFileStats {
        path: path.display().to_string(),
        format: opts.format,
        format_label: opts.format.label().to_string(),
        splat_count: world.splats.len(),
        file_bytes,
        raw_64b_bytes: raw_64b,
        compression_ratio: ratio,
        bytes_per_splat: file_bytes as f32 / (world.splats.len().max(1) as f32),
        bounds_min: bmin.to_array(),
        bounds_max: bmax.to_array(),
    })
}

/// Export `splats` directly to disk (creating parent directories automatically).
pub fn export_splats_to_path(
    path: &Path,
    splats: &[SplatGpu],
    opts: &AssetExportOptions,
) -> Result<AssetFileStats, String> {
    let bytes = export_splats_to_bytes(splats, opts)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create export directory '{}': {e}", parent.display()))?;
        }
    }
    std::fs::write(path, &bytes)
        .map_err(|e| format!("Failed to write exported asset '{}': {e}", path.display()))?;
    let (bmin, bmax) = compute_bounds(splats);
    let raw_64b = splats.len().saturating_mul(64);
    let file_bytes = bytes.len();
    let ratio = if file_bytes > 0 {
        raw_64b as f32 / file_bytes as f32
    } else {
        0.0
    };
    Ok(AssetFileStats {
        path: path.display().to_string(),
        format: opts.format,
        format_label: opts.format.label().to_string(),
        splat_count: splats.len(),
        file_bytes,
        raw_64b_bytes: raw_64b,
        compression_ratio: ratio,
        bytes_per_splat: file_bytes as f32 / (splats.len().max(1) as f32),
        bounds_min: bmin.to_array(),
        bounds_max: bmax.to_array(),
    })
}

/// Inspect any supported external 3D or 3DGS asset file on disk.
pub fn inspect_asset_file(path: &Path, opts: &AssetImportOptions) -> Result<AssetFileStats, String> {
    let file_bytes = std::fs::metadata(path)
        .map_err(|e| format!("Failed to stat '{}': {e}", path.display()))?
        .len() as usize;
    let (wb, fmt) = import_splats_from_path(path, opts)?;
    let raw_64b = wb.splats.len().saturating_mul(64);
    let ratio = if file_bytes > 0 {
        raw_64b as f32 / file_bytes as f32
    } else {
        0.0
    };
    Ok(AssetFileStats {
        path: path.display().to_string(),
        format: fmt,
        format_label: fmt.label().to_string(),
        splat_count: wb.splats.len(),
        file_bytes,
        raw_64b_bytes: raw_64b,
        compression_ratio: ratio,
        bytes_per_splat: file_bytes as f32 / (wb.splats.len().max(1) as f32),
        bounds_min: wb.bounds_min.to_array(),
        bounds_max: wb.bounds_max.to_array(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset_server::AssetServer;
    use engine_destruct::{VoxelMaterialKind, VoxelVolume};
    use engine_splat::types::unpack_rgb_ramp;

    fn sample_cloud(n: usize) -> Vec<SplatGpu> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / (n.max(1) as f32);
            let angle = t * std::f32::consts::TAU * 6.0;
            let pos = Vec3::new(angle.cos() * (0.4 + t * 1.2), t * 2.0 - 1.0, angle.sin() * (0.4 + t * 1.2));
            let scale = Vec3::new(0.03 + (i % 5) as f32 * 0.008, 0.05, 0.015);
            let quat = Quat::from_euler(glam::EulerRot::YXZ, angle * 0.5, 0.35, -0.2).normalize();
            let rgb = [
                ((t * 200.0) as u8).saturating_add(40),
                (((1.0 - t) * 180.0) as u8).saturating_add(50),
                (((i * 37) % 200) as u8).saturating_add(30),
            ];
            let alpha = 0.65 + (i % 7) as f32 * 0.05;
            out.push(splat_from_gaussian(
                pos,
                scale,
                quat,
                rgb,
                alpha,
                FootprintShape::SoftGaussian,
                (i & 0xFF) as u8,
            ));
        }
        out
    }

    fn splat_pos(s: &SplatGpu) -> Vec3 {
        Vec3::new(s.pos_density[0], s.pos_density[1], s.pos_density[2])
    }

    #[test]
    fn spz_v2_and_v3_roundtrip_and_compression_ratio() {
        let src = sample_cloud(1024);
        for ver in [2u32, 3u32] {
            let opts = AssetExportOptions {
                format: AssetFormat::Spz,
                spz_version: ver,
                spz_fractional_bits: 12,
                morton_sort: true,
                ..AssetExportOptions::default()
            };
            let bytes = export_splats_to_bytes(&src, &opts).unwrap();
            let raw_64b = src.len() * 64;
            let ratio = raw_64b as f32 / bytes.len() as f32;
            assert!(
                ratio >= 4.0,
                "SPZ v{ver} high-entropy compression ratio {ratio:.2}x expected >= 4.0x ({} vs {} bytes)",
                bytes.len(),
                raw_64b
            );
            let (decoded, fmt) = import_splats_from_bytes(
                "test.spz",
                &bytes,
                AssetFormat::Spz,
                &AssetImportOptions::default(),
            )
            .unwrap();
            assert_eq!(fmt, AssetFormat::Spz);
            assert_eq!(decoded.splats.len(), src.len());
            // Bounds must match closely after Morton sort + 24-bit fixed point quantization
            assert!((decoded.bounds_min - compute_bounds(&src).0).length() < 0.01);
            assert!((decoded.bounds_max - compute_bounds(&src).1).length() < 0.01);
            // Verify finite covariance & non-trivial alpha
            for s in &decoded.splats {
                assert!(s.pos_density[0].is_finite() && s.pos_density[3] > 0.1);
                assert!(s.cov0_color[0].is_finite() && s.cov0_color[0] > 0.0);
            }
        }
        // Coherent grid (like a baked Pixel-GS surface) should compress >= 6.0x vs 64B raw!
        let mut grid = Vec::with_capacity(2048);
        for ix in 0..32 {
            for iz in 0..64 {
                grid.push(splat_from_gaussian(
                    Vec3::new(ix as f32 * 0.08, 0.0, iz as f32 * 0.08),
                    Vec3::new(0.04, 0.01, 0.04),
                    Quat::IDENTITY,
                    [110, 175, 95],
                    0.95,
                    FootprintShape::HardDisc,
                    0,
                ));
            }
        }
        let grid_spz = export_splats_to_bytes(
            &grid,
            &AssetExportOptions {
                format: AssetFormat::Spz,
                spz_version: 3,
                ..AssetExportOptions::default()
            },
        )
        .unwrap();
        let grid_ratio = (grid.len() * 64) as f32 / grid_spz.len() as f32;
        assert!(
            grid_ratio >= 6.0,
            "SPZ v3 coherent surface compression ratio {grid_ratio:.2}x expected >= 6.0x"
        );
    }

    #[test]
    fn compressed_ply_multichunk_roundtrip_and_autodetect() {
        // 600 splats spans 3 PlayCanvas 256-splat chunks (256 + 256 + 88)
        let src = sample_cloud(600);
        let opts = AssetExportOptions {
            format: AssetFormat::CompressedPly,
            morton_sort: true,
            ..AssetExportOptions::default()
        };
        let bytes = export_splats_to_bytes(&src, &opts).unwrap();
        assert!(compressed_ply::is_compressed_ply(&bytes));
        // Auto-detect even when extension is plain `.ply`!
        let (decoded, detected_fmt) = import_splats_from_bytes(
            "mystery.ply",
            &bytes,
            AssetFormat::Ply,
            &AssetImportOptions::default(),
        )
        .unwrap();
        assert_eq!(detected_fmt, AssetFormat::CompressedPly);
        assert_eq!(decoded.splats.len(), src.len());
        let (smin, smax) = compute_bounds(&src);
        assert!((decoded.bounds_min - smin).length() < 0.03);
        assert!((decoded.bounds_max - smax).length() < 0.03);
        // Size must be much smaller than 64B raw
        assert!(bytes.len() * 3 < src.len() * 64);
    }

    #[test]
    fn standard_ply_binary_ascii_and_dot_splat_roundtrip() {
        let src = sample_cloud(64);
        // Binary PLY roundtrip
        let ply_bytes = export_splats_to_bytes(
            &src,
            &AssetExportOptions {
                format: AssetFormat::Ply,
                ..AssetExportOptions::default()
            },
        )
        .unwrap();
        let (wb_ply, fmt) = import_splats_from_bytes(
            "cloud.ply",
            &ply_bytes,
            AssetFormat::Ply,
            &AssetImportOptions::default(),
        )
        .unwrap();
        assert_eq!(fmt, AssetFormat::Ply);
        assert_eq!(wb_ply.splats.len(), 64);
        assert!((splat_pos(&wb_ply.splats[10]) - splat_pos(&src[10])).length() < 1e-4);

        // ASCII PLY read test
        let ascii_ply = "ply\nformat ascii 1.0\nelement vertex 2\n\
property float x\nproperty float y\nproperty float z\n\
property uchar red\nproperty uchar green\nproperty uchar blue\n\
end_header\n\
1.0 -2.0 -3.0 250 100 50\n\
-0.5 0.25 1.5 20 200 240\n";
        let (wb_ascii, _) = import_splats_from_bytes(
            "ascii.ply",
            ascii_ply.as_bytes(),
            AssetFormat::Ply,
            &AssetImportOptions::default(),
        )
        .unwrap();
        assert_eq!(wb_ascii.splats.len(), 2);
        assert!((splat_pos(&wb_ascii.splats[0]) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
        assert_eq!(unpack_rgb_ramp(wb_ascii.splats[0].cov0_color[3]).0, [250, 100, 50]);

        // .splat roundtrip
        let splat_bytes = export_splats_to_bytes(
            &src,
            &AssetExportOptions {
                format: AssetFormat::DotSplat,
                ..AssetExportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(splat_bytes.len(), 64 * 32);
        let (wb_sp, _) = import_splats_from_bytes(
            "cloud.splat",
            &splat_bytes,
            AssetFormat::DotSplat,
            &AssetImportOptions::default(),
        )
        .unwrap();
        assert_eq!(wb_sp.splats.len(), 64);
        assert!((splat_pos(&wb_sp.splats[5]) - splat_pos(&src[5])).length() < 1e-4);
    }

    #[test]
    fn glb_and_gltf_all_three_modes_roundtrip() {
        let src = sample_cloud(48);
        for mode in [
            GltfExportMode::TriangleMesh,
            GltfExportMode::GaussianSplat,
            GltfExportMode::GaussianSplatSpz,
        ] {
            let opts = AssetExportOptions {
                format: AssetFormat::Glb,
                gltf_mode: mode,
                ..AssetExportOptions::default()
            };
            let glb_bytes = export_splats_to_bytes(&src, &opts).unwrap();
            assert_eq!(&glb_bytes[0..4], b"glTF");
            let (wb, fmt) = import_splats_from_bytes(
                "scene.glb",
                &glb_bytes,
                AssetFormat::Glb,
                &AssetImportOptions::default(),
            )
            .unwrap();
            assert_eq!(fmt, AssetFormat::Glb);
            assert!(!wb.splats.is_empty());
            if mode != GltfExportMode::TriangleMesh {
                assert_eq!(wb.splats.len(), src.len());
            }

            // Embedded .gltf JSON mode
            let gltf_opts = AssetExportOptions {
                format: AssetFormat::Gltf,
                gltf_mode: mode,
                ..AssetExportOptions::default()
            };
            let gltf_bytes = export_splats_to_bytes(&src, &gltf_opts).unwrap();
            let (wb_j, fmt_j) = import_splats_from_bytes(
                "scene.gltf",
                &gltf_bytes,
                AssetFormat::Gltf,
                &AssetImportOptions::default(),
            )
            .unwrap();
            assert_eq!(fmt_j, AssetFormat::Gltf);
            assert!(!wb_j.splats.is_empty());
        }
    }

    #[test]
    fn glb_textured_triangle_mesh_samples_png_texture() {
        // Create a 2x2 solid green PNG texture in memory
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([30, 220, 60, 255]));
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, image::ImageFormat::Png).unwrap();
        }
        // Build a minimal embedded .gltf with a 1x1 quad + textures[0].source = 0 -> images[0]
        use base64::Engine as _;
        let positions: [[f32; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let mut bin = Vec::new();
        let pos_off = bin.len();
        bin.extend_from_slice(bytemuck::cast_slice(&positions));
        let uv_off = bin.len();
        bin.extend_from_slice(bytemuck::cast_slice(&uvs));
        let idx_off = bin.len();
        bin.extend_from_slice(bytemuck::cast_slice(&indices));
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let img_off = bin.len();
        bin.extend_from_slice(&png_bytes);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
        let doc = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{b64}") }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": 48 },
                { "buffer": 0, "byteOffset": uv_off, "byteLength": 32 },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": 12 },
                { "buffer": 0, "byteOffset": img_off, "byteLength": png_bytes.len() }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2" },
                { "bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR" }
            ],
            "images": [{ "bufferView": 3, "mimeType": "image/png" }],
            "textures": [{ "source": 0 }],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": { "index": 0 }
                }
            }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                    "indices": 2,
                    "material": 0
                }]
            }],
            "nodes": [{ "mesh": 0, "translation": [2.0, 0.0, 0.0] }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });
        let gltf_bytes = serde_json::to_vec(&doc).unwrap();
        let (wb, _) = import_splats_from_bytes(
            "quad.gltf",
            &gltf_bytes,
            AssetFormat::Gltf,
            &AssetImportOptions {
                res: Some(0.1),
                ..AssetImportOptions::default()
            },
        )
        .unwrap();
        assert!(wb.splats.len() >= 10);
        // Node translation +2 on X must be applied
        assert!(wb.bounds_min.x >= 1.99);
        // Sampled PNG green color [30, 220, 60]
        let (rgb, _) = unpack_rgb_ramp(wb.splats[0].cov0_color[3]);
        assert!(rgb[1] > 200 && rgb[0] < 60 && rgb[2] < 90, "expected green texture, got {rgb:?}");
    }

    #[test]
    fn obj_mtl_png_texture_and_export_roundtrip() {
        let dir = std::env::temp_dir().join("splax_obj_mtl_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Write a solid blue PNG texture
        let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([40, 80, 240, 255]));
        img.save(dir.join("albedo.png")).unwrap();
        std::fs::write(
            dir.join("mat.mtl"),
            "newmtl blue_mat\nKd 1.0 1.0 1.0\nmap_Kd albedo.png\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("quad.obj"),
            "mtllib mat.mtl\nusemtl blue_mat\n\
v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n\
vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n\
f 1/1 2/2 3/3 4/4\n",
        )
        .unwrap();

        let (wb, fmt) = import_splats_from_path(
            &dir.join("quad.obj"),
            &AssetImportOptions {
                res: Some(0.1),
                ..AssetImportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(fmt, AssetFormat::Obj);
        assert!(wb.splats.len() >= 10);
        let (rgb, _) = unpack_rgb_ramp(wb.splats[0].cov0_color[3]);
        assert!(rgb[2] > 210 && rgb[0] < 70, "expected blue map_Kd, got {rgb:?}");

        // Export splats back to OBJ and verify re-import
        let obj_bytes = export_splats_to_bytes(
            &wb.splats[..12],
            &AssetExportOptions {
                format: AssetFormat::Obj,
                ..AssetExportOptions::default()
            },
        )
        .unwrap();
        let (wb2, _) = import_splats_from_bytes(
            "exported.obj",
            &obj_bytes,
            AssetFormat::Obj,
            &AssetImportOptions::default(),
        )
        .unwrap();
        assert!(!wb2.splats.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vox_bidirectional_splats_and_destructible_bridge() {
        use engine_destruct::AnchorPolicy;
        // Build a 6x8x6 stone+wood voxel pillar
        let mut vol = VoxelVolume::new_empty([6, 8, 6], 0.25, AnchorPolicy::BottomLayer);
        for x in 0..6 {
            for z in 0..6 {
                for y in 0..8 {
                    let mat = if y < 4 {
                        VoxelMaterialKind::Stone
                    } else {
                        VoxelMaterialKind::Wood
                    };
                    vol.set(x, y, z, mat);
                }
            }
        }
        let vox_bytes = vox_codec::encode_voxel_volume_to_vox(&vol).unwrap();
        assert_eq!(&vox_bytes[0..4], b"VOX ");

        // Decode directly to DestructibleVoxelComp bridge
        let mut restored = vox_codec::decode_vox_to_destructible(&vox_bytes, 0.25).unwrap();
        let rvol = restored.ensure_volume();
        assert_eq!(rvol.dims, [6, 8, 6]);
        assert_eq!(rvol.solid_count(), vol.solid_count());
        assert_eq!(rvol.get(2, 1, 2), VoxelMaterialKind::Stone);
        assert_eq!(rvol.get(2, 6, 2), VoxelMaterialKind::Wood);

        // Decode to lightweight surface-culled SplatGpu buffer
        let (wb, fmt) = import_splats_from_bytes(
            "pillar.vox",
            &vox_bytes,
            AssetFormat::Vox,
            &AssetImportOptions {
                res: Some(0.25),
                ..AssetImportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(fmt, AssetFormat::Vox);
        // 6*8*6 = 288 total voxels, interior 4*6*4 = 96 culled -> 192 surface splats!
        assert_eq!(wb.splats.len(), 192);

        // Export arbitrary splats to .vox and re-import
        let splat_vox = export_splats_to_bytes(
            &wb.splats,
            &AssetExportOptions {
                format: AssetFormat::Vox,
                ..AssetExportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(&splat_vox[0..4], b"VOX ");
        let (wb_rt, _) = import_splats_from_bytes(
            "rt.vox",
            &splat_vox,
            AssetFormat::Vox,
            &AssetImportOptions::default(),
        )
        .unwrap();
        assert!(!wb_rt.splats.is_empty());
    }

    #[test]
    fn malformed_and_oom_inputs_fail_safely_without_panic() {
        // Truncated/corrupted SPZ
        assert!(spz_codec::decode_spz("bad.spz", b"not-gzip-data", CoordSystem::OpenCvYDown).is_err());
        // SPZ with huge num_points claiming 100M splats
        let mut fake_spz = Vec::new();
        fake_spz.extend_from_slice(&0x5053_474Eu32.to_le_bytes());
        fake_spz.extend_from_slice(&3u32.to_le_bytes());
        fake_spz.extend_from_slice(&100_000_000u32.to_le_bytes());
        fake_spz.extend_from_slice(&[0u8, 12, 0, 0]);
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut gz, &fake_spz).unwrap();
        let gz_bytes = gz.finish().unwrap();
        assert!(spz_codec::decode_spz("oom.spz", &gz_bytes, CoordSystem::OpenCvYDown).is_err());

        // Truncated GLB & bad magic
        assert!(gltf_codec::decode_glb("bad.glb", b"NOPE12345678901234567890", &AssetImportOptions::default()).is_err());
        assert!(gltf_codec::decode_glb("tiny.glb", b"glTF", &AssetImportOptions::default()).is_err());

        // Corrupted VOX
        assert!(vox_codec::decode_vox_to_splats("bad.vox", b"VOX \x00", &AssetImportOptions::default()).is_err());

        // PLY claiming 100M vertices
        let oom_ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 100000000\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
        assert!(ply_codec::decode_3dgs_ply("oom.ply", oom_ply, CoordSystem::OpenCvYDown).is_err());

        // Truncated compressed PLY
        let bad_cply = b"ply\nformat binary_little_endian 1.0\nelement chunk 1\nproperty float min_x\nelement vertex 10\nproperty uint packed_position\nend_header\n1234";
        assert!(compressed_ply::decode_compressed_ply("bad.cply", bad_cply, CoordSystem::OpenCvYDown).is_err());
    }

    #[test]
    fn asset_server_caches_by_uri_and_import_options() {
        let dir = std::env::temp_dir().join("splax_asset_opts_cache_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let obj_path = dir.join("tri.obj");
        std::fs::write(&obj_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();

        let mut server = AssetServer::new();
        let opts_coarse = AssetImportOptions {
            res: Some(0.25),
            ..AssetImportOptions::default()
        };
        let opts_fine = AssetImportOptions {
            res: Some(0.05),
            ..AssetImportOptions::default()
        };
        let id1 = server.load_file_with_options(&obj_path, &opts_coarse).unwrap();
        let id1_again = server.load_file_with_options(&obj_path, &opts_coarse).unwrap();
        assert_eq!(id1, id1_again);
        assert_eq!(server.file_load_count(), 1);

        let id2 = server.load_file_with_options(&obj_path, &opts_fine).unwrap();
        assert_ne!(id1, id2);
        assert_eq!(server.file_load_count(), 2);
        assert!(server.get(id2).unwrap().splats.len() > server.get(id1).unwrap().splats.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spz_v3_smallest_three_matches_niantic_golden_vector() {
        // Asymmetric unit quaternion where w is largest (index 3) and x != y != z:
        // q = (x=0.1, y=-0.2, z=0.3, w=sqrt(1 - 0.14) = 0.92736185)
        let q = Quat::from_xyzw(0.1, -0.2, 0.3, (1.0f32 - 0.14).sqrt()).normalize();
        let packed = spz_codec::pack_quat_smallest_three_v3(q);

        // Compute exact expected 32-bit word per official nianticlabs/spz (MSB-first):
        // bits 30..31 = 3 (w is largest)
        // bits 20..29 = x (i=0, +0.1)
        // bits 10..19 = y (i=1, -0.2, sign bit = 1)
        // bits  0..9  = z (i=2, +0.3)
        let sqrt1_2 = std::f32::consts::FRAC_1_SQRT_2;
        let fx = ((0.1f32 / sqrt1_2) * 511.0).round() as u32;
        let fy = (1u32 << 9) | (((0.2f32 / sqrt1_2) * 511.0).round() as u32);
        let fz = ((0.3f32 / sqrt1_2) * 511.0).round() as u32;
        let expected: u32 = (3u32 << 30) | (fx << 20) | (fy << 10) | fz;
        assert_eq!(
            packed, expected,
            "SPZ v3 bit layout mismatch: got 0x{packed:08X}, expected 0x{expected:08X}"
        );

        let unpacked = spz_codec::unpack_quat_smallest_three_v3(packed);
        assert!((unpacked.x - q.x).abs() < 0.002);
        assert!((unpacked.y - q.y).abs() < 0.002);
        assert!((unpacked.z - q.z).abs() < 0.002);
        assert!((unpacked.w - q.w).abs() < 0.002);
    }

    #[test]
    fn adversarial_zero_quat_malformed_cply_gltf_overflow_vox_extreme_and_nan_mesh() {
        // 1. Zero-quaternion .splat ([128,128,128,128] -> (0,0,0,0)) must not panic
        let mut splat = vec![0u8; 32];
        splat[12..16].copy_from_slice(&0.05f32.to_le_bytes());
        splat[16..20].copy_from_slice(&0.05f32.to_le_bytes());
        splat[20..24].copy_from_slice(&0.05f32.to_le_bytes());
        splat[24..28].copy_from_slice(&[200, 100, 50, 255]);
        splat[28..32].copy_from_slice(&[128, 128, 128, 128]);
        let wb_sp = ply_codec::decode_dot_splat("zero_q.splat", &splat, CoordSystem::OpenCvYDown).unwrap();
        assert_eq!(wb_sp.splats.len(), 1);
        assert!(wb_sp.splats[0].cov0_color[0].is_finite());

        // 2. Binary PLY with leading `element camera` + zero quaternion must read vertex cleanly
        let ply_hdr = "ply\nformat binary_little_endian 1.0\n\
element camera 1\nproperty float focal\n\
element vertex 1\n\
property float x\nproperty float y\nproperty float z\n\
property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
end_header\n";
        let mut ply_buf = ply_hdr.as_bytes().to_vec();
        ply_buf.extend_from_slice(&50.0f32.to_le_bytes()); // camera.focal (4 bytes skipped!)
        for v in [1.0f32, -2.0, -3.0, 0.0, 0.0, 0.0, 0.0] {
            ply_buf.extend_from_slice(&v.to_le_bytes());
        }
        let wb_ply = ply_codec::decode_3dgs_ply("cam_lead.ply", &ply_buf, CoordSystem::OpenCvYDown).unwrap();
        assert_eq!(wb_ply.splats.len(), 1);
        assert!((splat_pos(&wb_ply.splats[0]) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);

        // 3. Malformed .compressed.ply declaring `uchar packed_color` must return Err, not panic OOB
        let mut bad_cply = b"ply\nformat binary_little_endian 1.0\n\
element chunk 1\n\
property float min_x\nproperty float min_y\nproperty float min_z\n\
property float max_x\nproperty float max_y\nproperty float max_z\n\
property float min_scale_x\nproperty float min_scale_y\nproperty float min_scale_z\n\
property float max_scale_x\nproperty float max_scale_y\nproperty float max_scale_z\n\
element vertex 1\n\
property uint packed_position\nproperty uint packed_rotation\nproperty uint packed_scale\nproperty uchar packed_color\n\
end_header\n".to_vec();
        bad_cply.extend_from_slice(&vec![0u8; 48 + 13]);
        assert!(compressed_ply::decode_compressed_ply("uchar.ply", &bad_cply, CoordSystem::OpenCvYDown).is_err());

        // 4. glTF with u64::MAX byteOffset / byteStride & zero node rotation must fail safely without panic
        let evil_gltf = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 16, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAAAAAA==" }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 16, "byteStride": u64::MAX }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "byteOffset": u64::MAX }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "nodes": [{ "mesh": 0, "rotation": [0.0, 0.0, 0.0, 0.0] }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });
        let evil_bytes = serde_json::to_vec(&evil_gltf).unwrap();
        assert!(gltf_codec::decode_gltf("evil.gltf", &evil_bytes, &AssetImportOptions::default()).is_err());

        // 5. Extreme nTRN translation in .vox must not overflow i32
        let mut main_children = Vec::new();
        // SIZE 1x1x1
        main_children.extend_from_slice(b"SIZE");
        main_children.extend_from_slice(&12u32.to_le_bytes());
        main_children.extend_from_slice(&0u32.to_le_bytes());
        for d in [1u32, 1, 1] {
            main_children.extend_from_slice(&d.to_le_bytes());
        }
        // XYZI 1 voxel
        main_children.extend_from_slice(b"XYZI");
        main_children.extend_from_slice(&8u32.to_le_bytes());
        main_children.extend_from_slice(&0u32.to_le_bytes());
        main_children.extend_from_slice(&1u32.to_le_bytes());
        main_children.extend_from_slice(&[0u8, 0, 0, 1]);
        // nTRN node 0 -> child 1 with huge `_t = "2000000000 -2000000000 2000000000"`
        let mut ntrn = Vec::new();
        ntrn.extend_from_slice(&0i32.to_le_bytes()); // node_id
        ntrn.extend_from_slice(&0u32.to_le_bytes()); // attrs dict count
        ntrn.extend_from_slice(&1i32.to_le_bytes()); // child_id
        ntrn.extend_from_slice(&(-1i32).to_le_bytes()); // reserved
        ntrn.extend_from_slice(&0i32.to_le_bytes()); // layer
        ntrn.extend_from_slice(&1u32.to_le_bytes()); // num_frames
        ntrn.extend_from_slice(&1u32.to_le_bytes()); // frame0 dict pairs = 1
        ntrn.extend_from_slice(&2u32.to_le_bytes());
        ntrn.extend_from_slice(b"_t");
        let t_val = b"2000000000 -2000000000 2000000000";
        ntrn.extend_from_slice(&(t_val.len() as u32).to_le_bytes());
        ntrn.extend_from_slice(t_val);
        main_children.extend_from_slice(b"nTRN");
        main_children.extend_from_slice(&(ntrn.len() as u32).to_le_bytes());
        main_children.extend_from_slice(&0u32.to_le_bytes());
        main_children.extend_from_slice(&ntrn);
        // nSHP node 1 -> model 0
        let mut nshp = Vec::new();
        nshp.extend_from_slice(&1i32.to_le_bytes());
        nshp.extend_from_slice(&0u32.to_le_bytes());
        nshp.extend_from_slice(&1u32.to_le_bytes());
        nshp.extend_from_slice(&0u32.to_le_bytes());
        nshp.extend_from_slice(&0u32.to_le_bytes());
        main_children.extend_from_slice(b"nSHP");
        main_children.extend_from_slice(&(nshp.len() as u32).to_le_bytes());
        main_children.extend_from_slice(&0u32.to_le_bytes());
        main_children.extend_from_slice(&nshp);
        let mut vox_extreme = Vec::new();
        vox_extreme.extend_from_slice(b"VOX ");
        vox_extreme.extend_from_slice(&150u32.to_le_bytes());
        vox_extreme.extend_from_slice(b"MAIN");
        vox_extreme.extend_from_slice(&0u32.to_le_bytes());
        vox_extreme.extend_from_slice(&(main_children.len() as u32).to_le_bytes());
        vox_extreme.extend_from_slice(&main_children);
        let wb_vox = vox_codec::decode_vox_to_splats("extreme.vox", &vox_extreme, &AssetImportOptions::default()).unwrap();
        assert_eq!(wb_vox.splats.len(), 1);
        let _ = vox_codec::decode_vox_to_destructible(&vox_extreme, 0.2).unwrap();

        // 6. Mesh containing a NaN triangle and an Inf normal alongside a valid triangle must not poison splats
        let prim = mesh_to_splats::MeshPrimitive {
            positions: vec![
                Vec3::new(f32::NAN, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            normals: vec![
                Vec3::Y,
                Vec3::Y,
                Vec3::Y,
                Vec3::splat(f32::INFINITY),
                Vec3::Z,
                Vec3::Z,
            ],
            uvs: Vec::new(),
            colors: Vec::new(),
            indices: vec![0, 1, 2, 3, 4, 5],
            base_color: [0.8, 0.4, 0.2, 1.0],
            texture: None,
            ..Default::default()
        };
        let wb_mesh = mesh_to_splats::bake_mesh_primitives_to_splats(
            "nan_mesh",
            &[prim],
            &AssetImportOptions {
                res: Some(0.2),
                ..AssetImportOptions::default()
            },
        )
        .unwrap();
        assert!(!wb_mesh.splats.is_empty());
        for s in &wb_mesh.splats {
            assert!(s.pos_density[0].is_finite() && s.pos_density[1].is_finite() && s.pos_density[2].is_finite());
            assert!(s.cov0_color[0].is_finite());
        }
    }

    #[test]
    fn gltf_jpeg_pbr_emissive_normal_and_skinning_import() {
        use engine_splat::types::{unpack_local_mat_slot, unpack_normal_anim};
        use std::io::Cursor;

        // 1. Encode a 4x4 JPEG baseColor texture (solid orange-ish)
        let mut jpeg_img = image::RgbImage::new(4, 4);
        for p in jpeg_img.pixels_mut() {
            *p = image::Rgb([220, 120, 40]);
        }
        let mut jpeg_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(jpeg_img)
            .write_to(&mut Cursor::new(&mut jpeg_bytes), image::ImageFormat::Jpeg)
            .unwrap();

        // 2. Encode a 4x4 PNG tangent-space normal map tilted strongly toward +X
        let mut nrm_img = image::RgbaImage::new(4, 4);
        for p in nrm_img.pixels_mut() {
            *p = image::Rgba([230, 128, 175, 255]);
        }
        let mut nrm_png = Vec::new();
        image::DynamicImage::ImageRgba8(nrm_img)
            .write_to(&mut Cursor::new(&mut nrm_png), image::ImageFormat::Png)
            .unwrap();

        // 3. Encode a 4x4 PNG emissive mask (left half black, right half bright green)
        let mut em_img = image::RgbaImage::new(4, 4);
        for (x, _y, p) in em_img.enumerate_pixels_mut() {
            *p = if x >= 2 {
                image::Rgba([0, 255, 120, 255])
            } else {
                image::Rgba([0, 0, 0, 255])
            };
        }
        let mut em_png = Vec::new();
        image::DynamicImage::ImageRgba8(em_img)
            .write_to(&mut Cursor::new(&mut em_png), image::ImageFormat::Png)
            .unwrap();

        // Build BIN chunk with:
        // - prim0 quad (4 verts, 6 indices): JPEG + normalTexture + emissiveTexture + JOINTS_0 + WEIGHTS_0
        // - prim1 triangle (3 verts, 3 indices): unlit emissive material
        let mut bin = Vec::<u8>::new();
        let pad4 = |b: &mut Vec<u8>| {
            while !b.len().is_multiple_of(4) {
                b.push(0);
            }
        };

        let pos0: [[f32; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let nrm0: [[f32; 3]; 4] = [[0.0, 0.0, 1.0]; 4];
        let uv0: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let joints0: [[u8; 4]; 4] = [[0, 1, 0, 0], [1, 0, 0, 0], [1, 2, 0, 0], [0, 2, 0, 0]];
        let weights0: [[f32; 4]; 4] = [
            [0.8, 0.2, 0.0, 0.0],
            [0.7, 0.3, 0.0, 0.0],
            [0.6, 0.4, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
        ];
        let idx0: [u16; 6] = [0, 1, 2, 0, 2, 3];

        let pos1: [[f32; 3]; 3] = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.5, 1.0, 0.0]];
        let idx1: [u16; 3] = [0, 1, 2];

        let push_slice = |b: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
            let off = b.len();
            b.extend_from_slice(bytes);
            let len = bytes.len();
            pad4(b);
            (off, len)
        };

        let (bv_pos0, len_pos0) = push_slice(&mut bin, bytemuck::cast_slice(&pos0));
        let (bv_nrm0, len_nrm0) = push_slice(&mut bin, bytemuck::cast_slice(&nrm0));
        let (bv_uv0, len_uv0) = push_slice(&mut bin, bytemuck::cast_slice(&uv0));
        let (bv_j0, len_j0) = push_slice(&mut bin, bytemuck::cast_slice(&joints0));
        let (bv_w0, len_w0) = push_slice(&mut bin, bytemuck::cast_slice(&weights0));
        let (bv_idx0, len_idx0) = push_slice(&mut bin, bytemuck::cast_slice(&idx0));
        let (bv_pos1, len_pos1) = push_slice(&mut bin, bytemuck::cast_slice(&pos1));
        let (bv_idx1, len_idx1) = push_slice(&mut bin, bytemuck::cast_slice(&idx1));
        let (bv_jpeg, len_jpeg) = push_slice(&mut bin, &jpeg_bytes);
        let (bv_nrm_png, len_nrm_png) = push_slice(&mut bin, &nrm_png);
        let (bv_em_png, len_em_png) = push_slice(&mut bin, &em_png);

        let root = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": bv_pos0, "byteLength": len_pos0 },
                { "buffer": 0, "byteOffset": bv_nrm0, "byteLength": len_nrm0 },
                { "buffer": 0, "byteOffset": bv_uv0, "byteLength": len_uv0 },
                { "buffer": 0, "byteOffset": bv_j0, "byteLength": len_j0 },
                { "buffer": 0, "byteOffset": bv_w0, "byteLength": len_w0 },
                { "buffer": 0, "byteOffset": bv_idx0, "byteLength": len_idx0 },
                { "buffer": 0, "byteOffset": bv_pos1, "byteLength": len_pos1 },
                { "buffer": 0, "byteOffset": bv_idx1, "byteLength": len_idx1 },
                { "buffer": 0, "byteOffset": bv_jpeg, "byteLength": len_jpeg },
                { "buffer": 0, "byteOffset": bv_nrm_png, "byteLength": len_nrm_png },
                { "buffer": 0, "byteOffset": bv_em_png, "byteLength": len_em_png }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5121, "count": 4, "type": "VEC4" },
                { "bufferView": 4, "componentType": 5126, "count": 4, "type": "VEC4" },
                { "bufferView": 5, "componentType": 5123, "count": 6, "type": "SCALAR" },
                { "bufferView": 6, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 7, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "images": [
                { "bufferView": 8, "mimeType": "image/jpeg" },
                { "bufferView": 9, "mimeType": "image/png" },
                { "bufferView": 10, "mimeType": "image/png" }
            ],
            "textures": [
                { "source": 0 },
                { "source": 1 },
                { "source": 2 }
            ],
            "materials": [
                {
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": 0 },
                        "metallicFactor": 0.85,
                        "roughnessFactor": 0.25
                    },
                    "normalTexture": { "index": 1, "scale": 1.0 },
                    "emissiveTexture": { "index": 2 },
                    "emissiveFactor": [0.1, 1.0, 0.4],
                    "extensions": {
                        "KHR_materials_emissive_strength": { "emissiveStrength": 3.5 }
                    }
                },
                {
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.1, 0.9, 0.8, 1.0]
                    },
                    "emissiveFactor": [0.0, 1.0, 0.5],
                    "extensions": {
                        "KHR_materials_unlit": {},
                        "KHR_materials_emissive_strength": { "emissiveStrength": 4.0 }
                    }
                }
            ],
            "meshes": [{
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                            "JOINTS_0": 3,
                            "WEIGHTS_0": 4
                        },
                        "indices": 5,
                        "material": 0
                    },
                    {
                        "attributes": { "POSITION": 6 },
                        "indices": 7,
                        "material": 1
                    }
                ]
            }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });

        let mut json_bytes = serde_json::to_vec(&root).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(0x20);
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let wb = gltf_codec::decode_glb(
            "mech_patch_test.glb",
            &glb,
            &AssetImportOptions {
                res: Some(0.1),
                ..AssetImportOptions::default()
            },
        )
        .expect("decode_glb with JPEG + normalMap + emissiveTexture + skinning");

        assert!(wb.splats.len() > 40);
        assert_eq!(wb.skin_weights.len(), wb.splats.len());
        // Slot 0 = default, Slot 1 = mat0 base, Slot 2 = mat0 emissive, Slot 3 = mat1 unlit emissive
        assert_eq!(wb.materials.len(), 4);
        assert!((wb.materials[1].pbr_params[0] - 0.85).abs() < 1e-3);
        assert!((wb.materials[1].pbr_params[1] - 0.25).abs() < 1e-3);
        assert_eq!(wb.materials[1].emissive_sss[1], 0.0);
        assert!((wb.materials[2].emissive_sss[1] - 3.5).abs() < 1e-2);
        assert_eq!((wb.materials[3].packed_ext[0] >> 24) & 0xF, 0, "mat1 must be Unlit");
        assert!((wb.materials[3].emissive_sss[1] - 4.0).abs() < 1e-2);

        let mut saw_slot1 = false;
        let mut saw_slot2 = false;
        let mut saw_slot3 = false;
        let mut saw_tilted_normal = false;
        let mut saw_blended_skin = false;
        for (idx, sp) in wb.splats.iter().enumerate() {
            let slot = unpack_local_mat_slot(sp.cov1_kind[3]);
            match slot {
                1 => saw_slot1 = true,
                2 => saw_slot2 = true,
                3 => saw_slot3 = true,
                _ => {}
            }
            if slot == 1 || slot == 2 {
                let (n, _) = unpack_normal_anim(sp.anim_extra[3]);
                if n.x > 0.2 {
                    saw_tilted_normal = true;
                }
            }
            let (j, w) = wb.skin_weights[idx];
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-3, "skin weights must sum to 1.0, got {sum}");
            if w[0] > 0.05 && w[1] > 0.05 && j[0] != j[1] {
                saw_blended_skin = true;
            }
        }
        assert!(saw_slot1, "expected base non-emissive splats on slot 1");
        assert!(saw_slot2, "expected emissive-mask splats routed to slot 2");
        assert!(saw_slot3, "expected second material splats routed to slot 3");
        assert!(saw_tilted_normal, "normalTexture must perturb sampled splat normals toward +X");
        assert!(saw_blended_skin, "JOINTS_0/WEIGHTS_0 must produce multi-bone blended splat skin weights");
    }

    #[test]
    fn gltf_pbr_mr_ao_mask_uv_transform_double_sided_and_spxg_roundtrip() {
        use engine_splat::types::{
            MaterialGpu, SplatShData, unpack_kind_footprint, unpack_local_mat_slot,
            unpack_normal_anim,
        };
        use std::collections::HashSet;
        use std::io::Cursor;

        let make_png = |w: u32, h: u32, f: &dyn Fn(u32, u32) -> [u8; 4]| -> Vec<u8> {
            let mut img = image::RgbaImage::new(w, h);
            for (x, y, p) in img.enumerate_pixels_mut() {
                *p = image::Rgba(f(x, y));
            }
            let mut bytes = Vec::new();
            image::DynamicImage::ImageRgba8(img)
                .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
                .unwrap();
            bytes
        };

        // Texture resize check: 256x128 -> <= 64
        let big_png = make_png(256, 128, &|_, _| [200, 100, 50, 255]);
        let resized = mesh_to_splats::TextureImage::from_image_bytes_resized(&big_png, 64).unwrap();
        assert!(resized.width <= 64 && resized.height <= 64);
        assert_eq!(resized.width, 64);
        assert_eq!(resized.height, 32);

        // 1. Quad 0 textures:
        // - baseColor: 4x4 bright white (opaque) on bottom-right quadrant of a 4-quadrant texture tested with KHR_texture_transform on TEXCOORD_1!
        //   (top-left = red [240,20,20], bottom-right = cyan [20,220,240])
        let bc_png = make_png(16, 16, &|x, y| {
            if x >= 8 && y >= 8 {
                [20, 220, 240, 255]
            } else {
                [240, 20, 20, 255]
            }
        });
        // - metallicRoughnessTexture (glTF spec: G = roughness, B = metallic):
        //   left half: low roughness (25/255), high metallic (245/255)
        //   right half: high roughness (240/255), zero metallic (0/255)
        let mr_png = make_png(16, 16, &|x, _y| {
            if x < 8 {
                [0, 25, 245, 255]
            } else {
                [0, 240, 0, 255]
            }
        });
        // - occlusionTexture (R channel): dark 64/255 everywhere
        let occ_png = make_png(4, 4, &|_, _| [64, 64, 64, 255]);
        // 2. Quad 1 alpha-mask texture: left half alpha=0, right half alpha=255
        let mask_png = make_png(16, 16, &|x, _y| {
            if x < 8 {
                [255, 0, 0, 0]
            } else {
                [50, 220, 70, 255]
            }
        });

        let mut bin = Vec::<u8>::new();
        let pad4 = |b: &mut Vec<u8>| {
            while !b.len().is_multiple_of(4) {
                b.push(0);
            }
        };
        let push_slice = |b: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
            let off = b.len();
            b.extend_from_slice(bytes);
            let len = bytes.len();
            pad4(b);
            (off, len)
        };

        let pos: [[f32; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ];
        let nrm: [[f32; 3]; 4] = [[0.0, 0.0, 1.0]; 4];
        let uv0: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        // uv1 covers [0..1, 0..1], mapped via KHR_texture_transform offset=[0.55, 0.55], scale=[0.4, 0.4] into cyan bottom-right quadrant!
        let uv1 = uv0;
        let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];

        let (bv_pos, len_pos) = push_slice(&mut bin, bytemuck::cast_slice(&pos));
        let (bv_nrm, len_nrm) = push_slice(&mut bin, bytemuck::cast_slice(&nrm));
        let (bv_uv0, len_uv0) = push_slice(&mut bin, bytemuck::cast_slice(&uv0));
        let (bv_uv1, len_uv1) = push_slice(&mut bin, bytemuck::cast_slice(&uv1));
        let (bv_idx, len_idx) = push_slice(&mut bin, bytemuck::cast_slice(&idx));
        let (bv_bc, len_bc) = push_slice(&mut bin, &bc_png);
        let (bv_mr, len_mr) = push_slice(&mut bin, &mr_png);
        let (bv_occ, len_occ) = push_slice(&mut bin, &occ_png);
        let (bv_mask, len_mask) = push_slice(&mut bin, &mask_png);

        let root = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": bv_pos, "byteLength": len_pos },
                { "buffer": 0, "byteOffset": bv_nrm, "byteLength": len_nrm },
                { "buffer": 0, "byteOffset": bv_uv0, "byteLength": len_uv0 },
                { "buffer": 0, "byteOffset": bv_uv1, "byteLength": len_uv1 },
                { "buffer": 0, "byteOffset": bv_idx, "byteLength": len_idx },
                { "buffer": 0, "byteOffset": bv_bc, "byteLength": len_bc },
                { "buffer": 0, "byteOffset": bv_mr, "byteLength": len_mr },
                { "buffer": 0, "byteOffset": bv_occ, "byteLength": len_occ },
                { "buffer": 0, "byteOffset": bv_mask, "byteLength": len_mask }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC2" },
                { "bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR" }
            ],
            "images": [
                { "bufferView": 5, "mimeType": "image/png" },
                { "bufferView": 6, "mimeType": "image/png" },
                { "bufferView": 7, "mimeType": "image/png" },
                { "bufferView": 8, "mimeType": "image/png" }
            ],
            "samplers": [
                { "wrapS": 33071, "wrapT": 33071 }
            ],
            "textures": [
                { "source": 0, "sampler": 0 },
                { "source": 1, "sampler": 0 },
                { "source": 2, "sampler": 0 },
                { "source": 3, "sampler": 0 }
            ],
            "materials": [
                {
                    "name": "PbrPanel",
                    "pbrMetallicRoughness": {
                        "baseColorTexture": {
                            "index": 0,
                            "texCoord": 0,
                            "extensions": {
                                "KHR_texture_transform": {
                                    "offset": [0.55, 0.55],
                                    "scale": [0.4, 0.4],
                                    "texCoord": 1
                                }
                            }
                        },
                        "metallicRoughnessTexture": { "index": 1 },
                        "metallicFactor": 1.0,
                        "roughnessFactor": 1.0
                    },
                    "occlusionTexture": { "index": 2, "strength": 1.0 },
                    "doubleSided": true
                },
                {
                    "name": "MaskedLeaf",
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": 3 },
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.85
                    },
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.5,
                    "doubleSided": true
                }
            ],
            "meshes": [
                {
                    "primitives": [{
                        "mode": 4,
                        "material": 0,
                        "indices": 4,
                        "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TEXCOORD_1": 3 }
                    }]
                },
                {
                    "primitives": [{
                        "mode": 4,
                        "material": 1,
                        "indices": 4,
                        "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }
                    }]
                }
            ],
            "nodes": [
                { "mesh": 0 },
                { "mesh": 1, "translation": [4.0, 0.0, 0.0] }
            ],
            "scenes": [{ "nodes": [0, 1] }],
            "scene": 0
        });

        let json_bytes = serde_json::to_vec(&root).unwrap();
        let mut glb = Vec::new();
        let pad_len = (4 - json_bytes.len() % 4) % 4;
        let json_len = json_bytes.len() + pad_len;
        let total = 12 + 8 + json_len + 8 + bin.len();
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_len as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend(std::iter::repeat_n(b' ', pad_len));
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let opts = AssetImportOptions {
            res: Some(0.1),
            max_splats: 1600,
            stylize_pixel: true,
            ..AssetImportOptions::default()
        };
        let mut wb = gltf_codec::decode_glb("sponza_features.glb", &glb, &opts).unwrap();
        assert!(wb.splats.len() <= 1600 && wb.splats.len() > 200);

        // Equivalent BLEND foliage should match the authored MASK at the same
        // threshold, but transparent overlays must not consume the point budget.
        use base64::Engine as _;
        let mut blend = root.clone();
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bin);
        blend["buffers"][0]["uri"] = format!("data:application/octet-stream;base64,{encoded}").into();
        blend["materials"][1]["alphaMode"] = "BLEND".into();
        let bake = |source: &serde_json::Value, blend_cutoff| {
            let options = AssetImportOptions { blend_cutoff, ..opts.clone() };
            gltf_codec::decode_gltf("leaf.gltf", &serde_json::to_vec(source).unwrap(), &options)
                .unwrap()
        };
        let cutout = bake(&blend, Some(0.5));
        assert_eq!(cutout.splats.len(), wb.splats.len());
        blend["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"] =
            serde_json::json!([1.0, 1.0, 1.0, 0.35]);
        assert!(bake(&blend, None).splats.iter().any(|s| s.position().x > 2.0));
        assert!(bake(&blend, Some(0.4)).splats.iter().all(|s| s.position().x < 2.0));

        let mut panel_pos_z = 0usize;
        let mut panel_neg_z = 0usize;
        let mut mr_slots_seen: HashSet<u16> = HashSet::new();
        let mut saw_metal = false;
        let mut saw_rough_dielectric = false;
        let mut saw_leaf_green = false;
        let mut saw_leaf_red_culled_fail = false;

        for sp in &wb.splats {
            let p = sp.position();
            let (n, _) = unpack_normal_anim(sp.anim_extra[3]);
            let (rgb, _) = unpack_rgb_ramp(sp.cov0_color[3]);
            let slot = unpack_local_mat_slot(sp.cov1_kind[3]);
            if p.x < 3.0 {
                // Panel quad (with KHR_texture_transform cyan darkened by 0.25x occlusionTexture!)
                assert!(
                    rgb[1] > rgb[0] + 20 && rgb[2] > rgb[0] + 20 && rgb[1] < 165,
                    "expected AO-darkened cyan from KHR_texture_transform on TEXCOORD_1, got {rgb:?}"
                );
                if n.z > 0.5 {
                    panel_pos_z += 1;
                } else if n.z < -0.5 {
                    panel_neg_z += 1;
                }
                mr_slots_seen.insert(slot);
                let mat = wb.materials[slot as usize];
                if mat.pbr_params[0] > 0.8 && mat.pbr_params[1] < 0.2 {
                    saw_metal = true;
                }
                if mat.pbr_params[0] < 0.1 && mat.pbr_params[1] > 0.8 {
                    saw_rough_dielectric = true;
                }
            } else {
                // Masked leaf quad (x in 4..6; left half x < 5.0 is alpha=0 and MUST be discarded)
                if p.x < 4.95 || rgb[0] > 180 {
                    saw_leaf_red_culled_fail = true;
                }
                if rgb[1] > 170 {
                    saw_leaf_green = true;
                }
                assert!(
                    (sp.pos_density[3] - 1.0).abs() < 1e-4,
                    "AlphaMode::Mask surviving splats must be full opacity"
                );
            }
        }
        assert!(panel_pos_z > 50 && panel_neg_z > 50, "doubleSided must emit +n and -n splats");
        assert!(mr_slots_seen.len() >= 2, "metallicRoughnessTexture must produce distinct slots");
        assert!(saw_metal && saw_rough_dielectric, "expected both smooth-metal and rough-dielectric MR bins");
        assert!(saw_leaf_green && !saw_leaf_red_culled_fail, "alphaMode=MASK must cull transparent half cleanly");

        // Distinct outline_group_id per material on MaterialGpu
        assert_ne!(
            wb.materials[1].packed_ext[2] & 0xFFFF,
            wb.materials[2].packed_ext[2] & 0xFFFF,
            "different materials should have distinct outline_group_id"
        );

        // Lossless SPXG gzip .bin roundtrip preserving HardDisc, signed normal sign, MaterialGpu[], and SH1!
        let sh_k = SplatShData::coeffs_per_splat(1);
        wb.sh = SplatShData {
            degree: 1,
            scale: 1.0,
            coeffs_u8: vec![140u8; wb.splats.len() * sh_k * 3],
        };
        let spxg_bytes = export_world_buffer_to_bytes(
            &wb,
            &AssetExportOptions {
                format: AssetFormat::InkRaw,
                morton_sort: true,
                ..AssetExportOptions::default()
            },
        )
        .unwrap();
        assert_eq!(&spxg_bytes[0..2], &[0x1F, 0x8B], "SPXG bundle should be gzip-compressed");
        let rt_wb = crate::loader::parse_ink_raw_bytes("spxg_rt.bin", &spxg_bytes).unwrap();
        assert_eq!(rt_wb.splats.len(), wb.splats.len());
        assert_eq!(rt_wb.materials, wb.materials);
        assert_eq!(rt_wb.sh, wb.sh);
        // Verify opposing -n normal & HardDisc footprint survived roundtrip identically!
        let mut saw_rt_neg_z = false;
        let mut saw_rt_hard_disc = false;
        for sp in &rt_wb.splats {
            let (n, _) = unpack_normal_anim(sp.anim_extra[3]);
            let (_, fp, _) = unpack_kind_footprint(sp.cov1_kind[3]);
            if n.z < -0.5 {
                saw_rt_neg_z = true;
            }
            if fp == FootprintShape::HardDisc {
                saw_rt_hard_disc = true;
            }
        }
        assert!(saw_rt_neg_z && saw_rt_hard_disc, "SPXG roundtrip must preserve signed normals & HardDisc");

        // Verify raw 64B .bin backward compatibility remains intact
        let raw_64b = bytemuck::cast_slice::<_, u8>(&wb.splats[..4]).to_vec();
        let raw_wb = crate::loader::parse_ink_raw_bytes("legacy_raw.bin", &raw_64b).unwrap();
        assert_eq!(raw_wb.splats.len(), 4);
        let _ = MaterialGpu::default();
    }

    #[test]
    fn dds_bc7_decode_and_resize_succeeds_in_pure_rust() {
        let w = 32u32;
        let h = 32u32;
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                if x < w / 2 {
                    pixels[i..i + 4].copy_from_slice(&[240, 90, 30, 255]);
                } else {
                    pixels[i..i + 4].copy_from_slice(&[30, 120, 235, 255]);
                }
            }
        }
        let format = dds::Format::BC7_UNORM;
        let header = dds::header::Header::new_image(w, h, format);
        let mut dds_bytes = Vec::new();
        {
            let mut encoder = dds::Encoder::new(&mut dds_bytes, format, &header).unwrap();
            let view =
                dds::ImageView::new(&pixels, dds::Size::new(w, h), dds::ColorFormat::RGBA_U8)
                    .unwrap();
            encoder.write_surface(view).unwrap();
            encoder.finish().unwrap();
        }
        let decoded = mesh_to_splats::TextureImage::from_image_bytes_resized(&dds_bytes, 16)
            .expect("BC7 DDS must decode and resize cleanly");
        assert_eq!(decoded.width, 16);
        assert_eq!(decoded.height, 16);
        let left_px = decoded.sample_uv(glam::Vec2::new(0.2, 0.5));
        let right_px = decoded.sample_uv(glam::Vec2::new(0.8, 0.5));
        assert!(left_px[0] > 0.75 && left_px[2] < 0.30, "left BC7 texel mismatch: {left_px:?}");
        assert!(right_px[2] > 0.75 && right_px[0] < 0.30, "right BC7 texel mismatch: {right_px:?}");
    }

    #[test]
    fn gltf_msft_dds_spec_gloss_clearcoat_and_transmission_decode() {
        use base64::Engine as _;
        use engine_splat::types::{unpack_normal_anim, unpack_rgb_ramp};
        use std::io::Cursor;

        let make_dds_rgba8 = |w: u32, h: u32, f: &dyn Fn(u32, u32) -> [u8; 4]| -> Vec<u8> {
            let mut px = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    px[i..i + 4].copy_from_slice(&f(x, y));
                }
            }
            let fmt = dds::Format::BC7_UNORM;
            let hdr = dds::header::Header::new_image(w, h, fmt);
            let mut out = Vec::new();
            let mut enc = dds::Encoder::new(&mut out, fmt, &hdr).unwrap();
            let view =
                dds::ImageView::new(&px, dds::Size::new(w, h), dds::ColorFormat::RGBA_U8).unwrap();
            enc.write_surface(view).unwrap();
            enc.finish().unwrap();
            out
        };
        let make_png = |w: u32, h: u32, f: &dyn Fn(u32, u32) -> [u8; 4]| -> Vec<u8> {
            let mut img = image::RgbaImage::new(w, h);
            for (x, y, p) in img.enumerate_pixels_mut() {
                *p = image::Rgba(f(x, y));
            }
            let mut bytes = Vec::new();
            image::DynamicImage::ImageRgba8(img)
                .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
                .unwrap();
            bytes
        };

        let diff_dds = make_dds_rgba8(16, 16, &|_, _| [220, 170, 80, 255]);
        // Left half: shiny metal-like spec (spec ~ 0.95, gloss ~ 0.92); right half: matte dielectric (spec ~ 0.05, gloss ~ 0.15)
        let sg_dds = make_dds_rgba8(16, 16, &|x, _| {
            if x < 8 {
                [242, 242, 242, 235]
            } else {
                [12, 12, 12, 38]
            }
        });
        // 2-channel BC5-style normal map (`B = 0`) tilted toward +X
        let ddna_png = make_png(8, 8, &|_, _| [210, 128, 0, 255]);

        let pos: [[f32; 3]; 8] = [
            // Quad 0 (SpecGloss): y=0 XZ plane facing +Y
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            // Quad 1 (Transmission glass): y=1 XZ plane
            [-0.5, 1.0, -0.5],
            [0.5, 1.0, -0.5],
            [0.5, 1.0, 0.5],
            [-0.5, 1.0, 0.5],
        ];
        let nrm: [[f32; 3]; 8] = [[0.0, 1.0, 0.0]; 8];
        let uv: [[f32; 2]; 8] = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ];
        let idx: [u16; 12] = [0, 2, 1, 0, 3, 2, 4, 6, 5, 4, 7, 6];

        let mut bin = Vec::new();
        let pos_bytes = bytemuck::cast_slice(&pos);
        let pos_off = bin.len();
        bin.extend_from_slice(pos_bytes);
        let nrm_bytes = bytemuck::cast_slice(&nrm);
        let nrm_off = bin.len();
        bin.extend_from_slice(nrm_bytes);
        let uv_bytes = bytemuck::cast_slice(&uv);
        let uv_off = bin.len();
        bin.extend_from_slice(uv_bytes);
        let idx_bytes = bytemuck::cast_slice(&idx);
        let idx_off = bin.len();
        bin.extend_from_slice(idx_bytes);

        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let root = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": [
                "KHR_materials_pbrSpecularGlossiness",
                "KHR_materials_transmission",
                "MSFT_texture_dds"
            ],
            "buffers": [{
                "byteLength": bin.len(),
                "uri": format!("data:application/octet-stream;base64,{}", b64(&bin))
            }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_bytes.len() },
                { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_bytes.len() },
                { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_bytes.len() },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_bytes.len() }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 8, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5123, "count": 12, "type": "SCALAR" }
            ],
            "images": [
                { "uri": "missing_placeholder.png" },
                { "uri": format!("data:application/octet-stream;base64,{}", b64(&diff_dds)) },
                { "uri": format!("data:application/octet-stream;base64,{}", b64(&sg_dds)) },
                { "uri": format!("data:image/png;base64,{}", b64(&ddna_png)) }
            ],
            "textures": [
                { "source": 0, "extensions": { "MSFT_texture_dds": { "source": 1 } } },
                { "source": 0, "extensions": { "MSFT_texture_dds": { "source": 2 } } },
                { "source": 3 }
            ],
            "materials": [
                {
                    "name": "SpecGlossMat",
                    "normalTexture": { "index": 2 },
                    "extensions": {
                        "KHR_materials_pbrSpecularGlossiness": {
                            "diffuseFactor": [1.0, 1.0, 1.0, 1.0],
                            "specularFactor": [1.0, 1.0, 1.0],
                            "glossinessFactor": 1.0,
                            "diffuseTexture": { "index": 0 },
                            "specularGlossinessTexture": { "index": 1 }
                        }
                    }
                },
                {
                    "name": "GlassMat",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.9, 0.95, 1.0, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.25
                    },
                    "extensions": {
                        "KHR_materials_transmission": { "transmissionFactor": 1.0 }
                    }
                }
            ],
            "meshes": [{
                "primitives": [
                    {
                        "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                        "indices": 3,
                        "material": 0
                    },
                    {
                        "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                        "indices": 3,
                        "material": 1
                    }
                ]
            }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });

        let json_bytes = serde_json::to_vec(&root).unwrap();
        let opts = AssetImportOptions {
            max_splats: 1200,
            stylize_pixel: true,
            ..AssetImportOptions::default()
        };
        let wb = gltf_codec::decode_gltf("bistro_ext_test.gltf", &json_bytes, &opts)
            .expect("glTF with MSFT_texture_dds + SpecGloss + Transmission must decode");
        assert!(!wb.splats.is_empty());

        // Transmission material must map to ClearCoat (shading_model == 2) with low roughness
        let has_glass_clearcoat = wb.materials.iter().any(|m| {
            ((m.packed_ext[0] >> 24) & 0xF) == 2
                && m.pbr_params[1] <= 0.13
                && (m.packed_ext[1] & 0xFF) >= 204
        });
        assert!(has_glass_clearcoat, "Transmission material must produce glossy ClearCoat slot: {:?}", wb.materials);

        // SpecGloss must produce both shiny-metallic and rough-dielectric quantized slots
        let has_metal_slot = wb.materials.iter().any(|m| m.pbr_params[0] > 0.6 && m.pbr_params[1] < 0.25);
        let has_matte_slot = wb.materials.iter().any(|m| m.pbr_params[0] < 0.1 && m.pbr_params[1] > 0.6);
        assert!(has_metal_slot && has_matte_slot, "SpecGloss texture must produce shiny metal & matte slots");

        // 2-channel normal map (`B = 0`) + MSFT_texture_dds warm diffuse color must appear on splats
        let mut saw_tilted_2ch_n = false;
        let mut saw_dds_warm = false;
        for sp in &wb.splats {
            let (n, _) = unpack_normal_anim(sp.anim_extra[3]);
            if n.x > 0.25 && n.y > 0.4 {
                saw_tilted_2ch_n = true;
            }
            let (rgb, _) = unpack_rgb_ramp(sp.cov0_color[3]);
            if rgb[0] > 180 && rgb[2] < 130 {
                saw_dds_warm = true;
            }
        }
        assert!(saw_tilted_2ch_n, "2-channel normal map (`B=0`) must reconstruct +nz and tilt normal");
        assert!(saw_dds_warm, "MSFT_texture_dds fallback must supply warm orange-gold diffuse color");

        // Bistro mixes textured SpecGloss and factor-only brick. The texture on
        // primitive 0 enables a PBR sideband for both, including primitive 1.
        let mut mixed = root;
        mixed["materials"][1] = serde_json::json!({
            "extensions": {"KHR_materials_pbrSpecularGlossiness": {
                "specularFactor": [0.046665, 0.046665, 0.046665],
                "glossinessFactor": 0.717647,
                "diffuseTexture": {"index": 0}
            }}
        });
        let mixed = gltf_codec::decode_gltf(
            "mixed.gltf",
            &serde_json::to_vec(&mixed).unwrap(),
            &opts,
        )
        .unwrap();
        assert_eq!(mixed.pbr.splat_count(), mixed.splats.len());
        let mut brick_count = 0;
        for (sp, &word) in mixed.splats.iter().zip(&mixed.pbr.packed_u32) {
            let (kind, _, _, slot) = engine_splat::types::unpack_kind_footprint_mat(sp.cov1_kind[3]);
            if kind == 2 {
                let (rough, metal, _, valid, _) = engine_splat::types::SplatPbrData::unpack(word);
                let table = mixed.materials[slot as usize].pbr_params;
                assert!(valid && metal == 0.0 && (rough - 0.282353).abs() < 0.002);
                assert_eq!(metal, table[0]);
                assert!((rough - table[1]).abs() < 0.002);
                brick_count += 1;
            }
        }
        assert!(brick_count > 0);
    }

    #[test]
    fn phase1_stl_ascii_binary_mesh_ply_and_normalization_roundtrip() {
        // 1. ASCII STL cube face -> splats -> Binary STL roundtrip
        let ascii_stl = "solid test_tri\n\
            facet normal 0 0 1\n\
              outer loop\n\
                vertex 0 0 0\n\
                vertex 2 0 0\n\
                vertex 0 2 0\n\
              endloop\n\
            endfacet\n\
            endsolid test_tri\n";
        let (wb_stl, fmt) = import_splats_from_bytes(
            "tri.stl",
            ascii_stl.as_bytes(),
            AssetFormat::Stl,
            &AssetImportOptions {
                pivot_mode: PivotMode::BottomCenter,
                up_axis: UpAxis::ZUp,
                normalize_extent: Some(4.0),
                ..AssetImportOptions::default()
            },
        )
        .expect("ASCII STL must decode");
        assert_eq!(fmt, AssetFormat::Stl);
        assert!(!wb_stl.splats.is_empty());
        // BottomCenter places min.y near 0 and max extent near 4.0!
        assert!(wb_stl.bounds_min.y.abs() < 0.05, "min_y={}", wb_stl.bounds_min.y);
        let ext = (wb_stl.bounds_max - wb_stl.bounds_min).max_element();
        assert!((ext - 4.0).abs() < 0.15, "normalized extent expected ~4.0, got {ext}");

        let bin_stl = export_splats_to_bytes(
            &wb_stl.splats,
            &AssetExportOptions {
                format: AssetFormat::Stl,
                ..AssetExportOptions::default()
            },
        )
        .expect("Binary STL export must succeed");
        assert!(bin_stl.len() >= 84 + 50);
        let (wb_bin, _) = import_splats_from_bytes(
            "out.stl",
            &bin_stl,
            AssetFormat::Stl,
            &AssetImportOptions::default(),
        )
        .expect("Binary STL re-import must succeed");
        assert!(!wb_bin.splats.is_empty());

        // 2. Mesh PLY (with `element face` & `property list`) auto-detected and baked!
        let mesh_ply = "ply\n\
            format ascii 1.0\n\
            element vertex 4\n\
            property float x\n\
            property float y\n\
            property float z\n\
            property uchar red\n\
            property uchar green\n\
            property uchar blue\n\
            element face 2\n\
            property list uchar int vertex_indices\n\
            end_header\n\
            0 0 0 255 60 60\n\
            1 0 0 255 60 60\n\
            1 1 0 255 60 60\n\
            0 1 0 255 60 60\n\
            3 0 1 2\n\
            3 0 2 3\n";
        assert!(ply_codec::is_mesh_ply(mesh_ply.as_bytes()));
        let (wb_mply, fmt_mply) = import_splats_from_bytes(
            "quad_mesh.ply",
            mesh_ply.as_bytes(),
            AssetFormat::Ply,
            &AssetImportOptions::default(),
        )
        .expect("Mesh PLY must auto-detect and bake");
        assert_eq!(fmt_mply, AssetFormat::Ply);
        assert!(wb_mply.splats.len() > 8, "Mesh PLY must surface-sample > 8 splats, got {}", wb_mply.splats.len());
        let (rgb, _) = unpack_rgb_ramp(wb_mply.splats[0].cov0_color[3]);
        assert!(rgb[0] > 230 && rgb[1] < 90, "Mesh PLY red vertex color expected, got {rgb:?}");
    }

    #[test]
    fn phase1_linear_pbr_anisotropic_fit_and_gltf_skeleton_animation() {
        use base64::Engine as _;

        // 1. Verify linear PBR color multiplication: linear baseColorFactor=0.5 * sRGB tex(188 ≈ 0.5 lin) -> 0.25 lin ≈ sRGB 137!
        let mut png_bytes = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([188, 188, 188, 255]));
            let mut cur = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cur, image::ImageFormat::Png).unwrap();
        }
        let tex_img = mesh_to_splats::TextureImage::from_png_bytes(&png_bytes).unwrap();
        let prim = mesh_to_splats::MeshPrimitive {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(4.0, 0.0, 0.0), // elongated 4:0.4 triangle -> anisotropic covariance!
                Vec3::new(0.0, 0.4, 0.0),
            ],
            normals: vec![Vec3::Z; 3],
            uvs: vec![glam::Vec2::ZERO, glam::Vec2::X, glam::Vec2::Y],
            indices: vec![0, 1, 2],
            base_color: [0.5, 0.5, 0.5, 1.0],
            texture: Some(mesh_to_splats::TextureBinding::from_image(tex_img)),
            ..Default::default()
        };
        let wb = mesh_to_splats::bake_mesh_primitives_to_splats(
            "lin_aniso",
            &[prim],
            &AssetImportOptions {
                anisotropic_fit: true,
                stylize_pixel: false,
                res: Some(0.15),
                ..Default::default()
            },
        )
        .unwrap();
        let (rgb, _) = unpack_rgb_ramp(wb.splats[0].cov0_color[3]);
        // Exact linear product 0.5 * 0.5028 = 0.2514 -> sRGB ~ 137 (old double-sRGB bug yielded ~94!)
        assert!(
            (rgb[0] as i32 - 137).abs() <= 4,
            "Linear PBR color expected ~137, got {}",
            rgb[0]
        );
        // Check anisotropic covariance along X vs Y
        let (_, sc) = engine_splat::types::decompose_covariance_jacobi(wb.splats[0].cov3d());
        let max_s = sc.max_element();
        let mid_s = (sc.x + sc.y + sc.z) - max_s - sc.min_element();
        assert!(
            max_s / mid_s.max(1e-5) > 1.3,
            "Anisotropic ellipse must elongate along longest edge: sc={sc:?}"
        );

        // 2. glTF 2.0 `skins[]` + `animations[]` (`LINEAR` rotation) + `TRIANGLE_STRIP`
        let positions: [[f32; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let joints: [[u16; 4]; 4] = [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]];
        let weights: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0]; 4];
        let ibms: [[f32; 16]; 2] = [
            Mat4::IDENTITY.to_cols_array(),
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)).to_cols_array(),
        ];
        let times: [f32; 2] = [0.0, 1.0];
        let rots: [[f32; 4]; 2] = [
            Quat::IDENTITY.to_array(),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_4).to_array(),
        ];
        let mut bin = Vec::new();
        let push_bytes = |b: &mut Vec<u8>, s: &[u8]| -> (usize, usize) {
            let off = b.len();
            b.extend_from_slice(s);
            while b.len() % 4 != 0 {
                b.push(0);
            }
            (off, s.len())
        };
        let (p_off, p_len) = push_bytes(&mut bin, bytemuck::cast_slice(&positions));
        let (j_off, j_len) = push_bytes(&mut bin, bytemuck::cast_slice(&joints));
        let (w_off, w_len) = push_bytes(&mut bin, bytemuck::cast_slice(&weights));
        let (i_off, i_len) = push_bytes(&mut bin, bytemuck::cast_slice(&ibms));
        let (t_off, t_len) = push_bytes(&mut bin, bytemuck::cast_slice(&times));
        let (r_off, r_len) = push_bytes(&mut bin, bytemuck::cast_slice(&rots));
        let uri = format!(
            "data:application/octet-stream;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&bin)
        );
        let root = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": uri, "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": p_off, "byteLength": p_len },
                { "buffer": 0, "byteOffset": j_off, "byteLength": j_len },
                { "buffer": 0, "byteOffset": w_off, "byteLength": w_len },
                { "buffer": 0, "byteOffset": i_off, "byteLength": i_len },
                { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                { "buffer": 0, "byteOffset": r_off, "byteLength": r_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 4, "type": "VEC4" },
                { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC4" },
                { "bufferView": 3, "componentType": 5126, "count": 2, "type": "MAT4" },
                { "bufferView": 4, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC4" }
            ],
            "meshes": [{
                "primitives": [{
                    "mode": 5, // TRIANGLE_STRIP
                    "attributes": { "POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2 }
                }]
            }],
            "nodes": [
                { "name": "RootMesh", "mesh": 0, "skin": 0, "children": [1] },
                { "name": "Hips", "translation": [0.0, 0.0, 0.0], "children": [2] },
                { "name": "Spine", "translation": [0.0, 0.5, 0.0] }
            ],
            "skins": [{
                "name": "HeroRig",
                "joints": [1, 2],
                "inverseBindMatrices": 3
            }],
            "animations": [{
                "name": "Wave",
                "samplers": [{ "input": 4, "output": 5, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 2, "path": "rotation" } }]
            }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });
        let gltf_bytes = serde_json::to_vec(&root).unwrap();
        let wb_rig = gltf_codec::decode_gltf("hero.gltf", &gltf_bytes, &AssetImportOptions::default())
            .expect("Skinned TRIANGLE_STRIP glTF must decode");
        assert!(!wb_rig.splats.is_empty());
        assert_eq!(wb_rig.skin_weights.len(), wb_rig.splats.len());
        let skel = wb_rig.skeleton.as_ref().expect("Skeleton must be extracted");
        assert_eq!(skel.name, "HeroRig");
        assert_eq!(skel.bones.len(), 2);
        assert_eq!(skel.bones[0].name, "Hips");
        assert_eq!(skel.bones[1].name, "Spine");
        assert_eq!(skel.bones[1].parent, Some(0));
        assert_eq!(wb_rig.animations.len(), 1);
        assert_eq!(wb_rig.animations[0].name, "Wave");
        assert_eq!(wb_rig.animations[0].tracks.len(), 1);
        assert_eq!(wb_rig.animations[0].tracks[0].rotation_keys.len(), 2);

        // 3. SPXG v2 roundtrip preserving SH1 + skin_weights!
        let mut wb_spxg = wb_rig.clone();
        let sh_bytes = vec![145u8; wb_spxg.splats.len() * 9];
        wb_spxg.sh = engine_splat::types::SplatShData {
            degree: 1,
            scale: 0.75,
            coeffs_u8: sh_bytes,
        };
        let spxg2_bytes = export_world_buffer_to_bytes(
            &wb_spxg,
            &AssetExportOptions {
                format: AssetFormat::SpxgV2,
                ..Default::default()
            },
        )
        .expect("SPXG v2 export with SH + skin_weights must succeed");
        let (wb_rt, fmt_rt) = import_splats_from_bytes(
            "hero.spxg2",
            &spxg2_bytes,
            AssetFormat::SpxgV2,
            &AssetImportOptions::default(),
        )
        .expect("SPXG v2 decode with SH + skin_weights must succeed");
        assert_eq!(fmt_rt, AssetFormat::SpxgV2);
        assert_eq!(wb_rt.splats.len(), wb_spxg.splats.len());
        assert_eq!(wb_rt.sh.degree, 1);
        assert_eq!(wb_rt.sh.splat_count(), wb_rt.splats.len());
        assert_eq!(wb_rt.skin_weights.len(), wb_rt.splats.len());
    }

    #[test]
    fn phase2_surface_nets_mesh_ops_depth_rgbd_and_aseprite_flipbook() {
        // 1. Surface Nets watertight sphere extraction + topology health + bevel + plane slice & cap + GLB export!
        let sn = crate::mesh_ops::extract_surface_nets_from_sdf(
            Vec3::splat(-0.6),
            Vec3::splat(0.6),
            crate::mesh_ops::SurfaceNetsConfig {
                resolution: 0.10,
                max_grid_dim: 48,
                newton_iters: 2,
                smooth_normals: true,
            },
            |p| p.length() - 0.45,
            |_| [0.8, 0.3, 0.2, 1.0],
        )
        .expect("Surface Nets sphere must succeed");
        let topo = crate::mesh_ops::check_topology_health(&sn);
        assert!(topo.is_watertight, "Surface Nets sphere must be watertight: {topo:?}");
        assert_eq!(topo.euler_characteristic, 2, "Closed sphere Euler V-E+F must equal 2, got {}", topo.euler_characteristic);

        // Plane slice + cap keeps mesh closed (boundary_edges == 0)
        let sliced = crate::mesh_ops::plane_slice_and_cap(&sn, Vec3::ZERO, Vec3::Y, true);
        let sliced_topo = crate::mesh_ops::check_topology_health(&sliced);
        assert!(sliced_topo.triangle_count > 20);
        assert_eq!(sliced_topo.boundary_edges, 0, "Capped hemisphere slice must have 0 boundary edges: {sliced_topo:?}");

        // Bevel hard edges on cube-like Surface Nets mesh
        let cube_sn = crate::mesh_ops::extract_surface_nets_from_sdf(
            Vec3::splat(-0.6),
            Vec3::splat(0.6),
            crate::mesh_ops::SurfaceNetsConfig {
                resolution: 0.15,
                max_grid_dim: 32,
                newton_iters: 1,
                smooth_normals: false,
            },
            |p| {
                let q = p.abs() - Vec3::splat(0.4);
                q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
            },
            |_| [0.5, 0.7, 0.9, 1.0],
        )
        .unwrap();
        let beveled = crate::mesh_ops::bevel_hard_edges(&cube_sn, 35.0, 0.12);
        assert!(beveled.indices.len() >= cube_sn.indices.len());
        let glb = gltf_codec::encode_mesh_buffers_to_glb(&sn).expect("Surface Nets GLB export");
        assert_eq!(&glb[0..4], b"glTF");

        // 2. Depth RGB-D -> 3D splats with discontinuity culling
        let mut rgb_png = Vec::new();
        let mut depth_png = Vec::new();
        {
            let rgb_img = image::RgbaImage::from_pixel(16, 16, image::Rgba([80, 190, 240, 255]));
            rgb_img
                .write_to(&mut std::io::Cursor::new(&mut rgb_png), image::ImageFormat::Png)
                .unwrap();
            let mut d_img = image::GrayImage::new(16, 16);
            for y in 0..16 {
                for x in 0..16 {
                    // Smooth ramp on left, abrupt cliff on right x >= 12
                    let v = if x < 12 { 180 + (x as u8) * 3 } else { 20 };
                    d_img.put_pixel(x, y, image::Luma([v]));
                }
            }
            d_img
                .write_to(&mut std::io::Cursor::new(&mut depth_png), image::ImageFormat::Png)
                .unwrap();
        }
        let wb_depth = crate::depth_to_splat::decode_depth_rgbd_to_splats(
            "rgbd_test",
            &rgb_png,
            &depth_png,
            &crate::depth_to_splat::DepthImportOptions {
                stride: 1,
                ..Default::default()
            },
        )
        .expect("RGB-D depth decode must succeed");
        // Discontinuity guard must cull cliff border pixels so count < 256 while retaining smooth planes
        assert!(wb_depth.splats.len() > 100 && wb_depth.splats.len() < 256, "got {}", wb_depth.splats.len());

        // 3. Aseprite JSON + PNG sprite sheet flipbook decode
        let mut sheet_png = Vec::new();
        {
            let mut img = image::RgbaImage::new(16, 8);
            for y in 1..7 {
                for x in 1..7 {
                    img.put_pixel(x, y, image::Rgba([255, 100, 60, 255]));
                    img.put_pixel(x + 8, y, image::Rgba([60, 220, 120, 255]));
                }
            }
            img.write_to(&mut std::io::Cursor::new(&mut sheet_png), image::ImageFormat::Png)
                .unwrap();
        }
        let ase_json = serde_json::json!({
            "frames": [
                { "filename": "hero 0.ase", "frame": { "x": 0, "y": 0, "w": 8, "h": 8 }, "duration": 100 },
                { "filename": "hero 1.ase", "frame": { "x": 8, "y": 0, "w": 8, "h": 8 }, "duration": 120 }
            ],
            "meta": {
                "frameTags": [
                    { "name": "Idle", "from": 0, "to": 1, "direction": "forward" }
                ]
            }
        });
        let flip = crate::aseprite_codec::decode_aseprite_flipbook(
            "Hero",
            &serde_json::to_vec(&ase_json).unwrap(),
            &sheet_png,
            0.08,
            engine_splat::sprite_extrude::SpriteExtrudeProfile::Flat { depth_layers: 2 },
        )
        .expect("Aseprite flipbook decode must succeed");
        assert_eq!(flip.frames.len(), 2);
        assert_eq!(flip.tags.len(), 1);
        assert_eq!(flip.tags[0].name, "Idle");
        assert!(!flip.frames[0].splats.is_empty() && !flip.frames[1].splats.is_empty());
    }

    /// Build a closed outward-wound unit cube with 24 vertices (4 per face, exact face normals).
    fn build_closed_unit_cube_primitive() -> crate::codecs::mesh_to_splats::MeshPrimitive {
        let faces: [([Vec3; 4], Vec3); 6] = [
            (
                [
                    Vec3::new(0.5, -0.5, 0.5),
                    Vec3::new(0.5, -0.5, -0.5),
                    Vec3::new(0.5, 0.5, -0.5),
                    Vec3::new(0.5, 0.5, 0.5),
                ],
                Vec3::X,
            ),
            (
                [
                    Vec3::new(-0.5, -0.5, -0.5),
                    Vec3::new(-0.5, -0.5, 0.5),
                    Vec3::new(-0.5, 0.5, 0.5),
                    Vec3::new(-0.5, 0.5, -0.5),
                ],
                -Vec3::X,
            ),
            (
                [
                    Vec3::new(-0.5, 0.5, 0.5),
                    Vec3::new(0.5, 0.5, 0.5),
                    Vec3::new(0.5, 0.5, -0.5),
                    Vec3::new(-0.5, 0.5, -0.5),
                ],
                Vec3::Y,
            ),
            (
                [
                    Vec3::new(-0.5, -0.5, -0.5),
                    Vec3::new(0.5, -0.5, -0.5),
                    Vec3::new(0.5, -0.5, 0.5),
                    Vec3::new(-0.5, -0.5, 0.5),
                ],
                -Vec3::Y,
            ),
            (
                [
                    Vec3::new(-0.5, -0.5, 0.5),
                    Vec3::new(0.5, -0.5, 0.5),
                    Vec3::new(0.5, 0.5, 0.5),
                    Vec3::new(-0.5, 0.5, 0.5),
                ],
                Vec3::Z,
            ),
            (
                [
                    Vec3::new(0.5, -0.5, -0.5),
                    Vec3::new(-0.5, -0.5, -0.5),
                    Vec3::new(-0.5, 0.5, -0.5),
                    Vec3::new(0.5, 0.5, -0.5),
                ],
                -Vec3::Z,
            ),
        ];
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        for (quad, n) in faces {
            let base = positions.len() as u32;
            positions.extend_from_slice(&quad);
            normals.extend_from_slice(&[n; 4]);
            uvs.extend_from_slice(&[
                glam::Vec2::new(0.0, 0.0),
                glam::Vec2::new(1.0, 0.0),
                glam::Vec2::new(1.0, 1.0),
                glam::Vec2::new(0.0, 1.0),
            ]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        crate::codecs::mesh_to_splats::MeshPrimitive {
            positions,
            normals,
            uvs,
            indices,
            base_color: [0.8, 0.8, 0.85, 1.0],
            ..Default::default()
        }
    }

    #[test]
    fn spz_ply_compressed_splat_normal_roundtrip_zero_flips() {
        let prim = build_closed_unit_cube_primitive();
        let mut imp = AssetImportOptions::default();
        imp.res = Some(0.08);
        imp.max_splats = 4000;
        imp.stylize_pixel = false;
        imp.bake_double_sided = false;
        let wb = crate::codecs::mesh_to_splats::bake_mesh_primitives_with_materials(
            "Cube",
            &[prim],
            &imp,
            None,
        )
        .unwrap();
        assert!(wb.splats.len() >= 100);

        // Verify splat_to_gaussian canonicalizes shortest axis to local Z for every single splat.
        for s in &wb.splats {
            let (_pos, sc, _q, _rgb, _op) = splat_to_gaussian(s, CoordSystem::OpenCvYDown);
            assert!(
                sc.z <= sc.x + 1e-6 && sc.z <= sc.y + 1e-6,
                "Expected local Z shortest axis, got {sc:?}"
            );
        }

        // Roundtrip through SPZ v2, SPZ v3, PLY, CompressedPLY, and .splat with 0% flipped normals!
        for (label, fmt, spz_ver) in [
            ("spz_v2", AssetFormat::Spz, 2),
            ("spz_v3", AssetFormat::Spz, 3),
            ("ply", AssetFormat::Ply, 3),
            ("compressed_ply", AssetFormat::CompressedPly, 3),
            ("dot_splat", AssetFormat::DotSplat, 3),
        ] {
            let exp_opts = AssetExportOptions {
                format: fmt,
                spz_version: spz_ver,
                morton_sort: false,
                ..AssetExportOptions::default()
            };
            let bytes = export_world_buffer_to_bytes(&wb, &exp_opts).unwrap();
            let (dec, _) =
                import_splats_from_bytes(label, &bytes, fmt, &AssetImportOptions::default())
                    .unwrap();
            assert_eq!(dec.splats.len(), wb.splats.len(), "{label} count mismatch");
            let mut flipped = 0usize;
            for (orig, rt) in wb.splats.iter().zip(dec.splats.iter()) {
                let (n0, _) = unpack_normal_anim(orig.anim_extra[3]);
                let (n1, _) = unpack_normal_anim(rt.anim_extra[3]);
                let d = n0.normalize_or_zero().dot(n1.normalize_or_zero());
                if d < 0.90 {
                    flipped += 1;
                }
            }
            assert_eq!(
                flipped, 0,
                "{label} had {flipped}/{} flipped/mismatched normals after roundtrip",
                wb.splats.len()
            );
        }
    }

    #[test]
    fn external_unoriented_spz_consistency_and_flatness_denoising() {
        // Build a synthetic external sphere cloud where 50% of flat discs have inverted normals
        // and ~15% are near-spherical noisy blobs.
        let mut splats = Vec::new();
        let mut scales = Vec::new();
        let mut true_normals = Vec::new();
        let n_lat = 12usize;
        let n_lon = 24usize;
        let mut idx = 0usize;
        for ia in 1..n_lat {
            let theta = std::f32::consts::PI * (ia as f32) / (n_lat as f32);
            for io in 0..n_lon {
                let phi = 2.0 * std::f32::consts::PI * (io as f32) / (n_lon as f32);
                let dir = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin())
                    .normalize();
                let pos = dir * 1.0;
                let (t1, t2) = engine_splat::types::tangent_basis(dir);
                let is_noisy_sphere = idx % 7 == 0;
                let (sc, n_init) = if is_noisy_sphere {
                    // Near-spherical splat (`flatness ≈ 0.05`) with completely bogus tangent normal
                    (Vec3::new(0.10, 0.098, 0.095), t1)
                } else {
                    // Flat disc with 50% random 180-deg flip
                    let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
                    (Vec3::new(0.11, 0.10, 0.015), dir * sign)
                };
                let cov = engine_splat::types::covariance_from_basis(t1, t2, dir, sc.x, sc.y, sc.z);
                splats.push(SplatGpu::new(
                    pos,
                    0.95,
                    cov,
                    [200, 200, 200],
                    0,
                    1,
                    FootprintShape::SoftGaussian,
                    0,
                    n_init,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                scales.push(sc);
                true_normals.push(dir);
                idx += 1;
            }
        }

        crate::codecs::normal_orient::orient_and_denoise_inferred_normals(&mut splats, &scales);

        let mut aligned = 0usize;
        for (sp, &n_true) in splats.iter().zip(true_normals.iter()) {
            let (n_fix, _) = unpack_normal_anim(sp.anim_extra[3]);
            if n_fix.normalize_or_zero().dot(n_true) > 0.75 {
                aligned += 1;
            }
        }
        let ratio = aligned as f32 / splats.len() as f32;
        assert!(
            ratio >= 0.95,
            "Expected >=95% outward-oriented denoised normals, got {:.1}% ({aligned}/{})",
            ratio * 100.0,
            splats.len()
        );
    }

    #[test]
    fn dirty_mesh_fix_winding_recompute_normals_and_ignore_normal_map() {
        let mut prim = build_closed_unit_cube_primitive();
        // Corrupt half the triangles' winding and invert vertex normals!
        let tri_count = prim.indices.len() / 3;
        for t in (0..tri_count).step_by(2) {
            prim.indices.swap(t * 3 + 1, t * 3 + 2);
        }
        for n in &mut prim.normals {
            *n = -*n;
        }
        // Attach an adversarial normal map that tilts strongly along +X
        let ntex = crate::codecs::mesh_to_splats::TextureBinding {
            image: std::sync::Arc::new(crate::codecs::mesh_to_splats::TextureImage {
                width: 2,
                height: 2,
                rgba: vec![255, 128, 128, 255].repeat(4),
            }),
            wrap_s: crate::codecs::mesh_to_splats::TextureWrap::Repeat,
            wrap_t: crate::codecs::mesh_to_splats::TextureWrap::Repeat,
            transform: Default::default(),
        };
        prim.normal_texture = Some(ntex);
        prim.normal_scale = 1.0;

        let mut opts = AssetImportOptions::default();
        opts.res = Some(0.12);
        opts.max_splats = 2000;
        opts.stylize_pixel = false;
        opts.bake_double_sided = false;
        opts.fix_winding = true;
        opts.recompute_normals = true;
        opts.ignore_normal_map = true;

        let wb = crate::codecs::mesh_to_splats::bake_mesh_primitives_with_materials(
            "DirtyCube",
            &[prim],
            &opts,
            None,
        )
        .unwrap();
        assert!(
            wb.import_warnings.iter().any(|w| w.contains("fix-winding")),
            "Expected fix-winding diagnostic warning, got {:?}",
            wb.import_warnings
        );
        // Every splat on the cube must point outward (`pos.dot(normal) > 0.2`)!
        let outward = wb
            .splats
            .iter()
            .filter(|s| {
                let (n, _) = unpack_normal_anim(s.anim_extra[3]);
                s.position().dot(n.normalize_or_zero()) > 0.2
            })
            .count();
        assert_eq!(
            outward,
            wb.splats.len(),
            "Expected 100% outward splats after fix_winding + recompute_normals + ignore_normal_map"
        );
    }

    #[test]
    fn export_lossiness_warnings_glb_to_spz_vs_spxg2() {
        let mut wb = WorldBuffer::from_splats("Mech", Vec::new());
        wb.materials.push(engine_splat::types::MaterialGpu::default());
        let spz_w = export_lossiness_warnings(Some(AssetFormat::Glb), &wb, AssetFormat::Spz);
        assert!(
            !spz_w.is_empty() && spz_w[0].contains("spxg2") && spz_w[0].contains("PBR material"),
            "Expected friendly GLB->SPZ lossiness warning, got {:?}",
            spz_w
        );
        let spxg2_w = export_lossiness_warnings(Some(AssetFormat::Glb), &wb, AssetFormat::SpxgV2);
        assert!(spxg2_w.is_empty(), "SPXG v2 must emit no lossiness warning");
    }
}
