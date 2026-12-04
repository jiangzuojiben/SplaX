//! CodeClaw Smolder-inspired Volumetric Asset Format, Sparse Brick Compiler,
//! Procedural Volume Baker, and CPU Ray/Density Query Engine.

pub mod baker;
pub mod brick;
pub mod components;
pub mod format;
pub mod gaussian_cloud;
pub mod query;

pub use baker::{VolumeBakeConfig, VolumePresetKind, bake_preset_volume, import_dense_json_volume};
pub use brick::{DenseVolumeGrid, SparseVolumeFrame, compile_dense_to_sparse_frame};
pub use components::{
    VolumeComp, VolumeProceduralShape, VolumeSourceKind, VolumeStylizeMode,
    eval_volume_local_density_cpu, raycast_volumes_transmittance_cpu, sample_volumes_density_cpu,
};
pub use format::{
    BRICK_DATA_U32S_4BIT, BRICK_LOGICAL_DIM, BRICK_PADDED_DIM, BRICK_VOXELS_PADDED, BrickMetaGpu,
    CVOL_MAGIC, CVOL_VERSION, EMPTY_BRICK_INDEX, VolumeAsset, VolumeMipLevel,
};
pub use gaussian_cloud::{
    GaussianFitReport, bake_gaussian_cloud_preset, export_gaussians_to_dot_splat,
    export_gaussians_to_raw_bin, fit_cvol_to_gaussians,
};
pub use query::{
    VolumeEvalParams, VolumeRayHit, eval_blackbody_rgb, eval_dual_lobe_hg, fbm3_animated,
    raycast_aabb, sample_procedural_density, sample_procedural_temp,
};
