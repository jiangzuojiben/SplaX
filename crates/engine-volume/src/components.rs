//! First-class Smolder Volumetric Effect ECS component (`VolumeComp`) and source definitions.
//! Hosted in `engine-volume` (L1) and registered into `engine-ecs` via `VolumePlugin` in `engine-scene`
//! so `engine-ecs` remains strictly L1 (`Fan-Out = 1`: ONLY `engine-core`).

use crate::baker::VolumePresetKind;
pub use engine_core::render_settings::VolumeStylizeMode;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Analytical shape primitive used by `VolumeSourceKind::Procedural`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VolumeProceduralShape {
    #[default]
    Sphere = 0,
    Box = 1,
    Cylinder = 2,
    Plume = 3,
}

impl VolumeProceduralShape {
    pub const ALL: [VolumeProceduralShape; 4] = [
        VolumeProceduralShape::Sphere,
        VolumeProceduralShape::Box,
        VolumeProceduralShape::Cylinder,
        VolumeProceduralShape::Plume,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Sphere => "Sphere",
            Self::Box => "Box",
            Self::Cylinder => "Cylinder",
            Self::Plume => "Rising Plume",
        }
    }
}

fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}
fn default_fbm_octaves() -> u32 {
    3
}
fn default_fbm_scale() -> f32 {
    3.5
}
fn default_edge_softness() -> f32 {
    0.22
}
fn default_scroll_vel() -> [f32; 3] {
    [0.0, -0.45, 0.0]
}
fn default_vol_fps() -> f32 {
    12.0
}
fn default_sim_grid_res() -> u32 {
    32
}
fn default_buoyancy() -> f32 {
    2.4
}
fn default_vorticity() -> f32 {
    1.8
}
fn default_dissipation() -> f32 {
    0.96
}
fn default_emitter_radius() -> f32 {
    0.22
}
fn default_mpm_splat_radius() -> f32 {
    0.28
}
fn default_vol_albedo() -> [f32; 3] {
    [0.86, 0.88, 0.92]
}
fn default_vol_density() -> f32 {
    2.2
}
fn default_phase_fwd() -> f32 {
    0.55
}
fn default_phase_back() -> f32 {
    -0.20
}
fn default_phase_blend() -> f32 {
    0.72
}
fn default_multi_scatter() -> f32 {
    0.45
}
fn default_band_flow_speeds() -> [f32; 4] {
    [0.2, 0.35, 0.5, 0.65]
}
fn default_band_softness() -> f32 {
    0.35
}

/// Data source driving a `VolumeComp` entity (Smolder unified 3-tier volume model).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum VolumeSourceKind {
    /// Zero-asset analytical SDF + animated 3D FBM noise (instant editor drag-and-drop).
    Procedural {
        #[serde(default)]
        shape: VolumeProceduralShape,
        #[serde(default = "default_fbm_octaves")]
        fbm_octaves: u32,
        #[serde(default = "default_fbm_scale")]
        fbm_scale: f32,
        #[serde(default = "default_scroll_vel")]
        scroll_vel: [f32; 3],
        #[serde(default = "default_edge_softness")]
        edge_softness: f32,
    },
    /// Smolder single-level sparse brick `.cvol` asset (external URI or built-in procedural preset cache).
    SparseAsset {
        /// Optional external `.cvol` path relative to workspace; if empty, uses cached `preset`.
        #[serde(default)]
        uri: String,
        #[serde(default)]
        preset: VolumePresetKind,
        #[serde(default = "default_sim_grid_res")]
        bake_res: u32,
        #[serde(default = "default_vol_fps")]
        frame_rate: f32,
        #[serde(default = "default_true")]
        looping: bool,
        #[serde(default)]
        playback_time: f32,
    },
    /// Real-time GPU 3D Eulerian smoke/fire fluid simulation slot (coupled with ForceFieldComp & colliders).
    FluidSim {
        #[serde(default = "default_sim_grid_res")]
        grid_res: u32,
        #[serde(default = "default_buoyancy")]
        buoyancy: f32,
        #[serde(default = "default_vorticity")]
        vorticity: f32,
        #[serde(default = "default_dissipation")]
        dissipation: f32,
        #[serde(default)]
        fuel_rate: f32,
        #[serde(default = "default_emitter_radius")]
        emitter_radius: f32,
    },
    /// Real-time MLS-MPM live particle density/temperature splatting into a `DynamicVolumePool` slot.
    MpmInject {
        /// Optional entity tag filter (empty = inject all MPM particles inside volume bounds).
        #[serde(default)]
        source_tag: String,
        #[serde(default = "default_mpm_splat_radius")]
        splat_radius: f32,
        #[serde(default = "default_one")]
        inject_density: f32,
    },
}

impl Default for VolumeSourceKind {
    fn default() -> Self {
        Self::Procedural {
            shape: VolumeProceduralShape::Sphere,
            fbm_octaves: default_fbm_octaves(),
            fbm_scale: default_fbm_scale(),
            scroll_vel: default_scroll_vel(),
            edge_softness: default_edge_softness(),
        }
    }
}

/// First-class Smolder Volumetric Effect component (smoke, fire, explosions, clouds, mist, portals).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VolumeComp {
    #[serde(default)]
    pub source: VolumeSourceKind,
    /// Linear RGB scattering albedo.
    #[serde(default = "default_vol_albedo")]
    pub albedo: [f32; 3],
    /// Extinction / density multiplier (world-unit optical depth scale).
    #[serde(default = "default_vol_density")]
    pub density_scale: f32,
    /// Absorption fraction multiplier (`1.0` = neutral, `> 1.0` = darker soot).
    #[serde(default = "default_one")]
    pub absorption_scale: f32,
    /// Linear RGB volumetric self-emission tint (toxic glow, magic mist).
    #[serde(default)]
    pub emissive_color: [f32; 3],
    /// Self-emission intensity multiplier (drives Phase 4 FFT Convolution HDR Bloom).
    #[serde(default)]
    pub emissive_intensity: f32,
    /// Peak physical blackbody temperature in Kelvin (e.g. `2600.0` for campfire, `4200.0` for explosion).
    #[serde(default)]
    pub blackbody_temp_k: f32,
    /// Multiplier for blackbody thermal emission (`0.0` disables thermal flame emission).
    #[serde(default)]
    pub blackbody_intensity: f32,
    /// Forward Henyey-Greenstein lobe `g` in `[-0.9, 0.9]` (positive = cloud silver-lining).
    #[serde(default = "default_phase_fwd")]
    pub phase_g_forward: f32,
    /// Backward Henyey-Greenstein lobe `g` in `[-0.9, 0.9]` (negative = dense smoke backscatter).
    #[serde(default = "default_phase_back")]
    pub phase_g_back: f32,
    /// Weight of forward lobe vs backward lobe in `[0, 1]`.
    #[serde(default = "default_phase_blend")]
    pub phase_lobe_blend: f32,
    /// Multi-scattering octave energy preservation `[0, 1]` (prevents over-darkening in clouds/smoke).
    #[serde(default = "default_multi_scatter")]
    pub multi_scatter_strength: f32,
    /// Whether this volume casts 4-Moment MBOIT volumetric shadows onto itself and 3DGS surfaces.
    #[serde(default = "default_true")]
    pub cast_volumetric_shadow: bool,
    /// Whether this volume receives shadows from scene geometry & other volumes.
    #[serde(default = "default_true")]
    pub receive_shadows: bool,
    /// Per-volume pixel-art / HD-2D stylization override.
    #[serde(default)]
    pub stylize_mode: VolumeStylizeMode,
    /// Optional iridescent multi-band cloud stops (`[r, g, b, weight]` linear RGB, up to 4). Empty = standard single-albedo volume.
    #[serde(default)]
    pub band_palette: Vec<[f32; 4]>,
    /// Independent horizontal flow speeds for up to 4 cloud bands.
    #[serde(default = "default_band_flow_speeds")]
    pub band_flow_speeds: [f32; 4],
    /// Vertical softness blending between adjacent iridescent cloud bands (`0.05..=1.0`).
    #[serde(default = "default_band_softness")]
    pub band_softness: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl Default for VolumeComp {
    fn default() -> Self {
        Self {
            source: VolumeSourceKind::default(),
            albedo: default_vol_albedo(),
            density_scale: default_vol_density(),
            absorption_scale: 1.0,
            emissive_color: [0.0; 3],
            emissive_intensity: 0.0,
            blackbody_temp_k: 0.0,
            blackbody_intensity: 0.0,
            phase_g_forward: default_phase_fwd(),
            phase_g_back: default_phase_back(),
            phase_lobe_blend: default_phase_blend(),
            multi_scatter_strength: default_multi_scatter(),
            cast_volumetric_shadow: true,
            receive_shadows: true,
            stylize_mode: VolumeStylizeMode::SceneDefault,
            band_palette: Vec::new(),
            band_flow_speeds: default_band_flow_speeds(),
            band_softness: default_band_softness(),
            enabled: true,
        }
    }
}

impl VolumeComp {
    pub fn smoke_preset() -> Self {
        Self {
            source: VolumeSourceKind::SparseAsset {
                uri: String::new(),
                preset: VolumePresetKind::SmokePlume,
                bake_res: 32,
                frame_rate: 12.0,
                looping: true,
                playback_time: 0.0,
            },
            albedo: [0.78, 0.80, 0.84],
            density_scale: 2.8,
            absorption_scale: 1.15,
            phase_g_forward: 0.45,
            phase_g_back: -0.25,
            phase_lobe_blend: 0.65,
            ..Default::default()
        }
    }

    pub fn fire_preset() -> Self {
        Self {
            source: VolumeSourceKind::SparseAsset {
                uri: String::new(),
                preset: VolumePresetKind::ExplosionFireball,
                bake_res: 32,
                frame_rate: 14.0,
                looping: true,
                playback_time: 0.0,
            },
            albedo: [0.32, 0.28, 0.26],
            density_scale: 3.2,
            absorption_scale: 1.4,
            blackbody_temp_k: 3100.0,
            blackbody_intensity: 2.6,
            phase_g_forward: 0.40,
            phase_g_back: -0.15,
            phase_lobe_blend: 0.70,
            ..Default::default()
        }
    }

    pub fn cloud_preset() -> Self {
        Self {
            source: VolumeSourceKind::SparseAsset {
                uri: String::new(),
                preset: VolumePresetKind::CumulusCloud,
                bake_res: 32,
                frame_rate: 8.0,
                looping: true,
                playback_time: 0.0,
            },
            albedo: [0.96, 0.97, 1.0],
            density_scale: 2.4,
            absorption_scale: 0.85,
            phase_g_forward: 0.72,
            phase_g_back: -0.22,
            phase_lobe_blend: 0.78,
            multi_scatter_strength: 0.68,
            ..Default::default()
        }
    }

    pub fn fluid_sim_preset() -> Self {
        Self {
            source: VolumeSourceKind::FluidSim {
                grid_res: 32,
                buoyancy: 2.6,
                vorticity: 2.0,
                dissipation: 0.97,
                fuel_rate: 0.8,
                emitter_radius: 0.22,
            },
            albedo: [0.76, 0.78, 0.84],
            density_scale: 3.0,
            absorption_scale: 1.1,
            blackbody_temp_k: 2600.0,
            blackbody_intensity: 1.8,
            ..Default::default()
        }
    }
}

/// Evaluate smooth analytical CPU density in `[0, 1]` inside a volume's local `[-0.5, 0.5]^3` OBB.
pub fn eval_volume_local_density_cpu(vc: &VolumeComp, lp: glam::Vec3) -> f32 {
    if lp.x.abs() > 0.5 || lp.y.abs() > 0.5 || lp.z.abs() > 0.5 {
        return 0.0;
    }
    match &vc.source {
        VolumeSourceKind::Procedural {
            shape,
            edge_softness,
            ..
        } => {
            let soft = edge_softness.clamp(0.02, 0.48);
            let sdf = match shape {
                VolumeProceduralShape::Sphere => lp.length() - 0.46,
                VolumeProceduralShape::Box => {
                    let q = lp.abs() - glam::Vec3::splat(0.45);
                    q.max(glam::Vec3::ZERO).length() + q.max_element().min(0.0)
                }
                VolumeProceduralShape::Cylinder => {
                    let r = glam::Vec2::new(lp.x, lp.z).length() - 0.44;
                    let y = lp.y.abs() - 0.46;
                    r.max(y)
                }
                VolumeProceduralShape::Plume => {
                    let h = (lp.y + 0.5).clamp(0.0, 1.0);
                    let r_max = 0.46 * (1.0 - 0.72 * h);
                    glam::Vec2::new(lp.x, lp.z).length() - r_max
                }
            };
            let t = ((-sdf) / soft).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        VolumeSourceKind::SparseAsset { .. }
        | VolumeSourceKind::FluidSim { .. }
        | VolumeSourceKind::MpmInject { .. } => {
            let r = (lp.length() / 0.48).clamp(0.0, 1.0);
            let falloff = 1.0 - r * r;
            falloff * falloff
        }
    }
}

/// Sample total volumetric density at `world_pos` across a list of `(Id, ModelMatrix, VolumeComp)`.
pub fn sample_volumes_density_cpu<Id: Copy>(
    vols: &[(Id, glam::Mat4, VolumeComp)],
    world_pos: glam::Vec3,
) -> f32 {
    let mut total = 0.0f32;
    for (_, model, vc) in vols {
        if !vc.enabled || vc.density_scale <= 1e-5 || model.determinant().abs() <= 1e-8 {
            continue;
        }
        let lp = model.inverse().transform_point3(world_pos);
        total += eval_volume_local_density_cpu(vc, lp) * vc.density_scale;
    }
    total
}

/// Integrate Beer-Lambert transmittance `T = exp(-tau)` along segment `from -> to` across active volumes.
pub fn raycast_volumes_transmittance_cpu<Id: Copy>(
    vols: &[(Id, glam::Mat4, VolumeComp)],
    from: glam::Vec3,
    to: glam::Vec3,
) -> (f32, f32, Option<Id>) {
    let delta = to - from;
    let seg_len = delta.length();
    if seg_len <= 1e-5 {
        return (1.0, 0.0, None);
    }
    let rd = delta / seg_len;
    let mut total_tau = 0.0f32;
    let mut max_tau = 0.0f32;
    let mut hit_entity = None;

    for (eid, model, vc) in vols {
        if !vc.enabled || vc.density_scale <= 1e-5 || model.determinant().abs() <= 1e-8 {
            continue;
        }
        let inv = model.inverse();
        let l_ro = inv.transform_point3(from);
        let l_rd = inv.transform_vector3(rd);

        let safe = glam::Vec3::new(
            if l_rd.x.abs() < 1e-7 { 1e-7 } else { l_rd.x },
            if l_rd.y.abs() < 1e-7 { 1e-7 } else { l_rd.y },
            if l_rd.z.abs() < 1e-7 { 1e-7 } else { l_rd.z },
        );
        let inv_rd = glam::Vec3::ONE / safe;
        let t0 = (glam::Vec3::splat(-0.5) - l_ro) * inv_rd;
        let t1 = (glam::Vec3::splat(0.5) - l_ro) * inv_rd;
        let tmin = t0.min(t1).max_element().max(0.0);
        let tmax = t0.max(t1).min_element().min(seg_len);
        if tmax <= tmin + 1e-4 {
            continue;
        }
        let steps = 24usize;
        let dt = (tmax - tmin) / (steps as f32);
        let sigma_mul = vc.density_scale * vc.absorption_scale.max(0.2);
        let mut tau = 0.0f32;
        for s in 0..steps {
            let t = tmin + (s as f32 + 0.5) * dt;
            let lp = l_ro + l_rd * t;
            tau += eval_volume_local_density_cpu(vc, lp) * sigma_mul * dt;
        }
        if tau > 1e-4 {
            total_tau += tau;
            if tau > max_tau {
                max_tau = tau;
                hit_entity = Some(*eid);
            }
        }
    }

    ((-total_tau).exp().clamp(0.0, 1.0), total_tau, hit_entity)
}
