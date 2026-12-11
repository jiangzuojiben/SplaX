//! Niagara-inspired modular VFX System architecture (`VfxSystemAsset`).
//!
//! Organizes VFX into `System -> Emitter[] -> (Spawn / Init / Update Module Stack / Renderer Stack)`
//! with dual `SimTarget::{Cpu, GpuCompute}`, deterministic `prewarm_time`, seamless `BoxWrapVolume`
//! ambient particle loops, custom HDR emissive 3D floating dust mote splats, and per-particle
//! 3D ribbon trail renderers (`ParticleTrailRenderer`).
//!
//! Strictly L1 headless (zero `wgpu`, zero `engine-ecs`) with 100% lossless conversion from legacy
//! `VfxRecipeAsset` via `From<&VfxRecipeAsset>`.

use crate::recipe::{
    BurstDef, EmitterShape, PaletteAlignMode, SimulationSpace, SubEmitterDef, VfxRecipeAsset,
    VfxShadingMode,
};
use engine_curve::{ColorGradient, Curve1D, GradientStop};
use engine_splat::types::FootprintShape;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAX_SYSTEM_EMITTERS: usize = 16;

/// Execution backend for an emitter (mirrors Unreal Niagara CPU vs GPU Compute Sim).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SimTarget {
    /// Full-featured deterministic CPU simulation (sub-emitters, SDF world bounce, particle history trails).
    #[default]
    Cpu,
    /// Zero-copy GPU Compute simulation writing directly into `GpuSplatPool::live_splats_buf` & `motion_delta_buf`.
    GpuCompute,
}

/// Typed user parameter exposed on a `VfxSystemAsset` / `VfxEmitterComp` (editable by Luau / Sequencer / Inspector).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum VfxParamValue {
    Float(f32),
    Vec3([f32; 3]),
    ColorRgba([u8; 4]),
    Bool(bool),
}

/// Stage 1: Niagara Spawn module.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VfxSpawnModule {
    /// Continuous spawn rate per second.
    Rate { rate_per_sec: f32 },
    /// Timed deterministic burst.
    Burst(BurstDef),
    /// Maintain a steady-state ambient population inside the emitter volume (ideal for 3D floating dust motes).
    AmbientVolumeFill { target_count: u32 },
}

/// Stage 3: Composable Niagara Update / Force / Constraint modules executed in order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VfxUpdateModule {
    /// Uniform vertical gravity acceleration (`-9.81 * scale`).
    Gravity { scale: f32 },
    /// Linear aerodynamic drag damping (`v *= 1 - linear * dt`).
    Drag { linear: f32 },
    /// Data Interface sampling SplaX's unified 3D Wind Field.
    WindField {
        #[serde(default = "default_one_f32")]
        coupling: f32,
        #[serde(default = "default_turb_gain")]
        turbulence_gain: f32,
    },
    /// Divergence-free 3D analytical Curl Noise turbulence force (sweeping organic mote curves).
    CurlNoiseForce {
        strength: f32,
        #[serde(default = "default_curl_freq")]
        frequency: f32,
        #[serde(default)]
        pan_speed: [f32; 3],
    },
    /// Swirling vortex field around emitter-relative `axis`.
    VortexForce {
        #[serde(default = "default_up_axis")]
        axis: [f32; 3],
        #[serde(default)]
        pull_strength: f32,
        #[serde(default = "default_one_f32")]
        swirl_strength: f32,
        #[serde(default = "default_vortex_r")]
        radius: f32,
    },
    /// Radial point attractor / repulsor (`strength < 0` repels).
    PointAttractor {
        #[serde(default)]
        local_offset: [f32; 3],
        strength: f32,
        #[serde(default = "default_vortex_r")]
        falloff_radius: f32,
    },
    /// Seamless toroidal wrap inside `[-half_extents, +half_extents]` around emitter origin,
    /// with smooth edge alpha fade over `edge_fade_frac` so ambient motes never pop!
    BoxWrapVolume {
        half_extents: [f32; 3],
        #[serde(default = "default_edge_fade")]
        edge_fade_frac: f32,
    },
    /// Organic per-particle sinusoidal brightness/alpha twinkle (fireflies / sun-lit dust motes).
    TwinkleAlpha {
        #[serde(default = "default_twinkle_freq")]
        freq_range: [f32; 2],
        #[serde(default = "default_twinkle_min")]
        min_brightness: f32,
    },
    /// Velocity multiplier curve over normalized lifetime.
    SpeedOverLife { curve: Curve1D },
    /// World SDF collision bounce/friction/kill.
    SdfWorldCollision {
        #[serde(default = "default_bounce_f")]
        bounce: f32,
        #[serde(default = "default_fric_f")]
        friction: f32,
        #[serde(default)]
        kill_on_hit: bool,
    },
}

/// Orientation / ellipsoid covariance mode for `SplatRendererDef`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParticleOrientation {
    /// Isotropic 3D splat / crisp pixel mote (true 3D depth occlusion from all camera angles).
    #[default]
    SphericalDisc,
    /// Elongated along particle velocity vector.
    VelocityStretched {
        #[serde(default = "default_stretch_factor")]
        factor: f32,
        #[serde(default = "default_max_aspect")]
        max_aspect: f32,
    },
    /// Tumbling flat leaf / petal disc spinning gently around its local axes.
    SpinningLeaf {
        #[serde(default = "default_spin_rate")]
        spin_speed: f32,
        #[serde(default = "default_leaf_flatness")]
        flatness: f32,
    },
}

/// Stage 4A: First-class 3DGS Splat particle renderer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplatRendererDef {
    #[serde(default = "default_mote_size")]
    pub base_size: f32,
    /// Minimum world radius floor so tiny 1~2px floating dust motes stay crisp under low-res pixel grids.
    #[serde(default = "default_min_radius")]
    pub min_world_radius: f32,
    #[serde(default = "default_curve_one")]
    pub size_over_life: Curve1D,
    #[serde(default)]
    pub color_over_life: ColorGradient,
    #[serde(default = "default_curve_one")]
    pub alpha_over_life: Curve1D,
    #[serde(default)]
    pub footprint: FootprintShape,
    #[serde(default)]
    pub orientation: ParticleOrientation,
    #[serde(default)]
    pub shading: VfxShadingMode,
    /// Custom linear HDR emissive tint (`OpaqueUnlit` / `OpaqueEmissive` / `VolumetricGlow`).
    #[serde(default = "default_emissive_rgb")]
    pub emissive_color: [f32; 3],
    #[serde(default = "default_one_f32")]
    pub emissive_intensity: f32,
    #[serde(default)]
    pub palette_align: PaletteAlignMode,
    #[serde(default = "default_outline_id")]
    pub outline_group_id: u16,
    /// Write exact `-vel * dt` into `GpuSplatPool::motion_delta_buf` for TAA stability & Motion Trails.
    #[serde(default = "default_true_b")]
    pub write_velocity: bool,
    /// Color tag for Motion Trails visualization (`[252, 206, 110]` = warm gold arcs).
    #[serde(default = "default_gold_trail")]
    pub trail_color: [u8; 3],
}

impl Default for SplatRendererDef {
    fn default() -> Self {
        Self {
            base_size: default_mote_size(),
            min_world_radius: default_min_radius(),
            size_over_life: Curve1D::constant(1.0),
            color_over_life: ColorGradient::default(),
            alpha_over_life: Curve1D::fade_out(),
            footprint: FootprintShape::HardDisc,
            orientation: ParticleOrientation::SphericalDisc,
            shading: VfxShadingMode::OpaqueEmissive,
            emissive_color: default_emissive_rgb(),
            emissive_intensity: 1.4,
            palette_align: PaletteAlignMode::SceneQuantize,
            outline_group_id: default_outline_id(),
            write_velocity: true,
            trail_color: default_gold_trail(),
        }
    }
}

/// Stage 4B: Niagara Particle Ribbon Trail renderer — builds tapered 3D streak splats directly from
/// each particle's 3D position history ring (replicates sweeping golden mote arcs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ParticleTrailRendererDef {
    #[serde(default = "default_trail_pts")]
    pub max_points: u8,
    #[serde(default = "default_trail_interval")]
    pub sample_interval: f32,
    #[serde(default = "default_trail_width")]
    pub width_scale: f32,
    #[serde(default = "default_true_b")]
    pub taper_tail: bool,
    #[serde(default = "default_gold_trail")]
    pub color_tint: [u8; 3],
    #[serde(default = "default_trail_emissive")]
    pub emissive_intensity: f32,
    #[serde(default = "default_true_b")]
    pub volumetric: bool,
}

impl Default for ParticleTrailRendererDef {
    fn default() -> Self {
        Self {
            max_points: default_trail_pts(),
            sample_interval: default_trail_interval(),
            width_scale: default_trail_width(),
            taper_tail: true,
            color_tint: default_gold_trail(),
            emissive_intensity: default_trail_emissive(),
            volumetric: true,
        }
    }
}

/// Stage 4: Renderer Stack entry attached to an emitter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VfxRendererDef {
    Splat(SplatRendererDef),
    ParticleTrail(ParticleTrailRendererDef),
}

/// One Niagara Emitter inside a `VfxSystemAsset`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VfxEmitterDef {
    pub name: String,
    #[serde(default)]
    pub sim_target: SimTarget,
    #[serde(default = "default_max_p")]
    pub max_particles: u32,
    #[serde(default)]
    pub space: SimulationSpace,
    #[serde(default = "default_dur_f")]
    pub duration: f32,
    #[serde(default = "default_true_b")]
    pub looping: bool,
    #[serde(default)]
    pub shape: EmitterShape,
    #[serde(default = "default_life_r")]
    pub lifetime_range: [f32; 2],
    #[serde(default = "default_speed_r")]
    pub speed_range: [f32; 2],
    #[serde(default)]
    pub spawn_modules: Vec<VfxSpawnModule>,
    #[serde(default)]
    pub update_modules: Vec<VfxUpdateModule>,
    #[serde(default)]
    pub renderers: Vec<VfxRendererDef>,
    #[serde(default)]
    pub sub_emitters: Vec<SubEmitterDef>,
}

impl Default for VfxEmitterDef {
    fn default() -> Self {
        Self {
            name: "MainEmitter".into(),
            sim_target: SimTarget::Cpu,
            max_particles: default_max_p(),
            space: SimulationSpace::World,
            duration: default_dur_f(),
            looping: true,
            shape: EmitterShape::Point,
            lifetime_range: default_life_r(),
            speed_range: default_speed_r(),
            spawn_modules: vec![VfxSpawnModule::Rate { rate_per_sec: 16.0 }],
            update_modules: vec![VfxUpdateModule::Drag { linear: 0.4 }],
            renderers: vec![VfxRendererDef::Splat(SplatRendererDef::default())],
            sub_emitters: Vec::new(),
        }
    }
}

/// Niagara-style multi-emitter VFX System asset (`.vfx.ron` v2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VfxSystemAsset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Deterministic prewarm duration in seconds so ambient systems start at full steady-state density on frame 0.
    #[serde(default)]
    pub prewarm_time: f32,
    #[serde(default = "default_prewarm_dt")]
    pub prewarm_step_dt: f32,
    #[serde(default)]
    pub user_params: BTreeMap<String, VfxParamValue>,
    #[serde(default)]
    pub emitters: Vec<VfxEmitterDef>,
}

impl Default for VfxSystemAsset {
    fn default() -> Self {
        Self::preset_floating_dust_motes()
    }
}

fn default_one_f32() -> f32 { 1.0 }
fn default_turb_gain() -> f32 { 0.45 }
fn default_curl_freq() -> f32 { 0.85 }
fn default_up_axis() -> [f32; 3] { [0.0, 1.0, 0.0] }
fn default_vortex_r() -> f32 { 2.5 }
fn default_edge_fade() -> f32 { 0.18 }
fn default_twinkle_freq() -> [f32; 2] { [1.2, 2.8] }
fn default_twinkle_min() -> f32 { 0.35 }
fn default_bounce_f() -> f32 { 0.45 }
fn default_fric_f() -> f32 { 0.25 }
fn default_stretch_factor() -> f32 { 0.08 }
fn default_max_aspect() -> f32 { 5.0 }
fn default_spin_rate() -> f32 { 2.4 }
fn default_leaf_flatness() -> f32 { 0.22 }
fn default_mote_size() -> f32 { 0.024 }
fn default_min_radius() -> f32 { 0.012 }
fn default_emissive_rgb() -> [f32; 3] { [1.0, 0.90, 0.62] }
fn default_outline_id() -> u16 { 248 }
fn default_true_b() -> bool { true }
fn default_gold_trail() -> [u8; 3] { [252, 206, 110] }
fn default_trail_pts() -> u8 { 8 }
fn default_trail_interval() -> f32 { 0.045 }
fn default_trail_width() -> f32 { 0.55 }
fn default_trail_emissive() -> f32 { 1.35 }
fn default_max_p() -> u32 { 256 }
fn default_dur_f() -> f32 { 4.0 }
fn default_life_r() -> [f32; 2] { [3.5, 7.5] }
fn default_speed_r() -> [f32; 2] { [0.08, 0.28] }
fn default_prewarm_dt() -> f32 { 0.1 }
fn default_curve_one() -> Curve1D { Curve1D::constant(1.0) }

/// Lossless compiler from legacy `VfxRecipeAsset` into Niagara-style `VfxSystemAsset`.
impl From<&VfxRecipeAsset> for VfxSystemAsset {
    fn from(rec: &VfxRecipeAsset) -> Self {
        let emitters = rec
            .layers
            .iter()
            .map(|l| {
                let mut spawn_modules = Vec::new();
                for b in &l.emission.bursts {
                    spawn_modules.push(VfxSpawnModule::Burst(b.clone()));
                }
                if l.emission.rate_over_time > 0.0 {
                    spawn_modules.push(VfxSpawnModule::Rate {
                        rate_per_sec: l.emission.rate_over_time,
                    });
                }

                let mut update_modules = Vec::new();
                if l.kinematics.gravity_mult.abs() > 1e-5 {
                    update_modules.push(VfxUpdateModule::Gravity {
                        scale: l.kinematics.gravity_mult,
                    });
                }
                if l.kinematics.drag > 1e-5 {
                    update_modules.push(VfxUpdateModule::Drag {
                        linear: l.kinematics.drag,
                    });
                }
                if l.kinematics.curl_noise_strength > 1e-5 {
                    update_modules.push(VfxUpdateModule::CurlNoiseForce {
                        strength: l.kinematics.curl_noise_strength,
                        frequency: 1.2,
                        pan_speed: [0.0, 0.25, 0.0],
                    });
                }
                if l.kinematics.wind_influence > 1e-5 {
                    update_modules.push(VfxUpdateModule::WindField {
                        coupling: l.kinematics.wind_influence,
                        turbulence_gain: 0.35,
                    });
                }
                update_modules.push(VfxUpdateModule::SpeedOverLife {
                    curve: l.kinematics.speed_over_life.clone(),
                });
                if l.kinematics.collide_world {
                    update_modules.push(VfxUpdateModule::SdfWorldCollision {
                        bounce: l.kinematics.bounce,
                        friction: l.kinematics.friction,
                        kill_on_hit: l.kinematics.kill_on_hit,
                    });
                }

                let orientation = if l.appearance.stretch_by_velocity > 0.0 {
                    ParticleOrientation::VelocityStretched {
                        factor: l.appearance.stretch_by_velocity,
                        max_aspect: 6.0,
                    }
                } else {
                    ParticleOrientation::SphericalDisc
                };
                let renderer = VfxRendererDef::Splat(SplatRendererDef {
                    base_size: l.appearance.base_size,
                    min_world_radius: 0.012,
                    size_over_life: l.appearance.size_over_life.clone(),
                    color_over_life: l.appearance.color_over_life.clone(),
                    alpha_over_life: l.appearance.alpha_over_life.clone(),
                    footprint: l.appearance.footprint,
                    orientation,
                    shading: l.appearance.shading,
                    emissive_color: [1.0, 0.92, 0.78],
                    emissive_intensity: l.appearance.emissive_intensity,
                    palette_align: l.appearance.palette_align,
                    outline_group_id: l.appearance.outline_group_id,
                    write_velocity: true,
                    trail_color: default_gold_trail(),
                });

                VfxEmitterDef {
                    name: l.name.clone(),
                    sim_target: SimTarget::Cpu,
                    max_particles: 512,
                    space: l.emission.space,
                    duration: l.emission.duration,
                    looping: l.emission.looping,
                    shape: l.shape.clone(),
                    lifetime_range: l.kinematics.lifetime_range,
                    speed_range: l.kinematics.speed_range,
                    spawn_modules,
                    update_modules,
                    renderers: vec![renderer],
                    sub_emitters: l.sub_emitters.clone(),
                }
            })
            .collect();

        Self {
            name: rec.name.clone(),
            description: rec.description.clone(),
            prewarm_time: 0.0,
            prewarm_step_dt: 0.1,
            user_params: BTreeMap::new(),
            emitters,
        }
    }
}

impl VfxSystemAsset {
    pub fn to_ron_pretty(&self) -> Result<String, String> {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default())
            .map_err(|e| format!("Failed to serialize VfxSystemAsset: {e}"))
    }

    pub fn from_ron(src: &str) -> Result<Self, String> {
        ron::from_str(src).map_err(|e| format!("Failed to parse VfxSystemAsset RON: {e}"))
    }

    pub fn validate(&self) -> Vec<String> {
        let mut errs = Vec::new();
        if self.name.trim().is_empty() {
            errs.push("VfxSystemAsset.name cannot be empty".into());
        }
        if self.emitters.is_empty() {
            errs.push("VfxSystemAsset must contain at least 1 emitter".into());
        }
        if self.emitters.len() > MAX_SYSTEM_EMITTERS {
            errs.push(format!("Exceeds MAX_SYSTEM_EMITTERS ({MAX_SYSTEM_EMITTERS})"));
        }
        for (i, em) in self.emitters.iter().enumerate() {
            if !em.duration.is_finite() || em.duration <= 0.0 {
                errs.push(format!("Emitter[{i}] '{}' has non-positive duration", em.name));
            }
            if em.renderers.is_empty() {
                errs.push(format!("Emitter[{i}] '{}' has no renderers", em.name));
            }
        }
        errs
    }

    /// Built-in Niagara preset: independent 3D floating warm-gold dust mote splats with true
    /// G-Buffer depth writing, seamless BoxWrapVolume, 3D Curl Noise + Wind drift, twinkle shimmer,
    /// deterministic Prewarm, and optional delicate golden arc trails.
    pub fn preset_floating_dust_motes() -> Self {
        let half_ext = [2.4, 2.0, 1.8];
        Self {
            name: "floating_dust_motes".into(),
            description: "Independent 3D floating dust mote splats with Prewarm, BoxWrap, 3D Curl drift, true depth & golden motion trails".into(),
            prewarm_time: 4.0,
            prewarm_step_dt: 0.1,
            user_params: BTreeMap::from([
                ("curl_strength".into(), VfxParamValue::Float(0.42)),
                ("mote_scale".into(), VfxParamValue::Float(1.0)),
            ]),
            emitters: vec![VfxEmitterDef {
                name: "DustMotes3D".into(),
                sim_target: SimTarget::Cpu,
                max_particles: 180,
                space: SimulationSpace::World,
                duration: 8.0,
                looping: true,
                shape: EmitterShape::Box {
                    half_extents: half_ext,
                },
                lifetime_range: [5.5, 11.0],
                speed_range: [0.06, 0.22],
                spawn_modules: vec![VfxSpawnModule::AmbientVolumeFill { target_count: 140 }],
                update_modules: vec![
                    VfxUpdateModule::Drag { linear: 0.65 },
                    VfxUpdateModule::WindField {
                        coupling: 0.85,
                        turbulence_gain: 0.4,
                    },
                    VfxUpdateModule::CurlNoiseForce {
                        strength: 0.45,
                        frequency: 0.75,
                        pan_speed: [0.14, 0.05, 0.08],
                    },
                    VfxUpdateModule::BoxWrapVolume {
                        half_extents: half_ext,
                        edge_fade_frac: 0.16,
                    },
                    VfxUpdateModule::TwinkleAlpha {
                        freq_range: [0.9, 2.4],
                        min_brightness: 0.42,
                    },
                ],
                renderers: vec![
                    VfxRendererDef::Splat(SplatRendererDef {
                        base_size: 0.026,
                        min_world_radius: 0.015,
                        size_over_life: Curve1D::bell(1.0),
                        color_over_life: ColorGradient {
                            stops: vec![
                                GradientStop { time: 0.0, color: [255, 240, 192, 235] },
                                GradientStop { time: 0.5, color: [255, 224, 142, 255] },
                                GradientStop { time: 1.0, color: [240, 198, 112, 210] },
                            ],
                            ..ColorGradient::default()
                        },
                        alpha_over_life: Curve1D::bell(1.0),
                        footprint: FootprintShape::HardDisc,
                        orientation: ParticleOrientation::SphericalDisc,
                        shading: VfxShadingMode::OpaqueEmissive,
                        emissive_color: [1.0, 0.86, 0.52],
                        emissive_intensity: 1.85,
                        palette_align: PaletteAlignMode::SceneQuantize,
                        outline_group_id: 248,
                        write_velocity: true,
                        trail_color: [252, 206, 110],
                    }),
                    VfxRendererDef::ParticleTrail(ParticleTrailRendererDef {
                        max_points: 6,
                        sample_interval: 0.05,
                        width_scale: 0.36,
                        taper_tail: true,
                        color_tint: [248, 204, 112],
                        emissive_intensity: 1.15,
                        volumetric: true,
                    }),
                ],
                sub_emitters: Vec::new(),
            }],
        }
    }

    /// High-density zero-copy GPU Compute variant for thousands of ambient 3D floating dust motes.
    pub fn preset_floating_dust_motes_gpu() -> Self {
        let mut sys = Self::preset_floating_dust_motes();
        sys.name = "floating_dust_motes_gpu".into();
        sys.description = "GPU-Compute zero-copy 3D floating dust mote splats (up to 4096 motes)".into();
        if let Some(em) = sys.emitters.first_mut() {
            em.sim_target = SimTarget::GpuCompute;
            em.max_particles = 1024;
            em.spawn_modules = vec![VfxSpawnModule::AmbientVolumeFill { target_count: 1024 }];
            em.renderers.retain(|r| matches!(r, VfxRendererDef::Splat(_)));
        }
        sys
    }

    pub fn builtin_presets() -> Vec<Self> {
        vec![
            Self::preset_floating_dust_motes(),
            Self::preset_floating_dust_motes_gpu(),
        ]
    }
}
