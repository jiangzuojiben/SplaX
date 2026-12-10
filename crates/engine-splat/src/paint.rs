//! Non-destructive local-space Splat Material Brush & Projection Painting system.
//!
//! Inspired by Ink Studio's surface-aligned brushes and decal projections:
//! - Paint operations live in entity-local space (`SplatPaintLayerComp`), so editing SDF resolution,
//!   tweaking CSG shapes, or moving/rotating/scaling the entity preserves all painted detail.
//! - Each painted splat can carry per-splat RGB + `ramp_id`, per-splat `FootprintShape`, and a
//!   4-bit/11-bit `local_mat_slot` indexing the entity's PBR paint palette via the engine's existing
//!   `INSTANCE_FLAG_PER_SPLAT_MAT` GPU path (ZERO extra WGSL storage buffers!).

use crate::types::{
    FootprintShape, MaterialGpu, SplatGpu, pack_kind_footprint_mat, pack_rgb_ramp,
    unpack_kind_footprint_mat, unpack_normal_anim, unpack_rgb_ramp,
};
use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MAX_PAINT_OPS: usize = 2048;
pub const MAX_PAINT_DABS_PER_STROKE: usize = 1024;
pub const MAX_PAINT_PALETTE: usize = 16;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PaintBlendMode {
    #[default]
    Mix,
    Replace,
    Multiply,
    Add,
    /// Restores base un-painted color/material slot by marking splat to reset (handled in stack eval).
    Erase,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PaintFalloff {
    #[default]
    Soft,
    Hard,
    /// Ordered 4×4 Bayer dithered edge falloff for authentic retro pixel-art brush transitions!
    PixelDither,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BuiltInStamp {
    Star,
    Rune,
    Skull,
    Heart,
    Crack,
    Moss,
    Target,
    Stripe,
}

impl BuiltInStamp {
    pub const ALL: [BuiltInStamp; 8] = [
        BuiltInStamp::Star,
        BuiltInStamp::Rune,
        BuiltInStamp::Skull,
        BuiltInStamp::Heart,
        BuiltInStamp::Crack,
        BuiltInStamp::Moss,
        BuiltInStamp::Target,
        BuiltInStamp::Stripe,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BuiltInStamp::Star => "Star",
            BuiltInStamp::Rune => "Rune",
            BuiltInStamp::Skull => "Skull",
            BuiltInStamp::Heart => "Heart",
            BuiltInStamp::Crack => "Crack",
            BuiltInStamp::Moss => "Moss",
            BuiltInStamp::Target => "Target",
            BuiltInStamp::Stripe => "Stripe",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "star" => Some(Self::Star),
            "rune" => Some(Self::Rune),
            "skull" => Some(Self::Skull),
            "heart" => Some(Self::Heart),
            "crack" => Some(Self::Crack),
            "moss" => Some(Self::Moss),
            "target" => Some(Self::Target),
            "stripe" | "stripes" => Some(Self::Stripe),
            _ => None,
        }
    }

    /// Procedurally sample the 16×16 built-in pixel stamp at normalized `(u, v) in [0, 1]` -> `[r, g, b, a]` in `0..=1`.
    pub fn sample_uv(self, u: f32, v: f32) -> [f32; 4] {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return [0.0; 4];
        }
        let x = ((u * 16.0).floor() as i32).clamp(0, 15) as usize;
        let y = ((v * 16.0).floor() as i32).clamp(0, 15) as usize;
        let bit = match self {
            BuiltInStamp::Star => {
                const MASK: [u16; 16] = [
                    0x0180, 0x0180, 0x03C0, 0x03C0, 0x07E0, 0xFFFF, 0x7FFE, 0x3FFC,
                    0x1FF8, 0x1FF8, 0x3FFC, 0x3E7C, 0x781E, 0x6006, 0x4002, 0x0000,
                ];
                (MASK[y] >> (15 - x)) & 1
            }
            BuiltInStamp::Rune => {
                const MASK: [u16; 16] = [
                    0x0180, 0x03C0, 0x0660, 0x0C30, 0x1818, 0x318C, 0x63C6, 0x3FFE,
                    0x0180, 0x03C0, 0x07E0, 0x0DB0, 0x1998, 0x318C, 0x0180, 0x03C0,
                ];
                (MASK[y] >> (15 - x)) & 1
            }
            BuiltInStamp::Skull => {
                const MASK: [u16; 16] = [
                    0x07E0, 0x1FF8, 0x3FFC, 0x7FFE, 0x7FFE, 0x7FFE, 0x6666, 0x6666,
                    0x7FFE, 0x3E7C, 0x3FFC, 0x1FF8, 0x1558, 0x1558, 0x0FF0, 0x0000,
                ];
                (MASK[y] >> (15 - x)) & 1
            }
            BuiltInStamp::Heart => {
                const MASK: [u16; 16] = [
                    0x0000, 0x1C38, 0x3E7C, 0x7FFE, 0xFFFF, 0xFFFF, 0xFFFF, 0x7FFE,
                    0x7FFE, 0x3FFC, 0x1FF8, 0x0FF0, 0x07E0, 0x03C0, 0x0180, 0x0000,
                ];
                (MASK[y] >> (15 - x)) & 1
            }
            BuiltInStamp::Crack => {
                const MASK: [u16; 16] = [
                    0x0100, 0x0300, 0x0600, 0x0C00, 0x1C00, 0x0E00, 0x0700, 0x0380,
                    0x01C0, 0x0360, 0x0630, 0x0C10, 0x0808, 0x1800, 0x1000, 0x0000,
                ];
                (MASK[y] >> (15 - x)) & 1
            }
            BuiltInStamp::Moss => {
                // Organic stippled moss patch
                let dx = (x as f32 - 7.5) / 7.5;
                let dy = (y as f32 - 7.5) / 7.5;
                let r2 = dx * dx + dy * dy;
                let h = ((x * 73 ^ y * 151) & 15) as f32 / 15.0;
                u16::from(r2 + h * 0.38 < 0.92)
            }
            BuiltInStamp::Target => {
                let dx = x as f32 - 7.5;
                let dy = y as f32 - 7.5;
                let r = dx.hypot(dy);
                u16::from(r < 2.1 || (r > 3.8 && r < 5.5) || (r > 6.6 && r < 7.8))
            }
            BuiltInStamp::Stripe => u16::from((y / 2) % 2 == 0),
        };
        if bit != 0 { [1.0, 1.0, 1.0, 1.0] } else { [0.0; 4] }
    }
}

/// One PBR material slot inside a `SplatPaintLayerComp`'s local paint palette.
/// Slot 0 is always the entity's base material; slots 1..15 map to `materials[base_mat + slot]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PaintMaterialPreset {
    pub name: String,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default = "default_specular")]
    pub specular: f32,
    #[serde(default)]
    pub emissive_intensity: f32,
    #[serde(default = "default_emissive_rgb")]
    pub emissive_color: [f32; 3],
    /// `0=Unlit, 1=DefaultLit, 2=Subsurface, 3=TwoSidedFoliage, 4=ClearCoat, 5=Cloth`
    #[serde(default = "default_shading_model")]
    pub shading_model: u8,
    #[serde(default)]
    pub clearcoat: f32,
    #[serde(default = "default_cc_rough")]
    pub clearcoat_roughness: f32,
    #[serde(default)]
    pub subsurface_opacity: f32,
    #[serde(default = "default_sss_rgb")]
    pub subsurface_color: [u8; 3],
}

fn default_roughness() -> f32 {
    0.55
}
fn default_specular() -> f32 {
    0.5
}
fn default_emissive_rgb() -> [f32; 3] {
    [1.0, 0.85, 0.45]
}
fn default_shading_model() -> u8 {
    1
}
fn default_cc_rough() -> f32 {
    0.1
}
fn default_sss_rgb() -> [u8; 3] {
    [255, 180, 140]
}

impl PaintMaterialPreset {
    pub fn default_palette() -> Vec<Self> {
        vec![
            Self {
                name: "Matte Paint".into(),
                metallic: 0.0,
                roughness: 0.65,
                specular: 0.45,
                emissive_intensity: 0.0,
                emissive_color: [0.0; 3],
                shading_model: 1,
                clearcoat: 0.0,
                clearcoat_roughness: 0.15,
                subsurface_opacity: 0.0,
                subsurface_color: [255, 180, 140],
            },
            Self {
                name: "Brushed Gold".into(),
                metallic: 0.96,
                roughness: 0.22,
                specular: 0.85,
                emissive_intensity: 0.0,
                emissive_color: [0.0; 3],
                shading_model: 1,
                clearcoat: 0.35,
                clearcoat_roughness: 0.08,
                subsurface_opacity: 0.0,
                subsurface_color: [255, 220, 130],
            },
            Self {
                name: "Emissive Rune".into(),
                metallic: 0.05,
                roughness: 0.30,
                specular: 0.5,
                emissive_intensity: 2.8,
                emissive_color: [0.25, 0.92, 1.0],
                shading_model: 1,
                clearcoat: 0.0,
                clearcoat_roughness: 0.1,
                subsurface_opacity: 0.0,
                subsurface_color: [100, 230, 255],
            },
            Self {
                name: "Frosted Crystal".into(),
                metallic: 0.10,
                roughness: 0.14,
                specular: 0.9,
                emissive_intensity: 0.25,
                emissive_color: [0.55, 0.88, 1.0],
                shading_model: 4, // ClearCoat
                clearcoat: 0.95,
                clearcoat_roughness: 0.05,
                subsurface_opacity: 0.45,
                subsurface_color: [160, 235, 255],
            },
            Self {
                name: "Velvet Moss".into(),
                metallic: 0.0,
                roughness: 0.92,
                specular: 0.2,
                emissive_intensity: 0.0,
                emissive_color: [0.0; 3],
                shading_model: 3, // TwoSidedFoliage
                clearcoat: 0.0,
                clearcoat_roughness: 0.5,
                subsurface_opacity: 0.4,
                subsurface_color: [120, 225, 95],
            },
        ]
    }

    /// Convert to a `MaterialGpu` entry that preserves per-splat RGB, `ramp_id`, and `footprint`
    /// (`override_meta = false`, `tint_override = false`) while supplying full live PBR shading!
    pub fn to_material_gpu(&self, outline_group_id: u16, palette_mode: u8, pixel_override: bool) -> MaterialGpu {
        let fin = |v: f32, lo: f32, hi: f32, def: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { def }
        };
        let em = [
            fin(self.emissive_color[0], 0.0, 10.0, 0.0),
            fin(self.emissive_color[1], 0.0, 10.0, 0.0),
            fin(self.emissive_color[2], 0.0, 10.0, 0.0),
        ];
        MaterialGpu::from_params(
            [255, 255, 255],
            1.0,
            fin(self.metallic, 0.0, 1.0, 0.0),
            fin(self.roughness, 0.04, 1.0, 0.55),
            fin(self.specular, 0.0, 1.0, 0.5),
            1.0,
            em,
            fin(self.emissive_intensity, 0.0, 100.0, 0.0),
            self.shading_model.min(5),
            fin(self.clearcoat, 0.0, 1.0, 0.0),
            fin(self.clearcoat_roughness, 0.04, 1.0, 0.1),
            self.subsurface_color,
            fin(self.subsurface_opacity, 0.0, 1.0, 0.0),
            FootprintShape::HardDisc,
            0,
            outline_group_id,
            palette_mode,
            pixel_override,
            false, // tint_override = false -> use per-splat painted RGB!
            false, // override_meta = false -> use per-splat footprint & ramp_id!
        )
    }
}

/// Single 3D local-space surface brush dab.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PaintDab {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub radius: f32,
}

/// Shared brush style parameters for real-time incremental preview & committed strokes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PaintStrokeStyle {
    pub color: [u8; 3],
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default = "default_hardness")]
    pub hardness: f32,
    #[serde(default)]
    pub blend: PaintBlendMode,
    #[serde(default)]
    pub falloff: PaintFalloff,
    #[serde(default)]
    pub ramp_id: Option<u8>,
    #[serde(default)]
    pub footprint: Option<FootprintShape>,
    /// Optional 1-based index into `SplatPaintLayerComp::palette` (`0` = base entity material).
    #[serde(default)]
    pub material_slot: Option<u8>,
    /// Minimum `dot(splat_normal, dab_normal)` to prevent front-face strokes bleeding through thin walls.
    #[serde(default = "default_normal_cone")]
    pub normal_cone_cos: f32,
}

fn default_one() -> f32 {
    1.0
}
fn default_hardness() -> f32 {
    0.55
}
fn default_normal_cone() -> f32 {
    0.15
}
fn default_true() -> bool {
    true
}

impl Default for PaintStrokeStyle {
    fn default() -> Self {
        Self {
            color: [255, 200, 64],
            opacity: 1.0,
            hardness: 0.55,
            blend: PaintBlendMode::Mix,
            falloff: PaintFalloff::Soft,
            ramp_id: None,
            footprint: None,
            material_slot: None,
            normal_cone_cos: 0.15,
        }
    }
}

/// Ink Studio `K.surface` procedural triplanar surface pattern presets.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum SurfacePatternPreset {
    MasonryBrick,
    RoofTiles,
    WoodGrain,
    BrushedMetal,
    CreviceMoss,
    ClothStitch,
    CombedFur,
}

impl SurfacePatternPreset {
    pub const ALL: &'static [SurfacePatternPreset] = &[
        SurfacePatternPreset::MasonryBrick,
        SurfacePatternPreset::RoofTiles,
        SurfacePatternPreset::WoodGrain,
        SurfacePatternPreset::BrushedMetal,
        SurfacePatternPreset::CreviceMoss,
        SurfacePatternPreset::ClothStitch,
        SurfacePatternPreset::CombedFur,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MasonryBrick => "Masonry Brick",
            Self::RoofTiles => "Roof Tiles",
            Self::WoodGrain => "Wood Grain",
            Self::BrushedMetal => "Brushed Metal",
            Self::CreviceMoss => "Crevice Moss",
            Self::ClothStitch => "Cloth Stitch",
            Self::CombedFur => "Combed Fur",
        }
    }
}

/// Non-destructive Splat Sculpt brush operation kinds.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum SplatSculptKind {
    Grab,
    Inflate,
    Smooth,
    Erase,
}

/// One non-destructive local-space painting operation stored in `SplatPaintLayerComp`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum PaintOp {
    /// 3D surface brush polyline (one or more local-space dabs).
    Stroke {
        dabs: Vec<PaintDab>,
        style: PaintStrokeStyle,
    },
    /// Orthographic 3D decal projection (PNG image or built-in pixel stamp) onto curved splat surfaces.
    ProjectionDecal {
        origin: [f32; 3],
        right: [f32; 3],
        up: [f32; 3],
        forward: [f32; 3],
        /// `[half_width, half_height, half_depth]` in entity-local units.
        half_extents: [f32; 3],
        #[serde(default = "default_normal_cone")]
        normal_fade_cos: f32,
        #[serde(default)]
        source_uri: Option<String>,
        #[serde(default)]
        builtin_stamp: Option<BuiltInStamp>,
        #[serde(default = "default_white_rgb")]
        tint: [u8; 3],
        #[serde(default = "default_one")]
        opacity: f32,
        #[serde(default)]
        blend: PaintBlendMode,
        #[serde(default = "default_true")]
        pixel_nearest: bool,
        #[serde(default)]
        ramp_id: Option<u8>,
        #[serde(default)]
        footprint: Option<FootprintShape>,
        #[serde(default)]
        material_slot: Option<u8>,
    },
    /// Slope / height masked procedural surface coat (top snow, moss, cavity rust, grime).
    SurfaceCoat {
        axis: [f32; 3],
        min_dot: f32,
        max_dot: f32,
        #[serde(default)]
        min_y: Option<f32>,
        #[serde(default)]
        max_y: Option<f32>,
        color: [u8; 3],
        #[serde(default = "default_one")]
        opacity: f32,
        #[serde(default)]
        noise_strength: f32,
        #[serde(default)]
        seed: u32,
        #[serde(default)]
        ramp_id: Option<u8>,
        #[serde(default)]
        footprint: Option<FootprintShape>,
        #[serde(default)]
        material_slot: Option<u8>,
    },
    /// Ink Studio `K.surface` procedural triplanar surface material pattern coat
    /// (`MasonryBrick`, `RoofTiles`, `WoodGrain`, `BrushedMetal`, `CreviceMoss`, `ClothStitch`, `CombedFur`).
    ProceduralPattern {
        preset: SurfacePatternPreset,
        #[serde(default = "default_one")]
        scale: f32,
        primary_color: [u8; 3],
        secondary_color: [u8; 3],
        #[serde(default = "default_one")]
        opacity: f32,
        #[serde(default)]
        anisotropy_boost: f32,
        #[serde(default)]
        seed: u32,
        #[serde(default)]
        material_slot: Option<u8>,
    },
    /// Ink Studio `S.brush` tangential flow-field brush painting: aligns splat covariance major axis
    /// along the painted stroke direction for expressive painterly fur, brushstrokes & grain.
    FlowDirection {
        dabs: Vec<PaintDab>,
        stroke_dir: [f32; 3],
        #[serde(default = "default_flow_aniso")]
        anisotropy: f32,
        #[serde(default = "default_one")]
        strength: f32,
    },
    /// Non-destructive Splat AABB Crop Box and/or arbitrary half-space Plane Slice.
    CropSlice {
        #[serde(default)]
        use_aabb: bool,
        #[serde(default)]
        aabb_min: [f32; 3],
        #[serde(default)]
        aabb_max: [f32; 3],
        #[serde(default)]
        use_plane: bool,
        #[serde(default)]
        plane_origin: [f32; 3],
        #[serde(default)]
        plane_normal: [f32; 3],
    },
    /// Non-destructive Splat Sculpt brush (`Grab`, `Inflate`, `Smooth`, `Erase`).
    SculptDisplace {
        kind: SplatSculptKind,
        center: [f32; 3],
        radius: f32,
        delta: [f32; 3],
        #[serde(default = "default_one")]
        strength: f32,
    },
}

fn default_flow_aniso() -> f32 {
    2.2
}

fn default_white_rgb() -> [u8; 3] {
    [255, 255, 255]
}

/// ECS Component #25: Non-destructive local-space Splat Material Paint & Projection Decal Layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplatPaintLayerComp {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Local PBR paint material slots (slot index `1..=palette.len()`; slot `0` = entity base material).
    #[serde(default = "PaintMaterialPreset::default_palette")]
    pub palette: Vec<PaintMaterialPreset>,
    /// Ordered non-destructive paint operations evaluated in entity-local space.
    #[serde(default)]
    pub ops: Vec<PaintOp>,
}

impl Default for SplatPaintLayerComp {
    fn default() -> Self {
        Self {
            enabled: true,
            palette: PaintMaterialPreset::default_palette(),
            ops: Vec::new(),
        }
    }
}

impl SplatPaintLayerComp {
    pub fn push_op(&mut self, op: PaintOp) {
        if self.ops.len() >= MAX_PAINT_OPS {
            let excess = self.ops.len() + 1 - MAX_PAINT_OPS;
            self.ops.drain(0..excess);
        }
        self.ops.push(op);
    }

    pub fn has_active_paint(&self) -> bool {
        self.enabled && !self.ops.is_empty()
    }
}

const BAYER_4X4: [f32; 16] = [
    0.0 / 16.0, 8.0 / 16.0, 2.0 / 16.0, 10.0 / 16.0,
    12.0 / 16.0, 4.0 / 16.0, 14.0 / 16.0, 6.0 / 16.0,
    3.0 / 16.0, 11.0 / 16.0, 1.0 / 16.0, 9.0 / 16.0,
    15.0 / 16.0, 7.0 / 16.0, 13.0 / 16.0, 5.0 / 16.0,
];

#[inline]
fn compute_falloff_weight(dist_norm: f32, hardness: f32, falloff: PaintFalloff, splat_idx: usize) -> f32 {
    if dist_norm >= 1.0 {
        return 0.0;
    }
    let h = hardness.clamp(0.0, 0.99);
    let smooth = if dist_norm <= h {
        1.0
    } else {
        let t = ((dist_norm - h) / (1.0 - h)).clamp(0.0, 1.0);
        let s = 1.0 - t * t * (3.0 - 2.0 * t);
        s.clamp(0.0, 1.0)
    };
    match falloff {
        PaintFalloff::Soft => smooth,
        PaintFalloff::Hard => 1.0,
        PaintFalloff::PixelDither => {
            let thresh = BAYER_4X4[splat_idx & 15];
            if smooth > thresh { 1.0 } else { 0.0 }
        }
    }
}

#[inline]
fn blend_rgb(dst: [u8; 3], src: [u8; 3], w: f32, mode: PaintBlendMode) -> [u8; 3] {
    let w = w.clamp(0.0, 1.0);
    let out_f = |d: u8, s: u8| -> u8 {
        let df = d as f32 / 255.0;
        let sf = s as f32 / 255.0;
        let v = match mode {
            PaintBlendMode::Replace => sf,
            PaintBlendMode::Mix => df * (1.0 - w) + sf * w,
            PaintBlendMode::Multiply => df * (1.0 - w) + (df * sf) * w,
            PaintBlendMode::Add => (df + sf * w).min(1.0),
            PaintBlendMode::Erase => df,
        };
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [
        out_f(dst[0], src[0]),
        out_f(dst[1], src[1]),
        out_f(dst[2], src[2]),
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_painted_splat(
    s: &mut SplatGpu,
    base_snapshot: Option<&SplatGpu>,
    color: [u8; 3],
    weight: f32,
    blend: PaintBlendMode,
    ramp_id: Option<u8>,
    footprint: Option<FootprintShape>,
    material_slot: Option<u8>,
    slot_offset: u16,
    max_mat_slot: u16,
) {
    if !weight.is_finite() || weight <= 1e-4 {
        return;
    }
    if blend == PaintBlendMode::Erase {
        if let Some(orig) = base_snapshot {
            let (orig_rgb, orig_ramp) = unpack_rgb_ramp(orig.cov0_color[3]);
            let (cur_rgb, cur_ramp) = unpack_rgb_ramp(s.cov0_color[3]);
            let blended = blend_rgb(cur_rgb, orig_rgb, weight, PaintBlendMode::Mix);
            let new_ramp = if weight >= 0.5 { orig_ramp } else { cur_ramp };
            s.cov0_color[3] = pack_rgb_ramp(blended, new_ramp);
            if weight >= 0.5 {
                s.cov1_kind[3] = orig.cov1_kind[3];
            }
        }
        return;
    }
    let (cur_rgb, cur_ramp) = unpack_rgb_ramp(s.cov0_color[3]);
    let new_rgb = blend_rgb(cur_rgb, color, weight, blend);
    let new_ramp = if weight >= 0.35 {
        ramp_id.unwrap_or(cur_ramp)
    } else {
        cur_ramp
    };
    s.cov0_color[3] = pack_rgb_ramp(new_rgb, new_ramp);

    if weight >= 0.35 && (footprint.is_some() || material_slot.is_some()) {
        let (kind_id, cur_fp, seed, cur_slot) = unpack_kind_footprint_mat(s.cov1_kind[3]);
        let next_fp = footprint.unwrap_or(cur_fp);
        let next_slot = match material_slot {
            Some(0) => 0,
            Some(sl) => slot_offset.saturating_add(sl as u16).min(max_mat_slot),
            None => cur_slot,
        };
        s.cov1_kind[3] = pack_kind_footprint_mat(kind_id, next_fp, seed, next_slot);
    }
}

/// Apply one local-space dab incrementally in-place onto `splats` (used for 60 FPS viewport dragging!).
/// Returns the number of affected splats.
pub fn apply_single_dab_incremental(
    splats: &mut [SplatGpu],
    base_splats: Option<&[SplatGpu]>,
    dab: &PaintDab,
    style: &PaintStrokeStyle,
    max_mat_slot: u16,
) -> usize {
    apply_single_dab_incremental_with_offset(splats, base_splats, dab, style, 0, max_mat_slot)
}

/// Apply one local-space dab with an optional material slot offset (e.g. for multi-material CSG groups).
pub fn apply_single_dab_incremental_with_offset(
    splats: &mut [SplatGpu],
    base_splats: Option<&[SplatGpu]>,
    dab: &PaintDab,
    style: &PaintStrokeStyle,
    slot_offset: u16,
    max_mat_slot: u16,
) -> usize {
    let center = Vec3::from(dab.pos);
    if !center.is_finite() || !dab.radius.is_finite() || dab.radius <= 1e-4 {
        return 0;
    }
    let radius = dab.radius.clamp(0.01, 25.0);
    let r2 = radius * radius;
    let inv_r = 1.0 / radius;
    let raw_n = Vec3::from(dab.normal);
    let dab_n = if raw_n.is_finite() && raw_n.length_squared() > 1e-6 {
        raw_n.normalize()
    } else {
        Vec3::ZERO
    };
    let check_normal = dab_n.length_squared() > 0.5 && style.normal_cone_cos > -0.99;
    let opacity = style.opacity.clamp(0.0, 1.0);
    let mut touched = 0usize;

    for (i, s) in splats.iter_mut().enumerate() {
        let p = s.position();
        let d2 = (p - center).length_squared();
        if d2 >= r2 {
            continue;
        }
        if check_normal {
            let (sn, _) = unpack_normal_anim(s.anim_extra[3]);
            if sn.dot(dab_n) < style.normal_cone_cos {
                continue;
            }
        }
        let dist_norm = d2.sqrt() * inv_r;
        let w = compute_falloff_weight(dist_norm, style.hardness, style.falloff, i) * opacity;
        if w > 1e-4 {
            let base = base_splats.and_then(|b| b.get(i));
            write_painted_splat(
                s,
                base,
                style.color,
                w,
                style.blend,
                style.ramp_id,
                style.footprint,
                style.material_slot,
                slot_offset,
                max_mat_slot,
            );
            touched += 1;
        }
    }
    touched
}

/// Evaluate the entire non-destructive `SplatPaintLayerComp` stack onto local-space `splats`.
/// `texture_resolver` maps optional decal `source_uri` strings to decoded `(width, height, rgba8)` buffers.
pub fn apply_paint_layer_to_splats<F>(
    splats: &mut [SplatGpu],
    layer: &SplatPaintLayerComp,
    texture_resolver: F,
) where
    F: FnMut(&str) -> Option<(u32, u32, Vec<u8>)>,
{
    apply_paint_layer_to_splats_with_offset(splats, layer, 0, texture_resolver);
}

/// Evaluate the non-destructive `SplatPaintLayerComp` stack with a custom `slot_offset`
/// (0 for standalone entities; `csg_child_count - 1` for multi-material CSG groups).
pub fn apply_paint_layer_to_splats_with_offset<F>(
    splats: &mut [SplatGpu],
    layer: &SplatPaintLayerComp,
    slot_offset: u16,
    mut texture_resolver: F,
) where
    F: FnMut(&str) -> Option<(u32, u32, Vec<u8>)>,
{
    if !layer.enabled || layer.ops.is_empty() || splats.is_empty() {
        return;
    }
    let has_erase = layer.ops.iter().any(|op| match op {
        PaintOp::Stroke { style, .. } => style.blend == PaintBlendMode::Erase,
        PaintOp::ProjectionDecal { blend, .. } => *blend == PaintBlendMode::Erase,
        PaintOp::SurfaceCoat { .. }
        | PaintOp::ProceduralPattern { .. }
        | PaintOp::FlowDirection { .. }
        | PaintOp::CropSlice { .. }
        | PaintOp::SculptDisplace { .. } => false,
    });
    let base_copy: Option<Vec<SplatGpu>> = if has_erase {
        Some(splats.to_vec())
    } else {
        None
    };
    let max_slot = slot_offset
        .saturating_add(layer.palette.len().min(MAX_PAINT_PALETTE) as u16)
        .min(2047);

    for op in layer.ops.iter().take(MAX_PAINT_OPS) {
        match op {
            PaintOp::Stroke { dabs, style } => {
                for dab in dabs.iter().take(MAX_PAINT_DABS_PER_STROKE) {
                    apply_single_dab_incremental_with_offset(
                        splats,
                        base_copy.as_deref(),
                        dab,
                        style,
                        slot_offset,
                        max_slot,
                    );
                }
            }
            PaintOp::ProjectionDecal {
                origin,
                right,
                up,
                forward,
                half_extents,
                normal_fade_cos,
                source_uri,
                builtin_stamp,
                tint,
                opacity,
                blend,
                pixel_nearest,
                ramp_id,
                footprint,
                material_slot,
            } => {
                let o = Vec3::from(*origin);
                let ax_r = Vec3::from(*right).normalize_or_zero();
                let ax_u = Vec3::from(*up).normalize_or_zero();
                let ax_f = Vec3::from(*forward).normalize_or_zero();
                if !half_extents[0].is_finite()
                    || !half_extents[1].is_finite()
                    || !half_extents[2].is_finite()
                    || !opacity.is_finite()
                    || !normal_fade_cos.is_finite()
                {
                    continue;
                }
                let he = Vec3::new(
                    half_extents[0].abs().clamp(1e-3, 50.0),
                    half_extents[1].abs().clamp(1e-3, 50.0),
                    half_extents[2].abs().clamp(1e-3, 50.0),
                );
                if !o.is_finite()
                    || ax_r.length_squared() < 0.5
                    || ax_u.length_squared() < 0.5
                    || ax_f.length_squared() < 0.5
                {
                    continue;
                }
                let decoded_img = source_uri.as_deref().and_then(&mut texture_resolver);
                let stamp = *builtin_stamp;
                if decoded_img.is_none() && stamp.is_none() {
                    continue;
                }
                let op_alpha = opacity.clamp(0.0, 1.0);
                // Surface normal should face opposite the projection forward direction (`-ax_f`)
                let proj_dir = -ax_f;

                for (i, s) in splats.iter_mut().enumerate() {
                    let rel = s.position() - o;
                    let lx = rel.dot(ax_r);
                    let ly = rel.dot(ax_u);
                    let lz = rel.dot(ax_f);
                    if lx.abs() > he.x || ly.abs() > he.y || lz.abs() > he.z {
                        continue;
                    }
                    let (sn, _) = unpack_normal_anim(s.anim_extra[3]);
                    let ndot = sn.dot(proj_dir);
                    if ndot < *normal_fade_cos {
                        continue;
                    }
                    let u = (lx / (2.0 * he.x)) + 0.5;
                    let v = 0.5 - (ly / (2.0 * he.y));
                    let sample = if let Some((w, h, ref rgba)) = decoded_img {
                        sample_rgba_buffer(w, h, rgba, u, v, *pixel_nearest)
                    } else if let Some(st) = stamp {
                        st.sample_uv(u, v)
                    } else {
                        [0.0; 4]
                    };
                    let w = sample[3] * op_alpha;
                    if w <= 1e-3 {
                        continue;
                    }
                    let rgb = [
                        ((sample[0] * tint[0] as f32).clamp(0.0, 255.0)).round() as u8,
                        ((sample[1] * tint[1] as f32).clamp(0.0, 255.0)).round() as u8,
                        ((sample[2] * tint[2] as f32).clamp(0.0, 255.0)).round() as u8,
                    ];
                    let base = base_copy.as_deref().and_then(|b| b.get(i));
                    write_painted_splat(
                        s,
                        base,
                        rgb,
                        w,
                        *blend,
                        *ramp_id,
                        *footprint,
                        *material_slot,
                        slot_offset,
                        max_slot,
                    );
                }
            }
            PaintOp::SurfaceCoat {
                axis,
                min_dot,
                max_dot,
                min_y,
                max_y,
                color,
                opacity,
                noise_strength,
                seed,
                ramp_id,
                footprint,
                material_slot,
            } => {
                let ax = Vec3::from(*axis).normalize_or_zero();
                if ax.length_squared() < 0.5
                    || !min_dot.is_finite()
                    || !max_dot.is_finite()
                    || !opacity.is_finite()
                {
                    continue;
                }
                let op_a = opacity.clamp(0.0, 1.0);
                let n_str = if noise_strength.is_finite() {
                    noise_strength.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                for (i, s) in splats.iter_mut().enumerate() {
                    let p = s.position();
                    if let Some(lo) = *min_y {
                        if p.y < lo {
                            continue;
                        }
                    }
                    if let Some(hi) = *max_y {
                        if p.y > hi {
                            continue;
                        }
                    }
                    let (sn, _) = unpack_normal_anim(s.anim_extra[3]);
                    let mut d = sn.dot(ax);
                    if n_str > 1e-4 {
                        d += crate::sdf::fbm_noise_3d(p * 3.5, 2, *seed) * n_str * 0.35;
                    }
                    if d < *min_dot || d > *max_dot {
                        continue;
                    }
                    let edge = ((d - *min_dot) / ((*max_dot - *min_dot).max(0.05))).clamp(0.0, 1.0);
                    let w = (edge * 2.5).clamp(0.0, 1.0) * op_a;
                    let base = base_copy.as_deref().and_then(|b| b.get(i));
                    write_painted_splat(
                        s,
                        base,
                        *color,
                        w,
                        PaintBlendMode::Mix,
                        *ramp_id,
                        *footprint,
                        *material_slot,
                        slot_offset,
                        max_slot,
                    );
                }
            }
            PaintOp::ProceduralPattern {
                preset,
                scale,
                primary_color,
                secondary_color,
                opacity,
                anisotropy_boost,
                seed,
                material_slot,
            } => {
                let sc = if scale.is_finite() && *scale > 0.01 {
                    scale.clamp(0.05, 50.0)
                } else {
                    1.0
                };
                let op_a = if opacity.is_finite() { opacity.clamp(0.0, 1.0) } else { 1.0 };
                let aniso_b = if anisotropy_boost.is_finite() {
                    anisotropy_boost.clamp(0.0, 3.0)
                } else {
                    0.0
                };
                for (i, s) in splats.iter_mut().enumerate() {
                    let p = s.position() * sc;
                    let (sn, _) = unpack_normal_anim(s.anim_extra[3]);
                    // Triplanar 2D UV chosen by dominant normal axis
                    let (u, v) = if sn.y.abs() >= sn.x.abs() && sn.y.abs() >= sn.z.abs() {
                        (p.x, p.z)
                    } else if sn.x.abs() >= sn.z.abs() {
                        (p.z, p.y)
                    } else {
                        (p.x, p.y)
                    };
                    let (t_mix, flow_opt): (f32, Option<Vec3>) = match preset {
                        SurfacePatternPreset::MasonryBrick => {
                            let row = (v * 3.0).floor();
                            let bx = (u * 1.5 + (row as i32 & 1) as f32 * 0.5).fract().abs();
                            let by = (v * 3.0).fract().abs();
                            let mortar = if bx < 0.08 || by < 0.12 { 1.0 } else { 0.0 };
                            let jitter = (crate::sdf::fbm_noise_3d(p * 1.8, 2, *seed) * 0.25).clamp(0.0, 0.25);
                            ((mortar * 0.85 + jitter).clamp(0.0, 1.0), None)
                        }
                        SurfacePatternPreset::RoofTiles => {
                            let row = (v * 4.0).floor();
                            let tx = (u * 3.0 + (row as i32 & 1) as f32 * 0.5).fract().abs();
                            let ty = (v * 4.0).fract().abs();
                            let arch = ((tx - 0.5).abs() * 2.0).powi(2) * 0.25;
                            let lip = if ty < (0.14 + arch) { 1.0 } else { ty * 0.35 };
                            (lip.clamp(0.0, 1.0), None)
                        }
                        SurfacePatternPreset::WoodGrain => {
                            let n = crate::sdf::fbm_noise_3d(Vec3::new(p.x * 2.2, p.y * 0.45, p.z * 2.2), 2, *seed);
                            let rings = ((u * 5.0 + n * 3.5).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
                            (rings, Some(Vec3::Y))
                        }
                        SurfacePatternPreset::BrushedMetal => {
                            let streak = (crate::sdf::fbm_noise_3d(Vec3::new(u * 12.0, v * 1.2, 0.5), 2, *seed) * 0.5 + 0.5).clamp(0.0, 1.0);
                            (streak, Some(Vec3::X))
                        }
                        SurfacePatternPreset::CreviceMoss => {
                            let n = crate::sdf::fbm_noise_3d(p * 3.2, 2, *seed);
                            let up_w = (sn.y * 0.65 + 0.35 + n * 0.45).clamp(0.0, 1.0);
                            if up_w < 0.45 {
                                continue;
                            }
                            (((up_w - 0.45) / 0.55).clamp(0.0, 1.0), None)
                        }
                        SurfacePatternPreset::ClothStitch => {
                            let warp = (u * 14.0).sin() * 0.5 + 0.5;
                            let weft = (v * 14.0).sin() * 0.5 + 0.5;
                            (((warp + weft) * 0.5).clamp(0.0, 1.0), None)
                        }
                        SurfacePatternPreset::CombedFur => {
                            let strand = (crate::sdf::fbm_noise_3d(Vec3::new(u * 9.0, v * 2.0, p.z * 3.0), 2, *seed) * 0.5 + 0.5).clamp(0.0, 1.0);
                            (strand, Some(Vec3::NEG_Y))
                        }
                    };
                    let mix_col = [
                        (primary_color[0] as f32 + (secondary_color[0] as f32 - primary_color[0] as f32) * t_mix)
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        (primary_color[1] as f32 + (secondary_color[1] as f32 - primary_color[1] as f32) * t_mix)
                            .round()
                            .clamp(0.0, 255.0) as u8,
                        (primary_color[2] as f32 + (secondary_color[2] as f32 - primary_color[2] as f32) * t_mix)
                            .round()
                            .clamp(0.0, 255.0) as u8,
                    ];
                    let base = base_copy.as_deref().and_then(|b| b.get(i));
                    write_painted_splat(
                        s,
                        base,
                        mix_col,
                        op_a,
                        PaintBlendMode::Mix,
                        None,
                        None,
                        *material_slot,
                        slot_offset,
                        max_slot,
                    );
                    if let Some(flow_dir) = flow_opt {
                        if aniso_b > 0.01 {
                            align_splat_covariance_to_flow(s, sn, flow_dir, 1.0 + aniso_b, op_a);
                        }
                    }
                }
            }
            PaintOp::FlowDirection {
                dabs,
                stroke_dir,
                anisotropy,
                strength,
            } => {
                let sdir = Vec3::from(*stroke_dir).normalize_or_zero();
                if sdir.length_squared() < 0.25 || !anisotropy.is_finite() || !strength.is_finite() {
                    continue;
                }
                let aniso = anisotropy.clamp(1.0, 6.0);
                let str_w = strength.clamp(0.0, 1.0);
                for dab in dabs.iter().take(MAX_PAINT_DABS_PER_STROKE) {
                    let center = Vec3::from(dab.pos);
                    let r = dab.radius.clamp(0.01, 20.0);
                    let r2 = r * r;
                    for s in splats.iter_mut() {
                        let d2 = s.position().distance_squared(center);
                        if d2 > r2 {
                            continue;
                        }
                        let falloff = (1.0 - (d2.sqrt() / r)).clamp(0.0, 1.0);
                        let (sn, _) = unpack_normal_anim(s.anim_extra[3]);
                        align_splat_covariance_to_flow(s, sn, sdir, aniso, falloff * str_w);
                    }
                }
            }
            PaintOp::CropSlice {
                use_aabb,
                aabb_min,
                aabb_max,
                use_plane,
                plane_origin,
                plane_normal,
            } => {
                let bmin = Vec3::new(
                    aabb_min[0].min(aabb_max[0]),
                    aabb_min[1].min(aabb_max[1]),
                    aabb_min[2].min(aabb_max[2]),
                );
                let bmax = Vec3::new(
                    aabb_min[0].max(aabb_max[0]),
                    aabb_min[1].max(aabb_max[1]),
                    aabb_min[2].max(aabb_max[2]),
                );
                let po = Vec3::from(*plane_origin);
                let pn = Vec3::from(*plane_normal).normalize_or_zero();
                for s in splats.iter_mut() {
                    let p = s.position();
                    let mut hide = false;
                    if *use_aabb
                        && (p.x < bmin.x || p.y < bmin.y || p.z < bmin.z || p.x > bmax.x || p.y > bmax.y || p.z > bmax.z)
                    {
                        hide = true;
                    }
                    if *use_plane && pn.length_squared() > 0.25 && (p - po).dot(pn) < 0.0 {
                        hide = true;
                    }
                    if hide {
                        s.pos_density[3] = 0.0;
                    }
                }
            }
            PaintOp::SculptDisplace {
                kind,
                center,
                radius,
                delta,
                strength,
            } => {
                let c = Vec3::from(*center);
                let d = Vec3::from(*delta);
                if !c.is_finite() || !d.is_finite() || !radius.is_finite() || *radius <= 1e-4 {
                    continue;
                }
                let r = radius.clamp(0.01, 20.0);
                let r2 = r * r;
                let str_w = if strength.is_finite() { strength.clamp(0.0, 2.0) } else { 0.5 };
                let smooth_centroid = if *kind == SplatSculptKind::Smooth {
                    let mut sum = Vec3::ZERO;
                    let mut cnt = 0.0f32;
                    for s in splats.iter() {
                        let p = s.position();
                        if p.distance_squared(c) <= r2 {
                            sum += p;
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 { Some(sum / cnt) } else { None }
                } else {
                    None
                };
                for s in splats.iter_mut() {
                    let p = s.position();
                    let dist2 = p.distance_squared(c);
                    if dist2 > r2 {
                        continue;
                    }
                    let t = 1.0 - (dist2.sqrt() / r);
                    let w = (t * t * (3.0 - 2.0 * t)) * str_w;
                    match kind {
                        SplatSculptKind::Grab => {
                            let np = p + d * w;
                            s.pos_density[0] = np.x;
                            s.pos_density[1] = np.y;
                            s.pos_density[2] = np.z;
                        }
                        SplatSculptKind::Inflate => {
                            let (sn, _) = unpack_normal_anim(s.anim_extra[3]);
                            let amt = if d.length_squared() > 1e-6 { d.length() } else { r * 0.18 };
                            let np = p + sn * (amt * w);
                            s.pos_density[0] = np.x;
                            s.pos_density[1] = np.y;
                            s.pos_density[2] = np.z;
                        }
                        SplatSculptKind::Smooth => {
                            if let Some(avg) = smooth_centroid {
                                let np = p.lerp(avg, (w * 0.35).clamp(0.0, 0.75));
                                s.pos_density[0] = np.x;
                                s.pos_density[1] = np.y;
                                s.pos_density[2] = np.z;
                            }
                        }
                        SplatSculptKind::Erase => {
                            s.pos_density[3] = (s.pos_density[3] * (1.0 - w.clamp(0.0, 1.0))).max(0.0);
                        }
                    }
                }
            }
        }
    }
}

/// Rotate and elongate a splat's tangential covariance along a projected brush flow-field direction (`S.brush`).
fn align_splat_covariance_to_flow(
    s: &mut SplatGpu,
    normal: Vec3,
    flow_dir: Vec3,
    anisotropy: f32,
    blend: f32,
) {
    let n = normal.normalize_or(Vec3::Y);
    let proj = (flow_dir - n * flow_dir.dot(n)).normalize_or_zero();
    if proj.length_squared() < 0.25 {
        return;
    }
    let cov = [
        s.cov0_color[0],
        s.cov0_color[1],
        s.cov0_color[2],
        s.cov1_kind[0],
        s.cov1_kind[1],
        s.cov1_kind[2],
    ];
    let (_, old_scale) = crate::types::decompose_covariance_jacobi(cov);
    let avg_tan = ((old_scale.x + old_scale.y) * 0.5).clamp(0.008, 1.5);
    let target_s1 = (avg_tan * anisotropy.sqrt()).clamp(0.008, 2.5);
    let target_s2 = (avg_tan / anisotropy.sqrt()).clamp(0.005, 1.5);
    let b = blend.clamp(0.0, 1.0);
    let s1 = old_scale.x + (target_s1 - old_scale.x) * b;
    let s2 = old_scale.y + (target_s2 - old_scale.y) * b;
    let sn = old_scale.z.clamp(0.004, 1.0);
    let t2 = n.cross(proj).normalize_or(Vec3::Z);
    let basis = glam::Mat3::from_cols(proj, t2, n);
    let q = glam::Quat::from_mat3(&basis).normalize();
    let next_cov = crate::types::covariance_from_quat_scale(q, Vec3::new(s1, s2, sn));
    s.cov0_color[0] = next_cov[0];
    s.cov0_color[1] = next_cov[1];
    s.cov0_color[2] = next_cov[2];
    s.cov1_kind[0] = next_cov[3];
    s.cov1_kind[1] = next_cov[4];
    s.cov1_kind[2] = next_cov[5];
}

fn sample_rgba_buffer(w: u32, h: u32, rgba: &[u8], u: f32, v: f32, nearest: bool) -> [f32; 4] {
    let Some(min_bytes) = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
    else {
        return [0.0; 4];
    };
    if w == 0 || h == 0 || rgba.len() < min_bytes || !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return [0.0; 4];
    }
    let fetch = |x: u32, y: u32| -> [f32; 4] {
        let idx = ((y * w + x) as usize) * 4;
        [
            rgba[idx] as f32 / 255.0,
            rgba[idx + 1] as f32 / 255.0,
            rgba[idx + 2] as f32 / 255.0,
            rgba[idx + 3] as f32 / 255.0,
        ]
    };
    if nearest {
        let x = ((u * w as f32).floor() as u32).min(w - 1);
        let y = ((v * h as f32).floor() as u32).min(h - 1);
        return fetch(x, y);
    }
    let fx = (u * (w as f32 - 1.0)).clamp(0.0, (w - 1) as f32);
    let fy = (v * (h as f32 - 1.0)).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = fetch(x0, y0);
    let c10 = fetch(x1, y0);
    let c01 = fetch(x0, y1);
    let c11 = fetch(x1, y1);
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let a = c00[c] * (1.0 - tx) + c10[c] * tx;
        let b = c01[c] * (1.0 - tx) + c11[c] * tx;
        out[c] = a * (1.0 - ty) + b * ty;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::AnimMode;

    fn test_splat(pos: Vec3, normal: Vec3, rgb: [u8; 3]) -> SplatGpu {
        SplatGpu::new(
            pos,
            1.0,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            rgb,
            0,
            1,
            FootprintShape::HardDisc,
            0,
            normal,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        )
    }

    #[test]
    fn stroke_respects_normal_cone_assigns_pbr_slot_and_erase_restores() {
        // Front face (+Z) and thin back face (-Z) separated by 0.05m
        let mut splats = vec![
            test_splat(Vec3::new(0.0, 0.0, 0.025), Vec3::Z, [100, 100, 100]),
            test_splat(Vec3::new(0.0, 0.0, -0.025), -Vec3::Z, [100, 100, 100]),
        ];
        let mut layer = SplatPaintLayerComp::default();
        layer.push_op(PaintOp::Stroke {
            dabs: vec![PaintDab {
                pos: [0.0, 0.0, 0.025],
                normal: [0.0, 0.0, 1.0],
                radius: 0.3,
            }],
            style: PaintStrokeStyle {
                color: [255, 200, 30],
                opacity: 1.0,
                hardness: 0.8,
                blend: PaintBlendMode::Replace,
                falloff: PaintFalloff::Hard,
                ramp_id: Some(3),
                footprint: Some(FootprintShape::Star),
                material_slot: Some(2),
                normal_cone_cos: 0.2,
            },
        });
        apply_paint_layer_to_splats(&mut splats, &layer, |_| None);

        // Front splat painted gold + Star + material slot 2
        let (rgb_f, ramp_f) = unpack_rgb_ramp(splats[0].cov0_color[3]);
        let (_, fp_f, _, slot_f) = unpack_kind_footprint_mat(splats[0].cov1_kind[3]);
        assert_eq!(rgb_f, [255, 200, 30]);
        assert_eq!(ramp_f, 3);
        assert_eq!(fp_f, FootprintShape::Star);
        assert_eq!(slot_f, 2);

        // Back splat untouched (normal cone rejected bleed-through!)
        let (rgb_b, _) = unpack_rgb_ramp(splats[1].cov0_color[3]);
        assert_eq!(rgb_b, [100, 100, 100]);

        // Erase stroke restores original color & slot 0
        layer.push_op(PaintOp::Stroke {
            dabs: vec![PaintDab {
                pos: [0.0, 0.0, 0.025],
                normal: [0.0, 0.0, 1.0],
                radius: 0.3,
            }],
            style: PaintStrokeStyle {
                blend: PaintBlendMode::Erase,
                opacity: 1.0,
                falloff: PaintFalloff::Hard,
                ..Default::default()
            },
        });
        let mut splats2 = vec![
            test_splat(Vec3::new(0.0, 0.0, 0.025), Vec3::Z, [100, 100, 100]),
            test_splat(Vec3::new(0.0, 0.0, -0.025), -Vec3::Z, [100, 100, 100]),
        ];
        apply_paint_layer_to_splats(&mut splats2, &layer, |_| None);
        assert_eq!(unpack_rgb_ramp(splats2[0].cov0_color[3]).0, [100, 100, 100]);
        assert_eq!(unpack_kind_footprint_mat(splats2[0].cov1_kind[3]).3, 0);
    }

    #[test]
    fn projection_decal_builtin_stamp_and_surface_coat() {
        let mut splats = vec![
            test_splat(Vec3::new(0.0, 0.0, 0.0), Vec3::Z, [80, 80, 90]),
            test_splat(Vec3::new(0.0, 0.5, 0.0), Vec3::Y, [80, 80, 90]),
        ];
        let mut layer = SplatPaintLayerComp::default();
        layer.push_op(PaintOp::ProjectionDecal {
            origin: [0.0, 0.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            half_extents: [0.4, 0.4, 0.4],
            normal_fade_cos: 0.25,
            source_uri: None,
            builtin_stamp: Some(BuiltInStamp::Star),
            tint: [60, 230, 255],
            opacity: 1.0,
            blend: PaintBlendMode::Replace,
            pixel_nearest: true,
            ramp_id: None,
            footprint: None,
            material_slot: Some(3),
        });
        layer.push_op(PaintOp::SurfaceCoat {
            axis: [0.0, 1.0, 0.0],
            min_dot: 0.7,
            max_dot: 1.0,
            min_y: None,
            max_y: None,
            color: [240, 248, 255],
            opacity: 1.0,
            noise_strength: 0.0,
            seed: 1,
            ramp_id: None,
            footprint: None,
            material_slot: Some(4),
        });
        apply_paint_layer_to_splats(&mut splats, &layer, |_| None);
        assert_eq!(unpack_rgb_ramp(splats[0].cov0_color[3]).0, [60, 230, 255]);
        assert_eq!(unpack_kind_footprint_mat(splats[0].cov1_kind[3]).3, 3);
        assert_eq!(unpack_rgb_ramp(splats[1].cov0_color[3]).0, [240, 248, 255]);
        assert_eq!(unpack_kind_footprint_mat(splats[1].cov1_kind[3]).3, 4);
    }

    #[test]
    fn palette_shading_models_and_nan_paint_ops_are_safe() {
        let palette = SplatPaintLayerComp::default().palette;
        assert_eq!(palette[3].name, "Frosted Crystal");
        assert_eq!(palette[3].shading_model, 4); // ClearCoat
        assert_eq!(palette[4].name, "Velvet Moss");
        assert_eq!(palette[4].shading_model, 3); // TwoSidedFoliage

        let mut splats = vec![test_splat(Vec3::ZERO, Vec3::Z, [120, 130, 140])];
        let mut layer = SplatPaintLayerComp::default();
        layer.push_op(PaintOp::ProjectionDecal {
            origin: [0.0, 0.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            half_extents: [0.5, 0.5, 0.5],
            normal_fade_cos: f32::NAN,
            source_uri: None,
            builtin_stamp: Some(BuiltInStamp::Star),
            tint: [255, 0, 0],
            opacity: f32::NAN,
            blend: PaintBlendMode::Replace,
            pixel_nearest: true,
            ramp_id: None,
            footprint: None,
            material_slot: Some(1),
        });
        layer.push_op(PaintOp::SurfaceCoat {
            axis: [0.0, 0.0, 1.0],
            min_dot: f32::NAN,
            max_dot: 1.0,
            min_y: None,
            max_y: None,
            color: [0, 255, 0],
            opacity: 1.0,
            noise_strength: f32::NAN,
            seed: 0,
            ramp_id: None,
            footprint: None,
            material_slot: Some(2),
        });
        apply_paint_layer_to_splats(&mut splats, &layer, |_| None);
        assert_eq!(unpack_rgb_ramp(splats[0].cov0_color[3]).0, [120, 130, 140]);
        assert_eq!(unpack_kind_footprint_mat(splats[0].cov1_kind[3]).3, 0);
    }

    #[test]
    fn phase4_procedural_pattern_flow_direction_crop_slice_and_sculpt() {
        let mut splats = vec![
            test_splat(Vec3::new(0.0, 0.2, 0.0), Vec3::Y, [100, 100, 100]),
            test_splat(Vec3::new(0.3, 0.5, 0.0), Vec3::Y, [100, 100, 100]),
            test_splat(Vec3::new(2.5, 0.5, 0.0), Vec3::Y, [100, 100, 100]),
        ];

        // 1. K.surface ProceduralPattern (all 7 presets)
        for &preset in SurfacePatternPreset::ALL {
            let mut copy = splats.clone();
            let mut layer = SplatPaintLayerComp::default();
            layer.push_op(PaintOp::ProceduralPattern {
                preset,
                scale: 2.0,
                primary_color: [180, 90, 60],
                secondary_color: [240, 220, 180],
                opacity: 1.0,
                anisotropy_boost: 0.8,
                seed: 7,
                material_slot: None,
            });
            apply_paint_layer_to_splats(&mut copy, &layer, |_| None);
            assert!(copy.iter().all(|s| s.position().is_finite()));
        }

        // 2. S.brush FlowDirection rotates tangential covariance cleanly
        let cov_before = splats[0].cov0_color[0..3].to_vec();
        let mut flow_layer = SplatPaintLayerComp::default();
        flow_layer.push_op(PaintOp::FlowDirection {
            dabs: vec![PaintDab {
                pos: [0.0, 0.2, 0.0],
                normal: [0.0, 1.0, 0.0],
                radius: 0.8,
            }],
            stroke_dir: [1.0, 0.0, 0.3],
            anisotropy: 3.0,
            strength: 1.0,
        });
        apply_paint_layer_to_splats(&mut splats, &flow_layer, |_| None);
        assert_ne!(splats[0].cov0_color[0..3], cov_before[..], "FlowDirection must reshape splat covariance");

        // 3. Non-destructive CropSlice hides out-of-bounds splat #2
        let mut crop_layer = SplatPaintLayerComp::default();
        crop_layer.push_op(PaintOp::CropSlice {
            use_aabb: true,
            aabb_min: [-1.0, -1.0, -1.0],
            aabb_max: [1.0, 1.0, 1.0],
            use_plane: false,
            plane_origin: [0.0; 3],
            plane_normal: [0.0, 1.0, 0.0],
        });
        apply_paint_layer_to_splats(&mut splats, &crop_layer, |_| None);
        assert!(splats[0].pos_density[3] > 0.5);
        assert_eq!(splats[2].pos_density[3], 0.0, "Out-of-AABB splat must be cropped");

        // 4. SculptDisplace Grab pulls splat #0 upward
        let y_before = splats[0].pos_density[1];
        let mut sculpt_layer = SplatPaintLayerComp::default();
        sculpt_layer.push_op(PaintOp::SculptDisplace {
            kind: SplatSculptKind::Grab,
            center: [0.0, 0.2, 0.0],
            radius: 0.6,
            delta: [0.0, 0.4, 0.0],
            strength: 1.0,
        });
        apply_paint_layer_to_splats(&mut splats, &sculpt_layer, |_| None);
        assert!(splats[0].pos_density[1] > y_before + 0.15, "Grab sculpt must move splat");
    }
}
