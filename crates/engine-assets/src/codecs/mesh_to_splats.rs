//! Ink Studio-inspired surface sampler (`TriangleMesh -> SplatGpu`) and inverse micro-mesh
//! generator (`SplatGpu -> TriangleMesh`) for universal `.glb`/`.gltf`/`.obj` interoperability.

use crate::codecs::{AssetImportOptions, CoordSystem, convert_pos, splat_to_gaussian};
use engine_splat::types::{
    AnimMode, FootprintShape, GSTEX_FLAG_ALPHA_MASK, GSTEX_FLAG_HAS_ALBEDO, GSTEX_FLAG_HAS_NORMAL,
    GSTEX_FLAG_HAS_ORM, GstexMaterialLayer, SplatGpu, SplatGstexData, SplatGstexUvGpu,
    SplatPbrData, WorldBuffer, canonical_splat_onb, covariance_from_basis,
    pack_kind_footprint_mat, pack_normal_oct12_anim, tangent_basis, unpack_normal_anim,
    unpack_normal_oct12_anim,
};
use glam::{Mat3, Vec2, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

/// UV texture wrap mode mapping glTF 2.0 `sampler.wrapS` / `wrapT`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureWrap {
    #[default]
    Repeat,
    ClampToEdge,
    MirroredRepeat,
}

impl TextureWrap {
    pub fn from_gltf(val: u64) -> Self {
        match val {
            33071 => Self::ClampToEdge,
            33648 => Self::MirroredRepeat,
            _ => Self::Repeat,
        }
    }

    #[inline]
    pub fn apply(self, t: f32) -> f32 {
        if !t.is_finite() {
            return 0.0;
        }
        match self {
            Self::Repeat => t.rem_euclid(1.0),
            Self::ClampToEdge => t.clamp(0.0, 1.0),
            Self::MirroredRepeat => {
                let period = t.rem_euclid(2.0);
                if period > 1.0 { 2.0 - period } else { period }
            }
        }
    }
}

/// UV transform matching Khronos `KHR_texture_transform` (`T * R * S`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct UvTransform {
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
    pub tex_coord: u8,
}

impl Default for UvTransform {
    fn default() -> Self {
        Self {
            offset: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation: 0.0,
            tex_coord: 0,
        }
    }
}

impl UvTransform {
    #[inline]
    pub fn apply(self, uv: Vec2) -> Vec2 {
        let su = uv.x * self.scale[0];
        let sv = uv.y * self.scale[1];
        if self.rotation.abs() <= 1e-7 {
            Vec2::new(su + self.offset[0], sv + self.offset[1])
        } else {
            let (s, c) = self.rotation.sin_cos();
            Vec2::new(
                su * c + sv * s + self.offset[0],
                -su * s + sv * c + self.offset[1],
            )
        }
    }
}

/// glTF 2.0 material alpha mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AlphaMode {
    #[default]
    Opaque,
    Mask,
    Blend,
}

/// Texture binding pairing a shared decoded image with wrap modes and UV transform.
#[derive(Clone, Debug)]
pub struct TextureBinding {
    pub image: Arc<TextureImage>,
    pub wrap_s: TextureWrap,
    pub wrap_t: TextureWrap,
    pub transform: UvTransform,
}

impl TextureBinding {
    pub fn from_image(image: TextureImage) -> Self {
        Self {
            image: Arc::new(image),
            wrap_s: TextureWrap::Repeat,
            wrap_t: TextureWrap::Repeat,
            transform: UvTransform::default(),
        }
    }

    pub fn from_arc(image: Arc<TextureImage>) -> Self {
        Self {
            image,
            wrap_s: TextureWrap::Repeat,
            wrap_t: TextureWrap::Repeat,
            transform: UvTransform::default(),
        }
    }

    #[inline]
    pub fn sample(&self, uv0: Vec2, uv1: Vec2) -> [f32; 4] {
        let base_uv = if self.transform.tex_coord == 1 { uv1 } else { uv0 };
        let t_uv = self.transform.apply(base_uv);
        self.image.sample_uv_wrapped(t_uv, self.wrap_s, self.wrap_t)
    }
}

/// Trait allowing `gltf_codec` (or callers) to lazily allocate per-splat quantized PBR material slots.
pub trait MrMaterialSlotResolver {
    fn resolve_mr_slot(&mut self, gltf_mat_idx: usize, metallic_bin: u8, roughness_bin: u8) -> u16;
}

/// Decoded RGBA8 image buffer used for UV texture sampling during mesh-to-splat baking.
#[derive(Clone, Debug)]
pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl TextureImage {
    /// Decode any supported raster image format (PNG, JPEG, WebP, BMP) into RGBA8.
    pub fn from_image_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_image_bytes_resized(bytes, u32::MAX)
    }

    /// Decode any supported raster image format (PNG, JPEG, WebP, BMP, or DDS including BC1-BC7)
    /// and downscale with triangle filtering if either dimension exceeds `max_dim`.
    pub fn from_image_bytes_resized(bytes: &[u8], max_dim: u32) -> Result<Self, String> {
        let mut img = if bytes.starts_with(b"DDS ") {
            decode_dds_to_dynamic_image(bytes)?
        } else {
            image::load_from_memory(bytes)
                .map_err(|e| format!("Failed to decode image texture: {e}"))?
        };
        let cap = max_dim.max(16);
        if img.width() > cap || img.height() > cap {
            img = img.resize(cap, cap, image::imageops::FilterType::Triangle);
        }
        let rgba = img.to_rgba8();
        Ok(Self {
            width: rgba.width(),
            height: rgba.height(),
            rgba: rgba.into_raw(),
        })
    }

    pub fn from_png_bytes(bytes: &[u8]) -> Result<Self, String> {
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
            .map_err(|e| format!("Failed to decode PNG texture: {e}"))?
            .to_rgba8();
        Ok(Self {
            width: img.width(),
            height: img.height(),
            rgba: img.into_raw(),
        })
    }

    /// Bilinear repeat-wrapped sample at normalized `(u, v)` returning linear/sRGB `[r, g, b, a]` in `0..=1`.
    pub fn sample_uv(&self, uv: Vec2) -> [f32; 4] {
        self.sample_uv_wrapped(uv, TextureWrap::Repeat, TextureWrap::Repeat)
    }

    /// Bilinear wrap-mode-aware sample at normalized `(u, v)` returning `[r, g, b, a]` in `0..=1`.
    pub fn sample_uv_wrapped(&self, uv: Vec2, wrap_s: TextureWrap, wrap_t: TextureWrap) -> [f32; 4] {
        let Some(min_bytes) = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(4))
        else {
            return [1.0; 4];
        };
        if self.width == 0 || self.height == 0 || self.rgba.len() < min_bytes {
            return [1.0; 4];
        }
        let u = wrap_s.apply(uv.x);
        let v = wrap_t.apply(uv.y);
        let fx = u * (self.width as f32 - 1.0).max(0.0);
        let fy = v * (self.height as f32 - 1.0).max(0.0);
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let fetch = |x: u32, y: u32| -> [f32; 4] {
            let idx = ((y * self.width + x) * 4) as usize;
            [
                self.rgba[idx] as f32 / 255.0,
                self.rgba[idx + 1] as f32 / 255.0,
                self.rgba[idx + 2] as f32 / 255.0,
                self.rgba[idx + 3] as f32 / 255.0,
            ]
        };
        let c00 = fetch(x0, y0);
        let c10 = fetch(x1, y0);
        let c01 = fetch(x0, y1);
        let c11 = fetch(x1, y1);
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }
}

/// Generic indexed triangle mesh primitive in SplaX Y-up space ready for surface splat baking.
#[derive(Clone, Debug)]
pub struct MeshPrimitive {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Optional per-vertex world-space tangents `[tx, ty, tz, handedness_w]` (`TANGENT`).
    pub tangents: Vec<[f32; 4]>,
    pub uvs: Vec<Vec2>,
    /// Optional secondary UV channel (`TEXCOORD_1`).
    pub uvs1: Vec<Vec2>,
    pub colors: Vec<[f32; 4]>,
    /// Optional per-vertex 4-bone joint indices (`JOINTS_0`).
    pub joints: Vec<[u16; 4]>,
    /// Optional per-vertex 4-bone skinning weights (`WEIGHTS_0`).
    pub weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub base_color: [f32; 4],
    pub texture: Option<TextureBinding>,
    /// Optional tangent-space normal map (`normalTexture`).
    pub normal_texture: Option<TextureBinding>,
    /// Normal map perturbation scale (`0.0` defaults to `1.0`).
    pub normal_scale: f32,
    /// Optional emissive mask/color texture (`emissiveTexture`).
    pub emissive_texture: Option<TextureBinding>,
    /// Linear emissive factor multiplying `emissive_texture` (defaults to `[1.0; 3]` if all zero).
    pub emissive_factor: [f32; 3],
    /// Optional glTF metallic-roughness texture (G = roughness, B = metallic).
    pub metallic_roughness_texture: Option<TextureBinding>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    /// Optional `KHR_materials_pbrSpecularGlossiness` specular-glossiness texture (RGB = specular, A = gloss).
    pub specular_glossiness_texture: Option<TextureBinding>,
    pub specular_factor: [f32; 3],
    pub glossiness_factor: f32,
    /// Optional `KHR_materials_clearcoat` clearcoat intensity texture (R channel).
    pub clearcoat_texture: Option<TextureBinding>,
    pub clearcoat_factor: f32,
    /// Optional `KHR_materials_transmission` transmission texture (R channel).
    pub transmission_texture: Option<TextureBinding>,
    pub transmission_factor: f32,
    /// Optional ambient occlusion texture (R channel).
    pub occlusion_texture: Option<TextureBinding>,
    pub occlusion_strength: f32,
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub gltf_material_idx: Option<usize>,
    /// Local GPU material table slot written into per-splat `local_mat_slot` (11-bit).
    pub material_slot: u16,
    /// Optional secondary material slot used for bright texels when `emissive_texture` is present.
    pub emissive_material_slot: Option<u16>,
}

impl Default for MeshPrimitive {
    fn default() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            tangents: Vec::new(),
            uvs: Vec::new(),
            uvs1: Vec::new(),
            colors: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            indices: Vec::new(),
            base_color: [0.0; 4],
            texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            emissive_texture: None,
            emissive_factor: [0.0; 3],
            metallic_roughness_texture: None,
            metallic_factor: 0.0,
            roughness_factor: 0.0,
            specular_glossiness_texture: None,
            specular_factor: [0.0; 3],
            glossiness_factor: 0.0,
            clearcoat_texture: None,
            clearcoat_factor: 0.0,
            transmission_texture: None,
            transmission_factor: 0.0,
            occlusion_texture: None,
            occlusion_strength: 0.0,
            alpha_mode: AlphaMode::default(),
            alpha_cutoff: 0.0,
            double_sided: false,
            gltf_material_idx: None,
            material_slot: 0,
            emissive_material_slot: None,
        }
    }
}

/// Merge 3 vertices' 4-bone skinning influences with barycentric weights into the top-4 normalized pair.
fn blend_triangle_skin_weights(
    j0: [u16; 4],
    w0: [f32; 4],
    j1: [u16; 4],
    w1: [f32; 4],
    j2: [u16; 4],
    w2: [f32; 4],
    b0: f32,
    b1: f32,
    b2: f32,
) -> ([u16; 4], [f32; 4]) {
    let mut accum = [(0u16, 0.0f32); 12];
    let mut len = 0usize;
    let inputs = [(j0, w0, b0), (j1, w1, b1), (j2, w2, b2)];
    for (joints, weights, bary) in inputs {
        if !(bary.is_finite() && bary > 0.0) {
            continue;
        }
        for k in 0..4 {
            let w = weights[k];
            if !(w.is_finite() && w > 1e-6) {
                continue;
            }
            let contrib = w * bary;
            let joint = joints[k];
            if let Some(slot) = accum[..len].iter_mut().find(|(j, _)| *j == joint) {
                slot.1 += contrib;
            } else if len < 12 {
                accum[len] = (joint, contrib);
                len += 1;
            }
        }
    }
    if len == 0 {
        return ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    accum[..len].sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut out_j = [0u16; 4];
    let mut out_w = [0.0f32; 4];
    let mut sum = 0.0f32;
    let take = len.min(4);
    for i in 0..take {
        out_j[i] = accum[i].0;
        out_w[i] = accum[i].1;
        sum += accum[i].1;
    }
    if sum > 1e-6 {
        for w in &mut out_w[..take] {
            *w /= sum;
        }
    } else {
        out_w = [1.0, 0.0, 0.0, 0.0];
    }
    (out_j, out_w)
}

/// Compute a triangle's geometric tangent + handedness from position/UV deltas when `TANGENT` is absent.
fn triangle_uv_tangent(p0: Vec3, p1: Vec3, p2: Vec3, uv0: Vec2, uv1: Vec2, uv2: Vec2) -> Option<(Vec3, f32)> {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let duv1 = uv1 - uv0;
    let duv2 = uv2 - uv0;
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if !det.is_finite() || det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let t = (e1 * duv2.y - e2 * duv1.y) * inv;
    let b = (e2 * duv1.x - e1 * duv2.x) * inv;
    let t_norm = t.normalize_or_zero();
    if t_norm.length_squared() < 1e-4 {
        return None;
    }
    let face_n = e1.cross(e2).normalize_or_zero();
    let sign = if face_n.cross(t_norm).dot(b) < 0.0 { -1.0 } else { 1.0 };
    Some((t_norm, sign))
}

/// P0: Compute exact 3D surface position derivatives `(dp/du, dp/dv)` on a triangle for UV-gradient
/// edge-aligned anisotropic covariance fitting.
fn triangle_uv_partials(p0: Vec3, p1: Vec3, p2: Vec3, uv0: Vec2, uv1: Vec2, uv2: Vec2) -> Option<(Vec3, Vec3)> {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let duv1 = uv1 - uv0;
    let duv2 = uv2 - uv0;
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if !det.is_finite() || det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let dp_du = (e1 * duv2.y - e2 * duv1.y) * inv;
    let dp_dv = (e2 * duv1.x - e1 * duv2.x) * inv;
    if dp_du.is_finite() && dp_dv.is_finite() {
        Some((dp_du, dp_dv))
    } else {
        None
    }
}

/// P0 + InstantGS Section 3.3: 9-tap (`3x3` barycentric + edge midpoint) probe & structure-tensor
/// texture frequency score in `[0, 1]` across a triangle's UV footprint (catches interior stripes/decals
/// missed by 4-tap vertex checks while keeping the exact two-pass `max_splats` budget deterministic!).
#[inline]
fn triangle_texture_gradient_score(
    tex: &TextureBinding,
    uv0: Vec2,
    uv1: Vec2,
    uv2: Vec2,
    uv1_0: Vec2,
    uv1_1: Vec2,
    uv1_2: Vec2,
) -> f32 {
    const BARY_9: [[f32; 3]; 9] = [
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.0, 0.5],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.0, 0.5, 0.5],
        [0.60, 0.20, 0.20],
        [0.20, 0.60, 0.20],
        [0.20, 0.20, 0.60],
    ];
    let mut taps = [[0.0f32; 3]; 9];
    for (i, b) in BARY_9.iter().enumerate() {
        let u = uv0 * b[0] + uv1 * b[1] + uv2 * b[2];
        let v = uv1_0 * b[0] + uv1_1 * b[1] + uv1_2 * b[2];
        let s = tex.sample(u, v);
        taps[i] = [s[0], s[1], s[2]];
    }
    let cc = taps[4];
    let mut max_d = 0.0f32;
    for i in 0..9 {
        let a = taps[i];
        let dc = ((a[0] - cc[0]).powi(2) + (a[1] - cc[1]).powi(2) + (a[2] - cc[2]).powi(2)).sqrt();
        max_d = max_d.max(dc);
    }
    for &(i, j) in &[(0usize, 2usize), (2, 5), (0, 3), (1, 3)] {
        let a = taps[i];
        let b = taps[j];
        let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
        max_d = max_d.max(d);
    }
    let (_nx, _ny, st_energy) = engine_splat::prune_refine::structure_tensor_principal_axis_3x3(&taps);
    ((max_d.max(st_energy * 1.15)) / 1.25).clamp(0.0, 1.0)
}

/// P0 + InstantGS: Estimate local 2D texture structure-tensor principal gradient `(g_u, g_v, mag)`
/// around `(uv0, uv1)` over a `3x3` texel neighborhood (prevents 1-texel checkerboard cancellation!).
#[inline]
fn sample_local_texture_gradient(tex: &TextureBinding, uv0: Vec2, uv1: Vec2) -> (f32, f32, f32) {
    let du = (1.0 / tex.image.width.max(16) as f32).max(1e-4);
    let dv = (1.0 / tex.image.height.max(16) as f32).max(1e-4);
    let mut taps = [[0.0f32; 3]; 9];
    let mut k = 0usize;
    for dy in [-1.0f32, 0.0, 1.0] {
        for dx in [-1.0f32, 0.0, 1.0] {
            let off = Vec2::new(dx * du, dy * dv);
            let s = tex.sample(uv0 + off, uv1 + off);
            taps[k] = [s[0], s[1], s[2]];
            k += 1;
        }
    }
    engine_splat::prune_refine::structure_tensor_principal_axis_3x3(&taps)
}

/// Bake one or more `MeshPrimitive`s into a stylized or soft-Gaussian `WorldBuffer` using
/// curvature-adaptive low-discrepancy surface sampling (R2 quasirandom sequence).
pub fn bake_mesh_primitives_to_splats(
    name: impl Into<String>,
    primitives: &[MeshPrimitive],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    bake_mesh_primitives_with_materials(name, primitives, opts, None)
}

/// Quantize a 3D position into an integer grid cell for topological edge adjacency detection.
#[inline]
fn quantize_edge_pos(p: Vec3, inv_step: f32) -> [i64; 3] {
    [
        (p.x * inv_step).round() as i64,
        (p.y * inv_step).round() as i64,
        (p.z * inv_step).round() as i64,
    ]
}

#[inline]
fn ordered_edge_key(a: [i64; 3], b: [i64; 3]) -> ([i64; 3], [i64; 3]) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Half-plane constraint in a triangle's plane representing a coplanar UV or material seam edge:
/// valid interior points satisfy `(p - origin).dot(inward_normal) >= 0`.
#[derive(Copy, Clone, Debug)]
struct CoplanarSeamWall {
    origin: Vec3,
    inward_normal: Vec3,
    edge_dir: Vec3,
}

struct CoplanarSeamIndex {
    walls: Vec<CoplanarSeamWall>,
    tri_ranges: Vec<Vec<(u32, u8)>>,
}

impl CoplanarSeamIndex {
    fn empty(num_prims: usize) -> Self {
        Self {
            walls: Vec::new(),
            tri_ranges: vec![Vec::new(); num_prims],
        }
    }

    #[inline]
    fn tri_walls(&self, prim_idx: usize, tri_idx: usize) -> &[CoplanarSeamWall] {
        let Some(&(start, len)) = self
            .tri_ranges
            .get(prim_idx)
            .and_then(|v| v.get(tri_idx))
        else {
            return &[];
        };
        if len == 0 {
            return &[];
        }
        let s = start as usize;
        let e = s + len as usize;
        self.walls.get(s..e).unwrap_or(&[])
    }
}

#[inline]
fn wrapped_uv_axis_diff(a: f32, b: f32, wrap: TextureWrap) -> f32 {
    if !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    match wrap {
        TextureWrap::Repeat => {
            let d = (a - b).rem_euclid(1.0);
            d.min(1.0 - d)
        }
        TextureWrap::MirroredRepeat => (wrap.apply(a) - wrap.apply(b)).abs(),
        TextureWrap::ClampToEdge => (a.clamp(0.0, 1.0) - b.clamp(0.0, 1.0)).abs(),
    }
}

#[inline]
fn prim_primary_uv_spec(prim: &MeshPrimitive) -> (bool, UvTransform, TextureWrap, TextureWrap) {
    let (xf, ws, wt) = prim
        .texture
        .as_ref()
        .or(prim.normal_texture.as_ref())
        .or(prim.metallic_roughness_texture.as_ref())
        .map(|t| (t.transform, t.wrap_s, t.wrap_t))
        .unwrap_or((UvTransform::default(), TextureWrap::Repeat, TextureWrap::Repeat));
    let has_uv = if xf.tex_coord == 1 {
        prim.uvs1.len() == prim.positions.len()
    } else {
        prim.uvs.len() == prim.positions.len()
    };
    (has_uv, xf, ws, wt)
}

#[inline]
fn make_coplanar_seam_wall(
    pa: Vec3,
    pb: Vec3,
    interior_pt: Vec3,
    face_n: Vec3,
) -> Option<CoplanarSeamWall> {
    let edge_dir = (pb - pa).normalize_or_zero();
    if edge_dir.length_squared() < 1e-6 {
        return None;
    }
    let mut inward = face_n.cross(edge_dir).normalize_or_zero();
    if inward.length_squared() < 1e-6 {
        return None;
    }
    let signed = (interior_pt - pa).dot(inward);
    if signed.abs() <= 1e-5 {
        return None;
    }
    if signed < 0.0 {
        inward = -inward;
    }
    Some(CoplanarSeamWall {
        origin: pa,
        inward_normal: inward,
        edge_dir,
    })
}

/// Detect coplanar UV-discontinuous and cross-material shared edges across one or more primitives,
/// and propagate convex opposite-wall constraints across internal quad diagonals so
/// narrow strip quads (e.g. floor mortar strips) know both sides of the strip.
fn detect_coplanar_uv_seam_walls(primitives: &[MeshPrimitive], inv_step: f32) -> CoplanarSeamIndex {
    const COPLANAR_COS: f32 = 0.90;
    const UV_SEAM_THRESH: f32 = 0.015;
    const MAX_WALLS_PER_TRI: usize = 6;
    const MAX_PRIM_TRIS: usize = 250_000;

    #[derive(Copy, Clone)]
    struct EdgeIncident {
        prim_idx: u32,
        tri_idx: u32,
        edge_idx: u8,
        face_n: Vec3,
        uv_lo: Vec2,
        uv_hi: Vec2,
        has_uv: bool,
        mat_key: (Option<usize>, usize),
    }

    let total_tris: usize = primitives.iter().map(|p| p.indices.len() / 3).sum();
    if total_tris == 0 {
        return CoplanarSeamIndex::empty(primitives.len());
    }

    let prim_specs: Vec<(bool, UvTransform, TextureWrap, TextureWrap, (Option<usize>, usize))> =
        primitives
            .iter()
            .map(|p| {
                let (has_uv, xf, ws, wt) = prim_primary_uv_spec(p);
                let tex_ptr = p
                    .texture
                    .as_ref()
                    .map(|t| Arc::as_ptr(&t.image) as usize)
                    .unwrap_or(0);
                (has_uv, xf, ws, wt, (p.gltf_material_idx, tex_ptr))
            })
            .collect();

    let mut edges: HashMap<([i64; 3], [i64; 3]), Vec<EdgeIncident>> =
        HashMap::with_capacity(total_tris.min(250_000) * 2);

    for (prim_idx, prim) in primitives.iter().enumerate() {
        let tri_count = prim.indices.len() / 3;
        if tri_count > MAX_PRIM_TRIS {
            continue;
        }
        let (has_uv, xf, _, _, mat_key) = prim_specs[prim_idx];
        let uv_slice = if xf.tex_coord == 1 {
            &prim.uvs1
        } else {
            &prim.uvs
        };
        for t in 0..tri_count {
            let i0 = prim.indices[t * 3] as usize;
            let i1 = prim.indices[t * 3 + 1] as usize;
            let i2 = prim.indices[t * 3 + 2] as usize;
            if i0 >= prim.positions.len()
                || i1 >= prim.positions.len()
                || i2 >= prim.positions.len()
            {
                continue;
            }
            let ps = [prim.positions[i0], prim.positions[i1], prim.positions[i2]];
            if !ps[0].is_finite() || !ps[1].is_finite() || !ps[2].is_finite() {
                continue;
            }
            let fnrm = (ps[1] - ps[0]).cross(ps[2] - ps[0]).normalize_or_zero();
            if fnrm.length_squared() < 1e-6 {
                continue;
            }
            let qs = [
                quantize_edge_pos(ps[0], inv_step),
                quantize_edge_pos(ps[1], inv_step),
                quantize_edge_pos(ps[2], inv_step),
            ];
            let uvs = if has_uv {
                [
                    xf.apply(uv_slice[i0]),
                    xf.apply(uv_slice[i1]),
                    xf.apply(uv_slice[i2]),
                ]
            } else {
                [Vec2::ZERO; 3]
            };
            for (edge_idx, (a, b)) in [(0usize, 1usize), (1, 2), (2, 0)].into_iter().enumerate() {
                if qs[a] == qs[b] {
                    continue;
                }
                let (key, uv_lo, uv_hi) = if qs[a] <= qs[b] {
                    ((qs[a], qs[b]), uvs[a], uvs[b])
                } else {
                    ((qs[b], qs[a]), uvs[b], uvs[a])
                };
                let list = edges.entry(key).or_default();
                if list.len() < 8 {
                    list.push(EdgeIncident {
                        prim_idx: prim_idx as u32,
                        tri_idx: t as u32,
                        edge_idx: edge_idx as u8,
                        face_n: fnrm,
                        uv_lo,
                        uv_hi,
                        has_uv,
                        mat_key,
                    });
                }
            }
        }
    }

    let mut own_seam_mask: Vec<Vec<u8>> = primitives
        .iter()
        .map(|p| vec![0u8; p.indices.len() / 3])
        .collect();
    let mut internal_adj: Vec<Vec<[i32; 3]>> = primitives
        .iter()
        .map(|p| vec![[-1i32; 3]; p.indices.len() / 3])
        .collect();

    for inc in edges.values() {
        if inc.len() < 2 {
            continue;
        }
        for i in 0..inc.len() {
            let a = inc[i];
            let (_, _, ws_a, wt_a, _) = prim_specs[a.prim_idx as usize];
            let mut is_seam = false;
            let mut single_coplanar_mate: Option<EdgeIncident> = None;
            let mut coplanar_count = 0usize;
            for (j, &b) in inc.iter().enumerate() {
                if i == j || a.face_n.dot(b.face_n) <= COPLANAR_COS {
                    continue;
                }
                coplanar_count += 1;
                single_coplanar_mate = Some(b);
                if a.mat_key != b.mat_key {
                    is_seam = true;
                } else if a.has_uv && b.has_uv {
                    let d_lo_u = wrapped_uv_axis_diff(a.uv_lo.x, b.uv_lo.x, ws_a);
                    let d_lo_v = wrapped_uv_axis_diff(a.uv_lo.y, b.uv_lo.y, wt_a);
                    let d_hi_u = wrapped_uv_axis_diff(a.uv_hi.x, b.uv_hi.x, ws_a);
                    let d_hi_v = wrapped_uv_axis_diff(a.uv_hi.y, b.uv_hi.y, wt_a);
                    if d_lo_u.max(d_lo_v).max(d_hi_u).max(d_hi_v) > UV_SEAM_THRESH {
                        is_seam = true;
                    }
                }
            }
            if is_seam {
                own_seam_mask[a.prim_idx as usize][a.tri_idx as usize] |= 1u8 << a.edge_idx;
            } else if coplanar_count == 1 {
                if let Some(b) = single_coplanar_mate {
                    if a.prim_idx == b.prim_idx {
                        internal_adj[a.prim_idx as usize][a.tri_idx as usize][a.edge_idx as usize] =
                            b.tri_idx as i32;
                    }
                }
            }
        }
    }

    let mut walls = Vec::new();
    let mut tri_ranges: Vec<Vec<(u32, u8)>> = Vec::with_capacity(primitives.len());

    for (prim_idx, prim) in primitives.iter().enumerate() {
        let tri_count = prim.indices.len() / 3;
        let mut ranges = vec![(0u32, 0u8); tri_count];
        let masks = &own_seam_mask[prim_idx];
        let adjs = &internal_adj[prim_idx];

        for t in 0..tri_count {
            let own_mask = masks[t];
            let adj_t = adjs[t];
            let has_neighbor_seam = adj_t
                .iter()
                .any(|&nt| nt >= 0 && masks[nt as usize] != 0);
            if own_mask == 0 && !has_neighbor_seam {
                continue;
            }
            let i0 = prim.indices[t * 3] as usize;
            let i1 = prim.indices[t * 3 + 1] as usize;
            let i2 = prim.indices[t * 3 + 2] as usize;
            if i0 >= prim.positions.len()
                || i1 >= prim.positions.len()
                || i2 >= prim.positions.len()
            {
                continue;
            }
            let ps = [prim.positions[i0], prim.positions[i1], prim.positions[i2]];
            let fnrm = (ps[1] - ps[0]).cross(ps[2] - ps[0]).normalize_or_zero();
            if fnrm.length_squared() < 1e-6 {
                continue;
            }
            let centroid = (ps[0] + ps[1] + ps[2]) * (1.0 / 3.0);
            let start = walls.len() as u32;

            let push_unique = |walls: &mut Vec<CoplanarSeamWall>, start: u32, w: CoplanarSeamWall| {
                let slice = &walls[start as usize..];
                if slice.len() >= MAX_WALLS_PER_TRI {
                    return;
                }
                let dup = slice.iter().any(|existing| {
                    existing.inward_normal.dot(w.inward_normal) > 0.995
                        && (w.origin - existing.origin)
                            .dot(existing.inward_normal)
                            .abs()
                            < 1e-4
                });
                if !dup {
                    walls.push(w);
                }
            };

            // 1. Triangle's own coplanar UV/material seam edges.
            for (e_idx, (a, b, opp)) in [(0usize, 1usize, 2usize), (1, 2, 0), (2, 0, 1)]
                .into_iter()
                .enumerate()
            {
                if (own_mask & (1u8 << e_idx)) != 0 {
                    if let Some(w) = make_coplanar_seam_wall(ps[a], ps[b], ps[opp], fnrm) {
                        push_unique(&mut walls, start, w);
                    }
                }
            }

            // 2. Propagate convex seam walls across internal same-chart coplanar edges (e.g. quad diagonals)
            //    so a narrow strip triangle knows the opposite wall of its strip quad.
            for &nt_i32 in &adj_t {
                if nt_i32 < 0 {
                    continue;
                }
                let nt = nt_i32 as usize;
                let nmask = masks[nt];
                if nmask == 0 {
                    continue;
                }
                let j0 = prim.indices[nt * 3] as usize;
                let j1 = prim.indices[nt * 3 + 1] as usize;
                let j2 = prim.indices[nt * 3 + 2] as usize;
                if j0 >= prim.positions.len()
                    || j1 >= prim.positions.len()
                    || j2 >= prim.positions.len()
                {
                    continue;
                }
                let nps = [prim.positions[j0], prim.positions[j1], prim.positions[j2]];
                let nfn = (nps[1] - nps[0]).cross(nps[2] - nps[0]).normalize_or_zero();
                if nfn.length_squared() < 1e-6 {
                    continue;
                }
                for (ae_idx, (a, b, opp)) in [(0usize, 1usize, 2usize), (1, 2, 0), (2, 0, 1)]
                    .into_iter()
                    .enumerate()
                {
                    if (nmask & (1u8 << ae_idx)) == 0 {
                        continue;
                    }
                    let Some(w) = make_coplanar_seam_wall(nps[a], nps[b], nps[opp], nfn) else {
                        continue;
                    };
                    // Only inherit neighbor seam walls when the entire triangle lies on the interior
                    // half-plane of `w`, preventing false clipping across concave reflex UV corners.
                    let c_dist = (centroid - w.origin).dot(w.inward_normal);
                    if c_dist > 1e-4
                        && ps
                            .iter()
                            .all(|&v| (v - w.origin).dot(w.inward_normal) >= -1e-4)
                    {
                        push_unique(&mut walls, start, w);
                    }
                }
            }

            let count = (walls.len() as u32 - start).min(u8::MAX as u32) as u8;
            ranges[t] = (start, count);
        }

        tri_ranges.push(ranges);
    }

    CoplanarSeamIndex { walls, tri_ranges }
}

/// Align and clamp a splat's tangent-plane ellipse against nearby coplanar UV/material seam walls
/// so neither side's visible footprint (`k_vis_fit * r`) spills across the seam boundary.
#[allow(clippy::too_many_arguments)]
fn constrain_ellipse_to_seam_walls(
    pos: Vec3,
    n_e: Vec3,
    t1: Vec3,
    t2: Vec3,
    r1: f32,
    r2: f32,
    walls: &[CoplanarSeamWall],
    k_vis_fit: f32,
    tri_radius_tangent: f32,
    max_aspect: f32,
    long_len: f32,
) -> (Vec3, Vec3, f32, f32) {
    if walls.is_empty() {
        return (t1, t2, r1, r2);
    }
    let max_reach = k_vis_fit * r1.max(r2);
    let mut best_wall: Option<(usize, f32)> = None;
    for (idx, w) in walls.iter().enumerate() {
        let d = (pos - w.origin).dot(w.inward_normal);
        if d >= -1e-4 && d < max_reach {
            let d_pos = d.max(0.0);
            if best_wall.is_none_or(|(_, cur)| d_pos < cur) {
                best_wall = Some((idx, d_pos));
            }
        }
    }
    let Some((best_idx, best_d)) = best_wall else {
        return (t1, t2, r1, r2);
    };

    let bw = walls[best_idx];
    let e_proj = bw.edge_dir - n_e * bw.edge_dir.dot(n_e);
    let t1_new = e_proj.normalize_or_zero();
    if t1_new.length_squared() < 1e-4 {
        return (t1, t2, r1, r2);
    }
    let t2_new = n_e.cross(t1_new).normalize_or_zero();
    if t2_new.length_squared() < 1e-4 {
        return (t1, t2, r1, r2);
    }

    let r1_proj = ((r1 * t1.dot(t1_new)).powi(2) + (r2 * t2.dot(t1_new)).powi(2)).sqrt();
    let r2_proj = ((r1 * t1.dot(t2_new)).powi(2) + (r2 * t2.dot(t2_new)).powi(2)).sqrt();
    let max_r1 = (tri_radius_tangent * max_aspect.sqrt())
        .min(long_len * 0.65)
        .max(tri_radius_tangent.min(long_len * 0.65))
        .max(1e-4);
    let mut r1_cur = r1_proj.max(tri_radius_tangent).min(max_r1).max(1e-4);
    let mut r2_cur = r2_proj.max(1e-4);

    let r2_cap = (best_d / k_vis_fit).max(1e-4);
    if r2_cur > r2_cap {
        let boost = (r2_cur / r2_cap).sqrt().clamp(1.0, 1.45);
        r1_cur = (r1_cur * boost).min(max_r1).max(1e-4);
        r2_cur = r2_cap;
    }

    for (idx, w) in walls.iter().enumerate() {
        if idx == best_idx {
            continue;
        }
        let d = (pos - w.origin).dot(w.inward_normal).max(0.0);
        let m_proj = w.inward_normal - n_e * w.inward_normal.dot(n_e);
        let m = m_proj.normalize_or_zero();
        if m.length_squared() < 1e-4 {
            continue;
        }
        let c1 = t1_new.dot(m).abs();
        let c2 = t2_new.dot(m).abs();
        let target = (d / k_vis_fit).max(1e-4);
        let cur_reach = ((r1_cur * c1).powi(2) + (r2_cur * c2).powi(2)).sqrt();
        if cur_reach > target {
            if c1 > c2 && (r2_cur * c2) < target {
                let rem = (target * target - (r2_cur * c2).powi(2)).max(0.0).sqrt();
                r1_cur = (rem / c1.max(1e-5)).max(1e-4);
            } else if c2 >= c1 && (r1_cur * c1) < target {
                let rem = (target * target - (r1_cur * c1).powi(2)).max(0.0).sqrt();
                r2_cur = (rem / c2.max(1e-5)).max(1e-4);
            } else {
                let s = (target / cur_reach.max(1e-6)).clamp(1e-4, 1.0);
                r1_cur = (r1_cur * s).max(1e-4);
                r2_cur = (r2_cur * s).max(1e-4);
            }
        }
    }

    (t1_new, t2_new, r1_cur, r2_cur)
}

/// Detect hard dihedral creases (> 35°) and naked silhouette boundaries across a primitive's triangles.
/// Returns a per-triangle `Vec<bool>` matching `0..(prim.indices.len() / 3)`.
fn detect_primitive_crease_triangles(prim: &MeshPrimitive, inv_step: f32) -> Vec<bool> {
    let tri_count = prim.indices.len() / 3;
    if tri_count == 0 {
        return Vec::new();
    }
    // Map undirected quantized edge -> (first_face_normal, incidence_count, is_hard_crease)
    let mut edges: HashMap<([i64; 3], [i64; 3]), (Vec3, u32, bool)> =
        HashMap::with_capacity(tri_count.min(200_000) * 2);
    const CREASE_COS: f32 = 0.819152; // cos(35 deg)

    for t in 0..tri_count {
        let i0 = prim.indices[t * 3] as usize;
        let i1 = prim.indices[t * 3 + 1] as usize;
        let i2 = prim.indices[t * 3 + 2] as usize;
        if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
            continue;
        }
        let p0 = prim.positions[i0];
        let p1 = prim.positions[i1];
        let p2 = prim.positions[i2];
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            continue;
        }
        let fnrm = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        if fnrm.length_squared() < 1e-6 {
            continue;
        }
        let q0 = quantize_edge_pos(p0, inv_step);
        let q1 = quantize_edge_pos(p1, inv_step);
        let q2 = quantize_edge_pos(p2, inv_step);
        for (a, b) in [(q0, q1), (q1, q2), (q2, q0)] {
            if a == b {
                continue;
            }
            let key = ordered_edge_key(a, b);
            edges
                .entry(key)
                .and_modify(|(n_first, count, crease)| {
                    *count += 1;
                    if n_first.dot(fnrm) < CREASE_COS {
                        *crease = true;
                    }
                })
                .or_insert((fnrm, 1, false));
        }
    }

    let mut flags = vec![false; tri_count];
    for t in 0..tri_count {
        let i0 = prim.indices[t * 3] as usize;
        let i1 = prim.indices[t * 3 + 1] as usize;
        let i2 = prim.indices[t * 3 + 2] as usize;
        if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
            continue;
        }
        let p0 = prim.positions[i0];
        let p1 = prim.positions[i1];
        let p2 = prim.positions[i2];
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            continue;
        }
        let q0 = quantize_edge_pos(p0, inv_step);
        let q1 = quantize_edge_pos(p1, inv_step);
        let q2 = quantize_edge_pos(p2, inv_step);
        for (a, b) in [(q0, q1), (q1, q2), (q2, q0)] {
            if a == b {
                continue;
            }
            if let Some(&(_, count, crease)) = edges.get(&ordered_edge_key(a, b)) {
                if count == 1 || crease {
                    flags[t] = true;
                    break;
                }
            }
        }
    }
    flags
}

/// Optional dirty-mesh preprocessing pass (`--fix-winding` and/or `--recompute-normals`)
/// run before crease detection and triangle sampling.
fn preprocess_mesh_primitive(
    prim: &mut MeshPrimitive,
    inv_pos_step: f32,
    fix_winding: bool,
    recompute_normals: bool,
) -> (usize, usize, usize) {
    use std::collections::VecDeque;

    let tri_count = prim.indices.len() / 3;
    if tri_count == 0 || prim.positions.is_empty() {
        return (0, 0, 0);
    }

    let mut components = 0usize;
    let mut flipped_tris = 0usize;
    let mut fixed_v_normals = 0usize;

    if fix_winding {
        // 1. Weld vertex indices by quantized 3D position so UV/crease-split seams share edges.
        let mut weld_map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(prim.positions.len());
        let mut weld_id: Vec<u32> = Vec::with_capacity(prim.positions.len());
        let mut next_wid = 0u32;
        for &p in &prim.positions {
            let key = if p.is_finite() {
                (
                    (p.x * inv_pos_step).round().clamp(-1e8, 1e8) as i32,
                    (p.y * inv_pos_step).round().clamp(-1e8, 1e8) as i32,
                    (p.z * inv_pos_step).round().clamp(-1e8, 1e8) as i32,
                )
            } else {
                (0, 0, 0)
            };
            let wid = *weld_map.entry(key).or_insert_with(|| {
                let id = next_wid;
                next_wid += 1;
                id
            });
            weld_id.push(wid);
        }

        // 2. Build undirected edge -> incident `(tri_idx, forward_dir)` adjacency.
        let mut edge_tris: HashMap<(u32, u32), Vec<(usize, bool)>> =
            HashMap::with_capacity(tri_count * 2);
        let mut tri_edges: Vec<[(u32, u32, bool); 3]> = Vec::with_capacity(tri_count);
        for t in 0..tri_count {
            let i0 = prim.indices[t * 3] as usize;
            let i1 = prim.indices[t * 3 + 1] as usize;
            let i2 = prim.indices[t * 3 + 2] as usize;
            if i0 >= weld_id.len() || i1 >= weld_id.len() || i2 >= weld_id.len() {
                tri_edges.push([(0, 0, true); 3]);
                continue;
            }
            let w = [weld_id[i0], weld_id[i1], weld_id[i2]];
            let pairs = [(w[0], w[1]), (w[1], w[2]), (w[2], w[0])];
            let mut rec = [(0u32, 0u32, true); 3];
            for (k, (a, b)) in pairs.into_iter().enumerate() {
                if a == b {
                    continue;
                }
                let (key, fwd) = if a < b { ((a, b), true) } else { ((b, a), false) };
                rec[k] = (key.0, key.1, fwd);
                edge_tris.entry(key).or_default().push((t, fwd));
            }
            tri_edges.push(rec);
        }

        // 3. Connected-component BFS winding unification across manifold edges.
        let has_orig_nrm = prim.normals.len() == prim.positions.len();
        let mut visited = vec![false; tri_count];
        let mut tri_flipped = vec![false; tri_count];
        let mut queue = VecDeque::new();
        let mut comp_tris: Vec<usize> = Vec::new();

        for start in 0..tri_count {
            if visited[start] {
                continue;
            }
            let i0 = prim.indices[start * 3] as usize;
            let i1 = prim.indices[start * 3 + 1] as usize;
            let i2 = prim.indices[start * 3 + 2] as usize;
            if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
                visited[start] = true;
                continue;
            }

            components += 1;
            visited[start] = true;
            queue.clear();
            comp_tris.clear();
            queue.push_back(start);
            comp_tris.push(start);

            let mut boundary_edges = 0usize;
            let mut total_edge_refs = 0usize;

            while let Some(u) = queue.pop_front() {
                let u_flip = tri_flipped[u];
                for &(ea, eb, fwd_u_orig) in &tri_edges[u] {
                    if ea == eb {
                        continue;
                    }
                    total_edge_refs += 1;
                    let Some(inc) = edge_tris.get(&(ea, eb)) else {
                        continue;
                    };
                    if inc.len() == 1 {
                        boundary_edges += 1;
                        continue;
                    }
                    if inc.len() != 2 {
                        continue;
                    }
                    let eff_u = fwd_u_orig ^ u_flip;
                    for &(v, fwd_v_orig) in inc {
                        if v == u || visited[v] {
                            continue;
                        }
                        visited[v] = true;
                        // Two consistently wound adjacent triangles traverse their shared edge
                        // in OPPOSITE directions (`eff_v == !eff_u`).
                        tri_flipped[v] = fwd_v_orig == eff_u;
                        queue.push_back(v);
                        comp_tris.push(v);
                    }
                }
            }

            // 4. Determine global outward sign for this connected component.
            let is_mostly_closed = total_edge_refs > 0 && boundary_edges * 100 < total_edge_refs * 15;
            let mut signed_vol = 0.0f64;
            let mut comp_center = Vec3::ZERO;
            let mut valid_tris = 0usize;
            for &t in &comp_tris {
                let (a, mut b, mut c) = (
                    prim.indices[t * 3] as usize,
                    prim.indices[t * 3 + 1] as usize,
                    prim.indices[t * 3 + 2] as usize,
                );
                if tri_flipped[t] {
                    std::mem::swap(&mut b, &mut c);
                }
                let (p0, p1, p2) = (prim.positions[a], prim.positions[b], prim.positions[c]);
                if p0.is_finite() && p1.is_finite() && p2.is_finite() {
                    signed_vol += (p0.dot(p1.cross(p2))) as f64;
                    comp_center += (p0 + p1 + p2) * (1.0 / 3.0);
                    valid_tris += 1;
                }
            }

            let invert_component = if is_mostly_closed && signed_vol.abs() > 1e-9 {
                signed_vol < 0.0
            } else if valid_tris > 0 {
                comp_center /= valid_tris as f32;
                let mut normal_vote = 0.0f64;
                let mut radial_vote = 0.0f64;
                let mut has_normal_vote = false;
                for &t in &comp_tris {
                    let (a, mut b, mut c) = (
                        prim.indices[t * 3] as usize,
                        prim.indices[t * 3 + 1] as usize,
                        prim.indices[t * 3 + 2] as usize,
                    );
                    if tri_flipped[t] {
                        std::mem::swap(&mut b, &mut c);
                    }
                    let (p0, p1, p2) = (prim.positions[a], prim.positions[b], prim.positions[c]);
                    let cross = (p1 - p0).cross(p2 - p0);
                    let area = cross.length();
                    if !area.is_finite() || area <= 1e-8 {
                        continue;
                    }
                    let fnrm = cross / area;
                    let tri_c = (p0 + p1 + p2) * (1.0 / 3.0);
                    radial_vote += (fnrm.dot(tri_c - comp_center) * area) as f64;
                    if !recompute_normals && has_orig_nrm {
                        let vn = (prim.normals[a] + prim.normals[b] + prim.normals[c]).normalize_or_zero();
                        if vn.length_squared() > 0.25 {
                            normal_vote += (fnrm.dot(vn) * area) as f64;
                            has_normal_vote = true;
                        }
                    }
                }
                if has_normal_vote && normal_vote.abs() > 1e-6 {
                    normal_vote < 0.0
                } else {
                    radial_vote < 0.0
                }
            } else {
                false
            };

            if invert_component {
                for &t in &comp_tris {
                    tri_flipped[t] = !tri_flipped[t];
                }
            }
        }

        // Apply flips to index buffer.
        for (t, &flip) in tri_flipped.iter().enumerate() {
            if flip {
                prim.indices.swap(t * 3 + 1, t * 3 + 2);
                flipped_tris += 1;
            }
        }

        // If keeping existing vertex normals (`!recompute_normals`), ensure none oppose the unified face normals.
        if !recompute_normals && prim.normals.len() == prim.positions.len() {
            let mut acc_face = vec![Vec3::ZERO; prim.positions.len()];
            for t in 0..tri_count {
                let i0 = prim.indices[t * 3] as usize;
                let i1 = prim.indices[t * 3 + 1] as usize;
                let i2 = prim.indices[t * 3 + 2] as usize;
                if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
                    continue;
                }
                let cross = (prim.positions[i1] - prim.positions[i0])
                    .cross(prim.positions[i2] - prim.positions[i0]);
                if cross.is_finite() {
                    acc_face[i0] += cross;
                    acc_face[i1] += cross;
                    acc_face[i2] += cross;
                }
            }
            for (v, fn_acc) in acc_face.into_iter().enumerate() {
                if fn_acc.length_squared() <= 1e-12 {
                    continue;
                }
                let fn_dir = fn_acc.normalize();
                let vn = prim.normals[v];
                if !vn.is_finite() || vn.length_squared() <= 1e-6 {
                    prim.normals[v] = fn_dir;
                    fixed_v_normals += 1;
                } else if vn.dot(fn_dir) < -0.1 {
                    prim.normals[v] = -vn.normalize();
                    fixed_v_normals += 1;
                }
            }
        }
    }

    if recompute_normals {
        // Area- and corner-angle-weighted smooth vertex normals from (unified) triangle geometry.
        let mut acc = vec![Vec3::ZERO; prim.positions.len()];
        for t in 0..tri_count {
            let i0 = prim.indices[t * 3] as usize;
            let i1 = prim.indices[t * 3 + 1] as usize;
            let i2 = prim.indices[t * 3 + 2] as usize;
            if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
                continue;
            }
            let (p0, p1, p2) = (prim.positions[i0], prim.positions[i1], prim.positions[i2]);
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }
            let cross = (p1 - p0).cross(p2 - p0);
            let len = cross.length();
            if !len.is_finite() || len <= 1e-10 {
                continue;
            }
            let face_n = cross / len;
            let area = 0.5 * len;
            let corner_angle = |a: Vec3, b: Vec3, c: Vec3| -> f32 {
                let u = (b - a).normalize_or_zero();
                let v = (c - a).normalize_or_zero();
                u.dot(v).clamp(-1.0, 1.0).acos()
            };
            acc[i0] += face_n * (area * corner_angle(p0, p1, p2));
            acc[i1] += face_n * (area * corner_angle(p1, p2, p0));
            acc[i2] += face_n * (area * corner_angle(p2, p0, p1));
        }
        prim.normals = acc
            .into_iter()
            .map(|n| {
                let v = n.normalize_or_zero();
                if v.length_squared() > 1e-4 { v } else { Vec3::Y }
            })
            .collect();
    }

    (components, flipped_tris, fixed_v_normals)
}

/// Bake `MeshPrimitive`s with optional lazy `MrMaterialSlotResolver` for per-splat `metallicRoughnessTexture` quantization.
pub fn bake_mesh_primitives_with_materials(
    name: impl Into<String>,
    primitives: &[MeshPrimitive],
    opts: &AssetImportOptions,
    mut mr_resolver: Option<&mut dyn MrMaterialSlotResolver>,
) -> Result<WorldBuffer, String> {
    let s_opts = opts.sanitized();

    // Pass 0: Fast AABB pre-pass to calibrate edge-quantization epsilon for preprocessing & crease detection.
    let mut pre_bmin = Vec3::splat(f32::INFINITY);
    let mut pre_bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut total_tri_est = 0usize;
    for prim in primitives {
        total_tri_est += prim.indices.len() / 3;
        for &p in &prim.positions {
            if p.is_finite() {
                pre_bmin = pre_bmin.min(p);
                pre_bmax = pre_bmax.max(p);
            }
        }
    }
    let pre_diag = if pre_bmin.is_finite() && pre_bmax.is_finite() {
        (pre_bmax - pre_bmin).length().max(0.05)
    } else {
        1.0
    };
    let inv_edge_step = 1.0 / (pre_diag * 1e-4).clamp(1e-5, 1e-3);

    // Optional dirty-mesh sanitization before crease detection and sampling.
    let mut preprocess_warnings: Vec<String> = Vec::new();
    let owned_prims: Option<Vec<MeshPrimitive>> = if s_opts.fix_winding || s_opts.recompute_normals {
        let mut cloned: Vec<MeshPrimitive> = primitives.to_vec();
        let mut tot_comps = 0usize;
        let mut tot_flipped = 0usize;
        let mut tot_fixed_vn = 0usize;
        for prim in &mut cloned {
            let (c, f, vn) = preprocess_mesh_primitive(
                prim,
                inv_edge_step,
                s_opts.fix_winding,
                s_opts.recompute_normals,
            );
            tot_comps += c;
            tot_flipped += f;
            tot_fixed_vn += vn;
        }
        if s_opts.fix_winding {
            preprocess_warnings.push(format!(
                "fix-winding: processed {tot_comps} connected component(s), flipped {tot_flipped}/{total_tri_est} triangle(s), realigned {tot_fixed_vn} vertex normal(s)"
            ));
        }
        if s_opts.recompute_normals {
            preprocess_warnings.push(format!(
                "recompute-normals: recomputed area/angle-weighted vertex normals across {} primitive(s)",
                cloned.len()
            ));
        }
        Some(cloned)
    } else {
        None
    };
    let primitives: &[MeshPrimitive] = owned_prims.as_deref().unwrap_or(primitives);
    // Run dihedral hard-crease & naked-boundary detection when adaptive detail is active
    // and triangle count is within interactive budget (<= 500k tris).
    let crease_flags: Vec<Vec<bool>> = if s_opts.adaptive_detail > 0.0 && total_tri_est <= 500_000 {
        primitives
            .iter()
            .map(|p| detect_primitive_crease_triangles(p, inv_edge_step))
            .collect()
    } else {
        primitives.iter().map(|_| Vec::new()).collect()
    };
    // For small/medium meshes (<= 500k tris), build one cross-primitive coplanar seam index so
    // adjacent primitives with different materials are also constrained. For huge multi-million-tri
    // scenes (e.g. 3.75M-tri Sponza), compute per-primitive seam walls on the fly inside the
    // sampling loop so peak memory stays bounded to a single primitive (~few MB).
    let global_seam_index = if s_opts.anisotropic_fit && total_tri_est <= 500_000 {
        Some(detect_coplanar_uv_seam_walls(primitives, inv_edge_step))
    } else {
        None
    };

    // Pass 1: Compute total surface area, curvature+crease importance weight, masked weight, and AABB.
    let mut total_area = 0.0f64;
    let mut total_weight = 0.0f64;
    let mut masked_total_weight = 0.0f64;
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut total_tris = 0usize;
    let mut total_double_slots = 0usize;
    let density = |prim: &MeshPrimitive| {
        prim.gltf_material_idx
            .and_then(|i| s_opts.material_weights.get(&i).copied())
            .unwrap_or(1.0)
    };
    let mut gstex_weights = s_opts.bake_gstex.then(|| vec![0.0; primitives.len()]);

    for (prim_idx, prim) in primitives.iter().enumerate() {
        let weight_start = total_weight;
        let material_weight = density(prim);
        let tri_count = prim.indices.len() / 3;
        let has_nrm = prim.normals.len() == prim.positions.len();
        let has_uv0 = prim.uvs.len() == prim.positions.len();
        let has_uv1 = prim.uvs1.len() == prim.positions.len();
        let is_double = s_opts.bake_double_sided && prim.double_sided;
        let is_mask = prim.alpha_mode == AlphaMode::Mask && prim.texture.is_some();
        let p_creases = &crease_flags[prim_idx];
        for t in 0..tri_count {
            let i0 = prim.indices[t * 3] as usize;
            let i1 = prim.indices[t * 3 + 1] as usize;
            let i2 = prim.indices[t * 3 + 2] as usize;
            if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
                continue;
            }
            let p0 = prim.positions[i0];
            let p1 = prim.positions[i1];
            let p2 = prim.positions[i2];
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }
            let area = 0.5 * (p1 - p0).cross(p2 - p0).length() as f64;
            if area.is_finite() && area > 1e-10 {
                bmin = bmin.min(p0).min(p1).min(p2);
                bmax = bmax.max(p0).max(p1).max(p2);
                let curv = if has_nrm && s_opts.adaptive_detail > 0.0 {
                    let n0 = prim.normals[i0].normalize_or_zero();
                    let n1 = prim.normals[i1].normalize_or_zero();
                    let n2 = prim.normals[i2].normalize_or_zero();
                    if n0.length_squared() > 1e-4 && n1.length_squared() > 1e-4 && n2.length_squared() > 1e-4 {
                        let min_dot = n0.dot(n1).min(n1.dot(n2)).min(n2.dot(n0)).clamp(-1.0, 1.0);
                        ((1.0 - min_dot) * 0.5).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let tex_grad = if s_opts.adaptive_detail > 0.0 && (has_uv0 || has_uv1) {
                    if let Some(ref tex) = prim.texture {
                        let u0 = if has_uv0 { prim.uvs[i0] } else { Vec2::ZERO };
                        let u1 = if has_uv0 { prim.uvs[i1] } else { Vec2::ZERO };
                        let u2 = if has_uv0 { prim.uvs[i2] } else { Vec2::ZERO };
                        let v0 = if has_uv1 { prim.uvs1[i0] } else { u0 };
                        let v1 = if has_uv1 { prim.uvs1[i1] } else { u1 };
                        let v2 = if has_uv1 { prim.uvs1[i2] } else { u2 };
                        triangle_texture_gradient_score(tex, u0, u1, u2, v0, v1, v2)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let is_crease = p_creases.get(t).copied().unwrap_or(false);
                let crease_add = if is_crease { 0.75 * (s_opts.adaptive_detail as f64) } else { 0.0 };
                let mask_boost = if is_mask { 1.45 } else { 1.0 };
                let ds_mult = if is_double { 2.0 } else { 1.0 };
                let w = area
                    * (1.0
                        + (s_opts.adaptive_detail as f64) * ((curv as f64) + 0.85 * (tex_grad as f64))
                        + crease_add)
                    * mask_boost
                    * ds_mult
                    * f64::from(material_weight);
                total_area += area;
                total_weight += w;
                if is_mask {
                    masked_total_weight += w;
                }
                total_tris += 1;
                total_double_slots += if is_double { 2 } else { 1 };
            }
        }
        if let Some(weights) = &mut gstex_weights {
            weights[prim_idx] = total_weight - weight_start;
        }
    }

    if total_tris == 0 || total_area <= 1e-10 || total_weight <= 1e-12 {
        return Err("Mesh contains zero valid non-degenerate triangles".to_string());
    }

    let diag = (bmax - bmin).length().max(0.05);
    let max_splats = s_opts.max_splats.max(64) as usize;
    let min_sensible_res = (total_area / (max_splats as f64 * 0.96).max(1.0)).sqrt() as f32;
    let base_res = if let Some(r) = s_opts.res {
        r
    } else if s_opts.max_splats > 60_000 {
        min_sensible_res.clamp(0.001, 0.25)
    } else {
        (diag / 48.0).clamp(0.015, 0.25).max(min_sensible_res)
    };
    let area_per_splat_req = (base_res as f64) * (base_res as f64);
    let desired_total = ((total_area / area_per_splat_req).ceil() as usize)
        .clamp(total_double_slots.min(max_splats), max_splats);
    let effective_res = ((total_area / desired_total.max(1) as f64).sqrt() as f32).max(base_res * 0.75);

    let radius_normal_cap = (effective_res * 0.24).max(1e-4);
    let footprint = if s_opts.stylize_pixel {
        FootprintShape::HardDisc
    } else {
        FootprintShape::SoftGaussian
    };
    let tangent_scale_factor = if s_opts.stylize_pixel { 0.68 } else { 0.78 };
    let max_aspect = if s_opts.stylize_pixel { 2.5f32 } else { 4.0f32 };
    // Match 2DGS visibility cutoff (`alpha >= 0.14` -> SoftGaussian ~1.983, HardDisc ~1.665)
    // with a ~1% margin to keep seam boundaries watertight at splat_scale = 1.0.
    let k_vis_fit = if s_opts.stylize_pixel { 1.65f32 } else { 1.96f32 };

    // R2 quasi-random 2D sequence constants for uniform triangle sampling
    const G: f64 = 1.324717957244746;
    const A1: f64 = 1.0 / G;
    const A2: f64 = 1.0 / (G * G);

    let any_skinned = primitives.iter().any(|p| {
        p.joints.len() == p.positions.len()
            && p.weights.len() == p.positions.len()
            && !p.joints.is_empty()
    });
    // P0: Populate continuous per-splat PBR sideband whenever any primitive carries spatially varying
    // PBR maps (roughness/metallic/specular-glossiness/AO/clearcoat), eliminating 4-bin quantization!
    let any_pbr_maps = primitives.iter().any(|p| {
        p.metallic_roughness_texture.is_some()
            || p.specular_glossiness_texture.is_some()
            || p.occlusion_texture.is_some()
            || p.clearcoat_texture.is_some()
    });

    // P1: Optional GStex PBR texture layer packing (deduplicated per material/texture set, parallelized).
    let (gstex_atlas_dim, gstex_layers, prim_gstex_info): (
        u32,
        Vec<GstexMaterialLayer>,
        Vec<Option<(u32, u32, f32)>>,
    ) = if let Some(weights) = gstex_weights {
        build_gstex_material_layers(
            primitives,
            &weights,
            s_opts.gstex_atlas_dim,
            s_opts.ignore_normal_map,
        )
    } else {
        (0, Vec::new(), vec![None; primitives.len()])
    };
    let any_gstex = !gstex_layers.is_empty();

    let mut splats = Vec::with_capacity(desired_total.min(max_splats));
    let mut pbr_sideband: Vec<u32> = if any_pbr_maps {
        Vec::with_capacity(desired_total.min(max_splats))
    } else {
        Vec::new()
    };
    let mut gstex_uvs: Vec<SplatGstexUvGpu> = if any_gstex {
        Vec::with_capacity(desired_total.min(max_splats))
    } else {
        Vec::new()
    };
    let mut skin_weights: Vec<([u16; 4], [f32; 4])> = if any_skinned {
        Vec::with_capacity(desired_total.min(max_splats))
    } else {
        Vec::new()
    };

    let has_any_masked = primitives
        .iter()
        .any(|p| p.alpha_mode == AlphaMode::Mask && p.texture.is_some());
    let max_passes = if has_any_masked && masked_total_weight > 1e-12 {
        3
    } else {
        1
    };
    let mut sample_idx = 0u64;
    // Dedicated budget (up to 12% of max_splats) to protect sharp creases / thin silhouettes on dense meshes.
    let mut crease_rescue_budget = (max_splats / 8).max(32);

    for pass_idx in 0..max_passes {
        if splats.len() >= desired_total || splats.len() >= max_splats {
            break;
        }
        if pass_idx > 0 && splats.len() * 100 >= desired_total * 90 {
            break;
        }
        let target_weight_per_splat = if pass_idx == 0 {
            total_weight / (desired_total.max(1) as f64)
        } else {
            let remaining = (desired_total.saturating_sub(splats.len())).max(1);
            masked_total_weight / (remaining as f64)
        };
        // Charge both splats of a front/back pair together. A single spare
        // slot must carry over, not buy a pair and starve later primitives.
        let mut weight_remainders = [0.0f64; 2];

        for (prim_idx, prim) in primitives.iter().enumerate() {
            if pass_idx > 0 && prim.alpha_mode != AlphaMode::Mask {
                continue;
            }
            let local_seam_index = if global_seam_index.is_none()
                && s_opts.anisotropic_fit
                && (prim.indices.len() / 3) <= 250_000
            {
                Some(detect_coplanar_uv_seam_walls(
                    std::slice::from_ref(prim),
                    inv_edge_step,
                ))
            } else {
                None
            };
            let tri_count = prim.indices.len() / 3;
            let has_nrm = prim.normals.len() == prim.positions.len();
            let has_tan = prim.tangents.len() == prim.positions.len();
            let has_uv0 = prim.uvs.len() == prim.positions.len();
            let has_uv1 = prim.uvs1.len() == prim.positions.len();
            let has_col = prim.colors.len() == prim.positions.len();
            let has_skin = prim.joints.len() == prim.positions.len()
                && prim.weights.len() == prim.positions.len()
                && !prim.joints.is_empty();
            let p_creases = &crease_flags[prim_idx];
            let nrm_scale = if s_opts.ignore_normal_map {
                0.0
            } else if prim.normal_scale.is_finite() && prim.normal_scale >= 0.0 {
                prim.normal_scale
            } else {
                1.0
            };
            let prim_gstex = prim_gstex_info[prim_idx];
            // When GStex carries a per-pixel tangent-space normal map, keep the splat's geometric disk normal
            // unperturbed so 2DGS stays coplanar with the mesh and Resolve applies the normal map once.
            let gstex_has_normal = prim_gstex.is_some_and(|(_, fl, _)| (fl & GSTEX_FLAG_HAS_NORMAL) != 0);
            let use_normal_map =
                !s_opts.ignore_normal_map && !gstex_has_normal && prim.normal_texture.is_some() && nrm_scale > 1e-5;
            let is_double = s_opts.bake_double_sided && prim.double_sided;
            let weight_remainder = &mut weight_remainders[usize::from(is_double)];
            let material_weight = density(prim);
            let detail_scale = material_weight.max(1.0).sqrt().recip();
            let sample_cost = target_weight_per_splat * if is_double { 2.0 } else { 1.0 };
            let is_mask = prim.alpha_mode == AlphaMode::Mask && prim.texture.is_some();
            let occ_strength = prim.occlusion_strength.clamp(0.0, 1.0);
            let alpha_cutoff = if prim.alpha_cutoff.is_finite() {
                prim.alpha_cutoff.clamp(0.01, 0.99)
            } else {
                0.5
            };
            let metal_factor = if prim.metallic_factor.is_finite() {
                prim.metallic_factor.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let rough_factor = if prim.roughness_factor.is_finite() {
                prim.roughness_factor.clamp(0.04, 1.0)
            } else {
                1.0
            };
            let em_fac = if prim.emissive_factor[0] > 0.0
                || prim.emissive_factor[1] > 0.0
                || prim.emissive_factor[2] > 0.0
            {
                prim.emissive_factor
            } else {
                [1.0, 1.0, 1.0]
            };

            for t in 0..tri_count {
                if splats.len() >= max_splats {
                    break;
                }
                let i0 = prim.indices[t * 3] as usize;
                let i1 = prim.indices[t * 3 + 1] as usize;
                let i2 = prim.indices[t * 3 + 2] as usize;
                if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
                    continue;
                }
                let p0 = prim.positions[i0];
                let p1 = prim.positions[i1];
                let p2 = prim.positions[i2];
                if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                    continue;
                }
                let face_cross = (p1 - p0).cross(p2 - p0);
                let area = 0.5 * face_cross.length() as f64;
                if !area.is_finite() || area <= 1e-10 {
                    continue;
                }
                let face_n = face_cross.normalize_or_zero();

                let safe_nrm = |idx: usize| -> Vec3 {
                    if has_nrm {
                        let v = prim.normals[idx];
                        let lsq = v.length_squared();
                        if v.is_finite() && lsq.is_finite() && lsq > 1e-6 {
                            return v / lsq.sqrt();
                        }
                    }
                    face_n
                };
                let n0 = safe_nrm(i0);
                let n1 = safe_nrm(i1);
                let n2 = safe_nrm(i2);

                let curv = if has_nrm && s_opts.adaptive_detail > 0.0 {
                    let min_dot = n0.dot(n1).min(n1.dot(n2)).min(n2.dot(n0)).clamp(-1.0, 1.0);
                    ((1.0 - min_dot) * 0.5).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let uv0 = if has_uv0 { prim.uvs[i0] } else { Vec2::ZERO };
                let uv1 = if has_uv0 { prim.uvs[i1] } else { Vec2::ZERO };
                let uv2 = if has_uv0 { prim.uvs[i2] } else { Vec2::ZERO };

                let uv1_0 = if has_uv1 { prim.uvs1[i0] } else { uv0 };
                let uv1_1 = if has_uv1 { prim.uvs1[i1] } else { uv1 };
                let uv1_2 = if has_uv1 { prim.uvs1[i2] } else { uv2 };

                let tex_grad = if s_opts.adaptive_detail > 0.0 && (has_uv0 || has_uv1) {
                    if let Some(ref tex) = prim.texture {
                        triangle_texture_gradient_score(tex, uv0, uv1, uv2, uv1_0, uv1_1, uv1_2)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let is_crease = p_creases.get(t).copied().unwrap_or(false);
                let crease_add = if is_crease { 0.75 * (s_opts.adaptive_detail as f64) } else { 0.0 };
                let mask_boost = if is_mask { 1.45 } else { 1.0 };
                let ds_mult = if is_double { 2.0 } else { 1.0 };
                let w = area
                    * (1.0
                        + (s_opts.adaptive_detail as f64) * ((curv as f64) + 0.85 * (tex_grad as f64))
                        + crease_add)
                    * mask_boost
                    * ds_mult
                    * f64::from(material_weight);

                *weight_remainder += w;
                let samples = (*weight_remainder / sample_cost).floor() as usize;
                let (emit_samples, forced_one) = if samples == 0
                    && pass_idx == 0
                    && total_double_slots <= max_splats
                    && splats.len() < max_splats
                {
                    *weight_remainder = 0.0;
                    (1usize, true)
                } else if samples == 0
                    && pass_idx == 0
                    && is_crease
                    && crease_rescue_budget >= 1 + usize::from(is_double)
                    && splats.len() < max_splats
                {
                    crease_rescue_budget -= 1 + usize::from(is_double);
                    *weight_remainder = 0.0;
                    (1usize, true)
                } else {
                    *weight_remainder -= samples as f64 * sample_cost;
                    (samples, false)
                };
                if emit_samples == 0 {
                    continue;
                }

                // Triangle longest-edge geometry for anisotropic ellipse fitting.
                let e01 = p1 - p0;
                let e12 = p2 - p1;
                let e20 = p0 - p2;
                let l01 = e01.length_squared();
                let l12 = e12.length_squared();
                let l20 = e20.length_squared();
                let (long_edge, long_len) = if l01 >= l12 && l01 >= l20 {
                    (e01, l01.sqrt())
                } else if l12 >= l20 {
                    (e12, l12.sqrt())
                } else {
                    (e20, l20.sqrt())
                };
                let tri_altitude = if long_len > 1e-6 {
                    (2.0 * area as f32 / long_len).max(1e-5)
                } else {
                    1e-5
                };
                let geom_aspect = if tri_altitude > 1e-6 {
                    long_len / tri_altitude
                } else {
                    1.0
                };
                let tri_walls = if let Some(ref gidx) = global_seam_index {
                    gidx.tri_walls(prim_idx, t)
                } else if let Some(ref lidx) = local_seam_index {
                    lidx.tri_walls(0, t)
                } else {
                    &[]
                };
                let prefer_geom_axis = !tri_walls.is_empty() || geom_aspect > 4.0;
                let tri_aspect = if s_opts.anisotropic_fit && long_len > 1e-6 {
                    geom_aspect.sqrt().clamp(1.0, max_aspect)
                } else {
                    1.0
                };

                let raw_local_res = if forced_one {
                    (area.sqrt() as f32).clamp(0.001, effective_res * 0.85)
                } else {
                    ((area / (emit_samples as f64)).sqrt() as f32)
                        .clamp(base_res * 0.22 * detail_scale, effective_res * 1.65)
                };
                // Never inflate tiny feature triangles (e.g. candle wicks, twigs) far past their triangle extent.
                let tri_scale_cap = (area.sqrt() as f32 * 1.45).max(0.001);
                // When many microtriangles share one sample, the emitting face alone
                // underestimates the represented surface. Limit growth on isolated
                // features and respect denser material sampling on cutout surfaces.
                let min_spacing = (effective_res * s_opts.coverage_floor * detail_scale)
                    .min(tri_scale_cap * 2.5);
                let local_res = raw_local_res.min(tri_scale_cap).max(min_spacing);
                let tri_radius_tangent = local_res * tangent_scale_factor;
                let tri_radius_normal = (local_res * 0.20).clamp(1e-4, radius_normal_cap);

                let tri_uv_partials = if s_opts.anisotropic_fit && prim.texture.is_some() && (has_uv0 || has_uv1) {
                    let tex_b = prim.texture.as_ref().unwrap();
                    let (tu0, tu1, tu2) = if tex_b.transform.tex_coord == 1 && has_uv1 {
                        (
                            tex_b.transform.apply(uv1_0),
                            tex_b.transform.apply(uv1_1),
                            tex_b.transform.apply(uv1_2),
                        )
                    } else {
                        (
                            tex_b.transform.apply(uv0),
                            tex_b.transform.apply(uv1),
                            tex_b.transform.apply(uv2),
                        )
                    };
                    triangle_uv_partials(p0, p1, p2, tu0, tu1, tu2)
                } else {
                    None
                };

                let c0 = if has_col { prim.colors[i0] } else { [1.0; 4] };
                let c1 = if has_col { prim.colors[i1] } else { [1.0; 4] };
                let c2 = if has_col { prim.colors[i2] } else { [1.0; 4] };

                let tri_tan = if !has_tan && use_normal_map && (has_uv0 || has_uv1) {
                    if let Some(ref ntex) = prim.normal_texture {
                        let (tu0, tu1, tu2) = if ntex.transform.tex_coord == 1 && has_uv1 {
                            (
                                ntex.transform.apply(uv1_0),
                                ntex.transform.apply(uv1_1),
                                ntex.transform.apply(uv1_2),
                            )
                        } else {
                            (
                                ntex.transform.apply(uv0),
                                ntex.transform.apply(uv1),
                                ntex.transform.apply(uv2),
                            )
                        };
                        triangle_uv_tangent(p0, p1, p2, tu0, tu1, tu2)
                    } else {
                        None
                    }
                } else {
                    None
                };

                // P1: Exact 3D triangle UV gradients (grad_u, grad_v) for GStex tangent-plane UV affine projection.
                let tri_gstex_grads: Option<(Vec3, Vec3, UvTransform)> = if prim_gstex.is_some() && (has_uv0 || has_uv1) {
                    let uv_xf = prim
                        .texture
                        .as_ref()
                        .map(|t| t.transform)
                        .or_else(|| prim.normal_texture.as_ref().map(|t| t.transform))
                        .or_else(|| prim.metallic_roughness_texture.as_ref().map(|t| t.transform))
                        .unwrap_or_default();
                    let (a_uv0, a_uv1, a_uv2) = if uv_xf.tex_coord == 1 {
                        (uv_xf.apply(uv1_0), uv_xf.apply(uv1_1), uv_xf.apply(uv1_2))
                    } else {
                        (uv_xf.apply(uv0), uv_xf.apply(uv1), uv_xf.apply(uv2))
                    };
                    let e1 = p1 - p0;
                    let e2 = p2 - p0;
                    let fn_v = e1.cross(e2);
                    let a2 = fn_v.length_squared();
                    if a2 > 1e-12 {
                        let inv_a2 = 1.0 / a2;
                        let g1 = e2.cross(fn_v) * inv_a2;
                        let g2 = fn_v.cross(e1) * inv_a2;
                        let du1 = a_uv1.x - a_uv0.x;
                        let du2 = a_uv2.x - a_uv0.x;
                        let dv1 = a_uv1.y - a_uv0.y;
                        let dv2 = a_uv2.y - a_uv0.y;
                        let grad_u = g1 * du1 + g2 * du2;
                        let grad_v = g1 * dv1 + g2 * dv2;
                        if grad_u.is_finite() && grad_v.is_finite() {
                            Some((grad_u, grad_v, uv_xf))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                for k in 0..emit_samples {
                    if splats.len() >= max_splats {
                        break;
                    }
                    let (b0, b1, b2) = if emit_samples == 1 && k == 0 && pass_idx == 0 {
                        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                    } else {
                        sample_idx = sample_idx.wrapping_add(1);
                        let r1 = ((0.5 + A1 * (sample_idx as f64)).fract()) as f32;
                        let r2 = ((0.5 + A2 * (sample_idx as f64)).fract()) as f32;
                        let sr1 = r1.sqrt();
                        (1.0 - sr1, sr1 * (1.0 - r2), sr1 * r2)
                    };

                    let pos = p0 * b0 + p1 * b1 + p2 * b2;
                    let mut n = (n0 * b0 + n1 * b1 + n2 * b2).normalize_or_zero();
                    if n.length_squared() < 1e-4 {
                        n = if face_n.length_squared() > 1e-4 { face_n } else { Vec3::Y };
                    }

                    let uv_0 = uv0 * b0 + uv1 * b1 + uv2 * b2;
                    let uv_1 = uv1_0 * b0 + uv1_1 * b1 + uv1_2 * b2;

                    // Linear-space PBR base albedo * vertex color * sRGB-decoded baseColorTexture.
                    let mut col_lin = [
                        (c0[0] * b0 + c1[0] * b1 + c2[0] * b2) * prim.base_color[0],
                        (c0[1] * b0 + c1[1] * b1 + c2[1] * b2) * prim.base_color[1],
                        (c0[2] * b0 + c1[2] * b1 + c2[2] * b2) * prim.base_color[2],
                        (c0[3] * b0 + c1[3] * b1 + c2[3] * b2) * prim.base_color[3],
                    ];
                    if let Some(ref tex) = prim.texture {
                        let tc = tex.sample(uv_0, uv_1);
                        col_lin[0] *= srgb_f32_to_linear(tc[0]);
                        col_lin[1] *= srgb_f32_to_linear(tc[1]);
                        col_lin[2] *= srgb_f32_to_linear(tc[2]);
                        col_lin[3] *= tc[3];
                    }

                    let mut splat_opacity = match prim.alpha_mode {
                        AlphaMode::Opaque => 1.0,
                        AlphaMode::Mask => {
                            if col_lin[3] < alpha_cutoff {
                                continue;
                            }
                            1.0
                        }
                        AlphaMode::Blend => {
                            if col_lin[3] < 0.05 {
                                continue;
                            }
                            col_lin[3].clamp(0.05, 1.0)
                        }
                    };
                    if let Some(ref ttex) = prim.transmission_texture {
                        let tr = (ttex.sample(uv_0, uv_1)[0] * prim.transmission_factor).clamp(0.0, 1.0);
                        if tr > 0.01 {
                            splat_opacity = (splat_opacity * (1.0 - tr * 0.85)).clamp(0.12, 1.0);
                        }
                    }

                    // Apply tangent-space normal map perturbation when provided (including 2-channel BC5/RG maps)
                    if use_normal_map {
                    if let Some(ref ntex) = prim.normal_texture {
                        let base_n = n;
                        let ns = ntex.sample(uv_0, uv_1);
                        let nx = (ns[0] * 2.0 - 1.0) * nrm_scale;
                        let ny = (ns[1] * 2.0 - 1.0) * nrm_scale;
                        let nz = if ns[2] < 0.10 || (ns[2] > 0.985 && (nx * nx + ny * ny) > 0.04) {
                            (1.0 - nx * nx - ny * ny).max(0.0).sqrt().max(0.05)
                        } else {
                            (ns[2] * 2.0 - 1.0).max(0.05)
                        };
                        let ts = Vec3::new(nx, ny, nz).normalize_or_zero();
                        if ts.length_squared() > 1e-4 {
                            let (tan_dir, handedness) = if has_tan {
                                let t0 = prim.tangents[i0];
                                let t1 = prim.tangents[i1];
                                let t2 = prim.tangents[i2];
                                let tv = Vec3::new(
                                    t0[0] * b0 + t1[0] * b1 + t2[0] * b2,
                                    t0[1] * b0 + t1[1] * b1 + t2[1] * b2,
                                    t0[2] * b0 + t1[2] * b1 + t2[2] * b2,
                                );
                                let h = if (t0[3] * b0 + t1[3] * b1 + t2[3] * b2) < 0.0 {
                                    -1.0
                                } else {
                                    1.0
                                };
                                (tv, h)
                            } else if let Some((tv, h)) = tri_tan {
                                (tv, h)
                            } else {
                                (tangent_basis(base_n).0, 1.0)
                            };
                            let t_ortho = (tan_dir - base_n * tan_dir.dot(base_n)).normalize_or_zero();
                            let t_vec = if t_ortho.length_squared() > 1e-4 {
                                t_ortho
                            } else {
                                tangent_basis(base_n).0
                            };
                            let b_vec = base_n.cross(t_vec).normalize_or_zero() * handedness;
                            let mut perturbed = (t_vec * ts.x + b_vec * ts.y + base_n * ts.z).normalize_or_zero();
                            if perturbed.length_squared() > 1e-4 {
                                // Positive-hemisphere guard: corrupted/gutter normal-map texels
                                // must never flip a splat normal behind its base surface hemisphere.
                                let ndot = perturbed.dot(base_n);
                                if ndot < 0.25 {
                                    let tang = (perturbed - base_n * ndot).normalize_or_zero();
                                    // Keep max tilt <= ~75 deg (`cos = 0.25`, `sin ≈ 0.9682`).
                                    perturbed = (base_n * 0.25 + tang * 0.9682458).normalize_or_zero();
                                }
                                if perturbed.length_squared() > 1e-4 {
                                    n = perturbed;
                                }
                            }
                        }
                    }
                    }

                    // Apply ambient occlusion texture directly in linear space & record continuous AO for PBR sideband!
                    let mut cont_ao = 1.0f32;
                    if let Some(ref otex) = prim.occlusion_texture {
                        let occ = otex.sample(uv_0, uv_1)[0].clamp(0.0, 1.0);
                        let ao_mul = (1.0 + occ_strength * (occ - 1.0)).clamp(0.0, 1.0);
                        cont_ao = ao_mul;
                        if ao_mul < 0.999 {
                            col_lin[0] *= ao_mul;
                            col_lin[1] *= ao_mul;
                            col_lin[2] *= ao_mul;
                        }
                    }

                    // Continuous per-splat roughness/metallic + legacy 4-bin material slot lookup
                    let mut cont_rough = rough_factor;
                    let mut cont_metal = metal_factor;
                    let mut local_mat_slot = prim.material_slot;
                    if let Some(mr_tex) = prim.metallic_roughness_texture.as_ref() {
                        let mr = mr_tex.sample(uv_0, uv_1);
                        let rough = (mr[1] * rough_factor).clamp(0.04, 1.0);
                        let metal = (mr[2] * metal_factor).clamp(0.0, 1.0);
                        cont_rough = rough;
                        cont_metal = metal;
                        if let (Some(mat_idx), Some(resolver)) =
                            (prim.gltf_material_idx, mr_resolver.as_deref_mut())
                        {
                            let ri = (rough * 3.999).floor().clamp(0.0, 3.0) as u8;
                            let mi = (metal * 3.999).floor().clamp(0.0, 3.0) as u8;
                            local_mat_slot = resolver.resolve_mr_slot(mat_idx, mi, ri);
                        }
                    } else if let Some(sg_tex) = prim.specular_glossiness_texture.as_ref() {
                        let sg = sg_tex.sample(uv_0, uv_1);
                        let (metal, rough) =
                            spec_gloss_to_mr(prim.specular_factor, prim.glossiness_factor, sg);
                        cont_rough = rough;
                        cont_metal = metal;
                        if let (Some(mat_idx), Some(resolver)) =
                            (prim.gltf_material_idx, mr_resolver.as_deref_mut())
                        {
                            let ri = (rough * 3.999).floor().clamp(0.0, 3.0) as u8;
                            let mi = (metal * 3.999).floor().clamp(0.0, 3.0) as u8;
                            local_mat_slot = resolver.resolve_mr_slot(mat_idx, mi, ri);
                        }
                    }

                    // Continuous linear-space emissive blending (eliminates harsh threshold artifacts).
                    if let Some(ref etex) = prim.emissive_texture {
                        let ec = etex.sample(uv_0, uv_1);
                        let er = srgb_f32_to_linear(ec[0]) * em_fac[0];
                        let eg = srgb_f32_to_linear(ec[1]) * em_fac[1];
                        let eb = srgb_f32_to_linear(ec[2]) * em_fac[2];
                        let em_lum = 0.2126 * er + 0.7152 * eg + 0.0722 * eb;
                        if em_lum > 0.015 {
                            if em_lum > 0.05 {
                                if let Some(em_slot) = prim.emissive_material_slot {
                                    local_mat_slot = em_slot;
                                }
                            }
                            col_lin[0] = (col_lin[0] + er).min(1.0);
                            col_lin[1] = (col_lin[1] + eg).min(1.0);
                            col_lin[2] = (col_lin[2] + eb).min(1.0);
                        }
                    }

                    // Optional clearcoat micro-sheen hint when a clearcoat texture modulates roughness.
                    if let Some(ref cctex) = prim.clearcoat_texture {
                        let cc = (cctex.sample(uv_0, uv_1)[0] * prim.clearcoat_factor).clamp(0.0, 1.0);
                        if cc > 0.05 && prim.metallic_roughness_texture.is_none() {
                            cont_rough = (cont_rough * (1.0 - 0.35 * cc)).clamp(0.04, 1.0);
                        }
                        if cc > 0.5 && prim.metallic_roughness_texture.is_none() {
                            if let (Some(mat_idx), Some(resolver)) =
                                (prim.gltf_material_idx, mr_resolver.as_deref_mut())
                            {
                                let mi = (metal_factor * 3.999).floor().clamp(0.0, 3.0) as u8;
                                let ri = (cont_rough * 3.999)
                                    .floor()
                                    .clamp(0.0, 3.0) as u8;
                                local_mat_slot = resolver.resolve_mr_slot(mat_idx, mi, ri);
                            }
                        }
                    }

                    // P0: Edge-aligned anisotropy along texture luminance isophotes when texture contrast is strong.
                    let tex_edge_axis: Option<(Vec3, f32)> = if let (Some(tex), Some((dp_du, dp_dv))) =
                        (prim.texture.as_ref(), tri_uv_partials)
                    {
                        let (gx, gy, gmag) = sample_local_texture_gradient(tex, uv_0, uv_1);
                        if gmag > 0.06 {
                            // Isophote direction in UV is perpendicular to gradient: `(-gy, gx)`
                            let iso_3d = dp_du * (-gy) + dp_dv * gx;
                            let iso_dir = iso_3d.normalize_or_zero();
                            if iso_dir.length_squared() > 1e-4 {
                                let edge_aspect = (1.0 + gmag * 4.5).clamp(1.2, max_aspect.min(2.8));
                                Some((iso_dir, edge_aspect))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let rgb = [
                        linear_to_srgb_u8(col_lin[0]),
                        linear_to_srgb_u8(col_lin[1]),
                        linear_to_srgb_u8(col_lin[2]),
                    ];
                    let kind_id = ((prim_idx % 250) + 1) as u16;
                    let pbr_word = if any_pbr_maps {
                        SplatPbrData::pack(cont_rough, cont_metal, cont_ao, 1.0)
                    } else {
                        0
                    };

                    let emit_one = |pos_e: Vec3,
                                    n_e: Vec3,
                                    splats_vec: &mut Vec<SplatGpu>,
                                    pbr_vec: &mut Vec<u32>,
                                    gstex_vec: &mut Vec<SplatGstexUvGpu>,
                                    skin_vec: &mut Vec<([u16; 4], [f32; 4])>| {
                        if splats_vec.len() >= max_splats {
                            return;
                        }
                        let (base_t1, base_t2, base_r1, base_r2) =
                            if s_opts.anisotropic_fit && prefer_geom_axis && tri_aspect > 1.05 {
                                let proj = long_edge - n_e * long_edge.dot(n_e);
                                let t1_dir = proj.normalize_or_zero();
                                if t1_dir.length_squared() > 1e-4 {
                                    let t2_dir = n_e.cross(t1_dir).normalize_or_zero();
                                    let sqrt_a = tri_aspect.sqrt();
                                    let s1 = (tri_radius_tangent * sqrt_a)
                                        .min(long_len * 0.65)
                                        .max(1e-4);
                                    let mut s2 = (tri_radius_tangent / sqrt_a).max(1e-4);
                                    if geom_aspect > 4.0 && tri_walls.is_empty() {
                                        s2 = s2.min((tri_altitude * 0.75).max(1e-4));
                                    }
                                    (t1_dir, t2_dir, s1, s2)
                                } else {
                                    let (a, b) = tangent_basis(n_e);
                                    (a, b, tri_radius_tangent, tri_radius_tangent)
                                }
                            } else if let Some((iso_dir, edge_aspect)) =
                                if prefer_geom_axis { None } else { tex_edge_axis }
                            {
                                let proj = iso_dir - n_e * iso_dir.dot(n_e);
                                let t1_dir = proj.normalize_or_zero();
                                if t1_dir.length_squared() > 1e-4 {
                                    let t2_dir = n_e.cross(t1_dir).normalize_or_zero();
                                    let sqrt_a = edge_aspect.sqrt();
                                    let s1 = (tri_radius_tangent * sqrt_a)
                                        .min(long_len * 0.65)
                                        .max(1e-4);
                                    let s2 = (tri_radius_tangent / sqrt_a).max(1e-4);
                                    (t1_dir, t2_dir, s1, s2)
                                } else {
                                    let (a, b) = tangent_basis(n_e);
                                    (a, b, tri_radius_tangent, tri_radius_tangent)
                                }
                            } else if s_opts.anisotropic_fit && tri_aspect > 1.05 {
                                let proj = long_edge - n_e * long_edge.dot(n_e);
                                let t1_dir = proj.normalize_or_zero();
                                if t1_dir.length_squared() > 1e-4 {
                                    let t2_dir = n_e.cross(t1_dir).normalize_or_zero();
                                    let sqrt_a = tri_aspect.sqrt();
                                    let s1 = (tri_radius_tangent * sqrt_a)
                                        .min(long_len * 0.65)
                                        .max(1e-4);
                                    let s2 = (tri_radius_tangent / sqrt_a).max(1e-4);
                                    (t1_dir, t2_dir, s1, s2)
                                } else {
                                    let (a, b) = tangent_basis(n_e);
                                    (a, b, tri_radius_tangent, tri_radius_tangent)
                                }
                            } else {
                                let (a, b) = tangent_basis(n_e);
                                (a, b, tri_radius_tangent, tri_radius_tangent)
                            };
                        let (t1, t2, r1, r2) = if s_opts.anisotropic_fit && !tri_walls.is_empty() {
                            constrain_ellipse_to_seam_walls(
                                pos_e,
                                n_e,
                                base_t1,
                                base_t2,
                                base_r1,
                                base_r2,
                                tri_walls,
                                k_vis_fit,
                                tri_radius_tangent,
                                max_aspect,
                                long_len,
                            )
                        } else {
                            (base_t1, base_t2, base_r1, base_r2)
                        };
                        let cov = covariance_from_basis(t1, t2, n_e, r1, r2, tri_radius_normal);
                        let seed = (splats_vec.len() & 0xFF) as u8;
                        let mut sp = SplatGpu::new(
                            pos_e,
                            splat_opacity,
                            cov,
                            rgb,
                            0,
                            kind_id,
                            footprint,
                            seed,
                            n_e,
                            AnimMode::Static,
                            0.0,
                            0.0,
                            0.0,
                        );
                        if s_opts.oct12_normals {
                            sp.anim_extra[3] = pack_normal_oct12_anim(n_e, AnimMode::Static);
                        }
                        if local_mat_slot > 0 {
                            sp.cov1_kind[3] =
                                pack_kind_footprint_mat(kind_id, footprint, seed, local_mat_slot);
                        }
                        if any_gstex {
                            if let (Some((layer_idx, layer_flags, layer_nscale)), Some((grad_u, grad_v, uv_xf))) =
                                (prim_gstex, tri_gstex_grads)
                            {
                                // Use exact decoded stored normal so CPU baker & GPU resolve build identical ONB!
                                let n_stored = if s_opts.oct12_normals {
                                    unpack_normal_oct12_anim(sp.anim_extra[3]).0
                                } else {
                                    unpack_normal_anim(sp.anim_extra[3]).0
                                };
                                let (b1, b2) = canonical_splat_onb(n_stored);
                                let base_uv = if uv_xf.tex_coord == 1 { uv_1 } else { uv_0 };
                                let tuv = uv_xf.apply(base_uv);
                                let duv_b1 = [grad_u.dot(b1), grad_v.dot(b1)];
                                let duv_b2 = [grad_u.dot(b2), grad_v.dot(b2)];
                                gstex_vec.push(SplatGstexUvGpu::new(
                                    [tuv.x, tuv.y],
                                    duv_b1,
                                    duv_b2,
                                    layer_idx,
                                    layer_flags,
                                    layer_nscale,
                                ));
                            } else {
                                gstex_vec.push(SplatGstexUvGpu::default());
                            }
                        }
                        splats_vec.push(sp);
                        if any_pbr_maps {
                            pbr_vec.push(pbr_word);
                        }
                        if any_skinned {
                            if has_skin {
                                skin_vec.push(blend_triangle_skin_weights(
                                    prim.joints[i0],
                                    prim.weights[i0],
                                    prim.joints[i1],
                                    prim.weights[i1],
                                    prim.joints[i2],
                                    prim.weights[i2],
                                    b0,
                                    b1,
                                    b2,
                                ));
                            } else {
                                skin_vec.push(([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]));
                            }
                        }
                    };

                    emit_one(pos, n, &mut splats, &mut pbr_sideband, &mut gstex_uvs, &mut skin_weights);
                    if is_double && splats.len() < max_splats {
                        let back_offset = (tri_radius_normal * 0.65).max(5e-4);
                        emit_one(
                            pos - n * back_offset,
                            -n,
                            &mut splats,
                            &mut pbr_sideband,
                            &mut gstex_uvs,
                            &mut skin_weights,
                        );
                    }
                }
            }
        }
    }

    if splats.is_empty() {
        return Err("Mesh surface sampling produced 0 visible splats".to_string());
    }
    let mut wb = WorldBuffer::from_splats(name, splats);
    wb.skin_weights = skin_weights;
    wb.oct12_normals = s_opts.oct12_normals;
    if any_pbr_maps && pbr_sideband.len() == wb.splats.len() {
        wb.pbr = SplatPbrData {
            packed_u32: pbr_sideband,
        };
    }
    if any_gstex && gstex_uvs.len() == wb.splats.len() {
        wb.gstex = SplatGstexData {
            atlas_dim: gstex_atlas_dim,
            layers: gstex_layers,
            uvs: gstex_uvs,
        };
    }
    wb.import_warnings.extend(preprocess_warnings);
    Ok(wb)
}

/// Filter the full source footprint in linear tangent space. A single bilinear
/// fetch per atlas texel folds fine weave patterns into low-frequency stripes.
/// Keep the material's XY scale separate until shading.
fn bake_gstex_normals(src: &TextureImage, dim: u32, scale: u8) -> Vec<u8> {
    let neutral = || [128, 128, 255, scale].repeat(dim as usize * dim as usize);
    if src.width == 0 || src.height == 0 {
        return neutral();
    }
    let Some(mut rgb) = image::RgbaImage::from_raw(src.width, src.height, src.rgba.clone()) else {
        return neutral();
    };
    // Reconstruct the positive hemisphere of two-channel maps before averaging.
    // The RGB bytes already represent linear, signed vectors under an affine map.
    for p in rgb.pixels_mut() {
        let x = p[0] as f32 * (2.0 / 255.0) - 1.0;
        let y = p[1] as f32 * (2.0 / 255.0) - 1.0;
        let r2 = x * x + y * y;
        if p[2] < 26 || (p[2] > 251 && r2 > 0.04) {
            p[2] = (127.5 * (1.0 + (1.0 - r2).max(0.0).sqrt())).round() as u8;
        }
    }
    // Triangle widens with the reduction ratio on each axis, including for
    // non-square maps. Normalize only after both separable passes.
    let mut out = image::imageops::resize(&rgb, dim, dim, image::imageops::FilterType::Triangle);
    for p in out.pixels_mut() {
        let n = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) - Vec3::splat(127.5);
        let unit = if n.length_squared() > 1.0 && n.z > 0.0 {
            n.normalize()
        } else {
            Vec3::Z
        };
        for (dst, c) in p.0[..3].iter_mut().zip(unit.to_array()) {
            *dst = ((c + 1.0) * 127.5).round() as u8;
        }
        p[3] = scale;
    }
    out.into_raw()
}

/// P1: Deduplicate and pack glTF/OBJ primitive PBR textures into uniform `atlas_dim x atlas_dim`
/// `GstexMaterialLayer` arrays (up to 64 layers) in parallel on native targets.
fn build_gstex_material_layers(
    primitives: &[MeshPrimitive],
    weights: &[f64],
    atlas_dim: u32,
    ignore_normal_map: bool,
) -> (u32, Vec<GstexMaterialLayer>, Vec<Option<(u32, u32, f32)>>) {
    const MAX_GSTEX_LAYERS: usize = 64;
    let dim = atlas_dim.clamp(64, 1024).next_power_of_two().min(1024);
    let mut key_to_layer: HashMap<(Option<usize>, usize, usize, usize), (u32, u32, f32)> =
        HashMap::new();
    let mut layer_src_prims: Vec<usize> = Vec::new();
    let mut prim_info: Vec<Option<(u32, u32, f32)>> = vec![None; primitives.len()];

    for (pi, prim) in primitives.iter().enumerate() {
        let has_alb = prim.texture.is_some();
        let has_nrm = !ignore_normal_map && prim.normal_texture.is_some() && prim.normal_scale > 1e-5;
        let has_orm = prim.metallic_roughness_texture.is_some()
            || prim.specular_glossiness_texture.is_some()
            || prim.occlusion_texture.is_some();
        if !has_alb && !has_nrm && !has_orm {
            continue;
        }
        let alb_ptr = prim.texture.as_ref().map(|t| Arc::as_ptr(&t.image) as usize).unwrap_or(0);
        let nrm_ptr = if has_nrm {
            prim.normal_texture.as_ref().map(|t| Arc::as_ptr(&t.image) as usize).unwrap_or(0)
        } else {
            0
        };
        let orm_ptr = prim
            .metallic_roughness_texture
            .as_ref()
            .map(|t| Arc::as_ptr(&t.image) as usize)
            .unwrap_or(0);
        let key = (prim.gltf_material_idx, alb_ptr, nrm_ptr, orm_ptr);
        if let Some(&existing) = key_to_layer.get(&key) {
            prim_info[pi] = Some(existing);
            continue;
        }
        let layer_idx = layer_src_prims.len() as u32;
        let mut fl = 0u32;
        if has_alb {
            fl |= GSTEX_FLAG_HAS_ALBEDO;
        }
        if has_nrm {
            fl |= GSTEX_FLAG_HAS_NORMAL;
        }
        if has_orm {
            fl |= GSTEX_FLAG_HAS_ORM;
        }
        if prim.alpha_mode == AlphaMode::Mask {
            fl |= GSTEX_FLAG_ALPHA_MASK;
        }
        let nscale = if has_nrm {
            prim.normal_scale.clamp(0.0, 4.0)
        } else {
            1.0
        };
        key_to_layer.insert(key, (layer_idx, fl, nscale));
        layer_src_prims.push(pi);
        prim_info[pi] = Some((layer_idx, fl, nscale));
    }

    if layer_src_prims.is_empty() {
        return (0, Vec::new(), prim_info);
    }

    // Large glTF scenes can list tiny props before the street and facades.
    // Rank shared layers by their combined sampling weight before allocating textures.
    if layer_src_prims.len() > MAX_GSTEX_LAYERS {
        let mut totals = vec![0.0; layer_src_prims.len()];
        for (info, &weight) in prim_info.iter().zip(weights) {
            if let Some((layer, _, _)) = info {
                totals[*layer as usize] += weight;
            }
        }
        let mut order: Vec<_> = (0..totals.len()).collect();
        order.sort_by(|&a, &b| totals[b].total_cmp(&totals[a]));
        let mut remap = vec![None; totals.len()];
        for (new, &old) in order.iter().take(MAX_GSTEX_LAYERS).enumerate() {
            remap[old] = Some(new as u32);
        }
        layer_src_prims = order
            .iter()
            .take(MAX_GSTEX_LAYERS)
            .map(|&old| layer_src_prims[old])
            .collect();
        for info in &mut prim_info {
            *info = info.and_then(|(old, flags, scale)| {
                remap[old as usize].map(|layer| (layer, flags, scale))
            });
        }
    }

    let build_one_layer = |prim_idx: usize| -> GstexMaterialLayer {
        let prim = &primitives[prim_idx];
        let (_, fl, nscale) = prim_info[prim_idx].unwrap();
        let n_px = (dim as usize) * (dim as usize);
        let mut albedo_srgba = vec![255u8; n_px * 4];
        let mut orm_rgba = vec![255u8; n_px * 4];

        let rough_fac = if prim.roughness_factor.is_finite() {
            prim.roughness_factor.clamp(0.04, 1.0)
        } else {
            1.0
        };
        let metal_fac = if prim.metallic_factor.is_finite() {
            prim.metallic_factor.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let occ_str = prim.occlusion_strength.clamp(0.0, 1.0);
        let nscale_u8 = (nscale.clamp(0.0, 2.0) * 127.5).round() as u8;
        let normal_rgba = match &prim.normal_texture {
            Some(tex) if fl & GSTEX_FLAG_HAS_NORMAL != 0 => {
                bake_gstex_normals(&tex.image, dim, nscale_u8)
            }
            _ => [128, 128, 255, 128].repeat(n_px),
        };
        let inv_dim = 1.0 / (dim as f32);

        for y in 0..dim {
            let v = (y as f32 + 0.5) * inv_dim;
            for x in 0..dim {
                let u = (x as f32 + 0.5) * inv_dim;
                let uv = Vec2::new(u, v);
                let dst = ((y * dim + x) as usize) * 4;

                // 1. Albedo (sRGB RGBA8, pre-multiplied by linear base_color factor)
                let mut col = prim.base_color;
                if let Some(ref tex) = prim.texture {
                    let s = tex.image.sample_uv_wrapped(uv, tex.wrap_s, tex.wrap_t);
                    col[0] *= srgb_f32_to_linear(s[0]);
                    col[1] *= srgb_f32_to_linear(s[1]);
                    col[2] *= srgb_f32_to_linear(s[2]);
                    col[3] *= s[3];
                }
                albedo_srgba[dst] = linear_to_srgb_u8(col[0]);
                albedo_srgba[dst + 1] = linear_to_srgb_u8(col[1]);
                albedo_srgba[dst + 2] = linear_to_srgb_u8(col[2]);
                albedo_srgba[dst + 3] = (col[3].clamp(0.0, 1.0) * 255.0).round() as u8;

                // 3. ORM (R=roughness, G=metallic, B=ao, A=255)
                let mut r_val = rough_fac;
                let mut m_val = metal_fac;
                let mut ao_val = 1.0f32;
                if let Some(ref mr) = prim.metallic_roughness_texture {
                    let s = mr.image.sample_uv_wrapped(uv, mr.wrap_s, mr.wrap_t);
                    r_val = (s[1] * rough_fac).clamp(0.04, 1.0);
                    m_val = (s[2] * metal_fac).clamp(0.0, 1.0);
                } else if let Some(ref sg) = prim.specular_glossiness_texture {
                    let s = sg.image.sample_uv_wrapped(uv, sg.wrap_s, sg.wrap_t);
                    (m_val, r_val) =
                        spec_gloss_to_mr(prim.specular_factor, prim.glossiness_factor, s);
                }
                if let Some(ref occ) = prim.occlusion_texture {
                    let s = occ.image.sample_uv_wrapped(uv, occ.wrap_s, occ.wrap_t);
                    ao_val = (1.0 + occ_str * (s[0] - 1.0)).clamp(0.05, 1.0);
                }
                orm_rgba[dst] = (r_val * 255.0).round() as u8;
                orm_rgba[dst + 1] = (m_val * 255.0).round() as u8;
                orm_rgba[dst + 2] = (ao_val * 255.0).round() as u8;
                orm_rgba[dst + 3] = 255;
            }
        }

        GstexMaterialLayer {
            albedo_srgba,
            normal_rgba,
            orm_rgba,
            flags: fl,
            normal_scale: nscale,
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let layers: Vec<GstexMaterialLayer> = {
        let mut results: Vec<Option<GstexMaterialLayer>> = vec![None; layer_src_prims.len()];
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(8)
            .min(layer_src_prims.len().max(1));
        if threads > 1 {
            let chunk_sz = layer_src_prims.len().div_ceil(threads);
            std::thread::scope(|s| {
                let mut offset = 0usize;
                for slot_chunk in results.chunks_mut(chunk_sz) {
                    let start = offset;
                    offset += slot_chunk.len();
                    let src_slice = &layer_src_prims[start..start + slot_chunk.len()];
                    s.spawn(move || {
                        for (slot, &pi) in slot_chunk.iter_mut().zip(src_slice.iter()) {
                            *slot = Some(build_one_layer(pi));
                        }
                    });
                }
            });
            results.into_iter().map(|o| o.unwrap()).collect()
        } else {
            layer_src_prims.iter().map(|&pi| build_one_layer(pi)).collect()
        }
    };
    #[cfg(target_arch = "wasm32")]
    let layers: Vec<GstexMaterialLayer> = layer_src_prims.iter().map(|&pi| build_one_layer(pi)).collect();

    (dim, layers, prim_info)
}

#[test]
fn material_weights_redistribute_a_fixed_budget_and_bound_coverage() {
    let panel = |i| MeshPrimitive {
        positions: vec![Vec3::ZERO, Vec3::Y, Vec3::Z],
        indices: [0, 1, 2].repeat(128),
        gltf_material_idx: Some(i),
        ..Default::default()
    };
    let panels = [panel(0), panel(1)];
    let mut opts = AssetImportOptions {
        max_splats: 64,
        adaptive_detail: 0.0,
        anisotropic_fit: false,
        material_weights: [(1, 3.0)].into(),
        ..Default::default()
    };
    let bake = |opts: &AssetImportOptions| {
        bake_mesh_primitives_to_splats("panels", &panels, opts).unwrap()
    };
    let base = bake(&opts);
    opts.coverage_floor = 0.8;
    let covered = bake(&opts);
    assert_eq!(covered.splats.len(), 64);
    assert_eq!(base.splats.len(), covered.splats.len());
    // The first 16 samples are from material 0. Denser material 1 has a
    // smaller coverage floor and already meets it without dilation.
    for (i, (a, b)) in base.splats.iter().zip(&covered.splats).enumerate() {
        assert_eq!(a.position(), b.position());
        assert_eq!(b.cov1_kind[0] > a.cov1_kind[0], i < 16);
    }
}

#[test]
fn double_sided_sampling_reaches_both_halves_of_a_dense_mesh() {
    let panel = |x| MeshPrimitive {
        positions: vec![Vec3::X * x, Vec3::X * x + Vec3::Y, Vec3::X * x + Vec3::Z],
        indices: [0, 1, 2].repeat(64),
        double_sided: true,
        ..Default::default()
    };
    let opts = AssetImportOptions {
        max_splats: 64,
        adaptive_detail: 0.0,
        bake_double_sided: true,
        ..Default::default()
    };
    let world = bake_mesh_primitives_to_splats("panels", &[panel(0.0), panel(10.0)], &opts).unwrap();
    assert_eq!(world.splats.len(), 64);
    let right = world.splats.iter().filter(|s| s.pos_density[0] > 5.0).count();
    assert_eq!(right, 32);
    for pair in world.splats.chunks_exact(2) {
        let (front, _) = unpack_normal_anim(pair[0].anim_extra[3]);
        let (back, _) = unpack_normal_anim(pair[1].anim_extra[3]);
        assert!(front.dot(back) < -0.99);
    }
}

#[test]
fn gstex_filters_weave_before_normalizing_the_atlas() {
    // Four texels per output pixel. A center-only sample sees the two +X
    // texels and completely misses the opposing tilt at the edges.
    let src = TextureImage {
        width: 256,
        height: 64,
        rgba: [26, 128, 204, 255, 229, 128, 204, 255, 229, 128, 204, 255, 26, 128, 204, 255]
            .repeat(64 * 64),
    };
    let prim = MeshPrimitive {
        normal_texture: Some(TextureBinding::from_image(src)),
        normal_scale: 0.5,
        ..Default::default()
    };
    let (_, layers, _) = build_gstex_material_layers(&[prim], &[1.0], 64, false);
    for row in layers[0].normal_rgba.chunks_exact(64 * 4) {
        for p in row[4..63 * 4].chunks_exact(4) {
            assert!(p[0].abs_diff(128) <= 2 && p[1].abs_diff(128) <= 2);
            assert_eq!(&p[2..], &[255, 64]);
        }
    }
}

#[test]
fn gstex_preserves_coherent_rg_normals_and_handles_truncated_input() {
    let mut src = TextureImage {
        width: 128,
        height: 128,
        rgba: [204, 128, 0, 255].repeat(128 * 128),
    };
    let atlas = bake_gstex_normals(&src, 64, 128);
    for p in atlas.chunks_exact(4) {
        assert!(p[0].abs_diff(204) <= 1 && p[2].abs_diff(229) <= 1);
    }
    src.rgba.truncate(3);
    assert_eq!(bake_gstex_normals(&src, 64, 128), [128, 128, 255, 128].repeat(64 * 64));
}

#[test]
fn gstex_prioritizes_shared_surfaces_over_early_small_props() {
    let texture = TextureBinding::from_image(TextureImage {
        width: 1,
        height: 1,
        rgba: vec![255; 4],
    });
    let primitives: Vec<_> = (0..66)
        .map(|i| MeshPrimitive {
            texture: Some(texture.clone()),
            gltf_material_idx: Some(i.min(64)),
            ..Default::default()
        })
        .collect();
    let mut weights = [1.0; 66];
    weights[64..].fill(0.75);
    let (_, layers, info) = build_gstex_material_layers(&primitives, &weights, 64, false);
    assert_eq!(layers.len(), 64);
    assert_eq!(info[64].unwrap().0, 0);
    assert_eq!(info[64], info[65]);
    assert_eq!(info[0].unwrap().0, 1);
    assert!(info[63].is_none());
}

#[test]
fn spec_gloss_linearizes_rgb_but_preserves_linear_alpha() {
    let (metal, rough) = spec_gloss_to_mr([1.0; 3], 0.8, [0.4, 0.4, 0.4, 0.75]);
    assert_eq!(metal, 0.0);
    assert!((rough - 0.4).abs() < 1e-6);
}

#[test]
fn coplanar_uv_seam_constrains_narrow_strip_and_neighboring_tiles() {
    // Synthetic Sponza-like floor: two 2.0m x 0.9m light tiles flanking a 2.0m x 0.046m dark seam
    // on Y = 0, with a strong cross-seam texture gradient inside the seam to ensure `tex_edge_axis`
    // cannot twist seam splats across the narrow strip.
    let mut tex_rgba = vec![220u8; 64 * 64 * 4];
    for y in 0..64 {
        for x in 0..64 {
            let idx = (y * 64 + x) * 4;
            if x >= 60 {
                // Dark seam strip with strong V-direction stripes (gradient along strip -> isophote across strip!).
                let v = if (y / 4) % 2 == 0 { 15u8 } else { 95u8 };
                tex_rgba[idx] = v;
                tex_rgba[idx + 1] = v;
                tex_rgba[idx + 2] = v;
            } else {
                tex_rgba[idx] = 210;
                tex_rgba[idx + 1] = 205;
                tex_rgba[idx + 2] = 195;
            }
            tex_rgba[idx + 3] = 255;
        }
    }
    let tex = TextureBinding::from_image(TextureImage {
        width: 64,
        height: 64,
        rgba: tex_rgba,
    });

    let seam_z0 = 0.0f32;
    let seam_z1 = 0.046f32;
    let len_x = 2.0f32;
    // Left tile z in [-0.9, 0.0], Seam z in [0.0, 0.046], Right tile z in [0.046, 0.946].
    let positions = vec![
        // Left tile (0..4)
        Vec3::new(0.0, 0.0, -0.9),
        Vec3::new(len_x, 0.0, -0.9),
        Vec3::new(len_x, 0.0, seam_z0),
        Vec3::new(0.0, 0.0, seam_z0),
        // Seam strip (4..8) - shares 3D edges at z=0 and z=0.046 with discontinuous UVs
        Vec3::new(0.0, 0.0, seam_z0),
        Vec3::new(len_x, 0.0, seam_z0),
        Vec3::new(len_x, 0.0, seam_z1),
        Vec3::new(0.0, 0.0, seam_z1),
        // Right tile (8..12)
        Vec3::new(0.0, 0.0, seam_z1),
        Vec3::new(len_x, 0.0, seam_z1),
        Vec3::new(len_x, 0.0, 0.946),
        Vec3::new(0.0, 0.0, 0.946),
    ];
    let normals = vec![Vec3::Y; positions.len()];
    let uvs = vec![
        // Left tile UV in [0.1, 0.5]
        Vec2::new(0.1, 0.0),
        Vec2::new(0.1, 1.0),
        Vec2::new(0.5, 1.0),
        Vec2::new(0.5, 0.0),
        // Seam UV in [0.96, 0.99]
        Vec2::new(0.96, 0.0),
        Vec2::new(0.96, 1.0),
        Vec2::new(0.99, 1.0),
        Vec2::new(0.99, 0.0),
        // Right tile UV in [0.1, 0.5]
        Vec2::new(0.1, 0.0),
        Vec2::new(0.1, 1.0),
        Vec2::new(0.5, 1.0),
        Vec2::new(0.5, 0.0),
    ];
    let indices = vec![
        0, 2, 1, 0, 3, 2, // left tile
        4, 6, 5, 4, 7, 6, // seam strip
        8, 10, 9, 8, 11, 10, // right tile
    ];

    let prim = MeshPrimitive {
        positions,
        normals,
        uvs,
        indices,
        base_color: [1.0; 4],
        texture: Some(tex),
        ..Default::default()
    };
    for (stylize_pixel, k_vis) in [(false, 1.983f32), (true, 1.665f32)] {
        let opts = AssetImportOptions {
            max_splats: 4_000,
            stylize_pixel,
            adaptive_detail: 1.3,
            anisotropic_fit: true,
            coverage_floor: 0.76,
            ..Default::default()
        };
        let wb =
            bake_mesh_primitives_to_splats("floor_seam_test", std::slice::from_ref(&prim), &opts)
                .unwrap();

        // Exact visible half-extent along Z for a flat splat (`alpha >= 0.14`).
        // Covariance entry `cov_zz = cov1_kind[2]` gives variance along Z, so std_z = sqrt(cov_zz).
        let mut seam_count = 0usize;
        let mut tile_near_seam_count = 0usize;
        let mut max_seam_spill = 0.0f32;
        let mut max_tile_spill = 0.0f32;
        let mut max_seam_x_sigma = 0.0f32;

        for sp in &wb.splats {
            let z = sp.pos_density[2];
            let sigma_x = sp.cov0_color[0].max(0.0).sqrt();
            let sigma_z = sp.cov1_kind[2].max(0.0).sqrt();
            let reach_z = k_vis * sigma_z;
            if z >= seam_z0 - 1e-5 && z <= seam_z1 + 1e-5 {
                seam_count += 1;
                max_seam_x_sigma = max_seam_x_sigma.max(sigma_x);
                let spill_lo = (seam_z0 - (z - reach_z)).max(0.0);
                let spill_hi = ((z + reach_z) - seam_z1).max(0.0);
                max_seam_spill = max_seam_spill.max(spill_lo).max(spill_hi);
            } else if z < seam_z0 && (seam_z0 - z) < 0.08 {
                tile_near_seam_count += 1;
                max_tile_spill = max_tile_spill.max(((z + reach_z) - seam_z0).max(0.0));
            } else if z > seam_z1 && (z - seam_z1) < 0.08 {
                tile_near_seam_count += 1;
                max_tile_spill = max_tile_spill.max((seam_z1 - (z - reach_z)).max(0.0));
            }
        }

        assert!(
            seam_count >= 20,
            "stylize_pixel={stylize_pixel}: Expected seam splats, got {seam_count}"
        );
        assert!(
            tile_near_seam_count >= 20,
            "stylize_pixel={stylize_pixel}: Expected near-seam tile splats, got {tile_near_seam_count}"
        );
        assert!(
            max_seam_spill < 0.002,
            "stylize_pixel={stylize_pixel}: Seam splats spilled {max_seam_spill:.4}m outside the 4.6cm seam!"
        );
        assert!(
            max_tile_spill < 0.002,
            "stylize_pixel={stylize_pixel}: Tile splats spilled {max_tile_spill:.4}m into the 4.6cm seam!"
        );
        assert!(
            max_seam_x_sigma > 0.02,
            "stylize_pixel={stylize_pixel}: Seam splats lost along-seam continuity: max_seam_x_sigma={max_seam_x_sigma:.4}"
        );
    }
}

#[test]
fn repeat_wrap_integer_uv_boundary_is_not_treated_as_seam() {
    // Two coplanar quads meeting at x=1 with Repeat-wrapped continuous UVs (u=1.0 meets u=0.0).
    let positions = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
    ];
    let uvs = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];
    let prim = MeshPrimitive {
        positions,
        normals: vec![Vec3::Y; 8],
        uvs,
        indices: vec![0, 2, 1, 0, 3, 2, 4, 6, 5, 4, 7, 6],
        base_color: [1.0; 4],
        ..Default::default()
    };
    let idx = detect_coplanar_uv_seam_walls(&[prim], 1000.0);
    assert!(
        idx.walls.is_empty(),
        "Continuous Repeat-wrapped u=1.0/u=0.0 boundary must not generate seam walls"
    );
}

/// Decode mip 0 of a DDS buffer (including DX10 BC1-BC7 compressed textures) into an `image::DynamicImage`.
fn decode_dds_to_dynamic_image(bytes: &[u8]) -> Result<image::DynamicImage, String> {
    let mut decoder = dds::Decoder::new(std::io::Cursor::new(bytes))
        .map_err(|e| format!("Failed to decode DDS header: {e}"))?;
    let size = decoder.main_size();
    if size.is_empty() || size.width > 16_384 || size.height > 16_384 {
        return Err(format!("Invalid DDS dimensions {}x{}", size.width, size.height));
    }
    let byte_len = (size.pixels() as usize)
        .checked_mul(4)
        .ok_or_else(|| "DDS image byte size overflow".to_string())?;
    let mut rgba = vec![0u8; byte_len];
    let view = dds::ImageViewMut::new(&mut rgba, size, dds::ColorFormat::RGBA_U8)
        .ok_or_else(|| "Failed to allocate DDS ImageViewMut".to_string())?;
    decoder
        .read_surface(view)
        .map_err(|e| format!("Failed to decode DDS surface: {e}"))?;
    let buf = image::RgbaImage::from_raw(size.width, size.height, rgba)
        .ok_or_else(|| "Failed to wrap decoded DDS pixels".to_string())?;
    Ok(image::DynamicImage::ImageRgba8(buf))
}

/// Keep the material table, per-splat PBR values and GStex atlas on the same
/// dielectric threshold. Only texture RGB is sRGB, factors and alpha are linear.
#[inline]
pub(super) fn spec_gloss_to_mr(
    specular: [f32; 3],
    glossiness: f32,
    texel: [f32; 4],
) -> (f32, f32) {
    let peak = (srgb_f32_to_linear(texel[0]) * specular[0])
        .max(srgb_f32_to_linear(texel[1]) * specular[1])
        .max(srgb_f32_to_linear(texel[2]) * specular[2]);
    let metal = if peak > 0.20 {
        ((peak - 0.04) / 0.96).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (metal, (1.0 - glossiness * texel[3]).clamp(0.04, 1.0))
}

#[inline]
pub fn srgb_f32_to_linear(s: f32) -> f32 {
    let c = s.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_f32(l: f32) -> f32 {
    let c = l.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Exported universal triangle mesh buffers built from a slice of `SplatGpu`
/// (each splat becomes an oriented 6-vertex, 8-triangle ellipsoid octahedron matching its
/// exact 3D principal axes and sRGB color so Blender/Unity/Godot/OS viewers render accurately).
#[derive(Clone, Debug)]
pub struct ExportedMeshBuffers {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors_rgba: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub min_pos: [f32; 3],
    pub max_pos: [f32; 3],
}

/// Convert `splats` into an oriented, vertex-colored universal triangle mesh (`6 verts / 8 tris` per splat).
pub fn splats_to_export_mesh(splats: &[SplatGpu], coord: CoordSystem) -> ExportedMeshBuffers {
    // Cap at 150k splats (~900k verts) if exporting huge clouds to mesh so indices stay valid u32
    let stride = (splats.len() / 150_000).max(1);
    let count = splats.len().div_ceil(stride);
    let mut positions = Vec::with_capacity(count * 6);
    let mut normals = Vec::with_capacity(count * 6);
    let mut colors_rgba = Vec::with_capacity(count * 6);
    let mut indices = Vec::with_capacity(count * 24);
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);

    const OCT_DIRS: [Vec3; 6] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    const OCT_TRIS: [[u32; 3]; 8] = [
        [0, 2, 4],
        [4, 2, 1],
        [1, 2, 5],
        [5, 2, 0],
        [4, 3, 0],
        [1, 3, 4],
        [5, 3, 1],
        [0, 3, 5],
    ];

    for (idx, s) in splats.iter().enumerate() {
        if idx % stride != 0 {
            continue;
        }
        let (pos, sc, q, rgb, op) = splat_to_gaussian(s, CoordSystem::SplaxYUp);
        let p_out = convert_pos(pos, coord);
        let rot = Mat3::from_quat(q);
        // Scale factor ~1.35× sigma gives cohesive watertight pixel-art appearance in external viewers
        let sx = (sc.x * 1.35).clamp(0.005, 5.0);
        let sy = (sc.y * 1.35).clamp(0.005, 5.0);
        let sz = (sc.z * 1.35).clamp(0.005, 5.0);
        let col = [
            srgb_u8_to_linear(rgb[0]),
            srgb_u8_to_linear(rgb[1]),
            srgb_u8_to_linear(rgb[2]),
            op.clamp(0.05, 1.0),
        ];

        let base = positions.len() as u32;
        for d in OCT_DIRS {
            let local = Vec3::new(d.x * sx, d.y * sy, d.z * sz);
            let wp = p_out + convert_pos(rot * local, coord);
            let wn = convert_pos((rot * d).normalize_or_zero(), coord).normalize_or_zero();
            bmin = bmin.min(wp);
            bmax = bmax.max(wp);
            positions.push(wp.to_array());
            normals.push(if wn.length_squared() > 1e-4 { wn.to_array() } else { [0.0, 1.0, 0.0] });
            colors_rgba.push(col);
        }
        for tri in OCT_TRIS {
            indices.push(base + tri[0]);
            indices.push(base + tri[1]);
            indices.push(base + tri[2]);
        }
    }

    if !bmin.is_finite() {
        bmin = Vec3::ZERO;
        bmax = Vec3::ZERO;
    }

    ExportedMeshBuffers {
        positions,
        normals,
        colors_rgba,
        indices,
        min_pos: bmin.to_array(),
        max_pos: bmax.to_array(),
    }
}

#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_u8(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}
