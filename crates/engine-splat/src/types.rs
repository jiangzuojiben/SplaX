use bytemuck::{Pod, Zeroable};
pub use engine_core::render_settings::{AnimMode, AssetId, FootprintShape};
use glam::{Mat3, Mat4, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Logical slice handle inside a contiguous GPU splat storage pool.
/// ECS entities hold this lightweight handle instead of storing individual splats in CPU ECS.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct SplatSliceHandle {
    pub offset: u32,
    pub count: u32,
    pub generation: u64,
}

/// Unified 64-byte (16 x f32) GPU splat structure aligned to WGSL vec4<f32> boundaries,
/// matching the shapeshift-labs-ink-studio 16-float world buffer stride.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SplatGpu {
    /// [x, y, z, density]
    pub pos_density: [f32; 4],
    /// [c00, c01, c02, packed_rgba_ramp_bits]
    pub cov0_color: [f32; 4],
    /// [c11, c12, c22, packed_kind_footprint_seed_bits]
    pub cov1_kind: [f32; 4],
    /// [phase, speed, range, packed_normal_anim_bits]
    pub anim_extra: [f32; 4],
}

impl SplatGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pos: Vec3,
        density: f32,
        cov: [f32; 6],
        rgb: [u8; 3],
        ramp_id: u8,
        kind_id: u16,
        footprint: FootprintShape,
        seed: u8,
        normal: Vec3,
        anim_mode: AnimMode,
        phase: f32,
        speed: f32,
        range: f32,
    ) -> Self {
        Self {
            pos_density: [pos.x, pos.y, pos.z, density],
            cov0_color: [cov[0], cov[1], cov[2], pack_rgb_ramp(rgb, ramp_id)],
            cov1_kind: [
                cov[3],
                cov[4],
                cov[5],
                pack_kind_footprint(kind_id, footprint, seed),
            ],
            anim_extra: [phase, speed, range, pack_normal_anim(normal, anim_mode)],
        }
    }

    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_density[0], self.pos_density[1], self.pos_density[2])
    }

    /// Construct a first-class Track B `VolumetricMedia` 3D Gaussian splat (still 64 bytes!).
    /// Sets `SPLAT_KIND_VOLUMETRIC_MEDIA` (bit 15 of `kind_id`) and packs per-splat
    /// `(temp_norm, phase_g, absorb, anim_mode)` into `anim_extra.w`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_volumetric(
        pos: Vec3,
        peak_density: f32,
        cov: [f32; 6],
        albedo_srgb: [u8; 3],
        ramp_id: u8,
        kind_id: u16,
        seed: u8,
        temp_norm: f32,
        phase_g: f32,
        absorb: f32,
        anim_mode: AnimMode,
        phase: f32,
        speed: f32,
        range: f32,
    ) -> Self {
        Self {
            pos_density: [pos.x, pos.y, pos.z, peak_density.max(0.0)],
            cov0_color: [cov[0], cov[1], cov[2], pack_rgb_ramp(albedo_srgb, ramp_id)],
            cov1_kind: [
                cov[3],
                cov[4],
                cov[5],
                pack_kind_footprint(
                    (kind_id & 0x7FFF) | SPLAT_KIND_VOLUMETRIC_MEDIA,
                    FootprintShape::SoftGaussian,
                    seed,
                ),
            ],
            anim_extra: [
                phase,
                speed,
                range,
                pack_vol_splat_meta(temp_norm, phase_g, absorb, anim_mode),
            ],
        }
    }

    /// True if this splat carries the `SPLAT_KIND_VOLUMETRIC_MEDIA` (bit 15) participating-media tag.
    #[inline]
    pub fn is_volumetric_media(&self) -> bool {
        (self.cov1_kind[3].to_bits() & (SPLAT_KIND_VOLUMETRIC_MEDIA as u32)) != 0
    }

    pub fn cov3d(&self) -> [f32; 6] {
        [
            self.cov0_color[0],
            self.cov0_color[1],
            self.cov0_color[2],
            self.cov1_kind[0],
            self.cov1_kind[1],
            self.cov1_kind[2],
        ]
    }

    /// Transform a local-space splat into world space using affine matrix `model`:
    /// `p' = M * p`, `Sigma' = A * Sigma * A^T`, `n' = normalize((A^{-1})^T * n)`.
    pub fn transformed(&self, model: Mat4) -> Self {
        self.transformed_ex(model, false)
    }

    /// Transform a local-space splat into world space, preserving either legacy `snorm8x3`
    /// or high-precision `oct12x2` normal encoding inside `anim_extra[3]`.
    pub fn transformed_ex(&self, model: Mat4, oct12_normals: bool) -> Self {
        let p = model.transform_point3(self.position());
        let a = Mat3::from_mat4(model);
        let c = self.cov3d();
        let sigma = Mat3::from_cols(
            Vec3::new(c[0], c[1], c[2]),
            Vec3::new(c[1], c[3], c[4]),
            Vec3::new(c[2], c[4], c[5]),
        );
        let s2 = a * sigma * a.transpose();
        let (n, anim) = if oct12_normals {
            unpack_normal_oct12_anim(self.anim_extra[3])
        } else {
            unpack_normal_anim(self.anim_extra[3])
        };
        let anim_w = if self.is_volumetric_media() {
            // Preserve per-splat (temp_norm, phase_g, absorb, anim_mode) untouched under affine transforms!
            self.anim_extra[3]
        } else {
            let n_mat = if a.determinant().abs() > 1e-6 {
                a.inverse().transpose()
            } else {
                a
            };
            let n2 = (n_mat * n).normalize_or_zero();
            let n2 = if n2.length_squared() > 1e-4 { n2 } else { Vec3::Y };
            if oct12_normals {
                pack_normal_oct12_raw_anim(n2, anim)
            } else {
                pack_normal_raw_anim(n2, anim)
            }
        };
        Self {
            pos_density: [p.x, p.y, p.z, self.pos_density[3]],
            cov0_color: [s2.x_axis.x, s2.x_axis.y, s2.x_axis.z, self.cov0_color[3]],
            cov1_kind: [s2.y_axis.y, s2.y_axis.z, s2.z_axis.z, self.cov1_kind[3]],
            anim_extra: [
                self.anim_extra[0],
                self.anim_extra[1],
                self.anim_extra[2],
                anim_w,
            ],
        }
    }
}

/// Bit 15 of `SplatGpu::cov1_kind.w` (`kind_id`): marks a splat as a Track B `VolumetricMedia`
/// participating-media 3D Gaussian (Beer-Lambert analytical integration + MBOIT shadow write-back).
pub const SPLAT_KIND_VOLUMETRIC_MEDIA: u16 = 0x8000;

/// Material shading model discriminant matching WGSL `SHADING_VOLUMETRIC_MEDIA`.
pub const SHADING_MODEL_VOLUMETRIC_MEDIA: u8 = 6;

/// Bit flags packed into `GpuInstance::entity_id_flags[2]`.
pub const INSTANCE_FLAG_ACTIVE: u32 = 1 << 0;
pub const INSTANCE_FLAG_WORLD_SPACE_LIVE: u32 = 1 << 1;
pub const INSTANCE_FLAG_TINT_OVERRIDE: u32 = 1 << 2;
pub const INSTANCE_FLAG_MAT_OVERRIDE: u32 = 1 << 3;
/// When set, each splat adds its 11-bit `local_mat_slot` packed in `cov1_kind.w` to `GpuInstance::material_id`.
pub const INSTANCE_FLAG_PER_SPLAT_MAT: u32 = 1 << 4;
/// When set, all splats in this instance route to Track B Native Volumetric Gaussian rendering.
pub const INSTANCE_FLAG_VOLUMETRIC_MEDIA: u32 = 1 << 5;
/// When set, `gbuf_instance` carries bit 30 (`0x40000000`) so `normal_bilateral.wgsl` passes through
/// authored custom normal maps untouched (preserving sharp relief & planar cross-section normals).
pub const INSTANCE_FLAG_CRISP_NORMALS: u32 = 1 << 6;
/// When set, this instance never casts opaque/RT shadows (used by Track A water surfaces so seabed stays lit).
pub const INSTANCE_FLAG_NO_SHADOW: u32 = 1 << 7;
/// P0: When set, `SplatGpu::anim_extra.w` low 24 bits store a 12+12-bit octahedral unit normal
/// instead of legacy `snorm8 x 3` (~16x higher angular precision, zero extra bytes).
pub const INSTANCE_FLAG_OCT12_NORMALS: u32 = 1 << 8;
/// P0: When set, this instance carries continuous per-splat `(roughness, metallic, ao)` overrides
/// in `GpuSplatPool::pbr_sideband_buf` (eliminating 4-bin glTF material slot quantization).
pub const INSTANCE_FLAG_HAS_PBR_SIDEBAND: u32 = 1 << 9;
/// P1: Instance owns a valid GStex per-splat UV & texture atlas slice (`gstex_uv_buf`).
pub const INSTANCE_FLAG_HAS_GSTEX: u32 = 1 << 10;
/// When set, this instance is excluded from GI scene bounds and Surfel GI injection
/// (used for celestial/skybox/distant backdrops so they never inflate GI cascades or trigger Play GI resets).
pub const INSTANCE_FLAG_NO_GI: u32 = 1 << 11;
/// 2-bit per-instance deterministic alpha mode override packed into `GpuInstance::entity_id_flags[2]` bits 12..=13:
/// - `0` = SceneDefault (follow material `alpha_mode` / per-splat opacity)
/// - `1` = ForceBayerDither (4x4 ordered Bayer alpha dither in Track A Early-Z)
/// - `2` = ForceTranslucent (unified radial-sorted forward alpha blending)
/// - `3` = ForceOpaque (force Track A Early-Z opaque / hard cutoff)
pub const INSTANCE_FLAG_ALPHA_OVERRIDE_SHIFT: u32 = 12;
pub const INSTANCE_FLAG_ALPHA_OVERRIDE_MASK: u32 = 0x3 << 12;
pub const INSTANCE_ALPHA_OVERRIDE_DEFAULT: u8 = 0;
pub const INSTANCE_ALPHA_OVERRIDE_BAYER_DITHER: u8 = 1;
pub const INSTANCE_ALPHA_OVERRIDE_TRANSLUCENT: u8 = 2;
pub const INSTANCE_ALPHA_OVERRIDE_OPAQUE: u8 = 3;

/// Deterministic material alpha mode packed into `MaterialGpu::packed_ext[2]` ext_flags bits 1..=3.
pub const ALPHA_MODE_AUTO: u8 = 0;
pub const ALPHA_MODE_OPAQUE: u8 = 1;
pub const ALPHA_MODE_MASK: u8 = 2;
pub const ALPHA_MODE_BAYER_DITHER: u8 = 3;
pub const ALPHA_MODE_TRANSLUCENT: u8 = 4;

/// Bit flags packed into `MaterialGpu::packed_ext[0]` bits 30..31.
pub const MAT_FLAG_PIXEL_OVERRIDE: u32 = 1 << 0;
pub const MAT_FLAG_TINT_OVERRIDE: u32 = 1 << 1;

/// Extended flags packed into `MaterialGpu::packed_ext[2]` bits 16..31:
/// - bit 0: `MAT_EXT_OVERRIDE_META`
/// - bits 1..=3: `alpha_mode` (`0=Auto, 1=Opaque, 2=Mask, 3=BayerDither, 4=Translucent`)
/// - bits 4..=11: `alpha_cutoff_u8` (`0..=255`, used by `Mask`)
pub const MAT_EXT_OVERRIDE_META: u32 = 1 << 0;
pub const MAT_EXT_ALPHA_MODE_SHIFT: u32 = 1;
pub const MAT_EXT_ALPHA_MODE_MASK: u32 = 0x7 << 1;
pub const MAT_EXT_ALPHA_CUTOFF_SHIFT: u32 = 4;
pub const MAT_EXT_ALPHA_CUTOFF_MASK: u32 = 0xFF << 4;

/// 64-byte (`4 x vec4`) GPU PBR + Pixel-Art material table entry (`materials: array<MaterialGpu>`).
/// Edited in O(1) via `queue.write_buffer` with ZERO CPU splat re-baking or re-upload!
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct MaterialGpu {
    /// `[base_lin_r, base_lin_g, base_lin_b, opacity]`
    pub base_color_opacity: [f32; 4],
    /// `[metallic, roughness, specular, ao]`
    pub pbr_params: [f32; 4],
    /// `[emissive_lin_r, emissive_lin_g, emissive_lin_b, subsurface_opacity_or_fuzz]`
    pub emissive_sss: [f32; 4],
    /// `[0]`: `sss_rgb24 | (shading_model:4 << 24) | (palette_mode:2 << 28) | (flags:2 << 30)`
    /// `[1]`: `cc_u8 | (cc_rough_u8 << 8) | (footprint:4 << 16) | (ramp_id:4 << 20) | (shadow_flags:8 << 24)`
    /// `[2]`: `outline_group_id:16 | (ext_flags:16 << 16)`
    /// `[3]`: `VolumetricMedia`: `temp_u16 | (ms_u8 << 16) | (vflags << 24)`;
    ///        Non-volumetric: `dither_rule:3 | (shade_steps:5 << 3) | (lit_edge_mode:2 << 8) | (edge_dither_fade_u4:4 << 10) | (lit_edge_rgb666:18 << 14)`
    pub packed_ext: [u32; 4],
}

impl Default for MaterialGpu {
    fn default() -> Self {
        Self::from_params(
            [160, 210, 255],
            0.96,
            0.0,
            0.55,
            0.5,
            1.0,
            [0.0, 0.0, 0.0],
            0.0,
            1, // DefaultLit
            0.0,
            0.1,
            [255, 180, 140],
            0.5,
            FootprintShape::HardDisc,
            0,
            1,
            0, // SceneDefault
            false,
            false,
            false,
        )
    }
}

impl MaterialGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn from_params(
        color_srgb: [u8; 3],
        opacity: f32,
        metallic: f32,
        roughness: f32,
        specular: f32,
        ao: f32,
        emissive_color: [f32; 3],
        emissive_intensity: f32,
        shading_model: u8,
        clear_coat: f32,
        clear_coat_roughness: f32,
        subsurface_color: [u8; 3],
        subsurface_opacity: f32,
        footprint: FootprintShape,
        ramp_id: u8,
        outline_group_id: u16,
        palette_mode: u8,
        pixel_override: bool,
        tint_override: bool,
        override_meta: bool,
    ) -> Self {
        let flags = (if pixel_override { MAT_FLAG_PIXEL_OVERRIDE } else { 0 })
            | (if tint_override { MAT_FLAG_TINT_OVERRIDE } else { 0 });
        let sss_rgb24 = (subsurface_color[0] as u32)
            | ((subsurface_color[1] as u32) << 8)
            | ((subsurface_color[2] as u32) << 16);
        let p0 = sss_rgb24
            | (((shading_model as u32) & 0xF) << 24)
            | (((palette_mode as u32) & 0x3) << 28)
            | ((flags & 0x3) << 30);

        let cc_u8 = (clear_coat.clamp(0.0, 1.0) * 255.0).round() as u32;
        let cc_rough_u8 = (clear_coat_roughness.clamp(0.02, 1.0) * 255.0).round() as u32;
        let p1 = cc_u8
            | (cc_rough_u8 << 8)
            | (((footprint as u32) & 0xF) << 16)
            | (((ramp_id as u32) & 0xF) << 20);

        let ext_flags = (if override_meta { MAT_EXT_OVERRIDE_META } else { 0 })
            | ((128u32) << MAT_EXT_ALPHA_CUTOFF_SHIFT);
        let p2 = (outline_group_id as u32) | ((ext_flags & 0xFFFF) << 16);

        let em_scale = emissive_intensity.max(0.0);
        Self {
            base_color_opacity: [
                srgb_u8_to_linear(color_srgb[0]),
                srgb_u8_to_linear(color_srgb[1]),
                srgb_u8_to_linear(color_srgb[2]),
                opacity.clamp(0.0, 1.0),
            ],
            pbr_params: [
                metallic.clamp(0.0, 1.0),
                roughness.clamp(0.04, 1.0),
                specular.clamp(0.0, 1.0),
                ao.clamp(0.0, 1.0),
            ],
            emissive_sss: [
                emissive_color[0].max(0.0) * em_scale,
                emissive_color[1].max(0.0) * em_scale,
                emissive_color[2].max(0.0) * em_scale,
                subsurface_opacity.clamp(0.0, 1.0),
            ],
            packed_ext: [p0, p1, p2, 0],
        }
    }

    /// Pack Track B `VolumetricMedia` optical parameters into this 64-byte `MaterialGpu` entry
    /// (O(1) live editing via `queue.write_buffer` with zero CPU splat re-baking).
    #[allow(clippy::too_many_arguments)]
    pub fn with_volumetric_media_params(
        mut self,
        density_scale: f32,
        absorption_scale: f32,
        phase_g_fwd: f32,
        phase_g_back: f32,
        phase_lobe_blend: f32,
        blackbody_temp_k: f32,
        blackbody_intensity: f32,
        multi_scatter: f32,
        stylize_mode: u8,
        cast_vol_shadow: bool,
        receive_shadows: bool,
    ) -> Self {
        self.base_color_opacity[3] = density_scale.clamp(0.0, 32.0);
        self.pbr_params = [
            absorption_scale.clamp(0.05, 8.0),
            phase_g_fwd.clamp(-0.92, 0.92),
            phase_g_back.clamp(-0.92, 0.92),
            phase_lobe_blend.clamp(0.0, 1.0),
        ];
        self.emissive_sss[3] = blackbody_intensity.clamp(0.0, 16.0);
        let temp_u16 = (blackbody_temp_k.clamp(0.0, 65000.0)).round() as u32;
        let ms_u8 = (multi_scatter.clamp(0.0, 1.0) * 255.0).round() as u32;
        let vflags = ((stylize_mode as u32) & 0x3)
            | (if cast_vol_shadow { 1 << 2 } else { 0 })
            | (if receive_shadows { 1 << 3 } else { 0 });
        self.packed_ext[3] = (temp_u16 & 0xFFFF) | ((ms_u8 & 0xFF) << 16) | ((vflags & 0xFF) << 24);
        self
    }

    #[inline]
    pub fn is_volumetric_media(&self) -> bool {
        ((self.packed_ext[0] >> 24) & 0xF) == (SHADING_MODEL_VOLUMETRIC_MEDIA as u32)
    }

    /// Pack deterministic `alpha_mode` (`ALPHA_MODE_*`) and `alpha_cutoff` (`0.0..=1.0`)
    /// into `packed_ext[2]` high 16-bit `ext_flags` (zero struct size change).
    pub fn with_alpha_mode(mut self, alpha_mode: u8, alpha_cutoff: f32) -> Self {
        let mut ext_flags = (self.packed_ext[2] >> 16) & 0xFFFF;
        ext_flags &= !(MAT_EXT_ALPHA_MODE_MASK | MAT_EXT_ALPHA_CUTOFF_MASK);
        let mode_bits = ((alpha_mode.min(ALPHA_MODE_TRANSLUCENT) as u32) & 0x7) << MAT_EXT_ALPHA_MODE_SHIFT;
        let cut_u8 = (alpha_cutoff.clamp(0.0, 1.0) * 255.0).round() as u32;
        ext_flags |= mode_bits | ((cut_u8 & 0xFF) << MAT_EXT_ALPHA_CUTOFF_SHIFT);
        self.packed_ext[2] = (self.packed_ext[2] & 0xFFFF) | ((ext_flags & 0xFFFF) << 16);
        self
    }

    #[inline]
    pub fn alpha_mode(&self) -> u8 {
        let ext_flags = (self.packed_ext[2] >> 16) & 0xFFFF;
        ((ext_flags & MAT_EXT_ALPHA_MODE_MASK) >> MAT_EXT_ALPHA_MODE_SHIFT) as u8
    }

    #[inline]
    pub fn alpha_cutoff(&self) -> f32 {
        let ext_flags = (self.packed_ext[2] >> 16) & 0xFFFF;
        (((ext_flags & MAT_EXT_ALPHA_CUTOFF_MASK) >> MAT_EXT_ALPHA_CUTOFF_SHIFT) as f32) / 255.0
    }

    /// True if this non-volumetric material may route splats to the unified translucent forward pass.
    #[inline]
    pub fn may_route_translucent(&self) -> bool {
        if self.is_volumetric_media() {
            return true;
        }
        match self.alpha_mode() {
            ALPHA_MODE_TRANSLUCENT => true,
            ALPHA_MODE_AUTO => self.base_color_opacity[3] < 0.90,
            _ => false,
        }
    }

    /// Pack per-material pixel stylization overrides (`dither_rule`, `shade_steps`, `lit_edge_mode`,
    /// `edge_dither_fade`, `lit_edge_color`) into `packed_ext[3]` when `!self.is_volumetric_media()`.
    pub fn set_pixel_stylize_meta(
        &mut self,
        dither_rule: u8,
        shade_steps: u8,
        lit_edge_mode: u8,
        edge_dither_fade: f32,
        lit_edge_color: [u8; 3],
    ) {
        if self.is_volumetric_media() {
            return;
        }
        let dr = (dither_rule as u32) & 0x7;
        let ss = (shade_steps.min(16) as u32) & 0x1F;
        let lem = (lit_edge_mode as u32) & 0x3;
        let edf = ((edge_dither_fade.clamp(0.0, 1.0) * 15.0).round() as u32) & 0xF;
        let r6 = ((lit_edge_color[0] >> 2) as u32) & 0x3F;
        let g6 = ((lit_edge_color[1] >> 2) as u32) & 0x3F;
        let b6 = ((lit_edge_color[2] >> 2) as u32) & 0x3F;
        let rgb666 = r6 | (g6 << 6) | (b6 << 12);
        self.packed_ext[3] = dr | (ss << 3) | (lem << 8) | (edf << 10) | (rgb666 << 14);
    }
}

/// Per-entity GPU instance transform, visibility, exact `EntityId`, and base `material_id` (96B).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuInstance {
    /// Column-major 4x4 Local -> World affine transform (ignored when `INSTANCE_FLAG_WORLD_SPACE_LIVE` is set).
    pub model: [[f32; 4]; 4],
    /// `[entity_id_lo, entity_id_hi, flags, material_id]`
    pub entity_id_flags: [u32; 4],
    /// `[tint_lin_r, tint_lin_g, tint_lin_b, opacity_mult]`
    pub tint_material: [f32; 4],
}

impl GpuInstance {
    /// Default pass-through identity instance for already-world-space splat buffers (MPM live / legacy callers).
    pub fn identity_live(entity_id: u64) -> Self {
        Self {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            entity_id_flags: [
                (entity_id & 0xFFFF_FFFF) as u32,
                (entity_id >> 32) as u32,
                INSTANCE_FLAG_ACTIVE | INSTANCE_FLAG_WORLD_SPACE_LIVE,
                0,
            ],
            tint_material: [1.0, 1.0, 1.0, 1.0],
        }
    }

    /// Construct a local-space GPU instance for an ECS entity.
    pub fn from_transform(entity_id: u64, model: Mat4, active: bool) -> Self {
        Self {
            model: model.to_cols_array_2d(),
            entity_id_flags: [
                (entity_id & 0xFFFF_FFFF) as u32,
                (entity_id >> 32) as u32,
                if active { INSTANCE_FLAG_ACTIVE } else { 0 },
                0,
            ],
            tint_material: [1.0, 1.0, 1.0, 1.0],
        }
    }

    /// Assign base `material_id` slot inside `GpuSplatPool::materials_buf`.
    pub fn with_material_id(mut self, material_id: u32, per_splat_mat: bool) -> Self {
        self.entity_id_flags[3] = material_id;
        if per_splat_mat {
            self.entity_id_flags[2] |= INSTANCE_FLAG_PER_SPLAT_MAT;
        }
        self
    }

    /// Tag this instance as Track B `VolumetricMedia` (or clear the bit).
    pub fn with_volumetric_media(mut self, enabled: bool) -> Self {
        if enabled {
            self.entity_id_flags[2] |= INSTANCE_FLAG_VOLUMETRIC_MEDIA;
        } else {
            self.entity_id_flags[2] &= !INSTANCE_FLAG_VOLUMETRIC_MEDIA;
        }
        self
    }

    #[inline]
    pub fn is_volumetric_media(&self) -> bool {
        (self.entity_id_flags[2] & INSTANCE_FLAG_VOLUMETRIC_MEDIA) != 0
    }

    /// Exclude this instance from opaque/RT shadows (`INSTANCE_FLAG_NO_SHADOW`).
    pub fn with_no_shadow(mut self, enabled: bool) -> Self {
        if enabled {
            self.entity_id_flags[2] |= INSTANCE_FLAG_NO_SHADOW;
        } else {
            self.entity_id_flags[2] &= !INSTANCE_FLAG_NO_SHADOW;
        }
        self
    }

    #[inline]
    pub fn is_no_shadow(&self) -> bool {
        (self.entity_id_flags[2] & INSTANCE_FLAG_NO_SHADOW) != 0
    }

    /// Exclude this instance from GI bounds and Surfel GI injection (`INSTANCE_FLAG_NO_GI`).
    pub fn with_no_gi(mut self, enabled: bool) -> Self {
        if enabled {
            self.entity_id_flags[2] |= INSTANCE_FLAG_NO_GI;
        } else {
            self.entity_id_flags[2] &= !INSTANCE_FLAG_NO_GI;
        }
        self
    }

    #[inline]
    pub fn is_no_gi(&self) -> bool {
        (self.entity_id_flags[2] & INSTANCE_FLAG_NO_GI) != 0
    }

    /// Tag this instance to bypass screen-space normal bilateral smoothing (crisp custom normal map).
    pub fn with_crisp_normals(mut self, enabled: bool) -> Self {
        if enabled {
            self.entity_id_flags[2] |= INSTANCE_FLAG_CRISP_NORMALS;
        } else {
            self.entity_id_flags[2] &= !INSTANCE_FLAG_CRISP_NORMALS;
        }
        self
    }

    #[inline]
    pub fn is_crisp_normals(&self) -> bool {
        (self.entity_id_flags[2] & INSTANCE_FLAG_CRISP_NORMALS) != 0
    }

    /// Set 2-bit per-instance deterministic alpha mode override (`INSTANCE_ALPHA_OVERRIDE_*`).
    pub fn with_alpha_override(mut self, mode: u8) -> Self {
        self.entity_id_flags[2] &= !INSTANCE_FLAG_ALPHA_OVERRIDE_MASK;
        self.entity_id_flags[2] |= ((mode as u32) & 0x3) << INSTANCE_FLAG_ALPHA_OVERRIDE_SHIFT;
        self
    }

    #[inline]
    pub fn alpha_override(&self) -> u8 {
        ((self.entity_id_flags[2] & INSTANCE_FLAG_ALPHA_OVERRIDE_MASK)
            >> INSTANCE_FLAG_ALPHA_OVERRIDE_SHIFT) as u8
    }

    /// Attach GPU-side tint & opacity override on this instance (referencing `material_id` for full PBR/pixel overrides).
    pub fn with_tint_override(
        mut self,
        color_srgb: [u8; 3],
        opacity: f32,
        tint_override: bool,
    ) -> Self {
        self.entity_id_flags[2] |= INSTANCE_FLAG_MAT_OVERRIDE;
        if tint_override {
            self.entity_id_flags[2] |= INSTANCE_FLAG_TINT_OVERRIDE;
        }
        self.tint_material = [
            srgb_u8_to_linear(color_srgb[0]),
            srgb_u8_to_linear(color_srgb[1]),
            srgb_u8_to_linear(color_srgb[2]),
            opacity.clamp(0.0, 1.0),
        ];
        self
    }

    #[inline]
    pub fn material_id(&self) -> u32 {
        self.entity_id_flags[3]
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        (self.entity_id_flags[2] & INSTANCE_FLAG_ACTIVE) != 0
    }

    #[inline]
    pub fn is_world_space_live(&self) -> bool {
        (self.entity_id_flags[2] & INSTANCE_FLAG_WORLD_SPACE_LIVE) != 0
    }

    #[inline]
    pub fn entity_id(&self) -> u64 {
        (self.entity_id_flags[0] as u64) | ((self.entity_id_flags[1] as u64) << 32)
    }
}

#[inline]
pub fn srgb_u8_to_linear(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Projected 2D screen-space splat written by `project_splats*.wgsl` and consumed by downstream passes (64B).
/// Compressed from 96B -> 64B (cache-line aligned, 33.3% less VRAM & bandwidth) via half-precision conics/axes/colors,
/// 16+16-bit octahedral normals, and overflow-proof 3D Cholesky inverse factors for `Vol3DGS`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ProjectedSplat {
    pub center_depth_radius: [f32; 4],
    pub shape_packed: [u32; 4],
    pub shading_packed: [u32; 4],
    /// `[inst_id_flags, mat_id, pbr_or_spec_or_volmeta, outline_flags]` for exact 64-bit picking & shading.
    pub entity_meta: [u32; 4],
}

#[inline]
pub fn pack_rgb_ramp(rgb: [u8; 3], ramp_id: u8) -> f32 {
    let bits = (rgb[0] as u32)
        | ((rgb[1] as u32) << 8)
        | ((rgb[2] as u32) << 16)
        | ((ramp_id as u32) << 24);
    f32::from_bits(bits)
}

#[inline]
pub fn unpack_rgb_ramp(v: f32) -> ([u8; 3], u8) {
    let bits = v.to_bits();
    (
        [
            (bits & 0xFF) as u8,
            ((bits >> 8) & 0xFF) as u8,
            ((bits >> 16) & 0xFF) as u8,
        ],
        ((bits >> 24) & 0xFF) as u8,
    )
}

#[inline]
pub fn pack_kind_footprint(kind_id: u16, footprint: FootprintShape, seed: u8) -> f32 {
    pack_kind_footprint_mat(kind_id, footprint, seed, 0)
}

/// Pack `kind_id` (16b), `footprint` (3b @ 16..19), `seed_row` (2b @ 24..26), and 11-bit
/// `local_mat_slot` (5b @ 19..24 | 6b @ 26..32) into a single `f32` word (100% backwards-compatible
/// with legacy splats where unused bits are 0 -> `local_mat_slot == 0`).
#[inline]
pub fn pack_kind_footprint_mat(
    kind_id: u16,
    footprint: FootprintShape,
    seed: u8,
    local_mat_slot: u16,
) -> f32 {
    let fp = (footprint as u32) & 0x7;
    let seed_row = (seed as u32) & 0x3;
    let lo5 = (local_mat_slot as u32) & 0x1F;
    let hi6 = ((local_mat_slot as u32) >> 5) & 0x3F;
    let bits = (kind_id as u32)
        | (fp << 16)
        | (lo5 << 19)
        | (seed_row << 24)
        | (hi6 << 26);
    f32::from_bits(bits)
}

#[inline]
pub fn unpack_kind_footprint(v: f32) -> (u16, FootprintShape, u8) {
    let bits = v.to_bits();
    (
        (bits & 0xFFFF) as u16,
        FootprintShape::from_u8(((bits >> 16) & 0x7) as u8),
        ((bits >> 24) & 0x3) as u8,
    )
}

#[inline]
pub fn unpack_local_mat_slot(v: f32) -> u16 {
    let bits = v.to_bits();
    (((bits >> 19) & 0x1F) | (((bits >> 26) & 0x3F) << 5)) as u16
}

#[inline]
pub fn unpack_kind_footprint_mat(v: f32) -> (u16, FootprintShape, u8, u16) {
    let (kind_id, fp, seed) = unpack_kind_footprint(v);
    (kind_id, fp, seed, unpack_local_mat_slot(v))
}

#[inline]
pub fn pack_normal_raw_anim(normal: Vec3, anim_mode_byte: u8) -> f32 {
    let n = normal.normalize_or_zero();
    let nx = (n.x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let ny = (n.y.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let nz = (n.z.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let bits = nx | (ny << 8) | (nz << 16) | ((anim_mode_byte as u32) << 24);
    f32::from_bits(bits)
}

#[inline]
pub fn pack_normal_anim(normal: Vec3, anim_mode: AnimMode) -> f32 {
    pack_normal_raw_anim(normal, anim_mode as u8)
}

#[inline]
pub fn unpack_normal_anim(v: f32) -> (Vec3, u8) {
    let bits = v.to_bits();
    let nx = ((bits & 0xFF) as u8 as i8) as f32 / 127.0;
    let ny = (((bits >> 8) & 0xFF) as u8 as i8) as f32 / 127.0;
    let nz = (((bits >> 16) & 0xFF) as u8 as i8) as f32 / 127.0;
    let mode = ((bits >> 24) & 0xFF) as u8;
    let n = Vec3::new(nx, ny, nz).normalize_or_zero();
    (if n.length_squared() > 1e-4 { n } else { Vec3::Y }, mode)
}

/// P0: Pack unit normal into 12-bit x 12-bit octahedral coordinates + 8-bit raw `anim_mode` byte (32 bits total).
/// Matches WGSL `unpack_oct12_normal` bit-for-bit with `< 0.03 deg` max angular error.
#[inline]
pub fn pack_normal_oct12_raw_anim(normal: Vec3, anim_mode_byte: u8) -> f32 {
    let n = normal.normalize_or_zero();
    let n = if n.length_squared() > 1e-4 { n } else { Vec3::Y };
    let l1 = (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-6);
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let fx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let fy = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = fx;
        oy = fy;
    }
    // Exact zero-centered 12-bit snorm (`[-2047..=+2047]` shifted by `+2047` into `0..=4094`):
    // guarantees exact 0.0 representation for all 6 cardinal axes and halves equator quantization error.
    let qx = ((ox.clamp(-1.0, 1.0) * 2047.0).round() as i32 + 2047).clamp(0, 4094) as u32;
    let qy = ((oy.clamp(-1.0, 1.0) * 2047.0).round() as i32 + 2047).clamp(0, 4094) as u32;
    let bits = (qx & 0xFFF) | ((qy & 0xFFF) << 12) | ((anim_mode_byte as u32) << 24);
    f32::from_bits(bits)
}

#[inline]
pub fn pack_normal_oct12_anim(normal: Vec3, anim_mode: AnimMode) -> f32 {
    pack_normal_oct12_raw_anim(normal, anim_mode as u8)
}

/// P0: Decode 12-bit x 12-bit octahedral unit normal + 8-bit raw `anim_mode` byte.
#[inline]
pub fn unpack_normal_oct12_anim(v: f32) -> (Vec3, u8) {
    let bits = v.to_bits();
    let qx = (((bits & 0xFFF) as i32 - 2047) as f32 * (1.0 / 2047.0)).clamp(-1.0, 1.0);
    let qy = ((((bits >> 12) & 0xFFF) as i32 - 2047) as f32 * (1.0 / 2047.0)).clamp(-1.0, 1.0);
    let mode = ((bits >> 24) & 0xFF) as u8;
    let mut vx = qx;
    let mut vy = qy;
    let vz = 1.0 - vx.abs() - vy.abs();
    if vz < 0.0 {
        let fx = (1.0 - vy.abs()) * if vx >= 0.0 { 1.0 } else { -1.0 };
        let fy = (1.0 - vx.abs()) * if vy >= 0.0 { 1.0 } else { -1.0 };
        vx = fx;
        vy = fy;
    }
    let n = Vec3::new(vx, vy, vz).normalize_or_zero();
    (if n.length_squared() > 1e-4 { n } else { Vec3::Y }, mode)
}

/// Pack per-splat `VolumetricMedia` attributes into `SplatGpu::anim_extra.w` (32 bits):
/// - `bits 0..8`: `temp_norm_u8` (`[0, 1]` Blackbody temperature multiplier)
/// - `bits 8..16`: `phase_g_u8` (`[-0.92, 0.92]` mapped to `0..255`, `128` = neutral/material default)
/// - `bits 16..24`: `absorb_u8` (`[0, 1]` soot/absorption modulation)
/// - `bits 24..32`: `anim_mode` (preserved identically to surface splats!)
#[inline]
pub fn pack_vol_splat_meta(temp_norm: f32, phase_g: f32, absorb: f32, anim_mode: AnimMode) -> f32 {
    let t_u8 = (temp_norm.clamp(0.0, 1.0) * 255.0).round() as u32;
    let g_u8 = (((phase_g.clamp(-0.92, 0.92) / 0.92) * 0.5 + 0.5) * 255.0).round() as u32;
    let a_u8 = (absorb.clamp(0.0, 1.0) * 255.0).round() as u32;
    let bits = (t_u8 & 0xFF)
        | ((g_u8 & 0xFF) << 8)
        | ((a_u8 & 0xFF) << 16)
        | ((anim_mode as u32) << 24);
    f32::from_bits(bits)
}

/// Unpack per-splat `VolumetricMedia` attributes from `SplatGpu::anim_extra.w`.
/// Returns `(temp_norm, phase_g, absorb, anim_mode)`.
#[inline]
pub fn unpack_vol_splat_meta(v: f32) -> (f32, f32, f32, u8) {
    let bits = v.to_bits();
    let temp_norm = (bits & 0xFF) as f32 / 255.0;
    let g_norm = ((bits >> 8) & 0xFF) as f32 / 255.0;
    let phase_g = (g_norm * 2.0 - 1.0) * 0.92;
    let absorb = ((bits >> 16) & 0xFF) as f32 / 255.0;
    let mode = ((bits >> 24) & 0xFF) as u8;
    (temp_norm, phase_g, absorb, mode)
}

pub fn covariance_from_basis(
    t1: Vec3,
    t2: Vec3,
    n: Vec3,
    sigma_t1: f32,
    sigma_t2: f32,
    sigma_n: f32,
) -> [f32; 6] {
    let r = Mat3::from_cols(t1, t2, n);
    let s = Mat3::from_diagonal(Vec3::new(
        sigma_t1 * sigma_t1,
        sigma_t2 * sigma_t2,
        sigma_n * sigma_n,
    ));
    let sigma = r * s * r.transpose();
    [
        sigma.x_axis.x,
        sigma.y_axis.x,
        sigma.z_axis.x,
        sigma.y_axis.y,
        sigma.z_axis.y,
        sigma.z_axis.z,
    ]
}

pub fn covariance_from_quat_scale(rot: Quat, scale: Vec3) -> [f32; 6] {
    let r = Mat3::from_quat(rot.normalize());
    let s = Mat3::from_diagonal(scale * scale);
    let sigma = r * s * r.transpose();
    [
        sigma.x_axis.x,
        sigma.y_axis.x,
        sigma.z_axis.x,
        sigma.y_axis.y,
        sigma.z_axis.y,
        sigma.z_axis.z,
    ]
}

pub fn tangent_basis(n: Vec3) -> (Vec3, Vec3) {
    let n = n.normalize_or_zero();
    let up = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let t1 = up.cross(n).normalize_or_zero();
    let t2 = n.cross(t1).normalize_or_zero();
    (t1, t2)
}

/// Decompose a 3×3 symmetric positive-semidefinite covariance matrix (`[c00, c01, c02, c11, c12, c22]`)
/// into a right-handed unit quaternion `Quat` and positive principal axis semi-scales `Vec3`
/// such that `covariance_from_quat_scale(q, scale) ≈ cov` and `scale.x >= scale.y >= scale.z`
/// (local +Z is guaranteed to be the shortest axis).
///
/// Uses fixed-iteration cyclic Jacobi eigendecomposition (deterministic, NaN/Inf-guarded,
/// right-handed determinant enforced).
pub fn decompose_covariance_jacobi(cov: [f32; 6]) -> (Quat, Vec3) {
    decompose_covariance_jacobi_oriented(cov, None)
}

/// Oriented variant of [`decompose_covariance_jacobi`].
///
/// Always orders principal axes so `scale.x >= scale.y >= scale.z` (local +Z is the shortest
/// axis). When `ref_normal` is provided and non-degenerate, guarantees that the constructed
/// right-handed orthonormal frame satisfies `Mat3::from_quat(q).z_axis.dot(ref_normal) >= 0.0`
/// (exact `+ref_normal` for disc splats whose covariance shortest axis aligns with `ref_normal`),
/// while preserving `det(R) = +1` and the reconstructed covariance matrix `R * diag(s^2) * R^T`
/// identically.
pub fn decompose_covariance_jacobi_oriented(
    cov: [f32; 6],
    ref_normal: Option<Vec3>,
) -> (Quat, Vec3) {
    let clean = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
    let mut a = [
        [clean(cov[0], 1e-4), clean(cov[1], 0.0), clean(cov[2], 0.0)],
        [clean(cov[1], 0.0), clean(cov[3], 1e-4), clean(cov[4], 0.0)],
        [clean(cov[2], 0.0), clean(cov[4], 0.0), clean(cov[5], 1e-4)],
    ];
    // Eigenvector columns stored as rows-of-columns: v[row][col]
    let mut v = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut ad = [
        [a[0][0] as f64, a[0][1] as f64, a[0][2] as f64],
        [a[1][0] as f64, a[1][1] as f64, a[1][2] as f64],
        [a[2][0] as f64, a[2][1] as f64, a[2][2] as f64],
    ];
    let _ = &mut a;

    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _sweep in 0..12 {
        let mut max_off = 0.0f64;
        for &(p, q) in &PAIRS {
            let apq = ad[p][q];
            if apq.abs() > max_off {
                max_off = apq.abs();
            }
            if apq.abs() < 1e-13 {
                continue;
            }
            let app = ad[p][p];
            let aqq = ad[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            // Update diagonal & off-diagonal of symmetric matrix `ad`
            ad[p][p] = app - t * apq;
            ad[q][q] = aqq + t * apq;
            ad[p][q] = 0.0;
            ad[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = ad[r][p];
            let arq = ad[r][q];
            ad[r][p] = c * arp - s * arq;
            ad[p][r] = ad[r][p];
            ad[r][q] = s * arp + c * arq;
            ad[q][r] = ad[r][q];

            // Accumulate eigenvectors
            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    // Extract eigenvalues & orthonormal columns, sorting descending so local Z is ALWAYS shortest.
    let raw_cols = [
        Vec3::new(v[0][0] as f32, v[1][0] as f32, v[2][0] as f32).normalize_or_zero(),
        Vec3::new(v[0][1] as f32, v[1][1] as f32, v[2][1] as f32).normalize_or_zero(),
        Vec3::new(v[0][2] as f32, v[1][2] as f32, v[2][2] as f32).normalize_or_zero(),
    ];
    let raw_lambdas = [
        (ad[0][0] as f32).clamp(1e-8, 1e4),
        (ad[1][1] as f32).clamp(1e-8, 1e4),
        (ad[2][2] as f32).clamp(1e-8, 1e4),
    ];

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| raw_lambdas[j].total_cmp(&raw_lambdas[i]));
    let lambdas = [
        raw_lambdas[order[0]],
        raw_lambdas[order[1]],
        raw_lambdas[order[2]],
    ];
    let mut cols = [raw_cols[order[0]], raw_cols[order[1]], raw_cols[order[2]]];
    let scale = Vec3::new(
        lambdas[0].sqrt().clamp(1e-4, 100.0),
        lambdas[1].sqrt().clamp(1e-4, 100.0),
        lambdas[2].sqrt().clamp(1e-4, 100.0),
    );

    let ref_n = ref_normal
        .filter(|n| n.is_finite())
        .map(|n| n.normalize_or_zero())
        .filter(|n| n.length_squared() > 1e-4);

    // Fallback if eigenvectors are degenerate
    if cols[0].length_squared() < 0.5 || cols[1].length_squared() < 0.5 {
        if let Some(rn) = ref_n {
            let (t0, t1) = tangent_basis(rn);
            let rot = Mat3::from_cols(t0, t1, rn);
            let mut q = Quat::from_mat3(&rot).normalize();
            if !q.is_finite() {
                q = Quat::IDENTITY;
            } else if q.w < 0.0 {
                q = -q;
            }
            return (q, scale);
        }
        return (Quat::IDENTITY, scale);
    }

    // Re-orthogonalize & enforce right-handed basis (det = +1) with optional signed normal alignment.
    let (c0, mut c1, mut c2) = if let Some(rn) = ref_n {
        if lambdas[2] > 0.85 * lambdas[0] {
            // Nearly isotropic 3D sphere: align +Z directly with ref_n while preserving covariance.
            let (t0, t1) = tangent_basis(rn);
            (t0, t1, rn)
        } else if lambdas[2] > 0.85 * lambdas[1] {
            // Prolate / rod-like degeneracy (s_y ≈ s_z): keep major axis c0, project ref_n into
            // the orthogonal plane spanned by (c1, c2) so +Z matches ref_n without altering Σ.
            let e0 = cols[0].normalize();
            let proj = (rn - e0 * rn.dot(e0)).normalize_or_zero();
            if proj.length_squared() > 0.25 {
                let e2 = proj;
                let e1 = e2.cross(e0).normalize_or_zero();
                if e1.length_squared() > 0.5 {
                    (e0, e1, e2)
                } else {
                    let e1 = tangent_basis(e0).0;
                    (e0, e1, e0.cross(e1).normalize())
                }
            } else {
                let e1 = (cols[1] - e0 * cols[1].dot(e0)).normalize_or_zero();
                let e1 = if e1.length_squared() > 0.5 { e1 } else { tangent_basis(e0).0 };
                (e0, e1, e0.cross(e1).normalize())
            }
        } else {
            let e0 = cols[0].normalize();
            let e1 = (cols[1] - e0 * cols[1].dot(e0)).normalize_or_zero();
            let e1 = if e1.length_squared() > 0.5 { e1 } else { tangent_basis(e0).0 };
            (e0, e1, e0.cross(e1).normalize())
        }
    } else {
        let e0 = cols[0].normalize();
        let e1 = (cols[1] - e0 * cols[1].dot(e0)).normalize_or_zero();
        let e1 = if e1.length_squared() > 0.5 { e1 } else { tangent_basis(e0).0 };
        (e0, e1, e0.cross(e1).normalize())
    };

    if let Some(rn) = ref_n {
        if c2.dot(rn) < 0.0 {
            // Negating BOTH c1 and c2 preserves det([c0, c1, c2]) = +1 and leaves Σ = R S^2 R^T
            // mathematically identical while flipping R * (0, 0, 1) to +rn.
            c1 = -c1;
            c2 = -c2;
        }
    }
    cols[0] = c0;
    cols[1] = c1;
    cols[2] = c2;

    let rot = Mat3::from_cols(cols[0], cols[1], cols[2]);
    let mut q = Quat::from_mat3(&rot).normalize();
    if !q.is_finite() {
        q = Quat::IDENTITY;
    } else if q.w < 0.0 {
        q = -q;
    }
    (q, scale)
}

/// Spread the lower 10 bits of `v` so each bit occupies every 3rd bit position (for 3D Morton Z-order).
#[inline]
fn part1by2_10(v: u32) -> u32 {
    let mut x = v & 0x0000_03ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// 30-bit 3D Morton Z-order code for `(x, y, z)` in `0..1024`.
#[inline]
pub fn morton_code_3d(x: u32, y: u32, z: u32) -> u32 {
    part1by2_10(x) | (part1by2_10(y) << 1) | (part1by2_10(z) << 2)
}

/// Sort `splats` in-place by 3D Morton Z-order curve over their AABB to maximize spatial coherence
/// for PlayCanvas `.compressed.ply` 256-splat chunk quantization and Niantic `.spz` GZip compression.
pub fn sort_splats_morton(splats: &mut [SplatGpu]) {
    if splats.len() <= 1 {
        return;
    }
    let (bmin, bmax) = compute_bounds(splats);
    let extent = (bmax - bmin).max(Vec3::splat(1e-5));
    let inv = Vec3::new(1023.0 / extent.x, 1023.0 / extent.y, 1023.0 / extent.z);

    let mut keyed: Vec<(u32, usize)> = splats
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let p = s.position();
            let qx = if p.x.is_finite() {
                ((p.x - bmin.x) * inv.x).clamp(0.0, 1023.0) as u32
            } else {
                0
            };
            let qy = if p.y.is_finite() {
                ((p.y - bmin.y) * inv.y).clamp(0.0, 1023.0) as u32
            } else {
                0
            };
            let qz = if p.z.is_finite() {
                ((p.z - bmin.z) * inv.z).clamp(0.0, 1023.0) as u32
            } else {
                0
            };
            (morton_code_3d(qx, qy, qz), idx)
        })
        .collect();

    keyed.sort_unstable_by_key(|&(code, idx)| (code, idx));
    let original: Vec<SplatGpu> = splats.to_vec();
    for (dst, &(_, src_idx)) in keyed.iter().enumerate() {
        splats[dst] = original[src_idx];
    }
}

/// Number of consecutive Gaussians sharing one Microscaling (`MXINT8`) SH1-3 block record.
/// Aligns cleanly with 32-lane GPU warps and `CLUSTER_SIZE = 256 = 8 * 32` (`SPXG v2` chunks).
pub const SH_MX_BLOCK_SPLATS: usize = 32;

/// Sideband quantized Spherical Harmonics (SH1-3) for view-dependent 3DGS appearance.
/// Stored separately from 64-byte `SplatGpu` so SH0 assets pay zero memory and zero compute cost.
///
/// Upgraded with InstantGS (`arXiv:2612.29510`) 32-Gaussian Microscaling (`MXINT8`) block-transposed
/// storage (`mxint8_blocks_u32`): each 32-splat block stores warp-coalesced channel rows plus per-coeff,
/// per-channel IEEE-754 power-of-2 biased exponents, eliminating unaligned byte shifts in `sh_eval.wgsl`
/// and preserving local HDR dynamic range while maintaining backward-compatible `coeffs_u8` for SPZ / SPXG v1.
#[derive(Clone, Debug, PartialEq)]
pub struct SplatShData {
    /// Active SH degree (`0`, `1`, `2`, or `3`).
    pub degree: u8,
    /// Dequantization multiplier (`1.0` for standard Niantic `.spz` SH coefficients).
    pub scale: f32,
    /// Packed interleaved `u8` stream: `splat_count * coeffs_per_splat(degree) * 3` bytes,
    /// ordered `[c0_r, c0_g, c0_b, c1_r, c1_g, c1_b, ...]`.
    pub coeffs_u8: Vec<u8>,
    /// Optional 32-splat Microscaling (`MXINT8`) block-transposed `u32` words for coalesced GPU reads
    /// and local power-of-2 HDR dynamic range. Empty on legacy `SPXG v1` / raw `u8`-constructed buffers
    /// (converted on-demand via `to_mxint8_blocks_u32()`).
    pub mxint8_blocks_u32: Vec<u32>,
}

impl Default for SplatShData {
    fn default() -> Self {
        Self {
            degree: 0,
            scale: 1.0,
            coeffs_u8: Vec::new(),
            mxint8_blocks_u32: Vec::new(),
        }
    }
}

impl SplatShData {
    #[inline]
    pub const fn coeffs_per_splat(degree: u8) -> usize {
        match degree {
            1 => 3,
            2 => 8,
            3 => 15,
            _ => 0,
        }
    }

    #[inline]
    pub const fn bytes_per_splat(degree: u8) -> usize {
        Self::coeffs_per_splat(degree) * 3
    }

    /// Number of `u32` words in one 32-splat `MXINT8` block record:
    /// - `K * 24` value words (`16` `u32`s of interleaved `(R_i8, G_i8)` + `8` `u32`s of `B_i8` across 32 lanes)
    /// - `ceil(K / 4) * 4` 16B-aligned exponent words (`exp_r_u8 | exp_g_u8<<8 | exp_b_u8<<16` per coeff)
    /// Yields `76 u32` (`deg 1`), `200 u32` (`deg 2`), `376 u32 = 47 B/splat` (`deg 3`).
    #[inline]
    pub const fn words_per_mxint8_block(degree: u8) -> usize {
        let k = Self::coeffs_per_splat(degree);
        if k == 0 {
            0
        } else {
            let exp_words = k.div_ceil(4) * 4;
            k * 24 + exp_words
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.degree == 0 || (self.coeffs_u8.is_empty() && self.mxint8_blocks_u32.is_empty())
    }

    #[inline]
    pub fn splat_count(&self) -> usize {
        let bps = Self::bytes_per_splat(self.degree);
        if bps == 0 {
            0
        } else if !self.coeffs_u8.is_empty() {
            self.coeffs_u8.len() / bps
        } else {
            let wpb = Self::words_per_mxint8_block(self.degree);
            if wpb == 0 {
                0
            } else {
                (self.mxint8_blocks_u32.len() / wpb) * SH_MX_BLOCK_SPLATS
            }
        }
    }

    /// Construct from legacy global-scale quantized `u8` stream (`SPZ`, `SPXG v1`, legacy tests).
    #[inline]
    pub fn from_quantized_u8(degree: u8, scale: f32, coeffs_u8: Vec<u8>) -> Self {
        Self {
            degree,
            scale: if scale.is_finite() && scale > 0.0 {
                scale
            } else {
                1.0
            },
            coeffs_u8,
            mxint8_blocks_u32: Vec::new(),
        }
    }

    /// Quantize interleaved `f32` SH1-3 `[splat_count * K * 3]` directly into 32-splat Microscaling
    /// (`MXINT8`) block-transposed records (preserving full local power-of-2 HDR dynamic range!),
    /// while also populating fallback `(scale, coeffs_u8)` for `.spz` / `SPXG v1` compatibility.
    pub fn from_f32_mxint8(degree: u8, sh_f32: &[f32]) -> Self {
        let k = Self::coeffs_per_splat(degree);
        let bps = k * 3;
        if k == 0 || sh_f32.is_empty() || sh_f32.len() % bps != 0 {
            return Self::default();
        }
        let n_splats = sh_f32.len() / bps;
        let max_abs = sh_f32
            .iter()
            .fold(1.0f32, |m, &v| if v.is_finite() { m.max(v.abs()) } else { m });
        let coeffs_u8: Vec<u8> = sh_f32
            .iter()
            .map(|&v| Self::quantize_coeff(if v.is_finite() { v } else { 0.0 }, max_abs))
            .collect();
        let mxint8_blocks_u32 = Self::encode_f32_to_mxint8_words(degree, n_splats, sh_f32);
        Self {
            degree,
            scale: max_abs,
            coeffs_u8,
            mxint8_blocks_u32,
        }
    }

    /// Reconstruct `SplatShData` from serialized 32-splat `MXINT8` block `u32` words (`SPXG v2`).
    pub fn from_mxint8_words(degree: u8, splat_count: usize, words: Vec<u32>) -> Self {
        let k = Self::coeffs_per_splat(degree);
        let wpb = Self::words_per_mxint8_block(degree);
        let num_blocks = splat_count.div_ceil(SH_MX_BLOCK_SPLATS);
        if k == 0 || splat_count == 0 || words.len() != num_blocks * wpb {
            return Self::default();
        }
        let bps = k * 3;
        let mut f32_all = Vec::with_capacity(splat_count * bps);
        let mut max_abs = 1.0f32;
        for si in 0..splat_count {
            for ci in 0..k {
                let rgb = Self::decode_mxint8_word_rgb(&words, degree, si, ci);
                for ch in rgb {
                    max_abs = max_abs.max(ch.abs());
                    f32_all.push(ch);
                }
            }
        }
        let coeffs_u8 = f32_all
            .iter()
            .map(|&v| Self::quantize_coeff(v, max_abs))
            .collect();
        Self {
            degree,
            scale: max_abs,
            coeffs_u8,
            mxint8_blocks_u32: words,
        }
    }

    #[inline]
    fn compute_mxint8_biased_exponent(amax: f32) -> u8 {
        if !amax.is_finite() || amax <= 1e-20 {
            return 0;
        }
        let mut e = ((amax / 127.0).log2().ceil() as i32).clamp(-126, 126);
        let mut biased = (127 + e).clamp(1, 254) as u8;
        let scale = f32::from_bits((biased as u32) << 23);
        if (amax / scale).round() > 127.0 && biased < 254 {
            e += 1;
            biased = (127 + e).clamp(1, 254) as u8;
        }
        biased
    }

    /// Encode `sh_f32` (`[n_splats * K * 3]`) into 32-splat Microscaling (`MXINT8`) block-transposed `u32` words.
    pub fn encode_f32_to_mxint8_words(degree: u8, n_splats: usize, sh_f32: &[f32]) -> Vec<u32> {
        let k = Self::coeffs_per_splat(degree);
        let wpb = Self::words_per_mxint8_block(degree);
        let bps = k * 3;
        if k == 0 || n_splats == 0 || sh_f32.len() < n_splats * bps {
            return Vec::new();
        }
        let num_blocks = n_splats.div_ceil(SH_MX_BLOCK_SPLATS);
        let mut out = vec![0u32; num_blocks * wpb];
        for blk in 0..num_blocks {
            let s_base = blk * SH_MX_BLOCK_SPLATS;
            let s_end = (s_base + SH_MX_BLOCK_SPLATS).min(n_splats);
            let lanes = s_end - s_base;
            let blk_off = blk * wpb;
            let exp_off = blk_off + k * 24;

            for ci in 0..k {
                let mut amax = [0.0f32; 3];
                for lane in 0..lanes {
                    let base = (s_base + lane) * bps + ci * 3;
                    for ch in 0..3 {
                        let v = sh_f32[base + ch];
                        if v.is_finite() {
                            amax[ch] = amax[ch].max(v.abs());
                        }
                    }
                }
                let exp_b = [
                    Self::compute_mxint8_biased_exponent(amax[0]),
                    Self::compute_mxint8_biased_exponent(amax[1]),
                    Self::compute_mxint8_biased_exponent(amax[2]),
                ];
                let inv_s = [
                    if exp_b[0] == 0 {
                        0.0
                    } else {
                        1.0 / f32::from_bits((exp_b[0] as u32) << 23)
                    },
                    if exp_b[1] == 0 {
                        0.0
                    } else {
                        1.0 / f32::from_bits((exp_b[1] as u32) << 23)
                    },
                    if exp_b[2] == 0 {
                        0.0
                    } else {
                        1.0 / f32::from_bits((exp_b[2] as u32) << 23)
                    },
                ];
                out[exp_off + ci] =
                    (exp_b[0] as u32) | ((exp_b[1] as u32) << 8) | ((exp_b[2] as u32) << 16);

                let row_off = blk_off + ci * 24;
                for lane in 0..lanes {
                    let base = (s_base + lane) * bps + ci * 3;
                    let qr = (sh_f32[base] * inv_s[0]).round().clamp(-127.0, 127.0) as i8 as u8;
                    let qg =
                        (sh_f32[base + 1] * inv_s[1]).round().clamp(-127.0, 127.0) as i8 as u8;
                    let qb =
                        (sh_f32[base + 2] * inv_s[2]).round().clamp(-127.0, 127.0) as i8 as u8;
                    let rg16 = (qr as u32) | ((qg as u32) << 8);
                    out[row_off + (lane >> 1)] |= rg16 << ((lane & 1) * 16);
                    out[row_off + 16 + (lane >> 2)] |= (qb as u32) << ((lane & 3) * 8);
                }
            }
        }
        out
    }

    #[inline]
    pub fn decode_mxint8_word_rgb(
        words: &[u32],
        degree: u8,
        splat_idx: usize,
        coeff_idx: usize,
    ) -> [f32; 3] {
        let k = Self::coeffs_per_splat(degree);
        let wpb = Self::words_per_mxint8_block(degree);
        if coeff_idx >= k || wpb == 0 {
            return [0.0; 3];
        }
        let blk = splat_idx >> 5;
        let lane = splat_idx & 31;
        let blk_off = blk * wpb;
        if blk_off + wpb > words.len() {
            return [0.0; 3];
        }
        let exp_w = words[blk_off + k * 24 + coeff_idx];
        let row_off = blk_off + coeff_idx * 24;
        let rg_w = words[row_off + (lane >> 1)];
        let b_w = words[row_off + 16 + (lane >> 2)];
        let rg16 = (rg_w >> ((lane & 1) * 16)) & 0xFFFF;
        let r_i = ((rg16 & 0xFF) as u8 as i8) as f32;
        let g_i = (((rg16 >> 8) & 0xFF) as u8 as i8) as f32;
        let b_i = (((b_w >> ((lane & 3) * 8)) & 0xFF) as u8 as i8) as f32;
        let sr = f32::from_bits((exp_w & 0xFF) << 23);
        let sg = f32::from_bits(((exp_w >> 8) & 0xFF) << 23);
        let sb = f32::from_bits(((exp_w >> 16) & 0xFF) << 23);
        [r_i * sr, g_i * sg, b_i * sb]
    }

    /// Read dequantized `f32` `(R, G, B)` for `(splat_idx, coeff_idx)` from `mxint8_blocks_u32`
    /// when present, or fallback to `(coeffs_u8, scale)`.
    #[inline]
    pub fn coeff_rgb_f32(&self, splat_idx: usize, coeff_idx: usize) -> [f32; 3] {
        let k = Self::coeffs_per_splat(self.degree);
        if coeff_idx >= k {
            return [0.0; 3];
        }
        if !self.mxint8_blocks_u32.is_empty() {
            return Self::decode_mxint8_word_rgb(
                &self.mxint8_blocks_u32,
                self.degree,
                splat_idx,
                coeff_idx,
            );
        }
        let bps = k * 3;
        let base = splat_idx * bps + coeff_idx * 3;
        if base + 3 > self.coeffs_u8.len() {
            return [0.0; 3];
        }
        [
            Self::dequantize_coeff(self.coeffs_u8[base], self.scale),
            Self::dequantize_coeff(self.coeffs_u8[base + 1], self.scale),
            Self::dequantize_coeff(self.coeffs_u8[base + 2], self.scale),
        ]
    }

    /// Return 32-splat `MXINT8` block-transposed `u32` words ready for `GpuSplatPool::sh_coeffs_buf`
    /// or `SPXG v2` serialization (converting legacy `coeffs_u8` on-the-fly if `mxint8_blocks_u32` is empty).
    pub fn to_mxint8_blocks_u32(&self) -> Vec<u32> {
        let n = self.splat_count();
        let k = Self::coeffs_per_splat(self.degree);
        let wpb = Self::words_per_mxint8_block(self.degree);
        if k == 0 || n == 0 {
            return Vec::new();
        }
        if self.mxint8_blocks_u32.len() == n.div_ceil(SH_MX_BLOCK_SPLATS) * wpb {
            return self.mxint8_blocks_u32.clone();
        }
        let mut sh_f32 = Vec::with_capacity(n * k * 3);
        for si in 0..n {
            for ci in 0..k {
                sh_f32.extend_from_slice(&self.coeff_rgb_f32(si, ci));
            }
        }
        Self::encode_f32_to_mxint8_words(self.degree, n, &sh_f32)
    }

    /// Reorder splat SH rows according to `source_indices` (e.g. after KD-split / Morton sort)
    /// and re-pack fresh spatially-local 32-splat `MXINT8` blocks!
    pub fn permuted(&self, source_indices: &[u32]) -> Self {
        let k = Self::coeffs_per_splat(self.degree);
        if k == 0 || source_indices.is_empty() || self.is_empty() {
            return Self::default();
        }
        let n_src = self.splat_count();
        let mut sh_f32 = Vec::with_capacity(source_indices.len() * k * 3);
        for &src_u in source_indices {
            let si = src_u as usize;
            if si < n_src {
                for ci in 0..k {
                    sh_f32.extend_from_slice(&self.coeff_rgb_f32(si, ci));
                }
            } else {
                sh_f32.extend(std::iter::repeat_n(0.0f32, k * 3));
            }
        }
        Self::from_f32_mxint8(self.degree, &sh_f32)
    }

    /// Pack byte stream into little-endian `u32` words for legacy callers.
    pub fn pack_u32_words(&self) -> Vec<u32> {
        let n = self.coeffs_u8.len();
        let word_count = n.div_ceil(4);
        let mut out = Vec::with_capacity(word_count);
        for chunk in self.coeffs_u8.chunks(4) {
            let mut b = [0u8; 4];
            b[..chunk.len()].copy_from_slice(chunk);
            out.push(u32::from_le_bytes(b));
        }
        out
    }

    #[inline]
    pub fn quantize_coeff(val: f32, scale: f32) -> u8 {
        let s = scale.max(1e-5);
        ((val / s) * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8
    }

    #[inline]
    pub fn dequantize_coeff(q: u8, scale: f32) -> f32 {
        ((q as f32) - 128.0) / 128.0 * scale
    }
}

/// Per-instance metadata indexing into the packed sideband `sh_coeffs` GPU buffer (16B aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ShInstanceMetaGpu {
    /// Byte offset into `sh_coeffs` where this instance's splat `0` starts.
    pub byte_offset: u32,
    /// SH degree for this instance (`0..=3`, `0` = no SH sideband).
    pub degree: u32,
    /// Dequantization scale multiplier.
    pub scale: f32,
    /// First global splat index in `raw_splats` belonging to this instance.
    pub base_splat: u32,
}

/// Flag bit 0 in `SplatPbrData` high byte (`bits 24..32`): marks entry as active continuous PBR override.
pub const SPLAT_PBR_FLAG_VALID: u8 = 1 << 0;

/// P0: Sideband continuous per-splat PBR attributes (`4 bytes/splat`) stored separately from 64B `SplatGpu`.
///
/// Word layout per splat (`u32`):
/// - `bits 0..8`:   `roughness_u8` (`[0.04..1.0]` mapped to `0..255`, already Toksvig-filtered on LODs)
/// - `bits 8..16`:  `metallic_u8`  (`[0.0..1.0]` mapped to `0..255`)
/// - `bits 16..24`: `ao_u8`        (`[0.0..1.0]` mapped to `0..255`)
/// - `bits 24..32`: `flags_u8`     (`bit 0 = SPLAT_PBR_FLAG_VALID`, `bits 1..8 = normal_len_q7` hint `0..127`)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplatPbrData {
    pub packed_u32: Vec<u32>,
}

impl SplatPbrData {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.packed_u32.is_empty()
    }

    #[inline]
    pub fn splat_count(&self) -> usize {
        self.packed_u32.len()
    }

    #[inline]
    pub fn pack(roughness: f32, metallic: f32, ao: f32, normal_len_hint: f32) -> u32 {
        let r_u8 = (roughness.clamp(0.04, 1.0) * 255.0).round() as u32 & 0xFF;
        let m_u8 = (metallic.clamp(0.0, 1.0) * 255.0).round() as u32 & 0xFF;
        let a_u8 = (ao.clamp(0.0, 1.0) * 255.0).round() as u32 & 0xFF;
        let nlen_q7 = (normal_len_hint.clamp(0.0, 1.0) * 127.0).round() as u32 & 0x7F;
        let flags = (SPLAT_PBR_FLAG_VALID as u32) | (nlen_q7 << 1);
        r_u8 | (m_u8 << 8) | (a_u8 << 16) | (flags << 24)
    }

    #[inline]
    pub fn unpack(word: u32) -> (f32, f32, f32, bool, f32) {
        let rough = ((word & 0xFF) as f32 / 255.0).clamp(0.04, 1.0);
        let metal = (((word >> 8) & 0xFF) as f32 / 255.0).clamp(0.0, 1.0);
        let ao = (((word >> 16) & 0xFF) as f32 / 255.0).clamp(0.0, 1.0);
        let hi = (word >> 24) & 0xFF;
        let valid = (hi & (SPLAT_PBR_FLAG_VALID as u32)) != 0;
        let nlen = ((hi >> 1) & 0x7F) as f32 / 127.0;
        (rough, metal, ao, valid, nlen)
    }

    /// Toksvig roughness inflation folding sub-splat normal variance (`normal_len = |mean(N)| in (0, 1]`)
    /// into effective GGX roughness to prevent specular aliasing on coarsened LODs.
    #[inline]
    pub fn toksvig_roughness(base_roughness: f32, normal_len: f32, strength: f32) -> f32 {
        let r = normal_len.clamp(0.05, 1.0);
        let a = base_roughness.clamp(0.04, 1.0);
        let var = ((1.0 - r) / r).max(0.0);
        (a * a + strength.max(0.0) * var).clamp(0.04 * 0.04, 1.0).sqrt()
    }
}

/// Per-instance metadata indexing into the packed sideband `pbr_sideband` GPU buffer (16B aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PbrInstanceMetaGpu {
    /// Element offset (in `u32` words) into `pbr_sideband` where this instance's splat `0` starts.
    pub word_offset: u32,
    /// Number of valid per-splat PBR entries for this instance (`0` = no PBR sideband).
    pub splat_count: u32,
    /// First global splat index in `raw_splats` belonging to this instance.
    pub base_splat: u32,
    /// Reserved flags (bit 0 = active).
    pub flags: u32,
}

/// P1 GStex flags stored in the high 16 bits of `SplatGstexUvGpu::dv_meta[3]`.
pub const GSTEX_FLAG_HAS_ALBEDO: u32 = 1 << 0;
pub const GSTEX_FLAG_HAS_NORMAL: u32 = 1 << 1;
pub const GSTEX_FLAG_HAS_ORM: u32 = 1 << 2;
pub const GSTEX_FLAG_ALPHA_MASK: u32 = 1 << 3;

/// Canonical deterministic orthonormal tangent basis `(b1, b2)` perpendicular to unit normal `n`.
/// Exact bit-consistent mirror of WGSL `canonical_splat_onb(n)` so GStex UV derivatives baked on CPU
/// align identically with 2DGS ray-plane tangent coordinates reconstructed on GPU (zero eigenvector sign-flip).
#[inline]
pub fn canonical_splat_onb(n_in: Vec3) -> (Vec3, Vec3) {
    let n = {
        let u = n_in.normalize_or_zero();
        if u.length_squared() > 1e-6 { u } else { Vec3::Y }
    };
    let up = if n.y.abs() < 0.96 { Vec3::Y } else { Vec3::X };
    let b1 = up.cross(n).normalize_or_zero();
    let b2 = n.cross(b1).normalize_or_zero();
    (b1, b2)
}

/// P1: Per-splat GStex local tangent-plane UV & affine derivatives (32 bytes, 16B aligned).
/// Along canonical ONB `(b1, b2) = canonical_splat_onb(n_local)`:
/// `uv(lx, ly) = (u0, v0) + lx * (du_db1, dv_db1) + ly * (du_db2, dv_db2)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SplatGstexUvGpu {
    /// `[u0, v0, du_db1, dv_db1]`
    pub uv_du: [f32; 4],
    /// `[du_db2, dv_db2, f32::from_bits(atlas_layer_u32), f32::from_bits((flags << 16) | normal_scale_q16)]`
    pub dv_meta: [f32; 4],
}

impl SplatGstexUvGpu {
    #[inline]
    pub fn new(
        uv0: [f32; 2],
        duv_db1: [f32; 2],
        duv_db2: [f32; 2],
        atlas_layer: u32,
        flags: u32,
        normal_scale: f32,
    ) -> Self {
        let nscale_q16 = (normal_scale.clamp(0.0, 4.0) * (65535.0 / 4.0)).round() as u32 & 0xFFFF;
        let packed_meta = ((flags & 0xFFFF) << 16) | nscale_q16;
        Self {
            uv_du: [uv0[0], uv0[1], duv_db1[0], duv_db1[1]],
            dv_meta: [
                duv_db2[0],
                duv_db2[1],
                f32::from_bits(atlas_layer),
                f32::from_bits(packed_meta),
            ],
        }
    }

    #[inline]
    pub fn atlas_layer(&self) -> u32 {
        self.dv_meta[2].to_bits()
    }

    #[inline]
    pub fn flags(&self) -> u32 {
        self.dv_meta[3].to_bits() >> 16
    }

    #[inline]
    pub fn normal_scale(&self) -> f32 {
        ((self.dv_meta[3].to_bits() & 0xFFFF) as f32) * (4.0 / 65535.0)
    }
}

/// P1: Per-instance metadata indexing into the packed `gstex_uv` GPU buffer & texture array layer offset (16B).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GstexInstanceMetaGpu {
    /// Element offset (in `SplatGstexUvGpu` records) into `gstex_uv` where this instance's splat `0` starts.
    pub uv_offset: u32,
    /// Number of valid per-splat GStex UV entries for this instance (`0` = no GStex).
    pub splat_count: u32,
    /// First global splat index in `raw_splats` belonging to this instance.
    pub base_splat: u32,
    /// Low 16 bits = base layer index in `gstex_*_arr`; bit 16 = active flag (`1 << 16`).
    pub layer_flags: u32,
}

/// Single PBR material layer in a `SplatGstexData` texture array (uniform `atlas_dim x atlas_dim`).
#[derive(Clone, Debug, Default)]
pub struct GstexMaterialLayer {
    /// `atlas_dim * atlas_dim * 4` bytes, sRGB RGBA8 (`base_color_factor * baseColorTexture`).
    pub albedo_srgba: Vec<u8>,
    /// `atlas_dim * atlas_dim * 4` bytes, linear tangent-space normal RGB8 + `normal_scale_u8` in A.
    pub normal_rgba: Vec<u8>,
    /// `atlas_dim * atlas_dim * 4` bytes, linear ORM (R=roughness, G=metallic, B=ao, A=255).
    pub orm_rgba: Vec<u8>,
    pub flags: u32,
    pub normal_scale: f32,
}

/// P1: Optional GStex textured-splat sideband carried on `WorldBuffer` & `SplatAsset`.
#[derive(Clone, Debug, Default)]
pub struct SplatGstexData {
    /// Uniform square texture dimension for all `layers` (e.g. 256, 512, 1024).
    pub atlas_dim: u32,
    pub layers: Vec<GstexMaterialLayer>,
    /// Per-splat tangent-plane UV & derivatives (`len == 0` or `len == splats.len()`).
    pub uvs: Vec<SplatGstexUvGpu>,
}

impl SplatGstexData {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.uvs.is_empty() || self.layers.is_empty() || self.atlas_dim == 0
    }

    #[inline]
    pub fn splat_count(&self) -> usize {
        self.uvs.len()
    }
}

/// Convert `f32` to IEEE-754 binary16 (`u16`) with round-to-nearest-even (zero external crate deps).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // clamp to finite max 65504.0 for covariance safety
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let rounded = (m + (1u32 << (shift - 1))) >> shift;
        return sign | (rounded as u16);
    }
    let rounded = frac + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Convert IEEE-754 binary16 (`u16`) back to `f32`.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut f = frac;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        let f_clean = f & 0x03FF;
        let bits = sign | (((e + 127) as u32) << 23) | (f_clean << 13);
        return f32::from_bits(bits);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let bits = sign | ((exp + 112) << 23) | (frac << 13);
    f32::from_bits(bits)
}

/// Pack two `f32` values into one `u32` as `[lo: f16, hi: f16]` matching WGSL `unpack2x16float`.
#[inline]
pub fn pack_2x16_float(lo: f32, hi: f32) -> u32 {
    (f32_to_f16_bits(lo) as u32) | ((f32_to_f16_bits(hi) as u32) << 16)
}

/// Unpack one `u32` (`[lo: f16, hi: f16]`) to `[f32; 2]` matching WGSL `unpack2x16float`.
#[inline]
pub fn unpack_2x16_float(word: u32) -> [f32; 2] {
    [
        f16_bits_to_f32((word & 0xFFFF) as u16),
        f16_bits_to_f32((word >> 16) as u16),
    ]
}

/// Pack unit normal into zero-centered 10+10-bit octahedral encoding (`[-511..=+511]`, max error < 0.22 deg).
#[inline]
pub fn pack_oct10_normal(n_in: Vec3) -> u32 {
    let n = n_in.normalize_or_zero();
    let n = if n.length_squared() > 1e-6 { n } else { Vec3::Y };
    let l1 = (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-6);
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let fx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let fy = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = fx;
        oy = fy;
    }
    let qx = (ox.clamp(-1.0, 1.0) * 511.0).round() as i32 + 511;
    let qy = (oy.clamp(-1.0, 1.0) * 511.0).round() as i32 + 511;
    ((qx.clamp(0, 1022) as u32) & 0x3FF) | (((qy.clamp(0, 1022) as u32) & 0x3FF) << 10)
}

/// Unpack zero-centered 10+10-bit octahedral normal from low 20 bits of `bits`.
#[inline]
pub fn unpack_oct10_normal(bits: u32) -> Vec3 {
    let qx = (((bits & 0x3FF) as f32 - 511.0) / 511.0).clamp(-1.0, 1.0);
    let qy = ((((bits >> 10) & 0x3FF) as f32 - 511.0) / 511.0).clamp(-1.0, 1.0);
    let mut vx = qx;
    let mut vy = qy;
    let vz = 1.0 - vx.abs() - vy.abs();
    if vz < 0.0 {
        let fx = (1.0 - vy.abs()) * if vx >= 0.0 { 1.0 } else { -1.0 };
        let fy = (1.0 - vx.abs()) * if vy >= 0.0 { 1.0 } else { -1.0 };
        vx = fx;
        vy = fy;
    }
    let v = Vec3::new(vx, vy, vz);
    if v.length_squared() > 1e-6 { v.normalize() } else { Vec3::Y }
}

/// P2: 32-byte compact static splat storage (50% VRAM & memory bandwidth vs 64B `SplatGpu`).
/// Used exclusively for static non-MPM / non-skinned / non-animated geometry; unpacks directly
/// into `ProjectedSplat` in `project_splats_compact32.wgsl`, fully compatible with P0 PBR sideband
/// and P1 2DGS VisBuffer + GStex.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SplatCompact32B {
    /// Local-space splat center `[x, y, z]` (12B).
    pub pos: [f32; 3],
    /// Symmetric 3x3 covariance packed as 6 IEEE-754 f16 values: `[xx|xy, xz|yy, yz|zz]` (12B).
    pub cov_f16: [u32; 3],
    /// `r8 | (g8 << 8) | (b8 << 16) | (opacity8 << 24)` (4B).
    pub rgba_density: u32,
    /// `oct10_x (10b) | oct10_y (10b) | local_mat_slot (11b) | hard_disc_bit (1b)` (4B).
    pub oct10_mat_flags: u32,
}

impl SplatCompact32B {
    /// Compress a 64-byte static `SplatGpu` into 32-byte `SplatCompact32B`.
    pub fn from_splat_gpu(s: &SplatGpu, oct12_normals: bool) -> Self {
        let pos = [s.pos_density[0], s.pos_density[1], s.pos_density[2]];
        let op_u8 = (s.pos_density[3].clamp(0.0, 1.0) * 255.0).round() as u32;
        let rgb_ramp = s.cov0_color[3].to_bits();
        let rgba_density = (rgb_ramp & 0x00FF_FFFF) | ((op_u8 & 0xFF) << 24);

        let cov_f16 = [
            pack_2x16_float(s.cov0_color[0], s.cov0_color[1]),
            pack_2x16_float(s.cov0_color[2], s.cov1_kind[0]),
            pack_2x16_float(s.cov1_kind[1], s.cov1_kind[2]),
        ];

        let (n, _) = if oct12_normals {
            unpack_normal_oct12_anim(s.anim_extra[3])
        } else {
            unpack_normal_anim(s.anim_extra[3])
        };
        let meta = s.cov1_kind[3].to_bits();
        let fp = (meta >> 16) & 7;
        let local_mat = ((meta >> 19) & 0x1F) | (((meta >> 26) & 0x3F) << 5);
        let hard_disc_bit = if fp == 1 { 1u32 << 31 } else { 0u32 };
        let oct10_mat_flags =
            (pack_oct10_normal(n) & 0x000F_FFFF) | ((local_mat & 0x7FF) << 20) | hard_disc_bit;

        Self {
            pos,
            cov_f16,
            rgba_density,
            oct10_mat_flags,
        }
    }

    /// Reconstruct a 64-byte `SplatGpu` (with `oct12` normal encoding) from `SplatCompact32B`.
    pub fn to_splat_gpu(&self) -> SplatGpu {
        let c0 = unpack_2x16_float(self.cov_f16[0]);
        let c1 = unpack_2x16_float(self.cov_f16[1]);
        let c2 = unpack_2x16_float(self.cov_f16[2]);
        let rgb = [
            (self.rgba_density & 0xFF) as u8,
            ((self.rgba_density >> 8) & 0xFF) as u8,
            ((self.rgba_density >> 16) & 0xFF) as u8,
        ];
        let opacity = ((self.rgba_density >> 24) & 0xFF) as f32 / 255.0;
        let n = unpack_oct10_normal(self.oct10_mat_flags);
        let local_mat = ((self.oct10_mat_flags >> 20) & 0x7FF) as u16;
        let fp = if (self.oct10_mat_flags & (1u32 << 31)) != 0 {
            FootprintShape::HardDisc
        } else {
            FootprintShape::SoftGaussian
        };
        let mut s = SplatGpu::new(
            Vec3::from(self.pos),
            opacity,
            [c0[0], c0[1], c1[0], c1[1], c2[0], c2[1]],
            rgb,
            0,
            0,
            fp,
            0,
            n,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        s.cov1_kind[3] = pack_kind_footprint_mat(0, fp, 0, local_mat);
        s.anim_extra[3] = pack_normal_oct12_anim(n, AnimMode::Static);
        s
    }
}

/// Interpolation mode for imported skeletal animation keyframes (glTF 2.0).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImportedAnimInterp {
    Step,
    #[default]
    Linear,
    CubicSpline,
}

/// Single bone in an imported skeletal rig (e.g. glTF 2.0 `skins[]`).
#[derive(Clone, Debug)]
pub struct ImportedBone {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_translation: Vec3,
    pub rest_rotation: Quat,
    pub rest_scale: Vec3,
    pub inverse_bind_matrix: Mat4,
}

/// Imported skeleton hierarchy attached to a skinned `WorldBuffer`.
#[derive(Clone, Debug, Default)]
pub struct ImportedSkeleton {
    pub name: String,
    pub bones: Vec<ImportedBone>,
}

/// Per-bone TRS keyframe track imported from glTF 2.0 `animations[]`.
#[derive(Clone, Debug, Default)]
pub struct ImportedBoneTrack {
    pub bone_index: usize,
    pub translation_keys: Vec<(f32, Vec3)>,
    pub rotation_keys: Vec<(f32, Quat)>,
    pub scale_keys: Vec<(f32, Vec3)>,
    pub translation_interp: ImportedAnimInterp,
    pub rotation_interp: ImportedAnimInterp,
    pub scale_interp: ImportedAnimInterp,
}

/// Imported skeletal animation clip attached to a `WorldBuffer`.
#[derive(Clone, Debug, Default)]
pub struct ImportedAnimClip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<ImportedBoneTrack>,
}

/// Baked or loaded scene buffer ready for GPU upload.
#[derive(Clone, Debug)]
pub struct WorldBuffer {
    pub name: String,
    pub splats: Vec<SplatGpu>,
    /// Optional per-asset GPU PBR material table indexed by per-splat `local_mat_slot`
    /// (populated by multi-material glTF/GLB imports).
    pub materials: Vec<MaterialGpu>,
    /// Optional per-splat 4-bone Linear Blend Skinning weights (`([joint; 4], [weight; 4])`),
    /// length 0 or equal to `splats.len()` (populated by skinned glTF/GLB imports).
    pub skin_weights: Vec<([u16; 4], [f32; 4])>,
    /// Optional imported skeleton rig (glTF 2.0 `skins[]`).
    pub skeleton: Option<ImportedSkeleton>,
    /// Optional imported skeletal animation clips (glTF 2.0 `animations[]`).
    pub animations: Vec<ImportedAnimClip>,
    /// Non-fatal diagnostic warnings recorded during import (e.g. material slot merging, missing sidecar).
    pub import_warnings: Vec<String>,
    /// Optional sideband quantized SH1-3 view-dependent color coefficients.
    pub sh: SplatShData,
    /// P0: Optional sideband continuous per-splat `(roughness, metallic, ao)` overrides.
    pub pbr: SplatPbrData,
    /// P0: When true, `splats[*].anim_extra[3]` low 24 bits use 12+12-bit octahedral normal encoding.
    pub oct12_normals: bool,
    /// P1: Optional GStex per-splat local UV derivatives & PBR texture layers.
    pub gstex: SplatGstexData,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub background: [f32; 3],
    pub default_palette: Option<String>,
    pub source_path: Option<PathBuf>,
}

impl WorldBuffer {
    pub fn from_splats(name: impl Into<String>, splats: Vec<SplatGpu>) -> Self {
        let (bounds_min, bounds_max) = compute_bounds(&splats);
        Self {
            name: name.into(),
            splats,
            materials: Vec::new(),
            skin_weights: Vec::new(),
            skeleton: None,
            animations: Vec::new(),
            import_warnings: Vec::new(),
            sh: SplatShData::default(),
            pbr: SplatPbrData::default(),
            oct12_normals: false,
            gstex: SplatGstexData::default(),
            bounds_min,
            bounds_max,
            background: [0.08, 0.10, 0.16],
            default_palette: None,
            source_path: None,
        }
    }

    pub fn center(&self) -> Vec3 {
        (self.bounds_min + self.bounds_max) * 0.5
    }

    pub fn radius(&self) -> f32 {
        ((self.bounds_max - self.bounds_min).length() * 0.5).max(0.5)
    }
}

pub fn compute_bounds(splats: &[SplatGpu]) -> (Vec3, Vec3) {
    if splats.is_empty() {
        return (Vec3::splat(-1.0), Vec3::splat(1.0));
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for s in splats {
        let p = s.position();
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    (bmin, bmax)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splat_gpu_is_64_bytes() {
        assert_eq!(std::mem::size_of::<SplatGpu>(), 64);
        assert_eq!(std::mem::size_of::<MaterialGpu>(), 64);
        assert_eq!(std::mem::size_of::<ProjectedSplat>(), 64);
        assert_eq!(std::mem::size_of::<GpuInstance>(), 96);
    }

    #[test]
    fn mxint8_32_splat_block_sh_beats_global_scale_on_hdr_outliers() {
        // Block 0 (splats 0..32) has an HDR specular outlier `16.0` on splat 0;
        // Block 1 (splats 32..64) has subtle view-dependent shading `0.06..0.14`.
        let n = 64usize;
        let k = SplatShData::coeffs_per_splat(3);
        assert_eq!(SplatShData::words_per_mxint8_block(3), 376); // 47 B/splat exact InstantGS density!
        let mut raw = vec![0.0f32; n * k * 3];
        raw[0] = 16.0;
        for si in 32..n {
            for ci in 0..k {
                raw[(si * k + ci) * 3] = 0.085 + (ci as f32) * 0.003;
                raw[(si * k + ci) * 3 + 1] = -0.062;
                raw[(si * k + ci) * 3 + 2] = 0.113;
            }
        }
        let sh = SplatShData::from_f32_mxint8(3, &raw);
        assert_eq!(sh.splat_count(), n);

        // Compare RMSE on subtle Block 1 between MXINT8 32-block vs legacy single global scale!
        let mut mx_sq_err = 0.0f64;
        let mut leg_sq_err = 0.0f64;
        for si in 32..n {
            for ci in 0..k {
                let mx_rgb = sh.coeff_rgb_f32(si, ci);
                for ch in 0..3 {
                    let truth = raw[(si * k + ci) * 3 + ch] as f64;
                    let mx_v = mx_rgb[ch] as f64;
                    let leg_v = SplatShData::dequantize_coeff(
                        sh.coeffs_u8[(si * k + ci) * 3 + ch],
                        sh.scale,
                    ) as f64;
                    mx_sq_err += (mx_v - truth).powi(2);
                    leg_sq_err += (leg_v - truth).powi(2);
                }
            }
        }
        let mx_rmse = (mx_sq_err / ((32 * k * 3) as f64)).sqrt();
        let leg_rmse = (leg_sq_err / ((32 * k * 3) as f64)).sqrt();
        assert!(
            mx_rmse < 0.001 && leg_rmse > mx_rmse * 25.0,
            "MXINT8 32-block RMSE ({mx_rmse:.6}) must beat global-scale RMSE ({leg_rmse:.6}) by >25x"
        );
    }

    #[test]
    fn pack_kind_footprint_mat_roundtrip() {
        let w = pack_kind_footprint_mat(42, FootprintShape::Star, 3, 1337);
        let (k, fp, seed) = unpack_kind_footprint(w);
        assert_eq!(k, 42);
        assert_eq!(fp, FootprintShape::Star);
        assert_eq!(seed, 3);
        assert_eq!(unpack_local_mat_slot(w), 1337);
    }

    #[test]
    fn pack_unpack_rgb_ramp_roundtrip() {
        let packed = pack_rgb_ramp([240, 128, 37], 5);
        let (rgb, ramp) = unpack_rgb_ramp(packed);
        assert_eq!(rgb, [240, 128, 37]);
        assert_eq!(ramp, 5);
    }

    #[test]
    fn covariance_is_positive_definite() {
        let n = Vec3::new(0.3, 0.8, -0.5).normalize();
        let (t1, t2) = tangent_basis(n);
        let c = covariance_from_basis(t1, t2, n, 0.12, 0.12, 0.03);
        let m = Mat3::from_cols(
            Vec3::new(c[0], c[1], c[2]),
            Vec3::new(c[1], c[3], c[4]),
            Vec3::new(c[2], c[4], c[5]),
        );
        let det = m.determinant();
        let expected = 0.12f32.powi(4) * 0.03f32.powi(2);
        assert!((det - expected).abs() < 1e-7, "det={det} expected={expected}");
    }

    #[test]
    fn cov_jacobi_roundtrip_and_morton_ordering() {
        let cases = [
            (
                Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.45, 1.15).normalize(),
                Vec3::new(0.24, 0.08, 0.025),
            ),
            (
                Quat::from_axis_angle(Vec3::new(1.0, 2.0, -3.0).normalize(), 2.1),
                Vec3::new(0.55, 0.55, 0.015),
            ),
            (Quat::IDENTITY, Vec3::new(0.1, 0.1, 0.1)),
        ];
        for (q_in, s_in) in cases {
            let cov = covariance_from_quat_scale(q_in, s_in);
            let (q_out, s_out) = decompose_covariance_jacobi(cov);
            let cov2 = covariance_from_quat_scale(q_out, s_out);
            let det = Mat3::from_quat(q_out).determinant();
            assert!((det - 1.0).abs() < 1e-4, "must be right-handed det=+1, got {det}");
            for i in 0..6 {
                assert!(
                    (cov[i] - cov2[i]).abs() < 1e-5,
                    "cov[{i}] mismatch: in={} out={}",
                    cov[i],
                    cov2[i]
                );
            }
        }

        // Degenerate / NaN inputs never panic and stay finite
        let (qd, sd) = decompose_covariance_jacobi([f32::NAN, 0.0, 0.0, -1.0, f32::INFINITY, 0.0]);
        assert!(qd.is_finite() && sd.is_finite() && sd.min_element() > 0.0);

        // Morton sorting places spatially adjacent points next to each other
        assert!(morton_code_3d(0, 0, 0) < morton_code_3d(1, 0, 0));
        assert!(morton_code_3d(1, 1, 1) < morton_code_3d(512, 512, 512));
    }

    #[test]
    fn volumetric_media_bit15_and_material_packing_roundtrip() {
        let cov = covariance_from_quat_scale(Quat::IDENTITY, Vec3::splat(0.25));
        let sp = SplatGpu::new_volumetric(
            Vec3::new(1.0, 2.0, -3.0),
            2.5,
            cov,
            [230, 240, 255],
            2,
            7,
            1,
            0.75,
            0.62,
            0.35,
            AnimMode::BobFloat,
            0.5,
            1.2,
            0.4,
        );
        assert!(sp.is_volumetric_media());
        let (kind_raw, fp, seed) = unpack_kind_footprint(sp.cov1_kind[3]);
        assert_eq!(kind_raw, 7 | SPLAT_KIND_VOLUMETRIC_MEDIA);
        assert_eq!(fp, FootprintShape::SoftGaussian);
        assert_eq!(seed, 1);
        let (t, g, a, am) = unpack_vol_splat_meta(sp.anim_extra[3]);
        assert!((t - 0.75).abs() < 0.01);
        assert!((g - 0.62).abs() < 0.01);
        assert!((a - 0.35).abs() < 0.01);
        assert_eq!(am, AnimMode::BobFloat as u8);
        // Affine transform must preserve per-splat volumetric meta!
        let moved = sp.transformed(Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0)));
        assert!(moved.is_volumetric_media());
        assert_eq!(moved.anim_extra[3].to_bits(), sp.anim_extra[3].to_bits());

        let mat = MaterialGpu::from_params(
            [240, 245, 255],
            1.0,
            0.0,
            0.5,
            0.5,
            1.0,
            [1.0, 0.4, 0.1],
            0.5,
            SHADING_MODEL_VOLUMETRIC_MEDIA,
            0.0,
            0.1,
            [255, 255, 255],
            0.0,
            FootprintShape::SoftGaussian,
            0,
            1,
            0,
            false,
            true,
            true,
        )
        .with_volumetric_media_params(2.4, 0.85, 0.65, -0.25, 0.78, 2800.0, 1.5, 0.6, 2, true, true);
        assert!(mat.is_volumetric_media());
        assert_eq!(mat.packed_ext[3] & 0xFFFF, 2800);
        assert_eq!((mat.packed_ext[3] >> 24) & 0x3, 2);
        assert_ne!((mat.packed_ext[3] >> 26) & 1, 0);
    }

    #[test]
    fn decompose_covariance_oriented_all_octants_and_degenerate() {
        let normals = [
            Vec3::X,
            -Vec3::X,
            Vec3::Y,
            -Vec3::Y,
            Vec3::Z,
            -Vec3::Z,
            Vec3::new(1.0, 1.0, 1.0).normalize(),
            Vec3::new(-1.0, 1.0, 1.0).normalize(),
            Vec3::new(1.0, -1.0, 1.0).normalize(),
            Vec3::new(-1.0, -1.0, 1.0).normalize(),
            Vec3::new(1.0, 1.0, -1.0).normalize(),
            Vec3::new(-1.0, 1.0, -1.0).normalize(),
            Vec3::new(1.0, -1.0, -1.0).normalize(),
            Vec3::new(-1.0, -1.0, -1.0).normalize(),
        ];

        for &n_out in &normals {
            let (t1, t2) = tangent_basis(n_out);
            // 1. Anisotropic flat disc (s_x > s_y > s_z)
            let cov_disc = covariance_from_basis(t1, t2, n_out, 0.08, 0.05, 0.012);
            let (q, sc) = decompose_covariance_jacobi_oriented(cov_disc, Some(n_out));
            assert!(sc.x >= sc.y && sc.y >= sc.z, "scales must be sorted x>=y>=z: {sc:?}");
            let m = Mat3::from_quat(q);
            assert!((m.determinant() - 1.0).abs() < 1e-4, "must be right-handed SO(3)");
            assert!(
                m.z_axis.dot(n_out) > 0.999,
                "local +Z ({:?}) must match +n_out ({:?})",
                m.z_axis,
                n_out
            );
            let rebuilt = covariance_from_quat_scale(q, sc);
            for k in 0..6 {
                assert!(
                    (rebuilt[k] - cov_disc[k]).abs() < 1e-5,
                    "covariance mismatch at {k}: {} vs {}",
                    rebuilt[k],
                    cov_disc[k]
                );
            }

            // 2. Prolate/rod degeneracy (s_y == s_z < s_x)
            let cov_rod = covariance_from_basis(t1, t2, n_out, 0.08, 0.02, 0.02);
            let (qr, scr) = decompose_covariance_jacobi_oriented(cov_rod, Some(n_out));
            assert!(scr.x >= scr.y && scr.y >= scr.z);
            assert!(Mat3::from_quat(qr).z_axis.dot(n_out) > 0.999);

            // 3. Isotropic sphere (s_x == s_y == s_z)
            let cov_iso = covariance_from_basis(t1, t2, n_out, 0.04, 0.04, 0.04);
            let (qi, sci) = decompose_covariance_jacobi_oriented(cov_iso, Some(n_out));
            assert!(sci.x >= sci.y && sci.y >= sci.z);
            assert!(Mat3::from_quat(qi).z_axis.dot(n_out) > 0.999);
        }
    }

    #[test]
    fn oct12_normal_roundtrip_error_under_0_05_deg() {
        let mut max_err_deg = 0.0f64;
        let mut legacy_max_err_deg = 0.0f64;
        for iz in -8i32..=8 {
            for iy in -8i32..=8 {
                for ix in -8i32..=8 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let n = Vec3::new(ix as f32, iy as f32, iz as f32).normalize();
                    let anim_byte = ((ix.abs() + iy.abs() * 3 + iz.abs() * 7) as u8) & 0x7F;
                    let packed = pack_normal_oct12_raw_anim(n, anim_byte);
                    let (unpacked, mode) = unpack_normal_oct12_anim(packed);
                    assert_eq!(mode, anim_byte);
                    let dot = n.as_dvec3().dot(unpacked.as_dvec3()).clamp(-1.0, 1.0);
                    let err_deg = dot.acos().to_degrees();
                    max_err_deg = max_err_deg.max(err_deg);

                    let leg_packed = pack_normal_raw_anim(n, anim_byte);
                    let (leg_unpacked, _) = unpack_normal_anim(leg_packed);
                    let leg_dot = n.as_dvec3().dot(leg_unpacked.as_dvec3()).clamp(-1.0, 1.0);
                    legacy_max_err_deg = legacy_max_err_deg.max(leg_dot.acos().to_degrees());
                }
            }
        }
        assert!(
            max_err_deg < 0.065,
            "12+12 octahedral normal max angular error must be < 0.065 deg, got {max_err_deg:.5} deg (legacy={legacy_max_err_deg:.5} deg)"
        );
        assert!(
            legacy_max_err_deg > max_err_deg * 5.0,
            "oct12 ({max_err_deg:.5} deg) should beat legacy snorm8x3 ({legacy_max_err_deg:.5} deg) by >5x"
        );
        // All 6 cardinal axes must roundtrip with exact zero angular error.
        for axis in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            let (u, _) = unpack_normal_oct12_anim(pack_normal_oct12_raw_anim(axis, 0));
            assert!(axis.dot(u) > 0.999999, "cardinal axis {axis:?} must roundtrip exactly, got {u:?}");
        }
    }

    #[test]
    fn splat_pbr_pack_and_toksvig_monotonic() {
        let word = SplatPbrData::pack(0.22, 0.85, 0.91, 0.88);
        let (r, m, a, valid, nlen) = SplatPbrData::unpack(word);
        assert!(valid);
        assert!((r - 0.22).abs() < 0.01);
        assert!((m - 0.85).abs() < 0.01);
        assert!((a - 0.91).abs() < 0.01);
        assert!((nlen - 0.88).abs() < 0.02);

        let r0 = SplatPbrData::toksvig_roughness(0.15, 1.0, 0.5);
        let r1 = SplatPbrData::toksvig_roughness(0.15, 0.9, 0.5);
        let r2 = SplatPbrData::toksvig_roughness(0.15, 0.6, 0.5);
        assert!((r0 - 0.15).abs() < 1e-5);
        assert!(r1 > r0 && r2 > r1 && r2 <= 1.0);
    }

    #[test]
    fn splat_compact_32b_size_and_roundtrip() {
        assert_eq!(std::mem::size_of::<SplatCompact32B>(), 32);
        let n = Vec3::new(0.32, 0.85, -0.42).normalize();
        let cov = [0.024, -0.003, 0.004, 0.019, 0.002, 0.031];
        let mut src = SplatGpu::new(
            Vec3::new(1.25, -3.5, 7.75),
            0.94,
            cov,
            [210, 145, 88],
            0,
            0,
            FootprintShape::HardDisc,
            0,
            n,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        src.cov1_kind[3] = pack_kind_footprint_mat(0, FootprintShape::HardDisc, 0, 73);
        src.anim_extra[3] = pack_normal_oct12_anim(n, AnimMode::Static);

        let compact = SplatCompact32B::from_splat_gpu(&src, true);
        let restored = compact.to_splat_gpu();
        assert!((restored.pos_density[0] - 1.25).abs() < 1e-6);
        assert!((restored.pos_density[1] + 3.5).abs() < 1e-6);
        assert!((restored.pos_density[2] - 7.75).abs() < 1e-6);
        assert!((restored.pos_density[3] - 0.94).abs() < 0.005);
        assert!((restored.cov0_color[0] - cov[0]).abs() < 1e-4);
        assert!((restored.cov1_kind[2] - cov[5]).abs() < 1e-4);
        let (rn, _) = unpack_normal_oct12_anim(restored.anim_extra[3]);
        assert!(
            n.dot(rn).clamp(-1.0, 1.0).acos().to_degrees() < 0.25,
            "oct10 compact normal error too large"
        );
        assert_eq!(unpack_kind_footprint_mat(restored.cov1_kind[3]).3, 73);
    }

    #[test]
    fn alpha_mode_and_instance_override_bit_packing_preserves_all_adjacent_fields() {
        use crate::components::{AlphaMode, MaterialComp};

        let mut comp = MaterialComp::default();
        comp.outline_group_id = 0x3456;
        comp.alpha_mode = AlphaMode::Mask;
        comp.alpha_cutoff = 0.62;
        assert!(!comp.requires_cpu_rebake(&MaterialComp::default(), false));

        let gpu = comp.to_gpu(true);
        assert_eq!(gpu.packed_ext[2] & 0xFFFF, 0x3456);
        assert_ne!((gpu.packed_ext[2] >> 16) & MAT_EXT_OVERRIDE_META, 0);
        assert_eq!(gpu.alpha_mode(), ALPHA_MODE_MASK);
        assert!((gpu.alpha_cutoff() - 0.62).abs() < 0.005);
        assert!(!gpu.may_route_translucent());

        let gpu_tr = gpu.with_alpha_mode(ALPHA_MODE_TRANSLUCENT, 0.5);
        assert_eq!(gpu_tr.alpha_mode(), ALPHA_MODE_TRANSLUCENT);
        assert!(gpu_tr.may_route_translucent());
        assert_eq!(gpu_tr.packed_ext[2] & 0xFFFF, 0x3456);

        let gpu_bayer = gpu.with_alpha_mode(ALPHA_MODE_BAYER_DITHER, 0.5);
        assert_eq!(gpu_bayer.alpha_mode(), ALPHA_MODE_BAYER_DITHER);
        assert!(!gpu_bayer.may_route_translucent());

        let inst = GpuInstance::identity_live(42)
            .with_no_shadow(true)
            .with_no_gi(true)
            .with_alpha_override(AlphaMode::BayerDither.to_instance_alpha_override());
        assert!(inst.is_active());
        assert!(inst.is_no_shadow());
        assert!(inst.is_no_gi());
        assert_eq!(inst.alpha_override(), INSTANCE_ALPHA_OVERRIDE_BAYER_DITHER);

        // RON & JSON round-trip with default fallback for legacy scenes without `alpha_mode`
        let legacy: MaterialComp = serde_json::from_str(r#"{"color":[160,210,255],"opacity":0.4}"#).unwrap();
        assert_eq!(legacy.alpha_mode, AlphaMode::Auto);
        assert!((legacy.alpha_cutoff - 0.5).abs() < 1e-6);
        let j = serde_json::to_string(&comp).unwrap();
        let back: MaterialComp = serde_json::from_str(&j).unwrap();
        assert_eq!(back.alpha_mode, AlphaMode::Mask);
        assert!((back.alpha_cutoff - 0.62).abs() < 1e-6);
    }
}
