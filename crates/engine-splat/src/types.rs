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
        let p = model.transform_point3(self.position());
        let a = Mat3::from_mat4(model);
        let c = self.cov3d();
        let sigma = Mat3::from_cols(
            Vec3::new(c[0], c[1], c[2]),
            Vec3::new(c[1], c[3], c[4]),
            Vec3::new(c[2], c[4], c[5]),
        );
        let s2 = a * sigma * a.transpose();
        let (n, anim) = unpack_normal_anim(self.anim_extra[3]);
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
            pack_normal_anim(n2, AnimMode::from_u8(anim))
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

/// Bit flags packed into `MaterialGpu::packed_ext[0]` bits 30..31.
pub const MAT_FLAG_PIXEL_OVERRIDE: u32 = 1 << 0;
pub const MAT_FLAG_TINT_OVERRIDE: u32 = 1 << 1;

/// Extended flags packed into `MaterialGpu::packed_ext[2]` bits 16..31.
pub const MAT_EXT_OVERRIDE_META: u32 = 1 << 0;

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
    /// `[3]`: reserved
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

        let ext_flags = if override_meta { MAT_EXT_OVERRIDE_META } else { 0 };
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

/// Projected 2D screen-space splat written by project_splats.wgsl and consumed by splat_raster.wgsl (96B).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ProjectedSplat {
    pub center_depth_radius: [f32; 4],
    pub conic_opacity: [f32; 4],
    pub color_ramp: [f32; 4],
    pub normal_meta: [f32; 4],
    pub inv_axes: [f32; 4],
    /// `[entity_id_lo, entity_id_hi, 0, 0]` for exact 64-bit GPU pixel picking.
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
pub fn pack_normal_anim(normal: Vec3, anim_mode: AnimMode) -> f32 {
    let n = normal.normalize_or_zero();
    let nx = (n.x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let ny = (n.y.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let nz = (n.z.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32;
    let bits = nx | (ny << 8) | (nz << 16) | ((anim_mode as u32) << 24);
    f32::from_bits(bits)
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

/// Baked or loaded scene buffer ready for GPU upload.
#[derive(Clone, Debug)]
pub struct WorldBuffer {
    pub name: String,
    pub splats: Vec<SplatGpu>,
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
        assert_eq!(std::mem::size_of::<ProjectedSplat>(), 96);
        assert_eq!(std::mem::size_of::<GpuInstance>(), 96);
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
}
