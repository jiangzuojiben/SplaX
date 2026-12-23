use bytemuck::{Pod, Zeroable};
use engine_core::camera::OrbitCamera;
use engine_core::lighting::{
    AreaLightShadowMode, AreaLightShape, LocalLightKind, MAX_AREA_LIGHTS, MAX_LOCAL_LIGHTS,
    SceneAreaLight, SceneLightingInput, SceneLocalLight, compute_sky_l2_sh,
    srgb_f32_to_linear_clamped,
};
use engine_render_config::render_settings::RenderSettings;
use glam::{Mat4, Vec3, Vec4};

/// 6-plane world-space camera frustum extracted via Gribb-Hartmann from `view_proj`
/// (exact for both Perspective and Orthographic wgpu `[0, 1]` Z clip space).
#[derive(Copy, Clone, Debug)]
pub struct CameraFrustum {
    pub planes: [Vec4; 6],
}

impl CameraFrustum {
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);
        let raw = [
            r3 + r0, // Left:   x + w >= 0
            r3 - r0, // Right:  w - x >= 0
            r3 + r1, // Bottom: y + w >= 0
            r3 - r1, // Top:    w - y >= 0
            r2,      // Near:   z >= 0 (wgpu NDC Z in [0, 1])
            r3 - r2, // Far:    w - z >= 0
        ];
        let mut planes = [Vec4::ZERO; 6];
        for (i, p) in raw.iter().enumerate() {
            let len = Vec3::new(p.x, p.y, p.z).length();
            planes[i] = if len > 1e-6 { *p / len } else { Vec4::new(0.0, 0.0, 0.0, 1.0) };
        }
        Self { planes }
    }

    #[inline]
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        let r = radius.max(0.0);
        for p in &self.planes {
            let dist = p.x * center.x + p.y * center.y + p.z * center.z + p.w;
            if dist < -r {
                return false;
            }
        }
        true
    }
}

pub const CLUSTER_X: u32 = 16;
pub const CLUSTER_Y: u32 = 9;
pub const CLUSTER_Z: u32 = 24;
pub const CLUSTER_TOTAL: u32 = CLUSTER_X * CLUSTER_Y * CLUSTER_Z; // 3456
pub const MAX_LIGHTS_PER_CLUSTER: u32 = 64;

pub const SURFEL_GRID_DIM: u32 = 32;
pub const SURFEL_GRID_VOXELS: u32 = SURFEL_GRID_DIM * SURFEL_GRID_DIM * SURFEL_GRID_DIM; // 32768
pub const SURFEL_GRID_MIPS: u32 = 4; // 32 -> 16 -> 8 -> 4 per face/cascade
pub const SURFEL_CASCADES: u32 = 4;
pub const SURFEL_FACES: u32 = 6;
pub const SURFEL_ATLAS_W: u32 = SURFEL_GRID_DIM * 3; // 96
pub const SURFEL_ATLAS_H: u32 = SURFEL_GRID_DIM * 2; // 64
pub const SURFEL_ATLAS_D: u32 = SURFEL_GRID_DIM * SURFEL_CASCADES; // 128 (<= 256 WebGPU 3D limit)
pub const SURFEL_TOTAL_DIRECTED_VOXELS: u32 = SURFEL_CASCADES * SURFEL_FACES * SURFEL_GRID_VOXELS; // 786432

pub const WRC_CLIPMAP_LEVELS: u32 = 4;
pub const WRC_CLIPMAP_DIM: u32 = 64;
pub const WRC_ATLAS_DIM: u32 = 16;
pub const WRC_MAX_PROBES: u32 = 65_536;
pub const WRC_MAX_TRACE_PROBES: u32 = 4_096;
pub const WRC_RAYS_PER_PROBE: u32 = 16;
/// 5 x vec4<f32> = 80 bytes/probe: [sh0, sh1, sh2, sh3, hist(batches, lum_mean, lum_m2, diag_packed)]
pub const WRC_PROBE_VEC4_STRIDE: u32 = 5;
/// Tail region of `trace_queue_buf` reused by `cs_wrc_probe_trace` (strictly 8/8 SB!) for Rank-1 bounce requests.
pub const WRC_BOUNCE_REQ_OFFSET: u32 = WRC_MAX_TRACE_PROBES + 1;
pub const WRC_TRACE_QUEUE_WORDS: u32 = WRC_MAX_TRACE_PROBES + 1 + WRC_MAX_TRACE_PROBES;
pub const WRC_MAX_DIRECT_LOCAL_LIGHTS: usize = 16;
pub const WRC_MAX_DIRECT_AREA_LIGHTS: usize = 16;
pub const WRC_C0_DIM: u32 = 64;
pub const WRC_C1_DIM: u32 = 16;
pub const WRC_C2_DIM: u32 = 8;
pub const WRC_C3_DIM: u32 = 4;
pub const WRC_FAR_DIM: u32 = 16;
pub const WRC_MAX_C0_PROBES: u32 = 32768;

/// 64-byte (`4 x vec4`) GPU punctual local light (Point / Spot / Sun sentinel).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuLight {
    /// `[pos.x, pos.y, pos.z, inv_radius]`
    pub pos_inv_radius: [f32; 4],
    /// `[lin_r * intensity, lin_g * intensity, lin_b * intensity, source_radius]`
    pub color_intensity: [f32; 4],
    /// `[dir.x, dir.y, dir.z, packed_bits]`
    /// `packed_bits`:
    /// - bits `0..=3`: kind (0=Point, 1=Spot, 3=SunSentinel)
    /// - bits `4..=11`: shadow_slot_id (0..254, 0xFF = none)
    /// - bits `12..=15`: vol_shadow_slot_id (0..14, 0xF = none)
    /// - bits `16..=17`: flags (bit0=has_source_radius, bit1=shadow_low_res)
    /// - bits `18..=22`: cookie_slot (0..15 valid `LightTextureArray` layer, 31 = none)
    /// - bits `23..=30`: cookie_rot_q8 (0..255 => 0..360 deg Spot Gobo rotation)
    pub dir_type_flags: [f32; 4],
    /// `[cos_outer, inv_cos_diff, falloff_exponent, use_inverse_squared]`
    pub spot_params: [f32; 4],
}

/// 112-byte (`7 x vec4`) GPU Area Light (Rect / Disk / Tube) with full 3D orthonormal frame,
/// LTC textured emitter slot, and direct camera visibility parameters.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuAreaLight {
    /// `[pos.x, pos.y, pos.z, inv_radius]`
    pub pos_inv_radius: [f32; 4],
    /// `[lin_r * intensity, lin_g * intensity, lin_b * intensity, voxel_shadow_strength]`
    pub color_intensity: [f32; 4],
    /// `[normal.x, normal.y, normal.z, packed_bits]`
    /// `packed_bits`:
    /// - bits `0..=3`: shape (0=Rect, 1=Disk, 2=Tube)
    /// - bits `4..=11`: shadow_slot_id (0..254, 0xFF = none)
    /// - bits `12..=15`: vol_shadow_slot_id (0..14, 0xF = none)
    /// - bits `16..=23`: flags (bit0=two_sided, bit1=use_voxel_cone, bit2=has_barn_doors,
    ///                          bit3=visible_to_camera, bit4=has_texture)
    /// - bits `24..=28`: tex_slot (0..15 valid `LightTextureArray` layer, 31 = none)
    pub normal_packed: [f32; 4],
    /// `[right.x, right.y, right.z, half_width]` (Tube: half segment length)
    pub right_half_w: [f32; 4],
    /// `[up.x, up.y, up.z, half_height]`
    pub up_half_h: [f32; 4],
    /// `[tube_radius, cos_barn_angle, barn_door_length, pcss_emitter_size]`
    pub area_params: [f32; 4],
    /// `[camera_visibility_scale, softbox_vignette, uv_scale_x, uv_scale_y]`
    pub vis_tex_params: [f32; 4],
}

/// Master Phase 3 lighting, shadow, AO, GI & Sky SH uniform buffer.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct LightingUniform {
    /// 2 directional CSM cascade light-space `view_proj` matrices (Texel-Snapped Ortho).
    pub dir_shadow_vp: [[[f32; 4]; 4]; 2],
    /// `[cascade0_split_depth, cascade1_split_depth, c0_world_texel, c1_world_texel]`
    pub dir_shadow_splits: [f32; 4],
    /// `[depth_bias, normal_bias, alpha_cutoff, 0.0]`
    pub shadow_params: [f32; 4],
    /// `[shadows_enabled, filter_mode, cascade_count, area_light_count]`
    pub shadow_flags: [u32; 4],
    /// `[shadow_tint_lin.rgb, voxel_soft_shadow_strength]`
    pub shadow_tint_voxel: [f32; 4],
    /// `[ao_radius, ao_intensity, ao_min_floor, gi_bounce_saturation]`
    pub ao_gi_params: [f32; 4],
    /// `[surfel_gi_intensity, env_hdri_active_intensity, ssr_intensity, sky_intensity]`
    pub gi_weights: [f32; 4],
    /// `[ao_enabled, gi_tier, local_light_count, active_shadow_slots]`
    pub gi_flags: [u32; 4],
    /// `[CLUSTER_X, CLUSTER_Y, CLUSTER_Z, MAX_LIGHTS_PER_CLUSTER]`
    pub cluster_dims: [u32; 4],
    /// `[surfel_grid_min.x, surfel_grid_min.y, surfel_grid_min.z, surfel_grid_size]`
    pub surfel_bounds: [f32; 4],
    /// UE 5.9 Sloan pre-convolved L2 Spherical Harmonics (`7 x vec4`).
    pub sky_sh: [[f32; 4]; 7],
    /// `[zenith_lin.rgb, sky_intensity]`
    pub sky_zenith: [f32; 4],
    /// `[horizon_lin.rgb, procedural_atmosphere]`
    pub sky_horizon: [f32; 4],
    /// `[ground_lin.rgb, frame_index]`
    pub sky_ground: [f32; 4],
    /// `[show_flags_mask, override_flags, compare_mode, quad_preset]`
    pub debug_flags: [u32; 4],
    /// `[split_x, override_roughness, override_metallic, ev_bias]`
    pub debug_params: [f32; 4],
    /// `[pcss_light_size, min_penumbra_texels, max_penumbra_texels, cookie_enabled]`
    pub pcss_params: [f32; 4],
    /// `[right.xyz, cookie_scale_x]` orthonormal to `sun_dir`, rotated by `dir_cookie_rotation_deg`.
    pub dir_cookie_right: [f32; 4],
    /// `[up.xyz, cookie_scale_y]` orthonormal to `sun_dir`, rotated by `dir_cookie_rotation_deg`.
    pub dir_cookie_up: [f32; 4],
    /// `[scroll_u * time, scroll_v * time, cookie_strength, 0.0]`
    pub dir_cookie_offset: [f32; 4],
    /// `[far0 - 0.1, far1 - 0.1, (far0 - 0.1) / texel0, (far1 - 0.1) / texel1]` for world-consistent PCSS.
    pub dir_shadow_depth_scale: [f32; 4],
    /// 4 Clipmap Surfel cascades `[min.x, min.y, min.z, world_size]` (C0-C2 camera-snapped, C3 world-locked full scene).
    pub surfel_cascades: [[f32; 4]; 4],
    /// Previous frame 4 Clipmap Surfel cascades `[min.x, min.y, min.z, world_size]` for resolve reprojection.
    pub surfel_prev_cascades: [[f32; 4]; 4],
    /// `[stride, reset_flag, cascade_update_mask (bits 0..3), inject_phase]`
    pub surfel_meta: [u32; 4],
    /// `[ssr_max_roughness, gi_diffuse_color_boost, specular_aa_strength, env_hdri_rotation_rad]`
    pub rc_gi_params: [f32; 4],
}

/// 272-byte uniform for Option 2B Phase 3: 4-Level Camera-Centered Sparse Rolling Clipmap World RC
/// + Zero-`raw_splats` `BucketSurfel8B` Probe Ray Tracing + Tier 2 `mac64` Far Field.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct WorldRcUniform {
    /// `[min_x, min_y, min_z, world_size]` for each clipmap level `C0..C3` (integer-cell snapped).
    pub clip_bounds: [[f32; 4]; 4],
    /// World-space integer grid origin `[ox, oy, oz, 0]` for each clipmap level `C0..C3` (toroidal `ic & 63`).
    pub clip_origin: [[i32; 4]; 4],
    /// Previous-frame clipmap bounds `[min_x, min_y, min_z, world_size]` for O(1) `wrc_clipmap_sh` multi-bounce lookup.
    pub prev_clip_bounds: [[f32; 4]; 4],
    /// Near-range grazing handover / ray `t_min` per clipmap level `[t_min_c0, t_min_c1, t_min_c2, t_min_c3]`.
    pub ray_t_min: [f32; 4],
    /// Tier-1 `surf8` -> Tier-2 `mac64` switch / primary ray `t_max` per clipmap level `[t_c0, t_c1, t_c2, t_c3]`.
    pub ray_t_max: [f32; 4],
    /// `[render_w, render_h, max_probes_per_frame, flags]`
    /// `flags`: bit0=rc_active, bit1=prev_atlas_valid, bit2=mark_2x2_stride, bit3=force_reset,
    ///          bit4=static_freeze, bit5=lighting_changed, bit6=bounce_alloc_enabled
    pub screen_meta: [u32; 4],
    /// `[frame_tick, bvh_node_count, max_pool_probes, rays_per_probe]`
    pub trace_meta: [u32; 4],
    /// `[splat_scale, gi_bounce_gain, c0_fill_scale, far_field_t_max]`
    pub trace_params: [f32; 4],
}

/// Maximum top flux-sorted emissive clusters uploaded to GI tracers for explicit NEE + MIS.
pub const WRC_MAX_EMISSIVE_CLUSTERS: usize = 32;

/// 32-byte world-space emissive cluster proxy for explicit NEE + Balance-Heuristic MIS.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuEmissiveCluster {
    /// `[center_x, center_y, center_z, bounding_radius]`
    pub center_radius: [f32; 4],
    /// `[emissive_lin_r, emissive_lin_g, emissive_lin_b, effective_area_m2]`
    pub radiance_area: [f32; 4],
}

/// 1,040-byte uniform carrying up to 32 flux-sorted emissive clusters (`0` new Storage Buffers!).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WrcEmissiveClustersUniform {
    /// `[emissive_count (<= 32), flags (bit0=mis_enabled), 0, 0]`
    pub counts: [u32; 4],
    pub clusters: [GpuEmissiveCluster; WRC_MAX_EMISSIVE_CLUSTERS],
}

const _: () = assert!(std::mem::size_of::<WrcEmissiveClustersUniform>() == 16 + 32 * 32);

impl Default for WrcEmissiveClustersUniform {
    fn default() -> Self {
        Self {
            counts: [0; 4],
            clusters: [GpuEmissiveCluster::default(); WRC_MAX_EMISSIVE_CLUSTERS],
        }
    }
}

/// Decoupled emissive cluster GI signature.
/// Separates `upload_sig` (re-extracts `WrcEmissiveClustersUniform` whenever any emissive cluster
/// moves or changes) from `shock_sig` (triggers global GI shock ONLY on emissive toggle/count/static
/// change, never on unrelated non-emissive `dynamic_shadow_ver` motion or smooth dynamic emissive motion).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EmissiveGiSignature {
    pub upload_sig: u64,
    pub shock_sig: u64,
    pub has_dynamic_emissive: bool,
}

/// Compute a deterministic, `dynamic_shadow_ver`-independent signature of active, GI-contributing
/// emissive clusters. Fast-paths in O(materials) (~10 ns) when the scene contains zero emissives.
pub fn compute_emissive_gi_signature(
    pool: &engine_gpu::splat_pool::GpuSplatPool,
    mis_enabled: bool,
) -> EmissiveGiSignature {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    if !mis_enabled || pool.materials_cpu.is_empty() || pool.clusters_cpu.is_empty() {
        return EmissiveGiSignature::default();
    }
    let any_em = pool.materials_cpu.iter().any(|m| {
        m.emissive_sss[0] > 0.02 || m.emissive_sss[1] > 0.02 || m.emissive_sss[2] > 0.02
    });
    if !any_em {
        return EmissiveGiSignature::default();
    }

    let mut h_up = DefaultHasher::new();
    let mut h_shock = DefaultHasher::new();
    let mut em_count = 0u32;
    let mut has_dynamic_emissive = false;
    let inst_dyn_vers = pool.instance_dynamic_vers();
    let dirty_all_ver = pool.dirty_dynamic_all_ver();

    for c in &pool.clusters_cpu {
        if c.count() == 0 || (c.flags() & engine_gpu::splat_pool::CLUSTER_FLAG_SUBDIVIDED) != 0 {
            continue;
        }
        let Some(inst) = pool.instances_cpu.get(c.instance_idx as usize) else {
            continue;
        };
        if !inst.is_active() || inst.is_no_gi() {
            continue;
        }
        let Some(mat) = pool.materials_cpu.get(inst.material_id() as usize) else {
            continue;
        };
        let em = Vec3::new(mat.emissive_sss[0], mat.emissive_sss[1], mat.emissive_sss[2]);
        let lum = 0.2126 * em.x + 0.7152 * em.y + 0.0722 * em.z;
        if lum <= 0.02 {
            continue;
        }
        em_count += 1;
        let is_dyn = (c.flags() & engine_gpu::splat_pool::CLUSTER_FLAG_DYNAMIC) != 0;
        let lmin = Vec3::from_array(c.aabb_min);
        let lmax = Vec3::from_array(c.aabb_max);
        let lcenter = (lmin + lmax) * 0.5;
        let model = glam::Mat4::from_cols_array_2d(&inst.model);
        let wcenter = model.transform_point3(lcenter);
        let q_pos = [
            (wcenter.x * 100.0).round() as i32,
            (wcenter.y * 100.0).round() as i32,
            (wcenter.z * 100.0).round() as i32,
        ];
        let q_em = [
            (em.x * 1000.0).round() as i32,
            (em.y * 1000.0).round() as i32,
            (em.z * 1000.0).round() as i32,
        ];
        c.instance_idx.hash(&mut h_up);
        q_pos.hash(&mut h_up);
        q_em.hash(&mut h_up);
        if is_dyn {
            has_dynamic_emissive = true;
            let inst_ver = inst_dyn_vers
                .get(c.instance_idx as usize)
                .copied()
                .unwrap_or(0)
                .max(dirty_all_ver);
            inst_ver.hash(&mut h_up);
            // Dynamic emissive color/presence still enters shock_sig, while smooth motion does not.
            c.instance_idx.hash(&mut h_shock);
            q_em.hash(&mut h_shock);
        } else {
            c.instance_idx.hash(&mut h_shock);
            q_pos.hash(&mut h_shock);
            q_em.hash(&mut h_shock);
        }
    }

    if em_count == 0 {
        return EmissiveGiSignature::default();
    }
    em_count.hash(&mut h_up);
    em_count.hash(&mut h_shock);
    EmissiveGiSignature {
        upload_sig: h_up.finish().max(1),
        shock_sig: h_shock.finish().max(1),
        has_dynamic_emissive,
    }
}

/// Extract the top flux-ranked world-space emissive clusters from `GpuSplatPool` CPU mirrors.
/// Fast-paths in O(materials) (~10 ns) when the scene contains zero emissive materials.
pub fn extract_emissive_clusters_from_pool(
    pool: &engine_gpu::splat_pool::GpuSplatPool,
    focus: Vec3,
    mis_enabled: bool,
) -> WrcEmissiveClustersUniform {
    let mut out = WrcEmissiveClustersUniform::default();
    if !mis_enabled || pool.materials_cpu.is_empty() || pool.clusters_cpu.is_empty() {
        return out;
    }
    let any_em = pool.materials_cpu.iter().any(|m| {
        m.emissive_sss[0] > 0.02 || m.emissive_sss[1] > 0.02 || m.emissive_sss[2] > 0.02
    });
    if !any_em {
        return out;
    }

    let mut candidates: Vec<(f32, GpuEmissiveCluster)> = Vec::new();
    for c in &pool.clusters_cpu {
        if c.count() == 0 || (c.flags() & engine_gpu::splat_pool::CLUSTER_FLAG_SUBDIVIDED) != 0 {
            continue;
        }
        let Some(inst) = pool.instances_cpu.get(c.instance_idx as usize) else {
            continue;
        };
        if !inst.is_active() || inst.is_no_gi() {
            continue;
        }
        let Some(mat) = pool.materials_cpu.get(inst.material_id() as usize) else {
            continue;
        };
        let em = Vec3::new(mat.emissive_sss[0], mat.emissive_sss[1], mat.emissive_sss[2]);
        let lum = 0.2126 * em.x + 0.7152 * em.y + 0.0722 * em.z;
        if lum <= 0.02 {
            continue;
        }
        let lmin = Vec3::from_array(c.aabb_min);
        let lmax = Vec3::from_array(c.aabb_max);
        let lcenter = (lmin + lmax) * 0.5;
        let lext = ((lmax - lmin) * 0.5).max(Vec3::splat(0.02));
        let model = glam::Mat4::from_cols_array_2d(&inst.model);
        let wcenter = model.transform_point3(lcenter);
        let sx = model.x_axis.truncate().length();
        let sy = model.y_axis.truncate().length();
        let sz = model.z_axis.truncate().length();
        let wext = Vec3::new(lext.x * sx, lext.y * sy, lext.z * sz).max(Vec3::splat(0.02));
        let radius = wext.length().max(0.04);
        // Projected effective emitter area (half the AABB surface area -> average projected hemisphere cross-section)
        let area = (2.0 * (wext.x * wext.y + wext.y * wext.z + wext.z * wext.x)).clamp(0.02, 64.0);
        let dist2 = wcenter.distance_squared(focus);
        let score = (lum * area) / (1.0 + dist2 * 0.04);
        candidates.push((
            score,
            GpuEmissiveCluster {
                center_radius: [wcenter.x, wcenter.y, wcenter.z, radius],
                radiance_area: [em.x, em.y, em.z, area],
            },
        ));
    }

    if candidates.is_empty() {
        return out;
    }
    let keep = candidates.len().min(WRC_MAX_EMISSIVE_CLUSTERS);
    if candidates.len() > keep {
        candidates.select_nth_unstable_by(keep - 1, |a, b| b.0.total_cmp(&a.0));
        candidates.truncate(keep);
    }
    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for (i, (_, ec)) in candidates.into_iter().enumerate() {
        out.clusters[i] = ec;
    }
    out.counts = [keep as u32, 1u32, 0u32, 0u32];
    out
}

/// 2,832-byte uniform carrying the top 16 importance-sorted Punctual lights + top 16 Area lights
/// for `cs_wrc_probe_trace` direct-hit bounce (keeps `cs_wrc_probe_trace` strictly <= 8/8 SB!).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WrcDirectLightsUniform {
    /// `[local_count (<= 16), area_count (<= 16), 0, 0]`
    pub counts: [u32; 4],
    pub local_lights: [GpuLight; WRC_MAX_DIRECT_LOCAL_LIGHTS],
    pub area_lights: [GpuAreaLight; WRC_MAX_DIRECT_AREA_LIGHTS],
}

impl Default for WrcDirectLightsUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// CPU-computed 4-level rolling clipmap geometry for a single frame.
#[derive(Copy, Clone, Debug)]
pub struct WrcClipmapFrame {
    pub clip_bounds: [[f32; 4]; 4],
    pub clip_origin: [[i32; 4]; 4],
    pub ray_t_min: [f32; 4],
    pub ray_t_max: [f32; 4],
    pub far_field_t_max: f32,
}

/// Compute 4-level camera-centered sparse rolling clipmap bounds & integer toroidal grid origins.
///
/// - Large worlds (`scene_max_axis >= 24 m`): exact `C0=24 m (s=0.375 m)`, `C1=64 m (s=1.0 m)`,
///   `C2=160 m (s=2.5 m)`, `C3=400 m (s=6.25 m)` with Tier 2 Far Field extending to `max(scene_max_axis * 1.35, 400 m)`.
/// - Small showcase / test scenes (`scene_max_axis < 24 m`): smoothly scaled down to `[8, 21.33, 53.33, 133.33] m`
///   so `C0` cell spacing reaches `0.125 m`, preserving razor-sharp thin-wall isolation & room detail.
/// - Because `scale` depends strictly on `CachedSceneFarBounds.scene_max_axis`, cell sizes `s_c` remain
///   100% invariant during camera motion so toroidal `(ic & 63)` probe retention never resets the grid!
pub fn compute_wrc_clipmap_levels(
    camera: &OrbitCamera,
    far_bounds: &CachedSceneFarBounds,
) -> WrcClipmapFrame {
    const BASE_SIZES: [f32; 4] = [24.0, 64.0, 160.0, 400.0];
    let scale = (far_bounds.scene_max_axis / 24.0).clamp(1.0 / 3.0, 1.0);
    let dim_f = WRC_CLIPMAP_DIM as f32;
    let half_dim_i = (WRC_CLIPMAP_DIM / 2) as i32;

    let mut clip_bounds = [[0.0f32; 4]; 4];
    let mut clip_origin = [[0i32; 4]; 4];
    let mut cell_sizes = [0.0f32; 4];

    for c in 0..4usize {
        let world_size = BASE_SIZES[c] * scale;
        let s_c = (world_size / dim_f).max(1e-4);
        cell_sizes[c] = s_c;
        let focus = compute_cascade_focus(camera, far_bounds, world_size);
        let cx = (focus.x / s_c).round() as i32;
        let cy = (focus.y / s_c).round() as i32;
        let cz = (focus.z / s_c).round() as i32;
        let ox = cx - half_dim_i;
        let oy = cy - half_dim_i;
        let oz = cz - half_dim_i;
        clip_origin[c] = [ox, oy, oz, 0];
        clip_bounds[c] = [ox as f32 * s_c, oy as f32 * s_c, oz as f32 * s_c, world_size];
    }

    // Grazing handover distances (`ray_t_min`):
    // - C0: 1.05 m on large worlds (hands < 1.05 m grazing contact bounce to Tier 0 SSILVB;
    //       head-on walls at t < t_min still block sky & record Chebyshev depth!), scaled to 0.35 m on 8 m scenes.
    // - C1..C3: proportional to cell spacing so self-surface grazing never over-occludes.
    let ray_t_min = [
        (cell_sizes[0] * 2.8).clamp(0.25, 1.05),
        (cell_sizes[1] * 1.2).clamp(0.35, 1.50),
        (cell_sizes[2] * 1.0).clamp(0.75, 2.75),
        (cell_sizes[3] * 1.0).clamp(1.50, 6.50),
    ];
    // Tier-1 `surf8` -> Tier-2 `mac64` conical-solid-angle switch distance:
    // Each of the 32 Fibonacci probe rays covers a ~20.4 deg half-angle cone (`diameter ~= 0.74 * t`).
    // - C0 traces 8-splat `surf8` up to `4.5 m * scale` (min 3.5 m), then seamlessly continues with `mac64` to Far Field.
    // - C1 traces 8-splat `surf8` up to `7.0 m * scale` (min 5.0 m), then continues with `mac64` to Far Field.
    // - C2 & C3 trace 100% `mac64` across `[t_min, far_field_t_max]` (Tier 2 Far Field 256 m ~ 3 km+!).
    let far_field_t_max = (far_bounds.scene_max_axis * 1.35).clamp(256.0, 3500.0);
    let ray_t_max = [
        (4.5 * scale).max(3.5),
        (7.0 * scale).max(5.0),
        (64.0 * scale).max(24.0),
        far_field_t_max,
    ];

    WrcClipmapFrame {
        clip_bounds,
        clip_origin,
        ray_t_min,
        ray_t_max,
        far_field_t_max,
    }
}

/// Upper cap on Surfel Cascade C3 & Far World RC extent (384 m -> max 12 m C3 voxel, 24 m Far RC probe).
/// Prevents huge multi-kilometer worlds from turning C3/Far RC into 96m+ blurry mush while keeping
/// all small/medium scenes (<= 331 m) 100% world-locked at `scene_center`.
pub const MAX_SURFEL_C3_SIZE: f32 = 384.0;

/// Cached full-scene spatial bounds for world-locked Far Surfel Cascade C3 and Far World RC.
/// Recomputed only when `scene_bounds_min` / `scene_bounds_max` actually change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CachedSceneFarBounds {
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub scene_center: Vec3,
    pub scene_max_axis: f32,
    pub scene_radius: f32,
    pub c3_size: f32,
    pub c3_is_capped: bool,
    pub c3_bounds: [f32; 4],
    pub far_rc_bounds: [f32; 4],
}

impl Default for CachedSceneFarBounds {
    fn default() -> Self {
        Self::from_aabb([-6.0, -2.0, -6.0], [6.0, 6.0, 6.0])
    }
}

impl CachedSceneFarBounds {
    pub fn from_aabb(bounds_min: [f32; 3], bounds_max: [f32; 3]) -> Self {
        let bmin = Vec3::from(bounds_min);
        let bmax = Vec3::from(bounds_max);
        let scene_center = (bmin + bmax) * 0.5;
        let raw_extent = (bmax - bmin).max(Vec3::splat(4.0));
        let scene_max_axis = raw_extent.x.max(raw_extent.y).max(raw_extent.z);
        let scene_radius = (raw_extent.length() * 0.5).max(2.0);

        let c0_size = (scene_radius * 0.65).clamp(6.0, 12.0);
        let c1_size = (c0_size * 2.25).clamp(13.5, 28.0);
        let c2_size = (c1_size * 2.25).clamp(28.0, 64.0);
        // +16% margin so scene geometry stays inside [0.04, 0.96] UVW, capped at MAX_SURFEL_C3_SIZE (384 m)
        let raw_c3 = (scene_max_axis * 1.16).max(c2_size * 1.5).max(36.0);
        let c3_is_capped = raw_c3 > MAX_SURFEL_C3_SIZE;
        let c3_size = raw_c3.min(MAX_SURFEL_C3_SIZE);
        let c3_bounds = snap_surfel_cascade(scene_center, c3_size);
        let far_rc_bounds = snap_world_rc_bounds(scene_center, c3_size);

        Self {
            bounds_min,
            bounds_max,
            scene_center,
            scene_max_axis,
            scene_radius,
            c3_size,
            c3_is_capped,
            c3_bounds,
            far_rc_bounds,
        }
    }

    /// Resolve C3 Surfel Cascade and Far World RC bounds for the active camera.
    /// - Scenes fitting within `MAX_SURFEL_C3_SIZE` stay strictly world-locked on `scene_center`.
    /// - Larger worlds (`c3_is_capped`) smoothly anchor around the camera foreground focus snapped
    ///   to Far World RC cell steps (`c3_size / 16`), eliminating jitter while keeping 12m max voxels.
    pub fn resolved_c3_and_far_rc(&self, camera: &OrbitCamera) -> ([f32; 4], [f32; 4]) {
        if !self.c3_is_capped {
            return (self.c3_bounds, self.far_rc_bounds);
        }
        let bmin = Vec3::from(self.bounds_min);
        let bmax = Vec3::from(self.bounds_max);
        let focus = compute_cascade_focus(camera, self, self.c3_size).clamp(bmin, bmax);
        let far_rc_bounds = snap_world_rc_bounds(focus, self.c3_size);
        // Align C3 bounds identically to Far RC bounds so C3 voxel grid & Far RC probe grid stay locked
        (far_rc_bounds, far_rc_bounds)
    }
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth `[0, 1]` weight indicating a Perspective camera standing inside a large world
/// (`scene_max_axis > 64 m`). Returns `1.0` when `eye` is inside `[bounds - 16 m, bounds + 16 m]`
/// and smoothly glides to `0.0` across a 32 m exterior margin (`16 m .. 48 m`), preventing
/// discontinuous 100 m cascade teleports when orbiting across the scene boundary.
fn foreground_persp_weight(
    camera: &OrbitCamera,
    far_bounds: &CachedSceneFarBounds,
) -> f32 {
    if camera.projection != engine_core::camera::ProjectionMode::Perspective
        || far_bounds.scene_max_axis <= 64.0
    {
        return 0.0;
    }
    let eye = camera.eye_position();
    let bmin = Vec3::from(far_bounds.bounds_min);
    let bmax = Vec3::from(far_bounds.bounds_max);
    let dist_outside = (eye - eye.clamp(bmin, bmax)).length();
    1.0 - smoothstep_f32(16.0, 48.0, dist_outside)
}

/// Compute the world-space anchor focus for a GI cascade of width `cascade_size`.
/// Continuously equals `camera.target` whenever `camera.distance <= cascade_size * 0.45`,
/// for Orthographic cameras, for small/medium worlds (`<= 64 m`), or when orbiting outside
/// the world — with zero discontinuous step jumps across distance or boundary thresholds.
pub fn compute_cascade_focus(
    camera: &OrbitCamera,
    far_bounds: &CachedSceneFarBounds,
    cascade_size: f32,
) -> Vec3 {
    let bmin = Vec3::from(far_bounds.bounds_min);
    let bmax = Vec3::from(far_bounds.bounds_max);
    let target_clamped = camera.target.clamp(bmin, bmax);
    let fg_w = foreground_persp_weight(camera, far_bounds);
    if fg_w <= 1e-4 {
        return target_clamped;
    }
    let eye = camera.eye_position();
    let fwd = (camera.target - eye).normalize_or_zero();
    let lead = (cascade_size * 0.45).min(camera.distance);
    let fg_focus = (eye + fwd * lead).clamp(bmin, bmax);
    target_clamped.lerp(fg_focus, fg_w)
}

pub fn snap_world_rc_bounds(focus: Vec3, world_size: f32) -> [f32; 4] {
    let s1 = (world_size / (WRC_C1_DIM as f32)).max(1e-4);
    let snapped_center = Vec3::new(
        (focus.x / s1).round() * s1,
        (focus.y / s1).round() * s1,
        (focus.z / s1).round() * s1,
    );
    let min_corner = snapped_center - Vec3::splat(world_size * 0.5);
    [min_corner.x, min_corner.y, min_corner.z, world_size]
}

/// Compute Near World RC bounds with smooth foreground Perspective anchoring on large worlds.
pub fn compute_near_rc_bounds(
    camera: &OrbitCamera,
    far_bounds: &CachedSceneFarBounds,
    surfel_cascades: [[f32; 4]; 4],
) -> [f32; 4] {
    let bmin = Vec3::from(far_bounds.bounds_min);
    let bmax = Vec3::from(far_bounds.bounds_max);
    let is_large_persp =
        camera.projection == engine_core::camera::ProjectionMode::Perspective && far_bounds.scene_max_axis > 30.0;
    let fg_w = foreground_persp_weight(camera, far_bounds);
    let vista_w = fg_w * smoothstep_f32(20.0, 44.0, camera.distance);
    let base_size = if is_large_persp {
        (surfel_cascades[1][3] * 1.25).clamp(28.0, 36.0)
    } else {
        surfel_cascades[1][3].clamp(12.0, 28.0)
    };
    let fg_size = (surfel_cascades[1][3] * 1.70).clamp(36.0, 48.0);
    let wrc_world_size = base_size + (fg_size - base_size) * vista_w;
    let focus = if is_large_persp {
        let base_focus = camera.target.clamp(bmin, bmax);
        let eye = camera.eye_position();
        let fwd = (camera.target - eye).normalize_or_zero();
        let fwd_xz = Vec3::new(fwd.x, fwd.y * 0.35, fwd.z).normalize_or_zero();
        let orbit_focus = (base_focus + fwd_xz * (wrc_world_size * 0.20)).clamp(bmin, bmax);
        if vista_w > 1e-4 {
            let fg_focus = compute_cascade_focus(camera, far_bounds, wrc_world_size);
            orbit_focus.lerp(fg_focus, vista_w)
        } else {
            orbit_focus
        }
    } else {
        camera.target.clamp(bmin, bmax)
    };
    snap_world_rc_bounds(focus, wrc_world_size)
}

pub fn compute_world_rc_intervals(world_size: f32, surfel_cascades: [[f32; 4]; 4]) -> [f32; 4] {
    let s1 = (world_size / (WRC_C1_DIM as f32)).max(0.25);
    let v0 = (surfel_cascades[0][3] / (SURFEL_GRID_DIM as f32)).max(0.05);
    let c3_size = surfel_cascades[3][3].max(16.0);
    let t0 = (1.85 * s1).max(4.5 * v0);
    let t1 = (3.2 * t0).max(t0 + 3.0 * s1);
    let t2 = (3.2 * t1).max(t1 + 6.0 * s1);
    let t3 = (3.2 * t2).max(c3_size * 0.90);
    [t0, t1, t2, t3]
}

fn snap_surfel_cascade(focus: Vec3, world_size: f32) -> [f32; 4] {
    let vox = (world_size / (SURFEL_GRID_DIM as f32)).max(1e-4);
    let snapped_center = Vec3::new(
        (focus.x / vox).round() * vox,
        (focus.y / vox).round() * vox,
        (focus.z / vox).round() * vox,
    );
    let min_corner = snapped_center - Vec3::splat(world_size * 0.5);
    [min_corner.x, min_corner.y, min_corner.z, world_size]
}

impl Default for LightingUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Complete CPU-prepared frame lighting state ready to upload to GPU buffers.
pub struct PreparedFrameLighting {
    pub uniform: LightingUniform,
    pub gpu_lights: Vec<GpuLight>,
    pub gpu_area_lights: Vec<GpuAreaLight>,
    /// True when directional sun shadows are enabled (traced via Compute 8-Splat Cluster-BVH).
    pub dir_shadows_on: bool,
    /// True when at least one active Punctual or Area light casts MegaLights RT shadows.
    pub any_local_shadows_on: bool,
    /// Deterministic signature of active Punctual + Area light GPU payloads (for MegaLights static-frame reuse).
    pub local_light_sig: u64,
    /// True when at least one active Area Light has `visible_to_camera == true` (schedules `area_light_vis_pass`).
    pub has_visible_area_lights: bool,
}

#[inline]
fn stable_light_key(kind_tag: u32, pos: Vec3, dir: Vec3, radius: f32) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    kind_tag.hash(&mut h);
    ((pos.x * 100.0).round() as i32).hash(&mut h);
    ((pos.y * 100.0).round() as i32).hash(&mut h);
    ((pos.z * 100.0).round() as i32).hash(&mut h);
    ((dir.x * 100.0).round() as i32).hash(&mut h);
    ((dir.y * 100.0).round() as i32).hash(&mut h);
    ((dir.z * 100.0).round() as i32).hash(&mut h);
    ((radius * 20.0).round() as i32).hash(&mut h);
    h.finish()
}

/// Patch `vol_shadow_slot_id` (4 bits at `<< 12`) into `GpuLight::dir_type_flags[3]` for O(1) lookup in shaders.
#[inline]
pub fn set_gpu_light_vol_shadow_slot(light: &mut GpuLight, vol_slot: u32) {
    let bits = light.dir_type_flags[3].to_bits();
    let cleared = bits & !(0xFu32 << 12);
    let patched = cleared | ((vol_slot & 0xFu32) << 12);
    light.dir_type_flags[3] = f32::from_bits(patched);
}

/// Patch `vol_shadow_slot_id` (4 bits at `<< 12`) into `GpuAreaLight::normal_packed[3]` for O(1) lookup in shaders.
#[inline]
pub fn set_gpu_area_light_vol_shadow_slot(light: &mut GpuAreaLight, vol_slot: u32) {
    let bits = light.normal_packed[3].to_bits();
    let cleared = bits & !(0xFu32 << 12);
    let patched = cleared | ((vol_slot & 0xFu32) << 12);
    light.normal_packed[3] = f32::from_bits(patched);
}

/// Build all GPU lighting uniforms, Punctual lights, Area lights, and L2 SH sky coefficients.
pub fn prepare_frame_lighting(
    input: &SceneLightingInput,
    camera: &OrbitCamera,
    settings: &RenderSettings,
    total_splats: u32,
    frame_index: u64,
) -> PreparedFrameLighting {
    prepare_frame_lighting_full(input, camera, settings, total_splats, frame_index, 1280, 720, None)
}

/// Complete frame-lighting builder including resolved `LightTextureArray` layer indices (`uri -> 0..15`)
/// for LTC textured Area Lights and SpotLight Gobo cookies.
#[allow(clippy::too_many_arguments)]
pub fn prepare_frame_lighting_full(
    input: &SceneLightingInput,
    camera: &OrbitCamera,
    settings: &RenderSettings,
    total_splats: u32,
    frame_index: u64,
    viewport_w: u32,
    viewport_h: u32,
    light_tex_layers: Option<&std::collections::HashMap<String, u32>>,
) -> PreparedFrameLighting {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let sun_dir = settings.sun_direction();
    let sun_lin = Vec3::new(
        srgb_f32_to_linear_clamped(settings.sun_color_srgb[0]),
        srgb_f32_to_linear_clamped(settings.sun_color_srgb[1]),
        srgb_f32_to_linear_clamped(settings.sun_color_srgb[2]),
    );

    let far_bounds = CachedSceneFarBounds::from_aabb(input.scene_bounds_min, input.scene_bounds_max);
    let scene_center = far_bounds.scene_center;
    let scene_radius = far_bounds.scene_radius;
    // Keep CSM ortho cascade radii bounded so huge scenes retain crisp shadow texel density
    let csm_scene_radius = scene_radius.clamp(2.0, 48.0);

    // Surfel Radiance Volume bounds: slightly padded cube centered on the scene
    let surfel_half = (csm_scene_radius * 1.15).clamp(3.0, 32.0);
    let surfel_size = surfel_half * 2.0;
    let surfel_min = scene_center - Vec3::splat(surfel_half);

    // 4-Cascade Surfel Clipmap: C0-C2 camera-snapped (foreground-anchored on large Perspective vistas),
    // C3 world-locked full scene up to MAX_SURFEL_C3_SIZE (384 m), or coarse-snapped on larger worlds.
    let c0_size = (scene_radius * 0.65).clamp(6.0, 12.0);
    let c1_size = (c0_size * 2.25).clamp(13.5, 28.0);
    let c2_size = (c1_size * 2.25).clamp(28.0, 64.0);
    let f0 = compute_cascade_focus(camera, &far_bounds, c0_size);
    let f1 = compute_cascade_focus(camera, &far_bounds, c1_size);
    let f2 = compute_cascade_focus(camera, &far_bounds, c2_size);
    let (c3_bounds, _far_rc) = far_bounds.resolved_c3_and_far_rc(camera);
    let surfel_cascades = [
        snap_surfel_cascade(f0, c0_size),
        snap_surfel_cascade(f1, c1_size),
        snap_surfel_cascade(f2, c2_size),
        c3_bounds,
    ];

    let dir_shadows_on = settings.lighting.shadows_enabled
        && input.sun_cast_shadows
        && settings.sun_intensity > 1e-4
        && total_splats > 0;
    let local_shadows_on = settings.lighting.shadows_enabled && total_splats > 0;

    // Extract camera frustum for CPU light importance sorting (off-frustum lights still feed Surfel GI)
    let cam_u = camera.build_uniform(viewport_w.max(1), viewport_h.max(1), 0.0);
    let cam_vp = Mat4::from_cols_array_2d(&cam_u.view_proj);
    let frustum = CameraFrustum::from_view_proj(cam_vp);
    let cam_eye = camera.eye_position();

    let mut punctual_candidates: Vec<(&SceneLocalLight, f32, u64)> =
        Vec::with_capacity(input.local_lights.len());
    let mut promoted_areas: Vec<SceneAreaLight> = Vec::new();

    for light in &input.local_lights {
        if light.intensity <= 0.0 || light.radius <= 0.01 {
            continue;
        }
        if light.kind == LocalLightKind::Rect {
            let normal = {
                let d = Vec3::from(light.direction).normalize_or_zero();
                if d.length_squared() > 1e-4 { d } else { Vec3::NEG_Y }
            };
            let up_h = if normal.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
            let right = up_h.cross(normal).normalize_or_zero();
            let up = right.cross(normal).normalize_or_zero();
            promoted_areas.push(SceneAreaLight {
                shape: AreaLightShape::Rect,
                position: light.position,
                normal: normal.to_array(),
                right: right.to_array(),
                up: up.to_array(),
                color_srgb: light.color_srgb,
                intensity: light.intensity,
                radius: light.radius,
                width: light.rect_width.max(0.05),
                height: light.rect_height.max(0.05),
                tube_radius: 0.08,
                barn_door_angle_deg: 88.0,
                barn_door_length: 0.0,
                two_sided: false,
                cast_shadows: light.cast_shadows,
                shadow_mode: AreaLightShadowMode::Auto,
                voxel_shadow_strength: 0.85,
                stable_id: light.stable_id,
                ..Default::default()
            });
            continue;
        }
        let pos = Vec3::from(light.position);
        let dir = Vec3::from(light.direction).normalize_or_zero();
        let dir = if dir.length_squared() > 1e-4 { dir } else { Vec3::NEG_Y };
        let radius = light.radius.max(0.05);
        let l_key = stable_light_key(light.kind as u32, pos, dir, radius);
        let in_frustum = frustum.intersects_sphere(pos, radius);
        let lum = (0.2126 * light.color_srgb[0]
            + 0.7152 * light.color_srgb[1]
            + 0.0722 * light.color_srgb[2])
            * light.intensity;
        let dist = (pos - cam_eye).length().max(0.5);
        let mut score = (lum * radius) / dist;
        if in_frustum {
            score += 1e4;
        }
        if light.cast_shadows && in_frustum {
            score += 5e3;
        }
        punctual_candidates.push((light, score, l_key));
    }
    punctual_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
    punctual_candidates.truncate(MAX_LOCAL_LIGHTS);

    let mut area_candidates: Vec<(&SceneAreaLight, f32, u64)> =
        Vec::with_capacity(input.area_lights.len() + promoted_areas.len());
    for al in input.area_lights.iter().chain(promoted_areas.iter()) {
        if al.intensity <= 0.0 || al.radius <= 0.01 {
            continue;
        }
        let pos = Vec3::from(al.position);
        let normal = {
            let d = Vec3::from(al.normal).normalize_or_zero();
            if d.length_squared() > 1e-4 { d } else { Vec3::NEG_Y }
        };
        let radius = al.radius.max(0.05);
        let half_ext = (al.width * 0.5).hypot(al.height * 0.5).max(al.tube_radius);
        let bound_r = radius + half_ext;
        let l_key = stable_light_key(10 + al.shape as u32, pos, normal, radius);
        let in_frustum = frustum.intersects_sphere(pos, bound_r);
        let lum = (0.2126 * al.color_srgb[0]
            + 0.7152 * al.color_srgb[1]
            + 0.0722 * al.color_srgb[2])
            * al.intensity;
        let dist = (pos - cam_eye).length().max(0.5);
        let mut score = (lum * bound_r) / dist;
        if in_frustum {
            score += 1e4;
        }
        if al.cast_shadows && in_frustum {
            score += 5e3;
        }
        area_candidates.push((al, score, l_key));
    }
    area_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
    area_candidates.truncate(MAX_AREA_LIGHTS);

    let mut any_local_shadows_on = false;

    // 1. Pack Punctual Lights (Point / Spot) — MegaLights unified BVH RT shadows (NO shadow atlas slots!)
    let mut gpu_lights_with_group: Vec<(u8, GpuLight)> =
        Vec::with_capacity(punctual_candidates.len());

    for (light, _score, _l_key) in punctual_candidates {
        let pos = Vec3::from(light.position);
        let dir = Vec3::from(light.direction).normalize_or_zero();
        let dir = if dir.length_squared() > 1e-4 { dir } else { Vec3::NEG_Y };
        let radius = light.radius.max(0.05);
        let col_lin = Vec3::new(
            srgb_f32_to_linear_clamped(light.color_srgb[0]),
            srgb_f32_to_linear_clamped(light.color_srgb[1]),
            srgb_f32_to_linear_clamped(light.color_srgb[2]),
        ) * light.intensity.max(0.0);

        let outer_rad = light.outer_cone_deg.clamp(2.0, 89.0).to_radians();
        let inner_rad = light
            .inner_cone_deg
            .clamp(1.0, light.outer_cone_deg.max(2.0) - 0.5)
            .to_radians();
        let cos_outer = outer_rad.cos();
        let cos_inner = inner_rad.cos();
        let inv_cos_diff = 1.0 / (cos_inner - cos_outer).max(1e-4);

        let cast_shadow = local_shadows_on && light.cast_shadows;
        if cast_shadow {
            any_local_shadows_on = true;
        }
        let shadow_flag_bits: u32 = if cast_shadow { 1 } else { 0 };
        let flags: u32 = if light.source_radius > 0.001 { 1 } else { 0 };
        let cookie_slot: u32 = if light.kind == LocalLightKind::Spot {
            let trimmed = light.cookie_uri.trim();
            if trimmed.is_empty() {
                31
            } else {
                light_tex_layers
                    .and_then(|m| m.get(trimmed).copied())
                    .filter(|&layer| layer < 16)
                    .unwrap_or(31)
            }
        } else {
            31
        };
        let cookie_rot_q8: u32 = ((light.cookie_rotation_deg.rem_euclid(360.0) / 360.0) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u32;

        let packed_bits = ((light.kind as u32) & 0xF)
            | ((shadow_flag_bits & 0xFF) << 4)
            | (0xFu32 << 12) // vol_shadow_slot = 0xF (none; patched in pipeline.rs if volume shadow exists)
            | ((flags & 0x3) << 16)
            | ((cookie_slot & 0x1F) << 18)
            | ((cookie_rot_q8 & 0xFF) << 23);

        let group_key = ((light.kind as u8) << 1) | u8::from(cast_shadow);
        gpu_lights_with_group.push((
            group_key,
            GpuLight {
                pos_inv_radius: [pos.x, pos.y, pos.z, 1.0 / radius],
                color_intensity: [col_lin.x, col_lin.y, col_lin.z, light.source_radius.max(0.0)],
                dir_type_flags: [dir.x, dir.y, dir.z, f32::from_bits(packed_bits)],
                spot_params: [
                    cos_outer,
                    inv_cos_diff,
                    light.falloff_exponent.max(0.25),
                    if light.use_inverse_squared { 1.0 } else { 0.0 },
                ],
            },
        ));
    }

    gpu_lights_with_group.sort_by_key(|(g, _)| *g);
    let mut gpu_lights: Vec<GpuLight> = gpu_lights_with_group.into_iter().map(|(_, l)| l).collect();

    let local_light_count = gpu_lights.len() as u32;
    let sun_strength = settings.sun_intensity.max(0.0);
    gpu_lights.push(GpuLight {
        pos_inv_radius: [0.0, 0.0, 0.0, 0.0],
        color_intensity: [
            sun_lin.x * sun_strength * std::f32::consts::PI,
            sun_lin.y * sun_strength * std::f32::consts::PI,
            sun_lin.z * sun_strength * std::f32::consts::PI,
            sun_strength,
        ],
        dir_type_flags: [
            sun_dir.x,
            sun_dir.y,
            sun_dir.z,
            f32::from_bits(3u32 | (0xFu32 << 12) | (31u32 << 18)),
        ],
        spot_params: [0.0; 4],
    });

    // 2. Pack Area Lights (Rect / Disk / Tube) — unified MegaLights BVH RT shadows
    let mut gpu_area_lights_with_group: Vec<((u8, u8), GpuAreaLight)> =
        Vec::with_capacity(area_candidates.len().max(1));
    let mut has_visible_area_lights = false;
    for (al, _score, _l_key) in area_candidates {
        let pos = Vec3::from(al.position);
        let normal = {
            let d = Vec3::from(al.normal).normalize_or_zero();
            if d.length_squared() > 1e-4 { d } else { Vec3::NEG_Y }
        };
        let mut right = Vec3::from(al.right);
        right = right - normal * right.dot(normal);
        if right.length_squared() < 1e-6 {
            let up_h = if normal.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
            right = up_h.cross(normal);
        }
        let right = right.normalize_or_zero();
        let mut up = right.cross(normal).normalize_or_zero();
        let hinted_up = Vec3::from(al.up);
        if hinted_up.length_squared() > 1e-4 && up.dot(hinted_up) < 0.0 {
            up = -up;
        }

        let radius = al.radius.max(0.05);
        let half_w = (al.width * 0.5).max(0.025);
        let half_h = (al.height * 0.5).max(0.025);
        let tube_r = al.tube_radius.clamp(0.01, 4.0);
        let barn_angle = al.barn_door_angle_deg.clamp(10.0, 88.0);
        let cos_barn = barn_angle.to_radians().cos();
        let barn_len = al.barn_door_length.max(0.0);
        let has_barn = barn_len > 1e-3 && barn_angle < 87.5 && al.shape != AreaLightShape::Tube;
        let emitter_size = match al.shape {
            AreaLightShape::Rect | AreaLightShape::Disk => (half_w * half_h).sqrt().clamp(0.05, 6.0),
            AreaLightShape::Tube => tube_r.max(half_w * 0.25).clamp(0.05, 4.0),
        };

        let col_lin = Vec3::new(
            srgb_f32_to_linear_clamped(al.color_srgb[0]),
            srgb_f32_to_linear_clamped(al.color_srgb[1]),
            srgb_f32_to_linear_clamped(al.color_srgb[2]),
        ) * al.intensity.max(0.0);

        let cast_shadow = local_shadows_on
            && match al.shadow_mode {
                AreaLightShadowMode::None => false,
                AreaLightShadowMode::AtlasPcss | AreaLightShadowMode::VoxelCone => true,
                AreaLightShadowMode::Auto => al.cast_shadows,
            };
        if cast_shadow {
            any_local_shadows_on = true;
        }
        let shadow_flag_bits: u32 = if cast_shadow { 1 } else { 0 };

        let tex_slot: u32 = {
            let trimmed = al.texture_uri.trim();
            if trimmed.is_empty() {
                31
            } else {
                light_tex_layers
                    .and_then(|m| m.get(trimmed).copied())
                    .filter(|&layer| layer < 16)
                    .unwrap_or(31)
            }
        };
        let has_texture = tex_slot < 16;
        if al.visible_to_camera {
            has_visible_area_lights = true;
        }

        let mut flags: u32 = 0;
        if al.two_sided {
            flags |= 1;
        }
        if has_barn {
            flags |= 4;
        }
        if al.visible_to_camera {
            flags |= 8;
        }
        if has_texture {
            flags |= 16;
        }

        let packed_bits = ((al.shape as u32) & 0xF)
            | ((shadow_flag_bits & 0xFF) << 4)
            | (0xFu32 << 12) // vol_shadow_slot = 0xF (none)
            | ((flags & 0xFF) << 16)
            | ((tex_slot & 0x1F) << 24);

        let uv_sx = if al.texture_uv_scale[0].abs() > 1e-4 { al.texture_uv_scale[0] } else { 1.0 };
        let uv_sy = if al.texture_uv_scale[1].abs() > 1e-4 { al.texture_uv_scale[1] } else { 1.0 };
        let group_key = (al.shape as u8, u8::from(cast_shadow));

        gpu_area_lights_with_group.push((
            group_key,
            GpuAreaLight {
                pos_inv_radius: [pos.x, pos.y, pos.z, 1.0 / radius],
                color_intensity: [
                    col_lin.x,
                    col_lin.y,
                    col_lin.z,
                    al.voxel_shadow_strength.clamp(0.0, 1.0),
                ],
                normal_packed: [normal.x, normal.y, normal.z, f32::from_bits(packed_bits)],
                right_half_w: [right.x, right.y, right.z, half_w],
                up_half_h: [up.x, up.y, up.z, half_h],
                area_params: [tube_r, cos_barn, barn_len, emitter_size],
                vis_tex_params: [
                    al.camera_visibility_scale.clamp(0.0, 100.0),
                    al.softbox_vignette.clamp(0.0, 1.0),
                    uv_sx,
                    uv_sy,
                ],
            },
        ));
    }

    gpu_area_lights_with_group.sort_by_key(|(g, _)| *g);
    let mut gpu_area_lights: Vec<GpuAreaLight> =
        gpu_area_lights_with_group.into_iter().map(|(_, l)| l).collect();

    let area_light_count = gpu_area_lights.len() as u32;
    if gpu_area_lights.is_empty() {
        gpu_area_lights.push(GpuAreaLight::default());
    }

    let eff_sky_intensity = if input.sky.enabled {
        (input.sky.intensity * settings.lighting.sky_intensity).clamp(0.0, 6.0)
    } else {
        0.0
    };
    let mut scaled_sky = input.sky.clone();
    scaled_sky.intensity = eff_sky_intensity;
    let sky_sh = compute_sky_l2_sh(&scaled_sky, sun_dir, sun_lin);
    let zenith_lin = [
        srgb_f32_to_linear_clamped(input.sky.zenith_srgb[0]),
        srgb_f32_to_linear_clamped(input.sky.zenith_srgb[1]),
        srgb_f32_to_linear_clamped(input.sky.zenith_srgb[2]),
        eff_sky_intensity,
    ];
    let horizon_lin = [
        srgb_f32_to_linear_clamped(input.sky.horizon_srgb[0]),
        srgb_f32_to_linear_clamped(input.sky.horizon_srgb[1]),
        srgb_f32_to_linear_clamped(input.sky.horizon_srgb[2]),
        if input.sky.procedural_atmosphere { 1.0 } else { 0.0 },
    ];
    let ground_lin = [
        srgb_f32_to_linear_clamped(input.sky.ground_srgb[0]),
        srgb_f32_to_linear_clamped(input.sky.ground_srgb[1]),
        srgb_f32_to_linear_clamped(input.sky.ground_srgb[2]),
        frame_index as f32,
    ];

    let shadow_tint_lin = [
        srgb_f32_to_linear_clamped(settings.lighting.shadow_tint[0]),
        srgb_f32_to_linear_clamped(settings.lighting.shadow_tint[1]),
        srgb_f32_to_linear_clamped(settings.lighting.shadow_tint[2]),
        settings.lighting.voxel_soft_shadow_strength.clamp(0.0, 1.0),
    ];

    let (debug_flags, debug_params) = settings.debug_config.to_uniform_pair();

    let pcss_light_size = input
        .pcss_light_size
        .unwrap_or(settings.lighting.pcss_light_size)
        .clamp(0.0, 2.0);
    let eff_shadow_bias = if (input.sun_shadow_bias - 0.0025).abs() > 1e-6 {
        input.sun_shadow_bias
    } else {
        settings.lighting.shadow_bias
    }
    .clamp(0.0, 5.0);
    let eff_normal_bias = if (input.sun_normal_bias - 0.045).abs() > 1e-6 {
        input.sun_normal_bias
    } else {
        settings.lighting.shadow_normal_bias
    }
    .clamp(0.0, 10.0);
    let pcss_min_tx = settings.lighting.pcss_min_penumbra_texels.clamp(0.25, 32.0);
    let pcss_max_tx = settings
        .lighting
        .pcss_max_penumbra_texels
        .clamp(pcss_min_tx, 48.0);
    let cookie_strength = input.dir_cookie_strength.clamp(0.0, 1.0);
    let cookie_enabled =
        !input.dir_cookie_uri.trim().is_empty() && cookie_strength > 1e-4;

    // Build orthonormal basis perpendicular to `sun_dir` for world-space light cookie projection.
    let up_hint = if sun_dir.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
    let base_right = up_hint.cross(sun_dir).normalize_or_zero();
    let base_up = sun_dir.cross(base_right).normalize_or_zero();
    let rot_rad = input.dir_cookie_rotation_deg.to_radians();
    let (sr, cr) = rot_rad.sin_cos();
    let cookie_right = (base_right * cr + base_up * sr).normalize_or_zero();
    let cookie_up = (-base_right * sr + base_up * cr).normalize_or_zero();
    let cookie_scale_x = input.dir_cookie_scale[0].clamp(-16.0, 16.0);
    let cookie_scale_y = input.dir_cookie_scale[1].clamp(-16.0, 16.0);
    let scroll_u = (input.dir_cookie_scroll[0] * input.sim_time).fract();
    let scroll_v = (input.dir_cookie_scroll[1] * input.sim_time).fract();

    let any_shadows_on = dir_shadows_on || any_local_shadows_on;
    let shadow_enable_bits = (if any_shadows_on { 1u32 } else { 0u32 })
        | (if dir_shadows_on { 2u32 } else { 0u32 });
    let uniform = LightingUniform {
        dir_shadow_vp: [Mat4::IDENTITY.to_cols_array_2d(), Mat4::IDENTITY.to_cols_array_2d()],
        // Filled by pipeline.rs with [bvh_node_count, dir_q_off_x, dir_q_off_y, max_trace_dist]
        dir_shadow_splits: [0.0, 0.0, 0.0, 64.0],
        shadow_params: [
            eff_shadow_bias,
            eff_normal_bias,
            settings.lighting.shadow_alpha_cutoff.clamp(0.02, 0.99),
            0.0,
        ],
        shadow_flags: [
            shadow_enable_bits,
            settings.lighting.shadow_filter as u32,
            0,
            area_light_count,
        ],
        shadow_tint_voxel: shadow_tint_lin,
        ao_gi_params: [
            settings.lighting.ao_radius.clamp(0.1, 4.0),
            settings.lighting.ao_intensity.clamp(0.0, 2.0),
            settings.lighting.ao_min_floor.clamp(0.05, 0.9),
            settings.lighting.gi_bounce_saturation.clamp(0.0, 2.5),
        ],
        gi_weights: [
            settings.lighting.surfel_gi_intensity.clamp(0.0, 3.0),
            0.0, // Filled by pipeline.rs with env_hdri_active_intensity when HDRI PMREM is active
            settings.lighting.ssr_intensity.clamp(0.0, 2.0),
            settings.lighting.sky_intensity.clamp(0.0, 3.0),
        ],
        gi_flags: [
            if settings.lighting.ao_enabled && settings.debug_config.show_flags.hybrid_ao {
                1
            } else {
                0
            },
            settings.lighting.gi_tier as u32,
            local_light_count,
            if settings.lighting.rt_glossy_reflections {
                let max_r_q = (settings.lighting.rt_glossy_max_roughness.clamp(0.05, 0.75) * 255.0)
                    .round()
                    .clamp(1.0, 255.0) as u32;
                2 | ((max_r_q & 0xFF) << 8)
            } else {
                0
            },
        ],
        cluster_dims: [CLUSTER_X, CLUSTER_Y, CLUSTER_Z, MAX_LIGHTS_PER_CLUSTER],
        surfel_bounds: [surfel_min.x, surfel_min.y, surfel_min.z, surfel_size],
        sky_sh,
        sky_zenith: zenith_lin,
        sky_horizon: horizon_lin,
        sky_ground: ground_lin,
        debug_flags,
        debug_params,
        pcss_params: [
            pcss_light_size,
            pcss_min_tx,
            pcss_max_tx,
            if cookie_enabled { 1.0 } else { 0.0 },
        ],
        dir_cookie_right: [cookie_right.x, cookie_right.y, cookie_right.z, cookie_scale_x],
        dir_cookie_up: [cookie_up.x, cookie_up.y, cookie_up.z, cookie_scale_y],
        dir_cookie_offset: [scroll_u, scroll_v, cookie_strength, input.sim_time],
        // Filled by pipeline.rs with [ml_q_off_x, ml_q_off_y, 0.0, 0.0]
        dir_shadow_depth_scale: [0.0, 0.0, 0.0, 0.0],
        surfel_cascades,
        surfel_prev_cascades: surfel_cascades,
        surfel_meta: [
            (total_splats / 262_144).max(1),
            if frame_index == 0 { 1 } else { 0 },
            0b1111,
            0,
        ],
        rc_gi_params: [
            settings.lighting.ssr_max_roughness.clamp(0.05, 0.75),
            settings.lighting.gi_diffuse_color_boost.clamp(0.5, 2.0),
            settings.lighting.specular_aa_strength.clamp(0.0, 2.0),
            settings.lighting.env_hdri_rotation_deg.to_radians(),
        ],
    };

    let mut local_hasher = DefaultHasher::new();
    local_light_count.hash(&mut local_hasher);
    area_light_count.hash(&mut local_hasher);
    shadow_enable_bits.hash(&mut local_hasher);
    (settings.lighting.shadow_filter as u32).hash(&mut local_hasher);
    bytemuck::cast_slice::<GpuLight, u8>(&gpu_lights[..local_light_count as usize]).hash(&mut local_hasher);
    bytemuck::cast_slice::<GpuAreaLight, u8>(&gpu_area_lights[..area_light_count as usize]).hash(&mut local_hasher);
    let local_light_sig = local_hasher.finish();

    PreparedFrameLighting {
        uniform,
        gpu_lights,
        gpu_area_lights,
        dir_shadows_on,
        any_local_shadows_on,
        local_light_sig,
        has_visible_area_lights,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_lighting_structs_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<GpuLight>(), 64);
        assert_eq!(std::mem::size_of::<GpuAreaLight>(), 112);
        assert_eq!(std::mem::size_of::<LightingUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<WorldRcUniform>(), 272);
        assert_eq!(std::mem::size_of::<WrcDirectLightsUniform>(), 2832);
        assert_eq!(std::mem::size_of::<WrcDirectLightsUniform>() % 16, 0);
    }

    #[test]
    fn megalights_local_and_area_packing_preserves_shadow_flags_and_shape_order() {
        let mut input = SceneLightingInput::default();
        input.local_lights.push(SceneLocalLight {
            kind: LocalLightKind::Spot,
            position: [0.0, 3.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            radius: 10.0,
            intensity: 8.0,
            cast_shadows: true,
            ..Default::default()
        });
        for i in 0..6 {
            let shape = match i % 3 {
                0 => AreaLightShape::Tube,
                1 => AreaLightShape::Disk,
                _ => AreaLightShape::Rect,
            };
            input.area_lights.push(SceneAreaLight {
                shape,
                position: [i as f32 * 0.5 - 1.5, 2.5, 0.0],
                normal: [0.0, -1.0, 0.0],
                intensity: 5.0 + (i as f32),
                radius: 8.0,
                cast_shadows: i % 2 == 0,
                shadow_mode: AreaLightShadowMode::Auto,
                ..Default::default()
            });
        }
        let settings = RenderSettings::default();
        let cam = OrbitCamera::new_isometric();
        let prep = prepare_frame_lighting(&input, &cam, &settings, 10_000, 0);
        assert!(prep.any_local_shadows_on);
        assert_eq!(prep.uniform.gi_flags[2], 1);
        assert_eq!(prep.uniform.shadow_flags[3], 6);
        let shapes: Vec<u32> = prep
            .gpu_area_lights
            .iter()
            .map(|al| al.normal_packed[3].to_bits() & 0xF)
            .collect();
        assert!(shapes.windows(2).all(|w| w[0] <= w[1]));
        let shadow_casting_areas = prep
            .gpu_area_lights
            .iter()
            .filter(|al| ((al.normal_packed[3].to_bits() >> 4) & 0xFF) != 0)
            .count();
        assert_eq!(shadow_casting_areas, 3);
    }

    #[test]
    fn dir_shadows_flag_tracks_settings_and_sun_cast() {
        let mut input = SceneLightingInput::default();
        let cam = OrbitCamera::new_isometric();
        let mut settings = RenderSettings::default();
        settings.lighting.shadows_enabled = true;
        input.sun_cast_shadows = true;
        let prep_on = prepare_frame_lighting(&input, &cam, &settings, 512, 0);
        assert!(prep_on.dir_shadows_on);
        assert_eq!(prep_on.uniform.shadow_flags[0] & 3, 3);

        input.sun_cast_shadows = false;
        let prep_off = prepare_frame_lighting(&input, &cam, &settings, 512, 0);
        assert!(!prep_off.dir_shadows_on);
        assert_eq!(prep_off.uniform.shadow_flags[0] & 2, 0);

        input.sun_cast_shadows = true;
        settings.sun_intensity = 0.0;
        let prep_zero_sun = prepare_frame_lighting(&input, &cam, &settings, 512, 0);
        assert!(!prep_zero_sun.dir_shadows_on);
        assert_eq!(prep_zero_sun.uniform.shadow_flags[0] & 2, 0);
    }

    #[test]
    fn large_world_c3_is_capped_and_persp_camera_anchors_foreground() {
        // 1. Small/medium scene (60m): uncapped, world-locked at scene_center
        let small = CachedSceneFarBounds::from_aabb([-30.0, -2.0, -30.0], [30.0, 15.0, 30.0]);
        assert!(!small.c3_is_capped);
        assert!(small.c3_size < MAX_SURFEL_C3_SIZE);

        // 2. Huge scene (2400m): c3_size strictly capped at MAX_SURFEL_C3_SIZE (384 m)
        let huge = CachedSceneFarBounds::from_aabb([-1200.0, -500.0, -1200.0], [1200.0, 500.0, 1200.0]);
        assert!(huge.c3_is_capped);
        assert!((huge.c3_size - MAX_SURFEL_C3_SIZE).abs() < 1e-3);

        // 3. Perspective camera inside a 500m colony looking 112m ahead -> foreground anchored
        let mut input = SceneLightingInput::default();
        input.scene_bounds_min = [-250.0, -20.0, -250.0];
        input.scene_bounds_max = [250.0, 220.0, 250.0];
        let mut cam = OrbitCamera::new_isometric();
        cam.projection = engine_core::camera::ProjectionMode::Perspective;
        cam.target = Vec3::new(-2.0, 22.0, 56.0);
        cam.yaw = std::f32::consts::PI;
        cam.pitch = -0.04;
        cam.distance = 112.0;
        let settings = RenderSettings::default();
        let prep = prepare_frame_lighting(&input, &cam, &settings, 100_000, 0);
        let eye = cam.eye_position();
        let fwd = (cam.target - eye).normalize();
        let fg_10m = eye + fwd * 10.0;
        let fg_25m = eye + fwd * 25.0;

        let contains = |b: [f32; 4], p: Vec3| {
            p.x >= b[0]
                && p.y >= b[1]
                && p.z >= b[2]
                && p.x <= b[0] + b[3]
                && p.y <= b[1] + b[3]
                && p.z <= b[2] + b[3]
        };
        assert!(
            contains(prep.uniform.surfel_cascades[1], fg_10m),
            "C1 must cover 10m foreground in front of interior Perspective camera"
        );
        assert!(
            contains(prep.uniform.surfel_cascades[2], fg_25m),
            "C2 must cover 25m foreground in front of interior Perspective camera"
        );
        let far_b = CachedSceneFarBounds::from_aabb(input.scene_bounds_min, input.scene_bounds_max);
        let near_rc = compute_near_rc_bounds(&cam, &far_b, prep.uniform.surfel_cascades);
        assert!(
            contains(near_rc, fg_10m) && contains(near_rc, fg_25m),
            "Near World RC must cover 10m..25m foreground on large interior Perspective vista"
        );

        // 4. Exterior orbit camera outside the 500m world still anchors on camera.target
        let mut ext_cam = cam.clone();
        ext_cam.target = Vec3::ZERO;
        ext_cam.distance = 600.0;
        let ext_focus = compute_cascade_focus(&ext_cam, &far_b, 28.0);
        assert!(
            (ext_focus - Vec3::ZERO).length() < 1e-3,
            "Exterior orbit camera must keep anchoring on camera.target"
        );

        // 5. Continuity check: sweeping distance [5..120] in 0.5m steps and orbiting across the
        //    bounds boundary [bounds + 0..+64m] must never produce a discontinuous teleport cliff!
        let mut sweep_cam = cam.clone();
        sweep_cam.target = Vec3::new(0.0, 20.0, 0.0);
        for &csize in &[12.0f32, 28.0, 64.0] {
            sweep_cam.distance = 5.0;
            let mut prev = compute_cascade_focus(&sweep_cam, &far_b, csize);
            for step in 1..=230 {
                sweep_cam.distance = 5.0 + step as f32 * 0.5;
                let cur = compute_cascade_focus(&sweep_cam, &far_b, csize);
                let delta = (cur - prev).length();
                assert!(
                    delta <= 0.55,
                    "compute_cascade_focus(csize={csize}) jumped {delta:.2}m at distance={:.1}",
                    sweep_cam.distance
                );
                prev = cur;
            }
        }
        // Boundary exit sweep: target at z=120, distance=112 -> eye moves from z=-220 to z=-320
        let mut exit_cam = cam.clone();
        exit_cam.distance = 112.0;
        exit_cam.target = Vec3::new(0.0, 20.0, -108.0);
        let mut prev_exit = compute_cascade_focus(&exit_cam, &far_b, 28.0);
        for step in 1..=100 {
            exit_cam.target.z = -108.0 - step as f32;
            let cur = compute_cascade_focus(&exit_cam, &far_b, 28.0);
            let delta = (cur - prev_exit).length();
            assert!(
                delta < 6.0,
                "Exterior boundary transition must glide smoothly (jumped {delta:.2}m at step {step})"
            );
            prev_exit = cur;
        }
    }

    #[test]
    fn wrc_clipmap_levels_scale_and_roll_invariants() {
        assert_eq!(std::mem::size_of::<WorldRcUniform>(), 272);
        assert_eq!(std::mem::size_of::<WrcDirectLightsUniform>(), 2832);
        assert_eq!(std::mem::size_of::<WrcDirectLightsUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<WorldRcUniform>() % 16, 0);

        let mut cam = OrbitCamera::new_isometric();
        cam.projection = engine_core::camera::ProjectionMode::Perspective;
        cam.target = Vec3::new(10.0, 2.0, -5.0);
        cam.distance = 8.0;

        // 1. Large world (>= 24m): exact C0=24m, C1=64m, C2=160m, C3=400m + Tier 2 Far Field
        let large_fb = CachedSceneFarBounds::from_aabb([-1300.0, -50.0, -1300.0], [1300.0, 250.0, 1300.0]);
        let large = compute_wrc_clipmap_levels(&cam, &large_fb);
        assert!((large.clip_bounds[0][3] - 24.0).abs() < 1e-4);
        assert!((large.clip_bounds[1][3] - 64.0).abs() < 1e-4);
        assert!((large.clip_bounds[2][3] - 160.0).abs() < 1e-4);
        assert!((large.clip_bounds[3][3] - 400.0).abs() < 1e-4);
        assert!(large.far_field_t_max >= 2600.0);
        assert!(large.ray_t_min[0] >= 1.0 && large.ray_t_min[0] <= 1.2);

        // 2. Small scene (<= 8m): smoothly scaled to 1/3 (C0=8m, s0=0.125m) for razor-sharp thin walls
        let small_fb = CachedSceneFarBounds::from_aabb([-3.0, -1.0, -2.5], [3.5, 2.0, 2.5]);
        let small = compute_wrc_clipmap_levels(&cam, &small_fb);
        assert!((small.clip_bounds[0][3] - 8.0).abs() < 1e-3);
        assert!((small.clip_bounds[1][3] - (64.0 / 3.0)).abs() < 1e-2);
        assert!(small.ray_t_min[0] <= 0.40);

        // 3. Rolling camera motion preserves exact cell spacing and snaps clip_bounds == clip_origin * s_c
        cam.target = Vec3::new(37.25, 4.1, -18.7);
        let rolled = compute_wrc_clipmap_levels(&cam, &large_fb);
        for c in 0..4usize {
            assert!((rolled.clip_bounds[c][3] - large.clip_bounds[c][3]).abs() < 1e-6);
            let s_c = rolled.clip_bounds[c][3] / (WRC_CLIPMAP_DIM as f32);
            for axis in 0..3usize {
                let expected = rolled.clip_origin[c][axis] as f32 * s_c;
                assert!((rolled.clip_bounds[c][axis] - expected).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn compute_emissive_gi_signature_ignores_non_emissive_dynamic_motion() {
        let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() else {
            return;
        };
        let mut pool = engine_gpu::splat_pool::GpuSplatPool::new(&gpu.device, 4);
        let splat = engine_splat::types::SplatGpu::new(
            Vec3::ZERO,
            1.0,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            [200, 200, 200],
            0,
            0,
            engine_splat::types::FootprintShape::SoftGaussian,
            0,
            Vec3::Y,
            engine_splat::types::AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        pool.upload_rest(&gpu.device, &gpu.queue, &[splat; 4]);
        let mut mat_plain = engine_splat::types::MaterialGpu::default();
        mat_plain.emissive_sss = [0.0; 4];
        let mut mat_glow = engine_splat::types::MaterialGpu::default();
        mat_glow.emissive_sss = [2.5, 1.2, 0.4, 0.0];
        pool.upload_materials(&gpu.device, &gpu.queue, &[mat_plain, mat_glow]);

        // Zero emissive instances active -> fast-path signature must be 0 and immune to dynamic_shadow_ver
        let inst_char = engine_splat::types::GpuInstance::from_transform(1, glam::Mat4::IDENTITY, true)
            .with_material_id(0, false);
        pool.upload_instances(&gpu.device, &gpu.queue, &[inst_char]);
        let s0 = compute_emissive_gi_signature(&pool, true);
        assert_eq!(s0.upload_sig, 0);
        assert_eq!(s0.shock_sig, 0);

        pool.mark_instance_dynamic_dirty(0);
        let s1 = compute_emissive_gi_signature(&pool, true);
        assert_eq!(s0, s1, "non-emissive dynamic motion must not alter emissive signature");

        // Now add a static emissive instance (idx 0) and a non-emissive dynamic character (idx 1)
        let inst_em = engine_splat::types::GpuInstance::from_transform(1, glam::Mat4::IDENTITY, true)
            .with_material_id(1, false);
        let inst_dyn_char = engine_splat::types::GpuInstance::from_transform(2, glam::Mat4::IDENTITY, true)
            .with_material_id(0, false)
            .with_no_gi(true);
        pool.upload_instances(&gpu.device, &gpu.queue, &[inst_em, inst_dyn_char]);
        let se0 = compute_emissive_gi_signature(&pool, true);
        assert_ne!(se0.upload_sig, 0);
        assert_ne!(se0.shock_sig, 0);
        pool.mark_instance_dynamic_dirty(1);
        let se1 = compute_emissive_gi_signature(&pool, true);
        assert_eq!(se0, se1, "non-emissive character motion must not alter static emissive signature");
    }
}
