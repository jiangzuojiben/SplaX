use bytemuck::{Pod, Zeroable};
use engine_core::camera::OrbitCamera;
use engine_core::lighting::{
    AreaLightShadowMode, AreaLightShape, LocalLightKind, MAX_AREA_LIGHTS, MAX_LOCAL_LIGHTS,
    MAX_LOCAL_SHADOW_SLOTS, SceneAreaLight, SceneLightingInput, SceneLocalLight, compute_sky_l2_sh,
    srgb_f32_to_linear_clamped,
};
use engine_core::render_settings::RenderSettings;
use glam::{Mat4, Vec3};

pub use crate::shadow_atlas::{
    AtlasTileRect, BuddyShadowAtlas, CameraFrustum, LocalShadowTileCache, SHADOW_ATLAS_COLS,
    SHADOW_ATLAS_SIZE, SHADOW_ATLAS_TILE, build_area_light_shadow_frustum,
    select_shadow_tile_resolution,
};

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

/// 96-byte GPU shadow atlas slot descriptor (Spot/Area = 1 slot, Point = 6 consecutive cube-face slots).
/// A culled cube face stores `atlas_uv_rect = [0, 0, 0, 0]` (`u_size == 0` => unshadowed).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ShadowSlotGpu {
    pub view_proj: [[f32; 4]; 4],
    /// `[u_min, v_min, u_size, v_size]` in normalized `[0, 1]` atlas UV coordinates.
    pub atlas_uv_rect: [f32; 4],
    /// `[near, far, emitter_size, tile_res_px]` for linear depth reconstruction & size-aware PCSS.
    pub depth_pcss_params: [f32; 4],
}

/// Per-shadow-pass uniform pushed for each directional cascade or local shadow atlas tile.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ShadowPassUniform {
    pub light_vp: [[f32; 4]; 4],
    pub light_view: [[f32; 4]; 4],
    /// `[is_ortho, alpha_cutoff, splat_scale, viewport_px]`
    pub params: [f32; 4],
    /// `[fx_or_sx, fy_or_sy, near, far]`
    pub proj_focal: [f32; 4],
    /// `[total_splats, footprint_override, 0, 0]`
    pub counts: [u32; 4],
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
    /// `[surfel_gi_intensity, reserved_unused, ssr_intensity, sky_intensity]`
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
    /// `[ssr_max_roughness, gi_diffuse_color_boost, 0.0, 0.0]`
    pub rc_gi_params: [f32; 4],
}

/// 112-byte uniform for Dual-Tier World-Space 3D Radiance Cascades (Near RC + Low-Frequency Full-Scene Far RC).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct WorldRcUniform {
    /// `[min_x, min_y, min_z, world_size]` of the Near World RC probe lattice.
    pub bounds: [f32; 4],
    /// Previous frame Near World RC bounds for `surfel_gi.wgsl` O(1) multi-bounce feedback.
    pub prev_bounds: [f32; 4],
    /// Strictly disjoint Near RC interval end distances `[t0_end, t1_end, t2_end, t3_end]`.
    pub intervals: [f32; 4],
    /// `[cascade_idx (0..3), probe_dim, oct_dim, prev_c1_sh_valid (0|1)]`
    pub cascade_meta: [u32; 4],
    /// `[render_w, render_h, max_c0_probes, flags (bit0=rc_active, bit1=far_rc_valid)]`
    pub screen_meta: [u32; 4],
    /// World-locked full-scene Far World RC bounds `[min_x, min_y, min_z, far_world_size]`.
    pub far_bounds: [f32; 4],
    /// `[z_slice_start, z_slice_count, far_reset_flag, far_probe_dim (16)]`
    pub far_meta: [u32; 4],
}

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
        // Uncapped full-scene coverage (+16% margin so all geometry stays strictly inside [0.04, 0.96] UVW)
        let c3_size = (scene_max_axis * 1.16).max(c2_size * 1.5).max(36.0);
        let c3_bounds = snap_surfel_cascade(scene_center, c3_size);
        let far_rc_bounds = snap_world_rc_bounds(scene_center, c3_size);

        Self {
            bounds_min,
            bounds_max,
            scene_center,
            scene_max_axis,
            scene_radius,
            c3_size,
            c3_bounds,
            far_rc_bounds,
        }
    }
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

/// Compute Near World RC bounds with gentle Perspective camera-forward bias on large worlds.
pub fn compute_near_rc_bounds(
    camera: &OrbitCamera,
    far_bounds: &CachedSceneFarBounds,
    surfel_cascades: [[f32; 4]; 4],
) -> [f32; 4] {
    let bmin = Vec3::from(far_bounds.bounds_min);
    let bmax = Vec3::from(far_bounds.bounds_max);
    let base_focus = camera.target.clamp(bmin, bmax);
    let is_large_persp =
        camera.projection == engine_core::camera::ProjectionMode::Perspective && far_bounds.scene_max_axis > 30.0;
    let wrc_world_size = if is_large_persp {
        (surfel_cascades[1][3] * 1.25).clamp(28.0, 36.0)
    } else {
        surfel_cascades[1][3].clamp(12.0, 28.0)
    };
    let focus = if is_large_persp {
        let eye = camera.eye_position();
        let fwd = (camera.target - eye).normalize_or_zero();
        let fwd_xz = Vec3::new(fwd.x, fwd.y * 0.35, fwd.z).normalize_or_zero();
        (base_focus + fwd_xz * (wrc_world_size * 0.20)).clamp(bmin, bmax)
    } else {
        base_focus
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

/// CPU-prepared shadow pass draw job for one cascade or one local shadow atlas tile.
#[derive(Clone, Debug)]
pub struct ShadowDrawJob {
    pub viewport: [f32; 4], // [x, y, w, h]
    pub uniform: ShadowPassUniform,
}

/// Complete CPU-prepared frame lighting state ready to upload to GPU buffers.
pub struct PreparedFrameLighting {
    pub uniform: LightingUniform,
    pub gpu_lights: Vec<GpuLight>,
    pub gpu_area_lights: Vec<GpuAreaLight>,
    pub shadow_slots: Vec<ShadowSlotGpu>,
    pub dir_jobs: Vec<ShadowDrawJob>,
    pub local_jobs: Vec<ShadowDrawJob>,
    /// Per-tile `(AtlasTileRect, static_job_signature)` parallel to `local_jobs` for incremental caching.
    pub local_tile_keys: Vec<(AtlasTileRect, u64)>,
    /// Decoupled static shadow signature for Directional CSM cascades only.
    pub dir_shadow_signature: u64,
    /// Decoupled static shadow signature for Local Shadow Atlas tiles only.
    pub local_shadow_signature: u64,
    /// Combined deterministic signature (dir + local) retained for diagnostic compatibility.
    pub shadow_signature: u64,
    /// True when at least one active Area Light has `visible_to_camera == true` (schedules `area_light_vis_pass`).
    pub has_visible_area_lights: bool,
}

/// Build an orthonormal light-space basis `(right, up, light_forward = -sun_dir)` and
/// Texel-Snapped Orthographic projection covering a sphere of radius `half_extent` around `center`.
pub fn build_texel_snapped_ortho_cascade(
    sun_dir: Vec3,
    center: Vec3,
    half_extent: f32,
    cascade_res: u32,
) -> (Mat4, Mat4, f32, f32, f32) {
    let dir_to_sun = sun_dir.normalize_or_zero();
    let dir_to_sun = if dir_to_sun.length_squared() > 1e-4 {
        dir_to_sun
    } else {
        Vec3::new(0.4, 0.8, 0.4).normalize()
    };
    let up_hint = if dir_to_sun.y.abs() > 0.96 {
        Vec3::X
    } else {
        Vec3::Y
    };

    let r = half_extent.max(1.5);
    let depth_pad = r * 2.5;
    let raw_eye = center + dir_to_sun * depth_pad;
    let raw_view = Mat4::look_at_rh(raw_eye, center, up_hint);

    // Snap light-space XYZ of world origin to exact integer multiples of world_texel_size (anti-shimmer!)
    let world_texel = (2.0 * r) / (cascade_res.max(64) as f32);
    let origin_ls = raw_view.transform_point3(Vec3::ZERO);
    let snapped_x = (origin_ls.x / world_texel).round() * world_texel;
    let snapped_y = (origin_ls.y / world_texel).round() * world_texel;
    let snapped_z = (origin_ls.z / world_texel).round() * world_texel;
    let dx = snapped_x - origin_ls.x;
    let dy = snapped_y - origin_ls.y;
    let dz = snapped_z - origin_ls.z;

    let snap_offset = Mat4::from_translation(Vec3::new(dx, dy, dz));
    let view = snap_offset * raw_view;
    let near = 0.1;
    let far = depth_pad * 2.0 + r * 2.0;
    let proj = Mat4::orthographic_rh(-r, r, -r, r, near, far);
    let vp = proj * view;
    let ortho_scale = (cascade_res.max(64) as f32) / (2.0 * r);
    (vp, view, world_texel, ortho_scale, far)
}

/// Helper to compute a deterministic static shadow job signature (excluding `counts[3]` animation time).
#[inline]
fn hash_static_shadow_job(job: &ShadowDrawJob) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    let mut static_u = job.uniform;
    static_u.counts[3] = 0;
    bytemuck::bytes_of(&static_u).hash(&mut h);
    for v in job.viewport {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

#[inline]
fn stable_light_key(kind_tag: u32, pos: Vec3, dir: Vec3, radius: f32) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    kind_tag.hash(&mut h);
    // Quantize to ~1cm so tiny floating noise does not reset hysteresis history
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

/// Build all GPU lighting uniforms, local lights, area lights, Texel-Snapped CSM cascades,
/// local shadow atlas jobs, and L2 SH sky coefficients for the current frame.
pub fn prepare_frame_lighting(
    input: &SceneLightingInput,
    camera: &OrbitCamera,
    settings: &RenderSettings,
    total_splats: u32,
    frame_index: u64,
) -> PreparedFrameLighting {
    prepare_frame_lighting_with_cache(input, camera, settings, total_splats, frame_index, None, 1280, 720)
}

/// Full frame-lighting builder with persistent `LocalShadowTileCache` resolution hysteresis
/// and camera viewport frustum culling / importance sorting.
#[allow(clippy::too_many_arguments)]
pub fn prepare_frame_lighting_with_cache(
    input: &SceneLightingInput,
    camera: &OrbitCamera,
    settings: &RenderSettings,
    total_splats: u32,
    frame_index: u64,
    shadow_cache: Option<&mut LocalShadowTileCache>,
    viewport_w: u32,
    viewport_h: u32,
) -> PreparedFrameLighting {
    prepare_frame_lighting_full(
        input,
        camera,
        settings,
        total_splats,
        frame_index,
        shadow_cache,
        viewport_w,
        viewport_h,
        None,
    )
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
    mut shadow_cache: Option<&mut LocalShadowTileCache>,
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
    let bmin = Vec3::from(far_bounds.bounds_min);
    let bmax = Vec3::from(far_bounds.bounds_max);
    let scene_center = far_bounds.scene_center;
    let scene_radius = far_bounds.scene_radius;
    // Keep CSM ortho cascade radii bounded so huge scenes retain crisp shadow texel density
    let csm_scene_radius = scene_radius.clamp(2.0, 48.0);

    // Surfel Radiance Volume bounds: slightly padded cube centered on the scene
    let surfel_half = (csm_scene_radius * 1.15).clamp(3.0, 32.0);
    let surfel_size = surfel_half * 2.0;
    let surfel_min = scene_center - Vec3::splat(surfel_half);

    // 4-Cascade Surfel Clipmap: C0-C2 camera-snapped (smooth ~2.25x ratio), C3 world-locked full scene!
    let focus = camera.target.clamp(bmin, bmax);
    let c0_size = (scene_radius * 0.65).clamp(6.0, 12.0);
    let c1_size = (c0_size * 2.25).clamp(13.5, 28.0);
    let c2_size = (c1_size * 2.25).clamp(28.0, 64.0);
    let surfel_cascades = [
        snap_surfel_cascade(focus, c0_size),
        snap_surfel_cascade(focus, c1_size),
        snap_surfel_cascade(focus, c2_size),
        far_bounds.c3_bounds,
    ];

    let cascade_res = settings.lighting.shadow_resolution.clamp(256, 2048);
    let cascade_count = input.sun_cascade_count.clamp(1, 2);
    let c0_radius = (csm_scene_radius * 0.72).clamp(2.0, 18.0);
    let c1_radius = (csm_scene_radius * 1.35).max(c0_radius * 1.8);
    let (vp0, view0, texel0, sx0, far0) =
        build_texel_snapped_ortho_cascade(sun_dir, focus, c0_radius, cascade_res);
    let (vp1, view1, texel1, sx1, far1) =
        build_texel_snapped_ortho_cascade(sun_dir, scene_center, c1_radius, cascade_res);

    let fp_override = match settings.footprint_override {
        None => 0u32,
        Some(fp) => (fp as u32) + 1,
    };
    let shadow_anim_flag = if settings.animate { 1u32 } else { 0u32 };
    let shadow_time_bits = if settings.animate {
        input.sim_time.to_bits()
    } else {
        0u32
    };

    let mut dir_jobs = Vec::new();
    let dir_shadows_on = settings.lighting.shadows_enabled && input.sun_cast_shadows && total_splats > 0;
    if dir_shadows_on {
        dir_jobs.push(ShadowDrawJob {
            viewport: [0.0, 0.0, cascade_res as f32, cascade_res as f32],
            uniform: ShadowPassUniform {
                light_vp: vp0.to_cols_array_2d(),
                light_view: view0.to_cols_array_2d(),
                params: [
                    1.0,
                    settings.lighting.shadow_alpha_cutoff,
                    settings.splat_scale,
                    cascade_res as f32,
                ],
                proj_focal: [sx0, sx0, 0.1, far0],
                counts: [total_splats, fp_override, shadow_anim_flag, shadow_time_bits],
            },
        });
        if cascade_count > 1 {
            dir_jobs.push(ShadowDrawJob {
                viewport: [
                    cascade_res as f32,
                    0.0,
                    cascade_res as f32,
                    cascade_res as f32,
                ],
                uniform: ShadowPassUniform {
                    light_vp: vp1.to_cols_array_2d(),
                    light_view: view1.to_cols_array_2d(),
                    params: [
                        1.0,
                        settings.lighting.shadow_alpha_cutoff,
                        settings.splat_scale,
                        cascade_res as f32,
                    ],
                    proj_focal: [sx1, sx1, 0.1, far1],
                    counts: [total_splats, fp_override, shadow_anim_flag, shadow_time_bits],
                },
            });
        }
    }

    // Extract camera frustum for CPU light culling, importance sorting & Point cube-face culling
    let cam_u = camera.build_uniform(viewport_w.max(1), viewport_h.max(1), 0.0);
    let cam_vp = Mat4::from_cols_array_2d(&cam_u.view_proj);
    let frustum = CameraFrustum::from_view_proj(cam_vp);
    let cam_eye = camera.eye_position();
    let is_ortho_cam = camera.projection == engine_core::camera::ProjectionMode::Orthographic;
    let cam_half_fov_tan = (camera.fov_y_deg.clamp(10.0, 120.0).to_radians() * 0.5).tan().max(0.1);
    let ortho_half_h = (camera.distance * cam_half_fov_tan).max(1.0);

    let projected_coverage = |pos: Vec3, eff_radius: f32| -> f32 {
        if is_ortho_cam {
            (eff_radius / ortho_half_h).clamp(0.0, 2.0)
        } else {
            let dist = (pos - cam_eye).length().max(0.25);
            (eff_radius / (dist * cam_half_fov_tan)).clamp(0.0, 2.0)
        }
    };

    // Separate legacy `LocalLightKind::Rect` entries from Punctual lights so older callers/tests
    // automatically receive full LTC Rect Area Lights!
    let mut punctual_candidates: Vec<(&SceneLocalLight, bool, f32, f32)> =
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
                ..Default::default()
            });
            continue;
        }
        let pos = Vec3::from(light.position);
        let radius = light.radius.max(0.05);
        let in_frustum = frustum.intersects_sphere(pos, radius);
        let cov = projected_coverage(pos, radius);
        let lum = (0.2126 * light.color_srgb[0]
            + 0.7152 * light.color_srgb[1]
            + 0.0722 * light.color_srgb[2])
            * light.intensity;
        let dist = (pos - cam_eye).length().max(0.5);
        let mut score = (lum * radius) / dist;
        if in_frustum {
            score += 1e4; // Always prioritize visible lights over off-frustum GI contributors
        }
        if light.cast_shadows && in_frustum {
            score += 5e3;
        }
        punctual_candidates.push((light, in_frustum, cov, score));
    }

    // Sort by descending importance, then keep up to MAX_LOCAL_LIGHTS
    punctual_candidates.sort_by(|a, b| b.3.total_cmp(&a.3));
    punctual_candidates.truncate(MAX_LOCAL_LIGHTS);

    // Collect & importance-sort Area Lights (explicit + promoted legacy Rect)
    let mut area_candidates: Vec<(&SceneAreaLight, bool, f32, f32)> =
        Vec::with_capacity(input.area_lights.len() + promoted_areas.len());
    for al in input.area_lights.iter().chain(promoted_areas.iter()) {
        if al.intensity <= 0.0 || al.radius <= 0.01 {
            continue;
        }
        let pos = Vec3::from(al.position);
        let half_ext = (al.width * 0.5).hypot(al.height * 0.5).max(al.tube_radius);
        let bound_r = al.radius.max(0.05) + half_ext;
        let in_frustum = frustum.intersects_sphere(pos, bound_r);
        let cov = projected_coverage(pos, bound_r);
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
        area_candidates.push((al, in_frustum, cov, score));
    }
    area_candidates.sort_by(|a, b| b.3.total_cmp(&a.3));
    area_candidates.truncate(MAX_AREA_LIGHTS);

    // Dynamic 2048x2048 Buddy Shadow Atlas for Spot + Point + Area lights
    let mut buddy_atlas = BuddyShadowAtlas::new();
    let mut shadow_slots = Vec::with_capacity(MAX_LOCAL_SHADOW_SLOTS);
    let mut local_jobs = Vec::new();
    let mut local_tile_keys = Vec::new();
    let local_shadows_on = settings.lighting.shadows_enabled && total_splats > 0;

    // 1. Pack Punctual Lights (Point / Spot) + allocate dynamic Buddy Shadow Atlas tiles
    let mut gpu_lights_with_group: Vec<(u8, GpuLight)> =
        Vec::with_capacity(punctual_candidates.len());

    for (light, in_frustum, cov, _score) in punctual_candidates {
        let pos = Vec3::from(light.position);
        let dir = Vec3::from(light.direction).normalize_or_zero();
        let dir = if dir.length_squared() > 1e-4 {
            dir
        } else {
            Vec3::NEG_Y
        };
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

        let mut shadow_slot_id: u32 = 0xFF; // 255 = no shadow
        let mut shadow_low_res = false;

        if local_shadows_on && light.cast_shadows && in_frustum {
            let l_key = stable_light_key(light.kind as u32, pos, dir, radius);
            let prev_res = shadow_cache.as_deref().and_then(|c| c.prev_resolution(l_key));

            match light.kind {
                LocalLightKind::Spot => {
                    if shadow_slots.len() < MAX_LOCAL_SHADOW_SLOTS {
                        let desired_px = select_shadow_tile_resolution(cov, false, prev_res);
                        if let Some(tile) = buddy_atlas.allocate_with_fallback(desired_px, 128) {
                            if let Some(cache) = shadow_cache.as_deref_mut() {
                                cache.record_resolution(l_key, tile.size);
                            }
                            shadow_low_res = tile.size <= 128;
                            let tile_f = tile.size as f32;
                            let up = if dir.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
                            let l_view = Mat4::look_at_rh(pos, pos + dir, up);
                            let fov_y = (outer_rad * 2.0).clamp(0.1, 2.9);
                            let near = 0.08;
                            let l_proj = Mat4::perspective_rh(fov_y, 1.0, near, radius);
                            let l_vp = l_proj * l_view;
                            let fy = 0.5 * tile_f / (fov_y * 0.5).tan();

                            shadow_slot_id = shadow_slots.len() as u32;
                            shadow_slots.push(ShadowSlotGpu {
                                view_proj: l_vp.to_cols_array_2d(),
                                atlas_uv_rect: tile.uv_rect(),
                                depth_pcss_params: [
                                    near,
                                    radius,
                                    light.source_radius.max(0.02),
                                    tile_f,
                                ],
                            });
                            let job = ShadowDrawJob {
                                viewport: tile.viewport(),
                                uniform: ShadowPassUniform {
                                    light_vp: l_vp.to_cols_array_2d(),
                                    light_view: l_view.to_cols_array_2d(),
                                    params: [
                                        0.0,
                                        settings.lighting.shadow_alpha_cutoff,
                                        settings.splat_scale,
                                        tile_f,
                                    ],
                                    proj_focal: [fy, fy, near, radius],
                                    counts: [
                                        total_splats,
                                        fp_override,
                                        shadow_anim_flag,
                                        shadow_time_bits,
                                    ],
                                },
                            };
                            let job_sig = hash_static_shadow_job(&job);
                            local_jobs.push(job);
                            local_tile_keys.push((tile, job_sig));
                        }
                    }
                }
                LocalLightKind::Point => {
                    if shadow_slots.len() + 6 <= MAX_LOCAL_SHADOW_SLOTS {
                        let desired_px = select_shadow_tile_resolution(cov, true, prev_res);
                        let faces: [(Vec3, Vec3); 6] = [
                            (Vec3::X, Vec3::NEG_Y),
                            (Vec3::NEG_X, Vec3::NEG_Y),
                            (Vec3::Y, Vec3::Z),
                            (Vec3::NEG_Y, Vec3::NEG_Z),
                            (Vec3::Z, Vec3::NEG_Y),
                            (Vec3::NEG_Z, Vec3::NEG_Y),
                        ];
                        // Test each cube face against camera frustum + scene AABB and allocate only visible faces!
                        let mut face_tiles: [Option<AtlasTileRect>; 6] = [None; 6];
                        let mut any_allocated = false;
                        let mut min_alloc_sz = 512u32;
                        for (fi, &(f_dir, _)) in faces.iter().enumerate() {
                            if !frustum.intersects_point_face(pos, radius, f_dir, bmin, bmax) {
                                continue;
                            }
                            if let Some(tile) = buddy_atlas.allocate_with_fallback(desired_px, 128) {
                                face_tiles[fi] = Some(tile);
                                any_allocated = true;
                                min_alloc_sz = min_alloc_sz.min(tile.size);
                            }
                        }

                        if any_allocated {
                            if let Some(cache) = shadow_cache.as_deref_mut() {
                                cache.record_resolution(l_key, min_alloc_sz);
                            }
                            shadow_low_res = min_alloc_sz <= 128;
                            shadow_slot_id = shadow_slots.len() as u32;
                            let fov_y = std::f32::consts::FRAC_PI_2;
                            let near = 0.08;
                            let l_proj = Mat4::perspective_rh(fov_y, 1.0, near, radius);

                            for (fi, &(f_dir, f_up)) in faces.iter().enumerate() {
                                if let Some(tile) = face_tiles[fi] {
                                    let sub_f = tile.size as f32;
                                    let fy = 0.5 * sub_f / (fov_y * 0.5).tan();
                                    let l_view = Mat4::look_at_rh(pos, pos + f_dir, f_up);
                                    let l_vp = l_proj * l_view;
                                    shadow_slots.push(ShadowSlotGpu {
                                        view_proj: l_vp.to_cols_array_2d(),
                                        atlas_uv_rect: tile.uv_rect(),
                                        depth_pcss_params: [
                                            near,
                                            radius,
                                            light.source_radius.max(0.02),
                                            sub_f,
                                        ],
                                    });
                                    let job = ShadowDrawJob {
                                        viewport: tile.viewport(),
                                        uniform: ShadowPassUniform {
                                            light_vp: l_vp.to_cols_array_2d(),
                                            light_view: l_view.to_cols_array_2d(),
                                            params: [
                                                0.0,
                                                settings.lighting.shadow_alpha_cutoff,
                                                settings.splat_scale,
                                                sub_f,
                                            ],
                                            proj_focal: [fy, fy, near, radius],
                                            counts: [
                                                total_splats,
                                                fp_override,
                                                shadow_anim_flag,
                                                shadow_time_bits,
                                            ],
                                        },
                                    };
                                    let job_sig = hash_static_shadow_job(&job);
                                    local_jobs.push(job);
                                    local_tile_keys.push((tile, job_sig));
                                } else {
                                    // Culled cube face -> zero UV rect (shader treats as unshadowed)
                                    shadow_slots.push(ShadowSlotGpu::default());
                                }
                            }
                        }
                    }
                }
                LocalLightKind::Rect => {}
            }
        }

        let mut flags: u32 = 0;
        if light.source_radius > 0.001 {
            flags |= 1;
        }
        if shadow_low_res {
            flags |= 2;
        }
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
            | ((shadow_slot_id & 0xFF) << 4)
            | (0xFu32 << 12) // vol_shadow_slot = 0xF (none; patched in pipeline.rs if volume shadow exists)
            | ((flags & 0x3) << 16)
            | ((cookie_slot & 0x1F) << 18)
            | ((cookie_rot_q8 & 0xFF) << 23);

        // Warp-coherence group key: [Point NoShadow(0), Point Shadow(1), Spot NoShadow(2), Spot Shadow(3)]
        let group_key = ((light.kind as u8) << 1) | u8::from(shadow_slot_id != 0xFF);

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

    // Group punctual lights by (kind, has_shadow) while preserving relative importance order inside each bucket
    gpu_lights_with_group.sort_by_key(|(g, _)| *g);
    let mut gpu_lights: Vec<GpuLight> = gpu_lights_with_group.into_iter().map(|(_, l)| l).collect();

    let local_light_count = gpu_lights.len() as u32;
    // Append Directional Sun sentinel at `lights[local_light_count]` so Smolder Volume & Froxel Fog
    // shaders can read Sun direction + linear radiance directly alongside Clustered Local Lights!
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

    // 2. Pack Area Lights (Rect / Disk / Tube) + Dual-Track Shadows (Atlas PCSS + Surfel Voxel Cone)
    let mut gpu_area_lights = Vec::with_capacity(area_candidates.len().max(1));
    let mut has_visible_area_lights = false;
    for (al, in_frustum, cov, _score) in area_candidates {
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

        let mut shadow_slot_id: u32 = 0xFF;
        let want_atlas = local_shadows_on
            && in_frustum
            && al.shape != AreaLightShape::Tube
            && match al.shadow_mode {
                AreaLightShadowMode::AtlasPcss => true,
                AreaLightShadowMode::Auto => al.cast_shadows,
                AreaLightShadowMode::VoxelCone | AreaLightShadowMode::None => false,
            };

        if want_atlas && shadow_slots.len() < MAX_LOCAL_SHADOW_SLOTS {
            let l_key = stable_light_key(10 + al.shape as u32, pos, normal, radius);
            let prev_res = shadow_cache.as_deref().and_then(|c| c.prev_resolution(l_key));
            let desired_px = select_shadow_tile_resolution(cov, false, prev_res);
            if let Some(tile) = buddy_atlas.allocate_with_fallback(desired_px, 128) {
                if let Some(cache) = shadow_cache.as_deref_mut() {
                    cache.record_resolution(l_key, tile.size);
                }
                let tile_f = tile.size as f32;
                let fr = build_area_light_shadow_frustum(
                    pos, normal, up, half_w, half_h, radius, barn_angle, tile_f,
                );
                shadow_slot_id = shadow_slots.len() as u32;
                shadow_slots.push(ShadowSlotGpu {
                    view_proj: fr.view_proj.to_cols_array_2d(),
                    atlas_uv_rect: tile.uv_rect(),
                    depth_pcss_params: [fr.near, fr.far, emitter_size, tile_f],
                });
                let job = ShadowDrawJob {
                    viewport: tile.viewport(),
                    uniform: ShadowPassUniform {
                        light_vp: fr.view_proj.to_cols_array_2d(),
                        light_view: fr.view.to_cols_array_2d(),
                        params: [
                            0.0,
                            settings.lighting.shadow_alpha_cutoff,
                            settings.splat_scale,
                            tile_f,
                        ],
                        proj_focal: [fr.focal_x_px, fr.focal_y_px, fr.near, fr.far],
                        counts: [
                            total_splats,
                            fp_override,
                            shadow_anim_flag,
                            shadow_time_bits,
                        ],
                    },
                };
                let job_sig = hash_static_shadow_job(&job);
                local_jobs.push(job);
                local_tile_keys.push((tile, job_sig));
            }
        }

        // Dual-track shadow decision:
        // If no Atlas slot was assigned (or mode is VoxelCone), enable Surfel Voxel Cone soft shadow!
        let use_voxel_cone = settings.lighting.shadows_enabled
            && al.voxel_shadow_strength > 1e-3
            && match al.shadow_mode {
                AreaLightShadowMode::None => false,
                AreaLightShadowMode::VoxelCone => true,
                AreaLightShadowMode::Auto | AreaLightShadowMode::AtlasPcss => {
                    shadow_slot_id == 0xFF && (al.cast_shadows || al.shadow_mode == AreaLightShadowMode::Auto)
                }
            };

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
        if use_voxel_cone {
            flags |= 2;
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
            | ((shadow_slot_id & 0xFF) << 4)
            | (0xFu32 << 12) // vol_shadow_slot = 0xF (none)
            | ((flags & 0xFF) << 16)
            | ((tex_slot & 0x1F) << 24);

        let uv_sx = if al.texture_uv_scale[0].abs() > 1e-4 {
            al.texture_uv_scale[0]
        } else {
            1.0
        };
        let uv_sy = if al.texture_uv_scale[1].abs() > 1e-4 {
            al.texture_uv_scale[1]
        } else {
            1.0
        };

        gpu_area_lights.push(GpuAreaLight {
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
        });
    }

    let area_light_count = gpu_area_lights.len() as u32;
    if gpu_area_lights.is_empty() {
        gpu_area_lights.push(GpuAreaLight::default());
    }

    let active_shadow_slots = shadow_slots.len() as u32;
    if shadow_slots.is_empty() {
        shadow_slots.push(ShadowSlotGpu::default());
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

    // Cascade 0 split depth: roughly covers the front half around camera distance
    let c0_split = (camera.distance + c0_radius * 0.75).max(camera.near + 2.0);
    let c1_split = (camera.distance + c1_radius * 1.25).max(c0_split + 4.0);

    let (debug_flags, debug_params) = settings.debug_config.to_uniform_pair();

    let pcss_light_size = input
        .pcss_light_size
        .unwrap_or(settings.lighting.pcss_light_size)
        .clamp(0.001, 1.0);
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

    let any_shadows_on = dir_shadows_on || !local_jobs.is_empty();
    let uniform = LightingUniform {
        dir_shadow_vp: [vp0.to_cols_array_2d(), vp1.to_cols_array_2d()],
        dir_shadow_splits: [c0_split, c1_split, texel0, texel1],
        shadow_params: [
            input.sun_shadow_bias,
            input.sun_normal_bias,
            settings.lighting.shadow_alpha_cutoff,
            0.0,
        ],
        shadow_flags: [
            if any_shadows_on { 1 } else { 0 },
            settings.lighting.shadow_filter as u32,
            cascade_count as u32,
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
            0.0,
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
            active_shadow_slots,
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
        dir_shadow_depth_scale: [
            (far0 - 0.1).max(0.1),
            (far1 - 0.1).max(0.1),
            (far0 - 0.1).max(0.1) / texel0.max(1e-4),
            (far1 - 0.1).max(0.1) / texel1.max(1e-4),
        ],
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
            0.0,
            0.0,
        ],
    };

    // Decoupled static shadow signatures: CSM camera movement never invalidates static local lights!
    let mut dir_hasher = DefaultHasher::new();
    for job in &dir_jobs {
        hash_static_shadow_job(job).hash(&mut dir_hasher);
    }
    let dir_shadow_signature = dir_hasher.finish();

    let mut local_hasher = DefaultHasher::new();
    for &(rect, sig) in &local_tile_keys {
        rect.hash(&mut local_hasher);
        sig.hash(&mut local_hasher);
    }
    let local_shadow_signature = local_hasher.finish();

    let mut comb_hasher = DefaultHasher::new();
    dir_shadow_signature.hash(&mut comb_hasher);
    local_shadow_signature.hash(&mut comb_hasher);
    let shadow_signature = comb_hasher.finish();

    PreparedFrameLighting {
        uniform,
        gpu_lights,
        gpu_area_lights,
        shadow_slots,
        dir_jobs,
        local_jobs,
        local_tile_keys,
        dir_shadow_signature,
        local_shadow_signature,
        shadow_signature,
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
        assert_eq!(std::mem::size_of::<ShadowSlotGpu>(), 96);
        assert_eq!(std::mem::size_of::<ShadowPassUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<LightingUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<WorldRcUniform>(), 112);
    }

    #[test]
    fn decoupled_shadow_signatures_keep_local_cache_clean_on_camera_pan() {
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
        let settings = RenderSettings::default();
        let mut cam_a = OrbitCamera::new_isometric();
        cam_a.target = Vec3::new(0.0, 0.0, 0.0);
        let mut cam_b = cam_a.clone();
        cam_b.target = Vec3::new(1.5, 0.0, 0.0); // Shifts CSM cascade 0, keeps Spot light identical!

        let mut cache = LocalShadowTileCache::default();
        let prep_a = prepare_frame_lighting_with_cache(
            &input,
            &cam_a,
            &settings,
            10_000,
            0,
            Some(&mut cache),
            1280,
            720,
        );
        let prep_b = prepare_frame_lighting_with_cache(
            &input,
            &cam_b,
            &settings,
            10_000,
            1,
            Some(&mut cache),
            1280,
            720,
        );
        assert_ne!(prep_a.dir_shadow_signature, prep_b.dir_shadow_signature);
        assert_eq!(
            prep_a.local_shadow_signature, prep_b.local_shadow_signature,
            "Moving camera without moving static local lights must not invalidate local shadow cache!"
        );
    }

    #[test]
    fn texel_snapped_ortho_cascade_locks_world_grid() {
        let sun = Vec3::new(0.4, 0.8, 0.4).normalize();
        let (vp_a, _, texel_a, _, _) =
            build_texel_snapped_ortho_cascade(sun, Vec3::ZERO, 8.0, 1024);
        let (vp_b, _, texel_b, _, _) =
            build_texel_snapped_ortho_cascade(sun, Vec3::new(0.001, 0.0, -0.001), 8.0, 1024);
        assert!((texel_a - texel_b).abs() < 1e-6);
        let p = Vec3::new(1.5, 0.5, -2.0);
        let ca = vp_a.project_point3(p);
        let cb = vp_b.project_point3(p);
        assert!(
            (ca - cb).length() < 1e-5,
            "Sub-texel camera shift must not drift shadow texels: {ca:?} vs {cb:?}"
        );
    }
}
