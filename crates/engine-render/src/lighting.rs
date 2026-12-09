use bytemuck::{Pod, Zeroable};
use engine_core::camera::OrbitCamera;
use engine_core::lighting::{
    LocalLightKind, MAX_LOCAL_LIGHTS, MAX_LOCAL_SHADOW_TILES, SceneLightingInput,
    compute_sky_l2_sh, srgb_f32_to_linear_clamped,
};
use engine_core::render_settings::RenderSettings;
use glam::{Mat4, Vec3};

pub const CLUSTER_X: u32 = 16;
pub const CLUSTER_Y: u32 = 9;
pub const CLUSTER_Z: u32 = 16;
pub const CLUSTER_TOTAL: u32 = CLUSTER_X * CLUSTER_Y * CLUSTER_Z; // 2304
pub const MAX_LIGHTS_PER_CLUSTER: u32 = 32;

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

pub const SHADOW_ATLAS_SIZE: u32 = 2048;
pub const SHADOW_ATLAS_COLS: u32 = 4;
pub const SHADOW_ATLAS_TILE: u32 = SHADOW_ATLAS_SIZE / SHADOW_ATLAS_COLS; // 512

/// 64-byte (`4 x vec4`) GPU local light (Point / Spot / Rect).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuLight {
    /// `[pos.x, pos.y, pos.z, inv_radius]`
    pub pos_inv_radius: [f32; 4],
    /// `[lin_r * intensity, lin_g * intensity, lin_b * intensity, source_radius]`
    pub color_intensity: [f32; 4],
    /// `[dir.x, dir.y, dir.z, packed_bits(kind:4 | shadow_slot:8 | flags:4 | rect_w_q8:8 | rect_h_q8:8)]`
    pub dir_type_flags: [f32; 4],
    /// `[cos_outer, inv_cos_diff, falloff_exponent, use_inverse_squared]`
    pub spot_params: [f32; 4],
}

/// 80-byte GPU shadow atlas slot descriptor (Spot = 1 slot, Point = 6 consecutive cube-face slots).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ShadowSlotGpu {
    pub view_proj: [[f32; 4]; 4],
    /// `[u_min, v_min, u_size, v_size]` in normalized `[0, 1]` atlas UV coordinates.
    pub atlas_uv_rect: [f32; 4],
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
    /// `[depth_bias, normal_bias, alpha_cutoff, contact_shadow_length]`
    pub shadow_params: [f32; 4],
    /// `[shadows_enabled, filter_mode, cascade_count, contact_enabled]`
    pub shadow_flags: [u32; 4],
    /// `[shadow_tint_lin.rgb, voxel_soft_shadow_strength]`
    pub shadow_tint_voxel: [f32; 4],
    /// `[gtao_radius, gtao_intensity, voxel_ao_intensity, gi_bounce_saturation]`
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
    pub shadow_slots: Vec<ShadowSlotGpu>,
    pub dir_jobs: Vec<ShadowDrawJob>,
    pub local_jobs: Vec<ShadowDrawJob>,
    /// Deterministic signature for dirty-flag shadow caching.
    pub shadow_signature: u64,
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

/// Build all GPU lighting uniforms, local lights, Texel-Snapped CSM cascades, local shadow atlas
/// jobs, and L2 SH sky coefficients for the current frame.
pub fn prepare_frame_lighting(
    input: &SceneLightingInput,
    camera: &OrbitCamera,
    settings: &RenderSettings,
    total_splats: u32,
    frame_index: u64,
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
    let shadows_on = settings.lighting.shadows_enabled && input.sun_cast_shadows && total_splats > 0;
    if shadows_on {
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

    // Pack local lights + allocate local Spot/Point shadow atlas tiles
    let mut gpu_lights = Vec::with_capacity(input.local_lights.len().max(1));
    let mut shadow_slots = Vec::with_capacity(MAX_LOCAL_SHADOW_TILES);
    let mut local_jobs = Vec::new();
    let mut next_macro_tile = 0u32;

    for light in input.local_lights.iter().take(MAX_LOCAL_LIGHTS) {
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
        if settings.lighting.shadows_enabled && light.cast_shadows && total_splats > 0 {
            match light.kind {
                LocalLightKind::Spot => {
                    if (next_macro_tile as usize) < MAX_LOCAL_SHADOW_TILES
                        && shadow_slots.len() < MAX_LOCAL_SHADOW_TILES
                    {
                        let tile_idx = next_macro_tile;
                        next_macro_tile += 1;
                        let tx = tile_idx % SHADOW_ATLAS_COLS;
                        let ty = tile_idx / SHADOW_ATLAS_COLS;
                        let px_x = (tx * SHADOW_ATLAS_TILE) as f32;
                        let px_y = (ty * SHADOW_ATLAS_TILE) as f32;
                        let tile_f = SHADOW_ATLAS_TILE as f32;
                        let atlas_f = SHADOW_ATLAS_SIZE as f32;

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
                            atlas_uv_rect: [
                                px_x / atlas_f,
                                px_y / atlas_f,
                                tile_f / atlas_f,
                                tile_f / atlas_f,
                            ],
                        });
                        local_jobs.push(ShadowDrawJob {
                            viewport: [px_x, px_y, tile_f, tile_f],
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
                                counts: [total_splats, fp_override, shadow_anim_flag, shadow_time_bits],
                            },
                        });
                    }
                }
                LocalLightKind::Point => {
                    // Allocate 6 cube-face 256x256 sub-tiles inside 2 macro 512x512 tiles (if room)
                    if (next_macro_tile as usize) + 2 <= MAX_LOCAL_SHADOW_TILES
                        && shadow_slots.len() + 6 <= MAX_LOCAL_SHADOW_TILES * 4
                    {
                        let base_macro = next_macro_tile;
                        next_macro_tile += 2;
                        shadow_slot_id = shadow_slots.len() as u32;

                        let faces: [(Vec3, Vec3); 6] = [
                            (Vec3::X, Vec3::NEG_Y),
                            (Vec3::NEG_X, Vec3::NEG_Y),
                            (Vec3::Y, Vec3::Z),
                            (Vec3::NEG_Y, Vec3::NEG_Z),
                            (Vec3::Z, Vec3::NEG_Y),
                            (Vec3::NEG_Z, Vec3::NEG_Y),
                        ];
                        let sub_tile = SHADOW_ATLAS_TILE / 2; // 256
                        let sub_f = sub_tile as f32;
                        let atlas_f = SHADOW_ATLAS_SIZE as f32;
                        let fov_y = std::f32::consts::FRAC_PI_2;
                        let near = 0.08;
                        let l_proj = Mat4::perspective_rh(fov_y, 1.0, near, radius);
                        let fy = 0.5 * sub_f / (fov_y * 0.5).tan();

                        for (fi, &(f_dir, f_up)) in faces.iter().enumerate() {
                            let macro_tile = base_macro + (fi as u32 / 4);
                            let sub_idx = (fi as u32) % 4;
                            let mx = (macro_tile % SHADOW_ATLAS_COLS) * SHADOW_ATLAS_TILE;
                            let my = (macro_tile / SHADOW_ATLAS_COLS) * SHADOW_ATLAS_TILE;
                            let px_x = (mx + (sub_idx % 2) * sub_tile) as f32;
                            let px_y = (my + (sub_idx / 2) * sub_tile) as f32;

                            let l_view = Mat4::look_at_rh(pos, pos + f_dir, f_up);
                            let l_vp = l_proj * l_view;
                            shadow_slots.push(ShadowSlotGpu {
                                view_proj: l_vp.to_cols_array_2d(),
                                atlas_uv_rect: [
                                    px_x / atlas_f,
                                    px_y / atlas_f,
                                    sub_f / atlas_f,
                                    sub_f / atlas_f,
                                ],
                            });
                            local_jobs.push(ShadowDrawJob {
                                viewport: [px_x, px_y, sub_f, sub_f],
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
                                    counts: [total_splats, fp_override, shadow_anim_flag, shadow_time_bits],
                                },
                            });
                        }
                    }
                }
                LocalLightKind::Rect => {}
            }
        }

        let rect_w_q = ((light.rect_width * 0.5).clamp(0.0, 12.7) * 20.0).round() as u32 & 0xFF;
        let rect_h_q = ((light.rect_height * 0.5).clamp(0.0, 12.7) * 20.0).round() as u32 & 0xFF;
        let packed_bits = ((light.kind as u32) & 0xF)
            | ((shadow_slot_id & 0xFF) << 4)
            | (rect_w_q << 16)
            | (rect_h_q << 24);

        gpu_lights.push(GpuLight {
            pos_inv_radius: [pos.x, pos.y, pos.z, 1.0 / radius],
            color_intensity: [col_lin.x, col_lin.y, col_lin.z, light.source_radius.max(0.0)],
            dir_type_flags: [dir.x, dir.y, dir.z, f32::from_bits(packed_bits)],
            spot_params: [
                cos_outer,
                inv_cos_diff,
                light.falloff_exponent.max(0.25),
                if light.use_inverse_squared { 1.0 } else { 0.0 },
            ],
        });
    }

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
        dir_type_flags: [sun_dir.x, sun_dir.y, sun_dir.z, f32::from_bits(3u32)],
        spot_params: [0.0; 4],
    });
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

    let uniform = LightingUniform {
        dir_shadow_vp: [vp0.to_cols_array_2d(), vp1.to_cols_array_2d()],
        dir_shadow_splits: [c0_split, c1_split, texel0, texel1],
        shadow_params: [
            input.sun_shadow_bias,
            input.sun_normal_bias,
            settings.lighting.shadow_alpha_cutoff,
            input.sun_contact_len,
        ],
        shadow_flags: [
            if shadows_on { 1 } else { 0 },
            settings.lighting.shadow_filter as u32,
            cascade_count as u32,
            if settings.lighting.contact_shadows { 1 } else { 0 },
        ],
        shadow_tint_voxel: shadow_tint_lin,
        ao_gi_params: [
            settings.lighting.gtao_radius.max(0.05),
            settings.lighting.gtao_intensity.clamp(0.0, 2.0),
            settings.lighting.voxel_ao_intensity.clamp(0.0, 2.0),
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
        // Deterministic adaptive stride targeting ~262k representative splats per injection pass
        // so multi-million-splat showcase scenes saturate the 3x32^3x6 clipmap without atomic contention.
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

    let mut hasher = DefaultHasher::new();
    for job in dir_jobs.iter().chain(local_jobs.iter()) {
        // Static shadow cache signature excludes `counts[3]` (`shadow_time_bits`) so `animate: true`
        // never invalidates static architecture shadows; shader-animated instances route to the
        // dynamic shadow overlay pass instead!
        let mut static_u = job.uniform;
        static_u.counts[3] = 0;
        bytemuck::bytes_of(&static_u).hash(&mut hasher);
    }
    let shadow_signature = hasher.finish();

    PreparedFrameLighting {
        uniform,
        gpu_lights,
        shadow_slots,
        dir_jobs,
        local_jobs,
        shadow_signature,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_lighting_structs_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<GpuLight>(), 64);
        assert_eq!(std::mem::size_of::<ShadowSlotGpu>(), 80);
        assert_eq!(std::mem::size_of::<ShadowPassUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<LightingUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<WorldRcUniform>(), 112);
    }

    #[test]
    fn texel_snapped_ortho_cascade_locks_world_grid() {
        let sun = Vec3::new(0.4, 0.8, 0.4).normalize();
        let (vp_a, _, texel_a, _, _) =
            build_texel_snapped_ortho_cascade(sun, Vec3::ZERO, 8.0, 1024);
        let (vp_b, _, texel_b, _, _) =
            build_texel_snapped_ortho_cascade(sun, Vec3::new(0.001, 0.0, -0.001), 8.0, 1024);
        assert!((texel_a - texel_b).abs() < 1e-6);
        // A tiny sub-texel pan must produce the EXACT same quantized projection matrix!
        let p = Vec3::new(1.5, 0.5, -2.0);
        let ca = vp_a.project_point3(p);
        let cb = vp_b.project_point3(p);
        assert!(
            (ca - cb).length() < 1e-5,
            "Sub-texel camera shift must not drift shadow texels: {ca:?} vs {cb:?}"
        );
    }
}
