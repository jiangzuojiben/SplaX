// Prepended with `common/pbr_brdf.wgsl`.
// Phase 3 Deferred Direct PBR Lighting Pass -> `direct_hdr` (Rgba16Float: .rgb = direct + emissive, .a = sun_shadow_vis).
// Implements:
// - B3 Soft 3DGS Shadows: 2-Cascade Texel-Snapped CSM (CrispPixelSnapped / BayerDithered / Soft Vogel PCF / Soft PCSS)
//   + 6-step Anisotropic Voxel Cone Soft Shadow (zero screen-space Contact Shadow noise!)
// - A3 3D Clustered Froxel Local Lights: Point, Spot, Rect (UE 5.9 attenuation + SphereHorizonCosWrap + Local Shadow Atlas)

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
};

struct GpuLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_type_flags: vec4<f32>,
    spot_params: vec4<f32>,
};

struct ShadowSlotGpu {
    view_proj: mat4x4<f32>,
    atlas_uv_rect: vec4<f32>,
};

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>,
    gi_weights: vec4<f32>,
    gi_flags: vec4<u32>,
    cluster_dims: vec4<u32>,
    surfel_bounds: vec4<f32>,
    sky_sh: array<vec4<f32>, 7>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    debug_flags: vec4<u32>,  // x=show_flags, y=override_flags, z=compare_mode, w=quad_preset
    debug_params: vec4<f32>, // x=split_x, y=override_rough, z=override_metal, w=ev_bias
    pcss_params: vec4<f32>,  // x=light_size, y=min_penumbra_tx, z=max_penumbra_tx, w=cookie_enabled
    dir_cookie_right: vec4<f32>,  // xyz=right basis, w=scale_x
    dir_cookie_up: vec4<f32>,     // xyz=up basis, w=scale_y
    dir_cookie_offset: vec4<f32>, // xy=scroll_uv, z=strength, w=0
    dir_shadow_depth_scale: vec4<f32>, // [far0-0.1, far1-0.1, (far0-0.1)/texel0, (far1-0.1)/texel1]
    surfel_cascades: array<vec4<f32>, 4>,
    surfel_prev_cascades: array<vec4<f32>, 4>,
    surfel_meta: vec4<u32>,
    rc_gi_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
// 5/8 storage buffers
@group(0) @binding(3) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(4) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(5) var<storage, read> shadow_slots: array<ShadowSlotGpu>;
@group(0) @binding(6) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(7) var<storage, read> cluster_indices: array<u32>;
// 10/16 sampled textures (Group 1 adds 2 -> 12 total)
@group(0) @binding(8) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(9) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(10) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(11) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(12) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(13) var dir_shadow_map: texture_depth_2d;
@group(0) @binding(14) var local_shadow_atlas: texture_depth_2d;
@group(0) @binding(15) var shadow_cmp_sampler: sampler_comparison;
@group(0) @binding(16) var surfel_vol: texture_3d<f32>;
@group(0) @binding(17) var linear_sampler: sampler;
@group(0) @binding(18) var blue_noise: texture_2d<f32>;
@group(0) @binding(19) var dir_cookie_tex: texture_2d<f32>;

fn eval_dir_cookie(world_pos: vec3<f32>) -> vec3<f32> {
    if (light_u.pcss_params.w < 0.5) {
        return vec3<f32>(1.0);
    }
    let raw_u = dot(world_pos, light_u.dir_cookie_right.xyz) * light_u.dir_cookie_right.w + light_u.dir_cookie_offset.x;
    let raw_v = dot(world_pos, light_u.dir_cookie_up.xyz) * light_u.dir_cookie_up.w + light_u.dir_cookie_offset.y;
    let cuv = fract(vec2<f32>(raw_u, raw_v));
    let tex_rgb = textureSampleLevel(dir_cookie_tex, linear_sampler, cuv, 0.0).rgb;
    return mix(vec3<f32>(1.0), tex_rgb, clamp(light_u.dir_cookie_offset.z, 0.0, 1.0));
}

// Group 1: Phase 3 Smolder 4-Moment MBOIT Volumetric Shadow Maps (Volume -> Scene!)
@group(1) @binding(0) var<uniform> vol_u: VolumePassUniform;
@group(1) @binding(1) var<storage, read> vol_shadow_slots: array<VolShadowSlotGpu>;
@group(1) @binding(2) var vol_shadow_m0_atlas: texture_2d<f32>;
@group(1) @binding(3) var vol_shadow_m14_atlas: texture_2d<f32>;

fn sample_vol_shadow_for_light(light_idx: u32, world_pos: vec3<f32>) -> f32 {
    if ((vol_u.counts.z & 4u) == 0u) {
        return 1.0;
    }
    let slot_count = arrayLength(&vol_shadow_slots);
    for (var i = 0u; i < min(slot_count, 14u); i = i + 1u) {
        let sl = vol_shadow_slots[i];
        if (sl.slot_meta.z == 0u || sl.slot_meta.x != light_idx) {
            continue;
        }
        var uv = vec2<f32>(0.0);
        var depth01 = 0.0;
        if (sl.slot_meta.y == 2u) {
            let dvec = world_pos - sl.light_pos_range.xyz;
            let dist = length(dvec);
            let range = max(sl.light_pos_range.w, 0.1);
            if (dist >= range || dist < 1e-4) {
                return 1.0;
            }
            uv = vol_oct_encode(dvec / dist);
            depth01 = clamp(dist / range, 0.0, 1.0);
        } else {
            let clip = sl.view_proj * vec4<f32>(world_pos, 1.0);
            if (abs(clip.w) < 1e-5) {
                return 1.0;
            }
            let ndc = clip.xyz / clip.w;
            uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (uv.x <= 0.005 || uv.x >= 0.995 || uv.y <= 0.005 || uv.y >= 0.995 || ndc.z <= 0.0 || ndc.z >= 1.0) {
                continue;
            }
            depth01 = clamp(ndc.z, 0.0, 1.0);
        }
        let pad = 0.5 / max(f32(sl.slot_meta.w), 16.0);
        let atlas_uv = sl.atlas_rect.xy + clamp(uv, vec2<f32>(pad), vec2<f32>(1.0 - pad)) * sl.atlas_rect.zw;
        let m0 = textureSampleLevel(vol_shadow_m0_atlas, linear_sampler, atlas_uv, 0.0);
        if (m0.r < 1e-4 || depth01 <= m0.g) {
            return 1.0;
        }
        if (depth01 >= m0.b) {
            return exp(-m0.r);
        }
        let m14 = textureSampleLevel(vol_shadow_m14_atlas, linear_sampler, atlas_uv, 0.0);
        return vol_reconstruct_mboit_transmittance(m0, m14, depth01);
    }
    return 1.0;
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn reconstruct_world_pos(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let ndc_x = (uv.x * 2.0 - 1.0) - jit_ndc.x;
    let ndc_y = (1.0 - uv.y * 2.0) - jit_ndc.y;

    var vx: f32;
    var vy: f32;
    if (is_ortho) {
        vx = ndc_x * (0.5 * vw / fx);
        vy = ndc_y * (0.5 * vh / fy);
    } else {
        vx = (ndc_x * 0.5 * vw / fx) * linear_depth;
        vy = (ndc_y * 0.5 * vh / fy) * linear_depth;
    }
    let view_p = vec3<f32>(vx, vy, -linear_depth);
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t = cam.view[3].xyz;
    return transpose(r) * (view_p - t);
}

fn compute_view_dir(world_pos: vec3<f32>) -> vec3<f32> {
    if (cam.params.x > 0.5) {
        return normalize(vec3<f32>(cam.view[0].z, cam.view[1].z, cam.view[2].z));
    }
    return normalize(cam.eye_time.xyz - world_pos);
}

const BAYER_4X4 = array<f32, 16>(
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0
);

fn bayer4x4(px: vec2<i32>) -> f32 {
    let x = px.x & 3;
    let y = px.y & 3;
    let idx = y * 4 + x;
    return (BAYER_4X4[idx] + 0.5) / 16.0;
}

// UE 5.9 DiscSamples12 (ShadowProjectionCommon.ush)
const DISC_8 = array<vec2<f32>, 8>(
    vec2<f32>(-0.7071,  0.7071),
    vec2<f32>( 0.0000,  0.9800),
    vec2<f32>( 0.7071,  0.7071),
    vec2<f32>( 0.9800,  0.0000),
    vec2<f32>( 0.7071, -0.7071),
    vec2<f32>( 0.0000, -0.9800),
    vec2<f32>(-0.7071, -0.7071),
    vec2<f32>(-0.9800,  0.0000)
);

const POISSON_16 = array<vec2<f32>, 16>(
    vec2<f32>(-0.94201624, -0.39906216),
    vec2<f32>( 0.94558609, -0.76890725),
    vec2<f32>(-0.09418410, -0.92938870),
    vec2<f32>( 0.34495938,  0.29387760),
    vec2<f32>(-0.91588581,  0.45771432),
    vec2<f32>(-0.81544232, -0.87912464),
    vec2<f32>(-0.38277543,  0.27676845),
    vec2<f32>( 0.97484398,  0.75648379),
    vec2<f32>( 0.44323325, -0.97511554),
    vec2<f32>( 0.53742981, -0.47373420),
    vec2<f32>(-0.26496911, -0.41893023),
    vec2<f32>( 0.79197514,  0.19090188),
    vec2<f32>(-0.24188840,  0.99706507),
    vec2<f32>(-0.81409955,  0.91437590),
    vec2<f32>( 0.19984126,  0.78641367),
    vec2<f32>( 0.14383161, -0.14100790)
);

// Deterministic Golden-Angle Vogel Disk sample (zero per-pixel blue-noise grain!)
fn vogel_disk_sample(sample_idx: i32, sample_count: i32, phi: f32) -> vec2<f32> {
    let golden_angle = 2.39996323;
    let r = sqrt((f32(sample_idx) + 0.5) / f32(sample_count));
    let theta = f32(sample_idx) * golden_angle + phi;
    return vec2<f32>(cos(theta), sin(theta)) * r;
}

fn sample_dir_cascade(
    cascade_idx: u32,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    sun_dir: vec3<f32>,
    px: vec2<i32>,
    filter_mode: u32
) -> vec2<f32> {
    let texel_world = select(light_u.dir_shadow_splits.z, light_u.dir_shadow_splits.w, cascade_idx > 0u);
    let nol = clamp(dot(n, sun_dir), 0.0, 1.0);
    let slope_scale = clamp(1.0 - nol, 0.0, 1.0);
    // Generous slope-adaptive normal & depth bias prevents 3DGS tangent-plane self-shadowing acne
    let normal_off = max(light_u.shadow_params.y * 1.25, texel_world * 1.65) * (0.65 + 1.65 * slope_scale);
    let biased_pos = world_pos + n * normal_off;

    let vp = light_u.dir_shadow_vp[cascade_idx];
    let clip = vp * vec4<f32>(biased_pos, 1.0);
    let ndc = clip.xyz / max(abs(clip.w), 1e-5);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return vec2<f32>(1.0, 0.0); // (vis, valid=0)
    }

    let atlas_dims = vec2<f32>(textureDimensions(dir_shadow_map));
    let half_w = atlas_dims.x * 0.5;
    let x_base = select(0.0, 0.5, cascade_idx > 0u);
    let atlas_uv = vec2<f32>(x_base + uv.x * 0.5, uv.y);
    let depth_bias = light_u.shadow_params.x * (1.25 + 2.5 * slope_scale);
    let cmp_z = clamp(ndc.z - depth_bias, 0.0, 1.0);

    // filter_mode: 0 = CrispPixelSnapped, 1 = BayerDithered, 2 = Soft Vogel PCF, 3 = Soft PCSS
    if (filter_mode == 0u) {
        let tx = clamp(
            vec2<i32>(floor(atlas_uv * atlas_dims)),
            vec2<i32>(i32(select(0.0, half_w, cascade_idx > 0u)), 0),
            vec2<i32>(i32(select(half_w - 1.0, atlas_dims.x - 1.0, cascade_idx > 0u)), i32(atlas_dims.y - 1.0))
        );
        let stored_z = textureLoad(dir_shadow_map, tx, 0);
        let vis = select(0.0, 1.0, cmp_z <= stored_z);
        return vec2<f32>(vis, 1.0);
    }

    let inv_dims = vec2<f32>(1.0 / atlas_dims.x, 1.0 / atlas_dims.y);
    let u_min = x_base + inv_dims.x;
    let u_max = x_base + 0.5 - inv_dims.x;

    if (filter_mode == 3u) {
        // Soft PCSS: deterministic Vogel blocker search + Gaussian-weighted Vogel PCF (zero blue-noise grain!)
        let tx_min = vec2<i32>(i32(select(0.0, half_w, cascade_idx > 0u)), 0);
        let tx_max = vec2<i32>(i32(select(half_w - 1.0, atlas_dims.x - 1.0, cascade_idx > 0u)), i32(atlas_dims.y - 1.0));
        let light_size = clamp(light_u.pcss_params.x, 0.001, 1.0);
        let depth_range = max(select(light_u.dir_shadow_depth_scale.x, light_u.dir_shadow_depth_scale.y, cascade_idx > 0u), 0.1);
        let depth_to_texels = max(select(light_u.dir_shadow_depth_scale.z, light_u.dir_shadow_depth_scale.w, cascade_idx > 0u), 0.1);
        let search_texels = clamp(light_size * 0.25 * (half_w / 1024.0) * (depth_to_texels / 32.0 + 64.0), 2.5, 24.0);
        var blocker_sum = 0.0;
        var blocker_count = 0u;
        for (var i = 0; i < 12; i = i + 1) {
            let off = vogel_disk_sample(i, 12, 0.35) * search_texels * inv_dims;
            let suv = vec2<f32>(clamp(atlas_uv.x + off.x, u_min, u_max), clamp(atlas_uv.y + off.y, inv_dims.y, 1.0 - inv_dims.y));
            let stx = clamp(vec2<i32>(floor(suv * atlas_dims)), tx_min, tx_max);
            let d = textureLoad(dir_shadow_map, stx, 0);
            if (d < cmp_z) {
                blocker_sum = blocker_sum + d;
                blocker_count = blocker_count + 1u;
            }
        }
        if (blocker_count == 0u) {
            return vec2<f32>(1.0, 1.0);
        }
        let avg_blocker = blocker_sum / f32(blocker_count);
        let blocker_dist_w = max(cmp_z - avg_blocker, 0.0) * depth_range;
        let min_tx = max(light_u.pcss_params.y, 1.5);
        let max_tx = max(light_u.pcss_params.z, min_tx);
        let penumbra_tx = clamp((blocker_dist_w * light_size / max(texel_world, 1e-4)), min_tx, max_tx);
        var sum_pcss = 0.0;
        var w_sum_pcss = 0.0;
        for (var i = 0; i < 16; i = i + 1) {
            let disk = vogel_disk_sample(i, 16, 0.0);
            let w = exp(-1.6 * dot(disk, disk));
            let off = disk * penumbra_tx * inv_dims;
            let suv = vec2<f32>(clamp(atlas_uv.x + off.x, u_min, u_max), clamp(atlas_uv.y + off.y, inv_dims.y, 1.0 - inv_dims.y));
            sum_pcss = sum_pcss + textureSampleCompareLevel(dir_shadow_map, shadow_cmp_sampler, suv, cmp_z) * w;
            w_sum_pcss = w_sum_pcss + w;
        }
        return vec2<f32>(sum_pcss / max(w_sum_pcss, 1e-4), 1.0);
    }

    if (filter_mode == 1u) {
        // Bayer 4x4 dithered pixel-art penumbra (deterministic 8-tap disc)
        var sum_b = 0.0;
        for (var i = 0; i < 8; i = i + 1) {
            let off = DISC_8[i] * 1.45 * inv_dims;
            let suv = vec2<f32>(clamp(atlas_uv.x + off.x, u_min, u_max), clamp(atlas_uv.y + off.y, inv_dims.y, 1.0 - inv_dims.y));
            sum_b = sum_b + textureSampleCompareLevel(dir_shadow_map, shadow_cmp_sampler, suv, cmp_z);
        }
        let pcf_b = sum_b * 0.125;
        let thresh = bayer4x4(px);
        let dithered = select(0.0, 1.0, pcf_b > thresh);
        return vec2<f32>(dithered, 1.0);
    }

    // filter_mode == 2u: Deterministic 16-tap Gaussian-Weighted Vogel Disk Soft PCF (zero noise!)
    let spread = 2.85;
    var sum = 0.0;
    var w_sum = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let disk = vogel_disk_sample(i, 16, 0.0);
        let w = exp(-1.65 * dot(disk, disk));
        let off = disk * spread * inv_dims;
        let suv = vec2<f32>(clamp(atlas_uv.x + off.x, u_min, u_max), clamp(atlas_uv.y + off.y, inv_dims.y, 1.0 - inv_dims.y));
        sum = sum + textureSampleCompareLevel(dir_shadow_map, shadow_cmp_sampler, suv, cmp_z) * w;
        w_sum = w_sum + w;
    }
    return vec2<f32>(sum / max(w_sum, 1e-4), 1.0);
}

// B3 Anisotropic Surfel Voxel Cone Soft Shadow (6-step smooth world-space volumetric penumbra)
fn eval_voxel_soft_shadow(world_pos: vec3<f32>, n: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    let strength = clamp(light_u.shadow_tint_voxel.w, 0.0, 1.0);
    if (strength <= 0.001) {
        return 1.0;
    }
    let local_vox = surfel_local_voxel_size(world_pos, light_u.surfel_cascades);
    let origin = world_pos + n * (local_vox * 1.15);
    let tan_half = 0.24;
    let max_dist = local_vox * 10.5;
    var dist = local_vox * 1.10;
    var occ = 0.0;

    for (var i = 0; i < 6; i = i + 1) {
        if (occ > 0.96 || dist >= max_dist) {
            break;
        }
        let diam = max(2.0 * dist * tan_half, local_vox);
        let dt = min(clamp(diam * 0.65, local_vox * 0.75, max_dist * 0.34), max_dist - dist);
        if (dt <= 1e-4) {
            break;
        }
        let sp = origin + sun_dir * (dist + 0.5 * dt);
        let s = sample_surfel_smooth_aniso(
            surfel_vol,
            linear_sampler,
            sp,
            -sun_dir,
            diam,
            light_u.surfel_cascades
        );
        let raw_a = clamp(s.a, 0.0, 0.99);
        let step_occ = 1.0 - pow(max(1.0 - raw_a, 1e-4), 1.15 * (dt / max(diam, local_vox)));
        let falloff = 1.0 - smoothstep(max_dist * 0.40, max_dist, dist + 0.5 * dt);
        occ = occ + (1.0 - occ) * step_occ * falloff;
        dist = dist + dt;
    }
    let soft_occ = smoothstep(0.05, 0.92, clamp(occ, 0.0, 1.0));
    return clamp(1.0 - soft_occ * strength, 0.30, 1.0);
}

fn eval_dir_shadow(world_pos: vec3<f32>, n: vec3<f32>, sun_dir: vec3<f32>, linear_depth: f32, px: vec2<i32>, dims: vec2<i32>) -> f32 {
    if (light_u.shadow_flags.x == 0u) {
        return 1.0;
    }
    let filter_mode = light_u.shadow_flags.y;
    let cascade_count = light_u.shadow_flags.z;
    var vis = 1.0;
    if (linear_depth <= light_u.dir_shadow_splits.x || cascade_count <= 1u) {
        let r0 = sample_dir_cascade(0u, world_pos, n, sun_dir, px, filter_mode);
        if (r0.y > 0.5) {
            vis = r0.x;
        } else if (cascade_count > 1u) {
            let r1 = sample_dir_cascade(1u, world_pos, n, sun_dir, px, filter_mode);
            vis = r1.x;
        }
    } else {
        let r1 = sample_dir_cascade(1u, world_pos, n, sun_dir, px, filter_mode);
        vis = r1.x;
    }

    let voxel_soft = eval_voxel_soft_shadow(world_pos, n, sun_dir);
    return vis * voxel_soft;
}

fn sample_local_shadow_slot(
    slot_id: u32,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    filter_mode: u32,
    px: vec2<i32>,
    clamp_edges: bool
) -> f32 {
    if (slot_id >= light_u.gi_flags.w) {
        return 1.0;
    }
    let slot = shadow_slots[slot_id];
    let biased = world_pos + n * max(light_u.shadow_params.y * 1.5, 0.04);
    let clip = slot.view_proj * vec4<f32>(biased, 1.0);
    if (clip.w <= 1e-4) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    var uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (clamp_edges) {
        uv = clamp(uv, vec2<f32>(0.004), vec2<f32>(0.996));
    } else if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99) {
        return 1.0;
    }
    let rect = slot.atlas_uv_rect;
    let atlas_uv = rect.xy + uv * rect.zw;
    let cmp_z = clamp(ndc.z - light_u.shadow_params.x * 1.85, 0.0, 1.0);

    if (filter_mode == 0u) {
        let dims = vec2<f32>(textureDimensions(local_shadow_atlas));
        let tx = clamp(vec2<i32>(floor(atlas_uv * dims)), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
        let stored_z = textureLoad(local_shadow_atlas, tx, 0);
        return select(0.0, 1.0, cmp_z <= stored_z);
    }

    let inv_atlas = 1.0 / max(f32(textureDimensions(local_shadow_atlas).x), 256.0);
    let uv_min = rect.xy + vec2<f32>(inv_atlas);
    let uv_max = rect.xy + rect.zw - vec2<f32>(inv_atlas);
    // Deterministic 8-tap Gaussian-weighted Vogel Disk Soft PCF for smooth local light shadows
    var sum = 0.0;
    var w_sum = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let disk = vogel_disk_sample(i, 8, 0.25);
        let w = exp(-1.5 * dot(disk, disk));
        let off = disk * 2.4 * inv_atlas;
        let suv = clamp(atlas_uv + off, uv_min, uv_max);
        sum = sum + textureSampleCompareLevel(local_shadow_atlas, shadow_cmp_sampler, suv, cmp_z) * w;
        w_sum = w_sum + w;
    }
    let pcf = sum / max(w_sum, 1e-4);
    if (filter_mode == 1u) {
        return select(0.0, 1.0, pcf > bayer4x4(px));
    }
    return pcf;
}

fn eval_local_shadow(l: GpuLight, kind: u32, base_slot: u32, world_pos: vec3<f32>, n: vec3<f32>, filter_mode: u32, px: vec2<i32>) -> f32 {
    if (light_u.shadow_flags.x == 0u || base_slot == 0xFFu) {
        return 1.0;
    }
    if (kind == 1u) {
        return sample_local_shadow_slot(base_slot, world_pos, n, filter_mode, px, false);
    }
    if (kind == 0u) {
        let d = world_pos - l.pos_inv_radius.xyz;
        let ad = abs(d);
        var face = 0u;
        if (ad.x >= ad.y && ad.x >= ad.z) {
            face = select(1u, 0u, d.x >= 0.0);
        } else if (ad.y >= ad.z) {
            face = select(3u, 2u, d.y >= 0.0);
        } else {
            face = select(5u, 4u, d.z >= 0.0);
        }
        return sample_local_shadow_slot(base_slot + face, world_pos, n, filter_mode, px, true);
    }
    return 1.0;
}

// UE 5.9 DeferredLightingCommon.ush `GetLocalLightAttenuation` + SphereHorizonCosWrap
fn compute_cluster_id(uv: vec2<f32>, linear_depth: f32) -> u32 {
    let dims = light_u.cluster_dims;
    let cx = clamp(u32(floor(uv.x * f32(dims.x))), 0u, dims.x - 1u);
    let cy = clamp(u32(floor(uv.y * f32(dims.y))), 0u, dims.y - 1u);
    let near = max(cam.params.y, 1e-3);
    let far = max(cam.params.z, near + 0.1);
    let is_ortho = cam.params.x > 0.5;
    var slice_f: f32;
    if (is_ortho) {
        slice_f = ((linear_depth - near) / max(far - near, 1e-4)) * f32(dims.z);
    } else {
        slice_f = (log(max(linear_depth, near) / near) / log(max(far / near, 1.0001))) * f32(dims.z);
    }
    let cz = clamp(u32(floor(slice_f)), 0u, dims.z - 1u);
    return cz * (dims.x * dims.y) + cy * dims.x + cx;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));

    let alb_a = textureLoad(gbuf_albedo, px, 0);
    if (alb_a.a < 0.08) {
        if (light_u.sky_horizon.w > 0.5 && light_u.sky_zenith.w > 1e-4) {
            let vw = cam.viewport_focal.x;
            let vh = cam.viewport_focal.y;
            let fx = max(cam.viewport_focal.z, 1e-4);
            let fy = max(cam.viewport_focal.w, 1e-4);
            let is_ortho = cam.params.x > 0.5;
            let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
            let ndc_x = (in.uv.x * 2.0 - 1.0) - jit_ndc.x;
            let ndc_y = (1.0 - in.uv.y * 2.0) - jit_ndc.y;
            let view_ray = select(
                normalize(vec3<f32>(ndc_x * 0.5 * vw / fx, ndc_y * 0.5 * vh / fy, -1.0)),
                vec3<f32>(0.0, 0.0, -1.0),
                is_ortho
            );
            let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
            let ray_w = normalize(transpose(r) * view_ray);
            let sky_y = clamp(ray_w.y, -1.0, 1.0);
            var sky_bg: vec3<f32>;
            if (sky_y >= 0.0) {
                sky_bg = mix(light_u.sky_horizon.rgb, light_u.sky_zenith.rgb, pow(sky_y, 0.55));
            } else {
                sky_bg = mix(light_u.sky_horizon.rgb, light_u.sky_ground.rgb, pow(-sky_y, 0.65));
            }
            return vec4<f32>(max(sky_bg * light_u.sky_zenith.w, vec3<f32>(0.0)), 1.0);
        }
        return vec4<f32>(style.bg_ambient.rgb, 1.0);
    }

    let oct_n = textureLoad(gbuf_normal, px, 0).xy;
    let depth = textureLoad(gbuf_depth, px, 0).r;
    let pbr_u = textureLoad(gbuf_pbr, px, 0);
    let mat_kind = textureLoad(gbuf_mat_kind, px, 0).xy;

    let debug_mode = style.counts_debug.z;
    let show_mask = light_u.debug_flags.x;
    let ovr_mask = light_u.debug_flags.y;
    let show_sun = (show_mask & 1u) != 0u;
    let show_local = (show_mask & 2u) != 0u;
    let show_emissive = (show_mask & 128u) != 0u;

    let is_clay = debug_mode == 17u;
    let is_lighting_only = debug_mode == 29u;
    let is_detail_lighting = debug_mode == 30u;
    let force_neutral_albedo = is_detail_lighting || ((ovr_mask & 1u) != 0u);

    let raw_albedo = alb_a.rgb / max(alb_a.a, 0.12);
    var albedo = raw_albedo;
    if (is_clay) {
        albedo = vec3<f32>(0.55, 0.55, 0.55);
    } else if (is_lighting_only) {
        albedo = vec3<f32>(0.50, 0.50, 0.50);
    } else if (force_neutral_albedo) {
        albedo = vec3<f32>(0.18, 0.18, 0.18);
    }

    let n = decode_octahedral_normal(oct_n);
    var rough = select(f32(pbr_u.r) / 255.0, 0.72, is_clay || is_lighting_only);
    var metal = select(f32(pbr_u.g) / 255.0, 0.0, is_clay || is_lighting_only);
    if ((ovr_mask & 2u) != 0u) {
        rough = light_u.debug_params.y;
    }
    if ((ovr_mask & 4u) != 0u) {
        metal = light_u.debug_params.z;
    }
    let ao = f32(pbr_u.b) / 255.0;
    let raw_shading_model = pbr_u.a & 0xFu;
    let shading_model = select(raw_shading_model, SHADING_DEFAULT_LIT, is_clay || is_lighting_only || is_detail_lighting);

    let mat_len = arrayLength(&materials);
    let mat_id = select(0u, mat_kind.x, mat_kind.x < mat_len);
    var mat = materials[mat_id];
    if (mat_kind.x == MAT_ID_NEUTRAL_SURFACE) {
        mat = neutral_default_material();
    }
    let raw_emissive = select(vec3<f32>(0.0), mat.emissive_sss.xyz, show_emissive);
    let emissive = select(raw_emissive, raw_emissive * 0.35, is_clay);

    // 35 = Emissive only debug view
    if (debug_mode == 35u) {
        return vec4<f32>(max(mat.emissive_sss.xyz, vec3<f32>(0.0)), 1.0);
    }

    if (!is_clay && !is_lighting_only && !is_detail_lighting && shading_model == SHADING_UNLIT) {
        if (debug_mode == 18u || debug_mode == 19u || debug_mode == 20u) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        return vec4<f32>(albedo + emissive, 1.0);
    }

    let px_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let world_pos = reconstruct_world_pos(px_uv, depth);
    let v = compute_view_dir(world_pos);
    let r_vec = reflect(-v, n);
    let sun_dir = normalize(style.sun_relight.xyz);

    let surf = build_surface_pbr(albedo, rough, metal, ao, shading_model, mat);

    // 1. Directional Sun + B3 Hybrid 3DGS Shadows + Phase 3 4-Moment MBOIT Volumetric Shadows
    let sun_vol_vis = sample_vol_shadow_for_light(0xFFFFu, world_pos);
    let sun_vis = eval_dir_shadow(world_pos, n, sun_dir, depth, px, dims) * sun_vol_vis;
    let sun_bxdf = eval_ue5_direct_bxdf_area(surf, n, v, sun_dir, sun_dir, 0.0);
    let sun_cookie = eval_dir_cookie(world_pos);
    let sun_radiance = style.sun_color.rgb * style.sun_color.w * sun_cookie * PI;
    var direct_diff = vec3<f32>(0.0);
    var direct_spec = vec3<f32>(0.0);
    var direct_trans = vec3<f32>(0.0);
    if (show_sun) {
        direct_diff = sun_bxdf.diffuse * sun_radiance * sun_vis;
        direct_spec = sun_bxdf.specular * sun_radiance * sun_vis;
        direct_trans = sun_bxdf.transmission * sun_radiance * mix(0.35, 1.0, sun_vis);
    }

    // 2. A3 3D Clustered Froxel Local Lights (Point / Spot / Rect)
    let cid = compute_cluster_id(px_uv, depth);
    let count = min(cluster_counts[cid], light_u.cluster_dims.w);
    let base_off = cid * light_u.cluster_dims.w;
    let filter_mode = light_u.shadow_flags.y;

    // 21 = CSM Shadow Cascades debug visualization
    if (debug_mode == 21u) {
        var casc_col = vec3<f32>(0.92, 0.30, 0.30); // Outside CSM
        if (depth <= light_u.dir_shadow_splits.x) {
            casc_col = vec3<f32>(0.25, 0.88, 0.43); // Cascade 0 (Near)
        } else if (depth <= light_u.dir_shadow_splits.y) {
            casc_col = vec3<f32>(0.28, 0.62, 1.00); // Cascade 1 (Far)
        }
        return vec4<f32>(casc_col * mix(0.30, 1.0, sun_vis), sun_vis);
    }

    // 22 = Froxel Local Light Complexity heatmap
    if (debug_mode == 22u) {
        let fc = f32(count);
        var heat = vec3<f32>(0.08, 0.16, 0.47); // 0 lights
        if (fc >= 12.0) {
            heat = vec3<f32>(1.0, 0.94, 1.0);
        } else if (fc >= 6.0) {
            let t = clamp((fc - 6.0) / 6.0, 0.0, 1.0);
            heat = mix(vec3<f32>(0.92, 0.29, 0.16), vec3<f32>(1.0, 0.94, 1.0), t);
        } else if (fc >= 3.0) {
            let t = clamp((fc - 3.0) / 3.0, 0.0, 1.0);
            heat = mix(vec3<f32>(0.92, 0.78, 0.18), vec3<f32>(0.92, 0.29, 0.16), t);
        } else if (fc >= 1.0) {
            let t = clamp((fc - 1.0) / 2.0, 0.0, 1.0);
            heat = mix(vec3<f32>(0.12, 0.69, 0.37), vec3<f32>(0.92, 0.78, 0.18), t);
        }
        return vec4<f32>(heat, sun_vis);
    }

    if (show_local) {
        for (var i = 0u; i < count; i = i + 1u) {
            let li = cluster_indices[base_off + i];
            let l = lights[li];
            let inv_r = l.pos_inv_radius.w;
            if (inv_r <= 0.0) {
                continue;
            }
            let packed = bitcast<u32>(l.dir_type_flags.w);
            let kind = packed & 0xFu;
            let base_slot = (packed >> 4u) & 0xFFu;

            var to_light = l.pos_inv_radius.xyz - world_pos;
            var l_rad = l.color_intensity.rgb * PI;
            var l_spec = vec3<f32>(0.0);
            var spec_a2_light = 0.0;
            var has_rect_spec = false;

            // Rect area light: diffuse closest point + reflection-ray MRP specular (Karis / UE 5.9)
            if (kind == 2u) {
                let l_dir = normalize(l.dir_type_flags.xyz);
                let up_h = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(l_dir.y) < 0.96);
                let rt_x = normalize(cross(up_h, l_dir));
                let rt_y = cross(l_dir, rt_x);
                let half_w = f32((packed >> 16u) & 0xFFu) / 20.0;
                let half_h = f32((packed >> 24u) & 0xFFu) / 20.0;

                let rel = world_pos - l.pos_inv_radius.xyz;
                let plane_dist = dot(rel, l_dir);
                if (plane_dist <= 0.0) {
                    continue;
                }
                let cx = clamp(dot(rel, rt_x), -half_w, half_w);
                let cy = clamp(dot(rel, rt_y), -half_h, half_h);
                let closest = l.pos_inv_radius.xyz + rt_x * cx + rt_y * cy;
                to_light = closest - world_pos;

                // Intersect reflection ray `r_vec` with the emitter plane and clamp to rect bounds (MRP)
                let r_dot_ld = dot(r_vec, l_dir);
                let t_hit = plane_dist / max(-r_dot_ld, 0.05);
                let hit_rel = rel + r_vec * t_hit;
                let sx = clamp(dot(hit_rel, rt_x), -half_w, half_w);
                let sy = clamp(dot(hit_rel, rt_y), -half_h, half_h);
                let closest_spec = l.pos_inv_radius.xyz + rt_x * sx + rt_y * sy;
                let to_spec = closest_spec - world_pos;
                let to_spec_len_sq = dot(to_spec, to_spec);
                if (to_spec_len_sq > 1e-8) {
                    l_spec = to_spec * inverseSqrt(to_spec_len_sq);
                    has_rect_spec = true;
                }
                let center_dist_sq = max(dot(rel, rel), 0.1);
                let cos_light = clamp(plane_dist * inverseSqrt(center_dist_sq), 0.1, 1.0);
                let rect_area = max(4.0 * half_w * half_h, 0.01);
                let solid_angle = clamp((rect_area * cos_light) / center_dist_sq, 1e-4, 2.0 * PI);
                spec_a2_light = clamp(solid_angle / (4.0 * PI), 0.0, 0.5);
                l_rad = l_rad * cos_light;
            }

            let dist_sq = dot(to_light, to_light);
            let dist = sqrt(max(dist_sq, 1e-6));
            if (dist * inv_r >= 1.0) {
                continue;
            }
            let l_vec = to_light / dist;

            var atten = eval_local_light_attenuation(
                dist_sq,
                inv_r,
                l.color_intensity.w,
                l.spot_params.z,
                l.spot_params.w > 0.5
            );

            // Spot angular cone attenuation (UE 5.9 GetSpotAttenuation)
            if (kind == 1u) {
                let cos_theta = dot(-l_vec, normalize(l.dir_type_flags.xyz));
                let spot_t = clamp((cos_theta - l.spot_params.x) * l.spot_params.y, 0.0, 1.0);
                atten = atten * (spot_t * spot_t);
            }

            if (atten <= 1e-5) {
                continue;
            }

            let l_vis = eval_local_shadow(l, kind, base_slot, world_pos, n, filter_mode, px)
                * sample_vol_shadow_for_light(li, world_pos);
            if (l_vis <= 1e-4) {
                continue;
            }

            // Representative sphere MRP + alpha^2 energy normalization for Point/Spot lights (Karis / UE 5.9)
            if (!has_rect_spec) {
                l_spec = l_vec;
                let source_r = l.color_intensity.w;
                if (kind != 2u && source_r > 0.001) {
                    let proj = max(dot(to_light, r_vec), 0.0);
                    let c2r = proj * r_vec - to_light;
                    let c2r_len_sq = dot(c2r, c2r);
                    let closest_pt = to_light + c2r * clamp(source_r * inverseSqrt(max(c2r_len_sq, 1e-8)), 0.0, 1.0);
                    let cp_len_sq = dot(closest_pt, closest_pt);
                    if (cp_len_sq > 1e-8) {
                        l_spec = closest_pt * inverseSqrt(cp_len_sq);
                    }
                    let sin_alpha = clamp(source_r / max(dist, source_r + 0.01), 0.0, 0.999);
                    spec_a2_light = 0.25 * sin_alpha * sin_alpha;
                }
            }

            let bxdf = eval_ue5_direct_bxdf_area(surf, n, v, l_vec, l_spec, spec_a2_light);
            let w_rad = l_rad * (atten * l_vis);
            direct_diff = direct_diff + bxdf.diffuse * w_rad;
            direct_spec = direct_spec + bxdf.specular * w_rad;
            direct_trans = direct_trans + bxdf.transmission * w_rad;
        }
    }

    // 18 = DirectLighting (Total), 19 = DirectDiffuse, 20 = DirectSpecular
    if (debug_mode == 18u) {
        return vec4<f32>(max(direct_diff + direct_spec + direct_trans, vec3<f32>(0.0)), sun_vis);
    }
    if (debug_mode == 19u) {
        return vec4<f32>(max(direct_diff + direct_trans, vec3<f32>(0.0)), sun_vis);
    }
    if (debug_mode == 20u) {
        return vec4<f32>(max(direct_spec, vec3<f32>(0.0)), sun_vis);
    }

    let direct_rgb = direct_diff + direct_spec + direct_trans;
    return vec4<f32>(max(direct_rgb + emissive, vec3<f32>(0.0)), sun_vis);
}
