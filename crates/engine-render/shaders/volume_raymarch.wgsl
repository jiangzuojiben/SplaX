// Prepended with `common/volume_sample.wgsl`.
// Phase 2 Smolder Volumetric Raymarch Pass (`@workgroup_size(8, 8, 1)`):
// - Consumes 8x8 TileSegmentGpu (up to 4 overlapping volumes, <= 7 tight segments)
// - Exact `gbuf_depth` opaque termination
// - 4x4 Adaptive Sampling Groups in workgroup shared memory (Full -> Half -> Quarter lighting share + Blue Noise lerp)
// - Full Direct Lighting from 16x9x16 Clustered Froxel Light Grid (Sun + Point + Spot + Rect)
// - Dual-Lobe Henyey-Greenstein Phase + Multi-Scattering Octave + Physical Blackbody Fire Emission
// - Indirect GI from 32^3 4-Mip Surfel Radiance Volume * GI Occlusion Grid + Sky L2 SH
// - Dual-Mode Pixel / HD-2D Fusion (`out_scene_hdr` for Pixelized + `out_smooth_vol` for SmoothHdr)
// - Reserved Phase 3 (4-Moment MBOIT VolShadow), Phase 4 (Froxel VolFog), Phase 5 (DynamicSim 3D) slots!

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct GpuLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_type_flags: vec4<f32>,
    spot_params: vec4<f32>,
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
};

// Group 0: Uniforms + 7/8 Storage Buffers (strictly <= wgpu Limits::default()!)
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> vol_u: VolumePassUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
@group(0) @binding(3) var<storage, read> volumes: array<VolumeInstanceGpu>;
@group(0) @binding(4) var<storage, read> tile_segments: array<TileSegmentGpu>;
@group(0) @binding(5) var<storage, read> vol_sparse_u32: array<u32>;
@group(0) @binding(6) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(7) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(8) var<storage, read> cluster_indices: array<u32>;
@group(0) @binding(9) var<storage, read> vol_shadow_slots: array<VolShadowSlotGpu>;

// Group 1: 8/16 Sampled Textures + 1 Sampler + 3/4 Storage Textures
@group(1) @binding(0) var scene_hdr_in: texture_2d<f32>;
@group(1) @binding(1) var gbuf_depth: texture_2d<f32>;
@group(1) @binding(2) var surfel_vol: texture_3d<f32>;
@group(1) @binding(3) var blue_noise: texture_2d<f32>;
@group(1) @binding(4) var linear_sampler: sampler;
@group(1) @binding(5) var vol_shadow_m0_atlas: texture_2d<f32>;
@group(1) @binding(6) var vol_shadow_m14_atlas: texture_2d<f32>;
@group(1) @binding(7) var volfog_integrated_3d: texture_3d<f32>;
@group(1) @binding(8) var sim_density_3d: texture_3d<f32>;
@group(1) @binding(9) var out_scene_hdr: texture_storage_2d<rgba16float, write>;
@group(1) @binding(10) var out_smooth_vol: texture_storage_2d<rgba16float, write>;
@group(1) @binding(11) var out_vol_debug: texture_storage_2d<rgba16float, write>;

// 4x4 Adaptive Sampling Groups LDS (4 sub-groups inside the 8x8 workgroup)
var<workgroup> wg_light_cache: array<vec4<f32>, 64>;
var<workgroup> wg_group_max_t: array<atomic<u32>, 4>;
var<workgroup> wg_seg_depths: array<f32, 8>;

fn compute_camera_ray(uv: vec2<f32>) -> array<vec3<f32>, 2> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let is_ortho = cam.params.x > 0.5;

    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let rt = transpose(r);
    let t = cam.view[3].xyz;

    var ro_view: vec3<f32>;
    var rd_view: vec3<f32>;
    if (is_ortho) {
        ro_view = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), 0.0);
        rd_view = vec3<f32>(0.0, 0.0, -1.0);
    } else {
        ro_view = vec3<f32>(0.0);
        rd_view = normalize(vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -1.0));
    }
    return array<vec3<f32>, 2>(rt * (ro_view - t), normalize(rt * rd_view));
}

fn linear_depth_to_ray_t(uv: vec2<f32>, linear_depth: f32) -> f32 {
    if (cam.params.x > 0.5) {
        return linear_depth;
    }
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let dir_v = normalize(vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -1.0));
    return linear_depth / max(-dir_v.z, 1e-4);
}

// Unpack 4-bit nibble from unified `vol_sparse_u32`
fn unpack_sparse_nibble(base_word: u32, li: u32) -> f32 {
    let w = vol_sparse_u32[base_word + (li >> 3u)];
    return f32((w >> ((li & 7u) * 4u)) & 0xFu) / 15.0;
}

// Sample Smolder 5x5x5 (+1 halo) 4-bit Sparse Brick + 8x8x8 GI Occlusion Grid
fn sample_sparse_brick_volume(vol: VolumeInstanceGpu, lp: vec3<f32>) -> vec3<f32> {
    if (vol.meta_flags.w == 0u || any(abs(lp) > vec3<f32>(0.5))) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let uvw = clamp(lp + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let vdims = vec3<f32>(f32(vol.grid_dims_a.x), f32(vol.grid_dims_a.y), f32(vol.grid_dims_a.z));
    let fcoord = clamp(uvw * vdims - vec3<f32>(0.5), vec3<f32>(0.0), vdims - vec3<f32>(1.0));
    let icoord = vec3<u32>(floor(fcoord));
    let frac = fcoord - vec3<f32>(icoord);

    let bdims = vol.grid_dims_b.xyz;
    let bcoord = min(icoord >> vec3<u32>(2u), bdims - vec3<u32>(1u));
    let ind_i = vol.sparse_offsets.y + (bcoord.z * bdims.y + bcoord.y) * bdims.x + bcoord.x;
    let brick_idx = vol_sparse_u32[ind_i];
    if (brick_idx == VOL_EMPTY_BRICK) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }

    let lcoord = icoord & vec3<u32>(3u);
    let meta_base = vol.sparse_offsets.w + brick_idx * 2u;
    let d_mm = vol_sparse_u32[meta_base];
    let t_mm = vol_sparse_u32[meta_base + 1u];
    let d_min = f32(d_mm & 0xFFFFu) / 65535.0;
    let d_max = f32((d_mm >> 16u) & 0xFFFFu) / 65535.0;

    let d_base = vol.grid_dims_a.w + brick_idx * 16u;
    let li000 = (lcoord.z * 5u + lcoord.y) * 5u + lcoord.x;
    let d000 = unpack_sparse_nibble(d_base, li000);
    let d100 = unpack_sparse_nibble(d_base, li000 + 1u);
    let d010 = unpack_sparse_nibble(d_base, li000 + 5u);
    let d110 = unpack_sparse_nibble(d_base, li000 + 6u);
    let d001 = unpack_sparse_nibble(d_base, li000 + 25u);
    let d101 = unpack_sparse_nibble(d_base, li000 + 26u);
    let d011 = unpack_sparse_nibble(d_base, li000 + 30u);
    let d111 = unpack_sparse_nibble(d_base, li000 + 31u);

    let dx00 = mix(d000, d100, frac.x);
    let dx10 = mix(d010, d110, frac.x);
    let dx01 = mix(d001, d101, frac.x);
    let dx11 = mix(d011, d111, frac.x);
    let d_q = mix(mix(dx00, dx10, frac.y), mix(dx01, dx11, frac.y), frac.z);
    let density = mix(d_min, d_max, d_q);

    var temp = 0.0;
    let has_temp = ((vol.meta_flags.z >> 16u) & 4u) != 0u;
    if (has_temp && t_mm != 0u) {
        let t_min = f32(t_mm & 0xFFFFu) / 65535.0;
        let t_max = f32((t_mm >> 16u) & 0xFFFFu) / 65535.0;
        let t_base = vol.grid_dims_a.w + (vol.meta_flags.w + brick_idx) * 16u;
        let t000 = unpack_sparse_nibble(t_base, li000);
        let t100 = unpack_sparse_nibble(t_base, li000 + 1u);
        let t010 = unpack_sparse_nibble(t_base, li000 + 5u);
        let t110 = unpack_sparse_nibble(t_base, li000 + 6u);
        let t001 = unpack_sparse_nibble(t_base, li000 + 25u);
        let t101 = unpack_sparse_nibble(t_base, li000 + 26u);
        let t011 = unpack_sparse_nibble(t_base, li000 + 30u);
        let t111 = unpack_sparse_nibble(t_base, li000 + 31u);
        let tx00 = mix(t000, t100, frac.x);
        let tx10 = mix(t010, t110, frac.x);
        let tx01 = mix(t001, t101, frac.x);
        let tx11 = mix(t011, t111, frac.x);
        let t_q = mix(mix(tx00, tx10, frac.y), mix(tx01, tx11, frac.y), frac.z);
        temp = mix(t_min, t_max, t_q);
    }

    // 8x8x8-brick GI Occlusion Grid lookup
    let gdims = max(vol.gi_occ_dims.xyz, vec3<u32>(1u));
    let gc = min(vec3<u32>(floor(uvw * vec3<f32>(gdims))), gdims - vec3<u32>(1u));
    let occ_byte_idx = (gc.z * gdims.y + gc.y) * gdims.x + gc.x;
    let occ_word = vol_sparse_u32[vol.sparse_offsets.z + (occ_byte_idx >> 2u)];
    let gi_occ = f32((occ_word >> ((occ_byte_idx & 3u) * 8u)) & 0xFFu) / 255.0;

    return vec3<f32>(density, temp, clamp(gi_occ, 0.12, 1.0));
}

// Unified 3-tier volume sampler (Procedural | SparseBrick | DynamicSim 3D atlas)
fn sample_volume_at_world(vol: VolumeInstanceGpu, world_pos: vec3<f32>, time: f32) -> vec3<f32> {
    let lp = (vol.world_to_local * vec4<f32>(world_pos, 1.0)).xyz;
    if (any(abs(lp) > vec3<f32>(0.5))) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let kind = vol.meta_flags.x;
    if (kind == VOL_SOURCE_PROCEDURAL) {
        return vol_sample_procedural(vol, lp, time);
    }
    if (kind == VOL_SOURCE_SPARSE_BRICK) {
        return sample_sparse_brick_volume(vol, lp);
    }
    // Phase 5 DynamicSim: 4 stacked Z-slices in sim_density_3d (32x32x128)
    let slot = f32(min(vol.meta_flags.y, 3u));
    let uvw_local = clamp(lp + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let atlas_z = (slot + clamp(uvw_local.z, 0.015, 0.985)) * 0.25;
    let dt = textureSampleLevel(sim_density_3d, linear_sampler, vec3<f32>(uvw_local.x, uvw_local.y, atlas_z), 0.0);
    let gi_occ = clamp(0.35 + 0.65 * (length(lp) * 2.0), 0.2, 1.0);
    return vec3<f32>(max(dt.r, 0.0), max(dt.g, 0.0), gi_occ);
}

// Evaluate Sky L2 SH isotropic ambient for volumetrics (DC band + gentle vertical tint)
fn eval_sky_ambient_vol(world_pos: vec3<f32>) -> vec3<f32> {
    let sky_int = light_u.sky_zenith.w * light_u.gi_weights.w;
    if (sky_int <= 1e-4) {
        return vec3<f32>(0.22, 0.27, 0.36);
    }
    let sky_avg = (light_u.sky_zenith.rgb * 0.35 + light_u.sky_horizon.rgb * 0.45 + light_u.sky_ground.rgb * 0.20)
        * sky_int;
    return max(sky_avg, vec3<f32>(0.0));
}

// Sample CodeClaw 32^3 4-Mip Surfel Radiance Volume for multi-bounce color bleeding into smoke/clouds!
fn eval_surfel_gi_vol(world_pos: vec3<f32>) -> vec3<f32> {
    let bmin = light_u.surfel_bounds.xyz;
    let grid_size = light_u.surfel_bounds.w;
    if (grid_size <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let uvw = (world_pos - bmin) / grid_size;
    if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
        return vec3<f32>(0.0);
    }
    let rad1 = textureSampleLevel(surfel_vol, linear_sampler, uvw, 1.0).rgb;
    let rad2 = textureSampleLevel(surfel_vol, linear_sampler, uvw, 2.0).rgb;
    return (rad1 * 0.6 + rad2 * 0.4) * light_u.gi_weights.x;
}

// Compute 16x9x16 Clustered Froxel index matching `cluster_froxel.wgsl`
fn cluster_index_for_world(uv: vec2<f32>, world_pos: vec3<f32>) -> u32 {
    let view_p = (cam.view * vec4<f32>(world_pos, 1.0)).xyz;
    let lin_z = max(-view_p.z, 0.05);
    let nx = light_u.cluster_dims.x;
    let ny = light_u.cluster_dims.y;
    let nz = light_u.cluster_dims.z;
    let cx = min(u32(clamp(uv.x, 0.0, 0.9999) * f32(nx)), nx - 1u);
    let cy = min(u32(clamp(uv.y, 0.0, 0.9999) * f32(ny)), ny - 1u);
    let near_p = max(cam.params.y, 0.05);
    let far_p = max(cam.params.z, near_p + 1.0);
    var cz_f: f32;
    if (cam.params.x > 0.5) {
        cz_f = clamp((lin_z - near_p) / (far_p - near_p), 0.0, 0.9999) * f32(nz);
    } else {
        cz_f = clamp(log(max(lin_z, near_p) / near_p) / log(far_p / near_p), 0.0, 0.9999) * f32(nz);
    }
    let cz = min(u32(cz_f), nz - 1u);
    return (cz * ny + cy) * nx + cx;
}

// Phase 3 4-Moment MBOIT Volumetric Shadow Lookup (returns 1.0 in Phase 2 when no slots active)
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
            // Omni Octahedral projection (Smolder Slide 45)
            let dvec = world_pos - sl.light_pos_range.xyz;
            let dist = length(dvec);
            let range = max(sl.light_pos_range.w, 0.1);
            if (dist >= range) {
                return 1.0;
            }
            let n = dvec / max(dist, 1e-5);
            let l1 = abs(n.x) + abs(n.y) + abs(n.z);
            var oct = n.xz / max(l1, 1e-5);
            if (n.y < 0.0) {
                let sgn = vec2<f32>(select(-1.0, 1.0, oct.x >= 0.0), select(-1.0, 1.0, oct.y >= 0.0));
                oct = (vec2<f32>(1.0) - abs(oct.yx)) * sgn;
            }
            uv = oct * 0.5 + vec2<f32>(0.5);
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
        let atlas_uv = sl.atlas_rect.xy + clamp(uv, vec2<f32>(0.005), vec2<f32>(0.995)) * sl.atlas_rect.zw;
        // Step 1: Two-step Early-Out on 0th moment (Smolder Slide 43)
        let b0 = textureSampleLevel(vol_shadow_m0_atlas, linear_sampler, atlas_uv, 0.0).r;
        if (b0 < 1e-4) {
            return 1.0;
        }
        // Step 2: Hardware bilinear sample of 4 normalized power moments (no PCF needed!)
        let b = textureSampleLevel(vol_shadow_m14_atlas, linear_sampler, atlas_uv, 0.0);
        // 4-Moment MBOIT transmittance bound (monotone Hamburger / Chebyshev-4 blend)
        let z = depth01;
        let mean = clamp(b.x, 0.0, 1.0);
        let var_z = max(b.y - mean * mean, 1e-4);
        let sigma = sqrt(var_z);
        // Smooth moment CDF + higher-order skewness correction from b.z / b.w
        let dz = z - mean;
        let skew = clamp((b.z - 3.0 * mean * b.y + 2.0 * mean * mean * mean) / max(var_z * sigma, 1e-4), -2.0, 2.0);
        let z_eff = (dz / max(sigma, 0.04)) - 0.12 * skew;
        let cdf_gauss = 1.0 / (1.0 + exp(-1.7 * z_eff));
        let cdf_cheb = select(
            var_z / (var_z + dz * dz),
            1.0 - var_z / (var_z + dz * dz),
            dz >= 0.0
        );
        let frac = clamp(mix(cdf_gauss, cdf_cheb, 0.35), 0.0, 1.0);
        return exp(-b0 * frac);
    }
    return 1.0;
}

// Quick 2-tap analytical self-shadow fallback when Phase 3 shadow maps are disabled
fn eval_quick_self_shadow(vol: VolumeInstanceGpu, world_pos: vec3<f32>, light_dir: vec3<f32>, time: f32) -> f32 {
    if ((vol_u.counts.z & 4u) != 0u) {
        return 1.0;
    }
    let step_w = max(vol.scroll_step.w * 2.2, 0.12);
    let s1 = sample_volume_at_world(vol, world_pos + light_dir * step_w, time).x;
    let s2 = sample_volume_at_world(vol, world_pos + light_dir * (step_w * 2.6), time).x;
    let tau = (s1 * 0.65 + s2 * 0.55) * vol.albedo_density.w * step_w * 1.4;
    return exp(-tau);
}

// Evaluate Full Direct + Indirect Volumetric Scattering at `world_pos`
fn eval_volume_lighting(
    uv: vec2<f32>,
    world_pos: vec3<f32>,
    rd: vec3<f32>,
    phase: vec4<f32>,
    gi_occ: f32,
    sun_self_vis: f32,
    receive_shadows: bool
) -> vec3<f32> {
    var in_scatter = vec3<f32>(0.0);
    let ms = phase.w;

    // `light_u.gi_flags.z == local_light_count`; directional Sun sentinel sits at `lights[local_count]`.
    let local_count = light_u.gi_flags.z;

    // 1. Directional Sun Light (sentinel stored at `lights[local_count]` by `lighting.rs`)
    if (local_count < arrayLength(&lights)) {
        let sun_l = lights[local_count];
        if (sun_l.color_intensity.w > 1e-4) {
            let sun_dir = normalize(sun_l.dir_type_flags.xyz);
            let cos_t = dot(rd, sun_dir);
            // Scale 4*pi-normalized HG phase by 4.0 so isotropic scattering matches Lambertian PBR (1/pi) exposure!
            let p1 = vol_eval_dual_lobe_phase(cos_t, phase) * 4.0;
            let p2 = mix(p1, 1.0 / VOL_PI, 0.65); // multi-scattering octave
            var vis = sun_self_vis;
            if (receive_shadows) {
                vis = vis * sample_vol_shadow_for_light(0xFFFFu, world_pos);
            }
            let sun_rad = sun_l.color_intensity.rgb;
            let energy = vis * p1 + pow(vis, 0.35) * p2 * ms * 0.65;
            in_scatter = in_scatter + sun_rad * energy;
        }
    }

    // 2. All Local Lights in 16x9x16 Clustered Froxel Grid (Point, Spot, Rect)
    if (local_count > 0u) {
        let c_idx = cluster_index_for_world(uv, world_pos);
        let c_count = min(cluster_counts[c_idx], 32u);
        let base_off = c_idx * 32u;
        for (var k = 0u; k < c_count; k = k + 1u) {
            let li = cluster_indices[base_off + k];
            if (li >= local_count) {
                continue;
            }
            let l = lights[li];
            let to_l = l.pos_inv_radius.xyz - world_pos;
            let dist_sq = dot(to_l, to_l);
            let inv_r = l.pos_inv_radius.w;
            let d_over_r2 = dist_sq * inv_r * inv_r;
            if (d_over_r2 >= 1.0) {
                continue;
            }
            let dist = sqrt(max(dist_sq, 1e-4));
            let l_dir = to_l / dist;
            let win = max(1.0 - d_over_r2 * d_over_r2, 0.0);
            var atten = (win * win) / (dist_sq + 0.15);

            let packed_bits = bitcast<u32>(l.dir_type_flags.w);
            let l_kind = packed_bits & 0xFu;
            if (l_kind == 1u) {
                // Spot light cone (matching `lighting.rs`: spot_params.x = cos_outer, .y = inv_cos_diff)
                let spot_dir = normalize(l.dir_type_flags.xyz);
                let cd = dot(-l_dir, spot_dir);
                let cone = clamp((cd - l.spot_params.x) * l.spot_params.y, 0.0, 1.0);
                atten = atten * cone * cone;
            } else if (l_kind == 2u) {
                // Rect light front hemisphere
                let rect_n = normalize(l.dir_type_flags.xyz);
                let facing = clamp(dot(-l_dir, rect_n), 0.0, 1.0);
                atten = atten * facing;
            }
            if (atten <= 1e-5) {
                continue;
            }
            var l_vis = 1.0;
            if (receive_shadows) {
                l_vis = sample_vol_shadow_for_light(li, world_pos);
            }
            let cos_t = dot(rd, l_dir);
            let p_l = mix(vol_eval_dual_lobe_phase(cos_t, phase) * 4.0, 1.0 / VOL_PI, ms * 0.45);
            // Note: `l.color_intensity.rgb` already includes linear color * intensity!
            in_scatter = in_scatter + l.color_intensity.rgb * (atten * l_vis * p_l);
        }
    }

    // 3. Multi-Tier Indirect GI: 32^3 Surfel Radiance Volume + Sky L2 SH modulated by GI Occlusion Grid!
    let sky_gi = eval_sky_ambient_vol(world_pos);
    let surfel_gi = eval_surfel_gi_vol(world_pos);
    let gi_total = (sky_gi + surfel_gi) * gi_occ * vol_u.params_b.x;
    in_scatter = in_scatter + gi_total;

    return in_scatter;
}

@compute @workgroup_size(8, 8, 1)
fn cs_volume_raymarch(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32
) {
    let vdims = vec2<u32>(vol_u.dims.x, vol_u.dims.y);
    let px = vec2<u32>(wid.x * 8u + lid.x, wid.y * 8u + lid.y);
    let in_bounds = px.x < vdims.x && px.y < vdims.y;
    let clamped_px = min(px, vdims - vec2<u32>(1u));
    let ipx = vec2<i32>(clamped_px);

    let tiles_x = vol_u.dims.z;
    let tile_idx = wid.y * tiles_x + wid.x;
    let tile = tile_segments[tile_idx];

    if (lidx < 4u) {
        let pair = unpack2x16float(tile.seg_depths[lidx]);
        wg_seg_depths[lidx * 2u] = pair.x;
        wg_seg_depths[lidx * 2u + 1u] = pair.y;
        atomicStore(&wg_group_max_t[lidx], bitcast<u32>(1.0));
    }
    wg_light_cache[lidx] = vec4<f32>(0.0);
    workgroupBarrier();

    let scene_in = textureLoad(scene_hdr_in, ipx, 0);
    let raw_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let uv = (vec2<f32>(clamped_px) + vec2<f32>(0.5)) / vec2<f32>(vdims);
    let far_plane = max(cam.params.z, 120.0);
    let pix_lin_depth = select(raw_depth, far_plane, raw_depth <= 1e-4 || raw_depth >= 9999.0);
    let pix_max_t = linear_depth_to_ray_t(uv, pix_lin_depth);

    let seg_count = (tile.seg_masks >> 28u) & 0xFu;
    let fog_enabled = (vol_u.counts.z & 16u) != 0u;
    let is_hd2d = (vol_u.counts.z & 8u) != 0u;
    let debug_view = vol_u.counts.w;

    // Fast exit if tile has no overlapping volumes AND global fog is off
    if (seg_count == 0u && !fog_enabled) {
        if (in_bounds) {
            textureStore(out_scene_hdr, ipx, scene_in);
            textureStore(out_smooth_vol, ipx, vec4<f32>(0.0, 0.0, 0.0, 1.0));
            textureStore(out_vol_debug, ipx, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }

    // Unpack up to 4 tile volume indices
    let v_idx0 = tile.vol_indices & 0xFFu;
    let v_idx1 = (tile.vol_indices >> 8u) & 0xFFu;
    let v_idx2 = (tile.vol_indices >> 16u) & 0xFFu;
    let v_idx3 = (tile.vol_indices >> 24u) & 0xFFu;

    let ray = compute_camera_ray(uv);
    let ro = ray[0];
    let rd = ray[1];

    // Blue-Noise or Bayer 4x4 per-pixel jitter
    let bn = textureLoad(blue_noise, ipx & vec2<i32>(63), 0).r;
    let jitter = select(vol_bayer4x4(ipx), bn, (vol_u.counts.z & 1u) != 0u);

    // 4x4 Adaptive Sampling Group ID inside the 8x8 workgroup
    let grp_x = lid.x >> 2u;
    let grp_y = lid.y >> 2u;
    let grp_id = grp_y * 2u + grp_x;
    let in_grp_x = lid.x & 3u;
    let in_grp_y = lid.y & 3u;
    let in_grp_idx = in_grp_y * 4u + in_grp_x;
    let adaptive_on = (vol_u.counts.z & 2u) != 0u;

    var scatter_pix = vec3<f32>(0.0);
    var trans_pix = 1.0;
    var scatter_smooth = vec3<f32>(0.0);
    var trans_smooth = 1.0;
    var total_trans = 1.0;
    var max_rate_level = 0u; // 0 = Full (blue), 1 = Half (green), 2 = Quarter (red)
    var total_steps_taken = 0u;
    let max_steps = vol_u.counts.y;
    let step_scale = vol_u.params_a.x;
    let time = vol_u.params_a.y;
    let half_thresh = vol_u.params_a.z;
    let quarter_thresh = vol_u.params_a.w;

    var sun_dir_hint = normalize(vec3<f32>(0.5, 0.8, 0.35));
    let lc = light_u.gi_flags.z;
    if (lc < arrayLength(&lights)) {
        let sd = lights[lc].dir_type_flags.xyz;
        if (dot(sd, sd) > 1e-4) {
            sun_dir_hint = normalize(sd);
        }
    }

    // Iterate over tile segments in strict front-to-back order (uniform control flow across workgroup!)
    for (var s = 0u; s < seg_count; s = s + 1u) {
        let active_mask = (tile.seg_masks >> (s * 4u)) & 0xFu;
        if (active_mask == 0u) {
            continue;
        }
        let seg_t0 = wg_seg_depths[s];
        let seg_t1 = wg_seg_depths[s + 1u];
        if (seg_t1 <= seg_t0 + 1e-4) {
            continue;
        }

        // Choose smallest voxel step among active volumes in this segment (Smolder Slide 87)
        var base_step = 0.25;
        if ((active_mask & 1u) != 0u && v_idx0 < 32u) { base_step = min(base_step, volumes[v_idx0].scroll_step.w); }
        if ((active_mask & 2u) != 0u && v_idx1 < 32u) { base_step = min(base_step, volumes[v_idx1].scroll_step.w); }
        if ((active_mask & 4u) != 0u && v_idx2 < 32u) { base_step = min(base_step, volumes[v_idx2].scroll_step.w); }
        if ((active_mask & 8u) != 0u && v_idx3 < 32u) { base_step = min(base_step, volumes[v_idx3].scroll_step.w); }
        let dt = max(base_step * step_scale, 0.03);
        let seg_steps = clamp(u32(ceil((seg_t1 - seg_t0) / dt)), 1u, max_steps);
        let actual_dt = (seg_t1 - seg_t0) / f32(seg_steps);

        for (var step_i = 0u; step_i < seg_steps; step_i = step_i + 1u) {
            // Reset workgroup group-max transmittance before step
            if (in_grp_idx == 0u) {
                atomicStore(&wg_group_max_t[grp_id], 0u);
            }
            workgroupBarrier();
            atomicMax(&wg_group_max_t[grp_id], bitcast<u32>(total_trans));
            workgroupBarrier();

            let grp_max_t = bitcast<f32>(atomicLoad(&wg_group_max_t[grp_id]));
            if (grp_max_t < 0.012 || total_steps_taken >= max_steps) {
                break;
            }

            // Determine 4x4 Adaptive Sampling Group lighting rate (Smolder Slide 90-92)
            var rate = 0u; // Full
            if (adaptive_on) {
                if (grp_max_t < quarter_thresh) {
                    rate = 2u; // Quarter (16 pixels share lighting across depth + Blue-Noise lerp)
                } else if (grp_max_t < half_thresh) {
                    rate = 1u; // Half (4 pixels share lighting + Blue-Noise lerp)
                }
            }
            max_rate_level = max(max_rate_level, rate);

            let t_cur = seg_t0 + (f32(step_i) + jitter) * actual_dt;
            let active_pixel = in_bounds && (t_cur < pix_max_t) && (total_trans > 0.01);

            var d_total = 0.0;
            var albedo_acc = vec3<f32>(0.0);
            var absorb_acc = 0.0;
            var emissive_acc = vec3<f32>(0.0);
            var phase_acc = vec4<f32>(0.0);
            var gi_occ_acc = 0.0;
            var self_vis_acc = 0.0;
            var smooth_weight = 0.0;
            var any_recv_shadow = false;

            if (active_pixel) {
                let wpos = ro + rd * t_cur;

                // Evaluate up to 4 active overlapping volumes (unrolled for DX12 FXC safety)
                if ((active_mask & 1u) != 0u && v_idx0 < 32u) {
                    let v = volumes[v_idx0];
                    let smp = sample_volume_at_world(v, wpos, time);
                    let d = smp.x * v.albedo_density.w;
                    if (d > 1e-4 || smp.y > 1e-4) {
                        d_total = d_total + d;
                        albedo_acc = albedo_acc + v.albedo_density.rgb * d;
                        absorb_acc = absorb_acc + v.emissive_absorb.w * d;
                        phase_acc = phase_acc + v.phase_params * d;
                        gi_occ_acc = gi_occ_acc + smp.z * d;
                        self_vis_acc = self_vis_acc + eval_quick_self_shadow(v, wpos, sun_dir_hint, time) * d;
                        let bb = vol_eval_blackbody_rgb(smp.y * v.blackbody_proc.x) * v.blackbody_proc.y;
                        emissive_acc = emissive_acc + v.emissive_absorb.xyz * d + bb;
                        let sm = (v.meta_flags.z >> 8u) & 0xFFu;
                        let is_sm = (sm == 2u) || (sm == 0u && is_hd2d);
                        if (is_sm) { smooth_weight = smooth_weight + max(d, smp.y); }
                        if (((v.meta_flags.z >> 16u) & 2u) != 0u) { any_recv_shadow = true; }
                    }
                }
                if ((active_mask & 2u) != 0u && v_idx1 < 32u) {
                    let v = volumes[v_idx1];
                    let smp = sample_volume_at_world(v, wpos, time);
                    let d = smp.x * v.albedo_density.w;
                    if (d > 1e-4 || smp.y > 1e-4) {
                        d_total = d_total + d;
                        albedo_acc = albedo_acc + v.albedo_density.rgb * d;
                        absorb_acc = absorb_acc + v.emissive_absorb.w * d;
                        phase_acc = phase_acc + v.phase_params * d;
                        gi_occ_acc = gi_occ_acc + smp.z * d;
                        self_vis_acc = self_vis_acc + eval_quick_self_shadow(v, wpos, sun_dir_hint, time) * d;
                        let bb = vol_eval_blackbody_rgb(smp.y * v.blackbody_proc.x) * v.blackbody_proc.y;
                        emissive_acc = emissive_acc + v.emissive_absorb.xyz * d + bb;
                        let sm = (v.meta_flags.z >> 8u) & 0xFFu;
                        let is_sm = (sm == 2u) || (sm == 0u && is_hd2d);
                        if (is_sm) { smooth_weight = smooth_weight + max(d, smp.y); }
                        if (((v.meta_flags.z >> 16u) & 2u) != 0u) { any_recv_shadow = true; }
                    }
                }
                if ((active_mask & 4u) != 0u && v_idx2 < 32u) {
                    let v = volumes[v_idx2];
                    let smp = sample_volume_at_world(v, wpos, time);
                    let d = smp.x * v.albedo_density.w;
                    if (d > 1e-4 || smp.y > 1e-4) {
                        d_total = d_total + d;
                        albedo_acc = albedo_acc + v.albedo_density.rgb * d;
                        absorb_acc = absorb_acc + v.emissive_absorb.w * d;
                        phase_acc = phase_acc + v.phase_params * d;
                        gi_occ_acc = gi_occ_acc + smp.z * d;
                        self_vis_acc = self_vis_acc + eval_quick_self_shadow(v, wpos, sun_dir_hint, time) * d;
                        let bb = vol_eval_blackbody_rgb(smp.y * v.blackbody_proc.x) * v.blackbody_proc.y;
                        emissive_acc = emissive_acc + v.emissive_absorb.xyz * d + bb;
                        let sm = (v.meta_flags.z >> 8u) & 0xFFu;
                        let is_sm = (sm == 2u) || (sm == 0u && is_hd2d);
                        if (is_sm) { smooth_weight = smooth_weight + max(d, smp.y); }
                        if (((v.meta_flags.z >> 16u) & 2u) != 0u) { any_recv_shadow = true; }
                    }
                }
                if ((active_mask & 8u) != 0u && v_idx3 < 32u) {
                    let v = volumes[v_idx3];
                    let smp = sample_volume_at_world(v, wpos, time);
                    let d = smp.x * v.albedo_density.w;
                    if (d > 1e-4 || smp.y > 1e-4) {
                        d_total = d_total + d;
                        albedo_acc = albedo_acc + v.albedo_density.rgb * d;
                        absorb_acc = absorb_acc + v.emissive_absorb.w * d;
                        phase_acc = phase_acc + v.phase_params * d;
                        gi_occ_acc = gi_occ_acc + smp.z * d;
                        self_vis_acc = self_vis_acc + eval_quick_self_shadow(v, wpos, sun_dir_hint, time) * d;
                        let bb = vol_eval_blackbody_rgb(smp.y * v.blackbody_proc.x) * v.blackbody_proc.y;
                        emissive_acc = emissive_acc + v.emissive_absorb.xyz * d + bb;
                        let sm = (v.meta_flags.z >> 8u) & 0xFFu;
                        let is_sm = (sm == 2u) || (sm == 0u && is_hd2d);
                        if (is_sm) { smooth_weight = smooth_weight + max(d, smp.y); }
                        if (((v.meta_flags.z >> 16u) & 2u) != 0u) { any_recv_shadow = true; }
                    }
                }
            }

            // Adaptive Sampling Group lighting evaluation (80-85% of cost -> shared in LDS at Half/Quarter rates!)
            let should_eval_light = active_pixel && (d_total > 1e-4) && (
                (rate == 0u) ||
                (rate == 1u && ((lid.x & 1u) == (step_i & 1u)) && ((lid.y & 1u) == ((step_i >> 1u) & 1u))) ||
                (rate == 2u && (in_grp_idx == (step_i & 15u)))
            );

            var local_light = vec3<f32>(0.0);
            var valid_light = 0.0;
            if (should_eval_light) {
                let inv_d = 1.0 / max(d_total, 1e-5);
                let phase_avg = phase_acc * inv_d;
                let gi_occ_avg = gi_occ_acc * inv_d;
                let self_vis_avg = self_vis_acc * inv_d;
                let wpos = ro + rd * t_cur;
                local_light = eval_volume_lighting(uv, wpos, rd, phase_avg, gi_occ_avg, self_vis_avg, any_recv_shadow);
                valid_light = 1.0;
            }
            if (rate > 0u) {
                wg_light_cache[lidx] = vec4<f32>(local_light, valid_light);
            }
            workgroupBarrier();

            var final_light = local_light;
            if (rate > 0u && active_pixel && d_total > 1e-4 && valid_light < 0.5) {
                // Gather representative LDS sample inside our 2x2 (Half) or 4x4 (Quarter) block + neighbor Blue-Noise lerp!
                if (rate == 1u) {
                    let bx = (lid.x & 6u) | (step_i & 1u);
                    let by = (lid.y & 6u) | ((step_i >> 1u) & 1u);
                    let c0 = wg_light_cache[by * 8u + bx];
                    let nx = min(bx + 2u, 7u);
                    let c1 = wg_light_cache[by * 8u + nx];
                    if (c0.w > 0.5 && c1.w > 0.5) {
                        final_light = mix(c0.rgb, c1.rgb, bn);
                    } else if (c0.w > 0.5) {
                        final_light = c0.rgb;
                    } else {
                        // Fallback direct evaluation if representative was occluded
                        let inv_d = 1.0 / max(d_total, 1e-5);
                        final_light = eval_volume_lighting(uv, ro + rd * t_cur, rd, phase_acc * inv_d, gi_occ_acc * inv_d, self_vis_acc * inv_d, any_recv_shadow);
                    }
                } else {
                    let rep_x = grp_x * 4u + (step_i & 3u);
                    let rep_y = grp_y * 4u + ((step_i >> 2u) & 3u);
                    let c0 = wg_light_cache[rep_y * 8u + rep_x];
                    let alt_grp_x = grp_x ^ 1u;
                    let c1 = wg_light_cache[rep_y * 8u + alt_grp_x * 4u + (step_i & 3u)];
                    if (c0.w > 0.5 && c1.w > 0.5) {
                        final_light = mix(c0.rgb, c1.rgb, bn * 0.5);
                    } else if (c0.w > 0.5) {
                        final_light = c0.rgb;
                    } else {
                        let inv_d = 1.0 / max(d_total, 1e-5);
                        final_light = eval_volume_lighting(uv, ro + rd * t_cur, rd, phase_acc * inv_d, gi_occ_acc * inv_d, self_vis_acc * inv_d, any_recv_shadow);
                    }
                }
            }

            if (active_pixel && (d_total > 1e-4 || dot(emissive_acc, vec3<f32>(1.0)) > 1e-4)) {
                let inv_d = 1.0 / max(d_total, 1e-5);
                let albedo = select(vec3<f32>(0.8), albedo_acc * inv_d, d_total > 1e-4);
                let sigma_t = max(d_total * max(absorb_acc * inv_d, 0.2), 0.0);
                let step_trans = exp(-sigma_t * actual_dt);
                // Exact energy-conserving analytical integration across uniform step `actual_dt` (Hillaire 2015)
                let scatter_step = final_light * albedo * d_total + emissive_acc;
                let integ = select(
                    scatter_step * actual_dt,
                    scatter_step * (1.0 - step_trans) / max(sigma_t, 1e-4),
                    sigma_t > 1e-4
                );

                let smooth_frac = clamp(smooth_weight / max(d_total, 1e-4), 0.0, 1.0);
                if (smooth_frac > 0.5) {
                    scatter_smooth = scatter_smooth + total_trans * integ;
                    trans_smooth = trans_smooth * step_trans;
                } else {
                    scatter_pix = scatter_pix + total_trans * integ;
                    trans_pix = trans_pix * step_trans;
                }
                total_trans = total_trans * step_trans;
            }
            total_steps_taken = total_steps_taken + 1u;
        }
    }

    // Phase 4 Global Froxel Volumetric Fog lookup & unified transmittance sandwich
    var fog_scatter = vec3<f32>(0.0);
    var fog_trans = 1.0;
    if (fog_enabled && in_bounds) {
        let fog_max_d = max(vol_u.params_b.y, 4.0);
        let near_p = max(cam.params.y, 0.05);
        var slice_w: f32;
        if (cam.params.x > 0.5) {
            slice_w = clamp((pix_lin_depth - near_p) / max(fog_max_d - near_p, 1.0), 0.0, 1.0);
        } else {
            slice_w = clamp(log(max(pix_lin_depth, near_p) / near_p) / log(fog_max_d / near_p), 0.0, 1.0);
        }
        let fog_sample = textureSampleLevel(volfog_integrated_3d, linear_sampler, vec3<f32>(uv, slice_w), 0.0);
        fog_scatter = fog_sample.rgb;
        fog_trans = clamp(fog_sample.a, 0.0, 1.0);
    }

    if (in_bounds) {
        // Unified transmittance composition:
        // 1. Opaque scene attenuated by global fog + pixelized volumes
        let bg_with_fog = scene_in.rgb * fog_trans + fog_scatter;
        let pix_composed = bg_with_fog * trans_pix + scatter_pix;
        // Include subtle bloom contribution from smooth HDR flames in `out_scene_hdr`?
        // Keep `out_scene_hdr` cleanly separated so `pixel_stylize` doesn't quantize `SmoothHdr` volumes;
        // `final_composite.wgsl` blends `out_smooth_vol` over `stylized_virtual` before 32^3 LUT + Bloom!
        let vol_pix_alpha = clamp(
            max(1.0 - trans_pix, clamp(dot(scatter_pix, vec3<f32>(0.2126, 0.7152, 0.0722)) * 2.0, 0.0, 1.0)),
            0.0,
            1.0
        );
        textureStore(out_scene_hdr, ipx, vec4<f32>(pix_composed, max(scene_in.a, vol_pix_alpha)));
        textureStore(out_smooth_vol, ipx, vec4<f32>(scatter_smooth, trans_smooth));

        // Diagnostic DebugView texture (`VolumeSegments` / `VolumeShadows` / `VolumeAdaptiveGroups` / `VolumeDensity`)
        var dbg = vec3<f32>(0.0);
        if (debug_view == 11u) {
            // VolumeSegments heatmap (Smolder Slide 70)
            let s_norm = f32(seg_count) / 7.0;
            dbg = vec3<f32>(s_norm, clamp(1.0 - abs(s_norm - 0.5) * 2.0, 0.0, 1.0) * select(0.0, 1.0, seg_count > 0u), select(0.0, 0.25, seg_count > 0u));
        } else if (debug_view == 12u) {
            // VolumeShadows visualization (direct sun volumetric shadow transmittance on scene surface)
            let surf_pos = ro + rd * pix_max_t;
            let vs = sample_vol_shadow_for_light(0xFFFFu, surf_pos);
            dbg = vec3<f32>(vs) * total_trans + scatter_pix * 0.25;
        } else if (debug_view == 13u) {
            // VolumeAdaptiveGroups (Smolder Slide 93: Blue=Full, Green=Half, Red=Quarter)
            if (total_trans < 0.995) {
                if (max_rate_level == 0u) {
                    dbg = vec3<f32>(0.15, 0.45, 1.0);
                } else if (max_rate_level == 1u) {
                    dbg = vec3<f32>(0.2, 0.92, 0.3);
                } else {
                    dbg = vec3<f32>(1.0, 0.22, 0.15);
                }
            }
        } else if (debug_view == 14u) {
            // VolumeDensity (integrated opacity 1 - T)
            let op = 1.0 - total_trans * fog_trans;
            dbg = vec3<f32>(op, op * 0.85, op * 0.65);
        }
        textureStore(out_vol_debug, ipx, vec4<f32>(dbg, 1.0));
    }
}
