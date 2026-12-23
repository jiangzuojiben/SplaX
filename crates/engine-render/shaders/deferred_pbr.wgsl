// Prepended with `common/pbr_brdf.wgsl` + `common/light_eval.wgsl` + `common/ltc_area.wgsl` + `common/volume_shadow.wgsl`.
// Phase 3 Deferred Direct PBR Lighting Pass -> `direct_hdr` (Rgba16Float: .rgb = direct + emissive, .a = sun_shadow_vis).
// Implements:
// - Directional Sun: Compute 8-Splat Sub-Cluster BVH Ray-Gaussian Soft Shadows + 2x2 Joint-Bilateral Upsample
// - Local & Area Lights (Point / Spot / Rect / Disk / Tube): UE5 MegaLights Half-Res Demodulated Diffuse + Specular
//   2x2 Depth+Normal Joint-Bilateral Upsample + Full-Res Material Remodulation (ZERO raster shadow maps / atlas!)
// - Strictly 3/8 Storage Buffers, 11/16 Sampled Textures (100% WebGPU Core Limits::default() compliant).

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
    debug_flags: vec4<u32>,
    debug_params: vec4<f32>,
    pcss_params: vec4<f32>,
    dir_cookie_right: vec4<f32>,
    dir_cookie_up: vec4<f32>,
    dir_cookie_offset: vec4<f32>,
    dir_shadow_depth_scale: vec4<f32>, // xy = MegaLights quadrant offset (q_off), zw = unused
    surfel_cascades: array<vec4<f32>, 4>,
    surfel_prev_cascades: array<vec4<f32>, 4>,
    surfel_meta: vec4<u32>,
    rc_gi_params: vec4<f32>,
};

// Group 0: 3 Uniforms + 2/8 Storage Buffers + 10/16 Sampled Textures + 1 Sampler
// (Group 1 adds 1 Storage Buffer + 2 Sampled Textures => 3/8 SB, 12/16 Tex total!)
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> light_u: LightingUniform;
@group(0) @binding(3) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(6) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(8) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(9) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(10) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(11) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(12) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(13) var rt_dir_shadow_tex: texture_2d<f32>;
@group(0) @binding(14) var ml_diff_tex: texture_2d<f32>;
@group(0) @binding(15) var ml_spec_tex: texture_2d<f32>;
@group(0) @binding(17) var linear_sampler: sampler;
@group(0) @binding(19) var dir_cookie_tex: texture_2d<f32>;
@group(0) @binding(20) var gbuf_shade_normal: texture_2d<f32>;

// Group 1: Phase 3 Smolder 4-Moment MBOIT Volumetric Shadow Maps (Volume -> Scene!)
@group(1) @binding(0) var<uniform> vol_u: VolumePassUniform;
@group(1) @binding(1) var<storage, read> vol_shadow_slots: array<VolShadowSlotGpu>;
@group(1) @binding(2) var vol_shadow_m0_atlas: texture_2d<f32>;
@group(1) @binding(3) var vol_shadow_m14_atlas: texture_2d<f32>;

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

fn sample_vol_shadow_slot_direct(vol_slot: u32, world_pos: vec3<f32>) -> f32 {
    if (vol_slot >= 15u || (vol_u.counts.z & 4u) == 0u) {
        return 1.0;
    }
    let slot_count = arrayLength(&vol_shadow_slots);
    if (vol_slot >= slot_count) {
        return 1.0;
    }
    let sl = vol_shadow_slots[vol_slot];
    if (sl.slot_meta.z == 0u) {
        return 1.0;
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
            return 1.0;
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

fn sample_sun_vol_shadow(world_pos: vec3<f32>) -> f32 {
    if ((vol_u.counts.z & 4u) == 0u || arrayLength(&vol_shadow_slots) == 0u) {
        return 1.0;
    }
    let sl = vol_shadow_slots[0u];
    if (sl.slot_meta.z == 0u || sl.slot_meta.x != 0xFFFFu) {
        return 1.0;
    }
    return sample_vol_shadow_slot_direct(0u, world_pos);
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

// Half-resolution Ray-Gaussian Directional Soft Shadow 2x2 depth + normal joint-bilateral upsample.
// Returns vec2(vis, world_hit_dist).
fn sample_rt_dir_shadow(px: vec2<i32>, dims: vec2<i32>, linear_depth: f32, n: vec3<f32>) -> vec2<f32> {
    let rt_dims = vec2<i32>(textureDimensions(rt_dir_shadow_tex));
    if (rt_dims.x <= 0 || rt_dims.y <= 0) {
        return vec2<f32>(1.0, 0.0);
    }
    let max_trace_dist = max(light_u.dir_shadow_splits.w, 12.0);
    if (rt_dims.x == dims.x && rt_dims.y == dims.y) {
        let s = textureLoad(rt_dir_shadow_tex, px, 0);
        return vec2<f32>(s.r, s.a * max_trace_dist);
    }

    let q_off = vec2<i32>(i32(light_u.dir_shadow_splits.y + 0.5), i32(light_u.dir_shadow_splits.z + 0.5));
    // Exact inverse of `gpx = np * 2 + q_off`: zero -0.5px static offset and zero odd-dimension drift!
    let fcoord = (vec2<f32>(px) - vec2<f32>(q_off)) * 0.5;
    let base = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let depth_sigma = max(linear_depth * 0.035, 0.05);

    var sum_val = vec2<f32>(0.0);
    var sum_w = 0.0;
    for (var dy = 0; dy < 2; dy = dy + 1) {
        let wy = select(1.0 - frac.y, frac.y, dy != 0);
        for (var dx = 0; dx < 2; dx = dx + 1) {
            let wx = select(1.0 - frac.x, frac.x, dx != 0);
            let np = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), rt_dims - vec2<i32>(1));
            let gpx = clamp(np * 2 + q_off, vec2<i32>(0), dims - vec2<i32>(1));
            let nd = textureLoad(gbuf_depth, gpx, 0).r;
            var w = 1e-6;
            if (nd > 1e-4 && nd < 50000.0) {
                let nn = decode_octahedral_normal(textureLoad(gbuf_normal, gpx, 0).xy);
                let d_diff = abs(nd - linear_depth) / depth_sigma;
                let dw = exp(-d_diff * d_diff);
                let nw = pow(max(dot(n, nn), 0.0), 16.0);
                w = wx * wy * max(dw * nw, 1e-4);
            }
            let s = textureLoad(rt_dir_shadow_tex, np, 0);
            sum_val = sum_val + vec2<f32>(s.r, s.a * max_trace_dist) * w;
            sum_w = sum_w + w;
        }
    }
    return sum_val / max(sum_w, 1e-5);
}

fn eval_dir_shadow(linear_depth: f32, n: vec3<f32>, px: vec2<i32>, dims: vec2<i32>) -> vec2<f32> {
    if ((light_u.shadow_flags.x & 2u) == 0u) {
        return vec2<f32>(1.0, 0.0);
    }
    let rt = sample_rt_dir_shadow(px, dims, linear_depth, n);
    let filter_mode = light_u.shadow_flags.y;
    var vis = clamp(rt.x, 0.0, 1.0);
    if (filter_mode == 1u) {
        vis = select(0.0, 1.0, vis > bayer4x4(px));
    }
    return vec2<f32>(vis, rt.y);
}

struct MegaLightsUpsample {
    diff: vec3<f32>,
    spec: vec3<f32>,
};

// Half-resolution UE5 MegaLights Demodulated Diffuse + Specular 2x2 depth + normal joint-bilateral upsample.
fn sample_megalights_bilateral(px: vec2<i32>, dims: vec2<i32>, linear_depth: f32, n: vec3<f32>) -> MegaLightsUpsample {
    let ml_dims = vec2<i32>(textureDimensions(ml_diff_tex));
    if (ml_dims.x <= 0 || ml_dims.y <= 0) {
        return MegaLightsUpsample(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    if (ml_dims.x == dims.x && ml_dims.y == dims.y) {
        return MegaLightsUpsample(
            textureLoad(ml_diff_tex, px, 0).rgb,
            textureLoad(ml_spec_tex, px, 0).rgb
        );
    }

    let q_off = vec2<i32>(
        i32(light_u.dir_shadow_depth_scale.x + 0.5),
        i32(light_u.dir_shadow_depth_scale.y + 0.5)
    );
    // Exact inverse of `gpx = np * 2 + q_off`: zero -0.5px static offset and zero odd-dimension drift!
    let fcoord = (vec2<f32>(px) - vec2<f32>(q_off)) * 0.5;
    let base = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let depth_sigma = max(linear_depth * 0.035, 0.05);

    var sum_d = vec3<f32>(0.0);
    var sum_s = vec3<f32>(0.0);
    var sum_w = 0.0;

    for (var dy = 0; dy < 2; dy = dy + 1) {
        let wy = select(1.0 - frac.y, frac.y, dy != 0);
        for (var dx = 0; dx < 2; dx = dx + 1) {
            let wx = select(1.0 - frac.x, frac.x, dx != 0);
            let np = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), ml_dims - vec2<i32>(1));
            let gpx = clamp(np * 2 + q_off, vec2<i32>(0), dims - vec2<i32>(1));
            let nd = textureLoad(gbuf_depth, gpx, 0).r;
            var w = 1e-6;
            if (nd > 1e-4 && nd < 50000.0) {
                let nn = decode_octahedral_normal(textureLoad(gbuf_normal, gpx, 0).xy);
                let d_diff = abs(nd - linear_depth) / depth_sigma;
                let dw = exp(-d_diff * d_diff);
                let nw = pow(max(dot(n, nn), 0.0), 16.0);
                w = wx * wy * max(dw * nw, 1e-4);
            }
            sum_d = sum_d + textureLoad(ml_diff_tex, np, 0).rgb * w;
            sum_s = sum_s + textureLoad(ml_spec_tex, np, 0).rgb * w;
            sum_w = sum_w + w;
        }
    }
    let inv_w = 1.0 / max(sum_w, 1e-5);
    return MegaLightsUpsample(max(sum_d * inv_w, vec3<f32>(0.0)), max(sum_s * inv_w, vec3<f32>(0.0)));
}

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
    // P0: Compute high-frequency ShadingNormal + Kaplanyan screen-space derivative in uniform control flow
    let depth_raw = textureLoad(gbuf_depth, px, 0).r;
    let n_shade_raw = decode_octahedral_normal(textureLoad(gbuf_shade_normal, px, 0).xy);
    let dndx = dpdx(n_shade_raw);
    let dndy = dpdy(n_shade_raw);
    let dalpha = max(abs(dpdx(alb_a.a)), abs(dpdy(alb_a.a)));
    let ddepth_rel = max(abs(dpdx(depth_raw)), abs(dpdy(depth_raw))) / max(depth_raw, 0.25);
    let spec_aa_edge_guard = select(1.0, 0.0, dalpha > 0.25 || ddepth_rel > 0.08);
    let spec_aa_kernel_var = min(dot(dndx, dndx) + dot(dndy, dndy), 0.18) * spec_aa_edge_guard;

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
    let depth = depth_raw;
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

    let n_geom = decode_octahedral_normal(oct_n);
    let n_shade = n_shade_raw;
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
    let sun_dir = normalize(style.sun_relight.xyz);

    // Dynamic Wet Shoreline Modulation (`dir_shadow_depth_scale.z = water_y`, `.w = wet_band_height`).
    // Darkens wet rocks/sand/piers & drops roughness right above water line so wet shores get real PBR + SSR!
    let wet_band_h = light_u.dir_shadow_depth_scale.w;
    if (wet_band_h > 1e-4 && !is_clay && !is_lighting_only && !force_neutral_albedo) {
        let water_y = light_u.dir_shadow_depth_scale.z;
        let shore_wave = sin(world_pos.x * 1.4 + cam.eye_time.w * 1.6) * cos(world_pos.z * 1.2 - cam.eye_time.w * 1.3) * 0.05;
        let dy = world_pos.y - (water_y + shore_wave);
        let wet = smoothstep(wet_band_h, -0.04, dy) * smoothstep(-3.0, -0.15, dy);
        albedo = albedo * mix(1.0, 0.44, wet);
        rough = mix(rough, min(rough, 0.08), wet);
    }

    // P0: Kaplanyan & Hill (SIGGRAPH 2016) screen-space Geometric Specular AA in GGX alpha^2 space
    let spec_aa_k = clamp(light_u.rc_gi_params.z, 0.0, 2.0);
    if (spec_aa_k > 1e-4 && !is_clay && !is_lighting_only && (ovr_mask & 2u) == 0u) {
        let alpha = rough * rough;
        let alpha2_filt = clamp(
            alpha * alpha + min(spec_aa_kernel_var * (0.35 * spec_aa_k), 0.18),
            0.000016,
            1.0
        );
        rough = sqrt(sqrt(alpha2_filt));
    }

    let surf = build_surface_pbr(albedo, rough, metal, ao, shading_model, mat);
    let view_cache = prepare_surface_view_cache(surf, n_shade, v);
    let needs_backface_trans = (shading_model == SHADING_SUBSURFACE) || (shading_model == SHADING_TWOSIDED_FOLIAGE);

    // 1. Directional Sun + Compute 8-Splat BVH Ray-Gaussian Soft Shadows + MBOIT VolShadows
    let sun_vol_vis = sample_sun_vol_shadow(world_pos);
    let sun_rt = eval_dir_shadow(depth, n_geom, px, dims);
    let sun_vis = sun_rt.x * sun_vol_vis;
    let sun_hit_dist = sun_rt.y;
    let sun_bxdf = eval_ue5_direct_bxdf_cached(surf, view_cache, n_shade, v, sun_dir, sun_dir, 0.0);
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

    // 21 = RT Directional Shadow Blocker Distance / Penumbra debug visualization
    if (debug_mode == 21u) {
        var dbg_col = vec3<f32>(0.92, 0.72, 0.28);
        if (sun_hit_dist > 1e-4 && sun_hit_dist < 1.5) {
            dbg_col = vec3<f32>(0.25, 0.88, 0.43);
        } else if (sun_hit_dist >= 1.5 && sun_hit_dist < 6.0) {
            dbg_col = vec3<f32>(0.28, 0.62, 1.00);
        }
        return vec4<f32>(dbg_col * mix(0.25, 1.0, sun_vis), sun_vis);
    }

    // 56 = RT Directional Shadow Adaptive SPP Heatmap (nearest-sampled raw traced SPP in `rt_dir_shadow_tex.a`)
    if (debug_mode == 56u) {
        let rt_dims = vec2<i32>(textureDimensions(rt_dir_shadow_tex));
        let q_off = vec2<i32>(
            i32(light_u.dir_shadow_splits.y + 0.5),
            i32(light_u.dir_shadow_splits.z + 0.5)
        );
        let spx = select(
            clamp((px - q_off) / 2, vec2<i32>(0), max(rt_dims - vec2<i32>(1), vec2<i32>(0))),
            clamp(px, vec2<i32>(0), max(rt_dims - vec2<i32>(1), vec2<i32>(0))),
            rt_dims.x == dims.x && rt_dims.y == dims.y
        );
        let raw_s = textureLoad(rt_dir_shadow_tex, spx, 0);
        let spp_val = select(raw_s.a, 0.0, raw_s.a < 0.75);
        var heat = vec3<f32>(0.176, 0.282, 0.510); // 0 spp (Back-face / Culled)
        if (spp_val >= 6.0) {
            heat = vec3<f32>(0.961, 0.176, 0.765); // 8 spp (Burst / Offline)
        } else if (spp_val >= 3.0) {
            heat = vec3<f32>(0.941, 0.431, 0.165); // 4 spp (Boost / Disocc)
        } else if (spp_val >= 1.5) {
            heat = vec3<f32>(0.961, 0.784, 0.196); // 2 spp (Penumbra)
        } else if (spp_val >= 0.75) {
            heat = vec3<f32>(0.204, 0.769, 0.431); // 1 spp (Converged)
        }
        return vec4<f32>(heat, clamp(raw_s.r, 0.0, 1.0));
    }

    // 22 = Froxel Local Light Complexity heatmap (Punctual + Area)
    if (debug_mode == 22u) {
        let cid = compute_cluster_id(px_uv, depth);
        let max_per = light_u.cluster_dims.w;
        let packed_counts = cluster_counts[cid];
        let p_count = min(packed_counts & 0xFFFFu, max_per);
        let a_count = min(packed_counts >> 16u, max_per - p_count);
        let fc = f32(p_count + a_count);
        var heat = vec3<f32>(0.08, 0.16, 0.47);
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

    // 2. UE5 MegaLights Unified Punctual (Point/Spot) + Area (Rect/Disk/Tube) Bilateral Upsample & Remodulation
    let has_local_or_area = (light_u.gi_flags.z + light_u.shadow_flags.w) > 0u;
    if (show_local && has_local_or_area) {
        let ml = sample_megalights_bilateral(px, dims, depth, n_geom);
        let raw_diff_mod = surf.diffuse_color * view_cache.energy_diff_preserve;
        let diff_mod = select(raw_diff_mod, max(raw_diff_mod, vec3<f32>(0.02)), needs_backface_trans);
        let spec_mod = max(env_brdf_approx(surf.f0, surf.roughness, view_cache.NoV) * view_cache.energy_w_ms, vec3<f32>(0.02));
        direct_diff = direct_diff + ml.diff * diff_mod;
        direct_spec = direct_spec + ml.spec * spec_mod;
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
