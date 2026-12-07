// Prepended with `common/pbr_brdf.wgsl`.
// C3 — Hybrid AO Pass: World-Space Surfel Voxel AO (Bayer-dither & pan immune)
//      + Short-Radius Virtual GTAO (UE 5.9 horizon integral, thickness-guarded, outline_group edge-stopped).
// Output: `ao_bent_tex` (Rgba16Float: .xyz = World BentNormal, .w = CombinedAO).

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>, // x = gtao_radius, y = gtao_intensity, z = voxel_ao_intensity, w = gi_bounce_sat
    gi_weights: vec4<f32>,
    gi_flags: vec4<u32>,     // x = ao_enabled, y = gi_tier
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
    dir_shadow_depth_scale: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(6) var hiz_depth: texture_2d<f32>;
@group(0) @binding(7) var surfel_vol: texture_3d<f32>;
@group(0) @binding(8) var linear_sampler: sampler;
@group(0) @binding(9) var blue_noise: texture_2d<f32>;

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

fn reconstruct_view_pos_ao(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let is_ortho = cam.params.x > 0.5;
    if (is_ortho) {
        return vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -linear_depth);
    }
    return vec3<f32>((ndc_x * 0.5 * vw / fx) * linear_depth, (ndc_y * 0.5 * vh / fy) * linear_depth, -linear_depth);
}

fn view_to_world_pos_ao(view_p: vec3<f32>) -> vec3<f32> {
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t = cam.view[3].xyz;
    return transpose(r) * (view_p - t);
}

fn build_onb_ao(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

// UE 5.9 PostProcessAmbientOcclusion.usf `ComputeInnerIntegral`
fn gtao_inner_integral(h1: f32, h2: f32, n_angle: f32) -> f32 {
    let cos_n = cos(n_angle);
    let sin_n = sin(n_angle);
    let a = -cos(2.0 * h1 - n_angle) + cos_n + 2.0 * h1 * sin_n;
    let b = -cos(2.0 * h2 - n_angle) + cos_n + 2.0 * h2 * sin_n;
    return clamp(0.25 * (a + b), 0.0, 1.0);
}

fn eval_voxel_ao_cone(
    world_p: vec3<f32>,
    n_world: vec3<f32>,
    dir: vec3<f32>,
    grid_min: vec3<f32>,
    grid_size: f32,
    voxel_sz: f32
) -> f32 {
    var occ = 0.0;
    var dist = voxel_sz * 1.4;
    for (var step = 0; step < 4; step = step + 1) {
        let sp = world_p + n_world * (voxel_sz * 0.9) + dir * dist;
        let uvw = (sp - grid_min) / grid_size;
        let in_bounds = all(uvw >= vec3<f32>(0.0)) && all(uvw <= vec3<f32>(1.0));
        let clamped_uvw = clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0));
        let mip = clamp(log2(max(dist / voxel_sz, 1.0)), 0.0, 3.0);
        let den = select(0.0, textureSampleLevel(surfel_vol, linear_sampler, clamped_uvw, mip).a, in_bounds);
        let falloff = 1.0 / (1.0 + dist * dist * 0.45);
        occ = occ + (1.0 - occ) * den * falloff * 0.65;
        dist = dist * 1.85;
    }
    return clamp(occ, 0.0, 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    let alb = textureLoad(gbuf_albedo, px, 0);
    if (alb.a < 0.08) {
        return vec4<f32>(0.0, 1.0, 0.0, 1.0);
    }

    let n_world = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
    if (light_u.gi_flags.x == 0u) {
        return vec4<f32>(n_world, 1.0);
    }

    let depth = textureLoad(gbuf_depth, px, 0).r;
    let px_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let view_p = reconstruct_view_pos_ao(px_uv, depth);
    let world_p = view_to_world_pos_ao(view_p);

    // ─── 1. World-Space Surfel Voxel AO (5-cone hemisphere density march, Bayer-dither immune!) ─
    let onb = build_onb_ao(n_world);
    let d0 = n_world;
    let d1 = normalize(n_world * 0.55 + onb[0] * 0.835);
    let d2 = normalize(n_world * 0.55 - onb[0] * 0.835);
    let d3 = normalize(n_world * 0.55 + onb[1] * 0.835);
    let d4 = normalize(n_world * 0.55 - onb[1] * 0.835);

    let grid_min = light_u.surfel_bounds.xyz;
    let grid_size = max(light_u.surfel_bounds.w, 1.0);
    let voxel_sz = grid_size / 32.0;

    let o0 = eval_voxel_ao_cone(world_p, n_world, d0, grid_min, grid_size, voxel_sz);
    let o1 = eval_voxel_ao_cone(world_p, n_world, d1, grid_min, grid_size, voxel_sz);
    let o2 = eval_voxel_ao_cone(world_p, n_world, d2, grid_min, grid_size, voxel_sz);
    let o3 = eval_voxel_ao_cone(world_p, n_world, d3, grid_min, grid_size, voxel_sz);
    let o4 = eval_voxel_ao_cone(world_p, n_world, d4, grid_min, grid_size, voxel_sz);

    let voxel_occ_sum = o0 * 0.28 + (o1 + o2 + o3 + o4) * 0.18;
    let bent_dir = d0 * ((1.0 - o0) * 0.28)
        + d1 * ((1.0 - o1) * 0.18)
        + d2 * ((1.0 - o2) * 0.18)
        + d3 * ((1.0 - o3) * 0.18)
        + d4 * ((1.0 - o4) * 0.18);
    let voxel_ao = clamp(1.0 - voxel_occ_sum * light_u.ao_gi_params.z, 0.15, 1.0);

    // ─── 2. Short-Radius Virtual GTAO (2 slices x 4 steps, Ortho + Persp unified) ────────────
    let world_radius = clamp(light_u.ao_gi_params.x, 0.08, 4.0);
    let is_ortho = cam.params.x > 0.5;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let px_radius_raw = select(world_radius * fx / max(depth, 0.1), world_radius * fx, is_ortho);
    let px_radius = clamp(px_radius_raw, 2.0, 14.0);

    let r_view = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let n_view = normalize(r_view * n_world);
    let v_view = select(normalize(-view_p), vec3<f32>(0.0, 0.0, 1.0), is_ortho);

    // Deterministic spatial blue-noise rotation (ZERO temporal shimmer on static pixel-art frames)
    let bn = textureLoad(blue_noise, px & vec2<i32>(63), 0).r;
    let base_angle = bn * PI;
    let step_jitter = fract(bn * 7.31 + f32((px.x ^ px.y) & 3) * 0.25);

    let center_group = textureLoad(gbuf_mat_kind, px, 0).y;
    var gtao_vis = 0.0;

    for (var slice = 0; slice < 2; slice = slice + 1) {
        let phi = base_angle + f32(slice) * (PI * 0.5);
        let dir_px = vec2<f32>(cos(phi), sin(phi));
        // View-space slice direction (screen Y is down -> view Y is up)
        let slice_dir = vec3<f32>(dir_px.x, -dir_px.y, 0.0);

        let ortho_dir = slice_dir - dot(slice_dir, v_view) * v_view;
        let axis = cross(slice_dir, v_view);
        let proj_n = n_view - axis * dot(n_view, axis);
        let proj_n_len = max(length(proj_n), 1e-4);
        let sign_n = select(-1.0, 1.0, dot(ortho_dir, proj_n) >= 0.0);
        let cos_n = clamp(dot(proj_n, v_view) / proj_n_len, -1.0, 1.0);
        let n_angle = sign_n * acos(cos_n);

        var h_pos = -1.0;
        var h_neg = -1.0;

        for (var st = 1; st <= 4; st = st + 1) {
            let frac = (f32(st) - 0.5 + step_jitter * 0.45) * 0.25;
            let off_px = dir_px * (frac * px_radius);

            // +direction sample
            let sp_p = clamp(vec2<i32>(round(vec2<f32>(px) + off_px)), vec2<i32>(0), dims - vec2<i32>(1));
            let d_p = textureLoad(hiz_depth, sp_p, 0).x;
            if (d_p < 900.0) {
                let uv_p = (vec2<f32>(sp_p) + vec2<f32>(0.5)) / vec2<f32>(dims);
                let vp_p = reconstruct_view_pos_ao(uv_p, d_p);
                let diff = vp_p - view_p;
                let dist = length(diff);
                if (dist > 1e-4 && dist < world_radius * 1.65) {
                    // Thickness guard + outline_group soft edge-stopping against Bayer halos
                    let grp_p = textureLoad(gbuf_mat_kind, sp_p, 0).y;
                    let falloff = clamp(1.0 - (dist / (world_radius * 1.65)), 0.0, 1.0);
                    let edge_w = select(0.55, 1.0, grp_p == center_group || dist < world_radius * 0.75);
                    let cos_h = dot(diff / dist, v_view);
                    h_pos = max(h_pos, mix(-1.0, cos_h, falloff * edge_w));
                }
            }

            // -direction sample
            let sp_n = clamp(vec2<i32>(round(vec2<f32>(px) - off_px)), vec2<i32>(0), dims - vec2<i32>(1));
            let d_n = textureLoad(hiz_depth, sp_n, 0).x;
            if (d_n < 900.0) {
                let uv_n = (vec2<f32>(sp_n) + vec2<f32>(0.5)) / vec2<f32>(dims);
                let vp_n = reconstruct_view_pos_ao(uv_n, d_n);
                let diff = vp_n - view_p;
                let dist = length(diff);
                if (dist > 1e-4 && dist < world_radius * 1.65) {
                    let grp_n = textureLoad(gbuf_mat_kind, sp_n, 0).y;
                    let falloff = clamp(1.0 - (dist / (world_radius * 1.65)), 0.0, 1.0);
                    let edge_w = select(0.55, 1.0, grp_n == center_group || dist < world_radius * 0.75);
                    let cos_h = dot(diff / dist, v_view);
                    h_neg = max(h_neg, mix(-1.0, cos_h, falloff * edge_w));
                }
            }
        }

        let h1 = n_angle + max(-acos(clamp(h_neg, -1.0, 1.0)) - n_angle, -PI * 0.5);
        let h2 = n_angle + min( acos(clamp(h_pos, -1.0, 1.0)) - n_angle,  PI * 0.5);
        gtao_vis = gtao_vis + proj_n_len * gtao_inner_integral(h1, h2, n_angle);
    }

    let gtao_raw = clamp(gtao_vis * 0.5, 0.0, 1.0);
    let gtao_ao = clamp(mix(1.0, gtao_raw, light_u.ao_gi_params.y), 0.12, 1.0);

    // Combine World-Space Surfel Voxel AO + Short-Radius Virtual GTAO
    let combined_ao = clamp(min(voxel_ao, gtao_ao), 0.08, 1.0);
    let bent_n = select(n_world, normalize(bent_dir), dot(bent_dir, bent_dir) > 1e-5);
    return vec4<f32>(bent_n, combined_ao);
}
