// Prepended with `common/pbr_brdf.wgsl` + `common/surfel_clipmap.wgsl`.
// M2 — 32-bit Horizon Visibility Bitmask Contact GTAO + Analytical Bent Normal
//   - 3 slices x 5 hierarchical Hi-Z steps = 15 samples/dir (no coarse Voxel AO double-occlusion!)
//   - Finite object thickness so thin overhangs/columns never cast dark halos
//   - 100% deterministic static spatial blue noise (zero temporal shimmer)
// Output: `ao_bent_tex` (Rgba16Float: .xyz = World BentNormal, .w = ContactAO).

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
    surfel_cascades: array<vec4<f32>, 4>,
    surfel_prev_cascades: array<vec4<f32>, 4>,
    surfel_meta: vec4<u32>,
    rc_gi_params: vec4<f32>,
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

fn view_to_world_dir_ao(v_dir: vec3<f32>) -> vec3<f32> {
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    return normalize(transpose(r) * v_dir);
}

// Build bitmask covering bits [b_lo .. b_hi] inclusive inside [0, 31] without undefined shift >= 32
fn sector_bitmask(b_lo_in: i32, b_hi_in: i32) -> u32 {
    let b_lo = clamp(b_lo_in, 0, 31);
    let b_hi = clamp(b_hi_in, 0, 31);
    if (b_hi < b_lo) {
        return 0u;
    }
    let count = u32(b_hi - b_lo + 1);
    let base_mask = select((1u << count) - 1u, 0xFFFFFFFFu, count >= 32u);
    return base_mask << u32(b_lo);
}

fn wrap_angle_pi(a_in: f32) -> f32 {
    return a_in - 2.0 * PI * round(a_in / (2.0 * PI));
}

// Project horizon span of a finite-thickness sample into [-PI/2, +PI/2] around `n_angle` mapped to [0..31]
fn add_horizon_sample_bits(
    delta_v: vec3<f32>,
    v_view: vec3<f32>,
    ortho_dir: vec3<f32>,
    n_angle: f32,
    world_radius: f32,
    edge_w: f32,
    vis_mask_in: u32
) -> u32 {
    let dist = length(delta_v);
    let max_dist = world_radius * 1.35;
    if (dist <= 1e-4 || dist >= max_dist) {
        return vis_mask_in;
    }
    let thickness = clamp(world_radius * (0.65 + 0.35 * (dist / world_radius)), 0.14, 1.40) * mix(0.45, 1.0, edge_w);
    let d_front = delta_v / dist;
    let d_back_raw = delta_v - v_view * thickness;
    let d_back = d_back_raw / max(length(d_back_raw), 1e-4);

    // Signed elevation angles in [-PI, PI] relative to v_view in the ortho_dir–v_view slice plane
    let ang_f = atan2(dot(d_front, ortho_dir), dot(d_front, v_view));
    let ang_b = atan2(dot(d_back, ortho_dir), dot(d_back, v_view));

    let falloff = clamp(1.0 - (dist / max_dist), 0.0, 1.0) * edge_w;
    if (falloff < 0.08) {
        return vis_mask_in;
    }

    let rel_f = wrap_angle_pi(ang_f - n_angle);
    let delta_ang = wrap_angle_pi(ang_b - ang_f);
    let rel_b = rel_f + delta_ang;

    let rel_lo = min(rel_f, rel_b);
    let rel_hi = max(rel_f, rel_b);
    if (rel_hi <= -PI * 0.5 + 0.02 || rel_lo >= PI * 0.5 - 0.02) {
        return vis_mask_in;
    }

    let u0 = clamp((rel_lo + PI * 0.5) / PI, 0.0, 0.9999);
    let u1 = clamp((rel_hi + PI * 0.5) / PI, 0.0, 0.9999);
    let b0 = i32(floor(u0 * 32.0));
    let b1 = i32(floor(u1 * 32.0));
    return vis_mask_in | sector_bitmask(b0, b1);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    let alb_a = textureLoad(gbuf_albedo, px, 0);
    if (alb_a.a < 0.08) {
        return vec4<f32>(0.0, 1.0, 0.0, 1.0);
    }

    let n_world = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
    if (light_u.gi_flags.x == 0u) {
        return vec4<f32>(n_world, 1.0);
    }

    let depth = textureLoad(gbuf_depth, px, 0).r;
    if (depth >= 900.0) {
        return vec4<f32>(n_world, 1.0);
    }
    let px_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let view_p = reconstruct_view_pos_ao(px_uv, depth);

    let world_radius = clamp(light_u.ao_gi_params.x, 0.08, 4.0);
    let is_ortho = cam.params.x > 0.5;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let px_radius_raw = select(world_radius * fx / max(depth, 0.1), world_radius * fx, is_ortho);
    let px_radius = clamp(px_radius_raw, 3.0, 22.0);
    let max_mip = clamp(i32(textureNumLevels(hiz_depth)) - 1, 0, 2);

    let r_view = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let n_view = normalize(r_view * n_world);
    let v_view = select(normalize(-view_p), vec3<f32>(0.0, 0.0, 1.0), is_ortho);

    // 100% deterministic static spatial blue-noise slice rotation (0 temporal jitter!)
    let bn = textureLoad(blue_noise, px & vec2<i32>(63), 0).r;
    let bn2 = textureLoad(blue_noise, (px + vec2<i32>(17, 43)) & vec2<i32>(63), 0).r;
    let base_angle = bn * (PI / 3.0);
    let step_jitter = fract(bn2 + f32((px.x ^ (px.y * 3)) & 7) * 0.125);
    let center_group = textureLoad(gbuf_mat_kind, px, 0).y;

    var occ_accum = 0.0;
    var w_norm_accum = 0.0;
    var bent_view_acc = vec3<f32>(0.0);

    // 3 slices x 5 hierarchical Hi-Z steps per half-slice
    for (var slice = 0; slice < 3; slice = slice + 1) {
        let phi = base_angle + f32(slice) * (PI / 3.0);
        let dir_px = vec2<f32>(cos(phi), sin(phi));
        let slice_dir = vec3<f32>(dir_px.x, -dir_px.y, 0.0);

        let ortho_dir = normalize(slice_dir - dot(slice_dir, v_view) * v_view);
        let axis = cross(slice_dir, v_view);
        let proj_n = n_view - axis * dot(n_view, axis);
        let proj_n_len = max(length(proj_n), 1e-4);
        let sign_n = select(-1.0, 1.0, dot(ortho_dir, proj_n) >= 0.0);
        let cos_n = clamp(dot(proj_n, v_view) / proj_n_len, -1.0, 1.0);
        let n_angle = sign_n * acos(cos_n);

        var vis_bits: u32 = 0u;

        for (var st = 1; st <= 6; st = st + 1) {
            let t_norm = (f32(st) - 0.5 + step_jitter * 0.45) / 6.0;
            // Exponentially distribute taps so near 1-3px contact creases stay crisp
            let r_px = mix(1.2, px_radius, t_norm * t_norm);
            let mip = clamp(select(select(0, 1, r_px > 6.5), 2, r_px > 14.0), 0, max_mip);
            let mip_dims = max(vec2<i32>(textureDimensions(hiz_depth, mip)), vec2<i32>(1));
            let off_px = dir_px * r_px;

            // +direction sample
            let sp_p = clamp(vec2<i32>(round(vec2<f32>(px) + off_px)), vec2<i32>(0), dims - vec2<i32>(1));
            let mpx_p = clamp(vec2<i32>(floor((vec2<f32>(sp_p) + 0.5) / vec2<f32>(dims) * vec2<f32>(mip_dims))), vec2<i32>(0), mip_dims - vec2<i32>(1));
            let d_p = textureLoad(hiz_depth, mpx_p, mip).x;
            if (d_p < 900.0) {
                let uv_p = (vec2<f32>(sp_p) + vec2<f32>(0.5)) / vec2<f32>(dims);
                let vp_p = reconstruct_view_pos_ao(uv_p, d_p);
                let grp_p = textureLoad(gbuf_mat_kind, sp_p, 0).y;
                let edge_w_p = select(0.50, 1.0, grp_p == center_group || length(vp_p - view_p) < world_radius * 0.70);
                vis_bits = add_horizon_sample_bits(vp_p - view_p, v_view, ortho_dir, n_angle, world_radius, edge_w_p, vis_bits);
            }

            // -direction sample
            let sp_n = clamp(vec2<i32>(round(vec2<f32>(px) - off_px)), vec2<i32>(0), dims - vec2<i32>(1));
            let mpx_n = clamp(vec2<i32>(floor((vec2<f32>(sp_n) + 0.5) / vec2<f32>(dims) * vec2<f32>(mip_dims))), vec2<i32>(0), mip_dims - vec2<i32>(1));
            let d_n = textureLoad(hiz_depth, mpx_n, mip).x;
            if (d_n < 900.0) {
                let uv_n = (vec2<f32>(sp_n) + vec2<f32>(0.5)) / vec2<f32>(dims);
                let vp_n = reconstruct_view_pos_ao(uv_n, d_n);
                let grp_n = textureLoad(gbuf_mat_kind, sp_n, 0).y;
                let edge_w_n = select(0.50, 1.0, grp_n == center_group || length(vp_n - view_p) < world_radius * 0.70);
                vis_bits = add_horizon_sample_bits(vp_n - view_p, v_view, ortho_dir, n_angle, world_radius, edge_w_n, vis_bits);
            }
        }

        // Integrate cosine-weighted unoccluded sectors + reconstruct analytical Bent Normal directly!
        let proj_n_dir = normalize(proj_n);
        var slice_vis = 0.0;
        var slice_max_cos = 0.0;
        for (var b = 0u; b < 32u; b = b + 1u) {
            let ang = (n_angle - PI * 0.5) + (f32(b) + 0.5) * (PI / 32.0);
            let s_dir = ortho_dir * sin(ang) + v_view * cos(ang);
            let cos_w = max(dot(s_dir, proj_n_dir), 0.0);
            slice_max_cos = slice_max_cos + cos_w;
            if ((vis_bits & (1u << b)) == 0u) {
                slice_vis = slice_vis + cos_w;
                bent_view_acc = bent_view_acc + s_dir * (cos_w * proj_n_len);
            }
        }
        let slice_norm = select(1.0, slice_vis / max(slice_max_cos, 1e-4), slice_max_cos > 1e-4);
        occ_accum = occ_accum + proj_n_len * slice_norm;
        w_norm_accum = w_norm_accum + proj_n_len;
    }

    let raw_ao = clamp(occ_accum / max(w_norm_accum, 1e-4), 0.0, 1.0);
    let occ = 1.0 - raw_ao;
    let strength = clamp(light_u.ao_gi_params.y, 0.0, 2.5);
    let final_ao = clamp(1.0 - clamp(occ * (0.85 + 0.75 * strength), 0.0, 0.94), 0.06, 1.0);
    let bent_world = select(n_world, view_to_world_dir_ao(bent_view_acc), dot(bent_view_acc, bent_view_acc) > 1e-5);
    return vec4<f32>(bent_world, final_ao);
}
