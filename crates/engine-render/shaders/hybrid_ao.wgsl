// Prepended with `common/pbr_brdf.wgsl` + `common/surfel_clipmap.wgsl`.
// Soft World-Space Anisotropic Surfel Voxel Cone AO (VCAO) + Analytical Bent Normal
//   - Replaces screen-space 32-bit Bitmask GTAO (which caused depth-staircase black noise on 3DGS splats)
//   - 5 wide-aperture anisotropic cones over the 4-Cascade 6-Face Surfel Clipmap (hardware trilinear + 4 mips)
//   - 100% deterministic (zero blue-noise grain, zero temporal shimmer, zero screen-space self-occlusion)
//   - Soft S-curve rolloff + configurable `ao_min_floor` so pixel quantization never crushes crevices to black dots
// Output: `ao_bent_tex` (Rgba16Float: .xyz = World BentNormal, .w = SoftVcao).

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
    ao_gi_params: vec4<f32>, // x = ao_radius, y = ao_intensity, z = ao_min_floor, w = gi_bounce_sat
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

fn reconstruct_world_pos_ao(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let ndc_x = (uv.x * 2.0 - 1.0) - jit_ndc.x;
    let ndc_y = (1.0 - uv.y * 2.0) - jit_ndc.y;
    var view_p: vec3<f32>;
    if (is_ortho) {
        view_p = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -linear_depth);
    } else {
        view_p = vec3<f32>((ndc_x * 0.5 * vw / fx) * linear_depth, (ndc_y * 0.5 * vh / fy) * linear_depth, -linear_depth);
    }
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

// Short-range wide-aperture anisotropic voxel cone occlusion in [0, 1].
// Uses fast C0 known-cascade path when the pixel & sample point stay inside Cascade 0.
fn trace_vcao_cone(
    origin: vec3<f32>,
    dir: vec3<f32>,
    local_vox: f32,
    max_dist: f32,
    origin_in_c0: bool,
    c0_bounds: vec4<f32>,
    inv_c0_w: f32
) -> f32 {
    let tan_half = 0.58;
    var dist = local_vox * 0.45;
    var occ = 0.0;
    let face_dir = -dir;

    for (var i = 0; i < 6; i = i + 1) {
        if (occ > 0.96 || dist >= max_dist) {
            break;
        }
        let diam = max(2.0 * dist * tan_half, local_vox);
        let dt = min(clamp(diam * 0.58, local_vox * 0.48, max_dist * 0.34), max_dist - dist);
        if (dt <= 1e-4) {
            break;
        }
        let sp = origin + dir * (dist + 0.5 * dt);
        var s: vec4<f32>;
        if (origin_in_c0) {
            let uvw_sp = (sp - c0_bounds.xyz) * inv_c0_w;
            if (all(uvw_sp >= vec3<f32>(0.02)) && all(uvw_sp <= vec3<f32>(0.98))) {
                s = sample_surfel_smooth_aniso_known_cascade(
                    surfel_vol,
                    linear_sampler,
                    sp,
                    uvw_sp,
                    0u,
                    face_dir,
                    diam,
                    3.0,
                    light_u.surfel_cascades
                );
            } else {
                s = sample_surfel_smooth_aniso(
                    surfel_vol,
                    linear_sampler,
                    sp,
                    face_dir,
                    diam,
                    light_u.surfel_cascades
                );
            }
        } else {
            s = sample_surfel_smooth_aniso(
                surfel_vol,
                linear_sampler,
                sp,
                face_dir,
                diam,
                light_u.surfel_cascades
            );
        }
        let raw_a = clamp(s.a, 0.0, 0.995);
        let step_occ = 1.0 - pow(max(1.0 - raw_a, 1e-4), 2.6 * (dt / max(diam, local_vox)));
        // Smooth radial falloff so distant macro geometry does not darken local surfaces harshly
        let falloff = 1.0 - smoothstep(max_dist * 0.35, max_dist, dist + 0.5 * dt);
        occ = occ + (1.0 - occ) * step_occ * falloff;
        dist = dist + dt;
    }

    return clamp(occ, 0.0, 1.0);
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

    // Resolution-independent UV -> G-Buffer mapping (works seamlessly at full-res or half-res AO!)
    let px_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let world_pos = reconstruct_world_pos_ao(px_uv, depth);
    let local_vox = surfel_local_voxel_size(world_pos, light_u.surfel_cascades);
    let c0_bounds = light_u.surfel_cascades[0];
    let inv_c0_w = 1.0 / max(c0_bounds.w, 1.0);
    let uvw_o = (world_pos - c0_bounds.xyz) * inv_c0_w;
    let origin_in_c0 = all(uvw_o >= vec3<f32>(0.02)) && all(uvw_o <= vec3<f32>(0.98));

    let ao_radius = clamp(light_u.ao_gi_params.x, 0.15, 4.0);
    let max_dist = max(ao_radius, local_vox * 2.5);
    let origin = world_pos + n_world * (local_vox * 0.45);

    let onb = build_onb_ao(n_world);
    let t = onb[0];
    let b = onb[1];

    // 1 normal cone + 6 evenly spaced low-elevation azimuthal cones (60 deg apart, zero directional blind spots)
    let d0 = n_world;
    let d1 = normalize(n_world * 0.40 + t * 0.9165);
    let d2 = normalize(n_world * 0.40 + (t * 0.5 + b * 0.8660254) * 0.9165);
    let d3 = normalize(n_world * 0.40 + (-t * 0.5 + b * 0.8660254) * 0.9165);
    let d4 = normalize(n_world * 0.40 - t * 0.9165);
    let d5 = normalize(n_world * 0.40 + (-t * 0.5 - b * 0.8660254) * 0.9165);
    let d6 = normalize(n_world * 0.40 + (t * 0.5 - b * 0.8660254) * 0.9165);

    let o0 = trace_vcao_cone(origin, d0, local_vox, max_dist, origin_in_c0, c0_bounds, inv_c0_w);
    let o1 = trace_vcao_cone(origin, d1, local_vox, max_dist, origin_in_c0, c0_bounds, inv_c0_w);
    let o2 = trace_vcao_cone(origin, d2, local_vox, max_dist, origin_in_c0, c0_bounds, inv_c0_w);
    let o3 = trace_vcao_cone(origin, d3, local_vox, max_dist, origin_in_c0, c0_bounds, inv_c0_w);
    let o4 = trace_vcao_cone(origin, d4, local_vox, max_dist, origin_in_c0, c0_bounds, inv_c0_w);
    let o5 = trace_vcao_cone(origin, d5, local_vox, max_dist, origin_in_c0, c0_bounds, inv_c0_w);
    let o6 = trace_vcao_cone(origin, d6, local_vox, max_dist, origin_in_c0, c0_bounds, inv_c0_w);

    let w_n = 0.22;
    let w_s = 0.13; // 0.22 + 6 * 0.13 = 1.0
    let raw_occ = clamp(o0 * w_n + (o1 + o2 + o3 + o4 + o5 + o6) * w_s, 0.0, 1.0);
    // Gentle concave response preserves soft 90-deg corner grounding while clamping deep crevices at ao_floor
    let soft_occ = pow(raw_occ, 0.78);
    let ao_intensity = clamp(light_u.ao_gi_params.y, 0.0, 2.0);
    let ao_floor = clamp(light_u.ao_gi_params.z, 0.05, 0.90);
    let final_ao = clamp(1.0 - soft_occ * (0.95 * ao_intensity), ao_floor, 1.0);

    // Smooth analytical Bent Normal from unoccluded cone weights (zero noise!)
    let bent_raw = d0 * (w_n * (1.0 - o0))
        + d1 * (w_s * (1.0 - o1))
        + d2 * (w_s * (1.0 - o2))
        + d3 * (w_s * (1.0 - o3))
        + d4 * (w_s * (1.0 - o4))
        + d5 * (w_s * (1.0 - o5))
        + d6 * (w_s * (1.0 - o6));
    let bent_norm = select(n_world, normalize(bent_raw), dot(bent_raw, bent_raw) > 1e-5);
    let bent_world = normalize(mix(n_world, bent_norm, clamp(soft_occ * 0.85, 0.0, 0.85)));

    return vec4<f32>(bent_world, final_ao);
}
