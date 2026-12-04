// Prepended with `common/vol_splat_math.wgsl`.
// Track B2: Sorting-Free Blue-Noise Stochastic Transparency (StochasticSplats ICCV 2025)
// - Evaluates exact Vol3DGS + Condor erf alpha & ray peak depth `t_max`
// - Uses 64x64 Blue Noise + Golden-Ratio per-splat hash -> ZERO sorting popping & exact 3D ellipsoid interpenetration!
// - Supports 1-SPP (1x virtual res, crisp retro 1-bit pixel dither) and 4-SPP (2x2 sub-pixel resolve -> 5-level smooth stochastic)

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> vol_splat_u: VolSplatUniform;
@group(0) @binding(2) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(3) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var blue_noise_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) mu_sigma: vec4<f32>,
    @location(1) @interpolate(flat) prec_a: vec3<f32>,
    @location(2) @interpolate(flat) prec_b: vec3<f32>,
    @location(3) @interpolate(flat) radiance_ms: vec4<f32>,
    @location(4) @interpolate(flat) sun_v: vec3<f32>,
    @location(5) @interpolate(flat) splat_hash: u32,
};

struct FsOut {
    @location(0) color_hit: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

const QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
);

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    var out: VsOut;
    let splat_idx = sorted_indices[iid];
    let p = projected[splat_idx];
    let radius = p.center_depth_radius.w;
    if (radius <= 0.0 || p.conic_opacity.w <= 1e-4) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let corner = QUAD_CORNERS[vid];
    let px = p.center_depth_radius.xy + corner * radius;
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;

    let ms = f32((p.entity_meta.z >> 26u) & 0x3Fu) / 63.0;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.mu_sigma = vec4<f32>(p.normal_meta.xyz, p.conic_opacity.w);
    out.prec_a = p.conic_opacity.xyz;
    out.prec_b = p.inv_axes.xyz;
    out.radiance_ms = vec4<f32>(p.color_ramp.rgb, ms);
    out.sun_v = unpack_vol_sun_dir(p.entity_meta.z);
    out.splat_hash = splat_idx;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let stoch_scale = max(i32(vol_splat_u.dims.z), 1);
    let sub_px = vec2<i32>(floor(in.clip_pos.xy));
    let vdims = vec2<i32>(textureDimensions(gbuf_depth));
    let vpx = clamp(sub_px / stoch_scale, vec2<i32>(0), vdims - vec2<i32>(1));
    let sub_dims = vec2<f32>(vdims * stoch_scale);
    let uv = (vec2<f32>(sub_px) + vec2<f32>(0.5)) / max(sub_dims, vec2<f32>(1.0));

    let ray = vol_splat_view_ray(uv, cam.viewport_focal, cam.params);
    let ro_v = ray[0];
    let rd_v = ray[1];

    let g_lin_z = textureLoad(gbuf_depth, vpx, 0).r;
    let t_opaque = select(g_lin_z / max(-rd_v.z, 1e-4), g_lin_z, cam.params.x > 0.5);

    let res = vol_splat_ray_eval(
        ro_v,
        rd_v,
        in.mu_sigma.xyz,
        in.prec_a.x,
        in.prec_a.y,
        in.prec_a.z,
        in.prec_b.x,
        in.prec_b.y,
        in.prec_b.z,
        in.mu_sigma.w,
        t_opaque
    );
    let alpha = res.x;
    if (alpha < 0.005) {
        discard;
    }

    // Spatially decorrelated 64x64 Blue-Noise threshold per (subpixel, splat_idx)
    let h = in.splat_hash * 2654435761u;
    let off = vec2<i32>(i32((h >> 16u) & 63u), i32((h >> 22u) & 63u));
    let bn = textureLoad(blue_noise_tex, (sub_px + off) & vec2<i32>(63), 0).r;
    // Slight deterministic per-splat Weyl phase avoids identical thresholds on overlapping splats
    let u_rand = fract(bn + f32(in.splat_hash & 255u) * 0.61803399);
    if (alpha <= u_rand) {
        discard;
    }

    let t_hit = clamp(res.z, 0.0, t_opaque);
    let hit_v = ro_v + rd_v * t_hit;
    let lin_z_hit = max(-hit_v.z, 0.001);
    let near_p = max(cam.params.y, 0.01);
    let far_p = max(cam.params.z, near_p + 1.0);
    let depth01 = clamp((lin_z_hit - near_p) / (far_p - near_p), 0.0, 0.9999);

    let rel = hit_v - in.mu_sigma.xyz;
    let rel_len = length(rel);
    let rim_dot = select(0.0, dot(rel / rel_len, in.sun_v), rel_len > 1e-4);
    let sculpt = mix(0.84 + 0.24 * rim_dot, 1.0, in.radiance_ms.w * 0.45);
    let rad = max(in.radiance_ms.rgb * sculpt, vec3<f32>(0.0));

    var out: FsOut;
    out.color_hit = vec4<f32>(rad, 1.0);
    out.depth = depth01;
    return out;
}
