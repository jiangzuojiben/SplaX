// Prepended with `common/vol_splat_math.wgsl`.
// Track B1: Sorted Vol3DGS Analytical Beer-Lambert Volumetric Gaussian Rasterizer
// - Draws strictly `[opaque_count .. opaque_count + vol_count)` back-to-front via DualDrawIndirect offset 16
// - Evaluates perspective-exact 3D Gaussian 1D line integral with analytical erf clipping against `gbuf_depth`
// - Hardware premultiplied blend into `vol_splat_hdr` (`Rgba16Float`, cleared to `(0, 0, 0, 1)`):
//     * RGB: `One * src + OneMinusSrcAlpha * dst`  -> C_new = alpha*L + (1-alpha)*C_old
//     * A:   `Zero * src + OneMinusSrcAlpha * dst` -> T_new = (1-alpha)*T_old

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
    conic_opacity: vec4<f32>, // xyz = (P00, P01, P02), w = sigma_peak
    color_ramp: vec4<f32>,    // rgb = shaded HDR radiance, a = fog_T
    normal_meta: vec4<f32>,   // xyz = view_pos (mu_v), w = packed_vol_meta
    inv_axes: vec4<f32>,      // xyz = (P11, P12, P22), w = splat_idx_f32
    entity_meta: vec4<u32>,   // z = packed view-space sun_dir + stylize_mode
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> vol_splat_u: VolSplatUniform;
@group(0) @binding(2) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(3) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) mu_sigma: vec4<f32>,
    @location(1) @interpolate(flat) prec_a: vec3<f32>,
    @location(2) @interpolate(flat) prec_b: vec3<f32>,
    @location(3) @interpolate(flat) radiance_ms: vec4<f32>,
    @location(4) @interpolate(flat) sun_v: vec3<f32>,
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
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_depth));
    let px = clamp(vec2<i32>(floor(in.clip_pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / max(vec2<f32>(dims), vec2<f32>(1.0));

    let ray = vol_splat_view_ray(uv, cam.viewport_focal, cam.params);
    let ro_v = ray[0];
    let rd_v = ray[1];

    let g_lin_z = textureLoad(gbuf_depth, px, 0).r;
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
    if (alpha < 0.003) {
        discard;
    }

    // Overdraw debug heatmap mode (`DebugView::VolSplatOverdraw == 16`)
    if (vol_splat_u.counts.w == 16u) {
        return vec4<f32>(0.09, 0.045, 0.015, 0.0);
    }

    // Subtle intra-splat sculptural directional shading using exact 3D hit offset at t_max!
    let hit_v = ro_v + rd_v * clamp(res.z, 0.0, t_opaque);
    let rel = hit_v - in.mu_sigma.xyz;
    let rel_len = length(rel);
    let rim_dot = select(0.0, dot(rel / rel_len, in.sun_v), rel_len > 1e-4);
    let sculpt = mix(0.84 + 0.24 * rim_dot, 1.0, in.radiance_ms.w * 0.45);
    let rad = max(in.radiance_ms.rgb * sculpt, vec3<f32>(0.0));

    // Premultiplied radiance + alpha (hardware blend computes C_new = a*L + (1-a)*C_old, T_new = (1-a)*T_old!)
    return vec4<f32>(rad * alpha, alpha);
}
