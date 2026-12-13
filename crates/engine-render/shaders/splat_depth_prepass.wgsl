// Pass 2A: Hardware Depth32Float Z-Pre-Pass for Opaque Track A Splats.
// Uses exact bit-for-bit identical tight rotated OBB quad vertices and `compute_splat_hw_z` as
// `splat_raster.wgsl::vs_main_earlyz` so Pass 2B (`CompareFunction::Equal`, zero `discard`)
// runs at 100% hardware Early-Z with zero corner leaks and 100% deterministic static zero-shimmer!

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct StyleUniform {
    splat_params: vec4<f32>,       // x=scale_mult, y=footprint_override, z=softness, w=bayer_alpha
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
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
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(3) var<storage, read> opaque_indices: array<u32>;
@group(0) @binding(4) var footprint_atlas: texture_2d<f32>;
@group(0) @binding(5) var atlas_sampler: sampler;

struct VsOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) @interpolate(flat) conic_opacity: vec4<f32>,
    @location(2) local_uv: vec2<f32>,
    @location(3) @interpolate(flat) eigen_axes: vec4<f32>,
    @location(4) @interpolate(flat) eigen_sigmas: vec2<f32>,
    @location(5) @interpolate(flat) meta_bits: u32,
    @location(6) @interpolate(flat) flags_bits: u32,
};

const QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
);

fn compute_splat_hw_z(
    center_d: f32,
    near: f32,
    far: f32,
    splat_idx: u32,
) -> f32 {
    let safe_near = max(near, 1e-4);
    let log_range = max(log2(max(far / safe_near, 2.0)), 1e-4);
    let log_z = clamp(log2(max(center_d / safe_near, 1.0)) / log_range, 0.0, 0.999);
    let tie_bits = ((splat_idx * 2654435761u) >> 22u) & 0x3FFu;
    return clamp(log_z + f32(tie_bits) * 6.5e-8, 0.0, 0.999999);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    var out: VsOut;
    let splat_idx = opaque_indices[iid];
    let p = projected[splat_idx];
    let radius = p.center_depth_radius.w;

    if (radius <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let corner = QUAD_CORNERS[vid];
    let len1 = length(p.inv_axes.xy);
    let len2 = length(p.inv_axes.zw);
    let u1 = select(vec2<f32>(1.0, 0.0), p.inv_axes.xy / max(len1, 1e-6), len1 > 1e-6);
    let u2 = select(vec2<f32>(0.0, 1.0), p.inv_axes.zw / max(len2, 1e-6), len2 > 1e-6);
    let analytic_cell = (p.entity_meta.w & PROJ_FLAG_ANALYTIC_CELL) != 0u;
    let radii = compute_splat_obb_radii(radius, p.inv_axes, analytic_cell);
    let offset_px = u1 * (corner.x * radii.x) + u2 * (corner.y * radii.y);
    let px = p.center_depth_radius.xy + offset_px;
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;

    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;
    let hw_z = compute_splat_hw_z(p.center_depth_radius.z, cam.params.y, cam.params.z, splat_idx);
    let s1 = 1.0 / max(1.85 * len1, 1e-4);
    let s2 = 1.0 / max(1.85 * len2, 1e-4);
    let local_uv = vec2<f32>(dot(offset_px, p.inv_axes.xy), dot(offset_px, p.inv_axes.zw));

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, hw_z, 1.0);
    out.px_offset = offset_px;
    out.conic_opacity = p.conic_opacity;
    out.local_uv = local_uv;
    out.eigen_axes = vec4<f32>(u1.x, u1.y, u2.x, u2.y);
    out.eigen_sigmas = vec2<f32>(s1, s2);
    out.meta_bits = bitcast<u32>(p.normal_meta.w);
    out.flags_bits = p.entity_meta.w;
    return out;
}

fn bayer4x4(p: vec2<u32>) -> f32 {
    let idx = (p.y & 3u) * 4u + (p.x & 3u);
    let m = array<f32, 16>(
        0.0,  8.0,  2.0, 10.0,
        12.0, 4.0, 14.0,  6.0,
        3.0, 11.0,  1.0,  9.0,
        15.0, 7.0, 13.0,  5.0
    );
    return (m[idx] + 0.5) / 16.0;
}

@fragment
fn fs_main(in: VsOut) {
    let d = in.px_offset;
    let conic = in.conic_opacity.xyz;
    let opacity = in.conic_opacity.w;

    var footprint_id = (in.meta_bits >> 16u) & 7u;
    let seed = (in.meta_bits >> 24u) & 0xFFu;
    let pixel_override = (in.flags_bits >> 18u) & 1u;
    let analytic_cell = (in.flags_bits & PROJ_FLAG_ANALYTIC_CELL) != 0u;
    let override_fp = u32(style.splat_params.y);
    if (override_fp > 0u && pixel_override == 0u) {
        footprint_id = (override_fp - 1u) & 7u;
    }

    var alpha = 0.0;
    if (footprint_id == 0u) {
        if (analytic_cell) {
            let cov = eval_elongated_gaussian_cell_cov(
                d,
                in.eigen_axes.xy,
                in.eigen_axes.zw,
                in.eigen_sigmas.x,
                in.eigen_sigmas.y,
            );
            if (cov <= 1e-3) {
                discard;
            }
            alpha = opacity * cov;
        } else {
            let power = -0.5 * (conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y);
            if (power < -4.2) {
                discard;
            }
            alpha = opacity * exp(power);
        }
    } else {
        let u_local = in.local_uv;
        if (abs(u_local.x) > 1.2 || abs(u_local.y) > 1.2) {
            discard;
        }
        var sdf_d: f32;
        if (footprint_id == 1u) {
            // Analytical HardDisc fast-path (exact match to `footprint_atlas.rs`: `length(p) - 0.88`, zero tex fetch!)
            sdf_d = length(u_local) - 0.88;
        } else {
            let tile_uv = clamp(u_local / 2.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.02), vec2<f32>(0.98));
            let col = f32(footprint_id);
            let row = f32(seed & 3u);
            let atlas_uv = vec2<f32>((col + tile_uv.x) / 8.0, (row + tile_uv.y) / 4.0);
            let enc_d = textureSampleLevel(footprint_atlas, atlas_sampler, atlas_uv, 0.0).r;
            sdf_d = (enc_d - 0.5) * 2.0;
        }

        let softness = max(style.splat_params.z, 0.01);
        let fw = fwidth(sdf_d);
        let aa_w = max(softness, fw * 0.75);
        let cov = 1.0 - smoothstep(-aa_w, aa_w, sdf_d);
        alpha = opacity * cov;
    }

    let bayer_alpha = style.splat_params.w > 0.5 || pixel_override != 0u;
    if (bayer_alpha) {
        let px = vec2<u32>(in.clip_pos.xy);
        if (alpha < bayer4x4(px)) {
            discard;
        }
    } else if (alpha < select(0.14, 0.10, analytic_cell)) {
        discard;
    }
}
