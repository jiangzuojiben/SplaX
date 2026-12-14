// Prepended with `common/pbr_brdf.wgsl` + `common/splat_anim.wgsl` + `common/gaussian_cell_integral.wgsl` + `common/splat_2dgs.wgsl`.
// P1 Pass 1: Lightweight 2DGS Visibility Buffer Rasterization (`R32Uint vis_splat_id` + exact 2DGS `Depth32Float`).
// - Only 4B/pixel color bandwidth (8x less than 32B 7-MRT!) + exact per-pixel ray-disk depth eliminates grazing-angle scale clipping.
// - Supports StochasticSplats spatiotemporal blue-noise order-independent transparency when `(style.counts_debug.w & 4u) != 0u`.
// - Strictly 4/8 Storage Buffers, 2/16 Sampled Textures (100% WebGPU Core compliant).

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
    counts_debug: vec4<u32>,       // w: bit0=anim, bit1=earlyz, bit2=stochastic_alpha, bit3=visbuffer_2dgs
    sun_color: vec4<f32>,
};

struct TemporalUniform {
    prev_unjittered_vp: mat4x4<f32>,
    cur_unjittered_vp: mat4x4<f32>,
    jitter_params: vec4<f32>,
    flags: vec4<u32>,              // x=history_valid, y=upscaler_mode, z=frame_index, w=prev_time_bits
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>,
    tint_material: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(3) var<storage, read> draw_indices: array<u32>;
@group(0) @binding(4) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(5) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(6) var<uniform> temporal: TemporalUniform;
@group(0) @binding(7) var footprint_atlas: texture_2d<f32>;
@group(0) @binding(8) var atlas_sampler: sampler;
@group(0) @binding(9) var blue_noise: texture_2d<f32>;

struct VsOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) @interpolate(flat) conic_opacity: vec4<f32>,
    @location(2) local_uv: vec2<f32>,
    @location(3) @interpolate(flat) center_depth: f32,
    @location(4) @interpolate(flat) meta_bits: u32,
    @location(5) @interpolate(flat) flags_bits: u32,
    @location(6) @interpolate(flat) splat_idx: u32,
    @location(7) @interpolate(flat) inst_idx: u32,
    @location(8) @interpolate(flat) inv_axes: vec4<f32>,
};

struct FsVisOut {
    @location(0) vis_id: u32,
    @builtin(frag_depth) hw_z: f32,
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
    let splat_idx = draw_indices[iid];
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
    let radii = compute_splat_obb_radii(radius, p.inv_axes, analytic_cell) * 1.06;
    let offset_px = u1 * (corner.x * radii.x) + u2 * (corner.y * radii.y);
    let px = p.center_depth_radius.xy + offset_px;
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;

    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;
    let hw_z = encode_vis_hw_z(p.center_depth_radius.z, cam.params.y, cam.params.z, splat_idx);
    let local_uv = vec2<f32>(dot(offset_px, p.inv_axes.xy), dot(offset_px, p.inv_axes.zw));
    let inst_raw = p.entity_meta.x & 0x3FFFFFFFu;
    let inst_idx = select(0u, inst_raw - 1u, inst_raw > 0u);

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, hw_z, 1.0);
    out.px_offset = offset_px;
    out.conic_opacity = p.conic_opacity;
    out.local_uv = local_uv;
    out.center_depth = p.center_depth_radius.z;
    out.meta_bits = bitcast<u32>(p.normal_meta.w);
    out.flags_bits = p.entity_meta.w;
    out.splat_idx = splat_idx;
    out.inst_idx = inst_idx;
    out.inv_axes = p.inv_axes;
    return out;
}

fn bayer4x4_vis(p: vec2<u32>) -> f32 {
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
fn fs_main(in: VsOut) -> FsVisOut {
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

    // Exact 2DGS ray-tangent-plane intersection
    let s = raw_splats[in.splat_idx];
    let inst = instances[min(in.inst_idx, arrayLength(&instances) - 1u)];
    let anim_on = (style.counts_debug.w & 1u) != 0u;
    let frame = build_splat_disk_frame(
        s.pos_density.xyz,
        s.cov0_color.xyz,
        s.cov1_kind.xyz,
        s.anim_extra,
        inst.model,
        inst.entity_id_flags.z,
        style.splat_params.x,
        anim_on,
        cam.eye_time.w
    );
    let hit = intersect_ray_splat_disk(
        frame,
        in.clip_pos.xy,
        in.center_depth,
        cam.view,
        cam.proj,
        cam.eye_time.xyz,
        cam.viewport_focal,
        cam.params
    );

    var alpha = 0.0;
    if (footprint_id == 0u) {
        if (analytic_cell) {
            let len1 = length(in.inv_axes.xy);
            let len2 = length(in.inv_axes.zw);
            let u1 = select(vec2<f32>(1.0, 0.0), in.inv_axes.xy / max(len1, 1e-6), len1 > 1e-6);
            let u2 = select(vec2<f32>(0.0, 1.0), in.inv_axes.zw / max(len2, 1e-6), len2 > 1e-6);
            let s1 = 1.0 / max(1.85 * len1, 1e-4);
            let s2 = 1.0 / max(1.85 * len2, 1e-4);
            let cov = eval_elongated_gaussian_cell_cov(d, u1, u2, s1, s2);
            if (cov <= 1e-3) {
                discard;
            }
            alpha = opacity * cov;
        } else {
            let q_screen = max(conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y, 0.0);
            // 2DGS object-space + 0.6px screen-space low-pass filter (Huang et al., SIGGRAPH 2024)
            let q_lp = dot(d, d) / 0.36;
            let q_eff = select(q_screen, min(hit.mahalanobis_q, q_lp), hit.valid);
            if (q_eff > 8.4) {
                discard;
            }
            alpha = opacity * exp(-0.5 * q_eff);
        }
    } else {
        let u_local = in.local_uv;
        if (abs(u_local.x) > 1.2 || abs(u_local.y) > 1.2) {
            discard;
        }
        var sdf_d: f32;
        if (footprint_id == 1u) {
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

    let stochastic_on = (style.counts_debug.w & 4u) != 0u;
    let bayer_alpha = style.splat_params.w > 0.5 || pixel_override != 0u;
    if (stochastic_on && opacity < 0.985) {
        // StochasticSplats: spatiotemporal R2 blue-noise + per-splat hash decorrelation
        // Applied to translucent/soft-alpha splats (`opacity < 0.985`) for unbiased order-independent
        // transparency while keeping opaque surface splats (`opacity >= 0.985`) 100% watertight & pinhole-free!
        let bn_dims = vec2<u32>(textureDimensions(blue_noise));
        let frame_f = f32(temporal.flags.z & 1023u);
        let shift = vec2<u32>(
            u32(fract(frame_f * 0.754877666) * f32(bn_dims.x)),
            u32(fract(frame_f * 0.569840291) * f32(bn_dims.y))
        );
        let bn_px = (vec2<u32>(in.clip_pos.xy) + shift) % bn_dims;
        let bn = textureLoad(blue_noise, vec2<i32>(bn_px), 0).r;
        let sp_hash = fract(f32(((in.splat_idx * 1664525u + 1013904223u) >> 8u) & 0xFFFFu) / 65536.0);
        let thresh = clamp(fract(bn + sp_hash), 0.004, 0.999);
        if (alpha < thresh) {
            discard;
        }
    } else if (bayer_alpha) {
        let px = vec2<u32>(in.clip_pos.xy);
        if (alpha < bayer4x4_vis(px)) {
            discard;
        }
    } else if (alpha < select(0.14, 0.10, analytic_cell)) {
        discard;
    }

    let exact_depth = select(in.center_depth, hit.depth, hit.valid);
    var out: FsVisOut;
    out.vis_id = in.splat_idx + 1u;
    out.hw_z = encode_vis_hw_z(exact_depth, cam.params.y, cam.params.z, in.splat_idx);
    return out;
}
