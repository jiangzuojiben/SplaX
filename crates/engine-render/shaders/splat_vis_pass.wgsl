// Prepended with `common/pbr_brdf.wgsl` + `common/splat_anim.wgsl` + `common/gaussian_cell_integral.wgsl` + `common/splat_2dgs.wgsl`.
// P1 Pass 1: Dual-Path 2DGS Visibility Buffer Rasterization (`R32Uint vis_splat_id` + `Depth32Float`).
// - Fast Early-Z Path (`vs_fast_main` + `fs_fast_main`) for sub-2.5px splats:
//     * NO `@builtin(frag_depth)` -> restores full GPU Hardware Early-Z!
//     * ZERO `raw_splats` / `instances` reads in VS or FS -> >10x less bandwidth & ALU on distant city views.
// - Exact 2DGS Path (`vs_2dgs_large_main` / `vs_main` + `fs_main`) for close-up >2.5px & translucent splats:
//     * Hoists `raw_splats` / `instances` fetch, `build_splat_disk_frame`, and metric dual basis (`u_dual`, `v_dual`)
//       into the Vertex Shader (ZERO `raw_splats` / `instances` reads in Fragment Shader!)
//     * Early screen-space ellipse reject (`q_screen > 12.0`) before ray-plane intersection.
// - Supports GPU Geometry Instancing via `proj_idx = draw_indices[iid]` and `src_splat_idx = bitcast<u32>(p.color_ramp.w)`.
// - Strictly 4/8 Storage Buffers, 2/16 Sampled Textures, <= 10/16 inter-stage locations (100% WebGPU Core compliant).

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

const FAST_VIS_RADIUS_THRESH: f32 = 2.5;

const QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
);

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

fn eval_non_gaussian_footprint_alpha(
    footprint_id: u32,
    seed: u32,
    u_local: vec2<f32>,
    opacity: f32,
) -> f32 {
    var sdf_d = 0.0;
    if (footprint_id == 1u) {
        sdf_d = length(u_local) - 0.88;
    } else if (footprint_id != 0u) {
        let tile_uv = clamp(u_local / 2.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.02), vec2<f32>(0.98));
        let col = f32(footprint_id);
        let row = f32(seed & 3u);
        let atlas_uv = vec2<f32>((col + tile_uv.x) / 8.0, (row + tile_uv.y) / 4.0);
        let enc_d = textureSampleLevel(footprint_atlas, atlas_sampler, atlas_uv, 0.0).r;
        sdf_d = (enc_d - 0.5) * 2.0;
    }
    let sdf_width = fwidth(sdf_d);
    if (footprint_id == 0u) {
        return 0.0;
    }
    if (abs(u_local.x) > 1.2 || abs(u_local.y) > 1.2) {
        return -1.0;
    }
    let softness = max(style.splat_params.z, 0.01);
    let aa_w = max(softness, sdf_width * 0.75);
    let cov = 1.0 - smoothstep(-aa_w, aa_w, sdf_d);
    return opacity * cov;
}

fn should_discard_alpha(
    alpha: f32,
    opacity: f32,
    pixel_override: u32,
    analytic_cell: bool,
    clip_xy: vec2<f32>,
    hash_id: u32,
) -> bool {
    let stochastic_on = (style.counts_debug.w & 4u) != 0u;
    let bayer_alpha = style.splat_params.w > 0.5 || pixel_override != 0u;
    if (stochastic_on && opacity < 0.985) {
        let bn_dims = vec2<u32>(textureDimensions(blue_noise));
        let frame_f = f32(temporal.flags.z & 1023u);
        let shift = vec2<u32>(
            u32(fract(frame_f * 0.754877666) * f32(bn_dims.x)),
            u32(fract(frame_f * 0.569840291) * f32(bn_dims.y))
        );
        let bn_px = (vec2<u32>(clip_xy) + shift) % bn_dims;
        let bn = textureLoad(blue_noise, vec2<i32>(bn_px), 0).r;
        let sp_hash = fract(f32(((hash_id * 1664525u + 1013904223u) >> 8u) & 0xFFFFu) / 65536.0);
        let thresh = clamp(fract(bn + sp_hash), 0.004, 0.999);
        return alpha < thresh;
    } else if (bayer_alpha) {
        let px = vec2<u32>(clip_xy);
        return alpha < bayer4x4_vis(px);
    }
    return alpha < select(0.14, 0.10, analytic_cell);
}

// ---------------------------------------------------------------------------
// Path A: Fast Hardware Early-Z Visibility Pass (`radius_px <= 2.5`)
//   - No `@builtin(frag_depth)` -> GPU Early-Z rejects occluded fragments BEFORE FS runs!
//   - Zero `raw_splats` / `instances` reads in VS or FS.
// ---------------------------------------------------------------------------

struct VsFastOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(2) @interpolate(flat) conic_opacity: vec4<f32>,
    @location(3) @interpolate(flat) ids_meta: vec4<u32>, // [meta_bits, flags_bits, proj_idx, src_splat_idx]
    @location(4) @interpolate(flat) inv_axes: vec4<f32>,
};

@vertex
fn vs_fast_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsFastOut {
    var out: VsFastOut;
    let proj_idx = draw_indices[iid];
    let p = projected[proj_idx];
    let radius = p.center_depth_radius.w;

    if (radius <= 0.0 || radius > FAST_VIS_RADIUS_THRESH) {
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
    let src_splat_idx = bitcast<u32>(p.color_ramp.w);
    let hw_z = encode_vis_hw_z(p.center_depth_radius.z, cam.params.y, cam.params.z, proj_idx);
    let local_uv = vec2<f32>(dot(offset_px, p.inv_axes.xy), dot(offset_px, p.inv_axes.zw));

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, hw_z, 1.0);
    out.px_offset = offset_px;
    out.local_uv = local_uv;
    out.conic_opacity = p.conic_opacity;
    out.ids_meta = vec4<u32>(bitcast<u32>(p.normal_meta.w), p.entity_meta.w, proj_idx, src_splat_idx);
    out.inv_axes = p.inv_axes;
    return out;
}

@fragment
fn fs_fast_main(in: VsFastOut) -> @location(0) u32 {
    let d = in.px_offset;
    let conic = in.conic_opacity.xyz;
    let opacity = in.conic_opacity.w;
    let meta_bits = in.ids_meta.x;
    let flags_bits = in.ids_meta.y;
    let proj_idx = in.ids_meta.z;
    let src_splat_idx = in.ids_meta.w;

    var footprint_id = (meta_bits >> 16u) & 7u;
    let seed = (meta_bits >> 24u) & 0xFFu;
    let pixel_override = (flags_bits >> 18u) & 1u;
    let analytic_cell = (flags_bits & PROJ_FLAG_ANALYTIC_CELL) != 0u;
    let override_fp = u32(style.splat_params.y);
    if (override_fp > 0u && pixel_override == 0u) {
        footprint_id = (override_fp - 1u) & 7u;
    }

    // Evaluate SDF derivative in uniform control flow before any non-uniform branch or discard.
    let non_gauss_alpha = eval_non_gaussian_footprint_alpha(footprint_id, seed, in.local_uv, opacity);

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
            if (q_screen > 8.4) {
                discard;
            }
            alpha = opacity * exp(-0.5 * q_screen);
        }
    } else {
        alpha = non_gauss_alpha;
        if (alpha < 0.0) {
            discard;
        }
    }

    if (should_discard_alpha(alpha, opacity, pixel_override, analytic_cell, in.clip_pos.xy, src_splat_idx)) {
        discard;
    }
    return proj_idx + 1u;
}

// ---------------------------------------------------------------------------
// Path B: Exact 2DGS Ray-Disk Visibility Pass (VS-hoisted Disk Frame, 10/16 locations)
//   - `vs_2dgs_large_main`: draws only close-up splats (`radius_px > 2.5`) after Path A
//   - `vs_main`: draws all splats (`radius_px > 0.0`) for translucent / legacy passes
//   - Zero `raw_splats` / `instances` reads in `fs_main`!
// ---------------------------------------------------------------------------

struct VsOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(2) @interpolate(flat) conic_opacity: vec4<f32>,
    @location(3) @interpolate(flat) ids_meta: vec4<u32>,      // [meta_bits, flags_bits, proj_idx, src_splat_idx]
    @location(4) @interpolate(flat) inv_axes: vec4<f32>,
    @location(5) @interpolate(flat) center_w_depth: vec4<f32>,// [center_w.xyz, center_depth]
    @location(6) @interpolate(flat) n_w_maxr: vec4<f32>,      // [n_w.xyz, max_world_r]
    @location(7) @interpolate(flat) u_dual: vec3<f32>,        // (g11 * t1 - g01 * t2) / gdet
    @location(8) @interpolate(flat) v_dual: vec3<f32>,        // (-g01 * t1 + g00 * t2) / gdet
    @location(9) @interpolate(flat) inv_cov_t: vec3<f32>,
};

struct FsVisOut {
    @location(0) vis_id: u32,
    @builtin(frag_depth) hw_z: f32,
};

fn build_2dgs_vs_out(vid: u32, iid: u32, min_radius: f32) -> VsOut {
    var out: VsOut;
    let proj_idx = draw_indices[iid];
    let p = projected[proj_idx];
    let radius = p.center_depth_radius.w;

    if (radius <= min_radius) {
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
    let hw_z = encode_vis_hw_z(p.center_depth_radius.z, cam.params.y, cam.params.z, proj_idx);
    let local_uv = vec2<f32>(dot(offset_px, p.inv_axes.xy), dot(offset_px, p.inv_axes.zw));
    let inst_raw = p.entity_meta.x & 0x3FFFFFFFu;
    let inst_idx = select(0u, inst_raw - 1u, inst_raw > 0u);
    let src_splat_idx = min(bitcast<u32>(p.color_ramp.w), arrayLength(&raw_splats) - 1u);

    // Hoist `raw_splats`, `instances`, `build_splat_disk_frame`, and tangent metric inverse ONCE per vertex!
    let s = raw_splats[src_splat_idx];
    let inst = instances[min(inst_idx, arrayLength(&instances) - 1u)];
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
    let g00 = dot(frame.t1_w, frame.t1_w);
    let g01 = dot(frame.t1_w, frame.t2_w);
    let g11 = dot(frame.t2_w, frame.t2_w);
    let inv_gdet = 1.0 / max(g00 * g11 - g01 * g01, 1e-12);
    let u_dual = (frame.t1_w * g11 - frame.t2_w * g01) * inv_gdet;
    let v_dual = (frame.t2_w * g00 - frame.t1_w * g01) * inv_gdet;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, hw_z, 1.0);
    out.px_offset = offset_px;
    out.local_uv = local_uv;
    out.conic_opacity = p.conic_opacity;
    out.ids_meta = vec4<u32>(bitcast<u32>(p.normal_meta.w), p.entity_meta.w, proj_idx, src_splat_idx);
    out.inv_axes = p.inv_axes;
    out.center_w_depth = vec4<f32>(frame.center_w, p.center_depth_radius.z);
    out.n_w_maxr = vec4<f32>(frame.n_w, frame.max_world_r);
    out.u_dual = u_dual;
    out.v_dual = v_dual;
    out.inv_cov_t = frame.inv_cov_t;
    return out;
}

@vertex
fn vs_2dgs_large_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    return build_2dgs_vs_out(vid, iid, FAST_VIS_RADIUS_THRESH);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    return build_2dgs_vs_out(vid, iid, 0.0);
}

@fragment
fn fs_main(in: VsOut) -> FsVisOut {
    let d = in.px_offset;
    let conic = in.conic_opacity.xyz;
    let opacity = in.conic_opacity.w;
    let meta_bits = in.ids_meta.x;
    let flags_bits = in.ids_meta.y;
    let proj_idx = in.ids_meta.z;
    let src_splat_idx = in.ids_meta.w;

    var footprint_id = (meta_bits >> 16u) & 7u;
    let seed = (meta_bits >> 24u) & 0xFFu;
    let pixel_override = (flags_bits >> 18u) & 1u;
    let analytic_cell = (flags_bits & PROJ_FLAG_ANALYTIC_CELL) != 0u;
    let override_fp = u32(style.splat_params.y);
    if (override_fp > 0u && pixel_override == 0u) {
        footprint_id = (override_fp - 1u) & 7u;
    }

    // Evaluate SDF derivative in uniform control flow before any non-uniform branch or discard.
    let non_gauss_alpha = eval_non_gaussian_footprint_alpha(footprint_id, seed, in.local_uv, opacity);

    // Early screen-space ellipse reject on quad corners BEFORE ray-plane intersection!
    let q_screen = max(conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y, 0.0);
    if (footprint_id == 0u && !analytic_cell && q_screen > 14.0) {
        discard;
    }

    // Fast ray-tangent-plane intersection using VS-hoisted frame & dual tangent basis (zero VRAM reads!)
    let center_w = in.center_w_depth.xyz;
    let center_d = in.center_w_depth.w;
    let n_w = in.n_w_maxr.xyz;
    let max_world_r = in.n_w_maxr.w;

    let vw = max(cam.viewport_focal.x, 1.0);
    let vh = max(cam.viewport_focal.y, 1.0);
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let ndc_x = (in.clip_pos.x / vw) * 2.0 - 1.0 - jit_ndc.x;
    let ndc_y = 1.0 - (in.clip_pos.y / vh) * 2.0 - jit_ndc.y;

    let r_cam = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t_cam = cam.view[3].xyz;
    let r_inv = transpose(r_cam);

    var ray_o: vec3<f32>;
    var ray_d: vec3<f32>;
    if (is_ortho) {
        let view_o = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), 0.0);
        ray_o = r_inv * (view_o - t_cam);
        ray_d = normalize(r_inv * vec3<f32>(0.0, 0.0, -1.0));
    } else {
        ray_o = cam.eye_time.xyz;
        let view_d = normalize(vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -1.0));
        ray_d = normalize(r_inv * view_d);
    }

    var hit_valid = false;
    var hit_depth = center_d;
    var hit_q = q_screen;
    let denom = dot(ray_d, n_w);
    if (abs(denom) >= 0.035) {
        let t_hit = dot(center_w - ray_o, n_w) / denom;
        if (t_hit > 0.0) {
            let p_hit = ray_o + ray_d * t_hit;
            let z_hit = -(cam.view * vec4<f32>(p_hit, 1.0)).z;
            if (z_hit > cam.params.y + 1e-4) {
                let max_dz = max_world_r * 2.5;
                hit_depth = max(center_d + clamp(z_hit - center_d, -max_dz, max_dz), cam.params.y + 1e-4);
                let delta = p_hit - center_w;
                let lx = dot(delta, in.u_dual);
                let ly = dot(delta, in.v_dual);
                hit_q = max(
                    in.inv_cov_t.x * lx * lx
                        + 2.0 * in.inv_cov_t.y * lx * ly
                        + in.inv_cov_t.z * ly * ly,
                    0.0
                );
                hit_valid = true;
            }
        }
    }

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
            let q_lp = dot(d, d) / 0.36;
            let q_eff = select(q_screen, min(hit_q, q_lp), hit_valid);
            if (q_eff > 8.4) {
                discard;
            }
            alpha = opacity * exp(-0.5 * q_eff);
        }
    } else {
        alpha = non_gauss_alpha;
        if (alpha < 0.0) {
            discard;
        }
    }

    if (should_discard_alpha(alpha, opacity, pixel_override, analytic_cell, in.clip_pos.xy, src_splat_idx)) {
        discard;
    }

    let exact_depth = select(center_d, hit_depth, hit_valid);
    var out: FsVisOut;
    out.vis_id = proj_idx + 1u;
    out.hw_z = encode_vis_hw_z(exact_depth, cam.params.y, cam.params.z, proj_idx);
    return out;
}
