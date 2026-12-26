// Prepended with `common/pbr_brdf.wgsl` + `common/gaussian_cell_integral.wgsl` + `common/vol_splat_math.wgsl`.
// Unified Radial-Sorted Forward Alpha Blending Rasterizer (Surface Translucent PBR + VolumetricMedia Vol3DGS):
// - Draws strictly `[opaque_count .. opaque_count + unified_translucent_count)` back-to-front via DualDrawIndirect offset 16
// - Single deterministic pass: ZERO stochastic noise, ZERO temporal accumulation dependency!
// - Hardware read-only Early-Z (`splat_hw_depth`, `depth_write_enabled = false`, `CompareFunction::LessEqual`)
//   culls wall-occluded translucent splats using conservative front-bound logarithmic `hw_z`.
// - Surface Translucent (`PROJ_FLAG_TRANSLUCENT_BLEND`):
//     * Tight OBB quad (`compute_splat_obb_radii`), Gaussian / analytic cell / SDF footprint coverage,
//       soft `gbuf_depth` intersection clip, Dual-Lobe Premultiplied PBR (`alpha_eff * L_diff + cov_clip * L_spec`).
// - VolumetricMedia (`PROJ_FLAG_VOLUMETRIC_MEDIA`):
//     * Perspective-exact 3D Gaussian 1D Beer-Lambert line integral with analytical `erf` clipping against `gbuf_depth`.
// - Hardware premultiplied blend into `vol_splat_hdr` (`Rgba16Float`, cleared to `(0, 0, 0, 1)`):
//     * RGB: `One * src + OneMinusSrcAlpha * dst`  -> C_new = C_premul + (1-alpha)*C_old
//     * A:   `Zero * src + OneMinusSrcAlpha * dst` -> T_new = (1-alpha)*T_old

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

// `ProjectedSplat` (64B) is provided by prepended `common/projected_splat.wgsl`.

// 3 Uniforms + 2 Storage Buffers + 2 Sampled Textures + 1 Sampler (100% WebGPU Core compliant)
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> vol_splat_u: VolSplatUniform;
@group(0) @binding(2) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(3) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(4) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(5) var<uniform> style: StyleUniform;
@group(0) @binding(6) var footprint_atlas: texture_2d<f32>;
@group(0) @binding(7) var atlas_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    // Surface: px_offset in xy, local_uv in zw. Volumetric: unused.
    @location(0) px_local_uv: vec4<f32>,
    // Surface: (conic.xyz, opacity). Volumetric: (P00, P01, P02, sigma_peak).
    @location(1) @interpolate(flat) conic_or_preca: vec4<f32>,
    // Surface: inv_axes. Volumetric: (P11, P12, P22, 0).
    @location(2) @interpolate(flat) inv_axes_or_precb: vec4<f32>,
    // Surface: (L_diff_emit.rgb, center_depth). Volumetric: (L_vol.rgb, multi_scatter).
    @location(3) @interpolate(flat) rad_depth: vec4<f32>,
    // Surface: (L_spec.rgb, world_r_soft). Volumetric: (mu_v.xyz, 0).
    @location(4) @interpolate(flat) spec_or_mu: vec4<f32>,
    // [flags_bits, packed_raster_meta, 0, 0]
    @location(5) @interpolate(flat) meta_flags: vec4<u32>,
};

const QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
);

fn encode_conservative_hw_z(linear_depth: f32, near_p: f32, far_p: f32) -> f32 {
    let safe_near = max(near_p, 1e-4);
    let log_range = max(log2(max(far_p / safe_near, 2.0)), 1e-4);
    return clamp(log2(max(linear_depth / safe_near, 1.0)) / log_range, 0.0, 0.999);
}

fn eval_translucent_footprint_cov(
    footprint_id: u32,
    seed: u32,
    u_local: vec2<f32>,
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
    return 1.0 - smoothstep(-aa_w, aa_w, sdf_d);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    var out: VsOut;
    let splat_idx = sorted_indices[iid];
    let p = projected[splat_idx];
    let radius = p.center_depth_radius.w;
    let flags_bits = p.entity_meta.w;
    let is_surface = (flags_bits & PROJ_FLAG_TRANSLUCENT_BLEND) != 0u;
    let surf_op = select(proj_unpack_vol_sigma(p), proj_unpack_opacity(p), is_surface);
    if (radius <= 0.0 || surf_op <= 1e-4) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let min_f = max(min(cam.viewport_focal.z, cam.viewport_focal.w), 1e-4);
    let corner = QUAD_CORNERS[vid];

    if (is_surface) {
        let p_inv_axes = proj_unpack_inv_axes(p);
        let p_conic_op = proj_unpack_conic_opacity(p);
        let len1 = length(p_inv_axes.xy);
        let len2 = length(p_inv_axes.zw);
        let u1 = select(vec2<f32>(1.0, 0.0), p_inv_axes.xy / max(len1, 1e-6), len1 > 1e-6);
        let u2 = select(vec2<f32>(0.0, 1.0), p_inv_axes.zw / max(len2, 1e-6), len2 > 1e-6);
        let analytic_cell = (flags_bits & PROJ_FLAG_ANALYTIC_CELL) != 0u;
        let radii = compute_splat_obb_radii(radius, p_inv_axes, analytic_cell) * 1.06;
        let offset_px = u1 * (corner.x * radii.x) + u2 * (corner.y * radii.y);
        let px = p.center_depth_radius.xy + offset_px;
        let ndc_x = (px.x / vw) * 2.0 - 1.0;
        let ndc_y = 1.0 - (px.y / vh) * 2.0;

        let depth = p.center_depth_radius.z;
        let is_ortho = cam.params.x > 0.5;
        let world_r = select(radius * depth / min_f, radius / min_f, is_ortho);
        // Conservative front-bound depth for lossless hardware Early-Z against `splat_hw_depth`.
        let z_front = max(depth - min(world_r * 1.5, depth * 0.5), cam.params.y);
        let hw_z = encode_conservative_hw_z(z_front, cam.params.y, cam.params.z);

        let local_uv = vec2<f32>(dot(offset_px, p_inv_axes.xy), dot(offset_px, p_inv_axes.zw));
        let spec_hdr = pbr_unpack_rgb9e5(p.entity_meta.z);

        out.clip_pos = vec4<f32>(ndc_x, ndc_y, hw_z, 1.0);
        out.px_local_uv = vec4<f32>(offset_px.x, offset_px.y, local_uv.x, local_uv.y);
        out.conic_or_preca = p_conic_op;
        out.inv_axes_or_precb = p_inv_axes;
        out.rad_depth = vec4<f32>(proj_unpack_color(p), depth);
        out.spec_or_mu = vec4<f32>(spec_hdr, max(world_r, 0.02));
        out.meta_flags = vec4<u32>(flags_bits, proj_unpack_raster_meta_bits(p), 0u, 0u);
        return out;
    }

    // VolumetricMedia (Vol3DGS Beer-Lambert with overflow-proof Cholesky L)
    let mu_v = proj_unpack_vol_pos(p);
    let chol_a = proj_unpack_vol_chol_a(p);
    let chol_b = proj_unpack_vol_chol_b(p);
    let px = p.center_depth_radius.xy + corner * radius;
    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;
    let lin_z = max(-mu_v.z, cam.params.y);
    let is_ortho = cam.params.x > 0.5;
    let vol_r = select(radius * lin_z / min_f, radius / min_f, is_ortho);
    // Very conservative front-bound depth so intersecting volumetric clouds still run analytical erf clip!
    let z_front = max(lin_z - vol_r * 2.0, cam.params.y);
    let hw_z = encode_conservative_hw_z(z_front, cam.params.y, cam.params.z);
    let ms = f32((p.entity_meta.z >> 26u) & 0x3Fu) / 63.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, hw_z, 1.0);
    out.px_local_uv = vec4<f32>(0.0);
    out.conic_or_preca = vec4<f32>(chol_a, surf_op);
    out.inv_axes_or_precb = vec4<f32>(chol_b, 0.0);
    out.rad_depth = vec4<f32>(proj_unpack_vol_rgb(p), ms);
    out.spec_or_mu = vec4<f32>(mu_v, 0.0);
    out.meta_flags = vec4<u32>(flags_bits, 0u, 0u, 0u);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let flags_bits = in.meta_flags.x;
    let is_surface = (flags_bits & PROJ_FLAG_TRANSLUCENT_BLEND) != 0u;
    let meta_bits = in.meta_flags.y;
    var footprint_id = select(0u, (meta_bits >> 16u) & 7u, is_surface);
    let seed = (meta_bits >> 24u) & 3u;
    let pixel_override = (flags_bits >> 18u) & 1u;
    let override_fp = u32(style.splat_params.y);
    if (is_surface && override_fp > 0u && pixel_override == 0u) {
        footprint_id = (override_fp - 1u) & 7u;
    }
    // Evaluate SDF derivative in uniform control flow before any non-uniform branch or discard.
    let fp_cov = eval_translucent_footprint_cov(footprint_id, seed, in.px_local_uv.zw);

    let dims = vec2<i32>(textureDimensions(gbuf_depth));
    let px = clamp(vec2<i32>(floor(in.clip_pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let g_lin_z = textureLoad(gbuf_depth, px, 0).r;

    if (is_surface) {
        let splat_depth = in.rad_depth.w;
        let world_r = in.spec_or_mu.w;
        // Soft analytical depth fade against opaque G-Buffer depth (eliminates harsh ground intersection seams)
        let soft_band = clamp(world_r * 0.65, 0.015, 0.35);
        let delta_z = g_lin_z - splat_depth;
        let soft_clip = smoothstep(-soft_band * 0.25, soft_band, delta_z);
        if (soft_clip <= 0.002) {
            discard;
        }

        var cov = 0.0;
        let analytic_cell = (flags_bits & PROJ_FLAG_ANALYTIC_CELL) != 0u;
        if (footprint_id == 0u) {
            let d = in.px_local_uv.xy;
            if (analytic_cell) {
                let len1 = length(in.inv_axes_or_precb.xy);
                let len2 = length(in.inv_axes_or_precb.zw);
                let u1 = select(vec2<f32>(1.0, 0.0), in.inv_axes_or_precb.xy / max(len1, 1e-6), len1 > 1e-6);
                let u2 = select(vec2<f32>(0.0, 1.0), in.inv_axes_or_precb.zw / max(len2, 1e-6), len2 > 1e-6);
                let s1 = 1.0 / max(1.85 * len1, 1e-4);
                let s2 = 1.0 / max(1.85 * len2, 1e-4);
                cov = eval_elongated_gaussian_cell_cov(d, u1, u2, s1, s2);
            } else {
                let conic = in.conic_or_preca.xyz;
                let q = max(conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y, 0.0);
                if (q > 11.5) {
                    discard;
                }
                cov = exp2(PROJ_NEG_HALF_LOG2E * q);
            }
        } else {
            if (fp_cov < 0.0) {
                discard;
            }
            cov = fp_cov;
        }

        let cov_clip = clamp(cov * soft_clip, 0.0, 1.0);
        let alpha_eff = clamp(cov_clip * in.conic_or_preca.w, 0.0, 1.0);
        if (alpha_eff < 0.002 && cov_clip < 0.005) {
            discard;
        }

        if (vol_splat_u.counts.w == 16u) {
            return vec4<f32>(0.09, 0.045, 0.015, 0.0);
        }

        // Dual-Lobe Energy-Conserving Premultiplied PBR:
        // Diffuse + Emissive scale with material alpha (`alpha_eff`);
        // Fresnel Specular scales ONLY with spatial footprint coverage (`cov_clip`), keeping clear glass reflections crisp!
        let diff_emit = max(in.rad_depth.rgb, vec3<f32>(0.0));
        let spec_hdr = max(in.spec_or_mu.rgb, vec3<f32>(0.0));
        let premul_rgb = diff_emit * alpha_eff + spec_hdr * cov_clip;
        return vec4<f32>(premul_rgb, alpha_eff);
    }

    // VolumetricMedia (Vol3DGS Analytical Beer-Lambert + Condor erf clip)
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / max(vec2<f32>(dims), vec2<f32>(1.0));
    let ray = vol_splat_view_ray(uv, cam.viewport_focal, cam.params);
    let ro_v = ray[0];
    let rd_v = ray[1];
    let t_opaque = select(g_lin_z / max(-rd_v.z, 1e-4), g_lin_z, cam.params.x > 0.5);

    let res = vol_splat_ray_eval_chol(
        ro_v,
        rd_v,
        in.spec_or_mu.xyz,
        in.conic_or_preca.x,
        in.conic_or_preca.y,
        in.conic_or_preca.z,
        in.inv_axes_or_precb.x,
        in.inv_axes_or_precb.y,
        in.inv_axes_or_precb.z,
        in.conic_or_preca.w,
        t_opaque
    );
    let alpha = res.x;
    if (alpha < 0.003) {
        discard;
    }

    if (vol_splat_u.counts.w == 16u) {
        return vec4<f32>(0.09, 0.045, 0.015, 0.0);
    }

    let rad = max(in.rad_depth.rgb, vec3<f32>(0.0));
    return vec4<f32>(rad * alpha, alpha);
}
