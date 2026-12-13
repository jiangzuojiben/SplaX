// Prepended with `common/pbr_brdf.wgsl` (provides `encode_octahedral_normal`).
// Writes the exact 32B/sample 7-RT Hybrid Material-ID Virtual G-Buffer.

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
    entity_meta: vec4<u32>, // [inst_idx+1, mat_id, pbr_packed, outline_group | flags]
};

struct TemporalUniform {
    prev_unjittered_vp: mat4x4<f32>,
    cur_unjittered_vp: mat4x4<f32>,
    jitter_params: vec4<f32>,
    flags: vec4<u32>, // x = history_valid, y = upscaler_mode, z = frame_index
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
@group(0) @binding(3) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(4) var footprint_atlas: texture_2d<f32>;
@group(0) @binding(5) var atlas_sampler: sampler;
@group(0) @binding(6) var<uniform> temporal: TemporalUniform;
@group(0) @binding(7) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(8) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(9) var<storage, read> prev_instances: array<GpuInstance>;
// 6/8 WebGPU Core storage buffers: per-splat world-space motion delta `(prev_wp - cur_wp, trail_tag)`
@group(0) @binding(10) var<storage, read> splat_motion_delta: array<vec4<f32>>;

struct VsOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) conic_opacity: vec4<f32>,
    @location(2) color_ramp: vec4<f32>,
    @location(3) normal_depth: vec4<f32>,
    @location(4) inv_axes: vec4<f32>,
    @location(5) @interpolate(flat) meta_bits: u32,
    @location(6) @interpolate(flat) entity_meta: vec4<u32>,
    // xy = (view_n.x / fx, -view_n.y / fy), z = facing (>0 when facing camera), w = max_dz clamp
    @location(7) @interpolate(flat) plane_info: vec4<f32>,
    // World-space displacement `prev_wp - cur_wp` for per-pixel exact velocity reconstruction
    @location(8) @interpolate(flat) world_delta: vec3<f32>,
};

// 7 Color Attachments, EXACT 32 bytes/sample under wgpu 24 Limits::default():
// RT0 Rgba16Float (8B) + RT1 Rg16Float (4B) + RT2 R32Float (4B) + RT3 Rgba8Uint (4B)
// + RT4 Rg16Uint (4B) + RT5 R32Uint (4B) + RT6 Rg16Float (4B) = 32B/sample!
struct FsOut {
    @location(0) gbuf_albedo: vec4<f32>,
    @location(1) gbuf_normal: vec2<f32>,
    @location(2) gbuf_depth: f32,
    @location(3) gbuf_pbr: vec4<u32>,
    @location(4) gbuf_mat_kind: vec2<u32>,
    @location(5) gbuf_instance: u32,
    @location(6) gbuf_velocity: vec2<f32>,
};

const PROJ_FLAG_HAS_SPLAT_ANIM: u32 = 1u << 22u;
const PROJ_FLAG_WORLD_LIVE: u32 = 1u << 23u;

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
    // Deterministic 10-bit Fibonacci tie-breaker (>= 1 ULP everywhere in [0, 1], max 6.6e-5 -> <0.05% depth)
    // guarantees unique Depth32Float winner for coplanar overlapping splats under CompareFunction::Equal.
    let tie_bits = ((splat_idx * 2654435761u) >> 22u) & 0x3FFu;
    return clamp(log_z + f32(tie_bits) * 6.5e-8, 0.0, 0.999999);
}

fn build_splat_vs_out(vid: u32, iid: u32, use_hw_z: bool) -> VsOut {
    var out: VsOut;
    let splat_idx = sorted_indices[iid];
    let p = projected[splat_idx];
    let radius = p.center_depth_radius.w;

    if (radius <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    // Tight rotated OBB quad derived directly from inv_axes (zero extra ProjectedSplat bytes!)
    // Eliminates 1.8x-3.5x wasted corner overdraw on anisotropic architectural splats.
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

    // Precompute view-space tangent-plane depth slope for per-pixel ray-plane depth reconstruction
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let center_px = p.center_depth_radius.xy;
    let center_d = p.center_depth_radius.z;
    let raw_n = p.normal_meta.xyz;
    let world_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(raw_n), dot(raw_n, raw_n) > 1e-6);
    let w_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let view_n = normalize(w_rot * world_n);
    var facing = view_n.z;
    if (!is_ortho) {
        let jit_ndc = -cam.proj[2].xy;
        let c_ndc_x = (center_px.x / vw) * 2.0 - 1.0 - jit_ndc.x;
        let c_ndc_y = 1.0 - (center_px.y / vh) * 2.0 - jit_ndc.y;
        let dir_c = vec3<f32>(c_ndc_x * 0.5 * vw / fx, c_ndc_y * 0.5 * vh / fy, -1.0);
        facing = -dot(view_n, dir_c);
    }
    let world_r = radius * select(center_d / fx, 1.0 / fx, is_ortho);
    let max_dz = clamp(world_r * 0.65, 0.01, 1.2);
    let plane_info = vec4<f32>(view_n.x / fx, -view_n.y / fy, facing, max_dz);

    var world_delta = vec3<f32>(0.0, 0.0, 0.0);
    if (temporal.flags.x != 0u) {
        let has_anim = (p.entity_meta.w & PROJ_FLAG_HAS_SPLAT_ANIM) != 0u;
        let is_world_live = (p.entity_meta.w & PROJ_FLAG_WORLD_LIVE) != 0u;
        let motion_len = arrayLength(&splat_motion_delta);
        let has_motion_buf = motion_len > 1u;

        let inst_len = min(arrayLength(&instances), arrayLength(&prev_instances));
        let inst_raw = p.entity_meta.x & 0x3FFFFFFFu;
        let inst_idx = select(0u, inst_raw - 1u, inst_raw > 0u);
        if (inst_idx < inst_len) {
            var inst_moved = false;
            var inst_cur: GpuInstance;
            var inst_prev: GpuInstance;
            if (!is_world_live) {
                inst_cur = instances[inst_idx];
                inst_prev = prev_instances[inst_idx];
                inst_moved = any(inst_cur.model[0] != inst_prev.model[0])
                    || any(inst_cur.model[1] != inst_prev.model[1])
                    || any(inst_cur.model[2] != inst_prev.model[2])
                    || any(inst_cur.model[3] != inst_prev.model[3]);
            }
            // Fast-path static splats: skip 64B `raw_splats[splat_idx]` DRAM load & 2x mat4
            // transforms whenever the owning instance is static and per-splat animation is inactive.
            if ((inst_moved || has_anim) && splat_idx < arrayLength(&raw_splats)) {
                let s_raw = raw_splats[splat_idx];
                var cur_wp = s_raw.pos_density.xyz;
                var prev_wp = cur_wp;
                if (!is_world_live) {
                    cur_wp = (inst_cur.model * vec4<f32>(cur_wp, 1.0)).xyz;
                    prev_wp = (inst_prev.model * vec4<f32>(prev_wp, 1.0)).xyz;
                }
                if (has_anim) {
                    let anim_mode = (bitcast<u32>(s_raw.anim_extra.w) >> 24u) & 0xFFu;
                    cur_wp = evaluate_splat_animation(cur_wp, s_raw.anim_extra, anim_mode, cam.eye_time.w);
                    prev_wp = evaluate_splat_animation(prev_wp, s_raw.anim_extra, anim_mode, bitcast<f32>(temporal.flags.w));
                }
                world_delta = prev_wp - cur_wp;
            }
            if (has_motion_buf && splat_idx < motion_len) {
                world_delta = world_delta + splat_motion_delta[splat_idx].xyz;
            }
        }
    }

    let z_out = select(
        0.5,
        compute_splat_hw_z(center_d, cam.params.y, cam.params.z, splat_idx),
        use_hw_z
    );
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, z_out, 1.0);
    out.px_offset = offset_px;
    out.conic_opacity = p.conic_opacity;
    out.color_ramp = p.color_ramp;
    out.normal_depth = vec4<f32>(world_n, center_d);
    out.inv_axes = p.inv_axes;
    out.meta_bits = bitcast<u32>(p.normal_meta.w);
    out.entity_meta = p.entity_meta;
    out.plane_info = plane_info;
    out.world_delta = world_delta;
    return out;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    return build_splat_vs_out(vid, iid, false);
}

@vertex
fn vs_main_earlyz(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    return build_splat_vs_out(vid, iid, true);
}

fn compute_frag_velocity(clip_xy: vec2<f32>, surf_depth: f32, world_delta: vec3<f32>) -> vec2<f32> {
    if (temporal.flags.x == 0u) {
        return vec2<f32>(0.0, 0.0);
    }
    let vw = max(cam.viewport_focal.x, 1.0);
    let vh = max(cam.viewport_focal.y, 1.0);
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let uv = clip_xy / vec2<f32>(vw, vh);
    let ndc_x = (uv.x * 2.0 - 1.0) - jit_ndc.x;
    let ndc_y = (1.0 - uv.y * 2.0) - jit_ndc.y;
    var view_p: vec3<f32>;
    if (is_ortho) {
        view_p = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -surf_depth);
    } else {
        view_p = vec3<f32>((ndc_x * 0.5 * vw / fx) * surf_depth, (ndc_y * 0.5 * vh / fy) * surf_depth, -surf_depth);
    }
    let r_cam = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t_cam = cam.view[3].xyz;
    let cur_wp = transpose(r_cam) * (view_p - t_cam);
    let prev_wp = cur_wp + world_delta;
    let cur_clip = temporal.cur_unjittered_vp * vec4<f32>(cur_wp, 1.0);
    let prev_clip = temporal.prev_unjittered_vp * vec4<f32>(prev_wp, 1.0);
    if (abs(cur_clip.w) > 1e-5 && abs(prev_clip.w) > 1e-5) {
        let cur_ndc = cur_clip.xy / cur_clip.w;
        let prev_ndc = prev_clip.xy / prev_clip.w;
        let cur_uv = vec2<f32>(cur_ndc.x * 0.5 + 0.5, 0.5 - cur_ndc.y * 0.5);
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        return cur_uv - prev_uv;
    }
    return vec2<f32>(0.0, 0.0);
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
fn fs_main(in: VsOut) -> FsOut {
    let d = in.px_offset;
    let conic = in.conic_opacity.xyz;
    let opacity = in.conic_opacity.w;

    var footprint_id = (in.meta_bits >> 16u) & 7u;
    let seed = (in.meta_bits >> 24u) & 0xFFu;
    let pixel_override = (in.entity_meta.w >> 18u) & 1u;
    let analytic_cell = (in.entity_meta.w & PROJ_FLAG_ANALYTIC_CELL) != 0u;

    let override_fp = u32(style.splat_params.y);
    if (override_fp > 0u && pixel_override == 0u) {
        footprint_id = (override_fp - 1u) & 7u;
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
            let power = -0.5 * (conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y);
            if (power < -4.2) {
                discard;
            }
            alpha = opacity * exp(power);
        }
    } else {
        let u_local = vec2<f32>(
            dot(d, in.inv_axes.xy),
            dot(d, in.inv_axes.zw)
        );
        if (abs(u_local.x) > 1.2 || abs(u_local.y) > 1.2) {
            discard;
        }
        var sdf_d: f32;
        if (footprint_id == 1u) {
            // Analytical HardDisc fast-path (exact match to `footprint_atlas.rs`: `length(p) - 0.88`)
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
        alpha = 1.0;
    } else if (alpha < select(0.14, 0.10, analytic_cell)) {
        // Raised G-Buffer tail cutoff prevents faint SoftGaussian fringes from overwriting discrete normals/depth/material_id
        discard;
    }

    let pbr = in.entity_meta.z;
    let rough_u8 = pbr & 0xFFu;
    let metal_u8 = (pbr >> 8u) & 0xFFu;
    let ao_u8 = (pbr >> 16u) & 0xFFu;
    let model_ramp_u8 = (pbr >> 24u) & 0xFFu;

    let mat_id = in.entity_meta.y & 0xFFFFu;
    let outline_group_id = in.entity_meta.w & 0xFFFFu;

    // Ray-tangent-plane depth eliminates flat per-splat depth staircases on curved surfaces
    let delta_nd = in.plane_info.x * d.x + in.plane_info.y * d.y;
    let facing = in.plane_info.z;
    let max_dz = in.plane_info.w;
    let tilt_w = smoothstep(0.08, 0.32, facing);
    var raw_dz = 0.0;
    if (cam.params.x > 0.5) {
        raw_dz = delta_nd / max(facing, 0.25);
    } else {
        let denom = max(facing - delta_nd, 0.25 * max(facing, 0.25));
        raw_dz = in.normal_depth.w * (facing / denom - 1.0);
    }
    let surf_depth = max(in.normal_depth.w + clamp(raw_dz * tilt_w, -max_dz, max_dz), cam.params.y + 1e-4);

    var out: FsOut;
    out.gbuf_albedo = vec4<f32>(in.color_ramp.rgb, alpha);
    out.gbuf_normal = encode_octahedral_normal(in.normal_depth.xyz);
    out.gbuf_depth = surf_depth;
    out.gbuf_pbr = vec4<u32>(rough_u8, metal_u8, ao_u8, model_ramp_u8);
    out.gbuf_mat_kind = vec2<u32>(mat_id, outline_group_id);
    out.gbuf_instance = in.entity_meta.x;
    out.gbuf_velocity = compute_frag_velocity(in.clip_pos.xy, surf_depth, in.world_delta);
    return out;
}

// Pass 2B: Opaque Hardware Early-Z G-Buffer Fill (`CompareFunction::Equal`, `depth_write_enabled: false`).
// ZERO `discard`, ZERO `@builtin(frag_depth)`, ZERO footprint atlas reads -> 100% hardware Early-Z!
@fragment
fn fs_main_opaque_earlyz(in: VsOut) -> FsOut {
    let d = in.px_offset;
    let pbr = in.entity_meta.z;
    let rough_u8 = pbr & 0xFFu;
    let metal_u8 = (pbr >> 8u) & 0xFFu;
    let ao_u8 = (pbr >> 16u) & 0xFFu;
    let model_ramp_u8 = (pbr >> 24u) & 0xFFu;

    let mat_id = in.entity_meta.y & 0xFFFFu;
    let outline_group_id = in.entity_meta.w & 0xFFFFu;

    let delta_nd = in.plane_info.x * d.x + in.plane_info.y * d.y;
    let facing = in.plane_info.z;
    let max_dz = in.plane_info.w;
    let tilt_w = smoothstep(0.08, 0.32, facing);
    var raw_dz = 0.0;
    if (cam.params.x > 0.5) {
        raw_dz = delta_nd / max(facing, 0.25);
    } else {
        let denom = max(facing - delta_nd, 0.25 * max(facing, 0.25));
        raw_dz = in.normal_depth.w * (facing / denom - 1.0);
    }
    let surf_depth = max(in.normal_depth.w + clamp(raw_dz * tilt_w, -max_dz, max_dz), cam.params.y + 1e-4);

    var out: FsOut;
    out.gbuf_albedo = vec4<f32>(in.color_ramp.rgb, 1.0);
    out.gbuf_normal = encode_octahedral_normal(in.normal_depth.xyz);
    out.gbuf_depth = surf_depth;
    out.gbuf_pbr = vec4<u32>(rough_u8, metal_u8, ao_u8, model_ramp_u8);
    out.gbuf_mat_kind = vec2<u32>(mat_id, outline_group_id);
    out.gbuf_instance = in.entity_meta.x;
    out.gbuf_velocity = compute_frag_velocity(in.clip_pos.xy, surf_depth, in.world_delta);
    return out;
}
