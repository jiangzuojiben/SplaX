// Prepended with `common/pbr_brdf.wgsl` + `common/splat_anim.wgsl` + `common/splat_2dgs.wgsl`.
// P1 Pass 2: Zero-Overdraw Fullscreen 7-MRT G-Buffer Resolve (exact 32B/sample) with optional GStex PBR Atlas Sampling.
// - Reads `vis_splat_id.x` (projected ID) once per screen pixel -> ZERO overdraw on heavy G-Buffer writes & GStex texture fetches.
// - Evaluates exact analytical ray-plane UV screen derivatives (`dUV/dx`, `dUV/dy`) for quad-boundary-artifact-free `textureSampleGrad`!
// - Strictly 7/8 Storage Buffers, 4/16 Sampled Textures (100% WebGPU Core Limits::default() compliant).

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

struct TemporalUniform {
    prev_unjittered_vp: mat4x4<f32>,
    cur_unjittered_vp: mat4x4<f32>,
    jitter_params: vec4<f32>,
    flags: vec4<u32>,
};

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>,
    tint_material: vec4<f32>,
};

struct SplatGstexUvGpu {
    uv_du: vec4<f32>,   // [u0, v0, du_db1, dv_db1]
    dv_meta: vec4<f32>, // [du_db2, dv_db2, bits(atlas_layer), bits((flags << 16) | nscale_q16)]
};

struct GstexInstanceMetaGpu {
    uv_offset: u32,
    splat_count: u32,
    base_splat: u32,
    layer_flags: u32,   // low 16 = layer_offset, bit 16 = active
};

// 3 Uniforms + 7/8 Storage Buffers + 4/16 Sampled Textures + 1 Sampler
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> temporal: TemporalUniform;
@group(0) @binding(3) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(4) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(5) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(6) var<storage, read> prev_instances: array<GpuInstance>;
@group(0) @binding(7) var<storage, read> splat_motion_delta: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> gstex_uv: array<SplatGstexUvGpu>;
@group(0) @binding(9) var<storage, read> gstex_inst_meta: array<GstexInstanceMetaGpu>;
@group(0) @binding(10) var vis_splat_id: texture_2d<u32>;
@group(0) @binding(11) var gstex_albedo_arr: texture_2d_array<f32>;
@group(0) @binding(12) var gstex_normal_arr: texture_2d_array<f32>;
@group(0) @binding(13) var gstex_orm_arr: texture_2d_array<f32>;
@group(0) @binding(14) var gstex_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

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
const INSTANCE_FLAG_HAS_GSTEX: u32 = 1u << 10u;
const INSTANCE_FLAG_TINT_OVERRIDE: u32 = 1u << 3u;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn compute_resolve_velocity(
    clip_xy: vec2<f32>,
    surf_depth: f32,
    splat_idx: u32,
    inst_idx: u32,
    p: ProjectedSplat,
    s_raw: SplatGpu,
    inst_cur: GpuInstance,
) -> vec2<f32> {
    if (temporal.flags.x == 0u) {
        return vec2<f32>(0.0, 0.0);
    }
    var world_delta = vec3<f32>(0.0, 0.0, 0.0);
    let has_anim = (p.entity_meta.w & PROJ_FLAG_HAS_SPLAT_ANIM) != 0u;
    let is_world_live = (p.entity_meta.w & PROJ_FLAG_WORLD_LIVE) != 0u;
    let inst_len = min(arrayLength(&instances), arrayLength(&prev_instances));
    if (inst_idx < inst_len) {
        var inst_moved = false;
        var inst_prev: GpuInstance;
        if (!is_world_live) {
            inst_prev = prev_instances[inst_idx];
            inst_moved = any(inst_cur.model[0] != inst_prev.model[0])
                || any(inst_cur.model[1] != inst_prev.model[1])
                || any(inst_cur.model[2] != inst_prev.model[2])
                || any(inst_cur.model[3] != inst_prev.model[3]);
        }
        let motion_len = arrayLength(&splat_motion_delta);
        let extra_delta = select(
            vec3<f32>(0.0),
            splat_motion_delta[splat_idx].xyz,
            motion_len > 1u && splat_idx < motion_len,
        );
        if (inst_moved || has_anim) {
            var cur_wp = s_raw.pos_density.xyz;
            var prev_wp = cur_wp;
            if (!is_world_live) {
                cur_wp = (inst_cur.model * vec4<f32>(cur_wp, 1.0)).xyz;
                prev_wp = (inst_prev.model * vec4<f32>(prev_wp, 1.0)).xyz;
            }
            // Add per-splat deformation delta BEFORE procedural splat animation so rotational
            // modes (`common/splat_anim.wgsl` case 4u OrbitY) rotate the true previous world pos!
            prev_wp = prev_wp + extra_delta;
            if (has_anim) {
                let anim_mode = (bitcast<u32>(s_raw.anim_extra.w) >> 24u) & 0xFFu;
                cur_wp = evaluate_splat_animation(cur_wp, s_raw.anim_extra, anim_mode, cam.eye_time.w);
                prev_wp = evaluate_splat_animation(prev_wp, s_raw.anim_extra, anim_mode, bitcast<f32>(temporal.flags.w));
            }
            world_delta = prev_wp - cur_wp;
        } else {
            world_delta = extra_delta;
        }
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

@fragment
fn fs_main(in: VsOut) -> FsOut {
    var out: FsOut;
    let dims = vec2<i32>(textureDimensions(vis_splat_id));
    let px = clamp(vec2<i32>(floor(in.pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    let vis_id = textureLoad(vis_splat_id, px, 0).r;

    if (vis_id == 0u) {
        out.gbuf_albedo = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        out.gbuf_normal = vec2<f32>(0.0, 0.0);
        out.gbuf_depth = 61440.0;
        out.gbuf_pbr = vec4<u32>(0u, 0u, 0u, 0u);
        out.gbuf_mat_kind = vec2<u32>(0u, 0u);
        out.gbuf_instance = 0u;
        out.gbuf_velocity = vec2<f32>(0.0, 0.0);
        return out;
    }

    let proj_idx = min(vis_id - 1u, arrayLength(&projected) - 1u);
    let p = projected[proj_idx];
    let splat_idx = min(bitcast<u32>(p.color_ramp.w), arrayLength(&raw_splats) - 1u);
    let s = raw_splats[splat_idx];
    let inst_raw = p.entity_meta.x & 0x3FFFFFFFu;
    let inst_idx = select(0u, inst_raw - 1u, inst_raw > 0u);
    let inst = instances[min(inst_idx, arrayLength(&instances) - 1u)];
    let inst_flags = inst.entity_id_flags.z;
    let anim_on = (style.counts_debug.w & 1u) != 0u;

    let frame = build_splat_disk_frame(
        s.pos_density.xyz,
        s.cov0_color.xyz,
        s.cov1_kind.xyz,
        s.anim_extra,
        inst.model,
        inst_flags,
        style.splat_params.x,
        anim_on,
        cam.eye_time.w
    );
    let pixel_c = vec2<f32>(px) + vec2<f32>(0.5);
    let hit = intersect_ray_splat_disk(
        frame,
        pixel_c,
        p.center_depth_radius.z,
        cam.view,
        cam.proj,
        cam.eye_time.xyz,
        cam.viewport_focal,
        cam.params
    );
    let surf_depth = select(p.center_depth_radius.z, hit.depth, hit.valid);

    var albedo = p.color_ramp.rgb;
    var world_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(p.normal_meta.xyz), dot(p.normal_meta.xyz, p.normal_meta.xyz) > 1e-6);

    let pbr = p.entity_meta.z;
    var rough_u8 = pbr & 0xFFu;
    var metal_u8 = (pbr >> 8u) & 0xFFu;
    var ao_u8 = (pbr >> 16u) & 0xFFu;
    let model_ramp_u8 = (pbr >> 24u) & 0xFFu;

    // P1: GStex per-pixel PBR texture atlas sampling with analytical ray-plane UV screen gradients!
    if ((inst_flags & INSTANCE_FLAG_HAS_GSTEX) != 0u && hit.valid && inst_idx < arrayLength(&gstex_inst_meta)) {
        let gm = gstex_inst_meta[inst_idx];
        if ((gm.layer_flags & 0x10000u) != 0u && splat_idx >= gm.base_splat) {
            let local_idx = splat_idx - gm.base_splat;
            if (local_idx < gm.splat_count) {
                let uv_idx = gm.uv_offset + local_idx;
                if (uv_idx < arrayLength(&gstex_uv)) {
                    let guv = gstex_uv[uv_idx];
                    let packed_meta = bitcast<u32>(guv.dv_meta.w);
                    let gflags = packed_meta >> 16u;
                    if (gflags != 0u) {
                        let uv0 = guv.uv_du.xy;
                        let duv1 = guv.uv_du.zw;
                        let duv2 = guv.dv_meta.xy;
                        let uv_c = uv0 + duv1 * hit.lx + duv2 * hit.ly;

                        // Analytical pixel differentials: ZERO quad-boundary mip artifacts across splat IDs!
                        let hit_x = intersect_ray_splat_disk(
                            frame,
                            pixel_c + vec2<f32>(1.0, 0.0),
                            p.center_depth_radius.z,
                            cam.view,
                            cam.proj,
                            cam.eye_time.xyz,
                            cam.viewport_focal,
                            cam.params
                        );
                        let hit_y = intersect_ray_splat_disk(
                            frame,
                            pixel_c + vec2<f32>(0.0, 1.0),
                            p.center_depth_radius.z,
                            cam.view,
                            cam.proj,
                            cam.eye_time.xyz,
                            cam.viewport_focal,
                            cam.params
                        );
                        var duv_dx = vec2<f32>(0.0, 0.0);
                        var duv_dy = vec2<f32>(0.0, 0.0);
                        if (hit_x.valid) {
                            duv_dx = duv1 * (hit_x.lx - hit.lx) + duv2 * (hit_x.ly - hit.ly);
                        }
                        if (hit_y.valid) {
                            duv_dy = duv1 * (hit_y.lx - hit.lx) + duv2 * (hit_y.ly - hit.ly);
                        }
                        // Guard extreme grazing derivatives so textureSampleGrad stays crisp & bounded
                        duv_dx = clamp(duv_dx, vec2<f32>(-0.25), vec2<f32>(0.25));
                        duv_dy = clamp(duv_dy, vec2<f32>(-0.25), vec2<f32>(0.25));

                        let layer_base = gm.layer_flags & 0xFFFFu;
                        let layer_local = bitcast<u32>(guv.dv_meta.z);
                        let layer = i32(layer_base + layer_local);

                        if ((gflags & 1u) != 0u) {
                            let tex_alb = textureSampleGrad(gstex_albedo_arr, gstex_sampler, uv_c, layer, duv_dx, duv_dy);
                            var col = tex_alb.rgb;
                            if ((inst_flags & INSTANCE_FLAG_TINT_OVERRIDE) != 0u) {
                                col = col * inst.tint_material.rgb;
                            }
                            albedo = col;
                        }
                        if ((gflags & 2u) != 0u) {
                            let ns = textureSampleGrad(gstex_normal_arr, gstex_sampler, uv_c, layer, duv_dx, duv_dy);
                            let nscale = f32(packed_meta & 0xFFFFu) * (4.0 / 65535.0);
                            let jdet = duv1.x * duv2.y - duv2.x * duv1.y;
                            if (abs(jdet) > 1e-8 && nscale > 1e-4) {
                                let inv_det = 1.0 / jdet;
                                let t_raw = (frame.t1_w * duv2.y - frame.t2_w * duv1.y) * inv_det;
                                let b_raw = (-frame.t1_w * duv2.x + frame.t2_w * duv1.x) * inv_det;
                                let t_ortho = t_raw - frame.n_w * dot(t_raw, frame.n_w);
                                let b_ortho = b_raw - frame.n_w * dot(b_raw, frame.n_w);
                                if (dot(t_ortho, t_ortho) > 1e-10 && dot(b_ortho, b_ortho) > 1e-10) {
                                    let tw = normalize(t_ortho);
                                    let bw = normalize(b_ortho);
                                    let nx = (ns.x * 2.0 - 1.0) * nscale;
                                    let ny = (ns.y * 2.0 - 1.0) * nscale;
                                    let is_bc5_rg = ns.z < 0.10 || (ns.z > 0.985 && (nx * nx + ny * ny) > 0.04);
                                    let nz = select(
                                        max(ns.z * 2.0 - 1.0, 0.05),
                                        max(sqrt(max(1.0 - nx * nx - ny * ny, 0.0)), 0.05),
                                        is_bc5_rg
                                    );
                                    let ts = normalize(vec3<f32>(nx, ny, nz));
                                    var pert = normalize(tw * ts.x + bw * ts.y + frame.n_w * ts.z);
                                    let nd = dot(pert, frame.n_w);
                                    if (nd < 0.25) {
                                        let tang_raw = pert - frame.n_w * nd;
                                        if (dot(tang_raw, tang_raw) > 1e-8) {
                                            pert = normalize(frame.n_w * 0.25 + normalize(tang_raw) * 0.9682458);
                                        } else {
                                            pert = frame.n_w;
                                        }
                                    }
                                    world_n = pert;
                                }
                            }
                        }
                        if ((gflags & 4u) != 0u) {
                            let orm = textureSampleGrad(gstex_orm_arr, gstex_sampler, uv_c, layer, duv_dx, duv_dy);
                            rough_u8 = u32(round(clamp(orm.r, 0.04, 1.0) * 255.0)) & 0xFFu;
                            metal_u8 = u32(round(clamp(orm.g, 0.0, 1.0) * 255.0)) & 0xFFu;
                            ao_u8 = u32(round(clamp(orm.b, 0.05, 1.0) * 255.0)) & 0xFFu;
                        }
                    }
                }
            }
        }
    }

    let mat_id = p.entity_meta.y & 0xFFFFu;
    var outline_group_id = p.entity_meta.w & 0xFFFFu;
    let dbg_mode = style.counts_debug.z;
    if (dbg_mode == 48u || dbg_mode == 49u) {
        let lod_dbg_byte = (p.entity_meta.w >> 24u) & 0xFFu;
        outline_group_id = lod_dbg_byte | ((inst_idx & 0xFFu) << 8u);
    }

    out.gbuf_albedo = vec4<f32>(albedo, 1.0);
    // Shading only. The geometric normal is carried independently by visibility.y.
    out.gbuf_normal = encode_octahedral_normal(world_n);
    out.gbuf_depth = surf_depth;
    out.gbuf_pbr = vec4<u32>(rough_u8, metal_u8, ao_u8, model_ramp_u8);
    out.gbuf_mat_kind = vec2<u32>(mat_id, outline_group_id);
    out.gbuf_instance = p.entity_meta.x;
    out.gbuf_velocity = compute_resolve_velocity(pixel_c, surf_depth, splat_idx, inst_idx, p, s, inst);
    return out;
}
