// Prepended with `common/pbr_brdf.wgsl` + `common/hiz_trace.wgsl` + `common/ray_gaussian.wgsl`.
// Half-Resolution Compute 8-Splat Cluster-BVH Ray-Gaussian Directional Soft Shadow Tracer.
//   - Strictly <= 6/8 Storage Buffers, <= 5/16 Sampled Textures (100% WebGPU Core Limits::default() compliant).
//   - Interleaved 2x2 sub-pixel sampling across 4 frames when `history_valid == 1` (1 spp realtime).
//   - Automatic multi-spp burst: 4 spp on realtime frame 0 / disocclusion reset, 8 spp on offline single-frame shots.
//   - Optional conservative short-range Hi-Z screen-space pre-trace before 2-Level Cluster-BVH traversal.
//   - Output `out_raw_shadow` (Rgba16Float @ W/2 x H/2):
//       .r = raw visibility [0..1]
//       .g = normalized hit distance [0..1] (1.0 on miss; drives penumbra-aware À-Trous filter radius)
//       .b = linear view depth of traced full-res pixel
//       .a = foreground & traced SPP mask (0.0 = sky, 0.5 = valid foreground 0-spp culled, 1.0..8.0 = actual traced SPP)

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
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

struct SplatClusterGpu {
    aabb_min: vec3<f32>,
    max_scale: f32,
    aabb_max: vec3<f32>,
    instance_idx: u32,
    first_splat: u32,
    count_opacity_flags: u32,
    lod_error_packed: u32,
    lod_budget: f32,
    parent_sphere: vec4<f32>,
};

struct RtShadowUniform {
    sun_dir_tan: vec4<f32>,   // xyz = normalized sun_dir, w = tan_half_sun_angle
    dims: vec4<f32>,          // x = trace_w, y = trace_h, z = full_w, w = full_h
    params_a: vec4<f32>,      // x = splat_scale, y = inv_splat_scale_sq, z = shadow_normal_bias, w = max_trace_dist
    counts_flags: vec4<u32>,  // x = spp, y = frame_index, z = bvh_node_count, w = flags
    denoise_params: vec4<f32>,
    jitter_params: vec4<f32>,
    bias_params: vec4<f32>,   // x = shadow_bias (depth_bias), y = shadow_alpha_cutoff, z = 0, w = 0
};

// 6/8 Storage Buffers, 9/16 Sampled Textures, 1 Storage Texture (100% WebGPU Core Limits::default() compliant)
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> rt_u: RtShadowUniform;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;
@group(0) @binding(3) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(4) var<storage, read> sub_buckets: array<QuantizedAabb8B>;
@group(0) @binding(5) var<storage, read> sub_perm: array<u32>;
@group(0) @binding(6) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(7) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(8) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(9) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(10) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(11) var hiz_depth: texture_2d<f32>;
@group(0) @binding(12) var blue_noise: texture_2d<f32>;
@group(0) @binding(13) var out_raw_shadow: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var prev_shadow_hist: texture_2d<f32>;
@group(0) @binding(15) var prev_geom_tex: texture_2d<f32>;
@group(0) @binding(16) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(17) var gbuf_instance: texture_2d<u32>;

// 4-byte workgroup LDS bitmask for Regime B (burst/offline 4/8 spp) 8x8 tile-coherent early-out:
//   bit 0 = any active thread saw lit sample (vis > 0.02)
//   bit 1 = any active thread saw occluded sample (vis < 0.98)
//   mask == 3u => penumbra / boundary tile -> continue remaining rays; else entire 8x8 tile exits cleanly!
var<workgroup> wg_tile_occ_mask: atomic<u32>;

struct PrevShadowGuide {
    vis: f32,
    variance: f32,
    hist_len: f32,
    valid: bool,
};

fn hash_inst_f16_rt(inst_raw: u32) -> f32 {
    let id = inst_raw & 0x3FFFFFFFu;
    return f32(id & 1023u) * (1.0 / 1024.0);
}

// Reproject previous frame's half-res/full-res shadow history using the exact same velocity +
// Halton jitter compensation + Depth/Normal/InstanceID disocclusion check as `cs_rt_dir_shadow_temporal`.
fn sample_prev_shadow_guide(
    hpx: vec2<i32>,
    full_px: vec2<i32>,
    half_dims: vec2<i32>,
    full_dims: vec2<i32>,
    is_full_res: bool,
    q_off: vec2<i32>,
    cur_depth: f32,
    cur_n: vec3<f32>
) -> PrevShadowGuide {
    var best_vpx = full_px;
    if (!is_full_res) {
        var best_d = 1e30;
        let base_fpx = hpx * 2;
        for (var dy = 0; dy < 2; dy = dy + 1) {
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let cpx = clamp(base_fpx + vec2<i32>(dx, dy), vec2<i32>(0), full_dims - vec2<i32>(1));
                let cd = textureLoad(gbuf_depth, cpx, 0).r;
                if (cd < best_d) {
                    best_d = cd;
                    best_vpx = cpx;
                }
            }
        }
    }
    let vel = textureLoad(gbuf_velocity, best_vpx, 0).xy;
    let full_dims_f = vec2<f32>(full_dims);
    let cur_full_px_f = vec2<f32>(full_px) + vec2<f32>(0.5);
    let prev_full_px_f = cur_full_px_f - vel * full_dims_f - rt_u.jitter_params.xy;
    if (prev_full_px_f.x < 0.0 || prev_full_px_f.x >= full_dims_f.x ||
        prev_full_px_f.y < 0.0 || prev_full_px_f.y >= full_dims_f.y) {
        return PrevShadowGuide(0.5, 1.0, 0.0, false);
    }

    let fcoord = select(
        (prev_full_px_f - vec2<f32>(0.5) - vec2<f32>(q_off)) * 0.5,
        prev_full_px_f - vec2<f32>(0.5),
        is_full_res
    );
    let base_p = vec2<i32>(floor(fcoord));
    let frac = clamp(fcoord - vec2<f32>(base_p), vec2<f32>(0.0), vec2<f32>(1.0));
    let jitter_active = rt_u.jitter_params.z > 0.5;
    let depth_thresh = max(cur_depth * select(0.05, 0.08, jitter_active), select(0.08, 0.12, jitter_active));
    let norm_thresh = select(0.85, 0.72, jitter_active);
    let cur_inst_h = hash_inst_f16_rt(textureLoad(gbuf_instance, full_px, 0).r);

    var acc_hist = vec4<f32>(0.0);
    var acc_hw = 0.0;
    for (var dy = 0; dy < 2; dy = dy + 1) {
        let wy = select(1.0 - frac.y, frac.y, dy != 0);
        for (var dx = 0; dx < 2; dx = dx + 1) {
            let wx = select(1.0 - frac.x, frac.x, dx != 0);
            let ppx = clamp(base_p + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
            let pg = textureLoad(prev_geom_tex, ppx, 0);
            if (pg.x >= 50000.0) {
                continue;
            }
            let d_ok = abs(pg.x - cur_depth) <= depth_thresh;
            let pn = decode_octahedral_normal(pg.yz);
            let n_ok = dot(pn, cur_n) >= norm_thresh;
            let inst_ok = abs(pg.w - cur_inst_h) < (0.5 / 1024.0);
            if (d_ok && n_ok && inst_ok) {
                let bw = wx * wy;
                acc_hist = acc_hist + textureLoad(prev_shadow_hist, ppx, 0) * bw;
                acc_hw = acc_hw + bw;
            }
        }
    }

    if (acc_hw < 1e-4) {
        return PrevShadowGuide(0.5, 1.0, 0.0, false);
    }
    let hist = acc_hist / acc_hw;
    return PrevShadowGuide(clamp(hist.r, 0.0, 1.0), max(hist.g, 0.0), max(hist.b, 0.0), true);
}

// Trace sample `s` of a pixel's directional shadow cone using fixed-stride R2 low-discrepancy sampling.
fn trace_dir_shadow_sample(
    s: u32,
    frame_idx: u32,
    seq_stride: u32,
    bn: vec2<f32>,
    sun_dir: vec3<f32>,
    tan_half: f32,
    min_ray_nol: f32,
    hiz_pretrace: bool,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    ray_o: vec3<f32>,
    ray_eps: f32,
    t_min: f32,
    t_max: f32,
    depth: f32,
    full_dims: vec2<i32>,
    full_px: vec2<i32>
) -> vec2<f32> {
    let sample_idx = f32(frame_idx * seq_stride + s);
    // R2 quasi-random spatiotemporal sequence offset over tiled 64x64 blue noise
    let u1 = fract(bn.x + sample_idx * 0.7548776662);
    let u2 = fract(bn.y + sample_idx * 0.5698402910);
    var ray_d = sample_cone_dir(sun_dir, tan_half, u1, u2);
    // Prevent soft-shadow cone rays from dipping below the receiver's tangent plane at steep grazing angles
    // (`nol < tan_half`), which otherwise shoots downward into hollow/double-sided plate undersides.
    if (tan_half > 1e-5) {
        let d_nol = dot(n, ray_d);
        if (d_nol < min_ray_nol) {
            ray_d = normalize(ray_d + n * (min_ray_nol - d_nol));
        }
    }

    if (hiz_pretrace) {
        let ht = hiz_short_shadow_pretrace(ray_o, ray_d, depth, full_dims, full_px);
        if (ht > 0.0) {
            return vec2<f32>(0.0, ht);
        }
    }
    return trace_bvh_shadow_ray(world_pos, n, ray_o, ray_d, ray_eps, t_min, t_max);
}

const QUADRANT_OFFSETS = array<vec2<i32>, 4>(
    vec2<i32>(0, 0),
    vec2<i32>(1, 1),
    vec2<i32>(1, 0),
    vec2<i32>(0, 1)
);

fn reconstruct_world_pos_rt(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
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

// Conservative short-range Hi-Z screen-space pre-trace (catches close contact occlusion before BVH).
// Returns hit_t > 0.0 on confident occlusion, else -1.0.
fn hiz_short_shadow_pretrace(
    world_o: vec3<f32>,
    ray_dir: vec3<f32>,
    linear_depth: f32,
    full_dims: vec2<i32>,
    full_px: vec2<i32>
) -> f32 {
    let px_w = hiz_px_world_size(cam.viewport_focal, cam.params, linear_depth, full_dims);
    let t_start = max(px_w * 2.0, 0.035);
    let t_end = clamp(px_w * 22.0, 0.22, 0.65);
    if (t_end <= t_start) {
        return -1.0;
    }
    let o_v = cam.view * vec4<f32>(world_o, 1.0);
    let d_v = cam.view * vec4<f32>(ray_dir, 0.0);
    let o_clip = cam.proj * o_v;
    let d_clip = cam.proj * d_v;
    let o_rd = -o_v.z;
    let d_rd = -d_v.z;
    let dims_f = vec2<f32>(full_dims);
    let thickness = clamp(px_w * 3.5, 0.04, 0.16);
    let dt = (t_end - t_start) * 0.20; // 5 steps

    var t = t_start + dt * 0.5;
    for (var s = 0; s < 5; s = s + 1) {
        let p = hiz_eval_ray_proj(o_clip, d_clip, o_rd, d_rd, cam.params, t);
        if (p.w < 0.5) {
            break;
        }
        let spx = clamp(vec2<i32>(floor(p.xy * dims_f)), vec2<i32>(0), full_dims - vec2<i32>(1));
        if (abs(spx.x - full_px.x) > 1 || abs(spx.y - full_px.y) > 1) {
            let scene_d = textureLoad(hiz_depth, spx, 0).x;
            if (scene_d < 50000.0) {
                let diff = p.z - scene_d;
                if (diff >= 0.02 && diff <= thickness) {
                    return t;
                }
            }
        }
        t = t + dt;
    }
    return -1.0;
}

// Trace a single shadow ray through the 2-Level 8-Splat Cluster-BVH.
// Returns vec2(transmittance [0..1], closest_occluder_dist).
fn trace_bvh_shadow_ray(
    world_pos: vec3<f32>,
    n_world: vec3<f32>,
    ray_o: vec3<f32>,
    ray_d: vec3<f32>,
    ray_eps: f32,
    t_min: f32,
    t_max: f32
) -> vec2<f32> {
    let node_count = rt_u.counts_flags.z;
    if (node_count == 0u) {
        return vec2<f32>(1.0, t_max);
    }

    let inv_d = safe_inv_dir(ray_d);
    let root = bvh_nodes[0u];
    let root_hit = ray_aabb_slab(ray_o, inv_d, root.aabb_min, root.aabb_max, t_min, t_max);
    if (root_hit.x > root_hit.y) {
        return vec2<f32>(1.0, t_max);
    }

    let s_mult = rt_u.params_a.x;
    let inv_scale_sq = rt_u.params_a.y;
    let self_plane_eps = max(ray_eps * 0.85, 0.0025);
    let alpha_cutoff = clamp(rt_u.bias_params.y, 0.02, 0.99);
    // Conservative 4-bit quantized opacity lower bound matching `shadow_bvh_build.wgsl` (`ceil(op * 15)`).
    let min_op_q4 = u32(floor(alpha_cutoff * 15.0));
    let ray_nol = max(dot(n_world, ray_d), 0.05);
    let fp_override = (rt_u.counts_flags.w >> 8u) & 7u;
    let total_splats = arrayLength(&raw_splats);
    let inst_len = arrayLength(&instances);

    var trans = 1.0;
    var best_hit_t = t_max;

    // Register-cached local ray per instance (avoids redundant 3x3 inversions across sibling clusters!)
    var cached_inst = 0xFFFFFFFFu;
    var loc_o = ray_o;
    var loc_d = ray_d;
    var loc_inv_d = inv_d;
    var loc_p = world_pos;
    var loc_n_plane = n_world;
    var loc_inst_scale = 1.0;
    var loc_inst_op_mul = 1.0;
    var loc_valid = true;

    var stack: array<u32, 32>;
    var sp: i32 = 0;
    stack[0] = 0u;
    sp = 1;

    while (sp > 0) {
        sp = sp - 1;
        let n_idx = stack[sp];
        let node = bvh_nodes[n_idx];

        let is_leaf = (node.node_meta & 0x80000000u) != 0u;
        if (!is_leaf) {
            let left_idx = node.left_or_cluster;
            let right_idx = left_idx + 1u;
            let nl = bvh_nodes[left_idx];
            let nr = bvh_nodes[right_idx];
            let hl = ray_aabb_slab(ray_o, inv_d, nl.aabb_min, nl.aabb_max, t_min, t_max);
            let hr = ray_aabb_slab(ray_o, inv_d, nr.aabb_min, nr.aabb_max, t_min, t_max);
            let hit_l = hl.x <= hl.y;
            let hit_r = hr.x <= hr.y;

            // Near-to-far ordering pushes far child first so near child pops first (fast early-out!)
            if (hit_l && hit_r) {
                if (hl.x <= hr.x) {
                    if (sp < 30) {
                        stack[sp] = right_idx;
                        stack[sp + 1] = left_idx;
                        sp = sp + 2;
                    }
                } else {
                    if (sp < 30) {
                        stack[sp] = left_idx;
                        stack[sp + 1] = right_idx;
                        sp = sp + 2;
                    }
                }
            } else if (hit_l) {
                if (sp < 31) {
                    stack[sp] = left_idx;
                    sp = sp + 1;
                }
            } else if (hit_r) {
                if (sp < 31) {
                    stack[sp] = right_idx;
                    sp = sp + 1;
                }
            }
            continue;
        }

        // Leaf node: 256-splat cluster -> 4 coarse 64-splat macro-groups -> 32 tight 8-splat buckets
        // Honor `INSTANCE_FLAG_NO_SHADOW` (bit 11): GI-only non-shadow-casting leaves stay in shared BVH
        // for GI bounce/reflections without casting spurious shadows!
        if ((node.node_meta & BVH_LEAF_FLAG_NO_SHADOW) != 0u) {
            continue;
        }
        let cid = node.left_or_cluster;
        let cl = clusters[cid];
        let inst_idx = cl.instance_idx;
        if (inst_idx >= inst_len) {
            continue;
        }
        let is_world_live = (node.node_meta & (1u << 8u)) != 0u;

        if (is_world_live) {
            if (cached_inst != 0xFFFFFFFEu) {
                cached_inst = 0xFFFFFFFEu;
                loc_o = ray_o;
                loc_d = ray_d;
                loc_inv_d = inv_d;
                loc_p = world_pos;
                loc_n_plane = n_world;
                loc_inst_scale = 1.0;
                loc_inst_op_mul = 1.0;
                loc_valid = true;
            }
        } else if (cached_inst != inst_idx) {
            cached_inst = inst_idx;
            let inst = instances[inst_idx];
            let xf = transform_ray_to_instance_local(inst.model, ray_o, ray_d);
            loc_valid = xf.valid;
            if (loc_valid) {
                loc_o = xf.origin;
                loc_d = xf.dir;
                loc_inv_d = safe_inv_dir(loc_d);
                let xf_p = transform_ray_to_instance_local(inst.model, world_pos, ray_d);
                loc_p = xf_p.origin;
                // M^T * n_world so `(mu_local - loc_p) . loc_n_plane == (mu_world - world_pos) . n_world`
                loc_n_plane = vec3<f32>(
                    dot(inst.model[0].xyz, n_world),
                    dot(inst.model[1].xyz, n_world),
                    dot(inst.model[2].xyz, n_world)
                );
                loc_inst_scale = max(
                    length(inst.model[0].xyz),
                    max(length(inst.model[1].xyz), length(inst.model[2].xyz))
                );
                loc_inst_op_mul = select(
                    1.0,
                    clamp(inst.tint_material.w, 0.0, 1.0),
                    (inst.entity_id_flags.z & 8u) != 0u
                );
            }
        }
        if (!loc_valid || loc_inst_op_mul < alpha_cutoff) {
            continue;
        }

        let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * cl.max_scale;
        let p_min = cl.aabb_min - vec3<f32>(extra_pad);
        let p_max = cl.aabb_max + vec3<f32>(extra_pad);
        let p_ext = max(p_max - p_min, vec3<f32>(1e-4));

        // Local-space cluster AABB tight reject
        let cl_hit = ray_aabb_slab(loc_o, loc_inv_d, p_min, p_max, t_min, t_max);
        if (cl_hit.x > cl_hit.y) {
            continue;
        }

        let cl_world_scale = max(cl.max_scale * loc_inst_scale * s_mult, 1e-4);
        let cl_max_t_guard = clamp(
            max(cl_world_scale * 2.2, (3.2 * cl_world_scale) / ray_nol),
            0.04,
            16.0
        );
        let cl_max_plane_guard = max(self_plane_eps, cl_world_scale * 0.45);

        let blas_cid = resolve_cluster_blas_id(cl.count_opacity_flags, cl.lod_budget, cid);
        let bucket_base = blas_cid * SUB_CLUSTER_BUCKET_STRIDE;
        let perm_base = blas_cid * SUB_CLUSTER_PERM_WORDS;

        let anim_enabled = (rt_u.counts_flags.w & (1u << 11u)) != 0u;
        let anim_time = cam.eye_time.w;
        let is_dyn_cl = (node.node_meta & (1u << 9u)) != 0u;

        // Level 1 inside cluster: 4 macro-groups (64 splats each)
        for (var g = 0u; g < 4u; g = g + 1u) {
            let mg = sub_buckets[bucket_base + g];
            if (quantized_aabb_count(mg) == 0u || ((mg.max_yz_meta >> 20u) & 0xFu) < min_op_q4) {
                continue;
            }
            let mg_min = decode_quantized_aabb_min(mg, p_min, p_ext);
            let mg_max = decode_quantized_aabb_max(mg, p_min, p_ext);
            let mg_hit = ray_aabb_slab(loc_o, loc_inv_d, mg_min, mg_max, t_min, t_max);
            if (mg_hit.x > mg_hit.y) {
                continue;
            }

            // Level 2 inside macro-group: 8 tight 8-splat leaf buckets
            let b0 = g * 8u;
            for (var lb = 0u; lb < 8u; lb = lb + 1u) {
                let b_idx = b0 + lb;
                let qb = sub_buckets[bucket_base + 4u + b_idx];
                let b_cnt = quantized_aabb_count(qb);
                if (b_cnt == 0u || ((qb.max_yz_meta >> 20u) & 0xFu) < min_op_q4) {
                    continue;
                }
                let b_min = decode_quantized_aabb_min(qb, p_min, p_ext);
                let b_max = decode_quantized_aabb_max(qb, p_min, p_ext);
                let b_hit = ray_aabb_slab(loc_o, loc_inv_d, b_min, b_max, t_min, t_max);
                if (b_hit.x > b_hit.y) {
                    continue;
                }

                // Unpack 8 Morton-sorted local splat indices from 2 u32 words
                let pw0 = sub_perm[perm_base + b_idx * 2u + 0u];
                let pw1 = sub_perm[perm_base + b_idx * 2u + 1u];
                let b_flags = (qb.max_yz_meta >> 24u) & 0xFFu;
                let all_disc = (b_flags & 1u) != 0u;
                let any_disc = (b_flags & 2u) != 0u;

                for (var s = 0u; s < b_cnt; s = s + 1u) {
                    let word = select(pw0, pw1, s >= 4u);
                    let shift = (s & 3u) * 8u;
                    let local_id = (word >> shift) & 0xFFu;
                    if (local_id == 0xFFu) {
                        continue;
                    }
                    let s_idx = cl.first_splat + local_id;
                    if (s_idx >= total_splats) {
                        continue;
                    }
                    let sp_g = raw_splats[s_idx];
                    var mu = sp_g.pos_density.xyz;
                    if (anim_enabled && is_dyn_cl) {
                        let anim_mode = (bitcast<u32>(sp_g.anim_extra.w) >> 24u) & 0xFFu;
                        if (anim_mode != 0u && anim_mode < 64u) {
                            if (is_world_live) {
                                mu = evaluate_splat_animation(mu, sp_g.anim_extra, anim_mode, anim_time);
                            } else {
                                let inst_a = instances[inst_idx];
                                let w_base = (inst_a.model * vec4<f32>(mu, 1.0)).xyz;
                                let w_anim = evaluate_splat_animation(w_base, sp_g.anim_extra, anim_mode, anim_time);
                                mu = transform_ray_to_instance_local(inst_a.model, w_anim, vec3<f32>(0.0)).origin;
                            }
                        }
                    }

                    var is_disc = all_disc;
                    if (!all_disc && any_disc) {
                        let meta_bits = bitcast<u32>(sp_g.cov1_kind.w);
                        let fp_u = select((meta_bits >> 16u) & 7u, (fp_override - 1u) & 7u, fp_override > 0u);
                        is_disc = fp_u == 1u;
                    }

                    let sp_opacity = clamp(sp_g.pos_density.w * loc_inst_op_mul, 0.0, 1.0);
                    if (sp_opacity < alpha_cutoff) {
                        continue;
                    }

                    let hit = intersect_gaussian_adjugate(
                        loc_o,
                        loc_d,
                        mu,
                        sp_g.cov0_color.xyz,
                        sp_g.cov1_kind.xyz,
                        sp_opacity,
                        inv_scale_sq,
                        is_disc,
                        t_min,
                        t_max
                    );
                    if (hit.alpha >= alpha_cutoff) {
                        // Fast early-skip for distant / elevated occluders: only evaluate the covariance
                        // normal self-hit guard when hit.t and plane_h can actually fall inside the guard zone.
                        if (hit.t < cl_max_t_guard) {
                            let plane_h = dot(mu - loc_p, loc_n_plane);
                            if (plane_h <= cl_max_plane_guard) {
                                // World-scale & grazing-angle adaptive receiver-plane self-hit guard:
                                // `sigma_n^2 = n_world^T (M Sigma_local M^T) n_world = loc_n_plane^T Sigma_local loc_n_plane`
                                // Distinguish coplanar flat receiver splats from perpendicular walls/curbs so
                                // coarse flat planes (res 0.4..0.85 m) stay moire-free at grazing angles WITHOUT
                                // erasing low vertical wall/curb contact shadows!
                                let c0 = sp_g.cov0_color.xyz;
                                let c1 = sp_g.cov1_kind.xyz;
                                let sn_vec = vec3<f32>(
                                    c0.x * loc_n_plane.x + c0.y * loc_n_plane.y + c0.z * loc_n_plane.z,
                                    c0.y * loc_n_plane.x + c1.x * loc_n_plane.y + c1.y * loc_n_plane.z,
                                    c0.z * loc_n_plane.x + c1.y * loc_n_plane.y + c1.z * loc_n_plane.z
                                );
                                let splat_sigma_n = sqrt(max(dot(loc_n_plane, sn_vec), 0.0)) * s_mult;
                                let splat_world_r = max(
                                    sqrt(max(max(c0.x, c1.x), c1.z)) * loc_inst_scale * s_mult,
                                    1e-4
                                );
                                let eff_scale = max(splat_world_r, cl_world_scale * 0.5);
                                let is_coplanar = splat_sigma_n < splat_world_r * 0.65;
                                let self_plane_guard = select(
                                    self_plane_eps,
                                    max(self_plane_eps, min(2.2 * splat_sigma_n + 0.18 * eff_scale, eff_scale * 0.45)),
                                    is_coplanar
                                );
                                let self_t_guard = select(
                                    clamp(eff_scale * 1.8, 0.04, 1.5),
                                    clamp(
                                        max(
                                            eff_scale * 1.6,
                                            (2.8 * splat_sigma_n + 0.35 * eff_scale) / ray_nol
                                        ),
                                        0.04,
                                        16.0
                                    ),
                                    is_coplanar
                                );
                                if (hit.t < self_t_guard && plane_h <= self_plane_guard) {
                                    continue;
                                }
                            }
                        }
                        trans = trans * (1.0 - hit.alpha);
                        best_hit_t = min(best_hit_t, hit.t);
                        if (trans < 0.02) {
                            return vec2<f32>(0.0, best_hit_t);
                        }
                    }
                }
            }
        }
    }

    return vec2<f32>(clamp(trans, 0.0, 1.0), best_hit_t);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_dir_shadow_trace(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32
) {
    let half_dims = vec2<i32>(i32(rt_u.dims.x), i32(rt_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    let in_bounds = (hpx.x < half_dims.x && hpx.y < half_dims.y);

    let full_dims = vec2<i32>(i32(rt_u.dims.z), i32(rt_u.dims.w));
    let is_full_res = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let flags = rt_u.counts_flags.w;
    let shadows_on = (flags & 1u) != 0u;
    let history_valid = (flags & 2u) != 0u;
    let hiz_pretrace = (flags & 4u) != 0u;
    let is_crisp = (flags & 8u) != 0u;
    let shadows_dynamic = (flags & (1u << 12u)) != 0u;
    let adaptive_on = (flags & (1u << 13u)) != 0u;
    let max_adaptive_spp = clamp((flags >> 14u) & 0xFu, 1u, 16u);

    let is_hard_shadow = is_crisp || rt_u.sun_dir_tan.w <= 1e-5;
    let tan_half = select(rt_u.sun_dir_tan.w, 0.0, is_hard_shadow);
    let base_spp = select(clamp(rt_u.counts_flags.x, 1u, 16u), 1u, is_hard_shadow);

    // Uniform dispatch-wide mode flags (100% uniform control flow for `workgroupBarrier()`)
    let use_tile_early_out = adaptive_on && (!history_valid) && (!is_hard_shadow) && (base_spp >= 4u);
    let use_hist_boost = adaptive_on && history_valid && (!is_hard_shadow) && (max_adaptive_spp > base_spp);
    let seq_stride = max(base_spp, select(base_spp, max_adaptive_spp, use_hist_boost));

    if (use_tile_early_out) {
        if (lid == 0u) {
            atomicStore(&wg_tile_occ_mask, 0u);
        }
        workgroupBarrier();
    }

    // Native 1x full-res at low virtual resolutions / Crisp; fixed (0,0) quadrant at high-res half-res
    let quad_phase = select(0u, (flags >> 4u) & 3u, history_valid);
    let q_off = QUADRANT_OFFSETS[quad_phase];
    let full_px = select(
        clamp(hpx * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1)),
        clamp(hpx, vec2<i32>(0), full_dims - vec2<i32>(1)),
        is_full_res
    );

    var is_active = false;
    var depth = 61440.0;
    var n = vec3<f32>(0.0, 1.0, 0.0);
    var sun_dir = normalize(rt_u.sun_dir_tan.xyz);
    var world_pos = vec3<f32>(0.0);
    var ray_eps = 0.002;
    var ray_o = vec3<f32>(0.0);
    var t_min = 0.002;
    var t_max = max(rt_u.params_a.w, 8.0);
    var min_ray_nol = 0.015;
    var bn = vec2<f32>(0.0);
    let frame_idx = rt_u.counts_flags.y & 1023u;

    if (in_bounds) {
        let alb_a = textureLoad(gbuf_albedo, full_px, 0);
        depth = textureLoad(gbuf_depth, full_px, 0).r;
        if (alb_a.a < 0.08 || depth >= 50000.0) {
            textureStore(out_raw_shadow, hpx, vec4<f32>(1.0, 1.0, 61440.0, 0.0));
        } else if (!shadows_on || rt_u.counts_flags.z == 0u) {
            textureStore(out_raw_shadow, hpx, vec4<f32>(1.0, 1.0, depth, 0.5));
        } else {
            n = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
            let nol = dot(n, sun_dir);
            if (nol <= 0.0) {
                // Back-facing surface: guaranteed in shadow, skip BVH traversal completely (0 spp)!
                textureStore(out_raw_shadow, hpx, vec4<f32>(0.0, 0.0, depth, 0.5));
            } else {
                is_active = true;
                let px_uv = (vec2<f32>(full_px) + vec2<f32>(0.5)) / vec2<f32>(full_dims);
                world_pos = reconstruct_world_pos_rt(px_uv, depth);
                let normal_bias = max(rt_u.params_a.z, 0.0);
                let depth_bias = max(rt_u.bias_params.x, 0.0);
                let grazing_boost = clamp(0.22 / max(nol, 0.12), 0.22, 1.85);
                ray_eps = max(normal_bias * grazing_boost, 0.002);
                ray_o = world_pos + n * ray_eps;
                t_min = max(depth_bias * clamp(1.0 / max(nol, 0.15), 1.0, 6.67), 0.002);
                bn = textureLoad(blue_noise, hpx & vec2<i32>(63), 0).rg;
                min_ray_nol = min(nol * 0.5, 0.015);
            }
        }
    }

    var vis_sum = 0.0;
    var hit_dist_sum = 0.0;
    var hit_count = 0.0;
    var traced_spp = 0u;

    if (use_tile_early_out) {
        // Regime B (Burst / Offline 4 or 8 spp): Phase 1 fires 2 stratified probe rays per active pixel.
        let probe_spp = 2u;
        if (is_active) {
            for (var s = 0u; s < probe_spp; s = s + 1u) {
                let res = trace_dir_shadow_sample(
                    s, frame_idx, seq_stride, bn, sun_dir, tan_half, min_ray_nol, hiz_pretrace,
                    world_pos, n, ray_o, ray_eps, t_min, t_max, depth, full_dims, full_px
                );
                vis_sum = vis_sum + res.x;
                if (res.x < 0.98) {
                    hit_dist_sum = hit_dist_sum + res.y;
                    hit_count = hit_count + 1.0;
                }
                if (res.x > 0.02) {
                    atomicOr(&wg_tile_occ_mask, 1u);
                }
                if (res.x < 0.98) {
                    atomicOr(&wg_tile_occ_mask, 2u);
                }
            }
            traced_spp = probe_spp;
        }

        // Uniform workgroup consensus: all 64 threads agree before Phase 2 (zero warp divergence!)
        workgroupBarrier();
        let tile_mixed = (atomicLoad(&wg_tile_occ_mask) == 3u);

        if (is_active && tile_mixed) {
            for (var s = probe_spp; s < base_spp; s = s + 1u) {
                let res = trace_dir_shadow_sample(
                    s, frame_idx, seq_stride, bn, sun_dir, tan_half, min_ray_nol, hiz_pretrace,
                    world_pos, n, ray_o, ray_eps, t_min, t_max, depth, full_dims, full_px
                );
                vis_sum = vis_sum + res.x;
                if (res.x < 0.98) {
                    hit_dist_sum = hit_dist_sum + res.y;
                    hit_count = hit_count + 1.0;
                }
            }
            traced_spp = base_spp;
        }
    } else if (use_hist_boost) {
        // Regime A (Realtime temporal history valid): 1 spp floor + history-variance & ray-0 conflict boost.
        if (is_active) {
            let guide = sample_prev_shadow_guide(
                hpx, full_px, half_dims, full_dims, is_full_res, q_off, depth, n
            );
            let r0 = trace_dir_shadow_sample(
                0u, frame_idx, seq_stride, bn, sun_dir, tan_half, min_ray_nol, hiz_pretrace,
                world_pos, n, ray_o, ray_eps, t_min, t_max, depth, full_dims, full_px
            );
            vis_sum = r0.x;
            if (r0.x < 0.98) {
                hit_dist_sum = r0.y;
                hit_count = 1.0;
            }

            // Decide adaptive SPP:
            // - Converged pure lit or pure umbra agreeing with Ray 0 stays at 1 spp.
            // - Moderate / converging penumbra boosts to 2 spp.
            // - Disocclusion, high variance, dynamic penumbra, or Ray 0 disagreeing with history
            //   (zero-frame-latency moving shadow edge detection!) boosts up to `max_adaptive_spp` (4 spp).
            let ray0_conflict = guide.valid && (abs(r0.x - guide.vis) > 0.35);
            let disocc_or_young = (!guide.valid) || (guide.hist_len < 2.0);
            let high_var_or_dyn_pen = (guide.variance > 0.035)
                || (shadows_dynamic && guide.vis > 0.03 && guide.vis < 0.97);
            let mid_pen = (guide.variance > 0.006)
                || (guide.vis > 0.02 && guide.vis < 0.98 && guide.hist_len < 24.0);

            var target_spp = base_spp;
            if (disocc_or_young || ray0_conflict || high_var_or_dyn_pen) {
                target_spp = max_adaptive_spp;
            } else if (mid_pen) {
                target_spp = min(max_adaptive_spp, max(base_spp, 2u));
            }

            for (var s = 1u; s < target_spp; s = s + 1u) {
                let res = trace_dir_shadow_sample(
                    s, frame_idx, seq_stride, bn, sun_dir, tan_half, min_ray_nol, hiz_pretrace,
                    world_pos, n, ray_o, ray_eps, t_min, t_max, depth, full_dims, full_px
                );
                vis_sum = vis_sum + res.x;
                if (res.x < 0.98) {
                    hit_dist_sum = hit_dist_sum + res.y;
                    hit_count = hit_count + 1.0;
                }
            }
            traced_spp = target_spp;
        }
    } else if (is_active) {
        // Non-adaptive / Deterministic hard shadow path: fixed `base_spp` rays.
        for (var s = 0u; s < base_spp; s = s + 1u) {
            let res = trace_dir_shadow_sample(
                s, frame_idx, seq_stride, bn, sun_dir, tan_half, min_ray_nol, hiz_pretrace,
                world_pos, n, ray_o, ray_eps, t_min, t_max, depth, full_dims, full_px
            );
            vis_sum = vis_sum + res.x;
            if (res.x < 0.98) {
                hit_dist_sum = hit_dist_sum + res.y;
                hit_count = hit_count + 1.0;
            }
        }
        traced_spp = base_spp;
    }

    if (is_active) {
        let avg_vis = vis_sum / f32(max(traced_spp, 1u));
        let avg_hit_d = select(t_max, hit_dist_sum / max(hit_count, 1.0), hit_count > 0.5);
        let norm_hit_d = clamp(avg_hit_d / t_max, 0.0, 1.0);
        textureStore(out_raw_shadow, hpx, vec4<f32>(avg_vis, norm_hit_d, depth, f32(traced_spp)));
    }
}
