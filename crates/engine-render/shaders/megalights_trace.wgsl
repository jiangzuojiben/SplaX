// Prepended with `common/pbr_brdf.wgsl` + `common/ray_gaussian.wgsl`.
// UE5 MegaLights Pass 2: Unified Finite-Distance 8-Splat Sub-Cluster BVH Ray-Gaussian Visibility Tracer.
// - Reuses the EXACT same 8-Splat Cluster-BVH (`bvh_nodes`, `clusters`, `sub_buckets`, `sub_perm`) as Phase 1!
// - Traces ALL Punctual (Point/Spot) AND Area (Rect/Disk/Tube) light samples in a single unified pass.
// - Strictly 7/8 Storage Buffers, 2/16 Sampled Textures (100% WebGPU Core Limits::default() compliant!).
// - Zero `local_shadow_atlas`, zero depth bias light leaks, exact soft penumbras from emitter area!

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

struct MegaLightsUniform {
    dims: vec4<f32>,
    params_a: vec4<f32>,
    counts_flags: vec4<u32>,
    denoise_params: vec4<f32>,
    jitter_params: vec4<f32>,
};

struct LightSampleGpu {
    packed_meta: u32,
    ris_weight: f32,
    ray_dist: f32,
    hit_dist: f32,
    sample_pos: vec3<f32>,
    sample_uv_packed: u32,
};

// EXACT 7/8 Storage Buffers, 2/16 Sampled Textures
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> ml_u: MegaLightsUniform;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;
@group(0) @binding(3) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(4) var<storage, read> sub_buckets: array<QuantizedAabb8B>;
@group(0) @binding(5) var<storage, read> sub_perm: array<u32>;
@group(0) @binding(6) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(7) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(8) var<storage, read_write> light_samples: array<LightSampleGpu>;
@group(0) @binding(9) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(10) var gbuf_normal: texture_2d<f32>;

const ML_QUADRANT_OFFSETS = array<vec2<i32>, 4>(
    vec2<i32>(0, 0),
    vec2<i32>(1, 1),
    vec2<i32>(1, 0),
    vec2<i32>(0, 1)
);

fn ml_reconstruct_world_trace(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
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

// Finite-distance 2-level Cluster-BVH + 8-splat bucket ray-Gaussian transmittance trace.
// Returns vec2(transmittance [0..1], closest_hit_t).
fn trace_bvh_local_shadow_ray(
    world_pos: vec3<f32>,
    n_world: vec3<f32>,
    ray_o: vec3<f32>,
    ray_d: vec3<f32>,
    t_min: f32,
    t_max: f32
) -> vec2<f32> {
    let node_count = ml_u.counts_flags.z;
    if (node_count == 0u || t_max <= t_min) {
        return vec2<f32>(1.0, t_max);
    }

    let inv_d = safe_inv_dir(ray_d);
    let root = bvh_nodes[0u];
    let root_hit = ray_aabb_slab(ray_o, inv_d, root.aabb_min, root.aabb_max, t_min, t_max);
    if (root_hit.x > root_hit.y) {
        return vec2<f32>(1.0, t_max);
    }

    let s_mult = ml_u.params_a.x;
    let inv_scale_sq = ml_u.params_a.y;
    let self_plane_eps = max(ml_u.params_a.z * 0.85, 0.0025);
    let fp_override = (ml_u.counts_flags.w >> 8u) & 7u;
    let total_splats = arrayLength(&raw_splats);
    let inst_len = arrayLength(&instances);

    var trans = 1.0;
    var best_hit_t = t_max;

    var cached_inst = 0xFFFFFFFFu;
    var loc_o = ray_o;
    var loc_d = ray_d;
    var loc_inv_d = inv_d;
    var loc_p = world_pos;
    var loc_n_plane = n_world;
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
                loc_n_plane = vec3<f32>(
                    dot(inst.model[0].xyz, n_world),
                    dot(inst.model[1].xyz, n_world),
                    dot(inst.model[2].xyz, n_world)
                );
            }
        }
        if (!loc_valid) {
            continue;
        }

        let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * cl.max_scale;
        let p_min = cl.aabb_min - vec3<f32>(extra_pad);
        let p_max = cl.aabb_max + vec3<f32>(extra_pad);
        let p_ext = max(p_max - p_min, vec3<f32>(1e-4));

        let cl_hit = ray_aabb_slab(loc_o, loc_inv_d, p_min, p_max, t_min, t_max);
        if (cl_hit.x > cl_hit.y) {
            continue;
        }

        let blas_cid = resolve_cluster_blas_id(cl.count_opacity_flags, cl.lod_budget, cid);
        let bucket_base = blas_cid * SUB_CLUSTER_BUCKET_STRIDE;
        let perm_base = blas_cid * SUB_CLUSTER_PERM_WORDS;
        let anim_enabled = (ml_u.counts_flags.w & (1u << 11u)) != 0u;
        let anim_time = cam.eye_time.w;
        let is_dyn_cl = (node.node_meta & (1u << 9u)) != 0u;

        for (var g = 0u; g < 4u; g = g + 1u) {
            let mg = sub_buckets[bucket_base + g];
            if (quantized_aabb_count(mg) == 0u) {
                continue;
            }
            let mg_min = decode_quantized_aabb_min(mg, p_min, p_ext);
            let mg_max = decode_quantized_aabb_max(mg, p_min, p_ext);
            let mg_hit = ray_aabb_slab(loc_o, loc_inv_d, mg_min, mg_max, t_min, t_max);
            if (mg_hit.x > mg_hit.y) {
                continue;
            }

            let b0 = g * 8u;
            for (var lb = 0u; lb < 8u; lb = lb + 1u) {
                let b_idx = b0 + lb;
                let qb = sub_buckets[bucket_base + 4u + b_idx];
                let b_cnt = quantized_aabb_count(qb);
                if (b_cnt == 0u) {
                    continue;
                }
                let b_min = decode_quantized_aabb_min(qb, p_min, p_ext);
                let b_max = decode_quantized_aabb_max(qb, p_min, p_ext);
                let b_hit = ray_aabb_slab(loc_o, loc_inv_d, b_min, b_max, t_min, t_max);
                if (b_hit.x > b_hit.y) {
                    continue;
                }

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

                    let hit = intersect_gaussian_adjugate(
                        loc_o,
                        loc_d,
                        mu,
                        sp_g.cov0_color.xyz,
                        sp_g.cov1_kind.xyz,
                        clamp(sp_g.pos_density.w, 0.0, 1.0),
                        inv_scale_sq,
                        is_disc,
                        t_min,
                        t_max
                    );
                    if (hit.alpha > 0.02) {
                        let self_t_guard = clamp(cl.max_scale * 1.5, 0.04, 0.16);
                        let self_plane_guard = max(self_plane_eps, cl.max_scale * 0.45);
                        if (hit.t < self_t_guard && dot(mu - loc_p, loc_n_plane) <= self_plane_guard) {
                            continue;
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
fn cs_megalights_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(ml_u.dims.x), i32(ml_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }

    let k_spp = clamp(ml_u.counts_flags.x, 1u, 8u);
    let pix_idx = u32(hpx.y * half_dims.x + hpx.x);
    let out_base = pix_idx * k_spp;

    let flags = ml_u.counts_flags.w;
    let hist_valid = (flags & 2u) != 0u;
    let full_dims = vec2<i32>(i32(ml_u.dims.z), i32(ml_u.dims.w));
    let is_full_res = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let quad_phase = select(0u, (flags >> 4u) & 3u, hist_valid);
    let q_off = ML_QUADRANT_OFFSETS[quad_phase];
    let full_px = select(
        clamp(hpx * 2 + q_off, vec2<i32>(0), full_dims - vec2<i32>(1)),
        hpx,
        is_full_res
    );

    let depth = textureLoad(gbuf_depth, full_px, 0).r;
    if (depth >= 50000.0) {
        return;
    }

    let px_uv = (vec2<f32>(full_px) + vec2<f32>(0.5)) / vec2<f32>(full_dims);
    let world_pos = ml_reconstruct_world_trace(px_uv, depth);
    let n = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    let ray_eps = max(ml_u.params_a.z, 0.002);
    let ray_o = world_pos + n * ray_eps;

    for (var s = 0u; s < k_spp; s = s + 1u) {
        let idx = out_base + s;
        var samp = light_samples[idx];
        let s_meta = samp.packed_meta;
        if ((s_meta & (1u << 13u)) == 0u) {
            continue;
        }
        // Skip BVH trace if this light has cast_shadows == false (stays trans_u8 = 255)
        if ((s_meta & (1u << 14u)) == 0u) {
            continue;
        }

        let to_s = samp.sample_pos - ray_o;
        let dist = length(to_s);
        if (dist <= 0.01) {
            continue;
        }
        let rd = to_s / dist;
        if (dot(n, rd) <= 0.0) {
            // Back-facing sample: occluded without tracing
            let cleared = s_meta & ~(0xFFu << 16u);
            samp.packed_meta = cleared;
            samp.hit_dist = 0.0;
            light_samples[idx] = samp;
            continue;
        }

        // Stop slightly before emitter surface (avoids hitting emissive fixture splats mounted on ceiling/lamp!)
        let emitter_pad = clamp(dist * 0.04, 0.03, 0.14);
        let t_max = max(dist - emitter_pad, 0.004);
        let res = trace_bvh_local_shadow_ray(world_pos, n, ray_o, rd, 0.002, t_max);
        let trans_u8 = u32(clamp(res.x, 0.0, 1.0) * 255.0 + 0.5);
        let cleared = s_meta & ~(0xFFu << 16u);
        samp.packed_meta = cleared | ((trans_u8 & 0xFFu) << 16u);
        samp.hit_dist = select(0.0, res.y, res.x < 0.98);
        light_samples[idx] = samp;
    }
}
