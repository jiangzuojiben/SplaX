// Phase 4A: GPU-Driven CSM & Local Shadow Map Cluster Culling + Texel-Locked Shadow LOD.
// Eliminates submitting all 4.23M splats per CSM cascade when camera moves!
// Uses only 6/8 storage buffers (WebGPU Core Limits::default() compliant).

struct ShadowPassUniform {
    light_vp: mat4x4<f32>,
    light_view: mat4x4<f32>,
    params: vec4<f32>,     // x = is_ortho, y = alpha_cutoff, z = splat_scale, w = viewport_px
    proj_focal: vec4<f32>, // x = fx/sx, y = fy/sy, z = near, w = far
    counts: vec4<u32>,     // x = total_splats, y = footprint_override, z = anim_enabled, w = anim_time_bits
};

struct ShadowCullUniform {
    // x = cluster_count, y = num_wgs, z = mode (0=all, 1=static_only, 2=dynamic_only), w = lod_enabled
    counts_mode: vec4<u32>,
    // x = ortho texel_world_size, y = min_texel_ratio, z = perspective inv_focal (1.0 / proj_focal.x), w = _pad1
    params: vec4<f32>,
};

struct SplatClusterGpu {
    aabb_min: vec3<f32>,
    max_scale: f32,
    aabb_max: vec3<f32>,
    instance_idx: u32,
    first_splat: u32,
    count_opacity_flags: u32,
    sphere_radius: f32,
    lod_budget: f32,
};

struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>,
    tint_material: vec4<f32>,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> spu: ShadowPassUniform;
@group(0) @binding(1) var<uniform> cfg: ShadowCullUniform;
@group(0) @binding(2) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read_write> eval_flags: array<u32>;
@group(0) @binding(5) var<storage, read_write> wg_counts: array<u32>;
@group(0) @binding(6) var<storage, read_write> vis_clusters: array<SplatClusterGpu>;
@group(0) @binding(7) var<storage, read_write> draw_indirect: DrawIndirectArgs;

const CLUSTER_FLAG_DYNAMIC: u32 = 1u;
const CLUSTER_FLAG_SUBDIVIDED: u32 = 8u;

var<workgroup> wg_scan: array<u32, 256>;

@compute @workgroup_size(256)
fn cs_shadow_cull_eval(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let cluster_count = cfg.counts_mode.x;
    let mode = cfg.counts_mode.z;
    let lod_enabled = cfg.counts_mode.w != 0u;
    let lid = lid_v.x;
    let cid = wg_id.x * 256u + lid;

    var keep = 0u;
    var eval_word = 0u;

    if (cid < cluster_count) {
        let c = clusters[cid];
        let count = c.count_opacity_flags & 0x1FFu;
        let max_op = f32((c.count_opacity_flags >> 9u) & 0xFFu) / 255.0;
        let cflags = c.count_opacity_flags >> 17u;
        let is_dyn = (cflags & CLUSTER_FLAG_DYNAMIC) != 0u;
        let is_subdivided = (cflags & CLUSTER_FLAG_SUBDIVIDED) != 0u;

        let mode_ok = !is_subdivided && ((mode == 0u) || (mode == 1u && !is_dyn) || (mode == 2u && is_dyn));
        let inst_len = arrayLength(&instances);
        let inst_valid = c.instance_idx < inst_len;
        let inst = instances[select(0u, c.instance_idx, inst_valid)];
        let inst_active = inst_valid && ((inst.entity_id_flags.z & 1u) != 0u);
        let inst_vol = (inst.entity_id_flags.z & 32u) != 0u; // INSTANCE_FLAG_VOLUMETRIC_MEDIA

        if (mode_ok && inst_active && !inst_vol && count > 0u) {
            var eff_max_op = max_op;
            if ((inst.entity_id_flags.z & 8u) != 0u) {
                eff_max_op = clamp(eff_max_op * inst.tint_material.w, 0.0, 1.0);
            }
            if (is_dyn || eff_max_op > spu.params.y * 0.45) {
                var frustum_vis = true;
                var lod_k = f32(count);

                if (!is_dyn) {
                    let is_world_live = (inst.entity_id_flags.z & 2u) != 0u;
                    let is_ortho = spu.params.x > 0.5;
                    let near = spu.proj_focal.z;
                    let far = spu.proj_focal.w;
                    let s_mult = max(spu.params.z, 0.2);
                    let extra_scale = max(s_mult - 1.0, 0.0) * 3.0 * c.max_scale;
                    let bmin = c.aabb_min - vec3<f32>(extra_scale);
                    let bmax = c.aabb_max + vec3<f32>(extra_scale);

                    var min_d = 1e30;
                    var max_d = -1e30;
                    var ndc_min = vec2<f32>(1e30, 1e30);
                    var ndc_max = vec2<f32>(-1e30, -1e30);
                    var any_behind = false;

                    for (var i = 0u; i < 8u; i = i + 1u) {
                        let lp = vec3<f32>(
                            select(bmin.x, bmax.x, (i & 1u) != 0u),
                            select(bmin.y, bmax.y, (i & 2u) != 0u),
                            select(bmin.z, bmax.z, (i & 4u) != 0u)
                        );
                        let wp = select((inst.model * vec4<f32>(lp, 1.0)).xyz, lp, is_world_live);
                        let vp = spu.light_view * vec4<f32>(wp, 1.0);
                        let d = -vp.z;
                        min_d = min(min_d, d);
                        max_d = max(max_d, d);

                        if (!is_ortho && d <= near * 1.02) {
                            any_behind = true;
                        } else {
                            let clip = spu.light_vp * vec4<f32>(wp, 1.0);
                            if (abs(clip.w) > 1e-6) {
                                let ndc_xy = clip.xy / clip.w;
                                ndc_min = min(ndc_min, ndc_xy);
                                ndc_max = max(ndc_max, ndc_xy);
                            } else {
                                any_behind = true;
                            }
                        }
                    }

                    if (max_d <= near || min_d >= far) {
                        frustum_vis = false;
                    } else if (!any_behind && (ndc_max.x < -1.15 || ndc_min.x > 1.15 || ndc_max.y < -1.15 || ndc_min.y > 1.15)) {
                        frustum_vis = false;
                    }

                    // Texel-Locked sub-texel cull & shadow LOD (zero camera dependence -> zero shadow swimming!)
                    // Ortho CSM uses constant `cfg.params.x`; Perspective local lights use `max(min_d, near) * inv_focal`!
                    let local_texel_ws = select(
                        max(min_d, near) * cfg.params.z,
                        cfg.params.x,
                        is_ortho
                    );
                    if (frustum_vis && local_texel_ws > 1e-6) {
                        var inst_scale = 1.0;
                        if (!is_world_live) {
                            inst_scale = max(
                                length(inst.model[0].xyz),
                                max(length(inst.model[1].xyz), length(inst.model[2].xyz))
                            );
                        }
                        let world_max_r = c.max_scale * inst_scale * s_mult;
                        if (world_max_r < cfg.params.y * local_texel_ws) {
                            frustum_vis = false;
                        } else if (lod_enabled && count >= 64u) {
                            // Fixed texel-locked budget based purely on world cluster radius / local texel size
                            let world_cluster_r = max(c.sphere_radius * inst_scale, 1e-3);
                            let texel_diameter = (2.0 * world_cluster_r) / local_texel_ws;
                            let texel_area = texel_diameter * texel_diameter;
                            lod_k = clamp(texel_area * 1.5, 32.0, f32(count));
                        }
                    }
                }

                if (frustum_vis) {
                    keep = 1u;
                    let lod_fp16 = clamp(u32(round(lod_k * 128.0)), 1u, 65535u);
                    eval_word = 1u | (lod_fp16 << 16u);
                }
            }
        }
        eval_flags[cid] = eval_word;
    }

    wg_scan[lid] = keep;
    workgroupBarrier();
    var offset = 1u;
    for (var d = 128u; d > 0u; d = d >> 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_scan[bi] = wg_scan[bi] + wg_scan[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        wg_counts[wg_id.x] = wg_scan[255];
    }
}

@compute @workgroup_size(256)
fn cs_shadow_scan_spine(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let num_wgs = cfg.counts_mode.y;
    let num_iters = (num_wgs + 255u) / 256u;

    var running = 0u;
    for (var it = 0u; it < num_iters; it = it + 1u) {
        let idx = it * 256u + lid;
        wg_scan[lid] = select(0u, wg_counts[idx], idx < num_wgs);
        workgroupBarrier();

        var offset = 1u;
        for (var d = 128u; d > 0u; d = d >> 1u) {
            if (lid < d) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                wg_scan[bi] = wg_scan[bi] + wg_scan[ai];
            }
            offset = offset << 1u;
            workgroupBarrier();
        }
        let iter_total = wg_scan[255];
        workgroupBarrier();
        if (lid == 0u) {
            wg_scan[255] = 0u;
        }
        workgroupBarrier();
        for (var d = 1u; d < 256u; d = d << 1u) {
            offset = offset >> 1u;
            if (lid < d) {
                let ai = offset * (2u * lid + 1u) - 1u;
                let bi = offset * (2u * lid + 2u) - 1u;
                let t = wg_scan[ai];
                wg_scan[ai] = wg_scan[bi];
                wg_scan[bi] = wg_scan[bi] + t;
            }
            workgroupBarrier();
        }
        if (idx < num_wgs) {
            wg_counts[idx] = wg_scan[lid] + running;
        }
        running = running + iter_total;
        workgroupBarrier();
    }

    if (lid == 0u) {
        draw_indirect.vertex_count = 6u;
        draw_indirect.instance_count = running * 256u;
        draw_indirect.first_vertex = 0u;
        draw_indirect.first_instance = 0u;
    }
}

@compute @workgroup_size(256)
fn cs_shadow_scatter(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let cluster_count = cfg.counts_mode.x;
    let lid = lid_v.x;
    let cid = wg_id.x * 256u + lid;

    var keep = 0u;
    var eval_word = 0u;
    if (cid < cluster_count) {
        eval_word = eval_flags[cid];
        keep = eval_word & 1u;
    }

    wg_scan[lid] = keep;
    workgroupBarrier();
    var offset = 1u;
    for (var d = 128u; d > 0u; d = d >> 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            wg_scan[bi] = wg_scan[bi] + wg_scan[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        wg_scan[255] = 0u;
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d = d << 1u) {
        offset = offset >> 1u;
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let t = wg_scan[ai];
            wg_scan[ai] = wg_scan[bi];
            wg_scan[bi] = wg_scan[bi] + t;
        }
        workgroupBarrier();
    }

    if (keep == 1u) {
        let dst = wg_counts[wg_id.x] + wg_scan[lid];
        var c = clusters[cid];
        c.lod_budget = f32(eval_word >> 16u) / 128.0;
        vis_clusters[dst] = c;
    }
}
