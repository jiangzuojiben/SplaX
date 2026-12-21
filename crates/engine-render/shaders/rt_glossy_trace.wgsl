// Prepended with `compose_rt_glossy_trace_wgsl` (`pbr_brdf`, `splat_anim`, `ray_gaussian`, `world_rc`).
// P2: Half-Resolution 1-spp Cluster-BVH Glossy Ray-Gaussian Reflection Tracer.
// - Zero extra acceleration structure: directly reuses `ShadowBvhSystem` TLAS + 8-Splat Sub-Cluster Micro-Tree.
// - GGX VNDF importance sampling (Heitz 2018) with spatiotemporal R2 blue noise + geometric horizon guard.
// - Shades hit splat with direct sun Lambert + pre-baked `sub_surfel_cards` (`PER_SPLAT_MAT` emissive!)
//   + 4-level World RC Clipmap SH (`wrc_clipmap_sh`) indirect multi-bounce; misses sample P0 HDRI Octahedral PMREM / WRC!
// - Strictly 5/12 UBOs, 7/8 Storage Buffers, 7/16 Sampled Textures, 1 Sampler, 1 Storage Texture (100% WebGPU Core compliant).

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>,
    gi_weights: vec4<f32>,
    gi_flags: vec4<u32>,
    cluster_dims: vec4<u32>,
    surfel_bounds: vec4<f32>,
    sky_sh: array<vec4<f32>, 7>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    debug_flags: vec4<u32>,
    debug_params: vec4<f32>,
    pcss_params: vec4<f32>,
    dir_cookie_right: vec4<f32>,
    dir_cookie_up: vec4<f32>,
    dir_cookie_offset: vec4<f32>,
    dir_shadow_depth_scale: vec4<f32>,
    surfel_cascades: array<vec4<f32>, 4>,
    surfel_prev_cascades: array<vec4<f32>, 4>,
    surfel_meta: vec4<u32>,
    rc_gi_params: vec4<f32>,
};

struct RtGlossyUniform {
    dims: vec4<f32>,         // [trace_w, trace_h, full_w, full_h]
    params_a: vec4<f32>,     // [splat_scale, inv_splat_scale_sq, max_rough, max_trace_dist]
    counts_flags: vec4<u32>, // [frame_index, bvh_node_count, flags (bit0=active, bit1=hist_valid, bit2=anim_on), total_splats]
    sun_dir_int: vec4<f32>,  // [sun_dir.xyz, sun_intensity]
    sun_col_step: vec4<f32>, // [sun_color.rgb, atrous_step]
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

struct GpuLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_type_flags: vec4<f32>,
    spot_params: vec4<f32>,
};

struct WrcDirectLightsUniform {
    counts: vec4<u32>, // [local_count <= 16, area_count <= 16, 0, 0] — MUST match `lighting.rs` & `world_rc.wgsl`!
    local_lights: array<GpuLight, 16>,
    area_lights: array<GpuAreaLight, 16>,
};

// 5 UBOs, 7/8 SB, 7/16 Tex, 1 Sampler, 1 Storage Tex
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<uniform> gl_u: RtGlossyUniform;
@group(0) @binding(3) var<storage, read> bvh_nodes: array<ShadowBvhNodeGpu>;
@group(0) @binding(4) var<storage, read> clusters: array<SplatClusterGpu>;
@group(0) @binding(5) var<storage, read> sub_buckets: array<QuantizedAabb8B>;
@group(0) @binding(6) var<storage, read> sub_perm: array<u32>;
@group(0) @binding(7) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(8) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(9) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(10) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(11) var gbuf_shade_normal: texture_2d<f32>;
@group(0) @binding(12) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(13) var blue_noise: texture_2d<f32>;
@group(0) @binding(14) var wrc_clipmap_sh: texture_3d<f32>;
@group(0) @binding(15) var env_pmrem_tex: texture_2d<f32>;
@group(0) @binding(16) var linear_sampler: sampler;
@group(0) @binding(17) var out_raw: texture_storage_2d<rgba16float, write>;
@group(0) @binding(18) var<uniform> wrc_u: WorldRcUniform;
@group(0) @binding(19) var<storage, read> sub_surfel_cards: array<BucketSurfel8B>;
@group(0) @binding(20) var<uniform> wrc_lights: WrcDirectLightsUniform;

fn gl_reconstruct_world(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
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

fn gl_oct_env_uv(n_in: vec3<f32>) -> vec2<f32> {
    let n = normalize(n_in);
    var p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z <= 0.0) {
        let s = vec2<f32>(select(-1.0, 1.0, p.x >= 0.0), select(-1.0, 1.0, p.y >= 0.0));
        p = (vec2<f32>(1.0) - abs(p.yx)) * s;
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn gl_eval_sky_miss(r_dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let sky_i = select(0.0, light_u.sky_zenith.w, (light_u.debug_flags.x & 4u) != 0u);
    if (sky_i <= 1e-4) {
        return vec3<f32>(0.0);
    }
    // P0: Active HDRI Octahedral PMREM IBL (`gi_weights.y = env_hdri_active_intensity > 0`)
    if (light_u.gi_weights.y > 1e-4) {
        let rot = light_u.rc_gi_params.w;
        let ca = cos(rot);
        let sa = sin(rot);
        let r_rot = vec3<f32>(r_dir.x * ca - r_dir.z * sa, r_dir.y, r_dir.x * sa + r_dir.z * ca);
        let env_uv = gl_oct_env_uv(r_rot);
        let mip = clamp(rough, 0.0, 1.0) * 5.0;
        let hdri_col = textureSampleLevel(env_pmrem_tex, linear_sampler, env_uv, mip).rgb;
        return max(hdri_col, vec3<f32>(0.0)) * (sky_i * light_u.gi_weights.y);
    }
    let y = clamp(r_dir.y, -1.0, 1.0);
    let blur = clamp(rough * rough, 0.0, 1.0);
    let y_blur = mix(y, y * 0.5, blur);
    var col: vec3<f32>;
    if (y_blur >= 0.0) {
        col = mix(light_u.sky_horizon.rgb, light_u.sky_zenith.rgb, pow(y_blur, mix(0.55, 0.9, blur)));
    } else {
        col = mix(light_u.sky_horizon.rgb, light_u.sky_ground.rgb, pow(-y_blur, mix(0.65, 0.9, blur)));
    }
    if (light_u.sky_horizon.w > 0.5) {
        let sun_dir = normalize(gl_u.sun_dir_int.xyz);
        let cos_s = max(dot(r_dir, sun_dir), 0.0);
        let sun_exp = mix(48.0, 4.0, rough);
        let sun_gain = mix(0.55, 0.08, rough);
        col = col + gl_u.sun_col_step.rgb * (pow(cos_s, sun_exp) * sun_gain);
    }
    return max(col * sky_i, vec3<f32>(0.0));
}

fn gl_sample_ggx_vndf(v_local: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    // Heitz (2018) VNDF GGX microfacet normal sampling in tangent space (Z = N)
    let a = clamp(alpha, 0.002, 1.0);
    let vh = normalize(vec3<f32>(a * v_local.x, a * v_local.y, max(v_local.z, 1e-4)));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(max(lensq, 1e-8)), lensq > 1e-7);
    let t2 = cross(vh, t1);
    let r = sqrt(clamp(u1, 0.0, 0.9999));
    let phi = 6.283185307 * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0)) * vh;
    return normalize(vec3<f32>(a * nh.x, a * nh.y, max(nh.z, 1e-4)));
}

fn gl_unpack_srgb_rgb(packed_f: f32) -> vec3<f32> {
    let bits = bitcast<u32>(packed_f);
    let sr = f32(bits & 0xFFu) * (1.0 / 255.0);
    let sg = f32((bits >> 8u) & 0xFFu) * (1.0 / 255.0);
    let sb = f32((bits >> 16u) & 0xFFu) * (1.0 / 255.0);
    return vec3<f32>(pow(sr, 2.2), pow(sg, 2.2), pow(sb, 2.2));
}

fn gl_unpack_snorm8(b: u32) -> f32 {
    return clamp(f32(i32(b << 24u) >> 24) / 127.0, -1.0, 1.0);
}

fn gl_unpack_splat_normal(anim_w: f32, inst_flags: u32) -> vec3<f32> {
    let bits = bitcast<u32>(anim_w);
    if ((inst_flags & 256u) != 0u) {
        let qx = clamp((f32(bits & 0xFFFu) - 2047.0) * (1.0 / 2047.0), -1.0, 1.0);
        let qy = clamp((f32((bits >> 12u) & 0xFFFu) - 2047.0) * (1.0 / 2047.0), -1.0, 1.0);
        var vx = qx;
        var vy = qy;
        let vz = 1.0 - abs(vx) - abs(vy);
        if (vz < 0.0) {
            vx = (1.0 - abs(vy)) * select(-1.0, 1.0, qx >= 0.0);
            vy = (1.0 - abs(qx)) * select(-1.0, 1.0, qy >= 0.0);
        }
        let n = vec3<f32>(vx, vy, vz);
        return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-6);
    }
    let n = vec3<f32>(
        gl_unpack_snorm8(bits & 0xFFu),
        gl_unpack_snorm8((bits >> 8u) & 0xFFu),
        gl_unpack_snorm8((bits >> 16u) & 0xFFu)
    );
    return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-4);
}

// O(1) 4-level World RC Clipmap SH indirect multi-bounce lookup (returns rgb = irradiance, w = valid weight).
fn gl_sample_wrc_radiance(world_pos: vec3<f32>, dir_n: vec3<f32>) -> vec4<f32> {
    if ((wrc_u.screen_meta.w & 1u) == 0u || wrc_u.clip_bounds[0].w <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let cov = wrc_clipmap_total_coverage(world_pos, wrc_u.clip_bounds);
    if (cov <= 0.02) {
        return vec4<f32>(0.0);
    }
    let sh = sample_wrc_clipmap_atlas(wrc_clipmap_sh, linear_sampler, world_pos, wrc_u.clip_bounds);
    let conf = clamp(sh.sh3.w, 0.0, 1.0);
    let w = clamp(cov * smoothstep(0.01, 0.15, conf), 0.0, 1.0);
    if (w <= 0.02) {
        return vec4<f32>(0.0);
    }
    let inv_c = 1.0 / max(conf, 1e-4);
    let norm_sh = GeomericsL1(
        vec4<f32>(sh.sh0.rgb * inv_c, clamp(sh.sh0.w * inv_c, 0.0, 1.0)),
        sh.sh1 * inv_c,
        sh.sh2 * inv_c,
        vec4<f32>(sh.sh3.xyz * inv_c, 1.0),
    );
    let irrad = eval_geomerics_l1(norm_sh, dir_n).rgb;
    return vec4<f32>(max(irrad, vec3<f32>(0.0)), w);
}

// Budget-exhausted miss fallback: evaluates directional World RC radiance weighted by sky occlusion.
fn gl_sample_wrc_miss(world_pos: vec3<f32>, r_dir: vec3<f32>) -> vec4<f32> {
    if ((wrc_u.screen_meta.w & 1u) == 0u || wrc_u.clip_bounds[0].w <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let cov = wrc_clipmap_total_coverage(world_pos, wrc_u.clip_bounds);
    if (cov <= 0.02) {
        return vec4<f32>(0.0);
    }
    let sh = sample_wrc_clipmap_atlas(wrc_clipmap_sh, linear_sampler, world_pos, wrc_u.clip_bounds);
    let conf = clamp(sh.sh3.w, 0.0, 1.0);
    let w = clamp(cov * smoothstep(0.01, 0.15, conf), 0.0, 1.0);
    if (w <= 0.02) {
        return vec4<f32>(0.0);
    }
    let inv_c = 1.0 / max(conf, 1e-4);
    let sky_t = clamp(sh.sh0.w * inv_c, 0.0, 1.0);
    let occ = clamp(1.0 - sky_t, 0.0, 1.0);
    let norm_sh = GeomericsL1(
        vec4<f32>(sh.sh0.rgb * inv_c, sky_t),
        sh.sh1 * inv_c,
        sh.sh2 * inv_c,
        vec4<f32>(sh.sh3.xyz * inv_c, 1.0),
    );
    let dir_rad = eval_geomerics_l1(norm_sh, r_dir).rgb;
    return vec4<f32>(max(dir_rad, vec3<f32>(0.0)), w * occ);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_glossy_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(gl_u.dims.x), i32(gl_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }
    let is_active = (gl_u.counts_flags.z & 1u) != 0u;
    let node_count = gl_u.counts_flags.y;
    if (!is_active || node_count == 0u) {
        textureStore(out_raw, hpx, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let full_dims = vec2<i32>(i32(gl_u.dims.z), i32(gl_u.dims.w));
    let is_full = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let full_px = select(
        clamp(hpx * 2, vec2<i32>(0), full_dims - vec2<i32>(1)),
        hpx,
        is_full
    );

    let depth = textureLoad(gbuf_depth, full_px, 0).r;
    if (depth >= 50000.0) {
        textureStore(out_raw, hpx, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let pbr_u = textureLoad(gbuf_pbr, full_px, 0);
    let rough = clamp(f32(pbr_u.r) / 255.0, 0.04, 1.0);
    let max_rough = clamp(gl_u.params_a.z, 0.05, 0.75);
    if (rough >= max_rough) {
        textureStore(out_raw, hpx, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let uv = (vec2<f32>(full_px) + vec2<f32>(0.5)) / vec2<f32>(full_dims);
    let world_pos = gl_reconstruct_world(uv, depth);
    let n_geom = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    let n_shade = decode_octahedral_normal(textureLoad(gbuf_shade_normal, full_px, 0).xy);
    let v_dir = select(
        normalize(cam.eye_time.xyz - world_pos),
        normalize(vec3<f32>(cam.view[0].z, cam.view[1].z, cam.view[2].z)),
        cam.params.x > 0.5
    );

    // Spatiotemporal R2 blue-noise GGX VNDF reflection ray
    let bn_dims = vec2<u32>(textureDimensions(blue_noise));
    let frame_f = f32(gl_u.counts_flags.x & 1023u);
    let shift1 = vec2<u32>(
        u32(fract(frame_f * 0.754877666) * f32(bn_dims.x)),
        u32(fract(frame_f * 0.569840291) * f32(bn_dims.y))
    );
    let shift2 = vec2<u32>(
        u32(fract((frame_f + 37.0) * 0.754877666) * f32(bn_dims.x)),
        u32(fract((frame_f + 37.0) * 0.569840291) * f32(bn_dims.y))
    );
    let u1 = textureLoad(blue_noise, vec2<i32>((vec2<u32>(hpx) + shift1) % bn_dims), 0).r;
    let u2 = textureLoad(blue_noise, vec2<i32>((vec2<u32>(hpx) + shift2) % bn_dims), 0).r;

    let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n_shade.y) < 0.96);
    let tan_x = normalize(cross(up_ref, n_shade));
    let tan_y = cross(n_shade, tan_x);
    let v_local = vec3<f32>(dot(v_dir, tan_x), dot(v_dir, tan_y), max(dot(v_dir, n_shade), 0.01));

    var r_dir: vec3<f32>;
    if (rough < 0.06) {
        r_dir = reflect(-v_dir, n_shade);
    } else {
        // Trim tail (`u1 * 0.72`) to suppress 1-spp fireflies at grazing microfacets while preserving glossy lobe
        let h_local = gl_sample_ggx_vndf(v_local, rough * rough, u1 * 0.72, u2);
        let h_world = normalize(tan_x * h_local.x + tan_y * h_local.y + n_shade * h_local.z);
        r_dir = reflect(-v_dir, h_world);
    }
    let r_dot_g = dot(r_dir, n_geom);
    if (r_dot_g < 0.04) {
        r_dir = normalize(r_dir + n_geom * (0.04 - r_dot_g));
    }

    let s_mult = max(gl_u.params_a.x, 0.2);
    let inv_s2 = gl_u.params_a.y;
    let max_dist = max(gl_u.params_a.w, 8.0);
    let t_min = max(0.035, depth * 0.004);
    let ray_o = world_pos + n_geom * max(0.025, depth * 0.003);
    let inv_d = safe_inv_dir(r_dir);

    var best_t = max_dist;
    var best_splat = 0xFFFFFFFFu;
    var best_inst = 0u;
    var best_card_idx = 0u;
    var best_is_emissive = false;
    var hit_found = false;

    // 2-level Cluster-BVH closest-hit Ray-Gaussian traversal (stack depth 32)
    var stack: array<u32, 32>;
    var sp = 0u;
    let root_hit = ray_aabb_slab(ray_o, inv_d, bvh_nodes[0].aabb_min, bvh_nodes[0].aabb_max, t_min, best_t);
    if (root_hit.x <= root_hit.y) {
        stack[0] = 0u;
        sp = 1u;
    }

    let inst_len = arrayLength(&instances);
    let splat_len = arrayLength(&raw_splats);
    // Hit test requires `h.alpha >= 0.35`, so `opacity >= 0.35 => op_q4 >= ceil(0.35 * 15) = 6u` (5u conservative).
    let min_op_q4 = 5u;
    var cached_inst = 0xFFFFFFFFu;
    var lo = ray_o;
    var ld = r_dir;
    var inv_ld = inv_d;
    var loc_valid = true;

    var steps = 0u;
    while (sp > 0u && steps < 96u) {
        steps = steps + 1u;
        sp = sp - 1u;
        let ni = stack[sp];
        let node = bvh_nodes[ni];
        let nhit = ray_aabb_slab(ray_o, inv_d, node.aabb_min, node.aabb_max, t_min, best_t);
        if (nhit.x > nhit.y) {
            continue;
        }
        if ((node.node_meta & 0x80000000u) == 0u) {
            let l_idx = node.left_or_cluster;
            let r_idx = l_idx + 1u;
            let lh = ray_aabb_slab(ray_o, inv_d, bvh_nodes[l_idx].aabb_min, bvh_nodes[l_idx].aabb_max, t_min, best_t);
            let rh = ray_aabb_slab(ray_o, inv_d, bvh_nodes[r_idx].aabb_min, bvh_nodes[r_idx].aabb_max, t_min, best_t);
            let l_ok = lh.x <= lh.y;
            let r_ok = rh.x <= rh.y;
            if (l_ok && r_ok) {
                // Visit closer child first to shrink `best_t` rapidly!
                if (lh.x < rh.x) {
                    if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
                    if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
                } else {
                    if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
                    if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
                }
            } else if (l_ok) {
                if (sp < 31u) { stack[sp] = l_idx; sp = sp + 1u; }
            } else if (r_ok) {
                if (sp < 31u) { stack[sp] = r_idx; sp = sp + 1u; }
            }
            continue;
        }

        // Honor `INSTANCE_FLAG_NO_GI` (bit 12): shadow-only non-GI proxies stay in shared BVH
        // for shadows without appearing in GI/glossy reflections!
        if ((node.node_meta & BVH_LEAF_FLAG_NO_GI) != 0u) {
            continue;
        }
        // Leaf cluster -> traverse 4 macro groups + 32 8-splat leaf buckets in local space
        let cid = node.left_or_cluster;
        let c = clusters[cid];
        let inst_idx = min(c.instance_idx, inst_len - 1u);
        let is_world_live = (node.node_meta & BVH_LEAF_FLAG_WORLD_LIVE) != 0u;
        if (is_world_live) {
            if (cached_inst != 0xFFFFFFFEu) {
                cached_inst = 0xFFFFFFFEu;
                lo = ray_o;
                ld = r_dir;
                inv_ld = inv_d;
                loc_valid = true;
            }
        } else if (cached_inst != inst_idx) {
            cached_inst = inst_idx;
            let inst = instances[inst_idx];
            let xf = transform_ray_to_instance_local(inst.model, ray_o, r_dir);
            loc_valid = xf.valid;
            if (loc_valid) {
                lo = xf.origin;
                ld = xf.dir;
                inv_ld = safe_inv_dir(ld);
            }
        }
        if (!loc_valid) {
            continue;
        }
        let extra_pad = max(s_mult - 1.0, 0.0) * 3.0 * c.max_scale;
        let p_min = c.aabb_min - vec3<f32>(extra_pad);
        let p_max = c.aabb_max + vec3<f32>(extra_pad);
        let cl_hit = ray_aabb_slab(lo, inv_ld, p_min, p_max, t_min, best_t);
        if (cl_hit.x > cl_hit.y) {
            continue;
        }
        let p_ext = max(p_max - p_min, vec3<f32>(1e-4));
        let blas_cid = resolve_cluster_blas_id(c.count_opacity_flags, c.lod_budget, cid);
        let b_base = blas_cid * SUB_CLUSTER_BUCKET_STRIDE;
        let p_base = blas_cid * SUB_CLUSTER_PERM_WORDS;

        for (var g = 0u; g < 4u; g = g + 1u) {
            let mg = sub_buckets[b_base + g];
            if (quantized_aabb_count(mg) == 0u || ((mg.max_yz_meta >> 20u) & 0xFu) < min_op_q4) {
                continue;
            }
            let gmin = decode_quantized_aabb_min(mg, p_min, p_ext);
            let gmax = decode_quantized_aabb_max(mg, p_min, p_ext);
            let gh = ray_aabb_slab(lo, inv_ld, gmin, gmax, t_min, best_t);
            if (gh.x > gh.y) {
                continue;
            }
            for (var lb = 0u; lb < 8u; lb = lb + 1u) {
                let b_idx = g * 8u + lb;
                let lq = sub_buckets[b_base + 4u + b_idx];
                let lcnt = quantized_aabb_count(lq);
                if (lcnt == 0u || ((lq.max_yz_meta >> 20u) & 0xFu) < min_op_q4) {
                    continue;
                }
                let lmin = decode_quantized_aabb_min(lq, p_min, p_ext);
                let lmax = decode_quantized_aabb_max(lq, p_min, p_ext);
                let lbh = ray_aabb_slab(lo, inv_ld, lmin, lmax, t_min, best_t);
                if (lbh.x > lbh.y) {
                    continue;
                }
                let b_flags = (lq.max_yz_meta >> 24u) & 0xFFu;
                let all_disc = (b_flags & 1u) != 0u;
                let perm_w0 = sub_perm[p_base + b_idx * 2u];
                let perm_w1 = sub_perm[p_base + b_idx * 2u + 1u];
                for (var s = 0u; s < lcnt; s = s + 1u) {
                    let word = select(perm_w0, perm_w1, s >= 4u);
                    let loc = (word >> ((s & 3u) * 8u)) & 0xFFu;
                    if (loc == 0xFFu) {
                        continue;
                    }
                    let s_idx = c.first_splat + loc;
                    if (s_idx >= splat_len) {
                        continue;
                    }
                    let sp_g = raw_splats[s_idx];
                    let h = intersect_gaussian_adjugate(
                        lo,
                        ld,
                        sp_g.pos_density.xyz,
                        sp_g.cov0_color.xyz,
                        sp_g.cov1_kind.xyz,
                        sp_g.pos_density.w,
                        inv_s2,
                        all_disc,
                        t_min,
                        best_t
                    );
                    if (h.alpha >= 0.35 && h.t < best_t) {
                        best_t = h.t;
                        best_splat = s_idx;
                        best_inst = inst_idx;
                        best_card_idx = b_base + 4u + b_idx;
                        best_is_emissive = (b_flags & 4u) != 0u;
                        hit_found = true;
                    }
                }
            }
        }
    }

    if (!hit_found) {
        var miss_col = gl_eval_sky_miss(r_dir, rough);
        // When BVH traversal exhausted its step budget (deep/dense interior), blend directional
        // World RC Clipmap SH radiance proportional to sky occlusion instead of leaking raw sky!
        if (steps >= 96u) {
            let wrc_miss = gl_sample_wrc_miss(world_pos + n_geom * 0.15, r_dir);
            miss_col = mix(miss_col, wrc_miss.rgb, wrc_miss.w);
        }
        textureStore(out_raw, hpx, vec4<f32>(miss_col, 0.0));
        return;
    }

    // Shade hit splat with direct sun + pre-baked `sub_surfel_cards` (`PER_SPLAT_MAT` emissive!)
    // + 4-level World RC Clipmap SH (`wrc_clipmap_sh`) indirect multi-bounce (0 extra ray bounces!)
    let hs = raw_splats[best_splat];
    let hinst = instances[best_inst];
    let hflags = hinst.entity_id_flags.z;
    // Matches `project_splats.wgsl` & `shadow_bvh_build.wgsl`: only `TINT_OVERRIDE` (bit 2 = 4u)
    // overrides albedo; `MAT_OVERRIDE` (bit 3 = 8u) scales opacity only and must NOT zero albedo!
    var hit_albedo = gl_unpack_srgb_rgb(hs.cov0_color.w);
    if ((hflags & 4u) != 0u) {
        hit_albedo = max(hinst.tint_material.rgb, vec3<f32>(0.0));
    }
    var hit_n = gl_unpack_splat_normal(hs.anim_extra.w, hflags);
    if ((hflags & 2u) == 0u) {
        let m3 = mat3x3<f32>(hinst.model[0].xyz, hinst.model[1].xyz, hinst.model[2].xyz);
        let wn = m3 * hit_n;
        hit_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn), dot(wn, wn) > 1e-6);
    }
    if (dot(hit_n, -r_dir) < 0.0) {
        hit_n = -hit_n;
    }

    // Read pre-baked `BucketSurfel8B` card for automatic `PER_SPLAT_MAT` emissive reflections (no `materials` SB!)
    var hit_emissive = vec3<f32>(0.0);
    let show_emissive = (light_u.debug_flags.x & 128u) != 0u;
    if (best_is_emissive && show_emissive && best_card_idx < arrayLength(&sub_surfel_cards)) {
        let card = sub_surfel_cards[best_card_idx];
        let card_rad = unpack_rgb9e5(card.rgb9e5_rad);
        hit_emissive = max(card_rad - min(hit_albedo, vec3<f32>(0.95)), vec3<f32>(0.0));
    }

    let hit_pos = ray_o + r_dir * best_t;
    let wrc_ind = gl_sample_wrc_radiance(hit_pos + hit_n * 0.06, hit_n);
    let show_sun = (light_u.debug_flags.x & 1u) != 0u;
    let show_local = (light_u.debug_flags.x & 2u) != 0u;
    let show_sky = (light_u.debug_flags.x & 4u) != 0u;
    let sun_dir = normalize(gl_u.sun_dir_int.xyz);
    let ndl = max(dot(hit_n, sun_dir), 0.0);
    let sun_lit = select(
        vec3<f32>(0.0),
        gl_u.sun_col_step.rgb * gl_u.sun_dir_int.w * (ndl * 0.318309886),
        show_sun
    );

    // Direct local punctual + area lights on reflected hit splat (0.00 ms uniform skip when count == 0!)
    var local_irrad = vec3<f32>(0.0);
    if (show_local) {
        let local_cnt = min(wrc_lights.counts.x, 16u);
        for (var li = 0u; li < local_cnt; li = li + 1u) {
            let l = wrc_lights.local_lights[li];
            let inv_r = l.pos_inv_radius.w;
            if (inv_r <= 0.0) { continue; }
            let to_l = l.pos_inv_radius.xyz - hit_pos;
            let dist_sq = dot(to_l, to_l);
            if (dist_sq * inv_r * inv_r >= 1.0) { continue; }
            let dist = sqrt(max(dist_sq, 1e-6));
            let l_dir = to_l / dist;
            let l_nol = max(dot(hit_n, l_dir), 0.0);
            if (l_nol <= 1e-4) { continue; }
            var atten = eval_local_light_attenuation(
                dist_sq, inv_r, l.color_intensity.w, l.spot_params.z, l.spot_params.w > 0.5
            );
            let kind = bitcast<u32>(l.dir_type_flags.w) & 0xFu;
            if (kind == 1u) {
                atten = atten * eval_spot_cone_attenuation(l_dir, l.dir_type_flags.xyz, l.spot_params.x, l.spot_params.y);
            }
            if (atten > 1e-5) {
                local_irrad = local_irrad + l.color_intensity.rgb * (atten * l_nol);
            }
        }
        let area_cnt = min(wrc_lights.counts.y, 16u);
        for (var ai = 0u; ai < area_cnt; ai = ai + 1u) {
            let al = wrc_lights.area_lights[ai];
            if (al.pos_inv_radius.w <= 0.0) { continue; }
            let rep = eval_area_light_rep_point(al, hit_pos);
            if (rep.window_atten <= 1e-5 || rep.facing <= 1e-4) { continue; }
            let l_nol = max(dot(hit_n, rep.dir), 0.0);
            if (l_nol <= 1e-4) { continue; }
            let shape = bitcast<u32>(al.normal_packed.w) & 0xFu;
            let hw = al.right_half_w.w;
            let hh = al.up_half_h.w;
            let tube_r = al.area_params.x;
            var eff_area = 4.0 * hw * hh;
            if (shape == AREA_SHAPE_DISK) {
                eff_area = PI * hw * hh;
            } else if (shape == AREA_SHAPE_TUBE) {
                eff_area = 4.0 * hw * tube_r + PI * tube_r * tube_r;
            }
            let solid_factor = clamp((eff_area * rep.facing) / max(rep.dist * rep.dist + eff_area * 0.25, 0.08), 0.0, 2.0);
            local_irrad = local_irrad + al.color_intensity.rgb * (solid_factor * rep.window_atten * l_nol);
        }
    }

    let hemi_amb = select(
        vec3<f32>(0.0),
        mix(light_u.sky_ground.rgb, light_u.sky_horizon.rgb, hit_n.y * 0.5 + 0.5)
            * (light_u.sky_zenith.w * 0.14),
        show_sky
    );

    let ind_irrad = mix(hemi_amb, wrc_ind.rgb, wrc_ind.w);
    let hit_rad = hit_albedo * (sun_lit * 0.65 + local_irrad + ind_irrad) + hit_emissive;
    let clamped_rad = min(max(hit_rad, vec3<f32>(0.0)), vec3<f32>(12.0));
    textureStore(out_raw, hpx, vec4<f32>(clamped_rad, best_t));
}
