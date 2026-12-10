// Prepended with `common/pbr_brdf.wgsl` (provides `MaterialGpu`).
// Phase 4A: Cluster-Indirect Depth-Only 3DGS Shadow Caster Pass (with tight rotated OBB quads
// and Texel-Locked Van-der-Corput Shadow LOD — zero shadow swimming!).

struct ShadowPassUniform {
    light_vp: mat4x4<f32>,
    light_view: mat4x4<f32>,
    params: vec4<f32>,     // x = is_ortho, y = alpha_cutoff, z = splat_scale, w = viewport_px
    proj_focal: vec4<f32>, // x = fx/sx, y = fy/sy, z = near, w = far
    counts: vec4<u32>,     // x = total_splats, y = footprint_override, z = anim_enabled, w = anim_time_bits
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
    sphere_radius: f32,
    lod_budget: f32,
};

@group(0) @binding(0) var<uniform> spu: ShadowPassUniform;
@group(0) @binding(1) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(3) var<storage, read> vis_clusters: array<SplatClusterGpu>;
@group(0) @binding(4) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(5) var footprint_atlas: texture_2d<f32>;
@group(0) @binding(6) var atlas_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) conic_opacity: vec4<f32>,
    @location(2) inv_axes: vec4<f32>,
    @location(3) @interpolate(flat) fp_seed: u32,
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
    let c_idx = iid >> 8u;
    let lid = iid & 255u;
    let cluster = vis_clusters[c_idx];
    let count = cluster.count_opacity_flags & 0x1FFu;
    if (lid >= count) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let splat_idx = cluster.first_splat + lid;
    if (splat_idx >= spu.counts.x) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    // Texel-Locked Deterministic Shadow LOD (area-preserving boost, zero camera dependence -> zero swimming!)
    // Boundary-ordered SPXG v2 clusters (`CLUSTER_FLAG_BOUNDARY_ORDERED`, bit 4) preserve silhouettes first.
    let lod_k = cluster.lod_budget;
    var lod_scale_boost = 1.0;
    if (lod_k < f32(count) - 0.5) {
        let is_boundary_ordered = ((cluster.count_opacity_flags >> 17u) & 16u) != 0u;
        let rank = select(reverseBits(lid) >> 24u, lid, is_boundary_ordered);
        if (f32(rank) >= lod_k) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            return out;
        }
        lod_scale_boost = clamp(sqrt(f32(count) / max(lod_k, 1.0)), 1.0, 2.5);
    }

    let s = raw_splats[splat_idx];
    let inst_idx = cluster.instance_idx;
    let inst = instances[inst_idx];
    let inst_flags = inst.entity_id_flags.z;
    if ((inst_flags & 1u) == 0u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    var meta_bits = bitcast<u32>(s.cov1_kind.w);
    var mat_id = inst.entity_id_flags.w;
    if ((inst_flags & 16u) != 0u) {
        let local_slot = ((meta_bits >> 19u) & 0x1Fu) | (((meta_bits >> 26u) & 0x3Fu) << 5u);
        mat_id = mat_id + local_slot;
    }
    let mat_len = arrayLength(&materials);
    if (mat_id >= mat_len) {
        mat_id = 0u;
    }
    let mat = materials[mat_id];
    let mat_ext_flags = (mat.packed_ext.z >> 16u) & 0xFFFFu;
    let override_meta = (mat_ext_flags & 1u) != 0u;
    let shading_model = unpack_material_shading_model(mat) & 0xFu;

    if ((meta_bits & SPLAT_KIND_VOLUMETRIC_MEDIA_BIT) != 0u
        || (inst_flags & INSTANCE_FLAG_VOLUMETRIC_MEDIA) != 0u
        || shading_model == SHADING_VOLUMETRIC_MEDIA)
    {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    var opacity = s.pos_density.w;
    if ((inst_flags & 8u) != 0u) {
        opacity = clamp(opacity * inst.tint_material.w, 0.0, 1.0);
    } else if (override_meta) {
        opacity = clamp(mat.base_color_opacity.w, 0.0, 1.0);
    }
    if (!(opacity > spu.params.y * 0.5)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let is_world_live = (inst_flags & 2u) != 0u;
    var world_pos = s.pos_density.xyz;
    let a_mat = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    if (!is_world_live) {
        world_pos = (inst.model * vec4<f32>(world_pos, 1.0)).xyz;
    }
    let anim_mode = (bitcast<u32>(s.anim_extra.w) >> 24u) & 0xFFu;
    let anim_t = bitcast<f32>(spu.counts.w);
    if (spu.counts.z != 0u && anim_mode != 0u) {
        world_pos = evaluate_splat_animation(world_pos, s.anim_extra, anim_mode, anim_t);
    }

    let view_pos = spu.light_view * vec4<f32>(world_pos, 1.0);
    let depth = -view_pos.z;
    if (!(depth > spu.proj_focal.z && depth < spu.proj_focal.w)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let clip = spu.light_vp * vec4<f32>(world_pos, 1.0);
    if (abs(clip.w) < 1e-6) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.25 || ndc.x > 1.25 || ndc.y < -1.25 || ndc.y > 1.25 || ndc.z < 0.0 || ndc.z > 1.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    var s_mult = max(spu.params.z, 0.2) * lod_scale_boost;
    if (spu.counts.z != 0u && anim_mode == 5u) {
        s_mult *= evaluate_splat_scale_pulse(s.anim_extra, anim_mode, anim_t);
    }
    var sigma = mat3x3<f32>(
        vec3<f32>(s.cov0_color.x, s.cov0_color.y, s.cov0_color.z),
        vec3<f32>(s.cov0_color.y, s.cov1_kind.x,  s.cov1_kind.y),
        vec3<f32>(s.cov0_color.z, s.cov1_kind.y,  s.cov1_kind.z)
    );
    if (!is_world_live) {
        sigma = a_mat * sigma * transpose(a_mat);
    }
    sigma = sigma * (s_mult * s_mult);

    let w_rot = mat3x3<f32>(spu.light_view[0].xyz, spu.light_view[1].xyz, spu.light_view[2].xyz);
    let cov_view = w_rot * sigma * transpose(w_rot);

    let vp_px = max(spu.params.w, 64.0);
    let fx = spu.proj_focal.x;
    let fy = spu.proj_focal.y;
    let is_ortho = spu.params.x > 0.5;
    var j0: vec3<f32>;
    var j1: vec3<f32>;
    if (is_ortho) {
        j0 = vec3<f32>(fx, 0.0, 0.0);
        j1 = vec3<f32>(0.0, -fy, 0.0);
    } else {
        let inv_z = 1.0 / depth;
        let lim_x = 1.3 * (0.5 * vp_px / max(fx, 1e-4));
        let lim_y = 1.3 * (0.5 * vp_px / max(fy, 1e-4));
        let tx = clamp(view_pos.x * inv_z, -lim_x, lim_x);
        let ty = clamp(view_pos.y * inv_z, -lim_y, lim_y);
        j0 = vec3<f32>(fx * inv_z, 0.0, fx * tx * inv_z);
        j1 = vec3<f32>(0.0, -fy * inv_z, -fy * ty * inv_z);
    }

    let a = dot(j0, cov_view * j0) + 0.3;
    let b = dot(j0, cov_view * j1);
    let c = dot(j1, cov_view * j1) + 0.3;
    let det = a * c - b * b;
    if (det <= 1e-6) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let inv_det = 1.0 / det;
    let conic = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);

    let mid = 0.5 * (a + c);
    let disc = sqrt(max(0.0, mid * mid - det));
    let lambda1 = max(1e-4, mid + disc);
    let lambda2 = max(1e-4, mid - disc);
    let r1 = clamp(ceil(2.5 * sqrt(lambda1)), 1.0, 64.0);
    let r2 = clamp(ceil(2.5 * sqrt(lambda2)), 1.0, 64.0);

    let eig_theta = 0.5 * atan2(2.0 * b, a - c);
    let eig_v1 = select(vec2<f32>(cos(eig_theta), sin(eig_theta)), select(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), c > a), abs(b) <= 1e-6 && abs(a - c) <= 1e-6);
    let eig_v2 = vec2<f32>(-eig_v1.y, eig_v1.x);
    let inv_s1 = 1.0 / max(1.8 * sqrt(lambda1), 0.5);
    let inv_s2 = 1.0 / max(1.8 * sqrt(lambda2), 0.5);

    // Tight rotated OBB quad reduces shadow fragment overdraw by 2x-3x
    let corner = QUAD_CORNERS[vid];
    let offset_px = eig_v1 * (corner.x * r1) + eig_v2 * (corner.y * r2);
    let ndc_off = vec2<f32>(offset_px.x / (0.5 * vp_px), -offset_px.y / (0.5 * vp_px));

    var footprint_u = (meta_bits >> 16u) & 7u;
    if (override_meta) {
        footprint_u = (mat.packed_ext.y >> 16u) & 7u;
    }
    if (spu.counts.y > 0u) {
        footprint_u = (spu.counts.y - 1u) & 7u;
    }
    let seed_row = (meta_bits >> 24u) & 3u;

    out.clip_pos = vec4<f32>(ndc.x + ndc_off.x, ndc.y + ndc_off.y, ndc.z, 1.0);
    out.px_offset = offset_px;
    out.conic_opacity = vec4<f32>(conic, opacity);
    out.inv_axes = vec4<f32>(eig_v1 * inv_s1, eig_v2 * inv_s2);
    out.fp_seed = footprint_u | (seed_row << 8u);
    return out;
}

@fragment
fn fs_main(in: VsOut) {
    let d = in.px_offset;
    let conic = in.conic_opacity.xyz;
    let opacity = in.conic_opacity.w;
    let footprint_id = in.fp_seed & 7u;
    let seed_row = (in.fp_seed >> 8u) & 3u;
    let cutoff = spu.params.y;

    if (footprint_id == 0u) {
        let power = -0.5 * (conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y);
        if (power < -3.5 || opacity * exp(power) < cutoff) {
            discard;
        }
    } else {
        let u_local = vec2<f32>(dot(d, in.inv_axes.xy), dot(d, in.inv_axes.zw));
        if (abs(u_local.x) > 1.15 || abs(u_local.y) > 1.15) {
            discard;
        }
        let tile_uv = clamp(u_local / 2.5 + vec2<f32>(0.5), vec2<f32>(0.02), vec2<f32>(0.98));
        let atlas_uv = vec2<f32>((f32(footprint_id) + tile_uv.x) / 8.0, (f32(seed_row) + tile_uv.y) / 4.0);
        let enc_d = textureSampleLevel(footprint_atlas, atlas_sampler, atlas_uv, 0.0).r;
        let sdf_d = (enc_d - 0.5) * 2.0;
        if (sdf_d > 0.02 || opacity < cutoff) {
            discard;
        }
    }
}
