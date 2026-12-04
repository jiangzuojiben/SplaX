// Prepended with `common/pbr_brdf.wgsl` + `common/volume_shadow.wgsl` + `common/vol_splat_math.wgsl`.
// Phase C: Bidirectional 4-Moment MBOIT Volumetric Shadow Write-Back for Track B Volumetric Gaussian Splats!
// - Renders ONLY VolumetricMedia shadow-casting splats into 3 hardware-blended MRT targets (16B/sample <= 32B limit):
//     * RT0 (`Rgba16Float`, BlendOp::Add): unnormalized depth power moments (m1, m2, m3, m4) with exact Gaussian variance!
//     * RT1 (`Rg16Float`,   BlendOp::Add): (b0 = optical depth, 1.0)
//     * RT2 (`Rg16Float`,   BlendOp::Min): (min_z, 1.0 - max_z) -> exact zero-ringing bounds!
// - Supports ALL 3 shadow slot projections:
//     * proj_kind = 0: Directional Sun Ortho (256^2)
//     * proj_kind = 1: Spot Light Perspective (128^2)
//     * proj_kind = 2: Single-Pass Omni Point Octahedral (128^2, Deep Gaussian Shadow Maps)

struct VolSplatShadowUniform {
    // x = slot_idx, y = splat_count, z = anim_enabled, w = pad
    slot_counts: vec4<u32>,
    // x = global_density_scale, y = elapsed_time, z = splat_scale_mult, w = pad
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

@group(0) @binding(0) var<uniform> ssu: VolSplatShadowUniform;
@group(0) @binding(1) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(3) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(4) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(5) var<storage, read> vol_shadow_slots: array<VolShadowSlotGpu>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) slot_uv: vec2<f32>,
    @location(1) @interpolate(flat) world_sigma: vec4<f32>, // xyz = world_pos, w = eff_sigma
    @location(2) @interpolate(flat) prec_w_a: vec3<f32>,    // (P00, P01, P02) in world space
    @location(3) @interpolate(flat) prec_w_b: vec3<f32>,    // (P11, P12, P22) in world space
    @location(4) @interpolate(flat) slot_idx: u32,
};

struct FsOut {
    @location(0) m14_accum: vec4<f32>,
    @location(1) b0_accum: vec2<f32>,
    @location(2) zbounds_min: vec2<f32>,
};

const QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
);

fn eval_vol_anim(pos: vec3<f32>, anim_extra: vec4<f32>, anim_mode: u32, t: f32) -> vec3<f32> {
    let phase = anim_extra.x;
    let speed = anim_extra.y;
    let range = anim_extra.z;
    if (anim_mode == 0u || speed == 0.0 || range == 0.0) {
        return pos;
    }
    let w = t * speed + phase;
    switch (anim_mode) {
        case 1u: { return pos + vec3<f32>(sin(w) * range, cos(w * 0.7) * range * 0.25, cos(w * 0.85) * range * 0.7); }
        case 2u: { return pos + vec3<f32>(0.0, sin(w) * range, 0.0); }
        case 4u: {
            let a = t * speed;
            let c = cos(a);
            let s = sin(a);
            return vec3<f32>(pos.x * c - pos.z * s, pos.y + sin(w) * 0.05, pos.x * s + pos.z * c);
        }
        default: { return pos; }
    }
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    var out: VsOut;
    if (iid >= ssu.slot_counts.y) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let slot_idx = ssu.slot_counts.x;
    if (slot_idx >= arrayLength(&vol_shadow_slots)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let sl = vol_shadow_slots[slot_idx];
    if (sl.slot_meta.z == 0u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let inst_idx = splat_instance_ids[iid];
    let inst = instances[inst_idx];
    let inst_flags = inst.entity_id_flags.z;
    if ((inst_flags & 1u) == 0u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let s = raw_splats[iid];
    let meta_bits = bitcast<u32>(s.cov1_kind.w);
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
    let shading_model = unpack_material_shading_model(mat) & 0xFu;

    let is_vol_media = ((meta_bits & SPLAT_KIND_VOLUMETRIC_MEDIA_BIT) != 0u)
        || ((inst_flags & INSTANCE_FLAG_VOLUMETRIC_MEDIA) != 0u)
        || (shading_model == SHADING_VOLUMETRIC_MEDIA);
    if (!is_vol_media) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    var absorb_scale = 1.0;
    var mat_dens = 1.0;
    if (shading_model == SHADING_VOLUMETRIC_MEDIA) {
        let vflags = (mat.packed_ext.w >> 24u) & 0xFFu;
        // Bit 2 of vflags = cast_vol_shadow
        if ((vflags & 4u) == 0u) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            return out;
        }
        mat_dens = max(mat.base_color_opacity.w, 0.0);
        absorb_scale = clamp(mat.pbr_params.x, 0.05, 8.0);
    }

    var eff_sigma = s.pos_density.w * mat_dens * max(absorb_scale, 0.25) * ssu.params.x;
    if ((inst_flags & 8u) != 0u) {
        eff_sigma = eff_sigma * inst.tint_material.w;
    }
    if (eff_sigma <= 1e-4) {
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
    if (ssu.slot_counts.z != 0u && anim_mode != 0u) {
        world_pos = eval_vol_anim(world_pos, s.anim_extra, anim_mode, ssu.params.y);
    }

    let s_mult = max(ssu.params.z, 0.2);
    var sigma_w = mat3x3<f32>(
        vec3<f32>(s.cov0_color.x, s.cov0_color.y, s.cov0_color.z),
        vec3<f32>(s.cov0_color.y, s.cov1_kind.x,  s.cov1_kind.y),
        vec3<f32>(s.cov0_color.z, s.cov1_kind.y,  s.cov1_kind.z)
    );
    if (!is_world_live) {
        sigma_w = a_mat * sigma_w * transpose(a_mat);
    }
    sigma_w = sigma_w * (s_mult * s_mult);

    // Invert symmetric 3x3 world-space covariance -> precision matrix P_w
    let m00 = sigma_w[0].x + 1e-5;
    let m01 = sigma_w[0].y;
    let m02 = sigma_w[0].z;
    let m11 = sigma_w[1].y + 1e-5;
    let m12 = sigma_w[1].z;
    let m22 = sigma_w[2].z + 1e-5;
    let c00 = m11 * m22 - m12 * m12;
    let c01 = m02 * m12 - m01 * m22;
    let c02 = m01 * m12 - m02 * m11;
    let c11 = m00 * m22 - m02 * m02;
    let c12 = m01 * m02 - m00 * m12;
    let c22 = m00 * m11 - m01 * m01;
    let det3 = m00 * c00 + m01 * c01 + m02 * c02;
    let inv_det3 = 1.0 / max(det3, 1e-10);
    let prec_a = vec3<f32>(c00, c01, c02) * inv_det3;
    let prec_b = vec3<f32>(c11, c12, c22) * inv_det3;

    // Conservative 3-sigma world bounding sphere radius from trace(sigma_w)
    let max_var = max(max(m00, m11), m22);
    let r_world = 2.8 * sqrt(max_var);

    let proj_kind = sl.slot_meta.y;
    var uv_center = vec2<f32>(0.5);
    var uv_half = vec2<f32>(0.0);

    if (proj_kind == 2u) {
        // Single-Pass Omni Octahedral projection (DGSM / Smolder Slide 45)
        let dvec = world_pos - sl.light_pos_range.xyz;
        let dist = length(dvec);
        let range = max(sl.light_pos_range.w, 0.2);
        if (dist >= range + r_world || dist < 0.05) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            return out;
        }
        uv_center = vol_oct_encode(dvec / dist);
        let ang_uv = clamp(r_world / max(dist * 1.4, 0.12), 0.02, 0.45);
        uv_half = vec2<f32>(ang_uv, ang_uv);
    } else {
        // Directional Ortho (`0`) or Spot Perspective (`1`)
        let clip = sl.view_proj * vec4<f32>(world_pos, 1.0);
        if (abs(clip.w) < 1e-5) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            return out;
        }
        let ndc = clip.xyz / clip.w;
        if (ndc.x < -1.5 || ndc.x > 1.5 || ndc.y < -1.5 || ndc.y > 1.5 || ndc.z < -0.2 || ndc.z > 1.1) {
            out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            return out;
        }
        uv_center = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        // Project 3 orthogonal world offsets of length r_world to get tight conservative UV extent
        let vp0 = sl.view_proj[0].xy;
        let vp1 = sl.view_proj[1].xy;
        let vp2 = sl.view_proj[2].xy;
        let rx = (abs(vp0.x) + abs(vp1.x) + abs(vp2.x)) * (r_world / max(abs(clip.w), 0.1)) * 0.5;
        let ry = (abs(vp0.y) + abs(vp1.y) + abs(vp2.y)) * (r_world / max(abs(clip.w), 0.1)) * 0.5;
        let min_uv = 1.5 / max(f32(sl.slot_meta.w), 32.0);
        uv_half = vec2<f32>(clamp(rx, min_uv, 0.65), clamp(ry, min_uv, 0.65));
    }

    let corner = QUAD_CORNERS[vid];
    let slot_uv = uv_center + corner * uv_half;
    let ndc_x = slot_uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - slot_uv.y * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.slot_uv = slot_uv;
    out.world_sigma = vec4<f32>(world_pos, eff_sigma);
    out.prec_w_a = prec_a;
    out.prec_w_b = prec_b;
    out.slot_idx = slot_idx;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let sl = vol_shadow_slots[in.slot_idx];
    let uv = in.slot_uv;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        discard;
    }

    let proj_kind = sl.slot_meta.y;
    var ro: vec3<f32>;
    var rd: vec3<f32>;
    var ray_len: f32;

    if (proj_kind == 2u) {
        ro = sl.light_pos_range.xyz;
        rd = vol_oct_decode(uv);
        ray_len = max(sl.light_pos_range.w, 0.2);
    } else {
        let ndc_x = uv.x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv.y * 2.0;
        let p_near4 = sl.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
        let p_far4 = sl.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
        let p_near = p_near4.xyz / max(abs(p_near4.w), 1e-5);
        let p_far = p_far4.xyz / max(abs(p_far4.w), 1e-5);
        let delta = p_far - p_near;
        ray_len = max(length(delta), 1e-3);
        ro = p_near;
        rd = delta / ray_len;
    }

    // Exact 3D Gaussian analytical optical depth along light ray over [0, ray_len]!
    let eval = vol_splat_ray_eval(
        ro,
        rd,
        in.world_sigma.xyz,
        in.prec_w_a.x,
        in.prec_w_a.y,
        in.prec_w_a.z,
        in.prec_w_b.x,
        in.prec_w_b.y,
        in.prec_w_b.z,
        in.world_sigma.w,
        ray_len
    );
    let tau = eval.y;
    if (tau < 1e-4) {
        discard;
    }
    let t_max = clamp(eval.z, 0.0, ray_len);
    let s_r = eval.w;

    var z01: f32;
    var sz: f32;
    if (proj_kind == 1u) {
        // Exact perspective NDC Z and depth spread for Spot lights!
        let wpos = ro + rd * t_max;
        let clip = sl.view_proj * vec4<f32>(wpos, 1.0);
        z01 = clamp(clip.z / max(abs(clip.w), 1e-5), 0.0, 1.0);
        let wplus = ro + rd * min(t_max + s_r, ray_len);
        let cplus = sl.view_proj * vec4<f32>(wplus, 1.0);
        let zplus = clamp(cplus.z / max(abs(cplus.w), 1e-5), 0.0, 1.0);
        sz = clamp(abs(zplus - z01), 0.002, 0.25);
    } else {
        z01 = clamp(t_max / ray_len, 0.0, 1.0);
        sz = clamp(s_r / ray_len, 0.002, 0.25);
    }

    // Exact raw moments of 1D Gaussian N(z01, sz^2) scaled by optical depth tau!
    let z2 = z01 * z01;
    let sz2 = sz * sz;
    let m1 = tau * z01;
    let m2 = tau * (z2 + sz2);
    let m3 = tau * (z2 * z01 + 3.0 * z01 * sz2);
    let m4 = tau * (z2 * z2 + 6.0 * z2 * sz2 + 3.0 * sz2 * sz2);

    let zmin = clamp(z01 - 2.0 * sz, 0.0, 1.0);
    let zmax = clamp(z01 + 2.0 * sz, 0.0, 1.0);

    var out: FsOut;
    out.m14_accum = vec4<f32>(m1, m2, m3, m4);
    out.b0_accum = vec2<f32>(tau, 1.0);
    out.zbounds_min = vec2<f32>(zmin, 1.0 - zmax);
    return out;
}
