// Prepended with `common/pbr_brdf.wgsl`.
// P2: 32-byte Compact Static Splat Projection (`SplatCompact32B`, 50% VRAM & read bandwidth vs 64B `SplatGpu`).
// Shares exact `project_bgl` (8/8 SB) and emits identical `ProjectedSplat` records so all downstream passes
// (P0 PBR sideband, P1 2DGS VisBuffer + GStex, Radix Sort, Early-Z, GI) work with zero changes!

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

// Exact 32-byte match with Rust `engine_splat::types::SplatCompact32B`
struct SplatCompact32B {
    px: f32,
    py: f32,
    pz: f32,
    cov01: u32,           // f16x2 (xx, xy)
    cov23: u32,           // f16x2 (xz, yy)
    cov45: u32,           // f16x2 (yz, zz)
    rgba_density: u32,    // r8 | g8<<8 | b8<<16 | opacity8<<24
    oct10_mat_flags: u32, // oct10_x(10b) | oct10_y(10b) | local_mat(11b) | hard_disc(1b)
};

struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>,
    tint_material: vec4<f32>,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct DualDrawIndirectArgs {
    opaque: DrawIndirectArgs,
    vol: DrawIndirectArgs,
    opaque_earlyz: DrawIndirectArgs,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<storage, read> compact_splats: array<SplatCompact32B>;
@group(0) @binding(3) var<storage, read_write> projected: array<ProjectedSplat>;
@group(0) @binding(4) var<storage, read_write> sort_keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> sort_vals: array<u32>;
@group(0) @binding(6) var<storage, read_write> draw_indirect: DualDrawIndirectArgs;
@group(0) @binding(7) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(8) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(9) var<storage, read> materials: array<MaterialGpu>;

const PROJ_FLAG_WORLD_LIVE: u32 = 1u << 23u;

var<workgroup> wg_cnt_earlyz: atomic<u32>;
var<workgroup> wg_cnt_translucent: atomic<u32>;
var<workgroup> wg_cnt_vol: atomic<u32>;

fn c32_srgb_to_linear(s: f32) -> f32 {
    if (s <= 0.04045) {
        return s / 12.92;
    }
    return pow((s + 0.055) / 1.055, 2.4);
}

fn c32_unpack_oct10_normal(bits: u32) -> vec3<f32> {
    let qx = clamp((f32(bits & 0x3FFu) - 511.0) * (1.0 / 511.0), -1.0, 1.0);
    let qy = clamp((f32((bits >> 10u) & 0x3FFu) - 511.0) * (1.0 / 511.0), -1.0, 1.0);
    var vx = qx;
    var vy = qy;
    let vz = 1.0 - abs(vx) - abs(vy);
    if (vz < 0.0) {
        let fx = (1.0 - abs(vy)) * select(-1.0, 1.0, vx >= 0.0);
        let fy = (1.0 - abs(vx)) * select(-1.0, 1.0, vy >= 0.0);
        vx = fx;
        vy = fy;
    }
    let n = vec3<f32>(vx, vy, vz);
    return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-6);
}

fn c32_encode_radial_key(view_pos: vec3<f32>, is_ortho: bool, is_unified_translucent: bool) -> u32 {
    let metric = select(length(view_pos), -view_pos.z, is_ortho);
    let dist_bits = bitcast<u32>(max(metric, 1e-6));
    let inv_31 = min((~dist_bits) & 0x7FFFFFFFu, 0x7FFFFFFDu);
    return select(inv_31, 0x80000000u | inv_31, is_unified_translucent);
}

fn project_one_compact32(idx: u32) -> u32 {
    let s = compact_splats[idx];
    let inst_idx = splat_instance_ids[idx];
    if (inst_idx >= arrayLength(&instances)) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }
    let inst = instances[inst_idx];
    let inst_flags = inst.entity_id_flags.z;
    if ((inst_flags & 1u) == 0u) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }

    let local_slot = (s.oct10_mat_flags >> 20u) & 0x7FFu;
    var mat_id = inst.entity_id_flags.w;
    if ((inst_flags & 16u) != 0u) {
        mat_id = mat_id + local_slot;
    }
    if (mat_id >= arrayLength(&materials)) {
        mat_id = 0u;
    }
    let mat = materials[mat_id];
    let mat_flags = (mat.packed_ext.x >> 30u) & 0x3u;
    let mat_ext_flags = (mat.packed_ext.z >> 16u) & 0xFFFFu;
    let override_meta = (mat_ext_flags & 1u) != 0u;
    let pixel_override = mat_flags & 1u;
    let mat_tint_override = (mat_flags & 2u) != 0u;
    let shading_model = unpack_material_shading_model(mat) & 0xFu;

    var opacity = f32((s.rgba_density >> 24u) & 0xFFu) * (1.0 / 255.0);
    if ((inst_flags & 8u) != 0u) {
        opacity = clamp(opacity * inst.tint_material.w, 0.0, 1.0);
    } else if (override_meta) {
        opacity = clamp(mat.base_color_opacity.w, 0.0, 1.0);
    }
    if (!(opacity > 0.001)) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }

    var normal = c32_unpack_oct10_normal(s.oct10_mat_flags);
    let is_world_live = (inst_flags & 2u) != 0u;
    var world_pos = vec3<f32>(s.px, s.py, s.pz);
    let a_mat = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    if (!is_world_live) {
        world_pos = (inst.model * vec4<f32>(world_pos, 1.0)).xyz;
        let cof0 = cross(a_mat[1], a_mat[2]);
        let cof1 = cross(a_mat[2], a_mat[0]);
        let cof2 = cross(a_mat[0], a_mat[1]);
        let det_a = dot(a_mat[0], cof0);
        let wn = select(a_mat * normal, (mat3x3<f32>(cof0, cof1, cof2) * normal) / det_a, abs(det_a) > 1e-12);
        normal = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn), dot(wn, wn) > 1e-12);
    }

    let view_pos = cam.view * vec4<f32>(world_pos, 1.0);
    let depth = -view_pos.z;
    if (!(depth > cam.params.y && depth < cam.params.z)) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }
    let clip = cam.proj * view_pos;
    if (abs(clip.w) < 1e-6) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.35 || ndc.x > 1.35 || ndc.y < -1.35 || ndc.y > 1.35 || ndc.z < 0.0 || ndc.z > 1.0) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }

    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = cam.viewport_focal.z;
    let fy = cam.viewport_focal.w;
    let is_ortho = cam.params.x > 0.5;
    let pixel_snap = cam.params.w > 0.5;
    let s2 = style.splat_params.x * style.splat_params.x;

    let c01 = unpack2x16float(s.cov01);
    let c23 = unpack2x16float(s.cov23);
    let c45 = unpack2x16float(s.cov45);
    let sigma = mat3x3<f32>(
        vec3<f32>(c01.x, c01.y, c23.x),
        vec3<f32>(c01.y, c23.y, c45.x),
        vec3<f32>(c23.x, c45.x, c45.y)
    );
    let w_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    var m_va = w_rot * a_mat;
    if (is_world_live) {
        m_va = w_rot;
    }
    let cov_view = (m_va * sigma * transpose(m_va)) * s2;

    var j0: vec3<f32>;
    var j1: vec3<f32>;
    if (is_ortho) {
        j0 = vec3<f32>(fx, 0.0, 0.0);
        j1 = vec3<f32>(0.0, -fy, 0.0);
    } else {
        let inv_z = 1.0 / depth;
        let lim_x = 1.3 * (0.5 * vw / max(fx, 1e-4));
        let lim_y = 1.3 * (0.5 * vh / max(fy, 1e-4));
        let tx = clamp(view_pos.x * inv_z, -lim_x, lim_x);
        let ty = clamp(view_pos.y * inv_z, -lim_y, lim_y);
        j0 = vec3<f32>(fx * inv_z, 0.0, fx * tx * inv_z);
        j1 = vec3<f32>(0.0, -fy * inv_z, -fy * ty * inv_z);
    }

    let a0 = dot(j0, cov_view * j0);
    let b = dot(j0, cov_view * j1);
    let c0 = dot(j1, cov_view * j1);
    let det_raw = max(a0 * c0 - b * b, 0.0);

    var eff_footprint = select(0u, 1u, (s.oct10_mat_flags & (1u << 31u)) != 0u);
    if (override_meta) {
        eff_footprint = (mat.packed_ext.y >> 16u) & 7u;
    }
    let override_fp = u32(style.splat_params.y);
    if (override_fp > 0u && pixel_override == 0u) {
        eff_footprint = (override_fp - 1u) & 7u;
    }

    let raw_opacity = opacity;
    let alpha_mode = resolve_splat_alpha_mode(inst_flags, mat, raw_opacity, pixel_override);
    let bayer_alpha = alpha_mode == ALPHA_MODE_BAYER_DITHER;
    let is_surface_translucent = alpha_mode == ALPHA_MODE_TRANSLUCENT;
    let is_mask_mode = alpha_mode == ALPHA_MODE_MASK;
    let mask_cutoff = select(0.14, clamp(unpack_material_alpha_cutoff(mat), 0.01, 0.99), is_mask_mode);
    let lowpass_var = select(0.3, 0.08333333, eff_footprint == 0u);
    let a = a0 + lowpass_var;
    let c = c0 + lowpass_var;
    let det = a * c - b * b;
    if (det <= 1e-6) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }
    if (!bayer_alpha) {
        let mip_comp = sqrt(clamp(det_raw / max(det, 1e-6), 0.05, 1.0));
        opacity = opacity * mip_comp;
        let op_cull = select(mask_cutoff, 0.004, is_surface_translucent);
        if (opacity < op_cull) {
            projected[idx].center_depth_radius = vec4<f32>(0.0);
            return 0u;
        }
    }

    let inv_det = 1.0 / det;
    let conic = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);
    let mid = 0.5 * (a + c);
    let disc = sqrt(max(0.0, mid * mid - det));
    let lambda1 = max(1e-4, mid + disc);
    let lambda2 = max(1e-4, mid - disc);

    var radius_px = 1.0;
    if (eff_footprint > 0u) {
        radius_px = clamp(ceil(1.22 * max(1.85 * sqrt(lambda1), 0.5)), 1.0, 96.0);
    } else {
        let alpha_min = select(
            select(select(0.135, mask_cutoff * 0.95, is_mask_mode), 0.030, bayer_alpha),
            0.004,
            is_surface_translucent
        );
        let sigma_cut = clamp(sqrt(2.0 * log(max(opacity / alpha_min, 1.0))), 0.65, 3.0);
        radius_px = clamp(ceil(sigma_cut * sqrt(lambda1)), 1.0, 96.0);
    }

    let eig_theta = 0.5 * atan2(2.0 * b, a - c);
    let cov_tr = max(a + c, 1e-6);
    let eig_iso = abs(b) <= 1e-4 * cov_tr && abs(a - c) <= 1e-4 * cov_tr;
    let eig_v1 = select(vec2<f32>(cos(eig_theta), sin(eig_theta)), vec2<f32>(1.0, 0.0), eig_iso);
    let eig_v2 = vec2<f32>(-eig_v1.y, eig_v1.x);
    let inv_axes = vec4<f32>(
        eig_v1 / max(1.85 * sqrt(lambda1), 0.5),
        eig_v2 / max(1.85 * sqrt(lambda2), 0.5)
    );

    var center_px = vec2<f32>((ndc.x * 0.5 + 0.5) * vw, (0.5 - ndc.y * 0.5) * vh);
    if (pixel_snap) {
        center_px = floor(center_px) + vec2<f32>(0.5, 0.5);
    }
    if (center_px.x + radius_px < 0.0 || center_px.x - radius_px > vw ||
        center_px.y + radius_px < 0.0 || center_px.y - radius_px > vh) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }

    var r = c32_srgb_to_linear(f32(s.rgba_density & 0xFFu) / 255.0);
    var g = c32_srgb_to_linear(f32((s.rgba_density >> 8u) & 0xFFu) / 255.0);
    var b_col = c32_srgb_to_linear(f32((s.rgba_density >> 16u) & 0xFFu) / 255.0);
    if ((inst_flags & 4u) != 0u) {
        r = inst.tint_material.x;
        g = inst.tint_material.y;
        b_col = inst.tint_material.z;
    } else if (mat_tint_override) {
        r = mat.base_color_opacity.x;
        g = mat.base_color_opacity.y;
        b_col = mat.base_color_opacity.z;
    }

    let outline_group_u = select(0u, mat.packed_ext.z & 0xFFFFu, override_meta);
    let footprint_u = eff_footprint;
    let mask_q6 = select(0u, clamp(u32(round(mask_cutoff * 63.0)), 1u, 63u), is_mask_mode);
    let packed_raster_meta = (outline_group_u & 0x7FFFu) | (footprint_u << 16u) | (mask_q6 << 26u);

    let rough_u8 = u32(round(clamp(mat.pbr_params.y, 0.04, 1.0) * 255.0)) & 0xFFu;
    let metal_u8 = u32(round(clamp(mat.pbr_params.x, 0.0, 1.0) * 255.0)) & 0xFFu;
    let ao_u8 = u32(round(clamp(mat.pbr_params.w, 0.0, 1.0) * 255.0)) & 0xFFu;
    let palette_mode = unpack_material_palette_mode(mat) & 0x3u;
    let pbr_packed = rough_u8 | (metal_u8 << 8u) | (ao_u8 << 16u) | (shading_model << 24u);
    let tint_flag = select(0u, PROJ_FLAG_TINT_OVERRIDDEN, ((inst_flags & 4u) != 0u) || mat_tint_override);
    let world_live_flag = select(0u, PROJ_FLAG_WORLD_LIVE, is_world_live);
    let bayer_flag = select(0u, PROJ_FLAG_BAYER_ALPHA, bayer_alpha);
    let trans_flag = select(0u, PROJ_FLAG_TRANSLUCENT_BLEND, is_surface_translucent);
    let outline_flags = (outline_group_u & 0x7FFFu)
        | bayer_flag
        | (palette_mode << 16u)
        | (pixel_override << 18u)
        | tint_flag
        | world_live_flag
        | trans_flag;
    let crisp_nrm_bit = select(0u, 0x40000000u, (inst_flags & 64u) != 0u);

    projected[idx] = ProjectedSplat(
        vec4<f32>(center_px.x, center_px.y, depth, radius_px),
        vec4<f32>(conic.x, conic.y, conic.z, opacity),
        vec4<f32>(r, g, b_col, bitcast<f32>(idx)),
        vec4<f32>(normal.x, normal.y, normal.z, bitcast<f32>(packed_raster_meta)),
        inv_axes,
        vec4<u32>((inst_idx + 1u) | crisp_nrm_bit, mat_id, pbr_packed, outline_flags)
    );

    if (is_surface_translucent) {
        sort_keys[idx] = c32_encode_radial_key(view_pos.xyz, is_ortho, true);
        sort_vals[idx] = idx;
        return 3u;
    }
    let earlyz_enabled = (style.counts_debug.w & 2u) != 0u;
    if (earlyz_enabled) {
        sort_keys[idx] = 0xFFFFFFFEu;
        sort_vals[idx] = idx;
        return 1u;
    }
    sort_keys[idx] = c32_encode_radial_key(view_pos.xyz, is_ortho, false);
    sort_vals[idx] = idx;
    return 2u;
}

@compute @workgroup_size(256)
fn cs_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        atomicStore(&wg_cnt_earlyz, 0u);
        atomicStore(&wg_cnt_translucent, 0u);
        atomicStore(&wg_cnt_vol, 0u);
    }
    workgroupBarrier();

    let idx = gid.x;
    let padded_n = style.counts_debug.y;
    var kind = 0u;
    if (idx < padded_n) {
        sort_keys[idx] = 0xFFFFFFFFu;
        sort_vals[idx] = idx;
        if (idx < style.counts_debug.x) {
            kind = project_one_compact32(idx);
        }
    }
    if (kind == 1u) {
        atomicAdd(&wg_cnt_earlyz, 1u);
    } else if (kind == 2u) {
        atomicAdd(&wg_cnt_translucent, 1u);
    } else if (kind == 3u) {
        atomicAdd(&wg_cnt_vol, 1u);
    }
    workgroupBarrier();

    if (lid == 0u) {
        let n_ez = atomicLoad(&wg_cnt_earlyz);
        if (n_ez > 0u) {
            atomicAdd(&draw_indirect.opaque_earlyz.instance_count, n_ez);
        }
        let n_tr = atomicLoad(&wg_cnt_translucent);
        if (n_tr > 0u) {
            atomicAdd(&draw_indirect.opaque.instance_count, n_tr);
        }
        let n_vol = atomicLoad(&wg_cnt_vol);
        if (n_vol > 0u) {
            atomicAdd(&draw_indirect.vol.instance_count, n_vol);
        }
    }
}
