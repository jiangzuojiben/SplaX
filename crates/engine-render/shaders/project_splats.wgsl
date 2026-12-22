// Prepended with `common/pbr_brdf.wgsl` (provides `MaterialGpu` and constants).

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,       // xyz = eye, w = elapsed_time
    viewport_focal: vec4<f32>, // xy = virt_w, virt_h; zw = focal_x/sx, focal_y/sy
    params: vec4<f32>,         // x = is_ortho, y = near, z = far, w = pixel_snap
};

struct StyleUniform {
    // x = splat_scale_mult, y = footprint_override (0=per-splat, 1..8=forced), z = softness, w = bayer_alpha_dither
    splat_params: vec4<f32>,
    // xyz = sun_dir (normalized), w = relight_strength
    sun_relight: vec4<f32>,
    // xyz = background linear rgb, w = ambient_strength
    bg_ambient: vec4<f32>,
    // x = dither_mode, y = dither_strength, z = outline_enabled, w = outline_depth_thresh
    post_params: vec4<f32>,
    // xyz = outline_color linear rgb, w = outline_normal_thresh
    outline_color_norm: vec4<f32>,
    // x = total_splats, y = padded_splats, z = debug_mode, w = anim_enabled
    counts_debug: vec4<u32>,
    // xyz = sun tint linear rgb, w = 1.0
    sun_color: vec4<f32>,
};

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct GpuInstance {
    model: mat4x4<f32>,
    entity_id_flags: vec4<u32>, // [ent_lo, ent_hi, flags, base_material_id]
    tint_material: vec4<f32>,   // [tint_lin_r, tint_lin_g, tint_lin_b, opacity_mult]
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    // x = instance_idx + 1, y = material_id, z = pbr_packed_u32, w = outline_group_id | (palette_mode<<16) | (pixel_override<<18)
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
// 8/8 storage buffers (exact WebGPU Limits::default() budget)
@group(0) @binding(2) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read_write> projected: array<ProjectedSplat>;
@group(0) @binding(4) var<storage, read_write> sort_keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> sort_vals: array<u32>;
@group(0) @binding(6) var<storage, read_write> draw_indirect: DualDrawIndirectArgs;
@group(0) @binding(7) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(8) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(9) var<storage, read> materials: array<MaterialGpu>;

fn srgb_to_linear_scalar(s: f32) -> f32 {
    if (s <= 0.04045) {
        return s / 12.92;
    }
    return pow((s + 0.055) / 1.055, 2.4);
}

fn unpack_snorm8(byte_val: u32) -> f32 {
    let signed_val = i32(byte_val << 24u) >> 24;
    return clamp(f32(signed_val) / 127.0, -1.0, 1.0);
}

// P0: Exact match to Rust `pack_normal_oct12_raw_anim` (zero-centered 12-bit snorm in 0..=4094).
fn unpack_oct12_normal(bits: u32) -> vec3<f32> {
    let qx = clamp((f32(bits & 0xFFFu) - 2047.0) * (1.0 / 2047.0), -1.0, 1.0);
    let qy = clamp((f32((bits >> 12u) & 0xFFFu) - 2047.0) * (1.0 / 2047.0), -1.0, 1.0);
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

fn encode_back_to_front_radial_key(view_pos: vec3<f32>, is_ortho: bool, is_unified_translucent: bool) -> u32 {
    // Perspective: radial Euclidean distance `length(view_pos)` is strictly invariant under pure camera
    // rotation, eliminating view-rotation popping without stochastic jitter or temporal accumulation.
    // Orthographic: parallel view depth `-view_pos.z`.
    // Bit 31 = 0: legacy opaque sorted [0..opaque_count) (only when Early-Z is disabled / CpuCounting).
    // Bit 31 = 1: unified back-to-front translucent bucket (Surface Translucent + VolumetricMedia together!),
    // clamping to 0x7FFFFFFDu keeps keys <= 0xFFFFFFFDu (0xFFFFFFFEu = Opaque-EarlyZ, 0xFFFFFFFFu = culled).
    let metric = select(length(view_pos), -view_pos.z, is_ortho);
    let dist_bits = bitcast<u32>(max(metric, 1e-6));
    let inv_dist_31 = min((~dist_bits) & 0x7FFFFFFFu, 0x7FFFFFFDu);
    return select(inv_dist_31, 0x80000000u | inv_dist_31, is_unified_translucent);
}

const PROJ_FLAG_HAS_SPLAT_ANIM: u32 = 1u << 22u;
const PROJ_FLAG_WORLD_LIVE: u32 = 1u << 23u;

var<workgroup> wg_cnt_earlyz: atomic<u32>;
var<workgroup> wg_cnt_translucent: atomic<u32>;
var<workgroup> wg_cnt_vol: atomic<u32>;

// Returns: 0u = culled, 1u = opaque_earlyz, 2u = translucent/sorted, 3u = vol_media
fn project_one_splat(idx: u32) -> u32 {
    let s = raw_splats[idx];
    let inst_idx = splat_instance_ids[idx];
    if (inst_idx >= arrayLength(&instances)) {
        projected[idx].center_depth_radius = vec4<f32>(0.0);
        return 0u;
    }
    let inst = instances[inst_idx];
    let inst_flags = inst.entity_id_flags.z;
    // Bit 0: INSTANCE_FLAG_ACTIVE
    if ((inst_flags & 1u) == 0u) {
        projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return 0u;
    }

    // Resolve MaterialGpu slot once per splat (O(1) live PBR & pixel overrides)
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
    let mat_flags = (mat.packed_ext.x >> 30u) & 0x3u;
    let mat_ext_flags = (mat.packed_ext.z >> 16u) & 0xFFFFu;
    let override_meta = (mat_ext_flags & 1u) != 0u;
    let pixel_override = mat_flags & 1u;
    let mat_tint_override = (mat_flags & 2u) != 0u;
    let shading_model = unpack_material_shading_model(mat) & 0xFu;

    let has_vol_kind_bit = (meta_bits & SPLAT_KIND_VOLUMETRIC_MEDIA_BIT) != 0u;
    let is_vol_media = has_vol_kind_bit
        || ((inst_flags & INSTANCE_FLAG_VOLUMETRIC_MEDIA) != 0u)
        || (shading_model == SHADING_VOLUMETRIC_MEDIA);

    var opacity = s.pos_density.w;
    if (is_vol_media) {
        let mat_dens = select(1.0, max(mat.base_color_opacity.w, 0.0), shading_model == SHADING_VOLUMETRIC_MEDIA);
        opacity = clamp(opacity * mat_dens, 0.0, 64.0);
        if ((inst_flags & 8u) != 0u) {
            opacity = clamp(opacity * inst.tint_material.w, 0.0, 64.0);
        }
    } else if ((inst_flags & 8u) != 0u) {
        opacity = clamp(opacity * inst.tint_material.w, 0.0, 1.0);
    } else if (override_meta) {
        opacity = clamp(mat.base_color_opacity.w, 0.0, 1.0);
    }
    if (!(opacity > 0.001)) {
        projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return 0u;
    }

    let normal_anim_bits = bitcast<u32>(s.anim_extra.w);
    let anim_mode = (normal_anim_bits >> 24u) & 0xFFu;
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    if (!is_vol_media) {
        if ((inst_flags & 256u) != 0u) {
            normal = unpack_oct12_normal(normal_anim_bits);
        } else {
            let nx = unpack_snorm8(normal_anim_bits & 0xFFu);
            let ny = unpack_snorm8((normal_anim_bits >> 8u) & 0xFFu);
            let nz = unpack_snorm8((normal_anim_bits >> 16u) & 0xFFu);
            normal = vec3<f32>(nx, ny, nz);
            if (dot(normal, normal) < 1e-4) {
                normal = vec3<f32>(0.0, 1.0, 0.0);
            } else {
                normal = normalize(normal);
            }
        }
    }

    let is_world_live = (inst_flags & 2u) != 0u;
    var world_pos = s.pos_density.xyz;
    let a_mat = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    if (!is_world_live) {
        world_pos = (inst.model * vec4<f32>(world_pos, 1.0)).xyz;
        if (!is_vol_media) {
            let cof0 = cross(a_mat[1], a_mat[2]);
            let cof1 = cross(a_mat[2], a_mat[0]);
            let cof2 = cross(a_mat[0], a_mat[1]);
            let det_a = dot(a_mat[0], cof0);
            var wn: vec3<f32>;
            if (abs(det_a) > 1e-12) {
                wn = (mat3x3<f32>(cof0, cof1, cof2) * normal) / det_a;
            } else {
                wn = a_mat * normal;
            }
            if (dot(wn, wn) > 1e-12) {
                normal = normalize(wn);
            } else {
                normal = vec3<f32>(0.0, 1.0, 0.0);
            }
        }
    }

    if ((style.counts_debug.w & 1u) != 0u) {
        world_pos = evaluate_splat_animation(world_pos, s.anim_extra, anim_mode, cam.eye_time.w);
    }

    let view_pos = cam.view * vec4<f32>(world_pos, 1.0);
    let depth = -view_pos.z;
    let near = cam.params.y;
    let far = cam.params.z;
    if (!(depth > near && depth < far)) {
        projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return 0u;
    }

    let clip = cam.proj * view_pos;
    if (abs(clip.w) < 1e-6) {
        projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return 0u;
    }
    let ndc = clip.xyz / clip.w;
    let ndc_lim = select(1.35, 1.85, is_vol_media);
    if (ndc.x < -ndc_lim || ndc.x > ndc_lim || ndc.y < -ndc_lim || ndc.y > ndc_lim || ndc.z < 0.0 || ndc.z > 1.0) {
        projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return 0u;
    }

    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = cam.viewport_focal.z;
    let fy = cam.viewport_focal.w;
    let is_ortho = cam.params.x > 0.5;
    let pixel_snap = cam.params.w > 0.5;

    var scale_mult = style.splat_params.x;
    if ((style.counts_debug.w & 1u) != 0u && anim_mode == 5u) {
        scale_mult *= evaluate_splat_scale_pulse(s.anim_extra, anim_mode, cam.eye_time.w);
    }
    let s2 = scale_mult * scale_mult;

    let sigma = mat3x3<f32>(
        vec3<f32>(s.cov0_color.x, s.cov0_color.y, s.cov0_color.z),
        vec3<f32>(s.cov0_color.y, s.cov1_kind.x,  s.cov1_kind.y),
        vec3<f32>(s.cov0_color.z, s.cov1_kind.y,  s.cov1_kind.z)
    );
    let w_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    var m_va = w_rot;
    if (!is_world_live) {
        m_va = w_rot * a_mat;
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

    var eff_footprint = (meta_bits >> 16u) & 7u;
    if (override_meta) {
        eff_footprint = (mat.packed_ext.y >> 16u) & 7u;
    }
    let override_fp = u32(style.splat_params.y);
    if (override_fp > 0u && pixel_override == 0u) {
        eff_footprint = (override_fp - 1u) & 7u;
    }

    let mid_raw = 0.5 * (a0 + c0);
    let disc_raw = sqrt(max(0.0, mid_raw * mid_raw - det_raw));
    let s1_raw = sqrt(max(1e-6, mid_raw + disc_raw));
    let s2_raw = sqrt(max(1e-6, mid_raw - disc_raw));

    let raw_opacity = opacity;
    let alpha_mode = select(
        resolve_splat_alpha_mode(inst_flags, mat, raw_opacity, pixel_override),
        ALPHA_MODE_TRANSLUCENT,
        is_vol_media
    );
    let bayer_alpha = (!is_vol_media) && (alpha_mode == ALPHA_MODE_BAYER_DITHER);
    let is_surface_translucent = (!is_vol_media) && (alpha_mode == ALPHA_MODE_TRANSLUCENT);
    let is_mask_mode = (!is_vol_media) && (alpha_mode == ALPHA_MODE_MASK);
    let mask_cutoff = select(0.14, clamp(unpack_material_alpha_cutoff(mat), 0.01, 0.99), is_mask_mode);
    // Analytic pixel-cell coverage integral for elongated / sub-pixel SoftGaussians (s2_raw < 0.65 px):
    // preserves true un-bloated width & energy without +0.3 px^2 fattening or diagonal bead breakup!
    let analytic_cell = (!is_vol_media) && (eff_footprint == 0u) && (s2_raw < 0.65);

    var conic = vec3<f32>(0.0);
    var radius_px = 1.0;
    var inv_axes = vec4<f32>(1.0, 0.0, 0.0, 1.0);

    if (analytic_cell) {
        let peak_cov = min(1.0, 2.5066283 * s2_raw) * min(1.0, 2.5066283 * s1_raw);
        let eff_peak = raw_opacity * peak_cov;
        let cull_min = select(
            select(select(0.10, mask_cutoff * 0.85, is_mask_mode), 0.025, bayer_alpha),
            0.004,
            is_surface_translucent
        );
        if (eff_peak < cull_min) {
            projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return 0u;
        }
        let eig_theta = 0.5 * atan2(2.0 * b, a0 - c0);
        let cov_tr0 = max(a0 + c0, 1e-6);
        let eig_iso0 = abs(b) <= 1e-4 * cov_tr0 && abs(a0 - c0) <= 1e-4 * cov_tr0;
        let eig_v1 = select(vec2<f32>(cos(eig_theta), sin(eig_theta)), vec2<f32>(1.0, 0.0), eig_iso0);
        let eig_v2 = vec2<f32>(-eig_v1.y, eig_v1.x);

        let inv_s1 = 1.0 / max(1.85 * s1_raw, 1e-3);
        let inv_s2 = 1.0 / max(1.85 * s2_raw, 1e-3);
        inv_axes = vec4<f32>(eig_v1 * inv_s1, eig_v2 * inv_s2);

        let alpha_min = cull_min;
        let sigma_cut = clamp(sqrt(2.0 * log(max(eff_peak / alpha_min, 1.0))), 0.75, 3.0);
        radius_px = clamp(ceil(sigma_cut * s1_raw + 0.71), 1.0, 96.0);

        // Keep stable fallback conic for secondary passes (e.g. normal EWA) while fragment runs analytic integral
        let a_fb = a0 + 0.08333333;
        let c_fb = c0 + 0.08333333;
        let inv_det_fb = 1.0 / max(a_fb * c_fb - b * b, 1e-6);
        conic = vec3<f32>(c_fb * inv_det_fb, -b * inv_det_fb, a_fb * inv_det_fb);
    } else {
        // Exact pixel-box variance (+1/12) for wide SoftGaussians matches analytic erf seamlessly at s2=0.65;
        // SDF footprints & volumetric media retain +0.3 stability floor.
        let lowpass_var = select(0.3, 0.08333333, (!is_vol_media) && (eff_footprint == 0u));
        let a = a0 + lowpass_var;
        let c = c0 + lowpass_var;
        let det = a * c - b * b;
        if (det <= 1e-6) {
            projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return 0u;
        }
        if (!is_vol_media && !bayer_alpha) {
            let mip_comp = sqrt(clamp(det_raw / max(det, 1e-6), 0.05, 1.0));
            opacity = opacity * mip_comp;
            let op_cull = select(mask_cutoff, 0.004, is_surface_translucent);
            if (opacity < op_cull) {
                projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                return 0u;
            }
        }

        let inv_det = 1.0 / det;
        conic = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);

        let mid = 0.5 * (a + c);
        let disc = sqrt(max(0.0, mid * mid - det));
        let lambda1 = max(1e-4, mid + disc);
        let lambda2 = max(1e-4, mid - disc);

        if (is_vol_media) {
            radius_px = clamp(ceil(3.0 * sqrt(lambda1)), 1.0, 256.0);
        } else if (eff_footprint > 0u) {
            // HardDisc / SDF footprint atlas discards outside |u_local| > 1.2 (where u_local = d / max(1.85*sqrt(lambda), 0.5))
            radius_px = clamp(ceil(1.22 * max(1.85 * sqrt(lambda1), 0.5)), 1.0, 96.0);
        } else {
            // Exact opacity-adaptive Gaussian cutoff matching fragment alpha discard threshold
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

        let inv_s1 = 1.0 / max(1.85 * sqrt(lambda1), 0.5);
        let inv_s2 = 1.0 / max(1.85 * sqrt(lambda2), 0.5);
        inv_axes = vec4<f32>(eig_v1 * inv_s1, eig_v2 * inv_s2);
    }

    var center_px = vec2<f32>(
        (ndc.x * 0.5 + 0.5) * vw,
        (0.5 - ndc.y * 0.5) * vh
    );
    if (pixel_snap) {
        center_px = floor(center_px) + vec2<f32>(0.5, 0.5);
    }

    if (center_px.x + radius_px < 0.0 || center_px.x - radius_px > vw ||
        center_px.y + radius_px < 0.0 || center_px.y - radius_px > vh) {
        projected[idx].center_depth_radius = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return 0u;
    }

    // Unpack baked sRGB color + ramp_id, then apply live MaterialGpu / instance overrides
    let col_bits = bitcast<u32>(s.cov0_color.w);
    var r = srgb_to_linear_scalar(f32(col_bits & 0xFFu) / 255.0);
    var g = srgb_to_linear_scalar(f32((col_bits >> 8u) & 0xFFu) / 255.0);
    var b_col = srgb_to_linear_scalar(f32((col_bits >> 16u) & 0xFFu) / 255.0);
    var ramp_u = (col_bits >> 24u) & 0xFu;

    var outline_group_u = meta_bits & 0xFFFFu;
    var footprint_u = (meta_bits >> 16u) & 7u;
    let seed_row = (meta_bits >> 24u) & 3u;

    if (override_meta) {
        outline_group_u = mat.packed_ext.z & 0xFFFFu;
        footprint_u = (mat.packed_ext.y >> 16u) & 7u;
        let ov_ramp = (mat.packed_ext.y >> 20u) & 0xFu;
        if (ov_ramp > 0u || (inst_flags & 8u) == 0u) {
            ramp_u = ov_ramp;
        }
    }
    if ((inst_flags & 4u) != 0u) {
        r = inst.tint_material.x;
        g = inst.tint_material.y;
        b_col = inst.tint_material.z;
    } else if (mat_tint_override) {
        r = mat.base_color_opacity.x;
        g = mat.base_color_opacity.y;
        b_col = mat.base_color_opacity.z;
    }

    if (is_vol_media) {
        // Compute exact symmetric 3x3 view-space precision matrix P_v = inv(cov_view)
        // for perspective-exact Vol3DGS + Condor erf analytical 1D Gaussian ray integration!
        let m00 = cov_view[0].x + 1e-5;
        let m01 = cov_view[0].y;
        let m02 = cov_view[0].z;
        let m11 = cov_view[1].y + 1e-5;
        let m12 = cov_view[1].z;
        let m22 = cov_view[2].z + 1e-5;
        let c00 = m11 * m22 - m12 * m12;
        let c01 = m02 * m12 - m01 * m22;
        let c02 = m01 * m12 - m02 * m11;
        let c11 = m00 * m22 - m02 * m02;
        let c12 = m01 * m02 - m00 * m12;
        let c22 = m00 * m11 - m01 * m01;
        let det3 = m00 * c00 + m01 * c01 + m02 * c02;
        let inv_det3 = 1.0 / max(det3, 1e-10);
        let p00 = c00 * inv_det3;
        let p01 = c01 * inv_det3;
        let p02 = c02 * inv_det3;
        let p11 = c11 * inv_det3;
        let p12 = c12 * inv_det3;
        let p22 = c22 * inv_det3;

        // Per-splat volumetric meta packed in anim_extra.w when bit-15 is set (otherwise neutral defaults)
        var temp_norm = 0.0;
        var phase_g_u8 = 128u;
        var absorb_u8 = 0u;
        if (has_vol_kind_bit) {
            temp_norm = f32(normal_anim_bits & 0xFFu) / 255.0;
            phase_g_u8 = (normal_anim_bits >> 8u) & 0xFFu;
            absorb_u8 = (normal_anim_bits >> 16u) & 0xFFu;
        }
        let packed_vol_meta = absorb_u8 | (phase_g_u8 << 8u) | (seed_row << 16u) | ((idx & 0x3FFFu) << 18u);
        let palette_mode = unpack_material_palette_mode(mat) & 0x3u;
        let outline_flags = ((outline_group_u & 0x7FFFu) | (palette_mode << 16u) | (pixel_override << 18u) | PROJ_FLAG_VOLUMETRIC_MEDIA);

        projected[idx] = ProjectedSplat(
            vec4<f32>(center_px.x, center_px.y, depth, radius_px),
            vec4<f32>(p00, p01, p02, opacity),
            vec4<f32>(r, g, b_col, temp_norm),
            vec4<f32>(world_pos.x, world_pos.y, world_pos.z, bitcast<f32>(packed_vol_meta)),
            vec4<f32>(p11, p12, p22, f32(idx)),
            vec4<u32>(inst_idx + 1u, mat_id, 0u, outline_flags)
        );

        // Bit 31 = 1 routes VolumetricMedia & Surface Translucent into ONE unified radial-sorted pass!
        sort_keys[idx] = encode_back_to_front_radial_key(view_pos.xyz, is_ortho, true);
        sort_vals[idx] = idx;
        return 3u;
    }

    let mask_q6 = select(0u, clamp(u32(round(mask_cutoff * 63.0)), 1u, 63u), is_mask_mode);
    let packed_raster_meta = (outline_group_u & 0x7FFFu)
        | (footprint_u << 16u)
        | ((seed_row & 3u) << 24u)
        | (mask_q6 << 26u);

    // Pack PBR attributes into 1 u32 for zero-MaterialGpu-lookup fragment G-Buffer write
    let rough_u8 = u32(round(clamp(mat.pbr_params.y, 0.04, 1.0) * 255.0)) & 0xFFu;
    let metal_u8 = u32(round(clamp(mat.pbr_params.x, 0.0, 1.0) * 255.0)) & 0xFFu;
    let ao_u8 = u32(round(clamp(mat.pbr_params.w, 0.0, 1.0) * 255.0)) & 0xFFu;
    let palette_mode = unpack_material_palette_mode(mat) & 0x3u;
    let model_ramp_u8 = shading_model | ((ramp_u & 0xFu) << 4u);
    let pbr_packed = rough_u8 | (metal_u8 << 8u) | (ao_u8 << 16u) | (model_ramp_u8 << 24u);
    let tint_overridden = ((inst_flags & 4u) != 0u) || mat_tint_override;
    let tint_flag = select(0u, PROJ_FLAG_TINT_OVERRIDDEN, tint_overridden);
    let analytic_flag = select(0u, 1u << 21u, analytic_cell);
    let has_splat_anim = ((style.counts_debug.w & 1u) != 0u) && (anim_mode != 0u) && (anim_mode < 64u);
    let anim_flag = select(0u, PROJ_FLAG_HAS_SPLAT_ANIM, has_splat_anim);
    let world_live_flag = select(0u, PROJ_FLAG_WORLD_LIVE, is_world_live);
    let bayer_flag = select(0u, PROJ_FLAG_BAYER_ALPHA, bayer_alpha);
    let trans_flag = select(0u, PROJ_FLAG_TRANSLUCENT_BLEND, is_surface_translucent);
    let outline_flags = (outline_group_u & 0x7FFFu)
        | bayer_flag
        | (palette_mode << 16u)
        | (pixel_override << 18u)
        | tint_flag
        | analytic_flag
        | anim_flag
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

    // Deterministic unified routing:
    // - Surface Translucent -> unified radial-sorted forward pass (kind 3, bit 31 = 1)
    // - Opaque / Mask / BayerDither -> Early-Z VisBuffer (kind 1, 0xFFFFFFFEu) when Early-Z is enabled,
    //   or legacy sorted opaque (kind 2, bit 31 = 0) when CpuCounting / Early-Z disabled.
    if (is_surface_translucent) {
        sort_keys[idx] = encode_back_to_front_radial_key(view_pos.xyz, is_ortho, true);
        sort_vals[idx] = idx;
        return 3u;
    }
    let earlyz_enabled = (style.counts_debug.w & 2u) != 0u;
    if (earlyz_enabled) {
        sort_keys[idx] = 0xFFFFFFFEu;
        sort_vals[idx] = idx;
        return 1u;
    } else {
        sort_keys[idx] = encode_back_to_front_radial_key(view_pos.xyz, is_ortho, false);
        sort_vals[idx] = idx;
        return 2u;
    }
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
            kind = project_one_splat(idx);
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
