// Sideband Quantized Spherical Harmonics (SH1-3) Compute Evaluation Pass (`@workgroup_size(256, 1, 1)`).
// Uses 6/8 WebGPU Core storage buffers so `project_splats.wgsl` (already at 8/8) remains untouched.
// Dispatched conditionally ONLY when `pool.sh_splat_count > 0 && sh_max_degree > 0 && sh_strength > 0`.

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct ShEvalUniform {
    counts: vec4<u32>, // x = splat_count, y = max_degree (1..=3), z = 0, w = 0
    params: vec4<f32>, // x = sh_strength, yzw = 0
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

struct ShInstanceMetaGpu {
    byte_offset: u32,
    degree: u32,
    scale: f32,
    base_splat: u32,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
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

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> sh_u: ShEvalUniform;
// 6/8 storage buffers for `cs_sh_eval` (bindings 2..7), and 6/8 storage buffers for
// `cs_sh_eval_clustered` (bindings 2, 3, 5, 6, 7, 8 — replaces `splat_instance_ids` with `vis_clusters`).
@group(0) @binding(2) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(5) var<storage, read> sh_instance_meta: array<ShInstanceMetaGpu>;
@group(0) @binding(6) var<storage, read> sh_coeffs: array<u32>;
@group(0) @binding(7) var<storage, read_write> projected: array<ProjectedSplat>;
@group(0) @binding(8) var<storage, read> vis_clusters: array<SplatClusterGpu>;

fn srgb_to_linear_scalar(s: f32) -> f32 {
    if (s <= 0.04045) {
        return s / 12.92;
    }
    return pow((s + 0.055) / 1.055, 2.4);
}

// Realign consecutive packed u32 words to byte offset `rem = sh_r / 8` without any out-of-range shift.
fn sh_align_word(lo: u32, hi: u32, sh_r: u32, sh_l: u32) -> u32 {
    let hi_part = select(hi << (sh_l & 31u), 0u, sh_r == 0u);
    return (lo >> sh_r) | hi_part;
}

fn sh_u8_centered(w: u32, shift: u32) -> f32 {
    return f32((w >> shift) & 0xFFu) - 128.0;
}

fn sh_rgb_from_word0(w: u32) -> vec3<f32> {
    return vec3<f32>(
        sh_u8_centered(w, 0u),
        sh_u8_centered(w, 8u),
        sh_u8_centered(w, 16u),
    );
}

fn sh_rgb_from_word8(w: u32) -> vec3<f32> {
    return vec3<f32>(
        sh_u8_centered(w, 8u),
        sh_u8_centered(w, 16u),
        sh_u8_centered(w, 24u),
    );
}

fn sh_rgb_split_1_2(w_lo: u32, w_hi: u32) -> vec3<f32> {
    return vec3<f32>(
        sh_u8_centered(w_lo, 24u),
        sh_u8_centered(w_hi, 0u),
        sh_u8_centered(w_hi, 8u),
    );
}

fn sh_rgb_split_2_1(w_lo: u32, w_hi: u32) -> vec3<f32> {
    return vec3<f32>(
        sh_u8_centered(w_lo, 16u),
        sh_u8_centered(w_lo, 24u),
        sh_u8_centered(w_hi, 0u),
    );
}

const SH_C1: f32 = 0.4886025119;
const SH_C2_0: f32 = 1.09254843059;
const SH_C2_1: f32 = -1.09254843059;
const SH_C2_2: f32 = 0.31539156525;
const SH_C2_3: f32 = -1.09254843059;
const SH_C2_4: f32 = 0.54627421529;
const SH_C3_0: f32 = -0.59004358993;
const SH_C3_1: f32 = 2.89061144264;
const SH_C3_2: f32 = -0.45704579946;
const SH_C3_3: f32 = 0.37317633259;
const SH_C3_4: f32 = -0.45704579946;
const SH_C3_5: f32 = 1.44530572132;
const SH_C3_6: f32 = -0.59004358993;

fn eval_sh_for_splat(
    proj_slot: u32,
    src_idx: u32,
    inst: GpuInstance,
    sh_meta: ShInstanceMetaGpu,
    deg: u32,
    use_precomp_cof: bool,
    precomp_cof: mat3x3<f32>,
) {
    if (proj_slot >= arrayLength(&projected)) {
        return;
    }
    let proj_meta = projected[proj_slot];
    if (proj_meta.center_depth_radius.w <= 0.0) {
        return;
    }
    let meta_flags = proj_meta.entity_meta.w;
    let shading_model = (proj_meta.entity_meta.z >> 24u) & 0xFu;
    // Skip volumetric media (bit 19), tint-overridden splats (bit 20), and lit PBR splats (only eval SH on SHADING_UNLIT == 0)
    if ((meta_flags & ((1u << 19u) | (1u << 20u))) != 0u || shading_model != 0u) {
        return;
    }

    let inst_flags = inst.entity_id_flags.z;
    // Skip when instance uses flat tint override
    if ((inst_flags & 4u) != 0u) {
        return;
    }

    let s = raw_splats[src_idx];
    let is_world_live = (inst_flags & 2u) != 0u;
    var world_pos = s.pos_density.xyz;
    if (!is_world_live) {
        world_pos = (inst.model * vec4<f32>(world_pos, 1.0)).xyz;
    }

    var view_world: vec3<f32>;
    if (cam.params.x > 0.5) {
        view_world = normalize(vec3<f32>(-cam.view[0].z, -cam.view[1].z, -cam.view[2].z));
    } else {
        view_world = normalize(world_pos - cam.eye_time.xyz);
    }

    var d = view_world;
    if (!is_world_live) {
        var d_local: vec3<f32>;
        if (use_precomp_cof) {
            d_local = vec3<f32>(
                dot(precomp_cof[0], view_world),
                dot(precomp_cof[1], view_world),
                dot(precomp_cof[2], view_world),
            );
        } else {
            let a_mat = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
            let c0 = cross(a_mat[1], a_mat[2]);
            let c1 = cross(a_mat[2], a_mat[0]);
            let c2 = cross(a_mat[0], a_mat[1]);
            let det = dot(a_mat[0], c0);
            let sign_det = select(1.0, -1.0, det < 0.0);
            d_local = vec3<f32>(dot(c0, view_world), dot(c1, view_world), dot(c2, view_world)) * sign_det;
        }
        let d_len_sq = dot(d_local, d_local);
        if (d_len_sq > 1e-10) {
            d = d_local * inverseSqrt(d_len_sq);
        }
    }

    let local_idx = src_idx - sh_meta.base_splat;
    let bps = select(select(9u, 24u, sh_meta.degree == 2u), 45u, sh_meta.degree >= 3u);
    let base_byte = sh_meta.byte_offset + local_idx * bps;
    let wbase = base_byte >> 2u;
    let rem = base_byte & 3u;
    let sh_r = rem * 8u;
    let sh_l = 32u - sh_r;

    let x = d.x;
    let y = d.y;
    let z = d.z;

    // Packed word-aligned SH loads: 3 words (deg 1), 6-7 words (deg 2), 12 words (deg 3)
    // instead of 9 / 24 / 45 separate byte loads!
    let w0 = sh_coeffs[wbase];
    let w1 = sh_coeffs[wbase + 1u];
    let w2 = sh_coeffs[wbase + 2u];
    let a0 = sh_align_word(w0, w1, sh_r, sh_l);
    let a1 = sh_align_word(w1, w2, sh_r, sh_l);
    let a2_lo = w2 >> sh_r;

    var delta = SH_C1 * (
        -y * sh_rgb_from_word0(a0)
        + z * sh_rgb_split_1_2(a0, a1)
        - x * sh_rgb_split_2_1(a1, a2_lo)
    );

    if (deg >= 2u) {
        let w3 = sh_coeffs[wbase + 3u];
        let w4 = sh_coeffs[wbase + 4u];
        let w5 = sh_coeffs[wbase + 5u];
        var w6 = 0u;
        if (rem != 0u || deg >= 3u) {
            w6 = sh_coeffs[wbase + 6u];
        }
        let a2 = sh_align_word(w2, w3, sh_r, sh_l);
        let a3 = sh_align_word(w3, w4, sh_r, sh_l);
        let a4 = sh_align_word(w4, w5, sh_r, sh_l);
        let a5 = sh_align_word(w5, w6, sh_r, sh_l);

        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let yz = y * z;
        let xz = x * z;
        delta = delta
            + SH_C2_0 * xy * sh_rgb_from_word8(a2)
            + SH_C2_1 * yz * sh_rgb_from_word0(a3)
            + SH_C2_2 * (2.0 * zz - xx - yy) * sh_rgb_split_1_2(a3, a4)
            + SH_C2_3 * xz * sh_rgb_split_2_1(a4, a5)
            + SH_C2_4 * (xx - yy) * sh_rgb_from_word8(a5);

        if (deg >= 3u) {
            let w7 = sh_coeffs[wbase + 7u];
            let w8 = sh_coeffs[wbase + 8u];
            let w9 = sh_coeffs[wbase + 9u];
            let w10 = sh_coeffs[wbase + 10u];
            let w11 = sh_coeffs[wbase + 11u];
            let a6 = sh_align_word(w6, w7, sh_r, sh_l);
            let a7 = sh_align_word(w7, w8, sh_r, sh_l);
            let a8 = sh_align_word(w8, w9, sh_r, sh_l);
            let a9 = sh_align_word(w9, w10, sh_r, sh_l);
            let a10 = sh_align_word(w10, w11, sh_r, sh_l);
            let a11_lo = w11 >> sh_r;

            delta = delta
                + SH_C3_0 * y * (3.0 * xx - yy) * sh_rgb_from_word0(a6)
                + SH_C3_1 * xy * z * sh_rgb_split_1_2(a6, a7)
                + SH_C3_2 * y * (4.0 * zz - xx - yy) * sh_rgb_split_2_1(a7, a8)
                + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh_rgb_from_word8(a8)
                + SH_C3_4 * x * (4.0 * zz - xx - yy) * sh_rgb_from_word0(a9)
                + SH_C3_5 * z * (xx - yy) * sh_rgb_split_1_2(a9, a10)
                + SH_C3_6 * x * (xx - 3.0 * yy) * sh_rgb_split_2_1(a10, a11_lo);
        }
    }

    delta = delta * (sh_meta.scale * (1.0 / 128.0));

    let col_bits = bitcast<u32>(s.cov0_color.w);
    let dc_srgb = vec3<f32>(
        f32(col_bits & 0xFFu) / 255.0,
        f32((col_bits >> 8u) & 0xFFu) / 255.0,
        f32((col_bits >> 16u) & 0xFFu) / 255.0
    );
    let sh_srgb = clamp(dc_srgb + delta * sh_u.params.x, vec3<f32>(0.0), vec3<f32>(1.0));
    projected[proj_slot].color_ramp.x = srgb_to_linear_scalar(sh_srgb.x);
    projected[proj_slot].color_ramp.y = srgb_to_linear_scalar(sh_srgb.y);
    projected[proj_slot].color_ramp.z = srgb_to_linear_scalar(sh_srgb.z);
}

@compute @workgroup_size(256, 1, 1)
fn cs_sh_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sh_u.counts.x) {
        return;
    }
    if (projected[idx].center_depth_radius.w <= 0.0) {
        return;
    }
    let inst_idx = splat_instance_ids[idx];
    if (inst_idx >= arrayLength(&sh_instance_meta)) {
        return;
    }
    let sh_meta = sh_instance_meta[inst_idx];
    let deg = min(sh_meta.degree, sh_u.counts.y);
    if (deg == 0u) {
        return;
    }
    let inst = instances[inst_idx];
    let dummy_cof = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    eval_sh_for_splat(idx, idx, inst, sh_meta, deg, false, dummy_cof);
}

var<workgroup> wg_sh_cluster: SplatClusterGpu;
var<workgroup> wg_sh_inst: GpuInstance;
var<workgroup> wg_sh_meta: ShInstanceMetaGpu;
var<workgroup> wg_sh_cof: mat3x3<f32>;
var<workgroup> wg_sh_deg: u32;

// Cluster-indirect SH evaluation pass: dispatched via `cull_meta_buf` offset 32 (`total_dispatch`)
// over ONLY surviving visible clusters (6/8 storage buffers: bindings 2, 3, 5, 6, 7, 8).
@compute @workgroup_size(256, 1, 1)
fn cs_sh_eval_clustered(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        let c = vis_clusters[wg_id.x];
        wg_sh_cluster = c;
        let sh_len = arrayLength(&sh_instance_meta);
        let inst_len = arrayLength(&instances);
        var deg = 0u;
        var sh_meta = ShInstanceMetaGpu(0u, 0u, 0.0, 0u);
        if (c.instance_idx < sh_len && c.instance_idx < inst_len) {
            sh_meta = sh_instance_meta[c.instance_idx];
            let inst = instances[c.instance_idx];
            wg_sh_inst = inst;
            let inst_flags = inst.entity_id_flags.z;
            if ((inst_flags & 4u) == 0u) {
                deg = min(sh_meta.degree, sh_u.counts.y);
                if (deg > 0u && (inst_flags & 2u) == 0u) {
                    let a_mat = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
                    let c0 = cross(a_mat[1], a_mat[2]);
                    let c1 = cross(a_mat[2], a_mat[0]);
                    let c2 = cross(a_mat[0], a_mat[1]);
                    let det = dot(a_mat[0], c0);
                    let sign_det = select(1.0, -1.0, det < 0.0);
                    wg_sh_cof = mat3x3<f32>(c0 * sign_det, c1 * sign_det, c2 * sign_det);
                }
            }
        }
        wg_sh_meta = sh_meta;
        wg_sh_deg = deg;
    }
    workgroupBarrier();

    let deg = wg_sh_deg;
    if (deg == 0u) {
        return;
    }
    let c = wg_sh_cluster;
    let count = c.count_opacity_flags & 0x1FFu;
    if (lid >= count) {
        return;
    }
    let src_idx = c.first_splat + lid;
    let proj_slot = wg_id.x * 256u + lid;
    if (src_idx >= sh_u.counts.x) {
        return;
    }
    eval_sh_for_splat(proj_slot, src_idx, wg_sh_inst, wg_sh_meta, deg, true, wg_sh_cof);
}
