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

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> sh_u: ShEvalUniform;
// 6/8 storage buffers
@group(0) @binding(2) var<storage, read> raw_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(5) var<storage, read> sh_instance_meta: array<ShInstanceMetaGpu>;
@group(0) @binding(6) var<storage, read> sh_coeffs: array<u32>;
@group(0) @binding(7) var<storage, read_write> projected: array<ProjectedSplat>;

fn srgb_to_linear_scalar(s: f32) -> f32 {
    if (s <= 0.04045) {
        return s / 12.92;
    }
    return pow((s + 0.055) / 1.055, 2.4);
}

fn read_sh_u8(byte_idx: u32) -> u32 {
    let word = sh_coeffs[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn read_sh_rgb(base_byte: u32, coeff_idx: u32, scale: f32) -> vec3<f32> {
    let off = base_byte + coeff_idx * 3u;
    let r = (f32(read_sh_u8(off)) - 128.0) / 128.0 * scale;
    let g = (f32(read_sh_u8(off + 1u)) - 128.0) / 128.0 * scale;
    let b = (f32(read_sh_u8(off + 2u)) - 128.0) / 128.0 * scale;
    return vec3<f32>(r, g, b);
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

@compute @workgroup_size(256, 1, 1)
fn cs_sh_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sh_u.counts.x) {
        return;
    }
    let proj_meta = projected[idx];
    if (proj_meta.center_depth_radius.w <= 0.0) {
        return;
    }
    let meta_flags = proj_meta.entity_meta.w;
    let shading_model = (proj_meta.entity_meta.z >> 24u) & 0xFu;
    // Skip volumetric media (bit 19), tint-overridden splats (bit 20), and lit PBR splats (only eval SH on SHADING_UNLIT == 0)
    if ((meta_flags & ((1u << 19u) | (1u << 20u))) != 0u || shading_model != 0u) {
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
    let inst_flags = inst.entity_id_flags.z;
    // Skip when instance uses flat tint override
    if ((inst_flags & 4u) != 0u) {
        return;
    }

    let s = raw_splats[idx];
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
        let a_mat = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
        let c0 = cross(a_mat[1], a_mat[2]);
        let c1 = cross(a_mat[2], a_mat[0]);
        let c2 = cross(a_mat[0], a_mat[1]);
        let det = dot(a_mat[0], c0);
        let sign_det = select(1.0, -1.0, det < 0.0);
        let d_local = vec3<f32>(dot(c0, view_world), dot(c1, view_world), dot(c2, view_world)) * sign_det;
        let d_len_sq = dot(d_local, d_local);
        if (d_len_sq > 1e-10) {
            d = d_local * inverseSqrt(d_len_sq);
        }
    }

    let local_idx = idx - sh_meta.base_splat;
    let bps = select(select(9u, 24u, sh_meta.degree == 2u), 45u, sh_meta.degree >= 3u);
    let base_byte = sh_meta.byte_offset + local_idx * bps;
    let sc = sh_meta.scale;

    let x = d.x;
    let y = d.y;
    let z = d.z;

    var delta = SH_C1 * (
        -y * read_sh_rgb(base_byte, 0u, sc)
        + z * read_sh_rgb(base_byte, 1u, sc)
        - x * read_sh_rgb(base_byte, 2u, sc)
    );

    if (deg >= 2u) {
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let yz = y * z;
        let xz = x * z;
        delta = delta
            + SH_C2_0 * xy * read_sh_rgb(base_byte, 3u, sc)
            + SH_C2_1 * yz * read_sh_rgb(base_byte, 4u, sc)
            + SH_C2_2 * (2.0 * zz - xx - yy) * read_sh_rgb(base_byte, 5u, sc)
            + SH_C2_3 * xz * read_sh_rgb(base_byte, 6u, sc)
            + SH_C2_4 * (xx - yy) * read_sh_rgb(base_byte, 7u, sc);

        if (deg >= 3u) {
            delta = delta
                + SH_C3_0 * y * (3.0 * xx - yy) * read_sh_rgb(base_byte, 8u, sc)
                + SH_C3_1 * xy * z * read_sh_rgb(base_byte, 9u, sc)
                + SH_C3_2 * y * (4.0 * zz - xx - yy) * read_sh_rgb(base_byte, 10u, sc)
                + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * read_sh_rgb(base_byte, 11u, sc)
                + SH_C3_4 * x * (4.0 * zz - xx - yy) * read_sh_rgb(base_byte, 12u, sc)
                + SH_C3_5 * z * (xx - yy) * read_sh_rgb(base_byte, 13u, sc)
                + SH_C3_6 * x * (xx - 3.0 * yy) * read_sh_rgb(base_byte, 14u, sc);
        }
    }

    let col_bits = bitcast<u32>(s.cov0_color.w);
    let dc_srgb = vec3<f32>(
        f32(col_bits & 0xFFu) / 255.0,
        f32((col_bits >> 8u) & 0xFFu) / 255.0,
        f32((col_bits >> 16u) & 0xFFu) / 255.0
    );
    let sh_srgb = clamp(dc_srgb + delta * sh_u.params.x, vec3<f32>(0.0), vec3<f32>(1.0));
    projected[idx].color_ramp.x = srgb_to_linear_scalar(sh_srgb.x);
    projected[idx].color_ramp.y = srgb_to_linear_scalar(sh_srgb.y);
    projected[idx].color_ramp.z = srgb_to_linear_scalar(sh_srgb.z);
}
