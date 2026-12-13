// Dedicated GPU Linear Blend Skinning Compute Pass for Continuous Pixel-GS Sculptures.
// Runs BEFORE `project_splats.wgsl` so `project_splats.wgsl` stays strictly within WebGPU's
// 8/8 storage buffer limit (`Limits::default()`).
//
// Reads immutable `rest_splats` + per-splat 4-bone `skin_weights` + `bone_matrices`,
// and writes deformed positions, symmetric 3x3 covariances (`A * Sigma * A^T`),
// and inverse-transpose surface normals (`cofactor(A) * n / det(A)`) into `live_splats`.

struct SkinPassUniform {
    total_skinned_splats: u32,
    total_bones: u32,
    _pad0: u32,
    _pad1: u32,
};

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct SplatSkinWeightGpu {
    bone_indices_packed: vec2<u32>, // [0] = b0 | (b1 << 16), [1] = b2 | (b3 << 16)
    weights_packed: vec2<u32>,      // [0] = w0_u16 | (w1_u16 << 16), [1] = w2_u16 | (w3_u16 << 16)
};

@group(0) @binding(0) var<uniform> params: SkinPassUniform;
@group(0) @binding(1) var<storage, read> rest_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read> skin_weights: array<SplatSkinWeightGpu>;
@group(0) @binding(3) var<storage, read> skin_splat_indices: array<u32>;
@group(0) @binding(4) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@group(0) @binding(5) var<storage, read_write> live_splats: array<SplatGpu>;

fn unpack_snorm8(byte_val: u32) -> f32 {
    let signed_val = i32(byte_val << 24u) >> 24;
    return clamp(f32(signed_val) / 127.0, -1.0, 1.0);
}

fn pack_snorm8(v: f32) -> u32 {
    let i = i32(round(clamp(v, -1.0, 1.0) * 127.0));
    return u32(i) & 0xFFu;
}

@compute @workgroup_size(64)
fn cs_skin_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let bone_len = arrayLength(&bone_matrices);
    if (i >= params.total_skinned_splats
        || i >= arrayLength(&skin_weights)
        || i >= arrayLength(&skin_splat_indices)
        || params.total_bones == 0u
        || bone_len == 0u)
    {
        return;
    }

    let dst_idx = skin_splat_indices[i];
    if (dst_idx >= arrayLength(&rest_splats) || dst_idx >= arrayLength(&live_splats)) {
        return;
    }

    let sw = skin_weights[i];
    let max_b = min(params.total_bones, bone_len) - 1u;
    let b0 = min(sw.bone_indices_packed.x & 0xFFFFu, max_b);

    var w0 = f32(sw.weights_packed.x & 0xFFFFu) / 65535.0;
    var w1 = f32((sw.weights_packed.x >> 16u) & 0xFFFFu) / 65535.0;
    var w2 = f32(sw.weights_packed.y & 0xFFFFu) / 65535.0;
    var w3 = f32((sw.weights_packed.y >> 16u) & 0xFFFFu) / 65535.0;

    let w_sum = w0 + w1 + w2 + w3;
    if (w_sum > 1e-5) {
        let inv_w = 1.0 / w_sum;
        w0 *= inv_w;
        w1 *= inv_w;
        w2 *= inv_w;
        w3 *= inv_w;
    } else {
        w0 = 1.0;
        w1 = 0.0;
        w2 = 0.0;
        w3 = 0.0;
    }

    // Linear Blend Skinning 4x4 affine matrix (skeleton-local space).
    // Branch-skip fetching bone_matrices[b1..b3] when w1/w2/w3 == 0.0.
    let m0 = bone_matrices[b0];
    var c0 = m0[0] * w0;
    var c1 = m0[1] * w0;
    var c2 = m0[2] * w0;
    var c3 = m0[3] * w0;
    if (w1 > 0.0) {
        let b1 = min((sw.bone_indices_packed.x >> 16u) & 0xFFFFu, max_b);
        let m1 = bone_matrices[b1];
        c0 += m1[0] * w1;
        c1 += m1[1] * w1;
        c2 += m1[2] * w1;
        c3 += m1[3] * w1;
    }
    if (w2 > 0.0) {
        let b2 = min(sw.bone_indices_packed.y & 0xFFFFu, max_b);
        let m2 = bone_matrices[b2];
        c0 += m2[0] * w2;
        c1 += m2[1] * w2;
        c2 += m2[2] * w2;
        c3 += m2[3] * w2;
    }
    if (w3 > 0.0) {
        let b3 = min((sw.bone_indices_packed.y >> 16u) & 0xFFFFu, max_b);
        let m3 = bone_matrices[b3];
        c0 += m3[0] * w3;
        c1 += m3[1] * w3;
        c2 += m3[2] * w3;
        c3 += m3[3] * w3;
    }
    let skin_m = mat4x4<f32>(c0, c1, c2, c3);

    let s = rest_splats[dst_idx];
    let new_pos = (skin_m * vec4<f32>(s.pos_density.xyz, 1.0)).xyz;

    // Transform symmetric 3x3 covariance: Sigma' = A * Sigma * A^T
    let a = mat3x3<f32>(skin_m[0].xyz, skin_m[1].xyz, skin_m[2].xyz);
    let c00 = s.cov0_color.x;
    let c01 = s.cov0_color.y;
    let c02 = s.cov0_color.z;
    let c11 = s.cov1_kind.x;
    let c12 = s.cov1_kind.y;
    let c22 = s.cov1_kind.z;
    let sigma = mat3x3<f32>(
        vec3<f32>(c00, c01, c02),
        vec3<f32>(c01, c11, c12),
        vec3<f32>(c02, c12, c22),
    );
    let s2 = a * sigma * transpose(a);
    let o00 = max(s2[0].x, 1e-8);
    let o01 = 0.5 * (s2[0].y + s2[1].x);
    let o02 = 0.5 * (s2[0].z + s2[2].x);
    let o11 = max(s2[1].y, 1e-8);
    let o12 = 0.5 * (s2[1].z + s2[2].y);
    let o22 = max(s2[2].z, 1e-8);

    // Transform surface normal by inverse-transpose A^{-T} = cofactor(A) / det(A)
    let na_bits = bitcast<u32>(s.anim_extra.w);
    let nx = unpack_snorm8(na_bits & 0xFFu);
    let ny = unpack_snorm8((na_bits >> 8u) & 0xFFu);
    let nz = unpack_snorm8((na_bits >> 16u) & 0xFFu);
    let anim_bits = na_bits & 0xFF000000u;
    var n = vec3<f32>(nx, ny, nz);
    if (dot(n, n) < 1e-5) {
        n = vec3<f32>(0.0, 1.0, 0.0);
    } else {
        n = normalize(n);
    }

    let cof0 = cross(a[1], a[2]);
    let cof1 = cross(a[2], a[0]);
    let cof2 = cross(a[0], a[1]);
    let det_a = dot(a[0], cof0);
    var n_out: vec3<f32>;
    if (abs(det_a) > 1e-8) {
        n_out = (mat3x3<f32>(cof0, cof1, cof2) * n) / det_a;
    } else {
        n_out = a * n;
    }
    if (dot(n_out, n_out) > 1e-8) {
        n_out = normalize(n_out);
    } else {
        n_out = vec3<f32>(0.0, 1.0, 0.0);
    }
    let packed_n = pack_snorm8(n_out.x)
        | (pack_snorm8(n_out.y) << 8u)
        | (pack_snorm8(n_out.z) << 16u)
        | anim_bits;

    var out_s: SplatGpu;
    out_s.pos_density = vec4<f32>(new_pos, s.pos_density.w);
    out_s.cov0_color = vec4<f32>(o00, o01, o02, s.cov0_color.w);
    out_s.cov1_kind = vec4<f32>(o11, o12, o22, s.cov1_kind.w);
    out_s.anim_extra = vec4<f32>(s.anim_extra.xyz, bitcast<f32>(packed_n));
    live_splats[dst_idx] = out_s;
}
