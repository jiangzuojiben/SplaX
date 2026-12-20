// Dedicated GPU Splat Skinning Compute Pass (DQS + LBS + Exact Render-Committed Motion Delta).
// Runs in Stage 3c BEFORE `project_splats.wgsl`, strictly within WebGPU Core 8/8 Storage Buffers.
//
// Reads immutable `rest_splats` + 4-bone `skin_weights` + render-committed `SkinBonePairGpu`
// (`cur` + `prev` 112B bones = 224B stride), writes deformed `live_splats` (positions, twist-safe
// 3x3 covariances, and normals) plus exact world-space `splat_motion_delta`
// (`prev_instances[inst_idx].model * vec4(prev_local - cur_local, 0.0)`).

const FLAG_HAS_PREV_POSE: u32 = 1u;
const FLAG_CLEAR_DELTA_ONLY: u32 = 2u;

struct SkinPassUniform {
    total_skinned_splats: u32,
    total_bones: u32,
    flags: u32,
    _pad0: u32,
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

// 112 bytes, 16-byte aligned (offsets 0 / 64 / 80 / 96)
struct SkinBoneGpu {
    skin_mat: mat4x4<f32>,
    dq_real: vec4<f32>,    // unit quaternion (x, y, z, w)
    dq_dual: vec4<f32>,    // dual quaternion (x, y, z, w)
    scale_mode: vec4<f32>, // (sx, sy, sz, mode: 0.0 = DQS, 1.0 = LBS)
};

// 224 bytes, 16-byte aligned: render-committed history pair
struct SkinBonePairGpu {
    cur: SkinBoneGpu,
    prev: SkinBoneGpu,
};

// Strictly 96 bytes matching `engine_splat::types::GpuInstance`
struct GpuInstance {
    model: mat4x4<f32>,
    inst_meta: vec4<u32>,
    tint_override: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SkinPassUniform;
@group(0) @binding(1) var<storage, read> rest_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read> skin_weights: array<SplatSkinWeightGpu>;
@group(0) @binding(3) var<storage, read> skin_splat_indices: array<u32>;
@group(0) @binding(4) var<storage, read> bone_pairs: array<SkinBonePairGpu>;
@group(0) @binding(5) var<storage, read_write> live_splats: array<SplatGpu>;
@group(0) @binding(6) var<storage, read_write> splat_motion_delta: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> splat_instance_ids: array<u32>;
@group(0) @binding(8) var<storage, read> prev_instances: array<GpuInstance>;

fn unpack_snorm8(byte_val: u32) -> f32 {
    let signed_val = i32(byte_val << 24u) >> 24;
    return clamp(f32(signed_val) / 127.0, -1.0, 1.0);
}

fn pack_snorm8(v: f32) -> u32 {
    let i = i32(round(clamp(v, -1.0, 1.0) * 127.0));
    return u32(i) & 0xFFu;
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz),
    );
}

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
    );
}

struct EvaluatedSkin {
    pos: vec3<f32>,
    a_mat: mat3x3<f32>,
    rot_mat: mat3x3<f32>,
    scale_vec: vec3<f32>,
    used_dqs: bool,
};

fn eval_skin_full(
    rest_pos: vec3<f32>,
    bones: vec4<u32>,
    weights: vec4<f32>,
    use_prev: bool,
) -> EvaluatedSkin {
    // Count active influences without assuming weights are sorted!
    var active_count = 0u;
    var single_slot = 0u;
    var any_lbs = false;

    var b_arr: array<SkinBoneGpu, 4>;
    for (var k = 0u; k < 4u; k = k + 1u) {
        if (weights[k] > 1e-6) {
            let pair = bone_pairs[bones[k]];
            var bd: SkinBoneGpu;
            if (use_prev) {
                bd = pair.prev;
            } else {
                bd = pair.cur;
            }
            b_arr[k] = bd;
            active_count = active_count + 1u;
            single_slot = k;
            if (bd.scale_mode.w > 0.5) {
                any_lbs = true;
            }
        }
    }

    var res: EvaluatedSkin;
    res.rot_mat = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    res.scale_vec = vec3<f32>(1.0);
    res.used_dqs = false;

    if (active_count == 0u) {
        res.pos = rest_pos;
        res.a_mat = res.rot_mat;
        return res;
    }

    // Fast path: strictly single active influencing bone (handles unsorted weights like w0=0, w2=1!)
    if (active_count == 1u) {
        let m = b_arr[single_slot].skin_mat;
        res.pos = (m * vec4<f32>(rest_pos, 1.0)).xyz;
        res.a_mat = mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);
        return res;
    }

    // Whole-splat LBS fallback if ANY active influencing bone requires LBS (shear/mirror/legacy mode)
    if (any_lbs) {
        var c0 = vec4<f32>(0.0);
        var c1 = vec4<f32>(0.0);
        var c2 = vec4<f32>(0.0);
        var c3 = vec4<f32>(0.0);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let wk = weights[k];
            if (wk > 1e-6) {
                let m = b_arr[k].skin_mat;
                c0 += m[0] * wk;
                c1 += m[1] * wk;
                c2 += m[2] * wk;
                c3 += m[3] * wk;
            }
        }
        let skin_m = mat4x4<f32>(c0, c1, c2, c3);
        res.pos = (skin_m * vec4<f32>(rest_pos, 1.0)).xyz;
        res.a_mat = mat3x3<f32>(skin_m[0].xyz, skin_m[1].xyz, skin_m[2].xyz);
        return res;
    }

    // Dual Quaternion Skinning + independent scale blending (twist-safe 3DGS ellipsoids)
    var ref_qr = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var have_ref = false;
    var sum_r = vec4<f32>(0.0);
    var sum_d = vec4<f32>(0.0);
    var sum_s = vec3<f32>(0.0);

    for (var k = 0u; k < 4u; k = k + 1u) {
        let wk = weights[k];
        if (wk > 1e-6) {
            let qr = b_arr[k].dq_real;
            let qd = b_arr[k].dq_dual;
            var sgn = 1.0;
            if (!have_ref) {
                ref_qr = qr;
                have_ref = true;
            } else if (dot(ref_qr, qr) < 0.0) {
                sgn = -1.0;
            }
            let sw = wk * sgn;
            sum_r += qr * sw;
            sum_d += qd * sw;
            sum_s += b_arr[k].scale_mode.xyz * wk;
        }
    }

    let len2 = dot(sum_r, sum_r);
    var qr_n = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var qd_n = vec4<f32>(0.0);
    if (len2 > 1e-10) {
        let inv_len = inverseSqrt(len2);
        qr_n = sum_r * inv_len;
        // Exact Plucker orthogonality normalization: q_r . q_d == 0
        qd_n = (sum_d - qr_n * (dot(sum_r, sum_d) * inv_len * inv_len)) * inv_len;
    }

    let s_safe = max(sum_s, vec3<f32>(1e-4));
    let trans = 2.0 * quat_mul(qd_n, quat_conj(qr_n)).xyz;
    let r_mat = quat_to_mat3(qr_n);

    res.pos = quat_rot(qr_n, rest_pos * s_safe) + trans;
    res.rot_mat = r_mat;
    res.scale_vec = s_safe;
    res.a_mat = mat3x3<f32>(r_mat[0] * s_safe.x, r_mat[1] * s_safe.y, r_mat[2] * s_safe.z);
    res.used_dqs = true;
    return res;
}

@compute @workgroup_size(64)
fn cs_skin_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let bone_len = arrayLength(&bone_pairs);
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

    let has_delta_buf = dst_idx < arrayLength(&splat_motion_delta);
    if ((params.flags & FLAG_CLEAR_DELTA_ONLY) != 0u) {
        if (has_delta_buf) {
            splat_motion_delta[dst_idx] = vec4<f32>(0.0);
        }
        return;
    }

    let sw = skin_weights[i];
    let max_b = min(params.total_bones, bone_len) - 1u;
    let b0 = min(sw.bone_indices_packed.x & 0xFFFFu, max_b);
    let b1 = min((sw.bone_indices_packed.x >> 16u) & 0xFFFFu, max_b);
    let b2 = min(sw.bone_indices_packed.y & 0xFFFFu, max_b);
    let b3 = min((sw.bone_indices_packed.y >> 16u) & 0xFFFFu, max_b);
    let bones = vec4<u32>(b0, b1, b2, b3);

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
    let weights = vec4<f32>(w0, w1, w2, w3);

    let s = rest_splats[dst_idx];
    let rest_pos = s.pos_density.xyz;
    let cur = eval_skin_full(rest_pos, bones, weights, false);

    // Transform symmetric 3x3 covariance: Sigma' = A * Sigma * A^T
    let a = cur.a_mat;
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

    // Transform surface normal (exact orthonormal R*(n/s) for DQS; cofactor(A)/det(A) for LBS)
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

    var n_out: vec3<f32>;
    if (cur.used_dqs) {
        n_out = cur.rot_mat * (n / cur.scale_vec);
    } else {
        let cof0 = cross(a[1], a[2]);
        let cof1 = cross(a[2], a[0]);
        let cof2 = cross(a[0], a[1]);
        let det_a = dot(a[0], cof0);
        if (abs(det_a) > 1e-8) {
            n_out = (mat3x3<f32>(cof0, cof1, cof2) * n) / det_a;
        } else {
            n_out = a * n;
        }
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
    out_s.pos_density = vec4<f32>(cur.pos, s.pos_density.w);
    out_s.cov0_color = vec4<f32>(o00, o01, o02, s.cov0_color.w);
    out_s.cov1_kind = vec4<f32>(o11, o12, o22, s.cov1_kind.w);
    out_s.anim_extra = vec4<f32>(s.anim_extra.xyz, bitcast<f32>(packed_n));
    live_splats[dst_idx] = out_s;

    if (has_delta_buf) {
        if ((params.flags & FLAG_HAS_PREV_POSE) != 0u
            && dst_idx < arrayLength(&splat_instance_ids))
        {
            let inst_idx = splat_instance_ids[dst_idx];
            if (inst_idx < arrayLength(&prev_instances)) {
                let prev = eval_skin_full(rest_pos, bones, weights, true);
                let local_delta = prev.pos - cur.pos;
                let world_delta = (prev_instances[inst_idx].model * vec4<f32>(local_delta, 0.0)).xyz;
                splat_motion_delta[dst_idx] = vec4<f32>(world_delta, 0.0);
            } else {
                splat_motion_delta[dst_idx] = vec4<f32>(0.0);
            }
        } else {
            splat_motion_delta[dst_idx] = vec4<f32>(0.0);
        }
    }
}
