// Fallback 5-storage-buffer GPU Splat Skinning Compute Pass (DQS + LBS, no motion_delta).
// Used only when a degraded device reports `max_storage_buffers_per_shader_stage < 8`.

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
    bone_indices_packed: vec2<u32>,
    weights_packed: vec2<u32>,
};

struct SkinBoneGpu {
    skin_mat: mat4x4<f32>,
    dq_real: vec4<f32>,
    dq_dual: vec4<f32>,
    scale_mode: vec4<f32>,
};

struct SkinBonePairGpu {
    cur: SkinBoneGpu,
    prev: SkinBoneGpu,
};

@group(0) @binding(0) var<uniform> params: SkinPassUniform;
@group(0) @binding(1) var<storage, read> rest_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read> skin_weights: array<SplatSkinWeightGpu>;
@group(0) @binding(3) var<storage, read> skin_splat_indices: array<u32>;
@group(0) @binding(4) var<storage, read> bone_pairs: array<SkinBonePairGpu>;
@group(0) @binding(5) var<storage, read_write> live_splats: array<SplatGpu>;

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

fn eval_skin_cur(rest_pos: vec3<f32>, bones: vec4<u32>, weights: vec4<f32>) -> EvaluatedSkin {
    var active_count = 0u;
    var single_slot = 0u;
    var any_lbs = false;
    var b_arr: array<SkinBoneGpu, 4>;
    for (var k = 0u; k < 4u; k = k + 1u) {
        if (weights[k] > 1e-6) {
            let bd = bone_pairs[bones[k]].cur;
            b_arr[k] = bd;
            active_count = active_count + 1u;
            single_slot = k;
            if (bd.scale_mode.w > 0.5) {
                any_lbs = true;
            }
        }
    }
    var res: EvaluatedSkin;
    res.rot_mat = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    res.scale_vec = vec3<f32>(1.0);
    res.used_dqs = false;
    if (active_count == 0u) {
        res.pos = rest_pos;
        res.a_mat = res.rot_mat;
        return res;
    }
    if (active_count == 1u) {
        let m = b_arr[single_slot].skin_mat;
        res.pos = (m * vec4<f32>(rest_pos, 1.0)).xyz;
        res.a_mat = mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);
        return res;
    }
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
    let sw = skin_weights[i];
    let max_b = min(params.total_bones, bone_len) - 1u;
    let bones = vec4<u32>(
        min(sw.bone_indices_packed.x & 0xFFFFu, max_b),
        min((sw.bone_indices_packed.x >> 16u) & 0xFFFFu, max_b),
        min(sw.bone_indices_packed.y & 0xFFFFu, max_b),
        min((sw.bone_indices_packed.y >> 16u) & 0xFFFFu, max_b),
    );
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
        w0 = 1.0; w1 = 0.0; w2 = 0.0; w3 = 0.0;
    }
    let s = rest_splats[dst_idx];
    let cur = eval_skin_cur(s.pos_density.xyz, bones, vec4<f32>(w0, w1, w2, w3));
    let a = cur.a_mat;
    let sigma = mat3x3<f32>(
        vec3<f32>(s.cov0_color.x, s.cov0_color.y, s.cov0_color.z),
        vec3<f32>(s.cov0_color.y, s.cov1_kind.x, s.cov1_kind.y),
        vec3<f32>(s.cov0_color.z, s.cov1_kind.y, s.cov1_kind.z),
    );
    let s2 = a * sigma * transpose(a);
    let o00 = max(s2[0].x, 1e-8);
    let o01 = 0.5 * (s2[0].y + s2[1].x);
    let o02 = 0.5 * (s2[0].z + s2[2].x);
    let o11 = max(s2[1].y, 1e-8);
    let o12 = 0.5 * (s2[1].z + s2[2].y);
    let o22 = max(s2[2].z, 1e-8);

    let na_bits = bitcast<u32>(s.anim_extra.w);
    let anim_bits = na_bits & 0xFF000000u;
    var n = vec3<f32>(
        unpack_snorm8(na_bits & 0xFFu),
        unpack_snorm8((na_bits >> 8u) & 0xFFu),
        unpack_snorm8((na_bits >> 16u) & 0xFFu),
    );
    n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) >= 1e-5);
    var n_out: vec3<f32>;
    if (cur.used_dqs) {
        n_out = cur.rot_mat * (n / cur.scale_vec);
    } else {
        let cof0 = cross(a[1], a[2]);
        let cof1 = cross(a[2], a[0]);
        let cof2 = cross(a[0], a[1]);
        let det_a = dot(a[0], cof0);
        n_out = select(a * n, (mat3x3<f32>(cof0, cof1, cof2) * n) / det_a, abs(det_a) > 1e-8);
    }
    n_out = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_out), dot(n_out, n_out) > 1e-8);
    let packed_n = pack_snorm8(n_out.x) | (pack_snorm8(n_out.y) << 8u) | (pack_snorm8(n_out.z) << 16u) | anim_bits;

    var out_s: SplatGpu;
    out_s.pos_density = vec4<f32>(cur.pos, s.pos_density.w);
    out_s.cov0_color = vec4<f32>(o00, o01, o02, s.cov0_color.w);
    out_s.cov1_kind = vec4<f32>(o11, o12, o22, s.cov1_kind.w);
    out_s.anim_extra = vec4<f32>(s.anim_extra.xyz, bitcast<f32>(packed_n));
    live_splats[dst_idx] = out_s;
}
