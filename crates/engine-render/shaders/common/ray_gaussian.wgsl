// Shared 8-Splat Sub-Cluster BVH + Singularity-Free Adjugate Ray-Gaussian Shadow Intersection Library.
// Used by `rt_shadow_trace.wgsl`, `rt_glossy_trace.wgsl`, `megalights_trace.wgsl`, `world_rc.wgsl`, `vol_splat_shade.wgsl`, and `volfog_inject.wgsl`.
//
// Hierarchy per 256-splat `SplatClusterGpu`:
//   - TLAS (`ShadowBvhNodeGpu`, 32B): World-space SAH-Binned BVH2 over active clusters.
//   - Sub-Cluster Micro-Tree (`QuantizedAabb8B`, 8B x 36 = 288B/cluster):
//       * [0..4):   4 coarse 64-splat macro-groups (each covering 8 leaf buckets)
//       * [4..36): 32 tight 8-splat leaf buckets (Morton-ordered via `sub_perm` u8[256])
//   - Adjugate Ray-Gaussian intersection eliminates `det(Sigma)` division -> zero singularity on flat 2D disks!

const SUB_CLUSTER_BUCKET_STRIDE: u32 = 36u; // 4 macro groups + 32 leaf buckets of 8 splats
const SUB_CLUSTER_PERM_WORDS: u32 = 64u;    // 256 x u8 packed into 64 u32 words
const CLUSTER_FLAG_SHARED_BLAS: u32 = 1u << 5u;

/// Resolve canonical BLAS sub-cluster index for `sub_buckets` / `sub_perm` / `sub_surfel_cards`.
/// When `CLUSTER_FLAG_SHARED_BLAS` is set on a cluster in `clusters_buf`, `lod_budget` carries the
/// bitcast canonical `blas_cluster_id`; otherwise falls back to `cid`.
fn resolve_cluster_blas_id(count_opacity_flags: u32, lod_budget_f: f32, cid: u32) -> u32 {
    let cflags = count_opacity_flags >> 17u;
    if ((cflags & CLUSTER_FLAG_SHARED_BLAS) != 0u) {
        return bitcast<u32>(lod_budget_f);
    }
    return cid;
}

// Leaf flags packed into `ShadowBvhNodeGpu.node_meta` bits [8..16]:
const BVH_LEAF_FLAG_WORLD_LIVE: u32 = 1u << 8u;
const BVH_LEAF_FLAG_DYNAMIC: u32 = 1u << 9u;
const BVH_LEAF_FLAG_OPAQUE_ONLY: u32 = 1u << 10u;
const BVH_LEAF_FLAG_NO_SHADOW: u32 = 1u << 11u;
const BVH_LEAF_FLAG_NO_GI: u32 = 1u << 12u;

struct ShadowBvhNodeGpu {
    aabb_min: vec3<f32>,
    left_or_cluster: u32, // internal: left child index (right = left + 1); leaf: cluster_idx
    aabb_max: vec3<f32>,
    node_meta: u32,       // bit31=is_leaf, bits[0..8]=max_op_u8, bits[8..16]=flags, bits[16..31]=splat_count
};

struct QuantizedAabb8B {
    min_xyz_max_x: u32, // [min_x:u8 | min_y:u8 | min_z:u8 | max_x:u8]
    max_yz_meta: u32,   // [max_y:u8 | max_z:u8 | (count_u4 | (max_op_q4 << 4)) | flags:u8]
};

// Option 2B 8-byte pre-baked surfel card per 8-splat bucket (32) and 64-splat macro-group (4) = 288 B / cluster.
struct BucketSurfel8B {
    // Shared-exponent HDR linear RGB9E5 (linear albedo + emissive)
    rgb9e5_rad: u32,
    // bits[0..8]=oct_x, bits[8..16]=oct_y (instance-local normal), bits[16..24]=fill_u8, bits[24..32]=sphere_ratio_u8
    oct16_fill_sph: u32,
};

fn pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let safe_in = vec3<f32>(
        select(0.0, rgb_in.r, rgb_in.r > 0.0),
        select(0.0, rgb_in.g, rgb_in.g > 0.0),
        select(0.0, rgb_in.b, rgb_in.b > 0.0),
    );
    let rgb = min(safe_in, vec3<f32>(65408.0));
    let max_c = max(max(rgb.r, rgb.g), rgb.b);
    if (!(max_c > 1e-7)) {
        return 0u;
    }
    let exp_shared = clamp(i32(floor(log2(max_c))) + 16, 0, 31);
    let denom = exp2(f32(exp_shared - 15 - 9));
    let rm = min(u32(floor(rgb.r / denom + 0.5)), 511u);
    let gm = min(u32(floor(rgb.g / denom + 0.5)), 511u);
    let bm = min(u32(floor(rgb.b / denom + 0.5)), 511u);
    return rm | (gm << 9u) | (bm << 18u) | (u32(exp_shared) << 27u);
}

fn unpack_rgb9e5(bits: u32) -> vec3<f32> {
    if (bits == 0u) {
        return vec3<f32>(0.0);
    }
    let exp_shared = i32((bits >> 27u) & 0x1Fu);
    let scale = exp2(f32(exp_shared - 15 - 9));
    let r = f32(bits & 0x1FFu);
    let g = f32((bits >> 9u) & 0x1FFu);
    let b = f32((bits >> 18u) & 0x1FFu);
    return vec3<f32>(r, g, b) * scale;
}

fn oct_encode_u16(n_in: vec3<f32>) -> u32 {
    let len2 = dot(n_in, n_in);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in * inverseSqrt(len2), len2 > 1e-6);
    var p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    let uv = clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    let ox = u32(round(uv.x * 255.0)) & 0xFFu;
    let oy = u32(round(uv.y * 255.0)) & 0xFFu;
    return ox | (oy << 8u);
}

fn oct_decode_u16(bits: u32) -> vec3<f32> {
    let uv = vec2<f32>(f32(bits & 0xFFu), f32((bits >> 8u) & 0xFFu)) * (1.0 / 255.0);
    let f = uv * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    let len2 = dot(n, n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n * inverseSqrt(len2), len2 > 1e-6);
}

struct RayHitGaussian {
    t: f32,
    alpha: f32,
};

struct RayLocalTransform {
    origin: vec3<f32>,
    dir: vec3<f32>,
    valid: bool,
};

fn safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        select(1.0 / d.x, select(-1e20, 1e20, d.x >= 0.0), abs(d.x) < 1e-8),
        select(1.0 / d.y, select(-1e20, 1e20, d.y >= 0.0), abs(d.y) < 1e-8),
        select(1.0 / d.z, select(-1e20, 1e20, d.z >= 0.0), abs(d.z) < 1e-8)
    );
}

// Fast slab ray-AABB intersection. Returns vec2(t_near, t_far); hit iff `t_near <= t_far`.
fn ray_aabb_slab(
    ro: vec3<f32>,
    inv_d: vec3<f32>,
    bmin: vec3<f32>,
    bmax: vec3<f32>,
    t_min: f32,
    t_max: f32
) -> vec2<f32> {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin3 = min(t0, t1);
    let tmax3 = max(t0, t1);
    let tn = max(max(tmin3.x, tmin3.y), max(tmin3.z, t_min));
    let tf = min(min(tmax3.x, tmax3.y), min(tmax3.z, t_max));
    return vec2<f32>(tn, tf);
}

fn decode_quantized_aabb_min(q: QuantizedAabb8B, p_min: vec3<f32>, p_ext: vec3<f32>) -> vec3<f32> {
    let qx = f32(q.min_xyz_max_x & 0xFFu);
    let qy = f32((q.min_xyz_max_x >> 8u) & 0xFFu);
    let qz = f32((q.min_xyz_max_x >> 16u) & 0xFFu);
    return p_min + vec3<f32>(qx, qy, qz) * (p_ext * (1.0 / 255.0));
}

fn decode_quantized_aabb_max(q: QuantizedAabb8B, p_min: vec3<f32>, p_ext: vec3<f32>) -> vec3<f32> {
    let qx = f32((q.min_xyz_max_x >> 24u) & 0xFFu);
    let qy = f32(q.max_yz_meta & 0xFFu);
    let qz = f32((q.max_yz_meta >> 8u) & 0xFFu);
    return p_min + vec3<f32>(qx, qy, qz) * (p_ext * (1.0 / 255.0));
}

fn quantized_aabb_count(q: QuantizedAabb8B) -> u32 {
    return (q.max_yz_meta >> 16u) & 0xFu;
}

// Transform world-space ray `(world_o, world_d)` into instance local space via exact 3x3 cofactor inverse.
// Preserves exact parametric `t`: `world_o + t * world_d` maps to `local_o + t * local_d` (non-unit `local_d`!).
fn transform_ray_to_instance_local(
    model: mat4x4<f32>,
    world_o: vec3<f32>,
    world_d: vec3<f32>
) -> RayLocalTransform {
    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let t = model[3].xyz;

    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let det = dot(c0, r0);
    if (abs(det) < 1e-10) {
        return RayLocalTransform(world_o, world_d, false);
    }
    let inv_det = 1.0 / det;
    let rel_o = world_o - t;
    let lo = vec3<f32>(dot(r0, rel_o), dot(r1, rel_o), dot(r2, rel_o)) * inv_det;
    let ld = vec3<f32>(dot(r0, world_d), dot(r1, world_d), dot(r2, world_d)) * inv_det;
    return RayLocalTransform(lo, ld, true);
}

// Singularity-free Adjugate 3D Ray-Gaussian Maximum Response Intersection.
// Works identically for 3D ellipsoids AND zero-thickness flat 2D disk surfels (det(Sigma) == 0)!
// Note: `local_d` may be non-unit (under non-uniform instance scale); returned `t` is in exact WORLD units!
fn intersect_gaussian_adjugate(
    local_o: vec3<f32>,
    local_d: vec3<f32>,
    mu: vec3<f32>,
    cov0: vec3<f32>, // (xx, xy, xz)
    cov1: vec3<f32>, // (yy, yz, zz)
    opacity: f32,
    inv_scale_sq: f32,
    is_hard_disc: bool,
    t_min: f32,
    t_max: f32
) -> RayHitGaussian {
    let p = local_o - mu;

    let xx = cov0.x;
    let xy = cov0.y;
    let xz = cov0.z;
    let yy = cov1.x;
    let yz = cov1.y;
    let zz = cov1.z;

    // Symmetric adjugate A = adj(Sigma) = det(Sigma) * Sigma^{-1}
    let a00 = yy * zz - yz * yz;
    let a01 = xz * yz - xy * zz;
    let a02 = xy * yz - xz * yy;
    let a11 = xx * zz - xz * xz;
    let a12 = xy * xz - xx * yz;
    let a22 = xx * yy - xy * xy;

    // A * d
    let ad = vec3<f32>(
        a00 * local_d.x + a01 * local_d.y + a02 * local_d.z,
        a01 * local_d.x + a11 * local_d.y + a12 * local_d.z,
        a02 * local_d.x + a12 * local_d.y + a22 * local_d.z
    );
    let denom = dot(local_d, ad);
    if (denom <= 1e-14) {
        return RayHitGaussian(0.0, 0.0);
    }

    // Maximum-response parametric distance along ray (exact world distance t)
    let t_hit = -dot(p, ad) / denom;
    if (t_hit <= t_min || t_hit >= t_max) {
        return RayHitGaussian(0.0, 0.0);
    }

    // w = p x d; squared Mahalanobis distance M^2 = (w^T Sigma w) / (d^T adj(Sigma) d) * inv_scale_sq
    let w = cross(p, local_d);
    let sw = vec3<f32>(
        xx * w.x + xy * w.y + xz * w.z,
        xy * w.x + yy * w.y + yz * w.z,
        xz * w.x + yz * w.y + zz * w.z
    );
    let m2 = max(dot(w, sw) / denom, 0.0) * inv_scale_sq;

    if (is_hard_disc) {
        // HardDisc analytical cutoff matching `splat_raster.wgsl` (`(0.88 * 1.8)^2 = 2.509`)
        if (m2 > 2.51) {
            return RayHitGaussian(0.0, 0.0);
        }
        return RayHitGaussian(t_hit, opacity);
    }

    // SoftGaussian Mahalanobis cutoff (`-0.5 * m2 < -3.8` => `m2 > 7.6`)
    if (m2 > 7.6) {
        return RayHitGaussian(0.0, 0.0);
    }
    let alpha = opacity * exp(-0.5 * m2);
    return RayHitGaussian(t_hit, alpha);
}

// Compute unit cone sample direction around `axis` given uniform random `(u1, u2)` in `[0, 1)^2`
// and cone half-angle `tan_half_angle`.
fn sample_cone_dir(axis: vec3<f32>, tan_half_angle: f32, u1: f32, u2: f32) -> vec3<f32> {
    if (tan_half_angle <= 1e-5) {
        return axis;
    }
    let r = sqrt(clamp(u1, 0.0, 1.0)) * tan_half_angle;
    let phi = u2 * 6.28318530718;
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(axis.y) < 0.96);
    let tangent = normalize(cross(up, axis));
    let bitangent = cross(axis, tangent);
    return normalize(axis + tangent * (r * cos(phi)) + bitangent * (r * sin(phi)));
}
