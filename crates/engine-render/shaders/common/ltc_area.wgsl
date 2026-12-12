// Linearly Transformed Cosines (LTC) Area Light Evaluation Library (Heitz et al. 2016)
// Supports Rect (exact upper-hemisphere clipped quad + Barn Doors), Disk (analytic elliptic cone),
// and Tube / Capsule (exact closed-form cylinder-segment LTC + spherical endcaps).
// Included in `compose_deferred_wgsl`, `compose_wgsl`, `compose_volume_wgsl`, and `compose_vol_splat_shade_wgsl`.

const LTC_LUT_SIZE_F: f32 = 64.0;
const LTC_LUT_SCALE: f32 = (LTC_LUT_SIZE_F - 1.0) / LTC_LUT_SIZE_F;
const LTC_LUT_BIAS: f32 = 0.5 / LTC_LUT_SIZE_F;

const AREA_SHAPE_RECT: u32 = 0u;
const AREA_SHAPE_DISK: u32 = 1u;
const AREA_SHAPE_TUBE: u32 = 2u;

struct GpuAreaLight {
    pos_inv_radius: vec4<f32>,  // xyz = pos, w = 1 / radius
    color_intensity: vec4<f32>, // rgb = lin_color * intensity, w = voxel_shadow_strength
    normal_packed: vec4<f32>,   // xyz = normal, w = packed(shape:4 | shadow_slot:8 | vol_slot:4 | flags:8)
    right_half_w: vec4<f32>,    // xyz = right, w = half_width (Tube: half segment length)
    up_half_h: vec4<f32>,       // xyz = up, w = half_height
    area_params: vec4<f32>,     // x = tube_radius, y = cos_barn_angle, z = barn_door_length, w = pcss_emitter_size
};

struct AreaLightRepPoint {
    rep_pos: vec3<f32>,
    to_rep: vec3<f32>,
    dist: f32,
    dir: vec3<f32>,
    facing: f32,
    window_atten: f32,
};

// Shared closest/representative point + smooth radius window + barn-door attenuation
// Used by Deferred Area Shadows, Surfel GI, Froxel Volumetric Fog, and Volume Raymarch/VolSplats!
fn eval_area_light_rep_point(al: GpuAreaLight, world_pos: vec3<f32>) -> AreaLightRepPoint {
    let packed = bitcast<u32>(al.normal_packed.w);
    let shape = packed & 0xFu;
    let flags = (packed >> 16u) & 0xFFu;
    let two_sided = (flags & 1u) != 0u;
    let has_barn = (flags & 4u) != 0u;

    let l_pos = al.pos_inv_radius.xyz;
    let l_n = al.normal_packed.xyz;
    let l_r = al.right_half_w.xyz;
    let l_u = al.up_half_h.xyz;
    let hw = al.right_half_w.w;
    let hh = al.up_half_h.w;
    let rel = world_pos - l_pos;

    var rep_pos = l_pos;
    var facing = 1.0;

    if (shape == AREA_SHAPE_TUBE) {
        let proj = clamp(dot(rel, l_r), -hw, hw);
        rep_pos = l_pos + l_r * proj;
        facing = 1.0;
    } else {
        let plane_d = dot(rel, l_n);
        if (!two_sided && plane_d <= 1e-4) {
            return AreaLightRepPoint(l_pos, l_pos - world_pos, 1e6, l_n, 0.0, 0.0);
        }
        var lx = dot(rel, l_r);
        var ly = dot(rel, l_u);
        if (shape == AREA_SHAPE_DISK) {
            let nx = lx / max(hw, 1e-4);
            let ny = ly / max(hh, 1e-4);
            let r2 = nx * nx + ny * ny;
            if (r2 > 1.0) {
                let inv_len = inverseSqrt(r2);
                lx = lx * inv_len;
                ly = ly * inv_len;
            }
        } else {
            lx = clamp(lx, -hw, hw);
            ly = clamp(ly, -hh, hh);
        }
        rep_pos = l_pos + l_r * lx + l_u * ly;

        let abs_pd = abs(plane_d);
        let to_c_len = max(length(rel), 1e-4);
        facing = clamp(abs_pd / to_c_len, 0.0, 1.0);

        // Smooth Barn Door angular shaping (UE5 RectLight barn door model)
        if (has_barn) {
            let cos_barn = al.area_params.y;
            let barn_len = al.area_params.z;
            let sin_barn = sqrt(max(1.0 - cos_barn * cos_barn, 1e-4));
            let tan_barn = sin_barn / max(cos_barn, 1e-3);
            // Expand emitter edge along flaps by `barn_len * sin_barn` and forward by `barn_len * cos_barn`
            let eff_d = max(abs_pd - barn_len * cos_barn, 0.0);
            let allowed_x = hw + barn_len * sin_barn + eff_d * tan_barn;
            let allowed_y = hh + barn_len * sin_barn + eff_d * tan_barn;
            let over_x = max(abs(dot(rel, l_r)) - allowed_x, 0.0);
            let over_y = max(abs(dot(rel, l_u)) - allowed_y, 0.0);
            let fade_w = max(0.15 * max(abs_pd, 0.25), 0.05);
            let bx = 1.0 - smoothstep(0.0, fade_w, over_x);
            let by = 1.0 - smoothstep(0.0, fade_w, over_y);
            facing = facing * bx * by;
        }
    }

    let to_rep = rep_pos - world_pos;
    let dist_sq = dot(to_rep, to_rep);
    let dist = sqrt(max(dist_sq, 1e-6));
    let inv_r = al.pos_inv_radius.w;
    let ratio_sq = dist_sq * inv_r * inv_r;
    let win = clamp(1.0 - ratio_sq * ratio_sq, 0.0, 1.0);
    let window_atten = win * win;
    let dir = to_rep / dist;
    return AreaLightRepPoint(rep_pos, to_rep, dist, dir, facing, window_atten);
}

// ─── LTC Core Math (Heitz et al. 2016) ───────────────────────────────────────

fn ltc_integrate_edge_vec(v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
    let x = dot(v1, v2);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    let theta_sintheta = select(
        0.5 * inverseSqrt(max(1.0 - x * x, 1e-7)) - v,
        v,
        x > 0.0
    );
    return cross(v1, v2) * theta_sintheta;
}

// Clip a 4-vertex polygon against the upper hemisphere plane `z >= 0` (returns 0..5 vertices).
struct ClippedPoly5 {
    v0: vec3<f32>,
    v1: vec3<f32>,
    v2: vec3<f32>,
    v3: vec3<f32>,
    v4: vec3<f32>,
    n: u32,
};

fn ltc_clip_quad_to_horizon(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, p3: vec3<f32>) -> ClippedPoly5 {
    var config = 0u;
    if (p0.z > 0.0) { config = config + 1u; }
    if (p1.z > 0.0) { config = config + 2u; }
    if (p2.z > 0.0) { config = config + 4u; }
    if (p3.z > 0.0) { config = config + 8u; }

    var out: ClippedPoly5;
    out.v0 = p0;
    out.v1 = p1;
    out.v2 = p2;
    out.v3 = p3;
    out.v4 = p0;
    out.n = 0u;

    switch (config) {
        case 0u: {
            out.n = 0u;
        }
        case 1u: {
            out.n = 3u;
            out.v0 = p0;
            out.v1 = -p1.z * p0 + p0.z * p1;
            out.v2 = -p3.z * p0 + p0.z * p3;
        }
        case 2u: {
            out.n = 3u;
            out.v0 = -p0.z * p1 + p1.z * p0;
            out.v1 = p1;
            out.v2 = -p2.z * p1 + p1.z * p2;
        }
        case 3u: {
            out.n = 4u;
            out.v0 = p0;
            out.v1 = p1;
            out.v2 = -p2.z * p1 + p1.z * p2;
            out.v3 = -p3.z * p0 + p0.z * p3;
        }
        case 4u: {
            out.n = 3u;
            out.v0 = -p3.z * p2 + p2.z * p3;
            out.v1 = -p1.z * p2 + p2.z * p1;
            out.v2 = p2;
        }
        case 5u: {
            out.n = 0u; // impossible for convex quad
        }
        case 6u: {
            out.n = 4u;
            out.v0 = -p0.z * p1 + p1.z * p0;
            out.v1 = p1;
            out.v2 = p2;
            out.v3 = -p3.z * p2 + p2.z * p3;
        }
        case 7u: {
            out.n = 5u;
            out.v0 = p0;
            out.v1 = p1;
            out.v2 = p2;
            out.v3 = -p3.z * p2 + p2.z * p3;
            out.v4 = -p3.z * p0 + p0.z * p3;
        }
        case 8u: {
            out.n = 3u;
            out.v0 = -p0.z * p3 + p3.z * p0;
            out.v1 = -p2.z * p3 + p3.z * p2;
            out.v2 = p3;
        }
        case 9u: {
            out.n = 4u;
            out.v0 = p0;
            out.v1 = -p1.z * p0 + p0.z * p1;
            out.v2 = -p2.z * p3 + p3.z * p2;
            out.v3 = p3;
        }
        case 10u: {
            out.n = 0u; // impossible for convex quad
        }
        case 11u: {
            out.n = 5u;
            out.v0 = p0;
            out.v1 = p1;
            out.v2 = -p2.z * p1 + p1.z * p2;
            out.v3 = -p2.z * p3 + p3.z * p2;
            out.v4 = p3;
        }
        case 12u: {
            out.n = 4u;
            out.v0 = -p1.z * p2 + p2.z * p1;
            out.v1 = p2;
            out.v2 = p3;
            out.v3 = -p0.z * p3 + p3.z * p0;
        }
        case 13u: {
            out.n = 5u;
            out.v0 = p0;
            out.v1 = -p1.z * p0 + p0.z * p1;
            out.v2 = -p1.z * p2 + p2.z * p1;
            out.v3 = p2;
            out.v4 = p3;
        }
        case 14u: {
            out.n = 5u;
            out.v0 = -p0.z * p1 + p1.z * p0;
            out.v1 = p1;
            out.v2 = p2;
            out.v3 = p3;
            out.v4 = -p0.z * p3 + p3.z * p0;
        }
        case 15u: {
            out.n = 4u;
            out.v0 = p0;
            out.v1 = p1;
            out.v2 = p2;
            out.v3 = p3;
        }
        default: {
            out.n = 0u;
        }
    }
    return out;
}

fn ltc_eval_quad_form_factor(
    q0: vec3<f32>,
    q1: vec3<f32>,
    q2: vec3<f32>,
    q3: vec3<f32>
) -> f32 {
    let poly = ltc_clip_quad_to_horizon(q0, q1, q2, q3);
    if (poly.n < 3u) {
        return 0.0;
    }
    let u0 = normalize(poly.v0);
    let u1 = normalize(poly.v1);
    let u2 = normalize(poly.v2);
    var vsum = ltc_integrate_edge_vec(u0, u1) + ltc_integrate_edge_vec(u1, u2);
    if (poly.n == 3u) {
        vsum = vsum + ltc_integrate_edge_vec(u2, u0);
    } else if (poly.n == 4u) {
        let u3 = normalize(poly.v3);
        vsum = vsum + ltc_integrate_edge_vec(u2, u3) + ltc_integrate_edge_vec(u3, u0);
    } else {
        let u3 = normalize(poly.v3);
        let u4 = normalize(poly.v4);
        vsum = vsum + ltc_integrate_edge_vec(u2, u3) + ltc_integrate_edge_vec(u3, u4) + ltc_integrate_edge_vec(u4, u0);
    }
    // `abs(vsum.z) / (2 * PI)` yields exact cosine-weighted irradiance in [0, 1] regardless of CW/CCW winding.
    return clamp(abs(vsum.z) * (0.5 * 0.31830988618), 0.0, 1.0);
}

// Analytic Elliptic/Circular Disk LTC Form Factor (zero polygon faceting, off-center mirror accurate!)
fn ltc_eval_disk_form_factor(
    ltc_lut: texture_2d_array<f32>,
    samp: sampler,
    c_m: vec3<f32>,
    v1_m: vec3<f32>,
    v2_m: vec3<f32>
) -> f32 {
    // Diagonalize 2x2 Gram matrix of `(v1_m, v2_m)` to orthogonal semi-axes `(ax, bx)` of the transformed ellipse
    let d11 = dot(v1_m, v1_m);
    let d22 = dot(v2_m, v2_m);
    let d12 = dot(v1_m, v2_m);
    var ax = v1_m;
    var bx = v2_m;
    if (abs(d12) > 1e-5 * sqrt(max(d11 * d22, 1e-10))) {
        let angle = 0.5 * atan2(2.0 * d12, d11 - d22);
        let ca = cos(angle);
        let sa = sin(angle);
        ax = v1_m * ca + v2_m * sa;
        bx = -v1_m * sa + v2_m * ca;
    }

    let ua0 = normalize(c_m - ax);
    let ua1 = normalize(c_m + ax);
    let ub0 = normalize(c_m - bx);
    let ub1 = normalize(c_m + bx);

    let centroid = ua0 + ua1 + ub0 + ub1;
    let c_len_sq = dot(centroid, centroid);
    var cone_axis: vec3<f32>;
    if (c_len_sq > 1e-6) {
        cone_axis = centroid * inverseSqrt(c_len_sq);
    } else {
        cone_axis = normalize(c_m);
    }

    let sin_a = sqrt(clamp(0.5 * (1.0 - dot(ua0, ua1)), 0.0, 1.0));
    let sin_b = sqrt(clamp(0.5 * (1.0 - dot(ub0, ub1)), 0.0, 1.0));
    let len = clamp(sin_a * sin_b, 0.0, 1.0);
    if (len <= 1e-6) {
        return 0.0;
    }
    let sigma = sqrt(len);
    let z = clamp(cone_axis.z, -1.0, 1.0);
    if (z >= sigma) {
        return clamp(z * len, 0.0, 1.0);
    }
    if (z <= -sigma) {
        return 0.0;
    }
    let uv = vec2<f32>(z * 0.5 + 0.5, sigma) * LTC_LUT_SCALE + vec2<f32>(LTC_LUT_BIAS);
    return clamp(textureSampleLevel(ltc_lut, samp, uv, 1, 0.0).b, 0.0, 1.0);
}

// Exact Closed-Form Cylinder-Segment + Spherical Endcaps LTC Form Factor for Tube / Capsule Lights
fn ltc_eval_tube_form_factor(
    p1_in: vec3<f32>,
    p2_in: vec3<f32>,
    radius_eff: f32
) -> f32 {
    // Clip segment `p1..p2` to upper hemisphere `z >= 0`
    if (p1_in.z <= 0.0 && p2_in.z <= 0.0) {
        return 0.0;
    }
    var p1 = p1_in;
    var p2 = p2_in;
    if (p1.z < 0.0) {
        let t = -p1.z / max(p2.z - p1.z, 1e-5);
        p1 = mix(p1, p2, clamp(t, 0.0, 1.0));
    } else if (p2.z < 0.0) {
        let t = -p2.z / max(p1.z - p2.z, 1e-5);
        p2 = mix(p2, p1, clamp(t, 0.0, 1.0));
    }

    let seg = p2 - p1;
    let seg_len = length(seg);
    var tube_ff = 0.0;
    if (seg_len > 1e-4) {
        let x_axis = seg / seg_len;
        let s1 = dot(p1, x_axis);
        let s2 = s1 + seg_len;
        let c = p1 - x_axis * s1;
        let d = max(length(c), max(radius_eff, 1e-3));
        let y_axis = c / d;
        let t1 = s1 / d;
        let t2 = s2 / d;
        let inv1 = 1.0 / (1.0 + t1 * t1);
        let inv2 = 1.0 / (1.0 + t2 * t2);
        let term_y = y_axis.z * ((atan(t2) - atan(t1)) + (t2 * inv2 - t1 * inv1));
        let term_x = x_axis.z * (inv1 - inv2);
        tube_ff = max((radius_eff / (3.14159265359 * d)) * (term_y + term_x), 0.0);
    }

    // Add spherical endcaps (ensures smooth transition to a sphere light as length -> 0)
    let r2 = radius_eff * radius_eff;
    let d1_sq = dot(p1_in, p1_in);
    let d2_sq = dot(p2_in, p2_in);
    var cap_ff = 0.0;
    if (p1_in.z > 0.0) {
        cap_ff = cap_ff + 0.5 * (p1_in.z * inverseSqrt(max(d1_sq, 1e-6))) * (r2 / max(d1_sq + r2, 1e-4));
    }
    if (p2_in.z > 0.0) {
        cap_ff = cap_ff + 0.5 * (p2_in.z * inverseSqrt(max(d2_sq, 1e-6))) * (r2 / max(d2_sq + r2, 1e-4));
    }
    return clamp(tube_ff + cap_ff, 0.0, 1.0);
}

struct LtcAreaResult {
    diffuse_ff: f32,
    specular_ff: f32,
    spec_fresnel: vec3<f32>,
};

// Unified Area Light LTC Evaluator (Rect / Disk / Tube) in Deferred PBR
fn eval_ltc_area_light(
    ltc_lut: texture_2d_array<f32>,
    samp: sampler,
    al: GpuAreaLight,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
    f90: f32,
    NoV: f32
) -> LtcAreaResult {
    let packed = bitcast<u32>(al.normal_packed.w);
    let shape = packed & 0xFu;
    let flags = (packed >> 16u) & 0xFFu;
    let two_sided = (flags & 1u) != 0u;
    let has_barn = (flags & 4u) != 0u;

    let l_pos = al.pos_inv_radius.xyz;
    let l_n = al.normal_packed.xyz;
    let l_r = al.right_half_w.xyz;
    let l_u = al.up_half_h.xyz;
    let hw = al.right_half_w.w;
    let hh = al.up_half_h.w;

    // Front-side culling for single-sided Rect / Disk
    let rel_from_light = world_pos - l_pos;
    if (shape != AREA_SHAPE_TUBE && !two_sided && dot(rel_from_light, l_n) <= 1e-4) {
        return LtcAreaResult(0.0, 0.0, vec3<f32>(0.0));
    }

    // Lookup LTC M^{-1} (layer 0) and GGX split-sum Fresnel `[A, B]` (layer 1)
    let lut_u = sqrt(clamp(1.0 - NoV, 0.0, 1.0));
    let lut_v = clamp(roughness, 0.04, 1.0);
    let lut_uv = vec2<f32>(lut_u, lut_v) * LTC_LUT_SCALE + vec2<f32>(LTC_LUT_BIAS);
    let t1 = textureSampleLevel(ltc_lut, samp, lut_uv, 0, 0.0);
    let t2 = textureSampleLevel(ltc_lut, samp, lut_uv, 1, 0.0);

    let minv = mat3x3<f32>(
        vec3<f32>(t1.x, 0.0, t1.z),
        vec3<f32>(0.0,  1.0, 0.0 ),
        vec3<f32>(t1.y, 0.0, t1.w)
    );
    let spec_fresnel = f0 * t2.x + vec3<f32>(f90) * t2.y;

    // Build orthonormal tangent frame around `n` with `+X` aligned to projected view vector `v`
    let v_proj = v - n * dot(v, n);
    let vp_len_sq = dot(v_proj, v_proj);
    var t_x: vec3<f32>;
    if (vp_len_sq > 1e-6) {
        t_x = v_proj * inverseSqrt(vp_len_sq);
    } else {
        let up_h = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
        t_x = normalize(cross(up_h, n));
    }
    let t_y = cross(n, t_x);
    // World -> Tangent matrix (rows = t_x, t_y, n)
    let w2t = transpose(mat3x3<f32>(t_x, t_y, n));

    var diff_ff = 0.0;
    var spec_ff = 0.0;

    if (shape == AREA_SHAPE_RECT) {
        let ex = l_r * hw;
        let ey = l_u * hh;
        let c_t = w2t * (l_pos - world_pos);
        let ex_t = w2t * ex;
        let ey_t = w2t * ey;

        let q0 = c_t - ex_t - ey_t;
        let q1 = c_t + ex_t - ey_t;
        let q2 = c_t + ex_t + ey_t;
        let q3 = c_t - ex_t + ey_t;

        diff_ff = ltc_eval_quad_form_factor(q0, q1, q2, q3);
        spec_ff = ltc_eval_quad_form_factor(minv * q0, minv * q1, minv * q2, minv * q3);
    } else if (shape == AREA_SHAPE_DISK) {
        let c_t = w2t * (l_pos - world_pos);
        let v1_t = w2t * (l_r * hw);
        let v2_t = w2t * (l_u * hh);
        diff_ff = ltc_eval_disk_form_factor(ltc_lut, samp, c_t, v1_t, v2_t);
        spec_ff = ltc_eval_disk_form_factor(ltc_lut, samp, minv * c_t, minv * v1_t, minv * v2_t);
    } else {
        // AREA_SHAPE_TUBE
        let half_seg = l_r * hw;
        let tube_r = al.area_params.x;
        let p1_t = w2t * ((l_pos - half_seg) - world_pos);
        let p2_t = w2t * ((l_pos + half_seg) - world_pos);
        diff_ff = ltc_eval_tube_form_factor(p1_t, p2_t, tube_r);

        // Anisotropic transverse radius scale under `minv`
        let seg_t = p2_t - p1_t;
        let mid_t = 0.5 * (p1_t + p2_t);
        let ortho_raw = cross(seg_t, mid_t);
        let ortho_len_sq = dot(ortho_raw, ortho_raw);
        let ortho_dir = select(vec3<f32>(0.0, 1.0, 0.0), ortho_raw * inverseSqrt(ortho_len_sq), ortho_len_sq > 1e-6);
        let r_scale = clamp(length(minv * ortho_dir), 0.1, 16.0);
        spec_ff = ltc_eval_tube_form_factor(minv * p1_t, minv * p2_t, tube_r * r_scale);
    }

    // Apply Barn Door directional shaping if enabled (Rect / Disk)
    if (has_barn && shape != AREA_SHAPE_TUBE) {
        let abs_pd = abs(dot(rel_from_light, l_n));
        let cos_barn = al.area_params.y;
        let barn_len = al.area_params.z;
        let sin_barn = sqrt(max(1.0 - cos_barn * cos_barn, 1e-4));
        let tan_barn = sin_barn / max(cos_barn, 1e-3);
        let eff_d = max(abs_pd - barn_len * cos_barn, 0.0);
        let allowed_x = hw + barn_len * sin_barn + eff_d * tan_barn;
        let allowed_y = hh + barn_len * sin_barn + eff_d * tan_barn;
        let over_x = max(abs(dot(rel_from_light, l_r)) - allowed_x, 0.0);
        let over_y = max(abs(dot(rel_from_light, l_u)) - allowed_y, 0.0);
        let fade_w = max(0.15 * max(abs_pd, 0.25), 0.05);
        let barn_atten = (1.0 - smoothstep(0.0, fade_w, over_x)) * (1.0 - smoothstep(0.0, fade_w, over_y));
        diff_ff = diff_ff * barn_atten;
        spec_ff = spec_ff * barn_atten;
    }

    return LtcAreaResult(diff_ff, spec_ff, spec_fresnel);
}
