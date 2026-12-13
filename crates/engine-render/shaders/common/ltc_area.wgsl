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
    normal_packed: vec4<f32>,   // xyz = normal, w = packed(shape:4 | shadow_slot:8 | vol_slot:4 | flags:8 | tex_slot:5)
    right_half_w: vec4<f32>,    // xyz = right, w = half_width (Tube: half segment length)
    up_half_h: vec4<f32>,       // xyz = up, w = half_height
    area_params: vec4<f32>,     // x = tube_radius, y = cos_barn_angle, z = barn_door_length, w = pcss_emitter_size
    vis_tex_params: vec4<f32>,  // x = camera_visibility_scale, y = softbox_vignette, z = uv_scale_x, w = uv_scale_y
};

struct AreaLightRepPoint {
    rep_pos: vec3<f32>,
    to_rep: vec3<f32>,
    dist: f32,
    dir: vec3<f32>,
    facing: f32,
    window_atten: f32,
    barn_atten: f32,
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
    var barn_atten = 1.0;

    if (shape == AREA_SHAPE_TUBE) {
        let proj = clamp(dot(rel, l_r), -hw, hw);
        rep_pos = l_pos + l_r * proj;
        facing = 1.0;
    } else {
        let plane_d = dot(rel, l_n);
        if (!two_sided && plane_d <= 1e-4) {
            return AreaLightRepPoint(l_pos, l_pos - world_pos, 1e6, l_n, 0.0, 0.0, 0.0);
        }
        let raw_lx = dot(rel, l_r);
        let raw_ly = dot(rel, l_u);
        var lx = raw_lx;
        var ly = raw_ly;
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

        // Smooth Barn Door angular shaping (UE5 RectLight barn door model) — computed ONCE and reused by LTC!
        if (has_barn) {
            let cos_barn = al.area_params.y;
            let barn_len = al.area_params.z;
            let sin_barn = sqrt(max(1.0 - cos_barn * cos_barn, 1e-4));
            let tan_barn = sin_barn / max(cos_barn, 1e-3);
            let eff_d = max(abs_pd - barn_len * cos_barn, 0.0);
            let allowed_x = hw + barn_len * sin_barn + eff_d * tan_barn;
            let allowed_y = hh + barn_len * sin_barn + eff_d * tan_barn;
            let over_x = max(abs(raw_lx) - allowed_x, 0.0);
            let over_y = max(abs(raw_ly) - allowed_y, 0.0);
            let fade_w = max(0.15 * max(abs_pd, 0.25), 0.05);
            let bx = 1.0 - smoothstep(0.0, fade_w, over_x);
            let by = 1.0 - smoothstep(0.0, fade_w, over_y);
            barn_atten = bx * by;
            facing = facing * barn_atten;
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
    return AreaLightRepPoint(rep_pos, to_rep, dist, dir, facing, window_atten, barn_atten);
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

const LIGHT_TEX_ARRAY_DIM_F: f32 = 512.0;
const LIGHT_TEX_MAX_MIP_F: f32 = 9.0;

fn apply_area_tex_uv_scale(uv: vec2<f32>, uv_scale: vec2<f32>) -> vec2<f32> {
    let uvc = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    if (abs(uv_scale.x - 1.0) > 1e-3 || abs(uv_scale.y - 1.0) > 1e-3) {
        return fract((uvc - vec2<f32>(0.5)) * uv_scale + vec2<f32>(0.5));
    }
    return uvc;
}

// Heitz et al. 2016 Section 5 — Mip-Filtered Textured Polygonal Area Light Lookup.
// `p_tl`, `p_tr`, `p_bl` are the top-left (0,0), top-right (1,0), bottom-left (0,1) corners
// in LTC cosine space (identity for diffuse, `M^{-1}` transformed for glossy specular).
fn ltc_fetch_filtered_polygon_tex(
    light_tex_array: texture_2d_array<f32>,
    samp: sampler,
    tex_slot: u32,
    uv_scale: vec2<f32>,
    p_tl: vec3<f32>,
    p_tr: vec3<f32>,
    p_bl: vec3<f32>
) -> vec3<f32> {
    let v1 = p_tr - p_tl; // +u (left -> right)
    let v2 = p_bl - p_tl; // +v (top -> bottom)
    let plane_ortho = cross(v1, v2);
    let plane_area_sq = dot(plane_ortho, plane_ortho);
    if (plane_area_sq <= 1e-12) {
        return textureSampleLevel(
            light_tex_array,
            samp,
            vec2<f32>(0.5, 0.5),
            i32(tex_slot),
            LIGHT_TEX_MAX_MIP_F
        ).rgb;
    }
    let plane_dist_x_area = dot(plane_ortho, p_tl);
    // Closest point on the transformed emitter plane to origin (converges to reflection ray hit as roughness -> 0)
    let p_proj = (plane_dist_x_area / plane_area_sq) * plane_ortho - p_tl;

    let d11 = dot(v1, v1);
    let d22 = dot(v2, v2);
    let d12 = dot(v1, v2);
    let b1 = dot(p_proj, v1);
    let b2 = dot(p_proj, v2);
    let inv_det = 1.0 / max(d11 * d22 - d12 * d12, 1e-10);
    let raw_uv = vec2<f32>((d22 * b1 - d12 * b2) * inv_det, (d11 * b2 - d12 * b1) * inv_det);
    let tex_uv = apply_area_tex_uv_scale(raw_uv, uv_scale);

    // Dimensionless distance-to-area ratio drives smooth roughness- and distance-aware mip LOD
    let dist_ratio = abs(plane_dist_x_area) / max(pow(plane_area_sq, 0.75), 1e-9);
    let lod = clamp(log2(max(LIGHT_TEX_ARRAY_DIM_F * 0.5 * dist_ratio, 1.0)), 0.0, LIGHT_TEX_MAX_MIP_F);
    return textureSampleLevel(light_tex_array, samp, tex_uv, i32(tex_slot), lod).rgb;
}

// Coarse textured Area Light sample at a representative point (for Surfel GI & Froxel VolFog).
fn eval_area_light_coarse_tex(
    light_tex_array: texture_2d_array<f32>,
    samp: sampler,
    al: GpuAreaLight,
    rep_pos: vec3<f32>,
    mip_level: f32
) -> vec3<f32> {
    let packed = bitcast<u32>(al.normal_packed.w);
    let tex_slot = (packed >> 24u) & 0x1Fu;
    if (tex_slot >= 16u) {
        return vec3<f32>(1.0);
    }
    let rel = rep_pos - al.pos_inv_radius.xyz;
    let hw = max(al.right_half_w.w, 1e-4);
    let hh = max(al.up_half_h.w, 1e-4);
    let u = dot(rel, al.right_half_w.xyz) / (2.0 * hw) + 0.5;
    let v = 0.5 - dot(rel, al.up_half_h.xyz) / (2.0 * hh);
    let tex_uv = apply_area_tex_uv_scale(vec2<f32>(u, v), al.vis_tex_params.zw);
    return textureSampleLevel(light_tex_array, samp, tex_uv, i32(tex_slot), clamp(mip_level, 0.0, LIGHT_TEX_MAX_MIP_F)).rgb;
}

// SpotLight Gobo / Cookie Projection from `LightTextureArray` (zero GpuLight struct bloat).
// `packed_bits`: bits 18..=22 = cookie_slot (0..15 valid, 31 = none), bits 23..=30 = cookie_rot_q8.
fn eval_spot_gobo(
    light_tex_array: texture_2d_array<f32>,
    samp: sampler,
    spot_dir: vec3<f32>,
    dir_from_light: vec3<f32>,
    cos_outer: f32,
    packed_bits: u32,
    mip_level: f32
) -> vec3<f32> {
    let cookie_slot = (packed_bits >> 18u) & 0x1Fu;
    if (cookie_slot >= 16u) {
        return vec3<f32>(1.0);
    }
    let z = dot(dir_from_light, spot_dir);
    if (z <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let up_h = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(spot_dir.y) > 0.96);
    let base_r = normalize(cross(up_h, spot_dir));
    let base_u = cross(spot_dir, base_r);

    let sin_outer = sqrt(max(1.0 - cos_outer * cos_outer, 1e-5));
    let tan_outer = max(sin_outer / max(cos_outer, 1e-3), 0.05);
    let p_plane = dir_from_light / z - spot_dir;
    var gx = dot(p_plane, base_r) / tan_outer;
    var gy = dot(p_plane, base_u) / tan_outer;

    let rot_q8 = (packed_bits >> 23u) & 0xFFu;
    if (rot_q8 != 0u) {
        let ang = (f32(rot_q8) / 255.0) * 6.2831853;
        let ca = cos(ang);
        let sa = sin(ang);
        let rx = gx * ca - gy * sa;
        let ry = gx * sa + gy * ca;
        gx = rx;
        gy = ry;
    }

    let uv = vec2<f32>(gx * 0.5 + 0.5, 0.5 - gy * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return vec3<f32>(0.0);
    }
    return textureSampleLevel(
        light_tex_array,
        samp,
        uv,
        i32(cookie_slot),
        clamp(mip_level, 0.0, LIGHT_TEX_MAX_MIP_F)
    ).rgb;
}

struct LtcAreaResult {
    diffuse_ff: f32,
    specular_ff: f32,
    spec_fresnel: vec3<f32>,
    diff_tex_rgb: vec3<f32>,
    spec_tex_rgb: vec3<f32>,
};

// Pixel-constant LTC LUT & tangent basis cache hoisted ONCE before the area-light loop!
struct LtcSurfaceCache {
    minv: mat3x3<f32>,
    w2t: mat3x3<f32>,
    spec_fresnel: vec3<f32>,
    roughness: f32,
};

fn prepare_ltc_surface_cache_with_basis(
    ltc_lut: texture_2d_array<f32>,
    samp: sampler,
    w2t: mat3x3<f32>,
    roughness: f32,
    f0: vec3<f32>,
    f90: f32,
    NoV: f32
) -> LtcSurfaceCache {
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
    return LtcSurfaceCache(minv, w2t, spec_fresnel, roughness);
}

fn prepare_ltc_surface_cache(
    ltc_lut: texture_2d_array<f32>,
    samp: sampler,
    n: vec3<f32>,
    v: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
    f90: f32,
    NoV: f32
) -> LtcSurfaceCache {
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
    let w2t = transpose(mat3x3<f32>(t_x, t_y, n));
    return prepare_ltc_surface_cache_with_basis(ltc_lut, samp, w2t, roughness, f0, f90, NoV);
}

// Hoisted-cache Area Light LTC Evaluator: reuses pre-sampled LUT + tangent frame + rep.barn_atten.
fn eval_ltc_area_light_cached(
    ltc_lut: texture_2d_array<f32>,
    light_tex_array: texture_2d_array<f32>,
    samp: sampler,
    al: GpuAreaLight,
    world_pos: vec3<f32>,
    cache: LtcSurfaceCache,
    barn_atten: f32,
    eval_diffuse: bool
) -> LtcAreaResult {
    let packed = bitcast<u32>(al.normal_packed.w);
    let shape = packed & 0xFu;
    let flags = (packed >> 16u) & 0xFFu;
    let two_sided = (flags & 1u) != 0u;
    let tex_slot = (packed >> 24u) & 0x1Fu;
    let has_tex = tex_slot < 16u;

    let l_pos = al.pos_inv_radius.xyz;
    let l_n = al.normal_packed.xyz;
    let l_r = al.right_half_w.xyz;
    let l_u = al.up_half_h.xyz;
    let hw = al.right_half_w.w;
    let hh = al.up_half_h.w;

    // Front-side culling for single-sided Rect / Disk
    let rel_from_light = world_pos - l_pos;
    if (shape != AREA_SHAPE_TUBE && !two_sided && dot(rel_from_light, l_n) <= 1e-4) {
        return LtcAreaResult(0.0, 0.0, vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(1.0));
    }

    let minv = cache.minv;
    let w2t = cache.w2t;

    var diff_ff = 0.0;
    var spec_ff = 0.0;
    var diff_tex_rgb = vec3<f32>(1.0);
    var spec_tex_rgb = vec3<f32>(1.0);
    let uv_scale = al.vis_tex_params.zw;

    let reuse_diff_as_spec = eval_diffuse
        && cache.roughness >= 0.90
        && dot(cache.spec_fresnel, vec3<f32>(1.0)) <= 0.18;

    if (shape == AREA_SHAPE_RECT) {
        let ex = l_r * hw;
        let ey = l_u * hh;
        let c_t = w2t * (l_pos - world_pos);
        let ex_t = w2t * ex;
        let ey_t = w2t * ey;

        let q0 = c_t - ex_t - ey_t; // bottom-left (u=0, v=1)
        let q1 = c_t + ex_t - ey_t; // bottom-right (u=1, v=1)
        let q2 = c_t + ex_t + ey_t; // top-right (u=1, v=0)
        let q3 = c_t - ex_t + ey_t; // top-left (u=0, v=0)

        // Exact upper-hemisphere horizon cull: if all 4 corners lie below the surface plane, form factor is 0.
        if (q0.z <= 0.0 && q1.z <= 0.0 && q2.z <= 0.0 && q3.z <= 0.0) {
            return LtcAreaResult(0.0, 0.0, cache.spec_fresnel, vec3<f32>(1.0), vec3<f32>(1.0));
        }

        if (eval_diffuse) {
            diff_ff = ltc_eval_quad_form_factor(q0, q1, q2, q3);
        }
        if (reuse_diff_as_spec) {
            spec_ff = diff_ff;
            if (has_tex && diff_ff > 1e-5) {
                diff_tex_rgb = ltc_fetch_filtered_polygon_tex(light_tex_array, samp, tex_slot, uv_scale, q3, q2, q0);
                spec_tex_rgb = diff_tex_rgb;
            }
        } else {
            let m0 = minv * q0;
            let m1 = minv * q1;
            let m2 = minv * q2;
            let m3 = minv * q3;
            spec_ff = ltc_eval_quad_form_factor(m0, m1, m2, m3);
            if (has_tex) {
                if (eval_diffuse && diff_ff > 1e-5) {
                    diff_tex_rgb = ltc_fetch_filtered_polygon_tex(light_tex_array, samp, tex_slot, uv_scale, q3, q2, q0);
                }
                if (spec_ff > 1e-5) {
                    spec_tex_rgb = ltc_fetch_filtered_polygon_tex(light_tex_array, samp, tex_slot, uv_scale, m3, m2, m0);
                }
            }
        }
    } else if (shape == AREA_SHAPE_DISK) {
        let c_t = w2t * (l_pos - world_pos);
        let v1_t = w2t * (l_r * hw);
        let v2_t = w2t * (l_u * hh);
        // Exact bounding-box upper-hemisphere horizon cull for elliptical disk
        if (c_t.z + abs(v1_t.z) + abs(v2_t.z) <= 0.0) {
            return LtcAreaResult(0.0, 0.0, cache.spec_fresnel, vec3<f32>(1.0), vec3<f32>(1.0));
        }
        if (eval_diffuse) {
            diff_ff = ltc_eval_disk_form_factor(ltc_lut, samp, c_t, v1_t, v2_t);
        }
        if (reuse_diff_as_spec) {
            spec_ff = diff_ff;
            if (has_tex && diff_ff > 1e-5) {
                diff_tex_rgb = ltc_fetch_filtered_polygon_tex(
                    light_tex_array, samp, tex_slot, uv_scale,
                    c_t - v1_t + v2_t, c_t + v1_t + v2_t, c_t - v1_t - v2_t
                );
                spec_tex_rgb = diff_tex_rgb;
            }
        } else {
            let mc = minv * c_t;
            let mv1 = minv * v1_t;
            let mv2 = minv * v2_t;
            spec_ff = ltc_eval_disk_form_factor(ltc_lut, samp, mc, mv1, mv2);
            if (has_tex) {
                if (eval_diffuse && diff_ff > 1e-5) {
                    diff_tex_rgb = ltc_fetch_filtered_polygon_tex(
                        light_tex_array, samp, tex_slot, uv_scale,
                        c_t - v1_t + v2_t, c_t + v1_t + v2_t, c_t - v1_t - v2_t
                    );
                }
                if (spec_ff > 1e-5) {
                    spec_tex_rgb = ltc_fetch_filtered_polygon_tex(
                        light_tex_array, samp, tex_slot, uv_scale,
                        mc - mv1 + mv2, mc + mv1 + mv2, mc - mv1 - mv2
                    );
                }
            }
        }
    } else {
        // AREA_SHAPE_TUBE
        let half_seg = l_r * hw;
        let tube_r = al.area_params.x;
        let p1_t = w2t * ((l_pos - half_seg) - world_pos);
        let p2_t = w2t * ((l_pos + half_seg) - world_pos);
        // Exact upper-hemisphere horizon cull for capsule/tube
        if (p1_t.z <= -tube_r && p2_t.z <= -tube_r) {
            return LtcAreaResult(0.0, 0.0, cache.spec_fresnel, vec3<f32>(1.0), vec3<f32>(1.0));
        }
        if (eval_diffuse) {
            diff_ff = ltc_eval_tube_form_factor(p1_t, p2_t, tube_r);
        }

        if (reuse_diff_as_spec) {
            spec_ff = diff_ff;
        } else {
            // Anisotropic transverse radius scale under `minv`
            let seg_t = p2_t - p1_t;
            let mid_t = 0.5 * (p1_t + p2_t);
            let ortho_raw = cross(seg_t, mid_t);
            let ortho_len_sq = dot(ortho_raw, ortho_raw);
            let ortho_dir = select(vec3<f32>(0.0, 1.0, 0.0), ortho_raw * inverseSqrt(ortho_len_sq), ortho_len_sq > 1e-6);
            let r_scale = clamp(length(minv * ortho_dir), 0.1, 16.0);
            spec_ff = ltc_eval_tube_form_factor(minv * p1_t, minv * p2_t, tube_r * r_scale);
        }

        if (has_tex) {
            let proj = clamp(dot(rel_from_light, l_r) / max(2.0 * hw, 1e-4) + 0.5, 0.0, 1.0);
            let tube_uv = apply_area_tex_uv_scale(vec2<f32>(proj, 0.5), uv_scale);
            if (eval_diffuse && diff_ff > 1e-5) {
                diff_tex_rgb = textureSampleLevel(light_tex_array, samp, tube_uv, i32(tex_slot), 5.0).rgb;
            }
            if (spec_ff > 1e-5) {
                if (reuse_diff_as_spec && eval_diffuse && diff_ff > 1e-5) {
                    spec_tex_rgb = diff_tex_rgb;
                } else {
                    let s_lod = clamp(cache.roughness * 6.0, 0.0, LIGHT_TEX_MAX_MIP_F);
                    spec_tex_rgb = textureSampleLevel(light_tex_array, samp, tube_uv, i32(tex_slot), s_lod).rgb;
                }
            }
        }
    }

    diff_ff = diff_ff * barn_atten;
    spec_ff = spec_ff * barn_atten;
    return LtcAreaResult(diff_ff, spec_ff, cache.spec_fresnel, diff_tex_rgb, spec_tex_rgb);
}

// Unified Area Light LTC Evaluator (retained for standalone callers; hot loops use `eval_ltc_area_light_cached`)
fn eval_ltc_area_light(
    ltc_lut: texture_2d_array<f32>,
    light_tex_array: texture_2d_array<f32>,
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
    let cache = prepare_ltc_surface_cache(ltc_lut, samp, n, v, roughness, f0, f90, NoV);
    let rep = eval_area_light_rep_point(al, world_pos);
    return eval_ltc_area_light_cached(ltc_lut, light_tex_array, samp, al, world_pos, cache, rep.barn_atten, true);
}
