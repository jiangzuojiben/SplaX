// P1: Shared 2DGS (SIGGRAPH 2024) Exact Ray-Tangent-Plane Intersection & Canonical ONB Helpers.
// Prepended to `splat_vis_pass.wgsl` and `splat_gbuf_resolve.wgsl` after `common/pbr_brdf.wgsl` + `common/splat_anim.wgsl`.
// Matches Rust `engine_splat::types::canonical_splat_onb` bit-for-bit so baked GStex UV derivatives
// align identically with GPU ray-disk tangent coordinates `(lx, ly)` with zero eigenvector sign-flip.

struct SplatOnb2dgs {
    b1: vec3<f32>,
    b2: vec3<f32>,
    n: vec3<f32>,
};

struct SplatDiskFrame {
    center_w: vec3<f32>,
    t1_w: vec3<f32>,
    t2_w: vec3<f32>,
    n_w: vec3<f32>,
    // Exact 2x2 inverse local tangent covariance: `[ic00, ic01, ic11]`
    inv_cov_t: vec3<f32>,
    max_world_r: f32,
};

struct RayDiskHit {
    lx: f32,
    ly: f32,
    depth: f32,
    mahalanobis_q: f32,
    valid: bool,
};

fn unpack_snorm8_2dgs(byte_val: u32) -> f32 {
    let signed_val = i32(byte_val << 24u) >> 24;
    return clamp(f32(signed_val) / 127.0, -1.0, 1.0);
}

fn unpack_oct12_normal_2dgs(bits: u32) -> vec3<f32> {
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

fn unpack_splat_local_normal_2dgs(anim_w: f32, inst_flags: u32) -> vec3<f32> {
    let bits = bitcast<u32>(anim_w);
    if ((inst_flags & 256u) != 0u) {
        return unpack_oct12_normal_2dgs(bits);
    }
    let n = vec3<f32>(
        unpack_snorm8_2dgs(bits & 0xFFu),
        unpack_snorm8_2dgs((bits >> 8u) & 0xFFu),
        unpack_snorm8_2dgs((bits >> 16u) & 0xFFu)
    );
    return select(vec3<f32>(0.0, 1.0, 0.0), normalize(n), dot(n, n) > 1e-4);
}

fn canonical_splat_onb(n_in: vec3<f32>) -> SplatOnb2dgs {
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_in), dot(n_in, n_in) > 1e-6);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
    let b1 = normalize(cross(up, n));
    let b2 = normalize(cross(n, b1));
    return SplatOnb2dgs(b1, b2, n);
}

fn vis_depth_tie_bias(src_splat_idx: u32, inst_raw: u32) -> f32 {
    // 32-bit avalanche hash into `0..1023` IEEE-754 ULPs (`<= 6.1e-5` in log-depth, `< 4.2 mm` at 10 m,
    // strictly smaller than pre-PR `6.65e-5` and `4.7x` smaller than 2 cm) breaks coplanar Z-fighting
    // evenly across cluster strides (`+256`) and shared-geometry instances without inverting distinct surfaces.
    var h = (src_splat_idx + 1u) * 0x9E3779B1u ^ (inst_raw + 1u) * 0x85EBCA77u;
    h = h ^ (h >> 16u);
    h = h * 0x7FEB352Du;
    h = h ^ (h >> 15u);
    h = h * 0x846CA68Bu;
    h = h ^ (h >> 16u);
    return f32(h & 0x3FFu);
}

fn encode_vis_hw_z_biased(linear_depth: f32, near: f32, far: f32, tie_bias: f32) -> f32 {
    let safe_near = max(near, 1e-4);
    let log_range = max(log2(max(far / safe_near, 2.0)), 1e-4);
    let log_z = clamp(log2(max(linear_depth / safe_near, 1.0)) / log_range, 1e-4, 0.998);
    // Tight IEEE-754 ULP-space tie-breaker (`<= 1023` ULPs) resolves coplanar splats without perturbing real depth ordering.
    let tie_u = u32(clamp(tie_bias, 0.0, 1023.0));
    return min(bitcast<f32>(bitcast<u32>(log_z) + tie_u), 0.999999);
}

fn encode_vis_hw_z(linear_depth: f32, near: f32, far: f32, src_splat_idx: u32, inst_raw: u32) -> f32 {
    return encode_vis_hw_z_biased(linear_depth, near, far, vis_depth_tie_bias(src_splat_idx, inst_raw));
}

fn build_splat_disk_frame(
    pos_local: vec3<f32>,
    cov0: vec3<f32>,
    cov1: vec3<f32>,
    anim_extra: vec4<f32>,
    inst_model: mat4x4<f32>,
    inst_flags: u32,
    base_scale_mult: f32,
    anim_enabled: bool,
    sim_time: f32,
) -> SplatDiskFrame {
    let n_local = unpack_splat_local_normal_2dgs(anim_extra.w, inst_flags);
    let onb = canonical_splat_onb(n_local);
    let anim_mode = (bitcast<u32>(anim_extra.w) >> 24u) & 0xFFu;
    var scale_mult = base_scale_mult;
    if (anim_enabled && anim_mode == 5u) {
        scale_mult = scale_mult * evaluate_splat_scale_pulse(anim_extra, anim_mode, sim_time);
    }
    let s2 = max(scale_mult * scale_mult, 1e-6);

    let sigma = mat3x3<f32>(
        vec3<f32>(cov0.x, cov0.y, cov0.z),
        vec3<f32>(cov0.y, cov1.x, cov1.y),
        vec3<f32>(cov0.z, cov1.y, cov1.z)
    );
    let sb1 = sigma * onb.b1;
    let sb2 = sigma * onb.b2;
    let a = max(dot(onb.b1, sb1) * s2, 1e-8);
    let b = dot(onb.b1, sb2) * s2;
    let c = max(dot(onb.b2, sb2) * s2, 1e-8);
    let det = max(a * c - b * b, 1e-12);
    let inv_cov_t = vec3<f32>(c / det, -b / det, a / det);
    let local_max_r = sqrt(max(a + c, 1e-8));

    let is_world_live = (inst_flags & 2u) != 0u;
    var center_w = pos_local;
    var t1_w = onb.b1;
    var t2_w = onb.b2;
    var n_w = onb.n;
    var world_scale = 1.0;

    if (!is_world_live) {
        let a_mat = mat3x3<f32>(inst_model[0].xyz, inst_model[1].xyz, inst_model[2].xyz);
        center_w = (inst_model * vec4<f32>(pos_local, 1.0)).xyz;
        t1_w = a_mat * onb.b1;
        t2_w = a_mat * onb.b2;
        let cross_n = cross(t1_w, t2_w);
        if (dot(cross_n, cross_n) > 1e-12) {
            // Preserve handedness under mirrored instance transforms using cofactor normal
            let cof0 = cross(a_mat[1], a_mat[2]);
            let det_a = dot(a_mat[0], cof0);
            n_w = normalize(cross_n) * select(1.0, -1.0, det_a < 0.0);
        }
        world_scale = max(length(t1_w), length(t2_w));
    }

    if (anim_enabled && anim_mode != 0u) {
        center_w = evaluate_splat_animation(center_w, anim_extra, anim_mode, sim_time);
    }

    let max_world_r = clamp(local_max_r * max(world_scale, 1e-4), 0.005, 4.0);
    return SplatDiskFrame(center_w, t1_w, t2_w, n_w, inv_cov_t, max_world_r);
}

fn intersect_ray_splat_disk(
    frame: SplatDiskFrame,
    pixel_xy: vec2<f32>,
    center_d: f32,
    cam_view: mat4x4<f32>,
    cam_proj: mat4x4<f32>,
    cam_eye: vec3<f32>,
    cam_vf: vec4<f32>,
    cam_params: vec4<f32>,
) -> RayDiskHit {
    var out: RayDiskHit;
    out.lx = 0.0;
    out.ly = 0.0;
    out.depth = center_d;
    out.mahalanobis_q = 0.0;
    out.valid = false;

    let vw = max(cam_vf.x, 1.0);
    let vh = max(cam_vf.y, 1.0);
    let fx = max(cam_vf.z, 1e-4);
    let fy = max(cam_vf.w, 1e-4);
    let is_ortho = cam_params.x > 0.5;
    let jit_ndc = select(-cam_proj[2].xy, cam_proj[3].xy, is_ortho);
    let ndc_x = (pixel_xy.x / vw) * 2.0 - 1.0 - jit_ndc.x;
    let ndc_y = 1.0 - (pixel_xy.y / vh) * 2.0 - jit_ndc.y;

    let r_cam = mat3x3<f32>(cam_view[0].xyz, cam_view[1].xyz, cam_view[2].xyz);
    let t_cam = cam_view[3].xyz;
    let r_inv = transpose(r_cam);

    var ray_o: vec3<f32>;
    var ray_d: vec3<f32>;
    if (is_ortho) {
        let view_o = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), 0.0);
        ray_o = r_inv * (view_o - t_cam);
        ray_d = normalize(r_inv * vec3<f32>(0.0, 0.0, -1.0));
    } else {
        ray_o = cam_eye;
        let view_d = normalize(vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -1.0));
        ray_d = normalize(r_inv * view_d);
    }

    let denom = dot(ray_d, frame.n_w);
    if (abs(denom) < 0.035) {
        return out;
    }
    let t_hit = dot(frame.center_w - ray_o, frame.n_w) / denom;
    if (t_hit <= 0.0) {
        return out;
    }
    let p_hit = ray_o + ray_d * t_hit;
    let z_hit = -(cam_view * vec4<f32>(p_hit, 1.0)).z;
    if (z_hit <= cam_params.y + 1e-4) {
        return out;
    }

    let max_dz = frame.max_world_r * 2.5;
    let clamped_z = max(center_d + clamp(z_hit - center_d, -max_dz, max_dz), cam_params.y + 1e-4);

    let delta = p_hit - frame.center_w;
    let g00 = dot(frame.t1_w, frame.t1_w);
    let g01 = dot(frame.t1_w, frame.t2_w);
    let g11 = dot(frame.t2_w, frame.t2_w);
    let gdet = max(g00 * g11 - g01 * g01, 1e-12);
    let rhs0 = dot(delta, frame.t1_w);
    let rhs1 = dot(delta, frame.t2_w);
    let lx = (g11 * rhs0 - g01 * rhs1) / gdet;
    let ly = (-g01 * rhs0 + g00 * rhs1) / gdet;

    let q = max(
        frame.inv_cov_t.x * lx * lx
            + 2.0 * frame.inv_cov_t.y * lx * ly
            + frame.inv_cov_t.z * ly * ly,
        0.0
    );

    out.lx = lx;
    out.ly = ly;
    out.depth = clamped_z;
    out.mahalanobis_q = q;
    out.valid = true;
    return out;
}
