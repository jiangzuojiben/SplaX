// Shared World-Space 3D Radiance Cascades (Sparse C0 64^3 + Dense C1-C3 16^3/8^3/4^3) & Geomerics Non-Linear L1 SH helpers.

const WRC_C0_DIM: u32 = 64u;
const WRC_C1_DIM: u32 = 16u;
const WRC_C2_DIM: u32 = 8u;
const WRC_C3_DIM: u32 = 4u;
const WRC_MAX_C0_PROBES: u32 = 32768u;
const WRC_INVALID_SLOT: u32 = 0xFFFFFFFFu;
const WRC_CLAIMED_SLOT: u32 = 0xFFFFFFFEu;

struct WorldRcUniform {
    bounds: vec4<f32>,       // xyz = min corner, w = world_size
    prev_bounds: vec4<f32>,  // previous frame bounds for surfel_gi C1 SH lookup
    intervals: vec4<f32>,    // [t0_end, t1_end, t2_end, t3_end]
    cascade_meta: vec4<u32>, // [cascade_idx, probe_dim, oct_dim, prev_c1_sh_valid]
    screen_meta: vec4<u32>,  // [render_w, render_h, max_c0_probes, flags (bit0=rc_active)]
};

struct GeomericsL1 {
    sh0: vec4<f32>, // rgb = L0 spherical mean radiance, w = avg sky transmittance
    sh1: vec4<f32>, // xyz = first directional moment u_r
    sh2: vec4<f32>, // xyz = first directional moment u_g
    sh3: vec4<f32>, // xyz = first directional moment u_b
};

// Exact octahedral Jacobian weight dOmega / dA_oct proportional to (|x| + |y| + |z|)^3
fn wrc_oct_solid_angle_weight(dir: vec3<f32>) -> f32 {
    let l1 = abs(dir.x) + abs(dir.y) + abs(dir.z);
    return l1 * l1 * l1;
}

fn eval_geomerics_channel(l0: f32, u: vec3<f32>, n: vec3<f32>) -> f32 {
    if (l0 <= 1e-6) {
        return 0.0;
    }
    let u_len = length(u);
    let r = clamp(u_len / max(l0, 1e-6), 0.0, 1.0);
    let dir = select(n, u / max(u_len, 1e-6), u_len > 1e-6);
    let q = clamp(0.5 * (1.0 + dot(dir, n)), 0.0, 1.0);
    let p = 1.0 + 2.0 * r;
    let a = (1.0 - r) / (1.0 + r);
    return max(l0 * (a + (1.0 - a) * (p + 1.0) * pow(q, p)), 0.0);
}

fn eval_geomerics_l1(sh: GeomericsL1, n: vec3<f32>) -> vec4<f32> {
    let nn = normalize(n);
    return vec4<f32>(
        eval_geomerics_channel(sh.sh0.r, sh.sh1.xyz, nn),
        eval_geomerics_channel(sh.sh0.g, sh.sh2.xyz, nn),
        eval_geomerics_channel(sh.sh0.b, sh.sh3.xyz, nn),
        clamp(sh.sh0.w, 0.0, 1.0),
    );
}

fn sample_wrc_c1_sh(
    c1_sh_tex: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    bounds: vec4<f32>
) -> GeomericsL1 {
    let uvw = (world_pos - bounds.xyz) / max(bounds.w, 1.0);
    let pad = 0.5 / f32(WRC_C1_DIM);
    let cl = clamp(uvw, vec3<f32>(pad), vec3<f32>(1.0 - pad));

    var out_sh: GeomericsL1;
    out_sh.sh0 = textureSampleLevel(c1_sh_tex, samp, vec3<f32>(cl.x * 0.25, cl.y, cl.z), 0.0);
    out_sh.sh1 = textureSampleLevel(c1_sh_tex, samp, vec3<f32>((1.0 + cl.x) * 0.25, cl.y, cl.z), 0.0);
    out_sh.sh2 = textureSampleLevel(c1_sh_tex, samp, vec3<f32>((2.0 + cl.x) * 0.25, cl.y, cl.z), 0.0);
    out_sh.sh3 = textureSampleLevel(c1_sh_tex, samp, vec3<f32>((3.0 + cl.x) * 0.25, cl.y, cl.z), 0.0);
    return out_sh;
}

fn wrc_bounds_coverage(world_pos: vec3<f32>, bounds: vec4<f32>) -> f32 {
    if (bounds.w <= 1e-4) {
        return 0.0;
    }
    let uvw = (world_pos - bounds.xyz) / bounds.w;
    let margin = min(
        min(uvw.x, 1.0 - uvw.x),
        min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z))
    );
    return smoothstep(0.0, 0.06, margin);
}
