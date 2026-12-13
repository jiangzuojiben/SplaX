// Shared 4-Cascade x 32^3 x 6-Face Anisotropic Clipmap Surfel Volume helpers.
// Layout inside single Rgba16Float texture_3d (96 x 64 x 128 x 4 mips, strictly <= 256 WebGPU 3D limit):
//   Face atlas (3 x 2 in XY): col = face % 3u, row = face / 3u; Face order: +X, -X, +Y, -Y, +Z, -Z
//   Cascade slices along Z: z_slice = cascade_idx in 0..4 (C0-C2 camera-snapped, C3 world-locked full scene)
// Stored texels are premultiplied `(radiance * density, density)` for exact hardware trilinear filtering.

const SURFEL_CLIP_DIM: f32 = 32.0;
const SURFEL_CLIP_CASCADES: u32 = 4u;

const SURFEL_FACE_NORMALS: array<vec3<f32>, 6> = array<vec3<f32>, 6>(
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(-1.0, 0.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(0.0, 0.0, -1.0)
);

fn surfel_voxel_size(cascade: u32, cascades: array<vec4<f32>, 4>) -> f32 {
    return max(cascades[min(cascade, SURFEL_CLIP_CASCADES - 1u)].w, 1.0) / SURFEL_CLIP_DIM;
}

// Smoothly cascade-blended local voxel size at `world_pos` (falls back to C3 outside all cascades).
fn surfel_local_voxel_size(world_pos: vec3<f32>, cascades: array<vec4<f32>, 4>) -> f32 {
    let sel = surfel_select_cascade(world_pos, cascades, 0u);
    if (sel.w < 0.0) {
        return surfel_voxel_size(SURFEL_CLIP_CASCADES - 1u, cascades);
    }
    let c = u32(sel.w + 0.5);
    let vox = surfel_voxel_size(c, cascades);
    if (c + 1u < SURFEL_CLIP_CASCADES) {
        let uvw = sel.xyz;
        let edge = min(min(uvw.x, 1.0 - uvw.x), min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z)));
        if (edge < 0.12) {
            let sel_next = surfel_select_cascade(world_pos, cascades, c + 1u);
            if (sel_next.w >= 0.0) {
                let cn = u32(sel_next.w + 0.5);
                let vox_n = surfel_voxel_size(cn, cascades);
                let blend_t = smoothstep(0.02, 0.12, edge);
                return mix(vox_n, vox, blend_t);
            }
        }
    }
    return vox;
}

fn surfel_select_cascade(world_pos: vec3<f32>, cascades: array<vec4<f32>, 4>, min_cascade: u32) -> vec4<f32> {
    for (var c = min_cascade; c < SURFEL_CLIP_CASCADES; c = c + 1u) {
        let cb = cascades[c];
        let uvw = (world_pos - cb.xyz) / max(cb.w, 1.0);
        // Leave 0.5-voxel margin inside [0, 1] before spilling to coarser cascade
        if (all(uvw >= vec3<f32>(0.02)) && all(uvw <= vec3<f32>(0.98))) {
            return vec4<f32>(uvw, f32(c));
        }
    }
    return vec4<f32>(0.0, 0.0, 0.0, -1.0);
}

fn surfel_face_atlas_uvw(uvw_local: vec3<f32>, face: u32, cascade: u32, mip: f32) -> vec3<f32> {
    let dim_mip = max(SURFEL_CLIP_DIM / exp2(clamp(mip, 0.0, 3.0)), 1.0);
    let pad = 0.5 / dim_mip;
    let cl = clamp(uvw_local, vec3<f32>(pad), vec3<f32>(1.0 - pad));
    let col = f32(face % 3u);
    let row = f32(face / 3u);
    return vec3<f32>(
        (col + cl.x) / 3.0,
        (row + cl.y) / 2.0,
        (f32(cascade) + cl.z) / f32(SURFEL_CLIP_CASCADES)
    );
}

// Sample a single cascade anisotropically along `sample_dir` (returns premultiplied radiance & opacity)
fn sample_surfel_cascade_aniso(
    vol: texture_3d<f32>,
    samp: sampler,
    uvw_local: vec3<f32>,
    sample_dir: vec3<f32>,
    cascade: u32,
    mip: f32
) -> vec4<f32> {
    let d2 = sample_dir * sample_dir;
    let wsum = max(d2.x + d2.y + d2.z, 1e-5);
    let wx = d2.x / wsum;
    let wy = d2.y / wsum;
    let wz = d2.z / wsum;

    let fx = select(1u, 0u, sample_dir.x >= 0.0);
    let fy = select(3u, 2u, sample_dir.y >= 0.0);
    let fz = select(5u, 4u, sample_dir.z >= 0.0);

    var acc = vec4<f32>(0.0);
    var union_miss = 1.0;
    if (wx > 1e-3) {
        let sx = max(textureSampleLevel(vol, samp, surfel_face_atlas_uvw(uvw_local, fx, cascade, mip), mip), vec4<f32>(0.0));
        acc = acc + sx * wx;
        let ax = clamp(sx.a, 0.0, 1.0) * smoothstep(0.002, 0.03, wx);
        union_miss = union_miss * (1.0 - ax);
    }
    if (wy > 1e-3) {
        let sy = max(textureSampleLevel(vol, samp, surfel_face_atlas_uvw(uvw_local, fy, cascade, mip), mip), vec4<f32>(0.0));
        acc = acc + sy * wy;
        let ay = clamp(sy.a, 0.0, 1.0) * smoothstep(0.002, 0.03, wy);
        union_miss = union_miss * (1.0 - ay);
    }
    if (wz > 1e-3) {
        let sz = max(textureSampleLevel(vol, samp, surfel_face_atlas_uvw(uvw_local, fz, cascade, mip), mip), vec4<f32>(0.0));
        acc = acc + sz * wz;
        let az = clamp(sz.a, 0.0, 1.0) * smoothstep(0.002, 0.03, wz);
        union_miss = union_miss * (1.0 - az);
    }
    let dir_occ = clamp(1.0 - union_miss, 0.0, 1.0);
    let rad = select(vec3<f32>(0.0), max(acc.rgb, vec3<f32>(0.0)) / max(acc.a, 1e-4), acc.a > 1e-4);
    return vec4<f32>(rad * dir_occ, dir_occ);
}

// Lookup world position along `sample_dir` selecting finest covering cascade
fn sample_surfel_aniso(
    vol: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    sample_dir: vec3<f32>,
    mip: f32,
    cascades: array<vec4<f32>, 4>
) -> vec4<f32> {
    let sel = surfel_select_cascade(world_pos, cascades, 0u);
    if (sel.w < 0.0) {
        return vec4<f32>(0.0);
    }
    return sample_surfel_cascade_aniso(vol, samp, sel.xyz, sample_dir, u32(sel.w + 0.5), mip);
}

// Fast single-cascade anisotropic clipmap sample (no cascade-edge blend; 1-3 fetches vs up to 6).
// Ideal for soft area-light voxel cone shadows where penumbra width hides cascade transitions.
fn sample_surfel_fast_aniso(
    vol: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    sample_dir: vec3<f32>,
    diam: f32,
    cascades: array<vec4<f32>, 4>
) -> vec4<f32> {
    let sel = surfel_select_cascade(world_pos, cascades, 0u);
    if (sel.w < 0.0) {
        return vec4<f32>(0.0);
    }
    let c = u32(sel.w + 0.5);
    let vox = surfel_voxel_size(c, cascades);
    let mip = clamp(log2(max(diam, vox) / vox), 0.0, 3.0);
    return sample_surfel_cascade_aniso(vol, samp, sel.xyz, sample_dir, c, mip);
}

// Smoothly cascade-blended anisotropic sample when cascade index `c` and its local `uvw_c` are already known.
fn sample_surfel_smooth_aniso_known_cascade(
    vol: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    uvw_c: vec3<f32>,
    c: u32,
    sample_dir: vec3<f32>,
    diam: f32,
    max_l0_mip: f32,
    cascades: array<vec4<f32>, 4>
) -> vec4<f32> {
    let vox = surfel_voxel_size(c, cascades);
    let max_mip = select(3.0, max_l0_mip, c == 0u);
    let mip = clamp(log2(max(diam, vox) / vox), 0.0, max_mip);
    let s0 = sample_surfel_cascade_aniso(vol, samp, uvw_c, sample_dir, c, mip);
    if (c + 1u < SURFEL_CLIP_CASCADES) {
        let edge = min(min(uvw_c.x, 1.0 - uvw_c.x), min(min(uvw_c.y, 1.0 - uvw_c.y), min(uvw_c.z, 1.0 - uvw_c.z)));
        if (edge < 0.12) {
            let sel_next = surfel_select_cascade(world_pos, cascades, c + 1u);
            if (sel_next.w >= 0.0) {
                let cn = u32(sel_next.w + 0.5);
                let vox_n = surfel_voxel_size(cn, cascades);
                let max_mip_n = select(3.0, max_l0_mip, cn == 0u);
                let mip_n = clamp(log2(max(diam, vox_n) / vox_n), 0.0, max_mip_n);
                let sn = sample_surfel_cascade_aniso(vol, samp, sel_next.xyz, sample_dir, cn, mip_n);
                let blend_t = smoothstep(0.02, 0.12, edge);
                return mix(sn, s0, blend_t);
            }
        }
    }
    return s0;
}

// Smoothly cascade-blended anisotropic clipmap sample with configurable L0 mip ceiling.
fn sample_surfel_smooth_aniso_clamped(
    vol: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    sample_dir: vec3<f32>,
    diam: f32,
    max_l0_mip: f32,
    cascades: array<vec4<f32>, 4>
) -> vec4<f32> {
    let sel = surfel_select_cascade(world_pos, cascades, 0u);
    if (sel.w < 0.0) {
        return vec4<f32>(0.0);
    }
    let c = u32(sel.w + 0.5);
    return sample_surfel_smooth_aniso_known_cascade(
        vol, samp, world_pos, sel.xyz, c, sample_dir, diam, max_l0_mip, cascades
    );
}

// Smoothly cascade-blended anisotropic clipmap sample utilizing all 4 mips [0, 3].
fn sample_surfel_smooth_aniso(
    vol: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    sample_dir: vec3<f32>,
    diam: f32,
    cascades: array<vec4<f32>, 4>
) -> vec4<f32> {
    return sample_surfel_smooth_aniso_clamped(vol, samp, world_pos, sample_dir, diam, 3.0, cascades);
}

// Strictly disjoint interval VCT trace returning vec4(L_interval.rgb, T_interval) where T in [0, 1].
fn trace_aniso_surfel_interval(
    vol: texture_3d<f32>,
    samp: sampler,
    origin: vec3<f32>,
    ray_dir: vec3<f32>,
    t_start: f32,
    t_end: f32,
    tan_half_angle: f32,
    max_steps: i32,
    cascades: array<vec4<f32>, 4>
) -> vec4<f32> {
    var t = max(t_start, 0.0);
    if (t >= t_end) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    var accum_l = vec3<f32>(0.0);
    var trans = 1.0;
    let face_dir = -ray_dir;
    let eff_tan = max(tan_half_angle, 0.04);

    for (var i = 0; i < max_steps; i = i + 1) {
        if (trans < 0.004 || t >= t_end - 1e-4) {
            break;
        }
        let probe_p = origin + ray_dir * t;
        let sel = surfel_select_cascade(probe_p, cascades, 0u);
        if (sel.w < 0.0) {
            break;
        }
        let c = u32(sel.w + 0.5);
        let vox = surfel_voxel_size(c, cascades);
        let diam = max(2.0 * t * eff_tan, vox);
        let max_mip = select(3.0, 1.0, c == 0u);
        let mip = clamp(log2(max(diam, vox) / vox), 0.0, max_mip);
        let mip_vox = vox * exp2(mip);
        // Cap step size <= 1.15 * local voxel in L0 so 1-voxel thin walls can never be skipped
        let max_step = select(vox * 1.65, vox * 1.15, c == 0u);
        let raw_dt = clamp(diam * 0.55, vox * 0.50, max_step);
        let dt = min(raw_dt, t_end - t);
        if (dt <= 1e-4) {
            break;
        }

        let sp = origin + ray_dir * (t + 0.5 * dt);
        let cb = cascades[c];
        let uvw_sp = (sp - cb.xyz) / max(cb.w, 1.0);
        var s: vec4<f32>;
        if (all(uvw_sp >= vec3<f32>(0.02)) && all(uvw_sp <= vec3<f32>(0.98))) {
            s = sample_surfel_smooth_aniso_known_cascade(vol, samp, sp, uvw_sp, c, face_dir, diam, 1.0, cascades);
        } else {
            s = sample_surfel_smooth_aniso_clamped(vol, samp, sp, face_dir, diam, 1.0, cascades);
        }
        let raw_a = clamp(s.a, 0.0, 0.999);
        let eff_a = clamp(1.0 - pow(max(1.0 - raw_a, 1e-4), 3.0 * (dt / max(mip_vox, vox))), 0.0, 1.0);
        let unpremul_rad = select(vec3<f32>(0.0), max(s.rgb, vec3<f32>(0.0)) / max(raw_a, 1e-4), raw_a > 1e-4);

        accum_l = accum_l + trans * unpremul_rad * eff_a;
        trans = trans * (1.0 - eff_a);
        t = t + dt;
    }

    let closed_trans = clamp((trans - 0.10) / 0.90, 0.0, 1.0);
    return vec4<f32>(max(accum_l, vec3<f32>(0.0)), closed_trans);
}

// 4-Cascade 6-Face Anisotropic Cone Trace (supports diffuse VCT, specular VCT, fallback, and debug views)
fn trace_aniso_surfel_cone(
    vol: texture_3d<f32>,
    samp: sampler,
    origin: vec3<f32>,
    ray_dir: vec3<f32>,
    start_dist: f32,
    max_dist: f32,
    aperture: f32,
    steps: i32,
    cascades: array<vec4<f32>, 4>
) -> vec4<f32> {
    var accum_rad = vec3<f32>(0.0);
    var trans = 1.0;
    let origin_vox = surfel_local_voxel_size(origin, cascades);
    var dist = max(start_dist, origin_vox * 0.35);
    let face_dir = -ray_dir;
    let eff_ap = max(aperture, 0.04);

    for (var i = 0; i < steps; i = i + 1) {
        if (trans < 0.004 || dist >= max_dist) {
            break;
        }
        let sp = origin + ray_dir * dist;
        let sel = surfel_select_cascade(sp, cascades, 0u);
        if (sel.w < 0.0) {
            break;
        }
        let c = u32(sel.w + 0.5);
        let vox = surfel_voxel_size(c, cascades);
        let diam = max(min(2.0 * dist * eff_ap, dist * 0.65), vox);
        let dt = min(clamp(diam * 0.58, vox * 0.55, max(vox * 2.4, diam * 0.72)), max_dist - dist);
        if (dt <= 1e-4) {
            break;
        }

        let mid_sp = origin + ray_dir * (dist + 0.5 * dt);
        let cb = cascades[c];
        let uvw_mid = (mid_sp - cb.xyz) / max(cb.w, 1.0);
        var s: vec4<f32>;
        if (all(uvw_mid >= vec3<f32>(0.02)) && all(uvw_mid <= vec3<f32>(0.98))) {
            s = sample_surfel_smooth_aniso_known_cascade(vol, samp, mid_sp, uvw_mid, c, face_dir, diam, 3.0, cascades);
        } else {
            s = sample_surfel_smooth_aniso(vol, samp, mid_sp, face_dir, diam, cascades);
        }
        let raw_a = clamp(s.a, 0.0, 0.999);
        let eff_a = clamp(1.0 - pow(max(1.0 - raw_a, 1e-4), 2.6 * (dt / max(diam, vox))), 0.0, 1.0);
        let unpremul_rad = select(vec3<f32>(0.0), max(s.rgb, vec3<f32>(0.0)) / max(raw_a, 1e-4), raw_a > 1e-4);

        accum_rad = accum_rad + trans * unpremul_rad * eff_a;
        trans = trans * (1.0 - eff_a);
        dist = dist + dt;
    }

    let closed_trans = clamp((trans - 0.10) / 0.90, 0.0, 1.0);
    return vec4<f32>(max(accum_rad, vec3<f32>(0.0)), clamp(1.0 - closed_trans, 0.0, 1.0));
}

// Sample all 6 faces at world_pos to reconstruct L1 directional GI + volumetric sky occlusion for fog/clouds.
struct SurfelFogL1 {
    irrad_dc: vec3<f32>,
    dom_dir: vec3<f32>,
    sky_occ: f32,
};

fn sample_surfel_l1_fog(
    vol: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    mip: f32,
    cascades: array<vec4<f32>, 4>
) -> SurfelFogL1 {
    var out_l1: SurfelFogL1;
    out_l1.irrad_dc = vec3<f32>(0.0);
    out_l1.dom_dir = vec3<f32>(0.0, 1.0, 0.0);
    out_l1.sky_occ = 0.0;

    let sel = surfel_select_cascade(world_pos, cascades, 0u);
    if (sel.w < 0.0) {
        return out_l1;
    }
    let c = u32(sel.w + 0.5);
    var sum_rad = vec3<f32>(0.0);
    var sum_dir = vec3<f32>(0.0);
    var max_occ = 0.0;
    var avg_occ = 0.0;

    for (var f = 0u; f < 6u; f = f + 1u) {
        let s = max(
            textureSampleLevel(vol, samp, surfel_face_atlas_uvw(sel.xyz, f, c, mip), mip),
            vec4<f32>(0.0)
        );
        // Un-premultiply cautiously so local bounce remains visible cleanly in fog air
        let rad = max(s.rgb, vec3<f32>(0.0));
        let lum = dot(rad, vec3<f32>(0.2126, 0.7152, 0.0722));
        sum_rad = sum_rad + rad;
        // Dominant incident light comes from opposite of emitting wall face normal
        sum_dir = sum_dir - SURFEL_FACE_NORMALS[f] * lum;
        let sa = clamp(s.a, 0.0, 1.0);
        max_occ = max(max_occ, sa);
        avg_occ = avg_occ + sa;
    }

    out_l1.irrad_dc = sum_rad * (1.0 / 6.0);
    let dlen = length(sum_dir);
    if (dlen > 1e-4) {
        out_l1.dom_dir = sum_dir / dlen;
    }
    out_l1.sky_occ = clamp(mix(avg_occ / 6.0, max_occ, 0.55), 0.0, 1.0);
    return out_l1;
}
