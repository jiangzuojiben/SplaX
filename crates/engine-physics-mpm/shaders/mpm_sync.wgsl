// Zero-Copy Compute -> Render Sync Pass (`mpm_sync_splats.wgsl`)
// Writes deformed MPM particle positions, pixel-art anti-needle covariances, rotated/reconstructed
// surface normals, and optional MPM Velocity / Stress debug heatmaps directly into `live_splats_buf`.

const MAT_ELASTIC: u32 = 0u;
const MAT_FLUID: u32 = 1u;
const MAT_SAND: u32 = 2u;
const MAT_SNOW: u32 = 3u;
const MAT_DYNAMIC_RIGID: u32 = 4u;
const MAT_KINEMATIC_RIGID: u32 = 5u;
const MAT_CLOTH: u32 = 6u;
const MAT_SMOKE: u32 = 7u;
const SPLAT_KIND_VOLUMETRIC_MEDIA_BIT: u32 = 0x8000u;

struct SyncUniform {
    num_particles: u32,
    num_cloth_sheets: u32,
    debug_mode: u32,
    pad: u32,
};

struct ClothSheetGpu {
    particle_start: u32,
    cols: u32,
    rows: u32,
    pin_mode: u32,
    params: vec4<f32>,
};

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

@group(0) @binding(0) var<uniform> su: SyncUniform;
@group(0) @binding(1) var<storage, read> pos_mass: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel_jp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> deform_f: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> rest_cov: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> rot_norm: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> cloth_sheets: array<ClothSheetGpu>;
@group(0) @binding(7) var<storage, read> rest_splats: array<SplatGpu>;
@group(0) @binding(8) var<storage, read_write> live_splats: array<SplatGpu>;

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let x2 = x + x; let y2 = y + y; let z2 = z + z;
    let xx = x * x2; let xy = x * y2; let xz = x * z2;
    let yy = y * y2; let yz = y * z2; let zz = z * z2;
    let wx = w * x2; let wy = w * y2; let wz = w * z2;
    return mat3x3<f32>(
        vec3<f32>(1.0 - (yy + zz), xy + wz, xz - wy),
        vec3<f32>(xy - wz, 1.0 - (xx + zz), yz + wx),
        vec3<f32>(xz + wy, yz - wx, 1.0 - (xx + yy))
    );
}

fn pack_snorm8(v: f32) -> u32 {
    let i = i32(round(clamp(v, -1.0, 1.0) * 127.0));
    return u32(i) & 0xFFu;
}

fn pack_normal_static(n: vec3<f32>) -> f32 {
    let nn = normalize(select(vec3<f32>(0.0, 1.0, 0.0), n, dot(n, n) > 1e-5));
    let bits = pack_snorm8(nn.x) | (pack_snorm8(nn.y) << 8u) | (pack_snorm8(nn.z) << 16u);
    return bitcast<f32>(bits); // anim_mode = 0 (MPM drives motion directly)
}

fn heatmap_color(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let r = clamp(1.5 - abs(4.0 * t - 3.0), 0.0, 1.0);
    let g = clamp(1.5 - abs(4.0 * t - 2.0), 0.0, 1.0);
    let b = clamp(1.5 - abs(4.0 * t - 1.0), 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

fn pack_rgb_keep_ramp(rgb: vec3<f32>, orig_bits: u32) -> f32 {
    let r = u32(round(clamp(rgb.r, 0.0, 1.0) * 255.0)) & 0xFFu;
    let g = u32(round(clamp(rgb.g, 0.0, 1.0) * 255.0)) & 0xFFu;
    let b = u32(round(clamp(rgb.b, 0.0, 1.0) * 255.0)) & 0xFFu;
    let ramp = orig_bits & 0xFF000000u;
    return bitcast<f32>(r | (g << 8u) | (b << 16u) | ramp);
}

@compute @workgroup_size(64)
fn cs_sync_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= su.num_particles) { return; }

    let rc0 = rest_cov[p * 2u];
    let rc1 = rest_cov[p * 2u + 1u];
    let splat_idx = bitcast<u32>(rc1.z);
    let meta_bits = bitcast<u32>(rc1.w);
    let mat_kind = meta_bits & 0xFu;
    let body_id = (meta_bits >> 4u) & 0xFFFu;
    let flags = (meta_bits >> 16u) & 0xFFu;
    let is_visible = (flags & 1u) != 0u;
    if (!is_visible) { return; }

    let pos = pos_mass[p].xyz;
    let vel = vel_jp[p].xyz;
    let jp = vel_jp[p].w;

    let sigma0 = mat3x3<f32>(
        vec3<f32>(rc0.x, rc0.y, rc0.z),
        vec3<f32>(rc0.y, rc0.w, rc1.x),
        vec3<f32>(rc0.z, rc1.x, rc1.y)
    );

    let q = rot_norm[p * 2u];
    let R = quat_to_mat3(q);
    let rn_dens = rot_norm[p * 2u + 1u];
    let rest_n = rn_dens.xyz;
    let rest_density = rn_dens.w;

    var sigma_out = sigma0;
    var n_out = normalize(R * rest_n);

    let orig = rest_splats[splat_idx];
    let orig_kind_bits = bitcast<u32>(orig.cov1_kind.w);
    let is_vol_splat = (mat_kind == MAT_SMOKE) || ((orig_kind_bits & SPLAT_KIND_VOLUMETRIC_MEDIA_BIT) != 0u);
    var eff_density = rest_density;
    var anim_w_out = pack_normal_static(n_out);

    // Stratified Pixel-Art Anti-Needle Covariance Policy (PhysGaussian + Track B GauSmoke Velocity-Stretched Ellipsoids)
    if (mat_kind == MAT_DYNAMIC_RIGID || mat_kind == MAT_KINEMATIC_RIGID) {
        // Pure rigid rotation: zero shear or scale distortion
        sigma_out = R * sigma0 * transpose(R);
    } else if (mat_kind == MAT_ELASTIC) {
        // Blend between pure rotation and clamped elastic F so jelly squashes visibly without needle spikes
        let fb = p * 3u;
        let F = mat3x3<f32>(deform_f[fb].xyz, deform_f[fb + 1u].xyz, deform_f[fb + 2u].xyz);
        let S = transpose(R) * F;
        // Clamp stretch eigenvalues conservatively in [0.55, 1.75]
        let sx = clamp(S[0].x, 0.55, 1.75);
        let sy = clamp(S[1].y, 0.55, 1.75);
        let sz = clamp(S[2].z, 0.55, 1.75);
        let F_clamped = R * mat3x3<f32>(
            vec3<f32>(sx, 0.0, 0.0),
            vec3<f32>(0.0, sy, 0.0),
            vec3<f32>(0.0, 0.0, sz)
        );
        sigma_out = F_clamped * sigma0 * transpose(F_clamped);
    } else if (mat_kind == MAT_SAND || mat_kind == MAT_SNOW) {
        // Spin-only tumble rotation: never stretch grains/chunks into needles
        sigma_out = R * sigma0 * transpose(R);
    } else if (mat_kind == MAT_FLUID || mat_kind == MAT_SMOKE) {
        // Track B Direct Volumetric Gaussian Ellipsoids: velocity-aligned anisotropic stretch + expansion!
        let spd = length(vel);
        let r0 = sqrt(max(sigma0[0].x, 1e-5));
        let exp_rad = select(1.0, clamp(pow(max(jp, 0.45), 0.22), 0.90, 1.32), mat_kind == MAT_SMOKE);
        let max_aspect = select(1.8, 2.4, is_vol_splat);
        let stretch_gain = select(0.14, 0.30, is_vol_splat);
        let stretch = clamp(1.0 + spd * stretch_gain, 1.0, max_aspect);
        if (spd > 0.20) {
            let vdir = vel / spd;
            let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(vdir.y) < 0.95);
            let t1 = normalize(cross(up, vdir));
            let t2 = cross(vdir, t1);
            let r_perp = r0 * exp_rad / sqrt(max(stretch, 1.0));
            let B = mat3x3<f32>(vdir * (r0 * exp_rad * stretch), t1 * r_perp, t2 * r_perp);
            sigma_out = B * transpose(B);
        } else {
            sigma_out = sigma0 * (exp_rad * exp_rad);
        }
        n_out = vec3<f32>(0.0, 1.0, 0.0);
        if (is_vol_splat) {
            // Volume-conserving peak density attenuation + live kinetic/explosion thermal Blackbody heat!
            eff_density = rest_density / clamp(exp_rad * exp_rad * pow(stretch, 0.35), 0.80, 3.5);
            let orig_anim = bitcast<u32>(orig.anim_extra.w);
            let base_temp = f32(orig_anim & 0xFFu) / 255.0;
            let kinetic_heat = clamp((spd - 1.2) * 0.22, 0.0, 1.0);
            let temp_u8 = u32(round(clamp(max(base_temp, kinetic_heat), 0.0, 1.0) * 255.0)) & 0xFFu;
            // Preserve per-splat phase_g (bits 8..16) & absorb (bits 16..24); anim_mode = 0 (MPM driven)
            anim_w_out = bitcast<f32>(temp_u8 | (orig_anim & 0x00FFFF00u));
        }
    } else if (mat_kind == MAT_CLOTH && body_id < su.num_cloth_sheets) {
        // Reconstruct exact folded cloth tangent frame (t1, t2, n) from 2D grid neighbors!
        let sh = cloth_sheets[body_id];
        let local_v = p - sh.particle_start;
        let r = local_v / sh.cols;
        let c = local_v - r * sh.cols;
        var p_l = pos;
        var p_r = pos;
        var p_u = pos;
        var p_d = pos;
        if (c > 0u) { p_l = pos_mass[p - 1u].xyz; }
        if (c + 1u < sh.cols) { p_r = pos_mass[p + 1u].xyz; }
        if (r > 0u) { p_u = pos_mass[p - sh.cols].xyz; }
        if (r + 1u < sh.rows) { p_d = pos_mass[p + sh.cols].xyz; }
        var t1 = p_r - p_l;
        var t2 = p_u - p_d;
        let l1 = length(t1);
        let l2 = length(t2);
        t1 = select(vec3<f32>(1.0, 0.0, 0.0), t1 / l1, l1 > 1e-5);
        t2 = select(vec3<f32>(0.0, 1.0, 0.0), t2 / l2, l2 > 1e-5);
        let cn = cross(t1, t2);
        n_out = select(vec3<f32>(0.0, 0.0, 1.0), normalize(cn), dot(cn, cn) > 1e-5);
        let sp = sh.params.x;
        let st = sp * 0.68;
        let sn = sp * 0.18;
        let B = mat3x3<f32>(t1 * st, t2 * st, n_out * sn);
        sigma_out = B * transpose(B);
    }

    if (!is_vol_splat) {
        anim_w_out = pack_normal_static(n_out);
    }

    var color_word = orig.cov0_color.w;
    if (su.debug_mode == 5u) {
        // MpmVelocity heatmap
        let hm = heatmap_color(length(vel) / 6.0);
        color_word = pack_rgb_keep_ramp(hm, bitcast<u32>(orig.cov0_color.w));
    } else if (su.debug_mode == 6u) {
        // MpmStress / volume-change |J - 1| heatmap
        let fb = p * 3u;
        let F = mat3x3<f32>(deform_f[fb].xyz, deform_f[fb + 1u].xyz, deform_f[fb + 2u].xyz);
        let det_f = dot(F[0], cross(F[1], F[2]));
        let strain = select(abs(det_f - 1.0) * 3.0, abs(jp - 1.0) * 3.0, mat_kind == MAT_FLUID || mat_kind == MAT_SMOKE);
        let hm = heatmap_color(strain);
        color_word = pack_rgb_keep_ramp(hm, bitcast<u32>(orig.cov0_color.w));
    } else if (mat_kind == MAT_FLUID && is_vol_splat) {
        // Aerated whitewater foam on fast waterfall free-fall streaks & turbulent plunge compression
        let spd = length(vel);
        let foam = clamp((spd - 3.0) * 0.14 + max(abs(jp - 1.0) - 0.08, 0.0) * 1.6, 0.0, 0.88);
        let cbits = bitcast<u32>(orig.cov0_color.w);
        let base_rgb = vec3<f32>(
            f32(cbits & 0xFFu) / 255.0,
            f32((cbits >> 8u) & 0xFFu) / 255.0,
            f32((cbits >> 16u) & 0xFFu) / 255.0
        );
        let aerated_rgb = mix(base_rgb, vec3<f32>(0.94, 0.98, 1.0), foam);
        color_word = pack_rgb_keep_ramp(aerated_rgb, cbits);
        eff_density = eff_density * mix(0.92, 1.25, foam);
    }

    let kind_out = select(orig.cov1_kind.w, bitcast<f32>(orig_kind_bits | SPLAT_KIND_VOLUMETRIC_MEDIA_BIT), mat_kind == MAT_SMOKE);
    live_splats[splat_idx] = SplatGpu(
        vec4<f32>(pos, eff_density),
        vec4<f32>(sigma_out[0].x, sigma_out[1].x, sigma_out[2].x, color_word),
        vec4<f32>(sigma_out[1].y, sigma_out[2].y, sigma_out[2].z, kind_out),
        vec4<f32>(orig.anim_extra.x, orig.anim_extra.y, orig.anim_extra.z, anim_w_out)
    );
}
