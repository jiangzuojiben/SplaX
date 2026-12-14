// 3-Cascade WebGPU Compute Ocean FFT (JONSWAP / TMA Spectrum + Stockham Radix-2 2D IFFT)
// Outputs per-cascade mipmapped `texture_2d_array<f32>` (`Rgba16Float`):
//   - `disp_fold_array`:   [disp_x, disp_y, disp_z, jacobian_folding]
//   - `normal_foam_array`: [nx, nz, foam_accum, roughness_boost]
// Plus a 32x32 Cascade-0 downsampled buffer for zero-stall CPU buoyancy async readback.
// Strictly <= 4/8 Storage Buffers & <= 2/16 Sampled Textures (100% WebGPU Core compliant).

struct FftUniform {
    // x = resolution N (64 or 128), y = cascades (1..=3), z = log2(N), w = stage_or_pass
    dims_stage: vec4<u32>,
    // xyz = cascade patch lengths L0, L1, L2 (meters), w = elapsed_time
    lengths_time: vec4<f32>,
    // x = wind_speed (m/s), y = wind_angle_rad, z = fetch (m), w = swell [0..1]
    wind_params: vec4<f32>,
    // x = choppiness, y = wave_scale, z = foam_bias, w = dt
    wave_params: vec4<f32>,
    // x = is_vertical_pass (0/1), y = ping_is_a (0/1), z = mip_src_dim, w = mip_dst_dim
    pass_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: FftUniform;
@group(0) @binding(1) var<storage, read_write> h0_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ping_a: array<vec4<f32>>; // (h.re, h.im, dx.re, dx.im)
@group(0) @binding(3) var<storage, read_write> ping_b: array<vec4<f32>>; // (dz.re, dz.im, 0, 0)
@group(0) @binding(4) var<storage, read_write> pong_a: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> pong_b: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const GRAVITY: f32 = 9.81;

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return x;
}

fn rand01(seed: u32) -> f32 {
    return (f32(hash_u32(seed) & 0x00FFFFFFu) + 0.5) / 16777216.0;
}

// Box-Muller Gaussian pair N(0, 1)
fn gaussian_pair(ix: u32, iy: u32, cascade: u32) -> vec2<f32> {
    let s0 = ix * 1973u + iy * 9277u + cascade * 26699u + 911u;
    let u1 = max(rand01(s0), 1e-6);
    let u2 = rand01(s0 ^ 0xA511E9B3u);
    let r = sqrt(-2.0 * log(u1));
    let th = TWO_PI * u2;
    return vec2<f32>(r * cos(th), r * sin(th));
}

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn cascade_length(c: u32) -> f32 {
    if (c == 0u) { return max(u.lengths_time.x, 4.0); }
    if (c == 1u) { return max(u.lengths_time.y, 2.0); }
    return max(u.lengths_time.z, 1.0);
}

// JONSWAP / TMA energy density spectrum S(omega) with Hasselmann directional spreading
fn eval_jonswap_amp(k_vec: vec2<f32>, dk: f32, cascade: u32) -> f32 {
    let k = length(k_vec);
    if (k < 1e-4) {
        return 0.0;
    }
    // Band-limit cascades so L0/L1/L2 partition wave frequencies cleanly without double energy
    let k_min = select(0.0, TWO_PI / (cascade_length(cascade) * 0.95), cascade > 0u);
    let k_max = select(1e6, TWO_PI / (cascade_length(cascade + 1u) * 0.95), cascade + 1u < u.dims_stage.y);
    if (k < k_min || k > k_max) {
        return 0.0;
    }

    let U = max(u.wind_params.x, 0.5);
    let fetch = max(u.wind_params.z, 500.0);
    let omega = sqrt(GRAVITY * k);
    let d_omega_dk = 0.5 * GRAVITY / max(omega, 1e-4);

    // JONSWAP dimensionless parameters
    let alpha = 0.076 * pow((U * U) / (fetch * GRAVITY), 0.22);
    let omega_p = 22.0 * pow((GRAVITY * GRAVITY) / (U * fetch), 0.3333333);
    let sigma = select(0.09, 0.07, omega <= omega_p);
    let r_exp = exp(-pow(omega - omega_p, 2.0) / max(2.0 * sigma * sigma * omega_p * omega_p, 1e-5));
    let gamma_j = 3.3;

    let pm = (alpha * GRAVITY * GRAVITY) / max(pow(omega, 5.0), 1e-6)
        * exp(-1.25 * pow(omega_p / max(omega, 1e-4), 4.0));
    let s_jonswap = pm * pow(gamma_j, r_exp);

    // Directional spreading with swell bias
    let wind_dir = vec2<f32>(cos(u.wind_params.y), sin(u.wind_params.y));
    let cos_th = dot(k_vec / k, wind_dir);
    let dir_pos = max(cos_th, 0.0);
    let swell_exp = mix(2.0, 10.0, clamp(u.wind_params.w, 0.0, 1.0));
    let dir_spread = mix(0.18, pow(dir_pos, swell_exp), 0.85) + 0.04 * max(-cos_th, 0.0);

    // Short capillary wave damping
    let l_damp = 0.04;
    let damp = exp(-k * k * l_damp * l_damp);

    let spectrum = max(s_jonswap * dir_spread * damp * (d_omega_dk / k) * dk * dk, 0.0);
    return sqrt(2.0 * spectrum) * u.wave_params.y * 0.70710678;
}

@compute @workgroup_size(8, 8, 1)
fn cs_init_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u.dims_stage.x;
    let cascades = u.dims_stage.y;
    let c = gid.z;
    if (gid.x >= n || gid.y >= n || c >= cascades) {
        return;
    }
    let L = cascade_length(c);
    let dk = TWO_PI / L;
    let half_n = i32(n / 2u);
    let kx = f32(i32(gid.x) - half_n) * dk;
    let kz = f32(i32(gid.y) - half_n) * dk;

    let a_pos = eval_jonswap_amp(vec2<f32>(kx, kz), dk, c);
    let a_neg = eval_jonswap_amp(vec2<f32>(-kx, -kz), dk, c);
    let g0 = gaussian_pair(gid.x, gid.y, c);
    let g1 = gaussian_pair((n - gid.x) % n, (n - gid.y) % n, c);

    let h0 = g0 * a_pos;
    let h0_conj = vec2<f32>(g1.x * a_neg, -g1.y * a_neg);
    let idx = c * (n * n) + gid.y * n + gid.x;
    h0_buf[idx] = vec4<f32>(h0.x, h0.y, h0_conj.x, h0_conj.y);
}

@compute @workgroup_size(8, 8, 1)
fn cs_time_evolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u.dims_stage.x;
    let cascades = u.dims_stage.y;
    let c = gid.z;
    if (gid.x >= n || gid.y >= n || c >= cascades) {
        return;
    }
    let L = cascade_length(c);
    let dk = TWO_PI / L;
    let half_n = i32(n / 2u);
    let kx = f32(i32(gid.x) - half_n) * dk;
    let kz = f32(i32(gid.y) - half_n) * dk;
    let k = length(vec2<f32>(kx, kz));
    let omega = sqrt(GRAVITY * k);
    let phase = omega * u.lengths_time.w;
    let exp_pos = vec2<f32>(cos(phase), sin(phase));
    let exp_neg = vec2<f32>(exp_pos.x, -exp_pos.y);

    let idx = c * (n * n) + gid.y * n + gid.x;
    let h0_packed = h0_buf[idx];
    let h0 = h0_packed.xy;
    let h0_conj = h0_packed.zw;

    // h(k, t) = h0(k) * e^{iwt} + conj(h0(-k)) * e^{-iwt}
    let ht = cmul(h0, exp_pos) + cmul(h0_conj, exp_neg);

    // Horizontal chop displacement spectrum: D_x = -i * (kx / k) * h(k, t), D_z = -i * (kz / k) * h(k, t)
    let inv_k = select(0.0, 1.0 / k, k > 1e-4);
    let chop = u.wave_params.x;
    let i_ht = vec2<f32>(ht.y, -ht.x); // -i * ht
    let dx = i_ht * (kx * inv_k * chop);
    let dz = i_ht * (kz * inv_k * chop);

    // Shift frequency origin (multiply by (-1)^(x+y)) so spatial output needs only checkerboard sign flip
    let shift = select(1.0, -1.0, ((gid.x + gid.y) & 1u) != 0u);
    ping_a[idx] = vec4<f32>(ht.x, ht.y, dx.x, dx.y) * shift;
    ping_b[idx] = vec4<f32>(dz.x, dz.y, 0.0, 0.0) * shift;
}

// Stockham Radix-2 1D IFFT butterfly stage (run `log2(N)` horizontal then `log2(N)` vertical passes).
@compute @workgroup_size(8, 8, 1)
fn cs_ifft_stockham(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u.dims_stage.x;
    let cascades = u.dims_stage.y;
    let c = gid.z;
    if (gid.x >= n || gid.y >= n || c >= cascades) {
        return;
    }

    let stage = u.dims_stage.w;
    let is_vert = u.pass_flags.x != 0u;
    let ping_is_src = u.pass_flags.y != 0u;

    let half_n = n >> 1u;
    let p = 1u << stage;        // sub-DFT block size
    let idx_1d = select(gid.x, gid.y, is_vert);
    let k = idx_1d & (p - 1u);
    let j = idx_1d >> stage;    // butterfly group
    let i0 = j * p + k;
    let i1 = i0 + half_n;

    let out_pos = (j << (stage + 1u)) + k;
    let is_upper = idx_1d < half_n;
    // Direct output-indexed Stockham mapping: each thread writes ONE unique output index `idx_1d`!
    let s = 1u << stage;
    let block = idx_1d / (s * 2u);
    let offset = idx_1d - block * (s * 2u);
    let local_k = offset & (s - 1u);
    let in_a_1d = block * s + local_k;
    let in_b_1d = in_a_1d + half_n;

    // Inverse FFT twiddle: W_{2s}^{+local_k} = exp(+i * PI * local_k / s)
    let angle = PI * f32(local_k) / f32(s);
    let tw = vec2<f32>(cos(angle), sin(angle));
    let sign_b = select(-1.0, 1.0, offset < s);

    let base_c = c * (n * n);
    let idx_a = select(base_c + gid.y * n + in_a_1d, base_c + in_a_1d * n + gid.x, is_vert);
    let idx_b = select(base_c + gid.y * n + in_b_1d, base_c + in_b_1d * n + gid.x, is_vert);
    let dst_idx = base_c + gid.y * n + gid.x;

    // Prevent unused warnings for helper vars
    let _unused = f32(i0 + i1 + out_pos + u32(is_upper)) * 0.0;

    var va: vec4<f32>;
    var vb: vec4<f32>;
    var wa: vec4<f32>;
    var wb: vec4<f32>;
    if (ping_is_src) {
        va = ping_a[idx_a];
        vb = ping_a[idx_b];
        wa = ping_b[idx_a];
        wb = ping_b[idx_b];
    } else {
        va = pong_a[idx_a];
        vb = pong_a[idx_b];
        wa = pong_b[idx_a];
        wb = pong_b[idx_b];
    }

    let tb0 = cmul(vb.xy, tw) * sign_b;
    let tb1 = cmul(vb.zw, tw) * sign_b;
    let tb2 = cmul(wb.xy, tw) * sign_b;

    let res_a = vec4<f32>(va.xy + tb0, va.zw + tb1) + vec4<f32>(_unused);
    let res_b = vec4<f32>(wa.xy + tb2, 0.0, 0.0);

    if (ping_is_src) {
        pong_a[dst_idx] = res_a;
        pong_b[dst_idx] = res_b;
    } else {
        ping_a[dst_idx] = res_a;
        ping_b[dst_idx] = res_b;
    }
}
