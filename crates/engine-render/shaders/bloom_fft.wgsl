// UE 5.9-Style GPU FFT Convolution Bloom Compute Pipeline (WebGPU Limits::default() Compliant)
// Prepended at shader creation time with size specialization constants:
//   const FFT_N: u32 = 256u | 512u | 1024u;
//   const FFT_HALF: u32 = 128u | 256u | 512u;
//   const FFT_LOG2: u32 = 8u | 9u | 10u;
//   const WG_SIZE: u32 = 128u | 128u | 256u;
//   const ELEMS_PER_THREAD: u32 = 2u | 4u | 4u;
//   const BUTTERFLIES_PER_THREAD: u32 = 1u | 2u | 2u;
//
// Shared memory footprint: FFT_N * 8 bytes = 2 KB (256) / 4 KB (512) / 8 KB (1024) <= 16 KB limit.
// Frequency buffer layout: 3 contiguous f32 complex planes (R, G, B), each FFT_HALF * FFT_N vec2<f32>,
// with column k == 0 packing real (DC_x, Nyquist_x) via Two-for-One Hermitian symmetry.

const PLANE_STRIDE: u32 = FFT_HALF * FFT_N;
const TWO_PI: f32 = 6.283185307179586;

struct ConvolutionBloomUniform {
    params_a: vec4<f32>,  // x = threshold, y = soft_knee, z = kernel_scale, w = scatter_dispersion
    params_b: vec4<f32>,  // x = pre_filter_min, y = pre_filter_max, z = pre_filter_mult, w = firefly_clamp
    kernel_uv: vec4<f32>, // x = center_u, y = center_v, z = inv_n2, w = kernel_base_coverage
    dims_a: vec4<u32>,    // x = fft_n, y = roi_w, z = roi_h, w = pad_x | (pad_y << 16)
    dims_b: vec4<u32>,    // x = kernel_src_w, y = kernel_src_h, z = 0, w = 0
};

@group(0) @binding(0) var<uniform> bloom_u: ConvolutionBloomUniform;
@group(0) @binding(1) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(2) var scene_hdr: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var<storage, read> kernel_src: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> freq_rw: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> freq_ro: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> kernel_energy_rw: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> kernel_energy_ro: array<vec4<f32>>;
@group(0) @binding(9) var bloom_out: texture_storage_2d<rgba16float, write>;

var<workgroup> smem: array<vec2<f32>, FFT_N>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn bit_reverse(x: u32) -> u32 {
    return reverseBits(x) >> (32u - FFT_LOG2);
}

// In-place Cooley-Tukey Radix-2 1D FFT over `smem[0..FFT_N]` (caller preloads in bit-reversed order).
// `dir = +1.0` for Forward DFT (exp(-i 2pi k n / N)), `dir = -1.0` for Inverse DFT (exp(+i 2pi k n / N)).
fn fft_1d(dir: f32, tid: u32) {
    for (var s: u32 = 0u; s < FFT_LOG2; s = s + 1u) {
        let half_m = 1u << s;
        let m = half_m << 1u;
        let inv_m = 1.0 / f32(m);
        for (var b_it: u32 = 0u; b_it < BUTTERFLIES_PER_THREAD; b_it = b_it + 1u) {
            let b = tid + b_it * WG_SIZE;
            let group = b >> s;
            let k = b & (half_m - 1u);
            let i0 = group * m + k;
            let i1 = i0 + half_m;
            let angle = dir * (-TWO_PI * f32(k) * inv_m);
            let w = vec2<f32>(cos(angle), sin(angle));
            let a = smem[i0];
            let t = cmul(smem[i1], w);
            smem[i0] = a + t;
            smem[i1] = a - t;
        }
        workgroupBarrier();
    }
}

fn karis_weight(c: vec3<f32>) -> f32 {
    let lum = dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + lum);
}

fn soft_threshold(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let pos = max(c, vec3<f32>(0.0));
    if (threshold <= 1e-4) {
        return pos;
    }
    let br = max(pos.r, max(pos.g, pos.b));
    let k = max(threshold * knee, 1e-4);
    let rq = clamp(br - threshold + k, 0.0, 2.0 * k);
    let soft = (rq * rq) / (4.0 * k);
    let contrib = max(soft, br - threshold) / max(br, 1e-5);
    return max(pos * max(contrib, 0.0), vec3<f32>(0.0));
}

fn apply_prefilter_boost(c: vec3<f32>) -> vec3<f32> {
    let mult = bloom_u.params_b.z;
    let p_min = bloom_u.params_b.x;
    let p_max = bloom_u.params_b.y;
    if (mult <= 1.0001 || p_max <= p_min + 1e-4) {
        return c;
    }
    let lum = dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    let t = clamp((lum - p_min) / (p_max - p_min), 0.0, 1.0);
    let smooth_t = t * t * (3.0 - 2.0 * t);
    return c * mix(1.0, mult, smooth_t);
}

fn sample_kernel_src_bilinear(uv: vec2<f32>) -> vec3<f32> {
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return vec3<f32>(0.0);
    }
    let kw = bloom_u.dims_b.x;
    let kh = bloom_u.dims_b.y;
    let fx = uv.x * f32(kw) - 0.5;
    let fy = uv.y * f32(kh) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);

    let cx0 = u32(clamp(x0, 0, i32(kw) - 1));
    let cy0 = u32(clamp(y0, 0, i32(kh) - 1));
    let cx1 = u32(clamp(x0 + 1, 0, i32(kw) - 1));
    let cy1 = u32(clamp(y0 + 1, 0, i32(kh) - 1));

    let p00 = kernel_src[cy0 * kw + cx0].rgb;
    let p10 = kernel_src[cy0 * kw + cx1].rgb;
    let p01 = kernel_src[cy1 * kw + cx0].rgb;
    let p11 = kernel_src[cy1 * kw + cx1].rgb;

    let top = mix(p00, p10, tx);
    let bot = mix(p01, p11, tx);
    var col = max(mix(top, bot, ty), vec3<f32>(0.0));

    // Smooth outer 4% border taper to prevent sharp square cutoff ringing in frequency domain
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let taper = smoothstep(0.0, 0.04, edge);
    col = col * taper;

    // Optional UE5 Scatter Dispersion shaping (1.0 = unmodified Fab EXR kernel)
    let disp = bloom_u.params_a.w;
    if (abs(disp - 1.0) > 1e-3) {
        col = pow(max(col, vec3<f32>(0.0)), vec3<f32>(1.0 / max(disp, 0.1)));
    }
    return col;
}

// Shared helper: store unpacked Two-for-One (R, G) horizontal spectrum from `smem` into `freq_rw`
fn store_hfft_rg_row(y: u32, tid: u32) {
    let row_off = y * FFT_HALF;
    for (var b_it: u32 = 0u; b_it < BUTTERFLIES_PER_THREAD; b_it = b_it + 1u) {
        let k = tid + b_it * WG_SIZE;
        if (k == 0u) {
            freq_rw[0u * PLANE_STRIDE + row_off] = vec2<f32>(smem[0u].x, smem[FFT_HALF].x);
            freq_rw[1u * PLANE_STRIDE + row_off] = vec2<f32>(smem[0u].y, smem[FFT_HALF].y);
        } else {
            let zk = smem[k];
            let znk = smem[FFT_N - k];
            let fr = 0.5 * vec2<f32>(zk.x + znk.x, zk.y - znk.y);
            let fg = 0.5 * vec2<f32>(zk.y + znk.y, znk.x - zk.x);
            freq_rw[0u * PLANE_STRIDE + row_off + k] = fr;
            freq_rw[1u * PLANE_STRIDE + row_off + k] = fg;
        }
    }
}

// Shared helper: store horizontal spectrum of real signal B from `smem` into `freq_rw` plane 2
fn store_hfft_b_row(y: u32, tid: u32) {
    let row_off = y * FFT_HALF;
    for (var b_it: u32 = 0u; b_it < BUTTERFLIES_PER_THREAD; b_it = b_it + 1u) {
        let k = tid + b_it * WG_SIZE;
        if (k == 0u) {
            freq_rw[2u * PLANE_STRIDE + row_off] = vec2<f32>(smem[0u].x, smem[FFT_HALF].x);
        } else {
            freq_rw[2u * PLANE_STRIDE + row_off + k] = smem[k];
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// DIRTY-CACHED KERNEL BAKE PASSES (K1 -> K2 -> K3, 0 ms/frame steady state)
// ═══════════════════════════════════════════════════════════════════════════

// K1: Resample source kernel with fftshift around `convolution_center` + Horizontal R2C FFT
// Dispatch: (1, FFT_N, 1)
@compute @workgroup_size(WG_SIZE)
fn cs_bloom_kernel_resample_hfft(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let y = wg_id.y;
    let tid = lid.x;
    let dy = select(f32(y), f32(y) - f32(FFT_N), y >= FFT_HALF);
    let scale = max(bloom_u.params_a.z, 0.05) * bloom_u.kernel_uv.w;
    let inv_span = 1.0 / (f32(FFT_N) * scale);
    let v = bloom_u.kernel_uv.y + dy * inv_span;

    var b_vals: array<f32, ELEMS_PER_THREAD>;
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let x = tid + i * WG_SIZE;
        let dx = select(f32(x), f32(x) - f32(FFT_N), x >= FFT_HALF);
        let u = bloom_u.kernel_uv.x + dx * inv_span;
        let kcol = sample_kernel_src_bilinear(vec2<f32>(u, v));
        smem[bit_reverse(x)] = vec2<f32>(kcol.r, kcol.g);
        b_vals[i] = kcol.b;
    }
    workgroupBarrier();

    fft_1d(1.0, tid);
    store_hfft_rg_row(y, tid);
    workgroupBarrier();

    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let x = tid + i * WG_SIZE;
        smem[bit_reverse(x)] = vec2<f32>(b_vals[i], 0.0);
    }
    workgroupBarrier();

    fft_1d(1.0, tid);
    store_hfft_b_row(y, tid);
}

// K2: Reduce global kernel energy from horizontal DC terms (`freq_ro[ch, y, 0].x == row sum`)
// Dispatch: (1, 1, 1)
@compute @workgroup_size(WG_SIZE)
fn cs_bloom_kernel_energy_reduce(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var sr = 0.0;
    var sg = 0.0;
    var sb = 0.0;
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let y = tid + i * WG_SIZE;
        let row_off = y * FFT_HALF;
        sr = sr + freq_ro[0u * PLANE_STRIDE + row_off].x;
        sg = sg + freq_ro[1u * PLANE_STRIDE + row_off].x;
        sb = sb + freq_ro[2u * PLANE_STRIDE + row_off].x;
    }
    // Both halves fit in `smem` because `2 * WG_SIZE <= FFT_N` for all tiers (256/512/1024)
    smem[tid] = vec2<f32>(sr, sg);
    smem[tid + WG_SIZE] = vec2<f32>(sb, 0.0);
    workgroupBarrier();

    var stride = WG_SIZE >> 1u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            smem[tid] = smem[tid] + smem[tid + stride];
            smem[tid + WG_SIZE] = smem[tid + WG_SIZE] + smem[tid + WG_SIZE + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        let total = max(vec3<f32>(smem[0u].x, smem[0u].y, smem[WG_SIZE].x), vec3<f32>(0.0));
        // Scalar luminance energy normalization preserves Fab chromatic/anamorphic/halation tints
        let luma_e = dot(total, vec3<f32>(0.2126, 0.7152, 0.0722));
        let inv_e = select(0.0, 1.0 / luma_e, luma_e > 1e-6);
        kernel_energy_rw[0u] = vec4<f32>(total, inv_e);
    }
}

// K3: Vertical C2C Forward FFT on kernel spectrum + scalar luminance energy normalization
// Dispatch: (FFT_HALF, 3, 1)
@compute @workgroup_size(WG_SIZE)
fn cs_bloom_kernel_vfft_normalize(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let k = wg_id.x;
    let ch = wg_id.y;
    let tid = lid.x;
    let plane_base = ch * PLANE_STRIDE + k;

    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let y = tid + i * WG_SIZE;
        smem[bit_reverse(y)] = freq_rw[plane_base + y * FFT_HALF];
    }
    workgroupBarrier();

    fft_1d(1.0, tid);

    let inv_e = kernel_energy_ro[0u].w;
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let y = tid + i * WG_SIZE;
        freq_rw[plane_base + y * FFT_HALF] = smem[y] * inv_e;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// PER-FRAME 3-DISPATCH FUSED FFT CONVOLUTION (`bloom_pass`)
// ═══════════════════════════════════════════════════════════════════════════

// P1: Exposure + 4-Tap Karis Prefilter + Soft Threshold / Boost + Active ROI Horiz R2C FFT
// Dispatch: (1, roi_h, 1) — skips padded top/bottom rows completely (safe even if dispatched as (1, FFT_N, 1))!
@compute @workgroup_size(WG_SIZE)
fn cs_bloom_prefilter_hfft(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ry = wg_id.y;
    let tid = lid.x;
    let roi_w = bloom_u.dims_a.y;
    let roi_h = bloom_u.dims_a.z;
    if (ry >= roi_h) {
        return;
    }
    let pad_x = bloom_u.dims_a.w & 0xFFFFu;
    let pad_y = (bloom_u.dims_a.w >> 16u) & 0xFFFFu;
    let y = pad_y + ry;

    let src_dims = max(vec2<f32>(textureDimensions(scene_hdr, 0)), vec2<f32>(1.0));
    let texel = vec2<f32>(1.0) / src_dims;
    let exp_mult = max(exposure_state[0u].x, 1e-4);
    let threshold = bloom_u.params_a.x;
    let knee = bloom_u.params_a.y;
    let clamp_max = bloom_u.params_b.w;

    let v = (f32(ry) + 0.5) / max(f32(roi_h), 1.0);

    var b_vals: array<f32, ELEMS_PER_THREAD>;
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let x = tid + i * WG_SIZE;
        var col = vec3<f32>(0.0);
        if (x >= pad_x && x < pad_x + roi_w) {
            let u = (f32(x - pad_x) + 0.5) / max(f32(roi_w), 1.0);
            let uv = vec2<f32>(u, v);

            // 4-tap Karis-weighted bilinear box filter (firefly-free HDR downsample into ROI)
            let a = textureSampleLevel(scene_hdr, linear_sampler, uv + vec2<f32>(-0.5, -0.5) * texel, 0.0).rgb * exp_mult;
            let b = textureSampleLevel(scene_hdr, linear_sampler, uv + vec2<f32>( 0.5, -0.5) * texel, 0.0).rgb * exp_mult;
            let c = textureSampleLevel(scene_hdr, linear_sampler, uv + vec2<f32>(-0.5,  0.5) * texel, 0.0).rgb * exp_mult;
            let d = textureSampleLevel(scene_hdr, linear_sampler, uv + vec2<f32>( 0.5,  0.5) * texel, 0.0).rgb * exp_mult;

            let ta = soft_threshold(a, threshold, knee);
            let tb = soft_threshold(b, threshold, knee);
            let tc = soft_threshold(c, threshold, knee);
            let td = soft_threshold(d, threshold, knee);

            let wa = karis_weight(ta);
            let wb = karis_weight(tb);
            let wc = karis_weight(tc);
            let wd = karis_weight(td);
            let avg = (ta * wa + tb * wb + tc * wc + td * wd) / max(wa + wb + wc + wd, 1e-4);
            col = min(apply_prefilter_boost(avg), vec3<f32>(clamp_max));
        }
        smem[bit_reverse(x)] = vec2<f32>(col.r, col.g);
        b_vals[i] = col.b;
    }
    workgroupBarrier();

    fft_1d(1.0, tid);
    store_hfft_rg_row(y, tid);
    workgroupBarrier();

    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let x = tid + i * WG_SIZE;
        smem[bit_reverse(x)] = vec2<f32>(b_vals[i], 0.0);
    }
    workgroupBarrier();

    fft_1d(1.0, tid);
    store_hfft_b_row(y, tid);
}

// P2: Fused Vertical Forward C2C FFT + Spectral Complex Kernel Multiply + Vertical Inverse C2C FFT
// Zero-fills padded rows outside `[pad_y, pad_y + roi_h)` directly in LDS (zero VRAM reads/writes for padded rows!)
// Dispatch: (FFT_HALF, 3, 1) — each workgroup exclusively owns column (k, ch) in-place!
@compute @workgroup_size(WG_SIZE)
fn cs_bloom_vfft_convolve_vifft(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let k = wg_id.x;
    let ch = wg_id.y;
    let tid = lid.x;
    let plane_base = ch * PLANE_STRIDE + k;
    let roi_h = bloom_u.dims_a.z;
    let pad_y = (bloom_u.dims_a.w >> 16u) & 0xFFFFu;
    let y_end = pad_y + roi_h;

    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let y = tid + i * WG_SIZE;
        var val = vec2<f32>(0.0);
        if (y >= pad_y && y < y_end) {
            val = freq_rw[plane_base + y * FFT_HALF];
        }
        smem[bit_reverse(y)] = val;
    }
    workgroupBarrier();

    // Vertical Forward FFT
    fft_1d(1.0, tid);

    // Frequency-domain complex multiply with cached kernel spectrum (`freq_ro`)
    var prod: array<vec2<f32>, ELEMS_PER_THREAD>;
    if (k == 0u) {
        // Column k == 0 packs two independent real signals (DC_x + i * Nyq_x):
        // Unpack both signal & kernel via Two-for-One symmetry, multiply separately, then repack!
        let mask = FFT_N - 1u;
        for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
            let ky = tid + i * WG_SIZE;
            let nky = (FFT_N - ky) & mask;

            let z0 = smem[ky];
            let zn0 = smem[nky];
            let s_dc = 0.5 * vec2<f32>(z0.x + zn0.x, z0.y - zn0.y);
            let s_nyq = 0.5 * vec2<f32>(z0.y + zn0.y, zn0.x - z0.x);

            let k0 = freq_ro[plane_base + ky * FFT_HALF];
            let kn0 = freq_ro[plane_base + nky * FFT_HALF];
            let k_dc = 0.5 * vec2<f32>(k0.x + kn0.x, k0.y - kn0.y);
            let k_nyq = 0.5 * vec2<f32>(k0.y + kn0.y, kn0.x - k0.x);

            let p_dc = cmul(s_dc, k_dc);
            let p_nyq = cmul(s_nyq, k_nyq);
            // Repack Z' = p_dc + i * p_nyq
            prod[i] = vec2<f32>(p_dc.x - p_nyq.y, p_dc.y + p_nyq.x);
        }
    } else {
        for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
            let ky = tid + i * WG_SIZE;
            let kv = freq_ro[plane_base + ky * FFT_HALF];
            prod[i] = cmul(smem[ky], kv);
        }
    }
    workgroupBarrier();

    // Reload bit-reversed product for Vertical Inverse FFT
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let ky = tid + i * WG_SIZE;
        smem[bit_reverse(ky)] = prod[i];
    }
    workgroupBarrier();

    fft_1d(-1.0, tid);

    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let y = tid + i * WG_SIZE;
        if (y >= pad_y && y < y_end) {
            freq_rw[plane_base + y * FFT_HALF] = smem[y];
        }
    }
}

// P3: Horizontal Two-for-One C2R Inverse FFT + 1/N² Scaling + Active ROI Crop -> `bloom_out`
// Dispatch: (1, roi_h, 1) — skips padded top/bottom rows completely!
@compute @workgroup_size(WG_SIZE)
fn cs_bloom_hifft_crop(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let ry = wg_id.y;
    let tid = lid.x;
    let roi_w = bloom_u.dims_a.y;
    let roi_h = bloom_u.dims_a.z;
    if (ry >= roi_h) {
        return;
    }
    let pad_x = bloom_u.dims_a.w & 0xFFFFu;
    let pad_y = (bloom_u.dims_a.w >> 16u) & 0xFFFFu;
    let y = pad_y + ry;
    let row_off = y * FFT_HALF;
    let inv_n2 = bloom_u.kernel_uv.z;

    let r0 = freq_ro[0u * PLANE_STRIDE + row_off];
    let g0 = freq_ro[1u * PLANE_STRIDE + row_off];
    let b0 = freq_ro[2u * PLANE_STRIDE + row_off];

    // 1. Repack Two-for-One (R + i*G) full Hermitian spectrum and run Horizontal IFFT
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let k = tid + i * WG_SIZE;
        var z: vec2<f32>;
        if (k == 0u) {
            z = vec2<f32>(r0.x, g0.x);
        } else if (k == FFT_HALF) {
            z = vec2<f32>(r0.y, g0.y);
        } else if (k < FFT_HALF) {
            let fr = freq_ro[0u * PLANE_STRIDE + row_off + k];
            let fg = freq_ro[1u * PLANE_STRIDE + row_off + k];
            z = vec2<f32>(fr.x - fg.y, fr.y + fg.x);
        } else {
            let m = FFT_N - k;
            let fr = freq_ro[0u * PLANE_STRIDE + row_off + m];
            let fg = freq_ro[1u * PLANE_STRIDE + row_off + m];
            z = vec2<f32>(fr.x + fg.y, fg.x - fr.y);
        }
        smem[bit_reverse(k)] = z;
    }
    workgroupBarrier();

    fft_1d(-1.0, tid);

    var out_rg: array<vec2<f32>, ELEMS_PER_THREAD>;
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let x = tid + i * WG_SIZE;
        out_rg[i] = max(smem[x] * inv_n2, vec2<f32>(0.0));
    }
    workgroupBarrier();

    // 2. Repack B full Hermitian spectrum and run Horizontal IFFT
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let k = tid + i * WG_SIZE;
        var w: vec2<f32>;
        if (k == 0u) {
            w = vec2<f32>(b0.x, 0.0);
        } else if (k == FFT_HALF) {
            w = vec2<f32>(b0.y, 0.0);
        } else if (k < FFT_HALF) {
            w = freq_ro[2u * PLANE_STRIDE + row_off + k];
        } else {
            let fb = freq_ro[2u * PLANE_STRIDE + row_off + (FFT_N - k)];
            w = vec2<f32>(fb.x, -fb.y);
        }
        smem[bit_reverse(k)] = w;
    }
    workgroupBarrier();

    fft_1d(-1.0, tid);

    // 3. Crop active ROI and store final HDR optical bloom contribution
    for (var i: u32 = 0u; i < ELEMS_PER_THREAD; i = i + 1u) {
        let x = tid + i * WG_SIZE;
        if (x >= pad_x && x < pad_x + roi_w) {
            let out_b = max(smem[x].x * inv_n2, 0.0);
            let rgb = min(vec3<f32>(out_rg[i].x, out_rg[i].y, out_b), vec3<f32>(65000.0));
            textureStore(bloom_out, vec2<i32>(i32(x - pad_x), i32(ry)), vec4<f32>(rgb, 1.0));
        }
    }
}
