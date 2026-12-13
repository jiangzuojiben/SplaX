// UE 5.9 64-Bin Log2 Luminance Histogram & EV100 Eye Adaptation Compute Passes
// Ported from UE 5.9: PostProcessHistogram.usf & PostProcessEyeAdaptation.usf

struct ExposureUniform {
    params_a: vec4<f32>, // x = exposure_ev100, y = min_ev100, z = max_ev100, w = dt
    params_b: vec4<f32>, // x = speed_up, y = speed_down, z = low_pct, w = high_pct
    flags: vec4<u32>,    // x = mode (0=Manual, 1=AutoHistogram), y = reset_flag
};

@group(0) @binding(0) var<uniform> exp_u: ExposureUniform;
@group(0) @binding(1) var scene_hdr: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> hist_bins: array<atomic<u32>>;
// Single vec4<f32> state: [cur_exposure_mult, target_exposure_mult, avg_lum, cur_ev100]
@group(0) @binding(3) var<storage, read_write> exposure_state: array<vec4<f32>>;

const HIST_BINS: u32 = 64u;
const LOG2_MIN: f32 = -8.0;
const LOG2_MAX: f32 = 8.0;

@compute @workgroup_size(64)
fn cs_histogram_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < HIST_BINS) {
        atomicStore(&hist_bins[gid.x], 0u);
    }
}

var<workgroup> wg_hist: array<atomic<u32>, 64>;

// Privatized 16x16 workgroup-shared 64-bin luminance histogram + 2x2 strided pixel sampling.
// Recommended dispatch: `(virtual_w.div_ceil(32), virtual_h.div_ceil(32), 1)` (safe even with larger legacy dispatches).
@compute @workgroup_size(16, 16, 1)
fn cs_histogram_build(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    // 1. Uniformly zero on-chip workgroup histogram (ZERO early returns before barriers!)
    if (lidx < HIST_BINS) {
        atomicStore(&wg_hist[lidx], 0u);
    }
    workgroupBarrier();

    // 2. 2x2 strided pixel sample -> fast workgroup-local atomicAdd
    let dims = textureDimensions(scene_hdr);
    let px_coord = gid.xy * 2u;
    if (px_coord.x < dims.x && px_coord.y < dims.y) {
        let px = textureLoad(scene_hdr, vec2<i32>(px_coord), 0);
        // Weight foreground pixels strongly; still include background at low weight so empty scenes stay sane
        let lum = dot(max(px.rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
        let log_l = clamp(log2(max(lum, 1e-6)), LOG2_MIN, LOG2_MAX);
        let t = (log_l - LOG2_MIN) / (LOG2_MAX - LOG2_MIN);
        let bin = min(u32(floor(t * f32(HIST_BINS))), HIST_BINS - 1u);
        let weight = select(1u, 4u, px.a >= 0.08);
        atomicAdd(&wg_hist[bin], weight);
    }
    workgroupBarrier();

    // 3. Single coalesced global atomicAdd per non-zero bin per 16x16 workgroup (256x fewer global atomics!)
    if (lidx < HIST_BINS) {
        let count = atomicLoad(&wg_hist[lidx]);
        if (count > 0u) {
            atomicAdd(&hist_bins[lidx], count);
        }
    }
}

@compute @workgroup_size(1)
fn cs_eye_adaptation() {
    let mode = exp_u.flags.x;
    let reset = exp_u.flags.y != 0u;
    let ev_bias = exp_u.params_a.x;

    // Mode 0: Deterministic Manual EV100 (default for crisp pixel-art stability!)
    if (mode == 0u) {
        let mult = exp2(ev_bias);
        exposure_state[0] = vec4<f32>(mult, mult, 0.18, ev_bias);
        return;
    }

    // Mode 1: UE 5.9 64-bin 10%-90% Trimmed-Mean Log2 Histogram Auto-Exposure
    var total = 0.0;
    for (var i = 0u; i < HIST_BINS; i = i + 1u) {
        total = total + f32(atomicLoad(&hist_bins[i]));
    }

    var avg_lum = 0.18;
    if (total > 1.0) {
        let low_cut = total * exp_u.params_b.z;
        let high_cut = total * exp_u.params_b.w;
        var accum_cnt = 0.0;
        var weighted_log = 0.0;
        var kept_cnt = 0.0;

        for (var i = 0u; i < HIST_BINS; i = i + 1u) {
            let c = f32(atomicLoad(&hist_bins[i]));
            let prev = accum_cnt;
            accum_cnt = accum_cnt + c;

            let lo = max(prev, low_cut);
            let hi = min(accum_cnt, high_cut);
            let take = max(hi - lo, 0.0);
            if (take > 0.0) {
                let bin_t = (f32(i) + 0.5) / f32(HIST_BINS);
                let bin_log2 = mix(LOG2_MIN, LOG2_MAX, bin_t);
                weighted_log = weighted_log + bin_log2 * take;
                kept_cnt = kept_cnt + take;
            }
        }
        if (kept_cnt > 0.5) {
            avg_lum = exp2(weighted_log / kept_cnt);
        }
    }

    // Target exposure maps scene trimmed-mean luminance to middle-grey (0.18) + manual EV100 bias
    let raw_ev = clamp(log2(max(avg_lum, 1e-4) / 0.18), exp_u.params_a.y, exp_u.params_a.z);
    let target_mult = clamp(exp2(-raw_ev + ev_bias), 0.0625, 16.0);

    let prev = exposure_state[0];
    let prev_mult = select(prev.x, target_mult, reset || prev.x <= 1e-4);
    let speed = select(exp_u.params_b.y, exp_u.params_b.x, target_mult < prev_mult);
    let alpha = 1.0 - exp(-exp_u.params_a.w * speed);
    let cur_mult = mix(prev_mult, target_mult, clamp(alpha, 0.0, 1.0));

    exposure_state[0] = vec4<f32>(cur_mult, target_mult, avg_lum, -log2(max(cur_mult, 1e-4)));
}
