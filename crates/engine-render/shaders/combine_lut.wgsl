// UE 5.9 32^3 3D Color Grading + Tonemap LUT Baker (Dirty-Cached Compute Pass)
// Ported from UE 5.9: ColorSpace.ush, ACESCommon.ush, TonemapCommon.ush, PostProcessCombineLUTs.usf
// Supports:
// - 14-stop UE LinToLog / LogToLin shaper (exact 0.0 black floor + LinearGrey=0.18 -> ~444/1023)
// - Krystek/CIE-D White Balance (Temperature K + Tint) via Bradford CAT
// - Working Color Space (Linear sRGB / ACEScg AP1) + UE 5.9 Nuke Global/Shadows/Midtones/Highlights
// - Tonemappers: 0=ACES Filmic (UE 5.9 FilmToneMap), 1=AgX, 2=Khronos PBR Neutral, 3=None

struct CombineLutUniform {
    flags: vec4<u32>,      // x = working_space (0=LinSRGB, 1=ACEScg), y = tonemapper (0=ACES,1=AgX,2=PBRNeutral,3=None), z = ext_lut_mode (0=Off,1=SrgbDisplay,2=LinearWorking)
    film_a: vec4<f32>,     // x = slope, y = toe, z = shoulder, w = black_clip
    film_b: vec4<f32>,     // x = white_clip, y = white_temp_k, z = white_tint, w = custom_lut_intensity
    smh_ranges: vec4<f32>, // x = shadows_max, y = highlights_min, z = highlights_max

    global_sat: vec4<f32>,
    global_con: vec4<f32>,
    global_gam: vec4<f32>,
    global_gain: vec4<f32>,
    global_off: vec4<f32>,

    shadow_sat: vec4<f32>,
    shadow_con: vec4<f32>,
    shadow_gam: vec4<f32>,
    shadow_gain: vec4<f32>,
    shadow_off: vec4<f32>,

    mid_sat: vec4<f32>,
    mid_con: vec4<f32>,
    mid_gam: vec4<f32>,
    mid_gain: vec4<f32>,
    mid_off: vec4<f32>,

    high_sat: vec4<f32>,
    high_con: vec4<f32>,
    high_gam: vec4<f32>,
    high_gain: vec4<f32>,
    high_off: vec4<f32>,
};

@group(0) @binding(0) var<uniform> lut_u: CombineLutUniform;
@group(0) @binding(1) var lut_3d_dst: texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var ext_lut_3d: texture_3d<f32>;
@group(0) @binding(3) var ext_lut_sampler: sampler;

const LUT_LOG_GREY: f32 = 444.0 / 1023.0;
const LUT_STOPS: f32 = 14.0;
// 0.18 * exp2(-LUT_LOG_GREY * 14.0) so LogToLin(0.0) == 0.0 EXACTLY
const LUT_LIN_MIN: f32 = 0.002667978;

const AP1_RGB2Y: vec3<f32> = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
const SRGB_RGB2Y: vec3<f32> = vec3<f32>(0.2126390059, 0.7151686788, 0.0721923154);

// Standard WGSL column-major matrices matching UE 5.9 ACESCommon.ush (row-major transposed)
const SRGB_TO_AP1 = mat3x3<f32>(
    vec3<f32>(0.6131324224, 0.0701243808, 0.0205876575),
    vec3<f32>(0.3395380158, 0.9163940113, 0.1095745716),
    vec3<f32>(0.0474166960, 0.0134515240, 0.8697854040)
);

const AP1_TO_SRGB = mat3x3<f32>(
    vec3<f32>( 1.7048586763, -0.1300768242, -0.0239640729),
    vec3<f32>(-0.6217160219,  1.1407357748, -0.1289755083),
    vec3<f32>(-0.0832993717, -0.0105598017,  1.1530140189)
);

const AP1_TO_AP0 = mat3x3<f32>(
    vec3<f32>(0.6954522414, 0.0447945634, -0.0055258826),
    vec3<f32>(0.1406786965, 0.8596711185,  0.0040252103),
    vec3<f32>(0.1638690622, 0.0955343182,  1.0015006723)
);

const AP0_TO_AP1 = mat3x3<f32>(
    vec3<f32>( 1.4514393161, -0.0765537734,  0.0083161484),
    vec3<f32>(-0.2365107469,  1.1762296998, -0.0060324498),
    vec3<f32>(-0.2149285693, -0.0996759264,  0.9977163014)
);

// Bradford Cone Response + Inverse (UE 5.9 ColorSpace.ush)
const XYZ_TO_LMS = mat3x3<f32>(
    vec3<f32>( 0.8951, -0.7502,  0.0389),
    vec3<f32>( 0.2664,  1.7135, -0.0685),
    vec3<f32>(-0.1614,  0.0367,  1.0296)
);

const LMS_TO_XYZ = mat3x3<f32>(
    vec3<f32>( 0.9869929,  0.4323053, -0.0085287),
    vec3<f32>(-0.1470543,  0.5183603,  0.0400428),
    vec3<f32>( 0.1599627,  0.0492912,  0.9684867)
);

const SRGB_TO_XYZ = mat3x3<f32>(
    vec3<f32>(0.4123908, 0.2126390, 0.0193308),
    vec3<f32>(0.3575843, 0.7151687, 0.1191948),
    vec3<f32>(0.1804808, 0.0721923, 0.9505322)
);

const XYZ_TO_SRGB = mat3x3<f32>(
    vec3<f32>( 3.2409699, -0.9692436,  0.0556301),
    vec3<f32>(-1.5373832,  1.8759675, -0.2039770),
    vec3<f32>(-0.4986108,  0.0415551,  1.0569715)
);

fn log_to_lin_lut(log_c: vec3<f32>) -> vec3<f32> {
    return max(0.18 * exp2((log_c - vec3<f32>(LUT_LOG_GREY)) * LUT_STOPS) - vec3<f32>(LUT_LIN_MIN), vec3<f32>(0.0));
}

// Krystek Planckian (<4000 K) + CIE-D Daylight (>=4000 K) + Bradford White Balance (UE 5.9 TonemapCommon.ush)
fn planckian_xy(t: f32) -> vec2<f32> {
    let t2 = t * t;
    let u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t2)
        / (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t2);
    let v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t2)
        / (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t2);
    let denom = max(2.0 * u - 8.0 * v + 4.0, 1e-4);
    return vec2<f32>((3.0 * u) / denom, (2.0 * v) / denom);
}

fn cie_d_xy(t: f32) -> vec2<f32> {
    let x = select(
        -2.0064e9 / (t * t * t) + 1.9018e6 / (t * t) + 0.24748e3 / t + 0.237040,
        -4.6070e9 / (t * t * t) + 2.9678e6 / (t * t) + 0.09911e3 / t + 0.244063,
        t <= 7000.0
    );
    let y = -3.0 * x * x + 2.87 * x - 0.275;
    return vec2<f32>(x, y);
}

fn white_balance_srgb_unclamped(lin_srgb: vec3<f32>, temp_k: f32, tint: f32) -> vec3<f32> {
    if (abs(temp_k - 6500.0) < 1.0 && abs(tint) < 1e-4) {
        return lin_srgb;
    }
    let t = clamp(temp_k, 1000.0, 15000.0);
    let xy_p = planckian_xy(t);
    let xy_d = cie_d_xy(max(t, 4000.0));
    let xy_blend = smoothstep(3800.0, 4200.0, t);
    let xy = mix(xy_p, xy_d, xy_blend);
    let x = xy.x;
    let y = max(xy.y + tint * 0.05, 1e-4);
    let src_xyz = vec3<f32>(x / y, 1.0, max(1.0 - x - y, 1e-4) / y);
    let d65_xyz = vec3<f32>(0.95047, 1.0, 1.08883);

    let src_lms = XYZ_TO_LMS * src_xyz;
    let d65_lms = XYZ_TO_LMS * d65_xyz;
    let gain_lms = d65_lms / max(src_lms, vec3<f32>(1e-4));

    let xyz = SRGB_TO_XYZ * lin_srgb;
    let lms = (XYZ_TO_LMS * xyz) * gain_lms;
    return XYZ_TO_SRGB * (LMS_TO_XYZ * lms);
}

// UE 5.9 PostProcessCombineLUTs.usf `ColorCorrect`
fn color_correct_band(
    c: vec3<f32>,
    rgb2y: vec3<f32>,
    sat: vec4<f32>,
    con: vec4<f32>,
    gam: vec4<f32>,
    gain: vec4<f32>,
    off: vec4<f32>
) -> vec3<f32> {
    let cp = max(c, vec3<f32>(0.0));
    let luma = dot(cp, rgb2y);
    var w = max(vec3<f32>(0.0), mix(vec3<f32>(luma), cp, sat.xyz * sat.w));
    let con_p = max(con.xyz * con.w, vec3<f32>(0.01));
    w = pow(max(w * (1.0 / 0.18), vec3<f32>(0.0)), con_p) * 0.18;
    let gam_p = max(gam.xyz * gam.w, vec3<f32>(0.01));
    w = pow(max(w, vec3<f32>(0.0)), vec3<f32>(1.0) / gam_p);
    w = w * (gain.xyz * gain.w) + (off.xyz + off.w);
    return max(w, vec3<f32>(0.0));
}

// UE 5.9 Nuke-style Global + Shadows / Midtones / Highlights grading with partition-of-unity weights
fn color_correct_all(c: vec3<f32>, rgb2y: vec3<f32>) -> vec3<f32> {
    let luma = dot(max(c, vec3<f32>(0.0)), rgb2y);
    let raw_sh = 1.0 - smoothstep(0.0, max(lut_u.smh_ranges.x, 0.001), luma);
    let raw_hi = smoothstep(lut_u.smh_ranges.y, max(lut_u.smh_ranges.z, lut_u.smh_ranges.y + 0.01), luma);
    let raw_mid = max(1.0 - raw_sh - raw_hi, 0.0);
    let w_sum = max(raw_sh + raw_mid + raw_hi, 1e-4);
    let w_sh = raw_sh / w_sum;
    let w_mid = raw_mid / w_sum;
    let w_hi = raw_hi / w_sum;

    let c_sh = color_correct_band(
        c,
        rgb2y,
        lut_u.shadow_sat * lut_u.global_sat,
        lut_u.shadow_con * lut_u.global_con,
        lut_u.shadow_gam * lut_u.global_gam,
        lut_u.shadow_gain * lut_u.global_gain,
        lut_u.shadow_off + lut_u.global_off
    );
    let c_mid = color_correct_band(
        c,
        rgb2y,
        lut_u.mid_sat * lut_u.global_sat,
        lut_u.mid_con * lut_u.global_con,
        lut_u.mid_gam * lut_u.global_gam,
        lut_u.mid_gain * lut_u.global_gain,
        lut_u.mid_off + lut_u.global_off
    );
    let c_hi = color_correct_band(
        c,
        rgb2y,
        lut_u.high_sat * lut_u.global_sat,
        lut_u.high_con * lut_u.global_con,
        lut_u.high_gam * lut_u.global_gam,
        lut_u.high_gain * lut_u.global_gain,
        lut_u.high_off + lut_u.global_off
    );
    return max(c_sh * w_sh + c_mid * w_mid + c_hi * w_hi, vec3<f32>(0.0));
}

// UE 5.9 TonemapCommon.ush `FilmToneMap` (ACES Filmic in AP1 -> AP1)
fn ue5_aces_film_tonemap_ap1(color_ap1: vec3<f32>) -> vec3<f32> {
    var color_ap0 = AP1_TO_AP0 * color_ap1;

    // RRT Glow module (TonemapCommon.ush:150-159)
    let c_min = min(color_ap0.r, min(color_ap0.g, color_ap0.b));
    let c_max = max(color_ap0.r, max(color_ap0.g, color_ap0.b));
    let sat = (max(c_max, 1e-10) - max(c_min, 1e-10)) / max(c_max, 1e-2);
    let yc = (color_ap0.b + color_ap0.g + color_ap0.r) * 0.333333;
    let s_t = clamp((sat - 0.4) / 0.2, 0.0, 1.0);
    let s_sig = s_t * s_t * (3.0 - 2.0 * s_t);
    let glow = select(0.05 * s_sig, 0.05 * s_sig * (0.08 / max(yc, 1e-4)), yc >= 0.08);
    color_ap0 = color_ap0 * (1.0 + clamp(glow, 0.0, 0.15));

    // Convert back to AP1 & Pre-desaturate (0.96)
    var working = max(AP0_TO_AP1 * color_ap0, vec3<f32>(0.0));
    working = mix(vec3<f32>(dot(working, AP1_RGB2Y)), working, 0.96);

    let slope = lut_u.film_a.x;
    let toe = lut_u.film_a.y;
    let shoulder = lut_u.film_a.z;
    let black_clip = lut_u.film_a.w;
    let white_clip = lut_u.film_b.x;

    let toe_scale = 1.0 + black_clip - toe;
    let shoulder_scale = 1.0 + white_clip - shoulder;
    let in_match = 0.18;
    let out_match = 0.18;
    let log10_in = log(in_match) / log(10.0);

    var toe_match: f32;
    if (toe > 0.8) {
        toe_match = (1.0 - toe - out_match) / slope + log10_in;
    } else {
        let bt = clamp((out_match + black_clip) / max(toe_scale, 1e-4) - 1.0, -0.999, 0.999);
        toe_match = log10_in - 0.5 * log((1.0 + bt) / max(1.0 - bt, 1e-4)) * (toe_scale / slope);
    }

    let straight_match = (1.0 - toe) / slope - toe_match;
    let shoulder_match = shoulder / slope - straight_match;

    let log_c = log(max(working, vec3<f32>(1e-6))) / log(10.0);
    let straight_c = slope * (log_c + vec3<f32>(straight_match));

    let toe_c = vec3<f32>(-black_clip) + (2.0 * toe_scale) / (vec3<f32>(1.0) + exp((-2.0 * slope / max(toe_scale, 1e-4)) * (log_c - vec3<f32>(toe_match))));
    let sh_c = vec3<f32>(1.0 + white_clip) - (2.0 * shoulder_scale) / (vec3<f32>(1.0) + exp((2.0 * slope / max(shoulder_scale, 1e-4)) * (log_c - vec3<f32>(shoulder_match))));

    let toe_sel = select(straight_c, toe_c, log_c < vec3<f32>(toe_match));
    let sh_sel = select(straight_c, sh_c, log_c > vec3<f32>(shoulder_match));

    let denom = shoulder_match - toe_match;
    var t = select(
        clamp((log_c - vec3<f32>(toe_match)) / denom, vec3<f32>(0.0), vec3<f32>(1.0)),
        vec3<f32>(0.5),
        abs(denom) < 1e-5
    );
    if (shoulder_match < toe_match) {
        t = vec3<f32>(1.0) - t;
    }
    t = (vec3<f32>(3.0) - 2.0 * t) * t * t;
    var tone_c = mix(toe_sel, sh_sel, t);

    // Post-desaturate (0.93)
    tone_c = mix(vec3<f32>(dot(tone_c, AP1_RGB2Y)), tone_c, 0.93);
    return clamp(tone_c, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Troy Sobotka AgX Tonemapper (Linear sRGB -> Linear sRGB [0, 1])
const AGX_INSET = mat3x3<f32>(
    vec3<f32>(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
    vec3<f32>(0.0784335999999992, 0.878468636469772,  0.0784336),
    vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
);

const AGX_OUTSET = mat3x3<f32>(
    vec3<f32>( 1.19687900512017,   -0.0528968517574562, -0.0529716355144438),
    vec3<f32>(-0.0980208811401368,  1.15190312990417,   -0.0980434501171241),
    vec3<f32>(-0.0990297440797205, -0.0989611768448433,  1.15107367264116)
);

fn srgb_to_linear_channel(s: f32) -> f32 {
    let x = clamp(s, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear_vec3(s: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(s.r),
        srgb_to_linear_channel(s.g),
        srgb_to_linear_channel(s.b)
    );
}

fn linear_to_srgb_channel(l: f32) -> f32 {
    let x = clamp(l, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb_vec3(l: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(l.r),
        linear_to_srgb_channel(l.g),
        linear_to_srgb_channel(l.b)
    );
}

fn sample_ext_lut_32(rgb: vec3<f32>) -> vec3<f32> {
    let uvw = (vec3<f32>(0.5) + clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 31.0) / 32.0;
    return textureSampleLevel(ext_lut_3d, ext_lut_sampler, uvw, 0.0).rgb;
}

fn agx_tonemap_srgb(lin_srgb: vec3<f32>) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = max(AGX_INSET * max(lin_srgb, vec3<f32>(0.0)), vec3<f32>(1e-10));
    v = clamp((log2(v) - vec3<f32>(min_ev)) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = v * v;
    let x4 = x2 * x2;
    let sig = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232;
    let srgb_out = clamp(AGX_OUTSET * clamp(sig, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    // Exact piecewise sRGB EOTF matches final_composite & hardware sRGB targets
    return srgb_to_linear_vec3(srgb_out);
}

// Khronos PBR Neutral Tonemapper (Linear sRGB -> Linear sRGB [0, 1])
fn pbr_neutral_tonemap_srgb(lin_srgb: vec3<f32>) -> vec3<f32> {
    let start_comp = 0.80 - 0.04;
    let desat = 0.15;
    let x_min = min(lin_srgb.r, min(lin_srgb.g, lin_srgb.b));
    let offset = select(0.04, x_min - 6.25 * x_min * x_min, x_min < 0.08);
    var c = max(lin_srgb - vec3<f32>(offset), vec3<f32>(0.0));
    let peak = max(c.r, max(c.g, c.b));
    if (peak < start_comp) {
        return c;
    }
    let d = 1.0 - start_comp;
    let new_peak = 1.0 - d * d / (peak + d - start_comp);
    c = c * (new_peak / max(peak, 1e-5));
    let g = 1.0 - 1.0 / (desat * (peak - new_peak) + 1.0);
    return clamp(mix(c, vec3<f32>(new_peak), g), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_combine_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= vec3<u32>(32u))) {
        return;
    }
    let uvw = vec3<f32>(gid) / 31.0;
    let lin_in = log_to_lin_lut(uvw);

    // 1. White balance without premature sRGB negative clipping
    let wb_srgb = white_balance_srgb_unclamped(lin_in, lut_u.film_b.y, lut_u.film_b.z);

    // 2. Working color space selection (Linear sRGB or ACEScg AP1) with matched forward/inverse transforms
    var graded_srgb: vec3<f32>;
    var graded_ap1: vec3<f32>;
    if (lut_u.flags.x == 1u) {
        let in_ap1 = max(SRGB_TO_AP1 * wb_srgb, vec3<f32>(0.0));
        graded_ap1 = color_correct_all(in_ap1, AP1_RGB2Y);
        graded_srgb = max(AP1_TO_SRGB * graded_ap1, vec3<f32>(0.0));
    } else {
        graded_srgb = color_correct_all(max(wb_srgb, vec3<f32>(0.0)), SRGB_RGB2Y);
        graded_ap1 = max(SRGB_TO_AP1 * graded_srgb, vec3<f32>(0.0));
    }

    // 2B. Optional pre-tonemap working-space external .cube 3D LUT (flags.z == 2u)
    let ext_mode = lut_u.flags.z;
    let ext_intensity = clamp(lut_u.film_b.w, 0.0, 1.0);
    if (ext_mode == 2u && ext_intensity > 1e-4) {
        let sampled_lin = sample_ext_lut_32(graded_srgb);
        graded_srgb = max(mix(graded_srgb, sampled_lin, ext_intensity), vec3<f32>(0.0));
        graded_ap1 = max(SRGB_TO_AP1 * graded_srgb, vec3<f32>(0.0));
    }

    // 3. Selected Tonemapper -> Linear sRGB (Rgba16Float LUT preserves HDR for None)
    var out_lin_srgb: vec3<f32>;
    switch (lut_u.flags.y) {
        case 0u: {
            let tm_ap1 = ue5_aces_film_tonemap_ap1(graded_ap1);
            out_lin_srgb = clamp(AP1_TO_SRGB * tm_ap1, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        case 1u: {
            out_lin_srgb = agx_tonemap_srgb(graded_srgb);
        }
        case 2u: {
            out_lin_srgb = pbr_neutral_tonemap_srgb(graded_srgb);
        }
        default: {
            out_lin_srgb = max(graded_srgb, vec3<f32>(0.0));
        }
    }

    // 4. Optional post-tonemap display-referred sRGB external .cube 3D LUT (flags.z == 1u)
    if (ext_mode == 1u && ext_intensity > 1e-4) {
        let srgb = linear_to_srgb_vec3(out_lin_srgb);
        let sampled_srgb = sample_ext_lut_32(srgb);
        let mixed_srgb = clamp(mix(srgb, sampled_srgb, ext_intensity), vec3<f32>(0.0), vec3<f32>(1.0));
        out_lin_srgb = srgb_to_linear_vec3(mixed_srgb);
    }

    textureStore(lut_3d_dst, vec3<i32>(gid), vec4<f32>(out_lin_srgb, 1.0));
}
