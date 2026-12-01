// Prepended with `common/pbr_brdf.wgsl`.
// Virtual-Resolution 2-Mode Pixel Stylization Pass -> `stylized_virtual` (Rgba16Float).
// - Mode 0 (`StylizedHdrToPixel`): SceneHDR * EV100 -> 32^3 3D Grading/Tonemap LUT -> Ordered Dither
//   + Ink-Studio 4-Step Ramp / OKLab Palette Quantization + Crisp 1px Outlines (outputs SDR linear).
// - Mode 1 (`Hd2dPbr`): SceneHDR * EV100 + Optional Crisp 1px Outlines -> preserves FULL HDR range
//   for Output-Res FullRes Bloom + 32^3 ACES/AgX LUT in `final_composite.wgsl`!

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,        // x = dither_mode, y = dither_strength, z = outline_enabled, w = outline_depth_thresh
    outline_color_norm: vec4<f32>, // xyz = outline_color_linear, w = outline_normal_thresh
    counts_debug: vec4<u32>,       // z = debug_mode
    sun_color: vec4<f32>,
};

struct PaletteUniform {
    header: vec4<u32>, // x = color_count, y = bypass, z = use_color_ramps
    rgb_linear: array<vec4<f32>, 64>,
    oklab: array<vec4<f32>, 64>,
    ramps: array<vec4<u32>, 8>,
};

struct FinalCompositeUniform {
    params_a: vec4<f32>,
    params_b: vec4<f32>,
    dims: vec4<f32>,
    flags: vec4<u32>, // x = pipeline_mode (0=StylizedHdrToPixel, 1=Hd2dPbr)
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> palette: PaletteUniform;
@group(0) @binding(3) var<uniform> comp_u: FinalCompositeUniform;
@group(0) @binding(4) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(5) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(6) var scene_hdr: texture_2d<f32>;
@group(0) @binding(7) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(8) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(9) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(10) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(11) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(12) var blue_noise_tex: texture_2d<f32>;
@group(0) @binding(13) var color_lut_3d: texture_3d<f32>;
@group(0) @binding(14) var linear_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

const LUT_LOG_GREY: f32 = 444.0 / 1023.0;
const LUT_STOPS: f32 = 14.0;
const LUT_LIN_MIN: f32 = 0.002667978;

const BAYER_4X4 = array<f32, 16>(
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0
);

const CARDINAL_OFFSETS = array<vec2<i32>, 4>(
    vec2<i32>( 1,  0),
    vec2<i32>(-1,  0),
    vec2<i32>( 0,  1),
    vec2<i32>( 0, -1)
);

fn sample_color_lut_3d(lin_hdr: vec3<f32>) -> vec3<f32> {
    let v = (max(lin_hdr, vec3<f32>(0.0)) + vec3<f32>(LUT_LIN_MIN)) / 0.18;
    let log_c = clamp(log2(max(v, vec3<f32>(1e-6))) / LUT_STOPS + vec3<f32>(LUT_LOG_GREY), vec3<f32>(0.0), vec3<f32>(1.0));
    let uvw = (log_c * 31.0 + vec3<f32>(0.5)) / 32.0;
    return textureSampleLevel(color_lut_3d, linear_sampler, uvw, 0.0).rgb;
}

fn cbrt_pos(x: f32) -> f32 {
    return pow(max(x, 0.0), 0.33333334);
}

fn linear_to_oklab(c: vec3<f32>) -> vec3<f32> {
    let l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
    let m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
    let s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;

    let l_ = cbrt_pos(l);
    let m_ = cbrt_pos(m);
    let s_ = cbrt_pos(s);

    return vec3<f32>(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    );
}

fn bayer4x4(p: vec2<i32>) -> f32 {
    let x = u32(p.x) & 3u;
    let y = u32(p.y) & 3u;
    return (BAYER_4X4[y * 4u + x] + 0.5) / 16.0 - 0.5;
}

fn bayer8x8(p: vec2<i32>) -> f32 {
    let x = u32(p.x) & 7u;
    let y = u32(p.y) & 7u;
    let x2 = x >> 1u;
    let y2 = y >> 1u;
    let sub = ((y & 1u) << 1u) | (x & 1u);
    let sub_val = select(select(0.0, 2.0, sub == 1u), select(3.0, 1.0, sub == 3u), sub >= 2u);
    let b4 = (bayer4x4(vec2<i32>(i32(x2), i32(y2))) + 0.5) * 16.0 - 0.5;
    let v = b4 * 4.0 + sub_val;
    return (v + 0.5) / 64.0 - 0.5;
}

fn sample_dither(px: vec2<i32>, mode: u32) -> f32 {
    switch (mode) {
        case 1u: { return bayer4x4(px); }
        case 2u: { return bayer8x8(px); }
        case 3u: { return select(-0.35, 0.35, ((px.x + px.y) & 1) == 0); }
        case 4u: { return select(-0.35, 0.35, ((px.x - px.y) & 3) < 2); }
        case 5u: {
            let bn = textureLoad(blue_noise_tex, vec2<i32>(px.x & 63, px.y & 63), 0).r;
            return bn - 0.5;
        }
        default: { return 0.0; }
    }
}

fn match_palette_oklab(linear_rgb: vec3<f32>, dither_l: f32) -> vec3<f32> {
    var lab = linear_to_oklab(max(linear_rgb, vec3<f32>(0.0)));
    lab.x = clamp(lab.x + dither_l, 0.0, 1.0);

    let count = palette.header.x;
    var best_idx = 0u;
    var best_dist = 1e9;
    for (var i = 0u; i < count; i = i + 1u) {
        let diff = lab - palette.oklab[i].xyz;
        let d = dot(diff, diff);
        if (d < best_dist) {
            best_dist = d;
            best_idx = i;
        }
    }
    return palette.rgb_linear[best_idx].rgb;
}

fn ramp_color_lookup(ramp_id: u32, shade: f32, dither: f32, dither_strength: f32) -> vec3<f32> {
    let r_idx = clamp(ramp_id, 0u, 7u);
    let stepped = clamp(shade + dither * dither_strength * 0.36, 0.0, 0.999);
    let s = u32(floor(stepped * 4.0));
    let ramp = palette.ramps[r_idx];
    var swatch_idx = ramp.x;
    if (s == 1u) { swatch_idx = ramp.y; }
    else if (s == 2u) { swatch_idx = ramp.z; }
    else if (s >= 3u) { swatch_idx = ramp.w; }
    return palette.rgb_linear[swatch_idx].rgb;
}

fn is_internal_outline_pixel(
    px: vec2<i32>,
    dims: vec2<i32>,
    my_kind: u32,
    outline_depth_thresh: f32,
    outline_norm_thresh: f32
) -> bool {
    let my_depth = textureLoad(gbuf_depth, px, 0).r;
    let n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
    for (var i = 0; i < 4; i = i + 1) {
        let np = clamp(px + CARDINAL_OFFSETS[i], vec2<i32>(0), dims - vec2<i32>(1));
        if (textureLoad(gbuf_albedo, np, 0).a < 0.08) {
            continue;
        }
        let n_mk = textureLoad(gbuf_mat_kind, np, 0).xy;
        let n_depth = textureLoad(gbuf_depth, np, 0).r;
        let closer_neighbor = n_depth + 0.02 < my_depth;
        if (n_mk.y != my_kind && closer_neighbor) {
            return true;
        }
        if ((my_depth - n_depth) > outline_depth_thresh) {
            return true;
        }
        if (outline_norm_thresh > -0.95) {
            let nn = decode_octahedral_normal(textureLoad(gbuf_normal, np, 0).xy);
            if (dot(n, nn) < outline_norm_thresh && closer_neighbor) {
                return true;
            }
        }
    }
    return false;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(gbuf_albedo));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));

    let exp_mult = max(exposure_state[0].x, 1e-4);
    let scene_sample = textureLoad(scene_hdr, px, 0);
    let hdr_exposed = max(scene_sample.rgb * exp_mult, vec3<f32>(0.0));
    let alb_a = textureLoad(gbuf_albedo, px, 0);
    let is_fg = alb_a.a >= 0.08;
    let has_pix_vol = (!is_fg) && (scene_sample.a >= 0.06);

    let is_hd2d = comp_u.flags.x == 1u;
    let outline_on = style.post_params.z > 0.5;
    let outline_depth_thresh = style.post_params.w;
    let outline_norm_thresh = style.outline_color_norm.w;
    let dither_mode = u32(style.post_params.x);
    let dither_strength = style.post_params.y;
    let dither_val = sample_dither(px, dither_mode);

    // Background pixel: crisp 1px outer silhouette if touching foreground (unless occluded by dense pixelized volume)
    if (!is_fg) {
        if (outline_on && scene_sample.a < 0.35) {
            for (var i = 0; i < 4; i = i + 1) {
                let np = clamp(px + CARDINAL_OFFSETS[i], vec2<i32>(0), dims - vec2<i32>(1));
                if (textureLoad(gbuf_albedo, np, 0).a >= 0.20) {
                    return vec4<f32>(style.outline_color_norm.rgb, 1.0);
                }
            }
        }
        if (is_hd2d) {
            return vec4<f32>(hdr_exposed, 1.0);
        }
        let sdr_bg = sample_color_lut_3d(hdr_exposed);
        if (has_pix_vol) {
            if (palette.header.y != 0u) {
                return vec4<f32>(max(sdr_bg + vec3<f32>(dither_val * dither_strength * 0.04), vec3<f32>(0.0)), 1.0);
            }
            return vec4<f32>(match_palette_oklab(sdr_bg, dither_val * dither_strength * 0.13), 1.0);
        }
        return vec4<f32>(sdr_bg, 1.0);
    }

    let mat_kind = textureLoad(gbuf_mat_kind, px, 0).xy;

    // ─── Mode 1: Hd2dPbr (Full HDR preserved for Output-Res Bloom + 32^3 ACES/AgX LUT!) ──
    if (is_hd2d) {
        var hdr_out = hdr_exposed;
        if (dither_strength > 0.001 && dither_mode != 0u) {
            hdr_out = max(hdr_out + vec3<f32>(dither_val * dither_strength * 0.025), vec3<f32>(0.0));
        }
        if (outline_on && is_internal_outline_pixel(px, dims, mat_kind.y, outline_depth_thresh, outline_norm_thresh)) {
            hdr_out = mix(style.outline_color_norm.rgb, hdr_out * 0.25, 0.25);
        }
        return vec4<f32>(hdr_out, 1.0);
    }

    // ─── Mode 0: StylizedHdrToPixel (32^3 LUT -> Dither + Ramp/OKLab + 1px Outlines) ──
    let sdr_lit = sample_color_lut_3d(hdr_exposed);
    let pbr_u = textureLoad(gbuf_pbr, px, 0);
    let ramp_id = (pbr_u.a >> 4u) & 0xFu;

    let mat_len = arrayLength(&materials);
    let mat_id = select(0u, mat_kind.x, mat_kind.x < mat_len);
    let mat = materials[mat_id];
    let mat_pal_mode = unpack_material_palette_mode(mat);

    var resolved: vec3<f32>;
    let force_true_color = (mat_pal_mode == 3u) || (mat_pal_mode == 0u && palette.header.y != 0u);
    let use_ramp = (mat_pal_mode == 1u && ramp_id > 0u)
        || (mat_pal_mode == 0u && palette.header.y == 0u && palette.header.z != 0u && ramp_id > 0u);

    if (force_true_color) {
        resolved = max(sdr_lit + vec3<f32>(dither_val * dither_strength * 0.04), vec3<f32>(0.0));
    } else if (use_ramp) {
        let lit_lum = clamp(dot(sdr_lit, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 0.999);
        let shade = clamp(pow(lit_lum, 0.55), 0.0, 0.999);
        resolved = ramp_color_lookup(ramp_id, shade, dither_val, dither_strength);
    } else {
        resolved = match_palette_oklab(sdr_lit, dither_val * dither_strength * 0.13);
    }

    if (outline_on && is_internal_outline_pixel(px, dims, mat_kind.y, outline_depth_thresh, outline_norm_thresh)) {
        let tinted_ink = mix(style.outline_color_norm.rgb, resolved * 0.25, 0.25);
        resolved = select(match_palette_oklab(tinted_ink, 0.0), tinted_ink, force_true_color);
    }

    return vec4<f32>(resolved, 1.0);
}
