// Prepended with `common/pbr_brdf.wgsl`.
// Virtual-Resolution Pixel Stylization Pass -> `stylized_virtual` (Rgba16Float).
// SceneHDR * EV100 -> 32^3 3D Grading/Tonemap LUT -> Ordered Dither
// + Ink-Studio 4-Step Ramp / OKLab Palette Quantization + Crisp 1px Outlines (outputs SDR linear).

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
    header: vec4<u32>, // x = color_count (<=254), y = bypass, z = use_color_ramps
    rgb_linear: array<vec4<f32>, 256>,
    oklab: array<vec4<f32>, 256>,
    ramps: array<vec4<u32>, 8>,
};

struct FinalCompositeUniform {
    params_a: vec4<f32>,
    params_b: vec4<f32>,
    dims: vec4<f32>,
    flags: vec4<u32>, // x = pipeline_mode (0=StylizedHdrToPixel, 1=PainterlyImpasto, 2=GlyphAscii, 3=None)
    ca_params: vec4<f32>,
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
@group(0) @binding(15) var bloom_tex: texture_2d<f32>;
@group(0) @binding(16) var palette_shortlist_lut: texture_3d<u32>;
@group(0) @binding(17) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(18) var edge_vote_color: texture_2d<f32>;
@group(0) @binding(19) var edge_vote_meta: texture_2d<u32>;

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

fn oklab_to_linear(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    return max(vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    ), vec3<f32>(0.0));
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

fn bayer2x2(p: vec2<i32>) -> f32 {
    let x = u32(p.x) & 1u;
    let y = u32(p.y) & 1u;
    let idx = y * 2u + x;
    let m = array<f32, 4>(0.0, 2.0, 3.0, 1.0);
    return (m[idx] + 0.5) / 4.0 - 0.5;
}

fn srgb_u6_to_lin(u: u32) -> f32 {
    let s = f32(u & 0x3Fu) / 63.0;
    return select(pow((s + 0.055) / 1.055, 2.4), s / 12.92, s <= 0.04045);
}

fn decode_lit_edge_color(pix_meta: u32) -> vec3<f32> {
    let rgb666 = (pix_meta >> 14u) & 0x3FFFFu;
    return vec3<f32>(
        srgb_u6_to_lin(rgb666),
        srgb_u6_to_lin(rgb666 >> 6u),
        srgb_u6_to_lin(rgb666 >> 12u)
    );
}

fn sample_mat_dither(px: vec2<i32>, rule: u32, fallback_mode: u32) -> f32 {
    switch (rule) {
        case 1u: { return 0.0; }
        case 2u: { return bayer2x2(px); }
        case 3u: { return bayer4x4(px); }
        case 4u: {
            let bn = textureLoad(blue_noise_tex, vec2<i32>(px.x & 63, px.y & 63), 0).r;
            return bn - 0.5;
        }
        default: { return sample_dither(px, fallback_mode); }
    }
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

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308);
}

fn linear_to_srgb_exact(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(c.r),
        linear_to_srgb_ch(c.g),
        linear_to_srgb_ch(c.b)
    );
}

fn match_palette_shortlist(linear_rgb: vec3<f32>, dither_val: f32, dither_strength: f32) -> vec3<f32> {
    let lin = max(linear_rgb, vec3<f32>(0.0));
    let srgb = linear_to_srgb_exact(lin);
    let cell = vec3<i32>(clamp(floor(srgb * 32.0), vec3<f32>(0.0), vec3<f32>(31.0)));
    let sl = textureLoad(palette_shortlist_lut, cell, 0);

    // Single-owner interior cell fast path: zero OKLab conversion or distance math.
    if (sl.y == 255u) {
        return palette.rgb_linear[sl.x].rgb;
    }

    let lab = linear_to_oklab(lin);
    var best0_idx = sl.x;
    var best0_d2 = 1e9;
    var best1_idx = sl.x;
    var best1_d2 = 1e9;

    if (sl.w == 254u) {
        // Rare >4 Voronoi candidate overflow cell -> exact full-palette scan (100% bit-exact)
        let count = palette.header.x;
        for (var i = 0u; i < count; i = i + 1u) {
            let diff = lab - palette.oklab[i].xyz;
            let d2 = dot(diff, diff);
            if (d2 < best0_d2) {
                best1_d2 = best0_d2;
                best1_idx = best0_idx;
                best0_d2 = d2;
                best0_idx = i;
            } else if (d2 < best1_d2) {
                best1_d2 = d2;
                best1_idx = i;
            }
        }
    } else {
        // Exact O(1) scan over the 2..4 mathematically reachable Voronoi candidates
        let cands = array<u32, 4>(sl.x, sl.y, sl.z, sl.w);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let idx = cands[k];
            if (idx >= 254u) {
                break;
            }
            let diff = lab - palette.oklab[idx].xyz;
            let d2 = dot(diff, diff);
            if (d2 < best0_d2) {
                best1_d2 = best0_d2;
                best1_idx = best0_idx;
                best0_d2 = d2;
                best0_idx = idx;
            } else if (d2 < best1_d2) {
                best1_d2 = d2;
                best1_idx = idx;
            }
        }
    }

    // Exact OKLab Top-2 Candidate-Pair Projection Ordered Dithering:
    // Because `best0_idx` is closest, projection `t` onto `(c1 - c0)` lies in `[0, 0.5]`.
    // At Voronoi midpoint `t = 0.5` -> exact 50/50 mix; at exact swatch `t = 0` -> 0% dither.
    if (dither_strength > 1e-4 && best1_idx != best0_idx) {
        let c0 = palette.oklab[best0_idx].xyz;
        let c1 = palette.oklab[best1_idx].xyz;
        let seg = c1 - c0;
        let seg_len2 = dot(seg, seg);
        if (seg_len2 > 1e-6) {
            let t = clamp(dot(lab - c0, seg) / seg_len2, 0.0, 0.5);
            let t_band = 0.5 - (0.5 - t) / max(dither_strength, 1e-4);
            let u = clamp(dither_val + 0.5, 0.0, 0.9999);
            let chosen = select(best0_idx, best1_idx, t_band > u);
            return palette.rgb_linear[chosen].rgb;
        }
    }
    return palette.rgb_linear[best0_idx].rgb;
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
    my_inst: u32,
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
        let n_inst = textureLoad(gbuf_instance, np, 0).r;
        let n_depth = textureLoad(gbuf_depth, np, 0).r;
        let closer_neighbor = n_depth + 0.02 < my_depth;
        if ((n_mk.y != my_kind || (my_inst != 0u && n_inst != my_inst)) && closer_neighbor) {
            return true;
        }
        if ((my_depth - n_depth) > outline_depth_thresh * max(min(my_depth, n_depth) * 0.25, 0.5)) {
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
    let sdims = vec2<i32>(textureDimensions(scene_hdr));
    let spx = clamp(vec2<i32>(floor(in.uv * vec2<f32>(sdims))), vec2<i32>(0), sdims - vec2<i32>(1));

    let exp_mult = max(exposure_state[0].x, 1e-4);
    let scene_sample = textureLoad(scene_hdr, spx, 0);
    var hdr_exposed = max(scene_sample.rgb * exp_mult, vec3<f32>(0.0));
    if (comp_u.flags.x == 3u) {
        // StylizationPipelineMode::None -> pure exposed HDR pass-through (bloom + 32^3 LUT in final_composite)
        return vec4<f32>(hdr_exposed, 1.0);
    }
    if (comp_u.flags.z != 0u && comp_u.flags.y == 0u && comp_u.params_a.x > 1e-4) {
        let bloom_uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
        let bloom_hdr = textureSampleLevel(bloom_tex, linear_sampler, bloom_uv, 0.0).rgb * comp_u.params_a.x;
        hdr_exposed = hdr_exposed + max(bloom_hdr, vec3<f32>(0.0));
    }
    let alb_a = textureLoad(gbuf_albedo, px, 0);
    let ev_meta = textureLoad(edge_vote_meta, px, 0).r;
    let ev_active = (ev_meta & 1u) != 0u;
    let ev_fg_votes = (ev_meta >> 1u) & 7u;
    let ev_mode = (ev_meta >> 5u) & 3u;
    // M4 Pixel-Art discrete majority vote: require >=2/4 sub-pixel votes on visible edges to prevent 1-SPP speck pop!
    var is_fg = alb_a.a >= 0.08;
    if (ev_active && ev_mode == 1u) {
        is_fg = ev_fg_votes >= 2u;
    }
    let has_pix_vol = (!is_fg) && (scene_sample.a >= 0.06);

    let outline_on = style.post_params.z > 0.5;
    let outline_depth_thresh = style.post_params.w;
    let outline_norm_thresh = style.outline_color_norm.w;
    let dither_mode = u32(style.post_params.x);
    let dither_strength = style.post_params.y;
    let dither_val = sample_dither(px, dither_mode);

    let mat_len = arrayLength(&materials);

    // Background pixel: crisp 1px outer silhouette if touching foreground (supports LitSideWarm/AllWarm!)
    if (!is_fg) {
        if (outline_on && scene_sample.a < 0.35) {
            for (var i = 0; i < 4; i = i + 1) {
                let np = clamp(px + CARDINAL_OFFSETS[i], vec2<i32>(0), dims - vec2<i32>(1));
                let n_ev = textureLoad(edge_vote_meta, np, 0).r;
                let n_ev_mode = (n_ev >> 5u) & 3u;
                let n_fg_solid = select(
                    textureLoad(gbuf_albedo, np, 0).a >= 0.20,
                    ((n_ev >> 1u) & 7u) >= 2u,
                    (n_ev & 1u) != 0u && n_ev_mode == 1u
                );
                if (n_fg_solid) {
                    var edge_col = style.outline_color_norm.rgb;
                    let n_mk = textureLoad(gbuf_mat_kind, np, 0).xy;
                    let n_mid = select(0u, n_mk.x, n_mk.x < mat_len);
                    var n_mat = materials[n_mid];
                    if (n_mk.x == MAT_ID_NEUTRAL_SURFACE) {
                        n_mat = neutral_default_material();
                    }
                    let n_sm = (n_mat.packed_ext.x >> 24u) & 0xFu;
                    let n_meta = select(0u, n_mat.packed_ext.w, n_sm != 6u);
                    let n_lem = (n_meta >> 8u) & 0x3u;
                    if (n_lem == 2u) {
                        edge_col = decode_lit_edge_color(n_meta);
                    } else if (n_lem == 1u) {
                        let nn = decode_octahedral_normal(textureLoad(gbuf_normal, np, 0).xy);
                        if (dot(nn, style.sun_relight.xyz) > 0.05) {
                            edge_col = decode_lit_edge_color(n_meta);
                        }
                    }
                    // Smooth mode (`ev_mode == 2`): anti-alias outer silhouette ink using 4x sub-pixel coverage!
                    if (ev_active && ev_mode == 2u) {
                        let sdr_bg_aa = sample_color_lut_3d(hdr_exposed);
                        let n_cov = max(textureLoad(edge_vote_color, np, 0).a, f32((n_ev >> 1u) & 7u) * 0.25);
                        let aa_w = clamp(n_cov, 0.25, 1.0);
                        return vec4<f32>(mix(sdr_bg_aa, edge_col, aa_w), 1.0);
                    }
                    return vec4<f32>(edge_col, 1.0);
                }
            }
        }
        let sdr_bg = sample_color_lut_3d(hdr_exposed);
        // Smooth mode (`ev_mode == 2`): recover partial sub-pixel silhouette splat coverage over background,
        // sampling the nearest shaded foreground neighbor's HDR lighting so shadows & GI match seamlessly!
        if (ev_active && ev_mode == 2u && ev_fg_votes > 0u) {
            let ev_col = textureLoad(edge_vote_color, px, 0);
            var fg_hdr = ev_col.rgb;
            var best_d = 1e9;
            for (var i = 0; i < 4; i = i + 1) {
                let np = clamp(px + CARDINAL_OFFSETS[i], vec2<i32>(0), dims - vec2<i32>(1));
                let n_alb = textureLoad(gbuf_albedo, np, 0);
                if (n_alb.a >= 0.08) {
                    let n_d = textureLoad(gbuf_depth, np, 0).r;
                    if (n_d < best_d) {
                        best_d = n_d;
                        let n_hdr = textureLoad(scene_hdr, np, 0).rgb;
                        let lum_ratio = clamp(
                            dot(ev_col.rgb, vec3<f32>(0.2126, 0.7152, 0.0722))
                                / max(dot(n_alb.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.04),
                            0.5,
                            1.5
                        );
                        fg_hdr = n_hdr * lum_ratio;
                    }
                }
            }
            let fg_sdr = sample_color_lut_3d(max(fg_hdr * exp_mult, vec3<f32>(0.0)));
            let aa_cov = clamp(ev_col.a, 0.0, 1.0);
            return vec4<f32>(mix(sdr_bg, fg_sdr, aa_cov), 1.0);
        }
        if (has_pix_vol) {
            if (palette.header.y != 0u) {
                return vec4<f32>(max(sdr_bg + vec3<f32>(dither_val * dither_strength * 0.04), vec3<f32>(0.0)), 1.0);
            }
            return vec4<f32>(match_palette_shortlist(sdr_bg, dither_val, dither_strength), 1.0);
        }
        return vec4<f32>(sdr_bg, 1.0);
    }

    let mat_kind = textureLoad(gbuf_mat_kind, px, 0).xy;
    let my_inst = textureLoad(gbuf_instance, px, 0).r;

    // ─── StylizedHdrToPixel (32^3 LUT -> Dither + Ramp/OKLab + 1px Outlines) ──
    var sdr_lit = sample_color_lut_3d(hdr_exposed);
    // If M4 Pixel-Art majority vote promoted a 1-SPP background pixel to foreground (ev_fg_votes >= 2),
    // borrow shaded HDR lighting from the nearest foreground cardinal neighbor (fallback to voted albedo).
    if (ev_active && ev_mode == 1u && alb_a.a < 0.08 && ev_fg_votes >= 2u) {
        let ev_col = textureLoad(edge_vote_color, px, 0);
        var promoted_hdr = ev_col.rgb;
        var best_d = 1e9;
        for (var i = 0; i < 4; i = i + 1) {
            let np = clamp(px + CARDINAL_OFFSETS[i], vec2<i32>(0), dims - vec2<i32>(1));
            let n_alb = textureLoad(gbuf_albedo, np, 0);
            if (n_alb.a >= 0.08) {
                let n_d = textureLoad(gbuf_depth, np, 0).r;
                if (n_d < best_d) {
                    best_d = n_d;
                    promoted_hdr = textureLoad(scene_hdr, np, 0).rgb;
                }
            }
        }
        sdr_lit = sample_color_lut_3d(max(promoted_hdr * exp_mult, vec3<f32>(0.0)));
    }
    let pbr_u = textureLoad(gbuf_pbr, px, 0);
    let ramp_id = (pbr_u.a >> 4u) & 0xFu;

    let mat_id = select(0u, mat_kind.x, mat_kind.x < mat_len);
    var mat = materials[mat_id];
    if (mat_kind.x == MAT_ID_NEUTRAL_SURFACE) {
        mat = neutral_default_material();
    }
    let mat_pal_mode = unpack_material_palette_mode(mat);
    let shading_model = (mat.packed_ext.x >> 24u) & 0xFu;
    let pix_meta = select(0u, mat.packed_ext.w, shading_model != 6u);
    let mat_dither_rule = pix_meta & 0x7u;
    let mat_shade_steps = (pix_meta >> 3u) & 0x1Fu;
    let mat_lit_edge_mode = (pix_meta >> 8u) & 0x3u;
    let mat_edge_dither_fade = f32((pix_meta >> 10u) & 0xFu) / 15.0;
    let eff_dither = sample_mat_dither(px, mat_dither_rule, dither_mode);
    let eff_dither_strength = select(dither_strength, 0.0, mat_dither_rule == 1u);

    // Optional outer-rim Bayer dither fade into background
    if (mat_edge_dither_fade > 0.01) {
        var touches_bg = false;
        for (var i = 0; i < 4; i = i + 1) {
            let np = clamp(px + CARDINAL_OFFSETS[i], vec2<i32>(0), dims - vec2<i32>(1));
            if (textureLoad(gbuf_albedo, np, 0).a < 0.08) {
                touches_bg = true;
                break;
            }
        }
        if (touches_bg && (bayer4x4(px) + 0.5) < mat_edge_dither_fade * 0.85) {
            let bg_sdr = sample_color_lut_3d(max(style.bg_ambient.rgb, vec3<f32>(0.0)));
            return vec4<f32>(bg_sdr, 1.0);
        }
    }

    if (mat_shade_steps >= 2u) {
        var lab = linear_to_oklab(max(sdr_lit, vec3<f32>(0.0)));
        if (lab.x > 1e-4) {
            let steps_f = f32(mat_shade_steps);
            let shifted = clamp(lab.x + eff_dither * eff_dither_strength * 0.25, 0.0, 0.9999);
            let quant = floor(shifted * steps_f) / max(steps_f - 1.0, 1.0);
            let scale_c = quant / max(lab.x, 1e-4);
            lab.x = quant;
            lab.y = lab.y * clamp(scale_c, 0.35, 1.35);
            lab.z = lab.z * clamp(scale_c, 0.35, 1.35);
            sdr_lit = min(oklab_to_linear(lab), vec3<f32>(1.0));
        }
    }

    var resolved: vec3<f32>;
    let is_clay = style.counts_debug.z == 17u;
    let force_true_color = is_clay || (mat_pal_mode == 3u) || (mat_pal_mode == 0u && palette.header.y != 0u);
    let use_ramp = (!is_clay)
        && ((mat_pal_mode == 1u && ramp_id > 0u)
            || (mat_pal_mode == 0u && palette.header.y == 0u && palette.header.z != 0u && ramp_id > 0u));

    if (force_true_color) {
        resolved = max(sdr_lit + vec3<f32>(eff_dither * eff_dither_strength * 0.04), vec3<f32>(0.0));
    } else if (use_ramp) {
        let lit_lum = clamp(dot(sdr_lit, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 0.999);
        let shade = clamp(pow(lit_lum, 0.55), 0.0, 0.999);
        resolved = ramp_color_lookup(ramp_id, shade, eff_dither, eff_dither_strength);
    } else {
        resolved = match_palette_shortlist(sdr_lit, eff_dither, eff_dither_strength);
    }

    // Smooth mode (`ev_mode == 2`): ONLY blend genuine outer foreground-vs-sky silhouette pixels
    // (those actually bordering a background neighbor!) using the real neighboring sky HDR radiance!
    if (ev_active && ev_mode == 2u && ev_fg_votes < 4u && ev_fg_votes > 0u) {
        var has_bg_nb = false;
        var bg_hdr_sum = vec3<f32>(0.0);
        var bg_nb_cnt = 0.0;
        for (var i = 0; i < 4; i = i + 1) {
            let np = clamp(px + CARDINAL_OFFSETS[i], vec2<i32>(0), dims - vec2<i32>(1));
            if (textureLoad(gbuf_albedo, np, 0).a < 0.08) {
                has_bg_nb = true;
                bg_hdr_sum = bg_hdr_sum + textureLoad(scene_hdr, np, 0).rgb;
                bg_nb_cnt = bg_nb_cnt + 1.0;
            }
        }
        if (has_bg_nb) {
            let ev_cov = clamp(textureLoad(edge_vote_color, px, 0).a, 0.0, 1.0);
            let bg_sdr = sample_color_lut_3d(max((bg_hdr_sum / max(bg_nb_cnt, 1.0)) * exp_mult, vec3<f32>(0.0)));
            resolved = mix(bg_sdr, resolved, ev_cov);
        }
    }

    if (outline_on && is_internal_outline_pixel(px, dims, mat_kind.y, my_inst, outline_depth_thresh, outline_norm_thresh)) {
        var ink_col = style.outline_color_norm.rgb;
        if (mat_lit_edge_mode == 2u) {
            ink_col = decode_lit_edge_color(pix_meta);
        } else if (mat_lit_edge_mode == 1u && dot(decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy), style.sun_relight.xyz) > 0.05) {
            ink_col = decode_lit_edge_color(pix_meta);
        } else {
            let tinted_ink = mix(style.outline_color_norm.rgb, resolved * 0.25, 0.25);
            ink_col = select(match_palette_shortlist(tinted_ink, 0.0, 0.0), tinted_ink, force_true_color);
        }
        if (ev_active && ev_mode == 2u) {
            let edge_w = select(0.55, 0.90, (ev_meta & (1u << 4u)) != 0u);
            resolved = mix(resolved, ink_col, edge_w);
        } else {
            resolved = ink_col;
        }
    }

    return vec4<f32>(resolved, 1.0);
}
