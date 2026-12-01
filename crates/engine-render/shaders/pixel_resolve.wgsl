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
    sun_relight: vec4<f32>,        // xyz = sun_dir, w = relight_strength
    bg_ambient: vec4<f32>,         // xyz = bg_linear, w = ambient_strength
    post_params: vec4<f32>,        // x = dither_mode, y = dither_strength, z = outline_enabled, w = outline_depth_thresh
    outline_color_norm: vec4<f32>, // xyz = outline_color_linear, w = outline_normal_thresh
    counts_debug: vec4<u32>,       // z = debug_mode
    sun_color: vec4<f32>,          // xyz = sun tint linear rgb
};

struct PaletteUniform {
    header: vec4<u32>, // x = color_count, y = bypass, z = use_color_ramps
    rgb_linear: array<vec4<f32>, 64>,
    oklab: array<vec4<f32>, 64>,
    ramps: array<vec4<u32>, 8>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> palette: PaletteUniform;
@group(0) @binding(3) var rt_color: texture_2d<f32>;
@group(0) @binding(4) var rt_normal_kind: texture_2d<f32>;
@group(0) @binding(5) var rt_depth_ramp: texture_2d<f32>;
@group(0) @binding(6) var blue_noise_tex: texture_2d<f32>;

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
    let m = array<f32, 16>(
        0.0,  8.0,  2.0, 10.0,
        12.0, 4.0, 14.0,  6.0,
        3.0, 11.0,  1.0,  9.0,
        15.0, 7.0, 13.0,  5.0
    );
    return (m[y * 4u + x] + 0.5) / 16.0 - 0.5;
}

fn bayer8x8(p: vec2<i32>) -> f32 {
    let x = u32(p.x) & 7u;
    let y = u32(p.y) & 7u;
    // Recursive Bayer 8x8 from 4x4 + 2x2 sub-quadrant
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
        case 3u: {
            // Classic pixel-art Checkerboard
            return select(-0.35, 0.35, ((px.x + px.y) & 1) == 0);
        }
        case 4u: {
            // Diagonal scanline hatch
            return select(-0.35, 0.35, ((px.x - px.y) & 3) < 2);
        }
        case 5u: {
            // 64x64 Blue-Noise LUT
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

fn kind_debug_color(kind: f32) -> vec3<f32> {
    let k = kind * 1.6180339;
    return vec3<f32>(
        fract(sin(k * 12.9898) * 43758.5453),
        fract(sin(k * 78.233) * 43758.5453),
        fract(sin(k * 37.719) * 43758.5453)
    );
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(rt_color));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));

    let col_a = textureLoad(rt_color, px, 0);
    let nk = textureLoad(rt_normal_kind, px, 0);
    let dr = textureLoad(rt_depth_ramp, px, 0);

    let debug_mode = style.counts_debug.z;
    let is_fg = col_a.a >= 0.08;

    // Debug views (1=Raw, 2=Normals, 3=Depth, 4=KindId, 5=MpmVelocity, 6=MpmStress)
    if (debug_mode == 1u || debug_mode == 5u || debug_mode == 6u) {
        let raw = mix(style.bg_ambient.rgb, col_a.rgb, clamp(col_a.a, 0.0, 1.0));
        return vec4<f32>(raw, 1.0);
    }
    if (debug_mode == 2u) {
        if (!is_fg) { return vec4<f32>(0.02, 0.02, 0.04, 1.0); }
        let n = normalize(nk.xyz);
        return vec4<f32>(n * 0.5 + 0.5, 1.0);
    }
    if (debug_mode == 3u) {
        if (!is_fg) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        let d_norm = clamp((dr.x - cam.params.y) / max(cam.params.z - cam.params.y, 1.0), 0.0, 1.0);
        let vis = pow(1.0 - d_norm, 2.2);
        return vec4<f32>(vis * 0.4, vis * 0.85, vis, 1.0);
    }
    if (debug_mode == 4u) {
        if (!is_fg) { return vec4<f32>(0.02, 0.02, 0.03, 1.0); }
        return vec4<f32>(kind_debug_color(nk.w), 1.0);
    }

    let outline_on = style.post_params.z > 0.5;
    let outline_depth_thresh = style.post_params.w;
    let outline_norm_thresh = style.outline_color_norm.w;
    let dither_mode = u32(style.post_params.x);
    let dither_strength = style.post_params.y;
    let dither_val = sample_dither(px, dither_mode);

    // Subtle vertical sky gradient for background
    let bg_grad = style.bg_ambient.rgb * mix(1.18, 0.72, in.uv.y);

    // Background pixel: draw crisp 1px outer silhouette if touching a foreground pixel
    if (!is_fg) {
        if (outline_on) {
            let offsets = array<vec2<i32>, 4>(
                vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1)
            );
            for (var i = 0; i < 4; i = i + 1) {
                let np = clamp(px + offsets[i], vec2<i32>(0), dims - vec2<i32>(1));
                if (textureLoad(rt_color, np, 0).a >= 0.20) {
                    return vec4<f32>(style.outline_color_norm.rgb, 1.0);
                }
            }
        }
        return vec4<f32>(bg_grad, 1.0);
    }

    // Normalize accumulated albedo color
    let albedo = col_a.rgb / max(col_a.a, 0.12);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(nk.xyz), dot(nk.xyz, nk.xyz) > 1e-4);
    let sun_dir = normalize(style.sun_relight.xyz);
    let relight = style.sun_relight.w;
    let ambient = style.bg_ambient.w;

    // Live Sun directional (tinted by DirectionalLightComp::color) + hemisphere ambient illumination
    let ndotl = max(dot(n, sun_dir), 0.0);
    let hemi = mix(0.55, 1.05, n.y * 0.5 + 0.5);
    let lit_factor_rgb = clamp(
        vec3<f32>(ambient * hemi) + style.sun_color.rgb * (ndotl * (0.95 - ambient * 0.35)),
        vec3<f32>(0.08),
        vec3<f32>(1.15)
    );
    let lit_rgb = mix(albedo, albedo * lit_factor_rgb, relight);

    // Palette resolve (Bypass / Ink-Studio Color Ramp / OKLab nearest swatch)
    var resolved: vec3<f32>;
    let ramp_id = u32(round(dr.y));
    if (palette.header.y != 0u) {
        // Bypass mode: keep true color with optional gentle dither
        resolved = max(lit_rgb + vec3<f32>(dither_val * dither_strength * 0.04), vec3<f32>(0.0));
    } else if (palette.header.z != 0u && ramp_id > 0u) {
        // Explicit Ink Studio 4-step ramp shading balanced across shadow -> mid -> lit -> peak highlight
        let base_lum = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
        let ramp_light = clamp(ambient * 0.45 + ndotl * 0.68 + max(n.y, 0.0) * 0.10, 0.02, 0.99);
        let shade = clamp(mix(base_lum, ramp_light * mix(0.85, 1.15, base_lum), relight), 0.0, 0.999);
        resolved = ramp_color_lookup(ramp_id, shade, dither_val, dither_strength);
    } else {
        resolved = match_palette_oklab(lit_rgb, dither_val * dither_strength * 0.13);
    }

    // Internal Depth + Kind-ID + Normal-Crease 1px pixel-art outlines
    if (outline_on) {
        let my_kind = nk.w;
        let my_depth = dr.x;
        let offsets = array<vec2<i32>, 4>(
            vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1)
        );
        var is_edge = false;
        for (var i = 0; i < 4; i = i + 1) {
            let np = clamp(px + offsets[i], vec2<i32>(0), dims - vec2<i32>(1));
            let n_col = textureLoad(rt_color, np, 0);
            if (n_col.a < 0.08) {
                continue;
            }
            let n_nk = textureLoad(rt_normal_kind, np, 0);
            let n_dr = textureLoad(rt_depth_ramp, np, 0);

            // Draw outline on the farther side of a kind or depth discontinuity for clean 1px lines
            let closer_neighbor = n_dr.x + 0.02 < my_depth;
            if (abs(n_nk.w - my_kind) > 0.5 && closer_neighbor) {
                is_edge = true;
                break;
            }
            if ((my_depth - n_dr.x) > outline_depth_thresh) {
                is_edge = true;
                break;
            }
            if (outline_norm_thresh > -0.95) {
                let nn = normalize(n_nk.xyz);
                if (dot(n, nn) < outline_norm_thresh && closer_neighbor) {
                    is_edge = true;
                    break;
                }
            }
        }
        if (is_edge) {
            // Mix slight pixel tint with outline ink for refined modern pixel art
            let tinted_ink = mix(style.outline_color_norm.rgb, resolved * 0.25, 0.25);
            resolved = select(match_palette_oklab(tinted_ink, 0.0), tinted_ink, palette.header.y != 0u);
        }
    }

    return vec4<f32>(resolved, 1.0);
}
