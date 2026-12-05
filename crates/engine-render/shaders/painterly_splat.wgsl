// Painterly Pass 3: 3DGS-Native Procedural Layered Impasto Brushstrokes (`painterly_splat.wgsl`).
// Reuses `projected`, `sorted_indices`, and `draw_indirect.opaque` (zero extra projection/sorting!).
// Each 3D splat renders as a 3D-world-locked procedural brushstroke with:
//   - Structure-tensor axial flow alignment & depth/detail adaptive sizing
//   - Parabolic centerline bend + rounded-rectangle-to-ellipse SDF
//   - Procedural bristle tracks + edge paint load rim + loaded-start to dry-feathered-end taper
//   - Canvas-anchored cold-press paper tooth + per-splat HSV/warm-cool pigment variation
//   - Hardware alpha blending into `paint_color` (Rgba16Float) + `paint_height` (Rgba16Float)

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
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
};

struct PainterlyUniform {
    brush_a: vec4<f32>,   // x=brush_size, y=brush_length, z=brush_thinness, w=brush_roundness
    brush_b: vec4<f32>,   // x=brush_bend, y=brush_softness, z=bristle_density, w=grain_strength
    brush_c: vec4<f32>,   // x=streak_length, y=edge_paint_load, z=paint_opacity, w=saturation_boost
    flow_a: vec4<f32>,    // x=hue_variation, y=value_variation, z=flow_align_strength, w=depth_influence
    flow_b: vec4<f32>,    // x=detail_influence, y=min_size_mult, z=max_size_mult, w=depth_adaptive_enabled
    impasto_a: vec4<f32>, // x=relief_strength, y=impasto_specular, z=paper_strength, w=paper_scale
    impasto_b: vec4<f32>, // x=light_offset_x, y=light_offset_y, z=light_height, w=frame_margin_px
    ink_a: vec4<f32>,     // xyz=ink_outline_color_linear, w=ink_outline_opacity
    ink_b: vec4<f32>,     // x=ink_outline_thickness, y=ink_outline_handmade, z=flags, w=0.0
    frame_col: vec4<f32>, // xyz=frame_color_linear, w=0.0
    history_a: vec4<f32>, // x=history_retention, y=motion_repaint_thresh, z=mixbox_blend, w=relief_light_mode
    relief_point: vec4<f32>, // x=point_u, y=point_v, z=history_valid, w=camera_reproject
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(3) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(4) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(5) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(6) var scene_hdr: texture_2d<f32>;
@group(0) @binding(7) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(8) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(9) var paint_tensor: texture_2d<f32>;
@group(0) @binding(10) var paper_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,       // normalized brush coordinates in [-pad, +pad]
    @location(1) stroke_rgb_op: vec4<f32>,  // rgb = linear lit HDR pigment, a = stroke opacity
    @location(2) brush_params: vec4<f32>,   // x = bend_signed, y = roundness, z = seed_phase, w = height_scale
    @location(3) zone_mods: vec2<f32>,      // x = bristle_mult, y = grain_mult
};

struct FsOut {
    @location(0) paint_color: vec4<f32>,
    @location(1) paint_height: vec4<f32>,
};

const QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
);

const PI: f32 = 3.14159265;

fn hash_u32(x: u32) -> f32 {
    var h = x;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h & 0xFFFFFFu) / 16777216.0;
}

// Perceptual hue rotation in linear RGB around luma axis (Rodrigues rotation around (1,1,1)/sqrt(3))
fn rotate_hue_linear(col: vec3<f32>, angle_rad: f32) -> vec3<f32> {
    let k = vec3<f32>(0.57735027);
    let c = cos(angle_rad);
    let s = sin(angle_rad);
    return max(col * c + cross(k, col) * s + k * dot(k, col) * (1.0 - c), vec3<f32>(0.0));
}

fn mixbox_rgb_to_ks(c: vec3<f32>) -> vec3<f32> {
    let r = clamp(c, vec3<f32>(0.002), vec3<f32>(0.998));
    return ((vec3<f32>(1.0) - r) * (vec3<f32>(1.0) - r)) / (2.0 * r);
}

fn mixbox_ks_to_rgb(ks: vec3<f32>) -> vec3<f32> {
    let k = max(ks, vec3<f32>(0.0));
    return clamp(vec3<f32>(1.0) + k - sqrt(k * k + 2.0 * k), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn mixbox_lerp_hdr(a: vec3<f32>, b: vec3<f32>, t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let peak = max(1.0, max(max(a.r, max(a.g, a.b)), max(b.r, max(b.g, b.b))));
    let an = clamp(a / peak, vec3<f32>(0.0), vec3<f32>(1.0));
    let bn = clamp(b / peak, vec3<f32>(0.0), vec3<f32>(1.0));
    let ks = mix(mixbox_rgb_to_ks(an), mixbox_rgb_to_ks(bn), t);
    let km = mixbox_ks_to_rgb(ks) * peak;
    let lin = mix(a, b, t);
    return mix(lin, km, 0.78);
}

fn rgb_to_hsv(c_in: vec3<f32>) -> vec3<f32> {
    let c = c_in / max(1.0, max(c_in.r, max(c_in.g, c_in.b)));
    let cmax = max(c.r, max(c.g, c.b));
    let cmin = min(c.r, min(c.g, c.b));
    let delta = cmax - cmin;
    var h = 0.0;
    if (delta > 1e-4) {
        if (cmax == c.r) {
            h = (c.g - c.b) / delta;
            if (h < 0.0) { h = h + 6.0; }
        } else if (cmax == c.g) {
            h = (c.b - c.r) / delta + 2.0;
        } else {
            h = (c.r - c.g) / delta + 4.0;
        }
        h = fract(h / 6.0);
    }
    let s = select(0.0, delta / cmax, cmax > 1e-4);
    return vec3<f32>(h, s, cmax);
}

fn eval_brush_zone_mod(rgb: vec3<f32>) -> vec4<f32> {
    var acc = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    let hsv = rgb_to_hsv(max(rgb, vec3<f32>(0.0)));
    for (var i = 0u; i < 4u; i = i + 1u) {
        let zm = paint_u.zone_mods[i];
        if (zm.x <= 0.0) {
            continue;
        }
        let zb = paint_u.zone_bounds[i];
        let h_match = select(
            hsv.x >= zb.x && hsv.x <= zb.y,
            hsv.x >= zb.x || hsv.x <= zb.y,
            zb.x > zb.y
        );
        if (h_match && hsv.y >= zb.z && hsv.z >= zb.w) {
            acc = vec4<f32>(acc.x * zm.x, acc.y * zm.y, acc.z * zm.z, acc.w * zm.w);
        }
    }
    return acc;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    var out: VsOut;
    let splat_idx = sorted_indices[iid];
    let p = projected[splat_idx];
    let radius = p.center_depth_radius.w;

    if (radius <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let center_px = p.center_depth_radius.xy;
    let ipx = clamp(vec2<i32>(floor(center_px)), vec2<i32>(0), dims - vec2<i32>(1));

    // Stable per-splat random traits (3D-coherent across camera motion!)
    let meta_bits = bitcast<u32>(p.normal_meta.w);
    let seed_byte = (meta_bits >> 24u) & 0xFFu;
    let h0 = hash_u32(splat_idx * 1664525u + seed_byte * 1013904223u + 17u);
    let h1 = hash_u32(splat_idx * 22695477u + seed_byte * 374761393u + 53u);
    let h2 = hash_u32(splat_idx * 1103515245u + seed_byte * 668265263u + 97u);
    let h3 = hash_u32(splat_idx * 636413622u + seed_byte * 2147483647u + 131u);

    // Correlated stroke profile (broad / dab / streak) matching painting9
    var len_var = 1.0;
    var wid_var = 1.0;
    var round_off = 0.0;
    if (h0 < 0.30) {
        // Broad impasto swipe
        len_var = 1.08 + h1 * 0.22;
        wid_var = 1.00 + h2 * 0.18;
        round_off = -0.14;
    } else if (h0 < 0.68) {
        // Painterly oval dab
        len_var = 0.80 + h1 * 0.25;
        wid_var = 0.85 + h2 * 0.20;
        round_off = 0.18;
    } else {
        // Expressive directional streak
        len_var = 1.18 + h1 * 0.32;
        wid_var = 0.68 + h2 * 0.18;
        round_off = -0.06;
    }

    // Evaluate HSV 4-zone brush modulation early so size & pigment respond cohesively
    let zmod = eval_brush_zone_mod(max(p.color_ramp.rgb, vec3<f32>(0.0)));

    // Sample screen-space structure tensor & depth/detail adaptive size factor
    let tensor = textureLoad(paint_tensor, ipx, 0);
    let adaptive_scale = tensor.w;
    let size_mult = paint_u.brush_a.x * adaptive_scale * zmod.x;

    // Extract true 1-sigma 2D projected splat radii from `inv_axes` (which has 1.85x baked in `project_splats`)
    let inv_s1 = max(length(p.inv_axes.xy), 1e-4);
    let inv_s2 = max(length(p.inv_axes.zw), 1e-4);
    let r1 = (1.0 / inv_s1) * 0.54;
    let r2 = (1.0 / inv_s2) * 0.54;
    let splat_dir1 = p.inv_axes.xy / inv_s1;
    let theta_splat = atan2(splat_dir1.y, splat_dir1.x);

    // Axial shortest-angle interpolation toward structure tensor edge tangent (theta === theta + pi)
    let t_conf = length(tensor.xy);
    let theta_tensor = 0.5 * atan2(tensor.y, tensor.x);
    var delta = theta_tensor - theta_splat;
    delta = delta - PI * round(delta / PI);
    // Natural hand angle jitter prevents mechanical concentric rings on smooth spheres
    let angle_jitter = (h3 - 0.5) * 0.52 * (1.0 - t_conf * 0.55);
    let theta_final = theta_splat + delta * paint_u.flow_a.z * clamp(t_conf * 1.25, 0.0, 1.0) + angle_jitter;

    let u_dir = vec2<f32>(cos(theta_final), sin(theta_final));
    let v_dir = vec2<f32>(-u_dir.y, u_dir.x);

    let base_r = clamp(0.5 * (r1 + r2), 2.2, 16.0);
    let half_len = clamp(max(r1, base_r) * size_mult * paint_u.brush_a.y * len_var * 0.72, 2.5, 28.0);
    let half_wid = clamp(
        max(r2, base_r * 0.72) * size_mult / max(paint_u.brush_a.z, 0.4) * wid_var * 0.68,
        2.0,
        19.0
    );

    let bend_signed = (h2 * 2.0 - 1.0) * paint_u.brush_b.x;
    let pad_u = 1.12;
    let pad_v = 1.12 + abs(bend_signed) * 0.55;

    let corner = QUAD_CORNERS[vid];
    let local_uv = vec2<f32>(corner.x * pad_u, corner.y * pad_v);
    let offset_px = u_dir * (local_uv.x * half_len) + v_dir * (local_uv.y * half_wid);
    let px = center_px + offset_px;

    // Sample splat-center lit HDR radiance with depth-occlusion guard (prevents foreground light bleed!)
    let exp_mult = max(exposure_state[0].x, 1e-4);
    let splat_depth = p.center_depth_radius.z;
    let g_depth = textureLoad(gbuf_depth, ipx, 0).r;
    let g_alb_a = textureLoad(gbuf_albedo, ipx, 0).a;
    let depth_tol = max(0.35, splat_depth * 0.075);

    var lit_rgb: vec3<f32>;
    if (g_alb_a >= 0.08 && abs(g_depth - splat_depth) <= depth_tol) {
        // Coherent 5-tap center average across same-surface neighbors -> crisp unified brush-dab color
        var sum_c = textureLoad(scene_hdr, ipx, 0).rgb;
        var sum_w = 1.0;
        let offs = array<vec2<i32>, 4>(
            vec2<i32>( 1,  0),
            vec2<i32>(-1,  0),
            vec2<i32>( 0,  1),
            vec2<i32>( 0, -1)
        );
        for (var k = 0; k < 4; k = k + 1) {
            let np = clamp(ipx + offs[k], vec2<i32>(0), dims - vec2<i32>(1));
            let nd = textureLoad(gbuf_depth, np, 0).r;
            if (abs(nd - g_depth) <= depth_tol * 0.6) {
                sum_c = sum_c + textureLoad(scene_hdr, np, 0).rgb;
                sum_w = sum_w + 1.0;
            }
        }
        lit_rgb = max((sum_c / sum_w) * exp_mult, vec3<f32>(0.0));
    } else {
        // Analytical lit fallback for back-to-front splats whose center lies behind a closer occluder
        let n = normalize(p.normal_meta.xyz + vec3<f32>(0.0, 1e-5, 0.0));
        let ndl = max(dot(n, style.sun_relight.xyz), 0.0);
        let shade = style.bg_ambient.w * vec3<f32>(0.85, 0.90, 1.05) + style.sun_color.rgb * (ndl * style.sun_relight.w);
        lit_rgb = max(p.color_ramp.rgb * shade * exp_mult, vec3<f32>(0.0));
    }

    // Painterly pigment richness: saturation boost + subtle artistic HSV hue jitter + warm-lit / cool-shadow shift
    let lum = dot(lit_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    lit_rgb = max(mix(vec3<f32>(lum), lit_rgb, paint_u.brush_c.w), vec3<f32>(0.0));
    let hue_shift = (h1 - 0.5) * 2.0 * paint_u.flow_a.x * 2.2;
    if (abs(hue_shift) > 1e-4) {
        lit_rgb = rotate_hue_linear(lit_rgb, hue_shift);
    }
    let val_mult = 1.0 + (h3 - 0.5) * 2.0 * paint_u.flow_a.y;
    let warm_cool = clamp((lum - 0.32) * 0.9, -1.0, 1.0) * paint_u.flow_a.y * 0.38;
    let temp_tint = vec3<f32>(1.0 + warm_cool * 0.35, 1.0 + warm_cool * 0.08, 1.0 - warm_cool * 0.45);
    if (paint_u.history_a.z > 0.001) {
        // Kubelka-Munk subtractive Mixbox pigment mixing toward warm ochre light / ultramarine shadow
        let pigment_target = mix(vec3<f32>(0.06, 0.14, 0.55), vec3<f32>(0.95, 0.80, 0.25), clamp(lum * 0.75 + 0.15, 0.0, 1.0));
        let km_col = mixbox_lerp_hdr(lit_rgb * val_mult, pigment_target, 0.28);
        lit_rgb = max(mix(lit_rgb * val_mult * temp_tint, km_col, paint_u.history_a.z), vec3<f32>(0.0));
    } else {
        lit_rgb = max(lit_rgb * val_mult * temp_tint, vec3<f32>(0.0));
    }

    let stroke_op = clamp(p.conic_opacity.w * paint_u.brush_c.z * zmod.w * (0.86 + h0 * 0.22), 0.05, 1.0);
    let roundness = clamp(paint_u.brush_a.w + round_off, 0.0, 1.0);
    // Distinct per-dab paint height lets overlapping strokes create crisp tactile impasto ridges
    let height_scale = 0.55 + h2 * 0.85;

    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.local_uv = local_uv;
    out.stroke_rgb_op = vec4<f32>(lit_rgb, stroke_op);
    out.brush_params = vec4<f32>(bend_signed, roundness, h3 * 64.0 + h0 * 13.0, height_scale);
    out.zone_mods = zmod.yz;
    return out;
}

fn hash11(p: f32) -> f32 {
    return fract(sin(p * 127.1 + 311.7) * 43758.5453123);
}

fn noise1d(x: f32) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(hash11(i), hash11(i + 1.0), u);
}

fn sd_rounded_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let u = in.local_uv.x;
    let bend = in.brush_params.x;
    let roundness = in.brush_params.y;
    let seed_phase = in.brush_params.z;
    let height_scale = in.brush_params.w;

    // 1. Parabolic centerline bend
    let vb = in.local_uv.y - bend * (u * u - 0.35);
    if (abs(u) > 1.12 || abs(vb) > 1.12) {
        discard;
    }

    // 2. Rounded-rectangle-to-ellipse SDF with organic edge ripple
    let corner_r = mix(0.24, 0.96, roundness);
    let d_box = sd_rounded_box(vec2<f32>(u, vb), vec2<f32>(0.96, 0.94), corner_r);
    let d_ell = length(vec2<f32>(u, vb)) - 0.96;
    let edge_wobble = (noise1d(u * 4.5 + seed_phase) - 0.5) * 0.06
        + (noise1d(vb * 6.0 + seed_phase * 1.7) - 0.5) * 0.04;
    let d_sdf = mix(d_box, d_ell, roundness * 0.65) + edge_wobble;

    let softness = max(paint_u.brush_b.y, 0.02);
    let base_cov = 1.0 - smoothstep(-softness, softness, d_sdf);
    if (base_cov <= 0.005) {
        discard;
    }

    // 3. Procedural bristle tracks along major stroke axis (subtle fine hairs, never corduroy stripes)
    let bristle_dens = paint_u.brush_b.z * in.zone_mods.x * 0.42;
    let grain_str = paint_u.brush_b.w * in.zone_mods.y;
    let streak_len = max(paint_u.brush_c.x, 0.2);

    let track_coord = vb * bristle_dens + seed_phase * 3.1;
    let b1 = noise1d(track_coord + noise1d(u * (2.4 / streak_len) + seed_phase) * 0.85);
    let b2 = noise1d(track_coord * 2.35 + 19.3 + u * (1.4 / streak_len));
    let bristle = clamp(b1 * 0.62 + b2 * 0.38, 0.0, 1.0);

    // 4. Loaded-start (u = -1) to dry-feathered-end (u = +1) paint falloff
    let along01 = clamp(u * 0.5 + 0.5, 0.0, 1.0);
    let dry_tail = smoothstep(0.60, 1.02, along01);
    let dry_mask = clamp(1.0 - dry_tail * (1.0 - bristle) * (0.40 + 0.45 * min(grain_str, 1.2)), 0.0, 1.0);

    // 5. Canvas-anchored cold-press paper tooth (never swims with strokes!)
    let p_px = vec2<i32>(floor(in.clip_pos.xy * paint_u.impasto_a.w)) & vec2<i32>(255);
    let paper_h = textureLoad(paper_tex, p_px, 0).r;
    let paper_bite = 1.0 - (1.0 - paper_h) * paint_u.impasto_a.z * (0.30 + 0.50 * (1.0 - base_cov));

    let cov = clamp(base_cov * dry_mask * paper_bite, 0.0, 1.0);
    let alpha = clamp(cov * in.stroke_rgb_op.a, 0.0, 1.0);
    if (alpha < 0.025) {
        discard;
    }

    // 6. Physical impasto height profile: crisp raised dab body + thick edge paint load rim + delicate bristle tracks
    let interior = clamp(-d_sdf, 0.0, 1.0);
    let dome = pow(clamp(interior * 1.65, 0.0, 1.0), 0.42);
    let rim_dist = (d_sdf + 0.13) / 0.11;
    let rim_ridge = exp(-rim_dist * rim_dist) * paint_u.brush_c.y * (1.0 - dry_tail * 0.60);
    let bristle_ridge = (bristle - 0.5) * 0.18 * min(grain_str, 1.4);
    let stroke_height = clamp((dome * 0.72 + rim_ridge * 0.95 + bristle_ridge) * height_scale, 0.04, 1.85);

    // Subtle intra-stroke bristle micro-shading
    let bristle_pigment = 1.0 + (bristle - 0.5) * 0.065 * min(grain_str, 1.4) + rim_ridge * 0.04;
    let out_rgb = max(in.stroke_rgb_op.rgb * bristle_pigment, vec3<f32>(0.0));

    var out: FsOut;
    out.paint_color = vec4<f32>(out_rgb, alpha);
    out.paint_height = vec4<f32>(stroke_height, clamp(cov, 0.0, 1.0), 0.0, alpha);
    return out;
}
