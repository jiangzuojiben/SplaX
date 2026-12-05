// Painterly Pass 2: Procedural Background / Underpainting Wash -> (`paint_color`, `paint_height`).
// Gives sky, ground backdrop, and volumetric mist cohesive directional oil/watercolor brushwork
// + canvas-anchored paper tooth, and respects optional deckled gallery frame margins.

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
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

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(2) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(3) var scene_hdr: texture_2d<f32>;
@group(0) @binding(4) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(5) var paint_tensor: texture_2d<f32>;
@group(0) @binding(6) var paper_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FsOut {
    @location(0) paint_color: vec4<f32>,
    @location(1) paint_height: vec4<f32>,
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

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash12(i + vec2<f32>(0.0, 0.0)), hash12(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash12(i + vec2<f32>(0.0, 1.0)), hash12(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y
    );
}

fn sample_paper(px_f: vec2<f32>, scale: f32) -> f32 {
    let sp = vec2<i32>(floor(px_f * scale)) & vec2<i32>(255);
    return textureLoad(paper_tex, sp, 0).r;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(scene_hdr));
    let dims_f = vec2<f32>(dims);
    let px_f = in.uv * dims_f;
    let ipx = clamp(vec2<i32>(floor(px_f)), vec2<i32>(0), dims - vec2<i32>(1));
    let exp_mult = max(exposure_state[0].x, 1e-4);

    let flags = u32(paint_u.ink_b.z + 0.5);
    let frame_enabled = (flags & 4u) != 0u;
    let paper_h = sample_paper(px_f, paint_u.impasto_a.w);

    // Optional deckled gallery frame margin: leave bare paper (alpha = 0) outside organic ragged boundary
    if (frame_enabled) {
        let margin = min(paint_u.impasto_b.w, min(dims_f.x, dims_f.y) * 0.35);
        let deckle = (value_noise(px_f * 0.055) - 0.5) * 14.0
            + (value_noise(px_f * 0.16) - 0.5) * 6.0;
        let edge_dist = min(
            min(px_f.x - margin, (dims_f.x - margin) - px_f.x),
            min(px_f.y - margin, (dims_f.y - margin) - px_f.y)
        ) + deckle;
        if (edge_dist < 0.0) {
            var out_bare: FsOut;
            out_bare.paint_color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            out_bare.paint_height = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return out_bare;
        }
    }

    let tensor = textureLoad(paint_tensor, ipx, 0);
    let is_fg = textureLoad(gbuf_albedo, ipx, 0).a >= 0.08;

    // Gentle swirling canvas flow blended with structure tensor for coherent background brushwork
    let flow_angle = (value_noise(px_f * 0.0045) - 0.5) * 1.45 + 0.35;
    let t_conf = length(tensor.xy);
    let t_angle = 0.5 * atan2(tensor.y, tensor.x);
    let angle = mix(flow_angle, t_angle, clamp(t_conf * paint_u.flow_a.z, 0.0, 1.0));
    let ca = cos(angle);
    let sa = sin(angle);
    let u_dir = vec2<f32>(ca, sa);
    let v_dir = vec2<f32>(-sa, ca);

    // Multi-cell jittered procedural oil-wash dabs (organic angles & dab heights, zero repetitive sine waves)
    let cell_sz = clamp(20.0 * paint_u.brush_a.x, 12.0, 44.0);
    let cell_p = px_f / cell_sz;
    let base_cell = floor(cell_p);

    var acc_col = textureLoad(scene_hdr, ipx, 0).rgb * exp_mult * 0.25;
    var acc_h = 0.05;
    var acc_w = 0.25;
    let grain_str = paint_u.brush_b.w;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cid = base_cell + vec2<f32>(f32(dx), f32(dy));
            let rnd = hash22(cid);
            let rnd2 = hash22(cid + vec2<f32>(37.1, 91.7));
            let center_px = (cid + 0.12 + rnd * 0.76) * cell_sz;
            let d = px_f - center_px;

            // Per-dab subtle angle variation around the background flow direction
            let dab_ang = angle + (rnd2.x - 0.5) * 0.55;
            let du_dir = vec2<f32>(cos(dab_ang), sin(dab_ang));
            let dv_dir = vec2<f32>(-du_dir.y, du_dir.x);

            let lu = dot(d, du_dir) / (cell_sz * (0.72 + rnd2.y * 0.35) * paint_u.brush_a.y * 0.75);
            let lv = dot(d, dv_dir) / (cell_sz * (0.48 + rnd.x * 0.22) / max(paint_u.brush_a.z, 0.45));
            let r2 = lu * lu + lv * lv;
            if (r2 > 1.25) {
                continue;
            }

            let smp_px = clamp(vec2<i32>(floor(center_px)), vec2<i32>(0), dims - vec2<i32>(1));
            let smp_fg = textureLoad(gbuf_albedo, smp_px, 0).a >= 0.08;
            if (smp_fg != is_fg) {
                continue;
            }

            let cov = 1.0 - smoothstep(0.45, 1.18, r2);
            let bristle = value_noise(vec2<f32>(lu * 2.5 + rnd.x * 11.0, lv * 9.0 + rnd.y * 23.0));
            let dab_col = textureLoad(scene_hdr, smp_px, 0).rgb * exp_mult;
            let val_jit = 1.0 + (rnd.y - 0.5) * paint_u.flow_a.y * 0.85;
            let rim = exp(-pow((sqrt(r2) - 0.75) / 0.16, 2.0)) * paint_u.brush_c.y * 0.35;
            let w = cov * (0.72 + 0.28 * bristle);
            acc_col = acc_col + dab_col * val_jit * w;
            acc_h = acc_h + (0.18 + 0.28 * rnd2.y + rim + (bristle - 0.5) * 0.14 * grain_str) * w;
            acc_w = acc_w + w;
        }
    }

    var final_col = acc_col / max(acc_w, 1e-4);
    let final_h = clamp(acc_h / max(acc_w, 1e-4), 0.0, 1.0);

    // Subtle saturation lift & paper tooth modulation on the underpainting wash
    let lum = dot(final_col, vec3<f32>(0.2126, 0.7152, 0.0722));
    final_col = max(mix(vec3<f32>(lum), final_col, mix(1.0, paint_u.brush_c.w, 0.5)), vec3<f32>(0.0));
    final_col = final_col * (1.0 + (paper_h - 0.5) * paint_u.impasto_a.z * 0.12);

    var out: FsOut;
    out.paint_color = vec4<f32>(final_col, 1.0);
    out.paint_height = vec4<f32>(final_h, select(0.35, 0.20, is_fg), 0.0, 1.0);
    return out;
}
