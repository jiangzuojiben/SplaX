// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`).
// Stylized Mode Joint Bilateral Lighting Upsample (`light_w x light_h` -> native `vw x vh` Rgba16Float).
// Keeps 1.0x G-Buffer silhouettes, 1px outlines, palette quantization, and painterly strokes razor-sharp
// and 100% jitter-free while allowing AO / Direct PBR / GI / SSR to run at `render_scale < 1.0`.

@group(0) @binding(0) var lowres_scene_hdr: texture_2d<f32>;
@group(0) @binding(1) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(2) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(3) var gbuf_albedo: texture_2d<f32>;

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

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let hdims = vec2<i32>(textureDimensions(gbuf_depth, 0));
    let ldims = vec2<i32>(textureDimensions(lowres_scene_hdr, 0));
    let fhdims = vec2<f32>(hdims);
    let fldims = vec2<f32>(ldims);

    let hpx = clamp(vec2<i32>(floor(in.uv * fhdims)), vec2<i32>(0), hdims - vec2<i32>(1));
    let hi_alb = textureLoad(gbuf_albedo, hpx, 0);
    let hi_fg = hi_alb.a >= 0.08;
    let hi_d = textureLoad(gbuf_depth, hpx, 0).r;
    let hi_n = decode_octahedral_normal(textureLoad(gbuf_normal, hpx, 0).xy);

    // Map high-res pixel center into low-res texel-center space for exact 2x2 bilinear neighborhood
    let hi_uv = (vec2<f32>(hpx) + vec2<f32>(0.5)) / fhdims;
    let lo_pos = hi_uv * fldims - vec2<f32>(0.5);
    let lo_base = vec2<i32>(floor(lo_pos));
    let frac = clamp(lo_pos - vec2<f32>(lo_base), vec2<f32>(0.0), vec2<f32>(1.0));

    let inv_ldims = vec2<f32>(1.0) / max(fldims, vec2<f32>(1.0));
    let d_scale = max(hi_d * 0.045, 0.06);

    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;
    var best_rgb = vec3<f32>(0.0);
    var best_score = -1.0;

    for (var dy = 0; dy <= 1; dy = dy + 1) {
        let wy = select(1.0 - frac.y, frac.y, dy == 1);
        for (var dx = 0; dx <= 1; dx = dx + 1) {
            let wx = select(1.0 - frac.x, frac.x, dx == 1);
            let w_spat = max(wx * wy, 1e-4);

            let lpx = clamp(lo_base + vec2<i32>(dx, dy), vec2<i32>(0), ldims - vec2<i32>(1));
            let lo_hdr = textureLoad(lowres_scene_hdr, lpx, 0).rgb;

            // Exact native G-Buffer anchor pixel that was shaded by `deferred_pbr` / `gi_ssr` for `lpx`
            let lo_uv = (vec2<f32>(lpx) + vec2<f32>(0.5)) * inv_ldims;
            let anchor_hpx = clamp(vec2<i32>(floor(lo_uv * fhdims)), vec2<i32>(0), hdims - vec2<i32>(1));
            let lo_alb = textureLoad(gbuf_albedo, anchor_hpx, 0);
            let lo_fg = lo_alb.a >= 0.08;

            var w_edge = 0.0;
            if (lo_fg == hi_fg) {
                if (!hi_fg) {
                    w_edge = 1.0;
                } else {
                    let lo_d = textureLoad(gbuf_depth, anchor_hpx, 0).r;
                    let lo_n = decode_octahedral_normal(textureLoad(gbuf_normal, anchor_hpx, 0).xy);
                    let w_d = exp(-abs(hi_d - lo_d) / d_scale);
                    let w_n = pow(max(dot(hi_n, lo_n), 0.0), 8.0);
                    let d_alb = (hi_alb.rgb / max(hi_alb.a, 0.12)) - (lo_alb.rgb / max(lo_alb.a, 0.12));
                    let w_a = exp(-3.5 * dot(d_alb, d_alb));
                    w_edge = w_d * w_n * w_a;
                }
            }

            let w_tot = w_spat * w_edge;
            sum_rgb = sum_rgb + lo_hdr * w_tot;
            sum_w = sum_w + w_tot;

            // Fallback tracks closest depth + same foreground/background class
            let class_bonus = select(0.0, 10.0, lo_fg == hi_fg);
            let fb_score = class_bonus + w_edge + w_spat * 0.05;
            if (fb_score > best_score) {
                best_score = fb_score;
                if (hi_fg && lo_fg) {
                    // Preserve crisp 1.0x albedo seam on thin 1px details when falling back to a neighbor tap
                    let hi_raw = hi_alb.rgb / max(hi_alb.a, 0.12);
                    let lo_raw = lo_alb.rgb / max(lo_alb.a, 0.12);
                    let hi_l = luma_rec709(hi_raw);
                    let lo_l = luma_rec709(lo_raw);
                    let ratio = clamp(hi_l / max(lo_l, 0.04), 0.65, 1.5);
                    best_rgb = lo_hdr * ratio;
                } else {
                    best_rgb = lo_hdr;
                }
            }
        }
    }

    let out_rgb = select(best_rgb, sum_rgb / max(sum_w, 1e-5), sum_w > 1e-4);
    let out_a = select(0.0, hi_alb.a, hi_fg);
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), out_a);
}
