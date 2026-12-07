// Depth of Field Pass 2: Separated Near/Far 24-Tap Vogel Spiral Polygonal Bokeh Gather.
// Outputs MRT0 = near_rgba (premuliplied bokeh rgb, a = near coverage), MRT1 = far_rgba (rgb, a = 1).

struct DofUniform {
    lens_params: vec4<f32>,
    bokeh_params: vec4<f32>, // x = max_blur_px, y = bokeh_blades, z = highlight_boost, w = near_blur_scale
    tilt_a: vec4<f32>,
    tilt_b: vec4<f32>,
    dims_flags: vec4<u32>,   // x = target_w, y = target_h, z = mode, w = stage
};

@group(0) @binding(0) var<uniform> dof_u: DofUniform;
@group(0) @binding(1) var coc_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct GatherOut {
    @location(0) near_rgba: vec4<f32>,
    @location(1) far_rgba: vec4<f32>,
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

const TAP_COUNT: u32 = 24u;
const GOLDEN_ANGLE: f32 = 2.39996323;
const TWO_PI: f32 = 6.283185307;

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

@fragment
fn fs_main(in: VsOut) -> GatherOut {
    let dims = vec2<f32>(textureDimensions(coc_tex, 0));
    let texel = 1.0 / max(dims, vec2<f32>(1.0));
    let max_r = max(dof_u.bokeh_params.x, 1.0);
    let blades = dof_u.bokeh_params.y;
    let hi_boost = max(dof_u.bokeh_params.z, 0.0);

    let center = textureSampleLevel(coc_tex, linear_sampler, in.uv, 0.0);
    let center_coc = center.a;

    var near_acc = vec3<f32>(0.0);
    var near_w = 0.0;
    var near_coc_sum = 0.0;
    var near_hits = 0.0;
    var min_near_coc = center_coc;

    var far_acc = vec3<f32>(0.0);
    var far_w = 0.0;

    for (var i = 0u; i < TAP_COUNT; i = i + 1u) {
        let fi = f32(i) + 0.5;
        let r_norm = sqrt(fi / f32(TAP_COUNT));
        let angle = fi * GOLDEN_ANGLE;

        var shape_r = r_norm;
        if (blades >= 4.5) {
            let seg = TWO_PI / blades;
            let sector = angle - floor(angle / seg) * seg - 0.5 * seg;
            shape_r = r_norm * (cos(0.5 * seg) / max(cos(sector), 0.25));
        }

        let r_px = shape_r * max_r;
        let off_uv = vec2<f32>(cos(angle), sin(angle)) * r_px * texel;
        let smp_uv = clamp(in.uv + off_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        let smp = textureSampleLevel(coc_tex, linear_sampler, smp_uv, 0.0);
        let scoc = smp.a;

        let lum = luma_rec709(smp.rgb);
        let bokeh_w = 1.0 + max(lum - 1.0, 0.0) * hi_boost;

        // Near field bleeds outward over sharp mid/background
        if (scoc < -0.5) {
            min_near_coc = min(min_near_coc, scoc);
            let abs_near = -scoc;
            if (abs_near >= r_px * 0.85) {
                let w = bokeh_w * smoothstep(0.5, 2.0, abs_near);
                near_acc = near_acc + smp.rgb * w;
                near_w = near_w + w;
                near_coc_sum = near_coc_sum + abs_near;
                near_hits = near_hits + 1.0;
            }
        }

        // Far field only gathers far samples within background CoC radius
        if (scoc > 0.5 && center_coc > 0.25) {
            let gate_r = max(center_coc, scoc * 0.5);
            if (gate_r >= r_px * 0.85) {
                let w = bokeh_w * smoothstep(0.5, 2.0, scoc);
                far_acc = far_acc + smp.rgb * w;
                far_w = far_w + w;
            }
        }
    }

    let dilated_near = max(-min_near_coc, 0.0);
    let avg_near_coc = max(select(0.0, near_coc_sum / max(near_hits, 1.0), near_hits > 0.0), dilated_near * 0.5);
    let near_coverage = clamp((near_hits / f32(TAP_COUNT)) * 2.2 * smoothstep(0.5, 3.5, avg_near_coc), 0.0, 1.0);
    let near_rgb = select(vec3<f32>(0.0), near_acc / max(near_w, 1e-4), near_w > 1e-4);
    let far_rgb = select(center.rgb, far_acc / max(far_w, 1e-4), far_w > 1e-4);

    var out: GatherOut;
    // Output premultiplied near-field bokeh color to avoid background halo bleeding
    out.near_rgba = vec4<f32>(near_rgb * near_coverage, near_coverage);
    out.far_rgba = vec4<f32>(far_rgb, select(0.0, 1.0, far_w > 1e-4));
    return out;
}
