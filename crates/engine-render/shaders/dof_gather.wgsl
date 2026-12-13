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
const TWO_PI: f32 = 6.283185307;

// Compile-time 24-tap Golden-Angle Vogel spiral table: (cos(angle), sin(angle), r_norm, angle)
const DOF_VOGEL_24 = array<vec4<f32>, 24>(
    vec4<f32>( 0.362375,  0.932032, 0.144338,  1.199982),
    vec4<f32>(-0.896783, -0.442471, 0.250000,  3.599945),
    vec4<f32>( 0.960145, -0.279504, 0.322749,  5.999908),
    vec4<f32>(-0.519179,  0.854666, 0.381881,  8.399871),
    vec4<f32>(-0.194492, -0.980904, 0.433013, 10.799835),
    vec4<f32>( 0.806004,  0.591911, 0.478714, 13.199798),
    vec4<f32>(-0.994152,  0.107991, 0.520416, 15.599761),
    vec4<f32>( 0.660110, -0.751169, 0.559017, 17.999724),
    vec4<f32>( 0.020663,  0.999786, 0.595119, 20.399687),
    vec4<f32>(-0.690583, -0.723254, 0.629153, 22.799651),
    vec4<f32>( 0.997765,  0.066823, 0.661438, 25.199614),
    vec4<f32>(-0.780859,  0.624707, 0.692219, 27.599577),
    vec4<f32>( 0.153797, -0.988102, 0.721688, 29.999540),
    vec4<f32>( 0.554048,  0.832485, 0.750000, 32.399504),
    vec4<f32>(-0.970873, -0.239594, 0.777282, 34.799467),
    vec4<f32>( 0.877735, -0.479146, 0.803638, 37.199430),
    vec4<f32>(-0.323556,  0.946209, 0.829156, 39.599393),
    vec4<f32>(-0.400575, -0.916264, 0.853913, 41.999357),
    vec4<f32>( 0.914299,  0.405040, 0.877971, 44.399320),
    vec4<f32>(-0.947776,  0.318936, 0.901388, 46.799283),
    vec4<f32>( 0.483422, -0.875387, 0.924211, 49.199246),
    vec4<f32>( 0.234855,  0.972030, 0.946485, 51.599209),
    vec4<f32>(-0.829772, -0.558103, 0.968246, 53.999173),
    vec4<f32>( 0.988841, -0.148975, 0.989529, 56.399136)
);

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

    let use_blades = blades >= 4.5;
    let seg = select(1.0, TWO_PI / blades, use_blades);
    let inv_seg = select(1.0, blades / TWO_PI, use_blades);
    let cos_half_seg = select(1.0, cos(0.5 * seg), use_blades);

    for (var i = 0u; i < TAP_COUNT; i = i + 1u) {
        let tap = DOF_VOGEL_24[i];
        let r_norm = tap.z;

        var shape_r = r_norm;
        if (use_blades) {
            let angle = tap.w;
            let sector = angle - floor(angle * inv_seg) * seg - 0.5 * seg;
            shape_r = r_norm * (cos_half_seg / max(cos(sector), 0.25));
        }

        let r_px = shape_r * max_r;
        let off_uv = tap.xy * (r_px * texel);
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
