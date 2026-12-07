// Depth of Field Pass 3: Near/Far Field Combine -> Rgba16Float (preserves sharp alpha).

struct DofUniform {
    lens_params: vec4<f32>,
    bokeh_params: vec4<f32>,
    tilt_a: vec4<f32>,
    tilt_b: vec4<f32>,
    dims_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> dof_u: DofUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var coc_tex: texture_2d<f32>;
@group(0) @binding(3) var near_tex: texture_2d<f32>;
@group(0) @binding(4) var far_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(src_tex, 0));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
    let sharp = textureLoad(src_tex, px, 0);
    let coc = textureLoad(coc_tex, px, 0).a;
    let far = textureSampleLevel(far_tex, linear_sampler, in.uv, 0.0);
    let near = textureSampleLevel(near_tex, linear_sampler, in.uv, 0.0);

    let far_blend = smoothstep(0.5, 2.5, coc) * far.a;
    var col = mix(sharp.rgb, far.rgb, far_blend);
    let near_a = clamp(near.a, 0.0, 1.0);
    col = col * (1.0 - near_a) + near.rgb;
    return vec4<f32>(col, sharp.a);
}
