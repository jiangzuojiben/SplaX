// Fullscreen blit & 9-tap separable tent/Gaussian mipmap generator for `LightTextureArray`.
// Uses RenderPipeline (`RENDER_ATTACHMENT`) so `Rgba8UnormSrgb` layers stay 100% WebGPU Core compliant
// (no `STORAGE_BINDING` on sRGB) with hardware linear-space filtering on read/write.

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_blit_to_mip0(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, src_samp, in.uv);
    return vec4<f32>(max(c.rgb, vec3<f32>(0.0)), clamp(c.a, 0.0, 1.0));
}

@fragment
fn fs_gaussian_mip_down(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex, 0));
    let texel = 1.0 / max(dims, vec2<f32>(1.0));
    let uv = in.uv;

    // 3x3 tent / Gaussian kernel [1 2 1; 2 4 2; 1 2 1] / 16 in linear space
    var acc = textureSample(src_tex, src_samp, uv) * 4.0;
    acc += textureSample(src_tex, src_samp, uv + vec2<f32>(-texel.x, 0.0)) * 2.0;
    acc += textureSample(src_tex, src_samp, uv + vec2<f32>( texel.x, 0.0)) * 2.0;
    acc += textureSample(src_tex, src_samp, uv + vec2<f32>(0.0, -texel.y)) * 2.0;
    acc += textureSample(src_tex, src_samp, uv + vec2<f32>(0.0,  texel.y)) * 2.0;
    acc += textureSample(src_tex, src_samp, uv + vec2<f32>(-texel.x, -texel.y));
    acc += textureSample(src_tex, src_samp, uv + vec2<f32>( texel.x, -texel.y));
    acc += textureSample(src_tex, src_samp, uv + vec2<f32>(-texel.x,  texel.y));
    acc += textureSample(src_tex, src_samp, uv + vec2<f32>( texel.x,  texel.y));
    let res = acc * (1.0 / 16.0);
    return vec4<f32>(max(res.rgb, vec3<f32>(0.0)), clamp(res.a, 0.0, 1.0));
}
