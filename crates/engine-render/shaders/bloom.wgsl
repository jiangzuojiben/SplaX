// UE 5.9 / Jimenez Dual-Filter Karis Bloom Pyramid (Prefilter + 13-Tap Downsample + 9-Tap Tent Additive Upsample)

struct BloomUniform {
    params: vec4<f32>, // x = threshold, y = soft_knee, z = radius, w = mip_level
};

@group(0) @binding(0) var<uniform> bloom_u: BloomUniform;
@group(0) @binding(1) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(2) var src_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;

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

fn karis_weight(c: vec3<f32>) -> f32 {
    let lum = dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + lum);
}

fn soft_threshold(c: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let br = max(c.r, max(c.g, c.b));
    let k = max(threshold * knee, 1e-4);
    let rq = clamp(br - threshold + k, 0.0, 2.0 * k);
    let soft = (rq * rq) / (4.0 * k);
    let contrib = max(soft, br - threshold) / max(br, 1e-5);
    return max(c * max(contrib, 0.0), vec3<f32>(0.0));
}

// Mip 0 Prefilter: Exposure + 4-tap Karis box average + Soft-Knee Threshold (firefly-free!)
@fragment
fn fs_bloom_prefilter(in: VsOut) -> @location(0) vec4<f32> {
    let src_dims = vec2<f32>(textureDimensions(src_tex, 0));
    let texel = vec2<f32>(1.0) / max(src_dims, vec2<f32>(1.0));
    let exp_mult = max(exposure_state[0].x, 1e-4);

    let a = textureSampleLevel(src_tex, linear_sampler, in.uv + vec2<f32>(-0.5, -0.5) * texel, 0.0).rgb * exp_mult;
    let b = textureSampleLevel(src_tex, linear_sampler, in.uv + vec2<f32>( 0.5, -0.5) * texel, 0.0).rgb * exp_mult;
    let c = textureSampleLevel(src_tex, linear_sampler, in.uv + vec2<f32>(-0.5,  0.5) * texel, 0.0).rgb * exp_mult;
    let d = textureSampleLevel(src_tex, linear_sampler, in.uv + vec2<f32>( 0.5,  0.5) * texel, 0.0).rgb * exp_mult;

    let ta = soft_threshold(a, bloom_u.params.x, bloom_u.params.y);
    let tb = soft_threshold(b, bloom_u.params.x, bloom_u.params.y);
    let tc = soft_threshold(c, bloom_u.params.x, bloom_u.params.y);
    let td = soft_threshold(d, bloom_u.params.x, bloom_u.params.y);

    let wa = karis_weight(ta);
    let wb = karis_weight(tb);
    let wc = karis_weight(tc);
    let wd = karis_weight(td);
    let avg = (ta * wa + tb * wb + tc * wc + td * wd) / max(wa + wb + wc + wd, 1e-4);
    return vec4<f32>(min(avg, vec3<f32>(32.0)), 1.0);
}

// Jimenez 2014 / UE 5.9 13-Tap Box+Cross Downsample
@fragment
fn fs_bloom_downsample(in: VsOut) -> @location(0) vec4<f32> {
    let src_dims = vec2<f32>(textureDimensions(src_tex, 0));
    let t = vec2<f32>(1.0) / max(src_dims, vec2<f32>(1.0));
    let uv = in.uv;

    let a = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-2.0, -2.0) * t, 0.0).rgb;
    let b = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 0.0, -2.0) * t, 0.0).rgb;
    let c = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 2.0, -2.0) * t, 0.0).rgb;

    let d = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-2.0,  0.0) * t, 0.0).rgb;
    let e = textureSampleLevel(src_tex, linear_sampler, uv, 0.0).rgb;
    let f = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 2.0,  0.0) * t, 0.0).rgb;

    let g = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-2.0,  2.0) * t, 0.0).rgb;
    let h = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 0.0,  2.0) * t, 0.0).rgb;
    let i = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 2.0,  2.0) * t, 0.0).rgb;

    let j = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-1.0, -1.0) * t, 0.0).rgb;
    let k = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 1.0, -1.0) * t, 0.0).rgb;
    let l = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-1.0,  1.0) * t, 0.0).rgb;
    let m = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 1.0,  1.0) * t, 0.0).rgb;

    let col = e * 0.125
        + (a + c + g + i) * 0.03125
        + (b + d + f + h) * 0.0625
        + (j + k + l + m) * 0.125;
    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}

// 9-Tap 3x3 Tent Filter Upsample (rendered with additive blending Src:One Dst:One)
@fragment
fn fs_bloom_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let src_dims = vec2<f32>(textureDimensions(src_tex, 0));
    let r = bloom_u.params.z / max(src_dims, vec2<f32>(1.0));
    let uv = in.uv;

    let a = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-r.x, -r.y), 0.0).rgb;
    let b = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 0.0, -r.y), 0.0).rgb;
    let c = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( r.x, -r.y), 0.0).rgb;

    let d = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-r.x,  0.0), 0.0).rgb;
    let e = textureSampleLevel(src_tex, linear_sampler, uv, 0.0).rgb;
    let f = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( r.x,  0.0), 0.0).rgb;

    let g = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-r.x,  r.y), 0.0).rgb;
    let h = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( 0.0,  r.y), 0.0).rgb;
    let i = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( r.x,  r.y), 0.0).rgb;

    let tent = (a + c + g + i) * (1.0 / 16.0)
        + (b + d + f + h) * (2.0 / 16.0)
        + e * (4.0 / 16.0);
    return vec4<f32>(max(tent, vec3<f32>(0.0)), 1.0);
}
