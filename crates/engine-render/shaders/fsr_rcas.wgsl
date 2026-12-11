// AMD FidelityFX RCAS (Robust Contrast-Adaptive Sharpening) Pass -> Rgba16Float.
// Operates post-upscale in invertible max3-Reinhard compressed HDR space without ringing or hue clipping.

struct UpscalerUniform {
    dims: vec4<f32>,      // xy = render_w, render_h; zw = target_w, target_h
    params: vec4<f32>,    // x = taa_blend, y = variance_gamma, z = reactive_weight, w = rcas_sharpness
    jitter_uv: vec4<f32>, // unused here
    flags: vec4<u32>,     // flags
    sky_reproj: mat4x4<f32>,
    cam_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> up_u: UpscalerUniform;
@group(0) @binding(1) var src_hdr: texture_2d<f32>;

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

fn max3(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b));
}

fn hdr_compress(c: vec3<f32>) -> vec3<f32> {
    let p = max(c, vec3<f32>(0.0));
    return p / (1.0 + max3(p));
}

fn hdr_decompress(c: vec3<f32>) -> vec3<f32> {
    let p = clamp(c, vec3<f32>(0.0), vec3<f32>(0.9995));
    return p / max(1.0 - max3(p), 1e-4);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(src_hdr, 0));
    let px = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));

    let e_raw = textureLoad(src_hdr, px, 0);
    let sharpness = clamp(up_u.params.w, 0.0, 1.0);
    if (sharpness <= 1e-4) {
        return e_raw;
    }

    let b = hdr_compress(textureLoad(src_hdr, clamp(px + vec2<i32>( 0, -1), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb);
    let d = hdr_compress(textureLoad(src_hdr, clamp(px + vec2<i32>(-1,  0), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb);
    let e = hdr_compress(e_raw.rgb);
    let f = hdr_compress(textureLoad(src_hdr, clamp(px + vec2<i32>( 1,  0), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb);
    let h = hdr_compress(textureLoad(src_hdr, clamp(px + vec2<i32>( 0,  1), vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb);

    let b_l = luma_rec709(b);
    let d_l = luma_rec709(d);
    let e_l = luma_rec709(e);
    let f_l = luma_rec709(f);
    let h_l = luma_rec709(h);

    let min_l = min(min(b_l, d_l), min(f_l, min(h_l, e_l)));
    let max_l = max(max(b_l, d_l), max(f_l, max(h_l, e_l)));
    let hit_min = min_l / max(4.0 * max_l, 1e-4);
    let hit_max = (1.0 - max_l) / max(4.0 - 4.0 * min_l, 1e-4);
    let lobe = clamp(min(hit_min, hit_max), 0.0, 0.1875);

    // AMD FidelityFX RCAS noise attenuation: damp sharpening on isolated 1px noise/shimmer spikes.
    let nb_avg_l = 0.25 * (b_l + d_l + f_l + h_l);
    let range_l = max(max_l - min_l, 1e-4);
    let nz = clamp(abs(nb_avg_l - e_l) / range_l, 0.0, 1.0);
    let noise_atten = clamp(1.0 - 0.55 * nz, 0.35, 1.0);
    // Keep TAA sharpening gentle so residual sub-pixel variance is never amplified into shimmer.
    let mode_scale = select(1.0, 0.65, up_u.flags.y == 1u);
    let w = -lobe * sharpness * noise_atten * mode_scale;

    let min_c = min(min(b, d), min(f, min(h, e)));
    let max_c = max(max(b, d), max(f, max(h, e)));
    let rcas = (b * w + d * w + f * w + h * w + e) / max(1.0 + 4.0 * w, 1e-4);
    let out_comp = clamp(rcas, min_c, max_c);
    return vec4<f32>(hdr_decompress(out_comp), e_raw.a);
}
