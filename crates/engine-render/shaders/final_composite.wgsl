// Output-Resolution Final Tonemap & PostFX Composite Pass
// - Exact Nearest-Neighbor sampling of `stylized_virtual` (razor-sharp pixel grid at any pixel_scale!)
// - Dual-mode Bloom composite: PixelGrid-snapped OR smooth FullRes HD-2D optical Bloom
// - In `Hd2dPbr` mode: adds HDR Bloom then maps through UE 5.9 32^3 3D Grading + Tonemap LUT!
// - Lens PostFX: Chromatic Aberration, Unsharp Mask Sharpen, Vignette, Blue-Noise Film Grain
// - Display Encoding: Automatic sRGB OETF on non-sRGB swapchains + 8-bit Triangular-PDF Dither Fix

struct FinalCompositeUniform {
    params_a: vec4<f32>, // x = bloom_intensity, y = vignette_intensity, z = chromatic_aberration, w = sharpen_strength
    params_b: vec4<f32>, // x = film_grain, y = apply_srgb_oetf, z = dither_8bit, w = frame_seed
    dims: vec4<f32>,     // xy = virtual_w, virtual_h; zw = output_w, output_h
    flags: vec4<u32>,    // x = pipeline_mode (0=StylizedHdrToPixel, 1=Hd2dPbr), y = bloom_space (0=PixelGrid, 1=FullRes), z = bloom_active, w = smooth_vol_active
};

@group(0) @binding(0) var<uniform> comp_u: FinalCompositeUniform;
@group(0) @binding(1) var stylized_virtual: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var color_lut_3d: texture_3d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var blue_noise_tex: texture_2d<f32>;
@group(0) @binding(6) var smooth_vol_tex: texture_2d<f32>;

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

const LUT_LOG_GREY: f32 = 444.0 / 1023.0;
const LUT_STOPS: f32 = 14.0;
const LUT_LIN_MIN: f32 = 0.002667978;

fn sample_color_lut_3d(lin_hdr: vec3<f32>) -> vec3<f32> {
    let v = (max(lin_hdr, vec3<f32>(0.0)) + vec3<f32>(LUT_LIN_MIN)) / 0.18;
    let log_c = clamp(log2(max(v, vec3<f32>(1e-6))) / LUT_STOPS + vec3<f32>(LUT_LOG_GREY), vec3<f32>(0.0), vec3<f32>(1.0));
    let uvw = (log_c * 31.0 + vec3<f32>(0.5)) / 32.0;
    return textureSampleLevel(color_lut_3d, linear_sampler, uvw, 0.0).rgb;
}

fn load_virtual_nearest(uv: vec2<f32>, vdims: vec2<i32>) -> vec3<f32> {
    let px = clamp(vec2<i32>(floor(uv * vec2<f32>(vdims))), vec2<i32>(0), vdims - vec2<i32>(1));
    return textureLoad(stylized_virtual, px, 0).rgb;
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(c.r),
        linear_to_srgb_channel(c.g),
        linear_to_srgb_channel(c.b)
    );
}

// Triangular-PDF noise in [-1, 1] from 2 spatially offset blue-noise samples (UE 5.9 PostProcessTonemap.usf)
fn triangular_dither(out_px: vec2<i32>) -> f32 {
    let n1 = textureLoad(blue_noise_tex, out_px & vec2<i32>(63), 0).r;
    let n2 = textureLoad(blue_noise_tex, (out_px + vec2<i32>(37, 17)) & vec2<i32>(63), 0).r;
    return n1 - n2;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let vdims = vec2<i32>(textureDimensions(stylized_virtual, 0));
    let out_px = vec2<i32>(floor(in.pos.xy));

    // 1. Exact Nearest-Neighbor virtual pixel sample (+ optional radial Chromatic Aberration)
    let ca = comp_u.params_a.z;
    var base_col: vec3<f32>;
    if (ca > 1e-4) {
        let delta = (in.uv - vec2<f32>(0.5)) * (ca * 0.004);
        let r = load_virtual_nearest(in.uv + delta, vdims).r;
        let g = load_virtual_nearest(in.uv, vdims).g;
        let b = load_virtual_nearest(in.uv - delta, vdims).b;
        base_col = vec3<f32>(r, g, b);
    } else {
        base_col = load_virtual_nearest(in.uv, vdims);
    }

    // 2. Optional Unsharp-Mask Sharpen (virtual pixel neighborhood)
    let sharpen = comp_u.params_a.w;
    if (sharpen > 1e-4) {
        let vpx = clamp(vec2<i32>(floor(in.uv * vec2<f32>(vdims))), vec2<i32>(0), vdims - vec2<i32>(1));
        let n0 = textureLoad(stylized_virtual, clamp(vpx + vec2<i32>( 1,  0), vec2<i32>(0), vdims - vec2<i32>(1)), 0).rgb;
        let n1 = textureLoad(stylized_virtual, clamp(vpx + vec2<i32>(-1,  0), vec2<i32>(0), vdims - vec2<i32>(1)), 0).rgb;
        let n2 = textureLoad(stylized_virtual, clamp(vpx + vec2<i32>( 0,  1), vec2<i32>(0), vdims - vec2<i32>(1)), 0).rgb;
        let n3 = textureLoad(stylized_virtual, clamp(vpx + vec2<i32>( 0, -1), vec2<i32>(0), vdims - vec2<i32>(1)), 0).rgb;
        let blur = (n0 + n1 + n2 + n3) * 0.25;
        base_col = max(base_col + (base_col - blur) * sharpen, vec3<f32>(0.0));
    }

    // 3. Bloom Composite (`PixelGrid` snapped vs `FullRes` smooth HD-2D optical Bloom)
    var bloom_col = vec3<f32>(0.0);
    if (comp_u.flags.z != 0u && comp_u.params_a.x > 1e-4) {
        var b_uv = in.uv;
        if (comp_u.flags.y == 0u) {
            // PixelGrid space: snap Bloom sampling to virtual pixel centers!
            b_uv = (floor(in.uv * comp_u.dims.xy) + vec2<f32>(0.5)) / max(comp_u.dims.xy, vec2<f32>(1.0));
        }
        bloom_col = textureSampleLevel(bloom_tex, linear_sampler, b_uv, 0.0).rgb * comp_u.params_a.x;
    }

    // 3B. Optional SmoothHdr Smolder Volume Overlay (HD-2D smooth smoke/fire bilinearly composited!)
    var smooth_vol = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (comp_u.flags.w != 0u) {
        smooth_vol = textureSampleLevel(smooth_vol_tex, linear_sampler, in.uv, 0.0);
    }

    // 4. Pipeline Mode Tonemapping:
    //    - `Hd2dPbr` (1): composite SmoothHdr volumes + HDR Bloom BEFORE 32^3 Grading/Tonemap LUT!
    //    - `StylizedHdrToPixel` (0): `stylized_virtual` is already LUT-mapped + quantized SDR;
    //      any per-volume `SmoothHdr` override gets LUT-mapped cleanly and composited via transmittance!
    var lin_sdr: vec3<f32>;
    if (comp_u.flags.x == 1u) {
        let hdr_with_vol = max(base_col * smooth_vol.a + smooth_vol.rgb + bloom_col, vec3<f32>(0.0));
        lin_sdr = sample_color_lut_3d(hdr_with_vol);
    } else {
        var col = base_col;
        if (comp_u.flags.w != 0u && (smooth_vol.a < 0.999 || dot(smooth_vol.rgb, vec3<f32>(1.0)) > 1e-4)) {
            let vol_sdr = sample_color_lut_3d(max(smooth_vol.rgb, vec3<f32>(0.0)));
            col = col * smooth_vol.a + vol_sdr;
        }
        lin_sdr = clamp(col + bloom_col, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 5. Lens Vignette
    let vig = comp_u.params_a.y;
    if (vig > 1e-4) {
        let d = (in.uv - vec2<f32>(0.5)) * 2.0;
        let r2 = dot(d, d);
        let vig_atten = clamp(1.0 - r2 * (0.35 * vig), 0.15, 1.0);
        lin_sdr = lin_sdr * (vig_atten * vig_atten);
    }

    // 6. Optional Film Grain
    let grain = comp_u.params_b.x;
    if (grain > 1e-4) {
        let g_seed = i32(comp_u.params_b.w) * 13;
        let gn = textureLoad(blue_noise_tex, (out_px + vec2<i32>(g_seed, g_seed * 3)) & vec2<i32>(63), 0).r - 0.5;
        lin_sdr = clamp(lin_sdr + vec3<f32>(gn * grain * 0.15), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 7. Display OETF (for non-sRGB swapchains) & 8-bit Triangular-PDF Dither Fix
    let apply_oetf = comp_u.params_b.y > 0.5;
    let dither_on = comp_u.params_b.z > 0.5;
    let dither_val = select(0.0, triangular_dither(out_px) / 255.0, dither_on);

    if (apply_oetf) {
        let srgb = clamp(linear_to_srgb(lin_sdr) + vec3<f32>(dither_val), vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(srgb, 1.0);
    }
    // Hardware sRGB target converts linear -> sRGB; apply tiny linear-domain dither scaled for smooth darks
    let out_lin = clamp(lin_sdr + vec3<f32>(dither_val * 0.25), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(out_lin, 1.0);
}
