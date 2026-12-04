// Prepended with `common/vol_splat_math.wgsl`.
// Dual-Track Volumetric Fusion & Stochastic 1x/2x2 Resolve Pass (`@workgroup_size(8, 8, 1)`):
// - Entry `cs_vol_splat_stoch_resolve`: resolves 1-SPP or 2x2 4-SPP StochasticSplats into `vol_splat_hdr` (`(in_scatter, T_vol)`)
// - Entry `cs_vol_dual_composite`: fuses Track B (`vol_splat_hdr`) with Track A (`scene_hdr_in`, `smooth_vol_in`)
//   respecting Stylized Pixel (`scene_hdr.a` seam-free quantization) vs HD-2D/True-Color (`smooth_vol` linear HDR),
//   and writes `VolSplatTransmittance` (15) / `VolSplatOverdraw` (16) diagnostic views!

@group(0) @binding(0) var<uniform> vol_splat_u: VolSplatUniform;
@group(0) @binding(1) var src_a: texture_2d<f32>; // stoch_color (resolve) OR scene_hdr_in (composite)
@group(0) @binding(2) var src_b: texture_2d<f32>; // dummy (resolve) OR smooth_vol_in (composite)
@group(0) @binding(3) var src_c: texture_2d<f32>; // dummy (resolve) OR vol_splat_hdr (composite)
@group(0) @binding(4) var dst_a: texture_storage_2d<rgba16float, write>; // vol_splat_hdr (resolve) OR scene_hdr_out (composite)
@group(0) @binding(5) var dst_b: texture_storage_2d<rgba16float, write>; // dummy (resolve) OR smooth_vol_out (composite)
@group(0) @binding(6) var dst_c: texture_storage_2d<rgba16float, write>; // dummy (resolve) OR vol_debug_out (composite)

@compute @workgroup_size(8, 8, 1)
fn cs_vol_splat_stoch_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vw = vol_splat_u.dims.x;
    let vh = vol_splat_u.dims.y;
    if (gid.x >= vw || gid.y >= vh) {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let scale = max(i32(vol_splat_u.dims.z), 1);

    if (scale == 1) {
        let s = textureLoad(src_a, px, 0);
        let hit = clamp(s.a, 0.0, 1.0);
        textureStore(dst_a, px, vec4<f32>(s.rgb * hit, 1.0 - hit));
        return;
    }

    // Unbiased 2x2 (4-SPP) StochasticSplats box estimator:
    // C_hat = (1/4) * sum(hit_k * L_k), T_hat = (1/4) * sum(1 - hit_k)
    let base = px * 2;
    let s00 = textureLoad(src_a, base + vec2<i32>(0, 0), 0);
    let s10 = textureLoad(src_a, base + vec2<i32>(1, 0), 0);
    let s01 = textureLoad(src_a, base + vec2<i32>(0, 1), 0);
    let s11 = textureLoad(src_a, base + vec2<i32>(1, 1), 0);
    let c_sum = s00.rgb * s00.a + s10.rgb * s10.a + s01.rgb * s01.a + s11.rgb * s11.a;
    let h_sum = clamp(s00.a, 0.0, 1.0) + clamp(s10.a, 0.0, 1.0) + clamp(s01.a, 0.0, 1.0) + clamp(s11.a, 0.0, 1.0);
    textureStore(dst_a, px, vec4<f32>(c_sum * 0.25, clamp(1.0 - h_sum * 0.25, 0.0, 1.0)));
}

fn thermal_ramp(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.04, 0.06, 0.14);
    let c1 = vec3<f32>(0.10, 0.55, 0.85);
    let c2 = vec3<f32>(0.95, 0.78, 0.18);
    let c3 = vec3<f32>(1.0, 0.22, 0.12);
    if (t < 0.33) {
        return mix(c0, c1, t / 0.33);
    }
    if (t < 0.66) {
        return mix(c1, c2, (t - 0.33) / 0.33);
    }
    return mix(c2, c3, (t - 0.66) / 0.34);
}

@compute @workgroup_size(8, 8, 1)
fn cs_vol_dual_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vw = vol_splat_u.dims.x;
    let vh = vol_splat_u.dims.y;
    if (gid.x >= vw || gid.y >= vh) {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let scene_in = textureLoad(src_a, px, 0);
    let has_smolder = (vol_splat_u.dims.w & 1u) != 0u;
    let smooth_in = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), textureLoad(src_b, px, 0), has_smolder);
    let vs = textureLoad(src_c, px, 0); // rgb = in_scatter, a = transmittance T_vs
    let t_vs = clamp(vs.a, 0.0, 1.0);
    let opacity_vs = 1.0 - t_vs;

    let is_hd2d = vol_splat_u.params.w > 0.5;
    if (is_hd2d) {
        // HD-2D / True-Color: preserve sharp virtual scene_hdr and combine Track B into smooth_vol!
        textureStore(dst_a, px, scene_in);
        let out_smooth_rgb = smooth_in.rgb * t_vs + vs.rgb;
        let out_smooth_t = smooth_in.a * t_vs;
        textureStore(dst_b, px, vec4<f32>(out_smooth_rgb, out_smooth_t));
    } else {
        // Stylized PBR Pixel: composite Track B directly into scene_hdr before pixel_stylize quantization!
        // Updating scene_hdr.a with volumetric opacity lets pixel_stylize quantize sky-backed clouds cleanly!
        let out_scene_rgb = scene_in.rgb * t_vs + vs.rgb;
        let out_scene_a = max(scene_in.a, opacity_vs);
        textureStore(dst_a, px, vec4<f32>(out_scene_rgb, out_scene_a));
        textureStore(dst_b, px, smooth_in);
    }

    let dbg = vol_splat_u.counts.w;
    if (dbg == 15u) {
        // VolSplatTransmittance: deep slate background -> golden-white optical opacity
        let col = mix(vec3<f32>(0.07, 0.10, 0.16), vec3<f32>(1.0, 0.92, 0.72), opacity_vs);
        textureStore(dst_c, px, vec4<f32>(col, 1.0));
    } else if (dbg == 16u) {
        // VolSplatOverdraw: thermal heatmap of per-pixel volumetric splat overlap
        let heat = clamp(vs.r * 1.1, 0.0, 1.0);
        textureStore(dst_c, px, vec4<f32>(thermal_ramp(heat), 1.0));
    } else {
        textureStore(dst_c, px, vec4<f32>(vs.rgb, t_vs));
    }
}
