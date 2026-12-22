// Prepended with `common/vol_splat_math.wgsl`.
// Unified Deterministic Translucent & Volumetric Composite Pass (`@workgroup_size(8, 8, 1)`):
// - Fuses unified `vol_splat_hdr` (`(premul_radiance, T_total)`) over `scene_hdr`
// - Writes `VolSplatTransmittance` (15) / `VolSplatOverdraw` (16) diagnostic views.

@group(0) @binding(0) var<uniform> vol_splat_u: VolSplatUniform;
@group(0) @binding(1) var src_a: texture_2d<f32>; // scene_hdr_in
@group(0) @binding(2) var src_b: texture_2d<f32>; // vol_splat_hdr (unified translucent + volumetric)
@group(0) @binding(3) var dst_a: texture_storage_2d<rgba16float, write>; // scene_hdr_out
@group(0) @binding(4) var dst_b: texture_storage_2d<rgba16float, write>; // vol_debug_out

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
    let vs = textureLoad(src_b, px, 0); // rgb = premul radiance, a = transmittance T
    let t_vs = clamp(vs.a, 0.0, 1.0);
    let opacity_vs = 1.0 - t_vs;

    let out_scene_rgb = scene_in.rgb * t_vs + vs.rgb;
    let out_scene_a = max(scene_in.a, opacity_vs);
    textureStore(dst_a, px, vec4<f32>(out_scene_rgb, out_scene_a));

    let dbg = vol_splat_u.counts.w;
    if (dbg == 15u) {
        let col = mix(vec3<f32>(0.07, 0.10, 0.16), vec3<f32>(1.0, 0.92, 0.72), opacity_vs);
        textureStore(dst_b, px, vec4<f32>(col, 1.0));
    } else if (dbg == 16u) {
        let heat = clamp(vs.r * 1.1, 0.0, 1.0);
        textureStore(dst_b, px, vec4<f32>(thermal_ramp(heat), 1.0));
    } else {
        textureStore(dst_b, px, vec4<f32>(vs.rgb, t_vs));
    }
}
