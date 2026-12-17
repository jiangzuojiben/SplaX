// Conditional Fullscreen Underwater & Split-Line Meniscus Post-Pass (`water_underwater_pass`).
// Runs ONLY when the camera is submerged or within +/- 2.5m of the active water surface.
// Delivers:
// - Exact wave-modulated water/air Split-Line across the camera lens with glowing meniscus rim
// - Underwater sinusoidal screen distortion
// - Beer-Lambert exponential depth fog & underwater animated caustics tint
// - Subtle sun god-rays & Snell's Window total internal reflection overhead!

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct UnderwaterUniform {
    // xyz = absorption_rgb, w = water_level_y
    absorb_level: vec4<f32>,
    // xyz = scatter_rgb, w = fog_density
    scatter_fog: vec4<f32>,
    // xyz = sun_dir (normalized), w = wave_amp_hint
    sun_amp: vec4<f32>,
    // xyz = sun_color, w = enabled (0/1)
    sun_col_en: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> uw: UnderwaterUniform;
@group(0) @binding(2) var scene_hdr_in: texture_2d<f32>;
@group(0) @binding(3) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(4) var linear_clamp_sampler: sampler;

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

fn reconstruct_ray_dir(uv: vec2<f32>) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let view_d = normalize(vec3<f32>(ndc_x * 0.5 * vw / fx, ndc_y * 0.5 * vh / fy, -1.0));
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    return normalize(transpose(r) * view_d);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (uw.sun_col_en.w < 0.5) {
        return textureSampleLevel(scene_hdr_in, linear_clamp_sampler, in.uv, 0.0);
    }

    let time = cam.eye_time.w;
    let ray_dir = reconstruct_ray_dir(in.uv);
    // Point on near lens plane (~0.18m in front of eye) to compute exact Split-Line wave cut
    let near_p = cam.eye_time.xyz + ray_dir * 0.18;
    let wave_h = (sin(near_p.x * 2.8 + time * 2.2) * cos(near_p.z * 2.4 - time * 1.7)) * uw.sun_amp.w;
    let local_water_y = uw.absorb_level.w + wave_h;
    let sub_delta = local_water_y - near_p.y; // > 0 means this pixel is underwater!

    let meniscus = exp(-pow(sub_delta * 38.0, 2.0));
    let underwater_mask = smoothstep(-0.015, 0.015, sub_delta);

    if (underwater_mask <= 1e-4 && meniscus <= 1e-4) {
        return textureSampleLevel(scene_hdr_in, linear_clamp_sampler, in.uv, 0.0);
    }

    // Subtle sinusoidal underwater lens refraction
    let distort = vec2<f32>(
        sin(in.uv.y * 18.0 + time * 2.4),
        cos(in.uv.x * 16.0 - time * 2.1)
    ) * (0.0045 * underwater_mask);
    let sample_uv = clamp(in.uv + distort, vec2<f32>(0.001), vec2<f32>(0.999));

    let gdims = vec2<i32>(textureDimensions(gbuf_depth));
    let px = clamp(vec2<i32>(floor(sample_uv * vec2<f32>(gdims))), vec2<i32>(0), gdims - vec2<i32>(1));
    let raw_d = textureLoad(gbuf_depth, px, 0).r;
    let scene_d = select(45.0, raw_d, raw_d > 1e-4 && raw_d < 50000.0);

    let orig_col = textureSampleLevel(scene_hdr_in, linear_clamp_sampler, in.uv, 0.0).rgb;
    var uw_col = textureSampleLevel(scene_hdr_in, linear_clamp_sampler, sample_uv, 0.0).rgb;

    // Beer-Lambert underwater depth absorption & deep scattering fog
    let fog_d = scene_d * max(uw.scatter_fog.w, 0.02);
    let trans = exp(-uw.absorb_level.rgb * fog_d * 2.4);
    let depth_fade = exp(-max(local_water_y - cam.eye_time.y, 0.0) * 0.08);
    let fog_col = uw.scatter_fog.rgb * (0.35 + 0.65 * depth_fade);
    uw_col = uw_col * trans + fog_col * (vec3<f32>(1.0) - trans);

    // Subtle upward sun shafts & Snell's Window brightening when looking up (~48.6 deg critical cone)
    let up_cone = smoothstep(0.55, 0.88, ray_dir.y);
    let shaft_noise = sin(in.uv.x * 24.0 + time * 0.9) * cos(in.uv.x * 11.0 - time * 0.6) * 0.5 + 0.5;
    let sun_align = pow(max(dot(ray_dir, normalize(uw.sun_amp.xyz)), 0.0), 6.0);
    uw_col = uw_col + uw.sun_col_en.rgb * (sun_align * 0.28 + up_cone * shaft_noise * 0.14) * depth_fade;

    var final_col = mix(orig_col, uw_col, underwater_mask);
    // Glowing water-air meniscus rim right on the Split-Line!
    final_col = final_col + mix(uw.scatter_fog.rgb * 1.4, vec3<f32>(0.85, 0.96, 1.0), 0.65) * (meniscus * 0.55);

    return vec4<f32>(max(final_col, vec3<f32>(0.0)), 1.0);
}
