// Prepended with `common/pbr_brdf.wgsl`.
// P2: Half-Resolution Glossy Ray-Gaussian Reflection Spatiotemporal Denoiser.
// - `cs_rt_glossy_temporal`: Virtual-reflection-point reprojection (blended with surface velocity by roughness)
//   + depth/normal/roughness disocclusion + 3x3 Karis-compressed neighborhood variance clamping.
// - `cs_rt_glossy_atrous`: Roughness-adaptive 3x3 edge-avoiding À-Trous wavelet filter (2 passes: step 1 & 2).
// - Strictly 0/8 Storage Buffers, 7/16 Sampled Textures, 2/4 Storage Textures (100% WebGPU Core compliant).

struct RtGlossyUniform {
    dims: vec4<f32>,         // [trace_w, trace_h, full_w, full_h]
    params_a: vec4<f32>,     // [splat_scale, inv_splat_scale_sq, max_rough, max_trace_dist]
    counts_flags: vec4<u32>, // [frame_index, bvh_node_count, flags (bit0=active, bit1=hist_valid), total_splats]
    sun_dir_int: vec4<f32>,
    sun_col_step: vec4<f32>, // [sun_color.rgb, atrous_step]
};

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct TemporalUniform {
    prev_unjittered_vp: mat4x4<f32>,
    cur_unjittered_vp: mat4x4<f32>,
    jitter_params: vec4<f32>,
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> gl_u: RtGlossyUniform;
@group(0) @binding(1) var<uniform> cam: CameraUniform;
@group(0) @binding(2) var<uniform> temporal: TemporalUniform;
@group(0) @binding(3) var raw_or_src: texture_2d<f32>;
@group(0) @binding(4) var hist_in: texture_2d<f32>;
@group(0) @binding(5) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(6) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(7) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(8) var gbuf_velocity: texture_2d<f32>;
@group(0) @binding(9) var prev_geom: texture_2d<f32>;
@group(0) @binding(10) var out_rad: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var out_geom: texture_storage_2d<rgba16float, write>;

fn gl_dn_reconstruct_world(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
    let ndc_x = (uv.x * 2.0 - 1.0) - jit_ndc.x;
    let ndc_y = (1.0 - uv.y * 2.0) - jit_ndc.y;
    var view_p: vec3<f32>;
    if (is_ortho) {
        view_p = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -linear_depth);
    } else {
        view_p = vec3<f32>((ndc_x * 0.5 * vw / fx) * linear_depth, (ndc_y * 0.5 * vh / fy) * linear_depth, -linear_depth);
    }
    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let t = cam.view[3].xyz;
    return transpose(r) * (view_p - t);
}

fn gl_compress(c: vec3<f32>) -> vec3<f32> {
    let m = max(max(c.r, c.g), c.b);
    return c / (1.0 + m);
}

fn gl_decompress(c: vec3<f32>) -> vec3<f32> {
    let m = min(max(max(c.r, c.g), c.b), 0.985);
    return c / max(1.0 - m, 0.015);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_glossy_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(gl_u.dims.x), i32(gl_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }
    let full_dims = vec2<i32>(i32(gl_u.dims.z), i32(gl_u.dims.w));
    let is_full = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let full_px = select(clamp(hpx * 2, vec2<i32>(0), full_dims - vec2<i32>(1)), hpx, is_full);

    let raw_s = textureLoad(raw_or_src, hpx, 0);
    let depth = textureLoad(gbuf_depth, full_px, 0).r;
    let oct_n = textureLoad(gbuf_normal, full_px, 0).xy;
    let rough = clamp(f32(textureLoad(gbuf_pbr, full_px, 0).r) / 255.0, 0.04, 1.0);
    let max_rough = clamp(gl_u.params_a.z, 0.05, 0.75);

    if (depth >= 50000.0 || rough >= max_rough) {
        textureStore(out_rad, hpx, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        textureStore(out_geom, hpx, vec4<f32>(61440.0, 0.0, 0.0, 0.0));
        return;
    }

    let hist_valid = (gl_u.counts_flags.z & 2u) != 0u;
    if (!hist_valid) {
        textureStore(out_rad, hpx, vec4<f32>(raw_s.rgb, 1.0));
        textureStore(out_geom, hpx, vec4<f32>(depth, oct_n.x, oct_n.y, 1.0));
        return;
    }

    // 3x3 neighborhood stats in Karis-compressed space
    var mean_c = vec3<f32>(0.0);
    var m2_c = vec3<f32>(0.0);
    var cnt = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let np = clamp(hpx + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
            let sc = gl_compress(max(textureLoad(raw_or_src, np, 0).rgb, vec3<f32>(0.0)));
            mean_c = mean_c + sc;
            m2_c = m2_c + sc * sc;
            cnt = cnt + 1.0;
        }
    }
    mean_c = mean_c / cnt;
    let std_c = sqrt(max(m2_c / cnt - mean_c * mean_c, vec3<f32>(0.0)));

    let uv = (vec2<f32>(hpx) + vec2<f32>(0.5)) / vec2<f32>(half_dims);
    let vel_surf = textureLoad(gbuf_velocity, full_px, 0).xy;
    var prev_uv = uv - vel_surf;

    // Virtual reflection point reprojection for smooth specular mirrors (reduces reflection ghosting!)
    if (raw_s.a > 0.05 && rough < 0.28 && temporal.flags.x != 0u) {
        let world_pos = gl_dn_reconstruct_world(uv, depth);
        let view_vec = world_pos - cam.eye_time.xyz;
        let view_len = max(length(view_vec), 1e-4);
        let virtual_wp = world_pos + (view_vec / view_len) * raw_s.a;
        let pclip = temporal.prev_unjittered_vp * vec4<f32>(virtual_wp, 1.0);
        if (abs(pclip.w) > 1e-5) {
            let pndc = pclip.xy / pclip.w;
            let virt_uv = vec2<f32>(pndc.x * 0.5 + 0.5, 0.5 - pndc.y * 0.5);
            let virt_w = 1.0 - smoothstep(0.05, 0.28, rough);
            prev_uv = mix(prev_uv, virt_uv, virt_w);
        }
    }

    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        textureStore(out_rad, hpx, vec4<f32>(raw_s.rgb, 1.0));
        textureStore(out_geom, hpx, vec4<f32>(depth, oct_n.x, oct_n.y, 1.0));
        return;
    }

    let ppx = clamp(vec2<i32>(floor(prev_uv * vec2<f32>(half_dims))), vec2<i32>(0), half_dims - vec2<i32>(1));
    let pg = textureLoad(prev_geom, ppx, 0);
    let prev_d = pg.x;
    let prev_n = decode_octahedral_normal(pg.yz);
    let cur_n = decode_octahedral_normal(oct_n);
    let d_rel = abs(depth - prev_d) / max(depth, 0.25);
    let n_dot = dot(cur_n, prev_n);

    if (prev_d >= 50000.0 || d_rel > 0.08 || n_dot < 0.85) {
        textureStore(out_rad, hpx, vec4<f32>(raw_s.rgb, 1.0));
        textureStore(out_geom, hpx, vec4<f32>(depth, oct_n.x, oct_n.y, 1.0));
        return;
    }

    let prev_accum = clamp(pg.w, 1.0, 24.0);
    let next_accum = min(prev_accum + 1.0, 24.0);
    let hist_rgb = max(textureLoad(hist_in, ppx, 0).rgb, vec3<f32>(0.0));
    let hist_c = gl_compress(hist_rgb);
    let gamma = mix(1.4, 2.1, smoothstep(0.05, 0.35, rough));
    let clamped_hist_c = clamp(hist_c, max(mean_c - std_c * gamma, vec3<f32>(0.0)), mean_c + std_c * gamma);
    let cur_c = gl_compress(max(raw_s.rgb, vec3<f32>(0.0)));
    let alpha_w = max(1.0 / next_accum, mix(0.14, 0.06, smoothstep(0.05, 0.35, rough)));
    let blended_rgb = gl_decompress(mix(clamped_hist_c, cur_c, alpha_w));

    textureStore(out_rad, hpx, vec4<f32>(max(blended_rgb, vec3<f32>(0.0)), 1.0));
    textureStore(out_geom, hpx, vec4<f32>(depth, oct_n.x, oct_n.y, next_accum));
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_glossy_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<i32>(i32(gl_u.dims.x), i32(gl_u.dims.y));
    let hpx = vec2<i32>(gid.xy);
    if (hpx.x >= half_dims.x || hpx.y >= half_dims.y) {
        return;
    }
    let full_dims = vec2<i32>(i32(gl_u.dims.z), i32(gl_u.dims.w));
    let is_full = (half_dims.x == full_dims.x && half_dims.y == full_dims.y);
    let full_px = select(clamp(hpx * 2, vec2<i32>(0), full_dims - vec2<i32>(1)), hpx, is_full);

    let center = textureLoad(raw_or_src, hpx, 0);
    let depth = textureLoad(gbuf_depth, full_px, 0).r;
    let rough = clamp(f32(textureLoad(gbuf_pbr, full_px, 0).r) / 255.0, 0.04, 1.0);
    let max_rough = clamp(gl_u.params_a.z, 0.05, 0.75);

    if (depth >= 50000.0 || rough >= max_rough || center.a < 0.01) {
        textureStore(out_rad, hpx, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    // Preserve razor-sharp mirror reflections (skip wide blur when rough <= 0.06)
    if (rough <= 0.06) {
        textureStore(out_rad, hpx, center);
        return;
    }

    let n_c = decode_octahedral_normal(textureLoad(gbuf_normal, full_px, 0).xy);
    let step_i = max(i32(round(gl_u.sun_col_step.w)), 1);
    let n_pow = mix(96.0, 24.0, smoothstep(0.06, 0.40, rough));
    let d_sigma = max(depth * 0.045, 0.02);

    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let ky = select(0.25, 0.5, dy == 0);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let kx = select(0.25, 0.5, dx == 0);
            let np = clamp(hpx + vec2<i32>(dx * step_i, dy * step_i), vec2<i32>(0), half_dims - vec2<i32>(1));
            let n_full = select(clamp(np * 2, vec2<i32>(0), full_dims - vec2<i32>(1)), np, is_full);
            let s = textureLoad(raw_or_src, np, 0);
            if (s.a < 0.01) {
                continue;
            }
            let nd = textureLoad(gbuf_depth, n_full, 0).r;
            let nn = decode_octahedral_normal(textureLoad(gbuf_normal, n_full, 0).xy);
            let nr = clamp(f32(textureLoad(gbuf_pbr, n_full, 0).r) / 255.0, 0.04, 1.0);
            let w_d = exp(-abs(depth - nd) / d_sigma);
            let w_n = pow(max(dot(n_c, nn), 0.0), n_pow);
            let w_r = exp(-abs(rough - nr) * 12.0);
            let w = kx * ky * w_d * w_n * w_r;
            sum_rgb = sum_rgb + s.rgb * w;
            sum_w = sum_w + w;
        }
    }
    let out_c = select(center.rgb, sum_rgb / max(sum_w, 1e-4), sum_w > 1e-4);
    textureStore(out_rad, hpx, vec4<f32>(max(out_c, vec3<f32>(0.0)), center.a));
}
