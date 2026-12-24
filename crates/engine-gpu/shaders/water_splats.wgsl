// Unified GPU Water Surface Splat Emitter (`GpuWaterSplats`).
// Emits Track A `SHADING_CLEAR_COAT` world-space 3D Gaussian Splats zero-copy into
// `GpuSplatPool::live_splats_buf` for Ocean (Clipmap rings reading 3-Cascade `GpuOceanFft`),
// Lake/Pond (bounded XZ/circular grid), and 3D Sloping River (spline LUT).
// Strictly <= 2/8 Storage Buffers, <= 4/16 Textures, <= 2 Samplers (WebGPU Core compliant).

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct WaterSplatsUniform {
    cam_time: vec4<f32>,           // xyz = cam_pos, w = elapsed_time
    body_origin_y: vec4<f32>,      // x = center_x, y = water_y, z = center_z, w = default_depth
    extents_step: vec4<f32>,       // x = size_x_or_river_len, y = size_z, z = inner_step, w = flow_speed
    terrain_min_size: vec4<f32>,   // xy = world_min_xz, zw = world_size_xz
    fft_lengths_scale: vec4<f32>,  // xyz = [L0, L1, L2], w = wave_scale
    shallow_rgb_clarity: vec4<f32>,// rgb = 0..255, w = optical_clarity
    deep_rgb_scale: vec4<f32>,     // rgb = 0..255, w = splat_scale
    foam_rgb_strength: vec4<f32>,  // rgb = 0..255, w = foam_strength
    absorption_ripple: vec4<f32>,  // xyz = absorption_rgb, w = ripple_strength
    layout_a: vec4<u32>,           // x = slice_offset, y = slice_capacity, z = mode (0=Ocean,1=Lake,2=River), w = rg_or_gx_or_along
    layout_b: vec4<u32>,           // x = rings_or_gz_or_across, y = lut_offset, z = lut_len, w = flags
    kind_mat: vec4<u32>,           // x = kind_id, y = mat_slot, z = river_flow_angle_bits, w = pad
    _pad0: vec4<u32>,
    _pad1: vec4<u32>,
    _pad2: vec4<u32>,
    _pad3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: WaterSplatsUniform;
@group(0) @binding(1) var fft_disp_tex: texture_2d_array<f32>;
@group(0) @binding(2) var fft_norm_tex: texture_2d_array<f32>;
@group(0) @binding(3) var terrain_hn_tex: texture_2d<f32>;
@group(0) @binding(4) var terrain_bf_tex: texture_2d<f32>;
@group(0) @binding(5) var repeat_sampler: sampler;
@group(0) @binding(6) var clamp_sampler: sampler;
@group(0) @binding(7) var<storage, read> river_lut: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> live_splats: array<SplatGpu>;

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + vec2<f32>(45.32));
    return fract(r.x * r.y);
}

fn value_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn pack_rgb_ramp(rgb: vec3<f32>, ramp_id: u32) -> f32 {
    let r = u32(clamp(round(rgb.x), 0.0, 255.0));
    let g = u32(clamp(round(rgb.y), 0.0, 255.0));
    let b = u32(clamp(round(rgb.z), 0.0, 255.0));
    let bits = r | (g << 8u) | (b << 16u) | ((ramp_id & 0xFFu) << 24u);
    return bitcast<f32>(bits);
}

fn pack_kind_footprint_mat(kind_id: u32, footprint: u32, seed: u32, mat_slot: u32) -> f32 {
    let fp = footprint & 0x7u;
    let sr = seed & 0x3u;
    let lo5 = mat_slot & 0x1Fu;
    let hi6 = (mat_slot >> 5u) & 0x3Fu;
    let bits = (kind_id & 0xFFFFu) | (fp << 16u) | (lo5 << 19u) | (sr << 24u) | (hi6 << 26u);
    return bitcast<f32>(bits);
}

fn pack_normal_static(n: vec3<f32>) -> f32 {
    let nn = normalize(n);
    let nx = u32(i32(round(clamp(nn.x, -1.0, 1.0) * 127.0)) & 0xFF);
    let ny = u32(i32(round(clamp(nn.y, -1.0, 1.0) * 127.0)) & 0xFF);
    let nz = u32(i32(round(clamp(nn.z, -1.0, 1.0) * 127.0)) & 0xFF);
    let bits = nx | (ny << 8u) | (nz << 16u);
    return bitcast<f32>(bits);
}

fn build_cov_basis_axes(t1: vec3<f32>, t2: vec3<f32>, n: vec3<f32>, r1: f32, r2: f32, r_norm: f32) -> array<f32, 6> {
    let s1 = r1 * r1;
    let s2 = r2 * r2;
    let s3 = r_norm * r_norm;
    let c00 = t1.x * t1.x * s1 + t2.x * t2.x * s2 + n.x * n.x * s3;
    let c01 = t1.x * t1.y * s1 + t2.x * t2.y * s2 + n.x * n.y * s3;
    let c02 = t1.x * t1.z * s1 + t2.x * t2.z * s2 + n.x * n.z * s3;
    let c11 = t1.y * t1.y * s1 + t2.y * t2.y * s2 + n.y * n.y * s3;
    let c12 = t1.y * t1.z * s1 + t2.y * t2.z * s2 + n.y * n.z * s3;
    let c22 = t1.z * t1.z * s1 + t2.z * t2.z * s2 + n.z * n.z * s3;
    return array<f32, 6>(c00, c01, c02, c11, c12, c22);
}

fn build_cov_isotropic(n: vec3<f32>, r_tan: f32, r_norm: f32) -> array<f32, 6> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
    let t1 = normalize(cross(up, n));
    let t2 = cross(n, t1);
    return build_cov_basis_axes(t1, t2, n, r_tan, r_tan, r_norm);
}

fn write_dead_splat(dst_idx: u32) {
    live_splats[dst_idx] = SplatGpu(
        vec4<f32>(0.0, -1e6, 0.0, 0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
    );
}

struct FftSample {
    disp: vec3<f32>,
    norm_xz: vec2<f32>,
    foam: f32,
};

fn sample_fft_ocean(wxz: vec2<f32>, mip: f32, cascades: u32, detail_atten: f32) -> FftSample {
    var disp = vec3<f32>(0.0);
    var nxz = vec2<f32>(0.0);
    var foam = 0.0;

    let l0 = max(u.fft_lengths_scale.x, 4.0);
    let uv0 = fract(wxz / l0);
    let d0 = textureSampleLevel(fft_disp_tex, repeat_sampler, uv0, 0, clamp(mip * 0.5, 0.0, 4.0));
    let n0 = textureSampleLevel(fft_norm_tex, repeat_sampler, uv0, 0, clamp(mip * 0.5, 0.0, 4.0));
    disp = disp + d0.xyz;
    nxz = nxz + n0.xy;
    foam = max(foam, n0.z);

    if (cascades >= 2u && detail_atten > 0.02) {
        let l1 = max(u.fft_lengths_scale.y, 2.0);
        let uv1 = fract(wxz / l1);
        let d1 = textureSampleLevel(fft_disp_tex, repeat_sampler, uv1, 1, clamp(mip * 0.7, 0.0, 4.0));
        let n1 = textureSampleLevel(fft_norm_tex, repeat_sampler, uv1, 1, clamp(mip * 0.7, 0.0, 4.0));
        disp = disp + d1.xyz * (0.65 * detail_atten);
        nxz = nxz + n1.xy * (0.75 * detail_atten);
        foam = max(foam, n1.z * (0.85 * detail_atten));
    }

    if (cascades >= 3u && detail_atten > 0.12) {
        let l2 = max(u.fft_lengths_scale.z, 1.0);
        let uv2 = fract(wxz / l2);
        let d2 = textureSampleLevel(fft_disp_tex, repeat_sampler, uv2, 2, clamp(mip, 0.0, 4.0));
        let n2 = textureSampleLevel(fft_norm_tex, repeat_sampler, uv2, 2, clamp(mip, 0.0, 4.0));
        disp = disp + d2.xyz * (0.35 * detail_atten);
        nxz = nxz + n2.xy * (0.60 * detail_atten);
        foam = max(foam, n2.z * (0.60 * detail_atten));
    }

    return FftSample(disp, nxz, foam);
}

@compute @workgroup_size(64)
fn cs_water_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    let cap = u.layout_a.y;
    if (slot >= cap) {
        return;
    }
    let dst_idx = u.layout_a.x + slot;
    if (dst_idx >= arrayLength(&live_splats)) {
        return;
    }

    let mode = u.layout_a.z;
    let flags = u.layout_b.w;
    let has_terrain = (flags & 1u) != 0u;
    let has_fft = (flags & 2u) != 0u;
    let circular = (flags & 4u) != 0u;
    let cull_under_terrain = (flags & 8u) != 0u;
    let enable_foam = (flags & 16u) != 0u;
    let fft_cascades = max((flags >> 8u) & 0xFFu, 1u);
    let terrain_max_mip = f32(max((flags >> 16u) & 0xFFu, 1u) - 1u);
    let footprint = (flags >> 24u) & 0x7u;

    let time = u.cam_time.w;
    let wave_scale = u.fft_lengths_scale.w;
    let splat_scale = max(u.deep_rgb_scale.w, 0.25);

    var pos = vec3<f32>(0.0);
    var surf_n = vec3<f32>(0.0, 1.0, 0.0);
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    var t2 = vec3<f32>(0.0, 0.0, 1.0);
    var r1 = 0.4;
    var r2 = 0.4;
    var r_norm = 0.04;
    var mip_hint = 0.0;
    var water_step = 0.5;
    var water_morph = 0.0;
    var detail_atten = 1.0;
    var slope_foam = 0.0;
    var bank_foam = 0.0;
    var edge_alpha = 1.0;

    if (mode == 0u) {
        // Mode 0: Camera-centered concentric Ocean Clipmap rings
        let rg = max(u.layout_a.w, 16u);
        let rings = max(u.layout_b.x, 1u);
        let half_rg = rg / 2u;
        let ring_cells = rg * rg;
        if (slot >= rings * ring_cells) {
            write_dead_splat(dst_idx);
            return;
        }
        let ring_idx = slot / ring_cells;
        let local_idx = slot - ring_idx * ring_cells;
        let gx = local_idx % rg;
        let gz = local_idx / rg;

        let q = rg / 4u;
        if (ring_idx > 0u && gx >= q && gx < (rg - q) && gz >= q && gz < (rg - q)) {
            write_dead_splat(dst_idx);
            return;
        }

        let step_sz = max(u.extents_step.z, 0.08) * f32(1u << ring_idx);
        let snap_step = step_sz * 2.0;
        let cam_snapped_x = floor(u.cam_time.x / snap_step + 0.5) * snap_step;
        let cam_snapped_z = floor(u.cam_time.z / snap_step + 0.5) * snap_step;

        let off_x = (f32(gx) - f32(half_rg) + 0.5) * step_sz;
        let off_z = (f32(gz) - f32(half_rg) + 0.5) * step_sz;
        let wx = cam_snapped_x + off_x;
        let wz = cam_snapped_z + off_z;

        let ring_half_extent = f32(half_rg) * step_sz;
        let max_coord = max(abs(off_x), abs(off_z)) / max(ring_half_extent, 1e-4);
        let morph = select(smoothstep(0.78, 0.98, max_coord), 0.0, ring_idx + 1u >= rings);

        mip_hint = f32(ring_idx) * 0.75 + morph * 0.65;
        water_step = step_sz;
        water_morph = morph;
        detail_atten = clamp(1.0 - f32(ring_idx) * 0.22, 0.15, 1.0);

        pos = vec3<f32>(wx, u.body_origin_y.y, wz);
        let base_r = step_sz * 0.86 * splat_scale * mix(1.0, 1.32, morph);
        r1 = base_r;
        r2 = base_r;
        r_norm = max(step_sz * 0.07, 0.025);
    } else if (mode == 1u) {
        // Mode 1: Bounded Lake / Pond / Canal surface
        let gx_cnt = max(u.layout_a.w, 4u);
        let gz_cnt = max(u.layout_b.x, 4u);
        if (slot >= gx_cnt * gz_cnt) {
            write_dead_splat(dst_idx);
            return;
        }
        let gx = slot % gx_cnt;
        let gz = slot / gx_cnt;
        let ux = (f32(gx) + 0.5) / f32(gx_cnt) - 0.5;
        let uz = (f32(gz) + 0.5) / f32(gz_cnt) - 0.5;
        if (circular && (ux * ux + uz * uz) > 0.252) {
            write_dead_splat(dst_idx);
            return;
        }
        let wx = u.body_origin_y.x + ux * u.extents_step.x;
        let wz = u.body_origin_y.z + uz * u.extents_step.y;
        pos = vec3<f32>(wx, u.body_origin_y.y, wz);
        let sx = u.extents_step.x / f32(gx_cnt);
        let sz = u.extents_step.y / f32(gz_cnt);
        water_step = max(sx, sz);
        water_morph = 0.0;
        r1 = sx * 0.88 * splat_scale;
        r2 = sz * 0.88 * splat_scale;
        r_norm = max(max(sx, sz) * 0.08, 0.02);
        detail_atten = 0.45;
    } else {
        // Mode 2: 3D Sloping River Spline Ribbon
        let along_cnt = max(u.layout_a.w, 4u);
        let across_cnt = max(u.layout_b.x, 3u);
        if (slot >= along_cnt * across_cnt || u.layout_b.z < 2u) {
            write_dead_splat(dst_idx);
            return;
        }
        let ui = slot / across_cnt;
        let vi = slot % across_cnt;
        let t_u = (f32(ui) + 0.5) / f32(along_cnt);
        let v_norm = ((f32(vi) + 0.5) / f32(across_cnt)) * 2.0 - 1.0;

        let lut_len = u.layout_b.z;
        let f_idx = t_u * f32(lut_len - 1u);
        let i0 = min(u32(floor(f_idx)), lut_len - 1u);
        let i1 = min(i0 + 1u, lut_len - 1u);
        let frac = f_idx - f32(i0);
        let base_lut = u.layout_b.y;
        let a_pw = river_lut[base_lut + i0 * 2u];
        let a_ts = river_lut[base_lut + i0 * 2u + 1u];
        let b_pw = river_lut[base_lut + i1 * 2u];
        let b_ts = river_lut[base_lut + i1 * 2u + 1u];

        let center_p = mix(a_pw.xyz, b_pw.xyz, frac);
        let hw = max(mix(a_pw.w, b_pw.w, frac), 0.25);
        let raw_tan = mix(a_ts.xyz, b_ts.xyz, frac);
        let tan_len = length(raw_tan);
        let tangent = select(vec3<f32>(0.0, 0.0, 1.0), raw_tan / tan_len, tan_len > 1e-4);
        let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(tangent.y) < 0.96);
        let right = normalize(cross(tangent, up_ref));
        surf_n = normalize(cross(right, tangent));
        t1 = tangent;
        t2 = right;

        pos = center_p + right * (v_norm * hw);
        let flow_spd = mix(a_ts.w, b_ts.w, frac);
        let stream_dist = t_u * max(u.extents_step.x, 4.0) - time * flow_spd;
        let streak = sin(stream_dist * 1.85 + v_norm * 4.5) * 0.5 + 0.5;
        let ripple_h = (value_noise2(vec2<f32>(stream_dist * 0.8, v_norm * 3.2)) - 0.5) * 0.09;
        pos = pos + surf_n * ripple_h;

        let step_along = max(u.extents_step.x, 4.0) / f32(along_cnt);
        let step_across = (hw * 2.0) / f32(across_cnt);
        r1 = step_along * 0.92 * splat_scale;
        r2 = step_across * 0.90 * splat_scale;
        r_norm = max(min(step_along, step_across) * 0.12, 0.025);

        slope_foam = smoothstep(0.05, 0.35, abs(tangent.y)) * 0.72 + streak * 0.16;
        bank_foam = smoothstep(0.76, 1.0, abs(v_norm)) * 0.55;
        edge_alpha = mix(0.97, 0.84, smoothstep(0.84, 1.0, abs(v_norm)));
        detail_atten = 0.28;
    }

    // Terrain depth & shoreline culling
    var water_depth = u.body_origin_y.w;
    var shore_foam = 0.0;
    if (has_terrain && mode != 2u) {
        let tuv = (pos.xz - u.terrain_min_size.xy) / max(u.terrain_min_size.zw, vec2<f32>(1e-3));
        if (tuv.x >= 0.0 && tuv.x <= 1.0 && tuv.y >= 0.0 && tuv.y <= 1.0) {
            let thn_dims = max(textureDimensions(terrain_hn_tex, 0), vec2<u32>(1u));
            let thn_dims_f = vec2<f32>(thn_dims);
            let thn_cells = vec2<f32>(thn_dims - vec2<u32>(1u));
            let tuv_aligned = (tuv * thn_cells + vec2<f32>(0.5)) / thn_dims_f;
            let terrain_density = thn_cells / max(u.terrain_min_size.zw, vec2<f32>(1e-3));
            let terrain_span = water_step * max(terrain_density.x, terrain_density.y);
            let terrain_mip = clamp(log2(max(terrain_span, 1e-6)) + water_morph, 0.0, terrain_max_mip);
            let hn = textureSampleLevel(terrain_hn_tex, clamp_sampler, tuv_aligned, terrain_mip);
            let bf = textureSampleLevel(terrain_bf_tex, clamp_sampler, tuv_aligned, terrain_mip);
            water_depth = pos.y - hn.r;
            if (cull_under_terrain && water_depth < -0.18) {
                write_dead_splat(dst_idx);
                return;
            }
            if (water_depth < 0.08) {
                edge_alpha = edge_alpha * smoothstep(-0.18, 0.08, water_depth);
            }
            let lap = sin(pos.x * 1.45 + time * 2.1) * cos(pos.z * 1.25 - time * 1.7) * 0.08;
            let eff_d = max(water_depth + lap, 0.0);
            shore_foam = smoothstep(0.55, 0.02, eff_d) * 0.72 * clamp(1.0 - bf.g * 0.15, 0.4, 1.0);
        }
    }

    // FFT / ripple displacement & wave normals
    var fft_foam = 0.0;
    if (has_fft && wave_scale > 1e-4) {
        let fft = sample_fft_ocean(pos.xz, mip_hint, fft_cascades, detail_atten);
        if (mode == 0u) {
            let damp = select(1.0, smoothstep(-0.08, 1.4, water_depth), has_terrain);
            pos = pos + fft.disp * (wave_scale * damp);
            let n_fft = normalize(vec3<f32>(fft.norm_xz.x * damp, 1.0, fft.norm_xz.y * damp));
            surf_n = n_fft;
            fft_foam = fft.foam * damp;
        } else {
            let rip = u.absorption_ripple.w * wave_scale;
            let dist_c = length(pos.xz - u.body_origin_y.xz);
            let ring_w = sin(dist_c * 2.1 - time * 3.4) * exp(-dist_c * 0.08);
            let ring_g = normalize(vec2<f32>(pos.x - u.body_origin_y.x, pos.z - u.body_origin_y.z) + vec2<f32>(1e-4));
            pos.y = pos.y + fft.disp.y * (0.22 * rip) + ring_w * 0.04;
            surf_n = normalize(
                surf_n
                    + vec3<f32>(fft.norm_xz.x, 0.0, fft.norm_xz.y) * (0.48 * rip)
                    + vec3<f32>(ring_g.x, 0.0, ring_g.y) * (cos(dist_c * 2.1 - time * 3.4) * exp(-dist_c * 0.08) * 0.14)
            );
            fft_foam = max(fft.foam * 0.40, max(ring_w, 0.0) * 0.35);
        }
    } else {
        // Subtle procedural capillary ripple normal even when FFT disabled
        let rx = sin(pos.x * 1.9 + time * 1.7) * cos(pos.z * 1.5 - time * 1.3);
        let rz = cos(pos.z * 2.1 + time * 1.5) * sin(pos.x * 1.4 + time * 1.1);
        surf_n = normalize(surf_n + vec3<f32>(rx, 0.0, rz) * (0.08 * u.absorption_ripple.w));
    }

    // Beer-Lambert depth absorption -> shallow turquoise to deep navy/canal tint
    let depth_pos = max(water_depth, 0.12);
    let trans = exp(-u.absorption_ripple.xyz * depth_pos * max(u.shallow_rgb_clarity.w, 0.05));
    let shallow_w = clamp(trans.g * 0.62 + trans.b * 0.38, 0.0, 1.0);
    var rgb = mix(u.deep_rgb_scale.rgb, u.shallow_rgb_clarity.rgb, shallow_w);

    // Subtle crest/caustic sun-glint warmth on sunlit wave faces
    let crest_highlight = clamp(surf_n.y * 0.04 + (1.0 - surf_n.y) * 0.18, 0.0, 0.25);
    rgb = rgb + vec3<f32>(18.0, 32.0, 36.0) * crest_highlight * shallow_w;

    // Whitecap + shoreline + rapid whitewater foam
    var total_foam = 0.0;
    if (enable_foam) {
        let foam_noise = 0.68 + 0.32 * value_noise2(pos.xz * 2.7 + vec2<f32>(time * 0.6, -time * 0.5));
        total_foam = clamp((fft_foam + shore_foam + slope_foam + bank_foam) * foam_noise * u.foam_rgb_strength.w, 0.0, 1.0);
        rgb = mix(rgb, u.foam_rgb_strength.rgb, total_foam);
    }

    let density = clamp(mix(0.95, 0.995, total_foam) * edge_alpha, 0.0, 0.995);
    if (density <= 0.02) {
        write_dead_splat(dst_idx);
        return;
    }

    var cov: array<f32, 6>;
    if (mode == 2u) {
        cov = build_cov_basis_axes(t1, t2, surf_n, r1, r2, r_norm);
    } else {
        cov = build_cov_isotropic(surf_n, max(r1, r2), r_norm);
    }
    let seed = u32(hash21(pos.xz * 1.37) * 3.99);

    live_splats[dst_idx] = SplatGpu(
        vec4<f32>(pos.x, pos.y, pos.z, density),
        vec4<f32>(cov[0], cov[1], cov[2], pack_rgb_ramp(rgb, 0u)),
        vec4<f32>(
            cov[3],
            cov[4],
            cov[5],
            pack_kind_footprint_mat(u.kind_mat.x, footprint, seed, u.kind_mat.y),
        ),
        vec4<f32>(0.0, 0.0, 0.0, pack_normal_static(surf_n)),
    );
}
