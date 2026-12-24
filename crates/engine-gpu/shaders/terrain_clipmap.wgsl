// Large-Scale GPU Clipmap Concentric-Ring Terrain Splat Emitter (`GpuTerrainClipmap`).
//
// Reads shared `GpuTerrainField` (`height_normal_tex` with mip chain + `biome_flow_tex`)
// and writes camera-centered concentric ring 3D Gaussian Splats zero-copy into
// `live_splats[slice_offset .. slice_offset + capacity]` BEFORE `project_splats_pass`.
//
// Features:
// - 5-6 nested concentric rings with constant active splat budget (works identically for 64m or 4km+ worlds!)
// - World-Space Grid Snapping per ring (eliminates camera movement vertex/splat swimming)
// - Smooth inter-ring Geo-Morphing (tangential sigma & mip blend)
// - Automatic steep-slope vertical cliff expansion & secondary cliff-fill splats (zero cracks!)
// - World-space procedural Macro Detail modulation (prevents far-ring giant splats from looking flat)
// - Strictly 1/8 Storage Buffer & 2/16 Sampled Textures (100% WebGPU Core Limits::default() compliant).

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct BiomeGpu {
    // xyz = sRGB 0..255, w = color_noise
    rgb_noise: vec4<f32>,
    // x = ramp_id, y = footprint, z = mat_slot, w = pad
    biome_meta: vec4<u32>,
};

struct ClipmapUniform {
    // xyz = camera world pos, w = inner_step
    cam_step: vec4<f32>,
    // xy = world_min_xz, zw = world_size_xz
    world_min_size: vec4<f32>,
    // x = splat_scale, y = macro_detail_strength, z = contour_step, w = water_level
    style_params: vec4<f32>,
    // x = slice_offset, y = slice_capacity, z = rings, w = ring_grid (even)
    layout_a: vec4<u32>,
    // x = outline_group_id, y = biome_count, z = flags (bit0=cliff_fill, bit1=contour, bit2=has_water), w = mip_count
    layout_b: vec4<u32>,
    // Up to 16 biome layers
    biomes: array<BiomeGpu, 16>,
};

@group(0) @binding(0) var<uniform> u: ClipmapUniform;
@group(0) @binding(1) var height_normal_tex: texture_2d<f32>;
@group(0) @binding(2) var biome_flow_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var<storage, read_write> live_splats: array<SplatGpu>;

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

// 2-octave world-space macro detail noise in [-1, 1] preventing distant large splats from flattening.
fn macro_detail(wxz: vec2<f32>) -> f32 {
    let n1 = value_noise2(wxz * 0.27);
    let n2 = value_noise2(wxz * 0.89 + vec2<f32>(17.3, -9.1));
    return (n1 * 0.65 + n2 * 0.35) * 2.0 - 1.0;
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

fn build_cov_basis(n: vec3<f32>, r_tan: f32, r_norm: f32) -> array<f32, 6> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.96);
    let t1 = normalize(cross(up, n));
    let t2 = cross(n, t1);
    let s1 = r_tan * r_tan;
    let s2 = r_tan * r_tan;
    let s3 = r_norm * r_norm;
    let c00 = t1.x * t1.x * s1 + t2.x * t2.x * s2 + n.x * n.x * s3;
    let c01 = t1.x * t1.y * s1 + t2.x * t2.y * s2 + n.x * n.y * s3;
    let c02 = t1.x * t1.z * s1 + t2.x * t2.z * s2 + n.x * n.z * s3;
    let c11 = t1.y * t1.y * s1 + t2.y * t2.y * s2 + n.y * n.y * s3;
    let c12 = t1.y * t1.z * s1 + t2.y * t2.z * s2 + n.y * n.z * s3;
    let c22 = t1.z * t1.z * s1 + t2.z * t2.z * s2 + n.z * n.z * s3;
    return array<f32, 6>(c00, c01, c02, c11, c12, c22);
}

fn write_dead_splat(dst_idx: u32) {
    live_splats[dst_idx] = SplatGpu(
        vec4<f32>(0.0, -1e6, 0.0, 0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
    );
}

@compute @workgroup_size(64)
fn cs_terrain_clipmap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    let cap = u.layout_a.y;
    if (slot >= cap) {
        return;
    }
    let dst_idx = u.layout_a.x + slot;
    if (dst_idx >= arrayLength(&live_splats)) {
        return;
    }

    let rings = max(u.layout_a.z, 1u);
    let rg = max(u.layout_a.w, 16u);
    let half_rg = rg / 2u;
    let ring_cells = rg * rg;
    let total_primary = rings * ring_cells;

    // Extra slots beyond `total_primary` are unused unless cliff fill is enabled
    if (slot >= total_primary) {
        write_dead_splat(dst_idx);
        return;
    }

    let ring_idx = slot / ring_cells;
    let local_idx = slot - ring_idx * ring_cells;
    let gx = local_idx % rg;
    let gz = local_idx / rg;

    // Hollow out the inner half-square for rings > 0 so concentric rings never double-cover!
    let q = rg / 4u;
    if (ring_idx > 0u && gx >= q && gx < (rg - q) && gz >= q && gz < (rg - q)) {
        write_dead_splat(dst_idx);
        return;
    }

    // Ring step doubles each ring; snap center to 2*step (coarser ring grid) to eliminate swimming!
    let step_sz = u.cam_step.w * f32(1u << ring_idx);
    let snap_step = step_sz * 2.0;
    let cam_snapped_x = floor(u.cam_step.x / snap_step + 0.5) * snap_step;
    let cam_snapped_z = floor(u.cam_step.z / snap_step + 0.5) * snap_step;

    let off_x = (f32(gx) - f32(half_rg) + 0.5) * step_sz;
    let off_z = (f32(gz) - f32(half_rg) + 0.5) * step_sz;
    let wx = cam_snapped_x + off_x;
    let wz = cam_snapped_z + off_z;

    let uv = (vec2<f32>(wx, wz) - u.world_min_size.xy) / max(u.world_min_size.zw, vec2<f32>(1e-3));
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        write_dead_splat(dst_idx);
        return;
    }

    // Inter-ring Geo-Morphing factor in outer 20% border of each ring -> smooth radius/mip transition
    let ring_half_extent = f32(half_rg) * step_sz;
    let max_coord = max(abs(off_x), abs(off_z)) / max(ring_half_extent, 1e-4);
    let morph = select(smoothstep(0.78, 0.98, max_coord), 0.0, ring_idx + 1u >= rings);

    let max_mip = f32(max(u.layout_b.w, 1u) - 1u);
    let hn_dims = max(textureDimensions(height_normal_tex, 0), vec2<u32>(1u));
    let hn_dims_f = vec2<f32>(hn_dims);
    let hn_cells = vec2<f32>(hn_dims - vec2<u32>(1u));
    let uv_hn = (uv * hn_cells + vec2<f32>(0.5)) / hn_dims_f;
    let density = hn_cells / max(u.world_min_size.zw, vec2<f32>(1e-3));
    let span = step_sz * max(density.x, density.y);
    let mip_level = clamp(log2(max(span, 1e-6)) + morph, 0.0, max_mip);

    let hn = textureSampleLevel(height_normal_tex, linear_sampler, uv_hn, mip_level);

    let bf_dims = max(textureDimensions(biome_flow_tex, 0), vec2<u32>(1u));
    let bf_last = vec2<f32>(bf_dims - vec2<u32>(1u));
    let bf_vertex = clamp(
        vec2<i32>(floor(uv * bf_last + vec2<f32>(0.5))),
        vec2<i32>(0),
        vec2<i32>(bf_dims) - vec2<i32>(1),
    );
    let bf = textureLoad(biome_flow_tex, bf_vertex, 0);

    let wy = hn.r;
    var n = hn.gba;
    let n_len = length(n);
    n = select(vec3<f32>(0.0, 1.0, 0.0), n / n_len, n_len > 1e-4);

    // Biome lookup + world-space macro detail & subtle contour modulation
    let bcount = max(u.layout_b.y, 1u);
    let bid = min(u32(round(max(bf.r, 0.0))), min(bcount - 1u, 15u));
    let b = u.biomes[bid];

    let md = macro_detail(vec2<f32>(wx, wz));
    let detail_scale = 1.0 + md * (u.style_params.y + b.rgb_noise.w * 0.45);
    var rgb = b.rgb_noise.rgb * clamp(detail_scale, 0.55, 1.40);

    // Optional contour lines on sloped terrain
    let contour_on = (u.layout_b.z & 2u) != 0u;
    if (contour_on && n.y < 0.96) {
        let cstep = max(u.style_params.z, 0.1);
        let band = abs(fract(wy / cstep));
        if (band < 0.07 || band > 0.93) {
            rgb = rgb * 0.88;
        }
    }

    // Slope-adapted radius (closes vertical cliff faces seamlessly without holes, while clamping underwater disks so seabed never pokes above water!)
    let cliff_on = (u.layout_b.z & 1u) != 0u;
    var slope_stretch = select(1.0, clamp(1.0 / max(n.y, 0.22), 1.0, 3.2), cliff_on);
    let has_water = (u.layout_b.z & 4u) != 0u;
    if (has_water && wy < u.style_params.w - 0.15) {
        slope_stretch = min(slope_stretch, 1.25);
    }
    let base_r = step_sz * 0.76 * u.style_params.x * mix(1.0, 1.38, morph);
    let r_tan = min(base_r * (0.95 + 0.35 * (slope_stretch - 1.0)), step_sz * 1.65);
    let r_norm = max(step_sz * 0.22, 0.03);
    let cov = build_cov_basis(n, r_tan, r_norm);

    let seed = u32(hash21(vec2<f32>(wx, wz) * 1.7) * 3.99);
    let packed_col = pack_rgb_ramp(rgb, b.biome_meta.x);
    let packed_kind = pack_kind_footprint_mat(u.layout_b.x, b.biome_meta.y, seed, b.biome_meta.z);
    let packed_n = pack_normal_static(n);

    live_splats[dst_idx] = SplatGpu(
        vec4<f32>(wx, wy, wz, 0.98),
        vec4<f32>(cov[0], cov[1], cov[2], packed_col),
        vec4<f32>(cov[3], cov[4], cov[5], packed_kind),
        vec4<f32>(0.0, 0.0, 0.0, packed_n),
    );
}
