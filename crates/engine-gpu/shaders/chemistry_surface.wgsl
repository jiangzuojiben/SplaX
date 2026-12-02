// Independent GPU Chemistry Surface Compute Pass (`chemistry_surface.wgsl`)
// Samples the Rgba32Float 2D persistent EnvironmentField texture (R=burn, G=char_ash, B=frost, A=charge)
// using core WebGPU `textureLoad` + manual bilinear interpolation (0 extra storage buffers on project_splats/mpm!).
// Strictly 3/8 storage buffers + 1 texture_2d<f32>, running AFTER terrain_trails.wgsl & BEFORE project_splats.wgsl.

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct ChemSplatMeta {
    // x = splat index in rest/live pool
    // y = flags (bit 0 = is_world_space)
    // z = model slot index (0..15)
    // w = reactivity bitmask (bit 0 = burn/char, bit 1 = frost, bit 2 = charge)
    packed: vec4<u32>,
};

struct ChemSurfaceUniform {
    // x = total_meta, y = grid_x, z = grid_z, w = active (1 = apply chemistry tint, 0 = restore rest color)
    counts: vec4<u32>,
    // xy = (origin_x, origin_z), zw = (inv_size_x, inv_size_z)
    field_bounds: vec4<f32>,
    // x = sim_time, y = burn_strength, z = char_strength, w = frost_strength
    time_params: vec4<f32>,
    models: array<mat4x4<f32>, 16>,
};

@group(0) @binding(0) var<uniform> u: ChemSurfaceUniform;
// Strictly 3/8 storage buffers (Limits::default() budget preserved!)
@group(0) @binding(1) var<storage, read> rest_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read_write> live_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read> chem_meta: array<ChemSplatMeta>;
@group(0) @binding(4) var chem_tex: texture_2d<f32>;

fn sample_chem_bilinear(uv: vec2<f32>, dims: vec2<f32>) -> vec4<f32> {
    let max_c = max(dims - vec2<f32>(1.0), vec2<f32>(0.0));
    let f = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * max_c;
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + vec2<i32>(1, 1), vec2<i32>(max_c));
    let frac = f - vec2<f32>(i0);
    let c00 = textureLoad(chem_tex, i0, 0);
    let c10 = textureLoad(chem_tex, vec2<i32>(i1.x, i0.y), 0);
    let c01 = textureLoad(chem_tex, vec2<i32>(i0.x, i1.y), 0);
    let c11 = textureLoad(chem_tex, i1, 0);
    let a = mix(c00, c10, frac.x);
    let b = mix(c01, c11, frac.x);
    return mix(a, b, frac.y);
}

@compute @workgroup_size(64)
fn cs_chemistry_surface(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = min(u.counts.x, arrayLength(&chem_meta));
    if (tid >= total) {
        return;
    }

    let m = chem_meta[tid].packed;
    let splat_idx = m.x;
    let pool_len = min(arrayLength(&rest_splats), arrayLength(&live_splats));
    if (splat_idx >= pool_len) {
        return;
    }

    let rest_sp = rest_splats[splat_idx];
    var sp = live_splats[splat_idx];

    // Idempotently start from immutable rest RGB (preserving live_splats deformed positions from trails/skinning!)
    let packed_col = bitcast<u32>(rest_sp.cov0_color.w);
    if (u.counts.w == 0u || u.counts.y == 0u || u.counts.z == 0u) {
        sp.cov0_color.w = rest_sp.cov0_color.w;
        live_splats[splat_idx] = sp;
        return;
    }

    let is_world = (m.y & 1u) != 0u;
    let slot = min(m.z, 15u);
    let react = m.w;

    let pos = sp.pos_density.xyz;
    let world_pos = select((u.models[slot] * vec4<f32>(pos, 1.0)).xyz, pos, is_world);

    let uv = (world_pos.xz - u.field_bounds.xy) * u.field_bounds.zw;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        sp.cov0_color.w = rest_sp.cov0_color.w;
        live_splats[splat_idx] = sp;
        return;
    }

    let chem = sample_chem_bilinear(uv, vec2<f32>(f32(u.counts.y), f32(u.counts.z)));
    let burn = clamp(chem.x, 0.0, 1.0);
    let char_ash = clamp(chem.y, 0.0, 1.0);
    let frost = clamp(chem.z, 0.0, 1.0);
    let charge = clamp(chem.w, 0.0, 1.0);

    var r = f32(packed_col & 0xffu) / 255.0;
    var g = f32((packed_col >> 8u) & 0xffu) / 255.0;
    var b = f32((packed_col >> 16u) & 0xffu) / 255.0;
    let ramp = (packed_col >> 24u) & 0xffu;

    let t = u.time_params.x;

    // 1. Char / soot darkening (persistent scorched ground)
    if ((react & 1u) != 0u && char_ash > 0.01) {
        let ca = clamp(char_ash * u.time_params.z, 0.0, 0.88);
        let soot = vec3<f32>(0.11, 0.09, 0.08);
        r = mix(r, soot.x, ca);
        g = mix(g, soot.y, ca);
        b = mix(b, soot.z, ca);
    }

    // 2. Frost / ice crust cyan-white sheen
    if ((react & 2u) != 0u && frost > 0.01) {
        let fr = clamp(frost * u.time_params.w, 0.0, 0.85);
        let ice = vec3<f32>(0.74, 0.93, 1.0);
        r = mix(r, ice.x, fr);
        g = mix(g, ice.y, fr);
        b = mix(b, ice.z, fr);
    }

    // 3. Active fire ember glow (warm orange-gold pixel flicker)
    if ((react & 1u) != 0u && burn > 0.01) {
        let flicker = 0.82 + 0.18 * sin(t * 17.0 + world_pos.x * 7.3 + world_pos.z * 5.9);
        let ba = clamp(burn * u.time_params.y * flicker, 0.0, 0.95);
        let flame_col = mix(vec3<f32>(0.96, 0.34, 0.06), vec3<f32>(1.0, 0.86, 0.24), clamp(burn * 1.25, 0.0, 1.0));
        r = mix(r, flame_col.x, ba);
        g = mix(g, flame_col.y, ba);
        b = mix(b, flame_col.z, ba);
    }

    // 4. Electric charge high-frequency cyan-violet arc pulse
    if ((react & 4u) != 0u && charge > 0.02) {
        let arc_pulse = 0.78 + 0.22 * sin(t * 42.0 + world_pos.x * 13.0 - world_pos.z * 11.0);
        let ea = clamp(charge * 0.94 * arc_pulse, 0.0, 0.95);
        let spark = vec3<f32>(0.55, 0.96, 1.0);
        r = mix(r, spark.x, ea);
        g = mix(g, spark.y, ea);
        b = mix(b, spark.z, ea);
    }

    let ur = u32(clamp(round(r * 255.0), 0.0, 255.0));
    let ug = u32(clamp(round(g * 255.0), 0.0, 255.0));
    let ub = u32(clamp(round(b * 255.0), 0.0, 255.0));
    let new_packed = ur | (ug << 8u) | (ub << 16u) | (ramp << 24u);
    sp.cov0_color.w = bitcast<f32>(new_packed);

    live_splats[splat_idx] = sp;
}
