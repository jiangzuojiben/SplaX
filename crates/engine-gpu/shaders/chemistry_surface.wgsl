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

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn value_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    return 0.65 * value_noise2(p) + 0.35 * value_noise2(p * 2.13 + vec2<f32>(11.7, 5.3));
}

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
        if (bitcast<u32>(sp.cov0_color.w) != packed_col) {
            sp.cov0_color.w = rest_sp.cov0_color.w;
            live_splats[splat_idx] = sp;
        }
        return;
    }

    let is_world = (m.y & 1u) != 0u;
    let slot = min(m.z, 15u);
    let react = m.w;

    let pos = sp.pos_density.xyz;
    let world_pos = select((u.models[slot] * vec4<f32>(pos, 1.0)).xyz, pos, is_world);

    let uv = (world_pos.xz - u.field_bounds.xy) * u.field_bounds.zw;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        if (bitcast<u32>(sp.cov0_color.w) != packed_col) {
            sp.cov0_color.w = rest_sp.cov0_color.w;
            live_splats[splat_idx] = sp;
        }
        return;
    }

    let chem = sample_chem_bilinear(uv, vec2<f32>(f32(u.counts.y), f32(u.counts.z)));
    let burn = clamp(chem.x, 0.0, 1.0);
    let char_ash = clamp(chem.y, 0.0, 1.0);
    let frost = clamp(chem.z, 0.0, 1.0);
    let charge = clamp(chem.w, 0.0, 1.0);

    let has_char = (react & 1u) != 0u && char_ash > 0.02;
    let has_frost = (react & 2u) != 0u && frost > 0.02;
    let has_burn = (react & 1u) != 0u && burn > 0.02;
    let has_charge = (react & 4u) != 0u && charge > 0.03;

    // Fast branch-skip BOTH fbm2 calls for untouched splats; restore cleanly if previously tinted.
    if (!has_char && !has_frost && !has_burn && !has_charge) {
        if (bitcast<u32>(sp.cov0_color.w) != packed_col) {
            sp.cov0_color.w = rest_sp.cov0_color.w;
            live_splats[splat_idx] = sp;
        }
        return;
    }

    var r = f32(packed_col & 0xffu) / 255.0;
    var g = f32((packed_col >> 8u) & 0xffu) / 255.0;
    var b = f32((packed_col >> 16u) & 0xffu) / 255.0;
    var ramp = (packed_col >> 24u) & 0xffu;

    let t = u.time_params.x;
    // Organic world-space noise evaluated lazily only for active elemental channels
    var n_static = 0.5;
    if (has_char || has_frost) {
        n_static = fbm2(world_pos.xz * 2.6 + vec2<f32>(world_pos.y * 1.4, -world_pos.y * 0.9));
    }
    var override_ramp = false;

    // 1. Char / soot darkening (persistent scorched ground with ragged ash rim)
    if (has_char) {
        let char_mask = smoothstep(0.03, 0.28, char_ash + (n_static - 0.5) * 0.16);
        let ca = clamp(char_mask * char_ash * u.time_params.z * 1.15, 0.0, 0.90);
        if (ca > 0.10) {
            let soot = mix(vec3<f32>(0.08, 0.07, 0.08), vec3<f32>(0.18, 0.13, 0.11), n_static);
            r = mix(r, soot.x, ca);
            g = mix(g, soot.y, ca);
            b = mix(b, soot.z, ca);
            override_ramp = true;
        }
    }

    // 2. Frost / ice crust cyan-white sheen with crystalline facets & sharp frost edge
    if (has_frost) {
        let frost_edge = smoothstep(0.04, 0.22, frost + (n_static - 0.48) * 0.22);
        let sparkle = smoothstep(0.68, 0.92, value_noise2(world_pos.xz * 7.5 + vec2<f32>(world_pos.y * 4.0, t * 0.35)));
        let fr = clamp(frost_edge * (0.45 + 0.55 * frost) * u.time_params.w, 0.0, 0.92);
        if (fr > 0.08) {
            let deep_ice = vec3<f32>(0.42, 0.80, 0.98);
            let crystal_ice = vec3<f32>(0.88, 0.97, 1.0);
            let ice = mix(deep_ice, crystal_ice, clamp(frost * 0.7 + sparkle * 0.55, 0.0, 1.0));
            r = mix(r, ice.x, fr);
            g = mix(g, ice.y, fr);
            b = mix(b, ice.z, fr);
            override_ramp = true;
        }
    }

    // 3. Active fire ember glow (BotW-style stepped crimson -> bright orange -> hot gold core)
    if (has_burn) {
        let n_anim = fbm2(world_pos.xz * 3.1 - vec2<f32>(t * 1.9, t * 2.4));
        let fire_wave = burn + (n_anim - 0.45) * 0.28;
        let flicker = 0.84 + 0.16 * sin(t * 19.0 + world_pos.x * 7.3 + world_pos.z * 5.9);
        let ba = clamp(smoothstep(0.04, 0.30, fire_wave) * u.time_params.y * flicker, 0.0, 0.96);
        if (ba > 0.06) {
            let core_t = clamp((fire_wave - 0.12) * 1.45, 0.0, 1.0);
            let ember_red = vec3<f32>(0.88, 0.16, 0.05);
            let flame_orange = vec3<f32>(1.0, 0.46, 0.06);
            let flame_gold = vec3<f32>(1.0, 0.94, 0.38);
            let flame_col = select(
                mix(ember_red, flame_orange, core_t * 2.0),
                mix(flame_orange, flame_gold, (core_t - 0.5) * 2.0),
                core_t > 0.5
            );
            r = mix(r, flame_col.x, ba);
            g = mix(g, flame_col.y, ba);
            b = mix(b, flame_col.z, ba);
            override_ramp = true;
        }
    }

    // 4. Electric charge high-frequency jagged cyan-white conduction veins
    if (has_charge) {
        let vein = abs(value_noise2(world_pos.xz * 4.2 + vec2<f32>(t * 9.0, -t * 7.5)) - 0.5) * 2.0;
        let bolt_line = smoothstep(0.45, 0.08, vein);
        let arc_pulse = 0.65 + 0.35 * sin(t * 46.0 + world_pos.x * 13.0 - world_pos.z * 11.0);
        let ea = clamp(charge * (0.45 + 0.65 * bolt_line) * arc_pulse, 0.0, 0.98);
        if (ea > 0.06) {
            let spark = mix(vec3<f32>(0.24, 0.86, 1.0), vec3<f32>(0.94, 0.99, 1.0), bolt_line);
            r = mix(r, spark.x, ea);
            g = mix(g, spark.y, ea);
            b = mix(b, spark.z, ea);
            override_ramp = true;
        }
    }

    // Switch affected splats to ramp=0 (OKLab exact palette matching) so `use_color_ramps: true`
    // never remaps fire/ice/electric tints through the underlying grass/water/stone 4-step ramp!
    if (override_ramp) {
        ramp = 0u;
    }

    let ur = u32(clamp(round(r * 255.0), 0.0, 255.0));
    let ug = u32(clamp(round(g * 255.0), 0.0, 255.0));
    let ub = u32(clamp(round(b * 255.0), 0.0, 255.0));
    let new_packed = ur | (ug << 8u) | (ub << 16u) | (ramp << 24u);
    if (bitcast<u32>(sp.cov0_color.w) != new_packed) {
        sp.cov0_color.w = bitcast<f32>(new_packed);
        live_splats[splat_idx] = sp;
    }
}
