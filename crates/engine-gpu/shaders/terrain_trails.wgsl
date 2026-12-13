// Independent Ink Studio-inspired GPU TerrainTrails Compute Pass
// Reads immutable `rest_splats` and writes interactive Footprints (`Print`), Grass Displacement (`Press`),
// and Water Ripples (`Ripple`) directly into `live_splats` BEFORE `project_splats.wgsl`.
// Uses strictly 4/8 storage buffers, leaving `project_splats.wgsl` untouched at 8/8 WebGPU limit!

struct SplatGpu {
    pos_density: vec4<f32>,
    cov0_color: vec4<f32>,
    cov1_kind: vec4<f32>,
    anim_extra: vec4<f32>,
};

struct TrailSplatMeta {
    // x = splat index in rest/live pool
    // y = reaction code (1=Footprint, 2=PressGrass, 3=WaterRipple)
    // z = is_world_space (0 = transform by terrains[w].model, 1 = already world-space)
    // w = terrain slot index (0..7)
    packed: vec4<u32>,
};

struct TrailContactGpu {
    // xy = world XZ center, z = radius, w = strength
    pos_rad_str: vec4<f32>,
    // x = age, y = duration, z = channel (0=Print, 1=Press, 2=Ripple), w = pad
    age_dur_chan: vec4<f32>,
};

struct TrailTerrainTransform {
    model: mat4x4<f32>,
    inv_model: mat4x4<f32>,
    // x = ripple_speed, y = print_depth, z = press_displacement, w = pad
    params: vec4<f32>,
};

struct TrailPassUniform {
    // x = total_trail_splats, y = contact_count, z = terrain_count, w = pad
    counts: vec4<u32>,
    // xy = (min_x, min_z), zw = (max_x, max_z) world XZ AABB union of current + previous contacts
    active_aabb_xz: vec4<f32>,
    terrains: array<TrailTerrainTransform, 8>,
};

@group(0) @binding(0) var<uniform> u: TrailPassUniform;
@group(0) @binding(1) var<storage, read> rest_splats: array<SplatGpu>;
@group(0) @binding(2) var<storage, read_write> live_splats: array<SplatGpu>;
@group(0) @binding(3) var<storage, read> trail_meta: array<TrailSplatMeta>;
@group(0) @binding(4) var<storage, read> contacts: array<TrailContactGpu>;

@compute @workgroup_size(64)
fn cs_terrain_trails(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total_meta = min(u.counts.x, arrayLength(&trail_meta));
    if (tid >= total_meta) {
        return;
    }

    let m = trail_meta[tid].packed;
    let splat_idx = m.x;
    let reaction = m.y;
    let is_world_space = m.z != 0u;
    let t_slot = min(m.w, 7u);
    let tt = u.terrains[t_slot];

    let pool_len = min(arrayLength(&rest_splats), arrayLength(&live_splats));
    if (splat_idx >= pool_len) {
        return;
    }

    var sp = rest_splats[splat_idx];
    if (reaction == 0u) {
        return;
    }

    let local_pos = sp.pos_density.xyz;
    let world_pos = select((tt.model * vec4<f32>(local_pos, 1.0)).xyz, local_pos, is_world_space);

    // Fast 1-branch XZ AABB early-reject for untouched splats outside current+previous trail footprint!
    if (world_pos.x < u.active_aabb_xz.x || world_pos.x > u.active_aabb_xz.z
        || world_pos.z < u.active_aabb_xz.y || world_pos.z > u.active_aabb_xz.w)
    {
        return;
    }

    let nc = min(u.counts.y, arrayLength(&contacts));
    if (nc == 0u) {
        live_splats[splat_idx] = sp;
        return;
    }

    var delta_pos = vec3<f32>(0.0);
    var darken = 0.0;
    var brighten = 0.0;

    let ripple_speed = max(tt.params.x, 0.1);
    let print_depth = max(tt.params.y, 0.0);
    let press_disp = max(tt.params.z, 0.0);

    for (var ci = 0u; ci < nc; ci = ci + 1u) {
        let c = contacts[ci];
        let chan = u32(c.age_dur_chan.z + 0.5);
        let str = max(c.pos_rad_str.w, 0.0);
        let age = max(c.age_dur_chan.x, 0.0);
        let dur = max(c.age_dur_chan.y, 0.05);

        if (age >= dur || str <= 1e-4) {
            continue;
        }

        // Channel 0: Print (footprints / slam craters -> darken & slightly depress Footprint/PressGrass cells)
        if (chan == 0u && (reaction == 1u || reaction == 2u)) {
            let rad = max(c.pos_rad_str.z, 0.05);
            let diff_xz = world_pos.xz - c.pos_rad_str.xy;
            let dist_sq = dot(diff_xz, diff_xz);
            if (dist_sq < rad * rad) {
                let dist = sqrt(dist_sq);
                let fade = clamp(1.0 - age / dur, 0.0, 1.0);
                let t = 1.0 - dist / rad;
                let w = t * t * fade * str;
                delta_pos.y -= print_depth * w;
                darken = max(darken, clamp(0.36 * w, 0.0, 0.55));
            }
        } else if (chan == 1u && reaction == 2u) {
            // Channel 1: Press (grass/reed displacement -> bend radially outward + slight dip)
            let rad = max(c.pos_rad_str.z, 0.05);
            let eff_r = rad * 1.25;
            let diff_xz = world_pos.xz - c.pos_rad_str.xy;
            let dist_sq = dot(diff_xz, diff_xz);
            if (dist_sq < eff_r * eff_r) {
                let dist = sqrt(dist_sq);
                let fade = clamp(1.0 - age / dur, 0.0, 1.0);
                let t = 1.0 - dist / eff_r;
                let w = t * fade * str;
                let dir_xz = select(vec2<f32>(1.0, 0.0), diff_xz / max(dist, 1e-4), dist > 1e-4);
                delta_pos.x += dir_xz.x * press_disp * w;
                delta_pos.z += dir_xz.y * press_disp * w;
                delta_pos.y -= 0.045 * w;
            }
        } else if (chan == 2u && reaction == 3u) {
            // Channel 2: Ripple (expanding concentric water rings -> height wave + white crest shimmer)
            let rad = max(c.pos_rad_str.z, 0.05);
            let ring_r = rad * 0.35 + age * ripple_speed;
            let band_w = max(rad * 0.42, 0.14);
            let half_band = band_w * 2.5;
            let outer_r = ring_r + half_band;
            let inner_r = max(ring_r - half_band, 0.0);
            let diff_xz = world_pos.xz - c.pos_rad_str.xy;
            let dist_sq = dot(diff_xz, diff_xz);
            if (dist_sq < outer_r * outer_r && (inner_r <= 0.0 || dist_sq > inner_r * inner_r)) {
                let dist = sqrt(dist_sq);
                let ring_d = dist - ring_r;
                let fade = clamp(1.0 - age / dur, 0.0, 1.0);
                let env = exp(-(ring_d * ring_d) / (band_w * band_w)) * fade * str;
                let wave = cos(ring_d * (3.14159265 / band_w));
                delta_pos.y += wave * 0.038 * env;
                brighten = max(brighten, clamp(max(wave, 0.0) * 0.55 * env, 0.0, 0.65));
            }
        }
    }

    // Transform world-space delta back to terrain-local space when splats are instanced locally (`!is_world_space`)
    let applied_delta = select((tt.inv_model * vec4<f32>(delta_pos, 0.0)).xyz, delta_pos, is_world_space);
    sp.pos_density = vec4<f32>(local_pos + applied_delta, sp.pos_density.w);
    if (darken > 1e-4 || brighten > 1e-4) {
        let packed = bitcast<u32>(sp.cov0_color.w);
        let r0 = f32(packed & 0xFFu);
        let g0 = f32((packed >> 8u) & 0xFFu);
        let b0 = f32((packed >> 16u) & 0xFFu);
        let ramp = (packed >> 24u) & 0xFFu;

        var rgb = vec3<f32>(r0, g0, b0);
        rgb = rgb * (1.0 - darken);
        rgb = mix(rgb, vec3<f32>(242.0, 250.0, 255.0), brighten);
        let r1 = u32(clamp(round(rgb.x), 0.0, 255.0));
        let g1 = u32(clamp(round(rgb.y), 0.0, 255.0));
        let b1 = u32(clamp(round(rgb.z), 0.0, 255.0));
        let repacked = r1 | (g1 << 8u) | (b1 << 16u) | (ramp << 24u);
        sp.cov0_color.w = bitcast<f32>(repacked);
    }

    live_splats[splat_idx] = sp;
}
