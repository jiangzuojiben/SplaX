// Shared Option 2B Phase 3: 4-Level Camera-Centered Sparse Rolling Clipmap World RC
// (4 x 64^3 toroidal indirection -> persistent 65,536-slot Probe Pool with Geomerics L1 SH + Chebyshev depth moments
//  + lightweight 4 x 16^3 packed 3D SH atlas `wrc_clipmap_sh` for O(1) multi-bounce / volume / fallback lookup).

const WRC_CLIPMAP_LEVELS: u32 = 4u;
const WRC_CLIPMAP_DIM: u32 = 64u;
const WRC_LEVEL_CELLS: u32 = 262144u;    // 64^3
const WRC_TOTAL_CELLS: u32 = 1048576u;   // 4 * 64^3
const WRC_ATLAS_DIM: u32 = 16u;          // 64x16x64 Rgba16Float packed 4-level SH atlas
const WRC_MAX_PROBES: u32 = 65536u;
const WRC_MAX_TRACE_PROBES: u32 = 8192u;
const WRC_RAYS_PER_PROBE: u32 = 32u;
const WRC_INVALID_SLOT: u32 = 0xFFFFFFFFu;
const WRC_CLAIMED_SLOT: u32 = 0xFFFFFFFEu;

struct WorldRcUniform {
    clip_bounds: array<vec4<f32>, 4>,      // [min_x, min_y, min_z, world_size] per level C0..C3
    clip_origin: array<vec4<i32>, 4>,      // [ox, oy, oz, 0] world integer grid origin per level C0..C3
    prev_clip_bounds: array<vec4<f32>, 4>, // Previous-frame clipmap bounds for prev `wrc_clipmap_sh` lookup
    ray_t_min: vec4<f32>,                  // Near grazing handover distance per level C0..C3
    ray_t_max: vec4<f32>,                  // Tier-1 surf8 -> Tier-2 mac64 switch distance per level C0..C3
    screen_meta: vec4<u32>,                // [render_w, render_h, max_probes_per_frame, flags]
    trace_meta: vec4<u32>,                 // [frame_tick, bvh_node_count, max_pool_probes, rays_per_probe]
    trace_params: vec4<f32>,               // [splat_scale, gi_bounce_gain, c0_fill_scale, far_field_t_max]
};

struct WrcProbeMeta {
    cell_x: i32,
    cell_y: i32,
    cell_z: i32,
    // bits[0..2]=level (0..3), bit2=is_alive, bit3=is_dirty, bits[4..31]=last_seen_tick, bit31=queued_dirty
    flags_tick: u32,
};

struct GeomericsL1 {
    sh0: vec4<f32>, // rgb = L0 spherical mean radiance, w = avg sky transmittance
    sh1: vec4<f32>, // xyz = first directional moment u_r, w = Chebyshev mean_d
    sh2: vec4<f32>, // xyz = first directional moment u_g, w = Chebyshev mean_d2
    sh3: vec4<f32>, // xyz = first directional moment u_b, w = probe confidence / valid (> 0)
};

// Antipodally symmetric 32-direction equal-area Fibonacci sphere (exact zero mean vector for White Furnace!).
fn wrc_fibonacci_dir_32(lane: u32) -> vec3<f32> {
    let pair = lane >> 1u;
    let sgn = select(1.0, -1.0, (lane & 1u) != 0u);
    let z = (f32(pair) + 0.5) * (1.0 / 16.0);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = f32(pair) * 2.399963229728653;
    return vec3<f32>(r * cos(phi), z, r * sin(phi)) * sgn;
}

// Toroidal cell linear index in `wrc_indirection[4 * 64^3]` from world integer cell `ic`.
fn wrc_toroidal_cell_id(lvl: u32, ic: vec3<i32>) -> u32 {
    let tc = vec3<u32>(u32(ic.x & 63i), u32(ic.y & 63i), u32(ic.z & 63i));
    return ((lvl * WRC_CLIPMAP_DIM + tc.z) * WRC_CLIPMAP_DIM + tc.y) * WRC_CLIPMAP_DIM + tc.x;
}

fn eval_geomerics_channel(l0: f32, u: vec3<f32>, n: vec3<f32>) -> f32 {
    if (l0 <= 1e-6) {
        return 0.0;
    }
    let u_len = length(u);
    let r = clamp(u_len / max(l0, 1e-6), 0.0, 1.0);
    let dir = select(n, u / max(u_len, 1e-6), u_len > 1e-6);
    let q = clamp(0.5 * (1.0 + dot(dir, n)), 0.0, 1.0);
    let p = 1.0 + 2.0 * r;
    let a = (1.0 - r) / (1.0 + r);
    return max(l0 * (a + (1.0 - a) * (p + 1.0) * pow(q, p)), 0.0);
}

fn eval_geomerics_l1(sh: GeomericsL1, n: vec3<f32>) -> vec4<f32> {
    let nn = normalize(n);
    return vec4<f32>(
        eval_geomerics_channel(sh.sh0.r, sh.sh1.xyz, nn),
        eval_geomerics_channel(sh.sh0.g, sh.sh2.xyz, nn),
        eval_geomerics_channel(sh.sh0.b, sh.sh3.xyz, nn),
        clamp(sh.sh0.w, 0.0, 1.0),
    );
}

fn mix_geomerics_l1(a: GeomericsL1, b: GeomericsL1, t: f32) -> GeomericsL1 {
    return GeomericsL1(
        mix(a.sh0, b.sh0, t),
        mix(a.sh1, b.sh1, t),
        mix(a.sh2, b.sh2, t),
        mix(a.sh3, b.sh3, t),
    );
}

// Validity-aware cross-clipmap blend: avoids dark seams when one level is sparse/unpopulated (`sh3.w <= thresh`).
fn blend_valid_geomerics_l1(fine: GeomericsL1, coarse: GeomericsL1, fine_w: f32, thresh: f32) -> GeomericsL1 {
    let fine_ok = fine.sh3.w > thresh;
    let coarse_ok = coarse.sh3.w > thresh;
    if (fine_ok && coarse_ok) {
        return mix_geomerics_l1(coarse, fine, fine_w);
    }
    if (fine_ok) {
        return fine;
    }
    if (coarse_ok) {
        return coarse;
    }
    return GeomericsL1(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
}

fn wrc_bounds_coverage_margin(world_pos: vec3<f32>, bounds: vec4<f32>, fade_margin: f32) -> f32 {
    if (bounds.w <= 1e-4) {
        return 0.0;
    }
    let uvw = (world_pos - bounds.xyz) / bounds.w;
    let margin = min(
        min(uvw.x, 1.0 - uvw.x),
        min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z))
    );
    return smoothstep(0.0, max(fade_margin, 0.01), margin);
}

// Smooth 10% cross-clipmap transition band per level.
fn wrc_level_coverage(world_pos: vec3<f32>, bounds: vec4<f32>) -> f32 {
    return wrc_bounds_coverage_margin(world_pos, bounds, 0.10);
}

fn wrc_clipmap_total_coverage(world_pos: vec3<f32>, clip_bounds: array<vec4<f32>, 4>) -> f32 {
    let c0 = wrc_level_coverage(world_pos, clip_bounds[0]);
    let c1 = wrc_level_coverage(world_pos, clip_bounds[1]);
    let c2 = wrc_level_coverage(world_pos, clip_bounds[2]);
    let c3 = wrc_bounds_coverage_margin(world_pos, clip_bounds[3], 0.06);
    return max(max(c0, c1), max(c2, c3));
}

// Hardware-trilinear O(1) lookup for a single clipmap level `lvl` (0..3) in the packed `64x16x64` 3D SH atlas.
fn sample_wrc_clipmap_atlas_level(
    atlas: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    bounds: vec4<f32>,
    lvl: u32
) -> GeomericsL1 {
    let uvw = (world_pos - bounds.xyz) / max(bounds.w, 1e-4);
    let pad = 0.5 / f32(WRC_ATLAS_DIM);
    let cl = clamp(uvw, vec3<f32>(pad), vec3<f32>(1.0 - pad));
    let z_uv = (f32(lvl) + cl.z) * 0.25;

    var out_sh: GeomericsL1;
    out_sh.sh0 = textureSampleLevel(atlas, samp, vec3<f32>(cl.x * 0.25, cl.y, z_uv), 0.0);
    out_sh.sh1 = textureSampleLevel(atlas, samp, vec3<f32>((1.0 + cl.x) * 0.25, cl.y, z_uv), 0.0);
    out_sh.sh2 = textureSampleLevel(atlas, samp, vec3<f32>((2.0 + cl.x) * 0.25, cl.y, z_uv), 0.0);
    out_sh.sh3 = textureSampleLevel(atlas, samp, vec3<f32>((3.0 + cl.x) * 0.25, cl.y, z_uv), 0.0);
    return out_sh;
}

// Strict covering-level clipmap atlas sample for surface multi-bounce (`world_rc.wgsl`):
// Samples ONLY the finest covering level (with smooth 10% cross-level blending at clipmap boundaries)
// and NEVER falls back from an unvisited fine (`C0`) off-screen ceiling into a coarser (`C1`, 4 m)
// texel that can straddle thin walls and bleed external rooms into enclosed dark chambers!
fn sample_wrc_clipmap_atlas_strict(
    atlas: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    clip_bounds: array<vec4<f32>, 4>
) -> GeomericsL1 {
    let cov0 = wrc_level_coverage(world_pos, clip_bounds[0]);
    if (cov0 >= 0.999) {
        return sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[0], 0u);
    } else if (cov0 > 1e-4) {
        let s0 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[0], 0u);
        let s1 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[1], 1u);
        return mix_geomerics_l1(s1, s0, cov0);
    }
    let cov1 = wrc_level_coverage(world_pos, clip_bounds[1]);
    if (cov1 >= 0.999) {
        return sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[1], 1u);
    } else if (cov1 > 1e-4) {
        let s1 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[1], 1u);
        let s2 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[2], 2u);
        return mix_geomerics_l1(s2, s1, cov1);
    }
    let cov2 = wrc_level_coverage(world_pos, clip_bounds[2]);
    if (cov2 >= 0.999) {
        return sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[2], 2u);
    } else if (cov2 > 1e-4) {
        let s2 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[2], 2u);
        let s3 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[3], 3u);
        return mix_geomerics_l1(s3, s2, cov2);
    }
    return sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[3], 3u);
}

// Unified 4-level clipmap atlas sample with smooth 10% cross-level blending and coarser-level fallback.
// Strictly preserves fine-level (`C0`) thin-wall isolation: coarser levels (`C1..C3`) are ONLY consulted
// when the fine level is unpopulated (`sh3.w <= 0.01`), so 4 m C1 texels never bleed across thin walls!
fn sample_wrc_clipmap_atlas(
    atlas: texture_3d<f32>,
    samp: sampler,
    world_pos: vec3<f32>,
    clip_bounds: array<vec4<f32>, 4>
) -> GeomericsL1 {
    let cov0 = wrc_level_coverage(world_pos, clip_bounds[0]);
    if (cov0 >= 0.999) {
        let s0 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[0], 0u);
        if (s0.sh3.w > 0.01) {
            return s0;
        }
    } else if (cov0 > 1e-4) {
        let s0 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[0], 0u);
        let s1 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[1], 1u);
        let b01 = blend_valid_geomerics_l1(s0, s1, cov0, 0.01);
        if (b01.sh3.w > 0.01) {
            return b01;
        }
    }
    let cov1 = wrc_level_coverage(world_pos, clip_bounds[1]);
    if (cov1 >= 0.999) {
        let s1 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[1], 1u);
        if (s1.sh3.w > 0.01) {
            return s1;
        }
    } else if (cov1 > 1e-4) {
        let s1 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[1], 1u);
        let s2 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[2], 2u);
        let b12 = blend_valid_geomerics_l1(s1, s2, cov1, 0.01);
        if (b12.sh3.w > 0.01) {
            return b12;
        }
    }
    let cov2 = wrc_level_coverage(world_pos, clip_bounds[2]);
    if (cov2 >= 0.999) {
        let s2 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[2], 2u);
        if (s2.sh3.w > 0.01) {
            return s2;
        }
    } else if (cov2 > 1e-4) {
        let s2 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[2], 2u);
        let s3 = sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[3], 3u);
        let b23 = blend_valid_geomerics_l1(s2, s3, cov2, 0.01);
        if (b23.sh3.w > 0.01) {
            return b23;
        }
    }
    return sample_wrc_clipmap_atlas_level(atlas, samp, world_pos, clip_bounds[3], 3u);
}
