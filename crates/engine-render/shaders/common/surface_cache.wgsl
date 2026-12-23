// Shared Phase 4: Compact Toroidal Dual-Level Near-Field Surface Cache
// - 2 clipmap levels (`SC0` 12 m @ 0.375 m, `SC1` 24 m @ 0.75 m) x 32^3 toroidal cells x 16 oct4x4 normal bins
//   = 1,048,576 u32 entries (4.0 MiB, O(1) lookup, zero hash collisions, 100% opposite-side thin-wall isolation!)
// - 32,768 persistent Surface Patches (`ScPatchGeom` 32 B + `ScPatchIrrad` 80 B = 3.5 MiB)
// - Upper-hemisphere cosine-weighted complementary Fibonacci rays -> Geomerics L1 SH (exact White Furnace = 1.0!)

const SC_LEVELS: u32 = 2u;
const SC_GRID_DIM: u32 = 32u;
const SC_NORMAL_BINS: u32 = 16u;
const SC_LEVEL_CELLS: u32 = 524288u;    // 32^3 * 16
const SC_TOTAL_CELLS: u32 = 1048576u;   // 2 * 32^3 * 16 = 4.0 MiB
const SC_MAX_PATCHES: u32 = 32768u;
const SC_MAX_TRACE_PATCHES: u32 = 4096u;
const SC_RAYS_PER_PATCH: u32 = 16u;
const SC_PATCH_VEC4_STRIDE: u32 = 5u;
const SC_BOUNCE_REQ_OFFSET: u32 = 4097u; // SC_MAX_TRACE_PATCHES + 1u
const SC_INVALID_SLOT: u32 = 0xFFFFFFFFu;
const SC_CLAIMED_SLOT: u32 = 0xFFFFFFFEu;
const SC_META_TICK_MASK: u32 = 0x00FFFFFFu;
const SC_META_FLAG_PENDING_SMOOTH: u32 = 0x10000000u;
const SC_META_FLAG_PENDING_SHOCK: u32 = 0x20000000u;
const SC_META_PENDING_MASK: u32 = 0x30000000u;
const SC_META_FLAG_RANK1: u32 = 0x40000000u;
const SC_META_FLAG_QUEUED_DIRTY: u32 = 0x80000000u;
const SC_QUEUE_FLAG_SHOCK: u32 = 1u << 21u;
const SC_QUEUE_FLAG_SMOOTH: u32 = 1u << 22u;
const SC_DIAG_FLAG_CONVERGED: u32 = 1u << 16u;
const SC_DIAG_FLAG_RANK1: u32 = 1u << 17u;

// 96-byte uniform shared by `surface_cache.wgsl`, `world_rc.wgsl` (C0 atlas & skip), and `wrc_reconstruct.wgsl`.
struct SurfaceCacheUniform {
    clip_bounds: array<vec4<f32>, 2>,  // [min_x, min_y, min_z, world_size] for SC0, SC1
    clip_origin: array<vec4<i32>, 2>,  // [ox, oy, oz, 0] world integer grid origin for SC0, SC1
    // [render_w, render_h, max_patches_per_frame, flags]
    // flags: bit0=enabled, bit1=prev_atlas_valid, bit2=force_reset, bit3=frozen, bit4=lighting_changed, bit5=bounce_alloc_on
    screen_meta: vec4<u32>,
    // [frame_tick, bvh_node_count, max_pool_patches, rays_per_patch]
    trace_meta: vec4<u32>,
    // [splat_scale, gi_bounce_gain, t_surf8_limit, far_field_t_max]
    trace_params: vec4<f32>,
};

struct ScPatchGeom {
    anchor_pos_flags: vec4<f32>, // xyz = anchor world_pos (strictly inside cell), w = bitcast<f32>(flags_tick)
    anchor_n_cell: vec4<f32>,    // xyz = unit anchor_n, w = bitcast<f32>(packed_cell_id | (nbin << 20) | (lvl << 24))
};

fn sc_normal_to_oct4_uv(n_in: vec3<f32>) -> vec2<f32> {
    let len2 = dot(n_in, n_in);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in * inverseSqrt(len2), len2 > 1e-6);
    var p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(0.9999));
}

fn sc_normal_to_oct4_bin(n_in: vec3<f32>) -> u32 {
    let uv = sc_normal_to_oct4_uv(n_in);
    let bx = min(u32(floor(uv.x * 4.0)), 3u);
    let by = min(u32(floor(uv.y * 4.0)), 3u);
    return by * 4u + bx;
}

fn sc_oct4_bin_to_normal(nbin: u32) -> vec3<f32> {
    let bx = nbin & 3u;
    let by = (nbin >> 2u) & 3u;
    let uv = (vec2<f32>(f32(bx), f32(by)) + vec2<f32>(0.5)) * 0.25;
    let f = uv * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    let len2 = dot(n, n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n * inverseSqrt(len2), len2 > 1e-6);
}

fn sc_toroidal_cell_id(lvl: u32, ic: vec3<i32>, nbin: u32) -> u32 {
    let tc = vec3<u32>(u32(ic.x & 31i), u32(ic.y & 31i), u32(ic.z & 31i));
    let voxel = (tc.z * SC_GRID_DIM + tc.y) * SC_GRID_DIM + tc.x;
    return ((lvl * 32768u + voxel) * SC_NORMAL_BINS) + (nbin & 15u);
}

fn sc_level_coverage(world_pos: vec3<f32>, bounds: vec4<f32>) -> f32 {
    return wrc_bounds_coverage_margin(world_pos, bounds, 0.12);
}

// Cosine-weighted upper-hemisphere complementary 16-ray Fibonacci half around unit `anchor_n`.
// - `parity = 0` + `parity = 1` cover exact 32-ray Fibonacci disk with mirrored radial parity
//   so BOTH 16-ray halves have identical mean elevation (`cos_theta >= 0.20` -> zero self-grazing!).
// - Per-cell + per-cycle golden azimuth shift uncorrelates neighboring patches completely.
fn sc_cosine_hemisphere_dir_16(
    lane: u32,
    anchor_n: vec3<f32>,
    cell_seed: u32,
    eff_batch: u32
) -> vec3<f32> {
    let parity = eff_batch & 1u;
    let cycle = eff_batch >> 1u;
    let k = lane * 2u + ((lane ^ parity) & 1u);
    let h0 = wrc_hash_u32(cell_seed ^ 0x9E3779B9u);
    let u_phi = fract(f32(h0 & 0xFFFFu) * (1.0 / 65536.0) + f32(cycle) * 0.7548776662);
    let u_r = (f32(k) + 0.5) * (1.0 / 32.0);
    // Clamp sin^2(theta) <= 0.96 -> cos(theta) >= 0.20 (prevents grazing self-hits on curved splats)
    let sin_t = sqrt(clamp(u_r * 0.96, 0.0, 0.96));
    let cos_t = sqrt(max(1.0 - sin_t * sin_t, 0.04));
    let phi = f32(k) * 2.399963229728653 + u_phi * 6.28318530718;

    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(anchor_n.y) > 0.92);
    let t1 = normalize(cross(up, anchor_n));
    let t2 = cross(anchor_n, t1);
    return normalize(t1 * (sin_t * cos(phi)) + t2 * (sin_t * sin(phi)) + anchor_n * cos_t);
}
