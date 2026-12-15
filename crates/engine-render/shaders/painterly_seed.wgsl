// Painterly Pass 2.5B: GPU Visible-Surface 3-Layer Coarse-to-Fine 3D-Anchored Stroke Seeder.
// Dispatched via `dispatch_workgroups_indirect(stroke_dispatch_buf, 0)` over surviving visible splats.
// Bindings (`painterly_seed_run_bgl`): 7 storage buffers (<= 8 WebGPU Core limit, zero indirect conflict).
//   - `cs_seed_vote`: strictly culls occluded splats against `gbuf_depth`, then writes deterministic
//     3D-splat-hash `atomicMin` into each eligible layer tile (L0 24px / L1 12px / L2 6px).
//   - `cs_seed_emit`: winning 3D splats claim their tile via `atomicCompareExchangeWeak` and append
//     `vec2<u32>(splat_idx, layer_id)` into the layer's contiguous segment of `stroke_list`.

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct PainterlyUniform {
    brush_a: vec4<f32>,
    brush_b: vec4<f32>,
    brush_c: vec4<f32>,
    flow_a: vec4<f32>,
    flow_b: vec4<f32>,
    impasto_a: vec4<f32>,
    impasto_b: vec4<f32>,
    ink_a: vec4<f32>,
    ink_b: vec4<f32>,
    frame_col: vec4<f32>,
    history_a: vec4<f32>,
    relief_point: vec4<f32>,
    zone_bounds: array<vec4<f32>, 4>,
    zone_mods: array<vec4<f32>, 4>,
    medium_params: vec4<f32>,
    anime_a: vec4<f32>,
    anime_b: vec4<f32>,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

struct DrawIndirectArgsAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct StrokeDrawBuffer {
    draw_l0: DrawIndirectArgsAtomic,
    draw_l1: DrawIndirectArgsAtomic,
    draw_l2: DrawIndirectArgsAtomic,
    counts: vec4<u32>,
    caps: vec4<u32>,
    grid_l01: vec4<u32>,
    grid_l2: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> paint_u: PainterlyUniform;
@group(0) @binding(2) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(3) var<storage, read> opaque_vals: array<u32>;
@group(0) @binding(4) var<storage, read> sort_vals: array<u32>;
@group(0) @binding(5) var<storage, read> exposure_state: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> tile_min_hash: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> stroke_list: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> stroke_draw: StrokeDrawBuffer;
@group(0) @binding(9) var scene_hdr: texture_2d<f32>;
@group(0) @binding(10) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(11) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(12) var paint_tensor: texture_2d<f32>;

const TILE_L0: u32 = 24u;
const TILE_L1: u32 = 12u;
const TILE_L2: u32 = 6u;

fn hash_splat_3d(splat_idx: u32, seed_byte: u32) -> u32 {
    var h = splat_idx * 0x9E3779B1u ^ (seed_byte * 0x85EBCA77u + 0x27D4EB2Du);
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    h = h ^ (h >> 16u);
    // Keep strictly < 0xFFFFFFFFu so empty tiles (0xFFFFFFFFu) never match
    return h & 0xFFFFFFFEu;
}

struct SeedCandidate {
    valid: bool,
    splat_idx: u32,
    hash_val: u32,
    ipx: vec2<u32>,
    allow_l0: bool,
    allow_l1: bool,
    allow_l2: bool,
};

fn eval_candidate(tid: u32) -> SeedCandidate {
    var out: SeedCandidate;
    out.valid = false;
    let n_earlyz = stroke_draw.counts.x;
    let n_sorted = stroke_draw.counts.y;
    let total_vis = n_earlyz + n_sorted;
    if (tid >= total_vis) {
        return out;
    }

    var splat_idx = 0u;
    if (tid < n_earlyz) {
        if (tid >= arrayLength(&opaque_vals)) {
            return out;
        }
        splat_idx = opaque_vals[tid];
    } else {
        let si = tid - n_earlyz;
        if (si >= arrayLength(&sort_vals)) {
            return out;
        }
        splat_idx = sort_vals[si];
    }
    if (splat_idx >= arrayLength(&projected)) {
        return out;
    }

    let p = projected[splat_idx];
    let radius = p.center_depth_radius.w;
    if (radius <= 0.0 || p.conic_opacity.w < 0.12) {
        return out;
    }

    let dims = vec2<i32>(textureDimensions(gbuf_depth));
    let cpx_f = p.center_depth_radius.xy;
    if (cpx_f.x < 0.0 || cpx_f.y < 0.0 || cpx_f.x >= f32(dims.x) || cpx_f.y >= f32(dims.y)) {
        return out;
    }
    let ipx_i = clamp(vec2<i32>(floor(cpx_f)), vec2<i32>(0), dims - vec2<i32>(1));

    // Strict Visible-Surface Occlusion Cull:
    // Reject all background-sky & occluded interior/backface splats immediately!
    let g_alb_a = textureLoad(gbuf_albedo, ipx_i, 0).a;
    if (g_alb_a < 0.08) {
        return out;
    }
    let g_depth = textureLoad(gbuf_depth, ipx_i, 0).r;
    if (g_depth <= 1e-4 || g_depth >= 900.0) {
        return out;
    }
    let splat_depth = p.center_depth_radius.z;
    let depth_tol = max(0.20, g_depth * 0.055);
    if (abs(splat_depth - g_depth) > depth_tol) {
        return out;
    }

    let detail = textureLoad(paint_tensor, ipx_i, 0).z;
    let exp_mult = max(exposure_state[0].x, 1e-4);
    let hdr_rgb = max(textureLoad(scene_hdr, ipx_i, 0).rgb * exp_mult, vec3<f32>(0.0));
    let exp_lum = dot(hdr_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let is_emissive_spike = exp_lum > 2.6;

    let meta_bits = bitcast<u32>(p.normal_meta.w);
    let seed_byte = (meta_bits >> 24u) & 0xFFu;

    out.valid = true;
    out.splat_idx = splat_idx;
    out.hash_val = hash_splat_3d(splat_idx, seed_byte);
    out.ipx = vec2<u32>(ipx_i);
    // Coarse-to-Fine layer assignment:
    // - L0 (24x24px): broad strokes ONLY on calm low-detail non-emissive planes
    // - L1 (12x12px): mid-scale form strokes across general surfaces (never emissive spikes)
    // - L2 (6x6px):   crisp fine strokes on edges, architectural details & luminous highlights
    let medium = u32(paint_u.medium_params.x + 0.5);
    let l2_detail_thresh = select(0.22, 0.16, medium == 3u);
    out.allow_l0 = (detail < 0.45) && !is_emissive_spike;
    out.allow_l1 = (detail < 0.85) && (exp_lum <= 3.6);
    out.allow_l2 = (detail >= l2_detail_thresh) || (exp_lum > 1.8);
    return out;
}

@compute @workgroup_size(256)
fn cs_seed_vote(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cand = eval_candidate(gid.x);
    if (!cand.valid) {
        return;
    }

    let tile_len = arrayLength(&tile_min_hash);
    if (cand.allow_l0) {
        let cols0 = stroke_draw.grid_l01.x;
        let t0 = (cand.ipx.y / TILE_L0) * cols0 + (cand.ipx.x / TILE_L0);
        if (t0 < stroke_draw.caps.x && t0 < tile_len) {
            if (cand.hash_val < atomicLoad(&tile_min_hash[t0])) {
                atomicMin(&tile_min_hash[t0], cand.hash_val);
            }
        }
    }
    if (cand.allow_l1) {
        let cols1 = stroke_draw.grid_l01.z;
        let off1 = stroke_draw.grid_l2.z;
        let local1 = (cand.ipx.y / TILE_L1) * cols1 + (cand.ipx.x / TILE_L1);
        let t1 = off1 + local1;
        if (local1 < stroke_draw.caps.y && t1 < tile_len) {
            if (cand.hash_val < atomicLoad(&tile_min_hash[t1])) {
                atomicMin(&tile_min_hash[t1], cand.hash_val);
            }
        }
    }
    if (cand.allow_l2) {
        let cols2 = stroke_draw.grid_l2.x;
        let off2 = stroke_draw.grid_l2.w;
        let local2 = (cand.ipx.y / TILE_L2) * cols2 + (cand.ipx.x / TILE_L2);
        let t2 = off2 + local2;
        if (local2 < stroke_draw.caps.z && t2 < tile_len) {
            if (cand.hash_val < atomicLoad(&tile_min_hash[t2])) {
                atomicMin(&tile_min_hash[t2], cand.hash_val);
            }
        }
    }
}

@compute @workgroup_size(256)
fn cs_seed_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cand = eval_candidate(gid.x);
    if (!cand.valid) {
        return;
    }

    let tile_len = arrayLength(&tile_min_hash);
    let list_len = arrayLength(&stroke_list);

    if (cand.allow_l0) {
        let cols0 = stroke_draw.grid_l01.x;
        let t0 = (cand.ipx.y / TILE_L0) * cols0 + (cand.ipx.x / TILE_L0);
        if (t0 < stroke_draw.caps.x && t0 < tile_len && atomicLoad(&tile_min_hash[t0]) == cand.hash_val) {
            let ex = atomicCompareExchangeWeak(&tile_min_hash[t0], cand.hash_val, 0xFFFFFFFFu);
            if (ex.exchanged) {
                let slot = atomicAdd(&stroke_draw.draw_l0.instance_count, 1u);
                if (slot < stroke_draw.caps.x && slot < list_len) {
                    stroke_list[slot] = vec2<u32>(cand.splat_idx, 0u);
                }
            }
        }
    }
    if (cand.allow_l1) {
        let cols1 = stroke_draw.grid_l01.z;
        let off1 = stroke_draw.grid_l2.z;
        let local1 = (cand.ipx.y / TILE_L1) * cols1 + (cand.ipx.x / TILE_L1);
        let t1 = off1 + local1;
        if (local1 < stroke_draw.caps.y && t1 < tile_len && atomicLoad(&tile_min_hash[t1]) == cand.hash_val) {
            let ex = atomicCompareExchangeWeak(&tile_min_hash[t1], cand.hash_val, 0xFFFFFFFFu);
            if (ex.exchanged) {
                let slot = atomicAdd(&stroke_draw.draw_l1.instance_count, 1u);
                let dst = off1 + slot;
                if (slot < stroke_draw.caps.y && dst < list_len) {
                    stroke_list[dst] = vec2<u32>(cand.splat_idx, 1u);
                }
            }
        }
    }
    if (cand.allow_l2) {
        let cols2 = stroke_draw.grid_l2.x;
        let off2 = stroke_draw.grid_l2.w;
        let local2 = (cand.ipx.y / TILE_L2) * cols2 + (cand.ipx.x / TILE_L2);
        let t2 = off2 + local2;
        if (local2 < stroke_draw.caps.z && t2 < tile_len && atomicLoad(&tile_min_hash[t2]) == cand.hash_val) {
            let ex = atomicCompareExchangeWeak(&tile_min_hash[t2], cand.hash_val, 0xFFFFFFFFu);
            if (ex.exchanged) {
                let slot = atomicAdd(&stroke_draw.draw_l2.instance_count, 1u);
                let dst = off2 + slot;
                if (slot < stroke_draw.caps.z && dst < list_len) {
                    stroke_list[dst] = vec2<u32>(cand.splat_idx, 2u);
                }
            }
        }
    }
}
