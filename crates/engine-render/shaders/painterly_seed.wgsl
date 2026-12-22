// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`, `SHADING_UNLIT`, `SHADING_TWOSIDED_FOLIAGE`).
// Painterly Pass 2.5B: GPU Visible-Surface 3-Layer Coarse-to-Fine 3D-Anchored Stroke Seeder.
// Dispatched via `dispatch_workgroups_indirect(stroke_dispatch_buf, 0)` over surviving visible splats.
// Bindings (`painterly_seed_run_bgl`): 7 storage buffers (<= 8 WebGPU Core limit, zero indirect conflict).
//   - `cs_seed_vote`: strictly culls occluded splats against `gbuf_depth`, evaluates per-medium seeding gates,
//     then writes deterministic 3D-splat-hash `atomicMin` into each eligible layer tile (data-driven `stroke_draw.tiles`).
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

struct StyleUniform {
    splat_params: vec4<f32>,
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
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
    seed_tiles: vec4<u32>,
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
    tiles: vec4<u32>,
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
@group(0) @binding(13) var<uniform> style: StyleUniform;
@group(0) @binding(14) var gbuf_pbr: texture_2d<u32>;
@group(0) @binding(15) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(16) var direct_hdr: texture_2d<f32>;

fn hash_splat_3d(splat_idx: u32, seed_byte: u32) -> u32 {
    var h = (splat_idx * 0x9E3779B1u) ^ (seed_byte * 0x85EBCA77u + 0x27D4EB2Du);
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
    out.allow_l0 = false;
    out.allow_l1 = false;
    out.allow_l2 = false;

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
    if (radius <= 0.0 || p.conic_opacity.w < 0.12 || (p.entity_meta.w & (0x00080000u | 0x80000000u)) != 0u) {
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
    let alb_a = textureLoad(gbuf_albedo, ipx_i, 0);
    if (alb_a.a < 0.08) {
        return out;
    }
    let g_depth = textureLoad(gbuf_depth, ipx_i, 0).r;
    if (g_depth <= 1e-4 || g_depth >= 50000.0) {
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

    let pbr_u = textureLoad(gbuf_pbr, ipx_i, 0);
    let rough = f32(pbr_u.r) / 255.0;
    let ao = f32(pbr_u.b) / 255.0;
    let shading_model = pbr_u.a & 0xFu;

    let n_world = decode_octahedral_normal(textureLoad(gbuf_normal, ipx_i, 0).xy);
    let sun_len_sq = dot(style.sun_relight.xyz, style.sun_relight.xyz);
    let sun_dir = select(
        vec3<f32>(0.0, 1.0, 0.0),
        style.sun_relight.xyz * inverseSqrt(max(sun_len_sq, 1e-6)),
        sun_len_sq > 1e-6
    );
    let ndotl = dot(n_world, sun_dir);

    // Scaled textureLoad into `direct_hdr` (may run at half or full resolution)
    let ldims = vec2<i32>(textureDimensions(direct_hdr));
    let uv_c = (vec2<f32>(ipx_i) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let lpx = clamp(vec2<i32>(floor(uv_c * vec2<f32>(ldims))), vec2<i32>(0), ldims - vec2<i32>(1));
    let shadow_vis = clamp(textureLoad(direct_hdr, lpx, 0).a, 0.0, 1.0);

    let meta_bits = bitcast<u32>(p.normal_meta.w);
    let seed_byte = (meta_bits >> 24u) & 0xFFu;
    let h = hash_splat_3d(splat_idx, seed_byte);

    out.valid = true;
    out.splat_idx = splat_idx;
    out.hash_val = h;
    out.ipx = vec2<u32>(ipx_i);

    let medium = u32(paint_u.medium_params.x + 0.5);
    if (medium == 0u) {
        // ─── OIL (Sculpted / Fortiche): calm planar facets + form/terminator sculpting + crisp spec/edge flicks ───
        out.allow_l0 = (detail < 0.32) && !is_emissive_spike;
        out.allow_l1 = (((detail >= 0.12) && (detail < 0.78)) || (abs(ndotl * shadow_vis - 0.12) < 0.28))
            && (exp_lum <= 3.6);
        out.allow_l2 = (detail >= 0.28) || (rough < 0.35 && exp_lum > 1.2);
    } else if (medium == 1u) {
        // ─── IMPASTO (Heavy-Body / Palette Knife): bold high-coverage sweeps + "fat over lean" sunlit dabs ───
        out.allow_l0 = (detail < 0.55) && !is_emissive_spike;
        out.allow_l1 = (detail < 0.88) && (exp_lum <= 3.8);
        out.allow_l2 = (detail >= 0.24) || (exp_lum > 0.85 && shadow_vis > 0.45);
    } else if (medium == 2u) {
        // ─── WATERCOLOR (Cold-Press Wash): sparse broad airy blooms + dry-brush edge accents ONLY ───
        out.allow_l0 = (detail < 0.50) && !is_emissive_spike && ((h % 100u) < 55u);
        out.allow_l1 = (detail < 0.78) && (exp_lum <= 3.4) && ((h % 100u) < 75u);
        out.allow_l2 = detail >= 0.38;
    } else {
        // ─── ANIME CEL (Hand-Painted NPR): selective shadow terminator + foliage + specular ONLY! ───
        let raw_alb = max(alb_a.rgb / max(alb_a.a, 0.12), vec3<f32>(0.06));
        let demod_irr = hdr_rgb / raw_alb;
        let e_scene = dot(demod_irr, vec3<f32>(0.2126, 0.7152, 0.0722));
        let e_norm = e_scene / (e_scene + 0.65);
        let sun_active = smoothstep(0.02, 0.20, style.sun_color.w);
        let sun_guide = smoothstep(-0.18, 0.72, ndotl)
            * mix(0.26, 1.0, shadow_vis)
            * mix(0.68, 1.0, ao);
        let l_cel = clamp(mix(e_norm, sun_guide, 0.52 * sun_active), 0.0, 1.0);

        let is_foliage = shading_model == SHADING_TWOSIDED_FOLIAGE;
        let is_unlit = (shading_model == SHADING_UNLIT) || (e_scene > 3.6 && exp_lum > 1.8);
        let near_term = !is_unlit && (min(abs(l_cel - 0.50), abs(l_cel - 0.21)) < 0.13);

        out.allow_l0 = is_foliage && (detail < 0.55);
        out.allow_l1 = near_term || is_foliage;
        out.allow_l2 = (near_term && (detail > 0.10))
            || is_foliage
            || (!is_unlit && exp_lum > 1.6 && rough < 0.38);
    }
    return out;
}

@compute @workgroup_size(256)
fn cs_seed_vote(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cand = eval_candidate(gid.x);
    if (!cand.valid) {
        return;
    }

    let tile_l0 = max(stroke_draw.tiles.x, 4u);
    let tile_l1 = max(stroke_draw.tiles.y, 4u);
    let tile_l2 = max(stroke_draw.tiles.z, 4u);
    let tile_len = arrayLength(&tile_min_hash);

    if (cand.allow_l0) {
        let cols0 = stroke_draw.grid_l01.x;
        let t0 = (cand.ipx.y / tile_l0) * cols0 + (cand.ipx.x / tile_l0);
        if (t0 < stroke_draw.caps.x && t0 < tile_len) {
            if (cand.hash_val < atomicLoad(&tile_min_hash[t0])) {
                atomicMin(&tile_min_hash[t0], cand.hash_val);
            }
        }
    }
    if (cand.allow_l1) {
        let cols1 = stroke_draw.grid_l01.z;
        let off1 = stroke_draw.grid_l2.z;
        let local1 = (cand.ipx.y / tile_l1) * cols1 + (cand.ipx.x / tile_l1);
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
        let local2 = (cand.ipx.y / tile_l2) * cols2 + (cand.ipx.x / tile_l2);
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

    let tile_l0 = max(stroke_draw.tiles.x, 4u);
    let tile_l1 = max(stroke_draw.tiles.y, 4u);
    let tile_l2 = max(stroke_draw.tiles.z, 4u);
    let tile_len = arrayLength(&tile_min_hash);
    let list_len = arrayLength(&stroke_list);

    if (cand.allow_l0) {
        let cols0 = stroke_draw.grid_l01.x;
        let t0 = (cand.ipx.y / tile_l0) * cols0 + (cand.ipx.x / tile_l0);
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
        let local1 = (cand.ipx.y / tile_l1) * cols1 + (cand.ipx.x / tile_l1);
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
        let local2 = (cand.ipx.y / tile_l2) * cols2 + (cand.ipx.x / tile_l2);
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
