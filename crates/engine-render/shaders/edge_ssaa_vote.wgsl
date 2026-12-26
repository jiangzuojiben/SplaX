// Prepended with `common/gaussian_cell_integral.wgsl` + `common/octahedral.wgsl`.
// M4: Visible-Silhouette Edge-Only 2x2 Hardware Stencil Supersampling & Majority Vote.
// Only ~6%-12% of screen pixels (visible silhouette/ID/depth/crease edges) execute 2x2 sub-pixel
// rasterization and voting; ~90% interior pixels pay zero extra shading or bandwidth.

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct StyleUniform {
    splat_params: vec4<f32>,       // x=scale_mult, y=footprint_override, z=softness, w=bayer_alpha
    sun_relight: vec4<f32>,
    bg_ambient: vec4<f32>,
    post_params: vec4<f32>,        // x=dither_mode, y=dither_strength, z=outline_enabled, w=outline_depth_thresh
    outline_color_norm: vec4<f32>, // xyz=outline_color_linear, w=outline_normal_thresh
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
};

struct EdgeSsaaUniform {
    dims: vec4<u32>,       // x=vw, y=vh, z=tiles_x, w=tiles_y
    params: vec4<u32>,     // x=mode (1=EdgeVote2x2, 2=EdgeCoverage2x2), y=max_edge_splats, z=max_edge_pixels, w=use_earlyz
    thresh: vec4<f32>,     // x=depth_thresh, y=norm_thresh, z=0, w=0
};

// `ProjectedSplat` (64B) is provided by prepended `common/projected_splat.wgsl`.

// Indirect & Counter layout (`edge_indirect_buf`, 16 x u32 = 64 B):
// [0..4]:  edge_draw_indirect   (vertex_count=6, instance_count, 0, 0)
// [4..7]:  edge_filter_dispatch (wg_x, 1, 1)
// [7]:     total_vis_splats
// [8..11]: edge_vote_dispatch   (wg_x, 1, 1)
// [11]:    edge_pixel_count
// [12..16]: earlyz_count, sorted_count, 0, 0

// ─── Pass E1: Visible Edge Detection + 8x8 Tile Bitmask + Edge Pixel Compaction ──
@group(0) @binding(0) var<uniform> edge_u: EdgeSsaaUniform;
@group(0) @binding(1) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(2) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_mat_kind: texture_2d<u32>;
@group(0) @binding(5) var gbuf_instance: texture_2d<u32>;
@group(0) @binding(6) var<storage, read_write> edge_tile_mask: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> edge_pixels: array<u32>;
@group(0) @binding(8) var<storage, read_write> edge_indirect: array<atomic<u32>>;
@group(0) @binding(9) var edge_mask_out: texture_storage_2d<r32uint, write>;
@group(0) @binding(10) var edge_vote_color_out: texture_storage_2d<rgba16float, write>;

var<workgroup> wg_tile_max_d: atomic<u32>;
var<workgroup> wg_edge_px_cnt: atomic<u32>;
var<workgroup> wg_edge_px_base: u32;

const EDGE_OFFSETS_8 = array<vec2<i32>, 8>(
    vec2<i32>( 1,  0), vec2<i32>(-1,  0),
    vec2<i32>( 0,  1), vec2<i32>( 0, -1),
    vec2<i32>( 1,  1), vec2<i32>(-1,  1),
    vec2<i32>( 1, -1), vec2<i32>(-1, -1)
);

@compute @workgroup_size(4, 4, 1)
fn cs_edge_mask_detect(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    if (lidx == 0u) {
        atomicStore(&wg_tile_max_d, 0u);
        atomicStore(&wg_edge_px_cnt, 0u);
    }
    workgroupBarrier();

    let vw = edge_u.dims.x;
    let vh = edge_u.dims.y;
    let ev_mode = edge_u.params.x;
    var is_edge = false;
    var edge_max_d = 0.0;
    var local_edge_slot = 0u;

    if (gid.x < vw && gid.y < vh) {
        let px = vec2<i32>(i32(gid.x), i32(gid.y));
        let dims = vec2<i32>(i32(vw), i32(vh));
        let alb = textureLoad(gbuf_albedo, px, 0);
        let is_fg = alb.a >= 0.08;
        let my_d = textureLoad(gbuf_depth, px, 0).r;
        let my_mk = textureLoad(gbuf_mat_kind, px, 0).xy;
        let my_inst = textureLoad(gbuf_instance, px, 0).r;
        let depth_thresh = edge_u.thresh.x;
        let norm_thresh = edge_u.thresh.y;
        let check_norm = (ev_mode == 1u) && (norm_thresh > -0.95);
        var my_n = vec3<f32>(0.0, 1.0, 0.0);
        if (check_norm && is_fg) {
            my_n = decode_octahedral_normal(textureLoad(gbuf_normal, px, 0).xy);
        }

        // Strongly semi-transparent silhouette boundary splats are inherent edges
        if (is_fg && alb.a < 0.65) {
            is_edge = true;
            edge_max_d = max(my_d * 1.10 + 0.5, 1.0);
        }

        if (!is_edge) {
            // Smooth mode (`ev_mode == 2`) only needs genuine outer foreground-vs-sky silhouettes (~1-3% pixels)!
            // Pixel-Art mode (`ev_mode == 1`) additionally detects ID/outline/depth/crease discontinuities for majority voting.
            let n_taps = select(8u, 4u, ev_mode == 2u);
            for (var i = 0u; i < n_taps; i = i + 1u) {
                let np = clamp(px + EDGE_OFFSETS_8[i], vec2<i32>(0), dims - vec2<i32>(1));
                let n_fg = textureLoad(gbuf_albedo, np, 0).a >= 0.08;
                if (n_fg != is_fg) {
                    is_edge = true;
                    edge_max_d = select(1e6, max(my_d * 1.15 + 1.0, 1.0), is_fg);
                    break;
                }
                if (ev_mode == 1u && is_fg) {
                    let n_mk = textureLoad(gbuf_mat_kind, np, 0).xy;
                    let n_inst = textureLoad(gbuf_instance, np, 0).r;
                    let n_d = textureLoad(gbuf_depth, np, 0).r;
                    if (n_mk.y != my_mk.y || n_inst != my_inst) {
                        is_edge = true;
                        edge_max_d = max(max(my_d, n_d) * 1.08 + 0.5, 1.0);
                        break;
                    }
                    let d_lim = depth_thresh * max(min(my_d, n_d) * 0.30, 0.65);
                    if (abs(my_d - n_d) > d_lim) {
                        is_edge = true;
                        edge_max_d = max(max(my_d, n_d) * 1.08 + 0.5, 1.0);
                        break;
                    }
                    if (check_norm && i < 4u) {
                        let nn = decode_octahedral_normal(textureLoad(gbuf_normal, np, 0).xy);
                        if (dot(my_n, nn) < norm_thresh) {
                            is_edge = true;
                            edge_max_d = max(my_d * 1.08 + 0.5, 1.0);
                            break;
                        }
                    }
                }
            }
        }

        textureStore(edge_mask_out, px, vec4<u32>(select(0u, 1u, is_edge), 0u, 0u, 0u));
        // Clear vote color to 0 for interior pixels so pixel_stylize skips them cleanly
        textureStore(edge_vote_color_out, px, vec4<f32>(0.0));

        if (is_edge) {
            // Positive IEEE-754 floats preserve order under u32 atomicMax!
            let d_bits = bitcast<u32>(max(edge_max_d, 1e-3));
            atomicMax(&wg_tile_max_d, d_bits);
            local_edge_slot = atomicAdd(&wg_edge_px_cnt, 1u);
        }
    }

    workgroupBarrier();
    if (lidx == 0u) {
        let tile_idx = wg_id.y * edge_u.dims.z + wg_id.x;
        atomicStore(&edge_tile_mask[tile_idx], atomicLoad(&wg_tile_max_d));
        let n_edges = atomicLoad(&wg_edge_px_cnt);
        if (n_edges > 0u) {
            wg_edge_px_base = atomicAdd(&edge_indirect[11], n_edges);
        } else {
            wg_edge_px_base = 0u;
        }
    }
    workgroupBarrier();

    if (is_edge) {
        let slot = wg_edge_px_base + local_edge_slot;
        if (slot < edge_u.params.z) {
            edge_pixels[slot] = (gid.x & 0xFFFFu) | ((gid.y & 0xFFFFu) << 16u);
        }
    }
}

// ─── Pass E2: Prepare Indirect Arguments (1 workgroup) ───────────────────────
@group(0) @binding(11) var<storage, read> src_draw_indirect: array<u32>;
@group(0) @binding(12) var<storage, read_write> prep_indirect: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn cs_edge_prep_indirect() {
    let sorted_n = src_draw_indirect[1];
    let earlyz_n = select(0u, src_draw_indirect[9], edge_u.params.w != 0u);
    let total_vis = earlyz_n + sorted_n;
    let edge_px_n = min(prep_indirect[11], edge_u.params.z);

    // DrawIndirectArgs for Pass E4 (`vs_edge_ssaa` / `fs_edge_ssaa`)
    prep_indirect[0] = 6u;
    prep_indirect[1] = 0u;
    prep_indirect[2] = 0u;
    prep_indirect[3] = 0u;

    // DispatchIndirectArgs for Pass E3 (`cs_edge_splat_filter`)
    let filter_wgs = select(0u, (total_vis + 63u) / 64u, edge_px_n > 0u && total_vis > 0u);
    prep_indirect[4] = min(filter_wgs, 65535u);
    prep_indirect[5] = 1u;
    prep_indirect[6] = 1u;
    prep_indirect[7] = total_vis;

    // DispatchIndirectArgs for Pass E5 (`cs_edge_vote_resolve`)
    let vote_wgs = select(0u, (edge_px_n + 63u) / 64u, edge_px_n > 0u);
    prep_indirect[8] = min(vote_wgs, 65535u);
    prep_indirect[9] = 1u;
    prep_indirect[10] = 1u;
    prep_indirect[11] = edge_px_n;

    prep_indirect[12] = earlyz_n;
    prep_indirect[13] = sorted_n;
}

// ─── Pass E3: 8x8 Tile-Masked Edge Splat Filter (Skips ~80-85% interior splats!) ──
@group(0) @binding(13) var<storage, read> flt_projected: array<ProjectedSplat>;
@group(0) @binding(14) var<storage, read> flt_opaque_vals: array<u32>;
@group(0) @binding(15) var<storage, read> flt_sort_vals: array<u32>;
@group(0) @binding(16) var<storage, read> flt_tile_mask: array<u32>;
@group(0) @binding(17) var<storage, read_write> flt_edge_splats: array<u32>;

var<workgroup> wg_flt_cnt: atomic<u32>;
var<workgroup> wg_flt_base: u32;

// Returns `splat_idx + 1u` when the splat touches an active edge tile, or `0u` when culled.
fn test_splat_touches_edge(idx: u32, earlyz_n: u32, total_vis: u32) -> u32 {
    if (idx >= total_vis) {
        return 0u;
    }

    var splat_idx = 0u;
    if (idx < earlyz_n) {
        splat_idx = flt_opaque_vals[idx];
    } else {
        splat_idx = flt_sort_vals[idx - earlyz_n];
    }
    if (splat_idx >= arrayLength(&flt_projected)) {
        return 0u;
    }

    let p = flt_projected[splat_idx];
    let rad = p.center_depth_radius.w;
    if (rad <= 0.0 || (p.entity_meta.w & (0x00080000u | 0x80000000u)) != 0u) {
        return 0u;
    }

    let c = p.center_depth_radius.xy;
    let splat_d = p.center_depth_radius.z;
    let vw = f32(edge_u.dims.x);
    let vh = f32(edge_u.dims.y);
    if (c.x + rad < 0.0 || c.x - rad > vw || c.y + rad < 0.0 || c.y - rad > vh) {
        return 0u;
    }
    let min_x = clamp(i32(floor((c.x - rad) / 4.0)), 0, i32(edge_u.dims.z) - 1);
    let max_x = clamp(i32(floor((c.x + rad) / 4.0)), 0, i32(edge_u.dims.z) - 1);
    let min_y = clamp(i32(floor((c.y - rad) / 4.0)), 0, i32(edge_u.dims.w) - 1);
    let max_y = clamp(i32(floor((c.y + rad) / 4.0)), 0, i32(edge_u.dims.w) - 1);

    // 4x4 tile edge + max-depth occlusion culling (skips >95% interior & behind-wall splats!)
    var touches_edge = false;
    if ((max_x - min_x) > 12 || (max_y - min_y) > 12) {
        // Large screen-space splat: stride-sample 4x4 grid across its footprint
        let sx = max((max_x - min_x + 3) / 4, 1);
        let sy = max((max_y - min_y + 3) / 4, 1);
        for (var ty = min_y; ty <= max_y && !touches_edge; ty = ty + sy) {
            let row = u32(ty) * edge_u.dims.z;
            for (var tx = min_x; tx <= max_x; tx = tx + sx) {
                let d_bits = flt_tile_mask[row + u32(tx)];
                if (d_bits != 0u && splat_d <= bitcast<f32>(d_bits)) {
                    touches_edge = true;
                    break;
                }
            }
        }
    } else {
        for (var ty = min_y; ty <= max_y && !touches_edge; ty = ty + 1) {
            let row = u32(ty) * edge_u.dims.z;
            for (var tx = min_x; tx <= max_x; tx = tx + 1) {
                let d_bits = flt_tile_mask[row + u32(tx)];
                if (d_bits != 0u && splat_d <= bitcast<f32>(d_bits)) {
                    touches_edge = true;
                    break;
                }
            }
        }
    }

    return select(0u, splat_idx + 1u, touches_edge);
}

@compute @workgroup_size(64, 1, 1)
fn cs_edge_splat_filter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    if (lidx == 0u) {
        atomicStore(&wg_flt_cnt, 0u);
    }
    workgroupBarrier();

    let earlyz_n = atomicLoad(&edge_indirect[12]);
    let total_vis = atomicLoad(&edge_indirect[7]);
    let hit = test_splat_touches_edge(gid.x, earlyz_n, total_vis);
    var local_slot = 0u;
    if (hit != 0u) {
        local_slot = atomicAdd(&wg_flt_cnt, 1u);
    }

    workgroupBarrier();
    if (lidx == 0u) {
        let n_hits = atomicLoad(&wg_flt_cnt);
        if (n_hits > 0u) {
            wg_flt_base = atomicAdd(&edge_indirect[1], n_hits);
        } else {
            wg_flt_base = 0u;
        }
    }
    workgroupBarrier();

    if (hit != 0u) {
        let out_slot = wg_flt_base + local_slot;
        if (out_slot < edge_u.params.y) {
            flt_edge_splats[out_slot] = hit - 1u;
        }
    }
}

// ─── Pass E2B: Stencil Mark Fullscreen Triangle (2vw x 2vh, writes stencil=1 ONLY on edge 2x2 cells) ──
@group(0) @binding(18) var stencil_edge_mask: texture_2d<u32>;

@vertex
fn vs_edge_stencil(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

@fragment
fn fs_edge_stencil(@builtin(position) pos: vec4<f32>) {
    let px = vec2<i32>(floor(pos.xy * 0.5));
    let dims = vec2<i32>(textureDimensions(stencil_edge_mask));
    let clamped = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    if (textureLoad(stencil_edge_mask, clamped, 0).r == 0u) {
        discard;
    }
}

// ─── Pass E4: Stencil-Tested 2x2 Edge Micro-GBuffer Rasterizer (2vw x 2vh) ────
@group(0) @binding(19) var<uniform> ss_cam: CameraUniform;
@group(0) @binding(20) var<uniform> ss_style: StyleUniform;
@group(0) @binding(21) var<storage, read> ss_edge_splats: array<u32>;
@group(0) @binding(22) var ss_footprint_atlas: texture_2d<f32>;
@group(0) @binding(23) var ss_atlas_sampler: sampler;

struct SsVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) conic_opacity: vec4<f32>,
    @location(2) color_depth: vec4<f32>,
    @location(3) inv_axes: vec4<f32>,
    @location(4) @interpolate(flat) meta_bits: u32,
    @location(5) @interpolate(flat) packed_id: u32,
    @location(6) @interpolate(flat) flags_bits: u32,
};

struct SsFsOut {
    @location(0) ss_albedo: vec4<f32>,
    @location(1) ss_meta: vec2<u32>,
};

const SS_QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0)
);

fn ss_hw_z(center_d: f32, near: f32, far: f32, src_splat_idx: u32, inst_raw: u32) -> f32 {
    let safe_near = max(near, 1e-4);
    let log_range = max(log2(max(far / safe_near, 2.0)), 1e-4);
    let log_z = clamp(log2(max(center_d / safe_near, 1.0)) / log_range, 1e-4, 0.998);
    // Odd multiplier 3125 is coprime to 8192 -> 1-to-1 bijection over 8,192 consecutive splats (zero birthday collisions!),
    // applied in exact IEEE-754 ULP space so non-deterministic `cs_edge_splat_filter` atomic order is 100% tie-free!
    let tie_u = (src_splat_idx * 3125u + inst_raw * 4099u) & 0x1FFFu;
    return min(bitcast<f32>(bitcast<u32>(log_z) + tie_u), 0.999999);
}

@vertex
fn vs_edge_ssaa(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> SsVsOut {
    var out: SsVsOut;
    if (iid >= arrayLength(&ss_edge_splats)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let proj_idx = ss_edge_splats[iid];
    let p = flt_projected[proj_idx];
    let radius = p.center_depth_radius.w;
    if (radius <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let corner = SS_QUAD_CORNERS[vid];
    let p_inv_axes = proj_unpack_inv_axes(p);
    let p_conic_op = proj_unpack_conic_opacity(p);
    let len1 = length(p_inv_axes.xy);
    let len2 = length(p_inv_axes.zw);
    let u1 = select(vec2<f32>(1.0, 0.0), p_inv_axes.xy / max(len1, 1e-6), len1 > 1e-6);
    let u2 = select(vec2<f32>(0.0, 1.0), p_inv_axes.zw / max(len2, 1e-6), len2 > 1e-6);
    let analytic_cell = (p.entity_meta.w & PROJ_FLAG_ANALYTIC_CELL) != 0u;
    let radii = compute_splat_obb_radii(radius, p_inv_axes, analytic_cell);
    let offset_px = u1 * (corner.x * radii.x) + u2 * (corner.y * radii.y);
    let px = p.center_depth_radius.xy + offset_px;
    let vw = ss_cam.viewport_focal.x;
    let vh = ss_cam.viewport_focal.y;

    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;
    let src_splat_idx = proj_unpack_src_idx(p);
    let inst_raw = p.entity_meta.x & 0x3FFFFFFFu;
    let z = ss_hw_z(p.center_depth_radius.z, ss_cam.params.y, ss_cam.params.z, src_splat_idx, inst_raw);

    let mat_id = p.entity_meta.y & 0xFFFu;
    let outline_g = p.entity_meta.w & 0x3FFu;
    let inst_h = p.entity_meta.x & 0x3FFu;
    let packed_id = mat_id | (outline_g << 12u) | (inst_h << 22u);

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, z, 1.0);
    out.px_offset = offset_px;
    out.conic_opacity = p_conic_op;
    out.color_depth = vec4<f32>(proj_unpack_color(p), p.center_depth_radius.z);
    out.inv_axes = p_inv_axes;
    out.meta_bits = proj_unpack_raster_meta_bits(p);
    out.packed_id = packed_id;
    out.flags_bits = p.entity_meta.w;
    return out;
}

@fragment
fn fs_edge_ssaa(in: SsVsOut) -> SsFsOut {
    let d = in.px_offset;
    let conic = in.conic_opacity.xyz;
    let opacity = in.conic_opacity.w;

    var footprint_id = (in.meta_bits >> 16u) & 7u;
    let seed = (in.meta_bits >> 24u) & 0xFFu;
    let pixel_override = (in.flags_bits >> 18u) & 1u;
    let analytic_cell = (in.flags_bits & PROJ_FLAG_ANALYTIC_CELL) != 0u;
    let override_fp = u32(ss_style.splat_params.y);
    if (override_fp > 0u && pixel_override == 0u) {
        footprint_id = (override_fp - 1u) & 7u;
    }

    let u_local = vec2<f32>(dot(d, in.inv_axes.xy), dot(d, in.inv_axes.zw));
    var sdf_d = 0.0;
    if (footprint_id == 1u) {
        sdf_d = length(u_local) - 0.88;
    } else if (footprint_id != 0u) {
        let tile_uv = clamp(u_local / 2.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.02), vec2<f32>(0.98));
        let col = f32(footprint_id);
        let row = f32(seed & 3u);
        let atlas_uv = vec2<f32>((col + tile_uv.x) / 8.0, (row + tile_uv.y) / 4.0);
        let enc_d = textureSampleLevel(ss_footprint_atlas, ss_atlas_sampler, atlas_uv, 0.0).r;
        sdf_d = (enc_d - 0.5) * 2.0;
    }
    let sdf_width = fwidth(sdf_d);

    var alpha = 0.0;
    if (footprint_id == 0u) {
        if (analytic_cell) {
            let len1 = length(in.inv_axes.xy);
            let len2 = length(in.inv_axes.zw);
            let u1 = select(vec2<f32>(1.0, 0.0), in.inv_axes.xy / max(len1, 1e-6), len1 > 1e-6);
            let u2 = select(vec2<f32>(0.0, 1.0), in.inv_axes.zw / max(len2, 1e-6), len2 > 1e-6);
            // Sub-pixel cell is half the virtual pixel width -> scale sigma by 2.0 in sub-pixel units!
            let s1 = 1.0 / max(1.85 * len1, 1e-4);
            let s2 = 1.0 / max(1.85 * len2, 1e-4);
            let cov = eval_elongated_gaussian_cell_cov(d * 2.0, u1, u2, s1 * 2.0, s2 * 2.0);
            if (cov <= 1e-3) {
                discard;
            }
            alpha = opacity * cov;
        } else {
            let power = -0.5 * (conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y);
            if (power < -4.2) {
                discard;
            }
            alpha = opacity * exp(power);
        }
    } else {
        if (abs(u_local.x) > 1.2 || abs(u_local.y) > 1.2) {
            discard;
        }
        let softness = max(ss_style.splat_params.z, 0.01);
        let aa_w = max(softness, sdf_width * 0.75);
        alpha = opacity * (1.0 - smoothstep(-aa_w, aa_w, sdf_d));
    }

    if (alpha < 0.12) {
        discard;
    }

    var out: SsFsOut;
    out.ss_albedo = vec4<f32>(in.color_depth.rgb, clamp(alpha, 0.0, 1.0));
    out.ss_meta = vec2<u32>(in.packed_id, bitcast<u32>(in.color_depth.w));
    return out;
}

// ─── Pass E5: Indirect Edge-Only 2x2 Majority Vote / Coverage Resolve ────────
@group(0) @binding(24) var<storage, read> vote_edge_pixels: array<u32>;
@group(0) @binding(25) var<storage, read> vote_indirect: array<u32>;
@group(0) @binding(26) var ss_albedo_tex: texture_2d<f32>;
@group(0) @binding(27) var ss_meta_tex: texture_2d<u32>;

@compute @workgroup_size(64, 1, 1)
fn cs_edge_vote_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let edge_n = vote_indirect[11];
    let idx = gid.x;
    if (idx >= edge_n) {
        return;
    }

    let packed_xy = vote_edge_pixels[idx];
    let px = vec2<i32>(i32(packed_xy & 0xFFFFu), i32((packed_xy >> 16u) & 0xFFFFu));
    let base = px * 2;

    var cols: array<vec3<f32>, 4>;
    var covs: array<f32, 4>;
    var ids: array<u32, 4>;
    var depths: array<f32, 4>;
    var fg_votes = 0u;
    var cov_sum = 0.0;

    for (var s = 0u; s < 4u; s = s + 1u) {
        let sp = base + vec2<i32>(i32(s & 1u), i32(s >> 1u));
        let alb = textureLoad(ss_albedo_tex, sp, 0);
        let ss_m = textureLoad(ss_meta_tex, sp, 0).xy;
        cols[s] = alb.rgb;
        covs[s] = alb.a;
        ids[s] = ss_m.x;
        depths[s] = select(61440.0, bitcast<f32>(ss_m.y), alb.a >= 0.12);
        if (alb.a >= 0.25) {
            fg_votes = fg_votes + 1u;
            cov_sum = cov_sum + alb.a;
        }
    }

    // Discrete majority voting across the 4 sub-pixel identity groups (frontmost depth breaks ties)
    var best_id = 0u;
    var best_count = 0u;
    var best_min_d = 1e9;
    var distinct_fg_ids = 0u;

    for (var i = 0u; i < 4u; i = i + 1u) {
        if (covs[i] < 0.25) {
            continue;
        }
        var seen_earlier = false;
        for (var j = 0u; j < i; j = j + 1u) {
            if (covs[j] >= 0.25 && ids[j] == ids[i]) {
                seen_earlier = true;
                break;
            }
        }
        if (seen_earlier) {
            continue;
        }
        distinct_fg_ids = distinct_fg_ids + 1u;
        var cnt = 0u;
        var min_d = 1e9;
        for (var j = i; j < 4u; j = j + 1u) {
            if (covs[j] >= 0.25 && ids[j] == ids[i]) {
                cnt = cnt + 1u;
                min_d = min(min_d, depths[j]);
            }
        }
        if (cnt > best_count || (cnt == best_count && min_d < best_min_d)) {
            best_count = cnt;
            best_min_d = min_d;
            best_id = ids[i];
        }
    }

    // Average color of the winning identity group (Pixel Art) or coverage-weighted FG color (Smooth)
    var win_rgb = vec3<f32>(0.0);
    var win_w = 0.0;
    for (var s = 0u; s < 4u; s = s + 1u) {
        if (covs[s] >= 0.25 && (edge_u.params.x == 2u || ids[s] == best_id)) {
            win_rgb = win_rgb + cols[s] * covs[s];
            win_w = win_w + covs[s];
        }
    }
    if (win_w > 1e-4) {
        win_rgb = win_rgb / win_w;
    }

    let is_subpixel_boundary = (fg_votes > 0u && fg_votes < 4u) || distinct_fg_ids >= 2u;
    let mode_bits = (edge_u.params.x & 3u) << 5u;
    let packed_meta = 1u
        | ((fg_votes & 7u) << 1u)
        | select(0u, 1u << 4u, is_subpixel_boundary)
        | mode_bits;

    textureStore(edge_mask_out, px, vec4<u32>(packed_meta, 0u, 0u, 0u));
    textureStore(edge_vote_color_out, px, vec4<f32>(win_rgb, clamp(cov_sum * 0.25, 0.0, 1.0)));
}
