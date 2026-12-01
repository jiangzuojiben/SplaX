// Prepended with `common/volume_sample.wgsl`.
// Phase 2 Smolder Workgroup Tile Segment Culling (8x8 virtual pixel tiles, 0 SUBGROUP extension required!).
// Intersects up to 32 active volumes against tile rays, tightens sparse brick bounds via
// Amanatides-Woo 3D DDA on 4x4x2 Occupancy Bitmask Grid, picks up to 4 nearest overlapping volumes,
// and sorts the 8 enter/exit depth events in workgroup shared memory into <= 7 packed segments.

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> vol_u: VolumePassUniform;
@group(0) @binding(2) var<storage, read> volumes: array<VolumeInstanceGpu>;
@group(0) @binding(3) var<storage, read> vol_sparse_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> tile_segments: array<TileSegmentGpu>;
@group(0) @binding(5) var gbuf_depth: texture_2d<f32>;

var<workgroup> wg_max_depth_bits: atomic<u32>;
// Up to 4 candidate volumes per tile: (vol_idx, t_enter, t_exit)
var<workgroup> wg_cand_idx: array<u32, 4>;
var<workgroup> wg_cand_enter: array<f32, 4>;
var<workgroup> wg_cand_exit: array<f32, 4>;
var<workgroup> wg_cand_count: u32;
// 8 segment events sorted in shared memory
var<workgroup> wg_ev_depth: array<f32, 8>;
var<workgroup> wg_ev_tag: array<u32, 8>; // bits 0..1 = slot(0..3), bit 2 = is_enter(1)/exit(0)

fn compute_camera_ray(uv: vec2<f32>) -> array<vec3<f32>, 2> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let is_ortho = cam.params.x > 0.5;

    let r = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let rt = transpose(r);
    let t = cam.view[3].xyz;

    var ro_view: vec3<f32>;
    var rd_view: vec3<f32>;
    if (is_ortho) {
        ro_view = vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), 0.0);
        rd_view = vec3<f32>(0.0, 0.0, -1.0);
    } else {
        ro_view = vec3<f32>(0.0);
        rd_view = normalize(vec3<f32>(ndc_x * (0.5 * vw / fx), ndc_y * (0.5 * vh / fy), -1.0));
    }
    let ro_w = rt * (ro_view - t);
    let rd_w = normalize(rt * rd_view);
    return array<vec3<f32>, 2>(ro_w, rd_w);
}

// Amanatides-Woo 3D DDA over 4x4x2 Occupancy Bitmask Grid in local [-0.5, 0.5]^3
fn dda_tighten_bitmask(vol: VolumeInstanceGpu, ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> vec2<f32> {
    if (vol.meta_flags.x != VOL_SOURCE_SPARSE_BRICK || vol.meta_flags.w == 0u) {
        return vec2<f32>(t_min, t_max);
    }
    let packed_bm = vol.grid_dims_b.w;
    let gx = max(packed_bm & 0x3FFu, 1u);
    let gy = max((packed_bm >> 10u) & 0x3FFu, 1u);
    let gz = max((packed_bm >> 20u) & 0x3FFu, 1u);
    let gdims = vec3<f32>(f32(gx), f32(gy), f32(gz));
    let bm_off = vol.sparse_offsets.x;

    let p_start = (ro + rd * (t_min + 1e-4) + vec3<f32>(0.5)) * gdims;
    var cx = clamp(i32(floor(p_start.x)), 0, i32(gx) - 1);
    var cy = clamp(i32(floor(p_start.y)), 0, i32(gy) - 1);
    var cz = clamp(i32(floor(p_start.z)), 0, i32(gz) - 1);

    let sx = select(-1, 1, rd.x >= 0.0);
    let sy = select(-1, 1, rd.y >= 0.0);
    let sz = select(-1, 1, rd.z >= 0.0);

    var tnx = 1e9;
    var tdx = 1e9;
    if (abs(rd.x) > 1e-6) {
        let bx = f32(cx + select(0, 1, sx > 0)) / f32(gx);
        tnx = (bx - (ro.x + 0.5)) / rd.x;
        tdx = (1.0 / f32(gx)) / abs(rd.x);
    }
    var tny = 1e9;
    var tdy = 1e9;
    if (abs(rd.y) > 1e-6) {
        let by = f32(cy + select(0, 1, sy > 0)) / f32(gy);
        tny = (by - (ro.y + 0.5)) / rd.y;
        tdy = (1.0 / f32(gy)) / abs(rd.y);
    }
    var tnz = 1e9;
    var tdz = 1e9;
    if (abs(rd.z) > 1e-6) {
        let bz = f32(cz + select(0, 1, sz > 0)) / f32(gz);
        tnz = (bz - (ro.z + 0.5)) / rd.z;
        tdz = (1.0 / f32(gz)) / abs(rd.z);
    }

    var cur_t = t_min;
    var hit_enter = 1e9;
    var hit_exit = t_min;
    var found = false;
    let max_steps = min(gx + gy + gz + 4u, 48u);

    for (var s = 0u; s < max_steps; s = s + 1u) {
        let next_t = min(min(tnx, min(tny, tnz)), t_max);
        let bm_i = bm_off + (u32(cz) * gy + u32(cy)) * gx + u32(cx);
        if (vol_sparse_u32[bm_i] != 0u) {
            if (!found) {
                hit_enter = max(cur_t, t_min);
                found = true;
            }
            hit_exit = max(hit_exit, next_t);
        }
        if (next_t >= t_max) {
            break;
        }
        cur_t = next_t;
        if (tnx <= tny && tnx <= tnz) {
            cx = cx + sx;
            tnx = tnx + tdx;
            if (cx < 0 || cx >= i32(gx)) { break; }
        } else if (tny <= tnz) {
            cy = cy + sy;
            tny = tny + tdy;
            if (cy < 0 || cy >= i32(gy)) { break; }
        } else {
            cz = cz + sz;
            tnz = tnz + tdz;
            if (cz < 0 || cz >= i32(gz)) { break; }
        }
    }

    if (!found) {
        return vec2<f32>(1.0, 0.0); // empty miss
    }
    // Slight padding for neighbor rays inside the 8x8 tile
    return vec2<f32>(max(t_min, hit_enter - vol.scroll_step.w * 2.0), min(t_max, hit_exit + vol.scroll_step.w * 2.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_cull_segments(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32
) {
    let tiles_x = vol_u.dims.z;
    let tiles_y = vol_u.dims.w;
    if (wid.x >= tiles_x || wid.y >= tiles_y) {
        return;
    }

    if (lidx == 0u) {
        atomicStore(&wg_max_depth_bits, 0u);
        wg_cand_count = 0u;
    }
    workgroupBarrier();

    // 1. Reduce max scene depth across the 8x8 virtual pixel tile (float >= 0 preserves bit order!)
    let px = vec2<u32>(wid.x * 8u + lid.x, wid.y * 8u + lid.y);
    let vdims = vec2<u32>(vol_u.dims.x, vol_u.dims.y);
    let clamped_px = min(px, vdims - vec2<u32>(1u));
    let raw_d = textureLoad(gbuf_depth, vec2<i32>(clamped_px), 0).r;
    let far_plane = max(cam.params.z, 120.0);
    let pix_d = select(raw_d, far_plane, raw_d <= 1e-4 || raw_d >= 9999.0);
    // Perspective ray t_max slightly exceeds linear depth at corners (factor 1.45)
    let tile_ray_limit = min(pix_d * 1.45, far_plane);
    atomicMax(&wg_max_depth_bits, bitcast<u32>(tile_ray_limit));
    workgroupBarrier();

    if (lidx != 0u) {
        return;
    }

    let max_t = bitcast<f32>(atomicLoad(&wg_max_depth_bits));
    let vol_count = min(vol_u.counts.x, 32u);
    let tile_idx = wid.y * tiles_x + wid.x;

    var out_seg: TileSegmentGpu;
    out_seg.vol_indices = 0xFFFFFFFFu;
    out_seg.seg_masks = 0u;
    out_seg.seg_depths[0] = 0u;
    out_seg.seg_depths[1] = 0u;
    out_seg.seg_depths[2] = 0u;
    out_seg.seg_depths[3] = 0u;
    out_seg._pad0 = 0u;
    out_seg._pad1 = 0u;

    if (vol_count == 0u) {
        tile_segments[tile_idx] = out_seg;
        return;
    }

    // Build 5 conservative sample rays across the 8x8 tile (center + 4 corners)
    let inv_v = vec2<f32>(1.0 / f32(vdims.x), 1.0 / f32(vdims.y));
    let uv_min = vec2<f32>(f32(wid.x * 8u), f32(wid.y * 8u)) * inv_v;
    let uv_max = vec2<f32>(f32(min((wid.x + 1u) * 8u, vdims.x)), f32(min((wid.y + 1u) * 8u, vdims.y))) * inv_v;
    let uv_ctr = (uv_min + uv_max) * 0.5;

    let r0 = compute_camera_ray(uv_ctr);
    let r1 = compute_camera_ray(vec2<f32>(uv_min.x, uv_min.y));
    let r2 = compute_camera_ray(vec2<f32>(uv_max.x, uv_min.y));
    let r3 = compute_camera_ray(vec2<f32>(uv_min.x, uv_max.y));
    let r4 = compute_camera_ray(vec2<f32>(uv_max.x, uv_max.y));

    var c_count = 0u;
    for (var vi = 0u; vi < vol_count; vi = vi + 1u) {
        let vol = volumes[vi];
        if (vol.albedo_density.w <= 1e-5 && vol.blackbody_proc.y <= 1e-5 && dot(vol.emissive_absorb.xyz, vec3<f32>(1.0)) <= 1e-5) {
            continue;
        }
        var t_enter = 1e9;
        var t_exit = -1.0;

        // Test all 5 tile rays against volume OBB (+ Occupancy Bitmask DDA on center ray)
        let ro0 = (vol.world_to_local * vec4<f32>(r0[0], 1.0)).xyz;
        let rd0 = (vol.world_to_local * vec4<f32>(r0[1], 0.0)).xyz;
        let h0 = vol_ray_unit_box(ro0, rd0, max_t);
        if (h0.y > h0.x) {
            let td0 = dda_tighten_bitmask(vol, ro0, rd0, h0.x, h0.y);
            if (td0.y > td0.x) {
                t_enter = min(t_enter, td0.x);
                t_exit = max(t_exit, td0.y);
            }
        }

        let ro1 = (vol.world_to_local * vec4<f32>(r1[0], 1.0)).xyz;
        let rd1 = (vol.world_to_local * vec4<f32>(r1[1], 0.0)).xyz;
        let h1 = vol_ray_unit_box(ro1, rd1, max_t);
        if (h1.y > h1.x) {
            let td1 = dda_tighten_bitmask(vol, ro1, rd1, h1.x, h1.y);
            if (td1.y > td1.x) {
                t_enter = min(t_enter, td1.x);
                t_exit = max(t_exit, td1.y);
            }
        }

        let ro2 = (vol.world_to_local * vec4<f32>(r2[0], 1.0)).xyz;
        let rd2 = (vol.world_to_local * vec4<f32>(r2[1], 0.0)).xyz;
        let h2 = vol_ray_unit_box(ro2, rd2, max_t);
        if (h2.y > h2.x) {
            let td2 = dda_tighten_bitmask(vol, ro2, rd2, h2.x, h2.y);
            if (td2.y > td2.x) {
                t_enter = min(t_enter, td2.x);
                t_exit = max(t_exit, td2.y);
            }
        }

        let ro3 = (vol.world_to_local * vec4<f32>(r3[0], 1.0)).xyz;
        let rd3 = (vol.world_to_local * vec4<f32>(r3[1], 0.0)).xyz;
        let h3 = vol_ray_unit_box(ro3, rd3, max_t);
        if (h3.y > h3.x) {
            let td3 = dda_tighten_bitmask(vol, ro3, rd3, h3.x, h3.y);
            if (td3.y > td3.x) {
                t_enter = min(t_enter, td3.x);
                t_exit = max(t_exit, td3.y);
            }
        }

        let ro4 = (vol.world_to_local * vec4<f32>(r4[0], 1.0)).xyz;
        let rd4 = (vol.world_to_local * vec4<f32>(r4[1], 0.0)).xyz;
        let h4 = vol_ray_unit_box(ro4, rd4, max_t);
        if (h4.y > h4.x) {
            let td4 = dda_tighten_bitmask(vol, ro4, rd4, h4.x, h4.y);
            if (td4.y > td4.x) {
                t_enter = min(t_enter, td4.x);
                t_exit = max(t_exit, td4.y);
            }
        }

        if (t_exit > t_enter) {
            if (c_count < 4u) {
                wg_cand_idx[c_count] = vi;
                wg_cand_enter[c_count] = t_enter;
                wg_cand_exit[c_count] = t_exit;
                c_count = c_count + 1u;
            } else {
                // Keep the 4 nearest volumes to the camera
                var farthest_slot = 0u;
                var farthest_d = wg_cand_enter[0];
                for (var k = 1u; k < 4u; k = k + 1u) {
                    if (wg_cand_enter[k] > farthest_d) {
                        farthest_d = wg_cand_enter[k];
                        farthest_slot = k;
                    }
                }
                if (t_enter < farthest_d) {
                    wg_cand_idx[farthest_slot] = vi;
                    wg_cand_enter[farthest_slot] = t_enter;
                    wg_cand_exit[farthest_slot] = t_exit;
                }
            }
        }
    }

    if (c_count == 0u) {
        tile_segments[tile_idx] = out_seg;
        return;
    }

    // Pack up to 4 candidate volume indices
    var packed_vols = 0xFFFFFFFFu;
    let ev_count = c_count * 2u;
    for (var s = 0u; s < c_count; s = s + 1u) {
        let shift = s * 8u;
        packed_vols = (packed_vols & ~(0xFFu << shift)) | ((wg_cand_idx[s] & 0xFFu) << shift);
        wg_ev_depth[s * 2u] = wg_cand_enter[s];
        wg_ev_tag[s * 2u] = s | 4u; // is_enter = 1
        wg_ev_depth[s * 2u + 1u] = wg_cand_exit[s];
        wg_ev_tag[s * 2u + 1u] = s;      // is_enter = 0
    }
    for (var e = ev_count; e < 8u; e = e + 1u) {
        wg_ev_depth[e] = 65000.0;
        wg_ev_tag[e] = 0u;
    }

    // Insertion sort 8 events in workgroup shared memory (zero SUBGROUP intrinsics, FXC-safe!)
    for (var i = 1u; i < ev_count; i = i + 1u) {
        let key_d = wg_ev_depth[i];
        let key_t = wg_ev_tag[i];
        var j = i;
        while (j > 0u && wg_ev_depth[j - 1u] > key_d) {
            wg_ev_depth[j] = wg_ev_depth[j - 1u];
            wg_ev_tag[j] = wg_ev_tag[j - 1u];
            j = j - 1u;
        }
        wg_ev_depth[j] = key_d;
        wg_ev_tag[j] = key_t;
    }

    // Sweep active volume mask across sorted intervals -> up to 7 segments
    var active_mask = 0u;
    var seg_masks_packed = 0u;
    var seg_count = 0u;
    for (var i = 0u; i + 1u < ev_count; i = i + 1u) {
        let tag = wg_ev_tag[i];
        let bit = 1u << (tag & 3u);
        if ((tag & 4u) != 0u) {
            active_mask = active_mask | bit;
        } else {
            active_mask = active_mask & ~bit;
        }
        seg_masks_packed = seg_masks_packed | ((active_mask & 0xFu) << (seg_count * 4u));
        seg_count = seg_count + 1u;
    }
    seg_masks_packed = seg_masks_packed | ((seg_count & 0xFu) << 28u);

    out_seg.vol_indices = packed_vols;
    out_seg.seg_masks = seg_masks_packed;
    out_seg.seg_depths[0] = pack2x16float(vec2<f32>(min(wg_ev_depth[0], 65000.0), min(wg_ev_depth[1], 65000.0)));
    out_seg.seg_depths[1] = pack2x16float(vec2<f32>(min(wg_ev_depth[2], 65000.0), min(wg_ev_depth[3], 65000.0)));
    out_seg.seg_depths[2] = pack2x16float(vec2<f32>(min(wg_ev_depth[4], 65000.0), min(wg_ev_depth[5], 65000.0)));
    out_seg.seg_depths[3] = pack2x16float(vec2<f32>(min(wg_ev_depth[6], 65000.0), min(wg_ev_depth[7], 65000.0)));
    tile_segments[tile_idx] = out_seg;
}
