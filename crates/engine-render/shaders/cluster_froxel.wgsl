// A3 — High-Performance 3D Clustered Froxel Light Culling (16 x 9 x 24 = 3456 Froxels, up to 64 lights/froxel)
// Unified Perspective (Log-Z exponential slices) AND Orthographic (Linear-Z slices).
//
// Two-Stage Workgroup-Tiled Architecture (`dispatch(CLUSTER_X, CLUSTER_Y, 1)`, `@workgroup_size(64, 1, 1)`):
//   Stage 1: All 64 threads cooperatively load batches of 64 lights, transform World -> View Space ONCE per tile
//            (64x fewer matrix multiplies than per-froxel loops), test against the tile's 4 frustum side planes,
//            and compact surviving candidates into Workgroup Shared Memory (~3 KB total, <= 16 KB WebGPU limit).
//   Stage 2: Threads 0..CLUSTER_Z (24 Z-slices) test their tight view-space AABB against only surviving
//            tile candidates (using tight Spot enclosing sphere + cone test, and Area half-space + OBB radius).
//
// Two-Ended Cluster Index Packing (0 extra storage buffers):
//   - `cluster_indices[base_off + 0 .. p_count)`            = Punctual light indices (Point / Spot)
//   - `cluster_indices[base_off + (max_per - a_count) ..)`  = Area light indices (Rect / Disk / Tube)
//   - `cluster_counts[cid] = (p_count & 0xFFFFu) | ((a_count & 0xFFFFu) << 16u)`

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>, // x = is_ortho, y = near, z = far, w = pixel_snap
};

struct GpuLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_type_flags: vec4<f32>,
    spot_params: vec4<f32>,
};

struct GpuAreaLight {
    pos_inv_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    normal_packed: vec4<f32>,
    right_half_w: vec4<f32>,
    up_half_h: vec4<f32>,
    area_params: vec4<f32>,
    vis_tex_params: vec4<f32>,
};

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,   // w = area_light_count
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>,
    gi_weights: vec4<f32>,
    gi_flags: vec4<u32>,       // z = local_light_count
    cluster_dims: vec4<u32>,   // x=16, y=9, z=24, w=64
    surfel_bounds: vec4<f32>,
    sky_sh: array<vec4<f32>, 7>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    debug_flags: vec4<u32>,
    debug_params: vec4<f32>,
    pcss_params: vec4<f32>,
    dir_cookie_right: vec4<f32>,
    dir_cookie_up: vec4<f32>,
    dir_cookie_offset: vec4<f32>,
    dir_shadow_depth_scale: vec4<f32>,
    surfel_cascades: array<vec4<f32>, 4>,
    surfel_prev_cascades: array<vec4<f32>, 4>,
    surfel_meta: vec4<u32>,
    rc_gi_params: vec4<f32>,
};

// 4/8 Storage Buffers (strictly WebGPU Limits::default() compliant)
@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(3) var<storage, read_write> cluster_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> cluster_indices: array<u32>;
@group(0) @binding(5) var<storage, read> area_lights: array<GpuAreaLight>;

// Compacted tile-surviving batch cache in Workgroup Shared Memory (~2.6 KB)
struct SharedLight {
    view_pos_r: vec4<f32>,    // xyz = view-space position, w = effective radius
    view_dir_param: vec4<f32>,// xyz = view-space normalized dir/normal, w = cos_outer (spot) or flags (area)
    index: u32,
    kind: u32,
};

var<workgroup> wg_batch_count: atomic<u32>;
var<workgroup> wg_batch: array<SharedLight, 64>;

fn slice_to_depth(slice_f: f32, num_z: f32, near: f32, far: f32, is_ortho: bool) -> f32 {
    let t = clamp(slice_f / num_z, 0.0, 1.0);
    if (is_ortho) {
        return mix(near, far, t);
    }
    return near * pow(max(far / max(near, 1e-4), 1.0001), t);
}

fn view_point_at_ndc_depth(ndc: vec2<f32>, depth: f32, is_ortho: bool) -> vec3<f32> {
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    if (is_ortho) {
        return vec3<f32>(ndc.x * (0.5 * vw / fx), ndc.y * (0.5 * vh / fy), -depth);
    }
    return vec3<f32>((ndc.x * 0.5 * vw / fx) * depth, (ndc.y * 0.5 * vh / fy) * depth, -depth);
}

fn sphere_intersects_aabb(center: vec3<f32>, radius: f32, bmin: vec3<f32>, bmax: vec3<f32>) -> bool {
    let clamped = clamp(center, bmin, bmax);
    let d = center - clamped;
    return dot(d, d) <= radius * radius;
}

fn spot_cone_intersects_sphere(
    apex: vec3<f32>,
    dir: vec3<f32>,
    range: f32,
    cos_outer: f32,
    center: vec3<f32>,
    sphere_r: f32
) -> bool {
    let v = center - apex;
    let v_len_sq = dot(v, v);
    let sin_outer = sqrt(max(1.0 - cos_outer * cos_outer, 0.0));
    let v1_len = dot(v, dir);
    let dist_closest_ray = cos_outer * sqrt(max(v_len_sq - v1_len * v1_len, 0.0)) - v1_len * sin_outer;
    let angle_cull = dist_closest_ray > sphere_r;
    let front_cull = v1_len > sphere_r + range;
    let back_cull = v1_len < -sphere_r;
    return !(angle_cull || front_cull || back_cull);
}

// Compute tightest bounding sphere of a Spot cone `(apex, dir, range, cos_outer)` -> `vec4(center.xyz, radius)`.
fn spot_tight_bounding_sphere(apex: vec3<f32>, dir: vec3<f32>, range: f32, cos_outer: f32) -> vec4<f32> {
    if (cos_outer > 0.70710678) {
        // Half-angle < 45 deg: smallest enclosing sphere center sits past mid-axis
        let inv_2cos2 = 0.5 / max(cos_outer * cos_outer, 1e-4);
        let r = range * 0.5 / max(cos_outer, 1e-4);
        return vec4<f32>(apex + dir * (range * inv_2cos2), r);
    }
    let sin_outer = sqrt(max(1.0 - cos_outer * cos_outer, 0.0));
    return vec4<f32>(apex + dir * (range * cos_outer), range * sin_outer);
}

// Test sphere `(c, r)` against 2D screen tile frustum (in view space, camera looks down -Z).
fn sphere_intersects_tile_2d(
    c: vec3<f32>,
    r: f32,
    near: f32,
    far: f32,
    is_ortho: bool,
    ortho_x0: f32,
    ortho_x1: f32,
    ortho_y0: f32,
    ortho_y1: f32,
    n_left: vec3<f32>,
    n_right: vec3<f32>,
    n_bot: vec3<f32>,
    n_top: vec3<f32>
) -> bool {
    let depth = -c.z;
    if (depth + r < near || depth - r > far) {
        return false;
    }
    if (is_ortho) {
        if (c.x + r < ortho_x0 || c.x - r > ortho_x1 || c.y + r < ortho_y0 || c.y - r > ortho_y1) {
            return false;
        }
        return true;
    }
    // Perspective: 4 inward-pointing planes passing through origin (0,0,0)
    if (dot(c, n_left) < -r || dot(c, n_right) < -r || dot(c, n_bot) < -r || dot(c, n_top) < -r) {
        return false;
    }
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_clusters(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>
) {
    let dims = light_u.cluster_dims;
    let cx = wid.x;
    let cy = wid.y;
    if (cx >= dims.x || cy >= dims.y) {
        return;
    }
    let lid = lid_v.x;
    let cz = lid;
    let active_slice = cz < dims.z;

    let near = max(cam.params.y, 1e-3);
    let far = max(cam.params.z, near + 0.1);
    let is_ortho = cam.params.x > 0.5;

    // Tile NDC bounds (Y flipped: cy=0 is top of screen -> ndc_y=+1)
    let u0 = f32(cx) / f32(dims.x);
    let u1 = f32(cx + 1u) / f32(dims.x);
    let v0 = f32(cy) / f32(dims.y);
    let v1 = f32(cy + 1u) / f32(dims.y);

    let ndc_x0 = u0 * 2.0 - 1.0;
    let ndc_x1 = u1 * 2.0 - 1.0;
    let ndc_y_top = 1.0 - v0 * 2.0;
    let ndc_y_bot = 1.0 - v1 * 2.0;

    // Tile 2D frustum side-plane inward normals (perspective) & XY extents (ortho)
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;
    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let half_w_1 = 0.5 * vw / fx;
    let half_h_1 = 0.5 * vh / fy;
    let x0_1 = ndc_x0 * half_w_1;
    let x1_1 = ndc_x1 * half_w_1;
    let y0_1 = ndc_y_bot * half_h_1;
    let y1_1 = ndc_y_top * half_h_1;

    // Inward normals at z = -1 plane:
    // Left plane passes through (x0_1, *, -1): x - x0_1 * (-z) >= 0 => (1, 0, x0_1)
    let n_left = normalize(vec3<f32>(1.0, 0.0, x0_1));
    let n_right = normalize(vec3<f32>(-1.0, 0.0, -x1_1));
    let n_bot = normalize(vec3<f32>(0.0, 1.0, y0_1));
    let n_top = normalize(vec3<f32>(0.0, -1.0, -y1_1));

    // Per-slice view-space AABB (only used by threads `0..dims.z`)
    var bmin = vec3<f32>(0.0);
    var bmax = vec3<f32>(0.0);
    var box_center = vec3<f32>(0.0);
    var box_radius = 0.0;
    var cid = 0u;
    var base_off = 0u;
    let max_per = dims.w;

    if (active_slice) {
        let z0 = slice_to_depth(f32(cz), f32(dims.z), near, far, is_ortho);
        let z1 = slice_to_depth(f32(cz + 1u), f32(dims.z), near, far, is_ortho);
        let p000 = view_point_at_ndc_depth(vec2<f32>(ndc_x0, ndc_y_bot), z0, is_ortho);
        let p110 = view_point_at_ndc_depth(vec2<f32>(ndc_x1, ndc_y_top), z0, is_ortho);
        let p001 = view_point_at_ndc_depth(vec2<f32>(ndc_x0, ndc_y_bot), z1, is_ortho);
        let p111 = view_point_at_ndc_depth(vec2<f32>(ndc_x1, ndc_y_top), z1, is_ortho);
        bmin = min(min(p000, p110), min(p001, p111));
        bmax = max(max(p000, p110), max(p001, p111));
        box_center = 0.5 * (bmin + bmax);
        box_radius = length(0.5 * (bmax - bmin));
        cid = cz * (dims.x * dims.y) + cy * dims.x + cx;
        base_off = cid * max_per;
    }

    let num_punctual = min(light_u.gi_flags.z, arrayLength(&lights));
    let num_area = min(light_u.shadow_flags.w, arrayLength(&area_lights));
    var p_count = 0u;
    var a_count = 0u;

    // ─── Pass 1: Punctual Lights (Point / Spot) in 64-light shared-memory batches ───
    let p_batches = (num_punctual + 63u) / 64u;
    for (var b = 0u; b < p_batches; b = b + 1u) {
        if (lid == 0u) {
            atomicStore(&wg_batch_count, 0u);
        }
        workgroupBarrier();

        let li = b * 64u + lid;
        if (li < num_punctual) {
            let l = lights[li];
            let inv_r = l.pos_inv_radius.w;
            if (inv_r > 0.0) {
                let radius = 1.0 / inv_r;
                let packed = bitcast<u32>(l.dir_type_flags.w);
                let kind = packed & 0xFu;
                let view_pos = (cam.view * vec4<f32>(l.pos_inv_radius.xyz, 1.0)).xyz;
                var vdir = vec3<f32>(0.0, -1.0, 0.0);
                var test_c = view_pos;
                var test_r = radius;
                if (kind == 1u) {
                    vdir = normalize((cam.view * vec4<f32>(l.dir_type_flags.xyz, 0.0)).xyz);
                    let tight = spot_tight_bounding_sphere(view_pos, vdir, radius, l.spot_params.x);
                    test_c = tight.xyz;
                    test_r = tight.w;
                }
                if (sphere_intersects_tile_2d(
                    test_c, test_r, near, far, is_ortho,
                    x0_1, x1_1, y0_1, y1_1,
                    n_left, n_right, n_bot, n_top
                )) {
                    let slot = atomicAdd(&wg_batch_count, 1u);
                    if (slot < 64u) {
                        wg_batch[slot] = SharedLight(
                            vec4<f32>(view_pos, radius),
                            vec4<f32>(vdir, l.spot_params.x),
                            li,
                            kind
                        );
                    }
                }
            }
        }
        workgroupBarrier();

        if (active_slice) {
            let surv = min(atomicLoad(&wg_batch_count), 64u);
            for (var s = 0u; s < surv; s = s + 1u) {
                if (p_count >= max_per) {
                    break;
                }
                let sl = wg_batch[s];
                let view_pos = sl.view_pos_r.xyz;
                let radius = sl.view_pos_r.w;
                var hit = false;
                if (sl.kind == 1u) {
                    let vdir = sl.view_dir_param.xyz;
                    let cos_outer = sl.view_dir_param.w;
                    let tight = spot_tight_bounding_sphere(view_pos, vdir, radius, cos_outer);
                    if (sphere_intersects_aabb(tight.xyz, tight.w, bmin, bmax)
                        && spot_cone_intersects_sphere(view_pos, vdir, radius, cos_outer, box_center, box_radius)) {
                        hit = true;
                    }
                } else {
                    hit = sphere_intersects_aabb(view_pos, radius, bmin, bmax);
                }
                if (hit) {
                    cluster_indices[base_off + p_count] = sl.index;
                    p_count = p_count + 1u;
                }
            }
        }
        workgroupBarrier();
    }

    // ─── Pass 2: Area Lights (Rect / Disk / Tube) packed from back of cluster slice ───
    let a_batches = (num_area + 63u) / 64u;
    for (var b = 0u; b < a_batches; b = b + 1u) {
        if (lid == 0u) {
            atomicStore(&wg_batch_count, 0u);
        }
        workgroupBarrier();

        let ai = b * 64u + lid;
        if (ai < num_area) {
            let al = area_lights[ai];
            let inv_r = al.pos_inv_radius.w;
            if (inv_r > 0.0) {
                let radius = 1.0 / inv_r;
                let half_w = al.right_half_w.w;
                let half_h = al.up_half_h.w;
                let tube_r = al.area_params.x;
                let packed = bitcast<u32>(al.normal_packed.w);
                let shape = packed & 0xFu;
                let flags = (packed >> 16u) & 0xFFu;
                let two_sided = (flags & 1u) != 0u;
                let emitter_r = select(
                    length(vec2<f32>(half_w, half_h)),
                    half_w + tube_r,
                    shape == 2u
                );
                let eff_r = radius + emitter_r;
                let view_pos = (cam.view * vec4<f32>(al.pos_inv_radius.xyz, 1.0)).xyz;
                let view_n = normalize((cam.view * vec4<f32>(al.normal_packed.xyz, 0.0)).xyz);

                if (sphere_intersects_tile_2d(
                    view_pos, eff_r, near, far, is_ortho,
                    x0_1, x1_1, y0_1, y1_1,
                    n_left, n_right, n_bot, n_top
                )) {
                    let slot = atomicAdd(&wg_batch_count, 1u);
                    if (slot < 64u) {
                        // Store `two_sided || shape == 2u` (omnidirectional tube) in `.w` as > 0.5
                        let omni_flag = select(0.0, 1.0, two_sided || shape == 2u);
                        wg_batch[slot] = SharedLight(
                            vec4<f32>(view_pos, eff_r),
                            vec4<f32>(view_n, omni_flag),
                            ai,
                            shape
                        );
                    }
                }
            }
        }
        workgroupBarrier();

        if (active_slice) {
            let surv = min(atomicLoad(&wg_batch_count), 64u);
            for (var s = 0u; s < surv; s = s + 1u) {
                if (p_count + a_count >= max_per) {
                    break;
                }
                let sl = wg_batch[s];
                let view_pos = sl.view_pos_r.xyz;
                let eff_r = sl.view_pos_r.w;
                let view_n = sl.view_dir_param.xyz;
                let is_omni = sl.view_dir_param.w > 0.5;
                // Single-sided Rect/Disk half-space culling
                if (!is_omni) {
                    let max_corner = select(bmin, bmax, view_n > vec3<f32>(0.0));
                    if (dot(max_corner - view_pos, view_n) <= 0.0) {
                        continue;
                    }
                }
                if (sphere_intersects_aabb(view_pos, eff_r, bmin, bmax)) {
                    cluster_indices[base_off + (max_per - 1u - a_count)] = sl.index;
                    a_count = a_count + 1u;
                }
            }
        }
        workgroupBarrier();
    }

    if (active_slice) {
        cluster_counts[cid] = (p_count & 0xFFFFu) | ((a_count & 0xFFFFu) << 16u);
    }
}
