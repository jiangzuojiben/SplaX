// A3 — 3D Clustered Froxel Light Culling (16 x 9 x 16 = 2304 Froxels)
// Unified Perspective (UE 5.9 Log-Z exponential slices) AND Orthographic (Linear-Z slices)!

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

struct LightingUniform {
    dir_shadow_vp: array<mat4x4<f32>, 2>,
    dir_shadow_splits: vec4<f32>,
    shadow_params: vec4<f32>,
    shadow_flags: vec4<u32>,
    shadow_tint_voxel: vec4<f32>,
    ao_gi_params: vec4<f32>,
    gi_weights: vec4<f32>,
    gi_flags: vec4<u32>,       // z = local_light_count
    cluster_dims: vec4<u32>,   // x=16, y=9, z=16, w=32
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
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> light_u: LightingUniform;
@group(0) @binding(2) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(3) var<storage, read_write> cluster_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> cluster_indices: array<u32>;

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

@compute @workgroup_size(64)
fn cs_cull_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = light_u.cluster_dims;
    let total = dims.x * dims.y * dims.z;
    let cid = gid.x;
    if (cid >= total) {
        return;
    }

    let cx = cid % dims.x;
    let cy = (cid / dims.x) % dims.y;
    let cz = cid / (dims.x * dims.y);

    let near = max(cam.params.y, 1e-3);
    let far = max(cam.params.z, near + 0.1);
    let is_ortho = cam.params.x > 0.5;

    let z0 = slice_to_depth(f32(cz), f32(dims.z), near, far, is_ortho);
    let z1 = slice_to_depth(f32(cz + 1u), f32(dims.z), near, far, is_ortho);

    // Tile NDC bounds (Y flipped: cy=0 is top of screen -> ndc_y=+1)
    let u0 = f32(cx) / f32(dims.x);
    let u1 = f32(cx + 1u) / f32(dims.x);
    let v0 = f32(cy) / f32(dims.y);
    let v1 = f32(cy + 1u) / f32(dims.y);

    let ndc_x0 = u0 * 2.0 - 1.0;
    let ndc_x1 = u1 * 2.0 - 1.0;
    let ndc_y_top = 1.0 - v0 * 2.0;
    let ndc_y_bot = 1.0 - v1 * 2.0;

    let p000 = view_point_at_ndc_depth(vec2<f32>(ndc_x0, ndc_y_bot), z0, is_ortho);
    let p110 = view_point_at_ndc_depth(vec2<f32>(ndc_x1, ndc_y_top), z0, is_ortho);
    let p001 = view_point_at_ndc_depth(vec2<f32>(ndc_x0, ndc_y_bot), z1, is_ortho);
    let p111 = view_point_at_ndc_depth(vec2<f32>(ndc_x1, ndc_y_top), z1, is_ortho);

    let bmin = min(min(p000, p110), min(p001, p111));
    let bmax = max(max(p000, p110), max(p001, p111));

    let num_lights = light_u.gi_flags.z;
    let max_per = dims.w;
    let base_off = cid * max_per;
    var count = 0u;

    for (var li = 0u; li < num_lights; li = li + 1u) {
        if (count >= max_per) {
            break;
        }
        let l = lights[li];
        let inv_r = l.pos_inv_radius.w;
        if (inv_r <= 0.0) {
            continue;
        }
        let radius = 1.0 / inv_r;
        let view_pos = (cam.view * vec4<f32>(l.pos_inv_radius.xyz, 1.0)).xyz;
        if (sphere_intersects_aabb(view_pos, radius, bmin, bmax)) {
            cluster_indices[base_off + count] = li;
            count = count + 1u;
        }
    }

    cluster_counts[cid] = count;
}
