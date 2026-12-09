// Prepended with `common/pbr_brdf.wgsl` (provides `decode_octahedral_normal`).
// Sub-pass 1b: Edge-Aware EWA Weighted Normal & Delta-Depth Accumulation (Botsch 2005 / 2DGS).
// Accumulates smooth 2D Gaussian-weighted 3D normals and tangent-plane depth deltas across
// overlapping splats of the same instance while strictly preserving sharp >=60 deg creases
// and rejecting back-facing / occluded depth layers.

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(2) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(3) var gbuf_raw_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_raw_depth: texture_2d<f32>;
@group(0) @binding(5) var gbuf_instance: texture_2d<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) conic_opacity: vec4<f32>,
    @location(2) normal_depth: vec4<f32>,
    @location(3) @interpolate(flat) plane_info: vec4<f32>,
    @location(4) @interpolate(flat) instance_id: u32,
    @location(5) @interpolate(flat) sigma_d: f32,
};

struct FsOut {
    @location(0) normal_accum: vec4<f32>,      // Rgba16Float additive: (sum(w * n), sum(w))
    @location(1) depth_delta_accum: vec2<f32>, // Rg16Float additive: (sum(w * (d_plane - raw_d)), sum(w))
};

const QUAD_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
);

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32
) -> VsOut {
    var out: VsOut;
    let splat_idx = sorted_indices[iid];
    let p = projected[splat_idx];
    let radius = p.center_depth_radius.w;

    if (radius <= 0.0) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }

    let corner = QUAD_CORNERS[vid];
    // Tight rotated OBB quad derived directly from projected `inv_axes` (zero extra buffer bytes).
    let a1 = p.inv_axes.xy;
    let a2 = p.inv_axes.zw;
    let len1 = length(a1);
    let len2 = length(a2);
    var offset_px = corner * radius;
    if (len1 > 1e-6 && len2 > 1e-6) {
        let u1 = a1 / len1;
        let u2 = a2 / len2;
        let aspect = clamp(len1 / len2, 0.05, 1.0);
        let r1 = radius;
        let r2 = max(ceil(radius * aspect), 1.0);
        offset_px = u1 * (corner.x * r1) + u2 * (corner.y * r2);
    }
    let px = p.center_depth_radius.xy + offset_px;
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;

    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;

    let fx = max(cam.viewport_focal.z, 1e-4);
    let fy = max(cam.viewport_focal.w, 1e-4);
    let is_ortho = cam.params.x > 0.5;
    let center_px = p.center_depth_radius.xy;
    let center_d = p.center_depth_radius.z;
    let raw_n = p.normal_meta.xyz;
    let world_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(raw_n), dot(raw_n, raw_n) > 1e-6);
    let w_rot = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
    let view_n = normalize(w_rot * world_n);
    var facing = view_n.z;
    if (!is_ortho) {
        let dir_c = vec3<f32>((center_px.x - 0.5 * vw) / fx, (0.5 * vh - center_px.y) / fy, -1.0);
        facing = -dot(view_n, dir_c);
    }
    let world_r = radius * select(center_d / fx, 1.0 / fx, is_ortho);
    let max_dz = clamp(world_r * 0.65, 0.01, 1.2);
    let sigma_d = clamp((world_r / 2.6) * 1.8, 0.03, 0.75);

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.px_offset = offset_px;
    out.conic_opacity = p.conic_opacity;
    out.normal_depth = vec4<f32>(world_n, center_d);
    out.plane_info = vec4<f32>(view_n.x / fx, -view_n.y / fy, facing, max_dz);
    out.instance_id = p.entity_meta.x;
    out.sigma_d = sigma_d;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let dims = vec2<i32>(textureDimensions(gbuf_raw_depth, 0));
    let px = clamp(vec2<i32>(floor(in.clip_pos.xy)), vec2<i32>(0), dims - vec2<i32>(1));

    // Strictly isolate per-instance geometry (zero cross-entity normal/depth bleeding)
    let gbuf_inst = textureLoad(gbuf_instance, px, 0).r;
    if (gbuf_inst == 0u || gbuf_inst != in.instance_id) {
        discard;
    }

    // Compactly-supported smooth 2D Gaussian spatial weight (immune to Bayer dither tearing)
    let d = in.px_offset;
    let conic = in.conic_opacity.xyz;
    let power = -0.5 * (conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y);
    if (power < -3.5) {
        discard;
    }
    let w_spatial = max(exp(power) - 0.03019738, 0.0);
    if (w_spatial <= 1e-5) {
        discard;
    }

    // Crease-preserving bilateral normal weight: 100% smooth on curves (<=35 deg), 0% across sharp >=60 deg edges
    let raw_n = decode_octahedral_normal(textureLoad(gbuf_raw_normal, px, 0).xy);
    let splat_n = in.normal_depth.xyz;
    let n_dot = dot(splat_n, raw_n);
    let w_norm = smoothstep(0.50, 0.82, n_dot);
    if (w_norm <= 1e-4) {
        discard;
    }

    // Ray-tangent-plane depth and depth-proximity bilateral weight (rejects back-face & occluded layers)
    let raw_d = textureLoad(gbuf_raw_depth, px, 0).r;
    let delta_nd = in.plane_info.x * d.x + in.plane_info.y * d.y;
    let facing = in.plane_info.z;
    let max_dz = in.plane_info.w;
    let tilt_w = smoothstep(0.08, 0.32, facing);
    var raw_dz = 0.0;
    if (cam.params.x > 0.5) {
        raw_dz = delta_nd / max(facing, 0.25);
    } else {
        let denom = max(facing - delta_nd, 0.25 * max(facing, 0.25));
        raw_dz = in.normal_depth.w * (facing / denom - 1.0);
    }
    let surf_depth = max(in.normal_depth.w + clamp(raw_dz * tilt_w, -max_dz, max_dz), cam.params.y + 1e-4);

    let delta_d = surf_depth - raw_d;
    let sigma_d = max(in.sigma_d, 0.03);
    let dz_norm = delta_d / sigma_d;
    if (abs(dz_norm) > 2.5) {
        discard;
    }
    let w_depth = exp(-dz_norm * dz_norm);

    let w = w_spatial * w_depth * w_norm * max(in.conic_opacity.w, 0.05);
    var out: FsOut;
    out.normal_accum = vec4<f32>(splat_n * w, w);
    out.depth_delta_accum = vec2<f32>(clamp(delta_d, -sigma_d * 2.0, sigma_d * 2.0) * w, w);
    return out;
}
