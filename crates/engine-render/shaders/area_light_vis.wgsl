// Prepended with `common/ltc_area.wgsl`.
// Emissive Visible-to-Camera Area Light Pass (`area_light_vis_pass`).
// Renders Rect, Disk, and Tube emitters directly into `scene_hdr` AFTER `gi_ssr_composite_pass`
// (avoiding SSR double-counting and self-shadowing) and BEFORE `volume_raymarch / volfog / bloom / taa`,
// depth-tested against both `gbuf_depth` (opaque 3DGS occlusion) and a transient `Depth32Float` buffer
// (overlapping emitters sort accurately).

struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> area_lights: array<GpuAreaLight>;
@group(0) @binding(2) var gbuf_depth: texture_2d<f32>;
@group(0) @binding(3) var light_tex_array: texture_2d_array<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) lin_z: f32,
    @location(2) @interpolate(flat) inst_idx: u32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst_idx: u32
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.local_uv = vec2<f32>(0.0);
    out.lin_z = 1e6;
    out.inst_idx = inst_idx;

    if (inst_idx >= arrayLength(&area_lights)) {
        return out;
    }
    let al = area_lights[inst_idx];
    let packed = bitcast<u32>(al.normal_packed.w);
    let shape = packed & 0xFu;
    let flags = (packed >> 16u) & 0xFFu;
    let visible = (flags & 8u) != 0u;
    let vis_scale = al.vis_tex_params.x;
    if (!visible || vis_scale <= 1e-5 || al.pos_inv_radius.w <= 0.0) {
        return out;
    }

    let is_ortho = cam.params.x > 0.5;
    let l_pos = al.pos_inv_radius.xyz;
    let l_n = al.normal_packed.xyz;
    let l_r = al.right_half_w.xyz;
    let l_u = al.up_half_h.xyz;
    let hw = al.right_half_w.w;
    let hh = al.up_half_h.w;
    let tr = al.area_params.x;

    let to_cam = select(
        normalize(cam.eye_time.xyz - l_pos),
        normalize(vec3<f32>(cam.view[0].z, cam.view[1].z, cam.view[2].z)),
        is_ortho
    );

    let two_sided = (flags & 1u) != 0u;
    if (shape != AREA_SHAPE_TUBE && !two_sided && dot(to_cam, l_n) <= 0.0) {
        return out;
    }

    // Two-triangle quad corners: (-1,-1), (1,-1), (1,1), (-1,-1), (1,1), (-1,1)
    var corner = vec2<f32>(-1.0, -1.0);
    switch (vid) {
        case 0u: { corner = vec2<f32>(-1.0, -1.0); }
        case 1u: { corner = vec2<f32>( 1.0, -1.0); }
        case 2u: { corner = vec2<f32>( 1.0,  1.0); }
        case 3u: { corner = vec2<f32>(-1.0, -1.0); }
        case 4u: { corner = vec2<f32>( 1.0,  1.0); }
        default: { corner = vec2<f32>(-1.0,  1.0); }
    }

    var world_p: vec3<f32>;
    if (shape == AREA_SHAPE_TUBE) {
        let bill_raw = cross(to_cam, l_r);
        let bill_up = select(l_u, normalize(bill_raw), dot(bill_raw, bill_raw) > 1e-6);
        let ext_x = hw + tr;
        world_p = l_pos + l_r * (corner.x * ext_x) + bill_up * (corner.y * tr);
        out.local_uv = vec2<f32>(corner.x * ext_x, corner.y * tr);
    } else {
        world_p = l_pos + l_r * (corner.x * hw) + l_u * (corner.y * hh);
        out.local_uv = corner;
    }

    let view_p = cam.view * vec4<f32>(world_p, 1.0);
    out.lin_z = -view_p.z;
    out.clip_pos = cam.proj * view_p;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Evaluate derivatives before depth rejection and divergent shape branches.
    let al = area_lights[in.inst_idx];
    let hw = al.right_half_w.w;
    let tr = max(al.area_params.x, 1e-4);
    let dx = max(abs(in.local_uv.x) - hw, 0.0);
    let cap_d = length(vec2<f32>(dx, in.local_uv.y)) / tr;
    let r = length(in.local_uv);
    let disk_aa = max(fwidth(r), 0.015);
    let tube_aa = max(fwidth(cap_d), 0.02);
    if (in.lin_z <= 1e-4) {
        discard;
    }
    // Exact depth occlusion test against opaque 3DGS G-Buffer depth
    let gdims = vec2<i32>(textureDimensions(gbuf_depth));
    let uv_px = in.clip_pos.xy / max(cam.viewport_focal.xy, vec2<f32>(1.0));
    let px = clamp(vec2<i32>(floor(uv_px * vec2<f32>(gdims))), vec2<i32>(0), gdims - vec2<i32>(1));
    let raw_depth = textureLoad(gbuf_depth, px, 0).r;
    let has_opaque = raw_depth > 1e-4 && raw_depth < 50000.0;
    if (has_opaque && in.lin_z >= raw_depth) {
        discard;
    }

    let packed = bitcast<u32>(al.normal_packed.w);
    let shape = packed & 0xFu;
    let tex_slot = (packed >> 24u) & 0x1Fu;
    let has_tex = tex_slot < 16u;
    let vis_scale = al.vis_tex_params.x;
    let vignette = clamp(al.vis_tex_params.y, 0.0, 1.0);
    let uv_scale = al.vis_tex_params.zw;

    var alpha = 1.0;
    var vig_factor = 1.0;
    var raw_uv = vec2<f32>(in.local_uv.x * 0.5 + 0.5, 0.5 - in.local_uv.y * 0.5);

    if (shape == AREA_SHAPE_DISK) {
        if (r >= 1.0) {
            discard;
        }
        alpha = 1.0 - smoothstep(1.0 - disk_aa, 1.0, r);
        vig_factor = 1.0 - vignette * smoothstep(0.30, 1.0, r) * 0.78;
    } else if (shape == AREA_SHAPE_TUBE) {
        if (cap_d >= 1.0) {
            discard;
        }
        alpha = 1.0 - smoothstep(1.0 - tube_aa, 1.0, cap_d);
        let cyl_profile = sqrt(max(1.0 - cap_d * cap_d, 0.0));
        vig_factor = mix(1.0, 0.45 + 0.55 * cyl_profile, 0.35 + 0.65 * vignette);
        raw_uv = vec2<f32>(
            clamp(in.local_uv.x / max(2.0 * (hw + tr), 1e-4) + 0.5, 0.0, 1.0),
            clamp(in.local_uv.y / max(2.0 * tr, 1e-4) + 0.5, 0.0, 1.0)
        );
    } else {
        // AREA_SHAPE_RECT: smooth studio softbox falloff combining box edge + radial diffuser
        let r_box = max(abs(in.local_uv.x), abs(in.local_uv.y));
        let r_rad = length(in.local_uv) * 0.70710678;
        let r_vig = mix(r_rad, r_box, 0.45);
        vig_factor = 1.0 - vignette * smoothstep(0.32, 1.0, r_vig) * 0.78;
    }

    if (alpha <= 0.01) {
        discard;
    }

    var tex_rgb = vec3<f32>(1.0);
    if (has_tex) {
        let tex_uv = apply_area_tex_uv_scale(raw_uv, uv_scale);
        tex_rgb = textureSampleLevel(light_tex_array, linear_sampler, tex_uv, i32(tex_slot), 0.0).rgb;
    }

    let emission = max(al.color_intensity.rgb * tex_rgb * (vis_scale * vig_factor), vec3<f32>(0.0));
    return vec4<f32>(emission, alpha);
}
