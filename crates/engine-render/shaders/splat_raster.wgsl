// Prepended with `common/pbr_brdf.wgsl` (provides `encode_octahedral_normal`).
// Writes the exact 32B/sample 7-RT Hybrid Material-ID Virtual G-Buffer.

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
    post_params: vec4<f32>,
    outline_color_norm: vec4<f32>,
    counts_debug: vec4<u32>,
    sun_color: vec4<f32>,
};

struct ProjectedSplat {
    center_depth_radius: vec4<f32>,
    conic_opacity: vec4<f32>,
    color_ramp: vec4<f32>,
    normal_meta: vec4<f32>,
    inv_axes: vec4<f32>,
    entity_meta: vec4<u32>, // [inst_idx+1, mat_id, pbr_packed, outline_group | flags]
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> style: StyleUniform;
@group(0) @binding(2) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(3) var<storage, read> sorted_indices: array<u32>;
@group(0) @binding(4) var footprint_atlas: texture_2d<f32>;
@group(0) @binding(5) var atlas_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) px_offset: vec2<f32>,
    @location(1) conic_opacity: vec4<f32>,
    @location(2) color_ramp: vec4<f32>,
    @location(3) normal_depth: vec4<f32>,
    @location(4) inv_axes: vec4<f32>,
    @location(5) @interpolate(flat) meta_bits: u32,
    @location(6) @interpolate(flat) entity_meta: vec4<u32>,
};

// 7 Color Attachments, EXACT 32 bytes/sample under wgpu 24 Limits::default():
// RT0 Rgba16Float (8B) + RT1 Rg16Float (4B) + RT2 R32Float (4B) + RT3 Rgba8Uint (4B)
// + RT4 Rg16Uint (4B) + RT5 R32Uint (4B) + RT6 Rg16Float (4B) = 32B/sample!
struct FsOut {
    @location(0) gbuf_albedo: vec4<f32>,
    @location(1) gbuf_normal: vec2<f32>,
    @location(2) gbuf_depth: f32,
    @location(3) gbuf_pbr: vec4<u32>,
    @location(4) gbuf_mat_kind: vec2<u32>,
    @location(5) gbuf_instance: u32,
    @location(6) gbuf_velocity: vec2<f32>,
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
    let offset_px = corner * radius;
    let px = p.center_depth_radius.xy + offset_px;
    let vw = cam.viewport_focal.x;
    let vh = cam.viewport_focal.y;

    let ndc_x = (px.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (px.y / vh) * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.px_offset = offset_px;
    out.conic_opacity = p.conic_opacity;
    out.color_ramp = p.color_ramp;
    out.normal_depth = vec4<f32>(p.normal_meta.xyz, p.center_depth_radius.z);
    out.inv_axes = p.inv_axes;
    out.meta_bits = bitcast<u32>(p.normal_meta.w);
    out.entity_meta = p.entity_meta;
    return out;
}

fn bayer4x4(p: vec2<u32>) -> f32 {
    let idx = (p.y & 3u) * 4u + (p.x & 3u);
    let m = array<f32, 16>(
        0.0,  8.0,  2.0, 10.0,
        12.0, 4.0, 14.0,  6.0,
        3.0, 11.0,  1.0,  9.0,
        15.0, 7.0, 13.0,  5.0
    );
    return (m[idx] + 0.5) / 16.0;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let d = in.px_offset;
    let conic = in.conic_opacity.xyz;
    let opacity = in.conic_opacity.w;

    var footprint_id = (in.meta_bits >> 16u) & 7u;
    let seed = (in.meta_bits >> 24u) & 0xFFu;
    let pixel_override = (in.entity_meta.w >> 18u) & 1u;

    let override_fp = u32(style.splat_params.y);
    if (override_fp > 0u && pixel_override == 0u) {
        footprint_id = (override_fp - 1u) & 7u;
    }

    var alpha = 0.0;
    if (footprint_id == 0u) {
        let power = -0.5 * (conic.x * d.x * d.x + 2.0 * conic.y * d.x * d.y + conic.z * d.y * d.y);
        if (power < -4.2) {
            discard;
        }
        alpha = opacity * exp(power);
    } else {
        let u_local = vec2<f32>(
            dot(d, in.inv_axes.xy),
            dot(d, in.inv_axes.zw)
        );
        if (abs(u_local.x) > 1.2 || abs(u_local.y) > 1.2) {
            discard;
        }
        let tile_uv = clamp(u_local / 2.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.02), vec2<f32>(0.98));
        let col = f32(footprint_id);
        let row = f32(seed & 3u);
        let atlas_uv = vec2<f32>((col + tile_uv.x) / 8.0, (row + tile_uv.y) / 4.0);
        let enc_d = textureSampleLevel(footprint_atlas, atlas_sampler, atlas_uv, 0.0).r;
        let sdf_d = (enc_d - 0.5) * 2.0;

        let softness = max(style.splat_params.z, 0.01);
        let cov = 1.0 - smoothstep(-softness, softness, sdf_d);
        alpha = opacity * cov;
    }

    let bayer_alpha = style.splat_params.w > 0.5 || pixel_override != 0u;
    if (bayer_alpha) {
        let px = vec2<u32>(in.clip_pos.xy);
        if (alpha < bayer4x4(px)) {
            discard;
        }
        alpha = 1.0;
    } else if (alpha < 0.14) {
        // Raised G-Buffer tail cutoff prevents faint SoftGaussian fringes from overwriting discrete normals/depth/material_id
        discard;
    }

    let pbr = in.entity_meta.z;
    let rough_u8 = pbr & 0xFFu;
    let metal_u8 = (pbr >> 8u) & 0xFFu;
    let ao_u8 = (pbr >> 16u) & 0xFFu;
    let model_ramp_u8 = (pbr >> 24u) & 0xFFu;

    let mat_id = in.entity_meta.y & 0xFFFFu;
    let outline_group_id = in.entity_meta.w & 0xFFFFu;

    var out: FsOut;
    out.gbuf_albedo = vec4<f32>(in.color_ramp.rgb, alpha);
    out.gbuf_normal = encode_octahedral_normal(in.normal_depth.xyz);
    out.gbuf_depth = in.normal_depth.w;
    out.gbuf_pbr = vec4<u32>(rough_u8, metal_u8, ao_u8, model_ramp_u8);
    out.gbuf_mat_kind = vec2<u32>(mat_id, outline_group_id);
    out.gbuf_instance = in.entity_meta.x;
    out.gbuf_velocity = vec2<f32>(0.0, 0.0);
    return out;
}
