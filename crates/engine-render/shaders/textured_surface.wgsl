struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    eye_time: vec4<f32>,
    viewport_focal: vec4<f32>,
    params: vec4<f32>, // x=is_ortho, y=near, z=far, w=pixel_snap
};

struct SurfaceUniform {
    model: mat4x4<f32>,
    prev_view_proj_model: mat4x4<f32>,
    base_color_rough: vec4<f32>, // rgb=linear base color, w=roughness
    emissive_metal: vec4<f32>,   // rgb=linear emissive * intensity, w=metallic
    ids: vec4<u32>,              // x=entity_id, y=outline_group_id, z=flags (bit0=has_albedo, bit1=has_emissive), w=reserved
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> surf: SurfaceUniform;
@group(0) @binding(2) var depth_ref_tex: texture_2d<f32>;
@group(0) @binding(3) var albedo_tex: texture_2d<f32>;
@group(0) @binding(4) var emissive_tex: texture_2d<f32>;
@group(0) @binding(5) var tex_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) view_depth: f32,
    @location(3) cur_clip: vec4<f32>,
    @location(4) prev_clip: vec4<f32>,
};

fn oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0)
    );
}

fn encode_octahedral_normal(n_in: vec3<f32>) -> vec2<f32> {
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_in), dot(n_in, n_in) > 1e-6);
    var p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z <= 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return p;
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let world_pos = surf.model * vec4<f32>(in.pos, 1.0);
    let view_pos = cam.view * world_pos;
    let clip = cam.proj * view_pos;
    let model3 = mat3x3<f32>(
        surf.model[0].xyz,
        surf.model[1].xyz,
        surf.model[2].xyz
    );
    let n_world = model3 * in.normal;

    out.clip_pos = clip;
    out.world_normal = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_world), dot(n_world, n_world) > 1e-6);
    out.uv = in.uv;
    out.view_depth = -view_pos.z;
    out.cur_clip = clip;
    out.prev_clip = surf.prev_view_proj_model * vec4<f32>(in.pos, 1.0);
    return out;
}

struct FsGBufOut {
    @location(0) gbuf_albedo: vec4<f32>,
    @location(1) gbuf_normal: vec2<f32>,
    @location(2) gbuf_depth: f32,
    @location(3) gbuf_pbr: vec4<u32>,
    @location(4) gbuf_mat_kind: vec2<u32>,
    @location(5) gbuf_instance: u32,
    @location(6) gbuf_velocity: vec2<f32>,
};

@fragment
fn fs_gbuffer(in: VsOut, @builtin(front_facing) front_facing: bool) -> FsGBufOut {
    if (in.view_depth <= 0.001) {
        discard;
    }

    let px = vec2<i32>(in.clip_pos.xy);
    let splat_z = textureLoad(depth_ref_tex, px, 0).r;
    if (splat_z > 0.0001 && in.view_depth > splat_z) {
        discard;
    }

    let alb_sample = textureSample(albedo_tex, tex_sampler, in.uv);
    let has_albedo = (surf.ids.z & 1u) != 0u;
    let base_rgb = surf.base_color_rough.rgb;
    let final_rgb = select(base_rgb, mix(base_rgb, alb_sample.rgb, alb_sample.a), has_albedo);

    let rough_u8 = u32(clamp(surf.base_color_rough.w, 0.04, 1.0) * 255.0 + 0.5);
    let metal_u8 = u32(clamp(surf.emissive_metal.w, 0.0, 1.0) * 255.0 + 0.5);

    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }

    var velocity = vec2<f32>(0.0, 0.0);
    if (abs(in.cur_clip.w) > 1e-5 && abs(in.prev_clip.w) > 1e-5) {
        let cur_ndc = in.cur_clip.xy / in.cur_clip.w;
        let prev_ndc = in.prev_clip.xy / in.prev_clip.w;
        let cur_uv = vec2<f32>(cur_ndc.x * 0.5 + 0.5, 0.5 - cur_ndc.y * 0.5);
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        velocity = cur_uv - prev_uv;
    }

    var out: FsGBufOut;
    out.gbuf_albedo = vec4<f32>(final_rgb, 1.0);
    out.gbuf_normal = encode_octahedral_normal(n);
    out.gbuf_depth = in.view_depth;
    out.gbuf_pbr = vec4<u32>(rough_u8, metal_u8, 255u, 0u);
    out.gbuf_mat_kind = vec2<u32>(0u, surf.ids.y);
    out.gbuf_instance = max(surf.ids.x, 1u);
    out.gbuf_velocity = velocity;
    return out;
}

@fragment
fn fs_emissive(in: VsOut) -> @location(0) vec4<f32> {
    if (in.view_depth <= 0.001) {
        discard;
    }
    let px = vec2<i32>(in.clip_pos.xy);
    let gbuf_z = textureLoad(depth_ref_tex, px, 0).r;
    if (gbuf_z <= 0.0001 || (in.view_depth - gbuf_z) > 0.025) {
        discard;
    }

    let em_sample = textureSample(emissive_tex, tex_sampler, in.uv);
    let has_emissive = (surf.ids.z & 2u) != 0u;
    let hdr_rgb = select(
        surf.emissive_metal.rgb,
        em_sample.rgb * em_sample.a * surf.emissive_metal.rgb,
        has_emissive
    );
    return vec4<f32>(hdr_rgb, 0.0);
}
