// Prepended with `common/pbr_brdf.wgsl`.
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
    cur_unjittered_vp_model: mat4x4<f32>,
    base_color_rough: vec4<f32>, // rgb=linear base color, w=roughness
    emissive_metal: vec4<f32>,   // rgb=linear emissive * intensity, w=metallic
    ids: vec4<u32>,              // x=entity_id, y=outline_group_id, z=flags (bit0=has_albedo, bit1=has_emissive, bit2=history_valid), w=reserved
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

fn normal_matrix_cofactor(m: mat4x4<f32>) -> mat3x3<f32> {
    let c0 = m[0].xyz;
    let c1 = m[1].xyz;
    let c2 = m[2].xyz;
    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let det = dot(c0, r0);
    let sign_flip = select(1.0, -1.0, det < 0.0);
    return mat3x3<f32>(r0 * sign_flip, r1 * sign_flip, r2 * sign_flip);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let world_pos = surf.model * vec4<f32>(in.pos, 1.0);
    let view_pos = cam.view * world_pos;
    let clip = cam.proj * view_pos;
    let n_mat = normal_matrix_cofactor(surf.model);
    let n_world = n_mat * in.normal;

    out.clip_pos = clip;
    out.world_normal = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_world), dot(n_world, n_world) > 1e-8);
    out.uv = in.uv;
    out.view_depth = -view_pos.z;
    out.cur_clip = surf.cur_unjittered_vp_model * vec4<f32>(in.pos, 1.0);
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

    let ddims = vec2<i32>(textureDimensions(depth_ref_tex, 0));
    let px = clamp(vec2<i32>(floor(in.clip_pos.xy)), vec2<i32>(0), ddims - vec2<i32>(1));
    let splat_z = textureLoad(depth_ref_tex, px, 0).r;
    if (splat_z > 0.0001 && in.view_depth > splat_z) {
        discard;
    }

    let alb_sample = textureSample(albedo_tex, tex_sampler, in.uv);
    let has_albedo = (surf.ids.z & 1u) != 0u;
    let base_rgb = surf.base_color_rough.rgb;
    let final_rgb = select(base_rgb, base_rgb * alb_sample.rgb, has_albedo);

    let rough_u8 = u32(clamp(surf.base_color_rough.w, 0.04, 1.0) * 255.0 + 0.5);
    let metal_u8 = u32(clamp(surf.emissive_metal.w, 0.0, 1.0) * 255.0 + 0.5);

    var n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(in.world_normal), dot(in.world_normal, in.world_normal) > 1e-8);
    if (!front_facing) {
        n = -n;
    }

    var velocity = vec2<f32>(0.0, 0.0);
    let history_valid = (surf.ids.z & 4u) != 0u;
    if (history_valid && abs(in.cur_clip.w) > 1e-5 && abs(in.prev_clip.w) > 1e-5) {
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
    out.gbuf_pbr = vec4<u32>(rough_u8, metal_u8, 255u, SHADING_DEFAULT_LIT);
    out.gbuf_mat_kind = vec2<u32>(MAT_ID_NEUTRAL_SURFACE, surf.ids.y);
    out.gbuf_instance = 0x80000000u | max(surf.ids.x, 1u);
    out.gbuf_velocity = velocity;
    return out;
}

@fragment
fn fs_emissive(in: VsOut) -> @location(0) vec4<f32> {
    if (in.view_depth <= 0.001) {
        discard;
    }
    let ddims = vec2<i32>(textureDimensions(depth_ref_tex, 0));
    var px = clamp(vec2<i32>(floor(in.clip_pos.xy)), vec2<i32>(0), ddims - vec2<i32>(1));
    if (abs(in.cur_clip.w) > 1e-5) {
        let cur_ndc = in.cur_clip.xy / in.cur_clip.w;
        let is_ortho = cam.params.x > 0.5;
        let jit_ndc = select(-cam.proj[2].xy, cam.proj[3].xy, is_ortho);
        let jndc = cur_ndc + jit_ndc;
        let d_uv = vec2<f32>(jndc.x * 0.5 + 0.5, 0.5 - jndc.y * 0.5);
        px = clamp(vec2<i32>(floor(d_uv * vec2<f32>(ddims))), vec2<i32>(0), ddims - vec2<i32>(1));
    }
    let gbuf_z = textureLoad(depth_ref_tex, px, 0).r;
    if (gbuf_z <= 0.0001 || abs(in.view_depth - gbuf_z) > 0.025) {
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
